//! CubeCL kernels for volumes, point clouds and dense motion.
//!
//! Each function follows the method of the same name of
//! [`crate::context::ComputeContext`] as the CPU backend implements it:
//! argument meaning, layout, rounding and the treatment of NaN. Tensors are
//! row-major `f32` unless a function says otherwise; padded inputs are packed
//! first.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::gpu_kernels::cubecl_advanced::AdvancedContext;
use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use crate::gpu_kernels::cubecl_proto as proto;
use crate::gpu_kernels::marching_cubes::Vertex;
use crate::gpu_kernels::marching_cubes_tables as tables;

use proto::{f32_storage, u32_storage};

// ============================================================================
// Shared helpers
// ============================================================================

fn invalid<T>(message: String) -> crate::Result<T> {
    Err(crate::Error::InvalidInput(message))
}

/// The first three rows of a rigid transform, as kernel scalars.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Rigid {
    r00: f32,
    r01: f32,
    r02: f32,
    t0: f32,
    r10: f32,
    r11: f32,
    r12: f32,
    t1: f32,
    r20: f32,
    r21: f32,
    r22: f32,
    t2: f32,
}

fn rigid_arg(m: &[[f32; 4]; 4]) -> RigidLaunch {
    RigidLaunch::new(
        m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0], m[2][1],
        m[2][2], m[2][3],
    )
}

/// `fx, fy, cx, cy`.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Pinhole {
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
}

fn pinhole_arg([fx, fy, cx, cy]: [f32; 4]) -> PinholeLaunch {
    PinholeLaunch::new(fx, fy, cx, cy)
}

/// Zero-filled `f32` tensor.
fn zeros(client: &Client, shape: Vec<usize>) -> crate::Result<TensorHandle> {
    let len = shape.iter().product();
    proto::tensor_from_slice(client, &vec![0.0; len], shape)
}

/// Cubes for `n` launches of a kernel indexed by [`Grid::cube`]; the surplus ones
/// of the last row have a position of `n` or more.
fn cube_grid(n: usize) -> CubeCount {
    let per_row = proto::MAX_CUBES_PER_DIM as usize;
    CubeCount::new_2d(
        n.clamp(1, per_row) as u32,
        n.div_ceil(per_row).max(1) as u32,
    )
}

fn tensor_u32(client: &Client, data: &[u32]) -> TensorHandle {
    let handle = client.create_from_slice(bytemuck::cast_slice(data));
    TensorHandle::new_contiguous(vec![data.len()], handle, u32_storage())
}

// ============================================================================
// TSDF integration and raycasting
// ============================================================================

mod tsdf {
    use super::*;

    /// The tsdf and the weight of one voxel.
    pub type Voxel = Vector<f32, Const<2>>;

    /// Weight a voxel saturates at.
    const MAX_WEIGHT: f32 = 50.0;

    /// Largest depth that counts as a measurement, in metres.
    const MAX_DEPTH: f32 = 10.0;

    /// `x` rounded half away from zero, as [`f32::round`], for `x > -0.5`.
    ///
    /// Not `x.round()`: the tie rule of that differs between the runtimes.
    /// Not `(x + 0.5).floor()` either, which takes the number below 0.5 to 1.
    #[cube]
    fn round_index(x: f32) -> u32 {
        let whole = max(x, 0.0f32).floor();
        whole as u32 + select(x - whole >= 0.5f32, 1u32, 0u32)
    }

    /// Narrow `first..last` to where `at + z * slope` is positive.
    #[cube]
    fn keep_positive(at: f32, slope: f32, first: &mut f32, last: &mut f32) {
        let zero = -at / slope;
        if slope > 0.0f32 {
            *first = max(*first, zero);
        } else if slope < 0.0f32 {
            *last = min(*last, zero);
        } else if at <= 0.0f32 {
            *last = -1.0f32;
        }
    }

    /// Fuse one depth image. A unit takes one column of voxels along z and
    /// folds the reading each centre projects to into its running mean.
    ///
    /// A column visits only the part that can project into the image at a
    /// valid depth; the bounds of that part are linear in z.
    #[cube(launch_unchecked)]
    pub fn integrate_kernel(
        grid: Grid,
        depth: &Tensor<f32>,
        voxels: &mut Tensor<Voxel>,
        pose: Rigid,
        camera: Pinhole,
        width: u32,
        height: u32,
        vol_x: u32,
        vol_y: u32,
        vol_z: u32,
        voxel_size: f32,
        truncation: f32,
    ) {
        let x = grid.unit_x();
        let y = grid.unit_y();
        if x >= vol_x || y >= vol_y {
            terminate!();
        }
        let wx = (x as f32 + 0.5f32) * voxel_size;
        let wy = (y as f32 + 0.5f32) * voxel_size;
        let px0 = pose.r00 * wx + pose.r01 * wy + pose.t0;
        let py0 = pose.r10 * wx + pose.r11 * wy + pose.t1;
        let pz0 = pose.r20 * wx + pose.r21 * wy + pose.t2;

        // The pixels the projection may round to.
        let left = -0.5f32;
        let top = -0.5f32;
        let right = width as f32 - 0.5f32;
        let bottom = height as f32 - 0.5f32;

        // The same bounds times pz, as functions of the height wz.
        let mut first = 0.0f32;
        let mut last = vol_z as f32 * voxel_size;
        keep_positive(pz0, pose.r22, &mut first, &mut last);
        keep_positive(
            MAX_DEPTH + truncation - pz0,
            -pose.r22,
            &mut first,
            &mut last,
        );
        let u0 = px0 * camera.fx + pz0 * camera.cx;
        let u1 = pose.r02 * camera.fx + pose.r22 * camera.cx;
        let v0 = py0 * camera.fy + pz0 * camera.cy;
        let v1 = pose.r12 * camera.fy + pose.r22 * camera.cy;
        keep_positive(u0 - left * pz0, u1 - left * pose.r22, &mut first, &mut last);
        keep_positive(
            right * pz0 - u0,
            right * pose.r22 - u1,
            &mut first,
            &mut last,
        );
        keep_positive(v0 - top * pz0, v1 - top * pose.r22, &mut first, &mut last);
        keep_positive(
            bottom * pz0 - v0,
            bottom * pose.r22 - v1,
            &mut first,
            &mut last,
        );

        // One voxel more on either side makes up for the rounding. The clamps
        // keep the conversions in range.
        let limit = vol_z as f32;
        let from = clamp(first / voxel_size - 1.5f32, 0.0f32, limit) as u32;
        let to = clamp(last / voxel_size + 1.5f32, 0.0f32, limit) as u32;
        let plane = vol_x * vol_y;
        let column = y * vol_x + x;
        for z in from..to {
            let wz = (z as f32 + 0.5f32) * voxel_size;
            let px = px0 + pose.r02 * wz;
            let py = py0 + pose.r12 * wz;
            let pz = pz0 + pose.r22 * wz;
            let u = px * camera.fx / pz + camera.cx;
            let v = py * camera.fy / pz + camera.cy;
            // Tested before the conversion: far outside the image the integer
            // is up to the runtime.
            if pz > 0.0f32 && u > left && v > top && u < right && v < bottom {
                let d = depth[(round_index(v) * width + round_index(u)) as usize];
                let dist = d - pz;
                // A compiler may assume there are no NaNs, so they get their
                // own test.
                if !d.is_nan() && d > 0.0f32 && d <= MAX_DEPTH && dist >= -truncation {
                    let sample = clamp(dist / truncation, -1.0f32, 1.0f32);
                    let index = (z * plane + column) as usize;
                    let old = voxels[index];
                    let weight = old.extract(1usize);
                    // The mean is over the weight summed here; only the stored
                    // weight is capped.
                    let sum = weight + 1.0f32;
                    let mut new = Voxel::empty();
                    new.insert(0usize, (old.extract(0usize) * weight + sample) / sum);
                    new.insert(1usize, min(sum, MAX_WEIGHT));
                    voxels[index] = new;
                }
            }
        }
    }

    /// The eight corners of the cell a ray was last sampled in. Two samples are
    /// half a voxel apart, so every second one finds its cell here.
    #[derive(CubeType)]
    struct Cell {
        index: RuntimeCell<u32>,
        corners: Array<f32>,
        /// Whether every corner is positive.
        clear: RuntimeCell<bool>,
    }

    /// Trilinear tsdf at voxel coordinates `x, y, z`, where voxel centres are
    /// whole numbers, and 1, empty space, unless the point lies between eight
    /// of them.
    ///
    /// Unless `exact`, a cell with positive corners only counts as empty space
    /// too: the sign is all a march needs, and most cells are such.
    #[cube]
    fn sample(
        voxels: &Tensor<Voxel>,
        cell: &mut Cell,
        x: f32,
        y: f32,
        z: f32,
        vol_x: u32,
        vol_y: u32,
        vol_z: u32,
        #[comptime] exact: bool,
    ) -> f32 {
        let mut value = 1.0f32;
        // `floor(x) + 1 < vol_x`, on floats so that the conversion is in range.
        if x >= 0.0f32
            && y >= 0.0f32
            && z >= 0.0f32
            && x < vol_x as f32 - 1.0f32
            && y < vol_y as f32 - 1.0f32
            && z < vol_z as f32 - 1.0f32
        {
            let (ix, iy, iz) = (x as u32, y as u32, z as u32);
            let plane = vol_x * vol_y;
            let index = iz * plane + iy * vol_x + ix;
            if index != cell.index.read() {
                cell.index.store(index);
                let mut clear = true;
                #[unroll]
                for c in 0usize..8 {
                    let at = index
                        + comptime!((c & 1) as u32)
                        + comptime!((c >> 1 & 1) as u32) * vol_x
                        + comptime!((c >> 2) as u32) * plane;
                    let corner = voxels[at as usize].extract(0usize);
                    clear = clear && corner > 0.0f32;
                    cell.corners[c] = corner;
                }
                cell.clear.store(clear);
            }
            if comptime!(exact) || !cell.clear.read() {
                let fx = x - ix as f32;
                let fy = y - iy as f32;
                let fz = z - iz as f32;
                let c = &cell.corners;
                let c00 = c[0] * (1.0f32 - fx) + c[1] * fx;
                let c10 = c[2] * (1.0f32 - fx) + c[3] * fx;
                let c01 = c[4] * (1.0f32 - fx) + c[5] * fx;
                let c11 = c[6] * (1.0f32 - fx) + c[7] * fx;
                let c0 = c00 * (1.0f32 - fy) + c10 * fy;
                let c1 = c01 * (1.0f32 - fy) + c11 * fy;
                value = c0 * (1.0f32 - fz) + c1 * fz;
            }
        }
        value
    }

    /// The first and last step at which `o + step * d` can lie in `0..n - 1`,
    /// narrowing `first..=last`.
    #[cube]
    fn clip(o: f32, d: f32, n: u32, first: &mut f32, last: &mut f32) {
        // A ray along the slab never crosses its sides; the samples test the
        // bounds themselves.
        if d.abs() > 1.0e-12f32 {
            let a = (0.0f32 - o) / d;
            let b = (n as f32 - 1.0f32 - o) / d;
            *first = max(*first, min(a, b));
            *last = min(*last, max(a, b));
        }
    }

    /// March one ray per pixel in steps of half a voxel to the first crossing
    /// from positive to negative.
    ///
    /// `pose` is camera-to-world with the translation in voxel coordinates.
    /// Outside the volume every sample is 1, so only the steps inside it are
    /// taken; they are the same ones the whole march would take there.
    #[cube(launch_unchecked)]
    pub fn raycast_kernel(
        grid: Grid,
        voxels: &Tensor<Voxel>,
        output: &mut Tensor<f32>,
        pose: Rigid,
        camera: Pinhole,
        width: u32,
        height: u32,
        vol_x: u32,
        vol_y: u32,
        vol_z: u32,
        voxel_size: f32,
        near: f32,
        far: f32,
    ) {
        let u = grid.unit_x();
        let v = grid.unit_y();
        if u >= width || v >= height {
            terminate!();
        }
        let dx = (u as f32 - camera.cx) / camera.fx;
        let dy = (v as f32 - camera.cy) / camera.fy;
        let wx = pose.r00 * dx + pose.r01 * dy + pose.r02;
        let wy = pose.r10 * dx + pose.r11 * dy + pose.r12;
        let wz = pose.r20 * dx + pose.r21 * dy + pose.r22;
        let len = (wx * wx + wy * wy + wz * wz).sqrt();

        // In voxels, and per step of half a voxel.
        let sx = 0.5f32 * wx / len;
        let sy = 0.5f32 * wy / len;
        let sz = 0.5f32 * wz / len;
        let step = 0.5f32 * voxel_size;
        let start = near / step;
        let ox = pose.t0 + sx * start;
        let oy = pose.t1 + sy * start;
        let oz = pose.t2 + sz * start;

        // Steps are whole numbers from `near`. One more on either side makes up
        // for the rounding of the clip.
        let mut first = 0.0f32;
        let mut last = 1.0e30f32;
        clip(ox, sx, vol_x, &mut first, &mut last);
        clip(oy, sy, vol_y, &mut first, &mut last);
        clip(oz, sz, vol_z, &mut first, &mut last);
        let mut i = max(first.floor() - 1.0f32, 0.0f32);
        let end = min(last + 2.0f32, (far - near) / step);

        let mut cell = Cell {
            index: RuntimeCell::new(u32::MAX),
            corners: Array::new(8usize),
            clear: RuntimeCell::new(true),
        };
        let mut depth = 0.0f32;
        let mut nx = 0.0f32;
        let mut ny = 0.0f32;
        let mut nz = 0.0f32;
        let mut before = 1.0f32;
        // Inside the volume a ray takes fewer steps than this. The bound ends
        // the loop whatever the arguments are.
        let mut steps = 2 * (vol_x + vol_y + vol_z) + 8;
        while i < end && steps > 0 {
            let x = ox + sx * i;
            let y = oy + sy * i;
            let z = oz + sz * i;
            let value = sample(voxels, &mut cell, x, y, z, vol_x, vol_y, vol_z, false);
            if before > 0.0f32 && value < 0.0f32 {
                // Between the two samples, by linear interpolation. The march
                // counts as coming from empty space.
                if i > 0.0f32 {
                    let (x, y, z) = (x - sx, y - sy, z - sz);
                    before = sample(voxels, &mut cell, x, y, z, vol_x, vol_y, vol_z, true);
                }
                let back = value / (before - value);
                depth = (near + (i + back) * step) / len;
                let x = x + sx * back;
                let y = y + sy * back;
                let z = z + sz * back;
                let h = 0.5f32;
                nx = sample(voxels, &mut cell, x + h, y, z, vol_x, vol_y, vol_z, true)
                    - sample(voxels, &mut cell, x - h, y, z, vol_x, vol_y, vol_z, true);
                ny = sample(voxels, &mut cell, x, y + h, z, vol_x, vol_y, vol_z, true)
                    - sample(voxels, &mut cell, x, y - h, z, vol_x, vol_y, vol_z, true);
                nz = sample(voxels, &mut cell, x, y, z + h, vol_x, vol_y, vol_z, true)
                    - sample(voxels, &mut cell, x, y, z - h, vol_x, vol_y, vol_z, true);
                let norm = (nx * nx + ny * ny + nz * nz).sqrt();
                if norm > 1.0e-10f32 {
                    nx /= norm;
                    ny /= norm;
                    nz /= norm;
                } else {
                    nx = 0.0f32;
                    ny = 0.0f32;
                    nz = 1.0f32;
                }
                break;
            }
            before = value;
            i += 1.0f32;
            steps -= 1;
        }

        let pixels = width * height;
        let pixel = v * width + u;
        output[pixel as usize] = depth;
        output[(pixels + pixel) as usize] = nx;
        output[(2u32 * pixels + pixel) as usize] = ny;
        output[(3u32 * pixels + pixel) as usize] = nz;
    }
}

/// `(x, y, z)` extents of a `[2 * z, y, x]` volume that interleaves tsdf and
/// weight, the layout of the CPU and WGSL backends.
fn expect_volume(volume: &TensorHandle, what: &str) -> crate::Result<(usize, usize, usize)> {
    let [c, y, x] = volume.shape()[..] else {
        return invalid(format!(
            "{what} must be [2 * depth, height, width], got {:?}",
            volume.shape()
        ));
    };
    if c.saturating_mul(y).saturating_mul(x) > i32::MAX as usize {
        return invalid(format!("{what} is too large: {:?}", volume.shape()));
    }
    Ok((x, y, c / 2))
}

fn expect_image(image: &TensorHandle, what: &str) -> crate::Result<(usize, usize)> {
    let [h, w] = image.shape()[..] else {
        return invalid(format!(
            "{what} must be [height, width], got {:?}",
            image.shape()
        ));
    };
    if h.saturating_mul(w) > i32::MAX as usize {
        return invalid(format!("{what} is too large: {h}x{w}"));
    }
    Ok((h, w))
}

/// Fuse a depth image into a TSDF volume, as the CPU backend's
/// `tsdf_integrate`.
///
/// * `depth`: `[height, width]`, camera-frame Z in metres. NaN, infinity, zero,
///   negative values and anything beyond 10 are missing measurements
/// * `camera_pose`: world to camera
/// * `intrinsics`: `fx, fy, cx, cy`
/// * `volume`: `[2 * depth, height, width]`, tsdf and weight of each voxel next
///   to each other. Voxel `i` is centred on `(i + 0.5) * voxel_size`
///
/// The volume is updated in place: other handles on its buffer see the change,
/// except that a volume with padded rows is replaced by a packed one. The mean
/// is over the weight, which saturates at 50.
pub fn tsdf_integrate(
    ctx: &AdvancedContext,
    depth: &TensorHandle,
    camera_pose: &[[f32; 4]; 4],
    intrinsics: &[f32; 4],
    volume: &mut TensorHandle,
    voxel_size: f32,
    truncation: f32,
) -> crate::Result<()> {
    let client = ctx.client();
    let (h, w) = expect_image(depth, "tsdf_integrate depth")?;
    let (vx, vy, vz) = expect_volume(volume, "tsdf_integrate volume")?;
    if vx * vy * vz == 0 {
        return invalid(format!(
            "tsdf_integrate volume must hold at least one voxel, got {:?}",
            volume.shape()
        ));
    }
    if h * w == 0 {
        return Ok(());
    }

    *volume = proto::packed(client, volume);
    let depth = proto::packed(client, depth);
    launch::run(
        client,
        Kernel::new("tsdf::integrate_kernel"),
        vz,
        CubeCount::new_2d(vx.div_ceil(8) as u32, vy.div_ceil(8) as u32),
        |cubes, grid| unsafe {
            tsdf::integrate_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_2d(8, 8),
                grid,
                depth.clone().into_arg(),
                volume.clone().into_arg(),
                rigid_arg(camera_pose),
                pinhole_arg(*intrinsics),
                w as u32,
                h as u32,
                vx as u32,
                vy as u32,
                vz as u32,
                voxel_size,
                truncation,
            )
        },
    );
    Ok(())
}

/// Render a TSDF volume, as the CPU backend's `tsdf_raycast`.
///
/// * `volume`: `[2 * depth, height, width]`, see [`tsdf_integrate`]
/// * `camera_pose`: world to camera, a rigid transform
/// * `image_size`: `(width, height)`
/// * `depth_range`: the first and the last distance to sample along a ray
///
/// Returns `[4, height, width]`: the camera-frame Z of the surface, then its
/// world-frame normal. A ray without a surface is 0 in every plane. Samples are
/// trilinear and half a voxel apart. The truncation distance the trait method
/// takes is not a parameter here: no backend reads it.
pub fn tsdf_raycast(
    ctx: &AdvancedContext,
    volume: &TensorHandle,
    camera_pose: &[[f32; 4]; 4],
    intrinsics: &[f32; 4],
    image_size: (u32, u32),
    depth_range: (f32, f32),
    voxel_size: f32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (vx, vy, vz) = expect_volume(volume, "tsdf_raycast volume")?;
    let (w, h) = image_size;
    if 4 * w as u64 * h as u64 > i32::MAX as u64 {
        return invalid(format!("tsdf_raycast image is too large: {w}x{h}"));
    }
    if !(voxel_size > 0.0 && voxel_size.is_finite()) {
        return invalid(format!(
            "tsdf_raycast voxel_size must be positive, got {voxel_size}"
        ));
    }
    let (near, far) = depth_range;
    if near == f32::NEG_INFINITY {
        return invalid("tsdf_raycast cannot march from -infinity".into());
    }
    let shape = vec![4, h as usize, w as usize];
    // Nothing to hit, or no step to take; a NaN bound is the latter.
    let marches = near < far;
    if vx * vy * vz == 0 || !marches {
        return zeros(client, shape);
    }
    let output = proto::empty(client, shape, f32_storage());
    if w * h == 0 {
        return Ok(output);
    }

    // Camera to world, with the camera's position in voxel coordinates.
    let mut pose = crate::gpu_kernels::tsdf::rigid_inverse(camera_pose);
    for row in &mut pose[..3] {
        row[3] = row[3] / voxel_size - 0.5;
    }
    let volume = proto::packed(client, volume);
    launch::run(
        client,
        Kernel::new("tsdf::raycast_kernel"),
        vx + vy + vz,
        CubeCount::new_2d(w.div_ceil(8), h.div_ceil(8)),
        |cubes, grid| unsafe {
            tsdf::raycast_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_2d(8, 8),
                grid,
                volume.clone().into_arg(),
                output.clone().into_arg(),
                rigid_arg(&pose),
                pinhole_arg(*intrinsics),
                w,
                h,
                vx as u32,
                vy as u32,
                vz as u32,
                voxel_size,
                near,
                far,
            )
        },
    );
    Ok(output)
}

// ============================================================================
// Marching cubes
// ============================================================================

/// Cells of a row that one cube handles, one per unit: the most that WebGPU
/// guarantees. Blocks of 64 took half as long again.
const MC_BLOCK: usize = 256;

/// The triangle table with a case in two words: 15 edge numbers of four bits,
/// then the number of triangles.
fn packed_triangle_table() -> [u32; 512] {
    std::array::from_fn(|word| {
        let case = word / 2;
        (0..8).fold(0, |packed, i| {
            let at = word % 2 * 8 + i;
            let nibble = if at == 15 {
                tables::TRI_COUNT[case]
            } else {
                // The filler, -1, is never read.
                tables::TRI_TABLE[case * 16 + at] as u32 & 15
            };
            packed | nibble << (4 * i)
        })
    })
}

mod mesh {
    use super::*;
    use tsdf::Voxel;

    /// Marks a voxel column of [`load_cases`] that has an unobserved voxel.
    const UNSEEN: u32 = 1 << 16;

    /// Marching cubes case of each cell in a block of a row, and 0, the case
    /// without triangles, for the cells past the end of the row or with an
    /// unobserved corner.
    ///
    /// The four voxels with the same x are read once and shared by the cells on
    /// their two sides, as bits 0 to 7 for the cell on the right and 8 to 15
    /// for the one on the left. Every unit of the cube has to call this.
    #[cube]
    fn load_cases(
        voxels: &Tensor<Voxel>,
        columns: &mut Shared<[u32]>,
        row: usize,
        first: usize,
        vol_x: usize,
        plane: usize,
        iso: f32,
    ) -> u32 {
        let unit = UNIT_POS as usize;
        let mut i = unit;
        while i <= MC_BLOCK {
            let mut column = UNSEEN.runtime();
            if first + i < vol_x {
                let at = row + first + i;
                let near = voxels[at];
                let up = voxels[at + vol_x];
                let far = voxels[at + plane];
                let far_up = voxels[at + plane + vol_x];
                if near.extract(1usize) > 0.0f32
                    && up.extract(1usize) > 0.0f32
                    && far.extract(1usize) > 0.0f32
                    && far_up.extract(1usize) > 0.0f32
                {
                    // Corners 0, 3, 4, 7 of one cell and 1, 2, 5, 6 of the other.
                    column = select(near.extract(0usize) < iso, 0x0201u32, 0u32)
                        | select(up.extract(0usize) < iso, 0x0408u32, 0u32)
                        | select(far.extract(0usize) < iso, 0x2010u32, 0u32)
                        | select(far_up.extract(0usize) < iso, 0x4080u32, 0u32);
                }
            }
            columns[i] = column;
            i += MC_BLOCK;
        }
        sync_cube();
        let left = columns[unit];
        let right = columns[unit + 1];
        select(
            (left | right) & UNSEEN == 0u32,
            (left & 0xffu32) | ((right >> 8u32) & 0xffu32),
            0u32,
        )
    }

    #[cube]
    fn triangles_of(table: &Tensor<u32>, case: u32) -> u32 {
        table[case as usize * 2 + 1] >> 28u32
    }

    /// Triangles in each block of cells.
    #[cube(launch_unchecked)]
    pub fn count_kernel(
        grid: Grid,
        voxels: &Tensor<Voxel>,
        table: &Tensor<u32>,
        counts: &mut Tensor<u32>,
        vol_x: usize,
        vol_y: usize,
        blocks_per_row: usize,
        iso: f32,
    ) {
        let mut columns = Shared::<[u32]>::new_slice(MC_BLOCK + 1);
        let sum = Shared::<Atomic<u32>>::new();
        if UNIT_POS == 0u32 {
            sum.store(0u32);
        }
        let row = (grid.cube_z() as usize * vol_y + grid.cube_y() as usize) * vol_x;
        let first = grid.cube_x() as usize * MC_BLOCK;
        let case = load_cases(voxels, &mut columns, row, first, vol_x, vol_x * vol_y, iso);
        let triangles = triangles_of(table, case);
        if triangles > 0u32 {
            sum.fetch_add(triangles);
        }
        sync_cube();
        if UNIT_POS == 0u32 {
            let block = (grid.cube_z() as usize * (vol_y - 1) + grid.cube_y() as usize)
                * blocks_per_row
                + grid.cube_x() as usize;
            counts[block] = sum.load();
        }
    }

    #[cube]
    fn mix(a: u32, b: u32, mu: f32) -> f32 {
        a as f32 + mu * (b as f32 - a as f32)
    }

    /// Emit the triangles of the listed blocks, each at its place in the order
    /// of the cells. `blocks` holds pairs of a block and the number of
    /// triangles before it.
    #[cube(launch_unchecked)]
    pub fn emit_kernel(
        grid: Grid,
        voxels: &Tensor<Voxel>,
        table: &Tensor<u32>,
        blocks: &Tensor<u32>,
        vertices: &mut Tensor<Vector<f32, Const<4>>>,
        num_blocks: usize,
        num_triangles: u32,
        vol_x: usize,
        vol_y: usize,
        blocks_per_row: usize,
        voxel_size: f32,
        iso: f32,
    ) {
        let cube = grid.cube();
        let live = cube < num_blocks;
        // Surplus cubes repeat the first block without writing it.
        let entry = select(live, cube, 0usize);
        let block = blocks[2 * entry] as usize;
        let first = block % blocks_per_row * MC_BLOCK;
        let y = block / blocks_per_row % (vol_y - 1);
        let z = block / blocks_per_row / (vol_y - 1);
        let plane = vol_x * vol_y;
        let row = z * plane + y * vol_x;

        let mut columns = Shared::<[u32]>::new_slice(MC_BLOCK + 1);
        let mut counts = Shared::<[u32]>::new_slice(MC_BLOCK);
        let unit = UNIT_POS as usize;
        let case = load_cases(voxels, &mut columns, row, first, vol_x, plane, iso);
        let triangles = triangles_of(table, case);
        counts[unit] = triangles;
        sync_cube();

        if live && triangles > 0u32 {
            let mut at = blocks[2 * entry + 1];
            for before in 0..unit {
                at += counts[before];
            }
            let x = first + unit;
            let words = case as usize * 2;
            let mut corner = Array::<f32>::new(9usize);
            for t in 0..triangles {
                if at + t < num_triangles {
                    #[unroll]
                    for v in 0usize..3 {
                        let nibble = t * 3u32 + v as u32;
                        let word = table[words + (nibble / 8u32) as usize];
                        let edge = (word >> (nibble % 8u32 * 4u32)) & 15u32;
                        // The corners an edge joins: 0-1-2-3-0 around the near
                        // face, 4-5-6-7-4 around the far one, then across.
                        let a = edge & 7u32;
                        let around = (edge & 4u32) | ((edge + 1u32) & 3u32);
                        let b = select(edge < 8u32, around, a + 4u32);
                        // Corners 0-1-2-3 are at x = 0, 1, 1, 0 and
                        // y = 0, 0, 1, 1.
                        let ax = ((a + 1u32) >> 1u32) & 1u32;
                        let ay = (a >> 1u32) & 1u32;
                        let az = a >> 2u32;
                        let bx = ((b + 1u32) >> 1u32) & 1u32;
                        let by = (b >> 1u32) & 1u32;
                        let bz = b >> 2u32;
                        let from = row + x;
                        let va = voxels
                            [from + ax as usize + ay as usize * vol_x + az as usize * plane]
                            .extract(0usize);
                        let vb = voxels
                            [from + bx as usize + by as usize * vol_x + bz as usize * plane]
                            .extract(0usize);
                        let eps = 1.0e-5f32;
                        let mut mu = (iso - va) / (vb - va);
                        if (va - iso).abs() < eps {
                            mu = 0.0f32;
                        } else if (vb - iso).abs() < eps {
                            mu = 1.0f32;
                        } else if (va - vb).abs() < eps {
                            mu = 0.0f32;
                        }
                        corner[v * 3] = (x as f32 + mix(ax, bx, mu) + 0.5f32) * voxel_size;
                        corner[v * 3 + 1] = (y as f32 + mix(ay, by, mu) + 0.5f32) * voxel_size;
                        corner[v * 3 + 2] = (z as f32 + mix(az, bz, mu) + 0.5f32) * voxel_size;
                    }

                    let ux = corner[3] - corner[0];
                    let uy = corner[4] - corner[1];
                    let uz = corner[5] - corner[2];
                    let vx = corner[6] - corner[0];
                    let vy = corner[7] - corner[1];
                    let vz = corner[8] - corner[2];
                    let nx = uy * vz - uz * vy;
                    let ny = uz * vx - ux * vz;
                    let nz = ux * vy - uy * vx;
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    let flat = len <= 1.0e-10f32;
                    let mut normal = Vector::<f32, Const<4>>::zeroed();
                    normal.insert(0usize, select(flat, 0.0f32, nx / len));
                    normal.insert(1usize, select(flat, 0.0f32, ny / len));
                    normal.insert(2usize, select(flat, 1.0f32, nz / len));
                    let out = ((at + t) * 6u32) as usize;
                    #[unroll]
                    for v in 0usize..3 {
                        let mut position = Vector::<f32, Const<4>>::new(1.0f32);
                        position.insert(0usize, corner[v * 3]);
                        position.insert(1usize, corner[v * 3 + 1]);
                        position.insert(2usize, corner[v * 3 + 2]);
                        vertices[out + 2 * v] = position;
                        vertices[out + 2 * v + 1] = normal;
                    }
                }
            }
        }
    }
}

/// Marching cubes over a TSDF volume, as the CPU backend's
/// `tsdf_extract_mesh`: the same triangles in the same order, cell by cell
/// along x, then y, then z, and the first `max_triangles` of them.
///
/// * `volume`: `[2 * depth, height, width]`, see [`tsdf_integrate`]
///
/// Returns three vertices per triangle with the normal of its plane. A cell
/// with a corner no frame observed (weight 0) is skipped.
///
/// The first pass counts the triangles of each block of 256 cells, the host
/// sums the counts, and the second pass visits only blocks with a surface and
/// writes into a buffer of the exact size.
pub fn tsdf_extract_mesh(
    ctx: &AdvancedContext,
    volume: &TensorHandle,
    voxel_size: f32,
    iso_level: f32,
    max_triangles: u32,
) -> crate::Result<Vec<Vertex>> {
    let client = ctx.client();
    let (vx, vy, vz) = expect_volume(volume, "tsdf_extract_mesh volume")?;
    if vx < 2 || vy < 2 || vz < 2 || max_triangles == 0 {
        return Ok(Vec::new());
    }
    let volume = proto::packed(client, volume);
    let blocks_per_row = (vx - 1).div_ceil(MC_BLOCK);
    let grid = [blocks_per_row, vy - 1, vz - 1];
    if grid.iter().any(|&n| n > proto::MAX_CUBES_PER_DIM as usize) {
        return invalid(format!(
            "tsdf_extract_mesh volume is too large: {:?}",
            volume.shape()
        ));
    }

    let table = tensor_u32(client, &packed_triangle_table());
    let counts = proto::empty(client, vec![grid.iter().product::<usize>()], u32_storage());
    launch::run(
        client,
        Kernel::new("mesh::count_kernel"),
        1,
        CubeCount::new_3d(grid[0] as u32, grid[1] as u32, grid[2] as u32),
        |cubes, grid| unsafe {
            mesh::count_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(MC_BLOCK as u32),
                grid,
                volume.clone().into_arg(),
                table.clone().into_arg(),
                counts.clone().into_arg(),
                vx,
                vy,
                blocks_per_row,
                iso_level,
            )
        },
    );

    let mut blocks = Vec::new();
    let mut total = 0u64;
    for (block, count) in proto::tensor_to_slice_u32(client, &counts)?
        .into_iter()
        .enumerate()
    {
        if count > 0 && total < max_triangles as u64 {
            blocks.extend([block as u32, total as u32]);
        }
        total += count as u64;
    }
    let total = total.min(max_triangles as u64) as usize;
    if total == 0 {
        return Ok(Vec::new());
    }
    let bytes = total * 3 * size_of::<Vertex>();
    let limit = client.properties().memory.max_page_size;
    if bytes as u64 > limit {
        return Err(crate::Error::MemoryError(format!(
            "tsdf_extract_mesh: {total} triangles need {bytes} bytes, the device allocates at most {limit}"
        )));
    }

    let num_blocks = blocks.len() / 2;
    let vertices = proto::empty(client, vec![total * 3, 8], f32_storage());
    let blocks = tensor_u32(client, &blocks);
    launch::run(
        client,
        Kernel::new("mesh::emit_kernel"),
        1,
        cube_grid(num_blocks),
        |cubes, grid| unsafe {
            mesh::emit_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(MC_BLOCK as u32),
                grid,
                volume.clone().into_arg(),
                table.clone().into_arg(),
                blocks.clone().into_arg(),
                vertices.clone().into_arg(),
                num_blocks,
                total as u32,
                vx,
                vy,
                blocks_per_row,
                voxel_size,
                iso_level,
            )
        },
    );
    // Not `tensor_to_slice`, whose `Vec<f32>` would have to be copied again.
    let bytes = client
        .read_one(vertices.handle)
        .map_err(|e| crate::Error::RuntimeError(format!("cubecl readback failed: {e:?}")))?;
    Ok(bytemuck::pod_collect_to_vec(&bytes))
}

// ============================================================================
// Prefix sum and radix sort
// ============================================================================

/// Units of the cubes that scan and sort.
const SORT_CUBE: usize = 256;

/// Elements one unit handles.
const SORT_PER_UNIT: usize = 4;

/// Elements one cube handles.
const SORT_BLOCK: usize = SORT_CUBE * SORT_PER_UNIT;

/// Words of a bit mask over a block.
const SORT_WORDS: usize = SORT_BLOCK / 32;

mod sort {
    use super::*;

    /// Sum of each block of `values`.
    #[cube(launch_unchecked)]
    pub fn block_sum_kernel(
        grid: Grid,
        values: &Tensor<u32>,
        sums: &mut Tensor<u32>,
        num_values: usize,
        num_blocks: usize,
    ) {
        let block = grid.cube();
        if block >= num_blocks {
            terminate!();
        }
        let total = Shared::<Atomic<u32>>::new();
        if UNIT_POS == 0u32 {
            total.store(0u32);
        }
        sync_cube();
        let first = block * SORT_BLOCK + UNIT_POS as usize * SORT_PER_UNIT;
        let mut sum = 0u32;
        #[unroll]
        for i in 0usize..SORT_PER_UNIT {
            if first + i < num_values {
                sum += values[first + i];
            }
        }
        total.fetch_add(sum);
        sync_cube();
        if UNIT_POS == 0u32 {
            sums[block] = total.load();
        }
    }

    /// Replace every value by the sum of those before it in its block, plus
    /// `before[block]` if `carry`.
    #[cube(launch_unchecked)]
    pub fn block_scan_kernel(
        grid: Grid,
        values: &mut Tensor<u32>,
        before: &Tensor<u32>,
        num_values: usize,
        num_blocks: usize,
        #[comptime] carry: bool,
    ) {
        let block = grid.cube();
        if block >= num_blocks {
            terminate!();
        }
        let unit = UNIT_POS as usize;
        let first = block * SORT_BLOCK + unit * SORT_PER_UNIT;
        let mut own = Array::<u32>::new(SORT_PER_UNIT);
        let mut sum = 0u32;
        #[unroll]
        for i in 0usize..SORT_PER_UNIT {
            let mut value = 0u32;
            if first + i < num_values {
                value = values[first + i];
            }
            own[i] = value;
            sum += value;
        }
        // The units form 16 rows of 16: sum up to and including each unit of a
        // row, then over the rows before it.
        let mut sums = Shared::<[u32]>::new_slice(SORT_CUBE);
        let mut upto = Shared::<[u32]>::new_slice(SORT_CUBE);
        sums[unit] = sum;
        sync_cube();
        let row = unit / 16;
        let mut inclusive = 0u32;
        for u in row * 16..unit + 1 {
            inclusive += sums[u];
        }
        upto[unit] = inclusive;
        sync_cube();
        let mut at = inclusive - sum;
        for r in 0..row {
            at += upto[r * 16 + 15];
        }
        if comptime!(carry) {
            at += before[block];
        }
        #[unroll]
        for i in 0usize..SORT_PER_UNIT {
            if first + i < num_values {
                values[first + i] = at;
                at += own[i];
            }
        }
    }

    #[cube]
    fn digit_of(key: u32, shift: u32) -> usize {
        ((key >> shift) & 255u32) as usize
    }

    /// `counts[digit * num_blocks + block]`: how often each digit occurs in
    /// each block of `keys`.
    #[cube(launch_unchecked)]
    pub fn count_digits_kernel(
        grid: Grid,
        keys: &Tensor<u32>,
        counts: &mut Tensor<u32>,
        num_keys: usize,
        num_blocks: usize,
        shift: u32,
    ) {
        let block = grid.cube();
        if block >= num_blocks {
            terminate!();
        }
        let unit = UNIT_POS as usize;
        let bins = Shared::<[Atomic<u32>]>::new_slice(SORT_CUBE);
        bins[unit].store(0u32);
        sync_cube();
        let first = block * SORT_BLOCK + unit * SORT_PER_UNIT;
        #[unroll]
        for i in 0usize..SORT_PER_UNIT {
            if first + i < num_keys {
                bins[digit_of(keys[first + i], shift)].fetch_add(1u32);
            }
        }
        sync_cube();
        counts[unit * num_blocks + block] = bins[unit].load();
    }

    /// Move every key to its place in the order of the digit at `shift`, given
    /// `starts`, the exclusive sum over [`count_digits_kernel`]'s counts.
    ///
    /// The sort is only right if each pass is stable, so a key goes after the
    /// equal digits before it in its block. Their number comes from bit masks:
    /// one per value of the high half of the digit, one per value of the low
    /// half, over the elements of the block. The intersection of two of them
    /// marks the elements with one digit.
    #[cube(launch_unchecked)]
    pub fn scatter_kernel(
        grid: Grid,
        keys: &Tensor<u32>,
        values: &Tensor<u32>,
        starts: &Tensor<u32>,
        out_keys: &mut Tensor<u32>,
        out_values: &mut Tensor<u32>,
        num_keys: usize,
        num_blocks: usize,
        shift: u32,
        #[comptime] with_values: bool,
    ) {
        let block = grid.cube();
        if block >= num_blocks {
            terminate!();
        }
        let unit = UNIT_POS as usize;
        let high = Shared::<[Atomic<u32>]>::new_slice(16 * SORT_WORDS);
        let low = Shared::<[Atomic<u32>]>::new_slice(16 * SORT_WORDS);
        #[unroll]
        for i in 0usize..16 * SORT_WORDS / SORT_CUBE {
            high[i * SORT_CUBE + unit].store(0u32);
            low[i * SORT_CUBE + unit].store(0u32);
        }
        sync_cube();

        let place = unit * SORT_PER_UNIT;
        let first = block * SORT_BLOCK + place;
        // The elements of a unit are in the same word.
        let word = place / 32;
        let bit = place as u32 % 32u32;
        let mut own = Array::<u32>::new(SORT_PER_UNIT);
        #[unroll]
        for i in 0usize..SORT_PER_UNIT {
            if first + i < num_keys {
                let key = keys[first + i];
                own[i] = key;
                let digit = digit_of(key, shift);
                let mask = 1u32 << (bit + i as u32);
                high[(digit / 16) * SORT_WORDS + word].fetch_or(mask);
                low[(digit % 16) * SORT_WORDS + word].fetch_or(mask);
            }
        }
        sync_cube();

        #[unroll]
        for i in 0usize..SORT_PER_UNIT {
            if first + i < num_keys {
                let key = own[i];
                let digit = digit_of(key, shift);
                let h = (digit / 16) * SORT_WORDS;
                let l = (digit % 16) * SORT_WORDS;
                let before = (1u32 << (bit + i as u32)) - 1u32;
                let mut to = starts[digit * num_blocks + block]
                    + (high[h + word].load() & low[l + word].load() & before).count_ones();
                for w in 0..word {
                    to += (high[h + w].load() & low[l + w].load()).count_ones();
                }
                out_keys[to as usize] = key;
                if comptime!(with_values) {
                    out_values[to as usize] = values[first + i];
                }
            }
        }
    }
}

/// Replace each of the `len` values by the sum of the ones before it, modulo
/// 2^32. `values` has to be packed.
fn exclusive_scan(client: &Client, values: &TensorHandle, len: usize) {
    let num_blocks = len.div_ceil(SORT_BLOCK);
    let carry = num_blocks > 1;
    let sums = proto::empty(client, vec![num_blocks.max(1)], u32_storage());
    if carry {
        launch::run(
            client,
            Kernel::new("sort::block_sum_kernel"),
            1,
            cube_grid(num_blocks),
            |cubes, grid| unsafe {
                sort::block_sum_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(SORT_CUBE as u32),
                    grid,
                    values.clone().into_arg(),
                    sums.clone().into_arg(),
                    len,
                    num_blocks,
                )
            },
        );
        exclusive_scan(client, &sums, num_blocks);
    }
    launch::run(
        client,
        Kernel::new("sort::block_scan_kernel").variant(carry as u64),
        1,
        cube_grid(num_blocks),
        |cubes, grid| unsafe {
            sort::block_scan_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(SORT_CUBE as u32),
                grid,
                values.clone().into_arg(),
                sums.clone().into_arg(),
                len,
                num_blocks,
                carry,
            )
        },
    );
}

/// Sort packed keys by their lowest `bits` bits, and the values with them. The
/// order of equal keys is kept. The inputs are left alone.
fn sort_by_low_bits(
    client: &Client,
    keys: &TensorHandle,
    values: Option<&TensorHandle>,
    bits: u32,
) -> (TensorHandle, Option<TensorHandle>) {
    let shape = keys.shape().clone();
    let n = shape.iter().product::<usize>();
    let mut keys = keys.clone();
    let mut values = values.cloned();
    if n < 2 {
        return (keys, values);
    }
    let num_blocks = n.div_ceil(SORT_BLOCK);
    let mut spare: Option<(TensorHandle, TensorHandle)> = None;
    for pass in 0..bits.div_ceil(8) {
        let counts = proto::empty(client, vec![256 * num_blocks], u32_storage());
        launch::run(
            client,
            Kernel::new("sort::count_digits_kernel"),
            1,
            cube_grid(num_blocks),
            |cubes, grid| unsafe {
                sort::count_digits_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(SORT_CUBE as u32),
                    grid,
                    keys.clone().into_arg(),
                    counts.clone().into_arg(),
                    n,
                    num_blocks,
                    8 * pass,
                )
            },
        );
        exclusive_scan(client, &counts, 256 * num_blocks);

        // Two buffers take turns once the inputs are out of the way.
        let (out_keys, out_values) = spare.take().unwrap_or_else(|| {
            let out = |n| proto::empty(client, vec![n], u32_storage());
            (out(n), out(if values.is_some() { n } else { 1 }))
        });
        let in_values = values.as_ref().unwrap_or(&counts);
        launch::run(
            client,
            Kernel::new("sort::scatter_kernel").variant(values.is_some() as u64),
            1,
            cube_grid(num_blocks),
            |cubes, grid| unsafe {
                sort::scatter_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(SORT_CUBE as u32),
                    grid,
                    keys.clone().into_arg(),
                    in_values.clone().into_arg(),
                    counts.clone().into_arg(),
                    out_keys.clone().into_arg(),
                    out_values.clone().into_arg(),
                    n,
                    num_blocks,
                    8 * pass,
                    values.is_some(),
                )
            },
        );
        let old_keys = std::mem::replace(&mut keys, out_keys);
        let old_values = values.replace(out_values.clone());
        if old_values.is_none() {
            values = None;
        }
        if pass > 0 {
            spare = Some((old_keys, old_values.unwrap_or(out_values)));
        }
    }
    let with_shape =
        |t: TensorHandle| TensorHandle::new_contiguous(shape.clone(), t.handle, t.dtype);
    (with_shape(keys), values.map(with_shape))
}

fn expect_u32(tensor: &TensorHandle, what: &str) -> crate::Result<usize> {
    if tensor.dtype != u32_storage().into() {
        return invalid(format!("{what} must be u32, got {:?}", tensor.dtype));
    }
    let n = tensor.shape().iter().product::<usize>();
    if n > i32::MAX as usize {
        return invalid(format!("{what} holds too many elements: {n}"));
    }
    Ok(n)
}

/// Sort `u32` keys in ascending order. The shape of the result is that of the
/// input, which is left alone.
pub fn radix_sort_u32(ctx: &AdvancedContext, keys: &TensorHandle) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    expect_u32(keys, "radix_sort_u32 keys")?;
    let keys = proto::packed(client, keys);
    Ok(sort_by_low_bits(client, &keys, None, 32).0)
}

/// Sort `u32` keys in ascending order and move each value with its key. Values
/// of equal keys stay in their order. The inputs are left alone.
pub fn radix_sort_key_value_u32(
    ctx: &AdvancedContext,
    keys: &TensorHandle,
    values: &TensorHandle,
) -> crate::Result<(TensorHandle, TensorHandle)> {
    let client = ctx.client();
    let n = expect_u32(keys, "radix_sort_key_value_u32 keys")?;
    if expect_u32(values, "radix_sort_key_value_u32 values")? != n {
        return invalid(format!(
            "radix_sort_key_value_u32 needs one value per key, got {:?} and {:?}",
            keys.shape(),
            values.shape()
        ));
    }
    let keys = proto::packed(client, keys);
    let packed = proto::packed(client, values);
    let (keys, sorted) = sort_by_low_bits(client, &keys, Some(&packed), 32);
    let sorted = sorted.expect("values went in");
    let sorted = TensorHandle::new_contiguous(values.shape().clone(), sorted.handle, sorted.dtype);
    Ok((keys, sorted))
}
