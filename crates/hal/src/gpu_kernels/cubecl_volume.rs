//! CubeCL kernels for volumes, point clouds and dense motion.
//!
//! Each function follows the method of the same name of
//! [`crate::context::ComputeContext`] as the CPU backend implements it:
//! argument meaning, layout, rounding and the treatment of NaN. Tensors are
//! row-major `f32` unless a function says otherwise; padded inputs are packed
//! first.

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use cv_core::TensorShape;

use crate::context::Mog2Params;
use crate::cpu::dense_icp::{DENSE_PARTIAL_LEN, DenseIcp, sum_partials};
use crate::gpu_kernels::cubecl_advanced::AdvancedContext;
use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use crate::gpu_kernels::cubecl_proto as proto;
use crate::gpu_kernels::icp::IcpNormalEquations;
use crate::gpu_kernels::marching_cubes::Vertex;
use crate::gpu_kernels::marching_cubes_tables as tables;
use crate::gpu_kernels::optical_flow::{FlowBlurMode, Tvl1Config};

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

/// One row of a matrix with four columns, as kernel scalars.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Row {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

fn row_arg([x, y, z, w]: [f32; 4]) -> RowLaunch {
    RowLaunch::new(x, y, z, w)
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
    // Not `create_from_slice`, which copies the slice twice on the host.
    let handle = client.create(Bytes::from_elems(data.to_vec()));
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
// Dense ICP
// ============================================================================

/// Cubes that a dense ICP step is spread over at most, so that the host has few
/// partial sums to read back.
const DENSE_ICP_CUBES: usize = 256;

mod dense_icp {
    use super::*;

    const SUMS: usize = DENSE_PARTIAL_LEN;
    const UNITS: usize = proto::CUBE_DIM as usize;
    const SHARED: usize = SUMS * UNITS;

    /// Bits of the smallest value that is not finite.
    const INFINITE: u32 = 0x7f80_0000;

    /// Three coordinates and a 0.
    pub type Vec3 = Vector<f32, Const<4>>;

    #[cube]
    pub fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
        let mut v = Vec3::new(0.0f32);
        v.insert(0usize, x);
        v.insert(1usize, y);
        v.insert(2usize, z);
        v
    }

    #[cube]
    pub fn dot(a: Vec3, b: Vec3) -> f32 {
        a.extract(0usize) * b.extract(0usize)
            + a.extract(1usize) * b.extract(1usize)
            + a.extract(2usize) * b.extract(2usize)
    }

    #[cube]
    pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
        let (ax, ay, az) = (a.extract(0usize), a.extract(1usize), a.extract(2usize));
        let (bx, by, bz) = (b.extract(0usize), b.extract(1usize), b.extract(2usize));
        vec3(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
    }

    /// The rotation of `v`.
    #[cube]
    pub fn rotate(pose: &Rigid, v: Vec3) -> Vec3 {
        let (x, y, z) = (v.extract(0usize), v.extract(1usize), v.extract(2usize));
        vec3(
            pose.r00 * x + pose.r01 * y + pose.r02 * z,
            pose.r10 * x + pose.r11 * y + pose.r12 * z,
            pose.r20 * x + pose.r21 * y + pose.r22 * z,
        )
    }

    /// Whether a value is positive and finite. On the bits, because a float
    /// comparison may assume that there is no NaN.
    #[cube]
    pub fn is_positive(v: f32) -> bool {
        let bits = u32::reinterpret(v);
        bits > 0u32 && bits < INFINITE
    }

    /// `v` with length 1, or zero if it has no direction.
    #[cube]
    fn unit(v: Vec3) -> Vec3 {
        let square = dot(v, v);
        let mut out = Vec3::new(0.0f32);
        if is_positive(square) {
            out = v / Vec3::new(square.sqrt());
        }
        out
    }

    /// The point that pixel `(x, y)` sees at depth `z`.
    #[cube]
    pub fn unproject(camera: &Pinhole, x: u32, y: u32, z: f32) -> Vec3 {
        vec3(
            (x as f32 - camera.cx) / camera.fx * z,
            (y as f32 - camera.cy) / camera.fy * z,
            z,
        )
    }

    /// The central-difference normal of a depth image, or zero at its border and
    /// next to a missing depth.
    #[cube]
    pub fn normal(
        depth: &Tensor<f32>,
        camera: &Pinhole,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Vec3 {
        let mut n = Vec3::new(0.0f32);
        if x > 0u32 && y > 0u32 && x + 1u32 < width && y + 1u32 < height {
            let i = (y * width + x) as usize;
            let left = depth[i - 1];
            let right = depth[i + 1];
            let up = depth[i - width as usize];
            let down = depth[i + width as usize];
            if is_positive(left) && is_positive(right) && is_positive(up) && is_positive(down) {
                let dx =
                    unproject(camera, x + 1u32, y, right) - unproject(camera, x - 1u32, y, left);
                let dy = unproject(camera, x, y + 1u32, down) - unproject(camera, x, y - 1u32, up);
                n = unit(cross(dx, dy));
            }
        }
        n
    }

    /// The row `[n, p x n, r]` of source pixel `i`, and whether it has a
    /// correspondence.
    #[cube]
    fn row_of(
        source: &Tensor<f32>,
        target: &Tensor<f32>,
        pose: &Rigid,
        camera: &Pinhole,
        i: u32,
        source_width: u32,
        source_height: u32,
        target_width: u32,
        target_height: u32,
        max_dist_sq: f32,
        cos_max_angle: f32,
        row: &mut Array<f32>,
        #[comptime] has_normals: bool,
    ) -> bool {
        let mut found = false;
        let depth = source[i as usize];
        if is_positive(depth) {
            let x = i % source_width;
            let y = i / source_width;
            let p = rotate(pose, unproject(camera, x, y, depth)) + vec3(pose.t0, pose.t1, pose.t2);
            let pz = p.extract(2usize);
            if pz > 0.0f32 {
                // The nearest target pixel. Compared as floats: the conversion
                // of a negative position gives column or row 0.
                let u = p.extract(0usize) * camera.fx / pz + camera.cx + 0.5f32;
                let v = p.extract(1usize) * camera.fy / pz + camera.cy + 0.5f32;
                if u >= 0.0f32 && v >= 0.0f32 && u < target_width as f32 && v < target_height as f32
                {
                    let tx = u as u32;
                    let ty = v as u32;
                    let at = (ty * target_width + tx) as usize;
                    let target_depth = target[at];
                    if is_positive(target_depth) {
                        let gap = p - unproject(camera, tx, ty, target_depth);
                        if dot(gap, gap) <= max_dist_sq {
                            let n = if has_normals {
                                let plane = (target_width * target_height) as usize;
                                unit(vec3(
                                    target[plane + at],
                                    target[2 * plane + at],
                                    target[3 * plane + at],
                                ))
                            } else {
                                normal(target, camera, tx, ty, target_width, target_height)
                            };
                            let m = rotate(
                                pose,
                                normal(source, camera, x, y, source_width, source_height),
                            );
                            // A missing normal is zero. The sign says which side
                            // a surface was seen from, and a raycast and a depth
                            // difference do not agree on it.
                            if dot(n, n) > 0.0f32
                                && dot(m, m) > 0.0f32
                                && dot(n, m).abs() >= cos_max_angle
                            {
                                let lever = cross(p, n);
                                row[0] = n.extract(0usize);
                                row[1] = n.extract(1usize);
                                row[2] = n.extract(2usize);
                                row[3] = lever.extract(0usize);
                                row[4] = lever.extract(1usize);
                                row[5] = lever.extract(2usize);
                                row[6] = dot(gap, n);
                                found = true;
                            }
                        }
                    }
                }
            }
        }
        found
    }

    /// The sums over an equal share of the source pixels, as row `cube` of
    /// `partials`: the products of the upper triangle of `u u^T` with
    /// `u = [n, p x n, r]`, and the number of correspondences.
    ///
    /// Units take every `units`-th pixel. Each sums into registers, and the cube
    /// adds those up in shared memory.
    #[cube(launch_unchecked)]
    pub fn sums_kernel(
        grid: Grid,
        source: &Tensor<f32>,
        target: &Tensor<f32>,
        partials: &mut Tensor<f32>,
        pose: Rigid,
        camera: Pinhole,
        source_width: u32,
        source_height: u32,
        target_width: u32,
        target_height: u32,
        max_dist_sq: f32,
        cos_max_angle: f32,
        units: u32,
        #[comptime] has_normals: bool,
    ) {
        let mut sums = Array::<f32>::new(SUMS);
        #[unroll]
        for c in 0..SUMS {
            sums[c] = 0.0f32;
        }
        let mut row = Array::<f32>::new(7usize);
        let mut i = grid.unit() as u32;
        while i < source_width * source_height {
            let found = row_of(
                source,
                target,
                &pose,
                &camera,
                i,
                source_width,
                source_height,
                target_width,
                target_height,
                max_dist_sq,
                cos_max_angle,
                &mut row,
                has_normals,
            );
            if found {
                #[unroll]
                for a in 0usize..7 {
                    #[unroll]
                    for b in a..7 {
                        sums[a * 7 - a * (a + 1) / 2 + b] += row[a] * row[b];
                    }
                }
                sums[SUMS - 1] += 1.0f32;
            }
            i += units;
        }

        let mut shared = Shared::<[f32]>::new_slice(SHARED);
        let unit = UNIT_POS as usize;
        #[unroll]
        for c in 0..SUMS {
            shared[c * UNITS + unit] = sums[c];
        }
        sync_cube();
        // One unit per column.
        if unit < SUMS {
            let mut total = 0.0f32;
            for u in 0..UNITS {
                total += shared[unit * UNITS + u];
            }
            partials[grid.cube() * SUMS + unit] = total;
        }
    }
}

/// The normal equations of one dense point-to-plane ICP step, as the CPU
/// backend's [`dense_icp_step`](crate::context::ComputeContext::dense_icp_step).
///
/// * `source_depth`: `[height, width]`
/// * `target`: a depth of the same layout, or `[4, height, width]` with the
///   planes of its normals, which is what [`tsdf_raycast`] returns
/// * `intrinsics`: `[fx, fy, cx, cy]` of both images
/// * `initial_guess`: the transform from the source to the target camera
/// * `max_dist`, `max_angle`: a pair whose points are further apart, or whose
///   normals have a larger angle in radians between them, is dropped
///
/// Images without pixels give a zero system.
///
/// # Errors
///
/// Other shapes, a pose or intrinsics that are not finite, a focal length of 0,
/// or limits that are negative or NaN.
pub fn dense_icp_step(
    ctx: &AdvancedContext,
    source_depth: &TensorHandle,
    target: &TensorHandle,
    intrinsics: &[f32; 4],
    initial_guess: &nalgebra::Matrix4<f32>,
    max_dist: f32,
    max_angle: f32,
) -> crate::Result<IcpNormalEquations> {
    let client = ctx.client();
    let shape = |t: &TensorHandle, name: &str| match t.shape()[..] {
        _ if t.dtype != f32_storage() => invalid(format!("dense_icp_step: {name} must be f32")),
        [h, w] => Ok(TensorShape::new(1, h, w)),
        [c, h, w] => Ok(TensorShape::new(c, h, w)),
        ref other => invalid(format!("dense_icp_step: {name} has shape {other:?}")),
    };
    let Some(step) = DenseIcp::new(
        shape(source_depth, "the source")?,
        shape(target, "the target")?,
        *intrinsics,
        *initial_guess,
        max_dist,
        max_angle,
    )?
    else {
        return Ok(sum_partials([]));
    };

    let (source_w, source_h) = step.source_size;
    let (target_w, target_h) = step.target_size;
    let pixels = source_w * source_h;
    let units = proto::CUBE_DIM as usize;
    let cubes = pixels.div_ceil(units).min(DENSE_ICP_CUBES);
    if pixels + cubes * units > u32::MAX as usize || 4 * target_w * target_h > u32::MAX as usize {
        return invalid("dense_icp_step: the images are too large".into());
    }
    let source = proto::packed(client, source_depth);
    let target = proto::packed(client, target);
    let partials = proto::empty(client, vec![cubes, DENSE_PARTIAL_LEN], f32_storage());
    let pose = std::array::from_fn(|r| std::array::from_fn(|c| initial_guess[(r, c)]));
    launch::run(
        client,
        Kernel::new("dense_icp::sums_kernel").variant(step.has_normals.into()),
        pixels.div_ceil(cubes * units),
        CubeCount::new_1d(cubes as u32),
        |count, grid| unsafe {
            dense_icp::sums_kernel::launch_unchecked(
                client,
                count,
                CubeDim::new_1d(proto::CUBE_DIM),
                grid,
                source.clone().into_arg(),
                target.clone().into_arg(),
                partials.clone().into_arg(),
                rigid_arg(&pose),
                pinhole_arg(step.intrinsics),
                source_w as u32,
                source_h as u32,
                target_w as u32,
                target_h as u32,
                // A shader has no infinity to compare with.
                (step.max_dist * step.max_dist).min(f32::MAX),
                step.cos_max_angle,
                (cubes * units) as u32,
                step.has_normals,
            )
        },
    );
    let sums = proto::tensor_to_slice(client, &partials)?;
    let partials = sums.as_chunks::<DENSE_PARTIAL_LEN>().0;
    Ok(sum_partials(partials.iter().map(|p| p.map(f64::from))))
}

// ============================================================================
// RGB-D odometry
// ============================================================================

mod odometry {
    use super::dense_icp::{cross, dot, is_positive, normal, rotate, unproject, vec3};
    use super::*;

    /// The products of the upper triangle of `u u^T` with `u = [n, p x n, r]`, the
    /// pairs, the points that fall on the target surface, and the source points.
    pub const SUMS: usize = 31;
    const UNITS: usize = proto::CUBE_DIM as usize;
    const SHARED: usize = SUMS * UNITS;

    /// The sums over an equal share of the pixels, as row `cube` of `partials`;
    /// the same distribution as in `dense_icp::sums_kernel`.
    #[cube(launch_unchecked)]
    pub fn sums_kernel(
        grid: Grid,
        source: &Tensor<f32>,
        target: &Tensor<f32>,
        partials: &mut Tensor<f32>,
        pose: Rigid,
        camera: Pinhole,
        width: u32,
        height: u32,
        max_distance: f32,
        units: u32,
    ) {
        let mut sums = Array::<f32>::new(SUMS);
        #[unroll]
        for c in 0..SUMS {
            sums[c] = 0.0f32;
        }
        let mut row = Array::<f32>::new(7usize);
        let mut i = grid.unit() as u32;
        while i < width * height {
            let depth = source[i as usize];
            if is_positive(depth) {
                sums[30] += 1.0f32;
                let q = unproject(&camera, i % width, i / width, depth);
                let p = rotate(&pose, q) + vec3(pose.t0, pose.t1, pose.t2);
                let pz = p.extract(2usize);
                // Points behind the camera have a projection too, but no partner.
                if pz > 0.0f32 {
                    // The nearest pixel. Compared as floats: the conversion of a
                    // negative position gives column or row 0.
                    let u = p.extract(0usize) * camera.fx / pz + camera.cx + 0.5f32;
                    let v = p.extract(1usize) * camera.fy / pz + camera.cy + 0.5f32;
                    if u >= 0.0f32 && v >= 0.0f32 && u < width as f32 && v < height as f32 {
                        let tx = u as u32;
                        let ty = v as u32;
                        let target_depth = target[(ty * width + tx) as usize];
                        if is_positive(target_depth) {
                            let n = normal(target, &camera, tx, ty, width, height);
                            // A missing normal is zero.
                            if dot(n, n) > 0.0f32 {
                                sums[29] += 1.0f32;
                                let gap = p - unproject(&camera, tx, ty, target_depth);
                                let residual = dot(gap, n);
                                if residual.abs() <= max_distance {
                                    let lever = cross(p, n);
                                    row[0] = n.extract(0usize);
                                    row[1] = n.extract(1usize);
                                    row[2] = n.extract(2usize);
                                    row[3] = lever.extract(0usize);
                                    row[4] = lever.extract(1usize);
                                    row[5] = lever.extract(2usize);
                                    row[6] = residual;
                                    #[unroll]
                                    for a in 0usize..7 {
                                        #[unroll]
                                        for b in a..7 {
                                            sums[a * 7 - a * (a + 1) / 2 + b] += row[a] * row[b];
                                        }
                                    }
                                    sums[28] += 1.0f32;
                                }
                            }
                        }
                    }
                }
            }
            i += units;
        }

        let mut shared = Shared::<[f32]>::new_slice(SHARED);
        let unit = UNIT_POS as usize;
        #[unroll]
        for c in 0..SUMS {
            shared[c * UNITS + unit] = sums[c];
        }
        sync_cube();
        // One unit per column.
        if unit < SUMS {
            let mut total = 0.0f32;
            for u in 0..UNITS {
                total += shared[unit * UNITS + u];
            }
            partials[grid.cube() * SUMS + unit] = total;
        }
    }
}

/// Point-to-plane odometry between two depth images `[height, width]` in metres:
/// the pose that takes points of the source camera to the target camera, the share
/// of the source points that have a partner, and the RMS distance of these to the
/// plane of their partner. The same method as the WGSL
/// [`compute_odometry`](crate::gpu_kernels::odometry::compute_odometry).
///
/// * `intrinsics`: `[fx, fy, cx, cy]` of both images
/// * `max_distance`: a source point has a partner if the target surface it falls on
///   is not further away than this
///
/// Missing depths are 0, negative or not finite.
///
/// # Errors
///
/// If the images have other shapes or no pixels, if a number is not finite or a
/// focal length is 0, or if fewer than 100 points have a partner.
pub fn rgbd_odometry(
    ctx: &AdvancedContext,
    source_depth: &TensorHandle,
    target_depth: &TensorHandle,
    intrinsics: &[f32; 4],
    init_transform: &nalgebra::Matrix4<f32>,
    max_distance: f32,
) -> crate::Result<(nalgebra::Matrix4<f32>, f32, f32)> {
    use crate::gpu_kernels::odometry::{SUMS, align, enough_pairs};

    let client = ctx.client();
    let (height, width) = match (&source_depth.shape()[..], &target_depth.shape()[..]) {
        (&[h, w], &[th, tw]) if (h, w) == (th, tw) && h * w > 0 => (h, w),
        (a, b) => return invalid(format!("rgbd_odometry: images of shapes {a:?} and {b:?}")),
    };
    if source_depth.dtype != f32_storage() || target_depth.dtype != f32_storage() {
        return invalid("rgbd_odometry: the depths must be f32".into());
    }
    let numbers = intrinsics.iter().chain(init_transform.iter());
    if !numbers.chain([&max_distance]).all(|v| v.is_finite())
        || intrinsics[0] == 0.0
        || intrinsics[1] == 0.0
    {
        return invalid("rgbd_odometry: the intrinsics, the pose or the limit".into());
    }
    let pixels = width * height;
    let units = proto::CUBE_DIM as usize;
    let cubes = pixels.div_ceil(units).min(DENSE_ICP_CUBES);
    if pixels + cubes * units > u32::MAX as usize {
        return invalid("rgbd_odometry: the images are too large".into());
    }

    let source = proto::packed(client, source_depth);
    let target = proto::packed(client, target_depth);
    let all_sums = |pose: &nalgebra::Matrix4<f32>| -> crate::Result<[f64; odometry::SUMS]> {
        let partials = proto::empty(client, vec![cubes, odometry::SUMS], f32_storage());
        let rows = std::array::from_fn(|r| std::array::from_fn(|c| pose[(r, c)]));
        launch::run(
            client,
            Kernel::new("odometry::sums_kernel"),
            pixels.div_ceil(cubes * units),
            CubeCount::new_1d(cubes as u32),
            |count, grid| unsafe {
                odometry::sums_kernel::launch_unchecked(
                    client,
                    count,
                    CubeDim::new_1d(proto::CUBE_DIM),
                    grid,
                    source.clone().into_arg(),
                    target.clone().into_arg(),
                    partials.clone().into_arg(),
                    rigid_arg(&rows),
                    pinhole_arg(*intrinsics),
                    width as u32,
                    height as u32,
                    max_distance,
                    (cubes * units) as u32,
                )
            },
        );
        let partials = proto::tensor_to_slice(client, &partials)?;
        let mut sums = [0.0; odometry::SUMS];
        for (i, v) in partials.into_iter().enumerate() {
            sums[i % odometry::SUMS] += f64::from(v);
        }
        Ok(sums)
    };
    // In the order of the shader, where a point beyond the limit costs as much as
    // one at the limit.
    let sums_at = |pose: &nalgebra::Matrix4<f32>| {
        let all = all_sums(pose)?;
        let mut sums = [0.0; SUMS];
        let (mut square, mut product) = (0, 21);
        for a in 0..6 {
            for b in a..7 {
                let to = if b < 6 { &mut square } else { &mut product };
                sums[*to] = all[a * 7 - a * (a + 1) / 2 + b];
                *to += 1;
            }
        }
        sums[27] = all[27] + (all[29] - all[28]) * f64::from(max_distance).powi(2);
        sums[28..].copy_from_slice(&all[28..30]);
        enough_pairs(sums)
    };
    let source_points = all_sums(init_transform)?[30];
    align(init_transform, max_distance, source_points, sums_at)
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

// ============================================================================
// Point clouds
// ============================================================================

/// Children of a node of the tree over a cloud, and points of a leaf.
const TREE_WIDTH: u32 = 8;

/// Most neighbours [`pointcloud_normals`] takes; each number compiles a kernel.
const MAX_NEIGHBOURS: u32 = 64;

mod cloud {
    use super::*;

    /// A homogeneous point.
    pub type Point = Vector<f32, Const<4>>;

    /// Above every squared distance that counts.
    const FAR: f32 = 3.0e38;

    #[cube]
    fn point(x: f32, y: f32, z: f32, w: f32) -> Point {
        let mut p = Point::empty();
        p.insert(0usize, x);
        p.insert(1usize, y);
        p.insert(2usize, z);
        p.insert(3usize, w);
        p
    }

    #[cube(launch_unchecked)]
    pub fn transform_kernel(
        grid: Grid,
        points: &Tensor<Point>,
        output: &mut Tensor<Point>,
        num_points: usize,
        r0: Row,
        r1: Row,
        r2: Row,
        r3: Row,
    ) {
        let i = grid.unit();
        if i >= num_points {
            terminate!();
        }
        let p = points[i];
        output[i] = point(times(r0, p), times(r1, p), times(r2, p), times(r3, p));
    }

    #[cube]
    fn times(row: Row, p: Point) -> f32 {
        row.x * p.extract(0usize)
            + row.y * p.extract(1usize)
            + row.z * p.extract(2usize)
            + row.w * p.extract(3usize)
    }

    /// Whether no coordinate is NaN or infinite, by the bits: a compiler may
    /// assume that a float is neither.
    #[cube]
    fn is_finite(p: Point) -> bool {
        let exponent = 0x7f80_0000u32;
        (u32::reinterpret(p.extract(0usize)) & exponent) != exponent
            && (u32::reinterpret(p.extract(1usize)) & exponent) != exponent
            && (u32::reinterpret(p.extract(2usize)) & exponent) != exponent
    }

    /// Bits whose order as an integer is that of the float.
    #[cube]
    fn ordered(x: f32) -> u32 {
        let bits = u32::reinterpret(x);
        select(bits >> 31u32 == 1u32, !bits, bits | 0x8000_0000u32)
    }

    #[cube]
    fn unordered(bits: u32) -> f32 {
        f32::reinterpret(select(bits >> 31u32 == 1u32, bits & 0x7fff_ffffu32, !bits))
    }

    /// Smallest x, y and z over the finite points in `bounds[0..3]`, largest
    /// ones in `bounds[3..6]`, as [`ordered`] bits.
    #[cube(launch_unchecked)]
    pub fn bounds_kernel(
        grid: Grid,
        points: &Tensor<Point>,
        bounds: &Tensor<Atomic<u32>>,
        num_points: usize,
        num_cubes: usize,
    ) {
        let cube = grid.cube();
        if cube >= num_cubes {
            terminate!();
        }
        // Within the cube first, so that few units contend for the result.
        let own = Shared::<[Atomic<u32>]>::new_slice(6usize);
        if UNIT_POS == 0u32 {
            #[unroll]
            for a in 0usize..3 {
                own[a].store(u32::MAX);
                own[a + 3].store(0u32);
            }
        }
        sync_cube();
        for j in 0usize..SORT_PER_UNIT {
            let i = cube * SORT_BLOCK + UNIT_POS as usize * SORT_PER_UNIT + j;
            if i < num_points {
                let p = points[i];
                if is_finite(p) {
                    #[unroll]
                    for a in 0usize..3 {
                        let bits = ordered(p.extract(a));
                        own[a].fetch_min(bits);
                        own[a + 3].fetch_max(bits);
                    }
                }
            }
        }
        sync_cube();
        if UNIT_POS == 0u32 {
            #[unroll]
            for a in 0usize..3 {
                bounds[a].fetch_min(own[a].load());
                bounds[a + 3].fetch_max(own[a + 3].load());
            }
        }
    }

    /// The low 10 bits of `v`, three places apart.
    #[cube]
    fn spread(v: u32) -> u32 {
        let v = (v | (v << 16u32)) & 0x0300_00ffu32;
        let v = (v | (v << 8u32)) & 0x0300_f00fu32;
        let v = (v | (v << 4u32)) & 0x030c_30c3u32;
        (v | (v << 2u32)) & 0x0924_9249u32
    }

    /// The place of every point on a Z-order curve through its bounding cube,
    /// with `levels` cells along each axis, and its index. Points that are not
    /// finite go to the end.
    #[cube(launch_unchecked)]
    pub fn curve_kernel(
        grid: Grid,
        points: &Tensor<Point>,
        bounds: &Tensor<u32>,
        codes: &mut Tensor<u32>,
        order: &mut Tensor<u32>,
        num_points: usize,
        levels: f32,
    ) {
        let i = grid.unit();
        if i >= num_points {
            terminate!();
        }
        let p = points[i];
        let mut code = 0xffff_ffffu32;
        if is_finite(p) {
            let mut span = 0.0f32;
            #[unroll]
            for a in 0usize..3 {
                span = max(span, unordered(bounds[a + 3]) - unordered(bounds[a]));
            }
            let scale = select(span > 0.0f32, levels / span, 0.0f32);
            code = 0u32;
            #[unroll]
            for a in 0usize..3 {
                let cell = (p.extract(a) - unordered(bounds[a])) * scale;
                let cell = clamp(cell, 0.0f32, levels - 1.0f32) as u32;
                code |= spread(cell) << a as u32;
            }
        }
        codes[i] = code;
        order[i] = i as u32;
    }

    #[cube(launch_unchecked)]
    pub fn gather_kernel(
        grid: Grid,
        points: &Tensor<Point>,
        order: &Tensor<u32>,
        output: &mut Tensor<Point>,
        num_points: usize,
    ) {
        let i = grid.unit();
        if i < num_points {
            output[i] = points[order[i] as usize];
        }
    }

    /// Boxes around each eight points in a row (`leaves`), or around each eight
    /// boxes that start at `first_in`. A box is two vectors, the smallest and
    /// the largest corner. Points that are not finite are left out.
    #[cube(launch_unchecked)]
    pub fn boxes_kernel(
        grid: Grid,
        points: &Tensor<Point>,
        boxes: &mut Tensor<Point>,
        first_in: usize,
        num_in: usize,
        first_out: usize,
        num_out: usize,
        #[comptime] leaves: bool,
    ) {
        let i = grid.unit();
        if i >= num_out {
            terminate!();
        }
        let width = TREE_WIDTH as usize;
        let mut low = Point::new(FAR);
        let mut high = Point::new(-FAR);
        #[unroll]
        for c in 0usize..8 {
            let from = i * width + c;
            if from < num_in {
                if comptime!(leaves) {
                    let p = points[from];
                    if is_finite(p) {
                        low = min(low, p);
                        high = max(high, p);
                    }
                } else {
                    low = min(low, boxes[2 * (first_in + from)]);
                    high = max(high, boxes[2 * (first_in + from) + 1]);
                }
            }
        }
        boxes[2 * (first_out + i)] = low;
        boxes[2 * (first_out + i) + 1] = high;
    }

    #[cube]
    fn norm_sq(x: f32, y: f32, z: f32) -> f32 {
        x * x + y * y + z * z
    }

    /// The nearest points so far, ascending by squared distance.
    #[derive(CubeType)]
    struct Nearest {
        dists: Array<f32>,
        indices: Array<u32>,
    }

    /// Offer the points of a leaf to the list. Between equal distances the
    /// first one offered stays ahead.
    #[cube]
    fn scan_leaf(
        points: &Tensor<Point>,
        num_points: u32,
        leaf: u32,
        p: Point,
        best: &mut Nearest,
        #[comptime] k: usize,
    ) {
        for i in leaf * TREE_WIDTH..min(leaf * TREE_WIDTH + TREE_WIDTH, num_points) {
            let q = points[i as usize];
            let d = norm_sq(
                q.extract(0usize) - p.extract(0usize),
                q.extract(1usize) - p.extract(1usize),
                q.extract(2usize) - p.extract(2usize),
            );
            if d < best.dists[k - 1] {
                let mut slot = (k - 1).runtime();
                while slot > 0 && d < best.dists[slot - 1] {
                    best.dists[slot] = best.dists[slot - 1];
                    best.indices[slot] = best.indices[slot - 1];
                    slot -= 1;
                }
                best.dists[slot] = d;
                best.indices[slot] = i;
            }
        }
    }

    /// Unit normal of the plane through a neighbourhood, the direction its
    /// covariance is smallest in: the closed form of the CPU backend, which
    /// takes it from Geometric Tools' `RobustEigenSymmetric3x3`. +z if there is
    /// no such direction.
    #[cube]
    fn smallest_axis(xx: f32, xy: f32, xz: f32, yy: f32, yz: f32, zz: f32) -> Point {
        let mut normal = point(0.0f32, 0.0f32, 1.0f32, 0.0f32);
        let size = max(max(xx.abs(), yy.abs()), zz.abs());
        let size = max(size, max(max(xy.abs(), xz.abs()), yz.abs()));
        if size >= 1.0e-30f32 {
            let a00 = xx / size;
            let a01 = xy / size;
            let a02 = xz / size;
            let a11 = yy / size;
            let a12 = yz / size;
            let a22 = zz / size;
            let q = (a00 + a11 + a22) / 3.0f32;
            let b00 = a00 - q;
            let b11 = a11 - q;
            let b22 = a22 - q;
            let off = norm_sq(a01, a02, a12);
            let p = ((norm_sq(b00, b11, b22) + 2.0f32 * off) / 6.0f32).sqrt();
            if p >= 1.0e-10f32 {
                let c00 = b11 * b22 - a12 * a12;
                let c01 = a01 * b22 - a12 * a02;
                let c02 = a01 * a12 - b11 * a02;
                let det = (b00 * c00 - a01 * c01 + a02 * c02) / (p * p * p);
                let angle = clamp(det * 0.5f32, -1.0f32, 1.0f32).acos() / 3.0f32;
                let least = q + p * (angle + 2.094_395_1f32).cos() * 2.0f32;
                // The eigenvector is orthogonal to the rows of A - least * I:
                // take the longest of their cross products.
                let d0 = a00 - least;
                let d1 = a11 - least;
                let d2 = a22 - least;
                let mut x = a01 * a12 - a02 * d1;
                let mut y = a02 * a01 - d0 * a12;
                let mut z = d0 * d1 - a01 * a01;
                let mut most = norm_sq(x, y, z);
                let x1 = a01 * d2 - a02 * a12;
                let y1 = a02 * a02 - d0 * d2;
                let z1 = d0 * a12 - a01 * a02;
                let len1 = norm_sq(x1, y1, z1);
                if len1 > most {
                    x = x1;
                    y = y1;
                    z = z1;
                    most = len1;
                }
                let x2 = d1 * d2 - a12 * a12;
                let y2 = a12 * a02 - a01 * d2;
                let z2 = a01 * a12 - d1 * a02;
                let len2 = norm_sq(x2, y2, z2);
                if len2 > most {
                    x = x2;
                    y = y2;
                    z = z2;
                    most = len2;
                }
                let len = most.sqrt();
                if len >= 1.0e-10f32 {
                    normal = point(x / len, y / len, z / len, 0.0f32);
                }
            }
        }
        normal
    }

    /// Normal of every point from its `k` nearest points, itself included.
    ///
    /// `points` is in the order of a space-filling curve, `order` says where
    /// each came from, and `boxes` is the tree of [`boxes_kernel`]. `levels`
    /// holds the first box and the number of boxes of each level, leaves first.
    ///
    /// The points around the own one on the curve fill the list. Then the walk
    /// goes through the tree from left to right and skips every box further
    /// away than the k-th best, so that the result is exact.
    #[cube(launch_unchecked)]
    pub fn normals_kernel(
        grid: Grid,
        points: &Tensor<Point>,
        order: &Tensor<u32>,
        boxes: &Tensor<Point>,
        levels: &Tensor<u32>,
        normals: &mut Tensor<Point>,
        num_points: u32,
        top: u32,
        #[comptime] k: usize,
    ) {
        let i = grid.unit();
        if i >= num_points as usize {
            terminate!();
        }
        let p = points[i];
        let px = p.extract(0usize);
        let py = p.extract(1usize);
        let pz = p.extract(2usize);
        let mut best = Nearest {
            dists: Array::new(k),
            indices: Array::new(k),
        };
        #[unroll]
        for t in 0..k {
            best.dists[t] = FAR;
            best.indices[t] = 0u32;
        }

        if is_finite(p) {
            let own = i as u32 / TREE_WIDTH;
            let from = select(own > 0u32, own, 1u32) - 1u32;
            let to = min(own + 2u32, levels[1]);
            scan_leaf(points, num_points, own, p, &mut best, k);
            for leaf in from..to {
                if leaf != own {
                    scan_leaf(points, num_points, leaf, p, &mut best, k);
                }
            }

            let mut level = top;
            let mut node = 0u32;
            let mut first = levels[2 * level as usize];
            let mut count = levels[2 * level as usize + 1];
            while node < count {
                let at = 2 * (first + node) as usize;
                let low = boxes[at];
                let high = boxes[at + 1];
                let dx = max(low.extract(0usize) - px, px - high.extract(0usize));
                let dy = max(low.extract(1usize) - py, py - high.extract(1usize));
                let dz = max(low.extract(2usize) - pz, pz - high.extract(2usize));
                let d = norm_sq(max(dx, 0.0f32), max(dy, 0.0f32), max(dz, 0.0f32));
                let near = d < best.dists[k - 1];
                if near && level > 0u32 {
                    level -= 1u32;
                    node *= TREE_WIDTH;
                    first = levels[2 * level as usize];
                    count = levels[2 * level as usize + 1];
                } else {
                    if near && (node < from || node >= to) {
                        scan_leaf(points, num_points, node, p, &mut best, k);
                    }
                    node += 1u32;
                    // Past the last child of a node: go on after the node.
                    while level < top && (node % TREE_WIDTH == 0u32 || node >= count) {
                        level += 1u32;
                        node = node.div_ceil(TREE_WIDTH);
                        first = levels[2 * level as usize];
                        count = levels[2 * level as usize + 1];
                    }
                }
            }
        }

        // Relative to the point itself, which keeps the digits that the
        // coordinates of a cloud far from the origin would use up.
        let mut found = 0.0f32;
        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        let mut mz = 0.0f32;
        for t in 0..k {
            if best.dists[t] < FAR {
                let q = points[best.indices[t] as usize];
                found += 1.0f32;
                mx += q.extract(0usize) - px;
                my += q.extract(1usize) - py;
                mz += q.extract(2usize) - pz;
            }
        }
        let mut normal = point(0.0f32, 0.0f32, 1.0f32, 0.0f32);
        if found >= 3.0f32 {
            mx /= found;
            my /= found;
            mz /= found;
            let mut xx = 0.0f32;
            let mut xy = 0.0f32;
            let mut xz = 0.0f32;
            let mut yy = 0.0f32;
            let mut yz = 0.0f32;
            let mut zz = 0.0f32;
            for t in 0..k {
                if best.dists[t] < FAR {
                    let q = points[best.indices[t] as usize];
                    let x = q.extract(0usize) - px - mx;
                    let y = q.extract(1usize) - py - my;
                    let z = q.extract(2usize) - pz - mz;
                    xx += x * x;
                    xy += x * y;
                    xz += x * z;
                    yy += y * y;
                    yz += y * z;
                    zz += z * z;
                }
            }
            normal = smallest_axis(xx, xy, xz, yy, yz, zz);
            // Towards the origin.
            let away = normal.extract(0usize) * px
                + normal.extract(1usize) * py
                + normal.extract(2usize) * pz;
            if away > 0.0f32 {
                normal = -normal;
            }
        }
        normals[order[i] as usize] = normal;
    }
}

/// Number of points of an `[n, 4]` cloud.
fn expect_homogeneous(points: &TensorHandle, what: &str) -> crate::Result<usize> {
    let [n, 4] = points.shape()[..] else {
        return invalid(format!(
            "{what} must be [num_points, 4], got {:?}",
            points.shape()
        ));
    };
    if n > i32::MAX as usize / 4 {
        return invalid(format!("{what} holds too many points: {n}"));
    }
    Ok(n)
}

/// Multiply every point by a 4x4 matrix, as the CPU backend's
/// `pointcloud_transform`.
///
/// * `points`: `[num_points, 4]`, homogeneous
///
/// Returns `[num_points, 4]`; the fourth component is transformed like the
/// others and nothing is divided by it.
pub fn pointcloud_transform(
    ctx: &AdvancedContext,
    points: &TensorHandle,
    transform: &[[f32; 4]; 4],
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let n = expect_homogeneous(points, "pointcloud_transform points")?;
    let output = proto::empty(client, vec![n, 4], f32_storage());
    if n == 0 {
        return Ok(output);
    }
    let points = proto::packed(client, points);
    launch::run(
        client,
        Kernel::new("cloud::transform_kernel"),
        1,
        proto::cubes_for(n),
        |cubes, grid| unsafe {
            cloud::transform_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(proto::CUBE_DIM),
                grid,
                points.clone().into_arg(),
                output.clone().into_arg(),
                n,
                row_arg(transform[0]),
                row_arg(transform[1]),
                row_arg(transform[2]),
                row_arg(transform[3]),
            )
        },
    );
    Ok(output)
}

/// A cloud in the order of a space-filling curve, with a tree of boxes over it.
struct CloudTree {
    points: TensorHandle,
    /// Index of each point in the cloud it came from.
    order: TensorHandle,
    boxes: TensorHandle,
    /// First box and number of boxes of each level, leaves first.
    levels: Vec<u32>,
}

fn build_tree(client: &Client, points: &TensorHandle, n: usize) -> CloudTree {
    let units = CubeDim::new_1d(proto::CUBE_DIM);
    let none = u32::MAX;
    let bounds = tensor_u32(client, &[none, none, none, 0, 0, 0]);
    let num_cubes = n.div_ceil(SORT_BLOCK);
    launch::run(
        client,
        Kernel::new("cloud::bounds_kernel"),
        1,
        cube_grid(num_cubes),
        |cubes, grid| unsafe {
            cloud::bounds_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(SORT_CUBE as u32),
                grid,
                points.clone().into_arg(),
                bounds.clone().into_arg(),
                n,
                num_cubes,
            )
        },
    );

    // Cells need not be finer than the points are dense; 24 bits take one pass
    // of the sort less than 30.
    let bits = if n > 1 << 18 { 10 } else { 8 };
    let codes = proto::empty(client, vec![n], u32_storage());
    let order = proto::empty(client, vec![n], u32_storage());
    launch::run(
        client,
        Kernel::new("cloud::curve_kernel"),
        1,
        proto::cubes_for(n),
        |cubes, grid| unsafe {
            cloud::curve_kernel::launch_unchecked(
                client,
                cubes,
                units.clone(),
                grid,
                points.clone().into_arg(),
                bounds.clone().into_arg(),
                codes.clone().into_arg(),
                order.clone().into_arg(),
                n,
                (1 << bits) as f32,
            )
        },
    );
    let (_, order) = sort_by_low_bits(client, &codes, Some(&order), 3 * bits);
    let order = order.expect("values went in");
    let sorted = proto::empty(client, vec![n, 4], f32_storage());
    launch::run(
        client,
        Kernel::new("cloud::gather_kernel"),
        1,
        proto::cubes_for(n),
        |cubes, grid| unsafe {
            cloud::gather_kernel::launch_unchecked(
                client,
                cubes,
                units.clone(),
                grid,
                points.clone().into_arg(),
                order.clone().into_arg(),
                sorted.clone().into_arg(),
                n,
            )
        },
    );

    let mut levels = Vec::new();
    let (mut total, mut count) = (0, n);
    while levels.is_empty() || count > TREE_WIDTH as usize {
        count = count.div_ceil(TREE_WIDTH as usize);
        levels.extend([total as u32, count as u32]);
        total += count;
    }
    let boxes = proto::empty(client, vec![total, 8], f32_storage());
    let mut from = (0, n);
    for (level, range) in levels.chunks(2).enumerate() {
        let to = (range[0] as usize, range[1] as usize);
        launch::run(
            client,
            Kernel::new("cloud::boxes_kernel").variant((level == 0) as u64),
            1,
            proto::cubes_for(to.1),
            |cubes, grid| unsafe {
                cloud::boxes_kernel::launch_unchecked(
                    client,
                    cubes,
                    units.clone(),
                    grid,
                    sorted.clone().into_arg(),
                    boxes.clone().into_arg(),
                    from.0,
                    from.1,
                    to.0,
                    to.1,
                    level == 0,
                )
            },
        );
        from = to;
    }
    CloudTree {
        points: sorted,
        order,
        boxes,
        levels,
    }
}

/// Normal of every point of a cloud from its `k_neighbors` nearest points, as
/// the CPU backend's `pointcloud_normals`.
///
/// * `points`: `[num_points, 4]`, homogeneous; the fourth component is ignored
/// * `k_neighbors`: the point itself is one of them; at most 64
///
/// Returns `[num_points, 4]`: unit normals towards the origin and a 0. The
/// neighbours are exact. A point has the normal +z if the cloud or
/// `k_neighbors` leaves it fewer than three neighbours, and the z axis that
/// points towards the origin if they all coincide. A point with a NaN or
/// infinite coordinate is no neighbour of any other and gets +z itself.
pub fn pointcloud_normals(
    ctx: &AdvancedContext,
    points: &TensorHandle,
    k_neighbors: u32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let n = expect_homogeneous(points, "pointcloud_normals points")?;
    if n == 0 {
        return Ok(proto::empty(client, vec![0, 4], f32_storage()));
    }
    let k = k_neighbors.min(n as u32);
    if k < 3 {
        let up = [0.0, 0.0, 1.0, 0.0].repeat(n);
        return proto::tensor_from_slice(client, &up, vec![n, 4]);
    }
    if k > MAX_NEIGHBOURS {
        return Err(crate::Error::NotSupported(format!(
            "pointcloud_normals takes at most {MAX_NEIGHBOURS} neighbours, got {k_neighbors}"
        )));
    }
    let points = proto::packed(client, points);
    let tree = build_tree(client, &points, n);
    let normals = proto::empty(client, vec![n, 4], f32_storage());
    let levels = tensor_u32(client, &tree.levels);
    launch::run(
        client,
        Kernel::new("cloud::normals_kernel").variant(k as u64),
        1,
        proto::cubes_for(n),
        |cubes, grid| unsafe {
            cloud::normals_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(proto::CUBE_DIM),
                grid,
                tree.points.clone().into_arg(),
                tree.order.clone().into_arg(),
                tree.boxes.clone().into_arg(),
                levels.clone().into_arg(),
                normals.clone().into_arg(),
                n as u32,
                tree.levels.len() as u32 / 2 - 1,
                k as usize,
            )
        },
    );
    Ok(normals)
}

// ============================================================================
// Voxel-grid downsampling
// ============================================================================

/// Points of a voxel that one launch sums.
const VOXEL_PASS: usize = 1024;

/// `1 / voxel_size` as an `f64`: `mantissa / 2^64 * 2^exponent`, with the top
/// bit of the mantissa set.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Inverse {
    high: u32,
    low: u32,
    exponent: i32,
}

/// `value` is positive and finite.
fn inverse_arg(value: f64) -> InverseLaunch {
    let bits = value.to_bits();
    let (field, fraction) = ((bits >> 52) as i32, bits & ((1 << 52) - 1));
    // The inverse of an `f32` is never a subnormal `f64`.
    let mantissa = (fraction | 1 << 52) << 11;
    InverseLaunch::new((mantissa >> 32) as u32, mantissa as u32, field - 1022)
}

/// How the cells of one axis go into a sort key.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Axis {
    lowest: u32,
    /// One more than the largest cell of a point in a voxel.
    highest: u32,
    shift: u32,
    /// 1, or 0 to leave the axis out.
    used: u32,
}

mod voxels {
    use super::*;

    /// Cell 0 of an axis in [`cells_kernel`]'s output.
    const ZERO: u32 = 0x8000_0000;

    /// `floor(x * inverse)` plus [`ZERO`], as an `f64` product gives it, for a
    /// finite `x`. A cell that does not fit into 32 bits becomes `u32::MAX`.
    ///
    /// The same product in `f32` puts a point near a side of its voxel into the
    /// neighbouring one, and WebGPU has no `f64`: hence integers.
    #[cube]
    fn cell_of(x: f32, inverse: &Inverse) -> u32 {
        let bits = u32::reinterpret(x);
        let fraction = bits & 0x007f_ffffu32;
        let field = (bits >> 23u32) & 255u32;
        let mut cell = ZERO.runtime();
        if field != 0u32 || fraction != 0u32 {
            // |x| = mantissa / 2^32 * 2^exponent, with the top bit set.
            let mut mantissa = (fraction | 0x0080_0000u32) << 8u32;
            let mut exponent = field as i32 - 126i32;
            if field == 0u32 {
                let zeros = fraction.leading_zeros();
                mantissa = fraction << zeros;
                exponent = -117i32 - zeros as i32;
            }
            exponent += inverse.exponent;

            // The 96 bits of the product.
            let mut p0 = mantissa * inverse.low;
            let carried = mantissa.mul_hi(inverse.low);
            let mut p1 = carried + mantissa * inverse.high;
            let mut p2 = mantissa.mul_hi(inverse.high) + select(p1 < carried, 1u32, 0u32);
            if p2 >> 31u32 == 0u32 {
                p2 = (p2 << 1u32) | (p1 >> 31u32);
                p1 = (p1 << 1u32) | (p0 >> 31u32);
                p0 = p0 << 1u32;
                exponent -= 1i32;
            }
            // Round to the 53 bits of an `f64`, half to even: that can lift
            // the product onto the next side.
            let rest = p1 & 0x7ffu32;
            let up = rest > 0x400u32
                || (rest == 0x400u32 && (p0 != 0u32 || (p1 >> 11u32) & 1u32 == 1u32));
            p1 = p1 - rest;
            if up {
                p1 += 0x800u32;
                if p1 == 0u32 {
                    p2 += 1u32;
                    if p2 == 0u32 {
                        p2 = 0x8000_0000u32;
                        exponent += 1i32;
                    }
                }
            }

            if exponent > 31i32 {
                cell = u32::MAX;
            } else {
                let mut whole = 0u32;
                let mut beyond = 1u32;
                if exponent > 0i32 {
                    let e = exponent as u32;
                    whole = p2 >> (32u32 - e);
                    beyond = select((p2 << e) | p1 == 0u32, 0u32, 1u32);
                }
                if bits >> 31u32 == 0u32 {
                    cell = ZERO + whole;
                } else {
                    cell = ZERO - whole - beyond;
                }
            }
        }
        cell
    }

    /// Cells of every point, and in `stats` the smallest and the largest of
    /// each axis, then whether one did not fit. A point that is not finite is
    /// in no voxel; its cells are `u32::MAX`.
    #[cube(launch_unchecked)]
    pub fn cells_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        cells: &mut Tensor<u32>,
        stats: &Tensor<Atomic<u32>>,
        num_points: usize,
        num_cubes: usize,
        inverse: Inverse,
    ) {
        let cube = grid.cube();
        if cube >= num_cubes {
            terminate!();
        }
        let own = Shared::<[Atomic<u32>]>::new_slice(7usize);
        if UNIT_POS == 0u32 {
            #[unroll]
            for a in 0usize..3 {
                own[a].store(u32::MAX);
                own[a + 3].store(0u32);
            }
            own[6].store(0u32);
        }
        sync_cube();
        for j in 0usize..SORT_PER_UNIT {
            let i = cube * SORT_BLOCK + UNIT_POS as usize * SORT_PER_UNIT + j;
            if i < num_points {
                let mut finite = true;
                #[unroll]
                for a in 0usize..3 {
                    let field = u32::reinterpret(points[i * 3 + a]) & 0x7f80_0000u32;
                    finite = finite && field != 0x7f80_0000u32;
                }
                #[unroll]
                for a in 0usize..3 {
                    let mut cell = u32::MAX.runtime();
                    if finite {
                        cell = cell_of(points[i * 3 + a], &inverse);
                        if cell == u32::MAX {
                            own[6].store(1u32);
                        }
                        own[a].fetch_min(cell);
                        own[a + 3].fetch_max(cell);
                    }
                    cells[i * 3 + a] = cell;
                }
            }
        }
        sync_cube();
        if UNIT_POS == 0u32 {
            #[unroll]
            for a in 0usize..3 {
                stats[a].fetch_min(own[a].load());
                stats[a + 3].fetch_max(own[a + 3].load());
            }
            stats[6].fetch_max(own[6].load());
        }
    }

    /// Sort keys: the cells of the axes from `last` down to `first` in `bits`
    /// bits each, x highest. `order[i]` is the point that key `i` belongs to,
    /// or `i` itself if `start`, which also writes the order.
    #[cube(launch_unchecked)]
    pub fn keys_kernel(
        grid: Grid,
        cells: &Tensor<u32>,
        order: &mut Tensor<u32>,
        keys: &mut Tensor<u32>,
        num_points: usize,
        x: Axis,
        y: Axis,
        z: Axis,
        #[comptime] start: bool,
    ) {
        let i = grid.unit();
        if i >= num_points {
            terminate!();
        }
        let mut point = i;
        if comptime!(start) {
            order[i] = i as u32;
        } else {
            point = order[i] as usize;
        }
        keys[i] = place(cells[point * 3], x)
            | place(cells[point * 3 + 1], y)
            | place(cells[point * 3 + 2], z);
    }

    #[cube]
    fn place(cell: u32, axis: Axis) -> u32 {
        // Points in no voxel are beyond the largest cell.
        (min(cell, axis.highest) - axis.lowest) * axis.used << axis.shift
    }

    /// 1 for every point of the order that begins a voxel.
    #[cube(launch_unchecked)]
    pub fn heads_kernel(
        grid: Grid,
        cells: &Tensor<u32>,
        order: &Tensor<u32>,
        heads: &mut Tensor<u32>,
        num_points: usize,
    ) {
        let i = grid.unit();
        if i > num_points {
            terminate!();
        }
        let mut head = 0u32;
        if i < num_points {
            let own = order[i] as usize * 3;
            let mut differs = i == 0;
            if i > 0 {
                let before = order[i - 1] as usize * 3;
                #[unroll]
                for a in 0usize..3 {
                    differs = differs || cells[own + a] != cells[before + a];
                }
            }
            // Only points in no voxel have this cell.
            if differs && cells[own] != u32::MAX {
                head = 1u32;
            }
        }
        heads[i] = head;
    }

    /// Where each voxel starts in the order, from the exclusive sum of
    /// [`heads_kernel`]'s output. The entry after the last voxel is where the
    /// points in no voxel start.
    #[cube(launch_unchecked)]
    pub fn starts_kernel(
        grid: Grid,
        cells: &Tensor<u32>,
        order: &Tensor<u32>,
        voxels: &Tensor<u32>,
        starts: &mut Tensor<u32>,
        num_points: usize,
    ) {
        let i = grid.unit();
        if i >= num_points {
            terminate!();
        }
        let voxel = voxels[i];
        if voxels[i + 1] != voxel {
            starts[voxel as usize] = i as u32;
        }
        let last = i + 1 == num_points;
        if cells[order[i] as usize * 3] != u32::MAX {
            let mut end = last;
            if !last {
                end = cells[order[i + 1] as usize * 3] == u32::MAX;
            }
            if end {
                starts[voxels[num_points] as usize] = i as u32 + 1u32;
            }
        }
    }

    /// The number of voxels in `result[0]`, the most points of one in
    /// `result[1]`.
    #[cube(launch_unchecked)]
    pub fn longest_kernel(
        grid: Grid,
        voxels: &Tensor<u32>,
        starts: &Tensor<u32>,
        result: &Tensor<Atomic<u32>>,
        num_points: usize,
    ) {
        let i = grid.unit();
        let count = voxels[num_points];
        if i == 0 {
            result[0].store(count);
        }
        if i < count as usize {
            let points = starts[i + 1] - starts[i];
            // Few launches reach the atomic once a long voxel was seen.
            if points > result[1].load() {
                result[1].fetch_max(points);
            }
        }
    }

    /// Add up to [`VOXEL_PASS`] points of each voxel from the `from`th on, and
    /// divide by their number in the `last` launch.
    ///
    /// The sum is that of the offsets from the voxel's first point, which are
    /// small and lose few digits.
    #[cube(launch_unchecked)]
    pub fn mean_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        order: &Tensor<u32>,
        starts: &Tensor<u32>,
        output: &mut Tensor<f32>,
        num_voxels: usize,
        from: u32,
        last: u32,
    ) {
        let voxel = grid.unit();
        if voxel >= num_voxels {
            terminate!();
        }
        let start = starts[voxel];
        let end = starts[voxel + 1];
        let first = order[start as usize] as usize * 3;
        let x0 = points[first];
        let y0 = points[first + 1];
        let z0 = points[first + 2];
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        let mut z = 0.0f32;
        for i in min(start + from, end)..min(start + from + VOXEL_PASS as u32, end) {
            let at = order[i as usize] as usize * 3;
            x += points[at] - x0;
            y += points[at + 1] - y0;
            z += points[at + 2] - z0;
        }
        if from > 0u32 {
            x += output[voxel * 3];
            y += output[voxel * 3 + 1];
            z += output[voxel * 3 + 2];
        }
        if last == 1u32 {
            let count = (end - start) as f32;
            x = x0 + x / count;
            y = y0 + y / count;
            z = z0 + z / count;
        }
        output[voxel * 3] = x;
        output[voxel * 3 + 1] = y;
        output[voxel * 3 + 2] = z;
    }
}

/// Order of the points by voxel, x first, then y, then z. Points of a voxel keep
/// their order, and those in no voxel come last. `lowest` and `largest` bound
/// the cells of the others.
fn order_by_voxel(
    client: &Client,
    cells: &TensorHandle,
    lowest: [u32; 3],
    largest: [u32; 3],
    n: usize,
) -> TensorHandle {
    let bits: [u32; 3] = std::array::from_fn(|a| 32 - (largest[a] - lowest[a] + 1).leading_zeros());
    // One sort if a key holds all three cells, else one per axis.
    let sorts: &[&[usize]] = if bits.iter().sum::<u32>() <= 32 {
        &[&[0, 1, 2]]
    } else {
        &[&[2], &[1], &[0]]
    };
    let mut order = proto::empty(client, vec![n], u32_storage());
    for (i, axes) in sorts.iter().enumerate() {
        let start = i == 0;
        let keys = proto::empty(client, vec![n], u32_storage());
        let axis = |a: usize| {
            let used = axes.contains(&a);
            let shift = if used {
                axes.iter().filter(|&&b| b > a).map(|&b| bits[b]).sum()
            } else {
                0
            };
            AxisLaunch::new(lowest[a], largest[a] + 1, shift, used as u32)
        };
        launch::run(
            client,
            Kernel::new("voxels::keys_kernel").variant(start as u64),
            1,
            proto::cubes_for(n),
            |cubes, grid| unsafe {
                voxels::keys_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(proto::CUBE_DIM),
                    grid,
                    cells.clone().into_arg(),
                    order.clone().into_arg(),
                    keys.clone().into_arg(),
                    n,
                    axis(0),
                    axis(1),
                    axis(2),
                    start,
                )
            },
        );
        let width = axes.iter().map(|&a| bits[a]).sum();
        let sorted = sort_by_low_bits(client, &keys, Some(&order), width);
        order = sorted.1.expect("values went in");
    }
    order
}

/// Replace the points of each voxel by their centroid, as
/// `cv_pointcloud::filters::voxel_downsample`.
///
/// * `points`: `[num_points, 3]`
///
/// Returns `[num_voxels, 3]`, ordered by the voxel's x, then y, then z. A point
/// is in voxel `floor(p * (1 / voxel_size))`, the product rounded to `f64` as
/// there, so that the voxels are the same ones. A point with a NaN or infinite
/// coordinate is in none. A `voxel_size` that is not positive and finite gives
/// an empty cloud, and one so small that a voxel's number needs more than 32
/// bits an error.
///
/// Waits for the device twice, for the extent of the cloud and the number of
/// voxels.
pub fn voxel_downsample(
    ctx: &AdvancedContext,
    points: &TensorHandle,
    voxel_size: f32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let [n, 3] = points.shape()[..] else {
        return invalid(format!(
            "voxel_downsample points must be [num_points, 3], got {:?}",
            points.shape()
        ));
    };
    if n >= i32::MAX as usize / 3 {
        return invalid(format!("voxel_downsample got too many points: {n}"));
    }
    let nothing = || Ok(proto::empty(client, vec![0, 3], f32_storage()));
    if n == 0 || !voxel_size.is_finite() || voxel_size <= 0.0 {
        return nothing();
    }
    let points = proto::packed(client, points);
    let units = CubeDim::new_1d(proto::CUBE_DIM);

    let cells = proto::empty(client, vec![n, 3], u32_storage());
    let none = u32::MAX;
    let stats = tensor_u32(client, &[none, none, none, 0, 0, 0, 0]);
    let num_cubes = n.div_ceil(SORT_BLOCK);
    launch::run(
        client,
        Kernel::new("voxels::cells_kernel"),
        1,
        cube_grid(num_cubes),
        |cubes, grid| unsafe {
            voxels::cells_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(SORT_CUBE as u32),
                grid,
                points.clone().into_arg(),
                cells.clone().into_arg(),
                stats.clone().into_arg(),
                n,
                num_cubes,
                inverse_arg(1.0 / f64::from(voxel_size)),
            )
        },
    );
    let stats = proto::tensor_to_slice_u32(client, &stats)?;
    if stats[6] != 0 {
        return invalid(format!(
            "voxel_downsample: a voxel of {voxel_size} is too small for the extent of the cloud"
        ));
    }
    let lowest = [stats[0], stats[1], stats[2]];
    if lowest[0] == none {
        return nothing();
    }
    let order = order_by_voxel(client, &cells, lowest, [stats[3], stats[4], stats[5]], n);

    let voxels = proto::empty(client, vec![n + 1], u32_storage());
    launch::run(
        client,
        Kernel::new("voxels::heads_kernel"),
        1,
        proto::cubes_for(n + 1),
        |cubes, grid| unsafe {
            voxels::heads_kernel::launch_unchecked(
                client,
                cubes,
                units.clone(),
                grid,
                cells.clone().into_arg(),
                order.clone().into_arg(),
                voxels.clone().into_arg(),
                n,
            )
        },
    );
    exclusive_scan(client, &voxels, n + 1);
    let starts = proto::empty(client, vec![n + 1], u32_storage());
    launch::run(
        client,
        Kernel::new("voxels::starts_kernel"),
        1,
        proto::cubes_for(n),
        |cubes, grid| unsafe {
            voxels::starts_kernel::launch_unchecked(
                client,
                cubes,
                units.clone(),
                grid,
                cells.clone().into_arg(),
                order.clone().into_arg(),
                voxels.clone().into_arg(),
                starts.clone().into_arg(),
                n,
            )
        },
    );
    let result = tensor_u32(client, &[0, 0]);
    launch::run(
        client,
        Kernel::new("voxels::longest_kernel"),
        1,
        proto::cubes_for(n),
        |cubes, grid| unsafe {
            voxels::longest_kernel::launch_unchecked(
                client,
                cubes,
                units.clone(),
                grid,
                voxels.clone().into_arg(),
                starts.clone().into_arg(),
                result.clone().into_arg(),
                n,
            )
        },
    );
    let result = proto::tensor_to_slice_u32(client, &result)?;
    let (num_voxels, longest) = (result[0] as usize, result[1] as usize);

    let output = proto::empty(client, vec![num_voxels, 3], f32_storage());
    let passes = longest.div_ceil(VOXEL_PASS);
    for pass in 0..passes {
        launch::run(
            client,
            Kernel::new("voxels::mean_kernel"),
            longest.min(VOXEL_PASS),
            proto::cubes_for(num_voxels),
            |cubes, grid| unsafe {
                voxels::mean_kernel::launch_unchecked(
                    client,
                    cubes,
                    units.clone(),
                    grid,
                    points.clone().into_arg(),
                    order.clone().into_arg(),
                    starts.clone().into_arg(),
                    output.clone().into_arg(),
                    num_voxels,
                    (pass * VOXEL_PASS) as u32,
                    (pass + 1 == passes) as u32,
                )
            },
        );
    }
    Ok(output)
}

// ============================================================================
// Sparse matrix times vector
// ============================================================================

/// Entries of a row that one launch sums.
const SPMV_PASS: usize = 4096;

mod sparse {
    use super::*;

    /// `y = A * x` for a CSR matrix, one unit per row, over the entries
    /// `from..from + SPMV_PASS` of each row. Launches after the first add to
    /// `y`.
    #[cube(launch_unchecked)]
    pub fn spmv_kernel(
        grid: Grid,
        row_ptr: &Tensor<u32>,
        columns: &Tensor<u32>,
        values: &Tensor<f32>,
        x: &Tensor<f32>,
        y: &mut Tensor<f32>,
        num_rows: usize,
        from: u32,
    ) {
        let row = grid.unit();
        if row >= num_rows {
            terminate!();
        }
        let end = row_ptr[row + 1];
        // Not `row_ptr[row] + from`, which could wrap.
        let first = row_ptr[row] + min(from, end - row_ptr[row]);
        let last = first + min(SPMV_PASS as u32, end - first);
        let mut sum = 0.0f32;
        if from > 0u32 {
            sum = y[row];
        }
        for i in first..last {
            sum += values[i as usize] * x[columns[i as usize] as usize];
        }
        y[row] = sum;
    }
}

/// `y = A * x` for a sparse matrix in CSR form, as the CPU backend's `spmv`.
///
/// Row `i` has the entries `row_ptr[i]..row_ptr[i + 1]` of `col_indices` and
/// `values`; an entry that occurs twice counts twice. The elements of `x`, of
/// any shape, are the vector. Returns `[num_rows]`.
pub fn spmv(
    ctx: &AdvancedContext,
    row_ptr: &[u32],
    col_indices: &[u32],
    values: &[f32],
    x: &TensorHandle,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    if row_ptr.is_empty() {
        return invalid("spmv: row_ptr must contain at least one element".into());
    }
    if col_indices.len() != values.len() {
        return invalid(format!(
            "spmv: col_indices ({}) and values ({}) must have equal length",
            col_indices.len(),
            values.len()
        ));
    }
    if row_ptr[0] != 0 || row_ptr[row_ptr.len() - 1] as usize != col_indices.len() {
        return invalid("spmv: row_ptr must start at 0 and end at the number of entries".into());
    }
    if row_ptr.windows(2).any(|p| p[0] > p[1]) {
        return invalid("spmv: row_ptr must be non-decreasing".into());
    }
    let num_columns = x.shape().iter().product::<usize>();
    if col_indices.iter().any(|&c| c as usize >= num_columns) {
        return invalid(format!(
            "spmv: column index out of range (columns = {num_columns})"
        ));
    }
    let num_rows = row_ptr.len() - 1;
    if num_rows == 0 || values.is_empty() {
        return zeros(client, vec![num_rows]);
    }

    let x = proto::packed(client, x);
    let longest = row_ptr.windows(2).map(|p| p[1] - p[0]).max().unwrap_or(0);
    let starts = tensor_u32(client, row_ptr);
    let columns = tensor_u32(client, col_indices);
    let entries = proto::tensor_from_slice(client, values, vec![values.len()])?;
    let y = proto::empty(client, vec![num_rows], f32_storage());
    for from in (0..longest).step_by(SPMV_PASS) {
        launch::run(
            client,
            Kernel::new("sparse::spmv_kernel"),
            values.len().div_ceil(num_rows).min(SPMV_PASS),
            proto::cubes_for(num_rows),
            |cubes, grid| unsafe {
                sparse::spmv_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(proto::CUBE_DIM),
                    grid,
                    starts.clone().into_arg(),
                    columns.clone().into_arg(),
                    entries.clone().into_arg(),
                    x.clone().into_arg(),
                    y.clone().into_arg(),
                    num_rows,
                    from,
                )
            },
        );
    }
    Ok(y)
}

// ============================================================================
// Triangulation
// ============================================================================

mod triangulation {
    use super::*;

    /// Sweeps over the six pairs of columns. `f32` is exhausted after five.
    const SWEEPS: u32 = 7;

    /// One equation of the linear system: `x * last - row`.
    #[cube]
    fn equation(system: &mut Array<f32>, #[comptime] at: usize, x: f32, last: &Row, row: &Row) {
        system[at] = x * last.x - row.x;
        system[at + 1] = x * last.y - row.y;
        system[at + 2] = x * last.z - row.z;
        system[at + 3] = x * last.w - row.w;
    }

    /// Turn columns `p` and `q` of `system` so that they are orthogonal, and
    /// `basis` with them.
    #[cube]
    fn rotate(
        system: &mut Array<f32>,
        basis: &mut Array<f32>,
        #[comptime] p: usize,
        #[comptime] q: usize,
    ) {
        let mut pp = 0.0f32;
        let mut qq = 0.0f32;
        let mut pq = 0.0f32;
        #[unroll]
        for r in 0usize..4 {
            let a = system[4 * r + p];
            let b = system[4 * r + q];
            pp += a * a;
            qq += b * b;
            pq += a * b;
        }
        if pq != 0.0f32 {
            let zeta = (qq - pp) / (2.0f32 * pq);
            let size = 1.0f32 / (zeta.abs() + (1.0f32 + zeta * zeta).sqrt());
            let t = select(zeta < 0.0f32, -size, size);
            let c = 1.0f32 / (1.0f32 + t * t).sqrt();
            let s = c * t;
            #[unroll]
            for r in 0usize..4 {
                let a = system[4 * r + p];
                let b = system[4 * r + q];
                system[4 * r + p] = c * a - s * b;
                system[4 * r + q] = s * a + c * b;
                let a = basis[4 * r + p];
                let b = basis[4 * r + q];
                basis[4 * r + p] = c * a - s * b;
                basis[4 * r + q] = s * a + c * b;
            }
        }
    }

    /// The direct linear transform: the right singular vector of the smallest
    /// singular value of four equations, one per image coordinate.
    ///
    /// By one-sided Jacobi rotations. They work on the equations themselves;
    /// the eigenvectors of their normal matrix, which the CPU backend takes in
    /// `f64`, would lose half the digits of an `f32`.
    #[cube(launch_unchecked)]
    pub fn triangulate_kernel(
        grid: Grid,
        left: &Tensor<f32>,
        right: &Tensor<f32>,
        output: &mut Tensor<f32>,
        num_points: usize,
        l0: Row,
        l1: Row,
        l2: Row,
        r0: Row,
        r1: Row,
        r2: Row,
    ) {
        let i = grid.unit();
        if i >= num_points {
            terminate!();
        }
        let mut system = Array::<f32>::new(16usize);
        equation(&mut system, 0usize, left[2 * i], &l2, &l0);
        equation(&mut system, 4usize, left[2 * i + 1], &l2, &l1);
        equation(&mut system, 8usize, right[2 * i], &r2, &r0);
        equation(&mut system, 12usize, right[2 * i + 1], &r2, &r1);
        let mut basis = Array::<f32>::new(16usize);
        #[unroll]
        for e in 0usize..16 {
            basis[e] = comptime!(if e % 5 == 0 { 1.0f32 } else { 0.0f32 }).runtime();
        }
        for _ in 0..SWEEPS {
            rotate(&mut system, &mut basis, 0usize, 1usize);
            rotate(&mut system, &mut basis, 0usize, 2usize);
            rotate(&mut system, &mut basis, 0usize, 3usize);
            rotate(&mut system, &mut basis, 1usize, 2usize);
            rotate(&mut system, &mut basis, 1usize, 3usize);
            rotate(&mut system, &mut basis, 2usize, 3usize);
        }

        // The length of a column is its singular value.
        let mut least = 0.0f32;
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        let mut z = 0.0f32;
        let mut w = 0.0f32;
        #[unroll]
        for c in 0usize..4 {
            let mut length = 0.0f32;
            #[unroll]
            for r in 0usize..4 {
                length += system[4 * r + c] * system[4 * r + c];
            }
            if comptime!(c == 0) || length < least {
                least = length;
                x = basis[c];
                y = basis[4 + c];
                z = basis[8 + c];
                w = basis[12 + c];
            }
        }
        if w.abs() < 1.0e-12f32 {
            w = 1.0f32;
        }
        // Whether NaN gets through the comparisons is up to the runtime.
        let sum = left[2 * i] + left[2 * i + 1] + right[2 * i] + right[2 * i + 1];
        if sum.is_nan() {
            x = sum;
            y = sum;
            z = sum;
        }
        output[3 * i] = x / w;
        output[3 * i + 1] = y / w;
        output[3 * i + 2] = z / w;
    }
}

/// Triangulate points from two views, as the CPU backend's
/// `triangulate_points` and OpenCV's `triangulatePoints`: the point that
/// minimises the algebraic error of the four projection equations.
///
/// * `proj_left`, `proj_right`: 3x4 projection matrices
/// * `points_left`, `points_right`: `[num_points, 2]`, at least one point
///
/// Returns `[num_points, 3]`. It is computed in `f32`, so a point far away in
/// terms of the baseline has fewer digits than on the CPU. A point at infinity
/// is its direction, or lies very far along it. NaN in a coordinate gives NaN.
pub fn triangulate_points(
    ctx: &AdvancedContext,
    proj_left: &[[f32; 4]; 3],
    proj_right: &[[f32; 4]; 3],
    points_left: &TensorHandle,
    points_right: &TensorHandle,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let ([n, 2], [m, 2]) = (&points_left.shape()[..], &points_right.shape()[..]) else {
        return invalid(format!(
            "triangulate_points needs [num_points, 2] twice, got {:?} and {:?}",
            points_left.shape(),
            points_right.shape()
        ));
    };
    if n != m || *n == 0 || *n > i32::MAX as usize / 3 {
        return invalid(format!(
            "triangulate_points: point counts must match and be > 0, got {n} and {m}"
        ));
    }
    let n = *n;
    let left = proto::packed(client, points_left);
    let right = proto::packed(client, points_right);
    let output = proto::empty(client, vec![n, 3], f32_storage());
    launch::run(
        client,
        Kernel::new("triangulation::triangulate_kernel"),
        1,
        proto::cubes_for(n),
        |cubes, grid| unsafe {
            triangulation::triangulate_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(proto::CUBE_DIM),
                grid,
                left.clone().into_arg(),
                right.clone().into_arg(),
                output.clone().into_arg(),
                n,
                row_arg(proj_left[0]),
                row_arg(proj_left[1]),
                row_arg(proj_left[2]),
                row_arg(proj_right[0]),
                row_arg(proj_right[1]),
                row_arg(proj_right[2]),
            )
        },
    );
    Ok(output)
}

// ============================================================================
// Background subtraction
// ============================================================================

/// Most mixtures per pixel [`mog2_update`] takes; each number compiles a kernel.
const MAX_MIXTURES: usize = 64;

/// The rates and limits of [`Mog2Params`], as kernel scalars.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Mixing {
    alpha: f32,
    var_threshold: f32,
    background_ratio: f32,
    var_init: f32,
    var_min: f32,
    var_max: f32,
}

mod mog2 {
    use super::*;

    /// The mixtures of one pixel.
    #[derive(CubeType)]
    struct Mixtures {
        weight: Array<f32>,
        mean: Array<f32>,
        variance: Array<f32>,
    }

    #[cube]
    fn copy(mix: &mut Mixtures, from: usize, to: usize) {
        mix.weight[to] = mix.weight[from];
        mix.mean[to] = mix.mean[from];
        mix.variance[to] = mix.variance[from];
    }

    /// Start a mixture at `at` for a pixel that fits none.
    #[cube]
    fn start(mix: &mut Mixtures, at: usize, pixel: f32, rates: &Mixing) {
        mix.weight[at] = rates.alpha;
        mix.mean[at] = pixel;
        mix.variance[at] = rates.var_init;
    }

    #[cube]
    fn certainty(weight: f32, variance: f32) -> f32 {
        weight / max(variance, 1.0e-10f32)
    }

    /// Classify one pixel per unit and update its mixtures.
    ///
    /// A pixel has weight, mean and variance of `k` mixtures in `model`. If
    /// `adaptive`, only some of them are in use, and their number follows.
    #[cube(launch_unchecked)]
    pub fn update_kernel(
        grid: Grid,
        frame: &Tensor<f32>,
        model: &mut Tensor<f32>,
        mask: &mut Tensor<u32>,
        num_pixels: usize,
        rates: Mixing,
        #[comptime] k: usize,
        #[comptime] adaptive: bool,
    ) {
        let i = grid.unit();
        if i >= num_pixels {
            terminate!();
        }
        let stride = comptime!(if adaptive { 3 * k + 1 } else { 3 * k });
        let base = i * stride;
        let pixel = frame[i];
        let mut mix = Mixtures {
            weight: Array::new(k),
            mean: Array::new(k),
            variance: Array::new(k),
        };
        let mut used = k.runtime();
        if comptime!(adaptive) {
            let stored = model[base + 3 * k];
            used = 1;
            // False for NaN, and clamped before the conversion.
            if stored >= 1.0f32 {
                used = min(stored, k as f32) as usize;
            }
        }
        for m in 0..used {
            mix.weight[m] = model[base + 3 * m];
            mix.mean[m] = model[base + 3 * m + 1];
            mix.variance[m] = model[base + 3 * m + 2];
        }
        let before = used;

        // The first mixture that the pixel fits; background if those before it
        // do not make up the background yet.
        let mut fit = k.runtime();
        let mut foreground = true;
        let mut heavier = 0.0f32;
        for m in 0..used {
            if fit == k && !(mix.weight[m] < 1.0e-5f32) {
                let diff = pixel - mix.mean[m];
                if diff * diff < rates.var_threshold * mix.variance[m] {
                    fit = m;
                    foreground = !(heavier < rates.background_ratio);
                } else {
                    heavier += mix.weight[m];
                }
            }
        }
        mask[i] = select(foreground, 255u32, 0u32);

        let keep = 1.0f32 - rates.alpha;
        if fit < k {
            for m in 0..used {
                let weight = mix.weight[m];
                if m == fit {
                    let rate = rates.alpha / max(weight, 1.0e-5f32);
                    mix.weight[m] = weight + rates.alpha * (1.0f32 - weight);
                    let diff = pixel - mix.mean[m];
                    mix.mean[m] = mix.mean[m] + rate * diff;
                    let variance = mix.variance[m];
                    mix.variance[m] = clamp(
                        variance + rate * (diff * diff - variance),
                        rates.var_min,
                        rates.var_max,
                    );
                } else {
                    mix.weight[m] = weight * keep;
                }
            }
            if comptime!(adaptive) {
                // Drop the mixtures that have become light.
                let mut kept = 0usize;
                for m in 0..used {
                    if mix.weight[m] >= 0.01f32 || m == fit {
                        if kept != m {
                            copy(&mut mix, m, kept);
                        }
                        kept += 1;
                    }
                }
                for m in kept..used {
                    mix.weight[m] = 0.0f32;
                    mix.mean[m] = 0.0f32;
                    mix.variance[m] = 0.0f32;
                }
                used = kept;
            }
        } else if comptime!(adaptive) && used < k {
            for m in 0..used {
                mix.weight[m] = mix.weight[m] * keep;
            }
            start(&mut mix, used, pixel, &rates);
            used += 1;
        } else {
            // Replace the lightest.
            let mut lightest = 0usize;
            let mut least = 2.0f32;
            for m in 0..used {
                if mix.weight[m] < least {
                    least = mix.weight[m];
                    lightest = m;
                }
            }
            if comptime!(adaptive) {
                for m in 0..used {
                    mix.weight[m] = mix.weight[m] * keep;
                }
            }
            start(&mut mix, lightest, pixel, &rates);
        }

        let mut total = 0.0f32;
        for m in 0..used {
            total += mix.weight[m];
        }
        if total > 1.0e-5f32 {
            for m in 0..used {
                mix.weight[m] = mix.weight[m] / total;
            }
        }

        // The most certain mixture first. Insertion sort, stable.
        for m in 1..used {
            let weight = mix.weight[m];
            let mean = mix.mean[m];
            let variance = mix.variance[m];
            let own = certainty(weight, variance);
            let mut at = m;
            while at > 0 && !(certainty(mix.weight[at - 1], mix.variance[at - 1]) >= own) {
                copy(&mut mix, at - 1, at);
                at -= 1;
            }
            mix.weight[at] = weight;
            mix.mean[at] = mean;
            mix.variance[at] = variance;
        }

        // Those not in use stay as they are, except the ones just dropped.
        for m in 0..max(before, used) {
            model[base + 3 * m] = mix.weight[m];
            model[base + 3 * m + 1] = mix.mean[m];
            model[base + 3 * m + 2] = mix.variance[m];
        }
        if comptime!(adaptive) {
            model[base + 3 * k] = used as f32;
        }
    }
}

/// Classify a frame against a background model of Gaussian mixtures and update
/// the model, as the CPU backend's `mog2_update`.
///
/// * `frame`: `[height, width]`
/// * `model`: at least `height * width * stride` values, updated. A pixel holds
///   weight, mean and variance of each of `n_mixtures` mixtures; in adaptive
///   mode of `max_components`, then the number in use. All zero is an empty
///   model
/// * `mask`: at least `height * width` `u32`, set to 255 in the foreground and
///   to 0 elsewhere
///
/// `model` and `mask` are updated in place: other handles on their buffers see
/// the change, except that a tensor with padded rows is replaced by a packed
/// one. At most 64 mixtures.
pub fn mog2_update(
    ctx: &AdvancedContext,
    frame: &TensorHandle,
    model: &mut TensorHandle,
    mask: &mut TensorHandle,
    params: &Mog2Params<f32>,
) -> crate::Result<()> {
    let client = ctx.client();
    let (h, w) = expect_image(frame, "mog2_update frame")?;
    let model_len = model.shape().iter().product();
    let mask_len = expect_u32(mask, "mog2_update mask")?;
    let shape = cv_core::TensorShape::new(1, h, w);
    if !crate::context::validate_mog2(&shape, model_len, mask_len, params)? {
        return Ok(());
    }
    let adaptive = params.adaptive_k != 0;
    let k = if adaptive {
        params.max_components
    } else {
        params.n_mixtures
    } as usize;
    if k > MAX_MIXTURES {
        return Err(crate::Error::NotSupported(format!(
            "mog2_update takes at most {MAX_MIXTURES} mixtures, got {k}"
        )));
    }

    let frame = proto::packed(client, frame);
    *model = proto::packed(client, model);
    *mask = proto::packed(client, mask);
    launch::run(
        client,
        Kernel::new("mog2::update_kernel").variant((2 * k + adaptive as usize) as u64),
        1,
        proto::cubes_for(h * w),
        |cubes, grid| unsafe {
            mog2::update_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(proto::CUBE_DIM),
                grid,
                frame.clone().into_arg(),
                model.clone().into_arg(),
                mask.clone().into_arg(),
                h * w,
                MixingLaunch::new(
                    params.alpha,
                    params.var_threshold,
                    params.background_ratio,
                    params.var_init,
                    params.var_min,
                    params.var_max,
                ),
                k,
                adaptive,
            )
        },
    );
    Ok(())
}

// ============================================================================
// Sparse optical flow
// ============================================================================

/// Units that share the window of one feature.
const LK_CUBE: usize = 64;

/// Largest window [`optical_flow_lk`] takes; each size compiles a kernel.
const LK_MAX_WINDOW: usize = 101;

mod lk {
    use super::*;

    /// Smallest eigenvalue of the normal matrix that counts as texture.
    const MIN_EIGENVALUE: f32 = 1.0e-4;

    /// Coordinates beyond are far outside of every image, and fit an `i32`.
    const FAR: f32 = 1.0e6;

    /// The offsets from a point, ends included, of the pixels of its window
    /// that count along one axis.
    #[derive(CubeType, Clone, Copy)]
    struct Span {
        low: i32,
        high: i32,
    }

    /// The pixels whose samples need nothing but pixels that are `margin` or
    /// more away from the border of an axis of `n` pixels.
    #[cube]
    fn span(first: i32, n: u32, margin: i32, radius: i32) -> Span {
        Span {
            low: max(margin - first, -radius),
            high: min(n as i32 - 2i32 - margin - first, radius),
        }
    }

    #[cube]
    fn area(low_x: i32, high_x: i32, low_y: i32, high_y: i32) -> i32 {
        max(high_x - low_x + 1i32, 0i32) * max(high_y - low_y + 1i32, 0i32)
    }

    #[cube]
    fn mix(a: f32, b: f32, t: f32) -> f32 {
        a * (1.0f32 - t) + b * t
    }

    /// The image `tx`, `ty` to the right of and below the pixel `i`.
    #[cube]
    fn sample(image: &Tensor<f32>, i: u32, w: u32, tx: f32, ty: f32) -> f32 {
        let above = mix(image[i as usize], image[(i + 1u32) as usize], tx);
        let below = mix(image[(i + w) as usize], image[(i + w + 1u32) as usize], tx);
        mix(above, below, ty)
    }

    /// Sums over a window: the normal matrix and the right-hand side.
    #[derive(CubeType, Clone, Copy)]
    struct Sums {
        aa: f32,
        ab: f32,
        bb: f32,
        a: f32,
        b: f32,
    }

    /// Sum over the units of the cube, for all of them. Every unit has to call
    /// this.
    #[cube]
    fn sum(shared: &mut Shared<[f32]>, aa: f32, ab: f32, bb: f32, a: f32, b: f32) -> Sums {
        let unit = UNIT_POS as usize;
        shared[unit] = aa;
        shared[LK_CUBE + unit] = ab;
        shared[2 * LK_CUBE + unit] = bb;
        shared[3 * LK_CUBE + unit] = a;
        shared[4 * LK_CUBE + unit] = b;
        sync_cube();
        // 5 sums of 8 parts of 8 values each, one for each of 40 units.
        let mut eight = 0.0f32;
        if unit < 40 {
            let first = unit / 8 * LK_CUBE + unit % 8 * 8;
            #[unroll]
            for i in 0usize..8 {
                eight += shared[first + i];
            }
        }
        sync_cube();
        if unit < 40 {
            shared[unit] = eight;
        }
        sync_cube();
        let mut sums = Sums {
            aa: 0.0f32,
            ab: 0.0f32,
            bb: 0.0f32,
            a: 0.0f32,
            b: 0.0f32,
        };
        #[unroll]
        for i in 0usize..8 {
            sums.aa += shared[i];
            sums.ab += shared[8 + i];
            sums.bb += shared[16 + i];
            sums.a += shared[24 + i];
            sums.b += shared[32 + i];
        }
        // The next call writes again.
        sync_cube();
        sums
    }

    /// Whether the smaller eigenvalue counts as texture. False for NaN.
    #[cube]
    fn textured(aa: f32, ab: f32, bb: f32) -> bool {
        let det = aa * bb - ab * ab;
        let gap = aa - bb;
        let root = (gap * gap + 4.0f32 * ab * ab).sqrt();
        let larger = 0.5f32 * (aa + bb + root);
        det > 0.0f32 && det < 1.0e37f32 && det >= MIN_EIGENVALUE * larger
    }

    /// One pyramid level of Bouguet's Lucas-Kanade tracker, one cube per
    /// feature.
    ///
    /// The window of `prev` stays around the feature. The window of `next` lies
    /// at the feature plus the flow in `flow`, the guess of the coarser level,
    /// plus the residual `v` found here. Only the pixels that lie in both images
    /// count, at least a fifth of the window. A level that cannot track the
    /// feature passes the guess on, except the finest one, which gives NaN.
    ///
    /// The gradients are turned to the axes of the normal matrix. That makes
    /// its small eigenvalue a sum of squares: as the difference of two large
    /// numbers, `f32` would not tell an edge from a corner.
    #[cube(launch_unchecked)]
    pub fn track_kernel(
        grid: Grid,
        prev: &Tensor<f32>,
        next: &Tensor<f32>,
        points: &Tensor<f32>,
        flow: &mut Tensor<f32>,
        num_points: usize,
        w: u32,
        h: u32,
        scale: f32,
        finest: u32,
        max_iters: u32,
        #[comptime] radius: usize,
        #[comptime] per_unit: usize,
    ) {
        let point = grid.cube();
        if point >= num_points {
            terminate!();
        }
        let px = points[2 * point] * scale;
        let py = points[2 * point + 1] * scale;
        let gx = flow[2 * point];
        let gy = flow[2 * point + 1];
        let side = comptime!(2 * radius + 1);
        let least = comptime!(core::cmp::max(side * side / 5, 1) as i32);
        let r = radius as i32;
        // False for NaN.
        let inside = px >= 0.0f32 && px < FAR && py >= 0.0f32 && py < FAR;
        let px = select(inside, px, 0.0f32);
        let py = select(inside, py, 0.0f32);
        let first_x = px.floor() as i32;
        let first_y = py.floor() as i32;
        // The outermost pixels have no central difference.
        let window_x = span(first_x, w, 1i32, r);
        let window_y = span(first_y, h, 1i32, r);
        let low_x = window_x.low;
        let high_x = window_x.high;
        let low_y = window_y.low;
        let high_y = window_y.high;
        let mut tracked = inside && area(low_x, high_x, low_y, high_y) >= least;

        // Every unit takes each 64th pixel of the window.
        let unit = UNIT_POS as usize;
        let mut before = Array::<f32>::new(per_unit);
        let mut major = Array::<f32>::new(per_unit);
        let mut minor = Array::<f32>::new(per_unit);
        let mut shared = Shared::<[f32]>::new_slice(5 * LK_CUBE);
        let mut aa = 0.0f32;
        let mut ab = 0.0f32;
        let mut bb = 0.0f32;
        let tx = px - px.floor();
        let ty = py - py.floor();
        for i in 0..per_unit {
            let pixel = i * LK_CUBE + unit;
            let dx = (pixel % side) as i32 - r;
            let dy = (pixel / side) as i32 - r;
            before[i] = 0.0f32;
            major[i] = 0.0f32;
            minor[i] = 0.0f32;
            if tracked
                && pixel < side * side
                && dx >= low_x
                && dx <= high_x
                && dy >= low_y
                && dy <= high_y
            {
                // Scharr's filter as in OpenCV: a central difference, smoothed
                // across.
                let at = (first_y + dy) as u32 * w + (first_x + dx) as u32;
                let ul = sample(prev, at - w - 1u32, w, tx, ty);
                let u = sample(prev, at - w, w, tx, ty);
                let ur = sample(prev, at - w + 1u32, w, tx, ty);
                let l = sample(prev, at - 1u32, w, tx, ty);
                let right = sample(prev, at + 1u32, w, tx, ty);
                let dl = sample(prev, at + w - 1u32, w, tx, ty);
                let d = sample(prev, at + w, w, tx, ty);
                let dr = sample(prev, at + w + 1u32, w, tx, ty);
                let falling = dr - ul;
                let rising = ur - dl;
                let ix = (right - l) * 0.3125f32 + (falling + rising) * 0.09375f32;
                let iy = (d - u) * 0.3125f32 + (falling - rising) * 0.09375f32;
                before[i] = sample(prev, at, w, tx, ty);
                major[i] = ix;
                minor[i] = iy;
                aa += ix * ix;
                ab += ix * iy;
                bb += iy * iy;
            }
        }
        let sums = sum(&mut shared, aa, ab, bb, 0.0f32, 0.0f32);

        // The axis (c, s) of the larger eigenvalue. Of the two rows that give
        // it, the one without cancellation.
        let half = 0.5f32 * (sums.aa - sums.bb);
        let root = (half * half + sums.ab * sums.ab).sqrt();
        let mut c = half.abs() + root;
        let mut s = sums.ab;
        if half < 0.0f32 {
            s = c;
            c = sums.ab;
        }
        let length = (c * c + s * s).sqrt();
        c = select(length > 0.0f32, c / length, 1.0f32);
        s = select(length > 0.0f32, s / length, 0.0f32);
        aa = 0.0f32;
        ab = 0.0f32;
        bb = 0.0f32;
        for i in 0..per_unit {
            let a = c * major[i] + s * minor[i];
            let b = c * minor[i] - s * major[i];
            major[i] = a;
            minor[i] = b;
            aa += a * a;
            ab += a * b;
            bb += b * b;
        }
        let sums = sum(&mut shared, aa, ab, bb, 0.0f32, 0.0f32);
        tracked = tracked && textured(sums.aa, sums.ab, sums.bb);

        let mut vx = 0.0f32;
        let mut vy = 0.0f32;
        let mut last_x = 0.0f32;
        let mut last_y = 0.0f32;
        let mut live = tracked;
        // A finished cube still goes round, which costs next to nothing:
        // WebGPU allows a barrier only where all units surely arrive.
        for iteration in 0..max_iters {
            let cx = px + gx + vx;
            let cy = py + gy + vy;
            // False for NaN.
            let near = cx.abs() < FAR && cy.abs() < FAR;
            let cx = select(near, cx, -FAR);
            let cy = select(near, cy, -FAR);
            let first_x = cx.floor() as i32;
            let first_y = cy.floor() as i32;
            let there_x = span(first_x, w, 0i32, r);
            let there_y = span(first_y, h, 0i32, r);
            let left = max(low_x, there_x.low);
            let right = min(high_x, there_x.high);
            let top = max(low_y, there_y.low);
            let bottom = min(high_y, there_y.high);
            if live && area(left, right, top, bottom) < least {
                tracked = false;
                live = false;
            }
            aa = 0.0f32;
            ab = 0.0f32;
            bb = 0.0f32;
            let mut rhs_a = 0.0f32;
            let mut rhs_b = 0.0f32;
            if live {
                let tx = cx - cx.floor();
                let ty = cy - cy.floor();
                for i in 0..per_unit {
                    let pixel = i * LK_CUBE + unit;
                    let dx = (pixel % side) as i32 - r;
                    let dy = (pixel / side) as i32 - r;
                    if pixel < side * side && dx >= left && dx <= right && dy >= top && dy <= bottom
                    {
                        let at = (first_y + dy) as u32 * w + (first_x + dx) as u32;
                        let less = before[i] - sample(next, at, w, tx, ty);
                        aa += major[i] * major[i];
                        ab += major[i] * minor[i];
                        bb += minor[i] * minor[i];
                        rhs_a += less * major[i];
                        rhs_b += less * minor[i];
                    }
                }
            }
            let sums = sum(&mut shared, aa, ab, bb, rhs_a, rhs_b);
            if live && !textured(sums.aa, sums.ab, sums.bb) {
                tracked = false;
                live = false;
            }
            if live {
                let det = sums.aa * sums.bb - sums.ab * sums.ab;
                let da = (sums.bb * sums.a - sums.ab * sums.b) / det;
                let db = (sums.aa * sums.b - sums.ab * sums.a) / det;
                let dx = c * da - s * db;
                let dy = s * da + c * db;
                vx += dx;
                vy += dy;
                if dx * dx + dy * dy < 1.0e-4f32 {
                    live = false;
                } else if iteration > 0u32
                    && (dx + last_x).abs() < 0.01f32
                    && (dy + last_y).abs() < 0.01f32
                {
                    // A step that undoes the one before: the minimum lies
                    // between them.
                    vx -= 0.5f32 * dx;
                    vy -= 0.5f32 * dy;
                    live = false;
                }
                last_x = dx;
                last_y = dy;
            }
        }
        if !tracked {
            vx = 0.0f32;
            vy = 0.0f32;
        }

        if unit == 0 {
            let mut x = gx + vx;
            let mut y = gy + vy;
            if finest == 0u32 {
                x = 2.0f32 * x;
                y = 2.0f32 * y;
            } else if !tracked {
                x = f32::reinterpret(0x7fc0_0000u32);
                y = x;
            }
            flow[2 * point] = x;
            flow[2 * point + 1] = y;
        }
    }
}

/// Track features from one image to the next with the pyramidal Lucas-Kanade
/// method, as the CPU backend's `optical_flow_lk`.
///
/// * `prev_pyramid`, `next_pyramid`: images `[height, width]`, the finest level
///   first, each level half the size of the one before
/// * `points`: `(x, y)` in the finest level
/// * `window_size`: side of the square window, rounded up to an odd number; at
///   most 101
///
/// Returns the new position of each point, NaN for one that was lost: outside of
/// one of the images, with too little texture around it, or with less than a
/// fifth of its window in both images.
///
/// Image values are taken as they are. The texture threshold is absolute, so
/// images in `0..1` lose more points than the same ones in `0..255`.
pub fn optical_flow_lk(
    ctx: &AdvancedContext,
    prev_pyramid: &[TensorHandle],
    next_pyramid: &[TensorHandle],
    points: &[[f32; 2]],
    window_size: usize,
    max_iters: u32,
) -> crate::Result<Vec<[f32; 2]>> {
    let client = ctx.client();
    let levels = prev_pyramid.len();
    if levels == 0 || levels != next_pyramid.len() || levels > 31 {
        return invalid(format!(
            "optical_flow_lk needs two pyramids of the same 1 to 31 levels, got {levels} and {}",
            next_pyramid.len()
        ));
    }
    let mut images = Vec::new();
    for (level, (prev, next)) in prev_pyramid.iter().zip(next_pyramid).enumerate() {
        let (h, w) = expect_image(prev, "optical_flow_lk image")?;
        if expect_image(next, "optical_flow_lk image")? != (h, w) || w == 0 || h == 0 {
            return invalid(format!(
                "optical_flow_lk: level {level} has a prev of {:?} and a next of {:?}",
                prev.shape(),
                next.shape()
            ));
        }
        images.push((
            proto::packed(client, prev),
            proto::packed(client, next),
            w,
            h,
        ));
    }
    let radius = window_size / 2;
    let side = 2 * radius + 1;
    if side > LK_MAX_WINDOW {
        return Err(crate::Error::NotSupported(format!(
            "optical_flow_lk takes windows up to {LK_MAX_WINDOW}, got {window_size}"
        )));
    }
    if points.is_empty() {
        return Ok(Vec::new());
    }

    let n = points.len();
    let start = proto::tensor_from_slice(client, points.as_flattened(), vec![n, 2])?;
    let flow = zeros(client, vec![n, 2])?;
    let per_unit = (side * side).div_ceil(LK_CUBE);
    for (level, (prev, next, w, h)) in images.iter().enumerate().rev() {
        launch::run(
            client,
            Kernel::new("lk::track_kernel").variant(radius as u64),
            max_iters.max(1) as usize,
            cube_grid(n),
            |cubes, grid| unsafe {
                lk::track_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(LK_CUBE as u32),
                    grid,
                    prev.clone().into_arg(),
                    next.clone().into_arg(),
                    start.clone().into_arg(),
                    flow.clone().into_arg(),
                    n,
                    *w as u32,
                    *h as u32,
                    1.0 / (1u32 << level) as f32,
                    (level == 0) as u32,
                    max_iters,
                    radius,
                    per_unit,
                )
            },
        );
    }
    let flow = proto::tensor_to_slice(client, &flow)?;
    let (_, _, w, h) = images[0];
    // Also false for NaN.
    let inside = |[x, y]: [f32; 2]| x >= 0.0 && x < w as f32 && y >= 0.0 && y < h as f32;
    let track = |(p, f): (&[f32; 2], &[f32])| {
        let to = [p[0] + f[0], p[1] + f[1]];
        if inside(*p) && inside(to) {
            to
        } else {
            [f32::NAN; 2]
        }
    };
    Ok(points.iter().zip(flow.chunks_exact(2)).map(track).collect())
}

// ============================================================================
// Dense optical flow
// ============================================================================

/// Levels of a pyramid, and planar flow `[2, h, w]`.
mod flow {
    use super::*;

    #[derive(CubeType, Clone, Copy)]
    pub struct Between {
        pub low: u32,
        pub high: u32,
        pub part: f32,
    }

    /// Where pixel `i` of a line of any length lies in a line of `len` pixels
    /// that is `ratio` times as long, with half-pixel centres.
    #[cube]
    pub fn between(i: u32, ratio: f32, len: u32) -> Between {
        let at = max((i as f32 + 0.5f32) * ratio - 0.5f32, 0.0f32);
        let low = min(at as u32, len - 1u32);
        let high = min(low + 1u32, len - 1u32);
        Between {
            low,
            high,
            part: select(high > low, at - low as f32, 0.0f32),
        }
    }

    /// Mirror a coordinate at the outermost pixels, as `BORDER_REFLECT_101`.
    #[cube]
    fn mirrored(i: i32, len: u32) -> u32 {
        let period = max(2u32 * (len - 1u32), 1u32);
        let i = i.abs() as u32 % period;
        select(i < len, i, period - i)
    }

    /// Blur the lines of an image and resample them to another length.
    ///
    /// Only what the resampling reads is blurred. `taps` has an odd number of
    /// weights with a zero in front and behind, so that the weights for two
    /// neighbouring pixels are `taps[1..]` and `taps[..len - 1]`.
    #[cube(launch_unchecked)]
    pub fn resample_kernel(
        grid: Grid,
        src: &Tensor<f32>,
        taps: &Tensor<f32>,
        dst: &mut Tensor<f32>,
        num_pixels: usize,
        src_w: u32,
        dst_w: u32,
        len: u32,
        ratio: f32,
        num_taps: u32,
        #[comptime] vertical: bool,
    ) {
        let i = grid.unit();
        if i >= num_pixels {
            terminate!();
        }
        let x = i as u32 % dst_w;
        let y = i as u32 / dst_w;
        let (along, first, step) = if comptime!(vertical) {
            (y, x, src_w)
        } else {
            (x, y * src_w, 1u32.runtime())
        };
        let at = between(along, ratio, len);
        let start = at.low as i32 - (num_taps / 2u32) as i32;
        let mut sum = 0.0f32;
        // No weight is no reason to read a pixel, which may be NaN.
        for j in 0..num_taps + u32::cast_from(at.part > 0.0f32) {
            let weight =
                taps[(j + 1u32) as usize] * (1.0f32 - at.part) + taps[j as usize] * at.part;
            let pixel = first + step * mirrored(start + j as i32, len);
            sum += weight * src[pixel as usize];
        }
        dst[i] = sum;
    }

    /// Take the flow of one level to a finer one, with vectors `gain` times as
    /// long.
    #[cube(launch_unchecked)]
    pub fn enlarge_kernel(
        grid: Grid,
        src: &Tensor<f32>,
        dst: &mut Tensor<f32>,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        gain: f32,
    ) {
        let i = grid.unit() as u32;
        let area = dst_w * dst_h;
        if i >= 2u32 * area {
            terminate!();
        }
        let pixel = i % area;
        let x = between(pixel % dst_w, src_w as f32 / dst_w as f32, src_w);
        let y = between(pixel / dst_w, src_h as f32 / dst_h as f32, src_h);
        let first = i / area * (src_w * src_h);
        let top = first + y.low * src_w;
        let bottom = first + y.high * src_w;
        let above =
            src[(top + x.low) as usize] * (1.0f32 - x.part) + src[(top + x.high) as usize] * x.part;
        let below = src[(bottom + x.low) as usize] * (1.0f32 - x.part)
            + src[(bottom + x.high) as usize] * x.part;
        dst[i as usize] = (above * (1.0f32 - y.part) + below * y.part) * gain;
    }

    #[cube(launch_unchecked)]
    pub fn clear_kernel(grid: Grid, dst: &mut Tensor<f32>, len: usize) {
        let i = grid.unit();
        if i < len {
            dst[i] = 0.0f32;
        }
    }
}

/// Check the two frames of a dense flow method and pack them.
fn flow_frames(
    client: &Client,
    name: &str,
    prev: &TensorHandle,
    next: &TensorHandle,
) -> crate::Result<([TensorHandle; 2], usize, usize)> {
    let (h, w) = expect_image(prev, &format!("{name} frame"))?;
    if expect_image(next, &format!("{name} frame"))? != (h, w) || h == 0 || w == 0 {
        return invalid(format!(
            "{name} needs two frames of the same size, not empty, got {:?} and {:?}",
            prev.shape(),
            next.shape()
        ));
    }
    // Six values per pixel are indexed with 32 bits.
    if h * w > u32::MAX as usize / 8 {
        return invalid(format!("{name}: a frame of {w}x{h} is too large"));
    }
    let frames = [proto::packed(client, prev), proto::packed(client, next)];
    Ok((frames, h, w))
}

/// Blur an image with an odd number of weights and resize it, bilinearly with
/// half-pixel centres.
///
/// `step` is the distance between the pixels taken. By default they are spread
/// over the whole image, as `cv2.resize` does if it is given a size and not a
/// factor.
fn blur_and_resize(
    client: &Client,
    image: &TensorHandle,
    [h, w]: [usize; 2],
    [to_h, to_w]: [usize; 2],
    step: Option<f64>,
    weights: &[f32],
) -> crate::Result<TensorHandle> {
    let padded = [&[0.0], weights, &[0.0]].concat();
    let taps = proto::tensor_from_slice(client, &padded, vec![padded.len()])?;
    let pass = |src: &TensorHandle, shape: [usize; 2], len: usize, vertical: bool| {
        let dst = proto::empty(client, shape.to_vec(), f32_storage());
        let [rows, columns] = shape;
        let src_w = if vertical { columns } else { w };
        let to = if vertical { rows } else { columns };
        launch::run(
            client,
            Kernel::new("flow::resample_kernel").variant(vertical as u64),
            weights.len(),
            proto::cubes_for(rows * columns),
            |cubes, grid| unsafe {
                flow::resample_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(proto::CUBE_DIM),
                    grid,
                    src.clone().into_arg(),
                    taps.clone().into_arg(),
                    dst.clone().into_arg(),
                    rows * columns,
                    src_w as u32,
                    columns as u32,
                    len as u32,
                    step.unwrap_or(len as f64 / to as f64) as f32,
                    weights.len() as u32,
                    vertical,
                )
            },
        );
        dst
    };
    let rows = pass(image, [h, to_w], w, false);
    Ok(pass(&rows, [to_h, to_w], h, true))
}

/// The flow a level of `h x w` starts from: that of the coarser one, with
/// vectors `gain` times as long, or zero.
fn first_flow(
    client: &Client,
    coarse: Option<(TensorHandle, usize, usize)>,
    h: usize,
    w: usize,
    gain: f32,
) -> TensorHandle {
    let start = proto::empty(client, vec![2, h, w], f32_storage());
    let cubes = proto::cubes_for(2 * h * w);
    let cube = CubeDim::new_1d(proto::CUBE_DIM);
    match coarse {
        Some((coarse, from_h, from_w)) => launch::run(
            client,
            Kernel::new("flow::enlarge_kernel"),
            1,
            cubes,
            |cubes, grid| unsafe {
                flow::enlarge_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    coarse.clone().into_arg(),
                    start.clone().into_arg(),
                    from_w as u32,
                    from_h as u32,
                    w as u32,
                    h as u32,
                    gain,
                )
            },
        ),
        None => launch::run(
            client,
            Kernel::new("flow::clear_kernel"),
            1,
            cubes,
            |cubes, grid| unsafe {
                flow::clear_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    start.clone().into_arg(),
                    2 * h * w,
                )
            },
        ),
    };
    start
}

/// After OpenCV's `optflowgf.cpp` (Apache-2.0).
mod farneback_flow {
    use super::*;

    /// The inverse of the normal matrix of the fit, without what is zero.
    #[derive(CubeType, CubeLaunch, Clone, Copy)]
    pub struct Fit {
        /// Of `x` and of `y`.
        pub linear: f32,
        /// Between `1` and `x^2`, and `1` and `y^2`.
        pub mixed: f32,
        /// Of `x^2` and of `y^2`.
        pub square: f32,
        /// Of `x y`.
        pub cross: f32,
    }

    /// Sums over a column of the window: of `f`, `f y` and `f y^2`, weighted.
    /// `taps` has the weights of `1`, `y` and `y^2` for `y = 0..=n`.
    #[cube(launch_unchecked)]
    pub fn columns_kernel(
        grid: Grid,
        image: &Tensor<f32>,
        taps: &Tensor<f32>,
        sums: &mut Tensor<f32>,
        w: u32,
        h: u32,
        n: u32,
    ) {
        let i = grid.unit() as u32;
        if i >= w * h {
            terminate!();
        }
        let x = i % w;
        let y = i / w;
        let mut one = image[i as usize] * taps[0];
        let mut first = 0.0f32;
        let mut second = 0.0f32;
        for k in 1..n + 1u32 {
            let above = image[((y - min(y, k)) * w + x) as usize];
            let below = image[(min(y + k, h - 1u32) * w + x) as usize];
            let tap = 3 * k as usize;
            one += (above + below) * taps[tap];
            first += (below - above) * taps[tap + 1];
            second += (above + below) * taps[tap + 2];
        }
        let out = 3 * i as usize;
        sums[out] = one;
        sums[out + 1] = first;
        sums[out + 2] = second;
    }

    /// Fit `f(p + d) = c + b d + d A d` to every pixel. Gives `b_x`, `b_y`,
    /// `A_xx`, `A_yy` and `2 A_xy`.
    #[cube(launch_unchecked)]
    pub fn fit_kernel(
        grid: Grid,
        sums: &Tensor<f32>,
        taps: &Tensor<f32>,
        poly: &mut Tensor<f32>,
        w: u32,
        h: u32,
        n: u32,
        fit: Fit,
    ) {
        let i = grid.unit() as u32;
        if i >= w * h {
            terminate!();
        }
        let x = i % w;
        let row = i - x;
        let here = 3 * i as usize;
        let mut one = sums[here] * taps[0];
        let mut by_y = sums[here + 1] * taps[0];
        let mut by_yy = sums[here + 2] * taps[0];
        let mut by_x = 0.0f32;
        let mut by_xx = 0.0f32;
        let mut by_xy = 0.0f32;
        for k in 1..n + 1u32 {
            let left = 3 * (row + x - min(x, k)) as usize;
            let right = 3 * (row + min(x + k, w - 1u32)) as usize;
            let tap = 3 * k as usize;
            let both = sums[left] + sums[right];
            one += both * taps[tap];
            by_xx += both * taps[tap + 2];
            by_x += (sums[right] - sums[left]) * taps[tap + 1];
            by_y += (sums[left + 1] + sums[right + 1]) * taps[tap];
            by_xy += (sums[right + 1] - sums[left + 1]) * taps[tap + 1];
            by_yy += (sums[left + 2] + sums[right + 2]) * taps[tap];
        }
        let out = 5 * i as usize;
        poly[out] = by_x * fit.linear;
        poly[out + 1] = by_y * fit.linear;
        poly[out + 2] = one * fit.mixed + by_xx * fit.square;
        poly[out + 3] = one * fit.mixed + by_yy * fit.square;
        poly[out + 4] = by_xy * fit.cross;
    }

    /// Weight of a pixel `i` pixels from the border.
    #[cube]
    fn trust(i: u32) -> f32 {
        select(i < 2u32, 0.14f32, select(i < 5u32, 0.4472f32, 1.0f32))
    }

    /// The normal equations for the flow of every pixel, around the flow so
    /// far: `G_xx`, `G_xy`, `G_yy`, `h_x` and `h_y`.
    #[cube(launch_unchecked)]
    pub fn equations_kernel(
        grid: Grid,
        prev: &Tensor<f32>,
        next: &Tensor<f32>,
        flow: &Tensor<f32>,
        equations: &mut Tensor<f32>,
        w: u32,
        h: u32,
    ) {
        let i = grid.unit() as u32;
        if i >= w * h {
            terminate!();
        }
        let x = i % w;
        let y = i / w;
        let u = flow[i as usize];
        let v = flow[(w * h + i) as usize];
        let own = 5 * i as usize;
        let to_x = x as f32 + u;
        let to_y = y as f32 + v;
        let left = to_x.floor();
        let top = to_y.floor();

        let mut bx = 0.0f32;
        let mut by = 0.0f32;
        let mut xx = prev[own + 2];
        let mut yy = prev[own + 3];
        let mut xy = prev[own + 4] * 0.5f32;
        // False for NaN as well.
        let inside =
            left >= 0.0f32 && top >= 0.0f32 && left < w as f32 - 1.0f32 && top < h as f32 - 1.0f32;
        if inside {
            let fx = to_x - left;
            let fy = to_y - top;
            let at = 5 * (top as u32 * w + left as u32) as usize;
            let below = at + 5 * w as usize;
            let mut sample = Array::<f32>::new(5usize);
            #[unroll]
            for c in 0usize..5 {
                sample[c] = (next[at + c] * (1.0f32 - fx) + next[at + 5 + c] * fx) * (1.0f32 - fy)
                    + (next[below + c] * (1.0f32 - fx) + next[below + 5 + c] * fx) * fy;
            }
            bx = sample[0];
            by = sample[1];
            xx = (xx + sample[2]) * 0.5f32;
            yy = (yy + sample[3]) * 0.5f32;
            xy = xy * 0.5f32 + sample[4] * 0.25f32;
        }
        let scale = trust(x) * trust(w - 1u32 - x) * trust(y) * trust(h - 1u32 - y);
        let dx = ((prev[own] - bx) * 0.5f32 + xx * u + xy * v) * scale;
        let dy = ((prev[own + 1] - by) * 0.5f32 + xy * u + yy * v) * scale;
        xx *= scale;
        yy *= scale;
        xy *= scale;
        equations[own] = xx * xx + xy * xy;
        equations[own + 1] = (xx + yy) * xy;
        equations[own + 2] = yy * yy + xy * xy;
        equations[own + 3] = xx * dx + xy * dy;
        equations[own + 4] = xy * dx + yy * dy;
    }

    /// Average the equations over the window, first along its columns, then
    /// along its rows. The second pass solves them. `taps` has the weights of
    /// the middle and the pixels to one side.
    #[cube(launch_unchecked)]
    pub fn average_kernel(
        grid: Grid,
        src: &Tensor<f32>,
        taps: &Tensor<f32>,
        dst: &mut Tensor<f32>,
        w: u32,
        h: u32,
        radius: u32,
        #[comptime] solve: bool,
    ) {
        let i = grid.unit() as u32;
        if i >= w * h {
            terminate!();
        }
        let (along, first, step, len) = if comptime!(solve) {
            (i % w, i - i % w, 1u32.runtime(), w)
        } else {
            (i / w, i % w, w, h)
        };
        let own = 5 * i as usize;
        let mut sum = Array::<f32>::new(5usize);
        #[unroll]
        for c in 0usize..5 {
            sum[c] = src[own + c] * taps[0];
        }
        for k in 1..radius + 1u32 {
            let before = 5 * (first + step * (along - min(along, k))) as usize;
            let after = 5 * (first + step * min(along + k, len - 1u32)) as usize;
            let weight = taps[k as usize];
            #[unroll]
            for c in 0usize..5 {
                sum[c] = sum[c] + (src[before + c] + src[after + c]) * weight;
            }
        }
        if comptime!(solve) {
            let scale = 1.0f32 / (sum[0] * sum[2] - sum[1] * sum[1] + 1.0e-3f32);
            dst[i as usize] = (sum[2] * sum[3] - sum[1] * sum[4]) * scale;
            dst[(w * h + i) as usize] = (sum[0] * sum[4] - sum[1] * sum[3]) * scale;
        } else {
            #[unroll]
            for c in 0usize..5 {
                dst[own + c] = sum[c];
            }
        }
    }
}

/// Weights of `1`, `x` and `x^2` for `x = 0..=n`, and the inverse of the normal
/// matrix of a quadratic fit with them. `None` if a Gaussian this narrow leaves
/// the fit undetermined.
fn quadratic_fit(n: usize, sigma: f64) -> Option<(Vec<f32>, [f32; 4])> {
    let gauss: Vec<f64> = (0..=n)
        .map(|x| (-((x * x) as f64) / (2.0 * sigma * sigma)).exp())
        .collect();
    let total = gauss[0] + 2.0 * gauss[1..].iter().sum::<f64>();
    let gauss: Vec<f64> = gauss.iter().map(|g| g / total).collect();
    let moment = |power: i32| -> f64 {
        let term = |(x, g): (usize, &f64)| 2.0 * g * (x as f64).powi(power);
        gauss.iter().enumerate().skip(1).map(term).sum()
    };
    let (second, fourth) = (moment(2), moment(4));
    // The weights are separable, so that only `1` is tied to `x^2` and `y^2`.
    let spread = fourth - second * second;
    let fit = [
        1.0 / second,
        -second / spread,
        1.0 / spread,
        1.0 / (second * second),
    ]
    .map(|v| v as f32);
    let taps = gauss
        .iter()
        .enumerate()
        .flat_map(|(x, g)| {
            [
                *g as f32,
                (x as f64 * g) as f32,
                ((x * x) as f64 * g) as f32,
            ]
        })
        .collect();
    fit.iter().all(|v| v.is_finite()).then_some((taps, fit))
}

/// Dense optical flow by Farneback's polynomial expansion, as OpenCV's
/// `calcOpticalFlowFarneback` and the WGSL backend's `farneback`.
///
/// * `prev`, `next`: `[height, width]`, on a scale of `0..255`: a constant of
///   OpenCV's that keeps the flow in flat regions at zero assumes it
/// * `num_levels`: pyramid levels with the frame itself, 1 for no pyramid. That
///   is one more than OpenCV's `levels`. Levels narrower than 32 pixels are
///   left out
/// * `pyr_scale`: size of a level relative to the finer one, between 0 and 1
/// * `window_size`: side of the averaging window, up to 513; an even one covers
///   one pixel more
/// * `num_iters`: iterations per level
/// * `poly_n`: the fit covers `2 * poly_n + 1` pixels, `poly_n` up to 64
/// * `poly_sigma`: standard deviation of its Gaussian weights
///
/// Returns `[2, height, width]`: the horizontal flow `u`, then the vertical
/// flow `v`, with `prev(x, y) = next(x + u, y + v)`.
///
/// The result is that of OpenCV to a few millionths of a pixel. `farneback` of
/// the WGSL backend blurs the frames a little less at full size, and scales the
/// flow by the rounded sizes of the levels.
#[allow(clippy::too_many_arguments)]
pub fn farneback(
    ctx: &AdvancedContext,
    prev: &TensorHandle,
    next: &TensorHandle,
    num_levels: u32,
    pyr_scale: f32,
    window_size: u32,
    num_iters: u32,
    poly_n: u32,
    poly_sigma: f32,
    blur_mode: FlowBlurMode,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (frames, h, w) = flow_frames(client, "farneback", prev, next)?;
    if num_levels == 0 || num_iters == 0 {
        return invalid("farneback needs at least one level and one iteration".into());
    }
    if !(pyr_scale > 0.0 && pyr_scale < 1.0) {
        return invalid(format!(
            "farneback: pyr_scale must be between 0 and 1, got {pyr_scale}"
        ));
    }
    if !(1..=513).contains(&window_size) || !(1..=64).contains(&poly_n) {
        return invalid(format!(
            "farneback takes window_size 1 to 513 and poly_n 1 to 64, got {window_size} and {poly_n}"
        ));
    }
    if !(poly_sigma > 0.0 && poly_sigma.is_finite()) {
        return invalid(format!(
            "farneback: poly_sigma must be positive, got {poly_sigma}"
        ));
    }
    let Some((poly_taps, fit)) = quadratic_fit(poly_n as usize, f64::from(poly_sigma)) else {
        return invalid(format!(
            "farneback: a poly_sigma of {poly_sigma} leaves too few pixels for a fit"
        ));
    };
    let poly_taps = proto::tensor_from_slice(client, &poly_taps, vec![poly_n as usize + 1, 3])?;

    let radius = window_size as usize / 2;
    let window: Vec<f32> = match blur_mode {
        // As in OpenCV also for an even size, which matters to the constant
        // in the solution only.
        FlowBlurMode::Box => vec![1.0 / window_size as f32; radius + 1],
        FlowBlurMode::Gaussian if radius == 0 => vec![1.0],
        FlowBlurMode::Gaussian => {
            let sigma = 0.3 * radius as f64;
            let gauss = |x: usize| (-((x * x) as f64) / (2.0 * sigma * sigma)).exp();
            let total = 1.0 + 2.0 * (1..=radius).map(gauss).sum::<f64>();
            (0..=radius).map(|x| (gauss(x) / total) as f32).collect()
        }
    };
    let window = proto::tensor_from_slice(client, &window, vec![radius + 1])?;

    let scale_of = |level: u32| f64::from(pyr_scale).powi(level as i32);
    let coarsest = (1..num_levels)
        .take_while(|&level| h.min(w) as f64 * scale_of(level) >= 32.0)
        .last()
        .unwrap_or(0);

    let cube = CubeDim::new_1d(proto::CUBE_DIM);
    let mut coarse = None;
    for level in (0..=coarsest).rev() {
        let scale = scale_of(level);
        let size = |len: usize| ((len as f64 * scale).round_ties_even() as usize).max(1);
        let (lh, lw) = (size(h), size(w));
        let cubes = || proto::cubes_for(lh * lw);
        let scratch = |per_pixel| proto::empty(client, vec![lh, lw, per_pixel], f32_storage());

        // At full size sigma is 0, for which OpenCV has fixed weights.
        let sigma = (1.0 / scale - 1.0) * 0.5;
        let taps = ((sigma * 5.0).round_ties_even() as usize | 1).max(3);
        let weights = crate::cpu::gaussian_kernel_1d(sigma as f32, taps);
        let mut polys = Vec::with_capacity(2);
        for frame in &frames {
            let image = blur_and_resize(client, frame, [h, w], [lh, lw], None, &weights)?;
            let (sums, poly) = (scratch(3), scratch(5));
            launch::run(
                client,
                Kernel::new("farneback::columns_kernel"),
                poly_n as usize,
                cubes(),
                |cubes, grid| unsafe {
                    farneback_flow::columns_kernel::launch_unchecked(
                        client,
                        cubes,
                        cube,
                        grid,
                        image.clone().into_arg(),
                        poly_taps.clone().into_arg(),
                        sums.clone().into_arg(),
                        lw as u32,
                        lh as u32,
                        poly_n,
                    )
                },
            );
            launch::run(
                client,
                Kernel::new("farneback::fit_kernel"),
                poly_n as usize,
                cubes(),
                |cubes, grid| unsafe {
                    farneback_flow::fit_kernel::launch_unchecked(
                        client,
                        cubes,
                        cube,
                        grid,
                        sums.clone().into_arg(),
                        poly_taps.clone().into_arg(),
                        poly.clone().into_arg(),
                        lw as u32,
                        lh as u32,
                        poly_n,
                        farneback_flow::FitLaunch::new(fit[0], fit[1], fit[2], fit[3]),
                    )
                },
            );
            polys.push(poly);
        }

        let flow = first_flow(client, coarse.take(), lh, lw, 1.0 / pyr_scale);
        let (equations, columns) = (scratch(5), scratch(5));
        for _ in 0..num_iters {
            launch::run(
                client,
                Kernel::new("farneback::equations_kernel"),
                1,
                cubes(),
                |cubes, grid| unsafe {
                    farneback_flow::equations_kernel::launch_unchecked(
                        client,
                        cubes,
                        cube,
                        grid,
                        polys[0].clone().into_arg(),
                        polys[1].clone().into_arg(),
                        flow.clone().into_arg(),
                        equations.clone().into_arg(),
                        lw as u32,
                        lh as u32,
                    )
                },
            );
            for (src, dst, solve) in [(&equations, &columns, false), (&columns, &flow, true)] {
                launch::run(
                    client,
                    Kernel::new("farneback::average_kernel").variant(solve as u64),
                    radius + 1,
                    cubes(),
                    |cubes, grid| unsafe {
                        farneback_flow::average_kernel::launch_unchecked(
                            client,
                            cubes,
                            cube,
                            grid,
                            src.clone().into_arg(),
                            window.clone().into_arg(),
                            dst.clone().into_arg(),
                            lw as u32,
                            lh as u32,
                            radius as u32,
                            solve,
                        )
                    },
                );
            }
        }
        coarse = Some((flow, lh, lw));
    }
    let (flow, ..) = coarse.expect("there is at least one level");
    Ok(flow)
}

/// Edge of the tile one cube of [`tvl1::iterate_kernel`] updates.
const TVL1_TILE: usize = 16;

/// Most iterations of one launch, which is also how far around the tile the
/// result depends on the pixels.
const TVL1_STEPS: usize = 5;

/// Edge of the tile with these pixels.
const TVL1_SIDE: usize = TVL1_TILE + 2 * TVL1_STEPS;

/// Pixels a unit takes care of.
const TVL1_PARTS: usize = (TVL1_SIDE * TVL1_SIDE).div_ceil(TVL1_TILE * TVL1_TILE);

/// Six values per pixel, within the 16 KiB that WebGPU guarantees.
const TVL1_SHARED: usize = 6 * TVL1_SIDE * TVL1_SIDE;
const _: () = assert!(TVL1_SHARED <= 4096);

/// After `tvl1flow.cpp` of OpenCV's optflow module (Apache-2.0).
mod tvl1 {
    use super::*;

    /// Weights of a bicubic interpolation at `t` between the second and the
    /// third of four pixels, with OpenCV's coefficient of -0.75.
    #[cube]
    fn cubic(t: f32) -> Array<f32> {
        let a = -0.75f32;
        let s = 1.0f32 - t;
        let mut weights = Array::<f32>::new(4usize);
        weights[0] = ((a * (t + 1.0f32) - 5.0f32 * a) * (t + 1.0f32) + 8.0f32 * a) * (t + 1.0f32)
            - 4.0f32 * a;
        weights[1] = ((a + 2.0f32) * t - (a + 3.0f32)) * t * t + 1.0f32;
        weights[2] = ((a + 2.0f32) * s - (a + 3.0f32)) * s * s + 1.0f32;
        weights[3] = 1.0f32 - weights[0] - weights[1] - weights[2];
        weights
    }

    /// Take `next` and its gradient from where the flow points to. Gives the
    /// gradient, its squared length, and the difference to `prev` that is left
    /// without flow. Everything outside the image is zero.
    #[cube(launch_unchecked)]
    pub fn warp_kernel(
        grid: Grid,
        prev: &Tensor<f32>,
        next: &Tensor<f32>,
        flow: &Tensor<f32>,
        warp: &mut Tensor<f32>,
        w: u32,
        h: u32,
    ) {
        let i = grid.unit() as u32;
        if i >= w * h {
            terminate!();
        }
        let u = flow[i as usize];
        let v = flow[(w * h + i) as usize];
        // From two pixels outside nothing of the image is in reach.
        let x = clamp((i % w) as f32 + u, -2.0f32, w as f32 + 1.0f32);
        let y = clamp((i / w) as f32 + v, -2.0f32, h as f32 + 1.0f32);
        let left = x.floor();
        let top = y.floor();
        let weights_x = cubic(x - left);
        let weights_y = cubic(y - top);
        let left = left as i32 - 1i32;
        let top = top as i32 - 1i32;

        let mut value = 0.0f32;
        let mut slope_x = 0.0f32;
        let mut slope_y = 0.0f32;
        #[unroll]
        for r in 0usize..4 {
            let py = top + r as i32;
            if py >= 0i32 && py < h as i32 {
                let py = py as u32;
                let row = py * w;
                let above = select(py > 0u32, row, w) - w;
                let below = select(py + 1u32 < h, row + w, row);
                #[unroll]
                for c in 0usize..4 {
                    let px = left + c as i32;
                    if px >= 0i32 && px < w as i32 {
                        let px = px as u32;
                        let before = select(px > 0u32, px, 1u32) - 1u32;
                        let after = select(px + 1u32 < w, px + 1u32, px);
                        let weight = weights_x[c] * weights_y[r];
                        value += weight * next[(row + px) as usize];
                        slope_x += weight
                            * 0.5f32
                            * (next[(row + after) as usize] - next[(row + before) as usize]);
                        slope_y += weight
                            * 0.5f32
                            * (next[(below + px) as usize] - next[(above + px) as usize]);
                    }
                }
            }
        }
        let out = 4 * i as usize;
        warp[out] = slope_x;
        warp[out + 1] = slope_y;
        warp[out + 2] = slope_x * slope_x + slope_y * slope_y;
        warp[out + 3] = value - slope_x * u - slope_y * v - prev[i as usize];
    }

    #[cube]
    fn sort_two(values: &mut Array<f32>, low: usize, high: usize) {
        let a = values[low];
        let b = values[high];
        values[low] = min(a, b);
        values[high] = max(a, b);
    }

    /// Median of `window`, of which `values` holds the first `len`, and all but
    /// `taken` are still to come.
    ///
    /// The smallest and the largest of more than half the values cannot be the
    /// median. They make room for the next one, until three are left.
    #[cube]
    fn median(
        values: &mut Array<f32>,
        window: &Array<f32>,
        #[comptime] len: usize,
        #[comptime] taken: usize,
    ) -> f32 {
        let last = comptime!(len - 1);
        #[unroll]
        for i in 0..comptime!(len / 2) {
            sort_two(values, i, last - i);
        }
        #[unroll]
        for i in 1..comptime!(len.div_ceil(2)) {
            sort_two(values, 0usize, i);
        }
        #[unroll]
        for i in comptime!(len / 2)..last {
            sort_two(values, i, last);
        }
        if comptime!(len > 3) {
            values[0] = window[taken];
            median(values, window, comptime!(len - 1), comptime!(taken + 1))
        } else {
            values[1]
        }
    }

    /// Median filter of `2 * radius + 1` pixels a side, with a replicated
    /// border, for both planes of a flow.
    #[cube(launch_unchecked)]
    pub fn median_kernel(
        grid: Grid,
        src: &Tensor<f32>,
        dst: &mut Tensor<f32>,
        w: u32,
        h: u32,
        #[comptime] radius: usize,
    ) {
        let i = grid.unit() as u32;
        let area = w * h;
        if i >= 2u32 * area {
            terminate!();
        }
        let plane = i / area * area;
        let x = i % area % w;
        let y = i % area / w;
        let side = comptime!(2 * radius + 1);
        let mut window = Array::<f32>::new(comptime!(side * side));
        #[unroll]
        for r in 0..side {
            let py = min(max(y + r as u32, radius as u32) - radius as u32, h - 1u32);
            #[unroll]
            for c in 0..side {
                let px = min(max(x + c as u32, radius as u32) - radius as u32, w - 1u32);
                window[r * side + c] = src[(plane + py * w + px) as usize];
            }
        }
        let start = comptime!(side * side / 2 + 2);
        let mut values = Array::<f32>::new(start);
        #[unroll]
        for k in 0..start {
            values[k] = window[k];
        }
        dst[i as usize] = median(&mut values, &window, start, start);
    }

    #[derive(CubeType, CubeLaunch, Clone, Copy)]
    pub struct Steps {
        /// lambda * theta
        pub data: f32,
        pub theta: f32,
        /// tau / theta
        pub dual: f32,
        /// Iterations, up to [`TVL1_STEPS`].
        pub count: u32,
        /// Whether to take the dual variables as zero.
        pub fresh: u32,
    }

    /// Pixel `part` of a unit, among those of the tile and around it.
    #[derive(CubeType, Clone, Copy)]
    struct Cell {
        at: usize,
        /// In the image, with [`TVL1_STEPS`] added.
        x: u32,
        y: u32,
        inside: bool,
    }

    #[cube]
    fn cell(grid: &Grid, part: usize, w: u32, h: u32) -> Cell {
        let at = part * (TVL1_TILE * TVL1_TILE) + UNIT_POS as usize;
        let border = TVL1_STEPS as u32;
        let x = grid.cube_x() * TVL1_TILE as u32 + (at % TVL1_SIDE) as u32;
        let y = grid.cube_y() * TVL1_TILE as u32 + (at / TVL1_SIDE) as u32;
        Cell {
            at,
            x,
            y,
            inside: at < TVL1_SIDE * TVL1_SIDE
                && x >= border
                && y >= border
                && x < w + border
                && y < h + border,
        }
    }

    /// A few primal-dual iterations.
    ///
    /// A cube works on a copy of its tile and the pixels around it. Every
    /// iteration takes the flow from the dual variables to the left and above,
    /// then these from the flow to the right and below. So the outermost pixels
    /// of the copy are wrong after the first iteration, the next ones after the
    /// second, and the tile itself is right to the end.
    #[cube(launch_unchecked)]
    pub fn iterate_kernel(
        grid: Grid,
        warp: &Tensor<f32>,
        flow: &Tensor<f32>,
        dual: &Tensor<f32>,
        new_flow: &mut Tensor<f32>,
        new_dual: &mut Tensor<f32>,
        w: u32,
        h: u32,
        steps: Steps,
    ) {
        let border = TVL1_STEPS as u32;
        let area = (w * h) as usize;
        // u, v, and the dual variables of each.
        let mut tile = Shared::<[f32]>::new_slice(TVL1_SHARED);
        let mut data = Array::<f32>::new(4 * TVL1_PARTS);
        #[unroll]
        for part in 0..TVL1_PARTS {
            let c = cell(&grid, part, w, h);
            if c.inside {
                let i = ((c.y - border) * w + c.x - border) as usize;
                tile[6 * c.at] = flow[i];
                tile[6 * c.at + 1] = flow[area + i];
                #[unroll]
                for k in 0usize..4 {
                    data[4 * part + k] = warp[4 * i + k];
                    let mut value = 0.0f32;
                    if steps.fresh == 0u32 {
                        value = dual[4 * i + k];
                    }
                    tile[6 * c.at + 2 + k] = value;
                }
            }
        }
        sync_cube();

        for _ in 0..steps.count {
            #[unroll]
            for part in 0..TVL1_PARTS {
                let c = cell(&grid, part, w, h);
                if c.inside {
                    let own = 6 * c.at;
                    let slope_x = data[4 * part];
                    let slope_y = data[4 * part + 1];
                    let square = data[4 * part + 2];
                    let u = tile[own];
                    let v = tile[own + 1];

                    // Towards the flow that explains the image.
                    let rest = data[4 * part + 3] + slope_x * u + slope_y * v;
                    let mut step = 0.0f32;
                    if rest < -steps.data * square {
                        step = steps.data;
                    } else if rest > steps.data * square {
                        step = -steps.data;
                    } else if square > f32::EPSILON {
                        step = -rest / square;
                    }

                    // Towards a smooth one.
                    let mut smooth_u = tile[own + 2] + tile[own + 3];
                    let mut smooth_v = tile[own + 4] + tile[own + 5];
                    if c.x > border && c.at % TVL1_SIDE > 0 {
                        smooth_u -= tile[own - 6 + 2];
                        smooth_v -= tile[own - 6 + 4];
                    }
                    if c.y > border && c.at >= TVL1_SIDE {
                        smooth_u -= tile[own - 6 * TVL1_SIDE + 3];
                        smooth_v -= tile[own - 6 * TVL1_SIDE + 5];
                    }
                    tile[own] = u + step * slope_x + steps.theta * smooth_u;
                    tile[own + 1] = v + step * slope_y + steps.theta * smooth_v;
                }
            }
            sync_cube();
            #[unroll]
            for part in 0..TVL1_PARTS {
                let c = cell(&grid, part, w, h);
                if c.inside {
                    let own = 6 * c.at;
                    let right = c.x + 1u32 < w + border && c.at % TVL1_SIDE + 1 < TVL1_SIDE;
                    let below = c.y + 1u32 < h + border && c.at + TVL1_SIDE < TVL1_SIDE * TVL1_SIDE;
                    #[unroll]
                    for k in 0usize..2 {
                        let value = tile[own + k];
                        let mut dx = 0.0f32;
                        let mut dy = 0.0f32;
                        if right {
                            dx = tile[own + 6 + k] - value;
                        }
                        if below {
                            dy = tile[own + 6 * TVL1_SIDE + k] - value;
                        }
                        let scale = 1.0f32 + steps.dual * (dx * dx + dy * dy).sqrt();
                        let at = own + 2 + 2 * k;
                        tile[at] = (tile[at] + steps.dual * dx) / scale;
                        tile[at + 1] = (tile[at + 1] + steps.dual * dy) / scale;
                    }
                }
            }
            sync_cube();
        }

        let x = grid.cube_x() * TVL1_TILE as u32 + UNIT_POS_X;
        let y = grid.cube_y() * TVL1_TILE as u32 + UNIT_POS_Y;
        if x < w && y < h {
            let i = (y * w + x) as usize;
            let own =
                6 * ((UNIT_POS_Y + border) as usize * TVL1_SIDE + (UNIT_POS_X + border) as usize);
            new_flow[i] = tile[own];
            new_flow[area + i] = tile[own + 1];
            #[unroll]
            for k in 0usize..4 {
                new_dual[4 * i + k] = tile[own + 2 + k];
            }
        }
    }
}

/// Dense optical flow with a total-variation prior and an L1 data term, as
/// OpenCV's `DualTVL1OpticalFlow` with `gamma = 0` and the WGSL backend's
/// `tvl1_optical_flow`.
///
/// `prev` and `next` are `[height, width]`. Their values are taken as they are;
/// `lambda` is meant for `0..255`. OpenCV multiplies frames of floats by 255
/// first.
///
/// Returns `[2, height, width]`: the horizontal flow `u`, then the vertical
/// flow `v`, with `prev(x, y) = next(x + u, y + v)`.
///
/// All iterations run. OpenCV stops early by default (`epsilon`), which would
/// need a read-back after each of them.
///
/// With few iterations the result is that of OpenCV 5.1 with `epsilon = 0` to a
/// few millionths of a pixel. The default parameters run thousands of them, which
/// multiply rounding errors where there is no data, as the flow points out of
/// the frame. There results differ between devices, by a few thousandths of a
/// pixel on average, but by up to about a pixel next to the border. OpenCV's
/// flow moves as much if the frames change by a thousandth of a grey level.
/// The `tvl1_optical_flow` of the WGSL backend warps with a replicated border
/// where OpenCV and this function have zeros.
///
/// ```
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::gpu_kernels::cubecl_proto as proto;
/// use cv_hal::gpu_kernels::cubecl_volume::tvl1_optical_flow;
/// use cv_hal::gpu_kernels::optical_flow::Tvl1Config;
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&proto::default_device()?);
/// // A smooth texture that moves by one pixel to the right.
/// let frame = |shift: f32| {
///     let value = |i: usize| {
///         let (x, y) = ((i % 48) as f32 - shift, (i / 48) as f32);
///         128.0 + 60.0 * (0.3 * x).sin() + 60.0 * (0.3 * y).cos()
///     };
///     let pixels: Vec<f32> = (0..32 * 48).map(value).collect();
///     proto::tensor_from_slice(ctx.client(), &pixels, vec![32, 48])
/// };
/// let flow = tvl1_optical_flow(&ctx, &frame(0.0)?, &frame(1.0)?, Tvl1Config::default())?;
/// let flow = proto::tensor_to_slice(ctx.client(), &flow)?;
/// let middle = 16 * 48 + 24;
/// assert!((flow[middle] - 1.0).abs() < 0.1);
/// assert!(flow[32 * 48 + middle].abs() < 0.1);
/// # Ok(())
/// # }
/// ```
pub fn tvl1_optical_flow(
    ctx: &AdvancedContext,
    prev: &TensorHandle,
    next: &TensorHandle,
    config: Tvl1Config,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (frames, h, w) = flow_frames(client, "tvl1_optical_flow", prev, next)?;
    if h.max(w).div_ceil(TVL1_TILE) > proto::MAX_CUBES_PER_DIM as usize {
        return invalid(format!(
            "tvl1_optical_flow: a frame of {w}x{h} is too large"
        ));
    }
    let positive = |v: f32| v > 0.0 && v.is_finite();
    if ![config.tau, config.lambda, config.theta]
        .into_iter()
        .all(positive)
    {
        return invalid(format!(
            "tvl1_optical_flow: tau, lambda and theta must be positive, got {config:?}"
        ));
    }
    if !(config.scale_step > 0.0 && config.scale_step < 1.0) {
        return invalid(format!(
            "tvl1_optical_flow: scale_step must be between 0 and 1, got {}",
            config.scale_step
        ));
    }
    let counts = [
        config.num_scales,
        config.num_warps,
        config.num_outer_iters,
        config.num_inner_iters,
    ];
    if counts.contains(&0) {
        return invalid(format!(
            "tvl1_optical_flow needs at least one scale, warp and iteration, got {config:?}"
        ));
    }
    let radius = match config.median_filtering {
        0 | 1 => 0,
        3 => 1,
        5 => 2,
        size => {
            return invalid(format!(
                "tvl1_optical_flow: median_filtering must be 0, 1, 3 or 5, got {size}"
            ));
        }
    };

    let step = f64::from(config.scale_step);
    let mut pyramid = vec![(frames, h, w)];
    for _ in 1..config.num_scales {
        let (finer, h, w) = pyramid.last().expect("it has the frames");
        let size = |len: &usize| (*len as f64 * step).round_ties_even() as usize;
        let to @ [lh, lw] = [size(h), size(w)];
        if lh.min(lw) < 16 {
            break;
        }
        let shrink = |image| blur_and_resize(client, image, [*h, *w], to, Some(1.0 / step), &[1.0]);
        let level = [shrink(&finer[0])?, shrink(&finer[1])?];
        pyramid.push((level, lh, lw));
    }

    let line = CubeDim::new_1d(proto::CUBE_DIM);
    let square = CubeDim::new_2d(TVL1_TILE as u32, TVL1_TILE as u32);
    let mut coarse = None;
    for (frames, h, w) in pyramid.into_iter().rev() {
        let empty = |shape| proto::empty(client, shape, f32_storage());
        let mut flow = first_flow(client, coarse.take(), h, w, 1.0 / config.scale_step);
        let mut other_flow = empty(vec![2, h, w]);
        let mut dual = empty(vec![h, w, 4]);
        let mut other_dual = empty(vec![h, w, 4]);
        let warp = empty(vec![h, w, 4]);
        let mut fresh = true;
        for _ in 0..config.num_warps {
            launch::run(
                client,
                Kernel::new("tvl1::warp_kernel"),
                1,
                proto::cubes_for(h * w),
                |cubes, grid| unsafe {
                    tvl1::warp_kernel::launch_unchecked(
                        client,
                        cubes,
                        line,
                        grid,
                        frames[0].clone().into_arg(),
                        frames[1].clone().into_arg(),
                        flow.clone().into_arg(),
                        warp.clone().into_arg(),
                        w as u32,
                        h as u32,
                    )
                },
            );
            for _ in 0..config.num_outer_iters {
                if radius > 0 {
                    launch::run(
                        client,
                        Kernel::new("tvl1::median_kernel").variant(radius as u64),
                        1,
                        proto::cubes_for(2 * h * w),
                        |cubes, grid| unsafe {
                            tvl1::median_kernel::launch_unchecked(
                                client,
                                cubes,
                                line,
                                grid,
                                flow.clone().into_arg(),
                                other_flow.clone().into_arg(),
                                w as u32,
                                h as u32,
                                radius,
                            )
                        },
                    );
                    std::mem::swap(&mut flow, &mut other_flow);
                }
                let mut left = config.num_inner_iters;
                while left > 0 {
                    let count = left.min(TVL1_STEPS as u32);
                    left -= count;
                    launch::run(
                        client,
                        Kernel::new("tvl1::iterate_kernel"),
                        count as usize,
                        CubeCount::new_2d(
                            w.div_ceil(TVL1_TILE) as u32,
                            h.div_ceil(TVL1_TILE) as u32,
                        ),
                        |cubes, grid| unsafe {
                            tvl1::iterate_kernel::launch_unchecked(
                                client,
                                cubes,
                                square,
                                grid,
                                warp.clone().into_arg(),
                                flow.clone().into_arg(),
                                dual.clone().into_arg(),
                                other_flow.clone().into_arg(),
                                other_dual.clone().into_arg(),
                                w as u32,
                                h as u32,
                                tvl1::StepsLaunch::new(
                                    config.lambda * config.theta,
                                    config.theta,
                                    config.tau / config.theta,
                                    count,
                                    fresh as u32,
                                ),
                            )
                        },
                    );
                    std::mem::swap(&mut flow, &mut other_flow);
                    std::mem::swap(&mut dual, &mut other_dual);
                    fresh = false;
                }
            }
        }
        coarse = Some((flow, h, w));
    }
    let (flow, ..) = coarse.expect("there is at least one scale");
    Ok(flow)
}
