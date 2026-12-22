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
use crate::gpu_kernels::cubecl_proto as proto;

use proto::f32_storage;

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
        let x = ABSOLUTE_POS_X;
        let y = ABSOLUTE_POS_Y;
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
        let u = ABSOLUTE_POS_X;
        let v = ABSOLUTE_POS_Y;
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
    unsafe {
        tsdf::integrate_kernel::launch_unchecked(
            client,
            CubeCount::new_2d(vx.div_ceil(8) as u32, vy.div_ceil(8) as u32),
            CubeDim::new_2d(8, 8),
            proto::packed(client, depth).into_arg(),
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
    };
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
    unsafe {
        tsdf::raycast_kernel::launch_unchecked(
            client,
            CubeCount::new_2d(w.div_ceil(8), h.div_ceil(8)),
            CubeDim::new_2d(8, 8),
            proto::packed(client, volume).into_arg(),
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
    };
    Ok(output)
}
