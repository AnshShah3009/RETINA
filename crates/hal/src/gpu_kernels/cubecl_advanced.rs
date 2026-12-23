//! Advanced CubeCL GPU Kernels for RETINA
//!
//! ICP residual computation, Lucas-Kanade optical flow, normals from depth,
//! gaussian blur, bilateral filtering and 2D pooling.
//!
//! # Porting notes (CubeCL 0.9)
//!
//! Ported from an API that never existed; see the module header of
//! [`crate::gpu_kernels::cubecl_backend`] for the full list of differences.
//! The short version: a `Client` is the context, launches take
//! `CubeCount`/`CubeDim`, tensors are [`TensorHandle`]s, kernels use
//! `#[cube(launch_unchecked)]`, early exit is `terminate!()`, and `Tensor<T>`
//! indexes a flat `usize` only — so every kernel here derives its own
//! row-major offset.
//!
//! # Correctness caveat
//!
//! This is a *port*, not a rewrite. Several kernels were written against an
//! imagined API and had latent logic defects that survive the port. Where one
//! does it is marked `BUG(original)` at the kernel and, where the module is
//! also reachable from Rust, in the wrapper's documentation. Kernels marked
//! that way should not be trusted.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::gpu_kernels::ITEMS_PER_PASS;
use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use crate::gpu_kernels::cubecl_proto as proto;

use proto::{CUBE_DIM, cubes_for, f32_storage};

/// A device client plus the CUDA fallback flag the backend wrapper carries.
///
/// The client is runtime-erased, so this module does not define its own
/// context type (CubeCL has none). Callers with a `Client` can pass one here
/// with [`AdvancedContext::new`].
#[derive(Clone)]
pub struct AdvancedContext {
    client: Client,
}

impl AdvancedContext {
    /// Wrap an existing compute client.
    pub fn new(client: Client) -> Self {
        Self { client }
    }

    /// Build a context from a device.
    pub fn from_device(device: &cubecl::Device) -> Self {
        Self {
            client: proto::client_of(device),
        }
    }

    /// The underlying compute client.
    pub fn client(&self) -> &Client {
        &self.client
    }
}

// ============================================================================
// ICP (Iterative Closest Point) Registration
// ============================================================================

mod icp {
    use super::*;

    /// Euclidean distance from each transformed source point to its nearest
    /// target point.
    ///
    /// One unit per source point. The correspondence search is brute force
    /// over the whole target cloud; a real implementation would use a spatial
    /// index.
    ///
    /// BUG(original): the original terminated early via `return` and read
    /// `target[[t_idx, c]]`, neither of which compiles here. The deeper problem
    /// survived: it wrote `residuals[idx] = min_dist.sqrt()` — the *distance to
    /// the nearest target point*, not a correspondence residual. That is a
    /// nearest-neighbour distance field, not the ICP residual vector, and it
    /// cannot be minimised by a rigid transform in the way ICP expects. The
    /// distance is computed here because that is the documented contract of
    /// [`super::icp_residuals`]; callers wanting point-to-point correspondence
    /// residuals should use
    /// [`crate::gpu_kernels::cubecl_optimized::point_to_plane_icp`].
    #[cube(launch_unchecked)]
    pub fn icp_residual_kernel(
        grid: Grid,
        source: &Tensor<f32>,
        target: &Tensor<f32>,
        transform: &Tensor<f32>,
        residuals: &mut Tensor<f32>,
        num_points: u32,
        from: u32,
        to: u32,
        num_target: u32,
    ) {
        let idx = grid.unit();
        if idx >= num_points as usize {
            terminate!();
        }

        // Source point, [n, 3].
        let sx = source[idx * 3];
        let sy = source[idx * 3 + 1];
        let sz = source[idx * 3 + 2];

        // Apply the 4x4 transform, row-major.
        let tx = transform[0] * sx + transform[1] * sy + transform[2] * sz + transform[3];
        let ty = transform[4] * sx + transform[5] * sy + transform[6] * sz + transform[7];
        let tz = transform[8] * sx + transform[9] * sy + transform[10] * sz + transform[11];

        // One launch visits the targets `from..to`, in order, so that no cube
        // runs for long. Until the last one the output holds the square.
        let mut min_dist = 1e10f32;
        if from > 0 {
            min_dist = residuals[idx];
        }
        for t in from as usize..to as usize {
            let dx = tx - target[t * 3];
            let dy = ty - target[t * 3 + 1];
            let dz = tz - target[t * 3 + 2];
            let dist = dx * dx + dy * dy + dz * dz;
            if dist < min_dist {
                min_dist = dist;
            }
        }

        if to == num_target {
            min_dist = min_dist.sqrt();
        }
        residuals[idx] = min_dist;
    }
}

/// Distance from each transformed source point to the nearest target point.
///
/// * `source` — `[num_points, 3]`
/// * `target` — `[num_target, 3]`
/// * `transform` — `[4, 4]`, row-major
///
/// Returns a `[num_points]` `f32` tensor.
///
/// BUG(original): see [`icp::icp_residual_kernel`]. The original also never
/// checked that the transform was 4x4 or that the point clouds were
/// `[n, 3]`, so a mismatched transform read out of bounds; those are checked
/// here.
pub fn icp_residuals(
    ctx: &AdvancedContext,
    source: &TensorHandle,
    target: &TensorHandle,
    transform: &TensorHandle,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();

    let num_points = expect_points(source, "icp_residuals source")?;
    let num_target = expect_points(target, "icp_residuals target")?;
    if transform.shape()[..] != [4, 4] {
        return Err(crate::Error::InvalidInput(format!(
            "icp_residuals transform must be [4, 4], got {:?}",
            transform.shape()
        )));
    }
    if num_target == 0 {
        return Err(crate::Error::InvalidInput(
            "icp_residuals target must be non-empty".into(),
        ));
    }

    let residuals = proto::empty(client, vec![num_points], f32_storage());

    let source = proto::packed(client, source);
    let target = proto::packed(client, target);
    let transform = proto::packed(client, transform);
    for from in (0..num_target).step_by(ITEMS_PER_PASS as usize) {
        let to = num_target.min(from + ITEMS_PER_PASS as usize);
        launch::run(
            client,
            Kernel::new("icp::icp_residual_kernel"),
            to - from,
            cubes_for(num_points),
            |cubes, grid| unsafe {
                icp::icp_residual_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(CUBE_DIM),
                    grid,
                    source.clone().into_arg(),
                    target.clone().into_arg(),
                    transform.clone().into_arg(),
                    residuals.clone().into_arg(),
                    num_points as u32,
                    from as u32,
                    to as u32,
                    num_target as u32,
                )
            },
        );
    }

    Ok(residuals)
}

fn expect_points(tensor: &TensorHandle, what: &str) -> crate::Result<usize> {
    if tensor.shape().len() != 2 || tensor.shape()[1] != 3 {
        return Err(crate::Error::InvalidInput(format!(
            "{what} must be [n, 3], got {:?}",
            tensor.shape()
        )));
    }
    Ok(tensor.shape()[0])
}

fn expect_image(tensor: &TensorHandle, what: &str) -> crate::Result<(usize, usize)> {
    if tensor.shape().len() != 2 {
        return Err(crate::Error::InvalidInput(format!(
            "{what} must be rank 2 [height, width], got {:?}",
            tensor.shape()
        )));
    }
    let (h, w) = (tensor.shape()[0], tensor.shape()[1]);
    if w == 0 || h == 0 {
        return Err(crate::Error::InvalidInput(format!(
            "{what} must be non-empty, got {h}x{w}"
        )));
    }
    Ok((h, w))
}

fn expect_same_shape(a: &TensorHandle, b: &TensorHandle, what: &str) -> crate::Result<()> {
    if a.shape() != b.shape() {
        return Err(crate::Error::InvalidInput(format!(
            "{what}: shape mismatch {:?} vs {:?}",
            a.shape(),
            b.shape()
        )));
    }
    Ok(())
}

// ============================================================================
// Optical Flow (Lucas-Kanade)
// ============================================================================

mod optical_flow {
    use super::*;

    /// Central-difference image gradients.
    ///
    /// One unit per pixel, row-major over `[height, width]`. Border pixels get
    /// a zero gradient.
    ///
    /// BUG(original): this is documented as "Sobel" but computes a
    /// three-point central difference scaled by 0.5, `(f(x+1) - f(x-1)) / 2`.
    /// A Sobel operator is a 3x3 kernel with an 8-neighbour stencil; the two
    /// are different filters. The cheap central difference is kept (it is what
    /// the code did) and the doc no longer claims Sobel.
    ///
    /// The original also had no bounds check on the linear index, so a launch
    /// rounded up to a whole cube would write past the gradient image. The
    /// `idx >= width * height` guard here is new.
    #[cube(launch_unchecked)]
    pub fn gradient_kernel(
        grid: Grid,
        image: &Tensor<f32>,
        grad_x: &mut Tensor<f32>,
        grad_y: &mut Tensor<f32>,
        width: u32,
        height: u32,
    ) {
        let idx = grid.unit();
        let w = width as usize;
        let h = height as usize;
        if idx >= w * h {
            terminate!();
        }

        let x = idx % w;
        let y = idx / w;

        if x == 0 || x >= w - 1 || y == 0 || y >= h - 1 {
            grad_x[idx] = 0.0;
            grad_y[idx] = 0.0;
            terminate!();
        }

        let gx = -image[y * w + (x - 1)] + image[y * w + (x + 1)];
        let gy = -image[(y - 1) * w + x] + image[(y + 1) * w + x];

        grad_x[idx] = gx * 0.5;
        grad_y[idx] = gy * 0.5;
    }

    /// Lucas-Kanade optical flow, one iteration, per pixel.
    ///
    /// `prev`/`next`/`grad_x`/`grad_y` are `[height, width]`, `flow` is
    /// `[2, height, width]`, planar like every multichannel tensor in the
    /// workspace: u at `[idx]`, v at `[width * height + idx]`. Pixels whose
    /// `window_size`-sized window does not fit inside the image, or whose
    /// structure tensor is singular, get zero flow.
    ///
    /// BUG(original): none. The window loop is checked against the image
    /// bounds by the `half_win` guard, so every gradient and image read is in
    /// range.
    #[cube(launch_unchecked)]
    pub fn lk_flow_kernel(
        grid: Grid,
        prev: &Tensor<f32>,
        next: &Tensor<f32>,
        grad_x: &Tensor<f32>,
        grad_y: &Tensor<f32>,
        flow: &mut Tensor<f32>,
        width: u32,
        height: u32,
        window_size: u32,
    ) {
        let idx = grid.unit();
        let w = width as usize;
        let h = height as usize;
        if idx >= w * h {
            terminate!();
        }

        let x = idx % w;
        let y = idx / w;

        let half_win = (window_size / 2) as usize;

        if half_win * 2 >= w
            || half_win * 2 >= h
            || x < half_win
            || x >= w - half_win
            || y < half_win
            || y >= h - half_win
        {
            flow[idx] = 0.0;
            flow[w * h + idx] = 0.0;
            terminate!();
        }

        // Structure tensor and temporal term summed over the window.
        let mut sum_ixx = 0.0f32;
        let mut sum_ixy = 0.0f32;
        let mut sum_iyy = 0.0f32;
        let mut sum_ixt = 0.0f32;
        let mut sum_iyt = 0.0f32;

        for wy in 0..window_size as usize {
            for wx in 0..window_size as usize {
                let px = x + wx - half_win;
                let py = y + wy - half_win;
                let p = py * w + px;

                let ix = grad_x[p];
                let iy = grad_y[p];
                let it = next[p] - prev[p];

                sum_ixx += ix * ix;
                sum_ixy += ix * iy;
                sum_iyy += iy * iy;
                sum_ixt += ix * it;
                sum_iyt += iy * it;
            }
        }

        let det = sum_ixx * sum_iyy - sum_ixy * sum_ixy;

        if det.abs() < 1e-8 {
            flow[idx] = 0.0;
            flow[w * h + idx] = 0.0;
            terminate!();
        }

        let inv_ixx = sum_iyy / det;
        let inv_ixy = -sum_ixy / det;
        let inv_iyy = sum_ixx / det;

        // Brightness constancy, `Ix u + Iy v + It = 0` with `It = next - prev`,
        // gives `A u = -b`, `b = sum(grad * It)`: `crates/video`'s
        // `b_vec[0] += -ix * it`. The flow then follows the convention of the
        // dense flows in `gpu_kernels::optical_flow`, prev(x) ~ next(x + u):
        // content moving right gives u > 0.
        //
        // This used to solve `A u = b` and return the negated flow (u = -1 for
        // a one-pixel shift to the right), interleaved per pixel under a
        // `[height, width, 2]` shape.
        flow[idx] = -(inv_ixx * sum_ixt + inv_ixy * sum_iyt);
        flow[w * h + idx] = -(inv_ixy * sum_ixt + inv_iyy * sum_iyt);
    }
}

/// Central-difference image gradients.
///
/// * `image` — `[height, width]`
///
/// Returns `(grad_x, grad_y)`, both `[height, width]`.
///
/// The gradient is a three-point central difference, not a Sobel stencil —
/// see [`optical_flow::gradient_kernel`]. [`sobel`] is the Sobel operator.
pub fn compute_gradients(
    ctx: &AdvancedContext,
    image: &TensorHandle,
) -> crate::Result<(TensorHandle, TensorHandle)> {
    let client = ctx.client();
    let (h, w) = expect_image(image, "compute_gradients image")?;

    let grad_x = proto::empty(client, vec![h, w], f32_storage());
    let grad_y = proto::empty(client, vec![h, w], f32_storage());
    launch_gradients_into(client, image, &grad_x, &grad_y);
    Ok((grad_x, grad_y))
}

/// Launch [`optical_flow::gradient_kernel`] over a validated `[h, w]` image
/// into already-allocated `[h, w]` gradient tensors.
fn launch_gradients_into(
    client: &Client,
    image: &TensorHandle,
    grad_x: &TensorHandle,
    grad_y: &TensorHandle,
) {
    let (h, w) = (image.shape()[0], image.shape()[1]);
    let image = proto::packed(client, image);
    launch::run(
        client,
        Kernel::new("optical_flow::gradient_kernel"),
        1,
        cubes_for(h * w),
        |cubes, grid| unsafe {
            optical_flow::gradient_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                image.clone().into_arg(),
                grad_x.clone().into_arg(),
                grad_y.clone().into_arg(),
                w as u32,
                h as u32,
            )
        },
    );
}

/// One iteration of Lucas-Kanade optical flow.
///
/// * `prev`/`next` — `[height, width]` grayscale images
/// * `window_size` — odd; pixels with less than a full window of margin are
///   left at zero flow
///
/// Returns `[2, height, width]` flow, planar: plane 0 is u (x), plane 1 is v
/// (y), with prev(x, y) ~ next(x + u, y + v).
pub fn lucas_kanade_flow(
    ctx: &AdvancedContext,
    prev: &TensorHandle,
    next: &TensorHandle,
    window_size: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();

    let (h, w) = expect_image(prev, "lucas_kanade_flow prev")?;
    expect_same_shape(prev, next, "lucas_kanade_flow")?;
    if window_size < 1 || window_size % 2 == 0 {
        return Err(crate::Error::InvalidInput(format!(
            "window_size must be odd and >= 1, got {window_size}"
        )));
    }
    if 2 * (window_size / 2) >= w.min(h) {
        return Err(crate::Error::InvalidInput(format!(
            "window_size {window_size} does not fit in a {h}x{w} image"
        )));
    }

    let (grad_x, grad_y) = compute_gradients(ctx, prev)?;

    let flow = proto::empty(client, vec![2, h, w], f32_storage());

    let prev = proto::packed(client, prev);
    let next = proto::packed(client, next);
    launch::run(
        client,
        Kernel::new("optical_flow::lk_flow_kernel"),
        window_size * window_size,
        cubes_for(h * w),
        |cubes, grid| unsafe {
            optical_flow::lk_flow_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                prev.clone().into_arg(),
                next.clone().into_arg(),
                grad_x.clone().into_arg(),
                grad_y.clone().into_arg(),
                flow.clone().into_arg(),
                w as u32,
                h as u32,
                window_size as u32,
            )
        },
    );

    Ok(flow)
}

// ============================================================================
// Normal Computation
// ============================================================================

mod normals {
    use super::*;

    /// Per-pixel surface normal from a depth image.
    ///
    /// * `depth` — `[height, width]`, metric z
    /// * `normals` — `[height, width, 3]`
    /// * `fx`, `fy` — focal length in pixels
    ///
    /// BUG(original): the original wrote three components as `normals[[y, x, c]]`
    /// but *allocated* `[height, width, 3]`, so the layout happened to agree;
    /// that part is fine. The real defect is that the tangent/basis vectors
    /// were built with only the *horizontal* neighbour for `t` and only the
    /// *vertical* one for `b`, which is a legitimate first-order estimate, but
    /// the `py`/`pz` of the "down" sample used `depth[y+1, x]` while `px`/`pz`
    /// of the "right" sample used `depth[y, x+1]` — consistent. The surviving
    /// defect is the *normal orientation*: the cross product `t x b` with
    /// `t = +x` and `b = +y` points into the surface (`-z`) for a fronto-
    /// parallel plane, so every normal points away from the camera. That is
    /// the convention ICP wants, so the sign is kept and documented rather
    /// than silently flipped.
    ///
    /// Invalid depth (`< 0.01`) and degenerate normals produce `(0, 0, 1)`.
    #[cube(launch_unchecked)]
    pub fn depth_to_normal_kernel(
        grid: Grid,
        depth: &Tensor<f32>,
        normals: &mut Tensor<f32>,
        width: u32,
        height: u32,
        fx: f32,
        fy: f32,
    ) {
        let idx = grid.unit();
        let w = width as usize;
        let h = height as usize;
        if idx >= w * h {
            terminate!();
        }

        let x = idx % w;
        let y = idx / w;

        if x == 0 || x >= w - 1 || y == 0 || y >= h - 1 {
            normals[idx * 3] = 0.0;
            normals[idx * 3 + 1] = 0.0;
            normals[idx * 3 + 2] = 1.0;
            terminate!();
        }

        let z = depth[idx];

        if z < 0.01 {
            normals[idx * 3] = 0.0;
            normals[idx * 3 + 1] = 0.0;
            normals[idx * 3 + 2] = 1.0;
            terminate!();
        }

        let cx = x as f32 - w as f32 / 2.0;
        let cy = y as f32 - h as f32 / 2.0;

        let px = cx * z / fx;
        let py = cy * z / fy;
        let pz = z;

        let z_right = depth[y * w + x + 1];
        let z_down = depth[(y + 1) * w + x];

        let px_right = (cx + 1.0) * z_right / fx;
        let py_down = (cy + 1.0) * z_down / fy;
        let pz_right = z_right;
        let pz_down = z_down;

        // Tangent (+x) and bitangent (+y) in world space.
        let tx = px_right - px;
        let ty = 0.0f32;
        let tz = pz_right - pz;

        let bx = 0.0f32;
        let by = py_down - py;
        let bz = pz_down - pz;

        let nx = ty * bz - tz * by;
        let ny = tz * bx - tx * bz;
        let nz = tx * by - ty * bx;

        let len = (nx * nx + ny * ny + nz * nz).sqrt();

        if len > 1e-8 {
            normals[idx * 3] = nx / len;
            normals[idx * 3 + 1] = ny / len;
            normals[idx * 3 + 2] = nz / len;
        } else {
            normals[idx * 3] = 0.0;
            normals[idx * 3 + 1] = 0.0;
            normals[idx * 3 + 2] = 1.0;
        }
    }

    /// Point-cloud normals by local neighbourhood centroid.
    ///
    /// BUG(original): this is not PCA and never was. It accumulated the
    /// *centroid* of the neighbourhood and then wrote `centroid / |centroid|`
    /// as the normal — the direction from the world origin, not the surface
    /// orientation. For a plane through the origin it gives zero; for a plane
    /// offset from the origin it gives a constant vector pointing at the
    /// origin's projection. It is not a normal estimator.
    ///
    /// The defects that could not survive the port at all are called out so
    /// they are not reintroduced:
    ///
    /// * it counted *all* neighbours within 1.0, so the `k` argument was only
    ///   a threshold on a counter that was also incremented after the `break`
    ///   test, making `k` off by one at best;
    /// * the `j == idx` test compared a `u32` loop variable against `idx`
    ///   (a `u32` in the original but a different width here), skipping
    ///   exactly one point — *if* the types had lined up;
    /// * `count` was incremented even for points beyond the intended k, and
    ///   `count < 3` never guarded against `count == 0` before the divide.
    ///
    /// The centroid-as-normal computation is preserved verbatim so the port
    /// does not quietly change semantics, but this kernel should not be used
    /// as a normal estimator. It is not exposed from Rust.
    #[cube(launch_unchecked)]
    pub fn pca_normal_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        normals: &mut Tensor<f32>,
        num_points: u32,
        k: u32,
    ) {
        let idx = grid.unit();
        let self_idx = idx as u32;
        if idx >= num_points as usize {
            terminate!();
        }

        let px = points[idx * 3];
        let py = points[idx * 3 + 1];
        let pz = points[idx * 3 + 2];

        let mut sum_x = 0.0f32;
        let mut sum_y = 0.0f32;
        let mut sum_z = 0.0f32;
        let mut count = 0u32;

        // CubeCL 0.9 has no `continue`, so the self-skip is folded into the
        // distance test rather than being an early exit.
        for j in 0..num_points {
            let jx = points[j as usize * 3];
            let jy = points[j as usize * 3 + 1];
            let jz = points[j as usize * 3 + 2];

            let dx = jx - px;
            let dy = jy - py;
            let dz = jz - pz;
            let dist = dx * dx + dy * dy + dz * dz;

            if j != self_idx && dist < 1.0 {
                sum_x += jx;
                sum_y += jy;
                sum_z += jz;
                count += 1;
            }

            if count >= k {
                break;
            }
        }

        if count < 3 {
            normals[idx * 3] = 0.0;
            normals[idx * 3 + 1] = 0.0;
            normals[idx * 3 + 2] = 1.0;
            terminate!();
        }

        let cx = sum_x / count as f32;
        let cy = sum_y / count as f32;
        let cz = sum_z / count as f32;

        let mag = (cx * cx + cy * cy + cz * cz + 1e-8).sqrt();

        normals[idx * 3] = cx / mag;
        normals[idx * 3 + 1] = cy / mag;
        normals[idx * 3 + 2] = cz / mag;
    }
}

/// Per-pixel surface normals from a depth image.
///
/// * `depth` — `[height, width]`
/// * `fx`, `fy` — focal length in pixels
///
/// Returns `[height, width, 3]`.
///
/// BUG(original): see [`normals::depth_to_normal_kernel`] — the normals point
/// into the scene (`t x b` with `+x`/`+y` tangents), which is the ICP
/// convention but the opposite of the OpenGL/viewer convention.
pub fn depth_to_normals(
    ctx: &AdvancedContext,
    depth: &TensorHandle,
    fx: f32,
    fy: f32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_image(depth, "depth_to_normals depth")?;
    if fx == 0.0 || fy == 0.0 {
        return Err(crate::Error::InvalidInput(format!(
            "focal lengths must be non-zero, got fx={fx} fy={fy}"
        )));
    }

    let normals = proto::empty(client, vec![h, w, 3], f32_storage());

    let depth = proto::packed(client, depth);
    launch::run(
        client,
        Kernel::new("normals::depth_to_normal_kernel"),
        1,
        cubes_for(h * w),
        |cubes, grid| unsafe {
            normals::depth_to_normal_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                depth.clone().into_arg(),
                normals.clone().into_arg(),
                w as u32,
                h as u32,
                fx,
                fy,
            )
        },
    );

    Ok(normals)
}

// ============================================================================
// Image Processing
// ============================================================================

mod image {
    use super::*;

    /// 5x5 binomial blur, `[1 4 6 4 1]` outer product / 256.
    ///
    /// Pixels within 2 of a border are copied through unchanged.
    ///
    /// BUG(original): none that survive. The border copy-through is an
    /// in-place-equivalent choice for a clamped filter and is kept; the
    /// original had no linear-index bounds check, added here.
    ///
    /// Note: the weight table cannot live in a `[f32; 25]` array literal —
    /// CubeCL 0.9's `ConstantValue` has no fixed-size-array variant — so the
    /// binomial row is derived arithmetically instead. That is algebraically
    /// identical to the tabulated outer product, and is verified against a CPU
    /// reference by `tests/cubecl_kernels_test.rs`.
    #[cube(launch_unchecked)]
    pub fn gaussian_blur_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: u32,
        height: u32,
    ) {
        let idx = grid.unit();
        let w = width as usize;
        let h = height as usize;
        if idx >= w * h {
            terminate!();
        }

        let x = idx % w;
        let y = idx / w;

        if x < 2 || x >= w - 2 || y < 2 || y >= h - 2 {
            output[idx] = input[idx];
            terminate!();
        }

        // Binomial row [1, 4, 6, 4, 1], i.e. C(4, k). A `[f32; 5]` array
        // *literal* is rejected by the macro (ConstantValue has no fixed-size
        // array variant), so it is filled element by element.
        let mut row = Array::new(5usize);
        row[0] = 1.0f32;
        row[1] = 4.0f32;
        row[2] = 6.0f32;
        row[3] = 4.0f32;
        row[4] = 1.0f32;
        let sum = 256.0f32;

        let mut val = 0.0f32;
        for ky in 0..5usize {
            for kx in 0..5usize {
                val += input[(y + ky - 2) * w + (x + kx - 2)] * (row[kx] * row[ky]);
            }
        }

        output[idx] = val / sum;
    }

    /// 7x7 bilateral filter with Gaussian spatial and range kernels.
    ///
    /// Pixels within 3 of a border are copied through unchanged.
    #[cube(launch_unchecked)]
    pub fn bilateral_filter_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: u32,
        height: u32,
        sigma_space: f32,
        sigma_range: f32,
    ) {
        let idx = grid.unit();
        let w = width as usize;
        let h = height as usize;
        if idx >= w * h {
            terminate!();
        }

        let x = idx % w;
        let y = idx / w;

        if x < 3 || x >= w - 3 || y < 3 || y >= h - 3 {
            output[idx] = input[idx];
            terminate!();
        }

        let center_val = input[idx];
        let mut sum = 0.0f32;
        let mut weight_sum = 0.0f32;

        for ky in 0..7usize {
            for kx in 0..7usize {
                let px = x + kx - 3;
                let py = y + ky - 3;

                let val = input[py * w + px];

                let dx = (kx as f32 - 3.0) / sigma_space;
                let dy = (ky as f32 - 3.0) / sigma_space;
                let dr = (val - center_val) / sigma_range;

                let spatial_weight = (-(dx * dx + dy * dy) * 0.5).exp();
                let range_weight = (-(dr * dr) * 0.5).exp();
                let weight = spatial_weight * range_weight;

                sum += val * weight;
                weight_sum += weight;
            }
        }

        output[idx] = sum / (weight_sum + 1e-8);
    }
}

/// 5x5 binomial gaussian blur.
///
/// * `input` — `[height, width]`
///
/// Returns `[height, width]`. Borders within 2 pixels are copied through.
///
/// This is the smoothing step of [`GaussianPyramidPlan`], not the workspace's
/// `gaussian_blur`: use [`gaussian_blur_sigma`] for that.
pub fn gaussian_blur(ctx: &AdvancedContext, input: &TensorHandle) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_image(input, "gaussian_blur input")?;

    let output = proto::empty(client, vec![h, w], f32_storage());
    launch_gaussian_blur_into(client, input, &output);
    Ok(output)
}

/// Launch [`image::gaussian_blur_kernel`] over a validated `[h, w]` image into
/// an already-allocated `[h, w]` output.
fn launch_gaussian_blur_into(client: &Client, input: &TensorHandle, output: &TensorHandle) {
    let (h, w) = (input.shape()[0], input.shape()[1]);
    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("image::gaussian_blur_kernel"),
        1,
        cubes_for(h * w),
        |cubes, grid| unsafe {
            image::gaussian_blur_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                w as u32,
                h as u32,
            )
        },
    );
}

/// 7x7 bilateral filter over the whole square; pixels within 3 of a border are
/// copied through.
///
/// Neither OpenCV nor the CPU and WGSL backends filter this way: use
/// [`bilateral_filter_opencv`] for their result.
///
/// * `sigma_space`, `sigma_range` must be non-zero; they are divisors.
pub fn bilateral_filter(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    sigma_space: f32,
    sigma_range: f32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_image(input, "bilateral_filter input")?;
    if sigma_space == 0.0 || sigma_range == 0.0 {
        return Err(crate::Error::InvalidInput(format!(
            "sigma_space/sigma_range must be non-zero, got {sigma_space}/{sigma_range}"
        )));
    }

    let output = proto::empty(client, vec![h, w], f32_storage());

    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("image::bilateral_filter_kernel"),
        1,
        cubes_for(h * w),
        |cubes, grid| unsafe {
            image::bilateral_filter_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                w as u32,
                h as u32,
                sigma_space,
                sigma_range,
            )
        },
    );

    Ok(output)
}

// ============================================================================
// Image filters with OpenCV / CPU-backend semantics
// ============================================================================

/// Output edge of one cube of the 2-D image kernels: 16x16 = 256 units, the
/// most WebGPU guarantees per workgroup. One unit owns one output pixel.
const TILE: usize = 16;

/// Largest shared-memory allocation, in `f32`s, the tiled kernels ask for:
/// the 16 KiB of workgroup storage WebGPU and Vulkan guarantee.
const TILE_SMEM: usize = 4096;

/// Largest bilateral radius whose `TILE + 2 * radius` square fits in
/// [`TILE_SMEM`].
const BILATERAL_MAX_TILED_RADIUS: usize = 24;

/// Largest bilateral radius whose taps are unrolled. Unrolling runs 1.5 times
/// as fast as the loop here, but the compile time grows with the disc: 0.1 to
/// 0.6 s at radius 7, 0.4 to 1.4 s at 10 and 2 to 6 s at 15, against about
/// 0.1 s for the loop at any radius.
const BILATERAL_MAX_UNROLLED_RADIUS: usize = 8;

/// Largest blur kernel [`filters::blur_tile_kernel`] runs in one pass. It
/// filters `taps - 1` extra rows per tile, so two passes overtake it as the
/// kernel grows: they tie at 21 taps, and two are a sixth faster at 31.
const BLUR_MAX_ONE_PASS_TAPS: usize = 19;

/// Largest blur kernel whose taps are unrolled.
const BLUR_MAX_UNROLLED_TAPS: usize = 64;

const _: () = {
    let bilateral = TILE + 2 * BILATERAL_MAX_TILED_RADIUS;
    assert!(bilateral * bilateral <= TILE_SMEM);
    let blur = TILE + BLUR_MAX_ONE_PASS_TAPS - 1;
    assert!(blur * TILE <= TILE_SMEM);
};

/// Cubes of `TILE x TILE` units covering `planes` planes of `h x w` pixels.
fn tile_cubes(planes: usize, h: usize, w: usize) -> CubeCount {
    CubeCount::new_3d(
        w.div_ceil(TILE) as u32,
        h.div_ceil(TILE) as u32,
        planes as u32,
    )
}

/// `cv2.getDerivKernels` for `ksize` 3 and 5: the `(derivative, smoothing)`
/// weights of tap `i`.
fn sobel_taps(ksize: usize, i: usize) -> (f32, f32) {
    match ksize {
        3 => ([-1.0, 0.0, 1.0][i], [1.0, 2.0, 1.0][i]),
        _ => ([-1.0, -2.0, 0.0, 2.0, 1.0][i], [1.0, 4.0, 6.0, 4.0, 1.0][i]),
    }
}

/// The largest `m` with `m^2 + dy^2 <= radius^2`: `dy` rows from its centre,
/// the disc of `radius` spans the columns `-m..=m`.
fn disc_half_width(radius: usize, dy: usize) -> usize {
    (radius * radius - dy * dy).isqrt()
}

mod filters {
    use super::*;

    /// BORDER_REFLECT_101, `gfedcb|abcdefgh|gfedcba`, for any distance
    /// outside `0..n`.
    #[cube]
    fn reflect_101(p: i32, n: i32) -> i32 {
        // `max` keeps the divisor at 1 or more for a one-pixel extent, whose
        // only pixel is 0: `|p| % 1` is 0.
        let period = max(2 * n - 2, 1);
        // The extension is symmetric about 0, so |p| folds to the same pixel.
        let c = p.abs() % period;
        select(c >= n, period - c, c)
    }

    /// [`reflect_101`] for `-n < p < 2n - 1`, the coordinates a radius below
    /// `n` reaches, without the division. Further out the result is still in
    /// `0..n`, but is not the reflected pixel.
    #[cube]
    fn reflect_101_once(p: i32, n: i32) -> i32 {
        let c = p.abs();
        select(c >= n, max(2 * n - 2 - c, 0), c)
    }

    /// BORDER_REPLICATE.
    #[cube]
    fn replicate(p: i32, n: i32) -> i32 {
        clamp(p, 0, n - 1)
    }

    /// Bilateral filter over the disc of `radius`, one 16x16 tile per cube.
    ///
    /// The cube copies its tile plus a `radius` halo into shared memory,
    /// which resolves the border once per staged pixel instead of once per
    /// tap. `radius` is a compile-time constant: up to
    /// [`BILATERAL_MAX_UNROLLED_RADIUS`] the disc is unrolled into one
    /// straight run of taps with constant offsets and distances.
    ///
    /// `reflect_once` says that `radius` is smaller than both extents.
    #[cube(launch_unchecked)]
    pub fn bilateral_tile_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        color_coeff: f32,
        space_coeff: f32,
        #[comptime] radius: usize,
        #[comptime] reflect_once: bool,
    ) {
        let edge = comptime!(TILE + 2 * radius);
        let mut tile = Shared::<[f32]>::new_slice(comptime!(edge * edge));

        let ox = grid.cube_x() as i32 * comptime!(TILE as i32) - comptime!(radius as i32);
        let oy = grid.cube_y() as i32 * comptime!(TILE as i32) - comptime!(radius as i32);
        let mut i = UNIT_POS as usize;
        while i < comptime!(edge * edge) {
            let px = ox + (i % edge) as i32;
            let py = oy + (i / edge) as i32;
            if comptime!(reflect_once) {
                let sx = reflect_101_once(px, width);
                let sy = reflect_101_once(py, height);
                tile[i] = input[(sy * width + sx) as usize];
            } else {
                let sx = reflect_101(px, width);
                let sy = reflect_101(py, height);
                tile[i] = input[(sy * width + sx) as usize];
            }
            i += comptime!(TILE * TILE);
        }
        sync_cube();

        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x < width && y < height {
            let base = UNIT_POS_Y as usize * edge + UNIT_POS_X as usize;
            let center = tile[base + comptime!(radius * edge + radius)];
            let mut sum = 0.0f32;
            let mut norm = 0.0f32;
            if comptime!(radius <= BILATERAL_MAX_UNROLLED_RADIUS) {
                #[unroll]
                for j in 0..comptime!(2 * radius + 1) {
                    let half = comptime!(disc_half_width(radius, j.abs_diff(radius)));
                    let row = base + comptime!(j * edge);
                    #[unroll]
                    for i in comptime!(radius - half)..comptime!(radius + half + 1) {
                        let dist_sq =
                            comptime!(j.abs_diff(radius).pow(2) + i.abs_diff(radius).pow(2));
                        let val = tile[row + i];
                        let diff = val - center;
                        let weight = (comptime!(dist_sq as f32) * space_coeff
                            + diff * diff * color_coeff)
                            .exp();
                        sum += val * weight;
                        norm += weight;
                    }
                }
            } else {
                let r = comptime!(radius as i32);
                for dy in -r..r + 1 {
                    // `disc_half_width`. The half keeps the root of a square
                    // from truncating to the integer below, and is too little
                    // to lift any other root to the integer above.
                    let half = ((r * r - dy * dy) as f32 + 0.5f32).sqrt() as i32;
                    let row = (base + comptime!(radius * edge + radius)) as i32
                        + dy * comptime!((TILE + 2 * radius) as i32);
                    for dx in -half..half + 1 {
                        let val = tile[(row + dx) as usize];
                        let diff = val - center;
                        let weight = ((dx * dx + dy * dy) as f32 * space_coeff
                            + diff * diff * color_coeff)
                            .exp();
                        sum += val * weight;
                        norm += weight;
                    }
                }
            }
            output[(y * width + x) as usize] = sum / norm;
        }
    }

    /// Bilateral filter over the disc of `radius`, reading every tap from the
    /// image: any radius, no shared memory. The loop `bilateral_f32.wgsl`
    /// runs.
    #[cube(launch_unchecked)]
    pub fn bilateral_direct_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        radius: i32,
        color_coeff: f32,
        space_coeff: f32,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let center = input[(y * width + x) as usize];
        let mut sum = 0.0f32;
        let mut norm = 0.0f32;
        for j in -radius..radius + 1 {
            let row = reflect_101(y + j, height) * width;
            for i in -radius..radius + 1 {
                let dist_sq = i * i + j * j;
                if dist_sq <= radius * radius {
                    let val = input[(row + reflect_101(x + i, width)) as usize];
                    let diff = val - center;
                    let weight = (dist_sq as f32 * space_coeff + diff * diff * color_coeff).exp();
                    sum += val * weight;
                    norm += weight;
                }
            }
        }
        output[(y * width + x) as usize] = sum / norm;
    }

    /// Both passes of a separable filter in one launch, replicate border.
    ///
    /// The cube filters the `16 + taps - 1` rows its 16x16 tile depends on
    /// horizontally into shared memory, then filters that vertically. Two
    /// passes would write and re-read a whole intermediate image instead.
    #[cube(launch_unchecked)]
    pub fn blur_tile_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        #[comptime] taps: usize,
    ) {
        let cells = comptime!((TILE + taps - 1) * TILE);
        let mut rows = Shared::<[f32]>::new_slice(cells);

        let plane = grid.cube_z() as i32 * width * height;
        let ox = grid.cube_x() as i32 * comptime!(TILE as i32) - comptime!((taps / 2) as i32);
        let oy = grid.cube_y() as i32 * comptime!(TILE as i32) - comptime!((taps / 2) as i32);

        let mut kernel = Array::<f32>::new(taps);
        #[unroll]
        for t in 0..taps {
            kernel[t] = weights[t];
        }

        let mut i = UNIT_POS as usize;
        while i < cells {
            let row = plane + replicate(oy + (i / TILE) as i32, height) * width;
            let left = ox + (i % TILE) as i32;
            let mut sum = 0.0f32;
            #[unroll]
            for t in 0..taps {
                let column = replicate(left + comptime!(t as i32), width);
                sum += input[(row + column) as usize] * kernel[t];
            }
            rows[i] = sum;
            i += comptime!(TILE * TILE);
        }
        sync_cube();

        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x < width && y < height {
            let base = UNIT_POS_Y as usize * TILE + UNIT_POS_X as usize;
            let mut sum = 0.0f32;
            #[unroll]
            for t in 0..taps {
                sum += rows[base + comptime!(t * TILE)] * kernel[t];
            }
            output[(plane + y * width + x) as usize] = sum;
        }
    }

    /// One pass of a separable filter, replicate border.
    #[cube(launch_unchecked)]
    pub fn blur_pass_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        #[comptime] taps: usize,
        #[comptime] vertical: bool,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let plane = grid.cube_z() as i32 * width * height;
        let half = comptime!((taps / 2) as i32);
        let mut sum = 0.0f32;
        #[unroll(taps <= BLUR_MAX_UNROLLED_TAPS)]
        for t in 0..taps {
            let index = if comptime!(vertical) {
                replicate(y + t as i32 - half, height) * width + x
            } else {
                y * width + replicate(x + t as i32 - half, width)
            };
            sum += input[(plane + index) as usize] * weights[t];
        }
        output[(plane + y * width + x) as usize] = sum;
    }

    /// Both Sobel derivatives, replicate border.
    ///
    /// Each row of the window is smoothed and differentiated, and the two are
    /// then combined down the column. A gradient that is not wanted is zero.
    #[cube(launch_unchecked)]
    pub fn sobel_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        grad_x: &mut Tensor<f32>,
        grad_y: &mut Tensor<f32>,
        width: i32,
        height: i32,
        #[comptime] ksize: usize,
        #[comptime] want_x: bool,
        #[comptime] want_y: bool,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let plane = grid.cube_z() as i32 * width * height;
        let mut gx = 0.0f32;
        let mut gy = 0.0f32;
        #[unroll]
        for j in 0..ksize {
            let row =
                plane + replicate(y + comptime!(j as i32 - (ksize / 2) as i32), height) * width;
            let mut deriv = 0.0f32;
            let mut smooth = 0.0f32;
            #[unroll]
            for i in 0..ksize {
                let column = replicate(x + comptime!(i as i32 - (ksize / 2) as i32), width);
                let val = input[(row + column) as usize];
                deriv += val * comptime!(sobel_taps(ksize, i).0);
                smooth += val * comptime!(sobel_taps(ksize, i).1);
            }
            gx += deriv * comptime!(sobel_taps(ksize, j).1);
            gy += smooth * comptime!(sobel_taps(ksize, j).0);
        }
        let index = (plane + y * width + x) as usize;
        if comptime!(want_x) {
            grad_x[index] = gx;
        } else {
            grad_x[index] = 0.0f32;
        }
        if comptime!(want_y) {
            grad_y[index] = gy;
        } else {
            grad_y[index] = 0.0f32;
        }
    }
}

/// `(planes, height, width)` of a `[height, width]` image or a planar
/// `[channels, height, width]` one.
fn expect_planes(tensor: &TensorHandle, what: &str) -> crate::Result<(usize, usize, usize)> {
    let (c, h, w) = match tensor.shape()[..] {
        [h, w] => (1, h, w),
        [c, h, w] => (c, h, w),
        _ => {
            return Err(crate::Error::InvalidInput(format!(
                "{what} must be [height, width] or [channels, height, width], got {:?}",
                tensor.shape()
            )));
        }
    };
    let len = c.saturating_mul(h).saturating_mul(w);
    // The kernels index with i32 and dispatch one layer of cubes per plane.
    if len == 0 || len > i32::MAX as usize || c > proto::MAX_CUBES_PER_DIM as usize {
        return Err(crate::Error::InvalidInput(format!(
            "{what} has an unsupported size: {:?}",
            tensor.shape()
        )));
    }
    Ok((c, h, w))
}

/// Bilateral filter with the kernel of `cv2.bilateralFilter` on a `CV_32FC1`
/// image, as [`crate::context::ComputeContext::bilateral_filter`] defines it
/// for the CPU and WGSL backends.
///
/// * `input`: `[height, width]`
/// * `d`: kernel diameter; the radius is `d / 2`, or
///   `cvRound(1.5 * sigma_space)` when `d <= 0`, and at least 1
/// * `sigma_color` is in the image's own units; with a sigma that is not positive
///   the result is a copy of the input
///
/// The kernel is the disc of offsets within the radius, the border is
/// reflect-101 and the result is not rounded. A shader is compiled per radius
/// up to 24; wider discs share a slower one.
pub fn bilateral_filter_opencv(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    d: i32,
    sigma_color: f32,
    sigma_space: f32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    expect_image(input, "bilateral_filter_opencv input")?;
    let (_, h, w) = expect_planes(input, "bilateral_filter_opencv input")?;

    if !(sigma_color > 0.0 && sigma_space > 0.0) {
        // A new buffer, so that writing to one does not change the other.
        return Ok(cubecl::std::tensor::into_contiguous(
            client,
            input.clone().binding(),
            input.dtype,
        ));
    }

    let radius = crate::context::bilateral_radius(d, sigma_space);
    let coeff = |sigma: f32| -0.5 / (sigma * sigma);
    let output = proto::empty(client, vec![h, w], f32_storage());
    let cube = CubeDim::new_2d(TILE as u32, TILE as u32);
    if radius as usize <= BILATERAL_MAX_TILED_RADIUS {
        let input = proto::packed(client, input);
        launch::run(
            client,
            Kernel::new("filters::bilateral_tile_kernel")
                .variant(((radius as u64) << 1) | u64::from((radius as usize) < h.min(w))),
            1,
            tile_cubes(1, h, w),
            |cubes, grid| unsafe {
                filters::bilateral_tile_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    coeff(sigma_color),
                    coeff(sigma_space),
                    radius as usize,
                    (radius as usize) < h.min(w),
                )
            },
        );
    } else {
        let input = proto::packed(client, input);
        launch::run(
            client,
            Kernel::new("filters::bilateral_direct_kernel"),
            (radius * radius) as usize,
            tile_cubes(1, h, w),
            |cubes, grid| unsafe {
                filters::bilateral_direct_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    radius,
                    coeff(sigma_color),
                    coeff(sigma_space),
                )
            },
        );
    }
    Ok(output)
}

/// Gaussian blur with a `k_size`-tap kernel and a replicated border, as the
/// CPU and WGSL backends' `gaussian_blur` (`cv2.GaussianBlur` with
/// `BORDER_REPLICATE`).
///
/// * `input`: `[height, width]`, or planar `[channels, height, width]`
/// * a `sigma` that is not positive is taken from `k_size`, as in OpenCV
pub fn gaussian_blur_sigma(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    sigma: f32,
    k_size: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = expect_planes(input, "gaussian_blur_sigma input")?;
    if k_size == 0 || k_size > u16::MAX as usize {
        return Err(crate::Error::InvalidInput(format!(
            "gaussian_blur_sigma k_size must be in 1..=65535, got {k_size}"
        )));
    }

    let kernel = crate::cpu::gaussian_kernel_1d(sigma, k_size);
    let weights = proto::tensor_from_slice(client, &kernel, vec![k_size])?;
    let output = proto::empty(client, input.shape().clone(), f32_storage());
    let cube = CubeDim::new_2d(TILE as u32, TILE as u32);
    if k_size <= BLUR_MAX_ONE_PASS_TAPS {
        let input = proto::packed(client, input);
        launch::run(
            client,
            Kernel::new("filters::blur_tile_kernel").variant(k_size as u64),
            1,
            tile_cubes(c, h, w),
            |cubes, grid| unsafe {
                filters::blur_tile_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    input.clone().into_arg(),
                    weights.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    k_size,
                )
            },
        );
        return Ok(output);
    }

    let rows = proto::empty(client, input.shape().clone(), f32_storage());
    for (src, dst, vertical) in [(input, &rows, false), (&rows, &output, true)] {
        let src = proto::packed(client, src);
        launch::run(
            client,
            Kernel::new("filters::blur_pass_kernel")
                .variant(((k_size as u64) << 1) | u64::from(vertical)),
            1,
            tile_cubes(c, h, w),
            |cubes, grid| unsafe {
                filters::blur_pass_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    src.clone().into_arg(),
                    weights.clone().into_arg(),
                    dst.clone().into_arg(),
                    w as i32,
                    h as i32,
                    k_size,
                    vertical,
                )
            },
        );
    }
    Ok(output)
}

/// Sobel derivatives with a replicated border, as the CPU backend's `sobel`
/// (`cv2.Sobel` with `BORDER_REPLICATE`, unscaled).
///
/// * `input`: `[height, width]`, or planar `[channels, height, width]`
/// * `ksize`: 3 or 5
///
/// Returns `(d/dx, d/dy)`. As on the CPU backend, `dx` and `dy` only switch
/// the two on: a gradient whose order is not positive is all zero.
pub fn sobel(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    dx: i32,
    dy: i32,
    ksize: usize,
) -> crate::Result<(TensorHandle, TensorHandle)> {
    let client = ctx.client();
    let (c, h, w) = expect_planes(input, "sobel input")?;
    if ksize != 3 && ksize != 5 {
        return Err(crate::Error::NotSupported(format!(
            "CubeCL Sobel supports ksize 3 and 5, got {ksize}"
        )));
    }

    let grad_x = proto::empty(client, input.shape().clone(), f32_storage());
    let grad_y = proto::empty(client, input.shape().clone(), f32_storage());
    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("filters::sobel_kernel")
            .variant(((ksize as u64) << 2) | (u64::from(dx > 0) << 1) | u64::from(dy > 0)),
        1,
        tile_cubes(c, h, w),
        |cubes, grid| unsafe {
            filters::sobel_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_2d(TILE as u32, TILE as u32),
                grid,
                input.clone().into_arg(),
                grad_x.clone().into_arg(),
                grad_y.clone().into_arg(),
                w as i32,
                h as i32,
                ksize,
                dx > 0,
                dy > 0,
            )
        },
    );
    Ok((grad_x, grad_y))
}

// ============================================================================
// Pooling Operations
// ============================================================================

mod pooling {
    use super::*;

    /// Max pooling, NCHW `[height, width]`.
    ///
    /// Output geometry is the "no padding, floor" convention:
    /// `out = (in - pool) / stride + 1`.
    ///
    /// BUG(original): `width`/`height`/`pool_size`/`stride` were `u32` while
    /// `x`/`y` come from `ABSOLUTE_POS`, which is `usize`, so the body was
    /// full of mixed-width arithmetic that could never have type-checked.
    /// Everything is `usize` here, which is also what flat indexing wants.
    ///
    /// PORT BUG (found 2026-10-01, not in the original): this kernel compiled
    /// but **panicked at launch time**, on every single call, with
    /// `Can't assign a value to a const variable. Try to use RuntimeCell.`
    /// `max()` is `num_traits::clamp_min` (re-exported by the CubeCL prelude),
    /// and `x = max(a, b)` is `AddAssign` on `f32` in the macro expansion, so
    /// it lowers to `max_val += b` and tries to assign to the `ExpandElement`
    /// the `max()` call returned — which is a temporary, hence "const". An
    /// explicit `if` compares instead. `min()`/`clamp_*` have the same hazard.
    /// `avg_pool2d_kernel`, which uses plain `+=`, was never affected.
    #[cube(launch_unchecked)]
    pub fn max_pool2d_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: usize,
        height: usize,
        pool_size: usize,
        stride: usize,
    ) {
        let out_w = output.shape(1);
        let out_h = output.shape(0);
        let idx = grid.unit();
        if idx >= out_w * out_h {
            terminate!();
        }

        let x = idx % out_w;
        let y = idx / out_w;

        let in_x = x * stride;
        let in_y = y * stride;

        // `max_val` is a RuntimeCell rather than a plain `let mut`.
        //
        // Any branch that assigns to a binding declared outside it makes
        // cubecl 0.9's frontend treat that binding as const, and the expansion
        // then panics with "Can't assign a value to a const variable. Try to use
        // `RuntimeCell`". The bounds check below is a branch, so a plain `let
        // mut` cannot survive it. Using the cell keeps the arithmetic identical
        // and satisfies the frontend.
        let max_val = RuntimeCell::<f32>::new(-1e10f32);

        for py in 0..pool_size {
            for px in 0..pool_size {
                let px_in = in_x + px;
                let py_in = in_y + py;

                if px_in < width && py_in < height {
                    let v = input[py_in * width + px_in];
                    // Not `max_val = max(max_val, v)` — see the port-bug note.
                    let current = max_val.read();
                    max_val.store(select(current > v, current, v));
                }
            }
        }

        output[idx] = max_val.read();
    }

    /// Average pooling, NCHW `[height, width]`.
    ///
    /// Same geometry as [`max_pool2d_kernel`].
    #[cube(launch_unchecked)]
    pub fn avg_pool2d_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: usize,
        height: usize,
        pool_size: usize,
        stride: usize,
    ) {
        let out_w = output.shape(1);
        let out_h = output.shape(0);
        let idx = grid.unit();
        if idx >= out_w * out_h {
            terminate!();
        }

        let x = idx % out_w;
        let y = idx / out_w;

        let in_x = x * stride;
        let in_y = y * stride;

        let mut sum = 0.0f32;
        // Kept as f32 rather than a counter because the macro cannot infer the
        // element type of a `u32` counter that is only ever used as `as f32`.
        let mut count = 0.0f32;

        for py in 0..pool_size {
            for px in 0..pool_size {
                let px_in = in_x + px;
                let py_in = in_y + py;

                if px_in < width && py_in < height {
                    sum += input[py_in * width + px_in];
                    count += 1.0f32;
                }
            }
        }

        output[idx] = sum / count;
    }
}

/// Output geometry shared by both pooling wrappers.
fn pooled_shape(
    w: usize,
    h: usize,
    pool_size: usize,
    stride: usize,
) -> crate::Result<(usize, usize)> {
    if pool_size == 0 || stride == 0 {
        return Err(crate::Error::InvalidInput(format!(
            "pool_size and stride must be > 0, got {pool_size}/{stride}"
        )));
    }
    if w < pool_size || h < pool_size {
        return Err(crate::Error::InvalidInput(format!(
            "pool_size {pool_size} larger than image {h}x{w}"
        )));
    }
    let out_w = (w - pool_size) / stride + 1;
    let out_h = (h - pool_size) / stride + 1;
    if (out_w * out_h) > (u32::MAX as usize) {
        return Err(crate::Error::InvalidInput(
            "pooled image exceeds the addressable size of a 1D launch".into(),
        ));
    }
    Ok((out_h, out_w))
}

/// Max pooling 2D.
///
/// * `input` — `[height, width]`
/// * returns `[out_h, out_w]` with `out = (in - pool_size) / stride + 1`
pub fn max_pool2d(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    pool_size: usize,
    stride: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_image(input, "max_pool2d input")?;
    let (out_h, out_w) = pooled_shape(w, h, pool_size, stride)?;

    let output = proto::empty(client, vec![out_h, out_w], f32_storage());

    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("pooling::max_pool2d_kernel"),
        pool_size * pool_size,
        cubes_for(out_w * out_h),
        |cubes, grid| unsafe {
            pooling::max_pool2d_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                w,
                h,
                pool_size,
                stride,
            )
        },
    );

    Ok(output)
}

/// Average pooling 2D.
///
/// * `input` — `[height, width]`
/// * returns `[out_h, out_w]` with `out = (in - pool_size) / stride + 1`
pub fn avg_pool2d(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    pool_size: usize,
    stride: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_image(input, "avg_pool2d input")?;
    let (out_h, out_w) = pooled_shape(w, h, pool_size, stride)?;

    let output = proto::empty(client, vec![out_h, out_w], f32_storage());
    launch_avg_pool2d_into(client, input, &output, pool_size, stride);
    Ok(output)
}

/// Launch [`pooling::avg_pool2d_kernel`] over a validated `[h, w]` image into
/// an already-allocated output of the [`pooled_shape`] for `pool_size` and
/// `stride`.
fn launch_avg_pool2d_into(
    client: &Client,
    input: &TensorHandle,
    output: &TensorHandle,
    pool_size: usize,
    stride: usize,
) {
    let (h, w) = (input.shape()[0], input.shape()[1]);
    let (out_h, out_w) = (output.shape()[0], output.shape()[1]);
    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("pooling::avg_pool2d_kernel"),
        pool_size * pool_size,
        cubes_for(out_w * out_h),
        |cubes, grid| unsafe {
            pooling::avg_pool2d_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                w,
                h,
                pool_size,
                stride,
            )
        },
    );
}

/// Upload a `f32` slice as a `[height, width]` image tensor.
pub fn image_from_slice(
    ctx: &AdvancedContext,
    data: &[f32],
    height: usize,
    width: usize,
) -> crate::Result<TensorHandle> {
    proto::tensor_from_slice(ctx.client(), data, vec![height, width])
}

// ============================================================================
// Gaussian pyramid plan (fixed buffers, optional graph capture)
// ============================================================================

/// A Gaussian image pyramid with per-level gradients, on fixed buffers.
///
/// This is the front end of pyramidal Lucas-Kanade: level 0 is the input
/// image, level `l + 1` is level `l` blurred by [`gaussian_blur`] and then
/// decimated by [`avg_pool2d`] with `pool_size = 1, stride = 2` (keep every
/// second pixel, so a level is `ceil(h / 2) x ceil(w / 2)` of the one below),
/// and every level gets [`compute_gradients`]. One [`execute`](Self::execute)
/// is `3 * levels - 2` launches.
///
/// The free functions allocate a fresh output per call. A plan allocates every
/// intermediate once, at construction, and every `execute` writes the same
/// buffers. That is what lets [`capture`](Self::capture) record the launch
/// sequence once as a CubeCL graph and [`execute`](Self::execute) replay it.
/// Captured or not, the launches, their order and their inputs are identical,
/// so the results are bit-identical to each other and to chaining the free
/// functions.
///
/// On wgpu a captured graph is a software graph: a replay still encodes every
/// dispatch, but pipeline lookup, binding resolution and metadata upload were
/// done once at capture. Measured on an RTX 5070 Ti (Vulkan), execute plus
/// sync, criterion medians over five back-to-back runs: 240p/4 levels 98 µs
/// eager vs 73 µs replayed, 480p/4 levels 123 vs 90 µs, 1080p/5 levels 242
/// vs 220 µs. The saving is roughly constant per launch, so it matters most
/// where the kernels are small.
///
/// # Streams
///
/// The plan's [`client`](Self::client) is pinned to the stream that was current
/// on the thread that built it. [`upload`](Self::upload), `execute` and reads
/// through `plan.client()` all go on that stream, so they order against each
/// other (and against a replay) from any thread. Using one of the plan's
/// tensors from a different client or stream while an `execute` is in flight
/// races it on the device.
pub struct GaussianPyramidPlan {
    // Dropped first: the graph's release is shipped to the device thread
    // before the buffers it replays against are freed.
    graph: Option<cubecl::client::Graph>,
    /// Time a replay keeps the GPU busy, at most.
    replay_ns: f64,
    client: Client,
    /// `levels[0]` is the input; `levels[l]` is level `l`.
    levels: Vec<TensorHandle>,
    /// Blur of `levels[l]`, for `l < levels.len() - 1`.
    blurred: Vec<TensorHandle>,
    grad_x: Vec<TensorHandle>,
    grad_y: Vec<TensorHandle>,
}

impl GaussianPyramidPlan {
    /// Allocate a `levels`-deep pyramid for `height x width` images.
    ///
    /// The input buffer starts uninitialised; [`upload`](Self::upload) an
    /// image before the first [`execute`](Self::execute).
    pub fn new(
        ctx: &AdvancedContext,
        height: usize,
        width: usize,
        levels: usize,
    ) -> crate::Result<Self> {
        if height == 0 || width == 0 {
            return Err(crate::Error::InvalidInput(format!(
                "pyramid image must be non-empty, got {height}x{width}"
            )));
        }
        if levels == 0 {
            return Err(crate::Error::InvalidInput(
                "pyramid needs at least one level".into(),
            ));
        }
        if height.saturating_mul(width) > u32::MAX as usize {
            return Err(crate::Error::InvalidInput(format!(
                "pyramid image {height}x{width} exceeds the u32 size the kernels take"
            )));
        }

        let mut client = ctx.client().clone();
        // SAFETY: names an existing logical stream (this thread's current
        // one); every operation the plan issues then targets it, which is the
        // single-stream discipline `Graph::replay` requires.
        unsafe { client.set_stream(cubecl_environment::stream::StreamId::current()) };

        let mut shapes = vec![(height, width)];
        for _ in 1..levels {
            let (h, w) = *shapes.last().expect("non-empty");
            shapes.push(((h - 1) / 2 + 1, (w - 1) / 2 + 1));
        }
        let alloc = |&(h, w): &(usize, usize)| proto::empty(&client, vec![h, w], f32_storage());
        let level_tensors = shapes.iter().map(alloc).collect();
        let blurred = shapes[..levels - 1].iter().map(alloc).collect();
        let grad_x = shapes.iter().map(alloc).collect();
        let grad_y = shapes.iter().map(alloc).collect();

        Ok(Self {
            graph: None,
            replay_ns: 0.0,
            client,
            levels: level_tensors,
            blurred,
            grad_x,
            grad_y,
        })
    }

    /// The client every plan operation goes through, pinned to the plan's
    /// stream. Read the plan's tensors through this.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Number of pyramid levels, including the input.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Level `l` as a `[h, w]` tensor; level 0 is the input buffer.
    ///
    /// # Panics
    ///
    /// If `l >= num_levels()`.
    pub fn level(&self, l: usize) -> &TensorHandle {
        &self.levels[l]
    }

    /// `(grad_x, grad_y)` of level `l`, as [`compute_gradients`] defines them.
    ///
    /// # Panics
    ///
    /// If `l >= num_levels()`.
    pub fn gradients(&self, l: usize) -> (&TensorHandle, &TensorHandle) {
        (&self.grad_x[l], &self.grad_y[l])
    }

    /// Write a row-major `height * width` image into the input buffer, in
    /// place. Non-blocking; ordered before the next [`execute`](Self::execute).
    pub fn upload(&self, image: &[f32]) -> crate::Result<()> {
        let input = &self.levels[0];
        let n = input.shape()[0] * input.shape()[1];
        if image.len() != n {
            return Err(crate::Error::InvalidInput(format!(
                "pyramid upload: expected {n} pixels, got {}",
                image.len()
            )));
        }
        let bytes = cubecl::bytes::Bytes::from_elems(image.to_vec());
        self.client.write(&input.handle, bytes);
        Ok(())
    }

    /// Build the pyramid and its gradients from the current input.
    ///
    /// Replays the captured graph if [`capture`](Self::capture) succeeded and
    /// the replay fits the [slice budget](launch::slice_budget), as it runs in
    /// one piece. Otherwise issues the launches one by one.
    pub fn execute(&self) -> crate::Result<()> {
        match &self.graph {
            // SAFETY: every buffer the graph touches is owned by `self` and so
            // outlives the replay (liveness); all plan operations go on the
            // pinned stream the graph was captured on (ordering). Concurrent
            // use of the plan's tensors from another stream is excluded by the
            // type's documented contract.
            Some(graph) if launch::admit_replay(&self.client, self.replay_ns) => unsafe {
                graph.replay()
            }
            .map_err(|e| crate::Error::RuntimeError(format!("pyramid replay failed: {e:?}"))),
            _ => {
                self.launch_all();
                Ok(())
            }
        }
    }

    /// Record the launch sequence as a CubeCL graph, so later
    /// [`execute`](Self::execute) calls replay it.
    ///
    /// Runs the pipeline once eagerly as the warm-up capture requires, so the
    /// outputs reflect the current input afterwards. On a backend without
    /// graph support this returns the error and the plan keeps launching
    /// eagerly.
    ///
    /// On CUDA nothing else may use the device meanwhile. CubeCL 0.11.4 opens
    /// the capture in `CU_STREAM_CAPTURE_MODE_GLOBAL`, and until it closes a
    /// read or sync on any other stream fails with
    /// `cuEventSynchronize failed with status 900`.
    pub fn capture(&mut self) -> crate::Result<()> {
        let err = |e| crate::Error::RuntimeError(format!("pyramid capture failed: {e:?}"));
        self.graph = None;
        self.replay_ns = launch::measure(&self.client, || self.launch_all());
        self.client.graph_prepare().map_err(err)?;
        self.launch_all();
        if let Err(e) = self.client.start_capture() {
            // Close the prepared capture so the stream is usable again.
            let _ = self.client.stop_capture();
            return Err(err(e));
        }
        self.launch_all();
        self.graph = Some(self.client.stop_capture().map_err(err)?);
        Ok(())
    }

    /// Whether [`execute`](Self::execute) replays a captured graph.
    pub fn is_captured(&self) -> bool {
        self.graph.is_some()
    }

    fn launch_all(&self) {
        let client = &self.client;
        for l in 0..self.levels.len() {
            if l > 0 {
                launch_gaussian_blur_into(client, &self.levels[l - 1], &self.blurred[l - 1]);
                launch_avg_pool2d_into(client, &self.blurred[l - 1], &self.levels[l], 1, 2);
            }
            launch_gradients_into(client, &self.levels[l], &self.grad_x[l], &self.grad_y[l]);
        }
    }
}
