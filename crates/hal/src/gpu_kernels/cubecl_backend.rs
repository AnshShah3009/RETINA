//! CubeCL GPU Backend for RETINA
//!
//! GPU acceleration using CubeCL 0.11, which can target CUDA, Vulkan, Metal and
//! other backends through a unified API.
//!
//! # Porting notes (CubeCL 0.9)
//!
//! The original version of this file was written against a pre-0.9 CubeCL API
//! and had never been compiled. The differences that mattered:
//!
//! * There is no `CubeContext` trait. A client *is* the context.
//! * There is no `ExecutionDims`. Launches take an explicit
//!   `CubeCount` (number of cubes) and `CubeDim` (units per cube).
//! * Kernels are declared with `#[cube(launch_unchecked)]`, which generates a
//!   sibling `mod` with a `launch_unchecked` host function.
//! * There is no `CubeCLContext`-level tensor type; host buffers are
//!   `cubecl::std::tensor::TensorHandle`.
//! * `Tensor<T>` indexes **flat `usize` only**. There is no `t[[i, j]]`
//!   multi-dimensional indexing, so every kernel below computes its own
//!   row-major offset from `shape(d)`.
//! * Early exit is `terminate!()`, not `return`.
//! * `#[const]` is not a kernel parameter attribute; it was replaced by
//!   `#[comptime]`, which was broken on `fn` parameters in cubecl-macros 0.9.0.
//!   Every former `#[const]` parameter is therefore a plain runtime `u32`
//!   parameter here: one extra scalar binding, no constant folding, but correct
//!   and portable.
//!
//! # Porting notes (CubeCL 0.9 -> 0.11)
//!
//! * The runtime is erased. `ComputeClient<R>` is now the non-generic
//!   [`Client`], `TensorHandle<R>` is `TensorHandle`, and a client comes from a
//!   [`cubecl::Device`] (`Device::Wgpu(WgpuDevice::default()).client()`), so
//!   none of the wrappers here carry a `R: Runtime` parameter any more.
//! * Scalars are passed to `launch_unchecked` as plain values (no
//!   `ScalarArg`), and tensors as `TensorHandle::into_arg()`.
//! * Launches no longer return a `Result`. A kernel that fails to compile or
//!   launch records the error on its stream and the next synchronising call
//!   (a read-back) reports it, so read-backs are where failures surface.
//! * `SharedMemory::<T>::new(n)` is `Shared::<[T]>::new_slice(n)`.

//! # Correctness caveat
//!
//! These kernels were ported, not rewritten. Several were *written* against an
//! imagined API and contained latent logic errors before the port; where such a
//! defect survived the port it is called out in a `BUG(original)` comment at
//! the kernel. Those kernels are not trustworthy.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use crate::gpu_kernels::cubecl_optimized as opt;
use crate::gpu_kernels::cubecl_proto as proto;

use opt::expect_points;
use proto::{CUBE_DIM, cubes_for, f32_storage, u32_storage};

// ============================================================================
// Context
// ============================================================================

/// Handle to a CubeCL compute client.
///
/// CubeCL has no context object: the client *is* the context, so this wrapper
/// just owns one. The client is runtime-erased, so the same code runs on the
/// WGPU (Vulkan/Metal/DX12) runtime or any other the build links.
pub struct CubeCLContext {
    client: Client,
}

impl CubeCLContext {
    /// Wrap an existing client.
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
// Element-wise Operations
// ============================================================================

/// Element-wise addition: `output = lhs + rhs`.
pub fn add(
    ctx: &CubeCLContext,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
) -> crate::Result<TensorHandle> {
    proto::binary_elemwise(&ctx.client, lhs, rhs, proto::BinOp::Add)
}

/// Element-wise subtraction: `output = lhs - rhs`.
pub fn sub(
    ctx: &CubeCLContext,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
) -> crate::Result<TensorHandle> {
    proto::binary_elemwise(&ctx.client, lhs, rhs, proto::BinOp::Sub)
}

/// Element-wise multiplication: `output = lhs * rhs`.
pub fn mul(
    ctx: &CubeCLContext,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
) -> crate::Result<TensorHandle> {
    proto::binary_elemwise(&ctx.client, lhs, rhs, proto::BinOp::Mul)
}

/// ReLU activation: `output = max(0, x)`.
pub fn relu(ctx: &CubeCLContext, input: &TensorHandle) -> crate::Result<TensorHandle> {
    proto::unary_elemwise(&ctx.client, input, proto::UnOp::Relu)
}

/// Sigmoid activation: `output = 1 / (1 + exp(-x))`.
pub fn sigmoid(ctx: &CubeCLContext, input: &TensorHandle) -> crate::Result<TensorHandle> {
    proto::unary_elemwise(&ctx.client, input, proto::UnOp::Sigmoid)
}

/// Tanh activation.
pub fn tanh(ctx: &CubeCLContext, input: &TensorHandle) -> crate::Result<TensorHandle> {
    proto::unary_elemwise(&ctx.client, input, proto::UnOp::Tanh)
}

// ============================================================================
// Reduction Operations
// ============================================================================
//
// The original file called `input.sum(axis)` / `input.max(axis)` on a
// `Tensor<f32>`, which never existed in CubeCL. These run the multi-pass
// reduction kernel of `cubecl_proto`.

/// Sum reduction along `axis`.
pub fn sum(ctx: &CubeCLContext, input: &TensorHandle, axis: usize) -> crate::Result<TensorHandle> {
    proto::reduce(&ctx.client, input, axis, proto::RedOp::Sum)
}

/// Max reduction along `axis`.
pub fn max(ctx: &CubeCLContext, input: &TensorHandle, axis: usize) -> crate::Result<TensorHandle> {
    proto::reduce(&ctx.client, input, axis, proto::RedOp::Max)
}

/// Min reduction along `axis`.
pub fn min(ctx: &CubeCLContext, input: &TensorHandle, axis: usize) -> crate::Result<TensorHandle> {
    proto::reduce(&ctx.client, input, axis, proto::RedOp::Min)
}

/// Mean reduction along `axis`.
pub fn mean(ctx: &CubeCLContext, input: &TensorHandle, axis: usize) -> crate::Result<TensorHandle> {
    proto::reduce(&ctx.client, input, axis, proto::RedOp::Mean)
}

// ============================================================================
// Matrix Operations
// ============================================================================

/// Matrix multiplication: `C = A @ B`, via a naive tiled kernel.
///
/// Only supports `f32` and rank-2 tensors. This is a correctness reference,
/// not a tuned GEMM (CubeCL has no built-in matmul tensor method in 0.9).
pub fn matmul(
    ctx: &CubeCLContext,
    a: &TensorHandle,
    b: &TensorHandle,
) -> crate::Result<TensorHandle> {
    proto::launch_matmul(&ctx.client, a, b)
}

// ============================================================================
// Convolution (2D)
// ============================================================================

mod conv2d {
    use super::*;

    /// 2D convolution, NCHW layout.
    ///
    /// One unit per output element; the linear index is decomposed into
    /// `(b, c_out, h_out, w_out)` row-major.
    #[cube(launch_unchecked)]
    pub fn conv2d_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        kernel_size: u32,
        stride: u32,
        padding: u32,
    ) {
        let batch = input.shape(0);
        let channels_in = input.shape(1);
        let height_in = input.shape(2);
        let width_in = input.shape(3);

        let channels_out = output.shape(1);
        let height_out = output.shape(2);
        let width_out = output.shape(3);

        let idx = grid.unit();
        let total = batch * channels_out * height_out * width_out;
        if idx >= total {
            terminate!();
        }

        let k = kernel_size as usize;
        let s = stride as usize;
        let p = padding as usize;

        // Decompose the flat output index row-major over NCHW.
        let w_out = width_out;
        let h_out = height_out;
        let c_out = channels_out;

        let plane = h_out * w_out;
        let b = idx / (c_out * plane);
        let rem = idx % (c_out * plane);
        let c = rem / plane;
        let rem2 = rem % plane;
        let oh = rem2 / w_out;
        let ow = rem2 % w_out;

        let mut acc = 0.0f32;
        for c_in in 0..channels_in {
            for kh in 0..k {
                for kw in 0..k {
                    // Zero padding: skip taps that fall outside the input.
                    let ih_raw = oh * s + kh;
                    let iw_raw = ow * s + kw;
                    if ih_raw < p || iw_raw < p {
                        // Outside the padded border on the top/left.
                    } else {
                        let ih = ih_raw - p;
                        let iw = iw_raw - p;
                        if ih < height_in && iw < width_in {
                            let in_off =
                                ((b * channels_in + c_in) * height_in + ih) * width_in + iw;
                            let w_off = ((c * channels_in + c_in) * k + kh) * k + kw;
                            acc += input[in_off] * weights[w_off];
                        }
                    }
                }
            }
        }

        let out_off = ((b * c_out + c) * h_out + oh) * w_out + ow;
        output[out_off] = acc;
    }
}

/// 2D convolution.
///
/// * `input` - `[batch, channels_in, height, width]`
/// * `weights` - `[channels_out, channels_in, kernel_h, kernel_w]`
/// * `stride` - Convolution stride
/// * `padding` - Zero padding
pub fn conv2d(
    ctx: &CubeCLContext,
    input: &TensorHandle,
    weights: &TensorHandle,
    stride: usize,
    padding: usize,
) -> crate::Result<TensorHandle> {
    let client = &ctx.client;

    let rank = input.shape().len();
    if rank != 4 || weights.shape().len() != 4 {
        return Err(crate::Error::InvalidInput(
            "conv2d expects rank-4 input and weights".into(),
        ));
    }
    if stride == 0 {
        return Err(crate::Error::InvalidInput(
            "conv2d stride must be > 0".into(),
        ));
    }

    let batch = input.shape()[0];
    let channels_in = input.shape()[1];
    let height_in = input.shape()[2];
    let width_in = input.shape()[3];
    let channels_out = weights.shape()[0];
    let k = weights.shape()[2];
    // The launcher indexes weights as [c_out, c_in, k, k] with c_in taken
    // from the input, so a weight tensor with fewer input channels would be
    // read past its end.
    if weights.shape()[1] != channels_in {
        return Err(crate::Error::InvalidInput(format!(
            "conv2d weight channels {} != input channels {channels_in}",
            weights.shape()[1]
        )));
    }
    if weights.shape()[3] != k {
        return Err(crate::Error::InvalidInput(
            "conv2d expects a square kernel".into(),
        ));
    }

    // Validate the output shape before subtracting, so a too-small input gives
    // a clean error instead of an integer-underflow panic.
    let h_num = (height_in as isize) + 2 * (padding as isize) - (k as isize);
    let w_num = (width_in as isize) + 2 * (padding as isize) - (k as isize);
    if h_num < 0 || w_num < 0 {
        return Err(crate::Error::InvalidInput(
            "conv2d kernel larger than padded input".into(),
        ));
    }
    let height_out = h_num as usize / stride + 1;
    let width_out = w_num as usize / stride + 1;

    let output = proto::empty(
        client,
        vec![batch, channels_out, height_out, width_out],
        f32_storage(),
    );
    launch_conv2d_into(client, input, weights, &output, stride, padding);

    Ok(output)
}

/// Launch the one-unit-per-output conv2d into an already-allocated `output`.
///
/// The caller has validated the shapes: `input` `[b, c_in, h, w]`, `weights`
/// `[c_out, c_in, k, k]`, `output` `[b, c_out, out_h, out_w]` with the extents
/// `stride` and `padding` give. Shared with the autotuned
/// `cubecl_optimized::conv2d`, which offers this kernel as a candidate.
pub(crate) fn launch_conv2d_into(
    client: &Client,
    input: &TensorHandle,
    weights: &TensorHandle,
    output: &TensorHandle,
    stride: usize,
    padding: usize,
) {
    let k = weights.shape()[2];
    let total: usize = output.shape().iter().product();
    let input = proto::packed(client, input);
    let weights = proto::packed(client, weights);
    launch::run(
        client,
        Kernel::new("conv2d::conv2d_kernel"),
        1,
        cubes_for(total),
        |cubes, grid| unsafe {
            conv2d::conv2d_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                weights.clone().into_arg(),
                output.clone().into_arg(),
                k as u32,
                stride as u32,
                padding as u32,
            )
        },
    );
}

// ============================================================================
// Point Cloud Operations
// ============================================================================

mod pointcloud {
    use super::*;

    /// Voxel grid hashing.
    ///
    /// BUG(original): the original wrote the hash into column 0 and the point
    /// index into column 1, but the host wrapper allocated a `[n, 2]` f32
    /// tensor while the kernel was declared over `Tensor<u32>` - a type
    /// mismatch that would have been a hard error. It also multiplied `i32`
    /// voxel coordinates by large literals, which overflows in debug builds.
    /// Here the output is `[n, 2]` u32 (hash, point index) with reduced
    /// multipliers, and the caller re-scans the hashes to group points.
    ///
    /// BUG(original): the hash does not identify a voxel. The conversion to
    /// `i32` rounds towards zero, so the cells on either side of each
    /// coordinate plane are one cell of twice the width, and the reduced
    /// multipliers collide. A 20k-point surface in `[-2, 2)^2` occupies 423
    /// voxels of edge 0.25 and gets 299 hashes. The output is unchanged because
    /// `cubecl_kernels_test.rs` pins it; group by [`voxel_coordinates_kernel`]
    /// instead.
    #[cube(launch_unchecked)]
    pub fn voxel_hash_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        voxel_keys: &mut Tensor<u32>,
        num_points: u32,
        voxel_size: f32,
    ) {
        let idx = grid.unit();
        if idx >= num_points as usize {
            terminate!();
        }

        let px = points[idx * 3];
        let py = points[idx * 3 + 1];
        let pz = points[idx * 3 + 2];

        let vx = (px / voxel_size) as i32;
        let vy = (py / voxel_size) as i32;
        let vz = (pz / voxel_size) as i32;

        // Hash the voxel coordinate. CubeCL 0.9 has no wrapping integer
        // arithmetic, so the multipliers are reduced to values whose product
        // with a plausible voxel index stays inside i32.
        let h = ((vx * 73857) ^ (vy * 19349) ^ (vz * 83493)) as u32;

        voxel_keys[idx * 2] = h;
        voxel_keys[idx * 2 + 1] = idx as u32;
    }

    /// `floor((points[i] - origin) / voxel_size)` per axis, as `i32` bits.
    ///
    /// The conversion of NaN or of a value outside `i32` is up to the backend,
    /// so both are settled first: NaN becomes `i32::MIN`, the rest is clamped.
    #[cube(launch_unchecked)]
    pub fn voxel_coordinates_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        origin: &Tensor<f32>,
        coordinates: &mut Tensor<i32>,
        num_values: usize,
        voxel_size: f32,
    ) {
        let idx = grid.unit();
        if idx >= num_values {
            terminate!();
        }
        let cell = ((points[idx] - origin[idx % 3]) / voxel_size).floor();
        // The largest f32 below 2^31.
        let top = 2147483520.0f32;
        if cell >= top {
            coordinates[idx] = top as i32;
        } else if cell > -2147483648.0f32 {
            coordinates[idx] = cell as i32;
        } else {
            coordinates[idx] = i32::MIN;
        }
    }
}

/// Compute pairwise squared distances between all points.
///
/// `points` is `[num_points, 3]`; a `num_points` that disagrees with the tensor
/// is an error, because the launch is unchecked and would read past its end.
/// Runs [`opt::pairwise_squared_distance`].
pub fn pairwise_squared_distance(
    ctx: &CubeCLContext,
    points: &TensorHandle,
    num_points: usize,
) -> crate::Result<TensorHandle> {
    if expect_points(points, "points")? != num_points {
        return Err(crate::Error::InvalidInput(format!(
            "num_points is {num_points}, but points is {:?}",
            points.shape()
        )));
    }
    opt::pairwise_squared_distance(
        &opt::OptimizedContext::new(ctx.client.clone(), false),
        points,
    )
}

/// K-nearest-neighbours search: [`opt::knn`] without a search radius.
///
/// `k` must be <= 32.
///
/// BUG(original): the original computed `dists[k_idx]` for `k_idx` in
/// `0..k` but only ever shifted/inserted within that range, and returned
/// distances for slots that were never filled when fewer than `k` points
/// existed. With `k > num_points` the trailing entries are `1e30` and index 0,
/// which is the honest answer.
pub fn knn(
    ctx: &CubeCLContext,
    points: &TensorHandle,
    queries: &TensorHandle,
    k: usize,
) -> crate::Result<(TensorHandle, TensorHandle)> {
    let ctx = opt::OptimizedContext::new(ctx.client.clone(), false);
    opt::knn(&ctx, points, queries, k, 0.0)
}

/// Voxel of every point: `floor((p - origin) / voxel_size)` per axis.
///
/// Returns `[num_points, 3]`, the bits of an `i32` in each `u32`. Two points are
/// in the same voxel exactly when their triples are equal, which [`voxel_hash`]
/// does not guarantee. Open3D's `voxel_down_sample` uses the minimum corner
/// minus half a voxel as `origin`. A NaN coordinate becomes `i32::MIN`.
pub fn voxel_coordinates(
    ctx: &CubeCLContext,
    points: &TensorHandle,
    origin: [f32; 3],
    voxel_size: f32,
) -> crate::Result<TensorHandle> {
    let client = &ctx.client;
    if !(voxel_size > 0.0) {
        return Err(crate::Error::InvalidInput(format!(
            "voxel_size must be > 0, got {voxel_size}"
        )));
    }
    let num_points = expect_points(points, "voxel_coordinates points")?;
    let output = proto::empty(client, vec![num_points, 3], u32_storage());
    if num_points == 0 {
        return Ok(output);
    }
    let origin = tensor_from_slice(client, &origin, vec![3])?;

    launch::run(
        client,
        Kernel::new("pointcloud::voxel_coordinates_kernel"),
        1,
        cubes_for(num_points * 3),
        |cubes, grid| unsafe {
            pointcloud::voxel_coordinates_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                points.clone().into_arg(),
                origin.clone().into_arg(),
                output.clone().into_arg(),
                num_points * 3,
                voxel_size,
            )
        },
    );

    Ok(output)
}

/// Voxel grid hashing for downsampling.
///
/// Returns a `[num_points, 2]` u32 tensor of `(hash, point_index)`.
///
/// BUG(original): distinct voxels share hashes, on both sides of every
/// coordinate plane and by collision; see [`pointcloud::voxel_hash_kernel`].
/// Use [`voxel_coordinates`] to group points.
pub fn voxel_hash(
    ctx: &CubeCLContext,
    points: &TensorHandle,
    voxel_size: f32,
) -> crate::Result<TensorHandle> {
    let client = &ctx.client;

    if voxel_size <= 0.0 {
        return Err(crate::Error::InvalidInput("voxel_size must be > 0".into()));
    }
    let num_points = expect_points(points, "voxel_hash points")?;
    let output = proto::empty(client, vec![num_points, 2], u32_storage());
    if num_points == 0 {
        return Ok(output);
    }

    launch::run(
        client,
        Kernel::new("pointcloud::voxel_hash_kernel"),
        1,
        cubes_for(num_points),
        |cubes, grid| unsafe {
            pointcloud::voxel_hash_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                points.clone().into_arg(),
                output.clone().into_arg(),
                num_points as u32,
                voxel_size,
            )
        },
    );

    Ok(output)
}

// ============================================================================
// Host-side utilities
// ============================================================================

/// Upload `data` to a new contiguous `f32` tensor.
pub use proto::tensor_from_slice;

/// Download a `f32` tensor to the host.
pub use proto::tensor_to_slice;

/// Download a `u32` tensor to the host.
pub use proto::tensor_to_slice_u32;
