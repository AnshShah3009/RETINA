//! Optimized CubeCL GPU Kernels for RETINA
//!
//! Everything here was originally written against a CubeCL API that does not
//! exist, and nothing in this file had ever been compiled or run. See the
//! module header of [`crate::gpu_kernels::cubecl_backend`] for the porting
//! notes; the short version is that a `Client` *is* the context,
//! launches take `CubeCount`/`CubeDim`, tensors are [`TensorHandle`]s, kernels
//! use `#[cube(launch_unchecked)]`, early exit is `terminate!()`, and
//! `Tensor<T>` indexes a flat `usize` only.
//!
//! # What "optimized" meant, and what it means now
//!
//! The original file claimed five things it did not do:
//!
//! | Claim | Reality after the port |
//! |---|---|
//! | shared-memory tiling for conv | **true** for [`conv2d_opt::conv2d_kernel`] — one input tile plus the kernel halo is staged in shared memory, and each unit accumulates a small output block. Depthwise and transposed conv stay scalar |
//! | warp-shuffle reductions | **false** — [`reduction_opt::warp_reduce_sum`] returns its argument unchanged; it is now a *correct* (useless) identity, not a lie |
//! | atomic histogram | **false** — was `bins[bin] += 1` from every unit, i.e. a write race that loses counts. Now uses [`reduction_opt::histogram_kernel`] with real `Atomic<u32>::fetch_add` |
//! | fused kernels | **true**, trivially — see [`element_wise_opt`] |
//! | fp16 / tensor-core paths | **false** — `half::from_f32` is not a CubeCL type and `Tensor<half>` cannot be instantiated. Removed; see [`fp16_is_not_implemented`] |
//!
//! `conv2d` is the tiled kernel, and `knn` and the ICP normal equations are
//! tuned too; `crates/hal/tests/cubecl_3d.rs` times both against the
//! hand-written WGSL. The others are still correct scalar reference
//! implementations, no faster than [`crate::gpu_kernels::cubecl_backend`].
//! Where a defect in the original survived the port it is called out with a
//! `BUG(original)` comment, and where it is reachable from Rust the wrapper
//! carries the same marker.

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::gpu_kernels::ITEMS_PER_PASS;
use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use crate::gpu_kernels::cubecl_proto as proto;

use proto::{CUBE_DIM, cubes_for, f32_storage, u32_storage};

// ============================================================================
// Context with Performance Settings
// ============================================================================

/// Wrapper around a runtime-erased [`Client`] plus the precision flag
/// the original `OptimizedCubeCLContext` carried.
///
/// The original pinned itself to `WgpuDevice`, which is both a backend-specific
/// type and (on this crate's wgpu version) not `Clone`, so the `#[derive(Clone,
/// Debug)]` on it could never have compiled. Both traits are kept; the device
/// binding is not.
#[derive(Clone)]
pub struct OptimizedContext {
    client: Client,
    use_fp16: bool,
    tile_size: usize,
}

impl OptimizedContext {
    /// Wrap an existing compute client.
    ///
    /// `use_fp16` is retained only so callers keep their configuration; see
    /// [`fp16_is_not_implemented`] — nothing in this module honours it yet.
    pub fn new(client: Client, use_fp16: bool) -> Self {
        Self {
            client,
            use_fp16,
            tile_size: 16,
        }
    }

    /// Build a context from a device.
    pub fn from_device(device: &cubecl::Device, use_fp16: bool) -> Self {
        Self {
            client: proto::client_of(device),
            use_fp16,
            tile_size: 16,
        }
    }

    /// The underlying compute client.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Whether the caller asked for fp16. Currently advisory only.
    pub fn use_fp16(&self) -> bool {
        self.use_fp16
    }

    /// Tile edge length this context was configured with. Advisory: `conv2d`
    /// picks its own shared-memory tile so the kernel halo fits.
    pub fn tile_size(&self) -> usize {
        self.tile_size
    }
}

/// Point count of a `[n, 3]` tensor the kernels can index as flat `xyz` triples.
///
/// Padded rows are refused: CUDA pads the rows of `TensorHandle::empty`, and
/// reading such a tensor at `3 * i` would mix the padding into the points.
pub(crate) fn expect_points(t: &TensorHandle, what: &str) -> crate::Result<usize> {
    if t.shape().len() != 2 || t.shape()[1] != 3 {
        return Err(crate::Error::InvalidInput(format!(
            "{what} must be [n, 3], got {:?}",
            t.shape()
        )));
    }
    if t.shape()[0] > 1 && t.strides()[..] != [3, 1] {
        return Err(crate::Error::InvalidInput(format!(
            "{what} must be contiguous, got strides {:?}",
            t.strides()
        )));
    }
    Ok(t.shape()[0])
}

/// Whether this device can do `Atomic<f32>` add.
fn has_float_atomic_add(client: &Client) -> bool {
    client
        .properties()
        .atomic_type_usage(Type::atomic(ElemType::Float(cubecl::ir::FloatKind::F32)))
        .contains(cubecl::ir::features::AtomicUsage::Add)
}

fn has_uint_atomic_add(client: &Client) -> bool {
    client
        .properties()
        .atomic_type_usage(Type::atomic(ElemType::UInt(cubecl::ir::UIntKind::U32)))
        .contains(cubecl::ir::features::AtomicUsage::Add)
}

// ============================================================================
// Element-wise Operations (fused)
// ============================================================================
//
// These are the only claims in this file that were honest. They are written as
// `#[device]` helpers and inlined into the element-wise kernels below: a fused
// scalar helper called once per element beats two passes over memory, which was
// the actual intent.

mod element_wise_opt {
    use super::*;

    /// `max(0, lhs + rhs)`
    /// Inlined into the calling kernel by the `#[cube]` macro.
    #[cube]
    pub fn add_relu(lhs: f32, rhs: f32) -> f32 {
        max(lhs + rhs, 0.0)
    }

    /// `1 / (1 + exp(-(lhs + rhs)))`
    /// Inlined into the calling kernel by the `#[cube]` macro.
    #[cube]
    pub fn add_sigmoid(lhs: f32, rhs: f32) -> f32 {
        let sum = lhs + rhs;
        1.0 / (1.0 + (-sum).exp())
    }

    /// Fused multiply-add, `a * b + c`. Exists to show the fusion point; on a
    /// GPU backend `a * b + c` already lowers to a single FMA instruction, so
    /// this is not faster than writing the expression inline.
    /// Inlined into the calling kernel by the `#[cube]` macro.
    #[cube]
    pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
        a * b + c
    }

    /// Batch-norm followed by ReLU.
    ///
    /// Note the argument order: `(conv_out, scale, bias, mean, var, eps)`. The
    /// original called this "conv + batch norm + relu" but took the batch-norm
    /// output as an argument, so no convolution happens here and never did.
    /// Inlined into the calling kernel by the `#[cube]` macro.
    #[cube]
    pub fn conv_bn_relu(
        conv_out: f32,
        scale: f32,
        bias: f32,
        running_mean: f32,
        running_var: f32,
        epsilon: f32,
    ) -> f32 {
        let normalized = (conv_out - running_mean) / (running_var + epsilon).sqrt();
        max(normalized * scale + bias, 0.0)
    }

    /// Leaky ReLU. `alpha` must be in `(0, 1]` to be a leaky ReLU at all.
    /// Inlined into the calling kernel by the `#[cube]` macro.
    #[cube]
    pub fn leaky_relu(x: f32, alpha: f32) -> f32 {
        if x > 0.0 { x } else { x * alpha }
    }

    /// Exponential linear unit.
    /// Inlined into the calling kernel by the `#[cube]` macro.
    #[cube]
    pub fn elu(x: f32, alpha: f32) -> f32 {
        if x > 0.0 { x } else { alpha * (x.exp() - 1.0) }
    }
}

/// Which fused element-wise op to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedOp {
    AddRelu,
    AddSigmoid,
}

mod fused {
    use super::*;

    /// Dispatch the fused binary element-wise ops.
    #[cube(launch_unchecked)]
    pub fn fused_binary_kernel(
        grid: Grid,
        lhs: &Tensor<f32>,
        rhs: &Tensor<f32>,
        output: &mut Tensor<f32>,
        n: usize,
        op: u32,
    ) {
        let i = grid.unit();
        if i >= n {
            terminate!();
        }
        let a = lhs[i];
        let b = rhs[i];
        // 0 = add_relu, 1 = add_sigmoid
        if op == 0 {
            output[i] = element_wise_opt::add_relu(a, b);
        } else {
            output[i] = element_wise_opt::add_sigmoid(a, b);
        }
    }

    /// Dispatch the fused unary element-wise ops.
    #[cube(launch_unchecked)]
    pub fn fused_unary_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        n: usize,
        op: u32,
    ) {
        let i = grid.unit();
        if i >= n {
            terminate!();
        }
        let x = input[i];
        // 0 = leaky_relu(0.01), 1 = elu(1.0)
        if op == 0 {
            output[i] = element_wise_opt::leaky_relu(x, 0.01);
        } else {
            output[i] = element_wise_opt::elu(x, 1.0);
        }
    }
}

/// `output = max(0, lhs + rhs)` — one pass over memory instead of two.
pub fn add_relu(
    ctx: &OptimizedContext,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
) -> crate::Result<TensorHandle> {
    fused_binary(ctx, lhs, rhs, FusedOp::AddRelu)
}

/// `output = sigmoid(lhs + rhs)` — one pass over memory instead of two.
pub fn add_sigmoid(
    ctx: &OptimizedContext,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
) -> crate::Result<TensorHandle> {
    fused_binary(ctx, lhs, rhs, FusedOp::AddSigmoid)
}

/// Leaky ReLU with the conventional `alpha = 0.01`.
pub fn leaky_relu(ctx: &OptimizedContext, input: &TensorHandle) -> crate::Result<TensorHandle> {
    fused_unary(ctx, input, 0)
}

/// ELU with the conventional `alpha = 1.0`.
pub fn elu(ctx: &OptimizedContext, input: &TensorHandle) -> crate::Result<TensorHandle> {
    fused_unary(ctx, input, 1)
}

fn fused_binary(
    ctx: &OptimizedContext,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
    op: FusedOp,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    if lhs.shape() != rhs.shape() {
        return Err(crate::Error::InvalidInput(format!(
            "shape mismatch: {:?} vs {:?}",
            lhs.shape(),
            rhs.shape()
        )));
    }
    let n: usize = lhs.shape().iter().product();
    let output = proto::empty(client, lhs.shape().clone(), f32_storage());

    let op_code = match op {
        FusedOp::AddRelu => 0u32,
        FusedOp::AddSigmoid => 1u32,
    };

    launch::run(
        client,
        Kernel::new("fused::fused_binary_kernel"),
        1,
        cubes_for(n),
        |cubes, grid| unsafe {
            fused::fused_binary_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                lhs.clone().into_arg(),
                rhs.clone().into_arg(),
                output.clone().into_arg(),
                n,
                op_code,
            )
        },
    );

    Ok(output)
}

fn fused_unary(
    ctx: &OptimizedContext,
    input: &TensorHandle,
    op: u32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let n: usize = input.shape().iter().product();
    let output = proto::empty(client, input.shape().clone(), f32_storage());

    launch::run(
        client,
        Kernel::new("fused::fused_unary_kernel"),
        1,
        cubes_for(n),
        |cubes, grid| unsafe {
            fused::fused_unary_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                n,
                op,
            )
        },
    );

    Ok(output)
}

// ============================================================================
// Convolution
// ============================================================================
//
// `conv2d_kernel` stages one input tile, plus the halo the kernel footprint
// needs, in shared memory. Each unit then accumulates a 2×2 block of outputs
// from that tile. The sum is still over `(c_in, ky, kx)` in that order.
// Depthwise and transposed conv stay one-unit-per-output.

/// Units along each edge of a conv cube. 8×8 = 64, the same cube size as
/// [`CUBE_DIM`]. The kernel hard-codes this edge.
const CONV_THREADS: usize = 8;
/// Outputs each unit owns along one edge. The kernel hard-codes this too.
const CONV_BLOCK: usize = 2;
/// Shared-memory edge, in f32 elements. 48² × 4 = 9 KiB, under the 16 KiB
/// workgroup storage WebGPU and Vulkan guarantee.
const CONV_SMEM_EDGE: usize = 48;
/// `SharedMemory::new` takes one comptime `usize`. A product of two unsuffixed
/// literals is an `i32` in a `#[cube]` kernel, so the element count is a
/// single constant.
const CONV_SMEM_ELEMS: usize = CONV_SMEM_EDGE * CONV_SMEM_EDGE;

/// Output-tile edge for `stride`.
///
/// `(tile - 1) * stride` is the input span between the first and last output
/// of the tile. Keeping that span strictly inside [`CONV_SMEM_EDGE`] leaves at
/// least one kernel row of room, so a panel of the footprint always fits in
/// the shared buffer next to the tile.
fn conv_tile_edge(stride: usize) -> usize {
    let preferred = CONV_THREADS * CONV_BLOCK;
    if stride == 0 {
        return 1;
    }
    let max_fit = (CONV_SMEM_EDGE - 1) / stride + 1;
    preferred.min(max_fit.max(1))
}

/// Geometry check shared by the two conv wrappers: computes the output extent
/// from the input, rejecting configurations that would underflow.
fn conv_output_extent(
    extent: usize,
    k: usize,
    stride: usize,
    padding: usize,
) -> crate::Result<usize> {
    if stride == 0 {
        return Err(crate::Error::InvalidInput("stride must be > 0".into()));
    }
    if k == 0 {
        return Err(crate::Error::InvalidInput("kernel_size must be > 0".into()));
    }
    let num = extent as isize + 2 * (padding as isize) - (k as isize);
    if num < 0 {
        return Err(crate::Error::InvalidInput(format!(
            "kernel {k} larger than padded input {extent}"
        )));
    }
    Ok(num as usize / stride + 1)
}

mod conv2d_opt {
    use super::*;

    /// Plain 2D convolution, NCHW.
    ///
    /// * `input` — `[batch, channels_in, height, width]`
    /// * `weights` — `[channels_out, channels_in, k, k]`
    /// * `output` — `[batch, channels_out, out_h, out_w]`
    ///
    /// One cube owns a `tile × tile` output block for a single `(batch,
    /// channel_out)`. The cube cooperatively copies that block's input window,
    /// including the halo `kernel_size` adds beyond the tile, into shared
    /// memory. Each unit then accumulates a 2×2 block of outputs from the
    /// staged window. The shared edge is 48, matching [`CONV_SMEM_EDGE`]; the
    /// host passes a `tile` whose input span fits in that edge.
    ///
    /// Panels keep the sum identical to the scalar loop. A panel is a
    /// contiguous `(ky, kx)` sub-rectangle of the footprint. Input channels
    /// are outermost, then `ky`, then `kx`. When the whole footprint fits, the
    /// panel is the footprint. When only the width fits, `ky` is split into
    /// strips that still cover every `kx`. When the width does not fit, each
    /// panel is a single `ky` and a strip of `kx`.
    ///
    /// Every unit runs the same number of load iterations and reaches both
    /// `sync_cube` calls, including units whose outputs lie past the image.
    ///
    /// BUG(original): the original computed `b`, `oy`, `ox` from a single flat
    /// index divided by `(out_height * out_width)`, so every unit in every
    /// channel of a batch wrote to channel 0 — the output tensor was `1`
    /// everywhere except `out[0]`/`out[1]`/`out[2]` for channels 0, 1, 2.
    /// It then indexed `input[[b, c_in, in_y, in_x]]` and
    /// `kernel[[b, c_in, ky, kx]]`, using the *batch* index into the weight
    /// tensor (which has no batch axis at all) and ignoring `channels_out`
    /// entirely. Both are fixed here: the output index is decomposed row-major
    /// over NCHW and the weight offset is `((c_out * channels_in + c_in) * k +
    /// ky) * k + kx`, matching `cubecl_backend::conv2d`.
    #[cube(launch_unchecked)]
    pub fn conv2d_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        tile: usize,
    ) {
        let channels_in = input.shape(1);
        let height_in = input.shape(2);
        let width_in = input.shape(3);

        let channels_out = output.shape(1);
        let height_out = output.shape(2);
        let width_out = output.shape(3);

        // 8×8 cube, 2×2 outputs per unit. These match CONV_THREADS and
        // CONV_BLOCK. The names are passed as usize constants: an unsuffixed
        // product is an i32 inside #[cube] and cannot size shared memory.
        let tx = UNIT_POS_X as usize;
        let ty = UNIT_POS_Y as usize;
        let tid = ty * CONV_THREADS + tx;

        let z = grid.cube_z() as usize;
        let b = z / channels_out;
        let c_out = z % channels_out;
        let oy0 = grid.cube_y() as usize * tile;
        let ox0 = grid.cube_x() as usize * tile;

        let mut acc = Array::new(4usize);
        acc[0] = 0.0f32;
        acc[1] = 0.0f32;
        acc[2] = 0.0f32;
        acc[3] = 0.0f32;

        let mut smem = Shared::<[f32]>::new_slice(CONV_SMEM_ELEMS);

        // Rows (and columns) of input between the first and last output.
        // The host keeps this strictly below CONV_SMEM_EDGE.
        let span = (tile - 1) * stride;
        let room = CONV_SMEM_EDGE - span;

        for c_in in 0..channels_in {
            let mut ky0 = 0usize;
            while ky0 < kernel_size {
                let mut ky_len = kernel_size - ky0;
                if ky_len > room {
                    ky_len = room;
                }
                // A kx split inside a multi-row ky strip would finish one kx
                // panel for every ky in the strip before the next panel, which
                // is not `(ky, kx)` order. One ky at a time preserves the sum.
                if span + kernel_size > CONV_SMEM_EDGE {
                    ky_len = 1usize;
                }

                let mut kx0 = 0usize;
                while kx0 < kernel_size {
                    let mut kx_len = kernel_size - kx0;
                    if kx_len > room {
                        kx_len = room;
                    }

                    let panel_h = span + ky_len;
                    let panel_w = span + kx_len;
                    let nload = panel_h * panel_w;
                    // Same trip count on every unit, so the barrier below stays
                    // in uniform control flow. 8×8 = CONV_THREADS².
                    let cube_units = CONV_THREADS * CONV_THREADS;
                    let trips = (nload + cube_units - 1usize) / cube_units;
                    let mut t = 0usize;
                    while t < trips {
                        let i = tid + t * cube_units;
                        if i < nload {
                            let ly = i / panel_w;
                            let lx = i % panel_w;
                            let in_y = oy0 * stride + ky0 + ly;
                            let in_x = ox0 * stride + kx0 + lx;
                            let mut v = 0.0f32;
                            if in_y >= padding && in_x >= padding {
                                let iy = in_y - padding;
                                let ix = in_x - padding;
                                if iy < height_in && ix < width_in {
                                    v = input[((b * channels_in + c_in) * height_in + iy)
                                        * width_in
                                        + ix];
                                }
                            }
                            smem[i] = v;
                        }
                        t += 1;
                    }
                    sync_cube();

                    for by in 0usize..CONV_BLOCK {
                        for bx in 0usize..CONV_BLOCK {
                            let local_oy = ty * CONV_BLOCK + by;
                            let local_ox = tx * CONV_BLOCK + bx;
                            if local_oy < tile && local_ox < tile {
                                let oy = oy0 + local_oy;
                                let ox = ox0 + local_ox;
                                if oy < height_out && ox < width_out {
                                    for ky in 0..ky_len {
                                        for kx in 0..kx_len {
                                            let ky_abs = ky0 + ky;
                                            let kx_abs = kx0 + kx;
                                            let in_y = oy * stride + ky_abs;
                                            let in_x = ox * stride + kx_abs;
                                            // Same zero-padding skip as the scalar loop,
                                            // so out-of-bounds taps are not added.
                                            if in_y >= padding && in_x >= padding {
                                                let iy = in_y - padding;
                                                let ix = in_x - padding;
                                                if iy < height_in && ix < width_in {
                                                    let sy = local_oy * stride + ky;
                                                    let sx = local_ox * stride + kx;
                                                    let w_off = ((c_out * channels_in + c_in)
                                                        * kernel_size
                                                        + ky_abs)
                                                        * kernel_size
                                                        + kx_abs;
                                                    let slot = by * CONV_BLOCK + bx;
                                                    let mut partial = acc[slot];
                                                    partial +=
                                                        smem[sy * panel_w + sx] * weights[w_off];
                                                    acc[slot] = partial;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    sync_cube();

                    kx0 += kx_len;
                }
                ky0 += ky_len;
            }
        }

        for by in 0usize..CONV_BLOCK {
            for bx in 0usize..CONV_BLOCK {
                let local_oy = ty * CONV_BLOCK + by;
                let local_ox = tx * CONV_BLOCK + bx;
                if local_oy < tile && local_ox < tile {
                    let oy = oy0 + local_oy;
                    let ox = ox0 + local_ox;
                    if oy < height_out && ox < width_out {
                        let slot = by * CONV_BLOCK + bx;
                        output[((b * channels_out + c_out) * height_out + oy) * width_out + ox] =
                            acc[slot];
                    }
                }
            }
        }
    }

    /// Depthwise convolution, NCHW, one unit per output element.
    ///
    /// * `input` — `[batch, channels, height, width]`
    /// * `weights` — `[channels, k, k]`
    ///
    /// BUG(original): none that survive. The indexing here was already
    /// row-major over NCHW and the weight layout matches. The unsigned
    /// arithmetic around the padding offset (`oy * stride - padding` where
    /// `padding` could exceed `oy * stride`) would have wrapped around rather
    /// than going negative, but the `padding > oy*stride` case only arises when
    /// padding exceeds the input extent, which the wrapper now rejects.
    #[cube(launch_unchecked)]
    pub fn depthwise_conv2d_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        kernel_size: usize,
        stride: usize,
        padding: usize,
    ) {
        let batch = input.shape(0);
        let channels = input.shape(1);
        let height_in = input.shape(2);
        let width_in = input.shape(3);

        let out_height = output.shape(2);
        let out_width = output.shape(3);

        let idx = grid.unit();
        let plane = channels * out_height * out_width;
        let total = batch * plane;
        if idx >= total {
            terminate!();
        }

        let b = idx / plane;
        let rem = idx % plane;
        let c = rem / (out_height * out_width);
        let rem2 = rem % (out_height * out_width);
        let oy = rem2 / out_width;
        let ox = rem2 % out_width;

        let in_y_start = oy * stride;
        let in_x_start = ox * stride;

        let mut sum = 0.0f32;

        for ky in 0..kernel_size {
            for kx in 0..kernel_size {
                let raw_y = in_y_start + ky;
                let raw_x = in_x_start + kx;

                if raw_y >= padding && raw_x >= padding {
                    let iy = raw_y - padding;
                    let ix = raw_x - padding;
                    if iy < height_in && ix < width_in {
                        sum += input[((b * channels + c) * height_in + iy) * width_in + ix]
                            * weights[(c * kernel_size + ky) * kernel_size + kx];
                    }
                }
            }
        }

        output[idx] = sum;
    }

    /// Transposed convolution (gather formulation), NCHW.
    ///
    /// * `input` — `[batch, channels_in, height, width]`
    /// * `weights` — `[channels_in, channels_out, k, k]`
    ///
    /// Output extent follows the standard definition
    /// `out = (in - 1) * stride - 2 * padding + kernel_size + output_padding`.
    ///
    /// BUG(original): this function did not compute a transposed convolution.
    /// `in_y_start`/`in_x_start` were a single scalar computed from the
    /// *output* coordinate with no reference to `ky`/`kx`, so for every tap it
    /// read the same input pixel and the sum degenerated to `k * k` copies of
    /// one product; it also looped `kx` over the weight index in the *y* guard
    /// (copy-paste bug), read `input[[b, c_out, ...]]` using the output channel
    /// to index the input channels, read `kernel[[c_out, 0, ky, kx]]` — a
    /// second output-channel mix-up — and could underflow the unsigned
    /// expression `(kernel_size - padding)` when `padding > kernel_size`.
    ///
    /// It is replaced with the textbook gather:
    ///
    /// ```text
    /// out[b, co, oy, ox] = sum_{ci, ky, kx}
    ///     w[ci, co, ky, kx] * in[b, ci, oy + padding - ky, ox + padding - kx]
    /// ```
    ///
    /// This is verified against a CPU reference by
    /// `tests/cubecl_kernels_test.rs`.
    #[cube(launch_unchecked)]
    pub fn transposed_conv2d_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        kernel_size: usize,
        padding: usize,
    ) {
        let batch = input.shape(0);
        let channels_in = input.shape(1);
        let height_in = input.shape(2);
        let width_in = input.shape(3);
        let channels_out = weights.shape(1);

        let out_height = output.shape(2);
        let out_width = output.shape(3);

        let idx = grid.unit();
        let plane = channels_out * out_height * out_width;
        let total = batch * plane;
        if idx >= total {
            terminate!();
        }

        let b = idx / plane;
        let rem = idx % plane;
        let c_out = rem / (out_height * out_width);
        let rem2 = rem % (out_height * out_width);
        let oy = rem2 / out_width;
        let ox = rem2 % out_width;

        let mut sum = 0.0f32;

        for c_in in 0..channels_in {
            for ky in 0..kernel_size {
                let iy_raw = oy + padding;
                if ky > iy_raw {
                    // Falls in the zero padding above the input.
                } else {
                    let iy = iy_raw - ky;
                    if iy < height_in {
                        for kx in 0..kernel_size {
                            let ix_raw = ox + padding;
                            if kx <= ix_raw {
                                let ix = ix_raw - kx;
                                if ix < width_in {
                                    let in_off =
                                        ((b * channels_in + c_in) * height_in + iy) * width_in + ix;
                                    let w_off = ((c_in * channels_out + c_out) * kernel_size + ky)
                                        * kernel_size
                                        + kx;
                                    sum += input[in_off] * weights[w_off];
                                }
                            }
                        }
                    }
                }
            }
        }

        output[idx] = sum;
    }
}

fn expect_rank4(tensor: &TensorHandle, what: &str) -> crate::Result<(usize, usize, usize, usize)> {
    if tensor.shape().len() != 4 {
        return Err(crate::Error::InvalidInput(format!(
            "{what} must be rank 4, got {:?}",
            tensor.shape()
        )));
    }
    Ok((
        tensor.shape()[0],
        tensor.shape()[1],
        tensor.shape()[2],
        tensor.shape()[3],
    ))
}

/// Validated conv2d geometry: `(batch, c_out, out_h, out_w)`.
fn conv2d_output_shape(
    input: &TensorHandle,
    weights: &TensorHandle,
    stride: usize,
    padding: usize,
) -> crate::Result<(usize, usize, usize, usize)> {
    let (batch, c_in, h, w) = expect_rank4(input, "conv2d input")?;
    let (c_out, wc_in, k, kw) = expect_rank4(weights, "conv2d weights")?;
    if kw != k {
        return Err(crate::Error::InvalidInput(
            "conv2d expects a square kernel".into(),
        ));
    }
    if wc_in != c_in {
        return Err(crate::Error::InvalidInput(format!(
            "weight channels {wc_in} != input channels {c_in}"
        )));
    }
    let out_h = conv_output_extent(h, k, stride, padding)?;
    let out_w = conv_output_extent(w, k, stride, padding)?;
    Ok((batch, c_out, out_h, out_w))
}

/// The conv2d candidates the autotuner chooses between.
type Conv2dTuneInputs = (TensorHandle, TensorHandle, TensorHandle, usize, usize);

/// Autotune key for [`conv2d`].
///
/// Channels, kernel, stride and padding are exact: they change which kernel
/// wins. The spatial extent and batch are rounded up to a power of two so a
/// video stream of slightly different frame sizes tunes once, not per size.
fn conv2d_tune_key(inputs: &Conv2dTuneInputs) -> String {
    let (input, weights, _, stride, padding) = inputs;
    let s = input.shape();
    let k = weights.shape();
    format!(
        "b{}_ci{}_co{}_h{}_w{}_k{}_s{}_p{}",
        s[0].next_power_of_two(),
        s[1],
        k[0],
        s[2].next_power_of_two(),
        s[3].next_power_of_two(),
        k[2],
        stride,
        padding
    )
}

/// 2D convolution, autotuned (CubeCL 0.11 `LocalTuner`).
///
/// * `input` — `[batch, channels_in, height, width]`
/// * `weights` — `[channels_out, channels_in, k, k]`
///
/// The two candidates are the one-unit-per-output kernel
/// (`cubecl_backend::conv2d`) and the shared-memory tiled kernel
/// ([`conv2d_tiled`]). Neither wins everywhere: measured on an RTX 5070 Ti,
/// the tiled kernel is 2.2x slower on a 16->32-channel 240p layer and roughly
/// even on a 1-channel 1080p 5x5 one. The first call for a [key](conv2d_tune_key)
/// benchmarks both on the call's own inputs and every later call runs the
/// faster one; with cubecl's default `persistence` the choice is cached on
/// disk across runs. Both kernels sum in the same `(c_in, ky, kx)` order, so
/// the choice does not change the result.
pub fn conv2d(
    ctx: &OptimizedContext,
    input: &TensorHandle,
    weights: &TensorHandle,
    stride: usize,
    padding: usize,
) -> crate::Result<TensorHandle> {
    use cubecl::tune::{LocalTuner, Tunable, TunableSet, local_tuner};

    static TUNER: LocalTuner<String, cubecl::device::DeviceId> = local_tuner!("conv2d");

    let client = ctx.client();
    let (batch, c_out, out_h, out_w) = conv2d_output_shape(input, weights, stride, padding)?;
    let output = proto::empty(client, vec![batch, c_out, out_h, out_w], f32_storage());
    if batch == 0 || c_out == 0 || out_h == 0 || out_w == 0 {
        return Ok(output);
    }

    let device = client.service_id().device;
    // The set is built once per device and captures that device's client.
    let tune_client = client.clone();
    let set = TUNER.init(&device, move || {
        let direct = tune_client.clone();
        let tiled = tune_client.clone();
        TunableSet::<String, Conv2dTuneInputs, ()>::new_cloning_inputs(conv2d_tune_key)
            .with(Tunable::new(
                "conv2d_direct",
                move |(input, weights, output, stride, padding): Conv2dTuneInputs| {
                    crate::gpu_kernels::cubecl_backend::launch_conv2d_into(
                        &direct, &input, &weights, &output, stride, padding,
                    );
                    Ok::<(), String>(())
                },
            ))
            .with(Tunable::new(
                "conv2d_tiled",
                move |(input, weights, output, stride, padding): Conv2dTuneInputs| {
                    launch_conv2d_tiled_into(&tiled, &input, &weights, &output, stride, padding);
                    Ok::<(), String>(())
                },
            ))
    });
    TUNER.execute(
        &device,
        client,
        set,
        (
            input.clone(),
            weights.clone(),
            output.clone(),
            stride,
            padding,
        ),
    );

    Ok(output)
}

/// 2D convolution through the shared-memory tiled kernel only.
///
/// * `input` — `[batch, channels_in, height, width]`
/// * `weights` — `[channels_out, channels_in, k, k]`
///
/// [`conv2d`] picks between this and the direct kernel per shape; this entry
/// point exists so the tiled kernel stays directly testable and benchmarkable.
///
/// BUG(original): see [`conv2d_opt::conv2d_kernel`] — the original collapsed
/// every output channel onto channel 0 and indexed the weight tensor with the
/// batch index. Fixed here, and now numerically verified.
pub fn conv2d_tiled(
    ctx: &OptimizedContext,
    input: &TensorHandle,
    weights: &TensorHandle,
    stride: usize,
    padding: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (batch, c_out, out_h, out_w) = conv2d_output_shape(input, weights, stride, padding)?;
    let output = proto::empty(client, vec![batch, c_out, out_h, out_w], f32_storage());
    if batch == 0 || c_out == 0 || out_h == 0 || out_w == 0 {
        return Ok(output);
    }
    launch_conv2d_tiled_into(client, input, weights, &output, stride, padding);
    Ok(output)
}

/// Launch the tiled conv2d kernel into an already-allocated, validated,
/// non-empty `output`.
fn launch_conv2d_tiled_into(
    client: &Client,
    input: &TensorHandle,
    weights: &TensorHandle,
    output: &TensorHandle,
    stride: usize,
    padding: usize,
) {
    let k = weights.shape()[2];
    let (batch, c_out, out_h, out_w) = (
        output.shape()[0],
        output.shape()[1],
        output.shape()[2],
        output.shape()[3],
    );
    let tile = conv_tile_edge(stride);
    let cubes_x = (out_w as u32).div_ceil(tile as u32);
    let cubes_y = (out_h as u32).div_ceil(tile as u32);
    let cubes_z = (batch * c_out) as u32;

    launch::run(
        client,
        Kernel::new("conv2d_opt::conv2d_kernel"),
        1,
        CubeCount::new_3d(cubes_x, cubes_y, cubes_z),
        |cubes, grid| unsafe {
            conv2d_opt::conv2d_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_2d(CONV_THREADS as u32, CONV_THREADS as u32),
                grid,
                input.clone().into_arg(),
                weights.clone().into_arg(),
                output.clone().into_arg(),
                k,
                stride,
                padding,
                tile,
            )
        },
    );
}

/// Depthwise-separable convolution.
///
/// * `input` — `[batch, channels, height, width]`
/// * `weights` — `[channels, k, k]`
pub fn depthwise_conv2d(
    ctx: &OptimizedContext,
    input: &TensorHandle,
    weights: &TensorHandle,
    stride: usize,
    padding: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (batch, channels, h, w) = expect_rank4(input, "depthwise_conv2d input")?;
    if weights.shape().len() != 3 {
        return Err(crate::Error::InvalidInput(format!(
            "depthwise weights must be [channels, k, k], got {:?}",
            weights.shape()
        )));
    }
    if weights.shape()[0] != channels {
        return Err(crate::Error::InvalidInput(format!(
            "depthwise weights have {} channels, input has {channels}",
            weights.shape()[0]
        )));
    }
    let k = weights.shape()[1];
    if weights.shape()[2] != k {
        return Err(crate::Error::InvalidInput(
            "depthwise_conv2d expects a square kernel".into(),
        ));
    }

    let out_h = conv_output_extent(h, k, stride, padding)?;
    let out_w = conv_output_extent(w, k, stride, padding)?;

    let output = proto::empty(client, vec![batch, channels, out_h, out_w], f32_storage());

    launch::run(
        client,
        Kernel::new("conv2d_opt::depthwise_conv2d_kernel"),
        k * k,
        cubes_for(batch * channels * out_h * out_w),
        |cubes, grid| unsafe {
            conv2d_opt::depthwise_conv2d_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                weights.clone().into_arg(),
                output.clone().into_arg(),
                k,
                stride,
                padding,
            )
        },
    );

    Ok(output)
}

/// Transposed convolution (deconvolution).
///
/// * `input` — `[batch, channels_in, height, width]`
/// * `weights` — `[channels_in, channels_out, k, k]`
///
/// BUG(original): the original was not a transposed convolution at all; see
/// [`conv2d_opt::transposed_conv2d_kernel`]. It is replaced with the textbook
/// gather and numerically verified.
pub fn transposed_conv2d(
    ctx: &OptimizedContext,
    input: &TensorHandle,
    weights: &TensorHandle,
    stride: usize,
    padding: usize,
    output_padding: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (batch, c_in, h, w) = expect_rank4(input, "transposed_conv2d input")?;
    let (wc_in, c_out, k, kw) = expect_rank4(weights, "transposed_conv2d weights")?;
    if kw != k {
        return Err(crate::Error::InvalidInput(
            "transposed_conv2d expects a square kernel".into(),
        ));
    }
    if wc_in != c_in {
        return Err(crate::Error::InvalidInput(format!(
            "weight input channels {wc_in} != input channels {c_in}"
        )));
    }
    if stride == 0 {
        return Err(crate::Error::InvalidInput("stride must be > 0".into()));
    }

    let out_h = (h - 1) * stride + k;
    let out_w = (w - 1) * stride + k;
    if out_h < 2 * padding + output_padding || out_w < 2 * padding + output_padding {
        return Err(crate::Error::InvalidInput(format!(
            "output_padding {output_padding} / padding {padding} exceed the {out_h}x{out_w} output"
        )));
    }
    let out_h = out_h - 2 * padding + output_padding;
    let out_w = out_w - 2 * padding + output_padding;

    let output = proto::empty(client, vec![batch, c_out, out_h, out_w], f32_storage());

    launch::run(
        client,
        Kernel::new("conv2d_opt::transposed_conv2d_kernel"),
        k * k,
        cubes_for(batch * c_out * out_h * out_w),
        |cubes, grid| unsafe {
            conv2d_opt::transposed_conv2d_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                weights.clone().into_arg(),
                output.clone().into_arg(),
                k,
                padding,
            )
        },
    );

    Ok(output)
}

// ============================================================================
// Reductions
// ============================================================================

mod reduction_opt {
    use super::*;

    /// The "warp reduction" from the original file.
    ///
    /// BUG(original): it was a no-op dressed up as one. It took a value,
    /// stored it in `result`, and returned `result`, while claiming to perform
    /// a shuffle reduction. Anything built on it computed a per-element partial
    /// and called it a sum.
    ///
    /// The port keeps it as the identity it actually was, but with an honest
    /// name and an honest comment: CubeCL 0.9 exposes no cross-unit reduction
    /// primitive, so there is nothing to call. Building an atomic accumulator
    /// on top of it is what [`histogram_kernel`] does for a histogram; a
    /// general float sum would need the same and is *not* worth it.
    /// Inlined into the calling kernel by the `#[cube]` macro.
    #[cube]
    pub fn reduce_partial(value: f32) -> f32 {
        // Deliberately the identity. See the doc comment: the original
        // claimed to be a warp-shuffle reduction and was not one.
        value
    }

    /// Per-cube partial sums: each unit sums `block_size` consecutive elements.
    ///
    /// `output` is `[ceil(len / block_size)]` — a partial-sum vector, **not** a
    /// full reduction. Summing `output` on the host completes it. See
    /// [`partial_block_sum`] for the documented wrapper.
    #[cube(launch_unchecked)]
    pub fn block_sum_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        len: usize,
        block_size: usize,
    ) {
        let idx = grid.unit();
        let blocks = (len + block_size - 1) / block_size;
        if idx >= blocks {
            terminate!();
        }

        let mut sum = 0.0f32;
        for i in 0..block_size {
            let pos = idx * block_size + i;
            if pos < len {
                sum += input[pos];
            }
        }

        output[idx] = sum;
    }

    /// Histogram with real `Atomic<u32>` increments.
    ///
    /// The original was `bins[bin] += 1` executed by every unit independently —
    /// a lost-update race, so the result depended on how the driver happened to
    /// schedule writes and was wrong whenever two units landed in the same bin.
    /// The comment "Atomic increment would be used here" was an aspiration, not
    /// an implementation; `bins` is `&mut Tensor<u32>` and CubeCL 0.9's
    /// `Tensor<T>` has no atomic accessors, so it could not be fixed by adding a
    /// keyword. The kernel now takes `&Tensor<Atomic<u32>>` and uses
    /// `fetch_add`.
    ///
    /// One unit per input element.
    #[cube(launch_unchecked)]
    pub fn histogram_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        bins: &Tensor<Atomic<u32>>,
        len: usize,
        num_bins: usize,
        min_val: f32,
        max_val: f32,
    ) {
        let idx = grid.unit();
        if idx >= len {
            terminate!();
        }

        let val = input[idx];
        let span = max_val - min_val;
        if span <= 0.0 {
            terminate!();
        }

        // NaN has no bin. It is dropped here because the result of converting
        // it to an integer is up to the backend.
        if val.is_nan() {
            terminate!();
        }

        let scaled = (val - min_val) / span * num_bins as f32;
        // Values at or above `max_val` belong in the last bin; anything below
        // `min_val` is clamped into the first. Clamping before the conversion
        // keeps the infinities and values far outside the range in their bin.
        if scaled >= num_bins as f32 {
            bins[num_bins - 1].fetch_add(1u32);
        } else if scaled > 0.0 {
            bins[scaled as usize].fetch_add(1u32);
        } else {
            bins[0].fetch_add(1u32);
        }
    }

    /// Per-element index of the maximum value.
    ///
    /// BUG(original): this is not argmax and never was. It ran **one unit per
    /// input element** and wrote `values[i] = input[i]`,
    /// `indices[i] = i`, i.e. it was a copy of the input plus `0, 1, 2, ...`.
    /// There was no cross-element comparison anywhere, so there was no maximum
    /// to report and "track global max" never happened.
    ///
    /// Making it a true argmax needs a reduction, and there is no atomic float
    /// add that works (sums need a separate count) and no portable float
    /// `fetch_max` path through `Tensor`. So the honest port keeps the
    /// per-element behaviour under an accurate name and exposes it as
    /// [`element_values_and_indices`]; a real argmax is left for a reduction
    /// pass that does not exist in this crate.
    #[cube(launch_unchecked)]
    pub fn values_and_indices_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        values: &mut Tensor<f32>,
        indices: &mut Tensor<u32>,
    ) {
        let idx = grid.unit();
        if idx >= input.len() {
            terminate!();
        }
        values[idx] = input[idx];
        indices[idx] = idx as u32;
    }

    /// Per-block argmax. Each unit owns `block_size` consecutive elements and
    /// writes the largest value and its flat index. Ties keep the smaller
    /// index, and NaN is written only for a block that holds nothing else. The
    /// host finishes the reduction; CubeCL 0.9 has no portable float
    /// `fetch_max`.
    #[cube(launch_unchecked)]
    pub fn block_argmax_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        values: &mut Tensor<f32>,
        indices: &mut Tensor<u32>,
        len: usize,
        block_size: usize,
    ) {
        let idx = grid.unit();
        let blocks = (len + block_size - 1) / block_size;
        if idx >= blocks {
            terminate!();
        }
        let start = idx * block_size;
        let mut best_v = input[start];
        let mut best_i = start;
        for i in 1..block_size {
            let pos = start + i;
            if pos < len {
                let v = input[pos];
                // No comparison with NaN succeeds, so a leading NaN has to be
                // displaced explicitly or it hides the rest of the block.
                if v > best_v || (best_v.is_nan() && !v.is_nan()) {
                    best_v = v;
                    best_i = pos;
                }
            }
        }
        values[idx] = best_v;
        indices[idx] = best_i as u32;
    }
}

/// Per-cube partial sums over `len` elements, `block_size` elements per unit.
///
/// Returns a `[ceil(len / block_size)]` tensor of partial sums. This is **not**
/// a full reduction — sum the result on the host, or feed it to another stage.
pub fn partial_block_sum(
    ctx: &OptimizedContext,
    input: &TensorHandle,
    block_size: usize,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    if block_size == 0 {
        return Err(crate::Error::InvalidInput("block_size must be > 0".into()));
    }
    let len: usize = input.shape().iter().product();
    if len == 0 {
        return Err(crate::Error::InvalidInput(
            "partial_block_sum input must be non-empty".into(),
        ));
    }
    let blocks = (len + block_size - 1) / block_size;

    let output = proto::empty(client, vec![blocks], f32_storage());

    launch::run(
        client,
        Kernel::new("reduction_opt::block_sum_kernel"),
        block_size,
        cubes_for(blocks),
        |cubes, grid| unsafe {
            reduction_opt::block_sum_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                len,
                block_size,
            )
        },
    );

    Ok(output)
}

/// Allocate a zeroed `u32` tensor — `TensorHandle::empty` is uninitialised
/// memory, which a histogram over `fetch_add` cannot tolerate.
fn zeroed_u32(client: &Client, len: usize) -> TensorHandle {
    let bytes = vec![0u8; len * 4];
    let handle = client.create_from_slice(&bytes);
    TensorHandle::new_contiguous(vec![len], handle, u32_storage())
}

/// Histogram of `input` into `num_bins` equal-width bins over `[min, max]`.
///
/// Values are clamped into range; `max` falls into the last bin. NaN is not
/// counted. The accumulator starts zeroed — `u32` counters, because an f32
/// atomic add would make the counts inexact past 2^24.
///
/// Requires the device to support `Atomic<u32>` add; otherwise returns
/// [`crate::Error::NotSupported`] rather than silently producing a racy result.
pub fn histogram(
    ctx: &OptimizedContext,
    input: &TensorHandle,
    num_bins: usize,
    min_val: f32,
    max_val: f32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    if num_bins == 0 {
        return Err(crate::Error::InvalidInput("num_bins must be > 0".into()));
    }
    if !(max_val > min_val) {
        return Err(crate::Error::InvalidInput(format!(
            "max ({max_val}) must exceed min ({min_val})"
        )));
    }
    let len: usize = input.shape().iter().product();
    if len == 0 {
        return Err(crate::Error::InvalidInput(
            "histogram input must be non-empty".into(),
        ));
    }
    if !has_uint_atomic_add(client) {
        return Err(crate::Error::NotSupported(
            "device does not support Atomic<u32> add; a non-atomic histogram would race".into(),
        ));
    }

    let bins = zeroed_u32(client, num_bins);

    launch::run(
        client,
        Kernel::new("reduction_opt::histogram_kernel"),
        1,
        cubes_for(len),
        |cubes, grid| unsafe {
            reduction_opt::histogram_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                bins.clone().into_arg(),
                len,
                num_bins,
                min_val,
                max_val,
            )
        },
    );

    Ok(bins)
}

/// Value and index of the largest element that is not NaN.
///
/// Each unit reduces a block on the device; the host reduces those partials.
/// Ties keep the smaller index, which is what a left-to-right scan does.
/// NaN is skipped; an input that is NaN throughout returns `(NaN, 0)`.
///
/// This is the reduction [`element_values_and_indices`] is not. That function
/// copies the input and was the original `argmax_kernel`.
pub fn argmax(ctx: &OptimizedContext, input: &TensorHandle) -> crate::Result<(f32, u32)> {
    let client = ctx.client();
    let len: usize = input.shape().iter().product();
    if len == 0 {
        return Err(crate::Error::InvalidInput("input must be non-empty".into()));
    }
    let block_size = 256usize;
    let blocks = (len + block_size - 1) / block_size;
    let values = proto::empty(client, vec![blocks], f32_storage());
    let indices = proto::empty(client, vec![blocks], u32_storage());

    launch::run(
        client,
        Kernel::new("reduction_opt::block_argmax_kernel"),
        block_size,
        cubes_for(blocks),
        |cubes, grid| unsafe {
            reduction_opt::block_argmax_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                values.clone().into_arg(),
                indices.clone().into_arg(),
                len,
                block_size,
            )
        },
    );

    let vals = proto::tensor_to_slice(client, &values)?;
    let idxs = proto::tensor_to_slice_u32(client, &indices)?;
    let mut best_v = vals[0];
    let mut best_i = idxs[0];
    for (&v, &i) in vals.iter().zip(&idxs) {
        if v > best_v || (v == best_v && i < best_i) || (best_v.is_nan() && !v.is_nan()) {
            best_v = v;
            best_i = i;
        }
    }
    Ok((best_v, best_i))
}

/// Copy every element into `values` and its flat index into `indices`.
///
/// BUG(original): this function was called `argmax_kernel` and did exactly
/// this. It is not argmax — [`argmax`] is. It is kept so the port stays
/// complete; nothing should depend on it.
pub fn element_values_and_indices(
    ctx: &OptimizedContext,
    input: &TensorHandle,
) -> crate::Result<(TensorHandle, TensorHandle)> {
    let client = ctx.client();
    let len: usize = input.shape().iter().product();
    if len == 0 {
        return Err(crate::Error::InvalidInput("input must be non-empty".into()));
    }

    let values = proto::empty(client, vec![len], f32_storage());
    let indices = proto::empty(client, vec![len], u32_storage());

    launch::run(
        client,
        Kernel::new("reduction_opt::values_and_indices_kernel"),
        1,
        cubes_for(len),
        |cubes, grid| unsafe {
            reduction_opt::values_and_indices_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                values.clone().into_arg(),
                indices.clone().into_arg(),
            )
        },
    );

    Ok((values, indices))
}

// ============================================================================
// Point Cloud Operations
// ============================================================================

/// Four-component vectors in the shared tile of [`pointcloud_opt::knn_kernel`]:
/// one block of three per unit, 3 KiB.
const KNN_TILE_VECTORS: usize = proto::CUBE_DIM as usize * 3;

mod pointcloud_opt {
    use super::*;

    /// Pairwise squared distance, one unit per `(i, j)` pair.
    ///
    /// BUG(original): the "tiled" kernel did not tile. It launched
    /// `num_points * num_points` units and computed
    /// `block_i = idx / block_size`, `block_j = idx % block_size`, i.e. it
    /// computed a *within-block* index pair and ignored `num_points` almost
    /// entirely. Every unit past the first `block_size` produced
    /// `output[block_i * num_points + block_j]` for `block_i >= 1`, and because
    /// `block_j` repeated every `block_size` units the writes collided: the
    /// vast majority of the output was never written and the rest was written
    /// many times with whichever unit happened to land last. It is also the
    /// same computation as
    /// [`crate::gpu_kernels::cubecl_backend::pairwise_squared_distance`], just
    /// more slowly.
    ///
    /// Replaced with the straightforward `n^2` mapping, which is correct.
    #[cube(launch_unchecked)]
    pub fn pairwise_distance_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        output: &mut Tensor<f32>,
        num_points: usize,
    ) {
        let idx = grid.unit();
        if idx >= num_points * num_points {
            terminate!();
        }

        let i = idx / num_points;
        let j = idx % num_points;

        let dx = points[i * 3] - points[j * 3];
        let dy = points[i * 3 + 1] - points[j * 3 + 1];
        let dz = points[i * 3 + 2] - points[j * 3 + 2];

        output[idx] = dx * dx + dy * dy + dz * dz;
    }

    /// Truncates a scaled coordinate to a cell in `0..=levels`; NaN goes to 0.
    ///
    /// The clamp happens before the conversion. A cell past `levels` has bits
    /// above `num_bits`, and the interleave drops them: a point just past the
    /// upper bound was given a code near 0, at the other end of the curve.
    #[cube]
    fn morton_cell(scaled: f32, levels: f32) -> u32 {
        if scaled >= levels {
            levels as u32
        } else if scaled > 0.0 {
            scaled as u32
        } else {
            0u32
        }
    }

    /// Morton (Z-order) code for each point, normalised into `[0, 2^bits)`.
    ///
    /// `bits <= 10` — the interleaved code is `3 * bits` wide and must fit in a
    /// `u32`.
    ///
    /// BUG(original): none that survive, once the bit index types agree. The
    /// original shifted by `3 * i` for `i in 0..num_bits` with `num_bits`
    /// unchecked, so `num_bits >= 11` shifted past bit 30 and produced
    /// garbage-or-wrapped codes; the check is now on the host.
    #[cube(launch_unchecked)]
    pub fn morton_code_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        morton_codes: &mut Tensor<u32>,
        num_points: usize,
        min_bound: f32,
        max_bound: f32,
        num_bits: u32,
    ) {
        let idx = grid.unit();
        if idx >= num_points {
            terminate!();
        }

        let px = points[idx * 3];
        let py = points[idx * 3 + 1];
        let pz = points[idx * 3 + 2];

        let range = max_bound - min_bound;
        let levels = ((1u32 << num_bits) - 1) as f32;

        let nx = morton_cell((px - min_bound) / range * levels, levels);
        let ny = morton_cell((py - min_bound) / range * levels, levels);
        let nz = morton_cell((pz - min_bound) / range * levels, levels);

        let mut code = 0u32;
        let mut i = 0u32;
        while i < num_bits {
            code = code | (((nx >> i) & 1u32) << (3u32 * i));
            code = code | (((ny >> i) & 1u32) << (3u32 * i + 1u32));
            code = code | (((nz >> i) & 1u32) << (3u32 * i + 2u32));
            i += 1u32;
        }

        morton_codes[idx] = code;
    }

    #[cube]
    fn norm_sq(x: f32, y: f32, z: f32) -> f32 {
        x * x + y * y + z * z
    }

    /// Insert `(dist, index)` into the ascending list `dists`/`indices`.
    ///
    /// Every slot is rewritten through a select, with the loop over the
    /// compile-time `k` unrolled. All indices are constants, so the list lives
    /// in registers, and units of a subgroup that insert at different positions
    /// do not diverge. The strict comparison puts an equal distance after the
    /// ones already there.
    #[cube]
    fn insert_neighbour(
        dists: &mut Array<f32>,
        indices: &mut Array<u32>,
        dist: f32,
        index: u32,
        #[comptime] k: usize,
    ) {
        #[unroll]
        for s in 1..k {
            let slot = k - s;
            let shift = dist < dists[slot - 1];
            let place = dist < dists[slot];
            dists[slot] = select(shift, dists[slot - 1], select(place, dist, dists[slot]));
            indices[slot] = select(
                shift,
                indices[slot - 1],
                select(place, index, indices[slot]),
            );
        }
        let first = dist < dists[0];
        dists[0] = select(first, dist, dists[0]);
        indices[0] = select(first, index, indices[0]);
    }

    /// Brute-force k-NN, one unit per query. `distances`/`indices` are
    /// `[num_queries, k]`, ascending.
    ///
    /// The points are visited in blocks of four: `blocks` is `points` bound a
    /// second time as four-component vectors, and three of those hold four
    /// points. Every unit of a cube scans the same blocks, so each stages one
    /// in shared memory and all of them read the staged tile. The four
    /// distances of a block are tested against the current k-th best together,
    /// and a block that improves nothing costs no more than its arithmetic. The
    /// zero to three points after the last whole block are read through
    /// `points`.
    ///
    /// Units past the last query still stage their block and reach every
    /// `sync_cube`.
    ///
    /// Only points with a squared distance strictly below `limit` count. A NaN
    /// distance fails that test and is never returned. Slots nothing fills get
    /// `empty_dist` and `empty_index`.
    ///
    /// BUG(original): the early-rejection test was dead code with an
    /// arithmetic slip. It computed
    ///
    /// ```text
    /// let dx = (qx - px).abs(); ...
    /// let min_dist = dx * dx + dy * dy + dz * dz;
    /// if min_dist > worst { continue; }
    /// ```
    ///
    /// which is a squared distance and so was at least in the right units —
    /// but the branch body was `continue`, a statement CubeCL does not have,
    /// and more importantly the *name* is a lie: nothing about it stops early.
    /// The full `num_points` loop body always ran; only the insertion was
    /// skipped. The first port lost the comparison with `worst` altogether, so
    /// every point was compared with up to `k` slots; it is back.
    ///
    /// One launch visits the points `from..to`, so that no cube runs for long
    /// on a large cloud. `from` has to be a multiple of `4 * CUBE_DIM`, and the
    /// launches go through the cloud in order: `distances` and `indices` carry
    /// the list from one to the next.
    #[cube(launch_unchecked)]
    pub fn knn_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        blocks: &Tensor<Vector<f32, Const<4>>>,
        queries: &Tensor<f32>,
        distances: &mut Tensor<f32>,
        indices: &mut Tensor<u32>,
        from: u32,
        to: u32,
        num_queries: u32,
        limit: f32,
        empty_dist: f32,
        empty_index: u32,
        #[comptime] k: usize,
    ) {
        let q_idx = grid.unit();
        let live = q_idx < num_queries as usize;
        let mut qx = 0.0f32;
        let mut qy = 0.0f32;
        let mut qz = 0.0f32;
        if live {
            qx = queries[q_idx * 3];
            qy = queries[q_idx * 3 + 1];
            qz = queries[q_idx * 3 + 2];
        }

        let mut best_d = Array::<f32>::new(k);
        let mut best_i = Array::<u32>::new(k);
        #[unroll]
        for t in 0..k {
            best_d[t] = limit;
            best_i[t] = empty_index;
        }
        if live && from > 0 {
            // Go on from the points before `from`.
            #[unroll]
            for t in 0..k {
                let d = distances[q_idx * k + t];
                best_d[t] = select(d == empty_dist, limit, d);
                best_i[t] = indices[q_idx * k + t];
            }
        }
        let mut worst = best_d[k - 1];

        // One block per unit: x0 y0 z0 x1 | y1 z1 x2 y2 | z2 x3 y3 z3
        let mut tile = Shared::<[Vector<f32, Const<4>>]>::new_slice(KNN_TILE_VECTORS);
        let num_blocks = to / 4;
        let mut first = from / 4;
        while first < num_blocks {
            let own = first + UNIT_POS;
            if own < num_blocks {
                let from = own as usize * 3;
                let to = UNIT_POS as usize * 3;
                tile[to] = blocks[from];
                tile[to + 1] = blocks[from + 1];
                tile[to + 2] = blocks[from + 2];
            }
            sync_cube();

            if live {
                let mut staged = num_blocks - first;
                if staged > CUBE_DIM {
                    staged = CUBE_DIM;
                }
                for b in 0..staged {
                    let at = b as usize * 3;
                    let u = tile[at];
                    let v = tile[at + 1];
                    let w = tile[at + 2];
                    let d0 = norm_sq(
                        qx - u.extract(0usize),
                        qy - u.extract(1usize),
                        qz - u.extract(2usize),
                    );
                    let d1 = norm_sq(
                        qx - u.extract(3usize),
                        qy - v.extract(0usize),
                        qz - v.extract(1usize),
                    );
                    let d2 = norm_sq(
                        qx - v.extract(2usize),
                        qy - v.extract(3usize),
                        qz - w.extract(0usize),
                    );
                    let d3 = norm_sq(
                        qx - w.extract(1usize),
                        qy - w.extract(2usize),
                        qz - w.extract(3usize),
                    );
                    if d0 < worst || d1 < worst || d2 < worst || d3 < worst {
                        // Each insertion is a no-op for a distance that does not
                        // beat the list, so only the block as a whole branches.
                        let p = (first + b) * 4;
                        insert_neighbour(&mut best_d, &mut best_i, d0, p, k);
                        insert_neighbour(&mut best_d, &mut best_i, d1, p + 1, k);
                        insert_neighbour(&mut best_d, &mut best_i, d2, p + 2, k);
                        insert_neighbour(&mut best_d, &mut best_i, d3, p + 3, k);
                        worst = best_d[k - 1];
                    }
                }
            }
            sync_cube();
            first += CUBE_DIM;
        }

        if live {
            for p in num_blocks * 4..to {
                let at = p as usize * 3;
                let d = norm_sq(qx - points[at], qy - points[at + 1], qz - points[at + 2]);
                insert_neighbour(&mut best_d, &mut best_i, d, p, k);
            }

            #[unroll]
            for t in 0..k {
                let filled = best_d[t] < limit;
                distances[q_idx * k + t] = select(filled, best_d[t], empty_dist);
                indices[q_idx * k + t] = best_i[t];
            }
        }
    }
}

/// Distance written to a k-NN slot that no point fills. Its index is 0.
const EMPTY_NEIGHBOUR: f32 = 1e30;

/// The bound to compare squared distances against with `<`, so that a distance
/// of exactly `radius` is still inside.
fn below_radius(radius: f32) -> f32 {
    (radius * radius).next_up()
}

/// Launch [`pointcloud_opt::knn_kernel`] on validated clouds.
fn launch_knn(
    client: &Client,
    points: &TensorHandle,
    queries: &TensorHandle,
    k: usize,
    limit: f32,
    empty_index: u32,
) -> (TensorHandle, TensorHandle) {
    let num_queries = queries.shape()[0];
    let distances = proto::empty(client, vec![num_queries, k], f32_storage());
    let indices = proto::empty(client, vec![num_queries, k], u32_storage());
    if num_queries == 0 {
        return (distances, indices);
    }
    // A cloud without one whole block never reads `blocks`, but wgpu refuses to
    // bind fewer bytes than one vector.
    let blocks = if points.shape()[0] < 4 {
        proto::empty(client, vec![4], f32_storage())
    } else {
        points.clone()
    };

    let num_points = points.shape()[0];
    let mut from = 0;
    loop {
        let to = num_points.min(from + ITEMS_PER_PASS as usize);
        launch::run(
            client,
            Kernel::new("pointcloud_opt::knn_kernel").variant(k as u64),
            to - from,
            cubes_for(num_queries),
            |cubes, grid| unsafe {
                pointcloud_opt::knn_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(CUBE_DIM),
                    grid,
                    points.clone().into_arg(),
                    blocks.clone().into_arg(),
                    queries.clone().into_arg(),
                    distances.clone().into_arg(),
                    indices.clone().into_arg(),
                    from as u32,
                    to as u32,
                    num_queries as u32,
                    limit,
                    EMPTY_NEIGHBOUR,
                    empty_index,
                    k,
                )
            },
        );
        from = to;
        if from >= num_points {
            break;
        }
    }

    (distances, indices)
}

/// Pairwise squared distance between all point pairs.
///
/// * `points` — `[num_points, 3]`
///
/// BUG(original): the original "tiled" kernel collapsed to
/// `output[i / block_size, i % block_size]`, writing almost nothing and
/// overwriting the rest. See [`pointcloud_opt::pairwise_distance_kernel`].
pub fn pairwise_squared_distance(
    ctx: &OptimizedContext,
    points: &TensorHandle,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let num_points = expect_points(points, "points")?;
    let total = num_points
        .checked_mul(num_points)
        .filter(|&total| total as u64 <= u32::MAX as u64)
        .ok_or_else(|| {
            crate::Error::InvalidInput("n^2 exceeds the addressable size of a 1D launch".into())
        })?;

    let output = proto::empty(client, vec![num_points, num_points], f32_storage());
    if num_points == 0 {
        return Ok(output);
    }

    launch::run(
        client,
        Kernel::new("pointcloud_opt::pairwise_distance_kernel"),
        1,
        cubes_for(total),
        |cubes, grid| unsafe {
            pointcloud_opt::pairwise_distance_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                points.clone().into_arg(),
                output.clone().into_arg(),
                num_points,
            )
        },
    );

    Ok(output)
}

/// Morton codes for a point cloud, for spatial hashing / BVH construction.
///
/// * `points` — `[num_points, 3]`
/// * `num_bits` — 1..=10; the code is `3 * num_bits` bits wide
/// * coordinates outside `[min_bound, max_bound]` are clamped to it, as in
///   `pointcloud_morton.wgsl`
/// * returns `[num_points]` u32
pub fn morton_codes(
    ctx: &OptimizedContext,
    points: &TensorHandle,
    min_bound: f32,
    max_bound: f32,
    num_bits: u32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    if num_bits == 0 || num_bits > 10 {
        return Err(crate::Error::InvalidInput(format!(
            "num_bits must be in 1..=10, got {num_bits}"
        )));
    }
    if !(max_bound > min_bound) {
        return Err(crate::Error::InvalidInput(format!(
            "max_bound ({max_bound}) must exceed min_bound ({min_bound})"
        )));
    }
    let num_points = expect_points(points, "points")?;

    let codes = proto::empty(client, vec![num_points], u32_storage());
    if num_points == 0 {
        return Ok(codes);
    }

    launch::run(
        client,
        Kernel::new("pointcloud_opt::morton_code_kernel"),
        1,
        cubes_for(num_points),
        |cubes, grid| unsafe {
            pointcloud_opt::morton_code_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                points.clone().into_arg(),
                codes.clone().into_arg(),
                num_points,
                min_bound,
                max_bound,
                num_bits,
            )
        },
    );

    Ok(codes)
}

/// Exact k-NN by brute force on the device.
///
/// * `points` — `[num_points, 3]`
/// * `queries` — `[num_queries, 3]`
/// * `k` — 1..=32; a kernel is compiled per `k`
/// * `max_search_radius` — points further than this are skipped entirely;
///   `<= 0` disables the rejection
///
/// Returns squared distances and indices, both `[num_queries, k]`, ascending;
/// the smaller index comes first on a tie. When fewer than `k` points qualify
/// the remaining slots hold distance `1e30` and index 0. A point or a query
/// with a NaN coordinate has no neighbours.
///
/// BUG(original): see [`pointcloud_opt::knn_kernel`] — the
/// "early stop" never stopped anything and the insertion sort could not have
/// expanded.
pub fn knn(
    ctx: &OptimizedContext,
    points: &TensorHandle,
    queries: &TensorHandle,
    k: usize,
    max_search_radius: f32,
) -> crate::Result<(TensorHandle, TensorHandle)> {
    if k == 0 || k > 32 {
        return Err(crate::Error::InvalidInput(
            "knn requires 1 <= k <= 32".into(),
        ));
    }
    expect_points(points, "points")?;
    expect_points(queries, "queries")?;
    let limit = if max_search_radius > 0.0 {
        below_radius(max_search_radius)
    } else {
        f32::INFINITY
    };
    Ok(launch_knn(ctx.client(), points, queries, k, limit, 0))
}

// ============================================================================
// ICP with analytical Jacobians
// ============================================================================

/// Columns of one partial sum: the 28 distinct entries of the outer product of
/// the 7-vector `[J | r]` with itself, then the number of rows.
const ICP_SUMS: usize = 29;

/// Shared values that hold the sums of every unit of a cube, 7.25 KiB.
const ICP_SHARED_LEN: usize = ICP_SUMS * proto::CUBE_DIM as usize;

/// Cubes that reduce the normal equations, at most. Every unit sums an equal
/// share of the rows, and the host adds up one partial per cube, so this bounds
/// the read-back at 29 KiB.
const ICP_MAX_CUBES: usize = 256;

/// Index written for a source point without a correspondence.
pub const NO_CORRESPONDENCE: u32 = u32::MAX;

mod icp_opt {
    use super::*;

    /// `output[i] = R * points[i] + t`, with `[R | t]` in `transform` as three
    /// row-major rows of four.
    #[cube(launch_unchecked)]
    pub fn transform_kernel(
        grid: Grid,
        points: &Tensor<f32>,
        transform: &Tensor<f32>,
        output: &mut Tensor<f32>,
        num_points: usize,
    ) {
        let idx = grid.unit();
        if idx >= num_points {
            terminate!();
        }
        let x = points[idx * 3];
        let y = points[idx * 3 + 1];
        let z = points[idx * 3 + 2];
        #[unroll]
        for row in 0usize..3 {
            output[idx * 3 + row] = transform[row * 4] * x
                + transform[row * 4 + 1] * y
                + transform[row * 4 + 2] * z
                + transform[row * 4 + 3];
        }
    }

    /// The point-to-plane row of source point `s` against target point `t`:
    /// the Jacobian in `row[0..6]` and the residual in `row[6]`.
    ///
    /// For a point-to-plane residual `r = n^T (R p + t - q)` the Jacobian with
    /// respect to the left-multiplied twist `(v, w)` is `J = [n, p x n]`, with
    /// `p` the *transformed* source point.
    #[cube]
    fn point_to_plane_row(
        source: &Tensor<f32>,
        target: &Tensor<f32>,
        target_normals: &Tensor<f32>,
        s: usize,
        t: usize,
        row: &mut Array<f32>,
    ) {
        let px = source[s * 3];
        let py = source[s * 3 + 1];
        let pz = source[s * 3 + 2];
        let nx = target_normals[t * 3];
        let ny = target_normals[t * 3 + 1];
        let nz = target_normals[t * 3 + 2];
        row[0] = nx;
        row[1] = ny;
        row[2] = nz;
        row[3] = py * nz - pz * ny;
        row[4] = pz * nx - px * nz;
        row[5] = px * ny - py * nx;
        // r = n^T (p - q)
        row[6] = (px - target[t * 3]) * nx
            + (py - target[t * 3 + 1]) * ny
            + (pz - target[t * 3 + 2]) * nz;
    }

    /// Point-to-plane ICP rows, one unit per source point, for the target
    /// points found by [`super::pointcloud_opt::knn_kernel`]. A source point
    /// without a correspondence gets a zero row.
    ///
    /// `first..first + width` selects the columns of `[J | r]` to write.
    ///
    /// BUG(original): the residual used the wrong correspondence. The kernel
    /// searched the target cloud for the nearest point and remembered that
    /// point's normal, then computed the residual against
    /// `target[[idx, 0..2]]` — i.e. the source point at the *same index* as the
    /// source being processed, not the point it actually found. Since source
    /// and target are different clouds that index is meaningless, so the
    /// residual was `n^T (p_i - q_i)` with an unrelated `q_i` — in general not
    /// the distance to the surface at all. The search result is now carried
    /// forward: the nearest target index is tracked and used.
    ///
    /// BUG(port): the first port started that search at a squared distance of
    /// `1e10` with the normal `(0, 0, 1)`. A source point further than `1e5`
    /// from every target, or one with a NaN coordinate, kept both, and so
    /// entered the normal equations against target 0 with a made-up normal.
    #[cube(launch_unchecked)]
    pub fn icp_rows_kernel(
        grid: Grid,
        source: &Tensor<f32>,
        target: &Tensor<f32>,
        target_normals: &Tensor<f32>,
        nearest: &Tensor<u32>,
        output: &mut Tensor<f32>,
        num_points: usize,
        #[comptime] first: usize,
        #[comptime] width: usize,
    ) {
        let idx = grid.unit();
        if idx >= num_points {
            terminate!();
        }
        let mut row = Array::<f32>::new(7usize);
        #[unroll]
        for c in 0usize..7 {
            row[c] = 0.0f32;
        }
        let t = nearest[idx];
        if t != NO_CORRESPONDENCE {
            point_to_plane_row(source, target, target_normals, idx, t as usize, &mut row);
        }
        #[unroll]
        for c in 0..width {
            output[idx * width + c] = row[first + c];
        }
    }

    /// Add the outer product of `row` with itself to `sums`, upper triangle row
    /// by row, and count it.
    #[cube]
    fn add_row(sums: &mut Array<f32>, row: &Array<f32>) {
        #[unroll]
        for a in 0usize..7 {
            #[unroll]
            for b in a..7 {
                sums[a * 7 - a * (a + 1) / 2 + b] += row[a] * row[b];
            }
        }
        sums[28] += 1.0f32;
    }

    /// Add the sums of all units of the cube and write them as row `cube`
    /// of `partials`. Every unit has to call this.
    #[cube]
    fn write_partial(sums: &Array<f32>, partials: &mut Tensor<f32>, cube: usize) {
        let units = CUBE_DIM as usize;
        let mut shared = Shared::<[f32]>::new_slice(ICP_SHARED_LEN);
        let unit = UNIT_POS as usize;
        #[unroll]
        for c in 0..ICP_SUMS {
            shared[c * units + unit] = sums[c];
        }
        sync_cube();
        // One unit per column.
        if unit < ICP_SUMS {
            let mut total = 0.0f32;
            for u in 0..units {
                total += shared[unit * units + u];
            }
            partials[cube * ICP_SUMS + unit] = total;
        }
    }

    /// Partial sums of the point-to-plane normal equations over
    /// correspondences.
    ///
    /// With a `stride` of 2, `correspondences` holds `[source, target]` index
    /// pairs; with 1, entry `i` is the target of source point `i`. An index past
    /// the end of its cloud, [`NO_CORRESPONDENCE`] included, drops the pair.
    ///
    /// Units take every `units`-th correspondence, so neighbours in a subgroup
    /// read neighbouring memory.
    ///
    /// BUG(original): the *output* was dropped. The kernel computed `j0..j5`
    /// into locals and then reached a comment — "In practice, would use atomic
    /// operations for parallel safety" — and fell off the end. No accumulation
    /// statement existed, so the caller's `jt_j` and `jt_r` were never written
    /// at all. That comment was not honest: it described an intention, and the
    /// 6x6 normal equations were silently absent. No atomics are needed: each
    /// unit sums into registers, the cube adds those up in shared memory, and
    /// the host adds one partial per cube.
    #[cube(launch_unchecked)]
    pub fn icp_sums_kernel(
        grid: Grid,
        source: &Tensor<f32>,
        target: &Tensor<f32>,
        target_normals: &Tensor<f32>,
        correspondences: &Tensor<u32>,
        partials: &mut Tensor<f32>,
        count: usize,
        num_source: u32,
        num_target: u32,
        units: usize,
        #[comptime] stride: usize,
    ) {
        let mut sums = Array::<f32>::new(ICP_SUMS);
        #[unroll]
        for c in 0..ICP_SUMS {
            sums[c] = 0.0f32;
        }
        let mut row = Array::<f32>::new(7usize);
        let mut i = grid.unit();
        while i < count {
            let mut s = i as u32;
            if stride == 2usize {
                s = correspondences[i * 2];
            }
            let t = correspondences[i * stride + (stride - 1)];
            if s < num_source && t < num_target {
                point_to_plane_row(
                    source,
                    target,
                    target_normals,
                    s as usize,
                    t as usize,
                    &mut row,
                );
                add_row(&mut sums, &row);
            }
            i += units;
        }
        write_partial(&sums, partials, grid.cube());
    }

    /// Partial sums of the normal equations over given rows `[count, 6]` and
    /// residuals `[count]`.
    #[cube(launch_unchecked)]
    pub fn row_sums_kernel(
        grid: Grid,
        jacobian: &Tensor<f32>,
        residuals: &Tensor<f32>,
        partials: &mut Tensor<f32>,
        count: usize,
        units: usize,
    ) {
        let mut sums = Array::<f32>::new(ICP_SUMS);
        #[unroll]
        for c in 0..ICP_SUMS {
            sums[c] = 0.0f32;
        }
        let mut row = Array::<f32>::new(7usize);
        let mut i = grid.unit();
        while i < count {
            #[unroll]
            for c in 0usize..6 {
                row[c] = jacobian[i * 6 + c];
            }
            row[6] = residuals[i];
            add_row(&mut sums, &row);
            i += units;
        }
        write_partial(&sums, partials, grid.cube());
    }
}

/// The Gauss-Newton system of a point-to-plane ICP step.
///
/// Parameters are ordered translation first: a row is `J = [n, p x n]`. The
/// step is the solution of `jtj * x = -jtr`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcpNormalEquations {
    /// `J^T J`, 6x6, symmetric.
    pub jtj: [f32; 36],
    /// `J^T r`.
    pub jtr: [f32; 6],
    /// Sum of the squared point-to-plane residuals.
    pub squared_error: f32,
    /// Number of correspondences in the sums.
    pub correspondences: usize,
}

impl IcpNormalEquations {
    /// Add up per-cube partials, in `f64`: a cube sums few enough rows for
    /// `f32`, the whole cloud does not.
    fn from_partials(partials: &[f32]) -> Self {
        let mut sums = [0.0f64; ICP_SUMS];
        for partial in partials.chunks_exact(ICP_SUMS) {
            for (sum, &v) in sums.iter_mut().zip(partial) {
                *sum += v as f64;
            }
        }
        let mut upper = sums.iter().map(|&v| v as f32);
        let mut out = Self {
            jtj: [0.0; 36],
            jtr: [0.0; 6],
            squared_error: sums[27] as f32,
            correspondences: sums[28] as usize,
        };
        for a in 0..6 {
            for b in a..6 {
                let v = upper.next().unwrap_or_default();
                out.jtj[a * 6 + b] = v;
                out.jtj[b * 6 + a] = v;
            }
            out.jtr[a] = upper.next().unwrap_or_default();
        }
        out
    }
}

/// Cubes, and units in all of them, that reduce `count` rows.
fn icp_reduction_size(count: usize) -> (usize, usize) {
    let cubes = count.div_ceil(CUBE_DIM as usize).clamp(1, ICP_MAX_CUBES);
    (cubes, cubes * CUBE_DIM as usize)
}

fn expect_target(target: &TensorHandle, target_normals: &TensorHandle) -> crate::Result<usize> {
    let num_target = expect_points(target, "target")?;
    if target_normals.shape() != target.shape() {
        return Err(crate::Error::InvalidInput(format!(
            "target_normals {:?} must match target {:?}",
            target_normals.shape(),
            target.shape()
        )));
    }
    expect_points(target_normals, "target_normals").map(|_| num_target)
}

/// Rows of [`icp_opt::icp_rows_kernel`], columns `first..first + width`.
fn icp_rows(
    ctx: &OptimizedContext,
    source: &TensorHandle,
    target: &TensorHandle,
    target_normals: &TensorHandle,
    first: usize,
    shape: impl FnOnce(usize) -> Vec<usize>,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let num_points = expect_points(source, "source")?;
    if expect_target(target, target_normals)? == 0 {
        return Err(crate::Error::InvalidInput(
            "target must be non-empty".into(),
        ));
    }
    let output = proto::empty(client, shape(num_points), f32_storage());
    if num_points == 0 {
        return Ok(output);
    }
    let width = if first == 6 { 1 } else { 6 };
    let (_, nearest) = launch_knn(client, target, source, 1, f32::INFINITY, NO_CORRESPONDENCE);

    launch::run(
        client,
        Kernel::new("icp_opt::icp_rows_kernel").variant(((first as u64) << 32) | width as u64),
        1,
        cubes_for(num_points),
        |cubes, grid| unsafe {
            icp_opt::icp_rows_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                source.clone().into_arg(),
                target.clone().into_arg(),
                target_normals.clone().into_arg(),
                nearest.clone().into_arg(),
                output.clone().into_arg(),
                num_points,
                first,
                width,
            )
        },
    );

    Ok(output)
}

/// Point-to-plane ICP residuals, `[num_points]`.
///
/// * `source` — `[num_points, 3]`, already transformed into the target frame
/// * `target` — `[num_target, 3]`
/// * `target_normals` — `[num_target, 3]`
///
/// A source point with a NaN coordinate has no nearest target and a residual
/// of 0. [`icp_normal_equations`] does the search once and never materialises
/// the rows; use this to inspect them.
///
/// BUG(original): the original paired the residual against `target[idx]` rather
/// than the target point it had actually found. See
/// [`icp_opt::icp_rows_kernel`].
pub fn point_to_plane_icp(
    ctx: &OptimizedContext,
    source: &TensorHandle,
    target: &TensorHandle,
    target_normals: &TensorHandle,
) -> crate::Result<TensorHandle> {
    icp_rows(ctx, source, target, target_normals, 6, |n| vec![n])
}

/// Per-correspondence point-to-plane Jacobian rows `[n, p x n]`,
/// `[num_points, 6]`. A source point without a nearest target has a zero row.
///
/// BUG(original): the original kernel computed these six values and then
/// **discarded them** — the accumulation into `jt_j`/`jt_r` existed only as the
/// comment "In practice, would use atomic operations for parallel safety", so
/// the normal equations the caller allocated were never written. That comment
/// was dishonest: it described work that was not done. This returns the rows
/// themselves; [`accumulate_normal_equations`] reduces them.
pub fn icp_jacobian_rows(
    ctx: &OptimizedContext,
    source: &TensorHandle,
    target: &TensorHandle,
    target_normals: &TensorHandle,
) -> crate::Result<TensorHandle> {
    icp_rows(ctx, source, target, target_normals, 0, |n| vec![n, 6])
}

/// Reduce `[num_points, 6]` Jacobian rows into the 6x6 `JTJ` and 6-vector `JTr`
/// of the point-to-plane normal equations, on the device.
///
/// Exists so the caller that used to get two silently-zero tensors gets the
/// real thing.
pub fn accumulate_normal_equations(
    client: &Client,
    jacobian: &TensorHandle,
    residuals: &TensorHandle,
) -> crate::Result<([f32; 36], [f32; 6])> {
    let n: usize = residuals.shape().iter().product();
    let values: usize = jacobian.shape().iter().product();
    if values != n * 6 {
        return Err(crate::Error::InvalidInput(format!(
            "jacobian has {values} values, expected {} for {n} points",
            n * 6
        )));
    }
    if n == 0 {
        return Ok(([0.0; 36], [0.0; 6]));
    }

    let (cubes, units) = icp_reduction_size(n);
    let partials = proto::empty(client, vec![cubes, ICP_SUMS], f32_storage());
    launch::run(
        client,
        Kernel::new("icp_opt::row_sums_kernel"),
        n.div_ceil(cubes),
        CubeCount::new_1d(cubes as u32),
        |cubes, grid| unsafe {
            icp_opt::row_sums_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                jacobian.clone().into_arg(),
                residuals.clone().into_arg(),
                partials.clone().into_arg(),
                n,
                units,
            )
        },
    );
    let sums = IcpNormalEquations::from_partials(&proto::tensor_to_slice(client, &partials)?);
    Ok((sums.jtj, sums.jtr))
}

/// Nearest target of every source point within `max_dist`.
///
/// Returns squared distances and target indices, both `[num_source, 1]`. A
/// source point without a target in range has distance `1e30` and index
/// [`NO_CORRESPONDENCE`]. The smaller index wins a tie.
pub fn icp_correspondences(
    ctx: &OptimizedContext,
    source: &TensorHandle,
    target: &TensorHandle,
    max_dist: f32,
) -> crate::Result<(TensorHandle, TensorHandle)> {
    expect_points(source, "source")?;
    expect_points(target, "target")?;
    if !(max_dist >= 0.0) {
        return Err(crate::Error::InvalidInput(format!(
            "max_dist must be >= 0, got {max_dist}"
        )));
    }
    Ok(launch_knn(
        ctx.client(),
        target,
        source,
        1,
        below_radius(max_dist),
        NO_CORRESPONDENCE,
    ))
}

/// One point-to-plane ICP step on the device: transform `source`, find the
/// nearest target of every point within `max_dist`, and reduce the normal
/// equations. Only the per-cube partial sums are read back.
///
/// * `source` — `[num_source, 3]`
/// * `target`, `target_normals` — `[num_target, 3]`
/// * `transform` — current rigid estimate, source to target
pub fn icp_normal_equations(
    ctx: &OptimizedContext,
    source: &TensorHandle,
    target: &TensorHandle,
    target_normals: &TensorHandle,
    transform: &nalgebra::Matrix4<f32>,
    max_dist: f32,
) -> crate::Result<IcpNormalEquations> {
    let count = expect_points(source, "source")?;
    expect_target(target, target_normals)?;
    let moved = transform_points(ctx.client(), source, transform);
    let (_, nearest) = icp_correspondences(ctx, &moved, target, max_dist)?;
    icp_sums(
        ctx.client(),
        &moved,
        target,
        target_normals,
        &nearest,
        count,
        1,
    )
}

/// The normal equations over given correspondences, the counterpart of
/// `icp::icp_accumulate`.
///
/// `correspondences` is `[m, 2]` `u32`: source index, target index. As on the
/// CPU, a pair with an index past the end of its cloud is skipped.
pub fn icp_accumulate(
    ctx: &OptimizedContext,
    source: &TensorHandle,
    target: &TensorHandle,
    target_normals: &TensorHandle,
    correspondences: &TensorHandle,
    transform: &nalgebra::Matrix4<f32>,
) -> crate::Result<IcpNormalEquations> {
    expect_points(source, "source")?;
    expect_target(target, target_normals)?;
    if correspondences.shape().len() != 2
        || correspondences.shape()[1] != 2
        || correspondences.dtype != u32_storage()
    {
        return Err(crate::Error::InvalidInput(format!(
            "correspondences must be [m, 2] u32, got {correspondences:?}"
        )));
    }
    let moved = transform_points(ctx.client(), source, transform);
    icp_sums(
        ctx.client(),
        &moved,
        target,
        target_normals,
        correspondences,
        correspondences.shape()[0],
        2,
    )
}

fn transform_points(
    client: &Client,
    points: &TensorHandle,
    transform: &nalgebra::Matrix4<f32>,
) -> TensorHandle {
    let num_points = points.shape()[0];
    let output = proto::empty(client, vec![num_points, 3], f32_storage());
    if num_points == 0 {
        return output;
    }
    let rows: [f32; 12] = std::array::from_fn(|i| transform[(i / 4, i % 4)]);
    let rows = TensorHandle::new_contiguous(
        vec![12],
        client.create_from_slice(bytemuck::cast_slice(&rows)),
        f32_storage(),
    );
    launch::run(
        client,
        Kernel::new("icp_opt::transform_kernel"),
        1,
        cubes_for(num_points),
        |cubes, grid| unsafe {
            icp_opt::transform_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                points.clone().into_arg(),
                rows.clone().into_arg(),
                output.clone().into_arg(),
                num_points,
            )
        },
    );
    output
}

fn icp_sums(
    client: &Client,
    source: &TensorHandle,
    target: &TensorHandle,
    target_normals: &TensorHandle,
    correspondences: &TensorHandle,
    count: usize,
    stride: usize,
) -> crate::Result<IcpNormalEquations> {
    let (num_source, num_target) = (source.shape()[0], target.shape()[0]);
    if count == 0 || num_source == 0 || num_target == 0 {
        return Ok(IcpNormalEquations::from_partials(&[]));
    }
    let (cubes, units) = icp_reduction_size(count);
    let partials = proto::empty(client, vec![cubes, ICP_SUMS], f32_storage());
    launch::run(
        client,
        Kernel::new("icp_opt::icp_sums_kernel").variant(stride as u64),
        count.div_ceil(cubes),
        CubeCount::new_1d(cubes as u32),
        |cubes, grid| unsafe {
            icp_opt::icp_sums_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                source.clone().into_arg(),
                target.clone().into_arg(),
                target_normals.clone().into_arg(),
                correspondences.clone().into_arg(),
                partials.clone().into_arg(),
                count,
                num_source as u32,
                num_target as u32,
                units,
                stride,
            )
        },
    );
    Ok(IcpNormalEquations::from_partials(&proto::tensor_to_slice(
        client, &partials,
    )?))
}

// ============================================================================
// Half-precision (FP16) and tensor cores
// ============================================================================

/// Why there is no fp16 path here.
///
/// The original file had an `fp16_opt` module with `Tensor<half>` kernels and
/// `half::from_f32`. **None of it could have worked**, and it is deleted rather
/// than ported:
///
/// * `half` is a dev-dependency of this crate, so even if it were in scope it
///   would not be available to the library;
/// * `Tensor<T>` requires `T: CubeType`, and `half::f16` does not implement
///   it — CubeCL's `Float` implementations are for its own `FloatExpand`
///   types and `f16` is not among them;
/// * `half::from_f32` is a conversion into a host-side `f16`, meaningless
///   inside a `#[cube]` kernel;
/// * `layer_norm_fp16_kernel` had *no body at all* beyond a comment and an
///   unused `idx`.
///
/// On top of that the "tensor cores" claim was never implemented:
/// `matmul_fp16` contained `let idx = global_idx();` followed by `// ...`,
/// which stores an index and does nothing with it.
///
/// So: [`select_precision`] still exists because it is a real, testable pure
/// function, but it reports a preference no kernel honours. Wiring fp16 up
/// properly means adding a CubeCL `Float` implementation for f16 and the
/// corresponding storage type — a feature, not a port.
pub const fn fp16_is_not_implemented() -> &'static str {
    "fp16 kernels were never implemented and have been removed; see the module docs"
}

// ============================================================================
// Launch configuration helpers
// ============================================================================

/// `(cube_count, cube_dim_x, cube_dim_y)` for an element-wise launch.
///
/// The device is not queried: CubeCL 0.9 exposes no shared-memory size or
/// max-invocation query on `DeviceProperties` that this needs, so the
/// host-side constant `proto::CUBE_DIM` is used, which is what every kernel in
/// this crate actually launches with.
///
/// BUG(original): the original returned `(grid_size, block_size, 1)`, i.e. cube
/// count, cube dimension and a hard-coded `1` for a dimension nobody set — a
/// triple that mixed a count and two sizes. The intent (query the device, pick
/// a good cube size) was never implemented; the returned triple now actually
/// describes the launch `proto::cubes_for` / `CubeDim::new_1d` produce.
///
/// The first value is the *total* cube count. `proto::cubes_for` lays a count
/// above `proto::MAX_CUBES_PER_DIM` out over two axes; the total is the same.
pub fn calculate_launch_config(num_elements: usize) -> (u32, u32, u32) {
    let block_size = proto::CUBE_DIM;
    let grid_size = (num_elements as u32).div_ceil(block_size).max(1);
    (grid_size, block_size, 1)
}

/// Whether this device advertises atomic f32 add.
///
/// No kernel here depends on it: the normal equations are reduced in shared
/// memory. Requires a concrete runtime to answer, so this is the
/// runtime-generic form.
pub fn has_float_atomic_add_on(client: &Client) -> bool {
    has_float_atomic_add(client)
}

/// Operations the [`select_precision`] heuristic considers fp16-friendly.
pub const FP16_BENEFICIAL: [&str; 6] = ["relu", "sigmoid", "tanh", "conv2d", "matmul", "attention"];

/// Precision label for an operation.
///
/// Pure host-side string selection; see [`fp16_is_not_implemented`] for why
/// nothing downstream acts on the answer.
pub fn select_precision(use_fp16: bool, operation: &str) -> &'static str {
    if use_fp16 && FP16_BENEFICIAL.iter().any(|op| operation.contains(op)) {
        "fp16"
    } else {
        "fp32"
    }
}
