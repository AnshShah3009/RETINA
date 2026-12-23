//! Shared CubeCL plumbing for the ported `cubecl_*` kernel modules.
//!
//! This module holds the pieces that more than one of the ported files needs:
//! element-wise kernels, a reference matmul, and a reduction along one axis.

use std::sync::OnceLock;

use cubecl::RuntimeId;
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::Shape;

use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};

/// The compute client of a device, like `device.client()`.
///
/// Prefer it for wgpu devices: the first call for one also makes sure that a
/// process can end while the driver compiles kernels, see `gpu/exit.rs`. That
/// needs the device before CubeCL has opened it, so it does nothing for one whose
/// client was made in another way first.
pub fn client_of(device: &cubecl::Device) -> Client {
    #[cfg(target_os = "linux")]
    if let cubecl::Device::Wgpu(wgpu) = device {
        use std::collections::HashSet;
        use std::sync::{Mutex, PoisonError};
        static SEEN: Mutex<Option<HashSet<cubecl::Device>>> = Mutex::new(None);
        // Held throughout, so that no second caller gets ahead of the first.
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        if seen.get_or_insert_default().insert(device.clone()) {
            let options = cubecl_wgpu::RuntimeOptions::default();
            // An error is one that `client` below reports, or that there is a
            // client already.
            if let Ok(setup) =
                cubecl_wgpu::try_init_setup::<cubecl_wgpu::AutoGraphicsApi>(wgpu, options)
            {
                crate::gpu::exit::destroy_shared_at_exit(setup.device);
            }
        }
    }
    device.client()
}

/// Storage type for `f32` tensors.
#[inline]
pub fn f32_storage() -> ElemType {
    ElemType::Float(cubecl::ir::FloatKind::F32)
}

/// Storage type for `u32` tensors.
#[inline]
pub fn u32_storage() -> ElemType {
    ElemType::UInt(cubecl::ir::UIntKind::U32)
}

/// Units per cube for element-wise launches.
pub const CUBE_DIM: u32 = 64;

/// WebGPU's guaranteed `maxComputeWorkgroupsPerDimension`.
pub const MAX_CUBES_PER_DIM: u32 = 65535;

/// Cubes covering `n` working units of a kernel indexed by `ABSOLUTE_POS`.
///
/// Up to [`MAX_CUBES_PER_DIM`] cubes this is a 1-D count. Beyond it the
/// count spreads over y as `(65535, ceil(cubes / 65535), 1)`: a 1-D count of
/// more than 65535 is a wgpu validation error (it poisoned the device for any
/// launch over 4,194,240 units). `ABSOLUTE_POS` is linear over the whole grid,
/// so the kernels need no change; the surplus cubes of the last row fall past
/// `n` and every kernel launched with this bounds-checks `ABSOLUTE_POS`.
#[inline]
pub fn cubes_for(n: usize) -> CubeCount {
    let cubes = (n.div_ceil(CUBE_DIM as usize)).max(1);
    let cubes = u32::try_from(cubes).expect("cube count fits in u32");
    if cubes <= MAX_CUBES_PER_DIM {
        CubeCount::new_1d(cubes)
    } else {
        CubeCount::new_2d(MAX_CUBES_PER_DIM, cubes.div_ceil(MAX_CUBES_PER_DIM))
    }
}

/// Allocate an uninitialised, densely packed tensor.
///
/// Use this and not `TensorHandle::empty` for a kernel output. Every kernel
/// here indexes flat and row-major, and `TensorHandle::empty` lets the runtime
/// choose the strides: the CUDA one pads the rows of rank-2 and higher tensors
/// (a 5x7 `f32` gets 8 elements per row), so the kernel writes one layout and
/// the read-back takes another. wgpu never pads, which hides the mistake there.
pub fn empty(client: &Client, shape: impl Into<Shape>, elem: ElemType) -> TensorHandle {
    let shape: Shape = shape.into();
    let bytes = shape.iter().product::<usize>() * elem.size();
    TensorHandle::new_contiguous(shape, client.empty(bytes), elem)
}

/// `tensor` itself when its elements are densely packed in row-major order,
/// otherwise a packed copy, which is what a kernel that indexes flat can read.
pub fn packed(client: &Client, tensor: &TensorHandle) -> TensorHandle {
    let mut dense = 1;
    for (&len, &stride) in tensor.shape().iter().zip(tensor.strides().iter()).rev() {
        // The stride of a one-element axis is never used.
        if len != 1 && stride != dense {
            return cubecl::std::tensor::into_contiguous(
                client,
                tensor.clone().binding(),
                tensor.dtype,
            );
        }
        dense *= len;
    }
    tensor.clone()
}

// ============================================================================
// Device selection
// ============================================================================

/// The device to run CubeCL kernels on: CUDA when the build links it (feature
/// `cubecl-cuda`) and this machine can use it, otherwise wgpu.
///
/// A machine with neither gets an error, never a panic. The answer is settled
/// once per process, so only the first call pays for the probe.
///
/// This is not [`cubecl::Device::default`]: that one takes the last runtime of
/// the build without asking whether it has a device, and takes CUDA on the
/// strength of a device count, so on a machine without a usable GPU the panic
/// comes from the client call instead.
pub fn default_device() -> crate::Result<cubecl::Device> {
    static DEVICE: OnceLock<Result<cubecl::Device, String>> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            device_on(RuntimeId::Cuda).or_else(|cuda| {
                device_on(RuntimeId::Wgpu).map_err(|wgpu| format!("{cuda}; {wgpu}"))
            })
        })
        .clone()
        .map_err(crate::Error::BackendNotAvailable)
}

/// The default device of one runtime, checked to run a kernel.
///
/// Errors when the build does not link the runtime, the machine has no device
/// for it, or the device is there and does not work.
pub fn device_on(runtime: RuntimeId) -> Result<cubecl::Device, String> {
    let device = match runtime {
        RuntimeId::Cuda => cubecl::Device::cuda(0),
        RuntimeId::Wgpu => cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::default()),
        other => return Err(format!("{other:?} is not a runtime cv-hal uses")),
    }
    .map_err(|e| e.to_string())?;

    // A device that enumerates may still be unusable: the runtimes unwrap
    // every step of their initialisation, and a driver that rejects the
    // compiled kernel only says so at the first read-back. Run one element
    // through to find out here.
    let probe = || {
        let client = client_of(&device);
        let two = tensor_from_slice(&client, &[2.0], vec![1])?;
        let sum = binary_elemwise(&client, &two, &two, BinOp::Add)?;
        tensor_to_slice(&client, &sum)
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(probe)) {
        Ok(Ok(sum)) if sum == [4.0] => Ok(device),
        Ok(Ok(sum)) => Err(format!("{runtime:?} computed 2 + 2 = {sum:?}")),
        Ok(Err(e)) => Err(format!("{runtime:?}: {e}")),
        Err(_) => Err(format!("{runtime:?} device failed to initialise")),
    }
}

/// Upload `data` to a new contiguous `f32` tensor.
pub fn tensor_from_slice(
    client: &Client,
    data: &[f32],
    shape: Vec<usize>,
) -> crate::Result<TensorHandle> {
    let expected: usize = shape.iter().product();
    if expected != data.len() {
        return Err(crate::Error::InvalidInput(format!(
            "tensor_from_slice: shape {shape:?} implies {expected} elements, got {}",
            data.len()
        )));
    }
    // Not `create_from_slice`, which copies the slice twice on the host.
    let handle = client.create(Bytes::from_elems(data.to_vec()));
    Ok(TensorHandle::new_contiguous(shape, handle, f32_storage()))
}

/// Read a tensor's bytes back to the host.
///
/// CubeCL 0.11 launches are fire-and-forget: a kernel that fails to compile
/// or launch records the error on the stream, and the next synchronising call
/// returns it. This read is that call, so it is where launch failures surface.
fn read_vec<T: bytemuck::Pod>(client: &Client, tensor: &TensorHandle) -> crate::Result<Vec<T>> {
    let mut bytes = client
        .read_tensor(vec![packed(client, tensor).into_copy_descriptor()])
        .map_err(|e| crate::Error::RuntimeError(format!("cubecl readback failed: {e:?}")))?;
    Ok(bytemuck::pod_collect_to_vec(&bytes.remove(0)))
}

/// Download a `f32` tensor to the host.
pub fn tensor_to_slice(client: &Client, tensor: &TensorHandle) -> crate::Result<Vec<f32>> {
    read_vec(client, tensor)
}

/// Download a `u32` tensor to the host.
pub fn tensor_to_slice_u32(client: &Client, tensor: &TensorHandle) -> crate::Result<Vec<u32>> {
    read_vec(client, tensor)
}

// ============================================================================
// Element-wise operations
// ============================================================================

/// Which element-wise binary operation to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
}

/// Which element-wise unary operation to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Relu,
    Sigmoid,
    Tanh,
}

#[cube(launch_unchecked)]
fn bin_kernel(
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
    // 0 = add, 1 = sub, 2 = mul
    if op == 0 {
        output[i] = a + b;
    } else if op == 1 {
        output[i] = a - b;
    } else {
        output[i] = a * b;
    }
}

#[cube(launch_unchecked)]
fn un_kernel(grid: Grid, input: &Tensor<f32>, output: &mut Tensor<f32>, n: usize, op: u32) {
    let i = grid.unit();
    if i >= n {
        terminate!();
    }
    let x = input[i];
    // 0 = relu, 1 = sigmoid, 2 = tanh
    if op == 0 {
        output[i] = max(x, 0.0f32);
    } else if op == 1 {
        output[i] = 1.0f32 / (1.0f32 + (-x).exp());
    } else {
        let e2x = (2.0f32 * x).exp();
        output[i] = (e2x - 1.0f32) / (e2x + 1.0f32);
    }
}

/// Run a binary element-wise op, allocating the output.
pub fn binary_elemwise(
    client: &Client,
    lhs: &TensorHandle,
    rhs: &TensorHandle,
    op: BinOp,
) -> crate::Result<TensorHandle> {
    if lhs.shape() != rhs.shape() {
        return Err(crate::Error::InvalidInput(format!(
            "shape mismatch: {:?} vs {:?}",
            lhs.shape(),
            rhs.shape()
        )));
    }
    let n: usize = lhs.shape().iter().product();
    let output = empty(client, lhs.shape().clone(), f32_storage());

    let op_code = match op {
        BinOp::Add => 0u32,
        BinOp::Sub => 1u32,
        BinOp::Mul => 2u32,
    };

    let lhs = packed(client, lhs);
    let rhs = packed(client, rhs);
    launch::run(
        client,
        Kernel::new("proto::bin_kernel"),
        1,
        cubes_for(n),
        |cubes, grid| unsafe {
            bin_kernel::launch_unchecked(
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

/// Run a unary element-wise op, allocating the output.
pub fn unary_elemwise(
    client: &Client,
    input: &TensorHandle,
    op: UnOp,
) -> crate::Result<TensorHandle> {
    let n: usize = input.shape().iter().product();
    let output = empty(client, input.shape().clone(), f32_storage());

    let op_code = match op {
        UnOp::Relu => 0u32,
        UnOp::Sigmoid => 1u32,
        UnOp::Tanh => 2u32,
    };

    let input = packed(client, input);
    launch::run(
        client,
        Kernel::new("proto::un_kernel"),
        1,
        cubes_for(n),
        |cubes, grid| unsafe {
            un_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                n,
                op_code,
            )
        },
    );

    Ok(output)
}

// ============================================================================
// Reference matmul
// ============================================================================

/// `C[i, j] = sum_k A[i, k] * B[k, j]`, one unit per output element.
#[cube(launch_unchecked)]
fn matmul_kernel(
    grid: Grid,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    m: u32,
    n: u32,
    k: u32,
) {
    let idx = grid.unit();
    let mi = m as usize;
    let ni = n as usize;
    let ki = k as usize;
    if idx >= mi * ni {
        terminate!();
    }
    let i = idx / ni;
    let j = idx % ni;

    let mut acc = 0.0f32;
    for p in 0..ki {
        acc += a[i * ki + p] * b[p * ni + j];
    }
    c[idx] = acc;
}

/// Row-major `f32` matmul on the device.
///
/// This is the naive O(M*N*K) kernel, not a tiled/tensor-core GEMM. It exists
/// so `cubecl_backend::matmul` has a real implementation; it is a correctness
/// reference, not a performance path.
pub fn launch_matmul(
    client: &Client,
    a: &TensorHandle,
    b: &TensorHandle,
) -> crate::Result<TensorHandle> {
    if a.shape().len() != 2 || b.shape().len() != 2 {
        return Err(crate::Error::InvalidInput(
            "matmul expects rank-2 tensors".into(),
        ));
    }
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (k2, n) = (b.shape()[0], b.shape()[1]);
    if k != k2 {
        return Err(crate::Error::InvalidInput(format!(
            "matmul inner dimensions disagree: {k} vs {k2}"
        )));
    }

    let c = empty(client, vec![m, n], f32_storage());

    let a = packed(client, a);
    let b = packed(client, b);
    launch::run(
        client,
        Kernel::new("proto::matmul_kernel"),
        k,
        cubes_for(m * n),
        |cubes, grid| unsafe {
            matmul_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                a.clone().into_arg(),
                b.clone().into_arg(),
                c.clone().into_arg(),
                m as u32,
                n as u32,
                k as u32,
            )
        },
    );

    Ok(c)
}

// ============================================================================
// Reduction
// ============================================================================

/// Which reduction [`reduce`] performs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedOp {
    Sum,
    Max,
    Min,
    Mean,
}

/// Values along the axis that one unit folds in one pass of [`reduce`].
const REDUCE_RUN: usize = 64;

/// One pass of [`reduce`]: `input` is `[outer, axis_len, inner]`, `output` is
/// `[outer, ceil(axis_len / run), inner]`, and each unit folds one run.
#[cube(launch_unchecked)]
fn reduce_kernel(
    grid: Grid,
    input: &Tensor<f32>,
    output: &mut Tensor<f32>,
    outputs: usize,
    axis_len: usize,
    inner: usize,
    run: usize,
    divisor: f32,
    op: u32,
) {
    let idx = grid.unit();
    if idx >= outputs {
        terminate!();
    }
    let runs = axis_len.div_ceil(run);
    let n = idx % inner;
    let line = idx / inner;
    let start = line % runs * run;
    let end = min(start + run, axis_len);
    let base = line / runs * axis_len * inner + n;

    // The first value of the run is the seed, so no identity is needed and a
    // reduction of negative values cannot pick up a zero.
    let mut acc = input[base + start * inner];
    // 0 = sum, 1 = max, 2 = min
    for i in start + 1..end {
        let v = input[base + i * inner];
        if op == 0 {
            acc += v;
        } else if op == 1 {
            if v > acc || acc.is_nan() {
                acc = v;
            }
        } else if v < acc || acc.is_nan() {
            acc = v;
        }
    }
    output[idx] = acc / divisor;
}

/// Reduce `input` along `axis` on the device, returning a rank-`n-1` tensor.
///
/// Each pass folds runs of `REDUCE_RUN` values into one, until the axis has
/// one value left. `Max` and `Min` skip NaN as [`f32::max`] does. A sum is
/// added up in runs, so it can differ in the last bits from a left-to-right
/// loop, and is usually the more accurate of the two.
///
/// A vector reduces to shape `[1]`, not to rank 0: CubeCL panics reading a
/// rank-0 tensor back, and binding one to a kernel is a wgpu validation error.
pub fn reduce(
    client: &Client,
    input: &TensorHandle,
    axis: usize,
    op: RedOp,
) -> crate::Result<TensorHandle> {
    let shape = input.shape().clone();
    if axis >= shape.len() {
        return Err(crate::Error::InvalidInput(format!(
            "axis {axis} out of range for rank {}",
            shape.len()
        )));
    }
    if shape.contains(&0) {
        return Err(crate::Error::InvalidInput(format!(
            "cannot reduce an empty tensor of shape {shape:?}"
        )));
    }

    let mut axis_len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let op_code = match op {
        RedOp::Sum | RedOp::Mean => 0u32,
        RedOp::Max => 1,
        RedOp::Min => 2,
    };

    let mut current = packed(client, input);
    loop {
        let runs = axis_len.div_ceil(REDUCE_RUN);
        let outputs = outer * runs * inner;
        let divisor = if runs == 1 && op == RedOp::Mean {
            shape[axis] as f32
        } else {
            1.0
        };
        let output = empty(client, vec![outputs], f32_storage());
        launch::run(
            client,
            Kernel::new("proto::reduce_kernel"),
            REDUCE_RUN.min(axis_len),
            cubes_for(outputs),
            |cubes, grid| unsafe {
                reduce_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(CUBE_DIM),
                    grid,
                    current.clone().into_arg(),
                    output.clone().into_arg(),
                    outputs,
                    axis_len,
                    inner,
                    REDUCE_RUN,
                    divisor,
                    op_code,
                )
            },
        );
        current = output;
        axis_len = runs;
        if runs == 1 {
            break;
        }
    }

    let mut out_shape = shape.to_vec();
    out_shape.remove(axis);
    if out_shape.is_empty() {
        out_shape.push(1);
    }
    Ok(TensorHandle::new_contiguous(
        out_shape,
        current.handle,
        f32_storage(),
    ))
}
