//! The CubeCL runtime layer: which device gets picked, and that the shared
//! kernels compute the same thing on every runtime the machine offers.
//!
//! With `--features cubecl` only the wgpu runtime is in the build. With
//! `--features cubecl-cuda` the CUDA one is too, and every kernel test below
//! runs on both.

#![cfg(feature = "cubecl")]

use cubecl::RuntimeId;
use cubecl::std::tensor::TensorHandle;
use cv_hal::gpu_kernels::cubecl_backend as be;
use cv_hal::gpu_kernels::cubecl_proto as proto;

/// With CUDA in the build and an NVIDIA device present, CUDA is the pick;
/// otherwise wgpu.
#[test]
fn default_device_prefers_cuda_then_wgpu() {
    let device = proto::default_device().expect("a GPU");
    let expected = if cubecl::Device::cuda(0).is_ok() {
        RuntimeId::Cuda
    } else {
        RuntimeId::Wgpu
    };
    assert_eq!(device.runtime(), expected);
}

/// Prints what `default_device` answers, for the tests below to run in a child
/// process whose environment hides the GPUs.
#[test]
#[ignore = "helper, run in a child process by the tests below"]
fn print_default_device() {
    match proto::default_device() {
        Ok(device) => println!("picked {:?}", device.runtime()),
        Err(e) => println!("no device: {e}"),
    }
}

fn default_device_with_env(env: &[(&str, &str)]) -> String {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "print_default_device",
            "--ignored",
            "--nocapture",
        ])
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "child failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
}

/// `CUDA_VISIBLE_DEVICES` empty is a driver that loads and has no devices.
#[test]
fn default_device_falls_back_to_wgpu_when_cuda_has_no_device() {
    let out = default_device_with_env(&[("CUDA_VISIBLE_DEVICES", "")]);
    assert!(out.contains("picked Wgpu"), "{out}");
}

/// No CUDA device, no Vulkan driver and no EGL vendor: nothing left to pick.
#[test]
#[cfg(target_os = "linux")]
fn default_device_is_an_error_not_a_panic_without_any_gpu() {
    let out = default_device_with_env(&[
        ("CUDA_VISIBLE_DEVICES", ""),
        ("VK_DRIVER_FILES", "/nonexistent"),
        ("VK_ICD_FILENAMES", "/nonexistent"),
        ("__EGL_VENDOR_LIBRARY_FILENAMES", "/nonexistent"),
    ]);
    assert!(out.contains("no device: "), "{out}");
}

// ---------------------------------------------------------------------------
// The same kernels on every runtime
// ---------------------------------------------------------------------------

/// A client per runtime this machine can run: wgpu always, CUDA when it is in
/// the build and there is a device for it.
fn runtimes() -> Vec<(RuntimeId, be::CubeCLContext)> {
    let wgpu = proto::device_on(RuntimeId::Wgpu).expect("a wgpu adapter");
    let mut all = vec![(RuntimeId::Wgpu, wgpu)];
    match proto::device_on(RuntimeId::Cuda) {
        Ok(cuda) => all.push((RuntimeId::Cuda, cuda)),
        Err(e) => eprintln!("not covering CUDA: {e}"),
    }
    all.into_iter()
        .map(|(id, device)| (id, be::CubeCLContext::from_device(&device)))
        .collect()
}

fn up(ctx: &be::CubeCLContext, data: &[f32], shape: &[usize]) -> TensorHandle {
    be::tensor_from_slice(ctx.client(), data, shape.to_vec()).unwrap()
}

fn down(ctx: &be::CubeCLContext, tensor: &TensorHandle) -> Vec<f32> {
    be::tensor_to_slice(ctx.client(), tensor).unwrap()
}

// Small integers, so every sum below is exact in f32 and the comparisons can
// demand equality. None of the row lengths is a power of two: the CUDA
// allocator pads such rows.

/// `cv2.gemm(A, B, 1, None, 0)`, OpenCV 4.13.
const A_5X3: [f32; 15] = [
    6.0, -5.0, -6.0, -2.0, 5.0, -1.0, 5.0, 1.0, -1.0, -2.0, -3.0, -5.0, 7.0, -2.0, 3.0,
];
const B_3X7: [f32; 21] = [
    -9.0, 2.0, -3.0, 3.0, -4.0, 7.0, -9.0, -7.0, 0.0, 5.0, -3.0, -5.0, 5.0, 0.0, -6.0, -6.0, -1.0,
    7.0, -8.0, -9.0, 7.0,
];
const A_MUL_B_5X7: [f32; 35] = [
    17.0, 48.0, -37.0, -9.0, 49.0, 71.0, -96.0, -11.0, 2.0, 32.0, -28.0, -9.0, 20.0, 11.0, -46.0,
    16.0, -9.0, 5.0, -17.0, 49.0, -52.0, 69.0, 26.0, -4.0, -32.0, 63.0, 16.0, -17.0, -67.0, -4.0,
    -34.0, 48.0, -42.0, 12.0, -42.0,
];

/// `cv2.filter2D(IMAGE, -1, KERNEL, borderType=cv2.BORDER_CONSTANT)`,
/// OpenCV 4.13.
const IMAGE_5X7: [f32; 35] = [
    6.0, 7.0, 7.0, 9.0, 3.0, 0.0, 7.0, 7.0, 7.0, 0.0, 5.0, 4.0, 3.0, 1.0, 3.0, 1.0, 3.0, 4.0, 3.0,
    1.0, 9.0, 5.0, 9.0, 1.0, 2.0, 3.0, 2.0, 2.0, 5.0, 7.0, 3.0, 0.0, 9.0, 9.0, 3.0,
];
const KERNEL_3X3: [f32; 9] = [3.0, 3.0, 1.0, 1.0, 2.0, 1.0, 0.0, 0.0, -3.0];
const FILTERED_5X7: [f32; 35] = [
    -2.0, 27.0, 15.0, 16.0, 6.0, 7.0, 14.0, 43.0, 58.0, 51.0, 56.0, 49.0, 0.0, 26.0, 8.0, 47.0,
    31.0, 24.0, 35.0, 30.0, 31.0, 8.0, 30.0, 29.0, 5.0, 5.0, 21.0, 36.0, 41.0, 65.0, 45.0, 24.0,
    44.0, 47.0, 27.0,
];

#[test]
fn matmul_matches_opencv_on_every_runtime() {
    for (id, ctx) in runtimes() {
        let a = up(&ctx, &A_5X3, &[5, 3]);
        let b = up(&ctx, &B_3X7, &[3, 7]);
        let c = be::matmul(&ctx, &a, &b).unwrap();
        assert_eq!(down(&ctx, &c), A_MUL_B_5X7, "{id:?}");
    }
}

#[test]
fn conv2d_matches_opencv_on_every_runtime() {
    for (id, ctx) in runtimes() {
        let image = up(&ctx, &IMAGE_5X7, &[1, 1, 5, 7]);
        let kernel = up(&ctx, &KERNEL_3X3, &[1, 1, 3, 3]);
        let out = be::conv2d(&ctx, &image, &kernel, 1, 1).unwrap();
        assert_eq!(down(&ctx, &out), FILTERED_5X7, "{id:?}");
    }
}

#[test]
fn elementwise_ops_on_a_matrix_are_right_on_every_runtime() {
    let rhs: Vec<f32> = (0..35).map(|i| i as f32 - 17.0).collect();
    for (id, ctx) in runtimes() {
        let a = up(&ctx, &IMAGE_5X7, &[5, 7]);
        let b = up(&ctx, &rhs, &[5, 7]);
        let zip = |f: fn(f32, f32) -> f32| -> Vec<f32> {
            IMAGE_5X7.iter().zip(&rhs).map(|(&x, &y)| f(x, y)).collect()
        };
        let sum = be::add(&ctx, &a, &b).unwrap();
        assert_eq!(down(&ctx, &sum), zip(|x, y| x + y), "add {id:?}");
        let difference = be::sub(&ctx, &a, &b).unwrap();
        assert_eq!(down(&ctx, &difference), zip(|x, y| x - y), "sub {id:?}");
        let product = be::mul(&ctx, &a, &b).unwrap();
        assert_eq!(down(&ctx, &product), zip(|x, y| x * y), "mul {id:?}");
        let clamped = be::relu(&ctx, &b).unwrap();
        assert_eq!(down(&ctx, &clamped), zip(|_, y| y.max(0.0)), "relu {id:?}");
    }
}

/// A tensor whose rows are padded, as `Client::create_tensor` and
/// `TensorHandle::empty` make them on CUDA. The kernels index flat, so the
/// wrappers have to pack it first.
#[test]
fn kernels_accept_padded_inputs() {
    for (id, ctx) in runtimes() {
        let client = ctx.client();
        // Rows of `width` values followed by `pad` values that must never be
        // read.
        let padded = |data: &[f32], shape: [usize; 2], pad: usize| {
            let rows: Vec<f32> = data
                .chunks(shape[1])
                .flat_map(|row| row.iter().copied().chain(vec![f32::NAN; pad]))
                .collect();
            let whole = up(&ctx, &rows, &[rows.len()]);
            TensorHandle::new(
                whole.handle,
                shape,
                [shape[1] + pad, 1],
                proto::f32_storage(),
            )
        };
        let a = padded(&A_5X3, [5, 3], 5);
        let b = padded(&B_3X7, [3, 7], 1);
        let c = be::matmul(&ctx, &a, &b).unwrap();
        assert_eq!(down(&ctx, &c), A_MUL_B_5X7, "matmul {id:?}");

        let doubled: Vec<f32> = B_3X7.iter().map(|x| 2.0 * x).collect();
        let sum = be::add(&ctx, &b, &up(&ctx, &B_3X7, &[3, 7])).unwrap();
        assert_eq!(down(&ctx, &sum), doubled, "add {id:?}");

        let relu: Vec<f32> = B_3X7.iter().map(|x| x.max(0.0)).collect();
        let clamped = be::relu(&ctx, &b).unwrap();
        assert_eq!(down(&ctx, &clamped), relu, "relu {id:?}");

        let image = padded(&IMAGE_5X7, [5, 7], 1);
        let image = TensorHandle::new(
            image.handle,
            [1, 1, 5, 7],
            [40, 40, 8, 1],
            proto::f32_storage(),
        );
        let kernel = up(&ctx, &KERNEL_3X3, &[1, 1, 3, 3]);
        let out = be::conv2d(&ctx, &image, &kernel, 1, 1).unwrap();
        assert_eq!(down(&ctx, &out), FILTERED_5X7, "conv2d {id:?}");

        // An output allocated by the runtime's own allocator keeps its
        // contents when read back, whatever its strides.
        let zeros = TensorHandle::zeros(client, vec![5, 7], proto::f32_storage());
        assert_eq!(down(&ctx, &zeros), [0.0; 35], "zeros {id:?}");
    }
}
