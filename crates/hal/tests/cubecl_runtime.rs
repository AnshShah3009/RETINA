//! The CubeCL runtime layer: which device gets picked, and that the shared
//! kernels compute the same thing on every runtime the machine offers.
//!
//! With `--features cubecl` only the wgpu runtime is in the build. With
//! `--features cubecl-cuda` the CUDA one is too, and every kernel test below
//! runs on both.

#![cfg(feature = "cubecl")]

use cubecl::RuntimeId;
use cubecl::std::tensor::TensorHandle;
use cv_hal::context::BorderMode;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::buffer_utils;
use cv_hal::gpu_kernels::convolve::convolve_2d;
use cv_hal::gpu_kernels::cubecl_backend as be;
use cv_hal::gpu_kernels::cubecl_proto as proto;
use cv_hal::gpu_kernels::subtract::subtract;
use cv_hal::storage::WgpuGpuStorage;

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

type Reduce = fn(&be::CubeCLContext, &TensorHandle, usize) -> cv_hal::Result<TensorHandle>;

/// `cv2.reduce(IMAGE - 4, dim, REDUCE_SUM / MAX / MIN / AVG)`, OpenCV 4.13.
/// The offset gives both signs, so an accumulator seeded with zero shows.
#[test]
fn reductions_match_opencv_on_every_runtime() {
    let image = IMAGE_5X7.map(|x| x - 4.0);
    #[rustfmt::skip]
    let cases: [(&str, Reduce, usize, &[f32]); 8] = [
        ("sum", be::sum, 0, &[6.0, 11.0, -6.0, 0.0, 2.0, -5.0, 2.0]),
        ("max", be::max, 0, &[3.0, 5.0, 3.0, 5.0, 5.0, 5.0, 5.0]),
        ("min", be::min, 0, &[-1.0, -3.0, -4.0, -4.0, -1.0, -4.0, -3.0]),
        ("mean", be::mean, 0, &[1.2, 2.2, -1.2, 0.0, 0.4, -1.0, 0.4]),
        ("sum", be::sum, 1, &[11.0, -1.0, -4.0, -4.0, 8.0]),
        ("max", be::max, 1, &[5.0, 3.0, 5.0, 5.0, 5.0]),
        ("min", be::min, 1, &[-4.0, -4.0, -3.0, -3.0, -4.0]),
        ("mean", be::mean, 1, &[1.5714287, -0.14285715, -0.5714286, -0.5714286, 1.1428572]),
    ];
    for (id, ctx) in runtimes() {
        let t = up(&ctx, &image, &[5, 7]);
        for (name, reduce, axis, want) in cases {
            let out = reduce(&ctx, &t, axis).unwrap();
            assert_eq!(out.shape().to_vec(), [want.len()], "{name} axis {axis}");
            let got = down(&ctx, &out);
            for (g, w) in got.iter().zip(want) {
                // One ulp for the division.
                assert!(
                    (g - w).abs() <= w.abs() * f32::EPSILON,
                    "{name} axis {axis} on {id:?}: {got:?}, OpenCV {want:?}"
                );
            }
        }
    }
}

/// Axes long enough to need several passes, with the extrema away from the
/// ends, on every axis of a rank-3 tensor and on a plain vector.
#[test]
fn reductions_of_long_axes_match_integer_arithmetic() {
    for (id, ctx) in runtimes() {
        for shape in [
            vec![100_003],
            vec![3, 5000, 4],
            vec![5000, 3, 4],
            vec![3, 4, 5000],
        ] {
            let len: usize = shape.iter().product();
            // In -6..=6, so the sums are exact in f32 whatever the order.
            let values: Vec<i64> = (0..len as i64).map(|i| (i * i * 7 + i) % 13 - 6).collect();
            let t = up(
                &ctx,
                &values.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &shape,
            );
            for axis in 0..shape.len() {
                let inner: usize = shape[axis + 1..].iter().product();
                let along = |dst: usize| {
                    let first = dst / inner * inner * shape[axis] + dst % inner;
                    let values = &values;
                    (0..shape[axis]).map(move |i| values[first + i * inner])
                };
                let outputs = 0..len / shape[axis];
                let label = format!("{shape:?} axis {axis} on {id:?}");
                let want: Vec<f32> = outputs
                    .clone()
                    .map(|d| along(d).sum::<i64>() as f32)
                    .collect();
                assert_eq!(
                    down(&ctx, &be::sum(&ctx, &t, axis).unwrap()),
                    want,
                    "sum {label}"
                );
                let want: Vec<f32> = outputs
                    .clone()
                    .map(|d| along(d).max().unwrap() as f32)
                    .collect();
                assert_eq!(
                    down(&ctx, &be::max(&ctx, &t, axis).unwrap()),
                    want,
                    "max {label}"
                );
                let want: Vec<f32> = outputs.map(|d| along(d).min().unwrap() as f32).collect();
                assert_eq!(
                    down(&ctx, &be::min(&ctx, &t, axis).unwrap()),
                    want,
                    "min {label}"
                );
            }
        }
    }
}

/// `max` and `min` skip NaN as `f32::max` does, wherever in the axis it sits,
/// and give NaN only when there is nothing else.
#[test]
fn max_and_min_skip_nan() {
    let nan = f32::NAN;
    for (id, ctx) in runtimes() {
        #[rustfmt::skip]
        let t = up(&ctx, &[
            nan, -2.0, -5.0,
            -2.0, nan, -5.0,
            -5.0, -2.0, nan,
            nan, nan, nan,
        ], &[4, 3]);
        let max = down(&ctx, &be::max(&ctx, &t, 1).unwrap());
        assert_eq!(max[..3], [-2.0; 3], "max on {id:?}");
        assert!(max[3].is_nan(), "max on {id:?}");
        let min = down(&ctx, &be::min(&ctx, &t, 1).unwrap());
        assert_eq!(min[..3], [-5.0, -5.0, -5.0], "min on {id:?}");
        assert!(min[3].is_nan(), "min on {id:?}");
    }
}

#[test]
fn reductions_reject_an_empty_tensor() {
    for (_, ctx) in runtimes() {
        let t = proto::empty(ctx.client(), vec![0, 4], proto::f32_storage());
        for reduce in [be::sum, be::max, be::min, be::mean] {
            assert!(reduce(&ctx, &t, 0).is_err());
        }
    }
}

/// CubeCL cannot read back or bind a rank-0 tensor, so reducing a vector has to
/// give a one-element vector that can be read and passed on to another kernel.
#[test]
fn a_reduced_vector_is_a_usable_tensor() {
    for (id, ctx) in runtimes() {
        let v = up(&ctx, &[1.0, -2.0, -3.0], &[3]);
        let sum = be::sum(&ctx, &v, 0).unwrap();
        assert_eq!(sum.shape().to_vec(), [1]);
        assert_eq!(down(&ctx, &sum), [-4.0], "sum on {id:?}");
        let square = be::mul(&ctx, &sum, &sum).unwrap();
        assert_eq!(down(&ctx, &square), [16.0], "square on {id:?}");
    }
}

// ---------------------------------------------------------------------------
// Timings
// ---------------------------------------------------------------------------

/// Median milliseconds of `op`, after 10 unmeasured runs. `op` has to wait for
/// the device itself.
fn median_ms(mut op: impl FnMut()) -> f64 {
    for _ in 0..10 {
        op();
    }
    let mut samples: Vec<f64> = (0..60)
        .map(|_| {
            let start = std::time::Instant::now();
            op();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// Runs a WGSL compute shader the way the kernels in `gpu_kernels` do: cached
/// pipeline, new output buffer, one bind group, one pass.
fn dispatch_wgsl(
    gpu: &GpuContext,
    source: &str,
    storage: &[&wgpu::Buffer],
    out_len: usize,
    uniforms: &[&[u32]],
    groups: (u32, u32, u32),
) -> wgpu::Buffer {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let out = buffer_utils::create_buffer_uninit(&gpu.device, out_len * 4, usage);
    let uniforms: Vec<wgpu::Buffer> = uniforms
        .iter()
        .map(|u| buffer_utils::create_buffer(&gpu.device, u, wgpu::BufferUsages::UNIFORM))
        .collect();
    let entries: Vec<wgpu::BindGroupEntry> = storage
        .iter()
        .copied()
        .chain([&out])
        .chain(&uniforms)
        .enumerate()
        .map(|(i, buffer)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let pipeline = gpu.create_compute_pipeline(source, "main");
    let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }
    gpu.submit(encoder);
    out
}

/// CubeCL on each runtime against the hand-written WGSL kernels, on the same
/// adapter: transfers, the fixed cost of a launch, and four kernels.
///
///   cargo test -p cv-hal --features cubecl-cuda --test cubecl_runtime -- \
///     --ignored --nocapture timings
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings() {
    let noise = |n: usize| -> Vec<f32> {
        let mut state = 1u32;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    };
    let (h, w) = (1080, 1920);
    let frame = noise(h * w);
    let cloud = noise(4 << 20);
    let taps = noise(25);
    let n = 512;
    let square = noise(n * n);

    for (id, ctx) in runtimes() {
        let client = ctx.client();
        let sync = || futures::executor::block_on(client.sync()).unwrap();
        println!("\nCubeCL {id:?} on {}", client.properties().identity.name);

        let start = std::time::Instant::now();
        let small = up(&ctx, &IMAGE_5X7, &[1, 1, 5, 7]);
        let kernel = up(&ctx, &KERNEL_3X3, &[1, 1, 3, 3]);
        be::conv2d(&ctx, &small, &kernel, 1, 1).unwrap();
        sync();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        println!("  first convolution, compilation included: {ms:.3} ms");

        for (label, data) in [("1080p", &frame), ("4M f32", &cloud)] {
            let ms = median_ms(|| {
                std::hint::black_box(up(&ctx, data, &[data.len()]));
                sync();
            });
            println!("  upload {label}: {ms:.3} ms");
            let on_device = up(&ctx, data, &[data.len()]);
            let ms = median_ms(|| {
                std::hint::black_box(down(&ctx, &on_device));
            });
            println!("  read back {label}: {ms:.3} ms");
        }

        let one = up(&ctx, &[1.0], &[1]);
        let ms = median_ms(|| {
            be::sub(&ctx, &one, &one).unwrap();
            sync();
        });
        println!("  launch of 1 element: {ms:.3} ms");
        let ms = median_ms(|| {
            for _ in 0..100 {
                be::sub(&ctx, &one, &one).unwrap();
            }
            sync();
        });
        println!("  100 launches of 1 element: {ms:.3} ms");

        let a = up(&ctx, &frame, &[1, 1, h, w]);
        let ms = median_ms(|| {
            be::sub(&ctx, &a, &a).unwrap();
            sync();
        });
        println!("  subtract 1080p: {ms:.3} ms");
        let kernel = up(&ctx, &taps, &[1, 1, 5, 5]);
        let ms = median_ms(|| {
            be::conv2d(&ctx, &a, &kernel, 1, 2).unwrap();
            sync();
        });
        println!("  5x5 convolution 1080p: {ms:.3} ms");
        let m = up(&ctx, &square, &[n, n]);
        let ms = median_ms(|| {
            be::matmul(&ctx, &m, &m).unwrap();
            sync();
        });
        println!("  matmul {n}x{n}: {ms:.3} ms");
        let flat = up(&ctx, &frame, &[h * w]);
        let ms = median_ms(|| {
            be::sum(&ctx, &flat, 0).unwrap();
            sync();
        });
        println!("  sum of 1080p: {ms:.3} ms");
    }

    let gpu = GpuContext::new().expect("a wgpu adapter");
    let wait = || {
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    };
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let upload = |data: &[f32]| buffer_utils::create_buffer(&gpu.device, data, storage);
    let tensor = |data: &[f32], h: usize, w: usize| cv_hal::GpuTensor::<f32> {
        storage: WgpuGpuStorage::from_buffer(std::sync::Arc::new(upload(data)), data.len()),
        shape: cv_core::TensorShape::new(1, h, w),
        dtype: cv_core::DataType::F32,
        _phantom: std::marker::PhantomData,
    };
    println!("\nhand-written WGSL");
    let start = std::time::Instant::now();
    let small = tensor(&IMAGE_5X7, 5, 7);
    let kernel = tensor(&KERNEL_3X3, 3, 3);
    convolve_2d(&gpu, &small, &kernel, BorderMode::Constant(0.0)).unwrap();
    wait();
    let ms = start.elapsed().as_secs_f64() * 1e3;
    println!("  first convolution, compilation included: {ms:.3} ms");
    for (label, data) in [("1080p", &frame), ("4M f32", &cloud)] {
        let ms = median_ms(|| {
            std::hint::black_box(upload(data));
            gpu.queue.submit([]);
            wait();
        });
        println!("  upload {label}: {ms:.3} ms");
        let on_device = upload(data);
        let ms = median_ms(|| {
            let read = buffer_utils::read_buffer::<f32>(
                gpu.device.clone(),
                &gpu.queue,
                &on_device,
                0,
                data.len() * 4,
            );
            std::hint::black_box(futures::executor::block_on(read).unwrap());
        });
        println!("  read back {label}: {ms:.3} ms");
    }
    let one = tensor(&[1.0], 1, 1);
    let ms = median_ms(|| {
        subtract(&gpu, &one, &one).unwrap();
        wait();
    });
    println!("  launch of 1 element: {ms:.3} ms");
    let ms = median_ms(|| {
        for _ in 0..100 {
            subtract(&gpu, &one, &one).unwrap();
        }
        wait();
    });
    println!("  100 launches of 1 element: {ms:.3} ms");
    let a = tensor(&frame, h, w);
    let ms = median_ms(|| {
        subtract(&gpu, &a, &a).unwrap();
        wait();
    });
    println!("  subtract 1080p: {ms:.3} ms");
    let kernel = tensor(&taps, 5, 5);
    let ms = median_ms(|| {
        convolve_2d(&gpu, &a, &kernel, BorderMode::Constant(0.0)).unwrap();
        wait();
    });
    println!("  5x5 convolution 1080p: {ms:.3} ms");
    let m = upload(&square);
    let side = n as u32;
    let ms = median_ms(|| {
        dispatch_wgsl(
            &gpu,
            include_str!("../shaders/matrix_multiply.wgsl"),
            &[&m, &m],
            n * n,
            &[&[side; 3]],
            (side.div_ceil(16), side.div_ceil(16), 1),
        );
        wait();
    });
    println!("  matmul {n}x{n}: {ms:.3} ms");
    // parallel_reduce.wgsl folds 256 values per workgroup; repeat until one is
    // left.
    let ms = median_ms(|| {
        let mut len = frame.len() as u32;
        let mut values = a.storage.buffer().clone();
        while len > 1 {
            let groups = len.div_ceil(256);
            values = dispatch_wgsl(
                &gpu,
                include_str!("../src/gpu_kernels/parallel_reduce.wgsl"),
                &[&values],
                groups as usize,
                &[&[len], &[0]],
                (groups, 1, 1),
            );
            len = groups;
        }
        wait();
    });
    println!("  sum of 1080p: {ms:.3} ms");
}
