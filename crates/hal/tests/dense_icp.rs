//! `dense_icp_step`: the CPU, WGSL and CubeCL against NumPy on one rendered pair.
//! The literals are the output of `fixtures/dense_icp_reference.py`, whose step
//! agrees with Open3D's to 1.1e-5 on the same maps.

use cv_core::{CpuTensor, Tensor, TensorShape};
use cv_hal::Result;
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::TensorToGpu;
use nalgebra::{Matrix4, Matrix6, Rotation3, Translation3, Vector3, Vector6};
use std::sync::OnceLock;

type System = (Matrix6<f32>, Vector6<f32>);

const W: usize = 33;
const H: usize = 25;
const K: [f32; 4] = [30.0, 31.0, 15.7, 12.2];
const MAX_DIST: f32 = 0.1;
const MAX_ANGLE: f32 = std::f32::consts::FRAC_PI_6;

const COUNT: f64 = 572.0;
const SQUARED_ERROR: f64 = 0.05054801903579162;
#[rustfmt::skip]
const JTJ: [f64; 21] = [
    26.884009923319734, 11.674898799480715, 83.07843412509712, -56.72695684832173, 92.00844252993606,
    6.36678543242486, 124.07886109621265, 57.53003987395504, -306.78404263239526, 47.298802397724366,
    -17.519067371699517, 421.0371289804668, -283.3834245279263, 361.1428229712943, 9.428154450597368,
    923.0304388910691, -260.3267262194671, 23.454339423732005, 652.7188158589613, -16.727560593228354,
    65.21698311687027,
];
const JTR: [f64; 6] = [
    -0.3554040667504921,
    1.676384549587388,
    -1.4914518108117778,
    -4.026212917931927,
    0.11669049911898666,
    -0.35006644040473,
];

fn gpu() -> Option<&'static GpuContext> {
    static GPU: OnceLock<Option<GpuContext>> = OnceLock::new();
    let gpu = GPU.get_or_init(|| GpuContext::new().ok());
    if gpu.is_none() {
        eprintln!("skipped: no GPU adapter");
    }
    gpu.as_ref()
}

fn pose(w: [f64; 3], t: [f64; 3]) -> Matrix4<f64> {
    Translation3::from(Vector3::from(t)).to_homogeneous()
        * Rotation3::from_scaled_axis(Vector3::from(w)).to_homogeneous()
}

/// Closed-form depth of a wall, a floor and a side, `n . x = d` in the frame of
/// the target camera. `k` are the intrinsics of a `w * h` image.
fn render(cam: &Matrix4<f64>, w: usize, h: usize, k: [f64; 4]) -> Vec<f32> {
    let planes = [
        (Vector3::new(0.2, 0.1, 1.0), 3.0),
        (Vector3::new(0.0, 1.0, 0.05), 0.75),
        (Vector3::new(1.0, 0.0, -0.3), 0.3),
    ];
    let rotation = cam.fixed_view::<3, 3>(0, 0).into_owned();
    let centre = cam.fixed_view::<3, 1>(0, 3).into_owned();
    (0..w * h)
        .map(|i| {
            let (u, v) = ((i % w) as f64, (i / w) as f64);
            let ray = rotation * Vector3::new((u - k[2]) / k[0], (v - k[3]) / k[1], 1.0);
            planes
                .iter()
                .map(|(n, d)| (d - n.dot(&centre)) / ray.dot(n))
                .filter(|z| *z > 0.0)
                .fold(f64::INFINITY, f64::min) as f32
        })
        .collect()
}

fn image(data: Vec<f32>, c: usize, h: usize, w: usize) -> CpuTensor<f32> {
    Tensor::from_vec(data, TensorShape::new(c, h, w)).unwrap()
}

/// The source and target depth of the reference script.
fn frames() -> (Vec<f32>, Vec<f32>) {
    let k = K.map(|v| (v as f64 * 10.0).round() / 10.0);
    let mut source = render(&pose([0.02, -0.03, 0.01], [0.05, -0.02, 0.04]), W, H, k);
    let mut target = render(&Matrix4::identity(), W, H, k);
    let at = |y: usize, x: usize| y * W + x;
    source[at(3, 5)] = 0.0;
    source[at(7, 20)] = f32::NAN;
    source[at(20, 9)] = f32::INFINITY;
    source[at(15, 15)] = -1.0;
    target[at(4, 12)] = 0.0;
    target[at(9, 25)] = f32::NAN;
    target[at(18, 6)] = f32::INFINITY;
    target[at(12, 14)] = -2.0;
    (source, target)
}

fn guess() -> Matrix4<f32> {
    pose([0.015, -0.025, 0.012], [0.04, -0.015, 0.03]).cast()
}

/// Depth followed by the three planes of its central-difference normals, zero
/// where there is none: the layout `tsdf_raycast` returns.
fn with_normals(depth: &[f32]) -> Vec<f32> {
    let vertex = |x: usize, y: usize| {
        let z = depth[y * W + x];
        (z > 0.0 && z.is_finite()).then(|| {
            let (u, v) = (x as f64, y as f64);
            Vector3::new((u - 15.7) / 30.0, (v - 12.2) / 31.0, 1.0) * f64::from(z)
        })
    };
    let normal = |x: usize, y: usize| -> Option<Vector3<f64>> {
        if x == 0 || y == 0 || x + 1 == W || y + 1 == H {
            return None;
        }
        vertex(x, y)?;
        let dx = vertex(x + 1, y)? - vertex(x - 1, y)?;
        let dy = vertex(x, y + 1)? - vertex(x, y - 1)?;
        // A ray caster gives normals that point back at the camera.
        Some(-dx.cross(&dy).normalize())
    };
    let mut planes = depth.to_vec();
    for axis in 0..3 {
        planes.extend(
            (0..W * H).map(|i| normal(i % W, i / W).map_or(0.0, |n: Vector3<f64>| n[axis] as f32)),
        );
    }
    planes
}

/// What CubeCL gives, on every runtime that this build and machine offer.
#[cfg(feature = "cubecl")]
fn on_cubecl(
    source: &CpuTensor<f32>,
    target: &CpuTensor<f32>,
    k: &[f32; 4],
    guess: &Matrix4<f32>,
    max_dist: f32,
    max_angle: f32,
) -> Vec<(&'static str, Result<System>)> {
    use cv_core::Storage;
    use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
    use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;
    use cv_hal::gpu_kernels::cubecl_volume::dense_icp_step;

    let mut devices = vec![("CubeCL on wgpu", cubecl::Device::Wgpu(Default::default()))];
    match cubecl::Device::cuda(0) {
        Ok(cuda) => devices.push(("CubeCL on CUDA", cuda)),
        Err(e) => println!("CUDA not covered: {e}"),
    }
    let step = |(name, device)| {
        let ctx = AdvancedContext::from_device(&device);
        let upload = |t: &CpuTensor<f32>| {
            let (h, w) = t.shape.hw();
            // A single plane goes without its channel.
            let shape = match t.shape.channels {
                1 => vec![h, w],
                c => vec![c, h, w],
            };
            tensor_from_slice(ctx.client(), t.storage.as_slice().unwrap(), shape).unwrap()
        };
        let (source, target) = (upload(source), upload(target));
        let step = dense_icp_step(&ctx, &source, &target, k, guess, max_dist, max_angle);
        (name, step.map(|s| (s.jtj.cast(), s.jtr.cast())))
    };
    devices.into_iter().map(step).collect()
}

#[cfg(not(feature = "cubecl"))]
fn on_cubecl(
    _: &CpuTensor<f32>,
    _: &CpuTensor<f32>,
    _: &[f32; 4],
    _: &Matrix4<f32>,
    _: f32,
    _: f32,
) -> Vec<(&'static str, Result<System>)> {
    Vec::new()
}

/// The step on every device there is.
fn steps(
    source: &CpuTensor<f32>,
    target: &CpuTensor<f32>,
    k: &[f32; 4],
    guess: &Matrix4<f32>,
    max_dist: f32,
    max_angle: f32,
) -> Vec<(&'static str, Result<System>)> {
    let cpu = CpuBackend::new().unwrap();
    let mut out = vec![(
        "cpu",
        cpu.dense_icp_step(source, target, k, guess, max_dist, max_angle),
    )];
    if let Some(gpu) = gpu() {
        let (s, t) = (source.to_gpu_ctx(gpu), target.to_gpu_ctx(gpu));
        out.push((
            "gpu",
            gpu.dense_icp_step(&s.unwrap(), &t.unwrap(), k, guess, max_dist, max_angle),
        ));
    }
    out.extend(on_cubecl(source, target, k, guess, max_dist, max_angle));
    out
}

/// Every entry to `tol` of the size its row and column allow.
fn assert_close(
    what: &str,
    (jtj, jtr): &System,
    expected: (&Matrix6<f64>, &Vector6<f64>, f64),
    tol: f64,
) {
    let (jtj_ref, jtr_ref, squared_error) = expected;
    for i in 0..6 {
        let size = |i: usize| jtj_ref[(i, i)].sqrt();
        for j in 0..6 {
            let (got, want) = (f64::from(jtj[(i, j)]), jtj_ref[(i, j)]);
            assert!(
                (got - want).abs() <= tol * size(i) * size(j),
                "{what}: jtj[{i}, {j}] = {got}, expected {want}"
            );
        }
        let (got, want) = (f64::from(jtr[i]), jtr_ref[i]);
        assert!(
            (got - want).abs() <= tol * size(i) * squared_error.sqrt(),
            "{what}: jtr[{i}] = {got}, expected {want}"
        );
    }
}

fn reference() -> (Matrix6<f64>, Vector6<f64>) {
    let mut jtj = Matrix6::zeros();
    let mut values = JTJ.iter();
    for i in 0..6 {
        for j in i..6 {
            jtj[(i, j)] = *values.next().unwrap();
            jtj[(j, i)] = jtj[(i, j)];
        }
    }
    (jtj, Vector6::from(JTR))
}

#[test]
fn a_depth_target_gives_the_reference_step() {
    let (source, target) = frames();
    let (source, target) = (image(source, 1, H, W), image(target, 1, H, W));
    let (jtj, jtr) = reference();
    for (device, step) in steps(&source, &target, &K, &guess(), MAX_DIST, MAX_ANGLE) {
        let step = step.unwrap();
        // Unit normals: the trace of the translation block counts the pairs.
        let count: f64 = (0..3).map(|i| f64::from(step.0[(i, i)])).sum();
        assert!((count - COUNT).abs() < 1e-3, "{device}: {count} pairs");
        assert_close(device, &step, (&jtj, &jtr, SQUARED_ERROR), 2e-5);
    }
}

#[test]
fn a_target_with_normals_gives_the_reference_step() {
    let (source, target) = frames();
    let source = image(source, 1, H, W);
    let target = image(with_normals(&target), 4, H, W);
    let (jtj, jtr) = reference();
    for (device, step) in steps(&source, &target, &K, &guess(), MAX_DIST, MAX_ANGLE) {
        assert_close(device, &step.unwrap(), (&jtj, &jtr, SQUARED_ERROR), 2e-5);
    }
}

/// More pixels than the reduction has invocations, and a target of another size.
#[test]
fn the_devices_agree_on_a_larger_pair() {
    let (w, h, k) = (321, 243, [290.0f32, 300.0, 160.5, 121.25]);
    let k64 = k.map(f64::from);
    let source = render(&pose([0.02, -0.03, 0.01], [0.05, -0.02, 0.04]), w, h, k64);
    let source = image(source, 1, h, w);
    for th in [h, h - 40] {
        let target = image(render(&Matrix4::identity(), w, th, k64), 1, th, w);
        let steps = steps(&source, &target, &k, &guess(), MAX_DIST, MAX_ANGLE);
        let cpu = steps[0].1.as_ref().unwrap();
        assert!(cpu.0.trace() > 1e4);
        // The squared error is about count * (1 cm)^2.
        let squared_error = f64::from(cpu.0.fixed_view::<3, 3>(0, 0).trace()) * 1e-4;
        let expected = (cpu.0.cast(), cpu.1.cast());
        for (device, step) in &steps[1..] {
            let step = step.as_ref().unwrap();
            assert_close(
                device,
                step,
                (&expected.0, &expected.1, squared_error),
                5e-5,
            );
        }
    }
}

#[test]
fn nothing_to_align_is_a_zero_system() {
    let zero = (Matrix6::zeros(), Vector6::zeros());
    let flat = |w, h, z| image(vec![z; w * h], 1, h, w);
    let away = pose([0.0; 3], [0.0, 0.0, -9.0]).cast();
    let aside = pose([0.0; 3], [-30.0, 0.0, 0.0]).cast();
    let identity = Matrix4::identity();
    let k = [4.0, 4.0, 2.0, 2.0];
    for (what, source, target, guess, max_dist) in [
        ("one pixel", flat(1, 1, 1.0), flat(1, 1, 1.0), identity, 1.0),
        ("one row", flat(7, 1, 1.0), flat(7, 1, 1.0), identity, 1.0),
        (
            "no source",
            flat(5, 5, f32::NAN),
            flat(5, 5, 1.0),
            identity,
            1.0,
        ),
        ("no target", flat(5, 5, 1.0), flat(5, 5, 0.0), identity, 1.0),
        (
            "behind the camera",
            flat(5, 5, 1.0),
            flat(5, 5, 1.0),
            away,
            100.0,
        ),
        // Projects to negative columns; clamping those would find column 0.
        (
            "left of the image",
            flat(5, 5, 1.0),
            flat(5, 5, 1.0),
            aside,
            100.0,
        ),
        ("too far", flat(5, 5, 1.0), flat(5, 5, 2.0), identity, 0.5),
    ] {
        for (device, step) in steps(&source, &target, &k, &guess, max_dist, 0.5) {
            assert_eq!(step.unwrap(), zero, "{what} on the {device}");
        }
    }
}

/// The smallest image with a normal: one pair, `J = [n, p x n]`, `r = n . (p - q)`.
#[test]
fn one_pair() {
    let flat = |z| image(vec![z; 9], 1, 3, 3);
    let guess = pose([0.0; 3], [0.0, 0.0, 0.25]).cast();
    let k = [4.0, 4.0, 0.0, 0.0];
    for (device, step) in steps(&flat(2.0), &flat(2.0), &k, &guess, 0.5, 0.1) {
        let (jtj, jtr) = step.unwrap();
        // p = (0.5, 0.5, 2.25) and n = z, both exact.
        let j = Vector6::new(0.0, 0.0, 1.0, 0.5, -0.5, 0.0);
        assert_eq!(jtj, j * j.transpose(), "{device}");
        assert_eq!(jtr, j * 0.25, "{device}");
    }
}

/// `max_angle` compares the two surfaces, not the target with the view axis:
/// a floor far from facing the camera counts, a wall against a floor does not.
#[test]
fn the_angle_is_between_the_surfaces() {
    let k = K.map(f64::from);
    let plane = |n: Vector3<f64>, d: f64| {
        let depth = (0..W * H).map(|i| {
            let (u, v) = ((i % W) as f64, (i / W) as f64);
            (d / n.dot(&Vector3::new((u - k[2]) / k[0], (v - k[3]) / k[1], 1.0))) as f32
        });
        image(depth.collect(), 1, H, W)
    };
    // 60 degrees off the view axis, and 45 degrees from that.
    let slope = plane(Vector3::new(0.0, 3f64.sqrt() / 2.0, 0.5), 1.0);
    let wall = plane(Vector3::new(0.0, 0.25881905, 0.96592583), 1.9318517);
    let identity = Matrix4::identity();
    let count = |step: Result<System>| {
        let jtj = step.unwrap().0;
        jtj.fixed_view::<3, 3>(0, 0).trace()
    };
    for (device, step) in steps(&slope, &slope, &K, &identity, 1.0, 0.1) {
        let valid = count(step);
        assert!(valid > 400.0, "{device}: {valid} pairs on the slope");
    }
    for (angle, some) in [(40f32, false), (50.0, true)] {
        for (device, step) in steps(&wall, &slope, &K, &identity, 5.0, angle.to_radians()) {
            assert_eq!(count(step) > 0.0, some, "{device} at {angle} degrees");
        }
    }
}

#[test]
fn bad_arguments_are_errors() {
    let depth = |c| image(vec![1.0; 25 * c], c, 5, 5);
    let good = [4.0, 4.0, 2.0, 2.0];
    let identity = Matrix4::identity();
    let nan_pose = Matrix4::from_element(f32::NAN);
    for (what, source, target, k, guess, max_dist, max_angle) in [
        ("source channels", 2, 1, good, identity, 1.0, 1.0),
        ("target channels", 1, 7, good, identity, 1.0, 1.0),
        (
            "focal length",
            1,
            1,
            [0.0, 4.0, 2.0, 2.0],
            identity,
            1.0,
            1.0,
        ),
        (
            "centre",
            1,
            1,
            [4.0, 4.0, f32::NAN, 2.0],
            identity,
            1.0,
            1.0,
        ),
        ("pose", 1, 1, good, nan_pose, 1.0, 1.0),
        ("max_dist", 1, 1, good, identity, -1.0, 1.0),
        ("max_dist", 1, 1, good, identity, f32::NAN, 1.0),
        ("max_angle", 1, 1, good, identity, 1.0, f32::NAN),
    ] {
        let (source, target) = (depth(source), depth(target));
        for (device, step) in steps(&source, &target, &k, &guess, max_dist, max_angle) {
            assert!(step.is_err(), "{what} on the {device}: {step:?}");
        }
    }
}

/// A normal that is not finite or zero is a missing one.
#[test]
fn bad_target_normals_give_no_pairs() {
    let source = image(vec![1.0; 25], 1, 5, 5);
    let k = [4.0, 4.0, 2.0, 2.0];
    for bad in [0.0, f32::NAN, f32::INFINITY] {
        let mut target = vec![1.0; 25];
        target.extend([0.0; 50]);
        target.extend([bad; 25]);
        // One good normal.
        target[75 + 12] = -2.0;
        let target = image(target, 4, 5, 5);
        for (device, step) in steps(&source, &target, &k, &Matrix4::identity(), 1.0, 0.5) {
            let count = step.unwrap().0.fixed_view::<3, 3>(0, 0).trace();
            assert_eq!(count, 1.0, "{bad} on the {device}");
        }
    }
}

#[cfg(feature = "cubecl")]
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings() {
    let k64 = [525.0, 525.0, 319.5, 239.5];
    let (w, h, k) = (640, 480, k64.map(|v| v as f32));
    let source = render(&pose([0.02, -0.03, 0.01], [0.05, -0.02, 0.04]), w, h, k64);
    let (source, target) = (
        image(source, 1, h, w),
        image(render(&Matrix4::identity(), w, h, k64), 1, h, w),
    );
    let time = |name: &str, step: &dyn Fn() -> System| {
        let mut times: Vec<_> = (0..60)
            .map(|_| {
                let start = std::time::Instant::now();
                std::hint::black_box(step());
                start.elapsed()
            })
            .collect();
        times.sort();
        println!("{name}: median {:?}, least {:?}", times[30], times[0]);
    };
    let args = (&k, &guess(), MAX_DIST, MAX_ANGLE);
    let cpu = CpuBackend::new().unwrap();
    time("CPU", &|| {
        cpu.dense_icp_step(&source, &target, args.0, args.1, args.2, args.3)
            .unwrap()
    });
    if let Some(gpu) = gpu() {
        let (s, t) = (
            source.to_gpu_ctx(gpu).unwrap(),
            target.to_gpu_ctx(gpu).unwrap(),
        );
        time("WGSL", &|| {
            gpu.dense_icp_step(&s, &t, args.0, args.1, args.2, args.3)
                .unwrap()
        });
    }
    use cv_core::Storage;
    use cv_hal::gpu_kernels::cubecl_volume::dense_icp_step;
    use cv_hal::gpu_kernels::{cubecl_advanced::AdvancedContext, cubecl_proto::tensor_from_slice};
    let wgpu = cubecl::Device::Wgpu(Default::default());
    for device in [Some(wgpu), cubecl::Device::cuda(0).ok()]
        .into_iter()
        .flatten()
    {
        let ctx = AdvancedContext::from_device(&device);
        let [s, t] = [&source, &target].map(|t| {
            tensor_from_slice(ctx.client(), t.storage.as_slice().unwrap(), vec![h, w]).unwrap()
        });
        time(&format!("CubeCL on {device:?}"), &|| {
            let step = dense_icp_step(&ctx, &s, &t, args.0, args.1, args.2, args.3).unwrap();
            (step.jtj.cast(), step.jtr.cast())
        });
    }
}
