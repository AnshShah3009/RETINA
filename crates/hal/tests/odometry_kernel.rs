//! What the GPU odometry reports, checked against sums over the pixels in `f64`.

use cv_hal::Result;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::odometry_gpu::compute_odometry;
use nalgebra::{Matrix4, Point3, Vector3};

const W: usize = 96;
const H: usize = 64;
/// fx, fy, cx, cy
const K: [f32; 4] = [83.0, 81.0, 47.3, 31.7];
/// Few points of the test surfaces are further apart than this.
const LIMIT: f32 = 0.05;

type Found = Result<(Matrix4<f32>, f32, f32)>;

/// The odometry between two images on every device there is.
fn on_all(source: &[f32], target: &[f32], start: &Matrix4<f32>) -> Vec<(&'static str, Found)> {
    let mut found = on_cubecl(source, target, start);
    match GpuContext::global().or_else(|_| pollster::block_on(GpuContext::init_global())) {
        Ok(ctx) => {
            let (w, h) = (W as u32, H as u32);
            let wgsl = compute_odometry(ctx, source, target, None, None, &K, w, h, start, LIMIT);
            found.push(("WGSL", wgsl));
        }
        Err(e) => println!("Skipping GPU test (no adapter): {e}"),
    }
    found
}

#[cfg(feature = "cubecl")]
fn on_cubecl(source: &[f32], target: &[f32], start: &Matrix4<f32>) -> Vec<(&'static str, Found)> {
    use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
    use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;
    use cv_hal::gpu_kernels::cubecl_volume::rgbd_odometry;

    let mut devices = vec![("CubeCL on wgpu", cubecl::Device::Wgpu(Default::default()))];
    match cubecl::Device::cuda(0) {
        Ok(cuda) => devices.push(("CubeCL on CUDA", cuda)),
        Err(e) => println!("CUDA not covered: {e}"),
    }
    let run = |(name, device)| {
        let ctx = AdvancedContext::from_device(&device);
        let upload = |depth| tensor_from_slice(ctx.client(), depth, vec![H, W]).unwrap();
        let (source, target) = (upload(source), upload(target));
        (
            name,
            rgbd_odometry(&ctx, &source, &target, &K, start, LIMIT),
        )
    };
    devices.into_iter().map(run).collect()
}

#[cfg(not(feature = "cubecl"))]
fn on_cubecl(_: &[f32], _: &[f32], _: &Matrix4<f32>) -> Vec<(&'static str, Found)> {
    Vec::new()
}

fn depth(offset: f32, phase: f32) -> Vec<f32> {
    (0..W * H)
        .map(|i| {
            let (u, v) = ((i % W) as f32, (i / W) as f32);
            offset + 0.2 * (u * 0.11 + phase).sin() * (v * 0.13).cos()
        })
        .collect()
}

/// Fraction of the source points with a partner, and the RMS distance to its plane.
fn fitness_and_rmse(source: &[f32], target: &[f32], pose: &Matrix4<f32>) -> (f64, f64) {
    let [fx, fy, cx, cy] = K.map(f64::from);
    let vertex = |u: usize, v: usize, d: f32| {
        let d = f64::from(d);
        Point3::new((u as f64 - cx) * d / fx, (v as f64 - cy) * d / fy, d)
    };
    let at = |u: usize, v: usize| vertex(u, v, target[v * W + u]);
    let normal = |u: usize, v: usize| -> Vector3<f64> {
        let across = at(u + 1, v) - at(u - 1, v);
        across.cross(&(at(u, v + 1) - at(u, v - 1))).normalize()
    };
    let pose = pose.cast::<f64>();
    let (mut sum, mut matched) = (0.0, 0);
    for (i, &d) in source.iter().enumerate().filter(|(_, d)| **d > 0.0) {
        let p = pose.transform_point(&vertex(i % W, i / W, d));
        let u = (p.x * fx / p.z + cx).round();
        let v = (p.y * fy / p.z + cy).round();
        // The pixels at the border have no normal.
        if u >= 1.0 && v >= 1.0 && u < (W - 1) as f64 && v < (H - 1) as f64 {
            let (u, v) = (u as usize, v as usize);
            let distance = (p - at(u, v)).dot(&normal(u, v));
            if distance.abs() <= f64::from(LIMIT) {
                sum += distance.powi(2);
                matched += 1;
            }
        }
    }
    let matched = f64::from(matched);
    let points = source.iter().filter(|d| **d > 0.0).count() as f64;
    (matched / points, (sum / matched).sqrt())
}

/// The kernel cut the projection off instead of rounding it, and what came back
/// as fitness and RMSE was made up from the trace of `J^T J` and from `J^T r`.
#[test]
fn fitness_and_rmse_are_those_of_the_nearest_pixels() {
    let (mut source, target) = (depth(1.5, 0.0), depth(1.52, 0.4));
    let row = H / 2 * W + 7..H / 2 * W + 40;
    for missing in [None, Some(f32::NAN), Some(0.0), Some(-1.0)] {
        if let Some(depth) = missing {
            source[row.clone()].fill(depth);
        }
        for (name, found) in on_all(&source, &target, &Matrix4::identity()) {
            let (pose, fitness, rmse) = found.unwrap();
            let (true_fitness, true_rmse) = fitness_and_rmse(&source, &target, &pose);
            assert!((0.5..0.95).contains(&true_fitness), "{true_fitness}");
            // Points within rounding of the edge of a pixel may fall on either side.
            let difference = (f64::from(fitness) - true_fitness).abs();
            assert!(difference < 1e-3, "{name}: {fitness} {true_fitness}");
            let ratio = f64::from(rmse) / true_rmse;
            assert!((ratio - 1.0).abs() < 5e-3, "{name}: {rmse} {true_rmse}");
        }
    }
}

/// A point mirrored through the centre of the camera has the same projection.
#[test]
fn points_behind_the_camera_have_no_partner() {
    let depth = depth(1.5, 0.0);
    let mirror = Matrix4::new_nonuniform_scaling(&Vector3::repeat(-1.0));
    for (name, found) in on_all(&depth, &depth, &mirror) {
        assert!(found.is_err(), "{name}: {found:?}");
    }
}

/// Both are the same method, so they end in the same place.
#[cfg(feature = "cubecl")]
#[test]
fn cubecl_finds_the_pose_of_the_shader() {
    let (source, target) = (depth(1.5, 0.0), depth(1.52, 0.4));
    let start = Matrix4::new_translation(&Vector3::new(0.01, -0.02, 0.005));
    let found: Vec<_> = on_all(&source, &target, &start)
        .into_iter()
        .map(|(name, found)| (name, found.unwrap().0))
        .collect();
    for (name, pose) in &found {
        let off = (pose - found[0].1).amax();
        assert!(off < 2e-5, "{name} and {}: {off:e}", found[0].0);
    }
}

/// Median times for 640x480 images, uploads included. Run with
/// `--release --features cubecl-cuda -- --ignored --nocapture`.
#[cfg(feature = "cubecl")]
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings() {
    use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
    use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;
    use cv_hal::gpu_kernels::cubecl_volume::rgbd_odometry;

    let (w, h, k) = (640, 480, [525.0, 525.0, 319.5, 239.5]);
    let image = |offset: f32, phase: f32| -> Vec<f32> {
        let at = |i: usize| ((i % w) as f32 * 0.02 + phase, (i / w) as f32 * 0.02);
        let depth = |(u, v): (f32, f32)| offset + 0.2 * u.sin() * v.cos();
        (0..w * h).map(at).map(depth).collect()
    };
    let (source, target) = (image(1.5, 0.0), image(1.52, 0.05));
    let start = Matrix4::identity();
    let shader = GpuContext::global()
        .or_else(|_| pollster::block_on(GpuContext::init_global()))
        .unwrap();
    let mut contenders: Vec<(&str, Box<dyn Fn() -> Found + '_>)> = vec![(
        "WGSL",
        Box::new(|| {
            let size = (w as u32, h as u32);
            compute_odometry(
                shader, &source, &target, None, None, &k, size.0, size.1, &start, LIMIT,
            )
        }),
    )];
    let devices = [
        (
            "CubeCL on wgpu",
            Ok(cubecl::Device::Wgpu(Default::default())),
        ),
        ("CubeCL on CUDA", cubecl::Device::cuda(0)),
    ];
    for (name, device) in devices {
        let Ok(device) = device else { continue };
        let ctx = AdvancedContext::from_device(&device);
        let (source, target) = (&source, &target);
        contenders.push((
            name,
            Box::new(move || {
                let upload = |depth| tensor_from_slice(ctx.client(), depth, vec![h, w]);
                rgbd_odometry(&ctx, &upload(source)?, &upload(target)?, &k, &start, LIMIT)
            }),
        ));
    }
    let mut times = vec![Vec::new(); contenders.len()];
    for round in 0..18 {
        for ((_, run), times) in contenders.iter().zip(&mut times) {
            let begin = std::time::Instant::now();
            run().unwrap();
            if round >= 3 {
                times.push(begin.elapsed());
            }
        }
    }
    for ((name, run), times) in contenders.iter().zip(&mut times) {
        times.sort();
        let (_, fitness, rmse) = run().unwrap();
        println!(
            "{name}: {:?} (best {:?}), fitness {fitness}, rmse {rmse}",
            times[7], times[0]
        );
    }
}
