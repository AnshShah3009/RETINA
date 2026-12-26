//! What the GPU odometry reports, checked against sums over the pixels in `f64`.

use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::odometry_gpu::compute_odometry;
use nalgebra::{Matrix4, Point3, Vector3};

const W: usize = 96;
const H: usize = 64;
/// fx, fy, cx, cy
const K: [f32; 4] = [83.0, 81.0, 47.3, 31.7];
/// Few points of the test surfaces are further apart than this.
const LIMIT: f32 = 0.05;

fn gpu() -> Option<&'static GpuContext> {
    let context = GpuContext::global().or_else(|_| pollster::block_on(GpuContext::init_global()));
    if let Err(e) = &context {
        println!("Skipping GPU test (no adapter): {e}");
    }
    context.ok()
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
    for (i, &d) in source.iter().enumerate() {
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
    (matched / source.len() as f64, (sum / matched).sqrt())
}

/// The kernel cut the projection off instead of rounding it, and what came back
/// as fitness and RMSE was made up from the trace of `J^T J` and from `J^T r`.
#[test]
fn fitness_and_rmse_are_those_of_the_nearest_pixels() {
    let Some(ctx) = gpu() else { return };
    let (source, target) = (depth(1.5, 0.0), depth(1.52, 0.4));
    let start = Matrix4::identity();
    let (pose, fitness, rmse) = compute_odometry(
        ctx, &source, &target, None, None, &K, W as u32, H as u32, &start, LIMIT,
    )
    .unwrap();
    let (true_fitness, true_rmse) = fitness_and_rmse(&source, &target, &pose);
    assert!((0.5..0.95).contains(&true_fitness), "{true_fitness}");
    // Points within rounding of the edge of a pixel may fall on either side.
    let difference = (f64::from(fitness) - true_fitness).abs();
    assert!(difference < 1e-3, "{fitness} {true_fitness}");
    let ratio = f64::from(rmse) / true_rmse;
    assert!((ratio - 1.0).abs() < 5e-3, "{rmse} {true_rmse}");
}

/// A point mirrored through the centre of the camera has the same projection.
#[test]
fn points_behind_the_camera_have_no_partner() {
    let Some(ctx) = gpu() else { return };
    let depth = depth(1.5, 0.0);
    let mirror = Matrix4::new_nonuniform_scaling(&Vector3::repeat(-1.0));
    let result = compute_odometry(
        ctx, &depth, &depth, None, None, &K, W as u32, H as u32, &mirror, LIMIT,
    );
    assert!(result.is_err(), "{result:?}");
}
