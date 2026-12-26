//! Synthetic recovery: each `OdometryMethod` must recover a known relative
//! pose from a rendered pair. `Intensity` and `Hybrid` used to return `None`
//! unconditionally - public enum variants that could not succeed - so there
//! was nothing to test. The scenes are rendered analytically (surface points +
//! texture as closed forms), so the ground truth is exact.
//!
//! The hybrid scene is deliberately **bumpy**: point-to-plane on a flat plane
//! is rank-1 (it sees only the normal-direction translation), so a plane alone
//! would prove nothing about the geometric half of the system.

#![forbid(unsafe_code)]

use cv_3d::odometry::{
    OdometryMethod, OdometryOptions, compute_rgbd_odometry, compute_rgbd_odometry_ctx,
};
use cv_3d::tsdf::CameraIntrinsics;
use cv_runtime::orchestrator::RuntimeRunner;
use nalgebra::{Isometry3, Matrix4, Point3, Vector3};

const W: usize = 64;
const H: usize = 48;

fn intrinsics() -> CameraIntrinsics {
    CameraIntrinsics::new(
        100.0,
        100.0,
        (W as f32 - 1.0) / 2.0,
        (H as f32 - 1.0) / 2.0,
        W as u32,
        H as u32,
    )
}

/// Texture on the scene surface, as a function of the surface's X/Y.
fn texture(x: f32, y: f32) -> f32 {
    (127.0 + 90.0 * (20.0 * x).sin() * (15.0 * y).cos()).clamp(0.0, 255.0)
}

fn color(v: f32) -> Vector3<u8> {
    let b = v.round().clamp(0.0, 255.0) as u8;
    Vector3::new(b, b, b)
}

/// A flat textured plane at z = 1: source frames as exact closed forms.
fn flat_pair(dx: f32, dy: f32) -> (Vec<f32>, Vec<f32>, Vec<Vector3<u8>>, Vec<Vector3<u8>>) {
    let k = intrinsics();
    let (mut sd, mut td) = (vec![0.0f32; W * H], vec![0.0f32; W * H]);
    let (mut sc, mut tc) = (
        vec![Vector3::new(0, 0, 0); W * H],
        vec![Vector3::new(0, 0, 0); W * H],
    );
    for v in 0..H {
        for u in 0..W {
            let idx = v * W + u;
            let (x, y) = ((u as f32 - k.cx) / k.fx, (v as f32 - k.cy) / k.fy);
            sd[idx] = 1.0;
            td[idx] = 1.0;
            sc[idx] = color(texture(x, y));
            // Camera translated by (dx, dy, 0): the surface point under the
            // target pixel (u, v) is the plane point (x - dx, y - dy).
            tc[idx] = color(texture(x - dx, y - dy));
        }
    }
    (sd, td, sc, tc)
}

/// Bumpy textured surface, rendered into the target by splatting the same 3D
/// points through the known transform - consistent depth and colour by
/// construction.
fn bumpy_pair(t_true: &Matrix4<f32>) -> (Vec<f32>, Vec<f32>, Vec<Vector3<u8>>, Vec<Vector3<u8>>) {
    let k = intrinsics();
    let (mut sd, mut td) = (vec![0.0f32; W * H], vec![0.0f32; W * H]);
    let (mut sc, mut tc) = (
        vec![Vector3::new(0, 0, 0); W * H],
        vec![Vector3::new(0, 0, 0); W * H],
    );
    let mut world = Vec::with_capacity(W * H);
    for v in 0..H {
        for u in 0..W {
            let (x, y) = ((u as f32 - k.cx) / k.fx, (v as f32 - k.cy) / k.fy);
            let z = 1.0 + 0.05 * (12.0 * x).sin() * (9.0 * y).cos();
            let idx = v * W + u;
            sd[idx] = z;
            // Waves of 12 pixels. The motion is 2 pixels, and brightness alone can
            // only tell motions up to a quarter of a wave apart.
            sc[idx] = color(texture(2.5 * x, 2.0 * y));
            world.push(Point3::new(x * z, y * z, z));
        }
    }
    for (i, w) in world.iter().enumerate() {
        let p = t_true.transform_point(w);
        if p.z <= 1e-6 {
            continue;
        }
        let u = (p.x * k.fx / p.z + k.cx).round() as isize;
        let v = (p.y * k.fy / p.z + k.cy).round() as isize;
        if u < 0 || u >= W as isize || v < 0 || v >= H as isize {
            continue;
        }
        let idx = v as usize * W + u as usize;
        if td[idx] == 0.0 || p.z < td[idx] {
            td[idx] = p.z;
            tc[idx] = sc[i];
        }
    }
    // Forward splatting leaves holes (~8% of pixels at a 2 px shift), and a
    // hole reads as black - a photometric residual of ~127 grey against a
    // scene that never contained it, which drags the solver into a bogus
    // minimum. Real renders have no holes; fill them by neighbour dilation so
    // the test scene has none either.
    for _ in 0..3 {
        let (prev_d, prev_c) = (td.clone(), tc.clone());
        for y in 0..H {
            for x in 0..W {
                let idx = y * W + x;
                if td[idx] != 0.0 {
                    continue;
                }
                for (dy, dx) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let (ny, nx) = (y as isize + dy, x as isize + dx);
                    if ny < 0 || ny >= H as isize || nx < 0 || nx >= W as isize {
                        continue;
                    }
                    let nidx = ny as usize * W + nx as usize;
                    if prev_d[nidx] != 0.0 {
                        td[idx] = prev_d[nidx];
                        tc[idx] = prev_c[nidx];
                        break;
                    }
                }
            }
        }
    }
    (sd, td, sc, tc)
}

fn assert_recovers(name: &str, got: &Matrix4<f32>, t_true: &Matrix4<f32>) {
    let dt = (got[(0, 3)] - t_true[(0, 3)])
        .abs()
        .max((got[(1, 3)] - t_true[(1, 3)]).abs())
        .max((got[(2, 3)] - t_true[(2, 3)]).abs());
    assert!(
        dt < 1e-2,
        "{name}: translation off by {dt:.4} (got [{}, {}, {}])",
        got[(0, 3)],
        got[(1, 3)],
        got[(2, 3)]
    );
    let mut rot_err = 0.0f32;
    for i in 0..3 {
        for j in 0..3 {
            rot_err = rot_err.max((got[(i, j)] - t_true[(i, j)]).abs());
        }
    }
    assert!(rot_err < 1e-2, "{name}: rotation off by {rot_err:.4}");
}

#[test]
fn intensity_odometry_recovers_an_in_plane_translation() {
    let (dx, dy) = (0.03, 0.015);
    let (sd, td, sc, tc) = flat_pair(dx, dy);
    let k = intrinsics();
    let result = compute_rgbd_odometry(
        &sd,
        &td,
        Some(&sc),
        Some(&tc),
        &k,
        W,
        H,
        OdometryMethod::Intensity,
    )
    .expect("Intensity odometry must converge on a textured plane");

    let mut t_true = Matrix4::identity();
    t_true[(0, 3)] = dx;
    t_true[(1, 3)] = dy;
    assert_recovers("intensity", &result.transformation, &t_true);
}

#[test]
fn hybrid_odometry_recovers_a_pose_on_a_bumpy_scene() {
    let mut t_true = Matrix4::identity();
    t_true[(0, 3)] = 0.02;
    t_true[(1, 3)] = -0.01;
    t_true[(2, 3)] = 0.01;
    let (sd, td, sc, tc) = bumpy_pair(&t_true);
    let k = intrinsics();
    let result = compute_rgbd_odometry(
        &sd,
        &td,
        Some(&sc),
        Some(&tc),
        &k,
        W,
        H,
        OdometryMethod::Hybrid,
    )
    .expect("Hybrid odometry must converge when both residual kinds are present");

    assert_recovers("hybrid", &result.transformation, &t_true);
}

#[test]
fn point_to_plane_still_recovers_on_the_same_bumpy_scene() {
    // Control: the depth-only method works the same scene, so the hybrid
    // result is not the geometric rows carrying an absent photometric half.
    let mut t_true = Matrix4::identity();
    t_true[(0, 3)] = 0.02;
    t_true[(1, 3)] = -0.01;
    t_true[(2, 3)] = 0.01;
    let (sd, td, _sc, _tc) = bumpy_pair(&t_true);
    let k = intrinsics();
    let result =
        compute_rgbd_odometry(&sd, &td, None, None, &k, W, H, OdometryMethod::PointToPlane)
            .expect("PointToPlane must converge on the bumpy scene");
    assert_recovers("point_to_plane", &result.transformation, &t_true);
}

#[test]
fn missing_inputs_fail_rather_than_guess() {
    let (sd, td, sc, tc) = flat_pair(0.02, 0.0);
    let k = intrinsics();
    // Intensity without colours and Hybrid without colours are not those
    // problems: `None`, not a depth-only answer wearing their name.
    assert!(
        compute_rgbd_odometry(&sd, &td, None, None, &k, W, H, OdometryMethod::Intensity).is_none(),
        "Intensity without colour must fail"
    );
    assert!(
        compute_rgbd_odometry(&sd, &td, Some(&sc), None, &k, W, H, OdometryMethod::Hybrid)
            .is_none(),
        "Hybrid without both colours must fail"
    );
    let _ = tc;
}

/// Exact depth of a corner of a room with three balls, seen from `camera_to_world`.
fn room(k: &CameraIntrinsics, camera_to_world: &Isometry3<f32>) -> Vec<f32> {
    let balls = [
        ([-0.6, 0.3, 2.0], 0.35),
        ([0.5, 0.0, 1.7], 0.25),
        ([0.1, -0.6, 2.4], 0.3),
    ];
    let from = camera_to_world.translation.vector;
    let depth = |i: u32| {
        let (u, v) = ((i % k.width) as f32, (i / k.width) as f32);
        let ray = camera_to_world * Vector3::new((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0);
        // Back wall, floor and the wall on the right.
        let mut z = f32::INFINITY;
        for (axis, at) in [(2, 3.0), (1, 0.9), (0, 1.4)] {
            let t = (at - from[axis]) / ray[axis];
            z = if t > 0.0 { z.min(t) } else { z };
        }
        for (centre, radius) in balls {
            let c = Vector3::from(centre) - from;
            let (a, b) = (ray.norm_squared(), ray.dot(&c));
            let inside = b * b - a * (c.norm_squared() - radius * radius);
            if inside > 0.0 {
                z = z.min((b - inside.sqrt()) / a);
            }
        }
        z
    };
    (0..k.width * k.height).map(depth).collect()
}

/// The GPU solved the full resolution only, from the identity, while the CPU goes
/// from coarse to fine, so a motion of many pixels was lost on the GPU.
#[test]
fn the_gpu_follows_the_same_large_motion_as_the_cpu() {
    let registry = cv_runtime::device_registry::registry().unwrap();
    let Some(gpu) = registry.default_gpu() else {
        println!("Skipping GPU test (no adapter)");
        return;
    };
    let k = CameraIntrinsics::new(260.0, 260.0, 159.5, 119.5, 320, 240);
    let moved = Isometry3::new(
        Vector3::new(0.21, -0.07, 0.14),
        Vector3::new(0.028, -0.07, 0.042),
    );
    let (sd, td) = (room(&k, &moved), room(&k, &Isometry3::identity()));
    let error = |id| {
        let runner = RuntimeRunner::Sync(id);
        let method = OdometryMethod::PointToPlane;
        let result =
            compute_rgbd_odometry_ctx(&sd, &td, None, None, &k, 320, 240, method, &runner).unwrap();
        (result.transformation - moved.to_homogeneous()).norm()
    };
    let (cpu, gpu) = (error(registry.default_cpu().id()), error(gpu.id()));
    assert!(cpu < 0.15 && gpu < 1.1 * cpu, "{cpu} {gpu}");
}

/// Every point was matched with the surface at its pixel, however far behind it. On
/// real frames the parts that a moving camera uncovers threw the pose off by metres.
#[test]
fn what_the_motion_hides_does_not_pull_the_pose() {
    let k = CameraIntrinsics::new(260.0, 260.0, 159.5, 119.5, 320, 240);
    let moved = Isometry3::new(
        Vector3::new(0.10, -0.04, 0.05),
        Vector3::new(0.02, -0.04, 0.03),
    );
    let (sd, td) = (room(&k, &moved), room(&k, &Isometry3::identity()));
    let registry = cv_runtime::device_registry::registry().unwrap();
    let mut devices = vec![registry.default_cpu().id()];
    match registry.default_gpu() {
        Some(gpu) => devices.push(gpu.id()),
        None => println!("no GPU: only the CPU is tested"),
    }
    for id in devices {
        let runner = RuntimeRunner::Sync(id);
        let run = |max_distance| {
            let options = OdometryOptions {
                max_distance,
                ..Default::default()
            };
            let result = cv_3d::odometry::compute_rgbd_odometry_with(
                &sd, &td, None, None, &k, 320, 240, &options, &runner,
            )
            .unwrap();
            let error = (result.transformation - moved.to_homogeneous()).norm();
            (error, result.fitness)
        };
        let ((error, fitness), (unlimited, _)) = (run(0.07), run(f32::MAX.sqrt() / 16.0));
        println!("{id:?}: {error} {fitness}, without a limit {unlimited}");
        assert!(error < 0.005, "{error}");
        assert!(unlimited > 1.8 * error, "{unlimited} {error}");
        assert!((0.8..1.0).contains(&fitness), "{fitness}");
    }
}
