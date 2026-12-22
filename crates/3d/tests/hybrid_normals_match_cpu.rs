//! `compute_normals_hybrid` (and `compute_normals` whenever a GPU is attached)
//! feeds covariances from the same 27-voxel neighbour search as
//! `compute_normals_cpu`. The search is only exact where the k-th neighbour
//! lies within a voxel; the CPU path falls back to a KD-tree elsewhere, the
//! covariance path did not, so the answer depended on which path ran.

use cv_3d::gpu::point_cloud::{
    compute_normals, compute_normals_cpu, compute_normals_ctx, compute_normals_hybrid,
};
use nalgebra::{Point3, Vector3};

/// A dense 100x100 floor at z = 0 with a sparse 5x5 wall at x = 3 beside it.
fn floor_and_sparse_wall() -> (Vec<Point3<f32>>, usize) {
    let mut points = Vec::new();
    for i in 0..100 {
        for j in 0..100 {
            points.push(Point3::new(i as f32 * 0.01, j as f32 * 0.01, 0.0));
        }
    }
    let wall_start = points.len();
    for i in 0..5 {
        for j in 0..5 {
            points.push(Point3::new(3.0, i as f32 * 0.2, 1.0 + j as f32 * 0.2));
        }
    }
    (points, wall_start)
}

#[test]
fn sparse_wall_gets_its_own_normal_on_every_path() {
    let (points, wall_start) = floor_and_sparse_wall();
    // Waits for the GPU, if there is one; `compute_normals` takes the CPU path
    // until it is ready, so its answer changed part-way through a program.
    let (runner, _) = cv_runtime::best_runner_gpu_wait().expect("a CPU runner always exists");
    for (name, normals) in [
        ("hybrid", compute_normals_hybrid(&points, 8)),
        ("best runner", compute_normals_ctx(&points, 8, &runner)),
        ("auto", compute_normals(&points, 8)),
    ] {
        let wrong = normals[wall_start..]
            .iter()
            .filter(|n| n.x.abs() < 0.99)
            .count();
        assert_eq!(wrong, 0, "{name}: {wrong} of 25 wall normals are not +-x");
        assert!(normals[..wall_start].iter().all(|n| n.z.abs() > 0.99));
    }
}

/// A gently curved patch, so every normal is different.
fn patch() -> Vec<Point3<f32>> {
    let mut pts = Vec::new();
    for i in 0..20 {
        for j in 0..20 {
            let (x, y) = (i as f32 * 0.1 - 0.05, j as f32 * 0.1 - 0.05);
            pts.push(Point3::new(x, y, 0.2 * x * x - 0.1 * y * y));
        }
    }
    pts
}

/// A point without a position joins no neighbourhood, as in
/// `estimate_normals_knn`. NaN used to land in voxel (0, 0, 0) beside real
/// points, and an infinite coordinate stretched the voxel size to the cloud.
#[test]
fn a_non_finite_point_changes_no_other_normal() {
    let clean = patch();
    for (name, run) in [
        (
            "cpu",
            (|p: &[Point3<f32>]| compute_normals_cpu(p, 8, 0.0)) as fn(&[Point3<f32>]) -> _,
        ),
        ("hybrid", |p: &[Point3<f32>]| compute_normals_hybrid(p, 8)),
    ] {
        let want: Vec<Vector3<f32>> = run(&clean);
        assert!(want.iter().all(|n| n.z.abs() > 0.7));
        for bad in [
            Point3::new(f32::NAN, 0.0, 0.0),
            Point3::new(f32::NAN, f32::NAN, f32::NAN),
            Point3::new(0.5, f32::INFINITY, 0.0),
            Point3::new(f32::NEG_INFINITY, 0.0, 0.0),
        ] {
            let mut pts = clean.clone();
            pts.push(bad);
            let got: Vec<Vector3<f32>> = run(&pts);
            assert_eq!(got.len(), pts.len());
            assert_eq!(got[clean.len()], Vector3::z(), "{name} {bad:?}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    g.dot(w).abs() > 0.9999,
                    "{name}: {bad:?} changed normal {i}: {g:?} vs {w:?}"
                );
            }
        }
    }
}

/// The path taken with a GPU attached did not clamp `k`, unlike the others:
/// `k = 0` underflowed. (Without a GPU this runs the CPU path.)
#[test]
fn a_zero_neighbour_count_does_not_panic() {
    let pts = patch();
    let (runner, _) = cv_runtime::best_runner_gpu_wait().expect("a CPU runner always exists");
    assert_eq!(compute_normals_ctx(&pts, 0, &runner).len(), pts.len());
}
