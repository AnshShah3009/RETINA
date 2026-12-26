//! Mesh measures and samples are the same in every call.

use cv_core::mesh::TriangleMesh;
use nalgebra::Point3;

/// `n x n` vertices at z = 3 sin(x / 5).
fn waves(n: usize) -> TriangleMesh {
    let vertices = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32, (i / n) as f32);
            Point3::new(x, y, 3.0 * (x / 5.0).sin())
        })
        .collect();
    let faces = (0..n * (n - 1))
        .filter(|a| a % n != n - 1)
        .flat_map(|a| [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]])
        .collect();
    TriangleMesh::with_vertices_and_faces(vertices, faces)
}

/// An f32 sum, split as the threads came by, gave 8 values in 30 calls, up to
/// 1.6 off. Open3D 0.20 `get_surface_area`: 529850.475.
#[test]
fn surface_area_is_one_number() {
    let mesh = waves(700);
    let area = mesh.surface_area();
    assert!((area - 529_850.5).abs() < 0.1, "{area}");
    for _ in 0..30 {
        assert_eq!(mesh.surface_area(), area);
    }
}

#[test]
fn samples_are_repeatable_and_uniform_by_area() {
    let mesh = waves(200);
    let points = mesh.sample_points(40_000).points;
    assert_eq!(points, mesh.sample_points(40_000).points);
    assert_ne!(points, mesh.sample_points_seeded(40_000, 1).points);
    // The surface is as long in y everywhere, so y is uniform on 0..199, with
    // a standard error of the mean of 199 / sqrt(12 * 40000) = 0.29.
    let mean = points.iter().map(|p| p.y).sum::<f32>() / points.len() as f32;
    assert!((mean - 99.5).abs() < 1.2, "{mean}");
    for p in &points {
        assert!((p.z - 3.0 * (p.x / 5.0).sin()).abs() < 0.02, "{p:?}");
    }
}
