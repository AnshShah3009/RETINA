//! Sampling a mesh that has a vertex without a position.

use cv_core::TriangleMesh;
use nalgebra::Point3;

/// The area of a face with a NaN vertex is NaN, and one of them made the whole
/// mesh give no points.
#[test]
fn a_nan_vertex_only_removes_its_own_faces() {
    let mut mesh = TriangleMesh::new();
    mesh.vertices = vec![
        Point3::new(0.0, 0.0, 1.0),
        Point3::new(2.0, 0.0, 1.0),
        Point3::new(0.0, 2.0, 1.0),
        Point3::new(f32::NAN, 0.0, 0.0),
    ];
    mesh.faces = vec![[0, 1, 3], [0, 1, 2]];

    let points = mesh.sample_points(500).points;
    assert_eq!(points.len(), 500);
    for p in points {
        assert!(p.x >= 0.0 && p.y >= 0.0 && p.x + p.y <= 2.0 + 1e-6, "{p}");
        assert!((p.z - 1.0).abs() < 1e-6, "{p}");
    }
}
