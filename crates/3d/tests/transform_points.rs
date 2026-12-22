//! `point_cloud::transform` splits large clouds over threads. The points must
//! come back in order and bit-identical to transforming them one by one.

use cv_3d::gpu::point_cloud::transform;
use nalgebra::{Matrix4, Point3, Rotation3, Vector3};

#[test]
fn a_large_cloud_is_transformed_in_order() {
    let pose = Matrix4::new_translation(&Vector3::new(1.0, -2.0, 3.0))
        * Rotation3::from_euler_angles(0.1f32, 0.2, 0.3).to_homogeneous();
    for n in [0, 1, 100_003] {
        let points: Vec<Point3<f32>> = (0..n)
            .map(|i| Point3::new(i as f32 * 1e-3, (i % 1000) as f32 * 0.01, 1.0))
            .collect();
        let one_by_one: Vec<_> = points.iter().map(|p| pose.transform_point(p)).collect();
        assert!(transform(&points, &pose) == one_by_one, "{n} points");
    }
}
