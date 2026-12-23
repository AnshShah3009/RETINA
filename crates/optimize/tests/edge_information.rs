#![forbid(unsafe_code)]
//! What the information of a similarity edge refers to: a small motion of the
//! node `to` in its own frame, with lengths in the units of that node. The edge
//! must then cost what the points behind it cost in pixels.

use cv_optimize::pose_graph::SimilarityGraph;
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{
    Isometry3, Matrix2x3, Matrix2x6, Matrix6, SMatrix, Similarity3, Translation3, UnitQuaternion,
    Vector2, Vector3,
};

const F: f64 = 500.0;

/// Points in the frame of the camera `to`, in the units of `from`.
fn points() -> Vec<Vector3<f64>> {
    (0..40)
        .map(|i| {
            let i = f64::from(i);
            Vector3::new((1.7 * i).sin(), 0.8 * (2.9 * i).cos(), 1.0) * (2.5 + (4.1 * i).sin())
        })
        .collect()
}

/// `J' J` of the pixels by a motion (translation, rotation) of the camera in its
/// own frame, in the units of the points.
fn of_points() -> Matrix6<f64> {
    points()
        .iter()
        .map(|p| {
            let by_point = Matrix2x3::new(1.0, 0.0, -p.x / p.z, 0.0, 1.0, -p.y / p.z) * (F / p.z);
            let mut j = Matrix2x6::zeros();
            j.fixed_columns_mut::<3>(0).copy_from(&-by_point);
            j.fixed_columns_mut::<3>(3)
                .copy_from(&(by_point * p.cross_matrix()));
            j.transpose() * j
        })
        .sum()
}

#[test]
fn an_edge_costs_what_its_points_cost_in_pixels() {
    let turn = |x, y, z| UnitQuaternion::from_scaled_axis(Vector3::new(x, y, z));
    let from =
        Similarity3::from_parts(Translation3::new(3.0, -1.0, 2.0), turn(0.3, 1.2, -0.4), 1.7);
    // One unit of `to` is this long in `from`: the drift of a monocular map.
    for scale in [1.0, 0.5, 2.0] {
        let measured = Similarity3::from_parts(
            Translation3::new(0.8, 0.1, -0.3),
            turn(-0.2, 0.7, 0.1),
            scale,
        );
        // Lengths of `to` into lengths of `from`.
        let mut units = Matrix6::identity();
        for i in 0..3 {
            units[(i, i)] = scale;
        }
        let mut information = SMatrix::<f64, 7, 7>::zeros();
        information
            .fixed_view_mut::<6, 6>(0, 0)
            .copy_from(&(units * of_points() * units));
        for (d, w) in [
            (Vector3::new(1e-4, 0.0, 0.0), Vector3::zeros()),
            (Vector3::new(0.0, 0.0, 2e-4), Vector3::zeros()),
            (Vector3::zeros(), Vector3::new(1e-4, -2e-4, 1e-4)),
            (
                Vector3::new(2e-4, -1e-4, 1e-4),
                Vector3::new(0.0, 1e-4, -1e-4),
            ),
        ] {
            let q = UnitQuaternion::from_scaled_axis(w);
            let step = Similarity3::from_parts(Translation3::from(d), q, 1.0);
            let mut graph = SimilarityGraph::new();
            graph.add_node(0, from);
            graph.add_node(1, from * measured * step);
            graph.add_edge(0, 1, measured, information, RobustKernel::None);
            let cost = graph.optimize(0).unwrap();

            // The same motion of the camera, which has no scale.
            let motion = Isometry3::from_parts(Translation3::from(d * scale), q);
            let pixel = |p: &Vector3<f64>| Vector2::new(F * p.x / p.z, F * p.y / p.z);
            let pixels: f64 = points()
                .iter()
                .map(|p| {
                    let moved = motion.inverse_transform_point(&(*p).into()).coords;
                    (pixel(&moved) - pixel(p)).norm_squared()
                })
                .sum();
            assert!(
                (cost - pixels).abs() < 2e-3 * pixels,
                "scale {scale}, step {d:?} {w:?}: {cost} against {pixels}"
            );
        }
    }
}
