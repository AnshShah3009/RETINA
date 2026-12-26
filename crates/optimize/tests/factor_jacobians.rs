//! The analytic Jacobians of the ready-made factors against central differences.

use cv_optimize::factor_graph::{Factor, Key, NoiseModel, Values, Variable, numerical_jacobians};
use cv_optimize::factors::{
    BearingFactor, BetweenFactor, PriorFactor, ProjectionFactor, RangeFactor,
};
use nalgebra::{DVector, Isometry3, Point3, Vector2, Vector3};

fn check(factor: &dyn Factor, first: &Variable, second: &Variable) {
    let mut values = Values::new();
    values.insert(Key(0), first.clone());
    values.insert(Key(1), second.clone());
    let analytic = factor.jacobians(&values).expect("has analytic Jacobians");
    let numerical = numerical_jacobians(factor, &values);
    assert_eq!(analytic.len(), numerical.len());
    for (a, n) in analytic.iter().zip(&numerical) {
        assert_eq!(a.shape(), n.shape());
        let scale = n.amax().max(1.0);
        let off = (a - n).amax() / scale;
        assert!(
            off < 1e-7,
            "off by {off:e} at {first:?}, {second:?}:\n{a}{n}"
        );
    }
}

fn poses() -> Vec<Isometry3<f64>> {
    let pose = |t: [f64; 3], r: [f64; 3]| Isometry3::new(Vector3::from(t), Vector3::from(r));
    vec![
        Isometry3::identity(),
        pose([1.0, -2.0, 0.5], [0.4, -0.3, 0.2]),
        pose([-3.0, 0.7, 4.0], [1.0, 2.0, -1.5]),
        // Almost half a turn.
        pose([0.2, 0.1, -0.4], [0.0, 3.1, 0.1]),
        pose([0.2, 0.1, -0.4], [1e-6, 0.0, -1e-6]),
    ]
}

fn unit(n: usize) -> NoiseModel {
    NoiseModel::Unit(n)
}

#[test]
fn prior_and_between_of_poses() {
    // At half a turn the rotation vector jumps to the other side.
    let limit = std::f64::consts::PI - 1e-3;
    for a in poses() {
        for b in poses() {
            for z in poses() {
                let relative = (z.inverse() * a.inverse() * b).rotation.angle();
                let own = (z.inverse() * a).rotation.angle();
                let [a, b, z] = [a, b, z].map(Variable::Pose3);
                if own < limit {
                    check(&PriorFactor::new(Key(0), z.clone(), unit(6)), &a, &b);
                }
                if relative < limit {
                    check(&BetweenFactor::new(Key(0), Key(1), z, unit(6)), &a, &b);
                }
            }
        }
    }
}

#[test]
fn prior_and_between_of_other_variables() {
    let triples = [
        [
            Variable::Pose2(Vector3::new(1.0, 2.0, 0.7)),
            Variable::Pose2(Vector3::new(-2.0, 0.3, -2.9)),
            Variable::Pose2(Vector3::new(0.1, 0.2, 2.5)),
        ],
        [
            Variable::Point2([1.0, 2.0]),
            Variable::Point2([-1.0, 0.5]),
            Variable::Point2([0.3, 0.1]),
        ],
        [
            Variable::Point3(Point3::new(1.0, 2.0, 3.0)),
            Variable::Point3(Point3::new(-1.0, 0.5, 2.0)),
            Variable::Point3(Point3::new(0.3, 0.1, 0.2)),
        ],
        [1.0, -2.0, 0.4].map(Variable::Scalar),
        [1.0, -2.0, 0.4].map(|v| Variable::Vector(DVector::from_element(5, v))),
    ];
    for [a, b, z] in triples {
        let dim = z.dim();
        check(&PriorFactor::new(Key(0), z.clone(), unit(dim)), &a, &b);
        check(&BetweenFactor::new(Key(0), Key(1), z, unit(dim)), &a, &b);
    }
}

#[test]
fn range_between_all_kinds_of_positions() {
    let mut positions: Vec<Variable> = poses().into_iter().map(Variable::Pose3).collect();
    positions.push(Variable::Pose2(Vector3::new(5.0, 2.0, 0.7)));
    positions.push(Variable::Point2([-4.0, 2.0]));
    positions.push(Variable::Point3(Point3::new(1.0, 7.0, 3.0)));
    let factor = RangeFactor::new(Key(0), Key(1), 1.0, unit(1));
    for (i, a) in positions.iter().enumerate() {
        for (j, b) in positions.iter().enumerate() {
            // The last two poses are at one place.
            if i != j && (i.min(j), i.max(j)) != (3, 4) {
                check(&factor, a, b);
            }
        }
    }
}

#[test]
fn bearing_and_projection() {
    let bearing = BearingFactor::new(Key(0), Key(1), Vector2::new(3.0, -0.2), unit(2));
    let pixel = Vector2::new(300.0, 200.0);
    let projection =
        ProjectionFactor::new(Key(0), Key(1), pixel, 500.0, 480.0, 320.0, 240.0, unit(2));
    for pose in poses() {
        for local in [[1.0, 2.0, 4.0], [-1.0, -0.2, 3.0], [0.5, 0.0, -2.0]] {
            let point = Variable::Point3(pose * Point3::from(local));
            check(&bearing, &Variable::Pose3(pose), &point);
            check(&projection, &Variable::Pose3(pose), &point);
        }
    }
}

/// The heading was brought into range by subtracting turns one by one, which never ends
/// when a turn is less than the spacing of the numbers.
#[test]
fn a_huge_heading_is_wrapped_at_once() {
    let pose = |heading| Variable::Pose2(Vector3::new(0.0, 0.0, heading));
    let factor = BetweenFactor::new(Key(0), Key(1), pose(0.25), unit(3));
    for (heading, expected) in [
        (1e17, None),
        (f64::INFINITY, None),
        (0.25 + 63.0, Some(63.0)),
    ] {
        let mut values = Values::new();
        values.insert(Key(0), pose(0.0));
        values.insert(Key(1), pose(heading));
        let error = factor.error(&values)[2];
        assert!(error.is_nan() || error.abs() <= std::f64::consts::PI);
        if let Some(expected) = expected {
            let expected: f64 = expected;
            assert!((error - expected.sin().atan2(expected.cos())).abs() < 1e-12);
        }
    }
}
