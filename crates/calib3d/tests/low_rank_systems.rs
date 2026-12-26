//! Exact correspondences give systems without full rank, and for some of them
//! nalgebra 0.35 returns wrong singular values next to right singular vectors:
//! for one in twenty points seen by four cameras. These solvers decide or divide
//! by such values, and must neither refuse nor spoil an exact input.

use cv_calib3d::{
    RobotWorldHandEyeMethod, calibrate_robot_world_hand_eye, pnp::PnpSolver, solve_dlt_fundamental,
    solve_dlt_homography, triangulate_tracks, triangulation::Triangulator,
};
use cv_core::{CameraIntrinsics, Distortion, PinholeModel, Pose};
use nalgebra::{Matrix3, Matrix3x4, Point2, Rotation3, Vector3};

type Motion = (Matrix3<f64>, Vector3<f64>);

/// Numbers in -1..1.
struct Random(u64);

impl Random {
    fn number(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn vector(&mut self) -> Vector3<f64> {
        Vector3::from_fn(|_, _| self.number())
    }

    fn motion(&mut self, turn: f64) -> Motion {
        let rotation = Rotation3::new(self.vector() * turn).into_inner();
        (rotation, self.vector())
    }

    /// In front of every camera from `motion(0.4)`.
    fn scene_point(&mut self) -> Vector3<f64> {
        self.vector() + Vector3::z() * 6.0
    }
}

fn project((r, t): &Motion, x: &Vector3<f64>) -> [f64; 2] {
    let p = r * x + t;
    [p.x / p.z, p.y / p.z]
}

/// Runs `solve`, which says what is wrong, on `count` random cases.
fn check(count: usize, mut solve: impl FnMut(&mut Random) -> Result<(), String>) {
    let mut random = Random(88_172_645_463_325_252);
    let failures: Vec<String> = (0..count)
        .filter_map(|_| solve(&mut random).err())
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {count} failed, the first: {}",
        failures.len(),
        failures[0]
    );
}

fn at_most(limit: f64, error: f64) -> Result<(), String> {
    (error <= limit)
        .then_some(())
        .ok_or_else(|| format!("error {error:e}"))
}

#[test]
fn two_views_give_the_point() {
    check(100_000, |random| {
        let (a, b, x) = (random.motion(0.4), random.motion(0.4), random.scene_point());
        // Two cameras at nearly the same place do not fix the depth.
        if (a.0.transpose() * a.1 - b.0.transpose() * b.1).norm() < 0.2 {
            return Ok(());
        }
        let found = Triangulator::triangulate_points(
            &Pose::new(a.0, a.1),
            &Pose::new(b.0, b.1),
            &[project(&a, &x)],
            &[project(&b, &x)],
        )
        .remove(0)
        .map_err(|e| e.to_string())?;
        at_most(1e-9, (found - x).norm())
    });
}

/// Every point of the line through all cameras has the same pixels.
#[test]
fn a_point_in_line_with_every_camera_has_no_position() {
    check(20_000, |random| {
        let direction = (random.vector() * 0.3 + Vector3::z()).normalize();
        let cameras: Vec<Matrix3x4<f64>> = (0..4)
            .map(|i| {
                let (r, _) = random.motion(0.2);
                let t = -r * direction * (0.4 * i as f64);
                Matrix3x4::from_columns(&[r.column(0), r.column(1), r.column(2), t.column(0)])
            })
            .collect();
        let x = (direction * 6.0).push(1.0);
        let track = cameras.iter().enumerate().map(|(view, p)| {
            let y = p * x;
            (view, Point2::new(y.x / y.z, y.y / y.z))
        });
        match triangulate_tracks(&cameras, &[track.collect()])[0] {
            None => Ok(()),
            Some(p) => Err(format!("found {p}")),
        }
    });
}

#[test]
fn eight_points_give_the_pose() {
    let model = PinholeModel::new(
        CameraIntrinsics::new(800.0, 795.0, 320.0, 240.0, 640, 480),
        Distortion::none(),
    );
    check(20_000, |random| {
        let camera = random.motion(0.4);
        let points: Vec<_> = (0..8).map(|_| random.scene_point()).collect();
        let pixels: Vec<_> = points
            .iter()
            .map(|x| project(&camera, x))
            .map(|[u, v]| [800.0 * u + 320.0, 795.0 * v + 240.0])
            .collect();
        let pose = PnpSolver::estimate_epnp(&points, &pixels, &model).map_err(|e| e.to_string())?;
        let turn = pose.rotation.to_rotation_matrix().into_inner() - camera.0;
        at_most(1e-5, turn.norm().max((pose.translation - camera.1).norm()))
    });
}

#[test]
fn eight_points_give_the_fundamental_matrix() {
    check(20_000, |random| {
        let (a, b) = (random.motion(0.4), random.motion(0.4));
        let points: Vec<_> = (0..8).map(|_| random.scene_point()).collect();
        let [first, second] =
            [&a, &b].map(|m| points.iter().map(|x| project(m, x)).collect::<Vec<_>>());
        let f = solve_dlt_fundamental(&first, &second).ok_or("refused")?;
        let error = first.iter().zip(&second).map(|(p, q)| {
            let (p, q) = (Vector3::new(p[0], p[1], 1.0), Vector3::new(q[0], q[1], 1.0));
            q.dot(&(f * p)).abs() / f.norm()
        });
        at_most(1e-6, error.fold(0.0, f64::max))
    });
}

#[test]
fn four_points_give_the_homography_unless_three_are_in_line() {
    check(20_000, |random| {
        let h = Matrix3::identity() + Matrix3::from_fn(|_, _| 0.1 * random.number());
        let map = |p: &[f64; 2]| {
            let q = h * Vector3::new(p[0], p[1], 1.0);
            [q.x / q.z, q.y / q.z]
        };
        let near = |x: f64, y: f64, random: &mut Random| {
            [x + 0.3 * random.number(), y + 0.3 * random.number()]
        };
        let mut points = [
            near(-1.0, -1.0, random),
            near(1.0, -1.0, random),
            near(1.0, 1.0, random),
            near(-1.0, 1.0, random),
        ];
        let found = solve_dlt_homography(&points, &points.map(|p| map(&p))).ok_or("refused")?;
        at_most(1e-9, (found / found[(2, 2)] - h / h[(2, 2)]).norm())?;

        points[1] = [0, 1].map(|i| 0.4 * points[0][i] + 0.6 * points[2][i]);
        match solve_dlt_homography(&points, &points.map(|p| map(&p))) {
            None => Ok(()),
            Some(h) => Err(format!("three points in line gave {h}")),
        }
    });
}

#[test]
fn three_views_give_the_robot_base_and_the_camera() {
    let compose = |a: &Motion, b: &Motion| (a.0 * b.0, a.0 * b.1 + a.1);
    let inverse = |a: &Motion| (a.0.transpose(), -(a.0.transpose() * a.1));
    for method in [RobotWorldHandEyeMethod::Shah, RobotWorldHandEyeMethod::Li] {
        check(5_000, |random| {
            let (base2world, gripper2cam) = (random.motion(1.5), random.motion(1.5));
            // From A X = Z B, for turns about the three axes.
            let (cameras, grippers): (Vec<Motion>, Vec<Motion>) = (0..3)
                .map(|axis| {
                    let mut turn = random.vector() * 0.2;
                    turn[axis] += 0.8;
                    let gripper = (Rotation3::new(turn).into_inner(), random.vector());
                    let camera = compose(&compose(&gripper2cam, &gripper), &inverse(&base2world));
                    (camera, gripper)
                })
                .unzip();
            let (ra, ta): (Vec<_>, Vec<_>) = cameras.into_iter().unzip();
            let (rb, tb): (Vec<_>, Vec<_>) = grippers.into_iter().unzip();
            let (rx, tx, rz, tz) =
                calibrate_robot_world_hand_eye(&ra, &ta, &rb, &tb, method).ok_or("refused")?;
            let error = (rx - base2world.0).norm() + (tx - base2world.1).norm();
            let error = error + (rz - gripper2cam.0).norm() + (tz - gripper2cam.1).norm();
            at_most(1e-8, error)
        });
    }
}
