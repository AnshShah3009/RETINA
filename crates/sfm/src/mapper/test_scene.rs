//! A synthetic scene for the tests of the mapper.

use super::*;
use cv_core::Descriptor;

/// Cameras on an arc that all see the same points. Keypoint `i` of every view is point
/// `i`, and its descriptor is unlike all others.
pub(super) struct Scene {
    pub views: Vec<View>,
    pub points: Vec<Point3<f64>>,
    /// World-to-camera.
    pub poses: Vec<Pose>,
    pub k: CameraIntrinsics,
}

/// To compare poses bit by bit.
pub(super) fn matrices(poses: &[Pose]) -> Vec<nalgebra::Matrix4<f64>> {
    poses.iter().map(Pose::matrix).collect()
}

/// Bytes without any order to them.
fn noise(seed: usize) -> impl FnMut() -> u8 {
    let mut state = (seed as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 56) as u8
    }
}

impl Scene {
    pub(super) fn new(n: usize) -> Self {
        let mut byte = noise(7);
        let mut within = |low: f64, high: f64| low + (high - low) * f64::from(byte()) / 255.0;
        let points = (0..150)
            .map(|_| Point3::new(within(-1.0, 2.2), within(-1.0, 1.0), within(3.5, 6.5)))
            .collect();
        let poses = (0..n)
            .map(|i| {
                let i = i as f64;
                let turn = nalgebra::UnitQuaternion::from_euler_angles(0.01 * i, -0.02 * i, 0.0);
                Pose::from_quat_translation(turn, Vector3::new(0.2 * i, 0.03 * i, 0.0)).inverse()
            })
            .collect();
        Self::of(points, poses)
    }

    pub(super) fn of(points: Vec<Point3<f64>>, poses: Vec<Pose>) -> Self {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let descriptors: Vec<Vec<u8>> = (0..points.len())
            .map(|i| std::iter::repeat_with(noise(i)).take(32).collect())
            .collect();
        let views = poses
            .iter()
            .map(|pose| {
                let mut seen = Descriptors::new();
                for (point, bytes) in points.iter().zip(&descriptors) {
                    let at = k.project(&pose.transform_point(point));
                    seen.push(Descriptor::new(bytes.clone(), KeyPoint::new(at.x, at.y)));
                }
                View::from_descriptors(seen, 640, 480)
            })
            .collect();
        Self {
            views,
            points,
            poses,
            k,
        }
    }

    /// The true map of some of the views. Its tracks reach the others too.
    pub(super) fn map(&self, registered: &[usize]) -> Est {
        let track = |p| (0..self.views.len()).map(|view| (view, p)).collect();
        let mut est = Est::new(
            self.views.len(),
            (0..self.points.len()).map(track).collect(),
        );
        for &view in registered {
            est.add_camera(view, self.poses[view]);
        }
        est.points.clone_from(&self.points);
        est.point_tracks = (0..self.points.len()).collect();
        est.track_point = (0..self.points.len()).map(Some).collect();
        est.point_obs = (0..self.points.len())
            .map(|p| registered.iter().map(|&view| (view, p)).collect())
            .collect();
        est
    }

    /// The pair of two views, all of whose matches are right.
    pub(super) fn pair(&self, a: usize, b: usize) -> VerifiedPair {
        let mut pose = self.poses[b].compose(&self.poses[a].inverse());
        pose.translation.normalize_mut();
        let matches = self.points.len();
        VerifiedPair {
            a,
            b,
            inliers: (0..matches).map(|i| (i, i)).collect(),
            epipolar_rmse_px: 0.0,
            pose_b: Some(pose),
            other_poses_b: Vec::new(),
            model: PairModelDiagnostic {
                a,
                b,
                matches,
                fundamental_inliers: matches,
                homography_inliers: 0,
                rotation_inliers: 0,
                essential_score: 0.0,
                homography_score: 0.0,
                score_margin: 0.0,
                motion: TwoViewModel::General,
                planar: false,
            },
        }
    }

    /// A pair whose matches and motion are wrong.
    pub(super) fn wrong_pair(&self, a: usize, b: usize) -> VerifiedPair {
        let mut pair = self.pair(a, b);
        for (i, (_, second)) in pair.inliers.iter_mut().enumerate() {
            *second = (i + 17) % self.points.len();
        }
        let turn = nalgebra::UnitQuaternion::from_euler_angles(0.2, 0.3, -0.4);
        pair.pose_b = Some(Pose::from_quat_translation(turn, Vector3::y()));
        pair
    }

    /// How far a camera is from where it was in truth.
    pub(super) fn error(&self, est: &Est, view: usize) -> f64 {
        est.pose_of(view)
            .map_or(f64::INFINITY, |pose| self.distance(&pose, view))
    }

    pub(super) fn distance(&self, pose: &Pose, view: usize) -> f64 {
        (pose.inverse().translation - self.poses[view].inverse().translation).norm()
    }
}

/// A map as if it had been grown from the first two views.
pub(super) fn hypothesis(est: Est, settled: bool) -> Hypothesis {
    Hypothesis {
        outcomes: vec![None; est.cam_of_view.len()],
        est,
        ba_runs: 0,
        local_ba_runs: 0,
        loop_closures: 0,
        seed: SeedChoice {
            a: 0,
            b: 1,
            pose_b: Pose::identity(),
            score: 0.0,
        },
        explained: 0,
        settled,
    }
}
