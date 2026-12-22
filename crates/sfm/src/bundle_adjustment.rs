//! Bundle adjustment of a reconstruction: every camera pose and landmark, with
//! the first camera held fixed. The solver is
//! [`cv_optimize::bundle_adjustment::BundleProblem`].

use cv_core::{CameraIntrinsics, Pose, Result};
use cv_optimize::bundle_adjustment::{BundleOptions, BundleProblem, BundleReport};
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{Point2, Point3};

#[derive(Clone)]
pub struct Landmark {
    pub position: Point3<f64>,
    pub observations: Vec<(usize, Point2<f64>)>,
    pub is_valid: bool,
}

impl Landmark {
    pub fn new(position: Point3<f64>) -> Self {
        Self {
            position,
            observations: Vec::new(),
            is_valid: true,
        }
    }

    pub fn add_observation(&mut self, cam_idx: usize, obs: Point2<f64>) {
        self.observations.push((cam_idx, obs));
    }
}

#[derive(Clone)]
pub struct SfMState {
    pub cameras: Vec<Pose>,
    pub landmarks: Vec<Landmark>,
    pub intrinsics: CameraIntrinsics,
}

impl SfMState {
    pub fn new(intrinsics: CameraIntrinsics) -> Self {
        Self {
            cameras: Vec::new(),
            landmarks: Vec::new(),
            intrinsics,
        }
    }

    pub fn add_camera(&mut self, pose: Pose) -> usize {
        let id = self.cameras.len();
        self.cameras.push(pose);
        id
    }

    pub fn add_landmark(
        &mut self,
        position: Point3<f64>,
        observations: Vec<(usize, Point2<f64>)>,
    ) -> usize {
        let id = self.landmarks.len();
        let mut landmark = Landmark::new(position);
        for (cam_idx, obs) in observations {
            landmark.add_observation(cam_idx, obs);
        }
        self.landmarks.push(landmark);
        id
    }

    pub fn total_reprojection_error(&self) -> f64 {
        let mut total_err = 0.0;
        let mut count = 0;

        for landmark in &self.landmarks {
            if !landmark.is_valid {
                continue;
            }

            for (cam_idx, obs) in &landmark.observations {
                if *cam_idx >= self.cameras.len() {
                    continue;
                }

                let cam = &self.cameras[*cam_idx];
                let pt_cam = cam.rotation * landmark.position + cam.translation;

                if pt_cam.z <= 0.0 {
                    total_err += 1e6;
                    // Count penalized observations toward the mean — dividing
                    // by valid-only counts made the metric grow without bound
                    // as more points fell behind the camera.
                    count += 1;
                    continue;
                }

                let projected = self.intrinsics.project(&pt_cam);
                let err = (projected.x - obs.x).powi(2) + (projected.y - obs.y).powi(2);
                total_err += err;
                count += 1;
            }
        }

        if count > 0 {
            total_err / count as f64
        } else {
            0.0
        }
    }

    fn compute_point_reprojection_error_index(&self, lm: &Landmark) -> f64 {
        let mut error = 0.0;
        let mut count = 0;

        for (cam_idx, obs) in &lm.observations {
            if *cam_idx >= self.cameras.len() {
                continue;
            }
            let cam = &self.cameras[*cam_idx];
            let pt_cam = cam.rotation * lm.position + cam.translation;

            // A landmark behind a camera that observed it is wrong by
            // definition. Skipping that observation scored such a landmark 0 -
            // never pruned - while `residuals()` kept fitting its mirrored
            // projection.
            if pt_cam.z <= 0.0 {
                return f64::INFINITY;
            }
            let proj = self.intrinsics.project(&pt_cam);
            error += (proj.x - obs.x).powi(2) + (proj.y - obs.y).powi(2);
            count += 1;
        }

        if count > 0 { error / count as f64 } else { 0.0 }
    }

    /// Mark as invalid every landmark whose RMS reprojection error over its
    /// observations exceeds `threshold_px` pixels (or that lies behind a
    /// camera observing it).
    ///
    /// The threshold used to be compared, undocumented, with the *mean squared*
    /// error, i.e. in px^2: `bundle_adjust`'s `remove_outliers(10.0)` pruned
    /// landmarks above sqrt(10) = 3.16 px, not 10 px. It is now in pixels, and
    /// `bundle_adjust` passes [`ROBUST_OUTLIER_RMS_PX`], the same 3.16 px.
    pub fn remove_outliers(&mut self, threshold_px: f64) {
        let threshold_sq = threshold_px * threshold_px;
        let outlier_indices: Vec<usize> = self
            .landmarks
            .iter()
            .enumerate()
            .filter(|(_, lm)| {
                let error = self.compute_point_reprojection_error_index(lm);
                error.is_nan() || error > threshold_sq
            })
            .map(|(i, _)| i)
            .collect();

        for idx in outlier_indices {
            self.landmarks[idx].is_valid = false;
        }
    }
}

/// RMS reprojection error, in pixels, above which [`bundle_adjust`]'s robust
/// pass ([`BundleAdjustmentConfig::robust_kernel`]) drops a landmark:
/// sqrt(10) px, the value the former px^2 threshold of 10 meant.
pub const ROBUST_OUTLIER_RMS_PX: f64 = 3.162_277_660_168_379_5;

#[derive(Debug, Clone)]
pub struct BundleAdjustmentConfig {
    /// Levenberg-Marquardt iterations, all rounds together.
    pub max_iterations: usize,
    /// Stop when a step lowers the cost by less than this fraction.
    pub convergence_threshold: f64,
    /// Drop landmarks that do not fit, see [`bundle_adjust`].
    pub robust_kernel: bool,
}

impl Default for BundleAdjustmentConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            convergence_threshold: 1e-6,
            robust_kernel: true,
        }
    }
}

/// Iterations of a round of [`bundle_adjust`] after which landmarks are dropped.
/// Wrong observations make convergence slow, so it is not waited for.
const DROPPING_ITERATIONS: usize = 5;

/// Levenberg-Marquardt bundle adjustment of every camera pose and landmark.
///
/// The first camera's pose (`state.cameras[0]`) is held fixed. The scale stays
/// free, and the damping keeps it near its start.
///
/// With `robust_kernel` the adjustment goes in rounds, after each of which the
/// landmarks above [`ROBUST_OUTLIER_RMS_PX`] are marked invalid. The first round
/// uses Huber's kernel, so that wrong observations bend the map less, the others
/// plain least squares. Once no landmark was dropped, the last round runs until
/// it converges.
///
/// Invalid landmarks, landmarks that are not finite, and observations by a
/// camera that does not exist or that has the landmark behind it take no part.
///
/// The report counts the iterations of all rounds; the rest of it describes the
/// last round.
///
/// # Errors
/// `InvalidInput` for a camera, an observation or intrinsics that are not
/// finite. The state is then unchanged.
pub fn bundle_adjust(
    state: &mut SfMState,
    config: &BundleAdjustmentConfig,
) -> Result<BundleReport> {
    let mut options = BundleOptions {
        max_iterations: config.max_iterations,
        cost_tolerance: config.convergence_threshold,
        ..BundleOptions::default()
    };
    if !config.robust_kernel {
        return solve_round(state, &options);
    }
    options.kernel = RobustKernel::Huber(ROBUST_OUTLIER_RMS_PX);
    let mut iterations = 0;
    let mut dropping = true;
    loop {
        let left = config.max_iterations - iterations;
        options.max_iterations = if dropping {
            left.min(DROPPING_ITERATIONS)
        } else {
            left
        };
        let mut report = solve_round(state, &options)?;
        iterations += report.iterations;
        report.iterations = iterations;
        let valid = |state: &SfMState| state.landmarks.iter().filter(|l| l.is_valid).count();
        let before = valid(state);
        state.remove_outliers(ROBUST_OUTLIER_RMS_PX);
        let dropped = valid(state) < before;
        let done = !dropping && !dropped;
        if done || iterations >= config.max_iterations {
            return Ok(report);
        }
        // The robust round goes before the first plain one in any case.
        dropping = dropped;
        options.kernel = RobustKernel::None;
    }
}

/// Adjust the valid landmarks and the cameras once.
fn solve_round(state: &mut SfMState, options: &BundleOptions) -> Result<BundleReport> {
    let mut problem = BundleProblem::new(state.intrinsics);
    for (i, pose) in state.cameras.iter().enumerate() {
        problem.add_camera(*pose, i == 0);
    }
    let mut landmarks = Vec::new();
    for (i, landmark) in state.landmarks.iter().enumerate() {
        if !landmark.is_valid || !landmark.position.iter().all(|v| v.is_finite()) {
            continue;
        }
        landmarks.push(i);
        let point = problem.add_point(landmark.position);
        for &(camera, pixel) in &landmark.observations {
            if camera < state.cameras.len() {
                problem.add_observation(camera, point, pixel);
            }
        }
    }
    let report = problem.solve(options)?;
    for (pose, camera) in state.cameras.iter_mut().zip(&problem.cameras) {
        *pose = camera.pose;
    }
    for (&i, point) in landmarks.iter().zip(&problem.points) {
        state.landmarks[i].position = *point;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::Pose;
    use nalgebra::{Matrix3, Vector3};

    fn create_test_intrinsics() -> CameraIntrinsics {
        CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            width: 640,
            height: 480,
        }
    }

    fn create_test_pose(translation: Vector3<f64>) -> Pose {
        Pose::new(Matrix3::identity(), translation)
    }

    #[test]
    fn test_sfm_state_creation() {
        let intrinsics = create_test_intrinsics();
        let state = SfMState::new(intrinsics);

        assert_eq!(state.cameras.len(), 0);
        assert_eq!(state.landmarks.len(), 0);
    }

    #[test]
    fn test_add_camera() {
        let intrinsics = create_test_intrinsics();
        let mut state = SfMState::new(intrinsics);

        let pose = create_test_pose(Vector3::zeros());
        let id1 = state.add_camera(pose);
        assert_eq!(id1, 0);
        assert_eq!(state.cameras.len(), 1);

        let pose2 = create_test_pose(Vector3::new(1.0, 0.0, 0.0));
        let id2 = state.add_camera(pose2);
        assert_eq!(id2, 1);
        assert_eq!(state.cameras.len(), 2);
    }

    #[test]
    fn test_landmark_creation() {
        let pos = Point3::new(0.0, 0.0, 5.0);
        let landmark = Landmark::new(pos);

        assert_eq!(landmark.position, pos);
        assert_eq!(landmark.observations.len(), 0);
        assert!(landmark.is_valid);
    }

    #[test]
    fn test_add_landmark() {
        let intrinsics = create_test_intrinsics();
        let mut state = SfMState::new(intrinsics);

        let observations = vec![(0, Point2::new(320.0, 240.0))];
        let id = state.add_landmark(Point3::new(0.0, 0.0, 5.0), observations);

        assert_eq!(id, 0);
        assert_eq!(state.landmarks.len(), 1);
        assert_eq!(state.landmarks[0].observations.len(), 1);
    }

    #[test]
    fn test_landmark_add_observation() {
        let mut landmark = Landmark::new(Point3::new(0.0, 0.0, 5.0));

        landmark.add_observation(0, Point2::new(320.0, 240.0));
        assert_eq!(landmark.observations.len(), 1);

        landmark.add_observation(1, Point2::new(300.0, 250.0));
        assert_eq!(landmark.observations.len(), 2);
    }

    #[test]
    fn test_total_reprojection_error_empty() {
        let intrinsics = create_test_intrinsics();
        let state = SfMState::new(intrinsics);

        let error = state.total_reprojection_error();
        assert_eq!(error, 0.0);
    }

    #[test]
    fn test_total_reprojection_error_perfect_projection() {
        let intrinsics = create_test_intrinsics();
        let mut state = SfMState::new(intrinsics);

        // Add camera at origin
        let pose = create_test_pose(Vector3::zeros());
        state.add_camera(pose);

        // Add 3D point in front of camera
        let point_3d = Point3::new(0.0, 0.0, 5.0);
        // Project it to expected 2D location (center of image for point at origin)
        let obs_2d = Point2::new(320.0, 240.0); // Principal point
        let obs = vec![(0, obs_2d)];

        state.add_landmark(point_3d, obs);

        let error = state.total_reprojection_error();
        // Error should be very small for perfectly projected point
        assert!(error < 1.0);
    }

    #[test]
    fn test_total_reprojection_error_with_offset() {
        let intrinsics = create_test_intrinsics();
        let mut state = SfMState::new(intrinsics);

        let pose = create_test_pose(Vector3::zeros());
        state.add_camera(pose);

        let point_3d = Point3::new(0.0, 0.0, 5.0);
        // Observation with intentional offset
        let obs_2d = Point2::new(330.0, 240.0); // 10 pixels off
        let obs = vec![(0, obs_2d)];

        state.add_landmark(point_3d, obs);

        let error = state.total_reprojection_error();
        // Error should reflect the 10-pixel offset
        assert!(error > 0.0);
    }

    #[test]
    fn test_remove_outliers() {
        let intrinsics = create_test_intrinsics();
        let mut state = SfMState::new(intrinsics);

        let pose = create_test_pose(Vector3::zeros());
        state.add_camera(pose);

        // Add landmark with perfect observation
        let point_3d = Point3::new(0.0, 0.0, 5.0);
        let obs_good = vec![(0, Point2::new(320.0, 240.0))];
        state.add_landmark(point_3d, obs_good);

        // Add landmark with bad observation (large error)
        let point_3d_bad = Point3::new(10.0, 10.0, 5.0);
        let obs_bad = vec![(0, Point2::new(100.0, 100.0))];
        state.add_landmark(point_3d_bad, obs_bad);

        assert_eq!(state.landmarks.len(), 2);
        assert!(state.landmarks[0].is_valid);
        assert!(state.landmarks[1].is_valid);

        // Remove outliers with low threshold
        state.remove_outliers(1.0);

        // Good landmark should still be valid, bad one should be invalid
        assert!(state.landmarks[0].is_valid);
        assert!(!state.landmarks[1].is_valid);
    }

    /// A landmark behind the camera that observed it is an outlier; it used
    /// to score 0 (its only observation was skipped) and survive pruning.
    #[test]
    fn landmark_behind_its_camera_is_pruned() {
        let mut state = SfMState::new(create_test_intrinsics());
        state.add_camera(create_test_pose(Vector3::zeros()));
        state.add_landmark(
            Point3::new(0.0, 0.0, 5.0),
            vec![(0, Point2::new(320.0, 240.0))],
        );
        state.add_landmark(
            Point3::new(0.0, 0.0, -5.0),
            vec![(0, Point2::new(320.0, 240.0))],
        );
        state.remove_outliers(1.0);
        assert!(state.landmarks[0].is_valid);
        assert!(
            !state.landmarks[1].is_valid,
            "behind-camera landmark survived"
        );
    }

    #[test]
    fn test_bundle_adjust_reduces_error() {
        let intrinsics = create_test_intrinsics();
        let mut state = SfMState::new(intrinsics);

        // Camera 0: at origin, looking down +Z
        let cam0 = create_test_pose(Vector3::new(0.0, 0.0, 0.0));
        state.add_camera(cam0);

        // Camera 1: translated 0.5 to the right
        let cam1 = create_test_pose(Vector3::new(0.5, 0.0, 0.0));
        state.add_camera(cam1);

        // 4 3D points in front of both cameras (at z=5)
        let points_3d = [
            Point3::new(-0.5, -0.5, 5.0),
            Point3::new(0.5, -0.5, 5.0),
            Point3::new(-0.5, 0.5, 5.0),
            Point3::new(0.5, 0.5, 5.0),
        ];

        // Compute ground-truth observations by projecting with the true poses
        for &pt in &points_3d {
            let mut observations = Vec::new();
            for (cam_idx, cam) in state.cameras.iter().enumerate() {
                let pt_cam = cam.rotation * pt + cam.translation;
                let proj = intrinsics.project(&pt_cam);
                observations.push((cam_idx, proj));
            }
            // Add landmarks with noisy positions (perturbed by 0.3 in each axis)
            let noisy_pos = Point3::new(pt.x + 0.3, pt.y - 0.2, pt.z + 0.1);
            state.add_landmark(noisy_pos, observations);
        }

        let initial_error = state.total_reprojection_error();
        assert!(
            initial_error > 0.0,
            "Initial error should be non-zero due to noisy landmarks"
        );

        let config = BundleAdjustmentConfig {
            max_iterations: 50,
            convergence_threshold: 1e-8,
            robust_kernel: false,
        };
        bundle_adjust(&mut state, &config).unwrap();

        let final_error = state.total_reprojection_error();
        assert!(
            final_error < initial_error,
            "Bundle adjustment should reduce reprojection error: initial={}, final={}",
            initial_error,
            final_error
        );
    }
}
