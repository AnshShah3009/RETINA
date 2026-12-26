#![forbid(unsafe_code)]
pub type CalibError = cv_core::Error;
pub type Result<T> = cv_core::Result<T>;

// Module declarations
pub mod distortion;
// The fisheye entry points were public in `distortion` but not re-exported, so no
// caller outside this crate could name them - including `fisheye_init_undistort_rectify_map`,
// which is the version of the map builder that got the singular-intrinsics check
// right in the first place.
pub use distortion::{
    fisheye_init_undistort_rectify_map, fisheye_undistort_points, init_undistort_rectify_map,
    undistort_features, undistort_image, undistort_points,
};

mod lens;
pub use lens::Lens;

/// Camera matrices for undistorted images.
pub mod new_camera;
pub use new_camera::{
    default_new_camera_matrix, fisheye_new_camera_matrix, get_optimal_new_camera_matrix,
};

// The single normalised-DLT / Hartley-normalisation implementation, shared with
// `cv-features`' RANSAC estimators.
pub mod dlt;
pub use dlt::{enforce_rank2, hartley_normalize, solve_dlt_fundamental, solve_dlt_homography};

pub mod project;
pub use project::{
    ProjectPointsOptions, ProjectPointsResult, project_points, project_points_with_distortion,
    project_points_with_jacobian,
};

mod chessboard;
pub mod pattern;
pub use pattern::{SubpixCriteria, corner_subpix, corner_subpix_with, find_chessboard_corners};

/// RANSAC estimation of homographies and fundamental matrices from feature
/// matches, and match filtering by inliers.
pub mod ransac;
pub use ransac::{
    MatchPair, RansacConfig, RansacMatcher, RansacResult, estimate_fundamental,
    estimate_homography, filter_matches_by_inliers,
};

/// USAC/NAPSAC/MAGSAC: enhanced RANSAC sampling and scoring strategies.
pub mod usac;
pub use usac::*;

mod robust_fit;
pub use robust_fit::UsacOptions;

/// Homography, fundamental and essential matrix and pose with a choice of
/// sampling, scoring and local optimisation.
pub mod usac_models;
pub use usac_models::{
    find_essential_mat_usac, find_fundamental_mat_usac, find_homography_usac, solve_pnp_usac,
};

/// Robust 2-D and 3-D affine and similarity transforms.
pub mod affine;
pub use affine::{
    estimate_affine_2d, estimate_affine_3d, estimate_affine_partial_2d, estimate_similarity_3d,
    fit_similarity_3d,
};

mod p3p;
pub mod pnp;
pub use pnp::{
    solve_pnp_dlt, solve_pnp_lens, solve_pnp_ransac, solve_pnp_ransac_lens, solve_pnp_refine,
    solve_pnp_refine_lens,
};

/// Both poses of a flat target.
pub mod ippe;
pub use ippe::{PlanarPose, solve_pnp_ippe};

pub mod essential_fundamental;
pub use essential_fundamental::{
    essential_from_extrinsics, find_essential_mat, find_essential_mat_ransac, find_fundamental_mat,
    find_fundamental_mat_ransac, fundamental_from_essential,
};

/// Epipolar lines and distances, corrected matches, and the parts of a
/// projection matrix.
pub mod epipolar;
pub use epipolar::{correct_matches, decompose_projection, epipolar_lines, sampson_distances};

/// Which motion model explains a calibrated image pair, and its relative pose.
pub mod two_view;
pub use two_view::{
    HomographyMotion, TwoViewConfig, TwoViewGeometry, TwoViewModel, decompose_homography,
    estimate_two_view_geometry, visible_homography_motions,
};

/// Whether a pair of images has a calibrated, uncalibrated, planar or no geometry.
pub mod image_pair;
pub use image_pair::{ImagePair, ImagePairClass, classify_image_pair};

pub mod rig;
pub use rig::{
    MountedCamera, PosePrior, PoseRefineOptions, RefinedPose, estimate_rig_motion_usac,
    refine_rig_pose, solve_pnp_refine_prior, solve_rig_p3p, solve_rig_p4p_scale,
    solve_rig_pnp_scale_usac, solve_rig_pnp_usac,
};

pub mod triangulation;
pub use triangulation::{recover_pose_from_essential, triangulate_points};

/// Points from more than two views.
pub mod tracks;
pub use tracks::{Sighting, triangulate_tracks};

pub mod calibration;
mod calibration_solver;
pub use calibration::{
    CalibrationFileReport, CameraCalibrationOptions, CameraCalibrationResult,
    ExtendedCalibrationOptions, FisheyeCalibrationOptions, calibrate_camera_extended,
    calibrate_camera_fisheye, calibrate_camera_from_chessboard_files,
    calibrate_camera_from_chessboard_files_with_options, calibrate_camera_from_chessboard_images,
    calibrate_camera_from_chessboard_images_with_options, calibrate_camera_planar,
    calibrate_camera_planar_with_options, generate_chessboard_object_points,
    refine_camera_calibration_iterative,
};

/// Calibration of several cameras that are fixed to each other.
pub mod multi_camera;
pub use multi_camera::{
    CalibratedCamera, CameraUncertainty, RigCalibration, RigCamera, calibrate_cameras,
};

pub mod essential;
pub mod fundamental;
pub mod homography;
pub mod multiview;
pub use multiview::{
    EssentialSolver, FundamentalSolver, HomographySolver, PnpSolver, Triangulator,
};

pub mod stereo;
pub use stereo::{
    StereoCalibrationFileReport, StereoCalibrationResult, StereoRectification,
    StereoRectifyMatrices, StereoRectifyOptions, stereo_calibrate_extended,
    stereo_calibrate_from_chessboard_files, stereo_calibrate_from_chessboard_files_with_options,
    stereo_calibrate_from_chessboard_images, stereo_calibrate_from_chessboard_images_with_options,
    stereo_calibrate_lens, stereo_calibrate_planar, stereo_calibrate_planar_with_options,
    stereo_rectify, stereo_rectify_fisheye, stereo_rectify_matrices,
};

pub mod stereo_matching;
pub use stereo_matching::*;

pub mod hand_eye;
pub use hand_eye::{
    HandEyeMethod, RobotWorldHandEyeMethod, calibrate_hand_eye, calibrate_robot_world_hand_eye,
};
