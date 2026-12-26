#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Object and marker detection, after OpenCV's `objdetect` module.
//!
//! - **ArUco** markers: dictionaries, detection (OpenCV's `detectMarkers`
//!   pipeline), drawing and pose estimation
//! - **Marker boards and maps** (`boards`): poses from one or several cameras,
//!   and the places of all markers measured from many images
//! - **ChArUco** boards: interpolated chessboard corners and board pose
//! - **AprilTag** and image-based board helpers (`markers`)
//! - **QR codes** (`qr`) and one-dimensional **barcodes** (`barcode`)
//! - **HOG** descriptors and **Haar cascades** (Viola-Jones)
//!
//! These lived in `cv-features` before; they moved here because marker pose
//! needs `cv-calib3d`, and feature detection should not.

/// ArUco marker detection, generation, and pose estimation (tensor-based API)
pub mod aruco;
/// OpenCV's predefined ArUco dictionaries as packed bytes
pub mod aruco_tables;
/// One-dimensional barcodes: EAN, UPC-A, Code 128, Code 39
pub mod barcode;
/// Poses of markers and boards for one or several cameras, and marker maps
pub mod boards;
/// ChArUco board detection — fiducial marker board with chessboard corners
pub mod charuco;
/// Haar cascade classifier for object detection (Viola-Jones)
pub mod haar_cascade;
/// Histogram of Oriented Gradients (HOG) feature extraction
pub mod hog;
/// The pose of a square marker through any lens
pub mod marker_pose;
/// Marker detection and tracking
pub mod markers;
/// QR codes (ISO/IEC 18004)
pub mod qr;

pub use charuco::*;
pub use haar_cascade::*;
pub use hog::*;
pub use markers::*;

// `charuco` and `markers` both define a `CharucoBoard`. The crate-root name is
// the tensor-API board that `CharucoDetector::new` takes; the image-API board
// from `create_charuco_board` stays reachable as `markers::CharucoBoard`.
pub use charuco::CharucoBoard;

pub use cv_core::{Error, Result};
