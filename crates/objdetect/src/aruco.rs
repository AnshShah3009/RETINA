//! ArUco marker detection, generation, and pose estimation using `CpuTensor` types.
//!
//! This module provides a tensor-based API for working with ArUco fiducial markers,
//! complementing the `image`-crate-based API in [`crate::markers`].
//!
//! Dictionaries, generated markers and detection follow OpenCV's
//! `cv::aruco` (objdetect, OpenCV 4.x): markers drawn here and by OpenCV are
//! identical, and [`ArucoDetector`] runs the `ArucoDetector::detectMarkers`
//! pipeline with OpenCV's [`DetectorParameters`].
//!
//! # Example
//!
//! ```
//! use cv_core::{CpuTensor, TensorShape};
//! use cv_objdetect::aruco::*;
//!
//! let dict = ArucoDictionary::Dict4x4_50;
//! let marker = draw_marker(dict, 7, 60).unwrap();
//! // Detection needs the white quiet zone around the marker.
//! let mut canvas = vec![255u8; 100 * 100];
//! for (y, row) in marker.as_slice().unwrap().chunks(60).enumerate() {
//!     canvas[(y + 20) * 100 + 20..(y + 20) * 100 + 80].copy_from_slice(row);
//! }
//! let image = CpuTensor::from_vec(canvas, TensorShape::new(1, 100, 100)).unwrap();
//! let detections = ArucoDetector::new(dict).detect_u8(&image).unwrap();
//! assert_eq!(detections.len(), 1);
//! assert_eq!(detections[0].id, 7);
//! ```

use crate::charuco::{Camera, estimate_planar_pose};
use cv_calib3d::{
    corner_subpix, project_points_with_distortion, solve_dlt_homography, undistort_points,
};
use cv_core::{CameraIntrinsics, CpuTensor, Distortion, Error, Float, Result, TensorShape};
use cv_imgproc::{Contour, approx_poly_dp, find_contours};
use nalgebra::{Point2, Point3};
use rayon::prelude::*;

#[cfg(test)]
mod detector_tests;

// ---------------------------------------------------------------------------
// Dictionary
// ---------------------------------------------------------------------------

/// Predefined ArUco dictionaries: OpenCV's `DICT_4X4_50` .. `DICT_7X7_1000`,
/// `DICT_ARUCO_ORIGINAL`, `DICT_ARUCO_MIP_36h12` and its AprilTag
/// dictionaries `DICT_APRILTAG_*`.
///
/// Each variant encodes a marker bit-grid size and a dictionary size (number of
/// distinct markers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArucoDictionary {
    /// 4x4 grid, 50 markers
    Dict4x4_50,
    /// 4x4 grid, 100 markers
    Dict4x4_100,
    /// 4x4 grid, 250 markers
    Dict4x4_250,
    /// 4x4 grid, 1000 markers
    Dict4x4_1000,
    /// 5x5 grid, 50 markers
    Dict5x5_50,
    /// 5x5 grid, 100 markers
    Dict5x5_100,
    /// 5x5 grid, 250 markers
    Dict5x5_250,
    /// 5x5 grid, 1000 markers
    Dict5x5_1000,
    /// 6x6 grid, 50 markers
    Dict6x6_50,
    /// 6x6 grid, 100 markers
    Dict6x6_100,
    /// 6x6 grid, 250 markers
    Dict6x6_250,
    /// 6x6 grid, 1000 markers
    Dict6x6_1000,
    /// 7x7 grid, 50 markers
    Dict7x7_50,
    /// 7x7 grid, 100 markers
    Dict7x7_100,
    /// 7x7 grid, 250 markers
    Dict7x7_250,
    /// 7x7 grid, 1000 markers
    Dict7x7_1000,
    /// The first ArUco library's dictionary (5x5 grid, 1024 markers),
    /// OpenCV's `DICT_ARUCO_ORIGINAL`
    ArucoOriginal,
    /// ArUco MIP 36h12 (6x6 grid, 250 markers, minimum Hamming distance 12),
    /// OpenCV's `DICT_ARUCO_MIP_36h12`
    ArucoMip36h12,
    /// AprilTag 16h5 (4x4 grid, 30 markers), OpenCV's `DICT_APRILTAG_16h5`
    AprilTag16h5,
    /// AprilTag 25h9 (5x5 grid, 35 markers), OpenCV's `DICT_APRILTAG_25h9`
    AprilTag25h9,
    /// AprilTag 36h10 (6x6 grid, 2320 markers), OpenCV's `DICT_APRILTAG_36h10`
    AprilTag36h10,
    /// AprilTag 36h11 (6x6 grid, 587 markers), OpenCV's `DICT_APRILTAG_36h11`
    AprilTag36h11,
}

impl ArucoDictionary {
    /// Returns the side length of the inner bit grid (4, 5, 6 or 7).
    pub fn marker_size(&self) -> usize {
        match self {
            Self::Dict4x4_50
            | Self::Dict4x4_100
            | Self::Dict4x4_250
            | Self::Dict4x4_1000
            | Self::AprilTag16h5 => 4,
            Self::Dict5x5_50
            | Self::Dict5x5_100
            | Self::Dict5x5_250
            | Self::Dict5x5_1000
            | Self::ArucoOriginal
            | Self::AprilTag25h9 => 5,
            Self::Dict6x6_50
            | Self::Dict6x6_100
            | Self::Dict6x6_250
            | Self::Dict6x6_1000
            | Self::ArucoMip36h12
            | Self::AprilTag36h10
            | Self::AprilTag36h11 => 6,
            Self::Dict7x7_50 | Self::Dict7x7_100 | Self::Dict7x7_250 | Self::Dict7x7_1000 => 7,
        }
    }

    /// Returns the number of markers in this dictionary.
    pub fn dict_size(&self) -> usize {
        match self {
            Self::Dict4x4_50 | Self::Dict5x5_50 | Self::Dict6x6_50 | Self::Dict7x7_50 => 50,
            Self::Dict4x4_100 | Self::Dict5x5_100 | Self::Dict6x6_100 | Self::Dict7x7_100 => 100,
            Self::Dict4x4_250
            | Self::Dict5x5_250
            | Self::Dict6x6_250
            | Self::Dict7x7_250
            | Self::ArucoMip36h12 => 250,
            Self::Dict4x4_1000 | Self::Dict5x5_1000 | Self::Dict6x6_1000 | Self::Dict7x7_1000 => {
                1000
            }
            Self::ArucoOriginal => 1024,
            Self::AprilTag16h5 => 30,
            Self::AprilTag25h9 => 35,
            Self::AprilTag36h10 => 2320,
            Self::AprilTag36h11 => 587,
        }
    }

    /// The payload cells per marker this dictionary can correct: OpenCV's
    /// `Dictionary::maxCorrectionBits`, `(d - 1) / 2` for a minimum Hamming
    /// distance `d` between any two markers. The detector accepts
    /// [`DetectorParameters::error_correction_rate`] of it, rounded down.
    ///
    /// The values are OpenCV 5.1's (`getPredefinedDictionary` in
    /// aruco_dictionary.cpp). Up to 4.13 OpenCV gave the AprilTag families
    /// and `DICT_ARUCO_ORIGINAL` no correction at all, and
    /// `DICT_ARUCO_MIP_36h12` 12 cells, its distance.
    ///
    /// ```
    /// use cv_objdetect::aruco::ArucoDictionary;
    ///
    /// assert_eq!(ArucoDictionary::AprilTag36h11.max_correction_bits(), 5);
    /// ```
    pub fn max_correction_bits(&self) -> u32 {
        match self {
            Self::Dict4x4_50 | Self::Dict4x4_100 | Self::Dict4x4_250 | Self::ArucoOriginal => 1,
            Self::Dict4x4_1000 => 0,
            Self::Dict5x5_50 | Self::Dict5x5_100 => 3,
            Self::Dict5x5_250 | Self::Dict5x5_1000 => 2,
            Self::Dict6x6_50 => 6,
            Self::Dict6x6_100 | Self::Dict6x6_250 | Self::ArucoMip36h12 | Self::AprilTag36h11 => 5,
            Self::Dict6x6_1000 => 4,
            Self::Dict7x7_50 => 9,
            Self::Dict7x7_100 | Self::Dict7x7_250 => 8,
            Self::Dict7x7_1000 => 6,
            Self::AprilTag16h5 => 2,
            Self::AprilTag25h9 | Self::AprilTag36h10 => 4,
        }
    }

    /// Get the bit pattern for marker `id`.
    ///
    /// Returns the `marker_size x marker_size` payload grid (row-major, border
    /// excluded) as OpenCV's `Dictionary::getBitsFromByteList`: 1 is a white
    /// cell, 0 a black one. `None` if `id` is out of range.
    #[allow(clippy::needless_range_loop)]
    pub fn get_marker(&self, id: usize) -> Option<Vec<Vec<u8>>> {
        let codes = dictionary_codes(*self);
        let code = codes.get(id).copied()?;
        let side = self.marker_size();
        let mut grid = vec![vec![0u8; side]; side];
        for y in 0..side {
            for x in 0..side {
                if ((code >> (y * side + x)) & 1) != 0 {
                    grid[y][x] = 1;
                }
            }
        }
        Some(grid)
    }
}

// ---------------------------------------------------------------------------
// Detection types
// ---------------------------------------------------------------------------

/// A detected ArUco marker in an image.
#[derive(Debug, Clone)]
pub struct DetectedMarker {
    /// Dictionary ID of the detected marker.
    pub id: usize,
    /// Image-space corners of the marker quadrilateral, starting at the
    /// marker's own top-left corner and going clockwise (top-left, top-right,
    /// bottom-right, bottom-left of the marker as drawn by [`draw_marker`]),
    /// whatever the marker's rotation in the image - OpenCV's corner order.
    /// Pixel centres are at integer coordinates.
    pub corners: [(f64, f64); 4],
}

/// A candidate quad that passed the shape filters but did not decode to a
/// dictionary marker (one of OpenCV's `rejectedImgPoints`).
#[derive(Debug, Clone)]
pub(crate) struct RejectedCandidate {
    /// Corners, clockwise in the image; corner 0 is the top-left of the
    /// payload grid in `payload`.
    pub(crate) corners: [(f64, f64); 4],
    /// Payload cells (border excluded) read with `corners[0]` as the top-left
    /// cell.
    pub(crate) payload: PayloadCells,
}

/// The payload cells of a candidate as OpenCV 5.1's `CellBitMasks`
/// (aruco_dictionary.cpp): bit `y * side + x` is cell `(x, y)`, as in
/// [`ArucoDictionary::get_marker`]. A cell with about as many white as black
/// pixels is in both masks: it is an error whatever the marker says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PayloadCells {
    /// Cells too white to match a black cell.
    not_black: u64,
    /// Cells too dark to match a white cell.
    not_white: u64,
}

impl PayloadCells {
    /// Cells that do not match the marker `code`.
    fn errors(&self, code: u64) -> u32 {
        (self.not_black ^ ((self.not_black ^ self.not_white) & code)).count_ones()
    }

    /// The cells turned by 0, 1, 2 and 3 quarter turns clockwise.
    fn rotations(&self, side: usize) -> [Self; 4] {
        let not_black = rotate_variants(self.not_black, side);
        let not_white = rotate_variants(self.not_white, side);
        [0, 1, 2, 3].map(|r| Self {
            not_black: not_black[r],
            not_white: not_white[r],
        })
    }

    /// Cells that are exactly the marker `code`.
    #[cfg(test)]
    pub(crate) fn from_code(code: u64, side: usize) -> Self {
        Self {
            not_black: code,
            not_white: !code & ((1 << (side * side)) - 1),
        }
    }
}

/// What a candidate decoded to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Identity {
    id: usize,
    /// Quarter turns counter-clockwise of the marker in the image.
    rotation: usize,
    /// Payload cells that differ from the marker's code.
    pub(crate) errors: u32,
    /// OpenCV's marker confidence, see [`ArucoDetector::detect_with_confidence`].
    confidence: f32,
}

// ---------------------------------------------------------------------------
// Detector parameters
// ---------------------------------------------------------------------------

/// Marker corner refinement after identification (OpenCV's
/// `CornerRefineMethod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CornerRefineMethod {
    /// Corners are the vertices of the polygon approximation of the marker's
    /// contour (`CORNER_REFINE_NONE`, OpenCV's default). Those vertices are
    /// border pixels of the thresholded marker, so they lie inside the true
    /// corner: 0.5-0.8 px on average, up to about 1.7 px on blurred,
    /// tilted markers.
    #[default]
    None,
    /// `cornerSubPix` on each corner (`CORNER_REFINE_SUBPIX`), with a
    /// half-window of [`DetectorParameters::relative_corner_refinement_win_size`]
    /// marker cells, at most [`DetectorParameters::corner_refinement_win_size`]
    /// pixels.
    Subpix,
}

/// ArUco detection parameters, OpenCV's `cv::aruco::DetectorParameters`
/// (the subset the classic, non-AprilTag pipeline uses). The [`Default`]
/// values are OpenCV's.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectorParameters {
    /// Smallest adaptive-threshold window, in pixels (`adaptiveThreshWinSizeMin`, 3).
    pub adaptive_thresh_win_size_min: usize,
    /// Largest adaptive-threshold window, in pixels (`adaptiveThreshWinSizeMax`, 23).
    pub adaptive_thresh_win_size_max: usize,
    /// Step between window sizes (`adaptiveThreshWinSizeStep`, 10): the image
    /// is thresholded once per window `min, min + step, ..., <= max`. Even
    /// windows are rounded up to the next odd size.
    pub adaptive_thresh_win_size_step: usize,
    /// Constant subtracted from the local mean (`adaptiveThreshConstant`, 7).
    pub adaptive_thresh_constant: f64,
    /// Smallest contour perimeter, as a fraction of the larger image side
    /// (`minMarkerPerimeterRate`, 0.03).
    pub min_marker_perimeter_rate: f64,
    /// Largest contour perimeter, as a fraction of the larger image side
    /// (`maxMarkerPerimeterRate`, 4.0).
    pub max_marker_perimeter_rate: f64,
    /// `approxPolyDP` epsilon as a fraction of the contour perimeter
    /// (`polygonalApproxAccuracyRate`, 0.03).
    pub polygonal_approx_accuracy_rate: f64,
    /// Smallest side of a candidate, as a fraction of its contour perimeter
    /// (`minCornerDistanceRate`, 0.05).
    pub min_corner_distance_rate: f64,
    /// Candidates with a corner closer than this to the image border, in
    /// pixels, are dropped together with their group of near-duplicates
    /// (`minDistanceToBorder`, 3).
    pub min_distance_to_border: usize,
    /// Two candidates whose mean corner distance is below this fraction of
    /// the smaller one's perimeter are one marker; the larger is kept
    /// (`minMarkerDistanceRate`, 0.125).
    pub min_marker_distance_rate: f64,
    /// Within such a group, a smaller candidate further than this many
    /// marker cells from the kept one is tried when the kept one does not
    /// decode (`minGroupDistance`, 0.21).
    pub min_group_distance: f64,
    /// Width of the black marker border, in cells (`markerBorderBits`, 1).
    pub marker_border_bits: usize,
    /// Pixels per cell of the perspective-removed marker image
    /// (`perspectiveRemovePixelPerCell`, 4).
    pub perspective_remove_pixel_per_cell: usize,
    /// Fraction of each cell's side ignored at its edges when reading the bit
    /// (`perspectiveRemoveIgnoredMarginPerCell`, 0.13).
    pub perspective_remove_ignored_margin_per_cell: f64,
    /// Largest number of white border cells, as a fraction of the payload
    /// cell count (`maxErroneousBitsInBorderRate`, 0.35).
    pub max_erroneous_bits_in_border_rate: f64,
    /// Below this grey-level standard deviation the marker image is taken as
    /// uniform instead of Otsu-thresholded (`minOtsuStdDev`, 5).
    pub min_otsu_std_dev: f64,
    /// Largest difference between the white fraction of a cell's pixels and
    /// the cell's colour in the marker (0 black, 1 white) for the cell to
    /// match (`validBitIdThreshold`, 0.49). With the default, a cell with
    /// exactly half its pixels white counts as an error for either colour.
    pub valid_bit_id_threshold: f64,
    /// Fraction of the dictionary's correction capacity
    /// ([`ArucoDictionary::max_correction_bits`]) used when identifying markers
    /// (`errorCorrectionRate`, 0.6).
    pub error_correction_rate: f64,
    /// Also read inverted markers, white where the dictionary has black and
    /// the other way round, on a dark background (`detectInvertedMarker`,
    /// false). As in OpenCV, the smallest of near-duplicate candidates is then
    /// kept instead of the largest, which moves the corners of a normal marker
    /// too when the white square around it is close; turn it on only when
    /// inverted markers are expected.
    pub detect_inverted_marker: bool,
    /// Corner refinement after identification (`cornerRefinementMethod`,
    /// none).
    pub corner_refinement_method: CornerRefineMethod,
    /// Largest `cornerSubPix` half-window, in pixels
    /// (`cornerRefinementWinSize`, 5).
    pub corner_refinement_win_size: usize,
    /// `cornerSubPix` half-window in marker cells
    /// (`relativeCornerRefinmentWinSize`, 0.3).
    pub relative_corner_refinement_win_size: f64,
    /// `cornerSubPix` iteration limit (`cornerRefinementMaxIterations`, 30).
    pub corner_refinement_max_iterations: usize,
    /// `cornerSubPix` stopping shift, in pixels
    /// (`cornerRefinementMinAccuracy`, 0.1).
    pub corner_refinement_min_accuracy: f64,
}

impl Default for DetectorParameters {
    fn default() -> Self {
        Self {
            adaptive_thresh_win_size_min: 3,
            adaptive_thresh_win_size_max: 23,
            adaptive_thresh_win_size_step: 10,
            adaptive_thresh_constant: 7.0,
            min_marker_perimeter_rate: 0.03,
            max_marker_perimeter_rate: 4.0,
            polygonal_approx_accuracy_rate: 0.03,
            min_corner_distance_rate: 0.05,
            min_distance_to_border: 3,
            min_marker_distance_rate: 0.125,
            min_group_distance: 0.21,
            marker_border_bits: 1,
            perspective_remove_pixel_per_cell: 4,
            perspective_remove_ignored_margin_per_cell: 0.13,
            max_erroneous_bits_in_border_rate: 0.35,
            min_otsu_std_dev: 5.0,
            valid_bit_id_threshold: 0.49,
            error_correction_rate: 0.6,
            detect_inverted_marker: false,
            corner_refinement_method: CornerRefineMethod::None,
            corner_refinement_win_size: 5,
            relative_corner_refinement_win_size: 0.3,
            corner_refinement_max_iterations: 30,
            corner_refinement_min_accuracy: 0.1,
        }
    }
}

impl DetectorParameters {
    fn validate(&self) -> Result<()> {
        let bad = |what: &str| Err(Error::InvalidInput(format!("aruco parameters: {what}")));
        if self.adaptive_thresh_win_size_min < 3
            || self.adaptive_thresh_win_size_max < self.adaptive_thresh_win_size_min
            || self.adaptive_thresh_win_size_step == 0
        {
            return bad("adaptive threshold windows need 3 <= min <= max and step > 0");
        }
        if !self.adaptive_thresh_constant.is_finite() {
            return bad("adaptive_thresh_constant must be finite");
        }
        if !(self.min_marker_perimeter_rate > 0.0
            && self.max_marker_perimeter_rate > 0.0
            && self.min_marker_perimeter_rate <= self.max_marker_perimeter_rate
            && self.max_marker_perimeter_rate.is_finite())
        {
            return bad("marker perimeter rates need 0 < min <= max");
        }
        if !(self.polygonal_approx_accuracy_rate > 0.0
            && self.polygonal_approx_accuracy_rate.is_finite())
        {
            return bad("polygonal_approx_accuracy_rate must be positive");
        }
        let non_negative = [
            self.min_corner_distance_rate,
            self.min_marker_distance_rate,
            self.min_group_distance,
            self.max_erroneous_bits_in_border_rate,
            self.min_otsu_std_dev,
            self.error_correction_rate,
            self.relative_corner_refinement_win_size,
        ];
        if non_negative.iter().any(|v| !(*v >= 0.0 && v.is_finite())) {
            return bad("rates must be finite and non-negative");
        }
        if !(0.0..=1.0).contains(&self.valid_bit_id_threshold) {
            return bad("valid_bit_id_threshold must be in [0, 1]");
        }
        if self.marker_border_bits == 0 || self.perspective_remove_pixel_per_cell == 0 {
            return bad("marker_border_bits and perspective_remove_pixel_per_cell must be >= 1");
        }
        if !(0.0..0.5).contains(&self.perspective_remove_ignored_margin_per_cell) {
            return bad("perspective_remove_ignored_margin_per_cell must be in [0, 0.5)");
        }
        if self.corner_refinement_method == CornerRefineMethod::Subpix {
            self.validate_corner_refinement()?;
        }
        Ok(())
    }

    /// The `cornerSubPix` settings, which the ChArUco detector uses even when
    /// `corner_refinement_method` is `None`.
    pub(crate) fn validate_corner_refinement(&self) -> Result<()> {
        if self.corner_refinement_win_size == 0
            || self.corner_refinement_max_iterations == 0
            || self.corner_refinement_min_accuracy.is_nan()
            || self.corner_refinement_min_accuracy <= 0.0
        {
            return Err(Error::InvalidInput(
                "aruco parameters: sub-pixel refinement needs a window, iterations and \
                 accuracy > 0"
                    .into(),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

/// ArUco marker detector operating on `CpuTensor` images, following OpenCV's
/// `cv::aruco::ArucoDetector::detectMarkers`.
#[derive(Debug, Clone)]
pub struct ArucoDetector {
    dictionary: ArucoDictionary,
    /// Detection parameters.
    pub params: DetectorParameters,
}

/// A quadrilateral candidate (OpenCV's `MarkerCandidateTree`).
#[derive(Debug, Clone)]
struct Candidate {
    /// Clockwise corners.
    corners: [(f64, f64); 4],
    /// Sum of the four side lengths.
    perimeter: f32,
    /// Other candidates of the same group, tried when this one fails.
    close: Vec<[(f64, f64); 4]>,
    /// Index of the smallest candidate enclosing this one.
    parent: Option<usize>,
    /// Height of the subtree of enclosed candidates (0 for a leaf).
    depth: usize,
}

impl ArucoDetector {
    /// A detector for `dictionary` with OpenCV's default parameters.
    pub fn new(dictionary: ArucoDictionary) -> Self {
        Self::with_parameters(dictionary, DetectorParameters::default())
    }

    /// A detector for `dictionary` with the given parameters.
    pub fn with_parameters(dictionary: ArucoDictionary, params: DetectorParameters) -> Self {
        Self { dictionary, params }
    }

    /// The dictionary markers are identified against.
    pub fn dictionary(&self) -> ArucoDictionary {
        self.dictionary
    }

    /// Detect ArUco markers in a single-channel floating-point grayscale image.
    ///
    /// The image tensor must have shape (1, H, W) with values in [0, 1], or
    /// in [0, 255] when any of them is above 2.
    ///
    /// # Pipeline (OpenCV `detectMarkers`)
    /// 1. Adaptive mean threshold (inverted) with each window size from
    ///    `adaptive_thresh_win_size_min` to `..._max`.
    /// 2. Every contour of every thresholded image (outer and hole borders)
    ///    is approximated by a polygon; convex quadrilaterals within the
    ///    perimeter and side-length limits are candidates, with corners
    ///    ordered clockwise.
    /// 3. Candidates closer than `min_marker_distance_rate` are grouped; the
    ///    largest of each group is kept if it is clear of the image border,
    ///    with the other distinct members as fallbacks.
    /// 4. Each candidate is perspective-removed onto a grid of cells and
    ///    Otsu-thresholded; candidates with too many white border cells (too
    ///    many of the wrong colour with `detect_inverted_marker`) are
    ///    rejected.
    /// 5. The payload is matched against the dictionary in all four
    ///    rotations, within `max_correction_bits * error_correction_rate`
    ///    bit errors, and the corners are rotated so that corner 0 is the
    ///    marker's top-left. Enclosed candidates are identified before the
    ///    candidates enclosing them.
    /// 6. Optional corner refinement ([`CornerRefineMethod`]).
    ///
    /// On the same image the result (ids, corners, and with
    /// [`ArucoDetector::detect_with_rejected`] the rejected candidates) is
    /// OpenCV 5.1's, with [`CornerRefineMethod::None`] or `Subpix`
    /// (`cv_calib3d::corner_subpix` is OpenCV's `cornerSubPix` without IPP;
    /// the pip build of cv2 resamples with IPP by default, which moves an
    /// occasional weakly conditioned refined corner, by up to a pixel on a
    /// steeply tilted marker).
    pub fn detect<T: Float>(&self, image: &CpuTensor<T>) -> Result<Vec<DetectedMarker>> {
        let (gray, w, h) = tensor_to_gray(image)?;
        self.detect_gray(&gray, w, h)
    }

    /// Detect ArUco markers in a single-channel `u8` grayscale image.
    ///
    /// The image tensor must have shape (1, H, W) with values in [0, 255].
    pub fn detect_u8(&self, image: &CpuTensor<u8>) -> Result<Vec<DetectedMarker>> {
        let (w, h) = gray_u8_size(image)?;
        self.detect_gray(image.as_slice()?, w, h)
    }

    /// [`ArucoDetector::detect`] that also returns the corners of the
    /// candidates which passed the shape filters but were not identified
    /// (OpenCV's `rejectedImgPoints`), clockwise in the image.
    #[allow(clippy::type_complexity)]
    pub fn detect_with_rejected<T: Float>(
        &self,
        image: &CpuTensor<T>,
    ) -> Result<(Vec<DetectedMarker>, Vec<[(f64, f64); 4]>)> {
        let (gray, w, h) = tensor_to_gray(image)?;
        let (markers, rejected) = self.detect_gray_with_rejected(&gray, w, h)?;
        Ok((markers, rejected.into_iter().map(|r| r.corners).collect()))
    }

    /// [`ArucoDetector::detect`] with the confidence of each marker: OpenCV
    /// 5's `detectMarkersWithConfidence`.
    ///
    /// The confidence is 1 minus the fraction of the marker's area (black
    /// border included) whose pixels have the wrong colour, in `[0, 1]`. A
    /// clean, sharp marker has nearly 1; blur, noise, wrong cells and
    /// misplaced corners lower it.
    ///
    /// ```
    /// use cv_core::{CpuTensor, TensorShape};
    /// use cv_objdetect::aruco::{ArucoDetector, ArucoDictionary, draw_marker};
    ///
    /// let dict = ArucoDictionary::AprilTag36h11;
    /// let marker = draw_marker(dict, 5, 80).unwrap();
    /// let mut canvas = vec![1.0f32; 120 * 120];
    /// for (y, row) in marker.as_slice().unwrap().chunks(80).enumerate() {
    ///     for (x, &v) in row.iter().enumerate() {
    ///         canvas[(y + 20) * 120 + x + 20] = f32::from(v) / 255.0;
    ///     }
    /// }
    /// let image = CpuTensor::from_vec(canvas, TensorShape::new(1, 120, 120)).unwrap();
    /// let found = ArucoDetector::new(dict).detect_with_confidence(&image).unwrap();
    /// let (marker, confidence) = &found[0];
    /// assert_eq!((marker.id, *confidence), (5, 1.0));
    /// ```
    pub fn detect_with_confidence<T: Float>(
        &self,
        image: &CpuTensor<T>,
    ) -> Result<Vec<(DetectedMarker, f32)>> {
        let (gray, w, h) = tensor_to_gray(image)?;
        self.detect_gray_with_confidence(&gray, w, h)
    }

    /// [`ArucoDetector::detect_with_confidence`] on a `u8` image, as
    /// [`ArucoDetector::detect_u8`].
    pub fn detect_u8_with_confidence(
        &self,
        image: &CpuTensor<u8>,
    ) -> Result<Vec<(DetectedMarker, f32)>> {
        let (w, h) = gray_u8_size(image)?;
        self.detect_gray_with_confidence(image.as_slice()?, w, h)
    }

    fn detect_gray_with_confidence(
        &self,
        gray: &[u8],
        w: usize,
        h: usize,
    ) -> Result<Vec<(DetectedMarker, f32)>> {
        let (markers, identities, _) = self.detect_gray_identified(gray, w, h)?;
        let confidences = identities.iter().map(|i| i.confidence);
        Ok(markers.into_iter().zip(confidences).collect())
    }

    /// Internal: run detection on raw grayscale u8 buffer.
    fn detect_gray(&self, gray: &[u8], w: usize, h: usize) -> Result<Vec<DetectedMarker>> {
        Ok(self.detect_gray_with_rejected(gray, w, h)?.0)
    }

    /// [`ArucoDetector::detect_gray_identified`] without the identities.
    pub(crate) fn detect_gray_with_rejected(
        &self,
        gray: &[u8],
        w: usize,
        h: usize,
    ) -> Result<(Vec<DetectedMarker>, Vec<RejectedCandidate>)> {
        let (markers, _, rejected) = self.detect_gray_identified(gray, w, h)?;
        Ok((markers, rejected))
    }

    /// Detection on a raw grayscale buffer that also returns the candidates
    /// which passed the shape filters but did not decode (OpenCV's
    /// `rejectedImgPoints`), for board-aware refinement. `identities[i]` says
    /// how `markers[i]` was read.
    #[allow(clippy::type_complexity)]
    pub(crate) fn detect_gray_identified(
        &self,
        gray: &[u8],
        w: usize,
        h: usize,
    ) -> Result<(Vec<DetectedMarker>, Vec<Identity>, Vec<RejectedCandidate>)> {
        let p = &self.params;
        p.validate()?;
        if w == 0 || h == 0 || gray.len() != w * h {
            return Err(Error::InvalidInput(
                "aruco detect: image buffer size does not match its dimensions".into(),
            ));
        }

        // 1-2. Candidates from every threshold window, in window order.
        let windows: Vec<usize> = (p.adaptive_thresh_win_size_min..=p.adaptive_thresh_win_size_max)
            .step_by(p.adaptive_thresh_win_size_step)
            .collect();
        let quads: Vec<[(f64, f64); 4]> = windows
            .par_iter()
            .map(|&win| {
                let binary = adaptive_threshold(gray, w, h, win, p.adaptive_thresh_constant);
                find_marker_quads(binary, w, h, p)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .map(clockwise)
            .collect();

        // 3. One candidate per group of near-duplicates, largest first.
        let mut candidates = self.filter_too_close(quads, w, h);

        // 4-5. Identify, innermost candidates first (OpenCV's
        // `identifyCandidates`). Each depth level is identified in full; when
        // a marker is found its not yet visited ancestors are counted as
        // visited, and the loop stops once the visit count reaches the
        // candidate count - which, as in OpenCV, can leave the outermost
        // levels unidentified once enough ancestors have been counted twice.
        let codes = dictionary_codes(self.dictionary);
        let max_depth = candidates.iter().map(|c| c.depth).max().unwrap_or(0);
        let mut by_depth = vec![Vec::new(); max_depth + 1];
        for (i, c) in candidates.iter().enumerate() {
            by_depth[c.depth].push(i);
        }
        let mut identified: Vec<Option<Identity>> = vec![None; candidates.len()];
        let mut payloads: Vec<Option<PayloadCells>> = vec![None; candidates.len()];
        let mut visited = vec![false; candidates.len()];
        let mut counter = 0usize;
        let mut depth = 0usize;
        while counter < candidates.len() && depth <= max_depth {
            // Per candidate: the corners that decoded and to what, or the
            // payload read at its own corners.
            type Found = std::result::Result<([(f64, f64); 4], Identity), PayloadCells>;
            let results: Vec<Found> = by_depth[depth]
                .par_iter()
                .map(|&i| {
                    let c = &candidates[i];
                    let read = |corners: &[(f64, f64); 4]| {
                        let identity = self.identify(gray, w, h, corners, &codes)?;
                        Ok((*corners, identity))
                    };
                    read(&c.corners).or_else(|payload| {
                        c.close
                            .iter()
                            .find_map(|corners| read(corners).ok())
                            .ok_or(payload)
                    })
                })
                .collect();
            for (&i, found) in by_depth[depth].iter().zip(results) {
                visited[i] = true;
                if let Err(payload) = &found {
                    payloads[i] = Some(*payload);
                }
                if let Ok((corners, identity)) = found {
                    candidates[i].corners = corners;
                    identified[i] = Some(identity);
                    let mut parent = candidates[i].parent;
                    while let Some(j) = parent {
                        if !visited[j] {
                            visited[j] = true;
                            counter += 1;
                        }
                        parent = candidates[j].parent;
                    }
                }
                counter += 1;
            }
            depth += 1;
        }

        let mut markers = Vec::new();
        let mut identities = Vec::new();
        let mut rejected = Vec::new();
        for ((c, ident), payload) in candidates.iter().zip(&identified).zip(payloads) {
            match *ident {
                Some(identity) => {
                    // OpenCV's `correctCornerPosition`: the marker appears
                    // turned `rotation` quarter turns counter-clockwise, so
                    // its top-left is image corner `4 - rotation`.
                    let corners = [0, 1, 2, 3].map(|k| c.corners[(k + 4 - identity.rotation) % 4]);
                    markers.push(DetectedMarker {
                        id: identity.id,
                        corners,
                    });
                    identities.push(identity);
                }
                None => {
                    // Levels the loop above did not reach are read here.
                    let payload = payload.unwrap_or_else(|| {
                        self.payload(&self.extract_cells(gray, w, h, &c.corners))
                    });
                    rejected.push(RejectedCandidate {
                        corners: c.corners,
                        payload,
                    });
                }
            }
        }

        // 6. Corner refinement.
        if p.corner_refinement_method == CornerRefineMethod::Subpix && !markers.is_empty() {
            let image = image::GrayImage::from_raw(w as u32, h as u32, gray.to_vec())
                .ok_or_else(|| Error::InvalidInput("aruco detect: image buffer size".into()))?;
            self.refine_subpix(&image, &mut markers)?;
        }
        Ok((markers, identities, rejected))
    }

    /// OpenCV's `filterTooCloseCandidates`: candidates sorted by perimeter,
    /// largest first, are grouped with every later candidate whose average
    /// corner distance is below `min_marker_distance_rate` of the later one's
    /// perimeter. Each group (a lone candidate is a group of one) is
    /// represented by its largest member (the smallest with
    /// `detect_inverted_marker`), unless that member lies within
    /// `min_distance_to_border` of the image border, in which case the whole
    /// group is dropped; members further than `min_group_distance` cells from
    /// the previously kept one are kept as fallbacks. Then each candidate's
    /// parent is the smallest selected candidate enclosing it.
    ///
    /// Distances and perimeters are computed in `f32`, as OpenCV does.
    fn filter_too_close(&self, quads: Vec<[(f64, f64); 4]>, w: usize, h: usize) -> Vec<Candidate> {
        let p = &self.params;
        let cells = (self.dictionary.marker_size() + 2 * p.marker_border_bits) as f32;
        let mut all: Vec<Candidate> = quads
            .into_iter()
            .map(|corners| Candidate {
                perimeter: perimeter(&corners),
                corners,
                close: Vec::new(),
                parent: None,
                depth: 0,
            })
            .collect();
        // Stable, like `std::stable_sort`: equal perimeters keep window order.
        all.sort_by(|a, b| b.perimeter.total_cmp(&a.perimeter));

        let n = all.len();
        let mut group_of: Vec<Option<usize>> = vec![None; n];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut selected = vec![true; n];
        let distance_rate = p.min_marker_distance_rate as f32;
        for i in 0..n {
            for j in i + 1..n {
                let dist = average_corner_distance(&all[i].corners, &all[j].corners);
                if dist >= all[j].perimeter * distance_rate {
                    continue;
                }
                selected[i] = false;
                selected[j] = false;
                match (group_of[i], group_of[j]) {
                    (None, None) => {
                        group_of[i] = Some(groups.len());
                        group_of[j] = Some(groups.len());
                        groups.push(vec![i, j]);
                    }
                    (Some(g), None) => {
                        group_of[j] = Some(g);
                        groups[g].push(j);
                    }
                    (None, Some(g)) => {
                        group_of[i] = Some(g);
                        groups[g].push(i);
                    }
                    // OpenCV does not merge two existing groups.
                    (Some(_), Some(_)) => {}
                }
            }
            if selected[i] {
                selected[i] = false;
                group_of[i] = Some(groups.len());
                groups.push(vec![i]);
            }
        }

        let border = p.min_distance_to_border as f32;
        let (max_x, max_y) = (w as f32 - 1.0 - border, h as f32 - 1.0 - border);
        let group_distance = p.min_group_distance as f32;
        for group in &mut groups {
            group.sort_unstable();
            if p.detect_inverted_marker {
                group.reverse();
            }
            let first = group[0];
            let near_border = all[first].corners.iter().any(|&(x, y)| {
                let (x, y) = (x as f32, y as f32);
                x < border || y < border || x > max_x || y > max_y
            });
            if near_border {
                continue;
            }
            selected[first] = true;
            let mut current = first;
            for &other in &group[1..] {
                let dist = average_corner_distance(&all[other].corners, &all[current].corners);
                let module = all[other].perimeter / (4.0 * cells);
                if dist > group_distance * module {
                    current = other;
                    let corners = all[other].corners;
                    all[first].close.push(corners);
                }
            }
        }
        let mut out: Vec<Candidate> = all
            .into_iter()
            .zip(selected)
            .filter_map(|(c, keep)| keep.then_some(c))
            .collect();

        // Hierarchy: candidates are sorted largest first, so a candidate's
        // enclosing candidates come before it.
        for i in (0..out.len()).rev() {
            for j in (0..i).rev() {
                if quad_inside_quad(&out[i].corners, &out[j].corners) {
                    out[i].parent = Some(j);
                    out[j].depth = out[j].depth.max(out[i].depth + 1);
                    break;
                }
            }
        }
        out
    }

    /// OpenCV's `_identifyOneCandidate`: what the candidate decodes to, else
    /// its payload.
    fn identify(
        &self,
        gray: &[u8],
        w: usize,
        h: usize,
        corners: &[(f64, f64); 4],
        codes: &[u64],
    ) -> std::result::Result<Identity, PayloadCells> {
        let p = &self.params;
        let side = self.dictionary.marker_size();
        let mut cells = self.extract_cells(gray, w, h, corners);
        // The payload of a rejected candidate is the one read, not inverted.
        let read = self.payload(&cells);
        let max_border_errors =
            ((side * side) as f64 * p.max_erroneous_bits_in_border_rate) as usize;
        let threshold = p.valid_bit_id_threshold as f32;
        let (mut errors, inverted_errors) =
            border_errors(&cells, side, p.marker_border_bits, threshold);
        if p.detect_inverted_marker && inverted_errors < errors {
            errors = inverted_errors;
            cells.iter_mut().for_each(|ratio| *ratio = 1.0 - *ratio);
        }
        if errors > max_border_errors {
            return Err(read);
        }
        let max_correction =
            (self.dictionary.max_correction_bits() as f64 * p.error_correction_rate) as u32;
        let (id, rotation, errors) =
            identify_payload(self.payload(&cells), codes, side, max_correction).ok_or(read)?;
        // The code as the image shows it: `rotate_90` turns clockwise, the
        // marker appears turned counter-clockwise.
        let seen = rotate_variants(codes[id], side)[(4 - rotation) % 4];
        Ok(Identity {
            id,
            rotation,
            errors,
            confidence: marker_confidence(&cells, seen, side, p.marker_border_bits),
        })
    }

    /// OpenCV's `_extractCellPixelRatio`: warp the candidate onto a grid of
    /// `perspective_remove_pixel_per_cell`-pixel cells (nearest neighbour),
    /// Otsu-threshold it and take the white fraction of every cell's pixels,
    /// ignoring the cell's margin. Row-major cells, 1 for white.
    fn extract_cells(
        &self,
        gray: &[u8],
        w: usize,
        h: usize,
        corners: &[(f64, f64); 4],
    ) -> Vec<f32> {
        let p = &self.params;
        let cells = self.dictionary.marker_size() + 2 * p.marker_border_bits;
        let cell = p.perspective_remove_pixel_per_cell;
        let margin = (p.perspective_remove_ignored_margin_per_cell * cell as f64) as usize;
        let size = cells * cell;
        let last = (size - 1) as f64;
        let canonical = [[0.0, 0.0], [last, 0.0], [last, last], [0.0, last]];
        let image_pts = corners.map(|(x, y)| [x, y]);
        let mut warped = vec![0u8; size * size];
        if let Some(hm) = solve_dlt_homography(&canonical, &image_pts) {
            for v in 0..size {
                for u in 0..size {
                    let q = hm * nalgebra::Vector3::new(u as f64, v as f64, 1.0);
                    if q.z == 0.0 || !q.z.is_finite() {
                        continue;
                    }
                    let x = (q.x / q.z).round_ties_even();
                    let y = (q.y / q.z).round_ties_even();
                    if x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64 {
                        warped[v * size + u] = gray[y as usize * w + x as usize];
                    }
                }
            }
        }

        // Uniform marker image: all cells the same colour.
        let inner: Vec<f64> = (cell / 2..size - cell / 2)
            .flat_map(|v| (cell / 2..size - cell / 2).map(move |u| (u, v)))
            .map(|(u, v)| warped[v * size + u] as f64)
            .collect();
        let n = inner.len().max(1) as f64;
        let mean = inner.iter().sum::<f64>() / n;
        let std_dev = (inner.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
        if std_dev < p.min_otsu_std_dev {
            return vec![f32::from(u8::from(mean > 127.0)); cells * cells];
        }

        let Some(img) = image::GrayImage::from_raw(size as u32, size as u32, warped) else {
            return vec![0.0; cells * cells];
        };
        let (_, binary) = cv_imgproc::threshold_otsu(&img, 255, cv_imgproc::ThresholdType::Binary);
        let binary = binary.into_raw();
        let span = cell - 2 * margin;
        let mut ratios = vec![0f32; cells * cells];
        for y in 0..cells {
            for x in 0..cells {
                let mut white = 0usize;
                for v in y * cell + margin..y * cell + margin + span {
                    for u in x * cell + margin..x * cell + margin + span {
                        white += usize::from(binary[v * size + u] != 0);
                    }
                }
                ratios[y * cells + x] = white as f32 / (span * span) as f32;
            }
        }
        ratios
    }

    /// The payload cells of `ratios` (border excluded) against both colours.
    fn payload(&self, ratios: &[f32]) -> PayloadCells {
        let side = self.dictionary.marker_size();
        let border = self.params.marker_border_bits;
        let cells = side + 2 * border;
        let threshold = self.params.valid_bit_id_threshold as f32;
        let mut payload = PayloadCells {
            not_black: 0,
            not_white: 0,
        };
        for y in 0..side {
            for x in 0..side {
                let ratio = ratios[(y + border) * cells + x + border];
                let bit = y * side + x;
                payload.not_black |= u64::from(ratio > threshold) << bit;
                payload.not_white |= u64::from(ratio < 1.0 - threshold) << bit;
            }
        }
        payload
    }

    /// `CORNER_REFINE_SUBPIX`: `cornerSubPix(grey, corners, Size(w, w),
    /// Size(-1, -1), (MAX_ITER | EPS, max_iterations, min_accuracy))` with
    /// `w = max(1, cvRound(relative_corner_refinement_win_size * module))`
    /// capped at `corner_refinement_win_size`, `module` the marker's mean
    /// side over its cell count (in `f32`, as OpenCV's
    /// `getAverageModuleSize`). Like OpenCV, a corner that moves further
    /// than the window keeps its unrefined position.
    pub(crate) fn refine_subpix(
        &self,
        image: &image::GrayImage,
        markers: &mut [DetectedMarker],
    ) -> Result<()> {
        let p = &self.params;
        let cells = (self.dictionary.marker_size() + 2 * p.marker_border_bits) as f32;
        for m in markers {
            let module = perimeter(&m.corners) / (4.0 * cells);
            let win = ((p.relative_corner_refinement_win_size * f64::from(module)).round_ties_even()
                as i64)
                .max(1)
                .min(p.corner_refinement_win_size as i64) as usize;
            let mut pts = m.corners.map(|(x, y)| Point2::new(x, y));
            corner_subpix(
                image,
                &mut pts,
                win,
                p.corner_refinement_max_iterations,
                p.corner_refinement_min_accuracy,
            )?;
            m.corners = pts.map(|q| (q.x, q.y));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Pose estimation
// ---------------------------------------------------------------------------

/// Largest corner reprojection error [`estimate_marker_pose`] accepts, as a
/// fraction of the marker's longest side in the image. Detection noise is a
/// pixel or less; an error this large means the corners are not a square seen
/// by this camera.
const MAX_POSE_ERROR: f64 = 0.25;

/// Estimate the pose of a detected marker, as OpenCV's
/// `estimatePoseSingleMarkers` (`solvePnP` with `SOLVEPNP_ITERATIVE`).
///
/// The marker's own axes are OpenCV's: the origin is its centre, X points to
/// its right, Y to its top and Z out of its face, towards the camera. Corner 0
/// is `(-l/2, l/2, 0)`, then clockwise. A marker held upright in front of the
/// camera is therefore turned by half a turn about X.
///
/// The marker-to-image homography gives a first pose, which
/// Levenberg-Marquardt then refines on the pixel reprojection error, so corners
/// that carry detection noise get the best-fitting pose.
///
/// # Arguments
/// * `marker` - detected marker with image-space corners
/// * `marker_length` - physical side length of the marker in world units (e.g. metres)
/// * `camera_matrix` - 3x3 camera intrinsic matrix (row-major)
/// * `dist_coeffs` - 5-element distortion coefficients `[k1, k2, p1, p2, k3]`
///
/// # Returns
/// `(rotation_vec, translation_vec)` in Rodrigues form, from marker to camera
/// coordinates.
///
/// # Example
/// ```
/// use cv_objdetect::aruco::{DetectedMarker, estimate_marker_pose};
///
/// // A 5 cm marker, 25 pixels wide in the centre of the image.
/// let corners = [(627.5, 467.5), (652.5, 467.5), (652.5, 492.5), (627.5, 492.5)];
/// let marker = DetectedMarker { id: 0, corners };
/// let k = [[200.0, 0.0, 640.0], [0.0, 200.0, 480.0], [0.0, 0.0, 1.0]];
/// let (r, t) = estimate_marker_pose(&marker, 0.05, &k, &[0.0; 5]).unwrap();
/// assert!((r.x.abs() - std::f64::consts::PI).abs() < 1e-6);
/// assert!((t.z - 0.4).abs() < 1e-6);
/// ```
///
/// # Errors
/// When no pose explains the corners: they are not finite, do not form a
/// convex quadrilateral (coincident, collinear or folded), or the best pose
/// misses one of them by more than a quarter of the marker's size.
pub fn estimate_marker_pose(
    marker: &DetectedMarker,
    marker_length: f64,
    camera_matrix: &[[f64; 3]; 3],
    dist_coeffs: &[f64; 5],
) -> Result<(nalgebra::Vector3<f64>, nalgebra::Vector3<f64>)> {
    let half = marker_length * 0.5;
    // 3D object points (marker centred at origin, Z=0 plane).
    let obj_pts = [
        [-half, half, 0.0],
        [half, half, 0.0],
        [half, -half, 0.0],
        [-half, -half, 0.0],
    ]
    .map(Point3::from);
    let corners = marker.corners.map(|(x, y)| Point2::new(x, y));

    let [k1, k2, p1, p2, k3] = *dist_coeffs;
    let camera = Camera {
        intrinsics: CameraIntrinsics::new(
            camera_matrix[0][0],
            camera_matrix[1][1],
            camera_matrix[0][2],
            camera_matrix[1][2],
            0,
            0,
        ),
        distortion: Distortion::new(k1, k2, p1, p2, k3),
    };

    let undistorted = undistort_points(&corners, &camera.intrinsics, &camera.distortion)?;
    if !is_strictly_convex(&undistorted) {
        return Err(Error::AlgorithmError(
            "marker pose: the corners are not a convex quadrilateral, so they are not a \
             square seen in perspective"
                .into(),
        ));
    }
    let pose = estimate_planar_pose(&obj_pts, &corners, &camera).ok_or_else(|| {
        Error::AlgorithmError("marker pose: the marker-to-image homography is undefined".into())
    })?;

    let projected =
        project_points_with_distortion(&obj_pts, &camera.intrinsics, &pose, &camera.distortion)?;
    let error = (0..4)
        .map(|i| (projected[i] - corners[i]).norm())
        .fold(0.0, f64::max);
    let side = (0..4)
        .map(|i| (corners[(i + 1) % 4] - corners[i]).norm())
        .fold(0.0, f64::max);
    if !(error <= MAX_POSE_ERROR * side) {
        return Err(Error::AlgorithmError(format!(
            "marker pose: the best pose misses a corner by {error:.1} px on a marker {side:.1} px \
             wide, so the corners are not a square seen by this camera"
        )));
    }

    // The quaternion keeps the axis of a half turn, which the
    // `(R - R^T) / (2 sin(angle))` formula loses.
    Ok((pose.rotation.scaled_axis(), pose.translation))
}

/// Whether the four points turn the same way, and by a real angle, at every
/// corner. `false` when any coordinate is not finite.
fn is_strictly_convex(quad: &[Point2<f64>]) -> bool {
    let turns: Vec<f64> = (0..4)
        .map(|i| {
            let a = quad[(i + 1) % 4] - quad[i];
            let b = quad[(i + 2) % 4] - quad[(i + 1) % 4];
            a.perp(&b) / (a.norm() * b.norm())
        })
        .collect();
    // About 0.06 degrees: below that the quadrilateral is a triangle.
    turns.iter().all(|&t| t > 1e-3) || turns.iter().all(|&t| t < -1e-3)
}

// ---------------------------------------------------------------------------
// Marker generation
// ---------------------------------------------------------------------------

/// Draw a marker image for printing.
///
/// Generates a `size x size` single-channel `u8` tensor containing the marker pattern
/// with a 1-cell black border around the payload bits, identical to OpenCV's
/// `generateImageMarker(dictionary, id, size, img, 1)`. The tensor has shape
/// (1, size, size). The marker has no white margin; detection needs one.
///
/// As in OpenCV, `size` must give every cell at least one pixel, so it is at
/// least `dictionary.marker_size() + 2`.
pub fn draw_marker(dictionary: ArucoDictionary, id: usize, size: usize) -> Result<CpuTensor<u8>> {
    let payload_bits = dictionary.marker_size();
    let border_bits = 1usize;
    let grid = payload_bits + 2 * border_bits;
    if size < grid {
        return Err(Error::InvalidInput(format!(
            "a marker of this dictionary has {grid} cells a side and needs as many pixels, got \
             {size}"
        )));
    }
    let codes = dictionary_codes(dictionary);
    let code = codes
        .get(id)
        .copied()
        .ok_or_else(|| Error::InvalidInput(format!("marker id {} out of range", id)))?;

    // OpenCV's `generateImageMarker`: the cell grid resized to `size` with
    // `INTER_NEAREST`, pixel `x` showing cell `floor(x * (1 / (size / grid)))`
    // in `f64` (`resizeNN`). That is not always `x * grid / size`: the
    // rounded scale puts some cell boundaries one pixel later. Payload bit 1
    // is white.
    let white = |gx: usize, gy: usize| {
        let border = |g: usize| g < border_bits || g >= grid - border_bits;
        if border(gx) || border(gy) {
            return false;
        }
        let bit_idx = (gy - border_bits) * payload_bits + (gx - border_bits);
        (code >> bit_idx) & 1 == 1
    };
    let inv_scale = 1.0 / (size as f64 / grid as f64);
    let cell: Vec<usize> = (0..size)
        .map(|x| ((x as f64 * inv_scale).floor() as usize).min(grid - 1))
        .collect();
    let mut pixels = vec![0u8; size * size];
    for y in 0..size {
        for x in 0..size {
            if white(cell[x], cell[y]) {
                pixels[y * size + x] = 255;
            }
        }
    }

    CpuTensor::<u8>::from_vec(pixels, TensorShape::new(1, size, size))
}

// ===========================================================================
// Internal helpers
// ===========================================================================

/// `(width, height)` of a non-empty single-channel tensor.
fn gray_u8_size(image: &CpuTensor<u8>) -> Result<(usize, usize)> {
    let (h, w) = (image.shape.height, image.shape.width);
    if image.shape.channels != 1 || h == 0 || w == 0 {
        return Err(Error::InvalidInput(
            "aruco detect requires single-channel (1, H, W) image".into(),
        ));
    }
    Ok((w, h))
}

/// Validate a `(1, H, W)` tensor and convert it to a grayscale `u8` buffer,
/// returning `(pixels, width, height)`.
pub(crate) fn tensor_to_gray<T: Float>(image: &CpuTensor<T>) -> Result<(Vec<u8>, usize, usize)> {
    let (h, w) = (image.shape.height, image.shape.width);
    if image.shape.channels != 1 || h == 0 || w == 0 {
        return Err(Error::InvalidInput(
            "aruco detect requires single-channel (1, H, W) image".into(),
        ));
    }
    // The range belongs to the image, not to the pixel: 1.0 is white in a
    // 0-to-1 image and nearly black in a 0-to-255 one. Smoothing and resizing
    // overshoot 1, so the line is drawn at 2; a 0-to-255 image that dark shows
    // no marker anyway.
    let data = image.as_slice()?;
    let brightest = data.iter().fold(0.0, |m, &v| f64::max(m, v.to_f64()));
    let scale = if brightest <= 2.0 { 255.0 } else { 1.0 };
    let gray = data
        .iter()
        .map(|&v| (v.to_f64() * scale).round().clamp(0.0, 255.0) as u8)
        .collect();
    Ok((gray, w, h))
}

/// Hamming distance between a payload sampled in image orientation and the
/// code of marker `id`, when the marker's top-left corner is image corner
/// `top_left` (0 = top-left, then clockwise). Like OpenCV's
/// `Dictionary::getDistanceToId(bits, id, false)` on bits extracted in the
/// marker's own orientation. `None` when `id` is not in the dictionary.
pub(crate) fn payload_distance_to_id(
    dictionary: ArucoDictionary,
    payload: PayloadCells,
    id: usize,
    top_left: usize,
) -> Option<u32> {
    let code = *dictionary_codes(dictionary).get(id)?;
    // `rotate_90` turns the bit grid clockwise; the image shows the marker
    // turned clockwise `top_left` times, so turn it back.
    let side = dictionary.marker_size();
    let upright = payload.rotations(side)[(4 - top_left % 4) % 4];
    Some(upright.errors(code))
}

/// Adaptive mean threshold. Output: 1 = foreground (dark), 0 = background.
///
/// Same rule and result as `cv_imgproc::adaptive_threshold` with `MeanC`,
/// `BinaryInv`, and replicate borders: the local mean is rounded to an integer
/// and a pixel is foreground when `src - mean <= -floor(constant)`. The
/// previous shrinking window and `src < mean - constant` (float mean)
/// disagreed with that on flat regions and along the border. `win` is forced
/// odd and at least 3, which is what that function accepts.
fn adaptive_threshold(gray: &[u8], w: usize, h: usize, win: usize, constant: f64) -> Vec<u8> {
    let mut out = vec![0u8; w.saturating_mul(h)];
    if out.is_empty() || gray.len() != out.len() {
        return out;
    }
    let radius = (win / 2).max(1);
    let win = 2 * radius + 1;
    // Whether the rounded mean is at least `src + floor(constant)`, without
    // the division: `2 area (src + floor(constant)) <= 2 sum + area`.
    let below = constant.floor().clamp(-512.0, 512.0) as i64;
    if win > 1000 {
        // Past the 32-bit sums, which no detector setting needs.
        let Some(img) = image::GrayImage::from_raw(w as u32, h as u32, gray.to_vec()) else {
            return out;
        };
        return cv_imgproc::adaptive_threshold(
            &img,
            1,
            cv_imgproc::AdaptiveMethod::MeanC,
            cv_imgproc::ThresholdType::BinaryInv,
            win as u32,
            constant as f32,
        )
        .into_raw();
    }
    let below = below as i32;
    let area = (win * win) as i32;
    let row = |y: isize| {
        let y = y.clamp(0, h as isize - 1) as usize;
        &gray[y * w..(y + 1) * w]
    };
    let band = h.div_ceil(rayon::current_num_threads()).max(64);
    out.par_chunks_mut(band * w)
        .enumerate()
        .for_each(|(b, out)| {
            let first = (b * band) as isize;
            let r = radius as isize;
            // Column sums over the window's rows, with the outer columns
            // repeated `radius` times on either side, and one zero in front.
            let mut columns = vec![0i32; w];
            for y in first - r..=first + r {
                for (c, &v) in columns.iter_mut().zip(row(y)) {
                    *c += i32::from(v);
                }
            }
            let mut padded = vec![0i32; w + win];
            let mut sums = vec![0i32; w];
            for (y, out) in (first..).zip(out.chunks_mut(w)) {
                if y > first {
                    let (enter, leave) = (row(y + r), row(y - r - 1));
                    for ((c, &a), &b) in columns.iter_mut().zip(enter).zip(leave) {
                        *c += i32::from(a) - i32::from(b);
                    }
                }
                padded[1..=radius].fill(columns[0]);
                padded[radius + 1..=radius + w].copy_from_slice(&columns);
                padded[radius + w + 1..].fill(columns[w - 1]);
                let mut sum: i32 = padded[..win].iter().sum();
                for ((s, &enter), &leave) in sums.iter_mut().zip(&padded[win..]).zip(&padded) {
                    sum += enter - leave;
                    *s = sum;
                }
                for ((out, &v), &sum) in out.iter_mut().zip(row(y)).zip(&sums) {
                    *out = u8::from(2 * area * (i32::from(v) + below) <= 2 * sum + area);
                }
            }
        });
    out
}

/// OpenCV's `_findMarkerContours` on one thresholded image: the contours
/// whose length is within the perimeter limits and whose polygon
/// approximation is a convex quadrilateral with no side shorter than
/// `min_corner_distance_rate` of the contour. (The border distance is checked
/// later, on the candidate representing each group, as in OpenCV 4.7+.)
fn find_marker_quads(
    binary: Vec<u8>,
    w: usize,
    h: usize,
    p: &DetectorParameters,
) -> Result<Vec<[(f64, f64); 4]>> {
    let max_side = w.max(h) as f64;
    let min_perimeter = (p.min_marker_perimeter_rate * max_side) as usize;
    let max_perimeter = (p.max_marker_perimeter_rate * max_side) as usize;
    let binary = CpuTensor::from_vec(binary, TensorShape::new(1, h, w))?;
    let mut out = Vec::new();
    for contour in find_contours(&binary)? {
        let len = contour.points.len();
        if len < min_perimeter || len > max_perimeter {
            continue;
        }
        let contour = Contour {
            points: contour
                .points
                .iter()
                .map(|&(x, y)| (x as i32, y as i32))
                .collect(),
        };
        let approx = approx_poly_dp(
            &contour,
            len as f64 * p.polygonal_approx_accuracy_rate,
            true,
        )?;
        let approx = approx.points;
        if approx.len() != 4 || !is_contour_convex(&approx) {
            continue;
        }
        let min_side_sq = (0..4)
            .map(|k| {
                let (a, b) = (approx[k], approx[(k + 1) % 4]);
                let (dx, dy) = ((a.0 - b.0) as f64, (a.1 - b.1) as f64);
                dx * dx + dy * dy
            })
            .fold(max_side * max_side, f64::min);
        let min_corner_distance = len as f64 * p.min_corner_distance_rate;
        if min_side_sq < min_corner_distance * min_corner_distance {
            continue;
        }
        out.push([0, 1, 2, 3].map(|k| (approx[k].0 as f64, approx[k].1 as f64)));
    }
    Ok(out)
}

/// OpenCV's `isContourConvex` on integer points: every turn has the same,
/// non-zero orientation. (`cv_imgproc::is_convex` accepts collinear
/// vertices and fewer than three points, which OpenCV does not.)
fn is_contour_convex(p: &[(i32, i32)]) -> bool {
    let n = p.len();
    if n < 3 {
        return false;
    }
    let mut prev = p[n - 2];
    let mut cur = p[n - 1];
    let (mut dx0, mut dy0) = (cur.0 as i64 - prev.0 as i64, cur.1 as i64 - prev.1 as i64);
    let mut orientation = 0u8;
    for &q in p {
        prev = cur;
        cur = q;
        let (dx, dy) = (cur.0 as i64 - prev.0 as i64, cur.1 as i64 - prev.1 as i64);
        let (dxdy0, dydx0) = (dx * dy0, dy * dx0);
        orientation |= match dydx0.cmp(&dxdy0) {
            std::cmp::Ordering::Greater => 1,
            std::cmp::Ordering::Less => 2,
            std::cmp::Ordering::Equal => 3,
        };
        if orientation == 3 {
            return false;
        }
        (dx0, dy0) = (dx, dy);
    }
    true
}

/// OpenCV's `_reorderCandidatesCorners`: make the corners clockwise in the
/// image (y down) by swapping corners 1 and 3 if needed.
fn clockwise(mut c: [(f64, f64); 4]) -> [(f64, f64); 4] {
    let (dx1, dy1) = (c[1].0 - c[0].0, c[1].1 - c[0].1);
    let (dx2, dy2) = (c[2].0 - c[0].0, c[2].1 - c[0].1);
    if dx1 * dy2 - dy1 * dx2 < 0.0 {
        c.swap(1, 3);
    }
    c
}

/// Sum of the side lengths, in `f32` like OpenCV's `MarkerCandidateTree`.
fn perimeter(c: &[(f64, f64); 4]) -> f32 {
    (0..4)
        .map(|k| {
            let (dx, dy) = (c[k].0 - c[(k + 1) % 4].0, c[k].1 - c[(k + 1) % 4].1);
            (dx as f32 * dx as f32 + dy as f32 * dy as f32).sqrt()
        })
        .sum()
}

/// OpenCV's `getAverageDistance` (in `f32`): root-mean-square corner
/// distance of two quads, minimised over the four cyclic corner
/// correspondences.
fn average_corner_distance(a: &[(f64, f64); 4], b: &[(f64, f64); 4]) -> f32 {
    (0..4)
        .map(|shift| {
            (0..4)
                .map(|k| {
                    let (p, q) = (a[(k + shift) % 4], b[k]);
                    let (dx, dy) = ((p.0 - q.0) as f32, (p.1 - q.1) as f32);
                    dx * dx + dy * dy
                })
                .sum::<f32>()
                / 4.0
        })
        .fold(f32::MAX, f32::min)
        .sqrt()
}

/// OpenCV's `checkMarker1InMarker2`: every corner of `inner` lies in (or on)
/// the clockwise convex quad `outer`.
fn quad_inside_quad(inner: &[(f64, f64); 4], outer: &[(f64, f64); 4]) -> bool {
    inner.iter().all(|&(x, y)| {
        (0..4).all(|k| {
            let (a, b) = (outer[k], outer[(k + 1) % 4]);
            (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0) >= 0.0
        })
    })
}

/// OpenCV's `_getBorderErrors`: cells of the border ring too white to be
/// black, and too black to be white (the errors of an inverted marker).
fn border_errors(ratios: &[f32], side: usize, border: usize, threshold: f32) -> (usize, usize) {
    let cells = side + 2 * border;
    let mut errors = (0, 0);
    for y in 0..cells {
        for x in 0..cells {
            let in_border = y < border || x < border || y >= cells - border || x >= cells - border;
            if in_border {
                let ratio = ratios[y * cells + x];
                errors.0 += usize::from(ratio > threshold);
                errors.1 += usize::from(ratio < 1.0 - threshold);
            }
        }
    }
    errors
}

/// OpenCV 5.1's `_getMarkerConfidence` (aruco_detector.cpp): 1 minus the mean
/// over all cells of the fraction of their pixels with the wrong colour.
/// `code` is the marker as the image shows it.
fn marker_confidence(ratios: &[f32], code: u64, side: usize, border: usize) -> f32 {
    let cells = side + 2 * border;
    let mut wrong = 0f32;
    for y in 0..cells {
        for x in 0..cells {
            let payload =
                (border..side + border).contains(&y) && (border..side + border).contains(&x);
            let white = payload && (code >> ((y - border) * side + x - border)) & 1 != 0;
            let ratio = ratios[y * cells + x];
            wrong += if white { 1.0 - ratio } else { ratio };
        }
    }
    (1.0 - wrong / (cells * cells) as f32).clamp(0.0, 1.0)
}

/// OpenCV's `Dictionary::identify`: the first marker id (in dictionary
/// order) whose closest rotation is within `max_correction` cells of the
/// payload, with that rotation as quarter turns counter-clockwise of the
/// marker in the image, and the number of wrong cells.
fn identify_payload(
    payload: PayloadCells,
    codes: &[u64],
    side: usize,
    max_correction: u32,
) -> Option<(usize, usize, u32)> {
    // `rotate_90` turns clockwise: if the payload turned clockwise `r` times
    // equals the code, the image shows the marker turned counter-clockwise
    // `r` times, which is OpenCV's rotation `r`.
    let rotations = payload.rotations(side);
    codes.iter().enumerate().find_map(|(id, &code)| {
        let (dist, rot) = rotations
            .iter()
            .enumerate()
            .map(|(r, cells)| (cells.errors(code), r))
            .fold(
                (u32::MAX, 0),
                |best, cur| if cur.0 < best.0 { cur } else { best },
            );
        (dist <= max_correction).then_some((id, rot, dist))
    })
}

fn rotate_variants(code: u64, side: usize) -> [u64; 4] {
    let mut out = [0u64; 4];
    out[0] = code;
    for i in 1..4 {
        out[i] = rotate_90(out[i - 1], side);
    }
    out
}

fn rotate_90(code: u64, side: usize) -> u64 {
    let mut out = 0u64;
    for y in 0..side {
        for x in 0..side {
            if ((code >> (y * side + x)) & 1) != 0 {
                let nx = side - 1 - y;
                let ny = x;
                out |= 1u64 << (ny * side + nx);
            }
        }
    }
    out
}

/// Marker codes from the embedded OpenCV tables: bit `y * side + x` is
/// payload cell `(x, y)`, 1 for white, as OpenCV's `getBitsFromByteList`.
///
/// The tables store each rotation-0 code row-major and MSB-first, with the
/// bits of a last, partial byte right-aligned (36 bits of a 6x6 marker end in
/// the low nibble of byte 4). A previous revision read the bits into the code
/// in reverse (turning every marker by 180 degrees), took the last byte's
/// bits from the high end, and drew bit 1 as black, so its markers were not
/// OpenCV's.
fn dictionary_codes(dict: ArucoDictionary) -> Vec<u64> {
    use crate::aruco_tables as t;
    let side = dict.marker_size();
    let nb = (side * side).div_ceil(8);
    // The 4x4, 5x5 and 6x6 ArUco tables hold all four rotations of each code,
    // the others only rotation 0.
    let (table, stride): (&[u8], usize) = match dict {
        ArucoDictionary::AprilTag16h5 => (&t::APRILTAG_16H5_BYTES, nb),
        ArucoDictionary::AprilTag25h9 => (&t::APRILTAG_25H9_BYTES, nb),
        ArucoDictionary::AprilTag36h10 => (&t::APRILTAG_36H10_BYTES, nb),
        ArucoDictionary::AprilTag36h11 => (&t::APRILTAG_36H11_BYTES, nb),
        ArucoDictionary::ArucoOriginal => (&t::ARUCO_ORIGINAL_BYTES, nb),
        ArucoDictionary::ArucoMip36h12 => (&t::ARUCO_MIP_36H12_BYTES, nb),
        _ => match side {
            4 => (&t::DICT_4X4_BYTES, 4 * nb),
            5 => (&t::DICT_5X5_BYTES, 4 * nb),
            6 => (&t::DICT_6X6_BYTES, 4 * nb),
            _ => (&t::DICT_7X7_BYTES, nb),
        },
    };
    (0..dict.dict_size())
        .map(|id| decode_code(&table[id * stride..id * stride + nb], side))
        .collect()
}

/// One rotation-0 code in OpenCV's byte-list format (`nb` bytes, row-major,
/// MSB-first, last partial byte right-aligned) as a code with bit
/// `y * side + x` for cell `(x, y)`.
fn decode_code(bytes: &[u8], side: usize) -> u64 {
    let bits = side * side;
    let nb = bits.div_ceil(8);
    let last_byte_bits = bits - 8 * (nb - 1);
    let mut code = 0u64;
    for b in 0..bits {
        let in_byte = if b / 8 == nb - 1 { last_byte_bits } else { 8 };
        code |= u64::from((bytes[b / 8] >> (in_byte - 1 - b % 8)) & 1) << b;
    }
    code
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// OpenCV's `isContourConvex`: both orientations are convex; a reflex or
    /// a straight vertex is not.
    #[test]
    fn contour_convexity() {
        assert!(is_contour_convex(&[(0, 0), (10, 0), (10, 10), (0, 10)]));
        assert!(is_contour_convex(&[(0, 0), (0, 10), (10, 10), (10, 0)]));
        assert!(!is_contour_convex(&[(0, 0), (10, 0), (3, 3), (0, 10)]));
        assert!(!is_contour_convex(&[(0, 0), (5, 0), (10, 0), (0, 10)]));
        assert!(!is_contour_convex(&[(0, 0), (1, 1)]));
    }

    #[test]
    fn dictionary_marker_size() {
        assert_eq!(ArucoDictionary::Dict4x4_50.marker_size(), 4);
        assert_eq!(ArucoDictionary::Dict5x5_100.marker_size(), 5);
        assert_eq!(ArucoDictionary::Dict6x6_250.marker_size(), 6);
    }

    #[test]
    fn dictionary_dict_size() {
        assert_eq!(ArucoDictionary::Dict4x4_50.dict_size(), 50);
        assert_eq!(ArucoDictionary::Dict5x5_100.dict_size(), 100);
        assert_eq!(ArucoDictionary::Dict6x6_250.dict_size(), 250);
    }

    #[test]
    fn dictionary_get_marker_valid() {
        let grid = ArucoDictionary::Dict4x4_50.get_marker(0).unwrap();
        assert_eq!(grid.len(), 4);
        assert_eq!(grid[0].len(), 4);
        // Each cell is 0 or 1.
        for row in &grid {
            for &v in row {
                assert!(v == 0 || v == 1);
            }
        }
    }

    #[test]
    fn dictionary_get_marker_out_of_range() {
        assert!(ArucoDictionary::Dict4x4_50.get_marker(999).is_none());
    }

    #[test]
    fn dictionary_uniqueness_and_hamming() {
        let codes = dictionary_codes(ArucoDictionary::Dict4x4_50);
        assert_eq!(codes.len(), 50);
        // All codes must be unique.
        for i in 0..codes.len() {
            for j in (i + 1)..codes.len() {
                assert_ne!(codes[i], codes[j], "duplicate code at ids {} and {}", i, j);
            }
        }
        // Minimum pairwise Hamming distance should be > 0.
        let mut min_dist = u32::MAX;
        for i in 0..codes.len() {
            for j in (i + 1)..codes.len() {
                let d = (codes[i] ^ codes[j]).count_ones();
                min_dist = min_dist.min(d);
            }
        }
        // All codes are distinct, so minimum pairwise Hamming distance must be >= 1.
        assert!(
            min_dist >= 1,
            "minimum Hamming distance too low: {}",
            min_dist
        );
    }

    #[test]
    fn draw_marker_dimensions() {
        let img = draw_marker(ArucoDictionary::Dict4x4_50, 0, 60).unwrap();
        assert_eq!(img.shape.channels, 1);
        assert_eq!(img.shape.height, 60);
        assert_eq!(img.shape.width, 60);
    }

    #[test]
    fn draw_marker_has_black_border() {
        let size = 60usize;
        let img = draw_marker(ArucoDictionary::Dict4x4_50, 0, size).unwrap();
        let data = img.as_slice().unwrap();
        // Top row should be all black (0).
        for x in 0..size {
            assert_eq!(data[x], 0, "top border pixel at x={} should be black", x);
        }
        // Bottom row.
        for x in 0..size {
            assert_eq!(
                data[(size - 1) * size + x],
                0,
                "bottom border pixel at x={} should be black",
                x
            );
        }
    }

    #[test]
    fn draw_marker_invalid_id() {
        assert!(draw_marker(ArucoDictionary::Dict4x4_50, 9999, 60).is_err());
    }

    #[test]
    fn detect_from_generated_marker() {
        // Generate marker id=7, embed in a white canvas, detect it.
        let marker_size = 60usize;
        let canvas_w = 200usize;
        let canvas_h = 160usize;
        let marker = draw_marker(ArucoDictionary::Dict4x4_50, 7, marker_size).unwrap();
        let marker_data = marker.as_slice().unwrap();

        // Build a white canvas and blit the marker into it.
        let mut canvas = vec![255u8; canvas_w * canvas_h];
        let ox = 40usize;
        let oy = 30usize;
        for y in 0..marker_size {
            for x in 0..marker_size {
                canvas[(oy + y) * canvas_w + (ox + x)] = marker_data[y * marker_size + x];
            }
        }
        let tensor =
            CpuTensor::<u8>::from_vec(canvas, TensorShape::new(1, canvas_h, canvas_w)).unwrap();

        let detector = ArucoDetector::new(ArucoDictionary::Dict4x4_50);
        let detections = detector.detect_u8(&tensor).unwrap();
        assert!(
            detections.iter().any(|d| d.id == 7),
            "marker id=7 not detected; found {:?}",
            detections.iter().map(|d| d.id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn detect_float_image() {
        // Same test but with f32 normalised image.
        let marker_size = 60usize;
        let canvas_w = 200usize;
        let canvas_h = 160usize;
        let marker = draw_marker(ArucoDictionary::Dict4x4_50, 3, marker_size).unwrap();
        let marker_data = marker.as_slice().unwrap();

        let mut canvas_f32 = vec![1.0f32; canvas_w * canvas_h]; // white
        let ox = 50usize;
        let oy = 40usize;
        for y in 0..marker_size {
            for x in 0..marker_size {
                canvas_f32[(oy + y) * canvas_w + (ox + x)] =
                    marker_data[y * marker_size + x] as f32 / 255.0;
            }
        }
        let tensor =
            CpuTensor::<f32>::from_vec(canvas_f32, TensorShape::new(1, canvas_h, canvas_w))
                .unwrap();

        let detector = ArucoDetector::new(ArucoDictionary::Dict4x4_50);
        let detections = detector.detect(&tensor).unwrap();
        assert!(
            detections.iter().any(|d| d.id == 3),
            "marker id=3 not detected in f32 image; found {:?}",
            detections.iter().map(|d| d.id).collect::<Vec<_>>()
        );
    }

    /// A camera image as floats finds what the same image as `u8` finds,
    /// whether it runs from 0 to 255 or from 0 to 1. The range was guessed per
    /// pixel, so in a 0-to-255 image the darkest pixels, those of value 1,
    /// became white; and in a 0-to-1 image a pixel a little above 1, as any
    /// smoothing or resizing leaves behind, became black.
    #[test]
    fn a_float_image_is_read_like_the_u8_one() {
        let (w, h, size) = (200usize, 160usize, 60usize);
        let code = draw_marker(ArucoDictionary::Dict4x4_50, 3, size).unwrap();
        let code = code.as_slice().unwrap();
        // Black prints as 1, white as 200.
        let mut img = vec![200u8; w * h];
        for y in 0..size {
            for x in 0..size {
                img[(40 + y) * w + 50 + x] = if code[y * size + x] == 0 { 1 } else { 200 };
            }
        }
        let shape = TensorShape::new(1, h, w);
        let detector = ArucoDetector::new(ArucoDictionary::Dict4x4_50);
        let corners = |found: Vec<DetectedMarker>| -> Vec<(usize, [(f64, f64); 4])> {
            found.iter().map(|m| (m.id, m.corners)).collect()
        };
        let as_u8 = CpuTensor::from_vec(img.clone(), shape).unwrap();
        let expected = corners(detector.detect_u8(&as_u8).unwrap());
        assert_eq!(expected.len(), 1);

        // 0 to 255, then 0 to 1 with white at 1.02.
        for scale in [1.0f32, 1.02 / 200.0] {
            let float: Vec<f32> = img.iter().map(|&v| f32::from(v) * scale).collect();
            let float = CpuTensor::from_vec(float, shape).unwrap();
            let found = corners(detector.detect(&float).unwrap());
            assert_eq!(found, expected, "scale {scale}");
        }
    }

    #[test]
    fn detect_multiple_markers_synthetic() {
        let marker_size = 48usize;
        let canvas_w = 400usize;
        let canvas_h = 200usize;
        let mut canvas = vec![255u8; canvas_w * canvas_h];

        let ids_to_place = [0usize, 5, 12];
        let offsets = [(10, 10), (160, 10), (310, 10)];

        for (&id, &(ox, oy)) in ids_to_place.iter().zip(offsets.iter()) {
            let m = draw_marker(ArucoDictionary::Dict4x4_50, id, marker_size).unwrap();
            let md = m.as_slice().unwrap();
            for y in 0..marker_size {
                for x in 0..marker_size {
                    canvas[(oy + y) * canvas_w + (ox + x)] = md[y * marker_size + x];
                }
            }
        }

        let tensor =
            CpuTensor::<u8>::from_vec(canvas, TensorShape::new(1, canvas_h, canvas_w)).unwrap();
        let detector = ArucoDetector::new(ArucoDictionary::Dict4x4_50);
        let detections = detector.detect_u8(&tensor).unwrap();
        let found_ids: Vec<usize> = detections.iter().map(|d| d.id).collect();
        for &id in &ids_to_place {
            assert!(
                found_ids.contains(&id),
                "expected id={} not in {:?}",
                id,
                found_ids
            );
        }
    }

    #[test]
    fn detect_empty_image_no_crash() {
        let tensor =
            CpuTensor::<u8>::from_vec(vec![255u8; 100 * 80], TensorShape::new(1, 80, 100)).unwrap();
        let detector = ArucoDetector::new(ArucoDictionary::Dict4x4_50);
        let det = detector.detect_u8(&tensor).unwrap();
        assert!(det.is_empty());
    }

    #[test]
    fn detect_rejects_multi_channel() {
        let tensor =
            CpuTensor::<u8>::from_vec(vec![128u8; 3 * 10 * 10], TensorShape::new(3, 10, 10))
                .unwrap();
        let detector = ArucoDetector::new(ArucoDictionary::Dict4x4_50);
        assert!(detector.detect_u8(&tensor).is_err());
    }

    #[test]
    fn pose_estimation_runs() {
        // Smoke test: generate a marker, detect it, run pose estimation.
        let marker_size = 60usize;
        let canvas_w = 200usize;
        let canvas_h = 160usize;
        let marker = draw_marker(ArucoDictionary::Dict4x4_50, 1, marker_size).unwrap();
        let marker_data = marker.as_slice().unwrap();

        let mut canvas = vec![255u8; canvas_w * canvas_h];
        let ox = 40usize;
        let oy = 30usize;
        for y in 0..marker_size {
            for x in 0..marker_size {
                canvas[(oy + y) * canvas_w + (ox + x)] = marker_data[y * marker_size + x];
            }
        }
        let tensor =
            CpuTensor::<u8>::from_vec(canvas, TensorShape::new(1, canvas_h, canvas_w)).unwrap();

        let detector = ArucoDetector::new(ArucoDictionary::Dict4x4_50);
        let detections = detector.detect_u8(&tensor).unwrap();
        assert!(!detections.is_empty());

        let cam = [[200.0, 0.0, 100.0], [0.0, 200.0, 80.0], [0.0, 0.0, 1.0]];
        let dist = [0.0, 0.0, 0.0, 0.0, 0.0];
        let result = estimate_marker_pose(&detections[0], 0.05, &cam, &dist);
        assert!(result.is_ok(), "pose estimation failed: {:?}", result.err());
        let (rvec, tvec) = result.unwrap();
        // Translation should be roughly in front of the camera (positive Z).
        // With synthetic data, just check it produced finite values.
        assert!(rvec.iter().all(|v| v.is_finite()), "rvec not finite");
        assert!(tvec.iter().all(|v| v.is_finite()), "tvec not finite");
    }

    /// `cv2.aruco.generateImageMarker` asserts `sidePixels >= markerSize + 2`.
    /// A 7x7 marker of 6 pixels used to come out without some of its cells.
    #[test]
    fn a_marker_needs_a_pixel_per_cell() {
        for (dictionary, cells) in [
            (ArucoDictionary::Dict4x4_50, 6),
            (ArucoDictionary::Dict7x7_50, 9),
            (ArucoDictionary::AprilTag36h11, 8),
        ] {
            assert!(draw_marker(dictionary, 0, cells - 1).is_err());
            assert!(draw_marker(dictionary, 0, cells).is_ok());
        }
    }

    #[test]
    fn dict_5x5_and_6x6_generate() {
        let codes_5 = dictionary_codes(ArucoDictionary::Dict5x5_50);
        assert_eq!(codes_5.len(), 50);
        let codes_6 = dictionary_codes(ArucoDictionary::Dict6x6_250);
        assert_eq!(codes_6.len(), 250);
    }

    /// OpenCV `adaptiveThreshold` mean / replicate / `THRESH_BINARY_INV`.
    ///
    /// A flat field with integer `C = 0` is entirely foreground: the rounded
    /// mean equals the pixel, and BinaryInv keeps `src <= mean - floor(C)`.
    /// The shrinking-window `src < mean - C` rule marked none of those pixels.
    /// The ramp, including its border, must match `cv_imgproc` byte for byte.
    #[test]
    fn adaptive_threshold_matches_opencv_mean_replicate_binary_inv() {
        let (w, h) = (5usize, 5usize);
        let flat = vec![100u8; w * h];
        let got = adaptive_threshold(&flat, w, h, 3, 0.0);
        assert!(
            got.iter().all(|&v| v == 1),
            "flat field must match OpenCV BinaryInv (all foreground), got {got:?}"
        );

        let ramp: Vec<u8> = (0..w * h).map(|i| (i * 17) as u8).collect();
        let got = adaptive_threshold(&ramp, w, h, 3, 7.0);
        let img = image::GrayImage::from_raw(w as u32, h as u32, ramp).unwrap();
        let expect = cv_imgproc::adaptive_threshold(
            &img,
            1,
            cv_imgproc::AdaptiveMethod::MeanC,
            cv_imgproc::ThresholdType::BinaryInv,
            3,
            7.0,
        );
        assert_eq!(got, expect.into_raw());
    }

    /// The threshold equals `cv_imgproc`'s on noise, for every window of the
    /// detector and larger, windows wider than the image, and any constant.
    #[test]
    fn adaptive_threshold_equals_cv_imgproc() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        for (w, h) in [(1, 1), (1, 9), (7, 2), (31, 40), (97, 150)] {
            let noise: Vec<u8> = (0..w * h)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    // Noise of a few levels on a ramp, so that ties happen.
                    (i * 200 / (w * h)) as u8 + (seed >> 33) as u8 % 24
                })
                .collect();
            let img = image::GrayImage::from_raw(w as u32, h as u32, noise.clone()).unwrap();
            for win in [3, 13, 23, 45, 151] {
                for constant in [7.0, 0.0, 2.5, -3.0, -1.5] {
                    let expect = cv_imgproc::adaptive_threshold(
                        &img,
                        1,
                        cv_imgproc::AdaptiveMethod::MeanC,
                        cv_imgproc::ThresholdType::BinaryInv,
                        win as u32,
                        constant as f32,
                    );
                    let got = adaptive_threshold(&noise, w, h, win, constant);
                    assert!(got == expect.into_raw(), "{w}x{h} {win} {constant}");
                }
            }
        }
    }
}
