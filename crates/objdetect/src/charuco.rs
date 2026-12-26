//! ChArUco board detection — fiducial marker board with chessboard corners
//!
//! A ChArUco board combines ArUco markers with a chessboard pattern for
//! precise camera calibration and sub-pixel corner refinement.
//!
//! Detection follows OpenCV's `cv::aruco::CharucoDetector::detectBoard`
//! (objdetect, OpenCV 4.x):
//!
//! 1. detect the ArUco markers, keeping the rejected candidates;
//! 2. with [`CharucoParameters::try_refine_markers`], recover board markers
//!    from the rejected candidates (`refineDetectedMarkers`);
//! 3. interpolate the chessboard corners, from a camera pose when
//!    [`CharucoParameters::camera_matrix`] is set (`interpolateCornersCharucoApproxCalib`)
//!    and from one local homography per marker otherwise
//!    (`interpolateCornersCharucoLocalHom`);
//! 4. drop corners closer than 2 px to the image border and refine the rest
//!    with `cornerSubPix`, each in the largest window that stays clear of the
//!    neighbouring marker corners (`getMaximumSubPixWindowSizes`);
//! 5. drop corners seen by fewer than [`CharucoParameters::min_markers`]
//!    adjacent markers (`filterCornersWithoutMinMarkers`);
//! 6. with [`CharucoParameters::check_markers`], reject the whole result when
//!    the markers contradict the board layout (`checkBoard`).
//!
//! `check_markers` additionally removes individual markers that disagree with
//! the markers around them before any of that runs; OpenCV has no such step
//! (see [`CharucoParameters::check_markers`]).

use crate::aruco::{
    ArucoDetector, ArucoDictionary, CornerRefineMethod, DetectedMarker, RejectedCandidate,
    payload_distance_to_id, tensor_to_gray,
};
use cv_calib3d::{
    SubpixCriteria, corner_subpix_with, hartley_normalize, project_points_with_distortion,
    solve_dlt_homography, solve_pnp_refine, undistort_points,
};
use cv_core::{CameraIntrinsics, CpuTensor, Distortion, Error, Float, Pose, Result};
use image::GrayImage;
use nalgebra::{Matrix3, Point2, Point3, SMatrix, SVector, Vector3};
use rayon::prelude::*;
use std::collections::HashMap;

/// `selectAndRefineChessboardCorners` keeps corners at least this far inside
/// the image.
const MIN_DIST_TO_BORDER: f64 = 2.0;
/// `RefineParameters::minRepDistance`: how close (largest corner distance, in
/// pixels) a rejected candidate must lie to a projected missing marker.
const REFINE_MIN_REP_DISTANCE: f64 = 10.0;
/// `RefineParameters::errorCorrectionRate`.
const REFINE_ERROR_CORRECTION_RATE: f64 = 3.0;
/// Smallest marker set the leave-one-out consistency check runs on. With
/// three markers the homography fitted to the other two is exactly
/// determined, so it absorbs an outlier and cannot tell which marker is wrong.
const CONSISTENCY_MIN_MARKERS: usize = 4;
/// Markers around a marker that predict where it must be.
const CONSISTENCY_NEIGHBOURS: usize = 4;

/// ChArUco board combining ArUco markers with chessboard pattern
#[derive(Clone)]
pub struct CharucoBoard {
    /// Number of chessboard squares along X.
    pub squares_x: usize,
    /// Number of chessboard squares along Y.
    pub squares_y: usize,
    /// Side of one chessboard square, in world units.
    pub square_length: f64,
    /// Side of one embedded marker, in world units.
    pub marker_length: f64,
    /// Dictionary the embedded markers are drawn from.
    pub dictionary: ArucoDictionary,
    /// The layout of OpenCV before 4.6 (`CharucoBoard::setLegacyPattern`),
    /// which other generators still use: with an even `squares_y` the top-left
    /// square is white and holds the first marker. Boards with an odd
    /// `squares_y` are the same either way. `false` by default.
    pub legacy_pattern: bool,
    /// Dictionary id of every marker, row-major (the `ids` of OpenCV's
    /// `CharucoBoard`). `None`, the default, means `0, 1, 2, ...`. The
    /// detector reports a list of the wrong length or with repeated ids as
    /// `Error::InvalidInput`.
    pub marker_ids: Option<Vec<usize>>,
}

impl CharucoBoard {
    /// A board of `squares_x` x `squares_y` squares. Markers sit on the cells
    /// where `row + col` is odd, with ids assigned row-major (OpenCV layout).
    ///
    /// ```
    /// use cv_objdetect::aruco::ArucoDictionary;
    /// use cv_objdetect::charuco::CharucoBoard;
    ///
    /// // A board printed with OpenCV 4.5, its markers numbered from 100.
    /// let mut board = CharucoBoard::new(5, 4, 0.04, 0.03, ArucoDictionary::Dict4x4_250);
    /// board.legacy_pattern = true;
    /// board.marker_ids = Some((100..110).collect());
    /// // The first marker sits in the top-left square.
    /// let first = board.marker_object_points()[0][0];
    /// assert!((first.x - 0.005).abs() < 1e-12 && (first.y - 0.005).abs() < 1e-12);
    /// ```
    pub fn new(
        squares_x: usize,
        squares_y: usize,
        square_length: f64,
        marker_length: f64,
        dictionary: ArucoDictionary,
    ) -> Self {
        Self {
            squares_x,
            squares_y,
            square_length,
            marker_length,
            dictionary,
            legacy_pattern: false,
            marker_ids: None,
        }
    }

    /// Chessboard corner world coordinates (z=0 plane).
    ///
    /// Corners lie at the interior grid INTERSECTIONS: (col*L, row*L) with
    /// col in 1..squares_x, row in 1..squares_y, ordered row-major so
    /// that index i corresponds to corner id i from `interpolate_corners`
    /// (which builds `(squares_x-1) * (squares_y-1)` ids). A previous revision
    /// iterated `1..squares_x-1` / `1..squares_y-1`, producing only
    /// `(squares_x-2) * (squares_y-2)` points so the id contract did not hold.
    /// Even earlier it used square CENTERS ((col+0.5)*L), offsetting every
    /// calibration observation by half a square.
    pub fn chessboard_corners(&self) -> Vec<Point3<f64>> {
        let mut pts = Vec::new();
        for row in 1..self.squares_y {
            for col in 1..self.squares_x {
                pts.push(Point3::new(
                    col as f64 * self.square_length,
                    row as f64 * self.square_length,
                    0.0,
                ));
            }
        }
        pts
    }

    /// World coordinates (z=0 plane) of the four corners of every marker,
    /// in the order top-left, top-right, bottom-right, bottom-left (OpenCV's
    /// `Board::getObjPoints`).
    ///
    /// Marker `i` sits centred in the `i`-th white cell (row-major), inset by
    /// `(square_length - marker_length) / 2`. Its id is `i`, unless
    /// [`marker_ids`](Self::marker_ids) says otherwise.
    pub fn marker_object_points(&self) -> Vec<[Point3<f64>; 4]> {
        let l = self.square_length;
        let m = self.marker_length;
        let inset = (l - m) / 2.0;
        self.marker_cells()
            .into_iter()
            .map(|(col, row)| {
                let x0 = col as f64 * l + inset;
                let y0 = row as f64 * l + inset;
                [
                    Point3::new(x0, y0, 0.0),
                    Point3::new(x0 + m, y0, 0.0),
                    Point3::new(x0 + m, y0 + m, 0.0),
                    Point3::new(x0, y0 + m, 0.0),
                ]
            })
            .collect()
    }

    fn marker_cells(&self) -> Vec<(usize, usize)> {
        marker_cells(self.squares_x, self.squares_y, self.legacy_pattern)
    }
}

/// Cell `(col, row)` of each marker, row-major: the white cells, which are
/// those with `row + col` odd, or even on a legacy board with an even number
/// of rows (see [`CharucoBoard::legacy_pattern`]).
pub(crate) fn marker_cells(
    squares_x: usize,
    squares_y: usize,
    legacy_pattern: bool,
) -> Vec<(usize, usize)> {
    let parity = usize::from(!(legacy_pattern && squares_y.is_multiple_of(2)));
    (0..squares_y)
        .flat_map(|row| (0..squares_x).map(move |col| (col, row)))
        .filter(|(col, row)| (row + col) % 2 == parity)
        .collect()
}

/// For each chessboard corner id, the markers that touch it (as positions in
/// the board's marker list) and the index of the marker corner lying on it
/// (OpenCV's `getNearestMarkerIdx` / `getNearestMarkerCorners`). An interior
/// corner meets four squares, two of them white, so each list has exactly two
/// entries.
fn nearest_markers(board: &CharucoBoard) -> Vec<Vec<(usize, usize)>> {
    let (squares_x, squares_y) = (board.squares_x, board.squares_y);
    if squares_x < 2 || squares_y < 2 {
        return Vec::new();
    }
    let mut id_of_cell = vec![None; squares_x * squares_y];
    for (id, &(col, row)) in board.marker_cells().iter().enumerate() {
        id_of_cell[row * squares_x + col] = Some(id);
    }
    let mut out = Vec::with_capacity((squares_x - 1) * (squares_y - 1));
    for gy in 1..squares_y {
        for gx in 1..squares_x {
            // Grid point (gx, gy) is the BR corner of cell (gx-1, gy-1), the BL
            // corner of (gx, gy-1), the TR corner of (gx-1, gy) and the TL
            // corner of (gx, gy). Marker corners are TL, TR, BR, BL = 0..4.
            let mut adjacent = Vec::with_capacity(2);
            for (col, row, corner) in [
                (gx - 1, gy - 1, 2),
                (gx, gy - 1, 3),
                (gx - 1, gy, 1),
                (gx, gy, 0),
            ] {
                if let Some(id) = id_of_cell[row * squares_x + col] {
                    adjacent.push((id, corner));
                }
            }
            out.push(adjacent);
        }
    }
    out
}

/// ChArUco detection parameters (OpenCV's `cv::aruco::CharucoParameters`).
#[derive(Clone)]
pub struct CharucoParameters {
    /// Camera intrinsics `[fx 0 cx; 0 fy cy; 0 0 1]`.
    ///
    /// When set, corners are interpolated by approximate calibration, as
    /// OpenCV's `interpolateCornersCharucoApproxCalib`: the board pose is
    /// solved from every detected marker corner (homography decomposition
    /// refined by Levenberg-Marquardt on the distorted reprojection error,
    /// OpenCV's planar `solvePnP`), and all chessboard corners are projected
    /// with that pose and [`dist_coeffs`](Self::dist_coeffs).
    ///
    /// When `None`, each corner is projected through the homography of each
    /// adjacent detected marker (marker plane to image, from its own four
    /// corners) and the two projections are averaged, as OpenCV's
    /// `interpolateCornersCharucoLocalHom`. This is exact under any
    /// perspective when the marker corners are; it does not model lens
    /// distortion.
    ///
    /// A skewed matrix (non-zero `[0][1]`), a bottom row other than
    /// `[0 0 1]` or a non-positive focal length is rejected by `detect` with
    /// `Error::InvalidInput`, since the projection model cannot represent it.
    pub camera_matrix: Option<Matrix3<f64>>,
    /// Distortion coefficients in OpenCV order `[k1, k2, p1, p2, k3, ...]`;
    /// only used together with `camera_matrix`.
    ///
    /// Accepts 4 or 5 coefficients, or more if every coefficient past `k3`
    /// is zero; the rational, thin-prism and tilt terms OpenCV accepts in
    /// 8/12/14-element vectors are not modelled and are reported as
    /// `Error::InvalidInput` when non-zero.
    pub dist_coeffs: Option<Vec<f64>>,
    /// How many of a corner's two adjacent markers must be detected for the
    /// corner to be reported: 0, 1 or 2 (OpenCV's `minMarkers`, default 2).
    /// Only the pose mode can produce a corner with no adjacent marker
    /// detected, so 0 differs from 1 only when `camera_matrix` is set. Values
    /// above 2 are rejected by `detect` with `Error::InvalidInput`.
    pub min_markers: usize,
    /// Try to recover board markers the ArUco detector rejected, as OpenCV's
    /// `refineDetectedMarkers` with default `RefineParameters`.
    ///
    /// The missing markers are projected through the homography fitted to
    /// the detected ones; a rejected candidate is accepted for a missing
    /// marker when, in its best cyclic corner order, every corner lies within
    /// 10 px of the projection (`minRepDistance`) and its payload, read in
    /// that orientation, is fewer than `maxCorrectionBits * 3` bits
    /// (`errorCorrectionRate`) from the expected code. The rescued marker's
    /// corners are reordered to the board's orientation, and refined when the
    /// detector's `corner_refinement_method` is `Subpix`. Needs at least one
    /// detected marker. Only `detect` has rejected candidates to work with.
    pub try_refine_markers: bool,
    /// Check the markers against the board layout.
    ///
    /// Two checks run when this is set:
    ///
    /// - **OpenCV `checkBoard`**: after interpolation, each corner must be
    ///   closer to the corners of its own two markers than to the centre of
    ///   any other detected marker, and closer to its marker corner than to
    ///   the midpoints of that corner's two edges. If any corner fails, the
    ///   board is taken to be built incorrectly and *no* corners are
    ///   returned, as OpenCV does.
    /// - **Per-marker consistency (not in OpenCV)**: before interpolation,
    ///   each marker's corners are predicted from the four detected markers
    ///   nearest to it on the board, through a homography fitted to them. The
    ///   marker with the largest mean prediction error is dropped while that
    ///   error exceeds half the smallest distance between two marker cells
    ///   (`√2/2 · square_length`, scaled to pixels by the marker's own size),
    ///   repeating on the rest. Because the prediction is local, lens
    ///   distortion does not make correct markers look wrong. A marker is
    ///   dropped only if it also contradicts its neighbours without any one
    ///   of them and the homography of all other markers, so a wrong
    ///   neighbour does not take it along.
    ///   A misidentified marker therefore loses only its own corners instead
    ///   of corrupting its neighbours. Every copy of a repeated id is checked
    ///   on its own, so the first *consistent* copy is the one kept (without
    ///   the check, the first copy is kept). It runs on four or more markers;
    ///   with `camera_matrix` set the corners are undistorted first. When
    ///   markers are dropped and the other setting of
    ///   [`CharucoBoard::legacy_pattern`] would keep more of them, the board
    ///   is not the one described and no corners are returned.
    pub check_markers: bool,
}

impl Default for CharucoParameters {
    /// OpenCV's defaults: no camera, `min_markers = 2`, no marker
    /// refinement, `check_markers = true`.
    fn default() -> Self {
        Self {
            camera_matrix: None,
            dist_coeffs: None,
            min_markers: 2,
            try_refine_markers: false,
            check_markers: true,
        }
    }
}

/// A detected ChArUco chessboard corner
#[derive(Debug, Clone)]
pub struct CharucoCorners {
    /// Image position of each detected interior corner.
    pub corners: Vec<[f32; 2]>,
    /// Id of each corner, `row * (squares_x - 1) + col`, in ascending order.
    pub ids: Vec<i32>,
}

impl CharucoCorners {
    fn empty() -> Self {
        Self {
            corners: Vec::new(),
            ids: Vec::new(),
        }
    }
}

/// Camera model parsed from [`CharucoParameters`].
pub(crate) struct Camera {
    pub(crate) intrinsics: CameraIntrinsics,
    pub(crate) distortion: Distortion,
}

/// ChArUco detector
pub struct CharucoDetector {
    board: CharucoBoard,
    params: CharucoParameters,
    aruco_detector: ArucoDetector,
    /// Adjacent markers of every chessboard corner, see [`nearest_markers`].
    nearest: Vec<Vec<(usize, usize)>>,
    /// Marker corner world coordinates, in the board's marker order.
    marker_obj: Vec<[Point3<f64>; 4]>,
    /// Dictionary id of each board marker.
    marker_ids: Vec<usize>,
}

impl CharucoDetector {
    /// A detector for `board` that finds markers with `detector`.
    ///
    /// As in OpenCV, the chessboard corners are refined with the iteration
    /// limit and accuracy of `detector`'s
    /// [`DetectorParameters`](crate::aruco::DetectorParameters)
    /// (`corner_refinement_max_iterations`, `corner_refinement_min_accuracy`),
    /// whatever its `corner_refinement_method`;
    /// `corner_refinement_win_size` is the half-window for corners without a
    /// detected marker next to them.
    pub fn new(board: CharucoBoard, params: CharucoParameters, detector: ArucoDetector) -> Self {
        let nearest = nearest_markers(&board);
        let marker_obj = board.marker_object_points();
        let marker_ids = board
            .marker_ids
            .clone()
            .unwrap_or_else(|| (0..marker_obj.len()).collect());
        Self {
            board,
            params,
            aruco_detector: detector,
            nearest,
            marker_obj,
            marker_ids,
        }
    }

    /// Detect ChArUco board corners from image.
    ///
    /// Detects the ArUco markers, then runs the pipeline described in the
    /// module documentation: marker refinement, corner interpolation,
    /// border filtering, `cornerSubPix` refinement, the `min_markers`
    /// filter and the board check.
    ///
    /// Marker corners come from [`ArucoDetector`] in each marker's own
    /// orientation, so the board may appear at any in-plane rotation. Without
    /// marker corner refinement they are OpenCV's polygon vertices (up to
    /// about a pixel inside the true corners), so the interpolated corners
    /// are approximate until the sub-pixel refinement.
    pub fn detect<T: Float>(&self, image: &CpuTensor<T>) -> Result<CharucoCorners> {
        let (gray, w, h) = tensor_to_gray(image)?;
        let (markers, rejected) = self.aruco_detector.detect_gray_with_rejected(&gray, w, h)?;
        let gray = GrayImage::from_raw(w as u32, h as u32, gray)
            .ok_or_else(|| Error::InvalidInput("charuco detect: image buffer size".into()))?;
        self.detect_board(&markers, &rejected, Some(&gray))
    }

    /// Corners interpolated from already detected markers, with no image: no
    /// marker refinement, border filter or sub-pixel refinement.
    #[cfg(test)]
    fn interpolate_corners(&self, markers: &[DetectedMarker]) -> Result<CharucoCorners> {
        self.detect_board(markers, &[], None)
    }

    fn detect_board(
        &self,
        markers: &[DetectedMarker],
        rejected: &[RejectedCandidate],
        image: Option<&GrayImage>,
    ) -> Result<CharucoCorners> {
        if self.params.min_markers > 2 {
            return Err(Error::InvalidInput(format!(
                "charuco min_markers must be 0, 1 or 2, got {}",
                self.params.min_markers
            )));
        }
        self.aruco_detector.params.validate_corner_refinement()?;
        let camera = self.camera()?;
        let board_index = self.board_index()?;
        if self.nearest.is_empty() {
            return Ok(CharucoCorners::empty());
        }

        // Board markers only, from here on with their position in the board's
        // marker list as id. The consistency check sees every copy of a
        // repeated id, so a copy read in the wrong place is removed before
        // the first remaining copy of each id is kept.
        let mut markers: Vec<DetectedMarker> = markers
            .iter()
            .filter_map(|m| {
                Some(DetectedMarker {
                    id: *board_index.get(&m.id)?,
                    corners: m.corners,
                })
            })
            .collect();
        if self.params.check_markers {
            let consistent = consistent_markers(&markers, &self.board, camera.as_ref());
            if consistent.len() < markers.len()
                && self.shows_the_other_pattern(&markers, consistent.len(), camera.as_ref())
            {
                return Ok(CharucoCorners::empty());
            }
            markers = consistent;
        }
        let mut seen = vec![false; self.marker_obj.len()];
        markers.retain(|m| !std::mem::replace(&mut seen[m.id], true));
        if let (true, Some(image)) = (self.params.try_refine_markers, image) {
            self.refine_markers(&mut markers, rejected, image)?;
        }

        let mut index_of_id = vec![None; self.marker_obj.len()];
        for (i, m) in markers.iter().enumerate() {
            index_of_id[m.id] = Some(i);
        }

        let mut positions = match &camera {
            Some(cam) => self.interpolate_from_pose(&markers, cam),
            None => self.interpolate_local_homography(&markers, &index_of_id),
        };

        for (id, slot) in positions.iter_mut().enumerate() {
            let Some(p) = *slot else { continue };
            let seen_by = self.nearest[id]
                .iter()
                .filter(|(mid, _)| index_of_id[*mid].is_some())
                .count();
            let inside = image.is_none_or(|img| {
                let (w, h) = (img.width() as f64, img.height() as f64);
                p[0] >= MIN_DIST_TO_BORDER
                    && p[1] >= MIN_DIST_TO_BORDER
                    && p[0] < w - MIN_DIST_TO_BORDER
                    && p[1] < h - MIN_DIST_TO_BORDER
            });
            if seen_by < self.params.min_markers
                || !inside
                || !p[0].is_finite()
                || !p[1].is_finite()
            {
                *slot = None;
            }
        }

        if let Some(img) = image {
            self.refine_subpix(img, &mut positions, &markers, &index_of_id)?;
        }

        let mut out = CharucoCorners::empty();
        for (id, p) in positions.iter().enumerate() {
            if let Some(p) = p {
                out.corners.push([p[0] as f32, p[1] as f32]);
                out.ids.push(id as i32);
            }
        }

        if self.params.check_markers && !self.check_board(&markers, &positions) {
            return Ok(CharucoCorners::empty());
        }
        Ok(out)
    }

    /// Position of each marker id in the board's marker list.
    fn board_index(&self) -> Result<HashMap<usize, usize>> {
        let expected = self.marker_obj.len();
        if self.marker_ids.len() != expected {
            return Err(Error::InvalidInput(format!(
                "charuco marker_ids: the board has {expected} markers, got {} ids",
                self.marker_ids.len()
            )));
        }
        let index: HashMap<usize, usize> = self
            .marker_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        if index.len() != expected {
            return Err(Error::InvalidInput(
                "charuco marker_ids: an id is repeated".into(),
            ));
        }
        Ok(index)
    }

    /// Parse `camera_matrix` / `dist_coeffs`.
    fn camera(&self) -> Result<Option<Camera>> {
        let Some(k) = self.params.camera_matrix else {
            return Ok(None);
        };
        let valid = k.iter().all(|v| v.is_finite())
            && k[(0, 0)] > 0.0
            && k[(1, 1)] > 0.0
            && k[(0, 1)] == 0.0
            && k[(1, 0)] == 0.0
            && k[(2, 0)] == 0.0
            && k[(2, 1)] == 0.0
            && k[(2, 2)] == 1.0;
        if !valid {
            return Err(Error::InvalidInput(format!(
                "charuco camera_matrix must be [fx 0 cx; 0 fy cy; 0 0 1] with fx, fy > 0, got {k}"
            )));
        }
        let distortion = match self.params.dist_coeffs.as_deref() {
            None | Some([]) => Distortion::none(),
            Some(c) if c.iter().any(|v| !v.is_finite()) => {
                return Err(Error::InvalidInput(
                    "charuco dist_coeffs must be finite".into(),
                ));
            }
            Some(&[k1, k2, p1, p2]) => Distortion::new(k1, k2, p1, p2, 0.0),
            Some(c) if c.len() >= 5 && c[5..].iter().all(|&v| v == 0.0) => {
                Distortion::new(c[0], c[1], c[2], c[3], c[4])
            }
            Some(c) => {
                return Err(Error::InvalidInput(format!(
                    "charuco dist_coeffs: expected [k1, k2, p1, p2(, k3)] (terms past k3 must be \
                     zero), got {} coefficients {c:?}",
                    c.len()
                )));
            }
        };
        Ok(Some(Camera {
            intrinsics: CameraIntrinsics::new(k[(0, 0)], k[(1, 1)], k[(0, 2)], k[(1, 2)], 0, 0),
            distortion,
        }))
    }

    /// `interpolateCornersCharucoLocalHom`: project each corner through the
    /// homography of every adjacent detected marker and average.
    fn interpolate_local_homography(
        &self,
        markers: &[DetectedMarker],
        index_of_id: &[Option<usize>],
    ) -> Vec<Option<[f64; 2]>> {
        let homographies: Vec<Option<Matrix3<f64>>> = markers
            .iter()
            .map(|m| {
                let src = self.marker_obj[m.id].map(|p| [p.x, p.y]);
                let dst = m.corners.map(|(x, y)| [x, y]);
                marker_homography(&src, &dst)
            })
            .collect();
        self.board
            .chessboard_corners()
            .iter()
            .zip(&self.nearest)
            .map(|(obj, adjacent)| {
                let projected: Vec<[f64; 2]> = adjacent
                    .iter()
                    .filter_map(|(mid, _)| homographies[index_of_id[*mid]?].as_ref())
                    .filter_map(|h| apply_homography(h, [obj.x, obj.y]))
                    .collect();
                match projected.as_slice() {
                    [] => None,
                    [p] => Some(*p),
                    [a, b, ..] => Some([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]),
                }
            })
            .collect()
    }

    /// `interpolateCornersCharucoApproxCalib`: solve the board pose from the
    /// marker corners and project every chessboard corner.
    fn interpolate_from_pose(
        &self,
        markers: &[DetectedMarker],
        cam: &Camera,
    ) -> Vec<Option<[f64; 2]>> {
        let n = self.nearest.len();
        let mut obj = Vec::with_capacity(markers.len() * 4);
        let mut img = Vec::with_capacity(markers.len() * 4);
        for m in markers {
            for (p, &(x, y)) in self.marker_obj[m.id].iter().zip(&m.corners) {
                obj.push(*p);
                img.push(Point2::new(x, y));
            }
        }
        if obj.len() < 4 {
            return vec![None; n];
        }
        let Some(pose) = estimate_planar_pose(&obj, &img, cam) else {
            return vec![None; n];
        };
        match project_points_with_distortion(
            &self.board.chessboard_corners(),
            &cam.intrinsics,
            &pose,
            &cam.distortion,
        ) {
            Ok(pts) => pts.into_iter().map(|p| Some([p.x, p.y])).collect(),
            Err(_) => vec![None; n],
        }
    }

    /// `selectAndRefineChessboardCorners` with `getMaximumSubPixWindowSizes`:
    /// `cornerSubPix(image, corner, Size(w, w), Size(), (MAX_ITER | EPS,
    /// cornerRefinementMaxIterations, cornerRefinementMinAccuracy))` with
    /// `w = int(d - 2)` clamped to `1..=10`, `d` the Euclidean distance to the
    /// nearest corner of an adjacent detected marker; corners without one use
    /// `cornerRefinementWinSize`. `Size()` is a zero zone of half-size 0: the
    /// window's centre pixel gets no weight.
    ///
    /// Marker corners and `corner_subpix` both put pixel centres on integers,
    /// so the point goes in and comes out as it is. OpenCV up to 4.13 moved
    /// it by half a pixel around `cornerSubPix`, which put its corners 0.5 px
    /// too far right and down; 4.14 and 5.1 dropped that
    /// (charuco_detector.cpp), and the corners agree.
    fn refine_subpix(
        &self,
        image: &GrayImage,
        positions: &mut [Option<[f64; 2]>],
        markers: &[DetectedMarker],
        index_of_id: &[Option<usize>],
    ) -> Result<()> {
        let settings = &self.aruco_detector.params;
        for (id, slot) in positions.iter_mut().enumerate() {
            let Some(p) = *slot else { continue };
            let min_dist = self.nearest[id]
                .iter()
                .filter_map(|&(mid, corner)| {
                    let (x, y) = markers[index_of_id[mid]?].corners[corner];
                    Some((x - p[0]).hypot(y - p[1]))
                })
                .reduce(f64::min);
            let half_win = match min_dist {
                Some(d) => ((d - 2.0) as i64).clamp(1, 10) as usize,
                None => settings.corner_refinement_win_size,
            };
            let mut pt = [Point2::new(p[0], p[1])];
            corner_subpix_with(
                image,
                &mut pt,
                (half_win, half_win),
                Some((0, 0)),
                SubpixCriteria {
                    max_iters: Some(settings.corner_refinement_max_iterations),
                    epsilon: Some(settings.corner_refinement_min_accuracy),
                },
            )?;
            *slot = Some([pt[0].x, pt[0].y]);
        }
        Ok(())
    }

    /// OpenCV's `CharucoDetectorImpl::checkBoard`: `false` when an
    /// interpolated corner lies closer to another marker's centre than to the
    /// corners of the two markers it was built from, or closer to the
    /// midpoint of one of its marker corner's edges than to that corner.
    fn check_board(&self, markers: &[DetectedMarker], positions: &[Option<[f64; 2]>]) -> bool {
        let dist = |a: (f64, f64), b: [f64; 2]| (a.0 - b[0]).hypot(a.1 - b[1]);
        for (id, p) in positions.iter().enumerate() {
            let Some(p) = *p else { continue };
            let adjacent = &self.nearest[id];
            let mut to_own = 0.0f64;
            let mut to_other = f64::INFINITY;
            for m in markers {
                if let Some(&(_, k)) = adjacent.iter().find(|(mid, _)| *mid == m.id) {
                    let c = m.corners[k];
                    let d = dist(c, p);
                    to_own = to_own.max(d);
                    let mid = |o: (f64, f64)| ((o.0 + c.0) / 2.0, (o.1 + c.1) / 2.0);
                    let to_edge = dist(mid(m.corners[(k + 1) % 4]), p)
                        .min(dist(mid(m.corners[(k + 3) % 4]), p));
                    if to_edge < d {
                        return false;
                    }
                } else {
                    let cx = m.corners.iter().map(|c| c.0).sum::<f64>() / 4.0;
                    let cy = m.corners.iter().map(|c| c.1).sum::<f64>() / 4.0;
                    to_other = to_other.min(dist((cx, cy), p));
                }
            }
            if to_own > 0.0 && to_other.is_finite() && to_own > to_other {
                return false;
            }
        }
        true
    }

    /// Whether the board in the image has the other marker layout (legacy or
    /// present, see [`CharucoBoard::legacy_pattern`]): more than `kept` of the
    /// markers are consistent with that one. Most markers of such a board are
    /// shifted by one square, so dropping the others would leave a consistent
    /// board with wrong corner ids.
    fn shows_the_other_pattern(
        &self,
        markers: &[DetectedMarker],
        kept: usize,
        camera: Option<&Camera>,
    ) -> bool {
        let other = CharucoBoard {
            legacy_pattern: !self.board.legacy_pattern,
            ..self.board.clone()
        };
        self.board.squares_y.is_multiple_of(2)
            && consistent_markers(markers, &other, camera).len() > kept
    }

    /// OpenCV's `refineDetectedMarkers` (default `RefineParameters`, no
    /// camera): rescue missing board markers from the rejected candidates.
    fn refine_markers(
        &self,
        markers: &mut Vec<DetectedMarker>,
        rejected: &[RejectedCandidate],
        image: &GrayImage,
    ) -> Result<()> {
        if markers.is_empty() || rejected.is_empty() {
            return Ok(());
        }
        let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) = markers
            .iter()
            .flat_map(|m| {
                self.marker_obj[m.id]
                    .map(|p| [p.x, p.y])
                    .into_iter()
                    .zip(m.corners.map(|(x, y)| [x, y]))
            })
            .unzip();
        let Some(h) = solve_dlt_homography(&src, &dst) else {
            return Ok(());
        };
        let dictionary = self.board.dictionary;
        // `maxCorrectionRecalculed`; OpenCV accepts `codeDistance < it`.
        let max_code_distance =
            (dictionary.max_correction_bits() as f64 * REFINE_ERROR_CORRECTION_RATE) as u32;

        let mut detected = vec![false; self.marker_obj.len()];
        for m in markers.iter() {
            detected[m.id] = true;
        }
        let mut used = vec![false; rejected.len()];
        let already_detected = markers.len();
        for (id, &is_detected) in detected.iter().enumerate() {
            if is_detected {
                continue;
            }
            let Some(projected) = self.marker_obj[id]
                .iter()
                .map(|p| apply_homography(&h, [p.x, p.y]))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let mut best: Option<(f64, usize, usize)> = None;
            for (j, cand) in rejected.iter().enumerate() {
                if used[j] {
                    continue;
                }
                // Best cyclic order: candidate corner `rot` is the marker's TL.
                let (dist, rot) = (0..4)
                    .map(|rot| {
                        let d = (0..4)
                            .map(|k| {
                                let (x, y) = cand.corners[(rot + k) % 4];
                                (x - projected[k][0]).hypot(y - projected[k][1])
                            })
                            .fold(0.0f64, f64::max);
                        (d, rot)
                    })
                    .fold((f64::INFINITY, 0), |a, b| if b.0 < a.0 { b } else { a });
                let limit = best.map_or(REFINE_MIN_REP_DISTANCE, |b| b.0);
                if dist >= limit {
                    continue;
                }
                let marker_id = self.marker_ids[id];
                let Some(code_distance) =
                    payload_distance_to_id(dictionary, cand.payload, marker_id, rot)
                else {
                    continue;
                };
                if code_distance < max_code_distance {
                    best = Some((dist, j, rot));
                }
            }
            if let Some((_, j, rot)) = best {
                used[j] = true;
                let c = rejected[j].corners;
                markers.push(DetectedMarker {
                    id,
                    corners: [0, 1, 2, 3].map(|k| c[(rot + k) % 4]),
                });
            }
        }
        if self.aruco_detector.params.corner_refinement_method == CornerRefineMethod::Subpix {
            self.aruco_detector
                .refine_subpix(image, &mut markers[already_detected..])?;
        }
        Ok(())
    }
}

/// The markers that agree with the markers around them (see
/// [`CharucoParameters::check_markers`]). Their ids are positions in the
/// board's marker list.
fn consistent_markers(
    markers: &[DetectedMarker],
    board: &CharucoBoard,
    camera: Option<&Camera>,
) -> Vec<DetectedMarker> {
    if markers.len() < CONSISTENCY_MIN_MARKERS {
        return markers.to_vec();
    }
    let marker_obj = board.marker_object_points();
    let corners = MarkerCorners {
        ids: markers.iter().map(|m| m.id).collect(),
        board: markers
            .iter()
            .map(|m| marker_obj[m.id].map(|p| [p.x, p.y]))
            .collect(),
        // Undistorted (still in pixels) when a camera is known, so the
        // board-to-image map is a homography.
        image: markers
            .iter()
            .map(|m| {
                let raw = m.corners.map(|(x, y)| [x, y]);
                let Some(cam) = camera else { return raw };
                let pts = m.corners.map(|(x, y)| Point2::new(x, y));
                match undistort_points(&pts, &cam.intrinsics, &cam.distortion) {
                    Ok(u) => [0, 1, 2, 3].map(|k| [u[k].x, u[k].y]),
                    Err(_) => raw,
                }
            })
            .collect(),
    };
    // Half the smallest centre distance between two marker cells, as a
    // fraction of the marker side.
    let tolerance = std::f64::consts::FRAC_1_SQRT_2 * board.square_length / board.marker_length;

    let equations = BoardEquations::new(&corners);
    let judge = |i: usize, alive: &[usize]| {
        let near = corners.nearest(i, alive);
        let miss = corners.miss_from_neighbours(i, &near, tolerance);
        (near, miss)
    };
    let mut alive: Vec<usize> = (0..markers.len()).collect();
    let mut judged: Vec<_> = alive.par_iter().map(|&i| judge(i, &alive)).collect();
    while alive.len() >= CONSISTENCY_MIN_MARKERS {
        let of_all = equations.as_ref().map(|all| all.sum(alive.iter().copied()));
        // A neighbour may be the culprit, and far extrapolation from a few
        // noisy markers is poor, so the homography of all others has a say.
        let errors: Vec<f64> = alive
            .par_iter()
            .map(|&i| match judged[i].1 {
                Some(miss) if miss <= tolerance => miss,
                miss => {
                    let copies = alive
                        .iter()
                        .copied()
                        .filter(|&j| corners.ids[j] == corners.ids[i]);
                    let from_all = equations
                        .as_ref()
                        .zip(of_all)
                        .map(|(e, of_all)| corners.miss(i, &e.homography(of_all - e.sum(copies))));
                    miss.into_iter()
                        .chain(from_all)
                        .reduce(f64::min)
                        .unwrap_or(0.0)
                }
            })
            .collect();
        let worst = (0..alive.len()).fold(0, |w, k| if errors[k] > errors[w] { k } else { w });
        if errors[worst] <= tolerance {
            break;
        }
        let dropped = alive.remove(worst);
        let bereft: Vec<usize> = alive
            .iter()
            .copied()
            .filter(|&i| judged[i].0.contains(&dropped))
            .collect();
        let again: Vec<_> = bereft.par_iter().map(|&i| judge(i, &alive)).collect();
        for (i, judgement) in bereft.into_iter().zip(again) {
            judged[i] = judgement;
        }
    }
    alive.iter().map(|&i| markers[i].clone()).collect()
}

/// The corners of detected markers on the board and in the image.
struct MarkerCorners {
    /// Position of each marker in the board's marker list.
    ids: Vec<usize>,
    board: Vec<[[f64; 2]; 4]>,
    image: Vec<[[f64; 2]; 4]>,
}

impl MarkerCorners {
    /// The few of the `alive` markers nearest to marker `i` on the board,
    /// without the copies of itself.
    fn nearest(&self, i: usize, alive: &[usize]) -> Vec<usize> {
        let distance = |j: usize| {
            let (p, q) = (self.board[i][0], self.board[j][0]);
            (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)
        };
        let mut others: Vec<usize> = alive
            .iter()
            .copied()
            .filter(|&j| self.ids[j] != self.ids[i])
            .collect();
        others.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
        others.truncate(CONSISTENCY_NEIGHBOURS);
        others
    }

    /// How far marker `i` lies from where a homography from the board to the
    /// image puts it: the mean corner error as a fraction of the marker's
    /// side. 0 for a marker without a size.
    fn miss(&self, i: usize, h: &Matrix3<f64>) -> f64 {
        let seen = &self.image[i];
        let perimeter: f64 = (0..4)
            .map(|k| {
                let (a, b) = (seen[k], seen[(k + 1) % 4]);
                (a[0] - b[0]).hypot(a[1] - b[1])
            })
            .sum();
        if !perimeter.is_finite() || perimeter <= 0.0 {
            return 0.0;
        }
        let miss: f64 = (0..4)
            .map(|k| match apply_homography(h, self.board[i][k]) {
                Some(p) => (p[0] - seen[k][0]).hypot(p[1] - seen[k][1]),
                None => f64::INFINITY,
            })
            .sum();
        miss / perimeter
    }

    /// [`miss`](Self::miss) of marker `i` from the homography of its
    /// neighbours. When that is above the tolerance, the culprit may be one of
    /// them, so each is left out in turn and the smallest miss counts. `None`
    /// when they determine no homography, 0 when there are too few of them.
    fn miss_from_neighbours(&self, i: usize, near: &[usize], tolerance: f64) -> Option<f64> {
        if near.len() + 1 < CONSISTENCY_MIN_MARKERS {
            return Some(0.0);
        }
        let miss = |left_out: Option<usize>| {
            let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) = near
                .iter()
                .filter(|&&j| Some(j) != left_out)
                .flat_map(|&j| self.board[j].into_iter().zip(self.image[j]))
                .unzip();
            Some(self.miss(i, &solve_dlt_homography(&src, &dst)?))
        };
        let mut best = miss(None);
        for &j in near {
            if best.is_some_and(|best| best <= tolerance) {
                break;
            }
            best = best.into_iter().chain(miss(Some(j))).reduce(f64::min);
        }
        best
    }
}

/// The normal equations of the homography from the board to the image, one
/// 9x9 matrix per marker. Leaving a marker out of the homography of all takes
/// a subtraction and an eigenvector then, whatever the size of the board.
struct BoardEquations {
    of_marker: Vec<Matrix9>,
    normalize_board: Matrix3<f64>,
    denormalize_image: Matrix3<f64>,
}

type Matrix9 = SMatrix<f64, 9, 9>;

impl BoardEquations {
    fn new(corners: &MarkerCorners) -> Option<Self> {
        let (normalize_board, board) = hartley_normalize(corners.board.as_flattened())?;
        let (normalize_image, image) = hartley_normalize(corners.image.as_flattened())?;
        let of_marker = board
            .as_chunks::<4>()
            .0
            .iter()
            .zip(image.as_chunks::<4>().0)
            .map(|(board, image)| {
                board
                    .iter()
                    .zip(image)
                    .map(|(&[x, y], &[u, v])| {
                        let of_u = SVector::from([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]);
                        let of_v = SVector::from([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]);
                        of_u * of_u.transpose() + of_v * of_v.transpose()
                    })
                    .sum()
            })
            .collect();
        Some(Self {
            of_marker,
            normalize_board,
            denormalize_image: normalize_image.try_inverse()?,
        })
    }

    /// The equations of several markers together.
    fn sum(&self, markers: impl IntoIterator<Item = usize>) -> Matrix9 {
        markers.into_iter().map(|j| self.of_marker[j]).sum()
    }

    /// The least-squares solution of summed equations: the eigenvector of the
    /// smallest eigenvalue.
    fn homography(&self, equations: Matrix9) -> Matrix3<f64> {
        let eigen = equations.symmetric_eigen();
        let h = eigen.eigenvectors.column(eigen.eigenvalues.imin());
        let h = Matrix3::from_row_slice(h.clone_owned().as_slice());
        self.denormalize_image * h * self.normalize_board
    }
}

/// Homography mapping a marker's four board-plane corners to its image
/// corners (OpenCV `getPerspectiveTransform`), normalised to `h[2][2] = 1`;
/// `None` when singular, as OpenCV's `|det| > 1e-6` test.
fn marker_homography(src: &[[f64; 2]; 4], dst: &[[f64; 2]; 4]) -> Option<Matrix3<f64>> {
    let h = solve_dlt_homography(src, dst)?;
    let s = h[(2, 2)];
    if s.is_nan() || s.abs() <= f64::EPSILON {
        return None;
    }
    let h = h / s;
    (h.determinant().abs() > 1e-6).then_some(h)
}

fn apply_homography(h: &Matrix3<f64>, p: [f64; 2]) -> Option<[f64; 2]> {
    let v = h * Vector3::new(p[0], p[1], 1.0);
    if v.z.is_nan() || v.z.abs() <= f64::EPSILON {
        return None;
    }
    let out = [v.x / v.z, v.y / v.z];
    (out[0].is_finite() && out[1].is_finite()).then_some(out)
}

/// Pose of a planar target (`z = 0`) from >= 4 correspondences, as OpenCV's
/// `solvePnP(SOLVEPNP_ITERATIVE)` does for planar input: undistort the image
/// points, decompose the homography from the board plane to normalised
/// coordinates into `[r1 r2 t]`, then refine by Levenberg-Marquardt on the
/// distorted reprojection error.
pub(crate) fn estimate_planar_pose(
    obj: &[Point3<f64>],
    img: &[Point2<f64>],
    cam: &Camera,
) -> Option<Pose> {
    let k = &cam.intrinsics;
    let undistorted = undistort_points(img, k, &cam.distortion).ok()?;
    let normalized: Vec<[f64; 2]> = undistorted
        .iter()
        .map(|p| [(p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy])
        .collect();
    let plane: Vec<[f64; 2]> = obj.iter().map(|p| [p.x, p.y]).collect();
    let h = solve_dlt_homography(&plane, &normalized)?;
    let (h1, h2, h3) = (h.column(0), h.column(1), h.column(2));
    let (n1, n2) = (h1.norm(), h2.norm());
    if !(n1 > 0.0 && n2 > 0.0) {
        return None;
    }
    let mut scale = 2.0 / (n1 + n2);
    // The board is in front of the camera.
    if h3.z * scale < 0.0 {
        scale = -scale;
    }
    let r1: Vector3<f64> = h1 * scale;
    let r2: Vector3<f64> = h2 * scale;
    let t: Vector3<f64> = h3 * scale;
    let approx = Matrix3::from_columns(&[r1, r2, r1.cross(&r2)]);
    let svd = approx.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    let mut r = u * v_t;
    if r.determinant() < 0.0 {
        r = u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0)) * v_t;
    }
    let initial = Pose::new(r, t);

    let rms = |pose: &Pose| -> f64 {
        match project_points_with_distortion(obj, k, pose, &cam.distortion) {
            Ok(p) => p
                .iter()
                .zip(img)
                .map(|(a, b)| (a - b).norm_squared())
                .sum::<f64>(),
            Err(_) => f64::INFINITY,
        }
    };
    match solve_pnp_refine(&initial, obj, img, k, Some(&cam.distortion), 20) {
        Ok(refined) if rms(&refined) <= rms(&initial) => Some(refined),
        _ => rms(&initial).is_finite().then_some(initial),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::aruco::PayloadCells;
    use cv_core::TensorShape;
    use nalgebra::Rotation3;

    /// A pinhole camera (with optional Brown-Conrady distortion) looking at a
    /// board in the `z = 0` plane: world point `p` maps to `R p + t`.
    struct Scene {
        k: Matrix3<f64>,
        dist: Distortion,
        r: Matrix3<f64>,
        t: Vector3<f64>,
        /// Inverse of `[r1 r2 t]`: normalised image point -> board plane.
        plane_from_ray: Matrix3<f64>,
        width: usize,
        height: usize,
    }

    impl Scene {
        /// Board centred in an 800x600 image, tilted `rx` degrees about the
        /// x axis and `ry` about the y axis, `distance` units away.
        fn tilted(board: &CharucoBoard, rx: f64, ry: f64, distance: f64, dist: Distortion) -> Self {
            Self::posed(board, rx, ry, 0.0, distance, dist)
        }

        /// [`Scene::tilted`] with the board first turned `rz` degrees in its
        /// own plane (clockwise in the image).
        fn posed(
            board: &CharucoBoard,
            rx: f64,
            ry: f64,
            rz: f64,
            distance: f64,
            dist: Distortion,
        ) -> Self {
            let k = Matrix3::new(900.0, 0.0, 400.0, 0.0, 900.0, 300.0, 0.0, 0.0, 1.0);
            let r = (Rotation3::from_axis_angle(&Vector3::x_axis(), rx.to_radians())
                * Rotation3::from_axis_angle(&Vector3::y_axis(), ry.to_radians())
                * Rotation3::from_axis_angle(&Vector3::z_axis(), rz.to_radians()))
            .into_inner();
            let centre = Vector3::new(
                board.squares_x as f64 * board.square_length / 2.0,
                board.squares_y as f64 * board.square_length / 2.0,
                0.0,
            );
            let t = Vector3::new(0.0, 0.0, distance) - r * centre;
            let plane_from_ray =
                Matrix3::from_columns(&[r.column(0).into_owned(), r.column(1).into_owned(), t])
                    .try_inverse()
                    .unwrap();
            Self {
                k,
                dist,
                r,
                t,
                plane_from_ray,
                width: 800,
                height: 600,
            }
        }

        fn project(&self, x: f64, y: f64) -> [f64; 2] {
            let pc = self.r * Vector3::new(x, y, 0.0) + self.t;
            let (xd, yd) = self.dist.apply(pc.x / pc.z, pc.y / pc.z);
            [
                self.k[(0, 0)] * xd + self.k[(0, 2)],
                self.k[(1, 1)] * yd + self.k[(1, 2)],
            ]
        }

        /// Board-plane point imaged at pixel `(px, py)`.
        fn unproject(&self, px: f64, py: f64) -> Option<[f64; 2]> {
            let xd = (px - self.k[(0, 2)]) / self.k[(0, 0)];
            let yd = (py - self.k[(1, 2)]) / self.k[(1, 1)];
            let (x, y) = self.dist.remove_checked(xd, yd)?;
            let b = self.plane_from_ray * Vector3::new(x, y, 1.0);
            Some([b.x / b.z, b.y / b.z])
        }

        /// Ground-truth image position of every chessboard corner, by id.
        fn corner_truth(&self, board: &CharucoBoard) -> Vec<[f64; 2]> {
            board
                .chessboard_corners()
                .iter()
                .map(|p| self.project(p.x, p.y))
                .collect()
        }

        /// Every board marker with its exactly projected corners.
        fn exact_markers(&self, board: &CharucoBoard) -> Vec<DetectedMarker> {
            board
                .marker_object_points()
                .iter()
                .enumerate()
                .map(|(id, obj)| DetectedMarker {
                    id,
                    corners: obj.map(|p| {
                        let q = self.project(p.x, p.y);
                        (q[0], q[1])
                    }),
                })
                .collect()
        }

        /// Render the board, 3x3 supersampled, white outside it. `flip`
        /// inverts payload bit `(x, y)` of one marker id.
        fn render(
            &self,
            board: &CharucoBoard,
            flip: Option<(usize, usize, usize)>,
        ) -> CpuTensor<f32> {
            const SS: usize = 3;
            let cells = board.marker_cells();
            let mut id_of_cell = vec![None; board.squares_x * board.squares_y];
            for (id, &(col, row)) in cells.iter().enumerate() {
                id_of_cell[row * board.squares_x + col] = Some(id);
            }
            let grids: Vec<Option<Vec<Vec<u8>>>> = (0..cells.len())
                .map(|id| board.dictionary.get_marker(id))
                .collect();
            let side = board.dictionary.marker_size();
            let grid = side + 2;
            let ratio = board.marker_length / board.square_length;
            let inset = (1.0 - ratio) / 2.0;
            let value = |b: [f64; 2]| -> f32 {
                let (u, v) = (b[0] / board.square_length, b[1] / board.square_length);
                if !(u >= 0.0
                    && v >= 0.0
                    && u < board.squares_x as f64
                    && v < board.squares_y as f64)
                {
                    return 1.0;
                }
                let (col, row) = (u.floor() as usize, v.floor() as usize);
                if (col + row) % 2 == 0 {
                    return 0.0;
                }
                let Some(id) = id_of_cell[row * board.squares_x + col] else {
                    return 1.0;
                };
                let Some(bits) = &grids[id] else { return 1.0 };
                let mu = (u - col as f64 - inset) / ratio;
                let mv = (v - row as f64 - inset) / ratio;
                if !((0.0..1.0).contains(&mu) && (0.0..1.0).contains(&mv)) {
                    return 1.0;
                }
                let gx = (mu * grid as f64) as usize;
                let gy = (mv * grid as f64) as usize;
                if gx == 0 || gy == 0 || gx == grid - 1 || gy == grid - 1 {
                    return 0.0;
                }
                let mut bit = bits[gy - 1][gx - 1];
                if flip == Some((id, gx - 1, gy - 1)) {
                    bit ^= 1;
                }
                if bit == 1 { 1.0 } else { 0.0 }
            };
            let mut pixels = vec![0.0f32; self.width * self.height];
            for y in 0..self.height {
                for x in 0..self.width {
                    let mut acc = 0.0;
                    for sy in 0..SS {
                        for sx in 0..SS {
                            let px = x as f64 + (sx as f64 + 0.5) / SS as f64 - 0.5;
                            let py = y as f64 + (sy as f64 + 0.5) / SS as f64 - 0.5;
                            acc += self.unproject(px, py).map_or(1.0, value);
                        }
                    }
                    pixels[y * self.width + x] = acc / (SS * SS) as f32;
                }
            }
            CpuTensor::from_vec(pixels, TensorShape::new(1, self.height, self.width)).unwrap()
        }
    }

    /// 7x5 squares, markers 3/4 of a square: 17 markers, 24 corners.
    fn test_board() -> CharucoBoard {
        CharucoBoard::new(7, 5, 1.0, 0.75, ArucoDictionary::Dict4x4_50)
    }

    fn detector(board: &CharucoBoard, params: CharucoParameters) -> CharucoDetector {
        CharucoDetector::new(
            board.clone(),
            params,
            ArucoDetector::new(ArucoDictionary::Dict4x4_50),
        )
    }

    fn with_camera(scene: &Scene, dist: Option<Vec<f64>>) -> CharucoParameters {
        CharucoParameters {
            camera_matrix: Some(scene.k),
            dist_coeffs: dist,
            ..Default::default()
        }
    }

    /// `(mean, max)` pixel distance of the found corners from the truth.
    fn corner_errors(found: &CharucoCorners, truth: &[[f64; 2]]) -> (f64, f64) {
        assert!(!found.ids.is_empty(), "no corners found");
        let errs: Vec<f64> = found
            .ids
            .iter()
            .zip(&found.corners)
            .map(|(&id, c)| {
                let t = truth[id as usize];
                (c[0] as f64 - t[0]).hypot(c[1] as f64 - t[1])
            })
            .collect();
        let mean = errs.iter().sum::<f64>() / errs.len() as f64;
        (mean, errs.iter().cloned().fold(0.0, f64::max))
    }

    /// The interpolation this module used before local homographies: the
    /// mean of the adjacent marker corners lying on each chessboard corner.
    fn diagonal_average(board: &CharucoBoard, markers: &[DetectedMarker]) -> CharucoCorners {
        let mut out = CharucoCorners::empty();
        for (id, adjacent) in nearest_markers(board).iter().enumerate() {
            let pts: Vec<(f64, f64)> = adjacent
                .iter()
                .filter_map(|&(mid, k)| markers.iter().find(|m| m.id == mid).map(|m| m.corners[k]))
                .collect();
            if pts.len() == 2 {
                out.corners.push([
                    ((pts[0].0 + pts[1].0) / 2.0) as f32,
                    ((pts[0].1 + pts[1].1) / 2.0) as f32,
                ]);
                out.ids.push(id as i32);
            }
        }
        out
    }

    /// With exact marker corners under strong perspective, each local
    /// homography reproduces the board plane exactly; the midpoint of two
    /// marker corners does not, since perspective does not preserve
    /// midpoints.
    #[test]
    fn local_homography_is_exact_under_perspective_where_averaging_is_not() {
        let board = test_board();
        let scene = Scene::tilted(&board, 25.0, -35.0, 10.0, Distortion::none());
        let truth = scene.corner_truth(&board);
        let markers = scene.exact_markers(&board);

        let found = detector(&board, CharucoParameters::default())
            .interpolate_corners(&markers)
            .unwrap();
        assert_eq!(found.ids, (0..24).collect::<Vec<i32>>());
        let (hom_mean, hom_max) = corner_errors(&found, &truth);
        let (avg_mean, avg_max) = corner_errors(&diagonal_average(&board, &markers), &truth);
        eprintln!(
            "exact marker corners, perspective: local homography mean {hom_mean:.2e} max \
             {hom_max:.2e} px; diagonal average mean {avg_mean:.3} max {avg_max:.3} px"
        );
        assert!(hom_max < 1e-3, "local homography max error {hom_max}");
        assert!(avg_max > 0.1, "averaging should be visibly off: {avg_max}");
    }

    /// The pose mode recovers the board pose through lens distortion, so it
    /// places every corner, even one whose markers were not detected when
    /// `min_markers = 0`. Local homographies cannot model the distortion.
    #[test]
    fn pose_mode_projects_through_lens_distortion() {
        let board = test_board();
        let coeffs = vec![-0.25, 0.08, 0.001, -0.002, 0.0];
        let dist = Distortion::new(coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4]);
        let scene = Scene::tilted(&board, 20.0, 30.0, 9.0, dist);
        let truth = scene.corner_truth(&board);
        let markers = scene.exact_markers(&board);

        let pose = detector(&board, with_camera(&scene, Some(coeffs.clone())))
            .interpolate_corners(&markers)
            .unwrap();
        let local = detector(&board, CharucoParameters::default())
            .interpolate_corners(&markers)
            .unwrap();
        assert_eq!(pose.ids.len(), 24);
        let (pose_mean, pose_max) = corner_errors(&pose, &truth);
        let (local_mean, local_max) = corner_errors(&local, &truth);
        eprintln!(
            "exact marker corners, distortion: pose mean {pose_mean:.2e} max {pose_max:.2e} px; \
             local homography mean {local_mean:.3} max {local_max:.3} px"
        );
        assert!(pose_max < 1e-3, "pose max error {pose_max}");
        assert!(local_max > pose_max * 10.0);

        // Keep only the markers of the top row: the pose still places every
        // corner, but only min_markers = 0 reports the unseen ones.
        let top: Vec<DetectedMarker> = markers.iter().filter(|m| m.id < 3).cloned().collect();
        let seen = detector(&board, with_camera(&scene, Some(coeffs.clone())))
            .interpolate_corners(&top)
            .unwrap();
        let all = detector(
            &board,
            CharucoParameters {
                min_markers: 0,
                ..with_camera(&scene, Some(coeffs))
            },
        )
        .interpolate_corners(&top)
        .unwrap();
        assert_eq!(all.ids.len(), 24);
        assert!(seen.ids.len() < 24, "min_markers 2 kept {:?}", seen.ids);
        let (_, all_max) = corner_errors(&all, &truth);
        assert!(
            all_max < 1e-2,
            "pose from three markers, max error {all_max}"
        );
    }

    /// End to end on rendered boards: every marker is found once with its
    /// id and no stray ids, and every corner is found with its id, by both
    /// interpolation modes, from 8 up to 55 degrees of tilt. (Before the
    /// ArUco detector followed OpenCV it reported bounding boxes, found 6 of
    /// the 17 markers at (15, -20) degrees and none at (25, -35), and
    /// reported marker 5 twice plus a stray id 17 at (8, 0).)
    #[test]
    fn detect_finds_every_corner_of_a_tilted_board() {
        let board = test_board();
        for (rx, ry) in [
            (0.0, 22.0),
            (8.0, 0.0),
            (15.0, -20.0),
            (25.0, -35.0),
            (40.0, 0.0),
            (0.0, 55.0),
            (30.0, 45.0),
        ] {
            let scene = Scene::tilted(&board, rx, ry, 11.0, Distortion::none());
            let truth = scene.corner_truth(&board);
            let exact = scene.exact_markers(&board);
            let image = scene.render(&board, None);

            let markers = ArucoDetector::new(ArucoDictionary::Dict4x4_50)
                .detect(&image)
                .unwrap();
            let mut ids: Vec<usize> = markers.iter().map(|m| m.id).collect();
            ids.sort_unstable();
            assert_eq!(ids, (0..17).collect::<Vec<_>>(), "rx {rx} ry {ry}");
            // Marker corners are the polygon vertices: OpenCV's, within about
            // a pixel of the true corners, in the marker's own order.
            let marker_max = markers
                .iter()
                .flat_map(|m| {
                    let e = exact[m.id].corners;
                    (0..4).map(move |k| (m.corners[k].0 - e[k].0).hypot(m.corners[k].1 - e[k].1))
                })
                .fold(0.0, f64::max);
            assert!(
                marker_max < 1.6,
                "rx {rx} ry {ry}: marker corner error {marker_max}"
            );

            let local = detector(&board, CharucoParameters::default());
            let pose = detector(&board, with_camera(&scene, None));
            let (avg_mean, avg_max) = corner_errors(&diagonal_average(&board, &markers), &truth);
            let (hom_mean, hom_max) =
                corner_errors(&local.interpolate_corners(&markers).unwrap(), &truth);
            let (pose_mean, pose_max) =
                corner_errors(&pose.interpolate_corners(&markers).unwrap(), &truth);
            eprintln!(
                "rendered board rx {rx} ry {ry}, before cornerSubPix: diagonal average mean \
                 {avg_mean:.3} max {avg_max:.3}; local homography mean {hom_mean:.3} max \
                 {hom_max:.3}; pose mean {pose_mean:.3} max {pose_max:.3} px"
            );

            for (name, det) in [("local homography", &local), ("pose", &pose)] {
                let found = det.detect(&image).unwrap();
                assert_eq!(found.ids, (0..24).collect::<Vec<i32>>(), "{name}");
                let (mean, max) = corner_errors(&found, &truth);
                eprintln!(
                    "rendered board rx {rx} ry {ry}, detect ({name}): mean {mean:.3} max \
                     {max:.3} px"
                );
                assert!(mean < 0.2 && max < 0.4, "{name}: mean {mean}, max {max}");
            }
        }
    }

    /// Marker corners follow each marker's own orientation, so a board turned
    /// in its plane (and tilted) gives every corner its own id.
    #[test]
    fn detect_handles_a_board_turned_in_its_plane() {
        let board = test_board();
        for (rx, ry, rz) in [(20.0, 0.0, 90.0), (0.0, 30.0, 180.0), (-25.0, 15.0, 270.0)] {
            let scene = Scene::posed(&board, rx, ry, rz, 12.0, Distortion::none());
            let truth = scene.corner_truth(&board);
            let image = scene.render(&board, None);
            let found = detector(&board, CharucoParameters::default())
                .detect(&image)
                .unwrap();
            assert_eq!(found.ids, (0..24).collect::<Vec<i32>>(), "rz {rz}");
            let (mean, max) = corner_errors(&found, &truth);
            assert!(mean < 0.2 && max < 0.4, "rz {rz}: mean {mean}, max {max}");
        }
    }

    /// A marker read with the wrong id sits where the board says another
    /// marker should be. Without the check it drags the corners next to its
    /// claimed cell by squares; with it, the marker is dropped and every
    /// reported corner is exact. Covers the real marker being missed and the
    /// real marker being detected after the misread copy (which plain
    /// first-come deduplication would discard).
    #[test]
    fn check_markers_drops_a_misidentified_marker() {
        let board = test_board();
        let scene = Scene::tilted(&board, 25.0, -35.0, 10.0, Distortion::none());
        let truth = scene.corner_truth(&board);
        for real_16_detected in [false, true] {
            let mut markers = scene.exact_markers(&board);
            // Marker 0 (top-left) is read as 16 (bottom-right).
            if !real_16_detected {
                markers.retain(|m| m.id != 16);
            }
            markers[0].id = 16;
            let params = |check_markers| CharucoParameters {
                check_markers,
                min_markers: 1,
                ..Default::default()
            };

            let unchecked = detector(&board, params(false))
                .interpolate_corners(&markers)
                .unwrap();
            let (_, unchecked_max) = corner_errors(&unchecked, &truth);
            let checked = detector(&board, params(true))
                .interpolate_corners(&markers)
                .unwrap();
            let (_, checked_max) = corner_errors(&checked, &truth);
            eprintln!(
                "misidentified marker (real 16 detected: {real_16_detected}): max corner error \
                 {unchecked_max:.1} px unchecked, {checked_max:.2e} px checked ({} corners)",
                checked.ids.len()
            );
            assert!(unchecked_max > 50.0, "unchecked max error {unchecked_max}");
            assert!(checked_max < 1e-3, "checked max error {checked_max}");
            // Every corner touches two markers, and no two adjacent markers
            // are lost, so min_markers = 1 keeps all of them.
            assert_eq!(checked.ids.len(), 24, "ids {:?}", checked.ids);

            let kept = consistent_markers(&markers, &board, None);
            assert_eq!(kept.len(), markers.len() - 1);
            let sixteens: Vec<_> = kept.iter().filter(|m| m.id == 16).collect();
            assert_eq!(sixteens.len(), usize::from(real_16_detected));
        }
    }

    /// A 14x9 board filling a 1280x720 image, seen through a wide-angle lens,
    /// with exact marker corners. A homography of the whole board misses the
    /// outer markers by more than the tolerance (1.0 to 1.4 marker sides
    /// against 0.94), so six markers and with them eight corners were lost;
    /// `cv2.aruco.CharucoDetector` 5.1 returns all 104 on such an image. The
    /// check must still find markers that were misread.
    #[test]
    fn check_markers_keeps_every_marker_under_lens_distortion() {
        let board = CharucoBoard::new(14, 9, 1.0, 0.75, ArucoDictionary::Dict5x5_250);
        for (f, z, k1, k2) in [
            (600.0, 7.0, -0.30, 0.09),
            (700.0, 8.0, -0.25, 0.05),
            (520.0, 6.2, -0.35, 0.12),
        ] {
            let t = Vector3::new(-7.0, -4.5, z);
            let project = |x: f64, y: f64| {
                let (x, y) = ((x + t.x) / t.z, (y + t.y) / t.z);
                let (x, y) = Distortion::new(k1, k2, 0.0, 0.0, 0.0).apply(x, y);
                (f * x + 639.5, f * y + 359.5)
            };
            let markers: Vec<DetectedMarker> = board
                .marker_object_points()
                .iter()
                .enumerate()
                .map(|(id, obj)| DetectedMarker {
                    id,
                    corners: obj.map(|p| project(p.x, p.y)),
                })
                .collect();
            assert_eq!(markers.len(), 63);
            assert!(
                markers
                    .iter()
                    .flat_map(|m| m.corners)
                    .all(|(x, y)| { (0.0..1280.0).contains(&x) && (0.0..720.0).contains(&y) })
            );

            let detector = CharucoDetector::new(
                board.clone(),
                CharucoParameters::default(),
                ArucoDetector::new(board.dictionary),
            );
            let found = detector.interpolate_corners(&markers).unwrap();
            assert_eq!(found.ids, (0..104).collect::<Vec<i32>>(), "f {f}");

            // Misread, at the border and next to each other: two that swapped
            // ids, and one from far away. A marker beside both of a pair is
            // only cleared by judging it again once they are gone.
            for (a, b) in [(0, 7), (0, 14), (1, 7)] {
                let mut misread = markers.clone();
                (misread[a].id, misread[b].id) = (b, a);
                misread[62].id = 30;
                let kept = consistent_markers(&misread, &board, None);
                let ids: Vec<usize> = kept.iter().map(|m| m.id).collect();
                let expected: Vec<usize> = (0..62).filter(|id| ![a, b].contains(id)).collect();
                assert_eq!(ids, expected, "f {f}, {a} and {b}");
            }
        }
    }

    /// The left part of a board and one marker at its far right, with corners
    /// on whole pixels as without refinement. The nearest four markers miss it
    /// by 1.3 to 4.4 marker sides, with and without any one of them; all 18 or
    /// 22 by less than 0.1 (values of a separate NumPy computation).
    #[test]
    fn check_markers_keeps_a_marker_far_from_the_others() {
        let board = CharucoBoard::new(14, 9, 1.0, 0.75, ArucoDictionary::Dict5x5_250);
        for (scale, skew, tilt, columns) in [
            (14.0, 1.0, 0.0, 4),
            (18.0, 1.0, 0.01, 4),
            (18.0, 3.0, 0.002, 5),
        ] {
            let project = |p: Point3<f64>| {
                let w = 1.0 + tilt * p.x - 0.006 * p.y;
                let (x, y) = (scale * p.x + skew * p.y + 20.0, scale * p.y - p.x + 30.0);
                ((x / w).round_ties_even(), (y / w).round_ties_even())
            };
            let markers: Vec<DetectedMarker> = board
                .marker_object_points()
                .iter()
                .enumerate()
                .filter(|(id, obj)| *id == 6 || obj[0].x < f64::from(columns))
                .map(|(id, obj)| DetectedMarker {
                    id,
                    corners: obj.map(project),
                })
                .collect();
            let kept = consistent_markers(&markers, &board, None);
            assert_eq!(kept.len(), markers.len(), "{scale} {skew} {tilt}");
        }
    }

    /// Under a pure homography, a marker moved by `d` is missed by exactly `d`,
    /// from its neighbours and from the equations of all other markers.
    #[test]
    fn a_shifted_marker_is_missed_by_its_shift() {
        let board = CharucoBoard::new(10, 7, 0.03, 0.02, ArucoDictionary::Dict5x5_250);
        let project = |p: Point3<f64>| {
            let w = 1.0 + 0.9 * p.x - 0.6 * p.y;
            [
                (900.0 * p.x + 150.0 * p.y + 300.0) / w,
                (1100.0 * p.y - 80.0 * p.x + 200.0) / w,
            ]
        };
        let objects = board.marker_object_points();
        let mut corners = MarkerCorners {
            ids: (0..objects.len()).collect(),
            board: objects.iter().map(|m| m.map(|p| [p.x, p.y])).collect(),
            image: objects.iter().map(|m| m.map(project)).collect(),
        };
        let all: Vec<usize> = (0..objects.len()).collect();
        for i in [0, 17, 34] {
            let exact = corners.image[i];
            let side = (0..4)
                .map(|k| nalgebra::distance(&exact[k].into(), &exact[(k + 1) % 4].into()))
                .sum::<f64>()
                / 4.0;
            for (dx, dy) in [(0.0, 0.0), (3.0, -4.0), (300.0, 400.0)] {
                corners.image[i] = exact.map(|[x, y]| [x + dx, y + dy]);
                let shift = f64::hypot(dx, dy) / side;
                let near = corners.nearest(i, &all);
                assert_eq!(near.len(), CONSISTENCY_NEIGHBOURS);
                let local = corners.miss_from_neighbours(i, &near, 0.0).unwrap();
                assert!((local - shift).abs() < 1e-8, "marker {i}: {local}, {shift}");
                let equations = BoardEquations::new(&corners).unwrap();
                let others = equations.sum(all.iter().copied().filter(|&j| j != i));
                let global = corners.miss(i, &equations.homography(others));
                assert!(
                    (global - shift).abs() < 1e-8,
                    "marker {i}: {global}, {shift}"
                );
            }
            corners.image[i] = exact;
        }
    }

    /// OpenCV's `checkBoard`: with too few markers to fit a board homography,
    /// a marker lying on top of another marker's corner contradicts the
    /// layout, and the whole board is rejected.
    #[test]
    fn check_markers_rejects_a_board_that_contradicts_the_layout() {
        let board = test_board();
        let scene = Scene::tilted(&board, 0.0, 0.0, 10.0, Distortion::none());
        let exact = scene.exact_markers(&board);
        // Marker 4 (cell (2, 1)) plus a small "marker 16" centred on the
        // corner marker 4 forms with its top-left neighbour.
        let corner = scene.project(2.0, 1.0);
        let fake = DetectedMarker {
            id: 16,
            corners: [(-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0)]
                .map(|(dx, dy)| (corner[0] + dx, corner[1] + dy)),
        };
        let markers = vec![exact[4].clone(), fake];
        let params = |check_markers| CharucoParameters {
            check_markers,
            min_markers: 1,
            ..Default::default()
        };
        let unchecked = detector(&board, params(false))
            .interpolate_corners(&markers)
            .unwrap();
        let checked = detector(&board, params(true))
            .interpolate_corners(&markers)
            .unwrap();
        assert!(!unchecked.ids.is_empty());
        assert!(checked.ids.is_empty(), "checked ids {:?}", checked.ids);

        // The genuine marker alone passes.
        let alone = detector(&board, params(true))
            .interpolate_corners(&markers[..1])
            .unwrap();
        assert_eq!(alone.ids.len(), 4, "ids {:?}", alone.ids);
    }

    /// A marker with one damaged payload bit is rejected by the ArUco
    /// detector (4x4 dictionaries correct no bits at the default
    /// `error_correction_rate`); `try_refine_markers` finds the rejected
    /// candidate where the board says marker 8 belongs and accepts its 1-bit
    /// code distance.
    ///
    /// The markers here are half a square wide. With the test board's 3/4
    /// the white square around the marker is close enough to be grouped with
    /// it, and the group's rejected candidate is the larger white square,
    /// which does not match the marker's projected corners; OpenCV 4.13 does
    /// not recover the marker on that render either.
    #[test]
    fn try_refine_markers_recovers_a_damaged_marker() {
        let mut board = test_board();
        board.marker_length = 0.5;
        let scene = Scene::tilted(&board, 0.0, 10.0, 11.0, Distortion::none());
        let truth = scene.corner_truth(&board);
        let image = scene.render(&board, Some((8, 1, 2)));

        let markers = ArucoDetector::new(ArucoDictionary::Dict4x4_50)
            .detect(&image)
            .unwrap();
        assert!(markers.iter().all(|m| m.id != 8));
        assert_eq!(markers.len(), 16);

        let plain = detector(&board, CharucoParameters::default())
            .detect(&image)
            .unwrap();
        let refined = detector(
            &board,
            CharucoParameters {
                try_refine_markers: true,
                ..Default::default()
            },
        )
        .detect(&image)
        .unwrap();
        // Marker 8 sits in cell (3, 2) and touches corners 8, 9, 14, 15.
        for id in [8, 9, 14, 15] {
            assert!(!plain.ids.contains(&id), "plain ids {:?}", plain.ids);
        }
        assert_eq!(refined.ids, (0..24).collect::<Vec<i32>>());
        let (_, max) = corner_errors(&refined, &truth);
        assert!(max < 0.4, "refined max error {max}");
    }

    /// `refineDetectedMarkers` refines the corners of a recovered marker when
    /// the detector refines the others (`CORNER_REFINE_SUBPIX`).
    #[test]
    fn a_recovered_marker_is_refined_like_the_others() {
        let mut board = test_board();
        board.marker_length = 0.5;
        let scene = Scene::tilted(&board, 0.0, 10.0, 11.0, Distortion::none());
        let truth = scene.exact_markers(&board)[8].corners;
        let image = scene.render(&board, Some((8, 1, 2)));
        let (gray, w, h) = tensor_to_gray(&image).unwrap();
        let gray_image = GrayImage::from_raw(w as u32, h as u32, gray.clone()).unwrap();

        let error = |corner_refinement_method| {
            let aruco = ArucoDetector::with_parameters(
                board.dictionary,
                crate::aruco::DetectorParameters {
                    corner_refinement_method,
                    ..Default::default()
                },
            );
            let (mut markers, rejected) = aruco.detect_gray_with_rejected(&gray, w, h).unwrap();
            assert!(markers.iter().all(|m| m.id != 8));
            CharucoDetector::new(board.clone(), CharucoParameters::default(), aruco)
                .refine_markers(&mut markers, &rejected, &gray_image)
                .unwrap();
            let recovered = markers.iter().find(|m| m.id == 8).unwrap();
            (0..4)
                .map(|k| {
                    let (a, b) = (recovered.corners[k], truth[k]);
                    (a.0 - b.0).hypot(a.1 - b.1)
                })
                .fold(0.0, f64::max)
        };
        let polygon = error(CornerRefineMethod::None);
        let refined = error(CornerRefineMethod::Subpix);
        assert!(polygon > 0.5, "polygon corners: {polygon}");
        assert!(refined < 0.25, "refined corners: {refined}");
    }

    /// `payload_distance_to_id` reads the marker in board orientation: a
    /// marker seen turned clockwise once has its top-left corner at image
    /// corner 1.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn rotated_payload_is_read_in_board_orientation() {
        let dict = ArucoDictionary::Dict4x4_50;
        let grid = dict.get_marker(7).unwrap();
        let side = grid.len();
        // Turn the bit grid clockwise: image (x, y) shows marker (y, side-1-x).
        let mut payload = 0u64;
        for y in 0..side {
            for x in 0..side {
                if grid[side - 1 - x][y] == 1 {
                    payload |= 1 << (y * side + x);
                }
            }
        }
        let payload = PayloadCells::from_code(payload, side);
        assert_eq!(payload_distance_to_id(dict, payload, 7, 1), Some(0));
        assert_ne!(payload_distance_to_id(dict, payload, 7, 0), Some(0));
        assert_ne!(payload_distance_to_id(dict, payload, 7, 3), Some(0));
    }

    /// The refinement settings are used even without marker refinement, so
    /// they must be valid; so must the list of marker ids.
    #[test]
    fn invalid_detector_and_board_settings_are_reported() {
        let board = test_board();
        let markers =
            Scene::tilted(&board, 0.0, 0.0, 10.0, Distortion::none()).exact_markers(&board);
        let run = |board: &CharucoBoard, edit: fn(&mut ArucoDetector)| {
            let mut aruco = ArucoDetector::new(board.dictionary);
            edit(&mut aruco);
            CharucoDetector::new(board.clone(), CharucoParameters::default(), aruco)
                .interpolate_corners(&markers)
        };
        assert!(run(&board, |_| ()).is_ok());
        assert!(run(&board, |d| d.params.corner_refinement_win_size = 0).is_err());
        assert!(run(&board, |d| d.params.corner_refinement_max_iterations = 0).is_err());
        assert!(
            run(&board, |d| d.params.corner_refinement_min_accuracy =
                f64::NAN)
            .is_err()
        );

        let with_ids = |ids: Vec<usize>| CharucoBoard {
            marker_ids: Some(ids),
            ..board.clone()
        };
        assert!(run(&with_ids((0..17).rev().collect()), |_| ()).is_ok());
        assert!(run(&with_ids((0..16).collect()), |_| ()).is_err());
        assert!(run(&with_ids(vec![3; 17]), |_| ()).is_err());
    }

    #[test]
    fn invalid_parameters_are_reported() {
        let board = test_board();
        let markers =
            Scene::tilted(&board, 0.0, 0.0, 10.0, Distortion::none()).exact_markers(&board);
        let run = |params| detector(&board, params).interpolate_corners(&markers);
        assert!(
            run(CharucoParameters {
                min_markers: 3,
                ..Default::default()
            })
            .is_err()
        );
        let mut skewed = Matrix3::new(900.0, 1.0, 400.0, 0.0, 900.0, 300.0, 0.0, 0.0, 1.0);
        assert!(
            run(CharucoParameters {
                camera_matrix: Some(skewed),
                ..Default::default()
            })
            .is_err()
        );
        skewed[(0, 1)] = 0.0;
        assert!(
            run(CharucoParameters {
                camera_matrix: Some(skewed),
                dist_coeffs: Some(vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0]),
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            run(CharucoParameters {
                camera_matrix: Some(skewed),
                dist_coeffs: Some(vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                ..Default::default()
            })
            .is_ok()
        );
    }

    #[test]
    fn chessboard_corners_cover_full_id_grid() {
        // 3x4 squares yields (3-1)*(4-1) = 6 interior corners, row-major, so
        // the index i of each corner equals the id assigned by
        // `interpolate_corners`.
        let board = CharucoBoard::new(3, 4, 1.0, 0.5, ArucoDictionary::Dict4x4_50);
        let pts = board.chessboard_corners();
        assert_eq!(pts.len(), (3 - 1) * (4 - 1));

        let expected = [
            (1.0, 1.0),
            (2.0, 1.0),
            (1.0, 2.0),
            (2.0, 2.0),
            (1.0, 3.0),
            (2.0, 3.0),
        ];
        for (i, (x, y)) in expected.iter().enumerate() {
            assert_eq!(pts[i].x, *x, "corner {} has wrong x", i);
            assert_eq!(pts[i].y, *y, "corner {} has wrong y", i);
            assert_eq!(pts[i].z, 0.0);
        }
    }

    /// Markers sit inside the white squares, inset from the square's edges, so
    /// an interior chessboard corner is the midpoint of the two marker corners
    /// that face it diagonally. With every marker seen exactly, interpolation
    /// must put each corner on its grid point, with ids ascending.
    #[test]
    fn interpolated_corners_land_on_their_grid_points() {
        let (sx, sy) = (5usize, 4usize);
        let (scale, inset) = (100.0, 10.0);
        let board = CharucoBoard::new(sx, sy, 1.0, 0.8, ArucoDictionary::Dict4x4_50);
        let params = CharucoParameters {
            min_markers: 2,
            ..Default::default()
        };
        let detector = CharucoDetector::new(
            board.clone(),
            params,
            ArucoDetector::new(ArucoDictionary::Dict4x4_50),
        );

        let mut markers = Vec::new();
        let mut id = 0;
        for row in 0..sy {
            for col in 0..sx {
                if (row + col) % 2 == 1 {
                    let (x0, y0) = (col as f64 * scale, row as f64 * scale);
                    let (x1, y1) = (x0 + scale, y0 + scale);
                    markers.push(DetectedMarker {
                        id,
                        corners: [
                            (x0 + inset, y0 + inset),
                            (x1 - inset, y0 + inset),
                            (x1 - inset, y1 - inset),
                            (x0 + inset, y1 - inset),
                        ],
                    });
                    id += 1;
                }
            }
        }

        let found = detector.interpolate_corners(&markers).unwrap();
        let expected = board.chessboard_corners();
        assert_eq!(found.ids.len(), expected.len(), "ids: {:?}", found.ids);
        for (i, (&id, c)) in found.ids.iter().zip(&found.corners).enumerate() {
            assert_eq!(id as usize, i, "ids not ascending: {:?}", found.ids);
            let e = &expected[i];
            assert!(
                (c[0] as f64 - e.x * scale).abs() < 1e-3
                    && (c[1] as f64 - e.y * scale).abs() < 1e-3,
                "corner {id} at {c:?}, expected ({}, {})",
                e.x * scale,
                e.y * scale
            );
        }
    }
}
