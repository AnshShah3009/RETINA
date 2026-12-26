//! Localisation with markers: poses of boards, and maps of markers.
//!
//! - [`marker_pose`]: both poses that explain one marker, with their errors.
//! - [`MarkerBoard`]: markers in known places, from a printed sheet to all walls
//!   of a room. [`MarkerBoard::estimate_pose`] finds where one camera is, and
//!   [`MarkerBoard::estimate_rig_pose`] where several cameras are that are fixed
//!   to each other. Markers that contradict the others are left out.
//! - [`build_marker_map`]: measures the places of all markers from images that
//!   show a few of them each.
//!
//! The corners of the markers come from [`ArucoDetector`]. For poses, turn on
//! its [`CornerRefineMethod::Subpix`]: without it the corners are whole pixels.
//!
//! A single marker has OpenCV's frame: the origin is its centre, x points to its
//! right, y to its top and z out of its face. A pose takes points from the frame
//! of the marker, the board or the map to that of the camera, or of the rig.
//!
//! [`ArucoDetector`]: crate::aruco::ArucoDetector
//! [`CornerRefineMethod::Subpix`]: crate::aruco::CornerRefineMethod::Subpix

mod adjust;
mod fit;
mod map;

pub use map::{MapFrame, MappedMarker, MarkerMap, MarkerMapOptions, build_marker_map};

use crate::aruco::DetectedMarker;
use crate::charuco::CharucoBoard;
use adjust::Eye;
pub use cv_calib3d::PlanarPose;
use cv_core::{CameraIntrinsics, Distortion, Error, LensModel, Pose, Result};
use fit::{Seen, fit_pose};
use nalgebra::{Point2, Point3, Vector3};
use std::collections::BTreeMap;

/// Largest root mean square error of the pose of a single marker, as a fraction of the longest
/// side of the marker in the image.
const MAX_MARKER_ERROR: f64 = 0.25;

/// One of several cameras that are fixed to each other.
///
/// ```
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use cv_objdetect::boards::RigCamera;
/// use nalgebra::{Matrix3, Vector3};
///
/// // The right one of a pair, 12 cm beside the left one, which is the origin.
/// let right = RigCamera {
///     intrinsics: CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480),
///     lens: Distortion::none(),
///     cam_from_rig: Pose::new(Matrix3::identity(), Vector3::new(-0.12, 0.0, 0.0)),
/// };
/// assert_eq!(right.cam_from_rig.inverse().translation.x, 0.12);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct RigCamera<L = Distortion> {
    /// Focal lengths and principal point.
    pub intrinsics: CameraIntrinsics,
    /// The lens distortion.
    pub lens: L,
    /// Takes a point from the frame of the rig to that of the camera.
    pub cam_from_rig: Pose,
}

impl<L> RigCamera<L> {
    /// A camera on its own: the frame of the rig is that of the camera.
    pub fn single(intrinsics: CameraIntrinsics, lens: L) -> Self {
        Self {
            intrinsics,
            lens,
            cam_from_rig: Pose::identity(),
        }
    }
}

/// The pose of a marker or a board.
#[derive(Debug, Clone)]
pub struct BoardPose {
    /// The pose that fits best, to the frame of the camera or rig.
    pub pose: Pose,
    /// Root mean square of the pixel distances of the corners it was fitted to.
    pub rms_error: f64,
    /// A second minimum of the error, with the target tilted the other way.
    /// `None` if there is none.
    pub other: Option<PlanarPose>,
    /// The markers the pose was fitted to, as (camera, id).
    pub used: Vec<(usize, usize)>,
}

impl BoardPose {
    /// The error as a fraction of that of the other solution: 0 if there is no
    /// other, and close to 1 if the image does not tell which one is right.
    ///
    /// ```
    /// use cv_core::{CameraIntrinsics, Distortion};
    /// use cv_objdetect::boards::marker_pose;
    /// use nalgebra::Point2;
    ///
    /// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    /// // Nine pixels wide: a third of a pixel decides how it is tilted.
    /// let small = [[316.0, 236.0], [325.0, 236.3], [325.0, 243.0], [316.0, 243.4]].map(Point2::from);
    /// let found = marker_pose(&small, 0.1, &k, &Distortion::none()).unwrap();
    /// assert!(found.ambiguity() > 0.8);
    /// ```
    pub fn ambiguity(&self) -> f64 {
        match &self.other {
            None => 0.0,
            Some(other) if other.rms_error > 0.0 => (self.rms_error / other.rms_error).min(1.0),
            Some(_) => 1.0,
        }
    }
}

/// Finds the pose of a square marker from its corners in the image: the
/// marker's own top left first, then clockwise, as detectors return them.
///
/// Four corners often fit two poses nearly as well. Both are found in closed
/// form ([`cv_calib3d::solve_pnp_ippe`]) and refined on the pixel distances, so
/// they fit no worse than those of OpenCV's `solvePnPGeneric` with
/// `SOLVEPNP_IPPE_SQUARE` followed by `solvePnPRefineLM`.
/// [`fit_marker_pose`](crate::marker_pose::fit_marker_pose) returns the better
/// one only.
///
/// # Errors
/// A length that is not positive, or corners that are not a square seen by this
/// camera: the root mean square of their distances from the best pose is more
/// than a quarter of the longest side in the image.
///
/// ```
/// use cv_core::{CameraIntrinsics, Distortion};
/// use cv_objdetect::boards::marker_pose;
/// use nalgebra::{Point2, Vector3};
///
/// // A marker of 10 cm that is 100 pixels wide, seen by a camera with f = 500.
/// let corners = [[270., 190.], [370., 190.], [370., 290.], [270., 290.]].map(Point2::from);
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let found = marker_pose(&corners, 0.1, &k, &Distortion::none()).unwrap();
/// assert!((found.pose.translation.z - 0.5).abs() < 1e-9 && found.rms_error < 1e-6);
/// // Its face is turned to the camera.
/// assert!((found.pose.rotation * Vector3::z()).z < -0.999);
/// ```
pub fn marker_pose<L: LensModel>(
    corners: &[Point2<f64>; 4],
    marker_length: f64,
    intrinsics: &CameraIntrinsics,
    lens: &L,
) -> Result<BoardPose> {
    check_length(marker_length)?;
    let side = (0..4)
        .map(|i| (corners[(i + 1) % 4] - corners[i]).norm())
        .fold(0.0, f64::max);
    let eyes = prepare(&[RigCamera::single(*intrinsics, *lens)])?;
    let seen = Seen {
        camera: 0,
        id: 0,
        object: square(marker_length),
        pixels: *corners,
    };
    let max_error = MAX_MARKER_ERROR * side;
    if !(max_error > 0.0 && max_error.is_finite()) {
        return Err(no_pose("the corners have no area or are not finite"));
    }
    fit_pose(&eyes, &[seen], max_error)
        .map(|fit| fit.report(&[seen]))
        .ok_or_else(|| no_pose("the corners are not a square seen by this camera"))
}

/// Markers in known places: a printed sheet, a box, or the walls of a room.
/// OpenCV's `cv::aruco::Board`, and its `GridBoard`.
///
/// ```
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use cv_objdetect::aruco::DetectedMarker;
/// use cv_objdetect::boards::MarkerBoard;
/// use nalgebra::Vector3;
///
/// // Two rows of three markers of 4 cm, 1 cm apart, with the ids 0 to 5.
/// let board = MarkerBoard::grid(3, 2, 0.04, 0.01, 0).unwrap();
/// // Two of them, 50 cm in front of a camera with f = 1000.
/// let seen = [0, 5].map(|id| DetectedMarker {
///     id,
///     corners: board.corners(id).unwrap().map(|p| (2000.0 * p.x + 640.0, 2000.0 * p.y + 360.0)),
/// });
/// let k = CameraIntrinsics::new(1000.0, 1000.0, 640.0, 360.0, 1280, 720);
/// let found = board.estimate_pose(&seen, &k, &Distortion::none(), 3.0).unwrap();
/// assert!((found.pose.translation - Vector3::new(0.0, 0.0, 0.5)).norm() < 1e-9);
/// assert_eq!(found.used, [(0, 0), (0, 5)]);
/// ```
#[derive(Debug, Clone, Default)]
pub struct MarkerBoard {
    corners: BTreeMap<usize, [Point3<f64>; 4]>,
}

impl MarkerBoard {
    /// A board from the id and the corners of each marker: the marker's own top
    /// left first, then clockwise.
    ///
    /// # Errors
    /// An id that comes twice, or corners that are not finite, not in one plane
    /// or without an area.
    pub fn from_corners(
        markers: impl IntoIterator<Item = (usize, [Point3<f64>; 4])>,
    ) -> Result<Self> {
        let mut corners = BTreeMap::new();
        for (id, c) in markers {
            if !is_flat(&c) {
                return Err(Error::InvalidInput(format!(
                    "marker board: the corners of marker {id} are not a flat quadrilateral"
                )));
            }
            if corners.insert(id, c).is_some() {
                return Err(Error::InvalidInput(format!(
                    "marker board: marker {id} comes twice"
                )));
            }
        }
        Ok(Self { corners })
    }

    /// A board from the id, the pose and the side length of each marker. The
    /// pose takes points from the marker's frame (see the [module](self)) to
    /// that of the board.
    ///
    /// # Errors
    /// As [`MarkerBoard::from_corners`].
    pub fn from_poses(markers: impl IntoIterator<Item = (usize, Pose, f64)>) -> Result<Self> {
        Self::from_corners(markers.into_iter().map(|(id, pose, length)| {
            let corners =
                square(length).map(|p| Point3::from(pose.rotation * p + pose.translation));
            (id, corners)
        }))
    }

    /// Rows of markers with `gap` between them and rising ids, as OpenCV's
    /// `GridBoard`: the origin is the top left corner of the first marker, x
    /// points right, y down and z into the board.
    ///
    /// # Errors
    /// No columns or rows, a length that is not positive or a negative gap.
    pub fn grid(
        columns: usize,
        rows: usize,
        marker_length: f64,
        gap: f64,
        first_id: usize,
    ) -> Result<Self> {
        check_length(marker_length)?;
        if columns == 0 || rows == 0 || !(gap >= 0.0 && gap.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "marker board: no grid of {columns} x {rows} markers with a gap of {gap}"
            )));
        }
        let pitch = marker_length + gap;
        Self::from_corners((0..rows * columns).map(|i| {
            let (x, y) = (pitch * (i % columns) as f64, pitch * (i / columns) as f64);
            let l = marker_length;
            let corners = [(x, y), (x + l, y), (x + l, y + l), (x, y + l)];
            (first_id + i, corners.map(|(x, y)| Point3::new(x, y, 0.0)))
        }))
    }

    /// The ids of the markers, ascending.
    pub fn ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.corners.keys().copied()
    }

    /// Number of markers.
    pub fn len(&self) -> usize {
        self.corners.len()
    }

    /// Whether the board has no marker.
    pub fn is_empty(&self) -> bool {
        self.corners.is_empty()
    }

    /// The corners of a marker, its own top left first, then clockwise.
    pub fn corners(&self, id: usize) -> Option<&[Point3<f64>; 4]> {
        self.corners.get(&id)
    }

    /// The corners of the detected markers that are on the board, and their
    /// pixels, for a calibration or a pose solver. OpenCV's
    /// `Board::matchImagePoints`.
    ///
    /// ```
    /// use cv_objdetect::{aruco::DetectedMarker, boards::MarkerBoard};
    ///
    /// let board = MarkerBoard::grid(2, 1, 1.0, 0.5, 10).unwrap();
    /// let corners = [(1.0, 2.0), (3.0, 2.0), (3.0, 4.0), (1.0, 4.0)];
    /// let detected = [11, 7].map(|id| DetectedMarker { id, corners });
    /// let (points, pixels) = board.match_corners(&detected);
    /// assert_eq!((points.len(), pixels.len()), (4, 4));
    /// assert_eq!((points[1].x, pixels[1].x), (2.5, 3.0));
    /// ```
    pub fn match_corners(
        &self,
        markers: &[DetectedMarker],
    ) -> (Vec<Point3<f64>>, Vec<Point2<f64>>) {
        (markers.iter())
            .filter_map(|m| Some((self.corners(m.id)?, m)))
            .flat_map(|(object, m)| object.iter().copied().zip(pixels_of(m)))
            .unzip()
    }

    /// Finds the pose of the board from the markers that a camera sees.
    ///
    /// Every marker says where the camera could be, and the pose with which the
    /// markers agree best is refined on all of their corners. OpenCV's
    /// `solvePnP` on the points of `matchImagePoints` trusts every marker, so
    /// that a single wrong id spoils the pose.
    ///
    /// # Arguments
    /// * `markers` - what a detector found; ids that are not on the board do not
    ///   matter.
    /// * `max_error` - a marker whose corners are off by more pixels than this,
    ///   in the root mean square, is left out. 3 suits corners with and without
    ///   refinement.
    ///
    /// # Errors
    /// No marker of the board fits a pose, or `max_error` is not positive.
    pub fn estimate_pose<L: LensModel>(
        &self,
        markers: &[DetectedMarker],
        intrinsics: &CameraIntrinsics,
        lens: &L,
        max_error: f64,
    ) -> Result<BoardPose> {
        self.estimate_rig_pose(
            &[markers],
            &[RigCamera::single(*intrinsics, *lens)],
            max_error,
        )
    }

    /// Finds the pose of the board in the frame of a rig of cameras, from what
    /// all of them see at one time. `views[i]` are the markers that `cameras[i]`
    /// sees; some may see none.
    ///
    /// It is the pose with the least pixel distances in all images together. A
    /// marker that alone leaves two poses open is often decided by a second
    /// camera.
    ///
    /// # Errors
    /// As [`MarkerBoard::estimate_pose`], and if `views` and `cameras` have
    /// different lengths.
    ///
    /// ```
    /// use cv_core::{CameraIntrinsics, Distortion, Pose};
    /// use cv_objdetect::aruco::DetectedMarker;
    /// use cv_objdetect::boards::{MarkerBoard, RigCamera};
    /// use nalgebra::{Matrix3, Vector3};
    ///
    /// let k = CameraIntrinsics::new(1000.0, 1000.0, 640.0, 360.0, 1280, 720);
    /// // The second camera is 20 cm to the right of the first.
    /// let mut cameras = [RigCamera::single(k, Distortion::none()); 2];
    /// cameras[1].cam_from_rig = Pose::new(Matrix3::identity(), Vector3::new(-0.2, 0.0, 0.0));
    /// let board = MarkerBoard::grid(2, 1, 0.04, 0.3, 0).unwrap();
    /// // The board is 50 cm away. Each camera sees one marker.
    /// let views = [(0, 0.0), (1, -0.2)].map(|(id, shift)| {
    ///     let corners = board.corners(id).unwrap();
    ///     let corners = corners.map(|p| (2000.0 * (p.x + shift) + 640.0, 2000.0 * p.y + 360.0));
    ///     vec![DetectedMarker { id, corners }]
    /// });
    /// let found = board.estimate_rig_pose(&views, &cameras, 3.0).unwrap();
    /// assert!((found.pose.translation - Vector3::new(0.0, 0.0, 0.5)).norm() < 1e-9);
    /// assert_eq!(found.used, [(0, 0), (1, 1)]);
    /// ```
    pub fn estimate_rig_pose<L: LensModel>(
        &self,
        views: &[impl AsRef<[DetectedMarker]>],
        cameras: &[RigCamera<L>],
        max_error: f64,
    ) -> Result<BoardPose> {
        if views.len() != cameras.len() {
            return Err(Error::InvalidInput(format!(
                "marker board: {} views of {} cameras",
                views.len(),
                cameras.len()
            )));
        }
        check_threshold(max_error)?;
        let eyes = prepare(cameras)?;
        let seen: Vec<Seen> = views
            .iter()
            .enumerate()
            .flat_map(|(camera, view)| view.as_ref().iter().map(move |m| (camera, m)))
            .filter_map(|(camera, m)| {
                Some(Seen {
                    camera,
                    id: m.id,
                    object: self.corners(m.id)?.map(|p| p.coords),
                    pixels: pixels_of(m),
                })
            })
            .collect();
        fit_pose(&eyes, &seen, max_error)
            .map(|fit| fit.report(&seen))
            .ok_or_else(|| no_pose("no marker of the board is seen in a possible place"))
    }
}

impl TryFrom<&CharucoBoard> for MarkerBoard {
    type Error = Error;

    /// The markers of a ChArUco board, in the frame of its
    /// [`chessboard_corners`](CharucoBoard::chessboard_corners).
    ///
    /// # Errors
    /// [`marker_ids`](CharucoBoard::marker_ids) with an id that comes twice, or
    /// with another number of them than the board has markers.
    fn try_from(board: &CharucoBoard) -> Result<Self> {
        let corners = board.marker_object_points();
        let Some(ids) = &board.marker_ids else {
            return Self::from_corners(corners.into_iter().enumerate());
        };
        if ids.len() != corners.len() {
            return Err(Error::InvalidInput(format!(
                "marker board: {} ids for the {} markers of a ChArUco board",
                ids.len(),
                corners.len()
            )));
        }
        Self::from_corners(ids.iter().copied().zip(corners))
    }
}

/// The corners of a marker of the given size in its own frame.
fn square(length: f64) -> [Vector3<f64>; 4] {
    let h = length / 2.0;
    [[-h, h], [h, h], [h, -h], [-h, -h]].map(|[x, y]| Vector3::new(x, y, 0.0))
}

fn pixels_of(marker: &DetectedMarker) -> [Point2<f64>; 4] {
    marker.corners.map(|(x, y)| Point2::new(x, y))
}

/// Whether the points are finite, in one plane and not on one line.
fn is_flat(c: &[Point3<f64>; 4]) -> bool {
    let (a, b) = (c[2] - c[0], c[3] - c[1]);
    let normal = a.cross(&b);
    let size = a.norm().max(b.norm());
    // The distance of the two diagonals, times the length of the normal.
    normal.norm() > 1e-6 * size * size
        && normal.dot(&(c[1] - c[0])).abs() <= 1e-3 * size * normal.norm()
        && size.is_finite()
}

fn check_length(length: f64) -> Result<()> {
    if length > 0.0 && length.is_finite() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "the length of a marker must be positive, not {length}"
    )))
}

fn check_threshold(max_error: f64) -> Result<()> {
    if max_error > 0.0 && max_error.is_finite() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "the largest error of a marker must be positive, not {max_error}"
    )))
}

fn no_pose(why: &str) -> Error {
    Error::AlgorithmError(format!("marker pose: {why}"))
}

/// Checks the cameras of a rig.
fn prepare<L: LensModel>(cameras: &[RigCamera<L>]) -> Result<Vec<Eye<L>>> {
    for (i, camera) in cameras.iter().enumerate() {
        let k = &camera.intrinsics;
        let numbers = [k.fx, k.fy, k.cx, k.cy];
        let pose = camera.cam_from_rig.matrix();
        if !(numbers.iter().chain(pose.iter()).all(|v| v.is_finite()) && k.fx > 0.0 && k.fy > 0.0) {
            return Err(Error::InvalidInput(format!(
                "camera {i} has no positive focal length or a pose that is not finite"
            )));
        }
    }
    Ok(cameras.iter().map(Eye::new).collect())
}
