//! `cv_native.objdetect`: ArUco and AprilTag markers, ChArUco boards, QR codes and
//! barcodes (cv-objdetect).

use cv_core::CpuTensor;
use cv_objdetect::aruco::{ArucoDetector, ArucoDictionary, CornerRefineMethod, DetectorParameters};
use cv_objdetect::barcode::{BarcodeDetection, BarcodeDetector, BarcodeEncoder, Symbology};
use cv_objdetect::charuco::{CharucoDetector, CharucoParameters};
use cv_objdetect::marker_pose::fit_marker_pose;
use cv_objdetect::markers;
use cv_objdetect::qr::{QrDetection, QrDetector, QrEncoder, QrErrorCorrection};
use cv_slam::Lens;
use nalgebra::{Matrix4, Point2};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayDyn};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};

use crate::calib::{lens, read_camera};
use crate::errors::Error;
use crate::functions;
use crate::helpers::{
    array_nd, array1, choice, fits_in_memory, gray_to_py, has_dtype, index_array, poses_to_py,
    positive, read, read_tensor, require, rows, run, size as checked_size, tensor_to_py,
    value_error,
};

/// Four corners for each of N objects.
type Corners<'py> = Bound<'py, PyArray3<f64>>;

/// The name of an option, the inverse of [`choice`].
fn name_of<T: PartialEq>(options: &[(&'static str, T)], value: T) -> &'static str {
    let found = options.iter().find(|(_, option)| *option == value);
    found.map_or("unknown", |(name, _)| name)
}

const GRAY: &str = "(H, W) or (H, W, 1)";

fn corners_to_py<'py>(
    py: Python<'py>,
    corners: impl IntoIterator<Item = [(f64, f64); 4]>,
) -> PyResult<Corners<'py>> {
    let data: Vec<f64> = corners
        .into_iter()
        .flatten()
        .flat_map(|(x, y)| [x, y])
        .collect();
    let count = data.len() / 8;
    Ok(array_nd(py, data, &[count, 4, 2])?.cast_into()?)
}

// ── Markers ──────────────────────────────────────────────────────────────────

const DICTIONARIES: &[(&str, ArucoDictionary)] = {
    use ArucoDictionary as D;
    &[
        ("4x4_50", D::Dict4x4_50),
        ("4x4_100", D::Dict4x4_100),
        ("4x4_250", D::Dict4x4_250),
        ("4x4_1000", D::Dict4x4_1000),
        ("5x5_50", D::Dict5x5_50),
        ("5x5_100", D::Dict5x5_100),
        ("5x5_250", D::Dict5x5_250),
        ("5x5_1000", D::Dict5x5_1000),
        ("6x6_50", D::Dict6x6_50),
        ("6x6_100", D::Dict6x6_100),
        ("6x6_250", D::Dict6x6_250),
        ("6x6_1000", D::Dict6x6_1000),
        ("7x7_50", D::Dict7x7_50),
        ("7x7_100", D::Dict7x7_100),
        ("7x7_250", D::Dict7x7_250),
        ("7x7_1000", D::Dict7x7_1000),
        ("aruco_original", D::ArucoOriginal),
        ("aruco_mip_36h12", D::ArucoMip36h12),
        ("apriltag_16h5", D::AprilTag16h5),
        ("apriltag_25h9", D::AprilTag25h9),
        ("apriltag_36h10", D::AprilTag36h10),
        ("apriltag_36h11", D::AprilTag36h11),
    ]
};

/// List the sets of markers that can be drawn and found, `cv2.aruco.DICT_*`.
///
/// Returns:
///     A dict from the name of a dictionary to (count, cells): its markers have the ids 0 to
///     count - 1 and are cells x cells large, inside a black frame of one cell. Few markers of
///     many cells are told apart most reliably.
///
/// Example:
///     >>> from cv_native import objdetect
///     >>> dictionaries = objdetect.marker_dictionaries()
///     >>> dictionaries["apriltag_36h11"], dictionaries["4x4_50"]
///     ((587, 6), (50, 4))
#[pyfunction]
fn marker_dictionaries(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let all = PyDict::new(py);
    for (name, dictionary) in DICTIONARIES {
        all.set_item(name, (dictionary.dict_size(), dictionary.marker_size()))?;
    }
    Ok(all)
}

/// Draw an ArUco marker or AprilTag, `cv2.aruco.generateImageMarker`.
///
/// Args:
///     dictionary: a name from `marker_dictionaries`.
///     id: which marker of the dictionary.
///     size: width and height of the image in pixels, best a multiple of the cells: those of
///         the dictionary and 2 for the black frame.
///     margin: width of a white border inside `size`. `detect_markers` needs a light surround,
///         better one cell wide or more.
///
/// Returns:
///     (size, size) uint8, 0 and 255.
///
/// Example:
///     >>> from cv_native import objdetect
///     >>> objdetect.draw_marker("4x4_50", 7, 6) // 255  # one pixel per cell
///     array([[0, 0, 0, 0, 0, 0],
///            [0, 1, 1, 0, 0, 0],
///            [0, 0, 1, 0, 0, 0],
///            [0, 1, 1, 1, 1, 0],
///            [0, 0, 0, 1, 0, 0],
///            [0, 0, 0, 0, 0, 0]], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (dictionary, id, size, margin=0))]
fn draw_marker<'py>(
    py: Python<'py>,
    dictionary: &str,
    id: usize,
    size: u32,
    margin: u32,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let dictionary = choice("dictionary", dictionary, DICTIONARIES)?;
    let count = dictionary.dict_size();
    require("id", id, id < count, &format!("0 to {}", count - 1))?;
    checked_size("size", (size, size))?;
    let cells = dictionary.marker_size() as u64 + 2;
    let least = cells + 2 * u64::from(margin);
    let expected = format!("at least {least}, a pixel per cell and the margins");
    require("size", size, u64::from(size) >= least, &expected)?;
    // The marker, and the image with its margin.
    fits_in_memory("size", size as usize * size as usize, 2)?;
    let image = run(py, "draw_marker", || {
        let side = size - 2 * margin;
        let marker = cv_objdetect::aruco::draw_marker(dictionary, id, side as usize)?;
        let marker = marker.as_slice()?;
        Ok::<_, Error>(image::GrayImage::from_fn(size, size, |x, y| {
            let (column, row) = (x.wrapping_sub(margin), y.wrapping_sub(margin));
            if column < side && row < side {
                image::Luma([marker[row as usize * side as usize + column as usize]])
            } else {
                image::Luma([255])
            }
        }))
    })?;
    gray_to_py(py, image)
}

type Markers<'py> = (
    Corners<'py>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
);

/// Find the ArUco markers or AprilTags of an image, `cv2.aruco.ArucoDetector`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8 with dark markers on a light ground. For light ones on
///         a dark ground pass `255 - image`.
///     dictionary: a name from `marker_dictionaries`.
///     refine: move each corner to where the edges meet. Without it, which is OpenCV's default,
///         corners lie on pixels of the outline, more than half a pixel off on average.
///     error_correction_rate: how many wrong cells a marker may have, as a part of what the
///         dictionary can correct. More finds damaged markers, and markers where there are none.
///     min_perimeter_rate: outlines shorter than this times the longer side of the image are
///         not looked at. Smaller finds smaller markers and takes longer.
///
/// Returns:
///     (corners, ids, confidences): (N, 4, 2) float64 pixels, the top-left, top-right,
///     bottom-right and bottom-left corner of the marker as it was drawn, however it is
///     turned; (N,) int64; and (N,) float32, the part of the area of each marker that has the
///     right colour, before refinement.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import objdetect
///     >>> image = objdetect.draw_marker("apriltag_36h11", 42, 200, margin=40)
///     >>> corners, ids, confidences = objdetect.detect_markers(image, "apriltag_36h11")
///     >>> ids, confidences
///     (array([42]), array([1.], dtype=float32))
///     >>> bool(np.allclose(corners[0], [[39.5, 39.5], [159.5, 39.5], [159.5, 159.5],
///     ...                               [39.5, 159.5]], atol=0.1))  # between pixels 39 and 40
///     True
#[pyfunction]
#[pyo3(signature = (
    image, dictionary, refine=true, error_correction_rate=0.6, min_perimeter_rate=0.03
))]
fn detect_markers<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    dictionary: &str,
    refine: bool,
    error_correction_rate: f64,
    min_perimeter_rate: f64,
) -> PyResult<Markers<'py>> {
    let image = read_tensor::<u8>("image", image, GRAY)?;
    let dictionary = choice("dictionary", dictionary, DICTIONARIES)?;
    let rate = error_correction_rate;
    let between = (0.0..=1.0).contains(&rate);
    require("error_correction_rate", rate, between, "0 to 1")?;
    let rate = min_perimeter_rate;
    let below = rate > 0.0 && rate <= 4.0;
    require("min_perimeter_rate", rate, below, "more than 0, at most 4")?;
    let method = if refine {
        CornerRefineMethod::Subpix
    } else {
        CornerRefineMethod::None
    };
    let parameters = DetectorParameters {
        corner_refinement_method: method,
        error_correction_rate,
        min_marker_perimeter_rate: min_perimeter_rate,
        ..DetectorParameters::default()
    };
    let found = run(py, "detect_markers", || {
        let detector = ArucoDetector::with_parameters(dictionary, parameters);
        Ok::<_, Error>(detector.detect_u8_with_confidence(&image)?)
    })?;
    Ok((
        corners_to_py(py, found.iter().map(|(marker, _)| marker.corners))?,
        index_array(py, found.iter().map(|(marker, _)| marker.id)),
        array1(
            py,
            found.iter().map(|&(_, confidence)| confidence).collect(),
        ),
    ))
}

/// Find where markers are, `cv2.solvePnP` with `SOLVEPNP_IPPE_SQUARE` and a refinement.
///
/// The frame of a marker is that of OpenCV's examples: the origin at its centre, x to its
/// right, y to its top and z out of its face, towards the viewer. The boards of `calib` and
/// `CharucoBoard` have y down and z away instead. The tilt of a marker that is small in the
/// image is uncertain, as two poses fit it nearly as well.
///
/// Args:
///     corners: (N, 4, 2) float32 or float64 from `detect_markers`.
///     marker_length: length of the side of the black square. The poses are in its unit.
///     camera_matrix, dist_coeffs, fisheye: see `calib.project_points`.
///
/// Returns:
///     (poses, errors): (N, 4, 4) float64, from the frame of each marker to that of the camera;
///     and (N,) float64, the root mean square of the distances between the corners and where
///     the pose puts them, in pixels. Both are NaN if the corners do not show a square.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import objdetect
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> corners = np.array([[[270.0, 190], [370, 190], [370, 290], [270, 290]]])
///     >>> poses, errors = objdetect.estimate_marker_poses(corners, 0.1, K)
///     >>> print(poses[0, 2, 3].round(6))  # 10 cm that are 100 pixels wide
///     0.5
#[pyfunction]
#[pyo3(signature = (corners, marker_length, camera_matrix, dist_coeffs=None, fisheye=false))]
fn estimate_marker_poses<'py>(
    py: Python<'py>,
    corners: &Bound<'py, PyAny>,
    marker_length: f64,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
) -> PyResult<(Corners<'py>, Bound<'py, PyArray1<f64>>)> {
    let corners = read_corners(corners)?;
    positive("marker_length", marker_length)?;
    let camera = read_camera("camera_matrix", camera_matrix, (0, 0))?;
    let lens = lens(dist_coeffs, fisheye)?;
    let fits = run(py, "estimate_marker_poses", || {
        let fit = |corners: &[Point2<f64>; 4]| match &lens {
            Lens::Perspective(l) => fit_marker_pose(corners, marker_length, &camera, l),
            Lens::Fisheye(l) => fit_marker_pose(corners, marker_length, &camera, l),
        };
        // With valid arguments an error means that the corners show no square.
        let fits = corners.iter().map(|corners| match fit(corners) {
            Ok((pose, error)) => (pose.matrix(), error),
            Err(_) => (Matrix4::from_element(f64::NAN), f64::NAN),
        });
        Ok::<_, Error>(fits.collect::<Vec<_>>())
    })?;
    Ok((
        poses_to_py(py, fits.iter().map(|fit| fit.0))?,
        array1(py, fits.iter().map(|fit| fit.1).collect()),
    ))
}

fn read_corners(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[Point2<f64>; 4]>> {
    let shape = "(N, 4, 2)";
    let data: Vec<f64> = if has_dtype::<f32>(obj) {
        let input = read::<f32>("corners", obj, shape)?;
        input.data.into_iter().map(f64::from).collect()
    } else {
        read::<f64>("corners", obj, shape)?.data
    };
    let quads = data.as_chunks::<8>().0.iter();
    Ok(quads
        .map(|q| [0, 2, 4, 6].map(|i| Point2::new(q[i], q[i + 1])))
        .collect())
}

// ── ChArUco boards ───────────────────────────────────────────────────────────

/// Pixels and ids.
type BoardCorners<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>);

/// A chessboard with a marker in each white square, `cv2.aruco.CharucoBoard`.
///
/// Its corners are as exact as those of a chessboard, and because the markers number them, a
/// photo may show a part of the board only: it can fill the edges of the image, where a
/// calibration needs corners most.
///
/// Args:
///     squares: (columns, rows) of squares, at least 2 each.
///     square_length: length of the side of a square. `points` is in its unit.
///     marker_length: length of the side of a marker, less than that of a square.
///     dictionary: a name from `marker_dictionaries`. The board has the markers from 0 on.
///
/// The square at the top left is black, as in OpenCV since 4.6. Older boards with an even
/// number of rows ("legacy pattern") differ and are not found.
///
/// With three or more photos, `calib.calibrate_camera` finds the camera:
/// `calibrate_camera([board.points[ids] for ids in all_ids], all_corners, size)`.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib, objdetect
///     >>> board = objdetect.CharucoBoard((6, 5), 0.04, 0.03, "4x4_50")
///     >>> image = board.draw((660, 560), margin=30)  # to print it
///     >>> corners, ids = board.detect(image)
///     >>> len(ids), corners[0].round(1)
///     (20, array([129.5, 129.5]))
///     >>> K = np.array([[600.0, 0, 330], [0, 600, 280], [0, 0, 1]])
///     >>> pose = calib.solve_pnp(board.points[ids], corners, K)
///     >>> print(pose[2, 3].round(3))  # 4 cm are 100 pixels wide
///     0.24
#[pyclass(module = "cv_native.objdetect", frozen)]
pub struct CharucoBoard {
    /// Draws, in OpenCV's `f32`.
    drawing: markers::CharucoBoard,
    /// Detects.
    board: cv_objdetect::CharucoBoard,
}

#[pymethods]
impl CharucoBoard {
    #[new]
    fn new(
        squares: (u32, u32),
        square_length: f64,
        marker_length: f64,
        dictionary: &str,
    ) -> PyResult<Self> {
        let kind = choice("dictionary", dictionary, DICTIONARIES)?;
        let (columns, rows) = squares;
        let needed = u64::from(columns) * u64::from(rows) / 2;
        if columns < 2 || rows < 2 || needed > kind.dict_size() as u64 {
            return Err(value_error(
                "squares",
                format!(
                    "expected (columns, rows) of at least 2 squares with a marker in every other \
                     one, of which '{dictionary}' has {}, got ({columns}, {rows})",
                    kind.dict_size()
                ),
            ));
        }
        positive("square_length", square_length)?;
        positive("marker_length", marker_length)?;
        let smaller = marker_length < square_length;
        let expected = format!("less than square_length, {square_length}");
        require("marker_length", marker_length, smaller, &expected)?;
        let (square, marker) = (square_length as f32, marker_length as f32);
        let drawing = markers::create_charuco_board(columns, rows, square, marker, kind)
            .map_err(|e| value_error("square_length", e))?;
        let (columns, rows) = (columns as usize, rows as usize);
        Ok(Self {
            drawing,
            board: cv_objdetect::CharucoBoard::new(
                columns,
                rows,
                square_length,
                marker_length,
                kind,
            ),
        })
    }

    /// The inner corners of the board in its own frame, by id: row by row, (N, 3) float32 with
    /// z = 0, as `calib.calibrate_camera` and `calib.solve_pnp` take them.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let corners = self.board.chessboard_corners();
        rows(
            py,
            corners.iter().map(|p| [p.x, p.y, p.z].map(|v| v as f32)),
        )
    }

    /// Draw the board for printing, `cv2.aruco.CharucoBoard.generateImage`.
    ///
    /// Args:
    ///     size: (width, height) of the image. The board keeps its shape and is centred.
    ///     margin: least width of the white border inside `size`, in pixels.
    ///
    /// Returns:
    ///     (H, W) uint8, 0 and 255.
    #[pyo3(signature = (size, margin=0))]
    fn draw<'py>(
        &self,
        py: Python<'py>,
        size: (u32, u32),
        margin: u32,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let (width, height) = checked_size("size", size)?;
        fits_in_memory("size", width as usize * height as usize, 1)?;
        let image = run(py, "CharucoBoard.draw", || {
            let image = markers::generate_charuco_board_image(&self.drawing, width, height, margin);
            // With a valid board the only error is an image that is too small.
            image.map_err(|_| {
                Error::Value(format!(
                    "size: expected a pixel or more for each cell of the markers and the \
                     margins, got ({width}, {height})"
                ))
            })
        })?;
        gray_to_py(py, image)
    }

    /// Find the inner corners of the board in an image, `cv2.aruco.CharucoDetector.detectBoard`.
    ///
    /// Args:
    ///     image: (H, W) or (H, W, 1) uint8. It may show a part of the board.
    ///     min_markers: 1 or 2, how many of the two markers that touch a corner must be seen. 1
    ///         finds more corners at the edge of what is visible.
    ///     recover_markers: look again for missing markers where the others say they are.
    ///
    /// Returns:
    ///     (corners, ids): (N, 2) float64 pixels and (N,) int64, ascending. `points[ids]` are
    ///     the same corners on the board.
    #[pyo3(signature = (image, min_markers=2, recover_markers=false))]
    fn detect<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        min_markers: usize,
        recover_markers: bool,
    ) -> PyResult<BoardCorners<'py>> {
        let image = read_tensor::<u8>("image", image, GRAY)?;
        let valid = (1..=2).contains(&min_markers);
        require("min_markers", min_markers, valid, "1 or 2")?;
        let found = run(py, "CharucoBoard.detect", || {
            let parameters = CharucoParameters {
                min_markers,
                try_refine_markers: recover_markers,
                ..CharucoParameters::default()
            };
            let markers = ArucoDetector::new(self.board.dictionary);
            let detector = CharucoDetector::new(self.board.clone(), parameters, markers);
            let pixels = image.as_slice()?.iter().map(|&v| f32::from(v)).collect();
            Ok::<_, Error>(detector.detect(&CpuTensor::from_vec(pixels, image.shape)?)?)
        })?;
        Ok((
            rows(py, found.corners.iter().map(|c| c.map(f64::from)))?,
            array1(py, found.ids.into_iter().map(i64::from).collect()),
        ))
    }

    fn __repr__(&self) -> String {
        let board = &self.board;
        format!(
            "CharucoBoard(({}, {}), {}, {}, '{}')",
            board.squares_x,
            board.squares_y,
            board.square_length,
            board.marker_length,
            name_of(DICTIONARIES, board.dictionary)
        )
    }
}

// ── QR codes ─────────────────────────────────────────────────────────────────

const LEVELS: &[(&str, QrErrorCorrection)] = &[
    ("L", QrErrorCorrection::L),
    ("M", QrErrorCorrection::M),
    ("Q", QrErrorCorrection::Q),
    ("H", QrErrorCorrection::H),
];

/// A QR code that `read_qr_codes` found.
#[pyclass(module = "cv_native.objdetect", frozen)]
pub struct QrCode(QrDetection);

#[pymethods]
impl QrCode {
    /// The contents as they are stored, without conversion.
    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.code.bytes())
    }

    /// The contents as text: UTF-8, or ISO 8859-1 if they are not valid UTF-8. None if the code
    /// declares another character set or has kanji, which are Shift JIS in `data`.
    #[getter]
    fn text(&self) -> Option<String> {
        self.0.code.text()
    }

    /// The outer corners in pixels, (4, 2) float64: the top-left, top-right, bottom-right and
    /// bottom-left one of the code as it was drawn, however it is turned.
    #[getter]
    fn corners<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows(py, self.0.corners.map(|(x, y)| [x, y]))
    }

    /// 1 to 40: the code has 17 + 4 * version modules on each side.
    #[getter]
    fn version(&self) -> u8 {
        self.0.code.version
    }

    /// "L", "M", "Q" or "H", see `draw_qr_code`.
    #[getter]
    fn error_correction(&self) -> &'static str {
        name_of(LEVELS, self.0.code.error_correction)
    }

    /// How many bytes were wrong and have been corrected.
    #[getter]
    fn corrected(&self) -> usize {
        self.0.code.corrected
    }

    /// The (index, count, parity) of a message that is split over several codes, else None. The
    /// parity is the same in all codes of one message.
    #[getter]
    fn part(&self) -> Option<(u8, u8, u8)> {
        let part = self.0.code.structured_append?;
        Some((part.index, part.count, part.parity))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let data = match self.text() {
            Some(text) => PyString::new(py, &text).repr()?,
            None => self.data(py).repr()?,
        };
        Ok(format!("QrCode({data}, version {})", self.version()))
    }
}

/// Find the QR codes of an image and read them, `cv2.QRCodeDetector.detectAndDecodeMulti`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8 with dark codes on a light ground, turned, tilted or
///         mirrored.
///
/// Returns:
///     A list of QrCode, only those that could be read.
///
/// Example:
///     >>> from cv_native import objdetect
///     >>> image = objdetect.draw_qr_code("https://example.org", module_size=5)
///     >>> code, = objdetect.read_qr_codes(image)
///     >>> code.text, code.version, code.error_correction
///     ('https://example.org', 2, 'L')
///     >>> code.corners.round(1)[0]  # behind a border of 4 modules
///     array([19.5, 19.5])
#[pyfunction]
fn read_qr_codes(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Vec<QrCode>> {
    let image = read_tensor::<u8>("image", image, GRAY)?;
    let found = run(py, "read_qr_codes", || {
        Ok::<_, Error>(QrDetector::new().detect_and_decode(&image)?)
    })?;
    Ok(found.into_iter().map(QrCode).collect())
}

/// Find the QR codes of an image without reading them, `cv2.QRCodeDetector.detectMulti`.
///
/// Args:
///     image: see `read_qr_codes`.
///
/// Returns:
///     (N, 4, 2) float64, the corners as in `QrCode.corners`. Codes that are too damaged to be
///     read are among them.
///
/// Example:
///     >>> from cv_native import objdetect
///     >>> image = objdetect.draw_qr_code("hello", module_size=5)
///     >>> image[60:90, 60:90] = 0  # more than its error correction makes up for
///     >>> objdetect.detect_qr_codes(image).shape, objdetect.read_qr_codes(image)
///     ((1, 4, 2), [])
#[pyfunction]
fn detect_qr_codes<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Corners<'py>> {
    let image = read_tensor::<u8>("image", image, GRAY)?;
    let found = run(py, "detect_qr_codes", || {
        Ok::<_, Error>(QrDetector::new().detect(&image)?)
    })?;
    corners_to_py(py, found)
}

fn read_data(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(text) = obj.cast::<PyString>() {
        return Ok(text.to_cow()?.as_bytes().to_vec());
    }
    let bytes = obj.cast::<PyBytes>().map_err(|_| {
        let got = obj.get_type();
        PyTypeError::new_err(format!("data: expected str or bytes, got {got}"))
    })?;
    Ok(bytes.as_bytes().to_vec())
}

/// Draw a QR code, `cv2.QRCodeEncoder`.
///
/// Args:
///     data: str, which is stored as UTF-8, or bytes. At most 7089 digits, 4296 capital letters
///         and digits, or 2953 bytes.
///     error_correction: how much of the code may be damaged: "L" 7 %, "M" 15 %, "Q" 25 % or
///         "H" 30 %. The code grows with it.
///     module_size: pixels on each side of a module, the squares that the code consists of.
///     quiet_zone: width of the white border in modules. Readers need it, and 4 is the standard.
///     version: 1 to 40, for a code of 17 + 4 * version modules. None is the smallest that fits.
///     mask: 0 to 7, the pattern that breaks up large areas of one colour. None is the one that
///         the standard prefers.
///
/// Returns:
///     (S, S) uint8, 0 and 255. With `module_size=1, quiet_zone=0` it is the modules alone.
///
/// Example:
///     >>> from cv_native import objdetect
///     >>> image = objdetect.draw_qr_code("grüezi", error_correction="H", module_size=10)
///     >>> image.shape  # 21 modules and twice 4 for the border
///     (290, 290)
///     >>> objdetect.read_qr_codes(image)
///     [QrCode('grüezi', version 1)]
#[pyfunction]
#[pyo3(signature = (
    data, error_correction="L", module_size=8, quiet_zone=4, version=None, mask=None
))]
fn draw_qr_code<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    error_correction: &str,
    module_size: usize,
    quiet_zone: usize,
    version: Option<u32>,
    mask: Option<u32>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let data = read_data(data)?;
    let error_correction = choice("error_correction", error_correction, LEVELS)?;
    require("module_size", module_size, module_size > 0, "at least 1")?;
    let small = |name: &str, value: Option<u32>, least: u32, most: u32| {
        let check = |v: u32| {
            let valid = (least..=most).contains(&v);
            require(name, v, valid, &format!("{least} to {most}")).map(|v| v as u8)
        };
        value.map(check).transpose()
    };
    let encoder = QrEncoder {
        error_correction,
        version: small("version", version, 1, 40)?,
        mask: small("mask", mask, 0, 7)?,
    };
    let image = run(py, "draw_qr_code", || {
        let symbol = encoder.encode(&data)?;
        Ok::<_, Error>(symbol.draw(module_size, quiet_zone)?)
    })?;
    tensor_to_py(py, &image, 2)
}

const SYMBOLOGIES: &[(&str, Symbology)] = &[
    ("EAN-13", Symbology::Ean13),
    ("EAN-8", Symbology::Ean8),
    ("UPC-A", Symbology::UpcA),
    ("Code 128", Symbology::Code128),
    ("Code 39", Symbology::Code39),
];

/// A barcode that `read_barcodes` found.
#[pyclass(module = "cv_native.objdetect", frozen)]
pub struct Barcode(BarcodeDetection);

#[pymethods]
impl Barcode {
    /// The contents, with the check digit of EAN and UPC, without the check character of
    /// Code 128 and without the asterisks around Code 39.
    #[getter]
    fn text(&self) -> &str {
        &self.0.barcode.text
    }

    /// "EAN-13", "EAN-8", "UPC-A", "Code 128" or "Code 39".
    #[getter]
    fn symbology(&self) -> &'static str {
        name_of(SYMBOLOGIES, self.0.barcode.symbology)
    }

    /// Whether the text is a list of GS1 application identifiers (Code 128 that begins with
    /// FNC1). A "\x1d" ends a field of variable length.
    #[getter]
    fn gs1(&self) -> bool {
        self.0.barcode.gs1
    }

    /// The corners of the bars in pixels, (4, 2) float64: the top-left, top-right, bottom-right
    /// and bottom-left one for somebody who reads the code from left to right.
    #[getter]
    fn corners<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows(py, self.0.corners.map(|(x, y)| [x, y]))
    }

    /// The text of a Code 39 that was written in "full ASCII" mode, where "+A" is "a". Nothing
    /// in the code says whether it was. None for other kinds and for a pair without a meaning.
    #[getter]
    fn code39_full_ascii(&self) -> Option<String> {
        self.0.barcode.code39_full_ascii()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let text = PyString::new(py, self.text()).repr()?;
        Ok(format!("Barcode({text}, {})", self.symbology()))
    }
}

/// Find the barcodes of an image and read them, `cv2.barcode.BarcodeDetector`, which does not
/// know Code 128 and Code 39.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8 with dark bars on a light ground, turned by any angle.
///     symbologies: the kinds to look for, see `draw_barcode`; None is all of them. Without
///         "UPC-A" such a code is read as the "EAN-13" it also is, with a zero in front.
///
/// Returns:
///     A list of Barcode, from top to bottom.
///
/// Example:
///     >>> from cv_native import objdetect
///     >>> image = objdetect.draw_barcode("RETINA", "Code 128")
///     >>> objdetect.read_barcodes(image)
///     [Barcode('RETINA', Code 128)]
#[pyfunction]
#[pyo3(signature = (image, symbologies=None))]
fn read_barcodes(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    symbologies: Option<Vec<String>>,
) -> PyResult<Vec<Barcode>> {
    let image = read_tensor::<u8>("image", image, GRAY)?;
    let mut detector = BarcodeDetector::new();
    if let Some(names) = symbologies {
        let kind = |name: &String| choice("symbologies", name, SYMBOLOGIES);
        detector.symbologies = names.iter().map(kind).collect::<PyResult<_>>()?;
    }
    let found = run(py, "read_barcodes", || {
        Ok::<_, Error>(detector.detect_and_decode(&image)?)
    })?;
    Ok(found.into_iter().map(Barcode).collect())
}

/// Draw a barcode.
///
/// Args:
///     text: what it says. "EAN-13", "EAN-8" and "UPC-A" take the number with its check digit,
///         which must be right, or without it; "Code 128" takes ASCII; "Code 39" takes digits,
///         capital letters and "-. $/+%".
///     symbology: one of these five names.
///     module_size: width in pixels of the narrowest bar.
///     height: of the bars, in pixels.
///     quiet_zone: width of the white border in modules. 11 is enough for every kind.
///     gs1: "Code 128" only: the text is a list of GS1 application identifiers, in which "\x1d"
///         ends a field of variable length.
///
/// Returns:
///     (H, W) uint8, 0 and 255.
///
/// Example:
///     >>> from cv_native import objdetect
///     >>> image = objdetect.draw_barcode("400638133393", "EAN-13", height=60)
///     >>> image.shape  # 95 modules and twice 11 for the border, 2 pixels each
///     (104, 234)
///     >>> objdetect.read_barcodes(image)  # with the check digit
///     [Barcode('4006381333931', EAN-13)]
#[pyfunction]
#[pyo3(signature = (text, symbology, module_size=2, height=60, quiet_zone=11, gs1=false))]
fn draw_barcode<'py>(
    py: Python<'py>,
    text: &str,
    symbology: &str,
    module_size: usize,
    height: usize,
    quiet_zone: usize,
    gs1: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let symbology = choice("symbology", symbology, SYMBOLOGIES)?;
    let sides = 1..=1 << 15;
    let expected = "1 to 32768";
    require(
        "module_size",
        module_size,
        sides.contains(&module_size),
        expected,
    )?;
    require("height", height, sides.contains(&height), expected)?;
    if gs1 && symbology != Symbology::Code128 {
        return Err(value_error("gs1", "only a Code 128 can be marked as GS1"));
    }
    let mut encoder = BarcodeEncoder::new(symbology);
    encoder.gs1 = gs1;
    let image = run(py, "draw_barcode", || {
        let symbol = encoder.encode(text)?;
        Ok::<_, Error>(symbol.draw(module_size, height, quiet_zone)?)
    })?;
    tensor_to_py(py, &image, 2)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Barcode>()?;
    m.add_class::<CharucoBoard>()?;
    m.add_class::<QrCode>()?;
    functions!(
        m,
        marker_dictionaries,
        draw_marker,
        detect_markers,
        estimate_marker_poses,
        read_qr_codes,
        detect_qr_codes,
        draw_qr_code,
        read_barcodes,
        draw_barcode,
    );
    Ok(())
}
