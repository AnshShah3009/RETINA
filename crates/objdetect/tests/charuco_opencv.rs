//! `CharucoDetector` and the board images against OpenCV 5.1, for boards and
//! settings other than the default. The fixtures and the corners below come
//! from `fixtures/markers/generate_charuco.py`.

use cv_core::{CpuTensor, TensorShape};
use cv_objdetect::aruco::{ArucoDetector, ArucoDictionary, DetectorParameters};
use cv_objdetect::charuco::{CharucoDetector, CharucoParameters};
use cv_objdetect::markers::{CharucoBoard, create_charuco_board, generate_charuco_board_image};
use image::GrayImage;

type Corners = Vec<(i32, (f32, f32))>;

fn fixture(name: &str) -> GrayImage {
    let path = format!(
        "{}/tests/fixtures/markers/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    image::open(path).unwrap().into_luma8()
}

fn detect(board: &CharucoBoard, params: DetectorParameters, image: &GrayImage) -> Corners {
    let detector = CharucoDetector::new(
        board.into(),
        CharucoParameters::default(),
        ArucoDetector::with_parameters(board.dictionary, params),
    );
    let pixels: Vec<f32> = image.pixels().map(|p| f32::from(p[0])).collect();
    let shape = TensorShape::new(1, image.height() as usize, image.width() as usize);
    let tensor = CpuTensor::from_vec(pixels, shape).unwrap();
    let found = detector.detect(&tensor).unwrap();
    let corners = found.corners.iter().map(|c| (c[0], c[1]));
    found.ids.into_iter().zip(corners).collect()
}

fn assert_same(got: &Corners, opencv: &[(i32, (f32, f32))], tolerance: f32) {
    let ids = |c: &[(i32, (f32, f32))]| c.iter().map(|c| c.0).collect::<Vec<_>>();
    assert_eq!(ids(got), ids(opencv));
    for (&(id, (x, y)), &(_, (wx, wy))) in got.iter().zip(opencv) {
        assert!(
            (x - wx).abs() < tolerance && (y - wy).abs() < tolerance,
            "corner {id}: ({x}, {y}), OpenCV ({wx}, {wy})"
        );
    }
}

/// `CharucoBoard::setLegacyPattern(true)`: the board image and its corners. A
/// present-day board does not match it, in OpenCV neither.
#[test]
fn legacy_board_with_an_even_number_of_rows() {
    let opencv = [
        (0, (68.609, 67.5532)),
        (1, (115.2957, 67.7043)),
        (2, (162.4298, 67.3651)),
        (3, (210.2957, 67.7043)),
        (4, (68.5, 114.5)),
        (5, (115.4468, 114.391)),
        (6, (162.3389, 114.8006)),
        (7, (210.4468, 114.391)),
        (8, (68.391, 161.4468)),
        (9, (115.5411, 161.541)),
        (10, (162.283, 161.2782)),
        (11, (210.5411, 161.5411)),
    ];
    let present = create_charuco_board(5, 4, 1.0, 0.75, ArucoDictionary::Dict4x4_50).unwrap();
    let legacy = present.clone().with_legacy_pattern(true);
    let image = fixture("charuco_legacy_5x4.png");
    assert!(generate_charuco_board_image(&legacy, 280, 230, 20).unwrap() == image);
    assert_same(&detect(&legacy, Default::default(), &image), &opencv, 2e-3);
    assert!(detect(&present, Default::default(), &image).is_empty());
}

/// An odd number of rows gives the same board either way, as in OpenCV.
#[test]
fn legacy_board_with_an_odd_number_of_rows() {
    let board = create_charuco_board(4, 5, 1.0, 0.75, ArucoDictionary::Dict4x4_50).unwrap();
    let image = |b: &CharucoBoard| generate_charuco_board_image(b, 200, 250, 0).unwrap();
    assert!(image(&board) == image(&board.clone().with_legacy_pattern(true)));
}

/// Marker ids 20 to 31, on a legacy board.
#[test]
fn board_with_its_own_marker_ids() {
    let opencv = [
        (0, (59.3074, 59.3074)),
        (1, (99.5403, 59.5403)),
        (2, (139.3546, 59.3947)),
        (3, (59.5403, 99.5403)),
        (4, (99.3074, 99.3074)),
        (5, (139.6454, 99.3947)),
        (6, (59.3074, 139.3074)),
        (7, (99.5403, 139.5403)),
        (8, (139.3546, 139.3947)),
        (9, (59.5403, 179.5403)),
        (10, (99.3074, 179.3074)),
        (11, (139.6454, 179.3947)),
        (12, (59.3947, 219.3546)),
        (13, (99.3947, 219.6454)),
        (14, (139.5, 219.5)),
    ];
    let mut board = create_charuco_board(4, 6, 0.03, 0.02, ArucoDictionary::Dict4x4_50)
        .unwrap()
        .with_legacy_pattern(true);
    let image = fixture("charuco_legacy_4x6_ids.png");
    assert!(detect(&board, Default::default(), &image).is_empty());
    board.marker_ids = (20..32).collect();
    assert!(generate_charuco_board_image(&board, 200, 280, 20).unwrap() == image);
    assert_same(&detect(&board, Default::default(), &image), &opencv, 2e-3);
}

/// The chessboard corners are refined with the `ArucoDetector`'s iteration
/// limit and accuracy; both used to be ignored.
#[test]
fn corner_refinement_settings_are_used() {
    let default = [
        (0, (97.8758, 75.7317)),
        (1, (143.7119, 80.0789)),
        (4, (95.6206, 112.6526)),
        (5, (143.5968, 116.4819)),
        (6, (189.6363, 120.4152)),
        (7, (234.6782, 124.2908)),
        (8, (93.2738, 152.327)),
        (9, (142.7829, 155.6529)),
        (10, (191.0359, 159.1514)),
        (11, (237.6062, 162.421)),
    ];
    let one_iteration = [
        (0, (98.4174, 75.485)),
        (1, (143.3996, 79.7874)),
        (4, (95.6856, 112.7173)),
        (5, (143.7416, 116.4009)),
        (6, (189.5698, 120.3934)),
        (7, (234.6889, 124.3066)),
        (8, (93.4263, 152.2716)),
        (9, (142.8164, 155.6782)),
        (10, (191.0993, 159.0823)),
        (11, (237.6327, 162.4034)),
    ];
    let accurate = [
        (0, (97.5919, 75.8801)),
        (1, (143.8534, 80.2149)),
        (4, (95.5144, 112.5653)),
        (5, (143.5265, 116.5206)),
        (6, (189.6711, 120.4319)),
        (7, (234.6809, 124.2876)),
        (8, (93.2502, 152.3383)),
        (9, (142.7405, 155.619)),
        (10, (190.9082, 159.228)),
        (11, (237.5994, 162.4156)),
    ];
    let board = create_charuco_board(5, 4, 1.0, 0.75, ArucoDictionary::Dict4x4_50).unwrap();
    let image = fixture("charuco_blurred.png");
    let run = |iterations, accuracy| {
        let params = DetectorParameters {
            corner_refinement_max_iterations: iterations,
            corner_refinement_min_accuracy: accuracy,
            ..Default::default()
        };
        detect(&board, params, &image)
    };
    assert_same(&run(30, 0.1), &default, 2e-3);
    assert_same(&run(1, 0.1), &one_iteration, 2e-3);
    assert_same(&run(100, 1e-4), &accurate, 2e-3);
}
