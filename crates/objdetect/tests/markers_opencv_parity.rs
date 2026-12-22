//! `cv_objdetect::markers` against OpenCV 5.1's `cv2.aruco`.
//!
//! The PNG fixtures and the expected values below come from
//! `tests/fixtures/markers/generate.py` (run with OpenCV 4.13) and
//! `generate_5x.py` (5.1): dictionaries, markers and ChArUco boards drawn by
//! OpenCV, and what OpenCV's `ArucoDetector` and `CharucoDetector` find in
//! them. 5.1 finds the same markers and corners as 4.13 in the scenes of
//! `generate.py`.

use cv_core::{CpuTensor, TensorShape};
use cv_objdetect::aruco::ArucoDetector;
use cv_objdetect::charuco::{CharucoBoard as TensorBoard, CharucoDetector, CharucoParameters};
use cv_objdetect::markers::*;
use image::{GrayImage, Luma};

fn fixture(name: &str) -> GrayImage {
    let path = format!(
        "{}/tests/fixtures/markers/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    image::open(&path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .into_luma8()
}

type Marker = (u16, [(f32, f32); 4]);

/// Ids and corners (marker's top-left first), sorted by id.
fn found(dets: impl IntoIterator<Item = (u16, [nalgebra::Point2<f32>; 4])>) -> Vec<Marker> {
    let mut out: Vec<Marker> = dets
        .into_iter()
        .map(|(id, c)| (id, c.map(|p| (p.x, p.y))))
        .collect();
    out.sort_by_key(|m| m.0);
    out
}

/// Every predefined dictionary: `(dictionary, payload side, markers,
/// maxCorrectionBits, checksum)` of OpenCV 5.1. The checksum is FNV-1a over
/// every marker's payload grid, row-major, 1 = white: OpenCV's
/// `Dictionary::getBitsFromByteList` for every id.
const DICTIONARIES: [(ArucoDictionary, usize, usize, u32, u64); 22] = [
    (ArucoDictionary::Dict4x4_50, 4, 50, 1, 0xe2417ad5bd52fcf1),
    (ArucoDictionary::Dict4x4_100, 4, 100, 1, 0xa2fe095b5fd1e534),
    (ArucoDictionary::Dict4x4_250, 4, 250, 1, 0x2991763e01083345),
    (
        ArucoDictionary::Dict4x4_1000,
        4,
        1000,
        0,
        0x7c5db9e1a5d43f3b,
    ),
    (ArucoDictionary::Dict5x5_50, 5, 50, 3, 0xd59d38d6a61471ae),
    (ArucoDictionary::Dict5x5_100, 5, 100, 3, 0x04110637e3c53b98),
    (ArucoDictionary::Dict5x5_250, 5, 250, 2, 0x8c9d9e1feb6e8172),
    (
        ArucoDictionary::Dict5x5_1000,
        5,
        1000,
        2,
        0xe9400f75a4d22a2f,
    ),
    (ArucoDictionary::Dict6x6_50, 6, 50, 6, 0x69856416627da313),
    (ArucoDictionary::Dict6x6_100, 6, 100, 5, 0x23a1c555c1499295),
    (ArucoDictionary::Dict6x6_250, 6, 250, 5, 0xf65af45d0f582e69),
    (
        ArucoDictionary::Dict6x6_1000,
        6,
        1000,
        4,
        0xf5b9db35ce45e078,
    ),
    (ArucoDictionary::Dict7x7_50, 7, 50, 9, 0xf3f1b0f5018d7de5),
    (ArucoDictionary::Dict7x7_100, 7, 100, 8, 0x07387185417435e2),
    (ArucoDictionary::Dict7x7_250, 7, 250, 8, 0x887beae466c42885),
    (
        ArucoDictionary::Dict7x7_1000,
        7,
        1000,
        6,
        0xe1f3933efbc93ff7,
    ),
    (
        ArucoDictionary::ArucoOriginal,
        5,
        1024,
        1,
        0x8cefdeaeefdaff25,
    ),
    (
        ArucoDictionary::ArucoMip36h12,
        6,
        250,
        5,
        0x6c9a49bf36869c95,
    ),
    (ArucoDictionary::AprilTag16h5, 4, 30, 2, 0xcae940bac39c3325),
    (ArucoDictionary::AprilTag25h9, 5, 35, 4, 0xce20954833c95bc5),
    (
        ArucoDictionary::AprilTag36h10,
        6,
        2320,
        4,
        0x1e6c64f9640270c7,
    ),
    (
        ArucoDictionary::AprilTag36h11,
        6,
        587,
        5,
        0x41439cfa91d9b1be,
    ),
];

#[test]
fn every_dictionary_marker_matches_opencv() {
    for (dict, side, markers, _, want) in DICTIONARIES {
        assert_eq!((dict.marker_size(), dict.dict_size()), (side, markers));
        let mut h = 0xcbf29ce484222325u64;
        for id in 0..dict.dict_size() {
            for bit in dict.get_marker(id).unwrap().into_iter().flatten() {
                h = (h ^ u64::from(bit)).wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(h, want, "{dict:?}");
        assert!(dict.get_marker(markers).is_none());
    }
}

/// `maxCorrectionBits` of OpenCV 5.1. Up to 4.13 the AprilTag families had 0.
#[test]
fn correction_capacities_match_opencv() {
    for (dict, _, _, max_correction_bits, _) in DICTIONARIES {
        assert_eq!(dict.max_correction_bits(), max_correction_bits, "{dict:?}");
    }
}

/// The damaged marker of `generate_5x.py`: `id` at 10 px per cell in a 20 px
/// white frame, with the payload cells `(7 k + 3) mod n`, `k < flips`,
/// inverted.
fn damaged_marker(dict: ArucoDictionary, id: usize, flips: usize) -> GrayImage {
    let side = dict.marker_size();
    let size = 10 * (side + 2);
    let marker = cv_objdetect::aruco::draw_marker(dict, id, size).unwrap();
    let marker = marker.as_slice().unwrap();
    let mut img = GrayImage::from_pixel(size as u32 + 40, size as u32 + 40, Luma([255]));
    for (i, &v) in marker.iter().enumerate() {
        img.put_pixel((i % size) as u32 + 20, (i / size) as u32 + 20, Luma([v]));
    }
    for k in 0..flips {
        let cell = (7 * k + 3) % (side * side);
        let (x0, y0) = ((cell % side + 3) * 10, (cell / side + 3) * 10);
        for y in y0..y0 + 10 {
            for x in x0..x0 + 10 {
                img.get_pixel_mut(x as u32, y as u32).0[0] ^= 255;
            }
        }
    }
    img
}

/// `(id, corners, confidence)` of `detect_u8_with_confidence`, by id.
fn with_confidence(img: &GrayImage, dict: ArucoDictionary) -> Vec<(usize, [(f64, f64); 4], f32)> {
    let shape = TensorShape::new(1, img.height() as usize, img.width() as usize);
    let tensor = CpuTensor::from_vec(img.as_raw().clone(), shape).unwrap();
    let mut found: Vec<_> = ArucoDetector::new(dict)
        .detect_u8_with_confidence(&tensor)
        .unwrap()
        .into_iter()
        .map(|(m, confidence)| (m.id, m.corners, confidence))
        .collect();
    found.sort_by_key(|m| m.0);
    found
}

/// `(dictionary, id, corners, confidence)` of a marker.
type Read = (ArucoDictionary, usize, [(f64, f64); 4], f32);

/// Ids, corners and confidences of OpenCV 5.1's `detectMarkersWithConfidence`
/// in three scenes, with every dictionary: a perspective view, blurred, of
/// markers with flipped cells, and the two undamaged scenes of `generate.py`.
/// One marker of the first scene (36h11 with 4 flipped cells) must not be
/// read.
#[test]
fn marker_confidence_matches_opencv() {
    let damaged: Vec<Read> = vec![
        (
            ArucoDictionary::Dict4x4_1000,
            999,
            [
                (199.0, 402.0),
                (202.0, 313.0),
                (294.0, 317.0),
                (292.0, 405.0),
            ],
            0.956597,
        ),
        (
            ArucoDictionary::Dict5x5_1000,
            512,
            [(56.0, 308.0), (144.0, 312.0), (140.0, 396.0), (51.0, 392.0)],
            0.940051,
        ),
        (
            ArucoDictionary::Dict6x6_1000,
            640,
            [
                (436.0, 277.0),
                (346.0, 272.0),
                (348.0, 187.0),
                (437.0, 192.0),
            ],
            0.896484,
        ),
        (
            ArucoDictionary::Dict7x7_50,
            49,
            [
                (431.0, 404.0),
                (345.0, 400.0),
                (347.0, 318.0),
                (432.0, 322.0),
            ],
            0.876543,
        ),
        (
            ArucoDictionary::Dict7x7_1000,
            777,
            [
                (202.0, 261.0),
                (205.0, 182.0),
                (290.0, 185.0),
                (288.0, 266.0),
            ],
            0.869599,
        ),
        (
            ArucoDictionary::ArucoOriginal,
            1023,
            [
                (489.0, 274.0),
                (487.0, 194.0),
                (571.0, 196.0),
                (573.0, 277.0),
            ],
            0.940051,
        ),
        (
            ArucoDictionary::ArucoMip36h12,
            200,
            [(61.0, 176.0), (153.0, 180.0), (150.0, 266.0), (57.0, 262.0)],
            0.916016,
        ),
        (
            ArucoDictionary::AprilTag16h5,
            21,
            [(573.0, 71.0), (575.0, 153.0), (488.0, 150.0), (486.0, 68.0)],
            0.918403,
        ),
        (
            ArucoDictionary::AprilTag25h9,
            8,
            [(432.0, 143.0), (349.0, 140.0), (348.0, 61.0), (432.0, 65.0)],
            0.871174,
        ),
        (
            ArucoDictionary::AprilTag36h10,
            2000,
            [(206.0, 138.0), (209.0, 54.0), (298.0, 60.0), (296.0, 142.0)],
            0.895508,
        ),
        (
            ArucoDictionary::AprilTag36h11,
            17,
            [(67.0, 48.0), (157.0, 53.0), (154.0, 136.0), (62.0, 131.0)],
            0.896484,
        ),
    ];
    let aruco: Vec<Read> = vec![
        (
            ArucoDictionary::Dict4x4_50,
            3,
            [(35.0, 38.0), (91.0, 37.0), (93.0, 92.0), (37.0, 94.0)],
            0.977431,
        ),
        (
            ArucoDictionary::Dict4x4_50,
            17,
            [(151.0, 113.0), (149.0, 45.0), (217.0, 44.0), (218.0, 111.0)],
            0.960069,
        ),
        (
            ArucoDictionary::Dict4x4_50,
            42,
            [(334.0, 102.0), (284.0, 103.0), (282.0, 53.0), (333.0, 52.0)],
            0.975694,
        ),
        (
            ArucoDictionary::Dict6x6_250,
            0,
            [(123.0, 159.0), (124.0, 234.0), (49.0, 235.0), (47.0, 160.0)],
            0.954102,
        ),
        (
            ArucoDictionary::Dict6x6_250,
            123,
            [
                (171.0, 168.0),
                (231.0, 167.0),
                (233.0, 226.0),
                (172.0, 227.0),
            ],
            0.974609,
        ),
        (
            ArucoDictionary::Dict6x6_250,
            249,
            [
                (287.0, 224.0),
                (285.0, 156.0),
                (352.0, 155.0),
                (354.0, 222.0),
            ],
            0.972656,
        ),
    ];
    let apriltag: Vec<Read> = vec![
        (
            ArucoDictionary::AprilTag16h5,
            4,
            [(21.0, 92.0), (22.0, 36.0), (80.0, 34.0), (79.0, 92.0)],
            0.953125,
        ),
        (
            ArucoDictionary::AprilTag25h9,
            20,
            [(141.0, 33.0), (206.0, 31.0), (205.0, 94.0), (140.0, 94.0)],
            0.971939,
        ),
        (
            ArucoDictionary::AprilTag36h10,
            1500,
            [(81.0, 213.0), (20.0, 211.0), (21.0, 151.0), (82.0, 151.0)],
            0.991211,
        ),
        (
            ArucoDictionary::AprilTag36h11,
            300,
            [
                (214.0, 152.0),
                (213.0, 224.0),
                (138.0, 222.0),
                (139.0, 152.0),
            ],
            0.966797,
        ),
        (
            ArucoDictionary::AprilTag36h11,
            586,
            [(267.0, 91.0), (329.0, 91.0), (328.0, 148.0), (267.0, 148.0)],
            0.993164,
        ),
    ];
    for (scene, want) in [
        ("damaged_scene.png", damaged),
        ("aruco_scene.png", aruco),
        ("apriltag_scene.png", apriltag),
    ] {
        let img = fixture(scene);
        for (dict, ..) in DICTIONARIES {
            let want: Vec<&Read> = want.iter().filter(|r| r.0 == dict).collect();
            // The smaller and larger sets of the same grid hold some of the
            // markers of `aruco_scene.png` too.
            if want.is_empty() && scene == "aruco_scene.png" {
                continue;
            }
            let got = with_confidence(&img, dict);
            assert_eq!(got.len(), want.len(), "{scene} {dict:?}: {got:?}");
            for (got, want) in got.iter().zip(want) {
                assert_eq!((got.0, got.1), (want.1, want.2), "{scene} {dict:?}");
                assert!(
                    (got.2 - want.3).abs() < 1e-6,
                    "{scene} {dict:?} {}: confidence {} vs {}",
                    got.0,
                    got.2,
                    want.3
                );
            }
        }
    }
}

/// Markers with 0 to `maxCorrectionBits + 2` flipped payload cells: OpenCV
/// 5.1 and this detector read the same ids, for three markers of each
/// dictionary. An AprilTag 36h11 marker is read with up to 3 flipped cells,
/// a 25h9 or 36h10 one with 2, a 16h5 one with 1.
#[test]
fn reads_damaged_markers_like_opencv() {
    let rows = include_str!("fixtures/markers/flipped_cells.txt");
    let mut wrong = Vec::new();
    for row in rows.lines() {
        let f: Vec<&str> = row.split(' ').collect();
        let (dict, ..) = DICTIONARIES
            .into_iter()
            .find(|(d, ..)| format!("{d:?}") == f[0])
            .unwrap();
        let (id, flips) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        let img = damaged_marker(dict, id, flips);
        let found: Vec<u16> = detect_aruco_markers(&img, dict)
            .unwrap()
            .iter()
            .map(|m| m.id)
            .collect();
        let want: Vec<u16> = f[3].parse().into_iter().collect();
        if found != want {
            wrong.push(format!("{row}: found {found:?}"));
        }
        let confidences: Vec<f32> = with_confidence(&img, dict).iter().map(|m| m.2).collect();
        let want: Vec<f32> = want.iter().map(|_| f[4].parse().unwrap()).collect();
        if confidences.len() != want.len()
            || confidences
                .iter()
                .zip(&want)
                .any(|(a, b)| (a - b).abs() > 1e-6)
        {
            wrong.push(format!("{row}: confidence {confidences:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} rows: {wrong:#?}", wrong.len());
}

/// `hamming` counts the wrong cells of an AprilTag.
#[test]
fn apriltag_hamming_counts_the_damaged_cells() {
    for (family, id, most) in [
        (AprilTagFamily::Tag16h5, 21, 1),
        (AprilTagFamily::Tag25h9, 8, 2),
        (AprilTagFamily::Tag36h10, 2000, 2),
        (AprilTagFamily::Tag36h11, 400, 3),
    ] {
        for flips in 0..=most {
            let img = damaged_marker(family.dictionary(), id, flips);
            let tags = detect_apriltags(&img, family).unwrap();
            let read: Vec<(u16, u8)> = tags.iter().map(|t| (t.id, t.hamming)).collect();
            assert_eq!(read, [(id as u16, flips as u8)], "{family:?}");
        }
        let img = damaged_marker(family.dictionary(), id, most + 1);
        assert!(detect_apriltags(&img, family).unwrap().is_empty());
    }
}

/// Markers drawn by `generateImageMarker`, turned and seen in perspective:
/// the same ids and corners as OpenCV's `detectMarkers`.
#[test]
fn reads_opencv_aruco_markers() {
    let img = fixture("aruco_scene.png");
    let cases: [(ArucoDictionary, Vec<Marker>); 2] = [
        (
            ArucoDictionary::Dict4x4_50,
            vec![
                (3, [(35.0, 38.0), (91.0, 37.0), (93.0, 92.0), (37.0, 94.0)]),
                (
                    17,
                    [(151.0, 113.0), (149.0, 45.0), (217.0, 44.0), (218.0, 111.0)],
                ),
                (
                    42,
                    [(334.0, 102.0), (284.0, 103.0), (282.0, 53.0), (333.0, 52.0)],
                ),
            ],
        ),
        (
            ArucoDictionary::Dict6x6_250,
            vec![
                (
                    0,
                    [(123.0, 159.0), (124.0, 234.0), (49.0, 235.0), (47.0, 160.0)],
                ),
                (
                    123,
                    [
                        (171.0, 168.0),
                        (231.0, 167.0),
                        (233.0, 226.0),
                        (172.0, 227.0),
                    ],
                ),
                (
                    249,
                    [
                        (287.0, 224.0),
                        (285.0, 156.0),
                        (352.0, 155.0),
                        (354.0, 222.0),
                    ],
                ),
            ],
        ),
    ];
    for (dict, want) in cases {
        let dets = detect_aruco_markers(&img, dict).unwrap();
        assert_eq!(
            found(dets.iter().map(|d| (d.id, d.corners))),
            want,
            "{dict:?}"
        );
    }
    // Rotations: the scene turned the markers 0, 1 and 2 quarter turns
    // counter-clockwise (4x4) and 3, 0, 1 (6x6).
    let rot = |dict| {
        let mut r: Vec<(u16, u8)> = detect_aruco_markers(&img, dict)
            .unwrap()
            .iter()
            .map(|d| (d.id, d.rotation_cw))
            .collect();
        r.sort();
        r
    };
    assert_eq!(rot(ArucoDictionary::Dict4x4_50), [(3, 0), (17, 1), (42, 2)]);
    assert_eq!(
        rot(ArucoDictionary::Dict6x6_250),
        [(0, 3), (123, 0), (249, 1)]
    );
}

/// AprilTags drawn by OpenCV (`DICT_APRILTAG_*`): the same ids and corners
/// as OpenCV's `detectMarkers` with each family's dictionary.
#[test]
fn reads_opencv_apriltags() {
    let img = fixture("apriltag_scene.png");
    let cases: [(AprilTagFamily, Vec<Marker>); 4] = [
        (
            AprilTagFamily::Tag16h5,
            vec![(4, [(21.0, 92.0), (22.0, 36.0), (80.0, 34.0), (79.0, 92.0)])],
        ),
        (
            AprilTagFamily::Tag25h9,
            vec![(
                20,
                [(141.0, 33.0), (206.0, 31.0), (205.0, 94.0), (140.0, 94.0)],
            )],
        ),
        (
            AprilTagFamily::Tag36h10,
            vec![(
                1500,
                [(81.0, 213.0), (20.0, 211.0), (21.0, 151.0), (82.0, 151.0)],
            )],
        ),
        (
            AprilTagFamily::Tag36h11,
            vec![
                (
                    300,
                    [
                        (214.0, 152.0),
                        (213.0, 224.0),
                        (138.0, 222.0),
                        (139.0, 152.0),
                    ],
                ),
                (
                    586,
                    [(267.0, 91.0), (329.0, 91.0), (328.0, 148.0), (267.0, 148.0)],
                ),
            ],
        ),
    ];
    for (family, want) in cases {
        let dets = detect_apriltags(&img, family).unwrap();
        assert!(dets.iter().all(|d| d.hamming == 0));
        assert_eq!(
            found(dets.iter().map(|d| (d.id, d.corners))),
            want,
            "{family:?}"
        );
    }
}

/// Boards drawn here are OpenCV's `CharucoBoard::generateImage` images,
/// pixel for pixel: square colours, marker ids and placement, the marker
/// inset and the fitting of the board inside a margin.
#[test]
fn draws_opencv_charuco_boards() {
    let board = create_charuco_board(5, 7, 0.04, 0.03, ArucoDictionary::Dict4x4_50).unwrap();
    assert_eq!(
        draw_charuco_board(&board, 40).unwrap(),
        fixture("charuco_5x7_4x4_50.png")
    );

    let board = create_charuco_board(6, 4, 1.0, 0.7, ArucoDictionary::Dict5x5_100).unwrap();
    assert_eq!(
        generate_charuco_board_image(&board, 500, 380, 17).unwrap(),
        fixture("charuco_6x4_5x5_100_margin.png")
    );

    let board = create_charuco_board(7, 5, 0.035, 0.021, ArucoDictionary::Dict6x6_250).unwrap();
    assert_eq!(
        generate_charuco_board_image(&board, 613, 452, 9).unwrap(),
        fixture("charuco_7x5_6x6_250_margin.png")
    );
}

/// A single marker image is the matching `generateImageMarker` output: the
/// 4x4 board's marker 0 sits at (45, 5) in the 5x7 board image above
/// (square 40 px, marker 30 px, inset 5 px).
#[test]
fn draws_opencv_markers() {
    let board = fixture("charuco_5x7_4x4_50.png");
    // `draw_aruco_marker` sizes are multiples of the cell count; 30 px is
    // 6 cells of 5 px.
    let marker = draw_aruco_marker(ArucoDictionary::Dict4x4_50, 0, 5).unwrap();
    for y in 0..30 {
        for x in 0..30 {
            assert_eq!(
                marker.get_pixel(x, y),
                board.get_pixel(45 + x, 5 + y),
                "pixel ({x}, {y})"
            );
        }
    }

    // Sizes that are not a multiple of the cell count follow OpenCV's
    // `INTER_NEAREST` resize: at 34 px, pixel 17 still shows cell 2
    // (`floor(17 * (1 / (34 / 6)))`), not cell 3 (`17 * 6 / 34`). Cells 2
    // and 3 of marker 0 differ in its first payload row.
    let m = cv_objdetect::aruco::draw_marker(ArucoDictionary::Dict4x4_50, 0, 34).unwrap();
    let px = m.as_slice().unwrap();
    for i in 0..34 {
        assert_eq!(px[i * 34 + 17], px[i * 34 + 16], "row {i}");
        assert_eq!(px[17 * 34 + i], px[16 * 34 + i], "column {i}");
    }
    assert_ne!(px[7 * 34 + 16], px[7 * 34 + 18]);
}

/// Ids and corners of `charuco::CharucoDetector` with default parameters.
fn charuco_corners(board: &CharucoBoard, img: &GrayImage) -> Vec<(i32, (f32, f32))> {
    let tensor_board = TensorBoard::new(
        board.squares_x as usize,
        board.squares_y as usize,
        f64::from(board.square_length),
        f64::from(board.marker_length),
        board.dictionary,
    );
    let detector = CharucoDetector::new(
        tensor_board,
        CharucoParameters::default(),
        ArucoDetector::new(board.dictionary),
    );
    let pixels: Vec<f32> = img.pixels().map(|p| f32::from(p[0]) / 255.0).collect();
    let shape = TensorShape::new(1, img.height() as usize, img.width() as usize);
    let tensor = CpuTensor::from_vec(pixels, shape).unwrap();
    let result = detector.detect(&tensor).unwrap();
    let corners = result.corners.iter().map(|c| (c[0], c[1]));
    result.ids.iter().copied().zip(corners).collect()
}

/// Panics unless both hold the same ids with corners less than `tolerance`
/// apart in x and y.
fn assert_same_corners(got: &[(i32, (f32, f32))], want: &[(i32, (f32, f32))], tolerance: f32) {
    let ids = |c: &[(i32, (f32, f32))]| c.iter().map(|c| c.0).collect::<Vec<_>>();
    assert_eq!(ids(got), ids(want));
    for (&(id, (x, y)), &(_, (wx, wy))) in got.iter().zip(want) {
        assert!(
            (x - wx).abs() < tolerance && (y - wy).abs() < tolerance,
            "corner {id}: ({x}, {y}) vs OpenCV ({wx}, {wy})"
        );
    }
}

/// `markers` boards are boards of `charuco::CharucoBoard`: on the board
/// drawn here (identical to OpenCV's), `charuco::CharucoDetector` finds the
/// corners OpenCV 5.1's `detectBoard` finds, which are the true ones.
///
/// Up to 4.13 `detectBoard` reported them 0.5 px further out (60.018 for
/// 59.5): it moved the points by half a pixel around `cornerSubPix`, which
/// 4.14 and 5.1 no longer do (charuco_detector.cpp).
#[test]
fn charuco_detector_reads_drawn_boards() {
    let board = create_charuco_board(5, 7, 0.04, 0.03, ArucoDictionary::Dict4x4_50).unwrap();
    let img = draw_charuco_board(&board, 40).unwrap();
    let mut framed = GrayImage::from_pixel(240, 320, Luma([255]));
    image::imageops::replace(&mut framed, &img, 20, 20);

    // Corner (gx, gy) is the boundary between pixels 20 + 40 g - 1 and
    // 20 + 40 g, at 19.5 + 40 g in pixel-centre coordinates. OpenCV 5.1 gives
    // exactly these values.
    let opencv: Vec<(i32, (f32, f32))> = (0..24)
        .map(|id| {
            let (gx, gy) = ((id % 4 + 1) as f32, (id / 4 + 1) as f32);
            (id, (19.5 + 40.0 * gx, 19.5 + 40.0 * gy))
        })
        .collect();
    assert_same_corners(&charuco_corners(&board, &framed), &opencv, 1e-4);
}

/// A 7x5 board in perspective, blurred, one marker covered: the corners of
/// OpenCV 5.1's `detectBoard`, without the four of the covered marker.
#[test]
fn charuco_corners_match_opencv_in_perspective() {
    let opencv: [(i32, (f32, f32)); 20] = [
        (0, (156.15677, 133.95084)),
        (1, (227.35190, 139.34535)),
        (2, (298.11740, 144.71080)),
        (3, (368.37921, 150.03754)),
        (4, (438.19757, 155.32755)),
        (5, (507.62100, 160.57991)),
        (6, (149.01875, 201.56686)),
        (7, (220.43634, 206.75238)),
        (10, (431.90973, 222.12091)),
        (11, (501.46652, 227.18257)),
        (12, (141.83052, 269.54620)),
        (13, (213.45941, 274.53375)),
        (16, (425.56729, 289.28262)),
        (17, (495.30124, 294.13480)),
        (18, (134.61165, 337.88364)),
        (19, (206.44885, 342.64844)),
        (20, (277.83661, 347.40378)),
        (21, (348.75214, 352.10529)),
        (22, (419.16998, 356.74469)),
        (23, (489.13486, 361.42279)),
    ];
    let board = create_charuco_board(7, 5, 0.035, 0.021, ArucoDictionary::Dict6x6_250).unwrap();
    let got = charuco_corners(&board, &fixture("charuco_view.png"));
    assert_same_corners(&got, &opencv, 1e-4);
}
