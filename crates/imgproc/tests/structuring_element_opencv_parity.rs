//! `create_morph_kernel` against `cv2.getStructuringElement`, cv2 5.1.
//!
//! A cross with an even side used to reach one cell beyond it, and the
//! ellipse was another one: all of a 3x3 square, 21 cells of 5x5 where OpenCV
//! has 17.

use cv_imgproc::{MorphShape, create_morph_kernel, dilate};
use image::{GrayImage, Luma};

/// The element as rows of text. Panics if a cell lies outside or is doubled.
fn draw(shape: MorphShape, w: u32, h: u32) -> Vec<String> {
    let mut rows = vec![vec!['.'; w as usize]; h as usize];
    for (dx, dy) in create_morph_kernel(shape, w, h) {
        let cell = &mut rows[(dy + h as i32 / 2) as usize][(dx + w as i32 / 2) as usize];
        assert_eq!(*cell, '.', "{shape:?} {w}x{h}: ({dx}, {dy}) twice");
        *cell = '#';
    }
    rows.into_iter().map(String::from_iter).collect()
}

#[test]
fn ellipses_match_opencv() {
    for (w, h, want) in [
        (3, 3, ".#. ### .#."),
        (5, 5, "..#.. ##### ##### ##### ..#.."),
        (4, 4, "..#. #### #### ####"),
        (7, 5, "...#... ####### ####### ####### ...#..."),
        (
            6,
            9,
            "...#.. .##### ###### ###### ###### ###### ###### .##### ...#..",
        ),
        (2, 2, ".# ##"),
        (4, 1, "..#."),
        (9, 5, "....#.... .#######. ######### .#######. ....#...."),
    ] {
        assert_eq!(draw(MorphShape::Ellipse, w, h).join(" "), want, "{w}x{h}");
    }
}

/// `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h)).sum()` for heights
/// 1 to 15 (rows) and widths 1 to 15.
#[test]
fn ellipses_of_all_sizes_have_the_area_of_opencv() {
    let want: [[usize; 15]; 15] = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        [4, 7, 10, 13, 16, 19, 22, 23, 24, 29, 30, 35, 36, 41, 42],
        [5, 8, 11, 14, 17, 20, 23, 24, 25, 30, 31, 36, 37, 42, 43],
        [6, 11, 16, 19, 22, 29, 32, 39, 42, 49, 52, 55, 58, 65, 68],
        [7, 12, 17, 20, 23, 30, 33, 40, 43, 50, 53, 56, 59, 66, 69],
        [8, 15, 22, 27, 32, 41, 46, 53, 56, 63, 66, 77, 80, 91, 94],
        [9, 16, 23, 28, 33, 42, 47, 54, 57, 64, 67, 78, 81, 92, 95],
        [
            10, 19, 28, 35, 42, 51, 56, 65, 70, 83, 88, 99, 102, 113, 116,
        ],
        [
            11, 20, 29, 36, 43, 52, 57, 66, 71, 84, 89, 100, 103, 114, 117,
        ],
        [
            12, 23, 34, 41, 48, 63, 70, 79, 84, 101, 106, 115, 120, 137, 142,
        ],
        [
            13, 24, 35, 42, 49, 64, 71, 80, 85, 102, 107, 116, 121, 138, 143,
        ],
        [
            14, 27, 40, 49, 58, 73, 80, 95, 102, 117, 124, 137, 142, 163, 168,
        ],
        [
            15, 28, 41, 50, 59, 74, 81, 96, 103, 118, 125, 138, 143, 164, 169,
        ],
    ];
    for (h, row) in (1..).zip(&want) {
        for (w, &want) in (1..).zip(row) {
            let cells = draw(MorphShape::Ellipse, w, h).concat();
            assert_eq!(cells.matches('#').count(), want, "{w}x{h}");
        }
    }
}

/// The row and the column through the anchor `(w / 2, h / 2)`.
#[test]
fn crosses_stay_inside_their_size() {
    for w in 1..=15u32 {
        for h in 1..=15u32 {
            let mut want = vec![".".repeat(w as usize); h as usize];
            for row in &mut want {
                let x = w as usize / 2;
                row.replace_range(x..=x, "#");
            }
            want[h as usize / 2] = "#".repeat(w as usize);
            assert_eq!(draw(MorphShape::Cross, w, h), want, "{w}x{h}");
        }
    }
}

/// `cv2.dilate` of one pixel with a 2x2 cross sets three pixels, not five.
#[test]
fn dilation_by_an_even_cross() {
    let mut img = GrayImage::new(5, 5);
    img.put_pixel(2, 2, Luma([255]));
    let out = dilate(&img, &create_morph_kernel(MorphShape::Cross, 2, 2), 1);
    let set = out.enumerate_pixels().filter(|(_, _, v)| v[0] == 255);
    let set: Vec<(u32, u32)> = set.map(|(x, y, _)| (x, y)).collect();
    assert_eq!(set, [(2, 2), (3, 2), (2, 3)]);
}
