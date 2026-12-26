//! `watershed` and `grab_cut` against `cv2.watershed` and `cv2.grabCut`
//! (OpenCV 5.1), and against scenes whose segmentation is known.

use cv_core::{CpuTensor, Error, TensorShape};
use cv_imgproc::segmentation::{
    GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD, GrabCutMode, grab_cut, watershed,
};

/// A CHW image from the colour of each pixel.
fn image(w: usize, h: usize, colour: impl Fn(usize, usize) -> [f32; 3]) -> CpuTensor<f32> {
    let mut data = vec![0.0; 3 * w * h];
    for y in 0..h {
        for x in 0..w {
            for (c, v) in colour(x, y).into_iter().enumerate() {
                data[(c * h + y) * w + x] = v;
            }
        }
    }
    CpuTensor::from_vec(data, TensorShape::new(3, h, w)).unwrap()
}

fn noise(count: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..count)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

// ---- watershed --------------------------------------------------------------

fn flooded(image: &CpuTensor<f32>, seeds: &[(usize, usize, i32)]) -> CpuTensor<i32> {
    let (_, h, w) = image.shape.chw();
    let mut markers = vec![0; w * h];
    for &(x, y, label) in seeds {
        markers[y * w + x] = label;
    }
    let mut markers = CpuTensor::from_vec(markers, TensorShape::new(1, h, w)).unwrap();
    watershed(image, &mut markers).unwrap();
    markers
}

/// One string per row, `#` for -1.
fn rows(markers: &CpuTensor<i32>) -> Vec<String> {
    let text = |&v: &i32| match v {
        -1 => "#".to_string(),
        v => v.to_string(),
    };
    let data = markers.as_slice().unwrap();
    data.chunks(markers.shape.width)
        .map(|row| row.iter().map(text).collect())
        .collect()
}

/// Two seeds on a plateau meet half-way.
#[test]
fn watershed_on_a_flat_image_grows_evenly() {
    let markers = flooded(
        &image(41, 41, |_, _| [100.0; 3]),
        &[(5, 20, 1), (35, 20, 2)],
    );
    let inner = format!("#{}#{}#", "1".repeat(19), "2".repeat(19));
    for (y, row) in rows(&markers).iter().enumerate() {
        let border = y == 0 || y == 40;
        assert_eq!(
            *row,
            if border {
                "#".repeat(41)
            } else {
                inner.clone()
            }
        );
    }
}

/// The three channels are LCG noise of seeds 5, 6 and 7, cut to 0, 64, 128
/// and 192, so that many priorities tie.
fn four_levels() -> CpuTensor<f32> {
    let channels = [5, 6, 7].map(|seed| noise(24 * 18, seed));
    image(24, 18, |x, y| {
        channels.each_ref().map(|c| f32::from(c[y * 24 + x] & 0xc0))
    })
}

const FOUR_BASINS: [&str; 18] = [
    "########################",
    "#1111111#44444444444444#",
    "#111111#444444444444444#",
    "#1111111#44##4444444444#",
    "#11111111##22#444444444#",
    "#1111111111#22#44444444#",
    "#11111111111#2#44444444#",
    "#1111111111#22#44444444#",
    "#1111111111#222#444444##",
    "#111111111#22222#4444#3#",
    "#111111111#22222#4444#3#",
    "#11111111#2222222##4#33#",
    "#11111111#2222222#3#333#",
    "#11111111#222222#333333#",
    "#1111111#2222222#333333#",
    "#1111111#222222#3333333#",
    "#11111111#22222#3333333#",
    "########################",
];

#[test]
fn watershed_matches_opencv() {
    // A seed on the border of the image does not count, and a negative marker
    // is an unlabelled pixel.
    let seeds = [
        (3, 2, 1),
        (12, 9, 2),
        (20, 15, 3),
        (18, 4, 4),
        (4, 10, -1),
        (4, 11, -7),
        (0, 0, 9),
    ];
    let mut markers = flooded(&four_levels(), &seeds);
    assert_eq!(rows(&markers), FOUR_BASINS);
    // Run again on its own result: the borders are drawn anew.
    watershed(&four_levels(), &mut markers).unwrap();
    assert_eq!(rows(&markers), FOUR_BASINS);
}

/// Values that are no bytes take another queue, with the same order.
#[test]
fn watershed_does_not_depend_on_the_scale_of_the_image() {
    let mut scaled = four_levels();
    for v in scaled.as_mut_slice().unwrap() {
        *v /= 256.0;
    }
    let seeds = [(3, 2, 1), (12, 9, 2), (20, 15, 3), (18, 4, 4)];
    assert_eq!(rows(&flooded(&scaled, &seeds)), FOUR_BASINS);
}

#[test]
fn watershed_of_tiny_images_and_without_seeds() {
    for (w, h) in [(0, 0), (1, 1), (5, 1), (2, 2), (1, 7)] {
        let markers = flooded(&image(w, h, |_, _| [0.0; 3]), &[]);
        assert!(markers.as_slice().unwrap().iter().all(|&v| v == -1));
    }
    let markers = flooded(&image(4, 3, |_, _| [0.0; 3]), &[(1, 1, -5)]);
    assert_eq!(rows(&markers), ["####", "#00#", "####"]);
}

// ---- grab_cut ---------------------------------------------------------------

fn mask(w: usize, h: usize, value: impl Fn(usize, usize) -> u8) -> CpuTensor<u8> {
    let data = (0..w * h).map(|i| value(i % w, i / w)).collect();
    CpuTensor::from_vec(data, TensorShape::new(1, h, w)).unwrap()
}

fn is_foreground(v: u8) -> bool {
    v == GC_FGD || v == GC_PR_FGD
}

/// Intersection over union of the foreground and `truth`.
fn overlap(mask: &CpuTensor<u8>, truth: impl Fn(usize, usize) -> bool) -> f64 {
    let w = mask.shape.width;
    let (mut both, mut either) = (0, 0);
    for (i, &v) in mask.as_slice().unwrap().iter().enumerate() {
        let (a, b) = (is_foreground(v), truth(i % w, i / w));
        both += u32::from(a && b);
        either += u32::from(a || b);
    }
    f64::from(both) / f64::from(either)
}

fn in_square(x: usize, y: usize) -> bool {
    (14..26).contains(&x) && (14..26).contains(&y)
}

fn square_scene() -> CpuTensor<f32> {
    image(40, 40, |x, y| {
        if in_square(x, y) {
            [200.0, 60.0, 60.0]
        } else {
            [60.0, 60.0, 200.0]
        }
    })
}

/// cv2 finds the 144 pixels of the square exactly; a rectangle that is merely
/// returned as it was given has 784.
#[test]
fn grab_cut_shrinks_the_rectangle_to_the_object() {
    let mut m = mask(40, 40, |_, _| 0);
    let rect = Some((6, 6, 28, 28));
    grab_cut(&square_scene(), &mut m, rect, 5, GrabCutMode::InitWithRect).unwrap();
    for (i, &v) in m.as_slice().unwrap().iter().enumerate() {
        let (x, y) = (i % 40, i / 40);
        let want = if in_square(x, y) {
            GC_PR_FGD
        } else if (6..34).contains(&x) && (6..34).contains(&y) {
            GC_PR_BGD
        } else {
            GC_BGD
        };
        assert_eq!(v, want, "at ({x}, {y})");
    }
}

fn in_ellipse(x: usize, y: usize) -> bool {
    let (dx, dy) = ((x as f64 - 80.0) / 45.0, (y as f64 - 60.0) / 35.0);
    dx * dx + dy * dy < 1.0
}

/// An object of two colours on a background of two colours, each channel with
/// noise of standard deviation 15.
fn two_tone_scene(scale: f32) -> CpuTensor<f32> {
    let uniform: Vec<Vec<u8>> = (0..12).map(|k| noise(160 * 120, 100 + k)).collect();
    image(160, 120, |x, y| {
        let base = match (in_ellipse(x, y), x < 80, y < 60) {
            (true, _, true) => [200.0, 200.0, 100.0],
            (true, _, false) => [128.0, 128.0, 128.0],
            (false, true, _) => [60.0, 120.0, 60.0],
            (false, false, _) => [120.0, 60.0, 60.0],
        };
        [0, 1, 2].map(|c| {
            // Four uniform numbers from 0 to 255 have a deviation of 147.8.
            let sum: f32 = (0..4)
                .map(|k| f32::from(uniform[4 * c + k][y * 160 + x]))
                .sum();
            let v: f32 = base[c] + (sum - 510.0) * 15.0 / 147.8;
            v.round().clamp(0.0, 255.0) * scale
        })
    })
}

#[test]
fn grab_cut_separates_objects_of_several_colours() {
    for scale in [1.0, 1.0 / 255.0] {
        let mut m = mask(160, 120, |_, _| 0);
        let rect = Some((25, 15, 110, 90));
        grab_cut(
            &two_tone_scene(scale),
            &mut m,
            rect,
            5,
            GrabCutMode::InitWithRect,
        )
        .unwrap();
        let overlap = overlap(&m, in_ellipse);
        assert!(overlap > 0.99, "overlap {overlap} at scale {scale}");
    }
}

/// What the caller marks as certain stays, even against the colours, and the
/// probable pixels follow the colours whatever they started as.
#[test]
fn grab_cut_keeps_the_pixels_the_caller_marked() {
    for mode in [GrabCutMode::InitWithMask, GrabCutMode::Eval] {
        let mut m = mask(40, 40, |x, y| match (x, y) {
            (16..20, 16..20) => GC_FGD,
            (3, 3) => GC_FGD,
            (0..40, 0..2) => GC_BGD,
            (22, 22) => GC_BGD,
            (_, 0..20) => GC_PR_BGD,
            _ => GC_PR_FGD,
        });
        grab_cut(&square_scene(), &mut m, None, 5, mode).unwrap();
        let m = m.as_slice().unwrap();
        assert_eq!((m[3 * 40 + 3], m[22 * 40 + 22]), (GC_FGD, GC_BGD));
        for (i, &v) in m.iter().enumerate() {
            let (x, y) = (i % 40, i / 40);
            if !matches!((x, y), (3, 3) | (22, 22)) {
                assert_eq!(is_foreground(v), in_square(x, y), "at ({x}, {y})");
            }
        }
    }
}

#[test]
fn grab_cut_clips_a_rectangle_that_leaves_the_image() {
    let image = square_scene();
    let mut m = mask(40, 40, |_, _| 0);
    let rect = Some((10, 10, u32::MAX, u32::MAX));
    grab_cut(&image, &mut m, rect, 5, GrabCutMode::InitWithRect).unwrap();
    assert_eq!(overlap(&m, in_square), 1.0);
}

#[test]
fn grab_cut_needs_samples_of_both_sides() {
    let image = square_scene();
    let fails = |mut m: CpuTensor<u8>, rect, mode| {
        let result = grab_cut(&image, &mut m, rect, 2, mode);
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{result:?}");
    };
    let by_mask = GrabCutMode::InitWithMask;
    fails(mask(40, 40, |_, _| GC_PR_BGD), None, by_mask);
    fails(mask(40, 40, |_, _| GC_FGD), None, by_mask);
    // No value of a mask, as cv2 complains.
    fails(mask(40, 40, |x, _| (x % 5) as u8), None, by_mask);
    let by_rect = GrabCutMode::InitWithRect;
    fails(mask(40, 40, |_, _| 0), Some((0, 0, 40, 40)), by_rect);
    fails(mask(40, 40, |_, _| 0), Some((60, 0, 5, 5)), by_rect);
}
