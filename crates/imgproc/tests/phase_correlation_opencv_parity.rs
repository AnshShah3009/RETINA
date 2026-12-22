//! `phase_correlate` and `hanning_window` against `cv2.phaseCorrelate` and
//! `cv2.createHanningWindow`.
//!
//! The values come from OpenCV 5.1 through `fixtures/generate_phase.py`.

use cv_imgproc::{hanning_window, phase_correlate};

/// A picture of noise, and the same moved by `(dx + 1/4, dy)`.
fn scene(w: usize, h: usize, dx: i32, dy: i32) -> (Vec<f32>, Vec<f32>) {
    const SIZE: usize = 160;
    let mut x = 1u32;
    let big: Vec<f32> = (0..SIZE * SIZE)
        .map(|_| {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            (x >> 24) as f32
        })
        .collect();
    let at = |x: i32, y: i32| big[(y + 40) as usize * SIZE + (x + 40) as usize];
    let pixels = || (0..h as i32).flat_map(move |y| (0..w as i32).map(move |x| (x, y)));
    let first = pixels().map(|(x, y)| at(x, y)).collect();
    let second = pixels()
        .map(|(x, y)| at(x - dx, y - dy) * 0.75 + at(x - dx - 1, y - dy) * 0.25)
        .collect();
    (first, second)
}

/// `dx`, `dy` and the response.
type Shift = Option<[f64; 3]>;

/// Width, height, shift in x and in y; the result without a window and with
/// one.
#[rustfmt::skip]
const CASES: [(usize, usize, i32, i32, Shift, Shift); 8] = [
    (64, 48, 5, -3, Some([5.381137, -2.930809, 0.7582055]), Some([5.307217, -2.926333, 0.7420814])),
    (65, 37, -4, 6, Some([-3.118845, 6.022487, 0.4533895]), Some([-3.765817, 5.866548, 0.5965771])),
    (45, 27, 3, 2, Some([3.119795, 2.284531, 0.7215849]), Some([3.179304, 1.750219, 0.7531695])),
    (75, 81, 0, 0, Some([0.2117471, 0.0003090407, 1.00819]), Some([0.2137243, 0.005723778, 1.00635])),
    (90, 50, -30, 20, Some([-29.44901, 20.23565, 0.2857013]), Some([-28.90046, 20.3097, 0.1229342])),
    (61, 1, 4, 0, Some([2.996501, 0.0, 0.5398954]), None),
    (2, 2, 0, 0, Some([0.0, 0.0, 1.0]), Some([1.0, 1.0, 0.0])),
    (1, 1, 0, 0, Some([0.0, 0.0, 1.0]), None),
];

#[test]
fn shifts_match_opencv() {
    for (w, h, dx, dy, plain, windowed) in CASES {
        let (first, second) = scene(w, h, dx, dy);
        let window = hanning_window(w, h).ok();
        for (window, want) in [(None, plain), (window.as_deref(), windowed)] {
            let Some(want) = want else { continue };
            let got = phase_correlate(&first, &second, w, h, window).unwrap();
            for (got, want) in [got.dx, got.dy, got.response].iter().zip(want) {
                assert!((got - want).abs() < 1e-4, "{w}x{h}: {got} vs {want}");
            }
        }
    }
}

/// A picture that repeats is found at its shift exactly, for every shift that
/// is less than half of it, in either direction, or in one that is all it has.
#[test]
fn circular_shifts_are_exact() {
    for (w, h) in [(16, 9), (15, 8), (1, 32), (1, 27), (30, 1), (2, 3)] {
        let (first, _) = scene(w, h, 0, 0);
        for dy in 0..h {
            for dx in 0..w {
                let second: Vec<f32> = (0..w * h)
                    .map(|i| first[(i / w + h - dy) % h * w + (i % w + w - dx) % w])
                    .collect();
                // Seen from the middle, and off the edges that cut the peak.
                let signed = |d: usize, n: usize| (d + n / 2) as i32 % n as i32 - n as i32 / 2;
                let got = phase_correlate(&first, &second, w, h, None).unwrap();
                let shift = (signed(dx, w), signed(dy, h));
                let edge = |d: i32, n: usize| n > 1 && d.unsigned_abs() as usize >= n / 2;
                if edge(shift.0, w) || edge(shift.1, h) {
                    continue;
                }
                assert!(
                    (got.dx - f64::from(shift.0)).abs() < 1e-3,
                    "{w}x{h} {shift:?}: {got:?}"
                );
                assert!(
                    (got.dy - f64::from(shift.1)).abs() < 1e-3,
                    "{w}x{h} {shift:?}: {got:?}"
                );
                assert!(
                    (got.response - 1.0).abs() < 1e-3,
                    "{w}x{h} {shift:?}: {got:?}"
                );
            }
        }
    }
}

#[test]
fn hann_window_matches_opencv() {
    #[rustfmt::skip]
    let want = [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.612_372_46, 0.866_025_4, 0.612_372_46, 0.0,
        0.0, 0.612_372_46, 0.866_025_4, 0.612_372_46, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let window = hanning_window(5, 4).unwrap();
    assert_eq!(window.len(), want.len());
    for (got, want) in window.iter().zip(want) {
        assert!((got - want).abs() < 1e-7, "{window:?}");
    }
    assert!(hanning_window(1, 4).is_err());
    assert!(hanning_window(4, 0).is_err());
}

#[test]
fn unusable_images() {
    let dark = [0.0f32; 64];
    let shift = phase_correlate(&dark, &dark, 8, 8, None).unwrap();
    assert_eq!(shift.response, 0.0);
    for bad in [f32::NAN, f32::INFINITY] {
        let mut broken = dark;
        broken[9] = bad;
        assert!(phase_correlate(&broken, &dark, 8, 8, None).is_err());
        assert!(phase_correlate(&dark, &broken, 8, 8, None).is_err());
    }
    assert!(phase_correlate(&[], &[], 0, 0, None).is_err());
    assert!(phase_correlate(&dark, &dark[1..], 8, 8, None).is_err());
    assert!(phase_correlate(&dark, &dark, 8, 7, None).is_err());
    assert!(phase_correlate(&dark, &dark, 8, 8, Some(&dark[1..])).is_err());
    assert!(phase_correlate(&dark, &dark, usize::MAX, 2, None).is_err());
}

/// Median time for noise. Run with `cargo test -p cv-imgproc --test
/// phase_correlation_opencv_parity -- --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn time_phase_correlation() {
    for (w, h) in [(640, 480), (1920, 1080)] {
        let mut x = 1u32;
        let image: Vec<f32> = (0..w * h)
            .map(|_| {
                x = x.wrapping_mul(1103515245).wrapping_add(12345);
                (x >> 24) as f32
            })
            .collect();
        let mut other = image.clone();
        other.rotate_right(3);
        let window = hanning_window(w, h).unwrap();
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
            let mut times: Vec<f64> = pool.unwrap().install(|| {
                (0..11)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        phase_correlate(&image, &other, w, h, Some(&window)).unwrap();
                        start.elapsed().as_secs_f64() * 1e3
                    })
                    .collect()
            });
            times.sort_by(f64::total_cmp);
            println!(
                "{threads}T {w}x{h}: {:.1} ms, best {:.1}",
                times[5], times[0]
            );
        }
    }
}
