//! Boards seen through strong lenses, which bend the rows by a good part of a square.

use cv_calib3d::find_chessboard_corners;
use image::{GrayImage, Luma};
use nalgebra::{Matrix3, Point2, Rotation3, Vector2, Vector3};

const CENTRE: Vector2<f64> = Vector2::new(320.0, 240.0);

#[derive(Clone, Copy, Debug)]
enum Lens {
    /// Radius in the image = focal length * angle to the axis.
    Fisheye { focal: f64 },
    /// Radius in the image = focal length * (r + k1 r^3), with r = tangent of that angle.
    Barrel { focal: f64, k1: f64 },
}

impl Lens {
    fn project(self, p: Vector3<f64>) -> Vector2<f64> {
        let r = p.xy().norm().max(1e-12);
        let radius = match self {
            Lens::Fisheye { focal } => focal * r.atan2(p.z),
            Lens::Barrel { focal, k1 } => {
                let r = r / p.z;
                focal * (r + k1 * r.powi(3))
            }
        };
        CENTRE + p.xy() * (radius / r)
    }

    /// `None` where the lens shows nothing.
    fn ray(self, pixel: Vector2<f64>) -> Option<Vector3<f64>> {
        let off = pixel - CENTRE;
        let radius = off.norm().max(1e-12);
        let angle = match self {
            Lens::Fisheye { focal } => radius / focal,
            Lens::Barrel { focal, k1 } => {
                // Between the axis and the largest radius the polynomial grows steadily.
                let (mut low, mut high) = (0.0, (-1.0 / (3.0 * k1)).sqrt());
                if high + k1 * high.powi(3) < radius / focal {
                    return None;
                }
                for _ in 0..40 {
                    let r: f64 = (low + high) / 2.0;
                    if r + k1 * r.powi(3) < radius / focal {
                        low = r;
                    } else {
                        high = r;
                    }
                }
                low.atan()
            }
        };
        let side = off * (angle.sin() / radius);
        Some(Vector3::new(side.x, side.y, angle.cos()))
    }
}

/// A board of unit squares at `rotation`, with its centre at `at`, and its inner corners.
fn photo(
    lens: Lens,
    (cols, rows): (usize, usize),
    rotation: Vector3<f64>,
    at: Vector3<f64>,
) -> (GrayImage, Vec<Point2<f64>>) {
    let rotation: Matrix3<f64> = Rotation3::new(rotation).into_inner();
    let first = Vector3::new(cols as f64 - 1.0, rows as f64 - 1.0, 0.0) / 2.0;
    let value = |pixel: Vector2<f64>| {
        let Some(ray) = lens.ray(pixel) else {
            return 220.0;
        };
        let normal = rotation.column(2);
        let depth = at.dot(&normal) / ray.dot(&normal);
        let p = rotation.tr_mul(&(ray * depth - at)) + first;
        let (u, v) = ((p.x + 1.0).floor(), (p.y + 1.0).floor());
        let inside = (0.0..=cols as f64).contains(&u) && (0.0..=rows as f64).contains(&v);
        if depth > 0.0 && inside && (u + v) % 2.0 == 0.0 {
            30.0
        } else {
            220.0
        }
    };
    let image = GrayImage::from_fn(640, 480, |x, y| {
        let at = |v: u32, i: u32| f64::from(v) + (f64::from(i) + 0.5) / 4.0 - 0.5;
        let samples = (0..16).map(|i| value(Vector2::new(at(x, i % 4), at(y, i / 4))));
        Luma([(samples.sum::<f64>() / 16.0 + 0.5) as u8])
    });
    let corners = (0..rows * cols).map(|i| {
        let corner = Vector3::new((i % cols) as f64, (i / cols) as f64, 0.0);
        lens.project(rotation * (corner - first) + at).into()
    });
    (image, corners.collect())
}

/// `cv2.findChessboardCorners` (5.1) with `cornerSubPix` finds these boards within 1 px, too.
#[test]
fn the_bend_of_a_strong_lens_is_not_taken_for_an_error() {
    let fisheye = Lens::Fisheye { focal: 300.0 };
    let long = Lens::Barrel {
        focal: 500.0,
        k1: -0.4,
    };
    let short = Lens::Barrel {
        focal: 350.0,
        k1: -0.3,
    };
    for (number, lens, pattern, rotation, at) in [
        (
            3,
            fisheye,
            (5, 4),
            [0.619, -0.0308, -0.6978],
            [-0.1004, 2.2586, 3.7718],
        ),
        (
            15,
            fisheye,
            (9, 6),
            [0.2646, -0.1502, 0.0642],
            [1.319, 0.6592, 5.9419],
        ),
        (
            25,
            long,
            (7, 6),
            [-0.2006, 0.7219, 0.3364],
            [1.9477, 0.0584, 10.4062],
        ),
        (
            40,
            long,
            (7, 6),
            [-0.4969, -0.5901, -0.3748],
            [0.7532, -2.4576, 10.2126],
        ),
        (
            82,
            long,
            (4, 3),
            [-0.6652, -0.1618, -0.0973],
            [0.7968, -0.277, 5.5513],
        ),
        (
            138,
            fisheye,
            (5, 4),
            [0.709, 0.1098, -0.0723],
            [1.2468, -0.2407, 3.9039],
        ),
        (
            167,
            short,
            (9, 6),
            [-0.2765, -0.0573, 0.2879],
            [3.8506, -2.8014, 10.62],
        ),
        (
            236,
            short,
            (7, 6),
            [-0.4593, -0.3244, -0.4581],
            [0.4219, -3.2966, 8.8618],
        ),
    ] {
        let (image, truth) = photo(lens, pattern, Vector3::from(rotation), Vector3::from(at));
        let found = find_chessboard_corners(&image, pattern)
            .unwrap_or_else(|error| panic!("board {number}: {error}"));
        for corner in &found {
            // Not by index, as a square pattern has four orders.
            let error = truth
                .iter()
                .map(|t| (t - corner).norm())
                .fold(f64::MAX, f64::min);
            assert!(error < 0.5, "board {number}: {error} px at {corner}");
        }
    }
}
