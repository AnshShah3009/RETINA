//! `find_chessboard_corners` on what photos have and clean renders do not: other things in
//! the picture that look like board corners, a lens that bends the board, uneven light,
//! blur, noise and a high resolution.
//!
//! The detector used to take the convex hull of everything that looked like an inner corner
//! for the outline of the board. One such point elsewhere made it fail: it found the board in
//! none of OpenCV's 13 sample photos `left01.jpg` to `left14.jpg`.

use cv_calib3d::find_chessboard_corners;
use cv_core::{CameraIntrinsics, Distortion, Pose};
use image::{GrayImage, Luma};
use nalgebra::{Point2, Point3, Rotation3, Vector3};

const PATTERN: (usize, usize) = (9, 6);

struct Scene {
    camera: CameraIntrinsics,
    lens: Distortion,
    turn: [f64; 3],
    /// Position of the middle of the board, whose squares have side 1.
    middle: [f64; 3],
    clutter: bool,
    /// Another board with much larger squares behind this one.
    backdrop: bool,
    /// Brightness of the right edge relative to the left one.
    light: f64,
    noise: f64,
    blur: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            camera: CameraIntrinsics::new(530.0, 530.0, 320.0, 240.0, 640, 480),
            lens: Distortion::none(),
            turn: [0.3, -0.2, 0.1],
            middle: [0.0, 0.0, 17.0],
            clutter: false,
            backdrop: false,
            light: 1.0,
            noise: 0.0,
            blur: 0.0,
        }
    }
}

impl Scene {
    fn pose(&self) -> Pose {
        let rotation = Rotation3::from_scaled_axis(Vector3::from(self.turn)).into_inner();
        let middle = Vector3::new(4.0, 2.5, 0.0);
        Pose::new(rotation, Vector3::from(self.middle) - rotation * middle)
    }

    fn corners(&self) -> Vec<Point2<f64>> {
        let board = cv_calib3d::generate_chessboard_object_points(PATTERN, 1.0);
        cv_calib3d::project_points_with_distortion(&board, &self.camera, &self.pose(), &self.lens)
            .unwrap()
    }

    fn render(&self) -> GrayImage {
        let k = &self.camera;
        let pose = self.pose();
        let back = pose.rotation_matrix().transpose();
        let centre = Point3::from(-(back * pose.translation));
        let colour = |x: f64, y: f64| {
            // What the lens puts at (x, y).
            let (u, v) = self.lens.remove((x - k.cx) / k.fx, (y - k.cy) / k.fy);
            let ray = back * Vector3::new(u, v, 1.0);
            let p = centre - ray * (centre.z / ray.z);
            // The origin is an inner corner; the board has one more square on each side.
            let (sx, sy) = (p.x.floor() as i64 + 1, p.y.floor() as i64 + 1);
            let (w, h) = (PATTERN.0 as i64 + 1, PATTERN.1 as i64 + 1);
            if (0..w).contains(&sx) && (0..h).contains(&sy) {
                return if (sx + sy) % 2 == 0 { 25.0 } else { 225.0 };
            }
            if (-1..=w).contains(&sx) && (-1..=h).contains(&sy) {
                return 225.0;
            }
            if self.clutter {
                // Two smaller boards, a striped shirt and a grid of keys.
                let (x, y) = (x / f64::from(k.width), y / f64::from(k.height));
                let squares = |n: f64| ((x * n).floor() + (y * n).floor()) as i64 % 2 == 0;
                if x < 0.14 && (0.1..0.24).contains(&y) {
                    return if squares(50.0) { 20.0 } else { 235.0 };
                }
                if x > 0.9 && y > 0.75 {
                    return if squares(40.0) { 20.0 } else { 235.0 };
                }
                if y > 0.95 {
                    return if (x * 60.0) as i64 % 2 == 0 {
                        60.0
                    } else {
                        200.0
                    };
                }
                if x < 0.12 && y > 0.8 {
                    let key = (x * 50.0).fract() < 0.7 && (y * 40.0).fract() < 0.7;
                    return if key { 210.0 } else { 40.0 };
                }
            }
            if self.backdrop {
                let (x, y) = (x + 0.1 * y, y - 0.1 * x);
                let square = (x / 58.0).floor() + (y / 58.0).floor();
                return if square as i64 % 2 == 0 { 30.0 } else { 210.0 };
            }
            110.0
        };
        let mut seed = 1u64;
        let mut random = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        let mut image = GrayImage::new(k.width, k.height);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            let (px, py) = (f64::from(x), f64::from(y));
            let mut sum = 0.0;
            for i in 0..9 {
                let (dx, dy) = ((i % 3) as f64 - 1.0, (i / 3) as f64 - 1.0);
                sum += colour(px + dx / 3.0, py + dy / 3.0);
            }
            let light = 1.0 + (self.light - 1.0) * px / f64::from(k.width);
            let noise: f64 = (0..4).map(|_| random()).sum::<f64>() * self.noise * 1.7;
            *pixel = Luma([(sum / 9.0 * light + noise).round().clamp(0.0, 255.0) as u8]);
        }
        if self.blur > 0.0 {
            image = image::imageops::blur(&image, self.blur);
        }
        image
    }

    /// The largest distance of a corner from the true one, in the true order.
    #[track_caller]
    fn check(&self, tolerance: f64) {
        let found = find_chessboard_corners(&self.render(), PATTERN).unwrap();
        let true_corners = self.corners();
        assert_eq!(found.len(), true_corners.len());
        let distances = found.iter().zip(&true_corners).map(|(a, b)| (a - b).norm());
        let worst = distances.fold(0.0, f64::max);
        assert!(worst < tolerance, "a corner is {worst:.2} px off");
    }
}

#[test]
fn other_things_that_look_like_boards_do_not_matter() {
    for turn in [[0.3, -0.2, 0.1], [-0.4, 0.3, -0.3], [0.1, 0.5, 3.0]] {
        Scene {
            clutter: true,
            turn,
            ..Scene::default()
        }
        .check(0.3);
    }
}

#[test]
fn a_board_in_front_of_a_larger_one() {
    // At some of these places edges of the two boards meet.
    for i in 0..12 {
        let shift = f64::from(i);
        Scene {
            backdrop: true,
            turn: [0.3, -0.2, 0.05 * shift],
            middle: [0.35 * shift - 2.0, 0.2 * shift - 1.0, 24.0],
            ..Scene::default()
        }
        .check(0.4);
    }
}

#[test]
fn a_lens_may_bend_the_board() {
    // Straight lines of the board are up to 14 pixels from straight here.
    Scene {
        lens: Distortion::new(-0.4, 0.15, 0.0, 0.0, 0.0),
        middle: [-1.5, 0.5, 11.0],
        ..Scene::default()
    }
    .check(0.4);
}

#[test]
fn a_steep_view() {
    Scene {
        turn: [0.1, 1.0, 0.1],
        clutter: true,
        ..Scene::default()
    }
    .check(0.4);
}

#[test]
fn uneven_light_blur_and_noise() {
    Scene {
        light: 0.25,
        blur: 1.2,
        noise: 6.0,
        clutter: true,
        ..Scene::default()
    }
    .check(0.6);
}

#[test]
fn small_squares() {
    // About 11 pixels.
    Scene {
        middle: [3.0, 2.0, 45.0],
        clutter: true,
        ..Scene::default()
    }
    .check(0.4);
}

#[test]
fn a_blurred_photo_of_many_pixels() {
    // Edges as soft as those of a real 12-megapixel photo, 190 pixels per square.
    Scene {
        camera: CameraIntrinsics::new(3300.0, 3300.0, 2000.0, 1500.0, 4000, 3000),
        blur: 4.0,
        noise: 6.0,
        clutter: true,
        ..Scene::default()
    }
    .check(0.6);
}

#[test]
fn a_board_with_a_hidden_corner_is_not_found() {
    let scene = Scene::default();
    let mut image = scene.render();
    let hidden = scene.corners()[22];
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        if (f64::from(x) - hidden.x).hypot(f64::from(y) - hidden.y) < 14.0 {
            pixel.0 = [150];
        }
    }
    assert!(find_chessboard_corners(&image, PATTERN).is_err());
}

#[test]
fn part_of_a_larger_board_is_not_a_smaller_one() {
    // As in OpenCV: which 8 x 6 of its corners would it be?
    let image = Scene::default().render();
    assert!(find_chessboard_corners(&image, (8, 6)).is_err());
    assert!(find_chessboard_corners(&image, (9, 5)).is_err());
    // Rows and columns can be told apart.
    assert_eq!(find_chessboard_corners(&image, (6, 9)).unwrap().len(), 54);
}
