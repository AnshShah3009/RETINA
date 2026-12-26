//! Synthetic views of markers.

use cv_core::{LensModel, Pose};
use cv_objdetect::aruco::DetectedMarker;
use cv_objdetect::boards::{MarkerBoard, MountedCamera};
use nalgebra::{Point3, Vector2};

/// Gaussian noise from a fixed seed (xorshift and Box-Muller).
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn pair(&mut self) -> Vector2<f64> {
        let (a, b) = (self.uniform(), self.uniform());
        let angle = std::f64::consts::TAU * b;
        Vector2::new(angle.cos(), angle.sin()) * (-2.0 * a.ln()).sqrt()
    }
}

/// The markers of `board` that the camera of a rig sees, with noise of `sigma`
/// pixels on their corners: those in the image that face the camera at no less
/// than 15 degrees and are at least 12 pixels wide.
pub fn view<L: LensModel>(
    board: &MarkerBoard,
    camera: &MountedCamera<L>,
    rig_from_board: &Pose,
    sigma: f64,
    noise: &mut Noise,
) -> Vec<DetectedMarker> {
    let cam_from_board = camera.cam_from_rig.compose(rig_from_board);
    let k = &camera.intrinsics;
    let mut seen = Vec::new();
    for id in board.ids() {
        let c = board
            .corners(id)
            .unwrap()
            .map(|p| cam_from_board.transform_point(&p));
        let middle = Point3::from((c[0].coords + c[2].coords) / 2.0);
        // Clockwise as seen from the front: the normal points to the viewer.
        let normal = (c[3] - c[0]).cross(&(c[1] - c[0])).normalize();
        let slant = -normal.dot(&middle.coords.normalize());
        if slant < 15f64.to_radians().sin() || c.iter().any(|p| p.z < 0.05) {
            continue;
        }
        let pixels = c.map(|p| {
            let (x, y) = camera.lens.distort(p.x / p.z, p.y / p.z);
            Vector2::new(k.fx * x + k.cx, k.fy * y + k.cy)
        });
        let inside = pixels.iter().all(|p| {
            p.x > 5.0 && p.y > 5.0 && p.x < k.width as f64 - 5.0 && p.y < k.height as f64 - 5.0
        });
        let narrowest = (0..4)
            .map(|i| (pixels[(i + 1) % 4] - pixels[i]).norm())
            .fold(f64::INFINITY, f64::min);
        if inside && narrowest >= 12.0 {
            let corners = pixels.map(|p| {
                let p = p + noise.pair() * sigma;
                (p.x, p.y)
            });
            seen.push(DetectedMarker { id, corners });
        }
    }
    seen
}
