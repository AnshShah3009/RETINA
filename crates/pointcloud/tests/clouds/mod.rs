//! Sampled surfaces shared by the tests, the same in Python and Rust.
#![allow(dead_code)] // Each test file uses some of it.

use nalgebra::{Point3, Vector3};

pub struct SplitMix(pub u64);

impl SplitMix {
    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 * 2f64.powi(-53)
    }
}

pub type Cloud = (Vec<Point3<f32>>, Vec<Vector3<f32>>);

/// Points on the faces of `[-1, 1]^3` with their outward normals.
pub fn cube(n: usize, seed: u64) -> Cloud {
    let mut r = SplitMix(seed);
    (0..n)
        .map(|_| {
            let face = (r.unit() * 6.0) as usize;
            let a = 2.0 * r.unit() - 1.0;
            let b = 2.0 * r.unit() - 1.0;
            let side = if face.is_multiple_of(2) { 1.0 } else { -1.0 };
            let axis = face / 2;
            let (mut p, mut q) = (Point3::origin(), Vector3::zeros());
            p[axis] = side as f32;
            p[(axis + 1) % 3] = a as f32;
            p[(axis + 2) % 3] = b as f32;
            q[axis] = side as f32;
            (p, q)
        })
        .unzip()
}

/// Points on a torus around `z` (radii 1 and 0.35) with their outward normals.
pub fn torus(n: usize, seed: u64) -> Cloud {
    let mut r = SplitMix(seed);
    (0..n)
        .map(|_| {
            let u = std::f64::consts::TAU * r.unit();
            let v = std::f64::consts::TAU * r.unit();
            let ring = 1.0 + 0.35 * v.cos();
            (
                Point3::new(
                    (ring * u.cos()) as f32,
                    (ring * u.sin()) as f32,
                    (0.35 * v.sin()) as f32,
                ),
                Vector3::new(
                    (v.cos() * u.cos()) as f32,
                    (v.cos() * u.sin()) as f32,
                    v.sin() as f32,
                ),
            )
        })
        .unzip()
}
