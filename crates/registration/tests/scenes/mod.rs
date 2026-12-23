//! Pairs of clouds with a known motion, the same ones that
//! `fixtures/generate_open3d_references.py` gives to Open3D.
//!
//! Source and target are two different samples of one surface, as two scans are.

#![allow(dead_code)]

use cv_core::PointCloud;
use nalgebra::{Matrix4, Point3, Rotation3, Translation3, Vector3};
use std::f64::consts::TAU;

/// Maximum correspondence distance for `count` points, twice their spacing.
pub fn distance(count: usize) -> f32 {
    0.15 * (3000.0 / count as f32).sqrt()
}

/// splitmix64
pub struct Rng(pub u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * (1.0 - a).ln()).sqrt() * (TAU * b).cos()
    }
}

/// A point and its normal on part `kind` of the room.
fn surface(kind: usize, a: f64, b: f64) -> ([f64; 3], [f64; 3]) {
    let turn = TAU * a;
    match kind {
        0 => ([4.0 * a, 3.0 * b, 0.0], [0.0, 0.0, 1.0]), // floor
        1 => ([0.0, 3.0 * a, 2.0 * b], [1.0, 0.0, 0.0]), // wall
        2 => {
            // sphere
            let z = 2.0 * b - 1.0;
            let r = (1.0 - z * z).sqrt();
            let n = [r * turn.cos(), r * turn.sin(), z];
            ([1.2 + 0.5 * n[0], 2.1 + 0.5 * n[1], 0.5 + 0.5 * n[2]], n)
        }
        3 => {
            // cylinder
            let n = [turn.cos(), turn.sin(), 0.0];
            ([3.2 + 0.3 * n[0], 2.2 + 0.3 * n[1], 1.2 * b], n)
        }
        4 => ([2.0 + a, 0.5 + 0.6 * b, 0.8], [0.0, 0.0, 1.0]), // top of the box
        5 => ([2.0 + a, 0.5, 0.8 * b], [0.0, -1.0, 0.0]),      // its front
        _ => ([2.0, 0.5 + 0.6 * a, 0.8 * b], [-1.0, 0.0, 0.0]), // its side
    }
}

/// Fractions of the points on each part.
type Parts = [f64; 7];
const ROOM: Parts = [0.4, 0.2, 0.15, 0.1, 0.05, 0.05, 0.05];
const FLAT: Parts = [0.88, 0.0, 0.04, 0.03, 0.02, 0.02, 0.01];
const SPHERE: Parts = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
const WALLS: Parts = [0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0];
const ALL: (f64, f64) = (-9.0, 9.0);

struct Recipe {
    parts: [Parts; 2],
    x_range: [(f64, f64); 2],
    noise: f64,
    outliers: f64,
    rotation: [f64; 3],
    translation: [f64; 3],
}

fn recipe(name: &str) -> Recipe {
    let near = ([0.2, -0.3, 0.6], [1.0, -0.5, 0.3]);
    let (parts, x_range, noise, outliers, (rotation, translation)) = match name {
        // The whole room in both clouds.
        "full" => ([ROOM; 2], [ALL; 2], 0.0, 0.0, near),
        // Half of each cloud is missing in the other one.
        "partial" => ([ROOM; 2], [(-9.0, 3.0), (1.0, 9.0)], 0.0, 0.0, near),
        "noise" => (
            [ROOM; 2],
            [ALL; 2],
            0.02,
            0.0,
            ([-0.4, 0.3, 0.9], [5.0, 2.0, -3.0]),
        ),
        "outliers" => (
            [ROOM; 2],
            [ALL; 2],
            0.005,
            0.3,
            ([0.2, 0.5, -0.6], [-1.0, 0.5, 2.0]),
        ),
        // Seven of eight points are on the floor.
        "flat" => (
            [FLAT; 2],
            [ALL; 2],
            0.005,
            0.0,
            ([0.1, -0.2, 0.7], [1.0, -0.5, 0.3]),
        ),
        // Turned by 173 degrees and 54 m away.
        "turned" => (
            [ROOM; 2],
            [(-9.0, 3.2), (0.4, 9.0)],
            0.01,
            0.1,
            ([1.9, -1.2, 2.0], [40.0, -30.0, 20.0]),
        ),
        // The two ends of the room, which share nothing. The floors still fit
        // each other.
        "halves" => ([ROOM; 2], [(-9.0, 1.8), (2.2, 9.0)], 0.0, 0.0, near),
        // Two different objects.
        "none" => ([SPHERE, WALLS], [ALL; 2], 0.0, 0.0, near),
        _ => panic!("no scene {name}"),
    };
    Recipe {
        parts,
        x_range,
        noise,
        outliers,
        rotation,
        translation,
    }
}

fn sample(seed: u64, count: usize, recipe: &Recipe, side: usize) -> Vec<([f64; 3], [f64; 3])> {
    let mut rng = Rng(seed);
    let parts = recipe.parts[side];
    let (from, to) = recipe.x_range[side];
    let mut out = Vec::new();
    for _ in 0..count {
        let [mut pick, a, b, stray] = std::array::from_fn(|_| rng.uniform());
        let jitter: [f64; 6] = std::array::from_fn(|_| rng.normal());
        let mut kind = 0;
        while kind < 6 && pick >= parts[kind] {
            pick -= parts[kind];
            kind += 1;
        }
        let (mut p, mut n) = surface(kind, a, b);
        if stray < recipe.outliers {
            p = [4.0 * pick / parts[kind], 3.0 * a, 2.0 * b];
            n = [jitter[3], jitter[4], jitter[5]];
        }
        for i in 0..3 {
            p[i] += recipe.noise * jitter[i];
            n[i] += 3.0 * recipe.noise * jitter[3 + i];
        }
        if (from..=to).contains(&p[0]) {
            out.push((p, n));
        }
    }
    out
}

/// Smooth, and different in every direction.
fn color([x, y, z]: [f64; 3]) -> Point3<f32> {
    Point3::new(
        0.5 + 0.4 * (2.0 * x + y).sin(),
        0.5 + 0.4 * (3.0 * y - z).sin(),
        0.5 + 0.4 * (2.0 * z + x).cos(),
    )
    .cast()
}

pub fn rigid(rotation: [f64; 3], translation: [f64; 3]) -> Matrix4<f64> {
    Translation3::from(Vector3::from(translation)).to_homogeneous()
        * Rotation3::from_scaled_axis(Vector3::from(rotation)).to_homogeneous()
}

/// Source, target and the motion that takes the source onto the target.
pub fn scene(name: &str, count: usize) -> (PointCloud, PointCloud, Matrix4<f64>) {
    let recipe = recipe(name);
    let truth = rigid(recipe.rotation, recipe.translation);
    let cloud = |seed, side, pose: Matrix4<f64>| {
        let samples = sample(seed, count, &recipe, side);
        PointCloud {
            points: samples
                .iter()
                .map(|(p, _)| pose.transform_point(&Point3::from(*p)).cast())
                .collect(),
            normals: Some(
                samples
                    .iter()
                    .map(|(_, n)| pose.transform_vector(&Vector3::from(*n).normalize()).cast())
                    .collect(),
            ),
            colors: Some(samples.iter().map(|(p, _)| color(*p)).collect()),
        }
    };
    (
        cloud(11, 0, Matrix4::identity()),
        cloud(22, 1, truth),
        truth,
    )
}

/// Degrees, and metres at the middle of the scene.
pub fn errors(pose: &Matrix4<f32>, truth: &Matrix4<f64>) -> (f64, f64) {
    errors_at(pose, truth, Point3::new(2.0, 1.5, 0.5))
}

/// Degrees, and metres at the point `middle` of the source.
pub fn errors_at(pose: &Matrix4<f32>, truth: &Matrix4<f64>, middle: Point3<f64>) -> (f64, f64) {
    let pose = pose.cast::<f64>();
    let turn = pose.fixed_view::<3, 3>(0, 0) * truth.fixed_view::<3, 3>(0, 0).transpose();
    let angle = ((turn.trace() - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    let gap = pose.transform_point(&middle) - truth.transform_point(&middle);
    (angle.to_degrees(), gap.norm())
}

/// 400 matched points in a cube of 2 m: source, target and the motion between them.
/// The target is `far` metres away, and a share of `wrong` pairs is matched wrongly.
pub fn matched(wrong: f64, far: f64) -> (Vec<Point3<f32>>, Vec<Point3<f32>>, Matrix4<f64>) {
    let mut rng = Rng(5);
    let truth = rigid([0.5, -1.2, 1.6], [0.6 * far, -0.8 * far, 0.1]);
    let (mut source, mut target) = (Vec::new(), Vec::new());
    for _ in 0..400 {
        let [s, mut t]: [Point3<f64>; 2] = std::array::from_fn(|_| {
            Point3::from(std::array::from_fn::<_, 3, _>(|_| 2.0 * rng.uniform()))
        });
        let noise = Vector3::from(std::array::from_fn::<_, 3, _>(|_| 0.01 * rng.normal()));
        if rng.uniform() >= wrong {
            t = s + noise;
        }
        source.push(s.cast());
        target.push(truth.transform_point(&t).cast());
    }
    (source, target, truth)
}

/// The lines of a file of references, split into words.
pub fn references(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split_whitespace().collect())
}
