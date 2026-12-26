//! KCF and MOSSE on a textured object in front of a textured background.

use cv_core::{CpuTensor, TensorShape};
use cv_video::tracking::{BoundingBox, KcfConfig, KcfTracker, MosseTracker};

const SIZE: (usize, usize) = (320, 240);

struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Smooth noise from `low` to `high`: bilinear between random values `cell` apart.
fn texture(w: usize, h: usize, cell: usize, (low, high): (f32, f32), r: &mut Random) -> Vec<f32> {
    let columns = w / cell + 2;
    let grid: Vec<f32> = (0..columns * (h / cell + 2)).map(|_| r.next()).collect();
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (fx, fy) = ((x % cell) as f32, (y % cell) as f32);
            let (fx, fy) = (fx / cell as f32, fy / cell as f32);
            let g = y / cell * columns + x / cell;
            let top = grid[g] * (1.0 - fx) + grid[g + 1] * fx;
            let below = grid[g + columns] * (1.0 - fx) + grid[g + columns + 1] * fx;
            low + (high - low) * (top * (1.0 - fy) + below * fy)
        })
        .collect()
}

struct Scene {
    background: Vec<f32>,
    object: Vec<f32>,
    side: usize,
    random: Random,
}

impl Scene {
    fn new(side: usize, seed: u64) -> Self {
        let mut random = Random(seed);
        Self {
            background: texture(SIZE.0, SIZE.1, 7, (50.0, 150.0), &mut random),
            object: texture(side, side, 5, (20.0, 240.0), &mut random),
            side,
            random,
        }
    }

    /// The object at `at` if it is there, all brightness times `gain`, with noise.
    fn frame(&mut self, at: Option<(usize, usize)>, gain: f32) -> CpuTensor<f32> {
        let mut data = self.background.clone();
        if let Some((x, y)) = at {
            for (row, object) in self.object.chunks(self.side).enumerate() {
                let start = (y + row) * SIZE.0 + x;
                data[start..start + self.side].copy_from_slice(object);
            }
        }
        for v in &mut data {
            *v = (*v + (self.random.next() - 0.5) * 12.0) * gain;
        }
        CpuTensor::from_vec(data, TensorShape::new(1, SIZE.1, SIZE.0)).unwrap()
    }
}

fn start(scene: &mut Scene, gain: f32) -> KcfTracker {
    let side = scene.side as f64;
    let mut tracker = KcfTracker::new(KcfConfig::default());
    let first = scene.frame(Some((60, 60)), gain);
    tracker.init(&first, BoundingBox::new(60.0, 60.0, side, side));
    tracker
}

/// The largest error of the corner in pixels over ten frames.
fn worst(side: usize, step: (usize, usize), gain: f32, later_gain: f32) -> f64 {
    let mut scene = Scene::new(side, 0x9e37_79b9 + side as u64);
    let mut tracker = start(&mut scene, gain);
    (1..11).fold(0.0, |worst, i| {
        let at = (60 + i * step.0, 60 + i * step.1);
        let Some(found) = tracker.update(&scene.frame(Some(at), later_gain)) else {
            return f64::INFINITY;
        };
        worst
            .max((found.x - at.0 as f64).abs())
            .max((found.y - at.1 as f64).abs())
    })
}

#[test]
fn a_moving_object_is_followed_to_the_pixel() {
    for side in [20, 48, 80] {
        for step in [(1, 0), (3, 2), (8, 5)] {
            assert_eq!(worst(side, step, 1.0, 1.0), 0.0, "{side} {step:?}");
        }
    }
}

#[test]
fn light_and_the_range_of_the_values_do_not_matter() {
    assert_eq!(worst(48, (3, 2), 1.0, 0.6), 0.0, "darker");
    assert_eq!(worst(48, (3, 2), 1.0, 1.3), 0.0, "brighter");
    assert_eq!(worst(48, (3, 2), 1.0 / 255.0, 1.0 / 255.0), 0.0, "0 to 1");
}

#[test]
fn an_object_that_is_gone_is_lost() {
    for side in [20, 48, 80] {
        let mut scene = Scene::new(side, 77);
        let mut tracker = start(&mut scene, 1.0);
        for i in 1..6 {
            let frame = scene.frame(Some((60 + 3 * i, 60 + 2 * i)), 1.0);
            assert!(tracker.update(&frame).is_some());
        }
        let before = tracker.get_position();
        let empty = scene.frame(None, 1.0);
        assert!(
            tracker.update(&empty).is_none(),
            "{side}: {:?}",
            tracker.get_position()
        );
        // The last known place is kept, and the object is found again there.
        assert_eq!(tracker.get_position().x, before.x);
        let back = scene.frame(Some((77, 71)), 1.0);
        let found = tracker.update(&back).expect("the object is back");
        assert_eq!((found.x, found.y), (77.0, 71.0));
        let flat = CpuTensor::from_vec(vec![9.0; SIZE.0 * SIZE.1], empty.shape).unwrap();
        assert!(tracker.update(&flat).is_none(), "{side}: flat image");
    }
}

#[test]
fn mosse_follows_slow_objects_and_reports_lost_ones() {
    for (side, step) in [(20, (1, 1)), (32, (2, 1)), (48, (3, 2)), (80, (4, 3))] {
        for seed in 1..6 {
            let mut scene = Scene::new(side, seed);
            let mut tracker = MosseTracker::new(0.125);
            let first = scene.frame(Some((60, 60)), 1.0);
            tracker.init(
                &first,
                BoundingBox::new(60.0, 60.0, side as f64, side as f64),
            );
            for i in 1..11 {
                let at = (60 + i * step.0, 60 + i * step.1);
                let found = tracker.update(&scene.frame(Some(at), 1.0 + 0.02 * i as f32));
                let found = found.unwrap_or_else(|| panic!("{side} {seed}: lost in frame {i}"));
                let off = (found.x - at.0 as f64)
                    .abs()
                    .max((found.y - at.1 as f64).abs());
                assert!(off <= 1.0, "{side} {seed} frame {i}: off by {off}");
            }
            let empty = scene.frame(None, 1.0);
            assert!(
                tracker.update(&empty).is_none(),
                "{side} {seed}: the object is gone"
            );
        }
    }
}
