//! USAC's local refinement must never make a hypothesis worse.
//!
//! `estimate_usac` refits every promising model to its inliers and used to
//! take the refit whatever it scored. A least-squares refit minimises squared
//! residuals over the old inlier set, not the scorer's cost, so it can hold
//! fewer inliers than the minimal model it came from, and the better model was
//! then lost. OpenCV's USAC replaces a model
//! only when the locally optimised one has the better score.

use cv_calib3d::usac::{LocalOptimMethod, UsacParams, UsacSampling, estimate_usac, scorers};
use nalgebra::Point2;
use std::cell::RefCell;

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
}

/// Least-squares line `y = m x + b` through the sampled points.
fn fit_line(points: &[Point2<f64>], sample: &[usize]) -> Option<(f64, f64)> {
    let n = sample.len() as f64;
    let (sx, sy) = sample
        .iter()
        .fold((0.0, 0.0), |(x, y), &i| (x + points[i].x, y + points[i].y));
    let (mx, my) = (sx / n, sy / n);
    let (sxx, sxy) = sample.iter().fold((0.0, 0.0), |(a, b), &i| {
        let (dx, dy) = (points[i].x - mx, points[i].y - my);
        (a + dx * dx, b + dx * dy)
    });
    (sxx > 1e-9).then(|| (sxy / sxx, my - sxy / sxx * mx))
}

fn residual(line: &(f64, f64), p: &Point2<f64>) -> f64 {
    (p.y - (line.0 * p.x + line.1)).abs()
}

#[test]
fn the_best_scored_model_is_the_one_returned() {
    let mut lost = 0;
    let mut worst = 0.0f64;
    for seed in 1..=50 {
        let mut r = Lcg(seed);
        // 60 points on y = 0.5 x + 3 with noise as wide as the threshold,
        // and 60 above it.
        let points: Vec<Point2<f64>> = (0..120)
            .map(|i| {
                let x = r.unit() * 50.0;
                if i % 2 == 0 {
                    Point2::new(x, 0.5 * x + 3.0 + (2.0 * r.unit() - 1.0))
                } else {
                    Point2::new(x, 0.5 * x + 3.0 + r.unit() * 10.0)
                }
            })
            .collect();
        let best_seen = RefCell::new(f64::INFINITY);
        let scorer = |m: &(f64, f64), p: &[Point2<f64>]| {
            let out = scorers::score_ransac(m, p, 1.0, residual);
            let best = best_seen.borrow().min(out.1);
            *best_seen.borrow_mut() = best;
            out
        };
        let params = UsacParams {
            max_iterations: 300,
            sampling: UsacSampling::Uniform,
            local_optim: LocalOptimMethod::InnerLo,
            ..UsacParams::default()
        };
        let res = estimate_usac(&points, &params, &fit_line, &scorer, 2).unwrap();
        let best = best_seen.into_inner();
        assert_eq!(
            scorers::score_ransac(&res.model, &points, 1.0, residual).1,
            res.score
        );
        if res.score > best {
            lost += 1;
            worst = worst.max(res.score - best);
        }
    }
    assert_eq!(
        lost, 0,
        "{lost}/50 runs returned a model worse than one they had scored (by up to {worst} inliers)"
    );
}
