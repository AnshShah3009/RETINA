//! The nonlinear scale space: images diffused ever further, and what the
//! detector and the descriptor need of each.

use super::{AkazeParams, DiffusivityType};
use rayon::prelude::*;

/// Blur of the first level, in pixels.
const BASE_SIGMA: f64 = 1.6;
/// Radius of the derivative filters as a multiple of the level's blur.
pub(super) const DERIVATIVE_FACTOR: f64 = 1.5;
/// Half the side of the area a descriptor covers, as a multiple of the
/// derivative radius.
const DESCRIPTOR_REACH: f64 = 10.0 * std::f64::consts::SQRT_2;

/// A single-channel image, row-major.
#[derive(Clone)]
pub(super) struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Plane {
    /// The image whose row `y` is what `f(y, scratch, row)` leaves in `row`,
    /// which starts as zeros. `scratch` is a buffer to reuse between rows.
    fn from_rows(
        width: usize,
        height: usize,
        f: impl Fn(usize, &mut Vec<f32>, &mut [f32]) + Sync,
    ) -> Self {
        let mut data = vec![0.0; width * height];
        data.par_chunks_mut(width.max(1))
            .enumerate()
            .for_each_init(Vec::new, |scratch, (y, row)| f(y, scratch, row));
        Self {
            width,
            height,
            data,
        }
    }

    pub fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.width..][..self.width]
    }
}

/// One image of the scale space.
pub(super) struct Level {
    /// The diffused image.
    pub image: Plane,
    /// Its derivatives.
    pub lx: Plane,
    pub ly: Plane,
    /// Determinant of the Hessian, normalised for scale: the detector response.
    pub response: Plane,
    /// Blur in pixels of the input image.
    pub sigma: f64,
    /// The level is shrunk by `2^octave`.
    pub octave: usize,
    /// Radius of the derivative filters in pixels of the level, which is also
    /// the unit in which a feature found here is described.
    pub radius: usize,
    /// Distance from the edge within which no feature can be described.
    pub border: usize,
}

/// The scale space of an image with values from 0 to 1.
pub(super) fn build(image: &Plane, params: &AkazeParams) -> Vec<Level> {
    if image.data.is_empty() || params.n_octaves == 0 || params.n_sublevels == 0 {
        return Vec::new();
    }
    let sigma = |octave: usize, sublevel: usize| {
        BASE_SIGMA * (octave as f64 + sublevel as f64 / params.n_sublevels as f64).exp2()
    };

    // Per level the diffused image and the smoothed one the derivatives are
    // taken from.
    let first = blur(image, BASE_SIGMA, 9);
    let mut stack = vec![(0, sigma(0, 0), first.clone(), first)];
    let mut contrast = contrast(&blur(image, 1.0, 5));
    for octave in 0..params.n_octaves {
        let (width, height) = (image.width >> octave, image.height >> octave);
        if octave > 0 && (width < 80 || height < 40) {
            break;
        }
        for sublevel in 0..params.n_sublevels {
            if (octave, sublevel) == (0, 0) {
                continue;
            }
            let (_, before, last, _) = &stack[stack.len() - 1];
            let mut diffused = if sublevel == 0 {
                contrast *= 0.75;
                shrink(last, width, height)
            } else {
                last.clone()
            };
            let smooth = blur(&diffused, 1.0, 5);
            let (lx, ly) = derivatives(&smooth, 1);
            let flow = conductivity(&lx, &ly, contrast, params.diffusivity);

            let sigma = sigma(octave, sublevel);
            // In pixels of the level, each of which covers 4^octave of the image.
            // OpenCV leaves out the division and blurs the coarse levels more
            // than their sigma says.
            let time = (sigma * sigma - before * before) / 2.0 / (1u64 << (2 * octave)) as f64;
            for step in fed_steps(time) {
                diffused = diffuse(&diffused, &flow, step);
            }
            stack.push((octave, sigma, diffused, smooth));
        }
    }

    stack
        .into_par_iter()
        .map(|(octave, sigma, image, smooth)| {
            let radius = sigma * DERIVATIVE_FACTOR / (1u64 << octave) as f64;
            let radius = radius.round_ties_even() as usize;
            let (lx, ly) = derivatives(&smooth, radius);
            let response = hessian_determinant(&lx, &ly, radius);
            Level {
                image,
                lx,
                ly,
                response,
                sigma,
                octave,
                radius,
                border: (DESCRIPTOR_REACH * radius as f64).round() as usize + 1,
            }
        })
        .collect()
}

/// Gaussian blur with a kernel of `side` taps, replicating the border.
fn blur(src: &Plane, sigma: f64, side: usize) -> Plane {
    let half = side / 2;
    let kernel = cv_imgproc::convolve::gaussian_kernel_1d(sigma as f32, side);
    Plane::from_rows(src.width, src.height, |y, padded, out| {
        padded.clear();
        padded.resize(src.width + 2 * half, 0.0);
        for (i, &k) in kernel.iter().enumerate() {
            let row = src.row((y + i).saturating_sub(half).min(src.height - 1));
            for (p, &v) in padded[half..].iter_mut().zip(row) {
                *p += k * v;
            }
        }
        let (left, right) = (padded[half], padded[half + src.width - 1]);
        padded[..half].fill(left);
        padded[half + src.width..].fill(right);
        for (i, &k) in kernel.iter().enumerate() {
            for (o, &p) in out.iter_mut().zip(&padded[i..]) {
                *o += k * p;
            }
        }
    })
}

/// `i` mirrored into `0..n`, without repeating the pixels at the ends.
fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let i = i.rem_euclid(period);
    i.min(period - i) as usize
}

/// `row` with `pad` mirrored pixels on both sides.
fn mirrored(out: &mut Vec<f32>, row: impl ExactSizeIterator<Item = f32>, pad: usize) {
    let n = row.len();
    out.clear();
    out.resize(pad, 0.0);
    out.extend(row);
    out.resize(n + 2 * pad, 0.0);
    for i in 0..pad {
        out[i] = out[pad + reflect(i as isize - pad as isize, n)];
        out[pad + n + i] = out[pad + reflect((n + i) as isize, n)];
    }
}

/// The derivatives in x and y by Scharr's filter stretched to `radius`: the
/// difference of two pixels `2 * radius` apart, averaged over three such pairs
/// `radius` apart.
fn derivatives(src: &Plane, radius: usize) -> (Plane, Plane) {
    let (width, height) = (src.width, src.height);
    let side = 1.0 / (2.0 * radius as f32 * (10.0 / 3.0 + 2.0));
    let middle = 10.0 / 3.0 * side;
    let rows = |y: usize| {
        let above = src.row(reflect(y as isize - radius as isize, height));
        let below = src.row(reflect((y + radius) as isize, height));
        (above, src.row(y), below)
    };
    let lx = Plane::from_rows(width, height, |y, padded, out| {
        let (above, here, below) = rows(y);
        let mean = above.iter().zip(here).zip(below);
        mirrored(
            padded,
            mean.map(|((a, h), b)| side * (a + b) + middle * h),
            radius,
        );
        let ends = padded.iter().zip(&padded[2 * radius..]);
        for (o, (left, right)) in out.iter_mut().zip(ends) {
            *o = right - left;
        }
    });
    let ly = Plane::from_rows(width, height, |y, padded, out| {
        let (above, _, below) = rows(y);
        mirrored(padded, above.iter().zip(below).map(|(a, b)| b - a), radius);
        let sides = padded.iter().zip(&padded[2 * radius..]);
        for ((o, (l, r)), m) in out.iter_mut().zip(sides).zip(&padded[radius..]) {
            *o = side * (l + r) + middle * m;
        }
    });
    (lx, ly)
}

/// `(lxx lyy - lxy^2) radius^4`. The factor makes the responses of features of
/// different size comparable; without it one threshold empties the coarse levels.
fn hessian_determinant(lx: &Plane, ly: &Plane, radius: usize) -> Plane {
    let (lxx, lxy) = derivatives(lx, radius);
    let (_, lyy) = derivatives(ly, radius);
    let scale = (radius as f32).powi(4);
    Plane::from_rows(lx.width, lx.height, |y, _, out| {
        let second = lxx.row(y).iter().zip(lyy.row(y)).zip(lxy.row(y));
        for (o, ((xx, yy), xy)) in out.iter_mut().zip(second) {
            *o = (xx * yy - xy * xy) * scale;
        }
    })
}

/// The gradient magnitude that separates noise from edges: the 70th percentile
/// of those that are not zero, from a histogram.
fn contrast(smooth: &Plane) -> f32 {
    const BINS: usize = 300;
    const FALLBACK: f32 = 0.03;
    let (width, height) = (smooth.width, smooth.height);
    if width < 3 || height < 3 {
        return FALLBACK;
    }
    let (lx, ly) = derivatives(smooth, 1);
    let magnitudes = Plane::from_rows(width, height, |y, _, out| {
        for (o, (x, y)) in out.iter_mut().zip(lx.row(y).iter().zip(ly.row(y))) {
            *o = (x * x + y * y).sqrt();
        }
    });
    let inner = || (1..height - 1).flat_map(|y| &magnitudes.row(y)[1..width - 1]);
    let largest = inner().copied().fold(0.0, f32::max);
    if largest == 0.0 {
        return FALLBACK;
    }
    let mut histogram = [0usize; BINS];
    let scale = (BINS - 1) as f32 / largest;
    for m in inner() {
        histogram[((m * scale) as usize).min(BINS - 1)] += 1;
    }
    let nonzero: usize = histogram[1..].iter().sum();
    let wanted = (nonzero as f32 * 0.7) as usize;
    let mut counted = 0;
    for (bin, count) in histogram.iter().enumerate().skip(1) {
        if counted >= wanted {
            return largest * bin as f32 / BINS as f32;
        }
        counted += count;
    }
    FALLBACK
}

/// How freely grey values spread at each pixel, from 1 down to 0 at an edge.
fn conductivity(lx: &Plane, ly: &Plane, contrast: f32, kind: DiffusivityType) -> Plane {
    let scale = 1.0 / (contrast * contrast);
    let fill = |f: &(dyn Fn(f32) -> f32 + Sync)| {
        Plane::from_rows(lx.width, lx.height, |y, _, out| {
            for (o, (x, y)) in out.iter_mut().zip(lx.row(y).iter().zip(ly.row(y))) {
                *o = f((x * x + y * y) * scale);
            }
        })
    };
    match kind {
        DiffusivityType::PeronaMalik1 => fill(&|g| (-g).exp()),
        // The default, written out so that it compiles to vector instructions.
        DiffusivityType::PeronaMalik2 => Plane::from_rows(lx.width, lx.height, |y, _, out| {
            for (o, (x, y)) in out.iter_mut().zip(lx.row(y).iter().zip(ly.row(y))) {
                *o = 1.0 / (1.0 + (x * x + y * y) * scale);
            }
        }),
        DiffusivityType::Weickert => fill(&|g| 1.0 - (-3.315 / g.powi(4)).exp()),
        DiffusivityType::Charbonnier => fill(&|g| 1.0 / (1.0 + g).sqrt()),
    }
}

/// One explicit diffusion step of length `time`.
fn diffuse(image: &Plane, flow: &Plane, time: f32) -> Plane {
    let (width, height) = (image.width, image.height);
    Plane::from_rows(width, height, |y, _, out| {
        let (up, down) = (y.saturating_sub(1), (y + 1).min(height - 1));
        let (l, l_up, l_down) = (image.row(y), image.row(up), image.row(down));
        let (c, c_up, c_down) = (flow.row(y), flow.row(up), flow.row(down));
        for x in 0..width {
            out[x] = (c[x] + c_down[x]) * (l_down[x] - l[x]) + (c[x] + c_up[x]) * (l_up[x] - l[x]);
        }
        // What flows between a pixel and the one to its right.
        let across = |x: usize| (c[x] + c[x + 1]) * (l[x + 1] - l[x]);
        if width > 1 {
            out[0] += across(0);
            out[width - 1] -= across(width - 2);
            for (left, o) in out[1..width - 1].iter_mut().enumerate() {
                *o += across(left + 1) - across(left);
            }
        }
        for (o, l) in out.iter_mut().zip(l) {
            *o = l + 0.5 * time * *o;
        }
    })
}

/// `src` at about half its size, each pixel the mean of the area it covers.
fn shrink(src: &Plane, width: usize, height: usize) -> Plane {
    let columns = area_weights(src.width, width);
    let rows = area_weights(src.height, height);
    Plane::from_rows(width, height, |y, sums, out| {
        sums.clear();
        sums.resize(src.width, 0.0);
        for &(row, weight) in &rows[y] {
            for (sum, v) in sums.iter_mut().zip(src.row(row)) {
                *sum += weight * v;
            }
        }
        for (o, column) in out.iter_mut().zip(&columns) {
            *o = column.iter().map(|&(x, weight)| weight * sums[x]).sum();
        }
    })
}

/// For each of `to` equal parts of `0..from`, the pixels it touches and the
/// share of each in it.
fn area_weights(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
    let size = from as f64 / to as f64;
    (0..to)
        .map(|i| {
            let (start, end) = (i as f64 * size, (i + 1) as f64 * size);
            (start as usize..from.min(end.ceil() as usize))
                .map(|p| {
                    let covered = end.min((p + 1) as f64) - start.max(p as f64);
                    (p, (covered / size) as f32)
                })
                .filter(|&(_, weight)| weight > 1e-6)
                .collect()
        })
        .collect()
}

/// Step sizes that carry the diffusion forward by `time`: Fast Explicit
/// Diffusion (Grewenig et al. 2010, OpenCV's `fed_tau_by_process_time`).
///
/// An explicit step is stable up to `tau = 0.25`. A FED cycle of `n` steps
/// `0.125 / cos^2(pi (2j + 1) / (4n + 2))` contains longer ones, but is stable as
/// a whole and covers `0.25 (n^2 + n) / 3`, if the conductivity stays the same
/// during the cycle. The order of the steps does not matter for the result, but
/// some long ones in a row would let rounding errors grow, so they are mixed.
pub(super) fn fed_steps(time: f64) -> Vec<f32> {
    const TAU_MAX: f64 = 0.25;
    if time <= 0.0 {
        return Vec::new();
    }
    let n = ((3.0 * time / TAU_MAX + 0.25).sqrt() - 0.5 - 1e-8).ceil() as usize;
    let shrink = 3.0 * time / (TAU_MAX * (n * (n + 1)) as f64);
    let step = |j: usize| {
        let c = (std::f64::consts::PI * (2 * j + 1) as f64 / (4 * n + 2) as f64).cos();
        (shrink * TAU_MAX / (2.0 * c * c)) as f32
    };
    // The multiples of n / 2 modulo a prime visit every step once.
    let is_prime = |p: &usize| {
        (2..*p)
            .take_while(|d| d * d <= *p)
            .all(|d| !p.is_multiple_of(d))
    };
    let prime = (n + 1..).find(is_prime).unwrap_or(n + 1);
    let stride = (n / 2).max(1);
    (1..prime)
        .map(|k| k * stride % prime - 1)
        .filter(|&j| j < n)
        .map(step)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(width: usize, height: usize) -> Plane {
        let mut state = 5u64;
        let data = (0..width * height)
            .map(|_| {
                state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
                (state >> 16) as f32 / 32768.0
            })
            .collect();
        Plane {
            width,
            height,
            data,
        }
    }

    #[test]
    fn fed_steps_cover_the_requested_time() {
        for time in [0.01, 0.2, 0.25, 0.5, 1.7, 6.0, 6.1, 53.0, 400.0] {
            let steps = fed_steps(time);
            let sum: f64 = steps.iter().map(|&s| f64::from(s)).sum();
            assert!((sum - time).abs() < 1e-5 * time, "{time}: {steps:?}");
        }
        // One cycle of three steps, from OpenCV's formula with tau_max = 0.25.
        let expect = [0.131_512, 0.204_495, 0.663_993];
        for (a, b) in fed_steps(1.0).iter().zip(expect) {
            assert!((a - b).abs() < 1e-6, "{a} against {b}");
        }
        assert_eq!(fed_steps(1.0).len(), 3);
        assert!(fed_steps(0.0).is_empty());
    }

    /// The wave `cos(pi f (x + 1/2) / n)` keeps its shape under linear diffusion.
    /// With `r = 2 - 2 cos(pi f / n)`, summed over both axes, a step of time `t`
    /// scales it by `1 - r t`, and the whole cycle by nearly `exp(-r T)` as long
    /// as `r t` is small.
    #[test]
    fn a_fed_cycle_shrinks_a_wave_as_the_equation_says() {
        let (width, height) = (64, 48);
        let wave = |i: usize, n: usize, f: f64| {
            (std::f64::consts::PI * f * (i as f64 + 0.5) / n as f64).cos()
        };
        let rate = |n: usize, f: f64| 2.0 - 2.0 * (std::f64::consts::PI * f / n as f64).cos();
        let flow = Plane {
            width,
            height,
            data: vec![1.0; width * height],
        };
        for (fx, fy, time) in [(3.0, 2.0, 0.6), (3.0, 2.0, 20.0), (1.0, 1.0, 20.0)] {
            let at = |i: usize| wave(i % width, width, fx) * wave(i / width, height, fy);
            let mut image = Plane {
                width,
                height,
                data: (0..width * height).map(|i| at(i) as f32).collect(),
            };
            let rate = rate(width, fx) + rate(height, fy);
            let mut left = 1.0;
            for step in fed_steps(time) {
                image = diffuse(&image, &flow, step);
                left *= 1.0 - rate * f64::from(step);
            }
            for (i, v) in image.data.iter().enumerate() {
                let expect = left * at(i);
                assert!((f64::from(*v) - expect).abs() < 1e-5, "{v} for {expect}");
            }
            if fx == 1.0 {
                let exact = (-rate * time).exp();
                assert!((left - exact).abs() < 0.005, "{left} for {exact}");
            }
        }
    }

    /// Diffusion only smooths: the values stay in the range they were in, their
    /// mean stays the same, and an edge lets less through than a plain area.
    #[test]
    fn every_diffusivity_smooths_and_keeps_the_mean() {
        let image = blur(&noise(80, 60), BASE_SIGMA, 9);
        let (lx, ly) = derivatives(&image, 1);
        let contrast = contrast(&image);
        let mean = |p: &Plane| p.data.iter().sum::<f32>() / p.data.len() as f32;
        let range = |p: &Plane| {
            let min = p.data.iter().copied().fold(f32::INFINITY, f32::min);
            let max = p.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            (min, max)
        };
        for kind in [
            DiffusivityType::PeronaMalik1,
            DiffusivityType::PeronaMalik2,
            DiffusivityType::Weickert,
            DiffusivityType::Charbonnier,
        ] {
            let flow = conductivity(&lx, &ly, contrast, kind);
            assert!(flow.data.iter().all(|c| (0.0..=1.0).contains(c)));
            let flat = Plane {
                data: vec![0.0; 80 * 60],
                ..image
            };
            let open = conductivity(&flat, &flat, contrast, kind);
            assert!(open.data.iter().all(|c| *c == 1.0), "{kind:?}");
            for time in [0.5, 5.0, 60.0] {
                let mut after = image.clone();
                for step in fed_steps(time) {
                    after = diffuse(&after, &flow, step);
                }
                let ((lo, hi), (new_lo, new_hi)) = (range(&image), range(&after));
                assert!(new_lo > lo && new_hi < hi, "{kind:?} after {time}");
                assert!((mean(&after) - mean(&image)).abs() < 1e-5);
            }
        }
    }

    /// Where the gradients are far below the contrast the diffusion is linear, a
    /// Gaussian blur. A spot of variance `v` then has variance `v + sigma^2` on a
    /// level of blur `sigma`, and its top is lower by the ratio of the two. The
    /// texture on the left sets the contrast. The long steps
    /// of a cycle leave up to 2.4 % of error, as in an independent linear
    /// computation with the same steps. With OpenCV's times, 4 and 16 times as
    /// long on the halved images, the top falls to 0.57 and 0.11 of what it is.
    #[test]
    fn levels_of_every_octave_are_blurred_by_their_sigma() {
        let (side, centre, variance, top) = (320, 200.0, 64.0, 0.01);
        let spot = |x: f64, y: f64, sigma: f64| {
            let wide = variance + sigma * sigma;
            let square = (x - centre).powi(2) + (y - centre).powi(2);
            top * variance / wide * (-square / (2.0 * wide)).exp()
        };
        let mut image = noise(side, side);
        for (i, v) in image.data.iter_mut().enumerate() {
            if i % side >= 40 {
                *v = spot((i % side) as f64, (i / side) as f64, 0.0) as f32;
            }
        }
        let levels = build(&image, &AkazeParams::default());
        assert_eq!(levels.len(), 12);
        for level in &levels {
            let ratio = (1 << level.octave) as f64;
            let at = (centre / ratio) as usize;
            let place = (at as f64 + 0.5) * ratio - 0.5;
            // A pixel is the mean over its area, which blurs by its variance.
            let blur = (level.sigma.powi(2) + (ratio * ratio - 1.0) / 12.0).sqrt();
            let expect = spot(place, place, blur);
            let share = f64::from(level.image.row(at)[at]) / expect;
            assert!(
                (share - 1.0).abs() < 0.03,
                "octave {}, sigma {}: {share}",
                level.octave,
                level.sigma
            );
        }
    }

    /// Exact on a quadratic: `d/dx (x^2 / 2 + 3 x y + 2 y^2) = x + 3 y`.
    #[test]
    fn derivatives_of_a_quadratic_are_exact() {
        let (width, height) = (40, 31);
        let f = |x: f32, y: f32| x * x / 2.0 + 3.0 * x * y + 2.0 * y * y;
        let data = (0..width * height)
            .map(|i| f((i % width) as f32, (i / width) as f32))
            .collect();
        let image = Plane {
            width,
            height,
            data,
        };
        for radius in 1..=4 {
            let (lx, ly) = derivatives(&image, radius);
            let det = hessian_determinant(&lx, &ly, radius);
            for y in 2 * radius..height - 2 * radius {
                for x in 2 * radius..width - 2 * radius {
                    let (fx, fy) = (x as f32, y as f32);
                    assert!((lx.row(y)[x] - (fx + 3.0 * fy)).abs() < 2e-3);
                    assert!((ly.row(y)[x] - (3.0 * fx + 4.0 * fy)).abs() < 2e-3);
                    // lxx lyy - lxy^2 = 1 * 4 - 3^2
                    let expect = -5.0 * (radius as f32).powi(4);
                    assert!((det.row(y)[x] / expect - 1.0).abs() < 1e-2);
                }
            }
        }
    }

    #[test]
    fn shrinking_takes_the_mean_of_the_covered_area() {
        let image = Plane {
            width: 5,
            height: 2,
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        };
        // 2.5 pixels each: (1 + 2 + 3/2) / 2.5 and (3/2 + 4 + 5) / 2.5.
        let half = shrink(&image, 2, 1);
        assert!((half.data[0] - 1.8).abs() < 1e-6 && (half.data[1] - 4.2).abs() < 1e-6);
    }
}
