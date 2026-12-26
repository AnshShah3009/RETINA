//! Reading a blurred EAN or UPC as a whole.
//!
//! Blur is linear: the profile of a code is the sum of the blurred pictures of
//! its guards and digits. For given ends, blur and light the likeliest digits
//! follow from a dynamic program over the places, because a digit's picture
//! overlaps only those of its neighbours. A descent finds the ends, the blur
//! and the light.

use super::Symbology;
use super::decode::{Choice, Read, plain, text_ean13};
use super::profile::{Place, edges};
use super::symbol::{EAN_DIGITS, in_set_g};
use nalgebra::{Matrix4, Vector4};
use std::sync::LazyLock;

/// Samples per module of the pictures.
const DENSITY: usize = 4;

/// Modules by which the picture of a digit exceeds it on both sides.
const TAIL: usize = 3;

/// Samples of a digit's picture.
const WINDOW: usize = (7 + 2 * TAIL) * DENSITY;

/// Pictures that may stand at a place: the ten digits in two sets.
const FORMS: usize = 20;

/// Standard deviations of the blur in modules.
const BLURS: [f32; 13] = [
    0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5,
];

/// The pictures that may stand in one half of a code.
struct Half {
    /// Sample `i` of picture `p` at `[i][p]`.
    digits: [[f32; FORMS]; WINDOW],
    /// Sums of the squares of each picture.
    energy: [f32; FORMS],
    /// Twice the sum of the products of picture `a` and its right neighbour
    /// `b`, at `[a][b]`.
    overlap: [[f32; FORMS]; FORMS],
}

impl Half {
    fn new(digits: [[f32; FORMS]; WINDOW]) -> Self {
        let shift = 7 * DENSITY;
        // Sum over the samples from `from` on, moved back by `from` for `b`.
        let product = |a: usize, b: usize, from: usize| -> f32 {
            (from..WINDOW)
                .map(|i| digits[i][a] * digits[i - from][b])
                .sum()
        };
        Self {
            energy: std::array::from_fn(|p| product(p, p, 0)),
            overlap: std::array::from_fn(|a| std::array::from_fn(|b| 2.0 * product(a, b, shift))),
            digits,
        }
    }
}

/// The pictures for one blur.
struct Pictures {
    /// The left half holds digits of the sets L and G, the right one those
    /// of set R and, in codes that are upside down, of set L backwards. Sets
    /// R and G are each other backwards.
    halves: [Half; 2],
    /// The guards of the layouts with 6 and with 4 digits per half.
    guards: [Vec<f32>; 2],
}

static ALL_PICTURES: LazyLock<Vec<Pictures>> =
    LazyLock::new(|| BLURS.iter().map(|&blur| Pictures::new(blur)).collect());

impl Pictures {
    fn new(blur: f32) -> Self {
        // Share of a dark run seen at `x`.
        let seen = |x: f32, from: f32, to: f32| normal((x - from) / blur) - normal((x - to) / blur);
        let place = |i: usize| (i as f32 + 0.5) / DENSITY as f32 - TAIL as f32;
        let picture = |half: usize, form: usize, i: usize| -> f32 {
            let mut runs = EAN_DIGITS[form % 10];
            if form >= 10 {
                runs.reverse();
            }
            let mut ends = [0f32; 5];
            for i in 0..4 {
                ends[i + 1] = ends[i] + f32::from(runs[i]);
            }
            // The left sets begin with a light run.
            [1 - half, 3 - half]
                .iter()
                .map(|&d| seen(place(i), ends[d], ends[d + 1]))
                .sum()
        };
        let halves = [0, 1].map(|half| {
            Half::new(std::array::from_fn(|i| {
                std::array::from_fn(|form| picture(half, form, i))
            }))
        });
        let guards = [Layout::EAN13, Layout::EAN8].map(|layout| {
            let (middle, end) = (layout.middle(), layout.modules() - 3);
            let bars = [0, 2, middle + 1, middle + 3, end, end + 2];
            (0..layout.samples())
                .map(|i| {
                    bars.iter()
                        .map(|&b| seen(place(i), b as f32, b as f32 + 1.0))
                        .sum()
                })
                .collect()
        });
        Self { halves, guards }
    }
}

/// The normal distribution function, to 1e-7 (Abramowitz and Stegun 26.2.17).
fn normal(x: f32) -> f32 {
    let z = f64::from(x.abs());
    let t = 1.0 / (1.0 + 0.231_641_9 * z);
    let series = [
        0.319_381_530,
        -0.356_563_782,
        1.781_477_937,
        -1.821_255_978,
        1.330_274_429,
    ];
    let sum = series.iter().rev().fold(0.0, |sum, c| (sum + c) * t);
    let tail = (sum * (-z * z / 2.0).exp() * 0.398_942_280_401) as f32;
    if x > 0.0 { 1.0 - tail } else { tail }
}

/// Where the digits of a code are.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Layout {
    /// Digits of each half.
    half: usize,
}

impl Layout {
    const EAN13: Self = Self { half: 6 };
    const EAN8: Self = Self { half: 4 };

    fn digits(self) -> usize {
        2 * self.half
    }

    fn modules(self) -> usize {
        14 * self.half + 11
    }

    /// First module of the middle guard.
    fn middle(self) -> usize {
        3 + 7 * self.half
    }

    /// First module of digit `k`.
    fn place(self, k: usize) -> usize {
        3 + 7 * k + if k < self.half { 0 } else { 5 }
    }

    fn samples(self) -> usize {
        (self.modules() + 2 * TAIL) * DENSITY
    }

    /// Position of sample `i` in the code, from 0 at its start to 1.
    fn position(self, i: usize) -> f32 {
        ((i as f32 + 0.5) / DENSITY as f32 - TAIL as f32) / self.modules() as f32
    }

    /// Half of place `k`: 0 or 1.
    fn half_of(self, k: usize) -> usize {
        usize::from(k >= self.half)
    }
}

/// How a code lies in a profile.
#[derive(Debug, Clone, Copy)]
struct Fit {
    layout: Layout,
    /// Its start and end in the profile.
    ends: [f32; 2],
    /// Perspective along the code: half of the logarithm of the module's width
    /// at its start over that at its end.
    bend: f32,
    /// Index in [`BLURS`].
    blur: usize,
    /// Brightness of light areas, its slope, and the same for the difference
    /// to the dark ones, over the position minus one half.
    light: [f32; 4],
}

/// Least difference between light and dark in grey levels.
const LEAST_CONTRAST: f32 = 6.0;

impl Fit {
    /// The profile at the samples of the pictures.
    fn sample(&self, profile: &[f32]) -> Vec<f32> {
        let last = (profile.len() - 1) as f32;
        let shrink = (-self.bend).exp();
        (0..self.layout.samples())
            .map(|i| {
                let t = self.layout.position(i);
                let t = t / (t + (1.0 - t) * shrink);
                let u = self.ends[0] + (self.ends[1] - self.ends[0]) * t;
                let u = u.clamp(0.0, last);
                let i = (u as usize).min(profile.len() - 2);
                profile[i] + (profile[i + 1] - profile[i]) * (u - i as f32)
            })
            .collect()
    }

    /// Darkness that the guards leave unexplained, from 0 to 1.
    fn rest(&self, samples: &[f32]) -> Vec<f32> {
        let guards = &ALL_PICTURES[self.blur].guards[usize::from(self.layout == Layout::EAN8)];
        let [white, slope, contrast, change] = self.light;
        samples
            .iter()
            .zip(guards)
            .enumerate()
            .map(|(i, (v, guard))| {
                let t = self.layout.position(i) - 0.5;
                let contrast = (contrast + change * t).max(LEAST_CONTRAST / 2.0);
                (white + slope * t - v) / contrast - guard
            })
            .collect()
    }

    /// Cost of each picture at each place, on top of the sum of the squares
    /// of `rest`.
    fn costs(&self, rest: &[f32]) -> Vec<[f32; FORMS]> {
        let halves = &ALL_PICTURES[self.blur].halves;
        (0..self.layout.digits())
            .map(|k| {
                let half = &halves[self.layout.half_of(k)];
                let rest = &rest[self.layout.place(k) * DENSITY..][..WINDOW];
                let mut products = [0f32; FORMS];
                for (rest, row) in rest.iter().zip(&half.digits) {
                    for (product, d) in products.iter_mut().zip(row) {
                        *product += rest * d;
                    }
                }
                for (product, energy) in products.iter_mut().zip(&half.energy) {
                    *product = energy - 2.0 * *product;
                }
                products
            })
            .collect()
    }

    /// Costs of the pictures at place `k` next to `a` at the place before.
    /// `None` when the middle guard keeps them apart.
    fn joint(&self, k: usize, a: usize) -> Option<&'static [f32; FORMS]> {
        let half = &ALL_PICTURES[self.blur].halves[self.layout.half_of(k)];
        (k != self.layout.half).then(|| &half.overlap[a])
    }

    /// The best pictures without regard to what they mean, and their mean
    /// squared error.
    fn relaxed(&self, samples: &[f32]) -> (Vec<usize>, f32) {
        let rest = self.rest(samples);
        let costs = self.costs(&rest);
        let mut total = costs[0];
        let mut from: Vec<[u32; FORMS]> = Vec::with_capacity(costs.len());
        for (k, costs) in costs.iter().enumerate().skip(1) {
            let mut next = [f32::INFINITY; FORMS];
            let mut origin = [0u32; FORMS];
            for (a, total) in total.iter().enumerate() {
                let joint = self.joint(k, a).unwrap_or(&[0.0; FORMS]);
                for b in 0..FORMS {
                    let cost = total + joint[b];
                    let better = cost < next[b];
                    next[b] = if better { cost } else { next[b] };
                    origin[b] = if better { a as u32 } else { origin[b] };
                }
            }
            for (next, cost) in next.iter_mut().zip(costs) {
                *next += cost;
            }
            from.push(origin);
            total = next;
        }
        let last = argmin(&total);
        let mut pictures = vec![last];
        for origin in from.iter().rev() {
            pictures.push(origin[pictures[pictures.len() - 1]] as usize);
        }
        pictures.reverse();
        let error = total[last] + rest.iter().map(|r| r * r).sum::<f32>();
        (pictures, error / rest.len() as f32)
    }

    /// The light that explains the samples best if the code has these
    /// pictures, and the mean squared error that is left. `None` if it is
    /// nonsense.
    fn relit(&self, samples: &[f32], digits: &[usize]) -> Option<(Self, f32)> {
        let pictures = &ALL_PICTURES[self.blur];
        let mut dark = pictures.guards[usize::from(self.layout == Layout::EAN8)].clone();
        for (k, &p) in digits.iter().enumerate() {
            let at = self.layout.place(k) * DENSITY;
            let half = &pictures.halves[self.layout.half_of(k)];
            for (dark, row) in dark[at..].iter_mut().zip(&half.digits) {
                *dark += row[p];
            }
        }
        // Least squares for v = white + slope t - contrast d - change d t.
        let n = samples.len();
        let t: Vec<f32> = (0..n).map(|i| self.layout.position(i) - 0.5).collect();
        let minus: Vec<f32> = dark.iter().map(|d| -d).collect();
        let slant: Vec<f32> = minus.iter().zip(&t).map(|(d, t)| d * t).collect();
        let ones = vec![1f32; n];
        let columns = [&ones, &t, &minus, &slant];
        let mut ata = Matrix4::<f64>::zeros();
        for i in 0..4 {
            for j in i..4 {
                ata[(i, j)] = f64::from(dot(columns[i], columns[j]));
                ata[(j, i)] = ata[(i, j)];
            }
        }
        let atb = Vector4::from_fn(|i, _| f64::from(dot(columns[i], samples)));
        let x = ata.cholesky()?.solve(&atb);
        let light = [x[0], x[1], x[2], x[3]].map(|v| v as f32);
        let ends = [-0.5, 0.5].map(|t| light[2] + light[3] * t);
        let left: Vec<f32> = (0..n)
            .map(|i| {
                let seen = |c: usize| light[c] * columns[c][i];
                let contrast = light[2] + light[3] * t[i];
                (seen(0) + seen(1) + seen(2) + seen(3) - samples[i]) / contrast
            })
            .collect();
        (ends[0].min(ends[1]) > LEAST_CONTRAST)
            .then(|| (Self { light, ..*self }, dot(&left, &left) / n as f32))
    }

    /// A first guess for the light: the ends of the profile are light, and
    /// half of the code is dark.
    fn guess(layout: Layout, ends: [f32; 2], bend: f32, profile: &[f32]) -> Self {
        let mut fit = Self {
            layout,
            ends,
            bend,
            blur: FIRST_BLUR,
            light: [0.0; 4],
        };
        let samples = fit.sample(profile);
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let quiet = (TAIL - 1) * DENSITY;
        let left = mean(&samples[..quiet]);
        let right = mean(&samples[samples.len() - quiet..]);
        let code = mean(&samples[TAIL * DENSITY..samples.len() - TAIL * DENSITY]);
        let white = (left + right) / 2.0;
        let contrast = (2.0 * (white - code)).max(LEAST_CONTRAST);
        let slope = right - left;
        fit.light = [white, slope, contrast, slope * contrast / white.max(1.0)];
        fit
    }

    /// The same with better light, and what error is left. `None` if the light
    /// makes no sense.
    fn lit(self, profile: &[f32]) -> Option<(Self, f32)> {
        let samples = self.sample(profile);
        let (digits, _) = self.relaxed(&samples);
        self.relit(&samples, &digits)
    }

    /// Descends to the best ends, bend, blur and light.
    fn refined(mut self, profile: &[f32]) -> (Self, f32) {
        let mut samples = self.sample(profile);
        let (mut digits, mut error) = self.relaxed(&samples);
        let module = (self.ends[1] - self.ends[0]) / self.layout.modules() as f32;
        let mut step = 1.0;
        for round in 0..ROUNDS {
            let before = error;
            if let Some((relit, _)) = self.relit(&samples, &digits) {
                let (d, e) = relit.relaxed(&samples);
                if e < error {
                    (self, digits, error) = (relit, d, e);
                }
            }
            let (h, bend) = (0.5 * step * module, 0.05 * step);
            for (a, b, bend, blur) in [
                (h, 0.0, 0.0, 0),
                (0.0, h, 0.0, 0),
                (h, h, 0.0, 0),
                (0.0, 0.0, bend, 0),
                (0.0, 0.0, 0.0, 1),
            ] {
                for sign in [1i8, -1] {
                    let s = f32::from(sign);
                    let blur = self.blur as isize + blur * isize::from(sign);
                    let moved = Self {
                        ends: [self.ends[0] + s * a, self.ends[1] + s * b],
                        bend: self.bend + s * bend,
                        blur: blur.clamp(0, BLURS.len() as isize - 1) as usize,
                        ..self
                    };
                    let new = moved.sample(profile);
                    let (d, e) = moved.relaxed(&new);
                    if e < error {
                        (self, samples, digits, error) = (moved, new, d, e);
                        break;
                    }
                }
            }
            if error > 0.9 * before {
                step /= 2.0;
            }
            if step < LEAST_FIT_STEP || (round == 2 && error > 2.0 * MOST_ERROR) {
                break;
            }
        }
        (self, error)
    }

    /// The best text with a right check digit. `None` when others explain the
    /// profile much better: `free` is the mean squared error of the best
    /// pictures without regard to what they mean.
    fn read(&self, profile: &[f32], free: f32) -> Option<Read> {
        let rest = self.rest(&self.sample(profile));
        let base: f32 = rest.iter().map(|r| r * r).sum();
        let costs = self.costs(&rest);
        let half = self.layout.half;
        let n = self.layout.digits();
        let mut choices: Vec<(usize, bool, Choice)> = Vec::new();
        for turned in [false, true] {
            let firsts = if half == 6 { 0..10 } else { 0..1 };
            for first in firsts {
                // Whether the digit at place `k` of the code is in the second
                // set of its half.
                let second = |k: usize| (k < half && half == 6 && in_set_g(first, k)) != turned;
                // Position in the code of place `k` of the profile.
                let own = |k: usize| if turned { n - 1 - k } else { k };
                let weight = |k: usize| if own(k) % 2 == 0 { 3 } else { 1 };
                let sets: Vec<usize> = (0..n).map(|k| 10 * usize::from(second(own(k)))).collect();
                let weights: Vec<usize> = (0..n).map(weight).collect();
                if let Some(mut choice) = self.cheapest(&costs, &sets, &weights, (10 - first) % 10)
                {
                    if turned {
                        choice.values.reverse();
                    }
                    choices.push((first, turned, choice));
                }
            }
        }
        choices.sort_by(|a, b| a.2.cost.total_cmp(&b.2.cost));
        let next = choices.get(1).map_or(f32::INFINITY, |c| c.2.cost);
        let (first, turned, best) = choices.into_iter().next()?;
        let barcode = if half == 6 {
            text_ean13(first, &best.values)
        } else {
            let text = best.values.iter().map(|&v| char::from(b'0' + v)).collect();
            plain(Symbology::Ean8, text)
        };
        let ends = self.ends.map(f64::from);
        let error = (base + best.cost) / rest.len() as f32;
        let repair = (error - free) * rest.len() as f32 / DENSITY as f32 / (free + FLOOR);
        if repair > MOST_REPAIR {
            return None;
        }
        Some(Read {
            barcode,
            ends: if turned {
                (ends[1], ends[0])
            } else {
                (ends[0], ends[1])
            },
            module: ((ends[1] - ends[0]) / self.layout.modules() as f64) as f32,
            margin: (best.second.min(next) - best.cost) / DENSITY as f32 / (error + FLOOR),
            error,
        })
    }

    /// Like [`super::decode::cheapest`] with ten values each, for costs that
    /// also depend on the value before. The pictures at place `k` are
    /// `sets[k] + value`.
    fn cheapest(
        &self,
        costs: &[[f32; FORMS]],
        sets: &[usize],
        weights: &[usize],
        target: usize,
    ) -> Option<Choice> {
        const STATES: usize = 100;
        let n = costs.len();
        let sum_after = |sum: usize, k: usize, v: usize| (sum + weights[k] * v) % 10;
        let step = |k: usize, a: usize, b: usize| {
            let joint = self
                .joint(k, sets[k - 1] + a)
                .map_or(0.0, |j| j[sets[k] + b]);
            joint + costs[k][sets[k] + b]
        };
        // A state is the sum up to and with a place, times ten, plus the
        // value there. `before` holds the cost up to it, `after` that of the
        // rest.
        let mut before = vec![[f32::INFINITY; STATES]; n];
        for v in 0..10 {
            before[0][10 * sum_after(0, 0, v) + v] = costs[0][sets[0] + v];
        }
        for k in 1..n {
            let (done, rest) = before.split_at_mut(k);
            for a in 0..10 {
                for b in 0..10 {
                    let cost = step(k, a, b);
                    for sum in 0..10 {
                        let to = &mut rest[0][10 * sum_after(sum, k, b) + b];
                        *to = to.min(done[k - 1][10 * sum + a] + cost);
                    }
                }
            }
        }
        let mut after = vec![[f32::INFINITY; STATES]; n];
        after[n - 1][10 * target..10 * target + 10].fill(0.0);
        for k in (1..n).rev() {
            let (rest, done) = after.split_at_mut(k);
            for a in 0..10 {
                for b in 0..10 {
                    let cost = step(k, a, b);
                    for sum in 0..10 {
                        let to = &mut rest[k - 1][10 * sum + a];
                        *to = to.min(done[0][10 * sum_after(sum, k, b) + b] + cost);
                    }
                }
            }
        }

        let total = |k: usize, state: usize| before[k][state] + after[k][state];
        let mut values = Vec::with_capacity(n);
        let first: [f32; STATES] = std::array::from_fn(|s| total(0, s));
        let mut state = argmin(&first);
        let cost = first[state];
        values.push((state % 10) as u8);
        for k in 1..n {
            let (sum, a) = (state / 10, state % 10);
            let next: [f32; 10] =
                std::array::from_fn(|b| step(k, a, b) + after[k][10 * sum_after(sum, k, b) + b]);
            let b = argmin(&next);
            state = 10 * sum_after(sum, k, b) + b;
            values.push(b as u8);
        }
        let second = (0..n)
            .flat_map(|k| (0..STATES).map(move |s| (k, s)))
            .filter(|&(k, s)| s % 10 != usize::from(values[k]))
            .map(|(k, s)| total(k, s))
            .fold(f32::INFINITY, f32::min);
        cost.is_finite().then_some(Choice {
            values,
            cost,
            second,
        })
    }
}

/// Most rounds of the descent, and the step at which it ends, as a share of
/// the first one.
const ROUNDS: usize = 12;
const LEAST_FIT_STEP: f32 = 0.05;

/// Largest mean squared errors of a first guess that is refined and of a
/// text.
const MOST_FIRST_ERROR: f32 = 0.035;
const MOST_ERROR: f32 = 0.01;

/// Mean squared error below which there is no doubt that the pictures are of
/// the digits in the profile. Other pictures than theirs leave 0.0018 or more.
const CLEAR_ERROR: f32 = 0.001;

/// Most that a text may add to that error, summed over the modules and in
/// units of its mean. A clear picture of a number with a wrong check digit
/// adds more than 25, a right text rarely more than 5.
const MOST_REPAIR: f32 = 15.0;

/// Index in [`BLURS`] of the first guess.
const FIRST_BLUR: usize = 5;

/// First guesses of the perspective.
const BENDS: [f32; 5] = [0.0, -0.2, 0.2, -0.4, 0.4];

/// First guesses that are refined.
const MOST_FITS: usize = 2;

/// Expected error on a clean image; keeps margins finite.
const FLOOR: f32 = 0.0005;

/// Sum of the products.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    /// Sums that are kept side by side, which lets the compiler use SIMD.
    const LANES: usize = 8;
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let rest = a_rest.iter().zip(b_rest);
    let mut sum = rest.map(|(a, b)| a * b).sum::<f32>();
    let mut sums = [0f32; LANES];
    for (a, b) in a.iter().zip(b) {
        for i in 0..LANES {
            sums[i] += a[i] * b[i];
        }
    }
    sum += sums.iter().sum::<f32>();
    sum
}

fn argmin(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

/// What the pictures of the digits say about a profile.
#[derive(Debug, Clone)]
pub(super) enum Answer {
    /// The clearest EAN or UPC.
    Text(Read),
    /// Digits explain it well, but only with a wrong check digit.
    Invalid,
    /// It does not look like digits.
    Unknown,
}

/// Looks for an EAN or UPC between two of the edges of a profile.
pub(super) fn read(profile: &[f32], kinds: &[Symbology]) -> Answer {
    if profile.len() < 2 {
        return Answer::Unknown;
    }
    // Merged guard bars look like a grey quiet zone and the other way round, so
    // both ways to place the edges are tried.
    let both = [Place::Middle, Place::Dark].map(|place| edges(profile, SHARE, place));
    let mut fits: Vec<(Fit, f32)> = Vec::new();
    for (layout, of) in [
        (Layout::EAN13, &[Symbology::Ean13, Symbology::UpcA][..]),
        (Layout::EAN8, &[Symbology::Ean8][..]),
    ] {
        if !of.iter().any(|kind| kinds.contains(kind)) {
            continue;
        }
        let mut ends = spans(&both[0], layout);
        for new in spans(&both[1], layout) {
            let is_near = |old: &[f32; 2]| (0..2).all(|k| (old[k] - new[k]).abs() < 1.0);
            if !ends.iter().any(is_near) {
                ends.push(new);
            }
        }
        for ends in ends {
            // Of each pair of ends the best bend.
            let bent = BENDS
                .iter()
                .filter_map(|&bend| Fit::guess(layout, ends, bend, profile).lit(profile));
            fits.extend(bent.min_by(|a, b| a.1.total_cmp(&b.1)));
        }
    }
    fits.retain(|f| f.1 < MOST_FIRST_ERROR);
    fits.sort_by(|a, b| a.1.total_cmp(&b.1));
    // The few digits of an EAN-8 fit into many patterns with a small error,
    // but not better than other digits: the margin tells them apart.
    let good: Vec<(Fit, f32)> = fits
        .into_iter()
        .take(MOST_FITS)
        .map(|(fit, _)| fit.refined(profile))
        .filter(|(_, error)| *error < MOST_ERROR)
        .collect();
    let reads = good
        .iter()
        .filter_map(|(fit, error)| fit.read(profile, *error)?.renamed(kinds));
    match reads.max_by(|a, b| a.margin.total_cmp(&b.margin)) {
        Some(read) => Answer::Text(read),
        None if good.iter().any(|(_, error)| *error < CLEAR_ERROR) => Answer::Invalid,
        None => Answer::Unknown,
    }
}

/// Least step between light and dark, as a share of the contrast: of narrow
/// bars, blur leaves little.
const SHARE: f32 = 0.06;

/// Least width of a light run beside a code, and largest width of one inside
/// it, in modules. Blur can hide a narrow bar between two light runs.
const LEAST_QUIET: f32 = 4.5;
const MOST_GAP: f32 = 9.0;

/// Most pairs of edges that are looked at.
const MOST_SPANS: usize = 24;

/// Pairs of edges between which a blurred EAN may lie.
fn spans(edges: &[f32], layout: Layout) -> Vec<[f32; 2]> {
    // More than one bar in two digits is left, and no more than were there.
    let fewest = layout.digits() + 3;
    let most = 4 * layout.digits() + 12;
    let mut found = Vec::new();
    for i in (0..edges.len()).step_by(2) {
        for j in (i + fewest..edges.len().min(i + most)).step_by(2) {
            let module = (edges[j] - edges[i]) / layout.modules() as f32;
            let is_quiet = |a: usize| edges[a + 1] - edges[a] > LEAST_QUIET * module;
            let before = i == 0 || is_quiet(i - 1);
            let after = j + 1 == edges.len() || is_quiet(j);
            let mut light = (i + 1..j).step_by(2);
            if before && after && !light.any(|k| edges[k + 1] - edges[k] > MOST_GAP * module) {
                found.push([edges[i], edges[j]]);
            }
        }
    }
    found.truncate(MOST_SPANS);
    found
}

#[cfg(test)]
mod tests {
    use super::super::BarcodeEncoder;
    use super::*;

    #[test]
    fn normal_distribution() {
        // From tables: Φ(0), Φ(1), Φ(-1.96).
        for (x, p) in [(0.0, 0.5), (1.0, 0.841_344_7), (-1.96, 0.024_997_9)] {
            assert!((normal(x) - p).abs() < 1e-6);
        }
    }

    /// Profile of a code with 2.6 samples per module, blurred by `blur`
    /// modules, on a slope of light.
    fn blurred(symbology: Symbology, text: &str, blur: f32) -> Vec<f32> {
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        let modules = symbol.modules();
        (0..(2.6 * modules.len() as f32) as usize + 60)
            .map(|u| {
                let x = (u as f32 - 28.3) / 2.6;
                let dark: f32 = (0..modules.len())
                    .filter(|&i| modules[i])
                    .map(|i| normal((x - i as f32) / blur) - normal((x - i as f32 - 1.0) / blur))
                    .sum();
                (120.0 + 0.3 * u as f32) * (1.0 - 0.8 * dark)
            })
            .collect()
    }

    /// Bars one module wide have lost most of their contrast here, and the
    /// run lengths are useless.
    #[test]
    fn reads_what_blur_has_merged() {
        for (symbology, text) in [
            (Symbology::Ean13, "4006381333931"),
            (Symbology::UpcA, "036000291452"),
            (Symbology::Ean8, "96385074"),
        ] {
            for blur in [0.7, 1.0] {
                let mut profile = blurred(symbology, text, blur);
                for turned in [false, true] {
                    let Answer::Text(found) = read(&profile, Symbology::ALL) else {
                        panic!("{text} {blur} {turned}");
                    };
                    assert_eq!(found.barcode, plain(symbology, text.into()));
                    assert_eq!(found.ends.0 > found.ends.1, turned);
                    let start = found.ends.0.min(found.ends.1);
                    let truth = if turned { 31.0 } else { 28.3 };
                    assert!((start - truth).abs() < 1.5, "{start}");
                    assert!(found.margin > 100.0, "{}", found.margin);
                    profile.reverse();
                }
            }
        }
    }
}
