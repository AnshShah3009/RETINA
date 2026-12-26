//! Brightness profiles across the bars of a region.

use super::locate::{Level, Point, Region};

/// Distance of the samples of a profile in pixels.
pub(super) const STEP: f64 = 0.5;

/// Most profiles per region, and the least height of the band each is taken
/// from in pixels.
const MOST_BANDS: usize = 12;
const LEAST_BAND: f64 = 2.0;

/// Reach along the bars of the first look at their direction, in pixels.
const NEAR: f64 = 18.0;

/// `count` bands from `-half` to `half`.
fn bands(half: f64, count: usize) -> Vec<(f64, f64)> {
    let at = |i: usize| half * (2.0 * i as f64 / count as f64 - 1.0);
    (0..count).map(|i| (at(i), at(i + 1))).collect()
}

/// Coordinates of a region: `u` in samples across the bars, `w` in pixels
/// along them.
#[derive(Debug, Clone, Copy)]
pub(super) struct Frame {
    region: Region,
    /// Samples of a profile.
    pub(super) samples: usize,
}

impl Frame {
    pub(super) fn new(region: Region) -> Self {
        // Room for the quiet zones, which are not part of the region.
        let half = region.half_width * 1.2 + 12.0;
        Self {
            region,
            samples: (2.0 * half / STEP) as usize + 1,
        }
    }

    /// The middle of the region in the level.
    pub(super) fn center(&self) -> Point {
        self.region.center
    }

    /// Pixels from the centre to sample `u`.
    fn offset(&self, u: f64) -> f64 {
        (u - (self.samples - 1) as f64 / 2.0) * STEP
    }

    /// A point of the region in the level.
    pub(super) fn point(&self, u: f64, w: f64) -> Point {
        let r = &self.region;
        let across = self.offset(u) * (1.0 - w * r.converge);
        [0, 1].map(|k| r.center[k] + across * r.along[k] + w * r.bars[k])
    }

    /// Mean brightness along the bars between `from` and `to`, for each `u`,
    /// from at most `rows` rows.
    pub(super) fn profile(&self, level: &Level, from: f64, to: f64, rows: usize) -> Vec<f32> {
        let count = ((to - from).round() as usize).clamp(1, rows);
        let last = (self.samples - 1) as f64;
        let mut sums = vec![0f32; self.samples];
        for i in 0..count {
            let w = from + (to - from) * (i as f64 + 0.5) / count as f64;
            level.add_line(self.point(0.0, w), self.point(last, w), &mut sums);
        }
        sums.iter_mut().for_each(|v| *v /= count as f32);
        sums
    }

    /// Limits of the bands along the bars, evenly spread over the region.
    pub(super) fn bands(&self) -> Vec<(f64, f64)> {
        let half = self.region.half_height * 0.9;
        bands(
            half,
            ((2.0 * half / LEAST_BAND) as usize).clamp(3, MOST_BANDS),
        )
    }

    /// Follows the pattern from band to band and corrects the direction of
    /// the bars, separately for the two halves of the region. `None` when the
    /// bands have nothing in common.
    pub(super) fn aligned(&self, level: &Level) -> Option<Self> {
        // First near the middle, where a wrong direction does no harm yet.
        let near = bands((self.region.half_height * 0.9).min(NEAR), MOST_BANDS);
        let first = self.corrected(level, &near)?;
        Some(first.corrected(level, &self.bands()).unwrap_or(first))
    }

    fn corrected(&self, level: &Level, bands: &[(f64, f64)]) -> Option<Self> {
        let profiles: Vec<Vec<f32>> = bands
            .iter()
            .map(|&(a, b)| self.profile(level, a, b, 6))
            .collect();
        // Two overlapping windows that leave the quiet zones out.
        let n = self.samples;
        let windows = [n / 10..n * 11 / 20, n * 9 / 20..n * 9 / 10];
        let slopes = windows.map(|window| drift(&profiles, bands, window));
        let (left, right) = match slopes {
            [Some(left), Some(right)] => (left, right),
            [None, None] => return None,
            _ => return Some(*self),
        };
        // Pixels by which the bars leave the frame per pixel of `w`, on
        // average and as it changes across the region.
        let distance = 0.35 * n as f64 * STEP;
        let (mean, change) = (
            (left + right) / 2.0 * STEP,
            (right - left) * STEP / distance,
        );
        let mut region = self.region;
        let bars = [0, 1].map(|k| region.bars[k] + mean * region.along[k]);
        let length = bars[0].hypot(bars[1]);
        region.bars = bars.map(|b| b / length);
        region.converge = (region.converge - change) / length;
        Some(Self { region, ..*self })
    }
}

/// Largest shift between neighbouring bands in samples, beyond the shift
/// expected from the bands before.
const MOST_SHIFT: i32 = 4;

/// Shift of the pattern per pixel along the bars, in samples. `None` when the
/// bands do not show the same pattern.
fn drift(
    profiles: &[Vec<f32>],
    bands: &[(f64, f64)],
    window: std::ops::Range<usize>,
) -> Option<f64> {
    let middle = profiles.len() / 2;
    let mut reference = profiles[middle][window.clone()].to_vec();
    let mut shifts = vec![(0.0, 0.0)];
    let center = |i: usize| (bands[i].0 + bands[i].1) / 2.0;
    let mut slope = 0.0;
    // From the middle outwards, on both sides in turn.
    for k in 1..=middle {
        for i in [middle + k, middle.wrapping_sub(k)] {
            if i >= profiles.len() {
                continue;
            }
            let w = center(i) - center(middle);
            let guess = (slope * w).round() as i32;
            let Some((shift, score)) = best_shift(&reference, &profiles[i], window.start, guess)
            else {
                continue;
            };
            if score < 0.6 {
                continue;
            }
            for (r, u) in reference.iter_mut().zip(window.clone()) {
                let at = (u as i32 + shift.round() as i32).clamp(0, profiles[i].len() as i32 - 1);
                *r += profiles[i][at as usize];
            }
            shifts.push((w, shift));
            let (ws, ww) = shifts
                .iter()
                .fold((0.0, 0.0), |(ws, ww), &(w, s)| (ws + w * s, ww + w * w));
            slope = ws / ww;
        }
    }
    (shifts.len() > profiles.len() / 2).then_some(slope)
}

/// Shift of `profile` against `reference`, which begins at sample `start`,
/// and their correlation at that shift.
fn best_shift(reference: &[f32], profile: &[f32], start: usize, guess: i32) -> Option<(f64, f32)> {
    let score = |shift: i32| {
        let from = usize::try_from(start as i32 + shift).ok()?;
        Some(correlation(
            reference,
            profile.get(from..from + reference.len())?,
        ))
    };
    let (best, top) = (guess - MOST_SHIFT..=guess + MOST_SHIFT)
        .filter_map(|s| Some((s, score(s)?)))
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))?;
    let part = match (score(best - 1), score(best + 1)) {
        (Some(a), Some(b)) if 2.0 * top - a - b > 1e-6 => {
            f64::from((b - a) / (2.0 * (2.0 * top - a - b))).clamp(-0.5, 0.5)
        }
        _ => 0.0,
    };
    Some((f64::from(best) + part, top))
}

/// Normalised correlation of two profiles, 0 when one is flat.
fn correlation(a: &[f32], b: &[f32]) -> f32 {
    /// Sums that are kept side by side, which lets the compiler use SIMD.
    const LANES: usize = 8;
    let zero = [0f32; LANES];
    let (mut sa, mut sb, mut sab, mut saa, mut sbb) = (zero, zero, zero, zero, zero);
    let (a, b) = (a.as_chunks::<LANES>().0, b.as_chunks::<LANES>().0);
    let n = a.len().min(b.len()) * LANES;
    for (a, b) in a.iter().zip(b) {
        for i in 0..LANES {
            sa[i] += a[i];
            sb[i] += b[i];
            sab[i] += a[i] * b[i];
            saa[i] += a[i] * a[i];
            sbb[i] += b[i] * b[i];
        }
    }
    let mean = |sums: [f32; LANES]| sums.iter().sum::<f32>() / n as f32;
    let (a, b) = (mean(sa), mean(sb));
    let (ab, aa, bb) = (mean(sab) - a * b, mean(saa) - a * a, mean(sbb) - b * b);
    // What is left of a flat profile is rounding.
    if aa > 1e-5 * a * a && bb > 1e-5 * b * b {
        ab / (aa * bb).sqrt()
    } else {
        0.0
    }
}

/// Samples per block of [`edges`]' local contrast.
const BLOCK: usize = 16;

/// Least step of an edge in grey levels.
const LEAST_STEP: f32 = 5.0;

/// Where in a change from light to dark, or back, its edge is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Place {
    /// Half way between both extremes: right when blur has merged bars.
    Middle,
    /// At the step next to the dark extreme: right when the ground around a
    /// label is lighter than its quiet zone.
    Dark,
}

/// Places where a profile changes between light and dark, the first one from
/// light to dark, then in turn. A change counts when it is at least `share`
/// of the contrast around it.
pub(super) fn edges(profile: &[f32], share: f32, place: Place) -> Vec<f32> {
    let blocks: Vec<(f32, f32)> = profile
        .chunks(BLOCK)
        .map(|b| {
            b.iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)))
        })
        .collect();
    let reach = (blocks.len() / 10).max(2);
    let steps: Vec<f32> = (0..blocks.len())
        .map(|i| {
            let near = &blocks[i.saturating_sub(reach)..(i + reach + 1).min(blocks.len())];
            let (lo, hi) = near.iter().fold((f32::MAX, f32::MIN), |(lo, hi), b| {
                (lo.min(b.0), hi.max(b.1))
            });
            (share * (hi - lo)).max(LEAST_STEP)
        })
        .collect();

    // Turning points: alternating maxima and minima, a maximum first.
    let mut turns: Vec<usize> = Vec::new();
    let mut top = 0;
    let mut falling = false;
    for (i, &v) in profile.iter().enumerate() {
        let sign = if falling { -1.0 } else { 1.0 };
        if sign * (v - profile[top]) > 0.0 {
            top = i;
        } else if sign * (profile[top] - v) > steps[i / BLOCK] {
            turns.push(top);
            top = i;
            falling = !falling;
        }
    }
    turns.push(top);
    turns
        .windows(2)
        .map(|t| {
            let run = &profile[t[0]..=t[1]];
            let at = match place {
                Place::Middle => middle(run) as usize,
                Place::Dark => {
                    let dark = t[usize::from(profile[t[1]] < profile[t[0]])];
                    step_at_dark(run, steps[dark / BLOCK])
                }
            };
            // An extreme may be far off where the light changes slowly, so
            // the middle is taken again between what is near the edge.
            let from = at.saturating_sub(AROUND);
            middle(&run[from..run.len().min(at + AROUND + 2)]) + (t[0] + from) as f32
        })
        .collect()
}

/// Samples around an edge that show the light and the dark level next to it.
const AROUND: usize = 10;

/// Index in a run from one extreme to the other of the last sample before its
/// step next to the dark one, a change of more than `least`.
fn step_at_dark(run: &[f32], least: f32) -> usize {
    let last = run.len() - 1;
    let falling = run[0] > run[last];
    let from_dark = |i: usize| if falling { last - i } else { i };
    let rise = |i: usize| run[from_dark(i)] - run[from_dark(0)];
    let begin = (0..last).find(|&i| rise(i) > least).unwrap_or(last);
    let end = (begin + AROUND).min(last);
    let half = (begin..=end).map(rise).fold(0.0, f32::max) / 2.0;
    let passed = (0..end).find(|&i| rise(i) > half).unwrap_or(end);
    if falling {
        last - passed
    } else {
        passed.saturating_sub(1)
    }
}

/// Where a run passes the middle between its ends.
fn middle(run: &[f32]) -> f32 {
    let level = (run[0] + run[run.len() - 1]) / 2.0;
    let falling = run[0] > level;
    let passed = |v: f32| (v < level) == falling;
    let between = |i: usize| {
        let d = run[i + 1] - run[i];
        i as f32 + if d == 0.0 { 0.5 } else { (level - run[i]) / d }
    };
    let first = run.windows(2).position(|p| passed(p[1])).unwrap_or(0);
    let last = run.windows(2).rposition(|p| !passed(p[0])).unwrap_or(first);
    (between(first) + between(last)) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bar from 10 to 14 and one from 18 to 26 on a ramp, blurred by
    /// linear edges two samples wide.
    #[test]
    fn edges_ignore_uneven_light() {
        let cover = |x: f32| ((x + 1.0) / 2.0).clamp(0.0, 1.0);
        let profile: Vec<f32> = (0..64)
            .map(|i| {
                let x = i as f32;
                let dark = cover(x - 10.0) - cover(x - 14.0) + cover(x - 18.0) - cover(x - 26.0);
                (100.0 + x) * (1.0 - 0.8 * dark)
            })
            .collect();
        let found = edges(&profile, 0.25, Place::Dark);
        assert_eq!(found.len(), 4, "{found:?}");
        for (a, b) in found.iter().zip([10.0, 14.0, 18.0, 26.0]) {
            assert!((a - b).abs() < 0.1, "{found:?}");
        }
    }

    /// Dark ground, a label, a bar, the label and lighter ground.
    #[test]
    fn edges_ignore_the_ground_around_a_label() {
        let profile: Vec<f32> = [(30, 40.0), (25, 130.0), (6, 90.0), (25, 130.0), (30, 170.0)]
            .into_iter()
            .flat_map(|(n, v)| std::iter::repeat_n(v, n))
            .collect();
        for share in [0.15, 0.3] {
            let found = edges(&profile, share, Place::Dark);
            assert_eq!(found, [54.5, 60.5], "{share}");
            // Here the last edge is that of the dark ground.
            let backwards: Vec<f32> = profile.iter().rev().copied().collect();
            let found = edges(&backwards, share, Place::Dark);
            assert_eq!(found, [54.5, 60.5, 85.5], "{share}");
        }
    }

    #[test]
    fn a_flat_profile_has_no_edges() {
        assert!(edges(&[100.0; 50], 0.2, Place::Dark).is_empty());
    }
}
