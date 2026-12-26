//! Reading a profile by the widths of its light and dark runs.

use super::decode::{Read, cheapest_code128, cheapest_ean8, cheapest_ean13, plain, unchecked};
use super::symbol::*;
use super::{Barcode, Symbology};
use std::ops::Range;
use std::sync::LazyLock;

/// Least light run on both sides of a code in modules. The standards ask for
/// 7 to 11, prints often have less; no run inside a code is as wide.
const QUIET: f32 = 4.5;

/// Largest mean squared error of a run, in modules squared.
const MOST_ERROR: f32 = 0.12;

/// Expected error of a run on a clean image; keeps margins finite.
const FLOOR: f32 = 0.01;

/// Most that the characters may cost more than others that fail the check, in
/// units of the usual error of a run. A right text reaches 12 at worst; a
/// clear print of a number with a wrong check digit begins at 6 and mostly has
/// more than 20.
const MOST_REPAIR: f32 = 8.0;

/// Most edges in a profile that are looked at. The time grows with the
/// number of possible starts.
const MOST_EDGES: usize = 1500;

/// Every barcode along a profile with the given edges, in both directions.
/// The first edge goes from light to dark.
pub(super) fn read(edges: &[f32], samples: usize, kinds: &[Symbology]) -> Vec<Read> {
    let edges = &edges[..edges.len().min(MOST_EDGES) / 2 * 2];
    let last = samples as f32 - 1.0;
    let backwards: Vec<f32> = edges.iter().rev().map(|e| last - e).collect();
    let mut found = read_forwards(edges, kinds);
    found.extend(
        read_forwards(&backwards, kinds)
            .into_iter()
            .map(|read| Read {
                ends: (f64::from(last) - read.ends.0, f64::from(last) - read.ends.1),
                ..read
            }),
    );
    found
}

fn read_forwards(edges: &[f32], kinds: &[Symbology]) -> Vec<Read> {
    let wanted = |kind: Symbology| kinds.contains(&kind);
    let ean13 = wanted(Symbology::Ean13) || wanted(Symbology::UpcA);
    let ean8 = wanted(Symbology::Ean8);
    let (code128, code39) = (wanted(Symbology::Code128), wanted(Symbology::Code39));
    let mut found = Vec::new();
    let mut start = 0;
    while start < edges.len() {
        let read = None
            .or_else(|| ean13.then(|| read_ean(edges, start, 60))?)
            .or_else(|| ean8.then(|| read_ean(edges, start, 44))?)
            .or_else(|| code128.then(|| read_code128(edges, start))?)
            .or_else(|| code39.then(|| read_code39(edges, start))?)
            .and_then(|(count, read)| Some((count, read.renamed(kinds)?)));
        match read {
            Some((count, read)) => {
                found.push(read);
                start += count;
            }
            None => start += 2,
        }
    }
    found
}

/// Whether the light runs around the edges `code` are quiet zones.
fn is_quiet(edges: &[f32], code: &Range<usize>, module: f32) -> bool {
    let before = code.start == 0 || edges[code.start] - edges[code.start - 1] > QUIET * module;
    before && quiet_after(edges, code.end, module)
}

fn quiet_after(edges: &[f32], end: usize, module: f32) -> bool {
    end >= edges.len() || edges[end] - edges[end - 1] > QUIET * module
}

/// Widths of the runs between edges.
fn widths(edges: &[f32]) -> Vec<f32> {
    edges.windows(2).map(|e| e[1] - e[0]).collect()
}

/// Runs scaled to a sum of `modules`, and the squared distance of `pattern`.
///
/// Ink that has run, light that has bloomed and blur widen all dark runs or
/// all light ones, so half of the error is measured between edges of the same
/// kind, which such a change moves together.
fn distance(runs: &[f32], modules: f32, pattern: impl Iterator<Item = f32>) -> f32 {
    let scale = modules / runs.iter().sum::<f32>();
    let (mut own, mut pairs) = (0.0, 0.0);
    let mut before = 0.0;
    for (i, (r, p)) in runs.iter().zip(pattern).enumerate() {
        let off = r * scale - p;
        own += off * off;
        if i > 0 {
            pairs += (off + before) * (off + before);
        }
        before = off;
    }
    0.3 * own + 0.7 * pairs
}

/// A read from the costs of the best text without regard to the check
/// character, of the best and of the second best valid one, summed over `runs`,
/// if the error is small and the check character agrees.
fn finish(
    barcode: Barcode,
    (free, cost, second): (f32, f32, f32),
    runs: usize,
    ends: (f32, f32),
    modules: f32,
) -> Option<Read> {
    let error = cost / runs as f32;
    let repair = (cost - free) / (free / runs as f32 + FLOOR);
    (error < MOST_ERROR && repair < MOST_REPAIR).then(|| Read {
        barcode,
        ends: (f64::from(ends.0), f64::from(ends.1)),
        module: (ends.1 - ends.0) / modules,
        margin: (second - cost) / (error + FLOOR),
        error,
    })
}

/// Runs of the ten digits in the sets L and R, then in set G.
static EAN_RUNS: LazyLock<[[f32; 4]; 20]> = LazyLock::new(|| {
    std::array::from_fn(|v| {
        let mut runs = EAN_DIGITS[v % 10].map(f32::from);
        if v >= 10 {
            runs.reverse();
        }
        runs
    })
});

/// Largest perspective along a code: half of the logarithm of the module's
/// width at one end over that at the other. A tilt of 60 degrees seen from
/// twice the width of the code gives 0.45.
const MOST_PERSPECTIVE: f32 = 0.7;

/// The edges of an EAN without perspective, which shifts the middle guard
/// that begins at edge `middle`. `None` when it is far off.
fn seen_straight(e: &[f32], middle: usize) -> Option<Vec<f32>> {
    let (from, length) = (e[0], e[e.len() - 1] - e[0]);
    let guard = e[middle..middle + 6].iter().sum::<f32>() / 6.0;
    let share = (guard - from) / length;
    let scale = (1.0 - share) / share;
    let straight = |x: f32| {
        let t = (x - from) / length;
        from + length * t * scale / (1.0 - t + t * scale)
    };
    (scale.ln().abs() < MOST_PERSPECTIVE).then(|| e.iter().map(|&x| straight(x)).collect())
}

/// An EAN with `count` edges (60 for EAN-13, 44 for EAN-8) that begins at
/// edge `start`.
fn read_ean(edges: &[f32], start: usize, count: usize) -> Option<(usize, Read)> {
    let code = start..start + count;
    let e = edges.get(code.clone())?;
    let digits = (count - 12) / 8;
    let modules = (14 * digits + 11) as f32;
    let module = (e[count - 1] - e[0]) / modules;
    if !is_quiet(edges, &code, module) {
        return None;
    }
    let middle = 3 + 4 * digits;
    let runs = widths(&seen_straight(e, middle)?);
    // Dark guard bars against light ones: how much wider bars look. Each run
    // is corrected by it.
    let guards = || (0..3).chain(middle..middle + 5).chain(count - 4..count - 1);
    let mean = |dark: bool, n: f32| {
        let of_kind = guards().filter(|i| (i % 2 == 0) == dark);
        of_kind.map(|i| runs[i]).sum::<f32>() / n
    };
    let (dark, light) = (mean(true, 6.0), mean(false, 5.0));
    let gain = (dark - light) / 2.0;
    if !(0.5..1.6).contains(&((dark + light) / 2.0 / module)) || gain.abs() > 0.7 * module {
        return None;
    }
    let runs: Vec<f32> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| if i % 2 == 0 { r - gain } else { r + gain })
        .collect();
    if guards().any(|i| !(0.3..2.0).contains(&(runs[i] / module))) {
        return None;
    }

    let costs = |from: usize, sets: usize| -> Option<Vec<Vec<f32>>> {
        (0..digits)
            .map(|k| {
                let r = &runs[from + 4 * k..from + 4 * k + 4];
                let width = r.iter().sum::<f32>() / module;
                (5.0..9.5).contains(&width).then(|| {
                    (0..10 * sets)
                        .map(|v| distance(r, 7.0, EAN_RUNS[v].into_iter()))
                        .collect()
                })
            })
            .collect()
    };
    let right = costs(middle + 5, 1)?;
    let left = costs(3, if digits == 6 { 2 } else { 1 })?;
    let free = unchecked(&left) + unchecked(&right);
    let (barcode, cost, second) = if digits == 6 {
        cheapest_ean13(&left, &right)?
    } else {
        cheapest_ean8(&[left, right].concat())?
    };
    let read = finish(
        barcode,
        (free, cost, second),
        8 * digits,
        (e[0], e[count - 1]),
        modules,
    )?;
    Some((count, read))
}

/// Fewest characters of a Code 128: start, one of data, check.
const LEAST_CODE128: usize = 3;

fn read_code128(edges: &[f32], start: usize) -> Option<(usize, Read)> {
    let costs_at = |from: usize| -> Option<Vec<f32>> {
        let runs = widths(edges.get(from..from + 7)?);
        Some(
            CODE128
                .iter()
                .map(|p| distance(&runs, 11.0, p.iter().map(|&p| f32::from(p))))
                .collect(),
        )
    };
    let e = edges.get(start..start + 7)?;
    let module = (e[6] - e[0]) / 11.0;
    if start > 0 && edges[start] - edges[start - 1] < QUIET * module {
        return None;
    }
    // Cheap test before all patterns are compared.
    let runs = widths(e);
    let is_start = CODE128[usize::from(CODE128_START_A)..]
        .iter()
        .any(|p| distance(&runs, 11.0, p.iter().map(|&p| f32::from(p))) < 6.0 * MOST_ERROR);
    if !is_start {
        return None;
    }
    let mut costs = Vec::new();
    let mut width = e[6] - e[0];
    for n in 0.. {
        let at = start + 6 * n;
        let here = edges.get(at + 6)? - edges[at];
        // Characters are equally wide, up to perspective.
        if !(0.75..1.33).contains(&(here / width)) {
            return None;
        }
        width = here;
        if let Some(e) = edges.get(at..at + 8)
            && n >= LEAST_CODE128
            && quiet_after(edges, at + 8, width / 11.0)
        {
            let stop = CODE128_STOP.map(f32::from).into_iter();
            if distance(&widths(e), 13.0, stop) < 7.0 * MOST_ERROR {
                let (barcode, cost, second) = cheapest_code128(&costs)?;
                let ends = (edges[start], e[7]);
                return Some((
                    6 * n + 8,
                    finish(
                        barcode,
                        (unchecked(&costs), cost, second),
                        6 * n,
                        ends,
                        (11 * n + 13) as f32,
                    )?,
                ));
            }
        }
        let here = costs_at(at)?;
        if here.iter().copied().fold(f32::INFINITY, f32::min) > 12.0 * MOST_ERROR {
            return None;
        }
        costs.push(here);
    }
    None
}

/// Widths of a wide run of Code 39 that are tried; the standard allows 2 to 3
/// narrow ones.
const WIDE: [f32; 3] = [2.0, 2.5, 3.0];

/// The runs of each Code 39 character for each width in [`WIDE`], scaled to a
/// sum of 12.
static CODE39_RUNS: LazyLock<[[[f32; 9]; 44]; 3]> = LazyLock::new(|| {
    WIDE.map(|wide| {
        std::array::from_fn(|c| {
            let scale = 12.0 / (6.0 + 3.0 * wide);
            std::array::from_fn(|i| scale * if code39_wide(c, i) { wide } else { 1.0 })
        })
    })
});

/// Cheapest and second cheapest Code 39 character for nine runs.
fn code39_character(runs: &[f32], patterns: &[[f32; 9]; 44]) -> (usize, f32, f32) {
    let mut best = (0, f32::INFINITY, f32::INFINITY);
    for (c, p) in patterns.iter().enumerate() {
        let d = distance(runs, 12.0, p.iter().copied());
        if d < best.1 {
            best = (c, d, best.1);
        } else if d < best.2 {
            best.2 = d;
        }
    }
    best
}

fn read_code39(edges: &[f32], start: usize) -> Option<(usize, Read)> {
    let first = widths(edges.get(start..start + 10)?);
    let narrow = first.iter().sum::<f32>() / 13.5;
    if start > 0 && edges[start] - edges[start - 1] < QUIET * narrow {
        return None;
    }
    let patterns = CODE39_RUNS.iter().min_by(|a, b| {
        let star = |p: &[[f32; 9]; 44]| distance(&first, 12.0, p[CODE39_STAR].into_iter());
        star(a).total_cmp(&star(b))
    })?;
    let mut text = String::new();
    let (mut cost, mut margin) = (0.0, f32::INFINITY);
    let mut width = edges[start + 9] - edges[start];
    for n in 0.. {
        let at = start + 10 * n;
        let e = edges.get(at..at + 10)?;
        let here = e[9] - e[0];
        if !(0.75..1.33).contains(&(here / width)) {
            return None;
        }
        width = here;
        let (c, d, second) = code39_character(&widths(e), patterns);
        if d > 9.0 * MOST_ERROR {
            return None;
        }
        cost += d;
        margin = margin.min(second - d);
        if (n == 0) != (c == CODE39_STAR) {
            if n < 2 || c != CODE39_STAR || !quiet_after(edges, at + 10, width / 13.5) {
                return None;
            }
            let barcode = plain(Symbology::Code39, text);
            let ends = (edges[start], e[9]);
            let read = finish(
                barcode,
                (cost, cost, cost + margin),
                9 * (n + 1),
                ends,
                13.5 * (n + 1) as f32,
            )?;
            return Some((10 * n + 10, read));
        }
        if n > 0 {
            text.push(char::from(CODE39_CHARS[c]));
        }
        // The light gap before the next character.
        if edges.get(at + 10)? - e[9] > 0.35 * width {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::BarcodeEncoder;
    use super::*;

    /// Edges of a symbol with 3 samples per module, bars widened by `gain`
    /// samples, squeezed towards the right by up to a fifth.
    fn edges_of(symbology: Symbology, text: &str, gain: f32) -> (Vec<f32>, usize) {
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        let modules = symbol.modules();
        let n = modules.len() as f32;
        let place = |i: usize| {
            let x = i as f32;
            30.0 + 3.0 * x * (1.0 - 0.1 * x / n)
        };
        let mut edges = vec![place(0) - gain / 2.0];
        for i in 1..modules.len() {
            if modules[i] != modules[i - 1] {
                edges.push(place(i) + if modules[i] { -gain } else { gain } / 2.0);
            }
        }
        edges.push(place(modules.len()) + gain / 2.0);
        (edges, (3.0 * n) as usize + 60)
    }

    #[test]
    fn reads_every_kind_in_both_directions() {
        for (symbology, text) in [
            (Symbology::Ean13, "4006381333931"),
            (Symbology::UpcA, "036000291452"),
            (Symbology::Ean8, "96385074"),
            (Symbology::Code128, "RETINA-128 v5"),
            (Symbology::Code39, "CODE 39/$+%"),
        ] {
            for gain in [-0.8, 0.0, 0.8] {
                let (edges, samples) = edges_of(symbology, text, gain);
                let last = samples as f32 - 1.0;
                let backwards: Vec<f32> = edges.iter().rev().map(|e| last - e).collect();
                for (edges, turned) in [(edges, false), (backwards, true)] {
                    let found = read(&edges, samples, Symbology::ALL);
                    assert_eq!(found.len(), 1, "{symbology:?} gain {gain}");
                    assert_eq!(found[0].barcode, plain(symbology, text.into()));
                    assert_eq!(found[0].ends.0 > found[0].ends.1, turned);
                }
            }
        }
    }

    /// Modules shrink from 4.6 to 2 samples along the code, as on a label
    /// that is tilted by 60 degrees.
    #[test]
    fn reads_ean_in_strong_perspective() {
        for (symbology, text) in [
            (Symbology::Ean13, "4006381333931"),
            (Symbology::Ean8, "96385074"),
        ] {
            let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
            let modules = symbol.modules();
            let n = modules.len();
            let ratio = 4.6f32 / 2.0;
            let place = |i: usize| {
                let t = i as f32 / n as f32;
                30.0 + 3.0 * n as f32 * t * ratio.sqrt() / (1.0 - t + t * ratio.sqrt())
            };
            let dark = |i: usize| i < n && modules[i];
            let edges: Vec<f32> = (0..=n)
                .filter(|&i| dark(i) != (i > 0 && dark(i - 1)))
                .map(place)
                .collect();
            let found = read(&edges, 3 * n + 60, Symbology::ALL);
            assert_eq!(found.len(), 1, "{symbology:?}");
            assert_eq!(found[0].barcode, plain(symbology, text.into()));
        }
    }

    #[test]
    fn needs_a_quiet_zone_and_all_edges() {
        let (edges, samples) = edges_of(Symbology::Ean13, "4006381333931", 0.0);
        assert!(read(&edges[2..], samples, Symbology::ALL).is_empty());
        let mut crowded = vec![edges[0] - 9.0, edges[0] - 6.0];
        crowded.extend(&edges);
        assert!(read(&crowded, samples, Symbology::ALL).is_empty());
        assert!(read(&[], samples, Symbology::ALL).is_empty());
    }
}
