//! From the costs of the characters to a text: the cheapest one whose check
//! character is right.

use super::symbol::{CODE128_START_A, in_set_g};
use super::{Barcode, Symbology, code128};

/// A barcode read from one profile.
#[derive(Debug, Clone)]
pub(super) struct Read {
    pub(super) barcode: Barcode,
    /// Outer edges of the first and the last bar, in samples. The first is
    /// the larger one when the code runs against the profile.
    pub(super) ends: (f64, f64),
    /// Width of a module, or of a narrow bar, in samples.
    pub(super) module: f32,
    /// By how much the errors of the second best text are larger, compared
    /// with those of the best one.
    pub(super) margin: f32,
    /// Mean squared error of the runs, in modules squared, or of the picture
    /// that a [`super::template`] gives.
    pub(super) error: f32,
}

impl Read {
    /// The read as one of `kinds`. An UPC-A is an EAN-13 with a zero in front.
    pub(super) fn renamed(mut self, kinds: &[Symbology]) -> Option<Self> {
        let code = &mut self.barcode;
        if code.symbology == Symbology::UpcA && !kinds.contains(&Symbology::UpcA) {
            *code = plain(Symbology::Ean13, format!("0{}", code.text));
        }
        kinds.contains(&code.symbology).then_some(self)
    }
}

/// Cheapest valid choice of characters.
pub(super) struct Choice {
    pub(super) values: Vec<u8>,
    /// Its cost, and that of the next valid choice.
    pub(super) cost: f32,
    pub(super) second: f32,
}

/// Picks one value for each place so that the sum of the costs is least and
/// `Σ weight · value ≡ target (mod modulus)`. `costs[k][v]` is infinite where
/// `v` is impossible at place `k`.
pub(super) fn cheapest(
    costs: &[Vec<f32>],
    weights: &[usize],
    modulus: usize,
    target: usize,
) -> Option<Choice> {
    let after = |sum: usize, k: usize, v: usize| (sum + weights[k] * v) % modulus;
    let possible = |k: usize| {
        let row: &Vec<f32> = &costs[k];
        row.iter().copied().enumerate().filter(|c| c.1.is_finite())
    };
    // ends[k][s]: least cost of the places from `k` on when the sum before
    // them is `s`.
    let mut ends = vec![vec![f32::INFINITY; modulus]; costs.len() + 1];
    ends[costs.len()][target % modulus] = 0.0;
    for k in (0..costs.len()).rev() {
        for sum in 0..modulus {
            ends[k][sum] = possible(k)
                .map(|(v, c)| c + ends[k + 1][after(sum, k, v)])
                .fold(f32::INFINITY, f32::min);
        }
    }
    let cost = ends[0][0];
    if !cost.is_finite() {
        return None;
    }

    // The second best leaves the best at some place: `starts` is the cost
    // before that place for every sum.
    let mut starts = vec![f32::INFINITY; modulus];
    starts[0] = 0.0;
    let mut second = f32::INFINITY;
    let mut values = Vec::with_capacity(costs.len());
    let mut at = 0;
    for k in 0..costs.len() {
        let total = |sum: usize, v: usize, c: f32| c + ends[k + 1][after(sum, k, v)];
        let best = possible(k)
            .min_by(|a, b| total(at, a.0, a.1).total_cmp(&total(at, b.0, b.1)))
            .map(|(v, _)| v)?;
        let mut next = vec![f32::INFINITY; modulus];
        for (sum, &start) in starts.iter().enumerate().filter(|s| s.1.is_finite()) {
            for (v, c) in possible(k) {
                if v != best {
                    second = second.min(start + total(sum, v, c));
                }
                let to = &mut next[after(sum, k, v)];
                *to = to.min(start + c);
            }
        }
        starts = next;
        at = after(at, k, best);
        values.push(best as u8);
    }
    Some(Choice {
        values,
        cost,
        second,
    })
}

/// Sum of the cheapest characters without regard to the check digit.
pub(super) fn unchecked(costs: &[Vec<f32>]) -> f32 {
    let least = |c: &Vec<f32>| c.iter().copied().fold(f32::INFINITY, f32::min);
    costs.iter().map(least).sum()
}

/// The best EAN-13 or UPC-A. `left[k][v]` holds the costs of digit `v` in set
/// L and of `v - 10` in set G.
pub(super) fn cheapest_ean13(left: &[Vec<f32>], right: &[Vec<f32>]) -> Option<(Barcode, f32, f32)> {
    let weights: Vec<usize> = (0..12).map(|k| if k % 2 == 0 { 3 } else { 1 }).collect();
    let set = |first: usize, k: usize| if in_set_g(first, k) { 10..20 } else { 0..10 };
    // No text that begins with this digit costs less.
    let least = |c: &[f32]| c.iter().copied().fold(f32::INFINITY, f32::min);
    let rights: f32 = right.iter().map(|c| least(c)).sum();
    let mut firsts: Vec<(f32, usize)> = (0..10)
        .map(|first| {
            let lefts = left.iter().enumerate();
            let sum: f32 = lefts.map(|(k, c)| least(&c[set(first, k)])).sum();
            (sum + rights, first)
        })
        .collect();
    firsts.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best: Option<(usize, Choice)> = None;
    for (bound, first) in firsts {
        if best.as_ref().is_some_and(|b| bound >= b.1.second) {
            break;
        }
        let mut costs: Vec<Vec<f32>> = left
            .iter()
            .enumerate()
            .map(|(k, c)| c[set(first, k)].to_vec())
            .collect();
        costs.extend_from_slice(right);
        let Some(mut choice) = cheapest(&costs, &weights, 10, 10 - first) else {
            continue;
        };
        match &mut best {
            Some((_, b)) if b.cost <= choice.cost => b.second = b.second.min(choice.cost),
            _ => {
                if let Some((_, b)) = &best {
                    choice.second = choice.second.min(b.cost);
                }
                best = Some((first, choice));
            }
        }
    }
    let (first, best) = best?;
    let barcode = text_ean13(first, &best.values);
    Some((barcode, best.cost, best.second))
}

/// The EAN-13 with these twelve digits after the first, or the UPC-A.
pub(super) fn text_ean13(first: usize, values: &[u8]) -> Barcode {
    let digits = digits_of(values);
    match first {
        0 => plain(Symbology::UpcA, digits),
        _ => plain(Symbology::Ean13, format!("{first}{digits}")),
    }
}

/// The best EAN-8 for the costs of its eight digits.
pub(super) fn cheapest_ean8(digits: &[Vec<f32>]) -> Option<(Barcode, f32, f32)> {
    let best = cheapest(digits, &[3, 1, 3, 1, 3, 1, 3, 1], 10, 0)?;
    let text = digits_of(&best.values);
    Some((plain(Symbology::Ean8, text), best.cost, best.second))
}

/// The best Code 128 for the costs of the characters from the start to the
/// check character.
pub(super) fn cheapest_code128(costs: &[Vec<f32>]) -> Option<(Barcode, f32, f32)> {
    let n = costs.len();
    let start = usize::from(CODE128_START_A);
    let costs: Vec<Vec<f32>> = costs
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let mut c = c.clone();
            // Start characters at the start and nowhere else.
            let forbidden = if k == 0 { 0..start } else { start..c.len() };
            c[forbidden].fill(f32::INFINITY);
            c
        })
        .collect();
    let mut weights: Vec<usize> = (0..n).map(|k| k.max(1)).collect();
    weights[n - 1] = 102;
    let best = cheapest(&costs, &weights, 103, 0)?;
    let (text, gs1) = code128::text_of(&best.values[..n - 1])?;
    let barcode = Barcode {
        symbology: Symbology::Code128,
        text,
        gs1,
    };
    Some((barcode, best.cost, best.second))
}

pub(super) fn plain(symbology: Symbology, text: String) -> Barcode {
    Barcode {
        symbology,
        text,
        gs1: false,
    }
}

fn digits_of(values: &[u8]) -> String {
    values.iter().map(|&v| char::from(b'0' + v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against all 3^5 choices.
    #[test]
    fn cheapest_and_second_match_brute_force() {
        let weights = [3, 1, 3, 1, 2];
        for seed in 0..50u32 {
            let costs: Vec<Vec<f32>> = (0..5u32)
                .map(|k| {
                    (0..3u32)
                        .map(|v| ((seed * 131 + k * 37 + v * 71) * 7919 % 1009) as f32)
                        .collect()
                })
                .collect();
            let mut all: Vec<(f32, Vec<u8>)> = (0..243usize)
                .map(|i| [i / 81, i / 27 % 3, i / 9 % 3, i / 3 % 3, i % 3])
                .filter(|c| c.iter().zip(weights).map(|(c, w)| c * w).sum::<usize>() % 10 == 4)
                .map(|c| {
                    let cost = c.iter().zip(&costs).map(|(&v, row)| row[v]).sum();
                    (cost, c.iter().map(|&v| v as u8).collect())
                })
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            let found = cheapest(&costs, &weights, 10, 4).unwrap();
            assert_eq!((found.cost, found.second), (all[0].0, all[1].0));
            assert_eq!(found.values, all[0].1);
        }
    }

    #[test]
    fn no_valid_choice() {
        assert!(cheapest(&[vec![0.0, 0.0]], &[2], 10, 1).is_none());
    }
}
