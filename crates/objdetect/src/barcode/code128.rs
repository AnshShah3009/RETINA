//! The code sets of Code 128: character values to text and back.

use super::symbol::CODE128_START_A;
use cv_core::{Error, Result};

const SHIFT: u8 = 98;
const TO_C: u8 = 99;
const TO_B: u8 = 100;
const TO_A: u8 = 101;
const FNC1: u8 = 102;

/// Ends a GS1 field; stands for an FNC1 inside the text.
const GROUP_SEPARATOR: u8 = 0x1d;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Set {
    A,
    B,
    C,
}

/// The text of a symbol and whether it is GS1 data. `values` begin with the
/// start character and end before the check character. `None` when a value
/// has no meaning at its place.
pub(super) fn text_of(values: &[u8]) -> Option<(String, bool)> {
    let (&start, data) = values.split_first()?;
    let mut set = match start.checked_sub(CODE128_START_A)? {
        0 => Set::A,
        1 => Set::B,
        2 => Set::C,
        _ => return None,
    };
    let gs1 = data.first() == Some(&FNC1);
    let mut text = String::new();
    // FNC4 adds 128 to the next character, twice in a row to all that follow.
    let (mut high_next, mut high) = (false, false);
    let mut shifted = false;
    for &v in &data[usize::from(gs1)..] {
        let current = match (set, std::mem::take(&mut shifted)) {
            (Set::A, true) => Set::B,
            (Set::B, true) => Set::A,
            (set, _) => set,
        };
        let ascii = match (current, v) {
            (_, FNC1) => {
                text.push(char::from(GROUP_SEPARATOR));
                continue;
            }
            (Set::C, 0..=99) => {
                text.push(char::from(b'0' + v / 10));
                text.push(char::from(b'0' + v % 10));
                continue;
            }
            (Set::A, 64..=95) => v - 64,
            (Set::A, 0..=63) | (Set::B, 0..=95) => v + 32,
            // FNC3 and FNC2 are messages to the reading device.
            (Set::A | Set::B, 96 | 97) => continue,
            (Set::A | Set::B, SHIFT) => {
                shifted = true;
                continue;
            }
            (Set::A, TO_A) | (Set::B, TO_B) => {
                if std::mem::take(&mut high_next) {
                    high = !high;
                } else {
                    high_next = true;
                }
                continue;
            }
            (_, TO_C) => {
                set = Set::C;
                continue;
            }
            (_, TO_B) => {
                set = Set::B;
                continue;
            }
            (_, TO_A) => {
                set = Set::A;
                continue;
            }
            _ => return None,
        };
        let upper = high != std::mem::take(&mut high_next);
        text.push(char::from(if upper { ascii + 128 } else { ascii }));
    }
    Some((text, gs1))
}

/// Start, data and check characters of the shortest symbol for `text`.
pub(super) fn values_of(text: &str, gs1: bool) -> Result<Vec<u8>> {
    if text.is_empty() || !text.is_ascii() {
        return Err(Error::InvalidInput(
            "Code 128 needs a text of ASCII characters".into(),
        ));
    }
    let bytes = text.as_bytes();
    // cost[i][s]: characters needed for the rest from `i` on in set `s`, and
    // the set of the next step and whether only this step is made in it.
    let sets = [Set::A, Set::B, Set::C];
    let mut cost = vec![[(0usize, (0usize, false)); 3]; bytes.len() + 1];
    for i in (0..bytes.len()).rev() {
        let used = sets.map(|set| step(set, &bytes[i..], gs1).map(|(used, _)| used));
        for s in 0..3 {
            // Sets A and B borrow single characters from each other.
            let borrowed = (s < 2).then(|| (1 - s, true));
            cost[i][s] = (0..3)
                .map(|t| (t, false))
                .chain(borrowed)
                .filter_map(|(t, once)| {
                    let after = if once { s } else { t };
                    let rest = cost[i + used[t]?][after].0;
                    Some((1 + usize::from(t != s) + rest, (t, once)))
                })
                .min_by_key(|&(c, (t, once))| (c, once, t != s, t != 1))
                .unwrap_or((usize::MAX / 4, (s, false)));
        }
    }

    let mut set = (0..3)
        .min_by_key(|&s| (cost[0][s].0, s != 1))
        .unwrap_or_default();
    let mut values = vec![CODE128_START_A + set as u8];
    if gs1 {
        values.push(FNC1);
    }
    let mut i = 0;
    while i < bytes.len() {
        let (next, once) = cost[i][set].1;
        if once {
            values.push(SHIFT);
        } else if next != set {
            values.push([TO_A, TO_B, TO_C][next]);
            set = next;
        }
        let Some((used, value)) = step(sets[next], &bytes[i..], gs1) else {
            break;
        };
        values.push(value);
        i += used;
    }
    values.push(check_character(&values));
    Ok(values)
}

/// The check character that follows `values`.
fn check_character(values: &[u8]) -> u8 {
    let sum = values
        .iter()
        .enumerate()
        .fold(0, |sum, (i, &v)| (sum + i.max(1) * usize::from(v)) % 103);
    sum as u8
}

/// Bytes at the front of `rest` that one character of `set` holds, and its
/// value.
fn step(set: Set, rest: &[u8], gs1: bool) -> Option<(usize, u8)> {
    match (set, rest) {
        (_, [GROUP_SEPARATOR, ..]) if gs1 => Some((1, FNC1)),
        (Set::A, [c @ 0..=31, ..]) => Some((1, c + 64)),
        (Set::A, [c @ 32..=95, ..]) | (Set::B, [c @ 32..=127, ..]) => Some((1, c - 32)),
        (Set::C, [a @ b'0'..=b'9', b @ b'0'..=b'9', ..]) => Some((2, (a - b'0') * 10 + b - b'0')),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worked example of ISO/IEC 15417 and Wikipedia: "PJJ123C" in set A
    /// has the check character 54.
    #[test]
    fn check_character_of_the_textbook_example() {
        assert_eq!(check_character(&[103, 48, 42, 42, 17, 18, 19, 35]), 54);
    }

    #[test]
    fn shortest_mix_of_code_sets() {
        // Start C, two pairs, check: digits in pairs.
        assert_eq!(values_of("1234", false).unwrap()[..3], [105, 12, 34]);
        // Six digits at the end are worth the change of set: B "ab", C, 3 pairs.
        assert_eq!(
            values_of("ab123456", false).unwrap()[..7],
            [104, 65, 66, 99, 12, 34, 56]
        );
        // Two digits between letters are not.
        assert_eq!(values_of("a12b", false).unwrap().len(), 6);
        // One control character between small letters is borrowed from set A.
        assert_eq!(
            values_of("a\tb", false).unwrap()[..5],
            [104, 65, 98, 73, 66]
        );
        assert_eq!(values_of("01123456", true).unwrap()[..2], [105, 102]);
        assert!(values_of("", false).is_err());
        assert!(values_of("é", false).is_err());
    }

    #[test]
    fn text_survives_the_round_trip() {
        let all: String = (0..128u8).map(char::from).collect();
        for (text, gs1) in [
            (all.as_str(), false),
            ("x\t00\ty", false),
            ("10ABC\u{1d}2112", true),
        ] {
            let values = values_of(text, gs1).unwrap();
            let (back, is_gs1) = text_of(&values[..values.len() - 1]).unwrap();
            assert_eq!((back.as_str(), is_gs1), (text, gs1));
        }
    }

    /// Shift, FNC4 once and FNC4 twice, by hand from the tables of the
    /// standard.
    #[test]
    fn shift_and_high_characters() {
        // Set A: shift, then 65 of set B is 'a'; back in A, 65 is control-A.
        assert_eq!(text_of(&[103, 98, 65, 65]).unwrap().0, "a\u{1}");
        // Set B: FNC4 (100) and 'i' (73) is 105 + 128 = 'é'.
        assert_eq!(text_of(&[104, 100, 73, 73]).unwrap().0, "éi");
        assert_eq!(text_of(&[104, 100, 100, 73, 73, 100, 73]).unwrap().0, "ééi");
        // Set C has no value 103.
        assert!(text_of(&[105, 103]).is_none());
    }
}
