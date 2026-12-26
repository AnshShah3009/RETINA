//! `MatchType::BruteForceL2` matches gradient-histogram descriptors by
//! Euclidean distance. With Hamming, query byte 128 is 8 bits from 127 but 1
//! bit from 0, so the far descriptor won.

use cv_core::{Descriptor, KeyPoint};
use cv_features::descriptor::Descriptors;
use cv_features::matcher::{MatchType, Matcher};

fn descs(rows: &[[u8; 4]]) -> Descriptors {
    let mut d = Descriptors::new();
    for r in rows {
        d.push(Descriptor::new(r.to_vec(), KeyPoint::new(0.0, 0.0)));
    }
    d
}

#[test]
fn l2_picks_the_numerically_nearest_descriptor() {
    let query = descs(&[[128, 10, 10, 10]]);
    let train = descs(&[[0, 10, 10, 10], [127, 10, 10, 10]]);
    let l2 = Matcher::new(MatchType::BruteForceL2).match_descriptors(&query, &train);
    assert_eq!(l2.matches[0].train_idx, 1);
    assert!((l2.matches[0].distance - 1.0).abs() < 1e-6);
    // Hamming picks the other one - which is why SIFT needs L2.
    let ham = Matcher::new(MatchType::BruteForceHamming).match_descriptors(&query, &train);
    assert_eq!(ham.matches[0].train_idx, 0);
}

fn descs_raw(rows: &[&[u8]]) -> Descriptors {
    let mut d = Descriptors::new();
    for r in rows {
        d.push(Descriptor::new(r.to_vec(), KeyPoint::new(0.0, 0.0)));
    }
    d
}

#[test]
fn cross_check_against_an_empty_train_set_does_not_panic() {
    let query = descs(&[[1, 2, 3, 4]]);
    let train = descs(&[]);
    let m = Matcher::new(MatchType::BruteForceL2)
        .with_cross_check()
        .match_descriptors(&query, &train);
    assert!(m.matches.is_empty());
}

/// An 8-byte zero descriptor against a 128-byte zero descriptor used to
/// report L2 distance 0, because `zip` stopped at the shorter slice, and then
/// to match at distance 4294967295.
#[test]
fn l2_short_zeros_against_long_zeros_is_not_a_match() {
    let query = descs_raw(&[&[0u8; 8]]);
    let train = descs_raw(&[&[0u8; 128]]);
    let kind = MatchType::BruteForceL2;
    assert_eq!(
        kind.distance(&query.descriptors[0], &train.descriptors[0]),
        u32::MAX as f32,
        "unequal lengths must take the Hamming sentinel, not a prefix distance"
    );
    let m = Matcher::new(kind).match_descriptors(&query, &train);
    assert!(m.matches.is_empty());
}

/// A longer descriptor that only shares a zero prefix must not beat a real
/// equal-length neighbor. The prefix used to look identical under `zip`.
#[test]
fn l2_prefix_lookalike_does_not_beat_equal_length_neighbor() {
    let query = descs_raw(&[&[0u8; 8]]);
    let mut lookalike = vec![0u8; 128];
    lookalike[8..].fill(255);
    let train = descs_raw(&[&lookalike, &[0u8; 8]]);
    let m = Matcher::new(MatchType::BruteForceL2).match_descriptors(&query, &train);
    assert_eq!(m.matches.len(), 1);
    assert_eq!(m.matches[0].train_idx, 1);
    assert!(m.matches[0].distance.abs() < 1e-6);
}

/// The kind decides the distance for a whole pipeline, so the lengths the
/// workspace's own extractors produce are pinned here.
#[test]
fn descriptor_kind_follows_the_extractor() {
    use cv_features::matcher::DescriptorKind;
    let of = |len: usize| DescriptorKind::of(&descs_raw(&[&vec![0u8; len]]));
    assert_eq!(of(128), DescriptorKind::Float); // SIFT
    for binary in [16, 32, 61, 64] {
        assert_eq!(of(binary), DescriptorKind::Binary, "{binary} bytes");
    }
    assert_eq!(DescriptorKind::of(&descs_raw(&[])), DescriptorKind::Binary);
}

/// The cross-check asks for the reverse winner of surviving matches only. That
/// has to give what the definition gives, ties included: small random values
/// produce many equal distances.
#[test]
fn cross_check_equals_its_definition() {
    let mut state = 7u64;
    let mut set = |n: usize| {
        let mut d = Descriptors::new();
        for _ in 0..n {
            let row = (0..4)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 60) as u8 % 5
                })
                .collect();
            d.push(Descriptor::new(row, KeyPoint::new(0.0, 0.0)));
        }
        d
    };
    let (query, train) = (set(61), set(47));
    let pairs = |m: Matcher, a: &Descriptors, b: &Descriptors| -> Vec<(i32, i32)> {
        m.match_descriptors(a, b)
            .matches
            .iter()
            .map(|m| (m.query_idx, m.train_idx))
            .collect()
    };
    let l2 = || Matcher::new(MatchType::BruteForceL2);
    for ratio in [None, Some(0.9f32)] {
        let with = |m: Matcher| match ratio {
            Some(r) => m.with_ratio_test(r),
            None => m,
        };
        let reverse = pairs(l2(), &train, &query);
        let expected: Vec<_> = pairs(with(l2()), &query, &train)
            .into_iter()
            .filter(|&(q, t)| reverse.contains(&(t, q)))
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(
            pairs(with(l2()).with_cross_check(), &query, &train),
            expected
        );
    }
}
