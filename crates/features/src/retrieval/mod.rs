//! Visual-localization retrieval layer.
//!
//! This module adds the database-search half of a visual-localization system on
//! top of the existing ORB/BRIEF descriptors and matching code. It provides:
//!
//! - [`Vocabulary`]: a *vocabulary* (a set of visual words) trained with
//!   k-medians under the Hamming distance for binary descriptors, or k-means
//!   under the Euclidean distance for 128-byte SIFT descriptors.
//! - [`BowVector`]: sparse, TF-IDF weighted bag-of-words vectors with L1/L2
//!   similarity scoring.
//! - [`BowDatabase`]: an inverted-file image database that answers top-`k`
//!   similarity queries.
//! - [`LshIndex`]: a multi-table locality-sensitive hash index for fast
//!   approximate nearest-neighbour search over binary descriptors.
//!
//! All randomised operations take an explicit `seed: u64` and use a local
//! [`rand::rngs::StdRng`], so results are fully reproducible. The public
//! routines accept any descriptor type that coerces to `&[u8]` (a `Vec<u8>`,
//! `&[u8]`, or `[u8; N]`), e.g. 32-byte ORB descriptors, and never panic on
//! empty input.

mod bow;
mod database;
mod lsh;
mod vocabulary;

pub use bow::BowVector;
pub use database::BowDatabase;
pub use lsh::LshIndex;
pub use vocabulary::Vocabulary;

use cv_core::Descriptors;

/// Hamming distance between two binary descriptors.
///
/// Different lengths are not comparable. Comparing only the overlapping prefix
/// reported distance 0 for an 8-byte descriptor and a 32-byte descriptor that
/// differed in every byte the short one does not have. A mismatch returns the
/// maximum distance, which fails a ratio test and any distance threshold.
pub(crate) fn hamming_distance(a: &[u8], b: &[u8]) -> u32 {
    if a.len() != b.len() {
        return u32::MAX;
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x ^ y).count_ones())
        .sum()
}

/// Flatten a cv-core [`Descriptors`] collection into plain byte vectors.
///
/// Convenience bridge for feeding descriptors extracted by the ORB/BRIEF
/// extractors into the retrieval layer.
pub fn descriptors_to_bytes(descriptors: &Descriptors) -> Vec<Vec<u8>> {
    descriptors.iter().map(|d| d.data.clone()).collect()
}

/// Shared deterministic helpers used by the module's tests.
#[cfg(test)]
pub(crate) mod test_support {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    /// Create a deterministically seeded RNG.
    pub(crate) fn seeded(seed: u64) -> StdRng {
        StdRng::seed_from_u64(seed)
    }

    /// Generate a uniformly random `dim`-byte descriptor.
    pub(crate) fn random_descriptor(rng: &mut StdRng, dim: usize) -> Vec<u8> {
        (0..dim).map(|_| rng.random::<u8>()).collect()
    }

    /// Flip `n` random bits of `desc`, returning a perturbed copy.
    pub(crate) fn flip_bits(rng: &mut StdRng, desc: &[u8], n: usize) -> Vec<u8> {
        let mut out = desc.to_vec();
        let total_bits = out.len() * 8;
        if total_bits == 0 {
            return out;
        }
        for _ in 0..n {
            let bit = rng.random_range(0..total_bits);
            out[bit / 8] ^= 1 << (bit % 8);
        }
        out
    }
}

#[cfg(test)]
mod hamming_tests {
    use super::hamming_distance;

    #[test]
    fn mismatched_lengths_are_maximally_distant() {
        let mut long = vec![0u8; 32];
        long[31] = 0xff;
        assert_eq!(hamming_distance(&[0; 8], &long), u32::MAX);
        assert_eq!(hamming_distance(&long, &[0; 8]), u32::MAX);
        assert_eq!(hamming_distance(&[0b1111_0000], &[0b1111_1111]), 4);
    }
}
