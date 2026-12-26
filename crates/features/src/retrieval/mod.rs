//! Visual-localization retrieval layer.
//!
//! This module adds the database-search half of a visual-localization system on
//! top of the existing ORB/BRIEF descriptors and matching code. It provides:
//!
//! - [`Vocabulary`]: a *vocabulary* (a set of visual words) trained with
//!   k-medians under the Hamming distance for binary descriptors, or k-means
//!   under the Euclidean distance for 128-byte SIFT descriptors, all at once or
//!   as a tree for large ones.
//! - [`BowVector`]: sparse, TF-IDF weighted bag-of-words vectors with L1/L2
//!   similarity scoring.
//! - [`BowDatabase`]: an inverted-file image database that answers top-`k`
//!   similarity queries.
//! - [`Vlad`], [`mean_pool`], [`gem_pool`]: one vector per image, from binary,
//!   SIFT or network descriptors.
//! - [`GlobalIndex`]: the images whose vectors, from the above or from a network
//!   such as NetVLAD, are the most similar, and mutual nearest images of two sets.
//! - [`LshIndex`]: a multi-table locality-sensitive hash index for fast
//!   approximate nearest-neighbour search over binary descriptors.
//!
//! All randomised operations take an explicit `seed: u64` and use a local
//! [`rand::rngs::StdRng`], so results are fully reproducible. The public
//! routines accept any descriptor type that coerces to `&[u8]` (a `Vec<u8>`,
//! `&[u8]`, or `[u8; N]`), e.g. 32-byte ORB descriptors, and never panic on
//! empty input.
//!
//! # Which one to use
//!
//! Percent of queries whose most similar image shows the same place (within 0.5 m
//! and 30 degrees), with 1000 features per image, as the mean over five pairs of
//! TUM RGB-D recordings. The example `place_recognition` of `cv-localization`
//! measures it.
//!
//! | method | ORB | SIFT |
//! |---|---|---|
//! | [`BowDatabase::search`], 4000 words | 89 | 83 |
//! | [`BowDatabase::search`], 1000 words | 87 | 75 |
//! | [`BowDatabase::search`], tree of 32 branches and 3 levels | 86 | 83 |
//! | [`Vlad`], 64 centres | 87 | 80 |
//! | [`Vlad`], 128 centres | 86 | 83 |
//! | [`BowDatabase::query`], 4000 words | 86 | 42 |
//! | [`mean_pool`] | 55 | 42 |
//!
//! A bag of words with a [`Vocabulary::train_tree`] describes an image over twenty
//! times as fast as one with 4000 words in a row. [`Vlad`] needs a small training
//! only and gives a vector of fixed length, but searching takes longer the more
//! images there are.

mod bow;
mod database;
mod global;
mod lsh;
mod vlad;
mod vocabulary;

pub use bow::BowVector;
pub use database::BowDatabase;
pub use global::{
    DescriptorValue, GlobalIndex, MutualMatch, cosine_similarity, gem_pool, mean_pool,
};
pub use lsh::LshIndex;
pub use vlad::Vlad;
pub use vocabulary::Vocabulary;

use cv_core::Descriptors;
pub(crate) use cv_core::hamming_distance;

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
