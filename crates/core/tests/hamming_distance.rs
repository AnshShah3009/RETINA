//! One Hamming distance for every binary descriptor in the workspace.

use cv_core::{Descriptor, KeyPoint, hamming_distance};

/// Whole words and the bytes left over must add up to the count bit by bit.
#[test]
fn the_distance_is_the_number_of_different_bits_at_every_length() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut byte = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u8
    };
    for len in 0..=70 {
        let a: Vec<u8> = (0..len).map(|_| byte()).collect();
        let b: Vec<u8> = (0..len).map(|_| byte()).collect();
        let expected = (0..len * 8)
            .filter(|i| (a[i / 8] >> (i % 8)) & 1 != (b[i / 8] >> (i % 8)) & 1)
            .count() as u32;
        assert_eq!(hamming_distance(&a, &b), expected, "length {len}");
        let descriptor = |d: &[u8]| Descriptor::new(d.to_vec(), KeyPoint::new(0.0, 0.0));
        assert_eq!(descriptor(&a).hamming_distance(&descriptor(&b)), expected);
    }
}

#[test]
fn different_lengths_are_as_far_apart_as_can_be() {
    assert_eq!(hamming_distance(&[0; 8], &[0; 32]), u32::MAX);
    assert_eq!(hamming_distance(&[], &[0]), u32::MAX);
}
