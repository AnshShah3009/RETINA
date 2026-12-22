//! Colour conversions must give what `cv2.cvtColor` gives.
//!
//! Before these functions existed the workspace could only convert to grey.
//! Reference values come from OpenCV 5.1 (4.13 gives the same) through
//! `tests/fixtures/generate_color.py`. 8-bit results are compared byte for
//! byte through a checksum over every one of the 2^24 colours; `f32` results
//! are compared within a few units in the last place, because OpenCV's vector
//! code fuses multiply-adds.

use cv_imgproc::*;

/// `sum(byte[i] * ((i * 2654435761 + 1) mod 2^32)) mod 2^64`.
fn checksum(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().enumerate().fold(0, |acc, (i, b)| {
        let weight = (i as u64).wrapping_mul(2654435761).wrapping_add(1) & 0xffff_ffff;
        acc.wrapping_add(u64::from(b) * weight)
    })
}

/// Every colour once, in a 4096x4096 image.
fn every_colour() -> Vec<u8> {
    (0..1u32 << 24)
        .flat_map(|i| [(i >> 16) as u8, (i >> 8) as u8, i as u8])
        .collect()
}

/// Pseudo-random 32-bit values; the top bits are used.
fn noise(n: usize) -> impl Iterator<Item = u32> {
    let mut x = 1u32;
    (0..n).map(move |_| {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        x
    })
}

/// Model, checksum of RGB to it, checksum of it to RGB.
const EVERY_COLOUR: [(ColorModel, u64, u64); 10] = [
    (ColorModel::Hsv, 16266842265919903318, 10263933575311702685),
    (
        ColorModel::HsvFull,
        17635333913448469605,
        10295147007880334672,
    ),
    (ColorModel::Hls, 13996963906076913875, 13745273987746974032),
    (
        ColorModel::HlsFull,
        15363340217477823567,
        13776430315035342553,
    ),
    (ColorModel::Lab, 14892736806195225893, 11715313928087458161),
    (ColorModel::Luv, 13779468697074461967, 12195159853274288259),
    (
        ColorModel::YCrCb,
        13817050690161872550,
        13762280180962370734,
    ),
    (ColorModel::Yuv, 13816745385785882494, 13763029188680636625),
    (ColorModel::Xyz, 13953222878023371491, 13561970844739024360),
    (
        ColorModel::Oklab,
        15110964154037647677,
        10207952344547896352,
    ),
];

#[test]
fn every_8_bit_colour_matches_opencv() {
    let src = every_colour();
    let mut dst = vec![0u8; src.len()];
    for (model, there, back) in EVERY_COLOUR {
        rgb_to_model(&src, &mut dst, model, ChannelOrder::Rgb).unwrap();
        assert_eq!(checksum(dst.iter().copied()), there, "RGB to {model:?}");
        model_to_rgb(&src, &mut dst, model, ChannelOrder::Rgb).unwrap();
        assert_eq!(checksum(dst.iter().copied()), back, "{model:?} to RGB");
    }
}

const F32_RGB: [f32; 48] = [
    0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
    1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.25, 0.5, 0.75, 0.9, 0.3, 0.1, 0.02, 0.01, 0.03,
    0.001, 0.002, 0.003, 0.7, 0.71, 0.69, 0.123, 0.456, 0.789, 0.6, 0.2, 0.8,
];

/// Model, `F32_RGB` converted to it, and that converted back.
#[rustfmt::skip]
const F32_CASES: [(ColorModel, [f32; 48], [f32; 48]); 8] = [
    (ColorModel::Hsv, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.9999999, 1.0, 120.0, 0.9999999, 1.0, 240.0, 0.9999999, 1.0, 59.99999, 0.9999999, 1.0, 180.0, 0.9999999, 1.0, 300.0, 0.9999999, 1.0, 210.0, 0.6666666, 0.75, 15.0, 0.8888887, 0.9, 269.9998, 0.666664, 0.03, 210.0018, 0.6666401, 0.003, 90.00018, 0.02816898, 0.71, 210.0, 0.8441063, 0.789, 280.0, 0.7499999, 0.8], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.192093e-07, 1.192093e-07, 1.192093e-07, 1.0, 1.192093e-07, 1.192093e-07, 1.192093e-07, 1.0, 1.0, 0.9999999, 1.192093e-07, 1.192093e-07, 0.9999998, 1.0, 1.0, 1.192093e-07, 0.9999995, 0.2500001, 0.4999999, 0.75, 0.9, 0.3000001, 0.1000002, 0.01999998, 0.01000008, 0.03, 0.00100008, 0.00199998, 0.003, 0.6999999, 0.71, 0.69, 0.1230001, 0.4559999, 0.789, 0.6000003, 0.2000001, 0.8]),
    (ColorModel::Hls, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 1.0, 120.0, 0.5, 1.0, 240.0, 0.5, 1.0, 60.0, 0.5, 1.0, 180.0, 0.5, 1.0, 300.0, 0.5, 1.0, 210.0, 0.5, 0.5, 15.0, 0.5, 0.8, 270.0, 0.02, 0.5, 210.0, 0.002, 0.4999999, 90.0, 0.7, 0.0333333, 210.0, 0.456, 0.7302631, 280.0, 0.5, 0.6], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.9999998, 1.0, 1.0, 0.0, 0.9999995, 0.25, 0.4999999, 0.75, 0.9, 0.3000001, 0.1, 0.02, 0.01, 0.03, 0.001, 0.002, 0.003, 0.7, 0.71, 0.69, 0.123, 0.4559999, 0.789, 0.6000002, 0.2, 0.8]),
    (ColorModel::Lab, [0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 53.38745, 0.0, 0.0, 53.24097, 80.09375, 67.20312, 87.73804, -86.1875, 83.17188, 32.2937, 79.1875, -107.8594, 97.13745, -21.54688, 94.46875, 91.11328, -48.09375, -14.125, 60.32104, 98.23438, -60.82812, 52.02026, 0.09375, -39.35938, 53.9856, 57.1875, 58.07812, 0.9277344, 1.34375, -1.65625, 0.1098633, -0.125, -0.046875, 73.28491, -1.796875, 2.234375, 48.25439, 6.53125, -50.8125, 43.46313, 64.75, -59.78125], [0.0, 0.0, 0.0, 1.0, 1.0, 0.9999998, 0.499985, 0.4999848, 0.4999847, 1.0, 3.159464e-05, 0.0, 0.0, 1.0, 0.0003890569, 0.0001125077, 0.0, 0.9999604, 1.0, 0.9999656, 0.0003117562, 0.0, 1.0, 0.9999543, 0.9999566, 0.0, 0.99999, 0.2501024, 0.5000173, 0.7499997, 0.8984689, 0.2991313, 0.09997972, 0.0195354, 0.009785898, 0.02934624, 8.284186e-05, 0.001972371, 0.00199839, 0.6993314, 0.7090375, 0.6894647, 0.1221606, 0.4550767, 0.7870831, 0.5997645, 0.1996021, 0.7987653]),
    (ColorModel::Luv, [0.0, -0.0, -0.0, 100.0, 2.384186e-05, 9.536743e-05, 53.38896, 1.272892e-05, 0.0, 53.24059, 175.0148, 37.7521, 87.73509, -83.07742, 107.3923, 32.29567, -9.404743, -130.3395, 97.1395, 7.704753, 106.7796, 91.11329, -70.47788, -15.20261, 60.3235, 84.07484, -108.6816, 52.01801, -25.36179, -60.28022, 54.08643, 124.6531, 41.74419, 0.9487419, 0.2939507, -0.9336034, 0.1300049, -0.04423351, -0.06418081, 73.36667, -1.168709, 3.666458, 48.35597, -26.3568, -78.1742, 43.50693, 29.70867, -94.32081], [0.0, 0.0, 0.0, 1.0, 1.0, 0.999999, 0.5000002, 0.4999999, 0.4999999, 0.9999997, 0.0, 2.867978e-06, 5.717693e-06, 1.0, 0.0, 1.201252e-05, 0.0, 1.0, 0.9999997, 1.0, 0.0, 2.123507e-05, 0.9999999, 0.9999995, 1.0, 0.0, 0.9999998, 0.2500013, 0.5000001, 0.7499999, 0.8999997, 0.2999996, 0.1, 0.01998994, 0.0100024, 0.03002762, 0.00121258, 0.002301923, 0.0, 0.7, 0.7099999, 0.6899999, 0.123003, 0.4560001, 0.789, 0.6000002, 0.1999996, 0.7999999]),
    (ColorModel::YCrCb, [0.0, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.299, 0.999813, 0.331364, 0.587, 0.08146899, 0.168932, 0.114, 0.418718, 0.999704, 0.886, 0.581282, 0.0002959697, 0.701, 0.0001869755, 0.668636, 0.413, 0.918531, 0.831068, 0.45375, 0.3547262, 0.667085, 0.4566, 0.8161442, 0.2988776, 0.01527, 0.5033725, 0.5083077, 0.001815, 0.4994189, 0.5006683, 0.70473, 0.4966275, 0.4916923, 0.394395, 0.3064954, 0.7225572, 0.388, 0.651156, 0.732368], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.000238, 0.0001443346, 8.376962e-06, -0.0001989803, 0.9997185, 1.643156e-05, -3.863142e-05, 0.0001371572, 0.9999752, 1.000039, 0.999863, 2.478549e-05, -0.0002376311, 0.9998558, 0.9999916, 1.000199, 0.0002814593, 0.9999836, 0.2499309, 0.4999982, 0.7499917, 0.9001503, 0.3000592, 0.10001, 0.0200016, 0.01000419, 0.02999954, 0.0009997369, 0.001999984, 0.002999979, 0.6999984, 0.7099958, 0.6900004, 0.122908, 0.4559976, 0.7889889, 0.6000719, 0.20014, 0.7999884]),
    (ColorModel::Yuv, [0.0, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.299, 0.352892, 1.114777, 0.587, 0.211196, -0.014799, 0.114, 0.935912, 0.400022, 0.886, 0.06408797, 0.599978, 0.701, 0.647108, -0.114777, 0.413, 0.788804, 1.014799, 0.45375, 0.645755, 0.3213112, 0.4566, 0.3245528, 0.8888618, 0.01527, 0.5072471, 0.5041482, 0.001815, 0.500583, 0.4992853, 0.70473, 0.4927529, 0.4958518, 0.394395, 0.6941457, 0.2619866, 0.388, 0.702704, 0.685924], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.9998457, -7.776148e-05, 7.655263e-05, 0.0001291611, 1.000176, 0.0001502765, 2.508157e-05, -9.803456e-05, 0.9997733, 0.9999749, 1.000098, 0.0002267984, 0.000154231, 1.000078, 0.9999234, 0.9998708, -0.0001757836, 0.9998497, 0.2500448, 0.499995, 0.7499242, 0.8999024, 0.299973, 0.1000912, 0.01999893, 0.00999728, 0.02999621, 0.001000186, 0.001999987, 0.002999642, 0.7000011, 0.7100027, 0.6900038, 0.1230597, 0.4559932, 0.788899, 0.5999534, 0.1999101, 0.7998946]),
    (ColorModel::Xyz, [0.0, 0.0, 0.0, 0.950456, 1.0, 1.088754, 0.475228, 0.5, 0.544377, 0.412453, 0.212671, 0.019334, 0.35758, 0.71516, 0.119193, 0.180423, 0.072169, 0.950227, 0.770033, 0.927831, 0.138527, 0.538003, 0.787329, 1.06942, 0.592876, 0.28484, 0.969561, 0.4172205, 0.4648745, 0.7771003, 0.496524, 0.4131688, 0.1481812, 0.01723755, 0.01357009, 0.03008542, 0.001668882, 0.001859498, 0.003108401, 0.6670908, 0.7064298, 0.7538174, 0.3561419, 0.4092128, 0.8064592, 0.4633262, 0.3283698, 0.7956206], [0.0, 0.0, 0.0, 1.000001, 1.0, 0.9999995, 0.5000004, 0.5, 0.4999997, 0.9999993, -2.086163e-07, 2.067536e-07, 3.576279e-07, 1.0, -6.966293e-07, 9.536743e-07, -5.960464e-08, 1.0, 0.9999998, 1.0, -4.88013e-07, 1.311302e-06, 1.0, 0.9999994, 1.0, -2.980232e-07, 1.0, 0.2500006, 0.5000002, 0.7499998, 0.8999996, 0.2999999, 0.09999999, 0.02000002, 0.009999998, 0.03, 0.001000003, 0.002000001, 0.002999999, 0.7000005, 0.71, 0.6899997, 0.1230007, 0.4560001, 0.7889999, 0.6000006, 0.1999999, 0.8]),
    (ColorModel::Oklab, [0.0, 0.0, 0.0, 1.0, 0.0, 0.000000059604645, 0.5981807, 0.00000008940697, 0.000000029802322, 0.6279554, 0.22486293, 0.1258463, 0.8664396, -0.23388764, 0.1794985, 0.4520137, -0.032457024, -0.31152815, 0.9679827, -0.07136908, 0.19856972, 0.9053992, -0.14944366, -0.039398193, 0.70167387, 0.27456617, -0.16915601, 0.58555037, -0.039415002, -0.11150506, 0.62592953, 0.15829758, 0.118561864, 0.10372527, 0.012554705, -0.015049346, 0.052194905, -0.0024896488, -0.004445739, 0.76972276, -0.004785806, 0.006000936, 0.55603886, -0.045242935, -0.1459339, 0.5420125, 0.14972043, -0.16956756], [0.0, 0.0, 0.0, 0.99999994, 0.99999994, 0.9999997, 0.5000003, 0.49999988, 0.49999988, 0.9999998, 0.00000069789587, 0.0, 0.0, 0.99999994, 0.0, 0.000000192523, 0.0, 0.9999998, 1.0000002, 0.9999998, 0.0000023102762, 0.000013284087, 0.9999997, 0.9999998, 0.9999997, 0.000003080368, 0.9999997, 0.2500003, 0.49999994, 0.7499998, 0.9000001, 0.2999998, 0.10000033, 0.019999992, 0.010000005, 0.02999998, 0.0009999983, 0.002000001, 0.0029999968, 0.69999975, 0.7100001, 0.69000024, 0.123000614, 0.4559999, 0.78899974, 0.6, 0.20000014, 0.7999998]),
];

#[test]
fn f32_colours_match_opencv() {
    for (model, there, back) in F32_CASES {
        let mut out = [0.0f32; 48];
        rgb_to_model(&F32_RGB, &mut out, model, ChannelOrder::Rgb).unwrap();
        for (i, (got, want)) in out.iter().zip(there).enumerate() {
            // Hue in degrees and Lab or Luv coordinates reach a few hundred.
            let tol = match model {
                ColorModel::Oklab => 3e-7,
                _ => 2e-6 * want.abs().max(50.0),
            };
            assert!(
                (got - want).abs() <= tol,
                "RGB to {model:?} [{i}]: {got} vs {want}"
            );
        }
        model_to_rgb(&there, &mut out, model, ChannelOrder::Rgb).unwrap();
        for (i, (got, want)) in out.iter().zip(back).enumerate() {
            assert!(
                (got - want).abs() <= 5e-6,
                "{model:?} to RGB [{i}]: {got} vs {want}"
            );
        }
    }
}

#[test]
fn full_range_hue_is_the_same_for_f32() {
    let (mut a, mut b) = ([0.0f32; 48], [0.0f32; 48]);
    for (half, full) in [
        (ColorModel::Hsv, ColorModel::HsvFull),
        (ColorModel::Hls, ColorModel::HlsFull),
    ] {
        rgb_to_model(&F32_RGB, &mut a, half, ChannelOrder::Rgb).unwrap();
        rgb_to_model(&F32_RGB, &mut b, full, ChannelOrder::Rgb).unwrap();
        assert_eq!(a, b);
    }
}

/// Below black the cube roots are negative, above white they go on, and what
/// is not a number stays so. Values from cv2 5.1, but for the last two pixels.
#[test]
fn oklab_outside_the_gamut() {
    let src = [
        -0.5,
        0.25,
        1.5,
        2.0,
        2.0,
        2.0,
        -1.0,
        -1.0,
        -1.0,
        f32::NAN,
        0.5,
        0.5,
        f32::INFINITY,
        1.0,
        1.0,
    ];
    let mut lab = [0.0f32; 15];
    rgb_to_model(&src, &mut lab, ColorModel::Oklab, ChannelOrder::Rgb).unwrap();
    #[rustfmt::skip]
    let want = [0.63562, -0.06417787, -0.41076607, 1.7046983, 1.1920929e-7, 0.0, -0.4261664, -7.450581e-8, -2.9802322e-8];
    for (got, want) in lab.iter().zip(want) {
        assert!((got - want).abs() <= 3e-7, "{lab:?}");
    }
    assert!(lab[9..12].iter().all(|v| v.is_nan()), "{lab:?}");
    assert!(lab[12..].iter().all(|v| !v.is_finite()), "{lab:?}");

    // Light below zero is black, light above one is not cut off.
    let mut rgb = [0.0f32; 6];
    let lab = [-0.5, 0.0, 0.0, 1.5, 0.0, 0.0];
    model_to_rgb(&lab, &mut rgb, ColorModel::Oklab, ChannelOrder::Rgb).unwrap();
    for (got, want) in rgb
        .iter()
        .zip([0.0, 0.0, 0.0, 1.6963242, 1.6963241, 1.6963241])
    {
        assert!((got - want).abs() <= 3e-7, "{rgb:?}");
    }
}

#[test]
fn bgr_input_and_output_only_swaps_channels() {
    let src: Vec<u8> = noise(3 * 101).map(|v| (v >> 24) as u8).collect();
    let mut swapped = src.clone();
    swap_red_blue(&mut swapped, 3).unwrap();
    let (mut a, mut b) = (vec![0u8; src.len()], vec![0u8; src.len()]);
    for (model, ..) in EVERY_COLOUR {
        rgb_to_model(&src, &mut a, model, ChannelOrder::Rgb).unwrap();
        rgb_to_model(&swapped, &mut b, model, ChannelOrder::Bgr).unwrap();
        assert_eq!(a, b, "{model:?}");
        model_to_rgb(&src, &mut a, model, ChannelOrder::Rgb).unwrap();
        model_to_rgb(&src, &mut b, model, ChannelOrder::Bgr).unwrap();
        swap_red_blue(&mut b, 3).unwrap();
        assert_eq!(a, b, "{model:?}");
    }
}

#[test]
fn result_does_not_depend_on_the_buffer_length() {
    let src: Vec<u8> = noise(3 * 40).map(|v| (v >> 24) as u8).collect();
    let mut whole = vec![0u8; src.len()];
    for (model, ..) in EVERY_COLOUR {
        rgb_to_model(&src, &mut whole, model, ChannelOrder::Rgb).unwrap();
        for pixels in [0, 1, 7, 8, 9, 39] {
            let mut part = vec![0u8; pixels * 3];
            rgb_to_model(&src[..pixels * 3], &mut part, model, ChannelOrder::Rgb).unwrap();
            assert_eq!(part, whole[..pixels * 3], "{model:?}, {pixels} pixels");
        }
    }
}

/// Values outside the nominal range, infinities and NaN must not panic, and
/// Lab and Luv clamp RGB to `0..=1` first as OpenCV does.
#[test]
fn out_of_range_floats_do_not_panic() {
    let odd = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        -1.0,
        1e20,
        720.0,
        -400.0,
    ];
    let mut out = [0.0f32; 9];
    for (model, ..) in F32_CASES {
        rgb_to_model(&odd, &mut out, model, ChannelOrder::Rgb).unwrap();
        model_to_rgb(&odd, &mut out, model, ChannelOrder::Rgb).unwrap();
    }
    for model in [ColorModel::Lab, ColorModel::Luv] {
        let (mut far, mut near) = ([0.0f32; 3], [0.0f32; 3]);
        rgb_to_model(&[7.0, -3.0, 0.5], &mut far, model, ChannelOrder::Rgb).unwrap();
        rgb_to_model(&[1.0, 0.0, 0.5], &mut near, model, ChannelOrder::Rgb).unwrap();
        assert_eq!(far, near);
    }
}

#[test]
fn mismatched_buffers_are_errors() {
    let model = ColorModel::Hsv;
    let rgb = ChannelOrder::Rgb;
    assert!(rgb_to_model(&[0u8; 6], &mut [0u8; 3], model, rgb).is_err());
    assert!(rgb_to_model(&[0u8; 4], &mut [0u8; 4], model, rgb).is_err());
    assert!(model_to_rgb(&[0.0f32; 3], &mut [0.0f32; 6], model, rgb).is_err());
    assert!(add_alpha(&[0u8; 3], &mut [0u8; 8], 0).is_err());
    assert!(add_alpha(&[0u8; 4], &mut [0u8; 4], 0).is_err());
    assert!(drop_alpha(&[0u8; 5], &mut [0u8; 3]).is_err());
    assert!(swap_red_blue(&mut [0u8; 4], 3).is_err());
    assert!(swap_red_blue(&mut [0u8; 4], 2).is_err());
    assert!(add_alpha(&[], &mut [], 0u8).is_ok());
}

/// Layout, checksum of decoding every (Y, U, V), checksum of encoding every
/// colour.
const YUV422: [(Yuv422Layout, u64, u64); 3] = [
    (
        Yuv422Layout::Yuyv,
        13942980621201792985,
        9134152934250698942,
    ),
    (
        Yuv422Layout::Uyvy,
        13942980621201792985,
        9134151146148730122,
    ),
    (
        Yuv422Layout::Yvyu,
        13942980621201792985,
        9134155504911045266,
    ),
];

#[test]
fn yuv422_matches_opencv_for_every_value() {
    let rgb = every_colour();
    let mut frame = vec![0u8; 2 << 24];
    let mut out = vec![0u8; 3 << 24];
    let order = ChannelOrder::Rgb;
    for (layout, decoded, encoded) in YUV422 {
        for (j, group) in frame.chunks_exact_mut(4).enumerate() {
            let y = (j % 128 * 2) as u8;
            let (u, v) = ((j >> 7) as u8, (j >> 15) as u8);
            group.copy_from_slice(&match layout {
                Yuv422Layout::Yuyv => [y, u, y + 1, v],
                Yuv422Layout::Uyvy => [u, y, v, y + 1],
                Yuv422Layout::Yvyu => [y, v, y + 1, u],
            });
        }
        yuv422_to_rgb(&frame, &mut out, 4096, 4096, layout, order).unwrap();
        assert_eq!(checksum(out.iter().copied()), decoded, "{layout:?}");
        rgb_to_yuv422(&rgb, &mut frame, 4096, 4096, layout, order).unwrap();
        assert_eq!(checksum(frame.iter().copied()), encoded, "{layout:?}");
    }
}

const YUV420_ENCODED: [(Yuv420Layout, u64); 2] = [
    (Yuv420Layout::I420, 6874085063701089198),
    (Yuv420Layout::Yv12, 6874085047469132718),
];

#[test]
fn yuv420_encoding_matches_opencv() {
    let rgb = every_colour();
    let mut frame = vec![0u8; (3 << 24) / 2];
    for (layout, encoded) in YUV420_ENCODED {
        rgb_to_yuv420(&rgb, &mut frame, 4096, 4096, layout, ChannelOrder::Rgb).unwrap();
        assert_eq!(checksum(frame.iter().copied()), encoded, "{layout:?}");
    }
}

/// `cv2.cvtColor` has no code for encoding NV12 and NV21; they are the I420
/// samples in another order.
#[test]
fn nv12_and_nv21_interleave_the_i420_planes() {
    let (w, h) = (22, 6);
    let rgb: Vec<u8> = noise(w * h * 3).map(|v| (v >> 24) as u8).collect();
    let encode = |layout| {
        let mut out = vec![0u8; w * h * 3 / 2];
        rgb_to_yuv420(&rgb, &mut out, w, h, layout, ChannelOrder::Bgr).unwrap();
        out
    };
    let planar = encode(Yuv420Layout::I420);
    let (luma, chroma) = planar.split_at(w * h);
    let (u, v) = chroma.split_at(chroma.len() / 2);
    let nv12: Vec<u8> = u.iter().zip(v).flat_map(|(&u, &v)| [u, v]).collect();
    let nv21: Vec<u8> = u.iter().zip(v).flat_map(|(&u, &v)| [v, u]).collect();
    assert_eq!(encode(Yuv420Layout::Nv12), [luma, &nv12].concat());
    assert_eq!(encode(Yuv420Layout::Nv21), [luma, &nv21].concat());
}

/// A 70x6 frame of noise: the width is not a multiple of the vector length.
const YUV420_DECODED: [(Yuv420Layout, u64); 4] = [
    (Yuv420Layout::Nv12, 351005073547316),
    (Yuv420Layout::Nv21, 345309883345194),
    (Yuv420Layout::I420, 344663230924675),
    (Yuv420Layout::Yv12, 353467265338396),
];

#[test]
fn yuv420_decoding_matches_opencv() {
    let frame: Vec<u8> = noise(70 * 9).map(|v| (v >> 24) as u8).collect();
    let mut rgb = vec![0u8; 70 * 6 * 3];
    for (layout, decoded) in YUV420_DECODED {
        yuv420_to_rgb(&frame, &mut rgb, 70, 6, layout, ChannelOrder::Rgb).unwrap();
        assert_eq!(checksum(rgb.iter().copied()), decoded, "{layout:?}");
    }
}

#[test]
fn yuv_frames_of_the_wrong_size_are_errors() {
    let order = ChannelOrder::Rgb;
    let (nv12, yuyv) = (Yuv420Layout::Nv12, Yuv422Layout::Yuyv);
    assert!(yuv420_to_rgb(&[0; 6], &mut [0; 12], 2, 2, nv12, order).is_ok());
    assert!(yuv420_to_rgb(&[], &mut [], 0, 0, nv12, order).is_ok());
    assert!(yuv420_to_rgb(&[0; 5], &mut [0; 12], 2, 2, nv12, order).is_err());
    assert!(yuv420_to_rgb(&[0; 4], &mut [0; 9], 3, 1, nv12, order).is_err());
    assert!(yuv420_to_rgb(&[0; 3], &mut [0; 6], 2, 1, nv12, order).is_err());
    assert!(rgb_to_yuv420(&[0; 12], &mut [0; 7], 2, 2, nv12, order).is_err());
    assert!(yuv422_to_rgb(&[0; 4], &mut [0; 6], 2, 1, yuyv, order).is_ok());
    assert!(yuv422_to_rgb(&[0; 2], &mut [0; 3], 1, 1, yuyv, order).is_err());
    assert!(rgb_to_yuv422(&[0; 6], &mut [0; 3], 2, 1, yuyv, order).is_err());
    assert!(yuv422_to_rgb(&[0; 4], &mut [0; 6], usize::MAX - 1, 2, yuyv, order).is_err());
}

const PATTERNS: [BayerPattern; 4] = [
    BayerPattern::Rggb,
    BayerPattern::Grbg,
    BayerPattern::Gbrg,
    BayerPattern::Bggr,
];

/// Width, height, and the checksums for `u8` and `u16` noise of each pattern.
const BAYER: [(usize, usize, [(u64, u64); 4]); 7] = [
    (
        67,
        41,
        [
            (2303353699491048, 4517549272543069),
            (2253318994193927, 4506789707526416),
            (2243390670843453, 4508329113903440),
            (2293945261510444, 4529856670042757),
        ],
    ),
    (
        64,
        20,
        [
            (1068276638261514, 2110724730387038),
            (1058906466932026, 2082091094811333),
            (1066522230828742, 2106542575430533),
            (1067223538604460, 2091796229616650),
        ],
    ),
    (
        3,
        3,
        [
            (9768586562553, 17121860107664),
            (10606346914310, 17366183922697),
            (10681542191390, 16899786448161),
            (10223517988887, 16721477800092),
        ],
    ),
    (
        4,
        3,
        [
            (9148455187044, 21443357200024),
            (11050807158550, 22093108883764),
            (11222899325110, 21957575220108),
            (9102507729592, 21680314088104),
        ],
    ),
    (2, 7, [(0, 0), (0, 0), (0, 0), (0, 0)]),
    (9, 2, [(0, 0), (0, 0), (0, 0), (0, 0)]),
    (1, 1, [(0, 0), (0, 0), (0, 0), (0, 0)]),
];

#[test]
fn demosaicing_matches_opencv() {
    for (w, h, sums) in BAYER {
        let bytes: Vec<u8> = noise(w * h).map(|v| (v >> 24) as u8).collect();
        let words: Vec<u16> = noise(w * h).map(|v| (v >> 16) as u16).collect();
        let (mut rgb8, mut rgb16) = (vec![1u8; w * h * 3], vec![1u16; w * h * 3]);
        for (pattern, (sum8, sum16)) in PATTERNS.into_iter().zip(sums) {
            let order = ChannelOrder::Rgb;
            demosaic_bilinear(&bytes, &mut rgb8, w, h, pattern, order).unwrap();
            assert_eq!(checksum(rgb8.iter().copied()), sum8, "{w}x{h} {pattern:?}");
            demosaic_bilinear(&words, &mut rgb16, w, h, pattern, order).unwrap();
            let raw = rgb16.iter().flat_map(|v| v.to_le_bytes());
            assert_eq!(checksum(raw), sum16, "{w}x{h} {pattern:?} u16");
        }
    }
}

#[test]
fn demosaicing_checks_sizes() {
    let (p, o) = (BayerPattern::Rggb, ChannelOrder::Rgb);
    assert!(demosaic_bilinear::<u8>(&[], &mut [], 0, 0, p, o).is_ok());
    assert!(demosaic_bilinear(&[0u8; 9], &mut [0; 26], 3, 3, p, o).is_err());
    assert!(demosaic_bilinear(&[0u8; 9], &mut [0; 27], 3, 4, p, o).is_err());
}

/// Median time of each conversion of a 1920x1080 frame of noise. Run with
/// `cargo test -p cv-imgproc --test color_space_opencv_parity -- --ignored
/// --nocapture`.
#[test]
#[ignore = "timing"]
fn time_conversions() {
    let (w, h) = (1920, 1080);
    let src: Vec<u8> = noise(w * h * 3).map(|v| (v >> 24) as u8).collect();
    let floats: Vec<f32> = src.iter().map(|&v| f32::from(v) / 255.0).collect();
    let mut dst = vec![0u8; src.len()];
    let mut dst_f = vec![0.0f32; src.len()];
    fn median(mut f: impl FnMut()) -> f64 {
        let mut times: Vec<f64> = (0..21)
            .map(|_| {
                let start = std::time::Instant::now();
                f();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[10]
    }
    let order = ChannelOrder::Bgr;
    for threads in [1, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| {
            for (model, ..) in F32_CASES {
                let a = median(|| rgb_to_model(&src, &mut dst, model, order).unwrap());
                let b = median(|| model_to_rgb(&src, &mut dst, model, order).unwrap());
                let c = median(|| rgb_to_model(&floats, &mut dst_f, model, order).unwrap());
                let there = dst_f.clone();
                let d = median(|| model_to_rgb(&there, &mut dst_f, model, order).unwrap());
                println!("{threads}T {model:?}: u8 {a:.2} {b:.2}, f32 {c:.2} {d:.2} ms");
            }
            let mut gray = vec![0u8; w * h];
            let a = median(|| rgb_to_gray_u8(&src, &mut gray));
            println!("{threads}T gray: u8 {a:.2} ms");
            let nv12 = &src[..w * h * 3 / 2];
            let layout = Yuv420Layout::Nv12;
            let a = median(|| yuv420_to_rgb(nv12, &mut dst, w, h, layout, order).unwrap());
            let yuyv = &src[..w * h * 2];
            let layout = Yuv422Layout::Yuyv;
            let b = median(|| yuv422_to_rgb(yuyv, &mut dst, w, h, layout, order).unwrap());
            let mosaic = &src[..w * h];
            let pattern = BayerPattern::Rggb;
            let c = median(|| demosaic_bilinear(mosaic, &mut dst, w, h, pattern, order).unwrap());
            println!("{threads}T NV12 {a:.2}, YUYV {b:.2}, Bayer {c:.2} ms");
        });
    }
}
