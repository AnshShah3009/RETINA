//! `alpha_composite` against `cv2.alphaComposite`, and the conversions between
//! straight and premultiplied alpha against `cv2.cvtColor`, byte for byte.
//!
//! The checksums come from OpenCV 5.1 through `fixtures/generate_alpha.py`.

use cv_imgproc::*;

const PIXELS: usize = 127 * 65;

/// `sum(byte[i] * ((i * 2654435761 + 1) mod 2^32)) mod 2^64`.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().enumerate().fold(0, |acc, (i, &b)| {
        let weight = (i as u64).wrapping_mul(2654435761).wrapping_add(1) & 0xffff_ffff;
        acc.wrapping_add(u64::from(b) * weight)
    })
}

fn noise(n: usize) -> Vec<u8> {
    let mut x = 1u32;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            (x >> 24) as u8
        })
        .collect()
}

/// Operator; background with alpha, the same premultiplied, background
/// without alpha, the same with a premultiplied overlay.
#[rustfmt::skip]
const OPERATORS: [(AlphaOperator, [u64; 4]); 13] = [
    (AlphaOperator::Clear, [0, 0, 0, 0]),
    (AlphaOperator::Source, [8972680134228794, 9005096462351871, 3368970914639874, 6762255221014294]),
    (AlphaOperator::Dest, [9008780568703146, 9039496056914059, 6779899263755859, 6779899263755859]),
    (AlphaOperator::Over, [10134022704438052, 12779022746418356, 6756382740707384, 9390643163875766]),
    (AlphaOperator::DestOver, [10142523371946804, 12771075165135472, 6779899263755859, 6779899263755859]),
    (AlphaOperator::In, [7746499698522581, 4521580440981010, 3368970914639874, 6762255221014294]),
    (AlphaOperator::DestIn, [7768647129684155, 4512132707252109, 3392757718235433, 3392757718235433]),
    (AlphaOperator::Out, [7735878487915577, 4483758191947833, 0, 0]),
    (AlphaOperator::DestOut, [7784022006055533, 4527640208386423, 3387411826067510, 3387411826067510]),
    (AlphaOperator::Atop, [8975116006180218, 8873293215343208, 6756382740707384, 9390643163875766]),
    (AlphaOperator::DestAtop, [8971481945394374, 8821937121932567, 3392757718235433, 3392757718235433]),
    (AlphaOperator::Xor, [9005704873003093, 8836155062083091, 3387411826067510, 3387411826067510]),
    (AlphaOperator::Plus, [11469442970643394, 15036960344665642, 9373297717227922, 11268149002721745]),
];

#[test]
fn every_operator_matches_opencv() {
    let pixels = noise(PIXELS * 8);
    let (overlay, background) = pixels.split_at(PIXELS * 4);
    for (operator, sums) in OPERATORS {
        for (channels, sums) in [(4, &sums[..2]), (3, &sums[2..])] {
            for (premultiplied, &sum) in [false, true].into_iter().zip(sums) {
                let background = &background[..PIXELS * channels];
                let mut dst = vec![1u8; background.len()];
                alpha_composite(overlay, background, &mut dst, operator, premultiplied).unwrap();
                assert_eq!(
                    checksum(&dst),
                    sum,
                    "{operator:?}, {channels} channels, premultiplied {premultiplied}"
                );
            }
        }
    }
}

/// Every colour byte with every alpha.
#[test]
fn premultiplied_alpha_matches_opencv() {
    let codes: Vec<u8> = (0..=255u8)
        .flat_map(|a| (0..=255u8).flat_map(move |v| [v, 255 - v, v ^ 85, a]))
        .collect();
    let mut pixels = codes.clone();
    premultiply_alpha(&mut pixels).unwrap();
    assert_eq!(checksum(&pixels), 44865895710193664);
    let mut pixels = codes;
    unpremultiply_alpha(&mut pixels).unwrap();
    assert_eq!(checksum(&pixels), 98193469001968314);
}

/// One pixel at a time gives what the whole image gives.
#[test]
fn result_does_not_depend_on_the_buffer_length() {
    let pixels = noise(23 * 8);
    let (overlay, background) = pixels.split_at(23 * 4);
    for channels in [3, 4] {
        let background = &background[..23 * channels];
        let mut whole = vec![0u8; background.len()];
        let over = AlphaOperator::Over;
        alpha_composite(overlay, background, &mut whole, over, false).unwrap();
        for i in 0..23 {
            let mut one = vec![0u8; channels];
            let pixel = &background[i * channels..][..channels];
            alpha_composite(&overlay[i * 4..][..4], pixel, &mut one, over, false).unwrap();
            assert_eq!(one, whole[i * channels..][..channels]);
        }
    }
}

#[test]
fn sizes_are_checked() {
    let over = AlphaOperator::default();
    assert_eq!(over, AlphaOperator::Over);
    assert!(alpha_composite(&[], &[], &mut [], over, false).is_ok());
    assert!(premultiply_alpha(&mut []).is_ok());
    assert!(unpremultiply_alpha(&mut [0; 7]).is_err());
    assert!(premultiply_alpha(&mut [0; 7]).is_err());
    for (overlay, background, dst) in [
        (8, 8, 6),
        (8, 7, 7),
        (7, 7, 7),
        (8, 4, 4),
        (4, 8, 8),
        (0, 4, 4),
        (4, 0, 0),
    ] {
        let (overlay, background) = (vec![0; overlay], vec![0; background]);
        let mut dst = vec![0; dst];
        assert!(alpha_composite(&overlay, &background, &mut dst, over, false).is_err());
    }
}

/// Median time for a 1920x1080 frame of noise. Run with `cargo test -p
/// cv-imgproc --test alpha_opencv_parity -- --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn time_compositing() {
    let n = 1920 * 1080;
    let pixels = noise(n * 8);
    let (overlay, background) = pixels.split_at(n * 4);
    for threads in [1, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| {
            for (channels, premultiplied) in [(3, false), (3, true), (4, false), (4, true)] {
                let background = &background[..n * channels];
                let mut dst = vec![0u8; background.len()];
                let over = AlphaOperator::Over;
                let mut times: Vec<f64> = (0..21)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        alpha_composite(overlay, background, &mut dst, over, premultiplied)
                            .unwrap();
                        start.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                println!(
                    "{threads}T {channels} channels, premultiplied {premultiplied}: {:.2} ms, best {:.2}",
                    times[10], times[0]
                );
            }
        });
    }
}
