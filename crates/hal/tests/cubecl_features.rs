//! The CubeCL feature kernels against OpenCV and the CPU backend.
//!
//! The OpenCV values are those of 4.13 and 5.1, for the inputs [`noise`] and the helpers
//! built on it generate. The CPU comparison then covers sizes and arguments
//! that are awkward for the kernels.
//!
//! Every check runs on the wgpu runtime, and on CUDA as well when the build
//! links it (`--features cubecl-cuda`) and the machine has a device.
//!
//! The ignored `timings_*` tests print how these kernels compare with the
//! hand-written WGSL ones:
//!
//!   cargo test -p cv-hal --features cubecl-cuda --test cubecl_features \
//!     -- --ignored --nocapture --test-threads 1

#![cfg(feature = "cubecl")]

use std::hint::black_box;
use std::time::{Duration, Instant};

use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_core::{CpuTensor, Descriptor, FeatureMatch, KeyPoint, Storage, Tensor, TensorShape};
use cv_hal::context::{ComputeContext, StereoMatchMethod, StereoMatchParams, TemplateMatchMethod};
use cv_hal::cpu::template_match::match_template_f64;
use cv_hal::cpu::{CpuBackend, canny_opencv};
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
use cv_hal::gpu_kernels::cubecl_features as feat;
use cv_hal::gpu_kernels::cubecl_launch as launch;
use cv_hal::gpu_kernels::cubecl_proto as proto;
use cv_hal::tensor_ext::TensorToGpu;

/// Every runtime this build and machine offer: wgpu always, a missing wgpu
/// adapter being a failure, and CUDA when it is linked and present.
fn runtimes() -> Vec<(&'static str, AdvancedContext)> {
    let wgpu = cubecl::Device::Wgpu(WgpuDevice::default());
    let mut all = vec![("wgpu", AdvancedContext::from_device(&wgpu))];
    match cubecl::Device::cuda(0) {
        Ok(cuda) => all.push(("cuda", AdvancedContext::from_device(&cuda))),
        Err(e) => println!("CUDA not covered: {e}"),
    }
    all
}

/// Deterministic bytes (xorshift32).
fn noise(seed: u32, n: usize) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as u8
        })
        .collect()
}

/// An `h x w` image of `edge x edge` squares of one grey level each, as
/// `fixtures/cubecl_features/generate.py` makes it.
fn blocks(seed: u32, h: usize, w: usize, edge: usize) -> Vec<f32> {
    let cols = w.div_ceil(edge);
    let values = noise(seed, h.div_ceil(edge) * cols);
    (0..h * w)
        .map(|i| values[i / w / edge * cols + i % w / edge] as f32)
        .collect()
}

/// `(height, width)` that are awkward for a tiled kernel: one pixel, one row,
/// one column, too small for a window, around a tile of 32, and several tiles.
const SIZES: [(usize, usize); 11] = [
    (1, 1),
    (1, 40),
    (40, 1),
    (6, 20),
    (7, 7),
    (31, 33),
    (32, 32),
    (33, 65),
    (38, 39),
    (97, 70),
    (64, 131),
];

fn image(ctx: &AdvancedContext, data: &[f32], h: usize, w: usize) -> TensorHandle {
    proto::tensor_from_slice(ctx.client(), data, vec![h, w]).unwrap()
}

/// Fails unless both hold the same values to the bit, any NaN being equal to
/// any other.
fn assert_same(got: &[f32], want: &[f32], w: usize, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    let wrong = got.iter().zip(want).filter(|&(&a, &b)| !same(a, b)).count();
    if let Some(at) = got.iter().zip(want).position(|(&a, &b)| !same(a, b)) {
        panic!(
            "{label}: {wrong} of {} differ, first at x {} y {}: {} instead of {}",
            got.len(),
            at % w,
            at / w,
            got[at],
            want[at]
        );
    }
}

fn cpu_tensor<T: Clone + Copy + std::fmt::Debug + 'static>(
    data: Vec<T>,
    h: usize,
    w: usize,
) -> CpuTensor<T> {
    Tensor::from_vec(data, TensorShape::new(1, h, w)).unwrap()
}

/// Median times in milliseconds of contenders that take turns, so that a
/// neighbour's load on the machine falls on all of them.
fn race(rounds: usize, contenders: &mut [(String, Box<dyn FnMut() + '_>)]) {
    let mut times = vec![Vec::new(); contenders.len()];
    for (_, run) in contenders.iter_mut() {
        // Compiles the kernels and fills the allocators.
        run();
        run();
    }
    for _ in 0..rounds {
        for ((_, run), times) in contenders.iter_mut().zip(&mut times) {
            let start = Instant::now();
            run();
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    for ((name, _), times) in contenders.iter().zip(&mut times) {
        times.sort_by(f64::total_cmp);
        println!(
            "  {name:<14} median {:>9.3} ms, 10th percentile {:>9.3} ms",
            times[rounds / 2],
            times[rounds / 10]
        );
    }
}

// ============================================================================
// Descriptor matching
// ============================================================================

/// `n_query` descriptors of `bytes` noise bytes, and `n_train` more in which
/// every third query appears again with two bytes changed.
fn descriptor_sets(bytes: usize, n_query: usize, n_train: usize) -> (Vec<u8>, Vec<u8>) {
    let query = noise(7, n_query * bytes);
    let mut train = noise(11, n_train * bytes);
    for i in (0..n_query).step_by(3) {
        let j = (i * 7 + 3) % n_train;
        let copy = &mut train[j * bytes..(j + 1) * bytes];
        copy.copy_from_slice(&query[i * bytes..(i + 1) * bytes]);
        copy[i % bytes] ^= 0x2d;
        copy[(i * 5 + 1) % bytes] ^= 0x81;
    }
    (query, train)
}

fn hamming(
    ctx: &AdvancedContext,
    query: &[u8],
    train: &[u8],
    bytes: usize,
    ratio: f32,
) -> Vec<FeatureMatch> {
    let q = feat::binary_descriptors(ctx, query, query.len() / bytes).unwrap();
    let t = feat::binary_descriptors(ctx, train, train.len() / bytes).unwrap();
    feat::match_descriptors(ctx, &q, &t, ratio).unwrap().matches
}

fn floats(ctx: &AdvancedContext, data: &[f32], dims: usize) -> TensorHandle {
    proto::tensor_from_slice(ctx.client(), data, vec![data.len() / dims, dims]).unwrap()
}

/// `(train index, best distance, second-best distance)` per query, from
/// `cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(query, train, k=2)`.
type Nearest<D> = &'static [(i32, D, D)];

#[rustfmt::skip]
const HAMMING: [(usize, Nearest<u32>); 2] = [
    (32, &[
        (3, 6, 109), (31, 106, 112), (32, 106, 108), (24, 6, 110), (8, 114, 114), (19, 108, 108),
        (45, 6, 112), (26, 111, 111), (42, 105, 114), (66, 6, 108), (17, 105, 110), (29, 110, 110),
        (17, 6, 110), (36, 109, 113), (67, 106, 112), (38, 6, 109), (60, 111, 112), (64, 110, 114),
        (59, 6, 112), (8, 110, 110),
    ]),
    (61, &[
        (3, 6, 209), (69, 212, 217), (64, 211, 214), (24, 6, 214), (34, 224, 226), (45, 218, 218),
        (45, 6, 216), (3, 223, 226), (32, 225, 225), (66, 6, 220), (31, 221, 224), (6, 199, 220),
    ]),
];

/// The same with `cv2.NORM_L2` on the bytes divided by 256, as `f32`.
#[rustfmt::skip]
const EUCLIDEAN: [(usize, Nearest<f32>); 2] = [
    (128, &[
        (3, 0.501_614_8, 4.063_705_4), (35, 4.103_966_7, 4.218_896_4), (31, 3.995_939, 4.061_775),
        (24, 0.514_588_24, 4.029_902_5), (7, 4.092_089, 4.141_063_7), (46, 3.985_950_7, 4.005_32),
        (45, 0.510_539_53, 4.021_763), (31, 4.144_003, 4.220_673_6), (1, 4.161_804_7, 4.277_112),
        (66, 0.502_830_15, 4.135_815), (35, 4.045_072, 4.093_755_7), (3, 4.333_890_4, 4.370_193),
    ]),
    // Ten dimensions: not a whole number of four-component vectors.
    (10, &[
        (28, 0.466_204_02, 0.501_614_8), (48, 0.466_890_84, 0.855_299_3),
        (21, 0.605_002_34, 0.653_372_1), (24, 0.509_342_67, 0.675_137_4),
        (19, 0.832_956_85, 0.842_283_9), (47, 0.737_505_8, 0.740_077_2),
        (45, 0.526_315_57, 0.694_598_9), (48, 0.772_539_3, 0.797_898_77),
        (4, 0.837_514_94, 1.042_946_8), (66, 0.524_223_98, 0.576_181_83),
        (10, 0.636_383_2, 0.662_141_1), (33, 0.726_047_8, 0.879_799_9),
    ]),
];

/// The matches that pass the ratio test, from OpenCV's two nearest.
fn passing(nearest: impl Iterator<Item = (i32, f32, f32)>, ratio: f32) -> Vec<FeatureMatch> {
    nearest
        .enumerate()
        .filter(|(_, (_, best, second))| *best <= ratio * *second)
        .map(|(q, (train, best, _))| FeatureMatch::new(q as i32, train, best))
        .collect()
}

#[test]
fn hamming_matches_opencv() {
    for (rt, ctx) in runtimes() {
        for (bytes, nearest) in HAMMING {
            let (query, train) = descriptor_sets(bytes, nearest.len(), 70);
            for (ratio, found) in [(0.5, nearest.len().div_ceil(3)), (1.0, nearest.len())] {
                let nearest = nearest
                    .iter()
                    .map(|&(i, best, second)| (i, best as f32, second as f32));
                let want = passing(nearest, ratio);
                assert_eq!(want.len(), found);
                let got = hamming(&ctx, &query, &train, bytes, ratio);
                assert_eq!(got, want, "{rt}: {bytes} bytes, ratio {ratio}");
            }
        }
    }
}

#[test]
fn euclidean_matches_opencv() {
    for (rt, ctx) in runtimes() {
        for (dims, nearest) in EUCLIDEAN {
            let (query, train) = descriptor_sets(dims, nearest.len(), 70);
            let to_float = |v: Vec<u8>| v.iter().map(|&b| b as f32 / 256.0).collect::<Vec<_>>();
            let query = floats(&ctx, &to_float(query), dims);
            let train = floats(&ctx, &to_float(train), dims);
            for ratio in [0.5, 0.9, 1.0] {
                let want = passing(nearest.iter().copied(), ratio);
                let got = feat::match_descriptors_l2(&ctx, &query, &train, ratio).unwrap();
                assert_eq!(got.matches.len(), want.len(), "{rt}: {dims}, ratio {ratio}");
                for (g, w) in got.matches.iter().zip(&want) {
                    assert_eq!((g.query_idx, g.train_idx), (w.query_idx, w.train_idx));
                    assert!(
                        (g.distance - w.distance).abs() < 1e-6 * w.distance.max(1.0),
                        "{rt}: {dims} dimensions: {g:?} vs {w:?}"
                    );
                }
            }
        }
    }
}

/// Every length around a word and a vector, one that a shared tile holds only
/// 16 of, one that is read without a tile, and set sizes around the 64 units
/// and the tile. 700 of the long descriptors take several launches.
#[test]
fn hamming_agrees_with_the_cpu() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        for bytes in [1, 3, 4, 5, 16, 17, 32, 61, 128, 1024, 1030] {
            for (nq, nt) in [(1, 1), (9, 2), (64, 64), (65, 129), (5, 700)] {
                let (query, train) = descriptor_sets(bytes, nq, nt);
                let q = cpu_tensor(query.clone(), nq, bytes);
                let t = cpu_tensor(train.clone(), nt, bytes);
                for ratio in [0.0, 0.8, f32::NAN] {
                    let want = cpu.match_descriptors(&q, &t, ratio).unwrap().matches;
                    let got = hamming(&ctx, &query, &train, bytes, ratio);
                    assert_eq!(got, want, "{rt}: {bytes} bytes, {nq}x{nt}, ratio {ratio}");
                }
            }
        }
    }
}

/// Two train descriptors equal to the query are ambiguous, one is not, and a
/// tie goes to the smaller index.
#[test]
fn ambiguous_matches_are_dropped() {
    let q = [1u8, 2, 3, 4];
    let far = [0xffu8; 4];
    let sets: [(&[[u8; 4]], Option<i32>); 5] = [
        (&[q, far, q], None),
        (&[far, q], Some(1)),
        (&[q], Some(0)),
        (&[far], Some(0)),
        (&[far, far], None),
    ];
    for (rt, ctx) in runtimes() {
        for (train, want) in sets {
            let got = hamming(&ctx, &q, train.as_flattened(), 4, 0.8);
            let found: Vec<i32> = got.iter().map(|m| m.train_idx).collect();
            assert_eq!(found, Vec::from_iter(want), "{rt}: train {train:?}");

            let as_float = |v: &[u8]| v.iter().map(|&b| b as f32).collect::<Vec<_>>();
            let query = floats(&ctx, &as_float(&q), 4);
            let train = floats(&ctx, &as_float(train.as_flattened()), 4);
            let got = feat::match_descriptors_l2(&ctx, &query, &train, 0.8).unwrap();
            let found: Vec<i32> = got.matches.iter().map(|m| m.train_idx).collect();
            assert_eq!(found, Vec::from_iter(want), "{rt}: L2");
        }
        let tie = hamming(&ctx, &q, [far, far].as_flattened(), 4, 1.0);
        assert_eq!(tie[0].train_idx, 0, "{rt}");
    }
}

/// A NaN component makes every distance of its descriptor NaN: it is never
/// the nearest, on either side.
#[test]
fn nan_descriptors_match_nothing() {
    for (rt, ctx) in runtimes() {
        let query = floats(&ctx, &[0.0, 0.0, 0.0, f32::NAN, 5.0, 5.0], 2);
        let train = floats(&ctx, &[f32::NAN, 0.0, 1.0, 0.0, 9.0, 9.0], 2);
        let got = feat::match_descriptors_l2(&ctx, &query, &train, 1.0).unwrap();
        let found: Vec<_> = got
            .matches
            .iter()
            .map(|m| (m.query_idx, m.train_idx, m.distance))
            .collect();
        assert_eq!(found, [(0, 1, 1.0), (2, 2, 32f32.sqrt())], "{rt}");
    }
}

#[test]
fn matching_takes_empty_sets_and_rejects_bad_ones() {
    for (rt, ctx) in runtimes() {
        let four = feat::binary_descriptors(&ctx, &noise(1, 32), 4).unwrap();
        for (bytes, count) in [(0, 0), (0, 5)] {
            let none = feat::binary_descriptors(&ctx, &noise(1, bytes), count).unwrap();
            for (q, t) in [(&none, &four), (&four, &none), (&none, &none)] {
                let got = feat::match_descriptors(&ctx, q, t, 0.8).unwrap();
                assert!(got.matches.is_empty(), "{rt}");
            }
        }
        let longer = feat::binary_descriptors(&ctx, &noise(1, 48), 4).unwrap();
        let float = floats(&ctx, &[1.0; 8], 2);
        assert!(feat::match_descriptors(&ctx, &four, &longer, 0.8).is_err());
        assert!(feat::match_descriptors(&ctx, &four, &float, 0.8).is_err());
        assert!(feat::match_descriptors_l2(&ctx, &four, &four, 0.8).is_err());
        assert!(feat::binary_descriptors(&ctx, &noise(1, 33), 4).is_err());
        assert!(feat::binary_descriptors(&ctx, &noise(1, 33), 0).is_err());
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_match_descriptors() {
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    for (bytes, n) in [(32, 2000), (32, 10000), (61, 10000)] {
        println!("Hamming, {n} x {n} descriptors of {bytes} bytes");
        let (query, train) = descriptor_sets(bytes, n, n);
        let sets: Vec<_> = runtimes
            .iter()
            .map(|(_, ctx)| {
                [&query, &train].map(|set| feat::binary_descriptors(ctx, set, n).unwrap())
            })
            .collect();
        let [q, t] =
            [&query, &train].map(|set| cpu_tensor(set.clone(), n, bytes).to_gpu_ctx(wgsl).unwrap());
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), [q, t]) in runtimes.iter().zip(&sets) {
            let run = move || {
                black_box(feat::match_descriptors(ctx, q, t, 0.8).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        contenders.push((
            "WGSL".into(),
            Box::new(|| {
                black_box(wgsl.match_descriptors(&q, &t, 0.8).unwrap());
            }),
        ));
        race(20, &mut contenders);
    }
    for n in [2000, 5000] {
        println!("Euclidean, {n} x {n} descriptors of 128 floats (no WGSL kernel)");
        let (query, train) = descriptor_sets(128, n, n);
        let sets = [query, train].map(|s| s.iter().map(|&b| b as f32).collect::<Vec<_>>());
        let sets: Vec<_> = runtimes
            .iter()
            .map(|(_, ctx)| sets.each_ref().map(|set| floats(ctx, set, 128)))
            .collect();
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), [q, t]) in runtimes.iter().zip(&sets) {
            let run = move || {
                black_box(feat::match_descriptors_l2(ctx, q, t, 0.8).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        race(20, &mut contenders);
    }
}

// ============================================================================
// FAST
// ============================================================================

include!("fixtures/cubecl_features/fast_cv2.rs");

/// The image `fast_cv2.rs` was made from.
fn fast_image() -> (Vec<f32>, usize, usize) {
    let (h, w) = (37, 41);
    let data = blocks(9, h, w, 4)
        .iter()
        .zip(noise(3, h * w))
        .map(|(&v, n)| (v / 2.0).floor() + (n / 8) as f32)
        .collect();
    (data, h, w)
}

#[test]
fn fast_finds_the_corners_of_opencv() {
    let (data, h, w) = fast_image();
    for (rt, ctx) in runtimes() {
        let img = image(&ctx, &data, h, w);
        for (threshold, want) in [
            (10.0, FAST_CV2_10),
            (30.0, FAST_CV2_30),
            (60.0, FAST_CV2_60),
        ] {
            let out = feat::fast_detect(&ctx, &img, threshold, false).unwrap();
            let scores = proto::tensor_to_slice(ctx.client(), &out).unwrap();
            let got: Vec<_> = (0..h * w)
                .filter(|&i| scores[i] > 0.0)
                .map(|i| (i % w, i / w))
                .collect();
            assert_eq!(got, want, "{rt}: threshold {threshold}");

            let found = feat::extract_keypoints(&ctx, &out).unwrap();
            let at: Vec<_> = found.iter().map(|k| (k.x as usize, k.y as usize)).collect();
            assert_eq!(at, want, "{rt}: extracted, threshold {threshold}");
        }
    }
}

/// Score maps are sums in a fixed order, so they have to be the CPU's to the
/// bit, also for fractional pixels, a negative threshold, which makes every
/// flat pixel a corner of score 0, and pixels that are NaN or infinite.
#[test]
fn fast_scores_agree_with_the_cpu() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            let whole = blocks(h as u32 + 1, h, w, 5);
            let fractional: Vec<f32> = whole
                .iter()
                .zip(noise(w as u32 + 1, h * w))
                .map(|(v, n)| v / 255.0 + n as f32 / 4096.0)
                .collect();
            let mut broken = whole.clone();
            for (i, v) in broken.iter_mut().enumerate() {
                match i % 97 {
                    13 => *v = f32::NAN,
                    40 => *v = f32::INFINITY,
                    _ => {}
                }
            }
            for (name, data, thresholds) in [
                (
                    "whole",
                    whole,
                    vec![0.0, 20.0, -5.0, f32::NAN, f32::INFINITY],
                ),
                ("fractional", fractional, vec![0.05, 0.2]),
                ("NaN", broken, vec![20.0]),
            ] {
                let img = image(&ctx, &data, h, w);
                let on_cpu = cpu_tensor(data, h, w);
                for threshold in thresholds {
                    for nms in [false, true] {
                        let want = cpu.fast_detect(&on_cpu, threshold, nms).unwrap();
                        let out = feat::fast_detect(&ctx, &img, threshold, nms).unwrap();
                        let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
                        let label = format!("{rt} {name} {h}x{w} threshold {threshold} nms {nms}");
                        assert_same(&got, want.storage.as_slice().unwrap(), w, &label);
                    }
                }
            }
        }
    }
}

/// More keypoints than come back with the count, none, and scores that are
/// not positive.
#[test]
fn keypoints_come_out_in_row_major_order() {
    for (rt, ctx) in runtimes() {
        for (h, w) in [(1, 1), (90, 101), (240, 231)] {
            for keep in [0, 3, 1] {
                let scores: Vec<f32> = (0..h * w)
                    .map(|i| match i % 7 {
                        0 => -1.0,
                        1 => f32::NAN,
                        2 => 0.0,
                        _ if keep > 0 && i % keep == 0 => 1.0 + i as f32,
                        _ => 0.0,
                    })
                    .collect();
                let found = feat::extract_keypoints(&ctx, &image(&ctx, &scores, h, w)).unwrap();
                let got: Vec<_> = found.iter().map(|k| (k.x, k.y, k.response)).collect();
                let want: Vec<_> = (0..h * w)
                    .filter(|&i| scores[i] > 0.0)
                    .map(|i| ((i % w) as f32, (i / w) as f32, scores[i]))
                    .collect();
                assert_eq!(got, want, "{rt}: {h}x{w}, one in {keep}");
                assert!(keep != 1 || h != 240 || got.len() > 16384);
                assert!(found.iter().all(|k| k.size == 7.0 && k.angle == -1.0));
            }
        }
    }
}

// ============================================================================
// ORB
// ============================================================================

include!("fixtures/cubecl_features/orb_cv2.rs");

/// The image `orb_cv2.rs` was made from.
const ORB_SIZE: (usize, usize) = (80, 96);

fn orb_pattern() -> Vec<[f32; 4]> {
    ORB_PATTERN.iter().map(|p| p.map(|c| c as f32)).collect()
}

/// `circular_patch_half_widths` of `cv-features`' ORB.
fn half_widths(half_patch: i32) -> Vec<i64> {
    let r = half_patch.max(0) as usize;
    let diagonal = r as f64 * std::f64::consts::FRAC_1_SQRT_2;
    let mut widths = vec![0i64; r + 1];
    for (dy, width) in widths.iter_mut().enumerate() {
        if dy as f64 <= diagonal + 1.0 {
            let squared = (r * r - dy * dy) as f64;
            *width = squared.sqrt().round_ties_even() as i64;
        }
    }
    let mut mirrored = 0;
    for dy in (diagonal.ceil() as usize..=r).rev() {
        while mirrored < r && widths[mirrored] == widths[mirrored + 1] {
            mirrored += 1;
        }
        widths[dy] = mirrored as i64;
        mirrored += 1;
    }
    widths
}

/// The angle `Orb::compute_orientations` of `cv-features` finds.
fn cpu_orientation(img: &[f32], (h, w): (usize, usize), kp: &KeyPoint, patch_size: i32) -> f64 {
    let (x, y) = (kp.x as i32 as i64, kp.y as i32 as i64);
    let (mut m10, mut m01) = (0i64, 0i64);
    let half_patch = (patch_size / 2) as i64;
    let widths = half_widths(patch_size / 2);
    for dy in -half_patch..=half_patch {
        let u = widths[dy.unsigned_abs() as usize];
        for dx in -u..=u {
            let (px, py) = (x + dx, y + dy);
            if (0..w as i64).contains(&px) && (0..h as i64).contains(&py) {
                let v = img[(py * w as i64 + px) as usize] as u8 as i64;
                m10 += v * dx;
                m01 += v * dy;
            }
        }
    }
    (m01 as f64).atan2(m10 as f64).to_degrees()
}

/// The descriptor `compute_orb_descriptor` of `cv-features` computes.
fn cpu_descriptor(
    img: &[f32],
    (h, w): (usize, usize),
    kp: &KeyPoint,
    pattern: &[[f32; 4]],
    patch_size: i32,
) -> Option<Vec<u8>> {
    let (cx, cy) = (kp.x as i32, kp.y as i32);
    let half = patch_size / 2;
    let (h, w) = (h as i32, w as i32);
    if half < 2 || cx < half || cx >= w - half || cy < half || cy >= h - half {
        return None;
    }
    let angle = kp.angle.to_radians();
    let (cos, sin) = (angle.cos() as f32, angle.sin() as f32);
    let sample = |x: f32, y: f32| {
        let px = cx + (cos * x - sin * y).round() as i32;
        let py = cy + (sin * x + cos * y).round() as i32;
        let inside = px >= 0 && px < w && py >= 0 && py < h;
        inside.then(|| img[(py * w + px) as usize])
    };
    let mut data = vec![0u8; pattern.len().div_ceil(8)];
    for (i, &[x1, y1, x2, y2]) in pattern.iter().enumerate() {
        if let (Some(a), Some(b)) = (sample(x1, y1), sample(x2, y2))
            && a < b
        {
            data[i / 8] |= 1 << (i % 8);
        }
    }
    Some(data)
}

/// `cv2.ORB` on one pyramid level. OpenCV's `fastAtan2` is good to a few
/// tenths of a degree, so the descriptors are taken at its own angles.
#[test]
fn orb_matches_opencv() {
    let (h, w) = ORB_SIZE;
    let sharp = blocks(5, h, w, 5);
    let blurred: Vec<f32> = include_bytes!("fixtures/cubecl_features/orb_blurred_96x80.raw")
        .iter()
        .map(|&v| v as f32)
        .collect();
    let keypoints: Vec<KeyPoint> = ORB_CV2
        .iter()
        .map(|&(x, y, angle, _)| KeyPoint::new(x, y).with_angle(angle))
        .collect();
    for (rt, ctx) in runtimes() {
        let img = image(&ctx, &sharp, h, w);
        let angles = feat::orb_orientations(&ctx, &img, &keypoints, 31).unwrap();
        for (got, kp) in angles.iter().zip(&keypoints) {
            let off = (got - kp.angle).rem_euclid(360.0);
            assert!(off.min(360.0 - off) < 0.3, "{rt}: {got} at {kp:?}");
        }
        let img = image(&ctx, &blurred, h, w);
        let got = feat::orb_descriptors(&ctx, &img, &keypoints, &orb_pattern(), 31).unwrap();
        assert_eq!(got.descriptors.len(), ORB_CV2.len(), "{rt}");
        for (d, (x, y, _, want)) in got.descriptors.iter().zip(ORB_CV2) {
            assert_eq!(d.data, want, "{rt}: ({x}, {y})");
        }
    }
}

/// Keypoints on, near and outside every border, at whole angles, where the
/// rotated pattern lands next to halves, and at others.
fn scattered_keypoints(h: usize, w: usize, n: usize) -> Vec<KeyPoint> {
    let at = noise(77, 4 * n);
    at.chunks(4)
        .enumerate()
        .map(|(i, r)| {
            let x = (r[0] as f64 / 255.0 * (w as f64 + 12.0) - 6.0).floor();
            let y = (r[1] as f64 / 255.0 * (h as f64 + 12.0) - 6.0).floor();
            let angle = match i % 3 {
                0 => (r[2] % 12) as f64 * 30.0,
                1 => (r[2] % 8) as f64 * 45.0,
                _ => r[2] as f64 * 1.4 + r[3] as f64 / 300.0 - 180.0,
            };
            KeyPoint::new(x + (i % 2) as f64 * 0.75, y).with_angle(angle)
        })
        .collect()
}

#[test]
fn orb_agrees_with_the_cpu_to_the_bit() {
    let (h, w) = (90, 131);
    let data: Vec<f32> = noise(21, h * w).iter().map(|&v| v as f32).collect();
    let keypoints = scattered_keypoints(h, w, 700);
    let scaled = |patch: i32| -> Vec<[f32; 4]> {
        let scale = patch as f32 / 31.0;
        ORB_PATTERN
            .iter()
            .map(|p| p.map(|c| c as f32 * scale))
            .collect()
    };
    for (rt, ctx) in runtimes() {
        let img = image(&ctx, &data, h, w);
        for patch in [0, 1, 2, 5, 16, 31, 48, 75] {
            let got = feat::orb_orientations(&ctx, &img, &keypoints, patch as usize).unwrap();
            let want: Vec<f64> = keypoints
                .iter()
                .map(|kp| cpu_orientation(&data, (h, w), kp, patch))
                .collect();
            assert_eq!(got, want, "{rt}: patch {patch}");
        }
        for (patch, pairs) in [
            (31, 256),
            (31, 12),
            (31, 100),
            (24, 256),
            (40, 256),
            (3, 256),
        ] {
            let pattern = &scaled(patch)[..pairs];
            let got =
                feat::orb_descriptors(&ctx, &img, &keypoints, pattern, patch as usize).unwrap();
            let want: Vec<(KeyPoint, Vec<u8>)> = keypoints
                .iter()
                .filter_map(|kp| {
                    cpu_descriptor(&data, (h, w), kp, pattern, patch).map(|d| (*kp, d))
                })
                .collect();
            assert_eq!(got.descriptors.len(), want.len(), "{rt}: patch {patch}");
            for (g, (kp, data)) in got.descriptors.iter().zip(&want) {
                assert_eq!((g.keypoint.x, g.keypoint.y), (kp.x, kp.y));
                assert_eq!(&g.data, data, "{rt}: patch {patch}, {pairs} pairs, {kp:?}");
            }
        }
    }
}

#[test]
fn detectors_take_empty_input_and_reject_bad_input() {
    for (rt, ctx) in runtimes() {
        let client = ctx.client();
        let kp = [KeyPoint::new(3.0, 3.0)];
        for shape in [vec![0, 5], vec![5, 0], vec![1, 0, 0]] {
            let empty = proto::tensor_from_slice(client, &[], shape.clone()).unwrap();
            let out = feat::fast_detect(&ctx, &empty, 10.0, true).unwrap();
            assert_eq!(out.shape()[..], shape, "{rt}");
            assert!(feat::extract_keypoints(&ctx, &empty).unwrap().is_empty());
            assert_eq!(
                feat::orb_orientations(&ctx, &empty, &kp, 31).unwrap(),
                [0.0]
            );
            let got = feat::orb_descriptors(&ctx, &empty, &kp, &orb_pattern(), 31).unwrap();
            assert!(got.descriptors.is_empty());
        }
        let colour = proto::tensor_from_slice(client, &[0.0; 27], vec![3, 3, 3]).unwrap();
        let words = feat::binary_descriptors(&ctx, &noise(1, 64), 4).unwrap();
        for bad in [&colour, &words] {
            assert!(feat::fast_detect(&ctx, bad, 10.0, true).is_err());
            assert!(feat::extract_keypoints(&ctx, bad).is_err());
            assert!(feat::orb_orientations(&ctx, bad, &kp, 31).is_err());
            assert!(feat::orb_descriptors(&ctx, bad, &kp, &orb_pattern(), 31).is_err());
        }
        let img = image(&ctx, &[1.0; 64], 8, 8);
        assert!(
            feat::orb_orientations(&ctx, &img, &[], 31)
                .unwrap()
                .is_empty()
        );
        assert!(feat::orb_orientations(&ctx, &img, &kp, 1000).is_err());
        assert!(feat::orb_descriptors(&ctx, &img, &kp, &[], 5).is_err());
        assert!(feat::orb_descriptors(&ctx, &img, &kp, &[[f32::NAN; 4]], 5).is_err());
        assert!(feat::orb_descriptors(&ctx, &img, &kp, &[[0.0; 4]; 257], 5).is_err());
        // A keypoint nowhere near the image.
        let far = [KeyPoint::new(1e300, -1e300)];
        assert_eq!(feat::orb_orientations(&ctx, &img, &far, 31).unwrap(), [0.0]);
    }
}

// ============================================================================
// Non-maximum suppression
// ============================================================================

include!("fixtures/cubecl_features/nms_cv2.rs");

#[test]
fn nms_finds_the_peaks_of_opencv() {
    let (h, w) = (37, 41);
    let data: Vec<f32> = noise(21, h * w)
        .iter()
        .zip(noise(22, h * w))
        .map(|(&a, b)| a as f32 * 256.0 + b as f32)
        .collect();
    for (rt, ctx) in runtimes() {
        let img = image(&ctx, &data, h, w);
        for (size, peaks) in [(3, PEAKS_CV2_3), (5, PEAKS_CV2_5), (9, PEAKS_CV2_9)] {
            // An even window has the radius of the next odd one.
            for size in [size - 1, size] {
                let out = feat::nms(&ctx, &img, 40000.0, size).unwrap();
                let mut want = vec![0.0; h * w];
                for &(x, y) in peaks {
                    want[y * w + x] = data[y * w + x];
                }
                let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
                assert_same(&got, &want, w, &format!("{rt}: window {size}"));
            }
        }
    }
}

#[test]
fn nms_agrees_with_the_cpu() {
    for (rt, ctx) in runtimes() {
        for (i, (h, w)) in SIZES.into_iter().enumerate() {
            // Few levels, so that equal values share a window.
            let mut data: Vec<f32> = noise(50 + i as u32, h * w)
                .iter()
                .map(|v| (v / 16) as f32 - 4.0)
                .collect();
            if i % 2 == 1 {
                data[h * w / 2] = f32::NAN;
                data[h * w / 3] = f32::INFINITY;
                data[h * w / 5] = f32::NEG_INFINITY;
            }
            let img = image(&ctx, &data, h, w);
            for size in [0, 1, 3, 6, 11, 500, usize::MAX] {
                for threshold in [f32::NEG_INFINITY, 0.0, 9.0, f32::NAN] {
                    // The CPU walks the whole window, inside the image or not.
                    let window = size.min(301);
                    let want = CpuBackend::new()
                        .unwrap()
                        .nms(&cpu_tensor(data.clone(), h, w), threshold, window)
                        .unwrap();
                    let out = feat::nms(&ctx, &img, threshold, size).unwrap();
                    let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
                    let label = format!("{rt}: {h}x{w}, window {size}, threshold {threshold}");
                    assert_same(&got, want.storage.as_slice().unwrap(), w, &label);
                }
            }
        }
    }
}

fn box_set(ctx: &AdvancedContext, data: &[f32]) -> TensorHandle {
    proto::tensor_from_slice(ctx.client(), data, vec![data.len() / 5, 5]).unwrap()
}

fn cpu_nms_boxes(data: &[f32], threshold: f32) -> Vec<usize> {
    CpuBackend::new()
        .unwrap()
        .nms_boxes(&cpu_tensor(data.to_vec(), data.len() / 5, 5), threshold)
        .unwrap()
}

#[test]
fn nms_boxes_keeps_the_boxes_of_opencv() {
    let data: Vec<f32> = noise(31, 5 * 120)
        .chunks_exact(5)
        .enumerate()
        .flat_map(|(i, b)| {
            let (x, y) = (b[0] as f32 * 0.5, b[1] as f32 * 0.5);
            let (w, h) = (20.0 + b[2] as f32 / 8.0, 20.0 + b[3] as f32 / 8.0);
            [
                x,
                y,
                x + w,
                y + h,
                (b[4] as f32 * 256.0 + i as f32) / 65536.0,
            ]
        })
        .collect();
    for (rt, ctx) in runtimes() {
        let boxes = box_set(&ctx, &data);
        for (threshold, want) in [(0.1, BOXES_CV2_1), (0.3, BOXES_CV2_3), (0.6, BOXES_CV2_6)] {
            let got = feat::nms_boxes(&ctx, &boxes, threshold).unwrap();
            assert_eq!(got, want, "{rt}: threshold {threshold}");
        }
    }
}

/// Boxes on a coarse grid with few distinct scores: equal scores, overlaps
/// that hit a threshold of a simple fraction exactly, and copies.
fn coarse_boxes(seed: u32, n: usize) -> Vec<f32> {
    noise(seed, 5 * n)
        .chunks_exact(5)
        .flat_map(|b| {
            let [x, y, w, h, s] = [b[0] % 64, b[1] % 32, b[2] % 9, b[3] % 9, b[4] % 32];
            [x, y, x + w, y + h, s].map(f32::from)
        })
        .collect()
}

#[test]
fn nms_boxes_agrees_with_the_cpu() {
    let mut odd = coarse_boxes(63, 300);
    // Boxes turned inside out, not finite, tiny and huge, and a NaN score.
    let strange: [[f32; 5]; 12] = [
        [5.0, 5.0, 1.0, 1.0, 40.0],
        [5.0, 1.0, 1.0, 5.0, 39.0],
        [1.0, 1.0, 5.0, 5.0, 38.0],
        [0.0, 0.0, f32::INFINITY, 4.0, 37.0],
        [f32::NAN, 0.0, 4.0, 4.0, 36.0],
        [0.0, 0.0, 1e-22, 1e-22, 35.0],
        [0.0, 0.0, 1e-22, 1e-22, 34.0],
        [-1e20, -1e20, 1e20, 1e20, 33.0],
        [-1e20, -1e20, 1e20, 0.9e20, 32.0],
        [0.0, 0.0, 1.0, 1.0, f32::NAN],
        [0.0, 0.0, 1.0, 1.0, f32::INFINITY],
        [0.0, 0.0, 1.0, 1.0, f32::NEG_INFINITY],
    ];
    for (i, b) in strange.iter().enumerate() {
        odd[i * 60..i * 60 + 5].copy_from_slice(b);
    }
    for (rt, ctx) in runtimes() {
        // Up to 256 the host does the work.
        for n in [1, 2, 33, 256, 257, 288, 289, 700] {
            let data = coarse_boxes(60 + n as u32, n);
            for threshold in [0.0, 0.2, 0.25, 1.0 / 3.0, 0.5, 0.9, 1.0] {
                let got = feat::nms_boxes(&ctx, &box_set(&ctx, &data), threshold).unwrap();
                let want = cpu_nms_boxes(&data, threshold);
                assert_eq!(got, want, "{rt}: {n} boxes, threshold {threshold}");
            }
        }
        for threshold in [-0.5, 0.0, 0.3, 0.5, 2.0, f32::NAN, f32::INFINITY] {
            let got = feat::nms_boxes(&ctx, &box_set(&ctx, &odd), threshold).unwrap();
            let want = cpu_nms_boxes(&odd, threshold);
            assert_eq!(got, want, "{rt}: strange boxes, threshold {threshold}");
        }
        // More boxes than one launch compares.
        let data = coarse_boxes(77, 6000);
        for threshold in [0.5, 1.0] {
            let got = feat::nms_boxes(&ctx, &box_set(&ctx, &data), threshold).unwrap();
            assert_eq!(got, cpu_nms_boxes(&data, threshold), "{rt}: 6000 boxes");
        }
    }
}

#[test]
fn nms_takes_empty_input_and_rejects_bad_input() {
    for (_, ctx) in runtimes() {
        let client = ctx.client();
        let tensor = |shape: Vec<usize>| {
            let data = vec![0.0; shape.iter().product()];
            proto::tensor_from_slice(client, &data, shape).unwrap()
        };
        let words = feat::binary_descriptors(&ctx, &noise(1, 40), 2).unwrap();
        for shape in [vec![0, 5], vec![5, 0]] {
            let out = feat::nms(&ctx, &tensor(shape.clone()), 0.0, 3).unwrap();
            assert_eq!(out.shape()[..], shape);
        }
        assert!(feat::nms(&ctx, &tensor(vec![3, 4, 4]), 0.0, 3).is_err());
        assert!(feat::nms(&ctx, &words, 0.0, 3).is_err());

        assert!(
            feat::nms_boxes(&ctx, &tensor(vec![0, 5]), 0.5)
                .unwrap()
                .is_empty()
        );
        for shape in [vec![0, 4], vec![4, 4], vec![5], vec![1, 2, 5]] {
            assert!(feat::nms_boxes(&ctx, &tensor(shape), 0.5).is_err());
        }
        assert!(feat::nms_boxes(&ctx, &words, 0.5).is_err());
    }
}

// ============================================================================
// Canny
// ============================================================================

include!("fixtures/cubecl_features/canny_cv2.rs");

fn canny(ctx: &AdvancedContext, img: &TensorHandle, low: f64, high: f64, l2: bool) -> Vec<f32> {
    let out = feat::canny(ctx, img, low, high, l2).unwrap();
    assert_eq!(out.shape(), img.shape());
    proto::tensor_to_slice(ctx.client(), &out).unwrap()
}

/// The mask of the CPU backend's algorithm, which is that of OpenCV, for an
/// image that is rounded to 8 bits first.
fn cpu_canny(img: &[f32], w: usize, low: f64, high: f64, l2: bool) -> Vec<f32> {
    let bytes: Vec<u8> = img.iter().map(|&v| canny_opencv::quantize_u8(v)).collect();
    canny_opencv::canny_u8(&bytes, w, img.len() / w, low, high, l2)
        .into_iter()
        .map(f32::from)
        .collect()
}

#[test]
fn canny_gives_the_mask_of_opencv() {
    let (h, w) = (67, 101);
    let img: Vec<f32> = blocks(9, h, w, 9)
        .iter()
        .zip(noise(3, h * w))
        .map(|(&v, n)| (v / 2.0).floor() + (n / 8) as f32)
        .collect();
    for (rt, ctx) in runtimes() {
        let on_device = image(&ctx, &img, h, w);
        for &(low, high, l2, rows) in CANNY_CV2 {
            let want: Vec<f32> = rows
                .iter()
                .flat_map(|row| (0..w).map(move |x| (row >> x & 1) as f32 * 255.0))
                .collect();
            let got = canny(&ctx, &on_device, low, high, l2);
            assert_same(&got, &want, w, &format!("{rt}: {low} to {high}, L2 {l2}"));
        }
    }
}

#[test]
fn canny_agrees_with_the_cpu() {
    for (rt, ctx) in runtimes() {
        for (i, (h, w)) in SIZES.into_iter().enumerate() {
            let mut img: Vec<f32> = blocks(40 + i as u32, h, w, 3)
                .iter()
                .zip(noise(70 + i as u32, h * w))
                .map(|(&v, n)| v + n as f32 / 8.0 - 16.0)
                .collect();
            if i % 2 == 1 {
                img[h * w / 2] = f32::NAN;
                img[h * w / 3] = f32::INFINITY;
                img[h * w / 5] = f32::NEG_INFINITY;
            }
            let on_device = image(&ctx, &img, h, w);
            for (low, high) in [
                (100.0, 900.0),
                (300.0, 301.0),
                (-1.0, 1400.0),
                (0.0, f64::INFINITY),
                (f64::NAN, 200.0),
            ] {
                for l2 in [false, true] {
                    let label = format!("{rt}: {h}x{w}, {low} to {high}, L2 {l2}");
                    let got = canny(&ctx, &on_device, low, high, l2);
                    assert_same(&got, &cpu_canny(&img, w, low, high, l2), w, &label);
                }
            }
        }
    }
}

/// A weak edge along a spiral through the whole image, of which only the inner
/// end is strong, is followed to its outer end.
#[test]
fn canny_follows_a_weak_edge_to_its_end() {
    const N: usize = 300;
    let mut img = vec![0.0f32; N * N];
    let (mut x, mut y) = (4usize, 4usize);
    let (mut dx, mut dy) = (1isize, 0isize);
    let (mut run, mut turns) = (N - 9, 0);
    while run > 12 {
        for _ in 0..run {
            img[y * N + x] = 20.0;
            x = x.wrapping_add_signed(dx);
            y = y.wrapping_add_signed(dy);
        }
        (dx, dy) = (-dy, dx);
        turns += 1;
        if turns % 2 == 1 && turns > 1 {
            run -= 6;
        }
    }
    let end = (y.wrapping_add_signed(dx)) * N + x.wrapping_add_signed(-dy);
    let without = img.clone();
    img[end] = 255.0;
    for (rt, ctx) in runtimes() {
        let none = canny(&ctx, &image(&ctx, &without, N, N), 30.0, 200.0, false);
        assert!(none.iter().all(|&v| v == 0.0), "{rt}");
        let got = canny(&ctx, &image(&ctx, &img, N, N), 30.0, 200.0, false);
        assert_same(&got, &cpu_canny(&img, N, 30.0, 200.0, false), N, rt);
        let edges = got.iter().filter(|&&v| v == 255.0).count();
        assert!(edges > 10_000, "{rt}: {edges} edge pixels");
    }
}

#[test]
fn canny_takes_empty_input_and_rejects_bad_input() {
    for (_, ctx) in runtimes() {
        let tensor = |shape: Vec<usize>| {
            let data = vec![0.0; shape.iter().product()];
            proto::tensor_from_slice(ctx.client(), &data, shape).unwrap()
        };
        for shape in [vec![0, 5], vec![5, 0], vec![1, 0, 0]] {
            assert!(canny(&ctx, &tensor(shape), 1.0, 2.0, false).is_empty());
        }
        for shape in [vec![5], vec![2, 4, 4]] {
            assert!(feat::canny(&ctx, &tensor(shape), 1.0, 2.0, false).is_err());
        }
    }
}

// ============================================================================
// SIFT
// ============================================================================

include!("fixtures/cubecl_features/sift_cv2.rs");

#[test]
fn sift_extrema_are_the_strict_peaks_that_are_no_edge() {
    let (h, w) = (12, 14);
    let flat = vec![0.0f32; h * w];
    let mut dog = flat.clone();
    let mut above = flat.clone();
    let mut put = |x: usize, y: usize, v: f32| dog[y * w + x] = v;
    put(2, 2, 5.0); // a peak
    put(6, 2, -5.0); // a pit
    put(10, 2, 1.0); // not above the threshold
    put(0, 6, 5.0); // on the border
    put(2, 6, 5.0); // equal to its neighbour
    put(3, 6, 5.0);
    put(6, 6, 5.0); // beaten by the layer above
    above[6 * w + 6] = 6.0;
    // The top of a ridge: the principal curvatures are 10 and 0.02.
    for y in 8..12 {
        put(10, y, 4.99);
    }
    put(10, 9, 5.0);
    for (rt, ctx) in runtimes() {
        let layer = |data: &[f32]| image(&ctx, data, h, w);
        let mask = feat::sift_extrema(&ctx, &layer(&flat), &layer(&dog), &layer(&above), 1.0, 10.0)
            .unwrap();
        let found: Vec<_> = (0..h * w)
            .filter(|&i| mask[i] != 0)
            .map(|i| (i % w, i / w, mask[i]))
            .collect();
        assert_eq!(found, [(2, 2, 1), (6, 2, 1)], "{rt}");
        // Without the edge test the ridge counts too.
        let mask = feat::sift_extrema(&ctx, &layer(&flat), &layer(&dog), &layer(&above), 1.0, 1e6)
            .unwrap();
        assert_eq!(mask[9 * w + 10], 1, "{rt}");
    }
}

#[test]
fn sift_extrema_agree_with_the_cpu() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        let mut extrema = 0;
        for (i, (h, w)) in SIZES.into_iter().enumerate() {
            let layers = [80u32, 90, 100].map(|seed| {
                let mut layer: Vec<f32> = noise(seed + i as u32, h * w)
                    .iter()
                    .map(|&v| v as f32 / 256.0 - 0.5)
                    .collect();
                if i % 2 == 1 {
                    layer[h * w / 2] = f32::NAN;
                    layer[h * w / 3] = f32::INFINITY;
                }
                layer
            });
            let on_cpu = layers.clone().map(|l| cpu_tensor(l, h, w));
            let on_device = layers.map(|l| image(&ctx, &l, h, w));
            for (threshold, edge) in [(0.0, 10.0), (0.3, 1.5), (f32::NAN, 10.0)] {
                let want = cpu
                    .sift_extrema(&on_cpu[0], &on_cpu[1], &on_cpu[2], threshold, edge)
                    .unwrap();
                let [a, b, c] = &on_device;
                let got = feat::sift_extrema(&ctx, a, b, c, threshold, edge).unwrap();
                assert_eq!(
                    got,
                    want.storage.as_slice().unwrap(),
                    "{rt}: {h}x{w}, {threshold}, {edge}"
                );
                extrema += got.iter().filter(|&&v| v != 0).count();
            }
        }
        assert!(extrema > 300, "{rt}: {extrema}");
    }
}

fn sift_keypoint(x: f64, y: f64, size: f64, angle: f64) -> KeyPoint {
    KeyPoint::new(x, y).with_size(size).with_angle(angle)
}

fn assert_close_descriptor(got: &[u8], want: &[u8], tolerance: u8, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    let worst = got.iter().zip(want).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(worst <= Some(tolerance), "{label}: off by {worst:?}");
}

/// OpenCV approximates the arc tangent to about 0.01 degrees, which moves a
/// value over the edge of a rounding step now and then.
#[test]
fn sift_descriptors_are_those_of_opencv() {
    let (h, w) = (75, 90);
    let img: Vec<f32> = blocks(17, h, w, 5)
        .iter()
        .zip(noise(3, h * w))
        .map(|(&v, n)| (v / 2.0).floor() + (n / 4) as f32)
        .collect();
    let points: Vec<_> = SIFT_CV2
        .iter()
        .map(|&(x, y, size, angle, _)| sift_keypoint(x, y, size, angle))
        .collect();
    for (rt, ctx) in runtimes() {
        let got = feat::sift_descriptors(&ctx, &image(&ctx, &img, h, w), &points).unwrap();
        assert_eq!(got.descriptors.len(), points.len());
        for ((got, kp), want) in got.descriptors.iter().zip(&points).zip(SIFT_CV2) {
            assert_eq!(format!("{:?}", got.keypoint), format!("{kp:?}"));
            assert_close_descriptor(&got.data, &want.4, 1, &format!("{rt}: {kp:?}"));
        }
    }
}

/// The descriptor of `cv::SIFT` in `f64`, with one large histogram and one
/// loop over the pixels.
fn reference_sift(img: &[f32], (h, w): (usize, usize), kp: &KeyPoint) -> Vec<u8> {
    let cell = 3.0 * kp.size;
    let (sin, cos) = kp.angle.to_radians().sin_cos();
    let (col, row) = (kp.x.round_ties_even(), kp.y.round_ties_even());
    let at = |x: f64, y: f64| f64::from(img[y as usize * w + x as usize]);
    let mut hist = vec![[[0.0f64; 8]; 6]; 6];
    for y in 1..h.max(2) - 1 {
        for x in 1..w.max(2) - 1 {
            let (x, y) = (x as f64, y as f64);
            let (j, i) = (x - col, y - row);
            let c = (j * cos + i * sin) / cell;
            let r = (i * cos - j * sin) / cell;
            if c.abs() >= 2.5 || r.abs() >= 2.5 {
                continue;
            }
            let gx = at(x + 1.0, y) - at(x - 1.0, y);
            let gy = at(x, y - 1.0) - at(x, y + 1.0);
            let mag = gx.hypot(gy) * ((c * c + r * r) / -8.0).exp();
            let o = ((gy.atan2(gx).to_degrees() + kp.angle) / 45.0).rem_euclid(8.0);
            let (r, c) = (r + 2.5, c + 2.5);
            for (dr, wr) in [(0, 1.0 - r.fract()), (1, r.fract())] {
                for (dc, wc) in [(0, 1.0 - c.fract()), (1, c.fract())] {
                    let bins = &mut hist[r as usize + dr][c as usize + dc];
                    bins[o as usize % 8] += mag * wr * wc * (1.0 - o.fract());
                    bins[(o as usize + 1) % 8] += mag * wr * wc * o.fract();
                }
            }
        }
    }
    let mut values: Vec<f64> = hist[1..5]
        .iter()
        .flat_map(|row| row[1..5].as_flattened())
        .copied()
        .collect();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let limit = 0.2 * norm(&values);
    values.iter_mut().for_each(|v| *v = v.min(limit));
    let scale = 512.0 / norm(&values).max(1e-7);
    values
        .iter()
        .map(|v| (v * scale).round_ties_even().min(255.0) as u8)
        .collect()
}

/// More keypoints than cubes in a slice, near and beyond the border, and so
/// large that a cube visits its patch in several launches.
#[test]
fn sift_descriptors_agree_with_the_reference() {
    for (rt, ctx) in runtimes() {
        for (i, (h, w)) in [(1, 1), (2, 40), (3, 3), (31, 33), (220, 300)]
            .into_iter()
            .enumerate()
        {
            let img = blocks(20 + i as u32, h, w, 6);
            let mut points: Vec<_> = scattered_keypoints(h, w, 60)
                .into_iter()
                .enumerate()
                .map(|(k, kp)| {
                    let size = 0.7 + k as f64 / 8.0;
                    sift_keypoint(kp.x, kp.y, size, k as f64 * 23.7 - 400.0)
                })
                .collect();
            for (size, angle) in [(40.0, 30.0), (95.0, 200.0), (4000.0, 45.0)] {
                points.push(sift_keypoint(w as f64 / 2.0, h as f64 / 3.0, size, angle));
            }
            let got = feat::sift_descriptors(&ctx, &image(&ctx, &img, h, w), &points).unwrap();
            for (got, kp) in got.descriptors.iter().zip(&points) {
                let want = reference_sift(&img, (h, w), kp);
                assert_close_descriptor(&got.data, &want, 1, &format!("{rt}: {h}x{w} {kp:?}"));
            }
        }
        // Nothing to measure: no gradient, no size, no place.
        let img = blocks(5, 40, 40, 3);
        let nan = f64::NAN;
        let points = [
            sift_keypoint(20.0, 20.0, 0.0, 0.0),
            sift_keypoint(20.0, 20.0, -2.0, 0.0),
            sift_keypoint(20.0, 20.0, nan, 0.0),
            sift_keypoint(20.0, 20.0, 2.0, nan),
            sift_keypoint(nan, 20.0, 2.0, 0.0),
            sift_keypoint(1e30, -f64::INFINITY, 2.0, 0.0),
        ];
        let got = feat::sift_descriptors(&ctx, &image(&ctx, &img, 40, 40), &points).unwrap();
        for (got, kp) in got.descriptors.iter().zip(&points) {
            assert_eq!(got.data, [0; 128], "{rt}: {kp:?}");
        }
    }
}

#[test]
fn sift_takes_empty_input_and_rejects_bad_input() {
    for (_, ctx) in runtimes() {
        let tensor = |shape: Vec<usize>| {
            let data = vec![0.0; shape.iter().product()];
            proto::tensor_from_slice(ctx.client(), &data, shape).unwrap()
        };
        let (none, some, more) = (tensor(vec![0, 4]), tensor(vec![4, 4]), tensor(vec![4, 5]));
        let extrema = |a, b, c| feat::sift_extrema(&ctx, a, b, c, 0.0, 10.0);
        assert!(extrema(&none, &none, &none).unwrap().is_empty());
        assert!(extrema(&some, &more, &more).is_err());
        assert!(extrema(&more, &more, &some).is_err());
        assert!(extrema(&some, &tensor(vec![2, 4, 4]), &some).is_err());

        let kp = [sift_keypoint(1.0, 1.0, 2.0, 0.0)];
        let none_found = feat::sift_descriptors(&ctx, &some, &[]).unwrap();
        assert!(none_found.descriptors.is_empty());
        assert!(feat::sift_descriptors(&ctx, &none, &kp).is_err());
        assert!(feat::sift_descriptors(&ctx, &tensor(vec![2, 4, 4]), &kp).is_err());
    }
}

// ============================================================================
// Template matching
// ============================================================================

include!("fixtures/cubecl_features/template_cv2.rs");

const METHODS: [TemplateMatchMethod; 6] = [
    TemplateMatchMethod::SqDiff,
    TemplateMatchMethod::SqDiffNormed,
    TemplateMatchMethod::Ccorr,
    TemplateMatchMethod::CcorrNormed,
    TemplateMatchMethod::Ccoeff,
    TemplateMatchMethod::CcoeffNormed,
];

/// Fails unless the scores are within `relative` of the largest, or of 1.
fn assert_scores(got: &[f32], want: impl Iterator<Item = f64>, relative: f64, label: &str) {
    let want: Vec<f64> = want.collect();
    assert_eq!(got.len(), want.len(), "{label}");
    let size = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    for (i, (&g, w)) in got.iter().zip(&want).enumerate() {
        let off = (f64::from(g) - w).abs();
        assert!(off <= relative * size, "{label}: score {i} is {g}, not {w}");
    }
}

#[test]
fn template_scores_are_those_of_opencv() {
    let (c, h, w) = (3, 12, 14);
    let mut img: Vec<f32> = noise(51, c * h * w).into_iter().map(f32::from).collect();
    let mut template: Vec<f32> = noise(53, c * 4 * 5).into_iter().map(f32::from).collect();
    for plane in 0..c {
        for y in 6..10 {
            img[(plane * h + y) * w + 8..][..5].fill(0.0);
        }
        for y in 0..2 {
            let part = &img[(plane * h + 3 + y) * w + 2..][..3];
            template[(plane * 4 + 1 + y) * 5 + 1..][..3].copy_from_slice(part);
        }
    }
    for (rt, ctx) in runtimes() {
        let on_device = |data: &[f32], shape: [usize; 3]| {
            proto::tensor_from_slice(ctx.client(), data, shape.to_vec()).unwrap()
        };
        let img = on_device(&img, [c, h, w]);
        for &(method, first, want) in TEMPLATE_CV2 {
            let template = if first == 7.0 {
                vec![7.0; template.len()]
            } else {
                assert_eq!(first, template[0]);
                template.clone()
            };
            let template = on_device(&template, [c, 4, 5]);
            let out = feat::match_template(&ctx, &img, &template, method).unwrap();
            assert_eq!(out.shape()[..], [9, 10]);
            let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
            // OpenCV finds its correlations through a Fourier transform.
            let label = format!("{rt}: {method:?}, {first}");
            assert_scores(&got, want.iter().copied(), 2e-6, &label);
        }
    }
}

/// Templates of one pixel, of the whole image and of a whole row, and one that
/// a cube visits in several launches.
#[test]
fn template_scores_agree_with_the_cpu() {
    for (rt, ctx) in runtimes() {
        for (c, (h, w), (th, tw)) in [
            (1, (1, 1), (1, 1)),
            (2, (9, 13), (1, 1)),
            (1, (9, 13), (9, 13)),
            (3, (9, 13), (1, 13)),
            (1, (40, 33), (7, 4)),
            (4, (33, 40), (8, 9)),
            (1, (150, 160), (133, 131)),
        ] {
            // Bright, with little contrast: the mean is 100 times the spread.
            let img: Vec<f32> = noise(61, c * h * w)
                .into_iter()
                .map(|v| 240.0 + f32::from(v) / 32.0)
                .collect();
            let template: Vec<f32> = noise(67, c * th * tw)
                .into_iter()
                .map(|v| 100.0 + f32::from(v) / 8.0)
                .collect();
            let wide = |v: &[f32]| v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
            let client = ctx.client();
            let on_device = proto::tensor_from_slice(client, &img, vec![c, h, w]).unwrap();
            let small = proto::tensor_from_slice(client, &template, vec![c, th, tw]).unwrap();
            for method in METHODS {
                let want =
                    match_template_f64(&wide(&img), w, h, &wide(&template), tw, th, c, method);
                let out = feat::match_template(&ctx, &on_device, &small, method).unwrap();
                let got = proto::tensor_to_slice(client, &out).unwrap();
                let label = format!("{rt}: {method:?}, {c}x{h}x{w}, {th}x{tw}");
                assert_scores(&got, want.into_iter(), 3e-6, &label);
            }
        }
    }
}

#[test]
fn template_matching_rejects_bad_input() {
    for (_, ctx) in runtimes() {
        let tensor = |shape: &[usize]| {
            let data = vec![1.0; shape.iter().product()];
            proto::tensor_from_slice(ctx.client(), &data, shape.to_vec()).unwrap()
        };
        let score = |image: &[usize], template: &[usize]| {
            let (image, template) = (tensor(image), tensor(template));
            feat::match_template(&ctx, &image, &template, TemplateMatchMethod::Ccorr)
        };
        assert!(score(&[4, 4], &[1, 2, 2]).is_ok());
        for (image, template) in [
            (&[0, 4][..], &[1, 1][..]),
            (&[4, 4], &[0, 1]),
            (&[4, 4], &[5, 1]),
            (&[4, 4], &[1, 5]),
            (&[2, 4, 4], &[1, 1]),
            (&[4], &[1, 1]),
        ] {
            assert!(score(image, template).is_err(), "{image:?}, {template:?}");
        }
    }
}

// ============================================================================
// Stereo
// ============================================================================

include!("fixtures/cubecl_features/stereo_cv2.rs");

fn block_matching(
    min_disparity: i32,
    num_disparities: i32,
    block_size: usize,
) -> StereoMatchParams {
    StereoMatchParams {
        method: StereoMatchMethod::BlockMatching,
        min_disparity,
        num_disparities,
        block_size,
    }
}

#[test]
fn stereo_finds_the_disparities_of_opencv_box_sums() {
    let (h, w) = (28, 48);
    let quarter = |seed| -> Vec<f32> {
        let bytes = noise(seed, h * w);
        bytes.into_iter().map(|v| f32::from(v / 4)).collect()
    };
    let (mut left, right) = (quarter(71), quarter(73));
    for (rows, columns, d) in [(4..24, 14..40, 5), (10..18, 20..32, 9)] {
        for y in rows {
            for x in columns.clone() {
                left[y * w + x] = right[y * w + x - d];
            }
        }
    }
    let want: Vec<f32> = STEREO_CV2.iter().map(|&d| f32::from(d)).collect();
    for (rt, ctx) in runtimes() {
        let (left, right) = (image(&ctx, &left, h, w), image(&ctx, &right, h, w));
        let out = feat::stereo_match(&ctx, &left, &right, &block_matching(-1, 12, 7)).unwrap();
        let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
        assert_same(&got, &want, w, rt);
    }
}

/// Integers, where the CPU keeps running sums, and eighths, where it adds up
/// every block and still nothing is rounded; blocks of one pixel, of an even edge, and too large for shared
/// memory to hold what a tile needs; disparities beyond the image.
#[test]
fn stereo_agrees_with_the_cpu() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        for (i, (h, w)) in SIZES.into_iter().chain([(120, 150)]).enumerate() {
            let scale = [1.0, 0.125][i % 2];
            // Flat patches, where many disparities cost the same.
            let mut left = blocks(90 + i as u32, h, w, 7);
            for (v, n) in left.iter_mut().zip(noise(5, h * w)) {
                *v = (*v / 64.0).floor() * 9.0 + f32::from(n / 200) * scale;
            }
            let right: Vec<f32> = (0..h * w)
                .map(|at| left[at - at % w + (at % w + 3).min(w - 1)])
                .collect();
            let on_cpu = [&left, &right].map(|v| cpu_tensor(v.clone(), h, w));
            let on_device = [&left, &right].map(|v| image(&ctx, v, h, w));
            for (min, count, block) in [
                (0, 16, 5),
                (-4, 9, 4),
                (0, 5, 1),
                (0, 0, 3),
                (-1000, 3000, 3),
                (0, 40, 45),
                (-1000, 3000, 101),
                (i32::MIN, i32::MAX, 3),
                (5, -1, 3),
            ] {
                let params = block_matching(min, count, block);
                let out = feat::stereo_match(&ctx, &on_device[0], &on_device[1], &params).unwrap();
                let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
                // The CPU tries every disparity, of any size.
                let near = block_matching(min.max(-1000), count.clamp(0, 3000), block);
                let near = if min == i32::MIN {
                    block_matching(-1000, 999, block)
                } else {
                    near
                };
                let want: CpuTensor<f32> = cpu.stereo_match(&on_cpu[0], &on_cpu[1], &near).unwrap();
                let label = format!("{rt}: {h}x{w}, {params:?}");
                assert_same(&got, want.storage.as_slice().unwrap(), w, &label);
            }
        }
    }
}

#[test]
fn stereo_takes_empty_input_and_rejects_bad_input() {
    for (_, ctx) in runtimes() {
        let tensor = |shape: &[usize]| {
            let data = vec![1.0; shape.iter().product()];
            proto::tensor_from_slice(ctx.client(), &data, shape.to_vec()).unwrap()
        };
        let run = |left: &[usize], right: &[usize], params| {
            feat::stereo_match(&ctx, &tensor(left), &tensor(right), &params)
        };
        let plain = block_matching(0, 8, 3);
        assert_eq!(run(&[0, 5], &[0, 5], plain).unwrap().shape()[..], [0, 5]);
        assert!(run(&[5, 5], &[5, 6], plain).is_err());
        assert!(run(&[2, 5, 5], &[2, 5, 5], plain).is_err());
        let semi_global = StereoMatchParams {
            method: StereoMatchMethod::SemiGlobalMatching,
            ..plain
        };
        let refused = run(&[5, 5], &[5, 5], semi_global);
        assert!(matches!(refused, Err(cv_hal::Error::NotSupported(_))));
    }
}

// ============================================================================
// Hough transforms
// ============================================================================

include!("fixtures/cubecl_features/lines_cv2.rs");

type Line = (f32, f32, u32);

fn line_values(lines: Vec<cv_core::HoughLine>) -> Vec<Line> {
    lines.iter().map(|l| (l.rho, l.theta, l.score)).collect()
}

/// Four lines and some noise.
fn edge_map(h: usize, w: usize) -> Vec<f32> {
    let noise = noise(81, h * w);
    (0..h * w)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let on = x == y || x == 20 || y == (x + 20) / 2 || x + 2 * y == 90 || noise[i] > 250;
            if on { 1.0 } else { 0.0 }
        })
        .collect()
}

#[test]
fn hough_lines_are_those_of_opencv() {
    let (h, w) = (60, 81);
    for (rt, ctx) in runtimes() {
        let img = image(&ctx, &edge_map(h, w), h, w);
        for &(rho, div, threshold, want) in LINES_CV2 {
            let theta = std::f32::consts::PI / div;
            let got = line_values(feat::hough_lines(&ctx, &img, rho, theta, threshold).unwrap());
            assert_eq!(got.len(), want.len(), "{rt}: rho {rho}, pi / {div}");
            for (g, w) in got.iter().zip(want) {
                assert!(
                    g.0 == w.0 && (g.1 - w.1).abs() < 1e-5 && g.2 == w.2,
                    "{rt}: {g:?} instead of {w:?}"
                );
            }
        }
    }
}

#[test]
fn hough_lines_agree_with_the_cpu() {
    let cpu = CpuBackend::new().unwrap();
    let pi = std::f32::consts::PI;
    for (rt, ctx) in runtimes() {
        let check = |img: &[f32], (h, w): (usize, usize), rho: f32, theta: f32, threshold| {
            let on_cpu = cpu_tensor(img.to_vec(), h, w);
            let want = cpu.hough_lines(&on_cpu, rho, theta, threshold).unwrap();
            let on_device = image(&ctx, img, h, w);
            let got = feat::hough_lines(&ctx, &on_device, rho, theta, threshold).unwrap();
            let label = format!("{rt}: {h}x{w}, {rho}, {theta}, {threshold}");
            assert_eq!(line_values(got), line_values(want.clone()), "{label}");
            want.len()
        };
        for (i, (h, w)) in SIZES.into_iter().chain([(120, 160)]).enumerate() {
            let mut img = edge_map(h, w);
            img[h * w / 2] = f32::NAN;
            img[h * w / 3] = f32::INFINITY;
            img[h * w / 5] = -1.0;
            for (rho, theta) in [
                (1.0, pi / 180.0),
                (0.5, pi / 101.0),
                (2.0, pi / 90.0),
                (1000.0, 4.0),
                (0.3, 0.0002),
            ] {
                if theta < 0.001 && i > 4 {
                    continue;
                }
                check(&img, (h, w), rho, theta, 0);
                check(&img, (h, w), rho, theta, 12);
            }
        }
        // Every odd column lies half way between two bins at the angle 0, more
        // votes than the list for such cases has room for at first.
        let (h, w) = (400, 400);
        let found = check(&vec![1.0; h * w], (h, w), 2.0, pi / 8.0, 100);
        assert!(found > 0, "{rt}");
    }
}

type Circle = (f32, f32, f32, u32);

fn circle_values(circles: Vec<cv_core::HoughCircle>) -> Vec<Circle> {
    circles.iter().map(|c| (c.cx, c.cy, c.r, c.score)).collect()
}

/// Filled disks, `(x, y, radius)`.
fn disks(h: usize, w: usize, disks: &[(i32, i32, i32)]) -> Vec<f32> {
    let inside =
        |x: i32, y: i32, &(cx, cy, r): &(i32, i32, i32)| (x - cx).pow(2) + (y - cy).pow(2) <= r * r;
    (0..(h * w) as i32)
        .map(|i| (i % w as i32, i / w as i32))
        .map(|(x, y)| {
            if disks.iter().any(|d| inside(x, y, d)) {
                255.0
            } else {
                0.0
            }
        })
        .collect()
}

/// `cv2.HoughCircles` finds these three on the same image, by another method:
/// see the end of `generate.py`. Votes count edge pixels here, which are all
/// pixels above 0, so the ring of the disk is drawn alone.
#[test]
fn hough_circles_are_where_opencv_finds_them() {
    let (h, w) = (90, 120);
    let truth = [(30, 40, 14), (85, 35, 22), (60, 70, 11)];
    let outer = disks(h, w, &truth);
    let inner = disks(h, w, &truth.map(|(x, y, r)| (x, y, r - 3)));
    // Brighter outwards, so that the gradient points at the centre.
    let ring: Vec<f32> = outer
        .iter()
        .zip(&inner)
        .enumerate()
        .map(|(i, (&o, &n))| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let near = truth
                .iter()
                .map(|&(cx, cy, _)| (x - cx as f32).hypot(y - cy as f32))
                .fold(f32::MAX, f32::min);
            if o > n { near } else { 0.0 }
        })
        .collect();
    for (rt, ctx) in runtimes() {
        let found = feat::hough_circles(&ctx, &image(&ctx, &ring, h, w), 8.0, 30.0, 60).unwrap();
        for (x, y, r) in truth {
            let near = found.iter().find(|c| {
                (c.cx - x as f32).abs() <= 1.0
                    && (c.cy - y as f32).abs() <= 1.0
                    && (c.r - r as f32).abs() <= 2.0
            });
            assert!(near.is_some(), "{rt}: ({x}, {y}, {r}) not in {found:?}");
        }
    }
}

#[test]
fn hough_circles_agree_with_the_cpu() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        let mut found = 0;
        for (i, (h, w)) in SIZES.into_iter().chain([(150, 170)]).enumerate() {
            let (hi, wi) = (h as i32, w as i32);
            let round = disks(h, w, &[(wi / 2, hi / 2, 12), (wi / 3, hi / 4, 7)]);
            let gray: Vec<f32> = blocks(30 + i as u32, h, w, 6)
                .iter()
                .map(|&v| if v > 200.0 { v } else { 0.0 })
                .collect();
            for (name, img) in [
                ("disks", round),
                ("blocks", gray),
                ("full", vec![1.0; h * w]),
            ] {
                let on_cpu = cpu_tensor(img.clone(), h, w);
                let on_device = image(&ctx, &img, h, w);
                for (low, high, threshold) in [
                    (5.0, 15.0, 20),
                    (0.0, 3.5, 1),
                    (3.0, 60.0, 2),
                    (f32::NAN, 2.0, 0),
                    (8.0, 900.0, 40),
                ] {
                    if h * w > 10_000 && threshold < 20 {
                        // Minutes on the CPU.
                        continue;
                    }
                    let want = cpu.hough_circles(&on_cpu, low, high, threshold).unwrap();
                    let got = feat::hough_circles(&ctx, &on_device, low, high, threshold).unwrap();
                    let label = format!("{rt}: {name} {h}x{w}, {low} to {high}, {threshold}");
                    found += want.len();
                    assert_eq!(circle_values(got), circle_values(want), "{label}");
                }
            }
        }
        assert!(found > 100, "{rt}: {found}");

        // The left one of these two has an infinite gradient, the right one
        // votes along the row.
        let mut img = vec![0.0; 400];
        img[10 * 20 + 10] = 1.0;
        img[10 * 20 + 11] = f32::INFINITY;
        let img = image(&ctx, &img, 20, 20);
        let found = feat::hough_circles(&ctx, &img, 9.0, 10.0, 1).unwrap();
        let places: Vec<_> = found.iter().map(|c| (c.cx, c.cy)).collect();
        assert_eq!(places, [(1.0, 10.0), (2.0, 10.0)], "{rt}");
    }
}

/// Far from the origin some centres lie closer to the middle between two pixels
/// than the GPU can tell. Edges are few here, so that a single vote decides
/// whether its pixel is a centre.
#[test]
fn hough_circles_count_votes_in_doubt_once() {
    let cpu = CpuBackend::new().unwrap();
    let (h, w) = (40, 2000);
    let (places, values) = (noise(91, h * w), noise(92, h * w));
    // Pixels below 0 are no edges, but they give those a gradient.
    let img: Vec<f32> = (0..h * w)
        .map(|i| match (i % 7, places[i]) {
            (0, 254..) => 1.0,
            _ => -f32::from(values[i]),
        })
        .collect();
    let want = cpu
        .hough_circles(&cpu_tensor(img.clone(), h, w), 1.0, 2000.0, 2)
        .unwrap();
    assert!(want.len() > 100, "{}", want.len());
    for (rt, ctx) in runtimes() {
        let got = feat::hough_circles(&ctx, &image(&ctx, &img, h, w), 1.0, 2000.0, 2).unwrap();
        assert_eq!(circle_values(got), circle_values(want.clone()), "{rt}");
    }
}

#[test]
fn hough_takes_empty_input_and_rejects_bad_input() {
    for (_, ctx) in runtimes() {
        let tensor = |shape: &[usize], value: f32| {
            let data = vec![value; shape.iter().product()];
            proto::tensor_from_slice(ctx.client(), &data, shape.to_vec()).unwrap()
        };
        let lines = |img: &TensorHandle, rho, theta| feat::hough_lines(&ctx, img, rho, theta, 0);
        for img in [tensor(&[0, 4], 1.0), tensor(&[4, 4], 0.0)] {
            assert!(lines(&img, 1.0, 0.1).unwrap().is_empty());
        }
        assert!(lines(&tensor(&[2, 4, 4], 1.0), 1.0, 0.1).is_err());
        let circles = |img: &TensorHandle, low, high| feat::hough_circles(&ctx, img, low, high, 0);
        assert!(circles(&tensor(&[4, 0], 1.0), 1.0, 5.0).unwrap().is_empty());
        assert!(circles(&tensor(&[4, 4], 0.0), 1.0, 5.0).unwrap().is_empty());
        for (low, high) in [(5.0, 5.0), (6.0, 5.0), (1.0, f32::NAN), (0.0, 1.0)] {
            assert!(circles(&tensor(&[0, 4], 1.0), low, high).is_err());
        }
        assert!(circles(&tensor(&[2, 4, 4], 1.0), 1.0, 5.0).is_err());
        // Bins by the billion.
        assert!(lines(&tensor(&[4, 4], 1.0), 1e-6, 1e-6).is_err());
        assert!(lines(&tensor(&[4, 4], 1.0), f32::NAN, 0.0).is_err());
    }
}

/// A launch cut into short slices gives the results of a whole one.
#[test]
fn slices_change_nothing() {
    let (h, w) = (240, 320);
    let img = blocks(5, h, w, 5);
    let noisy: Vec<f32> = noise(6, h * w).iter().map(|&v| v as f32).collect();
    let (query, train) = descriptor_sets(32, 300, 2000);
    let boxes = coarse_boxes(8, 1000);
    let points: Vec<_> = scattered_keypoints(h, w, 300)
        .into_iter()
        .map(|kp| kp.with_size(4.0))
        .collect();
    for (rt, ctx) in runtimes() {
        let run = || {
            let img = image(&ctx, &img, h, w);
            let noisy = image(&ctx, &noisy, h, w);
            let edges = image(&ctx, &edge_map(h, w), h, w);
            let part = image(&ctx, &boxes[..5000], 50, 100);
            let boxes = box_set(&ctx, &boxes);
            let scores = feat::fast_detect(&ctx, &img, 20.0, true).unwrap();
            let read = |t: cv_hal::Result<TensorHandle>| {
                let values = proto::tensor_to_slice(ctx.client(), &t.unwrap()).unwrap();
                format!("{values:?}")
            };
            let bytes = |found: cv_hal::Result<cv_core::Descriptors>| {
                let found = found.unwrap().descriptors.into_iter();
                format!("{:?}", found.map(|d| d.data).collect::<Vec<_>>())
            };
            let stereo = block_matching(0, 32, 9);
            let method = TemplateMatchMethod::CcoeffNormed;
            [
                (
                    "match",
                    format!("{:?}", hamming(&ctx, &query, &train, 32, 0.8)),
                ),
                ("fast", read(feat::fast_detect(&ctx, &img, 20.0, false))),
                (
                    "corners",
                    format!("{:?}", feat::extract_keypoints(&ctx, &scores)),
                ),
                (
                    "angles",
                    format!("{:?}", feat::orb_orientations(&ctx, &img, &points, 31)),
                ),
                (
                    "orb",
                    bytes(feat::orb_descriptors(
                        &ctx,
                        &img,
                        &points,
                        &orb_pattern(),
                        31,
                    )),
                ),
                (
                    "extrema",
                    format!(
                        "{:?}",
                        feat::sift_extrema(&ctx, &scores, &noisy, &img, 5.0, 10.0)
                    ),
                ),
                ("sift", bytes(feat::sift_descriptors(&ctx, &img, &points))),
                ("nms", read(feat::nms(&ctx, &noisy, 10.0, 5))),
                ("wide nms", read(feat::nms(&ctx, &noisy, 10.0, 301))),
                ("boxes", format!("{:?}", feat::nms_boxes(&ctx, &boxes, 0.5))),
                ("canny", read(feat::canny(&ctx, &img, 50.0, 700.0, false))),
                (
                    "template",
                    read(feat::match_template(&ctx, &noisy, &part, method)),
                ),
                (
                    "stereo",
                    read(feat::stereo_match(&ctx, &img, &noisy, &stereo)),
                ),
                (
                    "lines",
                    format!("{:?}", feat::hough_lines(&ctx, &edges, 1.0, 0.02, 40)),
                ),
                (
                    "circles",
                    format!("{:?}", feat::hough_circles(&ctx, &img, 5.0, 30.0, 20)),
                ),
                ("scores", read(Ok(scores))),
            ]
        };
        let before = launch::slice_budget(ctx.client());
        launch::set_slice_budget(ctx.client(), None);
        let whole = run();
        launch::set_slice_budget(ctx.client(), Some(Duration::from_micros(20)));
        let sliced = run();
        launch::set_slice_budget(ctx.client(), before);
        for ((name, whole), (_, sliced)) in whole.iter().zip(&sliced) {
            assert!(
                !whole.contains("Err") && whole.len() > 100,
                "{rt}: {name}: {whole}"
            );
            assert!(whole == sliced, "{rt}: {name}");
        }
    }
}

/// Wait for a CubeCL device, or for the WGSL one.
fn wait(ctx: &AdvancedContext) {
    pollster::block_on(ctx.client().sync()).unwrap();
}

fn wait_wgsl(ctx: &GpuContext) {
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

/// A 1080p image of flat squares of `edge` pixels with a little noise.
fn frame(edge: usize) -> (Vec<f32>, usize, usize) {
    let (h, w) = (1080, 1920);
    let data = blocks(5, h, w, edge)
        .iter()
        .zip(noise(3, h * w))
        .map(|(&v, n)| (v * 0.9).floor() + (n / 16) as f32)
        .collect();
    (data, h, w)
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_fast_and_orb() {
    use cv_hal::gpu_kernels::{brief, fast, orientation};

    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let (data, h, w) = frame(16);
    let on_wgsl = cpu_tensor(data.clone(), h, w).to_gpu_ctx(wgsl).unwrap();
    let images: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| image(ctx, &data, h, w))
        .collect();

    for nms in [false, true] {
        println!("1920x1080 fast_detect, suppression {nms}, eight calls");
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), img) in runtimes.iter().zip(&images) {
            let run = move || {
                for _ in 0..8 {
                    black_box(feat::fast_detect(ctx, img, 20.0, nms).unwrap());
                }
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let run = || {
            for _ in 0..8 {
                black_box(wgsl.fast_detect(&on_wgsl, 20.0, nms).unwrap());
            }
            wait_wgsl(wgsl);
        };
        contenders.push(("WGSL".into(), Box::new(run)));
        race(40, &mut contenders);
    }

    let maps: Vec<_> = runtimes
        .iter()
        .zip(&images)
        .map(|((_, ctx), img)| feat::fast_detect(ctx, img, 20.0, true).unwrap())
        .collect();
    let map = wgsl.fast_detect(&on_wgsl, 20.0, true).unwrap();
    let mut found = fast::extract_keypoints(wgsl, &map).unwrap();
    println!("1920x1080 extract_keypoints, {} found", found.len());
    let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
    for ((rt, ctx), map) in runtimes.iter().zip(&maps) {
        let run = move || {
            black_box(feat::extract_keypoints(ctx, map).unwrap());
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    contenders.push((
        "WGSL".into(),
        Box::new(|| {
            black_box(fast::extract_keypoints(wgsl, &map).unwrap());
        }),
    ));
    race(40, &mut contenders);
    drop(contenders);

    // The border the pattern needs in the WGSL kernel, which does not check.
    found.retain(|k| k.x > 20.0 && k.y > 20.0 && k.x < 1899.0 && k.y < 1059.0);
    let pattern = orb_pattern();
    let points: Vec<brief::BRIEFPoint> = pattern
        .iter()
        .map(|&[x1, y1, x2, y2]| brief::BRIEFPoint { x1, y1, x2, y2 })
        .collect();
    let bytes: Vec<u8> = data.iter().map(|&v| v as u8).collect();
    let bytes = cpu_tensor(bytes, h, w).to_gpu_ctx(wgsl).unwrap();
    for n in [1000, 5000] {
        let found = &found[..n];
        let keypoints: Vec<KeyPoint> = found
            .iter()
            .map(|k| KeyPoint::new(k.x as f64, k.y as f64).with_angle((k.x * 7.0) as f64))
            .collect();
        println!("orientation of {n} keypoints");
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), img) in runtimes.iter().zip(&images) {
            let keypoints = &keypoints;
            let run = move || {
                black_box(feat::orb_orientations(ctx, img, keypoints, 31).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        contenders.push((
            "WGSL".into(),
            Box::new(|| {
                black_box(orientation::compute_orientation(wgsl, &bytes, found, 15).unwrap());
            }),
        ));
        race(40, &mut contenders);
        println!("descriptors of {n} keypoints");
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), img) in runtimes.iter().zip(&images) {
            let (keypoints, pattern) = (&keypoints, &pattern);
            let run = move || {
                black_box(feat::orb_descriptors(ctx, img, keypoints, pattern, 31).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        contenders.push((
            "WGSL".into(),
            Box::new(|| {
                // One descriptor per keypoint, as its caller needs them and
                // the CubeCL function returns them.
                let raw = brief::compute_brief(wgsl, &bytes, found, &points).unwrap();
                let descriptors: Vec<_> = raw
                    .chunks(32)
                    .zip(&keypoints)
                    .map(|(d, kp)| Descriptor::new(d.to_vec(), *kp))
                    .collect();
                black_box(descriptors);
            }),
        ));
        race(40, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_nms() {
    use cv_hal::gpu_kernels::nms;

    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let (data, h, w) = frame(3);
    let on_wgsl = cpu_tensor(data.clone(), h, w).to_gpu_ctx(wgsl).unwrap();
    let images: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| image(ctx, &data, h, w))
        .collect();
    for (size, threshold) in [(3, 200.0), (3, 0.0), (7, 0.0), (15, 0.0)] {
        println!("1920x1080 nms, window {size}, threshold {threshold}, eight calls");
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), img) in runtimes.iter().zip(&images) {
            let run = move || {
                for _ in 0..8 {
                    black_box(feat::nms(ctx, img, threshold, size).unwrap());
                }
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let run = || {
            for _ in 0..8 {
                black_box(nms::nms_pixel(wgsl, &on_wgsl, threshold, size).unwrap());
            }
            wait_wgsl(wgsl);
        };
        contenders.push(("WGSL".into(), Box::new(run)));
        race(40, &mut contenders);
    }

    // Boxes of 16 to 80 pixels in a 1080p image.
    let boxes = |n: usize| -> Vec<f32> {
        noise(3, n * 7)
            .chunks_exact(7)
            .flat_map(|b| {
                let x = (b[0] as f32 * 256.0 + b[1] as f32) * 1840.0 / 65536.0;
                let y = (b[2] as f32 * 256.0 + b[3] as f32) * 1000.0 / 65536.0;
                let (bw, bh) = (16.0 + b[4] as f32 / 4.0, 16.0 + b[5] as f32 / 4.0);
                [x, y, x + bw, y + bh, b[6] as f32]
            })
            .collect()
    };
    for n in [100, 1000, 4000, 100_000] {
        let data = boxes(n);
        println!("nms_boxes, {n} boxes, {} kept", {
            let (_, ctx) = &runtimes[0];
            let kept = feat::nms_boxes(ctx, &box_set(ctx, &data), 0.5).unwrap();
            kept.len()
        });
        let on_wgsl = cpu_tensor(data.clone(), n, 5).to_gpu_ctx(wgsl).unwrap();
        let sets: Vec<_> = runtimes
            .iter()
            .map(|(_, ctx)| box_set(ctx, &data))
            .collect();
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), set) in runtimes.iter().zip(&sets) {
            let run = move || {
                black_box(feat::nms_boxes(ctx, set, 0.5).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        // The WGSL version takes 4096 boxes at most.
        if n <= 4096 {
            let run = || {
                black_box(nms::nms_boxes(wgsl, &on_wgsl, 0.5).unwrap());
            };
            contenders.push(("WGSL".into(), Box::new(run)));
        }
        let cpu = CpuBackend::new().unwrap();
        let on_cpu = cpu_tensor(data.clone(), n, 5);
        if n <= 4096 {
            let run = move || {
                black_box(cpu.nms_boxes(&on_cpu, 0.5).unwrap());
            };
            contenders.push(("CPU".into(), Box::new(run)));
        }
        race(20, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_canny() {
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let (data, h, w) = frame(16);
    let on_cpu = cpu_tensor(data.clone(), h, w);
    let on_wgsl = on_cpu.to_gpu_ctx(wgsl).unwrap();
    let images: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| image(ctx, &data, h, w))
        .collect();
    for (low, high) in [(60.0f32, 180.0f32), (20.0, 700.0)] {
        println!("1920x1080 canny, {low} to {high}");
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), img) in runtimes.iter().zip(&images) {
            let run = move || {
                black_box(feat::canny(ctx, img, low.into(), high.into(), false).unwrap());
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let run = || {
            black_box(wgsl.canny(&on_wgsl, low, high).unwrap());
            wait_wgsl(wgsl);
        };
        contenders.push(("WGSL".into(), Box::new(run)));
        let cpu = CpuBackend::new().unwrap();
        let on_cpu = &on_cpu;
        let run = move || {
            black_box(cpu.canny(on_cpu, low, high).unwrap());
        };
        contenders.push(("CPU".into(), Box::new(run)));
        race(20, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_sift() {
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let layers = [3, 5, 16].map(|edge| {
        let (data, h, w) = frame(edge);
        let data: Vec<f32> = data.iter().map(|v| v / 256.0 - 0.5).collect();
        (data, h, w)
    });
    let on_wgsl = [0, 1, 2].map(|i| {
        cpu_tensor(layers[i].0.clone(), 1080, 1920)
            .to_gpu_ctx(wgsl)
            .unwrap()
    });
    let sets: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| [0, 1, 2].map(|i| image(ctx, &layers[i].0, 1080, 1920)))
        .collect();
    // Few candidates, and half of the pixels.
    for threshold in [0.45, 0.2] {
        println!("1920x1080 sift_extrema with the mask on the host, threshold {threshold}");
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), [a, b, c]) in runtimes.iter().zip(&sets) {
            let run = move || {
                black_box(feat::sift_extrema(ctx, a, b, c, threshold, 10.0).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let [a, b, c] = &on_wgsl;
        let run = || {
            black_box(wgsl.sift_extrema(a, b, c, threshold, 10.0).unwrap());
        };
        contenders.push(("WGSL".into(), Box::new(run)));
        race(20, &mut contenders);
    }
    for (count, size) in [(500, 2.0), (5000, 2.0), (5000, 4.0), (100, 40.0)] {
        println!("{count} SIFT descriptors of scale {size}");
        let points: Vec<_> = noise(9, 5 * count)
            .chunks_exact(5)
            .map(|r| {
                let x = (f64::from(r[0]) * 256.0 + f64::from(r[1])) * 1919.0 / 65536.0;
                let y = (f64::from(r[2]) * 256.0 + f64::from(r[3])) * 1079.0 / 65536.0;
                sift_keypoint(x, y, size, f64::from(r[4]) * 1.4)
            })
            .collect();
        let keypoints = cv_core::KeyPoints {
            keypoints: points.clone(),
        };
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), [img, ..]) in runtimes.iter().zip(&sets) {
            let points = &points;
            let run = move || {
                black_box(feat::sift_descriptors(ctx, img, points).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let run = || {
            let img = &on_wgsl[0];
            black_box(wgsl.compute_sift_descriptors(img, &keypoints).unwrap());
        };
        contenders.push(("WGSL".into(), Box::new(run)));
        race(20, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_match_template() {
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let (data, h, w) = frame(16);
    let on_wgsl = cpu_tensor(data.clone(), h, w).to_gpu_ctx(wgsl).unwrap();
    for (th, tw) in [(16, 16), (32, 32), (64, 64)] {
        let part: Vec<f32> = (0..th)
            .flat_map(|y| data[(300 + y) * w + 700..][..tw].to_vec())
            .collect();
        let sets: Vec<_> = runtimes
            .iter()
            .map(|(_, ctx)| (image(ctx, &data, h, w), image(ctx, &part, th, tw)))
            .collect();
        let part_wgsl = cpu_tensor(part.clone(), th, tw).to_gpu_ctx(wgsl).unwrap();
        for method in [
            TemplateMatchMethod::SqDiff,
            TemplateMatchMethod::CcorrNormed,
            TemplateMatchMethod::CcoeffNormed,
        ] {
            println!("1920x1080 match_template, {tw}x{th}, {method:?}");
            let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
            for ((rt, ctx), (img, part)) in runtimes.iter().zip(&sets) {
                let run = move || {
                    black_box(feat::match_template(ctx, img, part, method).unwrap());
                    wait(ctx);
                };
                contenders.push((format!("CubeCL {rt}"), Box::new(run)));
            }
            let run = || {
                let out: cv_hal::GpuTensor<f32> =
                    wgsl.match_template(&on_wgsl, &part_wgsl, method).unwrap();
                black_box(out);
                wait_wgsl(wgsl);
            };
            contenders.push(("WGSL".into(), Box::new(run)));
            race(16, &mut contenders);
        }
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_stereo_match() {
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let (data, h, w) = frame(16);
    let right: Vec<f32> = (0..h * w)
        .map(|at| data[at - at % w + (at % w + 20).min(w - 1)])
        .collect();
    let on_wgsl = [&data, &right].map(|v| cpu_tensor(v.clone(), h, w).to_gpu_ctx(wgsl).unwrap());
    let sets: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| [&data, &right].map(|v| image(ctx, v, h, w)))
        .collect();
    for (disparities, block) in [(64, 5), (64, 9), (64, 15), (128, 21)] {
        println!("1920x1080 stereo_match, {disparities} disparities, block {block}");
        let params = block_matching(0, disparities, block);
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), [left, right]) in runtimes.iter().zip(&sets) {
            let run = move || {
                black_box(feat::stereo_match(ctx, left, right, &params).unwrap());
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let run = || {
            let [left, right] = &on_wgsl;
            let out: cv_hal::GpuTensor<f32> = wgsl.stereo_match(left, right, &params).unwrap();
            black_box(out);
            wait_wgsl(wgsl);
        };
        contenders.push(("WGSL".into(), Box::new(run)));
        race(10, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_hough_lines() {
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let (data, h, w) = frame(16);
    for (low, high) in [(200.0, 900.0), (60.0, 180.0)] {
        let edges = cpu_canny(&data, w, low, high, false);
        let count = edges.iter().filter(|&&v| v > 0.0).count();
        println!("1920x1080 hough_lines, 1 pixel, 1 degree, {count} edge pixels");
        let theta = std::f32::consts::PI / 180.0;
        let on_wgsl = cpu_tensor(edges.clone(), h, w).to_gpu_ctx(wgsl).unwrap();
        let images: Vec<_> = runtimes
            .iter()
            .map(|(_, ctx)| image(ctx, &edges, h, w))
            .collect();
        let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
        for ((rt, ctx), img) in runtimes.iter().zip(&images) {
            let run = move || {
                black_box(feat::hough_lines(ctx, img, 1.0, theta, 300).unwrap());
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let run = || {
            black_box(wgsl.hough_lines(&on_wgsl, 1.0, theta, 300).unwrap());
        };
        contenders.push(("WGSL".into(), Box::new(run)));
        race(20, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_hough_circles() {
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();
    let (h, w) = (1080, 1920);
    let places = noise(5, 3 * 60);
    let drawn: Vec<_> = places
        .chunks_exact(3)
        .map(|p| {
            (
                i32::from(p[0]) * 7 + 60,
                i32::from(p[1]) * 4 + 30,
                12 + i32::from(p[2]) / 9,
            )
        })
        .collect();
    let img = disks(h, w, &drawn);
    let edges = cpu_canny(&img, w, 100.0, 300.0, false);
    // Votes go along the gradient, which a mask of 0 and 255 has too.
    let count = edges.iter().filter(|&&v| v > 0.0).count();
    println!("1920x1080 hough_circles, radii 10 to 40, {count} edge pixels");
    let on_cpu = cpu_tensor(edges.clone(), h, w);
    let cpu = CpuBackend::new().unwrap();
    let on_wgsl = on_cpu.to_gpu_ctx(wgsl).unwrap();
    let images: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| image(ctx, &edges, h, w))
        .collect();
    let mut contenders: Vec<(String, Box<dyn FnMut() + '_>)> = Vec::new();
    for ((rt, ctx), img) in runtimes.iter().zip(&images) {
        let run = move || {
            black_box(feat::hough_circles(ctx, img, 10.0, 40.0, 30).unwrap());
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    let run = || {
        black_box(wgsl.hough_circles(&on_wgsl, 10.0, 40.0, 30).unwrap());
    };
    contenders.push(("WGSL".into(), Box::new(run)));
    let run = || {
        black_box(cpu.hough_circles(&on_cpu, 10.0, 40.0, 30).unwrap());
    };
    contenders.push(("CPU".into(), Box::new(run)));
    race(10, &mut contenders);
}
