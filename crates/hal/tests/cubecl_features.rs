//! The CubeCL feature kernels against OpenCV and the CPU backend.
//!
//! The OpenCV values are from 4.13, for the inputs [`noise`] and the helpers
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
use std::time::Instant;

use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_core::{CpuTensor, FeatureMatch, Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
use cv_hal::gpu_kernels::cubecl_features as feat;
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
/// and the tile.
#[test]
fn hamming_agrees_with_the_cpu() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        for bytes in [1, 2, 3, 4, 5, 15, 16, 17, 32, 61, 64, 128, 1024, 1030] {
            for (nq, nt) in [(1, 1), (1, 2), (9, 15), (64, 64), (65, 65), (130, 129)] {
                let (query, train) = descriptor_sets(bytes, nq, nt);
                let q = cpu_tensor(query.clone(), nq, bytes);
                let t = cpu_tensor(train.clone(), nt, bytes);
                for ratio in [0.0, 0.8, 1.0, f32::NAN] {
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
