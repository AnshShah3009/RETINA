//! Correctness of the CubeCL 3D and matching kernels on realistic clouds.
//!
//! `cubecl_kernels_test.rs` checks the same wrappers on tens of points drawn
//! from the unit cube. The cases here are the ones that data cannot reach:
//! 20k-point surfaces against Open3D 0.20 (literals below), ties, NaN, `k`
//! above the point count, empty clouds, and coordinates outside the range a
//! caller declared.
//!
//! Every test runs on each runtime the build links: always wgpu, and CUDA as
//! well when the `cuda` feature of `cubecl` is on and a device is present.

#![cfg(feature = "cubecl")]

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_hal::gpu_kernels::cubecl_backend as be;
use cv_hal::gpu_kernels::cubecl_optimized as opt;
use cv_hal::gpu_kernels::cubecl_proto as proto;

/// Distance written to a k-NN slot no point fills; its index is 0.
const EMPTY_SLOT: f32 = 1e30;

fn clients() -> Vec<(&'static str, Client)> {
    let mut out = vec![("wgpu", cubecl::Device::Wgpu(WgpuDevice::default()).client())];
    if let Ok(cuda) = cubecl::Device::cuda(0) {
        out.push(("cuda", cuda.client()));
    }
    out
}

fn ctx(c: &Client) -> opt::OptimizedContext {
    opt::OptimizedContext::new(c.clone(), false)
}

fn up(c: &Client, data: &[f32], shape: Vec<usize>) -> TensorHandle {
    proto::tensor_from_slice(c, data, shape).expect("upload")
}

fn up_points(c: &Client, data: &[f32]) -> TensorHandle {
    up(c, data, vec![data.len() / 3, 3])
}

fn down(c: &Client, t: &TensorHandle) -> Vec<f32> {
    proto::tensor_to_slice(c, t).expect("readback")
}

fn down_u32(c: &Client, t: &TensorHandle) -> Vec<u32> {
    proto::tensor_to_slice_u32(c, t).expect("readback")
}

/// Xorshift32 mapped to 24-bit fixed point in `[-1, 1)`: every value is exact
/// in `f32`, so the Python script that produced the Open3D literals generates
/// the same clouds bit for bit.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 8388608.0 - 1.0
    }
}

/// `n` samples of `z = xy/4 + x^3/8` over `[-2, 2)^2` with unit normals.
fn surface(n: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let (mut points, mut normals) = (Vec::with_capacity(n * 3), Vec::with_capacity(n * 3));
    for _ in 0..n {
        let x = rng.next() * 2.0;
        let y = rng.next() * 2.0;
        points.extend([x, y, 0.25 * x * y + 0.125 * x * x * x]);
        let a = 0.25 * y + 0.375 * x * x;
        let b = 0.25 * x;
        let l = (a * a + b * b + 1.0f32).sqrt();
        normals.extend([-a / l, -b / l, 1.0 / l]);
    }
    (points, normals)
}

fn fnv(values: impl IntoIterator<Item = u32>) -> u64 {
    values.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        (h ^ v as u64).wrapping_mul(0x100_0000_01b3)
    })
}

fn dist_sq(a: &[f32], b: &[f32]) -> f32 {
    let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    x * x + y * y + z * z
}

/// Brute-force k-NN in the order the kernels promise: ascending distance, the
/// smaller index first on a tie, NaN distances never returned.
fn cpu_knn(points: &[f32], queries: &[f32], k: usize) -> (Vec<f32>, Vec<u32>) {
    let (mut dists, mut idxs) = (Vec::new(), Vec::new());
    for q in queries.chunks_exact(3) {
        let mut all: Vec<(f32, u32)> = points
            .chunks_exact(3)
            .enumerate()
            .map(|(i, p)| (dist_sq(q, p), i as u32))
            .filter(|(d, _)| !d.is_nan())
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        all.resize(all.len().max(k), (EMPTY_SLOT, 0));
        dists.extend(all[..k].iter().map(|e| e.0));
        idxs.extend(all[..k].iter().map(|e| e.1));
    }
    (dists, idxs)
}

#[track_caller]
fn assert_rel(what: &str, got: &[f32], want: &[f32], rel: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rel * w.abs(),
            "{what}[{i}]: got {g}, want {w}"
        );
    }
}

/// Runs both public k-NN entry points; they must agree with `want` exactly in
/// the indices and to rounding in the distances.
#[track_caller]
fn check_knn(points: &[f32], queries: &[f32], k: usize, want: &(Vec<f32>, Vec<u32>)) {
    for (name, c) in clients() {
        let (p, q) = (up_points(&c, points), up_points(&c, queries));
        for (entry, (d, i)) in [
            (
                "backend",
                be::knn(&be::CubeCLContext::new(c.clone()), &p, &q, k).unwrap(),
            ),
            ("optimized", opt::knn(&ctx(&c), &p, &q, k, 0.0).unwrap()),
        ] {
            assert_eq!(down_u32(&c, &i), want.1, "{name} {entry} k={k} indices");
            assert_rel(
                &format!("{name} {entry} k={k} distances"),
                &down(&c, &d),
                &want.0,
                1e-6,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Output layout
// ---------------------------------------------------------------------------

/// CUDA pads the rows of a tensor allocated with `TensorHandle::empty`, while
/// the kernels write flat row-major offsets, so every padded output read back
/// as rows from the wrong place followed by uninitialised memory.
#[test]
fn outputs_have_the_row_major_strides_the_kernels_write_with() {
    for (name, c) in clients() {
        let ctx = ctx(&c);
        let img = up(&c, &[1.0; 2 * 3 * 7 * 11], vec![2, 3, 7, 11]);
        let w = up(&c, &[1.0; 5 * 3 * 3 * 3], vec![5, 3, 3, 3]);
        let dw = up(&c, &[1.0; 3 * 3 * 3], vec![3, 3, 3]);
        let tw = up(&c, &[1.0; 3 * 5 * 3 * 3], vec![3, 5, 3, 3]);
        let points = up_points(&c, &[0.5; 21]);
        for (what, t) in [
            ("leaky_relu", opt::leaky_relu(&ctx, &img).unwrap()),
            ("add_relu", opt::add_relu(&ctx, &img, &img).unwrap()),
            ("conv2d", opt::conv2d(&ctx, &img, &w, 1, 1).unwrap()),
            (
                "conv2d_tiled",
                opt::conv2d_tiled(&ctx, &img, &w, 1, 1).unwrap(),
            ),
            (
                "depthwise",
                opt::depthwise_conv2d(&ctx, &img, &dw, 1, 1).unwrap(),
            ),
            (
                "transposed",
                opt::transposed_conv2d(&ctx, &img, &tw, 2, 1, 1).unwrap(),
            ),
            (
                "pairwise",
                opt::pairwise_squared_distance(&ctx, &points).unwrap(),
            ),
            ("knn", opt::knn(&ctx, &points, &points, 5, 0.0).unwrap().1),
            (
                "voxel_hash",
                be::voxel_hash(&be::CubeCLContext::new(c.clone()), &points, 1.0).unwrap(),
            ),
            (
                "jacobian",
                opt::icp_jacobian_rows(&ctx, &points, &points, &points).unwrap(),
            ),
        ] {
            let dims = &t.shape()[..];
            let want: Vec<usize> = (0..dims.len())
                .map(|d| dims[d + 1..].iter().product())
                .collect();
            assert_eq!(t.strides()[..], want[..], "{name} {what} {:?}", t.shape());
        }
    }
}

// ---------------------------------------------------------------------------
// k-NN
// ---------------------------------------------------------------------------

/// `KDTreeFlann::search_knn_vector_3d(q, 8)` of Open3D 0.20 over the same
/// 20k-point surface: FNV-1a of all 24k indices, and the distance sum.
#[test]
fn knn_matches_open3d_on_a_20k_surface() {
    let (points, _) = surface(20_000, 12345);
    let (queries, _) = surface(3_000, 777);
    for (name, c) in clients() {
        let (p, q) = (up_points(&c, &points), up_points(&c, &queries));
        let (d, i) = opt::knn(&ctx(&c), &p, &q, 8, 0.0).unwrap();
        let idx = down_u32(&c, &i);
        assert_eq!(
            idx[..8],
            [6138, 13543, 2835, 4715, 2977, 3533, 14695, 10774],
            "{name}"
        );
        assert_eq!(fnv(idx), 0x802f_2b88_cb1e_d128, "{name}");
        let sum: f64 = down(&c, &d).iter().map(|&v| v as f64).sum();
        assert!((sum - 35.397_602_722_6).abs() < 1e-4, "{name}: {sum}");
    }
}

/// Open3D's `search_hybrid_vector_3d(q, 0.03, 8)` finds 1456 neighbours for the
/// first 500 queries.
#[test]
fn knn_radius_matches_open3d_hybrid_search() {
    let (points, _) = surface(20_000, 12345);
    let (queries, _) = surface(500, 777);
    for (name, c) in clients() {
        let (p, q) = (up_points(&c, &points), up_points(&c, &queries));
        let (d, _) = opt::knn(&ctx(&c), &p, &q, 8, 0.03).unwrap();
        let found = down(&c, &d).iter().filter(|&&v| v < EMPTY_SLOT).count();
        assert_eq!(found, 1456, "{name}");
    }
}

#[test]
fn knn_ties_keep_the_smaller_index_for_every_tail_length() {
    // An integer lattice: distances are exact and most of them are shared.
    let lattice: Vec<f32> = (0..343)
        .flat_map(|i| [(i % 7) as f32, (i / 7 % 7) as f32, (i / 49) as f32])
        .collect();
    let queries = [3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 2.5, 3.5, 1.0, 6.0, 0.0, 3.0];
    for n in [343, 342, 341, 340, 5, 3, 1] {
        for k in [1, 2, 7, 32] {
            let points = &lattice[..n * 3];
            check_knn(points, &queries, k, &cpu_knn(points, &queries, k));
        }
    }
}

#[test]
fn knn_never_returns_a_nan_point_and_leaves_a_nan_query_empty() {
    let (mut points, _) = surface(1_001, 5);
    for i in [0, 1, 2, 3, 6, 500, 1_000] {
        points[i * 3 + i % 3] = f32::NAN;
    }
    let (mut queries, _) = surface(70, 6);
    queries[4] = f32::NAN;
    // On top of a point that is itself NaN in one coordinate only.
    queries[6] = points[1_000 * 3];
    for k in [1, 5] {
        let want = cpu_knn(&points, &queries, k);
        assert_eq!(want.0[k], EMPTY_SLOT, "query 1 is NaN");
        check_knn(&points, &queries, k, &want);
    }
}

#[test]
fn knn_finds_points_further_than_the_empty_slot_value() {
    // Squared distances of 1e32 and 4e32: finite, above the 1e30 padding.
    let points = [1e16, 0.0, 0.0, 0.0, 2e16, 0.0];
    let queries = [0.0, 0.0, 0.0];
    let want = (vec![1e32, 4e32, EMPTY_SLOT], vec![0, 1, 0]);
    check_knn(&points, &queries, 3, &want);
}

#[test]
fn knn_of_an_empty_cloud_is_all_padding_and_of_no_queries_is_empty() {
    let queries = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    for (name, c) in clients() {
        let none = up(&c, &[], vec![0, 3]);
        let some = up_points(&c, &queries);
        for (d, i) in [
            be::knn(&be::CubeCLContext::new(c.clone()), &none, &some, 4).unwrap(),
            opt::knn(&ctx(&c), &none, &some, 4, 0.0).unwrap(),
        ] {
            assert_eq!(down(&c, &d), [EMPTY_SLOT; 8], "{name}");
            assert_eq!(down_u32(&c, &i), [0; 8], "{name}");
        }
        for (d, i) in [
            be::knn(&be::CubeCLContext::new(c.clone()), &some, &none, 4).unwrap(),
            opt::knn(&ctx(&c), &some, &none, 4, 0.0).unwrap(),
        ] {
            assert_eq!(d.shape()[..], [0, 4], "{name}");
            assert_eq!(i.shape()[..], [0, 4], "{name}");
        }
        // The client must still work afterwards.
        assert_eq!(down(&c, &some), queries, "{name}");
    }
}

// ---------------------------------------------------------------------------
// Pairwise distance
// ---------------------------------------------------------------------------

#[test]
fn pairwise_distance_checks_its_shape_and_accepts_an_empty_cloud() {
    for (name, c) in clients() {
        let b = be::CubeCLContext::new(c.clone());
        let two = up_points(&c, &[0.0, 0.0, 0.0, 1.0, 2.0, 2.0]);
        assert_eq!(
            down(&c, &be::pairwise_squared_distance(&b, &two, 2).unwrap()),
            [0.0, 9.0, 9.0, 0.0],
            "{name}"
        );
        // The kernel is launched unchecked: a count above the tensor's reads
        // past its end.
        assert!(be::pairwise_squared_distance(&b, &two, 3).is_err());
        let flat = up(&c, &[0.0; 6], vec![6]);
        assert!(be::pairwise_squared_distance(&b, &flat, 2).is_err());

        let none = up(&c, &[], vec![0, 3]);
        let d = be::pairwise_squared_distance(&b, &none, 0).unwrap();
        assert_eq!(d.shape()[..], [0, 0], "{name}");
        let d = opt::pairwise_squared_distance(&ctx(&c), &none).unwrap();
        assert_eq!(d.shape()[..], [0, 0], "{name}");
        assert_eq!(down(&c, &two).len(), 6, "{name}: client still works");
    }
}

#[test]
fn pairwise_distance_matches_cpu_on_3k_points() {
    let (points, _) = surface(3_000, 9);
    let want: Vec<f32> = points
        .chunks_exact(3)
        .flat_map(|a| points.chunks_exact(3).map(move |b| dist_sq(a, b)))
        .collect();
    for (name, c) in clients() {
        let p = up_points(&c, &points);
        let got = down(&c, &opt::pairwise_squared_distance(&ctx(&c), &p).unwrap());
        assert_rel(name, &got, &want, 1e-6);
    }
}

// ---------------------------------------------------------------------------
// Morton codes
// ---------------------------------------------------------------------------

fn cpu_morton(points: &[f32], lo: f32, hi: f32, bits: u32) -> Vec<u32> {
    let levels = ((1u32 << bits) - 1) as f32;
    // `as u32` saturates and maps NaN to 0.
    let cell = |v: f32| (((v - lo) / (hi - lo) * levels).min(levels)) as u32;
    points
        .chunks_exact(3)
        .map(|p| {
            // `f32::min` would turn NaN into `levels`.
            let [x, y, z] = [p[0], p[1], p[2]].map(|v| if v.is_nan() { 0 } else { cell(v) });
            cv_hal::gpu_kernels::morton_encode(x, y, z)
        })
        .collect()
}

#[test]
fn morton_codes_match_cpu_on_100k_points_for_every_width() {
    // The bounds span a power of two, so the division is exact even on a
    // backend whose f32 division is not correctly rounded.
    let (points, _) = surface(100_000, 21);
    for (name, c) in clients() {
        let p = up_points(&c, &points);
        for bits in 1..=10 {
            let got = down_u32(
                &c,
                &opt::morton_codes(&ctx(&c), &p, -2.0, 2.0, bits).unwrap(),
            );
            let want = cpu_morton(&points, -2.0, 2.0, bits);
            assert_eq!(got, want, "{name} bits={bits}");
        }
    }
}

#[test]
fn morton_codes_clamp_points_outside_the_bounds() {
    // Above the bounds the cell index used to exceed `num_bits` bits, and the
    // interleave kept its low bits: a point just past the maximum corner got a
    // code near 0.
    let points = [
        1.25,
        2.0,
        1e9,
        -0.5,
        -1e9,
        0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
        f32::NAN,
        1.0,
        0.0,
    ];
    let full = cv_hal::gpu_kernels::morton_encode;
    for (name, c) in clients() {
        let p = up_points(&c, &points);
        for (bits, m) in [(1, 1), (4, 15), (10, 1023)] {
            let got = down_u32(
                &c,
                &opt::morton_codes(&ctx(&c), &p, 0.0, 1.0, bits).unwrap(),
            );
            assert_eq!(
                got,
                [full(m, m, m), 0, full(m, 0, m), full(0, m, 0)],
                "{name} bits={bits}"
            );
        }
    }
}

#[test]
fn morton_codes_of_an_empty_cloud_are_empty() {
    for (name, c) in clients() {
        let none = up(&c, &[], vec![0, 3]);
        let codes = opt::morton_codes(&ctx(&c), &none, 0.0, 1.0, 10).unwrap();
        assert_eq!(codes.shape()[..], [0], "{name}");
        assert_eq!(down(&c, &up(&c, &[1.0], vec![1])), [1.0], "{name}");
    }
}

// ---------------------------------------------------------------------------
// Voxel grid
// ---------------------------------------------------------------------------

/// Open3D's `voxel_down_sample(0.25)` keeps 487 points of the 20k surface, one
/// per occupied voxel of a grid that starts half a voxel below the minimum.
#[test]
fn voxel_coordinates_group_points_like_open3d_voxel_down_sample() {
    let (points, _) = surface(20_000, 12345);
    let origin: [f32; 3] = std::array::from_fn(|axis| {
        let min = points
            .iter()
            .skip(axis)
            .step_by(3)
            .fold(f32::MAX, |m, &v| m.min(v));
        min - 0.125
    });
    for (name, c) in clients() {
        let b = be::CubeCLContext::new(c.clone());
        let p = up_points(&c, &points);
        let count = |origin| {
            let cells = down_u32(&c, &be::voxel_coordinates(&b, &p, origin, 0.25).unwrap());
            let cells: std::collections::HashSet<[u32; 3]> =
                cells.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect();
            cells.len()
        };
        assert_eq!(count(origin), 487, "{name}");
        assert_eq!(count([0.0; 3]), 423, "{name}");
    }
}

#[test]
fn voxel_coordinates_round_down_and_settle_values_i32_cannot_hold() {
    #[rustfmt::skip]
    let points = [
        -0.5, 0.5, -1.0,
        2.5, -2.5, 0.0,
        f32::NAN, f32::INFINITY, f32::NEG_INFINITY,
        1e12, -1e12, 7.0,
    ];
    #[rustfmt::skip]
    let want = [
        -1, 0, -1,
        2, -3, 0,
        i32::MIN, 2147483520, i32::MIN,
        2147483520, i32::MIN, 7,
    ];
    for (name, c) in clients() {
        let b = be::CubeCLContext::new(c.clone());
        let p = up_points(&c, &points);
        let got = down_u32(&c, &be::voxel_coordinates(&b, &p, [0.0; 3], 1.0).unwrap());
        assert_eq!(
            got.iter().map(|&v| v as i32).collect::<Vec<_>>(),
            want,
            "{name}"
        );
        assert!(be::voxel_coordinates(&b, &p, [0.0; 3], f32::NAN).is_err());
        let none = up(&c, &[], vec![0, 3]);
        let cells = be::voxel_coordinates(&b, &none, [0.0; 3], 1.0).unwrap();
        assert_eq!(cells.shape()[..], [0, 3], "{name}");
    }
}

// ---------------------------------------------------------------------------
// Histogram and argmax
// ---------------------------------------------------------------------------

#[test]
fn histogram_counts_out_of_range_values_in_the_end_bins_and_skips_nan() {
    // The documented contract is a clamp. Values more than one bin width above
    // the maximum were dropped instead, while those below the minimum were not.
    let values = [
        -5.0,
        -0.01,
        0.0,
        0.49,
        0.5,
        1.0,
        1.2,
        7.0,
        1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for (name, c) in clients() {
        let t = up(&c, &values, vec![values.len()]);
        let h = down_u32(&c, &opt::histogram(&ctx(&c), &t, 2, 0.0, 1.0).unwrap());
        assert_eq!(h, [5, 6], "{name}");
    }
}

#[test]
fn histogram_matches_cpu_on_a_million_values() {
    let mut rng = Rng(99);
    let values: Vec<f32> = (0..1_000_000).map(|_| rng.next()).collect();
    // Bin edges at multiples of 1/128 of exact fixed-point values: no rounding.
    let mut want = vec![0u32; 256];
    for v in &values {
        want[((v + 1.0) * 128.0) as usize] += 1;
    }
    for (name, c) in clients() {
        let t = up(&c, &values, vec![1000, 1000]);
        let h = down_u32(&c, &opt::histogram(&ctx(&c), &t, 256, -1.0, 1.0).unwrap());
        assert_eq!(h, want, "{name}");
    }
}

#[test]
fn argmax_ignores_nan_wherever_it_sits() {
    for (name, c) in clients() {
        for nan_at in [0, 255, 256, 257, 512, 999] {
            let mut v: Vec<f32> = (0..1000).map(|i| -((i % 300) as f32) - 1.0).collect();
            v[nan_at] = f32::NAN;
            let (best, best_i) = v.iter().enumerate().filter(|(_, x)| !x.is_nan()).fold(
                (f32::NEG_INFINITY, 0),
                |b, (i, &x)| {
                    if x > b.0 { (x, i) } else { b }
                },
            );
            let t = up(&c, &v, vec![1000]);
            assert_eq!(
                opt::argmax(&ctx(&c), &t).unwrap(),
                (best, best_i as u32),
                "{name} NaN at {nan_at}"
            );
        }
        // A block that is NaN throughout, next to one that is not.
        let mut v = vec![f32::NAN; 600];
        v[300] = -7.0;
        let t = up(&c, &v, vec![600]);
        assert_eq!(opt::argmax(&ctx(&c), &t).unwrap(), (-7.0, 300), "{name}");

        let t = up(&c, &[f32::NAN; 3], vec![3]);
        let (v, i) = opt::argmax(&ctx(&c), &t).unwrap();
        assert!(v.is_nan() && i == 0, "{name}: all NaN gives ({v}, {i})");

        let t = up(&c, &[f32::NAN, f32::NEG_INFINITY], vec![2]);
        assert_eq!(
            opt::argmax(&ctx(&c), &t).unwrap(),
            (f32::NEG_INFINITY, 1),
            "{name}"
        );
    }
}

#[test]
fn argmax_of_a_million_values_keeps_the_first_of_equal_maxima() {
    let mut rng = Rng(3);
    let mut v: Vec<f32> = (0..1_000_001).map(|_| rng.next()).collect();
    for i in [999_999, 1_000_000, 700_001, 700_000] {
        v[i] = 2.0;
    }
    for (name, c) in clients() {
        let t = up(&c, &v, vec![v.len()]);
        assert_eq!(opt::argmax(&ctx(&c), &t).unwrap(), (2.0, 700_000), "{name}");
    }
}

// ---------------------------------------------------------------------------
// ICP
// ---------------------------------------------------------------------------

/// A source point with no nearest target contributes nothing. It used to be
/// paired with target 0 and the made-up normal `(0, 0, 1)`: beyond `1e5` from
/// every target because the search started at a squared distance of `1e10`, and
/// for NaN because no comparison succeeds. One such point put NaN, or a
/// residual of its full distance, into the normal equations.
#[test]
fn icp_points_without_a_correspondence_have_zero_rows() {
    let target = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0];
    let normals = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let source = [f32::NAN, 0.0, 0.0, 4.0, 3.0, 2.0, 2e5, 0.0, 7.0];
    for (name, c) in clients() {
        let (s, t, n) = (
            up_points(&c, &source),
            up_points(&c, &target),
            up_points(&c, &normals),
        );
        let r = opt::point_to_plane_icp(&ctx(&c), &s, &t, &n).unwrap();
        // The far point's nearest target is 1, whose normal is y.
        assert_eq!(down(&c, &r), [0.0, 3.0, 0.0], "{name}");
        let j = opt::icp_jacobian_rows(&ctx(&c), &s, &t, &n).unwrap();
        #[rustfmt::skip]
        let want = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, -2.0, 0.0, 4.0,
            0.0, 1.0, 0.0, -7.0, 0.0, 2e5,
        ];
        assert_eq!(down(&c, &j), want, "{name}");
        let (jtj, jtr) = opt::accumulate_normal_equations(&c, &j, &r).unwrap();
        assert_eq!(jtr, [0.0, 3.0, 0.0, -6.0, 0.0, 12.0], "{name}");
        assert_eq!(jtj[7], 2.0, "{name}");
    }
}

/// One million rows: a running `f32` sum stops resolving its addends.
#[test]
fn icp_normal_equations_of_a_million_rows_match_f64() {
    let n = 1_000_000;
    let mut rng = Rng(17);
    let rows: Vec<f32> = (0..n * 6).map(|_| rng.next() + 1.0).collect();
    let residuals: Vec<f32> = (0..n).map(|_| rng.next() * 0.01 + 0.01).collect();
    let (mut jtj, mut jtr) = ([0.0f64; 36], [0.0f64; 6]);
    for (j, &r) in rows.chunks_exact(6).zip(&residuals) {
        for a in 0..6 {
            jtr[a] += j[a] as f64 * r as f64;
            for b in 0..6 {
                jtj[a * 6 + b] += j[a] as f64 * j[b] as f64;
            }
        }
    }
    for (name, c) in clients() {
        let j = up(&c, &rows, vec![n, 6]);
        let r = up(&c, &residuals, vec![n]);
        let (gj, gr) = opt::accumulate_normal_equations(&c, &j, &r).unwrap();
        assert_rel(&format!("{name} JtJ"), &gj, &jtj.map(|v| v as f32), 1e-6);
        assert_rel(&format!("{name} Jtr"), &gr, &jtr.map(|v| v as f32), 1e-6);
    }
}

/// The rigid motion the Open3D literals below were computed for.
fn pose() -> nalgebra::Matrix4<f32> {
    #[rustfmt::skip]
    let m = nalgebra::Matrix4::new(
        0.99995, -0.00999983, 0.0, 0.02,
        0.00999983, 0.99995, 0.0, -0.01,
        0.0, 0.0, 1.0, 0.015,
        0.0, 0.0, 0.0, 1.0,
    );
    m
}

/// The Gauss-Newton step, composed as Open3D's `TransformVector6dToMatrix4d`
/// does: `Rz * Ry * Rx`.
fn step(e: &opt::IcpNormalEquations) -> nalgebra::Matrix4<f64> {
    use nalgebra::{Matrix6, Rotation3, Translation3, Vector6};
    let jtj = Matrix6::from_row_slice(&e.jtj.map(f64::from));
    let jtr = Vector6::from_row_slice(&e.jtr.map(f64::from));
    let x = jtj.cholesky().expect("positive definite").solve(&-jtr);
    (Translation3::new(x[0], x[1], x[2]) * Rotation3::from_euler_angles(x[3], x[4], x[5]))
        .to_homogeneous()
}

/// `evaluate_registration` and
/// `TransformationEstimationPointToPlane::compute_transformation` of Open3D
/// 0.20: 3000 source points moved by `pose()` against 20k target points, for
/// three correspondence distances. Checks which pairs are found, the residual,
/// and the pose update the normal equations lead to.
#[test]
fn icp_step_matches_open3d() {
    let (target, normals) = surface(20_000, 12345);
    let (source, _) = surface(3_000, 777);
    #[rustfmt::skip]
    let cases: [(f32, usize, u64, f64, [f64; 12]); 3] = [
        (0.05, 2990, 0x3084_d0df_e018_219a, 0.012455206773527272, [
            9.99949755e-01, 1.00149022e-02, -4.35135583e-04, -1.98352229e-02,
            -1.00149020e-02, 9.99949850e-01, 2.77528325e-06, 1.33307499e-02,
            4.35141555e-04, 1.58269640e-06, 9.99999905e-01, -1.49315054e-02,
        ]),
        (0.02, 1565, 0xd62e_7393_437d_392d, 0.009350465474099932, [
            9.99950173e-01, 9.97252124e-03, -4.46986525e-04, -1.98447750e-02,
            -9.97250868e-03, 9.99950273e-01, 3.03279027e-05, 1.33005486e-02,
            4.47266743e-04, -2.58688145e-05, 9.99999900e-01, -1.49288213e-02,
        ]),
        (10.0, 3000, 0x6f3f_1849_5275_9330, 0.012457360731302231, [
            9.99949738e-01, 1.00165760e-02, -4.34708757e-04, -1.98366519e-02,
            -1.00165757e-02, 9.99949833e-01, 3.03416230e-06, 1.33297281e-02,
            4.34717341e-04, 1.32028336e-06, 9.99999906e-01, -1.49315147e-02,
        ]),
    ];
    let moved: Vec<f32> = source
        .chunks_exact(3)
        .flat_map(|p| {
            let q = pose() * nalgebra::Vector4::new(p[0], p[1], p[2], 1.0);
            [q.x, q.y, q.z]
        })
        .collect();
    for (name, c) in clients() {
        let ctx = ctx(&c);
        let (s, t, n) = (
            up_points(&c, &source),
            up_points(&c, &target),
            up_points(&c, &normals),
        );
        for (max_dist, count, pairs_fnv, rmse, want) in &cases {
            let what = format!("{name} max_dist={max_dist}");
            let m = up_points(&c, &moved);
            let (_, nearest) = opt::icp_correspondences(&ctx, &m, &t, *max_dist).unwrap();
            let pairs: Vec<u32> = (0..)
                .zip(down_u32(&c, &nearest))
                .filter(|&(_, t)| t != opt::NO_CORRESPONDENCE)
                .flat_map(|(s, t)| [s, t])
                .collect();
            assert_eq!(fnv(pairs.iter().copied()), *pairs_fnv, "{what}");

            let fused = opt::icp_normal_equations(&ctx, &s, &t, &n, &pose(), *max_dist).unwrap();
            let pairs = TensorHandle::new_contiguous(
                vec![pairs.len() / 2, 2],
                c.create_from_slice(bytemuck::cast_slice(&pairs)),
                proto::u32_storage(),
            );
            let paired = opt::icp_accumulate(&ctx, &s, &t, &n, &pairs, &pose()).unwrap();
            for e in [fused, paired] {
                assert_eq!(e.correspondences, *count, "{what}");
                let got = (e.squared_error as f64 / *count as f64).sqrt();
                assert!((got - rmse).abs() < 1e-7, "{what}: rmse {got} vs {rmse}");
                let got = step(&e);
                for (i, w) in want.iter().enumerate() {
                    let g = got[(i / 4, i % 4)];
                    assert!((g - w).abs() < 1e-6, "{what} T[{i}]: {g} vs {w}");
                }
            }
        }
    }
}

/// Arbitrary pairs, not nearest neighbours, and three that index past the end
/// of a cloud, which the CPU backend skips.
#[test]
fn icp_accumulate_matches_the_cpu_backend_and_skips_bad_pairs() {
    use cv_core::CpuTensor;
    use cv_hal::context::ComputeContext;
    let (target, normals) = surface(500, 31);
    let (source, _) = surface(400, 32);
    let mut pairs: Vec<(u32, u32)> = (0..400).map(|i| (i, (i * 7) % 500)).collect();
    pairs.extend([(400, 0), (0, 500), (u32::MAX, u32::MAX)]);
    let vec4 = |p: &[f32]| {
        let data: Vec<f32> = as_vec4(p).into_iter().flatten().collect();
        let shape = cv_core::TensorShape::new(1, data.len() / 4, 4);
        CpuTensor::from_vec(data, shape).unwrap()
    };
    let (jtj, jtr) = cv_hal::cpu::CpuBackend::new()
        .unwrap()
        .icp_accumulate(
            &vec4(&source),
            &vec4(&target),
            &vec4(&normals),
            &pairs,
            &pose(),
        )
        .unwrap();
    let flat: Vec<u32> = pairs.iter().flat_map(|&(s, t)| [s, t]).collect();
    for (name, c) in clients() {
        let pairs = TensorHandle::new_contiguous(
            vec![flat.len() / 2, 2],
            c.create_from_slice(bytemuck::cast_slice(&flat)),
            proto::u32_storage(),
        );
        let e = opt::icp_accumulate(
            &ctx(&c),
            &up_points(&c, &source),
            &up_points(&c, &target),
            &up_points(&c, &normals),
            &pairs,
            &pose(),
        )
        .unwrap();
        assert_eq!(e.correspondences, 400, "{name}");
        for a in 0..6 {
            assert!((e.jtr[a] - jtr[a]).abs() < 1e-3, "{name} Jtr[{a}]");
            for b in 0..6 {
                let (g, w) = (e.jtj[a * 6 + b], jtj[(a, b)]);
                assert!((g - w).abs() < 1e-3, "{name} JtJ[{a}][{b}]: {g} vs {w}");
            }
        }
    }
}

#[test]
fn icp_step_without_correspondences_is_a_zero_system() {
    let id = nalgebra::Matrix4::identity();
    for (name, c) in clients() {
        let ctx = ctx(&c);
        let none = up(&c, &[], vec![0, 3]);
        let one = up_points(&c, &[1.0, 2.0, 3.0]);
        let nan = up_points(&c, &[f32::NAN, 2.0, 3.0]);
        for (s, t) in [(&none, &one), (&one, &none), (&nan, &one)] {
            let e = opt::icp_normal_equations(&ctx, s, t, t, &id, 1.0).unwrap();
            assert_eq!(e.correspondences, 0, "{name}");
            assert_eq!((e.jtj, e.jtr), ([0.0; 36], [0.0; 6]), "{name}");
        }
        // Exactly at `max_dist` is still in range, the next float is not.
        let near = up_points(&c, &[1.5, 2.0, 3.0]);
        for (max_dist, found) in [(0.5, 1), (0.499_999_97, 0), (0.0, 0)] {
            let e = opt::icp_normal_equations(&ctx, &near, &one, &one, &id, max_dist).unwrap();
            assert_eq!(e.correspondences, found, "{name} {max_dist}");
        }
        assert!(opt::icp_normal_equations(&ctx, &one, &one, &one, &id, f32::NAN).is_err());
        assert!(opt::icp_normal_equations(&ctx, &one, &one, &none, &id, 1.0).is_err());
        assert!(opt::icp_accumulate(&ctx, &one, &one, &one, &one, &id).is_err());
    }
}

#[test]
fn icp_accepts_an_empty_source() {
    for (name, c) in clients() {
        let none = up(&c, &[], vec![0, 3]);
        let t = up_points(&c, &[0.0, 0.0, 1.0]);
        let r = opt::point_to_plane_icp(&ctx(&c), &none, &t, &t).unwrap();
        let j = opt::icp_jacobian_rows(&ctx(&c), &none, &t, &t).unwrap();
        assert_eq!(r.shape()[..], [0], "{name}");
        assert_eq!(j.shape()[..], [0, 6], "{name}");
        let (jtj, jtr) = opt::accumulate_normal_equations(&c, &j, &r).unwrap();
        assert_eq!((jtj, jtr), ([0.0; 36], [0.0; 6]), "{name}");
    }
}

// ---------------------------------------------------------------------------
// Timing against the hand-written WGSL
// ---------------------------------------------------------------------------
//
//   cargo test -p cv-hal --features cubecl --test cubecl_3d -- \
//       --ignored --nocapture --test-threads 1 timing
//
// Inputs are resident on the device before the clock starts, and every sample
// ends with the results read back to the host.

fn gpu() -> &'static cv_hal::gpu::GpuContext {
    use cv_hal::gpu::GpuContext;
    GpuContext::global()
        .or_else(|_| pollster::block_on(GpuContext::init_global()))
        .expect("wgpu adapter")
}

/// Median milliseconds of each candidate, after a warm-up that compiles the
/// kernels. The candidates take turns within every sample, so other load on the
/// GPU falls on all of them.
fn print_medians(what: &str, samples: usize, runs: &mut [(&str, Box<dyn FnMut() + '_>)]) {
    let mut ms = vec![Vec::new(); runs.len()];
    for sample in 0..samples + 2 {
        for ((_, run), ms) in runs.iter_mut().zip(&mut ms) {
            let start = std::time::Instant::now();
            run();
            if sample >= 2 {
                ms.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    print!("{what}:");
    for ((name, _), ms) in runs.iter().zip(&mut ms) {
        ms.sort_by(f64::total_cmp);
        print!("  {name} {:.2}", ms[samples / 2]);
    }
    println!("  ms");
}

fn as_vec4(points: &[f32]) -> Vec<[f32; 4]> {
    points
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2], 1.0])
        .collect()
}

/// Submit one compute pass of `source` over `buffers`, bound in order.
fn dispatch_wgsl(source: &str, buffers: &[&wgpu::Buffer], groups: u32) {
    let gpu = gpu();
    let pipeline = gpu.create_compute_pipeline(source, "main");
    let entries: Vec<_> = buffers
        .iter()
        .zip(0..)
        .map(|(b, binding)| wgpu::BindGroupEntry {
            binding,
            resource: b.as_entire_binding(),
        })
        .collect();
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
}

fn read_wgsl(buffer: &wgpu::Buffer, bytes: usize) -> Vec<f32> {
    let gpu = gpu();
    pollster::block_on(cv_hal::gpu_kernels::buffer_utils::read_buffer(
        gpu.device.clone(),
        &gpu.queue,
        buffer,
        0,
        bytes,
    ))
    .unwrap()
}

#[test]
#[ignore = "timing"]
fn timing_knn_against_knn_bruteforce_wgsl() {
    use cv_hal::gpu_kernels::buffer_utils::{create_buffer, create_buffer_uninit};
    use wgpu::BufferUsages as Usage;
    let gpu = gpu();
    println!("WGSL on {}", gpu.device.adapter_info().name);
    for (n, nq) in [
        (10_000, 10_000),
        (100_000, 10_000),
        (100_000, 100_000),
        (1_000_000, 100_000),
    ] {
        let (points, _) = surface(n, 12345);
        let (queries, _) = surface(nq, 777);
        for k in [1usize, 8, 32] {
            let samples = if n * nq > 10_000_000_000 { 5 } else { 21 };
            let bytes = nq * k * 8;
            let buffers = [
                create_buffer(&gpu.device, &as_vec4(&points), Usage::STORAGE),
                create_buffer(&gpu.device, &as_vec4(&queries), Usage::STORAGE),
                create_buffer_uninit(&gpu.device, bytes, Usage::STORAGE | Usage::COPY_SRC),
                create_buffer(
                    &gpu.device,
                    &[[n as u32, k as u32, nq as u32, 0]],
                    Usage::UNIFORM,
                ),
            ];
            let want = std::cell::RefCell::new(Vec::new());
            let run_wgsl = || {
                dispatch_wgsl(
                    include_str!("../src/gpu_kernels/knn_bruteforce.wgsl"),
                    &buffers.each_ref(),
                    (nq as u32).div_ceil(64),
                );
                *want.borrow_mut() = read_wgsl(&buffers[2], bytes);
            };
            let mut runs: Vec<(&str, Box<dyn FnMut()>)> = vec![("WGSL", Box::new(run_wgsl))];
            for (name, c) in clients() {
                let (p, q) = (up_points(&c, &points), up_points(&c, &queries));
                let want = &want;
                let run = move || {
                    let (d, i) = opt::knn(&ctx(&c), &p, &q, k, 0.0).unwrap();
                    let d = down(&c, &d);
                    down_u32(&c, &i);
                    let last = d.len() - 1;
                    assert!((d[last] - want.borrow()[last * 2]).abs() <= 1e-5, "{name}");
                };
                runs.push((name, Box::new(run)));
            }
            print_medians(&format!("knn n={n} q={nq} k={k}"), samples, &mut runs);
        }
    }
}

fn wgsl_cloud(points: &[f32]) -> cv_hal::GpuTensor<f32> {
    use cv_hal::storage::WgpuGpuStorage;
    let data = as_vec4(points);
    let buffer = cv_hal::gpu_kernels::buffer_utils::create_buffer(
        &gpu().device,
        &data,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    cv_core::Tensor {
        storage: WgpuGpuStorage::from_buffer(std::sync::Arc::new(buffer), data.len() * 4),
        shape: cv_core::TensorShape::new(1, data.len(), 4),
        dtype: cv_core::DataType::F32,
        _phantom: std::marker::PhantomData,
    }
}

/// Normal equations over given pairs. "WGSL fn" is `icp::icp_accumulate`, which
/// reads both clouds back to interleave them on the host; "WGSL kernel" is its
/// shader alone, with every input resident.
#[test]
#[ignore = "timing"]
fn timing_icp_accumulate_against_wgsl() {
    use cv_hal::gpu_kernels::buffer_utils::create_buffer;
    use wgpu::BufferUsages as Usage;
    for n in [10_000, 100_000, 1_000_000] {
        let (target, normals) = surface(n, 12345);
        let (source, _) = surface(n, 777);
        let pairs: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i)).collect();
        let flat: Vec<u32> = pairs.iter().flat_map(|&(s, t)| [s, t]).collect();
        let (ws, wt, wn) = (
            wgsl_cloud(&source),
            wgsl_cloud(&target),
            wgsl_cloud(&normals),
        );

        let device = &gpu().device;
        let interleaved: Vec<[f32; 4]> = as_vec4(&source)
            .into_iter()
            .zip(as_vec4(&target))
            .flat_map(|(s, t)| [s, t])
            .collect();
        let mut params = [0f32; 20];
        params[4..].copy_from_slice(pose().as_slice());
        let accumulator = Usage::STORAGE | Usage::COPY_SRC;
        let point_pairs = create_buffer(device, &interleaved, Usage::STORAGE);
        let normal_buffer = create_buffer(device, &as_vec4(&normals), Usage::STORAGE);
        let pair_buffer = create_buffer(device, &flat, Usage::STORAGE);
        let params = create_buffer(device, &params, Usage::UNIFORM);

        let mut runs: Vec<(&str, Box<dyn FnMut()>)> = vec![
            (
                "WGSL fn",
                Box::new(|| {
                    cv_hal::gpu_kernels::icp::icp_accumulate(gpu(), &ws, &wt, &wn, &pairs, &pose())
                        .unwrap();
                }),
            ),
            (
                "WGSL kernel",
                Box::new(|| {
                    let sums = create_buffer(device, &[0f32; 42], accumulator);
                    dispatch_wgsl(
                        include_str!("../shaders/icp_accumulate.wgsl"),
                        &[&point_pairs, &normal_buffer, &pair_buffer, &sums, &params],
                        (n as u32).div_ceil(256),
                    );
                    assert!(read_wgsl(&sums, 42 * 4)[0] > 0.0);
                }),
            ),
        ];
        for (name, c) in clients() {
            let (s, t, m) = (
                up_points(&c, &source),
                up_points(&c, &target),
                up_points(&c, &normals),
            );
            let p = TensorHandle::new_contiguous(
                vec![n, 2],
                c.create_from_slice(bytemuck::cast_slice(&flat)),
                proto::u32_storage(),
            );
            let run = move || {
                let e = opt::icp_accumulate(&ctx(&c), &s, &t, &m, &p, &pose()).unwrap();
                assert_eq!(e.correspondences, n);
            };
            runs.push((name, Box::new(run)));
        }
        let samples = if n == 1_000_000 { 5 } else { 21 };
        print_medians(&format!("icp_accumulate n={n}"), samples, &mut runs);
    }
}

/// A whole point-to-plane step: nearest neighbours within 0.05, then the normal
/// equations. The WGSL and CPU paths are the backend's `icp_correspondences`
/// followed by `icp_accumulate`; their source is moved to the target frame
/// beforehand, so they skip that part of the CubeCL step.
#[test]
#[ignore = "timing"]
fn timing_icp_step_against_wgsl_and_cpu() {
    use cv_hal::context::ComputeContext;
    let id = nalgebra::Matrix4::identity();
    for (ns, nt) in [(10_000, 10_000), (100_000, 100_000)] {
        let (target, normals) = surface(nt, 12345);
        let (source, _) = surface(ns, 777);
        let (ws, wt, wn) = (
            wgsl_cloud(&source),
            wgsl_cloud(&target),
            wgsl_cloud(&normals),
        );
        let host = |p: &[f32]| {
            let data: Vec<f32> = as_vec4(p).into_iter().flatten().collect();
            let shape = cv_core::TensorShape::new(1, data.len() / 4, 4);
            cv_core::CpuTensor::from_vec(data, shape).unwrap()
        };
        let (hs, ht, hn) = (host(&source), host(&target), host(&normals));
        let cpu = cv_hal::cpu::CpuBackend::new().unwrap();

        let mut runs: Vec<(&str, Box<dyn FnMut()>)> = vec![
            (
                "CPU",
                Box::new(|| {
                    let pairs: Vec<(u32, u32)> = cpu
                        .icp_correspondences(&hs, &ht, 0.05)
                        .unwrap()
                        .iter()
                        .map(|&(s, t, _)| (s as u32, t as u32))
                        .collect();
                    cpu.icp_accumulate(&hs, &ht, &hn, &pairs, &id).unwrap();
                }),
            ),
            (
                "WGSL",
                Box::new(|| {
                    use cv_hal::gpu_kernels::icp;
                    let pairs: Vec<(u32, u32)> = icp::icp_correspondences(gpu(), &ws, &wt, 0.05)
                        .unwrap()
                        .iter()
                        .map(|&(s, t, _)| (s as u32, t as u32))
                        .collect();
                    icp::icp_accumulate(gpu(), &ws, &wt, &wn, &pairs, &id).unwrap();
                }),
            ),
        ];
        for (name, c) in clients() {
            let (s, t, m) = (
                up_points(&c, &source),
                up_points(&c, &target),
                up_points(&c, &normals),
            );
            let run = move || {
                let e = opt::icp_normal_equations(&ctx(&c), &s, &t, &m, &id, 0.05).unwrap();
                assert!(e.correspondences > ns / 2);
            };
            runs.push((name, Box::new(run)));
        }
        print_medians(&format!("icp step {ns} x {nt}"), 11, &mut runs);
    }
}
