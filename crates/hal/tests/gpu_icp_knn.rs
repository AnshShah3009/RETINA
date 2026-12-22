//! GPU ICP and k-nearest-neighbour kernels on realistic clouds: against
//! Open3D 0.20 literals, `f64` references and the CPU backend.

use cv_core::storage::CpuStorage;
use cv_core::{Tensor, TensorShape};
use cv_hal::GpuTensor;
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::icp;
use cv_hal::tensor_ext::TensorToGpu;
use nalgebra::{Matrix4, Matrix6, Rotation3, Translation3, Vector3, Vector6};
use std::sync::OnceLock;
use std::time::Instant;

fn gpu() -> Option<&'static GpuContext> {
    static GPU: OnceLock<Option<GpuContext>> = OnceLock::new();
    let gpu = GPU.get_or_init(|| GpuContext::new().ok());
    if gpu.is_none() {
        eprintln!("skipped: no GPU adapter");
    }
    gpu.as_ref()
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
fn surface(n: usize, seed: u32) -> (Vec<Vector3<f32>>, Vec<Vector3<f32>>) {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            let x = rng.next() * 2.0;
            let y = rng.next() * 2.0;
            let a = 0.25 * y + 0.375 * x * x;
            let b = 0.25 * x;
            let l = (a * a + b * b + 1.0f32).sqrt();
            (
                Vector3::new(x, y, 0.25 * x * y + 0.125 * x * x * x),
                Vector3::new(-a / l, -b / l, 1.0 / l),
            )
        })
        .unzip()
}

/// The `(1, n, 4)` layout of the ICP kernels.
fn cloud(points: &[Vector3<f32>]) -> Tensor<f32, CpuStorage<f32>> {
    let data = points.iter().flat_map(|p| [p.x, p.y, p.z, 1.0]).collect();
    Tensor::from_vec(data, TensorShape::new(1, points.len(), 4)).unwrap()
}

fn on_gpu(gpu: &GpuContext, points: &[Vector3<f32>]) -> GpuTensor<f32> {
    cloud(points).to_gpu_ctx(gpu).unwrap()
}

/// Median milliseconds of `run`, after two warm-up calls.
fn median_ms(samples: usize, mut run: impl FnMut()) -> f64 {
    run();
    run();
    let mut ms: Vec<f64> = (0..samples)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    ms[samples / 2]
}

/// The normal equations in `f64`, straight from their definition.
fn reference(
    source: &[Vector3<f32>],
    target: &[Vector3<f32>],
    normals: &[Vector3<f32>],
    pairs: &[(u32, u32)],
    transform: &Matrix4<f32>,
) -> (Matrix6<f64>, Vector6<f64>, f64) {
    let transform = transform.cast::<f64>();
    let mut total = (Matrix6::zeros(), Vector6::zeros(), 0.0);
    for &(s, t) in pairs {
        let p = transform
            .transform_point(&source[s as usize].cast().into())
            .coords;
        let n = normals[t as usize].cast::<f64>();
        let r = n.dot(&(p - target[t as usize].cast::<f64>()));
        let lever = p.cross(&n);
        let j = Vector6::new(n.x, n.y, n.z, lever.x, lever.y, lever.z);
        total.0 += j * j.transpose();
        total.1 += j * r;
        total.2 += r * r;
    }
    total
}

/// The rigid motion the Open3D literals below were computed for.
fn pose() -> Matrix4<f32> {
    #[rustfmt::skip]
    let m = Matrix4::new(
        0.99995, -0.00999983, 0.0, 0.02,
        0.00999983, 0.99995, 0.0, -0.01,
        0.0, 0.0, 1.0, 0.015,
        0.0, 0.0, 0.0, 1.0,
    );
    m
}

/// `|a - b|` relative to `scale`, the largest entry.
fn relative_error<R: nalgebra::Dim, C: nalgebra::Dim, S, Q>(
    got: &nalgebra::Matrix<f64, R, C, S>,
    want: &nalgebra::Matrix<f64, R, C, Q>,
) -> f64
where
    S: nalgebra::RawStorage<f64, R, C>,
    Q: nalgebra::RawStorage<f64, R, C>,
{
    let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want.iter())
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    worst / largest
}

/// 300k pairs 500 units from the origin, against `f64` sums. One running `f32`
/// total, which the GPU kept with compare-exchange loops and the CPU with a plain
/// one, left the matrix off by 1e-5 of its largest entry.
#[test]
fn icp_accumulate_is_exact_to_f32_far_from_the_origin() {
    let n = 300_000;
    let shift = Vector3::new(500.0, -300.0, 200.0);
    let (mut target, normals) = surface(n, 12345);
    let (mut source, _) = surface(n, 777);
    for p in target.iter_mut().chain(&mut source) {
        *p += shift;
    }
    let pairs: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i)).collect();
    let (jtj, jtr, _) = reference(&source, &target, &normals, &pairs, &pose());
    let check = |name: &str, (a, b): (Matrix6<f32>, Vector6<f32>)| {
        let (a, b) = (
            relative_error(&a.cast(), &jtj),
            relative_error(&b.cast(), &jtr),
        );
        println!("{name}: JtJ {a:.1e}, Jtr {b:.1e}");
        assert!(a < 1e-7 && b < 1e-7, "{name}: JtJ {a:.1e}, Jtr {b:.1e}");
    };
    let (s, t, m) = (cloud(&source), cloud(&target), cloud(&normals));
    let cpu = CpuBackend::new().unwrap();
    check(
        "CPU",
        cpu.icp_accumulate(&s, &t, &m, &pairs, &pose()).unwrap(),
    );
    if let Some(gpu) = gpu() {
        let up = |p: &[Vector3<f32>]| on_gpu(gpu, p);
        let (s, t, m) = (up(&source), up(&target), up(&normals));
        check(
            "GPU",
            gpu.icp_accumulate(&s, &t, &m, &pairs, &pose()).unwrap(),
        );
    }
}

/// The `f64` system can be solved where the `f32` one has a negative
/// eigenvalue: every eigenvalue matches the reference.
#[test]
fn icp_normal_equations_stay_positive_definite_far_from_the_origin() {
    let Some(gpu) = gpu() else { return };
    let (mut target, normals) = surface(90_000, 12345);
    for p in &mut target {
        *p += Vector3::new(500.0, -300.0, 200.0);
    }
    let (t, m) = (on_gpu(gpu, &target), on_gpu(gpu, &normals));
    let id = Matrix4::identity();
    let e = icp::icp_normal_equations(gpu, &t, &t, &m, &id, 1e-3).unwrap();
    assert_eq!(e.correspondences, target.len());
    let pairs: Vec<(u32, u32)> = (0..target.len() as u32).map(|i| (i, i)).collect();
    let (jtj, ..) = reference(&target, &target, &normals, &pairs, &id);
    // In the units registration solves in: lever arms about the centre.
    let centre = Vector3::new(500.0, -300.0, 200.0);
    let mut local = Matrix6::<f64>::identity();
    local
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(-centre).cross_matrix());
    let eigenvalues = |m: &Matrix6<f64>| {
        let mut e = (local * m * local.transpose()).symmetric_eigenvalues();
        e.as_mut_slice().sort_by(f64::total_cmp);
        e
    };
    let (got, want) = (eigenvalues(&e.jtj), eigenvalues(&jtj));
    for (g, w) in got.iter().zip(&want) {
        assert!((g / w - 1.0).abs() < 1e-4, "eigenvalues {got} vs {want}");
    }
}

/// `evaluate_registration` and
/// `TransformationEstimationPointToPlane::compute_transformation` of Open3D
/// 0.20: 3000 source points moved by `pose()` against 20k target points, for
/// three correspondence distances. Checks which pairs are found (a hash of
/// them), the residual, and the pose update the normal equations lead to.
#[test]
fn icp_step_matches_open3d() {
    let Some(gpu) = gpu() else { return };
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
    let moved: Vec<Vector3<f32>> = source
        .iter()
        .map(|p| pose().transform_point(&(*p).into()).coords)
        .collect();
    let up = |p: &[Vector3<f32>]| on_gpu(gpu, p);
    let (s, moved, t, m) = (up(&source), up(&moved), up(&target), up(&normals));
    for (max_dist, count, pairs_fnv, rmse, want) in cases {
        let found = gpu.icp_correspondences(&moved, &t, max_dist).unwrap();
        let pairs: Vec<(u32, u32)> = found.iter().map(|c| (c.0 as u32, c.1 as u32)).collect();
        let hash = pairs
            .iter()
            .flat_map(|&(s, t)| [s, t])
            .fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                (h ^ v as u64).wrapping_mul(0x100_0000_01b3)
            });
        assert_eq!(hash, pairs_fnv, "max_dist={max_dist}");

        let e = icp::icp_normal_equations(gpu, &s, &t, &m, &pose(), max_dist).unwrap();
        assert_eq!(e.correspondences, count, "max_dist={max_dist}");
        let got = (e.squared_error / count as f64).sqrt();
        assert!((got - rmse).abs() < 1e-7, "rmse {got} vs {rmse}");
        let (jtj, jtr) = gpu.icp_accumulate(&s, &t, &m, &pairs, &pose()).unwrap();
        for (jtj, jtr) in [(e.jtj, e.jtr), (jtj.cast(), jtr.cast())] {
            // Composed as Open3D's `TransformVector6dToMatrix4d` does.
            let x = jtj.cholesky().expect("positive definite").solve(&-jtr);
            let step = (Translation3::new(x[0], x[1], x[2])
                * Rotation3::from_euler_angles(x[3], x[4], x[5]))
            .to_homogeneous();
            for (i, w) in want.iter().enumerate() {
                let g = step[(i / 4, i % 4)];
                assert!(
                    (g - w).abs() < 1e-6,
                    "max_dist={max_dist} T[{i}]: {g} vs {w}"
                );
            }
        }
    }
}

/// Pairs that index past the end of either cloud are dropped on both backends,
/// wherever they sit in the list and also when nothing else is left.
#[test]
fn icp_accumulate_drops_pairs_past_the_end_like_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuBackend::new().unwrap();
    let (target, normals) = surface(500, 31);
    let (source, _) = surface(400, 32);
    let bad = [(400, 0), (0, 500), (u32::MAX, u32::MAX)];
    let mut pairs = bad.to_vec();
    pairs.extend((0..400).map(|i| (i, (i * 7) % 500)));
    pairs.extend(bad);
    let (s, t, m) = (cloud(&source), cloud(&target), cloud(&normals));
    let up = |p: &[Vector3<f32>]| on_gpu(gpu, p);
    let (gs, gt, gm) = (up(&source), up(&target), up(&normals));
    for pairs in [&pairs[..], &bad, &pairs[..4], &pairs[..70]] {
        let want = cpu.icp_accumulate(&s, &t, &m, pairs, &pose()).unwrap();
        let got = gpu.icp_accumulate(&gs, &gt, &gm, pairs, &pose()).unwrap();
        for (g, w) in got.0.iter().zip(&want.0).chain(got.1.iter().zip(&want.1)) {
            assert!((g - w).abs() <= 1e-6 * want.0.max(), "{g} vs {w}");
        }
    }
    // One normal fewer than targets: the last target has none.
    let short = up(&normals[..499]);
    let (jtj, jtr) = gpu
        .icp_accumulate(&gs, &gt, &short, &[(0, 499)], &pose())
        .unwrap();
    assert_eq!((jtj, jtr), (Matrix6::zeros(), Vector6::zeros()));
    // A NaN in a pair that counts is reported, not hidden.
    let nan = up(&[Vector3::new(f32::NAN, 0.0, 0.0)]);
    let (_, jtr) = gpu
        .icp_accumulate(&nan, &gt, &gm, &[(0, 0)], &pose())
        .unwrap();
    assert!(jtr.iter().any(|v| v.is_nan()));
}

/// The search started at a squared distance of `1e10`, so a target further than
/// `1e5` was never found however large the limit was.
#[test]
fn icp_correspondences_reach_beyond_a_distance_of_1e5() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuBackend::new().unwrap();
    let v = Vector3::new;
    let source = [v(2e5, 0.0, 7.0), v(f32::NAN, 0.0, 0.0), v(0.5, 0.0, 0.0)];
    let target = [v(0.0, 0.0, 0.0), v(5.0, 0.0, 0.0), v(1.0, 0.0, 0.0)];
    let (s, t) = (cloud(&source), cloud(&target));
    let (gs, gt) = (on_gpu(gpu, &source), on_gpu(gpu, &target));
    for (max_dist, want) in [
        // The first of two equally near targets wins.
        (f32::INFINITY, vec![(0, 1, 199995.0), (2, 0, 0.5)]),
        (1e6, vec![(0, 1, 199995.0), (2, 0, 0.5)]),
        // A target at exactly the limit counts.
        (0.5, vec![(2, 0, 0.5)]),
        (0.499_999_97, vec![]),
        (0.0, vec![]),
        (f32::NAN, vec![]),
    ] {
        assert_eq!(cpu.icp_correspondences(&s, &t, max_dist).unwrap(), want);
        assert_eq!(
            gpu.icp_correspondences(&gs, &gt, max_dist).unwrap(),
            want,
            "max_dist={max_dist}"
        );
    }
}

#[test]
fn icp_step_without_correspondences_is_a_zero_system() {
    let Some(gpu) = gpu() else { return };
    let id = Matrix4::identity();
    let up = |p: &[Vector3<f32>]| on_gpu(gpu, p);
    let one = up(&[Vector3::new(1.0, 2.0, 3.0)]);
    let (none, nan) = (up(&[]), up(&[Vector3::new(f32::NAN, 2.0, 3.0)]));
    for (s, t) in [(&none, &one), (&one, &none), (&nan, &one)] {
        let e = icp::icp_normal_equations(gpu, s, t, t, &id, 1.0).unwrap();
        assert_eq!((e.correspondences, e.squared_error), (0, 0.0));
        assert_eq!((e.jtj, e.jtr), (Matrix6::zeros(), Vector6::zeros()));
    }
    assert!(icp::icp_normal_equations(gpu, &one, &one, &none, &id, 1.0).is_err());
    for max_dist in [f32::NAN, -1.0] {
        assert!(icp::icp_normal_equations(gpu, &one, &one, &one, &id, max_dist).is_err());
    }
}

#[test]
#[ignore = "timing"]
fn timing_icp() {
    let gpu = gpu().expect("a GPU adapter");
    println!("{}", gpu.device.adapter_info().name);
    for n in [10_000usize, 100_000, 1_000_000] {
        let (target, normals) = surface(n, 12345);
        let (source, _) = surface(n, 777);
        let (s, t, m) = (
            on_gpu(gpu, &source),
            on_gpu(gpu, &target),
            on_gpu(gpu, &normals),
        );
        let pairs: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i)).collect();
        let samples = if n > 100_000 { 5 } else { 11 };
        let ms = median_ms(samples, || {
            gpu.icp_accumulate(&s, &t, &m, &pairs, &Matrix4::identity())
                .unwrap();
        });
        println!("accumulate {n}: {ms:.2} ms");
        if n <= 100_000 {
            let ms = median_ms(samples, || {
                gpu.icp_correspondences(&s, &t, 0.05).unwrap();
            });
            println!("correspondences {n} x {n}: {ms:.2} ms");
            let ms = median_ms(samples, || {
                icp::icp_normal_equations(gpu, &s, &t, &m, &Matrix4::identity(), 0.05).unwrap();
            });
            println!("step {n} x {n}: {ms:.2} ms");
        }
    }
}

#[test]
#[ignore = "timing"]
fn timing_knn() {
    use cv_hal::gpu_kernels::spatial_gpu;
    let gpu = gpu().expect("a GPU adapter");
    println!("{}", gpu.device.adapter_info().name);
    for (n, nq) in [
        (10_000, 10_000),
        (100_000, 10_000),
        (100_000, 100_000),
        (1_000_000, 100_000),
    ] {
        let (points, _) = surface(n, 12345);
        let (queries, _) = surface(nq, 777);
        let tree = spatial_gpu::build_kdtree(gpu, &points).unwrap();
        for k in [1, 8, 32, 128] {
            let samples = if n * nq > 10_000_000_000 { 5 } else { 21 };
            let ms = median_ms(samples, || {
                spatial_gpu::batch_nearest_neighbors(gpu, &tree, &queries, k).unwrap();
            });
            println!("knn n={n} q={nq} k={k}: {ms:.2} ms");
        }
    }
}
