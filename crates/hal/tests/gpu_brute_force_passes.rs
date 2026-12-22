//! Brute-force kernels visit their targets in passes of 16384, so that no
//! single submission holds the GPU for long. With several passes and an uneven
//! last one, the results must be those of one loop over all targets.

use cv_core::storage::Storage as _;
use cv_core::{CpuTensor, Tensor, TensorShape};
use cv_hal::GpuTensor;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels as kernels;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use nalgebra::{Point3, Vector3};

/// Two full passes and part of a third, not a multiple of the 256-item tiles.
const TARGETS: usize = 2 * 16384 + 1001;

fn context() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipped, no GPU: {e}");
            None
        }
    }
}

struct Random(u32);

impl Random {
    fn bits(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// Multiples of 1/64 in `[-8, 8)`: squared distances are exact in `f32`,
    /// and ties occur.
    fn coordinate(&mut self) -> f32 {
        (self.bits() % 1024) as f32 / 64.0 - 8.0
    }

    fn points(&mut self, n: usize) -> Vec<Vector3<f32>> {
        (0..n)
            .map(|_| Vector3::from_fn(|_, _| self.coordinate()))
            .collect()
    }
}

fn cloud(ctx: &GpuContext, points: &[Vector3<f32>]) -> GpuTensor<f32> {
    let data = points.iter().flat_map(|p| [p.x, p.y, p.z, 1.0]).collect();
    let cpu: CpuTensor<f32> = Tensor::from_vec(data, TensorShape::new(1, points.len(), 4)).unwrap();
    cpu.to_gpu_ctx(ctx).unwrap()
}

#[test]
fn nearest_neighbours() {
    use kernels::spatial_gpu::{
        batch_nearest_neighbors, batch_nearest_neighbors_cpu, build_kdtree,
    };
    let Some(ctx) = context() else { return };
    let mut random = Random(7);
    let points = random.points(TARGETS);
    let queries = random.points(100);
    let tree = build_kdtree(&ctx, &points).unwrap();
    let all = batch_nearest_neighbors_cpu(&ctx, &tree, &queries, 128).unwrap();
    // Above 32 neighbours the kernel scans the points more than once.
    for k in [1, 12, 32, 33, 100, 128] {
        let gpu = batch_nearest_neighbors(&ctx, &tree, &queries, k).unwrap();
        for (gpu, all) in gpu.iter().zip(&all) {
            assert_eq!(gpu, &all[..k as usize], "k = {k}");
        }
    }
}

#[test]
fn nearest_neighbours_of_few_points_and_odd_queries() {
    use kernels::spatial_gpu::{
        batch_nearest_neighbors, batch_nearest_neighbors_cpu, build_kdtree,
    };
    let Some(ctx) = context() else { return };
    let mut random = Random(5);
    let mut queries = random.points(65);
    queries.push(Vector3::new(f32::NAN, 0.0, 0.0));
    queries.push(Vector3::repeat(f32::MAX));
    queries.push(Vector3::new(0.0, f32::NEG_INFINITY, 0.0));
    queries.push(Vector3::repeat(1e19));
    let bits = |found: Vec<Vec<(u32, f32)>>| -> Vec<Vec<(u32, u32)>> {
        let query = |q: Vec<(u32, f32)>| q.into_iter().map(|(i, d)| (i, d.to_bits())).collect();
        found.into_iter().map(query).collect()
    };
    for n in [1, 3, 40, 257] {
        let tree = build_kdtree(&ctx, &random.points(n)).unwrap();
        for k in [1, 5, 50] {
            let gpu = batch_nearest_neighbors(&ctx, &tree, &queries, k).unwrap();
            let cpu = batch_nearest_neighbors_cpu(&ctx, &tree, &queries, k).unwrap();
            assert_eq!(bits(gpu), bits(cpu), "n = {n}, k = {k}");
        }
    }
}

#[test]
fn icp_correspondences() {
    let Some(ctx) = context() else { return };
    let mut random = Random(11);
    let targets = random.points(TARGETS);
    let sources = random.points(300);
    let found = kernels::icp::icp_correspondences(
        &ctx,
        &cloud(&ctx, &sources),
        &cloud(&ctx, &targets),
        0.4,
    )
    .unwrap();
    let mut expected = Vec::new();
    for (i, s) in sources.iter().enumerate() {
        let mut best = (usize::MAX, f32::MAX);
        for (j, t) in targets.iter().enumerate() {
            let d = (s - t).norm_squared();
            if d <= 0.4 * 0.4 && d < best.1 {
                best = (j, d);
            }
        }
        if best.0 != usize::MAX {
            expected.push((i, best.0, best.1.sqrt()));
        }
    }
    assert!(expected.len() > 100);
    assert_eq!(found.len(), expected.len());
    for (f, e) in found.iter().zip(&expected) {
        assert_eq!((f.0, f.1), (e.0, e.1));
        assert!((f.2 - e.2).abs() <= 1e-6 * e.2, "{f:?} {e:?}");
    }
}

#[test]
fn descriptor_matches() {
    const BYTES: usize = 32;
    let Some(ctx) = context() else { return };
    let mut random = Random(13);
    let mut set =
        |n: usize| -> Vec<u8> { (0..n * BYTES).map(|_| (random.bits() >> 9) as u8).collect() };
    let (query, train) = (set(150), set(TARGETS));
    let upload = |data: &[u8]| -> GpuTensor<u8> {
        let shape = TensorShape::new(1, data.len() / BYTES, BYTES);
        let cpu: CpuTensor<u8> = Tensor::from_vec(data.to_vec(), shape).unwrap();
        cpu.to_gpu_ctx(&ctx).unwrap()
    };
    let ratio = 0.97;
    let found = kernels::matching::match_descriptors(&ctx, &upload(&query), &upload(&train), ratio)
        .unwrap();
    let mut expected = Vec::new();
    for (i, q) in query.chunks_exact(BYTES).enumerate() {
        let (mut best, mut second, mut at) = (u32::MAX, u32::MAX, 0);
        for (j, t) in train.chunks_exact(BYTES).enumerate() {
            let d: u32 = q.iter().zip(t).map(|(a, b)| (a ^ b).count_ones()).sum();
            if d < best {
                (second, best, at) = (best, d, j);
            } else if d < second {
                second = d;
            }
        }
        if best as f32 <= ratio * second as f32 {
            expected.push((i as i32, at as i32, best as f32));
        }
    }
    let found: Vec<_> = found
        .matches
        .iter()
        .map(|m| (m.query_idx, m.train_idx, m.distance))
        .collect();
    assert!(expected.len() > 20, "{}", expected.len());
    assert_eq!(found, expected);
}

/// Triangles stacked along z in random order: a ray hits many of them, spread
/// over all passes, and must report the nearest.
#[test]
fn ray_hits_and_vertex_normals() {
    let Some(ctx) = context() else { return };
    let mut random = Random(17);
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for _ in 0..TARGETS {
        let (x, y, z) = (
            random.coordinate(),
            random.coordinate(),
            random.coordinate(),
        );
        let n = vertices.len() as u32;
        vertices.extend([
            Point3::new(x, y, z),
            Point3::new(x + 2.0, y, z),
            Point3::new(x, y + 2.0, z),
        ]);
        faces.push([n, n + 1, n + 2]);
    }
    let rays: Vec<_> = (0..200)
        .map(|_| {
            let o = Point3::new(random.coordinate(), random.coordinate(), -20.0);
            (o, Vector3::new(0.0, 0.0, 1.0))
        })
        .collect();
    let hits = kernels::raycasting::cast_rays(&ctx, &rays, &vertices, &faces).unwrap();
    let mut some = 0;
    for ((origin, _), hit) in rays.iter().zip(&hits) {
        let nearest = faces
            .iter()
            .map(|f| vertices[f[0] as usize])
            .filter(|v| {
                let (u, w) = ((origin.x - v.x) / 2.0, (origin.y - v.y) / 2.0);
                u >= 0.0 && w >= 0.0 && u + w <= 1.0
            })
            .map(|v| v.z + 20.0)
            .min_by(f32::total_cmp);
        assert_eq!(hit.map(|h| h.0), nearest);
        some += usize::from(nearest.is_some());
    }
    assert!(some > 150);

    // Every vertex is shared by faces of all passes: a fan around a few hubs.
    let hubs = 5u32;
    let mut vertices = random.points(400);
    vertices.truncate(400);
    let vertices: Vec<Point3<f32>> = vertices.into_iter().map(Point3::from).collect();
    let faces: Vec<[u32; 3]> = (0..TARGETS)
        .map(|_| {
            [
                random.bits() % hubs,
                hubs + random.bits() % 200,
                205 + random.bits() % 195,
            ]
        })
        .collect();
    let normals = kernels::mesh_gpu::compute_vertex_normals(&ctx, &vertices, &faces).unwrap();
    let mut sums = vec![Vector3::<f64>::zeros(); vertices.len()];
    for f in &faces {
        let [a, b, c] = f.map(|i| vertices[i as usize].coords.cast::<f64>());
        for &i in f {
            sums[i as usize] += (b - a).cross(&(c - a));
        }
    }
    for (i, (n, s)) in normals.iter().zip(&sums).enumerate() {
        let error = (n.cast::<f64>() - s.normalize()).norm();
        assert!(error < 1e-3, "vertex {i}: {n:?} {:?}", s.normalize());
    }
}

/// More points than one block of queries (65536) has.
#[test]
fn normals_of_a_sphere() {
    let Some(ctx) = context() else { return };
    let mut random = Random(19);
    let n = 66_000;
    let points: Vec<Vector3<f32>> = (0..n)
        .map(|_| {
            Vector3::from_fn(|_, _| random.bits() as f32 / u32::MAX as f32 * 2.0 - 1.0).normalize()
        })
        .collect();
    let data = points.iter().flat_map(|p| [p.x, p.y, p.z, 1.0]).collect();
    let cpu: CpuTensor<f32> = Tensor::from_vec(data, TensorShape::new(4, n, 1)).unwrap();
    let normals =
        kernels::pointcloud::compute_normals_fast_gpu(&ctx, &cpu.to_gpu_ctx(&ctx).unwrap(), 16)
            .unwrap()
            .to_cpu_ctx(&ctx)
            .unwrap();
    let normals = normals.storage.as_slice().unwrap();
    let mut worst = 1.0f32;
    for (p, n) in points.iter().zip(normals.chunks_exact(4)) {
        worst = worst.min(p.dot(&Vector3::new(n[0], n[1], n[2])).abs());
    }
    assert!(worst > 0.99, "{worst}");
}
