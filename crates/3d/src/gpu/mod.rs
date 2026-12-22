//! GPU-Accelerated 3D Processing
//!
//! This module provides GPU-accelerated implementations of all major 3D algorithms.
//! Optimized for minimal GPU-CPU data transfers following Open3D patterns.

use cv_core::{Tensor, storage::Storage};
use cv_hal::context::ComputeContext;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::RuntimeRunner;
use nalgebra::{Matrix4, Point3, Vector3};
use rayon::prelude::*;
use tracing::{info, warn};

/// GPU-accelerated point cloud operations
pub mod point_cloud {
    use super::*;

    /// Transform every point, as [`Matrix4::transform_point`] does. Runs on the
    /// CPU: see [`transform_ctx`].
    pub fn transform(points: &[Point3<f32>], transform: &Matrix4<f32>) -> Vec<Point3<f32>> {
        let runner = cv_runtime::best_runner()
            .map(|(r, _)| r)
            .unwrap_or_else(|_| {
                // Fallback to CPU registry on error
                cv_runtime::orchestrator::RuntimeRunner::Sync(cv_hal::DeviceId(0))
            });
        transform_ctx(points, transform, &runner)
    }

    /// [`transform`] with an explicit runner, which is not used.
    ///
    /// The points start and end in host memory, and moving them costs more than
    /// the handful of multiplications each needs. Measured on an RTX 5070 against 24
    /// cores, `cv_hal::gpu_kernels::pointcloud_transform` with upload and
    /// readback took 2.3 ms for 100 000 points and 21 ms for a million; this
    /// takes 0.5 ms and 4.6 ms. That kernel is for points already on the GPU.
    pub fn transform_ctx(
        points: &[Point3<f32>],
        transform: &Matrix4<f32>,
        _runner: &RuntimeRunner,
    ) -> Vec<Point3<f32>> {
        points
            .par_iter()
            // Below this a second thread costs more than it saves.
            .with_min_len(16 * 1024)
            .map(|p| transform.transform_point(p))
            .collect()
    }

    /// Compute normals using the runtime scheduler
    pub fn compute_normals(points: &[Point3<f32>], k: usize) -> Vec<Vector3<f32>> {
        let runner = cv_runtime::best_runner()
            .map(|(r, _)| r)
            .unwrap_or_else(|_| {
                warn!("GPU not available for compute_normals, using CPU");
                cv_runtime::orchestrator::RuntimeRunner::Sync(cv_hal::DeviceId(0))
            });
        compute_normals_ctx(points, k, &runner)
    }

    pub fn compute_normals_ctx(
        points: &[Point3<f32>],
        k: usize,
        runner: &RuntimeRunner,
    ) -> Vec<Vector3<f32>> {
        if points.is_empty() {
            return Vec::new();
        }

        if let Ok(cv_hal::compute::ComputeDevice::Gpu(gpu)) = runner.device() {
            return compute_normals_gpu_with_ctx(points, k, gpu);
        }

        warn!("GPU compute_normals: runner.device() failed, falling back to CPU");
        compute_normals_cpu(points, k, 0.0)
    }

    fn compute_normals_gpu_with_ctx(
        points: &[Point3<f32>],
        k: usize,
        gpu: &cv_hal::gpu::GpuContext,
    ) -> Vec<Vector3<f32>> {
        info!(
            "compute_normals_gpu_with_ctx: {} points - using hybrid path (CPU kNN + GPU PCA)",
            points.len()
        );
        // The hybrid path is used rather than Morton + LBVH: CPU voxel-hash kNN,
        // then GPU batch PCA. (The LBVH's bind group layout was a real problem
        // and has since been fixed - it declared five storage bindings against a
        // device limit of four - but wiring it into this path is separate work,
        // and the hybrid path is correct as it stands.)
        //
        // The `gpu` argument is used for the PCA step. It was previously
        // underscore-prefixed and ignored, with the context looked up globally
        // instead - so a caller that passed one device could have had another
        // used, and on a machine with more than one GPU the two disagree. The
        // kNN step is CPU and is documented as such above.
        match cv_hal::gpu_kernels::pointcloud::compute_normals_from_covariances_gpu(
            gpu,
            &compute_covariances_parallel(points, k),
        ) {
            Ok(normals) => normals,
            Err(e) => {
                warn!("GPU PCA failed: {:?}, falling back to CPU", e);
                compute_normals_hybrid(points, k)
            }
        }
    }

    /// Estimate normals using tiled GPU brute-force kNN + analytic PCA.
    ///
    /// Each workgroup cooperatively loads tiles of 256 points into shared memory,
    /// giving 256x better memory bandwidth than naive global scans.
    ///
    /// Complexity: O(n²) but with ~256x lower bandwidth cost.
    /// Works well for small-medium clouds (1K-100K points).
    ///
    /// Falls back to CPU voxel-hash if GPU is unavailable.
    pub fn compute_normals_gpu_tiled(points: &[Point3<f32>], k: usize) -> Vec<Vector3<f32>> {
        if points.is_empty() {
            return Vec::new();
        }
        let k = k.min(points.len().saturating_sub(1)).max(3);

        let runner = cv_runtime::best_runner().ok().map(|(r, _)| r);
        if let Some(ref r) = runner
            && let Ok(cv_hal::compute::ComputeDevice::Gpu(gpu)) = r.device()
        {
            let pts: Vec<nalgebra::Vector3<f32>> = points.iter().map(|p| p.coords).collect();
            match cv_hal::gpu_kernels::pointcloud_gpu::compute_normals_tiled_gpu(
                gpu, &pts, k as u32,
            ) {
                Ok(n) => {
                    info!(
                        "GPU compute_normals_gpu_tiled: executed on GPU ({} points)",
                        points.len()
                    );
                    return n;
                }
                Err(e) => {
                    warn!(
                        "GPU tiled normals kernel failed: {:?}, falling back to CPU",
                        e
                    );
                }
            }
        }
        warn!("GPU not available for compute_normals_gpu_tiled, falling back to CPU");
        compute_normals_cpu(points, k, 0.0)
    }

    /// CPU path with optimized spatial hashing
    pub fn compute_normals_cpu(
        points: &[Point3<f32>],
        k: usize,
        voxel_size: f32,
    ) -> Vec<Vector3<f32>> {
        let k = k.min(points.len().saturating_sub(1)).max(3);
        let vs = if voxel_size > 0.0 {
            voxel_size
        } else {
            compute_adaptive_voxel_size(points, k)
        };

        map_nearest(points, k, vs, |neighbors| {
            compute_pca_normal(neighbors, points)
        })
        .into_iter()
        .map(|n| n.unwrap_or_else(Vector3::z))
        .collect()
    }

    /// Whether a point has a position; NaN and infinite coordinates do not.
    fn is_finite(p: &Point3<f32>) -> bool {
        p.coords.iter().all(|c| c.is_finite())
    }

    /// Call `f(neighbours)` with the exact `k` nearest neighbours of every
    /// point, itself excluded, as `(squared distance, index)` in no particular
    /// order; fewer than `k` only if the cloud has fewer. A point with a
    /// non-finite coordinate is nobody's neighbour and yields `None`.
    ///
    /// `vs` is the edge of the hash grid the search starts from. It changes the
    /// speed, not the answer. `k` must be at least 1.
    fn map_nearest<R: Send>(
        points: &[Point3<f32>],
        k: usize,
        vs: f32,
        f: impl Fn(&[(f32, usize)]) -> R + Sync,
    ) -> Vec<Option<R>> {
        // hashbrown::HashMap uses aHash — 3-5× faster than std SipHash for integer keys.
        let mut voxel_grid: hashbrown::HashMap<(i32, i32, i32), Vec<usize>> =
            hashbrown::HashMap::with_capacity(points.len() / 8);

        for (i, p) in points.iter().enumerate().filter(|(_, p)| is_finite(p)) {
            let vx = (p.x / vs).floor() as i32;
            let vy = (p.y / vs).floor() as i32;
            let vz = (p.z / vs).floor() as i32;
            voxel_grid.entry((vx, vy, vz)).or_default().push(i);
        }

        // Exact fallback for points the 27-voxel shell cannot answer. The
        // shell only contains a point's true k nearest neighbours when the
        // k-th of them lies within one voxel size (the ball then fits inside
        // the shell). In sparse regions - a wall of 25 points next to a dense
        // 10k-point floor, with the voxel size set by the whole cloud - the
        // shell held fewer than 3 points and the normal silently became
        // (0, 0, 1). Those points now get exact k-NN from a KD-tree, built
        // only if some point needs it.
        let kdtree = std::sync::OnceLock::new();
        let exact_knn = |center: &Point3<f32>| -> Vec<(f32, usize)> {
            let tree = kdtree.get_or_init(|| {
                let mut items: Vec<(Point3<f32>, usize)> = points
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, p)| is_finite(p))
                    .map(|(i, p)| (p, i))
                    .collect();
                crate::spatial::KDTree::build(&mut items)
            });
            tree.k_nearest_neighbors(center, k + 1)
                .into_iter()
                .map(|(p, idx, _)| ((p - center).norm_squared(), idx))
                .collect()
        };

        points
            .par_iter()
            .enumerate()
            .map(|(i, center)| {
                if !is_finite(center) {
                    return None;
                }
                let (vx, vy, vz) = (
                    (center.x / vs).floor() as i32,
                    (center.y / vs).floor() as i32,
                    (center.z / vs).floor() as i32,
                );

                let mut candidates: Vec<(f32, usize)> = Vec::with_capacity(27 * k);
                for dx in -1..=1i32 {
                    for dy in -1..=1i32 {
                        for dz in -1..=1i32 {
                            // `None` past the ends of i32, where a coordinate
                            // that is huge next to the voxel size saturates.
                            let key = (|| {
                                Some((
                                    vx.checked_add(dx)?,
                                    vy.checked_add(dy)?,
                                    vz.checked_add(dz)?,
                                ))
                            })();
                            if let Some(bucket) = key.and_then(|key| voxel_grid.get(&key)) {
                                for &idx in bucket {
                                    if idx != i {
                                        let p = points[idx];
                                        let dist = (center.x - p.x) * (center.x - p.x)
                                            + (center.y - p.y) * (center.y - p.y)
                                            + (center.z - p.z) * (center.z - p.z);
                                        candidates.push((dist, idx));
                                    }
                                }
                            }
                        }
                    }
                }

                // O(n) partial-select instead of O(n log n) full sort — we only need
                // the k smallest, not a fully sorted list.
                if candidates.len() > k {
                    candidates.select_nth_unstable_by(k - 1, |a, b| {
                        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    candidates.truncate(k);
                }
                let shell_is_exact =
                    candidates.len() >= k && candidates.iter().all(|&(d, _)| d <= vs * vs);
                if !shell_is_exact {
                    let exact: Vec<(f32, usize)> = exact_knn(center)
                        .into_iter()
                        .filter(|&(_, idx)| idx != i)
                        .take(k)
                        .collect();
                    return Some(f(&exact));
                }

                Some(f(&candidates))
            })
            .collect()
    }

    fn compute_pca_normal(neighbors: &[(f32, usize)], points: &[Point3<f32>]) -> Vector3<f32> {
        if neighbors.len() < 3 {
            return Vector3::z();
        }

        let mut centroid = nalgebra::Vector3::zeros();
        for &(_, idx) in neighbors.iter() {
            let p = points[idx];
            centroid += nalgebra::Vector3::new(p.x, p.y, p.z);
        }
        centroid /= neighbors.len() as f32;

        let mut covariance = nalgebra::Matrix3::zeros();
        for &(_, idx) in neighbors.iter() {
            let p = points[idx];
            let diff = nalgebra::Vector3::new(p.x, p.y, p.z) - centroid;
            covariance += diff * diff.transpose();
        }

        // 3-stage deflated power iteration: finds MINIMUM eigenvector of a 3×3
        // symmetric PSD matrix in 10 matrix-vector multiplications + cross product.
        // Significantly faster than full SVD for this single-result use case.
        min_eigenvector_3x3(&covariance)
    }

    /// Analytic minimum eigenvector of a 3×3 symmetric matrix.
    ///
    /// Matches Open3D PointCloudImpl.h / Geometric Tools RobustEigenSymmetric3x3.
    /// Uses the trigonometric (Cardano) method for eigenvalues and a cross-product
    /// approach for the eigenvector — no iteration, exact closed-form.
    pub fn min_eigenvector_3x3(m: &nalgebra::Matrix3<f32>) -> Vector3<f32> {
        // Single shared implementation lives in `cv-math` (also used by the
        // f64 CPU normal-estimation path and `cv-pointcloud`).
        cv_math::linalg::min_eigenvector_3x3(m)
    }

    /// Estimate normals on CPU using KDTree + analytic eigensolver.
    ///
    /// This is the classic approach used by Open3D and most 3D libraries.
    /// O(n log n) construction, O(n log k) queries.
    pub fn compute_normals_cpu_kdtree(points: &[Point3<f32>], k: usize) -> Vec<Vector3<f32>> {
        if points.is_empty() {
            return Vec::new();
        }
        let k = k.min(points.len().saturating_sub(1)).max(3);

        let pts_vec: Vec<Vec<f64>> = points
            .iter()
            .map(|p| vec![p.x as f64, p.y as f64, p.z as f64])
            .collect();

        let tree = match cv_math::spatial::KDTree::new(&pts_vec) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[CPU-KDTREE] Failed to build KDTree: {}", e);
                return vec![Vector3::z(); points.len()];
            }
        };

        points
            .par_iter()
            .enumerate()
            .map(|(i, center)| {
                let query = vec![center.x as f64, center.y as f64, center.z as f64];
                let neighbors = tree.query(&query, k + 1);
                let filtered: Vec<(f32, usize)> = neighbors
                    .into_iter()
                    .filter(|(idx, _)| *idx != i)
                    .take(k)
                    .map(|(idx, dist)| (dist as f32, idx))
                    .collect();

                compute_pca_normal(&filtered, points)
            })
            .collect()
    }

    /// Estimate a good voxel size in O(n) from the bounding box.
    ///
    /// Detects whether the cloud is 3-D, 2-D (flat), or 1-D (linear) and uses
    /// the appropriate density formula for each case. This handles degenerate
    /// inputs (flat planes, single-axis lines) without numerical issues.
    fn compute_adaptive_voxel_size(points: &[Point3<f32>], k: usize) -> f32 {
        // One infinite coordinate would make the voxel as large as the cloud.
        let finite = || points.iter().filter(|p| is_finite(p));
        let count = finite().count();
        if count < 2 {
            return 0.1;
        }
        let n = count as f32;

        let (mut min_x, mut min_y, mut min_z) = (f32::MAX, f32::MAX, f32::MAX);
        let (mut max_x, mut max_y, mut max_z) = (f32::MIN, f32::MIN, f32::MIN);
        for p in finite() {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            min_z = min_z.min(p.z);
            max_z = max_z.max(p.z);
        }

        let sx = (max_x - min_x).max(1e-9_f32);
        let sy = (max_y - min_y).max(1e-9_f32);
        let sz = (max_z - min_z).max(1e-9_f32);

        // Sort spans smallest → largest.
        //
        // `total_cmp` rather than `partial_cmp(..).unwrap()`. This is hardening,
        // not a fix for an observed panic: Rust's `f32::min`/`max` return the
        // *non-NaN* operand, so a single NaN coordinate is silently swallowed by
        // the sentinel accumulation above and never reaches this sort - verified,
        // `f32::MAX.min(f32::NAN) == f32::MAX`. The spans are therefore finite
        // today for any input whose coordinates are finite or NaN.
        //
        // `total_cmp` orders every bit pattern, so this line cannot panic even if
        // a NaN reaches it - which it could, since a span computed as
        // `n / (sx * sy * sz)` overflows to infinity or NaN for a degenerate
        // cloud, and `.max(1e-9)` on a NaN that is already the left operand
        // returns the finite bound rather than repairing it. An unwrap on a
        // comparison that can see NaN is a panic waiting for the input that
        // produces it.
        let mut spans = [sx, sy, sz];
        spans.sort_by(|a, b| a.total_cmp(b));
        let (s0, s1, s2) = (spans[0], spans[1], spans[2]);

        let vs = if s0 > s2 * 0.01 {
            // 3-D cloud — use volumetric density.
            let density = n / (sx * sy * sz);
            ((k as f32) / (8.0 * density)).cbrt()
        } else if s1 > s2 * 0.01 {
            // 2-D cloud (flat plane) — use areal density.
            let density_2d = n / (s1 * s2);
            ((k as f32) / (9.0 * density_2d)).sqrt()
        } else {
            // 1-D cloud (line) — use linear density.
            let density_1d = n / s2;
            (k as f32) / (3.0 * density_1d)
        };

        // Clamp: must be positive and at most half the second-largest span.
        let max_vs = (s1 / 2.0).max(1e-6_f32);
        vs.clamp(1e-6, max_vs)
    }

    /// Voxel downsampling; the same as [`super::voxel_downsample`].
    pub fn voxel_downsample(points: &[Point3<f32>], voxel_size: f32) -> Vec<Point3<f32>> {
        super::voxel_downsample(points, voxel_size)
    }

    // ── Approximate / fast-but-less-accurate methods ─────────────────────────

    /// Whether a cross product of length `len`, built from offsets whose
    /// lengths multiply to `scale` (summed, for several products), is too short
    /// to give a direction: the offsets are within ~1e-5 rad of collinear, the
    /// level of f32 rounding in the product, or the cloud has no extent.
    ///
    /// Relative, because `len` scales as the square of the point spacing: the
    /// absolute `len < 1e-10` this replaces rejected every normal of a cloud
    /// spaced below about 1e-5 (and accepted rounding noise of about 1e-8 from
    /// truly collinear neighbours at unit scale).
    fn is_degenerate_cross(len: f32, scale: f32) -> bool {
        !(len > 1e-5 * scale)
    }

    /// **Fast-approximate** normals: use k=3 neighbours only, skip full PCA.
    ///
    /// Instead of accumulating a covariance matrix, the normal is simply
    /// `cross(v1, v2)` where v1/v2 are the two displacement vectors to the
    /// two nearest neighbours. This is ~5× faster than the full PCA path at
    /// the cost of accuracy (sensitive to the specific two neighbours chosen).
    ///
    /// Suitable for real-time previews or initialising iterative algorithms.
    pub fn compute_normals_approx_cross(
        points: &[Point3<f32>],
        voxel_size: f32,
    ) -> Vec<Vector3<f32>> {
        if points.len() < 3 {
            return vec![Vector3::z(); points.len()];
        }
        let vs = if voxel_size > 0.0 {
            voxel_size
        } else {
            compute_adaptive_voxel_size(points, 6)
        };

        let mut grid: hashbrown::HashMap<(i32, i32, i32), Vec<usize>> =
            hashbrown::HashMap::with_capacity(points.len() / 8);
        for (i, p) in points.iter().enumerate() {
            grid.entry((
                (p.x / vs).floor() as i32,
                (p.y / vs).floor() as i32,
                (p.z / vs).floor() as i32,
            ))
            .or_default()
            .push(i);
        }

        points
            .par_iter()
            .enumerate()
            .map(|(i, c)| {
                let (vx, vy, vz) = (
                    (c.x / vs).floor() as i32,
                    (c.y / vs).floor() as i32,
                    (c.z / vs).floor() as i32,
                );
                let mut best = [(f32::MAX, 0usize); 2];
                for dx in -1..=1i32 {
                    for dy in -1..=1i32 {
                        for dz in -1..=1i32 {
                            if let Some(b) = grid.get(&(vx + dx, vy + dy, vz + dz)) {
                                for &idx in b {
                                    if idx == i {
                                        continue;
                                    }
                                    let p = points[idx];
                                    let d = (c.x - p.x) * (c.x - p.x)
                                        + (c.y - p.y) * (c.y - p.y)
                                        + (c.z - p.z) * (c.z - p.z);
                                    if d < best[0].0 {
                                        best[1] = best[0];
                                        best[0] = (d, idx);
                                    } else if d < best[1].0 {
                                        best[1] = (d, idx);
                                    }
                                }
                            }
                        }
                    }
                }
                if best[1].0 == f32::MAX {
                    return Vector3::z();
                }
                let p0 = points[best[0].1];
                let p1 = points[best[1].1];
                let v0 = Vector3::new(p0.x - c.x, p0.y - c.y, p0.z - c.z);
                let v1 = Vector3::new(p1.x - c.x, p1.y - c.y, p1.z - c.z);
                let n = v0.cross(&v1);
                let len = n.norm();
                if is_degenerate_cross(len, v0.norm() * v1.norm()) {
                    Vector3::z()
                } else {
                    n / len
                }
            })
            .collect()
    }

    /// **Fast-approximate** normals using integral averaging of cross-products
    /// from a ring of 6 axis-aligned neighbour pairs.
    ///
    /// For each point, averages the cross products of six nearest-axis-aligned
    /// neighbour pairs (±x, ±y, ±z directions). Requires no sorting, no PCA.
    /// Very fast and smooth, but less accurate than the PCA path for non-uniform
    /// point distributions. Inspired by the "integral normal" approach in real-time
    /// depth-fusion pipelines.
    pub fn compute_normals_approx_integral(
        points: &[Point3<f32>],
        radius: f32,
    ) -> Vec<Vector3<f32>> {
        if points.len() < 4 {
            return vec![Vector3::z(); points.len()];
        }
        let vs = if radius > 0.0 {
            radius
        } else {
            compute_adaptive_voxel_size(points, 6)
        };

        let mut grid: hashbrown::HashMap<(i32, i32, i32), Vec<usize>> =
            hashbrown::HashMap::with_capacity(points.len() / 8);
        for (i, p) in points.iter().enumerate() {
            grid.entry((
                (p.x / vs).floor() as i32,
                (p.y / vs).floor() as i32,
                (p.z / vs).floor() as i32,
            ))
            .or_default()
            .push(i);
        }

        points
            .par_iter()
            .enumerate()
            .map(|(i, c)| {
                let (vx, vy, vz) = (
                    (c.x / vs).floor() as i32,
                    (c.y / vs).floor() as i32,
                    (c.z / vs).floor() as i32,
                );
                // Collect all neighbours.
                let mut neighbours: Vec<Vector3<f32>> = Vec::with_capacity(27);
                for dx in -1..=1i32 {
                    for dy in -1..=1i32 {
                        for dz in -1..=1i32 {
                            if let Some(b) = grid.get(&(vx + dx, vy + dy, vz + dz)) {
                                for &idx in b {
                                    if idx != i {
                                        let p = points[idx];
                                        neighbours.push(Vector3::new(
                                            p.x - c.x,
                                            p.y - c.y,
                                            p.z - c.z,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                if neighbours.len() < 2 {
                    return Vector3::z();
                }
                // Sort neighbours by angle around the query point so that
                // consecutive cross-products give a consistent normal.
                // Project onto a local 2D frame and use atan2.
                let ref_dir = neighbours[0].normalize();
                // Build a second basis vector orthogonal to ref_dir.
                let up = if ref_dir.x.abs() < 0.9 {
                    Vector3::x()
                } else {
                    Vector3::y()
                };
                let u = ref_dir;
                let w = u.cross(&up).normalize();
                let v = w.cross(&u);
                neighbours.sort_by(|a, b| {
                    let angle_a = a.dot(&v).atan2(a.dot(&w));
                    let angle_b = b.dot(&v).atan2(b.dot(&w));
                    angle_a
                        .partial_cmp(&angle_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                // Accumulate cross products of consecutive pairs.
                let mut acc = Vector3::zeros();
                let mut scale = 0.0f32;
                let n = neighbours.len();
                for j in 0..n {
                    let a = neighbours[j];
                    let b = neighbours[(j + 1) % n];
                    acc += a.cross(&b);
                    scale += a.norm() * b.norm();
                }
                let len = acc.norm();
                if is_degenerate_cross(len, scale) {
                    Vector3::z()
                } else {
                    acc / len
                }
            })
            .collect()
    }

    pub fn compute_normals_simple(points: &[Point3<f32>], k: usize) -> Vec<Vector3<f32>> {
        compute_normals(points, k)
    }

    /// Hybrid CPU+GPU normal estimation.
    ///
    /// Separates the two phases of normal computation so each runs on the
    /// optimal hardware:
    ///
    /// - **Phase 1 (CPU, parallel):** voxel-hash kNN → per-point covariance
    ///   matrices.  The spatially-irregular memory access pattern of kNN is
    ///   better served by the CPU's cache hierarchy.
    ///
    /// - **Phase 2 (GPU, if available):** analytic batch eigenvectors for all n
    ///   covariance matrices simultaneously.  This step is purely compute-bound
    ///   with zero data dependency between threads — ideal GPU work.
    ///
    /// Falls back to CPU analytic eigenvectors when no GPU is available.
    pub fn compute_normals_hybrid(points: &[Point3<f32>], k: usize) -> Vec<Vector3<f32>> {
        if points.len() < 3 {
            return vec![Vector3::z(); points.len()];
        }
        let k = k.min(points.len().saturating_sub(1)).max(3);

        // Phase 1: CPU voxel-hash kNN → covariance matrices.
        let covs = compute_covariances_parallel(points, k);

        // Phase 2: GPU batch eigenvectors, or CPU analytic fallback.
        let runner = cv_runtime::best_runner().ok().map(|(r, _)| r);
        if let Some(ref r) = runner {
            if let Ok(cv_hal::compute::ComputeDevice::Gpu(gpu)) = r.device() {
                match cv_hal::gpu_kernels::pointcloud::compute_normals_from_covariances_gpu(
                    gpu, &covs,
                ) {
                    Ok(normals) => {
                        info!(
                            "GPU compute_normals_hybrid Phase 2: executed on GPU ({} points)",
                            points.len()
                        );
                        return normals;
                    }
                    Err(e) => {
                        warn!("GPU PCA failed: {:?}, falling back to CPU", e);
                    }
                }
            } else {
                warn!("No GPU device available for hybrid normals, falling back to CPU");
            }
        } else {
            warn!("No runner available for hybrid normals, falling back to CPU");
        }

        // CPU fallback: analytic eigenvectors in parallel.
        warn!("Hybrid normals Phase 2: falling back to CPU eigenvectors");
        covs.par_iter()
            .map(|c| {
                let mut m = nalgebra::Matrix3::zeros();
                m[(0, 0)] = c[0];
                m[(0, 1)] = c[1];
                m[(1, 0)] = c[1];
                m[(0, 2)] = c[2];
                m[(2, 0)] = c[2];
                m[(1, 1)] = c[3];
                m[(1, 2)] = c[4];
                m[(2, 1)] = c[4];
                m[(2, 2)] = c[5];
                min_eigenvector_3x3(&m)
            })
            .collect()
    }

    /// Phase 1 of the hybrid pipeline: parallel voxel-hash kNN → covariance matrices.
    /// Returns one `[cxx, cxy, cxz, cyy, cyz, czz]` per point, from the same
    /// neighbours as [`compute_normals_cpu`]; all zero for a point with fewer
    /// than 3 of them or without a position.
    fn compute_covariances_parallel(points: &[Point3<f32>], k: usize) -> Vec<[f32; 6]> {
        let k = k.min(points.len().saturating_sub(1)).max(3);
        let vs = compute_adaptive_voxel_size(points, k);

        map_nearest(points, k, vs, |cands| {
            if cands.len() < 3 {
                return [0.0f32; 6];
            }

            let mut cx = 0.0f32;
            let mut cy = 0.0f32;
            let mut cz = 0.0f32;
            for &(_, idx) in cands {
                let p = points[idx];
                cx += p.x;
                cy += p.y;
                cz += p.z;
            }
            let inv_n = 1.0 / cands.len() as f32;
            cx *= inv_n;
            cy *= inv_n;
            cz *= inv_n;

            let mut cxx = 0.0f32;
            let mut cxy = 0.0f32;
            let mut cxz = 0.0f32;
            let mut cyy = 0.0f32;
            let mut cyz = 0.0f32;
            let mut czz = 0.0f32;
            for &(_, idx) in cands {
                let p = points[idx];
                let dx = p.x - cx;
                let dy = p.y - cy;
                let dz = p.z - cz;
                cxx += dx * dx;
                cxy += dx * dy;
                cxz += dx * dz;
                cyy += dy * dy;
                cyz += dy * dz;
                czz += dz * dz;
            }
            [
                cxx * inv_n,
                cxy * inv_n,
                cxz * inv_n,
                cyy * inv_n,
                cyz * inv_n,
                czz * inv_n,
            ]
        })
        .into_iter()
        .map(|c| c.unwrap_or_default())
        .collect()
    }

    /// **Honest contract:** `_voxel_size` is currently **ignored** and the result is
    /// identical to `compute_normals(points, 30)`. The parameter is retained for
    /// API compatibility only; passing a different voxel size changes nothing.
    pub fn voxel_based_normals_simple(
        points: &[Point3<f32>],
        _voxel_size: f32,
    ) -> Vec<Vector3<f32>> {
        compute_normals(points, 30)
    }

    /// Transfer voxel normals onto the points that fall in each voxel.
    ///
    /// **Convention** (pinned here because nothing else defines it): the
    /// occupied voxels of the grid built from `points` at `voxel_size` are
    /// ordered lexicographically by `(x, y, z)` key, and `normals[j]` is the
    /// normal of the j-th voxel in that order. Every point copies the normal
    /// of its voxel. (`voxel_downsample` returns its centroids in the same
    /// lexicographic key order, but it computes the keys in `f64`, so a point
    /// within rounding of a voxel boundary can land in a different voxel.)
    ///
    /// It previously returned `Vec::new()` - before that a zero vector per
    /// point. Both are `points.len()`-shaped answers carrying no normals; this
    /// one is the contract above, and it is tested.
    pub fn voxel_to_point_normal_transfer(
        points: &[Point3<f32>],
        normals: &[Vector3<f32>],
        voxel_size: f32,
    ) -> Vec<Vector3<f32>> {
        use std::collections::BTreeMap;

        if points.is_empty() {
            return Vec::new();
        }
        let vs = if voxel_size > 0.0 {
            voxel_size
        } else {
            compute_adaptive_voxel_size(points, 6)
        };
        if vs <= 0.0 {
            return vec![Vector3::zeros(); points.len()];
        }

        let key = |p: &Point3<f32>| -> (i32, i32, i32) {
            (
                (p.x / vs).floor() as i32,
                (p.y / vs).floor() as i32,
                (p.z / vs).floor() as i32,
            )
        };

        // Occupied voxels in lexicographic key order: the index j that
        // `normals` is written against.
        let mut cells: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
        for p in points {
            *cells.entry(key(p)).or_insert(0) += 1;
        }
        let index: BTreeMap<(i32, i32, i32), usize> =
            cells.keys().enumerate().map(|(j, k)| (*k, j)).collect();

        points
            .iter()
            .map(|p| {
                index
                    .get(&key(p))
                    .and_then(|&j| normals.get(j))
                    .copied()
                    .unwrap_or(Vector3::zeros())
            })
            .collect()
    }

    /// **Honest contract:** `_epsilon` is currently **ignored** and the result is
    /// identical to `compute_normals(points, k)`. The parameter is retained for
    /// API compatibility only; passing a different epsilon changes nothing.
    pub fn approximate_normals_simple(
        points: &[Point3<f32>],
        k: usize,
        _epsilon: f32,
    ) -> Vec<Vector3<f32>> {
        compute_normals(points, k)
    }
}

/// GPU-accelerated stereo matching
pub mod stereo {
    use super::*;
    use cv_hal::context::StereoMatchParams;

    pub fn match_stereo(
        left: &::image::GrayImage,
        right: &::image::GrayImage,
        params: &StereoMatchParams,
    ) -> cv_hal::Result<::image::ImageBuffer<::image::Luma<f32>, Vec<f32>>> {
        let (runner, _) =
            cv_runtime::best_runner().map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;
        match_stereo_ctx(left, right, params, &runner)
    }

    pub fn match_stereo_ctx(
        left: &::image::GrayImage,
        right: &::image::GrayImage,
        params: &StereoMatchParams,
        runner: &RuntimeRunner,
    ) -> cv_hal::Result<::image::ImageBuffer<::image::Luma<f32>, Vec<f32>>> {
        if let Ok(cv_hal::compute::ComputeDevice::Gpu(gpu)) = runner.device() {
            let left_f32: Vec<f32> = left.as_raw().iter().map(|&p| p as f32).collect();
            let l_tensor = cv_core::CpuTensor::from_vec(
                left_f32,
                cv_core::TensorShape::new(1, left.height() as usize, left.width() as usize),
            )
            .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;

            let right_f32: Vec<f32> = right.as_raw().iter().map(|&p| p as f32).collect();
            let r_tensor = cv_core::CpuTensor::from_vec(
                right_f32,
                cv_core::TensorShape::new(1, right.height() as usize, right.width() as usize),
            )
            .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;

            let l_gpu = l_tensor.to_gpu_ctx(gpu)?;
            let r_gpu = r_tensor.to_gpu_ctx(gpu)?;

            // Note: We use OS=GpuStorage<f32> for the output
            let res_gpu: Tensor<f32, cv_hal::storage::GpuStorage<f32>> =
                gpu.stereo_match(&l_gpu, &r_gpu, params)?;
            let res_cpu = res_gpu.to_cpu_ctx(gpu)?;

            let data = res_cpu.storage.as_slice().unwrap().to_vec();
            return Ok(::image::ImageBuffer::from_raw(left.width(), left.height(), data).unwrap());
        }

        Err(cv_hal::Error::NotSupported(
            "CPU fallback for orchestrated stereo not yet in 3d::gpu".into(),
        ))
    }
}

pub mod mesh;
pub mod raycasting;
pub mod registration;
pub mod tsdf;

/// Voxel downsampling: one centroid per occupied voxel of the global grid,
/// in sorted voxel-key order.
///
/// An `f32` wrapper over [`crate::filters::voxel_downsample`] (implemented in
/// `cv_pointcloud::filters`): the points are converted to `f64`, reduced there
/// and converted back. An empty cloud or a zero, negative, NaN or infinite
/// `voxel_size` gives an empty result; points with a non-finite coordinate
/// are skipped.
///
/// This used to anchor a `VoxelGrid` at `points[0]`, so the voxel boundaries
/// moved with whichever point came first, and returned the voxels in
/// `HashMap` order, which differs between runs.
pub fn voxel_downsample(points: &[Point3<f32>], voxel_size: f32) -> Vec<Point3<f32>> {
    let points: Vec<Point3<f64>> = points.iter().map(|p| p.cast::<f64>()).collect();
    crate::filters::voxel_downsample(&points, None, None, voxel_size as f64)
        .points
        .iter()
        .map(|p| p.cast::<f32>())
        .collect()
}

/// The process-wide GPU context, created on first use by the runtime's device
/// registry.
fn global_context() -> Option<&'static GpuContext> {
    cv_runtime::registry().ok()?;
    GpuContext::global().ok()
}

/// Whether there is a GPU the kernels of this crate can use.
///
/// The first call may have to start the GPU; later ones only look it up.
pub fn is_gpu_available() -> bool {
    global_context().is_some()
}

/// Name, kind and backend of the GPU in use, such as
/// `NVIDIA GeForce RTX 5070 (DiscreteGpu, Vulkan)`, or `None` without one.
pub fn gpu_info() -> Option<String> {
    let info = global_context()?.device.adapter_info();
    Some(format!(
        "{} ({:?}, {:?})",
        info.name, info.device_type, info.backend
    ))
}

pub fn force_cpu_mode() -> cv_hal::gpu_kernels::unified::ComputeConfig {
    cv_hal::gpu_kernels::unified::ComputeConfig {
        force_cpu: true,
        ..Default::default()
    }
}

pub fn force_gpu_mode() -> cv_hal::gpu_kernels::unified::ComputeConfig {
    cv_hal::gpu_kernels::unified::ComputeConfig {
        force_gpu: true,
        ..Default::default()
    }
}

#[cfg(test)]
mod normal_tests {
    use super::point_cloud as pc;
    use nalgebra::Point3;

    /// The transfer convention: voxels in lexicographic key order, each point
    /// copying its voxel's normal. The old versions answered `Vec::new()` and
    /// zero-per-point - same shape as a real answer, no normals in it.
    #[test]
    fn voxel_normal_transfer_follows_the_documented_voxel_order() {
        use nalgebra::Vector3;

        // Two voxels at size 1.0: keys (0,0,0) and (1,0,0), in that order.
        let pts = vec![
            Point3::new(0.1, 0.1, 0.1),
            Point3::new(0.9, 0.2, 0.3),
            Point3::new(1.5, 0.1, 0.1),
        ];
        let n0 = Vector3::new(1.0, 0.0, 0.0);
        let n1 = Vector3::new(0.0, 1.0, 0.0);
        let out = pc::voxel_to_point_normal_transfer(&pts, &[n0, n1], 1.0);

        assert_eq!(out.len(), pts.len(), "one normal per point");
        assert_eq!(out[0], n0, "x=0.1 falls in voxel (0,0,0), index 0");
        assert_eq!(out[1], n0, "x=0.9 falls in the same voxel");
        assert_eq!(out[2], n1, "x=1.5 falls in voxel (1,0,0), index 1");

        // A missing normal for a voxel yields zeros for its points rather than
        // an out-of-range answer.
        let out = pc::voxel_to_point_normal_transfer(&pts, &[n0], 1.0);
        assert_eq!(out[2], Vector3::zeros());
    }

    /// Build an n×n flat grid of points at z=0 in [0, 1]².
    fn flat_plane(n: usize) -> Vec<Point3<f32>> {
        let mut pts = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                pts.push(Point3::new(i as f32 / n as f32, j as f32 / n as f32, 0.0));
            }
        }
        pts
    }

    /// Normals on a z=0 plane should be (0,0,±1).
    fn assert_vertical(normals: &[nalgebra::Vector3<f32>], tol: f32, label: &str) {
        let mut bad = 0;
        for n in normals {
            if n.z.abs() < tol {
                bad += 1;
            }
        }
        let pct_bad = bad as f32 / normals.len() as f32;
        assert!(
            pct_bad < 0.1,
            "{}: {:.0}% of normals not vertical (|z| < {})",
            label,
            pct_bad * 100.0,
            tol
        );
    }

    #[test]
    fn test_voxel_cpu_plane() {
        let pts = flat_plane(8);
        let normals = pc::compute_normals_cpu(&pts, 8, 0.0);
        assert_eq!(normals.len(), pts.len());
        assert_vertical(&normals, 0.8, "voxel_cpu");
    }

    #[test]
    fn test_hybrid_plane() {
        let pts = flat_plane(8);
        let normals = pc::compute_normals_hybrid(&pts, 8);
        assert_eq!(normals.len(), pts.len());
        assert_vertical(&normals, 0.8, "hybrid");
    }

    #[test]
    fn test_approx_cross_plane() {
        let pts = flat_plane(8);
        let normals = pc::compute_normals_approx_cross(&pts, 0.0);
        assert_eq!(normals.len(), pts.len());
        // Approximate method — relax tolerance and check majority
        assert_vertical(&normals, 0.5, "approx_cross");
    }

    #[test]
    fn test_approx_integral_plane() {
        let pts = flat_plane(8);
        let normals = pc::compute_normals_approx_integral(&pts, 0.0);
        assert_eq!(normals.len(), pts.len());
        assert_vertical(&normals, 0.5, "approx_integral");
    }

    #[test]
    fn test_analytic_eigensolver_known() {
        // Covariance of points on z=0 plane: zero z-variance, non-zero xy-variance.
        // Minimum eigenvector should be (0, 0, ±1).
        use super::point_cloud::min_eigenvector_3x3;
        // Build covariance matrix: large xy spread, zero z.
        let mut m = nalgebra::Matrix3::zeros();
        m[(0, 0)] = 1.0; // cxx
        m[(1, 1)] = 1.0; // cyy
        m[(2, 2)] = 0.0; // czz  ← zero → minimum eigenvalue
        m[(0, 1)] = 0.0;
        m[(1, 0)] = 0.0;
        m[(0, 2)] = 0.0;
        m[(2, 0)] = 0.0;
        m[(1, 2)] = 0.0;
        m[(2, 1)] = 0.0;

        let n = min_eigenvector_3x3(&m);
        assert!(n.z.abs() > 0.99, "Expected z-normal, got {:?}", n);
    }
}
