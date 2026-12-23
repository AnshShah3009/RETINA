//! One dense point-to-plane ICP step on two depth images. The GPU counterpart
//! is `shaders/icp_dense.wgsl`; the association is that of KinectFusion (Newcombe
//! et al., ISMAR 2011): project, then compare the points and the normals.

use crate::gpu_kernels::icp::IcpNormalEquations;
use crate::{Error, Result};
use cv_core::{Float, TensorShape};
use nalgebra::{Matrix4, Vector3};
use rayon::prelude::*;

/// Checked arguments of a step, the same for every device.
#[derive(Clone, Copy)]
pub(crate) struct DenseIcp {
    /// `(width, height)`.
    pub source_size: (usize, usize),
    pub target_size: (usize, usize),
    /// Three planes of normals follow the target depth.
    pub has_normals: bool,
    pub intrinsics: [f32; 4],
    pub source_to_target: Matrix4<f32>,
    pub max_dist: f32,
    pub cos_max_angle: f32,
}

impl DenseIcp {
    /// `None` if an image has no pixels, which gives a zero system.
    pub fn new(
        source: TensorShape,
        target: TensorShape,
        intrinsics: [f32; 4],
        source_to_target: Matrix4<f32>,
        max_dist: f32,
        max_angle: f32,
    ) -> Result<Option<Self>> {
        // Before the channel test: a tensor without channels has no pixels
        // either, although its size is not zero.
        if source.len() == 0 || target.len() == 0 {
            return Ok(None);
        }
        let invalid = |why: String| Err(Error::InvalidInput(format!("dense_icp_step: {why}")));
        if source.channels != 1 {
            return invalid(format!(
                "the source must be a (1, H, W) depth, got {source:?}"
            ));
        }
        if target.channels != 1 && target.channels != 4 {
            return invalid(format!(
                "the target must be a (1, H, W) depth or (4, H, W) depth and normals, got {target:?}"
            ));
        }
        let [fx, fy, ..] = intrinsics;
        if !intrinsics.iter().all(|v| v.is_finite()) || fx == 0.0 || fy == 0.0 {
            return invalid(format!("bad intrinsics {intrinsics:?}"));
        }
        if !source_to_target.iter().all(|v| v.is_finite()) {
            return invalid("the initial guess is not finite".into());
        }
        // Negated, so that NaN is an error too.
        if !(max_dist >= 0.0) || max_angle.is_nan() {
            return invalid(format!("bad max_dist {max_dist} or max_angle {max_angle}"));
        }
        let (source_h, source_w) = source.hw();
        let (target_h, target_w) = target.hw();
        Ok(Some(Self {
            source_size: (source_w, source_h),
            target_size: (target_w, target_h),
            has_normals: target.channels == 4,
            intrinsics,
            source_to_target,
            max_dist,
            cos_max_angle: max_angle.cos(),
        }))
    }

    /// The normal equations over all source pixels. The image rows are added up
    /// in `f64` and in order, so the result does not depend on the thread count.
    pub fn normal_equations<T: Float>(&self, source: &[T], target: &[T]) -> IcpNormalEquations {
        let (w, h) = self.source_size;
        let source = View::new(source, self.source_size, &self.intrinsics);
        let target = View::new(target, self.target_size, &self.intrinsics);
        let rows: Vec<[f64; DENSE_PARTIAL_LEN]> = (0..h)
            .into_par_iter()
            .map(|y| {
                let mut sums = RowSums::default();
                for row in (0..w).filter_map(|x| self.row(&source, &target, x, y)) {
                    sums.push(row);
                }
                sums.finish()
            })
            .collect();
        sum_partials(rows)
    }

    /// The Jacobian row and residual of source pixel `(x, y)`.
    #[inline(always)]
    fn row<T: Float>(
        &self,
        source: &View<T>,
        target: &View<T>,
        x: usize,
        y: usize,
    ) -> Option<[f32; 7]> {
        let linear = self.source_to_target.fixed_view::<3, 3>(0, 0);
        let p = linear * source.vertex(x, y)? + self.source_to_target.fixed_view::<3, 1>(0, 3);
        if !(p.z > 0.0) {
            return None;
        }

        let [fx, fy, cx, cy] = self.intrinsics;
        let (w, h) = self.target_size;
        // The nearest pixel. The cast below rounds down, being of values >= 0.
        let u = p.x * fx / p.z + cx + 0.5;
        let v = p.y * fy / p.z + cy + 0.5;
        if !(u >= 0.0 && v >= 0.0 && u < w as f32 && v < h as f32) {
            return None;
        }
        let (u, v) = (u as usize, v as usize);
        let gap = p - target.vertex(u, v)?;
        if !(gap.norm_squared() <= self.max_dist * self.max_dist) {
            return None;
        }

        let n = if self.has_normals {
            Vector3::from_fn(|axis, _| target.data[(axis + 1) * w * h + v * w + u].to_f32())
        } else {
            target.normal(u, v)?
        };
        let n = n.try_normalize(0.0)?;
        let m = source.normal(x, y)?;
        let size = m.norm();
        // The sign says which side a surface was seen from, and a raycast and a
        // depth difference do not agree on it.
        if !(size > 0.0 && n.dot(&(linear * m)).abs() >= self.cos_max_angle * size) {
            return None;
        }
        let lever = p.cross(&n);
        Some([n.x, n.y, n.z, lever.x, lever.y, lever.z, gap.dot(&n)])
    }
}

/// A depth image with the viewing rays of its columns and rows, at `z = 1`.
struct View<'a, T> {
    data: &'a [T],
    rays_x: Vec<f32>,
    rays_y: Vec<f32>,
}

// Inlined by hand: without it a step took 1.3 times as long.
impl<'a, T: Float> View<'a, T> {
    fn new(data: &'a [T], (w, h): (usize, usize), [fx, fy, cx, cy]: &[f32; 4]) -> Self {
        let rays = |n: usize, f: &f32, c: &f32| (0..n).map(|i| (i as f32 - c) / f).collect();
        Self {
            data,
            rays_x: rays(w, fx, cx),
            rays_y: rays(h, fy, cy),
        }
    }

    /// The point a pixel sees, if its depth was measured.
    #[inline(always)]
    fn vertex(&self, x: usize, y: usize) -> Option<Vector3<f32>> {
        let z = self.data[y * self.rays_x.len() + x].to_f32();
        (z > 0.0 && z.is_finite()).then(|| Vector3::new(self.rays_x[x] * z, self.rays_y[y] * z, z))
    }

    /// The central-difference normal, not of unit length. `None` at the border
    /// and next to a missing depth.
    #[inline(always)]
    fn normal(&self, x: usize, y: usize) -> Option<Vector3<f32>> {
        if x == 0 || y == 0 || x + 1 >= self.rays_x.len() || y + 1 >= self.rays_y.len() {
            return None;
        }
        let dx = self.vertex(x + 1, y)? - self.vertex(x - 1, y)?;
        let dy = self.vertex(x, y + 1)? - self.vertex(x, y - 1)?;
        Some(dx.cross(&dy))
    }
}

const LANES: usize = 8;

/// The sums over one image row. Eight pixels are added at a time, each to its
/// own `f32` lane, which the compiler vectorises.
struct RowSums {
    /// `pending[k][lane]` is value `k` of a pixel that is not yet in `products`.
    pending: [[f32; LANES]; 7],
    filled: usize,
    count: usize,
    products: [[f32; LANES]; DENSE_PARTIAL_LEN - 1],
}

impl Default for RowSums {
    fn default() -> Self {
        Self {
            pending: [[0.0; LANES]; 7],
            filled: 0,
            count: 0,
            products: [[0.0; LANES]; DENSE_PARTIAL_LEN - 1],
        }
    }
}

impl RowSums {
    fn push(&mut self, row: [f32; 7]) {
        for (lanes, v) in self.pending.iter_mut().zip(row) {
            lanes[self.filled] = v;
        }
        self.filled += 1;
        self.count += 1;
        if self.filled == LANES {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let mut slot = 0;
        for a in 0..7 {
            for b in a..7 {
                for lane in 0..LANES {
                    self.products[slot][lane] += self.pending[a][lane] * self.pending[b][lane];
                }
                slot += 1;
            }
        }
        self.pending = [[0.0; LANES]; 7];
        self.filled = 0;
    }

    fn finish(mut self) -> [f64; DENSE_PARTIAL_LEN] {
        self.flush();
        let mut sums = [0.0; DENSE_PARTIAL_LEN];
        for (sum, lanes) in sums.iter_mut().zip(self.products) {
            *sum = lanes.into_iter().map(f64::from).sum();
        }
        sums[DENSE_PARTIAL_LEN - 1] = self.count as f64;
        sums
    }
}

/// Values in a partial sum: the 28 products of the upper triangle of `u u^T`
/// with `u = [n, p x n, r]`, and the number of rows.
pub(crate) const DENSE_PARTIAL_LEN: usize = 29;

/// Add up partial sums.
pub(crate) fn sum_partials(
    partials: impl IntoIterator<Item = [f64; DENSE_PARTIAL_LEN]>,
) -> IcpNormalEquations {
    let mut total = [0.0; DENSE_PARTIAL_LEN];
    for partial in partials {
        for (sum, v) in total.iter_mut().zip(partial) {
            *sum += v;
        }
    }
    let mut products = total.iter();
    let mut full = nalgebra::SMatrix::<f64, 7, 7>::zeros();
    for a in 0..7 {
        for b in a..7 {
            let v = products.next().copied().unwrap_or(0.0);
            full[(a, b)] = v;
            full[(b, a)] = v;
        }
    }
    IcpNormalEquations {
        jtj: full.fixed_view::<6, 6>(0, 0).into_owned(),
        jtr: full.fixed_view::<6, 1>(0, 6).into_owned(),
        squared_error: full[(6, 6)],
        correspondences: total[DENSE_PARTIAL_LEN - 1] as usize,
    }
}
