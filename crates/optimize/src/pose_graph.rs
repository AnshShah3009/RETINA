//! Pose graph optimisation over rigid motions, and over similarities for
//! monocular loops, whose scale drifts as well.
//!
//! Each edge compares the motion between two nodes with a measured one:
//! `E = Z^-1 Xi^-1 Xj`, with the residual `(translation of E, rotation vector
//! of E)` and, for similarities, the logarithm of its scale. The information
//! matrix follows that order. Levenberg-Marquardt with exact Jacobians
//! minimises `sum(rho(e' * information * e))`, where `rho` is the kernel of the
//! edge, and [`crate::block_cholesky`] solves the sparse normal equations.
//!
//! Give loop closures a kernel ([`PoseGraph::add_robust_edge`]): a single false
//! one otherwise bends the whole trajectory.
//!
//! ```
//! use cv_optimize::pose_graph::PoseGraph;
//! use nalgebra::{Isometry3, Matrix6};
//!
//! // Two steps of odometry that overshoot, and a measurement across both.
//! let step = |x: f64| Isometry3::translation(x, 0.0, 0.0);
//! let mut graph = PoseGraph::new();
//! for (id, x) in [0.0, 1.1, 2.2].into_iter().enumerate() {
//!     graph.add_node(id, step(x));
//! }
//! graph.set_fixed(0);
//! graph.add_edge(0, 1, step(1.1), Matrix6::identity());
//! graph.add_edge(1, 2, step(1.1), Matrix6::identity());
//! graph.add_edge(0, 2, step(2.0), Matrix6::identity());
//! graph.optimize(20).unwrap();
//! // The disagreement of 0.2 is shared equally by the three edges.
//! assert!((graph.nodes[&2].translation.x - (2.0 + 0.2 / 3.0)).abs() < 1e-9);
//! ```

use crate::block_cholesky::{BlockCholesky, BlockSymmetric};
use crate::damping::Damping;
use crate::robust_kernel::RobustKernel;
use nalgebra::{
    Isometry3, Matrix3, Matrix6, SMatrix, SVector, Similarity3, Translation3, UnitQuaternion,
    Vector3,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// Pose graph over rigid motions.
pub struct PoseGraph {
    pub nodes: HashMap<usize, Isometry3<f64>>,
    pub edges: Vec<Edge>,
    pub fixed_nodes: HashSet<usize>,
}

/// A measured motion between two nodes of a [`PoseGraph`].
pub struct Edge {
    pub from: usize,
    pub to: usize,
    /// `nodes[from]^-1 * nodes[to]`.
    pub measurement: Isometry3<f64>,
    /// Inverse covariance, in the order (translation, rotation).
    pub information: Matrix6<f64>,
    /// Applied to `e' * information * e`.
    pub kernel: RobustKernel,
}

impl Default for PoseGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl PoseGraph {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            edges: Vec::new(),
            fixed_nodes: HashSet::new(),
        }
    }

    pub fn add_node(&mut self, id: usize, pose: Isometry3<f64>) {
        self.nodes.insert(id, pose);
    }

    pub fn add_edge(
        &mut self,
        from: usize,
        to: usize,
        measurement: Isometry3<f64>,
        information: Matrix6<f64>,
    ) {
        self.add_robust_edge(from, to, measurement, information, RobustKernel::None);
    }

    /// An edge that may be wrong. The parameter of `kernel` is in standard
    /// deviations when `information` is an inverse covariance.
    pub fn add_robust_edge(
        &mut self,
        from: usize,
        to: usize,
        measurement: Isometry3<f64>,
        information: Matrix6<f64>,
        kernel: RobustKernel,
    ) {
        self.edges.push(Edge {
            from,
            to,
            measurement,
            information,
            kernel,
        });
    }

    pub fn set_fixed(&mut self, id: usize) {
        self.fixed_nodes.insert(id);
    }

    /// Refine every node that is not fixed, in at most `iterations` steps, and
    /// return the final cost: the sum of `rho(e' * information * e)`, which
    /// without kernels is the weighted sum of squared residuals. The cost never
    /// rises. Fix at least one node of each connected part; the damping holds
    /// a part without one near where it started.
    ///
    /// # Errors
    /// An edge that names an unknown node, a value that is not finite, or an
    /// invalid kernel. The graph is then unchanged.
    pub fn optimize(&mut self, iterations: usize) -> Result<f64, String> {
        let edges = self
            .edges
            .iter()
            .map(|e| (e.from, e.to, &e.measurement, &e.information, e.kernel));
        optimize(&mut self.nodes, &self.fixed_nodes, edges, iterations)
    }

    /// Weighted sum of squared edge residuals at the current node estimates.
    #[cfg(test)]
    fn total_error(&self) -> f64 {
        self.edges
            .iter()
            .map(|e| {
                let r = between(&e.measurement, &self.nodes[&e.from], &self.nodes[&e.to]);
                r.dot(&(e.information * r))
            })
            .sum()
    }
}

/// Pose graph over similarities, `x -> scale * R * x + t`.
///
/// A monocular map drifts in scale, so when a loop closes, the relative pose of
/// its ends does not agree with the odometry between them by any rigid motion.
/// Here the odometry edges have scale one and the loop edge has the scale found
/// when the loop was verified; the optimisation spreads the difference.
///
/// ```
/// use cv_optimize::pose_graph::SimilarityGraph;
/// use cv_optimize::robust_kernel::RobustKernel;
/// use nalgebra::{SMatrix, Similarity3, UnitQuaternion, Vector3};
///
/// let s = |x: f64, scale: f64| {
///     Similarity3::new(Vector3::new(x, 0.0, 0.0), Vector3::zeros(), scale)
/// };
/// let mut graph = SimilarityGraph::new();
/// graph.add_node(0, s(0.0, 1.0));
/// graph.add_node(1, s(1.0, 1.0));
/// graph.set_fixed(0);
/// graph.add_edge(0, 1, s(1.0, 1.21), SMatrix::identity(), RobustKernel::None);
/// graph.optimize(20).unwrap();
/// assert!((graph.nodes[&1].scaling() - 1.21).abs() < 1e-9);
/// ```
pub struct SimilarityGraph {
    pub nodes: HashMap<usize, Similarity3<f64>>,
    pub edges: Vec<SimilarityEdge>,
    pub fixed_nodes: HashSet<usize>,
}

/// A measured similarity between two nodes of a [`SimilarityGraph`].
pub struct SimilarityEdge {
    pub from: usize,
    pub to: usize,
    /// `nodes[from]^-1 * nodes[to]`.
    pub measurement: Similarity3<f64>,
    /// Inverse covariance, in the order (translation, rotation, log scale).
    pub information: SMatrix<f64, 7, 7>,
    /// Applied to `e' * information * e`.
    pub kernel: RobustKernel,
}

impl Default for SimilarityGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl SimilarityGraph {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            edges: Vec::new(),
            fixed_nodes: HashSet::new(),
        }
    }

    pub fn add_node(&mut self, id: usize, pose: Similarity3<f64>) {
        self.nodes.insert(id, pose);
    }

    pub fn add_edge(
        &mut self,
        from: usize,
        to: usize,
        measurement: Similarity3<f64>,
        information: SMatrix<f64, 7, 7>,
        kernel: RobustKernel,
    ) {
        self.edges.push(SimilarityEdge {
            from,
            to,
            measurement,
            information,
            kernel,
        });
    }

    pub fn set_fixed(&mut self, id: usize) {
        self.fixed_nodes.insert(id);
    }

    /// As [`PoseGraph::optimize`].
    ///
    /// # Errors
    /// As [`PoseGraph::optimize`].
    pub fn optimize(&mut self, iterations: usize) -> Result<f64, String> {
        let edges = self
            .edges
            .iter()
            .map(|e| (e.from, e.to, &e.measurement, &e.information, e.kernel));
        optimize(&mut self.nodes, &self.fixed_nodes, edges, iterations)
    }
}

/// What the solver needs to know about a node with `N` degrees of freedom:
/// 6 for a rigid motion, 7 with a scale.
trait Motion<const N: usize>: Copy + Send + Sync {
    fn parts(&self) -> (UnitQuaternion<f64>, Vector3<f64>, f64);
    fn from_parts(r: UnitQuaternion<f64>, t: Vector3<f64>, scale: f64) -> Self;

    /// `X * delta` with `delta = (translation, rotation vector, log scale)`.
    fn moved(&self, d: &SVector<f64, N>) -> Self {
        let (r, t, s) = self.parts();
        let step = UnitQuaternion::from_scaled_axis(Vector3::new(d[3], d[4], d[5]));
        Self::from_parts(
            UnitQuaternion::new_normalize((r * step).into_inner()),
            t + s * (r * Vector3::new(d[0], d[1], d[2])),
            if N > 6 { s * d[6].exp() } else { 1.0 },
        )
    }

    fn is_finite(&self) -> bool {
        let (r, t, s) = self.parts();
        r.coords.iter().chain(t.iter()).all(|v| v.is_finite()) && s.is_finite() && s > 0.0
    }
}

impl Motion<6> for Isometry3<f64> {
    fn parts(&self) -> (UnitQuaternion<f64>, Vector3<f64>, f64) {
        (self.rotation, self.translation.vector, 1.0)
    }
    fn from_parts(r: UnitQuaternion<f64>, t: Vector3<f64>, _: f64) -> Self {
        Isometry3::from_parts(Translation3::from(t), r)
    }
}

impl Motion<7> for Similarity3<f64> {
    fn parts(&self) -> (UnitQuaternion<f64>, Vector3<f64>, f64) {
        (
            self.isometry.rotation,
            self.isometry.translation.vector,
            self.scaling(),
        )
    }
    fn from_parts(r: UnitQuaternion<f64>, t: Vector3<f64>, scale: f64) -> Self {
        Similarity3::from_parts(Translation3::from(t), r, scale)
    }
}

pub(crate) fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Inverse right Jacobian of SO(3): the change of the rotation vector `phi` when its
/// rotation is followed by a small one.
pub(crate) fn inverse_right_jacobian(phi: &Vector3<f64>) -> Matrix3<f64> {
    // The factor of the square term is written with a cotangent, which is regular at pi.
    let theta = phi.norm();
    let c = if theta < 1e-4 {
        1.0 / 12.0 + theta * theta / 720.0
    } else {
        (1.0 - 0.5 * theta / (0.5 * theta).tan()) / (theta * theta)
    };
    let k = skew(phi);
    Matrix3::identity() + 0.5 * k + c * k * k
}

/// Residual of an edge.
fn between<const N: usize, T: Motion<N>>(z: &T, xi: &T, xj: &T) -> SVector<f64, N> {
    let ((rz, tz, sz), (ri, ti, si), (rj, tj, sj)) = (z.parts(), xi.parts(), xj.parts());
    let q = ri.inverse_transform_vector(&(tj - ti)) / si;
    let t = rz.inverse_transform_vector(&(q - tz)) / sz;
    let r = (rz.inverse() * (ri.inverse() * rj)).scaled_axis();
    let mut e = SVector::<f64, N>::zeros();
    e.fixed_rows_mut::<3>(0).copy_from(&t);
    e.fixed_rows_mut::<3>(3).copy_from(&r);
    if N > 6 {
        e[6] = (sj / (si * sz)).ln();
    }
    e
}

/// Derivatives of [`between`] by [`Motion::moved`] of either node.
fn between_jacobians<const N: usize, T: Motion<N>>(
    z: &T,
    xi: &T,
    xj: &T,
    residual: &SVector<f64, N>,
) -> (SMatrix<f64, N, N>, SMatrix<f64, N, N>) {
    let ((rz, _, sz), (ri, ti, si), (rj, tj, sj)) = (z.parts(), xi.parts(), xj.parts());
    let q = ri.inverse_transform_vector(&(tj - ti)) / si;
    let rij = (ri.inverse() * rj).to_rotation_matrix().into_inner();
    let m = rz.inverse().to_rotation_matrix().into_inner() / sz;

    let jr = inverse_right_jacobian(&Vector3::new(residual[3], residual[4], residual[5]));

    let mut ji = SMatrix::<f64, N, N>::zeros();
    let mut jj = SMatrix::<f64, N, N>::zeros();
    ji.fixed_view_mut::<3, 3>(0, 0).copy_from(&-m);
    ji.fixed_view_mut::<3, 3>(0, 3).copy_from(&(m * skew(&q)));
    ji.fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&(-jr * rij.transpose()));
    jj.fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(m * rij * (sj / si)));
    jj.fixed_view_mut::<3, 3>(3, 3).copy_from(&jr);
    if N > 6 {
        ji.fixed_view_mut::<3, 1>(0, 6).copy_from(&-(m * q));
        ji[(6, 6)] = -1.0;
        jj[(6, 6)] = 1.0;
    }
    (ji, jj)
}

/// An edge whose ends are positions in the list of nodes.
struct Link<const N: usize, T> {
    from: usize,
    to: usize,
    measurement: T,
    information: SMatrix<f64, N, N>,
    kernel: RobustKernel,
}

/// Contribution of one edge to the normal equations.
struct Block<const N: usize> {
    ii: SMatrix<f64, N, N>,
    ij: SMatrix<f64, N, N>,
    jj: SMatrix<f64, N, N>,
    gi: SVector<f64, N>,
    gj: SVector<f64, N>,
}

/// Edges per parallel task.
const EDGE_CHUNK: usize = 256;

fn cost<const N: usize, T: Motion<N>>(links: &[Link<N, T>], x: &[T]) -> f64 {
    let parts: Vec<f64> = links
        .par_chunks(EDGE_CHUNK)
        .map(|links| {
            links
                .iter()
                .map(|l| {
                    let e = between(&l.measurement, &x[l.from], &x[l.to]);
                    l.kernel.evaluate(e.dot(&(l.information * e))).0
                })
                .sum()
        })
        .collect();
    parts.iter().sum()
}

fn optimize<'e, const N: usize, T: Motion<N> + 'e>(
    nodes: &mut HashMap<usize, T>,
    fixed: &HashSet<usize>,
    edges: impl Iterator<Item = (usize, usize, &'e T, &'e SMatrix<f64, N, N>, RobustKernel)>,
    iterations: usize,
) -> Result<f64, String> {
    // Sorted, so that the result does not depend on the order of a hash map.
    let mut ids: Vec<usize> = nodes.keys().copied().collect();
    ids.sort_unstable();
    let index: HashMap<usize, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut links = Vec::new();
    for (from, to, measurement, information, kernel) in edges {
        // Validate edges up front: `optimize` returns Result, so an edge
        // referencing an unknown node must yield an error, not a panic.
        let (Some(&i), Some(&j)) = (index.get(&from), index.get(&to)) else {
            return Err(format!("Edge references unknown node: {from} -> {to}"));
        };
        if !measurement.is_finite() || !information.iter().all(|v| v.is_finite()) {
            return Err(format!("Edge {from} -> {to} is not finite"));
        }
        if !kernel.is_valid() {
            return Err(format!("Edge {from} -> {to} has the kernel {kernel:?}"));
        }
        links.push(Link {
            from: i,
            to: j,
            measurement: *measurement,
            information: *information,
            kernel,
        });
    }
    let mut x: Vec<T> = ids.iter().map(|id| nodes[id]).collect();
    if let Some(i) = x.iter().position(|x| !x.is_finite()) {
        return Err(format!("Node {} is not finite", ids[i]));
    }

    let mut free = 0;
    let slot: Vec<Option<usize>> = ids
        .iter()
        .map(|id| {
            (!fixed.contains(id)).then(|| {
                free += 1;
                free - 1
            })
        })
        .collect();
    let mut current = cost(&links, &x);
    if free == 0 || links.is_empty() {
        return Ok(current);
    }
    let pairs = links
        .iter()
        .filter_map(|l| Some((slot[l.from]?, slot[l.to]?)));
    let mut h = BlockSymmetric::<N>::from_pattern(free, pairs).expect("slots are below `free`");
    let mut cholesky = BlockCholesky::analyze(&h);
    let mut damped = h.clone();
    let mut diagonal = vec![SMatrix::<f64, N, N>::zeros(); free];
    let mut gradient = vec![SVector::<f64, N>::zeros(); free];
    let mut damping = Damping::new(1e-6);
    let mut relinearise = true;

    for _ in 0..iterations {
        if relinearise {
            relinearise = false;
            let blocks: Vec<Block<N>> = links
                .par_iter()
                .with_min_len(EDGE_CHUNK / 4)
                .map(|l| {
                    let (xi, xj) = (&x[l.from], &x[l.to]);
                    let e = between(&l.measurement, xi, xj);
                    let (ji, jj) = between_jacobians(&l.measurement, xi, xj, &e);
                    let weight = l.kernel.evaluate(e.dot(&(l.information * e))).1;
                    let info = l.information * weight;
                    let (wi, wj) = (ji.transpose() * info, jj.transpose() * info);
                    Block {
                        ii: wi * ji,
                        ij: wi * jj,
                        jj: wj * jj,
                        gi: wi * e,
                        gj: wj * e,
                    }
                })
                .collect();
            h.set_zero();
            diagonal.fill(SMatrix::zeros());
            gradient.fill(SVector::zeros());
            for (l, b) in links.iter().zip(&blocks) {
                // An edge from a node to itself does not depend on the node.
                if l.from == l.to {
                    continue;
                }
                if let Some(i) = slot[l.from] {
                    diagonal[i] += b.ii;
                    gradient[i] += b.gi;
                }
                if let Some(j) = slot[l.to] {
                    diagonal[j] += b.jj;
                    gradient[j] += b.gj;
                }
                if let (Some(i), Some(j)) = (slot[l.from], slot[l.to]) {
                    h.add(i, j, &b.ij);
                }
            }
        }
        damped.clone_from(&h);
        for (i, d) in diagonal.iter().enumerate() {
            let mut d = *d;
            for k in 0..N {
                d[(k, k)] = Damping::apply(damping.lambda, d[(k, k)]);
            }
            damped.add(i, i, &d);
        }
        if !cholesky.factor(&damped) {
            if !damping.reject() {
                break;
            }
            continue;
        }
        let mut step: Vec<SVector<f64, N>> = gradient.iter().map(|g| -g).collect();
        cholesky.solve_in_place(&mut step);
        let predicted: f64 = (step.iter().zip(&gradient).zip(&diagonal))
            .map(|((s, g), d)| {
                (0..N)
                    .map(|k| {
                        let extra = Damping::apply(damping.lambda, d[(k, k)]) - d[(k, k)];
                        s[k] * (extra * s[k] - g[k])
                    })
                    .sum::<f64>()
            })
            .sum();
        let trial: Vec<T> = (x.iter().zip(&slot))
            .map(|(x, slot)| slot.map_or(*x, |s| x.moved(&step[s])))
            .collect();
        let next = cost(&links, &trial);
        let longest = step.iter().map(|s| s.amax()).fold(0.0, f64::max);
        if next < current && predicted > 0.0 {
            let converged = current - next <= 1e-12 * current;
            damping.accept((current - next) / predicted);
            x = trial;
            current = next;
            relinearise = true;
            if converged {
                break;
            }
        } else if longest < 1e-12 || !damping.reject() {
            // At the minimum, up to rounding of the cost.
            break;
        }
    }
    for (id, x) in ids.into_iter().zip(x) {
        nodes.insert(id, x);
    }
    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Central differences of the residual by both nodes, at small, large and
    /// nearly half-turn rotation errors.
    fn check_jacobians<const N: usize, T: Motion<N>>() {
        let motion = |r: [f64; 3], t: [f64; 3], s: f64| {
            T::from_parts(
                UnitQuaternion::from_scaled_axis(Vector3::from(r)),
                Vector3::from(t),
                s,
            )
        };
        let xi = motion([0.3, -0.7, 0.2], [1.0, 2.0, -0.5], 1.3);
        let xj = motion([-0.5, 0.4, 1.1], [0.2, 2.5, 1.5], 0.8);
        let relative = xi.parts().0.inverse() * xj.parts().0;
        for error in [
            [0.0; 3],
            [1e-6, 0.0, 2e-6],
            [0.4, -0.2, 0.9],
            [0.0, 3.1, 0.1],
        ] {
            let rz = relative * UnitQuaternion::from_scaled_axis(-Vector3::from(error));
            let z = T::from_parts(rz, Vector3::new(0.3, 0.1, 0.9), 0.7);
            let e = between(&z, &xi, &xj);
            let (ji, jj) = between_jacobians(&z, &xi, &xj, &e);
            for k in 0..N {
                let h = 1e-6;
                let mut d = SVector::<f64, N>::zeros();
                d[k] = h;
                let fd_i = (between(&z, &xi.moved(&d), &xj) - between(&z, &xi.moved(&-d), &xj))
                    / (2.0 * h);
                let fd_j = (between(&z, &xi, &xj.moved(&d)) - between(&z, &xi, &xj.moved(&-d)))
                    / (2.0 * h);
                let worst = (fd_i - ji.column(k))
                    .amax()
                    .max((fd_j - jj.column(k)).amax());
                assert!(
                    worst < 1e-8,
                    "N={N} error {error:?} parameter {k}: off by {worst:.1e}"
                );
            }
        }
    }

    #[test]
    fn jacobians_match_finite_differences() {
        check_jacobians::<6, Isometry3<f64>>();
        check_jacobians::<7, Similarity3<f64>>();
    }

    #[test]
    fn test_optimize_with_dangling_edge_returns_error() {
        let mut graph = PoseGraph::new();
        graph.add_node(0, Isometry3::identity());
        // Edge references node 5, which has no value.
        graph.add_edge(0, 5, Isometry3::identity(), Matrix6::<f64>::identity());

        let result = graph.optimize(1);
        assert!(
            result.is_err(),
            "an edge referencing an unknown node must return an error, not panic"
        );
    }

    fn chain_graph() -> PoseGraph {
        let mut graph = PoseGraph::new();
        graph.add_node(0, Isometry3::identity());
        graph.set_fixed(0);
        graph.add_node(1, Isometry3::translation(1.6, 0.4, 0.0));
        graph.add_node(2, Isometry3::translation(3.4, -0.2, 0.0));
        graph.add_edge(
            0,
            1,
            Isometry3::translation(1.0, 0.0, 0.0),
            Matrix6::identity(),
        );
        graph.add_edge(
            1,
            2,
            Isometry3::translation(1.0, 0.0, 0.0),
            Matrix6::identity(),
        );
        graph
    }

    /// The returned cost must describe the poses that are returned. The old code
    /// returned the `error_sum` evaluated at the *start* of the final iteration,
    /// before that iteration's update: for a single iteration it returned
    /// `1.52e0` while the poses it handed back had a cost of `7.15e-12`.
    #[test]
    fn test_returned_error_matches_the_returned_poses() {
        for iterations in [1usize, 2, 3, 30] {
            let mut graph = chain_graph();
            let before = graph.total_error();
            let returned = graph.optimize(iterations).unwrap();
            let actual = graph.total_error();
            assert!(
                (returned - actual).abs() <= 1e-12 * actual.max(1.0),
                "iterations={iterations}: optimize returned {returned:.3e} but the returned poses \
                 cost {actual:.3e}"
            );
            assert!(
                actual < before,
                "iterations={iterations}: the optimization must still make progress \
                 ({before:.3e} -> {actual:.3e})"
            );
        }
    }

    /// Control: the solver still reaches the closed-form answer (a chain of unit
    /// translations along +x, first node fixed), and reports a cost near zero.
    #[test]
    fn test_optimize_converges_to_the_known_chain_solution() {
        let mut graph = chain_graph();
        let error = graph.optimize(30).unwrap();
        assert!(error < 1e-12, "final cost {error:.3e} should be ~0");
        assert!((graph.nodes[&1].translation.vector - Vector3::new(1.0, 0.0, 0.0)).norm() < 1e-6);
        assert!((graph.nodes[&2].translation.vector - Vector3::new(2.0, 0.0, 0.0)).norm() < 1e-6);
    }
}
