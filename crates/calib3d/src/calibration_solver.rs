//! The joint least-squares problem of calibrating one camera or a stereo pair,
//! for any lens model.
//!
//! Every residual depends on the cameras and on one view's pose. The poses are
//! eliminated view by view, so a step costs one 6x6 system per view and one
//! system in the camera parameters, however many views there are.

use crate::project::camera_point_jacobian;
use cv_core::{CameraIntrinsics, LensModel, Pose};
use nalgebra::{
    DMatrix, DVector, Matrix2x3, Matrix6, Point2, Point3, UnitQuaternion, Vector3, Vector6,
};
use rayon::prelude::*;

/// fx, fy, cx, cy and the largest number of lens coefficients.
pub(crate) const MAX_CAMERA: usize = 4 + 14;
/// Two cameras and the pose of the second one relative to the first.
const MAX_PAIR: usize = 2 * MAX_CAMERA + 6;

/// Which camera parameters keep their value.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Fixed {
    pub focal: bool,
    /// Keeps `fx = ratio * fy`.
    pub aspect: Option<f64>,
    pub center: bool,
    /// One entry per coefficient of the lens, in the model's order.
    pub lens: [bool; MAX_CAMERA - 4],
}

impl Fixed {
    /// The free parameters of a camera with a lens of so many coefficients.
    fn free(&self, coefficients: usize) -> Vec<usize> {
        let is_fixed = |parameter: usize| match parameter {
            // With a fixed aspect ratio fx follows fy.
            0 => self.focal || self.aspect.is_some(),
            1 => self.focal,
            2 | 3 => self.center,
            i => self.lens[i - 4],
        };
        (0..4 + coefficients).filter(|&p| !is_fixed(p)).collect()
    }

    /// The aspect ratio to keep while the focal length moves.
    fn ratio(&self) -> Option<f64> {
        self.aspect.filter(|_| !self.focal)
    }
}

/// What a camera saw: the points of every view, and where they appeared.
#[derive(Clone, Copy)]
pub(crate) struct Views<'a> {
    pub object: &'a [Vec<Point3<f64>>],
    pub image: &'a [Vec<Point2<f64>>],
}

/// A least-squares problem over shared parameters and one pose per view, with
/// at most `M` shared parameters.
trait Problem<const M: usize>: Clone + Sync {
    fn views(&self) -> usize;
    /// Number of shared parameters that move.
    fn free(&self) -> usize;
    /// Sum of squared pixel errors of one view.
    fn cost(&self, view: usize) -> f64;
    fn equations(&self, view: usize) -> View<M>;
    /// Whether every lens rises by more than `slope` between its points, see
    /// [`LensModel::rises_within`].
    fn rises(&self, slope: f64) -> bool;
    /// The problem after subtracting a step.
    fn moved(&self, shared: &DVector<f64>, poses: &[Vector6<f64>]) -> Self;
}

#[derive(Clone)]
pub(crate) struct Camera<L> {
    pub intrinsics: CameraIntrinsics,
    pub lens: L,
    pub poses: Vec<Pose>,
}

/// One view's part of the normal equations.
struct View<const M: usize> {
    /// Shared by shared, shared by pose, pose by pose.
    cc: [[f64; M]; M],
    cp: [[f64; 6]; M],
    pp: Matrix6<f64>,
    /// `J^T r` by shared parameter and by pose.
    gc: [f64; M],
    gp: Vector6<f64>,
}

impl<const M: usize> View<M> {
    fn new() -> Self {
        Self {
            cc: [[0.0; M]; M],
            cp: [[0.0; 6]; M],
            pp: Matrix6::zeros(),
            gc: [0.0; M],
            gp: Vector6::zeros(),
        }
    }

    /// Adds a residual with its derivatives by the shared parameters from
    /// number `first` on, and by the pose.
    fn add(&mut self, r: f64, first: usize, shared: &[f64], pose: &[f64; 6]) {
        for (a, &c) in shared.iter().enumerate() {
            let row = &mut self.cc[first + a][first..=first + a];
            for (out, &other) in row.iter_mut().zip(shared) {
                *out += c * other;
            }
            for (out, &p) in self.cp[first + a].iter_mut().zip(pose) {
                *out += c * p;
            }
            self.gc[first + a] += c * r;
        }
        for a in 0..6 {
            for b in 0..6 {
                self.pp[(a, b)] += pose[a] * pose[b];
            }
            self.gp[a] += pose[a] * r;
        }
    }
}

/// The derivatives of a pixel by a pose that moves `p` to `turned + shift`,
/// from those by the moved point. The rotation moves as `exp(w) R`, so its
/// columns are `-by_point [R p]x`, that is, `R p` crossed with each row.
fn by_pose(by_point: &Matrix2x3<f64>, turned: &Vector3<f64>) -> [[f64; 6]; 2] {
    std::array::from_fn(|i| {
        let [a, b, c] = [by_point[(i, 0)], by_point[(i, 1)], by_point[(i, 2)]];
        [
            turned.y * c - turned.z * b,
            turned.z * a - turned.x * c,
            turned.x * b - turned.y * a,
            a,
            b,
            c,
        ]
    })
}

/// A camera without poses.
#[derive(Clone)]
pub(crate) struct Eye<L> {
    pub intrinsics: CameraIntrinsics,
    pub lens: L,
}

/// The derivatives of a pixel.
struct Pixel {
    residual: [f64; 2],
    by_camera: [[f64; MAX_CAMERA]; 2],
    by_point: Matrix2x3<f64>,
}

impl<L: LensModel> Eye<L> {
    /// The error of a point in the camera's frame, or `None` in its plane.
    fn error(&self, pc: &Vector3<f64>, q: &Point2<f64>) -> Option<[f64; 2]> {
        if pc.z.abs() <= 1e-12 {
            return None;
        }
        let k = &self.intrinsics;
        let (xd, yd) = self.lens.distort(pc.x / pc.z, pc.y / pc.z);
        Some([k.fx * xd + k.cx - q.x, k.fy * yd + k.cy - q.y])
    }

    fn pixel(
        &self,
        pc: &Vector3<f64>,
        q: &Point2<f64>,
        free: &[usize],
        ratio: Option<f64>,
    ) -> Option<Pixel> {
        let residual = self.error(pc, q)?;
        let k = &self.intrinsics;
        let (x, y) = (pc.x / pc.z, pc.y / pc.z);
        let (xd, yd) = self.lens.distort(x, y);
        let mut lens = [[0.0; 2]; MAX_CAMERA - 4];
        self.lens.coefficient_jacobian(x, y, &mut lens);
        let mut by_camera = [[0.0; MAX_CAMERA]; 2];
        for (column, &parameter) in free.iter().enumerate() {
            let [du, dv] = match parameter {
                0 => [xd, 0.0],
                1 => [ratio.map_or(0.0, |ratio| ratio * xd), yd],
                2 => [1.0, 0.0],
                3 => [0.0, 1.0],
                i => [k.fx * lens[i - 4][0], k.fy * lens[i - 4][1]],
            };
            by_camera[0][column] = du;
            by_camera[1][column] = dv;
        }
        Some(Pixel {
            residual,
            by_camera,
            by_point: camera_point_jacobian(k, &self.lens, pc, x, y),
        })
    }

    fn moved<'a>(
        &self,
        free: &[usize],
        ratio: Option<f64>,
        step: impl Iterator<Item = &'a f64>,
    ) -> Self {
        let mut k = self.intrinsics;
        let mut coefficients = self.lens.coefficients();
        for (&parameter, step) in free.iter().zip(step) {
            match parameter {
                0 => k.fx -= step,
                1 => k.fy -= step,
                2 => k.cx -= step,
                3 => k.cy -= step,
                i => coefficients.as_mut()[i - 4] -= step,
            }
        }
        if let Some(ratio) = ratio {
            k.fx = ratio * k.fy;
        }
        Self {
            intrinsics: k,
            lens: L::from_coefficients(coefficients),
        }
    }
}

fn moved_pose(pose: &Pose, step: &Vector6<f64>) -> Pose {
    let turn = UnitQuaternion::from_scaled_axis(-step.fixed_rows::<3>(0));
    Pose::from_quat_translation(
        turn * pose.rotation,
        pose.translation - step.fixed_rows::<3>(3),
    )
}

#[derive(Clone)]
struct Single<'a, L> {
    eye: Eye<L>,
    poses: Vec<Pose>,
    seen: Views<'a>,
    free: &'a [usize],
    ratio: Option<f64>,
}

impl<L: LensModel> Problem<MAX_CAMERA> for Single<'_, L> {
    fn views(&self) -> usize {
        self.seen.object.len()
    }

    fn free(&self) -> usize {
        self.free.len()
    }

    fn cost(&self, view: usize) -> f64 {
        view_cost(&self.eye, &self.poses[view], self.seen, view)
    }

    fn equations(&self, view: usize) -> View<MAX_CAMERA> {
        let mut out = View::new();
        let pose = &self.poses[view];
        let rotation = pose.rotation_matrix();
        for (p, q) in self.seen.object[view].iter().zip(&self.seen.image[view]) {
            let turned = rotation * p.coords;
            let pc = turned + pose.translation;
            let Some(pixel) = self.eye.pixel(&pc, q, self.free, self.ratio) else {
                continue;
            };
            let by_pose = by_pose(&pixel.by_point, &turned);
            for i in 0..2 {
                let by_camera = &pixel.by_camera[i][..self.free.len()];
                out.add(pixel.residual[i], 0, by_camera, &by_pose[i]);
            }
        }
        out
    }

    fn rises(&self, slope: f64) -> bool {
        let radius = farthest(self.seen.object, |view| self.poses[view]);
        self.eye.lens.rises_within(radius, slope)
    }

    fn moved(&self, shared: &DVector<f64>, poses: &[Vector6<f64>]) -> Self {
        Self {
            eye: self.eye.moved(self.free, self.ratio, shared.iter()),
            poses: move_all(&self.poses, poses),
            ..*self
        }
    }
}

/// The largest distance from the axis of the points of the views, whose poses
/// are `pose`, at depth one.
fn farthest(object: &[Vec<Point3<f64>>], pose: impl Fn(usize) -> Pose) -> f64 {
    let mut farthest = 0.0f64;
    for (view, points) in object.iter().enumerate() {
        let pose = pose(view);
        let rotation = pose.rotation_matrix();
        for p in points {
            let pc = rotation * p.coords + pose.translation;
            if pc.z.abs() > 1e-12 {
                farthest = farthest.max((pc.x * pc.x + pc.y * pc.y) / (pc.z * pc.z));
            }
        }
    }
    farthest.sqrt()
}

fn view_cost<L: LensModel>(eye: &Eye<L>, pose: &Pose, seen: Views, view: usize) -> f64 {
    let points = seen.object[view].iter().zip(&seen.image[view]);
    points
        .filter_map(|(p, q)| eye.error(&(pose.rotation * p.coords + pose.translation), q))
        .map(|[dx, dy]| dx * dx + dy * dy)
        .sum()
}

fn move_all(poses: &[Pose], steps: &[Vector6<f64>]) -> Vec<Pose> {
    let steps = poses.iter().zip(steps);
    steps.map(|(pose, step)| moved_pose(pose, step)).collect()
}

/// Two cameras that saw the same boards at the same time.
#[derive(Clone)]
pub(crate) struct Pair<L> {
    pub left: Eye<L>,
    pub right: Eye<L>,
    /// From the left camera's frame to the right one's.
    pub right_from_left: Pose,
    /// From the board of every view to the left camera.
    pub poses: Vec<Pose>,
}

#[derive(Clone)]
struct Double<'a, L> {
    pair: Pair<L>,
    seen: [Views<'a>; 2],
    /// Free parameters and aspect ratio of each camera.
    free: [(&'a [usize], Option<f64>); 2],
}

/// Shared parameters: the left camera, the right camera, the pose between.
impl<L: LensModel> Problem<MAX_PAIR> for Double<'_, L> {
    fn views(&self) -> usize {
        self.pair.poses.len()
    }

    fn free(&self) -> usize {
        self.free[0].0.len() + self.free[1].0.len() + 6
    }

    fn cost(&self, view: usize) -> f64 {
        let pose = &self.pair.poses[view];
        view_cost(&self.pair.left, pose, self.seen[0], view)
            + view_cost(
                &self.pair.right,
                &self.pair.right_from_left.compose(pose),
                self.seen[1],
                view,
            )
    }

    fn equations(&self, view: usize) -> View<MAX_PAIR> {
        let mut out = View::new();
        let pose = &self.pair.poses[view];
        let rotation = pose.rotation_matrix();
        let between = self.pair.right_from_left.rotation_matrix();
        let sides = [&self.pair.left, &self.pair.right];
        for (side, eye) in sides.into_iter().enumerate() {
            let (free, ratio) = self.free[side];
            let first = if side == 0 { 0 } else { self.free[0].0.len() };
            let seen = self.seen[side];
            for (p, q) in seen.object[view].iter().zip(&seen.image[view]) {
                let turned = rotation * p.coords;
                let in_left = turned + pose.translation;
                let in_right = between * in_left;
                let pc = match side {
                    0 => in_left,
                    _ => in_right + self.pair.right_from_left.translation,
                };
                let Some(pixel) = eye.pixel(&pc, q, free, ratio) else {
                    continue;
                };
                // The right camera sees the board's pose through the rig.
                let (by_board, by_rig) = match side {
                    0 => (by_pose(&pixel.by_point, &turned), None),
                    _ => (
                        by_pose(&(pixel.by_point * between), &turned),
                        Some(by_pose(&pixel.by_point, &in_right)),
                    ),
                };
                for i in 0..2 {
                    let mut shared = [0.0; MAX_CAMERA + 6];
                    let mut n = free.len();
                    shared[..n].copy_from_slice(&pixel.by_camera[i][..n]);
                    if let Some(by_rig) = &by_rig {
                        shared[n..n + 6].copy_from_slice(&by_rig[i]);
                        n += 6;
                    }
                    out.add(pixel.residual[i], first, &shared[..n], &by_board[i]);
                }
            }
        }
        out
    }

    fn rises(&self, slope: f64) -> bool {
        let Pair { left, right, .. } = &self.pair;
        let from_board = &self.pair.poses;
        let left_radius = farthest(self.seen[0].object, |view| from_board[view]);
        let right_radius = farthest(self.seen[1].object, |view| {
            self.pair.right_from_left.compose(&from_board[view])
        });
        left.lens.rises_within(left_radius, slope) && right.lens.rises_within(right_radius, slope)
    }

    fn moved(&self, shared: &DVector<f64>, poses: &[Vector6<f64>]) -> Self {
        let [(left, left_ratio), (right, right_ratio)] = self.free;
        let (l, r) = (left.len(), right.len());
        let rig = Vector6::from_iterator(shared.iter().skip(l + r).copied());
        Self {
            pair: Pair {
                left: self.pair.left.moved(left, left_ratio, shared.iter()),
                right: (self.pair.right).moved(right, right_ratio, shared.iter().skip(l)),
                right_from_left: moved_pose(&self.pair.right_from_left, &rig),
                poses: move_all(&self.pair.poses, poses),
            },
            ..*self
        }
    }
}

/// Minimises the reprojection error from `start` with Levenberg-Marquardt.
/// Never returns a camera that fits worse than `start`, nor one whose lens
/// turns back between the points, or nearly so, unless that of `start` does.
///
/// The number of poses and of views, and of points in each view, must agree.
pub(crate) fn minimize<L: LensModel>(
    start: Camera<L>,
    seen: Views,
    fixed: &Fixed,
    max_iters: usize,
) -> Camera<L> {
    let free = fixed.free(start.lens.coefficients().as_ref().len());
    let ratio = fixed.ratio();
    let mut intrinsics = start.intrinsics;
    if let Some(ratio) = ratio {
        intrinsics.fx = ratio * intrinsics.fy;
    }
    let problem = Single {
        eye: Eye {
            intrinsics,
            lens: start.lens,
        },
        poses: start.poses,
        seen,
        free: &free,
        ratio,
    };
    let best = solve(problem, max_iters);
    Camera {
        intrinsics: best.eye.intrinsics,
        lens: best.eye.lens,
        poses: best.poses,
    }
}

/// [`minimize`] for a pair of cameras, over all poses, the pose between the
/// cameras and what `fixed` leaves free of the left and of the right camera.
pub(crate) fn minimize_pair<L: LensModel>(
    mut start: Pair<L>,
    seen: [Views; 2],
    fixed: [&Fixed; 2],
    max_iters: usize,
) -> Pair<L> {
    let coefficients = start.left.lens.coefficients().as_ref().len();
    let free = fixed.map(|fixed| fixed.free(coefficients));
    let ratio = fixed.map(Fixed::ratio);
    for (eye, ratio) in [&mut start.left, &mut start.right].into_iter().zip(ratio) {
        if let Some(ratio) = ratio {
            eye.intrinsics.fx = ratio * eye.intrinsics.fy;
        }
    }
    let problem = Double {
        pair: start,
        seen,
        free: [(&free[0], ratio[0]), (&free[1], ratio[1])],
    };
    solve(problem, max_iters).pair
}

fn total_cost<const M: usize>(problem: &impl Problem<M>) -> f64 {
    let costs: Vec<f64> = (0..problem.views())
        .into_par_iter()
        .map(|view| problem.cost(view))
        .collect();
    costs.iter().sum()
}

/// The minimum downhill of `start`. The rational model often fits noise best
/// with a pole between the points; then the way down is walked again without
/// the steps to such lenses.
fn solve<const M: usize, P: Problem<M>>(start: P, max_iters: usize) -> P {
    // The second way often ends at the limit. At zero the lens would stand
    // still at some radius, and the inverse would be useless around it. The
    // smaller limit is for starts that ended at the larger one before.
    const SLOPES: [f64; 2] = [0.02, 0.01];
    let found = descend(start.clone(), max_iters, None);
    if found.rises(SLOPES[0]) {
        return found;
    }
    match SLOPES.into_iter().find(|&slope| start.rises(slope)) {
        Some(slope) => descend(start, max_iters, Some(slope)),
        None => found,
    }
}

/// `least` is the smallest slope of a lens that a step may lead to.
fn descend<const M: usize, P: Problem<M>>(
    mut problem: P,
    max_iters: usize,
    least: Option<f64>,
) -> P {
    let n = problem.free();
    let mut cost = total_cost(&problem);
    // Nielsen's damping: a step as good as predicted divides it by up to
    // three, and repeated failures raise it ever faster. Fixed factors make
    // every second step fail in the long valleys of calibration problems.
    let mut lambda = 1e-3;
    let mut raise = 2.0;
    let mut equations: Vec<View<M>> = Vec::new();
    for _ in 0..max_iters {
        if cost <= 1e-24 || lambda > 1e12 {
            break;
        }
        if equations.is_empty() {
            equations = (0..problem.views())
                .into_par_iter()
                .map(|view| problem.equations(view))
                .collect();
        }
        let Some(step) = step(&equations, n, lambda) else {
            lambda *= raise;
            raise *= 2.0;
            continue;
        };
        let next = problem.moved(&step.shared, &step.poses);
        let next_cost = total_cost(&next);
        let converged = step.size <= 1e-20 * cost;
        if next_cost < cost && least.is_none_or(|slope| next.rises(slope)) {
            let gain = (cost - next_cost) / step.predicted;
            problem = next;
            cost = next_cost;
            lambda = (lambda * (1.0 - (2.0 * gain - 1.0).powi(3)).max(1.0 / 3.0)).max(1e-15);
            raise = 2.0;
            equations.clear();
        } else {
            lambda *= raise;
            raise *= 2.0;
        }
        if converged {
            break;
        }
    }
    problem
}

struct Step {
    shared: DVector<f64>,
    poses: Vec<Vector6<f64>>,
    /// Squared pixels that the step moves the parameters by, one at a time.
    size: f64,
    /// The decrease of the cost if the problem were linear.
    predicted: f64,
}

/// The damped step, or `None` when the damping is too small to make the system
/// definite.
fn step<const M: usize>(views: &[View<M>], n: usize, lambda: f64) -> Option<Step> {
    let mut diagonal = DVector::<f64>::zeros(n);
    for view in views {
        for a in 0..n {
            diagonal[a] += view.cc[a][a];
        }
    }
    // Pixels, radians and coefficients of r^6 differ by many orders of
    // magnitude; solve in units that make the diagonal one.
    let unit = diagonal.map(|d| if d > 0.0 { 1.0 / d.sqrt() } else { 1.0 });
    let mut reduced = DMatrix::<f64>::from_diagonal(&DVector::repeat(n, lambda));
    let mut rhs = DVector::<f64>::zeros(n);
    let mut eliminated = Vec::with_capacity(views.len());
    for view in views {
        let mut pp = view.pp;
        for i in 0..6 {
            pp[(i, i)] += lambda * pp[(i, i)] + 1e-300;
        }
        // V^-1 W^T and V^-1 g, for this view's pose block V.
        let inverse = pp.cholesky()?.inverse();
        let solved: Vec<Vector6<f64>> = (0..n)
            .map(|a| inverse * Vector6::from(view.cp[a]) * unit[a])
            .collect();
        let gp = inverse * view.gp;
        for a in 0..n {
            for b in 0..=a {
                let w = Vector6::from(view.cp[b]) * unit[b];
                reduced[(a, b)] += view.cc[a][b] * unit[a] * unit[b] - w.dot(&solved[a]);
            }
            rhs[a] += (view.gc[a] - Vector6::from(view.cp[a]).dot(&gp)) * unit[a];
        }
        eliminated.push((solved, gp));
    }
    // A parameter without influence stays where it is.
    for a in 0..n {
        if diagonal[a] <= 0.0 {
            reduced[(a, a)] = 1.0;
        }
    }
    let scaled = if n == 0 {
        rhs
    } else {
        // Cholesky reads the lower triangle only.
        reduced.cholesky()?.solve(&rhs)
    };
    // Each scaled camera parameter has a diagonal of one.
    let mut size = scaled.norm_squared();
    let mut along = 0.0;
    for view in views {
        for a in 0..n {
            along += view.gc[a] * unit[a] * scaled[a];
        }
    }
    let poses: Vec<Vector6<f64>> = eliminated
        .iter()
        .zip(views)
        .map(|((solved, gp), view)| {
            let mut step = *gp;
            for (column, &s) in solved.iter().zip(scaled.iter()) {
                step -= column * s;
            }
            size += (0..6)
                .map(|i| view.pp[(i, i)] * step[i] * step[i])
                .sum::<f64>();
            along += view.gp.dot(&step);
            step
        })
        .collect();
    // With `(H + lambda D) s = g` the decrease `2 g.s - s.H s` is this sum.
    let predicted = along + lambda * size;
    size.is_finite().then(|| Step {
        shared: scaled.component_mul(&unit),
        poses,
        size,
        predicted,
    })
}
