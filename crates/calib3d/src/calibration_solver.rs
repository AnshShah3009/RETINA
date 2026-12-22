//! The joint least-squares problem of camera calibration, for any lens model.
//!
//! Every residual depends on the camera and on one view's pose. The poses are
//! eliminated view by view, so a step costs one 6x6 system per view and one
//! system in the camera parameters, however many views there are.

use crate::project::camera_point_jacobian;
use cv_core::{CameraIntrinsics, LensModel, Pose};
use nalgebra::{DMatrix, DVector, Matrix6, Point2, Point3, UnitQuaternion, Vector6};
use rayon::prelude::*;

/// fx, fy, cx, cy and the largest number of lens coefficients.
const MAX_CAMERA: usize = 4 + 14;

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

#[derive(Clone)]
pub(crate) struct Camera<L> {
    pub intrinsics: CameraIntrinsics,
    pub lens: L,
    pub poses: Vec<Pose>,
}

/// One view's part of the normal equations.
struct View {
    /// Camera by camera, camera by pose, pose by pose.
    cc: [[f64; MAX_CAMERA]; MAX_CAMERA],
    cp: [[f64; 6]; MAX_CAMERA],
    pp: Matrix6<f64>,
    /// `J^T r` by camera and by pose.
    gc: [f64; MAX_CAMERA],
    gp: Vector6<f64>,
}

impl<L: LensModel> Camera<L> {
    /// Sum of squared pixel errors of one view.
    fn view_cost(&self, view: usize, object: &[Point3<f64>], image: &[Point2<f64>]) -> f64 {
        let (k, pose) = (&self.intrinsics, &self.poses[view]);
        let mut cost = 0.0;
        for (p, q) in object.iter().zip(image) {
            let pc = pose.rotation * p.coords + pose.translation;
            if pc.z.abs() <= 1e-12 {
                continue;
            }
            let (xd, yd) = self.lens.distort(pc.x / pc.z, pc.y / pc.z);
            cost += (k.fx * xd + k.cx - q.x).powi(2) + (k.fy * yd + k.cy - q.y).powi(2);
        }
        cost
    }

    fn view_equations(
        &self,
        view: usize,
        object: &[Point3<f64>],
        image: &[Point2<f64>],
        free: &[usize],
        aspect: Option<f64>,
    ) -> View {
        let (k, pose) = (&self.intrinsics, &self.poses[view]);
        let mut out = View {
            cc: [[0.0; MAX_CAMERA]; MAX_CAMERA],
            cp: [[0.0; 6]; MAX_CAMERA],
            pp: Matrix6::zeros(),
            gc: [0.0; MAX_CAMERA],
            gp: Vector6::zeros(),
        };
        let rotation = pose.rotation_matrix();
        for (p, q) in object.iter().zip(image) {
            let rotated = rotation * p.coords;
            let pc = rotated + pose.translation;
            if pc.z.abs() <= 1e-12 {
                continue;
            }
            let (x, y) = (pc.x / pc.z, pc.y / pc.z);
            let (xd, yd) = self.lens.distort(x, y);
            let r = [k.fx * xd + k.cx - q.x, k.fy * yd + k.cy - q.y];

            // The rotation moves as `exp(w) R`, so its columns are
            // `-by_point [R p]x`, that is, `R p` crossed with each row.
            let by_point = camera_point_jacobian(k, &self.lens, &pc, x, y);
            let by_pose: [[f64; 6]; 2] = std::array::from_fn(|i| {
                let [a, b, c] = [by_point[(i, 0)], by_point[(i, 1)], by_point[(i, 2)]];
                [
                    rotated.y * c - rotated.z * b,
                    rotated.z * a - rotated.x * c,
                    rotated.x * b - rotated.y * a,
                    a,
                    b,
                    c,
                ]
            });

            let mut lens = [[0.0; 2]; MAX_CAMERA - 4];
            self.lens.coefficient_jacobian(x, y, &mut lens);
            let all = |parameter: usize| match parameter {
                0 => [xd, 0.0],
                1 => [aspect.map_or(0.0, |ratio| ratio * xd), yd],
                2 => [1.0, 0.0],
                3 => [0.0, 1.0],
                i => [k.fx * lens[i - 4][0], k.fy * lens[i - 4][1]],
            };
            let mut by_camera = [[0.0; MAX_CAMERA]; 2];
            for (column, &parameter) in free.iter().enumerate() {
                let [du, dv] = all(parameter);
                by_camera[0][column] = du;
                by_camera[1][column] = dv;
            }

            for i in 0..2 {
                let (c, p) = (&by_camera[i], &by_pose[i]);
                for a in 0..free.len() {
                    for b in 0..=a {
                        out.cc[a][b] += c[a] * c[b];
                    }
                    for b in 0..6 {
                        out.cp[a][b] += c[a] * p[b];
                    }
                    out.gc[a] += c[a] * r[i];
                }
                for a in 0..6 {
                    for b in 0..6 {
                        out.pp[(a, b)] += p[a] * p[b];
                    }
                    out.gp[a] += p[a] * r[i];
                }
            }
        }
        out
    }

    fn moved(
        &self,
        free: &[usize],
        aspect: Option<f64>,
        camera_step: &DVector<f64>,
        pose_steps: &[Vector6<f64>],
    ) -> Self {
        let mut k = self.intrinsics;
        let mut coefficients = self.lens.coefficients();
        for (&parameter, step) in free.iter().zip(camera_step.iter()) {
            match parameter {
                0 => k.fx -= step,
                1 => k.fy -= step,
                2 => k.cx -= step,
                3 => k.cy -= step,
                i => coefficients.as_mut()[i - 4] -= step,
            }
        }
        if let Some(ratio) = aspect {
            k.fx = ratio * k.fy;
        }
        let poses = self
            .poses
            .iter()
            .zip(pose_steps)
            .map(|(pose, step)| {
                let turn = UnitQuaternion::from_scaled_axis(-step.fixed_rows::<3>(0));
                Pose::from_quat_translation(
                    turn * pose.rotation,
                    pose.translation - step.fixed_rows::<3>(3),
                )
            })
            .collect();
        Self {
            intrinsics: k,
            lens: L::from_coefficients(coefficients),
            poses,
        }
    }
}

/// Minimises the reprojection error from `start` with Levenberg-Marquardt.
/// Never returns a camera that fits worse than `start`.
///
/// The number of poses and of views, and of points in each view, must agree.
pub(crate) fn minimize<L: LensModel>(
    start: Camera<L>,
    object: &[Vec<Point3<f64>>],
    image: &[Vec<Point2<f64>>],
    fixed: &Fixed,
    max_iters: usize,
) -> Camera<L> {
    let coefficients = start.lens.coefficients().as_ref().len();
    let is_fixed = |parameter: usize| match parameter {
        // With a fixed aspect ratio fx follows fy.
        0 => fixed.focal || fixed.aspect.is_some(),
        1 => fixed.focal,
        2 | 3 => fixed.center,
        i => fixed.lens[i - 4],
    };
    let free: Vec<usize> = (0..4 + coefficients).filter(|&p| !is_fixed(p)).collect();
    let n = free.len();
    let views = object.len();
    let cost_of = |camera: &Camera<L>| -> f64 {
        let costs: Vec<f64> = (0..views)
            .into_par_iter()
            .map(|i| camera.view_cost(i, &object[i], &image[i]))
            .collect();
        costs.iter().sum()
    };

    let mut camera = start;
    if let Some(ratio) = fixed.aspect.filter(|_| !fixed.focal) {
        camera.intrinsics.fx = ratio * camera.intrinsics.fy;
    }
    let mut cost = cost_of(&camera);
    // Nielsen's damping: a step as good as predicted divides it by up to
    // three, and repeated failures raise it ever faster. Fixed factors make
    // every second step fail in the long valleys of calibration problems.
    let mut lambda = 1e-3;
    let mut raise = 2.0;
    let mut equations: Vec<View> = Vec::new();
    for _ in 0..max_iters {
        if cost <= 1e-24 || lambda > 1e12 {
            break;
        }
        if equations.is_empty() {
            equations = (0..views)
                .into_par_iter()
                .map(|i| camera.view_equations(i, &object[i], &image[i], &free, fixed.aspect))
                .collect();
        }
        let Some(step) = step(&equations, n, lambda) else {
            lambda *= raise;
            raise *= 2.0;
            continue;
        };
        let next = camera.moved(&free, fixed.aspect, &step.camera, &step.poses);
        let next_cost = cost_of(&next);
        let converged = step.size <= 1e-20 * cost;
        if next_cost < cost {
            let gain = (cost - next_cost) / step.predicted;
            camera = next;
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
    camera
}

struct Step {
    camera: DVector<f64>,
    poses: Vec<Vector6<f64>>,
    /// Squared pixels that the step moves the parameters by, one at a time.
    size: f64,
    /// The decrease of the cost if the problem were linear.
    predicted: f64,
}

/// The damped step, or `None` when the damping is too small to make the system
/// definite.
fn step(views: &[View], n: usize, lambda: f64) -> Option<Step> {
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
        camera: scaled.component_mul(&unit),
        poses,
        size,
        predicted,
    })
}
