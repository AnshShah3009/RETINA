//! Bundle adjustment on the reduced camera system.
//!
//! The points are eliminated with a Schur complement, which leaves one 6x6
//! block per camera and one off-diagonal block for each pair of cameras that
//! share a point. That system is factored by [`crate::block_cholesky`], sparse
//! or dense, whichever costs less for its size and fill. Intrinsics shared by
//! many cameras would fill it completely, so they are kept as a dense border
//! and eliminated last.
//!
//! The method is Levenberg-Marquardt with iteratively reweighted residuals; see
//! Triggs et al., "Bundle Adjustment: A Modern Synthesis" (2000), and Madsen,
//! Nielsen and Tingleff, "Methods for Non-Linear Least Squares Problems"
//! (2004), for the damping rule. The result does not depend on the number of
//! threads.
//!
//! ```
//! use cv_core::{CameraIntrinsics, Pose};
//! use cv_optimize::bundle_adjustment::*;
//! use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};
//!
//! let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
//! let truth: Vec<Point3<f64>> = (0..20)
//!     .map(|i| Point3::new((i % 5) as f64 - 2.0, (i / 5) as f64 - 1.5, 6.0 + (i % 3) as f64))
//!     .collect();
//! let poses = [0.0, -1.0, -2.0].map(|x| {
//!     Pose::from_quat_translation(UnitQuaternion::identity(), Vector3::new(x, 0.0, 0.0))
//! });
//!
//! let mut problem = BundleProblem::new(k);
//! for (c, pose) in poses.iter().enumerate() {
//!     problem.add_camera(*pose, c < 2); // two fixed cameras also fix the scale
//!     for (p, x) in truth.iter().enumerate() {
//!         let q = pose.transform_point(x);
//!         let pixel = Point2::new(500.0 * q.x / q.z + 320.0, 500.0 * q.y / q.z + 240.0);
//!         problem.add_observation(c, p, pixel);
//!     }
//! }
//! problem.points = truth.iter().map(|p| p + Vector3::new(0.02, -0.03, 0.1)).collect();
//! problem.cameras[2].pose.translation.x += 0.05;
//!
//! let report = problem.solve(&BundleOptions::default()).unwrap();
//! assert!(report.final_cost < 1e-12 * report.initial_cost);
//! assert!((problem.cameras[2].pose.translation.x + 2.0).abs() < 1e-6);
//! ```

use crate::block_cholesky::{BlockCholesky, BlockSymmetric, dense_cholesky_solve};
use crate::damping::Damping;
use crate::robust_kernel::RobustKernel;
use cv_core::{CameraIntrinsics, Distortion, Error, Pose, Result};
use nalgebra::{
    DMatrix, DVector, Matrix3, Matrix4, Matrix4x3, Matrix6, Matrix6x3, Matrix6x4, Point2, Point3,
    RowVector3, RowVector4, RowVector6, UnitQuaternion, Vector3, Vector4, Vector6,
};
use rayon::prelude::*;

/// Points handled by one parallel task. Partial sums are formed per task and
/// added in order, so this is also what makes results reproducible.
const POINT_CHUNK: usize = 256;
/// Depth (camera z) at or below which a point does not project.
const MIN_DEPTH: f64 = 1e-9;
/// How much longer a block operation of the sparse factorisation takes than one
/// of the dense factorisation, for `n` cameras. The dense one gains from its
/// matrix products only as the system grows: 0.2-0.3 was measured at 10 and 20
/// cameras, 1.0 at 50, 1.6 at 100, 3.1 at 200 and 4.8 at 400
/// (`sparse_dense_crossover_timing` in `block_cholesky`).
fn sparse_cost_ratio(n: f64) -> f64 {
    (n / 60.0).min(5.0)
}

/// One camera of a [`BundleProblem`].
#[derive(Debug, Clone)]
pub struct BundleCamera {
    /// World to camera: `x_cam = R x_world + t`.
    pub pose: Pose,
    /// Index into [`BundleProblem::intrinsics`].
    pub intrinsics: usize,
    /// Keep the pose as it is.
    pub fixed: bool,
}

/// One point seen in one camera.
#[derive(Debug, Clone, Copy)]
pub struct BundleObservation {
    pub camera: usize,
    pub point: usize,
    /// Pixel, free of all lens distortion except [`BundleProblem::radial`].
    pub pixel: Point2<f64>,
    /// Column of the same point in the right image of a rectified stereo pair,
    /// whose baseline is [`BundleProblem::baseline`]. A depth `z` measured some
    /// other way is `pixel.x - fx * baseline / z`. This is what fixes the scale.
    pub right_x: Option<f64>,
    /// Multiplies the residual: the inverse standard deviation in pixels.
    pub weight: f64,
}

/// Which intrinsics [`BundleProblem::solve`] refines. Cameras with the same
/// [`BundleCamera::intrinsics`] index share one estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IntrinsicsRefinement {
    #[default]
    None,
    /// `fx` and `fy`, independently.
    Focal,
    /// `fx`, `fy`, `cx` and `cy`.
    FocalAndPrincipalPoint,
    /// `fx` and `fy` with their ratio kept, and [`BundleProblem::radial`]: for a
    /// camera that was never calibrated. The pixels then keep their distortion.
    FocalAndRadial,
}

/// How the reduced camera system is factored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReducedSolver {
    /// Whichever is estimated to be faster for the size and fill at hand.
    #[default]
    Auto,
    Dense,
    Sparse,
}

/// Settings of [`BundleProblem::solve`].
#[derive(Debug, Clone)]
pub struct BundleOptions {
    pub max_iterations: usize,
    /// Applied to each observation; the parameter is in weighted pixels.
    pub kernel: RobustKernel,
    pub refine_intrinsics: IntrinsicsRefinement,
    pub solver: ReducedSolver,
    /// Stop when a step lowers the cost by less than this fraction.
    pub cost_tolerance: f64,
    /// Stop when a step is shorter than this fraction of the parameter vector.
    pub step_tolerance: f64,
}

impl Default for BundleOptions {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            kernel: RobustKernel::None,
            refine_intrinsics: IntrinsicsRefinement::None,
            solver: ReducedSolver::Auto,
            cost_tolerance: 1e-6,
            step_tolerance: 1e-8,
        }
    }
}

/// Why [`BundleProblem::solve`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BundleTermination {
    /// The cost or the step fell below its tolerance.
    Converged,
    /// [`BundleOptions::max_iterations`] were used.
    IterationLimit,
    /// No damping gave a step that lowered the cost.
    Stalled,
    /// No camera, point or intrinsics can move.
    NothingToOptimise,
}

/// What [`BundleProblem::solve`] did.
#[derive(Debug, Clone)]
pub struct BundleReport {
    /// `1/2 * sum(rho(|weighted residual|^2))` before and after.
    pub initial_cost: f64,
    pub final_cost: f64,
    /// Linear systems solved, including those of rejected steps.
    pub iterations: usize,
    pub termination: BundleTermination,
    /// The factorisation used: never `Auto`.
    pub solver: ReducedSolver,
    /// Observations left out because their point started behind their camera.
    pub ignored_observations: usize,
}

/// Cameras, points and the observations that connect them.
///
/// The fields are public: fill them directly or with the `add_` methods, call
/// [`BundleProblem::solve`], and read the refined values back. At least one
/// camera should be fixed, and without [`BundleObservation::right_x`] two, or
/// the solution is only defined up to a rigid motion or a scale. The damping
/// keeps the solver well behaved in that case too.
#[derive(Debug, Clone)]
pub struct BundleProblem {
    pub cameras: Vec<BundleCamera>,
    pub points: Vec<Point3<f64>>,
    pub observations: Vec<BundleObservation>,
    pub intrinsics: Vec<CameraIntrinsics>,
    /// `k1` and `k2` of [`cv_core::Distortion`] for each of the `intrinsics`.
    /// Those past the end of the list have no distortion.
    pub radial: Vec<[f64; 2]>,
    /// Distance between the cameras of a stereo pair, in world units.
    pub baseline: f64,
}

type Row6 = RowVector6<f64>;
type Row4 = RowVector4<f64>;
type Row3 = RowVector3<f64>;

/// Residual rows of one observation with their derivatives.
struct Linearised {
    /// Two rows, or three with a stereo measurement.
    rows: usize,
    residual: [f64; 3],
    camera: [Row6; 3],
    intrinsics: [Row4; 3],
    point: [Row3; 3],
}

/// An observation in the order the solver visits them: grouped by point.
#[derive(Clone, Copy)]
struct Obs {
    camera: u32,
    pixel: Point2<f64>,
    /// NaN without a stereo measurement.
    right_x: f64,
    weight: f64,
}

/// A pinhole camera with radial distortion.
#[derive(Clone, Copy)]
struct Lens {
    k: CameraIntrinsics,
    radial: [f64; 2],
}

impl Lens {
    fn is_distorted(&self) -> bool {
        self.radial != [0.0; 2]
    }

    /// By how much a point at a squared distance `r2` from the axis is farther out.
    fn stretch(&self, r2: f64) -> f64 {
        1.0 + r2 * (self.radial[0] + r2 * self.radial[1])
    }
}

/// Weighted residual, `None` when the point is not in front of the camera.
#[inline]
fn residual(
    lens: &Lens,
    rotation: &Matrix3<f64>,
    translation: &Vector3<f64>,
    baseline: f64,
    x: &Vector3<f64>,
    o: &Obs,
) -> Option<[f64; 3]> {
    let c = rotation * x + translation;
    // Also false for NaN.
    if !(c.z > MIN_DEPTH) {
        return None;
    }
    let iz = 1.0 / c.z;
    let k = &lens.k;
    let mut u = k.fx * c.x * iz;
    let mut v = k.fy * c.y * iz;
    if lens.is_distorted() {
        let stretch = lens.stretch((c.x * c.x + c.y * c.y) * iz * iz);
        u *= stretch;
        v *= stretch;
    }
    let (u, v) = (u + k.cx, v + k.cy);
    let right = if o.right_x.is_nan() {
        0.0
    } else {
        o.weight * (u - k.fx * baseline * iz - o.right_x)
    };
    Some([
        o.weight * (u - o.pixel.x),
        o.weight * (v - o.pixel.y),
        right,
    ])
}

/// Residual and derivatives. The camera moves by `R <- exp(w) R, t <- t + v`
/// with parameters `(w, v)`, the intrinsics are `(fx, fy, cx, cy)`, or with
/// `by_radial` `(fx, k1, k2)` and a zero, where `fy` follows `fx`.
#[inline]
fn linearise(
    lens: &Lens,
    by_radial: bool,
    rotation: &Matrix3<f64>,
    translation: &Vector3<f64>,
    baseline: f64,
    x: &Vector3<f64>,
    o: &Obs,
) -> Option<Linearised> {
    let residual = residual(lens, rotation, translation, baseline, x, o)?;
    let k = &lens.k;
    let rx = rotation * x;
    let c = rx + translation;
    let iz = 1.0 / c.z;
    let (a, b, w) = (c.x * iz, c.y * iz, o.weight);
    let stereo = !o.right_x.is_nan();
    // Gradient of each row with respect to the point in the camera frame.
    let mut grad = [
        Vector3::new(w * k.fx * iz, 0.0, -w * k.fx * a * iz),
        Vector3::new(0.0, w * k.fy * iz, -w * k.fy * b * iz),
        Vector3::new(w * k.fx * iz, 0.0, -w * k.fx * (a - baseline * iz) * iz),
    ];
    let rows = if stereo { 3 } else { 2 };
    let mut out = Linearised {
        rows,
        residual,
        camera: [Row6::zeros(); 3],
        intrinsics: [
            Row4::new(w * a, 0.0, w, 0.0),
            Row4::new(0.0, w * b, 0.0, w),
            Row4::new(w * (a - baseline * iz), 0.0, w, 0.0),
        ],
        point: [Row3::zeros(); 3],
    };
    if by_radial || lens.is_distorted() {
        // Without a third row: a rectified pair has no distortion.
        let r2 = a * a + b * b;
        let stretch = lens.stretch(r2);
        // The derivative of `stretch` by a and by b is this times a or b.
        let slope = 2.0 * lens.radial[0] + 4.0 * lens.radial[1] * r2;
        for (row, (f, own, by_a, by_b)) in [
            (k.fx, a, stretch + slope * a * a, slope * a * b),
            (k.fy, b, slope * a * b, stretch + slope * b * b),
        ]
        .into_iter()
        .enumerate()
        {
            let scale = w * f * iz;
            grad[row] = Vector3::new(by_a, by_b, -(by_a * a + by_b * b)) * scale;
            out.intrinsics[row] = if by_radial {
                let out = w * f * own;
                Row4::new(out * stretch / k.fx, out * r2, out * r2 * r2, 0.0)
            } else {
                let mut linear = out.intrinsics[row];
                linear[row] *= stretch;
                linear
            };
        }
    }
    for i in 0..rows {
        let g = &grad[i];
        // g' (-[Rx]) = (Rx x g)'
        let t = rx.cross(g);
        out.camera[i] = Row6::new(t.x, t.y, t.z, g.x, g.y, g.z);
        out.point[i] = g.transpose() * rotation;
    }
    Some(out)
}

/// Observations and free cameras in solver order. Fixed for a whole solve.
struct Layout {
    obs: Vec<Obs>,
    /// Observations of point `p` are `obs[point_ptr[p]..point_ptr[p + 1]]`.
    point_ptr: Vec<usize>,
    /// Point of each observation.
    obs_point: Vec<u32>,
    /// Observation indices per camera, ascending.
    camera_obs: Vec<Vec<u32>>,
    /// Index of each camera in the reduced system, `u32::MAX` if fixed.
    slot: Vec<u32>,
    /// Camera of each slot.
    free: Vec<usize>,
    group: Vec<usize>,
    refine: [bool; 4],
    by_radial: bool,
    ignored: usize,
}

/// Normal equations with the points still in them. Everything is undamped.
struct Linearisation {
    /// Per point.
    v: Vec<Matrix3<f64>>,
    g_point: Vec<Vector3<f64>>,
    /// Per observation: camera-point and intrinsics-point blocks.
    w: Vec<Matrix6x3<f64>>,
    k: Vec<Matrix4x3<f64>>,
    /// Per free camera.
    u: Vec<Matrix6<f64>>,
    g_camera: Vec<Vector6<f64>>,
    /// Free camera against its own intrinsics.
    border: Vec<Matrix6x4<f64>>,
    /// Per intrinsics group.
    corner: Vec<Matrix4<f64>>,
    g_intrinsics: Vec<Vector4<f64>>,
}

/// The variables, in the form the inner loops use.
#[derive(Clone)]
struct State {
    rotation: Vec<Matrix3<f64>>,
    pose: Vec<Pose>,
    points: Vec<Vector3<f64>>,
    lenses: Vec<Lens>,
}

struct Step {
    camera: Vec<Vector6<f64>>,
    intrinsics: Vec<Vector4<f64>>,
    point: Vec<Vector3<f64>>,
}

impl BundleProblem {
    /// An empty problem whose cameras share `intrinsics`.
    pub fn new(intrinsics: CameraIntrinsics) -> Self {
        Self {
            cameras: Vec::new(),
            points: Vec::new(),
            observations: Vec::new(),
            intrinsics: vec![intrinsics],
            radial: Vec::new(),
            baseline: 0.0,
        }
    }

    /// Append a camera (world to camera) that uses the first intrinsics, and
    /// return its index.
    pub fn add_camera(&mut self, pose: Pose, fixed: bool) -> usize {
        self.cameras.push(BundleCamera {
            pose,
            intrinsics: 0,
            fixed,
        });
        self.cameras.len() - 1
    }

    /// Append a point and return its index.
    pub fn add_point(&mut self, point: Point3<f64>) -> usize {
        self.points.push(point);
        self.points.len() - 1
    }

    /// Append an observation of weight 1. The indices are checked by
    /// [`Self::solve`].
    pub fn add_observation(&mut self, camera: usize, point: usize, pixel: Point2<f64>) {
        self.observations.push(BundleObservation {
            camera,
            point,
            pixel,
            right_x: None,
            weight: 1.0,
        });
    }

    /// Distance in pixels, unweighted, between each observation and the
    /// projection of its point; infinite behind the camera or for an index
    /// that is out of range. Use it to drop outliers after [`Self::solve`].
    pub fn reprojection_errors(&self) -> Vec<f64> {
        self.observations
            .iter()
            .map(|o| {
                let (Some(c), Some(x)) = (self.cameras.get(o.camera), self.points.get(o.point))
                else {
                    return f64::INFINITY;
                };
                let Some(k) = self.intrinsics.get(c.intrinsics) else {
                    return f64::INFINITY;
                };
                let radial = self.radial.get(c.intrinsics).copied().unwrap_or_default();
                let lens = Distortion::new(radial[0], radial[1], 0.0, 0.0, 0.0);
                cv_core::project_point(x, k, Some(&c.pose), Some(&lens))
                    .map_or(f64::INFINITY, |p| (p - o.pixel).norm())
            })
            .collect()
    }

    fn validate(&self, options: &BundleOptions) -> Result<()> {
        let fail = |what: String| Err(Error::InvalidInput(format!("bundle adjustment: {what}")));
        if !options.kernel.is_valid() {
            return fail(format!("invalid kernel {:?}", options.kernel));
        }
        for (i, k) in self.intrinsics.iter().enumerate() {
            let ok = [k.fx, k.fy, k.cx, k.cy].iter().all(|v| v.is_finite());
            if !(ok && k.fx > 0.0 && k.fy > 0.0) {
                return fail(format!("intrinsics {i} are {k:?}"));
            }
        }
        if let Some(i) = (self.radial.iter()).position(|r| !r.iter().all(|v| v.is_finite())) {
            return fail(format!("distortion {i} is {:?}", self.radial[i]));
        }
        let distorted = options.refine_intrinsics == IntrinsicsRefinement::FocalAndRadial
            || self.radial.iter().any(|r| *r != [0.0; 2]);
        if distorted && self.observations.iter().any(|o| o.right_x.is_some()) {
            return fail("a rectified stereo pair cannot have a distortion".into());
        }
        for (i, c) in self.cameras.iter().enumerate() {
            if c.intrinsics >= self.intrinsics.len() {
                return fail(format!("camera {i} names intrinsics {}", c.intrinsics));
            }
            let (q, t) = (c.pose.rotation.coords, c.pose.translation);
            if !(q.iter().chain(t.iter()).all(|v| v.is_finite())) {
                return fail(format!("camera {i} has a non-finite pose"));
            }
        }
        if let Some(i) = (self.points.iter()).position(|p| !p.iter().all(|v| v.is_finite())) {
            return fail(format!("point {i} is not finite"));
        }
        for (i, o) in self.observations.iter().enumerate() {
            if o.camera >= self.cameras.len() || o.point >= self.points.len() {
                return fail(format!(
                    "observation {i} names camera {} and point {}, there are {} and {}",
                    o.camera,
                    o.point,
                    self.cameras.len(),
                    self.points.len()
                ));
            }
            let finite = o.pixel.x.is_finite()
                && o.pixel.y.is_finite()
                && o.right_x.is_none_or(f64::is_finite);
            if !(finite && o.weight.is_finite() && o.weight >= 0.0) {
                return fail(format!("observation {i} is {o:?}"));
            }
            if o.right_x.is_some() && !(self.baseline.is_finite() && self.baseline > 0.0) {
                return fail(format!(
                    "observation {i} is stereo but the baseline is {}",
                    self.baseline
                ));
            }
        }
        Ok(())
    }

    fn state(&self) -> State {
        State {
            rotation: (self.cameras.iter())
                .map(|c| c.pose.rotation_matrix())
                .collect(),
            pose: self.cameras.iter().map(|c| c.pose).collect(),
            points: self.points.iter().map(|p| p.coords).collect(),
            lenses: (self.intrinsics.iter().enumerate())
                .map(|(i, &k)| Lens {
                    k,
                    radial: self.radial.get(i).copied().unwrap_or_default(),
                })
                .collect(),
        }
    }

    fn layout(&self, state: &State, options: &BundleOptions) -> Layout {
        let visible = |o: &BundleObservation| {
            let c =
                state.rotation[o.camera] * state.points[o.point] + state.pose[o.camera].translation;
            c.z > MIN_DEPTH
        };
        let mut point_ptr = vec![0usize; self.points.len() + 1];
        let mut ignored = 0;
        for o in &self.observations {
            if visible(o) {
                point_ptr[o.point + 1] += 1;
            } else {
                ignored += 1;
            }
        }
        for p in 0..self.points.len() {
            point_ptr[p + 1] += point_ptr[p];
        }
        let total = point_ptr[self.points.len()];
        let mut next = point_ptr.clone();
        let mut obs = vec![
            Obs {
                camera: 0,
                pixel: Point2::origin(),
                right_x: f64::NAN,
                weight: 0.0
            };
            total
        ];
        let mut obs_point = vec![0u32; total];
        for o in self.observations.iter().filter(|o| visible(o)) {
            let at = next[o.point];
            next[o.point] += 1;
            obs_point[at] = o.point as u32;
            obs[at] = Obs {
                camera: o.camera as u32,
                pixel: o.pixel,
                right_x: o.right_x.unwrap_or(f64::NAN),
                weight: o.weight,
            };
        }
        let mut camera_obs = vec![Vec::new(); self.cameras.len()];
        for (i, o) in obs.iter().enumerate() {
            camera_obs[o.camera as usize].push(i as u32);
        }
        // A camera without observations would only add a zero block.
        let free: Vec<usize> = (0..self.cameras.len())
            .filter(|&c| !self.cameras[c].fixed && !camera_obs[c].is_empty())
            .collect();
        let mut slot = vec![u32::MAX; self.cameras.len()];
        for (s, &c) in free.iter().enumerate() {
            slot[c] = s as u32;
        }
        Layout {
            obs,
            point_ptr,
            obs_point,
            camera_obs,
            slot,
            free,
            group: self.cameras.iter().map(|c| c.intrinsics).collect(),
            refine: match options.refine_intrinsics {
                IntrinsicsRefinement::None => [false; 4],
                IntrinsicsRefinement::Focal => [true, true, false, false],
                IntrinsicsRefinement::FocalAndPrincipalPoint => [true; 4],
                IntrinsicsRefinement::FocalAndRadial => [true, true, true, false],
            },
            by_radial: options.refine_intrinsics == IntrinsicsRefinement::FocalAndRadial,
            ignored,
        }
    }

    /// Minimise the reprojection error over every camera that is not fixed,
    /// every point, and the chosen intrinsics.
    ///
    /// Points without an observation stay where they are. An observation whose
    /// point starts behind its camera is left out; one that starts in front
    /// stays in front.
    ///
    /// # Errors
    /// `InvalidInput` for an index out of range, a value that is not finite, a
    /// stereo observation without a positive baseline, or an invalid kernel.
    /// The problem is then unchanged.
    pub fn solve(&mut self, options: &BundleOptions) -> Result<BundleReport> {
        self.validate(options)?;
        let mut state = self.state();
        let layout = self.layout(&state, options);
        let ctx = Context {
            layout: &layout,
            kernel: options.kernel,
            baseline: self.baseline,
        };
        let refine = layout.refine[0];
        let mut cost = ctx.cost(&state);
        let mut report = BundleReport {
            initial_cost: cost,
            final_cost: cost,
            iterations: 0,
            termination: BundleTermination::NothingToOptimise,
            solver: ReducedSolver::Dense,
            ignored_observations: layout.ignored,
        };
        if layout.obs.is_empty() {
            return Ok(report);
        }
        let mut reduced = ctx.reduced_pattern();
        let mut cholesky = None;
        if options.solver != ReducedSolver::Dense && !layout.free.is_empty() {
            let analysis = BlockCholesky::analyze(&reduced);
            let n = layout.free.len() as f64;
            let dense = n * n * n / 6.0;
            if options.solver == ReducedSolver::Sparse
                || sparse_cost_ratio(n) * (analysis.block_operations() as f64) < dense
            {
                report.solver = ReducedSolver::Sparse;
                cholesky = Some(analysis);
            }
        }

        let mut damping = Damping::new(1e-4);
        let mut lin = ctx.linearise(&state, refine);
        report.termination = BundleTermination::IterationLimit;
        while report.iterations < options.max_iterations {
            report.iterations += 1;
            let mut accepted = false;
            if let Some(step) =
                ctx.solve_step(&lin, damping.lambda, &mut reduced, cholesky.as_mut())
            {
                let predicted = ctx.predicted_decrease(&lin, &step, damping.lambda);
                let (step_norm, size) = ctx.step_size(&state, &step);
                let trial = ctx.apply(&state, &step);
                if let Some((trial, new_cost)) = trial {
                    let decrease = cost - new_cost;
                    if decrease > 0.0 && predicted > 0.0 {
                        accepted = true;
                        state = trial;
                        let done = decrease <= options.cost_tolerance * cost
                            || step_norm <= options.step_tolerance * size;
                        cost = new_cost;
                        damping.accept(decrease / predicted);
                        if done {
                            report.termination = BundleTermination::Converged;
                            break;
                        }
                        lin = ctx.linearise(&state, refine);
                    } else if step_norm <= options.step_tolerance * size {
                        // At the minimum, up to rounding of the cost.
                        report.termination = BundleTermination::Converged;
                        break;
                    }
                }
            }
            if !accepted && !damping.reject() {
                report.termination = BundleTermination::Stalled;
                break;
            }
        }
        report.final_cost = cost;
        for (c, pose) in self.cameras.iter_mut().zip(state.pose) {
            c.pose = pose;
        }
        for (p, x) in self.points.iter_mut().zip(state.points) {
            *p = Point3::from(x);
        }
        self.intrinsics = state.lenses.iter().map(|lens| lens.k).collect();
        if layout.by_radial {
            self.radial = state.lenses.iter().map(|lens| lens.radial).collect();
        }
        Ok(report)
    }
}

struct Context<'a> {
    layout: &'a Layout,
    kernel: RobustKernel,
    baseline: f64,
}

impl Context<'_> {
    fn point_obs(&self, p: usize) -> std::ops::Range<usize> {
        self.layout.point_ptr[p]..self.layout.point_ptr[p + 1]
    }

    /// Cost of the observations of one point; `None` if one does not project.
    fn point_cost(&self, s: &State, p: usize, x: &Vector3<f64>) -> Option<f64> {
        let mut sum = 0.0;
        for o in &self.layout.obs[self.point_obs(p)] {
            let c = o.camera as usize;
            let r = residual(
                &s.lenses[self.layout.group[c]],
                &s.rotation[c],
                &s.pose[c].translation,
                self.baseline,
                x,
                o,
            )?;
            sum += self
                .kernel
                .evaluate(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
                .0;
        }
        Some(0.5 * sum)
    }

    fn cost(&self, s: &State) -> f64 {
        let parts: Vec<f64> = (0..s.points.len())
            .into_par_iter()
            .chunks(POINT_CHUNK)
            .map(|c| {
                c.into_iter()
                    .map(|p| self.point_cost(s, p, &s.points[p]).unwrap_or(0.0))
                    .sum()
            })
            .collect();
        parts.iter().sum()
    }

    /// The state after `step` and its cost. A point that the step would put
    /// behind a camera keeps its position; `None` if it is behind it anyway.
    fn apply(&self, s: &State, step: &Step) -> Option<(State, f64)> {
        let mut out = s.clone();
        for (d, &c) in step.camera.iter().zip(&self.layout.free) {
            let q = UnitQuaternion::from_scaled_axis(Vector3::new(d[0], d[1], d[2]));
            let pose = &mut out.pose[c];
            pose.rotation = UnitQuaternion::new_normalize((q * pose.rotation).into_inner());
            pose.translation += Vector3::new(d[3], d[4], d[5]);
            out.rotation[c] = pose.rotation_matrix();
        }
        for (d, lens) in step.intrinsics.iter().zip(&mut out.lenses) {
            let k = &mut lens.k;
            if self.layout.by_radial {
                k.fy *= (k.fx + d[0]) / k.fx;
                k.fx += d[0];
                lens.radial[0] += d[1];
                lens.radial[1] += d[2];
            } else {
                k.fx += d[0];
                k.fy += d[1];
                k.cx += d[2];
                k.cy += d[3];
            }
            if !(k.fx > 0.0 && k.fy > 0.0) {
                return None;
            }
        }
        let mut points = std::mem::take(&mut out.points);
        let parts: Option<Vec<f64>> = points
            .par_chunks_mut(POINT_CHUNK)
            .enumerate()
            .map(|(chunk, points)| {
                let mut sum = 0.0;
                for (i, x) in points.iter_mut().enumerate() {
                    let p = chunk * POINT_CHUNK + i;
                    let moved = *x + step.point[p];
                    sum += match self.point_cost(&out, p, &moved) {
                        Some(cost) => {
                            *x = moved;
                            cost
                        }
                        None => self.point_cost(&out, p, x)?,
                    };
                }
                Some(sum)
            })
            .collect();
        let cost: f64 = parts?.iter().sum();
        out.points = points;
        cost.is_finite().then_some((out, cost))
    }

    /// Norm of the step and of the variables it moves.
    fn step_size(&self, s: &State, step: &Step) -> (f64, f64) {
        let norm = step.camera.iter().map(|d| d.norm_squared()).sum::<f64>()
            + step.point.iter().map(|d| d.norm_squared()).sum::<f64>()
            + step
                .intrinsics
                .iter()
                .map(|d| d.norm_squared())
                .sum::<f64>();
        let size = (self.layout.free.iter())
            .map(|&c| 1.0 + s.pose[c].translation.norm_squared())
            .sum::<f64>()
            + s.points.iter().map(|p| p.norm_squared()).sum::<f64>()
            + if step.intrinsics.is_empty() {
                0.0
            } else {
                (s.lenses.iter())
                    .map(|Lens { k, .. }| k.fx * k.fx + k.fy * k.fy)
                    .sum()
            };
        (norm.sqrt(), size.sqrt())
    }

    fn linearise(&self, s: &State, refine: bool) -> Linearisation {
        let layout = self.layout;
        let at = |i: usize| -> Option<(Linearised, f64)> {
            let o = &layout.obs[i];
            let c = o.camera as usize;
            let l = linearise(
                &s.lenses[layout.group[c]],
                layout.by_radial,
                &s.rotation[c],
                &s.pose[c].translation,
                self.baseline,
                &s.points[layout.obs_point[i] as usize],
                o,
            )?;
            let r = &l.residual;
            let weight = self
                .kernel
                .evaluate(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
                .1;
            Some((l, weight))
        };

        let n_points = s.points.len();
        let mut v = vec![Matrix3::zeros(); n_points];
        let mut g_point = vec![Vector3::zeros(); n_points];
        let mut w = vec![Matrix6x3::zeros(); layout.obs.len()];
        let mut k = vec![Matrix4x3::zeros(); if refine { layout.obs.len() } else { 0 }];
        // Hand each task the observation blocks of its own points.
        let mut tasks = Vec::with_capacity(n_points.div_ceil(POINT_CHUNK));
        let (mut w_rest, mut k_rest) = (w.as_mut_slice(), k.as_mut_slice());
        for (chunk, (v, g)) in v
            .chunks_mut(POINT_CHUNK)
            .zip(g_point.chunks_mut(POINT_CHUNK))
            .enumerate()
        {
            let first = chunk * POINT_CHUNK;
            let range = layout.point_ptr[first]..layout.point_ptr[first + v.len()];
            let (w, tail) = std::mem::take(&mut w_rest).split_at_mut(range.len());
            w_rest = tail;
            let (k, tail) =
                std::mem::take(&mut k_rest).split_at_mut(if refine { range.len() } else { 0 });
            k_rest = tail;
            tasks.push((first, v, g, w, k));
        }
        tasks.into_par_iter().for_each(|(first, v, g, w, k)| {
            let base = layout.point_ptr[first];
            for (p, (v, g)) in v.iter_mut().zip(g).enumerate() {
                for i in self.point_obs(first + p) {
                    let Some((l, weight)) = at(i) else { continue };
                    for row in 0..l.rows {
                        let scaled = l.point[row] * weight;
                        *v += l.point[row].transpose() * scaled;
                        *g += scaled.transpose() * l.residual[row];
                        w[i - base] += l.camera[row].transpose() * scaled;
                        if refine {
                            k[i - base] += self.intrinsics_row(&l, row) * scaled;
                        }
                    }
                }
            }
        });

        // Second pass by camera, so that each camera block has one writer.
        // Fixed cameras matter only to the intrinsics.
        let blocks: Vec<_> = (0..s.pose.len())
            .into_par_iter()
            .map(|c| {
                let mut u = Matrix6::zeros();
                let mut g = Vector6::zeros();
                let mut border = Matrix6x4::zeros();
                let mut corner = Matrix4::zeros();
                let mut g_k = Vector4::zeros();
                if layout.slot[c] == u32::MAX && !refine {
                    return (u, g, border, corner, g_k);
                }
                for &i in &layout.camera_obs[c] {
                    let Some((l, weight)) = at(i as usize) else {
                        continue;
                    };
                    for row in 0..l.rows {
                        let scaled = l.camera[row].transpose() * weight;
                        u += scaled * l.camera[row];
                        g += scaled * l.residual[row];
                        if refine {
                            let ik = self.intrinsics_row(&l, row);
                            border += scaled * ik.transpose();
                            corner += ik * ik.transpose() * weight;
                            g_k += ik * (weight * l.residual[row]);
                        }
                    }
                }
                (u, g, border, corner, g_k)
            })
            .collect();
        let groups = if refine { s.lenses.len() } else { 0 };
        let mut corner = vec![Matrix4::zeros(); groups];
        let mut g_intrinsics = vec![Vector4::zeros(); groups];
        if refine {
            for (c, b) in blocks.iter().enumerate() {
                corner[layout.group[c]] += b.3;
                g_intrinsics[layout.group[c]] += b.4;
            }
        }
        Linearisation {
            v,
            g_point,
            w,
            k,
            u: layout.free.iter().map(|&c| blocks[c].0).collect(),
            g_camera: layout.free.iter().map(|&c| blocks[c].1).collect(),
            border: layout.free.iter().map(|&c| blocks[c].2).collect(),
            corner,
            g_intrinsics,
        }
    }

    /// Derivative of a row by the refined intrinsics; zero for the others.
    fn intrinsics_row(&self, l: &Linearised, row: usize) -> Vector4<f64> {
        Vector4::from_fn(|i, _| {
            if self.layout.refine[i] {
                l.intrinsics[row][i]
            } else {
                0.0
            }
        })
    }

    fn reduced_pattern(&self) -> BlockSymmetric<6> {
        let layout = self.layout;
        // Partners of each free camera with a lower slot, found camera by
        // camera to avoid listing every pair of every point.
        let partners: Vec<Vec<(usize, usize)>> = layout
            .free
            .par_iter()
            .enumerate()
            .map(|(row, &c)| {
                let mut seen = vec![false; row];
                for &i in &layout.camera_obs[c] {
                    for o in &layout.obs[self.point_obs(layout.obs_point[i as usize] as usize)] {
                        let col = layout.slot[o.camera as usize] as usize;
                        if col < row {
                            seen[col] = true;
                        }
                    }
                }
                (0..row)
                    .filter(|&col| seen[col])
                    .map(|col| (row, col))
                    .collect()
            })
            .collect();
        BlockSymmetric::from_pattern(layout.free.len(), partners.into_iter().flatten())
            .expect("slots are below the number of free cameras")
    }

    /// Solve the damped normal equations; `None` if they are not positive
    /// definite at this damping.
    fn solve_step(
        &self,
        lin: &Linearisation,
        lambda: f64,
        reduced: &mut BlockSymmetric<6>,
        cholesky: Option<&mut BlockCholesky<6>>,
    ) -> Option<Step> {
        let layout = self.layout;
        let refine = !lin.corner.is_empty();
        let groups = lin.corner.len();

        // Whiten the point part: V = L L', Z = W inv(L'), y = inv(L) g.
        struct Whitened {
            inverse: Matrix3<f64>,
            y: Vector3<f64>,
        }
        let whitened: Vec<Whitened> = (lin.v.par_iter())
            .zip(&lin.g_point)
            .with_min_len(POINT_CHUNK)
            .map(|(v, g)| {
                let mut v = *v;
                for d in 0..3 {
                    v[(d, d)] = Damping::apply(lambda, v[(d, d)]);
                }
                // Not positive definite only for overflow; the point then
                // takes no part and the step is judged by its cost.
                let inverse = (v.cholesky())
                    .and_then(|c| c.l().try_inverse())
                    .unwrap_or_else(Matrix3::zeros);
                Whitened {
                    inverse,
                    y: inverse * g,
                }
            })
            .collect();
        let z: Vec<Matrix6x3<f64>> = (lin.w.par_iter().enumerate())
            .with_min_len(1024)
            .map(|(i, w)| w * whitened[layout.obs_point[i] as usize].inverse.transpose())
            .collect();
        let zk: Vec<Matrix4x3<f64>> = (lin.k.par_iter().enumerate())
            .with_min_len(1024)
            .map(|(i, k)| k * whitened[layout.obs_point[i] as usize].inverse.transpose())
            .collect();

        // One row of the reduced system per free camera.
        let rows: Vec<(Vector6<f64>, Vec<Matrix6x4<f64>>)> = reduced
            .rows_mut()
            .into_par_iter()
            .enumerate()
            .map_init(
                || vec![usize::MAX; layout.free.len()],
                |position, (row, (cols, blocks))| {
                    for (at, &col) in cols.iter().enumerate() {
                        position[col] = at;
                    }
                    blocks.fill(Matrix6::zeros());
                    let mut rhs = -lin.g_camera[row];
                    let mut border = vec![Matrix6x4::zeros(); groups];
                    for &a in &layout.camera_obs[layout.free[row]] {
                        let a = a as usize;
                        let p = layout.obs_point[a] as usize;
                        let za = &z[a];
                        rhs += za * whitened[p].y;
                        for b in self.point_obs(p) {
                            let camera = layout.obs[b].camera as usize;
                            let col = layout.slot[camera] as usize;
                            if col <= row {
                                sub_mul_transpose(&mut blocks[position[col]], za, &z[b]);
                            }
                            if refine {
                                border[layout.group[camera]] -= za * zk[b].transpose();
                            }
                        }
                    }
                    let diagonal = blocks.last_mut().expect("the diagonal is stored");
                    *diagonal += lin.u[row];
                    for d in 0..6 {
                        diagonal[(d, d)] +=
                            Damping::apply(lambda, lin.u[row][(d, d)]) - lin.u[row][(d, d)];
                    }
                    if refine {
                        border[layout.group[layout.free[row]]] += lin.border[row];
                    }
                    (rhs, border)
                },
            )
            .collect();

        // Right-hand side in column 0, the intrinsics border in the others.
        let n = layout.free.len();
        let width = 1 + 4 * groups;
        let mut solution = DMatrix::zeros(6 * n, width);
        for (row, (rhs, border)) in rows.iter().enumerate() {
            solution.fixed_view_mut::<6, 1>(6 * row, 0).copy_from(rhs);
            for (g, b) in border.iter().enumerate() {
                solution
                    .fixed_view_mut::<6, 4>(6 * row, 1 + 4 * g)
                    .copy_from(b);
            }
        }
        if n > 0 {
            match cholesky {
                Some(cholesky) => {
                    if !cholesky.factor(reduced) {
                        return None;
                    }
                    let solved: Vec<Vec<Vector6<f64>>> = (0..width)
                        .into_par_iter()
                        .map(|c| {
                            let mut x: Vec<Vector6<f64>> = (0..n)
                                .map(|r| solution.fixed_view::<6, 1>(6 * r, c).into_owned())
                                .collect();
                            cholesky.solve_in_place(&mut x);
                            x
                        })
                        .collect();
                    for (c, x) in solved.iter().enumerate() {
                        for (r, x) in x.iter().enumerate() {
                            solution.fixed_view_mut::<6, 1>(6 * r, c).copy_from(x);
                        }
                    }
                }
                None => {
                    if !dense_cholesky_solve(&mut reduced.to_dense_lower(), &mut solution) {
                        return None;
                    }
                }
            }
        }

        let d_intrinsics = if refine {
            self.solve_intrinsics(lin, lambda, &zk, &rows, &solution, |p| &whitened[p].y)?
        } else {
            DVector::zeros(0)
        };
        let mut d_camera: DVector<f64> = solution.column(0).into_owned();
        if refine {
            d_camera -= solution.columns(1, 4 * groups) * &d_intrinsics;
        }
        let camera: Vec<Vector6<f64>> = (0..n)
            .map(|r| d_camera.fixed_rows::<6>(6 * r).into_owned())
            .collect();
        let intrinsics: Vec<Vector4<f64>> = (0..groups)
            .map(|g| d_intrinsics.fixed_rows::<4>(4 * g).into_owned())
            .collect();
        let point: Vec<Vector3<f64>> = whitened
            .par_iter()
            .enumerate()
            .with_min_len(POINT_CHUNK)
            .map(|(p, white)| {
                let mut y = -white.y;
                for i in self.point_obs(p) {
                    let c = layout.obs[i].camera as usize;
                    if let Some(d) = camera.get(layout.slot[c] as usize) {
                        y -= z[i].tr_mul(d);
                    }
                    if refine {
                        y -= zk[i].tr_mul(&intrinsics[layout.group[c]]);
                    }
                }
                white.inverse.tr_mul(&y)
            })
            .collect();
        let step = Step {
            camera,
            intrinsics,
            point,
        };
        step.camera
            .iter()
            .all(|d| d.iter().all(|v| v.is_finite()))
            .then_some(step)
    }

    /// Eliminate the cameras from the intrinsics corner and solve it.
    fn solve_intrinsics<'w>(
        &self,
        lin: &Linearisation,
        lambda: f64,
        zk: &[Matrix4x3<f64>],
        rows: &[(Vector6<f64>, Vec<Matrix6x4<f64>>)],
        solution: &DMatrix<f64>,
        y: impl Fn(usize) -> &'w Vector3<f64> + Sync,
    ) -> Option<DVector<f64>> {
        let layout = self.layout;
        let groups = lin.corner.len();
        let mut s = DMatrix::zeros(4 * groups, 4 * groups);
        let mut rhs = DVector::zeros(4 * groups);
        for g in 0..groups {
            let mut corner = lin.corner[g];
            for d in 0..4 {
                corner[(d, d)] = if layout.refine[d] {
                    Damping::apply(lambda, corner[(d, d)])
                } else {
                    1.0
                };
            }
            s.fixed_view_mut::<4, 4>(4 * g, 4 * g).copy_from(&corner);
            rhs.fixed_rows_mut::<4>(4 * g)
                .copy_from(&-lin.g_intrinsics[g]);
        }
        // The points couple the groups that see them.
        let n_points = lin.v.len();
        let parts: Vec<(DMatrix<f64>, DVector<f64>)> = (0..n_points.div_ceil(POINT_CHUNK))
            .into_par_iter()
            .map(|chunk| {
                let mut s = DMatrix::zeros(4 * groups, 4 * groups);
                let mut rhs = DVector::zeros(4 * groups);
                let mut sums: Vec<(usize, Matrix4x3<f64>)> = Vec::new();
                for p in chunk * POINT_CHUNK..((chunk + 1) * POINT_CHUNK).min(n_points) {
                    sums.clear();
                    for i in self.point_obs(p) {
                        let g = layout.group[layout.obs[i].camera as usize];
                        match sums.iter_mut().find(|(h, _)| *h == g) {
                            Some((_, sum)) => *sum += zk[i],
                            None => sums.push((g, zk[i])),
                        }
                    }
                    for (g, a) in &sums {
                        let mut r = rhs.fixed_rows_mut::<4>(4 * g);
                        r += a * y(p);
                        for (h, b) in &sums {
                            let mut block = s.fixed_view_mut::<4, 4>(4 * g, 4 * h);
                            block -= a * b.transpose();
                        }
                    }
                }
                (s, rhs)
            })
            .collect();
        for (part_s, part_rhs) in &parts {
            s += part_s;
            rhs += part_rhs;
        }
        for (row, (_, border)) in rows.iter().enumerate() {
            for (g, b) in border.iter().enumerate() {
                let mut r = rhs.fixed_rows_mut::<4>(4 * g);
                r -= b.tr_mul(&solution.fixed_view::<6, 1>(6 * row, 0));
                for h in 0..groups {
                    let mut block = s.fixed_view_mut::<4, 4>(4 * g, 4 * h);
                    block -= b.tr_mul(&solution.fixed_view::<6, 4>(6 * row, 1 + 4 * h));
                }
            }
        }
        s.cholesky().map(|c| c.solve(&rhs))
    }

    /// Decrease of the cost according to the damped quadratic model.
    fn predicted_decrease(&self, lin: &Linearisation, step: &Step, lambda: f64) -> f64 {
        fn term<const N: usize>(
            h: &nalgebra::SMatrix<f64, N, N>,
            g: &nalgebra::SVector<f64, N>,
            d: &nalgebra::SVector<f64, N>,
            lambda: f64,
        ) -> f64 {
            (0..N)
                .map(|i| {
                    let damping = Damping::apply(lambda, h[(i, i)]) - h[(i, i)];
                    d[i] * (damping * d[i] - g[i])
                })
                .sum()
        }
        let cameras: f64 = (lin.u.iter().zip(&lin.g_camera).zip(&step.camera))
            .map(|((h, g), d)| term(h, g, d, lambda))
            .sum();
        let points: f64 = (lin.v.iter().zip(&lin.g_point).zip(&step.point))
            .map(|((h, g), d)| term(h, g, d, lambda))
            .sum();
        let intrinsics: f64 = (lin
            .corner
            .iter()
            .zip(&lin.g_intrinsics)
            .zip(&step.intrinsics))
        .map(|((h, g), d)| term(h, g, d, lambda))
        .sum();
        0.5 * (cameras + points + intrinsics)
    }
}

/// `target -= a * b'`, unrolled: this is the inner loop of the solver.
#[inline]
fn sub_mul_transpose(target: &mut Matrix6<f64>, a: &Matrix6x3<f64>, b: &Matrix6x3<f64>) {
    let (a, b) = (&a.data.0, &b.data.0);
    for (c, out) in target.data.0.iter_mut().enumerate() {
        let (b0, b1, b2) = (b[0][c], b[1][c], b[2][c]);
        for r in 0..6 {
            out[r] -= a[0][r] * b0 + a[1][r] * b1 + a[2][r] * b2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Central differences of every residual row by every parameter, for
    /// monocular and stereo observations.
    #[test]
    fn analytic_jacobian_matches_finite_differences() {
        let k = CameraIntrinsics::new(510.0, 490.0, 318.0, 243.0, 640, 480);
        let baseline = 0.12;
        for (radial, by_radial) in [
            ([0.0; 2], false),
            ([-0.2, 0.05], false),
            ([-0.2, 0.05], true),
            ([0.0; 2], true),
        ] {
            let lens = Lens { k, radial };
            for (axis, t, x) in [
                ([0.0, 0.0, 0.0], [0.1, -0.2, 0.3], [0.4, -0.3, 4.0]),
                ([0.4, -0.9, 0.3], [-0.5, 0.2, 1.0], [1.4, 0.7, 5.0]),
                ([0.0, 3.0, 0.1], [0.3, 0.1, 9.0], [0.2, -1.0, 3.0]),
            ] {
                let q = UnitQuaternion::from_scaled_axis(Vector3::from(axis));
                let t = Vector3::from(t);
                let x = Vector3::from(x);
                let stereo = !by_radial && !lens.is_distorted();
                for right_x in [f64::NAN, 300.0].into_iter().take(1 + usize::from(stereo)) {
                    let o = Obs {
                        camera: 0,
                        pixel: Point2::new(300.0, 200.0),
                        right_x,
                        weight: 0.7,
                    };
                    let rotation = q.to_rotation_matrix().into_inner();
                    let l = linearise(&lens, by_radial, &rotation, &t, baseline, &x, &o).unwrap();
                    assert_eq!(l.rows, if right_x.is_nan() { 2 } else { 3 });
                    // Parameters 0..6 camera, 6..10 intrinsics, 10..13 point.
                    let eval = |i: usize, h: f64| {
                        let mut d = [0.0; 13];
                        d[i] = h;
                        let r =
                            UnitQuaternion::from_scaled_axis(Vector3::new(d[0], d[1], d[2])) * q;
                        let mut lens = lens;
                        if by_radial {
                            lens.k.fy *= 1.0 + d[6] / lens.k.fx;
                            lens.k.fx += d[6];
                            lens.radial[0] += d[7];
                            lens.radial[1] += d[8];
                        } else {
                            lens.k.fx += d[6];
                            lens.k.fy += d[7];
                            lens.k.cx += d[8];
                            lens.k.cy += d[9];
                        }
                        residual(
                            &lens,
                            &r.to_rotation_matrix().into_inner(),
                            &(t + Vector3::new(d[3], d[4], d[5])),
                            baseline,
                            &(x + Vector3::new(d[10], d[11], d[12])),
                            &o,
                        )
                        .unwrap()
                    };
                    for i in 0..13 {
                        let h = 1e-6;
                        let (plus, minus) = (eval(i, h), eval(i, -h));
                        for row in 0..l.rows {
                            let fd = (plus[row] - minus[row]) / (2.0 * h);
                            let analytic = match i {
                                0..6 => l.camera[row][i],
                                6..10 => l.intrinsics[row][i - 6],
                                _ => l.point[row][i - 10],
                            };
                            assert!(
                                (fd - analytic).abs() < 1e-6 * (1.0 + fd.abs()),
                                "row {row} parameter {i}: {analytic} against {fd}"
                            );
                        }
                    }
                }
            }
        }
    }
}
