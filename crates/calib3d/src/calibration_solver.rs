//! The joint least-squares problem of calibrating cameras that are fixed to
//! each other, for any lens model. One camera is the smallest such rig.
//!
//! Every residual depends on one camera, on its place in the rig and on the
//! board's pose in one view. The boards are eliminated view by view, so a step
//! costs one 6x6 system per view and one system in the parameters of the
//! cameras, however many views there are.

use crate::Lens;
use crate::project::camera_point_jacobian;
use cv_core::{
    CameraIntrinsics, Distortion, ExtendedDistortion, FisheyeDistortion, LensModel, Pose,
};
use nalgebra::{
    DMatrix, DVector, Matrix2x3, Matrix6, Point2, Point3, UnitQuaternion, Vector3, Vector6,
};
use rayon::prelude::*;

/// fx, fy, cx, cy and the largest number of lens coefficients.
pub(crate) const MAX_CAMERA: usize = 4 + 14;
/// A camera and its pose in the rig.
const MAX_BLOCK: usize = MAX_CAMERA + 6;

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
    /// Keeps a known camera, or with `refine` only the coefficients of its lens
    /// that are zero.
    pub(crate) fn known<L: LensModel>(lens: &L, refine: bool) -> Self {
        let mut fixed = Self {
            focal: !refine,
            aspect: None,
            center: !refine,
            lens: [true; MAX_CAMERA - 4],
        };
        for (fixed, c) in fixed.lens.iter_mut().zip(lens.coefficients().as_ref()) {
            *fixed = !refine || *c == 0.0;
        }
        fixed
    }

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

/// What one camera saw in one view.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sight<'a> {
    pub camera: usize,
    pub object: &'a [Point3<f64>],
    pub image: &'a [Point2<f64>],
}

/// The sights of one camera that saw every view.
pub(crate) fn sights<'a>(
    object: &'a [Vec<Point3<f64>>],
    image: &'a [Vec<Point2<f64>>],
) -> Vec<Vec<Sight<'a>>> {
    let views = object.iter().zip(image);
    views
        .map(|(object, image)| {
            vec![Sight {
                camera: 0,
                object,
                image,
            }]
        })
        .collect()
}

/// Cameras that are fixed to each other, and the boards they saw.
#[derive(Debug, Clone)]
pub(crate) struct Rig<E> {
    pub cameras: Vec<E>,
    /// From the first camera's frame to that of each camera. The first is the
    /// identity and stays so.
    pub poses: Vec<Pose>,
    /// From the board of every view to the first camera.
    pub boards: Vec<Pose>,
}

/// What a point costs that is `e` pixels off.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Loss {
    /// `e^2`
    Squares,
    /// `c^2 ln(1 + e^2 / c^2)`, which hardly rises for wrong points.
    Cauchy(f64),
}

impl Loss {
    fn cost(self, [dx, dy]: [f64; 2]) -> f64 {
        let squared = dx * dx + dy * dy;
        match self {
            Self::Squares => squared,
            Self::Cauchy(c) => c * c * (squared / (c * c)).ln_1p(),
        }
    }

    /// The derivative of the cost by the squared error.
    fn weight(self, [dx, dy]: [f64; 2]) -> f64 {
        match self {
            Self::Squares => 1.0,
            Self::Cauchy(c) => 1.0 / (1.0 + (dx * dx + dy * dy) / (c * c)),
        }
    }
}

/// The free parameters of a camera.
pub(crate) struct Free {
    parameters: Vec<usize>,
    ratio: Option<f64>,
    /// Number of the camera's first parameter among those of all cameras. Its
    /// pose in the rig follows the camera's own.
    first: usize,
}

/// One camera's part of the normal equations of one view.
struct Block {
    first: usize,
    /// Number of parameters.
    n: usize,
    /// Camera by camera, below and on the diagonal, and camera by board.
    cc: [[f64; MAX_BLOCK]; MAX_BLOCK],
    cp: [[f64; 6]; MAX_BLOCK],
    /// `J^T r`.
    gc: [f64; MAX_BLOCK],
}

/// One view's part of the normal equations.
pub(crate) struct View {
    /// In the order of the cameras.
    blocks: Vec<Block>,
    /// Board by board, and its `J^T r`.
    pp: Matrix6<f64>,
    gp: Vector6<f64>,
    weights: Weights,
}

/// Sums over points, from which the size of the errors follows if some of them
/// had little weight.
#[derive(Default)]
struct Weights {
    points: f64,
    /// [`Loss::weight`] and its square.
    first: f64,
    second: f64,
    /// Squared error times squared weight.
    errors: f64,
}

impl Weights {
    fn add(&mut self, weight: f64, [dx, dy]: [f64; 2]) {
        self.points += 1.0;
        self.first += weight;
        self.second += weight * weight;
        self.errors += weight * weight * (dx * dx + dy * dy);
    }

    /// What the inverse of the weighted normal equations must be multiplied
    /// with to be the covariance of the result, from Huber's formula for
    /// M-estimators (Robust Statistics, section 7.6). `excess` is the number of
    /// residuals beyond that of parameters. For least squares this is the mean
    /// squared residual.
    fn variance(views: &[View], excess: f64) -> f64 {
        let sum = |part: fn(&Self) -> f64| views.iter().map(|v| part(&v.weights)).sum::<f64>();
        let points = sum(|w| w.points);
        // The derivative of a weighted error by the error, averaged over both
        // axes, is the square of the weight for both kinds of `Loss`.
        let slope = sum(|w| w.second) / points;
        sum(|w| w.errors) / excess * (sum(|w| w.first) / points) / (slope * slope)
    }
}

impl View {
    /// Adds a residual with its derivatives by the last block's camera and by
    /// the board's pose.
    #[inline]
    fn add(&mut self, r: f64, camera: &[f64], board: &[f64; 6]) {
        if let Some(block) = self.blocks.last_mut() {
            for (a, &c) in camera.iter().enumerate() {
                for (out, &other) in block.cc[a][..=a].iter_mut().zip(camera) {
                    *out += c * other;
                }
                for (out, &p) in block.cp[a].iter_mut().zip(board) {
                    *out += c * p;
                }
                block.gc[a] += c * r;
            }
        }
        for a in 0..6 {
            for b in 0..6 {
                self.pp[(a, b)] += board[a] * board[b];
            }
            self.gp[a] += board[a] * r;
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

/// A camera with a lens.
#[derive(Debug, Clone, Copy)]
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

impl Pixel {
    fn scale(&mut self, by: f64) {
        self.residual = self.residual.map(|r| r * by);
        self.by_camera = self.by_camera.map(|row| row.map(|d| d * by));
        self.by_point *= by;
    }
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
}

fn moved_pose(pose: &Pose, step: &Vector6<f64>) -> Pose {
    let turn = UnitQuaternion::from_scaled_axis(-step.fixed_rows::<3>(0));
    Pose::from_quat_translation(
        turn * pose.rotation,
        pose.translation - step.fixed_rows::<3>(3),
    )
}

/// Where a camera and a board are.
pub(crate) struct Placed<'a> {
    /// `None` for the first camera, which the rig is measured from.
    camera: Option<&'a Pose>,
    board: &'a Pose,
}

/// A camera whose parameters can be fitted.
pub(crate) trait Optics: Clone + Send + Sync {
    /// Number of coefficients of the lens.
    fn coefficients(&self) -> usize;

    /// What the points of a board cost.
    fn cost(&self, from_board: &Pose, sight: &Sight, loss: Loss) -> f64;

    /// Adds the points of a board to a view whose last block is this camera's.
    fn equations(&self, free: &Free, at: &Placed, sight: &Sight, loss: Loss, out: &mut View);

    /// [`LensModel::rises_within`] of the lens.
    fn rises_within(&self, radius: f64, slope: f64) -> bool;

    /// The camera after subtracting a step. A fixed aspect ratio holds
    /// afterwards, also after an empty step.
    fn moved(&self, free: &Free, step: &[f64]) -> Self;
}

impl<L: LensModel> Optics for Eye<L> {
    fn coefficients(&self) -> usize {
        self.lens.coefficients().as_ref().len()
    }

    fn cost(&self, from_board: &Pose, sight: &Sight, loss: Loss) -> f64 {
        let points = sight.object.iter().zip(sight.image);
        points
            .filter_map(|(p, q)| {
                self.error(
                    &(from_board.rotation * p.coords + from_board.translation),
                    q,
                )
            })
            .map(|error| loss.cost(error))
            .sum()
    }

    fn equations(&self, free: &Free, at: &Placed, sight: &Sight, loss: Loss, out: &mut View) {
        let rotation = at.board.rotation_matrix();
        let in_rig = at.camera.map(|pose| (pose.rotation_matrix(), pose));
        let n = free.parameters.len();
        for (p, q) in sight.object.iter().zip(sight.image) {
            let turned = rotation * p.coords;
            let in_first = turned + at.board.translation;
            let moved = in_rig.map(|(rotation, pose)| (rotation, rotation * in_first, pose));
            let pc = moved.map_or(in_first, |(_, turned, pose)| turned + pose.translation);
            let Some(mut pixel) = self.pixel(&pc, q, &free.parameters, free.ratio) else {
                continue;
            };
            let weight = loss.weight(pixel.residual);
            out.weights.add(weight, pixel.residual);
            if matches!(loss, Loss::Cauchy(_)) {
                pixel.scale(weight.sqrt());
            }
            // All cameras but the first see the board's pose through the rig.
            let (by_board, by_rig) = match &moved {
                None => (by_pose(&pixel.by_point, &turned), None),
                Some((rotation, in_camera, _)) => (
                    by_pose(&(pixel.by_point * rotation), &turned),
                    Some(by_pose(&pixel.by_point, in_camera)),
                ),
            };
            for i in 0..2 {
                let mut by_camera = [0.0; MAX_BLOCK];
                let mut used = n;
                by_camera[..n].copy_from_slice(&pixel.by_camera[i][..n]);
                if let Some(by_rig) = &by_rig {
                    by_camera[n..n + 6].copy_from_slice(&by_rig[i]);
                    used += 6;
                }
                out.add(pixel.residual[i], &by_camera[..used], &by_board[i]);
            }
        }
    }

    fn rises_within(&self, radius: f64, slope: f64) -> bool {
        self.lens.rises_within(radius, slope)
    }

    fn moved(&self, free: &Free, step: &[f64]) -> Self {
        let mut k = self.intrinsics;
        let mut coefficients = self.lens.coefficients();
        for (&parameter, step) in free.parameters.iter().zip(step) {
            match parameter {
                0 => k.fx -= step,
                1 => k.fy -= step,
                2 => k.cx -= step,
                3 => k.cy -= step,
                i => coefficients.as_mut()[i - 4] -= step,
            }
        }
        if let Some(ratio) = free.ratio {
            k.fx = ratio * k.fy;
        }
        Self {
            intrinsics: k,
            lens: L::from_coefficients(coefficients),
        }
    }
}

/// A camera of a rig whose lens models differ.
#[derive(Debug, Clone, Copy)]
pub(crate) enum AnyEye {
    /// The five coefficients that most lenses need, which are faster alone.
    Plain(Eye<Distortion>),
    Perspective(Eye<ExtendedDistortion>),
    Fisheye(Eye<FisheyeDistortion>),
}

impl AnyEye {
    pub(crate) fn new(intrinsics: CameraIntrinsics, lens: Lens, fixed: &Fixed) -> Self {
        let plain = |lens: ExtendedDistortion| {
            (lens.as_brown_conrady()).filter(|_| fixed.lens[5..].iter().all(|&fixed| fixed))
        };
        match lens {
            Lens::Perspective(lens) => match plain(lens) {
                Some(lens) => Self::Plain(Eye { intrinsics, lens }),
                None => Self::Perspective(Eye { intrinsics, lens }),
            },
            Lens::Fisheye(lens) => Self::Fisheye(Eye { intrinsics, lens }),
        }
    }

    pub(crate) fn camera(&self) -> (CameraIntrinsics, Lens) {
        match self {
            Self::Plain(eye) => (eye.intrinsics, eye.lens.into()),
            Self::Perspective(eye) => (eye.intrinsics, eye.lens.into()),
            Self::Fisheye(eye) => (eye.intrinsics, eye.lens.into()),
        }
    }
}

impl Optics for AnyEye {
    fn coefficients(&self) -> usize {
        match self {
            Self::Plain(eye) => eye.coefficients(),
            Self::Perspective(eye) => eye.coefficients(),
            Self::Fisheye(eye) => eye.coefficients(),
        }
    }

    fn cost(&self, from_board: &Pose, sight: &Sight, loss: Loss) -> f64 {
        match self {
            Self::Plain(eye) => eye.cost(from_board, sight, loss),
            Self::Perspective(eye) => eye.cost(from_board, sight, loss),
            Self::Fisheye(eye) => eye.cost(from_board, sight, loss),
        }
    }

    fn equations(&self, free: &Free, at: &Placed, sight: &Sight, loss: Loss, out: &mut View) {
        match self {
            Self::Plain(eye) => eye.equations(free, at, sight, loss, out),
            Self::Perspective(eye) => eye.equations(free, at, sight, loss, out),
            Self::Fisheye(eye) => eye.equations(free, at, sight, loss, out),
        }
    }

    fn rises_within(&self, radius: f64, slope: f64) -> bool {
        match self {
            Self::Plain(eye) => eye.rises_within(radius, slope),
            Self::Perspective(eye) => eye.rises_within(radius, slope),
            Self::Fisheye(eye) => eye.rises_within(radius, slope),
        }
    }

    fn moved(&self, free: &Free, step: &[f64]) -> Self {
        match self {
            Self::Plain(eye) => Self::Plain(eye.moved(free, step)),
            Self::Perspective(eye) => Self::Perspective(eye.moved(free, step)),
            Self::Fisheye(eye) => Self::Fisheye(eye.moved(free, step)),
        }
    }
}

/// What the parameters of a rig are fitted to.
struct Problem<'a> {
    /// By view, in the order of the cameras.
    sights: &'a [Vec<Sight<'a>>],
    free: Vec<Free>,
    /// Number of free parameters of all cameras and of their poses.
    n: usize,
    loss: Loss,
}

impl<'a> Problem<'a> {
    fn new<E: Optics>(
        cameras: &[E],
        sights: &'a [Vec<Sight<'a>>],
        fixed: &[Fixed],
        loss: Loss,
    ) -> Self {
        let mut n = 0;
        let free = cameras.iter().zip(fixed).enumerate();
        let free = free
            .map(|(i, (camera, fixed))| {
                let free = Free {
                    parameters: fixed.free(camera.coefficients()),
                    ratio: fixed.ratio(),
                    first: n,
                };
                n += free.parameters.len() + if i == 0 { 0 } else { 6 };
                free
            })
            .collect();
        Self {
            sights,
            free,
            n,
            loss,
        }
    }

    fn cost<E: Optics>(&self, rig: &Rig<E>) -> f64 {
        let costs: Vec<f64> = (self.sights.par_iter().zip(&rig.boards))
            .map(|(sights, board)| {
                let costs = sights.iter().map(|sight| {
                    let camera = &rig.cameras[sight.camera];
                    match sight.camera {
                        0 => camera.cost(board, sight, self.loss),
                        i => camera.cost(&rig.poses[i].compose(board), sight, self.loss),
                    }
                });
                costs.sum()
            })
            .collect();
        costs.iter().sum()
    }

    fn equations<E: Optics>(&self, rig: &Rig<E>) -> Vec<View> {
        (self.sights.par_iter().zip(&rig.boards))
            .map(|(sights, board)| {
                let mut out = View {
                    blocks: Vec::with_capacity(sights.len()),
                    pp: Matrix6::zeros(),
                    gp: Vector6::zeros(),
                    weights: Weights::default(),
                };
                for sight in sights {
                    let i = sight.camera;
                    let free = &self.free[i];
                    out.blocks.push(Block {
                        first: free.first,
                        n: free.parameters.len() + if i == 0 { 0 } else { 6 },
                        cc: [[0.0; MAX_BLOCK]; MAX_BLOCK],
                        cp: [[0.0; 6]; MAX_BLOCK],
                        gc: [0.0; MAX_BLOCK],
                    });
                    let camera = (i > 0).then(|| &rig.poses[i]);
                    let at = Placed { camera, board };
                    rig.cameras[i].equations(free, &at, sight, self.loss, &mut out);
                }
                out
            })
            .collect()
    }

    /// The largest distance from its axis, at depth one, of the points that
    /// each camera saw.
    fn radii<E>(&self, rig: &Rig<E>) -> Vec<f64> {
        let mut squared = vec![0.0f64; rig.cameras.len()];
        for (sights, board) in self.sights.iter().zip(&rig.boards) {
            for sight in sights {
                let pose = rig.poses[sight.camera].compose(board);
                let rotation = pose.rotation_matrix();
                for p in sight.object {
                    let pc = rotation * p.coords + pose.translation;
                    if pc.z.abs() > 1e-12 {
                        let r2 = (pc.x * pc.x + pc.y * pc.y) / (pc.z * pc.z);
                        squared[sight.camera] = squared[sight.camera].max(r2);
                    }
                }
            }
        }
        squared.into_iter().map(f64::sqrt).collect()
    }

    /// The smallest slope that the lens of each camera may be fitted to, or
    /// `None` for a lens that is not fitted or that turns back already.
    fn slopes<E: Optics>(&self, rig: &Rig<E>) -> Vec<Option<f64>> {
        // A fit often ends at the limit. At zero the lens would stand still at
        // some radius, and the inverse would be useless around it. The smaller
        // limit is for starts that ended at the larger one before.
        const SLOPES: [f64; 2] = [0.02, 0.01];
        let cameras = rig.cameras.iter().zip(&self.free).zip(self.radii(rig));
        cameras
            .map(|((camera, free), radius)| {
                let fitted = free.parameters.iter().any(|&parameter| parameter >= 4);
                let mut slopes = SLOPES.into_iter().filter(|_| fitted);
                slopes.find(|&slope| camera.rises_within(radius, slope))
            })
            .collect()
    }

    /// Whether every lens rises by more than its entry in `least` between its
    /// points, see [`LensModel::rises_within`].
    fn rises<E: Optics>(&self, rig: &Rig<E>, least: &[Option<f64>]) -> bool {
        if least.iter().all(Option::is_none) {
            return true;
        }
        let mut cameras = rig.cameras.iter().zip(self.radii(rig)).zip(least);
        cameras.all(|((camera, radius), least)| {
            least.is_none_or(|slope| camera.rises_within(radius, slope))
        })
    }

    /// The rig after subtracting a step.
    fn moved<E: Optics>(&self, rig: &Rig<E>, step: &Step) -> Rig<E> {
        let mut moved = rig.clone();
        for (i, free) in self.free.iter().enumerate() {
            let step = &step.cameras.as_slice()[free.first..];
            moved.cameras[i] = rig.cameras[i].moved(free, step);
            if i > 0 {
                let step = Vector6::from_column_slice(&step[free.parameters.len()..][..6]);
                moved.poses[i] = moved_pose(&rig.poses[i], &step);
            }
        }
        for (board, step) in moved.boards.iter_mut().zip(&step.boards) {
            *board = moved_pose(board, step);
        }
        moved
    }
}

/// Minimises the reprojection error from `rig` with Levenberg-Marquardt, over
/// the boards, the poses in the rig, and what `fixed` leaves free of each
/// camera. Never returns a rig that fits worse than the one given, nor a fitted
/// lens that turns back between the points, or nearly so, unless it did before.
///
/// `sights` holds what was seen in every view, in the order of the cameras. A
/// sight must have as many pixels as points.
pub(crate) fn minimize<E: Optics>(
    mut rig: Rig<E>,
    sights: &[Vec<Sight>],
    fixed: &[Fixed],
    loss: Loss,
    max_iters: usize,
) -> Rig<E> {
    let problem = Problem::new(&rig.cameras, sights, fixed, loss);
    for (camera, free) in rig.cameras.iter_mut().zip(&problem.free) {
        *camera = camera.moved(free, &[]);
    }
    solve(rig, &problem, max_iters)
}

/// How uncertain a camera is.
pub(crate) struct Spread {
    /// Standard deviation of fx, fy, cx, cy and the coefficients of the lens,
    /// zero for a fixed one and infinite where the points do not determine it.
    pub camera: [f64; MAX_CAMERA],
    /// Covariance of a turn and a shift of the camera's pose in the rig, in
    /// the camera's frame.
    pub pose: Matrix6<f64>,
}

/// The uncertainty of every camera of a rig that [`minimize`] returned, from
/// the errors that are left.
pub(crate) fn spread<E: Optics>(
    rig: &Rig<E>,
    sights: &[Vec<Sight>],
    fixed: &[Fixed],
    loss: Loss,
) -> Vec<Spread> {
    let problem = Problem::new(&rig.cameras, sights, fixed, loss);
    let n = problem.n;
    let views = problem.equations(rig);
    let points: usize = sights
        .iter()
        .flatten()
        .map(|sight| sight.object.len())
        .sum();
    // Residuals beyond what the parameters can absorb.
    let excess = (2 * points) as f64 - (n + 6 * sights.len()) as f64;
    let covariance = (excess > 0.0)
        .then(|| Some(reduce(&views, n, 0.0)?.inverse() * Weights::variance(&views, excess)))
        .flatten()
        .unwrap_or_else(|| DMatrix::from_diagonal_element(n, n, f64::INFINITY));
    let cameras = problem.free.iter().enumerate();
    cameras
        .map(|(i, free)| {
            let mut camera = [0.0; MAX_CAMERA];
            for (a, &parameter) in free.parameters.iter().enumerate() {
                let i = free.first + a;
                camera[parameter] = covariance[(i, i)].sqrt();
            }
            if let Some(ratio) = free.ratio {
                camera[0] = ratio * camera[1];
            }
            let first = free.first + free.parameters.len();
            let pose = match i {
                0 => Matrix6::zeros(),
                _ => covariance.fixed_view::<6, 6>(first, first).into_owned(),
            };
            Spread { camera, pose }
        })
        .collect()
}

/// The minimum downhill of `start`. The rational model often fits noise best
/// with a pole between the points; then the way down is walked again without
/// the steps to such lenses.
fn solve<E: Optics>(start: Rig<E>, problem: &Problem, max_iters: usize) -> Rig<E> {
    let found = descend(start.clone(), problem, max_iters, &[]);
    let least = problem.slopes(&start);
    if problem.rises(&found, &least) {
        return found;
    }
    descend(start, problem, max_iters, &least)
}

/// `least` is what [`Problem::rises`] asks of every step. Empty, it allows all.
fn descend<E: Optics>(
    mut rig: Rig<E>,
    problem: &Problem,
    max_iters: usize,
    least: &[Option<f64>],
) -> Rig<E> {
    let mut cost = problem.cost(&rig);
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
            equations = problem.equations(&rig);
        }
        let Some(step) = step(&equations, problem.n, lambda) else {
            lambda *= raise;
            raise *= 2.0;
            continue;
        };
        let next = problem.moved(&rig, &step);
        let next_cost = problem.cost(&next);
        let converged = step.size <= 1e-20 * cost;
        if next_cost < cost && problem.rises(&next, least) {
            let gain = (cost - next_cost) / step.predicted;
            rig = next;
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
    rig
}

struct Step {
    /// By parameter of the cameras and their poses.
    cameras: DVector<f64>,
    boards: Vec<Vector6<f64>>,
    /// Squared pixels that the step moves the parameters by, one at a time.
    size: f64,
    /// The decrease of the cost if the problem were linear.
    predicted: f64,
}

/// `V^-1 W^T` by block and `V^-1 g` of one view, for its board's block V.
type Eliminated = (Vec<[Vector6<f64>; MAX_BLOCK]>, Vector6<f64>);

/// The normal equations after elimination of the boards, in units that make
/// the diagonal one before it. Pixels, radians and coefficients of r^6 differ
/// by many orders of magnitude.
struct Reduced {
    unit: DVector<f64>,
    /// Below and on the diagonal.
    matrix: DMatrix<f64>,
    rhs: DVector<f64>,
    boards: Vec<Eliminated>,
    /// Parameters without influence on any pixel.
    idle: Vec<usize>,
}

impl Reduced {
    /// The inverse of the matrix without units. A parameter that takes part in
    /// a combination of parameters without influence on any pixel gets infinity
    /// on the diagonal and zero beside it.
    fn inverse(self) -> DMatrix<f64> {
        let n = self.unit.len();
        let mut inverse = DMatrix::<f64>::zeros(n, n);
        let mut open = vec![false; n];
        if n > 0 {
            // The units make rounding errors of about 1e-15.
            let eigen = self.matrix.symmetric_eigen();
            for (&value, vector) in eigen
                .eigenvalues
                .iter()
                .zip(eigen.eigenvectors.column_iter())
            {
                if value > 1e-12 {
                    inverse.ger(1.0 / value, &vector, &vector, 1.0);
                } else {
                    for (open, v) in open.iter_mut().zip(&vector) {
                        *open |= v.abs() > 1e-6;
                    }
                }
            }
        }
        inverse.component_mul_assign(&(&self.unit * self.unit.transpose()));
        for i in (0..n).filter(|&i| open[i] || self.idle.contains(&i)) {
            inverse.row_mut(i).fill(0.0);
            inverse.column_mut(i).fill(0.0);
            inverse[(i, i)] = f64::INFINITY;
        }
        inverse
    }
}

/// Eliminates the boards, or `None` when the damping is too small to make a
/// board's block definite.
fn reduce(views: &[View], n: usize, lambda: f64) -> Option<Reduced> {
    let mut diagonal = DVector::<f64>::zeros(n);
    for block in views.iter().flat_map(|view| &view.blocks) {
        for a in 0..block.n {
            diagonal[block.first + a] += block.cc[a][a];
        }
    }
    let unit = diagonal.map(|d| if d > 0.0 { 1.0 / d.sqrt() } else { 1.0 });
    let mut matrix = DMatrix::<f64>::from_diagonal(&DVector::repeat(n, lambda));
    let mut rhs = DVector::<f64>::zeros(n);
    let mut boards = Vec::with_capacity(views.len());
    for view in views {
        let mut pp = view.pp;
        for i in 0..6 {
            pp[(i, i)] += lambda * pp[(i, i)] + 1e-300;
        }
        let inverse = pp.cholesky()?.inverse();
        let gp = inverse * view.gp;
        let mut solved = Vec::with_capacity(view.blocks.len());
        for row in &view.blocks {
            let mut by_board = [Vector6::zeros(); MAX_BLOCK];
            for a in 0..row.n {
                let (i, w) = (row.first + a, Vector6::from(row.cp[a]));
                by_board[a] = inverse * w * unit[i];
                rhs[i] += (row.gc[a] - w.dot(&gp)) * unit[i];
                for b in 0..=a {
                    matrix[(i, row.first + b)] += row.cc[a][b] * unit[i] * unit[row.first + b];
                }
            }
            solved.push(by_board);
        }
        for (x, column) in view.blocks.iter().enumerate() {
            for b in 0..column.n {
                let j = column.first + b;
                let w = Vector6::from(column.cp[b]) * unit[j];
                for (row, solved) in view.blocks[x..].iter().zip(&solved[x..]) {
                    let from = if row.first == column.first { b } else { 0 };
                    for (a, solved) in solved.iter().enumerate().take(row.n).skip(from) {
                        matrix[(row.first + a, j)] -= w.dot(solved);
                    }
                }
            }
        }
        boards.push((solved, gp));
    }
    // A parameter without influence stays where it is.
    let idle: Vec<usize> = (0..n).filter(|&a| diagonal[a] <= 0.0).collect();
    for &a in &idle {
        matrix[(a, a)] = 1.0;
    }
    Some(Reduced {
        idle,
        unit,
        matrix,
        rhs,
        boards,
    })
}

/// The damped step, or `None` when the damping is too small to make the system
/// definite.
fn step(views: &[View], n: usize, lambda: f64) -> Option<Step> {
    let Reduced {
        unit,
        matrix,
        rhs,
        boards,
        ..
    } = reduce(views, n, lambda)?;
    let scaled = if n == 0 {
        rhs
    } else {
        // Cholesky reads the lower triangle only.
        matrix.cholesky()?.solve(&rhs)
    };
    // Each scaled camera parameter has a diagonal of one.
    let mut size = scaled.norm_squared();
    let mut along = 0.0;
    let boards: Vec<Vector6<f64>> = boards
        .iter()
        .zip(views)
        .map(|((solved, gp), view)| {
            let mut step = *gp;
            for (block, solved) in view.blocks.iter().zip(solved) {
                for a in 0..block.n {
                    let i = block.first + a;
                    step -= solved[a] * scaled[i];
                    along += block.gc[a] * unit[i] * scaled[i];
                }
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
        cameras: scaled.component_mul(&unit),
        boards,
        size,
        predicted,
    })
}
