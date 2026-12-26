//! The motion of a rig between two moments, from matches alone.

use super::{MountedCamera, Prepared, is_same_place, prepare};
use crate::Result;
use crate::essential::EssentialSolver;
use crate::robust_fit::{Problem, Sampler, UsacOptions, search};
use crate::two_view::motion_from_essential;
use crate::usac::UsacResult;
use cv_core::{Error, LensModel, Pose, skew_symmetric};
use nalgebra::{Matrix3, Point2, SMatrix, SVector, UnitQuaternion, Vector2, Vector3};

/// The motion of a rig that most of the matches agree on, with its length.
///
/// Match `i` joins the pixel `points1[i]` of the camera `cameras1[i]` before the
/// motion with the pixel `points2[i]` of the camera `cameras2[i]` after it. The
/// pose maps the frame of the rig before to that after the motion. Inliers have a
/// Sampson distance of at most `options.threshold` pixels, measured without the
/// lens distortion, and their point lies in front of both cameras or, within the
/// threshold, at infinity. The pose minimises these distances with the biweight
/// of Tukey, which leaves out the matches beyond about 4.7 standard deviations.
///
/// A sample is five matches of one pair of cameras, which give the motion up to
/// the length of its translation, and one match of another pair, which gives the
/// length: Clipp et al., *Robust 6DOF Motion Estimation for Non-Overlapping,
/// Multi-Camera Systems*, WACV 2008. So some pair of cameras needs five matches.
///
/// The length shows only where the rig turns as it moves, or where one camera
/// sees again what another saw. Without either there is an error, unless the rig
/// stands still: a motion shorter than its own standard deviation that a rotation
/// alone explains as well has a translation of zero.
///
/// # Errors
/// Fewer than seven matches, lists of different lengths, values that are not
/// finite, an index of no camera, matches that all join the same two places on
/// the rig (or one place with itself), only degenerate samples, or matches that
/// do not tell the length of the motion.
///
/// ```
/// use cv_calib3d::{MountedCamera, UsacOptions, estimate_rig_motion_usac};
/// use cv_core::{CameraIntrinsics, Distortion, Pose, project_point};
/// use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let side = Rotation3::from_axis_angle(&Vector3::y_axis(), 1.6).into_inner();
/// let rig = [(Matrix3::identity(), 0.0), (side, 0.5)].map(|(r, x)| MountedCamera {
///     intrinsics: k,
///     lens: Distortion::none(),
///     cam_from_rig: Pose::new(r, Vector3::new(x, 0.0, 0.1)),
/// });
/// let turn = Rotation3::new(Vector3::new(0.02, 0.2, 0.0)).into_inner();
/// let motion = Pose::new(turn, Vector3::new(0.1, 0.0, -0.3));
/// let (mut first, mut second, mut cameras) = (vec![], vec![], vec![]);
/// for i in 0..40 {
///     let a = i as f64;
///     let camera = rig[i % 2].cam_from_rig;
///     let seen = Point3::new(a.sin(), 0.7 * (2.0 * a).cos(), 4.0 + (3.0 * a).sin());
///     let after = camera.compose(&motion).compose(&camera.inverse());
///     first.push(project_point(&seen, &k, None, None).unwrap());
///     second.push(project_point(&seen, &k, Some(&after), None).unwrap());
///     cameras.push(i % 2);
/// }
/// let options = UsacOptions::new(1.0);
/// let fit = estimate_rig_motion_usac(&first, &second, &cameras, &cameras, &rig, &options)?;
/// assert!((fit.model.translation - motion.translation).norm() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn estimate_rig_motion_usac<L: LensModel>(
    points1: &[Point2<f64>],
    points2: &[Point2<f64>],
    cameras1: &[usize],
    cameras2: &[usize],
    cameras: &[MountedCamera<L>],
    options: &UsacOptions,
) -> Result<UsacResult<Pose>> {
    let name = "estimate_rig_motion_usac";
    let invalid = |problem: String| Err(Error::InvalidInput(format!("{name}: {problem}")));
    if points1.len() != points2.len() {
        return invalid(format!(
            "{} pixels against {}",
            points1.len(),
            points2.len()
        ));
    }
    if points1.len() < 7 {
        return invalid(format!(
            "at least 7 matches are needed, got {}",
            points1.len()
        ));
    }
    prepare(name, cameras, cameras1, points1)?;
    let cameras = prepare(name, cameras, cameras2, points2)?;
    let mut problem = MotionProblem {
        matches: Vec::with_capacity(points1.len()),
        pixels: points1,
        cameras,
        groups: Vec::new(),
        group: Vec::with_capacity(points1.len()),
        limit: options.threshold * options.threshold,
    };
    for i in 0..points1.len() {
        let pair = (cameras1[i], cameras2[i]);
        problem.push(pair, &points1[i], &points2[i]);
    }
    let places = |g: &Group| [g.pair.0, g.pair.1].map(|i| &problem.cameras[i].center);
    let [before, after] = places(&problem.groups[0]);
    if problem
        .groups
        .iter()
        .map(places)
        .all(|[from, to]| is_same_place(from, before) && is_same_place(to, after))
    {
        return invalid(
            "matches from one place on the rig to one other do not tell the length of a motion"
                .into(),
        );
    }
    if problem.groups.iter().all(|g| g.members.len() < 5) {
        return invalid("no pair of cameras has five matches".into());
    }
    let fit = search(&problem, options)?;
    let inliers: Vec<usize> = (0..fit.mask.len()).filter(|&i| fit.mask[i]).collect();
    let variance = problem.variance(&inliers, &fit.model);
    if variance.is_none_or(|v| {
        problem.is_length_open(&inliers, &fit.model, v) && !problem.may_stand(&fit.model)
    }) {
        return Err(Error::AlgorithmError(format!(
            "{name}: the matches do not tell the length of the motion"
        )));
    }
    Ok(fit)
}

/// The two rays of a match, in the frames of their cameras.
struct Match {
    first: Vector3<f64>,
    second: Vector3<f64>,
}

/// The matches between one camera before and one after the motion.
struct Group {
    pair: (usize, usize),
    members: Vec<usize>,
}

struct MotionProblem<'a, L> {
    matches: Vec<Match>,
    pixels: &'a [Point2<f64>],
    cameras: Vec<Prepared<L>>,
    groups: Vec<Group>,
    /// Index into `groups` of every match.
    group: Vec<usize>,
    /// Squared distance from which on a match is an outlier.
    limit: f64,
}

/// What a squared distance costs in a descent.
#[derive(Clone, Copy)]
enum Loss {
    Square,
    /// Constant from this squared distance on, so that a match beyond it has no
    /// influence, and less than a square before.
    Tukey(f64),
}

impl Loss {
    fn cost(self, square: f64) -> f64 {
        match self {
            Loss::Square => square,
            Loss::Tukey(end) => end / 3.0 * (1.0 - (1.0 - (square / end).min(1.0)).powi(3)),
        }
    }

    /// The derivative of the cost.
    fn weight(self, square: f64) -> f64 {
        match self {
            Loss::Square => 1.0,
            Loss::Tukey(end) => (1.0 - (square / end).min(1.0)).powi(2),
        }
    }
}

/// The rotation of a motion alone.
fn without_way(motion: &Pose) -> Pose {
    Pose::from_quat_translation(motion.rotation, Vector3::zeros())
}

/// Matches of other pairs of cameras that vote on the length of a motion.
const VOTERS: usize = 16;

/// The error of a match and its epipolar lines, each as a value for a length of
/// the motion of zero and its derivative by the length.
#[derive(Clone, Copy, Default)]
struct Lines {
    error: [f64; 2],
    /// Over the focal lengths, so that the distance is in pixels.
    first: [Vector2<f64>; 2],
    second: [Vector2<f64>; 2],
}

impl Lines {
    /// The square of the Sampson distance.
    fn squared_distance(&self, length: f64) -> f64 {
        let error = self.error[0] + self.error[1] * length;
        let first = self.first[0] + self.first[1] * length;
        let second = self.second[0] + self.second[1] * length;
        error * error / (first.norm_squared() + second.norm_squared())
    }
}

/// The essential matrix of a pair of cameras for one motion of the rig.
#[derive(Clone, Copy)]
struct Epipolar {
    essential: Matrix3<f64>,
    /// The motion from the first camera to the second.
    rotation: Matrix3<f64>,
    baseline: Vector3<f64>,
    /// 1 over the squared focal lengths.
    per_focal: [f64; 2],
}

impl Epipolar {
    /// `x2' E x1`, the epipolar lines in both images, and the norm that turns
    /// the first into the Sampson distance in pixels.
    #[inline]
    fn residual(&self, m: &Match) -> (f64, Vector3<f64>, Vector3<f64>, f64) {
        let line2 = self.essential * m.first;
        let line1 = self.essential.tr_mul(&m.second);
        let [per1, per2] = self.per_focal;
        let norm = per2 * line2.xy().norm_squared() + per1 * line1.xy().norm_squared();
        (m.second.dot(&line2), line1, line2, norm)
    }

    /// The squared error of a match in pixels, or something not below `limit`.
    ///
    /// Rays that meet behind a camera show no point. The nearest one that is
    /// possible lies at infinity, so its distance from the match counts. Without
    /// this, half of the wrong matches near their epipolar line would pass.
    #[inline]
    fn squared_error(&self, m: &Match, limit: f64) -> f64 {
        let (value, _, _, norm) = self.residual(m);
        // Two cameras in one place have no epipolar lines.
        let square = if norm == 0.0 {
            0.0
        } else {
            value * value / norm
        };
        if !(square < limit) || self.in_front(m) {
            return square;
        }
        let far = self.rotation * m.first;
        if !(far.z > 0.0) {
            return f64::INFINITY;
        }
        // Half of the squared distance for two images with the same noise.
        let away = (far.xy() / far.z - m.second.xy()).norm_squared();
        square.max(away / (self.per_focal[0] + self.per_focal[1]))
    }

    /// Whether the rays of a match meet in front of both cameras.
    fn in_front(&self, m: &Match) -> bool {
        let far = self.rotation * m.first;
        // From `baseline + z1 far = z2 second`, crossed with either ray.
        let normal = m.second.cross(&far);
        self.baseline.cross(&m.second).dot(&normal) > 0.0
            && self.baseline.cross(&far).dot(&normal) > 0.0
    }
}

impl<L: LensModel> MotionProblem<'_, L> {
    fn push(&mut self, pair: (usize, usize), pixel1: &Point2<f64>, pixel2: &Point2<f64>) {
        let i = self.matches.len();
        let ray = |camera: usize, pixel: &Point2<f64>| {
            // Without an inverse of the lens the match has no error, and so is
            // no inlier.
            match self.cameras[camera].model.try_unproject(pixel, 1.0) {
                Ok(p) => p.coords,
                Err(_) => Vector3::repeat(f64::NAN),
            }
        };
        self.matches.push(Match {
            first: ray(pair.0, pixel1),
            second: ray(pair.1, pixel2),
        });
        let known = self.groups.iter().position(|g| g.pair == pair);
        let group = known.unwrap_or_else(|| {
            self.groups.push(Group {
                pair,
                members: Vec::new(),
            });
            self.groups.len() - 1
        });
        self.groups[group].members.push(i);
        self.group.push(group);
    }

    fn epipolar(&self, motion: &Pose) -> Vec<Epipolar> {
        let of_group = |g: &Group| self.epipolar_of(g.pair, motion);
        self.groups.iter().map(of_group).collect()
    }

    fn epipolar_of(&self, pair: (usize, usize), motion: &Pose) -> Epipolar {
        let (first, second) = (&self.cameras[pair.0], &self.cameras[pair.1]);
        let rotation = motion.rotation_matrix();
        let baseline = rotation * first.center + motion.translation - second.center;
        let baseline = second.rotation * baseline;
        let rotation = second.rotation * rotation * first.rotation.transpose();
        Epipolar {
            essential: skew_symmetric(&baseline) * rotation,
            rotation,
            baseline,
            per_focal: [first.focal().powi(-2), second.focal().powi(-2)],
        }
    }

    /// The motions of the rig with this essential matrix between the cameras of
    /// `pair`, one per rotation that it allows, that put the points of the
    /// matches `five` in front of them, with the length that `voters` agree on.
    fn motions(
        &self,
        essential: &Matrix3<f64>,
        pair: (usize, usize),
        five: &[usize; 5],
        voters: &[usize],
    ) -> [Option<Pose>; 2] {
        let (first, second) = (&self.cameras[pair.0], &self.cameras[pair.1]);
        let Some(motion) = motion_from_essential(essential) else {
            return [None, None];
        };
        let pose = motion.pose();
        let (rotation, direction) = (pose.rotation_matrix(), pose.translation);
        let half_turn = 2.0 * direction * direction.transpose() - Matrix3::identity();
        let along = second.rotation.tr_mul(&direction);
        [rotation, half_turn * rotation].map(|rotation| {
            let in_rig = second.rotation.tr_mul(&(rotation * first.rotation));
            // The sign of the length decides which points are in front.
            let still = second.center - in_rig * first.center;
            let along = [along, -along].into_iter().find(|along| {
                let epipolar = self.epipolar_of(pair, &Pose::new(in_rig, still + along));
                five.iter().all(|&i| epipolar.in_front(&self.matches[i]))
            })?;
            self.with_length(&in_rig, &along, pair, voters)
        })
    }

    /// The motion with this rotation that moves the camera `pair.0` to a place
    /// in the direction `along` from the camera `pair.1`.
    ///
    /// Each of at most [`VOTERS`] matches gives a distance, a bad one where the
    /// match hardly depends on it. The best is the one with which the others
    /// agree.
    fn with_length(
        &self,
        rotation: &Matrix3<f64>,
        along: &Vector3<f64>,
        pair: (usize, usize),
        voters: &[usize],
    ) -> Option<Pose> {
        // The translation is `still + length * along`.
        let still = self.cameras[pair.1].center - rotation * self.cameras[pair.0].center;
        // The epipolar lines of a match, and so its error before the division by
        // their norm, are linear in the length.
        let mut lines = [Lines::default(); VOTERS];
        let lines = &mut lines[..voters.len().min(VOTERS)];
        for (lines, &voter) in lines.iter_mut().zip(voters) {
            let pair = self.groups[self.group[voter]].pair;
            let (from, to) = (&self.cameras[pair.0], &self.cameras[pair.1]);
            let m = &self.matches[voter];
            let ray1 = rotation * from.rotation.tr_mul(&m.first);
            let ray2 = to.rotation.tr_mul(&m.second);
            let fixed = rotation * from.center + still - to.center;
            *lines = Lines {
                error: [&fixed, along].map(|b| ray2.dot(&b.cross(&ray1))),
                first: [&fixed, along]
                    .map(|b| (from.rotation * rotation.tr_mul(&ray2.cross(b))).xy() / from.focal()),
                second: [&fixed, along].map(|b| (to.rotation * b.cross(&ray1)).xy() / to.focal()),
            };
        }
        let mut best = None;
        let mut least = f64::INFINITY;
        for voter in &*lines {
            let length = -voter.error[0] / voter.error[1];
            // A match of one place gives a length of zero.
            if !(length.is_finite() && length > 0.0) {
                continue;
            }
            // `min` returns the other operand for a NaN.
            let cost: f64 = lines
                .iter()
                .map(|l| l.squared_distance(length).min(self.limit))
                .sum();
            if cost < least {
                (best, least) = (Some(length), cost);
            }
        }
        best.map(|length| Pose::new(*rotation, still + along * length))
    }

    /// `motion` with a new length, on which matches of `inliers` agree.
    ///
    /// The cost hardly changes with the length once that is too large, so that
    /// no descent comes back from there.
    fn renew_length(&self, inliers: &[usize], motion: &Pose) -> Option<Pose> {
        let largest = |a: &usize, b: &usize| {
            let size = |g: usize| self.groups[g].members.len();
            size(*a).cmp(&size(*b)).then(b.cmp(a))
        };
        let group = (0..self.groups.len()).max_by(largest)?;
        let pair = self.groups[group].pair;
        let others = || inliers.iter().filter(|&&i| self.group[i] != group);
        let step = (others().count() / VOTERS).max(1);
        let voters: Vec<usize> = others().step_by(step).take(VOTERS).copied().collect();
        let rotation = motion.rotation_matrix();
        let from = rotation * self.cameras[pair.0].center + motion.translation;
        let along = (from - self.cameras[pair.1].center).try_normalize(0.0)?;
        self.with_length(&rotation, &along, pair, &voters)
    }

    /// The match number `k` of those that are not in `group`.
    fn outside(&self, group: usize, k: usize) -> usize {
        // Its members ascend, so the matches before the member number `i` that
        // are outside are `members[i] - i`.
        let members = &self.groups[group].members;
        let (mut before, mut end) = (0, members.len());
        while before < end {
            let i = before.midpoint(end);
            if members[i] - i <= k {
                before = i + 1;
            } else {
                end = i;
            }
        }
        k + before
    }
}

impl<L: LensModel> Problem for MotionProblem<'_, L> {
    type Model = Pose;
    const SAMPLE: usize = 6;
    /// The five of one pair. Of the many that vote on the length, one will do.
    const CLEAN: usize = 5;

    fn len(&self) -> usize {
        self.matches.len()
    }

    /// Uniform samples rarely have five matches of one pair, so only the first
    /// match is taken as it is: it says the pair. The rest seed the choice of
    /// five of that pair and of a few of others, which tell the length.
    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        let group = self.group[sample[0]];
        let Group { pair, members } = &self.groups[group];
        if members.len() < 5 {
            return;
        }
        let seed = sample.iter().fold(0u64, |h, &i| {
            (h ^ i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        });
        let mut sampler = Sampler(seed);
        let mut five = [0; 5];
        sampler.draw(members.len(), &mut five);
        let five = five.map(|i| members[i]);
        // Matches of the same pair tell the length as badly as the five do.
        let outside = self.matches.len() - members.len();
        if outside == 0 {
            return;
        }
        let mut skips = [0; VOTERS];
        let skips = &mut skips[..outside.min(VOTERS)];
        sampler.draw(outside, skips);
        let voters: Vec<usize> = skips.iter().map(|&k| self.outside(group, k)).collect();
        let first = five.map(|i| self.matches[i].first.xy().into());
        let second = five.map(|i| self.matches[i].second.xy().into());
        let finite = |p: &[f64; 2]| p.iter().all(|v| v.is_finite());
        if !(first.iter().all(finite) && second.iter().all(finite)) {
            return;
        }
        let Ok(candidates) = EssentialSolver::estimate_5point(&first, &second) else {
            return;
        };
        let mut errors = [0.0; VOTERS];
        for essential in &candidates {
            for motion in self
                .motions(essential, *pair, &five, &voters)
                .into_iter()
                .flatten()
            {
                models.push(motion);
                // Five matches in one narrow view leave a large error, also in
                // the length. Other views reduce it before the model is judged.
                errors.fill(f64::INFINITY);
                self.squared_errors(&motion, voters.iter().copied(), &mut errors);
                let near = voters.iter().zip(&errors);
                let near = near.filter(|(_, e)| **e < 4.0 * self.limit);
                let supporters: Vec<usize> =
                    five.iter().chain(near.map(|(i, _)| i)).copied().collect();
                if supporters.len() >= 8 {
                    models.extend(self.descend(&supporters, motion, 5, Loss::Square));
                }
            }
        }
    }

    fn refit(&self, inliers: &[usize], start: &Self::Model) -> Option<Self::Model> {
        let cost = |motion: &Pose| self.cost(inliers, motion, Loss::Square);
        let renewed = self.renew_length(inliers, start);
        let better = renewed.filter(|motion| cost(motion) < cost(start));
        self.descend(inliers, better.unwrap_or(*start), 15, Loss::Square)
    }

    /// Some wrong matches always lie near the epipolar line of a wrong point, and
    /// a few of them move the length far. The biweight of Tukey, with the noise
    /// that the inliers show, gives such matches less weight.
    fn polish(&self, inliers: &[usize], motion: &Self::Model) -> Option<Self::Model> {
        let variance = self.variance(inliers, motion)?;
        // 4.685 standard deviations lose 5 % of precision without wrong matches.
        let end = 4.685f64.powi(2) * variance;
        let loss = Loss::Tukey(end);
        let errors = |motion: &Pose| {
            let mut errors = vec![0.0; self.matches.len()];
            self.squared_errors(motion, 0..errors.len(), &mut errors);
            errors
        };
        let descend = |start: &Pose| {
            let errors = errors(start);
            let near = |&i: &usize| errors[i] < 4.0 * end;
            let near: Vec<usize> = (0..errors.len()).filter(near).collect();
            self.descend(&near, *start, 20, loss)
        };
        let mut best = descend(motion)?;
        // Of a short motion the samples tell little, and lead to a local minimum.
        // From no motion at all there is a way out.
        let step = (inliers.len() / 256).max(1);
        let few: Vec<usize> = inliers.iter().step_by(step).copied().collect();
        // `min` returns the other operand for a NaN.
        let cost = |motion: &Pose| {
            let limited = |e: &f64| loss.cost(e.min(end));
            errors(motion).iter().map(limited).sum::<f64>()
        };
        if let Some(short) = self.descend(&few, without_way(motion), 20, loss)
            && cost(&short) < cost(&best)
        {
            best = descend(&short)?;
        }
        // Without a turn any length agrees with the matches of a rig that stands.
        if self.is_length_open(inliers, &best, variance) && self.may_stand(&best) {
            best = without_way(&best);
        }
        Some(best)
    }

    fn squared_errors(
        &self,
        motion: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        let epipolar = self.epipolar(motion);
        for (i, e) in points.zip(out) {
            // The search looks beyond its limit for a first refit.
            *e = epipolar[self.group[i]].squared_error(&self.matches[i], 16.0 * self.limit);
        }
    }

    fn positions(&self) -> Vec<Point2<f64>> {
        self.pixels.to_vec()
    }
}

impl<L: LensModel> MotionProblem<'_, L> {
    /// The robust variance of the Sampson distances of `inliers`, or that of
    /// exact matches with rounded pixels. `None` without inliers.
    fn variance(&self, inliers: &[usize], motion: &Pose) -> Option<f64> {
        let mut errors = vec![0.0; inliers.len()];
        self.squared_errors(motion, inliers.iter().copied(), &mut errors);
        if errors.is_empty() {
            return None;
        }
        let middle = errors.len() / 2;
        let median = *errors.select_nth_unstable_by(middle, f64::total_cmp).1;
        Some((1.4826f64.powi(2) * median).max(1e-6))
    }

    /// Whether the standard deviation of the length of the translation is larger
    /// than that length, for matches whose distances have this variance.
    fn is_length_open(&self, matches: &[usize], motion: &Pose, variance: f64) -> bool {
        let Some(direction) = motion.translation.try_normalize(0.0) else {
            return false;
        };
        // The distances for a camera that turned on the spot depend on rounding.
        let epipolar = self.epipolar(motion);
        let least = 1e-6 * (self.extent() + motion.translation.norm());
        let moved = |i: &&usize| epipolar[self.group[**i]].baseline.norm() > least;
        let matches: Vec<usize> = matches.iter().filter(moved).copied().collect();
        let loss = Loss::Tukey(4.685f64.powi(2) * variance);
        let (hessian, _) = self.normal_equations(&matches, motion, loss);
        let mut along = SVector::<f64, 6>::zeros();
        along.fixed_rows_mut::<3>(3).copy_from(&direction);
        let per_variance = hessian.cholesky().map(|c| along.dot(&c.solve(&along)));
        !per_variance.is_some_and(|v| v * variance <= motion.translation.norm_squared())
    }

    /// Whether the rotation of `motion` alone explains nearly as many matches.
    fn may_stand(&self, motion: &Pose) -> bool {
        self.count(&without_way(motion)) as f64 >= 0.95 * self.count(motion) as f64
    }

    /// The size of the rig.
    fn extent(&self) -> f64 {
        let first = self.cameras[self.groups[0].pair.0].center;
        let from_first = |i: usize| (self.cameras[i].center - first).norm();
        let used = self.groups.iter().flat_map(|g| [g.pair.0, g.pair.1]);
        used.map(from_first).fold(0.0, f64::max)
    }

    /// How many matches agree with `motion`.
    fn count(&self, motion: &Pose) -> usize {
        let epipolar = self.epipolar(motion);
        let errors = self.matches.iter().zip(&self.group);
        errors
            .filter(|(m, g)| epipolar[**g].squared_error(m, self.limit) <= self.limit)
            .count()
    }

    /// What the squared Sampson distances cost.
    fn cost(&self, matches: &[usize], motion: &Pose, loss: Loss) -> f64 {
        let epipolar = self.epipolar(motion);
        let square = |&i: &usize| {
            let (value, _, _, norm) = epipolar[self.group[i]].residual(&self.matches[i]);
            loss.cost(value * value / norm)
        };
        matches.iter().map(square).sum()
    }

    /// Gauss-Newton with damping on the Sampson distances.
    fn descend(&self, matches: &[usize], start: Pose, steps: usize, loss: Loss) -> Option<Pose> {
        let mut motion = start;
        let mut least = self.cost(matches, &motion, loss);
        let mut damping = 1e-6;
        let (mut hessian, mut gradient) = self.normal_equations(matches, &motion, loss);
        for _ in 0..steps {
            let mut damped = hessian;
            for i in 0..6 {
                damped[(i, i)] *= 1.0 + damping;
            }
            let delta = damped.cholesky()?.solve(&-gradient);
            let turn = UnitQuaternion::new(delta.fixed_rows::<3>(0).into_owned());
            let next = Pose::from_quat_translation(
                UnitQuaternion::new_normalize((turn * motion.rotation).into_inner()),
                motion.translation + delta.fixed_rows::<3>(3),
            );
            let next_cost = self.cost(matches, &next, loss);
            if next_cost < least {
                let gain = least - next_cost;
                (motion, least) = (next, next_cost);
                if gain <= 1e-12 * least {
                    break;
                }
                damping = (damping * 0.1).max(1e-12);
                (hessian, gradient) = self.normal_equations(matches, &motion, loss);
            } else if damping > 1.0 || -gradient.dot(&delta) <= 1e-12 * least {
                break;
            } else {
                damping *= 100.0;
            }
        }
        Some(motion)
    }

    /// Derivatives of the essential matrix of a pair of cameras, by a turn after the
    /// motion and by the translation.
    fn essential_by_motion(&self, pair: (usize, usize), motion: &Pose) -> [Matrix3<f64>; 6] {
        let (first, second) = (&self.cameras[pair.0], &self.cameras[pair.1]);
        let rotation = motion.rotation_matrix();
        let arm = rotation * first.center;
        let baseline = arm + motion.translation - second.center;
        // The matrix is `second.rotation [baseline]x turned`.
        let turned = rotation * first.rotation.transpose();
        let by_shift = |v: &Vector3<f64>| second.rotation * v.cross_matrix() * turned;
        let across = second.rotation * baseline.cross_matrix();
        std::array::from_fn(|k| {
            let axis = Vector3::ith(k % 3, 1.0);
            if k < 3 {
                by_shift(&axis.cross(&arm)) + across * axis.cross_matrix() * turned
            } else {
                by_shift(&axis)
            }
        })
    }

    /// Of half the cost of the Sampson distances, by a turn after the motion and by
    /// the translation.
    fn normal_equations(
        &self,
        matches: &[usize],
        motion: &Pose,
        loss: Loss,
    ) -> (SMatrix<f64, 6, 6>, SVector<f64, 6>) {
        let epipolar = self.epipolar(motion);
        let mut by_motion = vec![None; self.groups.len()];
        let mut hessian = SMatrix::<f64, 6, 6>::zeros();
        let mut gradient = SVector::<f64, 6>::zeros();
        for &i in matches {
            let group = self.group[i];
            let m = &self.matches[i];
            let (value, line1, line2, norm) = epipolar[group].residual(m);
            if !(norm > 0.0) {
                continue;
            }
            let weight = loss.weight(value * value / norm);
            if weight == 0.0 {
                continue;
            }
            let per = 1.0 / norm.sqrt();
            let r = value * per;
            // By the essential matrix the distance changes as
            // `ahead' dE m.first - m.second' dE aside`.
            let [per1, per2] = epipolar[group].per_focal.map(|p| p * r * per);
            let ahead = (m.second - Vector3::new(line2.x, line2.y, 0.0) * per2) * per;
            let aside = Vector3::new(line1.x, line1.y, 0.0) * (per1 * per);
            let by_essential = ahead * m.first.transpose() - m.second * aside.transpose();
            let pair = self.groups[group].pair;
            let by_motion =
                by_motion[group].get_or_insert_with(|| self.essential_by_motion(pair, motion));
            let j = SVector::<f64, 6>::from_fn(|k, _| by_essential.dot(&by_motion[k]));
            // The upper triangle, by columns.
            for column in 0..6 {
                let scaled = weight * j[column];
                for row in 0..=column {
                    hessian[(row, column)] += scaled * j[row];
                }
                gradient[column] += scaled * r;
            }
        }
        hessian.fill_lower_triangle_with_upper_triangle();
        (hessian, gradient)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::{CameraIntrinsics, Distortion, project_point};
    use nalgebra::{Point3, Rotation3};

    /// The gradient against differences of the cost, and the zero that the cost
    /// has for exact matches.
    #[test]
    fn the_gradient_is_the_slope_of_the_cost() {
        let rig: Vec<_> = [0.0, 0.5, 1.1]
            .into_iter()
            .map(|a| MountedCamera {
                intrinsics: CameraIntrinsics::new(500.0 + 100.0 * a, 520.0, 320.0, 240.0, 640, 480),
                lens: Distortion::none(),
                cam_from_rig: Pose::new(
                    Rotation3::new(Vector3::new(0.1, a, -0.2 * a)).into_inner(),
                    Vector3::new(0.3 - a, 0.1, 0.4 * a),
                ),
            })
            .collect();
        let turn = Rotation3::new(Vector3::new(0.03, -0.2, 0.05)).into_inner();
        let truth = Pose::new(turn, Vector3::new(0.4, -0.1, 0.6));
        let mut problem = MotionProblem {
            matches: vec![],
            pixels: &[],
            cameras: rig.iter().map(Prepared::new).collect(),
            groups: vec![],
            group: vec![],
            limit: 1.0,
        };
        for i in 0..30 {
            let a = f64::from(i);
            let (from, to) = (&rig[i as usize % 3], &rig[i as usize / 3 % 3]);
            let seen = Point3::new(a.sin(), (2.0 * a).cos(), 6.0 + (3.0 * a).sin());
            let after = to.cam_from_rig.compose(&truth);
            let after = after.compose(&from.cam_from_rig.inverse());
            let first = project_point(&seen, &from.intrinsics, None, None).unwrap();
            let second = project_point(&seen, &to.intrinsics, Some(&after), None).unwrap();
            problem.push((i as usize % 3, i as usize / 3 % 3), &first, &second);
        }
        assert_eq!(problem.groups.len(), 9);
        let all: Vec<usize> = (0..30).collect();
        assert!(problem.cost(&all, &truth, Loss::Square) < 1e-20);

        let moved_by = |motion: &Pose, d: &SVector<f64, 6>| {
            Pose::from_quat_translation(
                UnitQuaternion::new(Vector3::new(d[0], d[1], d[2])) * motion.rotation,
                motion.translation + Vector3::new(d[3], d[4], d[5]),
            )
        };
        // Some pixels away from the truth.
        let motion = moved_by(
            &truth,
            &SVector::from([4e-3, -3e-3, 5e-3, 0.05, 0.02, -0.03]),
        );
        for loss in [Loss::Square, Loss::Tukey(20.0)] {
            let (_, gradient) = problem.normal_equations(&all, &motion, loss);
            for k in 0..6 {
                let h = SVector::<f64, 6>::ith(k, 1e-6);
                let cost = |d| problem.cost(&all, &moved_by(&motion, d), loss);
                let slope = 0.5 * (cost(&h) - cost(&-h)) / 2e-6;
                let error = (gradient[k] - slope).abs();
                assert!(error < 1e-6 * gradient.norm(), "{k}: {slope} {error}");
            }
        }
    }
}
