//! Placing a view by the pairs it forms with registered views.
//!
//! Two views determine their relative rotation and the direction between them, however
//! few landmarks the new view shares with the map. Only the distance is missing. That is
//! one number, and every landmark the view does see, and every match with a third view,
//! gives an estimate of it. So a handful of right correspondences among many wrong ones
//! is enough where PnP, which needs three at a time and trusts nothing else, fails.

use cv_core::Pose;
use nalgebra::{Matrix3, Point3, SMatrix, SVector, UnitQuaternion, Vector2, Vector3};

/// A registered view and what it shares with the view to place. All image points are in
/// normalised coordinates.
pub(super) struct Partner {
    pub view: usize,
    /// Descriptor distance up to which a match with this view is taken for right.
    pub furthest: f32,
    /// World-to-camera pose.
    pub pose: Pose,
    /// Poses that the view to place can have in the frame of this one according to their
    /// pair, with a translation of length 1.
    pub relative: Vec<Pose>,
    /// Matched points, `(in the view to place, in this view)`.
    pub matches: Vec<(Vector2<f64>, Vector2<f64>)>,
}

/// A landmark and where the view to place may see it, in normalised coordinates.
pub(super) type Sighting = (Point3<f64>, Vector2<f64>);

/// Largest errors, in normalised coordinates.
#[derive(Clone, Copy)]
pub(super) struct Limits {
    /// Of the projection of a landmark.
    pub projection: f64,
    /// Of the Sampson distance of a match.
    pub epipolar: f64,
}

impl Limits {
    pub(super) fn times(self, factor: f64) -> Self {
        Self {
            projection: self.projection * factor,
            epipolar: self.epipolar * factor,
        }
    }
}

/// How many matches and sightings agree with a pose.
#[derive(Clone, Copy)]
pub(super) struct Agreement {
    pub matches: usize,
    pub sightings: usize,
}

impl Agreement {
    pub(super) fn total(self) -> usize {
        self.matches + self.sightings
    }
}

/// A pose from [`place_on_line`].
pub(super) struct PairPlacement {
    pub pose: Pose,
    /// How many more correspondences agree with the distance than with any other that
    /// differs from it by more than [`DISTANCE_SLACK`].
    pub margin: usize,
}

/// Distances that differ by less than this factor are one and the same answer.
const DISTANCE_SLACK: f64 = 1.3;

/// Most distances that are tried along one direction.
const MAX_DISTANCES: usize = 200;

/// The poses a view can have if only its distance from a registered view is missing.
pub(super) struct Line {
    /// The pose at distance 0.
    start: Pose,
    direction: Vector3<f64>,
}

impl Line {
    /// One for each motion the pair allows.
    pub(super) fn all(partner: &Partner) -> impl Iterator<Item = Self> + '_ {
        let of = |relative| Self::scaled(&partner.pose, relative);
        partner.relative.iter().map(of)
    }

    /// The view that lies at `relative` in the frame of a view at `pose`, if a length in
    /// that frame may be `distance` times as long in the map of `pose`.
    pub(super) fn scaled(pose: &Pose, relative: &Pose) -> Self {
        Self {
            start: Pose::from_quat_translation(
                relative.rotation * pose.rotation,
                relative.rotation * pose.translation,
            ),
            direction: relative.translation,
        }
    }

    pub(super) fn at(&self, distance: f64) -> Pose {
        let translation = self.start.translation + self.direction * distance;
        Pose::from_quat_translation(self.start.rotation, translation)
    }

    /// The image line on which a landmark lies, as `l . x = 0` in normalised coordinates.
    pub(super) fn image_of(&self, point: &Point3<f64>) -> Vector3<f64> {
        let p = self.start.rotation * point.coords + self.start.translation;
        p.cross(&self.direction)
    }

    /// The distance at which a landmark comes closest to where it is seen. It is positive
    /// and puts the landmark in front of the camera, or there is none.
    pub(super) fn distance_to(&self, (point, seen): &Sighting) -> Option<f64> {
        let p = self.start.rotation * point.coords + self.start.translation;
        let ray = seen.push(1.0);
        let along = ray.cross(&self.direction);
        let distance = -ray.cross(&p).dot(&along) / along.norm_squared();
        (distance.is_finite() && distance > 0.0 && p.z + distance * self.direction.z > 1e-9)
            .then_some(distance)
    }
}

/// Find the pose of a view on a `line` that its pair with `partners[own]` leaves.
///
/// Every sighting and every match with another partner proposes a distance. The one that
/// most of them agree with is taken, and the pose then fitted to all that do.
pub(super) fn place_on_line(
    partners: &[Partner],
    own: usize,
    line: &Line,
    sightings: &[Sighting],
    limits: Limits,
) -> Option<PairPlacement> {
    let support =
        |distance: f64| agreement(&line.at(distance), partners, sightings, limits).total();

    let mut distances: Vec<f64> = sightings
        .iter()
        .filter_map(|s| line.distance_to(s))
        .collect();
    for (_, other) in partners.iter().enumerate().filter(|&(i, _)| i != own) {
        let between = Between::new(&line.start, &other.pose);
        distances.extend(other.matches.iter().filter_map(|(here, there)| {
            let normal = (between.r * there.push(1.0)).cross(&here.push(1.0));
            let distance = -normal.dot(&between.t) / normal.dot(&line.direction);
            (distance.is_finite() && distance > 0.0).then_some(distance)
        }));
    }
    distances.sort_by(f64::total_cmp);
    let step = distances.len().div_ceil(MAX_DISTANCES).max(1);
    let counts: Vec<(f64, usize)> = distances
        .iter()
        .step_by(step)
        .map(|&distance| (distance, support(distance)))
        .collect();
    let &(distance, most) = counts.iter().max_by_key(|&&(_, count)| count)?;
    // What agrees with any distance says nothing about it.
    let elsewhere = counts
        .iter()
        .filter(|&&(d, _)| (d / distance).max(distance / d) > DISTANCE_SLACK)
        .map(|&(_, count)| count)
        .chain([support(distance / 2.0), support(distance * 2.0)])
        .max()
        .unwrap_or(0);

    Some(PairPlacement {
        pose: fit(line.at(distance), partners, sightings, limits),
        margin: most.saturating_sub(elsewhere),
    })
}

/// Count what agrees with `pose` as the pose of the view.
pub(super) fn agreement(
    pose: &Pose,
    partners: &[Partner],
    sightings: &[Sighting],
    limits: Limits,
) -> Agreement {
    let matches = partners
        .iter()
        .map(|partner| {
            let between = Between::new(pose, &partner.pose);
            let agrees = |m: &&Match| between.agrees(m, limits.epipolar);
            partner.matches.iter().filter(agrees).count()
        })
        .sum();
    let sightings = sightings
        .iter()
        .filter(|s| sighting_error(pose, s).is_some_and(|e| e.norm() <= limits.projection))
        .count();
    Agreement { matches, sightings }
}

/// Fit a pose to the correspondences that agree with it, over all six degrees of
/// freedom.
///
/// Errors count in units of their limits, and those beyond them as if they were at them.
pub(super) fn fit(
    start: Pose,
    partners: &[Partner],
    sightings: &[Sighting],
    limits: Limits,
) -> Pose {
    let mut best = start;
    let mut normal = Normal::of(&best, partners, sightings, limits);
    let mut damping = 1e-4;
    for _ in 0..15 {
        let mut damped = normal.jtj;
        for i in 0..6 {
            damped[(i, i)] = damped[(i, i)] * (1.0 + damping) + 1e-12;
        }
        let Some(step) = damped.cholesky().map(|c| c.solve(&-normal.jtr)) else {
            break;
        };
        let turn = UnitQuaternion::from_scaled_axis(Vector3::new(step[0], step[1], step[2]));
        let shift = Vector3::new(step[3], step[4], step[5]);
        let candidate =
            Pose::from_quat_translation(turn * best.rotation, turn * best.translation + shift);
        let there = Normal::of(&candidate, partners, sightings, limits);
        if there.cost < normal.cost {
            let done = normal.cost - there.cost < 1e-6 * normal.cost;
            best = candidate;
            normal = there;
            damping = (damping * 0.1).max(1e-9);
            if done {
                break;
            }
        } else {
            damping *= 10.0;
        }
    }
    best
}

/// Normal equations of [`fit`] in a small turn and shift of the camera.
struct Normal {
    jtj: SMatrix<f64, 6, 6>,
    jtr: SVector<f64, 6>,
    cost: f64,
}

impl Normal {
    fn of(pose: &Pose, partners: &[Partner], sightings: &[Sighting], limits: Limits) -> Self {
        let mut normal = Self {
            jtj: SMatrix::zeros(),
            jtr: SVector::zeros(),
            cost: 0.0,
        };
        for sighting in sightings {
            let error = sighting_error(pose, sighting).map(|e| e / limits.projection);
            let Some(error) = error.filter(|e| e.norm_squared() <= 1.0) else {
                normal.cost += 1.0;
                continue;
            };
            normal.cost += error.norm_squared();
            let p = pose.rotation * sighting.0.coords + pose.translation;
            for (axis, error) in [error.x, error.y].into_iter().enumerate() {
                let mut to_point = Vector3::zeros();
                to_point[axis] = 1.0 / p.z;
                to_point.z = -p[axis] / (p.z * p.z);
                normal.add(
                    error,
                    to_point / limits.projection,
                    p.cross(&to_point) / limits.projection,
                );
            }
        }
        for partner in partners {
            let between = Between::new(pose, &partner.pose);
            for m in &partner.matches {
                if !between.agrees(m, limits.epipolar) {
                    normal.cost += (limits.epipolar / limits.projection).powi(2);
                    continue;
                }
                let (value, gradient) = between.epipolar(m);
                let scale = 1.0 / (gradient * limits.projection);
                let here = m.0.push(1.0);
                let there = between.r * m.1.push(1.0);
                let error = value * scale;
                normal.cost += error * error;
                let to_turn = between.t.cross(&there).cross(&here);
                normal.add(error, there.cross(&here) * scale, to_turn * scale);
            }
        }
        normal
    }

    fn add(&mut self, error: f64, to_shift: Vector3<f64>, to_turn: Vector3<f64>) {
        let j = SVector::<f64, 6>::new(
            to_turn.x, to_turn.y, to_turn.z, to_shift.x, to_shift.y, to_shift.z,
        );
        self.jtj += j * j.transpose();
        self.jtr += j * error;
    }
}

type Match = (Vector2<f64>, Vector2<f64>);

/// The view to place seen from a partner: `x = r x_partner + t`.
struct Between {
    r: Matrix3<f64>,
    t: Vector3<f64>,
}

impl Between {
    fn new(view: &Pose, partner: &Pose) -> Self {
        let relative = view.compose(&partner.inverse());
        Self {
            r: relative.rotation_matrix(),
            t: relative.translation,
        }
    }

    /// The epipolar constraint of a match and the length of its gradient in the images;
    /// their ratio is the Sampson distance.
    fn epipolar(&self, (here, there): &Match) -> (f64, f64) {
        let line = self.t.cross(&(self.r * there.push(1.0)));
        let back = self.r.tr_mul(&here.push(1.0).cross(&self.t));
        let gradient = line.xy().norm_squared() + back.xy().norm_squared();
        (here.push(1.0).dot(&line), gradient.sqrt())
    }

    /// Whether a match lies within `limit` of its epipolar line and its point in front of
    /// both views, or too far away to tell.
    fn agrees(&self, m: &Match, limit: f64) -> bool {
        let (value, gradient) = self.epipolar(m);
        if value.abs() > limit * gradient || gradient <= 1e-12 {
            return false;
        }
        let here = m.0.push(1.0);
        let there = self.r * m.1.push(1.0);
        let normal = here.cross(&there);
        // One milliradian of parallax is the size of the noise.
        normal.norm_squared() < 1e-6 * here.norm_squared() * there.norm_squared()
            || (-here.cross(&self.t).dot(&normal) > 0.0 && self.t.cross(&there).dot(&normal) > 0.0)
    }
}

/// From where the landmark is seen to where `pose` projects it, or `None` if it lies
/// behind the camera.
fn sighting_error(pose: &Pose, (point, seen): &Sighting) -> Option<Vector2<f64>> {
    let p = pose.rotation * point.coords + pose.translation;
    (p.z > 1e-9).then(|| p.xy() / p.z - seen)
}
