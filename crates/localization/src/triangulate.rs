//! Landmarks from images whose poses are known.

use crate::database::{Database, DatabaseImage, Landmark};
use cv_calib3d::{Triangulator, triangulate_points};
use cv_core::{CameraIntrinsics, Descriptors, KeyPoint, Pose};
use cv_features::matcher::{DescriptorKind, MatchType};
use cv_features::retrieval::Vocabulary;
use nalgebra::{Matrix3, Matrix3x4, Point2, Point3, Vector3};
use rayon::prelude::*;

/// An image with a known pose, and its features.
#[derive(Debug, Clone)]
pub struct PosedView {
    /// World-to-camera pose (`x_cam = R * X_world + t`).
    pub pose: Pose,
    /// The descriptors, each with its keypoint in a pinhole image: correct them for the
    /// lens first, with [`cv_calib3d::undistort_features`].
    pub descriptors: Descriptors,
}

/// How [`Triangulation::new`] finds landmarks.
#[derive(Debug, Clone, Copy)]
pub struct TriangulationConfig {
    /// Every view is compared with this many others: the nearest that look in a similar
    /// direction.
    pub neighbors: usize,
    /// A match is taken if its descriptor distance is less than this share of that of
    /// the next best keypoint on the same epipolar line.
    pub ratio: f32,
    /// Largest distance of an observation from its landmark, in pixels. It also bounds
    /// the distance of a match from the epipolar line.
    pub reprojection_threshold: f64,
    /// Smallest angle between two rays to a landmark, in degrees. Below it the depth is
    /// little more than a guess.
    pub min_parallax_deg: f64,
}

impl Default for TriangulationConfig {
    fn default() -> Self {
        Self {
            neighbors: 30,
            ratio: 0.8,
            reprojection_threshold: 3.0,
            min_parallax_deg: 1.5,
        }
    }
}

/// Landmarks, and which keypoints see them.
#[derive(Debug, Clone, Default)]
pub struct Triangulation {
    /// The landmarks, with the descriptors of all their observations.
    pub landmarks: Vec<Landmark>,
    /// For each landmark the `(view, keypoint)` pairs that see it, two or more.
    pub observations: Vec<Vec<(usize, usize)>>,
    /// Tracks of matches in at least two views.
    pub tracks: usize,
    /// Those that gave no landmark.
    pub rejected: usize,
}

impl Triangulation {
    /// Match views with known poses along their epipolar lines and triangulate the
    /// matches.
    ///
    /// The result does not depend on the number of threads. Views without a finite pose
    /// or without descriptors take no part.
    ///
    /// ```
    /// use cv_core::{CameraIntrinsics, Descriptor, Descriptors, KeyPoint, Pose};
    /// use cv_localization::{PosedView, Triangulation, TriangulationConfig};
    /// use nalgebra::{Matrix3, Point3, Vector3};
    ///
    /// // Two cameras, half a metre apart, see one point 4 m away.
    /// let camera = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    /// let views = [0.0, -0.5].map(|x| {
    ///     let place = camera.project(&Point3::new(1.0 + x, 0.2, 4.0));
    ///     let seen = Descriptor::new(vec![7; 32], KeyPoint::new(place.x, place.y));
    ///     PosedView {
    ///         pose: Pose::new(Matrix3::identity(), Vector3::new(x, 0.0, 0.0)),
    ///         descriptors: Descriptors { descriptors: vec![seen] },
    ///     }
    /// });
    /// let map = Triangulation::new(&views, &camera, &TriangulationConfig::default());
    /// let found = map.landmarks[0].position;
    /// assert!((found - Point3::new(1.0, 0.2, 4.0)).norm() < 1e-9);
    /// assert_eq!(map.observations[0], [(0, 0), (1, 0)]);
    /// ```
    pub fn new(
        views: &[PosedView],
        intrinsics: &CameraIntrinsics,
        config: &TriangulationConfig,
    ) -> Self {
        let cameras: Vec<Camera> = views
            .iter()
            .map(|view| Camera::new(&view.pose, intrinsics))
            .collect();
        let points: Vec<Vec<Point2<f64>>> = views
            .iter()
            .map(|view| view.descriptors.iter().map(|d| d.keypoint.pt()).collect())
            .collect();
        let pairs = neighbor_pairs(&cameras, config.neighbors);
        let links: Vec<Vec<Link>> = pairs
            .par_iter()
            .map(|&(a, b)| match_along_epipolar_lines((a, b), views, &cameras, &points, config))
            .collect();
        let tracks = tracks(&points, &pairs, &links);
        let solved: Vec<Option<(Point3<f64>, Vec<Observation>)>> = tracks
            .par_iter()
            .map(|track| triangulate_track(track, &cameras, &points, config))
            .collect();

        let mut out = Self {
            tracks: tracks.len(),
            ..Self::default()
        };
        for (position, seen) in solved.into_iter().flatten() {
            let descriptor = |&(view, keypoint): &Observation| {
                views[view].descriptors.descriptors[keypoint].clone()
            };
            out.landmarks.push(Landmark {
                position,
                descriptors: seen.iter().map(descriptor).collect(),
            });
            out.observations.push(seen);
        }
        out.rejected = out.tracks - out.landmarks.len();
        out
    }

    /// A built [`Database`] of `views`, with their indices as image ids. They have to be the
    /// views that the landmarks were made from; observations of others are left out.
    pub fn into_database(self, views: Vec<PosedView>, vocabulary: Option<Vocabulary>) -> Database {
        let mut of_keypoint: Vec<Vec<Option<usize>>> = views
            .iter()
            .map(|view| vec![None; view.descriptors.len()])
            .collect();
        for (landmark, seen) in self.observations.iter().enumerate() {
            for &(view, keypoint) in seen {
                if let Some(slot) = of_keypoint.get_mut(view).and_then(|v| v.get_mut(keypoint)) {
                    *slot = Some(landmark);
                }
            }
        }
        let mut database = Database::new(vocabulary);
        for landmark in self.landmarks {
            database.add_landmark(landmark);
        }
        for ((id, view), landmarks) in views.into_iter().enumerate().zip(of_keypoint) {
            let keypoints: Vec<KeyPoint> = view.descriptors.iter().map(|d| d.keypoint).collect();
            database.add_image(DatabaseImage {
                id,
                pose: Some(view.pose),
                keypoints,
                descriptors: view.descriptors,
                landmarks,
            });
        }
        database.build();
        database
    }
}

/// A view with a known pose.
struct Camera {
    /// `K [R | t]`.
    projection: Matrix3x4<f64>,
    centre: Vector3<f64>,
    /// Viewing direction in the world.
    axis: Vector3<f64>,
    finite: bool,
}

impl Camera {
    fn new(pose: &Pose, intrinsics: &CameraIntrinsics) -> Self {
        let rotation = pose.rotation_matrix();
        let mut extrinsics = Matrix3x4::zeros();
        extrinsics.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation);
        extrinsics.set_column(3, &pose.translation);
        let projection = intrinsics.matrix() * extrinsics;
        Self {
            centre: -rotation.transpose() * pose.translation,
            axis: rotation.row(2).transpose(),
            finite: projection.iter().all(|v| v.is_finite()),
            projection,
        }
    }

    /// Distance in pixels between `pixel` and where the camera sees `point`.
    fn error(&self, point: &Vector3<f64>, pixel: &Point2<f64>) -> f64 {
        let seen = self.projection * point.push(1.0);
        // `K` leaves the depth as it is.
        if seen.z <= 1e-6 {
            return f64::INFINITY;
        }
        (Point2::new(seen.x / seen.z, seen.y / seen.z) - pixel).norm()
    }
}

/// Views that look more than this apart are not compared, in degrees. Descriptors change
/// too much, and little of what one of them sees is in the other.
const MAX_VIEW_ANGLE_DEG: f64 = 75.0;

/// The pairs `(a, b)` with `a < b` in which one view is among the `count` nearest of the
/// other that look in a similar direction, in ascending order.
fn neighbor_pairs(cameras: &[Camera], count: usize) -> Vec<(usize, usize)> {
    let least = MAX_VIEW_ANGLE_DEG.to_radians().cos();
    let mut pairs: Vec<(usize, usize)> = (0..cameras.len())
        .into_par_iter()
        .flat_map_iter(|a| {
            let from = &cameras[a];
            let mut near: Vec<(f64, usize)> = cameras
                .iter()
                .enumerate()
                .filter(|&(b, to)| {
                    b != a && from.finite && to.finite && from.axis.dot(&to.axis) >= least
                })
                .map(|(b, to)| ((from.centre - to.centre).norm(), b))
                .collect();
            near.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            near.truncate(count);
            near.into_iter().map(move |(_, b)| (a.min(b), a.max(b)))
        })
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// `F` with `x_b^T F x_a = 0` for the pixels of a common point, or `None` if both views are
/// from the same place.
fn fundamental(a: &Camera, b: &Camera) -> Option<Matrix3<f64>> {
    // The epipole of `a` in `b`, and the ray of a pixel of `a` seen by `b`.
    let m_a = a.projection.fixed_view::<3, 3>(0, 0).into_owned();
    let m_b = b.projection.fixed_view::<3, 3>(0, 0).into_owned();
    let (turned, shift) = (m_b * a.centre, b.projection.column(3));
    let epipole = turned + shift;
    // The rest of two equal vectors is rounding, and its direction means nothing.
    if epipole.norm() <= 1e-12 * (turned.norm() + shift.norm()) {
        return None;
    }
    let f = epipole.cross_matrix() * m_b * m_a.try_inverse()?;
    let norm = f.norm();
    (norm.is_finite() && norm > 0.0).then(|| f / norm)
}

/// A view and one of its keypoints.
type Observation = (usize, usize);

/// A match between two views: a keypoint of each, and the distance of their descriptors.
struct Link {
    a: usize,
    b: usize,
    distance: f32,
}

/// Keypoints closer to each other than this, in pixels, are taken for the same corner:
/// ORB finds one on several levels of its pyramid.
const SAME_CORNER_PX: f64 = 4.0;

/// The matches between two views: the best in both directions among the keypoints near the
/// epipolar line, with a ratio test there.
fn match_along_epipolar_lines(
    (a, b): (usize, usize),
    views: &[PosedView],
    cameras: &[Camera],
    points: &[Vec<Point2<f64>>],
    config: &TriangulationConfig,
) -> Vec<Link> {
    let kind = DescriptorKind::of(&views[a].descriptors).match_type();
    let Some(f) = fundamental(&cameras[a], &cameras[b]) else {
        return Vec::new();
    };
    let forward = best_on_line(&f, (a, b), views, points, &kind, config);
    let backward = best_on_line(&f.transpose(), (b, a), views, points, &kind, config);
    forward
        .iter()
        .enumerate()
        .filter_map(|(a, found)| found.map(|(b, distance)| Link { a, b, distance }))
        .filter(|link| backward[link.b].is_some_and(|(a, _)| a == link.a))
        .collect()
}

/// For each keypoint of view `a` its match among those of `b` near its epipolar line, and
/// the distance of the descriptors.
fn best_on_line(
    f: &Matrix3<f64>,
    (a, b): (usize, usize),
    views: &[PosedView],
    points: &[Vec<Point2<f64>>],
    kind: &MatchType,
    config: &TriangulationConfig,
) -> Vec<Option<(usize, f32)>> {
    let (from, to) = (
        &views[a].descriptors.descriptors,
        &views[b].descriptors.descriptors,
    );
    let mut near: Vec<(f32, usize)> = Vec::new();
    points[a]
        .iter()
        .zip(from)
        .map(|(p, descriptor)| {
            let line = f * Vector3::new(p.x, p.y, 1.0);
            let width = config.reprojection_threshold * line.x.hypot(line.y);
            near.clear();
            for (j, q) in points[b].iter().enumerate() {
                if (line.x * q.x + line.y * q.y + line.z).abs() <= width {
                    near.push((kind.distance(descriptor, &to[j]), j));
                }
            }
            let &(distance, best) = near
                .iter()
                .min_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)))?;
            let at = points[b][best];
            let next = near
                .iter()
                .filter(|&&(_, j)| (points[b][j] - at).norm() > SAME_CORNER_PX)
                .map(|&(d, _)| d)
                .fold(f32::INFINITY, f32::min);
            (distance < config.ratio * next && distance <= farthest(kind, descriptor.data.len()))
                .then_some((best, distance))
        })
        .collect()
}

/// The largest descriptor distance of a match, where the epipolar line may hold no other
/// keypoint to compare with.
fn farthest(kind: &MatchType, bytes: usize) -> f32 {
    match kind {
        MatchType::BruteForceL2 => 300.0,
        _ => (bytes * 2) as f32,
    }
}

/// The keypoints that matches link, for each group with two views or more: `(view,
/// keypoint)` in ascending order, and the groups in the order of their first keypoint.
///
/// The closest descriptors are linked first. A link that would give a group two different
/// keypoints of one view is left out: one of its matches must be wrong, and without this rule
/// a few wrong ones chain most of the map into one group.
fn tracks(
    points: &[Vec<Point2<f64>>],
    pairs: &[(usize, usize)],
    links: &[Vec<Link>],
) -> Vec<Vec<Observation>> {
    let mut sorted: Vec<(f32, Observation, Observation)> = pairs
        .iter()
        .zip(links)
        .flat_map(|(&(a, b), links)| links.iter().map(move |l| (l.distance, (a, l.a), (b, l.b))))
        .collect();
    sorted.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));

    // The group of each keypoint, and the keypoints of each group in ascending order.
    let mut group: Vec<Vec<usize>> = points.iter().map(|p| vec![usize::MAX; p.len()]).collect();
    let mut members: Vec<Vec<Observation>> = Vec::new();
    for (_, a, b) in sorted {
        for (view, keypoint) in [a, b] {
            if group[view][keypoint] == usize::MAX {
                group[view][keypoint] = members.len();
                members.push(vec![(view, keypoint)]);
            }
        }
        let (x, y) = (group[a.0][a.1], group[b.0][b.1]);
        if x == y || !compatible(&members[x], &members[y], points) {
            continue;
        }
        let (into, from) = if members[x].len() >= members[y].len() {
            (x, y)
        } else {
            (y, x)
        };
        let moved = std::mem::take(&mut members[from]);
        for &(view, keypoint) in &moved {
            group[view][keypoint] = into;
        }
        members[into].extend(moved);
        members[into].sort_unstable();
    }
    members.retain(|m| m.first().map(|o| o.0) != m.last().map(|o| o.0));
    members.sort_unstable_by_key(|m| m[0]);
    members
}

/// Whether two groups have no view in which they see different corners.
fn compatible(a: &[Observation], b: &[Observation], points: &[Vec<Point2<f64>>]) -> bool {
    let (few, many) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    few.iter().all(|&(view, keypoint)| {
        let start = many.partition_point(|o| o.0 < view);
        many[start..]
            .iter()
            .take_while(|o| o.0 == view)
            .all(|o| (points[view][o.1] - points[view][keypoint]).norm() <= SAME_CORNER_PX)
    })
}

/// Pairs of observations that a landmark is triangulated from, those with the widest
/// angle first.
const MAX_HYPOTHESES: usize = 12;

/// How many of these pairs may share an observation. The ray of a wrong match is far from
/// all others, so without this bound it is in every one of the widest pairs.
const MAX_SHARED: usize = 3;

/// The point that most of a track agrees on, and the observations that do, one per view.
fn triangulate_track(
    track: &[Observation],
    cameras: &[Camera],
    points: &[Vec<Point2<f64>>],
    config: &TriangulationConfig,
) -> Option<(Point3<f64>, Vec<Observation>)> {
    let limit = config.reprojection_threshold;
    let error = |point: &Vector3<f64>, &(view, keypoint): &(usize, usize)| {
        cameras[view].error(point, &points[view][keypoint])
    };
    // Rays of the observations, to find the pairs that fix the depth best.
    let rays: Vec<Vector3<f64>> = track
        .iter()
        .map(|&(view, keypoint)| {
            let p = points[view][keypoint];
            let to_world = cameras[view]
                .projection
                .fixed_view::<3, 3>(0, 0)
                .try_inverse();
            to_world.map_or(Vector3::zeros(), |m| {
                (m * Vector3::new(p.x, p.y, 1.0)).normalize()
            })
        })
        .collect();
    let mut pairs: Vec<(f64, usize, usize)> = (1..track.len())
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .filter(|&(i, j)| track[i].0 != track[j].0)
        .map(|(i, j)| (rays[i].dot(&rays[j]), i, j))
        .collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));

    let mut uses = vec![0; track.len()];
    pairs.retain(|&(_, i, j)| {
        let free = uses[i] < MAX_SHARED && uses[j] < MAX_SHARED;
        if free {
            uses[i] += 1;
            uses[j] += 1;
        }
        free
    });

    let mut best: Option<(f64, Vector3<f64>)> = None;
    for &(_, i, j) in pairs.iter().take(MAX_HYPOTHESES) {
        let ((a, k), (b, l)) = (track[i], track[j]);
        let solved = triangulate_points(
            &cameras[a].projection,
            &cameras[b].projection,
            &[points[a][k]],
            &[points[b][l]],
        );
        let Some(point) = solved.ok().and_then(|p| p.first().map(|p| p.coords)) else {
            continue;
        };
        if !point.iter().all(|v| v.is_finite()) {
            continue;
        }
        let cost: f64 = track
            .iter()
            .map(|o| error(&point, o).min(limit).powi(2))
            .sum();
        if best.as_ref().is_none_or(|(least, _)| cost < *least) {
            best = Some((cost, point));
        }
    }
    let (_, mut point) = best?;

    let agreeing = |point: &Vector3<f64>| -> Vec<Observation> {
        let mut seen: Vec<(usize, usize, f64)> = track
            .iter()
            .map(|o| (o.0, o.1, error(point, o)))
            .filter(|&(_, _, e)| e <= limit)
            .collect();
        seen.sort_by(|x, y| x.0.cmp(&y.0).then(x.2.total_cmp(&y.2)));
        seen.dedup_by_key(|o| o.0);
        seen.into_iter()
            .map(|(view, keypoint, _)| (view, keypoint))
            .collect()
    };
    let mut seen = agreeing(&point);
    // Which observations agree depends on the point: settle both.
    for _ in 0..2 {
        if seen.len() < 2 {
            return None;
        }
        let projections: Vec<_> = seen.iter().map(|&(v, _)| cameras[v].projection).collect();
        let pixels: Vec<[f64; 2]> = seen.iter().map(|&(v, k)| points[v][k].into()).collect();
        let refined = Triangulator::refine_triangulation(&projections, &pixels, point, 10);
        if refined.iter().all(|v| v.is_finite()) {
            let agree = agreeing(&refined);
            if agree.len() >= seen.len() {
                point = refined;
                seen = agree;
            }
        }
    }
    (widest_angle_deg(&point, &seen, cameras) >= config.min_parallax_deg)
        .then(|| (Point3::from(point), seen))
}

/// The widest angle at which two of the views see `point`.
fn widest_angle_deg(point: &Vector3<f64>, seen: &[Observation], cameras: &[Camera]) -> f64 {
    let rays: Vec<Vector3<f64>> = seen
        .iter()
        .map(|&(view, _)| (point - cameras[view].centre).normalize())
        .collect();
    let least = (1..rays.len())
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .map(|(i, j)| rays[i].dot(&rays[j]))
        .fold(1.0, f64::min);
    least.clamp(-1.0, 1.0).acos().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::Descriptor;
    use nalgebra::Rotation3;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn intrinsics() -> CameraIntrinsics {
        CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480)
    }

    /// Cameras `step` apart that look at points with a descriptor each. In a view the points
    /// are in an order of its own, so an index says nothing.
    fn scene(views: usize, step: f64, points: usize) -> (Vec<PosedView>, Vec<Point3<f64>>) {
        let mut rng = StdRng::seed_from_u64(3);
        let points: Vec<Point3<f64>> = (0..points)
            .map(|_| {
                let mut at = |low, high| rng.random_range(low..high);
                Point3::new(at(-1.5, 1.5), at(-1.2, 1.2), at(4.0, 7.0))
            })
            .collect();
        let looks: Vec<Vec<u8>> = points
            .iter()
            .map(|_| (0..32).map(|_| rng.random()).collect())
            .collect();
        let views = (0..views)
            .map(|v| {
                let turn = Rotation3::from_euler_angles(0.0, -0.05 * v as f64, 0.02 * v as f64);
                let centre = Vector3::new(step * v as f64, 0.3 * step * v as f64, 0.0);
                let turn = turn.into_inner();
                let pose = Pose::new(turn, -turn * centre);
                let descriptors = (0..points.len())
                    .map(|i| (i * 7 + v) % points.len())
                    .map(|i| {
                        let seen = Point3::from(turn * (points[i].coords - centre));
                        let place = intrinsics().project(&seen);
                        Descriptor::new(looks[i].clone(), KeyPoint::new(place.x, place.y))
                    })
                    .collect();
                PosedView {
                    pose,
                    descriptors: Descriptors { descriptors },
                }
            })
            .collect();
        (views, points)
    }

    fn nearest(points: &[Point3<f64>], to: &Point3<f64>) -> f64 {
        points
            .iter()
            .map(|p| (p - to).norm())
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn exact_views_give_the_points_and_all_who_see_them() {
        let (views, truth) = scene(5, 0.3, 60);
        let config = TriangulationConfig::default();
        let found = Triangulation::new(&views, &intrinsics(), &config);
        assert_eq!((found.landmarks.len(), found.rejected), (60, 0));
        for (landmark, seen) in found.landmarks.iter().zip(&found.observations) {
            assert!(nearest(&truth, &landmark.position) < 1e-6);
            assert_eq!(seen.len(), 5);
            assert_eq!(landmark.descriptors.len(), 5);
        }

        // The database gives every keypoint the landmark that it shows.
        let positions: Vec<Point3<f64>> = found.landmarks.iter().map(|l| l.position).collect();
        let database = found.into_database(views, None);
        for image in database.images() {
            let pose = image.pose.as_ref().unwrap();
            for (keypoint, landmark) in image.keypoints.iter().zip(&image.landmarks) {
                let seen = pose.rotation * positions[landmark.unwrap()].coords + pose.translation;
                let off = intrinsics().project(&Point3::from(seen)) - keypoint.pt();
                assert!(off.norm() < 1e-3);
            }
        }
    }

    /// The views are 1 cm apart and the points at least 4 m away: 0.6 degrees over all four.
    #[test]
    fn points_without_parallax_are_left_out() {
        let (views, _) = scene(4, 0.01, 60);
        let config = TriangulationConfig::default();
        let found = Triangulation::new(&views, &intrinsics(), &config);
        assert!(found.landmarks.is_empty());
        assert_eq!((found.tracks, found.rejected), (60, 60));
        let config = TriangulationConfig {
            min_parallax_deg: 0.0,
            ..config
        };
        let found = Triangulation::new(&views, &intrinsics(), &config);
        assert_eq!(found.landmarks.len(), 60);
    }

    /// One look for all points: the epipolar line cannot tell which is which, and the
    /// ratio test has to refuse.
    #[test]
    fn repeated_texture_gives_no_wrong_landmark() {
        let (mut views, truth) = scene(5, 0.3, 60);
        for view in &mut views {
            for descriptor in view.descriptors.descriptors.iter_mut().step_by(2) {
                descriptor.data = vec![0x5a; 32];
            }
        }
        let config = TriangulationConfig::default();
        let found = Triangulation::new(&views, &intrinsics(), &config);
        assert!(found.landmarks.len() > 20, "{}", found.landmarks.len());
        for landmark in &found.landmarks {
            assert!(nearest(&truth, &landmark.position) < 1e-6);
        }
    }

    /// A chain of matches from one keypoint of a view to another: the weakest must go.
    #[test]
    fn a_track_never_holds_two_corners_of_one_view() {
        let points = vec![
            vec![Point2::new(10.0, 10.0), Point2::new(300.0, 200.0)],
            vec![Point2::new(20.0, 10.0)],
            vec![Point2::new(30.0, 10.0)],
        ];
        let link = |a, b, distance| vec![Link { a, b, distance }];
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let links = [link(0, 0, 5.0), link(1, 0, 9.0), link(0, 0, 7.0)];
        assert_eq!(tracks(&points, &pairs, &links), [[(0, 0), (1, 0), (2, 0)]]);
        // The same corner on two levels of a pyramid is no contradiction.
        let mut points = points;
        points[0][1] = Point2::new(11.0, 12.0);
        let all = tracks(&points, &pairs, &links);
        assert_eq!(all, [[(0, 0), (0, 1), (1, 0), (2, 0)]]);
    }

    /// The rays of a wrong match differ most from all others, so the pairs with the widest
    /// angle are those with it. It must not take the landmark with it.
    #[test]
    fn a_wrong_match_does_not_spoil_a_long_track() {
        let (views, truth) = scene(20, 0.02, 60);
        let cameras: Vec<Camera> = views
            .iter()
            .map(|v| Camera::new(&v.pose, &intrinsics()))
            .collect();
        let config = TriangulationConfig {
            min_parallax_deg: 0.5,
            ..TriangulationConfig::default()
        };
        for (i, truth) in truth.iter().enumerate() {
            let mut points: Vec<Vec<Point2<f64>>> = cameras
                .iter()
                .map(|c| {
                    let seen = c.projection * truth.to_homogeneous();
                    vec![Point2::new(seen.x / seen.z, seen.y / seen.z)]
                })
                .collect();
            let wrong = i % 20;
            points[wrong][0].x += if i % 2 == 0 { 250.0 } else { -250.0 };
            let track: Vec<Observation> = (0..20).map(|v| (v, 0)).collect();
            let (point, seen) = triangulate_track(&track, &cameras, &points, &config)
                .unwrap_or_else(|| panic!("point {i} is lost"));
            assert!((point - truth).norm() < 1e-6);
            assert_eq!(seen.len(), 19);
            assert!(seen.iter().all(|o| o.0 != wrong));
        }
    }

    /// A camera that only turns gives no epipolar lines, and rounding must not make some up.
    #[test]
    fn views_from_one_place_are_not_matched() {
        let (mut views, _) = scene(4, 0.0, 60);
        let shift = Vector3::new(1.3, -0.7, 2.9);
        for view in &mut views {
            let turn = view.pose.rotation_matrix();
            view.pose = Pose::new(turn, turn * shift);
        }
        let config = TriangulationConfig {
            min_parallax_deg: 0.0,
            ..TriangulationConfig::default()
        };
        let found = Triangulation::new(&views, &intrinsics(), &config);
        assert_eq!((found.tracks, found.landmarks.len()), (0, 0));
    }

    #[test]
    fn a_database_of_fewer_views_leaves_out_the_missing_ones() {
        let (mut views, _) = scene(4, 0.3, 30);
        let found = Triangulation::new(&views, &intrinsics(), &TriangulationConfig::default());
        views.truncate(2);
        views[1].descriptors.descriptors.truncate(10);
        let database = found.into_database(views, None);
        let seen = |i: usize| database.images()[i].landmarks.iter().flatten().count();
        assert_eq!((seen(0), seen(1)), (30, 10));
    }

    #[test]
    fn views_without_a_pose_or_features_take_no_part() {
        let config = TriangulationConfig::default();
        assert!(
            Triangulation::new(&[], &intrinsics(), &config)
                .landmarks
                .is_empty()
        );
        let (mut views, _) = scene(4, 0.3, 30);
        views[1].pose.translation.x = f64::NAN;
        views[2].descriptors = Descriptors::new();
        let found = Triangulation::new(&views, &intrinsics(), &config);
        assert_eq!(found.landmarks.len(), 30);
        assert!(
            found
                .observations
                .iter()
                .all(|seen| seen.iter().map(|o| o.0).eq([0, 3]))
        );
    }
}
