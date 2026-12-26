//! Where all markers are, from images that show a few of them each.

use super::adjust::{Adjustment, Eye, Rigid, Sighting};
use super::fit::{SAME_MINIMUM, SAME_START, Seen, cauchy, fit_pose};
use super::{
    MarkerBoard, MountedCamera, check_length, check_threshold, pixels_of, prepare, square,
};
use crate::aruco::DetectedMarker;
use cv_core::{Error, LensModel, Pose, Result};
use cv_optimize::robust_kernel::RobustKernel;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

/// Frames that take part when a new marker is placed.
const PLACING_FRAMES: usize = 24;
/// Of these, the ones that propose places for it.
const PROPOSING_FRAMES: usize = 8;
/// Different places of a new marker that are compared.
const PLACES: usize = 3;
/// Frames that have to agree on the place of a marker before others are placed
/// that fewer frames support.
const ENOUGH_SUPPORT: usize = 3;
/// Selections of the good sightings, each followed by an adjustment.
const FINAL_ROUNDS: usize = 4;

/// Settings of [`build_marker_map`].
#[derive(Debug, Clone)]
pub struct MarkerMapOptions {
    /// The side of the markers. The map has the same unit.
    pub marker_length: f64,
    /// Markers of another size, by id.
    pub lengths: BTreeMap<usize, f64>,
    /// Markers whose poses are known. They stay where they are, and define the
    /// frame of the map. Without any, that is the frame of the marker which the
    /// most frames show (of equal ones, the one with the smallest id).
    pub known: BTreeMap<usize, Pose>,
    /// The largest root mean square of the pixel distances of the corners of a
    /// marker in an image; sightings with a larger one are left out.
    pub max_error: f64,
}

impl MarkerMapOptions {
    /// Markers of one size in unknown places, and a largest error of 3 pixels.
    pub fn new(marker_length: f64) -> Self {
        Self {
            marker_length,
            lengths: BTreeMap::new(),
            known: BTreeMap::new(),
            max_error: 3.0,
        }
    }

    fn length_of(&self, id: usize) -> f64 {
        *self.lengths.get(&id).unwrap_or(&self.marker_length)
    }
}

/// A marker of a [`MarkerMap`].
#[derive(Debug, Clone)]
pub struct MappedMarker {
    /// From the frame of the marker (see the [module](super)) to that of the map.
    pub pose: Pose,
    /// Its side.
    pub length: f64,
    /// How many images it was measured in.
    pub sightings: usize,
    /// Root mean square of the pixel distances of its corners in them.
    pub rms_error: f64,
    /// The images fit nearly as well to the marker tilted another way, so its
    /// pose may be wrong. Images from other sides decide it.
    pub ambiguous: bool,
}

/// Where a frame was taken.
#[derive(Debug, Clone)]
pub struct MapFrame {
    /// From the frame of the map to that of the camera, or of the rig.
    pub pose: Pose,
    /// Root mean square of the pixel distances of the corners it was fitted to.
    pub rms_error: f64,
    /// The markers that were used, as (camera, id).
    pub used: Vec<(usize, usize)>,
}

/// The result of [`build_marker_map`].
#[derive(Debug, Clone)]
pub struct MarkerMap {
    /// The markers that were measured, by id: a known one that no frame shows is
    /// not among them.
    pub markers: BTreeMap<usize, MappedMarker>,
    /// The frames in their order; `None` for one that shows no marker of the
    /// map.
    pub frames: Vec<Option<MapFrame>>,
    /// Markers that were seen but have no place in the map: no chain of frames
    /// connects them to it, or none of their sightings fits.
    pub unplaced: Vec<usize>,
    /// Root mean square of all pixel distances.
    pub rms_error: f64,
}

impl MarkerMap {
    /// The markers as a board, to localise other images with.
    ///
    /// # Errors
    /// None for a map from [`build_marker_map`]; a changed one can have a pose
    /// that is not finite.
    pub fn board(&self) -> Result<MarkerBoard> {
        MarkerBoard::from_poses(self.markers.iter().map(|(&id, m)| (id, m.pose, m.length)))
    }
}

/// Measures the poses of all markers, and of the frames, from images that show
/// some of the markers each.
///
/// The map grows from the known markers, or from the one seen most often. In
/// each round, the markers next to the map are placed where they fit the frames
/// that see them together with the map. Where a frame or a marker allows two
/// poses, both are tried, and markers that several views decide come first.
/// So do markers on whose places several frames agree, before a single wrong id
/// can lead the map astray.
///
/// Between the rounds and at the end, a bundle adjustment refines the poses of
/// all markers and frames on the pixel distances of the corners. Each marker
/// stays a square of its size, which gives the map its scale.
///
/// # Arguments
/// * `frames` - what was detected at each time: `frames[t][c]` are the markers
///   that `cameras[c]` saw. A single moving camera has one entry per frame.
/// * `cameras` - one camera ([`MountedCamera::single`]), or several that are fixed
///   to each other.
///
/// # Errors
/// A frame with another number of views than there are cameras, sizes or known
/// poses that are not possible, or no marker to begin with.
///
/// ```
/// use cv_core::{CameraIntrinsics, Distortion};
/// use cv_objdetect::aruco::DetectedMarker;
/// use cv_objdetect::boards::{MarkerBoard, MarkerMapOptions, MountedCamera, build_marker_map};
///
/// // Three markers on a table, 8 cm wide, 20 cm apart.
/// let table = MarkerBoard::grid(3, 1, 0.08, 0.12, 0).unwrap();
/// let k = CameraIntrinsics::new(1000.0, 1000.0, 640.0, 360.0, 1280, 720);
/// // A camera that looks down from 1 m, turned by 0.4 rad, sees two at a time.
/// let (s, c) = 0.4f64.sin_cos();
/// let frames: Vec<_> = [(0, 1), (1, 2)]
///     .iter()
///     .map(|&(a, b)| {
///         let view = [a, b].map(|id| DetectedMarker {
///             id,
///             corners: table.corners(id).unwrap().map(|p| {
///                 let (x, z) = (c * (p.x - 0.2) , 1.0 - s * (p.x - 0.2));
///                 (1000.0 * x / z + 640.0, 1000.0 * p.y / z + 360.0)
///             }),
///         });
///         vec![view.to_vec()]
///     })
///     .collect();
///
/// let camera = [MountedCamera::single(k, Distortion::none())];
/// let map = build_marker_map(&frames, &camera, &MarkerMapOptions::new(0.08)).unwrap();
/// let apart = map.markers[&0].pose.translation - map.markers[&2].pose.translation;
/// assert!((apart.norm() - 0.4).abs() < 1e-6);
/// ```
pub fn build_marker_map<L: LensModel>(
    frames: &[Vec<Vec<DetectedMarker>>],
    cameras: &[MountedCamera<L>],
    options: &MarkerMapOptions,
) -> Result<MarkerMap> {
    check_options(options)?;
    let mut builder = Builder::new(frames, prepare(cameras)?, options)?;
    builder.grow();
    Ok(builder.finish())
}

fn check_options(options: &MarkerMapOptions) -> Result<()> {
    check_threshold(options.max_error)?;
    check_length(options.marker_length)?;
    options
        .lengths
        .values()
        .try_for_each(|&l| check_length(l))?;
    for (id, pose) in &options.known {
        if !pose.matrix().iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "marker map: the pose of the known marker {id} is not finite"
            )));
        }
    }
    Ok(())
}

/// A possible pose of a frame and what it costs.
#[derive(Clone, Copy)]
struct Candidate {
    pose: Rigid,
    cost: f64,
}

/// A place for a new marker.
struct Place {
    id: usize,
    pose: Rigid,
    /// How much more the second best place costs.
    margin: f64,
    /// The frames that show the marker there, next to another one that fits.
    support: usize,
}

/// A place that is adjusted together with the frames that see the marker.
struct Settled {
    cost: f64,
    place: Rigid,
    support: usize,
}

struct Builder<'a, L> {
    eyes: Vec<Eye<L>>,
    options: &'a MarkerMapOptions,
    /// The markers in each frame.
    seen: Vec<Vec<Seen>>,
    /// The poses each marker has in the frame of the rig, best first.
    alone: Vec<Vec<Vec<Rigid>>>,
    /// The frames that see each marker.
    frames_of: BTreeMap<usize, Vec<usize>>,
    placed: BTreeMap<usize, Rigid>,
    /// Placed markers that do not move.
    fixed: BTreeSet<usize>,
    /// Markers that were placed though two places were nearly as good.
    unsure: BTreeSet<usize>,
    /// The poses of each frame that its placed markers allow: one or two.
    poses: Vec<Vec<Candidate>>,
}

impl<'a, L: LensModel> Builder<'a, L> {
    fn new(
        frames: &[Vec<Vec<DetectedMarker>>],
        eyes: Vec<Eye<L>>,
        options: &'a MarkerMapOptions,
    ) -> Result<Self> {
        let mut seen = Vec::with_capacity(frames.len());
        for (t, views) in frames.iter().enumerate() {
            if views.len() != eyes.len() {
                return Err(Error::InvalidInput(format!(
                    "marker map: frame {t} has {} views of {} cameras",
                    views.len(),
                    eyes.len()
                )));
            }
            let markers = views.iter().enumerate().flat_map(|(camera, view)| {
                view.iter().map(move |m| Seen {
                    camera,
                    id: m.id,
                    object: square(options.length_of(m.id)),
                    pixels: pixels_of(m),
                })
            });
            seen.push(markers.collect::<Vec<Seen>>());
        }

        // What each marker says alone. One that no pose fits is not a marker.
        let clear = clear_margin(options.max_error);
        let alone: Vec<Vec<Vec<Rigid>>> = seen
            .par_iter()
            .map(|seen| {
                let poses = |s: &Seen| match fit_pose(&eyes, &[*s], options.max_error) {
                    None => Vec::new(),
                    Some(fit) if fit.other_squared - fit.squared < clear => {
                        [Some(fit.pose), fit.other].into_iter().flatten().collect()
                    }
                    Some(fit) => vec![fit.pose],
                };
                seen.iter().map(poses).collect()
            })
            .collect();
        for (seen, alone) in seen.iter_mut().zip(&alone) {
            let mut good = alone.iter().map(|poses| !poses.is_empty());
            seen.retain(|_| good.next().unwrap_or(false));
        }
        let alone: Vec<Vec<Vec<Rigid>>> = alone
            .into_iter()
            .map(|a| a.into_iter().filter(|poses| !poses.is_empty()).collect())
            .collect();

        let mut frames_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (t, seen) in seen.iter().enumerate() {
            for s in seen {
                let frames = frames_of.entry(s.id).or_default();
                if frames.last() != Some(&t) {
                    frames.push(t);
                }
            }
        }
        let mut placed: BTreeMap<usize, Rigid> = (options.known.iter())
            .map(|(&id, pose)| (id, Rigid::from(pose)))
            .collect();
        if placed.is_empty() {
            // `max_by_key` returns the last of equal ones.
            let origin = (frames_of.iter().rev()).max_by_key(|(_, frames)| frames.len());
            placed.extend(origin.map(|(&id, _)| (id, Rigid::identity())));
        }
        if !placed.keys().any(|id| frames_of.contains_key(id)) {
            return Err(Error::InvalidInput(
                "marker map: no frame shows a marker to begin with".into(),
            ));
        }
        Ok(Self {
            fixed: placed.keys().copied().collect(),
            poses: vec![Vec::new(); seen.len()],
            unsure: BTreeSet::new(),
            eyes,
            options,
            seen,
            alone,
            frames_of,
            placed,
        })
    }

    /// Places markers until no frame connects another one to the map.
    fn grow(&mut self) {
        self.locate((0..self.seen.len()).collect());
        loop {
            let next: Vec<usize> = (self.frames_of.keys().copied())
                .filter(|id| !self.placed.contains_key(id))
                .collect();
            let places: Vec<Place> = (next.par_iter()).filter_map(|&id| self.place(id)).collect();
            let clear = clear_margin(self.options.max_error);
            let mut accepted: Vec<&Place> = places.iter().filter(|p| p.margin >= clear).collect();
            // A wrong id puts a marker somewhere in a single frame. Markers that
            // several frames agree on come first, and then outvote it.
            let most = accepted.iter().map(|p| p.support).max().unwrap_or(0);
            accepted.retain(|p| p.support >= most.min(ENOUGH_SUPPORT));
            if accepted.is_empty() {
                // `max_by` returns the last of equal ones: the smallest id.
                let most = (places.iter().rev()).max_by(|a, b| a.margin.total_cmp(&b.margin));
                let Some(most) = most else { break };
                self.unsure.insert(most.id);
                accepted.push(most);
            }
            let mut touched = BTreeSet::new();
            for place in accepted {
                self.placed.insert(place.id, place.pose);
                touched.extend(self.frames_of[&place.id].iter().copied());
            }
            touched.extend((0..self.poses.len()).filter(|&t| self.poses[t].len() > 1));
            self.locate(touched.into_iter().collect());
            self.adjust(cauchy(self.options.max_error), 6, |builder, t| {
                builder.poses[t].len() == 1
            });
        }
    }

    /// Finds the poses of the given frames from the placed markers.
    fn locate(&mut self, frames: Vec<usize>) {
        let clear = clear_margin(self.options.max_error);
        let kernel = cauchy(self.options.max_error);
        let found: Vec<Vec<Candidate>> = (frames.par_iter())
            .map(|&t| {
                let seen = self.on_map(t);
                let cost = |pose: &Rigid| -> f64 {
                    (self.sightings_of_map(t).iter())
                        .map(|s| {
                            let error = s.squared_error(&self.eyes, pose, &Rigid::identity());
                            kernel.evaluate(error).0
                        })
                        .sum()
                };
                let Some(fit) = fit_pose(&self.eyes, &seen, self.options.max_error) else {
                    return Vec::new();
                };
                let best = Candidate {
                    pose: fit.pose,
                    cost: cost(&fit.pose),
                };
                let other = (fit.other)
                    .filter(|_| fit.other_squared - fit.squared < clear)
                    .map(|pose| Candidate {
                        pose,
                        cost: cost(&pose),
                    });
                [Some(best), other].into_iter().flatten().collect()
            })
            .collect();
        for (t, poses) in frames.into_iter().zip(found) {
            self.poses[t] = poses;
        }
    }

    /// The placed markers that frame `t` shows, with their corners in the map.
    fn on_map(&self, t: usize) -> Vec<Seen> {
        (self.seen[t].iter())
            .filter_map(|s| {
                let place = self.placed.get(&s.id)?;
                let object = s.object.map(|p| place.apply(&p));
                Some(Seen { object, ..*s })
            })
            .collect()
    }

    fn sightings_of_map(&self, t: usize) -> Vec<Sighting> {
        (self.on_map(t).iter()).map(|s| sighting(s, 0, 0)).collect()
    }

    /// The best place for a new marker. `None` if no frame shows it together
    /// with the map.
    fn place(&self, id: usize) -> Option<Place> {
        let kernel = cauchy(self.options.max_error);
        // Frames with one possible pose come first, then those which show the
        // marker large.
        let mut frames: Vec<(usize, f64, usize)> = (self.frames_of[&id].iter())
            .filter(|&&t| !self.poses[t].is_empty())
            .map(|&t| {
                let largest = (self.seen[t].iter())
                    .filter(|s| s.id == id)
                    .map(Seen::area)
                    .fold(0.0, f64::max);
                (self.poses[t].len(), largest, t)
            })
            .collect();
        frames.sort_by(|a, b| {
            (a.0.cmp(&b.0))
                .then(b.1.total_cmp(&a.1))
                .then(a.2.cmp(&b.2))
        });
        let frames: Vec<usize> = frames.iter().map(|f| f.2).collect();
        let frames = spread(&frames, PLACING_FRAMES);

        // Each frame costs what its best pose costs with the marker there.
        let choose = |t: usize, place: &Rigid| -> (f64, Rigid) {
            let lowest = self.poses[t]
                .iter()
                .map(|p| p.cost)
                .fold(f64::INFINITY, f64::min);
            let with = |option: &Candidate| -> f64 {
                (self.seen[t].iter())
                    .filter(|s| s.id == id)
                    .map(|s| sighting(s, 0, 0).squared_error(&self.eyes, &option.pose, place))
                    .map(|error| kernel.evaluate(error).0)
                    .sum::<f64>()
                    + option.cost
                    - lowest
            };
            (self.poses[t].iter())
                .map(|option| (with(option), option.pose))
                .fold((f64::INFINITY, Rigid::identity()), |best, next| {
                    if next.0 < best.0 { next } else { best }
                })
        };
        let mut proposals: Vec<(f64, Rigid)> = Vec::new();
        for &t in frames.iter().take(PROPOSING_FRAMES) {
            for option in &self.poses[t] {
                let map_from_rig = option.pose.inverse();
                let alone = self.seen[t].iter().zip(&self.alone[t]);
                for marker in alone
                    .filter(|(s, _)| s.id == id)
                    .flat_map(|(_, poses)| poses)
                {
                    let place = map_from_rig.after(marker);
                    let cost = frames.iter().map(|&t| choose(t, &place).0).sum();
                    proposals.push((cost, place));
                }
            }
        }
        proposals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut starts: Vec<Rigid> = Vec::new();
        for (_, place) in proposals {
            if starts.len() < PLACES && starts.iter().all(|s| s.angle_to(&place) > SAME_START) {
                starts.push(place);
            }
        }

        // The poses of the frames are uncertain too, and only after they are
        // adjusted with the marker do the costs say which place is right.
        let mut found: Vec<Settled> = (starts.iter())
            .map(|start| {
                let poses = frames.iter().map(|&t| choose(t, start).1).collect();
                self.settle(id, start, &frames, poses)
            })
            .collect();
        found.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        let best = found.first()?;
        let second = (found.iter()).find(|other| other.place.angle_to(&best.place) > SAME_MINIMUM);
        Some(Place {
            id,
            pose: best.place,
            margin: second.map_or(f64::INFINITY, |other| other.cost - best.cost),
            support: best.support,
        })
    }

    /// Adjusts the place of marker `id` and the poses of the frames to each
    /// other, with all other markers fixed.
    fn settle(&self, id: usize, place: &Rigid, frames: &[usize], poses: Vec<Rigid>) -> Settled {
        let mut sightings = Vec::new();
        for (at, &t) in frames.iter().enumerate() {
            // Without the marker itself, which may be on the map already.
            let others = self.on_map(t).into_iter().filter(|s| s.id != id);
            sightings.extend(others.map(|s| sighting(&s, at, 0)));
            let own = self.seen[t].iter().filter(|s| s.id == id);
            sightings.extend(own.map(|s| sighting(s, at, 1)));
        }
        let mut problem = Adjustment {
            eyes: &self.eyes,
            sightings,
            frames: poses,
            markers: vec![Rigid::identity(), *place],
            free: vec![false, true],
            kernel: cauchy(self.options.max_error),
        };
        let cost = problem.solve(20);
        let limit = 4.0 * self.options.max_error * self.options.max_error;
        let mut fits = vec![[false; 2]; frames.len()];
        for s in &problem.sightings {
            let (frame, marker) = (&problem.frames[s.frame], &problem.markers[s.marker]);
            fits[s.frame][s.marker] |= s.squared_error(&self.eyes, frame, marker) <= limit;
        }
        Settled {
            cost,
            place: problem.markers[1],
            support: fits.iter().filter(|fits| **fits == [true; 2]).count(),
        }
    }

    /// Bundle adjustment of the placed markers and the frames that `take`
    /// chooses, from the best pose of each.
    fn adjust(&mut self, kernel: RobustKernel, steps: usize, take: impl Fn(&Self, usize) -> bool) {
        let frames: Vec<usize> = (0..self.seen.len())
            .filter(|&t| !self.poses[t].is_empty() && take(self, t))
            .collect();
        let all: Vec<(&Seen, usize)> = (frames.iter().enumerate())
            .flat_map(|(at, &t)| self.seen[t].iter().map(move |s| (s, at)))
            .filter(|(s, _)| self.placed.contains_key(&s.id))
            .collect();
        let poses = frames.iter().map(|&t| self.poses[t][0].pose).collect();
        let (poses, placed) = self.solve(&all, poses, kernel, steps);
        self.placed = placed;
        for (&t, pose) in frames.iter().zip(poses) {
            self.poses[t][0].pose = pose;
        }
        let costs: Vec<f64> = (frames.par_iter())
            .map(|&t| {
                let kernel = cauchy(self.options.max_error);
                (self.sightings_of_map(t).iter())
                    .map(|s| {
                        s.squared_error(&self.eyes, &self.poses[t][0].pose, &Rigid::identity())
                    })
                    .map(|error| kernel.evaluate(error).0)
                    .sum()
            })
            .collect();
        for (&t, cost) in frames.iter().zip(costs) {
            self.poses[t][0].cost = cost;
        }
    }

    /// Adjusts frames and placed markers on the given sightings.
    fn solve(
        &self,
        sightings: &[(&Seen, usize)],
        frames: Vec<Rigid>,
        kernel: RobustKernel,
        steps: usize,
    ) -> (Vec<Rigid>, BTreeMap<usize, Rigid>) {
        let ids: Vec<usize> = self.placed.keys().copied().collect();
        let index: BTreeMap<usize, usize> =
            ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let mut problem = Adjustment {
            eyes: &self.eyes,
            sightings: (sightings.iter())
                .map(|(s, at)| sighting(s, *at, index[&s.id]))
                .collect(),
            frames,
            markers: self.placed.values().copied().collect(),
            free: ids.iter().map(|id| !self.fixed.contains(id)).collect(),
            kernel,
        };
        problem.solve(steps);
        (
            problem.frames,
            ids.into_iter().zip(problem.markers).collect(),
        )
    }

    /// The adjustment of everything, first with a wide kernel: the ends of a
    /// long loop meet only after it, and are far apart until then.
    fn finish(mut self) -> MarkerMap {
        self.locate((0..self.seen.len()).collect());
        for wide in [16.0, 4.0, 1.0] {
            self.adjust(cauchy(wide * self.options.max_error), 50, |_, _| true);
        }
        let ambiguous = self.decide_unsure();
        self.locate((0..self.seen.len()).collect());
        self.adjust(cauchy(self.options.max_error), 50, |_, _| true);

        // Least squares on the sightings that agree.
        let limit = 4.0 * self.options.max_error * self.options.max_error;
        let mut good = self.within(limit);
        for _ in 0..FINAL_ROUNDS {
            let mut frames: Vec<usize> = good.iter().map(|g| g.0).collect();
            frames.dedup();
            let at = |t: usize| frames.partition_point(|&other| other < t);
            let chosen: Vec<(&Seen, usize)> = (good.iter())
                .map(|&(t, i)| (&self.seen[t][i], at(t)))
                .collect();
            let poses = frames.iter().map(|&t| self.poses[t][0].pose).collect();
            let (poses, placed) = self.solve(&chosen, poses, RobustKernel::None, 50);
            self.placed = placed;
            for (&t, pose) in frames.iter().zip(poses) {
                self.poses[t][0].pose = pose;
            }
            let now = self.within(limit);
            if now == good {
                break;
            }
            good = now;
        }
        self.report(&good, &ambiguous)
    }

    /// Tries once more to turn the markers whose places were unsure, with all
    /// frames. Returns those that stay so.
    fn decide_unsure(&mut self) -> BTreeSet<usize> {
        let clear = clear_margin(self.options.max_error);
        let mut open = BTreeSet::new();
        for id in self.unsure.clone() {
            // The poses of the frames must not depend on the marker itself.
            let Some(old) = self.placed.remove(&id) else {
                continue;
            };
            let frames = self.frames_of[&id].clone();
            let before: Vec<_> = frames.iter().map(|&t| self.poses[t].clone()).collect();
            self.locate(frames.clone());
            let place = self.place(id);
            self.placed
                .insert(id, place.as_ref().map_or(old, |p| p.pose));
            if place.is_none_or(|p| p.margin < clear) {
                open.insert(id);
            }
            self.locate(frames.clone());
            for (t, before) in frames.into_iter().zip(before) {
                if self.poses[t].is_empty() {
                    self.poses[t] = before;
                }
            }
        }
        open
    }

    /// The sightings whose squared error is within the limit, as frame and
    /// place in it.
    fn within(&self, limit: f64) -> Vec<(usize, usize)> {
        let of_frame = |t: usize| -> Vec<(usize, usize)> {
            let Some(best) = self.poses[t].first() else {
                return Vec::new();
            };
            let fits = |s: &Seen| {
                self.placed.get(&s.id).is_some_and(|place| {
                    sighting(s, 0, 0).squared_error(&self.eyes, &best.pose, place) <= limit
                })
            };
            let seen = self.seen[t].iter().enumerate();
            seen.filter(|(_, s)| fits(s)).map(|(i, _)| (t, i)).collect()
        };
        (0..self.seen.len()).flat_map(of_frame).collect()
    }

    fn report(&self, good: &[(usize, usize)], ambiguous: &BTreeSet<usize>) -> MarkerMap {
        let mut of_marker: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        // The squared error, and the camera and the id.
        type Used = (f64, (usize, usize));
        let mut of_frame: BTreeMap<usize, Vec<Used>> = BTreeMap::new();
        for &(t, i) in good {
            let s = &self.seen[t][i];
            let error = sighting(s, 0, 0).squared_error(
                &self.eyes,
                &self.poses[t][0].pose,
                &self.placed[&s.id],
            );
            of_marker.entry(s.id).or_default().push(error);
            of_frame
                .entry(t)
                .or_default()
                .push((error, (s.camera, s.id)));
        }
        let rms = |errors: &[f64]| (errors.iter().sum::<f64>() / (4 * errors.len()) as f64).sqrt();
        let all: Vec<f64> = of_marker.values().flatten().copied().collect();
        let markers: BTreeMap<usize, MappedMarker> = (of_marker.iter())
            .map(|(&id, errors)| {
                let marker = MappedMarker {
                    pose: self.placed[&id].into(),
                    length: self.options.length_of(id),
                    sightings: errors.len(),
                    rms_error: rms(errors),
                    ambiguous: ambiguous.contains(&id),
                };
                (id, marker)
            })
            .collect();
        let frame = |t: usize| {
            let used = of_frame.get(&t)?;
            let errors: Vec<f64> = used.iter().map(|u| u.0).collect();
            Some(MapFrame {
                pose: self.poses[t][0].pose.into(),
                rms_error: rms(&errors),
                used: used.iter().map(|u| u.1).collect(),
            })
        };
        MarkerMap {
            unplaced: (self.frames_of.keys().copied())
                .filter(|id| !markers.contains_key(id))
                .collect(),
            frames: (0..self.seen.len()).map(frame).collect(),
            rms_error: if all.is_empty() { 0.0 } else { rms(&all) },
            markers,
        }
    }
}

/// How much more a pose must cost for the best one to be beyond doubt: 16 times
/// the variance of a pixel, whose standard deviation is taken as a sixth of the
/// largest error. The odds are then e^8 to 1.
fn clear_margin(max_error: f64) -> f64 {
    let sigma = max_error / 6.0;
    16.0 * sigma * sigma
}

fn sighting(s: &Seen, frame: usize, marker: usize) -> Sighting {
    Sighting {
        frame,
        camera: s.camera,
        marker,
        object: s.object,
        pixels: s.pixels,
    }
}

/// At most `most` of the items: the first half of that number, and others
/// spread over the rest.
fn spread(items: &[usize], most: usize) -> Vec<usize> {
    if items.len() <= most {
        return items.to_vec();
    }
    let (first, rest) = items.split_at(most / 2);
    let count = most - first.len();
    let others = (0..count).map(|i| rest[i * rest.len() / count]);
    first.iter().copied().chain(others).collect()
}
