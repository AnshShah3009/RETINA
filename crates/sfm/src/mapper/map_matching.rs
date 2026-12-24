//! Matching of the views that wait for a place against the whole map.
//!
//! This happens again after every registration, while only a few landmarks are new. So
//! the closest landmarks of each keypoint are remembered, and only what joined the map
//! since is compared with it. The result is that of comparing everything.

use super::*;

/// Landmarks that are remembered for each keypoint. The ratio test needs two that are
/// still in the map.
const REMEMBERED: usize = 6;

/// Marks a feature that stands for no landmark.
const NONE: usize = usize::MAX;

/// What [`match_map`](Self::match_map) remembers between two calls for one growing map.
pub(super) struct MapMatcher {
    /// Number of the first feature of each view, if those of all views are counted
    /// through.
    first: Vec<usize>,
    /// Every feature that ever stood for a landmark, in the order they came up.
    known: Vec<(usize, usize)>,
    is_known: Vec<bool>,
    waiting: Vec<Waiting>,
}

/// What is remembered for one view.
#[derive(Clone, Default)]
struct Waiting {
    /// How many of [`MapMatcher::known`] were compared with this view.
    compared: usize,
    /// For each keypoint the closest of them, as `(distance, index into known)`.
    closest: Vec<Vec<(f32, usize)>>,
}

impl MapMatcher {
    pub(super) fn new(views: &[View]) -> Self {
        let mut total = 0;
        let first = views
            .iter()
            .map(|view| {
                total += view.descriptors.len();
                total - view.descriptors.len()
            })
            .collect();
        Self {
            first,
            known: Vec::new(),
            is_known: vec![false; total],
            waiting: vec![Waiting::default(); views.len()],
        }
    }

    /// Match the descriptors of the views with too few entries in `corr` against the whole
    /// map, and add what is found. Returns these views.
    ///
    /// Tracks reach no further than the pairs that happened to be verified. On ETH3D
    /// courtyard, views past the pair window had no correspondence at all while the map
    /// held thousands of points.
    pub(super) fn match_map(
        &mut self,
        est: &Est,
        views: &[View],
        corr: &mut [Vec<(usize, usize)>],
        config: &MapperConfig,
    ) -> Vec<usize> {
        // ONE descriptor per landmark, not one per observation. A landmark observed
        // in k registered views contributed k copies, and the Lowe ratio test then
        // judged every candidate against those near-identical copies: a landmark
        // that happened to be seen in five views crowded out matches for every other
        // landmark. Measured on ETH3D courtyard, a 7,000-descriptor table built this
        // way yields 37 matches for query view 7, while a 7,000-descriptor table of
        // distinct landmarks yields 485-712.
        let mut landmark_of = vec![NONE; self.is_known.len()];
        let mut landmarks = 0;
        for (landmark, &track) in est.point_tracks.iter().enumerate() {
            // Any observation will do; the first registered one is always the same.
            let stands_for_it = est.track_obs[track].iter().find(|&&(view, keypoint)| {
                est.cam_of_view[view].is_some() && keypoint < views[view].descriptors.len()
            });
            if let Some(&(view, keypoint)) = stands_for_it {
                let feature = self.first[view] + keypoint;
                landmark_of[feature] = landmark;
                landmarks += 1;
                if !std::mem::replace(&mut self.is_known[feature], true) {
                    self.known.push((view, keypoint));
                }
            }
        }
        if landmarks < 8 {
            return Vec::new();
        }

        let matched: Vec<usize> = (0..views.len())
            .filter(|&view| {
                est.cam_of_view[view].is_none() && corr[view].len() < config.min_pnp_correspondences
            })
            .collect();
        for &view in &matched {
            self.compare(view, views);
            let mut seen = std::collections::HashSet::new();
            let found = self.nearest(view, views, &landmark_of, config.map_ratio);
            for (keypoint, landmark) in found {
                if seen.insert(landmark) {
                    corr[view].push((landmark, keypoint));
                }
            }
        }
        matched
    }

    /// Compare `view` with the known features that it was not compared with yet.
    fn compare(&mut self, view: usize, views: &[View]) {
        let waiting = &mut self.waiting[view];
        let query = &views[view].descriptors;
        waiting.closest.resize(query.len(), Vec::new());
        let start = std::mem::replace(&mut waiting.compared, self.known.len());
        let new = descriptors_of(&self.known[start..], views);
        let nearest = matcher_of(query).knn_match(query, &new, REMEMBERED);
        for (closest, nearest) in waiting.closest.iter_mut().zip(nearest) {
            for m in nearest {
                let at = closest.partition_point(|&(d, _)| d <= m.distance);
                if at < REMEMBERED {
                    closest.insert(at, (m.distance, start + m.train_idx as usize));
                    closest.truncate(REMEMBERED);
                }
            }
        }
    }

    /// `(keypoint, landmark)` for each keypoint of `view` that is much closer to one
    /// landmark than to any other.
    fn nearest(
        &self,
        view: usize,
        views: &[View],
        landmark_of: &[usize],
        ratio: f32,
    ) -> Vec<(usize, usize)> {
        let query = &views[view].descriptors;
        let landmark = |known: usize| {
            let (view, keypoint) = self.known[known];
            Some(landmark_of[self.first[view] + keypoint]).filter(|&l| l != NONE)
        };
        let closest = &self.waiting[view].closest;
        let mut nearest: Vec<Vec<(f32, usize)>> = closest
            .iter()
            .map(|closest| {
                closest
                    .iter()
                    .filter_map(|&(d, known)| Some((d, landmark(known)?)))
                    .take(2)
                    .collect()
            })
            .collect();

        // Where too many of the remembered ones have left the map, others may be next.
        let unsure: Vec<usize> = (0..closest.len())
            .filter(|&k| nearest[k].len() < 2 && closest[k].len() == REMEMBERED)
            .collect();
        if !unsure.is_empty() {
            let present: Vec<usize> = (0..self.known.len())
                .filter(|&k| landmark(k).is_some())
                .collect();
            let features: Vec<_> = present.iter().map(|&k| self.known[k]).collect();
            let asked: Vec<_> = unsure.iter().map(|&k| (view, k)).collect();
            let found = matcher_of(query).knn_match(
                &descriptors_of(&asked, views),
                &descriptors_of(&features, views),
                2,
            );
            for (keypoint, found) in unsure.into_iter().zip(found) {
                nearest[keypoint] = found
                    .iter()
                    .filter_map(|m| Some((m.distance, landmark(present[m.train_idx as usize])?)))
                    .collect();
            }
        }

        // Two landmarks at distance zero are as ambiguous as can be.
        let clear = |nearest: &[(f32, usize)]| match nearest {
            [] => None,
            [only] => Some(only.1),
            [best, next, ..] => (next.0 > 0.0 && best.0 / next.0 <= ratio).then_some(best.1),
        };
        nearest
            .iter()
            .enumerate()
            .filter_map(|(keypoint, nearest)| Some((keypoint, clear(nearest)?)))
            .collect()
    }
}

fn matcher_of(descriptors: &Descriptors) -> Matcher {
    Matcher::new(DescriptorKind::of(descriptors).match_type())
}

fn descriptors_of(features: &[(usize, usize)], views: &[View]) -> Descriptors {
    Descriptors {
        descriptors: features
            .iter()
            .map(|&(view, keypoint)| views[view].descriptors.descriptors[keypoint].clone())
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::Descriptor;

    /// Views whose descriptors have few different values, so that near ones are common.
    fn views(n: usize, features: usize) -> Vec<View> {
        let mut state = 7u64;
        let mut random = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as u8
        };
        (0..n)
            .map(|_| {
                let keypoints: Vec<KeyPoint> = (0..features)
                    .map(|k| KeyPoint::new(k as f64, 0.0))
                    .collect();
                let descriptors = keypoints
                    .iter()
                    .map(|&k| Descriptor::new((0..32).map(|_| random() & random()).collect(), k))
                    .collect();
                View::new(keypoints, Descriptors { descriptors }, 640, 480)
            })
            .collect()
    }

    /// A map in which each track is one feature of a registered view, and a landmark if
    /// `keep` says so.
    fn map(registered: usize, n: usize, features: usize, keep: impl Fn(usize) -> bool) -> Est {
        let tracks = (0..registered)
            .flat_map(|view| (0..features).map(move |k| vec![(view, k)]))
            .collect();
        let mut est = Est::new(n, tracks);
        for view in 0..registered {
            est.add_camera(view, Pose::identity());
        }
        for track in (0..registered * features).filter(|&t| keep(t)) {
            est.track_point[track] = Some(est.points.len());
            est.points.push(Point3::origin());
            est.point_obs
                .push(vec![(track / features, track % features)]);
            est.point_tracks.push(track);
        }
        est
    }

    #[test]
    fn what_is_remembered_changes_no_match() {
        const FEATURES: usize = 60;
        let views = views(6, FEATURES);
        let config = MapperConfig {
            map_ratio: 0.97,
            ..MapperConfig::default()
        };
        let mut remembering = MapMatcher::new(&views);
        let mut found = 0;
        // Landmarks come, go, and come back.
        for (registered, every) in [(1, 1), (2, 3), (3, 1), (3, 17), (4, 5), (4, 1)] {
            let est = map(registered, 6, FEATURES, |track| track % every == 0);
            let mut entries = vec![Vec::new(); 6];
            let matched = remembering.match_map(&est, &views, &mut entries, &config);
            assert_eq!(matched, (registered..6).collect::<Vec<_>>());

            for &view in &matched {
                let table = Descriptors {
                    descriptors: est
                        .point_obs
                        .iter()
                        .map(|o| views[o[0].0].descriptors.descriptors[o[0].1].clone())
                        .collect(),
                };
                let all = matcher_of(&table)
                    .with_ratio_test(config.map_ratio)
                    .match_descriptors(&views[view].descriptors, &table);
                let mut seen = std::collections::HashSet::new();
                let expected: Vec<(usize, usize)> = all
                    .matches
                    .iter()
                    .map(|m| (m.train_idx as usize, m.query_idx as usize))
                    .filter(|&(landmark, _)| seen.insert(landmark))
                    .collect();
                assert_eq!(entries[view], expected);
                found += expected.len();
            }
        }
        assert!(found > 100, "{found}");
    }
}
