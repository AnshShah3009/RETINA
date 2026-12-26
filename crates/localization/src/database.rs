//! The landmark database that a [`crate::Localizer`] queries against.

use cv_core::{Descriptor, Descriptors, FeatureMatch, KeyPoint, Pose};
use cv_features::matcher::{DescriptorKind, Matcher};
use cv_features::retrieval::{BowDatabase, LshIndex, Vocabulary};
use nalgebra::{Matrix3, Point3};
use rayon::prelude::*;
use std::collections::HashMap;

/// A 3D point together with the descriptors of the keypoints that observed it.
///
/// The `descriptors` are the *observations* of this landmark: typically the same
/// visual word seen from several viewpoints, stored as one
/// [`Descriptor`](cv_core::Descriptor) per observing keypoint.
#[derive(Debug, Clone)]
pub struct Landmark {
    /// Position of the point in the world frame.
    pub position: Point3<f64>,
    /// Descriptors of the keypoints that observed this landmark.
    pub descriptors: Vec<Descriptor>,
}

/// One image of the database.
///
/// `landmarks[i]` is the index (into [`Database::landmarks`]) of the 3D point
/// observed by keypoint `i`, or `None` for keypoints that were not triangulated.
#[derive(Debug, Clone)]
pub struct DatabaseImage {
    /// Caller-chosen image identifier. Unique within a database.
    pub id: usize,
    /// World-to-camera pose (`x_cam = R * X_world + t`), if the image is
    /// registered. Localization only needs the *candidate* pose for bookkeeping;
    /// the query pose is recovered from the landmarks.
    pub pose: Option<Pose>,
    /// Detected keypoints, parallel to `descriptors` and `landmarks`.
    pub keypoints: Vec<KeyPoint>,
    /// Descriptors, parallel to `keypoints`.
    pub descriptors: Descriptors,
    /// Landmark index for each keypoint (`None` when not triangulated).
    pub landmarks: Vec<Option<usize>>,
}

/// Maps a global database-descriptor index to the image/keypoint it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorRef {
    /// Identifier of the image the descriptor belongs to.
    pub image_id: usize,
    /// Index of the descriptor within that image.
    pub keypoint: usize,
}

/// A collection of [`DatabaseImage`]s and [`Landmark`]s that can localize a query.
///
/// Add images and landmarks, then call [`Database::build`] once to construct the
/// retrieval indices. Building is idempotent and safe on an empty database.
pub struct Database {
    vocabulary: Option<Vocabulary>,
    images: Vec<DatabaseImage>,
    landmarks: Vec<Landmark>,
    id_to_index: HashMap<usize, usize>,
    /// Flat concatenation of every image's descriptors, in image/keypoint order.
    descriptors: Descriptors,
    /// Parallel to `descriptors`: origin of each flat descriptor.
    descriptor_index: Vec<DescriptorRef>,
    /// Inverted-file BoW index, present only when a vocabulary was supplied.
    bow: Option<BowDatabase>,
    /// Approximate nearest-neighbour index over the flat descriptors.
    lsh: Option<LshIndex>,
    /// One per landmark after a build, see [`Database::landmark_spread`].
    spreads: Vec<Matrix3<f64>>,
    built: bool,
}

impl Database {
    /// Create an empty database.
    ///
    /// When `vocabulary` is `Some`, [`Database::build`] also constructs a BoW
    /// inverted index used for candidate retrieval.
    pub fn new(vocabulary: Option<Vocabulary>) -> Self {
        Self {
            vocabulary,
            images: Vec::new(),
            landmarks: Vec::new(),
            id_to_index: HashMap::new(),
            descriptors: Descriptors::new(),
            descriptor_index: Vec::new(),
            bow: None,
            lsh: None,
            spreads: Vec::new(),
            built: false,
        }
    }

    /// Add a database image. Any previously built index is invalidated until
    /// [`Database::build`] is called again.
    ///
    /// Ids are unique: adding an image whose id is already present replaces
    /// that image in place (keeping its position in insertion order) and
    /// returns the replaced one. It used to keep both, so every index built
    /// afterwards - including the bag-of-words database - held two images
    /// under one id, and the old image's descriptors resolved to keypoints of
    /// the new one.
    pub fn add_image(&mut self, image: DatabaseImage) -> Option<DatabaseImage> {
        let replaced = match self.id_to_index.get(&image.id) {
            Some(&index) => Some(std::mem::replace(&mut self.images[index], image)),
            None => {
                self.id_to_index.insert(image.id, self.images.len());
                self.images.push(image);
                None
            }
        };
        self.invalidate();
        replaced
    }

    /// Add a landmark. Landmarks are addressed by their insertion index.
    pub fn add_landmark(&mut self, landmark: Landmark) {
        self.landmarks.push(landmark);
        self.invalidate();
    }

    /// Drop every index built from the current contents.
    ///
    /// Every modification funnels through here so that "invalidated" means the
    /// built state is *gone*, not merely flagged: [`Database::descriptor_index`]
    /// documents itself as empty until a build, [`Database::lsh_index`] as
    /// present only after a build, and [`Database::descriptors`] as the flat
    /// concatenation of every image's descriptors. Keeping the stale vectors
    /// alive after `add_image` made all three claims false and let a caller
    /// read — or a localizer retrieve against — an index that no longer
    /// describes the database.
    fn invalidate(&mut self) {
        self.bow = None;
        self.lsh = None;
        self.descriptors = Descriptors::new();
        self.descriptor_index.clear();
        self.spreads.clear();
        self.built = false;
    }

    /// Build the retrieval indices: a flat descriptor table, an LSH index over
    /// it (binary descriptors only), and (when a vocabulary is present) a BoW
    /// inverted index.
    pub fn build(&mut self) {
        let mut flat = Descriptors::new();
        let mut index = Vec::new();
        for image in &self.images {
            for (keypoint, descriptor) in image.descriptors.iter().enumerate() {
                flat.push(descriptor.clone());
                index.push(DescriptorRef {
                    image_id: image.id,
                    keypoint,
                });
            }
        }

        let dim = flat.iter().map(|d| d.data.len()).max().unwrap_or(0);
        // LSH samples bits, which say nothing about the L2 distance of SIFT.
        self.lsh =
            if dim == 0 || flat.is_empty() || DescriptorKind::of(&flat) != DescriptorKind::Binary {
                None
            } else {
                // Fixed layout/seed keeps the index (and therefore query results)
                // fully deterministic.
                let mut lsh = LshIndex::new(dim, 8, 16, 0x5eed_1dea);
                for (id, descriptor) in flat.iter().enumerate() {
                    lsh.insert(id, descriptor.data.as_slice());
                }
                Some(lsh)
            };

        self.bow = self.vocabulary.clone().map(|vocabulary| {
            let mut bow = BowDatabase::new(vocabulary);
            for image in &self.images {
                let bytes: Vec<&[u8]> = image
                    .descriptors
                    .iter()
                    .map(|d| d.data.as_slice())
                    .collect();
                bow.add(image.id, &bytes);
            }
            bow.build();
            bow
        });

        self.descriptors = flat;
        self.descriptor_index = index;
        self.spreads = landmark_spreads(&self.landmarks, &self.images);
        self.built = true;
    }

    /// Number of database images.
    pub fn len(&self) -> usize {
        self.images.len()
    }

    /// Whether the database holds no images.
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// Whether [`Database::build`] has run since the last modification.
    pub fn is_built(&self) -> bool {
        self.built
    }

    /// Image identifiers in insertion order.
    pub fn image_ids(&self) -> Vec<usize> {
        self.images.iter().map(|image| image.id).collect()
    }

    /// The flat descriptor table and its per-entry origin, parallel to each other.
    ///
    /// Empty until [`Database::build`] has run.
    pub fn descriptor_index(&self) -> &[DescriptorRef] {
        &self.descriptor_index
    }

    /// The flat concatenation of every image's descriptors.
    pub fn descriptors(&self) -> &Descriptors {
        &self.descriptors
    }

    /// Number of landmarks.
    pub fn landmark_count(&self) -> usize {
        self.landmarks.len()
    }

    /// The landmark at `index`, if any.
    pub fn landmark(&self, index: usize) -> Option<&Landmark> {
        self.landmarks.get(index)
    }

    /// The covariance of a landmark's position if each ray that sees it were off by one
    /// radian: along the rays it is large where they are nearly parallel. Zero before a build,
    /// and for landmarks whose images leave it open or have no pose.
    pub(crate) fn landmark_spread(&self, index: usize) -> Matrix3<f64> {
        self.spreads.get(index).copied().unwrap_or_default()
    }

    /// Every landmark, in insertion order.
    pub fn landmarks(&self) -> &[Landmark] {
        &self.landmarks
    }

    /// Every image, in insertion order.
    pub fn images(&self) -> &[DatabaseImage] {
        &self.images
    }

    /// The image with the given `id`, if present.
    pub fn image(&self, id: usize) -> Option<&DatabaseImage> {
        self.id_to_index.get(&id).and_then(|&i| self.images.get(i))
    }

    /// The vocabulary backing retrieval, if one was supplied.
    pub fn vocabulary(&self) -> Option<&Vocabulary> {
        self.vocabulary.as_ref()
    }

    /// The BoW inverted index, present only after [`Database::build`] with a vocabulary.
    pub fn bow_index(&self) -> Option<&BowDatabase> {
        self.bow.as_ref()
    }

    /// The LSH index over the flat descriptors, present only after a build with
    /// at least one non-empty binary descriptor.
    pub fn lsh_index(&self) -> Option<&LshIndex> {
        self.lsh.as_ref()
    }

    /// Rank images by how many query descriptors each one can match.
    ///
    /// For binary descriptors the count is the number of query descriptors whose
    /// nearest descriptor *within that image* lies within a Hamming threshold of
    /// `25%` of the descriptor length. No such fixed threshold separates SIFT
    /// descriptors, so for those it is the number that pass Lowe's ratio test at
    /// 0.8, by L2 distance. Images with a non-zero count are returned
    /// best-first with ties broken by ascending image id, truncated to `k`.
    ///
    /// This is the fallback retrieval path used when no vocabulary is available.
    /// It returns an empty vector for an empty query, an empty database or `k == 0`.
    pub fn rank_by_descriptor_matches(&self, query: &Descriptors, k: usize) -> Vec<usize> {
        if k == 0 || query.is_empty() || self.images.is_empty() {
            return Vec::new();
        }

        let dim_bytes = self
            .images
            .iter()
            .flat_map(|image| image.descriptors.iter())
            .map(|d| d.data.len())
            .max()
            .unwrap_or(0);
        let threshold = ((dim_bytes * 8) / 4) as u32;
        let kind = DescriptorKind::of(query);
        let matcher = Matcher::new(kind.match_type()).with_ratio_test(0.8);

        let mut ranked: Vec<(usize, usize)> = self
            .images
            .par_iter()
            .map(|image| {
                let matches = matcher.match_descriptors(query, &image.descriptors).matches;
                let near = |m: &&FeatureMatch| {
                    kind == DescriptorKind::Float || m.distance <= threshold as f32
                };
                (image.id, matches.iter().filter(near).count())
            })
            .collect();

        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.retain(|&(_, count)| count > 0);
        ranked.truncate(k);
        ranked.into_iter().map(|(id, _)| id).collect()
    }
}

/// Below this ratio between what is known of a landmark in its least and in its most certain
/// direction, the first is open. Two rays reach it at an angle of 0.004 degrees.
const LEAST_RATIO: f64 = 1e-9;

/// The covariance of each landmark for ray errors of one radian. A ray from `c` with the
/// direction `d` fixes the point across it, `I - d d^T`, the less the farther it is.
fn landmark_spreads(landmarks: &[Landmark], images: &[DatabaseImage]) -> Vec<Matrix3<f64>> {
    let mut information = vec![Matrix3::zeros(); landmarks.len()];
    for image in images {
        let Some(pose) = &image.pose else { continue };
        let centre = -(pose.rotation.inverse() * pose.translation);
        for &index in image.landmarks.iter().flatten() {
            let Some(landmark) = landmarks.get(index) else {
                continue;
            };
            let ray = landmark.position.coords - centre;
            let squared = ray.norm_squared();
            if squared > 0.0 {
                information[index] +=
                    (Matrix3::identity() - ray * ray.transpose() / squared) / squared;
            }
        }
    }
    information
        .into_iter()
        .map(|m| {
            // Rounding makes the depth from one ray, or from several with the same
            // direction, look known: the inverse would be noise.
            let sizes = m.symmetric_eigenvalues();
            let known = sizes.min() > LEAST_RATIO * sizes.max();
            let inverse = if known { m.cholesky() } else { None };
            inverse.map_or(Matrix3::zeros(), |c| c.inverse())
        })
        .collect()
}

/// Build a [`DatabaseImage`] skeleton from a COLMAP text-model image.
///
/// COLMAP's text model stores 2D observations and their `POINT3D_ID`s but no
/// descriptors, so the returned image has empty [`DatabaseImage::descriptors`];
/// callers fill them from the pixels. `landmark_of` maps a COLMAP
/// `POINT3D_ID` to this database's landmark index; observations with id `-1`
/// (un-triangulated) or ids missing from the map become `None`.
///
/// The pose is converted: [`cv_io::datasets::colmap::Image::pose`] is
/// camera-to-world, whereas [`DatabaseImage::pose`] is the world-to-camera pose
/// the rest of this crate uses, so the COLMAP pose is inverted here. Copying it
/// through unchanged left the field holding the opposite transform for every
/// non-identity pose (its rotation mapped camera axes into the world and its
/// translation was the camera centre rather than `-R * C`).
pub fn database_image_from_colmap(
    image: &cv_io::datasets::colmap::Image,
    landmark_of: &HashMap<u64, usize>,
) -> DatabaseImage {
    let keypoints: Vec<KeyPoint> = image
        .points2d
        .iter()
        .map(|p| KeyPoint::new(p.x, p.y))
        .collect();
    let landmarks: Vec<Option<usize>> = image
        .points2d
        .iter()
        .map(|p| {
            if p.point3d_id < 0 {
                None
            } else {
                landmark_of.get(&(p.point3d_id as u64)).copied()
            }
        })
        .collect();

    DatabaseImage {
        id: image.id as usize,
        pose: Some(image.pose.inverse()),
        keypoints,
        descriptors: Descriptors::new(),
        landmarks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;

    fn seen_from(centres: &[Vector3<f64>]) -> Matrix3<f64> {
        let mut database = Database::new(None);
        database.add_landmark(Landmark {
            position: Point3::new(0.0, 0.0, 4.0),
            descriptors: vec![],
        });
        for (id, centre) in centres.iter().enumerate() {
            database.add_image(DatabaseImage {
                id,
                pose: Some(Pose::new(Matrix3::identity(), -centre)),
                keypoints: vec![KeyPoint::new(0.0, 0.0)],
                descriptors: Descriptors::new(),
                landmarks: vec![Some(0)],
            });
        }
        database.build();
        database.landmark_spread(0)
    }

    /// Two cameras `b` to either side of a point at depth `d`, `r` away from it, know it
    /// with the variances `r^4 / 2 d^2` across, `r^2 / 2` up and `r^4 / 2 b^2` in depth.
    #[test]
    fn spread_of_a_point_between_two_cameras() {
        let (b, d) = (0.5_f64, 4.0_f64);
        let square = b * b + d * d;
        let spread = seen_from(&[Vector3::new(b, 0.0, 0.0), Vector3::new(-b, 0.0, 0.0)]);
        let expected = Matrix3::from_diagonal(&Vector3::new(
            square * square / (2.0 * d * d),
            square / 2.0,
            square * square / (2.0 * b * b),
        ));
        assert!(
            (spread - expected).norm() < 1e-9 * expected.norm(),
            "{spread}"
        );
    }

    /// One ray leaves the depth open, as does a camera at the point itself.
    #[test]
    fn an_open_depth_counts_as_exact() {
        assert_eq!(seen_from(&[Vector3::zeros()]), Matrix3::zeros());
        // Here rounding leaves a small positive depth information.
        for i in 0..50 {
            let centre = Vector3::new(0.1 * i as f64, 0.07 * i as f64 - 1.0, 0.0);
            assert_eq!(seen_from(&[centre]), Matrix3::zeros(), "{centre}");
            assert_eq!(seen_from(&[centre; 3]), Matrix3::zeros(), "{centre}");
        }
        assert_eq!(seen_from(&[Vector3::new(0.0, 0.0, 4.0)]), Matrix3::zeros());
        assert_eq!(seen_from(&[]), Matrix3::zeros());
    }
}
