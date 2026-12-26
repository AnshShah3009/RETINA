//! Localization from rendered images: detection, retrieval, matching and pose,
//! compared with the exact query poses.

#[path = "../../sfm/tests/common/rendered.rs"]
mod rendered;

use cv_core::{CpuTensor, Descriptors, KeyPoint, Pose, TensorShape};
use cv_features::Sift;
use cv_hal::{compute::ComputeDevice, cpu::CpuBackend};
use cv_localization::{Database, DatabaseImage, Landmark, Localizer, LocalizerConfig, Vocabulary};
use image::GrayImage;
use nalgebra::Point3;
use rendered::*;

type Detector = fn(&GrayImage) -> Descriptors;

fn sift_with(img: &GrayImage, n_features: usize) -> Descriptors {
    let shape = TensorShape::new(1, img.height() as usize, img.width() as usize);
    let image = CpuTensor::from_vec(img.as_raw().clone(), shape).unwrap();
    let cpu = CpuBackend::new().unwrap();
    let detector = Sift {
        n_features,
        ..Sift::new()
    };
    detector
        .detect_and_compute(&ComputeDevice::Cpu(&cpu), &image)
        .unwrap()
        .1
}

fn sift(img: &GrayImage) -> Descriptors {
    sift_with(img, 1000)
}

/// So few features that neighbouring images share a handful.
fn sparse_sift(img: &GrayImage) -> Descriptors {
    sift_with(img, 120)
}

fn orb(img: &GrayImage) -> Descriptors {
    cv_features::orb::orb_detect_and_compute(img, 1000).1
}

fn sparse_orb(img: &GrayImage) -> Descriptors {
    cv_features::orb::orb_detect_and_compute(img, 200).1
}

fn keypoints(descriptors: &Descriptors) -> Vec<KeyPoint> {
    descriptors.iter().map(|d| d.keypoint).collect()
}

/// A database of the room seen from `poses`. Every keypoint has a landmark: the
/// surface point its ray hits, as a depth camera would give.
fn database(poses: &[Pose], detect: Detector, words: Option<usize>) -> Database {
    let (scene, k) = (room(), camera());
    let mut landmarks = Vec::new();
    let images: Vec<DatabaseImage> = poses
        .iter()
        .enumerate()
        .map(|(id, pose)| {
            let descriptors = detect(&render(&scene, pose, &k));
            let caster = Caster::new(&scene, pose, &k);
            let of_keypoint = descriptors
                .iter()
                .map(|d| {
                    let (point, _) = caster.cast(d.keypoint.x, d.keypoint.y)?;
                    landmarks.push(Landmark {
                        position: Point3::from(point),
                        descriptors: vec![d.clone()],
                    });
                    Some(landmarks.len() - 1)
                })
                .collect();
            DatabaseImage {
                id,
                pose: Some(*pose),
                keypoints: keypoints(&descriptors),
                descriptors,
                landmarks: of_keypoint,
            }
        })
        .collect();
    let vocabulary = words.map(|words| {
        let pool: Vec<Vec<u8>> = images
            .iter()
            .flat_map(|image| image.descriptors.iter().map(|d| d.data.clone()))
            .collect();
        Vocabulary::train(&pool, words, 5, 1)
    });
    let mut out = Database::new(vocabulary);
    for landmark in landmarks {
        out.add_landmark(landmark);
    }
    for image in images {
        out.add_image(image);
    }
    out.build();
    out
}

/// `n` queries between the database cameras, nearer to the scene and farther.
fn queries(n: usize) -> Vec<Pose> {
    (0..n)
        .map(|i| {
            let (radius, height) = [(4.2, -0.4), (3.2, 0.1), (5.4, -1.1)][i % 3];
            let side = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
            let angle = (45.0 * side).to_radians();
            look_at(
                [radius * angle.sin(), height, 3.2 - radius * angle.cos()],
                [0.6 * side, 0.3, 3.2],
            )
        })
        .collect()
}

/// Medians over the localized queries, and how many there were.
#[derive(Debug)]
struct Summary {
    localized: usize,
    /// Within 5 cm and 1 degree of the truth.
    correct: usize,
    inliers: usize,
    centre_m: f64,
    worst_centre_m: f64,
    rotation_deg: f64,
    ms: f64,
}

impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "{} localized, {} correct, {} inliers, {:.4} m (worst {:.4}), {:.3} degrees, {:.1} ms",
            self.localized,
            self.correct,
            self.inliers,
            self.centre_m,
            self.worst_centre_m,
            self.rotation_deg,
            self.ms
        )
    }
}

fn localize(db: &Database, queries: &[Pose], detect: Detector, config: LocalizerConfig) -> Summary {
    let (scene, k) = (room(), camera());
    let localizer = Localizer::new(db, config);
    let (mut inliers, mut centre, mut rotation, mut ms) = (vec![], vec![], vec![], vec![]);
    let mut correct = 0;
    for pose in queries {
        let descriptors = detect(&render(&scene, pose, &k));
        let start = std::time::Instant::now();
        let result = localizer.localize(&keypoints(&descriptors), &descriptors, &k);
        ms.push(start.elapsed().as_secs_f64() * 1e3);
        let Some(result) = result else { continue };
        let off = (result.pose.inverse().translation - pose.inverse().translation).norm();
        let turn = angle_deg(&result.pose.rotation_matrix(), &pose.rotation_matrix());
        correct += usize::from(off < 0.05 && turn < 1.0);
        inliers.push(result.inliers);
        centre.push(off);
        rotation.push(turn);
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    inliers.sort_unstable();
    Summary {
        localized: inliers.len(),
        correct,
        inliers: inliers.get(inliers.len() / 2).copied().unwrap_or(0),
        centre_m: median(&mut centre),
        worst_centre_m: centre.last().copied().unwrap_or(f64::NAN),
        rotation_deg: median(&mut rotation),
        ms: median(&mut ms),
    }
}

/// SIFT is matched by L2 distance, with and without a vocabulary. By Hamming
/// distance the same queries keep fewer than 80 inliers.
#[test]
fn sift_queries_are_localized() {
    let queries = queries(5);
    for words in [None, Some(100)] {
        let db = database(&orbit(6, 16.0), sift, words);
        assert!(db.lsh_index().is_none(), "bits of SIFT say nothing");
        let s = localize(&db, &queries, sift, LocalizerConfig::default());
        assert_eq!(s.correct, 5, "{s:?}");
        assert!(s.inliers > 200, "{s:?}");
        assert!(s.centre_m < 0.01, "{s:?}");
    }
}

#[test]
fn orb_queries_are_localized() {
    let db = database(&orbit(6, 16.0), orb, None);
    assert!(db.lsh_index().is_some());
    let s = localize(&db, &queries(5), orb, LocalizerConfig::default());
    assert_eq!(s.correct, 5, "{s:?}");
}

/// Prints one line per detector and retrieval. Run with `--ignored --nocapture`.
#[test]
#[ignore = "report"]
fn report() {
    let queries = queries(21);
    let pooled = LocalizerConfig::default();
    let alone = LocalizerConfig {
        pooled_views: 1,
        rematch_radius: 0.0,
        ..pooled
    };
    let pool_only = LocalizerConfig {
        rematch_radius: 0.0,
        ..pooled
    };
    for (name, detect) in [
        ("ORB, 1000 features", orb as Detector),
        ("SIFT, 1000 features", sift),
        ("ORB, 200 features", sparse_orb),
        ("SIFT, 120 features", sparse_sift),
    ] {
        for words in [None, Some(200)] {
            let db = database(&orbit(8, 14.0), detect, words);
            for (how, config) in [
                ("alone", alone),
                ("pool", pool_only),
                ("pool+rematch", pooled),
            ] {
                let s = localize(&db, &queries, detect, config);
                println!("{name}, vocabulary {words:?}, {how}: {s}");
            }
        }
    }
}
