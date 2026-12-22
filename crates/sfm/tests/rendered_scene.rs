//! Structure from motion from rendered images: detection, matching, mapping and
//! refinement, compared with the exact camera poses.

#[path = "common/rendered.rs"]
mod rendered;

use cv_calib3d::TwoViewModel;
use cv_core::{CpuTensor, Descriptors, Pose, TensorShape};
use cv_features::Sift;
use cv_hal::{compute::ComputeDevice, cpu::CpuBackend};
use cv_sfm::{MapperConfig, Mapping, View, map_views};
use image::GrayImage;
use rendered::*;

type Detector = fn(&GrayImage) -> Descriptors;

fn sift(img: &GrayImage) -> Descriptors {
    let shape = TensorShape::new(1, img.height() as usize, img.width() as usize);
    let image = CpuTensor::from_vec(img.as_raw().clone(), shape).unwrap();
    let cpu = CpuBackend::new().unwrap();
    Sift::new()
        .detect_and_compute(&ComputeDevice::Cpu(&cpu), &image)
        .unwrap()
        .1
}

fn orb(img: &GrayImage) -> Descriptors {
    cv_features::orb::orb_detect_and_compute(img, 2000).1
}

/// Render `scene` from every pose and map the images.
fn map(scene: &[Rect], poses: &[Pose], detect: Detector) -> (Mapping, PoseError) {
    let k = camera();
    let views: Vec<View> = poses
        .iter()
        .map(|pose| {
            let image = render(scene, pose, &k);
            View::from_descriptors(detect(&image), image.width(), image.height())
        })
        .collect();
    let mapping = map_views(&views, &k, &MapperConfig::default());
    let error = pose_error(&mapping.reconstruction.cameras, poses);
    (mapping, error)
}

/// SIFT descriptors are compared by L2 distance. Under the Hamming distance
/// none of these views had a match and nothing was mapped.
#[test]
fn sift_maps_an_orbit() {
    let poses = orbit(6, 14.0);
    let (mapping, error) = map(&room(), &poses, sift);
    assert_eq!(mapping.report.registered, 6);
    assert!(
        mapping.report.num_points > 2000,
        "{}",
        mapping.report.num_points
    );
    // Metres, in a room 10 m wide.
    assert!(error.centre_rmse < 0.005, "{error:?}");
    assert!(error.worst_rotation_deg < 0.15, "{error:?}");
}

#[test]
fn orb_maps_an_orbit() {
    let poses = orbit(6, 14.0);
    let (mapping, error) = map(&room(), &poses, orb);
    assert_eq!(mapping.report.registered, 6);
    assert!(error.centre_rmse < 0.1, "{error:?}");
}

/// Every point lies on one wall. An 8-point essential matrix has no unique
/// answer there: this map used to have its cameras 0.93 m and 40 degrees off.
#[test]
fn a_wall_is_recognised_and_mapped() {
    let poses = wall_scan(8);
    for detect in [orb as Detector, sift] {
        let (mapping, error) = map(&wall(), &poses, detect);
        assert_eq!(mapping.report.registered, 8);
        // Neighbours far apart can lose so many matches that chance decides.
        let r = &mapping.report;
        assert!(
            r.pairs_planar + 1 >= r.pairs_verified,
            "{} of {}",
            r.pairs_planar,
            r.pairs_verified
        );
        assert!(error.centre_rmse < 0.02, "{error:?}");
        assert!(error.worst_rotation_deg < 0.6, "{error:?}");
    }
}

/// The first four views turn on the spot. They must not seed the map, and the
/// views that move give it its scale. ORB used to be 0.36 m and 18 degrees off.
#[test]
fn a_turning_camera_is_recognised_and_does_not_seed() {
    let poses = pan_then_move(4, 6);
    let (mapping, error) = map(&room(), &poses, orb);
    for pair in &mapping.report.pair_model_diagnostics {
        assert_eq!(
            pair.motion == TwoViewModel::PureRotation,
            pair.b < 4,
            "{pair:?}"
        );
    }
    let (_, second) = mapping.report.seed.expect("a seed");
    assert!(second >= 4, "seeded with {:?}", mapping.report.seed);
    assert_eq!(mapping.report.registered, 10);
    assert!(error.centre_rmse < 0.02, "{error:?}");
    assert!(error.worst_rotation_deg < 1.0, "{error:?}");
}

/// Prints one line per scene and detector. Run with `--ignored --nocapture`.
#[test]
#[ignore = "report"]
fn report() {
    for (name, scene, poses) in [
        ("orbit, 8 deg", room(), orbit(10, 8.0)),
        ("orbit, 14 deg", room(), orbit(8, 14.0)),
        ("orbit, 20 deg", room(), orbit(7, 20.0)),
        ("wall", wall(), wall_scan(8)),
        ("turn, then move", room(), pan_then_move(4, 6)),
    ] {
        for (detector, detect) in [("ORB", orb as Detector), ("SIFT", sift)] {
            let start = std::time::Instant::now();
            let (mapping, e) = map(&scene, &poses, detect);
            let r = &mapping.report;
            println!(
                "{name} {detector}: {}/{} views, {} points, centre {:.4} m, rotation {:.3} deg, planar {}/{}, {:.1?}",
                r.registered,
                poses.len(),
                r.num_points,
                e.centre_rmse,
                e.worst_rotation_deg,
                r.pairs_planar,
                r.pairs_verified,
                start.elapsed()
            );
        }
    }
}
