//! Maps from rendered photos of cameras that nobody calibrated, compared with the exact
//! cameras and poses.

#[path = "common/rendered.rs"]
mod rendered;

use cv_core::{
    CameraIntrinsics, CpuTensor, Descriptors, Distortion, PinholeModel, Pose, TensorShape,
};
use cv_features::Sift;
use cv_hal::{compute::ComputeDevice, cpu::CpuBackend};
use cv_sfm::{CameraRefinement, MapperConfig, PairSelection, PhotoConfig, View, map_photos};
use image::GrayImage;
use rendered::*;

fn sift(img: &GrayImage) -> Descriptors {
    let shape = TensorShape::new(1, img.height() as usize, img.width() as usize);
    let image = CpuTensor::from_vec(img.as_raw().clone(), shape).unwrap();
    let cpu = CpuBackend::new().unwrap();
    let (_, found) = Sift::new()
        .detect_and_compute(&ComputeDevice::Cpu(&cpu), &image)
        .unwrap();
    found
}

fn photo(pose: &Pose, camera: &PinholeModel) -> View {
    let image = render_through(&room(), pose, camera);
    View::from_descriptors(sift(&image), image.width(), image.height())
}

fn lens(focal: f64, (width, height): (u32, u32), k1: f64, k2: f64) -> PinholeModel {
    let center = |side: u32| 0.5 * (f64::from(side) - 1.0);
    PinholeModel::new(
        CameraIntrinsics::new(focal, focal, center(width), center(height), width, height),
        Distortion::new(k1, k2, 0.0, 0.0, 0.0),
    )
}

/// How far a pixel is from where the other camera sees its direction, in the worst case
/// over the image.
fn worst_pixel(found: &PinholeModel, truth: &PinholeModel) -> f64 {
    let k = &truth.intrinsics;
    let mut worst = 0.0f64;
    for (i, j) in (0..=8).flat_map(|i| (0..=8).map(move |j| (f64::from(i), f64::from(j)))) {
        let (x, y) = (
            0.125 * i * f64::from(k.width),
            0.125 * j * f64::from(k.height),
        );
        let (a, b) = truth
            .distortion
            .remove((x - k.cx) / k.fx, (y - k.cy) / k.fy);
        let (a, b) = found.distortion.apply(a, b);
        let k = &found.intrinsics;
        worst = worst.max((a * k.fx + k.cx - x).hypot(b * k.fy + k.cy - y));
    }
    worst
}

/// Nothing is known but the images. The usual focal length would be 576 pixels.
#[test]
fn an_unknown_camera_is_found_with_the_map() {
    let truth = lens(420.0, (480, 360), -0.18, 0.04);
    let poses = orbit(8, 14.0);
    let views: Vec<View> = poses.iter().map(|pose| photo(pose, &truth)).collect();
    let found = map_photos(&views, &[0; 8], &[None], &PhotoConfig::default()).unwrap();
    assert!(found.converged, "{} rounds", found.rounds);
    let error = pose_error(&found.mapping.reconstruction.cameras, &poses);
    println!("{:?} {error:?} {} rounds", found.cameras[0], found.rounds);
    assert_eq!(found.mapping.reconstruction.len(), 8);
    assert!(
        worst_pixel(&found.cameras[0], &truth) < 1.0,
        "{:?}",
        found.cameras[0]
    );
    assert!(error.centre_rmse < 0.005, "{error:?}");
    assert!(error.worst_rotation_deg < 0.15, "{error:?}");
}

/// Two cameras of different size, focal length and lens take turns.
#[test]
fn photos_of_two_cameras_make_one_map() {
    let truth = [
        lens(420.0, (480, 360), -0.18, 0.04),
        lens(700.0, (640, 480), 0.06, 0.0),
    ];
    let poses = orbit(10, 10.0);
    let camera_of: Vec<usize> = (0..poses.len()).map(|i| i % 2).collect();
    let views: Vec<View> = (poses.iter().zip(&camera_of))
        .map(|(pose, &camera)| photo(pose, &truth[camera]))
        .collect();
    let found = map_photos(&views, &camera_of, &[None; 2], &PhotoConfig::default()).unwrap();
    let error = pose_error(&found.mapping.reconstruction.cameras, &poses);
    println!("{:?} {error:?} {} rounds", found.cameras, found.rounds);
    assert!(found.converged, "{} rounds", found.rounds);
    assert_eq!(found.mapping.reconstruction.len(), 10);
    for (found, truth) in found.cameras.iter().zip(&truth) {
        assert!(worst_pixel(found, truth) < 1.5, "{found:?}");
    }
    assert!(error.centre_rmse < 0.005, "{error:?}");
    assert!(error.worst_rotation_deg < 0.15, "{error:?}");

    // The same with cameras that are known: one round, and nothing changes.
    let known = truth.map(Some);
    let config = PhotoConfig {
        refine: CameraRefinement::None,
        ..PhotoConfig::default()
    };
    let found = map_photos(&views, &camera_of, &known, &config).unwrap();
    assert_eq!((found.rounds, found.converged), (1, true));
    assert_eq!(found.mapping.reconstruction.len(), 10);
    for (found, truth) in found.cameras.iter().zip(&truth) {
        assert_eq!(found.intrinsics.fx, truth.intrinsics.fx);
        assert_eq!(found.distortion.k1, truth.distortion.k1);
    }
    let error = pose_error(&found.mapping.reconstruction.cameras, &poses);
    assert!(error.centre_rmse < 0.005, "{error:?}");
}

/// Photos in no order: with a window over their numbers the map falls apart.
#[test]
fn photos_need_no_order() {
    let camera = lens(420.0, (480, 360), 0.0, 0.0);
    let ordered = orbit(12, 11.0);
    let poses: Vec<Pose> = (0..12).map(|i| ordered[i * 5 % 12]).collect();
    let views: Vec<View> = poses.iter().map(|pose| photo(pose, &camera)).collect();
    for pair_selection in [
        PairSelection::Exhaustive,
        PairSelection::Retrieval {
            vocab_size: 500,
            neighbours: 4,
            seed: 0,
        },
    ] {
        let config = PhotoConfig {
            mapper: MapperConfig {
                pair_selection,
                ..MapperConfig::for_sift()
            },
            refine: CameraRefinement::None,
            ..PhotoConfig::default()
        };
        let found = map_photos(&views, &[0; 12], &[Some(camera)], &config).unwrap();
        let map = &found.mapping.reconstruction;
        assert_eq!(map.len(), 12, "{:?}", config.mapper.pair_selection);
        let error = pose_error(&map.cameras, &poses);
        assert!(error.centre_rmse < 0.005, "{error:?}");
    }
}

#[test]
fn wrong_input_is_an_error() {
    let camera = lens(420.0, (480, 360), 0.0, 0.0);
    let view = |width| View::new(Vec::new(), Descriptors::new(), width, 360);
    let views = [view(480), view(640)];
    let config = PhotoConfig::default();
    let mut tangential = camera;
    tangential.distortion.p1 = 0.01;
    let mut without_focal = camera;
    without_focal.intrinsics.fx = 0.0;
    for (camera_of, cameras) in [
        (vec![0], vec![Some(camera)]),
        (vec![0, 1], vec![Some(camera)]),
        // Two sizes, one unknown camera.
        (vec![0, 0], vec![None]),
        (vec![0, 0], vec![Some(tangential)]),
        (vec![0, 0], vec![Some(without_focal)]),
    ] {
        assert!(map_photos(&views, &camera_of, &cameras, &config).is_err());
    }
    let found = map_photos(&views, &[0, 1], &[None, Some(camera)], &config).unwrap();
    assert!(found.mapping.reconstruction.is_empty() && !found.converged);
    assert!(
        map_photos(&[], &[], &[], &config)
            .unwrap()
            .mapping
            .reconstruction
            .is_empty()
    );
}
