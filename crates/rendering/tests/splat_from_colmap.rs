//! From a COLMAP folder to a trained splat scene, on photographs that were ray
//! traced, so the cameras, the images and the surfaces are known exactly.

mod ball_scene;

use ball_scene::{
    camera, colmap_images, image_name, photograph, pinhole_ray, poses, surface_points, write_folder,
};
use cv_core::{Distortion, FisheyeDistortion, LensModel};
use cv_io::datasets::colmap;
use cv_rendering::gaussian_splatting::{
    ColmapSceneOptions, GaussianCloud, SceneTrainingConfig, SplatScene, View, ViewScore,
    read_ply_gaussian_cloud, score_views, train_scene, write_ply_gaussian_cloud,
};
use nalgebra::{Point3, Vector3};
use std::path::Path;

const SIZE: [u32; 2] = [48, 36];
const K: [f64; 4] = [50.0, 52.0, 25.0, 17.0];

fn all_views() -> ColmapSceneOptions {
    ColmapSceneOptions {
        test_every: 0,
        ..Default::default()
    }
}

#[test]
fn folder_becomes_cameras_images_and_points() {
    let dir = tempfile::tempdir().unwrap();
    write_folder(dir.path(), SIZE, K, 9, 40);
    let scene = SplatScene::from_colmap(dir.path(), &ColmapSceneOptions::default()).unwrap();

    let names = |views: &[View]| views.iter().map(|v| v.name.clone()).collect::<Vec<_>>();
    assert_eq!(names(&scene.test), [image_name(0), image_name(8)]);
    assert_eq!(
        names(&scene.train),
        (1..8).map(image_name).collect::<Vec<_>>()
    );

    // The rasterizer counts from the centre of the first pixel, COLMAP from its
    // corner: a point lands half a pixel lower in the rasterizer.
    let pose = poses(9)[3];
    let point = Point3::new(0.3, -0.2, 0.1);
    let p = pose.inverse().transform_point(&point);
    let expected = [K[0] * p.x / p.z + K[2] - 0.5, K[1] * p.y / p.z + K[3] - 0.5];
    let c = &scene.train[2].camera;
    let q = c.view_matrix * point.cast::<f32>().to_homogeneous();
    let found = [c.focal_length * q.x / q.z + c.cx, c.fy * q.y / q.z + c.cy];
    for (e, f) in expected.iter().zip(found) {
        assert!((e - f64::from(f)).abs() < 1e-4, "{f} instead of {e}");
    }

    // The unit of the model is arbitrary, so the depth range follows its size.
    for view in scene.train.iter().chain(&scene.test) {
        let (near, far) = (0.01 * scene.extent(), 100.0 * scene.extent());
        assert_eq!((view.camera.near, view.camera.far), (near, far));
        // z / w is -1 at the near plane and 1 at the far one.
        let projection = view.camera.projection_matrix;
        for (z, end) in [(near, -1.0), (far, 1.0)] {
            let clip = -projection[(2, 2)] * z + projection[(2, 3)];
            assert!((clip / z - end).abs() < 1e-3, "{} at {z}", clip / z);
        }
    }

    assert_eq!(scene.points.points.len(), 40);
    let color = scene.points.colors.as_ref().unwrap()[4];
    let expected = surface_points(40)[4].color;
    assert_eq!(
        [color.x, color.y, color.z].map(|v| (v * 255.0).round() as u8),
        expected
    );

    // Radius as in getNerfppNorm of the reference, over the training cameras.
    let centers: Vec<Vector3<f64>> = (1..8).map(|i| poses(9)[i].translation).collect();
    let mean = centers.iter().sum::<Vector3<f64>>() / 7.0;
    let radius = centers
        .iter()
        .map(|c| (c - mean).norm())
        .fold(0.0, f64::max)
        * 1.1;
    assert!((f64::from(scene.extent()) - radius).abs() < 1e-5);
}

#[test]
fn binary_model_beside_the_photographs_reads_the_same() {
    let dir = tempfile::tempdir().unwrap();
    write_folder(dir.path(), SIZE, K, 3, 10);
    let text = SplatScene::from_colmap(dir.path(), &all_views()).unwrap();

    let binary = tempfile::tempdir().unwrap();
    let file = |name: &str| binary.path().join(name);
    colmap::write_cameras_binary(file("cameras.bin"), &[camera("PINHOLE", SIZE, &K)]).unwrap();
    colmap::write_images_binary(file("images.bin"), &colmap_images(&poses(3))).unwrap();
    colmap::write_points3d_binary(file("points3D.bin"), &surface_points(10)).unwrap();
    let options = ColmapSceneOptions {
        images: Some(dir.path().join("images")),
        ..all_views()
    };
    let scene = SplatScene::from_colmap(binary.path(), &options).unwrap();
    assert_eq!(scene.train.len(), 3);
    for (a, b) in scene.train.iter().zip(&text.train) {
        assert_eq!(a.pixels, b.pixels);
        assert!((a.camera.view_matrix - b.camera.view_matrix).norm() < 1e-6);
    }
}

/// Since COLMAP 3.12 the pose of a photograph is that of its frame. A tool that
/// moves the frames may leave the old poses in `images.bin`.
#[test]
fn poses_come_from_the_frames() {
    let dir = tempfile::tempdir().unwrap();
    write_folder(dir.path(), SIZE, K, 3, 10);
    let text = SplatScene::from_colmap(dir.path(), &all_views()).unwrap();

    let binary = tempfile::tempdir().unwrap();
    let model = colmap::Model {
        cameras: vec![camera("PINHOLE", SIZE, &K)],
        images: colmap_images(&poses(3)),
        points: surface_points(10),
        ..Default::default()
    };
    model.write_binary(binary.path()).unwrap();
    let mut images = model.images;
    images.rotate_left(1);
    let stale: Vec<_> = images.iter().map(|image| image.pose).collect();
    images.rotate_right(1);
    for (image, pose) in images.iter_mut().zip(stale) {
        image.pose = pose;
    }
    colmap::write_images_binary(binary.path().join("images.bin"), &images).unwrap();

    let options = ColmapSceneOptions {
        images: Some(dir.path().join("images")),
        ..all_views()
    };
    let scene = SplatScene::from_colmap(binary.path(), &options).unwrap();
    for (a, b) in scene.train.iter().zip(&text.train) {
        assert!((a.camera.view_matrix - b.camera.view_matrix).norm() < 1e-6);
    }
}

/// Mean absolute difference, in grey levels, of the valid pixels of a view and
/// an image, leaving out the pixels at the outline of the ball and the floor.
fn difference(view: &View, truth: &image::RgbImage) -> f64 {
    let (w, h) = truth.dimensions();
    assert_eq!((view.camera.width, view.camera.height), (w, h));
    let at = |x: u32, y: u32| truth.get_pixel(x, y).0.map(f64::from);
    let step = |a: [f64; 3], b: [f64; 3]| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f64::max);
    let (mut sum, mut count) = (0.0, 0);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = (y * w + x) as usize;
            let here = at(x, y);
            let neighbours = [at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1)];
            let is_edge = neighbours.iter().any(|&n| step(n, here) > 25.0);
            if is_edge || view.valid.as_ref().is_some_and(|valid| !valid[i]) {
                continue;
            }
            sum += step(view.pixels[i].map(f64::from), here);
            count += 1;
        }
    }
    assert!(count > (w * h / 2) as i32, "only {count} pixels compared");
    sum / f64::from(count)
}

/// A folder whose photographs were taken through a lens must give the images
/// and cameras of a pinhole.
fn check_lens<L: LensModel>(model: &str, params: &[f64], lens: L) {
    let size = [96, 72];
    let k = [100.0, 104.0, 49.0, 35.0];
    let dir = tempfile::tempdir().unwrap();
    write_folder(dir.path(), size, k, 2, 10);
    let sparse = dir.path().join("sparse/0");
    colmap::write_cameras_text(sparse.join("cameras.txt"), &[camera(model, size, params)]).unwrap();
    for (i, pose) in poses(2).iter().enumerate() {
        let ray = |u: f64, v: f64| {
            let (x, y) = lens
                .undistort((u - k[2]) / k[0], (v - k[3]) / k[1])
                .unwrap();
            Vector3::new(x, y, 1.0)
        };
        let photo = photograph(pose, size, ray);
        photo
            .save(dir.path().join("images").join(image_name(i)))
            .unwrap();
    }

    let scene = SplatScene::from_colmap(dir.path(), &all_views()).unwrap();
    let truth = photograph(&poses(2)[1], size, pinhole_ray(k));
    let error = difference(&scene.train[1], &truth);
    let raw = image::open(dir.path().join("images").join(image_name(1)))
        .unwrap()
        .into_rgb8();
    let mut distorted = scene.train[1].clone();
    distorted.pixels = raw.pixels().map(|p| p.0).collect();
    let before = difference(&distorted, &truth);
    println!("{model}: {before:.3} grey levels before, {error:.3} after");
    assert!(error < 0.7 && before > 3.0 * error);
}

#[test]
fn lens_distortion_is_removed() {
    let [fx, fy, cx, cy] = [100.0, 104.0, 49.0, 35.0];
    check_lens(
        "OPENCV",
        &[fx, fy, cx, cy, -0.25, 0.06, 0.004, -0.003],
        Distortion::new(-0.25, 0.06, 0.004, -0.003, 0.0),
    );
    check_lens(
        "OPENCV_FISHEYE",
        &[fx, fy, cx, cy, 0.05, -0.01, 0.002, 0.0],
        FisheyeDistortion::new(0.05, -0.01, 0.002, 0.0),
    );
    check_lens(
        "FISHEYE",
        &[fx, fy, cx, cy],
        FisheyeDistortion::new(0.0, 0.0, 0.0, 0.0),
    );
}

#[test]
fn shrunk_photographs_fit_shrunk_cameras() {
    let dir = tempfile::tempdir().unwrap();
    let k = [150.0, 156.0, 75.0, 51.0];
    // 145 columns: the last one does not fill a block of 3.
    write_folder(dir.path(), [145, 108], k, 1, 10);
    let options = ColmapSceneOptions {
        downscale: 3,
        ..all_views()
    };
    let scene = SplatScene::from_colmap(dir.path(), &options).unwrap();
    let view = &scene.train[0];
    // The pattern is smooth, so the mean of a block is the coarse photograph.
    let truth = photograph(&poses(1)[0], [48, 36], pinhole_ray(k.map(|v| v / 3.0)));
    let error = difference(view, &truth);
    assert!(error < 0.7, "{error} grey levels");
    assert_eq!((view.camera.cx, view.camera.focal_length), (24.5, 50.0));

    // A photograph of another size than its camera scales the camera.
    let half = image::imageops::resize(
        &photograph(&poses(1)[0], [145, 108], pinhole_ray(k)),
        290,
        216,
        image::imageops::FilterType::Nearest,
    );
    half.save(dir.path().join("images").join(image_name(0)))
        .unwrap();
    let scene = SplatScene::from_colmap(dir.path(), &all_views()).unwrap();
    let c = &scene.train[0].camera;
    assert_eq!(
        (c.width, c.focal_length, c.fy, c.cx),
        (290, 300.0, 312.0, 149.5)
    );
}

#[test]
fn damaged_folders_are_errors() {
    let dir = tempfile::tempdir().unwrap();
    let load = |dir: &Path| SplatScene::from_colmap(dir, &all_views()).map(|_| ());
    let message = |dir: &Path| load(dir).unwrap_err().to_string();
    assert!(message(dir.path()).contains("no COLMAP model"));

    write_folder(dir.path(), SIZE, K, 2, 10);
    let cameras = dir.path().join("sparse/0/cameras.txt");
    let write = |c: colmap::Camera| colmap::write_cameras_text(&cameras, &[c]).unwrap();
    write(camera("FOV", SIZE, &[50.0, 50.0, 24.0, 18.0, 0.9]));
    assert!(message(dir.path()).contains("FOV"));
    write(colmap::Camera {
        id: 7,
        ..camera("PINHOLE", SIZE, &K)
    });
    assert!(message(dir.path()).contains("refers to camera 1"));
    write(camera("PINHOLE", SIZE, &K));
    assert!(load(dir.path()).is_ok());
    std::fs::remove_file(dir.path().join("images").join(image_name(1))).unwrap();
    assert!(message(dir.path()).contains(&image_name(1)));
}

fn mean_psnr(scores: &[ViewScore]) -> f64 {
    scores.iter().map(|s| s.psnr).sum::<f64>() / scores.len() as f64
}

/// Training must improve views it has never seen, survive the PLY file, and not
/// depend on the number of threads.
#[test]
fn training_reproduces_unseen_views() {
    let dir = tempfile::tempdir().unwrap();
    write_folder(dir.path(), SIZE, K, 16, 300);
    let scene = SplatScene::from_colmap(dir.path(), &ColmapSceneOptions::default()).unwrap();
    let mut config = SceneTrainingConfig::for_iterations(500);
    config.optimizer.densification.grad_threshold = 0.001;
    let start = GaussianCloud::from_points(&scene.points).unwrap();
    let score = |cloud: &GaussianCloud| {
        score_views(cloud, &scene.test, config.background, config.footprint_blur).unwrap()
    };
    let before = score(&start);

    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build()
            .unwrap()
            .install(|| train_scene(&scene, &config).unwrap())
    };
    let report = run(3);
    println!(
        "{} -> {} splats, test {:.2} -> {:.2} dB, SSIM {:.4} -> {:.4} and {:.4}, train {:.2} dB",
        start.num_gaussians(),
        report.cloud.num_gaussians(),
        mean_psnr(&before),
        mean_psnr(&report.test),
        before[0].ssim,
        report.test[0].ssim,
        report.test[1].ssim,
        mean_psnr(&report.train),
    );
    assert_eq!(report.losses.len(), 500);
    assert_eq!((report.train.len(), report.test.len()), (14, 2));
    assert!(mean_psnr(&report.test) > 28.0);
    assert!(mean_psnr(&report.test) > mean_psnr(&before) + 12.0);
    assert!(report.test.iter().all(|s| s.ssim > 0.94));

    let file = dir.path().join("scene.ply");
    write_ply_gaussian_cloud(&report.cloud, &file).unwrap();
    let read = score(&read_ply_gaussian_cloud(&file).unwrap());
    assert!((mean_psnr(&read) - mean_psnr(&report.test)).abs() < 1e-2);

    let again = run(1);
    assert_eq!(again.losses, report.losses);
    assert_eq!(again.test, report.test);
}

#[test]
fn unusable_scenes_and_settings_are_errors() {
    let dir = tempfile::tempdir().unwrap();
    write_folder(dir.path(), SIZE, K, 2, 10);
    let scene = SplatScene::from_colmap(dir.path(), &all_views()).unwrap();
    let config = SceneTrainingConfig::for_iterations(1);
    assert!(train_scene(&scene, &config).is_ok());

    let mut wrong = config.clone();
    wrong.ssim_weight = 1.5;
    assert!(train_scene(&scene, &wrong).is_err());
    let mut wrong = config.clone();
    wrong.optimizer.densification.densification_interval = 0;
    assert!(train_scene(&scene, &wrong).is_err());

    let mut empty = scene.clone();
    empty.train.clear();
    assert!(train_scene(&empty, &config).is_err());
    let mut empty = scene.clone();
    empty.points.points.clear();
    empty.points.colors = None;
    assert!(train_scene(&empty, &config).is_err());
    let mut unseen = scene.clone();
    unseen.train[0].camera.near = 1.01 * scene.extent();
    assert!(train_scene(&unseen, &config).is_err());
    let mut short = scene.clone();
    short.train[0].pixels.pop();
    assert!(train_scene(&short, &config).is_err());
}

/// The unit of a reconstruction is arbitrary, so it must not change the result.
#[test]
fn training_does_not_depend_on_the_unit() {
    let dir = tempfile::tempdir().unwrap();
    write_folder(dir.path(), SIZE, K, 8, 200);
    let scene = SplatScene::from_colmap(dir.path(), &all_views()).unwrap();
    let mut config = SceneTrainingConfig::for_iterations(150);
    config.optimizer.densification.grad_threshold = 0.001;
    let run = |unit: f32| {
        let mut scene = scene.clone();
        for view in &mut scene.train {
            let mut camera = view.camera.clone();
            let (near, far) = (unit * camera.near, unit * camera.far);
            camera.view_matrix.column_mut(3).scale_mut(unit);
            view.camera = camera.with_depth_range(near, far);
        }
        for p in &mut scene.points.points {
            *p *= unit;
        }
        let report = train_scene(&scene, &config).unwrap();
        (mean_psnr(&report.train), report.cloud.num_gaussians())
    };
    let (psnr, count) = run(1.0);
    for unit in [1.0 / 1024.0, 1024.0] {
        let (p, n) = run(unit);
        println!("unit {unit}: {p} dB and {n} splats, {psnr} dB and {count} at 1");
        assert!((p - psnr).abs() < 0.1, "{p} instead of {psnr} dB at {unit}");
        assert!((n as f64 / count as f64 - 1.0).abs() < 0.02);
    }
}
