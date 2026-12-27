//! The stitcher on views of a made-up scene, taken by cameras whose focal
//! length and direction are known.

use cv_photo::{
    Blender, Error, ExposureCompensation, FocalLength, Panorama, Projection, SeamFinder,
    StitchAlignment, StitchCamera, StitchMotion, Stitcher,
};
use image::{Rgb, RgbImage};
use nalgebra::{Matrix3, Rotation3, Vector3};

/// A number from 0 to 1 that looks random, for a point with whole coordinates.
fn hash(x: i64, y: i64, z: i64, seed: i64) -> f64 {
    let mut h = (x * 73_856_093) ^ (y * 19_349_663) ^ (z * 83_492_791) ^ (seed * 1_299_709);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xffff) as f64 / 65_535.0
}

/// Smooth noise with structures of size 1.
fn noise(p: Vector3<f64>, seed: i64) -> f64 {
    let cell = p.map(f64::floor);
    let t = (p - cell).map(|t| t * t * (3.0 - 2.0 * t));
    let mut sum = 0.0;
    for corner in 0..8 {
        let bit = |k: i32| f64::from(corner >> k & 1);
        let weight = |k: i32, t: f64| if corner >> k & 1 == 1 { t } else { 1.0 - t };
        let at = [cell.x + bit(0), cell.y + bit(1), cell.z + bit(2)].map(|v| v as i64);
        sum += weight(0, t.x) * weight(1, t.y) * weight(2, t.z) * hash(at[0], at[1], at[2], seed);
    }
    sum
}

/// The colour of the scene in a direction: coarse and fine blotches.
fn scene(direction: Vector3<f64>) -> [f64; 3] {
    let d = direction.normalize() + Vector3::new(50.0, 50.0, 50.0);
    [0, 1, 2].map(|c| {
        let coarse = noise(d * 6.0, c);
        // Shared by the channels, so that it is visible in gray.
        let middle = noise(d * 25.0, 7);
        let fine = noise(d * 60.0, 8);
        40.0 + 170.0 * (0.4 * coarse + 0.35 * middle + 0.25 * fine)
    })
}

#[derive(Clone, Copy)]
struct View {
    yaw: f64,
    pitch: f64,
    roll: f64,
    focal: f64,
    gain: f64,
}

fn view(yaw: f64, pitch: f64, roll: f64) -> View {
    let (focal, gain) = (420.0, 1.0);
    View {
        yaw,
        pitch,
        roll,
        focal,
        gain,
    }
}

const SIZE: (u32, u32) = (400, 300);

impl View {
    fn rotation(&self) -> Matrix3<f64> {
        (Rotation3::from_axis_angle(&Vector3::y_axis(), self.yaw)
            * Rotation3::from_axis_angle(&Vector3::x_axis(), self.pitch)
            * Rotation3::from_axis_angle(&Vector3::z_axis(), self.roll))
        .into_inner()
    }

    fn photo(&self) -> RgbImage {
        self.photo_of_size(SIZE.0, SIZE.1)
    }

    fn photo_of_size(&self, w: u32, h: u32) -> RgbImage {
        let rotation = self.rotation();
        let middle = (f64::from(w - 1) / 2.0, f64::from(h - 1) / 2.0);
        RgbImage::from_fn(w, h, |x, y| {
            let x = (f64::from(x) - middle.0) / self.focal;
            let y = (f64::from(y) - middle.1) / self.focal;
            let color = scene(rotation * Vector3::new(x, y, 1.0));
            Rgb(color.map(|v| (v * self.gain).round() as u8))
        })
    }
}

fn photos(views: &[View]) -> Vec<RgbImage> {
    views.iter().map(View::photo).collect()
}

/// The largest error of a rotation between two cameras, in degrees, and of a
/// focal length, as a fraction.
fn errors(panorama: &Panorama, views: &[View]) -> (f64, f64) {
    let cameras = &panorama.alignment.cameras;
    let (mut turn, mut focal) = (0.0f64, 0.0f64);
    for a in cameras {
        let truth = views[a.image].rotation();
        focal = focal.max((a.intrinsics[(0, 0)] / views[a.image].focal - 1.0).abs());
        for b in cameras {
            let got = a.rotation.transpose() * b.rotation;
            let want = truth.transpose() * views[b.image].rotation();
            let off = Rotation3::from_matrix_unchecked(got.transpose() * want);
            // `Rotation3::angle` is NaN for a trace that rounds above 3.
            let off = nalgebra::UnitQuaternion::from_rotation_matrix(&off);
            turn = turn.max(off.angle().to_degrees());
        }
    }
    (turn, focal)
}

/// The root of the mean squared difference between a spherical panorama and the
/// scene. `level` turns the frame of the panorama into that of the scene.
fn difference(panorama: &Panorama, views: &[View]) -> f64 {
    let first = &panorama.alignment.cameras[0];
    let to_scene = views[first.image].rotation() * first.rotation.transpose();
    let mut focal: Vec<f64> = panorama
        .alignment
        .cameras
        .iter()
        .map(|c| c.intrinsics[(0, 0)])
        .collect();
    focal.sort_by(f64::total_cmp);
    let scale = focal[focal.len() / 2];
    // Where the direction straight ahead is, from the middle of an image.
    let middle = [f64::from(SIZE.0 - 1) / 2.0, f64::from(SIZE.1 - 1) / 2.0];
    let place = panorama.locate(first.image, middle).unwrap();
    let ahead = first.rotation * Vector3::z();
    let origin = [
        place[0] - scale * ahead.x.atan2(ahead.z),
        place[1] - scale * ahead.y.asin(),
    ];
    let (mut sum, mut count) = (0.0, 0);
    for (x, y, pixel) in panorama.image.enumerate_pixels() {
        if panorama.mask.get_pixel(x, y)[0] == 0 {
            continue;
        }
        let u = (f64::from(x) - origin[0]) / scale;
        let v = (f64::from(y) - origin[1]) / scale;
        let ray = Vector3::new(u.sin() * v.cos(), v.sin(), u.cos() * v.cos());
        let want = scene(to_scene * ray);
        for c in 0..3 {
            sum += (f64::from(pixel[c]) - want[c]).powi(2);
            count += 1;
        }
    }
    (sum / f64::from(count)).sqrt()
}

#[test]
fn a_panorama_shows_the_scene_and_finds_its_cameras() {
    let views = [
        view(-0.6, 0.05, 0.02),
        view(-0.2, -0.03, -0.03),
        view(0.2, 0.04, 0.0),
        view(0.55, -0.05, 0.04),
        view(0.0, 0.4, 0.0),
    ];
    let panorama = Stitcher::new().stitch(&photos(&views)).unwrap();
    assert_eq!(panorama.alignment.cameras.len(), 5);
    let (turn, focal) = errors(&panorama, &views);
    assert!(turn < 0.05, "{turn} degrees");
    assert!(focal < 0.003, "{focal}");
    assert!(panorama.alignment.rms_error < 0.5);
    let difference = difference(&panorama, &views);
    assert!(difference < 2.0, "{difference} grey levels");
}

#[test]
fn a_zoom_that_changes_is_found() {
    let zoomed = |yaw, pitch, focal| View {
        focal,
        ..view(yaw, pitch, 0.03)
    };
    let views = [
        zoomed(-0.4, 0.0, 420.0),
        zoomed(0.0, 0.05, 560.0),
        zoomed(0.4, 0.0, 480.0),
        zoomed(0.0, 0.3, 380.0),
    ];
    let panorama = Stitcher::new().stitch(&photos(&views)).unwrap();
    assert_eq!(panorama.alignment.cameras.len(), 4);
    let (turn, focal) = errors(&panorama, &views);
    assert!(turn < 0.05, "{turn} degrees");
    assert!(focal < 0.003, "{focal}");
    let difference = difference(&panorama, &views);
    assert!(difference < 2.0, "{difference} grey levels");
}

#[test]
fn images_of_something_else_are_left_out() {
    let mut images = photos(&[view(0.0, 0.0, 0.0), view(0.3, 0.0, 0.0)]);
    // Far away from the others, and a pair on its own.
    images.insert(0, view(2.0, 0.0, 0.0).photo());
    images.extend(photos(&[
        view(-2.0, 0.3, 0.0),
        view(-2.3, 0.3, 0.0),
        view(0.15, 0.2, 0.0),
    ]));
    let stitcher = Stitcher::new();
    let groups = stitcher.align_all(&images).unwrap();
    let members: Vec<Vec<usize>> = groups
        .iter()
        .map(|g| g.cameras.iter().map(|c| c.image).collect())
        .collect();
    assert_eq!(members, [vec![1, 2, 5], vec![3, 4]]);
    assert_eq!(stitcher.align(&images).unwrap(), groups[0]);
    let panorama = stitcher.compose(&images, &groups[1]).unwrap();
    assert!(panorama.locate(3, [0.0, 0.0]).is_some());
    assert!(panorama.locate(0, [0.0, 0.0]).is_none());
}

#[test]
fn different_exposures_are_evened_out() {
    let mut views = [
        view(-0.4, 0.0, 0.0),
        view(0.0, 0.0, 0.0),
        view(0.4, 0.0, 0.0),
    ];
    let even = Stitcher::new().stitch(&photos(&views)).unwrap();
    views[1].gain = 0.8;
    views[2].gain = 1.1;
    let images = photos(&views);
    // How much the brightness relative to the scene varies between columns.
    let spread = |exposure| {
        let stitcher = Stitcher {
            exposure,
            ..Stitcher::new()
        };
        let panorama = stitcher.stitch(&images).unwrap();
        assert!(panorama.image.width().abs_diff(even.image.width()) < 5);
        let ratio = |x: u32| {
            let sum = |p: &Panorama| -> f64 {
                let rows = 100..200;
                rows.map(|y| f64::from(p.image.get_pixel(x, y)[1])).sum()
            };
            sum(&panorama) / sum(&even)
        };
        let width = even.image.width().min(panorama.image.width());
        let ratios: Vec<f64> = (10..width - 10).step_by(10).map(ratio).collect();
        let largest = ratios.iter().copied().fold(0.0, f64::max);
        largest / ratios.iter().copied().fold(f64::INFINITY, f64::min) - 1.0
    };
    assert!(spread(ExposureCompensation::None) > 0.3);
    for exposure in [
        ExposureCompensation::Gain,
        ExposureCompensation::Channels,
        ExposureCompensation::Blocks,
        ExposureCompensation::ChannelBlocks,
    ] {
        let spread = spread(exposure);
        assert!(spread < 0.05, "{exposure:?}: {spread}");
    }
}

#[test]
fn every_way_to_cut_and_blend_shows_the_scene() {
    let views = [view(0.0, 0.0, 0.0), view(0.35, 0.02, 0.0)];
    let images = photos(&views);
    let alignment = Stitcher::new().align(&images).unwrap();
    for seams in [SeamFinder::Voronoi, SeamFinder::GraphCut] {
        for blender in [
            Blender::Hard,
            Blender::Feather { radius: 20 },
            Blender::MultiBand { bands: 3 },
        ] {
            let stitcher = Stitcher {
                seams,
                blender,
                ..Stitcher::new()
            };
            let panorama = stitcher.compose(&images, &alignment).unwrap();
            let difference = difference(&panorama, &views);
            assert!(difference < 2.0, "{seams:?} {blender:?}: {difference}");
        }
    }
}

#[test]
fn the_focal_length_can_be_shared_or_known() {
    let views = [
        view(0.0, 0.0, 0.0),
        view(0.3, 0.0, 0.0),
        view(0.6, 0.1, 0.0),
    ];
    let images = photos(&views);
    for (focal, limit) in [
        (FocalLength::Shared, 0.003),
        (FocalLength::Known(420.0), 1e-12),
    ] {
        let stitcher = Stitcher {
            focal,
            ..Stitcher::new()
        };
        let alignment = stitcher.align(&images).unwrap();
        let found: Vec<f64> = alignment
            .cameras
            .iter()
            .map(|c| c.intrinsics[(0, 0)])
            .collect();
        assert!(found.iter().all(|f| (f - found[0]).abs() < 1e-9));
        assert!(
            (found[0] / 420.0 - 1.0).abs() < limit,
            "{focal:?}: {found:?}"
        );
    }
}

#[test]
fn projections_put_pixels_where_their_formulas_say() {
    let views = [view(-0.25, 0.0, 0.0), view(0.25, 0.0, 0.0)];
    let images = photos(&views);
    let alignment = Stitcher::new().align(&images).unwrap();
    // The outer corners of the two images are this far from the middle.
    let middle = f64::from(SIZE.0 - 1) / 2.0;
    let outer = 0.25 + (middle / 420.0).atan();
    for (projection, half_width) in [
        (Projection::Plane, 420.0 * outer.tan()),
        (Projection::Cylindrical, 420.0 * outer),
        (Projection::Spherical, 420.0 * outer),
    ] {
        let stitcher = Stitcher {
            projection,
            ..Stitcher::new()
        };
        let panorama = stitcher.compose(&images, &alignment).unwrap();
        let height = f64::from(SIZE.1 - 1) / 2.0;
        let left = panorama.locate(0, [0.0, height]).unwrap();
        let right = panorama.locate(1, [2.0 * middle, height]).unwrap();
        let width = right[0] - left[0];
        assert!(
            (width - 2.0 * half_width).abs() < 2.0,
            "{projection:?}: {width}"
        );
        assert!((left[1] - right[1]).abs() < 1.0);
    }
}

#[test]
fn a_full_circle_closes() {
    let views: Vec<View> = (0..10)
        .map(|i| view(0.2 * std::f64::consts::PI * f64::from(i), 0.0, 0.0))
        .collect();
    let images = photos(&views);
    let panorama = Stitcher::new().stitch(&images).unwrap();
    let (turn, focal) = errors(&panorama, &views);
    assert!(turn < 0.1 && focal < 0.003, "{turn} degrees, {focal}");
    let around = 2.0 * std::f64::consts::PI * 420.0;
    let (w, h) = panorama.image.dimensions();
    assert!((f64::from(w) - around).abs() < 5.0, "{w} pixels around");
    // The middle row has no gaps, and the scene is right on both sides.
    assert!((0..w).all(|x| panorama.mask.get_pixel(x, h / 2)[0] == 255));
    assert!(difference(&panorama, &views) < 2.5);
    // A plane has no room for it.
    let stitcher = Stitcher {
        projection: Projection::Plane,
        ..Stitcher::new()
    };
    let error = stitcher.stitch(&images).unwrap_err();
    assert!(matches!(error, Error::AlgorithmError(_)), "{error}");
}

#[test]
fn scans_that_are_moved_turned_and_scaled_fit() {
    // A flat page, as a scene far away.
    let page = |x: f64, y: f64| scene(Vector3::new(x / 500.0 - 0.6, y / 500.0 - 0.4, 1.0));
    // Scale, angle and the place of the first pixel on the page.
    let scans = [
        (1.0, 0.0, 0.0, 0.0),
        (1.0, 0.06, 230.0, 10.0),
        (0.95, -0.04, 20.0, 170.0),
        (1.0, 0.0, 240.0, 180.0),
    ];
    let place = |(scale, angle, left, top): (f64, f64, f64, f64), x: f64, y: f64| {
        let (sin, cos) = angle.sin_cos();
        let at = [cos * x - sin * y, sin * x + cos * y];
        [scale * at[0] + left, scale * at[1] + top]
    };
    let images: Vec<RgbImage> = scans
        .iter()
        .map(|&scan| {
            RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
                let [x, y] = place(scan, f64::from(x), f64::from(y));
                Rgb(page(x, y).map(|v| v.round() as u8))
            })
        })
        .collect();
    let mosaic = Stitcher::scans().stitch(&images).unwrap();
    assert_eq!(mosaic.alignment.motion, StitchMotion::Similarity);
    assert_eq!(mosaic.alignment.cameras.len(), 4);
    // One of the images keeps its place. Distances from it must be those on the
    // page, in units of its pixels.
    let root = mosaic
        .alignment
        .cameras
        .iter()
        .position(|c| (c.rotation - Matrix3::identity()).norm() < 1e-12);
    let root = scans[root.expect("an image that stays")];
    let back = |[x, y]: [f64; 2]| {
        let (sin, cos) = root.1.sin_cos();
        let (x, y) = ((x - root.2) / root.0, (y - root.3) / root.0);
        [cos * x + sin * y, cos * y - sin * x]
    };
    let shift = {
        let i = scans.iter().position(|s| *s == root).unwrap();
        mosaic.locate(i, [0.0, 0.0]).unwrap()
    };
    for (i, &scan) in scans.iter().enumerate() {
        for corner in [[0.0, 0.0], [399.0, 0.0], [0.0, 299.0], [399.0, 299.0]] {
            let got = mosaic.locate(i, corner).unwrap();
            let want = back(place(scan, corner[0], corner[1]));
            let off = (got[0] - shift[0] - want[0]).hypot(got[1] - shift[1] - want[1]);
            assert!(off < 0.3, "corner {corner:?} of {i} is off by {off} pixels");
        }
    }
}

#[test]
fn a_smaller_output_is_the_same_picture() {
    let views = [view(0.0, 0.0, 0.0), view(0.35, 0.02, 0.0)];
    let images = photos(&views);
    let alignment = Stitcher::new().align(&images).unwrap();
    let full = Stitcher::new().compose(&images, &alignment).unwrap();
    let stitcher = Stitcher {
        // A quarter of the 0.12 megapixels of an image.
        output_megapixels: Some(0.03),
        ..Stitcher::new()
    };
    let half = stitcher.compose(&images, &alignment).unwrap();
    let ratio = f64::from(full.image.width()) / f64::from(half.image.width());
    assert!((ratio - 2.0).abs() < 0.02);
    let a = full.locate(1, [100.0, 50.0]).unwrap();
    let b = half.locate(1, [100.0, 50.0]).unwrap();
    assert!((a[0] / 2.0 - b[0]).abs() < 1.0 && (a[1] / 2.0 - b[1]).abs() < 1.0);
}

#[test]
fn bad_input_is_an_error() {
    let good = view(0.0, 0.0, 0.0).photo();
    let invalid = |stitcher: Stitcher, images: &[RgbImage]| {
        let error = stitcher.stitch(images).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
    };
    invalid(Stitcher::new(), &[]);
    invalid(Stitcher::new(), std::slice::from_ref(&good));
    invalid(Stitcher::new(), &[good.clone(), RgbImage::new(0, 5)]);
    let stitcher = Stitcher {
        focal: FocalLength::Known(-1.0),
        ..Stitcher::new()
    };
    invalid(stitcher, &[good.clone(), good.clone()]);

    // Nothing to see, nothing in common, or hardly any pixels.
    let far = view(2.0, 0.0, 0.0).photo();
    for pair in [
        [RgbImage::new(200, 100), RgbImage::new(200, 100)],
        [good.clone(), far],
        [RgbImage::new(1, 1), RgbImage::new(3, 2)],
    ] {
        for stitcher in [Stitcher::new(), Stitcher::scans()] {
            let error = stitcher.stitch(&pair).unwrap_err();
            assert!(matches!(error, Error::AlgorithmError(_)), "{error}");
        }
    }

    // Cameras of other images.
    let images = photos(&[view(0.0, 0.0, 0.0), view(0.3, 0.0, 0.0)]);
    let alignment = Stitcher::new().align(&images).unwrap();
    let other = [images[0].clone(), RgbImage::new(10, 10)];
    let error = Stitcher::new().compose(&other, &alignment).unwrap_err();
    assert!(matches!(error, Error::InvalidInput(_)), "{error}");
}

#[test]
fn the_same_input_gives_the_same_panorama_on_any_number_of_threads() {
    let views = [
        view(0.0, 0.0, 0.0),
        view(0.3, 0.0, 0.0),
        view(0.15, 0.3, 0.0),
    ];
    let images = photos(&views);
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap()
            .install(|| Stitcher::new().stitch(&images).unwrap())
    };
    let (one, three) = (run(1), run(3));
    assert_eq!(one.alignment, three.alignment);
    assert!(one.image == three.image && one.mask == three.mask);
}

#[test]
fn images_of_any_size_and_turn_fit_together() {
    // Width, height, focal length, yaw, pitch and roll: odd and even sizes, one
    // on its side and one upside down.
    let photos = [
        (401, 299, 420.0, 0.0, 0.0, 0.0),
        (241, 401, 500.0, 0.25, 0.05, 0.02),
        (640, 200, 420.0, 0.5, 0.0, 1.5),
        (300, 300, 350.0, 0.1, 0.3, 3.1),
    ];
    let views = photos.map(|(_, _, focal, yaw, pitch, roll)| View {
        focal,
        ..view(yaw, pitch, roll)
    });
    let images: Vec<RgbImage> = photos
        .iter()
        .zip(&views)
        .map(|(&(w, h, ..), view)| view.photo_of_size(w, h))
        .collect();
    let panorama = Stitcher::new().stitch(&images).unwrap();
    assert_eq!(panorama.alignment.cameras.len(), 4);
    let (turn, focal) = errors(&panorama, &views);
    assert!(turn < 0.05, "{turn} degrees");
    assert!(focal < 0.003, "{focal}");
}

/// A camera of a scan whose first pixel is at (x, y).
fn scan_at(image: usize, size: (u32, u32), x: f64, y: f64) -> StitchCamera {
    StitchCamera {
        image,
        size,
        intrinsics: Matrix3::identity(),
        rotation: Matrix3::new(1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0),
    }
}

#[test]
fn a_thin_strip_that_only_one_image_shows_is_not_black() {
    // The second image leaves one row and one column of the first one free.
    let (small, large) = ((300, 200), (500, 400));
    let images = [small, large].map(|(w, h)| RgbImage::from_pixel(w, h, Rgb([120, 60, 200])));
    let alignment = StitchAlignment {
        motion: StitchMotion::Similarity,
        cameras: vec![scan_at(0, small, 0.0, 0.0), scan_at(1, large, 1.0, 1.0)],
        rms_error: 0.0,
    };
    for blender in [
        Blender::Hard,
        Blender::Feather { radius: 20 },
        Blender::Feather { radius: 200 },
        // Wider than the picture, which must not take forever.
        Blender::Feather { radius: u32::MAX },
        Blender::MultiBand { bands: 5 },
        Blender::MultiBand { bands: u32::MAX },
    ] {
        let stitcher = Stitcher {
            blender,
            ..Stitcher::scans()
        };
        let mosaic = stitcher.compose(&images, &alignment).unwrap();
        assert_eq!(mosaic.image.dimensions(), (501, 401));
        for (x, y, pixel) in mosaic.image.enumerate_pixels() {
            let covered = (x < 300 && y < 200) || (x > 0 && y > 0);
            assert_eq!(mosaic.mask.get_pixel(x, y)[0] == 255, covered);
            let want = if covered { [120, 60, 200] } else { [0; 3] };
            assert_eq!(pixel.0, want, "{blender:?} at {x}, {y}");
        }
    }
}

#[test]
fn a_wide_feather_leaves_no_gap_between_two_images() {
    // Of the row between the first two images only the third one shows a part.
    let (large, small) = ((500, 200), (20, 10));
    let color = Rgb([120, 60, 200]);
    let images = [large, large, small].map(|(w, h)| RgbImage::from_pixel(w, h, color));
    let alignment = StitchAlignment {
        motion: StitchMotion::Similarity,
        cameras: vec![
            scan_at(0, large, 0.0, 0.0),
            scan_at(1, large, 0.0, 201.0),
            scan_at(2, small, 240.0, 195.0),
        ],
        rms_error: 0.0,
    };
    let stitcher = Stitcher {
        blender: Blender::Feather { radius: 2000 },
        ..Stitcher::scans()
    };
    let mosaic = stitcher.compose(&images, &alignment).unwrap();
    assert_eq!(mosaic.image.dimensions(), (500, 401));
    for (x, y, pixel) in mosaic.image.enumerate_pixels() {
        let covered = y != 200 || (240..260).contains(&x);
        let want = if covered { color } else { Rgb([0; 3]) };
        assert_eq!(*pixel, want, "at {x}, {y}");
    }
}

#[test]
fn a_window_limits_the_pairs() {
    let images = photos(&[
        view(0.0, 0.0, 0.0),
        view(2.0, 0.0, 0.0),
        view(0.3, 0.0, 0.0),
    ]);
    let groups = |match_window| {
        let stitcher = Stitcher {
            match_window,
            ..Stitcher::new()
        };
        stitcher.align_all(&images).unwrap()
    };
    let all = groups(None);
    assert_eq!(all.len(), 1);
    assert_eq!(groups(Some(2)), all);
    assert_eq!(groups(Some(usize::MAX)), all);
    // The images that overlap are not next to each other.
    assert!(groups(Some(1)).is_empty());
}

#[test]
fn settings_and_cameras_that_make_no_sense_are_errors() {
    let images = photos(&[view(0.0, 0.0, 0.0), view(0.3, 0.0, 0.0)]);
    for stitcher in [
        Stitcher {
            features: 0,
            ..Stitcher::new()
        },
        Stitcher {
            match_window: Some(0),
            ..Stitcher::new()
        },
        Stitcher {
            confidence: f64::NAN,
            ..Stitcher::new()
        },
        // Less than a pixel is left of an image.
        Stitcher {
            seam_megapixels: 1e-9,
            ..Stitcher::new()
        },
        Stitcher {
            output_megapixels: Some(1e-9),
            ..Stitcher::new()
        },
    ] {
        let error = stitcher.stitch(&images).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
    }
    let cameras = vec![scan_at(0, SIZE, 0.0, 0.0), scan_at(1, SIZE, f64::NAN, 0.0)];
    let alignment = StitchAlignment {
        motion: StitchMotion::Similarity,
        cameras,
        rms_error: 0.0,
    };
    let error = Stitcher::scans().compose(&images, &alignment).unwrap_err();
    assert!(matches!(error, Error::InvalidInput(_)), "{error}");
}

#[test]
fn wide_lenses_that_see_behind_each_other_fit_together() {
    // 100 degrees wide and 50 apart: the outer border of each image is behind
    // the other camera.
    let wide = |yaw, pitch| View {
        focal: 170.0,
        ..view(yaw, pitch, 0.0)
    };
    let turn = 50f64.to_radians();
    for views in [
        [wide(0.0, 0.0), wide(turn, 0.0)],
        [wide(turn, 0.0), wide(0.0, 0.0)],
    ] {
        let panorama = Stitcher::new().stitch(&photos(&views)).unwrap();
        assert_eq!(panorama.alignment.cameras.len(), 2);
        let (turn, focal) = errors(&panorama, &views);
        assert!(turn < 0.2, "{turn} degrees");
        assert!(focal < 0.01, "{focal}");
    }
}

#[test]
fn the_same_image_twice_is_that_image() {
    // Nothing says how long the focal length is, which must not lead astray.
    let photo = view(0.0, 0.0, 0.0).photo();
    let stitcher = Stitcher {
        projection: Projection::Plane,
        ..Stitcher::new()
    };
    let panorama = stitcher.stitch(&[photo.clone(), photo.clone()]).unwrap();
    let (w, h) = panorama.image.dimensions();
    assert!(
        w.abs_diff(SIZE.0) <= 1 && h.abs_diff(SIZE.1) <= 1,
        "{w} x {h}"
    );
    assert!(panorama.alignment.rms_error < 0.01);
}

#[test]
fn a_whole_sphere_has_no_gaps() {
    // Eight views around the horizon, eight above and below, and both poles.
    let wide = |yaw: f64, pitch: f64| View {
        focal: 250.0,
        ..view(yaw, pitch, 0.0)
    };
    let mut views = Vec::new();
    for pitch in [0.0, 0.85, -0.85] {
        views.extend((0..8).map(|i| wide(std::f64::consts::FRAC_PI_4 * f64::from(i), pitch)));
    }
    let quarter = std::f64::consts::FRAC_PI_2;
    views.extend([wide(0.3, quarter), wide(0.0, -quarter)]);
    let panorama = Stitcher::new().stitch(&photos(&views)).unwrap();
    assert_eq!(panorama.alignment.cameras.len(), 26);
    let (turn, focal) = errors(&panorama, &views);
    assert!(turn < 0.1 && focal < 0.003, "{turn} degrees, {focal}");
    let (w, h) = panorama.image.dimensions();
    let half = 250.0 * std::f64::consts::PI;
    assert!((f64::from(w) - 2.0 * half).abs() < 5.0 && (f64::from(h) - half).abs() < 5.0);
    let holes = panorama.mask.pixels().filter(|p| p[0] == 0).count();
    assert_eq!(holes, 0);
    let difference = difference(&panorama, &views);
    assert!(difference < 2.0, "{difference} grey levels");
}
