//! `DepthRegistration` and `warp_frame` against OpenCV 5.1.0's `registerDepth`
//! and `warpFrame`.
//!
//! The references are `(pixels with a value, sum, sum of value * (index + 1))`
//! of OpenCV's result for the scene below, in Python with
//! `T[:3, :3] = cv2.Rodrigues((0.02, -0.03, 0.01))` and
//! `t = (0.05, -0.0125, 0.02)` as `float32`. `warpFrame` takes the translation
//! in the unit of the depth, so it got millimetres.
//!
//! With lens distortion the reference is the same scatter in NumPy, on
//! positions from `cv2.projectPoints` in double precision. `registerDepth`
//! itself differs from it in 3 pixels of 30 000 (5 with dilation): it rounds a position of
//! 178.50001 in `float32` to 178, and it writes depth 0 to the principal point,
//! because it pads the depth image to the size of the colour image.

use cv_3d::{CameraIntrinsics, DepthRegistration, warp_frame};
use cv_core::Distortion;
use nalgebra::{Matrix4, Vector3};

const WIDTH: usize = 160;
const HEIGHT: usize = 120;

/// A textured wall at 1.5 m with a box 0.6 m in front of it, and holes.
fn scene() -> Vec<u16> {
    let (w, h) = (WIDTH, HEIGHT);
    let at = |x: usize, y: usize| {
        if (x * y) % 13 == 5 {
            return 0;
        }
        let on_box = x > w / 3 && y > h / 4 && x < w * 2 / 3;
        let base = if on_box { 900 } else { 1500 };
        (base + (x * 7 + y * 11) % 60) as u16
    };
    (0..w * h).map(|i| at(i % w, i / w)).collect()
}

fn in_metres(depth: &[u16]) -> Vec<f32> {
    let metres = |&d: &u16| if d == 0 { f32::NAN } else { d as f32 / 1000.0 };
    depth.iter().map(metres).collect()
}

fn motion() -> Matrix4<f32> {
    Matrix4::new(
        0.99950004,
        -0.010297632,
        -0.029893013,
        0.05,
        0.009697702,
        0.99975,
        -0.020145316,
        -0.0125,
        0.030092988,
        0.019845352,
        0.9993501,
        0.02,
        0.0,
        0.0,
        0.0,
        1.0,
    )
}

fn depth_camera() -> CameraIntrinsics {
    CameraIntrinsics::new(140.5, 141.25, 79.25, 60.5, WIDTH as u32, HEIGHT as u32)
}

fn registration(distorted: bool, dilate: bool) -> DepthRegistration {
    DepthRegistration {
        depth_camera: depth_camera(),
        color_camera: CameraIntrinsics::new(210.75, 209.5, 100.25, 74.5, 200, 150),
        color_distortion: if distorted {
            Distortion::new(-0.2, 0.05, 0.001, -0.002, 0.01)
        } else {
            Distortion::none()
        },
        depth_to_color: motion(),
        dilate,
    }
}

fn digest(values: impl IntoIterator<Item = u64>) -> (usize, u64, u64) {
    let mut d = (0, 0, 0);
    for (i, v) in values.into_iter().enumerate() {
        d.0 += (v > 0) as usize;
        d.1 += v;
        d.2 += v * (i as u64 + 1);
    }
    d
}

#[test]
fn registers_like_opencv() {
    let depth = scene();
    for (distorted, dilate, want) in [
        (false, false, (12886, 17441427, 258143523879)),
        (false, true, (28578, 38486533, 563541732390)),
        (true, false, (14151, 19373768, 285818265686)),
        (true, true, (28736, 38813531, 567701930404)),
    ] {
        let got = registration(distorted, dilate).register(&depth).unwrap();
        assert_eq!(got.len(), 200 * 150);
        let got = digest(got.iter().map(|&d| d as u64));
        assert_eq!(got, want, "distorted {distorted}, dilate {dilate}");
    }
}

#[test]
fn metres_and_millimetres_agree() {
    let depth = scene();
    let registration = registration(true, true);
    let mm = registration.register(&depth).unwrap();
    let m = registration.register(&in_metres(&depth)).unwrap();
    for (mm, m) in mm.iter().zip(&m) {
        match mm {
            0 => assert!(m.is_nan()),
            _ => assert!((*mm as f32 - m * 1000.0).abs() <= 0.501, "{mm} mm, {m} m"),
        }
    }
}

#[test]
fn warps_like_opencv() {
    let depth = scene();
    let image: Vec<u8> = (0..WIDTH * HEIGHT).map(|i| (i * 31 % 251) as u8).collect();
    let mask: Vec<bool> = (0..WIDTH * HEIGHT).map(|i| i % 17 != 0).collect();
    let camera = depth_camera();

    let all = warp_frame(&depth, &image, None, &camera, &motion()).unwrap();
    let of_depth = |d: &[u16]| digest(d.iter().map(|&d| d as u64));
    let of_image = |d: &[u8]| digest(d.iter().map(|&d| d as u64));
    assert_eq!(of_depth(&all.depth), (16226, 22728149, 201678314000));
    assert_eq!(of_image(&all.image), (16159, 2030291, 18420723679));
    assert_eq!(all.mask.iter().filter(|&&m| m).count(), 16226);

    let some = warp_frame(&depth, &image, Some(&mask), &camera, &motion()).unwrap();
    assert_eq!(of_depth(&some.depth), (15322, 21463436, 190479307791));
    assert_eq!(of_image(&some.image), (15256, 1916189, 17388184379));
    assert_eq!(some.mask.iter().filter(|&&m| m).count(), 15322);

    let metres = warp_frame(&in_metres(&depth), &image, None, &camera, &motion()).unwrap();
    assert_eq!(metres.image, all.image);
    let known: Vec<f64> = (metres.depth.iter())
        .filter(|d| !d.is_nan())
        .map(|&d| d as f64)
        .collect();
    assert_eq!(known.len(), 16226);
    assert!((known.iter().sum::<f64>() - 22728.115116119385).abs() < 1e-3);
}

/// Rounding down must not push an unmoved frame to the pixel before.
#[test]
fn no_motion_changes_nothing() {
    let depth = scene();
    let image: Vec<[u8; 3]> = (0..WIDTH * HEIGHT).map(|i| [i as u8, 1, 2]).collect();
    let camera = depth_camera();
    let still = Matrix4::identity();
    let same = warp_frame(&depth, &image, None, &camera, &still).unwrap();
    assert_eq!(same.depth, depth);
    for i in 0..depth.len() {
        let want = if depth[i] > 0 { image[i] } else { [0; 3] };
        assert_eq!(same.image[i], want);
    }
    let metres = in_metres(&depth);
    let same = warp_frame(&metres, &image, None, &camera, &still).unwrap();
    let bits = |d: &[f32]| d.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&same.depth), bits(&metres));

    let to_itself = DepthRegistration {
        depth_camera: camera,
        color_camera: camera,
        color_distortion: Distortion::none(),
        depth_to_color: still,
        dilate: false,
    };
    assert_eq!(to_itself.register(&depth).unwrap(), depth);
}

#[test]
fn unusable_samples_are_left_out() {
    let camera = CameraIntrinsics::new(1.0, 1.0, 2.0, 0.0, 5, 1);
    let depth = [f32::NAN, f32::INFINITY, 2.0, 0.0, -1.0];
    let image = [1u8, 2, 3, 4, 5];
    let still = Matrix4::identity();
    let got = warp_frame(&depth, &image, None, &camera, &still).unwrap();
    assert_eq!(got.image, [0, 0, 3, 0, 0]);
    assert_eq!(got.mask, [false, false, true, false, false]);

    // Behind the camera after the motion.
    let back = Matrix4::new_translation(&Vector3::new(0.0, 0.0, -3.0));
    let got = warp_frame(&depth, &image, None, &camera, &back).unwrap();
    assert!(got.mask.iter().all(|m| !m));
    // Out of range for u16.
    let far = Matrix4::new_translation(&Vector3::new(0.0, 0.0, 70.0));
    let got = warp_frame(&[1000u16; 5], &image, None, &camera, &far).unwrap();
    assert_eq!(got.depth, [0; 5]);
}

#[test]
fn sizes_and_cameras_are_checked() {
    let none = CameraIntrinsics::new(1.0, 1.0, 0.0, 0.0, 0, 0);
    let still = Matrix4::identity();
    let nowhere = still * f32::NAN;
    let empty = warp_frame::<u16, u8>(&[], &[], None, &none, &still).unwrap();
    assert!(empty.depth.is_empty());

    let camera = CameraIntrinsics::new(1.0, 1.0, 0.0, 0.0, 2, 1);
    let depth = [1u16, 1];
    let image = [0u8, 0];
    let warp = |d: &[u16], i: &[u8], m: Option<&[bool]>, c, t| warp_frame(d, i, m, c, t).is_ok();
    assert!(warp(&depth, &image, None, &camera, &still));
    assert!(!warp(&depth[..1], &image, None, &camera, &still));
    assert!(!warp(&depth, &image[..1], None, &camera, &still));
    assert!(!warp(&depth, &image, Some(&[true]), &camera, &still));
    assert!(!warp(&depth, &image, None, &camera, &nowhere));
    let flat = CameraIntrinsics { fx: 0.0, ..camera };
    assert!(!warp(&depth, &image, None, &flat, &still));

    let mut r = registration(false, false);
    assert!(r.register(&depth).is_err());
    r.color_camera.fy = f32::NAN;
    assert!(r.register(&scene()).is_err());
}
