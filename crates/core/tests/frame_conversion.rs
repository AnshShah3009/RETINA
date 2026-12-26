//! `FrameConvention` conversions are a change of basis.
//!
//! With `C` the matrix that turns coordinates of one frame into those of the
//! other, a transform `T` must become `T'` with `T'(C x) = C T(x)`. The
//! rotation came out as `B^T R A` instead, so that OpenCV to COLMAP, which
//! have the same axes, turned `Rx(90)` into `Rx(-90)`.

use cv_core::frames::{CameraConvention, FrameConvention, TypedPose};
use nalgebra::{Matrix3, Matrix4, Point3, Rotation3, Vector3};

fn conventions() -> [FrameConvention; 4] {
    [
        FrameConvention::opencv(),
        FrameConvention::opengl(),
        FrameConvention::colmap(),
        FrameConvention::left_handed(CameraConvention::WebGPU),
    ]
}

/// The axes of each convention, written out: OpenCV and COLMAP have y down and
/// z forward, OpenGL y up and z backward, WebGPU y up and z forward.
fn to_opencv(convention: &FrameConvention) -> Matrix3<f32> {
    let signs = match convention.camera_convention {
        CameraConvention::OpenCV | CameraConvention::COLMAP => [1.0, 1.0, 1.0],
        CameraConvention::OpenGL => [1.0, -1.0, -1.0],
        CameraConvention::WebGPU => [1.0, -1.0, 1.0],
    };
    Matrix3::from_diagonal(&Vector3::from(signs))
}

fn transform() -> Matrix4<f32> {
    let mut t = Rotation3::from_euler_angles(0.4f32, -0.9, 1.3).to_homogeneous();
    t.fixed_view_mut::<3, 1>(0, 3)
        .copy_from(&Vector3::new(1.0, -2.0, 3.0));
    t
}

#[test]
fn equal_axes_change_nothing() {
    let quarter = Rotation3::from_axis_angle(&Vector3::x_axis(), std::f32::consts::FRAC_PI_2);
    let r = quarter.into_inner();
    let (cv, colmap) = (FrameConvention::opencv(), FrameConvention::colmap());
    assert_eq!(cv.convert_rotation(&colmap, &r), r);
    assert_eq!(cv.convert_transform(&colmap, &transform()), transform());
}

#[test]
fn converted_transforms_move_converted_points() {
    let t = transform();
    let r = t.fixed_view::<3, 3>(0, 0).into_owned();
    let x = Point3::new(0.3f32, 0.5, -0.7);
    for a in conventions() {
        for b in conventions() {
            let c = to_opencv(&b).transpose() * to_opencv(&a);
            let converted = a.convert_transform(&b, &t);
            let moved = converted.transform_point(&(c * x));
            let expected = c * t.transform_point(&x);
            assert!((moved - expected).norm() < 1e-6, "{a:?} to {b:?}");

            let rotation = a.convert_rotation(&b, &r);
            assert!((rotation - c * r * c.transpose()).norm() < 1e-6);
            assert!((rotation.determinant() - 1.0).abs() < 1e-6);

            let back = b.convert_transform(&a, &converted);
            assert!((back - t).norm() < 1e-6, "{a:?} to {b:?} and back");
        }
    }
}

#[test]
fn a_typed_pose_converts_like_its_transform() {
    let t = transform();
    let r = t.fixed_view::<3, 3>(0, 0).into_owned();
    for a in conventions() {
        for b in conventions() {
            let pose = TypedPose::new(Point3::new(1.0, -2.0, 3.0), r, a.clone());
            let converted = pose.convert_to(&b);
            let expected = a.convert_transform(&b, &t);
            assert!((converted.to_transform() - expected).norm() < 1e-6);
            assert_eq!(converted.convention.camera_convention, b.camera_convention);
        }
    }
}
