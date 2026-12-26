//! Frame and Coordinate Convention Definitions
//!
//! This module defines coordinate system conventions for 3D computer vision.
//! Different systems use different conventions:
//!
//! ## Coordinate Systems
//!
//! - **Right-handed (RH)**: +X right, +Y down, +Z forward (OpenCV default)
//! - **Left-handed (LH)**: +X right, +Y up, +Z into screen (WebGPU)
//!
//! ## Camera Conventions
//!
//! | Convention | Origin | +Z direction | +Y direction | Used by |
//! |------------|--------|--------------|--------------|---------|
//! | OpenCV     | at camera center | forward (+Z) | down (-Y) | OpenCV, ROS |
//! | OpenGL     | at camera center | backward (-Z) | up (+Y) | OpenGL, Unity |
//! | COLMAP     | at camera center | forward (+Z) | down (-Y) | COLMAP, OpenMVG |
//! | WebGPU     | at camera center | forward (+Z) | up (+Y) | WebGPU, Three.js |
//!
//! ## Rig Orientation
//!
//! For multi-camera rigs, the rig origin can be:
//! - **World origin**: First camera position
//! - **Body center**: IMU/body center
//! - **Arbitrary**: User-defined point

use nalgebra::{Matrix3, Matrix4, Point3, Vector3};

/// Coordinate system handedness
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handedness {
    RightHanded,
    LeftHanded,
}

/// Camera projection convention
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraConvention {
    /// +Z forward, +Y down - OpenCV standard
    OpenCV,
    /// +Z backward, +Y up - OpenGL standard
    OpenGL,
    /// +Z forward (out of screen), +Y down - COLMAP, OpenMVG
    COLMAP,
    /// +Z forward, +Y up - WebGPU, Three.js
    WebGPU,
}

impl CameraConvention {
    /// Returns the camera's viewing direction (+Z axis in camera frame)
    pub fn camera_forward(&self) -> Vector3<f32> {
        match self {
            CameraConvention::OpenCV | CameraConvention::COLMAP | CameraConvention::WebGPU => {
                Vector3::new(0.0, 0.0, 1.0)
            }
            CameraConvention::OpenGL => Vector3::new(0.0, 0.0, -1.0),
        }
    }

    /// Returns the "up" direction in camera frame
    pub fn camera_up(&self) -> Vector3<f32> {
        match self {
            CameraConvention::OpenCV => Vector3::new(0.0, -1.0, 0.0),
            CameraConvention::OpenGL | CameraConvention::WebGPU => Vector3::new(0.0, 1.0, 0.0),
            CameraConvention::COLMAP => Vector3::new(0.0, -1.0, 0.0),
        }
    }

    /// Returns the "right" direction in camera frame
    pub fn camera_right(&self) -> Vector3<f32> {
        Vector3::new(1.0, 0.0, 0.0)
    }
}

/// Rig orientation - where the rig origin is defined
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigOrientation {
    /// Origin at first camera
    FirstCamera,
    /// Origin at body/IMU center
    BodyCenter,
    /// Origin at world origin (0,0,0)
    WorldOrigin,
}

/// Complete frame convention specification
#[derive(Debug, Clone)]
pub struct FrameConvention {
    pub handedness: Handedness,
    pub camera_convention: CameraConvention,
    pub rig_orientation: RigOrientation,
}

impl FrameConvention {
    /// Create a right-handed frame (OpenCV default)
    pub fn right_handed(camera: CameraConvention) -> Self {
        Self {
            handedness: Handedness::RightHanded,
            camera_convention: camera,
            rig_orientation: RigOrientation::FirstCamera,
        }
    }

    /// Create a left-handed frame (OpenGL/WebGPU default)
    pub fn left_handed(camera: CameraConvention) -> Self {
        Self {
            handedness: Handedness::LeftHanded,
            camera_convention: camera,
            rig_orientation: RigOrientation::FirstCamera,
        }
    }

    /// Standard OpenCV convention: RH, +Z forward, +Y down
    pub fn opencv() -> Self {
        Self::right_handed(CameraConvention::OpenCV)
    }

    /// Standard OpenGL convention: RH, +Z backward, +Y up
    pub fn opengl() -> Self {
        Self::right_handed(CameraConvention::OpenGL)
    }

    /// COLMAP convention: RH, +Z forward, +Y down
    pub fn colmap() -> Self {
        Self::right_handed(CameraConvention::COLMAP)
    }

    /// The matrix that turns coordinates in this convention into coordinates
    /// of the same point in `other`.
    fn basis_change(&self, other: &Self) -> Matrix3<f32> {
        // The columns are the same three directions in the coordinates of each.
        let axes = |c: &CameraConvention| {
            Matrix3::from_columns(&[c.camera_right(), c.camera_up(), c.camera_forward()])
        };
        axes(&other.camera_convention) * axes(&self.camera_convention).transpose()
    }

    /// Convert a rotation from this convention to another.
    ///
    /// Both sides of the rotation change their coordinates: `R' = C R C^T`,
    /// where `C` turns coordinates of this convention into those of `other`.
    /// The result is a rotation also between a right- and a left-handed frame.
    pub fn convert_rotation(&self, other: &Self, rotation: &Matrix3<f32>) -> Matrix3<f32> {
        let change = self.basis_change(other);
        change * rotation * change.transpose()
    }

    /// Convert a 4x4 rigid transform from this convention to another.
    ///
    /// With `C` as in [`FrameConvention::convert_rotation`], the new transform
    /// moves a converted point to where the old one moves the point:
    /// `T'(C x) = C T(x)`, so `R' = C R C^T` and `t' = C t`.
    ///
    /// ```
    /// use cv_core::FrameConvention;
    /// use nalgebra::{Matrix4, Vector3};
    ///
    /// // One metre down and two ahead in OpenCV is y = -1, z = -2 in OpenGL.
    /// let step = Matrix4::new_translation(&Vector3::new(0.0, 1.0, 2.0));
    /// let (cv, gl) = (FrameConvention::opencv(), FrameConvention::opengl());
    /// let moved = cv.convert_transform(&gl, &step);
    /// assert_eq!(moved, Matrix4::new_translation(&Vector3::new(0.0, -1.0, -2.0)));
    /// ```
    pub fn convert_transform(&self, other: &Self, transform: &Matrix4<f32>) -> Matrix4<f32> {
        let rotation = transform.fixed_view::<3, 3>(0, 0).into_owned();
        let translation = transform.fixed_view::<3, 1>(0, 3).into_owned();

        let mut result = Matrix4::identity();
        result
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&self.convert_rotation(other, &rotation));
        result
            .fixed_view_mut::<3, 1>(0, 3)
            .copy_from(&(self.basis_change(other) * translation));
        result
    }
}

impl Default for FrameConvention {
    fn default() -> Self {
        Self::opencv()
    }
}

/// Pose representation with frame convention
#[derive(Debug, Clone)]
pub struct TypedPose {
    pub position: Point3<f32>,
    pub rotation: Matrix3<f32>,
    pub convention: FrameConvention,
}

impl TypedPose {
    /// Create a new typed pose
    pub fn new(position: Point3<f32>, rotation: Matrix3<f32>, convention: FrameConvention) -> Self {
        Self {
            position,
            rotation,
            convention,
        }
    }

    /// The same pose in a different frame convention, by the rule of
    /// [`FrameConvention::convert_transform`].
    pub fn convert_to(&self, target_convention: &FrameConvention) -> Self {
        Self {
            position: self.convention.basis_change(target_convention) * self.position,
            rotation: self
                .convention
                .convert_rotation(target_convention, &self.rotation),
            convention: target_convention.clone(),
        }
    }

    /// Get transformation matrix
    pub fn to_transform(&self) -> Matrix4<f32> {
        let mut t = Matrix4::identity();
        t.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.rotation);
        t[(0, 3)] = self.position.x;
        t[(1, 3)] = self.position.y;
        t[(2, 3)] = self.position.z;
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_opencv_convention() {
        let opencv = FrameConvention::opencv();
        assert_eq!(opencv.handedness, Handedness::RightHanded);
        assert_eq!(opencv.camera_convention, CameraConvention::OpenCV);

        let forward = opencv.camera_convention.camera_forward();
        assert!((forward.z - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_colmap_convention() {
        let colmap = FrameConvention::colmap();
        let forward = colmap.camera_convention.camera_forward();
        assert!((forward.z - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_pose_conversion() {
        let rotation = Matrix3::identity();
        let pose = TypedPose::new(
            Point3::new(1.0, 2.0, 3.0),
            rotation,
            FrameConvention::opencv(),
        );

        let converted = pose.convert_to(&FrameConvention::colmap());

        assert_eq!(
            converted.convention.camera_convention,
            CameraConvention::COLMAP
        );
    }
}
