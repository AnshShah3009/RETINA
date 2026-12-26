use crate::{Result, undistort_features};
use cv_core::{
    CameraIntrinsics, Descriptors, Distortion, ExtendedDistortion, FisheyeDistortion, LensModel,
};

/// The lens of a camera, where the model is only known at run time. See
/// [`LensModel`] for functions that take one model.
#[derive(Debug, Clone, Copy)]
pub enum Lens {
    /// OpenCV's model with up to 14 coefficients.
    Perspective(ExtendedDistortion),
    /// OpenCV's `fisheye` model.
    Fisheye(FisheyeDistortion),
}

impl Lens {
    /// [`undistort_features`] for this lens.
    ///
    /// # Errors
    /// If a focal length is zero.
    pub fn correct(&self, features: &mut Descriptors, k: &CameraIntrinsics) -> Result<Vec<usize>> {
        match self {
            // The model with five coefficients has the faster inverse.
            Self::Perspective(lens) => match lens.as_brown_conrady() {
                Some(lens) => undistort_features(features, k, &lens),
                None => undistort_features(features, k, lens),
            },
            Self::Fisheye(lens) => undistort_features(features, k, lens),
        }
    }
}

impl From<Distortion> for Lens {
    fn from(lens: Distortion) -> Self {
        Self::Perspective(lens.into())
    }
}

impl From<ExtendedDistortion> for Lens {
    fn from(lens: ExtendedDistortion) -> Self {
        Self::Perspective(lens)
    }
}

impl From<FisheyeDistortion> for Lens {
    fn from(lens: FisheyeDistortion) -> Self {
        Self::Fisheye(lens)
    }
}
