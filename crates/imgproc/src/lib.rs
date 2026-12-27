#![forbid(unsafe_code)]
pub mod alpha;
pub mod approx;
pub mod bayer;
pub mod bilateral;
mod channels;
pub mod color;
pub mod color_space;
pub mod connected_components;
pub mod contours;
pub mod convolve;
pub mod corner_subpix;
mod cross_correlation;
pub mod distance_transform;
pub mod drawing;
pub mod edges;
pub mod fit_ellipse;
pub mod geometry;
mod grab_cut;
mod grid_cut;
pub mod histogram;
pub mod hough;
mod kernels;
pub mod local_threshold;
pub mod median;
pub mod moments;
pub mod morph;
pub mod morphology_advanced;
pub mod phase_correlation;
mod pyramid;
pub mod resize;
mod rows;
mod sample;
mod sampling;
pub mod segmentation;
pub mod simd;
pub mod stitching;
pub mod template_matching;
pub mod threshold;
pub mod transform;
pub mod yuv;

pub use alpha::*;
pub use bayer::*;
pub use bilateral::*;
pub use color::*;
pub use color_space::*;
pub use connected_components::*;
pub use contours::*;
pub use convolve::*;
pub use corner_subpix::{SubpixCriteria, corner_subpix, corner_subpix_with};
pub use distance_transform::*;
pub use edges::*;
pub use geometry::*;
pub use histogram::*;
pub use local_threshold::*;
pub use median::*;
pub use moments::*;
pub use morph::*;
pub use morphology_advanced::*;
pub use phase_correlation::*;
pub use pyramid::{build_pyramid, pyr_down, pyr_up};
pub use resize::*;
pub use sample::Sample;
pub use template_matching::*;
pub use threshold::*;
pub use transform::*;
pub use yuv::*;

pub type ImgprocError = cv_core::Error;
pub type Result<T> = cv_core::Result<T>;

pub fn validate_image_size(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(cv_core::Error::DimensionMismatch(
            "Image dimensions must be non-zero".into(),
        ));
    }
    Ok(())
}
