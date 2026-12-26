//! Learned local features: keypoints and descriptors from a network, and
//! LightGlue to match them, like OpenCV's `cv::ALIKED`, `cv::DISK`, `cv::XFeat`
//! and `cv::LightGlueMatcher`.
//!
//! - [`FeatureDetector`] runs ALIKED, DISK, XFeat, and other networks with the
//!   same outputs.
//! - [`LightGlue`] matches the features of two images, looking at positions and
//!   descriptors of all of them at once.
//! - [`match_mutual_nearest`] matches by descriptor alone. It is much faster and
//!   enough for images that are not far apart.
//!
//! RETINA ships no networks. The files of OpenCV's own tests work:
//! `aliked-n16rot-top1k-640.onnx`, `disk.onnx`, `xfeat.onnx`,
//! `aliked_lightglue.onnx` and `disk_lightglue.onnx`. So does any export with
//! the inputs and outputs that [`FeatureDetector`] and [`LightGlue`] describe.
//!
//! The types run on [`crate::DnnNet`], which means the processor, CUDA or an
//! NPU, and on any other engine that implements [`Network`].
//!
//! Descriptors here are `f32` vectors of length one, unlike the byte vectors of
//! `cv-features`. [`ImageFeatures::to_byte_descriptors`] converts them for code
//! that works on bytes.
//!
//! ```no_run
//! use cv_dnn::features::{DetectorOptions, FeatureDetector, LightGlue};
//!
//! let options = DetectorOptions::new().max_keypoints(1000);
//! let detector = FeatureDetector::load("aliked-n16rot.onnx", &options)?;
//! let left = detector.detect(&image::open("left.png").unwrap())?;
//! let right = detector.detect(&image::open("right.png").unwrap())?;
//!
//! let matcher = LightGlue::load("aliked_lightglue.onnx", &Default::default())?;
//! for m in matcher.match_features(&left, &right)?.matches {
//!     let a = left.keypoints().keypoints[m.query_idx as usize];
//!     let b = right.keypoints().keypoints[m.train_idx as usize];
//!     println!("({}, {}) - ({}, {})", a.x, a.y, b.x, b.y);
//! }
//! # Ok::<(), cv_dnn::Error>(())
//! ```

mod dense;
mod detector;
mod lightglue;
mod nearest;

pub use detector::{DetectorOptions, FeatureDetector, KeypointLayout};
pub use lightglue::{KeypointNormalization, LightGlue};
pub use nearest::match_mutual_nearest;

use crate::DnnNet;
use crate::tensor::{Element, NamedTensor, TensorSpec};
use cv_core::{Descriptor, Descriptors, Error, KeyPoints, Result};

/// An engine with a network in it. Implement this to run the networks of this
/// module on something that [`crate::LoadOptions`] does not offer.
pub trait Network: Send + Sync {
    /// The inputs, by name.
    fn inputs(&self) -> &[TensorSpec];

    /// The outputs, in the order that [`Self::run`] returns them.
    fn outputs(&self) -> &[TensorSpec];

    /// Run the network with one tensor per input, in any order.
    ///
    /// # Errors
    ///
    /// When the tensors do not fit, or the network fails.
    fn run(&self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>>;
}

impl Network for DnnNet {
    fn inputs(&self) -> &[TensorSpec] {
        self.inputs()
    }

    fn outputs(&self) -> &[TensorSpec] {
        self.outputs()
    }

    fn run(&self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>> {
        self.run(inputs)
    }
}

/// The keypoints of one image and their float descriptors.
///
/// Keypoint coordinates are pixels of the original image, with the centre of
/// the first pixel at (0, 0), as everywhere in RETINA and OpenCV. `response` is
/// the network's score.
#[derive(Debug, Clone)]
pub struct ImageFeatures {
    keypoints: KeyPoints,
    descriptors: Vec<f32>,
    descriptor_len: usize,
    image_size: (u32, u32),
}

impl ImageFeatures {
    /// Bundle features that come from somewhere else, to match them here.
    ///
    /// `descriptors` holds one row of `descriptor_len` values per keypoint, and
    /// `image_size` is width and height in pixels.
    ///
    /// ```
    /// use cv_core::{KeyPoint, KeyPoints};
    /// use cv_dnn::features::ImageFeatures;
    ///
    /// let keypoints = KeyPoints { keypoints: vec![KeyPoint::new(3.0, 4.0)] };
    /// let features = ImageFeatures::new(keypoints, vec![0.6, 0.8], 2, (640, 480))?;
    /// assert_eq!(features.descriptor(0), [0.6, 0.8]);
    /// # Ok::<(), cv_dnn::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `DimensionMismatch` when the number of values does not fit, and
    /// `InvalidInput` when `descriptor_len` is zero.
    pub fn new(
        keypoints: KeyPoints,
        descriptors: Vec<f32>,
        descriptor_len: usize,
        image_size: (u32, u32),
    ) -> Result<Self> {
        if descriptor_len == 0 {
            return Err(Error::InvalidInput("a descriptor needs values".into()));
        }
        if keypoints.len().checked_mul(descriptor_len) != Some(descriptors.len()) {
            return Err(Error::DimensionMismatch(format!(
                "{} keypoints with descriptors of {descriptor_len} values do not give {} values",
                keypoints.len(),
                descriptors.len()
            )));
        }
        Ok(Self {
            keypoints,
            descriptors,
            descriptor_len,
            image_size,
        })
    }

    /// Number of keypoints.
    pub fn len(&self) -> usize {
        self.keypoints.len()
    }

    /// Whether there are no keypoints.
    pub fn is_empty(&self) -> bool {
        self.keypoints.is_empty()
    }

    /// The keypoints, in pixels of the image.
    pub fn keypoints(&self) -> &KeyPoints {
        &self.keypoints
    }

    /// All descriptors, one row per keypoint.
    pub fn descriptors(&self) -> &[f32] {
        &self.descriptors
    }

    /// The descriptor of keypoint `i`.
    ///
    /// # Panics
    ///
    /// When `i` is not below [`Self::len`].
    pub fn descriptor(&self, i: usize) -> &[f32] {
        &self.descriptors[i * self.descriptor_len..][..self.descriptor_len]
    }

    /// Values per descriptor: 128 for ALIKED and DISK, 64 for XFeat.
    pub fn descriptor_len(&self) -> usize {
        self.descriptor_len
    }

    /// Width and height of the image.
    pub fn image_size(&self) -> (u32, u32) {
        self.image_size
    }

    /// The descriptors as bytes, for the matchers and maps that store them that
    /// way.
    ///
    /// -1..1 becomes 0..255. Every value is shifted by the same amount, so
    /// Euclidean distances keep their order up to rounding: match these with
    /// `cv_features::matcher::MatchType::BruteForceL2`, not with Hamming.
    ///
    /// ```
    /// use cv_core::{KeyPoint, KeyPoints};
    /// use cv_dnn::features::ImageFeatures;
    ///
    /// let keypoints = KeyPoints { keypoints: vec![KeyPoint::new(3.0, 4.0)] };
    /// let features = ImageFeatures::new(keypoints, vec![-1.0, 0.0, 1.0], 3, (640, 480))?;
    /// assert_eq!(features.to_byte_descriptors().descriptors[0].data, [0, 128, 255]);
    /// # Ok::<(), cv_dnn::Error>(())
    /// ```
    pub fn to_byte_descriptors(&self) -> Descriptors {
        let rows = self.descriptors.chunks_exact(self.descriptor_len);
        let descriptors = rows.zip(self.keypoints.iter()).map(|(row, &keypoint)| {
            let bytes = row.iter().map(|v| ((v + 1.0) * 127.5).round() as u8);
            Descriptor::new(bytes.collect(), keypoint)
        });
        Descriptors {
            descriptors: descriptors.collect(),
        }
    }
}

/// A keypoint in pixels of the network input, before the best are chosen.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    x: f32,
    y: f32,
    score: f32,
    /// Its place in the network's list; 0 for a dense network.
    row: usize,
}

/// Scale a descriptor to length one. A descriptor of zeros stays as it is.
fn normalize(row: &mut [f32]) {
    let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        row.iter_mut().for_each(|v| *v /= norm);
    }
}

/// The values of a tensor with `rows` rows of `width` values. Exporters
/// disagree on a leading batch axis of 1, so only the end of the shape counts.
fn table<T: Element>(t: &NamedTensor, rows: usize, width: usize) -> Result<&[T]> {
    let values = t.as_slice::<T>().ok_or_else(|| wrong_output(t))?;
    let fits = width == 1 || t.shape().last() == Some(&width);
    if !fits || rows.checked_mul(width) != Some(values.len()) {
        return Err(wrong_output(t));
    }
    Ok(values)
}

fn wrong_output(t: &NamedTensor) -> Error {
    Error::RuntimeError(format!(
        "the network's output {:?} has an unexpected type or shape: {} {:?}",
        t.name(),
        t.element_type(),
        t.shape()
    ))
}
