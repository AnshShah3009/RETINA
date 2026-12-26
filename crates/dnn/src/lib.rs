#![forbid(unsafe_code)]
//! Neural network inference
//!
//! Runs ONNX models with [`tract`](https://github.com/sonos/tract), an
//! inference engine written in Rust. With the `ort` feature it can also load
//! ONNX Runtime from the system, for CUDA and AMD's NPUs; see [`LoadOptions`].
//!
//! - [`DnnNet::load`] reads a model and [`DnnNet::run`] runs it. A network can
//!   have any number of named inputs and outputs, of any rank, with float,
//!   integer or boolean values.
//! - [`blob_from_images`] turns images into network input, like
//!   `cv2.dnn.blobFromImages`: plane order, mean, scale, standard deviation,
//!   crop or letterbox, and batches.
//! - [`features`] finds and matches keypoints with ALIKED, DISK, XFeat and
//!   LightGlue networks.
//! - [`DnnNet::preprocess`] and [`DnnNet::forward`] are the short way for a
//!   network with one image input and float outputs. They use
//!   [`cv_core::Tensor`], which has no batch axis, so they only take a batch
//!   of 1.
//!
//! # Example
//!
//! ```
//! use cv_dnn::{BlobParams, DnnNet, blob_from_images};
//! use image::{DynamicImage, Rgb, RgbImage};
//!
//! # let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mean_colour.onnx");
//! // This model gives the mean of each plane and the index of the largest one.
//! let net = DnnNet::load(model)?;
//! let sky = DynamicImage::from(RgbImage::from_pixel(64, 48, Rgb([51, 102, 255])));
//! let leaf = DynamicImage::from(RgbImage::from_pixel(32, 32, Rgb([0, 204, 51])));
//!
//! let params = BlobParams { scale: 1.0 / 255.0, ..BlobParams::new(16, 16) };
//! let outputs = net.run(&[blob_from_images(&[sky, leaf], &params)?])?;
//!
//! assert_eq!(outputs[1].name(), "strongest");
//! assert_eq!(outputs[1].as_slice::<i64>(), Some(&[2, 1][..])); // blue, green
//! # Ok::<(), cv_dnn::Error>(())
//! ```

mod backend;
pub mod blob;
pub mod features;
mod preprocess;
mod tensor;

pub use backend::{Device, Engine, Fallback, LoadOptions, NpuDevice, SessionReport, npu_devices};
pub use preprocess::{BlobParams, Placement, PlaneOrder, ResizeMode, blob_from_images};
pub use tensor::{Element, ElementType, NamedTensor, TensorData, TensorSpec};

use backend::{InferenceBackend, ModelSource};
use cv_core::Tensor;
use cv_runtime::orchestrator::ResourceGroup;
use image::DynamicImage;
use std::path::Path;

pub use cv_core::{Error, Result};

/// Backward compatibility alias for deprecated custom error type
#[deprecated(
    since = "0.1.0",
    note = "Use cv_core::Error instead. This type exists only for backward compatibility."
)]
pub type DnnError = cv_core::Error;

/// Deprecated Result type alias - use cv_core::Result instead
#[deprecated(
    since = "0.1.0",
    note = "Use cv_core::Result instead. This type alias exists only for backward compatibility."
)]
pub type DnnResult<T> = cv_core::Result<T>;

/// A neural network, loaded from an ONNX file and ready to run.
///
/// [`Self::run`] takes `&self`, so one network can serve several threads. tract
/// runs them side by side; ONNX Runtime takes them one after the other.
pub struct DnnNet {
    backend: Box<dyn InferenceBackend>,
    report: SessionReport,
    /// Shape of the first input, or empty when it has free dimensions.
    input_shape: Vec<usize>,
}

impl DnnNet {
    /// Load an ONNX model from a file.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, is not ONNX, uses operators the engine
    /// does not know, or has inputs or outputs of a type that [`ElementType`]
    /// does not list.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use cv_dnn::DnnNet;
    /// let net = DnnNet::load("resnet50.onnx")?;
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::load_with(path, &LoadOptions::default())
    }

    /// Load an ONNX model from a file, with options.
    ///
    /// # Errors
    ///
    /// As for [`Self::load`], and when the options do not fit the model.
    pub fn load_with<P: AsRef<Path>>(path: P, options: &LoadOptions) -> Result<Self> {
        Self::open(ModelSource::File(path.as_ref()), options)
    }

    /// Load an ONNX model that is already in memory. Models that keep their
    /// weights in separate files need [`Self::load_with`].
    ///
    /// # Errors
    ///
    /// As for [`Self::load_with`].
    pub fn from_bytes(model: &[u8], options: &LoadOptions) -> Result<Self> {
        Self::open(ModelSource::Bytes(model), options)
    }

    fn open(source: ModelSource<'_>, options: &LoadOptions) -> Result<Self> {
        let (backend, report) = backend::open(source, options)?;
        let input_shape = backend
            .inputs()
            .first()
            .and_then(TensorSpec::fixed_shape)
            .unwrap_or_default();
        Ok(Self {
            backend,
            report,
            input_shape,
        })
    }

    /// What the network runs on. Read it after asking for a device: with
    /// [`Fallback::Allow`] the network may have ended up on the processor.
    ///
    /// ```
    /// use cv_dnn::{Device, DnnNet, LoadOptions};
    ///
    /// # let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/weighted_sum.onnx");
    /// let net = DnnNet::load_with(model, &LoadOptions::new().device(Device::Cuda))?;
    /// let report = net.report();
    /// if report.device != Device::Cuda {
    ///     eprintln!("no CUDA: {}", report.fallback_reason.as_deref().unwrap_or(""));
    /// }
    /// # assert_eq!(report.device == Device::Cuda, report.fallback_reason.is_none());
    /// # Ok::<(), cv_dnn::Error>(())
    /// ```
    pub fn report(&self) -> &SessionReport {
        &self.report
    }

    /// The network's inputs, in the order of the model file.
    pub fn inputs(&self) -> &[TensorSpec] {
        self.backend.inputs()
    }

    /// The network's outputs, in the order [`Self::run`] returns them.
    pub fn outputs(&self) -> &[TensorSpec] {
        self.backend.outputs()
    }

    /// Run the network.
    ///
    /// Give one tensor per network input, in any order; names decide which is
    /// which. A tensor without a name is accepted when the network has a single
    /// input. The outputs come back in the order of [`Self::outputs`].
    ///
    /// ```
    /// use cv_dnn::{DnnNet, NamedTensor};
    ///
    /// # let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/weighted_sum.onnx");
    /// // total = a + b * weight, where a and b are float and weight is an integer
    /// let net = DnnNet::load(model)?;
    /// let outputs = net.run(&[
    ///     NamedTensor::new("weight", [1], vec![10i64])?,
    ///     NamedTensor::new("b", [1, 2], vec![1.0f32, 2.0])?,
    ///     NamedTensor::new("a", [1, 2], vec![0.5f32, 0.25])?,
    /// ])?;
    /// assert_eq!(outputs[0].name(), "total");
    /// assert_eq!(outputs[0].as_slice::<f32>(), Some(&[10.5, 20.25][..]));
    /// # Ok::<(), cv_dnn::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `InvalidInput` when an input is missing, unknown or given twice, or has
    /// the wrong type or shape. `RuntimeError` when the network itself fails.
    pub fn run(&self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>> {
        self.backend.run(&match_inputs(self.inputs(), inputs)?)
    }

    /// Shape of the first input, as read from the model at load time.
    ///
    /// `[batch, channels, height, width]` for an image network. Empty when the
    /// model leaves a dimension free; [`Self::inputs`] tells which.
    pub fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }

    /// Run a network with one image input and float outputs.
    ///
    /// # Arguments
    ///
    /// * `input` - Preprocessed `(channels, height, width)` tensor of exactly
    ///   the size in [`Self::input_shape`], which must have a batch of 1
    ///
    /// # Output Format
    ///
    /// Output tensors are converted to standard cv-core format:
    /// - 1D outputs: (1, 1, N)
    /// - 2D outputs: (1, H, W)
    /// - 3D outputs: (C, H, W)
    /// - 4D outputs: (C, H, W) when the NCHW batch dimension is 1. A batch other
    ///   than 1 is an error; the tensor type cannot store it.
    ///
    /// # Errors
    ///
    /// When the input does not fit, the network fails, or an output is not f32.
    /// [`Self::run`] has none of these limits.
    pub fn forward(&self, input: &Tensor<f32>) -> Result<Vec<Tensor<f32>>> {
        let &[batch, channels, height, width] = self.input_shape.as_slice() else {
            return Err(Error::InvalidInput(format!(
                "forward requires a fixed [batch, channels, height, width] input; this network \
                 has {}. Use `run`, or fix the shape with `LoadOptions::input_shape`",
                list(self.inputs())
            )));
        };
        let got = (input.shape.channels, input.shape.height, input.shape.width);
        if got != (channels, height, width) {
            return Err(Error::InvalidInput(format!(
                "input tensor shape (channels, height, width) = {got:?} does not match the \
                 model's (channels, height, width) = {:?}; the flat buffer would be silently \
                 reinterpreted as the model's layout",
                (channels, height, width)
            )));
        }

        let values = input
            .as_slice()
            .map_err(|e| Error::RuntimeError(e.to_string()))?;
        let input = NamedTensor::new("", [batch, channels, height, width], values.to_vec())?;
        self.run(&[input])?
            .into_iter()
            .map(|t| {
                let (name, dims) = (t.name().to_owned(), t.shape().to_vec());
                match t.into_data() {
                    TensorData::F32(data) => tensor_from_model_output(&dims, data),
                    other => Err(Error::InvalidInput(format!(
                        "forward returns f32 tensors but output {name:?} holds {}; use `run`",
                        other.element_type()
                    ))),
                }
            })
            .collect()
    }

    /// Turn an image into this network's input with the plainest recipe:
    /// stretch it to the input size and scale the pixels to 0..1.
    ///
    /// A model with three input channels gets the red, green and blue planes in
    /// that order; a grey image fills all three. A model with one channel gets
    /// luma with OpenCV's BT.601 weights. Most published models want something
    /// more specific (a mean and standard deviation, BGR, padding instead of
    /// stretching): use [`blob_from_images`] and [`BlobParams`] for those.
    ///
    /// # Arguments
    ///
    /// * `img` - Input image (any format supported by `image` crate)
    /// * `runner` - Resource group whose threads do the work
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the image is empty, or when the model has neither
    /// one nor three input channels: nothing says what the planes of such a
    /// model hold.
    pub fn preprocess(&self, img: &DynamicImage, runner: &ResourceGroup) -> Result<Tensor<f32>> {
        let (channels, target_h, target_w) = self.input_chw().ok_or_else(|| {
            Error::InvalidInput(format!(
                "DnnNet input shape {:?} is not rank-4 [batch, channels, height, width]",
                self.input_shape
            ))
        })?;
        preprocess_unit_range(img, channels, target_h, target_w, runner)
    }

    /// The model's `[channels, height, width]` input dims, or `None` if the
    /// loaded shape is not rank 4.
    pub fn input_chw(&self) -> Option<(usize, usize, usize)> {
        match self.input_shape.as_slice() {
            [_, c, h, w] => Some((*c, *h, *w)),
            _ => None,
        }
    }
}

fn list(specs: &[TensorSpec]) -> String {
    let specs: Vec<String> = specs.iter().map(TensorSpec::to_string).collect();
    specs.join(", ")
}

/// Put the caller's tensors in the network's order and check that they fit.
fn match_inputs<'a>(
    specs: &[TensorSpec],
    given: &'a [NamedTensor],
) -> Result<Vec<&'a NamedTensor>> {
    let invalid = |what: String| {
        Error::InvalidInput(format!("{what}; the network's inputs are {}", list(specs)))
    };
    let is_for = |t: &NamedTensor, spec: &TensorSpec| {
        t.name() == spec.name || (t.name().is_empty() && specs.len() == 1)
    };
    for (i, t) in given.iter().enumerate() {
        if !specs.iter().any(|spec| is_for(t, spec)) {
            return Err(invalid(match t.name() {
                "" => "an input tensor has no name".into(),
                name => format!("there is no input {name:?}"),
            }));
        }
        if given[..i].iter().any(|other| other.name() == t.name()) {
            return Err(invalid(format!("input {:?} is given twice", t.name())));
        }
    }
    specs
        .iter()
        .map(|spec| {
            let mut found = given.iter().filter(|t| is_for(t, spec));
            let t = found
                .next()
                .ok_or_else(|| invalid(format!("input {:?} is missing", spec.name)))?;
            if found.next().is_some() {
                return Err(invalid(format!("input {:?} is given twice", spec.name)));
            }
            if t.element_type() != spec.element_type || !spec.accepts(t.shape()) {
                return Err(invalid(format!(
                    "input {:?} is a {} tensor of shape {:?}, which does not fit",
                    spec.name,
                    t.element_type(),
                    t.shape()
                )));
            }
            Ok(t)
        })
        .collect()
}

/// Wrap a model output in a cv-core tensor.
///
/// `cv_core::TensorShape` is CHW only: it has no batch axis. A rank-4 NCHW
/// output with batch 1 is stored as `(C, H, W)`. A larger batch cannot be
/// represented, and is rejected here — building `(C, H, W)` anyway makes
/// `Tensor::from_vec` fail with a length mismatch that blames the buffer
/// instead of the unsupported batch.
fn tensor_from_model_output(dims: &[usize], data: Vec<f32>) -> Result<Tensor<f32>> {
    let tensor_shape = match dims.len() {
        1 => cv_core::TensorShape::new(1, 1, dims[0]),
        2 => cv_core::TensorShape::new(1, dims[0], dims[1]),
        3 => cv_core::TensorShape::new(dims[0], dims[1], dims[2]),
        4 => {
            let batch = dims[0];
            if batch != 1 {
                return Err(Error::InvalidInput(format!(
                    "batch size {batch} is unsupported: cv_core::Tensor is CHW and has no batch \
                     dimension, so an NCHW output cannot be stored (shape {dims:?})"
                )));
            }
            cv_core::TensorShape::new(dims[1], dims[2], dims[3])
        }
        _ => cv_core::TensorShape::new(1, 1, dims.iter().product()),
    };

    Tensor::from_vec(data, tensor_shape).map_err(|e| Error::RuntimeError(e.to_string()))
}

/// The image stretched to `target_w x target_h` as a planar `(channels, height,
/// width)` tensor of values from 0 to 1.
fn preprocess_unit_range(
    img: &DynamicImage,
    channels: usize,
    target_h: usize,
    target_w: usize,
    runner: &ResourceGroup,
) -> Result<Tensor<f32>> {
    let order = match channels {
        1 => PlaneOrder::Gray,
        3 => PlaneOrder::Rgb,
        _ => {
            return Err(Error::InvalidInput(format!(
                "the model's input has {channels} channels; an image only defines one (luma) or \
                 three (RGB), so build this input yourself and pass it to `run`"
            )));
        }
    };
    let side = |len: usize| {
        u32::try_from(len)
            .map_err(|_| Error::InvalidInput(format!("input side {len} is too large")))
    };
    let params = BlobParams {
        order,
        ..BlobParams::new(side(target_w)?, side(target_h)?)
    };
    let unit = std::array::from_fn(|v| v as f32 / 255.0);
    let images = std::slice::from_ref(img);
    let blob = runner.run(|| preprocess::blob_with(images, &params, &[unit; 3]))?;
    let TensorData::F32(data) = blob.into_data() else {
        unreachable!("a blob holds f32 values");
    };
    Tensor::from_vec(
        data,
        cv_core::TensorShape::new(channels, target_h, target_w),
    )
    .map_err(|e| Error::RuntimeError(e.to_string()))
}

#[cfg(test)]
#[path = "../tests/common/onnx.rs"]
mod onnx;

#[cfg(test)]
mod tests {
    use super::*;
    use image::GrayImage;

    #[test]
    fn test_preprocess_produces_tensor_matching_model_shape() {
        // Regression: the luma plane must be replicated to `channels` so the
        // tensor length matches TensorShape::new(channels, h, w).
        let group = cv_runtime::orchestrator::scheduler()
            .expect("scheduler")
            .get_default_group()
            .expect("default group");
        let img = DynamicImage::ImageLuma8(GrayImage::from_pixel(8, 8, image::Luma([128u8])));

        let tensor = preprocess_unit_range(&img, 3, 4, 4, &group).expect("preprocess failed");
        assert_eq!(tensor.shape.channels, 3);
        assert_eq!(tensor.shape.height, 4);
        assert_eq!(tensor.shape.width, 4);
        assert_eq!(tensor.as_slice().expect("slice").len(), 3 * 4 * 4);
    }

    #[test]
    fn test_preprocess_is_planar_chw() {
        // Each channel plane must be the whole image in row-major order, not
        // the first third of it with every pixel repeated.
        let group = cv_runtime::orchestrator::scheduler()
            .expect("scheduler")
            .get_default_group()
            .expect("default group");
        let src = GrayImage::from_fn(4, 4, |x, y| image::Luma([(16 * (y * 4 + x)) as u8]));
        let img = DynamicImage::ImageLuma8(src.clone());

        let tensor = preprocess_unit_range(&img, 3, 4, 4, &group).expect("preprocess failed");
        let data = tensor.as_slice().expect("slice");
        let plane: Vec<f32> = src.as_raw().iter().map(|&v| v as f32 / 255.0).collect();
        for c in 0..3 {
            assert_eq!(&data[c * 16..(c + 1) * 16], plane.as_slice(), "plane {c}");
        }
    }

    #[test]
    fn rank4_batch_of_one_loads_as_chw() {
        let data = vec![0.25f32; 3 * 4 * 5];
        let tensor = tensor_from_model_output(&[1, 3, 4, 5], data.clone()).expect("batch 1");
        assert_eq!(tensor.shape.channels, 3);
        assert_eq!(tensor.shape.height, 4);
        assert_eq!(tensor.shape.width, 5);
        assert_eq!(tensor.as_slice().expect("slice"), data.as_slice());
    }

    fn identity_net(dims: &str) -> DnnNet {
        DnnNet::from_bytes(&onnx::identity(dims), &LoadOptions::default()).expect("load")
    }

    #[test]
    fn a_tensor_with_the_wrong_shape_is_rejected_not_reinterpreted() {
        let net = identity_net("1,1,2,3");
        // The model wants CHW (1, 2, 3). This tensor is (1, 3, 2): the same six
        // values, but a different image - a transposed one. Re-labelling the
        // flat buffer as (1, 2, 3) silently returns a different picture.
        let input = cv_core::Tensor::from_vec(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            cv_core::TensorShape::new(1, 3, 2),
        )
        .expect("input tensor");

        let err = net
            .forward(&input)
            .expect_err("a tensor of a different shape must not be accepted");
        let msg = err.to_string();
        assert!(
            msg.contains("shape"),
            "error should name the shape mismatch, got {msg}"
        );
    }

    #[test]
    fn a_matching_tensor_still_runs_through_identity() {
        let net = identity_net("1,1,2,3");
        let data = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let input = cv_core::Tensor::from_vec(data.clone(), cv_core::TensorShape::new(1, 2, 3))
            .expect("input tensor");

        let outputs = net.forward(&input).expect("matching shape runs");
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape.channels, 1);
        assert_eq!(outputs[0].shape.height, 2);
        assert_eq!(outputs[0].shape.width, 3);
        assert_eq!(outputs[0].as_slice().expect("slice"), data.as_slice());
    }

    #[test]
    fn rank4_batch_of_two_is_rejected_before_a_lying_shape() {
        // NCHW (2, 3, 4, 5) has 120 values. Dropping the batch and labelling
        // the buffer (3, 4, 5) asks `Tensor::from_vec` for 60 and returns
        // `DimensionMismatch` ("Data size mismatch") instead of saying that a
        // batch greater than 1 cannot be stored.
        let err = tensor_from_model_output(&[2, 3, 4, 5], vec![0.0f32; 2 * 3 * 4 * 5])
            .expect_err("batch 2 is not representable");
        let msg = err.to_string();
        assert!(
            msg.to_lowercase().contains("batch"),
            "error should name the unsupported batch, got {msg}"
        );
        assert!(
            !msg.contains("Data size mismatch"),
            "shape must not be built so the length check is the one that fails: {msg}"
        );
    }
}
