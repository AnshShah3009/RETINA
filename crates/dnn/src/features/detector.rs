//! Keypoints and descriptors from a network.

use super::dense::DenseMaps;
use super::{Candidate, ImageFeatures, Network, normalize, table, wrong_output};
use crate::{
    BlobParams, DnnNet, ElementType, LoadOptions, NamedTensor, Placement, PlaneOrder, ResizeMode,
    TensorSpec, blob_from_images,
};
use cv_core::{Error, KeyPoint, KeyPoints, Result};
use image::{DynamicImage, GrayImage};
use std::path::Path;
use tract_onnx::pb::{tensor_shape_proto::dimension, type_proto};
use tract_onnx::prelude::Framework;

/// How a network that lists keypoints says where they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeypointLayout {
    /// Pixels of the network input. What DISK gives, and the default for
    /// integers.
    Pixels,
    /// -1 is the centre of the first pixel and 1 the centre of the last. What
    /// ALIKED gives, and the default for floats.
    Normalized,
}

/// Settings of a [`FeatureDetector`].
///
/// ```
/// use cv_dnn::features::DetectorOptions;
///
/// let options = DetectorOptions::new()
///     .max_keypoints(2000)
///     .input_size(1024, 768);
/// # let _ = options;
/// ```
#[derive(Debug, Clone, Default)]
pub struct DetectorOptions {
    max_keypoints: Option<usize>,
    score_threshold: Option<f32>,
    input_size: Option<(u32, u32)>,
    resize: Option<ResizeMode>,
    keypoint_layout: Option<KeypointLayout>,
    load: LoadOptions,
}

impl DetectorOptions {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keep only the `n` keypoints with the highest scores. A network can have
    /// a limit of its own that this does not raise.
    pub fn max_keypoints(mut self, n: usize) -> Self {
        self.max_keypoints = Some(n);
        self
    }

    /// Keep only keypoints above this score.
    ///
    /// The default is 0.05 for XFeat, where the threshold applies to the
    /// probability before it is multiplied by the reliability, as in OpenCV and
    /// in the authors' code. The other networks choose for themselves, and the
    /// default keeps all.
    pub fn score_threshold(mut self, threshold: f32) -> Self {
        self.score_threshold = Some(threshold);
        self
    }

    /// Width and height of the network input, for networks that leave it free.
    /// DISK needs multiples of 16, and XFeat of 32.
    ///
    /// tract cannot load `disk.onnx` without it. An engine that can takes every
    /// image in its own size when this is not set, and then the images need
    /// such a size.
    pub fn input_size(mut self, width: u32, height: u32) -> Self {
        self.input_size = Some((width, height));
        self
    }

    /// How an image reaches the input size. By default it is stretched, except
    /// for XFeat, which gets black borders instead, as in OpenCV.
    pub fn resize(mut self, mode: ResizeMode) -> Self {
        self.resize = Some(mode);
        self
    }

    /// How to read the positions that the network lists, if the default does
    /// not fit.
    pub fn keypoint_layout(mut self, layout: KeypointLayout) -> Self {
        self.keypoint_layout = Some(layout);
        self
    }

    /// Which device and engine to use, and how many threads.
    pub fn load_options(mut self, options: LoadOptions) -> Self {
        self.load = options;
        self
    }
}

/// What the outputs of a network mean.
#[derive(Debug, Clone, Copy)]
enum Outputs {
    /// Keypoints, their scores and descriptors, at these places.
    List {
        keypoints: usize,
        scores: usize,
        descriptors: usize,
    },
    /// The maps of XFeat.
    Dense,
}

impl Outputs {
    fn recognise(specs: &[TensorSpec]) -> Result<Self> {
        if specs.len() == 3 && specs.iter().all(|s| s.shape.len() == 4) {
            return Ok(Self::Dense);
        }
        let find = |word: &str| specs.iter().position(|s| s.name.contains(word));
        match (find("keypoints"), find("scores"), find("descriptors")) {
            (Some(keypoints), Some(scores), Some(descriptors)) => Ok(Self::List {
                keypoints,
                scores,
                descriptors,
            }),
            _ => Err(Error::InvalidInput(format!(
                "a feature detector gives keypoints, scores and descriptors, or three maps like \
                 XFeat; this network gives {}",
                crate::list(specs)
            ))),
        }
    }
}

/// Finds keypoints and computes descriptors with a network.
///
/// The network takes one image, as `[1, 3, height, width]` RGB or `[1, 1,
/// height, width]` grey values from 0 to 1. Two kinds of outputs work:
///
/// - `keypoints`, `scores` and `descriptors`, one row per keypoint, as from
///   ALIKED and DISK. More inputs may ask for the largest number of keypoints
///   (an integer) and the lowest score (a float).
/// - the three maps of XFeat: descriptors, 65 logits, and reliabilities for
///   cells of 8x8 pixels.
///
/// The image is resized to the network's input size, and the keypoints are
/// mapped back to pixels of the image. They are ordered by score, best first,
/// and descriptors have length one.
///
/// [`Self::detect`] takes `&self`, so one detector can serve several threads.
pub struct FeatureDetector {
    network: Box<dyn Network>,
    outputs: Outputs,
    options: DetectorOptions,
    /// Index of the image input.
    image_input: usize,
    order: PlaneOrder,
    /// Width and height, unless every image has its own.
    size: Option<(u32, u32)>,
}

impl FeatureDetector {
    /// Load a network from an ONNX file.
    ///
    /// # Errors
    ///
    /// As for [`DnnNet::load_with`], and `InvalidInput` when the network has
    /// other inputs or outputs than a feature detector.
    pub fn load(path: impl AsRef<Path>, options: &DetectorOptions) -> Result<Self> {
        let path = path.as_ref();
        let load = options.load_options_for(|onnx| onnx.proto_model_for_path(path))?;
        let network = DnnNet::load_with(path, &load).map_err(|e| options.explain(e))?;
        Self::with_network(Box::new(network), options)
    }

    /// Load a network from the contents of an ONNX file.
    ///
    /// # Errors
    ///
    /// As for [`Self::load`].
    pub fn from_bytes(mut model: &[u8], options: &DetectorOptions) -> Result<Self> {
        let bytes = model;
        let load = options.load_options_for(|onnx| onnx.proto_model_for_read(&mut model))?;
        let network = DnnNet::from_bytes(bytes, &load).map_err(|e| options.explain(e))?;
        Self::with_network(Box::new(network), options)
    }

    /// Use a network that is already loaded, possibly by another engine. The
    /// load options have no effect.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the network has other inputs or outputs than a
    /// feature detector, or another input size than the options ask for.
    pub fn with_network(network: Box<dyn Network>, options: &DetectorOptions) -> Result<Self> {
        let outputs = Outputs::recognise(network.outputs())?;
        let inputs = network.inputs();
        let invalid =
            |what: &str| Error::InvalidInput(format!("{what}; it takes {}", crate::list(inputs)));
        let image_input = inputs
            .iter()
            .position(|s| s.shape.len() == 4 && s.element_type == ElementType::F32)
            .ok_or_else(|| invalid("the network has no float input with four axes"))?;
        let shape = &inputs[image_input].shape;
        let order = match shape[1] {
            Some(1) => PlaneOrder::Gray,
            Some(3) | None => PlaneOrder::Rgb,
            Some(_) => return Err(invalid("the network's image has neither 1 nor 3 channels")),
        };
        let side = |dim: Option<usize>, wanted: Option<u32>| match (dim, wanted) {
            (None, wanted) => Ok(wanted),
            (Some(dim), wanted) => match u32::try_from(dim) {
                Ok(dim) if wanted.is_none_or(|w| w == dim) => Ok(Some(dim)),
                _ => Err(invalid(
                    "the network has another input size than the options",
                )),
            },
        };
        let wanted = options.input_size;
        let width = side(shape[3], wanted.map(|(w, _)| w))?;
        let height = side(shape[2], wanted.map(|(_, h)| h))?;
        let size = match (width, height) {
            (Some(width), Some(height)) => Some((width, height)),
            (None, None) => None,
            _ => {
                return Err(invalid(
                    "the options must set the input size, because one side is free",
                ));
            }
        };
        Ok(Self {
            outputs,
            options: options.clone(),
            image_input,
            order,
            size,
            network,
        })
    }

    /// The network and its engine.
    pub fn network(&self) -> &dyn Network {
        &*self.network
    }

    /// Keypoints and descriptors of an image.
    ///
    /// ```no_run
    /// use cv_dnn::features::{DetectorOptions, FeatureDetector};
    ///
    /// // DISK leaves the input size open; tract wants to know it at load time.
    /// let options = DetectorOptions::new().input_size(1024, 768).max_keypoints(2000);
    /// let detector = FeatureDetector::load("disk.onnx", &options)?;
    /// let features = detector.detect(&image::open("street.png").unwrap())?;
    /// println!("{} keypoints", features.len());
    /// # Ok::<(), cv_dnn::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an image without pixels, and `RuntimeError` when the
    /// network fails or gives something else than features.
    pub fn detect(&self, image: &DynamicImage) -> Result<ImageFeatures> {
        self.run(image, None)
    }

    /// Keypoints and descriptors where `mask` is not zero.
    ///
    /// The network still sees the whole image, and [`DetectorOptions::max_keypoints`]
    /// counts what the mask leaves.
    ///
    /// # Errors
    ///
    /// As for [`Self::detect`], and `DimensionMismatch` when image and mask
    /// have different sizes.
    pub fn detect_masked(&self, image: &DynamicImage, mask: &GrayImage) -> Result<ImageFeatures> {
        let size = (image.width(), image.height());
        if mask.dimensions() != size {
            return Err(Error::DimensionMismatch(format!(
                "the mask is {:?} and the image {size:?}",
                mask.dimensions()
            )));
        }
        self.run(image, Some(mask))
    }

    fn run(&self, image: &DynamicImage, mask: Option<&GrayImage>) -> Result<ImageFeatures> {
        let image_size = (image.width(), image.height());
        let size = self.size.unwrap_or(image_size);
        let resize = self.options.resize.unwrap_or(match self.outputs {
            Outputs::List { .. } => ResizeMode::Stretch,
            Outputs::Dense => ResizeMode::Letterbox { fill: [0; 3] },
        });
        let params = BlobParams {
            order: self.order,
            resize,
            scale: 1.0 / 255.0,
            ..BlobParams::new(size.0, size.1)
        };
        let blob = blob_from_images(std::slice::from_ref(image), &params)?;
        let placement = params.placement(image_size.0, image_size.1)?;
        let outputs = self.network.run(&self.inputs(blob, mask.is_some())?)?;
        let output = |i: usize| {
            outputs
                .get(i)
                .ok_or_else(|| Error::RuntimeError(format!("the network gave no output {i}")))
        };

        match self.outputs {
            Outputs::Dense => {
                let maps = DenseMaps::new(&outputs, (size.1 as usize, size.0 as usize))?;
                let threshold = self.options.score_threshold.unwrap_or(0.05);
                let points = maps.candidates(threshold);
                let (points, keypoints) = self.select(points, &placement, image_size, mask);
                ImageFeatures::new(
                    keypoints,
                    maps.descriptors(&points),
                    maps.descriptor_len(),
                    image_size,
                )
            }
            Outputs::List {
                keypoints,
                scores,
                descriptors,
            } => {
                let scores = output(scores)?;
                let descriptors = output(descriptors)?;
                let len = *descriptors.shape().last().unwrap_or(&0);
                let rows = table::<f32>(descriptors, scores.data().len(), len)?;
                let points = self.listed(output(keypoints)?, scores, size)?;
                let (points, keypoints) = self.select(points, &placement, image_size, mask);
                let mut chosen = Vec::with_capacity(points.len() * len);
                for point in &points {
                    let start = chosen.len();
                    chosen.extend_from_slice(&rows[point.row * len..][..len]);
                    normalize(&mut chosen[start..]);
                }
                ImageFeatures::new(keypoints, chosen, len, image_size)
            }
        }
    }

    /// The network's inputs for an image. The network does not know the mask, so
    /// it has to give more keypoints than wanted if there is one.
    fn inputs(&self, blob: NamedTensor, masked: bool) -> Result<Vec<NamedTensor>> {
        let limit = match self.options.max_keypoints {
            Some(n) if masked => n.max(MANY),
            Some(n) => n,
            None => MANY,
        };
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut blob = Some(blob);
        let inputs = self.network.inputs().iter().enumerate();
        let inputs = inputs.map(|(i, spec)| {
            if i == self.image_input {
                let blob = blob.take().expect("there is one image input");
                return Ok(blob.with_name(&spec.name));
            }
            let one: Vec<usize> = spec.shape.iter().map(|d| d.unwrap_or(1)).collect();
            match spec.element_type {
                ElementType::I64 => NamedTensor::new(&spec.name, one, vec![limit]),
                ElementType::F32 => {
                    let threshold = self.options.score_threshold.unwrap_or(0.0);
                    NamedTensor::new(&spec.name, one, vec![threshold])
                }
                _ => Err(Error::InvalidInput(format!(
                    "a feature detector has no use for input {spec}"
                ))),
            }
        });
        inputs.collect()
    }

    /// The keypoints above the threshold that the network lists, in pixels of
    /// its input.
    fn listed(
        &self,
        keypoints: &NamedTensor,
        scores: &NamedTensor,
        (width, height): (u32, u32),
    ) -> Result<Vec<Candidate>> {
        let scores = scores
            .as_slice::<f32>()
            .ok_or_else(|| wrong_output(scores))?;
        let count = scores.len();
        let positions: Vec<f32> = match keypoints.element_type() {
            ElementType::F32 => table::<f32>(keypoints, count, 2)?.to_vec(),
            ElementType::I32 => {
                let values = table::<i32>(keypoints, count, 2)?.iter();
                values.map(|&v| v as f32).collect()
            }
            _ => {
                let values = table::<i64>(keypoints, count, 2)?.iter();
                values.map(|&v| v as f32).collect()
            }
        };
        let default = match keypoints.element_type() {
            ElementType::F32 => KeypointLayout::Normalized,
            _ => KeypointLayout::Pixels,
        };
        let pixel = |v: f32, size: u32| match self.options.keypoint_layout.unwrap_or(default) {
            KeypointLayout::Pixels => v,
            KeypointLayout::Normalized => (v + 1.0) * 0.5 * (size - 1) as f32,
        };
        let threshold = self.options.score_threshold.unwrap_or(f32::NEG_INFINITY);
        let (positions, _) = positions.as_chunks::<2>();
        let points = positions.iter().zip(scores).enumerate();
        Ok(points
            .filter(|&(_, (_, &score))| score > threshold)
            .map(|(row, (&[x, y], &score))| Candidate {
                x: pixel(x, width),
                y: pixel(y, height),
                score,
                row,
            })
            .collect())
    }

    /// Map the points to the image, and keep the best of those inside it and
    /// inside the mask.
    fn select(
        &self,
        points: Vec<Candidate>,
        placement: &Placement,
        (width, height): (u32, u32),
        mask: Option<&GrayImage>,
    ) -> (Vec<Candidate>, KeyPoints) {
        let to_image = |p: &Candidate| {
            // `Placement` counts from the edge of the first pixel.
            let (x, y) = placement.to_image(f64::from(p.x) + 0.5, f64::from(p.y) + 0.5);
            let inside = x >= 0.0 && y >= 0.0 && x < f64::from(width) && y < f64::from(height);
            let seen = inside && mask.is_none_or(|m| m.get_pixel(x as u32, y as u32)[0] != 0);
            let keypoint = KeyPoint::new(x - 0.5, y - 0.5).with_response(f64::from(p.score));
            seen.then_some(keypoint)
        };
        let mut chosen: Vec<_> = points
            .into_iter()
            .filter_map(|p| Some((p, to_image(&p)?)))
            .collect();
        chosen.sort_by(|(a, _), (b, _)| b.score.total_cmp(&a.score));
        chosen.truncate(self.options.max_keypoints.unwrap_or(usize::MAX));
        let (points, keypoints) = chosen.into_iter().unzip();
        (points, KeyPoints { keypoints })
    }
}

/// How many keypoints to ask a network for that wants a limit, when the options
/// have none or a mask will remove some.
const MANY: usize = 4096;

impl DetectorOptions {
    /// The load options, with the size of the image input fixed if the file
    /// leaves it open and the options do not.
    fn load_options_for(
        &self,
        read: impl FnOnce(
            &tract_onnx::Onnx,
        ) -> tract_onnx::prelude::TractResult<tract_onnx::pb::ModelProto>,
    ) -> Result<LoadOptions> {
        let Some((width, height)) = self.input_size else {
            return Ok(self.load.clone());
        };
        let model = read(&tract_onnx::onnx())
            .map_err(|e| Error::RuntimeError(format!("Failed to read ONNX model: {e:#}")))?;
        let load = self.load.clone();
        let Some(image) = free_image_input(&model) else {
            return Ok(load);
        };
        let wanted = [height as usize, width as usize];
        let fits = |(fixed, wanted): (&Option<usize>, &usize)| fixed.is_none_or(|f| f == *wanted);
        if !image.size.iter().zip(&wanted).all(fits) {
            return Err(Error::InvalidInput(format!(
                "the options ask for an input of {width}x{height}, but the network fixes one side \
                 of {:?}: height and width are {:?}",
                image.name, image.size
            )));
        }
        Ok(load.input_shape(image.name, [1, image.channels, wanted[0], wanted[1]]))
    }

    /// Say what to do when a network that did not load may lack an input size.
    fn explain(&self, error: Error) -> Error {
        match error {
            Error::RuntimeError(what) if self.input_size.is_none() => Error::RuntimeError(format!(
                "{what}; if the network leaves the size of its image open, set \
                 `DetectorOptions::input_size`"
            )),
            other => other,
        }
    }
}

/// An image input of a file.
struct ImageInput {
    name: String,
    channels: usize,
    /// Height and width, where the file fixes them.
    size: [Option<usize>; 2],
}

/// The first input with four axes, if its size is open.
fn free_image_input(model: &tract_onnx::pb::ModelProto) -> Option<ImageInput> {
    let graph = model.graph.as_ref()?;
    let is_constant = |name: &str| graph.initializer.iter().any(|t| t.name == name);
    graph.input.iter().find_map(|input| {
        let type_proto::Value::TensorType(tensor) = input.r#type.as_ref()?.value.as_ref()?;
        let dims = &tensor.shape.as_ref()?.dim;
        if dims.len() != 4 || is_constant(&input.name) {
            return None;
        }
        let size = |i: usize| match dims[i].value {
            Some(dimension::Value::DimValue(size)) => usize::try_from(size).ok(),
            _ => None,
        };
        let image = ImageInput {
            name: input.name.clone(),
            channels: size(1).unwrap_or(3),
            size: [size(2), size(3)],
        };
        image.size.contains(&None).then_some(image)
    })
}
