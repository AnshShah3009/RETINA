//! LightGlue: matching two sets of features as a whole.

use super::{ImageFeatures, Network, table};
use crate::{DnnNet, LoadOptions, NamedTensor, TensorSpec};
use cv_core::{Error, FeatureMatch, Matches, Result};
use std::path::Path;

/// How keypoints are scaled before the network sees them.
///
/// With `(w, h)` the size of the image and `(x, y)` a keypoint in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeypointNormalization {
    /// `(x - w / 2, y - h / 2) / (max(w, h) / 2)`: what LightGlue was trained
    /// with, and what the exports of LightGlue-ONNX expect. OpenCV calls it
    /// `LG_NORM_MAX_SIDE`.
    #[default]
    LongestSide,
    /// `(2 x / w - 1, 2 y / h - 1)`: OpenCV's default for ALIKED. It distorts
    /// images that are not square.
    EachSide,
    /// `(x / (w - 1), y / (h - 1))`: OpenCV's default for DISK. It distorts
    /// images that are not square and moves the centre.
    ZeroToOne,
    /// Pixels, for exports that scale the keypoints themselves.
    None,
}

impl KeypointNormalization {
    fn apply(self, features: &ImageFeatures) -> Result<Vec<f32>> {
        let (w, h) = features.image_size();
        if self != Self::None && (w == 0 || h == 0) {
            return Err(Error::InvalidInput(format!(
                "scaling keypoints needs the size of their image, which is {w}x{h}"
            )));
        }
        let (w, h) = (f64::from(w), f64::from(h));
        let half = w.max(h) / 2.0;
        let scale = |x: f64, y: f64| match self {
            Self::LongestSide => [(x - w / 2.0) / half, (y - h / 2.0) / half],
            Self::EachSide => [2.0 * x / w - 1.0, 2.0 * y / h - 1.0],
            Self::ZeroToOne => [x / (w - 1.0).max(1.0), y / (h - 1.0).max(1.0)],
            Self::None => [x, y],
        };
        let keypoints = features.keypoints().iter();
        Ok(keypoints
            .flat_map(|k| scale(k.x, k.y).map(|v| v as f32))
            .collect())
    }
}

/// Matches features of two images with a LightGlue network.
///
/// The network belongs to one kind of features: `aliked_lightglue.onnx` only
/// works on ALIKED's. Its inputs are keypoints and descriptors of both images,
/// told apart by a 0 or 1 at the end of their names, such as `kpts0`, `kpts1`,
/// `desc0` and `desc1`. Two forms of output work:
///
/// - `matches0` with rows of two indices, and `mscores0` with their scores;
/// - `matches0`, `matches1`, `mscores0` and `mscores1`, where the first holds
///   the partner of every keypoint, or -1.
pub struct LightGlue {
    network: Box<dyn Network>,
    normalization: KeypointNormalization,
    min_score: f32,
    /// Index of the keypoints and descriptors of either image in the inputs.
    keypoints: [usize; 2],
    descriptors: [usize; 2],
    /// Index of the matches and their scores in the outputs.
    matches: usize,
    scores: usize,
    /// Whether the matches are rows of two indices.
    pairs: bool,
}

impl LightGlue {
    /// Load a network from an ONNX file.
    ///
    /// # Errors
    ///
    /// As for [`DnnNet::load_with`], and `InvalidInput` when the network has
    /// other inputs or outputs than LightGlue.
    pub fn load(path: impl AsRef<Path>, options: &LoadOptions) -> Result<Self> {
        Self::with_network(Box::new(DnnNet::load_with(path, options)?))
    }

    /// Load a network from the contents of an ONNX file.
    ///
    /// # Errors
    ///
    /// As for [`Self::load`].
    pub fn from_bytes(model: &[u8], options: &LoadOptions) -> Result<Self> {
        Self::with_network(Box::new(DnnNet::from_bytes(model, options)?))
    }

    /// Use a network that is already loaded, possibly by another engine.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the network has other inputs or outputs than
    /// LightGlue.
    pub fn with_network(network: Box<dyn Network>) -> Result<Self> {
        let find = |specs: &[TensorSpec], start: &str, end: &str| {
            let fits = |s: &TensorSpec| s.name.starts_with(start) && s.name.ends_with(end);
            specs.iter().position(fits)
        };
        let (inputs, outputs) = (network.inputs(), network.outputs());
        let found = (|| {
            Some((
                [find(inputs, "k", "0")?, find(inputs, "k", "1")?],
                [find(inputs, "desc", "0")?, find(inputs, "desc", "1")?],
                find(outputs, "matches", "0")?,
                find(outputs, "mscores", "0")?,
            ))
        })();
        let Some((keypoints, descriptors, matches, scores)) = found.filter(|_| inputs.len() == 4)
        else {
            return Err(Error::InvalidInput(format!(
                "LightGlue takes the keypoints and descriptors of two images and gives matches0 \
                 and mscores0; this network takes {} and gives {}",
                crate::list(inputs),
                crate::list(outputs)
            )));
        };
        Ok(Self {
            normalization: KeypointNormalization::default(),
            min_score: 0.0,
            keypoints,
            descriptors,
            matches,
            scores,
            pairs: find(outputs, "matches", "1").is_none(),
            network,
        })
    }

    /// Scale the keypoints in another way, if the network expects that.
    pub fn with_normalization(mut self, normalization: KeypointNormalization) -> Self {
        self.normalization = normalization;
        self
    }

    /// Drop matches with a score below this. The score is the network's
    /// confidence from 0 to 1, and the networks drop those below about 0.1
    /// themselves. The default keeps all others.
    pub fn with_min_score(mut self, min_score: f32) -> Self {
        self.min_score = min_score;
        self
    }

    /// The network and its engine.
    pub fn network(&self) -> &dyn Network {
        &*self.network
    }

    /// Match the features of two images.
    ///
    /// `query_idx` and `train_idx` of a match are places in `query` and
    /// `train`, `distance` is one minus the score, and matches are ordered by
    /// `query_idx`. No keypoint has two matches. Without keypoints on one side
    /// there are no matches.
    ///
    /// # Errors
    ///
    /// `DimensionMismatch` when the descriptors are not of the length that the
    /// network takes, `InvalidInput` when the keypoints are to be scaled by an
    /// image size of zero, and `RuntimeError` when the network fails or gives
    /// something else than matches.
    pub fn match_features(&self, query: &ImageFeatures, train: &ImageFeatures) -> Result<Matches> {
        let sides = [query, train];
        for (features, &input) in sides.iter().zip(&self.descriptors) {
            let wanted = self.network.inputs()[input].shape.last().copied().flatten();
            if wanted.is_some_and(|len| len != features.descriptor_len()) {
                return Err(Error::DimensionMismatch(format!(
                    "descriptors of {} values for a network that takes {}",
                    features.descriptor_len(),
                    self.network.inputs()[input]
                )));
            }
        }
        if query.is_empty() || train.is_empty() {
            return Ok(Matches {
                matches: Vec::new(),
                mask: None,
            });
        }

        let mut inputs = Vec::with_capacity(4);
        for (i, features) in sides.into_iter().enumerate() {
            let mut add = |input: usize, width: usize, values: Vec<f32>| {
                let name = &self.network.inputs()[input].name;
                let shape = [1, features.len(), width];
                NamedTensor::new(name, shape, values).map(|t| inputs.push(t))
            };
            add(self.keypoints[i], 2, self.normalization.apply(features)?)?;
            let descriptors = features.descriptors().to_vec();
            add(self.descriptors[i], features.descriptor_len(), descriptors)?;
        }
        let outputs = self.network.run(&inputs)?;
        let (Some(matches), Some(scores)) = (outputs.get(self.matches), outputs.get(self.scores))
        else {
            return Err(Error::RuntimeError("the network gave no matches".into()));
        };

        let count = if self.pairs {
            scores.data().len()
        } else {
            query.len()
        };
        let score = table::<f32>(scores, count, 1)?;
        let indices = table::<i64>(matches, count, if self.pairs { 2 } else { 1 })?;
        let pair = |i: usize| match self.pairs {
            true => (indices[2 * i], indices[2 * i + 1]),
            false => (i as i64, indices[i]),
        };
        let valid = |i: i64, len: usize| usize::try_from(i).is_ok_and(|i| i < len);
        let mut found: Vec<FeatureMatch> = (0..count)
            .map(|i| (pair(i), score[i]))
            .filter(|&((q, t), s)| {
                valid(q, query.len()) && valid(t, train.len()) && s >= self.min_score
            })
            .map(|((q, t), s)| FeatureMatch::new(q as i32, t as i32, 1.0 - s))
            .collect();
        found.sort_by_key(|m| m.query_idx);
        Ok(Matches {
            matches: found,
            mask: None,
        })
    }
}
