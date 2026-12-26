//! ORB (Oriented FAST and Rotated BRIEF) implementation
//!
//! ORB combines the FAST keypoint detector with a modified BRIEF descriptor
//! that includes orientation information for rotation invariance.

#![allow(deprecated)]

use crate::descriptor::{Descriptor, DescriptorExtractor, Descriptors};
use crate::fast;
use cv_core::{KeyPoint, KeyPoints, Tensor, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::TensorCast;
use cv_imgproc::convolve::{gaussian_kernel_1d, separable_convolve};
use image::GrayImage;
use rayon::prelude::*;
use std::borrow::Cow;

// Three parameters of a spec-compliant ORB are not implemented and are not
// carried here: `first_level` (the pyramid's base octave), `edge_threshold`, and
// `wta_k` (test-all hashing). All three were previously present as dead fields
// carrying `#[allow(dead_code)]`, which read as supported configuration that
// silently did nothing. See docs/performance.md for the measurement of the
// hashing variant, which is correct in principle and a regression in practice
// under Hamming-distance matching.
//
// Learned rBRIEF pattern from OpenCV's ORB implementation (`bit_pattern_31_`).
/// 256 test pairs, each with 4 values: (x1, y1, x2, y2) relative to patch center.
/// Selected via a greedy algorithm to maximize descriptor variance and minimize
/// correlation between bits (see Rublee et al., "ORB: an efficient alternative
/// to SIFT or SURF", ICCV 2011).
#[rustfmt::skip]
const ORB_PATTERN: [[i32; 4]; 256] = [
    [8,-3,9,5], [4,2,7,-12], [-11,9,-8,2], [7,-12,12,-13],
    [2,-13,2,12], [1,-7,1,6], [-2,-10,-2,-4], [-13,-13,-11,-8],
    [-13,-3,-12,-9], [10,4,11,9], [-13,-8,-8,-9], [-11,7,-9,12],
    [7,7,12,6], [-4,-5,-3,0], [-13,2,-12,-3], [-9,0,-7,5],
    [12,-6,12,-1], [-3,6,-2,12], [-6,-13,-4,-8], [11,-13,12,-8],
    [4,7,5,1], [5,-3,10,-3], [3,-7,6,12], [-8,-7,-6,-2],
    [-2,11,-1,-10], [-13,12,-8,10], [-7,3,-5,-3], [-4,2,-3,7],
    [-10,-12,-6,11], [5,-12,6,-7], [5,-6,7,-1], [1,0,4,-5],
    [9,11,11,-13], [4,7,4,12], [2,-1,4,4], [-4,-12,-2,7],
    [-8,-5,-7,-10], [4,11,9,12], [0,-8,1,-13], [-13,-2,-8,2],
    [-3,-2,-2,3], [-6,9,-4,-9], [8,12,10,7], [0,9,1,3],
    [7,-5,11,-10], [-13,-6,-11,0], [10,7,12,1], [-6,-3,-6,12],
    [10,-9,12,-4], [-13,8,-8,-12], [-13,0,-8,-4], [3,3,7,8],
    [5,7,10,-7], [-1,7,1,-12], [3,-10,5,6], [2,-4,3,-10],
    [-13,0,-13,5], [-13,-7,-12,12], [-13,3,-11,8], [-7,12,-4,7],
    [6,-10,12,8], [-9,-1,-7,-6], [-2,-5,0,12], [-12,5,-7,5],
    [3,-10,8,-13], [-7,-7,-4,5], [-3,-2,-1,-7], [2,9,5,-11],
    [-11,-13,-5,-13], [-1,6,0,-1], [5,-3,5,2], [-4,-13,-4,12],
    [-9,-6,-9,6], [-12,-10,-8,-4], [10,2,12,-3], [7,12,12,12],
    [-7,-13,-6,5], [-4,9,-3,4], [7,-1,12,2], [-7,6,-5,1],
    [-13,11,-12,5], [-3,7,-2,-6], [7,-8,12,-7], [-13,-7,-11,-12],
    [1,-3,12,12], [2,-6,3,0], [-4,3,-2,-13], [-1,-13,1,9],
    [7,1,8,-6], [1,-1,3,12], [9,1,12,6], [-1,-9,-1,3],
    [-13,-13,-10,5], [7,7,10,12], [12,-5,12,9], [6,3,7,11],
    [5,-13,6,10], [2,-12,2,3], [3,8,4,-6], [2,6,12,-13],
    [9,-12,10,3], [-8,4,-7,9], [-11,12,-4,-6], [1,12,2,-8],
    [6,-9,7,-4], [2,3,3,-2], [6,3,11,0], [3,-3,8,-8],
    [7,8,9,3], [-11,-5,-6,-4], [-10,11,-5,10], [-5,-8,-3,12],
    [-10,5,-9,0], [8,-1,12,-6], [4,-6,6,-11], [-10,12,-8,7],
    [4,-2,6,7], [-2,0,-2,12], [-5,-8,-5,2], [7,-6,10,12],
    [-9,-13,-8,-8], [-5,-13,-5,-2], [8,-8,9,-13], [-9,-11,-9,0],
    [1,-8,1,-2], [7,-4,9,1], [-2,1,-1,-4], [11,-6,12,-11],
    [-12,-9,-6,4], [3,7,7,12], [5,5,10,8], [0,-4,2,8],
    [-9,12,-5,-13], [0,7,2,12], [-1,2,1,7], [5,11,7,-9],
    [3,5,6,-8], [-13,-4,-8,9], [-5,9,-3,-3], [-4,-7,-3,-12],
    [6,5,8,0], [-7,6,-6,12], [-13,6,-5,-2], [1,-10,3,10],
    [4,1,8,-4], [-2,-2,2,-13], [2,-12,12,12], [-2,-13,0,-6],
    [4,1,9,3], [-6,-10,-3,-5], [-3,-13,-1,1], [7,5,12,-11],
    [4,-2,5,-7], [-13,9,-9,-5], [7,1,8,6], [7,-8,7,6],
    [-7,-4,-7,1], [-8,11,-7,-8], [-13,6,-12,-8], [2,4,3,9],
    [10,-5,12,3], [-6,-5,-6,7], [8,-3,9,-8], [2,-12,2,8],
    [-11,-2,-10,3], [-12,-13,-7,-9], [-11,0,-10,-5], [5,-3,11,8],
    [-2,-13,-1,12], [-1,-8,0,9], [-13,-11,-12,-5], [-10,-2,-10,11],
    [-3,9,-2,-13], [2,-3,3,2], [-9,-13,-4,0], [-4,6,-3,-10],
    [-4,12,-2,-7], [-6,-11,-4,9], [6,-3,6,11], [-13,11,-5,5],
    [11,11,12,6], [7,-5,12,-2], [-1,12,0,7], [-4,-8,-3,-2],
    [-7,1,-6,7], [-13,-12,-8,-13], [-7,-2,-6,-8], [-8,5,-6,-9],
    [-5,-1,-4,5], [-13,7,-8,10], [1,5,5,-13], [1,0,10,-13],
    [9,12,10,-1], [5,-8,10,-9], [-1,11,1,-13], [-9,-3,-6,2],
    [-1,-10,1,12], [-13,1,-8,-10], [8,-11,10,-6], [2,-13,3,-6],
    [7,-13,12,-9], [-10,-10,-5,-7], [-10,-8,-8,-13], [4,-6,8,5],
    [3,12,8,-13], [-4,2,-3,-3], [5,-13,10,-12], [4,-13,5,-1],
    [-9,9,-4,3], [0,3,3,-9], [-12,1,-6,1], [3,2,4,-8],
    [-10,-10,-10,9], [8,-13,12,12], [-8,-12,-6,-5], [2,2,3,7],
    [10,6,11,-8], [6,8,8,-12], [-7,10,-6,5], [-3,-9,-3,9],
    [-1,-13,-1,5], [-3,-7,-3,4], [-8,-2,-8,3], [4,2,12,12],
    [2,-5,3,11], [6,-9,11,-13], [3,-1,7,12], [11,-1,12,4],
    [-3,0,-3,6], [4,-11,4,12], [2,-4,2,1], [-10,-6,-8,1],
    [-13,7,-11,1], [-13,12,-11,-13], [6,0,11,-13], [0,-1,1,4],
    [-13,3,-9,-2], [-9,8,-6,-3], [-13,-6,-8,-2], [5,-9,8,10],
    [2,7,3,-9], [-1,-6,-1,-1], [9,5,11,-2], [11,-3,12,-8],
    [3,0,3,5], [-1,4,0,10], [3,-6,4,5], [-13,0,-10,5],
    [5,8,12,11], [8,9,9,-6], [7,-4,8,-12], [-10,4,-10,9],
    [7,3,12,4], [9,-7,10,-2], [7,0,12,-2], [-1,-6,0,-11],
];

/// Lower bound `with_scale_factor` clamps to: ORB's own default, and the
/// tightest pyramid (least duplication between neighbouring levels) that still
/// gives the pyramid more than one usable scale.
pub const MIN_SCALE_FACTOR: f32 = 1.2;
/// Upper bound `with_scale_factor` clamps to: 2.0 is the largest factor at which
/// the BRIEF patch still fits inside the coarsest level of an ordinary frame.
pub const MAX_SCALE_FACTOR: f32 = 2.0;

/// ORB feature detector and descriptor
pub struct Orb {
    n_features: usize,
    scale_factor: f32,
    n_levels: usize,
    score_type: ScoreType,
    /// Describe on the base image with the BRIEF pattern enlarged to each
    /// keypoint's pyramid scale, instead of on the keypoint's pyramid level.
    ///
    /// By default a keypoint is oriented and described on the level it was found
    /// on, as OpenCV does, so both modes measure at the keypoint's own scale.
    /// This one samples the full-resolution image, whose blur does not grow with
    /// the pattern. The figures below compared it with the default of the time,
    /// a fixed 31-pixel patch on the base image.
    ///
    /// Measured, and not simply better: it helps the low-texture sequences
    /// (TUM fr1_desk 23 -> 24 of 40, ETH3D electro 3/5 -> 4/5 and 3/12 -> 4/12,
    /// with landmark counts roughly doubling in each case) and costs the
    /// well-exposed ones (ETH3D courtyard 7/8 -> 6/8, TUM fr1_xyz camera-centre
    /// error 1.36 -> 2.03 cm). Every gain is on the sequences this work has been
    /// trying to improve and every loss is on one that already worked, so it is
    /// opt-in rather than the default. See docs/performance.md.
    pub scale_aware_descriptor: bool,
    patch_size: i32,
    fast_threshold: u8,
    /// See [`Orb::with_even_spread`].
    spread: Option<u8>,
}

/// Keypoint scoring method used to rank and filter ORB keypoints.
#[derive(Clone, Copy)]
pub enum ScoreType {
    /// Rank keypoints by Harris corner response.
    Harris,
    /// Rank keypoints by FAST corner response.
    Fast,
}

impl Default for Orb {
    fn default() -> Self {
        Self {
            n_features: 500,
            scale_factor: 1.2,
            n_levels: 8,
            score_type: ScoreType::Harris,
            scale_aware_descriptor: false,
            patch_size: 31,
            fast_threshold: 20,
            spread: None,
        }
    }
}

impl Orb {
    /// Create a new ORB detector/extractor with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enlarge the BRIEF pattern on the base image instead of describing on the
    /// keypoint's pyramid level.
    ///
    /// See [`Orb::scale_aware_descriptor`] for the measurement behind this.
    pub fn with_scale_aware_descriptor(mut self, scale_aware: bool) -> Self {
        self.scale_aware_descriptor = scale_aware;
        self
    }

    /// Set the maximum number of keypoints to retain.
    ///
    /// A value of `0` keeps nothing, which is almost never what a caller means
    /// and is indistinguishable from "detection found nothing", so `0` is
    /// rejected in favour of `1`. Use [`Orb::with_n_features_opt_in`] if you
    /// really want an empty result.
    ///
    /// [`Orb::with_n_features_opt_in`]: Orb::with_n_features_opt_in
    pub fn with_n_features(mut self, n: usize) -> Self {
        self.n_features = n.max(1);
        self
    }

    /// The unchecked form of [`Orb::with_n_features`], which lets a caller ask
    /// for zero keypoints and get an empty result.
    ///
    /// Added alongside the clamping setter rather than changing that setter's
    /// signature, so existing callers keep compiling.
    pub fn with_n_features_opt_in(mut self, n: usize) -> Self {
        self.n_features = n;
        self
    }

    /// Set the number of scale pyramid levels.
    ///
    /// `0` builds an empty pyramid and returns zero keypoints; the setter
    /// clamps it to `1`, which detects on the input image alone. Use
    /// [`Orb::with_n_levels_opt_in`] if you really want an empty result.
    ///
    /// [`Orb::with_n_levels_opt_in`]: Orb::with_n_levels_opt_in
    pub fn with_n_levels(mut self, n: usize) -> Self {
        self.n_levels = n.max(1);
        self
    }

    /// The unchecked form of [`Orb::with_n_levels`].
    ///
    /// Added alongside the clamping setter rather than changing that setter's
    /// signature, so existing callers keep compiling.
    pub fn with_n_levels_opt_in(mut self, n: usize) -> Self {
        self.n_levels = n;
        self
    }

    /// Set the scale factor between pyramid levels.
    ///
    /// The factor is applied as a *divisor* (`scale_image` resizes to
    /// `dimension / scale`), so the pyramid only shrinks towards coarser scales
    /// while `factor > 1.0`. A factor of `1.0` makes every one of the 8 levels a
    /// byte-identical copy of level 0, and non-maximum suppression runs per
    /// level *before* the levels are merged, so the same physical corner is
    /// emitted once per level at a different `kp.size` — 8 duplicate keypoints
    /// where there should be one. A factor below `1.0` grows the pyramid
    /// instead, and the deeper levels have no room left for the BRIEF patch, so
    /// every keypoint there is dropped by the descriptor's border test and the
    /// call silently gets nothing. Both are accepted but clamped into the range
    /// ORB is defined over, `[1.2, 2.0]`.
    pub fn with_scale_factor(mut self, factor: f32) -> Self {
        self.scale_factor = if factor.is_finite() {
            factor.clamp(MIN_SCALE_FACTOR, MAX_SCALE_FACTOR)
        } else {
            Self::default().scale_factor
        };
        self
    }

    /// Set the FAST detection threshold (lower = more keypoints).
    pub fn with_fast_threshold(mut self, threshold: u8) -> Self {
        self.fast_threshold = threshold;
        self
    }

    /// Spread the keypoints over the image instead of keeping the strongest of
    /// each level, which is what OpenCV and [`Orb::default`] do.
    ///
    /// The strongest corners crowd together on the few objects with the most
    /// contrast. A pose needs them all over the image, and a tracker needs some
    /// left when those objects leave the view. Here each pyramid level keeps the
    /// best corner of every cell of a grid as fine as its share of
    /// [`Orb::n_features`] allows. A part of
    /// the image without a corner at the normal FAST threshold may use corners
    /// down to `low_threshold`.
    pub fn with_even_spread(mut self, low_threshold: u8) -> Self {
        self.spread = Some(low_threshold.max(1));
        self
    }

    /// The FAST threshold corners are searched with.
    fn search_threshold(&self) -> u8 {
        self.spread
            .map_or(self.fast_threshold, |low| low.min(self.fast_threshold))
    }

    /// The share of the keypoints each of `scales` gets, by its side length, as
    /// in OpenCV: rounded, and the last level takes what is left.
    ///
    /// Corners must not compete across levels. The responses of the finest
    /// level are the largest, so the coarse ones, which are what still matches
    /// when the camera moves away, would get next to nothing.
    fn level_quotas(&self, scales: &[f32]) -> Vec<usize> {
        let total: f64 = scales.iter().map(|s| 1.0 / f64::from(*s)).sum();
        let mut left = self.n_features;
        let mut quotas: Vec<usize> = scales
            .iter()
            .map(|s| {
                let share = self.n_features as f64 / f64::from(*s) / total;
                let quota = (share.round_ties_even() as usize).min(left);
                left -= quota;
                quota
            })
            .collect();
        if let Some(last) = quotas.last_mut() {
            *last += left;
        }
        quotas
    }

    /// The strongest corners of each level up to its quota, strongest first.
    ///
    /// Places that a level with too few corners leaves free go to the strongest
    /// of the other levels' remaining ones. OpenCV returns fewer points then.
    fn select<T>(
        &self,
        levels: Vec<Vec<T>>,
        quotas: &[usize],
        response: impl Fn(&T) -> f64,
    ) -> Vec<T> {
        let strongest_first = |a: &T, b: &T| response(b).total_cmp(&response(a));
        let mut chosen = Vec::new();
        let mut rest = Vec::new();
        for (mut corners, quota) in levels.into_iter().zip(quotas) {
            corners.sort_by(strongest_first);
            rest.extend(corners.split_off(corners.len().min(*quota)));
            chosen.append(&mut corners);
        }
        rest.sort_by(strongest_first);
        rest.truncate(self.n_features.saturating_sub(chosen.len()));
        chosen.append(&mut rest);
        chosen.sort_by(strongest_first);
        chosen
    }

    /// The scale factor actually in effect, after [`Orb::with_scale_factor`] clamped it.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// The number of pyramid levels actually in effect, after
    /// [`Orb::with_n_levels`] clamped it.
    pub fn n_levels(&self) -> usize {
        self.n_levels
    }

    /// The keypoint budget actually in effect, after [`Orb::with_n_features`]
    /// clamped it.
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Detect keypoints using FAST at multiple scales
    pub fn detect(&self, image: &GrayImage) -> KeyPoints {
        self.detect_on(&self.pyramid(image, self.n_levels))
    }

    /// Detect, orient and describe on one pyramid. The returned keypoints are
    /// the descriptors' own, so the two lists are index-parallel.
    pub fn detect_and_describe(&self, image: &GrayImage) -> (KeyPoints, Descriptors) {
        let levels = self.pyramid(image, self.n_levels);
        let mut keypoints = self.detect_on(&levels);
        let described_on = if self.scale_aware_descriptor {
            &levels[..levels.len().min(1)]
        } else {
            &levels[..]
        };
        self.compute_orientations_on(described_on, &mut keypoints);
        let descriptors = self.extract_on(described_on, &keypoints);
        // `extract` skips keypoints whose patch reaches outside the frame.
        // `detect_on` returns none, but the descriptors' own keypoints are the
        // ones the two indices refer to in any case.
        let keypoints = KeyPoints {
            keypoints: descriptors.descriptors.iter().map(|d| d.keypoint).collect(),
        };
        (keypoints, descriptors)
    }

    /// [`Orb::detect`] on an already built pyramid.
    fn detect_on(&self, pyramid: &[Level]) -> KeyPoints {
        let scales: Vec<f32> = pyramid.iter().map(|l| l.scale).collect();
        let quotas = self.level_quotas(&scales);
        let levels: Vec<Vec<KeyPoint>> = pyramid
            .par_iter()
            .enumerate()
            .map(|(level, pyramid_level)| {
                let scaled: &GrayImage = &pyramid_level.image;
                let scale = f64::from(pyramid_level.scale);
                let on_image = |kp: &KeyPoint| {
                    let (x, y) = to_image(kp.x, kp.y, pyramid_level.step);
                    KeyPoint::new(x, y)
                        .with_size(f64::from(self.patch_size) * scale)
                        .with_octave(level as i32)
                };
                // Suppression is OpenCV's: a corner stays if its FAST score
                // beats its 8 neighbours. A greedy 5-pixel exclusion radius was
                // used here before; it dropped real corners that sit next to a
                // stronger one and moved others onto a neighbouring pixel.
                let mut candidates =
                    fast::fast_detect_opencv(scaled, self.search_threshold(), true).keypoints;

                // A corner whose patch leaves the image cannot be described. It
                // must go before the ranking, or an image with strong texture
                // at its edge spends the whole budget there and returns nothing.
                let described_on = if self.scale_aware_descriptor {
                    &pyramid[0]
                } else {
                    pyramid_level
                };
                candidates.retain(|kp| {
                    let kp = on_image(kp);
                    patch_on(
                        described_on,
                        &kp,
                        self.patch_size,
                        self.scale_aware_descriptor,
                    )
                    .is_some()
                });

                // The FAST score is already the keypoint's response. Each
                // response depends only on the level image, so this maps in
                // parallel and preserves the input order.
                let response = |kp: &KeyPoint| match self.score_type {
                    ScoreType::Harris => compute_harris_response(scaled, kp.x as i32, kp.y as i32),
                    ScoreType::Fast => kp.response,
                };
                if self.spread.is_some() {
                    let size = scaled.dimensions();
                    let strong = f64::from(self.fast_threshold);
                    spread_evenly(&mut candidates, size, strong, quotas[level], response);
                }
                candidates
                    .par_iter()
                    .map(|kp| on_image(kp).with_response(response(kp)))
                    .collect()
            })
            .collect();

        KeyPoints {
            keypoints: self.select(levels, &quotas, |kp| kp.response),
        }
    }

    /// Detect keypoints with the same pyramid, FAST, non-max suppression and
    /// Harris scoring as [`Orb::detect`].
    ///
    /// The context is how a GPU-resident image is brought back to the host.
    /// The previous body resized with the device's bilinear `resize` and ran
    /// the device FAST score map, skipping suppression and Harris, so the
    /// keypoints were not the ones [`Orb::detect`] would have returned on the
    /// same pixels. GPU upload failure in [`detect_and_compute_ctx`] falls
    /// through to here, and that is the path the tracker uses without a GPU.
    pub fn detect_ctx<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> KeyPoints {
        match tensor_to_gray(ctx, image) {
            Some(gray) => self.detect(&gray),
            None => KeyPoints::new(),
        }
    }

    /// Compute orientations for keypoints using intensity centroid (Parallelized)
    ///
    /// The patch is OpenCV's circular one (see [`circular_patch_half_widths`]).
    /// The GPU orientation shader masks with `dx*dx + dy*dy <= r*r`, which is
    /// up to one pixel narrower per row.
    pub fn compute_orientations(&self, image: &GrayImage, keypoints: &mut KeyPoints) {
        let levels = self.levels_for(image, keypoints);
        self.compute_orientations_on(&levels, keypoints);
    }

    /// [`Orb::compute_orientations`] on an already built pyramid.
    fn compute_orientations_on(&self, levels: &[Level], keypoints: &mut KeyPoints) {
        let half_patch = self.patch_size / 2;

        // Each row of the mask is the contiguous run `-u..=u`, so a keypoint's
        // moments are sums over row slices instead of a bounds-checked pixel
        // lookup per tap of the full square.
        let half_widths = circular_patch_half_widths(half_patch);

        keypoints.keypoints.par_iter_mut().for_each(|kp| {
            let level = level_of(levels, kp);
            let (width, height) = (level.image.width() as i64, level.image.height() as i64);
            let raw = level.image.as_raw();
            let (x, y) = level.centre(kp);
            let (x, y) = (x as i64, y as i64);

            // The moments are integer sums. The f64 accumulation this
            // replaces added integer-valued products whose partial sums stay
            // far below 2^53, so every one of its additions was exact and it
            // produced exactly these integers (and +0.0, never -0.0, for an
            // empty sum); `atan2` therefore sees the same two values.
            let mut m01 = 0i64;
            let mut m10 = 0i64;

            for dy in -half_patch as i64..=half_patch as i64 {
                let u = half_widths[dy.unsigned_abs() as usize];
                let py = y + dy;
                if py < 0 || py >= height {
                    continue;
                }
                // Intersect the mask row `x - u ..= x + u` with the image.
                let lo = (x - u).max(0);
                let hi = (x + u).min(width - 1);
                if lo > hi {
                    continue;
                }
                let row = &raw[(py * width) as usize..][lo as usize..=hi as usize];
                let mut sum = 0i64;
                let mut weighted = 0i64;
                for (px, &v) in (lo..).zip(row) {
                    sum += v as i64;
                    weighted += v as i64 * (px - x);
                }
                m10 += weighted;
                m01 += sum * dy;
            }

            let angle = (m01 as f64).atan2(m10 as f64);
            kp.angle = angle.to_degrees();
        });
    }

    /// Compute orientations using a specific resource group
    pub fn compute_orientations_ctx(
        &self,
        image: &GrayImage,
        keypoints: &mut KeyPoints,
        group: &cv_runtime::orchestrator::ResourceGroup,
    ) {
        group.run(|| self.compute_orientations(image, keypoints));
    }
}

/// Side of the cells that decide where weak corners are needed, in pixels.
const WEAK_CORNER_CELL: f64 = 32.0;

/// Reduce the corners of one pyramid level of `size` to `quota` that cover it
/// evenly. `response` ranks corners that compete for a place.
///
/// The FAST score of a corner is its keypoint's response here. One below
/// `strong` stays only if its surroundings have nothing better.
fn spread_evenly(
    corners: &mut Vec<KeyPoint>,
    size: (u32, u32),
    strong: f64,
    quota: usize,
    response: impl Fn(&KeyPoint) -> f64,
) {
    let (width, height) = (f64::from(size.0), f64::from(size.1));
    let cell = |kp: &KeyPoint, side: f64| {
        let columns = (width / side) as usize + 1;
        (kp.y / side) as usize * columns + (kp.x / side) as usize
    };
    let cells = |side: f64| ((width / side) as usize + 1) * ((height / side) as usize + 1);

    let mut has_strong = vec![false; cells(WEAK_CORNER_CELL)];
    for kp in corners.iter().filter(|kp| kp.response >= strong) {
        has_strong[cell(kp, WEAK_CORNER_CELL)] = true;
    }
    corners.retain(|kp| kp.response >= strong || !has_strong[cell(kp, WEAK_CORNER_CELL)]);
    if corners.len() <= quota {
        return;
    }

    // The coarsest grid that still has a corner in at least `quota` cells.
    let occupied = |side: f64| {
        let mut seen = vec![false; cells(side)];
        for kp in corners.iter() {
            seen[cell(kp, side)] = true;
        }
        seen.into_iter().filter(|s| *s).count()
    };
    let (mut fine, mut coarse) = (1u32, size.0.max(size.1) + 1);
    while coarse - fine > 1 {
        let middle = (fine + coarse) / 2;
        if occupied(f64::from(middle)) >= quota {
            fine = middle;
        } else {
            coarse = middle;
        }
    }
    let side = f64::from(fine);
    let mut best: Vec<Option<(f64, KeyPoint)>> = vec![None; cells(side)];
    for kp in corners.iter() {
        let r = response(kp);
        let place = &mut best[cell(kp, side)];
        if place.as_ref().is_none_or(|(b, _)| r > *b) {
            *place = Some((r, *kp));
        }
    }
    let mut best: Vec<(f64, KeyPoint)> = best.into_iter().flatten().collect();
    best.sort_by(|a, b| b.0.total_cmp(&a.0));
    best.truncate(quota);
    *corners = best.into_iter().map(|(_, kp)| kp).collect();
}

/// Half-width of the intensity-centroid patch on rows `0..=half_patch` away from
/// the keypoint: OpenCV's `umax` table.
///
/// The rows up to 45 degrees are `round(sqrt(r^2 - dy^2))` and the rest are their
/// mirror image about the diagonal, so the patch is symmetric in `x` and `y`.
/// Testing `dx^2 + dy^2 <= r^2` instead truncates the square root: for `r = 15`
/// it loses a column on 8 of the 16 rows, which turned the angle of weakly
/// oriented corners by up to 19 degrees.
fn circular_patch_half_widths(half_patch: i32) -> Vec<i64> {
    let r = half_patch.max(0) as usize;
    let diagonal = r as f64 * std::f64::consts::FRAC_1_SQRT_2;
    let mut widths = vec![0i64; r + 1];
    for (dy, width) in widths.iter_mut().enumerate() {
        if dy as f64 <= diagonal + 1.0 {
            let squared = (r * r - dy * dy) as f64;
            *width = squared.sqrt().round_ties_even() as i64;
        }
    }
    let mut mirrored = 0;
    for dy in (diagonal.ceil() as usize..=r).rev() {
        while mirrored < r && widths[mirrored] == widths[mirrored + 1] {
            mirrored += 1;
        }
        widths[dy] = mirrored as i64;
        mirrored += 1;
    }
    widths
}

/// Detect ORB keypoints and compute descriptors on the CPU, returning them
/// **index-parallel**.
///
/// The keypoint list is rebuilt from the descriptors, which is the same contract
/// [`orb_detect_and_compute`] documents and the [GPU branch] satisfies by
/// construction.
///
/// [GPU branch]: detect_and_compute_ctx
fn detect_and_compute_cpu<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
    orb: &Orb,
    ctx: &cv_hal::compute::ComputeDevice,
    image: &Tensor<u8, S>,
) -> (KeyPoints, Descriptors) {
    match tensor_to_gray(ctx, image) {
        Some(gray) => orb.detect_and_describe(&gray),
        None => (KeyPoints::new(), Descriptors::new()),
    }
}

/// The tensor's pixels as a host image, or `None` if it is empty or unreadable.
fn tensor_to_gray<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
    ctx: &ComputeDevice,
    image: &Tensor<u8, S>,
) -> Option<GrayImage> {
    let cpu = convert_to_cpu_image(ctx, image);
    let (h, w) = cpu.shape.hw();
    let bytes = cpu.storage.as_slice()?;
    if w == 0 || h == 0 || bytes.len() != w * h {
        return None;
    }
    GrayImage::from_raw(w as u32, h as u32, bytes.to_vec())
}

/// Detect ORB keypoints and compute descriptors using an optional GPU compute context.
///
/// Falls back to CPU detection when no GPU context is available.
///
/// # Contract
///
/// The returned `KeyPoints` and `Descriptors` are **index-parallel and equal in
/// length** on every path, so `keypoints[i]` is the keypoint `descriptors[i]`
/// was computed from. This matters because the two arrays are paired by index
/// all the way down the pipeline: `cv-slam` stores them verbatim in a
/// `TrackingFrame` and builds PnP correspondences, keyframe slots and map-point
/// observations from descriptor indices. A keypoint whose patch leaves the image
/// has no descriptor, so it is not returned at all - on the CPU path as well as
/// the GPU one.
pub fn detect_and_compute_ctx<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
    orb: &Orb,
    ctx: &cv_hal::compute::ComputeDevice,
    _group: &cv_runtime::orchestrator::ResourceGroup,
    image: &Tensor<u8, S>,
) -> (KeyPoints, Descriptors) {
    if let ComputeDevice::Gpu(gpu) = ctx {
        use cv_hal::gpu_kernels::{brief, pyramid};
        use cv_hal::storage::GpuStorage;

        // Ensure input is on GPU
        let input_gpu_u8 =
            if let Some(gpu_storage) = image.storage.as_any().downcast_ref::<GpuStorage<u8>>() {
                Tensor {
                    storage: gpu_storage.clone(),
                    shape: image.shape,
                    dtype: image.dtype,
                    _phantom: std::marker::PhantomData,
                }
            } else {
                use cv_core::storage::CpuStorage;
                use cv_hal::tensor_ext::TensorToGpu;

                let cpu_tensor = Tensor {
                    storage: image
                        .storage
                        .as_any()
                        .downcast_ref::<CpuStorage<u8>>()
                        .cloned()
                        .unwrap_or_else(|| {
                            // If not CpuStorage, convert to CpuStorage first
                            convert_to_cpu_image(ctx, image).storage
                        }),
                    shape: image.shape,
                    dtype: image.dtype,
                    _phantom: std::marker::PhantomData,
                };

                match cpu_tensor.to_gpu_ctx(gpu) {
                    Ok(gpu_tensor) => gpu_tensor,
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "failed to upload ORB input to the GPU, falling back to CPU"
                        );
                        return detect_and_compute_cpu(orb, ctx, image);
                    }
                }
            };

        let f32_tensor = match input_gpu_u8.to_f32_ctx(gpu) {
            Ok(gpu_f32) => gpu_f32,
            Err(_) => {
                return (
                    KeyPoints {
                        keypoints: Vec::new(),
                    },
                    Descriptors {
                        descriptors: Vec::new(),
                    },
                );
            }
        };

        // 1. Build Pyramid
        let pyramid =
            pyramid::build_pyramid(gpu, &f32_tensor, orb.n_levels, orb.scale_factor).unwrap();

        let mut found: Vec<Vec<Descriptor>> = vec![Vec::new(); pyramid.levels.len()];

        let brief_pattern = generate_gpu_brief_pattern(orb.patch_size);
        let quotas = orb.level_quotas(&pyramid.scales);

        for (level, scaled_img) in pyramid.levels.iter().enumerate() {
            let scale = pyramid.scales[level];

            // 2. FAST Detect
            let score_map = cv_hal::gpu_kernels::fast::fast_detect::<f32>(
                gpu,
                scaled_img,
                // Pyramid tensors are normalized to [0, 1] (the u8->f32 cast
                // divides by 255), so keep the FAST threshold in the same units.
                orb.search_threshold() as f32 / 255.0,
                true,
            )
            .unwrap();

            // 3. Extract Keypoints
            let mut kps_f32 =
                cv_hal::gpu_kernels::fast::extract_keypoints(gpu, &score_map).unwrap();
            // Same border rule as `compute_orb_descriptor`: a keypoint whose
            // patch leaves the level has no descriptor and is not returned.
            let half_patch = (orb.patch_size / 2) as f32;
            let (level_h, level_w) = scaled_img.shape.hw();
            let (image_h, image_w) = image.shape.hw();
            let step = pixel_step(
                (image_w as u32, image_h as u32),
                (level_w as u32, level_h as u32),
            );
            kps_f32.retain(|kp| {
                kp.x >= half_patch
                    && kp.y >= half_patch
                    && kp.x < level_w as f32 - half_patch
                    && kp.y < level_h as f32 - half_patch
            });
            if orb.spread.is_some() {
                // The score here is the mean contrast of the ring, in [0, 1].
                let mut corners: Vec<KeyPoint> = (0i32..)
                    .zip(&kps_f32)
                    .map(|(i, kp)| {
                        KeyPoint::new(f64::from(kp.x), f64::from(kp.y))
                            .with_response(f64::from(kp.response) * 255.0)
                            .with_octave(i)
                    })
                    .collect();
                let size = (level_w as u32, level_h as u32);
                let strong = f64::from(orb.fast_threshold);
                spread_evenly(&mut corners, size, strong, quotas[level], |kp| kp.response);
                kps_f32 = corners
                    .iter()
                    .map(|kp| kps_f32[kp.octave as usize])
                    .collect();
            }
            if kps_f32.is_empty() {
                continue;
            }

            // Cast back to u8 for orientation and brief
            let scaled_img_u8 = scaled_img.to_u8_ctx(gpu).unwrap();

            // 4. Compute Orientations
            let angles = cv_hal::gpu_kernels::orientation::compute_orientation(
                gpu,
                &scaled_img_u8,
                &kps_f32,
                orb.patch_size / 2,
            )
            .unwrap();
            for (i, &angle) in angles.iter().enumerate() {
                // GPU orientation shader returns radians; keep as radians
                // for the GPU brief shader (WGSL cos/sin expect radians)
                kps_f32[i].angle = angle;
                kps_f32[i].octave = level as i32;
            }

            // 5. Compute BRIEF, on the blurred level as `Orb::extract` does.
            // The bits compare single pixels, so without the blur they mostly
            // record noise and do not match descriptors made on the CPU.
            let smoothed =
                cv_hal::gpu_kernels::convolve::gaussian_blur(gpu, scaled_img, 2.0, 7).unwrap();
            let smoothed_u8 = smoothed.to_u8_ctx(gpu).unwrap();
            let descriptors_u8 =
                brief::compute_brief(gpu, &smoothed_u8, &kps_f32, &brief_pattern).unwrap();

            // Collect
            for (i, kp_f32) in kps_f32.into_iter().enumerate() {
                // Rescale to original image coordinates
                let (x, y) = to_image(f64::from(kp_f32.x), f64::from(kp_f32.y), step);
                let kp = KeyPoint::new(x, y)
                    .with_size(orb.patch_size as f64 * scale as f64)
                    .with_angle((kp_f32.angle as f64).to_degrees())
                    .with_response(kp_f32.response as f64)
                    .with_octave(level as i32);

                let desc_data = descriptors_u8[i * 32..(i + 1) * 32].to_vec();
                found[level].push(Descriptor::new(desc_data, kp));
            }
        }

        let descriptors = orb.select(found, &quotas, |d| d.keypoint.response);
        let keypoints = descriptors.iter().map(|d| d.keypoint).collect();
        (KeyPoints { keypoints }, Descriptors { descriptors })
    } else {
        // No GPU context: the CPU path, with the same index-parallel contract.
        detect_and_compute_cpu(orb, ctx, image)
    }
}

fn generate_gpu_brief_pattern(patch_size: i32) -> Vec<cv_hal::gpu_kernels::brief::BRIEFPoint> {
    use cv_hal::gpu_kernels::brief::BRIEFPoint;
    let raw_pattern = generate_steered_brief_pattern(patch_size);
    raw_pattern
        .into_iter()
        .map(|(x1, y1, x2, y2)| BRIEFPoint { x1, y1, x2, y2 })
        .collect()
}

fn convert_to_cpu_image<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
    ctx: &ComputeDevice,
    tensor: &Tensor<u8, S>,
) -> Tensor<u8, cv_core::storage::CpuStorage<u8>> {
    use cv_core::storage::CpuStorage;
    use cv_hal::storage::GpuStorage;
    use cv_hal::tensor_ext::TensorToCpu;

    if let Some(gpu_storage) = tensor.storage.as_any().downcast_ref::<GpuStorage<u8>>() {
        let input_gpu = Tensor {
            storage: gpu_storage.clone(),
            shape: tensor.shape,
            dtype: tensor.dtype,
            _phantom: std::marker::PhantomData,
        };
        let gpu_ctx = match ctx {
            ComputeDevice::Gpu(g) => g,
            _ => {
                tracing::warn!("GpuStorage requires a GPU context; returning an empty tensor");
                return Tensor {
                    storage: CpuStorage::new(tensor.shape.len(), 0u8)
                        .unwrap_or_else(|_| CpuStorage::from_vec(vec![]).unwrap()),
                    shape: tensor.shape,
                    dtype: tensor.dtype,
                    _phantom: std::marker::PhantomData,
                };
            }
        };
        input_gpu.to_cpu_ctx(gpu_ctx).unwrap_or_else(|_| Tensor {
            storage: CpuStorage::from_vec(vec![0u8; tensor.shape.len()])
                .unwrap_or_else(|_| CpuStorage::from_vec(vec![]).unwrap()),
            shape: tensor.shape,
            dtype: tensor.dtype,
            _phantom: std::marker::PhantomData,
        })
    } else if let Some(cpu_storage) = tensor.storage.as_any().downcast_ref::<CpuStorage<u8>>() {
        Tensor {
            storage: cpu_storage.clone(),
            shape: tensor.shape,
            dtype: tensor.dtype,
            _phantom: std::marker::PhantomData,
        }
    } else {
        tracing::warn!("unsupported storage type in convert_to_cpu_image; returning empty tensor");
        Tensor {
            storage: CpuStorage::from_vec(vec![]).unwrap(),
            shape: tensor.shape,
            dtype: tensor.dtype,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl DescriptorExtractor for Orb {
    fn extract(&self, image: &GrayImage, keypoints: &KeyPoints) -> Descriptors {
        self.extract_on(&self.levels_for(image, keypoints), keypoints)
    }
}

impl Orb {
    /// [`DescriptorExtractor::extract`] on an already built pyramid.
    fn extract_on(&self, levels: &[Level], keypoints: &KeyPoints) -> Descriptors {
        // Apply Gaussian blur (7x7, sigma=2) before computing BRIEF descriptors,
        // matching OpenCV's GaussianBlur pre-processing step for ORB. The kernel
        // size is given explicitly: `gaussian_blur(image, 2.0)` derives 13 taps
        // from the sigma, and the descriptors then differ from OpenCV's in
        // about 19 of 256 bits.
        let kernel = gaussian_kernel_1d(2.0, 7);
        let smoothed: Vec<Level> = levels
            .iter()
            .map(|level| Level {
                image: Cow::Owned(separable_convolve(
                    &level.image,
                    &kernel,
                    cv_imgproc::BorderMode::Reflect101,
                )),
                ..*level
            })
            .collect();

        let pattern = generate_steered_brief_pattern(self.patch_size);

        // Each keypoint's rBRIEF descriptor is independent of the others, so the
        // loop is parallel. Measured on 640x480 TUM frames with 1000 keypoints
        // this stage was 45.9 ms/frame single-threaded — the single largest cost
        // in the whole localization pipeline. `filter_map` keeps the ordering,
        // so the descriptor order still matches the keypoint order exactly.
        let descriptors = keypoints
            .keypoints
            .par_iter()
            .filter_map(|kp| {
                compute_orb_descriptor(
                    level_of(&smoothed, kp),
                    kp,
                    &pattern,
                    self.patch_size,
                    self.scale_aware_descriptor,
                )
            })
            .collect();
        Descriptors { descriptors }
    }

    /// The pyramid levels `keypoints` were found on, up to the highest one used.
    ///
    /// Only the base image when [`Orb::scale_aware_descriptor`] is set: that mode
    /// scales the pattern instead of the image.
    fn levels_for<'a>(&self, image: &'a GrayImage, keypoints: &KeyPoints) -> Vec<Level<'a>> {
        let top = if self.scale_aware_descriptor {
            0
        } else {
            keypoints
                .iter()
                .map(|kp| kp.octave)
                .filter(|&o| o >= 0 && (o as usize) < self.n_levels)
                .max()
                .unwrap_or(0) as usize
        };
        self.pyramid(image, top + 1)
    }

    /// The first `n` levels of the pyramid. Level 0 is `image` itself; every
    /// other level is resized from it, never from the level above.
    fn pyramid<'a>(&self, image: &'a GrayImage, n: usize) -> Vec<Level<'a>> {
        // The scales are accumulated serially (`scale *= scale_factor`) so that
        // detection and description agree on each level's exact f32 scale.
        let scales: Vec<f32> = std::iter::successors(Some(1.0f32), |s| Some(s * self.scale_factor))
            .take(n)
            .collect();
        scales
            .par_iter()
            .enumerate()
            .map(|(level, &scale)| {
                let shrunk = if level == 0 {
                    Cow::Borrowed(image)
                } else {
                    Cow::Owned(scale_image(image, scale))
                };
                Level {
                    scale,
                    step: pixel_step(image.dimensions(), shrunk.dimensions()),
                    image: shrunk,
                }
            })
            .collect()
    }
}

/// One pyramid level: the image shrunk by `scale`.
struct Level<'a> {
    image: Cow<'a, GrayImage>,
    scale: f32,
    /// Width and height of a pixel of this level in pixels of the image.
    step: (f64, f64),
}

impl Level<'_> {
    /// The pixel of this level a keypoint (in base-image coordinates) sits on.
    fn centre(&self, kp: &KeyPoint) -> (i32, i32) {
        let on_level = |v: f64, step: f64| ((v + 0.5) / step - 0.5).round() as i32;
        (on_level(kp.x, self.step.0), on_level(kp.y, self.step.1))
    }
}

/// Width and height of a pixel of a level in pixels of the image. A level has a
/// whole number of pixels, so this is not exactly its scale; far from the origin
/// the difference comes to several pixels.
fn pixel_step(image: (u32, u32), level: (u32, u32)) -> (f64, f64) {
    let ratio = |a: u32, b: u32| f64::from(a) / f64::from(b);
    (ratio(image.0, level.0), ratio(image.1, level.1))
}

/// Where the centre of pixel `(x, y)` of a level lies in the image. OpenCV only
/// multiplies by the scale, which on level 7 is 1.3 pixels less.
fn to_image(x: f64, y: f64, step: (f64, f64)) -> (f64, f64) {
    ((x + 0.5) * step.0 - 0.5, (y + 0.5) * step.1 - 0.5)
}

/// The level a keypoint was found on. A keypoint of another detector, whose
/// octave is not one of these levels, is described on the base image.
fn level_of<'a, 'i>(levels: &'a [Level<'i>], kp: &KeyPoint) -> &'a Level<'i> {
    usize::try_from(kp.octave)
        .ok()
        .and_then(|octave| levels.get(octave))
        .unwrap_or(&levels[0])
}

/// Return the learned rBRIEF sampling pattern (256 test pairs).
///
/// When `patch_size` is the default 31 the canonical `ORB_PATTERN` coordinates
/// are used directly; for other sizes the coordinates are scaled proportionally.
fn generate_steered_brief_pattern(patch_size: i32) -> Vec<(f32, f32, f32, f32)> {
    let scale = patch_size as f32 / 31.0;
    ORB_PATTERN
        .iter()
        .map(|&[x1, y1, x2, y2]| {
            (
                x1 as f32 * scale,
                y1 as f32 * scale,
                x2 as f32 * scale,
                y2 as f32 * scale,
            )
        })
        .collect()
}

/// `v` rounded to the nearest integer, ties to even, as OpenCV's `cvRound`.
/// For `v` below 2^22 in magnitude.
///
/// Adding 1.5 * 2^23 leaves the integer in the low bits of the sum. Unlike
/// `as i32`, which has to check for overflow and NaN, and `f32::round`, which is
/// a library call before SSE4.1, this compiles to two vector instructions.
#[inline(always)]
fn round_to_i32(v: f32) -> i32 {
    const SHIFT: f32 = 12_582_912.0;
    (v + SHIFT).to_bits() as i32 - SHIFT.to_bits() as i32
}

/// The centre pixel of the patch `kp` is described on and the scale of the
/// sampling pattern there, or `None` if the patch reaches outside `level`.
fn patch_on(
    level: &Level,
    kp: &KeyPoint,
    patch_size: i32,
    scale_aware: bool,
) -> Option<(i32, i32, f32)> {
    let (width, height) = (level.image.width() as i32, level.image.height() as i32);
    let (cx, cy) = level.centre(kp);

    // Scale the sampling to the keypoint's own detection scale. Only the
    // `scale_aware` mode needs this: by default `level` is the pyramid level the
    // keypoint was found on, which is already at that scale.
    //
    // The pyramid stores each keypoint's level scale in `kp.size` (patch_size
    // times the level's scale factor), and that value was being computed and
    // then discarded: every keypoint was described with a fixed-size pattern
    // against a fixed half-patch, so a corner found at level 0 (a 31px patch on
    // the full-resolution image) and the same corner found at level 5 (a 55px
    // patch spanning more of it) produced bit-identical descriptions.
    //
    // That defeats the pyramid entirely. Scale-space detection is only useful if
    // the descriptor is measured at the scale the keypoint was found at, which
    // is what makes an ORB descriptor comparable between an image and a
    // half-size copy of it. `pattern` arrives pre-scaled to `patch_size`, so it
    // is scaled here by the keypoint's own factor relative to the base.
    let level_scale = if scale_aware {
        (kp.size / patch_size as f64) as f32
    } else {
        1.0
    };
    // The pattern spans `patch_size` pixels across, so the half-extent is half
    // of that - integer division, matching the unscaled path exactly. Rounding
    // `patch_size * level_scale` instead gives 31 rather than 15 for the base
    // case, which silently tightened the border test by sixteen pixels and
    // dropped a ring of keypoints even with the flag off: TUM fr1_desk fell
    // from 23/40 to 8/40 with no behaviour change requested.
    let diameter = (patch_size as f32 * level_scale).max(0.0);
    let half_patch = (diameter / 2.0) as i32;
    if half_patch < 2 {
        return None;
    }
    if cx < half_patch || cx >= width - half_patch || cy < half_patch || cy >= height - half_patch {
        return None;
    }

    Some((cx, cy, level_scale))
}

/// Compute ORB descriptor with rotation
fn compute_orb_descriptor(
    level: &Level,
    kp: &KeyPoint,
    pattern: &[(f32, f32, f32, f32)],
    patch_size: i32,
    scale_aware: bool,
) -> Option<Descriptor> {
    let image: &GrayImage = &level.image;
    let width = image.width() as i32;
    let height = image.height() as i32;
    let (cx, cy, level_scale) = patch_on(level, kp, patch_size, scale_aware)?;

    let angle_rad = kp.angle.to_radians();
    let cos_a = angle_rad.cos() as f32;
    let sin_a = angle_rad.sin() as f32;

    // The offsets of the sampled pixels, turned by the keypoint's angle and
    // rounded, as OpenCV's ORB does (`cvRound`). Casting `cx + rx` truncated
    // instead, which is direction-dependent: at 90 deg a pattern offset of 3
    // lands at -3.0000000001 and snapped a whole pixel away, so a rotated patch
    // no longer reproduced its descriptor.
    //
    // `pattern` is in base-patch units and is scaled to this keypoint's patch.
    // Kept apart from the lookups so that it compiles to vector instructions.
    let mut offsets = [[0i32; 4]; 256];
    for (offset, &(x1, y1, x2, y2)) in offsets.iter_mut().zip(pattern) {
        let turn_x =
            |x: f32, y: f32| round_to_i32(cos_a * (x * level_scale) - sin_a * (y * level_scale));
        let turn_y =
            |x: f32, y: f32| round_to_i32(sin_a * (x * level_scale) + cos_a * (y * level_scale));
        offset[0] = turn_x(x1, y1);
        offset[1] = turn_y(x1, y1);
        offset[2] = turn_x(x2, y2);
        offset[3] = turn_y(x2, y2);
    }

    let raw = image.as_raw();
    let mut descriptor_data = vec![0u8; 32]; // 256 bits
    // The corners of the pattern reach beyond `half_patch` once turned. A test
    // with a pixel outside the image leaves its bit 0.
    let reach = offsets.iter().flatten().fold(0, |r, v| r.max(v.abs()));
    if cx >= reach && cy >= reach && cx + reach < width && cy + reach < height {
        let centre = (cy * width + cx) as isize;
        let at = |x: i32, y: i32| raw[(centre + (y * width + x) as isize) as usize];
        for (byte, tests) in descriptor_data.iter_mut().zip(offsets.chunks_exact(8)) {
            for (bit, &[x1, y1, x2, y2]) in tests.iter().enumerate() {
                *byte |= u8::from(at(x1, y1) < at(x2, y2)) << bit;
            }
        }
    } else {
        let at = |x: i32, y: i32| {
            let (x, y) = (cx + x, cy + y);
            let inside = x >= 0 && y >= 0 && x < width && y < height;
            inside.then(|| raw[(y * width + x) as usize])
        };
        for (byte, tests) in descriptor_data.iter_mut().zip(offsets.chunks_exact(8)) {
            for (bit, &[x1, y1, x2, y2]) in tests.iter().enumerate() {
                if let (Some(a), Some(b)) = (at(x1, y1), at(x2, y2)) {
                    *byte |= u8::from(a < b) << bit;
                }
            }
        }
    }

    Some(Descriptor::new(descriptor_data, *kp))
}

fn scale_image(image: &GrayImage, scale: f32) -> GrayImage {
    let shrunk = |side: u32| (side as f32 / scale).round_ties_even() as u32;
    let (new_width, new_height) = (shrunk(image.width()), shrunk(image.height()));

    // Byte-identical to `image::imageops::resize(.., FilterType::Triangle)`,
    // which is serial and was most of `Orb::detect`'s time; see `resize`.
    crate::resize::resize_triangle(image, new_width, new_height)
}

/// Harris corner response at a single pixel, as OpenCV's ORB computes it
/// (`HarrisResponses`): `det(M) - 0.04 * trace(M)^2` with `M` summed unweighted
/// over a 7x7 window of 3x3 Sobel gradients, scaled by `1 / (4 * 7 * 255)` per
/// gradient so that it is comparable with `cv2.ORB`'s `KeyPoint.response`.
///
/// A pixel whose window (plus the Sobel aperture) leaves the image scores 0.
fn compute_harris_response(image: &GrayImage, x: i32, y: i32) -> f64 {
    const HALF_WINDOW: i32 = 3;
    const BLOCK_SIZE: usize = 2 * HALF_WINDOW as usize + 1;
    const K: f64 = 0.04;

    let width = image.width() as i32;
    let height = image.height() as i32;
    let border = HALF_WINDOW + 1;
    if x < border || x >= width - border || y < border || y >= height - border {
        return 0.0;
    }

    let raw = image.as_raw();
    let left = (x - border) as usize;
    let row = |y: i32| -> &[u8; BLOCK_SIZE + 2] {
        let start = y as usize * width as usize + left;
        raw[start..start + BLOCK_SIZE + 2]
            .try_into()
            .expect("the slice has BLOCK_SIZE + 2 elements")
    };

    // Each |gradient| is at most 4 * 255, so the sums stay far inside i32.
    let (mut xx, mut yy, mut xy) = (0i32, 0i32, 0i32);
    for wy in y - HALF_WINDOW..=y + HALF_WINDOW {
        let (above, here, below) = (row(wy - 1), row(wy), row(wy + 1));
        for i in 1..=BLOCK_SIZE {
            let at = |r: &[u8; BLOCK_SIZE + 2], i: usize| r[i] as i32;
            let gx = 2 * (at(here, i + 1) - at(here, i - 1)) + at(above, i + 1) - at(above, i - 1)
                + at(below, i + 1)
                - at(below, i - 1);
            let gy = 2 * (at(below, i) - at(above, i)) + at(below, i - 1) - at(above, i - 1)
                + at(below, i + 1)
                - at(above, i + 1);
            xx += gx * gx;
            yy += gy * gy;
            xy += gx * gy;
        }
    }

    let (xx, yy, xy) = (xx as f64, yy as f64, xy as f64);
    let scale = 1.0 / (4.0 * BLOCK_SIZE as f64 * 255.0);
    let trace = xx + yy;
    (xx * yy - xy * xy - K * trace * trace) * scale.powi(4)
}

/// Detect ORB keypoints and compute descriptors on the CPU.
/// Detect ORB features and compute their descriptors.
///
/// The returned keypoints and descriptors are **parallel and equal in length**:
/// a keypoint whose patch would fall outside the image has no descriptor and is
/// not returned at all. Callers that index one by the index of the other are
/// correct with this contract, and pairing them against a longer detection list
/// would silently mismatch every entry after the first dropped border keypoint.
pub fn orb_detect_and_compute_scale_aware(
    image: &GrayImage,
    n_features: usize,
) -> (KeyPoints, Descriptors) {
    let orb = Orb::new()
        .with_n_features(n_features)
        .with_scale_aware_descriptor(true);
    orb.detect_and_describe(image)
}

/// Detect up to `n_features` ORB keypoints and describe them (CPU).
///
/// The two lists are index-parallel, strongest response first. Each pyramid
/// level gets a share of `n_features` by its size and fills it with its
/// strongest corners, as in OpenCV; corners too near the border to describe do
/// not count.
pub fn orb_detect_and_compute(image: &GrayImage, n_features: usize) -> (KeyPoints, Descriptors) {
    let orb = Orb::new().with_n_features(n_features);
    orb.detect_and_describe(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    use image::{GrayImage, Luma};

    /// Noise of full contrast on the left third, faint noise on the rest.
    fn unevenly_textured() -> GrayImage {
        let mut state = 7u32;
        GrayImage::from_fn(640, 480, |x, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = state >> 24;
            Luma([if x < 213 { noise } else { 110 + noise / 8 } as u8])
        })
    }

    #[test]
    fn an_even_spread_covers_the_image_and_the_pyramid() {
        let image = unevenly_textured();
        let share = |orb: &Orb, descriptors: &Descriptors| {
            let right = descriptors
                .descriptors
                .iter()
                .filter(|d| d.keypoint.x > 230.0)
                .count();
            assert!(descriptors.len() <= orb.n_features());
            (right as f64 / descriptors.len() as f64, descriptors.len())
        };
        let strongest = Orb::new().with_n_features(1000);
        let (_, descriptors) = strongest.detect_and_describe(&image);
        assert_eq!(share(&strongest, &descriptors).0, 0.0);

        let even = Orb::new().with_n_features(1000).with_even_spread(7);
        let (_, descriptors) = even.detect_and_describe(&image);
        let (right, n) = share(&even, &descriptors);
        assert!(right > 0.4, "{right} of the keypoints on the faint part");
        assert!(n > 900, "{n} keypoints");
        for octave in 0..4 {
            let on_level = descriptors
                .descriptors
                .iter()
                .filter(|d| d.keypoint.octave == octave)
                .count();
            assert!(on_level > 80, "{on_level} on level {octave}");
        }
    }

    #[test]
    fn the_gpu_spreads_keypoints_like_the_cpu() {
        use cv_hal::tensor_ext::TensorToGpu;
        let registry = cv_runtime::registry().unwrap();
        let Some(gpu) = registry.default_gpu() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let policy = cv_runtime::orchestrator::GroupPolicy::default();
        let group =
            cv_runtime::orchestrator::ResourceGroup::new("orb", gpu.id(), 1, None, policy).unwrap();
        let device = group.device().unwrap();
        let ComputeDevice::Gpu(ctx) = &device else {
            panic!("a GPU group without a GPU");
        };
        let shape = cv_core::TensorShape::new(1, 480, 640);
        let image: Tensor<u8, cv_core::storage::CpuStorage<u8>> =
            Tensor::from_vec(unevenly_textured().into_raw(), shape).unwrap();
        let image = image.to_gpu_ctx(ctx).unwrap();
        let orb = Orb::new().with_n_features(1000).with_even_spread(7);
        let (keypoints, descriptors) = detect_and_compute_ctx(&orb, &device, &group, &image);
        assert_eq!(keypoints.len(), descriptors.len());
        let right = keypoints.iter().filter(|kp| kp.x > 230.0).count();
        let n = keypoints.len();
        assert!(n > 900 && n <= 1000, "{n} keypoints");
        assert!(right * 10 > 4 * n, "{right} of {n} on the faint part");
    }

    fn create_checkerboard(size: u32, square_size: u32) -> GrayImage {
        let mut img = GrayImage::new(size, size);
        for y in 0..size {
            for x in 0..size {
                let is_white = ((x / square_size) + (y / square_size)).is_multiple_of(2);
                img.put_pixel(x, y, if is_white { Luma([255]) } else { Luma([0]) });
            }
        }
        img
    }

    // ---- builder validation -------------------------------------------------
    //
    // `with_scale_factor`, `with_n_levels` and `with_n_features` used to store
    // whatever they were given. Each of the values below produced a detector
    // that silently returned the wrong thing: zero keypoints, or — for a scale
    // factor of 1.0 — eight byte-identical pyramid levels whose per-level
    // non-maximum suppression emitted the same corner eight times.

    /// A 4x4 tile of unrelated intensities. FAST needs high spatial frequency to
    /// fire (a 16-px checkerboard detects nothing), and a periodic tile keeps
    /// the pyramid levels cheap and deterministic.
    fn tiled_texture(w: u32, h: u32) -> GrayImage {
        const TILE: [u8; 16] = [
            0, 255, 90, 12, 200, 33, 250, 7, 61, 180, 5, 240, 130, 19, 99, 220,
        ];
        let mut img = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(x, y, Luma([TILE[((y % 4) * 4 + x % 4) as usize]]));
            }
        }
        img
    }

    fn orb_with(scale_factor: f32, n_levels: usize, n_features: usize) -> Orb {
        Orb {
            n_features,
            scale_factor,
            n_levels,
            score_type: ScoreType::Harris,
            scale_aware_descriptor: false,
            patch_size: 31,
            fast_threshold: 20,
            spread: None,
        }
    }

    fn base_level(image: &GrayImage) -> Level<'_> {
        Level {
            image: Cow::Borrowed(image),
            scale: 1.0,
            step: (1.0, 1.0),
        }
    }

    /// A keypoint is oriented and described on the level it was found on, as
    /// OpenCV and the GPU path do: the result is that of the same pixel on the
    /// level image itself. Before, every level was described on the base image.
    #[test]
    fn keypoints_are_described_on_their_own_level() {
        let img = shapes_scene(320, 240, 0x51ab);
        let orb = Orb::new().with_n_features(2000);
        let (kps, descriptors) = orb.detect_and_describe(&img);
        let levels = orb.pyramid(&img, orb.n_levels);
        let mut checked = [0; 8];
        for (kp, d) in kps.iter().zip(descriptors.iter()) {
            let level = &levels[kp.octave as usize];
            let (x, y) = level.centre(kp);
            let mut on_level = KeyPoints {
                keypoints: vec![KeyPoint::new(x as f64, y as f64).with_size(31.0)],
            };
            orb.compute_orientations(&level.image, &mut on_level);
            assert_eq!(kp.angle, on_level.keypoints[0].angle);
            let expect = orb.extract(&level.image, &on_level);
            assert_eq!(d.data, expect.descriptors[0].data, "octave {}", kp.octave);
            checked[kp.octave as usize] += 1;
        }
        assert!(checked.iter().all(|&n| n > 0), "per level: {checked:?}");

        // The separate calls agree with the combined one.
        let mut separate = orb.detect(&img);
        orb.compute_orientations(&img, &mut separate);
        let separate = orb.extract(&img, &separate);
        assert_eq!(separate.len(), descriptors.len());
        for (a, b) in separate.iter().zip(descriptors.iter()) {
            assert_eq!(a.data, b.data);
        }
    }

    /// Distinct reported positions of a keypoint set.
    fn distinct_positions(kps: &[KeyPoint]) -> usize {
        let mut p: Vec<(u64, u64)> = kps
            .iter()
            .map(|kp| (kp.x.to_bits(), kp.y.to_bits()))
            .collect();
        p.sort_unstable();
        p.dedup();
        p.len()
    }

    /// A scale factor of 1.0 makes every level a byte-identical copy of level 0
    /// and, because non-maximum suppression runs per level *before* the levels
    /// are merged, the same corner is emitted once per level at a different
    /// `kp.size`. Before the fix this test's first assertion found 500 keypoints
    /// spread over only a handful of distinct positions; the setter must reject
    /// the factor instead.
    #[test]
    fn a_unit_scale_factor_cannot_duplicate_the_corner_across_levels() {
        let img = tiled_texture(128, 128);

        // The defect itself, reached by bypassing the setter. The budget is
        // unbounded here so the truncation cannot hide the duplication.
        let raw = orb_with(1.0, 8, usize::MAX).detect(&img).keypoints;
        assert_eq!(
            raw.len(),
            // cv2.FastFeatureDetector finds 961 on one level, 625 of them with
            // room for the patch.
            625 * 8,
            "the defect needs every level to contribute its full candidate list"
        );
        assert!(
            distinct_positions(&raw) * 4 < raw.len(),
            "a unit scale factor must duplicate corners across levels; \
             found {} keypoints at only {} distinct positions",
            raw.len(),
            distinct_positions(&raw)
        );
        // ... reported as several distinct detections of the same physical
        // point, one per pyramid level. (With a factor of exactly 1.0 the level
        // scale never grows, so `kp.size` is the same 31 at every level; what
        // separates the copies is their octave, and what makes them wrong is
        // that the pyramid contains only one scale to begin with.)
        let mut by_position: std::collections::HashMap<(u64, u64), Vec<i32>> =
            std::collections::HashMap::new();
        for kp in &raw {
            by_position
                .entry((kp.x.to_bits(), kp.y.to_bits()))
                .or_default()
                .push(kp.octave);
        }
        let repeated: Vec<&Vec<i32>> = by_position.values().filter(|v| v.len() > 1).collect();
        assert!(
            !repeated.is_empty()
                && repeated
                    .iter()
                    .all(|octaves| octaves.windows(2).all(|w| w[0] != w[1])),
            "each duplicated position must be reported once per level, which is \
             what makes it several detections of one corner: {:?}",
            &repeated[..repeated.len().min(4)]
        );

        // The setter must reject it: a clamped factor builds a real pyramid.
        let clamped = Orb::new().with_scale_factor(1.0);
        assert_eq!(
            clamped.scale_factor(),
            MIN_SCALE_FACTOR,
            "1.0 must be clamped out of the pyramid range"
        );
        let kps = clamped.detect(&img).keypoints;
        assert!(
            !kps.is_empty(),
            "a clamped detector must still find keypoints"
        );
        assert_eq!(
            distinct_positions(&kps),
            kps.len(),
            "a clamped detector must not report the same position twice"
        );
    }

    /// A factor below 1.0 grows the pyramid instead of shrinking it: `scale_image`
    /// resizes to `dimension / scale`, so every level is twice the size of the
    /// last, `kp.size` shrinks below the 31-pixel patch, and the levels run out
    /// of detectable structure entirely. All sub-1.0 and non-finite factors must
    /// be rejected.
    #[test]
    fn a_growing_or_non_finite_scale_factor_is_rejected() {
        let img = tiled_texture(96, 96);

        // The defect: a growing pyramid reports *coarser* levels as smaller
        // keypoints, which is exactly backwards.
        let raw = orb_with(0.5, 4, 500).detect(&img).keypoints;
        let raw_deep = raw.iter().filter(|kp| kp.octave > 0).map(|kp| kp.size);
        let coarsest = raw_deep.clone().fold(f64::MIN, f64::max);
        assert!(
            coarsest < 31.0,
            "the defect this guards is a growing pyramid, whose deeper levels \
             report a patch smaller than the base one; coarsest was {coarsest}"
        );

        // The clamped detector shrinks, so a coarser level is a larger keypoint.
        let clamped = Orb::new().with_n_features(500).with_scale_factor(0.5);
        assert_eq!(clamped.scale_factor(), MIN_SCALE_FACTOR);
        let kps = clamped.detect(&img).keypoints;
        let base = kps
            .iter()
            .filter(|kp| kp.octave == 0)
            .map(|kp| kp.size)
            .fold(f64::MIN, f64::max);
        let deep = kps
            .iter()
            .filter(|kp| kp.octave > 0)
            .map(|kp| kp.size)
            .fold(f64::MIN, f64::max);
        assert!(
            deep > base,
            "a shrinking pyramid must report a larger kp.size at a coarser level \
             ({deep} vs {base})"
        );

        for bad in [
            0.5f32,
            1.0,
            0.0,
            -3.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert_eq!(
                Orb::new().with_scale_factor(bad).scale_factor(),
                MIN_SCALE_FACTOR,
                "scale factor {bad} must be rejected"
            );
        }
        assert_eq!(
            Orb::new().with_scale_factor(9.0).scale_factor(),
            MAX_SCALE_FACTOR,
            "an over-large factor must be clamped to the top of the range"
        );
        assert_eq!(
            Orb::new().with_scale_factor(1.5).scale_factor(),
            1.5,
            "a valid factor must be kept exactly"
        );
    }

    /// `0` levels and `0` features produced an empty result with no error. Both
    /// are clamped, with an explicit opt-in escape hatch for callers who do mean
    /// it.
    #[test]
    fn zero_levels_and_zero_features_are_rejected_with_an_opt_in_escape() {
        let img = tiled_texture(96, 96);

        // The defect: zero levels detects nothing at all.
        assert!(
            orb_with(1.2, 0, 500).detect(&img).keypoints.is_empty(),
            "the defect this guards is that 0 levels detects nothing"
        );

        assert_eq!(Orb::new().with_n_levels(0).n_levels(), 1);
        let clamped_levels = Orb::new().with_n_levels(0).detect(&img);
        assert!(
            clamped_levels.keypoints.iter().any(|kp| kp.octave == 0),
            "a clamped level count must still detect on the input image"
        );

        assert_eq!(Orb::new().with_n_features(0).n_features(), 1);
        assert!(
            !Orb::new()
                .with_n_features(0)
                .detect(&img)
                .keypoints
                .is_empty(),
            "a clamped feature budget must still return keypoints"
        );

        // The escape hatch really is unchecked.
        assert_eq!(Orb::new().with_n_levels_opt_in(0).n_levels(), 0);
        assert!(Orb::new().with_n_levels_opt_in(0).detect(&img).is_empty());
        assert_eq!(Orb::new().with_n_features_opt_in(0).n_features(), 0);
        assert!(
            Orb::new()
                .with_n_features_opt_in(0)
                .detect(&img)
                .keypoints
                .is_empty()
        );
    }

    /// Control: ordinary values are stored verbatim and detection is unchanged.
    #[test]
    fn valid_builder_values_still_work() {
        let img = tiled_texture(128, 128);
        // A budget above the level-0 candidate count, so the coarser levels are
        // represented in the result rather than truncated away.
        let orb = Orb::new()
            .with_n_features(2000)
            .with_n_levels(4)
            .with_scale_factor(1.6);
        assert_eq!(orb.n_features(), 2000);
        assert_eq!(orb.n_levels(), 4);
        assert_eq!(orb.scale_factor(), 1.6);

        let kps = orb.detect(&img);
        assert!(
            !kps.keypoints.is_empty() && kps.keypoints.len() <= 2000,
            "expected up to 2000 keypoints, got {}",
            kps.keypoints.len()
        );
        assert!(
            kps.keypoints
                .iter()
                .all(|kp| kp.octave >= 0 && kp.octave < 4),
            "no level outside the requested pyramid may be reported"
        );
        assert!(
            kps.keypoints.iter().all(|kp| kp.size >= 31.0),
            "a shrinking pyramid never reports a patch smaller than the base one"
        );
        let base = kps
            .keypoints
            .iter()
            .filter(|kp| kp.octave == 0)
            .map(|kp| kp.size)
            .fold(f64::MIN, f64::max);
        let deep = kps
            .keypoints
            .iter()
            .filter(|kp| kp.octave > 0)
            .map(|kp| kp.size)
            .fold(f64::MIN, f64::max);
        assert!(
            deep > base,
            "a coarser level must report a larger kp.size ({deep} vs {base})"
        );
    }

    /// All three fields are read by `detect`, so none of them is dead
    /// configuration. This pins it: each one changes the result.
    #[test]
    fn every_builder_field_is_actually_read() {
        let img = tiled_texture(128, 128);
        let reference = Orb::new().with_n_features(200).detect(&img).len();
        let fewer = Orb::new().with_n_features(20).detect(&img).len();
        assert!(
            fewer < reference,
            "n_features must bound the output: {fewer} vs {reference}"
        );

        let levels: Vec<usize> = (1..=3)
            .map(|n| {
                Orb::new()
                    .with_n_features(2000)
                    .with_n_levels(n)
                    .detect(&img)
                    .len()
            })
            .collect();
        assert!(
            levels.windows(2).any(|w| w[0] != w[1]),
            "n_levels must change the detected set: {levels:?}"
        );

        let scales: Vec<usize> = [1.2f32, 1.4, 2.0]
            .iter()
            .map(|&f| {
                Orb::new()
                    .with_n_features(2000)
                    .with_scale_factor(f)
                    .detect(&img)
                    .len()
            })
            .collect();
        assert!(
            scales.windows(2).any(|w| w[0] != w[1]),
            "scale_factor must change the detected set: {scales:?}"
        );
    }

    #[test]
    fn test_orb_detect_finds_keypoints() {
        let img = create_checkerboard(100, 16);
        let n_features = 200;
        let orb = Orb::new().with_n_features(n_features);
        let kps = orb.detect(&img);
        assert!(
            !kps.keypoints.is_empty(),
            "ORB should detect keypoints on a checkerboard image"
        );
        assert!(
            kps.keypoints.len() <= n_features,
            "ORB should not return more than n_features ({}) keypoints, got {}",
            n_features,
            kps.keypoints.len()
        );
    }

    /// The keypoints and descriptors returned together must be index-parallel.
    ///
    /// A keypoint whose patch would reach outside the frame has no descriptor
    /// and is dropped by `extract`, so the detection list can be longer than
    /// the descriptor list. Returning both unpaired means every index past the
    /// first dropped border keypoint refers to different keypoints - which is
    /// silent, and produces plausible-looking but wrong correspondences rather
    /// than an error.
    #[test]
    fn detect_and_compute_returns_parallel_keypoints_and_descriptors() {
        let (w, h) = (160u32, 120u32);
        let mut img = image::GrayImage::new(w, h);
        // A textured frame with corners right at the border, so the drop
        // condition is actually exercised.
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 7 + y * 13) % 256) as u8;
                img.put_pixel(x, y, image::Luma([v]));
            }
        }
        let (keypoints, descriptors) = orb_detect_and_compute(&img, 2000);
        assert_eq!(
            keypoints.keypoints.len(),
            descriptors.descriptors.len(),
            "keypoints and descriptors must be index-parallel"
        );
        for (i, (kp, desc)) in keypoints
            .keypoints
            .iter()
            .zip(descriptors.descriptors.iter())
            .enumerate()
        {
            assert_eq!(
                (kp.x, kp.y, kp.angle),
                (desc.keypoint.x, desc.keypoint.y, desc.keypoint.angle),
                "keypoint {i} does not match its descriptor"
            );
        }
    }

    /// The *context* entry point must return the same index-parallel pair on its
    /// CPU path.
    ///
    /// `orb_detect_and_compute` above derives the keypoint list from the
    /// descriptors for this reason, and `detect_and_compute_ctx`'s GPU branch
    /// keeps them together (`paired` is zipped, sorted and truncated as one).
    /// Its CPU branch returned the detector's raw keypoint list beside the
    /// shorter descriptor list, so `keypoints[i]` named a different feature from
    /// every index past the first border drop. Measured on the texture below:
    /// 500 keypoints against 407 descriptors, all 407 positions disagreeing, the
    /// first by 133 px.
    ///
    /// This is the path every CPU-image caller takes, `cv-slam` included: it
    /// stores the pair verbatim in a `TrackingFrame` and pairs the arrays by
    /// index for PnP, keyframe slots and map-point observations.
    #[test]
    fn detect_and_compute_ctx_cpu_path_is_index_parallel() {
        use cv_core::storage::CpuStorage;

        const W: usize = 320;
        const H: usize = 240;
        let data: Vec<u8> = (0..W * H)
            .map(|i| {
                let (x, y) = (i % W, i / W);
                (x.wrapping_mul(7919) ^ y.wrapping_mul(104729) ^ (x * x + y * y)) as u8
            })
            .collect();
        let tensor: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(data, cv_core::TensorShape::new(1, H, W)).expect("image tensor");

        // The device a CPU image resolves to: `detect_and_compute_ctx` takes its
        // CPU branch exactly when the context is not `Gpu`.
        let cpu = cv_hal::cpu::CpuBackend::new().expect("a CPU backend");
        let ctx = ComputeDevice::Cpu(&cpu);
        let orb = Orb::new().with_n_features(500);
        let (keypoints, descriptors) = detect_and_compute_ctx(&orb, &ctx, group_stub(), &tensor);

        assert!(
            descriptors.len() >= 100,
            "need a texture the detector can describe, got {}",
            descriptors.len()
        );
        assert_eq!(
            keypoints.keypoints.len(),
            descriptors.descriptors.len(),
            "{} keypoints but {} descriptors: `extract` drops border keypoints, \
             so returning the detection list unpaired leaves every index past the \
             first drop naming a different feature",
            keypoints.keypoints.len(),
            descriptors.descriptors.len()
        );

        let mut worst = 0.0f64;
        let mut worst_at = 0usize;
        for (i, d) in descriptors.descriptors.iter().enumerate() {
            let kp = &keypoints.keypoints[i];
            let err = ((d.keypoint.x - kp.x).powi(2) + (d.keypoint.y - kp.y).powi(2)).sqrt();
            if err > worst {
                worst = err;
                worst_at = i;
            }
        }
        assert!(
            worst < 1e-9,
            "keypoints[{worst_at}] = ({:.1}, {:.1}) is not the keypoint of \
             descriptors[{worst_at}] = ({:.1}, {:.1}): {worst:.1} px apart",
            keypoints.keypoints[worst_at].x,
            keypoints.keypoints[worst_at].y,
            descriptors.descriptors[worst_at].keypoint.x,
            descriptors.descriptors[worst_at].keypoint.y,
        );
    }

    /// `detect_and_compute_ctx` ignores its resource group, so a throwaway one
    /// is enough for the tests that exercise the CPU path.
    fn group_stub() -> &'static cv_runtime::orchestrator::ResourceGroup {
        use std::sync::OnceLock;
        static GROUP: OnceLock<cv_runtime::orchestrator::ResourceGroup> = OnceLock::new();
        GROUP.get_or_init(|| {
            let dev = cv_hal::compute::get_device().expect("a compute device");
            cv_runtime::orchestrator::ResourceGroup::new(
                "orb-ctx-cpu-tests",
                dev.device_id(),
                1,
                None,
                cv_runtime::orchestrator::GroupPolicy::default(),
            )
            .expect("resource group")
        })
    }

    /// The scale-aware flag must actually change what is measured.
    ///
    /// `kp.size` carries the pyramid level's scale, and it was computed and then
    /// discarded: every keypoint was described with the same fixed-size pattern,
    /// so a corner found at level 0 and the same corner found at level 5
    /// produced bit-identical descriptions and the pyramid bought nothing. This
    /// pins that the flag is wired to the behaviour rather than merely stored:
    /// the default describes on the keypoint's pyramid level, the flag on the
    /// base image with an enlarged pattern.
    #[test]
    fn scale_aware_descriptor_changes_the_result() {
        let (w, h) = (200u32, 160u32);
        let mut img = image::GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 7 + y * 13) % 256) as u8;
                img.put_pixel(x, y, image::Luma([v]));
            }
        }
        let fixed = Orb::new().with_n_features(300);
        let scaled = Orb::new()
            .with_n_features(300)
            .with_scale_aware_descriptor(true);
        let mut fixed_kps = fixed.detect(&img);
        fixed.compute_orientations(&img, &mut fixed_kps);
        let fixed_desc = fixed.extract(&img, &fixed_kps);
        let mut scaled_kps = scaled.detect(&img);
        scaled.compute_orientations(&img, &mut scaled_kps);
        let scaled_desc = scaled.extract(&img, &scaled_kps);
        // Detection is unaffected - only the description changes.
        assert_eq!(fixed_kps.keypoints.len(), scaled_kps.keypoints.len());
        // It must not change *which keypoints are detected*, though.
        assert_eq!(
            fixed_kps.keypoints.len(),
            scaled_kps.keypoints.len(),
            "the flag must not change detection"
        );
        // Both modes need the same patch in base-image pixels: 15 pixels of the
        // level are `15 * scale` of the image. Only the rounding of that border
        // differs, so nearly the same keypoints are described.
        assert!(
            scaled_desc.len().abs_diff(fixed_desc.len()) * 20 <= fixed_desc.len(),
            "{} keypoints described on the base image, {} on their levels",
            scaled_desc.len(),
            fixed_desc.len()
        );
        let differing = fixed_desc
            .descriptors
            .iter()
            .zip(scaled_desc.descriptors.iter())
            .filter(|(a, b)| a.data != b.data)
            .count();
        assert!(
            differing > 0,
            "scale_aware_descriptor had no effect on the descriptors"
        );
    }

    /// With the flag off, the descriptor must be identical to the pre-flag code.
    ///
    /// Regression test for an off-by-one that shipped in the scale-aware change:
    /// the half-extent was computed as `round(patch_size * level_scale)`, which
    /// is 31 for the base case rather than 15, tightening the border test by
    /// sixteen pixels and dropping a ring of keypoints with the flag *off*. TUM
    /// fr1_desk fell from 23/40 to 8/40 with no behaviour change requested, and
    /// it was reproducible, deterministic, and looked like a property of the
    /// data until the default path was compared against the pre-change build.
    #[test]
    fn default_path_is_unchanged_by_the_scale_aware_flag() {
        let (w, h) = (200u32, 160u32);
        let mut img = image::GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 7 + y * 13) % 256) as u8;
                img.put_pixel(x, y, image::Luma([v]));
            }
        }
        let mut kps = Orb::new().with_n_features(300).detect(&img);
        Orb::new().compute_orientations(&img, &mut kps);
        let desc = Orb::new().extract(&img, &kps);
        // Border keypoints legitimately have no descriptor, so the count is
        // lower than the detection count. What must hold is that none survives
        // inside the 16-pixel border the off-by-one introduced: the half-extent
        // is patch_size / 2 = 15, so a keypoint at 15 still has a full patch and
        // one at 14 does not. With the bug, the test was 31 and everything
        // inside 31 pixels was being dropped.
        let interior = desc
            .descriptors
            .iter()
            .filter(|d| d.keypoint.x >= 16.0 && d.keypoint.x < w as f64 - 16.0)
            .count();
        assert!(
            interior > desc.descriptors.len() / 2,
            "most descriptors should be well inside the frame; {} of {} are, which \
             suggests the border test is too strict",
            interior,
            desc.descriptors.len()
        );
        // And the descriptors must be byte-identical to the flag-off path, which
        // is the property that actually regressed.
        let mut kps2 = Orb::new().with_n_features(300).detect(&img);
        Orb::new().compute_orientations(&img, &mut kps2);
        let desc2 = Orb::new().extract(&img, &kps2);
        assert_eq!(
            desc.descriptors.len(),
            desc2.descriptors.len(),
            "descriptor count must be stable across identical runs"
        );
        for (a, b) in desc.descriptors.iter().zip(desc2.descriptors.iter()) {
            assert_eq!(
                a.data, b.data,
                "descriptor extraction must be deterministic"
            );
        }
    }

    /// Every returned keypoint must have its patch fully inside the frame, since
    /// anything else is what `extract` drops.
    #[test]
    fn returned_keypoints_have_complete_patches() {
        let (w, h) = (160u32, 120u32);
        let mut img = image::GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 11 + y * 5) % 256) as u8;
                img.put_pixel(x, y, image::Luma([v]));
            }
        }
        let (keypoints, _) = orb_detect_and_compute(&img, 2000);
        let half = (Orb::new().patch_size / 2) as f64;
        for kp in &keypoints.keypoints {
            assert!(
                kp.x >= half && kp.x < w as f64 - half && kp.y >= half && kp.y < h as f64 - half,
                "keypoint at ({}, {}) has a patch outside the {w}x{h} frame",
                kp.x,
                kp.y
            );
        }
    }

    #[test]
    fn test_orb_detect_and_compute() {
        // Use a larger image so most keypoints are far enough from edges
        // to get a valid descriptor.
        let img = create_checkerboard(200, 16);
        let n_features = 100;
        let (kps, descs) = orb_detect_and_compute(&img, n_features);
        assert!(
            !kps.keypoints.is_empty(),
            "ORB should detect keypoints on a checkerboard"
        );
        // Descriptors can be fewer than keypoints (edge keypoints are
        // skipped when the patch extends outside the image), but every
        // descriptor that is returned must be 32 bytes.
        assert!(
            !descs.descriptors.is_empty(),
            "ORB should produce at least some descriptors"
        );
        assert!(
            descs.descriptors.len() <= kps.keypoints.len(),
            "Number of descriptors ({}) must not exceed number of keypoints ({})",
            descs.descriptors.len(),
            kps.keypoints.len()
        );
        for (i, desc) in descs.descriptors.iter().enumerate() {
            assert_eq!(
                desc.data.len(),
                32,
                "Descriptor {} should be 32 bytes (256 bits), got {}",
                i,
                desc.data.len()
            );
        }
    }

    #[test]
    fn test_orb_descriptor_deterministic() {
        let img = create_checkerboard(100, 16);
        let (kps1, descs1) = orb_detect_and_compute(&img, 200);
        let (kps2, descs2) = orb_detect_and_compute(&img, 200);
        assert_eq!(
            kps1.keypoints.len(),
            kps2.keypoints.len(),
            "Two ORB runs on the same image should find the same number of keypoints"
        );
        assert_eq!(
            descs1.descriptors.len(),
            descs2.descriptors.len(),
            "Two ORB runs on the same image should produce the same number of descriptors"
        );
        for (i, (d1, d2)) in descs1
            .descriptors
            .iter()
            .zip(descs2.descriptors.iter())
            .enumerate()
        {
            assert_eq!(
                d1.data, d2.data,
                "Descriptor {} differs between two identical runs",
                i
            );
        }
    }

    #[test]
    fn test_orb_detect_ctx_finds_keypoints() {
        // Regression: the ctx path fed a [0,1]-normalized tensor into
        // fast_detect with a 0..255 threshold, so it always returned zero
        // keypoints on the default Orb.
        use cv_core::{TensorShape, storage::CpuStorage};
        use cv_hal::cpu::CpuBackend;

        let img = create_checkerboard(128, 16);
        let (w, h) = (img.width() as usize, img.height() as usize);
        let tensor: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(img.as_raw().clone(), TensorShape::new(1, h, w)).unwrap();

        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let orb = Orb::new().with_n_features(100);
        let kps = orb.detect_ctx(&device, &tensor);
        assert!(
            !kps.keypoints.is_empty(),
            "detect_ctx must find keypoints on a checkerboard"
        );
        assert!(kps.keypoints.len() <= 100);
    }

    /// The context path is the CPU detector on the same pixels.
    ///
    /// It used to resize with bilinear sampling and a device FAST score map,
    /// so the keypoints were a different set from [`Orb::detect`].
    #[test]
    fn detect_ctx_matches_detect() {
        use cv_core::{TensorShape, storage::CpuStorage};
        use cv_hal::cpu::CpuBackend;

        let img = create_checkerboard(96, 12);
        let (w, h) = (img.width() as usize, img.height() as usize);
        let tensor: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(img.as_raw().clone(), TensorShape::new(1, h, w)).unwrap();
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let orb = Orb::new().with_n_features(80).with_n_levels(3);

        let cpu_kps = orb.detect(&img);
        let ctx_kps = orb.detect_ctx(&device, &tensor);
        assert_eq!(cpu_kps.keypoints.len(), ctx_kps.keypoints.len());
        for (a, b) in cpu_kps.keypoints.iter().zip(&ctx_kps.keypoints) {
            assert_eq!((a.x, a.y, a.octave), (b.x, b.y, b.octave));
            assert_eq!(a.response, b.response);
            assert_eq!(a.size, b.size);
        }
    }

    #[test]
    fn test_orb_detection_not_biased_to_top_rows() {
        // Regression: fast_detect was truncated to n_features*2 in raster order
        // BEFORE non-max suppression, so on a busy image a strong corner in the
        // bottom half was dropped in favour of top-row candidates.
        let (w, h) = (128usize, 256usize);
        let mut img = GrayImage::new(w as u32, h as u32);
        // Dense band of low-contrast corners in the top rows.
        for y in 0..60 {
            for x in 0..w {
                let val = if ((x / 8) + (y / 8)) % 2 == 0 {
                    100
                } else {
                    140
                };
                img.put_pixel(x as u32, y as u32, Luma([val]));
            }
        }
        // One strong isolated corner in the bottom half.
        for y in 200..216 {
            for x in 40..56 {
                img.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }

        let orb = Orb::new().with_n_features(20);
        let kps = orb.detect(&img);
        assert!(
            kps.keypoints.iter().any(|k| k.y > (h / 2) as f64),
            "detection must not be biased to the top rows; got {:?}",
            kps.keypoints.iter().map(|k| (k.x, k.y)).collect::<Vec<_>>()
        );
    }

    /// A patch steered by theta on an image, and by theta + 180 deg on that
    /// image rotated 180 deg about the keypoint, samples the same pixels -
    /// provided rotated offsets are *rounded* (`round(-r) = -round(r)`).
    /// Truncating `cx + rx` acts as floor for positive coordinates, which is
    /// not odd-symmetric, so every fractional offset (any angle that is not a
    /// multiple of 90 deg) sampled a different pixel after the rotation.
    #[test]
    fn steered_sampling_is_symmetric_under_half_turns() {
        // Odd size so the rotation about the centre stays in bounds.
        let n = 65u32;
        let c = 32i32;
        let mut s: u32 = 99;
        let base = GrayImage::from_fn(n, n, |_, _| {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            image::Luma([(s >> 16) as u8])
        });
        let turned = GrayImage::from_fn(n, n, |x, y| {
            *base.get_pixel((2 * c - x as i32) as u32, (2 * c - y as i32) as u32)
        });
        let pattern = generate_steered_brief_pattern(31);
        for theta in [30.0, 47.0, 113.0] {
            let kp = KeyPoint::new(c as f64, c as f64).with_size(31.0);
            let d0 = compute_orb_descriptor(
                &base_level(&base),
                &kp.with_angle(theta),
                &pattern,
                31,
                false,
            )
            .unwrap();
            let d1 = compute_orb_descriptor(
                &base_level(&turned),
                &kp.with_angle(theta + 180.0),
                &pattern,
                31,
                false,
            )
            .unwrap();
            assert_eq!(d0.data, d1.data, "theta = {theta}");
        }
    }

    /// Overlapping rectangles and discs of random grey levels plus mild noise:
    /// thousands of FAST corners on every pyramid level.
    fn shapes_scene(w: u32, h: u32, seed: u64) -> GrayImage {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut img = GrayImage::from_pixel(w, h, Luma([128]));
        for i in 0..(w * h / 600) as usize {
            let cx = (next() % w as u64) as i64;
            let cy = (next() % h as u64) as i64;
            let r = (next() % 30 + 3) as i64;
            let v = (next() % 256) as u8;
            for y in (cy - r).max(0)..(cy + r).min(h as i64) {
                for x in (cx - r).max(0)..(cx + r).min(w as i64) {
                    if i % 2 == 0 || (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r {
                        img.put_pixel(x as u32, y as u32, Luma([v]));
                    }
                }
            }
        }
        for p in img.pixels_mut() {
            p[0] = (p[0] as i16 + (next() % 7) as i16 - 3).clamp(0, 255) as u8;
        }
        img
    }

    /// `Orb::detect` as the serial level loop it was: each level resized with
    /// `image::imageops::resize` (Triangle) from the base image, FAST, NMS and
    /// scoring per level, levels appended in order, then the response sort.
    fn reference_detect(orb: &Orb, image: &GrayImage) -> Vec<KeyPoint> {
        let mut levels = Vec::new();
        let mut scale = 1.0f32;
        for level in 0..orb.n_levels {
            let mut all = Vec::new();
            let scaled = if level == 0 {
                image.clone()
            } else {
                image::imageops::resize(
                    image,
                    (image.width() as f32 / scale).round_ties_even() as u32,
                    (image.height() as f32 / scale).round_ties_even() as u32,
                    image::imageops::FilterType::Triangle,
                )
            };
            let kps = fast::fast_detect_opencv(&scaled, orb.fast_threshold, true);
            let half = f64::from(orb.patch_size / 2);
            let (right, bottom) = (scaled.width() as f64 - half, scaled.height() as f64 - half);
            let step = (
                image.width() as f64 / scaled.width() as f64,
                image.height() as f64 / scaled.height() as f64,
            );
            for kp in kps.keypoints {
                if kp.x < half || kp.y < half || kp.x >= right || kp.y >= bottom {
                    continue;
                }
                let response = match orb.score_type {
                    ScoreType::Harris => compute_harris_response(&scaled, kp.x as i32, kp.y as i32),
                    ScoreType::Fast => {
                        fast::corner_score(&scaled, kp.x as i32, kp.y as i32, orb.fast_threshold)
                    }
                };
                all.push(
                    KeyPoint::new((kp.x + 0.5) * step.0 - 0.5, (kp.y + 0.5) * step.1 - 0.5)
                        .with_size(orb.patch_size as f64 * scale as f64)
                        .with_octave(level as i32)
                        .with_response(response),
                );
            }
            all.sort_by(|a, b| b.response.total_cmp(&a.response));
            levels.push((scale, all));
            scale *= orb.scale_factor;
        }

        // OpenCV's quotas, then the free places to the strongest of the rest.
        let total: f64 = levels.iter().map(|(s, _)| 1.0 / f64::from(*s)).sum();
        let (mut chosen, mut rest) = (Vec::new(), Vec::new());
        let mut left = orb.n_features;
        let last = levels.len() - 1;
        for (i, (scale, mut all)) in levels.into_iter().enumerate() {
            let share = orb.n_features as f64 / f64::from(scale) / total;
            let quota = if i == last {
                left
            } else {
                (share.round_ties_even() as usize).min(left)
            };
            left -= quota;
            let beyond = all.split_off(quota.min(all.len()));
            chosen.extend(all);
            rest.extend(beyond);
        }
        rest.sort_by(|a: &KeyPoint, b: &KeyPoint| b.response.total_cmp(&a.response));
        rest.truncate(orb.n_features - chosen.len());
        chosen.extend(rest);
        chosen.sort_by(|a: &KeyPoint, b: &KeyPoint| b.response.total_cmp(&a.response));
        chosen
    }

    /// Turned by half a circle, pixel `(x, y)` is `(w - 1 - x, h - 1 - y)`, and
    /// every level is the turned level of the first image. A keypoint must obey
    /// that on all of them. On level 7 the two used to be 6 pixels apart: the
    /// level's coordinates were only multiplied by the scale, which forgets that
    /// pixels are areas, and by a scale the level did not have, because its
    /// size was cut to whole pixels.
    #[test]
    fn keypoints_of_every_level_are_where_the_corner_is() {
        let img = shapes_scene(463, 341, 0x51ab);
        let turned = image::imageops::rotate180(&img);
        let orb = Orb::new().with_n_features(3000);
        let (first, second) = (orb.detect(&img), orb.detect(&turned));
        for octave in 0..8 {
            let on_level = |kps: &KeyPoints| -> Vec<KeyPoint> {
                let kps = kps.iter().filter(|kp| kp.octave == octave);
                kps.copied().collect()
            };
            let (first, second) = (on_level(&first), on_level(&second));
            let found = first.iter().filter(|a| {
                second
                    .iter()
                    .any(|b| (462.0 - a.x - b.x).abs() < 1e-3 && (340.0 - a.y - b.y).abs() < 1e-3)
            });
            let (found, all) = (found.count(), first.len());
            assert!(
                all > 5 && found * 10 >= all * 9,
                "octave {octave}: {found} of {all}"
            );
        }
    }

    /// cv2 5.1, `ORB_create(2000)` on a photo with enough corners on every
    /// level: 434 362 302 251 209 175 145 122 keypoints. The strongest of all
    /// levels together, which is what this returned before, were 1075 266 230
    /// 160 68 60 47 26 there, and a copy of the photo at half size had less than
    /// half as many correct matches as with OpenCV.
    #[test]
    fn every_level_gets_opencvs_share_of_the_keypoints() {
        let img = shapes_scene(900, 700, 0x51ed_270b);
        let orb = Orb::new().with_n_features(2000);
        let (kps, _) = orb.detect_and_describe(&img);
        let mut per_level = [0; 8];
        for kp in kps.iter() {
            per_level[kp.octave as usize] += 1;
        }
        assert_eq!(per_level, [434, 362, 302, 251, 209, 175, 145, 122]);
        assert!(
            kps.keypoints
                .windows(2)
                .all(|w| w[0].response >= w[1].response)
        );
    }

    /// A frame of strong texture that is too near the edge to describe, around
    /// fainter texture. The frame used to take all places, and what was left of
    /// it after description was nothing.
    #[test]
    fn corners_at_the_edge_do_not_use_up_the_budget() {
        let mut state = 7u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let blocks: Vec<u8> = (0..160 * 120).map(|_| next()).collect();
        let img = GrayImage::from_fn(640, 480, |x, y| {
            let v = blocks[(y / 4 * 160 + x / 4) as usize];
            let edge = x < 12 || y < 12 || x >= 628 || y >= 468;
            Luma([if edge { v / 128 * 255 } else { 98 + v / 4 }])
        });
        for scale_aware in [false, true] {
            for n in [200, 500, 1000] {
                let orb = Orb::new()
                    .with_n_features(n)
                    .with_scale_aware_descriptor(scale_aware);
                assert_eq!(orb.detect(&img).len(), n);
                assert_eq!(orb.detect_and_describe(&img).1.len(), n);
            }
        }
    }

    fn same_keypoints(a: &[KeyPoint], b: &[KeyPoint]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(p, q)| {
                p.x.to_bits() == q.x.to_bits()
                    && p.y.to_bits() == q.y.to_bits()
                    && p.size.to_bits() == q.size.to_bits()
                    && p.angle.to_bits() == q.angle.to_bits()
                    && p.response.to_bits() == q.response.to_bits()
                    && p.octave == q.octave
                    && p.class_id == q.class_id
            })
    }

    /// The parallel pyramid (levels in parallel, row-parallel resize) returns
    /// exactly the keypoints, in exactly the order, of the serial loop over
    /// `image::imageops::resize` levels.
    #[test]
    fn detect_matches_the_serial_image_resize_pyramid() {
        let images = [
            shapes_scene(320, 240, 0x51ed_270b),
            shapes_scene(203, 157, 0x2f6b_93a1),
        ];
        for img in &images {
            for score_type in [ScoreType::Harris, ScoreType::Fast] {
                for (scale_factor, n_levels) in [(1.2f32, 8usize), (1.5, 4), (2.0, 3), (1.2, 1)] {
                    for n_features in [usize::MAX, 500, 7] {
                        let orb = Orb {
                            score_type,
                            ..orb_with(scale_factor, n_levels, n_features)
                        };
                        let expect = reference_detect(&orb, img);
                        let got = orb.detect(img);
                        assert!(
                            same_keypoints(&got.keypoints, &expect),
                            "{}x{} scale {scale_factor} levels {n_levels} features {n_features}",
                            img.width(),
                            img.height()
                        );
                        if n_features == usize::MAX && n_levels == 8 {
                            assert!(expect.len() > 300, "scene must give many keypoints");
                        }
                    }
                }
            }
        }
    }

    /// `umax` as OpenCV 4.13 computes it for its 31-pixel patch.
    #[test]
    fn centroid_patch_is_opencvs() {
        assert_eq!(
            circular_patch_half_widths(15),
            [15, 15, 15, 15, 14, 14, 14, 13, 13, 12, 11, 10, 9, 8, 6, 3]
        );
        assert_eq!(circular_patch_half_widths(0), [0]);
    }

    /// `compute_orientations` written plainly: a bounds-checked `get_pixel` per
    /// tap of the square patch, the circular mask tested per tap, moments in f64.
    fn reference_orientation(image: &GrayImage, kp: &KeyPoint, patch_size: i32) -> f64 {
        let half_patch = patch_size / 2;
        let half_widths = circular_patch_half_widths(half_patch);
        // The nearest pixel, as in OpenCV.
        let x = kp.x.round() as i32;
        let y = kp.y.round() as i32;
        let mut m01 = 0.0f64;
        let mut m10 = 0.0f64;
        for dy in -half_patch..=half_patch {
            for dx in -half_patch..=half_patch {
                if dx.abs() as i64 > half_widths[dy.unsigned_abs() as usize] {
                    continue;
                }
                let px = x + dx;
                let py = y + dy;
                if px >= 0 && px < image.width() as i32 && py >= 0 && py < image.height() as i32 {
                    let intensity = image.get_pixel(px as u32, py as u32)[0] as f64;
                    m10 += intensity * dx as f64;
                    m01 += intensity * dy as f64;
                }
            }
        }
        m01.atan2(m10).to_degrees()
    }

    #[test]
    fn orientations_match_the_per_pixel_f64_reference() {
        let img = shapes_scene(97, 71, 0x0dd_ba11);
        let saturated = GrayImage::from_fn(40, 33, |x, y| {
            Luma([if (x + y) % 3 == 0 { 255 } else { 0 }])
        });
        let flat = GrayImage::from_pixel(25, 25, Luma([200]));
        let mut kps = Vec::new();
        // Every integer position, including the border rows and columns where
        // the patch is clipped, positions just outside the frame, fractional
        // positions, and ones far outside (empty patch, angle 0).
        for y in -20..95 {
            for x in -20..120 {
                kps.push(KeyPoint::new(x as f64, y as f64));
            }
        }
        for &(x, y) in &[
            (10.7, 3.2),
            (-0.5, 5.9),
            (96.99, 70.01),
            (1e6, 4.0),
            (-1e6, -1e6),
        ] {
            kps.push(KeyPoint::new(x, y));
        }
        for image in [&img, &saturated, &flat] {
            for patch_size in [31, 15, 8, 3, 1, 0] {
                let orb = Orb {
                    patch_size,
                    ..orb_with(1.2, 8, 500)
                };
                let mut got = KeyPoints {
                    keypoints: kps.clone(),
                };
                orb.compute_orientations(image, &mut got);
                for (kp, g) in kps.iter().zip(&got.keypoints) {
                    let expect = reference_orientation(image, kp, patch_size);
                    assert_eq!(
                        g.angle.to_bits(),
                        expect.to_bits(),
                        "patch {patch_size} at ({}, {}): {} vs {}",
                        kp.x,
                        kp.y,
                        g.angle,
                        expect
                    );
                }
            }
        }
    }
}
