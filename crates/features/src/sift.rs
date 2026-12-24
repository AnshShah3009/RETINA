#![allow(deprecated)]

use cv_core::{Descriptors, Error, KeyPoint, KeyPoints, Tensor, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::TensorToCpu;
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

/// SIFT (Scale-Invariant Feature Transform) feature detector and descriptor
///
/// Implements Lowe's Scale-Invariant Feature Transform for robust feature detection,
/// extraction, and matching. SIFT features are invariant to scale, rotation, and
/// illumination changes.
///
/// # Algorithm Overview
///
/// SIFT builds a Gaussian scale-space pyramid and detects extrema in the
/// Difference-of-Gaussians (DoG) pyramid. Each detected keypoint is refined
/// with sub-pixel accuracy and assigned a descriptor based on local gradients.
///
/// # Parameters
///
/// * `n_octaves` - Number of scale octaves in the pyramid (typically 4-5), not
///   counting the upsampled one
/// * `n_layers` - Number of blur levels per octave (typically 3-5)
/// * `sigma` - Initial Gaussian blur standard deviation
/// * `contrast_threshold` - Minimum contrast for keypoint acceptance
/// * `edge_threshold` - Ratio threshold to reject edge-like features
/// * `upsample` - Also search the image doubled in size
/// * `n_features` - Upper limit on the number of keypoints
///
/// With the default parameters the keypoints and descriptors are those of
/// `cv2.SIFT_create(enable_precise_upscale=True)`, up to rounding and to the
/// number of octaves, which OpenCV derives from the image size. OpenCV's
/// keypoint size is a diameter; [`KeyPoint::size`] here is the Gaussian sigma,
/// half of that.
pub struct Sift {
    /// Number of octaves (pyramid levels) in the scale space
    pub n_octaves: usize,
    /// Number of Gaussian blur layers per octave
    pub n_layers: usize,
    /// Initial Gaussian blur sigma parameter
    pub sigma: f32,
    /// Minimum contrast threshold for keypoint selection (0-1 range)
    pub contrast_threshold: f32,
    /// Edge response threshold for rejecting edge features (typically 10-15)
    pub edge_threshold: f32,
    /// Also search an octave of the image doubled in size, as Lowe's paper and
    /// OpenCV do. The finest structure is only found there; it usually holds
    /// more keypoints than all other octaves together.
    pub upsample: bool,
    /// Keep only this many keypoints, strongest response first (`0` keeps all).
    pub n_features: usize,
}

impl Default for Sift {
    /// Default SIFT parameters with 4 octaves, 3 layers, and balanced thresholds
    ///
    /// Uses conservative settings: sigma=1.6, contrast_threshold=0.04, edge_threshold=10.0
    fn default() -> Self {
        Self {
            n_octaves: 4,
            n_layers: 3,
            sigma: 1.6,
            contrast_threshold: 0.04,
            edge_threshold: 10.0,
            upsample: true,
            n_features: 0,
        }
    }
}

impl Sift {
    /// Create a new SIFT detector with default parameters
    ///
    /// Equivalent to `Sift::default()`. Provides balanced feature detection
    /// with 4 octaves and 3 layers per octave.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build SIFT Gaussian scale-space pyramid
    ///
    /// Constructs a multi-octave Gaussian scale-space by iteratively blurring
    /// and downsampling the image. Each octave contains multiple blur levels
    /// at progressively increasing sigma values.
    ///
    /// # Arguments
    ///
    /// * `ctx` - Compute device (CPU or GPU) for Gaussian filtering
    /// * `image` - Input grayscale image (u8 format, 0-255 range)
    ///
    /// # Returns
    ///
    /// * `Ok(Vec<Vec<Tensor<u8, S>>>>` - Pyramid[octave][layer] with `n_octaves` x `n_layers+3` layers,
    ///   or fewer octaves when halving the image leaves no pixels
    /// * `Err(FeatureError)` - If blur or resize operations fail
    ///
    /// # Errors
    ///
    /// May return errors if:
    /// - GPU operations fail (memory transfer, computation)
    /// - Image dimensions are invalid or too small
    /// - Tensor operations fail
    ///
    /// # Scale Relationship
    ///
    /// Between octaves, the image is downsampled 2x. Within each octave,
    /// sigma increases by factor `k = 2^(1/n_layers)`. The pyramid starts at the
    /// size of the image whatever [`Sift::upsample`] says.
    #[allow(clippy::type_complexity)]
    pub fn build_scale_space<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> crate::Result<Vec<Vec<Tensor<f32, cv_core::storage::CpuStorage<f32>>>>> {
        let input = convert_to_f32_cpu(ctx, image)?;
        self.octaves(&input, SIFT_INIT_SIGMA, self.n_octaves)
    }

    /// The scale space of `input`, which already carries `init_sigma` of blur.
    fn octaves(
        &self,
        input: &HostImage,
        init_sigma: f32,
        n_octaves: usize,
    ) -> crate::Result<Vec<Vec<HostImage>>> {
        if self.n_layers == 0 || !(self.sigma.is_finite() && self.sigma > 0.0) {
            return Err(Error::InvalidInput(format!(
                "SIFT needs at least one layer and a positive sigma, got {} and {}",
                self.n_layers, self.sigma
            )));
        }
        let mut pyramid: Vec<Vec<HostImage>> = Vec::with_capacity(n_octaves);

        // OpenCV assumes the input already carries SIFT_INIT_SIGMA = 0.5 of
        // blur and adds only the difference to reach `sigma`.
        let s0 = self.sigma;
        let k = 2.0f32.powf(1.0 / self.n_layers as f32);
        let base_sigma = (s0 * s0 - init_sigma * init_sigma).max(0.01).sqrt();

        for octave in 0..n_octaves {
            let mut layers = Vec::with_capacity(self.n_layers + 3);

            // Octave 0 starts from the input; every later octave starts from
            // layer `n_layers` of the previous one (blur 2*sigma), decimated
            // by 2 - which is blur `sigma` in the new pixel units, so no
            // further blur is added.
            let base_layer = if octave == 0 {
                blur(input, base_sigma)?
            } else {
                decimate_2x(&pyramid[octave - 1][self.n_layers])?
            };
            // Nothing is left to decimate: the image is too small for the
            // remaining octaves, as OpenCV's octave count takes into account.
            if octave > 0 && base_layer.shape.len() == 0 {
                break;
            }
            layers.push(base_layer);

            for i in 1..(self.n_layers + 3) {
                let prev = layers
                    .last()
                    .ok_or_else(|| Error::AlgorithmError("Layer stack is empty".into()))?;
                let sig_prev = s0 * k.powi(i as i32 - 1);
                let sig_total = sig_prev * k;
                let sig_inc = (sig_total * sig_total - sig_prev * sig_prev).sqrt();
                let blurred = blur(prev, sig_inc)?;
                layers.push(blurred);
            }
            pyramid.push(layers);
        }
        Ok(pyramid)
    }

    /// Compute Difference-of-Gaussians (DoG) pyramid for keypoint detection
    ///
    /// Computes the DoG by subtracting successive Gaussian layers in each octave.
    /// The DoG pyramid is used for detecting local extrema that correspond to
    /// potential keypoints.
    ///
    /// # Arguments
    ///
    /// * `ctx` - Compute device for tensor operations
    /// * `gaussian_pyramid` - Gaussian pyramid from [`build_scale_space`]
    ///
    /// # Returns
    ///
    /// * `Ok(Vec<Vec<Tensor<f32, CpuStorage<f32>>>>>` - DoG pyramid[octave][layer-1]
    /// * `Err(FeatureError)` - If tensor operations fail
    ///
    /// # Output Shape
    ///
    /// For input with n_layers per octave, produces (n_layers-1) DoG layers per octave.
    /// All DoG tensors are converted to f32 CPU storage for subsequent processing.
    #[allow(clippy::type_complexity)]
    pub fn compute_dog(
        &self,
        ctx: &ComputeDevice,
        gaussian_pyramid: &[Vec<Tensor<f32, cv_core::storage::CpuStorage<f32>>>],
    ) -> crate::Result<Vec<Vec<Tensor<f32, cv_core::storage::CpuStorage<f32>>>>> {
        let host = HostDevice::new(ctx)?;
        let ctx = &host.device(ctx);
        let mut dog_pyramid = Vec::with_capacity(gaussian_pyramid.len());

        for octave_layers in gaussian_pyramid {
            let mut dog_layers = Vec::with_capacity(octave_layers.len() - 1);
            for i in 0..(octave_layers.len() - 1) {
                let a_f32 = &octave_layers[i + 1];
                let b_f32 = &octave_layers[i];

                let diff = ctx
                    .subtract(a_f32, b_f32)
                    .map_err(|e| Error::AlgorithmError(format!("Subtraction failed: {}", e)))?;
                dog_layers.push(diff);
            }
            dog_pyramid.push(dog_layers);
        }
        Ok(dog_pyramid)
    }

    /// Detect SIFT keypoints with sub-pixel refinement
    ///
    /// Complete SIFT keypoint detection pipeline:
    /// 1. Build Gaussian scale-space
    /// 2. Compute Difference-of-Gaussians
    /// 3. Find DoG extrema
    /// 4. Refine locations to sub-pixel accuracy
    /// 5. Filter by contrast and edge-response
    ///
    /// # Arguments
    ///
    /// * `ctx` - Compute device (CPU or GPU)
    /// * `image` - Input grayscale image (u8, 0-255 range)
    ///
    /// # Returns
    ///
    /// * `Ok((KeyPoints, Gaussian Pyramid))` - Detected keypoints and the scale-space for descriptor computation
    /// * `Err(FeatureError)` - If any stage fails
    ///
    /// # Errors
    ///
    /// May fail if:
    /// - Scale-space construction fails
    /// - DoG computation fails
    /// - Extrema detection fails
    /// - Sub-pixel refinement fails
    ///
    /// # Output Properties
    ///
    /// Each keypoint includes:
    /// - Position (x, y) in the input image
    /// - Scale (size), the Gaussian sigma in input pixels
    /// - Octave: `-1` for the upsampled image, `0` for the input size. With
    ///   [`Sift::upsample`] the returned pyramid starts with the upsampled
    ///   octave, so octave `o` is at index `o + 1`.
    /// - The absolute refined DoG value as the response
    #[allow(clippy::type_complexity)]
    pub fn detect_and_refine<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> crate::Result<(
        KeyPoints,
        Vec<Vec<Tensor<f32, cv_core::storage::CpuStorage<f32>>>>,
    )> {
        let (extrema, pyramid) = self.find_extrema(ctx, image)?;
        let first = self.first_octave();
        let mut keypoints: Vec<KeyPoint> = extrema.iter().map(|e| e.keypoint(first)).collect();
        retain_strongest(&mut keypoints, self.n_features, |k| k.response);
        Ok((KeyPoints { keypoints }, pyramid))
    }

    /// OpenCV's number for the first octave of the pyramid.
    fn first_octave(&self) -> i32 {
        if self.upsample { -1 } else { 0 }
    }

    /// Scale space, DoG extrema and their sub-pixel refinement.
    fn find_extrema<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> crate::Result<(Vec<Extremum>, Vec<Vec<HostImage>>)> {
        let input = convert_to_f32_cpu(ctx, image)?;
        let gaussian_pyramid = if self.upsample {
            // Doubling the image doubles the blur it is assumed to carry.
            let doubled = upsample_2x(&input)?;
            self.octaves(&doubled, 2.0 * SIFT_INIT_SIGMA, self.n_octaves + 1)?
        } else {
            self.octaves(&input, SIFT_INIT_SIGMA, self.n_octaves)?
        };
        let dog_pyramid = self.compute_dog(ctx, &gaussian_pyramid)?;
        // OpenCV's candidate threshold, `cvFloor(0.5 * contrastThreshold /
        // nOctaveLayers * 255)` grey levels: half of what a refined extremum
        // needs, because refinement can only raise the value.
        let candidate =
            (0.5 * self.contrast_threshold / self.n_layers as f32 * 255.0).floor() / 255.0;
        let mut all = Vec::new();
        for (octave, dog_layers) in dog_pyramid.iter().enumerate() {
            let (h, w) = dog_layers[0].shape.hw();
            if w <= 2 * IMAGE_BORDER || h <= 2 * IMAGE_BORDER {
                continue;
            }
            let layers = dog_layers
                .iter()
                .map(|l| {
                    l.storage
                        .as_slice()
                        .ok_or_else(|| Error::AlgorithmError("DoG layer not on CPU".into()))
                })
                .collect::<crate::Result<Vec<&[f32]>>>()?;
            let dog = DogOctave {
                layers: &layers,
                w,
                h,
            };

            for s in 1..self.n_layers + 1 {
                let rows: Vec<Vec<Extremum>> = (IMAGE_BORDER..h - IMAGE_BORDER)
                    .into_par_iter()
                    .map(|y| {
                        (IMAGE_BORDER..w - IMAGE_BORDER)
                            .filter(|&x| dog.is_extremum(s, x, y, candidate))
                            .filter_map(|x| {
                                let found = refine_extremum(&dog, (s, x, y), self, IMAGE_BORDER)?;
                                Some(Extremum { octave, ..found })
                            })
                            .collect()
                    })
                    .collect();
                all.extend(rows.into_iter().flatten());
            }
        }

        // Two candidates can refine to the same point.
        let mut seen = std::collections::HashSet::with_capacity(all.len());
        all.retain(|e| seen.insert((e.octave, e.x.to_bits(), e.y.to_bits(), e.sigma.to_bits())));
        Ok((all, gaussian_pyramid))
    }

    /// Detect SIFT keypoints and compute 128-dimensional descriptors
    ///
    /// Complete SIFT feature extraction pipeline:
    /// 1. Detect and refine keypoints using DoG extrema
    /// 2. Compute 128-dimensional orientation histograms for each keypoint
    /// 3. Normalize descriptors for rotation invariance
    ///
    /// # Arguments
    ///
    /// * `ctx` - Compute device (CPU or GPU)
    /// * `image` - Input grayscale image (u8, values 0-255)
    ///
    /// # Returns
    ///
    /// * `Ok((KeyPoints, Descriptors))` - Detected features and their 128-element descriptors
    /// * `Err(FeatureError)` - If detection or descriptor computation fails
    ///
    /// # Errors
    ///
    /// May fail if:
    /// - Keypoint detection fails (see [`detect_and_refine`])
    /// - Descriptor computation fails (GPU/CPU operations)
    /// - Device operations fail
    ///
    /// # Descriptor Format
    ///
    /// Each descriptor is 128 bytes (u8 values 0-255), representing a normalized
    /// 4x4x8 histogram of image gradients around the keypoint. The descriptor is
    /// invariant to rotation and scale within the detected feature scale.
    ///
    /// A keypoint whose surroundings have several strong gradient directions is
    /// returned once per direction, as in OpenCV.
    ///
    /// # Devices
    ///
    /// Orientations and descriptors are computed on the CPU whatever `ctx` is,
    /// so that features from any two machines can be matched against each
    /// other. cv-hal's GPU kernels for them use another histogram layout.
    pub fn detect_and_compute<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> crate::Result<(KeyPoints, Descriptors)> {
        let (extrema, pyramid) = self.find_extrema(ctx, image)?;
        let first = self.first_octave();
        let layer = |e: &Extremum| -> crate::Result<(&[f32], usize, usize)> {
            let image = &pyramid[e.octave][e.layer];
            let (h, w) = image.shape.hw();
            let data = image
                .storage
                .as_slice()
                .ok_or_else(|| Error::AlgorithmError("Scale-space layer not on CPU".into()))?;
            Ok((data, w, h))
        };

        let oriented = extrema
            .par_iter()
            .map(|e| {
                let (data, w, h) = layer(e)?;
                Ok(dominant_orientations(data, w, h, e)
                    .into_iter()
                    .map(|angle| (e, angle))
                    .collect::<Vec<_>>())
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let mut oriented: Vec<(&Extremum, f32)> = oriented.into_iter().flatten().collect();
        retain_strongest(&mut oriented, self.n_features, |(e, _)| {
            f64::from(e.response)
        });

        let descriptors = oriented
            .par_iter()
            .map(|&(e, angle)| {
                let (data, w, h) = layer(e)?;
                Ok(cv_core::Descriptor::new(
                    describe(data, w, h, e, angle),
                    e.keypoint(first).with_angle(f64::from(angle)),
                ))
            })
            .collect::<crate::Result<Vec<_>>>()?;
        Ok((
            KeyPoints {
                keypoints: descriptors.iter().map(|d| d.keypoint).collect(),
            },
            Descriptors { descriptors },
        ))
    }

    /// Detect SIFT keypoints using the best available device
    ///
    /// High-level convenience function that automatically selects the best compute
    /// device (GPU or CPU) for keypoint detection via the runtime scheduler.
    ///
    /// # Arguments
    ///
    /// * `image` - Input grayscale image (u8, 0-255 range)
    ///
    /// # Returns
    ///
    /// * `Ok(KeyPoints)` - Detected SIFT features
    /// * `Err(FeatureError)` - If device selection or detection fails
    ///
    /// # Errors
    ///
    /// May fail if:
    /// - Device selection fails (returns CPU fallback)
    /// - Keypoint detection fails
    pub fn detect<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        image: &Tensor<u8, S>,
    ) -> crate::Result<KeyPoints> {
        let runner = match cv_runtime::scheduler()
            .and_then(|s| s.best_gpu_or_cpu_for(cv_runtime::orchestrator::WorkloadHint::Throughput))
        {
            Ok(group) => cv_runtime::RuntimeRunner::Group(group),
            Err(_) => cv_runtime::default_runner().unwrap_or_else(|_| {
                cv_runtime::orchestrator::RuntimeRunner::Sync(cv_hal::DeviceId(0))
            }),
        };
        match runner.device() {
            Ok(device) => {
                let (kps, _) = self.detect_and_refine(&device, image)?;
                Ok(kps)
            }
            Err(e) => Err(Error::AlgorithmError(format!(
                "Failed to get device: {}",
                e
            ))),
        }
    }

    /// Detect keypoints and compute descriptors using the best available device
    ///
    /// High-level convenience function that automatically selects the best compute
    /// device (GPU or CPU) for the full SIFT pipeline via the runtime scheduler.
    ///
    /// # Arguments
    ///
    /// * `image` - Input grayscale image (u8 format, 0-255 value range)
    ///
    /// # Returns
    ///
    /// * `Ok((KeyPoints, Descriptors))` - Detected features and 128-dimensional descriptors
    /// * `Err(FeatureError)` - If device selection or extraction fails
    ///
    /// # Errors
    ///
    /// May fail if:
    /// - Runtime scheduler fails to find a device (falls back to CPU)
    /// - Feature detection fails
    /// - Descriptor computation fails
    ///
    /// # Performance Note
    ///
    /// This method uses the cv-runtime scheduler to select between GPU and CPU
    /// based on current system load and availability.
    pub fn compute<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        image: &Tensor<u8, S>,
    ) -> crate::Result<(KeyPoints, Descriptors)> {
        let runner = match cv_runtime::scheduler()
            .and_then(|s| s.best_gpu_or_cpu_for(cv_runtime::orchestrator::WorkloadHint::Throughput))
        {
            Ok(group) => cv_runtime::RuntimeRunner::Group(group),
            Err(_) => cv_runtime::default_runner().unwrap_or_else(|_| {
                cv_runtime::orchestrator::RuntimeRunner::Sync(cv_hal::DeviceId(0))
            }),
        };
        match runner.device() {
            Ok(device) => self.detect_and_compute(&device, image),
            Err(e) => Err(Error::AlgorithmError(format!(
                "Failed to get device: {}",
                e
            ))),
        }
    }
}

/// The device for the stages that work on the host scale space.
///
/// [`Sift::build_scale_space`] returns host tensors, and `GpuContext` accepts
/// only GPU ones, so with a GPU context the blur, the subtraction and the
/// extrema search each returned an error - and [`Sift::detect`] and
/// [`Sift::compute`] pick the GPU whenever there is one. These stages now run
/// on the CPU backend.
struct HostDevice(Option<cv_hal::cpu::CpuBackend>);

impl HostDevice {
    fn new(ctx: &ComputeDevice) -> crate::Result<Self> {
        match ctx {
            ComputeDevice::Gpu(_) => cv_hal::cpu::CpuBackend::new()
                .map(|backend| Self(Some(backend)))
                .ok_or_else(|| Error::AlgorithmError("could not create CpuBackend".into())),
            _ => Ok(Self(None)),
        }
    }

    fn device<'a>(&'a self, ctx: &ComputeDevice<'a>) -> ComputeDevice<'a> {
        match &self.0 {
            Some(backend) => ComputeDevice::Cpu(backend),
            None => *ctx,
        }
    }
}

/// A scale-space layer in host memory.
type HostImage = Tensor<f32, cv_core::storage::CpuStorage<f32>>;

/// Extrema closer to the edge of a layer are ignored (`SIFT_IMG_BORDER`).
const IMAGE_BORDER: usize = 5;

/// Blur already present in the input image, as OpenCV's `SIFT_INIT_SIGMA`.
const SIFT_INIT_SIGMA: f32 = 0.5;

/// `cv::GaussianBlur`'s kernel size for a float image and `ksize = 0`:
/// `cvRound(sigma * 4 * 2 + 1) | 1`, i.e. +-4 sigma.
///
/// The scale space used a fixed 7 taps, which is +-1 sigma at the top of an
/// octave; normalised, that truncated kernel blurs far less than `sigma`.
fn gaussian_ksize(sigma: f32) -> usize {
    ((sigma * 8.0 + 1.0).round_ties_even() as usize) | 1
}

/// Gaussian blur with OpenCV's default border, `BORDER_REFLECT_101`
/// (`d c b | a b c d | c b a`).
///
/// cv-hal's float blur repeats the edge pixel and has no border argument. That
/// moves the keypoints near the edge of every octave, by up to 0.4 pixels on
/// the parity fixture, and an octave of 60 pixels is mostly edge.
fn blur(src: &HostImage, sigma: f32) -> crate::Result<HostImage> {
    let (h, w) = src.shape.hw();
    let data = src
        .storage
        .as_slice()
        .ok_or_else(|| Error::AlgorithmError("Scale-space layer not on CPU".into()))?;
    let mut out = vec![0.0f32; w * h];
    if w > 0 && h > 0 {
        let radius = gaussian_ksize(sigma) / 2;
        let falloff = -0.5 / f64::from(sigma).powi(2);
        let weights: Vec<f64> = (0..=radius)
            .map(|i| (falloff * (i * i) as f64).exp())
            .collect();
        let sum = 2.0 * weights.iter().sum::<f64>() - weights[0];
        // `kernel[i]` is the weight of the two pixels `i` away.
        let kernel: Vec<f32> = weights.iter().map(|v| (v / sum) as f32).collect();

        let mut rows = vec![0.0f32; w * h];
        rows.par_chunks_mut(w)
            .zip(data.par_chunks(w))
            .for_each_init(
                || vec![0.0f32; w + 2 * radius],
                |padded, (dst, src)| {
                    for (i, p) in padded.iter_mut().enumerate() {
                        *p = src[reflect_101(i as isize - radius as isize, w)];
                    }
                    for (d, c) in dst.iter_mut().zip(&padded[radius..]) {
                        *d = kernel[0] * c;
                    }
                    for (i, &k) in kernel.iter().enumerate().skip(1) {
                        let sides = padded[radius - i..].iter().zip(&padded[radius + i..]);
                        for (d, (l, r)) in dst.iter_mut().zip(sides) {
                            *d += k * (l + r);
                        }
                    }
                },
            );
        out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
            let row = |offset: isize| &rows[reflect_101(y as isize + offset, h) * w..][..w];
            for (d, c) in dst.iter_mut().zip(row(0)) {
                *d = kernel[0] * c;
            }
            for (i, &k) in kernel.iter().enumerate().skip(1) {
                let sides = row(-(i as isize)).iter().zip(row(i as isize));
                for (d, (a, b)) in dst.iter_mut().zip(sides) {
                    *d += k * (a + b);
                }
            }
        });
    }
    Tensor::from_vec(out, src.shape)
        .map_err(|e| Error::AlgorithmError(format!("Failed to create blurred layer: {}", e)))
}

/// Index of the pixel that stands in for `i` outside `0..len`, mirrored about
/// the edge pixels.
fn reflect_101(i: isize, len: usize) -> usize {
    let last = len as isize - 1;
    if last == 0 {
        return 0;
    }
    let i = i.rem_euclid(2 * last);
    (if i > last { 2 * last - i } else { i }) as usize
}

/// `resize(src, Size(w / 2, h / 2), 0, 0, INTER_NEAREST)`: keep every second
/// pixel, starting at (0, 0). A bilinear resize averages each 2x2 block,
/// which is extra blur the next octave does not account for.
fn decimate_2x(
    src: &Tensor<f32, cv_core::storage::CpuStorage<f32>>,
) -> crate::Result<Tensor<f32, cv_core::storage::CpuStorage<f32>>> {
    let (h, w) = src.shape.hw();
    let data = src
        .storage
        .as_slice()
        .ok_or_else(|| Error::AlgorithmError("Scale-space layer not on CPU".into()))?;
    let (nh, nw) = (h / 2, w / 2);
    let mut out = Vec::with_capacity(nh * nw);
    for y in 0..nh {
        let row = &data[2 * y * w..];
        out.extend((0..nw).map(|x| row[2 * x]));
    }
    Tensor::from_vec(out, cv_core::TensorShape::new(1, nh, nw))
        .map_err(|e| Error::AlgorithmError(format!("Failed to create octave base: {}", e)))
}

/// Double the image so that output pixel `x` is the input at `x / 2`.
///
/// This is OpenCV's `enable_precise_upscale`. A plain bilinear resize samples
/// at `x / 2 - 0.25` instead and shifts every keypoint by a quarter pixel.
fn upsample_2x(src: &HostImage) -> crate::Result<HostImage> {
    let (h, w) = src.shape.hw();
    let data = src
        .storage
        .as_slice()
        .ok_or_else(|| Error::AlgorithmError("Input image not on CPU".into()))?;
    let mut out = vec![0.0f32; 4 * w * h];
    if w > 0 {
        out.par_chunks_mut(2 * w).enumerate().for_each(|(y, row)| {
            let top = &data[(y / 2) * w..][..w];
            let bottom = &data[y.div_ceil(2).min(h - 1) * w..][..w];
            for (x, pair) in row.chunks_exact_mut(2).enumerate() {
                let next = (x + 1).min(w - 1);
                pair[0] = 0.5 * (top[x] + bottom[x]);
                pair[1] = 0.25 * (top[x] + bottom[x] + top[next] + bottom[next]);
            }
        });
    }
    Tensor::from_vec(out, cv_core::TensorShape::new(1, 2 * h, 2 * w))
        .map_err(|e| Error::AlgorithmError(format!("Failed to create doubled image: {}", e)))
}

/// Keep the `n` items with the largest `response` in their original order.
/// Equal responses keep the earlier item; `n == 0` keeps everything.
fn retain_strongest<T>(items: &mut Vec<T>, n: usize, response: impl Fn(&T) -> f64) {
    if n == 0 || items.len() <= n {
        return;
    }
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| response(&items[b]).total_cmp(&response(&items[a])));
    let mut keep = vec![false; items.len()];
    for &i in &order[..n] {
        keep[i] = true;
    }
    let mut kept = keep.into_iter();
    items.retain(|_| kept.next().unwrap_or(false));
}

/// A refined DoG extremum, in the pixel units of its own octave.
#[derive(Debug, Clone, Copy)]
struct Extremum {
    /// Index into the pyramid.
    octave: usize,
    /// Gaussian layer nearest below the extremum's scale.
    layer: usize,
    /// Pixel the refinement converged on.
    col: usize,
    row: usize,
    /// Sub-pixel position.
    x: f32,
    y: f32,
    /// Gaussian sigma of the extremum's scale.
    sigma: f32,
    /// Absolute DoG value at the sub-pixel position.
    response: f32,
}

impl Extremum {
    /// The keypoint in input pixels; `first` is the number of octave 0 of the
    /// pyramid (-1 when that is the doubled image).
    fn keypoint(&self, first: i32) -> KeyPoint {
        let octave = self.octave as i32 + first;
        let scale = 2.0f64.powi(octave);
        KeyPoint::new(f64::from(self.x) * scale, f64::from(self.y) * scale)
            .with_size(f64::from(self.sigma) * scale)
            .with_octave(octave)
            .with_response(f64::from(self.response))
    }
}

/// The DoG layers of one octave as plain slices.
struct DogOctave<'a> {
    layers: &'a [&'a [f32]],
    w: usize,
    h: usize,
}

impl DogOctave<'_> {
    #[inline]
    fn at(&self, s: usize, x: usize, y: usize) -> f32 {
        self.layers[s][y * self.w + x]
    }

    /// Whether the value at `(s, x, y)` exceeds `threshold` in magnitude and
    /// none of its 26 neighbours goes further in the same direction. As in
    /// OpenCV, a neighbour may be equal.
    ///
    /// cv-hal's `sift_extrema` applies its edge test here, at the discrete
    /// position, where OpenCV applies it only after the refinement.
    #[inline]
    fn is_extremum(&self, s: usize, x: usize, y: usize, threshold: f32) -> bool {
        let value = self.at(s, x, y);
        if value.abs() <= threshold {
            return false;
        }
        let sign = value.signum();
        let magnitude = value * sign;
        // Nearest rows first: most pixels fail on one of them.
        for layer in [s, s - 1, s + 1] {
            for row in [y, y - 1, y + 1] {
                let at = row * self.w + x;
                let near = &self.layers[layer][at - 1..=at + 1];
                if near.iter().any(|v| v * sign > magnitude) {
                    return false;
                }
            }
        }
        true
    }
}

/// Fit a quadratic around a discrete extremum `(layer, x, y)`, move to its peak,
/// and keep it if it converges, has enough contrast and is not on an edge.
///
/// Follows `adjustLocalExtrema` in OpenCV's `modules/features2d/src/
/// sift.simd.hpp`; section 4 of Lowe's 2004 paper.
fn refine_extremum(
    dog: &DogOctave,
    (mut s, mut x, mut y): (usize, usize, usize),
    params: &Sift,
    border: usize,
) -> Option<Extremum> {
    let inside = |s: usize, x: usize, y: usize| {
        s >= 1
            && s <= params.n_layers
            && s + 1 < dog.layers.len()
            && x >= border
            && x + border < dog.w
            && y >= border
            && y + border < dog.h
    };
    for _ in 0..5 {
        if !inside(s, x, y) {
            return None;
        }
        let v = dog.at(s, x, y);
        let grad = Vector3::new(
            0.5 * (dog.at(s, x + 1, y) - dog.at(s, x - 1, y)),
            0.5 * (dog.at(s, x, y + 1) - dog.at(s, x, y - 1)),
            0.5 * (dog.at(s + 1, x, y) - dog.at(s - 1, x, y)),
        );
        let dxx = dog.at(s, x + 1, y) + dog.at(s, x - 1, y) - 2.0 * v;
        let dyy = dog.at(s, x, y + 1) + dog.at(s, x, y - 1) - 2.0 * v;
        let dss = dog.at(s + 1, x, y) + dog.at(s - 1, x, y) - 2.0 * v;
        let dxy = 0.25
            * (dog.at(s, x + 1, y + 1) - dog.at(s, x - 1, y + 1) - dog.at(s, x + 1, y - 1)
                + dog.at(s, x - 1, y - 1));
        let dxs = 0.25
            * (dog.at(s + 1, x + 1, y) - dog.at(s + 1, x - 1, y) - dog.at(s - 1, x + 1, y)
                + dog.at(s - 1, x - 1, y));
        let dys = 0.25
            * (dog.at(s + 1, x, y + 1) - dog.at(s + 1, x, y - 1) - dog.at(s - 1, x, y + 1)
                + dog.at(s - 1, x, y - 1));
        let hessian = Matrix3::new(dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss);
        let offset = -(hessian.try_inverse()? * grad);
        if !offset.iter().all(|o| o.is_finite()) {
            return None;
        }

        if offset.iter().all(|o| o.abs() < 0.5) {
            let response = (v + 0.5 * grad.dot(&offset)).abs();
            if response * (params.n_layers as f32) < params.contrast_threshold {
                return None;
            }
            // Principal curvatures: reject when their ratio exceeds the edge
            // threshold.
            let (trace, det) = (dxx + dyy, dxx * dyy - dxy * dxy);
            let r = params.edge_threshold;
            if det <= 0.0 || trace * trace * r >= (r + 1.0) * (r + 1.0) * det {
                return None;
            }
            return Some(Extremum {
                octave: 0,
                layer: s,
                col: x,
                row: y,
                x: x as f32 + offset.x,
                y: y as f32 + offset.y,
                sigma: params.sigma * 2f32.powf((s as f32 + offset.z) / params.n_layers as f32),
                response,
            });
        }

        // A step past the start of the layer becomes 0, which `inside` rejects;
        // one past the end stays past it.
        let step = |at: usize, by: f32| (at as f32 + by.round_ties_even()).max(0.0) as usize;
        x = step(x, offset.x);
        y = step(y, offset.y);
        s = step(s, offset.z);
    }
    // Still moving after five steps: not a stable extremum.
    None
}

/// Bins of the orientation histogram.
const ORIENTATION_BINS: usize = 36;

/// Directions, in degrees `[0, 360)`, of every peak of the gradient histogram
/// around `e` that reaches 80 % of the highest one.
///
/// Angles are measured from the x axis towards the y axis, which points down.
/// Follows `calcOrientationHist` and its caller in OpenCV's `sift.simd.hpp`.
fn dominant_orientations(src: &[f32], w: usize, h: usize, e: &Extremum) -> Vec<f32> {
    const N: usize = ORIENTATION_BINS;
    let sigma = 1.5 * e.sigma;
    let radius = (4.5 * e.sigma).round_ties_even() as isize;
    let weight_scale = -1.0 / (2.0 * sigma * sigma);

    let mut raw = [0.0f32; N];
    for y in inner_range(e.row, radius, h) {
        let dy = y as f32 - e.row as f32;
        for x in inner_range(e.col, radius, w) {
            let dx = x as f32 - e.col as f32;
            let gx = src[y * w + x + 1] - src[y * w + x - 1];
            let gy = src[(y + 1) * w + x] - src[(y - 1) * w + x];
            let weight = ((dx * dx + dy * dy) * weight_scale).exp();
            let degrees = gy.atan2(gx).to_degrees();
            let bin = (degrees * N as f32 / 360.0).round_ties_even() as i32;
            raw[bin.rem_euclid(N as i32) as usize] += weight * (gx * gx + gy * gy).sqrt();
        }
    }

    // Smooth with (1, 4, 6, 4, 1) / 16.
    let hist: [f32; N] = std::array::from_fn(|i| {
        (raw[(i + N - 2) % N] + raw[(i + 2) % N]) / 16.0
            + (raw[(i + N - 1) % N] + raw[(i + 1) % N]) * 4.0 / 16.0
            + raw[i] * 6.0 / 16.0
    });
    let threshold = 0.8 * hist.iter().copied().fold(0.0, f32::max);
    let mut angles = Vec::with_capacity(2);
    for i in 0..N {
        let (left, centre, right) = (hist[(i + N - 1) % N], hist[i], hist[(i + 1) % N]);
        if centre > left && centre > right && centre >= threshold {
            // Peak of the parabola through the three bins.
            let bin = i as f32 + 0.5 * (left - right) / (left - 2.0 * centre + right);
            let angle = (bin * 360.0 / N as f32).rem_euclid(360.0);
            // `rem_euclid` can round up to the modulus itself.
            angles.push(if angle >= 360.0 { 0.0 } else { angle });
        }
    }
    angles
}

/// `centre - radius ..= centre + radius`, without the first and last index of
/// `0..len`, where a central difference would leave the image.
fn inner_range(centre: usize, radius: isize, len: usize) -> std::ops::Range<usize> {
    let centre = centre as isize;
    let end = (centre + radius + 1).min(len as isize - 1).max(1);
    let start = (centre - radius).max(1).min(end);
    start as usize..end as usize
}

/// Spatial cells of the descriptor along each axis.
const CELLS: usize = 4;
/// Orientation bins per cell.
const CELL_BINS: usize = 8;

/// The 128-byte SIFT descriptor of `e` for the direction `angle` (degrees).
///
/// Gradients are rotated into the keypoint's frame, weighted by a Gaussian of
/// half the window width and shared between the eight nearest histogram bins.
/// The histogram is normalised, clamped at 0.2, normalised again and scaled by
/// 512. Follows `calcSIFTDescriptor` in OpenCV's `sift.simd.hpp`.
fn describe(src: &[f32], w: usize, h: usize, e: &Extremum, angle: f32) -> Vec<u8> {
    const D: usize = CELLS;
    const N: usize = CELL_BINS;
    // OpenCV works with angles measured the other way round (y up). Following
    // it keeps the order of the 128 values identical.
    let ori = (360.0 - angle).rem_euclid(360.0);
    let cell_width = 3.0 * e.sigma;
    let diagonal = ((w * w + h * h) as f32).sqrt();
    let radius = (cell_width * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5)
        .round_ties_even()
        .min(diagonal) as isize;
    let (sin, cos) = ori.to_radians().sin_cos();
    let (sin, cos) = (sin / cell_width, cos / cell_width);
    let weight_scale = -2.0 / (D * D) as f32;
    let bins_per_degree = N as f32 / 360.0;
    let centre = D as f32 / 2.0 - 0.5;
    let (col, row) = (
        e.x.round_ties_even() as usize,
        e.y.round_ties_even() as usize,
    );

    // One extra cell on each side takes the shares that fall outside.
    let mut hist = [[[0.0f32; N]; D + 2]; D + 2];
    for y in inner_range(row, radius, h) {
        let i = y as f32 - row as f32;
        for x in inner_range(col, radius, w) {
            let j = x as f32 - col as f32;
            let c_rot = j * cos - i * sin;
            let r_rot = j * sin + i * cos;
            let (rbin, cbin) = (r_rot + centre, c_rot + centre);
            if !(rbin > -1.0 && rbin < D as f32 && cbin > -1.0 && cbin < D as f32) {
                continue;
            }
            let gx = src[y * w + x + 1] - src[y * w + x - 1];
            let gy = src[(y - 1) * w + x] - src[(y + 1) * w + x];
            let magnitude =
                (gx * gx + gy * gy).sqrt() * ((c_rot * c_rot + r_rot * r_rot) * weight_scale).exp();
            let obin = (gy.atan2(gx).to_degrees() - ori) * bins_per_degree;

            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (fr, fc, fo) = (rbin - r0, cbin - c0, obin - o0);
            let (r, c) = ((r0 as i32 + 1) as usize, (c0 as i32 + 1) as usize);
            let o = (o0 as i32).rem_euclid(N as i32) as usize;
            let o_next = (o + 1) % N;
            for (dr, wr) in [(0, 1.0 - fr), (1, fr)] {
                for (dc, wc) in [(0, 1.0 - fc), (1, fc)] {
                    let share = magnitude * wr * wc;
                    let cell = &mut hist[r + dr][c + dc];
                    cell[o] += share * (1.0 - fo);
                    cell[o_next] += share * fo;
                }
            }
        }
    }

    let mut values = Vec::with_capacity(D * D * N);
    for row in &hist[1..=D] {
        for cell in &row[1..=D] {
            values.extend_from_slice(cell);
        }
    }
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let limit = 0.2 * norm(&values);
    for v in &mut values {
        *v = v.min(limit);
    }
    let scale = 512.0 / norm(&values).max(f32::EPSILON);
    values
        .iter()
        .map(|v| (v * scale).round_ties_even().clamp(0.0, 255.0) as u8)
        .collect()
}

/// Turn SIFT descriptors into RootSIFT: the square root of each entry's share of the sum.
///
/// The Euclidean distance of such descriptors is the Hellinger distance of the
/// histograms, in which a few large entries no longer decide everything. They tell right
/// from wrong matches better, at no cost. See Arandjelović and Zisserman, "Three things
/// everyone should know to improve object retrieval" (2012).
///
/// Both images of a pair need the same treatment, and it must be applied only once.
/// Descriptors that are not SIFT's 128 bytes stay as they are.
///
/// # Example
///
/// ```
/// use cv_core::{Descriptor, Descriptors, KeyPoint};
/// use cv_features::sift::to_root_sift;
///
/// let mut data = vec![0u8; 128];
/// (data[0], data[1]) = (90, 10);
/// let mut set = Descriptors { descriptors: vec![Descriptor::new(data, KeyPoint::new(0.0, 0.0))] };
/// to_root_sift(&mut set);
/// // 512 * sqrt(0.1); the first one, 512 * sqrt(0.9), does not fit into a byte.
/// assert_eq!(set.descriptors[0].data[..3], [255, 162, 0]);
/// ```
pub fn to_root_sift(descriptors: &mut Descriptors) {
    descriptors.descriptors.par_iter_mut().for_each(|d| {
        if d.data.len() != CELLS * CELLS * CELL_BINS {
            return;
        }
        let sum: f32 = d.data.iter().map(|&v| f32::from(v)).sum();
        for v in &mut d.data {
            let root = (f32::from(*v) / sum.max(1.0)).sqrt();
            *v = (512.0 * root).round_ties_even().clamp(0.0, 255.0) as u8;
        }
    });
}

fn convert_to_f32_cpu<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
    ctx: &ComputeDevice,
    input: &Tensor<u8, S>,
) -> crate::Result<Tensor<f32, cv_core::storage::CpuStorage<f32>>> {
    use cv_core::storage::CpuStorage;
    use cv_hal::storage::GpuStorage;

    let cpu_u8 = if let Some(gpu_storage) = input.storage.as_any().downcast_ref::<GpuStorage<u8>>()
    {
        let input_gpu = Tensor {
            storage: gpu_storage.clone(),
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        };
        let gpu_ctx = match ctx {
            ComputeDevice::Gpu(g) => g,
            _ => {
                return Err(Error::AlgorithmError(
                    "GpuStorage requires GPU context".into(),
                ));
            }
        };
        input_gpu
            .to_cpu_ctx(gpu_ctx)
            .map_err(|e| Error::AlgorithmError(format!("GPU download failed: {}", e)))?
    } else if let Some(cpu_storage) = input.storage.as_any().downcast_ref::<CpuStorage<u8>>() {
        let input_cpu = Tensor {
            storage: cpu_storage.clone(),
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        };
        input_cpu.clone()
    } else {
        return Err(Error::AlgorithmError("Unsupported storage type".into()));
    };

    let slice_u8 = cpu_u8
        .storage
        .as_slice()
        .ok_or_else(|| Error::AlgorithmError("Failed to get u8 slice".into()))?;
    let data_f32: Vec<f32> = slice_u8.iter().map(|&v| v as f32 / 255.0).collect();

    Tensor::from_vec(data_f32, input.shape)
        .map_err(|e| Error::AlgorithmError(format!("Failed to create f32 tensor: {}", e)))
}

/// Detect SIFT keypoints using an optional GPU compute context.
///
/// Falls back to CPU detection when no GPU context is available.
pub fn sift_detect_ctx<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
    ctx: &ComputeDevice,
    image: &Tensor<u8, S>,
    params: &Sift,
) -> crate::Result<KeyPoints> {
    let (kps, _) = params.detect_and_refine(ctx, image)?;
    Ok(kps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::{Result, TensorShape, storage::CpuStorage};
    use cv_hal::cpu::CpuBackend;

    fn create_test_image() -> Result<Tensor<u8, CpuStorage<u8>>> {
        let size = 128usize;
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                if ((x / 16) + (y / 16)) % 2 == 0 {
                    data[y * size + x] = 255;
                }
            }
        }
        Tensor::from_vec(data, TensorShape::new(1, size, size))
            .map_err(|e| Error::AlgorithmError(format!("Failed to create test image: {}", e)))
    }

    #[test]
    fn test_sift_detect_and_refine() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let tensor = create_test_image().unwrap();
        let sift = Sift::new();
        let (kps, _) = sift.detect_and_refine(&device, &tensor).unwrap();
        assert!(!kps.is_empty());
    }

    #[test]
    fn test_sift_full_pipeline() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let tensor = create_test_image().unwrap();
        let sift = Sift::new();
        let (kps, descs) = sift.detect_and_compute(&device, &tensor).unwrap();
        assert_eq!(kps.len(), descs.len());
        if !descs.descriptors.is_empty() {
            assert_eq!(descs.descriptors[0].data.len(), 128);
        }
    }

    /// The image is halved per octave until nothing is left of it. Four octaves
    /// of a 7-pixel side used to index an empty layer and panic, as did 8
    /// octaves of a 100-pixel one.
    #[test]
    fn an_image_too_small_for_every_octave_is_not_a_panic() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        for (w, h) in [(0, 0), (0, 5), (1, 1), (3, 40), (7, 7), (40, 2)] {
            let image: Tensor<u8, CpuStorage<u8>> =
                Tensor::from_vec(vec![100; w * h], TensorShape::new(1, h, w)).unwrap();
            let (kps, _) = Sift::new().detect_and_compute(&device, &image).unwrap();
            assert!(kps.is_empty(), "{w}x{h}");
        }

        let image = create_test_image().unwrap();
        let deep = Sift {
            n_octaves: 12,
            ..Sift::default()
        };
        let pyramid = deep.build_scale_space(&device, &image).unwrap();
        assert_eq!(pyramid.len(), 8, "128 pixels can be halved seven times");
        assert!(
            !deep
                .detect_and_refine(&device, &image)
                .unwrap()
                .0
                .is_empty()
        );
    }

    #[test]
    fn refinement_accepts_the_top_dog_layer() {
        // `dog_layers` holds n_layers+2 entries and the caller indexes s in
        // 1..=n_layers, so the top layer (s == n_layers) is valid and must not
        // be discarded by the bounds check.
        let n_layers = 3usize;
        let (h, w) = (8usize, 8usize);
        let mut layers = vec![vec![0.0f32; h * w]; n_layers + 2];
        // A single strong DoG spike is an extremum with an invertible Hessian.
        layers[n_layers][4 * w + 4] = 10.0;
        let layers: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let dog = super::DogOctave {
            layers: &layers,
            w,
            h,
        };
        let params = Sift {
            n_layers,
            contrast_threshold: 0.01,
            ..Sift::default()
        };

        assert!(
            super::refine_extremum(&dog, (n_layers, 4, 4), &params, 1).is_some(),
            "the top DoG layer of an octave must not be discarded"
        );
        // One layer above the top is out of range.
        assert!(super::refine_extremum(&dog, (n_layers + 1, 4, 4), &params, 1).is_none());
    }
}
