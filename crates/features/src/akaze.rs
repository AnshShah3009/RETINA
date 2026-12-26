//! AKAZE (Accelerated-KAZE) feature detector and descriptor
//!
//! AKAZE finds blobs and corners in a scale space that is blurred by nonlinear
//! diffusion, which smooths within regions but not across edges, and describes
//! them with the binary M-LDB descriptor (Alcantarilla, Nuevo and Bartoli, "Fast
//! explicit diffusion for accelerated features in nonlinear scale spaces", BMVC
//! 2013). The descriptors are those of `cv2.AKAZE_create()` and can be matched
//! with ones made by OpenCV. The coarse octaves are blurred less than OpenCV's,
//! by the time their scale asks for, and give more keypoints.

use crate::Result;
use crate::descriptor::{Descriptor, Descriptors};
use cv_core::{Error, KeyPoint, KeyPoints, Tensor, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use rayon::prelude::*;
use scale_space::{DERIVATIVE_FACTOR, Level, Plane};

mod describe;
mod scale_space;

/// AKAZE feature detection and extraction parameters
///
/// The defaults are OpenCV's: 4 octaves of 4 sublevels, a threshold of 0.001 and
/// Perona-Malik type 2 diffusivity.
#[derive(Debug, Clone)]
pub struct AkazeParams {
    /// Number of octaves. The image is halved from one to the next, as long as
    /// it stays at least 80 pixels wide and 40 high.
    pub n_octaves: usize,
    /// Number of sublevels within each octave
    pub n_sublevels: usize,
    /// Smallest detector response of a keypoint, for grey values from 0 to 1
    pub threshold: f32,
    /// Type of non-linear diffusivity for scale-space construction
    pub diffusivity: DiffusivityType,
}

// Re-export DiffusivityType from cv_hal so downstream consumers can use cv_features::DiffusivityType
pub use cv_hal::context::DiffusivityType;

impl Default for AkazeParams {
    fn default() -> Self {
        Self {
            n_octaves: 4,
            n_sublevels: 4,
            threshold: 0.001,
            diffusivity: DiffusivityType::PeronaMalik2,
        }
    }
}

/// AKAZE (Accelerated-KAZE) feature detector and descriptor
///
/// Features are maxima of the determinant of the Hessian matrix in position and
/// scale. Each gets the direction of the gradients around it, and a descriptor
/// of 486 bits that turns and grows with it.
///
/// All of the work is done on the CPU. An image on another device is downloaded.
///
/// # Example
///
/// ```
/// use cv_core::{CpuTensor, TensorShape};
/// use cv_features::akaze::{Akaze, AkazeParams};
/// use cv_hal::{compute::ComputeDevice, cpu::CpuBackend};
///
/// // A blurred spot of about 6 pixels radius at (100, 90).
/// let grey = |x: f32, y: f32| 50.0 + 150.0 * (-(x * x + y * y) / 72.0).exp();
/// let pixels = (0..200 * 180)
///     .map(|i| grey((i % 200) as f32 - 100.0, (i / 200) as f32 - 90.0) as u8)
///     .collect();
/// let image = CpuTensor::<u8>::from_vec(pixels, TensorShape::new(1, 180, 200)).unwrap();
///
/// let cpu = CpuBackend::new().unwrap();
/// let (keypoints, descriptors) = Akaze::new(AkazeParams::default())
///     .detect_and_compute_ctx(&ComputeDevice::Cpu(&cpu), &image)
///     .unwrap();
/// assert_eq!(keypoints.len(), descriptors.len());
/// let kp = &keypoints.keypoints[0];
/// assert!((kp.x - 100.0).abs() < 1.0 && (kp.y - 90.0).abs() < 1.0);
/// ```
pub struct Akaze {
    params: AkazeParams,
}

impl Akaze {
    /// Create a new AKAZE detector with the given parameters
    pub fn new(params: AkazeParams) -> Self {
        Self { params }
    }

    /// Detect keypoints without computing descriptors
    ///
    /// # Returns
    ///
    /// The keypoints from the finest level to the coarsest. `size` is the
    /// diameter of the feature, `angle` its direction in degrees, `octave` the
    /// number of times the image was halved, and `class_id` the level.
    ///
    /// # Errors
    ///
    /// If the image cannot be read back from its device, or its storage does not
    /// fit its shape.
    pub fn detect_ctx<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        _ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> Result<KeyPoints>
    where
        Tensor<u8, S>: TensorToGpu<u8> + TensorToCpu<u8>,
    {
        let levels = scale_space::build(&grey_values(image)?, &self.params);
        Ok(self.find_keypoints(&levels))
    }

    /// Detect keypoints and compute their M-LDB descriptors
    ///
    /// # Returns
    ///
    /// The keypoints of [`Akaze::detect_ctx`] and for each a descriptor of 61
    /// bytes, to be compared by Hamming distance.
    ///
    /// # Errors
    ///
    /// The same as for [`Akaze::detect_ctx`].
    pub fn detect_and_compute_ctx<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        _ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> Result<(KeyPoints, Descriptors)>
    where
        Tensor<u8, S>: TensorToGpu<u8> + TensorToCpu<u8>,
    {
        let levels = scale_space::build(&grey_values(image)?, &self.params);
        let keypoints = self.find_keypoints(&levels);
        let descriptors = keypoints
            .keypoints
            .par_iter()
            .map(|kp| {
                let level = &levels[kp.class_id as usize];
                Descriptor::new(describe::describe(level, kp), *kp)
            })
            .collect();
        Ok((keypoints, Descriptors { descriptors }))
    }

    fn find_keypoints(&self, levels: &[Level]) -> KeyPoints {
        let mut maxima: Vec<Maxima> = levels
            .par_iter()
            .map(|level| Maxima::on(level, self.params.threshold))
            .collect();

        // The same feature shows on neighbouring levels. The strongest stays.
        for i in 1..levels.len() {
            let halved = levels[i].octave - levels[i - 1].octave;
            let radius = levels[i].radius << halved;
            let (before, after) = maxima.split_at_mut(i);
            before[i - 1].drop_weaker(&levels[i - 1], &after[0], &levels[i], radius, |v| {
                v << halved
            });
        }
        for i in (1..levels.len()).rev() {
            let halved = levels[i].octave - levels[i - 1].octave;
            let (before, after) = maxima.split_at_mut(i);
            let radius = levels[i].radius;
            after[0].drop_weaker(&levels[i], &before[i - 1], &levels[i - 1], radius, |v| {
                v >> halved
            });
        }

        let refined =
            levels
                .par_iter()
                .zip(&maxima)
                .enumerate()
                .flat_map_iter(|(id, (level, maxima))| {
                    maxima.remaining().filter_map(move |(x, y)| {
                        let mut kp = refine(level, x, y)?.with_class_id(id as i32);
                        kp.angle = describe::orientation(level, &kp);
                        Some(kp)
                    })
                });
        KeyPoints {
            keypoints: refined.collect(),
        }
    }
}

/// The image on the host, scaled to values from 0 to 1.
fn grey_values<S>(image: &Tensor<u8, S>) -> Result<Plane>
where
    S: Storage<u8> + cv_core::StorageFactory<u8> + 'static,
    Tensor<u8, S>: TensorToCpu<u8>,
{
    let host = image
        .to_cpu()
        .map_err(|e| Error::AlgorithmError(format!("Failed to read the image: {e}")))?;
    let (height, width) = host.shape.hw();
    let pixels = host.as_slice()?;
    if pixels.len() != width * height {
        return Err(Error::InvalidInput(format!(
            "AKAZE needs a single-channel image of {width}x{height} pixels, got {} values",
            pixels.len()
        )));
    }
    Ok(Plane {
        width,
        height,
        data: pixels.iter().map(|&v| f32::from(v) / 255.0).collect(),
    })
}

/// The candidates of one level.
struct Maxima {
    width: usize,
    height: usize,
    /// Every candidate found, in raster order, also those dropped since.
    points: Vec<(usize, usize)>,
    /// Per pixel, whether it is a candidate now.
    mask: Vec<bool>,
}

impl Maxima {
    /// The pixels whose response is above `threshold`, that of their 8 neighbours
    /// and that of the candidates within the level's radius. OpenCV drops a peak
    /// whose top lies between pixels of equal response; here one of them stays.
    fn on(level: &Level, threshold: f32) -> Self {
        let (width, height) = (level.response.width, level.response.height);
        let mut found = Self {
            width,
            height,
            points: Vec::new(),
            mask: vec![false; width * height],
        };
        let border = level.border;
        if height <= 2 * border || width <= 2 * border {
            return found;
        }
        let candidates: Vec<(usize, usize)> = (border..height - border)
            .into_par_iter()
            .flat_map_iter(|y| {
                let row = |y: usize| level.response.row(y);
                let (above, here, below) = (row(y - 1), row(y), row(y + 1));
                (border..width - border).filter_map(move |x| {
                    let v = here[x];
                    // Of equal neighbours the last in raster order is the peak.
                    let is_peak = v > threshold
                        && here[x - 1] <= v
                        && here[x + 1] < v
                        && above[x - 1..=x + 1].iter().all(|n| *n <= v)
                        && below[x - 1..=x + 1].iter().all(|n| *n < v);
                    is_peak.then_some((x, y))
                })
            })
            .collect();
        for (x, y) in candidates {
            if let Some(near) = found.near(x, y, level.radius) {
                if level.response.data[y * width + x] <= level.response.data[near] {
                    continue;
                }
                found.mask[near] = false;
            }
            found.mask[y * width + x] = true;
            found.points.push((x, y));
        }
        found
    }

    /// The first candidate in raster order within `radius` of `(x, y)`.
    fn near(&self, x: usize, y: usize, radius: usize) -> Option<usize> {
        let columns = x.saturating_sub(radius)..(x + radius).min(self.width);
        (y.saturating_sub(radius)..(y + radius).min(self.height)).find_map(|i| {
            let row = &self.mask[i * self.width..][..self.width];
            let mut columns = columns.clone();
            columns
                .find(|&j| row[j] && (j.abs_diff(x).pow(2) + i.abs_diff(y).pow(2) <= radius.pow(2)))
                .map(|j| i * self.width + j)
        })
    }

    fn remaining(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let in_mask = |&(x, y): &(usize, usize)| self.mask[y * self.width + x];
        self.points.iter().copied().filter(in_mask)
    }

    /// Drop the candidates of this level that are within `radius` of a stronger
    /// one of `other`, whose coordinates `project` brings to this level.
    fn drop_weaker(
        &mut self,
        level: &Level,
        other: &Maxima,
        other_level: &Level,
        radius: usize,
        project: impl Fn(usize) -> usize,
    ) {
        for (x, y) in other.remaining() {
            if let Some(near) = self.near(project(x), project(y), radius)
                && other_level.response.row(y)[x] > level.response.data[near]
            {
                self.mask[near] = false;
            }
        }
    }
}

/// The keypoint at the top of the parabola through the responses around pixel
/// `(x, y)`, or `None` if that is further away than a pixel.
fn refine(level: &Level, x: usize, y: usize) -> Option<KeyPoint> {
    let row = |y: usize| &level.response.row(y)[x - 1..=x + 1];
    let (above, here, below) = (row(y - 1), row(y), row(y + 1));
    let dx = 0.5 * (here[2] - here[0]);
    let dy = 0.5 * (below[1] - above[1]);
    let dxx = here[2] + here[0] - 2.0 * here[1];
    let dyy = below[1] + above[1] - 2.0 * here[1];
    let dxy = 0.25 * (below[2] + above[0] - above[2] - below[0]);
    let determinant = dxx * dyy - dxy * dxy;
    let (mut ox, mut oy) = (0.0, 0.0);
    if determinant != 0.0 {
        ox = (dxy * dy - dyy * dx) / determinant;
        oy = (dxy * dx - dxx * dy) / determinant;
    }
    if !(ox.abs() <= 1.0 && oy.abs() <= 1.0) {
        return None;
    }
    // The centre of a pixel of the level lies between pixels of the image.
    let ratio = (1u64 << level.octave) as f64;
    let place = |v: usize, offset: f32| (v as f64 + f64::from(offset) + 0.5) * ratio - 0.5;
    Some(
        KeyPoint::new(place(x, ox), place(y, oy))
            .with_size(2.0 * DERIVATIVE_FACTOR * level.sigma)
            .with_response(f64::from(here[1]))
            .with_octave(level.octave as i32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::{TensorShape, storage::CpuStorage};
    use cv_hal::cpu::CpuBackend;

    fn detect(width: usize, height: usize, pixels: Vec<u8>) -> KeyPoints {
        let image: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(pixels, TensorShape::new(1, height, width)).unwrap();
        let cpu = CpuBackend::new().unwrap();
        let akaze = Akaze::new(AkazeParams::default());
        let (keypoints, descriptors) = akaze
            .detect_and_compute_ctx(&ComputeDevice::Cpu(&cpu), &image)
            .unwrap();
        assert_eq!(keypoints.len(), descriptors.len());
        keypoints
    }

    /// Without the scale factor of the determinant only the smallest of these
    /// blobs was found, as 28 keypoints on neighbouring pixels and levels.
    /// cv2 5.1 finds two at the centre of the first and three of each other, of
    /// size 5.7 to 11.4.
    #[test]
    fn blobs_of_every_size_are_found_once_or_on_a_few_levels() {
        for (centre, sigma) in [(100.0, 3.0f64), (100.0, 6.0), (100.0, 10.0), (99.5, 6.0)] {
            let pixels = (0..200 * 200)
                .map(|i| {
                    let (x, y) = (f64::from(i % 200) - centre, f64::from(i / 200) - centre);
                    (60.0 + 150.0 * (-(x * x + y * y) / (2.0 * sigma * sigma)).exp()) as u8
                })
                .collect();
            let found = detect(200, 200, pixels);
            assert!((1..=3).contains(&found.len()), "{sigma}: {}", found.len());
            for kp in found.iter() {
                assert!((kp.x - centre).abs() < 0.2 && (kp.y - centre).abs() < 0.2);
            }
        }
    }

    /// The centre of a blob can lie between pixels, which then have the same
    /// response. One of them must stay; all used to reject each other.
    #[test]
    fn a_peak_shared_by_neighbouring_pixels_is_one_candidate() {
        let plane = |data: Vec<f32>| Plane {
            width: 40,
            height: 40,
            data,
        };
        let zeros = plane(vec![0.0; 40 * 40]);
        for tied in [
            &[(20, 20), (21, 20)][..],
            &[(20, 20), (21, 20), (20, 21), (21, 21)],
        ] {
            let mut response = zeros.clone();
            for (x, y) in tied {
                response.data[y * 40 + x] = 0.5;
            }
            let level = Level {
                image: zeros.clone(),
                lx: zeros.clone(),
                ly: zeros.clone(),
                response,
                sigma: 1.6,
                octave: 0,
                radius: 2,
                border: 15,
            };
            let found: Vec<_> = Maxima::on(&level, 0.001).remaining().collect();
            assert_eq!(found.len(), 1, "{tied:?}");
            let kp = refine(&level, found[0].0, found[0].1).unwrap();
            assert!((kp.x - 20.5).abs() < 0.2, "{}", kp.x);
        }
    }

    /// Grey levels are scaled to `[0, 1]`, so the default threshold means what it
    /// means in OpenCV: `cv2.AKAZE_create()` finds nothing in +-3 grey levels of
    /// noise. On the raw 0..255 values the Hessian determinant is 65025 times
    /// larger, and every noise pixel passed.
    #[test]
    fn sensor_noise_is_not_a_feature() {
        let mut state = 9u64;
        let noise = (0..200 * 200)
            .map(|_| {
                state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
                125 + ((state >> 16) % 7) as u8
            })
            .collect();
        assert_eq!(detect(200, 200, noise).len(), 0);
    }

    /// Images smaller than the filters, or without pixels, have no keypoints.
    #[test]
    fn a_tiny_image_has_no_keypoints() {
        for (w, h) in [(0, 0), (5, 0), (1, 1), (2, 7), (3, 90), (61, 60)] {
            let pixels = (0..w * h).map(|i| (i * 37 % 251) as u8).collect();
            assert!(detect(w, h, pixels).is_empty(), "{w}x{h}");
        }
    }

    #[test]
    fn no_octaves_or_sublevels_give_no_keypoints() {
        let cpu = CpuBackend::new().unwrap();
        let image: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(vec![9; 100 * 100], TensorShape::new(1, 100, 100)).unwrap();
        for (n_octaves, n_sublevels) in [(0, 4), (4, 0)] {
            let akaze = Akaze::new(AkazeParams {
                n_octaves,
                n_sublevels,
                ..AkazeParams::default()
            });
            let found = akaze.detect_ctx(&ComputeDevice::Cpu(&cpu), &image);
            assert!(found.unwrap().is_empty());
        }
    }
}
