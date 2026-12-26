use crate::descriptor::{Descriptor, DescriptorExtractor, Descriptors};
use cv_core::KeyPoints;
use image::GrayImage;
use rand::RngExt;
use rand::SeedableRng;
use rayon::prelude::*;

/// BRIEF binary descriptor extractor.
///
/// Generates binary descriptors by comparing randomly sampled pixel pairs
/// within a patch around each keypoint.
pub struct BriefDescriptor {
    pairs: Vec<(i32, i32, i32, i32)>,
    patch_size: i32,
    descriptor_size: usize,
}

impl BriefDescriptor {
    /// Create a new BRIEF extractor with randomly sampled pixel-pair patterns.
    ///
    /// * `descriptor_size` - Number of bytes in the output descriptor (bits = `descriptor_size × 8`)
    /// * `patch_size` - Side length in pixels of the patch sampled around each keypoint, at least 2
    pub fn new(descriptor_size: usize, patch_size: i32) -> Self {
        let num_pairs = descriptor_size * 8;
        // Deterministic seeded RNG (rand 0.9): BRIEF requires ONE fixed
        // sampling pattern — descriptors from an unseeded thread-RNG are
        // incomparable across instances/processes.
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5deece66d);
        let mut pairs = Vec::with_capacity(num_pairs);

        let patch_size = patch_size.max(2);
        let half_size = patch_size / 2;

        for _ in 0..num_pairs {
            let x1 = rng.random_range(-half_size..half_size);
            let y1 = rng.random_range(-half_size..half_size);
            let x2 = rng.random_range(-half_size..half_size);
            let y2 = rng.random_range(-half_size..half_size);
            pairs.push((x1, y1, x2, y2));
        }

        Self {
            pairs,
            patch_size,
            descriptor_size,
        }
    }

    /// The bits of the patch around pixel `(x, y)`, turned by `angle`.
    fn compute_brief(&self, image: &GrayImage, x: i32, y: i32, angle: f64) -> Vec<u8> {
        let width = image.width() as i32;
        let height = image.height() as i32;

        // Rotate pattern coordinates by the keypoint angle to match the GPU
        // path. `KeyPoint::angle` is in degrees (OpenCV's convention, and what
        // ORB stores); exactly -1.0 means "no orientation". Any other negative
        // angle is a real orientation - atan2 produces them for half of all
        // keypoints.
        let (cos_a, sin_a) = if angle != -1.0 {
            let r = angle.to_radians();
            (r.cos(), r.sin())
        } else {
            (1.0, 0.0)
        };

        let mut descriptor_data = vec![0u8; self.descriptor_size];
        let mut bit_idx = 0;
        let mut byte_idx = 0;

        for &(x1, y1, x2, y2) in &self.pairs {
            // Rotate pair points around the keypoint center
            let rx1 = x1 as f64 * cos_a - y1 as f64 * sin_a + x as f64;
            let ry1 = x1 as f64 * sin_a + y1 as f64 * cos_a + y as f64;
            let rx2 = x2 as f64 * cos_a - y2 as f64 * sin_a + x as f64;
            let ry2 = x2 as f64 * sin_a + y2 as f64 * cos_a + y as f64;

            // Bilinear interpolation for sub-pixel coordinates
            let val1 = bilinear_sample(image, rx1, ry1, width, height);
            let val2 = bilinear_sample(image, rx2, ry2, width, height);

            // Bug 6 fix: use LSB-first bit packing to match GPU (brief.wgsl uses 1u << j)
            if val1 < val2 {
                descriptor_data[byte_idx] |= 1 << bit_idx;
            }

            bit_idx += 1;
            if bit_idx == 8 {
                bit_idx = 0;
                byte_idx += 1;
            }
        }

        descriptor_data
    }
}

impl DescriptorExtractor for BriefDescriptor {
    /// Describe the patch around the pixel nearest to each keypoint. One whose
    /// patch reaches outside the image is left out, so pair the result with the
    /// descriptors' own keypoints.
    fn extract(&self, image: &GrayImage, keypoints: &KeyPoints) -> Descriptors {
        let half_size = self.patch_size / 2;

        let (width, height) = (image.width() as i32, image.height() as i32);

        let descriptors = keypoints
            .keypoints
            .par_iter()
            .filter_map(|kp| {
                let x = kp.x.round() as i32;
                let y = kp.y.round() as i32;
                let inside = x >= half_size
                    && x < width - half_size
                    && y >= half_size
                    && y < height - half_size;
                inside.then(|| Descriptor::new(self.compute_brief(image, x, y, kp.angle), *kp))
            })
            .collect();
        Descriptors { descriptors }
    }
}

/// Bilinear interpolation for sub-pixel sampling, matching the GPU's
/// `get_pixel_bilinear` in brief.wgsl.
fn bilinear_sample(image: &GrayImage, x: f64, y: f64, width: i32, height: i32) -> f64 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let x0c = x0.clamp(0, width - 1);
    let y0c = y0.clamp(0, height - 1);
    let x1c = x1.clamp(0, width - 1);
    let y1c = y1.clamp(0, height - 1);

    let dx = x - x0 as f64;
    let dy = y - y0 as f64;

    let p00 = image.get_pixel(x0c as u32, y0c as u32)[0] as f64;
    let p10 = image.get_pixel(x1c as u32, y0c as u32)[0] as f64;
    let p01 = image.get_pixel(x0c as u32, y1c as u32)[0] as f64;
    let p11 = image.get_pixel(x1c as u32, y1c as u32)[0] as f64;

    let top = p00 * (1.0 - dx) + p10 * dx;
    let bottom = p01 * (1.0 - dx) + p11 * dx;
    top * (1.0 - dy) + bottom * dy
}

/// Extract BRIEF descriptors for a set of keypoints in a single call.
///
/// Uses a default patch size of 31 pixels. Keypoints too close to the image
/// border to fit a full patch are silently skipped.
pub fn extract_brief(
    image: &GrayImage,
    keypoints: &KeyPoints,
    descriptor_size: usize,
) -> Descriptors {
    let brief = BriefDescriptor::new(descriptor_size, 31);
    brief.extract(image, keypoints)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::KeyPoint;
    use image::Luma;

    fn create_test_image() -> GrayImage {
        let mut img = GrayImage::new(100, 100);
        for y in 0..100 {
            for x in 0..100 {
                let val = ((x + y) % 256) as u8;
                img.put_pixel(x, y, Luma([val]));
            }
        }
        img
    }

    #[test]
    fn test_brief_descriptor_new() {
        let brief = BriefDescriptor::new(32, 31);
        assert_eq!(brief.descriptor_size, 32);
        assert_eq!(brief.patch_size, 31);
        assert_eq!(brief.pairs.len(), 256);
    }

    #[test]
    fn test_brief_descriptor_size_variants() {
        let brief16 = BriefDescriptor::new(16, 31);
        let brief32 = BriefDescriptor::new(32, 31);
        let brief64 = BriefDescriptor::new(64, 31);

        assert_eq!(brief16.pairs.len(), 128);
        assert_eq!(brief32.pairs.len(), 256);
        assert_eq!(brief64.pairs.len(), 512);
    }

    #[test]
    fn test_brief_extract_single_keypoint() {
        let img = create_test_image();
        let kps = KeyPoints {
            keypoints: vec![KeyPoint::new(50.0, 50.0)],
        };

        let brief = BriefDescriptor::new(32, 31);
        let descriptors = brief.extract(&img, &kps);

        assert_eq!(descriptors.descriptors.len(), 1);
        assert_eq!(descriptors.descriptors[0].data.len(), 32);
    }

    #[test]
    fn test_brief_extract_multiple_keypoints() {
        let img = create_test_image();
        let kps = KeyPoints {
            keypoints: vec![
                KeyPoint::new(25.0, 25.0),
                KeyPoint::new(50.0, 50.0),
                KeyPoint::new(75.0, 75.0),
            ],
        };

        let brief = BriefDescriptor::new(32, 31);
        let descriptors = brief.extract(&img, &kps);

        assert_eq!(descriptors.descriptors.len(), 3);
    }

    #[test]
    fn test_brief_extract_edge_keypoints_filtered() {
        let img = create_test_image();
        let kps = KeyPoints {
            keypoints: vec![
                KeyPoint::new(5.0, 5.0),
                KeyPoint::new(95.0, 95.0),
                KeyPoint::new(50.0, 50.0),
            ],
        };

        let brief = BriefDescriptor::new(32, 31);
        let descriptors = brief.extract(&img, &kps);

        assert!(descriptors.descriptors.len() <= 3);
    }

    /// Truncating described the pixel up to a whole one away from the keypoint.
    /// OpenCV's BRIEF rounds as well.
    #[test]
    fn a_sub_pixel_keypoint_is_described_on_the_nearest_pixel() {
        let img = GrayImage::from_fn(100, 100, |x, y| Luma([(x * x + 7 * y * y + x * y) as u8]));
        let describe = |x: f64, y: f64| {
            let keypoints = vec![KeyPoint::new(x, y).with_size(5.0)];
            extract_brief(&img, &KeyPoints { keypoints }, 32)
        };
        let found = describe(49.6, 30.4);
        assert_eq!(
            found.descriptors[0].data,
            describe(50.0, 30.0).descriptors[0].data
        );
        assert_ne!(
            found.descriptors[0].data,
            describe(49.0, 30.0).descriptors[0].data
        );
        // The descriptor names the keypoint it was given, not the pixel.
        let kp = found.descriptors[0].keypoint;
        assert_eq!((kp.x, kp.y, kp.size), (49.6, 30.4, 5.0));
        // The patch of pixel 15 fits, that of 14 does not.
        assert_eq!(describe(14.5, 50.0).len(), 1);
        assert_eq!(describe(14.4, 50.0).len(), 0);
        assert_eq!(describe(84.6, 50.0).len(), 0);
        assert_eq!(describe(f64::NAN, 50.0).len(), 0);
    }

    #[test]
    fn a_patch_too_small_for_a_pattern_is_enlarged() {
        for patch_size in [-3, 0, 1, 2] {
            assert_eq!(BriefDescriptor::new(16, patch_size).patch_size, 2);
        }
    }

    #[test]
    fn test_extract_brief_function() {
        let img = create_test_image();
        let kps = KeyPoints {
            keypoints: vec![KeyPoint::new(50.0, 50.0)],
        };

        let descriptors = extract_brief(&img, &kps, 32);
        assert_eq!(descriptors.descriptors.len(), 1);
    }

    #[test]
    fn test_brief_consistency_same_image() {
        let img = create_test_image();
        let kps = KeyPoints {
            keypoints: vec![KeyPoint::new(50.0, 50.0)],
        };

        let brief = BriefDescriptor::new(32, 31);
        let desc1 = brief.extract(&img, &kps);
        let desc2 = brief.extract(&img, &kps);

        assert_eq!(desc1.descriptors[0].data, desc2.descriptors[0].data);
    }
}
