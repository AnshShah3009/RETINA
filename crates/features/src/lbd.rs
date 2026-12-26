//! Line Binary Descriptor (LBD) for line matching
//!
//! LBD is a robust line descriptor that uses local gradient information.

use crate::line_matcher::LineDescriptor;
use image::GrayImage;
use rayon::prelude::*;

/// Parameters for the LBD (Line Binary Descriptor) extractor.
pub struct LbdParams {
    /// Number of samples on each side of the line, 1 to 8. They are spread over
    /// about 10 pixels whatever their number.
    pub n_bandwidth: usize,
}

impl Default for LbdParams {
    fn default() -> Self {
        Self { n_bandwidth: 7 }
    }
}

/// Line Binary Descriptor extractor.
pub struct Lbd {
    params: LbdParams,
}

impl Lbd {
    /// Create a new LBD extractor with the given parameters.
    pub fn new(params: LbdParams) -> Self {
        Self { params }
    }

    /// Compute LBD descriptors for a set of line segments in the image.
    ///
    /// Samples 32 points along each segment. At each it compares the gradient
    /// magnitudes at `n_bandwidth` distances from the line, on one side with
    /// those on the other. The two sides and the order of the points do not
    /// depend on which endpoint comes first, which is arbitrary in the output
    /// of a Hough transform.
    pub fn compute(
        &self,
        image: &GrayImage,
        segments: &[cv_imgproc::hough::LineSegment],
    ) -> Vec<LineDescriptor> {
        let grad = sobel_l1_magnitude(image);
        let (w, h) = image.dimensions();

        let n_bits = self.params.n_bandwidth.clamp(1, 8);
        let step = 10.5 / n_bits as f32;

        segments
            .par_iter()
            .map(|seg| {
                let mut packed = [0u8; 32];

                // From left to right, a vertical line upwards. The normal then
                // points down, or right from a vertical line.
                let (mut from, mut to) = ((seg.x1, seg.y1), (seg.x2, seg.y2));
                if to.0 < from.0 || (to.0 == from.0 && to.1 > from.1) {
                    std::mem::swap(&mut from, &mut to);
                }
                let (dx, dy) = (to.0 - from.0, to.1 - from.1);
                let len = (dx * dx + dy * dy).sqrt();

                if len > 1e-5 {
                    let (nx, ny) = (-dy / len, dx / len);
                    for (i, byte) in packed.iter_mut().enumerate() {
                        let t = i as f32 / 31.0;
                        let lx = from.0 + t * dx;
                        let ly = from.1 + t * dy;

                        for bit in 0..n_bits {
                            // Never 0, where a pixel is compared with itself,
                            // and no two bits at opposite offsets, which say
                            // the same.
                            let offset = (bit as f32 + 0.5) * step;
                            let x_p = (lx + nx * offset).round() as i32;
                            let y_p = (ly + ny * offset).round() as i32;
                            let x_n = (lx - nx * offset).round() as i32;
                            let y_n = (ly - ny * offset).round() as i32;

                            if x_p >= 0
                                && x_p < w as i32
                                && y_p >= 0
                                && y_p < h as i32
                                && x_n >= 0
                                && x_n < w as i32
                                && y_n >= 0
                                && y_n < h as i32
                            {
                                let idx_p = y_p as usize * w as usize + x_p as usize;
                                let idx_n = y_n as usize * w as usize + x_n as usize;

                                let g_p = grad[idx_p];
                                let g_n = grad[idx_n];

                                if g_p > g_n {
                                    *byte |= 1 << bit;
                                }
                            }
                        }
                    }
                }

                LineDescriptor {
                    data: packed.to_vec(),
                    segment: *seg,
                }
            })
            .collect()
    }
}

/// `|gx| + |gy|` of the 3x3 Sobel derivatives (BORDER_REPLICATE), from the
/// signed derivatives.
///
/// This used `cv_imgproc::sobel`, whose `u8` outputs saturate every negative
/// derivative to 0 before the `abs()` here could see it: a bright-to-dark
/// edge had zero gradient and its descriptor bits were all 0.
fn sobel_l1_magnitude(image: &GrayImage) -> Vec<f32> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let raw = image.as_raw();
    let px = |x: isize, y: isize| -> f32 {
        let x = x.clamp(0, w as isize - 1) as usize;
        let y = y.clamp(0, h as isize - 1) as usize;
        raw[y * w + x] as f32
    };
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            let y = y as isize;
            for (x, o) in row.iter_mut().enumerate() {
                let x = x as isize;
                let gx = px(x + 1, y - 1) - px(x - 1, y - 1)
                    + 2.0 * (px(x + 1, y) - px(x - 1, y))
                    + px(x + 1, y + 1)
                    - px(x - 1, y + 1);
                let gy = px(x - 1, y + 1) - px(x - 1, y - 1)
                    + 2.0 * (px(x, y + 1) - px(x, y - 1))
                    + px(x + 1, y + 1)
                    - px(x + 1, y - 1);
                *o = gx.abs() + gy.abs();
            }
        });
    out
}
