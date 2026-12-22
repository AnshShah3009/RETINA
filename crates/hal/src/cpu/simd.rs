use wide::f32x8;

/// Convert interleaved 8-bit RGB to grey, exactly
/// `cv2.cvtColor(.., COLOR_RGB2GRAY)`: `(9798 R + 19235 G + 3735 B + 2^14) >> 15`.
///
/// OpenCV 4.13 uses these 15-bit weights, and so does
/// `cv_imgproc::rgb_to_gray_u8`. The f32 weights 0.299, 0.587, 0.114 used here
/// before gave one grey level off on 21,247 of the 2^24 colours.
///
/// The loop is left to the compiler: gathering the interleaved bytes into
/// explicit `wide` lanes cost more than the arithmetic (2.3 ms against 6.6 ms
/// at 1920x1080, and 9.4 ms for the f32 lanes).
///
/// # Panics
///
/// If `rgb.len() != 3 * gray.len()`.
pub fn rgb_to_gray_simd(rgb: &[u8], gray: &mut [u8]) {
    assert_eq!(rgb.len(), gray.len() * 3);
    for (g, px) in gray.iter_mut().zip(rgb.chunks_exact(3)) {
        let (r, gr, b) = (px[0] as u32, px[1] as u32, px[2] as u32);
        *g = ((9798 * r + 19235 * gr + 3735 * b + (1 << 14)) >> 15) as u8;
    }
}

/// Compute 1D convolution on a row of pixels using SIMD
///
/// * `src`: Source row data (must be padded or handled by caller for boundaries)
/// * `dst`: Destination row data
/// * `kernel`: Convolution kernel
/// * `radius`: Kernel radius (kernel size = 2 * radius + 1)
#[allow(clippy::needless_range_loop)]
pub fn convolve_row_1d(src: &[f32], dst: &mut [f32], kernel: &[f32], radius: usize) {
    let width = dst.len();
    let k_len = kernel.len();
    assert_eq!(k_len, 2 * radius + 1);

    // Process 8 pixels at a time. `step` is deliberately 1, not 8: the vectorised
    // lane for output x needs src[x..x+8] for *every* tap, so lanes x and x+8
    // both need different inputs. Stepping by 8 would recompute nothing and
    // leave lane 8 (and every lane after a partial tail) to the scalar
    // fallback, which is why short rows used to come back unwritten.
    let chunk_size = 1;
    let lanes = 8usize;
    let width_simd = if width >= lanes { width - lanes + 1 } else { 0 };

    for x in (0..width_simd).step_by(chunk_size) {
        let mut sum_v = f32x8::ZERO;

        for k in 0..k_len {
            let w = f32x8::splat(kernel[k]);
            // Load 8 pixels starting from src[x + k]
            let offset = x + k;
            if offset + lanes <= src.len() {
                let mut chunk = [0.0f32; 8];
                chunk.copy_from_slice(&src[offset..offset + lanes]);
                sum_v += f32x8::from(chunk) * w;
            }
        }

        let res: [f32; 8] = sum_v.into();
        dst[x..x + lanes].copy_from_slice(&res);
    }

    // Scalar fallback for remaining pixels (or entire row when width < 8)
    let scalar_start = if width_simd > 0 {
        width_simd - 1 + chunk_size
    } else {
        0
    };
    for x in scalar_start..width {
        let mut sum = 0.0f32;
        for k in 0..k_len {
            let offset = x + k;
            if offset < src.len() {
                sum += src[offset] * kernel[k];
            }
        }
        dst[x] = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rgb_to_gray_simd_parity() {
        let rgb = vec![
            255, 0, 0, // Red
            0, 255, 0, // Green
            0, 0, 255, // Blue
            255, 255, 255, // White
            0, 0, 0, // Black
            128, 128, 128, // Gray
            10, 20, 30, 100, 150, 200,
        ];
        let mut gray_simd = vec![0u8; 8];

        rgb_to_gray_simd(&rgb, &mut gray_simd);

        // `cv2.cvtColor(.., COLOR_RGB2GRAY)` of the same eight pixels.
        assert_eq!(gray_simd, [76, 150, 29, 255, 0, 128, 18, 141]);
    }

    #[test]
    fn test_convolve_row_1d_simd_parity() {
        let src = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let kernel = vec![0.25, 0.5, 0.25];
        let radius = 1;

        let mut dst_simd = vec![0.0f32; 8];
        let mut dst_scalar = [0.0f32; 8];

        // SIMD
        convolve_row_1d(&src, &mut dst_simd, &kernel, radius);

        // Scalar
        for x in 0..8 {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += src[x + k] * kernel[k];
            }
            dst_scalar[x] = sum;
        }

        for i in 0..8 {
            assert!((dst_simd[i] - dst_scalar[i]).abs() < 1e-6);
        }
    }
}
