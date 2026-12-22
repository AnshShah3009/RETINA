use cv_core::Float;

pub(crate) fn get_val_cpu<T: Float>(src: &[T], w: usize, h: usize, x: i32, y: i32) -> T {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    src[cy * w + cx]
}

pub(crate) fn get_pixel_cpu(src: &[f32], w: usize, h: usize, x: i32, y: i32) -> f32 {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    src[cy * w + cx]
}

#[allow(clippy::needless_range_loop)]
pub(crate) fn has_9_contiguous_generic<T: Float>(vals: &[T; 16], high: T, low: T) -> bool {
    let mut b_mask = 0u32;
    let mut d_mask = 0u32;
    for i in 0..16 {
        if vals[i] > high {
            b_mask |= 1 << i;
        }
        if vals[i] < low {
            d_mask |= 1 << i;
        }
    }

    let b_mask_ext = b_mask | (b_mask << 16);
    let d_mask_ext = d_mask | (d_mask << 16);

    for i in 0..16 {
        if (b_mask_ext >> i) & 0x1ff == 0x1ff {
            return true;
        }
        if (d_mask_ext >> i) & 0x1ff == 0x1ff {
            return true;
        }
    }
    false
}

pub(crate) fn hamming_dist(a: &[u8], b: &[u8]) -> u32 {
    let mut dist = 0;
    for i in 0..a.len() {
        dist += (a[i] ^ b[i]).count_ones();
    }
    dist
}

/// `(index, score)` of every candidate of a greedy NMS, strongest first; equal
/// scores keep their input order.
///
/// Candidates with a NaN score are left out, as `cv::dnn::NMSBoxes`'s
/// `score > score_threshold` leaves them out. Compared as `Equal` to every
/// other score, a NaN box could be selected first and suppress a real one, and
/// `sort_by` may panic on an order that is not total.
pub(crate) fn nms_order<T: PartialOrd>(scores: impl Iterator<Item = T>) -> Vec<(usize, T)> {
    let mut order: Vec<(usize, T)> = scores
        .enumerate()
        .filter(|(_, s)| s.partial_cmp(s).is_some())
        .collect();
    order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    order
}
