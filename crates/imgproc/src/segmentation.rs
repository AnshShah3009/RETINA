//! Image segmentation algorithms: watershed, GrabCut, and flood fill.

use cv_core::{CpuTensor, Float};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

pub use crate::grab_cut::{GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD, GrabCutMode, grab_cut};

type Result<T> = cv_core::Result<T>;

// ---------------------------------------------------------------------------
// Watershed
// ---------------------------------------------------------------------------

/// Label of the pixels between two basins.
const BORDER: i32 = -1;
/// Label of a pixel that waits in the queue.
const QUEUED: i32 = -2;

/// Watershed segmentation, `cv2.watershed`: the labels grow from their seeds,
/// the pixels most similar to a labelled neighbour first, until they meet.
///
/// Neighbours are the four pixels above, below, left and right. Among equally
/// similar pixels, the one found first comes first. For images with whole
/// values from 0 to 255 the result equals OpenCV's in every pixel.
///
/// # Arguments
/// * `image` - 3-channel color image in CHW layout (channels=3).
/// * `markers` - Integer marker tensor (channels=1, same H x W as image).
///   - Positive values are seed labels.
///   - `0` means unknown / unlabeled, and so do negative values, which a
///     previous call may have left.
///   - After the call, boundary pixels are set to `-1`. The outermost pixels
///     of the image are always boundary, seeds among them included.
///   - Without any seed off the image border, the other pixels stay `0`.
///
/// # Errors
/// Returns an error if the image is not 3-channel, the markers are not 1-channel,
/// or if the spatial dimensions do not match.
///
/// # Example
///
/// ```
/// use cv_core::{CpuTensor, TensorShape};
///
/// let image: CpuTensor<f32> = CpuTensor::from_vec(vec![0.0; 21], TensorShape::new(3, 1, 7))?;
/// let image = CpuTensor::from_vec(image.as_slice()?.repeat(3), TensorShape::new(3, 3, 7))?;
/// let mut seeds = vec![0; 21];
/// (seeds[8], seeds[12]) = (1, 2);
/// let mut markers = CpuTensor::from_vec(seeds, TensorShape::new(1, 3, 7))?;
/// cv_imgproc::segmentation::watershed(&image, &mut markers)?;
/// assert_eq!(markers.as_slice()?[7..14], [-1, 1, 1, -1, 2, 2, -1]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn watershed<T: Float>(image: &CpuTensor<T>, markers: &mut CpuTensor<i32>) -> Result<()> {
    let (c, h, w) = image.shape.chw();
    if c != 3 {
        return Err(cv_core::Error::InvalidInput(
            "Watershed requires a 3-channel image".into(),
        ));
    }
    if markers.shape.channels != 1 {
        return Err(cv_core::Error::InvalidInput(
            "Markers must be a 1-channel tensor".into(),
        ));
    }
    if markers.shape.height != h || markers.shape.width != w {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "Image size {}x{} does not match markers size {}x{}",
            w, h, markers.shape.width, markers.shape.height
        )));
    }
    let planes = image.as_slice()?;
    let markers = markers.as_mut_slice()?;
    let value = |i: usize, c: usize| planes[c * w * h + i].to_f64();
    let is_byte = |&v: &T| v.to_f64() == f64::from(v.to_f64() as u8);
    if planes.iter().all(is_byte) {
        let pixels: Vec<[u8; 3]> = (0..w * h)
            .map(|i| [0, 1, 2].map(|c| value(i, c) as u8))
            .collect();
        let difference = |a: usize, b: usize| {
            let (a, b) = (pixels[a], pixels[b]);
            let by_channel = [0, 1, 2].map(|c| a[c].abs_diff(b[c]));
            u64::from(by_channel[0].max(by_channel[1]).max(by_channel[2]))
        };
        flood(markers, w, h, difference, Buckets::new());
    } else {
        // The bits of positive numbers are ordered like the numbers.
        let difference = |a: usize, b: usize| {
            [0, 1, 2]
                .map(|c| (value(a, c) - value(b, c)).abs().to_bits())
                .into_iter()
                .fold(0, u64::max)
        };
        flood(markers, w, h, difference, Heap::default());
    }
    Ok(())
}

/// Pixels waiting for a label. The lowest priority leaves first, and equal
/// ones in the order they came.
trait FloodQueue {
    fn push(&mut self, priority: u64, pixel: usize);
    fn pop(&mut self) -> Option<usize>;
}

/// For priorities below 256: one queue for each.
struct Buckets {
    queues: Vec<VecDeque<usize>>,
    /// The queues below are empty.
    lowest: usize,
}

impl Buckets {
    fn new() -> Self {
        Buckets {
            queues: vec![VecDeque::new(); 256],
            lowest: 0,
        }
    }
}

impl FloodQueue for Buckets {
    fn push(&mut self, priority: u64, pixel: usize) {
        self.queues[priority as usize].push_back(pixel);
        self.lowest = self.lowest.min(priority as usize);
    }

    fn pop(&mut self) -> Option<usize> {
        loop {
            let first = self.queues.get_mut(self.lowest)?.pop_front();
            if first.is_some() {
                return first;
            }
            self.lowest += 1;
        }
    }
}

/// For any priority. The second number counts the pushes.
#[derive(Default)]
struct Heap {
    entries: BinaryHeap<Reverse<(u64, u64, usize)>>,
    pushes: u64,
}

impl FloodQueue for Heap {
    fn push(&mut self, priority: u64, pixel: usize) {
        self.entries.push(Reverse((priority, self.pushes, pixel)));
        self.pushes += 1;
    }

    fn pop(&mut self) -> Option<usize> {
        self.entries.pop().map(|Reverse((_, _, pixel))| pixel)
    }
}

/// Meyer's flooding as in OpenCV 5's `imgproc/src/segmentation.cpp`
/// (Apache-2.0). `difference` compares two pixels, given by their indices.
fn flood(
    markers: &mut [i32],
    w: usize,
    h: usize,
    difference: impl Fn(usize, usize) -> u64,
    mut queue: impl FloodQueue,
) {
    if w < 3 || h < 3 {
        markers.fill(BORDER);
        return;
    }
    markers[..w].fill(BORDER);
    markers[(h - 1) * w..].fill(BORDER);
    for row in markers[w..(h - 1) * w].chunks_mut(w) {
        (row[0], row[w - 1]) = (BORDER, BORDER);
        for v in &mut row[1..w - 1] {
            *v = (*v).max(0);
        }
    }
    // Left, right, above, below.
    let neighbours = |i: usize| [i - 1, i + 1, i - w, i + w];

    for i in (1..h - 1).flat_map(|y| y * w + 1..(y + 1) * w - 1) {
        if markers[i] != 0 {
            continue;
        }
        let nearest = neighbours(i)
            .into_iter()
            .filter(|&n| markers[n] > 0)
            .map(|n| difference(i, n))
            .min();
        if let Some(priority) = nearest {
            queue.push(priority, i);
            markers[i] = QUEUED;
        }
    }
    while let Some(i) = queue.pop() {
        // Only pixels next to a label are queued, and labels stay.
        let mut label = 0;
        for n in neighbours(i) {
            let other = markers[n];
            if other > 0 {
                label = if label == 0 || label == other {
                    other
                } else {
                    BORDER
                };
            }
        }
        markers[i] = label;
        if label == BORDER {
            continue;
        }
        for n in neighbours(i) {
            if markers[n] == 0 {
                queue.push(difference(i, n), n);
                markers[n] = QUEUED;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Flood fill
// ---------------------------------------------------------------------------

/// BFS-based flood fill from a seed point.
///
/// Fills all connected pixels whose value is within
/// `[seed_value - lo_diff, seed_value + up_diff]` with `new_value`.
///
/// # Arguments
/// * `image` - 1-channel (grayscale) tensor, modified in-place.
/// * `seed`  - `(row, col)` starting point.
/// * `new_value` - The value to paint.
/// * `lo_diff` - Lower tolerance relative to the seed pixel value.
/// * `up_diff` - Upper tolerance relative to the seed pixel value.
/// * `connectivity` - `4` or `8`.
///
/// # Returns
/// The number of pixels filled.
pub fn flood_fill<T: Float>(
    image: &mut CpuTensor<T>,
    seed: (u32, u32),
    new_value: T,
    lo_diff: T,
    up_diff: T,
    connectivity: u8,
) -> Result<u32> {
    if image.shape.channels != 1 {
        return Err(cv_core::Error::InvalidInput(
            "Flood fill requires a 1-channel image".into(),
        ));
    }
    if connectivity != 4 && connectivity != 8 {
        return Err(cv_core::Error::InvalidInput(
            "Connectivity must be 4 or 8".into(),
        ));
    }

    let h = image.shape.height;
    let w = image.shape.width;
    let (sr, sc) = (seed.0 as usize, seed.1 as usize);

    if sr >= h || sc >= w {
        return Err(cv_core::Error::InvalidInput(format!(
            "Seed ({}, {}) out of bounds for {}x{} image",
            sr, sc, h, w
        )));
    }

    let data = image.as_mut_slice()?;
    let seed_val = data[sr * w + sc];
    let lo = seed_val - lo_diff;
    let hi = seed_val + up_diff;

    let offsets_4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let offsets_8: [(i32, i32); 8] = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];

    let mut visited = vec![false; h * w];
    let mut queue = VecDeque::new();
    queue.push_back((sr, sc));
    visited[sr * w + sc] = true;
    let mut count = 0u32;

    while let Some((r, c)) = queue.pop_front() {
        let idx = r * w + c;
        let v = data[idx];
        if v >= lo && v <= hi {
            data[idx] = new_value;
            count += 1;

            let neighbors: &[(i32, i32)] = if connectivity == 8 {
                &offsets_8
            } else {
                &offsets_4
            };
            for &(dr, dc) in neighbors {
                let nr = r as i32 + dr;
                let nc = c as i32 + dc;
                if nr >= 0 && nr < h as i32 && nc >= 0 && nc < w as i32 {
                    let nidx = nr as usize * w + nc as usize;
                    if !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back((nr as usize, nc as usize));
                    }
                }
            }
        }
    }

    Ok(count)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::{CpuTensor, TensorShape};

    /// Helper: create a 3-channel CHW image from per-channel flat arrays.
    fn make_color_image(
        h: usize,
        w: usize,
        ch0: &[f32],
        ch1: &[f32],
        ch2: &[f32],
    ) -> CpuTensor<f32> {
        let mut data = Vec::with_capacity(3 * h * w);
        data.extend_from_slice(ch0);
        data.extend_from_slice(ch1);
        data.extend_from_slice(ch2);
        CpuTensor::<f32>::from_vec(data, TensorShape::new(3, h, w)).unwrap()
    }

    // -----------------------------------------------------------------------
    // Watershed tests
    // -----------------------------------------------------------------------

    #[test]
    fn watershed_two_blobs() {
        // 10x10 image with two distinct blobs:
        //   left half  (cols 0..4) = dark  (value 0.0)
        //   right half (cols 6..9) = bright (value 1.0)
        //   middle column 5       = gradient (0.5)
        let h = 10usize;
        let w = 10usize;
        let hw = h * w;

        let mut ch = vec![0.0f32; hw];
        for r in 0..h {
            for c in 0..w {
                ch[r * w + c] = if c <= 4 {
                    0.0
                } else if c >= 6 {
                    1.0
                } else {
                    0.5
                };
            }
        }
        let image = make_color_image(h, w, &ch, &ch, &ch);

        // Markers: label 1 at (5,2), label 2 at (5,8), rest 0
        let mut marker_data = vec![0i32; hw];
        marker_data[5 * w + 2] = 1;
        marker_data[5 * w + 8] = 2;
        let mut markers =
            CpuTensor::<i32>::from_vec(marker_data, TensorShape::new(1, h, w)).unwrap();

        watershed(&image, &mut markers).unwrap();

        let m = markers.as_slice().unwrap();

        // The basins meet on the middle column, and the frame of the image is
        // boundary as well.
        for (i, &v) in m.iter().enumerate() {
            let (r, c) = (i / w, i % w);
            let want = match c {
                _ if r == 0 || r == h - 1 || c == 0 || c == w - 1 => -1,
                0..=4 => 1,
                5 => -1,
                _ => 2,
            };
            assert_eq!(v, want, "row {r} column {c}");
        }
    }

    #[test]
    fn watershed_dimension_mismatch() {
        let image = make_color_image(4, 4, &[0.0; 16], &[0.0; 16], &[0.0; 16]);
        let mut markers =
            CpuTensor::<i32>::from_vec(vec![0i32; 9], TensorShape::new(1, 3, 3)).unwrap();
        assert!(watershed(&image, &mut markers).is_err());
    }

    // -----------------------------------------------------------------------
    // GrabCut tests
    // -----------------------------------------------------------------------

    #[test]
    fn grabcut_init_with_rect_two_colors() {
        // 10x10 image: left half red (1,0,0), right half blue (0,0,1)
        let h = 10usize;
        let w = 10usize;
        let hw = h * w;

        let mut ch_r = vec![0.0f32; hw];
        let ch_g = vec![0.0f32; hw];
        let mut ch_b = vec![0.0f32; hw];
        for r in 0..h {
            for c in 0..w {
                if c < 5 {
                    ch_r[r * w + c] = 1.0;
                } else {
                    ch_b[r * w + c] = 1.0;
                }
            }
        }
        let image = make_color_image(h, w, &ch_r, &ch_g, &ch_b);

        let mut mask = CpuTensor::<u8>::from_vec(vec![0u8; hw], TensorShape::new(1, h, w)).unwrap();

        // Rectangle covers only the left half -> foreground should be left half
        grab_cut(
            &image,
            &mut mask,
            Some((0, 0, 5, 10)),
            5,
            GrabCutMode::InitWithRect,
        )
        .unwrap();

        let m = mask.as_slice().unwrap();
        // Pixels inside rect should mostly be PR_FGD (3) or FGD (1)
        let inside_fg: usize = (0..h)
            .flat_map(|r| (0..5).map(move |c| r * w + c))
            .filter(|&i| m[i] == GC_FGD || m[i] == GC_PR_FGD)
            .count();
        assert!(
            inside_fg > hw / 4,
            "most inside-rect pixels should be foreground, got {}",
            inside_fg
        );

        // Pixels outside rect should remain BGD (0)
        let outside_bg: usize = (0..h)
            .flat_map(|r| (5..w).map(move |c| r * w + c))
            .filter(|&i| m[i] == GC_BGD)
            .count();
        assert!(
            outside_bg > hw / 4,
            "outside-rect pixels should stay background, got {}",
            outside_bg
        );
    }

    #[test]
    fn grabcut_requires_rect_for_init_with_rect() {
        let image = make_color_image(4, 4, &[0.0; 16], &[0.0; 16], &[0.0; 16]);
        let mut mask = CpuTensor::<u8>::from_vec(vec![0u8; 16], TensorShape::new(1, 4, 4)).unwrap();
        let res = grab_cut(&image, &mut mask, None, 1, GrabCutMode::InitWithRect);
        assert!(res.is_err());
    }

    // -----------------------------------------------------------------------
    // Flood fill tests
    // -----------------------------------------------------------------------

    #[test]
    fn flood_fill_uniform_region() {
        // 5x5 image, all zeros except a border of 1.0
        let h = 5usize;
        let w = 5usize;
        let mut data = vec![1.0f32; h * w];
        // Inner 3x3 = 0.0
        for r in 1..4 {
            for c in 1..4 {
                data[r * w + c] = 0.0;
            }
        }
        let mut image = CpuTensor::<f32>::from_vec(data, TensorShape::new(1, h, w)).unwrap();

        let count = flood_fill(&mut image, (2, 2), 0.5, 0.0, 0.0, 4).unwrap();

        // Only the 3x3 inner region (value == 0.0) should be filled
        assert_eq!(count, 9);
        let d = image.as_slice().unwrap();
        // Centre should now be 0.5
        assert!((d[2 * w + 2] - 0.5).abs() < 1e-6);
        // Border should be unchanged
        assert!((d[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn flood_fill_with_tolerance() {
        // 4x4 image with a slight gradient
        let h = 4usize;
        let w = 4usize;
        let data: Vec<f32> = (0..h * w)
            .map(|i| {
                let r = i / w;
                let c = i % w;
                (r + c) as f32 * 0.1 // values from 0.0 to 0.6
            })
            .collect();
        let mut image = CpuTensor::<f32>::from_vec(data, TensorShape::new(1, h, w)).unwrap();

        // Seed at (0,0) value=0.0, tolerance [0.0 - 0.15, 0.0 + 0.15] = [-0.15, 0.15]
        let count = flood_fill(&mut image, (0, 0), 9.0, 0.15, 0.15, 4).unwrap();

        // (0,0)=0.0, (0,1)=0.1, (1,0)=0.1 are within tolerance; (1,1)=0.2 is not reachable via 4-conn from seed through in-range pixels
        // Actually (1,1) = 0.2 > 0.15 so it's blocked. (0,1) and (1,0) are reachable.
        assert!(
            count >= 3,
            "at least seed + 2 neighbours should be filled, got {}",
            count
        );
    }

    #[test]
    fn flood_fill_8_connectivity() {
        // 3x3 image, centre and all 8-connected = 0, but we put a 4-connected
        // barrier; 8-conn should still reach diagonals.
        let h = 3usize;
        let w = 3usize;
        // 0 1 0
        // 1 0 1
        // 0 1 0
        let data = vec![0.0f32, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let mut image = CpuTensor::<f32>::from_vec(data, TensorShape::new(1, h, w)).unwrap();

        // 4-conn from centre: only (1,1) itself
        let mut img4 = image.clone();
        let count4 = flood_fill(&mut img4, (1, 1), 5.0, 0.0, 0.0, 4).unwrap();
        assert_eq!(count4, 1, "4-conn: only centre should be filled");

        // 8-conn from centre: centre + 4 corners
        let count8 = flood_fill(&mut image, (1, 1), 5.0, 0.0, 0.0, 8).unwrap();
        assert_eq!(count8, 5, "8-conn: centre + 4 corners");
    }

    #[test]
    fn flood_fill_out_of_bounds_seed() {
        let mut image =
            CpuTensor::<f32>::from_vec(vec![0.0; 4], TensorShape::new(1, 2, 2)).unwrap();
        assert!(flood_fill(&mut image, (5, 5), 1.0, 0.0, 0.0, 4).is_err());
    }
}
