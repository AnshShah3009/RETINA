//! Feature detection, description and matching in CubeCL.
//!
//! Counterparts of the hand-written WGSL kernels behind the methods of
//! [`crate::context::ComputeContext`] of the same names, with the results of
//! the CPU backend. Images are `[height, width]` `f32` tensors, as in
//! [`crate::gpu_kernels::cubecl_advanced`].

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cv_core::{
    Descriptor, Descriptors, FeatureMatch, HoughCircle, HoughLine, KeyPoint, KeyPointF32, Matches,
};
use rayon::prelude::*;

use crate::context::{
    HoughCirclesParams, StereoMatchMethod, StereoMatchParams, TemplateMatchMethod,
};
use crate::cpu::canny_opencv::{CANNY_TG_SHIFT, canny_tg22, canny_thresholds};
use crate::cpu::hough_gradient::{Candidate, Edges, Plan, STRONG};
use crate::cpu::hough_standard::HoughLayout;
use crate::cpu::template_match::{TemplateTerms, is_normed};
use crate::gpu_kernels::ITEMS_PER_PASS;
use crate::gpu_kernels::cubecl_advanced::AdvancedContext;
use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use crate::gpu_kernels::cubecl_proto as proto;

use proto::{CUBE_DIM, cubes_for, f32_storage, u32_storage};

/// Upload `data` to a new contiguous `u32` tensor.
fn u32_tensor(client: &Client, data: Vec<u32>, shape: Vec<usize>) -> TensorHandle {
    let handle = client.create(cubecl::bytes::Bytes::from_elems(data));
    TensorHandle::new_contiguous(shape, handle, u32_storage())
}

/// The bytes of a packed `u32` tensor, the lowest of a word first.
fn read_bytes(client: &Client, tensor: &TensorHandle) -> crate::Result<Vec<u8>> {
    let mut words = proto::tensor_to_slice_u32(client, tensor)?;
    words.iter_mut().for_each(|w| *w = w.to_le());
    Ok(bytemuck::cast_slice(&words).to_vec())
}

fn expect_elem(tensor: &TensorHandle, elem: ElemType, what: &str) -> crate::Result<()> {
    if tensor.dtype != elem {
        return Err(crate::Error::InvalidInput(format!(
            "{what} must hold {elem:?}, got {:?}",
            tensor.dtype
        )));
    }
    Ok(())
}

// ============================================================================
// Descriptor matching
// ============================================================================

/// Four-component vectors in the shared tile of [`matching::match_kernel`]:
/// 16 KiB, all the workgroup storage WebGPU guarantees.
const MATCH_TILE_VECTORS: usize = 1024;

/// Longest descriptor, in four-component vectors, that is matched through the
/// shared tile: 1 KiB, so that a tile holds at least 16 of them.
const MATCH_MAX_TILED_VECTORS: usize = 64;

/// Index [`matching::match_kernel`] writes for a query without a match.
const NO_MATCH: u32 = u32::MAX;

/// Train descriptors in one shared tile: one per unit, or as many as fit.
const fn match_tile_len(vectors: usize) -> usize {
    let fit = MATCH_TILE_VECTORS / vectors;
    if fit < CUBE_DIM as usize {
        fit
    } else {
        CUBE_DIM as usize
    }
}

mod matching {
    use super::*;

    type Words = Vector<u32, Const<4>>;

    /// Words `4 * v ..` of descriptor `row`, zero past its end.
    #[cube]
    fn load(data: &Tensor<u32>, row: usize, v: usize, #[comptime] words: usize) -> Words {
        let base = row * words + v * 4;
        let mut out = Words::empty();
        #[unroll]
        for i in 0..4 {
            if comptime!(words % 4 == 0) {
                out.insert(i, data[base + i]);
            } else if v * 4 + i < words {
                out.insert(i, data[base + i]);
            } else {
                out.insert(i, 0u32);
            }
        }
        out
    }

    /// Hamming distance, or squared Euclidean distance of the words read as
    /// `f32`, of four words.
    #[cube]
    fn distance(a: Words, b: Words, #[comptime] l2: bool) -> f32 {
        if comptime!(l2) {
            let d =
                Vector::<f32, Const<4>>::reinterpret(a) - Vector::<f32, Const<4>>::reinterpret(b);
            (d * d).vector_sum()
        } else {
            f32::cast_from((a ^ b).count_ones().vector_sum())
        }
    }

    /// Two nearest train descriptors of every query, by brute force, one unit
    /// per query.
    ///
    /// Every unit of a cube scans the same train descriptors, so the cube
    /// stages them in shared memory a tile at a time. Units past the last
    /// query still stage their share and reach every `sync_cube`.
    ///
    /// `output` is `[queries, 3]`: the index of the nearest descriptor, or
    /// [`NO_MATCH`], and the bits of the nearest and second-nearest distance.
    /// The smaller index wins a tie; a NaN distance is never the nearest.
    ///
    /// One launch visits the train descriptors `from..to`, so that no cube runs
    /// for long on a large set. The launches go through the set in order:
    /// `output` carries the result from one to the next.
    #[cube(launch_unchecked)]
    pub fn match_kernel(
        grid: Grid,
        query: &Tensor<u32>,
        train: &Tensor<u32>,
        output: &mut Tensor<u32>,
        num_queries: u32,
        from: u32,
        to: u32,
        infinity: f32,
        #[comptime] words: usize,
        #[comptime] l2: bool,
    ) {
        let vectors = comptime!(words.div_ceil(4));
        let tiled = comptime!(vectors <= MATCH_MAX_TILED_VECTORS);
        let q_idx = grid.unit();
        let live = q_idx < num_queries as usize;

        let mut best = infinity;
        let mut second = infinity;
        let mut index = NO_MATCH.runtime();
        if live && from > 0 {
            index = output[q_idx * 3];
            best = f32::reinterpret(output[q_idx * 3 + 1]);
            second = f32::reinterpret(output[q_idx * 3 + 2]);
        }

        if comptime!(tiled) {
            let mut own = Array::<Words>::new(vectors);
            if live {
                #[unroll]
                for v in 0..vectors {
                    own[v] = load(query, q_idx, v, words);
                }
            }

            let tile_len = comptime!(match_tile_len(vectors) as u32);
            let mut tile =
                Shared::<[Words]>::new_slice(comptime!(match_tile_len(vectors) * vectors));
            let mut first = from;
            while first < to {
                let staged = min(to - first, tile_len);
                let mut i = UNIT_POS;
                while i < staged * comptime!(vectors as u32) {
                    let row = i / comptime!(vectors as u32);
                    let v = i % comptime!(vectors as u32);
                    tile[i as usize] = load(train, (first + row) as usize, v as usize, words);
                    i += CUBE_DIM;
                }
                sync_cube();

                if live {
                    for t in 0..staged {
                        let at = t as usize * vectors;
                        let mut dist = 0.0f32;
                        #[unroll]
                        for v in 0..vectors {
                            dist += distance(own[v], tile[at + v], l2);
                        }
                        if dist < best {
                            second = best;
                            best = dist;
                            index = first + t;
                        } else if dist < second {
                            second = dist;
                        }
                    }
                }
                sync_cube();
                first += tile_len;
            }
        } else if live {
            for t in from..to {
                let mut dist = 0.0f32;
                for v in 0..vectors {
                    dist += distance(
                        load(query, q_idx, v, words),
                        load(train, t as usize, v, words),
                        l2,
                    );
                }
                if dist < best {
                    second = best;
                    best = dist;
                    index = t;
                } else if dist < second {
                    second = dist;
                }
            }
        }

        if live {
            output[q_idx * 3] = index;
            output[q_idx * 3 + 1] = u32::reinterpret(best);
            output[q_idx * 3 + 2] = u32::reinterpret(second);
        }
    }
}

/// Binary descriptors for [`match_descriptors`], from `count` descriptors
/// packed without padding, the layout of the CPU and WGSL backends.
///
/// Returns `[count, words]` `u32`: a descriptor whose length is not a multiple
/// of four bytes (AKAZE has 61) is padded with zeros, which add nothing to a
/// Hamming distance.
pub fn binary_descriptors(
    ctx: &AdvancedContext,
    bytes: &[u8],
    count: usize,
) -> crate::Result<TensorHandle> {
    let size = bytes.len().checked_div(count).unwrap_or(0);
    if size * count != bytes.len() {
        return Err(crate::Error::InvalidInput(format!(
            "{} bytes are not {count} descriptors of one length",
            bytes.len()
        )));
    }
    let mut words = Vec::with_capacity(count * size.div_ceil(4));
    for descriptor in bytes.chunks(size.max(1)) {
        for chunk in descriptor.chunks(4) {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            words.push(u32::from_le_bytes(word));
        }
    }
    Ok(u32_tensor(
        ctx.client(),
        words,
        vec![count, size.div_ceil(4)],
    ))
}

/// The nearest train descriptor of every query under the Hamming distance,
/// with the ratio test of
/// [`crate::context::ComputeContext::match_descriptors`].
///
/// * `query`, `train`: `[count, words]` `u32`, see [`binary_descriptors`]
///
/// A query is left out if its second-best distance is 0, or if its best one is
/// above `ratio_threshold` times the second. A single train descriptor has no
/// second best and passes. The smaller train index wins a tie.
///
/// # Example
///
/// ```
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::gpu_kernels::cubecl_features::{binary_descriptors, match_descriptors};
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&cubecl::Device::Wgpu(Default::default()));
/// let query = binary_descriptors(&ctx, &[0b1111, 0, 0, 0], 1)?;
/// let train = binary_descriptors(&ctx, &[0, 0, 255, 255, 0b0111, 0, 0, 0], 2)?;
///
/// let found = match_descriptors(&ctx, &query, &train, 0.8)?;
/// assert_eq!(found.matches[0].train_idx, 1);
/// assert_eq!(found.matches[0].distance, 1.0);
/// # Ok(())
/// # }
/// ```
pub fn match_descriptors(
    ctx: &AdvancedContext,
    query: &TensorHandle,
    train: &TensorHandle,
    ratio_threshold: f32,
) -> crate::Result<Matches> {
    launch_match(ctx, query, train, ratio_threshold, false)
}

/// [`match_descriptors`] for `f32` descriptors under the Euclidean distance,
/// `cv2.NORM_L2`.
///
/// * `query`, `train`: `[count, dimensions]` `f32`
///
/// Descriptors with a NaN match nothing.
pub fn match_descriptors_l2(
    ctx: &AdvancedContext,
    query: &TensorHandle,
    train: &TensorHandle,
    ratio_threshold: f32,
) -> crate::Result<Matches> {
    launch_match(ctx, query, train, ratio_threshold, true)
}

fn launch_match(
    ctx: &AdvancedContext,
    query: &TensorHandle,
    train: &TensorHandle,
    ratio_threshold: f32,
    l2: bool,
) -> crate::Result<Matches> {
    let client = ctx.client();
    let elem = if l2 { f32_storage() } else { u32_storage() };
    for (what, set) in [("query", query), ("train", train)] {
        expect_elem(set, elem, what)?;
        if set.shape().len() != 2 {
            return Err(crate::Error::InvalidInput(format!(
                "{what} descriptors must be [count, length], got {:?}",
                set.shape()
            )));
        }
    }
    let none = Matches {
        matches: Vec::new(),
        mask: None,
    };
    // Before the lengths, as on the CPU: an empty set may have any.
    if query.shape().contains(&0) || train.shape().contains(&0) {
        return Ok(none);
    }
    let (num_queries, words) = (query.shape()[0], query.shape()[1]);
    let num_train = train.shape()[0];
    if train.shape()[1] != words {
        return Err(crate::Error::InvalidInput(format!(
            "query descriptors have length {words} and train descriptors {}",
            train.shape()[1]
        )));
    }
    for count in [num_queries, num_train] {
        if count > i32::MAX as usize {
            return Err(crate::Error::InvalidInput(format!(
                "{count} descriptors are too many"
            )));
        }
    }

    let output = proto::empty(client, vec![num_queries, 3], u32_storage());
    let query = proto::packed(client, query);
    let train = proto::packed(client, train);
    // Whole tiles, as long as the descriptors go through one.
    let vectors = words.div_ceil(4);
    let tile = if vectors <= MATCH_MAX_TILED_VECTORS {
        match_tile_len(vectors)
    } else {
        1
    };
    let pass = (ITEMS_PER_PASS as usize / (vectors * tile)).max(1) * tile;
    for from in (0..num_train).step_by(pass) {
        let to = num_train.min(from + pass);
        launch::run(
            client,
            Kernel::new("matching::match_kernel").variant(((words as u64) << 1) | u64::from(l2)),
            to - from,
            cubes_for(num_queries),
            |cubes, grid| unsafe {
                matching::match_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(CUBE_DIM),
                    grid,
                    query.clone().into_arg(),
                    train.clone().into_arg(),
                    output.clone().into_arg(),
                    num_queries as u32,
                    from as u32,
                    to as u32,
                    f32::INFINITY,
                    words,
                    l2,
                )
            },
        );
    }

    let found = proto::tensor_to_slice_u32(client, &output)?;
    let distance = |bits: u32| {
        let d = f32::from_bits(bits);
        if l2 { d.sqrt() } else { d }
    };
    let matches = found
        .chunks_exact(3)
        .enumerate()
        .filter(|(_, row)| row[0] != NO_MATCH)
        .filter_map(|(q, row)| {
            let (best, second) = (distance(row[1]), distance(row[2]));
            let keep = second != 0.0 && (num_train == 1 || best <= ratio_threshold * second);
            keep.then(|| FeatureMatch::new(q as i32, row[0] as i32, best))
        })
        .collect();
    Ok(Matches { matches, ..none })
}

// ============================================================================
// Image helpers
// ============================================================================

/// Units per cube of the kernels that work on square tiles, the most WebGPU
/// guarantees.
const TILE_UNITS: usize = 256;

/// Edge of a cube of the kernels with one unit per pixel, [`TILE_UNITS`] in all.
const PIXEL_EDGE: usize = 16;

/// Cubes of `tile x tile` output pixels covering an `h x w` image.
fn image_cubes(h: usize, w: usize, tile: usize) -> CubeCount {
    CubeCount::new_2d(w.div_ceil(tile) as u32, h.div_ceil(tile) as u32)
}

/// `(channels, height, width)` of a `[height, width]` or planar
/// `[channels, height, width]` `f32` image, which may be empty.
fn expect_planes(tensor: &TensorHandle, what: &str) -> crate::Result<(usize, usize, usize)> {
    expect_elem(tensor, f32_storage(), what)?;
    let (c, h, w) = match tensor.shape()[..] {
        [h, w] => (1, h, w),
        [c, h, w] => (c, h, w),
        _ => {
            return Err(crate::Error::InvalidInput(format!(
                "{what} must be [height, width] or [channels, height, width], got {:?}",
                tensor.shape()
            )));
        }
    };
    // The kernels index with i32.
    let most = i32::MAX as usize;
    if c.saturating_mul(h).saturating_mul(w) > most || h.max(w) > most / 2 {
        return Err(crate::Error::InvalidInput(format!(
            "{what} is too large: {:?}",
            tensor.shape()
        )));
    }
    Ok((c, h, w))
}

/// `(height, width)` of a `[height, width]` or `[1, height, width]` `f32`
/// image, which may be empty.
fn expect_gray(tensor: &TensorHandle, what: &str) -> crate::Result<(usize, usize)> {
    match expect_planes(tensor, what)? {
        (1, h, w) => Ok((h, w)),
        _ => Err(crate::Error::InvalidInput(format!(
            "{what} must be a single-channel [height, width] image, got {:?}",
            tensor.shape()
        ))),
    }
}

mod pixels {
    use super::*;

    /// BORDER_REPLICATE.
    #[cube]
    pub fn replicate(p: i32, n: i32) -> i32 {
        clamp(p, 0, n - 1)
    }

    /// The 8-bit value of a pixel: rounded half to even and saturated to
    /// 0..=255, NaN to 0, as `cpu::canny_opencv::quantize_u8`.
    #[cube]
    pub fn quantize_u8(v: f32) -> i32 {
        // The bounds are tested first, so that no infinity, NaN or value out
        // of range of an integer reaches the conversion.
        let mut out = 0i32;
        if v >= 255.0 {
            out = 255;
        } else if v > 0.0 {
            out = v.round() as i32;
        }
        out
    }
}

// ============================================================================
// FAST-9 corners
// ============================================================================

/// Output edge of one cube of [`fast::fast_nms_kernel`].
const FAST_TILE: usize = 32;

/// Radius of the FAST ring.
const FAST_RADIUS: usize = 3;

/// `(dx, dy)` of the 16 pixels of the FAST ring, clockwise from the top, the
/// order in which the CPU backend adds them up.
const FAST_RING: [(i32, i32); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// Index of ring pixel `i` in a row-major tile of `edge` columns, counted from
/// the top left of the ring's bounding box.
const fn ring_offset(i: usize, edge: usize) -> usize {
    let radius = FAST_RADIUS as i32;
    let (dx, dy) = FAST_RING[i];
    (dy + radius) as usize * edge + (dx + radius) as usize
}

/// Most keypoints [`extract_keypoints`] returns before reporting an error, as
/// on the WGSL side.
const MAX_KEYPOINTS: usize = 1_000_000;

/// Keypoints [`extract_keypoints`] reads back together with their count.
const FIRST_KEYPOINTS: usize = 16384;

/// Pixels one cube of [`fast::compact_kernel`] looks at.
const COMPACT_BLOCK: usize = 1024;

mod fast {
    use super::*;

    /// Whether the 16-bit ring `mask` has nine set bits in a row, going round.
    #[cube]
    fn nine_in_a_row(mask: u32) -> bool {
        let ring = mask | (mask << 16u32);
        // Runs of 2, 4 and 8, then of 9 that start in the first turn.
        let two = ring & (ring >> 1u32);
        let four = two & (two >> 2u32);
        let eight = four & (four >> 4u32);
        (eight & (ring >> 8u32) & 0xffffu32) != 0u32
    }

    /// FAST-9 score of a pixel of value `p`: the mean absolute difference to
    /// its `ring`, 0 if it is no corner.
    #[cube]
    fn score(p: f32, ring: &Array<f32>, threshold: f32) -> f32 {
        let high = p + threshold;
        let low = p - threshold;
        let mut brighter = 0u32;
        let mut darker = 0u32;
        let mut sum = 0.0f32;
        #[unroll]
        for i in 0..16usize {
            let v = ring[i];
            // Two independent tests: with a negative threshold a value can be
            // both.
            brighter |= select(v > high, comptime!(1u32 << i), 0u32);
            darker |= select(v < low, comptime!(1u32 << i), 0u32);
            // The order of the CPU's sum, which has no products to contract:
            // the result is the same to the bit.
            sum += select(v > p, v - p, p - v);
        }
        let corner = nine_in_a_row(brighter) || nine_in_a_row(darker);
        select(corner, sum / 16.0f32, 0.0f32)
    }

    /// Whether the whole ring of a pixel is inside the image, which a corner
    /// needs.
    #[cube]
    fn has_ring(x: i32, y: i32, width: i32, height: i32) -> bool {
        let radius = comptime!(FAST_RADIUS as i32);
        x >= radius && x < width - radius && y >= radius && y < height - radius
    }

    /// FAST-9 scores, one unit per pixel.
    #[cube(launch_unchecked)]
    pub fn fast_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        threshold: f32,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let at = y * width + x;
        let mut s = 0.0f32;
        if has_ring(x, y, width, height) {
            let mut ring = Array::<f32>::new(16usize);
            #[unroll]
            for i in 0..16usize {
                let (dx, dy) = comptime!(FAST_RING[i]);
                ring[i] = input[(at + dy * width + dx) as usize];
            }
            s = score(input[at as usize], &ring, threshold);
        }
        output[at as usize] = s;
    }

    /// FAST-9 scores with 3x3 suppression, a tile per cube.
    ///
    /// The cube stages its tile and the rings around it, then the scores of
    /// the tile and a border of one pixel, so that one launch does the work of
    /// two.
    #[cube(launch_unchecked)]
    pub fn fast_nms_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        threshold: f32,
    ) {
        let radius = comptime!(FAST_RADIUS as i32);
        let scored = comptime!(FAST_TILE + 2);
        let edge = comptime!(scored + 2 * FAST_RADIUS);

        // The first scored pixel, one up and left of the tile.
        let ox = (grid.cube_x() * comptime!(FAST_TILE as u32)) as i32 - 1;
        let oy = (grid.cube_y() * comptime!(FAST_TILE as u32)) as i32 - 1;

        let mut tile = Shared::<[f32]>::new_slice(comptime!(edge * edge));
        let mut i = UNIT_POS as usize;
        while i < comptime!(edge * edge) {
            let sx = pixels::replicate(ox - radius + (i % edge) as i32, width);
            let sy = pixels::replicate(oy - radius + (i / edge) as i32, height);
            tile[i] = input[(sy * width + sx) as usize];
            i += TILE_UNITS;
        }
        sync_cube();

        let mut scores = Shared::<[f32]>::new_slice(comptime!(scored * scored));
        let mut i = UNIT_POS as usize;
        while i < comptime!(scored * scored) {
            let x = i % scored;
            let y = i / scored;
            let mut s = 0.0f32;
            if has_ring(ox + x as i32, oy + y as i32, width, height) {
                let at = y * edge + x;
                let mut ring = Array::<f32>::new(16usize);
                #[unroll]
                for k in 0..16usize {
                    ring[k] = tile[at + comptime!(ring_offset(k, edge))];
                }
                let centre = tile[at + comptime!(FAST_RADIUS * (edge + 1))];
                s = score(centre, &ring, threshold);
            }
            scores[i] = s;
            i += TILE_UNITS;
        }
        sync_cube();

        let mut i = UNIT_POS as usize;
        while i < comptime!(FAST_TILE * FAST_TILE) {
            let x = ox + 1 + (i % FAST_TILE) as i32;
            let y = oy + 1 + (i / FAST_TILE) as i32;
            if x < width && y < height {
                let first = (i / FAST_TILE) * scored + i % FAST_TILE;
                let s = scores[first + comptime!(scored + 1)];
                let mut beaten = false;
                #[unroll]
                for k in 0..9usize {
                    if comptime!(k != 4) {
                        let other = scores[first + comptime!(k / 3 * scored + k % 3)];
                        // Of equal scores the last in row-major order stays.
                        if comptime!(k > 4) {
                            beaten = beaten || other >= s;
                        } else {
                            beaten = beaten || other > s;
                        }
                    }
                }
                output[(y * width + x) as usize] = select(beaten, 0.0f32, s);
            }
            i += TILE_UNITS;
        }
    }

    /// Collect `(index, score)` of every positive pixel in `points`.
    ///
    /// A cube takes the next [`COMPACT_BLOCK`] pixels, claims a run of
    /// `points` with one atomic addition to `count[0]` and fills it in
    /// row-major order. `runs`, `[cubes, 2]`, holds the start and the length
    /// of the run of every cube: the runs themselves come in any order.
    #[cube(launch_unchecked)]
    pub fn compact_kernel(
        grid: Grid,
        scores: &Tensor<f32>,
        count: &mut Tensor<Atomic<u32>>,
        runs: &mut Tensor<u32>,
        points: &mut Tensor<u32>,
        num_pixels: usize,
        capacity: u32,
    ) {
        let each = comptime!(COMPACT_BLOCK / CUBE_DIM as usize);
        let from = grid.unit() * each;
        let mut mine = 0u32;
        for i in from..min(from + each, num_pixels) {
            if scores[i] > 0.0f32 {
                mine += 1u32;
            }
        }
        let mut found = Shared::<[u32]>::new_slice(comptime!(CUBE_DIM as usize));
        found[UNIT_POS as usize] = mine;
        sync_cube();

        let mut before = 0u32;
        for u in 0..UNIT_POS as usize {
            before += found[u];
        }
        let mut start = Shared::<[u32]>::new_slice(1usize);
        if UNIT_POS == comptime!(CUBE_DIM - 1) {
            let total = before + mine;
            let mut run = 0u32;
            if total > 0u32 {
                run = count[0].fetch_add(total);
            }
            start[0] = run;
            if grid.cube() * COMPACT_BLOCK < num_pixels {
                runs[grid.cube() * 2] = run;
                runs[grid.cube() * 2 + 1] = total;
            }
        }
        sync_cube();

        if mine > 0u32 {
            let mut slot = start[0] + before;
            for i in from..min(from + each, num_pixels) {
                let score = scores[i];
                if score > 0.0f32 {
                    if slot < capacity {
                        points[slot as usize * 2] = i as u32;
                        points[slot as usize * 2 + 1] = u32::reinterpret(score);
                    }
                    slot += 1u32;
                }
            }
        }
    }
}

/// FAST-9 corner scores with an optional 3x3 non-maximum suppression, as
/// [`crate::context::ComputeContext::fast_detect`] on the CPU backend.
///
/// * `input`: `[height, width]`
/// * `threshold` is in the image's own units
///
/// The score of a corner is the mean absolute difference to the 16 pixels of
/// the ring; everything else, a border of three pixels included, is 0. Of
/// equal neighbouring scores the last in row-major order stays.
///
/// # Example
///
/// ```
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::gpu_kernels::cubecl_features::{extract_keypoints, fast_detect};
/// use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&cubecl::Device::Wgpu(Default::default()));
/// // A bright square from (8, 8) on: its corner is one.
/// let square = |i: usize| if i % 20 >= 8 && i / 20 >= 8 { 200.0 } else { 0.0 };
/// let pixels: Vec<f32> = (0..400).map(square).collect();
/// let image = tensor_from_slice(ctx.client(), &pixels, vec![20, 20])?;
///
/// let scores = fast_detect(&ctx, &image, 20.0, true)?;
/// let corners = extract_keypoints(&ctx, &scores)?;
/// assert_eq!(corners.len(), 1);
/// assert_eq!((corners[0].x, corners[0].y), (8.0, 8.0));
/// # Ok(())
/// # }
/// ```
pub fn fast_detect(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    threshold: f32,
    nonmax_suppression: bool,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_gray(input, "fast_detect input")?;
    let output = proto::empty(client, input.shape().clone(), f32_storage());
    if h * w == 0 {
        return Ok(output);
    }
    let input = proto::packed(client, input);
    if nonmax_suppression {
        launch::run(
            client,
            Kernel::new("fast::fast_nms_kernel"),
            1,
            image_cubes(h, w, FAST_TILE),
            |cubes, grid| unsafe {
                fast::fast_nms_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(TILE_UNITS as u32),
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    threshold,
                )
            },
        );
    } else {
        launch::run(
            client,
            Kernel::new("fast::fast_kernel"),
            1,
            image_cubes(h, w, PIXEL_EDGE),
            |cubes, grid| unsafe {
                fast::fast_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_2d(PIXEL_EDGE as u32, PIXEL_EDGE as u32),
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    threshold,
                )
            },
        );
    }
    Ok(output)
}

/// Launch [`fast::compact_kernel`] over the positive pixels of `map`, which is
/// not empty. Returns its `count`, `runs` and `points`.
fn launch_compact(
    client: &Client,
    map: &TensorHandle,
    num_pixels: usize,
    capacity: usize,
) -> (TensorHandle, TensorHandle, TensorHandle) {
    let blocks = num_pixels.div_ceil(COMPACT_BLOCK);
    let count = u32_tensor(client, vec![0], vec![1]);
    let runs = proto::empty(client, vec![blocks, 2], u32_storage());
    let points = proto::empty(client, vec![capacity, 2], u32_storage());
    let map = proto::packed(client, map);
    launch::run(
        client,
        Kernel::new("fast::compact_kernel"),
        1,
        cube_per_item(blocks),
        |cubes, grid| unsafe {
            fast::compact_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                map.clone().into_arg(),
                count.clone().into_arg(),
                runs.clone().into_arg(),
                points.clone().into_arg(),
                num_pixels,
                capacity as u32,
            )
        },
    );
    (count, runs, points)
}

/// Keypoints of a score map from [`fast_detect`]: one per pixel with a score
/// above zero, in row-major order, as the WGSL side's `extract_keypoints`.
///
/// More than a million keypoints are an error.
pub fn extract_keypoints(
    ctx: &AdvancedContext,
    score_map: &TensorHandle,
) -> crate::Result<Vec<KeyPointF32>> {
    let client = ctx.client();
    let (h, w) = expect_gray(score_map, "score map")?;
    let num_pixels = h * w;
    if num_pixels == 0 {
        return Ok(Vec::new());
    }
    let capacity = num_pixels.min(MAX_KEYPOINTS);
    let blocks = num_pixels.div_ceil(COMPACT_BLOCK);
    let (count, runs, points) = launch_compact(client, score_map, num_pixels, capacity);

    // Usually one read brings everything back. More keypoints need another.
    let read = |handles| {
        client
            .read(handles)
            .map_err(|e| crate::Error::RuntimeError(format!("cubecl readback failed: {e:?}")))
    };
    let prefix = |len: usize| {
        let rest = (capacity - len) * std::mem::size_of::<[u32; 2]>();
        points.handle.clone().offset_end(rest as u64)
    };
    let ahead = capacity.min(FIRST_KEYPOINTS);
    let mut bytes = read(vec![count.handle, runs.handle, prefix(ahead)])?;
    let found = bytemuck::pod_read_unaligned::<u32>(&bytes[0][..4]) as usize;
    if found > MAX_KEYPOINTS {
        return Err(crate::Error::InvalidInput(format!(
            "Too many keypoints detected: {found}"
        )));
    }
    if found > ahead {
        bytes[2] = read(vec![prefix(found)])?.swap_remove(0);
    }
    let runs: Vec<[u32; 2]> = bytemuck::pod_collect_to_vec(&bytes[1][..blocks * 8]);
    let points: Vec<[u32; 2]> = bytemuck::pod_collect_to_vec(&bytes[2][..found * 8]);

    let mut keypoints = Vec::with_capacity(found);
    for [start, len] in runs {
        let run = &points[start as usize..][..len as usize];
        keypoints.extend(run.iter().map(|&[i, score]| KeyPointF32 {
            x: (i % w as u32) as f32,
            y: (i / w as u32) as f32,
            size: 7.0,
            angle: -1.0,
            response: f32::from_bits(score),
            octave: 0,
            class_id: 0,
            padding: 0,
        }));
    }
    Ok(keypoints)
}

// ============================================================================
// ORB: intensity-centroid orientation and rotated BRIEF
// ============================================================================

/// Units per cube of the ORB kernels. A cube works on one keypoint.
const ORB_UNITS: usize = 64;

/// Largest patch radius of [`orb_orientations`]: its moments, at most about
/// `255 * 4 / 3 * r^3`, are below 2^31.
const ORB_MAX_RADIUS: usize = 180;

/// Most test pairs of [`orb_descriptors`]: with it, shared memory holds a bit
/// per pair and two products per distinct coordinate, at most 4 per pair.
const BRIEF_MAX_PAIRS: usize = 256;

/// Fewest keypoints per thread worth handing to another one, for the few dozen
/// nanoseconds of `f64` trigonometry each takes on the host.
const PAR_KEYPOINTS: usize = 1000;

mod orb {
    use super::*;

    /// Intensity moments `(m10, m01)` about every keypoint over the patch
    /// whose pixel offsets are `taps`, `[count, 2]`. Pixels outside the image
    /// count as 0.
    ///
    /// The sums are integers, so the order of the additions does not matter.
    #[cube(launch_unchecked)]
    pub fn moments_kernel(
        grid: Grid,
        image: &Tensor<f32>,
        centres: &Tensor<i32>,
        taps: &Tensor<i32>,
        output: &mut Tensor<i32>,
        width: i32,
        height: i32,
        num_keypoints: usize,
        num_taps: usize,
    ) {
        let kp = grid.cube();
        let mut m10 = 0i32;
        let mut m01 = 0i32;
        if kp < num_keypoints {
            let cx = centres[kp * 2];
            let cy = centres[kp * 2 + 1];
            let mut t = UNIT_POS as usize;
            while t < num_taps {
                let dx = taps[t * 2];
                let dy = taps[t * 2 + 1];
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && x < width && y >= 0 && y < height {
                    let v = pixels::quantize_u8(image[(y * width + x) as usize]);
                    m10 += dx * v;
                    m01 += dy * v;
                }
                t += ORB_UNITS;
            }
        }

        let mut sums = Shared::<[i32]>::new_slice(comptime!(2 * ORB_UNITS));
        sums[UNIT_POS as usize * 2] = m10;
        sums[UNIT_POS as usize * 2 + 1] = m01;
        sync_cube();
        if UNIT_POS == 0 && kp < num_keypoints {
            let mut sx = 0i32;
            let mut sy = 0i32;
            for u in 0..ORB_UNITS {
                sx += sums[u * 2];
                sy += sums[u * 2 + 1];
            }
            output[kp * 2] = sx;
            output[kp * 2 + 1] = sy;
        }
    }

    /// `f32::round`, half away from zero.
    #[cube]
    fn round_away(v: f32) -> i32 {
        let a = v.abs();
        let whole = a.floor();
        // The difference is exact, where `floor(a + 0.5)` is not.
        let n = select(a - whole >= 0.5f32, whole + 1.0f32, whole) as i32;
        select(v < 0.0f32, -n, n)
    }

    /// Rotated BRIEF, one keypoint per cube, `words` words of 32 bits each.
    ///
    /// A test pair is two points `(x, y)`, held in `pairs` as
    /// `x index | y index << 16` into the distinct `coordinates`.
    ///
    /// The CPU rounds `cos * x`, `sin * y` and their difference one after the
    /// other. A GPU compiler may contract the three into one fused operation,
    /// which lands on the other side of a half now and then and samples the
    /// next pixel. So the products go through shared memory and a barrier
    /// first, where nothing can be fused.
    #[cube(launch_unchecked)]
    pub fn brief_kernel(
        grid: Grid,
        image: &Tensor<f32>,
        centres: &Tensor<i32>,
        rotations: &Tensor<f32>,
        coordinates: &Tensor<f32>,
        pairs: &Tensor<u32>,
        output: &mut Tensor<u32>,
        width: i32,
        height: i32,
        num_keypoints: usize,
        #[comptime] num_coordinates: usize,
        #[comptime] num_pairs: usize,
    ) {
        let kp = grid.cube();
        let live = kp < num_keypoints;
        let words = comptime!(num_pairs.div_ceil(32));

        let mut turned = Shared::<[f32]>::new_slice(comptime!(2 * num_coordinates));
        let mut bits = Shared::<[u32]>::new_slice(num_pairs);
        if live {
            let cos = rotations[kp * 2];
            let sin = rotations[kp * 2 + 1];
            let mut i = UNIT_POS as usize;
            while i < num_coordinates {
                turned[i * 2] = cos * coordinates[i];
                turned[i * 2 + 1] = sin * coordinates[i];
                i += ORB_UNITS;
            }
        }
        sync_cube();

        if live {
            let cx = centres[kp * 2];
            let cy = centres[kp * 2 + 1];
            let mut i = UNIT_POS as usize;
            while i < num_pairs {
                let mut inside = true;
                let mut values = Array::<f32>::new(2usize);
                #[unroll]
                for p in 0..2usize {
                    let point = pairs[i * 2 + p];
                    let xi = (point & 0xffffu32) as usize * 2;
                    let yi = (point >> 16u32) as usize * 2;
                    let x = cx + round_away(turned[xi] - turned[yi + 1]);
                    let y = cy + round_away(turned[xi + 1] + turned[yi]);
                    values[p] = 0.0f32;
                    if x >= 0 && x < width && y >= 0 && y < height {
                        values[p] = image[(y * width + x) as usize];
                    } else {
                        inside = false;
                    }
                }
                let bit = inside && values[0] < values[1];
                bits[i] = select(bit, 1u32, 0u32) << (i as u32 % 32u32);
                i += ORB_UNITS;
            }
        }
        sync_cube();

        let word = UNIT_POS as usize;
        if live && word < words {
            let mut packed = 0u32;
            for i in word * 32..min(word * 32 + 32, num_pairs) {
                packed |= bits[i];
            }
            output[kp * words + word] = packed;
        }
    }
}

/// Half-width of ORB's circular patch on rows `0..=radius` away from the
/// keypoint, OpenCV's `umax` table: `round(sqrt(r^2 - dy^2))` up to 45 degrees
/// and the mirror image of that beyond, so that the patch is symmetric in `x`
/// and `y`.
fn patch_half_widths(radius: usize) -> Vec<usize> {
    let diagonal = radius as f64 * std::f64::consts::FRAC_1_SQRT_2;
    let mut widths: Vec<usize> = (0..=radius)
        .map(|dy| {
            ((radius * radius - dy * dy) as f64)
                .sqrt()
                .round_ties_even() as usize
        })
        .collect();
    let mut mirrored = 0;
    for dy in (diagonal.ceil() as usize..=radius).rev() {
        while mirrored < radius && widths[mirrored] == widths[mirrored + 1] {
            mirrored += 1;
        }
        widths[dy] = mirrored;
        mirrored += 1;
    }
    widths
}

/// The pixels the keypoints sit on, `[count, 2]`. Far outside any image the
/// coordinate is cut off, so that adding a patch offset does not overflow.
fn keypoint_centres(client: &Client, centres: &[(i32, i32)]) -> TensorHandle {
    let far = 1 << 30;
    let flat: Vec<u32> = centres
        .iter()
        .flat_map(|&(x, y)| [x, y].map(|c| c.clamp(-far, far) as u32))
        .collect();
    let handle = client.create(cubecl::bytes::Bytes::from_elems(flat));
    let i32_storage = ElemType::Int(cubecl::ir::IntKind::I32);
    TensorHandle::new_contiguous(vec![centres.len(), 2], handle, i32_storage)
}

/// Orientation of every keypoint by ORB's intensity centroid, in degrees,
/// exactly as `Orb::compute_orientations` of `cv-features` finds it on the
/// CPU.
///
/// * `image`: `[height, width]`, read as 8-bit values: rounded and saturated
/// * `keypoints` are in pixels of `image`, that is of the pyramid level the
///   keypoint was found on; a fraction is cut off
/// * `patch_size`: diameter of the circular patch, 31 in ORB, up to 361
pub fn orb_orientations(
    ctx: &AdvancedContext,
    image: &TensorHandle,
    keypoints: &[KeyPoint],
    patch_size: usize,
) -> crate::Result<Vec<f64>> {
    let client = ctx.client();
    let (h, w) = expect_gray(image, "orb_orientations image")?;
    let radius = patch_size / 2;
    if radius > ORB_MAX_RADIUS {
        return Err(crate::Error::NotSupported(format!(
            "orb_orientations takes patches up to {}, got {patch_size}",
            2 * ORB_MAX_RADIUS + 1
        )));
    }
    if keypoints.is_empty() {
        return Ok(Vec::new());
    }
    // No pixel, no moment: the angle of a patch of zeros.
    if h * w == 0 {
        return Ok(vec![0.0; keypoints.len()]);
    }

    let centres: Vec<(i32, i32)> = keypoints
        .iter()
        .map(|kp| (kp.x as i32, kp.y as i32))
        .collect();
    let mut taps = Vec::new();
    for (dy, half) in patch_half_widths(radius).into_iter().enumerate() {
        let (dy, half) = (dy as i32, half as i32);
        for dx in -half..=half {
            taps.push((dx, dy));
            if dy > 0 {
                taps.push((dx, -dy));
            }
        }
    }
    let centres = keypoint_centres(client, &centres);
    let num_taps = taps.len();
    let taps = keypoint_centres(client, &taps);
    let image = proto::packed(client, image);
    let output = proto::empty(client, vec![keypoints.len(), 2], u32_storage());
    launch::run(
        client,
        Kernel::new("orb::moments_kernel"),
        num_taps,
        cube_per_item(keypoints.len()),
        |cubes, grid| unsafe {
            orb::moments_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(ORB_UNITS as u32),
                grid,
                image.clone().into_arg(),
                centres.clone().into_arg(),
                taps.clone().into_arg(),
                output.clone().into_arg(),
                w as i32,
                h as i32,
                keypoints.len(),
                num_taps,
            )
        },
    );
    Ok(proto::tensor_to_slice_u32(client, &output)?
        .as_chunks::<2>()
        .0
        .par_iter()
        .with_min_len(PAR_KEYPOINTS)
        .map(|&[m10, m01]| (m01 as i32 as f64).atan2(m10 as i32 as f64).to_degrees())
        .collect())
}

/// ORB's rotated BRIEF descriptors, exactly as `Orb::extract` of `cv-features`
/// computes them on one pyramid level on the CPU, which is OpenCV's rule.
///
/// * `image`: `[height, width]`, the pyramid level after ORB's 7x7 blur with
///   sigma 2
/// * `keypoints` are in pixels of `image`, a fraction is cut off; the angles
///   are in degrees
/// * `pattern`: up to 256 test pairs `[x1, y1, x2, y2]` relative to the
///   keypoint; bit `i` of a descriptor, counted from the lowest bit of the
///   first byte, is set if the first pixel of pair `i` is darker
/// * `patch_size`: a keypoint closer to the border than half of it has no
///   descriptor and is left out
///
/// Each descriptor carries its keypoint, unchanged.
pub fn orb_descriptors(
    ctx: &AdvancedContext,
    image: &TensorHandle,
    keypoints: &[KeyPoint],
    pattern: &[[f32; 4]],
    patch_size: usize,
) -> crate::Result<Descriptors> {
    let client = ctx.client();
    let (h, w) = expect_gray(image, "orb_descriptors image")?;
    if pattern.is_empty() || pattern.len() > BRIEF_MAX_PAIRS {
        return Err(crate::Error::InvalidInput(format!(
            "orb_descriptors takes 1 to {BRIEF_MAX_PAIRS} test pairs, got {}",
            pattern.len()
        )));
    }
    if pattern
        .as_flattened()
        .iter()
        .any(|c| c.abs() > 1e6 || c.is_nan())
    {
        return Err(crate::Error::InvalidInput(
            "orb_descriptors: a test pair is not near the keypoint".into(),
        ));
    }

    let half = (patch_size / 2) as i64;
    let kept: Vec<(KeyPoint, (i32, i32))> = keypoints
        .iter()
        .map(|kp| (*kp, (kp.x as i32, kp.y as i32)))
        .filter(|&(_, (x, y))| {
            half >= 2
                && (half..w as i64 - half).contains(&(x as i64))
                && (half..h as i64 - half).contains(&(y as i64))
        })
        .collect();
    if kept.is_empty() {
        return Ok(Descriptors::new());
    }

    let mut coordinates: Vec<f32> = pattern.as_flattened().to_vec();
    coordinates.sort_unstable_by(f32::total_cmp);
    coordinates.dedup_by_key(|c| c.to_bits());
    let place = |c: f32| {
        coordinates
            .binary_search_by(|p| p.total_cmp(&c))
            .expect("every coordinate is in the list") as u32
    };
    let pairs: Vec<u32> = pattern
        .iter()
        .flat_map(|&[x1, y1, x2, y2]| [(x1, y1), (x2, y2)])
        .map(|(x, y)| place(x) | (place(y) << 16))
        .collect();
    let rotations: Vec<[f32; 2]> = kept
        .par_iter()
        .with_min_len(PAR_KEYPOINTS)
        .map(|(kp, _)| {
            let angle = kp.angle.to_radians();
            [angle.cos() as f32, angle.sin() as f32]
        })
        .collect();
    let centres: Vec<(i32, i32)> = kept.iter().map(|&(_, centre)| centre).collect();

    let words = pattern.len().div_ceil(32);
    let output = proto::empty(client, vec![kept.len(), words], u32_storage());
    let image = proto::packed(client, image);
    let centres = keypoint_centres(client, &centres);
    let rotations =
        proto::tensor_from_slice(client, rotations.as_flattened(), vec![kept.len(), 2])?;
    let num_coordinates = coordinates.len();
    let coordinates = proto::tensor_from_slice(client, &coordinates, vec![num_coordinates])?;
    let pairs = u32_tensor(client, pairs, vec![pattern.len(), 2]);
    launch::run(
        client,
        Kernel::new("orb::brief_kernel")
            .variant(((num_coordinates as u64) << 32) | pattern.len() as u64),
        1,
        cube_per_item(kept.len()),
        |cubes, grid| unsafe {
            orb::brief_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(ORB_UNITS as u32),
                grid,
                image.clone().into_arg(),
                centres.clone().into_arg(),
                rotations.clone().into_arg(),
                coordinates.clone().into_arg(),
                pairs.clone().into_arg(),
                output.clone().into_arg(),
                w as i32,
                h as i32,
                kept.len(),
                num_coordinates,
                pattern.len(),
            )
        },
    );
    let descriptors = read_bytes(client, &output)?
        .chunks_exact(4 * words)
        .zip(&kept)
        .map(|(bytes, (kp, _))| Descriptor::new(bytes[..pattern.len().div_ceil(8)].to_vec(), *kp))
        .collect();
    Ok(Descriptors { descriptors })
}

/// One cube per item, for kernels indexed by `CUBE_POS`; see
/// [`proto::cubes_for`] for the second dimension.
fn cube_per_item(n: usize) -> CubeCount {
    cubes_for(n * CUBE_DIM as usize)
}

// ============================================================================
// Non-maximum suppression
// ============================================================================

/// `f32`s that describe a box in [`suppression::overlap_kernel`]: the top left
/// corner, the width and the height.
const BOX_FIELDS: usize = 4;

/// Most boxes whose overlaps are found in one launch, and the most words of 32
/// overlaps it may write: 8 MiB to read back.
const BOX_ROWS: usize = 4096;
const BOX_WORDS: usize = 1 << 21;

/// Up to this many boxes the host compares every pair in less time than a
/// launch and a read take.
const BOXES_ON_HOST: usize = 256;

mod suppression {
    use super::*;

    /// Keep a pixel that is no less than `threshold` and the largest of its
    /// window, the first in row-major order among equals. The window reaches
    /// `radius_x` columns to both sides, no further than the image is wide.
    ///
    /// One launch looks at the rows `from..to` of the window, relative to the
    /// pixel, so that no cube runs for long on a large window. With `resume`,
    /// `output` holds the result for the rows before.
    #[cube(launch_unchecked)]
    pub fn nms_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        threshold: f32,
        radius_x: i32,
        from: i32,
        to: i32,
        #[comptime] resume: bool,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let at = y * width + x;
        let v = input[at as usize];
        // A NaN is not less than the threshold and nothing beats it.
        let mut beaten = v < threshold;
        if comptime!(resume) {
            beaten = output[at as usize] == 0.0f32 && v != 0.0f32;
        }
        let first_x = max(x - radius_x, 0);
        let last_x = min(x + radius_x, width - 1);
        let last_y = min(y + to, height) - 1;
        let mut ny = max(y + from, 0);
        while ny <= last_y && !beaten {
            let row = ny * width;
            let mut nx = first_x;
            while nx <= last_x && !beaten {
                let other = input[(row + nx) as usize];
                beaten = other > v || (other == v && row + nx < at);
                nx += 1;
            }
            ny += 1;
        }
        output[at as usize] = select(beaten, 0.0f32, v);
    }

    /// Which of 32 consecutive boxes may overlap the box of a row by more than
    /// `threshold`, one bit each, one unit per word of the `[rows, words]`
    /// output. Bits of the box itself and of those before it stay 0.
    ///
    /// The host looks at every bit that is set and decides, so a bit has to be
    /// set whenever rounding could matter: the quotient within `margin` of the
    /// threshold, a product so small that it may have been flushed to 0 or so
    /// large that it overflowed, a NaN, and a box turned inside out, whose
    /// area is negative.
    #[cube(launch_unchecked)]
    pub fn overlap_kernel(
        grid: Grid,
        boxes: &Tensor<f32>,
        rows: &Tensor<u32>,
        output: &mut Tensor<u32>,
        num_boxes: u32,
        num_rows: u32,
        words: u32,
        threshold: f32,
        margin: f32,
    ) {
        let word = grid.unit() as u32 % words;
        let row = grid.unit() as u32 / words;
        if row >= num_rows {
            terminate!();
        }
        let own = rows[row as usize];
        let mut bits = 0u32;
        if word * 32 + 31 > own {
            let a = own as usize * BOX_FIELDS;
            let (ax, ay, aw, ah) = (boxes[a], boxes[a + 1], boxes[a + 2], boxes[a + 3]);
            for k in 0..32u32 {
                let other = word * 32 + k;
                if other > own && other < num_boxes {
                    let b = other as usize * BOX_FIELDS;
                    let (bx, by, bw, bh) = (boxes[b], boxes[b + 1], boxes[b + 2], boxes[b + 3]);
                    let w = max(min(ax + aw, bx + bw) - max(ax, bx), 0.0f32);
                    let h = max(min(ay + ah, by + bh) - max(ay, by), 0.0f32);
                    let inter = w * h;
                    let union = aw * ah + bw * bh - inter;
                    let sound = aw >= 0.0f32
                        && ah >= 0.0f32
                        && bw >= 0.0f32
                        && bh >= 0.0f32
                        && union < 1e38f32;
                    // The boxes do not touch, or their overlap is a safe
                    // distance below the threshold.
                    let apart = (w == 0.0f32 || h == 0.0f32) && threshold >= 0.0f32;
                    let below = inter > 1e-30f32 && inter / union < threshold - margin;
                    if !(sound && (apart || below)) {
                        bits |= 1u32 << k;
                    }
                }
            }
        }
        output[grid.unit()] = bits;
    }
}

/// Keep the pixels of a response map that are the largest of their window, and
/// set the others and those below `threshold` to 0.
///
/// * `input`: `[height, width]`
/// * `window_size`: edge of the window; an even one counts as the next odd one
///
/// Of equal values in a window the first in row-major order stays.
pub fn nms(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    threshold: f32,
    window_size: usize,
) -> crate::Result<TensorHandle> {
    let (h, w) = expect_gray(input, "nms input")?;
    let client = ctx.client();
    let output = proto::empty(client, input.shape().clone(), f32_storage());
    if h * w == 0 {
        return Ok(output);
    }
    // No row or column of the window beyond the image matters.
    let (radius_x, radius_y) = ((window_size / 2).min(w), (window_size / 2).min(h) as i32);
    let columns = 2 * radius_x + 1;
    let rows = (ITEMS_PER_PASS as usize / columns).max(1);
    let input = proto::packed(client, input);
    for from in (-radius_y..=radius_y).step_by(rows) {
        let to = (from + rows as i32).min(radius_y + 1);
        let resume = from > -radius_y;
        launch::run(
            client,
            Kernel::new("suppression::nms_kernel").variant(resume.into()),
            columns * (to - from) as usize,
            image_cubes(h, w, PIXEL_EDGE),
            |cubes, grid| unsafe {
                suppression::nms_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_2d(PIXEL_EDGE as u32, PIXEL_EDGE as u32),
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    threshold,
                    radius_x as i32,
                    from,
                    to,
                    resume,
                )
            },
        );
    }
    Ok(output)
}

/// The output of [`suppression::overlap_kernel`] for all `n` boxes if every
/// pair overlapped.
fn later_boxes(n: usize, words: usize) -> Vec<u32> {
    let mut bits = vec![0; n * words];
    for row in 0..n {
        for other in row + 1..n {
            bits[row * words + other / 32] |= 1 << (other % 32);
        }
    }
    bits
}

/// Greedy non-maximum suppression of boxes.
///
/// * `boxes`: `[count, 5]`, a row being `(x1, y1, x2, y2, score)`
///
/// Returns the rows that are kept, best score first and the lower row first
/// among equals. A box goes if its intersection over union with a better one
/// that stays is above `iou_threshold`. Boxes with a NaN score are left out.
///
/// The kernel narrows the pairs down and the host decides the ones it leaves,
/// so the result is that of the CPU backend to the last tie. Any number of
/// boxes is accepted; the overlaps are found for a few thousand boxes at a
/// time, the best that are not suppressed yet.
///
/// # Example
///
/// ```
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::gpu_kernels::cubecl_features::nms_boxes;
/// use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&cubecl::Device::Wgpu(Default::default()));
/// let boxes = [
///     [0.0, 0.0, 10.0, 10.0, 0.8],
///     [1.0, 0.0, 11.0, 10.0, 0.9],
///     [30.0, 0.0, 40.0, 10.0, 0.5],
/// ];
/// let boxes = tensor_from_slice(ctx.client(), boxes.as_flattened(), vec![3, 5])?;
///
/// assert_eq!(nms_boxes(&ctx, &boxes, 0.5)?, [1, 2]);
/// # Ok(())
/// # }
/// ```
pub fn nms_boxes(
    ctx: &AdvancedContext,
    boxes: &TensorHandle,
    iou_threshold: f32,
) -> crate::Result<Vec<usize>> {
    expect_elem(boxes, f32_storage(), "nms_boxes input")?;
    let &[_, 5] = &boxes.shape()[..] else {
        return Err(crate::Error::InvalidInput(format!(
            "nms_boxes expects [count, 5] boxes, got {:?}",
            boxes.shape()
        )));
    };
    let client = ctx.client();
    let data = proto::tensor_to_slice(client, boxes)?;
    let order = crate::cpu::utils::nms_order(data.chunks_exact(5).map(|b| b[4]));
    // Nothing is above a NaN.
    if order.len() < 2 || iou_threshold.is_nan() {
        return Ok(order.into_iter().map(|(i, _)| i).collect());
    }

    let rects: Vec<cv_core::Rect> = order
        .iter()
        .map(|&(i, _)| {
            let b = &data[i * 5..i * 5 + 4];
            cv_core::Rect::new(b[0], b[1], b[2] - b[0], b[3] - b[1])
        })
        .collect();
    let n = rects.len();
    let on_device = if n > BOXES_ON_HOST {
        let flat: Vec<f32> = rects.iter().flat_map(|r| [r.x, r.y, r.w, r.h]).collect();
        let sorted = proto::tensor_from_slice(client, &flat, vec![n, BOX_FIELDS])?;
        Some(sorted)
    } else {
        None
    };
    let words = n.div_ceil(32);
    let batch = BOX_ROWS.min(BOX_WORDS / words).max(1);

    let mut kept = Vec::new();
    let mut suppressed = vec![0u32; words];
    let alive = |suppressed: &[u32], i: usize| suppressed[i / 32] >> (i % 32) & 1 == 0;
    let mut next = 0;
    while next < n {
        let rows: Vec<u32> = (next..n)
            .filter(|&i| alive(&suppressed, i))
            .take(batch)
            .map(|i| i as u32)
            .collect();
        let Some(&last) = rows.last() else { break };
        next = last as usize + 1;

        let overlaps = if let Some(sorted) = &on_device {
            let count = rows.len();
            let overlaps = proto::empty(client, vec![count, words], u32_storage());
            let rows = u32_tensor(client, rows.clone(), vec![count]);
            launch::run(
                client,
                Kernel::new("suppression::overlap_kernel"),
                1,
                cubes_for(count * words),
                |cubes, grid| unsafe {
                    suppression::overlap_kernel::launch_unchecked(
                        client,
                        cubes,
                        CubeDim::new_1d(CUBE_DIM),
                        grid,
                        sorted.clone().into_arg(),
                        rows.clone().into_arg(),
                        overlaps.clone().into_arg(),
                        n as u32,
                        count as u32,
                        words as u32,
                        iou_threshold,
                        1e-5 * iou_threshold.abs().max(1.0),
                    )
                },
            );
            proto::tensor_to_slice_u32(client, &overlaps)?
        } else {
            later_boxes(n, words)
        };
        for (&row, overlaps) in rows.iter().zip(overlaps.chunks_exact(words)) {
            let row = row as usize;
            if !alive(&suppressed, row) {
                continue;
            }
            kept.push(order[row].0);
            for (w, &bits) in overlaps.iter().enumerate().skip(row / 32) {
                let mut bits = bits & !suppressed[w];
                while bits != 0 {
                    let k = bits.trailing_zeros();
                    bits &= bits - 1;
                    if rects[row].iou(&rects[w * 32 + k as usize]) > iou_threshold {
                        suppressed[w] |= 1 << k;
                    }
                }
            }
        }
    }
    Ok(kept)
}

// ============================================================================
// Canny edges
// ============================================================================

/// Output edge of one cube of [`edges::states_kernel`].
const CANNY_TILE: usize = 32;

/// Label of a pixel that is no edge candidate.
const NO_LABEL: u32 = u32::MAX;

/// Stands for an infinite or NaN pixel among the 8-bit ones.
const NOT_FINITE: i32 = 256;

mod edges {
    use super::*;

    /// Gradient `(dx, dy)` of a pixel, `dx` in the low 16 bits.
    #[cube]
    fn unpack(gradient: u32) -> (i32, i32) {
        let both = i32::reinterpret(gradient);
        ((both << 16) >> 16, both >> 16)
    }

    #[cube]
    fn magnitude(gradient: u32, #[comptime] l2: bool) -> i32 {
        let (dx, dy) = unpack(gradient);
        if comptime!(l2) {
            dx * dx + dy * dy
        } else {
            dx.abs() + dy.abs()
        }
    }

    /// The root of the tree `id` is in. `labels` holds the parent of node `n`
    /// at `n - 1`; node 0 is a root and has no entry.
    #[cube]
    fn root(labels: &[Atomic<u32>], id: u32) -> u32 {
        let mut node = id;
        let mut parent = id;
        if node != 0u32 {
            parent = labels[node as usize - 1].load();
        }
        while parent != node {
            node = parent;
            if node != 0u32 {
                parent = labels[node as usize - 1].load();
            }
        }
        node
    }

    /// Join the trees of two nodes while other units do the same.
    ///
    /// A parent is always smaller than its child, so there are no cycles, and
    /// a unit that finds its root taken goes on from a smaller node, so it ends
    /// whatever the other units do.
    #[cube]
    fn join(labels: &[Atomic<u32>], one: u32, other: u32) {
        let mut a = root(labels, one);
        let mut b = root(labels, other);
        while a != b {
            let high = max(a, b);
            let low = min(a, b);
            let before = labels[high as usize - 1].fetch_min(low);
            if before == high {
                a = low;
                b = low;
            } else {
                a = root(labels, before);
                b = root(labels, low);
            }
        }
    }

    /// Stage the gradients of a tile at `(ox, oy)` and of the pixels next to it,
    /// in rows of `CANNY_TILE + 2`: 3x3 Sobel of the 8-bit pixels. Outside the
    /// image they are 0, and so is the magnitude.
    ///
    /// With `finite_only` they are 0 as well where a value under the filter is
    /// infinite or NaN.
    #[cube]
    fn stage_gradients(
        input: &Tensor<f32>,
        gradients: &mut Shared<[u32]>,
        ox: i32,
        oy: i32,
        width: i32,
        height: i32,
        #[comptime] finite_only: bool,
    ) {
        let edge = comptime!(CANNY_TILE + 4);
        let inner = comptime!(CANNY_TILE + 2);
        let mut pixels = Shared::<[i32]>::new_slice(comptime!(edge * edge));
        let mut i = UNIT_POS as usize;
        while i < comptime!(edge * edge) {
            let sx = pixels::replicate(ox - 2 + (i % edge) as i32, width);
            let sy = pixels::replicate(oy - 2 + (i / edge) as i32, height);
            let value = input[(sy * width + sx) as usize];
            let mut pixel = pixels::quantize_u8(value);
            if comptime!(finite_only) {
                // On the bits: float comparisons may assume finite values.
                let is_finite = (u32::reinterpret(value) & 0x7f80_0000u32) != 0x7f80_0000u32;
                pixel = select(is_finite, pixel, NOT_FINITE);
            }
            pixels[i] = pixel;
            i += TILE_UNITS;
        }
        sync_cube();

        let mut i = UNIT_POS as usize;
        while i < comptime!(inner * inner) {
            let x = ox - 1 + (i % inner) as i32;
            let y = oy - 1 + (i / inner) as i32;
            let mut packed = 0u32;
            if x >= 0 && x < width && y >= 0 && y < height {
                let a = (i / inner) * edge + i % inner;
                let b = a + edge;
                let c = b + edge;
                let dx = (pixels[a + 2] - pixels[a])
                    + 2 * (pixels[b + 2] - pixels[b])
                    + (pixels[c + 2] - pixels[c]);
                let dy = (pixels[c] + 2 * pixels[c + 1] + pixels[c + 2])
                    - (pixels[a] + 2 * pixels[a + 1] + pixels[a + 2]);
                packed = (u32::reinterpret(dx) & 0xffffu32) | (u32::reinterpret(dy) << 16u32);
                if comptime!(finite_only) {
                    let mut most = 0;
                    #[unroll]
                    for j in 0..3 {
                        most = max(most, max(pixels[a + j], max(pixels[b + j], pixels[c + j])));
                    }
                    packed = select(most < NOT_FINITE, packed, 0u32);
                }
            }
            gradients[i] = packed;
            i += TILE_UNITS;
        }
        sync_cube();
    }

    /// What non-maximum suppression and the thresholds make of a pixel, whose
    /// gradient is `gradients[at]`: 0 no candidate, 1 a weak one, 2 a strong one.
    #[cube]
    fn state(
        gradients: &Shared<[u32]>,
        at: usize,
        low: i32,
        high: i32,
        #[comptime] l2: bool,
    ) -> u32 {
        let inner = comptime!(CANNY_TILE + 2);
        let m = magnitude(gradients[at], l2);
        let mut state = 0u32;
        if m > low {
            let (dx, dy) = unpack(gradients[at]);
            let ax = dx.abs();
            let ay = dy.abs() << comptime!(CANNY_TG_SHIFT as i32);
            let tg22x = ax * comptime!(canny_tg22() as i32);
            let tg67x = tg22x + (ax << comptime!(CANNY_TG_SHIFT as i32 + 1));
            // The neighbour before and the one after along the gradient.
            let mut before = at - inner;
            let mut after = at + inner;
            let mut diagonal = false;
            if ay < tg22x {
                before = at - 1;
                after = at + 1;
            } else if ay <= tg67x {
                diagonal = true;
                if (dx ^ dy) < 0 {
                    before = at - inner + 1;
                    after = at + inner - 1;
                } else {
                    before = at - inner - 1;
                    after = at + inner + 1;
                }
            }
            let next = magnitude(gradients[after], l2);
            if m > magnitude(gradients[before], l2) && (m > next || (m == next && !diagonal)) {
                state = select(m > high, 2u32, 1u32);
            }
        }
        state
    }

    /// The edge candidates of an image as a list: the pixel, with the
    /// [`STRONG`] bit if it is above the `high` threshold, and its gradient.
    /// `candidates` has room for every pixel.
    ///
    /// These are the candidates of [`states_kernel`] with an L1 magnitude, but
    /// for those next to an infinite or NaN value.
    #[cube(launch_unchecked)]
    pub fn candidates_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        count: &Tensor<Atomic<u32>>,
        candidates: &mut Tensor<u32>,
        width: i32,
        height: i32,
        low: i32,
        high: i32,
    ) {
        let inner = comptime!(CANNY_TILE + 2);
        let ox = (grid.cube_x() * comptime!(CANNY_TILE as u32)) as i32;
        let oy = (grid.cube_y() * comptime!(CANNY_TILE as u32)) as i32;
        let mut gradients = Shared::<[u32]>::new_slice(comptime!(inner * inner));
        stage_gradients(input, &mut gradients, ox, oy, width, height, true);

        let mut i = UNIT_POS as usize;
        while i < comptime!(CANNY_TILE * CANNY_TILE) {
            let at = (i / CANNY_TILE + 1) * inner + i % CANNY_TILE + 1;
            let state = state(&gradients, at, low, high, false);
            if state != 0u32 {
                let x = ox + (i % CANNY_TILE) as i32;
                let y = oy + (i / CANNY_TILE) as i32;
                let slot = count[0].fetch_add(1u32) as usize * 2;
                candidates[slot] = (y * width + x) as u32 | select(state == 2u32, STRONG, 0u32);
                candidates[slot + 1] = gradients[at];
            }
            i += TILE_UNITS;
        }
    }

    /// Edge candidates of a tile and which of them are connected within it.
    ///
    /// The cube stages its pixels as 8-bit values, then their gradients, then
    /// the labels. Node `i + 1` of the label trees is pixel `i`; node 0 stands
    /// for all pixels above the `high` threshold, and a pixel is an edge if its
    /// tree has that root.
    #[cube(launch_unchecked)]
    pub fn states_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        labels: &mut Tensor<u32>,
        width: i32,
        height: i32,
        low: i32,
        high: i32,
        #[comptime] l2: bool,
    ) {
        let inner = comptime!(CANNY_TILE + 2);
        let ox = (grid.cube_x() * comptime!(CANNY_TILE as u32)) as i32;
        let oy = (grid.cube_y() * comptime!(CANNY_TILE as u32)) as i32;
        let mut gradients = Shared::<[u32]>::new_slice(comptime!(inner * inner));
        stage_gradients(input, &mut gradients, ox, oy, width, height, false);

        let own = Shared::<[Atomic<u32>]>::new_slice(comptime!(CANNY_TILE * CANNY_TILE));
        let mut i = UNIT_POS as usize;
        while i < comptime!(CANNY_TILE * CANNY_TILE) {
            let at = (i / CANNY_TILE + 1) * inner + i % CANNY_TILE + 1;
            let state = state(&gradients, at, low, high, l2);
            let mut label = NO_LABEL.runtime();
            if state != 0u32 {
                label = select(state == 2u32, 0u32, i as u32 + 1);
            }
            own[i].store(label);
            i += TILE_UNITS;
        }
        sync_cube();

        let mut i = UNIT_POS as usize;
        while i < comptime!(CANNY_TILE * CANNY_TILE) {
            let x = i % CANNY_TILE;
            let y = i / CANNY_TILE;
            if own[i].load() != NO_LABEL {
                if x > 0 {
                    join_pixels(&own, i, i - 1);
                }
                if y > 0 {
                    let above = i - CANNY_TILE;
                    join_pixels(&own, i, above);
                    if x > 0 {
                        join_pixels(&own, i, above - 1);
                    }
                    if x < comptime!(CANNY_TILE - 1) {
                        join_pixels(&own, i, above + 1);
                    }
                }
            }
            i += TILE_UNITS;
        }
        sync_cube();

        let mut i = UNIT_POS as usize;
        while i < comptime!(CANNY_TILE * CANNY_TILE) {
            let x = ox + (i % CANNY_TILE) as i32;
            let y = oy + (i / CANNY_TILE) as i32;
            if x < width && y < height {
                let mut label = own[i].load();
                if label != NO_LABEL {
                    label = root(&own, label);
                    if label != 0u32 {
                        let at = label as i32 - 1;
                        let rx = ox + at % comptime!(CANNY_TILE as i32);
                        let ry = oy + at / comptime!(CANNY_TILE as i32);
                        label = (ry * width + rx) as u32 + 1;
                    }
                }
                labels[(y * width + x) as usize] = label;
            }
            i += TILE_UNITS;
        }
    }

    /// [`join`] for two pixels, if `other` is a candidate too.
    #[cube]
    fn join_pixels(labels: &[Atomic<u32>], one: usize, other: usize) {
        if labels[other].load() != NO_LABEL {
            join(labels, one as u32 + 1, other as u32 + 1);
        }
    }

    /// Connect the candidates across the left and the top edge of every tile,
    /// with one unit per pixel of the two.
    #[cube(launch_unchecked)]
    pub fn seams_kernel(grid: Grid, labels: &Tensor<Atomic<u32>>, width: i32, height: i32) {
        let tile = comptime!(CANNY_TILE as i32);
        let along = UNIT_POS as i32 % tile;
        let top = UNIT_POS as i32 >= tile;
        let x = grid.cube_x() as i32 * tile + select(top, along, 0);
        let y = grid.cube_y() as i32 * tile + select(top, 0, along);
        if x < width && y < height {
            let at = y * width + x;
            if labels[at as usize].load() != NO_LABEL {
                #[unroll]
                for k in -1..2i32 {
                    // Up from the top row, left from the left column.
                    let nx = select(top, x + k, x - 1);
                    let ny = select(top, y - 1, y + k);
                    if nx >= 0 && nx < width && ny >= 0 && ny < height {
                        join_pixels(labels, at as usize, (ny * width + nx) as usize);
                    }
                }
            }
        }
    }

    /// 255 where a pixel's tree has the root 0, and 0 elsewhere.
    #[cube(launch_unchecked)]
    pub fn mask_kernel(
        grid: Grid,
        labels: &Tensor<Atomic<u32>>,
        output: &mut Tensor<f32>,
        num_pixels: usize,
    ) {
        let at = grid.unit();
        if at < num_pixels {
            let mut value = 0.0f32;
            let label = labels[at].load();
            if label != NO_LABEL && root(labels, label) == 0u32 {
                value = 255.0f32;
            }
            output[at] = value;
        }
    }
}

/// `cv2.Canny(image, low, high, L2gradient = l2_gradient)` with an aperture
/// of 3: a mask of 0 and 255.
///
/// * `input`: `[height, width]`, rounded and saturated to 8 bits first
///
/// The hysteresis runs on the GPU as well. It joins connected candidates into
/// trees, first within a tile and then across the tiles, which takes three
/// launches however long an edge is, and no pass to look whether it is done.
pub fn canny(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    low: f64,
    high: f64,
    l2_gradient: bool,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_gray(input, "canny input")?;
    let output = proto::empty(client, input.shape().clone(), f32_storage());
    if h * w == 0 {
        return Ok(output);
    }
    let input = proto::packed(client, input);
    let labels = proto::empty(client, vec![h, w], u32_storage());
    let (low, high) = canny_thresholds(low, high, l2_gradient);
    let [low, high] = [low, high].map(|t| t.clamp(i32::MIN.into(), i32::MAX.into()) as i32);
    launch::run(
        client,
        Kernel::new("edges::states_kernel").variant(l2_gradient.into()),
        1,
        image_cubes(h, w, CANNY_TILE),
        |cubes, grid| unsafe {
            edges::states_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(TILE_UNITS as u32),
                grid,
                input.clone().into_arg(),
                labels.clone().into_arg(),
                w as i32,
                h as i32,
                low,
                high,
                l2_gradient,
            )
        },
    );
    launch::run(
        client,
        Kernel::new("edges::seams_kernel"),
        1,
        image_cubes(h, w, CANNY_TILE),
        |cubes, grid| unsafe {
            edges::seams_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(2 * CANNY_TILE as u32),
                grid,
                labels.clone().into_arg(),
                w as i32,
                h as i32,
            )
        },
    );
    launch::run(
        client,
        Kernel::new("edges::mask_kernel"),
        1,
        cubes_for(h * w),
        |cubes, grid| unsafe {
            edges::mask_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                labels.clone().into_arg(),
                output.clone().into_arg(),
                h * w,
            )
        },
    );
    Ok(output)
}

// ============================================================================
// SIFT
// ============================================================================

/// Values of a SIFT descriptor: 4x4 cells of 8 orientations.
const SIFT_VALUES: usize = 128;

/// Units per cube of [`sift::descriptor_kernel`], which works on one keypoint:
/// [`SIFT_SHARE`] for each of the 16 cells.
const SIFT_UNITS: usize = 64;
const SIFT_SHARE: usize = SIFT_UNITS / 16;

/// Most keypoints described in one launch. Their unfinished histograms take
/// 2 KiB each if a patch is so large that it needs several.
const SIFT_BATCH: usize = 1 << 14;

mod sift {
    use super::*;

    /// One byte per pixel, 1 where `curr` has a strict extremum of its 3x3x3
    /// neighbourhood that is above `threshold` in size and no edge: the squared
    /// trace of the Hessian over its determinant is below `edge_limit`. A unit
    /// writes a word of four pixels.
    #[cube(launch_unchecked)]
    pub fn extrema_kernel(
        grid: Grid,
        prev: &Tensor<f32>,
        curr: &Tensor<f32>,
        next: &Tensor<f32>,
        output: &mut Tensor<u32>,
        width: i32,
        height: i32,
        threshold: f32,
        edge_limit: f32,
    ) {
        let word = grid.unit();
        let num_pixels = (width * height) as usize;
        if word * 4 >= num_pixels {
            terminate!();
        }
        let mut bits = 0u32;
        for k in 0..4usize {
            let at = word * 4 + k;
            if at < num_pixels {
                let x = at as i32 % width;
                let y = at as i32 / width;
                let v = curr[at];
                if x > 0 && x < width - 1 && y > 0 && y < height - 1 && !(v.abs() <= threshold) {
                    let mut peak = true;
                    let mut pit = true;
                    let mut n = 0i32;
                    while n < 9 && (peak || pit) {
                        let other = (at as i32 + (n / 3 - 1) * width + n % 3 - 1) as usize;
                        let (a, b, c) = (prev[other], curr[other], next[other]);
                        peak = peak && !(a >= v || c >= v || (n != 4 && b >= v));
                        pit = pit && !(a <= v || c <= v || (n != 4 && b <= v));
                        n += 1;
                    }
                    if peak || pit {
                        let stride = width as usize;
                        let dxx = curr[at + 1] + curr[at - 1] - 2.0f32 * v;
                        let dyy = curr[at + stride] + curr[at - stride] - 2.0f32 * v;
                        let dxy =
                            (curr[at + stride + 1] - curr[at + stride - 1] - curr[at - stride + 1]
                                + curr[at - stride - 1])
                                / 4.0f32;
                        let trace = dxx + dyy;
                        let det = dxx * dyy - dxy * dxy;
                        if det > 0.0f32 && trace * trace / det < edge_limit {
                            bits |= 1u32 << (k as u32 * 8);
                        }
                    }
                }
            }
        }
        output[word] = bits;
    }

    /// The descriptor of one keypoint per cube, as `calcSIFTDescriptor` of
    /// OpenCV finds it.
    ///
    /// OpenCV hands each pixel out to the cells around it. Here every cell
    /// collects from the pixels around it: a pixel is in reach of a cell if it
    /// is less than a cell width away from its centre along both axes of the
    /// keypoint. So units write to nothing they share, and each needs 8 bins
    /// only. The four units of a cell take every fourth column.
    ///
    /// `places` holds the pixel of each keypoint, `frames` the cosine and sine
    /// of its angle, the angle in bins and the width of a cell in pixels.
    ///
    /// One launch visits the rows `from..to` of what a cell reaches, so that no
    /// cube runs for long on a large keypoint; `partial` carries the bins from
    /// one to the next. `output` is written with `finish`: `[keypoints, 32]`,
    /// four values to a word.
    #[cube(launch_unchecked)]
    pub fn descriptor_kernel(
        grid: Grid,
        image: &Tensor<f32>,
        places: &Tensor<i32>,
        frames: &Tensor<f32>,
        partial: &mut Tensor<f32>,
        output: &mut Tensor<u32>,
        width: i32,
        height: i32,
        num_keypoints: usize,
        from: i32,
        to: i32,
        #[comptime] resume: bool,
        #[comptime] finish: bool,
    ) {
        let kp = grid.cube();
        let live = kp < num_keypoints;
        let unit = UNIT_POS as usize;
        let slot = (kp * SIFT_UNITS + unit) * 8;

        let mut bins = Array::<f32>::new(8usize);
        #[unroll]
        for o in 0..8usize {
            bins[o] = 0.0f32;
            if comptime!(resume) {
                if live {
                    bins[o] = partial[slot + o];
                }
            }
        }

        if live {
            let cos = frames[kp * 4];
            let sin = frames[kp * 4 + 1];
            let turn = frames[kp * 4 + 2];
            let cell = frames[kp * 4 + 3];
            let col = places[kp * 2];
            let row = places[kp * 2 + 1];
            // Centre of the cell, in cells and in pixels from the keypoint.
            let index = unit / SIFT_SHARE;
            let u = (index % 4) as f32 - 1.5f32;
            let v = (index / 4) as f32 - 1.5f32;
            let cx = (u * cos - v * sin) * cell;
            let cy = (u * sin + v * cos) * cell;
            let reach = (cos.abs() + sin.abs()) * cell;
            let first_x = max(col + (cx - reach).floor() as i32, 1);
            let last_x = min(col + (cx + reach).ceil() as i32, width - 2);
            let first_y = max(row + (cy - reach).floor() as i32, 1);
            let last_y = min(row + (cy + reach).ceil() as i32, height - 2);

            let mut y = first_y + from;
            let end_y = min(last_y, first_y + to - 1);
            while y <= end_y {
                let i = (y - row) as f32;
                let mut x = first_x + (unit % SIFT_SHARE) as i32;
                while x <= last_x {
                    let j = (x - col) as f32;
                    let c = (j * cos + i * sin) / cell;
                    let r = (i * cos - j * sin) / cell;
                    let near = min(1.0f32 - (c - u).abs(), 1.0f32 - (r - v).abs());
                    if near > 0.0f32 {
                        let at = y * width + x;
                        let gx = image[(at + 1) as usize] - image[(at - 1) as usize];
                        // OpenCV's angles run the other way round, y up.
                        let gy = image[(at - width) as usize] - image[(at + width) as usize];
                        let square = gx * gx + gy * gy;
                        // The arc tangent of 0/0 may be anything.
                        if square > 0.0f32 {
                            let share = square.sqrt()
                                * ((c * c + r * r) * -0.125f32).exp()
                                * (1.0f32 - (c - u).abs())
                                * (1.0f32 - (r - v).abs());
                            // From 4 to 20: a turn more than it is.
                            let o =
                                gy.atan2(gx) * std::f32::consts::FRAC_2_PI * 2.0f32 + turn + 8.0f32;
                            let whole = o.floor();
                            let low = whole as usize % 8;
                            bins[low] += share * (1.0f32 - (o - whole));
                            bins[(low + 1) % 8] += share * (o - whole);
                        }
                    }
                    x += SIFT_SHARE as i32;
                }
                y += 1;
            }
        }

        if comptime!(!finish) {
            if live {
                #[unroll]
                for o in 0..8usize {
                    partial[slot + o] = bins[o];
                }
            }
        } else {
            let mut shares = Shared::<[f32]>::new_slice(comptime!(SIFT_UNITS * 8));
            #[unroll]
            for o in 0..8usize {
                shares[unit * 8 + o] = bins[o];
            }
            sync_cube();

            let mut values = Shared::<[f32]>::new_slice(SIFT_VALUES);
            #[unroll]
            for k in 0..2usize {
                let at = unit * 2 + k;
                let mut sum = 0.0f32;
                #[unroll]
                for part in 0..SIFT_SHARE {
                    sum += shares[(at / 8 * SIFT_SHARE + part) * 8 + at % 8];
                }
                values[at] = sum;
            }
            sync_cube();

            // Cut off at 0.2 of the length, then scaled to a length of 512.
            let mut square = 0.0f32;
            for i in 0..SIFT_VALUES {
                square += values[i] * values[i];
            }
            let limit = square.sqrt() * 0.2f32;
            let mut square = 0.0f32;
            for i in 0..SIFT_VALUES {
                let v = min(values[i], limit);
                square += v * v;
            }
            let scale = 512.0f32 / max(square.sqrt(), f32::EPSILON);
            if live && unit < comptime!(SIFT_VALUES / 4) {
                let mut packed = 0u32;
                #[unroll]
                for k in 0..4usize {
                    let v = pixels::quantize_u8(min(values[unit * 4 + k], limit) * scale);
                    packed |= (v as u32) << (k as u32 * 8);
                }
                output[kp * comptime!(SIFT_VALUES / 4) + unit] = packed;
            }
        }
    }
}

/// Where a layer of a difference-of-Gaussians pyramid has a local extremum, as
/// [`crate::context::ComputeContext::sift_extrema`] on the CPU backend.
///
/// * `prev`, `curr`, `next`: neighbouring layers, `[height, width]`
/// * `threshold`: the value has to be further from 0 than this
/// * `edge_threshold`: largest ratio of the two principal curvatures, 10 in
///   SIFT
///
/// Returns a byte per pixel, 1 for an extremum. It has to be strict in the
/// 3x3x3 neighbourhood; border pixels have none.
pub fn sift_extrema(
    ctx: &AdvancedContext,
    prev: &TensorHandle,
    curr: &TensorHandle,
    next: &TensorHandle,
    threshold: f32,
    edge_threshold: f32,
) -> crate::Result<Vec<u8>> {
    let client = ctx.client();
    let (h, w) = expect_gray(curr, "sift_extrema layer")?;
    for other in [prev, next] {
        if expect_gray(other, "sift_extrema layer")? != (h, w) {
            return Err(crate::Error::InvalidInput(format!(
                "sift_extrema: the layers {:?} / {:?} / {:?} differ in size",
                prev.shape(),
                curr.shape(),
                next.shape()
            )));
        }
    }
    if h * w == 0 {
        return Ok(Vec::new());
    }
    let words = (h * w).div_ceil(4);
    let output = proto::empty(client, vec![words], u32_storage());
    let [prev, curr, next] = [prev, curr, next].map(|layer| proto::packed(client, layer));
    let r = edge_threshold;
    launch::run(
        client,
        Kernel::new("sift::extrema_kernel"),
        1,
        cubes_for(words),
        |cubes, grid| unsafe {
            sift::extrema_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                prev.clone().into_arg(),
                curr.clone().into_arg(),
                next.clone().into_arg(),
                output.clone().into_arg(),
                w as i32,
                h as i32,
                threshold,
                (r + 1.0) * (r + 1.0) / r,
            )
        },
    );
    let mut mask = read_bytes(client, &output)?;
    mask.truncate(h * w);
    Ok(mask)
}

/// The descriptors `cv::SIFT` gives keypoints of a layer of its scale space.
///
/// * `image`: `[height, width]`, the layer, blurred as the keypoints ask for
/// * `keypoints` are in pixels of `image`; the size is the scale of the
///   keypoint, half of the diameter OpenCV calls its size; the angle is in
///   degrees
///
/// A descriptor has 128 bytes: 4x4 cells in row-major order with 8
/// orientations each, in OpenCV's order. That is not the order of the WGSL
/// kernel, whose orientations run the other way round and whose cells are half
/// a cell off. A keypoint with nothing to measure, for lack of a gradient, a
/// size or a finite place, gets zeros.
///
/// Each descriptor carries its keypoint, unchanged.
pub fn sift_descriptors(
    ctx: &AdvancedContext,
    image: &TensorHandle,
    keypoints: &[KeyPoint],
) -> crate::Result<Descriptors> {
    let client = ctx.client();
    let (h, w) = expect_gray(image, "sift_descriptors image")?;
    if keypoints.is_empty() {
        return Ok(Descriptors::new());
    }
    if h * w == 0 {
        return Err(crate::Error::InvalidInput(
            "sift_descriptors: the image is empty".into(),
        ));
    }
    let image = proto::packed(client, image);
    let mut descriptors = Vec::with_capacity(keypoints.len());
    for batch in keypoints.chunks(SIFT_BATCH) {
        let output = launch_sift_descriptors(client, &image, (h, w), batch)?;
        let bytes = read_bytes(client, &output)?;
        descriptors.extend(
            bytes
                .chunks_exact(SIFT_VALUES)
                .zip(batch)
                .map(|(data, kp)| Descriptor::new(data.to_vec(), *kp)),
        );
    }
    Ok(Descriptors { descriptors })
}

/// Launch [`sift::descriptor_kernel`] on a packed image that is not empty.
fn launch_sift_descriptors(
    client: &Client,
    image: &TensorHandle,
    (h, w): (usize, usize),
    keypoints: &[KeyPoint],
) -> crate::Result<TensorHandle> {
    let mut places = Vec::with_capacity(keypoints.len());
    let mut frames = Vec::with_capacity(keypoints.len());
    // Most rows and columns a cell reaches.
    let mut reach = 0.0f32;
    for kp in keypoints {
        let sound = kp.size > 0.0 && [kp.x, kp.y, kp.angle].iter().all(|v| v.is_finite());
        if sound {
            // Beyond any image a cell needs not grow, and stays in range.
            let cell = (3.0 * kp.size).min(1e8) as f32;
            let (sin, cos) = kp.angle.to_radians().sin_cos();
            let turn = (kp.angle / 45.0).rem_euclid(8.0) as f32;
            let place = [kp.x, kp.y].map(|c| c.round_ties_even() as i32);
            places.push((place[0], place[1]));
            frames.push([cos as f32, sin as f32, turn, cell]);
            reach = reach.max((sin.abs() + cos.abs()) as f32 * cell);
        } else {
            // Too far away to reach a pixel.
            places.push((i32::MAX, i32::MAX));
            frames.push([1.0, 0.0, 0.0, 1.0]);
        }
    }
    let n = keypoints.len();
    let places = keypoint_centres(client, &places);
    let frames = proto::tensor_from_slice(client, frames.as_flattened(), vec![n, 4])?;
    let output = proto::empty(client, vec![n, SIFT_VALUES / 4], u32_storage());

    let extent = 2 * reach.ceil() as usize + 3;
    let (rows, columns) = (extent.min(h), extent.min(w));
    let pass = (ITEMS_PER_PASS as usize / columns).max(1);
    let kept = if rows > pass { n * SIFT_UNITS * 8 } else { 1 };
    let partial = proto::empty(client, vec![kept], f32_storage());
    for from in (0..rows).step_by(pass) {
        let to = rows.min(from + pass);
        let (resume, finish) = (from > 0, to == rows);
        launch::run(
            client,
            Kernel::new("sift::descriptor_kernel")
                .variant((u64::from(resume) << 1) | u64::from(finish)),
            (to - from) * columns,
            cube_per_item(n),
            |cubes, grid| unsafe {
                sift::descriptor_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(SIFT_UNITS as u32),
                    grid,
                    image.clone().into_arg(),
                    places.clone().into_arg(),
                    frames.clone().into_arg(),
                    partial.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    n,
                    from as i32,
                    to as i32,
                    resume,
                    finish,
                )
            },
        );
    }
    Ok(output)
}

// ============================================================================
// Template matching
// ============================================================================

mod template {
    use super::*;

    /// Mean and sum of squared deviations of `(count, mean, spread)` values
    /// joined with another such set. No difference of large sums is taken, so
    /// a small spread about a large mean keeps its digits in `f32`.
    #[cube]
    fn join(a: (f32, f32, f32), b: (f32, f32, f32)) -> (f32, f32) {
        let (count_a, mean_a, spread_a) = a;
        let (count_b, mean_b, spread_b) = b;
        let part = count_b / (count_a + count_b);
        let apart = mean_b - mean_a;
        (
            mean_a + apart * part,
            spread_a + spread_b + apart * apart * count_a * part,
        )
    }

    /// Statistics of a run of `window` values, or of `window` runs above each
    /// other, one launch for each plane, one unit per result.
    ///
    /// Along x (`vertical` off) `input` is the image and a result covers the
    /// pixels to the right. Then `input` holds the results of the first step,
    /// each over `weight` pixels, and a result covers the rows below. Results
    /// are `[height, width, 2]`: the mean and the sum of squared deviations.
    ///
    /// One launch takes the values `from..to` of the run; `output` carries the
    /// result for those before.
    #[cube(launch_unchecked)]
    pub fn window_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        first: usize,
        stride: usize,
        width: usize,
        height: usize,
        weight: f32,
        from: usize,
        to: usize,
        #[comptime] vertical: bool,
    ) {
        let x = grid.unit_x() as usize;
        let y = grid.unit_y() as usize;
        if x >= width || y >= height {
            terminate!();
        }
        let mut sum = 0.0f32;
        for t in from..to {
            if comptime!(vertical) {
                sum += input[((y + t) * stride + x) * 2];
            } else {
                sum += input[first + y * stride + x + t];
            }
        }
        let mut mean = sum / (to - from) as f32;
        let mut spread = 0.0f32;
        for t in from..to {
            if comptime!(vertical) {
                let at = ((y + t) * stride + x) * 2;
                let d = input[at] - mean;
                spread += input[at + 1] + d * d * weight;
            } else {
                let d = input[first + y * stride + x + t] - mean;
                spread += d * d;
            }
        }
        let at = (y * width + x) * 2;
        if from > 0 {
            let before = (from as f32 * weight, output[at], output[at + 1]);
            let joined = join(before, ((to - from) as f32 * weight, mean, spread));
            mean = joined.0;
            spread = joined.1;
        }
        output[at] = mean;
        output[at + 1] = spread;
    }

    /// Correlation or squared difference of one plane, one unit per window,
    /// added to `output`.
    ///
    /// One launch takes a part of the template, from row `top` and column
    /// `left`. With `centre` the mean of the window is subtracted from its
    /// pixels: against a template without a mean that changes nothing but the
    /// rounding error, which grows with the brightness otherwise.
    #[cube(launch_unchecked)]
    pub fn correlate_kernel(
        grid: Grid,
        image: &Tensor<f32>,
        template: &Tensor<f32>,
        windows: &Tensor<f32>,
        output: &mut Tensor<f32>,
        plane: usize,
        image_width: usize,
        template_first: usize,
        template_width: usize,
        width: usize,
        height: usize,
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
        resume: u32,
        #[comptime] difference: bool,
        #[comptime] centre: bool,
    ) {
        let x = grid.unit_x() as usize;
        let y = grid.unit_y() as usize;
        if x >= width || y >= height {
            terminate!();
        }
        let at = y * width + x;
        let mut mean = 0.0f32;
        if comptime!(centre) {
            mean = windows[at * 2];
        }
        let mut sum = 0.0f32;
        for j in top..bottom {
            let from = plane + (y + j) * image_width + x;
            let taps = template_first + j * template_width;
            // Row by row the partial sums stay small, and so does the error.
            let mut row = 0.0f32;
            for i in left..right {
                let v = image[from + i];
                let t = template[taps + i];
                if comptime!(difference) {
                    row += (v - t) * (v - t);
                } else {
                    row += (v - mean) * t;
                }
            }
            sum += row;
        }
        if resume != 0u32 {
            sum += output[at];
        }
        output[at] = sum;
    }

    /// Add the squares of one plane to `sums`, `[height, width, 2]`: the sum
    /// of the squares of a window, and that of the squared deviations if
    /// `centred`.
    #[cube(launch_unchecked)]
    pub fn add_plane_kernel(
        grid: Grid,
        windows: &Tensor<f32>,
        sums: &mut Tensor<f32>,
        num_windows: usize,
        count: f32,
        resume: u32,
        #[comptime] centred: bool,
    ) {
        let at = grid.unit();
        if at < num_windows {
            let mean = windows[at * 2];
            let spread = windows[at * 2 + 1];
            let mut square = spread + mean * mean * count;
            let mut diff = square;
            if comptime!(centred) {
                diff = spread;
            }
            if resume != 0u32 {
                square += sums[at * 2];
                diff += sums[at * 2 + 1];
            }
            sums[at * 2] = square;
            sums[at * 2 + 1] = diff;
        }
    }

    /// `cpu::template_match::normalise` in `f32`, in place. `otherwise` is the
    /// score of a window that cannot be normalised.
    #[cube(launch_unchecked)]
    pub fn normalise_kernel(
        grid: Grid,
        sums: &Tensor<f32>,
        scores: &mut Tensor<f32>,
        num_windows: usize,
        norm: f32,
        otherwise: f32,
    ) {
        let at = grid.unit();
        if at < num_windows {
            let score = scores[at];
            let square = sums[at * 2];
            let diff = sums[at * 2 + 1];
            let mut scale = 0.0f32;
            if diff > min(0.5f32, 10.0f32 * f32::EPSILON * square) {
                scale = diff.sqrt() * norm;
            }
            let mut out = otherwise;
            if score.abs() < scale {
                out = score / scale;
            } else if score.abs() < scale * 1.125f32 {
                out = select(score > 0.0f32, 1.0f32, -1.0f32);
            }
            scores[at] = out;
        }
    }
}

/// `cv2.matchTemplate`, every method.
///
/// * `image`, `template`: `[height, width]` or planar
///   `[channels, height, width]`, the same number of channels
///
/// Returns `[height - template height + 1, width - template width + 1]`
/// scores. As in OpenCV they add up over the channels, and the normalised
/// methods have its rules for windows and templates without contrast; see
/// [`crate::cpu::template_match`].
///
/// # Example
///
/// ```
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::context::TemplateMatchMethod;
/// use cv_hal::gpu_kernels::cubecl_features::match_template;
/// use cv_hal::gpu_kernels::cubecl_proto::{tensor_from_slice, tensor_to_slice};
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&cubecl::Device::Wgpu(Default::default()));
/// let image = tensor_from_slice(ctx.client(), &[1.0, 5.0, 7.0, 2.0], vec![1, 4])?;
/// let template = tensor_from_slice(ctx.client(), &[5.0, 7.0], vec![1, 2])?;
///
/// let scores = match_template(&ctx, &image, &template, TemplateMatchMethod::SqDiff)?;
/// assert_eq!(tensor_to_slice(ctx.client(), &scores)?, [20.0, 0.0, 29.0]);
/// # Ok(())
/// # }
/// ```
pub fn match_template(
    ctx: &AdvancedContext,
    image: &TensorHandle,
    template: &TensorHandle,
    method: TemplateMatchMethod,
) -> crate::Result<TensorHandle> {
    use TemplateMatchMethod::{Ccoeff, CcoeffNormed, SqDiff, SqDiffNormed};

    let client = ctx.client();
    let (c, h, w) = expect_planes(image, "match_template image")?;
    let (tc, th, tw) = expect_planes(template, "match_template template")?;
    if c * h * w == 0 || tc * th * tw == 0 {
        return Err(crate::Error::InvalidInput(format!(
            "match_template: empty image {:?} or template {:?}",
            image.shape(),
            template.shape()
        )));
    }
    if tc != c {
        return Err(crate::Error::InvalidInput(format!(
            "match_template: the image has {c} channels, the template {tc}"
        )));
    }
    if th > h || tw > w {
        return Err(crate::Error::InvalidInput(format!(
            "match_template: the template ({tw}x{th}) is larger than the image ({w}x{h})"
        )));
    }
    let (out_h, out_w) = (h - th + 1, w - tw + 1);

    let taps: Vec<f64> = proto::tensor_to_slice(client, template)?
        .into_iter()
        .map(f64::from)
        .collect();
    let terms = TemplateTerms::new(&taps, c, th * tw, method);
    if terms.constant_ccoeff_normed {
        let ones = vec![1.0; out_h * out_w];
        return proto::tensor_from_slice(client, &ones, vec![out_h, out_w]);
    }
    let taps: Vec<f32> = terms.corr_template.iter().map(|&v| v as f32).collect();
    let taps = proto::tensor_from_slice(client, &taps, vec![c, th, tw])?;

    let normed = is_normed(method);
    let centre = matches!(method, Ccoeff | CcoeffNormed);
    let difference = matches!(method, SqDiff | SqDiffNormed);
    let image = proto::packed(client, image);
    let output = proto::empty(client, vec![out_h, out_w], f32_storage());
    let sums = if normed {
        proto::empty(client, vec![out_h, out_w, 2], f32_storage())
    } else {
        proto::empty(client, vec![1], f32_storage())
    };

    for plane in 0..c {
        let windows = if normed || centre {
            window_statistics(client, &image, plane, (h, w), (th, tw))
        } else {
            proto::empty(client, vec![1], f32_storage())
        };
        if normed {
            let centred = method == CcoeffNormed;
            launch::run(
                client,
                Kernel::new("template::add_plane_kernel").variant(centred.into()),
                1,
                cubes_for(out_h * out_w),
                |cubes, grid| unsafe {
                    template::add_plane_kernel::launch_unchecked(
                        client,
                        cubes,
                        CubeDim::new_1d(CUBE_DIM),
                        grid,
                        windows.clone().into_arg(),
                        sums.clone().into_arg(),
                        out_h * out_w,
                        (th * tw) as f32,
                        (plane > 0).into(),
                        centred,
                    )
                },
            );
        }

        let pass = ITEMS_PER_PASS as usize;
        for left in (0..tw).step_by(pass) {
            let right = tw.min(left + pass);
            let rows = (pass / (right - left)).max(1);
            for top in (0..th).step_by(rows) {
                let bottom = th.min(top + rows);
                launch::run(
                    client,
                    Kernel::new("template::correlate_kernel")
                        .variant((u64::from(difference) << 1) | u64::from(centre)),
                    (bottom - top) * (right - left),
                    image_cubes(out_h, out_w, PIXEL_EDGE),
                    |cubes, grid| unsafe {
                        template::correlate_kernel::launch_unchecked(
                            client,
                            cubes,
                            CubeDim::new_2d(PIXEL_EDGE as u32, PIXEL_EDGE as u32),
                            grid,
                            image.clone().into_arg(),
                            taps.clone().into_arg(),
                            windows.clone().into_arg(),
                            output.clone().into_arg(),
                            plane * h * w,
                            w,
                            plane * th * tw,
                            tw,
                            out_w,
                            out_h,
                            top,
                            bottom,
                            left,
                            right,
                            (plane + left + top > 0).into(),
                            difference,
                            centre,
                        )
                    },
                );
            }
        }
    }

    if normed {
        launch::run(
            client,
            Kernel::new("template::normalise_kernel"),
            1,
            cubes_for(out_h * out_w),
            |cubes, grid| unsafe {
                template::normalise_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(CUBE_DIM),
                    grid,
                    sums.clone().into_arg(),
                    output.clone().into_arg(),
                    out_h * out_w,
                    terms.norm as f32,
                    if difference { 1.0 } else { 0.0 },
                )
            },
        );
    }
    Ok(output)
}

/// Mean and sum of squared deviations of every `th x tw` window of a plane of
/// a packed image, first along the rows and then down the columns.
fn window_statistics(
    client: &Client,
    image: &TensorHandle,
    plane: usize,
    (h, w): (usize, usize),
    (th, tw): (usize, usize),
) -> TensorHandle {
    let out_w = w - tw + 1;
    let along = |vertical: bool, input: &TensorHandle| {
        let (rows, window, stride, weight) = if vertical {
            (h - th + 1, th, out_w, tw as f32)
        } else {
            (h, tw, w, 1.0)
        };
        let output = proto::empty(client, vec![rows, out_w, 2], f32_storage());
        for from in (0..window).step_by(ITEMS_PER_PASS as usize) {
            let to = window.min(from + ITEMS_PER_PASS as usize);
            launch::run(
                client,
                Kernel::new("template::window_kernel").variant(vertical.into()),
                to - from,
                image_cubes(rows, out_w, PIXEL_EDGE),
                |cubes, grid| unsafe {
                    template::window_kernel::launch_unchecked(
                        client,
                        cubes,
                        CubeDim::new_2d(PIXEL_EDGE as u32, PIXEL_EDGE as u32),
                        grid,
                        input.clone().into_arg(),
                        output.clone().into_arg(),
                        if vertical { 0 } else { plane * h * w },
                        stride,
                        out_w,
                        rows,
                        weight,
                        from,
                        to,
                        vertical,
                    )
                },
            );
        }
        output
    };
    along(true, &along(false, image))
}

// ============================================================================
// Stereo block matching
// ============================================================================

/// Largest block edge of [`stereo_match`]: the sums a tile of one pixel needs
/// then fit in shared memory.
const STEREO_MAX_BLOCK: usize = SHARED_WORDS;

/// Four-byte values in the workgroup storage WebGPU guarantees.
const SHARED_WORDS: usize = 4096;

/// Disparity of a pixel that matches nothing.
const NO_DISPARITY: f32 = -1.0;

/// How the cubes of [`stereo::block_kernel`] work for a block edge.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct StereoTile {
    /// Edge of the tile of output pixels of a cube, which has a unit for each.
    edge: usize,
    /// Whether the differences go through shared memory, not only their sums
    /// along the rows.
    staged: bool,
}

impl StereoTile {
    fn new(block: usize) -> Self {
        let sums = |edge: usize| (edge + block.max(1) - 1) * edge;
        let staged = |edge: usize| (edge + block.max(1) - 1).pow(2) + sums(edge);
        if staged(PIXEL_EDGE) <= SHARED_WORDS {
            return Self {
                edge: PIXEL_EDGE,
                staged: true,
            };
        }
        let mut edge = PIXEL_EDGE;
        while sums(edge) > SHARED_WORDS {
            edge /= 2;
        }
        Self {
            edge,
            staged: false,
        }
    }
}

mod stereo {
    use super::*;

    /// Disparity of the least sum of absolute differences over a block, the
    /// first one among equals, for a tile per cube.
    ///
    /// For each disparity the cube finds the differences around its tile, then
    /// their sums along the rows, then down the columns, so a pixel costs two
    /// block edges and not a whole block. Nothing is ever subtracted from a
    /// sum: equal blocks have equal costs, whatever is next to them.
    ///
    /// One launch tries `count` disparities from `first` on. With `resume`,
    /// `costs` and `output` hold the best of those before.
    #[cube(launch_unchecked)]
    pub fn block_kernel(
        grid: Grid,
        left: &Tensor<f32>,
        right: &Tensor<f32>,
        costs: &mut Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        first: i32,
        count: i32,
        resume: u32,
        #[comptime] block: usize,
        #[comptime] tile: StereoTile,
    ) {
        let edge = comptime!(tile.edge);
        let units = comptime!(tile.edge * tile.edge);
        let half = comptime!((block / 2) as i32);
        // Edge of the region under the blocks of the tile.
        let reach = comptime!(tile.edge + if block == 0 { 1 } else { block } - 1);
        let unit = UNIT_POS as usize;
        let ox = (grid.cube_x() as usize * edge) as i32;
        let oy = (grid.cube_y() as usize * edge) as i32;
        let x = ox + (unit % edge) as i32;
        let y = oy + (unit / edge) as i32;
        let live = x < width && y < height;
        let whole = x >= half && x + half < width && y >= half && y + half < height;
        let mut best = f32::MAX.runtime();
        let mut found = NO_DISPARITY.runtime();
        if live && resume != 0u32 {
            best = costs[(y * width + x) as usize];
            found = output[(y * width + x) as usize];
        }

        let staged_words = comptime!(if tile.staged { reach * reach } else { 1 });
        let mut differences = Shared::<[f32]>::new_slice(staged_words);
        let mut sums = Shared::<[f32]>::new_slice(comptime!(reach * tile.edge));
        for k in 0..count {
            let d = first + k;
            if comptime!(tile.staged) {
                let mut i = unit;
                while i < comptime!(reach * reach) {
                    let sx = ox - half + (i % reach) as i32;
                    let sy = pixels::replicate(oy - half + (i / reach) as i32, height) * width;
                    let l = left[(sy + pixels::replicate(sx, width)) as usize];
                    let r = right[(sy + pixels::replicate(sx - d, width)) as usize];
                    differences[i] = (l - r).abs();
                    i += units;
                }
                sync_cube();
            }

            let mut i = unit;
            while i < comptime!(reach * tile.edge) {
                let mut sum = 0.0f32;
                if comptime!(tile.staged) {
                    let from = (i / edge) * reach + i % edge;
                    for t in 0..block {
                        sum += differences[from + t];
                    }
                } else {
                    let sy = pixels::replicate(oy - half + (i / edge) as i32, height) * width;
                    for t in 0..block as i32 {
                        let sx = ox - half + (i % edge) as i32 + t;
                        let l = left[(sy + pixels::replicate(sx, width)) as usize];
                        let r = right[(sy + pixels::replicate(sx - d, width)) as usize];
                        sum += (l - r).abs();
                    }
                }
                sums[i] = sum;
                i += units;
            }
            sync_cube();

            // The block has to lie inside the right image as well.
            if whole && x - d >= half && x - d + half < width {
                let mut cost = 0.0f32;
                for t in 0..block {
                    cost += sums[unit + t * edge];
                }
                if cost < best {
                    best = cost;
                    found = d as f32;
                }
            }
            sync_cube();
        }

        if live {
            costs[(y * width + x) as usize] = best;
            output[(y * width + x) as usize] = found;
        }
    }
}

/// Disparities of a rectified stereo pair by block matching on the sum of
/// absolute differences, as [`crate::context::ComputeContext::stereo_match`]
/// on the CPU backend.
///
/// * `left`, `right`: `[height, width]`
///
/// A pixel at `x` in the left image matches one at `x - disparity` in the right
/// one. Of equal costs the smallest disparity wins; if the pixels are no
/// integers, costs may be equal but for the rounding of their sums, and then
/// either can win. Pixels whose block does not fit in the images for any
/// disparity get -1.
///
/// Blocks over 4096 pixels are `NotSupported`, and so is semi-global matching:
/// see [`cubecl_stereo_sgm::stereo_sgm`](crate::gpu_kernels::cubecl_stereo_sgm::stereo_sgm).
pub fn stereo_match(
    ctx: &AdvancedContext,
    left: &TensorHandle,
    right: &TensorHandle,
    params: &StereoMatchParams,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (h, w) = expect_gray(left, "stereo_match left image")?;
    if expect_gray(right, "stereo_match right image")? != (h, w) {
        return Err(crate::Error::InvalidInput(format!(
            "stereo_match: the images {:?} and {:?} differ in size",
            left.shape(),
            right.shape()
        )));
    }
    if params.method == StereoMatchMethod::SemiGlobalMatching {
        return Err(crate::Error::NotSupported(
            "stereo_match does block matching only; see cubecl_stereo_sgm::stereo_sgm".into(),
        ));
    }
    let block = params.block_size;
    if block > STEREO_MAX_BLOCK {
        return Err(crate::Error::NotSupported(format!(
            "stereo_match takes blocks up to {STEREO_MAX_BLOCK}, got {block}"
        )));
    }
    let output = proto::empty(client, left.shape().clone(), f32_storage());
    if h * w == 0 {
        return Ok(output);
    }
    let left = proto::packed(client, left);
    let right = proto::packed(client, right);
    let costs = proto::empty(client, vec![h, w], f32_storage());

    // No other disparity leaves a pixel of the row in both images.
    let widest = w as i64 - 1;
    let from = i64::from(params.min_disparity).max(-widest);
    let to = (i64::from(params.min_disparity) + i64::from(params.num_disparities)).min(widest + 1);
    let to = to.max(from);
    let tile = StereoTile::new(block);
    // Values a unit reads for each disparity.
    let each = block.max(1) * (2 + block / tile.edge);
    let pass = (ITEMS_PER_PASS as usize / each).max(1);
    let mut first = from;
    loop {
        let count = (to - first).min(pass as i64);
        launch::run(
            client,
            Kernel::new("stereo::block_kernel").variant(block as u64),
            count as usize,
            image_cubes(h, w, tile.edge),
            |cubes, grid| unsafe {
                stereo::block_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d((tile.edge * tile.edge) as u32),
                    grid,
                    left.clone().into_arg(),
                    right.clone().into_arg(),
                    costs.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    first as i32,
                    count as i32,
                    (first > from).into(),
                    block,
                    tile,
                )
            },
        );
        first += count;
        if first >= to {
            break;
        }
    }
    Ok(output)
}

// ============================================================================
// Hough transforms
// ============================================================================

/// Room for votes too close to call, at first: at 1080p about one in 500 is.
fn doubtful_capacity(votes: usize) -> usize {
    (votes / 128).clamp(1 << 16, 1 << 22)
}

mod hough {
    use super::*;

    /// Most by which a position found on the GPU can be off, relative to the
    /// size of its terms: `shaders/hough.wgsl` has the reasoning. Those that
    /// round differently within that are left to the host.
    const DOUBT: f32 = 9.536_743e-7;

    #[cube(launch_unchecked)]
    pub fn clear_kernel(grid: Grid, output: &mut Tensor<u32>, len: usize) {
        let at = grid.unit();
        if at < len {
            output[at] = 0u32;
        }
    }

    /// Votes of the edge pixels for the lines through them, one unit per pixel.
    ///
    /// `edges` is `[edges, 2]`, the first value being the pixel index. `turns`
    /// holds the cosine and sine of every angle over the size of a bin. A vote
    /// that may fall into either of two bins goes to the list `doubtful` as
    /// `(pixel, angle)`, and `num_doubtful` counts these beyond `capacity` too.
    ///
    /// One launch takes the angles `from..to`.
    #[cube(launch_unchecked)]
    pub fn lines_kernel(
        grid: Grid,
        edges: &Tensor<u32>,
        turns: &Tensor<f32>,
        votes: &Tensor<Atomic<u32>>,
        doubtful: &mut Tensor<u32>,
        num_doubtful: &Tensor<Atomic<u32>>,
        num_edges: usize,
        width: u32,
        num_bins: i32,
        centre: i32,
        from: u32,
        to: u32,
        capacity: u32,
    ) {
        let at = grid.unit();
        if at >= num_edges {
            terminate!();
        }
        let pixel = edges[at * 2];
        let x = (pixel % width) as f32;
        let y = (pixel / width) as f32;
        for angle in from..to {
            let a = x * turns[angle as usize * 2];
            let b = y * turns[angle as usize * 2 + 1];
            let position = a + b;
            let whole = position.floor();
            let rest = position - whole;
            if (rest - 0.5f32).abs() <= (a.abs() + b.abs()) * DOUBT {
                let slot = num_doubtful[0].fetch_add(1u32);
                if slot < capacity {
                    doubtful[slot as usize * 2] = pixel;
                    doubtful[slot as usize * 2 + 1] = angle;
                }
            } else {
                let bin = whole as i32 + select(rest > 0.5f32, 1, 0) + centre;
                if bin >= 0 && bin < num_bins {
                    votes[angle as usize * num_bins as usize + bin as usize].fetch_add(1u32);
                }
            }
        }
    }

    /// Votes of the edge pixels for the centres of circles through them, one unit
    /// per edge pixel and `from..to` of the radii.
    ///
    /// `rays` holds `[x, y, step x, step y]` for each, the position in the grid
    /// of `width x height` cells and the step per pixel of radius, in 1024ths of
    /// a cell. A ray goes both ways and ends where it leaves the grid.
    #[cube(launch_unchecked)]
    pub fn centres_kernel(
        grid: Grid,
        rays: &Tensor<u32>,
        votes: &Tensor<Atomic<u32>>,
        num_edges: usize,
        width: u32,
        height: u32,
        from: i32,
        to: i32,
    ) {
        let own = grid.unit();
        if own >= num_edges {
            terminate!();
        }
        let start_x = i32::reinterpret(rays[own * 4]);
        let start_y = i32::reinterpret(rays[own * 4 + 1]);
        let along_x = i32::reinterpret(rays[own * 4 + 2]);
        let along_y = i32::reinterpret(rays[own * 4 + 3]);
        #[unroll]
        for side in 0..2 {
            let step_x = select(side == 0, along_x, -along_x);
            let step_y = select(side == 0, along_y, -along_y);
            let mut x = start_x + step_x * from;
            let mut y = start_y + step_y * from;
            let mut r = from;
            while r < to {
                // Negative ones become large.
                let col = u32::reinterpret(x >> 10);
                let row = u32::reinterpret(y >> 10);
                if col < width && row < height {
                    votes[(row * width + col) as usize].fetch_add(1u32);
                    r += 1;
                } else {
                    // Outside, and there is no way back.
                    r = to;
                }
                x += step_x;
                y += step_y;
            }
        }
    }

    /// Gather the cells that can be centres, as `(cell, votes)`: more votes than
    /// `threshold` and a maximum of the row and the column, the first of equal
    /// ones. Those of the first row and column never are.
    #[cube(launch_unchecked)]
    pub fn peaks_kernel(
        grid: Grid,
        votes: &Tensor<u32>,
        count: &Tensor<Atomic<u32>>,
        peaks: &mut Tensor<u32>,
        width: usize,
        height: usize,
        threshold: u32,
    ) {
        let at = grid.unit();
        if at >= width * height {
            terminate!();
        }
        let own = votes[at];
        if own <= threshold {
            terminate!();
        }
        let x = at % width;
        let y = at / width;
        if x > 0 && y > 0 && own > votes[at - 1] && own > votes[at - width] {
            let mut beaten = false;
            if x + 1 < width {
                beaten = own < votes[at + 1];
            }
            if y + 1 < height {
                beaten = beaten || own < votes[at + width];
            }
            if !beaten {
                let slot = count[0].fetch_add(1u32) as usize * 2;
                peaks[slot] = at as u32;
                peaks[slot + 1] = own;
            }
        }
    }

    /// The product rounded to an `f32`: a compiler may merge it with what
    /// follows into one operation, but it cannot see through a mask that comes
    /// from the host.
    #[cube]
    fn rounded(v: f32, all_bits: u32) -> f32 {
        f32::reinterpret(u32::reinterpret(v) & all_bits)
    }

    /// Count the edge pixels in every bin of distance around the centres, one
    /// cube per centre.
    ///
    /// `edges` is `[edges, 2]`, the positions by row. `centres` is
    /// `[centres, 4]`: the bits of the position, and the edges in the rows that
    /// the largest circle reaches, of which this launch looks at the
    /// `from..to`th. `bin_starts` has the least squared distance of every bin,
    /// so that the result does not depend on how exact the square root is, and
    /// `scale` is the number of bins per pixel.
    #[cube(launch_unchecked)]
    pub fn distances_kernel(
        grid: Grid,
        edges: &Tensor<f32>,
        centres: &Tensor<u32>,
        bin_starts: &Tensor<f32>,
        counts: &Tensor<Atomic<u32>>,
        num_centres: usize,
        num_bins: i32,
        min_radius: f32,
        max_radius: f32,
        scale: f32,
        from: u32,
        to: u32,
        all_bits: u32,
    ) {
        let own = grid.cube();
        if own >= num_centres {
            terminate!();
        }
        let cx = f32::reinterpret(centres[own * 4]);
        let cy = f32::reinterpret(centres[own * 4 + 1]);
        let first = centres[own * 4 + 2];
        let end = min(centres[own * 4 + 3], first + to);
        let least = rounded(min_radius * min_radius, all_bits);
        let most = rounded(max_radius * max_radius, all_bits);
        let mut at = first + from + UNIT_POS;
        while at < end {
            let dx = cx - edges[at as usize * 2];
            let dy = cy - edges[at as usize * 2 + 1];
            let square = rounded(dx * dx, all_bits) + rounded(dy * dy, all_bits);
            if square >= least && square <= most {
                let near = (square.sqrt() - min_radius) * scale;
                let mut bin = clamp((near + 0.5f32) as i32, 0, num_bins - 1);
                while bin < num_bins - 1 && square >= bin_starts[bin as usize + 1] {
                    bin += 1;
                }
                while bin > 0 && square < bin_starts[bin as usize] {
                    bin -= 1;
                }
                counts[own * num_bins as usize + bin as usize].fetch_add(1u32);
            }
            at += CUBE_DIM;
        }
    }

    /// The best radius for every centre, one unit each, and the number of edge
    /// pixels it has: `(edge pixels, bits of the radius)` from row `base` on.
    ///
    /// That is the stretch of ten bins with the most for its length. `radii`
    /// has the radius of a circle by its last bin. Clears `counts` for the next
    /// centres.
    #[cube(launch_unchecked)]
    pub fn best_kernel(
        grid: Grid,
        counts: &mut Tensor<u32>,
        radii: &Tensor<f32>,
        output: &mut Tensor<u32>,
        num_centres: usize,
        num_bins: usize,
        base: usize,
        all_bits: u32,
    ) {
        let own = grid.unit();
        if own >= num_centres {
            terminate!();
        }
        let start = own * num_bins;
        let mut score = 0u32;
        let mut radius = 0.0f32;
        // The first bin never ends a circle.
        let mut last = num_bins as i32 - 1;
        while last > 0 {
            if counts[start + last as usize] == 0u32 {
                last -= 1;
            } else {
                let from = max(last - 9, 0);
                let mut count = 0u32;
                for bin in from..last + 1 {
                    count += counts[start + bin as usize];
                }
                let r = radii[last as usize];
                let gain = rounded(count as f32 * radius, all_bits);
                let have = rounded(score as f32 * r, all_bits);
                if gain >= have || (radius == 0.0f32 && count >= score) {
                    score = count;
                    radius = r;
                }
                // The bin before the stretch is left out, as in OpenCV.
                last = from - 2;
            }
        }
        for bin in 0..num_bins {
            counts[start + bin] = 0u32;
        }
        output[(base + own) * 2] = score;
        output[(base + own) * 2 + 1] = u32::reinterpret(radius);
    }
}

/// The positive pixels of a packed image that is not empty: `[count, 2]`, the
/// first value being the index, and their number.
fn edge_pixels(
    client: &Client,
    image: &TensorHandle,
    num_pixels: usize,
) -> crate::Result<(TensorHandle, usize)> {
    let (count, _, points) = launch_compact(client, image, num_pixels, num_pixels);
    let count = proto::tensor_to_slice_u32(client, &count)?[0] as usize;
    Ok((points, count))
}

/// A `u32` tensor of zeros, of `len > 0` values.
fn zeros(client: &Client, len: usize) -> TensorHandle {
    let output = proto::empty(client, vec![len], u32_storage());
    launch::run(
        client,
        Kernel::new("hough::clear_kernel"),
        1,
        cubes_for(len),
        |cubes, grid| unsafe {
            hough::clear_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                output.clone().into_arg(),
                len,
            )
        },
    );
    output
}

/// The number of `u32` votes `sizes` multiply to, if a buffer can hold them.
fn accumulator_len(client: &Client, what: &str, sizes: &[usize]) -> crate::Result<usize> {
    let most = client.properties().memory.max_page_size.min(1 << 31) as usize / 4;
    sizes
        .iter()
        .try_fold(1usize, |len, &size| len.checked_mul(size))
        .filter(|&len| len <= most)
        .ok_or_else(|| {
            crate::Error::InvalidInput(format!("{what}: an accumulator of {sizes:?} is too large"))
        })
}

/// Lines through the edge pixels of an image, with the layout, the votes and
/// the peak rule of [`crate::cpu::hough_standard`], which are those of
/// `cv2.HoughLines`.
///
/// * `input`: `[height, width]`; a pixel above 0 is an edge
/// * `rho`, `theta`: size of a bin in pixels and in radians
/// * `threshold`: a line needs more votes than that
///
/// Returns the lines by votes, the most first, exactly as the CPU backend.
///
/// # Example
///
/// ```
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::gpu_kernels::cubecl_features::{canny, hough_lines};
/// use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&cubecl::Device::Wgpu(Default::default()));
/// // Dark on the left, bright from column 12 on.
/// let pixels: Vec<f32> = (0..900).map(|i| if i % 30 < 12 { 0.0 } else { 200.0 }).collect();
/// let image = tensor_from_slice(ctx.client(), &pixels, vec![30, 30])?;
///
/// let edges = canny(&ctx, &image, 50.0, 100.0, false)?;
/// let lines = hough_lines(&ctx, &edges, 1.0, 1f32.to_radians(), 25)?;
/// assert!((lines[0].rho - 12.0).abs() <= 1.0);
/// assert_eq!((lines[0].theta, lines[0].score), (0.0, 30));
/// # Ok(())
/// # }
/// ```
pub fn hough_lines(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    rho: f32,
    theta: f32,
    threshold: u32,
) -> crate::Result<Vec<HoughLine>> {
    let client = ctx.client();
    let (h, w) = expect_gray(input, "hough_lines input")?;
    if h * w == 0 {
        return Ok(Vec::new());
    }
    let layout = HoughLayout::new(w, h, rho, theta);
    let (num_rho, num_theta) = (layout.num_rho, layout.num_theta);
    let len = accumulator_len(client, "hough_lines", &[num_theta, num_rho])?;
    let (edges, num_edges) = edge_pixels(client, input, h * w)?;
    if num_edges == 0 {
        return Ok(Vec::new());
    }

    let (cos, sin) = layout.trig_tables();
    let turns: Vec<f32> = cos
        .iter()
        .zip(&sin)
        .flat_map(|(&c, &s)| [c / layout.rho, s / layout.rho])
        .collect();
    let turns = proto::tensor_from_slice(client, &turns, vec![num_theta, 2])?;

    let mut capacity = doubtful_capacity(num_edges.saturating_mul(num_theta));
    let (votes, doubtful) = loop {
        let votes = zeros(client, len);
        let doubtful = proto::empty(client, vec![capacity, 2], u32_storage());
        let count = u32_tensor(client, vec![0], vec![1]);
        for from in (0..num_theta).step_by(ITEMS_PER_PASS as usize) {
            let to = num_theta.min(from + ITEMS_PER_PASS as usize);
            launch::run(
                client,
                Kernel::new("hough::lines_kernel"),
                to - from,
                cubes_for(num_edges),
                |cubes, grid| unsafe {
                    hough::lines_kernel::launch_unchecked(
                        client,
                        cubes,
                        CubeDim::new_1d(CUBE_DIM),
                        grid,
                        edges.clone().into_arg(),
                        turns.clone().into_arg(),
                        votes.clone().into_arg(),
                        doubtful.clone().into_arg(),
                        count.clone().into_arg(),
                        num_edges,
                        w as u32,
                        num_rho as i32,
                        layout.rho_center as i32,
                        from as u32,
                        to as u32,
                        capacity as u32,
                    )
                },
            );
        }
        let count = proto::tensor_to_slice_u32(client, &count)?[0] as usize;
        if count <= capacity {
            break (votes, read_prefix(client, &doubtful, 2 * count)?);
        }
        capacity = count;
    };

    let mut votes = proto::tensor_to_slice_u32(client, &votes)?;
    for &[pixel, angle] in doubtful.as_chunks::<2>().0 {
        let (pixel, t) = (pixel as usize, angle as usize);
        let bin = layout.bin(pixel % w, pixel / w, cos[t], sin[t]);
        if let Some(i) = layout.index(t, bin) {
            votes[i] += 1;
        }
    }
    Ok(layout.peaks(&votes, threshold))
}

/// The first `len` values of a contiguous `u32` tensor.
fn read_prefix(client: &Client, tensor: &TensorHandle, len: usize) -> crate::Result<Vec<u32>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let handle = tensor.handle.clone();
    let part = handle.offset_end(((tensor.shape().iter().product::<usize>() - len) * 4) as u64);
    proto::tensor_to_slice_u32(
        client,
        &TensorHandle::new_contiguous(vec![len], part, u32_storage()),
    )
}

/// List entries that are read along with their number. More take another read.
const FIRST_READ: usize = 1 << 15;

/// A list that a kernel fills in any order: how many entries it has, and the
/// entries, two words each.
struct PairList {
    count: TensorHandle,
    pairs: TensorHandle,
}

impl PairList {
    /// Room for `capacity > 0` entries.
    fn new(client: &Client, capacity: usize) -> crate::Result<Self> {
        accumulator_len(client, "hough_circles", &[capacity, 2])?;
        Ok(Self {
            count: u32_tensor(client, vec![0], vec![1]),
            pairs: proto::empty(client, vec![capacity, 2], u32_storage()),
        })
    }

    fn read(self, client: &Client) -> crate::Result<Vec<[u32; 2]>> {
        let read = |handles| {
            client
                .read(handles)
                .map_err(|e| crate::Error::RuntimeError(format!("cubecl readback failed: {e:?}")))
        };
        let capacity = self.pairs.shape()[0];
        let prefix = |len: usize| {
            let rest = (capacity - len) * std::mem::size_of::<[u32; 2]>();
            self.pairs.handle.clone().offset_end(rest as u64)
        };
        let ahead = capacity.min(FIRST_READ);
        let mut bytes = read(vec![self.count.handle, prefix(ahead)])?;
        let len = bytemuck::pod_read_unaligned::<u32>(&bytes[0][..4]) as usize;
        if len > ahead {
            bytes[1] = read(vec![prefix(len)])?.swap_remove(0);
        }
        Ok(bytemuck::pod_collect_to_vec(&bytes[1][..len * 8]))
    }
}

/// Counts of edge pixels by distance that [`hough_circles`] keeps at once,
/// 8 MiB.
const MAX_COUNTS: usize = 1 << 21;

/// [`hough_circles_gradient`] with the parameters of
/// [`crate::context::ComputeContext::hough_circles`]: whole radii, votes that a
/// circle must exceed, and otherwise the defaults of [`HoughCirclesParams`].
///
/// # Errors
///
/// A radius that is negative or NaN, or an `input` that is no `[height, width]`
/// image of `f32`.
pub fn hough_circles(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    min_radius: f32,
    max_radius: f32,
    threshold: u32,
) -> crate::Result<Vec<HoughCircle>> {
    let params = HoughCirclesParams::with_radii(min_radius, max_radius, threshold)?;
    hough_circles_gradient(ctx, input, &params)
}

/// Circles in a gray image, exactly as `cv2.HoughCircles(.., HOUGH_GRADIENT, ..)`
/// and [`crate::cpu::hough_gradient::hough_circles`] find them, the strongest
/// first.
///
/// * `input`: `[height, width]`, rounded and saturated to 8 bits first. A pixel
///   that is infinite or NaN, or next to one, is no edge
///
/// The GPU does what grows with the image, the votes and the radii. The host
/// follows the edges, works out their directions with the arithmetic of the CPU
/// backend, and sorts the circles.
///
/// # Errors
///
/// More than one channel, a `dp` or `min_dist` that is not positive, or an
/// image too large for the buffers of the device.
///
/// # Example
///
/// ```
/// use cv_hal::context::HoughCirclesParams;
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::gpu_kernels::cubecl_features::hough_circles_gradient;
/// use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&cubecl::Device::Wgpu(Default::default()));
/// // A disk of radius 14 around (30, 40).
/// let inside = |i: usize| ((i % 64) as i32 - 30).pow(2) + ((i / 64) as i32 - 40).pow(2) <= 196;
/// let pixels: Vec<f32> = (0..64 * 64).map(|i| if inside(i) { 255.0 } else { 0.0 }).collect();
/// let image = tensor_from_slice(ctx.client(), &pixels, vec![64, 64])?;
///
/// let params = HoughCirclesParams {
///     acc_threshold: 12,
///     min_radius: 5,
///     max_radius: 30,
///     ..Default::default()
/// };
/// let circles = hough_circles_gradient(&ctx, &image, &params)?;
/// assert_eq!(circles.len(), 1);
/// assert_eq!((circles[0].cx, circles[0].cy, circles[0].r), (30.5, 40.5, 14.7));
/// # Ok(())
/// # }
/// ```
pub fn hough_circles_gradient(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    params: &HoughCirclesParams,
) -> crate::Result<Vec<HoughCircle>> {
    let client = ctx.client();
    let (h, w) = expect_gray(input, "hough_circles input")?;
    // There is none without pixels.
    let Some(plan) = Plan::new(params, w, h)? else {
        return Ok(Vec::new());
    };
    let edges = Edges::new(edge_candidates(client, input, (h, w), &plan)?, &plan);
    if edges.places.is_empty() {
        return Ok(Vec::new());
    }
    let centres = circle_centres(client, &edges, &plan)?;
    if centres.is_empty() || plan.num_bins < 2 {
        return Ok(Vec::new());
    }
    Ok(plan.strongest(best_circles(client, &edges, &centres, &plan)?))
}

/// The pixels that Canny keeps before it follows the edges.
fn edge_candidates(
    client: &Client,
    input: &TensorHandle,
    (h, w): (usize, usize),
    plan: &Plan,
) -> crate::Result<Vec<Candidate>> {
    let list = PairList::new(client, h * w)?;
    let input = proto::packed(client, input);
    let threshold = |t: i64| t.clamp(i32::MIN.into(), i32::MAX.into()) as i32;
    launch::run(
        client,
        Kernel::new("edges::candidates_kernel"),
        1,
        image_cubes(h, w, CANNY_TILE),
        |cubes, grid| unsafe {
            edges::candidates_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(TILE_UNITS as u32),
                grid,
                input.clone().into_arg(),
                list.count.clone().into_arg(),
                list.pairs.clone().into_arg(),
                w as i32,
                h as i32,
                threshold(plan.canny.0),
                threshold(plan.canny.1),
            )
        },
    );
    list.read(client)
}

/// The cells that can be centres.
fn circle_centres(client: &Client, edges: &Edges, plan: &Plan) -> crate::Result<Vec<u32>> {
    let num_edges = edges.rays.len();
    let num_cells = accumulator_len(client, "hough_circles", &[plan.cols, plan.rows])?;
    let votes = zeros(client, num_cells);
    let rays = bytemuck::cast_slice(&edges.rays).to_vec();
    let rays = u32_tensor(client, rays, vec![num_edges, 4]);
    let radii = plan.min_radius..plan.max_radius + 1;
    for from in radii.clone().step_by(ITEMS_PER_PASS as usize) {
        let to = radii.end.min(from + ITEMS_PER_PASS as i32);
        launch::run(
            client,
            Kernel::new("hough::centres_kernel"),
            (to - from) as usize,
            cubes_for(num_edges),
            |cubes, grid| unsafe {
                hough::centres_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(CUBE_DIM),
                    grid,
                    rays.clone().into_arg(),
                    votes.clone().into_arg(),
                    num_edges,
                    plan.cols as u32,
                    plan.rows as u32,
                    from,
                    to,
                )
            },
        );
    }

    // No two maxima of a row are next to each other.
    let list = PairList::new(client, plan.cols.div_ceil(2) * plan.rows)?;
    launch::run(
        client,
        Kernel::new("hough::peaks_kernel"),
        1,
        cubes_for(num_cells),
        |cubes, grid| unsafe {
            hough::peaks_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                votes.clone().into_arg(),
                list.count.clone().into_arg(),
                list.pairs.clone().into_arg(),
                plan.cols,
                plan.rows,
                plan.threshold,
            )
        },
    );
    let peaks = list.read(client)?;
    Ok(peaks.into_iter().map(|[cell, _]| cell).collect())
}

/// The best circle around each centre.
fn best_circles(
    client: &Client,
    edges: &Edges,
    centres: &[u32],
    plan: &Plan,
) -> crate::Result<Vec<HoughCircle>> {
    let num_bins = plan.num_bins;
    let at_once = (MAX_COUNTS / num_bins).max(1).min(centres.len());
    let counts = zeros(client, at_once * num_bins);
    let output = proto::empty(client, vec![centres.len(), 2], u32_storage());
    let radii: Vec<f32> = (0..num_bins).map(|bin| plan.radius(bin)).collect();
    let radii = proto::tensor_from_slice(client, &radii, vec![num_bins])?;
    let bin_starts = proto::tensor_from_slice(client, &plan.bin_starts(), vec![num_bins])?;
    let places = edges.places.as_flattened();
    let places = proto::tensor_from_slice(client, places, vec![edges.places.len(), 2])?;

    let middles: Vec<[f32; 2]> = centres.iter().map(|&cell| plan.middle(cell)).collect();
    for (i, middles) in middles.chunks(at_once).enumerate() {
        let mut around = Vec::with_capacity(4 * middles.len());
        let mut most = 0;
        for &[x, y] in middles {
            let near = edges.near(y, plan);
            most = most.max(near.len());
            around.extend([x.to_bits(), y.to_bits(), near.start as u32, near.end as u32]);
        }
        let around = u32_tensor(client, around, vec![middles.len(), 4]);
        let pass = ITEMS_PER_PASS as usize * CUBE_DIM as usize;
        for from in (0..most).step_by(pass) {
            let to = most.min(from + pass);
            launch::run(
                client,
                Kernel::new("hough::distances_kernel"),
                to - from,
                cube_per_item(middles.len()),
                |cubes, grid| unsafe {
                    hough::distances_kernel::launch_unchecked(
                        client,
                        cubes,
                        CubeDim::new_1d(CUBE_DIM),
                        grid,
                        places.clone().into_arg(),
                        around.clone().into_arg(),
                        bin_starts.clone().into_arg(),
                        counts.clone().into_arg(),
                        middles.len(),
                        num_bins as i32,
                        plan.min_radius as f32,
                        plan.max_radius as f32,
                        plan.bins_per_pixel(),
                        from as u32,
                        to as u32,
                        u32::MAX,
                    )
                },
            );
        }
        launch::run(
            client,
            Kernel::new("hough::best_kernel"),
            num_bins,
            cubes_for(middles.len()),
            |cubes, grid| unsafe {
                hough::best_kernel::launch_unchecked(
                    client,
                    cubes,
                    CubeDim::new_1d(CUBE_DIM),
                    grid,
                    counts.clone().into_arg(),
                    radii.clone().into_arg(),
                    output.clone().into_arg(),
                    middles.len(),
                    num_bins,
                    i * at_once,
                    u32::MAX,
                )
            },
        );
    }

    let found = proto::tensor_to_slice_u32(client, &output)?;
    let circle = |(&[x, y], &[score, radius]): (&[f32; 2], &[u32; 2])| {
        HoughCircle::new(x, y, f32::from_bits(radius), score)
    };
    Ok(middles
        .iter()
        .zip(found.as_chunks().0)
        .map(circle)
        .collect())
}
