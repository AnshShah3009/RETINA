//! Feature detection, description and matching in CubeCL.
//!
//! Counterparts of the hand-written WGSL kernels behind the methods of
//! [`crate::context::ComputeContext`] of the same names, with the results of
//! the CPU backend. Images are `[height, width]` `f32` tensors, as in
//! [`crate::gpu_kernels::cubecl_advanced`].

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cv_core::{FeatureMatch, Matches};

use crate::gpu_kernels::cubecl_advanced::AdvancedContext;
use crate::gpu_kernels::cubecl_proto as proto;

use proto::{CUBE_DIM, cubes_for, f32_storage, u32_storage};

/// Upload `data` to a new contiguous `u32` tensor.
fn u32_tensor(client: &Client, data: Vec<u32>, shape: Vec<usize>) -> TensorHandle {
    let handle = client.create(cubecl::bytes::Bytes::from_elems(data));
    TensorHandle::new_contiguous(shape, handle, u32_storage())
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
    #[cube(launch_unchecked)]
    pub fn match_kernel(
        query: &Tensor<u32>,
        train: &Tensor<u32>,
        output: &mut Tensor<u32>,
        num_queries: u32,
        num_train: u32,
        infinity: f32,
        #[comptime] words: usize,
        #[comptime] l2: bool,
    ) {
        let vectors = comptime!(words.div_ceil(4));
        let tiled = comptime!(vectors <= MATCH_MAX_TILED_VECTORS);
        let q_idx = ABSOLUTE_POS;
        let live = q_idx < num_queries as usize;

        let mut best = infinity;
        let mut second = infinity;
        let mut index = NO_MATCH.runtime();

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
            let mut first = 0u32;
            while first < num_train {
                let staged = min(num_train - first, tile_len);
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
            for t in 0..num_train {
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
    unsafe {
        matching::match_kernel::launch_unchecked(
            client,
            cubes_for(num_queries),
            CubeDim::new_1d(CUBE_DIM),
            proto::packed(client, query).into_arg(),
            proto::packed(client, train).into_arg(),
            output.clone().into_arg(),
            num_queries as u32,
            num_train as u32,
            f32::INFINITY,
            words,
            l2,
        )
    };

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
