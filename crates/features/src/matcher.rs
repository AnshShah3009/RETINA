use crate::descriptor::Descriptors;
use cv_core::{FeatureMatch, Matches};
use nalgebra::{DMatrix, DMatrixViewMut};
use rayon::prelude::*;

/// How the bytes of a descriptor are to be compared.
///
/// Every descriptor in the workspace is a byte vector, but the bytes mean two
/// different things: 256 yes/no tests for ORB, BRIEF and AKAZE, or 128 histogram
/// bins for SIFT. Comparing one kind with the other's distance gives a number
/// that is close to noise, so a pipeline that accepts both has to know which one
/// it holds.
///
/// # Example
///
/// ```
/// use cv_core::{Descriptor, KeyPoint};
/// use cv_features::descriptor::Descriptors;
/// use cv_features::matcher::{DescriptorKind, Matcher};
///
/// let mut sift = Descriptors::new();
/// sift.push(Descriptor::new(vec![7; 128], KeyPoint::new(1.0, 2.0)));
/// let kind = DescriptorKind::of(&sift);
/// assert_eq!(kind, DescriptorKind::Float);
///
/// // Matches with L2 here and with Hamming for a 32-byte ORB descriptor.
/// let matches = Matcher::new(kind.match_type()).match_descriptors(&sift, &sift);
/// assert_eq!(matches.matches.len(), 1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorKind {
    /// Independent bits, compared by Hamming distance (ORB, BRIEF, AKAZE).
    Binary,
    /// A real-valued vector quantised to unsigned bytes, compared by Euclidean
    /// distance (SIFT).
    Float,
}

impl DescriptorKind {
    /// Length in bytes of the one float descriptor the workspace produces:
    /// SIFT's 4x4 spatial cells of 8 orientation bins.
    const SIFT_BYTES: usize = 128;

    /// The kind of a descriptor `len` bytes long.
    ///
    /// 128 bytes is SIFT; every other length is binary (ORB and BRIEF 16 to 64
    /// bytes, AKAZE 61). A 1024-bit binary descriptor would be taken for SIFT;
    /// match one with an explicit [`MatchType::BruteForceHamming`].
    pub fn from_len(len: usize) -> Self {
        if len == Self::SIFT_BYTES {
            Self::Float
        } else {
            Self::Binary
        }
    }

    /// The kind of a set, read from its first descriptor. An empty set is
    /// [`DescriptorKind::Binary`]: nothing will be compared either way.
    pub fn of(descriptors: &Descriptors) -> Self {
        Self::from_len(descriptors.descriptors.first().map_or(0, |d| d.data.len()))
    }

    /// The [`Matcher`] strategy that compares descriptors of this kind.
    pub fn match_type(self) -> MatchType {
        match self {
            Self::Binary => MatchType::BruteForceHamming,
            Self::Float => MatchType::BruteForceL2,
        }
    }
}

/// Matching strategy used by [`Matcher`].
pub enum MatchType {
    /// Brute-force Hamming distance matching (binary descriptors). Alias of
    /// [`MatchType::BruteForceHamming`]. Note this differs from OpenCV, whose
    /// `"BruteForce"` is L2; it is kept as Hamming because the workspace's ORB
    /// pipelines (sfm, localization) rely on it.
    BruteForce,
    /// Brute-force Hamming distance matching (for binary descriptors: ORB,
    /// BRIEF, AKAZE-MLDB).
    BruteForceHamming,
    /// Brute-force Euclidean (L2) distance over the descriptor bytes, read as
    /// unsigned values - OpenCV's `NORM_L2` on `CV_8U` descriptors. Use this
    /// for gradient-histogram descriptors such as SIFT: Hamming on those
    /// bytes is meaningless (query byte 128 is Hamming 8 from 127 but 1 from
    /// 0, so the far descriptor wins).
    BruteForceL2,
}

/// The distance of two descriptors that cannot be compared because their
/// lengths differ. No pair of descriptors is really that far apart.
const NOT_COMPARABLE: f32 = u32::MAX as f32;

impl MatchType {
    /// The distance between two descriptors as this kind of matching measures it.
    pub fn distance(&self, a: &cv_core::Descriptor, b: &cv_core::Descriptor) -> f32 {
        match self {
            MatchType::BruteForce | MatchType::BruteForceHamming => a.hamming_distance(b) as f32,
            MatchType::BruteForceL2 => {
                // Unequal lengths are not a match. `zip` stops at the shorter
                // slice, so an 8-byte zero descriptor against a 128-byte zero
                // descriptor used to report distance 0 and win. Hamming already
                // returns this sentinel for the same reason.
                if a.data.len() != b.data.len() {
                    return NOT_COMPARABLE;
                }
                a.data
                    .iter()
                    .zip(&b.data)
                    .map(|(&x, &y)| {
                        let d = x as f32 - y as f32;
                        d * d
                    })
                    .sum::<f32>()
                    .sqrt()
            }
        }
    }
}

/// Feature descriptor matcher with optional ratio test and cross-check filtering.
pub struct Matcher {
    match_type: MatchType,
    cross_check: bool,
    ratio_threshold: Option<f32>,
}

impl Matcher {
    /// Create a new matcher with the given matching strategy.
    pub fn new(match_type: MatchType) -> Self {
        Self {
            match_type,
            cross_check: false,
            ratio_threshold: None,
        }
    }

    /// Enable cross-check filtering (keep a match only if it is the best match in both directions).
    pub fn with_cross_check(mut self) -> Self {
        self.cross_check = true;
        self
    }

    /// Enable Lowe's ratio test: discard matches where `best / second_best > threshold`.
    pub fn with_ratio_test(mut self, threshold: f32) -> Self {
        self.ratio_threshold = Some(threshold);
        self
    }

    /// Match each query descriptor to the best training descriptor.
    pub fn match_descriptors(&self, query: &Descriptors, train: &Descriptors) -> Matches {
        self.brute_force_match(query, train)
    }

    /// The `k` closest training descriptors of each query descriptor, closest first.
    /// Equal distances are ordered by ascending train index.
    ///
    /// Neither the ratio test nor the cross-check is applied. Training descriptors
    /// of another length than the query are no neighbours of it.
    ///
    /// # Example
    ///
    /// ```
    /// use cv_core::{Descriptor, Descriptors, KeyPoint};
    /// use cv_features::matcher::{MatchType, Matcher};
    ///
    /// let set = |values: &[u8]| Descriptors {
    ///     descriptors: values
    ///         .iter()
    ///         .map(|&v| Descriptor::new(vec![v; 128], KeyPoint::new(0.0, 0.0)))
    ///         .collect(),
    /// };
    /// let nearest = Matcher::new(MatchType::BruteForceL2).knn_match(&set(&[10]), &set(&[40, 11, 13]), 2);
    /// assert_eq!([nearest[0][0].train_idx, nearest[0][1].train_idx], [1, 2]);
    /// ```
    pub fn knn_match(
        &self,
        query: &Descriptors,
        train: &Descriptors,
        k: usize,
    ) -> Vec<Vec<FeatureMatch>> {
        match PackedDistance::new(&self.match_type, query, train) {
            Some(PackedDistance::Hamming(p)) => {
                nearest_neighbours(query.len(), train.len(), k, |q, t| p.distance(q, t))
            }
            Some(PackedDistance::L2(p)) => {
                nearest_neighbours(query.len(), train.len(), k, |q, t| p.distance(q, t))
            }
            None => nearest_neighbours(query.len(), train.len(), k, |q, t| {
                self.match_type
                    .distance(&query.descriptors[q], &train.descriptors[t])
            }),
        }
    }

    fn brute_force_match(&self, query: &Descriptors, train: &Descriptors) -> Matches {
        // Distances are evaluated on descriptors packed into flat buffers when
        // every descriptor has the same length (see `PackedDistance`), which
        // gives exactly the values `MatchType::distance` would.
        match PackedDistance::new(&self.match_type, query, train) {
            Some(PackedDistance::Hamming(p)) => {
                self.brute_force_match_with(query.len(), train.len(), &p)
            }
            Some(PackedDistance::L2(p)) => match L2Products::new(&p) {
                Some(products) => self.brute_force_match_with(query.len(), train.len(), &products),
                None => {
                    self.brute_force_match_with(query.len(), train.len(), &|q, t| p.distance(q, t))
                }
            },
            None => self.brute_force_match_with(query.len(), train.len(), &|q, t| {
                self.match_type
                    .distance(&query.descriptors[q], &train.descriptors[t])
            }),
        }
    }

    /// Brute-force matching over `n_query` x `n_train` pairs, whose distances `table`
    /// gives.
    fn brute_force_match_with<T: DistanceTable>(
        &self,
        n_query: usize,
        n_train: usize,
        table: &T,
    ) -> Matches {
        let mut matches: Vec<FeatureMatch> = for_each_row(
            n_query,
            n_train,
            |i| i,
            |q, rows| table.rows(q, rows),
            |query_idx, row| {
                let mut best_match: Option<(usize, f32)> = None;
                let mut second_best: Option<f32> = None;

                for (train_idx, &distance) in row.iter().enumerate() {
                    match best_match {
                        None => {
                            best_match = Some((train_idx, distance));
                        }
                        Some((_, best_dist)) => {
                            if distance < best_dist {
                                second_best = Some(best_dist);
                                best_match = Some((train_idx, distance));
                            } else if second_best.is_none() || distance < second_best.unwrap() {
                                second_best = Some(distance);
                            }
                        }
                    }
                }

                if let Some((train_idx, distance)) = best_match
                    && distance < NOT_COMPARABLE
                {
                    let mut keep_match = true;

                    if let Some(threshold) = self.ratio_threshold
                        && let Some(second) = second_best
                    {
                        // A zero second-best distance means the match is
                        // ambiguous: two train descriptors are identical, or
                        // as close as the encoding allows. That is the most
                        // ambiguous case the ratio test exists to reject, and
                        // it is exactly the one `0/0` fails on - IEEE-754
                        // gives NaN, and `NaN > threshold` is false, so the
                        // match would be *kept*.
                        //
                        // Such matches are common wherever an image has
                        // repeated texture, and each one that survives flows
                        // into track building and PnP looking confident.
                        let rejected = if second == 0.0 {
                            true
                        } else {
                            distance / second > threshold
                        };
                        if rejected {
                            keep_match = false;
                        }
                    }

                    if keep_match {
                        return Some(FeatureMatch::new(
                            query_idx as i32,
                            train_idx as i32,
                            distance,
                        ));
                    }
                }
                None
            },
        )
        .into_iter()
        .flatten()
        .collect();

        if self.cross_check {
            // One reverse pass: the winning query index for each training
            // descriptor that a surviving match points at. Ties keep the lower
            // index (replace only when the new distance is strictly smaller).
            // The ratio test usually leaves a small part of the training set,
            // so asking for the winner of every descriptor did the whole
            // distance table a second time for nothing.
            let mut wanted: Vec<usize> = matches.iter().map(|m| m.train_idx as usize).collect();
            wanted.sort_unstable();
            wanted.dedup();
            let winners = best_query_per_train(n_query, &wanted, table);
            matches.retain(|m| {
                wanted
                    .binary_search(&(m.train_idx as usize))
                    .is_ok_and(|at| winners[at] == Some(m.query_idx as usize))
            });
        }

        Matches {
            matches,
            mask: None,
        }
    }
}

/// Winning query index for each of the training descriptors in `train`.
///
/// An empty query set leaves each entry `None`. Equal distances keep the
/// lower query index.
fn best_query_per_train<T: DistanceTable>(
    n_query: usize,
    train: &[usize],
    table: &T,
) -> Vec<Option<usize>> {
    let columns = |t: &[usize], rows: &mut [f32]| table.columns(t, rows);
    for_each_row(
        train.len(),
        n_query,
        |i| train[i],
        columns,
        |_, row| {
            let mut best: Option<(usize, f32)> = None;
            for (query_idx, &distance) in row.iter().enumerate() {
                match best {
                    Some((_, best_dist)) if best_dist <= distance => {}
                    _ => best = Some((query_idx, distance)),
                }
            }
            best.map(|(idx, _)| idx)
        },
    )
}

/// Descriptors whose distances are computed at the same time. A product of matrices with
/// less than eight columns gains nothing, and more than 64 do not make it faster.
const FEWEST_AT_ONCE: usize = 8;
const MOST_AT_ONCE: usize = 64;

/// Distances that a thread holds at the same time, 8 MiB, as long as that leaves
/// [`FEWEST_AT_ONCE`] rows.
const DISTANCES_AT_ONCE: usize = 1 << 21;

/// How many of `n` rows of `width` distances are computed at the same time. A few rows are
/// shared between all threads.
fn rows_at_once(n: usize, width: usize) -> usize {
    n.div_ceil(rayon::current_num_threads())
        .min(DISTANCES_AT_ONCE / width.max(1))
        .clamp(FEWEST_AT_ONCE, MOST_AT_ONCE)
}

/// The distances between all query and all train descriptors, computed as they are needed.
trait DistanceTable: Sync {
    /// The distances of each of `query` to every train descriptor, one row after the other.
    fn rows(&self, query: &[usize], out: &mut [f32]);

    /// The distances of each of `train` to every query descriptor, one row after the other.
    fn columns(&self, train: &[usize], out: &mut [f32]);
}

/// A function of `(query_idx, train_idx)`.
impl<D: Fn(usize, usize) -> f32 + Sync> DistanceTable for D {
    fn rows(&self, query: &[usize], out: &mut [f32]) {
        for (row, &q) in out.chunks_exact_mut(out.len() / query.len()).zip(query) {
            for (t, d) in row.iter_mut().enumerate() {
                *d = self(q, t);
            }
        }
    }

    fn columns(&self, train: &[usize], out: &mut [f32]) {
        for (row, &t) in out.chunks_exact_mut(out.len() / train.len()).zip(train) {
            for (q, d) in row.iter_mut().enumerate() {
                *d = self(q, t);
            }
        }
    }
}

/// `take(index, row)` for `n` rows of `width` distances, in order. `fill` computes the rows
/// of several indices at once.
fn for_each_row<R: Send>(
    n: usize,
    width: usize,
    index: impl Fn(usize) -> usize + Sync,
    fill: impl Fn(&[usize], &mut [f32]) + Sync,
    take: impl Fn(usize, &[f32]) -> R + Sync,
) -> Vec<R> {
    if width == 0 {
        return (0..n).map(|i| take(index(i), &[])).collect();
    }
    let at_once = rows_at_once(n, width);
    let blocks: Vec<Vec<R>> = (0..n.div_ceil(at_once))
        .into_par_iter()
        .map_init(
            || vec![0.0; at_once.min(n) * width],
            |rows, block| {
                let first = block * at_once;
                let indices: Vec<usize> = (first..n.min(first + at_once)).map(&index).collect();
                let rows = &mut rows[..indices.len() * width];
                fill(&indices, rows);
                let rows = rows.chunks_exact(width);
                rows.zip(&indices).map(|(row, &i)| take(i, row)).collect()
            },
        )
        .collect();
    blocks.into_iter().flatten().collect()
}

/// Query and train descriptors copied into flat, fixed-stride buffers.
///
/// Every `Descriptor` owns its own heap allocation, so a brute-force scan over
/// them chases a pointer per pair and reads bytes one at a time. When all the
/// descriptors on both sides have the same length the distances can instead be
/// computed on contiguous rows. Mixed lengths keep the per-descriptor path,
/// which owns the length-mismatch sentinel.
enum PackedDistance {
    Hamming(PackedHamming),
    L2(PackedL2),
}

impl PackedDistance {
    fn new(match_type: &MatchType, query: &Descriptors, train: &Descriptors) -> Option<Self> {
        let len = query.descriptors.first()?.data.len();
        let uniform = query
            .descriptors
            .iter()
            .chain(train.descriptors.iter())
            .all(|d| d.data.len() == len);
        if !uniform || len == 0 {
            return None;
        }
        match match_type {
            MatchType::BruteForce | MatchType::BruteForceHamming => {
                Some(Self::Hamming(PackedHamming::new(len, query, train)))
            }
            MatchType::BruteForceL2 => PackedL2::new(len, query, train).map(Self::L2),
        }
    }
}

/// Descriptors as little-endian `u64` words, the last word zero-padded.
///
/// The padding bytes are zero on both sides, so they XOR to zero and add
/// nothing: the popcount of the words is the byte-wise Hamming distance.
struct PackedHamming {
    words: usize,
    query: Vec<u64>,
    train: Vec<u64>,
}

impl PackedHamming {
    fn new(len: usize, query: &Descriptors, train: &Descriptors) -> Self {
        let words = len.div_ceil(8);
        let pack = |set: &Descriptors| -> Vec<u64> {
            let mut out = Vec::with_capacity(set.len() * words);
            for d in &set.descriptors {
                for chunk in d.data.chunks(8) {
                    let mut bytes = [0u8; 8];
                    bytes[..chunk.len()].copy_from_slice(chunk);
                    out.push(u64::from_le_bytes(bytes));
                }
            }
            out
        };
        Self {
            words,
            query: pack(query),
            train: pack(train),
        }
    }

    #[inline]
    fn distance_u32(&self, query_idx: usize, train_idx: usize) -> u32 {
        let q = &self.query[query_idx * self.words..(query_idx + 1) * self.words];
        let t = &self.train[train_idx * self.words..(train_idx + 1) * self.words];
        hamming_words(q, t)
    }

    #[inline]
    fn distance(&self, query_idx: usize, train_idx: usize) -> f32 {
        self.distance_u32(query_idx, train_idx) as f32
    }
}

/// The Hamming distances of `one`, of `W` words, to all descriptors in `set`.
fn hamming_row<const W: usize>(one: &[u64], set: &[u64], out: &mut [f32]) {
    let one: &[u64; W] = one.try_into().expect("a descriptor of W words");
    for (d, other) in out.iter_mut().zip(set.as_chunks::<W>().0) {
        *d = hamming_words(one, other) as f32;
    }
}

impl PackedHamming {
    /// The distances of each of `of` in `from` to all of `to`, one row after the other.
    fn distances(&self, of: &[usize], from: &[u64], to: &[u64], out: &mut [f32]) {
        let w = self.words;
        for (row, &i) in out.chunks_exact_mut(out.len() / of.len()).zip(of) {
            let one = &from[i * w..(i + 1) * w];
            match w {
                4 => hamming_row::<4>(one, to, row),
                8 => hamming_row::<8>(one, to, row),
                _ => {
                    for (d, other) in row.iter_mut().zip(to.chunks_exact(w)) {
                        *d = hamming_words(one, other) as f32;
                    }
                }
            }
        }
    }
}

#[inline]
fn hamming_words(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()).sum()
}

impl DistanceTable for PackedHamming {
    fn rows(&self, query: &[usize], out: &mut [f32]) {
        self.distances(query, &self.query, &self.train, out);
    }

    fn columns(&self, train: &[usize], out: &mut [f32]) {
        self.distances(train, &self.train, &self.query, out);
    }
}

/// Descriptor bytes in one flat buffer, for the L2 norm in integer arithmetic.
struct PackedL2 {
    len: usize,
    query: Vec<u8>,
    train: Vec<u8>,
}

impl PackedL2 {
    /// Longest descriptor whose sum of squared byte differences stays below
    /// 2^24 (`258 * 255^2 = 16_776_450`).
    ///
    /// Up to that bound every partial sum `MatchType::distance` accumulates in
    /// `f32` is an exactly representable integer, so its `f32` sum equals the
    /// integer sum and the square roots agree bit for bit. Longer descriptors
    /// (the f32 sum could round) keep the `f32` path.
    const MAX_EXACT_LEN: usize = 258;

    fn new(len: usize, query: &Descriptors, train: &Descriptors) -> Option<Self> {
        // An empty descriptor is left to the f32 path, whose empty sum is -0.0.
        if len == 0 || len > Self::MAX_EXACT_LEN {
            return None;
        }
        let pack = |set: &Descriptors| -> Vec<u8> {
            set.descriptors
                .iter()
                .flat_map(|d| d.data.iter().copied())
                .collect()
        };
        Some(Self {
            len,
            query: pack(query),
            train: pack(train),
        })
    }

    #[inline]
    fn distance(&self, query_idx: usize, train_idx: usize) -> f32 {
        let q = &self.query[query_idx * self.len..(query_idx + 1) * self.len];
        let t = &self.train[train_idx * self.len..(train_idx + 1) * self.len];
        // Differences in `i16` and products in `i32` are what the baseline
        // x86-64 and NEON multiply-add instructions take, so this loop
        // vectorises on every target. The sum is below 2^24 (see
        // `MAX_EXACT_LEN`), so the wrapping operations never wrap; they keep
        // overflow checks from forcing scalar code in dev builds.
        let sum = q.iter().zip(t).fold(0i32, |sum, (&x, &y)| {
            let d = i32::from((x as i16).wrapping_sub(y as i16));
            sum.wrapping_add(d.wrapping_mul(d))
        });
        (sum as f32).sqrt()
    }
}

/// The distances of [`PackedL2`] from scalar products: `|q - t|^2 = |q|^2 + |t|^2 - 2 q.t`.
///
/// A table of scalar products is a product of matrices, for which `matrixmultiply` uses the
/// widest instructions the processor has. All numbers in it are integers that `f32` holds
/// exactly, so the distances are those of [`PackedL2::distance`] to the last bit.
struct L2Products {
    query: L2Side,
    train: L2Side,
}

/// One set of descriptors for [`L2Products`].
struct L2Side {
    /// One descriptor in each row.
    rows: DMatrix<f32>,
    squares: Vec<f32>,
}

impl L2Side {
    fn new(len: usize, bytes: &[u8]) -> Self {
        let square = |d: &[u8]| d.iter().map(|&v| u32::from(v).pow(2)).sum::<u32>() as f32;
        let values = bytes.iter().map(|&v| f32::from(v));
        Self {
            rows: DMatrix::from_row_iterator(bytes.len() / len, len, values),
            squares: bytes.chunks_exact(len).map(square).collect(),
        }
    }

    /// The distances of each of `of` in `self` to all of `to`, one row after the other.
    fn distances(&self, of: &[usize], to: &Self, out: &mut [f32]) {
        let columns = DMatrix::from_fn(self.rows.ncols(), of.len(), |i, j| self.rows[(of[j], i)]);
        let mut products = DMatrixViewMut::from_slice(out, to.squares.len(), of.len());
        products.gemm(1.0, &to.rows, &columns, 0.0);
        for (row, &i) in out.chunks_exact_mut(to.squares.len()).zip(of) {
            for (d, square) in row.iter_mut().zip(&to.squares) {
                *d = (self.squares[i] + square - 2.0 * *d).sqrt();
            }
        }
    }
}

impl L2Products {
    /// Longest descriptor for which `|q|^2 + |t|^2` stays below 2^24
    /// (`2 * 129 * 255^2 = 16_776_450`).
    const MAX_EXACT_LEN: usize = 129;

    /// `None` where the distances would not be exact, or the products not faster.
    fn new(packed: &PackedL2) -> Option<Self> {
        let side = |bytes: &[u8]| L2Side::new(packed.len, bytes);
        let few = packed.query.len() < FEWEST_AT_ONCE * packed.len;
        (packed.len <= Self::MAX_EXACT_LEN && !few).then(|| Self {
            query: side(&packed.query),
            train: side(&packed.train),
        })
    }
}

impl DistanceTable for L2Products {
    fn rows(&self, query: &[usize], out: &mut [f32]) {
        self.query.distances(query, &self.train, out);
    }

    fn columns(&self, train: &[usize], out: &mut [f32]) {
        self.train.distances(train, &self.query, out);
    }
}

/// Match descriptors using brute-force Hamming distance with an optional ratio test.
pub fn match_descriptors(
    query: &Descriptors,
    train: &Descriptors,
    ratio_threshold: Option<f32>,
) -> Matches {
    let mut matcher = Matcher::new(MatchType::BruteForceHamming);

    if let Some(threshold) = ratio_threshold {
        matcher = matcher.with_ratio_test(threshold);
    }

    matcher.match_descriptors(query, train)
}

/// Largest `k` for which [`knn_match`] keeps a sorted insertion list rather
/// than collecting and selecting over every train distance.
const KNN_INSERTION_MAX_K: usize = 16;

/// K-nearest-neighbour matching: return the `k` closest training descriptors for each query.
///
/// Neighbours are ordered by Hamming distance, equal distances by ascending
/// train index. See [`Matcher::knn_match`] for other distances.
pub fn knn_match(query: &Descriptors, train: &Descriptors, k: usize) -> Vec<Vec<FeatureMatch>> {
    Matcher::new(MatchType::BruteForceHamming).knn_match(query, train, k)
}

/// The `k` closest of `n_train` descriptors for each of `n_query`.
fn nearest_neighbours<D>(
    n_query: usize,
    n_train: usize,
    k: usize,
    distance: D,
) -> Vec<Vec<FeatureMatch>>
where
    D: Fn(usize, usize) -> f32 + Sync,
{
    // Queries are independent; the indexed parallel collect keeps query order.
    (0..n_query)
        .into_par_iter()
        .map(|query_idx| {
            // The first `k` by (distance, train index): the same neighbours in
            // the same order a stable sort on distance alone gives.
            let distances: Vec<(f32, usize)> = if k <= KNN_INSERTION_MAX_K {
                // Small k: keep a sorted list of the best `k` seen so far.
                // Train indices arrive ascending, so a candidate tying the
                // current k-th distance sorts after it and is not taken.
                let mut best: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
                for train_idx in 0..n_train {
                    let d = distance(query_idx, train_idx);
                    if best.len() == k && best.last().is_none_or(|&(worst, _)| d >= worst) {
                        continue;
                    }
                    let at = best.partition_point(|&(bd, _)| bd <= d);
                    best.insert(at, (d, train_idx));
                    best.truncate(k);
                }
                best
            } else {
                // Large k: partial selection instead of sorting the whole set.
                let order =
                    |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
                let mut all: Vec<(f32, usize)> =
                    (0..n_train).map(|t| (distance(query_idx, t), t)).collect();
                if k < all.len() {
                    all.select_nth_unstable_by(k - 1, order);
                    all.truncate(k);
                }
                all.sort_unstable_by(order);
                all
            };

            distances
                .into_iter()
                .filter(|&(d, _)| d < NOT_COMPARABLE)
                .map(|(distance, train_idx)| {
                    FeatureMatch::new(query_idx as i32, train_idx as i32, distance)
                })
                .collect()
        })
        .collect()
}

/// Remove all matches with a distance greater than `max_distance`.
pub fn filter_matches_by_distance(matches: &mut Matches, max_distance: f32) {
    matches.filter_by_distance(max_distance);
}

/// Apply Lowe's ratio test to KNN match results.
///
/// Keeps a match from the `k=2` result only if `best.distance < ratio * second.distance`.
pub fn filter_matches_by_ratio_test(
    matches: &[Vec<FeatureMatch>],
    ratio: f32,
) -> Vec<FeatureMatch> {
    let mut good_matches = Vec::new();

    for knn in matches {
        if knn.len() >= 2 {
            let best = &knn[0];
            let second = &knn[1];

            if best.distance < ratio * second.distance {
                good_matches.push(*best);
            }
        }
    }

    good_matches
}

#[cfg(test)]
#[allow(missing_docs)]
mod tests {
    use super::*;
    use cv_core::KeyPoint;

    fn make_descriptors_from_bytes(values: &[&[u8]]) -> Descriptors {
        let mut ds = Descriptors::new();
        for (i, &v) in values.iter().enumerate() {
            let kp = KeyPoint::new(i as f64, 0.0);
            ds.push(crate::descriptor::Descriptor::new(v.to_vec(), kp));
        }
        ds
    }

    #[test]
    fn matcher_new() {
        let m = Matcher::new(MatchType::BruteForce);
        assert!(!m.cross_check);
        assert!(m.ratio_threshold.is_none());
    }

    #[test]
    fn matcher_with_cross_check() {
        let m = Matcher::new(MatchType::BruteForce).with_cross_check();
        assert!(m.cross_check);
    }

    #[test]
    fn matcher_with_ratio_test() {
        let m = Matcher::new(MatchType::BruteForce).with_ratio_test(0.7);
        assert_eq!(m.ratio_threshold, Some(0.7));
    }

    #[test]
    fn match_descriptors_identical_sets() {
        let query = make_descriptors_from_bytes(&[&[0u8; 8], &[0xffu8; 8]]);
        let train = make_descriptors_from_bytes(&[&[0u8; 8], &[0xffu8; 8]]);
        let result = match_descriptors(&query, &train, None);
        assert_eq!(result.matches.len(), 2);
        assert!(result.matches.iter().all(|m| (m.distance as u32) == 0));
    }

    #[test]
    fn brute_force_variants_use_hamming() {
        // `BruteForce` and `BruteForceHamming` are documented aliases: both run
        // the Hamming matcher, so their result sets must be identical.
        let query = make_descriptors_from_bytes(&[&[0x0fu8; 4], &[0xf0u8; 4]]);
        let train = make_descriptors_from_bytes(&[&[0x00u8; 4], &[0xffu8; 4]]);
        let a = Matcher::new(MatchType::BruteForce).match_descriptors(&query, &train);
        let b = Matcher::new(MatchType::BruteForceHamming).match_descriptors(&query, &train);
        let av: Vec<_> = a
            .matches
            .iter()
            .map(|m| (m.query_idx, m.train_idx, m.distance))
            .collect();
        let bv: Vec<_> = b
            .matches
            .iter()
            .map(|m| (m.query_idx, m.train_idx, m.distance))
            .collect();
        assert_eq!(av, bv);
    }

    #[test]
    fn match_descriptors_empty_query() {
        let query = Descriptors::new();
        let train = make_descriptors_from_bytes(&[&[0u8; 8]]);
        let result = match_descriptors(&query, &train, None);
        assert!(result.matches.is_empty());
    }

    #[test]
    fn match_descriptors_empty_train() {
        let query = make_descriptors_from_bytes(&[&[0u8; 8]]);
        let train = Descriptors::new();
        let result = match_descriptors(&query, &train, None);
        assert!(result.matches.is_empty());
    }

    #[test]
    fn match_descriptors_with_ratio_filter() {
        let query = make_descriptors_from_bytes(&[&[0u8; 1]]);
        let train = make_descriptors_from_bytes(&[&[0u8; 1], &[0xffu8; 1]]);
        let result = match_descriptors(&query, &train, Some(0.75));
        assert_eq!(result.matches.len(), 1);
    }

    #[test]
    fn knn_match_returns_k_results() {
        let query = make_descriptors_from_bytes(&[&[0u8; 4]]);
        let train = make_descriptors_from_bytes(&[&[0u8; 4], &[0x0fu8; 4], &[0xffu8; 4]]);
        let results = knn_match(&query, &train, 2);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].len(), 2);
        assert!(results[0][0].distance <= results[0][1].distance);
    }

    #[test]
    fn knn_match_fewer_than_k() {
        let query = make_descriptors_from_bytes(&[&[0u8; 4]]);
        let train = make_descriptors_from_bytes(&[&[0u8; 4], &[0xffu8; 4]]);
        let results = knn_match(&query, &train, 5);
        assert_eq!(results[0].len(), 2);
    }

    #[test]
    fn knn_match_empty_train() {
        let query = make_descriptors_from_bytes(&[&[0u8; 4]]);
        let train = Descriptors::new();
        let results = knn_match(&query, &train, 2);
        assert_eq!(results.len(), 1);
        assert!(results[0].is_empty());
    }

    #[test]
    fn filter_matches_by_distance_boundary() {
        let mut m = Matches {
            matches: vec![
                FeatureMatch::new(0, 0, 0.3),
                FeatureMatch::new(1, 1, 0.5),
                FeatureMatch::new(2, 2, 0.8),
            ],
            mask: None,
        };
        filter_matches_by_distance(&mut m, 0.5);
        assert_eq!(m.matches.len(), 2);
    }

    #[test]
    fn filter_matches_by_ratio_test_accepts_good() {
        let matches = vec![vec![
            FeatureMatch::new(0, 0, 0.3),
            FeatureMatch::new(0, 1, 1.0),
        ]];
        let result = filter_matches_by_ratio_test(&matches, 0.75);
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn filter_matches_by_ratio_test_rejects_ambiguous() {
        let matches = vec![vec![
            FeatureMatch::new(0, 0, 0.8),
            FeatureMatch::new(0, 1, 0.9),
        ]];
        let result = filter_matches_by_ratio_test(&matches, 0.75);
        assert!(result.is_empty());
    }

    #[test]
    fn filter_matches_single_neighbor_rejected() {
        let matches = vec![vec![FeatureMatch::new(0, 0, 0.1)]];
        let result = filter_matches_by_ratio_test(&matches, 0.75);
        assert!(result.is_empty());
    }

    #[test]
    fn cross_check_keeps_mutual_best_and_drops_one_way() {
        // Query 1 is an exact copy of train 0. Query 0 prefers train 0 over
        // train 1, but train 0's nearest query is 1, so that one-way match
        // is dropped and the mutual match is kept.
        let query = make_descriptors_from_bytes(&[&[10u8], &[0u8]]);
        let train = make_descriptors_from_bytes(&[&[0u8], &[100u8]]);
        let matches = Matcher::new(MatchType::BruteForceL2)
            .with_cross_check()
            .match_descriptors(&query, &train);
        assert_eq!(matches.matches.len(), 1);
        let m = matches.matches[0];
        assert_eq!((m.query_idx, m.train_idx), (1, 0));
        assert!(m.distance.abs() < 1e-6);
    }

    #[test]
    fn cross_check_tie_keeps_the_lower_query_index() {
        let query = make_descriptors_from_bytes(&[&[0u8], &[0u8]]);
        let train = make_descriptors_from_bytes(&[&[0u8]]);
        let matches = Matcher::new(MatchType::BruteForceL2)
            .with_cross_check()
            .match_descriptors(&query, &train);
        assert_eq!(matches.matches.len(), 1);
        assert_eq!(matches.matches[0].query_idx, 0);
        assert_eq!(matches.matches[0].train_idx, 0);
    }

    fn random_descriptors(n: usize, len: usize, seed: u64) -> Descriptors {
        let mut state = seed;
        let mut ds = Descriptors::new();
        for i in 0..n {
            let data = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    // Mix in the extremes so the L2 bound is exercised.
                    match state % 5 {
                        0 => 0,
                        1 => 255,
                        _ => (state >> 8) as u8,
                    }
                })
                .collect();
            ds.push(crate::descriptor::Descriptor::new(
                data,
                KeyPoint::new(i as f64, 0.0),
            ));
        }
        ds
    }

    /// The tables hold what `MatchType::distance` gives to the last bit, in both directions,
    /// for more rows than are computed at once, and for the extremes: all bits set against
    /// none, and the longest descriptors whose products `f32` holds exactly.
    #[test]
    fn distance_tables_equal_the_per_descriptor_distance() {
        let check =
            |table: &dyn DistanceTable, kind: MatchType, q: &Descriptors, t: &Descriptors| {
                let expect =
                    |qi: usize, ti: usize| kind.distance(&q.descriptors[qi], &t.descriptors[ti]);
                let all_q: Vec<usize> = (0..q.len()).collect();
                let all_t: Vec<usize> = (0..t.len()).rev().collect();
                let mut out = vec![0.0; q.len() * t.len()];
                table.rows(&all_q, &mut out);
                for (row, &qi) in out.chunks(t.len()).zip(&all_q) {
                    for (ti, d) in row.iter().enumerate() {
                        assert_eq!(d.to_bits(), expect(qi, ti).to_bits(), "{qi} {ti}");
                    }
                }
                table.columns(&all_t, &mut out);
                for (row, &ti) in out.chunks(q.len()).zip(&all_t) {
                    for (qi, d) in row.iter().enumerate() {
                        assert_eq!(d.to_bits(), expect(qi, ti).to_bits(), "{qi} {ti}");
                    }
                }
            };
        for (len, seed) in [
            (1, 3u64),
            (30, 5),
            (32, 5),
            (61, 7),
            (64, 9),
            (128, 11),
            (129, 13),
        ] {
            let mut q = random_descriptors(MOST_AT_ONCE + 7, len, seed);
            let mut t = random_descriptors(23, len, seed * 31);
            let flat = |value| cv_core::Descriptor::new(vec![value; len], KeyPoint::new(0.0, 0.0));
            q.push(flat(0));
            q.push(flat(255));
            t.push(flat(255));
            let hamming = PackedHamming::new(len, &q, &t);
            check(&hamming, MatchType::BruteForceHamming, &q, &t);
            let l2 = L2Products::new(&PackedL2::new(len, &q, &t).unwrap()).unwrap();
            check(&l2, MatchType::BruteForceL2, &q, &t);
        }
        let q = random_descriptors(20, 130, 1);
        assert!(L2Products::new(&PackedL2::new(130, &q, &q).unwrap()).is_none());
        // Descriptors of no bytes are all alike, and none of them is the best match.
        let empty = random_descriptors(2, 0, 1);
        for kind in [MatchType::BruteForceHamming, MatchType::BruteForceL2] {
            let matcher = Matcher::new(kind).with_ratio_test(0.8);
            assert!(matcher.match_descriptors(&empty, &empty).matches.is_empty());
        }
    }

    /// What a thread holds does not grow with the number of descriptors, and a few rows are
    /// not all left to one thread.
    #[test]
    fn rows_are_computed_in_blocks_of_limited_size() {
        assert_eq!(rows_at_once(1_000_000, 1000), MOST_AT_ONCE);
        assert_eq!(rows_at_once(1_000_000, 100_000), 20);
        assert_eq!(rows_at_once(1_000_000, 10_000_000), FEWEST_AT_ONCE);
        assert_eq!(rows_at_once(3, 0), FEWEST_AT_ONCE);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build();
        assert_eq!(pool.unwrap().install(|| rows_at_once(64, 1000)), 16);
        // Every row is there, once and in order.
        for n in [0, 1, 7, 8, 9, 64, 65, 300] {
            let fill = |of: &[usize], out: &mut [f32]| {
                for (row, &i) in out.chunks_exact_mut(3).zip(of) {
                    row.fill(i as f32);
                }
            };
            let rows = for_each_row(n, 3, |i| 2 * i, fill, |i, row| (i, row.to_vec()));
            let expected: Vec<_> = (0..n).map(|i| (2 * i, vec![2.0 * i as f32; 3])).collect();
            assert_eq!(rows, expected);
        }
    }

    /// The packed kernels give exactly `MatchType::distance` for every pair,
    /// for lengths that do and do not fill whole words, up to the longest
    /// descriptor the integer L2 path accepts (all-0 against all-255 there).
    #[test]
    fn packed_distances_equal_the_per_descriptor_distance() {
        for (len, seed) in [(1, 3u64), (32, 5), (61, 7), (128, 11), (258, 13)] {
            let mut q = random_descriptors(17, len, seed);
            let mut t = random_descriptors(23, len, seed * 31);
            q.push(crate::descriptor::Descriptor::new(
                vec![0; len],
                KeyPoint::new(0.0, 0.0),
            ));
            t.push(crate::descriptor::Descriptor::new(
                vec![255; len],
                KeyPoint::new(0.0, 0.0),
            ));
            let hamming = PackedHamming::new(len, &q, &t);
            let l2 = PackedL2::new(len, &q, &t).expect("length within the exact bound");
            for (qi, qd) in q.descriptors.iter().enumerate() {
                for (ti, td) in t.descriptors.iter().enumerate() {
                    let h = MatchType::BruteForceHamming.distance(qd, td);
                    assert_eq!(hamming.distance(qi, ti).to_bits(), h.to_bits());
                    let e = MatchType::BruteForceL2.distance(qd, td);
                    assert_eq!(l2.distance(qi, ti).to_bits(), e.to_bits(), "len {len}");
                }
            }
        }
        let q = random_descriptors(2, 259, 1);
        assert!(PackedL2::new(259, &q, &q).is_none());
    }

    /// The only train descriptors have another length: nothing matches. They
    /// used to match at distance 4294967295.
    #[test]
    fn descriptors_of_another_length_do_not_match() {
        let set = |lengths: &[usize]| Descriptors {
            descriptors: lengths
                .iter()
                .map(|&n| cv_core::Descriptor::new(vec![1; n], cv_core::KeyPoint::new(0.0, 0.0)))
                .collect(),
        };
        for kind in [MatchType::BruteForceHamming, MatchType::BruteForceL2] {
            let matcher = Matcher::new(kind);
            let (query, train) = (set(&[32, 16]), set(&[16, 64]));
            let matches = matcher.match_descriptors(&query, &train).matches;
            assert_eq!(matches.len(), 1);
            assert_eq!((matches[0].query_idx, matches[0].train_idx), (1, 0));
            for k in [2, 40] {
                let nearest = matcher.knn_match(&query, &train, k);
                assert_eq!([nearest[0].len(), nearest[1].len()], [0, 1]);
            }
        }
    }

    /// Mixed descriptor lengths keep the per-descriptor path and its
    /// length-mismatch sentinel.
    #[test]
    fn mixed_lengths_are_not_packed() {
        let query = make_descriptors_from_bytes(&[&[0u8; 4]]);
        let train = make_descriptors_from_bytes(&[&[0u8; 4], &[0u8; 8]]);
        assert!(PackedDistance::new(&MatchType::BruteForceHamming, &query, &train).is_none());
        let m = Matcher::new(MatchType::BruteForceHamming).match_descriptors(&query, &train);
        assert_eq!(m.matches.len(), 1);
        assert_eq!(m.matches[0].train_idx, 0);
    }

    /// `knn_match` returns what sorting every train descriptor stably by
    /// Hamming distance and taking the first `k` does - including the order of
    /// tied distances, which short descriptors make plentiful.
    #[test]
    fn knn_match_equals_a_full_stable_sort() {
        let reference = |q: &Descriptors, t: &Descriptors, k: usize| -> Vec<Vec<(i32, i32, u32)>> {
            q.iter()
                .enumerate()
                .map(|(qi, qd)| {
                    let mut d: Vec<(usize, u32)> = t
                        .iter()
                        .enumerate()
                        .map(|(ti, td)| (ti, qd.hamming_distance(td)))
                        .collect();
                    d.sort_by_key(|a| a.1);
                    d.into_iter()
                        .take(k)
                        .map(|(ti, dist)| (qi as i32, ti as i32, dist))
                        .collect()
                })
                .collect()
        };
        let flatten = |r: Vec<Vec<FeatureMatch>>| -> Vec<Vec<(i32, i32, u32)>> {
            r.into_iter()
                .map(|v| {
                    v.into_iter()
                        .map(|m| (m.query_idx, m.train_idx, m.distance as u32))
                        .collect()
                })
                .collect()
        };
        for len in [1usize, 2, 32] {
            let q = random_descriptors(40, len, 99 + len as u64);
            let t = random_descriptors(300, len, 7 + len as u64);
            for k in [0usize, 1, 2, 5, 299, 300, 301] {
                assert_eq!(flatten(knn_match(&q, &t, k)), reference(&q, &t, k));
            }
        }
        // Train descriptor 0 has another length and is nobody's neighbour.
        let q = make_descriptors_from_bytes(&[&[0u8; 4], &[1u8; 4]]);
        let t = make_descriptors_from_bytes(&[&[0u8; 8], &[3u8; 4], &[0u8; 4]]);
        let mut expect = reference(&q, &t, 3);
        for nearest in &mut expect {
            assert_eq!(nearest.pop().map(|m| m.1), Some(0));
        }
        assert_eq!(flatten(knn_match(&q, &t, 3)), expect);
    }
}
