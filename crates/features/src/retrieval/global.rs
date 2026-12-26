//! Global descriptors: one vector per image, compared by cosine similarity.

use crate::matcher::DescriptorKind;
use cv_core::{Error, Result};
use rayon::prelude::*;

/// Fewest rows worth a thread of their own.
const ROWS_PER_THREAD: usize = 64;

/// The numbers a local descriptor is made of: `u8` for the descriptors of this
/// crate, `f32` for those of a network (SuperPoint, ALIKED, DISK).
///
/// Everything that pools local descriptors works on real numbers. Bytes are read
/// as [`DescriptorKind::from_len`] says: each bit of a binary descriptor becomes
/// plus or minus one, each byte of a SIFT descriptor its value, and both are
/// scaled so that a descriptor has a length of about one. `f32` is taken as it is.
///
/// The trait cannot be implemented outside this crate.
pub trait DescriptorValue: Copy + Send + Sync + sealed::Sealed {
    /// Appends one descriptor as real numbers.
    #[doc(hidden)]
    fn append(descriptor: &[Self], out: &mut Vec<f32>);
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for f32 {}
}

impl DescriptorValue for f32 {
    fn append(descriptor: &[f32], out: &mut Vec<f32>) {
        out.extend_from_slice(descriptor);
    }
}

impl DescriptorValue for u8 {
    fn append(descriptor: &[u8], out: &mut Vec<f32>) {
        match DescriptorKind::from_len(descriptor.len()) {
            DescriptorKind::Binary => {
                let one = 1.0 / (descriptor.len() as f32 * 8.0).sqrt();
                for byte in descriptor {
                    let bit = |i: usize| if byte >> i & 1 == 1 { one } else { -one };
                    out.extend(std::array::from_fn::<f32, 8, _>(bit));
                }
            }
            DescriptorKind::Float => out.extend(descriptor.iter().map(|&v| f32::from(v) / 512.0)),
        }
    }
}

/// Local descriptors as the rows of one matrix, and the length of a row.
pub(super) fn rows<T: DescriptorValue, D: AsRef<[T]>>(
    descriptors: &[D],
) -> Result<(Vec<f32>, usize)> {
    let mut values = Vec::new();
    let Some(first) = descriptors.first() else {
        return Ok((values, 0));
    };
    let length = first.as_ref().len();
    if length == 0 {
        return Err(Error::InvalidInput("a descriptor is empty".into()));
    }
    for descriptor in descriptors {
        let descriptor = descriptor.as_ref();
        if descriptor.len() != length {
            return Err(Error::DimensionMismatch(format!(
                "descriptors of length {length} and {} in one set",
                descriptor.len()
            )));
        }
        T::append(descriptor, &mut values);
    }
    check_finite(&values)?;
    let dim = values.len() / descriptors.len();
    Ok((values, dim))
}

/// An error if a value is NaN or infinite.
pub(super) fn check_finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        return Ok(());
    }
    Err(Error::InvalidInput("a descriptor is not finite".into()))
}

/// Inner product. The sum is over eight lanes, which the compiler turns into
/// vector instructions, and the same on every machine.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a_lanes, a_tail) = a.as_chunks::<8>();
    let (b_lanes, b_tail) = b.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for (x, y) in a_lanes.iter().zip(b_lanes) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f32>() + tail
}

/// Cosine of the angle between two vectors of length one. Rounding may lift their
/// inner product a little above 1.
fn similarity(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b).clamp(-1.0, 1.0)
}

/// Scales a vector to length one. A vector of zeros stays as it is.
pub(super) fn normalize(values: &mut [f32]) {
    // In f64, where the square of no f32 overflows.
    let norm = values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let norm = norm.sqrt();
    if norm > 0.0 {
        for v in values {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
}

/// Cosine of the angle between two vectors: 1 for the same direction, 0 for
/// unrelated ones. It is 0 if a vector is zero or the lengths differ.
///
/// ```
/// use cv_features::retrieval::cosine_similarity;
///
/// assert_eq!(cosine_similarity(&[3.0, 4.0], &[6.0, 8.0]), 1.0);
/// assert_eq!(cosine_similarity(&[3.0, 4.0], &[4.0, -3.0]), 0.0);
/// ```
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        return 0.0;
    }
    (ab / (aa.sqrt() * bb.sqrt())) as f32
}

/// The mean of local descriptors, scaled to length one.
///
/// It needs no training and has the length of a local descriptor (one number per
/// bit for a binary one), but it is far weaker than [`Vlad`](super::Vlad) for
/// ORB and SIFT. It is meant for the features of a network.
///
/// No descriptors give an empty vector. The descriptors have to be finite and of
/// one length.
///
/// ```
/// use cv_features::retrieval::mean_pool;
///
/// let pooled = mean_pool(&[[1.0f32, 0.0], [5.0, 8.0]])?;
/// assert_eq!(pooled, [0.6, 0.8]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn mean_pool<T: DescriptorValue, D: AsRef<[T]>>(descriptors: &[D]) -> Result<Vec<f32>> {
    let (values, dim) = rows(descriptors)?;
    let mut sums = vec![0.0f64; dim];
    for row in values.chunks_exact(dim.max(1)) {
        for (sum, &v) in sums.iter_mut().zip(row) {
            *sum += f64::from(v);
        }
    }
    Ok(unit(&sums))
}

/// Generalised-mean pooling (GeM, Radenović et al. 2018), scaled to length one:
/// `(mean(x^p))^(1/p)` for each component.
///
/// `p = 1` is the mean and a large `p` approaches the maximum; networks are
/// usually trained with 3. The mean of powers needs positive numbers, so a
/// component below `1e-6` counts as `1e-6`.
///
/// `p` has to be finite and positive. The descriptors follow the rules of
/// [`mean_pool`].
///
/// ```
/// use cv_features::retrieval::gem_pool;
///
/// // (1 + 7^3) / 2 = 172 and (2^3 + 4^3) / 2 = 36
/// let pooled = gem_pool(&[[1.0f32, 2.0], [7.0, 4.0]], 3.0)?;
/// assert!((pooled[0] / pooled[1] - (172.0f32 / 36.0).cbrt()).abs() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn gem_pool<T: DescriptorValue, D: AsRef<[T]>>(descriptors: &[D], p: f32) -> Result<Vec<f32>> {
    if !(p.is_finite() && p > 0.0) {
        return Err(Error::InvalidInput(format!(
            "the exponent of GeM pooling has to be positive, not {p}"
        )));
    }
    let p = f64::from(p);
    let (values, dim) = rows(descriptors)?;
    let positive = |v: f32| f64::from(v).max(1e-6);
    let mut largest = vec![0.0f64; dim];
    for row in values.chunks_exact(dim.max(1)) {
        for (m, &v) in largest.iter_mut().zip(row) {
            *m = m.max(positive(v));
        }
    }
    // Relative to the largest value and less one, since a power itself may leave
    // the range of f64 or, for a small p, round to one.
    let mut sums = vec![0.0f64; dim];
    for row in values.chunks_exact(dim.max(1)) {
        for ((sum, &v), m) in sums.iter_mut().zip(row).zip(&largest) {
            *sum += (p * (positive(v) / m).ln()).exp_m1();
        }
    }
    let count = descriptors.len() as f64;
    let means = sums.iter().zip(&largest);
    let means: Vec<f64> = means
        .map(|(sum, m)| m * ((sum / count).ln_1p() / p).exp())
        .collect();
    Ok(unit(&means))
}

/// A vector scaled to length one. Zeros stay zeros.
fn unit(values: &[f64]) -> Vec<f32> {
    let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = if norm > 0.0 { norm } else { 1.0 };
    values.iter().map(|v| (v / scale) as f32).collect()
}

/// Two images that are each other's most similar one, see
/// [`GlobalIndex::mutual_nearest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MutualMatch {
    /// Id in the index the method was called on.
    pub id: usize,
    /// Id in the other index.
    pub other: usize,
    /// Cosine similarity of the two.
    pub similarity: f32,
}

/// Images as global descriptors, searched for the most similar ones.
///
/// It takes any descriptor of a fixed length: [`Vlad`](super::Vlad), the pooled
/// features of [`mean_pool`] and [`gem_pool`], or what a network such as NetVLAD
/// returns. The search is exact, over all images and on several threads.
///
/// ```
/// use cv_features::retrieval::GlobalIndex;
///
/// let mut index = GlobalIndex::new(2);
/// index.add(10, &[1.0, 0.0])?;
/// index.add(11, &[0.0, 5.0])?;
/// index.add(12, &[3.0, 4.0])?;
///
/// let found = index.search(&[0.0, 2.0], 2)?;
/// assert_eq!(found, [(11, 1.0), (12, 0.8)]);
/// # Ok::<(), cv_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct GlobalIndex {
    dim: usize,
    ids: Vec<usize>,
    /// One row of length one per image.
    rows: Vec<f32>,
}

impl GlobalIndex {
    /// An empty index for descriptors of `dim` numbers.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            ids: Vec::new(),
            rows: Vec::new(),
        }
    }

    /// Adds an image. Its descriptor need not have length one. An id may be used
    /// for several images, such as the views of one place; the search returns it
    /// once for each of them.
    pub fn add(&mut self, id: usize, descriptor: &[f32]) -> Result<()> {
        let row = self.unit(descriptor)?;
        self.rows.extend_from_slice(&row);
        self.ids.push(id);
        Ok(())
    }

    /// Length of a descriptor.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of images.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether there are no images.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Ids of the images, in the order they were added.
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }

    /// The `k` most similar images with their cosine similarity, best first.
    /// Images of equal similarity come in the order of their ids.
    ///
    /// An image without features has a descriptor of zeros and a similarity of 0
    /// to everything.
    pub fn search(&self, descriptor: &[f32], k: usize) -> Result<Vec<(usize, f32)>> {
        let query = self.unit(descriptor)?;
        let mut found: Vec<(usize, f32)> = (0..self.len())
            .into_par_iter()
            .with_min_len(ROWS_PER_THREAD)
            .map(|i| (self.ids[i], similarity(&query, self.row(i))))
            .collect();
        found.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        found.truncate(k);
        Ok(found)
    }

    /// The pairs of images from two sets that are each other's most similar one,
    /// if they are at least `min_similarity` alike. The most similar pair comes
    /// first.
    ///
    /// This is a strict filter for the first links between two recordings of one
    /// place: an image that resembles many others is the best one of only one of
    /// them. Among equally similar images the one added first counts.
    ///
    /// ```
    /// use cv_features::retrieval::GlobalIndex;
    ///
    /// let (mut monday, mut friday) = (GlobalIndex::new(2), GlobalIndex::new(2));
    /// monday.add(0, &[1.0, 0.0])?;
    /// monday.add(1, &[0.6, 0.8])?;
    /// friday.add(7, &[0.0, 1.0])?;
    ///
    /// // Image 0 of Monday also has a most similar image, but not the other way round.
    /// let pairs = monday.mutual_nearest(&friday, 0.5)?;
    /// assert_eq!(pairs.len(), 1);
    /// assert_eq!((pairs[0].id, pairs[0].other, pairs[0].similarity), (1, 7, 0.8));
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn mutual_nearest(
        &self,
        other: &GlobalIndex,
        min_similarity: f32,
    ) -> Result<Vec<MutualMatch>> {
        if self.dim != other.dim {
            return Err(self.wrong_length(other.dim));
        }
        // The best row for each row of `self` and of `other`, in one pass.
        type Best = (f32, usize);
        const NONE: Best = (f32::NEG_INFINITY, usize::MAX);
        let better = |a: Best, b: Best| {
            if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                b
            } else {
                a
            }
        };
        let (rows, columns) = (0..self.len())
            .into_par_iter()
            .fold(
                || (Vec::new(), vec![NONE; other.len()]),
                |(mut rows, mut columns): (Vec<(usize, Best)>, Vec<Best>), i| {
                    let mut best = NONE;
                    for (j, column) in columns.iter_mut().enumerate() {
                        let similarity = similarity(self.row(i), other.row(j));
                        best = better(best, (similarity, j));
                        *column = better(*column, (similarity, i));
                    }
                    rows.push((i, best));
                    (rows, columns)
                },
            )
            .reduce(
                || (Vec::new(), vec![NONE; other.len()]),
                |(mut rows, mut columns), (more_rows, more_columns)| {
                    rows.extend(more_rows);
                    for (a, b) in columns.iter_mut().zip(more_columns) {
                        *a = better(*a, b);
                    }
                    (rows, columns)
                },
            );
        let mut pairs: Vec<MutualMatch> = rows
            .into_iter()
            .filter(|&(i, (similarity, j))| {
                similarity >= min_similarity && columns.get(j).is_some_and(|best| best.1 == i)
            })
            .map(|(i, (similarity, j))| MutualMatch {
                id: self.ids[i],
                other: other.ids[j],
                similarity,
            })
            .collect();
        pairs.sort_by(|a, b| {
            let by_similarity = b.similarity.total_cmp(&a.similarity);
            by_similarity.then((a.id, a.other).cmp(&(b.id, b.other)))
        });
        Ok(pairs)
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.rows[i * self.dim..(i + 1) * self.dim]
    }

    /// A descriptor of the right length, scaled to length one.
    fn unit(&self, descriptor: &[f32]) -> Result<Vec<f32>> {
        if descriptor.len() != self.dim {
            return Err(self.wrong_length(descriptor.len()));
        }
        check_finite(descriptor)?;
        let mut row = descriptor.to_vec();
        normalize(&mut row);
        Ok(row)
    }

    fn wrong_length(&self, len: usize) -> Error {
        Error::DimensionMismatch(format!(
            "a global descriptor of length {len} for an index of length {}",
            self.dim
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::test_support::seeded;
    use rand::RngExt;

    fn random_index(seed: u64, dim: usize, count: usize) -> (GlobalIndex, Vec<Vec<f32>>) {
        let mut rng = seeded(seed);
        let mut index = GlobalIndex::new(dim);
        let images: Vec<Vec<f32>> = (0..count)
            .map(|_| (0..dim).map(|_| rng.random::<f32>() - 0.5).collect())
            .collect();
        for (i, image) in images.iter().enumerate() {
            index.add(100 + i, image).unwrap();
        }
        (index, images)
    }

    /// The search is exact: it agrees with the similarity of every pair, whatever
    /// the length of the vectors and however many threads there are.
    #[test]
    fn search_ranks_all_images_by_cosine() {
        let (index, images) = random_index(3, 37, 200);
        let (_, queries) = random_index(4, 37, 5);
        for query in &queries {
            let mut expected: Vec<(usize, f32)> = images
                .iter()
                .enumerate()
                .map(|(i, image)| (100 + i, cosine_similarity(query, image)))
                .collect();
            expected.sort_by(|a, b| b.1.total_cmp(&a.1));
            let scaled: Vec<f32> = query.iter().map(|v| v * 1e3).collect();
            let found = index.search(&scaled, 12).unwrap();
            assert_eq!(found.len(), 12);
            for (f, e) in found.iter().zip(&expected) {
                assert_eq!(f.0, e.0);
                assert!((f.1 - e.1).abs() < 1e-6);
            }
        }
        assert_eq!(index.search(&queries[0], 1000).unwrap().len(), 200);
        assert!(index.search(&queries[0], 0).unwrap().is_empty());
    }

    #[test]
    fn mutual_pairs_agree_with_two_searches() {
        let (a, images_a) = random_index(5, 8, 60);
        let (b, images_b) = random_index(6, 8, 45);
        let mut expected = Vec::new();
        for (i, image) in images_a.iter().enumerate() {
            let (j, similarity) = b.search(image, 1).unwrap()[0];
            let back = a.search(&images_b[j - 100], 1).unwrap()[0].0;
            if back == 100 + i && similarity >= 0.7 {
                expected.push((100 + i, j));
            }
        }
        let mut found: Vec<(usize, usize)> = a
            .mutual_nearest(&b, 0.7)
            .unwrap()
            .iter()
            .map(|m| (m.id, m.other))
            .collect();
        found.sort_unstable();
        assert!(expected.len() > 5 && expected.len() < 45);
        assert_eq!(found, expected);
        let sorted = a.mutual_nearest(&b, -1.0).unwrap();
        assert!(sorted.is_sorted_by(|x, y| x.similarity >= y.similarity));
    }

    #[test]
    fn mutual_pairs_of_equal_images_take_the_first() {
        let (mut a, mut b) = (GlobalIndex::new(2), GlobalIndex::new(2));
        for id in [4, 2, 9] {
            a.add(id, &[1.0, 1.0]).unwrap();
            b.add(id + 10, &[2.0, 2.0]).unwrap();
        }
        let pairs = a.mutual_nearest(&b, 0.5).unwrap();
        assert_eq!(pairs.len(), 1);
        assert_eq!((pairs[0].id, pairs[0].other), (4, 14));
        assert!(
            a.mutual_nearest(&GlobalIndex::new(2), 0.0)
                .unwrap()
                .is_empty()
        );
        assert!(
            GlobalIndex::new(2)
                .mutual_nearest(&a, 0.0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_vector_of_zeros_is_like_nothing_and_large_numbers_do_not_overflow() {
        let mut index = GlobalIndex::new(2);
        index.add(0, &[0.0, 0.0]).unwrap();
        index.add(1, &[1e38, 1e38]).unwrap();
        index.add(2, &[-1.0, -1.0]).unwrap();
        let found = index.search(&[1e-30, 1e-30], 3).unwrap();
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [1, 0, 2]);
        assert!((found[0].1 - 1.0).abs() < 1e-6 && found[1].1 == 0.0);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 0.0]), 0.0);
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
    }

    #[test]
    fn wrong_input_is_an_error() {
        let mut index = GlobalIndex::new(2);
        assert!(index.add(0, &[1.0]).is_err());
        assert!(index.add(0, &[1.0, f32::NAN]).is_err());
        assert!(index.is_empty());
        assert!(index.search(&[1.0, 2.0, 3.0], 1).is_err());
        assert!(index.search(&[f32::INFINITY, 0.0], 1).is_err());
        assert!(index.mutual_nearest(&GlobalIndex::new(3), 0.0).is_err());
        assert!(mean_pool(&[vec![1.0f32], vec![1.0, 2.0]]).is_err());
        assert!(mean_pool(&[[f32::NAN]]).is_err());
        assert!(mean_pool(&[Vec::<u8>::new()]).is_err());
        for p in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(gem_pool(&[[1.0f32]], p).is_err());
        }
        assert!(mean_pool::<f32, Vec<f32>>(&[]).unwrap().is_empty());
        assert!(gem_pool::<u8, Vec<u8>>(&[], 3.0).unwrap().is_empty());
    }

    /// Two binary descriptors: bits both have, one has, none has.
    #[test]
    fn a_binary_descriptor_is_pooled_bit_by_bit() {
        let pooled = mean_pool(&[[0b0000_0011u8], [0b0000_0001u8]]).unwrap();
        // The means are 1, 0 and six times -1: a length of sqrt(7).
        let one = 1.0 / 7f32.sqrt();
        assert!((pooled[0] - one).abs() < 1e-6);
        assert_eq!(pooled[1], 0.0);
        assert!(pooled[2..].iter().all(|v| (v + one).abs() < 1e-6));
    }

    #[test]
    fn gem_lies_between_the_mean_and_the_maximum() {
        let features = [[0.2f32, 0.9, 0.0], [0.4, 0.1, 0.5]];
        let mean = mean_pool(&features).unwrap();
        for (a, b) in gem_pool(&features, 1.0).unwrap().iter().zip(&mean) {
            assert!((a - b).abs() < 1e-5);
        }
        let mut maximum = vec![0.4f32, 0.9, 0.5];
        normalize(&mut maximum);
        // The mean of two powers falls short of the maximum by 2^(1/p) in every
        // component alike, which the scaling removes.
        for (a, b) in gem_pool(&features, 80.0).unwrap().iter().zip(&maximum) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    /// Powers of 400 leave the range of `f64`: 0.1^400 is 0 and 10^400 infinite.
    /// By hand, the mean of two powers is the maximum over 2^(1/p), the same factor
    /// for each component.
    #[test]
    fn gem_works_with_a_large_exponent() {
        for unit in [0.01f32, 1.0, 100.0] {
            let pooled = gem_pool(&[[0.3 * unit, 0.0], [0.0, 0.4 * unit]], 400.0).unwrap();
            assert!((pooled[0] - 0.6).abs() < 1e-6, "{pooled:?}");
            assert!((pooled[1] - 0.8).abs() < 1e-6, "{pooled:?}");
        }
    }

    /// Towards an exponent of 0 the generalised mean becomes the geometric one:
    /// 3 from 1 and 9, and 4 from 2 and 8.
    #[test]
    fn gem_works_with_a_tiny_exponent() {
        for p in [1e-9f32, 1e-30] {
            let pooled = gem_pool(&[[1.0f32, 2.0], [9.0, 8.0]], p).unwrap();
            assert!((pooled[0] - 0.6).abs() < 1e-6, "{pooled:?}");
            assert!((pooled[1] - 0.8).abs() < 1e-6, "{pooled:?}");
        }
    }

    /// The inner product of a vector of length one with itself may round to a
    /// little more than one, for which `acos` is not a number.
    #[test]
    fn a_similarity_is_never_above_one() {
        let (index, images) = random_index(7, 37, 300);
        for (i, image) in images.iter().enumerate() {
            let best = index.search(image, 1).unwrap()[0];
            assert_eq!(best.0, 100 + i);
            assert!(best.1 <= 1.0 && best.1 > 1.0 - 1e-6, "{best:?}");
        }
        let pairs = index.mutual_nearest(&index, 0.9).unwrap();
        assert_eq!(pairs.len(), 300);
        assert!(pairs.iter().all(|m| m.id == m.other && m.similarity <= 1.0));
    }
}
