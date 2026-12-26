//! VLAD: one global descriptor from the local descriptors of an image.

use super::global::{DescriptorValue, check_finite, dot, normalize, rows};
use cv_core::{Error, Result};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

/// More training descriptors per centre than this do not move the centres.
const TRAINING_PER_CENTRE: usize = 256;

/// Fewest descriptors worth a thread of their own.
const DESCRIPTORS_PER_THREAD: usize = 64;

/// Vector of locally aggregated descriptors (Jégou et al. 2010).
///
/// A bag of words counts how many local descriptors are nearest to each of its
/// centres. VLAD adds up where they lie around the centre, so a few dozen centres
/// tell as much as thousands of words, and every image gets one vector of a fixed
/// length that [`GlobalIndex`](super::GlobalIndex) can search. The sum of each
/// centre is scaled to length one ("intra-normalisation", Arandjelović and
/// Zisserman 2013), which keeps repeated texture from drowning the rest.
///
/// Binary descriptors work as well as real ones. Their centres are means of bits,
/// not majorities, which finds clearly more images again.
///
/// ```
/// use cv_features::retrieval::{GlobalIndex, Vlad};
///
/// // Three images with two descriptors each. A real one has hundreds.
/// let images = [
///     [[0x00u8; 32], [0xf0; 32]],
///     [[0x01; 32], [0xff; 32]],
///     [[0x03; 32], [0x3f; 32]],
/// ];
/// let vlad = Vlad::train(&images.concat(), 2, 10, 0)?;
/// let mut index = GlobalIndex::new(vlad.dim());
/// for (id, image) in images.iter().enumerate() {
///     index.add(id, &vlad.describe(image)?)?;
/// }
/// let found = index.search(&vlad.describe(&images[1])?, 1)?;
/// assert_eq!(found[0].0, 1);
/// # Ok::<(), cv_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Vlad {
    /// Length of a local descriptor as real numbers.
    local_dim: usize,
    /// One centre after the other.
    centres: Vec<f32>,
    /// Half the squared length of each centre.
    offsets: Vec<f32>,
}

impl Vlad {
    /// Finds `centres` centres among the local descriptors of many images, with
    /// `iterations` rounds of k-means from a k-means++ start.
    ///
    /// 64 to 256 centres are usual; ten rounds are enough. Of more than 256
    /// descriptors per centre an evenly spaced part is used. `seed` fixes the
    /// result. There are fewer centres if there are fewer different descriptors.
    ///
    /// The descriptors have to be finite and of one length, less than about 1e19
    /// as vectors, and there has to be at least one.
    pub fn train<T: DescriptorValue, D: AsRef<[T]>>(
        descriptors: &[D],
        centres: usize,
        iterations: usize,
        seed: u64,
    ) -> Result<Self> {
        if descriptors.is_empty() || centres == 0 {
            return Err(Error::InvalidInput(
                "VLAD needs descriptors and at least one centre".into(),
            ));
        }
        let most = centres.saturating_mul(TRAINING_PER_CENTRE);
        let step = descriptors.len().div_ceil(most).max(1);
        let sample: Vec<&[T]> = descriptors
            .iter()
            .step_by(step)
            .map(AsRef::as_ref)
            .collect();
        let (values, dim) = rows(&sample)?;
        check_squares(&values, dim)?;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut found = Self::from_centres(spread(&values, dim, centres, &mut rng), dim)?;
        for _ in 0..iterations {
            let moved = found.means(&values);
            found = Self::from_centres(moved, dim)?;
        }
        Ok(found)
    }

    /// From the [`centres`](Vlad::centres) of an earlier training, one after the
    /// other, each of `local_dim` numbers.
    pub fn from_centres(centres: Vec<f32>, local_dim: usize) -> Result<Self> {
        if local_dim == 0 || centres.is_empty() || !centres.len().is_multiple_of(local_dim) {
            return Err(Error::DimensionMismatch(format!(
                "{} numbers are not centres of length {local_dim}",
                centres.len()
            )));
        }
        check_finite(&centres)?;
        check_squares(&centres, local_dim)?;
        let offsets = centres
            .chunks_exact(local_dim)
            .map(|c| 0.5 * dot(c, c))
            .collect();
        Ok(Self {
            local_dim,
            centres,
            offsets,
        })
    }

    /// The centres, one after the other, to be stored.
    pub fn centres(&self) -> &[f32] {
        &self.centres
    }

    /// Length of a local descriptor as real numbers: 256 for the 32 bytes of ORB,
    /// 128 for SIFT.
    pub fn local_dim(&self) -> usize {
        self.local_dim
    }

    /// Length of the global descriptor: the number of centres times
    /// [`local_dim`](Vlad::local_dim).
    pub fn dim(&self) -> usize {
        self.centres.len()
    }

    /// The global descriptor of an image, of length one.
    ///
    /// An image without local descriptors gets a vector of zeros, which resembles
    /// nothing. So does one whose descriptors add up to nothing around each centre.
    /// Descriptors of another length than those of the training are an error.
    pub fn describe<T: DescriptorValue, D: AsRef<[T]>>(
        &self,
        descriptors: &[D],
    ) -> Result<Vec<f32>> {
        let (values, dim) = rows(descriptors)?;
        if dim != self.local_dim && !descriptors.is_empty() {
            return Err(Error::DimensionMismatch(format!(
                "descriptors of {dim} numbers for centres of {}",
                self.local_dim
            )));
        }
        check_squares(&values, self.local_dim)?;
        let mut global = vec![0.0f32; self.dim()];
        let mut counts = vec![0usize; self.offsets.len()];
        for (row, centre) in values
            .chunks_exact(self.local_dim)
            .zip(self.assign(&values))
        {
            counts[centre] += 1;
            let at = centre * self.local_dim..(centre + 1) * self.local_dim;
            let centre = &self.centres[at.clone()];
            for ((sum, x), c) in global[at].iter_mut().zip(row).zip(centre) {
                *sum += x - c;
            }
        }
        let sums = global.chunks_exact_mut(self.local_dim);
        for ((sum, count), offset) in sums.zip(counts).zip(&self.offsets) {
            // A centre may be the mean of just the descriptors of this image. What
            // is left of their sum is rounding, which must not be scaled up.
            let rounding = 1e-5 * count as f32 * (2.0 * offset).sqrt();
            if dot(sum, sum).sqrt() <= rounding {
                sum.fill(0.0);
            }
            normalize(sum);
        }
        normalize(&mut global);
        Ok(global)
    }

    /// The nearest centre of every row. The first one wins a tie.
    fn assign(&self, values: &[f32]) -> Vec<usize> {
        values
            .par_chunks_exact(self.local_dim)
            .with_min_len(DESCRIPTORS_PER_THREAD)
            .map(|row| {
                let mut best = (f32::INFINITY, 0);
                let centres = self.centres.chunks_exact(self.local_dim);
                for (i, (centre, offset)) in centres.zip(&self.offsets).enumerate() {
                    // Half the squared distance, less what all centres share.
                    let distance = offset - dot(row, centre);
                    if distance < best.0 {
                        best = (distance, i);
                    }
                }
                best.1
            })
            .collect()
    }

    /// The mean of the rows nearest to each centre. A centre without rows stays.
    fn means(&self, values: &[f32]) -> Vec<f32> {
        let mut sums = vec![0.0f64; self.centres.len()];
        let mut counts = vec![0usize; self.offsets.len()];
        for (row, centre) in values.chunks_exact(self.local_dim).zip(self.assign(values)) {
            counts[centre] += 1;
            let sum = &mut sums[centre * self.local_dim..][..self.local_dim];
            for (sum, &v) in sum.iter_mut().zip(row) {
                *sum += f64::from(v);
            }
        }
        let mut means = self.centres.clone();
        for ((mean, sum), &count) in means
            .chunks_exact_mut(self.local_dim)
            .zip(sums.chunks_exact(self.local_dim))
            .zip(&counts)
        {
            if count > 0 {
                for (m, s) in mean.iter_mut().zip(sum) {
                    *m = (s / count as f64) as f32;
                }
            }
        }
        means
    }
}

/// An error if the squared distance of two such rows may be infinite in `f32`.
fn check_squares(values: &[f32], dim: usize) -> Result<()> {
    // The distance is at most twice the length of the longer one.
    if values
        .chunks_exact(dim)
        .all(|row| (4.0 * dot(row, row)).is_finite())
    {
        return Ok(());
    }
    Err(Error::InvalidInput(
        "the numbers of a descriptor are too large".into(),
    ))
}

/// k-means++: up to `count` different rows, each picked with a probability
/// proportional to its squared distance from those before it.
fn spread(values: &[f32], dim: usize, count: usize, rng: &mut StdRng) -> Vec<f32> {
    let row = |i: usize| &values[i * dim..(i + 1) * dim];
    let n = values.len() / dim;
    let mut picked = row(rng.random_range(0..n)).to_vec();
    let mut distance = vec![f64::INFINITY; n];
    while picked.len() < count.saturating_mul(dim) {
        let last = &picked[picked.len() - dim..];
        distance
            .par_iter_mut()
            .zip(values.par_chunks_exact(dim))
            .with_min_len(DESCRIPTORS_PER_THREAD)
            .for_each(|(distance, row)| {
                let square = |(a, b): (&f32, &f32)| (a - b) * (a - b);
                let d: f32 = row.iter().zip(last).map(square).sum();
                *distance = distance.min(f64::from(d));
            });
        let total: f64 = distance.iter().sum();
        if total <= 0.0 {
            break; // Every row is a centre already.
        }
        let mut left = rng.random::<f64>() * total;
        let mut pick = None;
        for (i, &d) in distance.iter().enumerate().filter(|(_, d)| **d > 0.0) {
            pick = Some(i);
            left -= d;
            if left <= 0.0 {
                break;
            }
        }
        let Some(pick) = pick else { break };
        picked.extend_from_slice(row(pick));
    }
    picked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::GlobalIndex;
    use crate::retrieval::test_support::{flip_bits, random_descriptor, seeded};

    /// Two centres on the axis of x. By hand: 1 and 2 add up to (1.0, 1.5) around
    /// the first centre, the third lies (0.0, -2.0) from the second.
    #[test]
    fn residuals_add_up_around_the_nearest_centre() {
        let vlad = Vlad::from_centres(vec![0.0, 0.0, 10.0, 0.0], 2).unwrap();
        assert_eq!((vlad.dim(), vlad.local_dim()), (4, 2));
        let global = vlad
            .describe(&[[1.0f32, 0.5], [0.0, 1.0], [10.0, -2.0]])
            .unwrap();
        let (a, b) = (1.0 / 3.25f32.sqrt(), 1.5 / 3.25f32.sqrt());
        let half = 0.5f32.sqrt();
        for (found, expected) in global.iter().zip([a * half, b * half, 0.0, -half]) {
            assert!((found - expected).abs() < 1e-6, "{global:?}");
        }
    }

    /// The bits of a byte are read from the lowest one, as plus and minus one.
    #[test]
    fn a_binary_descriptor_is_a_vector_of_signs() {
        let vlad = Vlad::from_centres(vec![0.0; 8], 8).unwrap();
        let global = vlad.describe(&[[0b0000_0101u8]]).unwrap();
        let one = 1.0 / 8f32.sqrt();
        for (i, v) in global.iter().enumerate() {
            let expected = if i == 0 || i == 2 { one } else { -one };
            assert!((v - expected).abs() < 1e-6, "{global:?}");
        }
        // And a SIFT descriptor is one of 128 numbers.
        let sift = Vlad::from_centres(vec![0.0; 128], 128).unwrap();
        let mut bytes = [0u8; 128];
        (bytes[3], bytes[90]) = (30, 40);
        let global = sift.describe(&[bytes]).unwrap();
        assert!((global[3] - 0.6).abs() < 1e-6 && (global[90] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn training_finds_the_means_of_separate_clusters() {
        let mut rng = seeded(8);
        let truth = [[0.0f32, 0.0], [5.0, 1.0], [-3.0, 4.0]];
        let points: Vec<[f32; 2]> = (0..600)
            .map(|i| {
                let [x, y] = truth[i % 3];
                [x + rng.random::<f32>() - 0.5, y + rng.random::<f32>() - 0.5]
            })
            .collect();
        let vlad = Vlad::train(&points, 3, 10, 1).unwrap();
        for (c, _) in truth.iter().enumerate() {
            let members: Vec<_> = points.iter().skip(c).step_by(3).collect();
            let mean = [0, 1].map(|a| members.iter().map(|p| p[a]).sum::<f32>() / 200.0);
            let near = vlad
                .centres()
                .chunks(2)
                .any(|f| (f[0] - mean[0]).abs() < 1e-5 && (f[1] - mean[1]).abs() < 1e-5);
            assert!(near, "{mean:?} is not in {:?}", vlad.centres());
        }
    }

    /// An image is found again although a third of its descriptors are others and
    /// the rest have wrong bits. With few centres a bag of words cannot do this.
    #[test]
    fn a_changed_image_is_found_again() {
        let mut rng = seeded(21);
        let mut random = |n: usize| -> Vec<Vec<u8>> {
            (0..n).map(|_| random_descriptor(&mut rng, 32)).collect()
        };
        let images: Vec<Vec<Vec<u8>>> = (0..40).map(|_| random(60)).collect();
        let others = random(40 * 20);
        let vlad = Vlad::train(&images.concat(), 8, 5, 2).unwrap();
        let mut index = GlobalIndex::new(vlad.dim());
        for (id, image) in images.iter().enumerate() {
            index.add(id, &vlad.describe(image).unwrap()).unwrap();
        }
        for (id, image) in images.iter().enumerate() {
            let mut seen: Vec<Vec<u8>> = image[20..]
                .iter()
                .map(|d| flip_bits(&mut rng, d, 25))
                .collect();
            seen.extend_from_slice(&others[id * 20..(id + 1) * 20]);
            let found = index.search(&vlad.describe(&seen).unwrap(), 2).unwrap();
            assert_eq!(found[0].0, id);
            assert!(found[0].1 > found[1].1 + 0.1, "{found:?}");
        }
    }

    #[test]
    fn the_result_does_not_depend_on_the_threads_or_the_order() {
        let mut rng = seeded(13);
        let image: Vec<Vec<u8>> = (0..500).map(|_| random_descriptor(&mut rng, 32)).collect();
        let train = || Vlad::train(&image, 16, 4, 9).unwrap();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        assert_eq!(one.install(train), train());
        let vlad = train();
        assert_eq!(
            one.install(|| vlad.describe(&image).unwrap()),
            vlad.describe(&image).unwrap()
        );
        let image: Vec<Vec<u8>> = (0..300).map(|_| random_descriptor(&mut rng, 32)).collect();
        let mut turned = image.clone();
        turned.reverse();
        let similarity = dot(
            &vlad.describe(&image).unwrap(),
            &vlad.describe(&turned).unwrap(),
        );
        assert!((similarity - 1.0).abs() < 1e-5);
    }

    /// The offsets from a mean add up to nothing, but only up to rounding.
    #[test]
    fn rounding_is_not_taken_for_a_direction() {
        let mut rng = seeded(31);
        let image: Vec<Vec<u8>> = (0..30).map(|_| random_descriptor(&mut rng, 32)).collect();
        let vlad = Vlad::train(&image, 1, 1, 0).unwrap();
        assert!(vlad.describe(&image).unwrap().iter().all(|v| *v == 0.0));
        let part = vlad.describe(&image[1..]).unwrap();
        assert!((dot(&part, &part) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn fewer_different_descriptors_give_fewer_centres() {
        let descriptors = [[1.0f32, 2.0], [1.0, 2.0], [3.0, 4.0]];
        let vlad = Vlad::train(&descriptors, 8, 3, 0).unwrap();
        let mut centres = vlad.centres().to_vec();
        centres.sort_by(f32::total_cmp);
        assert_eq!(centres, [1.0, 2.0, 3.0, 4.0]);
        let most = Vlad::train(&descriptors, usize::MAX, 3, 0).unwrap();
        assert_eq!(most.dim(), 4);
    }

    #[test]
    fn wrong_input_is_an_error_and_an_empty_image_is_not() {
        assert!(Vlad::train::<u8, [u8; 32]>(&[], 4, 5, 0).is_err());
        assert!(Vlad::train(&[[0u8; 32]], 0, 5, 0).is_err());
        assert!(Vlad::train(&[[f32::NAN]], 1, 5, 0).is_err());
        assert!(Vlad::from_centres(vec![1.0; 5], 2).is_err());
        assert!(Vlad::from_centres(vec![1.0; 5], 0).is_err());
        assert!(Vlad::from_centres(Vec::new(), 2).is_err());
        let vlad = Vlad::from_centres(vec![0.0; 16], 8).unwrap();
        assert!(vlad.describe(&[[0u8; 2]]).is_err());
        assert!(vlad.describe(&[[f32::NAN; 8]]).is_err());
        assert_eq!(vlad.describe::<u8, Vec<u8>>(&[]).unwrap(), vec![0.0f32; 16]);
        // Finite numbers whose squares or sums are not.
        assert!(Vlad::from_centres(vec![1e20, 0.0], 2).is_err());
        assert!(Vlad::train(&[[1e20f32], [3e20]], 1, 5, 0).is_err());
        assert!(vlad.describe(&[[3e38f32; 8]; 2]).is_err());
        // The largest ones that work: opposite ends, 1.8e19 apart.
        let ends = [[9e18f32, 0.0], [-9e18, 0.0]];
        let vlad = Vlad::train(&ends, 2, 5, 0).unwrap();
        let mut centres: Vec<f32> = vlad.centres().iter().copied().step_by(2).collect();
        centres.sort_by(f32::total_cmp);
        assert_eq!(centres, [-9e18, 9e18]);
    }
}
