//! Inverted-file image database over bag-of-words vectors.

use crate::retrieval::{BowVector, Vocabulary};
use std::cmp::Ordering;
use std::collections::HashMap;

/// An image database backed by an inverted file over bag-of-words vectors.
///
/// Images are added as descriptor sets and converted to TF-IDF bag-of-words
/// vectors using the database vocabulary. [`BowDatabase::build`] constructs the
/// inverted lists; [`BowDatabase::search`] then finds the most similar images,
/// looking only at those that share a word with the query.
///
/// ```
/// use cv_features::retrieval::{BowDatabase, BowVector, Vocabulary};
///
/// // Two images of three descriptors. A real one has hundreds.
/// let images = [
///     [[0x00u8; 4], [0x0f; 4], [0xff; 4]],
///     [[0x33; 4], [0xcc; 4], [0xff; 4]],
/// ];
/// let vocabulary = Vocabulary::train(&images.concat(), 5, 10, 0);
/// let mut database = BowDatabase::new(vocabulary);
/// for (id, image) in images.iter().enumerate() {
///     database.add(id, image);
/// }
/// database.build();
///
/// let query = BowVector::from_descriptors(database.vocabulary(), &images[1]);
/// let found = database.search(&query, 2);
/// assert_eq!(found[0].0, 1);
/// assert!((found[0].1 - 1.0).abs() < 1e-6);
/// assert!(found[1].1 < 0.5);
/// ```
pub struct BowDatabase {
    vocabulary: Vocabulary,
    entries: Vec<(usize, BowVector)>,
    /// Per word the images that have it, as indices into `entries`, and its
    /// weight there.
    inverted: Vec<Vec<(usize, f32)>>,
    /// Length of each image's vector as `search` weighs it.
    norms: Vec<f32>,
    /// Length of each image's TF-IDF vector.
    lengths: Vec<f32>,
    built: bool,
}

impl BowDatabase {
    /// Create an empty database that uses `vocabulary` to build word vectors.
    pub fn new(vocabulary: Vocabulary) -> Self {
        Self {
            vocabulary,
            entries: Vec::new(),
            inverted: Vec::new(),
            norms: Vec::new(),
            lengths: Vec::new(),
            built: false,
        }
    }

    /// Add an image's descriptors under `image_id`.
    ///
    /// The descriptors are converted to a bag-of-words vector immediately. Any
    /// previously built index is invalidated until [`BowDatabase::build`] is
    /// called again.
    pub fn add<D: AsRef<[u8]>>(&mut self, image_id: usize, descriptors: &[D]) {
        self.add_vector(
            image_id,
            BowVector::from_descriptors(&self.vocabulary, descriptors),
        );
    }

    /// Add an image whose bag-of-words vector, over
    /// [`BowDatabase::vocabulary`], is already known.
    ///
    /// Assigning descriptors to words is nearly all of the cost of
    /// [`BowDatabase::add`]; this is for callers that need the vector
    /// themselves as well.
    pub fn add_vector(&mut self, image_id: usize, vector: BowVector) {
        self.entries.push((image_id, vector));
        self.built = false;
    }

    /// Every image with its bag-of-words vector, in the order they were added.
    pub fn entries(&self) -> &[(usize, BowVector)] {
        &self.entries
    }

    /// Build the inverted lists from every image added so far.
    ///
    /// Must be called (again after new `add`s) before [`BowDatabase::search`] or
    /// [`BowDatabase::query`] returns results.
    pub fn build(&mut self) {
        let mut inverted = vec![Vec::new(); self.vocabulary.k()];
        for (entry, (_, bow)) in self.entries.iter().enumerate() {
            for &(word, weight) in &bow.entries {
                if let Some(list) = inverted.get_mut(word as usize) {
                    list.push((entry, weight));
                }
            }
        }
        self.inverted = inverted;
        self.norms = self.entries.iter().map(|(_, bow)| self.norm(bow)).collect();
        self.lengths = self.entries.iter().map(|(_, bow)| bow.norm_l2()).collect();
        self.built = true;
    }

    /// Number of images in the database (built or not).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the database holds no images.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether the inverted index has been built since the last modification.
    pub fn is_built(&self) -> bool {
        self.built
    }

    /// The vocabulary backing this database.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// The up to `k` images most similar to `query`, best first, with a
    /// similarity between 0 and 1. Images of equal similarity come in the order
    /// of their ids.
    ///
    /// The similarity is the cosine of the angle between the two word vectors, so
    /// an image with many features or many repeated ones does not win by its size.
    /// For it a word counts with the square root of its frequency, because one
    /// repeated structure says less than many different ones, times
    /// `ln(1 + images / images with the word)`.
    ///
    /// Only images that share a word with the query are returned. An id that was
    /// added more than once stands for as many images here, whereas
    /// [`BowDatabase::query`] adds up their scores. The result is
    /// empty when the index has not been built, `k == 0`, or the query is empty.
    pub fn search(&self, query: &BowVector, k: usize) -> Vec<(usize, f32)> {
        if !self.built || k == 0 {
            return Vec::new();
        }
        let query_norm = self.norm(query);
        let mut sums = vec![0.0f32; self.entries.len()];
        for &(word, weight) in &query.entries {
            let Some(list) = self.inverted.get(word as usize) else {
                continue;
            };
            let factor = self.word_factor(word);
            let query_weight = damped(weight) * factor * factor;
            for &(entry, weight) in list {
                sums[entry] += query_weight * damped(weight);
            }
        }
        // Rounding may lift an equal image a little above 1.
        let similarity = |i: usize, sum: f32| (sum / (query_norm * self.norms[i])).min(1.0);
        let mut found: Vec<(usize, f32)> = sums
            .into_iter()
            .enumerate()
            .filter(|&(_, sum)| sum > 0.0)
            .map(|(i, sum)| (self.entries[i].0, similarity(i, sum)))
            .collect();
        found.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        found.truncate(k);
        found
    }

    /// Length of a word vector as [`BowDatabase::search`] weighs it.
    fn norm(&self, bow: &BowVector) -> f32 {
        let square =
            |&(word, weight): &(u32, f32)| (damped(weight) * self.word_factor(word)).powi(2);
        bow.entries.iter().map(square).sum::<f32>().sqrt()
    }

    /// What the square root of a TF-IDF weight is multiplied with to get the
    /// weight of [`BowDatabase::search`]. It replaces the inverse document
    /// frequency of the training by that of the images.
    fn word_factor(&self, word: u32) -> f32 {
        let images = self.inverted.get(word as usize).map_or(0, Vec::len).max(1);
        let rarity = (self.entries.len() as f32 / images as f32).ln_1p();
        rarity / self.vocabulary.idf(word).sqrt()
    }

    /// The up to `k` images most similar to `query` by the cosine of the angle
    /// between the plain TF-IDF vectors: 1 for the same shares of the same words.
    ///
    /// A word that repeats often weighs more here than in [`BowDatabase::search`],
    /// which finds the right image more often. Use this one where the score has to
    /// be that of the vectors in [`BowDatabase::entries`].
    ///
    /// Results are `(image_id, score)` pairs sorted by descending score, with ties
    /// broken by ascending image id. Images without a word in common with the query
    /// are never returned. The result is empty when the index has not been built,
    /// `k == 0`, or the query is empty.
    pub fn query(&self, query: &BowVector, k: usize) -> Vec<(usize, f32)> {
        if !self.built || k == 0 || query.is_empty() {
            return Vec::new();
        }

        let norm = query.norm_l2();
        if norm <= 0.0 {
            return Vec::new();
        }
        let mut scores: HashMap<usize, f32> = HashMap::new();
        for &(word, query_weight) in &query.entries {
            let query_weight = query_weight / norm;
            if let Some(list) = self.inverted.get(word as usize) {
                for &(entry, weight) in list {
                    // Zero if every word of the image has an idf of zero.
                    if self.lengths[entry] > 0.0 {
                        *scores.entry(self.entries[entry].0).or_insert(0.0) +=
                            query_weight * weight / self.lengths[entry];
                    }
                }
            }
        }

        let mut results: Vec<(usize, f32)> = scores.into_iter().collect();
        results.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        results.truncate(k);
        results
    }
}

/// Square root of a word's weight. A negative one, which only a caller can make,
/// counts as none.
fn damped(weight: f32) -> f32 {
    weight.max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::test_support::{flip_bits, random_descriptor, seeded};
    use rand::RngExt;

    const DIM: usize = 32;
    const POOL_SIZE: usize = 50;
    const IMAGES: usize = 20;
    const WORDS_PER_IMAGE: usize = 15;

    /// Build a database of synthetic images drawn from a shared descriptor pool,
    /// returning the database and each image's descriptors.
    fn build_database(seed: u64) -> (BowDatabase, Vec<Vec<Vec<u8>>>) {
        let mut rng = seeded(seed);
        let pool: Vec<Vec<u8>> = (0..POOL_SIZE)
            .map(|_| random_descriptor(&mut rng, DIM))
            .collect();

        // One word per pool descriptor keeps the shared structure explicit.
        let vocab = Vocabulary::train(&pool, POOL_SIZE, 10, 99);
        let mut db = BowDatabase::new(vocab);

        let mut images = Vec::new();
        for image_id in 0..IMAGES {
            let mut idx: Vec<usize> = (0..POOL_SIZE).collect();
            for a in 0..WORDS_PER_IMAGE {
                let b = rng.random_range(a..POOL_SIZE);
                idx.swap(a, b);
            }
            let descs: Vec<Vec<u8>> = idx[..WORDS_PER_IMAGE]
                .iter()
                .map(|&j| pool[j].clone())
                .collect();
            db.add(image_id, &descs);
            images.push(descs);
        }
        db.build();
        (db, images)
    }

    /// A vector made beforehand stands for the descriptors it was made from.
    #[test]
    fn an_added_vector_is_an_added_image() {
        let (db, images) = build_database(11);
        let mut same = BowDatabase::new(db.vocabulary().clone());
        for (id, descriptors) in images.iter().enumerate() {
            let vector = BowVector::from_descriptors(db.vocabulary(), descriptors);
            assert_eq!(db.entries()[id].0, id);
            assert_eq!(db.entries()[id].1.entries, vector.entries);
            same.add_vector(id, vector);
        }
        assert!(!same.is_built());
        same.build();
        for (_, query) in db.entries() {
            assert_eq!(same.query(query, IMAGES), db.query(query, IMAGES));
        }
    }

    /// A wall of bricks, one word only, has the longest vector: its inner
    /// product with the query was 0.5 idf^2 against 0.375 idf^2 for the exact
    /// copy. The cosines are 0.5 / sqrt(0.375) = 0.8165 and 1.
    #[test]
    fn an_exact_copy_outranks_an_image_of_one_repeated_word() {
        let d = [[0x00u8; 32], [0xff; 32], [0x0f; 32], [0xf0; 32]];
        let mut db = BowDatabase::new(Vocabulary::train(&d, 4, 5, 1));
        let scene = [d[0], d[0], d[1], d[2]];
        db.add(0, &scene);
        db.add(1, &[d[0]; 4]);
        db.build();
        let query = BowVector::from_descriptors(db.vocabulary(), &scene);
        let found = db.query(&query, 2);
        assert_eq!([found[0].0, found[1].0], [0, 1], "{found:?}");
        assert!((found[0].1 - 1.0).abs() < 1e-6, "{found:?}");
        assert!(
            (found[1].1 - 0.5 / 0.375f32.sqrt()).abs() < 1e-6,
            "{found:?}"
        );
    }

    #[test]
    fn exact_copy_retrieves_image_first() {
        let (db, images) = build_database(7);
        assert_eq!(db.len(), IMAGES);
        assert!(db.is_built());

        for &target in &[0usize, 5, 13, IMAGES - 1] {
            let query = BowVector::from_descriptors(db.vocabulary(), &images[target]);
            let results = db.query(&query, 3);
            assert_eq!(
                results.first().map(|&(id, _)| id),
                Some(target),
                "exact query for image {target} must rank it first: {results:?}"
            );
        }
    }

    /// Word `i` is the byte with only bit `i` set. Each is trained on one
    /// descriptor, so all have the same inverse document frequency.
    fn bit_vocabulary() -> Vocabulary {
        let words = word_image(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let vocabulary = Vocabulary::train(&words, 8, 0, 0);
        assert!(words.iter().all(|w| vocabulary.nearest_word(w).1 == 0));
        vocabulary
    }

    /// One descriptor per entry of `words`.
    fn word_image(words: &[u8]) -> Vec<[u8; 1]> {
        words.iter().map(|w| [1u8 << w]).collect()
    }

    /// The similarity by hand. Word 0 is in all three images, word 1 in two and
    /// words 2 and 3 in one: weights ln 2, ln 2.5 and ln 4. That the training saw
    /// word 1 nine times must not matter.
    #[test]
    fn search_is_the_cosine_of_damped_counts() {
        let training = word_image(&[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3]);
        let vocabulary = Vocabulary::train(&training, 4, 0, 0);
        assert_eq!(vocabulary.k(), 4);
        assert!(vocabulary.idf(vocabulary.nearest_word(&[2]).0) < 1.3);
        assert!(vocabulary.idf(vocabulary.nearest_word(&[1]).0) > 2.8);
        let mut db = BowDatabase::new(vocabulary);
        db.add(5, &word_image(&[0, 1, 1, 1, 1]));
        db.add(6, &word_image(&[0, 2]));
        db.add(7, &word_image(&[0, 1, 3]));
        db.build();
        let query = BowVector::from_descriptors(db.vocabulary(), &word_image(&[1, 0]));
        let (all, two, one) = (2f64.ln(), 2.5f64.ln(), 4f64.ln());
        let length = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let q = length(&[all, two]);
        // The square roots of the counts are 1 and 2 in the first image.
        let expected = [
            (7, (all * all + two * two) / (q * length(&[all, two, one]))),
            (
                5,
                (all * all + 2.0 * two * two) / (q * length(&[all, 2.0 * two])),
            ),
            (6, all * all / (q * length(&[all, one]))),
        ];
        let mut found = db.search(&query, 9);
        assert!(found.is_sorted_by(|a, b| a.1 >= b.1));
        assert_eq!(db.search(&query, 1), found[..1]);
        found.sort_by_key(|f| [7, 5, 6].iter().position(|id| *id == f.0));
        assert_eq!(found.len(), 3);
        for (f, e) in found.iter().zip(expected) {
            assert_eq!(f.0, e.0);
            assert!((f64::from(f.1) - e.1).abs() < 1e-6, "{f:?} {e:?}");
        }
    }

    /// Image 1 repeats one word forty times. By the plain inner product it beat
    /// the right image.
    #[test]
    fn a_repeated_word_does_not_win_the_search() {
        let mut db = BowDatabase::new(bit_vocabulary());
        db.add(0, &word_image(&[0, 1, 2, 3]));
        db.add(1, &word_image(&[0; 40]));
        db.add(2, &word_image(&[4, 5, 6, 7]));
        db.build();
        let query = BowVector::from_descriptors(db.vocabulary(), &word_image(&[0, 0, 1, 2]));
        let found = db.search(&query, 3);
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [0, 1]);
    }

    /// Words that every image has still count, or a database of one image, or of
    /// images that are all alike, would find nothing.
    #[test]
    fn search_works_on_few_and_equal_images() {
        let mut db = BowDatabase::new(bit_vocabulary());
        let image = word_image(&[1, 2, 2]);
        let query = BowVector::from_descriptors(db.vocabulary(), &image);
        assert!(db.search(&query, 3).is_empty());
        db.add(9, &image);
        assert!(db.search(&query, 3).is_empty(), "not built yet");
        db.build();
        assert_eq!(db.search(&query, 3).len(), 1);
        for id in [8, 3] {
            db.add(id, &image);
        }
        db.add(1, &[] as &[[u8; 1]]);
        db.build();
        let found = db.search(&query, 9);
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [3, 8, 9]);
        assert!(found.iter().all(|f| (f.1 - 1.0).abs() < 1e-6));
        assert!(db.search(&query, 0).is_empty());
        assert!(db.search(&BowVector::default(), 3).is_empty());
        // Two images under one id are two images.
        db.add(3, &image);
        db.build();
        let found = db.search(&query, 9);
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [3, 3, 8, 9]);
    }

    #[test]
    fn perturbed_copy_retrieves_image_in_top_three() {
        let (db, images) = build_database(7);
        let target = 9usize;

        let mut rng = seeded(321);
        let mut perturbed = images[target].clone();
        for (i, desc) in perturbed.iter_mut().enumerate() {
            if i % 5 == 0 {
                // Simulate mismatches/outliers by replacing a few descriptors.
                *desc = random_descriptor(&mut rng, DIM);
            } else {
                *desc = flip_bits(&mut rng, desc, 3);
            }
        }

        let query = BowVector::from_descriptors(db.vocabulary(), &perturbed);
        let results = db.query(&query, 3);
        assert!(
            results.iter().any(|&(id, _)| id == target),
            "perturbed query for image {target} must appear in top-3: {results:?}"
        );
    }

    #[test]
    fn ties_break_by_image_id() {
        let (db, images) = build_database(7);
        // Rebuild a small database where three images share identical content.
        let mut tied = BowDatabase::new(db.vocabulary().clone());
        let descs = images[2].clone();
        for id in [7usize, 2, 5] {
            tied.add(id, &descs);
        }
        tied.build();

        let query = BowVector::from_descriptors(tied.vocabulary(), &descs);
        let ids: Vec<usize> = tied
            .query(&query, 3)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec![2, 5, 7]);
    }

    #[test]
    fn empty_database_and_empty_query_are_sane() {
        let mut db = BowDatabase::new(Vocabulary::train::<Vec<u8>>(&[], 0, 0, 1));
        assert!(db.is_empty());
        assert!(!db.is_built());

        let empty_query = BowVector::default();
        assert!(db.query(&empty_query, 5).is_empty());

        // Building an empty database is safe and queries still return nothing.
        db.build();
        assert!(db.query(&empty_query, 5).is_empty());

        // Adding an image with no descriptors keeps it queryable but empty.
        db.add(0, &[] as &[Vec<u8>]);
        db.build();
        assert_eq!(db.len(), 1);
        assert!(db.query(&empty_query, 5).is_empty());
    }
}
