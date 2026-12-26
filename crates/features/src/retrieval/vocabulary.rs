//! Vocabulary (visual words) trained with k-medians in Hamming space for binary
//! descriptors and with k-means in Euclidean space for float ones.

use crate::matcher::DescriptorKind;
use crate::retrieval::hamming_distance;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

/// A trained vocabulary of visual words.
///
/// Each word is a `dim`-byte centroid. The descriptor length selects the
/// clustering (see [`DescriptorKind::from_len`]):
///
/// - binary descriptors use k-medians under the Hamming distance, with
///   centroids re-estimated by per-bit majority vote (`> 50%` of the assigned
///   descriptors have the bit set);
/// - float descriptors (128-byte SIFT) use k-means under the Euclidean
///   distance, with centroids re-estimated as the per-byte mean, rounded to the
///   nearest integer.
///
/// A cluster that loses all of its members keeps its previous centroid.
///
/// [`Vocabulary::train`] clusters all descriptors at once and compares each new
/// one with every word. [`Vocabulary::train_tree`] makes a tree of small
/// clusterings instead, whose cost grows with the logarithm of the number of
/// words. Both kinds work wherever a vocabulary is asked for.
#[derive(Debug, Clone)]
pub struct Vocabulary {
    centroids: Vec<Vec<u8>>,
    /// The way to the words, if they are the leaves of a tree.
    tree: Option<Tree>,
    dim: usize,
    kind: DescriptorKind,
    df: Vec<u32>,
    n_train: u32,
}

impl Vocabulary {
    /// Train a vocabulary of `k` words over `iterations` clustering iterations.
    ///
    /// `descriptors` is any slice of values coercible to `&[u8]` (all are
    /// assumed to share the same length, e.g. 32-byte ORB or 128-byte SIFT
    /// descriptors). `seed` deterministically fixes k-means++ initialization.
    ///
    /// Returns an empty vocabulary (zero words, `dim == 0`) when `descriptors`
    /// is empty or `k == 0`.
    pub fn train<D: AsRef<[u8]>>(
        descriptors: &[D],
        k: usize,
        iterations: usize,
        seed: u64,
    ) -> Self {
        let descs: Vec<&[u8]> = descriptors.iter().map(|d| d.as_ref()).collect();
        let n = descs.len();
        if n == 0 || k == 0 {
            return Self::empty();
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let centroids = cluster(&descs, k, iterations, &mut rng);
        Self::with_words(centroids, None, &descs)
    }

    /// Train a vocabulary of up to `branching^levels` words as a tree, after
    /// Nistér and Stewénius (2006): the descriptors are clustered into
    /// `branching` parts, each part again, and so on `levels` times. The words are
    /// the leaves, numbered from left to right.
    ///
    /// A new descriptor walks down the tree and so is compared with about
    /// `branching * levels` centroids instead of all words. The word it ends at
    /// is a near one, not always the nearest. A tree pays from some thousand words
    /// on. More branches and fewer levels give better words: 32 branches and 3
    /// levels find about as many images again as 4000 words without a tree, and
    /// describe an image over twenty times as fast; 10 branches and 4 levels find
    /// fewer.
    ///
    /// The other arguments are those of [`Vocabulary::train`]. A part of equal
    /// descriptors is not split, so there may be fewer words. Returns an empty
    /// vocabulary when `descriptors` is empty, `branching < 2` or `levels == 0`.
    ///
    /// ```
    /// use cv_features::retrieval::Vocabulary;
    ///
    /// // Four groups that share two bytes, of four descriptors each.
    /// let descriptors: Vec<[u8; 12]> = (0..16)
    ///     .map(|i| {
    ///         let (group, member) = (i / 4, i % 4);
    ///         let mut descriptor = [0; 12];
    ///         descriptor[2 * group..2 * group + 2].fill(0xff);
    ///         descriptor[8 + member] = 0xff;
    ///         descriptor
    ///     })
    ///     .collect();
    /// let vocabulary = Vocabulary::train_tree(&descriptors, 4, 3, 5, 0);
    /// assert_eq!(vocabulary.k(), 16);
    /// let (word, distance) = vocabulary.nearest_word(&descriptors[7]);
    /// assert_eq!(distance, 0);
    /// assert_eq!(vocabulary.word(word), Some(&descriptors[7][..]));
    /// ```
    pub fn train_tree<D: AsRef<[u8]>>(
        descriptors: &[D],
        branching: usize,
        levels: usize,
        iterations: usize,
        seed: u64,
    ) -> Self {
        let descs: Vec<&[u8]> = descriptors.iter().map(|d| d.as_ref()).collect();
        if descs.is_empty() || branching < 2 || levels == 0 {
            return Self::empty();
        }
        let (tree, words) = Tree::grow(&descs, branching, levels, iterations, seed);
        Self::with_words(words, Some(tree), &descs)
    }

    fn empty() -> Self {
        Self {
            centroids: Vec::new(),
            tree: None,
            dim: 0,
            kind: DescriptorKind::Binary,
            df: Vec::new(),
            n_train: 0,
        }
    }

    /// Counts how many training descriptors fell into each word. There has to be
    /// at least one descriptor.
    fn with_words(centroids: Vec<Vec<u8>>, tree: Option<Tree>, descs: &[&[u8]]) -> Self {
        let dim = descs[0].len();
        let mut vocabulary = Self {
            df: vec![0; centroids.len()],
            centroids,
            tree,
            dim,
            kind: DescriptorKind::from_len(dim),
            n_train: descs.len() as u32,
        };
        for w in vocabulary.nearest_words(descs) {
            vocabulary.df[w as usize] += 1;
        }
        vocabulary
    }

    /// Number of words in the vocabulary.
    pub fn k(&self) -> usize {
        self.centroids.len()
    }

    /// Descriptor length in bytes (`0` for an empty vocabulary).
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The kind of descriptor the vocabulary was trained on
    /// ([`DescriptorKind::Binary`] for an empty vocabulary).
    pub fn kind(&self) -> DescriptorKind {
        self.kind
    }

    /// Find the closest word to `descriptor`.
    ///
    /// Returns `(word_id, distance)`, where the distance is the Hamming distance
    /// for a binary vocabulary and the *squared* Euclidean distance over the
    /// bytes for a float one; ties resolve to the lowest word id. An empty
    /// vocabulary yields `(0, 0)`, and a descriptor of another length is
    /// `u32::MAX` away from every word. The word of a tree
    /// ([`Vocabulary::train_tree`]) is the one the descriptor ends at.
    pub fn nearest_word(&self, descriptor: &[u8]) -> (u32, u32) {
        match &self.tree {
            Some(tree) => {
                let word = tree.word(self.kind, descriptor);
                let centroid = &self.centroids[word as usize];
                (word, distance(self.kind, centroid, descriptor))
            }
            None => nearest(self.kind, &self.centroids, descriptor),
        }
    }

    /// The closest word to each descriptor, as [`Vocabulary::nearest_word`]
    /// finds it, on several threads.
    pub fn nearest_words<D: AsRef<[u8]>>(&self, descriptors: &[D]) -> Vec<u32> {
        let descriptors: Vec<&[u8]> = descriptors.iter().map(|d| d.as_ref()).collect();
        match &self.tree {
            Some(tree) => descriptors
                .par_iter()
                .map(|d| tree.word(self.kind, d))
                .collect(),
            None => assign(self.kind, &self.centroids, &descriptors),
        }
    }

    /// Inverse document frequency of `word`, derived from training statistics.
    ///
    /// `idf = ln((n_train + 1) / (df + 1)) + 1`, where `df` is the number of
    /// training descriptors assigned to the word. The value is always `>= 1`;
    /// out-of-range words and empty vocabularies return `1.0`.
    pub fn idf(&self, word: u32) -> f32 {
        let idx = word as usize;
        if self.n_train == 0 || idx >= self.df.len() {
            return 1.0;
        }
        let n = self.n_train as f32;
        let df = self.df[idx] as f32;
        ((n + 1.0) / (df + 1.0)).ln() + 1.0
    }

    /// Centroid bytes for `word`, or `None` if the word does not exist.
    pub fn word(&self, word: u32) -> Option<&[u8]> {
        self.centroids.get(word as usize).map(|c| c.as_slice())
    }
}

/// The nodes of a hierarchical vocabulary, the root first. The children of a node
/// lie next to each other.
#[derive(Debug, Clone)]
struct Tree {
    nodes: Vec<Node>,
    /// Parallel to `nodes`. The one of the root is never looked at.
    centroids: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Copy)]
enum Node {
    /// First child and number of children.
    Inner(usize, usize),
    /// A word.
    Leaf(u32),
}

/// A cluster: its centroid and its members.
type Cluster<'a> = (Vec<u8>, Vec<&'a [u8]>);

/// A node still to be split, with the training descriptors that reach it.
type Part<'a> = (usize, Vec<&'a [u8]>);

impl Tree {
    /// The tree and the centroid of each word.
    fn grow(
        descs: &[&[u8]],
        branching: usize,
        levels: usize,
        iterations: usize,
        seed: u64,
    ) -> (Self, Vec<Vec<u8>>) {
        let mut tree = Self {
            nodes: vec![Node::Leaf(0)],
            centroids: vec![descs[0].to_vec()],
        };
        let mut parts: Vec<Part> = vec![(0, descs.to_vec())];
        for _ in 0..levels {
            if parts.is_empty() {
                break;
            }
            // The random numbers of a node depend on nothing but its place.
            let split: Vec<Vec<Cluster>> = parts
                .par_iter()
                .map(|(node, members)| {
                    let mut rng = StdRng::seed_from_u64(seed.wrapping_add(*node as u64));
                    split(members, branching, iterations, &mut rng)
                })
                .collect();
            let mut next: Vec<Part> = Vec::new();
            for ((node, _), children) in parts.into_iter().zip(split) {
                if children.len() < 2 {
                    continue;
                }
                tree.nodes[node] = Node::Inner(tree.nodes.len(), children.len());
                for (centroid, members) in children {
                    next.push((tree.nodes.len(), members));
                    tree.nodes.push(Node::Leaf(0));
                    tree.centroids.push(centroid);
                }
            }
            parts = next;
        }
        let words = tree.number_the_leaves();
        (tree, words)
    }

    /// Numbers the leaves from left to right and returns their centroids.
    fn number_the_leaves(&mut self) -> Vec<Vec<u8>> {
        let mut words = Vec::new();
        let mut open = vec![0];
        while let Some(node) = open.pop() {
            match &mut self.nodes[node] {
                Node::Inner(first, count) => open.extend((*first..*first + *count).rev()),
                Node::Leaf(word) => {
                    *word = words.len() as u32;
                    words.push(self.centroids[node].clone());
                }
            }
        }
        words
    }

    /// The word `descriptor` ends at.
    fn word(&self, kind: DescriptorKind, descriptor: &[u8]) -> u32 {
        let mut node = 0;
        loop {
            match self.nodes[node] {
                Node::Leaf(word) => return word,
                Node::Inner(first, count) => {
                    let children = &self.centroids[first..first + count];
                    node = first + nearest(kind, children, descriptor).0 as usize;
                }
            }
        }
    }
}

/// Up to `count` clusters with their members. Clusters without members are left
/// out.
fn split<'a>(
    members: &[&'a [u8]],
    count: usize,
    iterations: usize,
    rng: &mut StdRng,
) -> Vec<Cluster<'a>> {
    if members.len() < 2 {
        return Vec::new();
    }
    let centroids = cluster(members, count.min(members.len()), iterations, rng);
    let kind = DescriptorKind::from_len(members[0].len());
    let words = assign(kind, &centroids, members);
    let mut clusters: Vec<_> = centroids.into_iter().map(|c| (c, Vec::new())).collect();
    for (member, word) in members.iter().zip(words) {
        clusters[word as usize].1.push(*member);
    }
    clusters.retain(|(_, members)| !members.is_empty());
    clusters
}

/// `k` centroids of at least one descriptor: k-medians or k-means, by their kind.
fn cluster(descs: &[&[u8]], k: usize, iterations: usize, rng: &mut StdRng) -> Vec<Vec<u8>> {
    let dim = descs[0].len();
    let kind = DescriptorKind::from_len(dim);
    let mut centroids = kmeans_plus_plus_init(kind, descs, k, rng);
    for _ in 0..iterations {
        let words = assign(kind, &centroids, descs);
        match kind {
            DescriptorKind::Binary => update_medians(&mut centroids, dim, descs, &words),
            DescriptorKind::Float => update_means(&mut centroids, dim, descs, &words),
        }
    }
    centroids
}

/// Distance the vocabulary clusters under: Hamming, or squared Euclidean.
fn distance(kind: DescriptorKind, a: &[u8], b: &[u8]) -> u32 {
    match kind {
        DescriptorKind::Binary => hamming_distance(a, b),
        DescriptorKind::Float => {
            if a.len() != b.len() {
                return u32::MAX;
            }
            // At most 128 * 255^2, far from the end of an `i32`.
            a.iter().zip(b).fold(0i32, |sum, (&x, &y)| {
                let d = i32::from((x as i16).wrapping_sub(y as i16));
                sum.wrapping_add(d.wrapping_mul(d))
            }) as u32
        }
    }
}

/// Return the nearest centroid index and its distance, resolving ties to the
/// lowest index. An empty centroid set yields `(0, 0)`.
fn nearest(kind: DescriptorKind, centroids: &[Vec<u8>], descriptor: &[u8]) -> (u32, u32) {
    if centroids.is_empty() {
        return (0, 0);
    }
    let mut best = 0usize;
    let mut best_dist = u32::MAX;
    for (i, c) in centroids.iter().enumerate() {
        let d = distance(kind, c, descriptor);
        if d < best_dist {
            best_dist = d;
            best = i;
        }
    }
    (best as u32, best_dist)
}

/// Nearest word of every descriptor, in input order.
fn assign(kind: DescriptorKind, centroids: &[Vec<u8>], descs: &[&[u8]]) -> Vec<u32> {
    descs
        .par_iter()
        .map(|d| nearest(kind, centroids, d).0)
        .collect()
}

/// Per-bit majority vote over each word's members.
fn update_medians(centroids: &mut [Vec<u8>], dim: usize, descs: &[&[u8]], words: &[u32]) {
    let dim_bits = dim * 8;
    let mut bit_sums = vec![vec![0u32; dim_bits]; centroids.len()];
    let mut counts = vec![0u32; centroids.len()];

    for (d, &w) in descs.iter().zip(words) {
        let w = w as usize;
        counts[w] += 1;
        for (bit, sum) in bit_sums[w].iter_mut().enumerate() {
            let byte = bit / 8;
            if byte < d.len() && (d[byte] >> (bit % 8)) & 1 == 1 {
                *sum += 1;
            }
        }
    }

    for (c, (&count, sums)) in counts.iter().zip(bit_sums.iter()).enumerate() {
        if count == 0 {
            continue; // Empty cluster: keep the previous centroid.
        }
        let mut new_c = vec![0u8; dim];
        for (bit, &sum) in sums.iter().enumerate() {
            if (sum as u64) * 2 > count as u64 {
                new_c[bit / 8] |= 1 << (bit % 8);
            }
        }
        centroids[c] = new_c;
    }
}

/// Per-byte rounded mean over each word's members.
fn update_means(centroids: &mut [Vec<u8>], dim: usize, descs: &[&[u8]], words: &[u32]) {
    let mut sums = vec![vec![0u64; dim]; centroids.len()];
    let mut counts = vec![0u64; centroids.len()];
    for (d, &w) in descs.iter().zip(words) {
        // A descriptor of another length is not comparable to any word.
        if d.len() != dim {
            continue;
        }
        let w = w as usize;
        counts[w] += 1;
        for (sum, &v) in sums[w].iter_mut().zip(d.iter()) {
            *sum += u64::from(v);
        }
    }
    for ((centroid, sum), &count) in centroids.iter_mut().zip(&sums).zip(&counts) {
        if count == 0 {
            continue; // Empty cluster: keep the previous centroid.
        }
        for (c, &s) in centroid.iter_mut().zip(sum) {
            *c = ((s + count / 2) / count) as u8;
        }
    }
}

/// Deterministic k-means++ seeding: spread initial centroids across the data
/// proportional to their squared distance from the nearest chosen centroid.
fn kmeans_plus_plus_init(
    kind: DescriptorKind,
    descs: &[&[u8]],
    k: usize,
    rng: &mut StdRng,
) -> Vec<Vec<u8>> {
    let squared = |a: &[u8], b: &[u8]| -> f64 {
        let d = distance(kind, a, b) as f64;
        match kind {
            DescriptorKind::Binary => d * d,
            // Already the squared distance.
            DescriptorKind::Float => d,
        }
    };
    let n = descs.len();
    let mut centroids = Vec::with_capacity(k);

    let first = rng.random_range(0..n);
    centroids.push(descs[first].to_vec());
    let mut dist2: Vec<f64> = descs.iter().map(|d| squared(d, &centroids[0])).collect();

    while centroids.len() < k {
        let total: f64 = dist2.iter().sum();
        let pick = if total <= 0.0 {
            // All remaining points coincide with existing centroids.
            rng.random_range(0..n)
        } else {
            let r = rng.random::<f64>() * total;
            let mut acc = 0.0;
            let mut idx = n - 1;
            for (i, &w) in dist2.iter().enumerate() {
                acc += w;
                if acc >= r {
                    idx = i;
                    break;
                }
            }
            idx
        };

        let new_c = descs[pick].to_vec();
        for (i, d) in descs.iter().enumerate() {
            let nd = squared(d, &new_c);
            if nd < dist2[i] {
                dist2[i] = nd;
            }
        }
        centroids.push(new_c);
    }

    centroids
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::test_support::{flip_bits, seeded};

    /// Build three well-separated synthetic clusters around fixed bit patterns.
    fn make_clusters(dim: usize, per_cluster: usize, seed: u64) -> (Vec<Vec<u8>>, Vec<usize>) {
        let centers = [vec![0x00u8; dim], vec![0xffu8; dim], vec![0xaau8; dim]];
        let mut rng = seeded(seed);
        let mut descs = Vec::new();
        let mut labels = Vec::new();
        for (label, center) in centers.iter().enumerate() {
            for _ in 0..per_cluster {
                descs.push(flip_bits(&mut rng, center, 2));
                labels.push(label);
            }
        }
        (descs, labels)
    }

    #[test]
    fn train_separates_well_separated_clusters() {
        let (descs, labels) = make_clusters(16, 10, 42);
        let vocab = Vocabulary::train(&descs, 3, 20, 7);

        assert_eq!(vocab.k(), 3);
        assert_eq!(vocab.dim(), 16);

        let mut words_per_cluster: Vec<Vec<u32>> = vec![Vec::new(); 3];
        for (d, &label) in descs.iter().zip(labels.iter()) {
            let (w, _) = vocab.nearest_word(d);
            words_per_cluster[label].push(w);
        }

        for words in &words_per_cluster {
            assert!(
                words.iter().all(|&w| w == words[0]),
                "cluster split across words: {words:?}"
            );
        }
        let (w0, w1, w2) = (
            words_per_cluster[0][0],
            words_per_cluster[1][0],
            words_per_cluster[2][0],
        );
        assert_ne!(w0, w1);
        assert_ne!(w1, w2);
        assert_ne!(w0, w2);
    }

    #[test]
    fn nearest_word_returns_centroid_for_exact_member() {
        let (descs, _) = make_clusters(16, 10, 42);
        let vocab = Vocabulary::train(&descs, 3, 20, 7);

        // The first cluster's center is a majority of its (lightly perturbed)
        // members, so the trained centroid must equal it exactly.
        let center0 = vec![0x00u8; 16];
        let (word, dist) = vocab.nearest_word(&center0);
        assert_eq!(dist, 0, "centroid should coincide with the cluster center");
        assert_eq!(vocab.word(word), Some(center0.as_slice()));
    }

    #[test]
    fn words_of_many_descriptors_are_the_words_of_each() {
        let (descs, _) = make_clusters(32, 40, 5);
        let vocab = Vocabulary::train(&descs, 12, 5, 7);
        let one_by_one: Vec<u32> = descs.iter().map(|d| vocab.nearest_word(d).0).collect();
        assert_eq!(vocab.nearest_words(&descs), one_by_one);
        assert_eq!(vocab.nearest_words::<Vec<u8>>(&[]), Vec::<u32>::new());
    }

    /// Groups of groups: the first level has to find the four outer ones, the
    /// second the four in each. The tree then agrees with a search of all words.
    #[test]
    fn a_tree_finds_nested_clusters() {
        let mut rng = seeded(5);
        for dim in [32usize, 128] {
            let mut descs = Vec::new();
            for outer in 0..4usize {
                for inner in 0..4usize {
                    // Half the bytes tell the outer group and one in eight the
                    // inner one.
                    let mut center = vec![0u8; dim];
                    center[outer * dim / 8..(outer + 1) * dim / 8].fill(0xff);
                    center[dim / 2 + inner * dim / 32..][..dim / 32].fill(0xff);
                    for _ in 0..12 {
                        descs.push(flip_bits(&mut rng, &center, 2));
                    }
                }
            }
            let vocab = Vocabulary::train_tree(&descs, 4, 2, 10, 3);
            assert_eq!((vocab.k(), vocab.dim()), (16, dim));
            let words = vocab.nearest_words(&descs);
            let mut first_of_group: Vec<u32> = words.iter().step_by(12).copied().collect();
            for (group, first) in words.chunks(12).zip(&first_of_group) {
                assert!(group.iter().all(|w| w == first));
            }
            for (d, &word) in descs.iter().zip(&words) {
                assert_eq!(
                    vocab.nearest_word(d),
                    nearest(vocab.kind, &vocab.centroids, d)
                );
                assert_eq!(vocab.nearest_word(d).0, word);
            }
            // Every word stands for one group of twelve.
            first_of_group.sort_unstable();
            assert!(first_of_group.iter().copied().eq(0..16));
            assert!(vocab.df.iter().all(|&n| n == 12));
        }
    }

    #[test]
    fn a_tree_is_the_same_on_one_thread() {
        let mut rng = seeded(17);
        let descs: Vec<Vec<u8>> = (0..400)
            .map(|_| crate::retrieval::test_support::random_descriptor(&mut rng, 32))
            .collect();
        let train = || Vocabulary::train_tree(&descs, 5, 3, 4, 9);
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (a, b) = (train(), one.install(train));
        assert!(a.k() > 100 && a.k() <= 125);
        assert_eq!(a.centroids, b.centroids);
        assert_eq!(a.df, b.df);
        assert_eq!(a.df.iter().sum::<u32>(), 400);
    }

    #[test]
    fn a_tree_of_little_is_sane() {
        assert_eq!(Vocabulary::train_tree::<Vec<u8>>(&[], 4, 2, 5, 1).k(), 0);
        assert_eq!(Vocabulary::train_tree(&[[1u8, 2]], 1, 2, 5, 1).k(), 0);
        assert_eq!(Vocabulary::train_tree(&[[1u8, 2]], 4, 0, 5, 1).k(), 0);
        // Equal descriptors are one word, whatever is asked for.
        let vocab = Vocabulary::train_tree(&[[1u8, 2]; 9], 4, 3, 5, 1);
        assert_eq!(vocab.k(), 1);
        assert_eq!(vocab.nearest_word(&[1, 3]), (0, 1));
        assert_eq!(vocab.nearest_word(&[1, 2, 3]), (0, u32::MAX));
        // It is done when nothing is left to split, not after all the levels.
        let vocab = Vocabulary::train_tree(&[[1u8], [2], [4]], usize::MAX, usize::MAX, 5, 1);
        assert_eq!(vocab.k(), 3);
    }

    #[test]
    fn empty_training_is_sane() {
        let vocab = Vocabulary::train::<Vec<u8>>(&[], 5, 5, 1);
        assert_eq!(vocab.k(), 0);
        assert_eq!(vocab.dim(), 0);
        assert_eq!(vocab.nearest_word(&[]), (0, 0));
        assert_eq!(vocab.idf(0), 1.0);
        assert_eq!(vocab.word(0), None);

        let zero_k = Vocabulary::train::<Vec<u8>>(&[vec![0u8; 4]], 0, 5, 1);
        assert_eq!(zero_k.k(), 0);
    }

    /// SIFT descriptors live in Euclidean space: bins of 127 and 128 are one
    /// level apart although they differ in all 8 bits, and 0 and 128 are far
    /// apart although they differ in one.
    #[test]
    fn sift_length_descriptors_are_clustered_by_euclidean_distance() {
        let mut descs = Vec::new();
        for i in 0..40u8 {
            // Around 127.5 in every bin, crossing the 127/128 bit boundary.
            descs.push(vec![126 + i % 4; 128]);
            // Around 1.5: one bit from 128..=131, 126 levels away.
            descs.push(vec![i % 4; 128]);
        }
        let vocab = Vocabulary::train(&descs, 2, 10, 3);
        assert_eq!(vocab.kind(), DescriptorKind::Float);
        let bright: Vec<u32> = descs
            .iter()
            .step_by(2)
            .map(|d| vocab.nearest_word(d).0)
            .collect();
        let dark: Vec<u32> = descs
            .iter()
            .skip(1)
            .step_by(2)
            .map(|d| vocab.nearest_word(d).0)
            .collect();
        assert!(bright.iter().all(|&w| w == bright[0]), "{bright:?}");
        assert!(dark.iter().all(|&w| w == dark[0]), "{dark:?}");
        assert_ne!(bright[0], dark[0]);
        // The mean of 126..=129 is 127.5, rounded up.
        assert_eq!(vocab.word(bright[0]), Some([128u8; 128].as_slice()));
        assert_eq!(vocab.nearest_word(&[130; 128]), (bright[0], 128 * 4));
        // Another length is not comparable.
        assert_eq!(vocab.nearest_word(&[130; 32]).1, u32::MAX);
    }
}
