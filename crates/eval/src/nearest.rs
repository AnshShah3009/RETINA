//! Exact nearest-neighbour distance for the reconstruction metrics.

/// Ranges of this many points or fewer are scanned instead of split.
const LEAF: usize = 16;

/// A k-d tree over the finite points of a set, stored as a reordered copy: the
/// middle element of a range splits it, with the lower half of the range on one
/// side and the upper half on the other.
pub(crate) struct NearestIndex {
    points: Vec<[f64; 3]>,
    /// Split axis of the range whose middle element has this index.
    axes: Vec<u8>,
}

impl NearestIndex {
    pub(crate) fn new(points: &[[f64; 3]]) -> Self {
        // A point with a NaN or infinite coordinate is at a NaN or infinite
        // distance from everything, so it is never the nearest one.
        let mut points: Vec<[f64; 3]> = points
            .iter()
            .filter(|p| p.iter().all(|c| c.is_finite()))
            .copied()
            .collect();
        let mut axes = vec![0; points.len()];
        split(&mut points, &mut axes);
        Self { points, axes }
    }

    /// Smallest squared distance from `p` to a point of the set, or infinity if
    /// the set has no finite point or `p` is not finite.
    ///
    /// The value has the same bits as the minimum of [`squared_distance`] over
    /// the whole set. A subtree is skipped only when the distance to its split
    /// plane along one axis, squared, is already no smaller than the best found.
    /// Rounding is monotonic, so the computed distance to any point behind that
    /// plane is at least as large.
    pub(crate) fn squared_distance(&self, p: &[f64; 3]) -> f64 {
        let mut best = f64::INFINITY;
        if p.iter().all(|c| c.is_finite()) {
            self.search(0, self.points.len(), p, &mut best);
        }
        best
    }

    fn search(&self, lo: usize, hi: usize, p: &[f64; 3], best: &mut f64) {
        if hi - lo <= LEAF {
            for q in &self.points[lo..hi] {
                *best = best.min(squared_distance(p, q));
            }
            return;
        }
        let mid = lo + (hi - lo) / 2;
        let split = &self.points[mid];
        *best = best.min(squared_distance(p, split));
        let axis = self.axes[mid] as usize;
        let to_plane = p[axis] - split[axis];
        let (near, far) = if to_plane < 0.0 {
            ((lo, mid), (mid + 1, hi))
        } else {
            ((mid + 1, hi), (lo, mid))
        };
        self.search(near.0, near.1, p, best);
        if to_plane * to_plane < *best {
            self.search(far.0, far.1, p, best);
        }
    }
}

/// Split `points` at the median of its widest axis, then each half in turn.
fn split(points: &mut [[f64; 3]], axes: &mut [u8]) {
    if points.len() <= LEAF {
        return;
    }
    let extent = |axis: usize| {
        let (lo, hi) = points
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p[axis]), hi.max(p[axis]))
            });
        hi - lo
    };
    let extents = [extent(0), extent(1), extent(2)];
    let axis = (0..3)
        .max_by(|&a, &b| extents[a].total_cmp(&extents[b]))
        .unwrap_or(0);

    let mid = points.len() / 2;
    points.select_nth_unstable_by(mid, |a, b| a[axis].total_cmp(&b[axis]));
    axes[mid] = axis as u8;
    let (low, high) = points.split_at_mut(mid);
    let (low_axes, high_axes) = axes.split_at_mut(mid);
    split(low, low_axes);
    split(&mut high[1..], &mut high_axes[1..]);
}

pub(crate) fn squared_distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full-range xorshift: reproducible, and no dependency for a test.
    struct Rng(u64);

    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn cloud(
            &mut self,
            n: usize,
            mut shape: impl FnMut([f64; 3]) -> [f64; 3],
        ) -> Vec<[f64; 3]> {
            (0..n)
                .map(|_| shape([self.unit(), self.unit(), self.unit()]))
                .collect()
        }
    }

    fn scan(points: &[[f64; 3]], p: &[f64; 3]) -> f64 {
        points
            .iter()
            .map(|q| squared_distance(p, q))
            .fold(f64::INFINITY, f64::min)
    }

    fn assert_same_as_scan(points: &[[f64; 3]], queries: &[[f64; 3]], what: &str) {
        let index = NearestIndex::new(points);
        for q in queries {
            assert_eq!(
                index.squared_distance(q).to_bits(),
                scan(points, q).to_bits(),
                "{what}: {} points, query {q:?}",
                points.len()
            );
        }
    }

    #[test]
    fn matches_a_full_scan_bit_for_bit() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for n in [
            0,
            1,
            2,
            LEAF,
            LEAF + 1,
            2 * LEAF + 1,
            2 * LEAF + 2,
            100,
            3000,
        ] {
            let queries = rng.cloud(200, |p| p.map(|c| c * 1.5 - 0.25));
            let volume = rng.cloud(n, |p| p);
            assert_same_as_scan(&volume, &queries, "volume");
            assert_same_as_scan(&volume, &volume, "volume against itself");
            // A scanned surface, a line, and a grid full of equal coordinates.
            let surface = rng.cloud(n, |[x, y, _]| [x, y, 0.1 * (x * 9.0).sin()]);
            assert_same_as_scan(&surface, &queries, "surface");
            let line = rng.cloud(n, |[x, _, _]| [0.5, x, 0.5]);
            assert_same_as_scan(&line, &queries, "line");
            let grid = rng.cloud(n, |p| p.map(|c| (c * 4.0).floor() * 0.25));
            assert_same_as_scan(&grid, &queries, "grid");
            assert_same_as_scan(&grid, &grid, "grid against itself");
            // Far from the origin the subtractions round.
            let far = rng.cloud(n, |p| p.map(|c| c + 4.5e6));
            assert_same_as_scan(&far, &far, "far");
        }
    }

    #[test]
    fn matches_a_full_scan_on_non_finite_and_huge_input() {
        let special = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            -f64::MAX,
            1e200,
            5e-324,
            0.0,
            -0.0,
        ];
        let mut points = Vec::new();
        for &a in &special {
            for &b in &special {
                points.push([a, b, 1.0]);
                points.push([1.0, a, b]);
            }
        }
        assert_same_as_scan(&points, &points, "special values");
        let nan = vec![[f64::NAN; 3]; 20];
        assert_same_as_scan(&nan, &points, "nothing finite");
    }
}
