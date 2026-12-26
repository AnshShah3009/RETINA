//! Spatial Hash Grid for O(1) amortized neighbor queries on uniform distributions.
//!
//! Inspired by NVIDIA Warp's `HashGrid`. Points are hashed into cells of fixed size,
//! then sorted by cell for cache-friendly neighbor iteration. Radius queries check
//! only the 27 neighboring cells (3×3×3 stencil).
//!
//! Best for: particle simulations, ICP with bounded correspondence distance,
//! uniform point clouds. For highly non-uniform data, prefer KDTree.

use nalgebra::Point3;

/// Spatial hash grid with sort-based construction and O(1) cell lookup.
pub struct HashGrid {
    cell_size: f32,
    inv_cell_size: f32,
    table_size: usize,
    /// Points sorted by cell hash for cache locality.
    sorted_points: Vec<Point3<f32>>,
    /// Original indices of sorted points.
    sorted_indices: Vec<usize>,
    /// First point index in sorted array for each hash bucket.
    cell_start: Vec<u32>,
    /// Number of points in each hash bucket.
    cell_count: Vec<u32>,
}

const HASH_P1: u32 = 73856093;
const HASH_P2: u32 = 19349663;
const HASH_P3: u32 = 83492791;

#[inline]
fn hash_cell(ix: i32, iy: i32, iz: i32, table_size: usize) -> usize {
    let h = (ix.wrapping_mul(HASH_P1 as i32) as u32)
        ^ (iy.wrapping_mul(HASH_P2 as i32) as u32)
        ^ (iz.wrapping_mul(HASH_P3 as i32) as u32);
    (h as usize) % table_size
}

fn is_finite(p: &Point3<f32>) -> bool {
    p.iter().all(|c| c.is_finite())
}

impl HashGrid {
    /// Build a hash grid from points with the given cell size.
    ///
    /// `cell_size` should typically be set to the query radius for optimal performance.
    /// Table size is automatically chosen as the next power of 2 >= 2*n_points.
    ///
    /// Points that are not finite are left out: they are near nothing.
    pub fn build(points: &[Point3<f32>], cell_size: f32) -> Self {
        let n = points.len();
        let table_size = (n * 2).next_power_of_two().max(256);
        let inv_cell_size = 1.0 / cell_size;

        // Compute cell hash for each point
        let mut entries: Vec<(usize, usize)> = points
            .iter()
            .enumerate()
            .filter(|(_, p)| is_finite(p))
            .map(|(i, p)| {
                let ix = (p.x * inv_cell_size).floor() as i32;
                let iy = (p.y * inv_cell_size).floor() as i32;
                let iz = (p.z * inv_cell_size).floor() as i32;
                (hash_cell(ix, iy, iz, table_size), i)
            })
            .collect();

        // Sort by hash for cache-friendly access
        entries.sort_unstable_by_key(|e| e.0);

        let sorted_points: Vec<_> = entries.iter().map(|&(_, i)| points[i]).collect();
        let sorted_indices: Vec<_> = entries.iter().map(|&(_, i)| i).collect();

        // Build cell_start / cell_count arrays
        let mut cell_start = vec![u32::MAX; table_size];
        let mut cell_count = vec![0u32; table_size];

        for (pos, &(hash, _)) in entries.iter().enumerate() {
            cell_count[hash] += 1;
            if cell_start[hash] == u32::MAX {
                cell_start[hash] = pos as u32;
            }
        }

        Self {
            cell_size,
            inv_cell_size,
            table_size,
            sorted_points,
            sorted_indices,
            cell_start,
            cell_count,
        }
    }

    /// Calls `f` once with the position in the sorted arrays of every point in
    /// the cells that the box of half side `radius` around `query` touches.
    /// Cells can share a bucket, so other points come up too. A query that is
    /// not finite meets none.
    fn visit(&self, query: &Point3<f32>, radius: f32, mut f: impl FnMut(usize)) {
        if !is_finite(query) {
            return;
        }
        // A fixed 3×3×3 stencil is only complete when radius <= cell_size, so
        // derive the extent from the radius; otherwise larger radii would
        // silently miss neighbours.
        let r = (radius * self.inv_cell_size).ceil();
        let centre = query.map(|c| (c * self.inv_cell_size).floor());
        // With more cells than points, or cells that i32 cannot count, looking
        // at every point is faster, and certain to end.
        let is_countable = centre.iter().all(|c| c.abs() + r < i32::MAX as f32 * 0.5);
        if !is_countable || (2.0 * r + 1.0).powi(3) > self.len().max(27) as f32 {
            (0..self.len()).for_each(f);
            return;
        }
        let r = r as i32;
        let [qx, qy, qz] = [centre.x, centre.y, centre.z].map(|c| c as i32);
        let mut buckets = Vec::with_capacity(27);
        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    let h = hash_cell(qx + dx, qy + dy, qz + dz, self.table_size);
                    if self.cell_start[h] != u32::MAX {
                        buckets.push(h);
                    }
                }
            }
        }
        buckets.sort_unstable();
        buckets.dedup();
        for h in buckets {
            let start = self.cell_start[h] as usize;
            (start..start + self.cell_count[h] as usize).for_each(&mut f);
        }
    }

    /// Find all points within `radius` of `query`. Returns (original_index, squared_distance).
    pub fn radius_search(&self, query: &Point3<f32>, radius: f32) -> Vec<(usize, f32)> {
        let radius_sq = radius * radius;
        let mut results = Vec::new();
        self.visit(query, radius, |i| {
            let dist_sq = (self.sorted_points[i] - query).norm_squared();
            if dist_sq <= radius_sq {
                results.push((self.sorted_indices[i], dist_sq));
            }
        });
        results
    }

    /// Find the nearest point to `query` within `max_radius`.
    /// Returns (original_index, point, squared_distance).
    pub fn nearest(
        &self,
        query: &Point3<f32>,
        max_radius: f32,
    ) -> Option<(usize, Point3<f32>, f32)> {
        let max_sq = max_radius * max_radius;
        let mut best: Option<(usize, Point3<f32>, f32)> = None;
        self.visit(query, max_radius, |i| {
            let p = self.sorted_points[i];
            let dist_sq = (p - query).norm_squared();
            if dist_sq <= max_sq && best.is_none_or(|(_, _, d)| dist_sq < d) {
                best = Some((self.sorted_indices[i], p, dist_sq));
            }
        });
        best
    }

    /// Number of points in the grid.
    pub fn len(&self) -> usize {
        self.sorted_points.len()
    }

    /// Whether the grid is empty.
    pub fn is_empty(&self) -> bool {
        self.sorted_points.is_empty()
    }

    /// The cell size used for hashing.
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_grid_basic() {
        let points = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.1, 0.0, 0.0),
            Point3::new(1.0, 1.0, 1.0),
            Point3::new(1.1, 1.0, 1.0),
            Point3::new(5.0, 5.0, 5.0),
        ];

        let grid = HashGrid::build(&points, 0.5);
        assert_eq!(grid.len(), 5);

        // Query near origin should find first two points
        let results = grid.radius_search(&Point3::new(0.05, 0.0, 0.0), 0.2);
        assert_eq!(results.len(), 2);

        // Query far away should find nothing
        let results = grid.radius_search(&Point3::new(10.0, 10.0, 10.0), 0.5);
        assert_eq!(results.len(), 0);

        // Nearest to (1.05, 1.0, 1.0) should be point 2 (1.0, 1.0, 1.0) — distance 0.05
        let nearest = grid.nearest(&Point3::new(1.05, 1.0, 1.0), 0.5);
        assert!(nearest.is_some());
        assert_eq!(nearest.unwrap().0, 2);
    }

    #[test]
    fn test_hash_grid_vs_brute_force() {
        // Generate random points and verify HashGrid matches brute-force
        let n = 1000;
        let points: Vec<_> = (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                Point3::new(t.cos() * 2.0, t.sin() * 2.0, t * 0.1)
            })
            .collect();

        let grid = HashGrid::build(&points, 0.3);
        let query = Point3::new(1.0, 0.0, 0.0);
        let radius = 0.3;

        let hash_results = grid.radius_search(&query, radius);

        // Brute force
        let brute_results: Vec<(usize, f32)> = points
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let d = (p - query).norm_squared();
                if d <= radius * radius {
                    Some((i, d))
                } else {
                    None
                }
            })
            .collect();

        // Same count
        assert_eq!(
            hash_results.len(),
            brute_results.len(),
            "HashGrid found {} vs brute force {}",
            hash_results.len(),
            brute_results.len()
        );

        // Same indices (order may differ)
        let mut h_idx: Vec<_> = hash_results.iter().map(|r| r.0).collect();
        let mut b_idx: Vec<_> = brute_results.iter().map(|r| r.0).collect();
        h_idx.sort();
        b_idx.sort();
        assert_eq!(h_idx, b_idx);
    }

    #[test]
    fn test_hash_grid_radius_larger_than_cell_size() {
        let points = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.5, 0.0, 0.0)];
        let grid = HashGrid::build(&points, 1.0);

        // The second point is two cells away, so a fixed 3×3×3 stencil
        // (offset 1) would miss it; the derived extent must include it.
        let results = grid.radius_search(&Point3::new(0.0, 0.0, 0.0), 2.6);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_hash_grid_nearest_radius_larger_than_cell_size() {
        // Both points sit outside the 3×3×3 stencil around the query cell.
        let points = vec![Point3::new(2.5, 0.0, 0.0), Point3::new(5.0, 0.0, 0.0)];
        let grid = HashGrid::build(&points, 1.0);

        let nearest = grid.nearest(&Point3::new(0.0, 0.0, 0.0), 6.0);
        assert_eq!(nearest.map(|n| n.0), Some(0));
    }

    #[test]
    fn a_radius_far_larger_than_the_cells_ends() {
        let points = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(300.0, 0.0, 0.0)];
        let grid = HashGrid::build(&points, 0.01);
        let query = Point3::new(200.0, 0.0, 0.0);
        for radius in [250.0, 1e12, f32::INFINITY] {
            assert_eq!(grid.nearest(&query, radius).map(|n| n.0), Some(1));
            assert_eq!(grid.radius_search(&query, radius).len(), 2);
        }
    }

    /// A depth image as a cloud can be NaN for the most part. Those points used
    /// to be in cell 0, and a query at one of them looked at all points.
    #[test]
    fn points_that_are_not_finite_cost_and_find_nothing() {
        let bad = Point3::new(f32::NAN, 0.0, 0.0);
        let mut points = vec![bad; 1000];
        points[7] = Point3::new(0.1, 0.1, 0.1);
        points[9] = Point3::new(0.2, 0.1, f32::NEG_INFINITY);
        let grid = HashGrid::build(&points, 1.0);
        let looked_at = |query: &Point3<f32>| {
            let mut count = 0;
            grid.visit(query, 1.0, |_| count += 1);
            count
        };
        assert_eq!(looked_at(&points[7]), 1);
        assert_eq!(looked_at(&bad), 0);
        let found = grid.radius_search(&points[7], 1.0);
        assert_eq!(found, [(7, 0.0)]);
        assert_eq!(grid.nearest(&bad, 1.0), None);
    }
}
