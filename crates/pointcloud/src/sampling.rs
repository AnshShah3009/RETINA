//! Picking a well spread subset of a cloud.

use cv_core::{Error, PointCloud, Result};
use nalgebra::Point3;

/// Points per bucket at most: small enough to skip most of the cloud, large
/// enough that the distance loop is worth vectorising.
const BUCKET: usize = 64;

/// Pick points that are far from each other.
///
/// Starts with point `start` and then always takes the point farthest from
/// everything taken so far, as Open3D's
/// `farthest_point_down_sample(count, start)` and OpenCV 5's
/// `farthestPointSampling`. It stops at `count` points, or when every point is
/// nearer than `min_distance` to a taken one; use 0 for no such limit. Of
/// equally far points the one with the lowest index is taken.
///
/// Returns indices into the cloud in the order in which they were taken. There
/// are fewer than `count` if the cloud has fewer distinct points. Points with a
/// non-finite coordinate are never taken.
///
/// The result is that of the usual scan over all points, but whole buckets of
/// points that the new point cannot be nearest to are skipped, so the time
/// grows far more slowly than `count` times the size of the cloud.
///
/// # Errors
///
/// [`Error::InvalidInput`] if `start` is not the index of a point with a finite
/// position (so also for an empty cloud), or `min_distance` is negative or NaN.
///
/// # Example
///
/// ```
/// use cv_core::PointCloud;
/// use cv_pointcloud::farthest_point_sampling;
/// use nalgebra::Point3;
///
/// let points = (0..9).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect();
/// let cloud = PointCloud::new(points);
/// assert_eq!(farthest_point_sampling(&cloud, 4, 0, 0.0)?, [0, 8, 4, 2]);
/// assert_eq!(farthest_point_sampling(&cloud, 9, 0, 3.0)?, [0, 8, 4]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn farthest_point_sampling(
    pc: &PointCloud,
    count: usize,
    start: usize,
    min_distance: f32,
) -> Result<Vec<usize>> {
    let finite = |p: &Point3<f32>| p.iter().all(|v| v.is_finite());
    let Some(first) = pc.points.get(start).filter(|p| finite(p)) else {
        return Err(Error::InvalidInput(format!(
            "start {start} is not a finite point of a cloud of {}",
            pc.points.len()
        )));
    };
    if min_distance.is_nan() || min_distance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "minimum distance {min_distance} is negative"
        )));
    }
    if count == 0 {
        return Ok(Vec::new());
    }

    let mut indices: Vec<usize> = (0..pc.points.len())
        .filter(|&i| finite(&pc.points[i]))
        .collect();
    let count = count.min(indices.len());
    let mut buckets = Vec::with_capacity(2 * indices.len() / BUCKET + 1);
    split(&pc.points, &mut indices, &mut buckets);

    let limit = min_distance * min_distance;
    let mut taken = Vec::with_capacity(count);
    let mut next = (start, *first);
    loop {
        taken.push(next.0);
        if taken.len() == count {
            break;
        }
        let from = [next.1.x, next.1.y, next.1.z];
        let mut best = (0.0f32, usize::MAX);
        for bucket in &mut buckets {
            if bucket.gap(from) < bucket.farthest.0 {
                bucket.update(from);
            }
            best = farther(best, bucket.farthest);
        }
        // Distance 0: only copies of taken points are left.
        if best.0 <= 0.0 || best.0 < limit {
            break;
        }
        next = (best.1, pc.points[best.1]);
    }
    Ok(taken)
}

/// The larger squared distance; of equal ones the lower index.
fn farther(a: (f32, usize), b: (f32, usize)) -> (f32, usize) {
    if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
        b
    } else {
        a
    }
}

/// Points close to each other, with their squared distances to the nearest
/// point taken.
struct Bucket {
    points: [Vec<f32>; 3],
    index: Vec<usize>,
    nearest: Vec<f32>,
    farthest: (f32, usize),
    low: [f32; 3],
    high: [f32; 3],
}

impl Bucket {
    /// Squared distance from `p` to the bounding box. Every operation here is
    /// the one `update` performs, on a difference that is no larger, and
    /// rounding is monotonic, so it never exceeds the distance `update` would
    /// compute: skipping a bucket cannot change the result.
    fn gap(&self, p: [f32; 3]) -> f32 {
        let d: [f32; 3] =
            std::array::from_fn(|a| (self.low[a] - p[a]).max(p[a] - self.high[a]).max(0.0));
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    }

    fn update(&mut self, p: [f32; 3]) {
        let [x, y, z] = &self.points;
        for (((near, x), y), z) in self.nearest.iter_mut().zip(x).zip(y).zip(z) {
            let d = [x - p[0], y - p[1], z - p[2]];
            let d = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            *near = if d < *near { d } else { *near };
        }
        self.farthest = (self.nearest.iter().zip(&self.index))
            .fold((0.0, usize::MAX), |best, (&d, &i)| farther(best, (d, i)));
    }
}

/// Splits the points at the median of their longest side until each part fits a
/// bucket.
fn split(points: &[Point3<f32>], indices: &mut [usize], buckets: &mut Vec<Bucket>) {
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for &i in indices.iter() {
        for a in 0..3 {
            low[a] = low[a].min(points[i][a]);
            high[a] = high[a].max(points[i][a]);
        }
    }
    if indices.len() > BUCKET {
        let side = |a: usize| high[a] - low[a];
        let axis = (1..3).fold(0, |b, a| if side(a) > side(b) { a } else { b });
        let middle = indices.len() / 2;
        indices
            .select_nth_unstable_by(middle, |&a, &b| points[a][axis].total_cmp(&points[b][axis]));
        let (left, right) = indices.split_at_mut(middle);
        split(points, left, buckets);
        split(points, right, buckets);
        return;
    }
    buckets.push(Bucket {
        points: std::array::from_fn(|a| indices.iter().map(|&i| points[i][a]).collect()),
        index: indices.to_vec(),
        nearest: vec![f32::INFINITY; indices.len()],
        farthest: (f32::INFINITY, usize::MAX),
        low,
        high,
    });
}
