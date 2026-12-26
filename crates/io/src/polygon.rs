//! Splitting the polygonal faces of OBJ and PLY files into triangles.

use nalgebra::{Point3, Vector3};
use std::collections::VecDeque;

/// A corner of the face in the plane of the face.
type Flat = [f64; 2];

/// Append the triangles of one face, as described on
/// [`ObjMesh::to_triangle_mesh`](crate::ObjMesh::to_triangle_mesh).
///
/// Falls back to the fan of the face when there is nothing better: for an index
/// without a vertex, a face without area, or an outline that crosses itself.
pub(crate) fn triangulate_face(
    vertices: &[Point3<f32>],
    face: &[usize],
    triangles: &mut Vec<[usize; 3]>,
) {
    if let &[a, b, c] = face {
        triangles.push([a, b, c]);
        return;
    }
    // The fan is right for a convex face, and all there is for a face without
    // area. Most faces are convex, so test that before anything is set up.
    let ears = flatten(vertices, face)
        .filter(|flat| !is_convex(flat))
        .and_then(|flat| clip_ears(&flat));
    match ears {
        Some(corners) => triangles.extend(corners.iter().map(|t| t.map(|i| face[i]))),
        None => triangles.extend((2..face.len()).map(|i| [face[0], face[i - 1], face[i]])),
    }
}

/// Project a face along the axis its normal is closest to, turned so that the
/// outline runs counter-clockwise. `None` if it has no area or no valid corners.
fn flatten(vertices: &[Point3<f32>], face: &[usize]) -> Option<Vec<Flat>> {
    // Relative to the first corner, so that a small face far from the origin
    // keeps its digits.
    let origin = vertices.get(*face.first()?)?.coords.cast::<f64>();
    let mut corners = Vec::with_capacity(face.len());
    for &i in face {
        corners.push(vertices.get(i)?.coords.cast::<f64>() - origin);
    }

    // Newell's method: twice the area of the face along each axis.
    let following = corners.iter().cycle().skip(1);
    let normal: Vector3<f64> = corners.iter().zip(following).map(|(a, b)| a.cross(b)).sum();
    let size = corners.iter().fold(0.0f64, |m, p| m.max(p.amax()));
    let axis = normal.iamax();
    // Written so that a NaN fails too. Less than this is rounding error.
    if !(normal[axis].abs() > f64::EPSILON * size * size && normal[axis].is_finite()) {
        return None;
    }
    let (mut u, mut v) = ((axis + 1) % 3, (axis + 2) % 3);
    if normal[axis] < 0.0 {
        std::mem::swap(&mut u, &mut v);
    }
    Some(corners.iter().map(|p| [p[u], p[v]]).collect())
}

/// Twice the signed area of a triangle: positive for a turn to the left.
/// Differences of `f32` values are nearly always exact in `f64`.
fn turn(a: Flat, b: Flat, c: Flat) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Does every corner of the outline turn left?
fn is_convex(p: &[Flat]) -> bool {
    let n = p.len();
    (0..n).all(|i| turn(p[i], p[(i + 1) % n], p[(i + 2) % n]) > 0.0)
}

/// Triangulate a counter-clockwise outline by cutting off ears: corners whose
/// triangle holds no other part of the outline.
///
/// Holes are allowed in the form files have them, joined to the outline by an
/// edge that is used twice. Corners then share a position, so a corner at the
/// position of one of the ear's corners does not count as inside it.
///
/// Cutting an ear changes only its two neighbours, and only corners that turn
/// right (or not at all) can block an ear. Together with the grid this takes
/// close to linear time for ordinary outlines and quadratic time at worst.
fn clip_ears(p: &[Flat]) -> Option<Vec<[usize; 3]>> {
    let n = p.len();
    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut left_turn: Vec<bool> = (0..n)
        .map(|i| turn(p[prev[i]], p[i], p[next[i]]) > 0.0)
        .collect();
    let grid = CornerGrid::new(p);
    let mut removed = vec![false; n];
    let mut remaining = n;
    let mut triangles = Vec::with_capacity(n - 2);
    let mut queue: VecDeque<usize> = (0..n).collect();
    // Only the last entry of a corner counts. The neighbours of an ear so move
    // to the back, and the ears are taken all around the outline rather than as
    // a fan of slivers.
    let mut entries = vec![1usize; n];
    while remaining > 3
        && let Some(b) = queue.pop_front()
    {
        entries[b] -= 1;
        if entries[b] > 0 || removed[b] {
            continue;
        }
        let (a, c) = (prev[b], next[b]);
        if left_turn[b] {
            let ear = [p[a], p[b], p[c]];
            let blocked = grid.any_near(ear, |i| {
                !removed[i] && !left_turn[i] && !ear.contains(&p[i]) && covers(ear, p[i])
            });
            if blocked {
                continue;
            }
            triangles.push([a, b, c]);
        } else if !is_spike(p[a], p[b], p[c]) {
            continue;
        }
        next[a] = c;
        prev[c] = a;
        removed[b] = true;
        remaining -= 1;
        for i in [a, c] {
            left_turn[i] = turn(p[prev[i]], p[i], p[next[i]]) > 0.0;
            entries[i] += 1;
            queue.push_back(i);
        }
    }

    let b = removed.iter().position(|&r| !r)?;
    let (a, c) = (prev[b], next[b]);
    let area = turn(p[a], p[b], p[c]);
    if remaining > 3 || area < 0.0 {
        return None;
    }
    if area > 0.0 {
        triangles.push([a, b, c]);
    }
    Some(triangles)
}

/// Is `q` inside the triangle or on its edge?
fn covers([a, b, c]: [Flat; 3], q: Flat) -> bool {
    turn(a, b, q) >= 0.0 && turn(b, c, q) >= 0.0 && turn(c, a, q) >= 0.0
}

/// Does the outline turn back on itself at `b`, or stay in place? Such a corner
/// encloses nothing and can go without a triangle.
fn is_spike(a: Flat, b: Flat, c: Flat) -> bool {
    turn(a, b, c) == 0.0 && (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) <= 0.0
}

/// Corners sorted into the cells of a square grid, about one per cell.
struct CornerGrid {
    side: usize,
    min: Flat,
    /// Cells per unit of length along each axis.
    scale: Flat,
    /// The corners of cell `i` are `corners[start[i]..start[i + 1]]`.
    start: Vec<usize>,
    corners: Vec<usize>,
}

impl CornerGrid {
    fn new(p: &[Flat]) -> Self {
        let side = p.len().isqrt().clamp(1, 1024);
        let (mut min, mut max) = ([f64::MAX; 2], [f64::MIN; 2]);
        for q in p {
            for axis in 0..2 {
                min[axis] = min[axis].min(q[axis]);
                max[axis] = max[axis].max(q[axis]);
            }
        }
        let scale = [0, 1].map(|axis| {
            let extent = max[axis] - min[axis];
            if extent > 0.0 {
                side as f64 / extent
            } else {
                0.0
            }
        });
        let mut grid = Self {
            side,
            min,
            scale,
            start: vec![0; side * side + 1],
            corners: vec![0; p.len()],
        };
        // Counting sort by cell.
        let cell = |grid: &Self, i: usize| {
            let [x, y] = [0, 1].map(|axis| grid.cell(p[i][axis], axis));
            y * side + x
        };
        for i in 0..p.len() {
            let c = cell(&grid, i);
            grid.start[c] += 1;
        }
        let mut end = 0;
        for start in &mut grid.start {
            end += *start;
            *start = end;
        }
        for i in (0..p.len()).rev() {
            let c = cell(&grid, i);
            grid.start[c] -= 1;
            let slot = grid.start[c];
            grid.corners[slot] = i;
        }
        grid
    }

    /// The column or row of a coordinate; the cast sends everything below the
    /// grid to cell 0.
    fn cell(&self, value: f64, axis: usize) -> usize {
        (((value - self.min[axis]) * self.scale[axis]) as usize).min(self.side - 1)
    }

    /// Does `test` hold for a corner in the cells around the triangle?
    fn any_near(&self, triangle: [Flat; 3], test: impl Fn(usize) -> bool) -> bool {
        let range = |axis: usize| {
            let [a, b, c] = triangle.map(|q| q[axis]);
            let low = self.cell(a.min(b).min(c), axis);
            (low, self.cell(a.max(b).max(c), axis))
        };
        let ((x0, x1), (y0, y1)) = (range(0), range(1));
        (y0..=y1).any(|y| {
            let row = self.start[y * self.side + x0]..self.start[y * self.side + x1 + 1];
            self.corners[row].iter().any(|&i| {
                #[cfg(test)]
                tests::LOOKUPS.set(tests::LOOKUPS.get() + 1);
                test(i)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        /// Corners tested against an ear on this thread.
        pub(super) static LOOKUPS: Cell<usize> = const { Cell::new(0) };
    }

    /// The outline between y = 2x^2 and y = 2x^2 + 1 for |x| <= m. Its convex
    /// corners are nearly all blocked at first.
    fn crescent(m: i64) -> Vec<Flat> {
        let outer = |i: i64| [i as f64, (2 * i * i) as f64];
        let inner = |i: i64| [i as f64, (2 * i * i + 1) as f64];
        let mut ring: Vec<Flat> = (0..=m).map(outer).collect();
        ring.extend((1 - m..m).rev().map(inner));
        ring.extend((-m..0).map(outer));
        ring
    }

    /// Starting over after every ear took 65 600 794 tests for 1600 corners, and
    /// eight times as many for twice the corners.
    #[test]
    fn the_work_does_not_grow_with_the_cube_of_the_corners() {
        let work = [400, 800, 1600].map(|m| {
            LOOKUPS.set(0);
            let triangles = clip_ears(&crescent(m)).unwrap();
            assert_eq!(triangles.len(), 4 * m as usize - 2);
            LOOKUPS.get()
        });
        assert!(work[0] < 1_000_000, "{work:?}");
        for pair in work.windows(2) {
            assert!(pair[1] < 5 * pair[0], "{work:?}");
        }
    }
}
