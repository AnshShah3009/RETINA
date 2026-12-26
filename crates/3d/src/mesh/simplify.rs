//! Edge collapse with quadric error metrics.
//!
//! Garland and Heckbert, *Surface Simplification Using Quadric Error Metrics*,
//! SIGGRAPH 1997.

use super::TriangleMesh;
use nalgebra::{Matrix3, Point3, Vector3};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Weight of a short edge against a small error: moving the surface by a
/// thousandth of the edge costs as much as the edge itself. It decides where
/// the surface is flat, and all positions cost nothing.
const SHORT_EDGES: f64 = 1e-6;

/// Pull towards the middle of the edge where the planes leave the position
/// open, relative to the size of the quadric.
const TOWARDS_MIDDLE: f64 = 1e-4;

/// A collapse may turn a triangle by at most the angle with this cosine.
const MAX_TURN_COS: f64 = 0.2;

/// Reduce the number of triangles by collapsing edges, the one that changes the
/// surface least first.
///
/// The cost of an edge is the sum of the squared distances of the merged vertex
/// from the planes of the original triangles around it, weighted by their area,
/// at the position where that sum is smallest. As in Open3D's
/// `simplify_quadric_decimation`, planes through the border hold it in place. A
/// collapse is refused if it turns a triangle over or would join parts of the
/// surface that do not touch there. Colors are averaged.
///
/// The mesh gets `floor(faces * target_ratio)` faces, where `target_ratio` is
/// clamped to `0..=1`, or one less if the surface is closed and that is an odd
/// number: a collapse that would remove more faces than are left to remove is
/// skipped in favour of a later one. More faces stay if every
/// collapse that is left is refused; a closed surface keeps at least 4. Vertices
/// that were merged into another one or lost their last face are removed.
///
/// # Example
///
/// ```
/// use cv_3d::mesh::TriangleMesh;
/// use cv_3d::mesh::processing::simplify_edge_collapse;
/// use nalgebra::Point3;
///
/// // A square of 10 x 10 cells needs only two triangles.
/// let points = (0..121).map(|i| Point3::new((i % 11) as f32, (i / 11) as f32, 0.0));
/// let cells = (0..110).filter(|i| i % 11 != 10);
/// let faces = cells.flat_map(|a| [[a, a + 1, a + 12], [a, a + 12, a + 11]]);
/// let mut mesh = TriangleMesh::with_vertices_and_faces(points.collect(), faces.collect());
/// simplify_edge_collapse(&mut mesh, 0.1);
/// assert_eq!(mesh.faces.len(), 20);
/// assert!((mesh.surface_area() - 100.0).abs() < 0.01);
/// ```
pub fn simplify_edge_collapse(mesh: &mut TriangleMesh, target_ratio: f32) {
    let target = (mesh.faces.len() as f32 * target_ratio.clamp(0.0, 1.0)) as usize;
    if target >= mesh.faces.len() {
        return;
    }
    let mut work = Simplifier::new(mesh);
    // A refused edge may become possible once its surroundings have changed.
    while work.face_count > target && work.pass(target, 0) {}
    // On a closed surface faces only go in pairs.
    if work.face_count > target {
        work.pass(target, 1);
    }
    work.write(mesh);
    mesh.compute_vertex_normals();
}

/// The squared distance to a set of weighted planes: `x'Ax + 2b'x + c`.
#[derive(Clone, Copy)]
struct Quadric {
    a: Matrix3<f64>,
    b: Vector3<f64>,
    c: f64,
    weight: f64,
}

impl Quadric {
    const ZERO: Self = Self {
        a: Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        b: Vector3::new(0.0, 0.0, 0.0),
        c: 0.0,
        weight: 0.0,
    };

    /// The plane through `p` with the unit normal `n`.
    fn plane(n: Vector3<f64>, p: &Vector3<f64>, weight: f64) -> Self {
        let d = -n.dot(p);
        Self {
            a: n * n.transpose() * weight,
            b: n * (d * weight),
            c: d * d * weight,
            weight,
        }
    }

    fn add(&mut self, other: &Self) {
        self.a += other.a;
        self.b += other.b;
        self.c += other.c;
        self.weight += other.weight;
    }

    fn error(&self, x: &Vector3<f64>) -> f64 {
        (x.dot(&(self.a * x)) + 2.0 * self.b.dot(x) + self.c).max(0.0)
    }

    /// The position with the smallest error; `middle` in the directions in
    /// which the error does not change.
    fn best_position(&self, middle: Vector3<f64>) -> Vector3<f64> {
        let pull = TOWARDS_MIDDLE * self.a.trace();
        let Some(inverse) = (self.a + Matrix3::identity() * pull).try_inverse() else {
            return middle;
        };
        let mut x = middle;
        // Repeating the step removes what the pull does to the determined
        // directions.
        for _ in 0..3 {
            x -= inverse * (self.a * x + self.b);
        }
        if x.iter().all(|v| v.is_finite()) {
            x
        } else {
            middle
        }
    }
}

/// An edge waiting to be collapsed, valid while its ends have the same versions.
struct Candidate {
    cost: f64,
    edge: (usize, usize),
    versions: (u32, u32),
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cost
            .total_cmp(&other.cost)
            .then(self.edge.cmp(&other.edge))
            .then(self.versions.cmp(&other.versions))
    }
}

struct Simplifier {
    /// Relative to the first vertex, so that the quadrics keep their digits.
    points: Vec<Vector3<f64>>,
    origin: Vector3<f64>,
    colors: Option<Vec<Vector3<f64>>>,
    /// How many original vertices each vertex stands for.
    merged: Vec<f64>,
    quadrics: Vec<Quadric>,
    versions: Vec<u32>,
    faces: Vec<Option<[usize; 3]>>,
    face_count: usize,
    /// The faces around each vertex.
    around: Vec<Vec<usize>>,
    /// Vertices that no face used from the start; they stay.
    isolated: Vec<bool>,
}

impl Simplifier {
    fn new(mesh: &TriangleMesh) -> Self {
        let n = mesh.vertices.len();
        let origin = mesh
            .vertices
            .iter()
            .map(|v| v.coords.cast::<f64>())
            .find(|v| v.iter().all(|c| c.is_finite()))
            .unwrap_or_default();
        let faces: Vec<Option<[usize; 3]>> = mesh
            .faces
            .iter()
            .map(|&f| (f[0] != f[1] && f[1] != f[2] && f[2] != f[0]).then_some(f))
            .collect();
        let mut around = vec![Vec::new(); n];
        for (i, face) in faces.iter().enumerate() {
            for &v in face.iter().flatten() {
                around[v].push(i);
            }
        }
        let mut this = Self {
            points: mesh
                .vertices
                .iter()
                .map(|v| v.coords.cast::<f64>() - origin)
                .collect(),
            origin,
            colors: mesh
                .colors
                .as_ref()
                .filter(|colors| colors.len() == n)
                .map(|colors| colors.iter().map(|c| c.coords.cast()).collect()),
            merged: vec![1.0; n],
            quadrics: vec![Quadric::ZERO; n],
            versions: vec![0; n],
            face_count: faces.iter().flatten().count(),
            isolated: around.iter().map(Vec::is_empty).collect(),
            faces,
            around,
        };
        this.add_planes();
        this
    }

    /// Twice the area of a triangle times its normal.
    fn normal(&self, [a, b, c]: [usize; 3]) -> Vector3<f64> {
        (self.points[b] - self.points[a]).cross(&(self.points[c] - self.points[a]))
    }

    /// The planes of the triangles, and at the border of the surface planes
    /// through the edge and upright on the triangle.
    fn add_planes(&mut self) {
        let mut uses: HashMap<(usize, usize), u32> = HashMap::new();
        for f in self.faces.iter().flatten() {
            for k in 0..3 {
                *uses.entry(sorted(f[k], f[(k + 1) % 3])).or_default() += 1;
            }
        }
        for f in self.faces.iter().flatten() {
            let normal = self.normal(*f);
            let Some(unit) = normal.try_normalize(0.0) else {
                continue;
            };
            let area = 0.5 * normal.norm();
            let plane = Quadric::plane(unit, &self.points[f[0]], area);
            for &v in f {
                self.quadrics[v].add(&plane);
            }
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                if uses[&sorted(a, b)] == 2 {
                    continue;
                }
                let edge = self.points[b] - self.points[a];
                if let Some(side) = edge.cross(&unit).try_normalize(0.0) {
                    // A square on the edge, so that the weight is an area too.
                    let border = Quadric::plane(side, &self.points[a], edge.norm_squared());
                    self.quadrics[a].add(&border);
                    self.quadrics[b].add(&border);
                }
            }
        }
    }

    /// The faces that are left around `v`.
    fn faces_at(&self, v: usize) -> impl Iterator<Item = [usize; 3]> {
        self.around[v].iter().filter_map(|&f| self.faces[f])
    }

    fn neighbors(&self, v: usize) -> Vec<usize> {
        let mut found: Vec<usize> = self.faces_at(v).flatten().filter(|&w| w != v).collect();
        found.sort_unstable();
        found.dedup();
        found
    }

    /// Whether the surface ends or branches at an edge of `v`: one that has not
    /// exactly two triangles.
    fn on_border(&self, v: usize) -> bool {
        let mut ends: Vec<usize> = self.faces_at(v).flatten().filter(|&w| w != v).collect();
        ends.sort_unstable();
        ends.chunk_by(|a, b| a == b).any(|uses| uses.len() != 2)
    }

    fn candidate(&self, a: usize, b: usize) -> Candidate {
        let (position, quadric) = self.merge_position(a, b);
        let length_sq = (self.points[a] - self.points[b]).norm_squared();
        let edge = sorted(a, b);
        Candidate {
            cost: quadric.error(&position) + SHORT_EDGES * quadric.weight * length_sq,
            edge,
            versions: (self.versions[edge.0], self.versions[edge.1]),
        }
    }

    fn merge_position(&self, a: usize, b: usize) -> (Vector3<f64>, Quadric) {
        let mut quadric = self.quadrics[a];
        quadric.add(&self.quadrics[b]);
        let middle = (self.points[a] + self.points[b]) * 0.5;
        (quadric.best_position(middle), quadric)
    }

    /// Collapse edges until `target` faces are left, or up to `slack` fewer.
    /// False if nothing changed.
    fn pass(&mut self, target: usize, slack: usize) -> bool {
        let mut edges: Vec<(usize, usize)> = self
            .faces
            .iter()
            .flatten()
            .flat_map(|f| (0..3).map(|k| sorted(f[k], f[(k + 1) % 3])))
            .collect();
        edges.sort_unstable();
        edges.dedup();
        let mut queue: BinaryHeap<Reverse<Candidate>> = edges
            .into_iter()
            .map(|(a, b)| Reverse(self.candidate(a, b)))
            .filter(|c| c.0.cost.is_finite())
            .collect();
        let mut changed = false;
        while self.face_count > target {
            let Some(Reverse(next)) = queue.pop() else {
                break;
            };
            let (a, b) = next.edge;
            if (self.versions[a], self.versions[b]) != next.versions {
                continue;
            }
            let (position, quadric) = self.merge_position(a, b);
            if !self.allowed(a, b, &position, self.face_count - target + slack) {
                continue;
            }
            self.collapse(a, b, position, quadric);
            changed = true;
            for w in self.neighbors(a) {
                let candidate = self.candidate(a, w);
                if candidate.cost.is_finite() {
                    queue.push(Reverse(candidate));
                }
            }
        }
        changed
    }

    /// Whether `b` may be merged into `a` at `position`, removing at most
    /// `budget` faces.
    fn allowed(&self, a: usize, b: usize, position: &Vector3<f64>, budget: usize) -> bool {
        let shared: Vec<usize> = self
            .faces_at(a)
            .filter(|f| f.contains(&b))
            .flat_map(|f| f.into_iter().find(|&v| v != a && v != b))
            .collect();
        if shared.is_empty() || shared.len() > budget {
            return false;
        }
        // An inner edge between two points of the border would close a gap.
        if shared.len() != 1 && self.on_border(a) && self.on_border(b) {
            return false;
        }
        // The link condition: the ends have no neighbour in common but the tips
        // of the faces between them, and no opposite edge, else the surface
        // would touch itself afterwards.
        let of_b = self.neighbors(b);
        let mut common = self.neighbors(a);
        common.retain(|v| of_b.binary_search(v).is_ok());
        let mut tips = shared;
        tips.sort_unstable();
        tips.dedup();
        if common != tips {
            return false;
        }
        let opposite = |v: usize, other: usize| -> Vec<(usize, usize)> {
            self.faces_at(v)
                .filter(|f| !f.contains(&other))
                .map(|f| {
                    let k = f.iter().position(|&w| w == v).unwrap_or(0);
                    sorted(f[(k + 1) % 3], f[(k + 2) % 3])
                })
                .collect()
        };
        let edges_b = opposite(b, a);
        if opposite(a, b).iter().any(|e| edges_b.contains(e)) {
            return false;
        }
        self.keeps_its_side(a, b, position) && self.keeps_its_side(b, a, position)
    }

    /// Whether the triangles around `v` without `other` still face the same way
    /// when `v` moves to `position`.
    fn keeps_its_side(&self, v: usize, other: usize, position: &Vector3<f64>) -> bool {
        self.faces_at(v).filter(|f| !f.contains(&other)).all(|f| {
            let before = self.normal(f);
            let [p, q, r] = f.map(|w| if w == v { *position } else { self.points[w] });
            let after = (q - p).cross(&(r - p));
            let limit = MAX_TURN_COS * before.norm() * after.norm();
            before.norm_squared() == 0.0 || before.dot(&after) > limit
        })
    }

    fn collapse(&mut self, a: usize, b: usize, position: Vector3<f64>, quadric: Quadric) {
        if let Some(colors) = &mut self.colors {
            let (wa, wb) = (self.merged[a], self.merged[b]);
            colors[a] = (colors[a] * wa + colors[b] * wb) / (wa + wb);
        }
        self.merged[a] += self.merged[b];
        self.points[a] = position;
        self.quadrics[a] = quadric;
        self.versions[a] += 1;
        self.versions[b] += 1;
        for i in std::mem::take(&mut self.around[b]) {
            let Some(face) = &mut self.faces[i] else {
                continue;
            };
            if face.contains(&a) {
                self.faces[i] = None;
                self.face_count -= 1;
            } else {
                for v in face.iter_mut().filter(|v| **v == b) {
                    *v = a;
                }
                self.around[a].push(i);
            }
        }
        let faces = &self.faces;
        self.around[a].retain(|&i| faces[i].is_some());
    }

    /// Write the faces that are left and the vertices they use.
    fn write(self, mesh: &mut TriangleMesh) {
        let mut keep = self.isolated;
        for &v in self.faces.iter().flatten().flatten() {
            keep[v] = true;
        }
        let kept: Vec<usize> = (0..keep.len()).filter(|&v| keep[v]).collect();
        let mut new_index = vec![0; keep.len()];
        for (new, &old) in kept.iter().enumerate() {
            new_index[old] = new;
        }
        mesh.vertices = kept
            .iter()
            .map(|&v| {
                // An untouched vertex stays exactly where it was.
                if self.merged[v] == 1.0 {
                    mesh.vertices[v]
                } else {
                    Point3::from((self.points[v] + self.origin).cast())
                }
            })
            .collect();
        mesh.colors = self.colors.map(|colors| {
            kept.iter()
                .map(|&v| Point3::from(colors[v].cast()))
                .collect()
        });
        mesh.faces = self
            .faces
            .into_iter()
            .flatten()
            .map(|f| f.map(|v| new_index[v]))
            .collect();
    }
}

fn sorted(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}
