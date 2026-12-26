//! Triangle meshes.
//!
//! `TriangleMesh` lives here, beside `PointCloud`, so crates that only need the
//! data type (file formats in `cv-io`, for example) do not depend on `cv-3d`.
//! Mesh algorithms (processing, reconstruction, ray casting) stay in `cv-3d`,
//! which re-exports this type as `cv_3d::mesh::TriangleMesh`.

use crate::point_cloud::PointCloud;
use nalgebra::{Point3, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::Distribution;
use rand_distr::weighted::WeightedIndex;
use rayon::prelude::*;

/// Triangle mesh with vertices and face indices
#[derive(Debug, Clone)]
pub struct TriangleMesh {
    pub vertices: Vec<Point3<f32>>,
    pub faces: Vec<[usize; 3]>,
    pub normals: Option<Vec<Vector3<f32>>>,
    pub colors: Option<Vec<Point3<f32>>>,
}

impl TriangleMesh {
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            faces: Vec::new(),
            normals: None,
            colors: None,
        }
    }

    pub fn with_vertices_and_faces(vertices: Vec<Point3<f32>>, faces: Vec<[usize; 3]>) -> Self {
        Self {
            vertices,
            faces,
            normals: None,
            colors: None,
        }
    }

    pub fn num_vertices(&self) -> usize {
        self.vertices.len()
    }

    pub fn num_faces(&self) -> usize {
        self.faces.len()
    }

    /// Compute face normals
    pub fn compute_face_normals(&self) -> Vec<Vector3<f32>> {
        self.faces
            .par_iter()
            .map(|face| {
                let v0 = self.vertices[face[0]];
                let v1 = self.vertices[face[1]];
                let v2 = self.vertices[face[2]];

                let e1 = v1 - v0;
                let e2 = v2 - v0;

                let cross = e1.cross(&e2);
                let norm = cross.norm();
                // `cross` is the *unnormalised* normal, so `norm` is the
                // triangle area and scales as L^2 - the square of the edge
                // length. `norm > 1e-9` was therefore not a test for "this
                // triangle has area", it was a test for "its edge is longer than
                // about 3e-5", and the length it rejected moved with the world
                // units the mesh happened to be stored in.
                //
                // Measured on a right triangle with legs `s` (so
                // `|cross| = s^2`): s = 1 gives a unit normal, s = 1e-3 gives
                // |cross| = 1e-6 > 1e-9 and is normalised, s = 1e-5 gives
                // |cross| = 1e-10 < 1e-9 and the function returned the raw
                // `[[0, 0, 1e-10]]` - a "normal" of length 1e-10 that no
                // lighting or back-face test can use. A millimetre-unit
                // reconstruction is exactly that mesh.
                //
                // `norm > 0.0` is the correct test: a non-zero cross product is
                // already a direction, however short. It refuses exactly the
                // zero-area case, where `norm` is exactly 0.0.
                if norm > 0.0 {
                    cross / norm
                } else {
                    Vector3::zeros()
                }
            })
            .collect()
    }

    /// Compute vertex normals by averaging adjacent face normals
    pub fn compute_vertex_normals(&mut self) {
        let mut vertex_normals: Vec<Vector3<f32>> = vec![Vector3::zeros(); self.vertices.len()];
        let face_normals = self.compute_face_normals();

        for (face_idx, face) in self.faces.iter().enumerate() {
            let normal = face_normals[face_idx];
            for &vertex_idx in face.iter() {
                vertex_normals[vertex_idx] += normal;
            }
        }

        // Normalize. Same reasoning as `compute_face_normals`: the accumulated
        // vector is a sum of unit face normals, so its length is a *count*, not
        // an area - but the old `> 1e-9` still rejected a legitimate result
        // whenever that count happened to be small, and still meant nothing
        // geometric. `> 0.0` refuses only a genuinely zero sum.
        for normal in vertex_normals.iter_mut() {
            let norm = normal.norm();
            if norm > 0.0 {
                *normal /= norm;
            }
        }

        self.normals = Some(vertex_normals);
    }

    /// Calculate mesh bounds
    pub fn bounds(&self) -> (Point3<f32>, Point3<f32>) {
        if self.vertices.is_empty() {
            return (Point3::origin(), Point3::origin());
        }

        let mut min = self.vertices[0];
        let mut max = self.vertices[0];

        for v in &self.vertices {
            min.x = min.x.min(v.x);
            min.y = min.y.min(v.y);
            min.z = min.z.min(v.z);
            max.x = max.x.max(v.x);
            max.y = max.y.max(v.y);
            max.z = max.z.max(v.z);
        }

        (min, max)
    }

    /// The area of each face.
    fn face_areas(&self) -> impl IndexedParallelIterator<Item = f64> {
        self.faces.par_iter().map(|face| {
            let [v0, v1, v2] = face.map(|v| self.vertices[v].cast::<f64>());
            (v1 - v0).cross(&(v2 - v0)).norm() * 0.5
        })
    }

    /// Calculate surface area
    ///
    /// The sum is taken in chunks of fixed size, so it is the same in every
    /// call and for any number of threads.
    pub fn surface_area(&self) -> f32 {
        let chunks: Vec<f64> = self
            .face_areas()
            .fold_chunks(4096, || 0.0, |sum, area| sum + area)
            .collect();
        chunks.into_iter().sum::<f64>() as f32
    }

    /// Convert to point cloud (vertex positions)
    pub fn to_point_cloud(&self) -> PointCloud {
        PointCloud::new(self.vertices.clone())
    }

    /// Sample points from mesh surface
    ///
    /// Uniformly by area. The same mesh gives the same points in every call;
    /// [`sample_points_seeded`](Self::sample_points_seeded) gives other ones.
    pub fn sample_points(&self, num_points: usize) -> PointCloud {
        self.sample_points_seeded(num_points, 0)
    }

    /// [`sample_points`](Self::sample_points) with a seed of your choice.
    ///
    /// # Example
    ///
    /// ```
    /// use cv_core::mesh::TriangleMesh;
    /// use nalgebra::Point3;
    ///
    /// let corners = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|[x, y]| Point3::new(x, y, 0.0));
    /// let mesh = TriangleMesh::with_vertices_and_faces(corners.to_vec(), vec![[0, 1, 2]]);
    /// let points = mesh.sample_points_seeded(100, 7).points;
    /// assert_eq!(points, mesh.sample_points_seeded(100, 7).points);
    /// assert_ne!(points, mesh.sample_points_seeded(100, 8).points);
    /// ```
    pub fn sample_points_seeded(&self, num_points: usize, seed: u64) -> PointCloud {
        if self.faces.is_empty() {
            return PointCloud::new(Vec::new());
        }

        // Build weighted index for sampling faces by area
        // A face with a non-finite vertex has no area, and no points.
        let face_areas: Vec<f64> = self
            .face_areas()
            .map(|area| if area.is_finite() { area } else { 0.0 })
            .collect();
        let dist: WeightedIndex<f64> = match WeightedIndex::new(&face_areas) {
            Ok(d) => d,
            Err(_) => return PointCloud::new(Vec::new()), // All zero area faces
        };

        let mut rng = StdRng::seed_from_u64(seed);
        let mut sampled_points = Vec::with_capacity(num_points);

        for _ in 0..num_points {
            // Pick a face
            let face_idx = dist.sample(&mut rng);
            let face = self.faces[face_idx];

            let v0 = self.vertices[face[0]];
            let v1 = self.vertices[face[1]];
            let v2 = self.vertices[face[2]];

            // Random barycentric coordinates
            let r1: f32 = rng.random();
            let r2: f32 = rng.random();

            let (u, v) = if r1 + r2 > 1.0 {
                (1.0 - r1, 1.0 - r2)
            } else {
                (r1, r2)
            };
            let w = 1.0 - u - v;

            let p = v0.coords * u + v1.coords * v + v2.coords * w;
            sampled_points.push(Point3::from(p));
        }

        PointCloud::new(sampled_points)
    }
}

impl Default for TriangleMesh {
    fn default() -> Self {
        Self::new()
    }
}
