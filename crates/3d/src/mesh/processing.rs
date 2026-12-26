//! Mesh Processing Operations
//!
//! Implements:
//! - Laplacian smoothing
//! - Edge collapse simplification
//! - Loop subdivision
//! - Vertex clustering

use super::TriangleMesh;
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

pub use super::simplify::simplify_edge_collapse;

/// Laplacian smoothing: Move each vertex toward the average of its neighbors
pub fn laplacian_smooth(mesh: &mut TriangleMesh, iterations: usize, lambda: f32) {
    let num_vertices = mesh.vertices.len();

    for _ in 0..iterations {
        // Build adjacency list: each neighbour once. An interior edge belongs to
        // two triangles, so pushing per face listed most neighbours twice and
        // boundary neighbours once, and the "average" became a weighted one -
        // measured on an open grid, the corner (0, 0) with neighbours (1, 0),
        // (1, 1), (0, 1) moved to (0.375, 0.375) at lambda 0.5 instead of the
        // uniform average's (0.333, 0.333), which `gpu::mesh::laplacian_smooth`
        // (unique neighbours) returns for the same mesh.
        let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); num_vertices];
        for face in &mesh.faces {
            for i in 0..3 {
                let v0 = face[i];
                let v1 = face[(i + 1) % 3];
                neighbors[v0].push(v1);
                neighbors[v1].push(v0);
            }
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }

        // Compute new positions
        let mut new_positions = mesh.vertices.clone();

        new_positions
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, vertex)| {
                if neighbors[i].is_empty() {
                    return;
                }

                let mut centroid = Point3::origin();
                for &neighbor_idx in &neighbors[i] {
                    centroid += mesh.vertices[neighbor_idx].coords;
                }
                centroid /= neighbors[i].len() as f32;

                // Move vertex toward centroid
                let displacement = centroid - mesh.vertices[i];
                *vertex = mesh.vertices[i] + displacement * lambda;
            });

        mesh.vertices = new_positions;
    }

    // Recompute normals after smoothing
    mesh.compute_vertex_normals();
}

/// Taubin smoothing: two Laplacian passes per iteration, `lambda` then `mu`,
/// with shrinkage compensation (Taubin, *Curve and Surface Smoothing Without
/// Shrinkage*, 1995).
///
/// `mu` is the second pass's Laplacian factor *as given*, as in Open3D's
/// `filter_smooth_taubin`: pass a negative value (Open3D's defaults are
/// `lambda = 0.5`, `mu = -0.53`), with `|mu| > lambda`, so the second pass
/// inflates. This used to apply `-mu`, the opposite convention, so Open3D's
/// parameters made both passes shrink.
///
/// The Laplacian is [`laplacian_smooth`]'s uniform one; Open3D weights
/// neighbours by inverse distance, so the two agree where each vertex's
/// neighbours are equidistant.
pub fn taubin_smooth(mesh: &mut TriangleMesh, iterations: usize, lambda: f32, mu: f32) {
    for _ in 0..iterations {
        // Forward Laplacian (shrink).
        laplacian_smooth(mesh, 1, lambda);
        // Backward Laplacian (inflate, for mu < 0).
        laplacian_smooth(mesh, 1, mu);
    }
}

/// The colors of a mesh, if there is one for each vertex.
fn vertex_colors(mesh: &TriangleMesh) -> Option<&[Point3<f32>]> {
    let colors = mesh.colors.as_deref()?;
    (colors.len() == mesh.vertices.len()).then_some(colors)
}

/// Vertex clustering simplification using uniform grid
///
/// The vertices in each cube of side `voxel_size` become one, at their average
/// position and with their average color. The new vertices are in the order in
/// which the old ones first reach their cube. Colors that do not fit the
/// vertices are dropped.
pub fn simplify_vertex_clustering(mesh: &mut TriangleMesh, voxel_size: f32) {
    if voxel_size <= 0.0 {
        return;
    }

    // Compute bounds
    let (min, _max) = mesh.bounds();

    // Number the clusters as they come up. They used to be numbered in the order
    // of the map, which changes from call to call.
    let mut clusters: HashMap<(i32, i32, i32), usize> = HashMap::new();
    let vertex_remap: Vec<usize> = mesh
        .vertices
        .iter()
        .map(|v| {
            let key = (
                ((v.x - min.x) / voxel_size) as i32,
                ((v.y - min.y) / voxel_size) as i32,
                ((v.z - min.z) / voxel_size) as i32,
            );
            let next = clusters.len();
            *clusters.entry(key).or_insert(next)
        })
        .collect();

    let average = |values: &[Point3<f32>]| -> Vec<Point3<f32>> {
        let mut sums = vec![(Vector3::<f64>::zeros(), 0u32); clusters.len()];
        for (value, &cluster) in values.iter().zip(&vertex_remap) {
            sums[cluster].0 += value.coords.cast::<f64>();
            sums[cluster].1 += 1;
        }
        sums.into_iter()
            .map(|(sum, count)| Point3::from((sum / f64::from(count)).cast()))
            .collect()
    };
    let new_vertices = average(&mesh.vertices);
    let new_colors = vertex_colors(mesh).map(average);

    // Remap faces
    let mut new_faces: Vec<[usize; 3]> = Vec::new();
    let mut seen_faces: HashSet<[usize; 3]> = HashSet::new();

    for face in &mesh.faces {
        let new_face = [
            vertex_remap[face[0]],
            vertex_remap[face[1]],
            vertex_remap[face[2]],
        ];

        // Skip degenerate and duplicate faces
        if new_face[0] != new_face[1] && new_face[1] != new_face[2] && new_face[2] != new_face[0] {
            let sorted = {
                let mut s = new_face;
                s.sort_unstable();
                s
            };
            if seen_faces.insert(sorted) {
                new_faces.push(new_face);
            }
        }
    }

    mesh.vertices = new_vertices;
    mesh.colors = new_colors;
    mesh.faces = new_faces;
    mesh.compute_vertex_normals();
}

/// Loop subdivision for triangle meshes
///
/// Colors go through the same averages as positions, as in Open3D's
/// `subdivide_loop`. Colors that do not fit the vertices are dropped.
pub fn loop_subdivision(mesh: &mut TriangleMesh) {
    let num_vertices = mesh.vertices.len();
    let num_faces = mesh.faces.len();

    // Precompute edge→opposite vertices map (O(f) instead of O(f²) per edge)
    let mut edge_opposites: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for face in &mesh.faces {
        for i in 0..3 {
            let v0 = face[i];
            let v1 = face[(i + 1) % 3];
            let opp = face[(i + 2) % 3];
            let edge = (v0.min(v1), v0.max(v1));
            edge_opposites.entry(edge).or_default().push(opp);
        }
    }

    // Precompute vertex→neighbors map (O(f) instead of O(v×f)), in order, so
    // that the sums below are the same in every run.
    let mut vertex_neighbors: Vec<Vec<usize>> = vec![Vec::new(); num_vertices];
    for face in &mesh.faces {
        for i in 0..3 {
            vertex_neighbors[face[i]].push(face[(i + 1) % 3]);
            vertex_neighbors[face[i]].push(face[(i + 2) % 3]);
        }
    }
    for neighbors in &mut vertex_neighbors {
        neighbors.sort_unstable();
        neighbors.dedup();
    }

    // Number the edges in the order of the faces.
    let mut edge_vertices: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for face in &mesh.faces {
        for i in 0..3 {
            let v0 = face[i];
            let v1 = face[(i + 1) % 3];
            let edge = (v0.min(v1), v0.max(v1));
            edge_vertices.entry(edge).or_insert_with(|| {
                edges.push(edge);
                num_vertices + edges.len() - 1
            });
        }
    }

    // A vertex on the boundary is moved along the boundary only: Loop's
    // boundary mask is `3/4 v + 1/8 (b0 + b1)` over its two neighbours across
    // boundary edges (edges with a single triangle), which is also what Open3D's
    // `subdivide_loop` does. The interior mask, applied to a boundary vertex,
    // pulls it off the boundary curve towards the interior: measured on an open
    // 4x4 height-field grid, the vertex at (1, 0) on the straight y = 0 border
    // went to (1.094, 0.188) instead of staying on y = 0 at (1.0, 0.0), and
    // the corner (0, 0) went to (0.375, 0.375) instead of (0.125, 0.125).
    let is_boundary_edge = |a: usize, b: usize| -> bool {
        edge_opposites
            .get(&(a.min(b), a.max(b)))
            .is_some_and(|opp| opp.len() == 1)
    };
    let old_vertex = |values: &[Point3<f32>], i: usize| -> Point3<f32> {
        let neighbors = &vertex_neighbors[i];
        if neighbors.is_empty() {
            return values[i];
        }
        let boundary: Vec<usize> = neighbors
            .iter()
            .copied()
            .filter(|&j| is_boundary_edge(i, j))
            .collect();
        let (beta, ring): (f32, &[usize]) = if boundary.len() >= 2 {
            (1.0 / 8.0, &boundary)
        } else {
            let n = neighbors.len() as f32;
            let beta = if n > 3.0 { 3.0 / (8.0 * n) } else { 3.0 / 16.0 };
            (beta, neighbors)
        };
        let mut new = values[i].coords * (1.0 - ring.len() as f32 * beta);
        for &neighbor in ring {
            new += values[neighbor].coords * beta;
        }
        Point3::from(new)
    };
    let edge_vertex = |values: &[Point3<f32>], edge: &(usize, usize)| -> Point3<f32> {
        let ends = values[edge.0].coords + values[edge.1].coords;
        Point3::from(match edge_opposites[edge][..] {
            [o0, o1] => ends * (3.0 / 8.0) + (values[o0].coords + values[o1].coords) * (1.0 / 8.0),
            _ => ends * 0.5,
        })
    };
    let refine = |values: &[Point3<f32>]| -> Vec<Point3<f32>> {
        let old = (0..num_vertices)
            .into_par_iter()
            .map(|i| old_vertex(values, i));
        let new = edges.par_iter().map(|edge| edge_vertex(values, edge));
        old.chain(new).collect()
    };
    let new_vertices = refine(&mesh.vertices);
    let new_colors = vertex_colors(mesh).map(refine);

    // Create new faces (each triangle becomes 4)
    let mut new_faces: Vec<[usize; 3]> = Vec::with_capacity(num_faces * 4);

    for face in &mesh.faces {
        let v0 = face[0];
        let v1 = face[1];
        let v2 = face[2];

        let e01 = *edge_vertices.get(&(v0.min(v1), v0.max(v1))).unwrap();
        let e12 = *edge_vertices.get(&(v1.min(v2), v1.max(v2))).unwrap();
        let e20 = *edge_vertices.get(&(v2.min(v0), v2.max(v0))).unwrap();

        new_faces.push([v0, e01, e20]);
        new_faces.push([v1, e12, e01]);
        new_faces.push([v2, e20, e12]);
        new_faces.push([e01, e12, e20]);
    }

    mesh.vertices = new_vertices;
    mesh.colors = new_colors;
    mesh.faces = new_faces;
    mesh.compute_vertex_normals();
}
