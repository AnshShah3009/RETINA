//! A ray that runs exactly along a face of a BVH box must still be tested
//! against the triangles in that box.
//!
//! For a ray parallel to a slab, `1 / dir` is infinite, and when the origin
//! lies on the slab plane the slab test computes `0 * inf = NaN`. `f32::min` /
//! `max` drop the NaN, which turned the interval into `[inf, inf]` or
//! `[-inf, -inf]` and reported a miss. Mesh vertices on round coordinates and
//! rays shot straight down put every ray on such a plane.

use cv_3d::gpu::raycasting::{cast_rays, cast_rays_brute};
use cv_3d::mesh::TriangleMesh;
use cv_3d::raycasting::{Ray, cast_ray_mesh};
use cv_3d::spatial::bvh::Aabb;
use nalgebra::{Point3, Vector3};

/// `n` x `n` unit cells on the z = 0 plane, two triangles each.
fn unit_grid(n: usize) -> TriangleMesh {
    let w = n + 1;
    let vertices = (0..w * w)
        .map(|i| Point3::new((i % w) as f32, (i / w) as f32, 0.0))
        .collect();
    let mut faces = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let a = y * w + x;
            faces.push([a, a + 1, a + w + 1]);
            faces.push([a, a + w + 1, a + w]);
        }
    }
    TriangleMesh::with_vertices_and_faces(vertices, faces)
}

#[test]
fn vertical_rays_onto_a_grid_mesh_all_hit() {
    let mesh = unit_grid(8);
    // Vertices, edge midpoints and cell centres: every point is on the mesh.
    // Open3D 0.20's RaycastingScene hits 256 of the 289 at t = 5: all of them
    // except the 33 on the mesh's outer x = 8 and y = 8 border, which its
    // half-open edge rule leaves out. The scan over all faces here
    // (`cast_rays_brute`) has inclusive edges and hits all 289.
    for (axis_dir, height) in [(-1.0f32, 5.0f32), (1.0, -5.0)] {
        let origins: Vec<_> = (0..17 * 17)
            .map(|i| Point3::new((i % 17) as f32 * 0.5, (i / 17) as f32 * 0.5, height))
            .collect();
        let dirs = vec![Vector3::new(0.0, 0.0, axis_dir); origins.len()];
        let hits = cast_rays(&origins, &dirs, &mesh.vertices, &mesh.faces).unwrap();
        let missed = hits.iter().filter(|h| h.is_none()).count();
        assert_eq!(missed, 0, "{missed} of {} rays missed", hits.len());
        assert!(hits.iter().flatten().all(|h| h.0 == 5.0));
    }

    let hit = cast_ray_mesh(
        &Ray::new(Point3::new(4.0, 4.0, 5.0), Vector3::new(0.0, 0.0, -1.0)),
        &mesh,
    );
    assert_eq!(hit.map(|h| h.distance), Some(5.0));
}

/// The BVH only skips work, so it has to agree with the scan over all faces,
/// including for rays aimed at the vertices and edges its boxes are split at.
#[test]
fn bvh_agrees_with_every_face_on_shared_edges() {
    let mut mesh = unit_grid(12);
    for v in &mut mesh.vertices {
        *v = Point3::new(v.x * 0.1 - 0.3, v.y * 0.1 + 0.7, 0.05 * (v.x - v.y));
    }
    let eyes = [
        Point3::new(0.3, 1.3, 4.0),
        Point3::new(-7.0, 1.3, 0.1),
        Point3::new(0.3, -9.0, 3.0),
    ];
    let mut origins = Vec::new();
    let mut dirs = Vec::new();
    for eye in eyes {
        for f in &mesh.faces {
            for (a, b) in [(0, 0), (0, 1), (1, 2), (2, 0)] {
                let target = nalgebra::center(&mesh.vertices[f[a]], &mesh.vertices[f[b]]);
                origins.push(eye);
                dirs.push(target - eye);
            }
        }
    }
    let fast = cast_rays(&origins, &dirs, &mesh.vertices, &mesh.faces).unwrap();
    let slow = cast_rays_brute(&origins, &dirs, &mesh.vertices, &mesh.faces).unwrap();
    for (i, (f, s)) in fast.iter().zip(&slow).enumerate() {
        assert_eq!(f.map(|h| h.0), s.map(|h| h.0), "ray {i}");
    }
}

#[test]
fn a_ray_along_a_box_face_meets_the_box_and_one_beside_it_does_not() {
    let b = Aabb::from_points(&[Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0)]);
    for zero in [0.0f32, -0.0] {
        let dir = Vector3::new(zero, zero, 1.0);
        let inv = Vector3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        for (x, y) in [(0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0), (1.0, 1.0)] {
            assert!(b.intersect_ray(&Point3::new(x, y, -2.0), &inv), "{x} {y}");
        }
        for (x, y) in [(-0.001, 0.5), (1.001, 0.5), (0.0, 1.5), (1.0, -0.5)] {
            assert!(!b.intersect_ray(&Point3::new(x, y, -2.0), &inv), "{x} {y}");
        }
        // Behind the origin.
        assert!(!b.intersect_ray(&Point3::new(0.0, 0.5, 2.0), &inv));
    }
}
