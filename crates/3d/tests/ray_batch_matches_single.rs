//! `cast_rays_mesh` gives, for every ray, what `cast_ray_mesh` gives.
//!
//! With a GPU present the batch ran on a kernel that returns neither the
//! triangle nor the barycentric weights, and every hit was reported as triangle
//! 0 with weights (0, 0, 0).

use cv_3d::mesh::TriangleMesh;
use cv_3d::raycasting::{Ray, RayHit, cast_ray_mesh, cast_rays_mesh, cast_rays_mesh_ctx};
use cv_runtime::orchestrator::RuntimeRunner;
use nalgebra::{Point3, Vector3};

#[test]
fn a_batch_of_rays_hits_the_same_triangles_as_single_rays() {
    // A 6x6 grid of unit cells in z = 0, two triangles each.
    let n = 6usize;
    let mut mesh = TriangleMesh::new();
    for y in 0..=n {
        for x in 0..=n {
            mesh.vertices.push(Point3::new(x as f32, y as f32, 0.0));
        }
    }
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            let b = a + n + 1;
            mesh.faces.push([a, a + 1, b]);
            mesh.faces.push([a + 1, b + 1, b]);
        }
    }

    // One ray through each triangle, and one past the mesh.
    let mut rays = vec![Ray::new(Point3::new(-3.0, -3.0, 2.0), -Vector3::z())];
    for y in 0..n {
        for x in 0..n {
            for d in [0.3, 0.8] {
                let origin = Point3::new(x as f32 + d, y as f32 + d, 2.0);
                rays.push(Ray::new(origin, -Vector3::z()));
            }
        }
    }

    check(&rays, &mesh, cast_rays_mesh(&rays, &mesh));
    if let Some(gpu) = cv_runtime::device_registry::registry()
        .unwrap()
        .default_gpu()
    {
        let runner = RuntimeRunner::Sync(gpu.id());
        check(&rays, &mesh, cast_rays_mesh_ctx(&rays, &mesh, &runner));
    }
}

fn check(rays: &[Ray], mesh: &TriangleMesh, batch: Vec<Option<RayHit>>) {
    assert_eq!(batch.len(), rays.len());
    assert!(batch[0].is_none());
    for (i, (ray, hit)) in rays.iter().zip(&batch).enumerate().skip(1) {
        let hit = hit.as_ref().unwrap();
        let single = cast_ray_mesh(ray, mesh).unwrap();
        assert_eq!(hit.triangle_index, i - 1);
        assert_eq!(hit.triangle_index, single.triangle_index);
        assert_eq!(hit.barycentric, single.barycentric);
        assert_eq!((hit.distance, hit.normal), (single.distance, single.normal));
        let (a, b, c) = hit.barycentric;
        assert!((a + b + c - 1.0).abs() < 1e-6);
    }
}
