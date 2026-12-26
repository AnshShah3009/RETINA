//! Poisson reconstruction of shapes with a known surface.
//!
//! The Open3D numbers are from `create_from_point_cloud_poisson` 0.20 on the
//! same or an equally made cloud.

use cv_3d::mesh::TriangleMesh;
use cv_3d::mesh::reconstruction::{create_sphere_point_cloud, poisson_reconstruction};
use cv_core::PointCloud;
use nalgebra::{Point3, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::collections::HashMap;
use std::f32::consts::PI;

fn volume(mesh: &TriangleMesh) -> f32 {
    let at = |v: usize| mesh.vertices[v].coords;
    let of = |f: &[usize; 3]| at(f[0]).dot(&at(f[1]).cross(&at(f[2]))) / 6.0;
    mesh.faces.iter().map(of).sum()
}

/// Mean and largest distance of the vertices from the unit sphere.
fn off_the_sphere(mesh: &TriangleMesh) -> (f32, f32) {
    let off = mesh.vertices.iter().map(|v| (v.coords.norm() - 1.0).abs());
    let n = mesh.vertices.len() as f32;
    off.fold((0.0, 0.0), |(sum, max), d| (sum + d / n, d.max(max)))
}

fn assert_closed(mesh: &TriangleMesh) {
    let mut uses = HashMap::new();
    for f in &mesh.faces {
        for k in 0..3 {
            *uses.entry((f[k], f[(k + 1) % 3])).or_insert(0) += 1;
        }
    }
    for (&(a, b), &n) in &uses {
        assert_eq!((n, uses.get(&(b, a))), (1, Some(&1)), "edge {a} - {b}");
    }
}

/// The mesh faced inwards, its volume was -4.187.
#[test]
fn the_mesh_faces_the_way_the_normals_do() {
    let cloud = create_sphere_point_cloud(Point3::origin(), 1.0, 2000);
    let mesh = poisson_reconstruction(&cloud, 5, 1.0).unwrap();
    let want = 4.0 / 3.0 * PI;
    assert!(
        (volume(&mesh) - want).abs() < 0.01 * want,
        "{}",
        volume(&mesh)
    );
    for (v, n) in mesh.vertices.iter().zip(mesh.normals.as_ref().unwrap()) {
        assert!(v.coords.dot(n) > 0.9);
    }
    assert_closed(&mesh);

    // The same ball as a hollow.
    let inwards = cloud.normals.unwrap().iter().map(|n| -n).collect();
    let hollow = PointCloud::new(cloud.points).with_normals(inwards).unwrap();
    let mesh = poisson_reconstruction(&hollow, 5, 1.0).unwrap();
    assert!((volume(&mesh) + want).abs() < 0.01 * want);
}

/// With grids finer than the points are apart the old field had holes: the
/// error grew from 0.0021 at depth 5 to 0.0030, the area to 12.98.
/// Open3D: mean 0.0034, 0.0003 and 0.0004, largest 0.020, 0.0012 and 0.0012.
#[test]
fn a_finer_grid_is_not_less_accurate() {
    let cloud = create_sphere_point_cloud(Point3::origin(), 1.0, 2000);
    let mut coarser = f32::INFINITY;
    for (depth, largest) in [(4, 0.02), (5, 0.006), (7, 0.004)] {
        let mesh = poisson_reconstruction(&cloud, depth, 1.0).unwrap();
        let (mean, max) = off_the_sphere(&mesh);
        assert!(
            mean < coarser && max < largest,
            "depth {depth}: {mean}, {max}"
        );
        coarser = mean;
        let area = mesh.surface_area();
        assert!((area - 4.0 * PI).abs() < 0.01 * 4.0 * PI, "{area}");
    }
    assert!(coarser < 0.0013, "{coarser}");
}

/// The upper half 20 times as dense as the lower one. Before: area 14.29, mean
/// error 0.0132, largest 0.130.
#[test]
fn uneven_density_is_followed() {
    let full = create_sphere_point_cloud(Point3::origin(), 1.0, 20_000);
    let keep: Vec<usize> = (0..20_000)
        .filter(|i| full.points[*i].z > 0.0 || i % 20 == 0)
        .collect();
    let normals = full.normals.as_ref().unwrap();
    let cloud = PointCloud::new(keep.iter().map(|&i| full.points[i]).collect())
        .with_normals(keep.iter().map(|&i| normals[i]).collect())
        .unwrap();
    let mesh = poisson_reconstruction(&cloud, 7, 1.0).unwrap();
    let (mean, max) = off_the_sphere(&mesh);
    assert!(mean < 0.001 && max < 0.01, "{mean}, {max}");
    assert!((mesh.surface_area() - 4.0 * PI).abs() < 0.01 * 4.0 * PI);
    assert_closed(&mesh);
}

/// Noise of a third of the distance between the points. Open3D: mean 0.005,
/// largest 0.03. Pulling the surface to each point gave 0.017 and 0.11, with
/// eleven blobs beside the sphere.
#[test]
fn noise_is_smoothed_and_not_followed() {
    let mut rng = StdRng::seed_from_u64(3);
    let mut cloud = create_sphere_point_cloud(Point3::origin(), 1.0, 4000);
    for p in &mut cloud.points {
        let noise: f32 = StandardNormal.sample(&mut rng);
        *p *= 1.0 + 0.02 * noise;
    }
    for depth in [5, 7] {
        let mesh = poisson_reconstruction(&cloud, depth, 1.0).unwrap();
        let (mean, max) = off_the_sphere(&mesh);
        assert!(mean < 0.006 && max < 0.03, "depth {depth}: {mean}, {max}");
        let area = mesh.surface_area();
        assert!((area - 4.0 * PI).abs() < 0.03 * 4.0 * PI, "{area}");
        // One surface without handles: V - E + F = 2.
        assert_closed(&mesh);
        assert_eq!(2 * mesh.vertices.len(), mesh.faces.len() + 4);
    }
}

/// 20000 random points on the unit cube. Open3D at depth 6: mean 0.0004,
/// largest 0.005.
#[test]
fn a_cube_with_sharp_edges() {
    let mut rng = StdRng::seed_from_u64(4);
    let (mut points, mut normals) = (Vec::new(), Vec::new());
    for i in 0..20_000 {
        let mut p = Vector3::from_fn(|_, _| rng.random::<f32>());
        let mut n = Vector3::zeros();
        let side = (i / 3 % 2) as f32;
        p[i % 3] = side;
        n[i % 3] = 2.0 * side - 1.0;
        points.push(Point3::from(p));
        normals.push(n);
    }
    let cloud = PointCloud::new(points).with_normals(normals).unwrap();
    let mesh = poisson_reconstruction(&cloud, 6, 1.0).unwrap();
    assert!((volume(&mesh) - 1.0).abs() < 0.01, "{}", volume(&mesh));
    let off = |v: &Point3<f32>| {
        let q = v.coords.map(|c| (c - 0.5).abs() - 0.5);
        (q.sup(&Vector3::zeros()).norm() + q.max().min(0.0)).abs()
    };
    let mean = mesh.vertices.iter().map(off).sum::<f32>() / mesh.vertices.len() as f32;
    let max = mesh.vertices.iter().map(off).fold(0.0, f32::max);
    assert!(mean < 0.001 && max < 0.015, "{mean}, {max}");
}

/// Neither the unit, nor the length of the normals, nor points without a
/// position or normal matter, and two calls agree in every bit.
#[test]
fn what_must_not_matter() {
    let cloud = create_sphere_point_cloud(Point3::origin(), 1.0, 1000);
    let want = poisson_reconstruction(&cloud, 5, 1.0).unwrap();
    let again = poisson_reconstruction(&cloud, 5, 1.0).unwrap();
    assert_eq!(
        (&want.vertices, &want.faces),
        (&again.vertices, &again.faces)
    );

    let scale = 1.0 / 1024.0;
    let mut points: Vec<_> = cloud.points.iter().map(|p| p * scale).collect();
    let mut normals: Vec<_> = cloud.normals.unwrap().iter().map(|n| n * 4.0).collect();
    points.extend([Point3::new(f32::NAN, 0.0, 0.0), Point3::origin()]);
    normals.extend([Vector3::z(), Vector3::zeros()]);
    let small = PointCloud::new(points).with_normals(normals).unwrap();
    let mesh = poisson_reconstruction(&small, 5, 1.0).unwrap();
    assert_eq!(mesh.faces.len(), want.faces.len());
    let (mean, max) = off_the_sphere(&TriangleMesh::with_vertices_and_faces(
        mesh.vertices.iter().map(|v| v / scale).collect(),
        mesh.faces,
    ));
    assert!(mean < 0.005 && max < 0.02, "{mean}, {max}");
}
