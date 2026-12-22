//! `ball_pivoting_radii` against Open3D 0.20.0's
//! `create_from_point_cloud_ball_pivoting` and OpenCV 5.1.0's `createMeshBPA`
//! with several radii, on the same clouds with the same normals.

#[path = "../../pointcloud/tests/clouds/mod.rs"]
mod clouds;

use clouds::torus;
use cv_3d::mesh::TriangleMesh;
use cv_3d::mesh::reconstruction::{ball_pivoting, ball_pivoting_radii};
use cv_core::PointCloud;
use nalgebra::{Point3, Vector3};
use std::collections::HashSet;

/// A plane sampled every 0.05 on one side and every 0.2 on the other.
fn uneven_plane() -> PointCloud {
    let mut points = Vec::new();
    let mut grid = |n: i32, x: f64, step: f64, shift: &dyn Fn(i32, i32) -> (f64, f64)| {
        for j in 0..n {
            for i in 0..n {
                let (dx, dy) = shift(i, j);
                points.push(Point3::new(
                    (x + i as f64 * step + dx) as f32,
                    (j as f64 * step + dy) as f32,
                    0.0,
                ));
            }
        }
    };
    grid(21, 0.0, 0.05, &|i, j| {
        let k = ((i * 7 + j * 13) % 5) as f64 * 0.004;
        (k, -k)
    });
    grid(6, 1.2, 0.2, &|i, j| {
        let k = ((i * 3 + j * 5) % 4) as f64 * 0.01;
        (k, k)
    });
    let up = vec![Vector3::z(); points.len()];
    PointCloud::new(points).with_normals(up).unwrap()
}

/// Every edge once in each direction at most, so nothing overlaps or folds
/// back, and every triangle on the side of its normals.
fn assert_surface(mesh: &TriangleMesh, cloud: &PointCloud) {
    let mut directed = HashSet::new();
    let normals = cloud.normals.as_ref().unwrap();
    for (face, n) in mesh.faces.iter().zip(mesh.compute_face_normals()) {
        for k in 0..3 {
            let edge = (face[k], face[(k + 1) % 3]);
            assert!(directed.insert(edge), "edge {edge:?} is used twice");
        }
        assert!(face.iter().all(|&v| n.dot(&normals[v]) > 0.0));
    }
}

fn vertices_used(mesh: &TriangleMesh) -> usize {
    mesh.faces.iter().flatten().collect::<HashSet<_>>().len()
}

#[test]
fn a_larger_ball_carries_on_where_the_smaller_one_stops() {
    let cloud = uneven_plane();
    // (radii, triangles, area, points used), as Open3D.
    for (radii, faces, area, used) in [
        (&[0.05f32][..], 800, 1.0, 441),
        (&[0.2], 898, 2.2175, 477),
        (&[0.05, 0.2], 898, 2.2175, 477),
        // The order does not matter.
        (&[0.2, 0.05, 0.05], 898, 2.2175, 477),
    ] {
        let mesh = ball_pivoting_radii(&cloud, radii).unwrap();
        assert_eq!(mesh.faces.len(), faces, "{radii:?}");
        assert!((mesh.surface_area() - area).abs() < 1e-3);
        assert_eq!(vertices_used(&mesh), used);
        assert_surface(&mesh, &cloud);
    }
}

/// 1500 random points on a torus of area 13.82. A closed mesh has 3000
/// triangles, so what is missing are holes. Balls of 0.06, 0.1 and 0.15 give
/// 2923 in Open3D and 2955 in OpenCV; this gives 2967.
#[test]
fn random_points_on_a_torus() {
    let (points, normals) = torus(1500, 3);
    let cloud = PointCloud::new(points).with_normals(normals).unwrap();

    let one = ball_pivoting_radii(&cloud, &[0.06]).unwrap();
    assert_eq!((one.faces.len(), vertices_used(&one)), (1109, 1209));
    assert_eq!(one.faces, ball_pivoting(&cloud, 0.06).faces);

    let mesh = ball_pivoting_radii(&cloud, &[0.06, 0.1, 0.15]).unwrap();
    assert_surface(&mesh, &cloud);
    assert_eq!(vertices_used(&mesh), 1500);
    assert!((2955..=3000).contains(&mesh.faces.len()));
    let area = mesh.surface_area();
    assert!(area > 13.0093 && area < 13.82, "{area}");
    // The triangles of the smallest ball stay.
    assert_eq!(mesh.faces[..one.faces.len()], one.faces);
}

#[test]
fn bad_radii_and_small_clouds() {
    let cloud = uneven_plane();
    for radii in [&[][..], &[0.1, 0.0], &[-0.1], &[f32::NAN], &[f32::INFINITY]] {
        assert!(ball_pivoting_radii(&cloud, radii).is_err(), "{radii:?}");
    }
    for n in 0..3 {
        let few = PointCloud::new(cloud.points[..n].to_vec());
        assert!(ball_pivoting_radii(&few, &[1.0]).unwrap().faces.is_empty());
    }
    let mut holed = uneven_plane();
    holed.points[100].x = f32::NAN;
    let mesh = ball_pivoting_radii(&holed, &[0.05, 0.2]).unwrap();
    assert!(mesh.faces.iter().flatten().all(|&v| v != 100));
    assert_eq!(vertices_used(&mesh), 476);
}
