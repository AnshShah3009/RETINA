//! Mesh processing keeps colours with their vertices and gives the same answer
//! in every call.

use cv_3d::mesh::TriangleMesh;
use cv_3d::mesh::processing::{loop_subdivision, simplify_vertex_clustering};
use cv_3d::spatial::VoxelGrid;
use nalgebra::Point3;

/// Two squares, a red one at x = 0..1 and a blue one at x = 10..11, and two
/// triangles between them.
fn two_squares() -> TriangleMesh {
    let mut mesh = TriangleMesh::with_vertices_and_faces(
        [0.0, 10.0]
            .into_iter()
            .flat_map(|x| {
                [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
                    .map(|(dx, y)| Point3::new(x + dx, y, 0.0))
            })
            .collect(),
        vec![
            [0, 1, 2],
            [1, 3, 2],
            [4, 5, 6],
            [5, 7, 6],
            [1, 4, 3],
            [4, 6, 3],
        ],
    );
    let (red, blue) = (Point3::new(1.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.0));
    mesh.colors = Some([[red; 4], [blue; 4]].concat());
    mesh
}

#[test]
fn clustering_keeps_the_colors_with_the_vertices() {
    let mut first: Option<TriangleMesh> = None;
    for _ in 0..10 {
        let mut mesh = two_squares();
        simplify_vertex_clustering(&mut mesh, 1.0);
        let colors = mesh.colors.as_ref().unwrap();
        assert_eq!(colors.len(), mesh.vertices.len());
        for (v, color) in mesh.vertices.iter().zip(colors) {
            let want = if v.x < 5.0 {
                Point3::new(1.0, 0.0, 0.0)
            } else {
                Point3::new(0.0, 0.0, 1.0)
            };
            assert_eq!(*color, want, "at {v:?}");
        }
        let first = first.get_or_insert_with(|| mesh.clone());
        assert_eq!(mesh.vertices, first.vertices);
        assert_eq!(mesh.faces, first.faces);
    }
}

#[test]
fn clustering_averages_positions_and_colors() {
    let mut mesh = two_squares();
    simplify_vertex_clustering(&mut mesh, 100.0);
    assert_eq!(mesh.vertices, [Point3::new(5.5, 0.5, 0.0)]);
    assert_eq!(mesh.colors, Some(vec![Point3::new(0.5, 0.0, 0.5)]));
}

/// The colour of a vertex is a linear function of its position here, and
/// subdivision takes the same averages of both.
#[test]
fn subdivision_treats_colors_like_positions() {
    let color = |v: &Point3<f32>| Point3::new(0.05 * v.x, 0.25 + 0.5 * v.y, 1.0 - 0.05 * v.x);
    let mut mesh = two_squares();
    mesh.colors = Some(mesh.vertices.iter().map(color).collect());
    loop_subdivision(&mut mesh);
    let colors = mesh.colors.as_ref().unwrap();
    assert_eq!((mesh.vertices.len(), colors.len()), (21, 21));
    for (v, c) in mesh.vertices.iter().zip(colors) {
        assert!((c - color(v)).norm() < 1e-6, "{c:?} at {v:?}");
    }
}

#[test]
fn colors_that_do_not_fit_are_dropped() {
    for process in [loop_subdivision, |m: &mut _| {
        simplify_vertex_clustering(m, 1.0)
    }] {
        let mut mesh = two_squares();
        mesh.colors = Some(vec![Point3::origin(); 3]);
        process(&mut mesh);
        assert_eq!(mesh.colors, None);
    }
}

/// A 30 x 30 height field; sums in the order of a hash set differed in 233 of
/// the coordinates from call to call.
#[test]
fn subdivision_is_the_same_in_every_call() {
    let vertices: Vec<_> = (0..900)
        .map(|i| {
            let (x, y) = ((i % 30) as f32 * 0.37, (i / 30) as f32 * 0.41);
            Point3::new(x, y, (x * 1.3).sin() * y.cos())
        })
        .collect();
    let faces: Vec<_> = (0..870)
        .filter(|a| a % 30 != 29)
        .flat_map(|a| [[a, a + 1, a + 31], [a, a + 31, a + 30]])
        .collect();
    let subdivided = || {
        let mut mesh = TriangleMesh::with_vertices_and_faces(vertices.clone(), faces.clone());
        loop_subdivision(&mut mesh);
        mesh.vertices
    };
    let first = subdivided();
    for _ in 0..5 {
        assert_eq!(subdivided(), first);
    }
}

#[test]
fn voxel_grid_downsamples_in_the_order_of_the_voxels() {
    let points: Vec<_> = (0..200)
        .map(|i| Point3::new((i * 37 % 200) as f32, 0.0, 0.0))
        .collect();
    let mut grid = VoxelGrid::new(Point3::origin(), 2.0);
    for (i, p) in points.iter().enumerate() {
        grid.insert(*p, i);
    }
    let want: Vec<_> = (0..100)
        .map(|i| Point3::new(2.0 * i as f32 + 0.5, 0.0, 0.0))
        .collect();
    assert_eq!(grid.downsample(&points), want);
}
