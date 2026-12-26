//! Vertex colours (`v x y z r g b`) and normals (`vn`, `f v//vn`) in OBJ files.
//!
//! Open3D 0.20 writes both. The expected colours and normals are those that
//! `open3d.io.read_triangle_mesh` returns for the same text. Where RETINA
//! returns none on purpose, a comment gives the reason.

use cv_core::PointCloud;
use cv_io::{ObjMesh, read_obj, write_obj};
use nalgebra::{Point3, Vector3};

const TRIANGLE: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";

fn colours(text: &str) -> Option<Vec<Point3<f32>>> {
    let cloud = read_obj(text.as_bytes()).unwrap();
    let mesh = ObjMesh::read(text.as_bytes()).unwrap().to_triangle_mesh();
    assert_eq!(
        cloud.colors, mesh.colors,
        "read_obj and ObjMesh differ on {text:?}"
    );
    mesh.colors
}

fn normals(text: &str) -> Option<Vec<Vector3<f32>>> {
    let cloud = read_obj(text.as_bytes()).unwrap();
    let mesh = ObjMesh::read(text.as_bytes()).unwrap().to_triangle_mesh();
    assert_eq!(
        cloud.normals, mesh.normals,
        "read_obj and ObjMesh differ on {text:?}"
    );
    mesh.normals
}

#[test]
fn vertex_colours_are_read() {
    let text = "v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nf 1 2 3\n";
    let expected = vec![
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(0.0, 0.0, 1.0),
    ];
    assert_eq!(colours(text), Some(expected));
}

/// A fourth number is a weight, words after the coordinates are not a colour,
/// and a colour that some vertices lack cannot be kept per vertex.
#[test]
fn incomplete_colours_are_left_out() {
    assert_eq!(colours("v 0 0 0 1\nv 1 0 0 1\nv 0 1 0 1\nf 1 2 3\n"), None);
    assert_eq!(colours("v 0 0 0 # one two three\n"), None);
    assert_eq!(colours("v 0 0 0 a b c\n"), None);
    // Open3D fills the gap with black here.
    assert_eq!(
        colours("v 0 0 0 1 0 0\nv 1 0 0\nv 0 1 0 0 0 1\nf 1 2 3\n"),
        None
    );
    assert_eq!(colours("v 1 0 0\nv 0 0 0 1 0 0\n"), None);
}

#[test]
fn normals_are_assigned_through_the_faces() {
    let up = Vector3::new(0.0, 0.0, 1.0);
    let own = "v 0 0 0\nvn 0 0 1\nv 1 0 0\nvn 0 0 1\nv 0 1 0\nvn 0 0 1\nf 1//1 2//2 3//3\n";
    assert_eq!(normals(own), Some(vec![up; 3]));
    // One shared normal, texture coordinates in between, relative indices, and
    // normals listed after the face.
    for tail in [
        "vn 0 0 1\nf 1//1 2//1 3//1\n",
        "vt 0 0\nvn 0 0 1\nf 1/1/1 2/1/1 3/1/1 # comment\n",
        "vn 1 0 0\nvn 0 0 1\nf -3//-1 -2//-1 -1//-1\n",
        "f 1//1 2//1 3//1\nvn 0 0 1\n",
    ] {
        assert_eq!(
            normals(&format!("{TRIANGLE}{tail}")),
            Some(vec![up; 3]),
            "{tail:?}"
        );
    }
    // The order follows the face, not the `vn` lines.
    let swapped = format!("{TRIANGLE}vn 1 0 0\nvn 0 1 0\nvn 0 0 1\nf 1//3 2//2 3//1\n");
    assert_eq!(
        normals(&swapped),
        Some(vec![Vector3::z(), Vector3::y(), Vector3::x()])
    );
}

/// A mesh with one normal per vertex cannot hold a hard edge, where a vertex
/// has another normal in each face. (Open3D splits such vertices instead.)
#[test]
fn ambiguous_or_missing_normals_are_left_out() {
    for tail in [
        "v 0 0 1\nvn 0 0 1\nvn 1 0 0\nf 1//1 2//1 3//1\nf 1//2 3//2 4//2\n",
        "vn 0 0 1\nf 1 2 3\n",
        "vn 0 0 1\nf 1//1 2//1 3\n",
        "v 5 5 5\nvn 0 0 1\nf 1//1 2//1 3//1\n",
        "vn 0 0 1\nf 1//1 2//1 3//2\n",
        "vn 0 0 1\nf 1//1 2//1 3//0\n",
        "vn 0 0 1\nf 1//1 2//1 3//x\n",
    ] {
        assert_eq!(normals(&format!("{TRIANGLE}{tail}")), None, "{tail:?}");
    }
    // The same direction listed twice is no conflict.
    let twice = "v 0 0 1\nvn 0 0 1\nvn 0 0 1\nf 1//1 2//1 3//1\nf 1//2 3//2 4//2\n";
    assert_eq!(
        normals(&format!("{TRIANGLE}{twice}")),
        Some(vec![Vector3::z(); 4])
    );
}

/// MSVC programs print the normal of a face without area as `-nan(ind)`. The
/// geometry must stay readable, as it is in Open3D, and the normals after the
/// damaged line must keep their numbers.
#[test]
fn a_damaged_normal_line_costs_only_the_normals() {
    for bad in [
        "vn 0 0",
        "vn 0 zero 1",
        "vn -nan(ind) -nan(ind) -nan(ind)",
        "vn",
    ] {
        let used = format!("{TRIANGLE}{bad}\nvn 0 0 1\nf 1//1 2//2 3//2\n");
        assert_eq!(normals(&used), None, "{bad:?}");
        assert_eq!(normals(&format!("v 0 0 0\n{bad}\n")), None, "{bad:?}");
        let unused = format!("{TRIANGLE}{bad}\nvn 0 0 1\nf 1//2 2//2 3//2\n");
        assert_eq!(normals(&unused), Some(vec![Vector3::z(); 3]), "{bad:?}");
    }
}

#[test]
fn clouds_and_meshes_keep_colours_and_normals_when_written() {
    let mut cloud = PointCloud::new(vec![
        Point3::new(0.1, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(0.0, 0.0, 1.0),
    ]);
    cloud.colors = Some(
        (0..4)
            .map(|i| Point3::new(0.1 * i as f32, 0.7, 1.0))
            .collect(),
    );
    cloud.normals = Some((0..4).map(|i| Vector3::new(0.6, 0.8, i as f32)).collect());
    let mut text = Vec::new();
    write_obj(&mut text, &cloud).unwrap();
    let back = read_obj(text.as_slice()).unwrap();
    assert_eq!(back.points, cloud.points);
    assert_eq!(back.colors, cloud.colors);
    assert_eq!(back.normals, cloud.normals);

    let mesh = ObjMesh {
        vertices: cloud.points.clone(),
        faces: vec![vec![0, 1, 2], vec![3, 2, 1]],
        colors: cloud.colors.clone(),
        normals: cloud.normals.clone(),
    };
    let mut text = Vec::new();
    mesh.write(&mut text).unwrap();
    let back = ObjMesh::read(text.as_slice()).unwrap();
    assert_eq!(back.vertices, mesh.vertices);
    assert_eq!(back.faces, mesh.faces);
    assert_eq!(back.colors, mesh.colors);
    assert_eq!(back.normals, mesh.normals);
}

/// Meshes often have vertices that no face uses. Our writer and that of Open3D
/// number the normals like the vertices, so such a vertex still has one.
#[test]
fn a_vertex_without_a_face_keeps_its_normal() {
    let mesh = ObjMesh {
        vertices: (0..5).map(|i| Point3::new(i as f32, 0.0, 1.0)).collect(),
        faces: vec![vec![0, 1, 3]],
        colors: None,
        normals: Some((0..5).map(|i| Vector3::new(1.0, 0.0, i as f32)).collect()),
    };
    let mut text = Vec::new();
    mesh.write(&mut text).unwrap();
    assert_eq!(normals(std::str::from_utf8(&text).unwrap()), mesh.normals);
    // Other numbers say nothing about the vertex that is left over, and neither
    // does a file whose faces name no normals.
    let four = "v 5 5 5\nvn 1 0 0\nvn 0 1 0\nvn 0 0 1\nvn 0 0 -1\n";
    for face in ["f 1//2 2//1 3//3\n", "f 1 2 3\n"] {
        assert_eq!(
            normals(&format!("{TRIANGLE}{four}{face}")),
            None,
            "{face:?}"
        );
    }
}
