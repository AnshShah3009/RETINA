//! Small gaps in the STL code: faces that refer to no vertex, and ASCII files
//! that separate the words by more than one space.

use cv_io::{TriangleMesh, read_stl, write_stl};
use nalgebra::Point3;
use std::io::Cursor;

/// `write_ply_mesh` and `write_glb` return an error for such a mesh; the STL
/// writers panicked.
#[test]
fn a_face_without_its_vertex_is_an_error() {
    let mut mesh = TriangleMesh::new();
    mesh.vertices = vec![Point3::origin(), Point3::new(1.0, 0.0, 0.0)];
    mesh.faces = vec![[0, 1, 2]];
    for binary in [true, false] {
        let mut out = Vec::new();
        assert!(write_stl(&mut out, &mesh, binary).is_err());
        assert!(out.is_empty(), "nothing may be written before the check");
    }
}

/// Open3D 0.20 reads this file as one triangle.
#[test]
fn words_may_be_separated_by_several_spaces() {
    let text = "solid x\n facet  normal 0 0 1\n  outer\t loop\n   vertex 0 0 0\n   vertex 1 0 0\n   \
                vertex 0 1 0\n  endloop\n endfacet\nendsolid x\n";
    let mesh = read_stl(Cursor::new(text)).unwrap();
    assert_eq!(mesh.faces, [[0, 1, 2]]);
    assert_eq!(mesh.vertices[1], Point3::new(1.0, 0.0, 0.0));
}
