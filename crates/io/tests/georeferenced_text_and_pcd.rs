//! PCD and OBJ files with map coordinates.
//!
//! PCD allows 8-byte coordinates and both formats have a text form, so the file
//! can hold a UTM position to the millimetre. The `f32` readers rounded a
//! northing of 5,000,000 m to the nearest half metre; the `*_with_offset`
//! readers must not.

use cv_io::{ObjMesh, read_pcd, read_pcd_with_offset};
use nalgebra::{Point3, Vector3};

fn truth() -> Vec<[f64; 3]> {
    (0..20)
        .map(|i| {
            let d = i as f64 * 0.013;
            [500_000.25 + d, 5_000_000.5 - d, 1_200.0 + d]
        })
        .collect()
}

fn check(points: &[Point3<f32>], offset: Vector3<f64>, truth: &[[f64; 3]]) {
    assert_eq!(points.len(), truth.len());
    for (p, t) in points.iter().zip(truth) {
        for axis in 0..3 {
            let world = p[axis] as f64 + offset[axis];
            assert!(
                (world - t[axis]).abs() < 1e-6,
                "axis {axis}: {world} vs {}",
                t[axis]
            );
        }
    }
}

fn header(n: usize, data: &str) -> String {
    format!(
        "VERSION 0.7\nFIELDS x y z\nSIZE 8 8 8\nTYPE F F F\nCOUNT 1 1 1\n\
         WIDTH {n}\nHEIGHT 1\nPOINTS {n}\nDATA {data}\n"
    )
}

#[test]
fn pcd_ascii_and_binary_doubles_survive() {
    let truth = truth();
    let mut ascii = header(truth.len(), "ascii");
    let mut binary = header(truth.len(), "binary").into_bytes();
    for p in &truth {
        ascii += &format!("{:?} {:?} {:?}\n", p[0], p[1], p[2]);
        binary.extend(p.iter().flat_map(|v| v.to_le_bytes()));
    }
    for file in [ascii.as_bytes(), &binary] {
        let (cloud, offset) = read_pcd_with_offset(file).unwrap();
        check(&cloud.points, offset, &truth);

        // The plain reader keeps its meaning: file coordinates, rounded.
        let plain = read_pcd(file).unwrap();
        assert!(
            plain
                .points
                .iter()
                .zip(&truth)
                .all(|(p, t)| p.y == t[1] as f32)
        );
    }
}

#[test]
fn obj_vertices_survive() {
    let truth = truth();
    let mut text = String::new();
    for p in &truth {
        text += &format!("v {:?} {:?} {:?}\n", p[0], p[1], p[2]);
    }
    text += "f 1 2 3\n";
    let (mesh, offset) = ObjMesh::read_with_offset(text.as_bytes()).unwrap();
    check(&mesh.vertices, offset, &truth);
    assert_eq!(mesh.faces, vec![vec![0, 1, 2]]);
}

#[test]
fn empty_and_non_finite_input() {
    let (cloud, offset) = read_pcd_with_offset(header(0, "ascii").as_bytes()).unwrap();
    assert!(cloud.points.is_empty());
    assert_eq!(offset, Vector3::zeros());
    let (mesh, offset) = ObjMesh::read_with_offset("".as_bytes()).unwrap();
    assert!(mesh.vertices.is_empty());
    assert_eq!(offset, Vector3::zeros());

    for bad in ["nan 0 0", "inf 0 0", "0 0 0\n1e300 0 0"] {
        let n = bad.lines().count();
        let pcd = header(n, "ascii") + bad + "\n";
        assert!(read_pcd_with_offset(pcd.as_bytes()).is_err(), "pcd {bad:?}");
        let obj: String = bad.lines().map(|l| format!("v {l}\n")).collect();
        assert!(
            ObjMesh::read_with_offset(obj.as_bytes()).is_err(),
            "obj {bad:?}"
        );
    }
}
