//! PCL marks a pixel without a depth measurement by x = y = z = NaN, so the
//! organised clouds of depth cameras contain such rows. They are left out,
//! together with their normal and colour.
//!
//! Open3D 0.20 reads the binary file below and returns the same three points
//! with `remove_nan_points=True`.

use cv_core::PointCloud;
use cv_io::{read_pcd, read_pcd_with_offset, write_pcd_binary_compressed};
use nalgebra::{Point3, Vector3};

const NAN: f32 = f32::NAN;

/// x y z, normal, packed colour as an integer.
const ROWS: [([f32; 6], u32); 4] = [
    ([NAN, NAN, NAN, NAN, NAN, NAN], 0x010203),
    ([0.0, 0.0, 1.0, 0.0, 0.0, 1.0], 0xff0000),
    ([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 0x00ff00),
    ([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], 0x0000ff),
];

fn header(data: &str) -> String {
    format!(
        "VERSION 0.7\nFIELDS x y z normal_x normal_y normal_z rgb\nSIZE 4 4 4 4 4 4 4\n\
         TYPE F F F F F F U\nCOUNT 1 1 1 1 1 1 1\nWIDTH 2\nHEIGHT 2\nVIEWPOINT 0 0 0 1 0 0 0\n\
         POINTS 4\nDATA {data}\n"
    )
}

fn files() -> Vec<(&'static str, Vec<u8>)> {
    let mut ascii = header("ascii");
    let mut binary = header("binary").into_bytes();
    let mut columns: Vec<Vec<u8>> = vec![Vec::new(); 7];
    for (values, colour) in ROWS {
        for (value, column) in values.iter().zip(&mut columns) {
            ascii += &format!("{value} ").to_lowercase();
            binary.extend(value.to_le_bytes());
            column.extend(value.to_le_bytes());
        }
        ascii += &format!("{colour}\n");
        binary.extend(colour.to_le_bytes());
        columns[6].extend(colour.to_le_bytes());
    }
    // LZF without any back-reference: runs of up to 32 bytes behind their
    // length minus one.
    let plain = columns.concat();
    let packed: Vec<u8> = plain
        .chunks(32)
        .flat_map(|run| std::iter::once(run.len() as u8 - 1).chain(run.iter().copied()))
        .collect();
    let mut compressed = header("binary_compressed").into_bytes();
    compressed.extend((packed.len() as u32).to_le_bytes());
    compressed.extend((plain.len() as u32).to_le_bytes());
    compressed.extend(packed);
    vec![
        ("ascii", ascii.into_bytes()),
        ("binary", binary),
        ("binary_compressed", compressed),
    ]
}

fn assert_three_points(cloud: &PointCloud, offset: Vector3<f64>, format: &str) {
    let points: Vec<Vector3<f64>> = cloud
        .points
        .iter()
        .map(|p| p.coords.cast::<f64>() + offset)
        .collect();
    let expected = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]].map(Vector3::from);
    assert_eq!(points, expected, "{format}");
    let normals = [Vector3::z(), Vector3::y(), Vector3::x()];
    assert_eq!(cloud.normals.as_deref(), Some(&normals[..]), "{format}");
    let colours = [
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(0.0, 0.0, 1.0),
    ];
    assert_eq!(cloud.colors.as_deref(), Some(&colours[..]), "{format}");
}

#[test]
fn points_without_a_measurement_are_left_out() {
    for (format, file) in files() {
        let cloud = read_pcd(file.as_slice()).unwrap_or_else(|e| panic!("{format}: {e}"));
        assert_three_points(&cloud, Vector3::zeros(), format);
        // The first row is NaN and must not become the offset.
        let (cloud, offset) = read_pcd_with_offset(file.as_slice()).unwrap();
        assert!(offset.iter().all(|c| c.is_finite()), "{format}: {offset}");
        assert_three_points(&cloud, offset, format);
    }
}

/// `POINTS` counts the rows of the file, with the ones left out.
#[test]
fn rows_after_the_declared_count_are_not_read() {
    let file = format!("{}{}", header("ascii").replace("POINTS 4", "POINTS 2"), {
        let row = |x: &str| format!("{x} {x} {x} 0 0 1 255\n");
        [row("nan"), row("1"), row("2"), row("3")].concat()
    });
    let cloud = read_pcd(file.as_bytes()).unwrap();
    assert_eq!(cloud.points, vec![Point3::new(1.0, 1.0, 1.0)]);
}

/// Only NaN in all three coordinates marks a missing point: not infinity, not a
/// number that is too large for `f32`, and not a row that is NaN in part.
#[test]
fn other_coordinates_that_are_not_finite_are_still_an_error() {
    for bad in ["inf 0 0", "0 -inf 0", "0 0 1e40", "nan 0 0", "nan nan inf"] {
        let file = format!("{}{bad} 0 0 1 255\n", header("ascii"));
        assert!(read_pcd(file.as_bytes()).is_err(), "{bad}");
    }
    let mut file = header("binary").into_bytes();
    for _ in 0..4 {
        file.extend(
            [f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                .iter()
                .flat_map(|v| v.to_le_bytes()),
        );
    }
    assert!(read_pcd(file.as_slice()).is_err());
}

#[test]
fn a_cloud_without_any_measurement_is_empty() {
    let cloud = PointCloud::new(vec![Point3::new(NAN, NAN, NAN); 6]);
    let mut file = Vec::new();
    write_pcd_binary_compressed(&mut file, &cloud).unwrap();
    assert!(read_pcd(file.as_slice()).unwrap().points.is_empty());
}
