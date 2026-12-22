//! Colours are rounded to the nearest byte, as Open3D does.
//!
//! The PLY and PCD writers truncated, so 0.5 became 127 and every colour that
//! was not already a multiple of 1/255 came back up to one step too dark.

use cv_core::PointCloud;
use nalgebra::Point3;

/// Bytes Open3D 0.20 stores for these values, in PLY and in PCD alike.
const OPEN3D: [(f32, u8); 12] = [
    (0.0, 0),
    (0.001, 0),
    (0.002, 1),
    (0.1, 26),
    (0.25, 64),
    (0.3, 77),
    (0.5, 128),
    (0.7, 179),
    (0.75, 191),
    (0.998, 254),
    (0.999, 255),
    (1.0, 255),
];

fn cloud() -> PointCloud {
    let mut cloud = PointCloud::new(vec![Point3::origin(); OPEN3D.len()]);
    cloud.colors = Some(OPEN3D.iter().map(|&(v, _)| Point3::new(v, v, v)).collect());
    cloud
}

fn check(read: PointCloud) {
    for (c, (v, byte)) in read.colors.unwrap().iter().zip(OPEN3D) {
        assert_eq!(
            c.map(|x| x * 255.0),
            Point3::from([byte as f32; 3]),
            "for {v}"
        );
    }
}

#[test]
fn ply_and_pcd_round_like_open3d() {
    let mut ply = Vec::new();
    cv_io::write_ply(&mut ply, &cloud()).unwrap();
    check(cv_io::read_ply(&ply[..]).unwrap());
    let mut pcd = Vec::new();
    cv_io::write_pcd_binary(&mut pcd, &cloud()).unwrap();
    check(cv_io::read_pcd(&pcd[..]).unwrap());
}
