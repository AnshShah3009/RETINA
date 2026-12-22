//! Survey coordinates must survive a LAS round trip.
//!
//! `read_las` returns `f32` points. At a UTM northing of 5,000,000 m the spacing
//! between neighbouring `f32` values is 0.5 m, so points one centimetre apart
//! collapse onto each other. `write_las` had its own limit: the LAS default
//! transform (scale 0.001, offset 0) cannot store coordinates beyond about
//! 2,147,483 m, so a UTM northing could not be written at all.
//!
//! `read_las_with_offset` and `write_las_with_offset` split a coordinate into a
//! shared `f64` offset and a small `f32` remainder, which keeps the millimetres.

#![cfg(feature = "las")]

use cv_io::{LasData, read_las, read_las_with_offset, write_las, write_las_with_offset};
use nalgebra::{Point3, Vector3};
use std::path::PathBuf;

/// UTM zone 32N, somewhere in the Alps.
const ORIGIN: [f64; 3] = [500_000.0, 5_000_000.0, 1_200.0];

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!("retina_{tag}_{}.las", std::process::id())))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn data(points: Vec<Point3<f32>>) -> LasData {
    LasData {
        num_points: points.len(),
        points,
        colors: None,
        intensities: None,
        classifications: None,
        return_numbers: None,
        number_of_returns: None,
        gps_times: None,
        bounds: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }
}

/// Writes a file the way a survey tool does, with the `las` crate directly, so
/// that reading is tested against a file this crate did not produce.
fn survey_file(tag: &str, points: &[[f64; 3]]) -> TempFile {
    let file = TempFile::new(tag);
    let mut builder = las::Builder::from((1, 2));
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: ORIGIN[0],
        },
        y: las::Transform {
            scale: 0.001,
            offset: ORIGIN[1],
        },
        z: las::Transform {
            scale: 0.001,
            offset: 0.0,
        },
    };
    let mut writer = las::Writer::from_path(&file.0, builder.into_header().unwrap()).unwrap();
    for p in points {
        writer
            .write_point(las::Point {
                x: p[0],
                y: p[1],
                z: p[2],
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();
    file
}

/// Points one centimetre apart along the northing.
fn centimetre_line(n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let d = i as f64 * 0.01;
            [ORIGIN[0] + d, ORIGIN[1] + d, ORIGIN[2] + d]
        })
        .collect()
}

#[test]
fn an_offset_keeps_the_centimetres_that_f32_drops() {
    let truth = centimetre_line(50);
    let file = survey_file("las_utm_read", &truth);

    // What a plain f32 reader can do: all 50 northings land on one or two values.
    let plain = read_las(&file.0).unwrap();
    let mut northings: Vec<f32> = plain.points.iter().map(|p| p.y).collect();
    northings.dedup();
    assert!(northings.len() <= 2, "{northings:?}");

    let (local, offset) = read_las_with_offset(&file.0).unwrap();
    assert_eq!(local.points.len(), truth.len());
    assert_eq!(local.num_points, truth.len());
    for (p, t) in local.points.iter().zip(&truth) {
        for axis in 0..3 {
            let world = p[axis] as f64 + offset[axis];
            assert!(
                (world - t[axis]).abs() < 1e-4,
                "axis {axis}: {world} vs {}",
                t[axis]
            );
        }
    }
    // Attributes still belong to their points, and the box is in the same frame.
    assert_eq!(local.intensities.as_ref().unwrap().len(), truth.len());
    let b = local.bounds;
    assert!(((b.4 - b.1) - 0.49).abs() < 1e-4, "{b:?}");
}

#[test]
fn a_utm_cloud_can_be_written_and_read_back() {
    let points: Vec<Point3<f32>> = (0..100)
        .map(|i| Point3::new(i as f32 * 0.013, i as f32 * -0.017, i as f32 * 0.5))
        .collect();
    let offset = Vector3::from(ORIGIN);
    let file = TempFile::new("las_utm_write");
    write_las_with_offset(&file.0, &data(points.clone()), &offset).unwrap();

    let (local, read_offset) = read_las_with_offset(&file.0).unwrap();
    for (p, q) in local.points.iter().zip(&points) {
        for axis in 0..3 {
            let world = p[axis] as f64 + read_offset[axis];
            let truth = q[axis] as f64 + offset[axis];
            assert!(
                (world - truth).abs() < 1e-4,
                "axis {axis}: {world} vs {truth}"
            );
        }
    }
}

/// Before, this failed with `InvalidInverseTransform`.
#[test]
fn plain_write_accepts_coordinates_beyond_the_default_transform() {
    let points = vec![
        Point3::new(500_000.0, 5_000_000.0, 10.0),
        Point3::new(500_100.0, 5_000_200.5, 20.0),
    ];
    let file = TempFile::new("las_plain_utm");
    write_las(&file.0, &data(points.clone())).unwrap();
    assert_eq!(read_las(&file.0).unwrap().points, points);
}

/// A 10 cm object scanned in metres: the fixed 1 mm grid turned it into steps.
#[test]
fn a_small_object_is_not_snapped_to_a_millimetre_grid() {
    let points: Vec<Point3<f32>> = (0..100)
        .map(|i| Point3::new(i as f32 * 0.001_03, 0.0, i as f32 * 1e-4))
        .collect();
    let file = TempFile::new("las_small");
    write_las(&file.0, &data(points.clone())).unwrap();
    for (p, q) in read_las(&file.0).unwrap().points.iter().zip(&points) {
        assert!((p - q).norm() < 1e-6, "{p:?} vs {q:?}");
    }
}

/// An extent wider than the 32-bit grid at 1 mm needs a coarser grid, not an error.
#[test]
fn a_continental_extent_still_fits() {
    let points = vec![Point3::new(-4.0e6, 0.0, 0.0), Point3::new(4.0e6, 1.0, 1.0)];
    let file = TempFile::new("las_wide");
    write_las(&file.0, &data(points.clone())).unwrap();
    for (p, q) in read_las(&file.0).unwrap().points.iter().zip(&points) {
        assert!((p - q).norm() < 0.01, "{p:?} vs {q:?}");
    }
}

#[test]
fn degenerate_clouds_and_bad_values() {
    let file = TempFile::new("las_degenerate");
    let offset = Vector3::from(ORIGIN);

    write_las_with_offset(&file.0, &data(vec![]), &offset).unwrap();
    let (empty, read_offset) = read_las_with_offset(&file.0).unwrap();
    assert!(empty.points.is_empty());
    assert_eq!(read_offset, Vector3::zeros());

    write_las_with_offset(&file.0, &data(vec![Point3::new(0.25, 0.5, 0.75)]), &offset).unwrap();
    let (one, read_offset) = read_las_with_offset(&file.0).unwrap();
    let world = one.points[0].coords.cast::<f64>() + read_offset;
    assert!(
        (world - (offset + Vector3::new(0.25, 0.5, 0.75))).norm() < 1e-6,
        "{world:?}"
    );

    for bad in [f32::NAN, f32::INFINITY] {
        let cloud = data(vec![Point3::new(bad, 0.0, 0.0)]);
        assert!(write_las(&file.0, &cloud).is_err());
    }
    let cloud = data(vec![Point3::origin()]);
    assert!(write_las_with_offset(&file.0, &cloud, &Vector3::new(f64::NAN, 0.0, 0.0)).is_err());
}

/// Values between two 16-bit steps go to the nearer one; they were truncated.
#[test]
fn intensities_are_rounded_to_the_nearest_step() {
    let mut cloud = data(vec![Point3::origin(); 2]);
    cloud.intensities = Some(vec![1000.7 / 65535.0, 1000.3 / 65535.0]);
    let file = TempFile::new("las_round");
    write_las(&file.0, &cloud).unwrap();
    let read = read_las(&file.0).unwrap().intensities.unwrap();
    assert_eq!(read, [1001.0 / 65535.0, 1000.0 / 65535.0]);
}

/// 16-bit colour and intensity come back as the same 16-bit value.
#[test]
fn sixteen_bit_attributes_round_trip_exactly() {
    let values: Vec<f32> = (0..=65535u32).map(|v| v as f32 / 65535.0).collect();
    let mut cloud = data(vec![Point3::origin(); values.len()]);
    cloud.colors = Some(values.iter().map(|&v| Point3::new(v, v, v)).collect());
    cloud.intensities = Some(values.clone());
    let file = TempFile::new("las_u16");
    write_las(&file.0, &cloud).unwrap();
    let read = read_las(&file.0).unwrap();
    assert_eq!(read.intensities.unwrap(), values);
    assert!(
        read.colors
            .unwrap()
            .iter()
            .zip(&values)
            .all(|(c, &v)| c.x == v && c.y == v && c.z == v)
    );
}
