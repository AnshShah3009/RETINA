//! `.splat` files: the byte layout against OpenCV 5.1.0, round trips, and
//! files that are cut short or empty.
#![forbid(unsafe_code)]

use cv_io::{Error, Splat, read_splat, write_splat};
use nalgebra::{Matrix3, Point3, Quaternion, UnitQuaternion, Vector3};

/// The two records of `fixtures/opencv_splat.py`.
fn records() -> Vec<u8> {
    let mut bytes = Vec::new();
    for (floats, rest) in [
        (
            [1.5f32, -2.25, 3.0, 0.5, 0.02, 1.25],
            [255u8, 128, 0, 200, 220, 166, 90, 140],
        ),
        (
            [0.0, 1e6, -1e-6, 0.1, 0.2, 0.3],
            [1, 2, 3, 0, 128, 128, 128, 128],
        ),
    ] {
        bytes.extend(floats.iter().flat_map(|f| f.to_le_bytes()));
        bytes.extend(rest);
    }
    bytes
}

fn covariance(s: &Splat) -> Matrix3<f32> {
    let r = UnitQuaternion::try_new(s.rotation, 0.0).unwrap_or_default();
    let m = r.to_rotation_matrix().into_inner() * Matrix3::from_diagonal(&s.scale);
    m * m.transpose()
}

#[test]
fn records_mean_what_opencv_reads() {
    let splats = read_splat(&records()[..]).unwrap();
    assert_eq!(splats.len(), 2);
    assert_eq!(splats[0].position, Point3::new(1.5, -2.25, 3.0));
    assert_eq!(splats[1].position, Point3::new(0.0, 1e6, -1e-6));
    // decodeGaussianSplatsPacked of OpenCV 5.1.0: xx, xy, xz, yy, yz, zz,
    // then red, green, blue and alpha.
    #[rustfmt::skip]
    let expected = [
        [0.56807745, 0.5573377, -0.28686926, 0.73970306, -0.5445408, 0.50511944,
         1.0, 0.5019608, 0.0, 0.78431374],
        [0.010000001, 0.0, 0.0, 0.040000003, 0.0, 0.09,
         0.003921569, 0.007843138, 0.011764706, 0.0],
    ];
    for (splat, row) in splats.iter().zip(expected) {
        let c = covariance(splat);
        let upper = [
            c[(0, 0)],
            c[(0, 1)],
            c[(0, 2)],
            c[(1, 1)],
            c[(1, 2)],
            c[(2, 2)],
        ];
        for (got, want) in upper.iter().zip(&row[..6]) {
            assert!((got - want).abs() < 1e-6, "{upper:?} for {row:?}");
        }
        let colour = [
            splat.color[0],
            splat.color[1],
            splat.color[2],
            splat.opacity,
        ];
        assert_eq!(colour, row[6..]);
    }
}

#[test]
fn reading_and_writing_gives_the_same_bytes() {
    let mut bytes = records();
    // Every byte of a rotation near unit length, as writers round it.
    for i in 0..256u32 {
        let angle = i as f32 * 0.05;
        let axis = Vector3::new(1.0, i as f32 * 0.1 - 9.0, 2.0);
        let q = UnitQuaternion::from_scaled_axis(axis.normalize() * angle);
        let mut record = records()[..24].to_vec();
        record.extend([i as u8, 255 - i as u8, 7, i as u8]);
        for v in [q.w, q.i, q.j, q.k] {
            record.push((v * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8);
        }
        bytes.extend(record);
    }
    let splats = read_splat(&bytes[..]).unwrap();
    assert_eq!(splats.len(), 258);
    let mut written = Vec::new();
    write_splat(&mut written, &splats).unwrap();
    let same = |r: std::ops::Range<usize>| bytes[r.clone()] == written[r];
    assert_eq!(written.len(), bytes.len());
    assert!(same(64..bytes.len()));
    // The other two have no unit quaternion. One is scaled to length 1, the
    // zero one becomes the identity.
    assert!(same(0..28) && same(32..60));
    assert_eq!(written[28..32], [238, 173, 83, 142]);
    assert_eq!(written[60..64], [255, 128, 128, 128]);
}

fn splat() -> Splat {
    Splat {
        position: Point3::new(1.0, 2.0, 3.0),
        scale: Vector3::new(0.1, 0.2, 0.3),
        color: [0.25, 0.5, 0.75],
        opacity: 0.9,
        rotation: Quaternion::new(1.0, 0.0, 0.0, 0.0),
    }
}

#[test]
fn values_are_rounded_clamped_and_rotations_normalised() {
    let mut s = splat();
    s.color = [-1.0, 0.5, 2.0];
    s.opacity = 0.999;
    // Four times (0.5, 0.5, -0.5, 0.5).
    s.rotation = Quaternion::new(2.0, 2.0, -2.0, 2.0);
    let mut bytes = Vec::new();
    write_splat(&mut bytes, &[s]).unwrap();
    assert_eq!(bytes[24..], [0, 128, 255, 255, 192, 192, 64, 192]);
    let back = read_splat(&bytes[..]).unwrap();
    assert_eq!(back[0].rotation, Quaternion::new(0.5, 0.5, -0.5, 0.5));
    assert_eq!(back[0].scale, s.scale);

    for length in [1e-30, 1e30] {
        s.rotation = Quaternion::new(length, length, -length, length);
        let mut extreme = Vec::new();
        write_splat(&mut extreme, &[s]).unwrap();
        assert_eq!(extreme, bytes, "{length}");
    }
}

#[test]
fn files_that_are_empty_or_cut_short_are_errors() {
    let bytes = records();
    for len in [0, 1, 31, 33, 63] {
        let result = read_splat(&bytes[..len]);
        assert!(matches!(result, Err(Error::ParseError(_))), "{len} bytes");
    }
    assert_eq!(read_splat(&bytes[..32]).unwrap().len(), 1);
}

#[test]
fn scenes_that_a_file_cannot_hold_are_errors() {
    let mut out = Vec::new();
    assert!(matches!(
        write_splat(&mut out, &[]),
        Err(Error::InvalidInput(_))
    ));
    let mut bad = vec![splat(); 5];
    bad[0].position.y = f32::NAN;
    bad[1].scale.x = f32::INFINITY;
    bad[2].scale.z = -0.1;
    bad[3].opacity = f32::NAN;
    bad[4].rotation.k = f32::NAN;
    for (i, s) in bad.into_iter().enumerate() {
        let result = write_splat(&mut out, &[splat(), s]);
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{i}");
        assert!(out.is_empty(), "{i}: nothing is written before the check");
    }
}
