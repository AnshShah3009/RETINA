//! Binary PLY in both byte orders, mesh faces, and lossless colours.

use cv_core::{PointCloud, TriangleMesh};
use cv_io::{
    PlyFormat, PlyOptions, read_ply, read_ply_mesh, read_ply_mesh_with_offset,
    read_ply_with_offset, write_ply, write_ply_mesh, write_ply_with,
};
use nalgebra::{Point3, Vector3};

const FORMATS: [PlyFormat; 3] = [
    PlyFormat::Ascii,
    PlyFormat::BinaryLittleEndian,
    PlyFormat::BinaryBigEndian,
];

fn binary(big: bool) -> PlyFormat {
    if big {
        PlyFormat::BinaryBigEndian
    } else {
        PlyFormat::BinaryLittleEndian
    }
}

/// Values that do not survive a detour through decimal text or bytes unless the
/// writer is exact.
fn mesh() -> TriangleMesh {
    TriangleMesh {
        vertices: vec![
            Point3::new(0.1, -0.2, 1e-30),
            Point3::new(1.0 / 3.0, 7.0e8, -0.0),
            Point3::new(1.5, 2.5, 3.5),
            Point3::new(-1.0, 0.0, 1.0),
        ],
        faces: vec![[0, 1, 2], [3, 2, 1]],
        normals: Some(vec![Vector3::new(0.6, 0.0, 0.8); 4]),
        colors: Some(
            [0.0, 0.123_456_79, 0.5, 1.0]
                .iter()
                .map(|&v| Point3::new(v, 1.0 - v, v * v))
                .collect(),
        ),
    }
}

fn assert_same(a: &TriangleMesh, b: &TriangleMesh) {
    assert_eq!(a.vertices, b.vertices);
    assert_eq!(a.faces, b.faces);
    assert_eq!(a.normals, b.normals);
    assert_eq!(a.colors, b.colors);
}

#[test]
fn a_mesh_round_trips_exactly_in_every_format() {
    for format in FORMATS {
        let options = PlyOptions {
            format,
            float_colors: true,
            ..Default::default()
        };
        let mut file = Vec::new();
        write_ply_mesh(&mut file, &mesh(), &options).unwrap();
        assert_same(&read_ply_mesh(&file[..]).unwrap(), &mesh());

        // The same file read as a cloud is the vertices without the faces.
        let cloud = read_ply(&file[..]).unwrap();
        assert_eq!(cloud.points, mesh().vertices);
        assert_eq!(cloud.colors, mesh().colors);
        assert_eq!(cloud.normals, mesh().normals);
    }
}

#[test]
fn byte_colours_are_rounded() {
    let mut cloud = PointCloud::new(vec![Point3::origin()]);
    cloud.colors = Some(vec![Point3::new(0.5, 0.002, 2.0)]);
    for format in FORMATS {
        let mut file = Vec::new();
        write_ply_with(
            &mut file,
            &cloud,
            &PlyOptions {
                format,
                ..Default::default()
            },
        )
        .unwrap();
        let read = read_ply(&file[..]).unwrap();
        assert_eq!(
            read.colors.unwrap(),
            [Point3::new(128.0 / 255.0, 1.0 / 255.0, 1.0)]
        );
    }
}

/// The byte layout, spelled out: a reader and writer that agree on a wrong byte
/// order would pass every round trip.
#[test]
fn the_written_bytes_are_as_specified() {
    let mesh =
        TriangleMesh::with_vertices_and_faces(vec![Point3::new(1.0, -2.0, 0.5)], vec![[0; 3]]);
    for big in [false, true] {
        let mut file = Vec::new();
        let options = PlyOptions {
            format: binary(big),
            ..Default::default()
        };
        write_ply_mesh(&mut file, &mesh, &options).unwrap();
        let order = if big { "big" } else { "little" };
        let mut expected = format!(
            "ply\nformat binary_{order}_endian 1.0\nelement vertex 1\nproperty float x\n\
             property float y\nproperty float z\nelement face 1\n\
             property list uchar int vertex_indices\nend_header\n"
        )
        .into_bytes();
        if big {
            expected.extend([0x3f, 0x80, 0, 0, 0xc0, 0, 0, 0, 0x3f, 0, 0, 0]);
        } else {
            expected.extend([0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0, 0, 0, 0, 0x3f]);
        }
        expected.push(3);
        expected.extend([0; 12]);
        assert_eq!(file, expected);
    }
}

/// Written by Open3D 0.20: `double` coordinates and normals, `uchar` colours,
/// `uint` indices.
#[test]
fn an_open3d_mesh_reads() {
    let file = include_bytes!("fixtures/open3d_mesh_binary.ply");
    let mesh = read_ply_mesh(&file[..]).unwrap();
    assert_eq!(
        mesh.vertices,
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.5],
            [0.0, 1.0, -0.25]
        ]
        .map(Point3::from)
    );
    assert_eq!(mesh.faces, [[0, 1, 2], [0, 2, 3]]);
    assert_eq!(
        mesh.normals.unwrap(),
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0]
        ]
        .map(Vector3::from)
    );
    let bytes = [[255, 0, 0], [0, 128, 0], [0, 0, 255], [26, 51, 77]];
    assert_eq!(
        mesh.colors.unwrap(),
        bytes.map(|c| Point3::from(c.map(|v| v as f32 / 255.0)))
    );
}

/// Every scalar type in a file with unknown properties, an unknown element
/// between the known ones, and faces declared before the vertices.
#[test]
fn unknown_properties_and_elements_are_skipped() {
    let header = |format: &str| {
        format!(
            "ply\nformat {format} 1.0\ncomment element vertex 99\nobj_info x\n\
             element face 2\nproperty uchar flags\nproperty list ushort short vertex_index\n\
             property list uchar float texcoord\n\
             element edge 1\nproperty list int double weights\nproperty char c\n\
             element vertex 4\nproperty int8 a\nproperty double x\nproperty uint32 extra\n\
             property float32 y\nproperty int16 z\nproperty ushort red\nproperty ushort green\n\
             property ushort blue\nend_header\n"
        )
    };
    let vertices: [[i32; 3]; 4] = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]];

    let mut ascii = header("ascii");
    ascii += "9 3 0 1 2 1 0.5\n9 4 0 1 2 3 0\n2 0.5 0.25 -1\n";
    for [x, y, z] in vertices {
        ascii += &format!("-7 {x} 70000 {y} {z} 65535 0 257\n");
    }

    let body = |big: bool| {
        let mut out = Vec::new();
        macro_rules! put {
            ($($v:expr),*) => {
                $(out.extend(if big { $v.to_be_bytes().to_vec() } else { $v.to_le_bytes().to_vec() });)*
            };
        }
        put!(9u8, 3u16, 0i16, 1i16, 2i16, 1u8, 0.5f32);
        put!(9u8, 4u16, 0i16, 1i16, 2i16, 3i16, 0u8);
        put!(2i32, 0.5f64, 0.25f64, -1i8);
        for [x, y, z] in vertices {
            put!(
                -7i8, x as f64, 70000u32, y as f32, z as i16, 65535u16, 0u16, 257u16
            );
        }
        out
    };
    let little = [header("binary_little_endian").into_bytes(), body(false)].concat();
    let big = [header("binary_big_endian").into_bytes(), body(true)].concat();

    for file in [ascii.as_bytes(), &little, &big] {
        let mesh = read_ply_mesh(file).unwrap();
        assert_eq!(
            mesh.vertices,
            vertices.map(|v| Point3::from(v.map(|c| c as f32)))
        );
        assert_eq!(mesh.faces.len(), 3, "a triangle and a split quad");
        assert_eq!(mesh.faces[0], [0, 1, 2]);
        let area: f32 = mesh.faces[1..]
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|i| mesh.vertices[i]);
                (b - a).cross(&(c - a)).z / 2.0
            })
            .sum();
        assert_eq!(area, 16.0, "the quad keeps its area and winding");
        // A 16-bit channel spans 0..=65535.
        assert_eq!(
            mesh.colors.unwrap()[0],
            Point3::new(1.0, 0.0, 257.0 / 65535.0)
        );
    }
}

/// PCL packs `R << 16 | G << 8 | B` into one property. Declared as an integer,
/// its value is the pack; declared as a float, its bits are. The integer form
/// was parsed as a float and its bits taken, giving an unrelated colour.
#[test]
fn packed_colours_follow_the_declared_type() {
    let red_ish = 0x00c8_6432u32;
    let expected = Point3::new(200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0);
    let header = |format: &str, ty: &str| {
        format!(
            "ply\nformat {format} 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
             property float z\nproperty {ty} rgb\nend_header\n"
        )
    };
    let xyz = [0u8; 12];
    let as_uint = header("ascii", "uint") + &format!("0 0 0 {red_ish}\n");
    let as_float = header("ascii", "float") + &format!("0 0 0 {}\n", f32::from_bits(red_ish));
    let le = "binary_little_endian";
    let bin_uint = [header(le, "uint").as_bytes(), &xyz, &red_ish.to_le_bytes()].concat();
    let bin_float = [header(le, "float").as_bytes(), &xyz, &red_ish.to_le_bytes()].concat();
    // Bits of a NaN: text loses them, binary must not.
    let nan = 0x7fff_4020u32;
    let bin_nan = [header(le, "float").as_bytes(), &xyz, &nan.to_le_bytes()].concat();

    for file in [
        as_uint.as_bytes(),
        as_float.as_bytes(),
        &bin_uint,
        &bin_float,
    ] {
        assert_eq!(read_ply(file).unwrap().colors.unwrap(), [expected]);
    }
    let c = read_ply(&bin_nan[..]).unwrap().colors.unwrap()[0];
    assert_eq!(c, Point3::new(1.0, 64.0 / 255.0, 32.0 / 255.0));
}

#[test]
fn map_coordinates_round_trip_through_an_offset() {
    let utm = Vector3::new(500_000.25, 5_000_000.5, 420.0);
    for format in FORMATS {
        let mut file = Vec::new();
        let options = PlyOptions {
            format,
            offset: Some(utm),
            ..Default::default()
        };
        let mut local = mesh();
        local.vertices[1] = Point3::new(0.013, -0.017, 0.5);
        write_ply_mesh(&mut file, &local, &options).unwrap();

        let (cloud, cloud_offset) = read_ply_with_offset(&file[..]).unwrap();
        let (mesh, offset) = read_ply_mesh_with_offset(&file[..]).unwrap();
        assert_eq!((&cloud.points, cloud_offset), (&mesh.vertices, offset));
        for (p, q) in mesh.vertices.iter().zip(&local.vertices) {
            let world = p.coords.cast::<f64>() + offset;
            assert!((world - (q.coords.cast::<f64>() + utm)).norm() < 1e-6);
        }
    }
}

#[test]
fn small_and_partial_clouds() {
    for format in FORMATS {
        let options = PlyOptions {
            format,
            ..Default::default()
        };
        for n in [0, 1, 5000] {
            let cloud = PointCloud::new((0..n).map(|i| Point3::new(i as f32, 0.5, -1.0)).collect());
            let mut file = Vec::new();
            write_ply_with(&mut file, &cloud, &options).unwrap();
            assert_eq!(read_ply(&file[..]).unwrap().points, cloud.points);
            assert!(read_ply_mesh(&file[..]).unwrap().faces.is_empty());
        }
        // An attribute that does not cover the cloud used to panic mid-write.
        let mut cloud = PointCloud::new(vec![Point3::origin(); 3]);
        cloud.normals = Some(vec![Vector3::z(); 2]);
        cloud.colors = Some(vec![]);
        let mut file = Vec::new();
        write_ply_with(&mut file, &cloud, &options).unwrap();
        let read = read_ply(&file[..]).unwrap();
        assert!(read.normals.is_none() && read.colors.is_none());
        write_ply(&mut Vec::new(), &cloud).unwrap();
    }
}

/// A file cut anywhere is an error, never a panic or a shorter mesh.
#[test]
fn every_truncation_is_an_error() {
    for format in FORMATS {
        let mut file = Vec::new();
        write_ply_mesh(
            &mut file,
            &mesh(),
            &PlyOptions {
                format,
                ..Default::default()
            },
        )
        .unwrap();
        // In text, the last newline and digits of the last index are redundant
        // or leave a shorter valid number.
        let end = if format == PlyFormat::Ascii {
            file.len() - 2
        } else {
            file.len()
        };
        for cut in 0..end {
            assert!(
                read_ply_mesh(&file[..cut]).is_err(),
                "{format:?} cut at {cut}"
            );
        }
    }
}

#[test]
fn hostile_headers_and_bodies_are_errors() {
    let vertices = "property float x\nproperty float y\nproperty float z\n";
    let read = |header: String, body: &[u8]| {
        let file = [
            b"ply\nformat binary_little_endian 1.0\n",
            header.as_bytes(),
            body,
        ]
        .concat();
        (
            read_ply(&file[..]).map(drop),
            read_ply_mesh(&file[..]).map(drop),
        )
    };
    let huge = usize::MAX;
    // Counts far beyond the data, for vertices, a skipped element and a list.
    let (cloud, mesh) = read(
        format!("element vertex {huge}\n{vertices}end_header\n"),
        &[0; 64],
    );
    assert!(cloud.is_err() && mesh.is_err());
    let (cloud, _) = read(
        format!("element junk {huge}\nproperty double d\nelement vertex 1\n{vertices}end_header\n"),
        &[0; 64],
    );
    assert!(cloud.is_err());
    let faces = |list: &str| {
        format!(
            "element vertex 1\n{vertices}element face 1\nproperty {list} vertex_indices\nend_header\n"
        )
    };
    let body = |tail: &[u8]| [&[0u8; 12][..], tail].concat();
    let (cloud, mesh) = read(faces("list uint int"), &body(&u32::MAX.to_le_bytes()));
    assert!(cloud.is_ok() && mesh.is_err(), "list length");
    // An index past the vertices, a negative one, and a face of two corners.
    for tail in [&[3u8, 0, 0, 1][..], &[3, 0, 0, 0xff], &[2, 0, 0], &[0]] {
        assert!(
            read(faces("list uchar char"), &body(tail)).1.is_err(),
            "{tail:?}"
        );
    }
    assert!(
        read(faces("list uchar char"), &body(&[3, 0, 0, 0]))
            .1
            .is_ok()
    );
    // A negative list length, a float list length, and an unknown type.
    assert!(read(faces("list char char"), &body(&[0xff])).1.is_err());
    assert!(
        read(faces("list float char"), &body(&1.0f32.to_le_bytes()))
            .1
            .is_err()
    );
    assert!(read(faces("list uchar quad"), &body(&[0])).1.is_err());
    // A NaN coordinate, as in text.
    let nan = [f32::NAN.to_le_bytes(), [0; 4], [0; 4]].concat();
    assert!(
        read(format!("element vertex 1\n{vertices}end_header\n"), &nan)
            .0
            .is_err()
    );

    // Faces that point past the vertices cannot be written either.
    let bad = TriangleMesh::with_vertices_and_faces(vec![Point3::origin()], vec![[0, 0, 1]]);
    assert!(write_ply_mesh(&mut Vec::new(), &bad, &PlyOptions::default()).is_err());
}

/// Reading stops at the end of the PLY data, so a stream can hold more.
#[test]
fn nothing_past_the_last_element_is_consumed() {
    for format in [PlyFormat::BinaryLittleEndian, PlyFormat::Ascii] {
        let mut stream = Vec::new();
        write_ply_mesh(
            &mut stream,
            &mesh(),
            &PlyOptions {
                format,
                ..Default::default()
            },
        )
        .unwrap();
        stream.extend(b"tail");
        let mut reader = &stream[..];
        read_ply_mesh(&mut reader).unwrap();
        assert_eq!(reader, b"tail");
    }
}

/// Read and write times for a mesh of 1M vertices and 2M faces. Set
/// `PLY_TIMING_DIR` to keep the files, to time another reader on them.
/// `cargo test -p cv-io --test ply_binary -- --ignored --nocapture`
#[test]
#[ignore = "timing, not a check"]
fn time_large_meshes() {
    let side = 1000usize;
    let vertex = |i: usize| ((i % side) as f32, (i / side) as f32);
    let vertices: Vec<_> = (0..side * side)
        .map(|i| {
            let (x, y) = vertex(i);
            Point3::new(x * 0.01, y * 0.01, (x * 0.1).sin() * (y * 0.1).cos())
        })
        .collect();
    let mut mesh = TriangleMesh::with_vertices_and_faces(vertices, vec![]);
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let i = y * side + x;
            mesh.faces.push([i, i + 1, i + side]);
            mesh.faces.push([i + 1, i + side + 1, i + side]);
        }
    }
    mesh.normals = Some(vec![Vector3::z(); side * side]);
    mesh.colors = Some(vec![Point3::new(0.2, 0.4, 0.6); side * side]);

    let median = |mut f: Box<dyn FnMut() + '_>| {
        let mut times: Vec<f64> = (0..7)
            .map(|_| {
                let start = std::time::Instant::now();
                f();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[3]
    };
    let dir = std::env::var_os("PLY_TIMING_DIR").map(std::path::PathBuf::from);
    let keep = dir.is_some();
    let dir = dir.unwrap_or_else(std::env::temp_dir);
    for format in FORMATS {
        let path = dir.join(format!(
            "retina_timing_{}_{format:?}.ply",
            std::process::id()
        ));
        let options = PlyOptions {
            format,
            ..Default::default()
        };
        let write = median(Box::new(|| {
            write_ply_mesh(&mut std::fs::File::create(&path).unwrap(), &mesh, &options).unwrap()
        }));
        let read = median(Box::new(|| {
            let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
            assert_eq!(read_ply_mesh(file).unwrap().faces.len(), mesh.faces.len());
        }));
        println!("{format:?}: write {write:.0} ms, read {read:.0} ms");
        if !keep {
            let _ = std::fs::remove_file(&path);
        }
    }
}
