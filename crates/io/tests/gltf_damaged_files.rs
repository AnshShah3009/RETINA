//! glTF files whose accessors do not fit their data, and files whose textures
//! cannot be read. `read_gltf` returns geometry only, so a texture must not
//! matter; a damaged accessor must be an error and never made-up geometry.
//!
//! Open3D 0.20 reads the undamaged file and the ones with a missing or an
//! unknown texture as six vertices with the faces [[0, 1, 2], [0, 2, 3]].
#![cfg(feature = "gltf")]

use cv_io::{GltfMesh, read_gltf, write_glb};
use nalgebra::Point3;
use std::path::PathBuf;

const POSITIONS: [[f32; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
];
const INDICES: [u32; 6] = [0, 1, 2, 0, 2, 3];
const FACES: [[usize; 3]; 2] = [[0, 1, 2], [0, 2, 3]];

/// The positions, then the indices, then room for other data.
fn buffer() -> Vec<u8> {
    let mut data: Vec<u8> = POSITIONS
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    data.extend(INDICES.iter().flat_map(|i| i.to_le_bytes()));
    data.extend([0; 104]);
    data
}

const SCENE: &str = r#""asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
 "nodes": [{"mesh": 0}]"#;
const PRIMITIVE: &str = r#"{"attributes": {"POSITION": 0}, "indices": 1}"#;
const POSITION: &str = r#"{"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3",
 "min": [0, 0, 0], "max": [1, 1, 1]}"#;
const INDEX: &str = r#"{"bufferView": 1, "componentType": 5125, "count": 6, "type": "SCALAR"}"#;
const VIEWS: &str = r#"{"buffer": 0, "byteLength": 72},
 {"buffer": 0, "byteOffset": 72, "byteLength": 24}"#;

fn document() -> String {
    format!(
        r#"{{{SCENE}, "meshes": [{{"primitives": [{PRIMITIVE}]}}],
 "accessors": [{POSITION}, {INDEX}], "bufferViews": [{VIEWS}],
 "buffers": [{{"byteLength": 200, "uri": "data.bin"}}]}}"#
    )
}

/// The document above with one part replaced by another.
fn changed(from: &str, to: &str) -> String {
    let text = document();
    assert_eq!(text.matches(from).count(), 1, "{from}");
    text.replace(from, to)
}

fn folder(name: &str) -> PathBuf {
    let name = format!("cv_io_gltf_{}_{name}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read(name: &str, text: &str) -> cv_io::Result<Vec<GltfMesh>> {
    let dir = folder(name);
    std::fs::write(dir.join("data.bin"), buffer()).unwrap();
    std::fs::write(dir.join("model.gltf"), text).unwrap();
    let result = read_gltf(dir.join("model.gltf"));
    std::fs::remove_dir_all(&dir).unwrap();
    result
}

fn assert_good(name: &str, text: &str) -> GltfMesh {
    let mut meshes = read(name, text).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(meshes.len(), 1, "{name}");
    assert_eq!(meshes[0].vertices, POSITIONS.map(Point3::from), "{name}");
    assert_eq!(meshes[0].faces, FACES, "{name}");
    meshes.remove(0)
}

#[test]
fn the_undamaged_file_is_read() {
    assert_good("good", &document());
}

#[test]
fn textures_are_not_needed() {
    let with_image = |image: &str| {
        changed(
            r#""buffers""#,
            &format!(
                r#""images": [{image}], "textures": [{{"source": 0}}],
 "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}}], "buffers""#
            ),
        )
    };
    assert_good("missing", &with_image(r#"{"uri": "nowhere.png"}"#));
    assert_good(
        "webp",
        &with_image(r#"{"uri": "data:image/webp;base64,UklGRg=="}"#),
    );
    // The image is said to lie far behind the end of the buffer.
    let view = with_image(r#"{"bufferView": 2, "mimeType": "image/png"}"#).replace(
        VIEWS,
        &format!(r#"{VIEWS}, {{"buffer": 0, "byteLength": 1000000}}"#),
    );
    assert_good("view", &view);
}

/// A file may state that it cannot be shown without a texture or material
/// extension. Its geometry is still plain glTF, unlike that of compressed or
/// quantised meshes.
#[test]
fn required_extensions_matter_only_for_the_geometry() {
    let with = |extension: &str| {
        let texture = format!(r#"{{"extensions": {{"{extension}": {{"source": 0}}}}}}"#);
        changed(
            r#""buffers""#,
            &format!(
                r#""images": [{{"uri": "nowhere.ktx2"}}], "textures": [{texture}],
 "extensionsUsed": ["{extension}"], "extensionsRequired": ["{extension}"], "buffers""#
            ),
        )
    };
    for name in [
        "KHR_texture_basisu",
        "EXT_texture_webp",
        "KHR_materials_unlit",
    ] {
        assert_good(name, &with(name));
    }
    for name in ["KHR_draco_mesh_compression", "KHR_mesh_quantization"] {
        assert!(read(name, &with(name)).is_err(), "{name}");
    }
}

/// Each file used to give wrong or missing geometry, or a panic.
#[test]
fn accessors_that_do_not_fit_their_data_are_errors() {
    let view = |i: usize, new: &str| changed(VIEWS.split(",\n ").nth(i).unwrap(), new);
    let cases = [
        // Was read as a mesh without indices: faces [0, 1, 2] and [3, 4, 5].
        (
            "short_indices",
            view(1, r#"{"buffer": 0, "byteOffset": 72, "byteLength": 20}"#),
        ),
        // Was skipped, and the result was an empty list.
        (
            "short_positions",
            view(0, r#"{"buffer": 0, "byteLength": 60}"#),
        ),
        (
            "stride",
            view(0, r#"{"buffer": 0, "byteLength": 72, "byteStride": 4}"#),
        ),
        (
            "behind_the_buffer",
            view(1, r#"{"buffer": 0, "byteOffset": 1000, "byteLength": 24}"#),
        ),
        (
            "overflow",
            view(
                0,
                r#"{"buffer": 0, "byteOffset": 18446744073709551600, "byteLength": 72}"#,
            ),
        ),
        (
            "float_indices",
            changed(INDEX, &INDEX.replace("5125", "5126")),
        ),
        (
            "signed_indices",
            changed(INDEX, &INDEX.replace("5125", "5122")),
        ),
        (
            "vector_indices",
            changed(INDEX, &INDEX.replace("SCALAR", "VEC2")),
        ),
        (
            "byte_positions",
            changed(POSITION, &POSITION.replace("5126", "5121")),
        ),
        (
            "flat_positions",
            changed(POSITION, &POSITION.replace("VEC3", "VEC2")),
        ),
        (
            "offset",
            changed(
                POSITION,
                &POSITION.replace(r#""count""#, r#""byteOffset": 4, "count""#),
            ),
        ),
        (
            "count",
            changed(
                INDEX,
                &INDEX.replace(r#""count": 6"#, r#""count": 4611686018427387905"#),
            ),
        ),
    ];
    // `accessor_index` made the validation of the `gltf` crate itself panic.
    let missing = PRIMITIVE.replace(r#""POSITION": 0"#, r#""POSITION": 7"#);
    let cases = cases
        .into_iter()
        .chain([("accessor_index", changed(PRIMITIVE, &missing))]);
    for (name, text) in cases {
        assert!(read(name, &text).is_err(), "{name}");
    }
}

/// Normals and texture coordinates belong to the vertices one by one.
#[test]
fn attributes_must_cover_every_vertex() {
    let with = |attribute: &str, accessor: &str| {
        changed(
            PRIMITIVE,
            &PRIMITIVE.replace(
                "{\"POSITION\": 0}",
                &format!("{{\"POSITION\": 0, {attribute}: 2}}"),
            ),
        )
        .replace(INDEX, &format!("{INDEX}, {accessor}"))
    };
    let normals = r#"{"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3"}"#;
    let mesh = assert_good("normals", &with(r#""NORMAL""#, normals));
    assert_eq!(mesh.normals.unwrap().len(), 6);
    let short = normals.replace(r#""count": 6"#, r#""count": 3"#);
    assert!(read("short_normals", &with(r#""NORMAL""#, &short)).is_err());

    let uv = r#"{"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC2"}"#;
    let mesh = assert_good("uv", &with(r#""TEXCOORD_0""#, uv));
    assert_eq!(mesh.tex_coords.unwrap().len(), 6);
    let short = uv.replace(r#""count": 6"#, r#""count": 5"#);
    assert!(read("short_uv", &with(r#""TEXCOORD_0""#, &short)).is_err());
    let signed = uv.replace("5126", "5122");
    assert!(read("signed_uv", &with(r#""TEXCOORD_0""#, &signed)).is_err());
}

/// A sparse accessor replaces single values; without a buffer view the others
/// are zero, and its count is then not limited by any data.
#[test]
fn sparse_accessors_are_checked() {
    let sparse = |count: u64, view: &str, entries: usize, offset: usize| {
        changed(
            POSITION,
            &format!(
                r#"{{{view} "componentType": 5126, "count": {count}, "type": "VEC3",
 "min": [0, 0, 0], "max": [1, 1, 1], "sparse": {{"count": {entries},
 "indices": {{"bufferView": 1, "byteOffset": {offset}, "componentType": 5125}},
 "values": {{"bufferView": 0, "byteOffset": 12}}}}}}"#
            ),
        )
    };
    let base = r#""bufferView": 0,"#;
    // Entries 1 and 2 (the second and third index) get positions 1 and 2.
    assert_good("sparse", &sparse(6, base, 2, 4));
    let zeros = read("sparse_zeros", &sparse(6, "", 2, 4)).unwrap();
    let mut expected = [Point3::origin(); 6];
    expected[1] = POSITIONS[1].into();
    expected[2] = POSITIONS[2].into();
    assert_eq!(zeros[0].vertices, expected);

    // Four billion zero vertices would take 48 GB. The count here is one that
    // an unprotected reader survives.
    assert!(read("sparse_huge", &sparse(20_000_000, "", 2, 4)).is_err());
    assert!(read("sparse_none", &sparse(6, base, 0, 0)).is_err());
    assert!(read("sparse_too_many", &sparse(6, base, 7, 0)).is_err());
    assert!(read("sparse_short_view", &sparse(6, base, 6, 4)).is_err());
    // Indices 2, 0: they must increase, or later ones are never applied.
    assert!(read("sparse_order", &sparse(6, base, 2, 8)).is_err());
    // Index 2 in an accessor of two values.
    assert!(read("sparse_range", &sparse(2, base, 1, 8)).is_err());
}

#[test]
fn damaged_containers_and_buffer_links_are_errors() {
    // A percent sequence that is not UTF-8 used to panic.
    assert!(read("uri", &changed("data.bin", "%FF.bin")).is_err());
    // A device never ends.
    #[cfg(unix)]
    for uri in [
        "/dev/zero",
        "%2Fdev%2Fzero",
        "file:///dev/zero",
        "file:/dev/zero",
    ] {
        assert!(read("device", &changed("data.bin", uri)).is_err(), "{uri}");
    }

    let dir = folder("glb");
    let path = dir.join("model.glb");
    write_glb(&path, &POSITIONS.map(Point3::from), &FACES, None).unwrap();
    let good = std::fs::read(&path).unwrap();
    for length in [0u32, 11, 12, 19, good.len() as u32 + 1, u32::MAX] {
        let mut bad = good.clone();
        bad[8..12].copy_from_slice(&length.to_le_bytes());
        std::fs::write(&path, bad).unwrap();
        assert!(read_gltf(&path).is_err(), "length {length}");
    }
    // Bytes behind the stated length are not part of the container.
    let mut longer = good;
    longer.extend([1, 2, 3]);
    std::fs::write(&path, longer).unwrap();
    assert_eq!(read_gltf(&path).unwrap()[0].faces, FACES);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// JSON has no NaN, so no reader would accept the file.
#[test]
fn write_glb_refuses_coordinates_that_are_not_finite() {
    let dir = folder("nan");
    for (i, bad) in [f32::NAN, f32::INFINITY].into_iter().enumerate() {
        let path = dir.join(format!("{i}.glb"));
        let mut vertices = POSITIONS.map(Point3::from);
        vertices[i].y = bad;
        assert!(write_glb(&path, &vertices, &FACES, None).is_err());
        assert!(!path.exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
