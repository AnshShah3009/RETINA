"""cv_native.io: files written by hand, round trips, and the same files in Open3D."""

import base64
import json
import os
import struct

import numpy as np
import pytest
from cv_native import geometry, io, sfm

RNG = np.random.default_rng(4)
POINTS = RNG.normal(size=(50, 3)).astype(np.float32)
NORMALS = POINTS / np.linalg.norm(POINTS, axis=1, keepdims=True)
# colors that 8 bits hold exactly
COLORS = (RNG.integers(0, 256, (50, 3)) / 255).astype(np.float32)
CLOUD = geometry.PointCloud(POINTS, NORMALS, COLORS)
# a tetrahedron
VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
MESH = geometry.TriangleMesh(VERTICES, FACES, colors=COLORS[:4])
MESH.compute_vertex_normals()


# ── Point clouds ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name, options",
    [
        ("a.ply", {}),
        ("a.PLY", {"ascii": True}),
        ("a.pcd", {}),
        ("a.pcd", {"ascii": True}),
        ("a.pcd", {"compressed": True}),
    ],
)
def test_clouds_come_back_as_they_were(tmp_path, name, options):
    path = tmp_path / name
    assert io.write_point_cloud(path, CLOUD, **options) is None
    for path in (path, str(path)):
        cloud = io.read_point_cloud(path)
        assert np.array_equal(cloud.points, POINTS)
        assert np.array_equal(cloud.normals, NORMALS)
        assert np.allclose(cloud.colors, COLORS, atol=1e-7)


def test_obj_and_las_clouds(tmp_path):
    io.write_point_cloud(tmp_path / "a.obj", CLOUD)
    cloud = io.read_point_cloud(tmp_path / "a.obj")
    assert np.array_equal(cloud.points, POINTS) and cloud.colors is None
    for name in ("a.las", "a.laz"):
        io.write_point_cloud(tmp_path / name, CLOUD)
        cloud = io.read_point_cloud(tmp_path / name)
        assert np.abs(cloud.points - POINTS).max() < 1e-5  # stored as multiples of a step
        assert np.allclose(cloud.colors, COLORS, atol=1e-5)
    assert (tmp_path / "a.laz").read_bytes()[:4] == b"LASF"


def test_plain_arrays_and_empty_clouds(tmp_path):
    io.write_point_cloud(tmp_path / "a.ply", POINTS[::2])
    cloud = io.read_point_cloud(tmp_path / "a.ply")
    assert np.array_equal(cloud.points, POINTS[::2])
    assert cloud.normals is None and cloud.colors is None
    for name in ("a.ply", "a.pcd", "a.las"):
        io.write_point_cloud(tmp_path / name, POINTS[:0])
        assert io.read_point_cloud(tmp_path / name).points.shape == (0, 3)


@pytest.mark.parametrize("name", ["a.ply", "a.las", "a.laz"])
def test_map_coordinates_keep_their_digits(tmp_path, name):
    utm = np.array([500_000.0, 5_000_000.0, 420.0])
    io.write_point_cloud(tmp_path / name, POINTS, offset=utm)
    cloud, offset = io.read_point_cloud_with_offset(tmp_path / name)
    assert offset.dtype == np.float64 and np.array_equal(offset, np.round(offset))
    assert np.abs(cloud.points + offset - (POINTS + utm)).max() < 2e-6
    plain = io.read_point_cloud(tmp_path / name)
    assert np.abs(plain.points - (POINTS + utm)).max() > 0.01  # why there is an offset


def test_offsets_of_text_files(tmp_path):
    (tmp_path / "a.pcd").write_text(
        "VERSION 0.7\nFIELDS x y z\nSIZE 8 8 8\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\n"
        "POINTS 2\nDATA ascii\n500000 5000000 420\n500000 5000000.02 420\n"
    )
    (tmp_path / "a.obj").write_text("v 500000 5000000 420\nv 500000 5000000.02 420\n")
    for name in ("a.pcd", "a.obj"):
        cloud, offset = io.read_point_cloud_with_offset(tmp_path / name)
        assert offset.tolist() == [500_000, 5_000_000, 420]
        assert np.allclose(cloud.points, [[0, 0, 0], [0, 0.02, 0]], atol=1e-7)


# ── Meshes ───────────────────────────────────────────────────────────────────


def corners(mesh):
    """The triangles as coordinates, whichever way the vertices are shared."""
    return mesh.vertices[mesh.faces]


@pytest.mark.parametrize(
    "name, options",
    [
        ("a.ply", {}),
        ("a.ply", {"ascii": True}),
        ("a.obj", {}),
        ("a.stl", {}),
        ("a.stl", {"ascii": True}),
        ("a.glb", {}),
    ],
)
def test_meshes_come_back_as_they_were(tmp_path, name, options):
    io.write_triangle_mesh(tmp_path / name, MESH, **options)
    mesh = io.read_triangle_mesh(tmp_path / name)
    assert np.array_equal(corners(mesh), VERTICES[FACES])
    if name.endswith((".ply", ".glb")):
        assert np.array_equal(mesh.faces, FACES)
        assert np.allclose(mesh.normals, MESH.normals, atol=1e-7)
    if name.endswith(".ply"):
        assert np.allclose(mesh.colors, MESH.colors, atol=1e-7)


def test_mesh_offsets(tmp_path):
    utm = (500_000, 5_000_000, 420)
    io.write_triangle_mesh(tmp_path / "a.ply", MESH, offset=utm)
    mesh, offset = io.read_triangle_mesh_with_offset(tmp_path / "a.ply")
    assert offset.tolist() == list(utm)
    assert np.array_equal(corners(mesh), VERTICES[FACES])


def gltf(tmp_path, with_normals):
    """A triangle that two nodes place in the scene. `with_normals` is for each of them."""
    triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "<f4")
    up = np.array([[0, 0, 1]] * 3, "<f4")
    data = triangle.tobytes() + up.tobytes()
    vec3 = {"componentType": 5126, "count": 3, "type": "VEC3"}
    primitive = [{"POSITION": 0, "NORMAL": 1} if n else {"POSITION": 0} for n in with_normals]
    scene = {
        "asset": {"version": "2.0"},
        "buffers": [
            {
                "byteLength": len(data),
                "uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode(),
            }
        ],
        "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 36}],
        "accessors": [
            {"bufferView": 0, "min": [0, 0, 0], "max": [1, 1, 0], **vec3},
            {"bufferView": 1, **vec3},
        ],
        "meshes": [{"primitives": [{"attributes": p}]} for p in primitive],
        "nodes": [{"mesh": 0}, {"mesh": 1, "translation": [0, 0, 5]}],
        "scenes": [{"nodes": [0, 1]}],
    }
    path = tmp_path / "scene.gltf"
    path.write_text(json.dumps(scene))
    return io.read_triangle_mesh(path)


def test_the_parts_of_a_scene_are_joined(tmp_path):
    mesh = gltf(tmp_path, [True, True])
    assert mesh.faces.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert mesh.vertices[:, 2].tolist() == [0, 0, 0, 5, 5, 5]
    assert np.array_equal(mesh.normals, [[0, 0, 1]] * 6)
    assert gltf(tmp_path, [True, False]).normals is None  # half of them would be of no use


# ── The same files in Open3D ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name, options",
    [
        ("a.ply", {}),
        ("a.ply", {"ascii": True}),
        ("a.pcd", {}),
        ("a.pcd", {"ascii": True}),
        ("a.pcd", {"compressed": True}),
    ],
)
def test_open3d_reads_and_writes_the_same_clouds(tmp_path, name, options):
    o3d = pytest.importorskip("open3d")
    path = tmp_path / name
    io.write_point_cloud(path, CLOUD, **options)
    theirs = o3d.io.read_point_cloud(path)
    assert np.allclose(theirs.points, POINTS, atol=1e-6)
    assert np.allclose(theirs.normals, NORMALS, atol=1e-6)
    assert np.allclose(theirs.colors, COLORS, atol=1e-6)

    written = tmp_path / f"o3d-{name}"
    ascii, compressed = options.get("ascii", False), options.get("compressed", False)
    assert o3d.io.write_point_cloud(written, theirs, write_ascii=ascii, compressed=compressed)
    ours = io.read_point_cloud(written)
    assert np.allclose(ours.points, POINTS, atol=1e-6)
    assert np.allclose(ours.normals, NORMALS, atol=1e-6)
    assert np.allclose(ours.colors, COLORS, atol=1e-6)


@pytest.mark.parametrize("name", ["a.ply", "a.obj", "a.stl", "a.glb"])
def test_open3d_reads_and_writes_the_same_meshes(tmp_path, name):
    o3d = pytest.importorskip("open3d")
    io.write_triangle_mesh(tmp_path / name, MESH)
    theirs = o3d.io.read_triangle_mesh(tmp_path / name)

    def triangles(vertices, faces):
        return sorted(np.asarray(vertices)[np.asarray(faces)].round(5).tolist())

    expected = triangles(VERTICES, FACES)
    assert triangles(theirs.vertices, theirs.triangles) == expected
    theirs.compute_vertex_normals()  # Open3D refuses to write an STL without
    assert o3d.io.write_triangle_mesh(tmp_path / f"o3d-{name}", theirs)
    ours = io.read_triangle_mesh(tmp_path / f"o3d-{name}")
    assert triangles(ours.vertices, ours.faces) == expected


# ── LAS ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["a.las", "a.laz"])
def test_las_attributes(tmp_path, name):
    n = len(POINTS)
    attributes = {
        "intensities": (np.arange(n) / n).astype(np.float32),
        "classifications": np.arange(n, dtype=np.uint8) % 12,
        "return_numbers": np.arange(n, dtype=np.uint8) % 3 + 1,
        "number_of_returns": np.full(n, 3, np.uint8),
        "gps_times": 1e8 + np.arange(n) / 1024,
    }
    io.write_las(tmp_path / name, CLOUD, offset=(500_000, 5_000_000, 420), **attributes)
    scan = io.read_las(tmp_path / name)
    assert len(scan) == n
    world = POINTS + np.array([500_000, 5_000_000, 420])
    assert np.abs(scan.points + scan.offset - world).max() < 1e-5
    assert np.allclose(scan.colors, COLORS, atol=1e-5)
    assert np.allclose(scan.intensities, attributes["intensities"], atol=1e-5)
    for exact in ("classifications", "return_numbers", "number_of_returns", "gps_times"):
        got = getattr(scan, exact)
        assert got.dtype == attributes[exact].dtype and np.array_equal(got, attributes[exact])
    cloud = scan.to_point_cloud()
    assert np.array_equal(cloud.points, scan.points)
    assert np.array_equal(cloud.colors, scan.colors)


def test_las_errors(tmp_path):
    path = tmp_path / "a.las"
    ones = np.ones(50, np.uint8)
    for name, bad, message in [
        ("classifications", 12 * ones, "cannot hold 12"),
        ("return_numbers", 8 * ones, "cannot hold 8"),
        ("classifications", ones[:3], "expected 50 rows"),
        ("intensities", np.full(50, 1.5, np.float32), "cannot hold 1.5"),
        ("gps_times", np.full(50, np.nan), "cannot hold NaN"),
    ]:
        with pytest.raises(ValueError, match=f"{name}: .*{message}"):
            io.write_las(path, POINTS, **{name: bad})
    with pytest.raises(ValueError, match="path: expected a file name that ends in .las, .laz"):
        io.read_las(tmp_path / "a.ply")
    assert not path.exists()


# ── Gaussian splats ──────────────────────────────────────────────────────────


def make_splats(n=20, k=15):
    rng = np.random.default_rng(2)

    def random(*shape):
        return rng.random(shape).astype(np.float32)

    turns = random(n, 4) - 0.5
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)
    sh = random(n, k, 3) - 0.5 if k else None
    return io.Splats(random(n, 3), random(n, 3) / 10, turns, 0.8 * random(n) + 0.1, random(n, 3), sh)


@pytest.mark.parametrize("k", [0, 3, 8, 15])
def test_splats_in_ply(tmp_path, k):
    scene = make_splats(k=k)
    io.write_splats(tmp_path / "a.ply", scene)
    back = io.read_splats(tmp_path / "a.ply")
    assert len(back) == 20
    for name in ("positions", "scales", "rotations", "opacities", "colors"):
        assert np.allclose(getattr(back, name), getattr(scene, name), atol=1e-6), name
    if k == 0:
        assert back.sh is None
    else:
        assert back.sh.shape == (20, k, 3) and np.array_equal(back.sh, scene.sh)


def test_the_ply_is_that_of_the_trainers(tmp_path):
    """The columns and their units as the 3DGS paper's program writes them, by hand."""
    scene = make_splats(n=2, k=3)
    io.write_splats(tmp_path / "a.ply", scene)
    header, body = (tmp_path / "a.ply").read_bytes().split(b"end_header\n")
    assert b"format binary_little_endian 1.0" in header
    names = [line.split()[-1].decode() for line in header.splitlines() if b"property" in line]
    table = np.frombuffer(body, "<f4").reshape(2, len(names))
    column = {name: table[:, i] for i, name in enumerate(names)}
    assert np.allclose(np.exp(column["scale_1"]), scene.scales[:, 1])
    assert np.allclose(1 / (1 + np.exp(-column["opacity"])), scene.opacities)
    assert np.allclose(0.5 + 0.28209479 * column["f_dc_2"], scene.colors[:, 2])
    assert np.allclose(column["rot_0"], scene.rotations[:, 0])
    # all red coefficients, then all green, then all blue
    assert np.array_equal(column["f_rest_1"], scene.sh[:, 1, 0])
    assert np.array_equal(column["f_rest_3"], scene.sh[:, 0, 1])


def test_splat_files(tmp_path):
    record = struct.pack("<6f8B", 1.5, -2.25, 3, 0.5, 0.02, 1.25, 255, 128, 0, 200, 255, 128, 128, 128)
    (tmp_path / "a.splat").write_bytes(2 * record)
    scene = io.read_splats(tmp_path / "a.splat")
    assert scene.positions.tolist() == [[1.5, -2.25, 3]] * 2
    assert np.allclose(scene.scales[0], [0.5, 0.02, 1.25])
    assert np.allclose(scene.colors[0], np.array([255, 128, 0]) / 255)
    assert np.allclose(scene.opacities, 200 / 255)
    assert scene.rotations.tolist() == [[1, 0, 0, 0]] * 2 and scene.sh is None
    io.write_splats(tmp_path / "b.splat", scene)
    again = io.read_splats(tmp_path / "b.splat")
    assert np.array_equal(again.colors, scene.colors)
    assert np.array_equal(again.scales, scene.scales)


def test_open3d_reads_the_same_splats(tmp_path):
    o3d = pytest.importorskip("open3d")
    scene = make_splats()
    io.write_splats(tmp_path / "a.ply", scene)
    theirs = o3d.t.io.read_point_cloud(str(tmp_path / "a.ply")).point
    assert np.allclose(theirs["positions"].numpy(), scene.positions)
    # Open3D takes the scales out of the logarithm, but leaves the opacities as logits
    assert np.allclose(theirs["scale"].numpy(), scene.scales)
    assert np.allclose(1 / (1 + np.exp(-theirs["opacity"].numpy()[:, 0])), scene.opacities)
    assert np.allclose(theirs["rot"].numpy(), scene.rotations)
    assert np.allclose(0.5 + 0.28209479 * theirs["f_dc"].numpy(), scene.colors)
    assert np.allclose(theirs["f_rest"].numpy().reshape(20, 15, 3), scene.sh)


def test_rotations_of_any_length_are_normalized():
    at = np.zeros((4, 3), np.float32)
    ones = np.ones(4, np.float32)
    # the squares of 1e30 and 1e-30 do not fit into float32
    turns = np.array([[3, 0, 0, 4], [3e30, 0, 0, 4e30], [3e-30, 0, 0, 4e-30], [0] * 4], np.float32)
    rotations = io.Splats(at, at, turns, ones, at).rotations
    assert np.allclose(rotations, [[0.6, 0, 0, 0.8]] * 3 + [[1, 0, 0, 0]], atol=1e-7)


def test_splat_errors(tmp_path):
    at = np.zeros((2, 3), np.float32)
    turn = np.ones((2, 4), np.float32)
    full = np.ones(2, np.float32)
    for name, arguments in [
        ("positions: expected finite coordinates, but row 0 is not", (at + np.nan, at, turn, full, at)),
        ("scales", (at, at - 1, turn, full, at)),
        ("rotations", (at, at, turn[:1], full, at)),
        ("opacities", (at, at, turn, 2 * full, at)),
        ("colors: expected finite values, got NaN in row 0", (at, at, turn, full, at + np.nan)),
        ("sh: K must be 3, 8 or 15, got 4", (at, at, turn, full, at, np.zeros((2, 4, 3), np.float32))),
    ]:
        with pytest.raises(ValueError, match=name):
            io.Splats(*arguments)
    # a scene that the format refuses does not cost the old file
    path = tmp_path / "a.splat"
    path.write_bytes(b"old")
    with pytest.raises(ValueError):
        io.write_splats(path, io.Splats(at[:0], at[:0], turn[:0], full[:0], at[:0]))
    assert path.read_bytes() == b"old"
    io.write_point_cloud(tmp_path / "a.ply", CLOUD)
    with pytest.raises(ValueError, match=r"a\.ply: .*f_dc_0"):
        io.read_splats(tmp_path / "a.ply")


# ── Errors of files ──────────────────────────────────────────────────────────


def test_missing_files_are_file_not_found_errors(tmp_path):
    for read, name in [
        (io.read_point_cloud, "a.ply"),
        (io.read_point_cloud, "a.las"),
        (io.read_triangle_mesh, "a.glb"),
        (io.read_splats, "a.splat"),
        (io.read_tum_trajectory, "a.txt"),
        (io.read_colmap, "sparse"),
    ]:
        with pytest.raises(FileNotFoundError, match=name):
            read(tmp_path / name)
    with pytest.raises(FileNotFoundError) as caught:
        io.read_point_cloud(tmp_path / "a.ply")
    # just like open()
    assert caught.value.errno == 2
    assert os.fspath(caught.value.filename) == str(tmp_path / "a.ply")
    assert caught.value.strerror == os.strerror(2)
    for name in ("a.ply", "a.las"):
        with pytest.raises(FileNotFoundError):
            io.write_point_cloud(tmp_path / "no" / name, CLOUD)
    (tmp_path / "folder.ply").mkdir()
    with pytest.raises(IsADirectoryError, match=r"folder\.ply"):
        io.read_point_cloud(tmp_path / "folder.ply")


def test_damaged_files_are_value_errors_with_the_name(tmp_path):
    for name, read in [
        ("a.ply", io.read_point_cloud),
        ("a.pcd", io.read_point_cloud),
        ("b.ply", io.read_triangle_mesh),
        ("b.stl", io.read_triangle_mesh),
        ("b.splat", io.read_splats),
        ("b.ply", io.read_splats),
        ("b.glb", io.read_triangle_mesh),
        ("b.las", io.read_las),
        ("c.txt", io.read_tum_trajectory),
        ("c.txt", io.read_kitti_poses),
        ("c.csv", io.read_euroc_groundtruth),
        ("c.csv", io.read_euroc_sensor),
    ]:
        path = tmp_path / name
        path.write_text("nothing of the kind, 5\n")
        with pytest.raises(ValueError) as caught:
            read(path)
        assert str(caught.value).count(str(path)) == 1, str(caught.value)


def test_files_that_end_too_early_are_value_errors(tmp_path):
    """A download that was cut off is damaged, though the parser only says "end of file"."""

    def check(path, read, argument=None):
        whole = path.read_bytes()
        for length in (len(whole) - 1, len(whole) // 2, 10):
            path.write_bytes(whole[:length])
            with pytest.raises(ValueError, match=path.name.replace(".", r"\.")):
                read(argument or path)
        path.write_bytes(whole)

    for name, options in [("a.ply", {}), ("a.pcd", {}), ("b.pcd", {"compressed": True}), ("a.las", {}), ("a.laz", {})]:
        io.write_point_cloud(tmp_path / name, CLOUD, **options)
        check(tmp_path / name, io.read_point_cloud)
    for name in ("m.ply", "m.stl", "m.glb"):
        io.write_triangle_mesh(tmp_path / name, MESH)
        check(tmp_path / name, io.read_triangle_mesh)
    for name in ("s.ply", "s.splat"):
        io.write_splats(tmp_path / name, make_splats(n=19))
        check(tmp_path / name, io.read_splats)
    io.write_colmap(tmp_path, colmap_model())
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        check(tmp_path / name, io.read_colmap, tmp_path)
    (tmp_path / "t.txt").write_bytes(b"\xff\xfe 1 2 3\n")
    with pytest.raises(ValueError, match=r"t\.txt"):
        io.read_tum_trajectory(tmp_path / "t.txt")


def test_what_a_writer_refuses_changes_no_file(tmp_path):
    bad = POINTS.copy()
    bad[3, 1] = np.nan
    path = tmp_path / "a.las"
    with pytest.raises(ValueError, match="point 3"):
        io.write_point_cloud(path, bad)
    assert not path.exists()
    path.write_bytes(b"old")
    with pytest.raises(ValueError, match="point 3"):
        io.write_point_cloud(path, bad)
    assert path.read_bytes() == b"old"


def test_a_glb_file_gets_no_nan(tmp_path):
    vertices = np.eye(3, dtype=np.float32)
    vertices[1, 1] = np.nan
    with pytest.raises(ValueError, match=r"mesh\.vertices: expected finite"):
        io.write_triangle_mesh(tmp_path / "a.glb", geometry.TriangleMesh(vertices, np.array([[0, 1, 2]])))
    assert not (tmp_path / "a.glb").exists()


def test_wrong_arguments(tmp_path):
    with pytest.raises(ValueError, match=r"ends in .ply, .pcd, .obj, .las, .laz, got '.*a\.xyz'"):
        io.read_point_cloud(tmp_path / "a.xyz")
    with pytest.raises(ValueError, match=r"ends in .ply, .obj, .stl, .glb, got"):
        io.write_triangle_mesh(tmp_path / "a.gltf", MESH)
    with pytest.raises(TypeError, match="path"):
        io.read_point_cloud(5)
    with pytest.raises(TypeError, match="cloud: expected a numpy.ndarray of dtype float32"):
        io.write_point_cloud(tmp_path / "a.ply", [[0, 0, 0]])
    for name, options in [
        ("a.las", {"ascii": True}),
        ("a.ply", {"compressed": True}),
        ("a.pcd", {"offset": (1, 2, 3)}),
        ("a.pcd", {"compressed": True, "ascii": True}),
        ("a.ply", {"offset": (1, 2, np.inf)}),
    ]:
        with pytest.raises(ValueError, match=next(iter(options))):
            io.write_point_cloud(tmp_path / name, CLOUD, **options)
    assert not list(tmp_path.iterdir())


# ── Datasets ─────────────────────────────────────────────────────────────────


def rotation(w, x, y, z):
    """The textbook formula, to have a truth of its own."""
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


Q = (0.5, -0.1, 0.7, np.sqrt(1 - 0.25 - 0.01 - 0.49))  # w, x, y, z
TURN = rotation(*Q)


def test_tum(tmp_path):
    w, x, y, z = Q
    path = tmp_path / "groundtruth.txt"
    path.write_text(f"# x\n1305031102.175304 1 2 3 {x:.17g} {y:.17g} {z:.17g} {w:.17g}\n")
    times, poses = io.read_tum_trajectory(path)
    assert times.tolist() == [1305031102.175304]
    assert poses.shape == (1, 4, 4) and np.allclose(poses[0, :3, :3], TURN, atol=1e-15)
    assert poses[0, :3, 3].tolist() == [1, 2, 3] and poses[0, 3].tolist() == [0, 0, 0, 1]

    # written: the numbers of the file, and the same path when it is read again
    copy = tmp_path / "copy.txt"
    io.write_tum_trajectory(copy, times, poses)
    fields = np.array(copy.read_text().split(), float)
    assert np.allclose(fields, [1305031102.175304, 1, 2, 3, x, y, z, w], rtol=0, atol=1e-15)
    again = io.read_tum_trajectory(copy)
    assert np.array_equal(again[0], times) and np.allclose(again[1], poses, rtol=0, atol=1e-15)
    for name, arguments in [
        ("timestamps", (times + np.nan, poses)),
        ("poses: expected 1 row", (times, poses[[0, 0]])),
        (r"poses\[0\]", (times, 2 * poses)),
    ]:
        with pytest.raises(ValueError, match=name):
            io.write_tum_trajectory(tmp_path / "bad.txt", *arguments)
    assert not (tmp_path / "bad.txt").exists()

    camera, lens = io.tum_camera("rgbd_dataset_freiburg2_desk")
    assert camera.tolist() == [[520.9, 0, 325.1], [0, 521.0, 249.7], [0, 0, 1]]
    assert lens.tolist() == [0.2312, -0.7849, -0.0033, -0.0001, 0.9172]
    assert io.tum_camera("freiburg3_long_office")[1] is None
    with pytest.raises(ValueError, match="sequence"):
        io.tum_camera("kitchen")


def test_associate_takes_the_closest_pairs_first():
    rng = np.random.default_rng(0)
    first, second = rng.random(60) * 2, rng.random(80) * 2
    # what associate.py does
    candidates = sorted(
        (abs(a - b), i, j)
        for i, a in enumerate(first)
        for j, b in enumerate(second)
        if abs(a - b) <= 0.03
    )
    left, right, expected = set(), set(), []
    for _, i, j in candidates:
        if i not in left and j not in right:
            left.add(i), right.add(j)
            expected.append((i, j))
    expected.sort(key=lambda pair: first[pair[0]])
    pairs = io.associate(first, second, 0.03)
    assert pairs.dtype == np.int64 and pairs.tolist() == [list(p) for p in expected]
    assert io.associate(first, second[:0]).shape == (0, 2)
    with pytest.raises(ValueError, match="max_difference"):
        io.associate(first, second, -1)


def test_kitti(tmp_path):
    truth = np.tile(np.eye(4), (3, 1, 1))
    truth[1, :3, :3] = TURN
    truth[:, :3, 3] = RNG.normal(size=(3, 3))
    np.savetxt(tmp_path / "00.txt", truth[:, :3].reshape(3, 12))
    np.savetxt(tmp_path / "times.txt", [0, 0.1, 0.25])
    assert np.allclose(io.read_kitti_poses(tmp_path / "00.txt"), truth, atol=1e-14)
    assert io.read_kitti_times(tmp_path / "times.txt").tolist() == [0, 0.1, 0.25]


def test_euroc(tmp_path):
    path = tmp_path / "data.csv"
    # float64 holds neither of these times
    path.write_text("#timestamp [ns],filename\n1403636579763555583,1.png\n1403636579813555457,2.png\n")
    times, names = io.read_euroc_images(path)
    assert times.dtype == np.int64 and names == ["1.png", "2.png"]
    assert times.tolist() == [1403636579763555583, 1403636579813555457]

    path.write_text("#t,...\n1403636579763555583, 1,2,3,4,5,6\n1403636579813555457,-1,0,0,9.8,0,1e-3\n")
    times, values = io.read_euroc_sensor(path)
    assert times.tolist() == [1403636579763555583, 1403636579813555457]
    assert values.tolist() == [[1, 2, 3, 4, 5, 6], [-1, 0, 0, 9.8, 0, 1e-3]]

    row = [4, 5, 6, *Q, 7, 8, 9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    path.write_text("1403636579763555583," + ",".join(f"{v:.17g}" for v in row))
    truth = io.read_euroc_groundtruth(path)
    assert len(truth) == 1 and truth.timestamps.tolist() == [1403636579763555583]
    assert np.allclose(truth.poses[0, :3, :3], TURN, atol=1e-15)
    assert truth.poses[0, :3, 3].tolist() == [4, 5, 6]
    assert truth.velocities.tolist() == [[7, 8, 9]]
    assert truth.gyro_biases.tolist() == [[0.1, 0.2, 0.3]]
    assert truth.accel_biases.tolist() == [[0.4, 0.5, 0.6]]


# ── COLMAP ───────────────────────────────────────────────────────────────────


def colmap_model():
    cameras = [
        io.ColmapCamera(1, "PINHOLE", (640, 480), np.array([500.0, 510, 320, 240])),
        io.ColmapCamera(4, "SIMPLE_RADIAL", (800, 600), np.array([700.0, 400, 300, -0.1])),
    ]
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = TURN, [0.1, -0.2, 0.3]
    images = [
        io.ColmapImage(7, "left/a b.jpg", 1, np.eye(4), np.array([[1.5, 2.25], [30, 40], [5, 6]])),
        io.ColmapImage(3, "b.jpg", 4, pose, np.array([[7, 8]], np.float32)),
    ]
    return io.ColmapModel(
        cameras,
        images,
        np.array([[0.1, 0.2, 5], [1, 2, 3.0]]),
        colors=np.array([[255, 0, 1], [2, 3, 4]], np.uint8),
        errors=np.array([0.5, 1.25]),
        point_ids=np.array([10, 99]),
        observations=np.array([[0, 7, 2], [0, 3, 0], [1, 7, 0]]),
    )


@pytest.mark.parametrize("ascii", [False, True])
def test_colmap_models_come_back_as_they_were(tmp_path, ascii):
    first = colmap_model()
    io.write_colmap(tmp_path, first, ascii=ascii)
    for model in (first, io.read_colmap(tmp_path)):
        assert repr(model) == "ColmapModel(2 cameras, 2 images, 2 points)"
        assert list(model.cameras) == [1, 4] and list(model.images) == [7, 3]
        camera = model.cameras[4]
        assert (camera.id, camera.model, camera.size) == (4, "SIMPLE_RADIAL", (800, 600))
        assert camera.params.tolist() == [700, 400, 300, -0.1]
        assert camera.camera_matrix.tolist() == [[700, 0, 400], [0, 700, 300], [0, 0, 1]]
        assert model.cameras[1].camera_matrix[1].tolist() == [0, 510, 240]
        image = model.images[7]
        assert (image.name, image.camera_id) == ("left/a b.jpg", 1)
        assert image.keypoints.tolist() == [[1.5, 2.25], [30, 40], [5, 6]]
        assert image.point_ids.tolist() == [99, -1, 10]
        assert np.allclose(model.images[3].world_to_camera[:3, :3], TURN, atol=1e-15)
        assert np.allclose(model.images[3].world_to_camera[:3, 3], [0.1, -0.2, 0.3], atol=1e-15)
        assert model.points.tolist() == [[0.1, 0.2, 5], [1, 2, 3]]
        assert model.colors.tolist() == [[255, 0, 1], [2, 3, 4]]
        assert model.errors.tolist() == [0.5, 1.25] and model.point_ids.tolist() == [10, 99]
        assert model.observations.tolist() == [[0, 7, 2], [0, 3, 0], [1, 7, 0]]


def test_a_model_from_the_parts_of_another():
    old = colmap_model()
    cameras, images = list(old.cameras.values()), list(old.images.values())
    # the first point is dropped
    kept = old.observations[old.observations[:, 0] == 1] - [1, 0, 0]
    new = io.ColmapModel(cameras, images, old.points[1:], point_ids=np.array([5]), observations=kept)
    assert new.images[7].point_ids.tolist() == [5, -1, -1]
    assert new.images[3].point_ids.tolist() == [-1]
    assert old.images[7].point_ids.tolist() == [99, -1, 10]
    assert io.ColmapModel(cameras, images, old.points).images[7].point_ids.tolist() == [-1] * 3


def test_the_files_hold_the_world_to_camera_pose(tmp_path):
    """As COLMAP documents images.txt: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME."""
    io.write_colmap(tmp_path, colmap_model(), ascii=True)
    lines = (tmp_path / "images.txt").read_text().splitlines()
    fields = next(line for line in lines if line.startswith("3 ")).split()
    assert np.allclose(np.array(fields[1:8], float), [*Q, 0.1, -0.2, 0.3], atol=1e-14)
    assert fields[8:] == ["4", "b.jpg"]


def test_colmap_errors(tmp_path):
    camera = io.ColmapCamera(1, "PINHOLE", (640, 480), np.array([500.0, 500, 320, 240]))
    image = io.ColmapImage(7, "a.jpg", 1, np.eye(4), np.zeros((2, 2)))
    points = np.zeros((2, 3))
    for message, arguments, options in [
        ("cameras: the id 1 is there twice", ([camera, camera], [], points), {}),
        ("image 7 has no camera 1", ([], [image], points), {}),
        ("point_ids: the id 5", ([], [], points), {"point_ids": np.array([5, 5])}),
        ("colors: expected 2 rows", ([], [], points), {"colors": np.zeros((1, 3), np.uint8)}),
        ("row 0: there is no point 2", ([camera], [image], points), {"observations": np.array([[2, 7, 0]])}),
        ("row 0: there is no image 1", ([camera], [image], points), {"observations": np.array([[0, 1, 0]])}),
        ("has no keypoint 2", ([camera], [image], points), {"observations": np.array([[0, 7, 2]])}),
        ("row 1: .*another", ([camera], [image], points), {"observations": np.array([[0, 7, 0], [1, 7, 0]])}),
    ]:
        with pytest.raises(ValueError, match=message):
            io.ColmapModel(*arguments, **options)
    with pytest.raises(ValueError, match="errors: expected finite values, got NaN"):
        io.ColmapModel([], [], points, errors=np.array([0, np.nan]))
    for message, name, params in [
        ("model: COLMAP has no camera model 'opencv'", "opencv", np.ones(8)),
        ("params: OPENCV has 8 parameters, got 4", "OPENCV", np.ones(4)),
        ("params: expected a positive focal length", "PINHOLE", np.array([500.0, 0, 320, 240])),
        ("params: expected a positive focal length", "SIMPLE_RADIAL", np.array([-1.0, 320, 240, 0])),
        ("params: expected finite values", "SIMPLE_PINHOLE", np.array([500, np.inf, 240])),
    ]:
        with pytest.raises(ValueError, match=message):
            io.ColmapCamera(1, name, (640, 480), params)
    with pytest.raises(ValueError, match="name"):
        io.ColmapImage(1, " ", 1, np.eye(4))
    io.write_colmap(tmp_path, io.ColmapModel([camera], [image], points))
    (tmp_path / "points3D.bin").unlink()
    with pytest.raises(FileNotFoundError, match=r"points3D\.bin"):
        io.read_colmap(tmp_path)


def test_a_map_of_sfm_becomes_a_colmap_model(tmp_path):
    from cv_native import features

    rng = np.random.default_rng(0)
    truth = rng.uniform([-1, -1, 4], [2, 1, 7], (200, 3))
    descriptors = rng.integers(0, 256, (200, 32), np.uint8)
    pixels = []
    for i in range(4):
        x, y, z = (truth - [0.2 * i, 0, 0]).T
        pixels.append(np.stack([500 * x / z + 320, 500 * y / z + 240], axis=1))
    camera_matrix = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    views = [(features.KeyPoints(xy), descriptors) for xy in pixels]
    (world,) = sfm.map_views(views, (640, 480), camera_matrix)

    camera = io.ColmapCamera(1, "PINHOLE", (640, 480), np.array([500, 500, 320.5, 240.5]))
    images = [
        io.ColmapImage(int(v), f"{v}.png", 1, pose, pixels[v] + 0.5)
        for v, pose in zip(world.views, world.poses)
    ]
    io.write_colmap(
        tmp_path, io.ColmapModel([camera], images, world.points, observations=world.observations)
    )

    model = io.read_colmap(tmp_path)
    row, image, keypoint = model.observations.T
    for i, view in model.images.items():
        seen = image == i
        p = model.points[row[seen]] @ view.world_to_camera[:3, :3].T + view.world_to_camera[:3, 3]
        k = model.cameras[1].camera_matrix
        projected = (p @ k.T)[:, :2] / p[:, 2:]
        assert seen.sum() > 100
        assert np.abs(projected - view.keypoints[keypoint[seen]]).max() < 0.01
