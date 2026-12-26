"""cv_native.dnn on small models that the tests write themselves, and against cv2."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from cv_native import dnn

FLOAT, UINT8, INT8, INT32, INT64, BOOL, DOUBLE = 1, 2, 3, 6, 7, 9, 11


def field(number, value):
    """One field of a protocol buffer: an integer, or bytes with their length."""

    def varint(n):
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])

    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(value)) + value


def tensor(name, element, dims):
    shape = b"".join(
        field(1, field(1, d) if isinstance(d, int) else field(2, d) if d else b"") for d in dims
    )
    return field(1, name) + field(2, field(1, field(1, element) + field(2, shape)))


def model(nodes, inputs, outputs):
    """An ONNX file. A node is (operator, inputs, outputs, {integer attributes})."""
    graph = b""
    for operator, sources, results, attributes in nodes:
        node = b"".join(field(1, s) for s in sources) + b"".join(field(2, r) for r in results)
        node += field(4, operator)
        for name, value in attributes.items():
            node += field(5, field(1, name) + field(3, value) + field(20, 2))
        graph += field(1, node)
    graph += field(2, "g")
    graph += b"".join(field(11, tensor(*i)) for i in inputs)
    graph += b"".join(field(12, tensor(*o)) for o in outputs)
    return field(1, 7) + field(7, graph) + field(8, field(2, 13))


# total = a + b * weight, difference = a - b
SUMS = model(
    [
        ("Cast", ["weight"], ["w"], {"to": FLOAT}),
        ("Mul", ["b", "w"], ["bw"], {}),
        ("Add", ["a", "bw"], ["total"], {}),
        ("Sub", ["a", "b"], ["difference"], {}),
    ],
    [("a", FLOAT, (2, 3)), ("b", FLOAT, (2, 3)), ("weight", INT64, (1,))],
    [("total", FLOAT, (2, 3)), ("difference", FLOAT, (2, 3))],
)
A = np.arange(6, dtype=np.float32).reshape(2, 3)
B = np.array([[1, 0, 2], [0.5, 4, 1]], np.float32)


def test_named_inputs_and_outputs():
    net = dnn.Net(SUMS)
    assert [(i.name, i.dtype, i.shape) for i in net.inputs] == [
        ("a", np.float32, (2, 3)),
        ("b", np.float32, (2, 3)),
        ("weight", np.int64, (1,)),
    ]
    assert [o.name for o in net.outputs] == ["total", "difference"]
    out = net.run({"weight": np.array([10]), "b": B, "a": A})
    assert list(out) == ["total", "difference"]
    assert out["total"].dtype == np.float32
    assert np.array_equal(out["total"], A + 10 * B)
    assert np.array_equal(out["difference"], A - B)
    assert "TensorInfo('weight', int64, (1,))" in repr(net)


def test_any_memory_layout():
    net = dnn.Net(SUMS)
    wide = np.zeros((4, 6), np.float32)
    wide[::2, ::2] = A
    out = net.run({"a": wide[::2, ::2], "b": np.asfortranarray(B), "weight": np.array([1])})
    assert np.array_equal(out["total"], A + B)


@pytest.mark.parametrize(
    "element, dtype",
    [
        (FLOAT, np.float32),
        (DOUBLE, np.float64),
        (INT64, np.int64),
        (INT32, np.int32),
        (INT8, np.int8),
        (UINT8, np.uint8),
        (BOOL, np.bool_),
    ],
)
def test_every_dtype_goes_in_and_out(element, dtype):
    net = dnn.Net(
        model(
            [("Identity", ["x"], ["y"], {})], [("x", element, ("N", 2))], [("y", element, ("N", 2))]
        )
    )
    assert net.inputs[0].dtype == dtype and net.inputs[0].shape == (None, 2)
    for n in (1, 3):  # the free axis takes any size
        x = np.arange(2 * n).reshape(n, 2).astype(dtype)
        y = net.run(x)["y"]
        assert y.dtype == dtype and np.array_equal(y, x)


def test_scalars_and_fixed_shapes():
    scalar = model([("Identity", ["x"], ["y"], {})], [("x", FLOAT, ())], [("y", FLOAT, ())])
    y = dnn.Net(scalar).run(np.array(2.5, np.float32))["y"]
    assert y.shape == () and y == 2.5

    free = model([("Identity", ["x"], ["y"], {})], [("x", FLOAT, ("N", "M"))], [("y", FLOAT, ("N", "M"))])
    assert dnn.Net(free).inputs[0].shape == (None, None)
    assert dnn.Net(free, input_shapes={"x": (2, 3)}).inputs[0].shape == (2, 3)
    # an axis without a size or a name
    blank = model([("Identity", ["x"], ["y"], {})], [("x", FLOAT, ("N", ""))], [("y", FLOAT, ("N", ""))])
    assert dnn.Net(blank, input_shapes={"x": (2, 3)}).inputs[0].shape == (2, 3)
    with pytest.raises(ValueError, match="z"):
        dnn.Net(free, input_shapes={"z": (2, 3)})


def test_files_and_threads(tmp_path):
    path = tmp_path / "sums.onnx"
    path.write_bytes(SUMS)
    inputs = {"a": A, "b": B, "weight": np.array([2])}
    for net in (dnn.Net(path), dnn.Net(str(path), threads=2)):
        assert np.array_equal(net.run(inputs)["total"], A + 2 * B)

    results = [None] * 4
    net = dnn.Net(path)

    def work(i):
        results[i] = net.run({"a": A, "b": B, "weight": np.array([i])})["total"]

    workers = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert all(np.array_equal(r, A + i * B) for i, r in enumerate(results))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="there is no fork here")
def test_a_network_with_its_own_threads_runs_in_a_forked_child(tmp_path):
    # A data loader forks with the network in memory. The threads of the network stay behind.
    path = tmp_path / "product.onnx"
    square = [256, 256]
    product = model(
        [("MatMul", ["a", "b"], ["ab"], {})],
        [("a", FLOAT, square), ("b", FLOAT, square)],
        [("ab", FLOAT, square)],
    )
    path.write_bytes(product)
    script = """
import os, signal, sys
import numpy as np
from cv_native import dnn

a = np.random.default_rng(0).random((256, 256), np.float32)
net = dnn.Net(sys.argv[1], threads=2)
expected = net.run({"a": a, "b": a})["ab"]
np.testing.assert_allclose(expected, a @ a, rtol=1e-4)
child = os.fork()
if child == 0:
    code = 1
    try:
        signal.alarm(60)
        assert np.array_equal(net.run({"a": a, "b": a})["ab"], expected)
        code = 0
    finally:
        os._exit(code)
assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
"""
    done = subprocess.run(
        [sys.executable, "-c", script, path], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_errors(tmp_path):
    net = dnn.Net(SUMS)
    good = {"a": A, "b": B, "weight": np.array([1])}
    with pytest.raises(TypeError, match=r"inputs: expected a dict .* 'a', 'b', 'weight'"):
        net.run(A)
    with pytest.raises(TypeError, match=r"inputs\['a'\]: expected dtype float32 and shape \(2, 3\)"):
        net.run({**good, "a": A.astype(np.float64)})
    with pytest.raises(ValueError, match=r"inputs\['b'\]: expected shape \(2, 3\), got \(3, 2\)"):
        net.run({**good, "b": B.T})
    with pytest.raises(ValueError, match="there is no input 'c'"):
        net.run({**good, "c": A})
    with pytest.raises(ValueError, match='"weight" is missing'):
        net.run({"a": A, "b": B})
    with pytest.raises(FileNotFoundError):
        dnn.Net(tmp_path / "none.onnx")
    with pytest.raises(TypeError, match="model"):
        dnn.Net(5)
    with pytest.raises(ValueError, match="threads"):
        dnn.Net(SUMS, threads=0)
    (tmp_path / "text.onnx").write_text("this is not a network")
    with pytest.raises(RuntimeError, match=r"text\.onnx"):
        dnn.Net(tmp_path / "text.onnx")


def test_blobs_by_hand():
    image = np.zeros((2, 2, 3), np.uint8)
    image[0, 1] = (10, 20, 30)
    blob = dnn.blob_from_images(image, 0.5, mean=(2, 0, 0), std=(1, 2, 1))
    assert blob.shape == (1, 3, 2, 2) and blob.dtype == np.float32
    assert blob[0, :, 0, 1].tolist() == [4, 5, 15]
    assert blob[0, :, 1, 1].tolist() == [-1, 0, 0]
    assert dnn.blob_from_images(image, order="bgr")[0, :, 0, 1].tolist() == [30, 20, 10]
    # a gray image fills all planes, and a batch is any sequence
    gray = np.full((2, 2), 7, np.uint8)
    batch = dnn.blob_from_images([image, gray])
    assert batch.shape == (2, 3, 2, 2) and (batch[1] == 7).all()
    assert np.array_equal(dnn.blob_from_images(np.stack([image, image]))[1], batch[0])
    assert dnn.blob_from_images(gray, order="gray").shape == (1, 1, 2, 2)


@pytest.mark.parametrize("resize", ["stretch", "crop", "letterbox"])
@pytest.mark.parametrize("order", ["rgb", "bgr"])
def test_blobs_are_those_of_opencv(resize, order):
    cv2 = pytest.importorskip("cv2")
    modes = {
        "stretch": cv2.dnn.DNN_PMODE_NULL,
        "crop": cv2.dnn.DNN_PMODE_CROP_CENTER,
        "letterbox": cv2.dnn.DNN_PMODE_LETTERBOX,
    }
    layout = getattr(cv2, "DATA_LAYOUT_NCHW", None) or cv2.dnn.DNN_LAYOUT_NCHW
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 256, (h, w, 3), np.uint8) for h, w in [(48, 64), (31, 77), (90, 20)]]
    mean, scale = (123.675, 116.28, 103.53), 1 / 58.0
    params = cv2.dnn.Image2BlobParams(
        (scale,) * 3, (40, 30), mean, order == "bgr", cv2.CV_32F, layout, modes[resize], (114,) * 3
    )
    theirs = cv2.dnn.blobFromImagesWithParams(images, params)
    ours = dnn.blob_from_images(
        images, scale, (40, 30), mean, order=order, resize=resize, fill=(114,) * 3
    )
    assert np.array_equal(ours, theirs)


def test_points_go_back_to_the_image():
    corners = np.array([[0.0, 0.0], [640.0, 480.0]])
    back = dnn.blob_to_image(corners, (1920, 1080), (640, 480))
    assert np.allclose(back, [[0, 0], [1920, 1080]])
    # 1920 x 1080 becomes 640 x 360, with 60 rows of border above
    corners = np.array([[0.0, 60.0], [640.0, 420.0], [0.0, 0.0]])
    back = dnn.blob_to_image(corners, (1920, 1080), (640, 480), resize="letterbox")
    assert np.allclose(back, [[0, 0], [1920, 1080], [0, -180]])


def test_blob_errors():
    image = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(ValueError, match="at least one image"):
        dnn.blob_from_images([])
    with pytest.raises(ValueError, match="image 1 is 5x4 but image 0 is 4x4"):
        dnn.blob_from_images([image, np.zeros((4, 5, 3), np.uint8)])
    with pytest.raises(TypeError, match=r"images\[1\]: expected dtype uint8"):
        dnn.blob_from_images([image, image.astype(np.float32)])
    with pytest.raises(ValueError, match="resize: expected one of 'stretch', 'crop', 'letterbox'"):
        dnn.blob_from_images(image, resize="pad")
    with pytest.raises(ValueError, match="std"):
        dnn.blob_from_images(image, std=(1, 0, 1))
    with pytest.raises(ValueError, match="size"):
        dnn.blob_from_images(image, size=(0, 4))
