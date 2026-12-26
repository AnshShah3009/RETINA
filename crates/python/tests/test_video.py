"""cv_native.video on files written by the tests."""

import shutil
import struct
import subprocess
import threading
import zlib

import numpy as np
import pytest
from cv_native import video

FRAMES = [np.full((6, 8), 20 * i, np.uint8) for i in range(12)]
for i, frame in enumerate(FRAMES):
    frame[i % 6, :3] = 255


def png(image):
    """A gray image as the bytes of a PNG file."""
    height, width = image.shape

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = b"".join(b"\0" + row.tobytes() for row in image)
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    signature = b"\x89PNG\r\n\x1a\n"
    return signature + b"".join(
        [chunk(b"IHDR", header), chunk(b"IDAT", zlib.compress(rows)), chunk(b"IEND", b"")]
    )


@pytest.fixture
def sequence(tmp_path):
    for i, image in enumerate(FRAMES):
        (tmp_path / f"frame{i}.png").write_bytes(png(image))
    (tmp_path / "notes.txt").write_text("not a frame")
    return tmp_path


def test_image_sequences_in_natural_order(sequence):
    capture = video.VideoCapture(sequence)
    assert capture.is_opened()
    first = capture.read()
    assert first.dtype == np.uint8 and np.array_equal(first, FRAMES[0])
    rest = list(capture)  # frame10 after frame9
    assert np.array_equal(rest, FRAMES[1:])
    assert capture.read() is None and list(capture) == []


def test_gif_files(tmp_path):
    image = pytest.importorskip("PIL.Image")
    images = [image.fromarray(frame) for frame in FRAMES]
    path = tmp_path / "clip.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=40)
    frames = list(video.VideoCapture(str(path)))
    assert len(frames) == 12
    assert np.abs(np.int16(frames) - np.int16(FRAMES)).max() <= 1


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs the ffmpeg program"
)
def test_other_files_through_the_ffmpeg_program(sequence):
    path = sequence / "clip.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", sequence / "frame%d.png", "-c:v", "ffv1", path], check=True
    )
    assert np.array_equal(list(video.VideoCapture(path)), FRAMES)


def test_a_broken_frame_is_an_error_not_the_end(sequence):
    (sequence / "frame1.png").write_bytes(b"not a png")
    capture = video.VideoCapture(sequence)
    capture.read()
    with pytest.raises(RuntimeError, match="frame1.png"):
        capture.read()


def test_what_cannot_be_opened(tmp_path):
    with pytest.raises(RuntimeError, match="No image files"):
        video.VideoCapture(tmp_path)
    with pytest.raises((OSError, RuntimeError)):
        video.VideoCapture(tmp_path / "missing.gif")
    (tmp_path / "notes.txt").write_text("not a video")
    with pytest.raises(RuntimeError):
        video.VideoCapture(tmp_path / "notes.txt")
    with pytest.raises(TypeError):
        video.VideoCapture(3)


def test_a_capture_can_move_to_another_thread(sequence):
    capture, frames = video.VideoCapture(sequence), []
    thread = threading.Thread(target=lambda: frames.extend(capture))
    thread.start()
    thread.join()
    assert len(frames) == 12


def test_threads_take_turns_at_one_capture(tmp_path):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (40, 240, 320), np.uint8)
    for i, image in enumerate(images):
        (tmp_path / f"{i}.png").write_bytes(png(image))
    capture, frames, errors = video.VideoCapture(tmp_path), [], []

    def read():
        try:
            while (frame := capture.read()) is not None:
                frames.append(frame)
                assert capture.is_opened()
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=read) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    # Every frame once, whoever read it.
    assert sorted(f.tobytes() for f in frames) == sorted(i.tobytes() for i in images)


def test_position_size_and_seeking(sequence):
    capture = video.VideoCapture(sequence)
    assert (capture.size, capture.frame_count, capture.position) == ((8, 6), 12, 0)
    capture.seek(7)
    assert np.array_equal(capture.read(), FRAMES[7]) and capture.position == 8
    capture.seek(12)
    assert capture.read() is None
    with pytest.raises(ValueError, match="past the end"):
        capture.seek(13)
    with pytest.raises(ValueError, match="seconds"):
        capture.seek_time(-1.0)
    with pytest.raises(OverflowError):
        capture.seek(-1)


needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs the ffmpeg program"
)


@needs_ffmpeg
def test_colour_videos_are_written_and_read(tmp_path):
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (10, 24, 32, 3), np.uint8)
    path = tmp_path / "clip.mkv"
    with video.VideoWriter(path, (32, 24), 25.0, codec="ffv1") as writer:
        for frame in frames:
            writer.write(frame)
    with pytest.raises(RuntimeError):
        writer.write(frames[0])
    capture = video.VideoCapture(path, color=True)
    assert capture.size == (32, 24) and capture.frame_rate == pytest.approx(25.0)
    assert np.array_equal(list(capture), frames)
    capture.seek_time(0.2)
    assert np.array_equal(capture.read(), frames[5])
    assert capture.timestamp == pytest.approx(0.2)


@needs_ffmpeg
def test_writer_arguments(tmp_path):
    def writer(size=(32, 24), rate=25.0, name="a.mp4", **options):
        return video.VideoWriter(tmp_path / name, size, rate, **options)

    for name, options in {
        "size": {"size": (0, 24)},
        "frame_rate": {"rate": 0.0},
        "codec": {"codec": "divx"},
        "bitrate": {"quality": 20, "bitrate": 1000},
    }.items():
        with pytest.raises(ValueError, match=name):
            writer(**options)
    out = writer(name="gray.avi", codec="mjpeg")
    out.write(np.zeros((24, 32), np.uint8))
    with pytest.raises(ValueError, match="frame"):
        out.write(np.zeros((32, 24), np.uint8))
    with pytest.raises(TypeError, match="frame"):
        out.write(np.zeros((24, 32)))
    out.close()
    out.close()
    assert len(list(video.VideoCapture(tmp_path / "gray.avi"))) == 1


# ── Motion ───────────────────────────────────────────────────────────────────


def texture(height, width, seed=0, cell=9):
    """Smooth random gray values, float64."""
    grid = np.random.default_rng(seed).uniform(0, 255, (height // cell + 2, width // cell + 2))
    y, x = np.mgrid[:height, :width] / cell
    i, j = y.astype(int), x.astype(int)
    fy, fx = y - i, x - j
    above = grid[i, j] * (1 - fx) + grid[i, j + 1] * fx
    below = grid[i + 1, j] * (1 - fx) + grid[i + 1, j + 1] * fx
    return above * (1 - fy) + below * fy


def shifted_views(shift, size=(240, 320)):
    """Two views of one scene. Its content moves by `shift` (x, y) from one to the other."""
    scene = texture(size[0] + 60, size[1] + 60).astype(np.uint8)
    (dx, dy), (height, width) = shift, size
    return (
        scene[30 : 30 + height, 30 : 30 + width],
        scene[30 - dy : 30 - dy + height, 30 - dx : 30 - dx + width],
    )


def test_points_are_tracked():
    first, second = shifted_views((9, -6))
    points = np.stack(np.meshgrid(np.arange(0.0, 320, 16), np.arange(0.0, 240, 16)), -1)
    points = points.reshape(-1, 2)
    found, ok = video.track_points(first, second, points)
    assert found.dtype == np.float64 and ok.dtype == np.bool_
    assert np.array_equal(np.isnan(found).any(1), ~ok)
    truth = points + (9, -6)
    stays = ((truth >= 0) & (truth <= (319, 239))).all(1)
    right = ok & (np.hypot(*(found - truth).T) < 0.2)
    assert right[stays].mean() > 0.95
    assert not right[~stays].any()

    cv2 = pytest.importorskip("cv2")
    theirs, status, _ = cv2.calcOpticalFlowPyrLK(
        first, second, points.astype(np.float32)[:, None], None, maxLevel=2
    )
    theirs = (status[:, 0] == 1) & (np.hypot(*(theirs[:, 0] - truth).T) < 0.2)
    assert right[stays].mean() >= theirs[stays].mean()


def test_lost_points_stay_lost():
    first, second = shifted_views((1, 0))
    points = np.array([[50.0, 60], [np.nan, np.nan], [-5, 10], [1e30, 3]], np.float32)
    found, ok = video.track_points(first, second, points)
    assert ok.tolist() == [True, False, False, False]
    again, ok = video.track_points(second, first, found)
    assert ok.tolist() == [True, False, False, False]
    np.testing.assert_allclose(again[0], points[0], atol=0.05)
    empty, ok = video.track_points(first, second, np.empty((0, 2)))
    assert empty.shape == (0, 2) and ok.shape == (0,)
    # No texture.
    flat = np.full((60, 60), 7, np.uint8)
    assert not video.track_points(flat, flat, np.array([[30.0, 30.0]]))[1][0]


def test_dense_flow():
    first, second = shifted_views((4, 2))
    flow = video.dense_flow(first, second)
    assert flow.dtype == np.float32 and flow.shape == (240, 320, 2)
    error = np.hypot(*np.moveaxis(flow - (4, 2), -1, 0))[20:-20, 20:-20]
    assert error.mean() < 0.1

    cv2 = pytest.importorskip("cv2")
    theirs = cv2.calcOpticalFlowFarneback(first, second, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    theirs = np.hypot(*np.moveaxis(theirs - (4, 2), -1, 0))[20:-20, 20:-20]
    assert error.mean() < theirs.mean() + 0.005


@pytest.mark.parametrize("motion", ["translation", "euclidean", "affine", "homography"])
def test_images_are_aligned(motion):
    turn = 0.0 if motion == "translation" else 0.03
    truth = np.array(
        [[np.cos(turn), -np.sin(turn), 5.5], [np.sin(turn), np.cos(turn), -3.25], [0, 0, 1]]
    )

    def scene(x, y):
        return 128 + 50 * np.sin(x / 9 + y / 31) + 50 * np.cos(y / 7 - x / 23)

    y, x = np.mgrid[:120, :160]
    reference = scene(x, y).astype(np.uint8)
    back = np.linalg.inv(truth) @ np.stack([x, y, np.ones_like(x)]).reshape(3, -1)
    sample = (0.7 * scene(back[0], back[1]) + 20).astype(np.uint8).reshape(120, 160)
    transform, correlation = video.align_images(reference, sample, motion)
    corners = np.array([[0, 159, 0, 159], [0, 0, 119, 119], [1, 1, 1, 1.0]])
    moved, expected = transform @ corners, truth @ corners
    np.testing.assert_allclose(moved[:2] / moved[2], expected[:2], atol=0.1)
    assert correlation > 0.999


def test_the_background_is_that_of_opencv():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    background = np.stack([texture(48, 64, seed) for seed in range(3)], -1)
    for shape in ((48, 64, 3), (48, 64)):
        still = background if len(shape) == 3 else background[..., 0]
        ours = video.BackgroundSubtractor(history=50)
        theirs = cv2.createBackgroundSubtractorMOG2(history=50)
        for i in range(30):
            image = still + rng.normal(0, 2, shape)
            image[10:20, i : i + 10] = 250
            image[30:36, i : i + 10] *= 0.7
            image = np.clip(image, 0, 255).astype(np.uint8)
            mask = ours.apply(image)
            assert np.array_equal(mask, theirs.apply(image)), i
        # The other half has been covered for a while and counts as background by now.
        assert (mask[10:20, 34:39] == 255).all()
        assert (mask[30:36, 34:39] == 127).mean() > 0.5


def test_objects_are_followed():
    background, thing = texture(240, 320) * 0.4 + 60, texture(40, 40, 1, 5)

    def view(x, y, light=1.0):
        image = background.copy()
        image[y : y + 40, x : x + 40] = thing
        return np.clip(image * light, 0, 255).astype(np.uint8)

    for method, step in (("kcf", 9), ("mosse", 3)):
        tracker = video.ObjectTracker(view(60, 60), (60, 60, 40, 40), method)
        for i in range(1, 12):
            assert tracker.update(view(60 + step * i, 60 + i, 1 - 0.02 * i)) == (
                60 + step * i,
                60 + i,
                40,
                40,
            )
        assert tracker.update(background.astype(np.uint8)) is None


def test_the_kalman_filter_is_that_of_opencv():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    f, h, b = rng.normal(size=(4, 4)) / 2, rng.normal(size=(2, 4)), rng.normal(size=(4, 1))
    q, r, p = (m @ m.T for m in (rng.normal(size=(n, n)) for n in (4, 2, 4)))
    ours = video.KalmanFilter(f, h, q, r, control=b, state=np.arange(4.0), covariance=p)
    theirs = cv2.KalmanFilter(4, 2, 1, cv2.CV_64F)
    theirs.transitionMatrix, theirs.measurementMatrix, theirs.controlMatrix = f, h, b
    theirs.processNoiseCov, theirs.measurementNoiseCov, theirs.errorCovPost = q, r, p
    theirs.statePost = np.arange(4.0)[:, None]
    for i in range(10):
        control, measurement = rng.normal(size=1), rng.normal(size=2)
        expected = theirs.predict(control[:, None])[:, 0]
        np.testing.assert_allclose(ours.predict(control), expected, atol=1e-9)
        if i % 3:
            state = theirs.correct(measurement[:, None])[:, 0]
            np.testing.assert_allclose(ours.correct(measurement), state, atol=1e-9)
            np.testing.assert_allclose(ours.gain, theirs.gain, atol=1e-9)
        np.testing.assert_allclose(ours.state, theirs.statePost[:, 0], atol=1e-9)
        np.testing.assert_allclose(ours.covariance, theirs.errorCovPost, atol=1e-9)


def test_motion_arguments():
    image = np.zeros((40, 50), np.uint8)
    points = np.zeros((1, 2))
    for name, call in {
        "next": lambda: video.track_points(image, image[1:], points),
        "points": lambda: video.track_points(image, image, np.zeros((1, 3))),
        "window_size": lambda: video.track_points(image, image, points, window_size=4),
        "levels": lambda: video.track_points(image, image, points, levels=0),
        "pyramid_scale": lambda: video.dense_flow(image, image, pyramid_scale=1.0),
        "poly_n": lambda: video.dense_flow(image, image, poly_n=4),
        "motion": lambda: video.align_images(image, image, "rigid"),
        "sample_mask": lambda: video.align_images(image, image, sample_mask=image[1:]),
        "history": lambda: video.BackgroundSubtractor(history=0),
        "learning_rate": lambda: video.BackgroundSubtractor().apply(image, 1.5),
        "box": lambda: video.ObjectTracker(image, (0, 0, 0, 5)),
        "method": lambda: video.ObjectTracker(image, (0, 0, 5, 5), "csrt"),
        "transition": lambda: video.KalmanFilter(np.eye(2)[:1], np.eye(2), np.eye(2), np.eye(2)),
        "process_noise": lambda: video.KalmanFilter(np.eye(2), np.eye(2), np.eye(3), np.eye(2)),
        "control": lambda: video.KalmanFilter(*[np.eye(2)] * 4).predict(np.zeros(1)),
        "measurement": lambda: video.KalmanFilter(*[np.eye(2)] * 4).correct(np.zeros(3)),
    }.items():
        with pytest.raises(ValueError, match=name):
            call()
    with pytest.raises(RuntimeError):
        video.align_images(image, image)  # nothing to align by
    # Boxes that reach out of the image, and not a number.
    video.ObjectTracker(image, (-2, -2, 10, 10))
    with pytest.raises(ValueError, match="box"):
        video.ObjectTracker(image, (float("nan"), 0, 5, 5))
