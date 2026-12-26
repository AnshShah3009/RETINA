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
