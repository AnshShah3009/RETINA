//! `cv_native.video`: video files (cv-videoio) and motion in images (cv-video).

mod motion;

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use cv_videoio::{
    EncoderOptions, RateControl, VideoCapture as Backend, VideoCodec, VideoError,
    VideoWriter as Sink, create_video, open_video,
};
use image::{GrayImage, RgbImage};
use numpy::{PyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;

use crate::errors::{Error, Result};
use crate::helpers::{
    Gray, array_nd, choice, positive, read_rgb, require, rgb_to_py, run, run_locked,
    size as checked_size, value_error,
};

/// Reads the frames of a video.
///
/// Args:
///     path: a GIF file, a directory with an image sequence, or any other
///         video file. The last needs the programs ``ffmpeg`` and ``ffprobe``.
///     color: whether the frames are (H, W, 3) RGB instead of gray.
///
/// Raises:
///     OSError: the file cannot be read.
///     RuntimeError: the file is not a video, or a program is missing.
///
/// Iterating yields the remaining frames. Threads that share a capture take turns, and each
/// frame goes to one of them.
///
/// Example:
///     >>> from cv_native import video
///     >>> capture = video.VideoCapture("clip.gif")  # doctest: +SKIP
///     >>> for frame in capture:  # doctest: +SKIP
///     ...     print(frame.shape)
#[pyclass(module = "cv_native.video", frozen)]
pub struct VideoCapture {
    inner: Mutex<Box<dyn Backend>>,
    color: bool,
}

enum Frame {
    Gray(GrayImage),
    Color(RgbImage),
}

#[pymethods]
impl VideoCapture {
    #[new]
    #[pyo3(signature = (path, color=false))]
    fn new(py: Python<'_>, path: PathBuf, color: bool) -> PyResult<Self> {
        let path = path.to_string_lossy();
        let inner = run(py, "VideoCapture", || Ok(open_video(&path)?))?;
        Ok(Self {
            inner: Mutex::new(inner),
            color,
        })
    }

    /// Read the next frame.
    ///
    /// Returns:
    ///     The frame, uint8, (H, W) or with `color` (H, W, 3), or None at the end of the video.
    fn read<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArrayDyn<u8>>>> {
        let frame = run_locked(py, "VideoCapture.read", &self.inner, |capture| {
            end_of_stream(if self.color {
                capture.read_color().map(Frame::Color)
            } else {
                capture.read().map(Frame::Gray)
            })
        })?;
        frame
            .map(|frame| match frame {
                Frame::Color(frame) => rgb_to_py(py, frame),
                Frame::Gray(frame) => {
                    let shape = [frame.height() as usize, frame.width() as usize];
                    array_nd(py, frame.into_raw(), &shape)
                }
            })
            .transpose()
    }

    /// The (width, height) of the frames, None if not known.
    #[getter]
    fn size(&self, py: Python<'_>) -> PyResult<Option<(u32, u32)>> {
        self.ask(py, |capture| capture.frame_size())
    }

    /// The average number of frames per second, None if not known.
    #[getter]
    fn frame_rate(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        self.ask(py, |capture| capture.frame_rate())
    }

    /// The number of frames, None if not known.
    #[getter]
    fn frame_count(&self, py: Python<'_>) -> PyResult<Option<u64>> {
        self.ask(py, |capture| capture.frame_count())
    }

    /// The index of the frame that `read` returns next, None if not known.
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Option<u64>> {
        self.ask(py, |capture| capture.position())
    }

    /// The time in seconds at which the last frame is shown, None if not known.
    #[getter]
    fn timestamp(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        self.ask(py, |capture| capture.timestamp().map(|t| t.as_secs_f64()))
    }

    /// Go to a frame, so that `read` returns it next.
    ///
    /// Args:
    ///     frame: its index. The number of frames is allowed and leads to the end.
    ///
    /// Raises:
    ///     ValueError: the video has no such frame.
    ///     RuntimeError: the video cannot seek.
    fn seek(&self, py: Python<'_>, frame: u64) -> PyResult<()> {
        run_locked(py, "VideoCapture.seek", &self.inner, |capture| {
            Ok(capture.seek_frame(frame)?)
        })
    }

    /// Go to the first frame that is shown at a time or later.
    ///
    /// Args:
    ///     seconds: from the start of the video.
    ///
    /// Raises:
    ///     RuntimeError: the video has no times.
    fn seek_time(&self, py: Python<'_>, seconds: f64) -> PyResult<()> {
        let time = Duration::try_from_secs_f64(seconds)
            .map_err(|_| value_error("seconds", format!("expected 0 or more, got {seconds}")))?;
        run_locked(py, "VideoCapture.seek_time", &self.inner, |capture| {
            Ok(capture.seek_time(time)?)
        })
    }

    /// Return whether the video is open.
    fn is_opened(&self, py: Python<'_>) -> PyResult<bool> {
        run_locked(py, "VideoCapture.is_opened", &self.inner, |capture| {
            Ok(capture.is_opened())
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArrayDyn<u8>>>> {
        self.read(py)
    }
}

impl VideoCapture {
    fn ask<T: Send>(
        &self,
        py: Python<'_>,
        question: impl FnOnce(&dyn Backend) -> T + Send,
    ) -> PyResult<T> {
        run_locked(py, "VideoCapture", &self.inner, |capture| {
            Ok(question(capture.as_ref()))
        })
    }
}

const CODECS: &[(&str, VideoCodec)] = &[
    ("h264", VideoCodec::H264),
    ("h265", VideoCodec::H265),
    ("vp9", VideoCodec::Vp9),
    ("av1", VideoCodec::Av1),
    ("mpeg4", VideoCodec::Mpeg4),
    ("mjpeg", VideoCodec::MotionJpeg),
    ("ffv1", VideoCodec::Ffv1),
];

/// Writes a video file with the installed program ``ffmpeg``.
///
/// Args:
///     path: the file. Its extension chooses the container: .mp4, .mkv, .webm, .avi. An
///         existing file is replaced.
///     size: (width, height) of the frames. Both must be even for "h264" and "h265".
///     frame_rate: frames per second.
///     codec: "h264", "h265", "vp9", "av1", "mpeg4", "mjpeg", or "ffv1", which loses nothing.
///     quality: constant quality of "h264" and "h265" (0 to 51), "vp9" and "av1" (0 to 63).
///         Lower is better and larger.
///     bitrate: average bits per second, instead of `quality`.
///
/// Raises:
///     RuntimeError: ``ffmpeg`` is missing or has no such encoder.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import video
///     >>> with video.VideoWriter("clip.mp4", (64, 48), 25.0) as writer:  # doctest: +SKIP
///     ...     for i in range(50):
///     ...         writer.write(np.full((48, 64, 3), (5 * i, 0, 0), np.uint8))
#[pyclass(module = "cv_native.video", frozen)]
pub struct VideoWriter {
    inner: Mutex<Box<dyn Sink>>,
    size: (u32, u32),
}

#[pymethods]
impl VideoWriter {
    #[new]
    #[pyo3(signature = (path, size, frame_rate, codec="h264", quality=None, bitrate=None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        size: (u32, u32),
        frame_rate: f64,
        codec: &str,
        quality: Option<u8>,
        bitrate: Option<u64>,
    ) -> PyResult<Self> {
        let (width, height) = checked_size("size", size)?;
        let frame_rate = positive("frame_rate", frame_rate)?;
        let rate = match (quality, bitrate) {
            (Some(_), Some(_)) => {
                return Err(value_error(
                    "bitrate",
                    "cannot be given together with quality",
                ));
            }
            (Some(quality), None) => RateControl::Crf(quality),
            (None, Some(bits)) => {
                RateControl::Bitrate(require("bitrate", bits, bits > 0, "a positive integer")?)
            }
            (None, None) => RateControl::CodecDefault,
        };
        let options = EncoderOptions {
            codec: choice("codec", codec, CODECS)?,
            rate,
            ..Default::default()
        };
        let path = path.to_string_lossy();
        let inner = run(py, "VideoWriter", || {
            Ok(create_video(&path, width, height, frame_rate, &options)?)
        })?;
        Ok(Self {
            inner: Mutex::new(inner),
            size,
        })
    }

    /// Append a frame.
    ///
    /// Args:
    ///     frame: uint8, (H, W) or RGB (H, W, 3).
    fn write(&self, py: Python<'_>, frame: &Bound<'_, PyAny>) -> PyResult<()> {
        let color = frame
            .cast::<PyUntypedArray>()
            .is_ok_and(|a| a.ndim() == 3 && a.shape()[2] != 1);
        let frame = if color {
            Frame::Color(read_rgb("frame", frame)?)
        } else {
            Frame::Gray(Gray::read("frame", frame)?.image)
        };
        let size = match &frame {
            Frame::Color(frame) => frame.dimensions(),
            Frame::Gray(frame) => frame.dimensions(),
        };
        if size != self.size {
            let problem = format!("expected (width, height) {:?}, got {size:?}", self.size);
            return Err(value_error("frame", problem));
        }
        run_locked(py, "VideoWriter.write", &self.inner, |sink| {
            Ok(match &frame {
                Frame::Color(frame) => sink.write_color(frame)?,
                Frame::Gray(frame) => sink.write(frame)?,
            })
        })
    }

    /// Complete the file. It cannot be played before. Nothing can be written afterwards.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        run_locked(py, "VideoWriter.close", &self.inner, |sink| {
            Ok(sink.finish()?)
        })
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (*_error))]
    fn __exit__(&self, py: Python<'_>, _error: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<()> {
        self.close(py)
    }
}

/// `None` at the end of the stream; every other failure stays an error, because a
/// corrupt frame must not look like the end of the video.
fn end_of_stream<T>(frame: std::result::Result<T, VideoError>) -> Result<Option<T>> {
    match frame {
        Ok(frame) => Ok(Some(frame)),
        Err(e) if e.is_end_of_stream() => Ok(None),
        Err(e) => Err(Error::from(e)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VideoCapture>()?;
    m.add_class::<VideoWriter>()?;
    motion::register(m)
}

#[cfg(test)]
mod tests {
    use super::end_of_stream;
    use cv_videoio::VideoError;
    use image::{GrayImage, Luma};

    #[test]
    fn only_the_end_of_the_stream_reads_as_none() {
        let frame = end_of_stream(Ok(GrayImage::from_pixel(1, 1, Luma([7]))));
        assert_eq!(frame.unwrap().unwrap().into_raw(), vec![7]);

        let end_of_stream = end_of_stream::<GrayImage>;
        for end in ["End of stream", "End of sequence"] {
            let read = end_of_stream(Err(VideoError::CaptureFailed(end.into())));
            assert_eq!(read, Ok(None));
        }
        assert!(end_of_stream(Err(VideoError::Backend("corrupt frame".into()))).is_err());
        assert!(end_of_stream(Err(VideoError::CaptureFailed("device error".into()))).is_err());
    }
}
