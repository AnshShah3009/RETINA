//! `cv_native.video`: reading video (cv-videoio).

use std::sync::{Mutex, PoisonError};

use cv_videoio::{VideoCapture as Backend, VideoError, open_video};
use numpy::PyArray2;
use pyo3::prelude::*;

use crate::errors::{Error, Result};
use crate::helpers::{gray_to_py, run};

/// Reads the frames of a video as gray images.
///
/// Args:
///     path: a GIF file, a directory with an image sequence, or any other
///         video file. The last needs the programs ``ffmpeg`` and ``ffprobe``.
///
/// Raises:
///     OSError: the file cannot be read.
///     RuntimeError: the file is not a video, or a program is missing.
///
/// Iterating yields the remaining frames.
///
/// Example:
///     >>> from cv_native import video
///     >>> capture = video.VideoCapture("clip.gif")  # doctest: +SKIP
///     >>> for frame in capture:  # doctest: +SKIP
///     ...     print(frame.shape)
#[pyclass(module = "cv_native.video")]
pub struct VideoCapture {
    /// The lock makes the type `Sync`, so that any Python thread may use it.
    inner: Mutex<Box<dyn Backend>>,
}

#[pymethods]
impl VideoCapture {
    #[new]
    fn new(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let path = path.to_string_lossy();
        let inner = run(py, "VideoCapture", || Ok(open_video(&path)?))?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Read the next frame.
    ///
    /// Returns:
    ///     The frame, (H, W) uint8, or None at the end of the video.
    fn read<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<u8>>>> {
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        run(py, "VideoCapture.read", || end_of_stream(inner.read()))?
            .map(|frame| gray_to_py(py, frame))
            .transpose()
    }

    /// Return whether the video is open.
    fn is_opened(&mut self) -> bool {
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        inner.is_opened()
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<u8>>>> {
        self.read(py)
    }
}

/// `None` at the end of the stream; every other failure stays an error, because a
/// corrupt frame must not look like the end of the video.
fn end_of_stream(
    frame: std::result::Result<image::GrayImage, VideoError>,
) -> Result<Option<image::GrayImage>> {
    match frame {
        Ok(frame) => Ok(Some(frame)),
        Err(e) if e.is_end_of_stream() => Ok(None),
        Err(e) => Err(Error::from(e)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VideoCapture>()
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

        for end in ["End of stream", "End of sequence"] {
            let read = end_of_stream(Err(VideoError::CaptureFailed(end.into())));
            assert_eq!(read, Ok(None));
        }
        assert!(end_of_stream(Err(VideoError::Backend("corrupt frame".into()))).is_err());
        assert!(end_of_stream(Err(VideoError::CaptureFailed("device error".into()))).is_err());
    }
}
