#![forbid(unsafe_code)]
//! Video input/output and camera capture
//!
//! This crate provides a unified interface for capturing video from cameras
//! and reading/writing video files.
//!
//! | Source or sink | Needs |
//! | --- | --- |
//! | GIF, folder of images | nothing |
//! | MP4, MKV, WebM, AVI, ... in and out | the `ffmpeg` and `ffprobe` programs at run time |
//! | The same, decoded in this process | feature `ffmpeg` and the FFmpeg libraries |
//! | Linux cameras | feature `v4l2` |
//!
//! A default build links no system library. [`open_video`] and
//! [`create_video`] then start the `ffmpeg` program and exchange plain pictures
//! with it over a pipe, so FFmpeg's licence, which depends on how it was built,
//! stays with that program.
//!
//! Colour frames are RGB, the order of the `image` crate, where OpenCV has BGR.

use image::{GrayImage, RgbImage};
use std::fmt::Debug;
use std::time::Duration;

pub type Result<T> = std::result::Result<T, VideoError>;

#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Backend error: {0}")]
    Backend(String),

    #[error("Invalid parameters: {0}")]
    InvalidParameters(String),

    #[error("Capture failed: {0}")]
    CaptureFailed(String),

    #[error("Core error: {0}")]
    CoreError(#[from] cv_core::Error),
}

impl VideoError {
    /// Whether [`VideoCapture::grab`] failed only because the video is over.
    ///
    /// ```
    /// use cv_videoio::VideoError;
    /// assert!(VideoError::CaptureFailed("End of stream".into()).is_end_of_stream());
    /// assert!(!VideoError::Backend("corrupt frame".into()).is_end_of_stream());
    /// ```
    pub fn is_end_of_stream(&self) -> bool {
        matches!(self, Self::CaptureFailed(m) if m == "End of stream" || m == "End of sequence")
    }
}

/// The error for an operation this source or sink does not have.
fn not_supported(what: &str) -> VideoError {
    VideoError::Backend(format!("{what} is not supported by this backend"))
}

/// Generic interface for video capture devices
///
/// `grab` moves to the next frame and `retrieve` or `retrieve_color` hands out
/// that frame, as often as asked and in either form. The remaining methods
/// have defaults that say "not known" or "not supported", for sources such as
/// cameras.
///
/// # Examples
///
/// ```
/// # let dir = tempfile::tempdir()?;
/// # for i in 0..3u8 {
/// #     let name = dir.path().join(format!("frame_{i}.png"));
/// #     image::RgbImage::from_pixel(4, 2, image::Rgb([i, 0, 9])).save(name).unwrap();
/// # }
/// # let path = dir.path().to_str().unwrap();
/// let mut video = cv_videoio::open_video(path)?;
/// video.seek_frame(1)?;
/// loop {
///     match video.read_color() {
///         Ok(frame) => println!("{:?} {:?}", frame.dimensions(), video.timestamp()),
///         Err(e) if e.is_end_of_stream() => break,
///         Err(e) => return Err(e),
///     }
/// }
/// # Ok::<(), cv_videoio::VideoError>(())
/// ```
pub trait VideoCapture: Send + Debug {
    fn is_opened(&self) -> bool;
    fn grab(&mut self) -> Result<()>;
    fn retrieve(&mut self) -> Result<GrayImage>;
    fn read(&mut self) -> Result<GrayImage> {
        self.grab()?;
        self.retrieve()
    }

    /// The grabbed frame in colour (RGB). A grey source gives equal channels.
    fn retrieve_color(&mut self) -> Result<RgbImage> {
        Err(not_supported("Colour capture"))
    }

    /// [`grab`](Self::grab), then [`retrieve_color`](Self::retrieve_color).
    fn read_color(&mut self) -> Result<RgbImage> {
        self.grab()?;
        self.retrieve_color()
    }

    /// Width and height of the frames as they are handed out, that is, after
    /// a rotation stored in the file. `CAP_PROP_FRAME_WIDTH` and `_HEIGHT`.
    fn frame_size(&self) -> Option<(u32, u32)> {
        None
    }

    /// Average number of frames per second, `CAP_PROP_FPS`. `None` when the
    /// source has no notion of time.
    fn frame_rate(&self) -> Option<f64> {
        None
    }

    /// Number of frames, `CAP_PROP_FRAME_COUNT`. This is what the container
    /// states; when it states nothing the frames of a file are counted, which
    /// reads the whole file once but decodes nothing.
    fn frame_count(&self) -> Option<u64> {
        None
    }

    /// Index of the frame that the next [`grab`](Self::grab) returns, counted
    /// from 0. `CAP_PROP_POS_FRAMES`.
    fn position(&self) -> Option<u64> {
        None
    }

    /// Time at which the grabbed frame is shown, measured from the start of
    /// the video. `CAP_PROP_POS_MSEC`. `None` before the first grab, after a
    /// seek, and for sources without times.
    ///
    /// This is the time stored in the file, so it is right for a variable
    /// frame rate too.
    fn timestamp(&self) -> Option<Duration> {
        None
    }

    /// Make frame `index` the next one that [`grab`](Self::grab) returns.
    ///
    /// Unlike OpenCV's `CAP_PROP_POS_FRAMES`, which derives a time from the
    /// average frame rate, this finds the frame itself. For that, a video file
    /// is read through once, without decoding, at the first call. An index
    /// equal to the number of frames is allowed and leads to the end of the
    /// video. A larger one is an error.
    ///
    /// Afterwards nothing is grabbed until the next `grab`.
    fn seek_frame(&mut self, index: u64) -> Result<()> {
        let _ = index;
        Err(not_supported("Seeking to a frame"))
    }

    /// Make the first frame shown at `time` or later the next one that
    /// [`grab`](Self::grab) returns. `CAP_PROP_POS_MSEC`. A time after the last
    /// frame leads to the end of the video.
    fn seek_time(&mut self, time: Duration) -> Result<()> {
        let _ = time;
        Err(not_supported("Seeking to a time"))
    }
}

/// Generic interface for video writing
pub trait VideoWriter: Send + Debug {
    fn write(&mut self, frame: &GrayImage) -> Result<()>;

    /// Append a colour (RGB) frame.
    fn write_color(&mut self, frame: &RgbImage) -> Result<()> {
        let _ = frame;
        Err(not_supported("Writing colour"))
    }

    /// Complete the file. An encoder holds frames back and most containers
    /// need a trailer, so the file is unusable until this ran. Dropping the
    /// writer does it as well, but cannot report an error.
    ///
    /// Nothing can be written afterwards. A second call does nothing.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

pub mod backends;
mod cameras;
mod encoder;
mod frame_index;

pub use cameras::{CameraInfo, list_cameras};
pub use encoder::{Chroma, EncoderOptions, EncoderPreset, RateControl, VideoCodec};

/// Open a video file
///
/// `path` is a GIF, a folder of PNG or JPEG images, or anything FFmpeg reads.
/// The last needs the feature `ffmpeg` or, without it, the programs `ffmpeg`
/// and `ffprobe` in the search path.
///
/// # Errors
///
/// [`VideoError::Io`] when the file cannot be opened, and
/// [`VideoError::Backend`] when it is not a video or FFmpeg is missing.
pub fn open_video(path: &str) -> Result<Box<dyn VideoCapture>> {
    let p = std::path::Path::new(path);

    // 1. Try Pure Rust GIF
    if let Some(ext) = p.extension()
        && ext.to_string_lossy().to_lowercase() == "gif"
    {
        let cap = backends::GifCapture::new(path)?;
        return Ok(Box::new(cap));
    }

    // 2. Try Pure Rust Image Sequence (Directory)
    if p.is_dir() {
        let cap = backends::PngSequenceCapture::new(path)?;
        return Ok(Box::new(cap));
    }

    // 3. Try FFmpeg if enabled. Its error, when there is one, is what the
    //    caller needs: reporting the fallback message below instead would tell
    //    them to enable a feature that is already enabled. Without the feature,
    //    the FFmpeg programs do the same if they are installed.
    #[cfg(feature = "ffmpeg")]
    let reason = match backends::NativeFfmpegCapture::new(path) {
        Ok(cap) => return Ok(Box::new(cap)),
        Err(e) => format!("FFmpeg could not open '{}': {}", path, e),
    };
    #[cfg(not(feature = "ffmpeg"))]
    let reason = if backends::FfmpegProgramCapture::is_available() {
        return Ok(Box::new(backends::FfmpegProgramCapture::new(path)?));
    } else {
        "Could not open video. Supported Pure Rust formats: GIF, Image Sequence (Dir). \
         Install the ffmpeg and ffprobe programs or enable the 'ffmpeg' feature for MP4/AVI support."
            .to_string()
    };

    // 4. Failure
    Err(VideoError::Backend(reason))
}

/// Create an encoded video file of `width` x `height` frames at `frame_rate`
/// frames per second, with the `ffmpeg` program.
///
/// The extension of `path` chooses the container (`.mp4`, `.mkv`, `.webm`,
/// `.avi`, ...). An existing file is replaced at the first written frame.
///
/// # Errors
///
/// See [`FfmpegProgramWriter::new`](backends::FfmpegProgramWriter::new).
///
/// # Examples
///
/// ```no_run
/// use cv_videoio::{EncoderOptions, RateControl, VideoCodec, create_video};
///
/// let options = EncoderOptions {
///     codec: VideoCodec::H264,
///     rate: RateControl::Crf(20),
///     key_frame_interval: Some(50),
///     ..Default::default()
/// };
/// let mut video = create_video("out.mp4", 640, 480, 25.0, &options)?;
/// for i in 0..100u8 {
///     video.write_color(&image::RgbImage::from_pixel(640, 480, image::Rgb([i, 0, 0])))?;
/// }
/// video.finish()?;
/// # Ok::<(), cv_videoio::VideoError>(())
/// ```
pub fn create_video(
    path: &str,
    width: u32,
    height: u32,
    frame_rate: f64,
    options: &EncoderOptions,
) -> Result<Box<dyn VideoWriter>> {
    Ok(Box::new(backends::FfmpegProgramWriter::new(
        path, width, height, frame_rate, options,
    )?))
}

/// Open a camera device
pub fn open_camera(_path: &str, _width: u32, _height: u32) -> Result<Box<dyn VideoCapture>> {
    #[cfg(all(target_os = "linux", feature = "v4l2"))]
    {
        let mut cap = backends::V4L2Capture::new(_path)?;
        cap.start_stream(_width, _height)?;
        Ok(Box::new(cap))
    }
    #[cfg(not(all(target_os = "linux", feature = "v4l2")))]
    {
        Err(VideoError::Backend(
            "Camera backend disabled or not supported on this platform.".to_string(),
        ))
    }
}
