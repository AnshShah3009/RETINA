use crate::{Result, VideoCapture, VideoError};
use image::{AnimationDecoder, DynamicImage, GrayImage, RgbImage};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Duration;

pub struct GifCapture {
    frames: Vec<image::Frame>,
    /// Time at which each frame appears, and at the end that of the whole GIF.
    times: Vec<Duration>,
    /// Index of the next frame [`VideoCapture::grab`] will decode.
    next_idx: usize,
    /// Index of the frame of the last successful grab. `retrieve` returns it
    /// and does not advance.
    grabbed: Option<usize>,
}

impl std::fmt::Debug for GifCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GifCapture")
            .field("frame_count", &self.frames.len())
            .field("next_idx", &self.next_idx)
            .field("has_grabbed", &self.grabbed.is_some())
            .finish()
    }
}

impl GifCapture {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path).map_err(VideoError::Io)?;
        let reader = BufReader::new(file);
        let decoder = image::codecs::gif::GifDecoder::new(reader)
            .map_err(|e| VideoError::Backend(format!("Failed to decode GIF: {}", e)))?;

        let frames = decoder
            .into_frames()
            .collect_frames()
            .map_err(|e| VideoError::Backend(format!("Failed to collect frames: {}", e)))?;

        if frames.is_empty() {
            return Err(VideoError::Backend("GIF contains no frames".to_string()));
        }

        let mut times = vec![Duration::ZERO];
        for frame in &frames {
            let shown = Duration::from(frame.delay());
            times.push(times[times.len() - 1].saturating_add(shown));
        }

        Ok(Self {
            frames,
            times,
            next_idx: 0,
            grabbed: None,
        })
    }

    /// The grabbed frame. GIF transparency is ignored.
    fn grabbed(&self) -> Result<DynamicImage> {
        self.grabbed
            .and_then(|i| self.frames.get(i))
            .map(|frame| DynamicImage::ImageRgba8(frame.buffer().clone()))
            .ok_or_else(|| VideoError::CaptureFailed("No frame grabbed".to_string()))
    }
}

impl VideoCapture for GifCapture {
    fn is_opened(&self) -> bool {
        !self.frames.is_empty()
    }

    /// Advance to the next frame and keep it. A second grab without
    /// `retrieve` replaces that frame, so two grabs then one retrieve skip
    /// a frame. OpenCV's contract, matching the FFmpeg backend.
    fn grab(&mut self) -> Result<()> {
        if self.next_idx >= self.frames.len() {
            return Err(VideoError::CaptureFailed("End of stream".to_string()));
        }
        self.grabbed = Some(self.next_idx);
        self.next_idx += 1;
        Ok(())
    }

    /// Return the frame from the last successful `grab`. Does not advance.
    fn retrieve(&mut self) -> Result<GrayImage> {
        Ok(self.grabbed()?.into_luma8())
    }

    fn retrieve_color(&mut self) -> Result<RgbImage> {
        Ok(self.grabbed()?.into_rgb8())
    }

    fn frame_size(&self) -> Option<(u32, u32)> {
        self.frames.first().map(|f| f.buffer().dimensions())
    }

    /// The average over the whole GIF, `None` when no frame states a delay.
    fn frame_rate(&self) -> Option<f64> {
        let total = self.times.last()?.as_secs_f64();
        (total > 0.0).then(|| self.frames.len() as f64 / total)
    }

    fn frame_count(&self) -> Option<u64> {
        Some(self.frames.len() as u64)
    }

    fn position(&self) -> Option<u64> {
        Some(self.next_idx as u64)
    }

    fn timestamp(&self) -> Option<Duration> {
        self.grabbed.map(|i| self.times[i])
    }

    fn seek_frame(&mut self, index: u64) -> Result<()> {
        self.next_idx = super::checked_position(index, self.frames.len())?;
        self.grabbed = None;
        Ok(())
    }

    fn seek_time(&mut self, time: Duration) -> Result<()> {
        let starts = &self.times[..self.frames.len()];
        self.next_idx = starts.partition_point(|&t| t < time);
        self.grabbed = None;
        Ok(())
    }
}
