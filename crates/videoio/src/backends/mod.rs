//! Camera capture backends

#[cfg(all(target_os = "linux", feature = "v4l2"))]
pub mod v4l2;

pub mod ffmpeg_program;
pub mod gif;
pub mod png_sequence;

#[cfg(feature = "ffmpeg")]
pub mod ffmpeg;

#[cfg(feature = "ffmpeg")]
pub use ffmpeg::NativeFfmpegCapture;

pub use ffmpeg_program::{FfmpegProgramCapture, FfmpegProgramWriter};
pub use gif::GifCapture;
pub use png_sequence::{PngSequenceCapture, PngSequenceWriter};

#[cfg(all(target_os = "linux", feature = "v4l2"))]
pub use v4l2::V4L2Capture;

/// Grey as OpenCV's `cvtColor(COLOR_RGB2GRAY)` computes it for 8-bit images
/// (`color.simd_helpers.hpp`): BT.601 weights in 15-bit fixed point. The
/// `image` crate weighs with BT.709 instead.
pub(crate) fn rgb_to_gray(rgb: &image::RgbImage) -> image::GrayImage {
    let mut gray = image::GrayImage::new(rgb.width(), rgb.height());
    for (out, p) in gray.iter_mut().zip(rgb.as_chunks::<3>().0) {
        let sum = 9798 * u32::from(p[0]) + 19235 * u32::from(p[1]) + 3735 * u32::from(p[2]);
        *out = ((sum + (1 << 14)) >> 15) as u8;
    }
    gray
}

/// `index` as a position in `count` frames, where the end is allowed.
pub(crate) fn checked_position(index: u64, count: usize) -> crate::Result<usize> {
    usize::try_from(index)
        .ok()
        .filter(|&i| i <= count)
        .ok_or_else(|| {
            crate::VideoError::InvalidParameters(format!(
                "Frame {index} is past the end of a video of {count} frames"
            ))
        })
}
