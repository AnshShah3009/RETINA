//! What an encoded video file should be like, and the FFmpeg arguments for it.

use crate::{Result, VideoError};

/// Compression format of a video file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum VideoCodec {
    /// H.264, played by almost everything.
    #[default]
    H264,
    /// H.265 (HEVC), smaller files than H.264.
    H265,
    /// VP9, for WebM.
    Vp9,
    /// AV1, the smallest files.
    Av1,
    /// MPEG-4 part 2, for old players.
    Mpeg4,
    /// Every frame on its own as a JPEG.
    MotionJpeg,
    /// Lossless: the RGB values read back are those written.
    Ffv1,
}

/// How large, and so how good, the encoded video becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RateControl {
    /// A constant quality that suits the codec.
    #[default]
    CodecDefault,
    /// Average bits per second, `VIDEOWRITER_PROP_BITRATE`.
    Bitrate(u64),
    /// Constant rate factor, `VIDEOWRITER_PROP_CRF`: constant quality, where
    /// lower is better and larger. 0 to 51 for H.264 and H.265, 0 to 63 for
    /// VP9 and AV1. The other codecs have none.
    Crf(u8),
}

/// How much time an H.264 or H.265 encoder may spend to make the file smaller,
/// `VIDEOWRITER_PROP_PRESET`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderPreset {
    UltraFast,
    SuperFast,
    VeryFast,
    Faster,
    Fast,
    Medium,
    Slow,
    Slower,
    VerySlow,
    Placebo,
}

/// Resolution at which the colour of a frame is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Chroma {
    /// Half the width and height (4:2:0). Every player reads it. H.264 and
    /// H.265 then need an even width and height.
    #[default]
    Half,
    /// Full resolution (4:4:4), for thin coloured lines and for odd sizes. Many
    /// hardware players cannot show it.
    Full,
}

/// Options of [`create_video`](crate::create_video).
///
/// # Examples
///
/// ```
/// use cv_videoio::{EncoderOptions, RateControl};
/// let options = EncoderOptions {
///     rate: RateControl::Bitrate(2_000_000),
///     key_frame_interval: Some(25),
///     ..Default::default()
/// };
/// assert_eq!(options.codec, cv_videoio::VideoCodec::H264);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncoderOptions {
    pub codec: VideoCodec,
    pub rate: RateControl,
    /// Largest distance between key frames, `VIDEOWRITER_PROP_GOP_SIZE`. A
    /// small one makes seeking fast and the file larger. 1 makes every frame a
    /// key frame. `None` leaves it to the encoder.
    pub key_frame_interval: Option<u32>,
    /// H.264 and H.265 only.
    pub preset: Option<EncoderPreset>,
    /// Ignored by [`VideoCodec::Ffv1`], which stores RGB.
    pub chroma: Chroma,
}

impl EncoderPreset {
    fn name(self) -> &'static str {
        match self {
            Self::UltraFast => "ultrafast",
            Self::SuperFast => "superfast",
            Self::VeryFast => "veryfast",
            Self::Faster => "faster",
            Self::Fast => "fast",
            Self::Medium => "medium",
            Self::Slow => "slow",
            Self::Slower => "slower",
            Self::VerySlow => "veryslow",
            Self::Placebo => "placebo",
        }
    }
}

impl VideoCodec {
    /// FFmpeg encoders for this format, best first. All run on the CPU: a
    /// hardware encoder would occupy a graphics card nobody asked for.
    fn encoders(self) -> &'static [&'static str] {
        match self {
            Self::H264 => &["libx264", "libopenh264"],
            Self::H265 => &["libx265"],
            Self::Vp9 => &["libvpx-vp9"],
            Self::Av1 => &["libsvtav1", "libaom-av1"],
            Self::Mpeg4 => &["mpeg4"],
            Self::MotionJpeg => &["mjpeg"],
            Self::Ffv1 => &["ffv1"],
        }
    }
}

fn invalid<T>(message: String) -> Result<T> {
    Err(VideoError::InvalidParameters(message))
}

impl EncoderOptions {
    /// Check the options for frames of `width` x `height`, pick the first
    /// encoder for which `is_available` holds, and give the FFmpeg output
    /// arguments for it.
    pub(crate) fn ffmpeg_arguments(
        &self,
        width: u32,
        height: u32,
        is_available: impl Fn(&str) -> bool,
    ) -> Result<Vec<String>> {
        let codec = self.codec;
        let Some(&encoder) = codec.encoders().iter().find(|e| is_available(e)) else {
            return Err(VideoError::Backend(format!(
                "The installed ffmpeg has no encoder for {codec:?} (looked for {})",
                codec.encoders().join(", ")
            )));
        };
        let is_x26x = matches!(encoder, "libx264" | "libx265");
        let mut args: Vec<String> = vec!["-c:v".into(), encoder.into()];
        let mut add = |name: &str, value: &dyn ToString| {
            args.push(name.into());
            args.push(value.to_string());
        };

        match self.rate {
            RateControl::CodecDefault => {
                // FFmpeg falls back to 200 kbit/s for these two.
                if matches!(codec, VideoCodec::Mpeg4 | VideoCodec::MotionJpeg) {
                    add("-q:v", &3);
                }
            }
            RateControl::Bitrate(0) => return invalid("The bitrate must not be 0".into()),
            RateControl::Bitrate(_) if codec == VideoCodec::Ffv1 => {
                return invalid("Ffv1 is lossless and takes no bitrate".into());
            }
            RateControl::Bitrate(bits) => add("-b:v", &bits),
            RateControl::Crf(crf) => {
                let largest = match encoder {
                    "libx264" | "libx265" => 51,
                    "libvpx-vp9" | "libsvtav1" | "libaom-av1" => 63,
                    _ => return invalid(format!("The encoder {encoder} has no CRF")),
                };
                if crf > largest {
                    return invalid(format!(
                        "CRF {crf} is above {largest}, the most of {encoder}"
                    ));
                }
                add("-crf", &crf);
                // Without this, the CRF only caps the quality of an average bitrate.
                if matches!(encoder, "libvpx-vp9" | "libaom-av1") {
                    add("-b:v", &0);
                }
            }
        }
        match self.key_frame_interval {
            Some(n) if n == 0 || i32::try_from(n).is_err() => {
                return invalid(format!("A key frame interval of {n} is out of range"));
            }
            Some(n) => add("-g", &n),
            None => {}
        }
        match self.preset {
            Some(preset) if is_x26x => add("-preset", &preset.name()),
            Some(_) => return invalid(format!("The encoder {encoder} has no presets")),
            None => {}
        }

        if codec == VideoCodec::Ffv1 {
            add("-pix_fmt", &"bgr0");
            return Ok(args);
        }
        if codec == VideoCodec::H264 || codec == VideoCodec::H265 {
            let odd = !width.is_multiple_of(2) || !height.is_multiple_of(2);
            if odd && self.chroma == Chroma::Half {
                return invalid(format!(
                    "{codec:?} with Chroma::Half needs an even width and height, not \
                     {width}x{height}; pad the frames or use Chroma::Full"
                ));
            }
        }
        let format = match self.chroma {
            Chroma::Half => "yuv420p",
            Chroma::Full if matches!(encoder, "mpeg4" | "libsvtav1" | "libopenh264") => {
                return invalid(format!("The encoder {encoder} has no Chroma::Full"));
            }
            Chroma::Full => "yuv444p",
        };
        // BT.601 is what a reader assumes that ignores the label, and the label
        // tells the others. Without it players take HD video for BT.709 and
        // shift the colours. JPEG uses the full range of values.
        let range = if codec == VideoCodec::MotionJpeg {
            "pc"
        } else {
            "tv"
        };
        add(
            "-vf",
            &format!("scale=out_color_matrix=bt601:out_range={range},format={format}"),
        );
        add("-colorspace", &"smpte170m");
        add("-color_range", &range);
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(options: EncoderOptions, w: u32, h: u32) -> Result<String> {
        options
            .ffmpeg_arguments(w, h, |_| true)
            .map(|a| a.join(" "))
    }

    fn rate(codec: VideoCodec, rate: RateControl) -> Result<String> {
        let options = EncoderOptions {
            codec,
            rate,
            ..Default::default()
        };
        arguments(options, 64, 48)
    }

    #[test]
    fn options_reach_the_encoder() {
        let options = EncoderOptions {
            rate: RateControl::Crf(18),
            key_frame_interval: Some(12),
            preset: Some(EncoderPreset::VeryFast),
            ..Default::default()
        };
        let args = arguments(options, 64, 48).unwrap();
        assert!(
            args.starts_with("-c:v libx264 -crf 18 -g 12 -preset veryfast -vf "),
            "{args}"
        );
        let args = rate(VideoCodec::Vp9, RateControl::Crf(63)).unwrap();
        assert!(args.contains("-crf 63 -b:v 0"), "{args}");
        let args = rate(VideoCodec::Mpeg4, RateControl::Bitrate(5000)).unwrap();
        assert!(
            args.contains("-b:v 5000") && !args.contains("-q:v"),
            "{args}"
        );
    }

    #[test]
    fn options_an_encoder_does_not_have_are_errors() {
        use RateControl::{Bitrate, Crf};
        for (codec, control) in [
            (VideoCodec::H264, Crf(52)),
            (VideoCodec::Av1, Crf(64)),
            (VideoCodec::Mpeg4, Crf(20)),
            (VideoCodec::MotionJpeg, Crf(20)),
            (VideoCodec::Ffv1, Crf(0)),
            (VideoCodec::Ffv1, Bitrate(1000)),
            (VideoCodec::H264, Bitrate(0)),
        ] {
            assert!(
                matches!(rate(codec, control), Err(VideoError::InvalidParameters(_))),
                "{codec:?} {control:?}"
            );
        }
        for key_frame_interval in [Some(0), Some(u32::MAX)] {
            let options = EncoderOptions {
                key_frame_interval,
                ..Default::default()
            };
            assert!(arguments(options, 64, 48).is_err());
        }
        let options = EncoderOptions {
            codec: VideoCodec::Vp9,
            preset: Some(EncoderPreset::Fast),
            ..Default::default()
        };
        assert!(arguments(options, 64, 48).is_err());
    }

    #[test]
    fn odd_sizes_need_full_chroma_with_h264() {
        let mut options = EncoderOptions::default();
        assert!(arguments(options, 63, 48).is_err());
        assert!(arguments(options, 64, 47).is_err());
        options.chroma = Chroma::Full;
        assert!(arguments(options, 63, 47).is_ok());
        options.chroma = Chroma::Half;
        options.codec = VideoCodec::Vp9;
        assert!(arguments(options, 63, 47).is_ok());
    }

    #[test]
    fn the_first_installed_encoder_is_used() {
        let options = EncoderOptions::default();
        let args = options.ffmpeg_arguments(64, 48, |e| e == "libopenh264");
        assert_eq!(args.unwrap()[1], "libopenh264");
        let none = options.ffmpeg_arguments(64, 48, |_| false);
        assert!(matches!(none, Err(VideoError::Backend(_))));
    }
}
