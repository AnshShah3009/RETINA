//! Encoded video through the `ffmpeg` and `ffprobe` programs.
//!
//! Nothing is linked: the programs run as separate processes and hand over raw
//! RGB pictures through a pipe. They are looked up in the search path at the
//! first use.

use crate::frame_index::FrameIndex;
use crate::{EncoderOptions, Result, VideoCapture, VideoError, VideoWriter, not_supported};
use image::buffer::ConvertBuffer;
use image::{GrayImage, RgbImage};
use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::OnceLock;
use std::thread::JoinHandle;
use std::time::Duration;

/// Seeking forward by at most this many frames decodes them instead of
/// starting `ffmpeg` again, which takes some tens of milliseconds.
const MAX_FRAMES_TO_SKIP: u64 = 16;

/// Bytes of an error output that are kept for a message.
const MAX_MESSAGE: usize = 4096;

/// Major version of the installed `ffmpeg`, `None` unless `ffprobe` is there
/// too. A build from the development branch has no number and counts as newest.
fn installed_version() -> Option<u32> {
    static VERSION: OnceLock<Option<u32>> = OnceLock::new();
    *VERSION.get_or_init(|| {
        output_of(Command::new("ffprobe").arg("-version")).ok()?;
        let text = output_of(Command::new("ffmpeg").arg("-version")).ok()?;
        Some(major_version(&text))
    })
}

/// `7` for `ffmpeg version n7.1.1 Copyright ...`.
fn major_version(text: &str) -> u32 {
    text.strip_prefix("ffmpeg version ")
        .map(|t| t.trim_start_matches('n'))
        .and_then(|t| t.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|t| t.parse().ok())
        .unwrap_or(u32::MAX)
}

fn has_encoder(name: &str) -> bool {
    static ENCODERS: OnceLock<HashSet<String>> = OnceLock::new();
    ENCODERS
        .get_or_init(|| {
            // Lines like ` V....D libx264   libx264 H.264 / AVC ...`.
            output_of(Command::new("ffmpeg").args(["-v", "error", "-encoders"]))
                .unwrap_or_default()
                .lines()
                .filter_map(|line| line.split_whitespace().nth(1).map(str::to_owned))
                .collect()
        })
        .contains(name)
}

fn output_of(command: &mut Command) -> Result<String> {
    let output = command
        .stdin(Stdio::null())
        .output()
        .map_err(VideoError::Io)?;
    if !output.status.success() {
        let end = output.stderr.len().min(MAX_MESSAGE);
        let message = String::from_utf8_lossy(&output.stderr[..end]);
        return Err(VideoError::Backend(message.trim().to_string()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// A path as FFmpeg must be given it: without the prefix, names such as
/// `-y.mp4` or `concat:a` would mean something else.
fn file_argument(path: &Path) -> OsString {
    let mut argument = OsString::from("file:");
    argument.push(path);
    argument
}

/// A running `ffmpeg` whose error output is collected, so that it can neither
/// block on it nor write into the terminal of the caller.
#[derive(Debug)]
struct Program {
    child: Child,
    errors: Option<JoinHandle<Vec<u8>>>,
}

impl Program {
    fn start(command: &mut Command) -> Result<Self> {
        let mut child = command
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| VideoError::Backend(format!("Could not start ffmpeg: {e}")))?;
        let errors = child.stderr.take().map(|mut pipe| {
            std::thread::spawn(move || {
                let mut kept = Vec::new();
                let mut chunk = [0u8; 1024];
                while let Ok(n @ 1..) = pipe.read(&mut chunk) {
                    let room = MAX_MESSAGE.saturating_sub(kept.len());
                    kept.extend_from_slice(&chunk[..n.min(room)]);
                }
                kept
            })
        });
        Ok(Self { child, errors })
    }

    /// Wait for the end and give the error output if it failed.
    fn wait(mut self) -> std::result::Result<(), String> {
        // Closes a pipe that `ffmpeg` might still be reading.
        drop(self.child.stdin.take());
        let status = self.child.wait().map_err(|e| e.to_string())?;
        let errors = self.errors.take().and_then(|t| t.join().ok());
        if status.success() {
            return Ok(());
        }
        let errors = errors.unwrap_or_default();
        Err(match String::from_utf8_lossy(&errors).trim() {
            "" => format!("ffmpeg ended with {status}"),
            text => text.to_string(),
        })
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        // Both fail only when the process is already gone. Without the wait it
        // would stay behind as a zombie.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Facts about the video stream, from `ffprobe`.
#[derive(Debug, Clone, PartialEq)]
struct StreamInfo {
    /// After the rotation that the file asks for.
    width: u32,
    height: u32,
    frame_rate: Option<f64>,
    frames: Option<u64>,
    time_base: (i32, i32),
    /// Frames may be shown in another order than decoded.
    has_b_frames: bool,
    /// The container lists its key frames by display time.
    has_key_frame_list: bool,
    /// Seconds; `-ss` counts from here.
    container_start: f64,
}

impl StreamInfo {
    /// Parse `ffprobe -of flat`, that is, lines like
    /// `streams.stream.0.avg_frame_rate="30000/1001"`.
    fn parse(text: &str) -> Option<Self> {
        let field = |name: &str| {
            text.lines().find_map(|line| {
                let (key, value) = line.split_once('=')?;
                key.ends_with(name).then(|| value.trim().trim_matches('"'))
            })
        };
        let ratio = |name: &str| -> Option<(i32, i32)> {
            let (num, den) = field(name)?.split_once('/')?;
            Some((num.parse().ok()?, den.parse().ok()?))
        };
        let rate = |name: &str| {
            ratio(name)
                .filter(|&(num, den)| num > 0 && den > 0)
                .map(|(num, den)| f64::from(num) / f64::from(den))
        };
        let mut width = field(".width")?.parse().ok()?;
        let mut height = field(".height")?.parse().ok()?;
        // ffmpeg turns the frames upright itself, so only the size matters.
        let rotation: f64 = field(".rotation")
            .and_then(|r| r.parse().ok())
            .unwrap_or(0.0);
        if (rotation.abs() % 180.0 - 90.0).abs() < 1.0 {
            std::mem::swap(&mut width, &mut height);
        }
        (width > 0 && height > 0).then_some(Self {
            width,
            height,
            frame_rate: rate(".avg_frame_rate").or_else(|| rate(".r_frame_rate")),
            frames: field(".nb_frames")
                .and_then(|n| n.parse().ok())
                .filter(|&n| n > 0),
            time_base: ratio(".time_base").unwrap_or((0, 1)),
            has_b_frames: field(".has_b_frames").is_some_and(|n| n != "0"),
            has_key_frame_list: field("format.format_name").is_some_and(|f| {
                f.split(',')
                    .any(|f| matches!(f, "mp4" | "matroska" | "avi"))
            }),
            container_start: field("format.start_time")
                .and_then(|t| t.parse().ok())
                .unwrap_or(0.0),
        })
    }
}

/// Reads any video that the installed `ffmpeg` reads, without linking to it.
///
/// Frames are decoded ahead by a separate process while the caller works on
/// earlier ones. They arrive in RGB; [`retrieve`](VideoCapture::retrieve)
/// weighs the channels as OpenCV's `cvtColor` does. Rotation and colour matrix
/// stored in the file are honoured.
///
/// The first call of [`timestamp`](VideoCapture::timestamp),
/// [`seek_frame`](VideoCapture::seek_frame) or
/// [`seek_time`](VideoCapture::seek_time) lets `ffprobe` list the frames of the
/// file. It has to read all of it for that. A network stream (`path` with
/// `://`) has no such list, and these are not available.
///
/// A seek starts at the key frame before the target in MP4, MOV, MKV, WebM and
/// most AVI files. In other containers, such as MPEG-TS, `ffmpeg` cannot be
/// relied on to hit the frame, so everything before it is decoded.
///
/// # Examples
///
/// ```no_run
/// use cv_videoio::{VideoCapture, backends::FfmpegProgramCapture};
/// let mut video = FfmpegProgramCapture::new("clip.mp4")?;
/// video.seek_time(std::time::Duration::from_secs(5))?;
/// let frame = video.read_color()?;
/// # Ok::<(), cv_videoio::VideoError>(())
/// ```
#[derive(Debug)]
pub struct FfmpegProgramCapture {
    source: OsString,
    /// Not a network stream, so it ends and can be read twice.
    is_file: bool,
    info: StreamInfo,
    index: OnceLock<Option<FrameIndex>>,
    decoder: Option<(Program, ChildStdout)>,
    /// Index of the frame the next grab returns.
    next: u64,
    ended: bool,
    frame: RgbImage,
    grabbed: bool,
}

impl FfmpegProgramCapture {
    /// Whether both programs can be started.
    pub fn is_available() -> bool {
        installed_version().is_some()
    }

    /// Open a file or a URL.
    ///
    /// # Errors
    ///
    /// [`VideoError::Io`] when the file cannot be read, and
    /// [`VideoError::Backend`] when FFmpeg is not installed or finds no video.
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let is_file = !path.to_str().is_some_and(|p| p.contains("://"));
        let source = if is_file {
            std::fs::File::open(path).map_err(VideoError::Io)?;
            file_argument(path)
        } else {
            path.as_os_str().to_owned()
        };
        if !Self::is_available() {
            return Err(VideoError::Backend(
                "The programs ffmpeg and ffprobe are not in the search path".to_string(),
            ));
        }
        let entries = "stream=width,height,avg_frame_rate,r_frame_rate,time_base,nb_frames,has_b_frames\
                       :stream_side_data=rotation:format=start_time,format_name";
        let text = probe(&source, entries, "flat")?;
        let info = StreamInfo::parse(&text).ok_or_else(|| {
            VideoError::Backend(format!("No video stream found in '{}'", path.display()))
        })?;
        Ok(Self {
            source,
            is_file,
            frame: RgbImage::new(info.width, info.height),
            info,
            index: OnceLock::new(),
            decoder: None,
            next: 0,
            ended: false,
            grabbed: false,
        })
    }

    fn index(&self) -> Option<&FrameIndex> {
        self.index
            .get_or_init(|| {
                if !self.is_file {
                    return None;
                }
                let text = probe(&self.source, "packet=pts,dts,flags", "csv=p=0").ok()?;
                let packets = text.lines().filter_map(|line| {
                    let mut fields = line.split(',');
                    let (pts, dts, flags) = (fields.next()?, fields.next()?, fields.next()?);
                    // Outside the part of the file that is to be shown: ffmpeg
                    // decodes but does not return these.
                    (!flags.contains('D')).then(|| (pts.parse().ok(), dts.parse().ok()))
                });
                FrameIndex::new(packets, self.info.time_base)
            })
            .as_ref()
    }

    fn index_for_seeking(&self) -> Result<&FrameIndex> {
        self.index()
            .ok_or_else(|| not_supported("Seeking in a source without frame times"))
    }

    /// Whether `ffmpeg` finds a frame by its time. If not, the frames before
    /// the wanted one are decoded as well.
    ///
    /// In a container without a list of key frames, such as MPEG-TS, it may
    /// start after the wanted frame without saying so. In an AVI with B-frames
    /// it guesses times that are off by a frame or more.
    fn can_start_anywhere(&self) -> Result<bool> {
        let index = self.index_for_seeking()?;
        let guesses_times = index.uses_decoding_times() && self.info.has_b_frames;
        Ok(self.info.has_key_frame_list && !guesses_times)
    }

    /// Start `ffmpeg` so that its first frame is `self.next`.
    fn start_decoder(&self) -> Result<(Program, ChildStdout)> {
        let mut command = Command::new("ffmpeg");
        command.args(["-nostdin", "-v", "error"]);
        if self.next > 0 {
            let index = self.index_for_seeking()?;
            let next = self.next as usize;
            let (Some(before), Some(target)) = (index.ticks(next - 1), index.ticks(next)) else {
                return Err(end_of_stream());
            };
            // Half way from the frame before, so that rounding cannot matter.
            let (num, den) = self.info.time_base;
            let middle = (before as f64 + target as f64) / 2.0 * f64::from(num) / f64::from(den);
            let offset = (middle - self.info.container_start).max(0.0);
            command.args(["-ss", &format!("{offset:.6}")]);
        }
        command.arg("-i").arg(&self.source);
        // Every frame once: the default repeats and drops some to reach a
        // constant rate.
        command.args(if installed_version().is_some_and(|v| v < 6) {
            ["-vsync", "passthrough"]
        } else {
            ["-fps_mode", "passthrough"]
        });
        let size = format!("{}x{}", self.info.width, self.info.height);
        command
            .args(["-map", "0:V:0", "-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args(["-s", &size, "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped());
        let mut program = Program::start(&mut command)?;
        let pipe = program
            .child
            .stdout
            .take()
            .ok_or_else(|| VideoError::Backend("ffmpeg has no output pipe".to_string()))?;
        Ok((program, pipe))
    }

    fn jump_to(&mut self, index: usize, count: usize) -> Result<()> {
        let index = index as u64;
        self.grabbed = false;
        self.ended = index >= count as u64;
        if self.ended {
            self.decoder = None;
            self.next = index;
            return Ok(());
        }
        let near = self.next..=self.next + MAX_FRAMES_TO_SKIP;
        if self.decoder.is_none() || !near.contains(&index) {
            self.decoder = None;
            self.next = if self.can_start_anywhere()? { index } else { 0 };
        }
        while self.next < index {
            self.grab()?;
        }
        self.grabbed = false;
        Ok(())
    }
}

fn end_of_stream() -> VideoError {
    VideoError::CaptureFailed("End of stream".to_string())
}

fn probe(source: &OsStr, entries: &str, format: &str) -> Result<String> {
    // `V` leaves out cover pictures, which `v` counts as video.
    output_of(
        Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "V:0"])
            .args(["-show_entries", entries, "-of", format, "-i"])
            .arg(source),
    )
}

/// Fill `buffer`, or stop early at the end of the input.
fn read_up_to(pipe: &mut impl Read, buffer: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match pipe.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

impl VideoCapture for FfmpegProgramCapture {
    fn is_opened(&self) -> bool {
        true
    }

    fn grab(&mut self) -> Result<()> {
        if self.ended {
            return Err(end_of_stream());
        }
        let (program, mut pipe) = match self.decoder.take() {
            Some(decoder) => decoder,
            None => self.start_decoder()?,
        };
        let buffer: &mut [u8] = &mut self.frame;
        let expected = buffer.len();
        let got = read_up_to(&mut pipe, buffer).map_err(VideoError::Io)?;
        if got == expected {
            self.decoder = Some((program, pipe));
            self.next += 1;
            self.grabbed = true;
            return Ok(());
        }
        self.ended = true;
        // The last frame can still be retrieved unless it was overwritten.
        self.grabbed &= got == 0;
        match program.wait() {
            Err(message) => Err(VideoError::CaptureFailed(message)),
            Ok(()) if got > 0 => Err(VideoError::CaptureFailed(
                "ffmpeg ended in the middle of a frame".to_string(),
            )),
            Ok(()) => Err(end_of_stream()),
        }
    }

    fn retrieve(&mut self) -> Result<GrayImage> {
        if !self.grabbed {
            return Err(VideoError::CaptureFailed("No frame grabbed".to_string()));
        }
        Ok(super::rgb_to_gray(&self.frame))
    }

    fn retrieve_color(&mut self) -> Result<RgbImage> {
        if !self.grabbed {
            return Err(VideoError::CaptureFailed("No frame grabbed".to_string()));
        }
        Ok(self.frame.clone())
    }

    fn frame_size(&self) -> Option<(u32, u32)> {
        Some((self.info.width, self.info.height))
    }

    fn frame_rate(&self) -> Option<f64> {
        self.info.frame_rate
    }

    fn frame_count(&self) -> Option<u64> {
        self.info
            .frames
            .or_else(|| self.index().map(|i| i.len() as u64))
    }

    fn position(&self) -> Option<u64> {
        Some(self.next)
    }

    fn timestamp(&self) -> Option<Duration> {
        let current = self.grabbed.then(|| self.next.checked_sub(1))??;
        self.index()?.time(current as usize)
    }

    fn seek_frame(&mut self, index: u64) -> Result<()> {
        let count = self.index_for_seeking()?.len();
        self.jump_to(super::checked_position(index, count)?, count)
    }

    fn seek_time(&mut self, time: Duration) -> Result<()> {
        let frames = self.index_for_seeking()?;
        let (index, count) = (frames.at_or_after(time), frames.len());
        self.jump_to(index, count)
    }
}

/// Encodes a video file with the installed `ffmpeg`, without linking to it.
///
/// Encoding runs in a separate process next to the caller. Call
/// [`finish`](VideoWriter::finish) at the end to learn whether the file is
/// complete.
///
/// # Examples
///
/// ```no_run
/// use cv_videoio::{EncoderOptions, VideoWriter, backends::FfmpegProgramWriter};
/// let mut video = FfmpegProgramWriter::new("out.mkv", 64, 48, 30.0, &EncoderOptions::default())?;
/// video.write_color(&image::RgbImage::new(64, 48))?;
/// video.finish()?;
/// # Ok::<(), cv_videoio::VideoError>(())
/// ```
#[derive(Debug)]
pub struct FfmpegProgramWriter {
    width: u32,
    height: u32,
    arguments: Vec<OsString>,
    encoder: Option<Program>,
    /// Nothing more can be written, after `finish` or a failure.
    closed: bool,
}

impl FfmpegProgramWriter {
    /// Prepare a file of `width` x `height` frames at `frame_rate` per second.
    /// `ffmpeg` starts, and replaces an existing file, at the first frame.
    ///
    /// Rates such as 29.97 and 23.976 are taken as 30000/1001 and 24000/1001.
    ///
    /// # Errors
    ///
    /// [`VideoError::InvalidParameters`] for an empty frame, a rate that is not
    /// positive, or options that the encoder does not have, and
    /// [`VideoError::Backend`] when `ffmpeg` or the encoder is not installed.
    /// What only `ffmpeg` can find out, such as a file name without a known
    /// extension, is reported by `write` or `finish`.
    pub fn new<P: AsRef<Path>>(
        path: P,
        width: u32,
        height: u32,
        frame_rate: f64,
        options: &EncoderOptions,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(VideoError::InvalidParameters(format!(
                "A video needs a non-zero size, not {width}x{height}"
            )));
        }
        let rate = rate_argument(frame_rate)?;
        if installed_version().is_none() {
            return Err(VideoError::Backend(
                "The programs ffmpeg and ffprobe are not in the search path".to_string(),
            ));
        }
        let output = options.ffmpeg_arguments(width, height, has_encoder)?;
        let size = format!("{width}x{height}");
        let mut arguments: Vec<OsString> = [
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &size,
            "-framerate",
            &rate,
            "-i",
            "pipe:0",
        ]
        .iter()
        .map(OsString::from)
        .collect();
        arguments.extend(output.into_iter().map(OsString::from));
        arguments.push(file_argument(path.as_ref()));
        Ok(Self {
            width,
            height,
            arguments,
            encoder: None,
            closed: false,
        })
    }

    fn check(&self, size: (u32, u32)) -> Result<()> {
        if self.closed {
            return Err(VideoError::Backend(
                "The video is already finished".to_string(),
            ));
        }
        if size != (self.width, self.height) {
            return Err(VideoError::InvalidParameters(format!(
                "Frame of {}x{} in a video of {}x{}",
                size.0, size.1, self.width, self.height
            )));
        }
        Ok(())
    }
}

/// `30000/1001` for 29.97 and its relatives, otherwise the number itself.
fn rate_argument(frame_rate: f64) -> Result<String> {
    if !frame_rate.is_finite() || frame_rate <= 0.0 {
        return Err(VideoError::InvalidParameters(format!(
            "The frame rate must be positive, not {frame_rate}"
        )));
    }
    let nominal = (frame_rate * 1.001).round();
    let is_ntsc = (frame_rate * 1.001 - nominal).abs() < 1e-4 && nominal >= 1.0;
    Ok(if is_ntsc {
        format!("{}/1001", nominal * 1000.0)
    } else {
        frame_rate.to_string()
    })
}

impl VideoWriter for FfmpegProgramWriter {
    /// Append a grey frame, as equal red, green and blue.
    fn write(&mut self, frame: &GrayImage) -> Result<()> {
        self.check(frame.dimensions())?;
        self.write_color(&frame.convert())
    }

    fn write_color(&mut self, frame: &RgbImage) -> Result<()> {
        self.check(frame.dimensions())?;
        if self.encoder.is_none() {
            let mut command = Command::new("ffmpeg");
            command
                .args(&self.arguments)
                .stdin(Stdio::piped())
                .stdout(Stdio::null());
            self.encoder = Some(Program::start(&mut command)?);
        }
        let pipe = self.encoder.as_mut().and_then(|e| e.child.stdin.as_mut());
        let written = match pipe {
            Some(pipe) => pipe.write_all(frame),
            None => Err(std::io::ErrorKind::BrokenPipe.into()),
        };
        written.map_err(|error| {
            // ffmpeg gave up. Its own message says why.
            self.closed = true;
            let reason = self.encoder.take().map(Program::wait);
            VideoError::Backend(match reason {
                Some(Err(message)) => format!("Encoding failed: {message}"),
                _ => format!("Encoding failed: {error}"),
            })
        })
    }

    /// Fails with [`VideoError::InvalidParameters`] when no frame was written;
    /// no file is created then.
    fn finish(&mut self) -> Result<()> {
        if std::mem::replace(&mut self.closed, true) {
            return Ok(());
        }
        let Some(encoder) = self.encoder.take() else {
            return Err(VideoError::InvalidParameters(
                "A video needs at least one frame".to_string(),
            ));
        };
        encoder
            .wait()
            .map_err(|message| VideoError::Backend(format!("Encoding failed: {message}")))
    }
}

impl Drop for FfmpegProgramWriter {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_are_read_from_releases_and_development_builds() {
        assert_eq!(major_version("ffmpeg version n9.1 Copyright (c)"), 9);
        assert_eq!(major_version("ffmpeg version 4.4.2-0ubuntu0 Copyright"), 4);
        assert_eq!(
            major_version("ffmpeg version N-117-gabc Copyright"),
            u32::MAX
        );
        assert_eq!(major_version(""), u32::MAX);
    }

    #[test]
    fn probe_output_of_a_rotated_clip() {
        let text = "streams.stream.0.width=1920\nstreams.stream.0.height=1080\n\
                    streams.stream.0.r_frame_rate=\"30/1\"\n\
                    streams.stream.0.avg_frame_rate=\"30000/1001\"\n\
                    streams.stream.0.time_base=\"1/90000\"\n\
                    streams.stream.0.nb_frames=\"N/A\"\n\
                    streams.stream.0.has_b_frames=2\n\
                    streams.stream.0.side_data_list.side_data.0.rotation=-90\n\
                    format.format_name=\"mov,mp4,m4a,3gp,3g2,mj2\"\n\
                    format.start_time=\"1.400000\"\n";
        let info = StreamInfo::parse(text).unwrap();
        assert_eq!((info.width, info.height), (1080, 1920));
        assert_eq!(info.frame_rate, Some(30000.0 / 1001.0));
        assert_eq!(info.frames, None);
        assert_eq!(info.time_base, (1, 90000));
        assert_eq!(info.container_start, 1.4);
        assert!(info.has_b_frames);
        assert!(info.has_key_frame_list);
        assert_eq!(StreamInfo::parse(""), None);
    }

    #[test]
    fn frame_rates_become_exact_ratios() {
        assert_eq!(rate_argument(25.0).unwrap(), "25");
        assert_eq!(rate_argument(29.97).unwrap(), "30000/1001");
        assert_eq!(rate_argument(24000.0 / 1001.0).unwrap(), "24000/1001");
        assert_eq!(rate_argument(12.5).unwrap(), "12.5");
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(rate_argument(bad).is_err(), "{bad}");
        }
    }
}
