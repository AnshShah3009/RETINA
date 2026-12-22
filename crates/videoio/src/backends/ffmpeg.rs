//! Native FFmpeg video capture backend using ffmpeg-next

use crate::frame_index::{FrameIndex, duration_to_ticks, ticks_to_duration};
use crate::{Result, VideoCapture, VideoError, not_supported};
use ffmpeg_next as ffmpeg;
use image::{GrayImage, RgbImage};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

/// Decodes with the FFmpeg libraries this crate was built against.
///
/// Rotation and colour matrix stored in the file are honoured, and
/// [`retrieve`](VideoCapture::retrieve) weighs the channels as OpenCV's
/// `cvtColor` does.
///
/// [`FfmpegProgramCapture`](super::FfmpegProgramCapture) needs no libraries.
/// This one is faster, reads the file through only for
/// [`seek_frame`](VideoCapture::seek_frame), and seeks quickly in any
/// container but an AVI with B-frames, where it decodes from the start.
pub struct NativeFfmpegCapture {
    ictx: ffmpeg::format::context::Input,
    decoder: ffmpeg::decoder::Video,
    stream_index: usize,
    path: PathBuf,
    /// Size and orientation in which frames are handed out.
    layout: Layout,
    time_base: (i32, i32),
    /// Time of the first frame in ticks of `time_base`, if the file states it.
    start: Option<i64>,
    frame_rate: Option<f64>,
    /// As the container states it.
    frames: Option<u64>,
    index: OnceLock<Option<FrameIndex>>,
    /// An AVI with B-frames. It stores no display times, and what FFmpeg
    /// guesses is off by a frame or more, so frames are counted instead.
    counts_frames: bool,
    current_frame: Option<ffmpeg::util::frame::Video>,
    /// Decoded by a seek, for the next grab.
    pending: Option<ffmpeg::util::frame::Video>,
    /// `send_eof` has been issued; the decoder is draining.
    flushed: bool,
    /// Sought to the end, so nothing can be grabbed.
    at_end: bool,
    /// Where the video was started or last sought to, and how many frames were
    /// grabbed since.
    origin: Origin,
    grabbed: u64,
    converter: Option<Converter>,
}

#[derive(Debug, Clone, Copy)]
enum Origin {
    Frame(u64),
    /// The first frame at this tick or later.
    Ticks(i64),
}

/// How a decoded frame becomes an upright picture of the size promised.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Layout {
    /// Before turning.
    width: u32,
    height: u32,
    /// Filters that turn the picture upright, each with a leading comma. They
    /// are transpositions only: `vflip` returns a picture with a negative row
    /// stride, which ffmpeg-next cannot represent.
    turn: &'static str,
    swaps_sides: bool,
}

impl Layout {
    /// `matrix` is FFmpeg's display matrix: rows `a b u`, `c d v`, `x y w` as
    /// native-endian `i32`, where a point goes to
    /// `(a x + c y, b x + d y)`. Like OpenCV and the `ffmpeg` program this
    /// follows quarter turns and mirrorings. Other angles are left alone.
    fn new(width: u32, height: u32, matrix: Option<&[u8]>) -> Self {
        let entry = |i: usize| -> i64 {
            matrix
                .and_then(|m| m.as_chunks::<4>().0.get(i))
                .map_or(0, |b| i64::from(i32::from_ne_bytes(*b)))
        };
        let (a, b, c, d) = (entry(0), entry(1), entry(3), entry(4));
        let swaps_sides = b.abs().min(c.abs()) > a.abs().max(d.abs());
        let turn = match (swaps_sides, a < 0, d < 0, b < 0, c < 0) {
            (false, false, false, ..) => "",
            (false, true, false, ..) => ",transpose=cclock_flip,transpose=clock",
            (false, false, true, ..) => ",transpose=cclock_flip,transpose=cclock",
            (false, true, true, ..) => ",transpose=clock,transpose=clock",
            (true, _, _, false, true) => ",transpose=clock",
            (true, _, _, true, false) => ",transpose=cclock",
            (true, _, _, false, false) => ",transpose=cclock_flip",
            (true, _, _, true, true) => ",transpose=clock_flip",
        };
        Self {
            width,
            height,
            turn,
            swaps_sides,
        }
    }

    fn size(&self) -> (u32, u32) {
        if self.swaps_sides {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }
}

/// What a filter graph was built for. FFmpeg fixes it when the graph is made,
/// and a stream may change it on the way.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Conversion {
    from: ffmpeg::format::Pixel,
    width: u32,
    height: u32,
    space: ffmpeg::color::Space,
    range: ffmpeg::color::Range,
    chroma: ffmpeg::chroma::Location,
    to: ffmpeg::format::Pixel,
}

/// A filter graph that converts decoded frames.
///
/// ffmpeg-next's `scaling::Context` is not `Send` (it wraps a raw
/// `*mut SwsContext`), `VideoCapture` must be, and this crate forbids
/// `unsafe`, so it could not be kept from frame to frame. A graph can. It also
/// honours the colour matrix that a frame is labelled with, where a scaling
/// context takes everything for BT.601.
struct Converter {
    conversion: Conversion,
    graph: ffmpeg::filter::Graph,
}

fn pixel_name(format: ffmpeg::format::Pixel) -> &'static str {
    format.descriptor().map_or("none", |d| d.name())
}

impl Converter {
    fn new(conversion: Conversion, layout: &Layout) -> std::result::Result<Self, ffmpeg::Error> {
        let missing = ffmpeg::Error::FilterNotFound;
        let source = ffmpeg::filter::find("buffer").ok_or(missing)?;
        let sink = ffmpeg::filter::find("buffersink").ok_or(missing)?;
        let Conversion {
            from,
            width,
            height,
            space,
            range,
            chroma,
            to,
        } = conversion;
        let picture = format!(
            "video_size={width}x{height}:pix_fmt={}:time_base=1/1:pixel_aspect=1/1",
            pixel_name(from)
        );
        // FFmpeg 7 wants to know the colours beforehand, and FFmpeg 9 where
        // colour samples lie. Older versions do not have these options and look
        // at each frame.
        let colours = format!(
            "{picture}:colorspace={}:range={}",
            space.name().unwrap_or("unknown"),
            range.name().unwrap_or("unknown")
        );
        let all = format!("{colours}:chroma_location={}", chroma as i32);
        let mut graph = ffmpeg::filter::Graph::new();
        if graph.add(&source, "in", &all).is_err() {
            graph = ffmpeg::filter::Graph::new();
            if graph.add(&source, "in", &colours).is_err() {
                graph = ffmpeg::filter::Graph::new();
                graph.add(&source, "in", &picture)?;
            }
        }
        graph.add(&sink, "out", "")?;
        let filters = format!(
            "scale={}:{}:flags=bicubic,format={}{}",
            layout.width,
            layout.height,
            pixel_name(to),
            layout.turn
        );
        graph.output("in", 0)?.input("out", 0)?.parse(&filters)?;
        graph.validate()?;
        Ok(Self { conversion, graph })
    }

    fn run(
        &mut self,
        frame: &ffmpeg::util::frame::Video,
    ) -> std::result::Result<ffmpeg::util::frame::Video, ffmpeg::Error> {
        let missing = ffmpeg::Error::FilterNotFound;
        self.graph.get("in").ok_or(missing)?.source().add(frame)?;
        let mut converted = ffmpeg::util::frame::Video::empty();
        self.graph
            .get("out")
            .ok_or(missing)?
            .sink()
            .frame(&mut converted)?;
        Ok(converted)
    }
}

impl std::fmt::Debug for NativeFfmpegCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (width, height) = self.layout.size();
        f.debug_struct("NativeFfmpegCapture")
            .field("width", &width)
            .field("height", &height)
            .finish()
    }
}

fn end_of_stream() -> VideoError {
    VideoError::CaptureFailed("End of stream".to_string())
}

fn open_input(path: &Path) -> Result<ffmpeg::format::context::Input> {
    ffmpeg::format::input(path)
        .map_err(|e| VideoError::Backend(format!("Failed to open input: {}", e)))
}

fn open_decoder(stream: &ffmpeg::Stream) -> Result<ffmpeg::decoder::Video> {
    let mut context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .map_err(|e| VideoError::Backend(format!("Failed to get codec context: {}", e)))?;
    // As many threads as FFmpeg finds useful; its default is one.
    context.set_threading(ffmpeg::codec::threading::Config {
        kind: ffmpeg::codec::threading::Type::Frame,
        count: 0,
    });
    context
        .decoder()
        .video()
        .map_err(|e| VideoError::Backend(format!("Failed to get decoder: {}", e)))
}

fn ratio(r: ffmpeg::Rational) -> (i32, i32) {
    (r.numerator(), r.denominator())
}

impl NativeFfmpegCapture {
    /// Open a file or a URL.
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        ffmpeg::init().map_err(|e| VideoError::Backend(format!("FFmpeg init failed: {}", e)))?;

        let ictx = open_input(path.as_ref())?;

        let input = ictx
            .streams()
            .best(ffmpeg::media::Type::Video)
            .ok_or_else(|| VideoError::Backend("No video stream found".to_string()))?;

        let stream_index = input.index();
        let decoder = open_decoder(&input)?;

        let matrix = input
            .side_data()
            .find(|d| d.kind() == ffmpeg::codec::packet::side_data::Type::DisplayMatrix);
        let layout = Layout::new(
            decoder.width(),
            decoder.height(),
            matrix.as_ref().map(|d| d.data()),
        );
        let frame_rate = [input.avg_frame_rate(), input.rate()]
            .into_iter()
            .map(ratio)
            .find(|&(num, den)| num > 0 && den > 0)
            .map(|(num, den)| f64::from(num) / f64::from(den));

        Ok(Self {
            time_base: ratio(input.time_base()),
            start: Some(input.start_time()).filter(|&t| t != ffmpeg::ffi::AV_NOPTS_VALUE),
            frame_rate,
            frames: u64::try_from(input.frames()).ok().filter(|&n| n > 0),
            counts_frames: decoder.has_b_frames() && ictx.format().name() == "avi",
            ictx,
            decoder,
            stream_index,
            path: path.as_ref().to_path_buf(),
            layout,
            index: OnceLock::new(),
            current_frame: None,
            pending: None,
            flushed: false,
            at_end: false,
            origin: Origin::Frame(0),
            grabbed: 0,
            converter: None,
        })
    }

    /// Next packet of the video stream, or `None` at end of input.
    fn next_packet(&mut self) -> Option<ffmpeg::Packet> {
        let index = self.stream_index;
        self.ictx
            .packets()
            .find(|(stream, _)| stream.index() == index)
            .map(|(_, packet)| packet)
    }

    /// FFmpeg's send/receive loop: return any frame the decoder already holds,
    /// and feed it a packet only when it asks for input (`EAGAIN`).
    ///
    /// This used to send one packet and receive at most one frame per packet.
    /// A decoder with reordering delay (B-frames) or a packet holding several
    /// frames (packed MPEG-4 in AVI) still has output pending when the next
    /// packet is sent; `send_packet` then fails with `EAGAIN`, which was
    /// reported as `CaptureFailed` and ended the stream mid-video. Frames still
    /// buffered at end of input were also only partly drained.
    fn next_frame(&mut self) -> Result<Option<ffmpeg::util::frame::Video>> {
        loop {
            let mut decoded = ffmpeg::util::frame::Video::empty();
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => return Ok(Some(decoded)),
                Err(ffmpeg::Error::Eof) => return Ok(None),
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::util::error::EAGAIN => {}
                Err(e) => {
                    return Err(VideoError::CaptureFailed(format!(
                        "Receive frame failed: {}",
                        e
                    )));
                }
            }
            // The decoder wants input.
            if self.flushed {
                return Ok(None);
            }
            match self.next_packet() {
                Some(packet) => self
                    .decoder
                    .send_packet(&packet)
                    .map_err(|e| VideoError::CaptureFailed(format!("Send packet failed: {}", e)))?,
                None => {
                    self.decoder.send_eof().map_err(|e| {
                        VideoError::CaptureFailed(format!("Flushing decoder failed: {}", e))
                    })?;
                    self.flushed = true;
                }
            }
        }
    }

    /// The grabbed frame in `format`, without row padding.
    fn convert(&mut self, format: ffmpeg::format::Pixel, channels: usize) -> Result<Vec<u8>> {
        let frame = self
            .current_frame
            .as_ref()
            .ok_or_else(|| VideoError::CaptureFailed("No frame grabbed".to_string()))?;
        let conversion = Conversion {
            from: frame.format(),
            width: frame.width(),
            height: frame.height(),
            space: frame.color_space(),
            range: frame.color_range(),
            chroma: frame.chroma_location(),
            to: format,
        };
        let failed = |e| VideoError::CaptureFailed(format!("Converting the frame failed: {}", e));
        let mut converter = match self.converter.take() {
            Some(converter) if converter.conversion == conversion => converter,
            _ => Converter::new(conversion, &self.layout).map_err(failed)?,
        };
        let converted = converter.run(frame).map_err(failed)?;
        self.converter = Some(converter);

        let (width, height) = self.layout.size();
        if (converted.width(), converted.height()) != (width, height) {
            return Err(failed(ffmpeg::Error::OutputChanged));
        }
        let (data, stride) = (converted.data(0), converted.stride(0));
        let row_bytes = width as usize * channels;
        let mut unpadded = Vec::with_capacity(row_bytes * height as usize);
        for row in data.chunks(stride.max(1)).take(height as usize) {
            unpadded.extend_from_slice(&row[..row_bytes]);
        }
        Ok(unpadded)
    }

    /// Display times of all frames, read from the packets of a second look at
    /// the file. A network stream may never end and has none.
    fn index(&self) -> Option<&FrameIndex> {
        self.index
            .get_or_init(|| {
                if self.path.to_str().is_some_and(|p| p.contains("://")) {
                    return None;
                }
                let mut input = ffmpeg::format::input(&self.path).ok()?;
                let packets = input
                    .packets()
                    .filter(|(stream, _)| stream.index() == self.stream_index)
                    .map(|(_, packet)| (packet.pts(), packet.dts()))
                    // Decoded for the sake of later frames, but before the
                    // part of the file that is to be shown.
                    .filter(|&(pts, _)| pts.is_none() || pts >= self.start);
                FrameIndex::new(packets, self.time_base)
            })
            .as_ref()
    }

    /// Make the first frame at `target` ticks or later the next one.
    fn seek_ticks(&mut self, target: i64) -> Result<()> {
        let (num, den) = (i64::from(self.time_base.0), i64::from(self.time_base.1));
        if num <= 0 || den <= 0 {
            return Err(not_supported("Seeking in a source without frame times"));
        }
        self.pending = None;
        self.at_end = false;
        let start = self.start.unwrap_or(0);
        let ticks_per_second = (den / num).max(1);
        // Demuxers look for a key frame by decoding time or by a coarse index,
        // so the first frame may come after the target. Then start earlier.
        let mut back = 0i64;
        loop {
            let from = target.saturating_sub(back);
            let from_start = from <= start;
            // The seek takes microseconds and must not end up after `from`,
            // which ffmpeg-next passes on as an inclusive bound.
            let micros = |t: i64| {
                let t = i128::from(t) * i128::from(num) * 1_000_000;
                let t = t.div_euclid(i128::from(den));
                i64::try_from(t).unwrap_or(i64::MAX)
            };
            let sought = if from_start {
                self.ictx.seek(micros(start) - 1_000_000, ..)
            } else {
                self.ictx.seek(micros(from), ..micros(from))
            };
            if let Err(e) = sought
                && from_start
            {
                return Err(VideoError::Backend(format!("Seeking failed: {}", e)));
            }
            self.decoder.flush();
            self.flushed = false;
            let mut frame = self.next_frame()?;
            let is_late = frame
                .as_ref()
                .is_none_or(|f| f.timestamp().is_some_and(|t| t > target));
            if is_late && !from_start {
                back = (back * 4).max(ticks_per_second);
                continue;
            }
            while let Some(f) = &frame {
                let Some(time) = f.timestamp() else {
                    return Err(not_supported("Seeking in a source without frame times"));
                };
                if time >= target {
                    break;
                }
                frame = self.next_frame()?;
            }
            self.pending = frame;
            return Ok(());
        }
    }

    /// Go back to the first frame by opening the file again. An AVI loses
    /// frames when its demuxer seeks to the start or its decoder is flushed.
    fn reopen(&mut self) -> Result<()> {
        self.ictx = open_input(&self.path)?;
        let stream = self.ictx.stream(self.stream_index);
        let stream = stream.ok_or_else(|| VideoError::Backend("No video stream found".into()))?;
        self.decoder = open_decoder(&stream)?;
        self.pending = None;
        self.flushed = false;
        self.at_end = false;
        Ok(())
    }

    fn restart_count(&mut self, origin: Origin) {
        self.origin = origin;
        self.grabbed = 0;
        self.current_frame = None;
    }
}

impl VideoCapture for NativeFfmpegCapture {
    fn is_opened(&self) -> bool {
        true
    }

    fn grab(&mut self) -> Result<()> {
        if self.at_end {
            return Err(end_of_stream());
        }
        let frame = match self.pending.take() {
            Some(frame) => Some(frame),
            None => self.next_frame()?,
        };
        self.current_frame = Some(frame.ok_or_else(end_of_stream)?);
        self.grabbed += 1;
        Ok(())
    }

    fn retrieve(&mut self) -> Result<GrayImage> {
        let (width, height) = self.layout.size();
        let data = self.convert(ffmpeg::format::Pixel::GRAY8, 1)?;
        GrayImage::from_raw(width, height, data)
            .ok_or_else(|| VideoError::CaptureFailed("Image creation failed".to_string()))
    }

    fn retrieve_color(&mut self) -> Result<RgbImage> {
        let (width, height) = self.layout.size();
        let data = self.convert(ffmpeg::format::Pixel::RGB24, 3)?;
        RgbImage::from_raw(width, height, data)
            .ok_or_else(|| VideoError::CaptureFailed("Image creation failed".to_string()))
    }

    fn frame_size(&self) -> Option<(u32, u32)> {
        Some(self.layout.size())
    }

    fn frame_rate(&self) -> Option<f64> {
        self.frame_rate
    }

    fn frame_count(&self) -> Option<u64> {
        self.frames.or_else(|| self.index().map(|i| i.len() as u64))
    }

    fn position(&self) -> Option<u64> {
        let origin = match self.origin {
            Origin::Frame(index) => index,
            Origin::Ticks(ticks) => self.index()?.at_or_after_ticks(ticks) as u64,
        };
        Some(origin + self.grabbed)
    }

    fn timestamp(&self) -> Option<Duration> {
        let frame = self.current_frame.as_ref()?;
        if self.counts_frames {
            let current = self.position()?.checked_sub(1)?;
            return self.index()?.time(current as usize);
        }
        let time = frame.timestamp()?;
        ticks_to_duration(time.checked_sub(self.start.unwrap_or(0))?, self.time_base)
    }

    fn seek_frame(&mut self, index: u64) -> Result<()> {
        let frames = self
            .index()
            .ok_or_else(|| not_supported("Seeking in a source without frame times"))?;
        let position = super::checked_position(index, frames.len())?;
        match frames.ticks(position) {
            Some(_) if self.counts_frames => {
                self.reopen()?;
                for _ in 0..index {
                    self.grab()?;
                }
            }
            Some(ticks) => self.seek_ticks(ticks)?,
            None => self.at_end = true,
        }
        self.restart_count(Origin::Frame(index));
        Ok(())
    }

    fn seek_time(&mut self, time: Duration) -> Result<()> {
        if self.counts_frames {
            let index = self.index().map(|i| i.at_or_after(time) as u64);
            return self.seek_frame(index.unwrap_or(0));
        }
        let ticks = duration_to_ticks(time, self.time_base)
            .ok_or_else(|| not_supported("Seeking in a source without frame times"))?
            .saturating_add(self.start.unwrap_or(0));
        self.seek_ticks(ticks)?;
        self.restart_count(Origin::Ticks(ticks));
        Ok(())
    }
}
