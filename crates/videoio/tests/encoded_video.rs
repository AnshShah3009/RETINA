//! Colour, times, seeking and encoding of MP4 and similar files. Everything
//! about reading runs with the `ffmpeg` program and, with `--features ffmpeg`,
//! with the linked libraries too. Tests that need the program skip without it.
//!
//! The reference values come from OpenCV 5.1.0 (`tests/fixtures/make_fixtures.py`).
#![forbid(unsafe_code)]

use cv_videoio::backends::{FfmpegProgramCapture, FfmpegProgramWriter};
use cv_videoio::{
    Chroma, EncoderOptions, EncoderPreset, RateControl, VideoCapture, VideoCodec, VideoError,
    VideoWriter, create_video, open_video,
};
use image::{GrayImage, Luma, Rgb, RgbImage};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The same video through every backend of this build.
fn captures(path: &Path) -> Vec<(&'static str, Box<dyn VideoCapture>)> {
    let mut all: Vec<(&'static str, Box<dyn VideoCapture>)> = Vec::new();
    if FfmpegProgramCapture::is_available() {
        all.push((
            "program",
            Box::new(FfmpegProgramCapture::new(path).unwrap()),
        ));
    } else {
        eprintln!("skipping the ffmpeg program: not installed");
    }
    #[cfg(feature = "ffmpeg")]
    all.push((
        "linked",
        Box::new(cv_videoio::backends::NativeFfmpegCapture::new(path).unwrap()),
    ));
    all
}

/// Every frame with its time, until the end of the video and nothing else.
fn read_all(video: &mut dyn VideoCapture) -> Vec<(RgbImage, Option<Duration>)> {
    let mut frames = Vec::new();
    loop {
        match video.read_color() {
            Ok(frame) => frames.push((frame, video.timestamp())),
            Err(e) if e.is_end_of_stream() => return frames,
            Err(e) => panic!("{e}"),
        }
    }
}

/// swscale may round differently in another FFmpeg version, hence the 2. With
/// FFmpeg n9.1 all pixels equal OpenCV's.
fn assert_pixels(frame: &RgbImage, expected: &[((u32, u32), [u8; 3])], what: &str) {
    for &((x, y), rgb) in expected {
        let got = frame.get_pixel(x, y).0;
        let near = got.iter().zip(rgb).all(|(a, b)| a.abs_diff(b) <= 2);
        assert!(near, "{what}: ({x}, {y}) is {got:?}, OpenCV reads {rgb:?}");
    }
}

#[test]
fn colours_times_and_rate_match_opencv() {
    let expected = [
        (
            0,
            [[38, 205, 49], [94, 146, 96], [145, 102, 136], [71, 88, 105]],
        ),
        (
            7,
            [
                [80, 178, 97],
                [136, 117, 145],
                [187, 75, 185],
                [113, 59, 154],
            ],
        ),
        (
            13,
            [
                [116, 153, 140],
                [171, 94, 187],
                [222, 51, 227],
                [150, 35, 198],
            ],
        ),
    ];
    for (name, mut video) in captures(&fixture("bt709.mp4")) {
        assert_eq!(video.frame_size(), Some((64, 48)), "{name}");
        assert_eq!(video.frame_rate(), Some(30000.0 / 1001.0), "{name}");
        assert_eq!(video.frame_count(), Some(14), "{name}");
        assert_eq!(video.timestamp(), None, "{name}: nothing grabbed yet");
        let frames = read_all(&mut *video);
        assert_eq!(frames.len(), 14, "{name}");
        for (i, (_, time)) in frames.iter().enumerate() {
            let ms = time.expect(name).as_secs_f64() * 1e3;
            assert!(
                (ms - i as f64 * 1001.0 / 30.0).abs() < 1e-3,
                "{name} {i}: {ms}"
            );
        }
        for (i, rgb) in expected {
            let at = [(4, 4), (32, 24), (59, 39), (21, 44)];
            let expected: Vec<_> = at.into_iter().zip(rgb).collect();
            assert_pixels(&frames[i].0, &expected, &format!("{name} frame {i}"));
        }
    }
}

#[test]
fn a_stored_rotation_is_applied_and_uneven_times_are_kept() {
    let expected = [
        (
            0,
            [[147, 204, 101], [92, 145, 93], [46, 91, 90], [35, 171, 59]],
        ),
        (
            9,
            [
                [201, 169, 164],
                [147, 112, 158],
                [99, 55, 154],
                [89, 136, 125],
            ],
        ),
    ];
    for (name, mut video) in captures(&fixture("variable_rate_rotated.mp4")) {
        assert_eq!(video.frame_size(), Some((48, 64)), "{name}");
        let rate = video.frame_rate().unwrap();
        assert!(
            (rate - 18.083_182_640_144_667).abs() < 1e-9,
            "{name}: {rate}"
        );
        let frames = read_all(&mut *video);
        let ms: Vec<_> = frames.iter().map(|(_, t)| t.unwrap().as_millis()).collect();
        assert_eq!(ms, [0, 40, 80, 120, 160, 200, 320, 440, 560, 680], "{name}");
        for (i, rgb) in expected {
            let at = [(4, 4), (24, 32), (43, 55), (16, 60)];
            let expected: Vec<_> = at.into_iter().zip(rgb).collect();
            assert_pixels(&frames[i].0, &expected, &format!("{name} frame {i}"));
        }
        // The grey form has the same orientation.
        video.seek_frame(0).unwrap();
        assert_eq!(video.read().unwrap().dimensions(), (48, 64), "{name}");
    }
}

/// The program turns frames itself, so it is the reference for the libraries.
#[cfg(feature = "ffmpeg")]
#[test]
fn both_backends_agree_on_every_orientation() {
    let dir = tempfile::tempdir().unwrap();
    let upright = fixture("bt709.mp4");
    let input = ["-i", upright.to_str().unwrap()];
    for (i, turn) in [
        &["-display_rotation", "0"][..],
        &["-display_rotation", "90"],
        &["-display_rotation", "180"],
        &["-display_rotation", "270"],
        &["-display_rotation", "0", "-display_hflip"],
        &["-display_rotation", "0", "-display_vflip"],
        &["-display_rotation", "90", "-display_hflip"],
        &["-display_rotation", "90", "-display_vflip"],
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.path().join(format!("{i}.mp4"));
        if make(&path, &[turn, &input].concat(), &["-c", "copy"]).is_none() {
            return;
        }
        let mut read: Vec<_> = captures(&path)
            .into_iter()
            .map(|(_, mut video)| (video.frame_size(), read_all(&mut *video)))
            .collect();
        let (Some((size, linked)), Some((program_size, program))) = (read.pop(), read.pop()) else {
            return;
        };
        assert_eq!(size, program_size, "{turn:?}");
        assert_eq!(linked.len(), 14, "{turn:?}");
        for ((a, _), (b, _)) in linked.iter().zip(&program) {
            assert_eq!(Some(a.dimensions()), size, "{turn:?}");
            let worst = a.iter().zip(b.iter()).map(|(a, b)| a.abs_diff(*b)).max();
            assert!(worst <= Some(2), "{turn:?}: differs by {worst:?}");
        }
    }
}

/// Encode 14 changing frames, or remux a fixture, with arguments of `ffmpeg`.
/// `None` when this machine cannot.
fn make(path: &Path, input: &[&str], output: &[&str]) -> Option<()> {
    let status = Command::new("ffmpeg")
        .args(["-v", "error"])
        .args(input)
        .args(output)
        .arg(path)
        .status();
    let made = status.is_ok_and(|s| s.success());
    if !made {
        eprintln!("skipping {}: ffmpeg cannot make it", path.display());
    }
    made.then_some(())
}

/// The fixtures have B-frames and one an uneven rate, where the time that
/// OpenCV computes from the average rate leads to another frame. The others
/// are hard to seek in: no display times (AVI), a start other than 0 and no
/// index (TS), and frames shown before the key frame they depend on.
#[test]
fn seeking_gives_exactly_the_frame_of_a_sequential_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut clips = vec![fixture("bt709.mp4"), fixture("variable_rate_rotated.mp4")];
    let source = [
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=64x48:rate=5:duration=2.8",
    ];
    let x264 = [
        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "6", "-bf", "2",
    ];
    for (name, options) in [
        ("b.avi", &["-c:v", "mpeg4", "-bf", "2", "-g", "6"][..]),
        ("no_b.avi", &["-c:v", "mpeg4", "-g", "6"]),
        ("b.ts", &x264),
        (
            "open.mkv",
            &[&x264[..], &["-x264-params", "open-gop=1:scenecut=0"]].concat(),
        ),
    ] {
        let path = dir.path().join(name);
        if make(&path, &source, options).is_some() {
            clips.push(path);
        }
    }
    for clip in &clips {
        for (name, mut video) in captures(clip) {
            let clip = clip.file_name().unwrap().display();
            let frames = read_all(&mut *video);
            let n = frames.len();
            assert!(n >= 10, "{name} {clip}: {n} frames");
            // Forwards by one and by many, backwards, in place, first and last.
            let mut order: Vec<usize> = (0..n).rev().collect();
            order.extend([0, 1, 3, 3, n - 1, 5, n - 1, 0]);
            for i in order {
                video.seek_frame(i as u64).unwrap();
                assert_eq!(video.position(), Some(i as u64), "{name} {clip}");
                assert_eq!(video.timestamp(), None, "{name} {clip}: nothing grabbed");
                assert!(
                    video.retrieve_color().is_err(),
                    "{name} {clip}: nothing grabbed"
                );
                let frame = video
                    .read_color()
                    .unwrap_or_else(|e| panic!("{name} {clip}: frame {i} after a seek: {e}"));
                assert!(
                    frame == frames[i].0,
                    "{name} {clip}: frame {i} differs after a seek"
                );
                assert_eq!(video.timestamp(), frames[i].1, "{name} {clip} frame {i}");
                if i + 1 < n {
                    let next = video.read_color().unwrap();
                    assert!(
                        next == frames[i + 1].0,
                        "{name} {clip}: frame after {i} differs"
                    );
                }
            }

            for (i, (frame, time)) in frames.iter().enumerate().step_by(3) {
                let time = time.unwrap();
                video.seek_time(time).unwrap();
                assert!(
                    video.read_color().unwrap() == *frame,
                    "{name} {clip}: time of {i}"
                );
                video.seek_time(time + Duration::from_millis(1)).unwrap();
                match frames.get(i + 1) {
                    Some((next, _)) => {
                        let got = video.read_color().unwrap();
                        assert!(got == *next, "{name} {clip}: just after {i}");
                    }
                    None => assert!(video.read_color().unwrap_err().is_end_of_stream()),
                }
            }

            video.seek_frame(n as u64).unwrap();
            assert!(video.read_color().unwrap_err().is_end_of_stream(), "{name}");
            assert!(
                matches!(
                    video.seek_frame(n as u64 + 1),
                    Err(VideoError::InvalidParameters(_))
                ),
                "{name}"
            );
            // The end is not final.
            video.seek_frame(2).unwrap();
            assert!(video.read_color().unwrap() == frames[2].0, "{name} {clip}");
        }
    }
}

/// A clip cut without encoding keeps frames before its start that must be
/// decoded but not shown.
#[test]
fn hidden_frames_of_a_cut_clip_are_not_counted_when_seeking() {
    let dir = tempfile::tempdir().unwrap();
    let cut = dir.path().join("cut.mp4");
    let whole = fixture("bt709.mp4");
    let input = ["-ss", "0.11", "-i", whole.to_str().unwrap()];
    if make(&cut, &input, &["-c", "copy"]).is_none() {
        return;
    }
    for (name, mut video) in captures(&cut) {
        let frames = read_all(&mut *video);
        assert_eq!(frames.len(), 10, "{name}: frames 4 to 13");
        for (i, (frame, _)) in frames.iter().enumerate() {
            video.seek_frame(i as u64).unwrap();
            assert!(video.read_color().unwrap() == *frame, "{name} frame {i}");
        }
        assert!(video.seek_frame(11).is_err(), "{name}");
    }
}

#[test]
fn grab_and_retrieve_follow_opencvs_contract() {
    for (name, mut video) in captures(&fixture("bt709.mp4")) {
        assert!(video.is_opened());
        assert!(video.retrieve().is_err(), "{name}: nothing grabbed yet");
        assert!(
            video.retrieve_color().is_err(),
            "{name}: nothing grabbed yet"
        );
        video.grab().unwrap();
        video.grab().unwrap();
        let colour = video.retrieve_color().unwrap();
        assert!(colour == video.retrieve_color().unwrap(), "{name}");
        // OpenCV: cvtColor of the second frame at these points.
        let gray = video.retrieve().unwrap();
        for ((x, y), expected) in [((4, 4), 138), ((32, 24), 125), ((59, 39), 120)] {
            let got = gray.get_pixel(x, y)[0];
            assert!(
                got.abs_diff(expected) <= 2,
                "{name}: ({x}, {y}) is {got}, not {expected}"
            );
        }
        assert_eq!(video.position(), Some(2), "{name}");
    }
}

#[test]
fn files_that_are_no_video_are_errors() {
    assert!(open_video("/no/such/file.mp4").is_err());
    if !FfmpegProgramCapture::is_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in [("empty.mp4", &b""[..]), ("text.mp4", b"not a video")] {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        assert!(FfmpegProgramCapture::new(&path).is_err(), "{name}");
    }
    let missing = FfmpegProgramCapture::new("/no/such/file.mp4");
    assert!(matches!(missing, Err(VideoError::Io(_))));
}

/// Different in every pixel and every frame.
fn noise(width: u32, height: u32, i: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let v = (x + y * width + i * 7919).wrapping_mul(2_654_435_761);
        Rgb([(v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8])
    })
}

/// Smooth, as pictures are, so that a lossy codec keeps it.
fn smooth(width: u32, height: u32, i: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let r = 30 + x * 150 / width + 3 * i;
        let g = 220 - y * 150 / height - 4 * i;
        Rgb([
            r as u8,
            g as u8,
            (60 + (x + y) * 60 / (width + height) + 5 * i) as u8,
        ])
    })
}

/// `None`, with a note, when this machine cannot encode `options`.
fn writer(
    path: &Path,
    size: (u32, u32),
    rate: f64,
    options: &EncoderOptions,
) -> Option<FfmpegProgramWriter> {
    match FfmpegProgramWriter::new(path, size.0, size.1, rate, options) {
        Ok(writer) => Some(writer),
        Err(VideoError::Backend(reason)) => {
            eprintln!("skipping: {reason}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn a_lossless_round_trip_returns_every_bit() {
    let dir = tempfile::tempdir().unwrap();
    let options = EncoderOptions {
        codec: VideoCodec::Ffv1,
        ..Default::default()
    };
    for (width, height, count) in [(31, 17, 5), (1, 1, 1), (64, 48, 2)] {
        let path = dir.path().join(format!("{width}x{height}.mkv"));
        let Some(mut video) = writer(&path, (width, height), 24.0, &options) else {
            return;
        };
        for i in 0..count {
            video.write_color(&noise(width, height, i)).unwrap();
        }
        let gray = GrayImage::from_pixel(width, height, Luma([77]));
        video.write(&gray).unwrap();
        video.finish().unwrap();
        video.finish().expect("a second finish does nothing");
        assert!(
            video.write_color(&noise(width, height, 0)).is_err(),
            "finished"
        );

        for (name, mut video) in captures(&path) {
            assert_eq!(video.frame_rate(), Some(24.0), "{name}");
            for i in 0..count {
                let frame = video.read_color().unwrap();
                assert!(
                    frame == noise(width, height, i),
                    "{name} {width}x{height} frame {i}"
                );
            }
            assert_eq!(video.read().unwrap(), gray, "{name}");
            assert!(video.read().unwrap_err().is_end_of_stream(), "{name}");
        }
    }
}

/// Every lossy codec keeps the colours, so the matrix and range used to encode
/// are the ones the file is labelled with.
#[test]
fn lossy_codecs_keep_size_count_and_colours() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        (VideoCodec::H264, "a.mp4", RateControl::Crf(14), (64, 48)),
        (VideoCodec::H265, "b.mp4", RateControl::Crf(14), (64, 48)),
        (VideoCodec::Vp9, "c.webm", RateControl::Crf(10), (63, 47)),
        (VideoCodec::Av1, "d.mkv", RateControl::Crf(12), (64, 64)),
        (
            VideoCodec::Mpeg4,
            "e.avi",
            RateControl::CodecDefault,
            (64, 48),
        ),
        (
            VideoCodec::MotionJpeg,
            "f.avi",
            RateControl::CodecDefault,
            (63, 47),
        ),
    ];
    for (codec, name, rate, size) in cases {
        let path = dir.path().join(name);
        let options = EncoderOptions {
            codec,
            rate,
            ..Default::default()
        };
        let Some(mut video) = writer(&path, size, 25.0, &options) else {
            continue;
        };
        for i in 0..12 {
            video.write_color(&smooth(size.0, size.1, i)).unwrap();
        }
        video.finish().unwrap();
        for (backend, mut video) in captures(&path) {
            let frames = read_all(&mut *video);
            assert_eq!(frames.len(), 12, "{backend} {codec:?}");
            for (i, (frame, _)) in frames.iter().enumerate() {
                let expected = smooth(size.0, size.1, i as u32);
                assert_eq!(frame.dimensions(), size, "{backend} {codec:?}");
                let total: u32 = frame
                    .iter()
                    .zip(expected.iter())
                    .map(|(a, b)| u32::from(a.abs_diff(*b)))
                    .sum();
                let mean = f64::from(total) / f64::from(size.0 * size.1 * 3);
                assert!(
                    mean < 3.0,
                    "{backend} {codec:?} frame {i}: mean error {mean}"
                );
            }
            let last = frames.len() as u64 - 1;
            video.seek_frame(last).unwrap();
            let frame = video.read_color().unwrap();
            assert!(
                frame == frames[last as usize].0,
                "{backend} {codec:?}: seek"
            );
        }
    }
}

/// `ffprobe` on the video stream of `path`.
fn probe(path: &Path, entries: &str) -> String {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entries,
        ])
        .args(["-of", "csv=p=0"])
        .arg(path)
        .output()
        .unwrap();
    String::from_utf8(output.stdout).unwrap().trim().to_string()
}

#[test]
fn key_frames_bitrate_and_crf_are_what_was_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    let size = (160, 120);
    let encode = |name: &str, options: EncoderOptions| -> Option<PathBuf> {
        let path = dir.path().join(name);
        let mut video = writer(&path, size, 29.97, &options)?;
        for i in 0..90 {
            // Noise over a still picture: hard enough to need the bits.
            let mut frame = smooth(size.0, size.1, 0);
            for (p, n) in frame.iter_mut().zip(noise(size.0, size.1, i).iter()) {
                *p = p.saturating_add(n / 8);
            }
            video.write_color(&frame).unwrap();
        }
        video.finish().unwrap();
        Some(path)
    };
    let bytes = |path: &Path| std::fs::metadata(path).unwrap().len();

    let options = EncoderOptions {
        rate: RateControl::Bitrate(400_000),
        key_frame_interval: Some(15),
        ..Default::default()
    };
    let Some(path) = encode("bitrate.mp4", options) else {
        return;
    };
    assert_eq!(
        probe(
            &path,
            "stream=codec_name,pix_fmt,color_range,color_space,r_frame_rate"
        ),
        "h264,yuv420p,tv,smpte170m,30000/1001"
    );
    let key_frames = |path: &Path| -> Vec<usize> {
        let flags = probe(path, "packet=flags");
        assert_eq!(flags.lines().count(), 90);
        (0..90)
            .zip(flags.lines())
            .filter_map(|(i, f)| f.starts_with('K').then_some(i))
            .collect()
    };
    // The encoder may put a key frame earlier, never later.
    let mut keys = key_frames(&path);
    assert_eq!(keys[0], 0);
    keys.push(90);
    assert!(keys.windows(2).all(|k| k[1] - k[0] <= 15), "{keys:?}");
    let rate = bytes(&path) as f64 * 8.0 / (90.0 * 1.001 / 30.0);
    assert!((300e3..500e3).contains(&rate), "{rate} bit/s for 400000");

    let crf = |value, preset| EncoderOptions {
        rate: RateControl::Crf(value),
        preset,
        ..Default::default()
    };
    let good = encode("crf15.mp4", crf(15, None)).unwrap();
    assert_eq!(key_frames(&good), [0], "x264 needs none before frame 250");
    let good = bytes(&good);
    let bad = bytes(&encode("crf40.mp4", crf(40, None)).unwrap());
    let fast = encode("fast.mp4", crf(40, Some(EncoderPreset::UltraFast))).unwrap();
    assert!(good > 4 * bad, "CRF 15 gives {good} bytes, CRF 40 {bad}");
    assert_ne!(bytes(&fast), bad, "the preset has no effect");
}

#[test]
fn odd_sizes_are_kept_with_full_chroma() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("odd.mp4");
    let half = FfmpegProgramWriter::new(&path, 33, 21, 25.0, &EncoderOptions::default());
    if FfmpegProgramCapture::is_available() {
        // Backend instead when this ffmpeg has no H.264 encoder at all.
        assert!(half.is_err());
    }
    let options = EncoderOptions {
        chroma: Chroma::Full,
        ..Default::default()
    };
    let Some(mut video) = writer(&path, (33, 21), 25.0, &options) else {
        return;
    };
    video.write_color(&smooth(33, 21, 0)).unwrap();
    video.finish().unwrap();
    for (name, mut video) in captures(&path) {
        assert_eq!(video.read_color().unwrap().dimensions(), (33, 21), "{name}");
    }
}

#[test]
fn bad_input_to_the_writer_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.mkv");
    let options = EncoderOptions {
        codec: VideoCodec::Mpeg4,
        ..Default::default()
    };
    for (w, h, rate) in [(0, 8, 25.0), (8, 0, 25.0), (8, 8, 0.0), (8, 8, f64::NAN)] {
        let made = FfmpegProgramWriter::new(&path, w, h, rate, &options);
        assert!(matches!(made, Err(VideoError::InvalidParameters(_))));
    }
    let Some(mut video) = writer(&path, (8, 8), 25.0, &options) else {
        return;
    };
    let wrong = video.write_color(&RgbImage::new(8, 9));
    assert!(matches!(wrong, Err(VideoError::InvalidParameters(_))));
    assert!(video.write(&GrayImage::new(7, 8)).is_err());
    assert!(matches!(
        video.finish(),
        Err(VideoError::InvalidParameters(_))
    ));
    assert!(!path.exists(), "without a frame no file is made");

    // Only ffmpeg knows that there is no such container.
    let mut video = writer(&dir.path().join("x.nothing"), (8, 8), 25.0, &options).unwrap();
    let mut failed = None;
    for _ in 0..1000 {
        if let Err(e) = video.write_color(&RgbImage::new(8, 8)) {
            failed = Some(e);
            break;
        }
    }
    let error = failed.unwrap_or_else(|| video.finish().unwrap_err());
    assert!(error.to_string().contains("x.nothing"), "{error}");
}

#[test]
fn create_and_open_work_with_any_file_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("-y %03d concat:a|b.mkv");
    let options = EncoderOptions {
        codec: VideoCodec::Ffv1,
        ..Default::default()
    };
    if writer(&path, (6, 4), 10.0, &options).is_none() {
        return;
    }
    let path = path.to_str().unwrap();
    // Dropping completes the file as well.
    create_video(path, 6, 4, 10.0, &options)
        .unwrap()
        .write_color(&noise(6, 4, 3))
        .unwrap();
    let mut video = open_video(path).unwrap();
    assert!(video.read_color().unwrap() == noise(6, 4, 3));
}
