//! Colour, times and seeking of the sources that need no FFmpeg.
#![forbid(unsafe_code)]

use cv_videoio::backends::{GifCapture, PngSequenceCapture, PngSequenceWriter};
use cv_videoio::{VideoCapture, VideoError, VideoWriter, open_video};
use image::codecs::gif::GifEncoder;
use image::{Delay, Frame, GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use std::time::Duration;

const COLOURS: [[u8; 3]; 4] = [[250, 10, 20], [30, 240, 50], [60, 70, 230], [90, 90, 90]];

/// One colour per frame, each shown for the given time.
fn gif(delays_ms: &[u32]) -> (tempfile::TempDir, GifCapture) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.gif");
    let mut encoder = GifEncoder::new(std::fs::File::create(&path).unwrap());
    for (&ms, [r, g, b]) in delays_ms.iter().zip(COLOURS) {
        let picture = RgbaImage::from_pixel(5, 3, Rgba([r, g, b, 255]));
        let delay = Delay::from_numer_denom_ms(ms, 1);
        encoder
            .encode_frame(Frame::from_parts(picture, 0, 0, delay))
            .unwrap();
    }
    drop(encoder);
    let capture = GifCapture::new(&path).unwrap();
    (dir, capture)
}

fn colour(capture: &mut dyn VideoCapture) -> [u8; 3] {
    let frame = capture.read_color().unwrap();
    assert_eq!(frame.dimensions(), (5, 3));
    assert!(frame.pixels().all(|p| p == frame.get_pixel(0, 0)));
    frame.get_pixel(0, 0).0
}

fn seeks_like_a_video(capture: &mut dyn VideoCapture) {
    assert_eq!(capture.frame_count(), Some(4));
    assert_eq!(capture.frame_size(), Some((5, 3)));
    for i in [3usize, 0, 2, 2, 1] {
        capture.seek_frame(i as u64).unwrap();
        assert_eq!(capture.position(), Some(i as u64));
        assert!(
            capture.retrieve_color().is_err(),
            "nothing grabbed after a seek"
        );
        assert_eq!(colour(capture), COLOURS[i]);
        assert_eq!(capture.position(), Some(i as u64 + 1));
    }
    capture.seek_frame(4).unwrap();
    assert!(capture.read_color().unwrap_err().is_end_of_stream());
    let beyond = capture.seek_frame(5);
    assert!(matches!(beyond, Err(VideoError::InvalidParameters(_))));
}

#[test]
fn gif_has_colour_times_and_seeking() {
    let (_dir, mut capture) = gif(&[100, 200, 50, 50]);
    // 4 frames in 0.4 s.
    assert_eq!(capture.frame_rate(), Some(10.0));
    assert_eq!(capture.position(), Some(0));
    assert_eq!(capture.timestamp(), None);
    let mut times = Vec::new();
    for expected in COLOURS {
        assert_eq!(colour(&mut capture), expected);
        times.push(capture.timestamp().unwrap().as_millis());
    }
    assert_eq!(times, [0, 100, 300, 350]);
    seeks_like_a_video(&mut capture);

    for (ms, frame) in [(0, 0), (1, 1), (100, 1), (301, 3), (350, 3)] {
        capture.seek_time(Duration::from_millis(ms)).unwrap();
        assert_eq!(colour(&mut capture), COLOURS[frame], "{ms} ms");
    }
    capture.seek_time(Duration::from_millis(351)).unwrap();
    assert!(capture.read().unwrap_err().is_end_of_stream());
}

#[test]
fn a_gif_without_delays_has_no_rate() {
    let (_dir, mut capture) = gif(&[0]);
    assert_eq!(capture.frame_rate(), None);
    assert_eq!(capture.frame_count(), Some(1));
    assert_eq!(colour(&mut capture), COLOURS[0]);
}

#[test]
fn image_folder_has_colour_and_seeking_but_no_times() {
    let dir = tempfile::tempdir().unwrap();
    let mut writer = PngSequenceWriter::new(dir.path(), "f").unwrap();
    for rgb in COLOURS {
        writer
            .write_color(&RgbImage::from_pixel(5, 3, Rgb(rgb)))
            .unwrap();
    }
    writer.finish().unwrap();
    let mut capture = PngSequenceCapture::new(dir.path()).unwrap();
    assert_eq!(capture.frame_rate(), None);
    seeks_like_a_video(&mut capture);
    capture.seek_frame(0).unwrap();
    capture.grab().unwrap();
    assert_eq!(capture.timestamp(), None);
    assert!(capture.seek_time(Duration::ZERO).is_err());
}

#[test]
fn grey_images_give_equal_channels_and_both_forms_of_one_grab() {
    let dir = tempfile::tempdir().unwrap();
    let mut writer = PngSequenceWriter::new(dir.path(), "f").unwrap();
    writer
        .write(&GrayImage::from_pixel(1, 1, Luma([200])))
        .unwrap();
    let mut capture = open_video(dir.path().to_str().unwrap()).unwrap();
    capture.grab().unwrap();
    assert_eq!(
        capture.retrieve_color().unwrap().get_pixel(0, 0).0,
        [200; 3]
    );
    assert_eq!(capture.retrieve().unwrap().get_pixel(0, 0).0, [200]);
}
