//! `median_blur` must equal `cv2.medianBlur`: the exact median of the
//! `size x size` neighbourhood of each channel, with the border replicated.
//!
//! There was no median filter in the workspace. Reference checksums come from
//! OpenCV 4.13 through `tests/fixtures/generate_median.py`; the brute-force
//! filter below covers what OpenCV leaves undefined or does not accept.

use cv_imgproc::median_blur;
use image::{GrayImage, ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};

type Image<P> = ImageBuffer<P, Vec<<P as Pixel>::Subpixel>>;

/// `sum(byte[i] * ((i * 2654435761 + 1) mod 2^32)) mod 2^64`.
fn checksum(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().enumerate().fold(0, |acc, (i, b)| {
        let weight = (i as u64).wrapping_mul(2654435761).wrapping_add(1) & 0xffff_ffff;
        acc.wrapping_add(u64::from(b) * weight)
    })
}

/// Pseudo-random 32-bit values; the top bits are used.
fn noise(n: usize) -> impl Iterator<Item = u32> {
    let mut x = 1u32;
    (0..n).map(move |_| {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        x
    })
}

fn image<P: Pixel>(w: u32, h: u32, f: impl Fn(u32) -> P::Subpixel) -> Image<P> {
    let n = (w * h) as usize * usize::from(P::CHANNEL_COUNT);
    ImageBuffer::from_raw(w, h, noise(n).map(f).collect()).unwrap()
}

fn top8(v: u32) -> u8 {
    (v >> 24) as u8
}

/// The definition, one pixel at a time.
fn brute_force<P: Pixel>(
    src: &Image<P>,
    size: usize,
    order: impl Fn(&P::Subpixel, &P::Subpixel) -> std::cmp::Ordering,
) -> Image<P> {
    let (w, h) = (src.width() as i64, src.height() as i64);
    let r = size as i64 / 2;
    let mut out = src.clone();
    for (x, y, px) in out.enumerate_pixels_mut() {
        for (c, v) in px.channels_mut().iter_mut().enumerate() {
            let mut window = Vec::new();
            for dy in -r..=r {
                for dx in -r..=r {
                    let sx = (i64::from(x) + dx).clamp(0, w - 1) as u32;
                    let sy = (i64::from(y) + dy).clamp(0, h - 1) as u32;
                    window.push(src.get_pixel(sx, sy).channels()[c]);
                }
            }
            window.sort_by(&order);
            *v = window[window.len() / 2];
        }
    }
    out
}

/// Width, height, size, and checksums of 1, 3 and 4 channel `u8` noise.
const U8: &[(u32, u32, usize, [u64; 3])] = &[
    (
        61,
        47,
        3,
        [792674914196971, 2379149942923887, 3154457674257333],
    ),
    (
        61,
        47,
        5,
        [795790686559695, 2375243780959351, 3150257573151725],
    ),
    (
        61,
        47,
        7,
        [798651825803241, 2368241785233577, 3152378844031491],
    ),
    (
        61,
        47,
        9,
        [797806909130239, 2364982469615154, 3150386691797564],
    ),
    (
        61,
        47,
        21,
        [797471987901310, 2344901620817930, 3141884806450536],
    ),
    (
        61,
        47,
        101,
        [812305314159510, 2017044873442116, 2989760501731976],
    ),
    (
        700,
        90,
        5,
        [17174711985208709, 51558507122423075, 68736653339848222],
    ),
    (
        700,
        90,
        7,
        [17156921725364900, 51529330889308267, 68733737225719863],
    ),
    (
        700,
        90,
        31,
        [17171307899432086, 51462791027515930, 68807559296782711],
    ),
    (
        20,
        64,
        3,
        [356109507582865, 1058228114166963, 1414345577694182],
    ),
    (
        20,
        64,
        15,
        [350392055316156, 1066874549699544, 1405352133803704],
    ),
    (
        20,
        64,
        255,
        [328738935261088, 1060531534363497, 1115710058137676],
    ),
];

#[test]
fn u8_images_match_opencv() {
    for &(w, h, size, want) in U8 {
        let gray = median_blur(&image::<Luma<u8>>(w, h, top8), size).unwrap();
        let rgb = median_blur(&image::<Rgb<u8>>(w, h, top8), size).unwrap();
        let rgba = median_blur(&image::<Rgba<u8>>(w, h, top8), size).unwrap();
        let got = [gray.into_raw(), rgb.into_raw(), rgba.into_raw()].map(checksum);
        assert_eq!(got, want, "{w}x{h}, size {size}");
    }
}

/// Width, height, size, and checksums for `u16` gray and RGB and `f32` gray
/// and RGB noise.
const DEEP: &[(u32, u32, usize, [u64; 4])] = &[
    (
        61,
        47,
        3,
        [
            1586416099112826,
            4733292132513375,
            2237824382836518,
            6767691423200105,
        ],
    ),
    (
        61,
        47,
        5,
        [
            1573929896087645,
            4734863745858588,
            2208989654773745,
            6812407710995755,
        ],
    ),
    (
        8,
        33,
        3,
        [
            138970975935063,
            427311660419354,
            220860954196339,
            630688219784768,
        ],
    ),
    (
        8,
        33,
        5,
        [
            139432814353741,
            435377072844379,
            225154504212443,
            626161714010647,
        ],
    ),
];

#[test]
fn u16_and_f32_images_match_opencv() {
    for &(w, h, size, want) in DEEP {
        let u16_noise = |v: u32| (v >> 16) as u16;
        let f32_noise = |v: u32| (v >> 16) as f32 - 32768.0;
        let a = median_blur(&image::<Luma<u16>>(w, h, u16_noise), size).unwrap();
        let b = median_blur(&image::<Rgb<u16>>(w, h, u16_noise), size).unwrap();
        let c = median_blur(&image::<Luma<f32>>(w, h, f32_noise), size).unwrap();
        let d = median_blur(&image::<Rgb<f32>>(w, h, f32_noise), size).unwrap();
        let got = [
            checksum(a.into_raw().into_iter().flat_map(u16::to_le_bytes)),
            checksum(b.into_raw().into_iter().flat_map(u16::to_le_bytes)),
            checksum(c.into_raw().into_iter().flat_map(f32::to_le_bytes)),
            checksum(d.into_raw().into_iter().flat_map(f32::to_le_bytes)),
        ];
        assert_eq!(got, want, "{w}x{h}, size {size}");
    }
}

#[test]
fn small_images_and_large_kernels_match_the_definition() {
    for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 3), (17, 5), (33, 4)] {
        for size in [1, 3, 5, 7, 9, 21, 35] {
            let img = image::<LumaA<u8>>(w, h, top8);
            let want = brute_force(&img, size, u8::cmp);
            assert_eq!(median_blur(&img, size).unwrap(), want, "{w}x{h}, {size}");
        }
    }
    // More than 65535 pixels in the window.
    let img = image::<Luma<u8>>(5, 3, top8);
    let want = brute_force(&img, 257, u8::cmp);
    assert_eq!(median_blur(&img, 257).unwrap(), want);
}

/// OpenCV's result with NaN depends on the instruction set. Here NaN orders
/// after every number, so a pixel becomes NaN only where NaN is the majority.
#[test]
fn nan_orders_last() {
    for size in [3, 5] {
        let img = image::<Luma<f32>>(23, 11, |v| match v >> 28 {
            0..=4 => f32::NAN,
            5 => f32::INFINITY,
            6 => f32::NEG_INFINITY,
            k => k as f32 - 9.5,
        });
        let want = brute_force(&img, size, f32::total_cmp);
        let bits = |i: &Image<Luma<f32>>| i.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&median_blur(&img, size).unwrap()), bits(&want));
    }
    let mut depth = ImageBuffer::from_pixel(9, 9, Luma([2.0f32]));
    depth.put_pixel(4, 4, Luma([f32::NAN]));
    let out = median_blur(&depth, 3).unwrap();
    assert!(out.iter().all(|&v| v == 2.0));
}

#[test]
fn empty_images_and_bad_sizes() {
    assert_eq!(
        median_blur(&GrayImage::new(0, 5), 3).unwrap().dimensions(),
        (0, 5)
    );
    assert!(median_blur(&GrayImage::new(4, 4), 0).is_err());
    assert!(median_blur(&GrayImage::new(4, 4), 4).is_err());
    let deep = image::<Luma<u16>>(4, 4, |v| v as u16);
    assert!(median_blur(&deep, 7).is_err());
    assert_eq!(median_blur(&deep, 1).unwrap(), deep);
}

/// Run with `cargo test -p cv-imgproc --test median_blur_opencv_parity --
/// --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn time_median() {
    fn median_ms(mut f: impl FnMut()) -> f64 {
        let mut times: Vec<f64> = (0..11)
            .map(|_| {
                let start = std::time::Instant::now();
                f();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[5]
    }
    let gray = image::<Luma<u8>>(1920, 1080, top8);
    let rgb = image::<Rgb<u8>>(1920, 1080, top8);
    let depth = image::<Luma<f32>>(1920, 1080, |v| (v >> 16) as f32);
    let words = image::<Luma<u16>>(1920, 1080, |v| (v >> 16) as u16);
    for threads in [1, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| {
            for size in [3, 5, 7, 9, 15, 31, 63] {
                let g = median_ms(|| drop(median_blur(&gray, size).unwrap()));
                let c = median_ms(|| drop(median_blur(&rgb, size).unwrap()));
                println!("{threads}T u8 {size}: gray {g:.2}, rgb {c:.2} ms");
            }
            for size in [3, 5] {
                let d = median_ms(|| drop(median_blur(&words, size).unwrap()));
                let f = median_ms(|| drop(median_blur(&depth, size).unwrap()));
                println!("{threads}T {size}: u16 {d:.2}, f32 {f:.2} ms");
            }
        });
    }
}
