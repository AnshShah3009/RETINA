//! `Mog2` with shadow detection or colour frames against
//! `cv2.createBackgroundSubtractorMOG2`, OpenCV 5.1 (4.13 gives the same).
//!
//! `detect_shadows` had no effect, and a frame of several channels was an
//! error. Reference values come from `tests/fixtures/generate_mog2.py`.

use cv_core::{CpuTensor, TensorShape};
use cv_hal::compute::ComputeDevice;
use cv_hal::cpu::CpuBackend;
use cv_video::mog2::Mog2;

const W: usize = 61;
const H: usize = 37;
const FRAMES: usize = 60;

/// A textured background with noise and a lamp that flickers. From frame 25 on
/// an object moves over it, with a shadow below.
fn frame(t: usize, channels: usize) -> CpuTensor<u8> {
    let mut planes = Vec::with_capacity(channels * W * H);
    for c in 0..channels {
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) * channels + c + t * 65537;
                let mut n = (i as u32).wrapping_mul(2654435761);
                n = (n ^ (n >> 15)).wrapping_mul(2246822519) >> 29;
                let mut v = 40 + (x * 3 + y * 2 + c * 35) % 160;
                if x < 6 && t / 3 % 2 == 1 {
                    v += 50;
                }
                if t >= 25 && (t - 20..t - 6).contains(&x) {
                    match y {
                        8..18 => v = 235 - c * 60,
                        18..28 => v = v * 7 / 10,
                        _ => {}
                    }
                }
                planes.push((v + n as usize) as u8);
            }
        }
    }
    CpuTensor::from_vec(planes, TensorShape::new(channels, H, W)).unwrap()
}

/// `sum(byte[i] * ((i * 2654435761 + 1) mod 2^32)) mod 2^64`.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().enumerate().fold(0, |sum, (i, &v)| {
        let weight = (i as u32).wrapping_mul(2654435761).wrapping_add(1);
        sum.wrapping_add(u64::from(v) * u64::from(weight))
    })
}

fn masks(
    channels: usize,
    shadows: bool,
    rate: f32,
    device: &ComputeDevice,
    frames: usize,
) -> Vec<u8> {
    let mut mog2 = Mog2::new(40, 16.0, shadows);
    let mut masks = Vec::new();
    for t in 0..frames {
        let mask = mog2
            .apply_ctx(&frame(t, channels), rate, device)
            .expect("colour frames and shadows are supported");
        assert_eq!(mask.shape, TensorShape::new(1, H, W));
        masks.extend_from_slice(mask.as_slice().unwrap());
    }
    masks
}

/// Channels, `detect_shadows`, learning rate; checksum of the masks of all
/// frames, and how often the last mask holds 0, 127 and 255.
type Case = (usize, bool, f32, u64, [usize; 3]);

const OPENCV: [Case; 7] = [
    (1, true, -1.0, 2146159835041527, [2177, 40, 40]),
    (3, true, -1.0, 2153248228470376, [2177, 40, 40]),
    (3, false, -1.0, 3329182914121320, [2177, 0, 80]),
    (4, true, -1.0, 2158655179094253, [2177, 40, 40]),
    (3, true, 0.25, 1068871119056636, [2217, 40, 0]),
    (1, true, 0.0, 8174950997869230, [1791, 104, 362]),
    (3, true, 1.0, 36933165632701850, [0, 2257, 0]),
];

#[test]
fn masks_equal_opencv() {
    let cpu = CpuBackend::new().unwrap();
    let cpu = ComputeDevice::Cpu(&cpu);
    for (channels, shadows, rate, sum, counts) in OPENCV {
        let masks = masks(channels, shadows, rate, &cpu, FRAMES);
        let last = &masks[masks.len() - W * H..];
        let count = |v: u8| last.iter().filter(|&&m| m == v).count();
        let case = format!("{channels} channels, shadows {shadows}, rate {rate}");
        assert_eq!([count(0), count(127), count(255)], counts, "{case}");
        assert_eq!(checksum(&masks), sum, "{case}");
    }
}

/// A grey object on a red wall is foreground, though both have the same grey
/// value: only colour tells them apart.
#[test]
fn colour_separates_what_grey_cannot() {
    let cpu = CpuBackend::new().unwrap();
    let cpu = ComputeDevice::Cpu(&cpu);
    let area = 16 * 16;
    let planes = |rgb: [u8; 3]| rgb.iter().flat_map(|&v| vec![v; area]).collect();
    let image = |rgb| CpuTensor::from_vec(planes(rgb), TensorShape::new(3, 16, 16)).unwrap();
    let mut mog2 = Mog2::new(100, 16.0, false);
    for _ in 0..10 {
        mog2.apply_ctx(&image([200, 40, 40]), -1.0, &cpu).unwrap();
    }
    let mask = mog2.apply_ctx(&image([88, 88, 88]), -1.0, &cpu).unwrap();
    assert_eq!(mask.as_slice().unwrap(), vec![255; area]);
}

#[test]
fn a_new_size_or_channel_count_restarts_the_model() {
    let cpu = CpuBackend::new().unwrap();
    let cpu = ComputeDevice::Cpu(&cpu);
    let mut mog2 = Mog2::new(40, 16.0, true);
    for t in 0..5 {
        mog2.apply_ctx(&frame(t, 3), -1.0, &cpu).unwrap();
    }
    // The first mask of a new model holds no background. OpenCV calls all of it
    // shadow, because each pixel equals the component it has just made.
    let grey = mog2.apply_ctx(&frame(5, 1), -1.0, &cpu).unwrap();
    assert!(grey.as_slice().unwrap().iter().all(|&v| v == 127));
    let small = CpuTensor::from_vec(vec![9; 6], TensorShape::new(1, 2, 3)).unwrap();
    let small = mog2.apply_ctx(&small, -1.0, &cpu).unwrap();
    assert_eq!(small.shape, TensorShape::new(1, 2, 3));
    assert!(small.as_slice().unwrap().iter().all(|&v| v == 127));
}

#[test]
fn unusual_input_does_not_panic() {
    let cpu = CpuBackend::new().unwrap();
    let cpu = ComputeDevice::Cpu(&cpu);
    let mut mog2 = Mog2::new(0, f32::NAN, true);
    for (c, h, w) in [(3, 0, 5), (3, 5, 0), (1, 0, 0)] {
        let empty = CpuTensor::<u8>::from_vec(vec![], TensorShape::new(c, h, w)).unwrap();
        let mask = mog2.apply_ctx(&empty, -1.0, &cpu).unwrap();
        assert_eq!(mask.shape, TensorShape::new(1, h, w));
    }
    let one = CpuTensor::from_vec(vec![1, 2, 3], TensorShape::new(3, 1, 1)).unwrap();
    for rate in [f32::NAN, f32::INFINITY, 0.0, 5.0, -1.0] {
        let mask = mog2.apply_ctx(&one, rate, &cpu).unwrap();
        assert!([0, 127, 255].contains(&mask.as_slice().unwrap()[0]));
    }
    for channels in [0, 5] {
        let shape = TensorShape::new(channels, 1, 1);
        let frame = CpuTensor::from_vec(vec![1; channels], shape).unwrap();
        assert!(mog2.apply_ctx(&frame, -1.0, &cpu).is_err(), "{channels}");
    }
}

/// Both kinds of model on one `Mog2`: grey frames without shadows keep the
/// model of the compute backend.
#[test]
fn grey_and_colour_frames_may_alternate() {
    let cpu = CpuBackend::new().unwrap();
    let cpu = ComputeDevice::Cpu(&cpu);
    let mut mog2 = Mog2::new(40, 16.0, false);
    for (t, channels) in [1, 1, 3, 3, 1, 3].into_iter().enumerate() {
        let mask = mog2.apply_ctx(&frame(t, channels), -1.0, &cpu).unwrap();
        assert_eq!(mask.shape, TensorShape::new(1, H, W));
    }
}

#[test]
fn a_gpu_device_gives_the_same_masks() {
    let Ok(gpu) = pollster::block_on(cv_hal::gpu::GpuContext::init_global()) else {
        println!("skipped, no adapter");
        return;
    };
    let cpu = CpuBackend::new().unwrap();
    let (on_cpu, on_gpu) = (ComputeDevice::Cpu(&cpu), ComputeDevice::Gpu(gpu));
    for channels in [1, 3] {
        let want = masks(channels, true, -1.0, &on_cpu, 30);
        assert_eq!(masks(channels, true, -1.0, &on_gpu, 30), want);
    }
}

/// `--ignored --nocapture`, with `RAYON_NUM_THREADS` for the thread count.
#[test]
#[ignore]
fn time_mog2() {
    let cpu = CpuBackend::new().unwrap();
    let cpu = ComputeDevice::Cpu(&cpu);
    let (w, h) = (1920, 1080);
    for (channels, shadows) in [(1, false), (1, true), (3, false), (3, true)] {
        let mut mog2 = Mog2::new(500, 16.0, shadows);
        let mut noise = 1u32;
        let mut times: Vec<f64> = (0..20)
            .map(|_| {
                let data = (0..channels * w * h).map(|i| {
                    noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
                    (i % w / 10) as u8 + (noise >> 28) as u8
                });
                let shape = TensorShape::new(channels, h, w);
                let frame = CpuTensor::from_vec(data.collect(), shape).unwrap();
                let start = std::time::Instant::now();
                mog2.apply_ctx(&frame, -1.0, &cpu).unwrap();
                start.elapsed().as_secs_f64() * 1e3
            })
            .skip(5)
            .collect();
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        println!("{channels} channels, shadows {shadows}: {median:.1} ms");
    }
}
