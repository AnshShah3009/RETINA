//! `BlockMatcher` gives one answer, whichever device it runs on.
//!
//! The GPU path dropped the metric, so `SSD` and `NCC` ran as `SAD`; passed
//! `max - min` as the number of disparities, so the last one was never tried;
//! and dropped the uniqueness test, the one-larger window of an even
//! `block_size` and the NaN frame of pixels without a full window.

use cv_calib3d::stereo_matching::{BlockMatcher, DisparityMap, MatchingMetric, StereoMatcherCtx};
use cv_runtime::orchestrator::RuntimeRunner;
use image::{GrayImage, Luma};

/// Random texture with a brightness change between the cameras, so that the
/// three metrics disagree. `left(x) = right(x - disparity)` up to that change.
fn pair(w: u32, h: u32, disparity: i32) -> (GrayImage, GrayImage) {
    let texel = |x: i64, y: u32| {
        let mut h = ((x + 1000) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (y as u64 + 1).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (h >> 56) as u8
    };
    (
        GrayImage::from_fn(w, h, |x, y| Luma([texel(x as i64, y)])),
        GrayImage::from_fn(w, h, |x, y| {
            Luma([texel(x as i64 + disparity as i64, y) / 2 + 60])
        }),
    )
}

fn cpu() -> RuntimeRunner {
    RuntimeRunner::Sync(cv_runtime::registry().unwrap().default_cpu().id())
}

fn gpu() -> Option<RuntimeRunner> {
    let gpu = cv_runtime::registry().unwrap().default_gpu();
    if gpu.is_none() {
        println!("no GPU: skipping the GPU half");
    }
    gpu.map(|g| RuntimeRunner::Sync(g.id()))
}

fn assert_same(cpu: &DisparityMap, gpu: &DisparityMap, what: &str) {
    assert_eq!(cpu.data.len(), gpu.data.len(), "{what}");
    let differing = cpu
        .data
        .iter()
        .zip(&gpu.data)
        .filter(|(a, b)| a != b && !(a.is_nan() && b.is_nan()))
        .count();
    assert_eq!(differing, 0, "{what}: pixels of {}", cpu.data.len());
}

#[test]
fn every_option_gives_the_cpu_answer_on_a_gpu() {
    let Some(gpu) = gpu() else { return };
    let (left, right) = pair(61, 33, 9);
    for (name, metric) in [
        ("SAD", MatchingMetric::SAD),
        ("SSD", MatchingMetric::SSD),
        ("NCC", MatchingMetric::NCC),
    ] {
        for block_size in [1, 4, 5] {
            for range in [(0, 9), (-3, 12), (9, 9), (5, 4)] {
                for uniqueness_ratio in [0.0, 0.15] {
                    let matcher = BlockMatcher {
                        block_size,
                        min_disparity: range.0,
                        max_disparity: range.1,
                        metric,
                        uniqueness_ratio,
                    };
                    assert_same(
                        &matcher.compute_ctx(&left, &right, &cpu()).unwrap(),
                        &matcher.compute_ctx(&left, &right, &gpu).unwrap(),
                        &format!(
                            "{name}, block {block_size}, range {range:?}, \
                             uniqueness {uniqueness_ratio}"
                        ),
                    );
                }
            }
        }
    }
}

/// The true disparity is the last one of the range.
#[test]
fn the_last_disparity_is_tried() {
    let (left, _) = pair(80, 21, 0);
    let right = GrayImage::from_fn(80, 21, |x, y| *left.get_pixel((x + 12).min(79), y));
    let matcher = BlockMatcher {
        uniqueness_ratio: 0.0,
        ..BlockMatcher::new()
            .with_block_size(5)
            .with_disparity_range(0, 12)
    };
    for runner in [Some(cpu()), gpu()].into_iter().flatten() {
        let map = matcher.compute_ctx(&left, &right, &runner).unwrap();
        for x in 14..78 {
            assert_eq!(map.get(x, 10), 12.0, "column {x}");
        }
    }
}

/// Images without a single full window, and empty ones.
#[test]
fn images_smaller_than_the_window_have_no_match() {
    for (w, h) in [(0, 0), (1, 1), (4, 9)] {
        let img = GrayImage::from_pixel(w, h, Luma([7]));
        for runner in [Some(cpu()), gpu()].into_iter().flatten() {
            let map = BlockMatcher::new()
                .compute_ctx(&img, &img, &runner)
                .unwrap();
            assert_eq!(map.data.len(), (w * h) as usize);
            assert!(map.data.iter().all(|d| d.is_nan()), "{w}x{h}");
        }
    }
}
