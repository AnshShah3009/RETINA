//! Points near the border of the image: the coarse levels of the pyramid, which
//! find large motions, must serve them too. For the flow (12, -6) OpenCV 5.1 loses or
//! misplaces 20 % of the points at the edge, 8.5 % near it and 1.6 % elsewhere.

use cv_video::optical_flow::LucasKanade;
use image::{GrayImage, Luma};

const SIZE: (u32, u32) = (640, 480);

/// Smooth random texture, seen from `(left, top)`.
fn view(texture: &[f32], width: usize, left: usize, top: usize) -> GrayImage {
    GrayImage::from_fn(SIZE.0, SIZE.1, |x, y| {
        Luma([texture[(y as usize + top) * width + x as usize + left].round() as u8])
    })
}

/// Noise after three box filters, stretched to 0..255.
fn texture(width: usize, height: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut noise: Vec<f32> = (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32
        })
        .collect();
    for _ in 0..3 {
        for (step, line, lines, next) in [(1, width, height, width), (width, height, width, 1)] {
            let source = noise.clone();
            for l in 0..lines {
                for i in 0..line {
                    let near = i.saturating_sub(2)..(i + 3).min(line);
                    let n = near.len() as f32;
                    noise[l * next + i * step] =
                        near.map(|k| source[l * next + k * step]).sum::<f32>() / n;
                }
            }
        }
    }
    let (low, high) = noise
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    noise
        .iter()
        .map(|v| (v - low) / (high - low) * 255.0)
        .collect()
}

/// Shares of the points that were lost, and that are off by more than a pixel, by
/// their distance from the border: below 10 pixels, below 40, and the others.
fn shares(flow: (i32, i32)) -> [(f64, f64); 3] {
    let (width, height) = (800, 600);
    let scene = texture(width, height);
    let first = view(&scene, width, 60, 60);
    let second = view(
        &scene,
        width,
        (60 - flow.0) as usize,
        (60 - flow.1) as usize,
    );
    let inside = |x: f32, y: f32| {
        x >= 0.0 && y >= 0.0 && x <= SIZE.0 as f32 - 1.0 && y <= SIZE.1 as f32 - 1.0
    };
    let points: Vec<(f32, f32)> = (0..SIZE.1)
        .step_by(7)
        .flat_map(|y| (0..SIZE.0).step_by(7).map(move |x| (x as f32, y as f32)))
        .filter(|p| inside(p.0 + flow.0 as f32, p.1 + flow.1 as f32))
        .collect();
    let found = LucasKanade::new().track_points(&first, &second, &points);
    let mut counts = [[0usize; 3]; 3];
    for (p, q) in points.iter().zip(&found) {
        let near = p.0.min(p.1);
        let far = (SIZE.0 as f32 - 1.0 - p.0).min(SIZE.1 as f32 - 1.0 - p.1);
        let band = &mut counts[match near.min(far) {
            d if d < 10.0 => 0,
            d if d < 40.0 => 1,
            _ => 2,
        }];
        band[0] += 1;
        match q {
            None => band[1] += 1,
            Some(q) => {
                let off = (q.0 - p.0 - flow.0 as f32).hypot(q.1 - p.1 - flow.1 as f32);
                band[2] += usize::from(off > 1.0);
            }
        }
    }
    counts.map(|[n, lost, wrong]| (lost as f64 / n as f64, wrong as f64 / n as f64))
}

#[test]
fn points_near_the_border_are_tracked_as_well_as_the_others() {
    let all = [(12, -6), (-9, 9), (2, 1), (0, 0)].map(|flow| (flow, shares(flow)));
    println!("lost and wrong: {all:.3?}");
    for (flow, [edge, border, inner]) in all {
        assert!(inner.0 + inner.1 < 0.02, "{flow:?}: inner {inner:?}");
        assert!(border.0 + border.1 < 0.07, "{flow:?}: border {border:?}");
        assert!(edge.0 + edge.1 < 0.1, "{flow:?}: edge {edge:?}");
    }
}

#[test]
fn windows_of_every_size_at_every_place() {
    let frame = GrayImage::from_fn(40, 30, |x, y| Luma([(x * x * 7 + y * y * 5 + x * y) as u8]));
    let places = [-1.0f32, 0.0, 0.5, 1.0, 14.25, 28.5, 29.0, 38.75, 39.0, 40.0];
    let points: Vec<_> = places
        .iter()
        .flat_map(|&x| places.map(|y| (x, y)))
        .collect();
    for size in [1, 2, 3, 5, 7, 9, 15, 17, 31, 63] {
        let method = LucasKanade::new().with_window_size(size);
        let tracked = method.track_points(&frame, &frame, &points);
        for (from, to) in points.iter().zip(tracked) {
            if let Some(to) = to {
                let moved = (to.0 - from.0).hypot(to.1 - from.1);
                assert!(moved < 1e-3, "window {size}: {from:?} to {to:?}");
            }
        }
    }
}
