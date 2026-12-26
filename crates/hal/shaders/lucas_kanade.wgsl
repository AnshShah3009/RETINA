// GPU pyramidal Lucas-Kanade sparse optical flow (Bouguet / OpenCV
// calcOpticalFlowPyrLK). One thread tracks one feature at one pyramid level.
//
// At level L the feature sits at p / 2^L. The template window of `prev` is
// sampled bilinearly around that point (the feature, never the running
// estimate); `next` is sampled bilinearly at p / 2^L + g + v, where g is the
// guess carried from the coarser level and v the in-level residual flow. On
// exit the guess for the next finer level is 2 (g + v) (or g + v at level 0).
// The same steps as `cpu::lucas_kanade`.

struct Params {
    num_points: u32,
    window_radius: i32,
    max_iters: u32,
    // Absolute floor: lambda_min(G) < min_eigenvalue rejects the track.
    // Video's pyramidal LK uses 1e-4, not a fraction of the trace.
    min_eigenvalue: f32,
}

struct Point {
    x: f32,
    y: f32,
}

@group(0) @binding(0) var<storage, read> prev_img: array<f32>;
@group(0) @binding(1) var<storage, read> next_img: array<f32>;
// Feature positions in level-0 coordinates.
@group(0) @binding(2) var<storage, read> points: array<Point>;
// Flow guess g at this level on entry; guess for the next level on exit.
@group(0) @binding(3) var<storage, read_write> guess: array<Point>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<uniform> level_params: vec4<u32>; // w, h, level, unused

// Offsets from a point, ends included, of the pixels of its window that count.
struct Window {
    low: vec2<i32>,
    high: vec2<i32>,
}

// The pixels whose samples need nothing but pixels that are `margin` or more
// away from the border.
fn window_around(at: vec2<f32>, margin: i32) -> Window {
    let first = vec2<i32>(floor(at));
    let last = vec2<i32>(level_params.xy) - 2 - margin;
    let r = vec2<i32>(params.window_radius);
    return Window(max(vec2<i32>(margin) - first, -r), min(last - first, r));
}

fn area(window: Window) -> i32 {
    let size = max(window.high - window.low + 1, vec2<i32>(0));
    return size.x * size.y;
}

fn prev_row(y: i32, x: i32) -> vec4<f32> {
    let i = u32(y) * level_params.x + u32(x);
    return vec4<f32>(prev_img[i], prev_img[i + 1u], prev_img[i + 2u], prev_img[i + 3u]);
}

// The previous image at (x + t.x, y + t.y), then its gradient with Scharr's
// filter as in OpenCV: a central difference, smoothed across.
fn sample_prev(x: i32, y: i32, t: vec2<f32>) -> vec3<f32> {
    let r0 = prev_row(y - 1, x - 1);
    let r1 = prev_row(y, x - 1);
    let r2 = prev_row(y + 1, x - 1);
    let r3 = prev_row(y + 2, x - 1);
    let above = mix(r0, r1, t.y);
    let middle = mix(r1, r2, t.y);
    let below = mix(r2, r3, t.y);
    let u = mix(above.xyz, above.yzw, t.x);
    let m = mix(middle.xyz, middle.yzw, t.x);
    let d = mix(below.xyz, below.yzw, t.x);
    let falling = d.z - u.x;
    let rising = u.z - d.x;
    return vec3<f32>(
        m.y,
        (m.z - m.x) * (10.0 / 32.0) + (falling + rising) * (3.0 / 32.0),
        (d.y - u.y) * (10.0 / 32.0) + (falling - rising) * (3.0 / 32.0),
    );
}

fn sample_next(x: i32, y: i32, t: vec2<f32>) -> f32 {
    let w = level_params.x;
    let i = u32(y) * w + u32(x);
    let above = mix(next_img[i], next_img[i + 1u], t.x);
    let below = mix(next_img[i + w], next_img[i + w + 1u], t.x);
    return mix(above, below, t.y);
}

// Structure tensor and right-hand side over a window, for a point that is at
// `at` in the previous and at `there` in the next image. The gradients are
// turned so that `axis` is their x.
struct Equations {
    xx: f32,
    xy: f32,
    yy: f32,
    b: vec2<f32>,
}

fn equations(at: vec2<f32>, there: vec2<f32>, window: Window, axis: vec2<f32>) -> Equations {
    let from_first = vec2<i32>(floor(at));
    let to_first = vec2<i32>(floor(there));
    let from_part = at - floor(at);
    let to_part = there - floor(there);
    var e = Equations(0.0, 0.0, 0.0, vec2<f32>(0.0));
    for (var dy = window.low.y; dy <= window.high.y; dy++) {
        for (var dx = window.low.x; dx <= window.high.x; dx++) {
            let old = sample_prev(from_first.x + dx, from_first.y + dy, from_part);
            let less = old.x - sample_next(to_first.x + dx, to_first.y + dy, to_part);
            let g = vec2<f32>(dot(axis, old.yz), axis.x * old.z - axis.y * old.y);
            e.xx += g.x * g.x;
            e.xy += g.x * g.y;
            e.yy += g.y * g.y;
            e.b += g * less;
        }
    }
    return e;
}

// Whether the determinant is the difference of two large numbers, as along an
// edge: its rounding would pass for texture.
fn cancels(e: Equations) -> bool {
    return e.xx * e.yy - e.xy * e.xy < 1e-2 * e.xx * e.yy;
}

// The direction of the larger eigenvalue. Of the two rows of the matrix that
// give it, the one without cancellation.
fn main_axis(e: Equations) -> vec2<f32> {
    let half = 0.5 * (e.xx - e.yy);
    let long = abs(half) + length(vec2<f32>(half, e.xy));
    return normalize(select(vec2<f32>(e.xy, long), vec2<f32>(long, e.xy), half >= 0.0));
}

fn textured(e: Equations) -> bool {
    let larger = 0.5 * (e.xx + e.yy + length(vec2<f32>(e.xx - e.yy, 2.0 * e.xy)));
    let det = e.xx * e.yy - e.xy * e.xy;
    return det > 0.0 && det >= params.min_eigenvalue * larger;
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    // 1-D range dispatched as a 2-D grid so no axis exceeds 65535
    // workgroups (see gpu_kernels::dispatch_1d); surplus tail invocations
    // fall out at the bounds check below.
    let idx = global_id.x + global_id.y * num_wg.x * 64u;
    if (idx >= params.num_points) { return; }

    let level = level_params.z;
    let s = 1.0 / f32(1u << level);
    // Far outside is outside; the window calculation needs numbers that fit.
    let far = vec2<f32>(1e6);
    let p = clamp(vec2<f32>(points[idx].x, points[idx].y) * s, -far, far);
    let g = vec2<f32>(guess[idx].x, guess[idx].y);

    // Only the pixels of the window that lie in both images count, at least a
    // fifth of them: in a corner of the image a quarter is left.
    let side = 2 * params.window_radius + 1;
    let least = max(side * side / 5, 1);
    // The outermost pixels have no central difference.
    let window = window_around(p, 1);

    var motion = g;
    var tracked = area(window) >= least;
    // Turned to the axes of the structure tensor once that is needed: its small
    // eigenvalue is a sum of squares then, not a difference.
    var axis = vec2<f32>(1.0, 0.0);
    if (tracked && params.max_iters == 0u) {
        var e = equations(p, p, window, axis);
        if (cancels(e)) {
            e = equations(p, p, window, main_axis(e));
        }
        tracked = textured(e);
    }
    var last = vec2<f32>(0.0, 0.0);
    for (var iter = 0u; tracked && iter < params.max_iters; iter++) {
        let there = clamp(p + motion, -far, far);
        let around = window_around(there, 0);
        let seen = Window(max(window.low, around.low), min(window.high, around.high));
        if (area(seen) < least) {
            tracked = false;
            break;
        }
        var e = equations(p, there, seen, axis);
        if (cancels(e)) {
            let turn = main_axis(e);
            axis = vec2<f32>(axis.x * turn.x - axis.y * turn.y, axis.x * turn.y + axis.y * turn.x);
            e = equations(p, there, seen, axis);
        }
        if (!textured(e)) {
            tracked = false;
            break;
        }
        let turned = vec2<f32>(e.yy * e.b.x - e.xy * e.b.y, e.xx * e.b.y - e.xy * e.b.x)
            / (e.xx * e.yy - e.xy * e.xy);
        let delta = turned.x * axis + turned.y * vec2<f32>(-axis.y, axis.x);
        motion += delta;
        if (dot(delta, delta) < 1e-4) { break; }
        // OpenCV's oscillation guard: a step that undoes the previous one means
        // the minimum lies between them.
        if (iter > 0u && all(abs(delta + last) < vec2<f32>(0.01))) {
            motion -= 0.5 * delta;
            break;
        }
        last = delta;
    }

    if (!tracked) {
        // A coarse level that cannot help leaves the guess as it is. Without
        // the finest one there is no track, and a zero residual would report
        // the original point.
        motion = g;
        if (level == 0u) {
            motion = vec2<f32>(bitcast<f32>(0x7fc00000u));
        }
    }
    if (level > 0u) {
        motion *= 2.0;
    }
    guess[idx] = Point(motion.x, motion.y);
}
