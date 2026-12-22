// GPU Undistort Kernel
// Directly computes undistorted coordinates and samples the source image.

struct CameraParams {
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    ifx: f32, // 1/fx
    ify: f32, // 1/fy
    k1: f32,
    k2: f32,
    p1: f32,
    p2: f32,
    k3: f32,
    _pad: u32,
}

struct ImageParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    interpolation: u32, // 0: Nearest, 1: Linear, 2: Cubic
    border_mode: u32,   // 0: Constant, 1: Replicate, 2: Wrap, 3: Reflect, 4: Reflect101
    border_val: f32,
    _pad: u32,
}

// The host binds f32 tensors, one element per pixel. These bindings were
// `array<u32>` read as four packed bytes per word, so every sample was a byte
// of some f32's bit pattern.
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> cam: CameraParams;
@group(0) @binding(3) var<uniform> img: ImageParams;
@group(0) @binding(4) var<uniform> rect_mat: mat3x3<f32>; // Inv Rectification * Inv NewK

// Coordinates beyond this many pixels, and NaN, fold onto it: `i32()` of them is
// not defined, and the interpolation weights would be NaN. The bit test is there
// because a shader compiler may assume `c != c` is false.
const FAR: f32 = 1048576.0;

fn finite_coord(c: f32) -> f32 {
    if ((bitcast<u32>(c) & 0x7FFFFFFFu) > 0x7F800000u) {
        return -FAR;
    }
    return clamp(c, -FAR, FAR);
}

fn map_coord(coord: i32, len: u32, mode: u32) -> i32 {
    let n = i32(len);
    // Divisor guard (docs/wgsl_int_div_audit.md): an empty source axis, or one
    // too long for i32, has no pixel to fold onto. Returning the border here
    // keeps every `%` below at n >= 1, so `n`, `2 * n` and (n > 1)
    // `2 * n - 2` are never 0 or -1.
    if (n <= 0) { return -1; }
    if (mode == 0u) { // Constant
        if (coord < 0 || coord >= n) { return -1; }
        return coord;
    } else if (mode == 1u) { // Replicate
        return clamp(coord, 0, n - 1);
    } else if (mode == 2u) { // Wrap
        var c = coord % n;
        if (c < 0) { c += n; }
        return c;
    } else if (mode == 3u) { // Reflect
        let period = 2 * n;
        var c = coord % period;
        if (c < 0) { c += period; }
        if (c >= n) { c = period - c - 1; }
        return c;
    } else if (mode == 4u) { // Reflect101
        if (n == 1) { return 0; }
        let period = 2 * n - 2;
        var c = coord % period;
        if (c < 0) { c += period; }
        if (c >= n) { c = period - c; }
        return c;
    }
    return -1;
}

fn get_pixel(x: i32, y: i32) -> f32 {
    let ix = map_coord(x, img.src_w, img.border_mode);
    let iy = map_coord(y, img.src_h, img.border_mode);
    
    if (ix < 0 || iy < 0) {
        return img.border_val;
    }
    
    return input_data[u32(iy) * img.src_w + u32(ix)];
}

fn sample_bilinear(x: f32, y: f32) -> f32 {
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    
    let dx = x - f32(x0);
    let dy = y - f32(y0);
    
    let p00 = get_pixel(x0, y0);
    let p10 = get_pixel(x1, y0);
    let p01 = get_pixel(x0, y1);
    let p11 = get_pixel(x1, y1);
    
    return mix(mix(p00, p10, dx), mix(p01, p11, dx), dy);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x_dst = global_id.x;
    let y_dst = global_id.y;
    
    if (x_dst >= img.dst_w || y_dst >= img.dst_h) {
        return;
    }

    // 1. Back-project to normalized coordinates
    let dst_pt = vec3<f32>(f32(x_dst), f32(y_dst), 1.0);
    let norm_pt = rect_mat * dst_pt;
    let x = norm_pt.x / norm_pt.z;
    let y = norm_pt.y / norm_pt.z;

    // 2. Apply distortion model
    let r2 = x*x + y*y;
    let r4 = r2*r2;
    let r6 = r4*r2;
    
    let radial = 1.0 + cam.k1*r2 + cam.k2*r4 + cam.k3*r6;
    let x_dist = x * radial + 2.0*cam.p1*x*y + cam.p2*(r2 + 2.0*x*x);
    let y_dist = y * radial + cam.p1*(r2 + 2.0*y*y) + 2.0*cam.p2*x*y;

    // 3. Project to source pixel coordinates
    let sx = finite_coord(x_dist * cam.fx + cam.cx);
    let sy = finite_coord(y_dist * cam.fy + cam.cy);

    // 4. Sample
    var val = 0.0;
    if (img.interpolation == 0u) {
        val = get_pixel(i32(round(sx)), i32(round(sy)));
    } else {
        val = sample_bilinear(sx, sy);
    }

    // Not clamped to [0, 255]: the tensor is f32, as in `warp.wgsl`.
    output_data[y_dst * img.dst_w + x_dst] = val;
}
