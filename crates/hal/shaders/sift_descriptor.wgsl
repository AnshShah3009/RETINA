// SIFT descriptors, after `calcSIFTDescriptor` in OpenCV's `sift.simd.hpp`
// (Apache-2.0). `src/cpu/sift_descriptor.rs` is the same.

struct Params {
    width: u32,
    height: u32,
    num_kps: u32,
}

@group(0) @binding(0) var<storage, read> image_data: array<f32>;
@group(0) @binding(1) var<storage, read> keypoints: array<vec4<f32>>; // [x, y, size, angle]
@group(0) @binding(2) var<storage, read_write> descriptors: array<f32>; // 128 floats per kp
@group(0) @binding(3) var<uniform> params: Params;

const PI: f32 = 3.1415926535;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    // 1-D range dispatched as a 2-D grid so no axis exceeds 65535
    // workgroups (see gpu_kernels::dispatch_1d); surplus tail invocations
    // fall out at the bounds check below.
    let kp_idx = global_id.x + global_id.y * num_wg.x * 64u;
    if (kp_idx >= params.num_kps) { return; }

    let kp = keypoints[kp_idx];
    let w = i32(params.width);
    let h = i32(params.height);
    let col = i32(round(kp.x));
    let row = i32(round(kp.y));
    // OpenCV measures angles from x towards -y. Following it keeps the order of
    // the 128 values.
    let direction = -kp.w * PI / 180.0;
    let cell = 3.0 * kp.z;
    let cos_t = cos(direction) / cell;
    let sin_t = sin(direction) / cell;
    // The diagonal of the turned grid of cells, at most that of the image.
    let diagonal = sqrt(f32(w) * f32(w) + f32(h) * f32(h));
    let radius = i32(min(round(cell * 1.4142135 * 2.5), diagonal));

    // 4x4 cells of 8 orientation bins
    var hist = array<f32, 128>();
    for (var i = 0u; i < 128u; i++) { hist[i] = 0.0; }

    // Only pixels with all four neighbours have a gradient.
    for (var y = max(row - radius, 1); y <= min(row + radius, h - 2); y++) {
        for (var x = max(col - radius, 1); x <= min(col + radius, w - 2); x++) {
            let i = f32(y - row);
            let j = f32(x - col);
            let c_rot = j * cos_t - i * sin_t;
            let r_rot = j * sin_t + i * cos_t;
            let rbin = r_rot + 1.5;
            let cbin = c_rot + 1.5;
            if (!(rbin > -1.0 && rbin < 4.0 && cbin > -1.0 && cbin < 4.0)) { continue; }

            let at = y * w + x;
            let gx = image_data[at + 1] - image_data[at - 1];
            let gy = image_data[at - w] - image_data[at + w];
            // atan2(0, 0) is undefined.
            if (gx == 0.0 && gy == 0.0) { continue; }
            let weight = exp(-0.125 * (c_rot * c_rot + r_rot * r_rot));
            let magnitude = sqrt(gx * gx + gy * gy) * weight;
            let obin = (atan2(gy, gx) - direction) * 4.0 / PI;

            // Shared between the eight nearest bins.
            let r0 = i32(floor(rbin));
            let c0 = i32(floor(cbin));
            let o0 = i32(floor(obin));
            let fr = rbin - floor(rbin);
            let fc = cbin - floor(cbin);
            let fo = obin - floor(obin);
            for (var dr = 0; dr < 2; dr++) {
                let r = r0 + dr;
                if (r < 0 || r >= 4) { continue; }
                let wr = select(1.0 - fr, fr, dr == 1);
                for (var dc = 0; dc < 2; dc++) {
                    let c = c0 + dc;
                    if (c < 0 || c >= 4) { continue; }
                    let share = magnitude * wr * select(1.0 - fc, fc, dc == 1);
                    let base = (r * 4 + c) * 8;
                    // `& 7` wraps a negative bin as well.
                    hist[base + (o0 & 7)] += share * (1.0 - fo);
                    hist[base + ((o0 + 1) & 7)] += share * fo;
                }
            }
        }
    }

    // First L2 normalization
    var norm_sq = 0.0;
    for (var i = 0u; i < 128u; i++) { norm_sq += hist[i] * hist[i]; }
    let norm_inv = 1.0 / (sqrt(norm_sq) + 1e-7);

    // Clamp to 0.2
    for (var i = 0u; i < 128u; i++) {
        hist[i] = min(0.2, hist[i] * norm_inv);
    }

    // Second L2 normalization after clamping
    var norm_sq2 = 0.0;
    for (var i = 0u; i < 128u; i++) { norm_sq2 += hist[i] * hist[i]; }
    let norm_inv2 = 1.0 / (sqrt(norm_sq2) + 1e-7);

    for (var i = 0u; i < 128u; i++) {
        descriptors[kp_idx * 128u + i] = hist[i] * norm_inv2;
    }
}
