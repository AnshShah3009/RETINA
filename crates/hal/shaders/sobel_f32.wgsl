struct Params {
    width: u32,
    height: u32,
    // 0: Constant, 1: Replicate, 2: Reflect, 3: Wrap, 4: Reflect101
    border_mode: u32,
    border_value: f32,
}

@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> gx_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> gy_data: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// Index that the border mode puts at `i`, which is at most one outside `0..n`.
// -1 is a sample of the constant border.
fn fold(i: i32, n: i32) -> i32 {
    if (i >= 0 && i < n) {
        return i;
    }
    switch params.border_mode {
        case 0u: { return -1; } // Constant
        case 3u: { return select(0, n - 1, i < 0); } // Wrap
        case 4u: { return clamp(select(n - 2, 1, i < 0), 0, n - 1); } // Reflect101
        // Replicate, and Reflect, which repeats the edge pixel once.
        default: { return clamp(i, 0, n - 1); }
    }
}

// `base` is the first element of the CHW plane being filtered.
fn get_f32(base: u32, x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0) {
        return params.border_value;
    }
    return input_data[base + u32(y) * params.width + u32(x)];
}

// One dispatch layer (`global_id.z`) per CHW plane: each channel is filtered
// on its own, as `cv::Sobel` does. Only plane 0 used to be written.
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = i32(global_id.x);
    let y = i32(global_id.y);

    if (u32(x) >= params.width || u32(y) >= params.height) {
        return;
    }
    let base = global_id.z * params.width * params.height;

    let left = fold(x - 1, i32(params.width));
    let right = fold(x + 1, i32(params.width));
    let up = fold(y - 1, i32(params.height));
    let down = fold(y + 1, i32(params.height));

    let p00 = get_f32(base, left, up);
    let p01 = get_f32(base, x, up);
    let p02 = get_f32(base, right, up);
    let p10 = get_f32(base, left, y);
    let p12 = get_f32(base, right, y);
    let p20 = get_f32(base, left, down);
    let p21 = get_f32(base, x, down);
    let p22 = get_f32(base, right, down);

    let gx = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20);
    let gy = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02);

    let idx = base + u32(y) * params.width + u32(x);
    gx_data[idx] = gx;
    gy_data[idx] = gy;
}
