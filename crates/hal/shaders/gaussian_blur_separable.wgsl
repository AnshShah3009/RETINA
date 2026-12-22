struct Params {
    width: u32,
    height: u32,
    kernel_size: u32,
    is_vertical: u32, // 0: Horizontal, 1: Vertical
    border_mode: u32, // 0: Constant, 1: Replicate, 2: Reflect, 3: Wrap, 4: Reflect101
    channels: u32, // number of interleaved planes; 1 for greyscale
    border_value: f32, // sample outside the image, for a constant border
}

@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read> kernel_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn get_input_index(x: i32, y: i32, ch: i32) -> i32 {
    let w = i32(params.width);
    let h = i32(params.height);

    // Divisor guard (docs/wgsl_int_div_audit.md): `main` already returns for a
    // zero width or height, but a width or height of 2^31 or more turns
    // negative here, and `2 * w` is then 0 at exactly 2^31. With w, h >= 1
    // every `%` below divides by w, h, 2w or (n > 1) 2n - 2, none of
    // which is 0 or -1.
    if (w <= 0 || h <= 0) {
        return -1;
    }

    var ix = x;
    var iy = y;

    if (params.border_mode == 0u) { // Constant
        if (ix < 0 || ix >= w || iy < 0 || iy >= h) {
            return -1;
        }
    } else if (params.border_mode == 1u) { // Replicate
        ix = clamp(ix, 0, w - 1);
        iy = clamp(iy, 0, h - 1);
    } else if (params.border_mode == 2u) { // Reflect (period = 2n)
        if (w > 1) {
            let period = 2 * w;
            ix = ix % period;
            if (ix < 0) { ix += period; }
            if (ix >= w) { ix = period - ix - 1; }
        } else { ix = 0; }

        if (h > 1) {
            let period = 2 * h;
            iy = iy % period;
            if (iy < 0) { iy += period; }
            if (iy >= h) { iy = period - iy - 1; }
        } else { iy = 0; }
    } else if (params.border_mode == 3u) { // Wrap
        ix = ix % w;
        if (ix < 0) { ix += w; }
        iy = iy % h;
        if (iy < 0) { iy += h; }
    } else if (params.border_mode == 4u) { // Reflect101 (period = 2n-2)
        if (w > 1) {
            let period = 2 * w - 2;
            ix = ix % period;
            if (ix < 0) { ix += period; }
            if (ix >= w) { ix = period - ix; }
        } else { ix = 0; }

        if (h > 1) {
            let period = 2 * h - 2;
            iy = iy % period;
            if (iy < 0) { iy += period; }
            if (iy >= h) { iy = period - iy; }
        } else { iy = 0; }
    }

    // Planar CHW: channel c of pixel (ix, iy) is c*(H*W) + iy*W + ix.
    return ch * h * w + iy * w + ix;
}

// One invocation per (x, y, channel). Tensors are planar CHW, so the channel
// is the z index rather than a stride inside the pixel.
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = i32(global_id.x);
    let y = i32(global_id.y);
    let ch = i32(global_id.z);

    if (u32(x) >= params.width || u32(y) >= params.height || u32(ch) >= params.channels) {
        return;
    }

    let ks = i32(params.kernel_size);
    let center = ks / 2;

    var sum = 0.0;

    for (var i = 0; i < ks; i++) {
        var ix = x;
        var iy = y;
        
        if (params.is_vertical == 0u) {
            ix = x + i - center;
        } else {
            iy = y + i - center;
        }
        
        let input_idx = get_input_index(ix, iy, ch);
        var val = params.border_value;
        if (input_idx >= 0) {
            val = input_data[input_idx];
        }
        
        sum += val * kernel_data[i];
    }

    let out_idx = ch * i32(params.height) * i32(params.width) + y * i32(params.width) + x;
    output_data[out_idx] = sum;
}
