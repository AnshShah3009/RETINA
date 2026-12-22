struct Params {
    width: u32,
    height: u32,
    radius: i32,
    sigma_color_sq_inv: f32,
    sigma_space_sq_inv: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

// BORDER_REFLECT_101, `gfedcb|abcdefgh|gfedcba`, for any distance outside.
fn reflect_101(p: i32, len: u32) -> u32 {
    let n = i32(len);
    // Divisor guard (docs/wgsl_int_div_audit.md): below this line n >= 2, so
    // `2 * n - 2` is at least 2.
    if (n <= 1) { return 0u; }
    let period = 2 * n - 2;
    // The extension is symmetric about 0, so |p| folds to the same pixel.
    let c = abs(p) % period;
    return u32(select(c, period - c, c >= n));
}

fn get_f32(x: i32, y: i32) -> f32 {
    let sx = reflect_101(x, params.width);
    let sy = reflect_101(y, params.height);
    return input_data[sy * params.width + sx];
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x_u32 = global_id.x;
    let y = i32(global_id.y);
    
    if (x_u32 >= params.width || y >= i32(params.height)) {
        return;
    }

    let x = i32(x_u32);
    let center_val = get_f32(x, y);
    var sum = 0.0;
    var norm = 0.0;

    for (var j = -params.radius; j <= params.radius; j++) {
        for (var i = -params.radius; i <= params.radius; i++) {
            // OpenCV's kernel is the disc within the radius, not the square.
            if (i * i + j * j > params.radius * params.radius) {
                continue;
            }
            let val = get_f32(x + i, y + j);
            
            let dist_sq = f32(i * i + j * j);
            let range_sq = (val - center_val) * (val - center_val);
            
            let weight = exp(dist_sq * params.sigma_space_sq_inv + range_sq * params.sigma_color_sq_inv);
            sum += val * weight;
            norm += weight;
        }
    }
    
    let final_val = sum / norm;
    output_data[u32(y) * params.width + x_u32] = final_val;
}
