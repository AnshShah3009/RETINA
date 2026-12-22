struct Params {
    width: u32,
    height: u32,
    min_disparity: i32,
    num_disparities: u32,
    block_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> left_data: array<f32>;
@group(0) @binding(1) var<storage, read> right_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> disparity_map: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// The dispatch binds f32 tensors (one f32 per pixel); a previous revision
// declared packed-u8 u32 words here and reinterpreted f32 bits as 4 bytes,
// producing garbage disparities.
//
// WGSL has no function parameters: a storage-space pointer may not be passed
// into a function at all, so this signature never compiled. The shader failed
// wgpu's validation on every dispatch - GPU stereo matching was a hard error,
// not a wrong answer, and nothing in the test suite exercised it. The bound
// array is read through a module-scope name instead, with the caller selecting
// which one.
fn index_of(x: i32, y: i32) -> u32 {
    let ix = clamp(x, 0, i32(params.width) - 1);
    let iy = clamp(y, 0, i32(params.height) - 1);
    return u32(iy) * params.width + u32(ix);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = i32(global_id.x);
    let y = i32(global_id.y);

    if (u32(x) >= params.width || u32(y) >= params.height) {
        return;
    }

    let half_block = i32(params.block_size / 2u);
    
    // Skip border
    if (x < half_block || x >= i32(params.width) - half_block || 
        y < half_block || y >= i32(params.height) - half_block) {
        disparity_map[u32(y) * params.width + u32(x)] = -1.0;
        return;
    }

    // -1 (no match) unless some disparity can be tested, as on the CPU:
    // `min_disparity` is a valid value and reads as a measurement.
    var best_disparity = -1.0;
    var min_cost = 3.40282346e38;

    for (var d = 0u; d < params.num_disparities; d = d + 1u) {
        let cur_d = params.min_disparity + i32(d);
        // The window must lie inside the right image. A negative disparity can
        // also move it past the right edge.
        let rx = x - cur_d;
        if (rx < half_block || rx + half_block >= i32(params.width)) { continue; }

        var cost = 0.0;
        // `block_size` samples a side, also when that is even.
        for (var dy = -half_block; dy < i32(params.block_size) - half_block; dy = dy + 1) {
            for (var dx = -half_block; dx < i32(params.block_size) - half_block; dx = dx + 1) {
                let lv = left_data[index_of(x + dx, y + dy)];
                let rv = right_data[index_of(rx + dx, y + dy)];
                cost = cost + abs(lv - rv);
            }
        }

        if (cost < min_cost) {
            min_cost = cost;
            best_disparity = f32(cur_d);
        }
    }

    disparity_map[u32(y) * params.width + u32(x)] = best_disparity;
}
