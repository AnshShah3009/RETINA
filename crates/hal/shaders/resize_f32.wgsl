// Bilinear resize of a planar CHW f32 tensor, half-pixel mapping.
//
// Element (ch, y, x) of a `TensorShape::new(c, h, w)` tensor is at
// `ch * h * w + y * w + x`. Each plane is an independent image; the channel is
// `global_id.z` (the host dispatches `channels` workgroups in z).

struct Params {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    channels: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

// The lower source index and the fraction above it of `(x + 0.5) * src / dst - 0.5`,
// at least 0. An f32 position is off by 1/2000 of a pixel in column 6000, so the
// fraction is a quotient of integers. The f32 one gives the index, at most one off.
// The remainder then fits an i32, although the products wrap on long axes.
fn half_pixel(x: u32, src: u32, dst: u32) -> vec2<f32> {
    var left = i32(floor((f32(x) + 0.5) * f32(src) / f32(dst) - 0.5));
    let whole = 2 * i32(dst);
    var rest = bitcast<i32>((2u * x + 1u) * src - dst - bitcast<u32>(left) * bitcast<u32>(whole));
    if (rest < 0) {
        left -= 1;
        rest += whole;
    } else if (rest >= whole) {
        left += 1;
        rest -= whole;
    }
    if (left < 0) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(f32(left), f32(rest) / f32(whole));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x_dst = global_id.x;
    let y_dst = global_id.y;
    let ch = global_id.z;

    // An empty source has nothing to sample (and `src_w - 1u` would wrap);
    // the host returns zeros for it without dispatching. A raw `dispatch`
    // uniform with `channels == 0` predates the field being read: one plane.
    if (x_dst >= params.dst_w || y_dst >= params.dst_h || ch >= max(params.channels, 1u)
        || params.src_w == 0u || params.src_h == 0u) {
        return;
    }

    // `dst_w` and `dst_h` are not 0 here: a work item lies below them.
    let sx = half_pixel(x_dst, params.src_w, params.dst_w);
    let sy = half_pixel(y_dst, params.src_h, params.dst_h);

    let x0 = min(params.src_w - 1u, u32(sx.x));
    let y0 = min(params.src_h - 1u, u32(sy.x));
    let x1 = min(params.src_w - 1u, x0 + 1u);
    let y1 = min(params.src_h - 1u, y0 + 1u);

    let dx = select(0.0, sx.y, x0 != x1);
    let dy = select(0.0, sy.y, y0 != y1);

    let src_plane = ch * params.src_h * params.src_w;
    let p00 = input_data[src_plane + y0 * params.src_w + x0];
    let p10 = input_data[src_plane + y0 * params.src_w + x1];
    let p01 = input_data[src_plane + y1 * params.src_w + x0];
    let p11 = input_data[src_plane + y1 * params.src_w + x1];

    // The CPU backend's order: (p00 (1 - dx) + p10 dx) (1 - dy) + (...) dy.
    let v0 = p00 * (1.0 - dx) + p10 * dx;
    let v1 = p01 * (1.0 - dx) + p11 * dx;
    let dst_plane = ch * params.dst_h * params.dst_w;
    output_data[dst_plane + y_dst * params.dst_w + x_dst] = v0 * (1.0 - dy) + v1 * dy;
}
