// Dense point-to-plane ICP: normal equations over projective correspondences.
//
// The reference is cpu/dense_icp.rs, and both give the same sums to f32
// accuracy. Every invocation sums the rows [n, p x n | r] of an equal share of
// the source pixels in private variables, the workgroup adds those sums up in
// shared memory, and the host adds one partial per workgroup in f64. One launch
// and one small read-back; a previous revision wrote 27 floats per pixel to a
// buffer and reduced it in three more launches.

struct Params {
    // Source to target.
    linear: mat3x3<f32>,
    translation: vec3<f32>,
    max_dist_sq: f32,
    // fx, fy, cx, cy.
    intrinsics: vec4<f32>,
    source_size: vec2<u32>,
    target_size: vec2<u32>,
    cos_max_angle: f32,
    // Invocations in all workgroups together: the stride of a share.
    invocations: u32,
    // 1: three planes of normals follow the target depth.
    has_normals: u32,
}

// Bits of f32 values: a missing depth can be NaN, which float comparisons in
// WGSL need not notice.
@group(0) @binding(0) var<storage, read> source_depth: array<u32>;
@group(0) @binding(1) var<storage, read> target_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> partials: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const INVOCATIONS: u32 = 64u;
// The upper triangle of the outer product of [n, p x n, r] with itself.
const PRODUCTS: u32 = 28u;
// Those and the number of rows. Same as DENSE_PARTIAL_LEN in gpu_kernels/icp.rs.
const PARTIAL_LEN: u32 = 29u;

var<workgroup> shared_sums: array<f32, 1856>; // INVOCATIONS * PARTIAL_LEN

// The bits of a measured depth: positive, finite and not zero.
fn is_depth(bits: u32) -> bool {
    return bits > 0u && bits < 0x7f800000u;
}

fn unproject(x: u32, y: u32, bits: u32) -> vec3<f32> {
    let ray = (vec2<f32>(f32(x), f32(y)) - params.intrinsics.zw) / params.intrinsics.xy;
    return vec3<f32>(ray, 1.0) * bitcast<f32>(bits);
}

// The central-difference normal of the surface through four neighbours, or zero
// if one of them is missing.
fn normal_from(x: u32, y: u32, left: u32, right: u32, up: u32, down: u32) -> vec3<f32> {
    if (!(is_depth(left) && is_depth(right) && is_depth(up) && is_depth(down))) {
        return vec3<f32>(0.0);
    }
    let dx = unproject(x + 1u, y, right) - unproject(x - 1u, y, left);
    let dy = unproject(x, y + 1u, down) - unproject(x, y - 1u, up);
    return unit(cross(dx, dy));
}

fn unit(v: vec3<f32>) -> vec3<f32> {
    let size = length(v);
    if (size > 0.0) {
        return v / size;
    }
    return vec3<f32>(0.0);
}

fn is_inside(x: u32, y: u32, size: vec2<u32>) -> bool {
    return x > 0u && y > 0u && x + 1u < size.x && y + 1u < size.y;
}

fn source_normal(x: u32, y: u32) -> vec3<f32> {
    let w = params.source_size.x;
    let i = y * w + x;
    if (!is_inside(x, y, params.source_size)) {
        return vec3<f32>(0.0);
    }
    return normal_from(
        x, y,
        source_depth[i - 1u], source_depth[i + 1u], source_depth[i - w], source_depth[i + w],
    );
}

fn target_normal(x: u32, y: u32) -> vec3<f32> {
    let w = params.target_size.x;
    let i = y * w + x;
    if (params.has_normals == 1u) {
        let plane = w * params.target_size.y;
        return unit(vec3<f32>(
            bitcast<f32>(target_data[plane + i]),
            bitcast<f32>(target_data[2u * plane + i]),
            bitcast<f32>(target_data[3u * plane + i]),
        ));
    }
    if (!is_inside(x, y, params.target_size)) {
        return vec3<f32>(0.0);
    }
    return normal_from(
        x, y,
        target_data[i - 1u], target_data[i + 1u], target_data[i - w], target_data[i + w],
    );
}

struct Row {
    valid: bool,
    values: array<f32, 7>,
}

// The row [n, p x n, r] of source pixel `i`, if it has a correspondence.
fn row_of(i: u32) -> Row {
    var row: Row;
    row.valid = false;
    let depth = source_depth[i];
    if (!is_depth(depth)) {
        return row;
    }
    let x = i % params.source_size.x;
    let y = i / params.source_size.x;
    let p = params.linear * unproject(x, y, depth) + params.translation;
    if (!(p.z > 0.0)) {
        return row;
    }
    // The nearest target pixel. Compared as floats, because the conversion to
    // u32 clamps a negative position to column or row 0.
    let at = floor(p.xy * params.intrinsics.xy / p.z + params.intrinsics.zw + 0.5);
    if (!(all(at >= vec2<f32>(0.0)) && all(at < vec2<f32>(params.target_size)))) {
        return row;
    }
    let tx = u32(at.x);
    let ty = u32(at.y);
    let target_depth = target_data[ty * params.target_size.x + tx];
    if (!is_depth(target_depth)) {
        return row;
    }
    let gap = p - unproject(tx, ty, target_depth);
    if (!(dot(gap, gap) <= params.max_dist_sq)) {
        return row;
    }
    let n = target_normal(tx, ty);
    let m = params.linear * source_normal(x, y);
    // A missing normal is zero. The sign says which side a surface was seen
    // from, and a raycast and a depth difference do not agree on it.
    if (!(dot(n, n) > 0.0 && dot(m, m) > 0.0 && abs(dot(n, m)) >= params.cos_max_angle)) {
        return row;
    }
    let lever = cross(p, n);
    row.valid = true;
    row.values = array<f32, 7>(n.x, n.y, n.z, lever.x, lever.y, lever.z, dot(gap, n));
    return row;
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let pixels = params.source_size.x * params.source_size.y;
    var sums: array<f32, 28>;
    var count = 0.0;
    for (var i = gid.x; i < pixels; i += params.invocations) {
        var row = row_of(i);
        if (!row.valid) {
            continue;
        }
        var slot = 0u;
        for (var a = 0u; a < 7u; a++) {
            for (var b = a; b < 7u; b++) {
                sums[slot] += row.values[a] * row.values[b];
                slot++;
            }
        }
        count += 1.0;
    }

    // Columns are contiguous, so that one invocation adds up one of them.
    for (var c = 0u; c < PRODUCTS; c++) {
        shared_sums[c * INVOCATIONS + lid] = sums[c];
    }
    shared_sums[PRODUCTS * INVOCATIONS + lid] = count;
    workgroupBarrier();
    if (lid < PARTIAL_LEN) {
        var total = 0.0;
        for (var u = 0u; u < INVOCATIONS; u++) {
            total += shared_sums[lid * INVOCATIONS + u];
        }
        partials[wid.x * PARTIAL_LEN + lid] = total;
    }
}
