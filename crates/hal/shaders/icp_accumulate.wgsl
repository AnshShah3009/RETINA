// Point-to-plane ICP normal equations over given correspondences.
//
// Every invocation sums an equal share of the rows [n, p x n | r] in private
// variables, the workgroup adds those sums up in shared memory, and the host
// adds one partial per workgroup in f64. No atomics: a previous revision ran 42
// compare-exchange loops per correspondence on the same 42 words, took seconds
// for a million of them and accumulated in one f32 total.
//
// A workgroup sums about its own origins: the mean of a few of its source points
// and of their targets. The terms then have the size of the local extent and not
// of the distance to the world origin, which f32 cannot resolve for a cloud far
// away. The partial carries both origins and the host moves it to the world frame.

struct Params {
    // Linear part of the transform; the host applies the translation.
    linear: mat3x3<f32>,
    num_pairs: u32,
    num_source: u32,
    num_target: u32,
    // Invocations in all workgroups together: the stride of a share.
    invocations: u32,
    // 1: `pairs[i]` is (target of source point i, unused).
    // 0: `pairs[i]` is (source, target).
    source_is_implicit: u32,
}

// Four storage buffers, which is the device limit, so the source and the target
// points share one: the target starts at `num_source`.
@group(0) @binding(0) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> target_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> partials: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

const INVOCATIONS: u32 = 64u;
// The upper triangle of the outer product of [n, p x n, r] with itself.
const PRODUCTS: u32 = 28u;
// Those, then the number of rows, then both origins. Same as PARTIAL_LEN in
// gpu_kernels/icp.rs.
const PARTIAL_LEN: u32 = 35u;

var<workgroup> shared_sums: array<f32, 1856>; // INVOCATIONS * (PRODUCTS + 1)
var<workgroup> first_source: array<vec4<f32>, 64>;
var<workgroup> first_target: array<vec4<f32>, 64>;

// The (source, target) pair `i`, or an index past the end of its cloud.
fn pair_at(i: u32) -> vec2<u32> {
    let pair = pairs[i];
    if (params.source_is_implicit == 1u) {
        return vec2<u32>(i, pair.x);
    }
    return pair;
}

// A pair with an index past the end of its cloud is dropped, as on the CPU.
fn is_valid(pair: vec2<u32>) -> bool {
    return pair.x < params.num_source && pair.y < params.num_target;
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    // The first valid pair of this share.
    var i = gid.x;
    var pair = vec2<u32>(0xffffffffu);
    while (i < params.num_pairs) {
        pair = pair_at(i);
        if (is_valid(pair)) {
            break;
        }
        i += params.invocations;
    }
    if (i < params.num_pairs) {
        first_source[lid] = vec4<f32>(points[pair.x].xyz, 1.0);
        first_target[lid] = vec4<f32>(points[params.num_source + pair.y].xyz, 1.0);
    } else {
        first_source[lid] = vec4<f32>(0.0);
        first_target[lid] = vec4<f32>(0.0);
    }
    workgroupBarrier();
    var source_sum = vec4<f32>(0.0);
    var target_sum = vec4<f32>(0.0);
    for (var u = 0u; u < INVOCATIONS; u++) {
        source_sum += first_source[u];
        target_sum += first_target[u];
    }
    let samples = max(source_sum.w, 1.0);
    let source_origin = source_sum.xyz / samples;
    let target_origin = target_sum.xyz / samples;

    var sums: array<f32, 28>;
    var count = 0.0;
    while (i < params.num_pairs) {
        pair = pair_at(i);
        if (is_valid(pair)) {
            let p = params.linear * (points[pair.x].xyz - source_origin);
            let q = points[params.num_source + pair.y].xyz - target_origin;
            let n = target_normals[pair.y].xyz;
            let lever = cross(p, n);
            var row = array<f32, 7>(
                n.x, n.y, n.z, lever.x, lever.y, lever.z, dot(p - q, n)
            );
            var slot = 0u;
            for (var a = 0u; a < 7u; a++) {
                for (var b = a; b < 7u; b++) {
                    sums[slot] += row[a] * row[b];
                    slot++;
                }
            }
            count += 1.0;
        }
        i += params.invocations;
    }

    // Columns are contiguous, so that one invocation adds up one of them.
    for (var c = 0u; c < PRODUCTS; c++) {
        shared_sums[c * INVOCATIONS + lid] = sums[c];
    }
    shared_sums[PRODUCTS * INVOCATIONS + lid] = count;
    workgroupBarrier();
    let out = wid.x * PARTIAL_LEN;
    if (lid <= PRODUCTS) {
        var total = 0.0;
        for (var u = 0u; u < INVOCATIONS; u++) {
            total += shared_sums[lid * INVOCATIONS + u];
        }
        partials[out + lid] = total;
    } else if (lid < PARTIAL_LEN) {
        let origins = array<f32, 6>(
            source_origin.x, source_origin.y, source_origin.z,
            target_origin.x, target_origin.y, target_origin.z
        );
        partials[out + lid] = origins[lid - PRODUCTS - 1u];
    }
}
