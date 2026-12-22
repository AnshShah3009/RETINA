// Nearest target of every source point within a distance, by brute force.
//
// All invocations of a workgroup scan the same targets, so each stages four of
// them in shared memory and the workgroup scans the 256 staged points. The four
// distances of a block are computed and tested together.
//
// The targets are visited in several passes, because one invocation cannot be
// interrupted: over a million of them it would hold the GPU for a noticeable
// time (see gpu_kernels::run_in_passes). The best so far is kept in
// `correspondences`.

struct Params {
    // Rows of the affine transform applied to the source points.
    transform: array<vec4<f32>, 3>,
    num_src: u32,
    // Squared distances below this count. Not a fixed starting value: the search
    // used to begin at 1e10, so a target further than 1e5 was never found.
    limit: f32,
    // Targets `first..end` are visited in this pass; `first` is a multiple of
    // TILE_POINTS.
    first: u32,
    end: u32,
}

@group(0) @binding(0) var<storage, read> src_points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> tgt_points: array<vec4<f32>>;
// (target index or NONE, bits of the squared distance) per source point
@group(0) @binding(2) var<storage, read_write> correspondences: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

const NONE: u32 = 0xffffffffu;
const INVOCATIONS: u32 = 64u;
const TILE_POINTS: u32 = 256u;

// Four points per invocation: their x, their y, their z.
var<workgroup> tile: array<vec4<f32>, 192>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    // 1-D range dispatched as a 2-D grid so no axis exceeds 65535
    // workgroups (see gpu_kernels::dispatch_1d). Surplus tail invocations have
    // no source point, but stage their targets and reach every barrier.
    let src_idx = global_id.x + global_id.y * num_wg.x * INVOCATIONS;
    let live = src_idx < params.num_src;
    var p = vec3<f32>(0.0);
    if (live) {
        let s = vec4<f32>(src_points[src_idx].xyz, 1.0);
        p = vec3<f32>(
            dot(params.transform[0], s),
            dot(params.transform[1], s),
            dot(params.transform[2], s),
        );
    }

    var best = params.limit;
    var best_idx = NONE;
    if (live && params.first > 0u) {
        let found = correspondences[src_idx];
        best_idx = found.x;
        best = bitcast<f32>(found.y);
    }

    for (var first = params.first; first < params.end; first += TILE_POINTS) {
        let own = first + lid * 4u;
        // A slot past the last target repeats it, which a strict comparison
        // never prefers.
        let last = params.end - 1u;
        let a = tgt_points[min(own, last)];
        let b = tgt_points[min(own + 1u, last)];
        let c = tgt_points[min(own + 2u, last)];
        let d = tgt_points[min(own + 3u, last)];
        tile[lid * 3u] = vec4<f32>(a.x, b.x, c.x, d.x);
        tile[lid * 3u + 1u] = vec4<f32>(a.y, b.y, c.y, d.y);
        tile[lid * 3u + 2u] = vec4<f32>(a.z, b.z, c.z, d.z);
        workgroupBarrier();

        if (live) {
            for (var block = 0u; block < INVOCATIONS; block++) {
                let dx = p.x - tile[block * 3u];
                let dy = p.y - tile[block * 3u + 1u];
                let dz = p.z - tile[block * 3u + 2u];
                let dist = dx * dx + dy * dy + dz * dz;
                if (any(dist < vec4<f32>(best))) {
                    let at = first + block * 4u;
                    if (dist.x < best) { best = dist.x; best_idx = at; }
                    if (dist.y < best) { best = dist.y; best_idx = at + 1u; }
                    if (dist.z < best) { best = dist.z; best_idx = at + 2u; }
                    if (dist.w < best) { best = dist.w; best_idx = at + 3u; }
                }
            }
        }
        workgroupBarrier();
    }

    if (live) {
        correspondences[src_idx] = vec2<u32>(best_idx, bitcast<u32>(best));
    }
}
