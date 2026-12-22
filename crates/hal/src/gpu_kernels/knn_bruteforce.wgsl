// Brute-force k-nearest-neighbours, on the GPU.
//
// One invocation per query point: it scans every point, keeping a top-k list
// sorted by ascending squared distance in private variables. Brute force is
// O(num_points) per query - the point of this kernel is that the search runs
// *on the GPU* (the function used to read the whole cloud back to the host and
// loop there while claiming GPU); a Morton-traversal kernel is the future, this
// is the honest brute force.
//
// All queries of a workgroup scan the same points, so each invocation stages a
// block of four in shared memory and the workgroup scans the 256 staged points.
// The four distances of a block are computed together and tested against the
// worst of the list together, so a block that improves nothing costs only its
// arithmetic.
//
// The list holds at most 32 entries, which stay in registers. A larger k takes
// several scans, each for the neighbours that follow the last one found.
//
// A scan visits the points in several passes, because one invocation cannot be
// interrupted: over a million of them it would hold the GPU for a noticeable
// time (see gpu_kernels::run_in_passes). The list so far is kept in `results`.

struct Params {
    // Points `first..end` are visited in this pass.
    first: u32,
    end: u32,
    k: u32,
    num_queries: u32,
    // Neighbours that earlier scans have found.
    written: u32,
}

@group(0) @binding(0) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> queries: array<vec4<f32>>;
// (bits of the squared distance, index), k per query, ascending. A slot no
// point fills has the index NONE.
@group(0) @binding(2) var<storage, read_write> results: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

// Length of the list. Any value gives the same result; the host compiles the
// shader with the one that suits k.
const LIST: u32 = 32u;

const NONE: u32 = 0xffffffffu;
const F32_MAX: f32 = 3.40282347e+38;
const INVOCATIONS: u32 = 64u;
const TILE_POINTS: u32 = 256u;

// Four points per invocation: their x, their y, their z.
var<workgroup> tile: array<vec4<f32>, 192>;

var<private> best_d: array<f32, LIST>;
var<private> best_i: array<u32, LIST>;

// Insert into the ascending list. The strict comparisons put an equal distance
// after the ones already there, so the *first* index wins a tie, matching the
// CPU path's stable sort.
//
// Every slot is rewritten through selects: all subscripts are constants once the
// loop is unrolled, and invocations that insert at different places do not
// diverge.
fn insert(dist: f32, index: u32) {
    for (var s = LIST - 1u; s > 0u; s--) {
        let shift = dist < best_d[s - 1u];
        let place = dist < best_d[s];
        best_d[s] = select(select(best_d[s], dist, place), best_d[s - 1u], shift);
        best_i[s] = select(select(best_i[s], index, place), best_i[s - 1u], shift);
    }
    let first = dist < best_d[0];
    best_d[0] = select(best_d[0], dist, first);
    best_i[0] = select(best_i[0], index, first);
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    // 1-D range dispatched as a 2-D grid so no axis exceeds 65535
    // workgroups (see gpu_kernels::dispatch_1d). Surplus tail invocations have
    // no query, but stage their points and reach every barrier.
    let q = gid.x + gid.y * num_wg.x * INVOCATIONS;
    let live = q < params.num_queries;
    let base = q * params.k;
    var query = vec3<f32>(0.0);
    // Only points after this (distance, index) count: the last one of the
    // previous scan.
    var after_d = -1.0;
    var after_i = 0u;
    for (var s = 0u; s < LIST; s++) {
        best_d[s] = F32_MAX;
        best_i[s] = NONE;
    }
    if (live) {
        query = queries[q].xyz;
        if (params.written > 0u) {
            let last = results[base + params.written - 1u];
            after_d = bitcast<f32>(last.x);
            after_i = last.y;
        }
        if (params.first > 0u) {
            for (var s = 0u; s < LIST; s++) {
                if (params.written + s < params.k) {
                    let found = results[base + params.written + s];
                    best_d[s] = bitcast<f32>(found.x);
                    best_i[s] = found.y;
                }
            }
        }
    }

    for (var first = params.first; first < params.end; first += TILE_POINTS) {
        // Slots past the last point are far away, and never enter the list.
        let own = first + lid * 4u;
        var x = vec4<f32>(F32_MAX);
        var y = x;
        var z = x;
        for (var c = 0u; c < 4u; c++) {
            if (own + c < params.end) {
                let p = points[own + c];
                x[c] = p.x;
                y[c] = p.y;
                z[c] = p.z;
            }
        }
        tile[lid * 3u] = x;
        tile[lid * 3u + 1u] = y;
        tile[lid * 3u + 2u] = z;
        workgroupBarrier();

        if (live) {
            for (var block = 0u; block < INVOCATIONS; block++) {
                let dx = query.x - tile[block * 3u];
                let dy = query.y - tile[block * 3u + 1u];
                let dz = query.z - tile[block * 3u + 2u];
                var dist = dx * dx + dy * dy + dz * dz;
                if (any(dist < vec4<f32>(best_d[LIST - 1u]))) {
                    let index = vec4<u32>(first + block * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
                    var skip = index >= vec4<u32>(params.end);
                    if (params.written > 0u) {
                        skip = skip | (dist < vec4<f32>(after_d))
                            | (dist == vec4<f32>(after_d) & index <= vec4<u32>(after_i));
                    }
                    dist = select(dist, vec4<f32>(F32_MAX), skip);
                    if (dist.x < best_d[LIST - 1u]) {
                        insert(dist.x, index.x);
                    }
                    if (dist.y < best_d[LIST - 1u]) {
                        insert(dist.y, index.y);
                    }
                    if (dist.z < best_d[LIST - 1u]) {
                        insert(dist.z, index.z);
                    }
                    if (dist.w < best_d[LIST - 1u]) {
                        insert(dist.w, index.w);
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (live) {
        for (var s = 0u; s < LIST; s++) {
            if (params.written + s < params.k) {
                results[base + params.written + s] = vec2<u32>(bitcast<u32>(best_d[s]), best_i[s]);
            }
        }
    }
}
