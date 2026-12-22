// The gradient Hough transform for circles of OpenCV, with the results of the
// CPU backend (cpu/hough_gradient.rs, which describes the method).
//
// Gradients and candidate edges come from canny.wgsl. Then, with the host in
// between:
//
//   collect  gathers the candidates in a list; the host keeps the edges among
//            them and works out in which direction each one votes
//   vote     counts the votes of the edges for every cell
//   peaks    gathers the cells that can be centres
//   radii    counts the edges at every distance from each of the centres
//   best     picks the best radius for each centre
//
// To agree with the CPU to the last bit, nothing here depends on how exact
// `sqrt` and `/` are: votes are integers, and the bin of a distance is looked up
// in a table of the host.

struct Params {
    // Size of the image for `collect`, of the grid of votes for the others.
    width: u32,
    height: u32,
    // Edges in `vote`, centres in `radii` and `best`.
    count: u32,
    threshold: u32,
    min_radius: i32,
    min_square: f32,
    max_square: f32,
    // Bins per pixel.
    scale: f32,
    num_bins: u32,
    // Where the results of `best` go.
    base: u32,
    // The items of this pass: radii in `vote`, edges in `radii`.
    first: u32,
    end: u32,
    all_bits: u32,
}

struct List {
    count: atomic<u32>,
    unused: u32,
    items: array<vec2<u32>>,
}

const GROUP: u32 = 256u;

// ---- collect -----------------------------------------------------------------

@group(0) @binding(0) var<storage, read> gradients: array<u32>;
// Four pixels per word, 0 none, 1 weak, 2 strong.
@group(0) @binding(1) var<storage, read> states: array<u32>;
// (pixel, with the top bit if it is strong; gradient)
@group(0) @binding(2) var<storage, read_write> candidates: List;
@group(0) @binding(3) var<uniform> collect_params: Params;

@compute @workgroup_size(256)
fn collect(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let word = gid.x + gid.y * num_wg.x * GROUP;
    let num_pixels = collect_params.width * collect_params.height;
    if (word * 4u >= num_pixels) {
        return;
    }
    let packed = states[word];
    if (packed == 0u) {
        return;
    }
    let slot = atomicAdd(&candidates.count, countOneBits(packed));
    var used = 0u;
    for (var j = 0u; j < 4u; j++) {
        let state = extractBits(packed, 8u * j, 8u);
        if (state != 0u) {
            let pixel = word * 4u + j;
            let strong = select(0u, 0x80000000u, state == 2u);
            candidates.items[slot + used] = vec2<u32>(pixel | strong, gradients[pixel]);
            used++;
        }
    }
}

// ---- vote --------------------------------------------------------------------

// Position and step per pixel of radius, in 1024ths of a cell.
@group(0) @binding(0) var<storage, read> rays: array<vec4<i32>>;
@group(0) @binding(1) var<storage, read_write> cells: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> vote_params: Params;

@compute @workgroup_size(64)
fn vote(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let i = gid.x + gid.y * num_wg.x * 64u;
    if (i >= vote_params.count) {
        return;
    }
    let from_radius = vote_params.min_radius + i32(vote_params.first);
    let to_radius = vote_params.min_radius + i32(vote_params.end);
    for (var side = 1; side >= -1; side -= 2) {
        let step = rays[i].zw * side;
        var at = rays[i].xy + step * from_radius;
        for (var r = from_radius; r < to_radius; r++) {
            let cell = vec2<u32>(at >> vec2<u32>(10u));
            // Outside, and there is no way back.
            if (cell.x >= vote_params.width || cell.y >= vote_params.height) {
                break;
            }
            atomicAdd(&cells[cell.y * vote_params.width + cell.x], 1u);
            at += step;
        }
    }
}

// ---- peaks -------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> votes: array<u32>;
// (cell, its votes)
@group(0) @binding(1) var<storage, read_write> centres_found: List;
@group(0) @binding(2) var<uniform> peak_params: Params;

@compute @workgroup_size(256)
fn peaks(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let i = gid.x + gid.y * num_wg.x * GROUP;
    let width = peak_params.width;
    if (i >= width * peak_params.height) {
        return;
    }
    let own = votes[i];
    if (own <= peak_params.threshold) {
        return;
    }
    let x = i % width;
    let y = i / width;
    if (x == 0u || y == 0u || own <= votes[i - 1u] || own <= votes[i - width]) {
        return;
    }
    if ((x + 1u < width && own < votes[i + 1u])
        || (y + 1u < peak_params.height && own < votes[i + width])) {
        return;
    }
    let slot = atomicAdd(&centres_found.count, 1u);
    centres_found.items[slot] = vec2<u32>(i, own);
}

// ---- radii -------------------------------------------------------------------

struct Centre {
    place: vec2<f32>,
    // The edges in the rows that the largest circle reaches.
    first: u32,
    end: u32,
}

@group(0) @binding(0) var<storage, read> edges: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> centres: array<Centre>;
// Least squared distance in every bin.
@group(0) @binding(2) var<storage, read> bin_starts: array<f32>;
@group(0) @binding(3) var<storage, read_write> bins: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> radius_params: Params;

// The product rounded to an f32: a compiler may merge it with what follows into
// one operation, but it cannot see through a mask that the host fills in.
fn rounded(v: f32, all_bits: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) & all_bits);
}

// One workgroup per centre.
@compute @workgroup_size(256)
fn radii(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let own = wid.x + wid.y * num_wg.x;
    if (own >= radius_params.count) {
        return;
    }
    let centre = centres[own];
    let end = min(centre.end, centre.first + radius_params.end);
    let last_bin = i32(radius_params.num_bins) - 1;
    for (var i = centre.first + radius_params.first + lane; i < end; i += GROUP) {
        let d = centre.place - edges[i];
        let square = rounded(d.x * d.x, radius_params.all_bits)
            + rounded(d.y * d.y, radius_params.all_bits);
        if (square < radius_params.min_square || square > radius_params.max_square) {
            continue;
        }
        let near = (sqrt(square) - f32(radius_params.min_radius)) * radius_params.scale;
        var bin = clamp(i32(near + 0.5), 0, last_bin);
        while (bin < last_bin && square >= bin_starts[bin + 1]) {
            bin++;
        }
        while (bin > 0 && square < bin_starts[bin]) {
            bin--;
        }
        atomicAdd(&bins[own * radius_params.num_bins + u32(bin)], 1u);
    }
}

// ---- best --------------------------------------------------------------------

// Cleared here for the next centres.
@group(0) @binding(0) var<storage, read_write> counts: array<u32>;
// Radius of a circle by its last bin.
@group(0) @binding(1) var<storage, read> radius_of: array<f32>;
// (edge pixels, radius)
@group(0) @binding(2) var<storage, read_write> results: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> best_params: Params;

@compute @workgroup_size(64)
fn best(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let own = gid.x + gid.y * num_wg.x * 64u;
    if (own >= best_params.count) {
        return;
    }
    let start = own * best_params.num_bins;
    var score = 0u;
    var radius = 0.0;
    // The first bin never ends a circle.
    var last = i32(best_params.num_bins) - 1;
    while (last > 0) {
        if (counts[start + u32(last)] == 0u) {
            last--;
            continue;
        }
        var count = 0u;
        var j = last;
        for (; j > last - 10 && j >= 0; j--) {
            count += counts[start + u32(j)];
        }
        let r = radius_of[last];
        let gain = rounded(f32(count) * radius, best_params.all_bits);
        let have = rounded(f32(score) * r, best_params.all_bits);
        if (gain >= have || (radius == 0.0 && count >= score)) {
            score = count;
            radius = r;
        }
        last = j - 1;
    }
    for (var i = 0u; i < best_params.num_bins; i++) {
        counts[start + i] = 0u;
    }
    results[best_params.base + own] = vec2<u32>(score, bitcast<u32>(radius));
}
