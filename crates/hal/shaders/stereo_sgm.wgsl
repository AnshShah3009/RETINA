// Semi-global stereo matching, step for step the matcher of cv-calib3d
// (crates/calib3d/src/stereo_matching/sgm.rs), in whole numbers:
//
//   census           a word per pixel, one bit for each of 32 neighbours
//   rows, bands      the costs of the eight paths, added up in `sums`
//   select           the best disparity of a pixel, its fraction, uniqueness
//   check            agreement with the best matches of the right image
//
// A workgroup follows one line of the image, there and back, and an invocation
// carries four disparities. The two paths along a line and all lines of a
// direction touch different sums or come one after the other.

struct Params {
    width: u32,
    height: u32,
    /// The columns that can be compared at every disparity.
    first_column: u32,
    columns: u32,
    /// The rows whose sums are in memory. The first one starts a band.
    first_row: u32,
    rows: u32,
    /// Number of disparities.
    count: u32,
    min_disparity: i32,
    /// Rows of a band, and beyond it, in which a path settles.
    band: u32,
    lead: u32,
    p1: i32,
    /// Percent of the second-best sum that must exceed the best one.
    keep: i32,
    tolerance: u32,
    /// Columns by which `bands` moves from one row to the next: -1, 0 or 1.
    slope: i32,
    /// Where `census` writes: 0 for the left image, then the right one.
    target_offset: u32,
    _pad: u32,
    /// The penalty for a large change of disparity, by the difference in
    /// brightness between neighbours on a path.
    jumps: array<vec4<i32>, 64>,
}

// Four disparities each. Replaced by the number that the range needs.
const QUADS: u32 = 16u;

/// Above every cost, for disparities outside the range.
const FAR: i32 = 1 << 14;
const HIGHEST: i32 = 0x7fffffff;
const NAN: u32 = 0x7fc00000u;

@group(0) @binding(0) var<uniform> params: Params;
/// Grey levels, four to a word.
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> census_out: array<u32>;
/// The left image, then the right one.
@group(0) @binding(2) var<storage, read> census_in: array<u32>;
/// For every pixel its sums over the paths, two to a word.
@group(0) @binding(3) var<storage, read_write> sums: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> sums_in: array<vec2<u32>>;
/// For every pixel of the right image the complement of its lowest sum and of
/// the left column that has it; 0 if it was no match.
@group(0) @binding(5) var<storage, read_write> winners: array<atomic<u32>>;
/// The bits of the disparities.
@group(0) @binding(6) var<storage, read_write> disparities: array<u32>;

fn grey(x: i32, y: i32) -> i32 {
    let at = u32(y) * params.width + u32(x);
    return i32((pixels[at >> 2u] >> ((at & 3u) * 8u)) & 0xffu);
}

/// Every second pixel of a 9x7 window: is it darker? Beyond the border the
/// outermost pixels repeat.
@compute @workgroup_size(8, 8)
fn census(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }
    let last = vec2<i32>(i32(params.width), i32(params.height)) - 1;
    let at = vec2<i32>(id.xy);
    let middle = grey(at.x, at.y);
    var bits = 0u;
    for (var dy = -3; dy <= 3; dy++) {
        let y = clamp(at.y + dy, 0, last.y);
        for (var dx = -4 + ((dy + 3) & 1); dx <= 4; dx += 2) {
            let darker = grey(clamp(at.x + dx, 0, last.x), y) < middle;
            bits = (bits << 1u) | u32(darker);
        }
    }
    census_out[params.target_offset + id.y * params.width + id.x] = bits;
}

/// The costs of a path at two pixels in turn. The first and last entry stay
/// FAR, so a step outside the range is never the best.
var<workgroup> path: array<array<vec4<i32>, QUADS + 2u>, 2>;
/// The lowest of them, and a third one that is made ready for the next pixel.
var<workgroup> least: array<atomic<i32>, 3>;

/// Follows a line from `start` by `step`, over the positions `low..high`. Only
/// those inside `inner` add to the sums, or replace them.
fn follow(
    lane: u32,
    start: vec2<i32>,
    step: vec2<i32>,
    low: i32,
    high: i32,
    inner: vec2<i32>,
    backwards: bool,
    replace: bool,
) {
    // Without a pixel before it, the first cost is the matching cost alone.
    path[0][lane + 1u] = vec4<i32>(0);
    if (lane == 0u) {
        for (var i = 0u; i < 2u; i++) {
            path[i][0] = vec4<i32>(FAR);
            path[i][QUADS + 1u] = vec4<i32>(FAR);
        }
        atomicStore(&least[0], 0);
        atomicStore(&least[1], HIGHEST);
    }
    workgroupBarrier();

    let d = vec4<i32>(i32(lane * 4u)) + vec4<i32>(0, 1, 2, 3);
    let inside = d < vec4<i32>(i32(params.count));
    let right_image = i32(params.width * params.height) - params.min_disparity;
    var before = 0u;
    var slot = 0u;
    var last_grey = 0;
    for (var i = low; i < high; i++) {
        let t = select(i, high - 1 - (i - low), backwards);
        let at = start + step * t;
        let level = grey(at.x, at.y);
        let change = select(u32(abs(level - last_grey)), 0u, i == low);
        last_grey = level;
        let jump = params.jumps[change >> 2u][change & 3u];

        let pixel = at.y * i32(params.width) + at.x;
        let left = census_in[pixel];
        let matched = vec4<i32>(right_image + pixel) - d;
        let right = vec4<u32>(
            census_in[matched.x],
            census_in[matched.y],
            census_in[matched.z],
            census_in[matched.w],
        );
        let differing = vec4<i32>(countOneBits(vec4<u32>(left) ^ right));
        let cost = select(vec4<i32>(FAR), differing, inside);

        let same = path[before][lane + 1u];
        let lower = vec4<i32>(path[before][lane].w, same.xyz);
        let upper = vec4<i32>(same.yzw, path[before][lane + 2u].x);
        let near = min(same, min(lower, upper) + params.p1) - atomicLoad(&least[slot]);
        let now = cost + min(near, vec4<i32>(jump));

        before = 1u - before;
        path[before][lane + 1u] = now;
        slot = select(slot + 1u, 0u, slot == 2u);
        atomicMin(&least[slot], min(min(now.x, now.y), min(now.z, now.w)));
        if (lane == 0u) {
            atomicStore(&least[select(slot + 1u, 0u, slot == 2u)], HIGHEST);
        }

        if (t >= inner.x && t < inner.y) {
            let row = u32(at.y) - params.first_row;
            let column = u32(at.x) - params.first_column;
            let sum = (row * params.columns + column) * QUADS + lane;
            // A sum stays below 2^15. What the disparities outside the range
            // carry over only reaches others outside it.
            let more = vec2<u32>(now.xz) + (vec2<u32>(now.yw) << vec2<u32>(16u));
            if (replace) {
                sums[sum] = more;
            } else {
                sums[sum] += more;
            }
        }
        workgroupBarrier();
    }
}

/// Both paths along a row. They come first and start the sums.
@compute @workgroup_size(QUADS)
fn rows(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let start = vec2<i32>(vec2<u32>(params.first_column, params.first_row + group.x));
    let step = vec2<i32>(1, 0);
    let end = i32(params.columns);
    follow(lane, start, step, 0, end, vec2<i32>(0, end), false, true);
    follow(lane, start, step, 0, end, vec2<i32>(0, end), true, false);
}

/// The path down a line of a band and the one up. `slope` says which line.
@compute @workgroup_size(QUADS)
fn bands(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let columns = i32(params.columns);
    let lead = i32(params.lead);
    let slope = params.slope;
    let top = i32(params.first_row + group.y * params.band);
    let to_bottom = i32(params.height) - top;
    let inner = vec2<i32>(0, min(i32(params.band), to_bottom));

    // The column in row `top`, and the positions at which the line is inside.
    var column = i32(group.x);
    var valid = vec2<i32>(-lead, inner.y + lead);
    if (slope > 0) {
        column -= i32(params.band) - 1;
        valid = vec2<i32>(-column, columns - column);
    } else if (slope < 0) {
        valid = vec2<i32>(column - columns + 1, column + 1);
    }
    let start = vec2<i32>(i32(params.first_column) + column, top);
    let step = vec2<i32>(slope, 1);

    let above = max(-min(lead, top), valid.x);
    follow(lane, start, step, above, min(inner.y, valid.y), inner, false, false);
    let below = min(min(inner.y + lead, to_bottom), valid.y);
    follow(lane, start, step, max(0, valid.x), below, inner, true, false);
}

fn unpack(pair: vec2<u32>) -> vec4<u32> {
    return vec4<u32>(pair.x & 0xffffu, pair.x >> 16u, pair.y & 0xffffu, pair.y >> 16u);
}

/// `n / m` as the CPU rounds it, for `0 <= n <= m / 2 < 2^16`. The division of
/// WGSL may be off by a few units in the last place.
fn quotient(n: u32, m: u32) -> f32 {
    if (n == 0u) {
        return 0.0;
    }
    var bits = bitcast<u32>(f32(n) / f32(m));
    // bits stands for whole * 2^-scale, with 24 <= scale < 48.
    let whole = (bits & 0x7fffffu) | 0x800000u;
    let scale = 150u - (bits >> 23u);
    // Small, so it does not matter that both products wrap around.
    var rest = i32(((n << 16u) << (scale - 16u)) - whole * m);
    let half = i32(m >> 1u);
    while (rest > half) {
        bits += 1u;
        rest -= i32(m);
    }
    while (rest < -half) {
        bits -= 1u;
        rest += i32(m);
    }
    return bitcast<f32>(bits);
}

@compute @workgroup_size(8, 8)
fn select_best(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.columns || id.y >= params.rows) {
        return;
    }
    let first = (id.y * params.columns + id.x) * QUADS;
    let count = vec4<u32>(params.count);

    // The first of the lowest sums: its sum above, its place below.
    var lowest = vec4<u32>(0xffffffffu);
    for (var quad = 0u; quad < QUADS; quad++) {
        let d = vec4<u32>(quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
        let keys = (unpack(sums_in[first + quad]) << vec4<u32>(16u)) | d;
        lowest = min(lowest, select(vec4<u32>(0xffffffffu), keys, d < count));
    }
    let key = min(min(lowest.x, lowest.y), min(lowest.z, lowest.w));
    let least = i32(key >> 16u);
    let best = key & 0xffffu;

    // Another match nearly as good, that is not the neighbour.
    var others = vec4<u32>(0x7fffu);
    for (var quad = 0u; quad < QUADS; quad++) {
        let d = vec4<u32>(quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
        let apart = (d + 1u < vec4<u32>(best)) | (d > vec4<u32>(best + 1u));
        let sum = unpack(sums_in[first + quad]);
        others = min(others, select(vec4<u32>(0x7fffu), sum, apart & (d < count)));
    }
    let rival = i32(min(min(others.x, others.y), min(others.z, others.w)));

    let x = params.first_column + id.x;
    let row = (params.first_row + id.y) * params.width;
    let d = params.min_disparity + i32(best);
    atomicMax(&winners[row + u32(i32(x) - d)], ~((key & 0xffff0000u) | x));

    if (rival * params.keep <= least * 100) {
        disparities[row + x] = NAN;
        return;
    }
    // Two lines of equal slope, the shape of a cost that counts differences.
    var offset = 0.0;
    if (best > 0u && best + 1u < params.count) {
        let a = i32(sum_of(first, best - 1u));
        let c = i32(sum_of(first, best + 1u));
        let steepest = max(a, c) - least;
        if (steepest > 0) {
            offset = quotient(u32(abs(a - c)), u32(2 * steepest));
            offset = select(offset, -offset, a < c);
        }
    }
    disparities[row + x] = bitcast<u32>(f32(d) + offset);
}

fn sum_of(first: u32, d: u32) -> u32 {
    return unpack(sums_in[first + (d >> 2u)])[d & 3u];
}

/// Whether the match at disparity `d` points back.
fn agrees(row: u32, x: u32, d: i32) -> bool {
    let matched = i32(x) - d;
    if (matched < 0 || matched >= i32(params.width)) {
        return true;
    }
    let winner = atomicLoad(&winners[row + u32(matched)]);
    if (winner == 0u) {
        return true;
    }
    let other = i32(~winner & 0xffffu) - matched;
    return u32(abs(other - d)) <= params.tolerance;
}

@compute @workgroup_size(8, 8)
fn check(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.rows) {
        return;
    }
    let row = (params.first_row + id.y) * params.width;
    let tested = id.x >= params.first_column && id.x < params.first_column + params.columns;
    if (!tested) {
        disparities[row + id.x] = NAN;
        return;
    }
    let bits = disparities[row + id.x];
    if (bits == NAN) {
        return;
    }
    // Both whole pixels around the match must point back.
    let d = bitcast<f32>(bits);
    if (!agrees(row, id.x, i32(floor(d))) && !agrees(row, id.x, i32(ceil(d)))) {
        disparities[row + id.x] = NAN;
    }
}
