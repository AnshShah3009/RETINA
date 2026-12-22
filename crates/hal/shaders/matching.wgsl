// The train descriptors are visited in several passes, because one invocation cannot be
// interrupted: over a million of them it would hold the GPU for a noticeable
// time (see gpu_kernels::run_in_passes). The best two so far
// are kept in `matches_out`.

struct Params {
    query_len: u32,
    desc_size: u32, // bytes per descriptor
    // Train descriptors `first..end` are visited in this pass.
    first: u32,
    end: u32,
}

@group(0) @binding(0) var<storage, read> query_data: array<u32>;
@group(0) @binding(1) var<storage, read> train_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> matches_out: array<vec4<f32>>; // [train_idx, distance, second_best, 0]
@group(0) @binding(3) var<uniform> params: Params;

// The four bytes that start at byte `at`, which need not be a multiple of 4.
fn query_word(at: u32) -> u32 {
    let shift = (at & 3u) * 8u;
    let word = query_data[at >> 2u] >> shift;
    if (shift == 0u) {
        return word;
    }
    return word | (query_data[(at >> 2u) + 1u] << (32u - shift));
}

fn train_word(at: u32) -> u32 {
    let shift = (at & 3u) * 8u;
    let word = train_data[at >> 2u] >> shift;
    if (shift == 0u) {
        return word;
    }
    return word | (train_data[(at >> 2u) + 1u] << (32u - shift));
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    // 1-D range dispatched as a 2-D grid so no axis exceeds 65535
    // workgroups (see gpu_kernels::dispatch_1d); surplus tail invocations
    // fall out at the bounds check below.
    let q_idx = global_id.x + global_id.y * num_wg.x * 64u;
    if (q_idx >= params.query_len) {
        return;
    }

    let u32_per_desc = params.desc_size / 4u;
    let q_base = q_idx * u32_per_desc;
    // Descriptors are packed without padding, so with a size that is not a
    // multiple of 4 (AKAZE has 61 bytes) they start in the middle of a word.
    let tail_bytes = params.desc_size & 3u;
    let tail_mask = (1u << (tail_bytes * 8u)) - 1u;
    let q_byte = q_idx * params.desc_size;

    var best_dist = 1000000u;
    var second_best = 1000000u;
    var best_train_idx = 0u;

    if (params.first > 0u) {
        let found = matches_out[q_idx];
        best_train_idx = u32(found.x);
        best_dist = u32(found.y);
        second_best = u32(found.z);
    }

    for (var t_idx = params.first; t_idx < params.end; t_idx++) {
        let t_base = t_idx * u32_per_desc;
        var dist = 0u;
        
        if (tail_bytes == 0u) {
            for (var i = 0u; i < u32_per_desc; i++) {
                dist += countOneBits(query_data[q_base + i] ^ train_data[t_base + i]);
            }
        } else {
            let t_byte = t_idx * params.desc_size;
            for (var i = 0u; i < u32_per_desc; i++) {
                dist += countOneBits(query_word(q_byte + 4u * i) ^ train_word(t_byte + 4u * i));
            }
            let end = 4u * u32_per_desc;
            dist += countOneBits((query_word(q_byte + end) ^ train_word(t_byte + end)) & tail_mask);
        }

        if (dist < best_dist) {
            second_best = best_dist;
            best_dist = dist;
            best_train_idx = t_idx;
        } else if (dist < second_best) {
            second_best = dist;
        }
    }

    // Output all candidates for host-side ratio test or filter here
    matches_out[q_idx] = vec4<f32>(f32(best_train_idx), f32(best_dist), f32(second_best), 0.0);
}
