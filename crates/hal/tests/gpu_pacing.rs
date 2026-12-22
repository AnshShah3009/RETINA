//! Compute work must leave room for the desktop: no launch may occupy the GPU
//! for long in one piece, and splitting must not change any result.

use cv_hal::gpu::{ComputeKernel, GpuContext};
use cv_hal::gpu_kernels::buffer_utils::read_buffer;
use std::time::Duration;
use wgpu::util::DeviceExt;

fn context() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipped, no GPU: {e}");
            None
        }
    }
}

fn storage(ctx: &GpuContext, words: usize) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: words as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn bind(ctx: &GpuContext, kernel: &ComputeKernel, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .zip(0..)
        .map(|(b, binding)| wgpu::BindGroupEntry {
            binding,
            resource: b.as_entire_binding(),
        })
        .collect();
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &kernel.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn read(ctx: &GpuContext, buffer: &wgpu::Buffer, words: usize) -> Vec<u32> {
    pollster::block_on(read_buffer(
        ctx.device.clone(),
        &ctx.queue,
        buffer,
        0,
        words * 4,
    ))
    .unwrap()
}

/// Keeps every invocation busy for a time that `ROUNDS` controls.
fn spin(rounds: u32) -> String {
    format!(
        "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
             var x = id.x + 1u;
             for (var i = 0u; i < {rounds}u; i++) {{ x = x * 1664525u + (x >> 7u) + i; }}
             out[id.x] = x;
         }}"
    )
}

#[test]
fn a_long_kernel_runs_in_short_slices() {
    let Some(ctx) = context() else { return };
    let groups = 40_000u32;
    let words = groups as usize * 64;

    ctx.set_slice_budget(None);
    let kernel = ctx.create_compute_pipeline(&spin(60_000), "main");
    let whole = storage(&ctx, words);
    let start = std::time::Instant::now();
    let report = ctx.run_kernel(
        &kernel,
        &[&bind(&ctx, &kernel, &[&whole])],
        (groups, 1, 1),
        1,
    );
    let expected = read(&ctx, &whole, words);
    let unsliced = start.elapsed();
    assert_eq!(report.slices, 1);

    let budget = Duration::from_millis(4);
    ctx.set_slice_budget(Some(budget));
    // Other programs on the GPU can delay a slice. They do not do so every time,
    // but a slice that is too long is so in every run.
    let mut longest = Duration::MAX;
    for _ in 0..5 {
        let sliced = storage(&ctx, words);
        let start = std::time::Instant::now();
        let report = ctx.run_kernel(
            &kernel,
            &[&bind(&ctx, &kernel, &[&sliced])],
            (groups, 1, 1),
            1,
        );
        let actual = read(&ctx, &sliced, words);
        let total = start.elapsed();
        println!("whole {unsliced:?}; sliced {total:?}: {report:?}");
        assert!(actual == expected, "slicing changed the result");
        if unsliced < Duration::from_millis(40) {
            eprintln!("GPU too fast for this test to say anything about slices");
            return;
        }
        assert!(report.slices > 5, "{report:?}");
        longest = longest.min(report.longest);
        if longest < 4 * budget {
            return;
        }
    }
    panic!("the longest slice took {longest:?} at best");
}

/// One word per built-in component and invocation, on a 3-D grid.
const BUILT_INS: &str = "
    struct In {
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>,
    }
    @group(0) @binding(0) var<storage, read_write> out: array<u32>;
    @compute @workgroup_size(4, 2, 1)
    fn main(
        in: In,
        @builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) li: u32,
    ) {
        let group = in.wid.x + in.nwg.x * (in.wid.y + in.nwg.y * in.wid.z);
        let at = (group * 8u + li) * 4u;
        out[at] += 1u;
        out[at + 1u] = gid.x | (gid.y << 10u) | (gid.z << 20u);
        out[at + 2u] = in.nwg.x | (in.nwg.y << 10u) | (in.nwg.z << 20u);
        out[at + 3u] = lid.x + 4u * lid.y;
    }";

#[test]
fn shaders_see_the_ids_of_the_whole_dispatch() {
    let Some(ctx) = context() else { return };
    let (x, y, z) = (7u32, 5u32, 3u32);
    let words = (x * y * z * 8 * 4) as usize;
    let kernel = ctx.create_compute_pipeline(BUILT_INS, "main");
    // So short that slices start at one workgroup and at most double, however
    // the timing turns out: 1, 2, 4, 7, 14, 7, 28, 7, 35 is the fastest course.
    ctx.set_slice_budget(Some(Duration::from_nanos(1)));
    let out = storage(&ctx, words);
    let report = ctx.run_kernel(&kernel, &[&bind(&ctx, &kernel, &[&out])], (x, y, z), 1);
    assert!(report.slices >= 9, "{report:?}");

    let got = read(&ctx, &out, words);
    for (at, got) in got.chunks_exact(4).enumerate() {
        let (group, li) = (at as u32 / 8, at as u32 % 8);
        let gid = [
            group % x * 4 + li % 4,
            group / x % y * 2 + li / 4,
            group / (x * y),
        ];
        let expected = [
            1,
            gid[0] | gid[1] << 10 | gid[2] << 20,
            x | y << 10 | z << 20,
            li,
        ];
        assert_eq!(got, expected, "invocation {at}");
    }
}

#[test]
fn a_batch_keeps_the_order_and_submits_at_the_end() {
    let Some(ctx) = context() else { return };
    let kernel = ctx.create_compute_pipeline(
        "@group(0) @binding(0) var<storage, read_write> x: array<u32>;
         @group(0) @binding(1) var<uniform> add: vec4<u32>;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             x[id.x] = x[id.x] * 3u + add.x;
         }",
        "main",
    );
    for budget in [None, Some(Duration::from_micros(300)), ctx.slice_budget()] {
        ctx.set_slice_budget(budget);
        let x = storage(&ctx, 640);
        let step = |n: u32| {
            let add = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::bytes_of(&[n, 0, 0, 0]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            bind(&ctx, &kernel, &[&x, &add])
        };
        let steps = [step(1), step(2)];
        let mut batch = ctx.kernel_batch();
        let mut expected = 0u32;
        for i in 0..200 {
            batch.run(&kernel, &[&steps[i % 2]], (10, 1, 1), 1);
            expected = expected.wrapping_mul(3).wrapping_add(i as u32 % 2 + 1);
        }
        drop(batch);
        assert_eq!(read(&ctx, &x, 640), vec![expected; 640], "{budget:?}");
    }
}

/// A kernel launched past `run_kernel` would escape the budget.
#[test]
fn compute_work_is_launched_in_one_place() {
    fn visit(dir: &std::path::Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, found);
            } else if path.extension().is_some_and(|e| e == "rs")
                && !path.ends_with("gpu/launch.rs")
            {
                let source = std::fs::read_to_string(&path).unwrap();
                for (n, line) in source.lines().enumerate() {
                    if line.contains(".dispatch_workgroups") && !line.trim().starts_with("//") {
                        found.push(format!("{}:{}: {}", path.display(), n + 1, line.trim()));
                    }
                }
            }
        }
    }
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(crates).unwrap().flatten() {
        let src = entry.path().join("src");
        if src.is_dir() {
            visit(&src, &mut found);
        }
    }
    assert!(
        found.is_empty(),
        "use GpuContext::run_kernel instead of:\n{}",
        found.join("\n")
    );
}
