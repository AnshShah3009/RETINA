//! The CubeCL volume, point-cloud and motion kernels against outside
//! references and the CPU backend.
//!
//! Reference values come from Open3D 0.20, OpenCV 4.13 or geometry with a
//! closed-form answer; each test says which. The CPU comparison then covers
//! every value, sizes that are awkward for the kernels, and NaN.
//!
//! Every check runs on the wgpu runtime, and on CUDA as well when the build
//! links it (`--features cubecl-cuda`) and the machine has a device.
//!
//! The ignored `timings_*` tests print how these kernels compare with the
//! hand-written WGSL ones:
//!
//!   cargo test -p cv-hal --features cubecl-cuda --test cubecl_volume \
//!     -- --ignored --nocapture --test-threads 1

#![cfg(feature = "cubecl")]

use std::hint::black_box;
use std::time::Instant;

use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_core::{CpuTensor, Tensor, TensorShape};
use cv_hal::context::{ComputeContext, Mog2Params};
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
use cv_hal::gpu_kernels::cubecl_proto as proto;
use cv_hal::gpu_kernels::cubecl_volume as vol;
use cv_hal::gpu_kernels::marching_cubes::{Vertex, extract_mesh_v2};
use cv_hal::gpu_kernels::optical_flow::{self as wgsl_flow, FlowBlurMode, Tvl1Config};
use cv_hal::gpu_kernels::radix_sort::radix_sort_key_value_u32;
use cv_hal::gpu_kernels::spatial::voxel_downsample;
use cv_hal::tensor_ext::TensorToGpu;

/// Every runtime this build and machine offer: wgpu always, a missing wgpu
/// adapter being a failure, and CUDA when it is linked and present.
fn runtimes() -> Vec<(&'static str, AdvancedContext)> {
    let wgpu = cubecl::Device::Wgpu(WgpuDevice::default());
    let mut all = vec![("wgpu", AdvancedContext::from_device(&wgpu))];
    match cubecl::Device::cuda(0) {
        Ok(cuda) => all.push(("cuda", AdvancedContext::from_device(&cuda))),
        Err(e) => println!("CUDA not covered: {e}"),
    }
    all
}

fn upload(ctx: &AdvancedContext, data: &[f32], shape: &[usize]) -> TensorHandle {
    proto::tensor_from_slice(ctx.client(), data, shape.to_vec()).unwrap()
}

fn download(ctx: &AdvancedContext, tensor: &TensorHandle) -> Vec<f32> {
    proto::tensor_to_slice(ctx.client(), tensor).unwrap()
}

/// `data` in rows padded with `-1000`, as a tensor whose strides say so.
fn upload_padded(ctx: &AdvancedContext, data: &[f32], shape: &[usize]) -> TensorHandle {
    let width = *shape.last().unwrap();
    let stride = width + 3;
    let mut rows = Vec::new();
    for row in data.chunks(width) {
        rows.extend_from_slice(row);
        rows.extend([-1000.0f32; 3]);
    }
    let mut strides = vec![1; shape.len()];
    let mut dense = stride;
    for i in (0..shape.len() - 1).rev() {
        strides[i] = dense;
        dense *= shape[i];
    }
    let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    let handle = ctx.client().create_from_slice(&bytes);
    TensorHandle::new(handle, shape.to_vec(), strides, proto::f32_storage())
}

fn cpu_tensor(data: &[f32], c: usize, h: usize, w: usize) -> CpuTensor<f32> {
    Tensor::from_vec(data.to_vec(), TensorShape::new(c, h, w)).unwrap()
}

/// Panics if `got` is further than `tol` from `want` anywhere. NaN matches
/// only NaN.
fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let mut worst = (0.0f32, 0);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let off = match (g.is_nan(), w.is_nan()) {
            (true, true) => 0.0,
            (false, false) if g == w => 0.0,
            (false, false) => (g - w).abs(),
            _ => f32::INFINITY,
        };
        if off > worst.0 {
            worst = (off, i);
        }
    }
    let (off, i) = worst;
    assert!(
        off <= tol,
        "{label}: off by {off} at {i} ({} vs {})",
        got[i],
        want[i]
    );
}

/// What [`race`] times: run the operation this many times, then wait for the
/// device.
type Contender<'a> = (String, Box<dyn FnMut(usize) + 'a>);

/// Median times in milliseconds: one call then a wait for the device, and
/// eight calls then one wait, divided by eight, also at the 10th percentile.
/// The contenders take turns, so a neighbour's load on the machine falls on all
/// of them.
fn race(title: &str, rounds: usize, contenders: &mut [Contender]) {
    const BATCH: usize = 8;
    let mut times = vec![[Vec::new(), Vec::new()]; contenders.len()];
    for (_, run) in contenders.iter_mut() {
        // Compiles the kernels and fills the allocators.
        run(BATCH);
        run(1);
    }
    for _ in 0..rounds {
        for ((_, run), times) in contenders.iter_mut().zip(&mut times) {
            for (calls, times) in [1, BATCH].into_iter().zip(times) {
                let start = Instant::now();
                run(calls);
                times.push(start.elapsed().as_secs_f64() * 1e3 / calls as f64);
            }
        }
    }
    println!("{title}: ms, synced each call / every eighth / 10th percentile");
    for ((name, _), [single, batched]) in contenders.iter().zip(&mut times) {
        single.sort_by(f64::total_cmp);
        batched.sort_by(f64::total_cmp);
        println!(
            "  {name:<14} {:>9.3} {:>9.3} {:>9.3}",
            single[rounds / 2],
            batched[rounds / 2],
            batched[rounds / 10]
        );
    }
}

fn wgsl_context() -> &'static GpuContext {
    let ctx = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", ctx.device.adapter_info().name);
    ctx
}

fn wait_wgsl(ctx: &GpuContext) {
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

fn wait(ctx: &AdvancedContext) {
    pollster::block_on(ctx.client().sync()).unwrap();
}

// ============================================================================
// TSDF
// ============================================================================

type Pose = [[f32; 4]; 4];

const IDENTITY: Pose = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Image, voxel size, truncation and intrinsics of the Open3D reference.
const DEPTH_W: usize = 20;
const DEPTH_H: usize = 16;
const VOXEL: f32 = 0.05;
const TRUNC: f32 = 0.12;
const DEPTH_K: [f32; 4] = [22.0, 21.0, 9.3, 7.6];

/// The depth image of frame `k`: a bumpy slope with holes (0) and readings
/// beyond the 10 m limit. The last row and column are empty because Open3D
/// drops voxels that project onto the outer half of them.
fn frame_depth(k: usize) -> Vec<f32> {
    let mut depth = Vec::new();
    for v in 0..DEPTH_H {
        for u in 0..DEPTH_W {
            let bump = ((u * 7 + v * 5 + k * 3) % 11) as f32 / 11.0;
            let mut d = 0.62 + 0.011 * u as f32 - 0.007 * v as f32 + 0.03 * bump;
            if (u * 3 + v * 5 + k).is_multiple_of(13) || v == DEPTH_H - 1 || u == DEPTH_W - 1 {
                d = 0.0;
            } else if (u + v * 2 + k).is_multiple_of(17) {
                d = 12.0;
            }
            depth.push(d);
        }
    }
    depth
}

/// World-to-camera pose of frame `k`: a translation, then a rotation about two
/// axes as well.
fn frame_pose(k: usize) -> Pose {
    let mut first = IDENTITY;
    first[0][3] = -0.31;
    first[1][3] = -0.28;
    first[2][3] = 0.27;
    let second = [
        [0.978_030_9, -0.027_023_52, 0.206_700_9, -0.42],
        [0.0, 0.991_561_9, 0.129_634_14, -0.27],
        [-0.208_459_9, -0.126_786_2, 0.969_778_2, 0.36],
        [0.0, 0.0, 0.0, 1.0],
    ];
    [first, second][k]
}

/// `(voxel, tsdf, weight)` of Open3D 0.20's `t.geometry.VoxelBlockGrid` after
/// integrating frames 0 and 1 into one 16^3 block: `sdf = depth - z`, a depth
/// limit of 10, a running mean. Open3D places voxel `i` at `i * size`, so the
/// extrinsics were shifted by half a voxel, and it truncates the projection,
/// so the principal point was shifted by half a pixel.
#[rustfmt::skip]
const OPEN3D_TSDF: [((usize, usize, usize), f32, f32); 22] = [
    ((3, 5, 4), 0.508797, 1.0), ((4, 1, 5), 0.923090, 2.0), ((1, 6, 5), 0.122727, 1.0),
    ((2, 2, 6), 0.125002, 2.0), ((6, 5, 6), 0.717285, 1.0), ((7, 1, 7), 0.856061, 1.0),
    ((0, 3, 7), -0.237121, 1.0), ((4, 6, 7), -0.077703, 2.0), ((8, 9, 7), 0.325758, 1.0),
    ((5, 2, 8), -0.308175, 1.0), ((9, 5, 8), 0.626522, 2.0), ((2, 7, 8), -0.819697, 1.0),
    ((10, 1, 9), 0.475516, 2.0), ((3, 3, 9), -0.867705, 2.0), ((7, 6, 9), -0.243132, 1.0),
    ((11, 9, 9), -0.059849, 1.0), ((8, 2, 10), -0.414995, 2.0), ((12, 5, 10), 0.188720, 2.0),
    ((5, 7, 10), -0.964307, 1.0), ((9, 10, 10), -0.923485, 1.0), ((10, 6, 11), -0.576413, 2.0),
    ((11, 2, 12), -0.591201, 1.0),
];

/// Sums of tsdf and weight over the whole block, from the same run.
const OPEN3D_SUMS: (f32, f32) = (264.0956, 1390.0);

#[test]
fn tsdf_integrate_matches_open3d() {
    for (rt, ctx) in runtimes() {
        let mut volume = upload(&ctx, &[0.0; 2 * 16 * 16 * 16], &[32, 16, 16]);
        for k in 0..2 {
            let depth = upload(&ctx, &frame_depth(k), &[DEPTH_H, DEPTH_W]);
            let pose = frame_pose(k);
            vol::tsdf_integrate(&ctx, &depth, &pose, &DEPTH_K, &mut volume, VOXEL, TRUNC).unwrap();
        }
        let got = download(&ctx, &volume);
        for ((x, y, z), tsdf, weight) in OPEN3D_TSDF {
            let i = 2 * ((z * 16 + y) * 16 + x);
            assert_eq!(got[i + 1], weight, "{rt} weight at {x}, {y}, {z}");
            assert!(
                (got[i] - tsdf).abs() < 2e-5,
                "{rt} tsdf at {x}, {y}, {z}: {} vs {tsdf}",
                got[i]
            );
        }
        let sum = |first: usize| got[first..].iter().step_by(2).sum::<f32>();
        assert_eq!(sum(1), OPEN3D_SUMS.1, "{rt} weights");
        assert!((sum(0) - OPEN3D_SUMS.0).abs() < 1e-2, "{rt} sum {}", sum(0));
    }
}

/// `(tsdf, weight)` pairs with values the update has to respect: weights up to
/// and beyond the cap of 50.
fn used_volume(voxels: usize) -> Vec<f32> {
    (0..voxels)
        .flat_map(|i| {
            [
                (i * 37 % 201) as f32 / 100.0 - 1.0,
                [0.0, 1.0, 7.0, 49.0, 50.0][i % 5],
            ]
        })
        .collect()
}

#[test]
fn tsdf_integrate_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    // NaN and infinity are missing measurements, and 10 m is the last valid
    // depth.
    let mut depth = frame_depth(1);
    for (i, d) in depth.iter_mut().enumerate() {
        match i % 9 {
            2 => *d = f32::NAN,
            4 => *d = f32::INFINITY,
            5 => *d = -*d,
            7 => *d = 10.0,
            _ => {}
        }
    }
    for (rt, ctx) in runtimes() {
        let image = upload_padded(&ctx, &depth, &[DEPTH_H, DEPTH_W]);
        let cpu_image = cpu_tensor(&depth, 1, DEPTH_H, DEPTH_W);
        for (vx, vy, vz) in [(1, 1, 1), (17, 1, 9), (1, 13, 5), (11, 9, 13), (16, 16, 16)] {
            let data = used_volume(vx * vy * vz);
            let shape = [2 * vz, vy, vx];
            for pose in [frame_pose(0), frame_pose(1), IDENTITY] {
                let label = format!("{rt} {vx}x{vy}x{vz} {pose:?}");
                let mut want = cpu_tensor(&data, 2 * vz, vy, vx);
                cpu.tsdf_integrate(&cpu_image, &pose, &DEPTH_K, &mut want, VOXEL, TRUNC)
                    .unwrap();
                for mut volume in [
                    upload(&ctx, &data, &shape),
                    upload_padded(&ctx, &data, &shape),
                ] {
                    vol::tsdf_integrate(&ctx, &image, &pose, &DEPTH_K, &mut volume, VOXEL, TRUNC)
                        .unwrap();
                    assert_eq!(volume.shape()[..], shape);
                    let got = download(&ctx, &volume);
                    assert_close(&label, &got, want.as_slice().unwrap(), 2e-5);
                }
            }
        }
    }
}

/// A voxel that projects left of or above the image is not observed. One
/// column of the volume is in front of the single pixel, its neighbours are
/// not.
#[test]
fn tsdf_integrate_leaves_voxels_outside_the_image_alone() {
    for (rt, ctx) in runtimes() {
        let depth = upload(&ctx, &[0.3], &[1, 1]);
        let mut volume = upload(&ctx, &[0.0; 2 * 5 * 5 * 2], &[4, 5, 5]);
        let mut pose = IDENTITY;
        pose[0][3] = -0.125;
        pose[1][3] = -0.125;
        pose[2][3] = 0.2;
        // One voxel is about 2.2 pixels wide at this distance.
        let k = [10.0, 10.0, 0.0, 0.0];
        vol::tsdf_integrate(&ctx, &depth, &pose, &k, &mut volume, VOXEL, TRUNC).unwrap();
        let got = download(&ctx, &volume);
        let seen: Vec<usize> = (0..50).filter(|&i| got[2 * i + 1] > 0.0).collect();
        assert_eq!(seen, [12, 37], "{rt}");
    }
}

/// Signed distance to a sphere, clamped to the truncation band, `n` voxels a
/// side with weight 1.
fn sphere_volume(n: usize, centre: [f32; 3], radius: f32, voxel: f32, trunc: f32) -> Vec<f32> {
    let mut data = Vec::with_capacity(2 * n * n * n);
    for i in 0..n * n * n {
        let at = [i % n, i / n % n, i / n / n];
        let r2: f32 = (0..3)
            .map(|a| ((at[a] as f32 + 0.5) * voxel - centre[a]).powi(2))
            .sum();
        data.extend([((r2.sqrt() - radius) / trunc).clamp(-1.0, 1.0), 1.0]);
    }
    data
}

/// Depth and normal of a sphere, whose rays have a closed-form answer. The
/// field is not linear, so the tolerance is a tenth of a voxel.
#[test]
fn tsdf_raycast_finds_a_sphere() {
    let (centre, radius) = ([1.0f32, 1.05, 1.1], 0.5f32);
    let data = sphere_volume(40, centre, radius, VOXEL, 3.0 * VOXEL);
    // Turned about y by 0.35 rad and placed so that the sphere is in view.
    let (sin, cos) = 0.35f32.sin_cos();
    let eye = [0.55f32, 1.0, -0.2];
    let rows = [[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]];
    let mut pose = IDENTITY;
    for r in 0..3 {
        pose[r][..3].copy_from_slice(&rows[r]);
        pose[r][3] = -(0..3).map(|c| rows[r][c] * eye[c]).sum::<f32>();
    }
    let (w, h) = (37, 29);
    let (f, cx, cy) = (60.0, 18.0, 14.0);
    for (rt, ctx) in runtimes() {
        let volume = upload(&ctx, &data, &[80, 40, 40]);
        let out = vol::tsdf_raycast(
            &ctx,
            &volume,
            &pose,
            &[f, f, cx, cy],
            (w as u32, h as u32),
            (0.1, 3.0),
            VOXEL,
        )
        .unwrap();
        assert_eq!(out.shape()[..], [4, h, w]);
        let got = download(&ctx, &out);
        let mut hits = 0;
        for p in 0..w * h {
            let d = [((p % w) as f32 - cx) / f, ((p / w) as f32 - cy) / f, 1.0];
            let ray: [f32; 3] = std::array::from_fn(|c| (0..3).map(|r| rows[r][c] * d[r]).sum());
            // |eye + z * ray - centre| = radius
            let o: [f32; 3] = std::array::from_fn(|a| eye[a] - centre[a]);
            let dot = |a: [f32; 3], b: [f32; 3]| (0..3).map(|i| a[i] * b[i]).sum::<f32>();
            let (a, b, c) = (dot(ray, ray), dot(ray, o), dot(o, o) - radius * radius);
            let disc = b * b - a * c;
            if disc < -0.05 {
                assert_eq!(got[p], 0.0, "{rt} pixel {p} hit nothing");
            }
            // Grazing rays leave the band too soon to be exact.
            if disc < 0.05 {
                continue;
            }
            hits += 1;
            let z = (-b - disc.sqrt()) / a;
            assert!(
                (got[p] - z).abs() < 0.1 * VOXEL,
                "{rt} pixel {p}: {} vs {z}",
                got[p]
            );
            for i in 0..3 {
                let n = (o[i] + z * ray[i]) / radius;
                let g = got[(i + 1) * w * h + p];
                assert!(
                    (g - n).abs() < 0.05,
                    "{rt} pixel {p} normal {i}: {g} vs {n}"
                );
            }
        }
        assert!(hits > 300, "{hits} rays through the middle of the sphere");
    }
}

#[test]
fn tsdf_raycast_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    // An uneven volume, so that swapped axes show, with an unobserved part.
    let (vx, vy, vz) = (23, 17, 29);
    let mut data = Vec::new();
    for i in 0..vx * vy * vz {
        let (x, y, z) = (i % vx, i / vx % vy, i / vx / vy);
        let wall = 0.9 + 0.013 * x as f32 - 0.017 * y as f32 - (z as f32 + 0.5) * VOXEL;
        let seen = x + y > 6;
        data.extend([
            if seen {
                (wall / TRUNC).clamp(-1.0, 1.0)
            } else {
                0.0
            },
            seen as u8 as f32,
        ]);
    }
    let shape = [2 * vz, vy, vx];
    let cpu_volume = cpu_tensor(&data, 2 * vz, vy, vx);
    let mut inside = IDENTITY;
    inside[0][3] = -0.5;
    inside[1][3] = -0.4;
    inside[2][3] = -0.33;
    for (rt, ctx) in runtimes() {
        for volume in [
            upload(&ctx, &data, &shape),
            upload_padded(&ctx, &data, &shape),
        ] {
            for (pose, range) in [
                (frame_pose(0), (0.1, 3.0)),
                (frame_pose(1), (0.0, 5.0)),
                (inside, (0.05, 2.0)),
                // Starts behind the surface, ends before it, never starts.
                (inside, (0.7, 2.0)),
                (inside, (0.05, 0.3)),
                (inside, (2.0, 1.0)),
            ] {
                for (w, h) in [(1, 1), (31, 1), (1, 17), (33, 25)] {
                    let k = [30.0, 28.0, w as f32 / 2.0, h as f32 / 2.0];
                    let size = (w as u32, h as u32);
                    let want = cpu
                        .tsdf_raycast(&cpu_volume, &pose, &k, size, range, VOXEL, TRUNC)
                        .unwrap();
                    let out =
                        vol::tsdf_raycast(&ctx, &volume, &pose, &k, size, range, VOXEL).unwrap();
                    let got = download(&ctx, &out);
                    let want = want.as_slice().unwrap();
                    let label = format!("{rt} {w}x{h} range {range:?} {pose:?}");
                    assert_close(&label, &got[..w * h], &want[..w * h], 1e-4);
                    assert_close(&label, &got[w * h..], &want[w * h..], 2e-3);
                }
            }
        }
    }
}

#[test]
fn tsdf_arguments_are_checked() {
    let (_, ctx) = runtimes().remove(0);
    let zeros = |shape: &[usize]| upload(&ctx, &vec![0.0; shape.iter().product()], shape);
    let depth = zeros(&[4, 5]);
    let integrate = |depth: &TensorHandle, shape: &[usize], voxel: f32, trunc: f32| {
        let mut volume = zeros(shape);
        vol::tsdf_integrate(&ctx, depth, &IDENTITY, &DEPTH_K, &mut volume, voxel, trunc)
            .map(|()| download(&ctx, &volume))
    };
    // As on the CPU: a volume without a voxel is an error, an empty depth
    // image observes nothing.
    assert!(integrate(&depth, &[1, 3, 3], VOXEL, TRUNC).is_err());
    assert!(integrate(&depth, &[4, 0, 3], VOXEL, TRUNC).is_err());
    assert!(integrate(&depth, &[4, 3, 0], VOXEL, TRUNC).is_err());
    assert!(integrate(&depth, &[4, 9], VOXEL, TRUNC).is_err());
    assert!(integrate(&zeros(&[20]), &[4, 3, 3], VOXEL, TRUNC).is_err());
    assert!(integrate(&zeros(&[1, 4, 5]), &[4, 3, 3], VOXEL, TRUNC).is_err());
    let empty = proto::empty(ctx.client(), vec![0, 5], proto::f32_storage());
    assert_eq!(
        integrate(&empty, &[4, 3, 3], VOXEL, TRUNC).unwrap(),
        [0.0; 36]
    );

    let raycast = |volume: &TensorHandle, size, range, voxel| {
        vol::tsdf_raycast(&ctx, volume, &IDENTITY, &DEPTH_K, size, range, voxel)
    };
    let volume = zeros(&[4, 3, 3]);
    // A march that cannot advance never ends on the CPU.
    assert!(raycast(&volume, (4, 3), (0.1, 3.0), 0.0).is_err());
    assert!(raycast(&volume, (4, 3), (f32::NEG_INFINITY, 3.0), VOXEL).is_err());
    assert!(raycast(&depth, (4, 3), (0.1, 3.0), VOXEL).is_err());
    let out = raycast(&volume, (0, 3), (0.1, 3.0), VOXEL).unwrap();
    assert_eq!(out.shape()[..], [4, 3, 0]);
    let none = proto::empty(ctx.client(), vec![0, 3, 3], proto::f32_storage());
    let out = raycast(&none, (4, 3), (0.1, 3.0), VOXEL).unwrap();
    assert_eq!(download(&ctx, &out), [0.0; 48]);
    let out = raycast(&volume, (4, 3), (f32::NAN, 3.0), VOXEL).unwrap();
    assert_eq!(download(&ctx, &out), [0.0; 48]);
}

/// A volume of pseudo-random distances whose cells cover all 256 marching
/// cubes cases, with an unobserved voxel now and then.
fn ragged_volume(vx: usize, vy: usize, vz: usize) -> Vec<f32> {
    let mut data = Vec::new();
    for i in 0..vx * vy * vz {
        let (x, y, z) = (i % vx, i / vx % vy, i / vx / vy);
        let v = x * 73 + y * 151 + z * 211 + x * y * 17 + y * z * 29 + x * z * 41;
        data.push(((v % 199) as f64 / 99.0 - 1.003) as f32);
        let hole = (x * 5 + y * 11 + z * 3).is_multiple_of(53);
        data.push(if hole { 0.0 } else { (1 + (x + y) % 3) as f32 });
    }
    data
}

/// Triangles, total area, sum of the area vectors (which gives the winding)
/// and centre of area.
fn mesh_measures(mesh: &[Vertex]) -> (usize, f64, [f64; 3], [f64; 3]) {
    let (mut area, mut vector, mut centre) = (0.0, [0.0; 3], [0.0; 3]);
    for t in mesh.chunks_exact(3) {
        let p = |i: usize, a: usize| t[i].pos()[a] as f64;
        let e = |i: usize| -> [f64; 3] { std::array::from_fn(|a| p(i, a) - p(0, a)) };
        let (u, v) = (e(1), e(2));
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let size = 0.5 * cross.iter().map(|c| c * c).sum::<f64>().sqrt();
        area += size;
        for a in 0..3 {
            vector[a] += 0.5 * cross[a];
            centre[a] += size * (p(0, a) + p(1, a) + p(2, a)) / 3.0;
        }
    }
    (mesh.len() / 3, area, vector, centre.map(|c| c / area))
}

/// `extract_triangle_mesh` of Open3D 0.20's `UniformTSDFVolume` with
/// [`ragged_volume`] injected.
///
/// Open3D winds its triangles the other way round, so that the normals point
/// out of the object. Every backend here follows the table as printed, which
/// makes them point into it.
#[test]
fn tsdf_extract_mesh_matches_open3d() {
    let data = ragged_volume(16, 16, 16);
    for (rt, ctx) in runtimes() {
        let volume = upload(&ctx, &data, &[32, 16, 16]);
        let mesh = vol::tsdf_extract_mesh(&ctx, &volume, VOXEL, 0.0, 100_000).unwrap();
        let (triangles, area, vector, centre) = mesh_measures(&mesh);
        assert_eq!(triangles, 8929, "{rt}");
        assert!((area - 8.210199).abs() < 1e-4, "{rt} area {area}");
        for (got, want) in vector.iter().zip([-0.020431, 0.019988, 0.027826]) {
            assert!((got - want).abs() < 1e-5, "{rt} area vector {vector:?}");
        }
        for (got, want) in centre.iter().zip([0.401058, 0.398833, 0.401431]) {
            assert!((got - want).abs() < 1e-5, "{rt} centre {centre:?}");
        }
    }
}

#[test]
fn tsdf_extract_mesh_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        // One cell; a single row, and rows around the 256 cells of a block.
        for (vx, vy, vz) in [
            (2, 2, 2),
            (300, 2, 2),
            (2, 9, 31),
            (257, 5, 4),
            (258, 4, 5),
            (17, 23, 12),
        ] {
            let mut data = ragged_volume(vx, vy, vz);
            // Neither a NaN distance nor a NaN weight is a surface.
            if vx > 100 {
                data[2 * 7] = f32::NAN;
                data[2 * 40 + 1] = f32::NAN;
            }
            let shape = [2 * vz, vy, vx];
            let cpu_volume = cpu_tensor(&data, 2 * vz, vy, vx);
            for (iso, limit) in [(0.0, 100_000), (0.31, 100_000), (0.0, 37), (0.0, 0)] {
                let label = format!("{rt} {vx}x{vy}x{vz} iso {iso} limit {limit}");
                let want = cpu
                    .tsdf_extract_mesh(&cpu_volume, VOXEL, iso, limit)
                    .unwrap();
                for volume in [
                    upload(&ctx, &data, &shape),
                    upload_padded(&ctx, &data, &shape),
                ] {
                    let got = vol::tsdf_extract_mesh(&ctx, &volume, VOXEL, iso, limit).unwrap();
                    assert_eq!(got.len(), want.len(), "{label}");
                    // The same triangles in the same order.
                    let values = |mesh: &[Vertex], normal: bool| -> Vec<f32> {
                        let part = |v: &Vertex| if normal { *v.norm() } else { *v.pos() };
                        mesh.iter().flat_map(part).collect()
                    };
                    assert_close(&label, &values(&got, false), &values(&want, false), 5e-6);
                    // The normal of a sliver is mostly rounding.
                    for (g, w) in got.chunks(3).zip(want.chunks(3)) {
                        if mesh_measures(w).1 > 1e-6 {
                            assert_close(&label, &values(g, true), &values(w, true), 2e-2);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_volume_without_a_cell_has_no_mesh() {
    let (_, ctx) = runtimes().remove(0);
    let mesh = |shape: &[usize], iso: f32| {
        let data = vec![1.0; shape.iter().product()];
        vol::tsdf_extract_mesh(&ctx, &upload(&ctx, &data, shape), VOXEL, iso, 100)
    };
    for shape in [[2, 1, 1], [4, 1, 5], [4, 5, 1], [2, 5, 5], [8, 4, 4]] {
        assert!(mesh(&shape, 0.0).unwrap().is_empty(), "{shape:?}");
    }
    assert!(mesh(&[8, 4, 4], f32::NAN).unwrap().is_empty());
    let none = proto::empty(ctx.client(), vec![0, 3, 3], proto::f32_storage());
    let none = vol::tsdf_extract_mesh(&ctx, &none, VOXEL, 0.0, 100).unwrap();
    assert!(none.is_empty());
    assert!(mesh(&[8, 4], 0.0).is_err());
}

// ============================================================================
// Radix sort
// ============================================================================

fn upload_u32(ctx: &AdvancedContext, data: &[u32], shape: &[usize]) -> TensorHandle {
    let handle = ctx.client().create_from_slice(bytemuck::cast_slice(data));
    TensorHandle::new_contiguous(shape.to_vec(), handle, proto::u32_storage())
}

fn download_u32(ctx: &AdvancedContext, tensor: &TensorHandle) -> Vec<u32> {
    proto::tensor_to_slice_u32(ctx.client(), tensor).unwrap()
}

fn random_u32(n: usize) -> Vec<u32> {
    let mut state = 0x9e37_79b9u32;
    let next = |_| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    (0..n).map(next).collect()
}

/// Against the standard library's stable sort, at sizes around a unit, a word
/// of a mask, a block and a scan of one and two levels.
#[test]
fn radix_sort_is_a_stable_sort() {
    for (rt, ctx) in runtimes() {
        for n in [0, 1, 2, 5, 31, 33, 1023, 1024, 1025, 4097, 70_001, 300_000] {
            let random = random_u32(n);
            let few: Vec<u32> = random.iter().map(|v| (v % 3) << 30 | v % 2).collect();
            let falling: Vec<u32> = (0..n as u32).map(|i| u32::MAX - i).collect();
            for (name, keys) in [("random", random), ("few", few), ("falling", falling)] {
                let label = format!("{rt} {name} {n}");
                let mut pairs: Vec<(u32, u32)> = keys.iter().copied().zip(0..).collect();
                pairs.sort_by_key(|p| p.0);
                let (want_keys, want_values): (Vec<u32>, Vec<u32>) = pairs.into_iter().unzip();

                let k = upload_u32(&ctx, &keys, &[n]);
                let v = upload_u32(&ctx, &(0..n as u32).collect::<Vec<_>>(), &[n]);
                let (got_keys, got_values) = vol::radix_sort_key_value_u32(&ctx, &k, &v).unwrap();
                assert!(download_u32(&ctx, &got_keys) == want_keys, "{label}: keys");
                assert!(
                    download_u32(&ctx, &got_values) == want_values,
                    "{label}: values"
                );
                let alone = vol::radix_sort_u32(&ctx, &k).unwrap();
                assert!(
                    download_u32(&ctx, &alone) == want_keys,
                    "{label}: keys alone"
                );
                assert!(download_u32(&ctx, &k) == keys, "{label}: input changed");
            }
        }
    }
}

#[test]
fn radix_sort_keeps_shapes_and_checks_its_arguments() {
    let (_, ctx) = runtimes().remove(0);
    let keys = upload_u32(&ctx, &[5, 3, 9, 1, 0, 7], &[2, 3]);
    let values = upload_u32(&ctx, &[0, 1, 2, 3, 4, 5], &[6]);
    let (k, v) = vol::radix_sort_key_value_u32(&ctx, &keys, &values).unwrap();
    assert_eq!((&k.shape()[..], &v.shape()[..]), (&[2, 3][..], &[6][..]));
    assert_eq!(download_u32(&ctx, &k), [0, 1, 3, 5, 7, 9]);
    assert_eq!(download_u32(&ctx, &v), [4, 3, 1, 0, 5, 2]);
    let five = upload_u32(&ctx, &[0; 5], &[5]);
    assert!(vol::radix_sort_key_value_u32(&ctx, &keys, &five).is_err());
    assert!(vol::radix_sort_u32(&ctx, &upload(&ctx, &[1.0], &[1])).is_err());
}

// ============================================================================
// Point clouds
// ============================================================================

/// `n` homogeneous points on a bumpy saddle in front of the origin.
fn saddle_cloud(n: usize) -> Vec<f32> {
    let point = |i: usize| {
        let x = (i * 37 % 101) as f64 / 101.0 * 2.0 - 1.0;
        let y = (i * 61 % 103) as f64 / 103.0 * 2.0 - 1.0;
        let z = 3.0 + 0.3 * x * x - 0.2 * y * x + 0.02 * (i * 7 % 5) as f64;
        [x as f32, y as f32, z as f32, 1.0]
    };
    (0..n).flat_map(point).collect()
}

/// `n` points at random places on a sphere of radius 1 around (0.2, 0.1, 4),
/// off it by up to 0.02.
fn random_cloud(n: usize) -> Vec<f32> {
    let unit = |v: u32| v as f32 / u32::MAX as f32 * 2.0 - 1.0;
    let point = |v: &[u32]| {
        let (x, y, z) = (unit(v[0]), unit(v[1]), unit(v[2]));
        let r = (1.0 + 0.02 * unit(v[3])) / (x * x + y * y + z * z).sqrt().max(1e-3);
        [0.2 + x * r, 0.1 + y * r, 4.0 + z * r, 1.0]
    };
    random_u32(4 * n).chunks(4).flat_map(point).collect()
}

#[test]
fn pointcloud_transform_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    // Every element differs, and the last row is not (0, 0, 0, 1).
    let m = [
        [0.9, -0.3, 0.2, 1.5],
        [0.4, 1.1, -0.7, -2.5],
        [-0.6, 0.05, 0.8, 0.25],
        [0.01, -0.02, 0.03, 1.25],
    ];
    for (rt, ctx) in runtimes() {
        for n in [0usize, 1, 63, 65, 1001] {
            let mut data = random_cloud(n);
            if n > 2 {
                data[5] = f32::NAN;
                data[7] = 0.0;
            }
            for points in [
                upload(&ctx, &data, &[n, 4]),
                upload_padded(&ctx, &data, &[n, 4]),
            ] {
                let got = vol::pointcloud_transform(&ctx, &points, &m).unwrap();
                assert_eq!(got.shape()[..], [n, 4]);
                let want = cpu
                    .pointcloud_transform(&cpu_tensor(&data, 1, n, 4), &m)
                    .unwrap();
                let want = want.as_slice().unwrap();
                assert_close(&format!("{rt} {n}"), &download(&ctx, &got), want, 2e-6);
            }
        }
        // By hand: a quarter turn about z, then a shift.
        let turn = [
            [0.0, -1.0, 0.0, 10.0],
            [1.0, 0.0, 0.0, 20.0],
            [0.0, 0.0, 1.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let points = upload(&ctx, &[1.0, 2.0, 3.0, 1.0, 1.0, 2.0, 3.0, 0.0], &[2, 4]);
        let got = vol::pointcloud_transform(&ctx, &points, &turn).unwrap();
        let want = [8.0, 21.0, 33.0, 1.0, -2.0, 1.0, 3.0, 0.0];
        assert_eq!(download(&ctx, &got), want, "{rt}");
        assert!(vol::pointcloud_transform(&ctx, &upload(&ctx, &[0.0; 6], &[2, 3]), &turn).is_err());
    }
}

/// `estimate_normals(KDTreeSearchParamKNN(9))` of Open3D 0.20 in f64, turned
/// towards the origin. Its neighbours include the point itself.
#[test]
#[rustfmt::skip]
fn pointcloud_normals_match_open3d() {
    let want = [
        (0, [-0.364401, 0.193360, -0.910947]),
        (37, [-0.086420, 0.153090, -0.984426]),
        (74, [-0.622415, 0.149693, -0.768239]),
        (111, [0.189862, -0.098076, -0.976900]),
        (148, [-0.494290, 0.027521, -0.868861]),
        (185, [0.337720, 0.027652, -0.940840]),
        (222, [-0.097759, -0.047292, -0.994086]),
        (259, [0.388982, -0.182026, -0.903083]),
        (296, [0.054873, 0.018716, -0.998318]),
    ];
    for (rt, ctx) in runtimes() {
        let points = upload(&ctx, &saddle_cloud(300), &[300, 4]);
        let got = vol::pointcloud_normals(&ctx, &points, 9).unwrap();
        let got = download(&ctx, &got);
        for (i, [x, y, z]) in want {
            assert_close(&format!("{rt} {i}"), &got[4 * i..4 * i + 4], &[x, y, z, 0.0], 2e-5);
        }
    }
}

/// Sizes around a leaf and a level of the tree, and numbers of neighbours up to
/// more than there are points.
#[test]
fn pointcloud_normals_match_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        for (n, k) in [
            (1, 5),
            (3, 3),
            (7, 20),
            (9, 4),
            (64, 8),
            (65, 8),
            (513, 5),
            (4100, 16),
            (20_000, 33),
            (500, 2),
            (500, 0),
        ] {
            let data = random_cloud(n);
            let got = vol::pointcloud_normals(&ctx, &upload_padded(&ctx, &data, &[n, 4]), k);
            let got = download(&ctx, &got.unwrap());
            let want = cpu
                .pointcloud_normals(&cpu_tensor(&data, 1, n, 4), k)
                .unwrap();
            let want = want.as_slice().unwrap();
            assert_eq!(got.len(), want.len());
            // Where two directions are about equally flat the CPU's own f32
            // rounding decides, and towards the origin has two answers for a
            // normal across the line of sight: a few points may differ.
            let off = got.chunks(4).zip(want.chunks(4)).filter(|(g, w)| {
                assert_eq!(g[3], 0.0);
                g.iter().zip(*w).any(|(g, w)| (g - w).abs() > 2e-3)
            });
            let off = off.count();
            assert!(off * 500 <= n, "{rt} n {n} k {k}: {off} normals differ");
        }
    }
}

/// Points that are not finite do not disturb the others.
#[test]
fn pointcloud_normals_skip_points_that_are_not_finite() {
    for (rt, ctx) in runtimes() {
        let clean = random_cloud(1000);
        let mut data = clean.clone();
        for (i, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .iter()
            .enumerate()
        {
            data.extend([1.0, 1.0, 1.0, 1.0]);
            let at = data.len() - 4 + i;
            data[at] = *bad;
        }
        let run = |data: &[f32]| {
            let points = upload(&ctx, data, &[data.len() / 4, 4]);
            download(&ctx, &vol::pointcloud_normals(&ctx, &points, 12).unwrap())
        };
        let (got, want) = (run(&data), run(&clean));
        assert_eq!(got[..4000], want[..], "{rt}");
        assert_eq!(got[4000..], [0.0, 0.0, 1.0, 0.0].repeat(3), "{rt}");
        // Every point in one place has no plane: the z axis, towards the origin
        // like any normal.
        assert_eq!(run(&[2.0; 400]), [0.0, 0.0, -1.0, 0.0].repeat(100), "{rt}");
    }
}

#[test]
fn pointcloud_arguments_are_checked() {
    let (_, ctx) = runtimes().remove(0);
    let empty = proto::empty(ctx.client(), vec![0, 4], proto::f32_storage());
    let got = vol::pointcloud_normals(&ctx, &empty, 8).unwrap();
    assert_eq!(got.shape()[..], [0, 4]);
    let triples = upload(&ctx, &[0.0; 9], &[3, 3]);
    assert!(vol::pointcloud_normals(&ctx, &triples, 3).is_err());
    let many = upload(&ctx, &random_cloud(100), &[100, 4]);
    assert!(vol::pointcloud_normals(&ctx, &many, 65).is_err());
}

// ============================================================================
// Voxel-grid downsampling
// ============================================================================

/// `cv_pointcloud::filters::voxel_downsample`, which cv-hal cannot depend on:
/// the voxel is `floor(p * (1 / size))` in `f64`.
fn cpu_voxel_downsample(points: &[f32], size: f32) -> Vec<f32> {
    let inverse = 1.0 / size as f64;
    let mut voxels = std::collections::BTreeMap::<[i64; 3], (usize, [f64; 3])>::new();
    for p in points.chunks(3).filter(|p| p.iter().all(|v| v.is_finite())) {
        let key = std::array::from_fn(|a| (p[a] as f64 * inverse).floor() as i64);
        let (count, sum) = voxels.entry(key).or_default();
        *count += 1;
        (0..3).for_each(|a| sum[a] += p[a] as f64);
    }
    let mean = |(n, sum): &(usize, [f64; 3])| sum.map(|s| (s / *n as f64) as f32);
    voxels.values().flat_map(mean).collect()
}

fn triples(homogeneous: &[f32]) -> Vec<f32> {
    let xyz = |p: &[f32]| [p[0], p[1], p[2]];
    homogeneous.chunks(4).flat_map(xyz).collect()
}

/// Every third voxel of `t.geometry.PointCloud.voxel_down_sample(0.7)` of
/// Open3D 0.20, sorted by voxel. The tensor version has its grid at the origin.
#[test]
fn voxel_downsample_matches_open3d() {
    let want = [
        [-0.885589, -0.846818, 3.127137],
        [-0.815181, 0.838188, 3.371093],
        [-0.334349, -0.328355, 3.064850],
        [0.366337, -0.877784, 3.159947],
        [0.322163, 0.886482, 3.029433],
        [0.858746, 0.311327, 3.202641],
    ];
    for (rt, ctx) in runtimes() {
        let points = upload(&ctx, &triples(&saddle_cloud(300)), &[300, 3]);
        let got = vol::voxel_downsample(&ctx, &points, 0.7).unwrap();
        assert_eq!(got.shape()[..], [17, 3], "{rt}");
        let got = download(&ctx, &got);
        for (got, want) in got.chunks(9).zip(&want) {
            assert_close(rt, &got[..3], want, 1.5e-6);
        }
    }
}

#[test]
fn voxel_downsample_matches_the_f64_reference() {
    for (rt, ctx) in runtimes() {
        let check = |label: &str, data: &[f32], size: f32, tol: f32| {
            let points = upload_padded(&ctx, data, &[data.len() / 3, 3]);
            let got = vol::voxel_downsample(&ctx, &points, size).unwrap();
            let want = cpu_voxel_downsample(data, size);
            assert_eq!(got.shape()[..], [want.len() / 3, 3], "{rt} {label}");
            let label = format!("{rt} {label}");
            assert_close(&label, &download(&ctx, &got), &want, tol);
        };
        for n in [1, 2, 64, 1023, 1025, 20_000] {
            let data = triples(&random_cloud(n));
            check(&format!("{n} points"), &data, 0.05, 1e-6);
        }
        // On the sides of the voxels and the next f32 below and above, on each
        // axis, where an f32 quotient picks the wrong voxel for many. The next
        // axis differs within its voxel, so that a stray point moves the mean.
        for size in [0.1f32, 0.3, 0.7, 1.0 / 3.0, 0.0123] {
            for axis in 0..3 {
                let mut data = vec![0.0; 3 * 1800];
                for (i, p) in data.chunks_mut(3).enumerate() {
                    let side = (i as i32 / 3 - 300) as f32 * size;
                    p[axis] = [side.next_down(), side, side.next_up()][i % 3];
                    p[(axis + 1) % 3] = size * [0.1, 0.4, 0.9][i % 3];
                }
                check(&format!("sides of {size}"), &data, size, 1e-5);
            }
        }
        // An extent whose three cells need more than 32 bits, points in no
        // voxel, subnormals and zeros of both signs.
        let mut data = triples(&random_cloud(3000));
        data.extend([
            1.0e6,
            -1.0e6,
            3.0,
            f32::NAN,
            0.0,
            0.0,
            1.0,
            f32::INFINITY,
            0.0,
        ]);
        data.extend([1.0e-40, -1.0e-40, 0.0, -0.0, 1.0e-45, -1.0e-45]);
        check("wide", &data, 0.01, 1e-6);
        // One voxel with more points than a launch sums, and a lone one.
        let mut data: Vec<f32> = triples(&random_cloud(5000));
        data.iter_mut().for_each(|v| *v = *v * 0.1 + 1.0);
        data.extend([-3.0; 3]);
        check("dense", &data, 2.0, 1e-6);
        assert_eq!(cpu_voxel_downsample(&data, 2.0).len(), 6);
    }
}

#[test]
fn voxel_downsample_checks_its_arguments() {
    let (_, ctx) = runtimes().remove(0);
    let run = |data: &[f32], size: f32| {
        let points = upload(&ctx, data, &[data.len() / 3, 3]);
        vol::voxel_downsample(&ctx, &points, size).map(|t| t.shape().to_vec())
    };
    for size in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(run(&[1.0; 6], size).unwrap(), [0, 3], "{size}");
    }
    assert_eq!(run(&[f32::NAN; 6], 1.0).unwrap(), [0, 3]);
    assert!(run(&[1.0e10, 0.0, 0.0], 1.0).is_err());
    let empty = proto::empty(ctx.client(), vec![0, 3], proto::f32_storage());
    let got = vol::voxel_downsample(&ctx, &empty, 1.0).unwrap();
    assert_eq!(got.shape()[..], [0, 3]);
    assert!(vol::voxel_downsample(&ctx, &upload(&ctx, &[0.0; 8], &[2, 4]), 1.0).is_err());
}

// ============================================================================
// Sparse matrix times vector, triangulation
// ============================================================================

#[test]
fn spmv_matches_the_dense_product_and_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        // [[1, 0, 2], [0, 0, 0], [0, 3 + 4, 0], [5, 0, -1]]
        let (rows, cols) = ([0, 2, 2, 4, 6], [0, 2, 1, 1, 2, 0]);
        let values = [1.0, 2.0, 3.0, 4.0, -1.0, 5.0];
        let x = upload(&ctx, &[2.0, 10.0, 0.5], &[3]);
        let y = vol::spmv(&ctx, &rows, &cols, &values, &x).unwrap();
        assert_eq!(download(&ctx, &y), [3.0, 0.0, 70.0, 9.5], "{rt}");

        // Rows of 0 to 9 entries, one longer than two launches sum.
        let random = random_u32(60_000);
        let (mut row_ptr, mut columns) = (vec![0], Vec::new());
        for row in 0..2000 {
            let len = if row == 700 { 9000 } else { random[row] % 10 };
            for _ in 0..len {
                columns.push(random[2000 + columns.len()] % 777);
            }
            row_ptr.push(columns.len() as u32);
        }
        let values: Vec<f32> = (0..columns.len())
            .map(|i| random[i] as f32 / u32::MAX as f32 - 0.5)
            .collect();
        let x: Vec<f32> = (0..777).map(|i| (i as f32 * 0.7).sin()).collect();
        let want = cpu
            .spmv(&row_ptr, &columns, &values, &cpu_tensor(&x, 1, 777, 1))
            .unwrap();
        for x in [upload(&ctx, &x, &[777]), upload_padded(&ctx, &x, &[21, 37])] {
            let y = vol::spmv(&ctx, &row_ptr, &columns, &values, &x).unwrap();
            assert_eq!(y.shape()[..], [2000]);
            // The long row sums 9000 terms of either sign.
            assert_close(rt, &download(&ctx, &y), want.as_slice().unwrap(), 2e-5);
        }
    }
}

#[test]
fn spmv_checks_its_arguments() {
    let (_, ctx) = runtimes().remove(0);
    let x = upload(&ctx, &[1.0, 2.0], &[2]);
    let run = |rows: &[u32], cols: &[u32], values: &[f32]| {
        vol::spmv(&ctx, rows, cols, values, &x).map(|y| download(&ctx, &y))
    };
    assert!(run(&[0], &[], &[]).unwrap().is_empty());
    assert_eq!(run(&[0, 0, 0], &[], &[]).unwrap(), [0.0, 0.0]);
    assert!(run(&[], &[], &[]).is_err());
    assert!(run(&[0, 1], &[0], &[]).is_err());
    assert!(run(&[1, 1], &[0], &[1.0]).is_err());
    assert!(run(&[0, 2], &[0], &[1.0]).is_err());
    assert!(run(&[0, 2, 1, 2], &[0, 1], &[1.0; 2]).is_err());
    assert!(run(&[0, 1], &[2], &[1.0]).is_err());
}

/// Two cameras 0.35 apart, turned towards each other a little.
const LEFT: [[f32; 4]; 3] = [
    [720.0, 0.0, 316.5, 0.0],
    [0.0, 715.0, 243.25, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];
const RIGHT: [[f32; 4]; 3] = [
    [750.157_35, -16.548_677, 235.716_6, -239.34],
    [47.387_18, 718.989, 226.284_87, 24.030_001],
    [0.110_054_165, 0.018_307_205, 0.993_756_95, 0.04],
];

/// `cv2.triangulatePoints` of OpenCV 5.1 in f64. The points are up to 0.4
/// pixels off, so that the rays do not meet and the answer depends on what is
/// minimised.
#[test]
fn triangulate_points_matches_opencv() {
    let left = [
        -43.8, -42.75, 248.79, 76.55, 402.92, 139.04, 190.86, 177.92, 304.81, 203.96, 387.29,
        223.14,
    ];
    let right = [
        -265.3, -76.47, 87.02, 62.73, 261.02, 131.29, 56.68, 160.48, 182.05, 190.66, 269.96, 211.79,
    ];
    let want = [
        -1.003_227_1,
        -0.801_573_7,
        2.004_948_4,
        -0.272_549_6,
        -0.675_964_2,
        2.897_54,
        0.454_143_9,
        -0.552_334,
        3.784_417,
        -0.823_583_3,
        -0.431_007_34,
        4.719_839,
        -0.090_917_92,
        -0.307_707_14,
        5.599_773_4,
        0.632_838_9,
        -0.183_283_9,
        6.438_670_6,
    ];
    for (rt, ctx) in runtimes() {
        let (l, r) = (upload(&ctx, &left, &[6, 2]), upload(&ctx, &right, &[6, 2]));
        let got = vol::triangulate_points(&ctx, &LEFT, &RIGHT, &l, &r).unwrap();
        assert_eq!(got.shape()[..], [6, 3]);
        assert_close(rt, &download(&ctx, &got), &want, 1e-5);
    }
}

#[test]
fn triangulate_points_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    let project = |m: &[[f32; 4]; 3], p: &[f32]| {
        let at = |r: usize| -> f64 { (0..4).map(|c| m[r][c] as f64 * p[c] as f64).sum() };
        [(at(0) / at(2)) as f32, (at(1) / at(2)) as f32]
    };
    for (rt, ctx) in runtimes() {
        for n in [1, 65, 3000] {
            let cloud = random_cloud(n);
            let left: Vec<f32> = cloud.chunks(4).flat_map(|p| project(&LEFT, p)).collect();
            let right: Vec<f32> = cloud.chunks(4).flat_map(|p| project(&RIGHT, p)).collect();
            let want: CpuTensor<f32> = cpu
                .triangulate_points(
                    &LEFT,
                    &RIGHT,
                    &cpu_tensor(&left, 1, n, 2),
                    &cpu_tensor(&right, 1, n, 2),
                )
                .unwrap();
            let l = upload_padded(&ctx, &left, &[n, 2]);
            let r = upload(&ctx, &right, &[n, 2]);
            let got = vol::triangulate_points(&ctx, &LEFT, &RIGHT, &l, &r).unwrap();
            let got = download(&ctx, &got);
            assert_close(&format!("{rt} {n}"), &got, want.as_slice().unwrap(), 5e-5);
            assert_close(&format!("{rt} {n} scene"), &got, &triples(&cloud), 1e-4);
        }

        // Parallel rays of two cameras side by side meet at infinity: straight
        // ahead, or nearly so.
        let unit = |shift: f32| {
            let mut m = [
                [1.0, 0.0, 0.0, shift],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ];
            m[0][3] = shift;
            m
        };
        let points = upload(&ctx, &[0.0, 0.0, f32::NAN, 0.0], &[2, 2]);
        let got = vol::triangulate_points(&ctx, &unit(0.0), &unit(-1.0), &points, &points);
        let got = download(&ctx, &got.unwrap());
        assert!(got[2].abs() >= 1.0, "{rt} {got:?}");
        assert!(got[0].abs() <= 1e-6 * got[2].abs(), "{rt} {got:?}");
        assert!(got[3..].iter().all(|v| v.is_nan()), "{rt} {got:?}");
    }
}

#[test]
fn triangulate_points_checks_its_arguments() {
    let (_, ctx) = runtimes().remove(0);
    let points = |n: usize, c: usize| proto::empty(ctx.client(), vec![n, c], proto::f32_storage());
    let run = |l, r| vol::triangulate_points(&ctx, &LEFT, &RIGHT, &l, &r);
    assert!(run(points(0, 2), points(0, 2)).is_err());
    assert!(run(points(3, 2), points(4, 2)).is_err());
    assert!(run(points(3, 3), points(3, 3)).is_err());
}

// ============================================================================
// Background subtraction
// ============================================================================

fn mog2_params(w: usize, h: usize, mixtures: u32, adaptive: bool) -> Mog2Params<f32> {
    Mog2Params {
        width: w as u32,
        height: h as u32,
        n_mixtures: mixtures,
        alpha: 0.1,
        var_threshold: 16.0,
        background_ratio: 0.6,
        var_init: 15.0,
        var_min: 4.0,
        var_max: 75.0,
        adaptive_k: adaptive as u32,
        max_components: mixtures,
        _padding: [0],
    }
}

/// One update worked out by hand for three pixels: one that fits the first
/// mixture, one that fits none, and one that fits the second, which the first
/// already outweighs as background.
#[test]
fn mog2_update_by_hand() {
    let start = [0.7, 100.0, 20.0, 0.3, 50.0, 10.0].repeat(3);
    let want = [
        0.73, 100.571_43, 19.428_572, 0.27, 50.0, 10.0, //
        0.875, 100.0, 20.0, 0.125, 200.0, 15.0, //
        0.63, 100.0, 20.0, 0.37, 51.0, 9.666_667,
    ];
    for (rt, ctx) in runtimes() {
        let frame = upload(&ctx, &[104.0, 200.0, 53.0], &[1, 3]);
        let mut model = upload(&ctx, &start, &[1, 3, 6]);
        let mut mask = upload_u32(&ctx, &[7; 3], &[1, 3]);
        let params = mog2_params(3, 1, 2, false);
        vol::mog2_update(&ctx, &frame, &mut model, &mut mask, &params).unwrap();
        assert_eq!(download_u32(&ctx, &mask), [0, 255, 255], "{rt}");
        // The third pixel's second mixture is the more certain one now.
        let mut got = download(&ctx, &model);
        got[12..].rotate_left(3);
        assert_close(rt, &got, &want, 1e-5);
    }
}

/// Thirty frames of a flickering scene with a passing object, so that mixtures
/// start, merge into the background and are dropped.
#[test]
fn mog2_update_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        for (w, h, k, adaptive) in [
            (1, 1, 1, false),
            (33, 17, 3, false),
            (40, 9, 5, true),
            (13, 5, 1, true),
        ] {
            let n = w * h;
            let stride = 3 * k as usize + adaptive as usize;
            let params = mog2_params(w, h, k, adaptive);
            let mut cpu_model = cpu_tensor(&vec![0.0; n * stride], stride, h, w);
            let mut cpu_mask: CpuTensor<u32> =
                Tensor::from_vec(vec![0; n], TensorShape::new(1, h, w)).unwrap();
            let mut model = upload(&ctx, &vec![0.0; n * stride], &[h, w, stride]);
            let mut mask = upload_u32(&ctx, &vec![0; n], &[h, w]);
            let noise = random_u32(30 * n);
            let mut seen = [false; 2];
            for t in 0..30 {
                let pixel = |i: usize| {
                    let flicker = (noise[t * n + i] % 9) as f32;
                    let state = noise[t * n + i] >> 28;
                    let object = (i + 100 * n - t * 3) % n < n / 5;
                    let level = if state < 5 {
                        90.0
                    } else {
                        40.0 + (i % 7) as f32
                    };
                    if object {
                        200.0 + flicker
                    } else {
                        level + flicker
                    }
                };
                let mut frame: Vec<f32> = (0..n).map(pixel).collect();
                if n > 1 && t == 12 {
                    frame[1] = f32::NAN;
                }
                let gpu_frame = upload_padded(&ctx, &frame, &[h, w]);
                vol::mog2_update(&ctx, &gpu_frame, &mut model, &mut mask, &params).unwrap();
                cpu.mog2_update(
                    &cpu_tensor(&frame, 1, h, w),
                    &mut cpu_model,
                    &mut cpu_mask,
                    &params,
                )
                .unwrap();
                let label = format!("{rt} {w}x{h} k {k} adaptive {adaptive} frame {t}");
                let want = cpu_mask.as_slice().unwrap();
                assert_eq!(download_u32(&ctx, &mask), want, "{label}");
                want.iter().for_each(|&v| seen[(v > 0) as usize] = true);
                let want = cpu_model.as_slice().unwrap();
                assert_close(&label, &download(&ctx, &model), want, 1e-3);
            }
            assert!(n == 1 || seen == [true; 2], "one class only");
        }
    }
}

#[test]
fn mog2_update_checks_its_arguments() {
    let (_, ctx) = runtimes().remove(0);
    let frame = upload(&ctx, &[0.0; 6], &[2, 3]);
    let run = |w, h, k, adaptive, model: usize, mask: usize| {
        let mut model = upload(&ctx, &vec![0.0; model], &[model]);
        let mut mask = upload_u32(&ctx, &vec![0; mask], &[mask]);
        let params = mog2_params(w, h, k, adaptive);
        vol::mog2_update(&ctx, &frame, &mut model, &mut mask, &params)
    };
    run(3, 2, 2, false, 36, 6).unwrap();
    assert!(run(2, 3, 2, false, 36, 6).is_err());
    assert!(run(3, 2, 2, false, 35, 6).is_err());
    assert!(run(3, 2, 2, true, 36, 6).is_err());
    assert!(run(3, 2, 2, false, 36, 5).is_err());
    assert!(run(3, 2, 0, false, 36, 6).is_err());
    assert!(run(3, 2, 65, false, 6 * 195, 6).is_err());
}

// ============================================================================
// Sparse optical flow
// ============================================================================

/// A smooth texture in `0..255` with waves of 9 to 40 pixels, shifted by
/// `(dx, dy)`, blurred as a pyramid does it and shrunk by `2^level`.
fn waves(w: usize, h: usize, dx: f32, dy: f32, level: usize) -> Vec<f32> {
    let step = (1u32 << level) as f32;
    let left = |kx: f32, ky: f32| (-0.25 * (step * step - 1.0) * (kx * kx + ky * ky)).exp();
    let parts = [
        50.0 * left(0.31, 0.27),
        50.0 * left(0.16, 0.21),
        20.0 * left(0.12, 0.7),
    ];
    let value = |i: usize| {
        let x = (i % w) as f32 * step - dx;
        let y = (i / w) as f32 * step - dy;
        127.5
            + parts[0] * (x * 0.31).sin() * (y * 0.27).cos()
            + parts[1] * (x * 0.16 + y * 0.21).sin()
            + parts[2] * (y * 0.7 - x * 0.12).cos()
    };
    (0..w * h).map(value).collect()
}

fn wave_pyramid(w: usize, h: usize, dx: f32, dy: f32, levels: usize) -> Vec<CpuTensor<f32>> {
    let level = |l: usize| {
        let (w, h) = (w >> l, h >> l);
        cpu_tensor(&waves(w, h, dx, dy, l), 1, h, w)
    };
    (0..levels).map(level).collect()
}

fn upload_pyramid(ctx: &AdvancedContext, pyramid: &[CpuTensor<f32>]) -> Vec<TensorHandle> {
    let upload = |t: &CpuTensor<f32>| {
        let (h, w) = t.shape.hw();
        upload_padded(ctx, t.as_slice().unwrap(), &[h, w])
    };
    pyramid.iter().map(upload).collect()
}

fn scattered_points(n: usize, w: usize, h: usize) -> Vec<[f32; 2]> {
    let unit = |v: u32| v as f32 / u32::MAX as f32;
    let place = |v: &[u32]| [unit(v[0]) * (w - 1) as f32, unit(v[1]) * (h - 1) as f32];
    random_u32(2 * n).chunks(2).map(place).collect()
}

/// The shift is known. The tracker stops at steps of 0.01 pixels, each a little
/// short because a central difference underestimates a slope.
#[test]
fn optical_flow_lk_finds_a_known_shift() {
    for (rt, ctx) in runtimes() {
        for (levels, dx, dy, window) in [(1, 0.6, -0.35, 11), (1, 1.3, 0.8, 21), (3, 4.6, -3.1, 21)]
        {
            let prev = upload_pyramid(&ctx, &wave_pyramid(256, 192, 0.0, 0.0, levels));
            let next = upload_pyramid(&ctx, &wave_pyramid(256, 192, dx, dy, levels));
            let points: Vec<[f32; 2]> = (0..40)
                .map(|i| [60.3 + (i % 8) as f32 * 17.0, 55.8 + (i / 8) as f32 * 19.0])
                .collect();
            let got = vol::optical_flow_lk(&ctx, &prev, &next, &points, window, 30).unwrap();
            for (p, q) in points.iter().zip(&got) {
                let off = (q[0] - p[0] - dx).hypot(q[1] - p[1] - dy);
                assert!(off < 0.04, "{rt} {levels} levels: {p:?} went to {q:?}");
            }
        }
    }
}

#[test]
fn optical_flow_lk_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    for (rt, ctx) in runtimes() {
        for (levels, window, iters, tol) in [
            (3, 21, 30, 3e-3),
            (3, 15, 1, 3e-3),
            (1, 7, 10, 3e-3),
            (2, 40, 5, 3e-3),
            (1, 1, 5, 0.0),
            (1, 9, 0, 0.0),
        ] {
            let (a, b) = (
                wave_pyramid(161, 97, 0.0, 0.0, levels),
                wave_pyramid(161, 97, 1.9, -1.2, levels),
            );
            // Over the whole image, so that some windows reach beyond the border
            // at some levels, and two that are nowhere.
            let mut points = scattered_points(300, 161, 97);
            points.extend([[f32::NAN, 5.0], [-1.0e20, 1.0e20]]);
            let want = cpu.optical_flow_lk(&a, &b, &points, window, iters).unwrap();
            let (a, b) = (upload_pyramid(&ctx, &a), upload_pyramid(&ctx, &b));
            let got = vol::optical_flow_lk(&ctx, &a, &b, &points, window, iters).unwrap();
            let label = format!("{rt} levels {levels} window {window} iters {iters}");
            let lost = want.iter().filter(|p| p[0].is_nan()).count();
            assert!(lost >= 2 && (window == 1 || lost < 250), "{label} {lost}");
            assert_close(&label, got.as_flattened(), want.as_flattened(), tol);
        }
    }
}

/// Edges, faint corners and noise around the texture threshold: the CPU decides
/// in f64 which windows have texture. An edge of contrast 200 has a large and a
/// zero eigenvalue, whose f32 difference is noise above the threshold.
#[test]
fn optical_flow_lk_loses_the_windows_the_cpu_backend_loses() {
    let cpu = CpuBackend::new().unwrap();
    let (w, h) = (120usize, 90usize);
    let points: Vec<[f32; 2]> = (0..80)
        .map(|i| [12.3 + (i % 10) as f32 * 10.1, 12.7 + (i / 10) as f32 * 9.3])
        .collect();
    for (rt, ctx) in runtimes() {
        for (slope, faint) in [
            (0.0, 0.0),
            (0.3, 0.0),
            (0.7, 1e-3),
            (0.3, 3e-2),
            (0.0, 1e-2),
        ] {
            let image = |dx: f32| {
                let value = |i: usize| {
                    let (x, y) = ((i % w) as f32 - dx, (i / w) as f32);
                    let edge = 100.0 + 100.0 * ((x + slope * y) * 0.13).sin();
                    edge + faint * (x * 0.4).cos() * (y * 0.5).sin()
                };
                vec![cpu_tensor(
                    &(0..w * h).map(value).collect::<Vec<_>>(),
                    1,
                    h,
                    w,
                )]
            };
            let (a, b) = (image(0.0), image(0.4));
            let want = cpu.optical_flow_lk(&a, &b, &points, 15, 10).unwrap();
            let (a, b) = (upload_pyramid(&ctx, &a), upload_pyramid(&ctx, &b));
            let got = vol::optical_flow_lk(&ctx, &a, &b, &points, 15, 10).unwrap();
            let lost = |v: &[[f32; 2]]| v.iter().map(|p| p[0].is_nan()).collect::<Vec<_>>();
            let differ = lost(&got)
                .iter()
                .zip(lost(&want))
                .filter(|(a, b)| **a != *b)
                .count();
            assert!(
                differ <= 1,
                "{rt} slope {slope} faint {faint}: {differ} differ"
            );
        }
    }
}

#[test]
fn optical_flow_lk_checks_its_arguments() {
    let (_, ctx) = runtimes().remove(0);
    let image = |h: usize, w: usize| upload(&ctx, &vec![1.0; h * w], &[h, w]);
    let run = |a: &[TensorHandle], b: &[TensorHandle], points: &[[f32; 2]], window| {
        vol::optical_flow_lk(&ctx, a, b, points, window, 10)
    };
    let one = [[10.0, 10.0]];
    assert!(run(&[], &[], &one, 5).is_err());
    assert!(run(&[image(20, 20)], &[], &one, 5).is_err());
    assert!(run(&[image(20, 20)], &[image(20, 21)], &one, 5).is_err());
    let empty = || proto::empty(ctx.client(), vec![0, 5], proto::f32_storage());
    assert!(run(&[empty()], &[empty()], &one, 5).is_err());
    assert!(run(&[image(20, 20)], &[image(20, 20)], &one, 103).is_err());
    assert!(
        run(&[image(20, 20)], &[image(20, 20)], &[], 5)
            .unwrap()
            .is_empty()
    );
    // No texture.
    let got = run(&[image(20, 20)], &[image(20, 20)], &one, 5).unwrap();
    assert!(got[0][0].is_nan() && got[0][1].is_nan());
}

// ============================================================================
// Dense optical flow
// ============================================================================

type Flow<'a> = &'a dyn Fn(&AdvancedContext, &TensorHandle, &TensorHandle) -> TensorHandle;

/// `[levels, height, width]` of a file next to the tests, flat.
fn flow_fixture(name: &str) -> Vec<f32> {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/optical_flow")
        .join(name);
    let data: ndarray::ArrayD<f32> = ndarray_npy::read_npy(file).unwrap();
    data.iter().copied().collect()
}

/// Size of the OpenCV pair: a texture rotated by 3 degrees and scaled by 1.04.
const PAIR: [usize; 2] = [80, 96];

fn opencv_pair(ctx: &AdvancedContext) -> [TensorHandle; 2] {
    ["dense_parity_frame1.npy", "dense_parity_frame2.npy"]
        .map(|name| upload_padded(ctx, &flow_fixture(name), &PAIR))
}

/// Largest distance between two flow fields `[2, h, w]`, away from the border
/// and over the whole image.
fn flow_distance(got: &[f32], want: &[f32], [h, w]: [usize; 2], margin: usize) -> [f32; 2] {
    assert_eq!((got.len(), want.len()), (2 * h * w, 2 * h * w));
    let mut worst = [0.0f32; 2];
    for i in 0..h * w {
        let (x, y) = (i % w, i / w);
        let off = (got[i] - want[i]).hypot(got[h * w + i] - want[h * w + i]);
        let off = if off.is_nan() { f32::INFINITY } else { off };
        worst[1] = worst[1].max(off);
        if x.min(w - 1 - x).min(y).min(h - 1 - y) >= margin {
            worst[0] = worst[0].max(off);
        }
    }
    worst
}

/// The flow of [`waves`] shifted by `(dx, dy)` is known.
fn assert_finds_shift(label: &str, flow: Flow, dx: f32, dy: f32, tol: f32) {
    let size @ [h, w] = [151, 203];
    for (rt, ctx) in runtimes() {
        let prev = upload_padded(&ctx, &waves(w, h, 0.0, 0.0, 0), &size);
        let next = upload_padded(&ctx, &waves(w, h, dx, dy, 0), &size);
        let got = flow(&ctx, &prev, &next);
        assert_eq!(got.shape()[..], [2, h, w]);
        let want = [vec![dx; h * w], vec![dy; h * w]].concat();
        let [inner, _] = flow_distance(&download(&ctx, &got), &want, size, 20);
        assert!(inner < tol, "{rt} {label}: off by {inner}");
    }
}

/// `cv2.calcOpticalFlowFarneback` of OpenCV 5.1 on the pair. Its `levels` does
/// not count the frame itself.
#[test]
fn farneback_matches_opencv() {
    use FlowBlurMode::{Box, Gaussian};
    for (rt, ctx) in runtimes() {
        let [prev, next] = &opencv_pair(&ctx);
        for (mode, name) in [(Box, "box"), (Gaussian, "gauss")] {
            let got = vol::farneback(&ctx, prev, next, 3, 0.5, 15, 3, 5, 1.2, mode).unwrap();
            assert_eq!(got.shape()[..], [2, 80, 96]);
            let want = flow_fixture(&format!("dense_parity_farneback_{name}.npy"));
            let off = flow_distance(&download(&ctx, &got), &want, PAIR, 8);
            assert!(off[1] < 2e-5, "{rt} {name}: {off:?}");
        }
    }
}
/// The same function at a few pixels, for levels that are not half the size of
/// the finer one, an even window, and windows of one pixel.
#[test]
fn farneback_matches_opencv_for_other_parameters() {
    use FlowBlurMode::{Box, Gaussian};
    type Case = (f32, u32, u32, u32, u32, f32, FlowBlurMode, [[f32; 2]; 6]);
    const AT: [(usize, usize); 6] = [(0, 0), (95, 79), (12, 9), (50, 40), (83, 20), (30, 70)];
    #[rustfmt::skip]
    let cases: [Case; 4] = [
        (0.5, 2, 14, 2, 7, 1.5, Box, [
            [0.23044, -3.06543], [-0.10695, 3.53007], [0.27299, -3.06489],
            [0.10153, 0.10912], [2.47606, 1.09125], [-2.30558, 0.14488],
        ]),
        (0.8, 4, 9, 2, 5, 1.1, Gaussian, [
            [0.00080, -0.00324], [-0.11414, 0.12727], [0.31106, -3.03263],
            [0.09417, -0.04529], [2.29940, 1.20196], [-2.34858, 0.05426],
        ]),
        (0.7, 3, 33, 1, 1, 0.9, Box, [
            [0.20448, -3.11244], [-0.10757, 2.99328], [0.16593, -2.69890],
            [0.16339, -0.01174], [2.23263, 0.83685], [-2.01604, -0.00160],
        ]),
        (0.5, 1, 1, 1, 3, 0.9, Gaussian, [
            [0.0, -0.00006], [-0.00037, -0.00032], [0.11374, -4.09494],
            [0.02688, -0.03384], [3.70501, 1.32261], [-1.58255, 5.59273],
        ]),
    ];
    for (rt, ctx) in runtimes() {
        let [prev, next] = &opencv_pair(&ctx);
        for (scale, levels, window, iters, poly_n, sigma, mode, want) in cases {
            let got = vol::farneback(
                &ctx, prev, next, levels, scale, window, iters, poly_n, sigma, mode,
            );
            let got = download(&ctx, &got.unwrap());
            let at = |(x, y): (usize, usize)| [got[y * 96 + x], got[(80 + y) * 96 + x]];
            let got: Vec<[f32; 2]> = AT.into_iter().map(at).collect();
            let label = format!("{rt} scale {scale} window {window}");
            assert_close(&label, got.as_flattened(), want.as_flattened(), 3e-5);
        }
    }
}

/// OpenCV is off by 0.0229 with a box and by 0.1401 with a Gaussian window.
#[test]
fn farneback_finds_a_known_shift() {
    for (mode, tol) in [(FlowBlurMode::Box, 0.023), (FlowBlurMode::Gaussian, 0.141)] {
        let flow = |ctx: &AdvancedContext, prev: &TensorHandle, next: &TensorHandle| {
            vol::farneback(ctx, prev, next, 1, 0.5, 15, 3, 5, 1.2, mode).unwrap()
        };
        assert_finds_shift(&format!("{mode:?}"), &flow, 0.6, -0.35, tol);
    }
}

/// OpenCV 5.1 for frames smaller than the windows, in the middle and in the
/// last corner. There is no flow along a side of one pixel.
#[test]
fn farneback_matches_opencv_at_any_size() {
    let zero = [0.0; 2];
    #[rustfmt::skip]
    let cases = [
        ([1, 1], FlowBlurMode::Box, zero, zero),
        ([1, 9], FlowBlurMode::Box, zero, zero),
        ([9, 1], FlowBlurMode::Gaussian, zero, zero),
        ([2, 2], FlowBlurMode::Box, zero, zero),
        ([3, 65], FlowBlurMode::Box, [0.00827062, -0.00253886], [0.000107656, 0.000540341]),
        ([3, 65], FlowBlurMode::Gaussian, [-0.000418223, 0.00343594], zero),
        ([67, 33], FlowBlurMode::Box, [0.595284, -0.355841], [0.533637, -0.322725]),
        ([67, 33], FlowBlurMode::Gaussian, [0.630567, -0.350819], [0.0573595, -0.077822]),
    ];
    for (rt, ctx) in runtimes() {
        for (size @ [h, w], mode, middle, corner) in cases {
            let prev = upload_padded(&ctx, &waves(w, h, 0.0, 0.0, 0), &size);
            let next = upload_padded(&ctx, &waves(w, h, 0.6, -0.35, 0), &size);
            let got = vol::farneback(&ctx, &prev, &next, 3, 0.5, 15, 2, 5, 1.2, mode);
            let got = download(&ctx, &got.unwrap());
            let at = |i: usize| [got[i], got[h * w + i]];
            let label = format!("{rt} {size:?} {mode:?}");
            assert_close(&label, &at(h / 2 * w + w / 2), &middle, 2e-5);
            assert_close(&label, &at(h * w - 1), &corner, 2e-5);
        }
    }
}

/// Scales, warps, outer and inner iterations and median of a TV-L1 flow.
fn tvl1_config([scales, warps, outer, inner, median]: [u32; 5]) -> Tvl1Config {
    Tvl1Config {
        num_scales: scales,
        num_warps: warps,
        num_outer_iters: outer,
        num_inner_iters: inner,
        median_filtering: median,
        ..Tvl1Config::default()
    }
}

/// `cv2.optflow.DualTVL1OpticalFlow` of OpenCV 5.1 on the pair, with
/// `epsilon = 0` so that it runs all iterations. From `tvl1_points.py`.
#[test]
fn tvl1_matches_opencv() {
    const AT: [(usize, usize); 6] = [(0, 0), (95, 79), (12, 9), (50, 40), (83, 20), (30, 70)];
    #[rustfmt::skip]
    let cases: [([u32; 5], f32, [[f32; 2]; 6]); 4] = [
        ([1, 1, 3, 7, 5], 2e-6, [
            [-0.211077, -0.277372], [-0.058086, 0.006627], [0.598605, -1.058367],
            [0.073302, 0.106353], [1.385226, 0.645529], [-0.989107, -0.121783],
        ]),
        ([1, 1, 2, 11, 3], 2e-6, [
            [-0.230687, -0.281345], [-0.028548, -0.186357], [0.624397, -1.037906],
            [0.073346, 0.106721], [1.396768, 0.652163], [-1.050357, -0.099009],
        ]),
        ([2, 1, 10, 30, 5], 2e-5, [
            [0.104050, -2.669784], [0.031699, 1.197980], [0.209851, -2.680022],
            [0.059501, 0.075073], [2.363943, 1.110872], [-2.373083, 0.131781],
        ]),
        // OpenCV's own flow moves by up to 6e-3 if the frames do by 2e-5 (of 255).
        ([5, 1, 10, 30, 5], 1e-3, [
            [0.281641, -3.309781], [-0.271679, 3.406563], [0.263062, -3.070809],
            [0.066402, 0.090126], [2.393139, 1.071840], [-2.281561, 0.104973],
        ]),
    ];
    for (rt, ctx) in runtimes() {
        let [prev, next] = &opencv_pair(&ctx);
        for (config, tol, want) in cases {
            let got = vol::tvl1_optical_flow(&ctx, prev, next, tvl1_config(config)).unwrap();
            assert_eq!(got.shape()[..], [2, 80, 96]);
            let got = download(&ctx, &got);
            let at = |(x, y): (usize, usize)| [got[y * 96 + x], got[(80 + y) * 96 + x]];
            let got: Vec<[f32; 2]> = AT.into_iter().map(at).collect();
            let label = format!("{rt} {config:?}");
            assert_close(&label, got.as_flattened(), want.as_flattened(), tol);
        }
    }
}

/// The same with the default parameters, on the whole frame.
///
/// Where the flow leaves the frame there is no data, and along the edges of
/// such areas 7500 iterations multiply rounding errors. OpenCV's own flow moves
/// by 0.00085 on average, 0.008 away from the border and 0.08 at it if noise of
/// 2e-5 (of 255) is added to the frames, and by 0.0019, 0.026 and 0.75 for a
/// noise of 1e-3.
#[test]
fn tvl1_matches_opencv_with_default_parameters() {
    let want = flow_fixture("dense_parity_tvl1.npy");
    for (rt, ctx) in runtimes() {
        let [prev, next] = &opencv_pair(&ctx);
        let got = vol::tvl1_optical_flow(&ctx, prev, next, Tvl1Config::default()).unwrap();
        let got = download(&ctx, &got);
        let [inner, _] = flow_distance(&got, &want, PAIR, 8);
        let area = PAIR[0] * PAIR[1];
        let off = |i: usize| (got[i] - want[i]).hypot(got[area + i] - want[area + i]);
        let mean = (0..area).map(off).sum::<f32>() / area as f32;
        assert!(mean < 3e-3, "{rt}: off by {mean} on average");
        assert!(inner < 0.1, "{rt}: off by {inner}");
    }
}

/// OpenCV is off by 0.0664 there.
#[test]
fn tvl1_finds_a_known_shift() {
    let flow = |ctx: &AdvancedContext, prev: &TensorHandle, next: &TensorHandle| {
        vol::tvl1_optical_flow(ctx, prev, next, Tvl1Config::default()).unwrap()
    };
    assert_finds_shift("tvl1", &flow, 0.6, -0.35, 0.067);
}

/// OpenCV 5.1 for small frames, in the middle and in the last corner, from
/// `tvl1_points.py`. It reads past a frame with a side of one pixel. There is
/// no flow along that side.
#[test]
fn tvl1_matches_opencv_at_any_size() {
    let config = tvl1_config([2, 1, 2, 11, 5]);
    let cases = [
        ([2, 2], [1.046370, 0.129361], [1.046370, 0.129361]),
        ([3, 65], [0.603966, -0.436842], [0.455236, -0.580137]),
        ([67, 33], [0.640009, -0.311836], [0.434046, -0.519303]),
    ];
    for (rt, ctx) in runtimes() {
        let run = |[h, w]: [usize; 2], dx, dy| {
            let frame = |dx, dy| -> Vec<f32> {
                let frame = waves(w, h, dx, dy, 0);
                frame.into_iter().map(f32::round).collect()
            };
            let [prev, next] =
                [frame(0.0, 0.0), frame(dx, dy)].map(|f| upload_padded(&ctx, &f, &[h, w]));
            let got = vol::tvl1_optical_flow(&ctx, &prev, &next, config).unwrap();
            assert_eq!(got.shape()[..], [2, h, w]);
            download(&ctx, &got)
        };
        for (size @ [h, w], middle, corner) in cases {
            let got = run(size, 0.6, -0.35);
            let at = |i: usize| [got[i], got[h * w + i]];
            let label = format!("{rt} {size:?}");
            assert_close(&label, &at(h / 2 * w + w / 2), &middle, 2e-5);
            assert_close(&label, &at(h * w - 1), &corner, 2e-5);
        }
        for size @ [h, w] in [[1, 1], [1, 9], [9, 1], [1, 40], [40, 1]] {
            let got = run(size, 0.6, -0.35);
            let (u, v) = got.split_at(h * w);
            assert!(got.iter().all(|v| v.is_finite()), "{rt} {size:?}: {got:?}");
            assert!(w > 1 || u.iter().all(|&u| u == 0.0), "{rt} {size:?}: {u:?}");
            assert!(h > 1 || v.iter().all(|&v| v == 0.0), "{rt} {size:?}: {v:?}");
        }
        // Without a difference there is no flow.
        assert!(run([67, 33], 0.0, 0.0).iter().all(|&v| v == 0.0), "{rt}");
    }
}

/// NaN spreads as far as the pixels around it are used, and no further.
#[test]
fn farneback_keeps_nan_in_its_neighbourhood() {
    let (h, w) = (60, 90);
    let next = waves(w, h, 0.6, -0.35, 0);
    let mut prev = waves(w, h, 0.0, 0.0, 0);
    let flow = |ctx: &AdvancedContext, prev: &[f32]| {
        let [prev, next] = [prev, &next].map(|f| upload(ctx, f, &[h, w]));
        let got = vol::farneback(ctx, &prev, &next, 1, 0.5, 7, 1, 3, 1.1, FlowBlurMode::Box);
        download(ctx, &got.unwrap())
    };
    for (rt, ctx) in runtimes() {
        let clean = flow(&ctx, &prev);
        prev[20 * w + 30] = f32::NAN;
        let got = flow(&ctx, &prev);
        prev[20 * w + 30] = 0.0;
        for (i, (got, clean)) in got.iter().zip(&clean).enumerate() {
            let (x, y) = (i % w, i / w % h);
            // Blur 1, fit 3 and window 3 pixels to each side.
            let near = x.abs_diff(30) <= 7 && y.abs_diff(20) <= 7;
            assert_eq!(got.is_nan(), near, "{rt} at {x}, {y}");
            assert!(near || got == clean, "{rt} at {x}, {y}: {got} vs {clean}");
        }
        prev = waves(w, h, 0.0, 0.0, 0);
    }
}

/// An iteration takes NaN one pixel further: along the axes, and diagonally up
/// or down, because the flow looks left and above and the dual variables right
/// and below.
#[test]
fn tvl1_keeps_nan_in_its_neighbourhood() {
    let (h, w) = (60, 90);
    let next = waves(w, h, 0.6, -0.35, 0);
    for (rt, ctx) in runtimes() {
        let flow = |prev: &[f32]| {
            let [prev, next] = [prev, &next].map(|f| upload(&ctx, f, &[h, w]));
            let config = tvl1_config([1, 1, 1, 7, 0]);
            download(
                &ctx,
                &vol::tvl1_optical_flow(&ctx, &prev, &next, config).unwrap(),
            )
        };
        let mut prev = waves(w, h, 0.0, 0.0, 0);
        let clean = flow(&prev);
        prev[20 * w + 30] = f32::NAN;
        let got = flow(&prev);
        for (i, (got, clean)) in got.iter().zip(&clean).enumerate() {
            let (x, y) = (i % w, i / w % h);
            let (dx, dy) = (x as i32 - 30, y as i32 - 20);
            let near = dx.abs().max(dy.abs()).max((dx + dy).abs()) <= 6;
            assert_eq!(got.is_nan(), near, "{rt} at {x}, {y}");
            assert!(near || got == clean, "{rt} at {x}, {y}: {got} vs {clean}");
        }
    }
}

#[test]
fn dense_flow_rejects_bad_arguments() {
    let (ctx, wide, tall) = {
        let ctx = runtimes().remove(0).1;
        let [wide, tall] = [[48, 64], [64, 48]].map(|s| upload(&ctx, &[0.0; 64 * 48], &s));
        (ctx, wide, tall)
    };
    let empty = upload(&ctx, &[], &[0, 4]);
    let planes = upload(&ctx, &[0.0; 64 * 48], &[1, 48, 64]);
    let run = |a: &TensorHandle, b: &TensorHandle, levels, scale, window, iters, poly_n, sigma| {
        let mode = FlowBlurMode::Box;
        vol::farneback(
            &ctx, a, b, levels, scale, window, iters, poly_n, sigma, mode,
        )
    };
    assert!(run(&wide, &wide, 1, 0.5, 15, 1, 5, 1.2).is_ok());
    assert!(run(&wide, &tall, 1, 0.5, 15, 1, 5, 1.2).is_err());
    assert!(run(&empty, &empty, 1, 0.5, 15, 1, 5, 1.2).is_err());
    assert!(run(&planes, &planes, 1, 0.5, 15, 1, 5, 1.2).is_err());
    assert!(run(&wide, &wide, 0, 0.5, 15, 1, 5, 1.2).is_err());
    for scale in [0.0, 1.0, f32::NAN] {
        assert!(run(&wide, &wide, 1, scale, 15, 1, 5, 1.2).is_err());
    }
    assert!(run(&wide, &wide, 1, 0.5, 0, 1, 5, 1.2).is_err());
    assert!(run(&wide, &wide, 1, 0.5, 514, 1, 5, 1.2).is_err());
    assert!(run(&wide, &wide, 1, 0.5, 15, 0, 5, 1.2).is_err());
    assert!(run(&wide, &wide, 1, 0.5, 15, 1, 0, 1.2).is_err());
    assert!(run(&wide, &wide, 1, 0.5, 15, 1, 65, 1.2).is_err());
    // The last leaves no weight on any pixel but the middle one.
    for sigma in [0.0, -1.0, f32::NAN, f32::INFINITY, 0.05] {
        assert!(run(&wide, &wide, 1, 0.5, 15, 1, 5, sigma).is_err());
    }
}

#[test]
fn tvl1_rejects_bad_arguments() {
    let ctx = runtimes().remove(0).1;
    let [wide, tall] = [[24, 32], [32, 24]].map(|s| upload(&ctx, &[0.0; 24 * 32], &s));
    let empty = upload(&ctx, &[], &[0, 4]);
    let planes = upload(&ctx, &[0.0; 24 * 32], &[1, 24, 32]);
    let good = tvl1_config([1; 5]);
    let run = |a, b, config| vol::tvl1_optical_flow(&ctx, a, b, config).is_ok();
    assert!(run(&wide, &wide, good));
    assert!(!run(&wide, &tall, good));
    assert!(!run(&empty, &empty, good));
    assert!(!run(&planes, &planes, good));
    for i in 0..4 {
        let mut counts = [1; 5];
        counts[i] = 0;
        assert!(!run(&wide, &wide, tvl1_config(counts)), "{counts:?}");
    }
    for (median, valid) in [(0, true), (2, false), (3, true), (5, true), (7, false)] {
        let config = tvl1_config([1, 1, 1, 1, median]);
        assert_eq!(run(&wide, &wide, config), valid, "median {median}");
    }
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        for config in [
            Tvl1Config { tau: bad, ..good },
            Tvl1Config {
                lambda: bad,
                ..good
            },
            Tvl1Config { theta: bad, ..good },
            Tvl1Config {
                scale_step: bad,
                ..good
            },
        ] {
            assert!(!run(&wide, &wide, config), "{config:?}");
        }
    }
    let config = Tvl1Config {
        scale_step: 1.0,
        ..good
    };
    assert!(!run(&wide, &wide, config));
}

/// A 256^3 volume and a VGA camera, the setting of KinectFusion.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_tsdf() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    let (n, w, h) = (256usize, 640usize, 480usize);
    let voxel = 2.0 / n as f32;
    let trunc = 4.0 * voxel;
    let data = sphere_volume(n, [1.0; 3], 0.6, voxel, trunc);
    let depth: Vec<f32> = (0..w * h)
        .map(|i| 1.6 + 0.3 * ((i % w) as f32 / 90.0).sin())
        .collect();
    let mut pose = IDENTITY;
    pose[0][3] = -1.0;
    pose[1][3] = -1.0;
    pose[2][3] = 0.8;
    let k = [525.0, 525.0, 319.5, 239.5];
    let size = (w as u32, h as u32);
    let range = (0.1, 4.0);

    let mut wgsl_volume = cpu_tensor(&data, 2 * n, n, n).to_gpu_ctx(wgsl).unwrap();
    let wgsl_depth = cpu_tensor(&depth, 1, h, w).to_gpu_ctx(wgsl).unwrap();
    let mut volumes: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| upload(ctx, &data, &[2 * n, n, n]))
        .collect();

    let mut contenders: Vec<Contender> = Vec::new();
    for ((rt, ctx), volume) in runtimes.iter().zip(&volumes) {
        let run = move |calls| {
            for _ in 0..calls {
                let out = vol::tsdf_raycast(ctx, volume, &pose, &k, size, range, voxel);
                black_box(out.unwrap());
            }
            wait(ctx);
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    contenders.push((
        "WGSL".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                let out = wgsl.tsdf_raycast(&wgsl_volume, &pose, &k, size, range, voxel, trunc);
                black_box(out.unwrap());
            }
            wait_wgsl(wgsl);
        }),
    ));
    race("tsdf_raycast 640x480 of 256^3", 40, &mut contenders);
    drop(contenders);

    let mut contenders: Vec<Contender> = Vec::new();
    for ((rt, ctx), volume) in runtimes.iter().zip(&mut volumes) {
        let depth = upload(ctx, &depth, &[h, w]);
        let run = move |calls| {
            for _ in 0..calls {
                vol::tsdf_integrate(ctx, &depth, &pose, &k, volume, voxel, trunc).unwrap();
            }
            wait(ctx);
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    contenders.push((
        "WGSL".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                wgsl.tsdf_integrate(&wgsl_depth, &pose, &k, &mut wgsl_volume, voxel, trunc)
                    .unwrap();
            }
            wait_wgsl(wgsl);
        }),
    ));
    race("tsdf_integrate 640x480 into 256^3", 40, &mut contenders);
}

/// A sphere of about 100,000 triangles in a 256^3 volume.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_mesh() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    let n = 256usize;
    let voxel = 2.0 / n as f32;
    let data = sphere_volume(n, [1.0; 3], 0.4, voxel, 4.0 * voxel);
    let wgsl_volume = cpu_tensor(&data, 2 * n, n, n).to_gpu_ctx(wgsl).unwrap();
    let volumes: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| upload(ctx, &data, &[2 * n, n, n]))
        .collect();
    let mut contenders: Vec<Contender> = Vec::new();
    for ((rt, ctx), volume) in runtimes.iter().zip(&volumes) {
        let run = move |calls| {
            for _ in 0..calls {
                let mesh = vol::tsdf_extract_mesh(ctx, volume, voxel, 0.0, 1_000_000).unwrap();
                black_box(mesh.len());
            }
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    // The trait method, which appends through an atomic counter, and the
    // two-pass version.
    contenders.push((
        "WGSL".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                let mesh = wgsl.tsdf_extract_mesh(&wgsl_volume, voxel, 0.0, 1_000_000);
                black_box(mesh.unwrap().len());
            }
        }),
    ));
    contenders.push((
        "WGSL two-pass".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                let mesh = extract_mesh_v2(wgsl, &wgsl_volume, voxel, 0.0).unwrap();
                black_box(mesh.len());
            }
        }),
    ));
    println!(
        "{} triangles",
        extract_mesh_v2(wgsl, &wgsl_volume, voxel, 0.0)
            .unwrap()
            .len()
            / 3
    );
    race("tsdf_extract_mesh of 256^3", 20, &mut contenders);
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_sort() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    for n in [100_000, 1_000_000] {
        let keys = random_u32(n);
        let values: Vec<u32> = (0..n as u32).collect();
        let wgsl_tensor = |data: &[u32]| {
            let shape = TensorShape::new(1, n, 1);
            let cpu: CpuTensor<u32> = Tensor::from_vec(data.to_vec(), shape).unwrap();
            cpu.to_gpu_ctx(wgsl).unwrap()
        };
        let (wgsl_keys, wgsl_values) = (wgsl_tensor(&keys), wgsl_tensor(&values));
        let mut contenders: Vec<Contender> = Vec::new();
        for (rt, ctx) in &runtimes {
            let (k, v) = (upload_u32(ctx, &keys, &[n]), upload_u32(ctx, &values, &[n]));
            let run = move |calls| {
                for _ in 0..calls {
                    black_box(vol::radix_sort_key_value_u32(ctx, &k, &v).unwrap());
                }
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        contenders.push((
            "WGSL".into(),
            Box::new(|calls| {
                for _ in 0..calls {
                    black_box(radix_sort_key_value_u32(wgsl, &wgsl_keys, &wgsl_values).unwrap());
                }
                wait_wgsl(wgsl);
            }),
        ));
        race(&format!("radix sort of {n} pairs"), 30, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_pointcloud() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    let n = 100_000;
    let data = random_cloud(n);
    let wgsl_points = cpu_tensor(&data, 1, n, 4).to_gpu_ctx(wgsl).unwrap();
    let points: Vec<_> = runtimes
        .iter()
        .map(|(_, ctx)| upload(ctx, &data, &[n, 4]))
        .collect();
    let mut contenders: Vec<Contender> = Vec::new();
    for ((rt, ctx), points) in runtimes.iter().zip(&points) {
        let run = move |calls| {
            for _ in 0..calls {
                black_box(vol::pointcloud_transform(ctx, points, &IDENTITY).unwrap());
            }
            wait(ctx);
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    contenders.push((
        "WGSL".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                black_box(wgsl.pointcloud_transform(&wgsl_points, &IDENTITY).unwrap());
            }
            wait_wgsl(wgsl);
        }),
    ));
    race("pointcloud_transform of 100000", 40, &mut contenders);
    drop(contenders);

    // The WGSL kernel leaves the point itself out, so it finds one more.
    let wgsl_points = &wgsl_points;
    for k in [9, 16] {
        let mut contenders: Vec<Contender> = Vec::new();
        for ((rt, ctx), points) in runtimes.iter().zip(&points) {
            let run = move |calls| {
                for _ in 0..calls {
                    black_box(vol::pointcloud_normals(ctx, points, k).unwrap());
                }
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        contenders.push((
            "WGSL".into(),
            Box::new(move |calls| {
                for _ in 0..calls {
                    black_box(wgsl.pointcloud_normals(wgsl_points, k - 1).unwrap());
                }
                wait_wgsl(wgsl);
            }),
        ));
        race(
            &format!("pointcloud_normals of 100000, k = {k}"),
            20,
            &mut contenders,
        );
    }
}

/// The WGSL kernel keeps one arbitrary point per voxel, in no order; it does
/// not average.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_voxel_downsample() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    let n = 100_000;
    let data = triples(&random_cloud(n));
    let wgsl_points = cpu_tensor(&data, 1, n, 3).to_gpu_ctx(wgsl).unwrap();
    let mut contenders: Vec<Contender> = Vec::new();
    for (rt, ctx) in &runtimes {
        let points = upload(ctx, &data, &[n, 3]);
        let run = move |calls| {
            for _ in 0..calls {
                black_box(vol::voxel_downsample(ctx, &points, 0.05).unwrap());
            }
            wait(ctx);
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    contenders.push((
        "WGSL".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                black_box(voxel_downsample(wgsl, &wgsl_points, 0.05).unwrap());
            }
            wait_wgsl(wgsl);
        }),
    ));
    contenders.push((
        "CPU, 1 thread".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                black_box(cpu_voxel_downsample(&data, 0.05));
            }
        }),
    ));
    race("voxel_downsample of 100000", 20, &mut contenders);
}

/// A 5-point Laplacian of 1000x1000 unknowns; the matrix is uploaded each time.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_spmv() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    let side = 1000usize;
    let (mut rows, mut columns, mut values) = (vec![0u32], Vec::new(), Vec::new());
    for i in 0..side * side {
        let (r, c) = (i / side, i % side);
        let mut push = |inside: bool, column: usize, value: f32| {
            if inside {
                columns.push(column as u32);
                values.push(value);
            }
        };
        push(r > 0, i.wrapping_sub(side), -1.0);
        push(c > 0, i.wrapping_sub(1), -1.0);
        push(true, i, 4.0);
        push(c + 1 < side, i + 1, -1.0);
        push(r + 1 < side, i + side, -1.0);
        rows.push(columns.len() as u32);
    }
    let x: Vec<f32> = (0..side * side).map(|i| i as f32).collect();
    let wgsl_x = cpu_tensor(&x, 1, side * side, 1).to_gpu_ctx(wgsl).unwrap();
    let mut contenders: Vec<Contender> = Vec::new();
    let (rows, columns, values) = (&rows, &columns, &values);
    for (rt, ctx) in &runtimes {
        let x = upload(ctx, &x, &[side * side]);
        let run = move |calls| {
            for _ in 0..calls {
                black_box(vol::spmv(ctx, rows, columns, values, &x).unwrap());
            }
            wait(ctx);
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    contenders.push((
        "WGSL".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                black_box(wgsl.spmv(rows, columns, values, &wgsl_x).unwrap());
            }
            wait_wgsl(wgsl);
        }),
    ));
    race(
        "spmv, 5 entries in each of 1000000 rows",
        20,
        &mut contenders,
    );
}

/// There is no WGSL kernel.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_triangulate() {
    let cpu = CpuBackend::new().unwrap();
    let runtimes = runtimes();
    let n = 100_000;
    let image: Vec<f32> = random_u32(2 * n).iter().map(|v| (v % 640) as f32).collect();
    let cpu_points = cpu_tensor(&image, 1, n, 2);
    let mut contenders: Vec<Contender> = Vec::new();
    for (rt, ctx) in &runtimes {
        let points = upload(ctx, &image, &[n, 2]);
        let run = move |calls| {
            for _ in 0..calls {
                let out = vol::triangulate_points(ctx, &LEFT, &RIGHT, &points, &points);
                black_box(out.unwrap());
            }
            wait(ctx);
        };
        contenders.push((format!("CubeCL {rt}"), Box::new(run)));
    }
    contenders.push((
        "CPU backend".into(),
        Box::new(|calls| {
            for _ in 0..calls {
                let out: CpuTensor<f32> = cpu
                    .triangulate_points(&LEFT, &RIGHT, &cpu_points, &cpu_points)
                    .unwrap();
                black_box(out);
            }
        }),
    ));
    race("triangulate_points, 100000", 20, &mut contenders);
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_mog2() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    let (w, h, k) = (1920usize, 1080usize, 5u32);
    let noise = random_u32(w * h);
    let frame: Vec<f32> = noise.iter().map(|v| (v % 160) as f32).collect();
    let wgsl_frame = cpu_tensor(&frame, 1, h, w).to_gpu_ctx(wgsl).unwrap();
    for adaptive in [false, true] {
        let stride = 3 * k as usize + adaptive as usize;
        let params = mog2_params(w, h, k, adaptive);
        let empty = vec![0.0; w * h * stride];
        let mut contenders: Vec<Contender> = Vec::new();
        for (rt, ctx) in &runtimes {
            let frame = upload(ctx, &frame, &[h, w]);
            let mut model = upload(ctx, &empty, &[h, w, stride]);
            let mut mask = upload_u32(ctx, &vec![0; w * h], &[h, w]);
            let run = move |calls| {
                for _ in 0..calls {
                    vol::mog2_update(ctx, &frame, &mut model, &mut mask, &params).unwrap();
                }
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let mut model = cpu_tensor(&empty, stride, h, w).to_gpu_ctx(wgsl).unwrap();
        let mask: CpuTensor<u32> =
            Tensor::from_vec(vec![0; w * h], TensorShape::new(1, h, w)).unwrap();
        let mut mask = mask.to_gpu_ctx(wgsl).unwrap();
        let wgsl_frame = &wgsl_frame;
        contenders.push((
            "WGSL".into(),
            Box::new(move |calls| {
                for _ in 0..calls {
                    wgsl.mog2_update(wgsl_frame, &mut model, &mut mask, &params)
                        .unwrap();
                }
                wait_wgsl(wgsl);
            }),
        ));
        race(
            &format!("mog2_update at 1080p, 5 mixtures, adaptive {adaptive}"),
            20,
            &mut contenders,
        );
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_lk() {
    let wgsl = wgsl_context();
    let runtimes = runtimes();
    let (a, b) = (
        wave_pyramid(1920, 1080, 0.0, 0.0, 4),
        wave_pyramid(1920, 1080, 7.3, -4.1, 4),
    );
    let gpu = |p: &[CpuTensor<f32>]| -> Vec<_> {
        p.iter().map(|t| t.to_gpu_ctx(wgsl).unwrap()).collect()
    };
    let (wgsl_a, wgsl_b) = (gpu(&a), gpu(&b));
    for n in [2_000, 20_000] {
        let points = &scattered_points(n, 1920, 1080);
        let mut contenders: Vec<Contender> = Vec::new();
        for (rt, ctx) in &runtimes {
            let (a, b) = (upload_pyramid(ctx, &a), upload_pyramid(ctx, &b));
            let run = move |calls| {
                for _ in 0..calls {
                    black_box(vol::optical_flow_lk(ctx, &a, &b, points, 21, 30).unwrap());
                }
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        contenders.push((
            "WGSL".into(),
            Box::new(|calls| {
                for _ in 0..calls {
                    let out = wgsl.optical_flow_lk(&wgsl_a, &wgsl_b, points, 21, 30);
                    black_box(out.unwrap());
                }
            }),
        ));
        race(
            &format!("optical_flow_lk at 1080p, 4 levels, window 21, {n} points"),
            20,
            &mut contenders,
        );
    }
}

/// Dense flow of a pair of 640x480 and one of 1080p.
fn race_dense_flow(
    title: &str,
    cubecl: Flow,
    wgsl: &dyn Fn(&GpuContext, &cv_hal::GpuTensor<f32>, &cv_hal::GpuTensor<f32>),
) {
    let gpu = wgsl_context();
    let runtimes = runtimes();
    for (w, h, rounds) in [(640, 480, 10), (1920, 1080, 5)] {
        let frames = [waves(w, h, 0.0, 0.0, 0), waves(w, h, 5.3, -3.1, 0)];
        let mut contenders: Vec<Contender> = Vec::new();
        for (rt, ctx) in &runtimes {
            let [prev, next] = [&frames[0], &frames[1]].map(|f| upload(ctx, f, &[h, w]));
            let run = move |calls| {
                for _ in 0..calls {
                    black_box(cubecl(ctx, &prev, &next));
                }
                wait(ctx);
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        let [prev, next] =
            [&frames[0], &frames[1]].map(|f| cpu_tensor(f, 1, h, w).to_gpu_ctx(gpu).unwrap());
        contenders.push((
            "WGSL".into(),
            Box::new(move |calls| {
                for _ in 0..calls {
                    wgsl(gpu, &prev, &next);
                }
                wait_wgsl(gpu);
            }),
        ));
        race(&format!("{title} at {w}x{h}"), rounds, &mut contenders);
    }
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_farneback() {
    let mode = FlowBlurMode::Box;
    race_dense_flow(
        "farneback, 4 levels, window 15, 3 iterations",
        &|ctx, prev, next| vol::farneback(ctx, prev, next, 4, 0.5, 15, 3, 5, 1.2, mode).unwrap(),
        &|ctx, prev, next| {
            let flow = wgsl_flow::farneback(ctx, prev, next, 4, 0.5, 15, 3, 5, 1.2, mode);
            black_box(flow.unwrap());
        },
    );
}

#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings_tvl1() {
    let config = Tvl1Config::default();
    race_dense_flow(
        "tvl1_optical_flow, default parameters",
        &|ctx, prev, next| vol::tvl1_optical_flow(ctx, prev, next, config).unwrap(),
        &|ctx, prev, next| {
            black_box(wgsl_flow::tvl1_optical_flow(ctx, prev, next, config).unwrap());
        },
    );
}
