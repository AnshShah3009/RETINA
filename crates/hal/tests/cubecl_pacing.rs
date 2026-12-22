//! CubeCL kernels are launched in slices, and the slices change nothing.
#![cfg(feature = "cubecl")]

use std::sync::Mutex;
use std::time::Duration;

use cubecl::prelude::*;
use cv_hal::gpu_kernels::cubecl_advanced as adv;
use cv_hal::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use cv_hal::gpu_kernels::cubecl_optimized as opt;
use cv_hal::gpu_kernels::cubecl_proto as proto;

/// The budget belongs to the device, which the tests share.
static ALONE: Mutex<()> = Mutex::new(());

fn client() -> Option<Client> {
    match proto::default_device() {
        Ok(device) => Some(device.client()),
        Err(e) => {
            eprintln!("skipped: {e}");
            None
        }
    }
}

/// Runs `f` with `budget`, and puts the old one back.
fn with_budget<T>(client: &Client, budget: Option<Duration>, f: impl FnOnce() -> T) -> T {
    let before = launch::slice_budget(client);
    launch::set_slice_budget(client, budget);
    let result = f();
    launch::set_slice_budget(client, before);
    result
}

#[cube(launch_unchecked)]
fn positions(grid: Grid, out: &mut Tensor<u32>) {
    let at = grid.unit() * 6;
    out[at] += 1;
    out[at + 1] = grid.cube() as u32;
    out[at + 2] = grid.cube_x();
    out[at + 3] = grid.cube_y();
    out[at + 4] = grid.cube_z();
    out[at + 5] = grid.unit_x();
}

#[test]
fn kernels_see_their_place_in_the_whole_launch() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(client) = client() else { return };
    let (x, y, z, units) = (7u32, 5u32, 3u32, 8u32);
    let n = (x * y * z * units) as usize;
    let zeros = client.create_from_slice(bytemuck::cast_slice(&vec![0u32; n * 6]));
    let out =
        cubecl::std::tensor::TensorHandle::new_contiguous(vec![n * 6], zeros, proto::u32_storage());
    let slices = with_budget(&client, Some(Duration::from_nanos(1)), || {
        launch::run(
            &client,
            Kernel::new("positions"),
            1,
            CubeCount::new_3d(x, y, z),
            |cubes, grid| unsafe {
                positions::launch_unchecked(
                    &client,
                    cubes,
                    CubeDim::new_1d(units),
                    grid,
                    out.clone().into_arg(),
                )
            },
        )
    });
    // At most doubling from one cube: 1, 1, 2, 3, 7, 14, 7, 28, 7, 35.
    assert!(slices >= 9, "{slices}");
    let got = proto::tensor_to_slice_u32(&client, &out).unwrap();
    for (at, got) in got.chunks(6).enumerate() {
        let (cube, unit) = (at as u32 / units, at as u32 % units);
        let pos = [cube % x, cube / x % y, cube / (x * y)];
        let expected = [1, cube, pos[0], pos[1], pos[2], pos[0] * units + unit];
        assert_eq!(got, expected, "unit {at}");
    }
}

/// A known kernel is launched whole, and measured again when it turns out long.
#[test]
fn a_short_kernel_is_launched_whole_once_it_is_known() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(client) = client() else { return };
    let out = proto::empty(&client, vec![64 * 8 * 6], proto::u32_storage());
    let run = || {
        launch::run(
            &client,
            Kernel::new("positions, short"),
            1,
            CubeCount::new_1d(8),
            |cubes, grid| unsafe {
                positions::launch_unchecked(
                    &client,
                    cubes,
                    CubeDim::new_1d(64),
                    grid,
                    out.clone().into_arg(),
                )
            },
        )
    };
    with_budget(&client, Some(Duration::from_millis(50)), || {
        assert!(run() > 1);
        assert_eq!(run(), 1);
    });
    with_budget(&client, None, || assert_eq!(run(), 1));
}

/// More points than one pass visits, so the list is carried over, with sizes
/// around the edges of a pass, a tile and a block.
#[test]
fn knn_in_passes_matches_a_host_search() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(client) = client() else { return };
    let ctx = opt::OptimizedContext::new(client.clone(), false);
    let mut seed = 7u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    const K: usize = 5;
    for n in [16_384, 16_385, 33_001] {
        let points: Vec<f32> = (0..n * 3).map(|_| next()).collect();
        // The last points only show up in the last pass.
        let mut queries: Vec<f32> = (0..97 * 3).map(|_| next()).collect();
        queries.extend_from_slice(&points[(n - 1) * 3..]);
        queries.extend_from_slice(&points[..3]);
        let count = queries.len() / 3;
        let p = proto::tensor_from_slice(&client, &points, vec![n, 3]).unwrap();
        let q = proto::tensor_from_slice(&client, &queries, vec![count, 3]).unwrap();
        for budget in [None, Some(Duration::from_micros(200))] {
            let (d, i) = with_budget(&client, budget, || opt::knn(&ctx, &p, &q, K, 10.0).unwrap());
            let d = proto::tensor_to_slice(&client, &d).unwrap();
            let i = proto::tensor_to_slice_u32(&client, &i).unwrap();
            for (at, query) in queries.chunks(3).enumerate() {
                let mut all: Vec<(f32, u32)> = points
                    .chunks(3)
                    .zip(0..)
                    .map(|(p, i)| ((0..3).map(|c| (query[c] - p[c]).powi(2)).sum(), i))
                    .collect();
                all.sort_by(|a, b| a.0.total_cmp(&b.0));
                for t in 0..K {
                    let got = d[at * K + t];
                    assert!(
                        (got - all[t].0).abs() <= 1e-6,
                        "n {n}, query {at}, rank {t}: {got} for {:?}",
                        all[t]
                    );
                    let own = i[at * K + t] as usize;
                    let real: f32 = (0..3)
                        .map(|c| (query[c] - points[own * 3 + c]).powi(2))
                        .sum();
                    assert!((real - got).abs() <= 1e-6, "index {own} is not at {got}");
                }
            }
        }
    }
}

/// As above for the nearest-target distance. The nearest target of the first
/// source lies in the first pass, that of the second in the last.
#[test]
fn icp_residuals_in_passes_see_every_target() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(client) = client() else { return };
    let n = 33_001;
    let targets: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
    let target = proto::tensor_from_slice(&client, &targets, vec![n, 3]).unwrap();
    let sources = [2.0, 3.0, 0.0, (n - 1) as f32, 0.0, 4.0];
    let source = proto::tensor_from_slice(&client, &sources, vec![2, 3]).unwrap();
    let identity: Vec<f32> = (0..16).map(|i| f32::from(i % 5 == 0)).collect();
    let identity = proto::tensor_from_slice(&client, &identity, vec![4, 4]).unwrap();
    let ctx = adv::AdvancedContext::new(client.clone());
    let got = adv::icp_residuals(&ctx, &source, &target, &identity).unwrap();
    assert_eq!(proto::tensor_to_slice(&client, &got).unwrap(), [3.0, 4.0]);
}
