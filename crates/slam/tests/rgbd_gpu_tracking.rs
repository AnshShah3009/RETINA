//! RGB-D tracking of a resource group on the GPU, which refines each pose with a
//! dense ICP step, against the same tracker on the CPU, which does not.
//!
//! The step used to pair the wrong image as the source, read depths as normals
//! and invert a singular matrix: the camera was 35 km off after 20 frames. The
//! kernel itself is tested in `cv-hal`, `tests/dense_icp.rs`.

mod common;

use common::{Aabb, camera_pose};
use cv_core::{CpuTensor, Pose, TensorShape};
use cv_runtime::orchestrator::{GroupPolicy, ResourceGroup};
use cv_slam::WorldMap;
use cv_slam::tracking::{DepthRefinement, Tracker};
use nalgebra::Vector3;
use std::sync::Arc;

type Frame = (CpuTensor<u8>, CpuTensor<f32>);

fn aabb(min: [f64; 3], max: [f64; 3], seed: u32) -> Aabb {
    Aabb {
        min: min.into(),
        max: max.into(),
        seed,
    }
}

/// One plane fills the view: three of the six directions are undetermined.
fn wall() -> (Vec<Aabb>, Vec<Pose>) {
    let path = |i: usize| {
        let i = i as f64;
        let centre = Vector3::new(0.02 * i, 0.01 * (i / 4.0).sin(), 0.01 * i);
        camera_pose(centre, 0.004 * i, 0.0)
    };
    let scene = vec![aabb([-8.0, -6.0, 2.0], [8.0, 6.0, 2.3], 1)];
    (scene, (0..20).map(path).collect())
}

/// A wall, a floor and two boxes. The camera moves 3 m to the right.
fn room() -> (Vec<Aabb>, Vec<Pose>) {
    let path = |k: usize| {
        let k = k as f64;
        let centre = Vector3::new(0.16 * k, -0.01 * k, 0.03 * k);
        camera_pose(centre, (0.6 * k).to_radians(), (0.2 * k).to_radians())
    };
    let scene = vec![
        aabb([-8.0, -6.0, 5.0], [8.0, 6.0, 5.3], 1),
        aabb([-8.0, 1.0, -1.0], [8.0, 1.3, 5.0], 2),
        aabb([-1.0, -0.7, 2.6], [0.1, 0.6, 3.4], 3),
        aabb([0.6, -1.3, 3.4], [1.7, 0.3, 4.2], 4),
    ];
    (scene, (0..20).map(path).collect())
}

fn render(scene: &[Aabb], path: &[Pose]) -> Vec<Frame> {
    path.iter().map(|p| common::render(scene, p)).collect()
}

/// Trackers on the CPU and on the GPU, if there is one.
fn trackers() -> (Tracker, Option<Tracker>) {
    let registry = cv_runtime::registry().unwrap();
    let on = |id| {
        let group = ResourceGroup::new("rgbd", id, 1, None, GroupPolicy::default()).unwrap();
        Tracker::new(Arc::new(group), common::intrinsics())
    };
    let gpu = registry.default_gpu().map(|gpu| on(gpu.id()));
    if gpu.is_none() {
        eprintln!("skipped: no GPU adapter");
    }
    (on(registry.default_cpu().id()), gpu)
}

/// Mean and greatest distance of the camera from the truth.
fn errors(tracker: &mut Tracker, frames: &[Frame], path: &[Pose]) -> (f64, f64) {
    let mut map = WorldMap::new();
    let mut errors = Vec::new();
    for ((image, depth), truth) in frames.iter().zip(path) {
        let (pose, _) = tracker
            .process_frame_with_depth(image, depth, &mut map)
            .unwrap();
        errors.push((pose.inverse().translation - truth.inverse().translation).norm());
        if errors.len() == 1 {
            assert_eq!(tracker.depth_refinement, DepthRefinement::NotRun);
        }
    }
    let mean = errors.iter().sum::<f64>() / errors.len() as f64;
    (mean, errors.into_iter().fold(0.0, f64::max))
}

#[test]
fn the_gpu_follows_the_camera_as_well_as_the_cpu() {
    for (name, (scene, path), expected) in [("wall", wall(), 3..=3), ("room", room(), 5..=6)] {
        let (mut cpu, Some(mut gpu)) = trackers() else {
            return;
        };
        let frames = render(&scene, &path);
        let (cpu_mean, cpu_max) = errors(&mut cpu, &frames, &path);
        let (gpu_mean, gpu_max) = errors(&mut gpu, &frames, &path);
        println!("{name}: cpu {cpu_mean:.5} {cpu_max:.5}, gpu {gpu_mean:.5} {gpu_max:.5}");
        assert!(cpu_max < 0.04, "{name} on the CPU: {cpu_max} m");
        assert!(gpu_max < 1.02 * cpu_max, "{name} on the GPU: {gpu_max} m");
        assert!(
            gpu_mean < 1.02 * cpu_mean,
            "{name} on the GPU: {gpu_mean} m"
        );

        assert_eq!(cpu.depth_refinement, DepthRefinement::NotRun);
        let DepthRefinement::Applied { pairs, directions } = gpu.depth_refinement else {
            panic!("{name}: {:?}", gpu.depth_refinement);
        };
        assert!(pairs > 30_000, "{name}: {pairs} pairs");
        assert!(expected.contains(&directions), "{name}: {directions}");
    }
}

/// A frame whose depth has nothing in common with the last one keeps the pose
/// the features gave, bit for bit, and says so.
#[test]
fn a_step_without_a_solution_is_reported_and_leaves_the_pose() {
    let (mut cpu, Some(mut gpu)) = trackers() else {
        return;
    };
    let (scene, path) = room();
    let frames = render(&scene, &path[..2]);
    let shape = TensorShape::new(1, common::H, common::W);
    for value in [0.0, f32::NAN, 9.0] {
        let depth = CpuTensor::from_vec(vec![value; common::W * common::H], shape).unwrap();
        let poses = [&mut cpu, &mut gpu].map(|tracker| {
            let mut map = WorldMap::new();
            tracker
                .process_frame_with_depth(&frames[0].0, &frames[0].1, &mut map)
                .unwrap();
            tracker
                .process_frame_with_depth(&frames[1].0, &depth, &mut map)
                .unwrap()
                .0
        });
        assert_eq!(poses[0].matrix(), poses[1].matrix());
        assert!(
            matches!(&gpu.depth_refinement, DepthRefinement::Failed(why) if !why.is_empty()),
            "{:?}",
            gpu.depth_refinement
        );
        for tracker in [&mut cpu, &mut gpu] {
            let group = tracker.group.clone();
            *tracker = Tracker::new(group, common::intrinsics());
        }
    }
}

/// The step is relative to the pose of the last frame, so the depth has to be
/// of that frame too.
#[test]
fn a_frame_without_depth_in_between_leaves_nothing_to_refine_against() {
    let (_, Some(mut gpu)) = trackers() else {
        return;
    };
    let (scene, path) = wall();
    let frames = render(&scene, &path[..4]);
    let mut map = WorldMap::new();
    let mut with_depth = |gpu: &mut Tracker, map: &mut WorldMap, i: usize| {
        let (image, depth) = &frames[i];
        gpu.process_frame_with_depth(image, depth, map).unwrap();
        gpu.depth_refinement.clone()
    };
    with_depth(&mut gpu, &mut map, 0);
    gpu.process_frame(&frames[1].0, &mut map).unwrap();
    assert_eq!(gpu.depth_refinement, DepthRefinement::NotRun);
    assert_eq!(with_depth(&mut gpu, &mut map, 2), DepthRefinement::NotRun);
    let refined = with_depth(&mut gpu, &mut map, 3);
    assert!(
        matches!(refined, DepthRefinement::Applied { .. }),
        "{refined:?}"
    );
}
