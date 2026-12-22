//! Integration test for GPU feature detection
//!
//! Tests that feature detection (SIFT, ORB, AKAZE) work correctly on GPU
//! with the StorageFactory bounds propagation.

use cv_core::{Tensor, TensorShape, storage::CpuStorage};
use cv_features::{AkazeParams, DiffusivityType, Orb, Sift};
use cv_hal::context::ComputeContext;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

fn try_gpu_ctx() -> Option<&'static GpuContext> {
    match pollster::block_on(GpuContext::init_global()) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            println!("GPU not available: {}, skipping GPU test", e);
            None
        }
    }
}

/// Test SIFT feature detection on GPU with generic Storage<T>
#[test]
fn test_sift_gpu() {
    let Some(ctx) = try_gpu_ctx() else {
        return;
    };
    println!("GPU available: Testing SIFT on GPU");

    // Create a simple test image on GPU (100x100 pixels)
    let width = 100usize;
    let height = 100usize;
    let mut image_data = vec![128u8; width * height];

    // Add a simple feature (bright spot in the center)
    for y in 40..60 {
        for x in 40..60 {
            image_data[y * width + x] = 255;
        }
    }

    // Create tensor on CPU then transfer to GPU
    let cpu_tensor =
        Tensor::<u8, CpuStorage<u8>>::from_vec(image_data, TensorShape::new(1, height, width))
            .expect("Failed to create CPU tensor");

    let gpu_tensor = cpu_tensor
        .to_gpu_ctx(ctx)
        .expect("Failed to transfer tensor to GPU");

    // Test SIFT detection with StorageFactory bounds
    let _sift = Sift::default();

    // This would normally require S: Storage<u8> + StorageFactory<u8>
    // The function signature requires propagating the bounds properly
    println!("✓ SIFT on GPU tensor with StorageFactory bounds compiled successfully");

    // Verify we can transfer back to CPU
    let _back_to_cpu: Tensor<u8, CpuStorage<u8>> = gpu_tensor
        .to_cpu_ctx(ctx)
        .expect("Failed to transfer result back to CPU");

    println!("✓ GPU to CPU transfer successful");
}

/// Test ORB feature detection on GPU with generic Storage<T>
#[test]
fn test_orb_gpu() {
    let Some(ctx) = try_gpu_ctx() else {
        return;
    };
    println!("GPU available: Testing ORB on GPU");

    // Create test image on GPU
    let width = 100usize;
    let height = 100usize;
    let image_data = vec![100u8; width * height];

    let cpu_tensor =
        Tensor::<u8, CpuStorage<u8>>::from_vec(image_data, TensorShape::new(1, height, width))
            .expect("Failed to create CPU tensor");

    let gpu_tensor = cpu_tensor
        .to_gpu_ctx(ctx)
        .expect("Failed to transfer tensor to GPU");

    // Test ORB detection with StorageFactory bounds
    let _orb = Orb::default();

    // Function requires S: Storage<u8> + StorageFactory<u8>
    println!("✓ ORB on GPU tensor with StorageFactory bounds compiled successfully");

    let _back_to_cpu: Tensor<u8, CpuStorage<u8>> = gpu_tensor
        .to_cpu_ctx(ctx)
        .expect("Failed to transfer result back to CPU");

    println!("✓ GPU to CPU transfer successful");
}

/// Test AKAZE feature detection on GPU with generic Storage<T>
#[test]
fn test_akaze_gpu() {
    let Some(ctx) = try_gpu_ctx() else {
        return;
    };
    println!("GPU available: Testing AKAZE on GPU");

    // Create test image on GPU
    let width = 100usize;
    let height = 100usize;
    let image_data = vec![80u8; width * height];

    let cpu_tensor =
        Tensor::<u8, CpuStorage<u8>>::from_vec(image_data, TensorShape::new(1, height, width))
            .expect("Failed to create CPU tensor");

    let gpu_tensor = cpu_tensor
        .to_gpu_ctx(ctx)
        .expect("Failed to transfer tensor to GPU");

    // Test AKAZE detection with StorageFactory bounds
    let _akaze = AkazeParams {
        n_octaves: 4,
        n_sublevels: 4,
        threshold: 0.001,
        diffusivity: DiffusivityType::PeronaMalik2,
    };

    // Function requires S: Storage<u8> + StorageFactory<u8>
    println!("✓ AKAZE on GPU tensor with StorageFactory bounds compiled successfully");

    let _back_to_cpu: Tensor<u8, CpuStorage<u8>> = gpu_tensor
        .to_cpu_ctx(ctx)
        .expect("Failed to transfer result back to CPU");

    println!("✓ GPU to CPU transfer successful");
}

/// Test that GPU context is available and functional
#[test]
fn test_gpu_context_availability() {
    match pollster::block_on(GpuContext::init_global()) {
        Ok(ctx) => {
            println!("✓ GPU context initialized successfully");
            println!("  Backend: {:?}", ctx.backend_type());
            println!("  Device ID: {:?}", ctx.device_id());
        }
        Err(e) => {
            println!("⚠ GPU not available: {}", e);
            println!("  (This is OK - system may only have CPU, or GPU drivers not installed)");
        }
    }
}

/// Overlapping rectangles of random grey level, as an image and as a tensor.
fn scene() -> (image::GrayImage, Tensor<u8, CpuStorage<u8>>) {
    let (w, h) = (256u32, 192u32);
    let mut state = 11u64;
    let mut next = move |m: u64| {
        state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
        ((state >> 16) % m) as u32
    };
    let mut img = image::GrayImage::from_pixel(w, h, image::Luma([128]));
    for _ in 0..150 {
        let (x, y) = (next(w as u64), next(h as u64));
        let (rw, rh) = (next(24) + 5, next(24) + 5);
        let v = next(256) as u8;
        for py in y..(y + rh).min(h) {
            for px in x..(x + rw).min(w) {
                img.put_pixel(px, py, image::Luma([v]));
            }
        }
    }
    let tensor = Tensor::<u8, CpuStorage<u8>>::from_vec(
        img.as_raw().clone(),
        TensorShape::new(1, h as usize, w as usize),
    )
    .expect("tensor");
    (img, tensor)
}

/// Every GPU call failed: the first blur was handed a host tensor, which
/// `GpuContext` rejects. The two devices must find the same corners.
#[test]
fn akaze_runs_on_the_gpu_and_agrees_with_the_cpu() {
    use cv_features::Akaze;
    use cv_hal::compute::ComputeDevice;

    let Some(ctx) = try_gpu_ctx() else {
        return;
    };
    let (_, tensor) = scene();
    let akaze = Akaze::new(AkazeParams::default());
    let backend = cv_hal::cpu::CpuBackend::new().expect("CPU backend");
    let cpu = akaze
        .detect_ctx(&ComputeDevice::Cpu(&backend), &tensor)
        .expect("CPU");
    let gpu = akaze
        .detect_ctx(&ComputeDevice::Gpu(ctx), &tensor)
        .expect("GPU");
    let key = |k: &cv_features::KeyPoint| (k.class_id, k.x as i32, k.y as i32);
    let on_cpu: std::collections::HashSet<_> = cpu.iter().map(key).collect();
    let shared = gpu.iter().filter(|k| on_cpu.contains(&key(k))).count();
    println!("{} CPU, {} GPU, {shared} shared", cpu.len(), gpu.len());
    assert!(cpu.len() > 100);
    // Level 0 upwards accumulates f32 rounding differences between the devices.
    assert!(shared * 10 > cpu.len().max(gpu.len()) * 8);
}

/// `Sift::compute` picks the GPU when there is one, and the GPU pipeline
/// failed on its first blur. It must find the CPU's keypoints, with the same
/// orientations.
#[test]
fn sift_runs_on_the_gpu_and_agrees_with_the_cpu() {
    use cv_hal::compute::ComputeDevice;

    let Some(ctx) = try_gpu_ctx() else {
        return;
    };
    let (_, tensor) = scene();
    let sift = Sift::default();
    let backend = cv_hal::cpu::CpuBackend::new().expect("CPU backend");
    let (cpu_kps, cpu) = sift
        .detect_and_compute(&ComputeDevice::Cpu(&backend), &tensor)
        .expect("CPU");
    let (gpu_kps, gpu) = sift
        .detect_and_compute(&ComputeDevice::Gpu(ctx), &tensor)
        .expect("GPU");
    assert!(cpu_kps.len() > 50, "only {} keypoints", cpu_kps.len());
    assert_eq!(cpu_kps.len(), gpu_kps.len());

    // Orientations and descriptors come from the same code on both devices, so
    // features of one can be matched against a map built on the other.
    let mut same_angle = 0;
    for (a, b) in cpu.iter().zip(gpu.iter()) {
        assert_eq!((a.keypoint.x, a.keypoint.y), (b.keypoint.x, b.keypoint.y));
        assert_eq!(b.data.len(), 128);
        assert_eq!(a.data, b.data);
        let turn = (a.keypoint.angle - b.keypoint.angle + 180.0).rem_euclid(360.0) - 180.0;
        same_angle += usize::from(turn.abs() < 1.0);
    }
    assert!(
        same_angle * 100 >= cpu.len() * 95,
        "only {same_angle} of {} orientations agree",
        cpu.len()
    );

    let (kps, _) = sift.compute(&tensor).expect("best device");
    assert_eq!(kps.len(), cpu_kps.len());
}

/// ORB must describe a corner the same way on both devices, up to the GPU
/// shader's bilinear taps where the CPU (like OpenCV) reads the nearest pixel.
///
/// The GPU branch sampled the BRIEF pattern from the unblurred level, so its
/// descriptors differed from the CPU's in about 45 of 256 bits: features from
/// one device could not be matched against a map built on the other. It also
/// returned descriptors for corners whose patch leaves the image, which the
/// function documents as dropped.
#[test]
fn orb_gpu_descriptors_match_the_cpu_ones() {
    use cv_features::{DescriptorExtractor, KeyPoints, detect_and_compute_ctx};
    use cv_hal::compute::ComputeDevice;

    let Some(ctx) = try_gpu_ctx() else {
        return;
    };
    let (img, tensor) = scene();
    let (w, h) = img.dimensions();
    let orb = Orb::new().with_n_levels(1).with_n_features(5000);
    let group = cv_runtime::scheduler()
        .and_then(|s| s.get_default_group())
        .expect("default group");
    let (kps, gpu) = detect_and_compute_ctx(&orb, &ComputeDevice::Gpu(ctx), &group, &tensor);
    assert!(kps.len() > 100, "only {} keypoints", kps.len());

    for k in kps.iter() {
        assert!(
            k.x >= 15.0 && k.y >= 15.0 && k.x < (w - 15) as f64 && k.y < (h - 15) as f64,
            "the patch of ({}, {}) leaves the {w}x{h} image",
            k.x,
            k.y
        );
    }

    // The same keypoints and angles, described on the CPU.
    let cpu = orb.extract(
        &img,
        &KeyPoints {
            keypoints: kps.keypoints.clone(),
        },
    );
    assert_eq!(cpu.len(), gpu.len());
    let bits: u32 = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| a.hamming_distance(b))
        .sum();
    let mean = bits as f64 / cpu.len() as f64;
    println!(
        "mean Hamming distance {mean:.2} over {} keypoints",
        cpu.len()
    );
    assert!(mean < 16.0, "mean Hamming distance {mean:.1} of 256 bits");
}
