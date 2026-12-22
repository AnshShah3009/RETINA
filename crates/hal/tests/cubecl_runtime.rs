//! The CubeCL runtime layer: which device gets picked.
//!
//! With `--features cubecl` only the wgpu runtime is in the build. With
//! `--features cubecl-cuda` the CUDA one is too.

#![cfg(feature = "cubecl")]

use cubecl::RuntimeId;
use cv_hal::gpu_kernels::cubecl_proto as proto;

/// With CUDA in the build and an NVIDIA device present, CUDA is the pick;
/// otherwise wgpu.
#[test]
fn default_device_prefers_cuda_then_wgpu() {
    let device = proto::default_device().expect("a GPU");
    let expected = if cubecl::Device::cuda(0).is_ok() {
        RuntimeId::Cuda
    } else {
        RuntimeId::Wgpu
    };
    assert_eq!(device.runtime(), expected);
}

/// Prints what `default_device` answers, for the tests below to run in a child
/// process whose environment hides the GPUs.
#[test]
#[ignore = "helper, run in a child process by the tests below"]
fn print_default_device() {
    match proto::default_device() {
        Ok(device) => println!("picked {:?}", device.runtime()),
        Err(e) => println!("no device: {e}"),
    }
}

fn default_device_with_env(env: &[(&str, &str)]) -> String {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "print_default_device",
            "--ignored",
            "--nocapture",
        ])
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "child failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
}

/// `CUDA_VISIBLE_DEVICES` empty is a driver that loads and has no devices.
#[test]
fn default_device_falls_back_to_wgpu_when_cuda_has_no_device() {
    let out = default_device_with_env(&[("CUDA_VISIBLE_DEVICES", "")]);
    assert!(out.contains("picked Wgpu"), "{out}");
}

/// No CUDA device, no Vulkan driver and no EGL vendor: nothing left to pick.
#[test]
#[cfg(target_os = "linux")]
fn default_device_is_an_error_not_a_panic_without_any_gpu() {
    let out = default_device_with_env(&[
        ("CUDA_VISIBLE_DEVICES", ""),
        ("VK_DRIVER_FILES", "/nonexistent"),
        ("VK_ICD_FILENAMES", "/nonexistent"),
        ("__EGL_VENDOR_LIBRARY_FILENAMES", "/nonexistent"),
    ]);
    assert!(out.contains("no device: "), "{out}");
}
