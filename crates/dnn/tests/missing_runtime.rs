//! Asking for ONNX Runtime where it cannot be loaded, with and without the
//! `ort` feature. Has a file of its own because a process loads the library
//! only once, and here it must never succeed.

use cv_dnn::{Device, DnnNet, Engine, Error, Fallback, LoadOptions, NamedTensor};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/weighted_sum.onnx"
);

/// Files that are not ONNX Runtime, each wrong in another way.
fn wrong_libraries() -> Vec<String> {
    let mut files = vec![
        "/nonexistent/libonnxruntime.so".to_owned(),
        MODEL.to_owned(),
    ];
    if cfg!(target_os = "linux") {
        files.push("libm.so.6".to_owned()); // a library, but another one
    }
    files
}

#[test]
fn a_missing_library_is_an_error_not_a_panic() {
    for library in wrong_libraries() {
        for device in [Device::Cpu, Device::Cuda, Device::Npu] {
            let options = LoadOptions::new()
                .engine(Engine::OnnxRuntime)
                .device(device)
                .fallback(Fallback::Deny)
                .runtime_library(&library);
            let Err(Error::RuntimeError(e)) = DnnNet::load_with(MODEL, &options) else {
                panic!("{library} on {device:?}: expected a runtime error");
            };
            let expected = if cfg!(feature = "ort") {
                "cannot load ONNX Runtime"
            } else {
                "without its `ort` feature"
            };
            assert!(e.contains(expected), "{library} on {device:?}: {e}");
        }
    }
}

#[test]
fn a_missing_library_falls_back_to_tract_and_says_so() {
    for library in wrong_libraries() {
        for device in [Device::Cuda, Device::Npu, Device::Auto] {
            let options = LoadOptions::new().device(device).runtime_library(&library);
            let net = DnnNet::load_with(MODEL, &options).unwrap();
            let report = net.report();
            assert_eq!(report.requested, device);
            assert_eq!((report.engine, report.device), (Engine::Tract, Device::Cpu));
            let reason = report.fallback_reason.as_deref().unwrap();
            assert!(reason.contains("ONNX Runtime"), "{reason}");

            let out = net
                .run(&[
                    NamedTensor::new("a", [1, 2], vec![1.0f32, 2.0]).unwrap(),
                    NamedTensor::new("b", [1, 2], vec![3.0f32, 4.0]).unwrap(),
                    NamedTensor::new("weight", [1], vec![10i64]).unwrap(),
                ])
                .unwrap();
            assert_eq!(out[0].as_slice::<f32>().unwrap(), [31.0, 42.0]);
        }
    }
}
