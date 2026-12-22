//! Timings, run by hand:
//! `cargo test -p cv-dnn --test inference_speed -- --ignored --nocapture`

mod common;

use common::networks;
use cv_dnn::{Device, DnnNet, Engine, Fallback, LoadOptions, NamedTensor};
use std::time::Instant;

fn image() -> NamedTensor {
    let data: Vec<f32> = (0..3 * 224 * 224).map(|i| (i % 97) as f32 / 97.0).collect();
    NamedTensor::new("image", [1, 3, 224, 224], data).unwrap()
}

/// Median and best time of a run in milliseconds, after a warm-up.
fn time(net: &DnnNet) -> (f64, f64) {
    let input = [image()];
    for _ in 0..3 {
        net.run(&input).unwrap();
    }
    let mut ms: Vec<f64> = (0..40)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(net.run(&input).unwrap());
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    (ms[ms.len() / 2], ms[0])
}

#[test]
#[ignore = "timing"]
fn time_the_default_engine() {
    for (name, model) in [
        ("resnet18", networks::resnet18()),
        ("mobilenet", networks::mobilenet()),
    ] {
        let net = DnnNet::from_bytes(&model, &LoadOptions::default()).unwrap();
        for threads in [1, 2, 4, 8, 12, 24] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (median, best) = pool.install(|| time(&net));
            println!("{name}, {threads:2} threads: median {median:6.1} ms, best {best:6.1} ms");
        }
    }
}

/// Needs `--features ort`, and `ORT_DYLIB_PATH` unless the library is installed.
/// Devices that do not work here are skipped, saying why.
#[test]
#[ignore = "timing"]
fn time_onnx_runtime() {
    for (name, model) in [
        ("resnet18", networks::resnet18()),
        ("mobilenet", networks::mobilenet()),
    ] {
        for (device, threads) in [
            (Device::Cpu, Some(1)),
            (Device::Cpu, Some(8)),
            (Device::Cpu, None),
            (Device::Cuda, None),
            (Device::Npu, None),
        ] {
            let mut options = LoadOptions::new()
                .engine(Engine::OnnxRuntime)
                .device(device)
                .fallback(Fallback::Deny);
            if let Some(threads) = threads {
                options = options.threads(threads);
            }
            match DnnNet::from_bytes(&model, &options) {
                Ok(net) => {
                    let (median, best) = time(&net);
                    println!(
                        "{name}, {device:?}, threads {threads:?}: \
                         median {median:.2} ms, best {best:.2} ms"
                    );
                }
                Err(e) => println!("{name}, {device:?}: skipped, {e}"),
            }
        }
    }
}
