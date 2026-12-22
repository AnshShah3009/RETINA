//! ONNX Runtime against tract. These need the library, so they are ignored by
//! default. Run them with
//! `ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
//! cargo test -p cv-dnn --features ort --test onnx_runtime -- --ignored`;
//! the names of those that also need an Nvidia GPU start with `cuda`.
#![cfg(feature = "ort")]

mod common;

use common::networks;
use common::onnx::{self, FLOAT, Graph};
use cv_dnn::{
    Device, DnnNet, Element, Engine, Error, Fallback, LoadOptions, NamedTensor, TensorData,
};

/// ONNX Runtime on `device`, or an error.
fn strict(device: Device) -> LoadOptions {
    LoadOptions::new()
        .engine(Engine::OnnxRuntime)
        .device(device)
        .fallback(Fallback::Deny)
}

fn load(model: &[u8], options: &LoadOptions) -> DnnNet {
    DnnNet::from_bytes(model, options).unwrap()
}

/// An image-like input with values between -1 and 1.
fn image(shape: [usize; 4]) -> NamedTensor {
    let n = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7).sin()).collect();
    NamedTensor::new("image", shape, data).unwrap()
}

/// The largest difference, relative to the largest value.
fn difference(a: &NamedTensor, b: &NamedTensor) -> f32 {
    assert_eq!((a.name(), a.shape()), (b.name(), b.shape()));
    let (a, b) = (a.as_slice::<f32>().unwrap(), b.as_slice::<f32>().unwrap());
    let size = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(size > 0.0 && size.is_finite(), "{size}");
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
        / size
}

#[test]
#[ignore = "needs ONNX Runtime"]
fn both_engines_describe_a_model_alike_and_agree_on_its_outputs() {
    for (model, shape) in [
        (networks::mobilenet(), [1, 3, 224, 224]),
        (networks::resnet18(), [1, 3, 224, 224]),
    ] {
        let (tract, ort) = (
            load(&model, &LoadOptions::new()),
            load(&model, &strict(Device::Cpu)),
        );
        let report = ort.report();
        assert_eq!(
            (report.engine, report.device),
            (Engine::OnnxRuntime, Device::Cpu)
        );
        assert!(report.all_operators_on_device && report.fallback_reason.is_none());
        assert_eq!(ort.inputs(), tract.inputs());
        assert_eq!(ort.outputs().len(), tract.outputs().len());

        let input = [image(shape)];
        let (a, b) = (tract.run(&input).unwrap(), ort.run(&input).unwrap());
        let worst = difference(&a[0], &b[0]);
        assert!(worst < 1e-5, "{worst:e}");
    }
}

#[test]
#[ignore = "needs ONNX Runtime"]
fn every_element_type_passes_through() {
    fn check<T: Element>(code: i64, values: Vec<T>)
    where
        TensorData: From<Vec<T>>,
    {
        let model = Graph::default()
            .input("x", code, "N")
            .output("y", code, "N")
            .node("Identity", &["x"], &["y"], &[])
            .build();
        let net = load(&model, &strict(Device::Cpu));
        let input = NamedTensor::new("x", [values.len()], values).unwrap();
        assert_eq!(net.inputs()[0].element_type, input.element_type());
        let out = net.run(std::slice::from_ref(&input)).unwrap();
        assert_eq!(out, [input.with_name("y")]);
    }
    check(onnx::FLOAT, vec![1.5f32, -0.0, f32::INFINITY]);
    check(onnx::DOUBLE, vec![0.1f64]);
    check(onnx::INT64, vec![i64::MIN, i64::MAX]);
    check(onnx::INT32, vec![i32::MIN, 7]);
    check(onnx::INT8, vec![-128i8, 127]);
    check(onnx::UINT8, vec![0u8, 255]);
    check(onnx::BOOL, vec![true, false, true]);
    check(onnx::FLOAT, Vec::<f32>::new());
}

/// The mean of each plane, and which plane has the largest one.
fn mean_colour() -> Vec<u8> {
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mean_colour.onnx"
    );
    std::fs::read(model).unwrap()
}

#[test]
#[ignore = "needs ONNX Runtime"]
fn free_dimensions_stay_free_until_the_options_fix_them() {
    let model = mean_colour();
    let image = |n: usize| {
        let data = (0..n * 12)
            .map(|i| ((i * 7) % 12) as f32)
            .collect::<Vec<_>>();
        NamedTensor::new("images", [n, 3, 2, 2], data).unwrap()
    };

    let free = load(&model, &strict(Device::Cpu));
    let tract = load(&model, &LoadOptions::new());
    assert_eq!(free.inputs(), tract.inputs());
    for n in [1, 3] {
        assert_eq!(
            free.run(&[image(n)]).unwrap(),
            tract.run(&[image(n)]).unwrap()
        );
    }

    let options = strict(Device::Cpu).input_shape("images", [2, 3, 2, 2]);
    let fixed = load(&model, &options);
    assert_eq!(fixed.inputs()[0].fixed_shape(), Some(vec![2, 3, 2, 2]));
    assert_eq!(fixed.outputs()[1].fixed_shape(), Some(vec![2]));
    assert_eq!(
        fixed.run(&[image(2)]).unwrap(),
        tract.run(&[image(2)]).unwrap()
    );
    let Err(Error::InvalidInput(_)) = fixed.run(&[image(1)]) else {
        panic!("a shape that was fixed can still change");
    };

    for (name, shape, complaint) in [
        ("image", vec![1, 3, 2, 2], "\"images\""),
        ("images", vec![1, 4, 2, 2], "does not fit"),
        ("images", vec![1, 3, 2], "does not fit"),
    ] {
        let options = strict(Device::Cpu).input_shape(name, shape);
        match DnnNet::from_bytes(&model, &options).map(|_| ()) {
            Err(Error::InvalidInput(e)) => assert!(e.contains(complaint), "{e}"),
            other => panic!("{other:?}"),
        }
    }
}

/// ONNX Runtime fixes a dimension by its name, for all inputs at once.
#[test]
#[ignore = "needs ONNX Runtime"]
fn a_dimension_cannot_be_fixed_to_two_sizes() {
    let model = Graph::default()
        .input("a", FLOAT, "N")
        .input("b", FLOAT, "N")
        .output("sum", FLOAT, "N")
        .node("Add", &["a", "b"], &["sum"], &[])
        .build();
    let with = |a: usize, b: usize| {
        let options = strict(Device::Cpu).input_shape("a", [a]);
        DnnNet::from_bytes(&model, &options.input_shape("b", [b]))
    };
    assert_eq!(
        with(2, 2).unwrap().outputs()[0].fixed_shape(),
        Some(vec![2])
    );
    let Err(Error::InvalidInput(e)) = with(1, 2) else {
        panic!("two sizes for one dimension");
    };
    assert!(e.contains("\"N\""), "{e}");
}

/// ONNX lets a free dimension go without a name, and ONNX Runtime can only fix
/// the ones that have one.
#[test]
#[ignore = "needs ONNX Runtime"]
fn a_nameless_free_dimension_can_be_fixed_too() {
    let model = onnx::identity("?,2");
    for engine in [Engine::Tract, Engine::OnnxRuntime] {
        let options = LoadOptions::new()
            .engine(engine)
            .fallback(Fallback::Deny)
            .input_shape("x", [3, 2]);
        let net = load(&model, &options);
        assert_eq!(
            net.inputs()[0].fixed_shape(),
            Some(vec![3, 2]),
            "{engine:?}"
        );
        let x = |n: usize| NamedTensor::new("x", [n, 2], vec![1.0f32; n * 2]).unwrap();
        assert_eq!(net.run(&[x(3)]).unwrap()[0].shape(), [3, 2]);
        assert!(net.run(&[x(4)]).is_err(), "{engine:?}");
    }
}

#[test]
#[ignore = "needs ONNX Runtime"]
fn one_network_serves_several_threads() {
    let net = load(&mean_colour(), &strict(Device::Cpu).threads(1));
    std::thread::scope(|scope| {
        for i in 0..8 {
            let net = &net;
            scope.spawn(move || {
                let data = vec![i as f32; 12];
                let image = NamedTensor::new("images", [1, 3, 2, 2], data).unwrap();
                for _ in 0..50 {
                    let out = net.run(std::slice::from_ref(&image)).unwrap();
                    assert_eq!(out[0].as_slice::<f32>().unwrap(), [i as f32; 3]);
                }
            });
        }
    });
}

#[test]
#[ignore = "needs ONNX Runtime"]
fn bad_models_and_a_second_library_are_errors() {
    let Err(Error::RuntimeError(e)) = DnnNet::from_bytes(b"not a model", &strict(Device::Cpu))
    else {
        panic!("loaded nonsense");
    };
    assert!(e.contains("cannot load the model"), "{e}");
    assert!(DnnNet::load_with("/nonexistent.onnx", &strict(Device::Cpu)).is_err());

    let other = strict(Device::Cpu).runtime_library("/nonexistent/libonnxruntime.so");
    let Err(Error::InvalidInput(e)) = DnnNet::from_bytes(&mean_colour(), &other) else {
        panic!("took a second library");
    };
    assert!(e.contains("already uses"), "{e}");
}

/// Passes with any ONNX Runtime but AMD's.
#[test]
#[ignore = "needs ONNX Runtime"]
fn an_npu_without_its_libraries_is_never_reported_as_used() {
    let model = networks::mobilenet();
    let error = DnnNet::from_bytes(&model, &strict(Device::Npu))
        .err()
        .expect("stock ONNX Runtime has no NPU support")
        .to_string();
    println!("{error}");
    match cv_dnn::npu_devices().first() {
        Some(npu) => assert!(error.contains(&npu.to_string()), "{error}"),
        None => assert!(error.contains("no NPU driver"), "{error}"),
    }

    let net = load(&model, &LoadOptions::new().device(Device::Npu));
    let report = net.report();
    assert_eq!(report.requested, Device::Npu);
    assert_eq!((report.engine, report.device), (Engine::Tract, Device::Cpu));
    assert!(report.fallback_reason.is_some());
}

#[test]
#[ignore = "needs ONNX Runtime and an Nvidia GPU"]
fn cuda_runs_the_whole_network_and_agrees_with_tract() {
    for model in [networks::mobilenet(), networks::resnet18()] {
        let input = [image([1, 3, 224, 224])];
        let expected = load(&model, &LoadOptions::new()).run(&input).unwrap();
        for options in [
            strict(Device::Cuda),
            LoadOptions::new().device(Device::Auto),
        ] {
            let net = load(&model, &options);
            let report = net.report();
            println!("{report:?}");
            assert_eq!(
                (report.engine, report.device),
                (Engine::OnnxRuntime, Device::Cuda)
            );
            assert!(report.all_operators_on_device && report.fallback_reason.is_none());
            let worst = difference(&expected[0], &net.run(&input).unwrap()[0]);
            println!("largest relative difference {worst:e}");
            // TF32 convolutions; 1e-6 with NVIDIA_TF32_OVERRIDE=0.
            assert!(worst < 1e-3, "{worst:e}");
        }
    }
}

/// ONNX Runtime implements `Det` for the processor only.
#[test]
#[ignore = "needs ONNX Runtime and an Nvidia GPU"]
fn cuda_says_when_the_processor_takes_an_operator() {
    let model = Graph::default()
        .input("x", FLOAT, "2,2")
        .output("y", FLOAT, "")
        .node("Relu", &["x"], &["r"], &[])
        .node("Det", &["r"], &["y"], &[])
        .build();
    let net = load(&model, &LoadOptions::new().device(Device::Cuda));
    let report = net.report();
    println!("{report:?}");
    assert_eq!(report.device, Device::Cuda);
    assert!(!report.all_operators_on_device);
    let x = NamedTensor::new("x", [2, 2], vec![3.0f32, -1.0, 5.0, 2.0]).unwrap();
    assert_eq!(
        net.run(&[x]).unwrap()[0].as_slice::<f32>(),
        Some(&[6.0f32][..])
    );

    assert!(DnnNet::from_bytes(&model, &strict(Device::Cuda)).is_err());
}

#[test]
#[ignore = "needs ONNX Runtime and an Nvidia GPU"]
fn cuda_takes_provider_options() {
    let model = networks::mobilenet();
    let with = |key: &str, value: &str| {
        DnnNet::from_bytes(&model, &strict(Device::Cuda).provider_option(key, value))
    };
    assert!(with("device_id", "0").is_ok());
    assert!(with("device_id", "63").is_err());
    assert!(with("no_such_option", "1").is_err());
}
