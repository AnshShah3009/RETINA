//! Networks with several inputs and outputs, integers, batches, and free
//! dimensions, none of which `DnnNet` could load or run before `run` existed.

mod common;

use common::onnx::{self, Attr, FLOAT, Graph, INT64};
use cv_dnn::{DnnNet, ElementType, Error, LoadOptions, NamedTensor};

/// `total = a + b * weight`, with an integer weight.
fn weighted_sum() -> Vec<u8> {
    Graph::default()
        .input("a", FLOAT, "1,2")
        .input("b", FLOAT, "1,2")
        .input("weight", INT64, "1")
        .output("total", FLOAT, "1,2")
        .node("Cast", &["weight"], &["w"], &[Attr::Int("to", FLOAT)])
        .node("Mul", &["b", "w"], &["bw"], &[])
        .node("Add", &["a", "bw"], &["total"], &[])
        .build()
}

/// The mean of each plane, and which plane has the largest one.
fn mean_colour() -> Vec<u8> {
    Graph::default()
        .input("images", FLOAT, "N,3,H,W")
        .output("means", FLOAT, "N,3")
        .output("strongest", INT64, "N")
        .node(
            "ReduceMean",
            &["images"],
            &["means"],
            &[Attr::Ints("axes", &[2, 3]), Attr::Int("keepdims", 0)],
        )
        .node(
            "ArgMax",
            &["means"],
            &["strongest"],
            &[Attr::Int("axis", 1), Attr::Int("keepdims", 0)],
        )
        .build()
}

fn load(model: &[u8]) -> DnnNet {
    DnnNet::from_bytes(model, &LoadOptions::default()).expect("load")
}

fn tensor(name: &str, shape: &[usize], first: f32) -> NamedTensor {
    let n = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| first + i as f32).collect();
    NamedTensor::new(name, shape, data).unwrap()
}

/// Large enough for tract to split its matrix products between threads.
#[test]
fn the_thread_count_does_not_change_the_outputs() {
    let model = common::networks::mobilenet();
    let input = [tensor("", &[1, 3, 224, 224], 0.0)].map(|t| {
        let data: Vec<f32> = t
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|v| (v * 0.7).sin())
            .collect();
        NamedTensor::new("image", t.shape(), data).unwrap()
    });
    let on = |options: LoadOptions| {
        let net = DnnNet::from_bytes(&model, &options).unwrap();
        let out = net.run(&input).unwrap().remove(0);
        out.as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let one = on(LoadOptions::new().threads(1));
    assert!(
        one.iter().any(|&v| v != one[0]),
        "the outputs are all the same"
    );
    assert_eq!(on(LoadOptions::new().threads(5)), one);
    assert_eq!(on(LoadOptions::new()), one);
    assert_eq!(on(LoadOptions::new().threads(0)), one);
}

/// The documentation loads these two files. `RETINA_WRITE_FIXTURES=1` rewrites
/// them.
#[test]
fn the_models_in_the_documentation_are_the_ones_tested_here() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for (name, model) in [
        ("weighted_sum.onnx", weighted_sum()),
        ("mean_colour.onnx", mean_colour()),
    ] {
        let path = fixtures.join(name);
        if std::env::var_os("RETINA_WRITE_FIXTURES").is_some() {
            std::fs::write(&path, &model).unwrap();
        }
        assert_eq!(std::fs::read(&path).unwrap(), model, "{name}");
    }
}

#[test]
fn inputs_are_matched_by_name_not_by_position() {
    let net = load(&weighted_sum());
    let names: Vec<_> = net.inputs().iter().map(|i| i.name.as_str()).collect();
    assert_eq!(names, ["a", "b", "weight"]);
    assert_eq!(net.inputs()[2].element_type, ElementType::I64);

    let inputs = [
        NamedTensor::new("weight", [1], vec![10i64]).unwrap(),
        tensor("b", &[1, 2], 1.0),
        tensor("a", &[1, 2], 0.5),
    ];
    let out = net.run(&inputs).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(
        out[0],
        NamedTensor::new("total", [1, 2], vec![10.5f32, 21.5]).unwrap()
    );
}

#[test]
fn wrong_inputs_are_named_in_the_error() {
    let net = load(&weighted_sum());
    let (a, b) = (tensor("a", &[1, 2], 0.0), tensor("b", &[1, 2], 0.0));
    let weight = NamedTensor::new("weight", [1], vec![1i64]).unwrap();
    let rejected = |inputs: &[&NamedTensor], what: &str| {
        let inputs: Vec<_> = inputs.iter().map(|&t| t.clone()).collect();
        match net.run(&inputs) {
            Err(Error::InvalidInput(e)) => assert!(e.contains(what), "{what:?} not in {e:?}"),
            other => panic!("expected an error with {what:?}, got {other:?}"),
        }
    };
    rejected(&[], "\"a\" is missing");
    rejected(&[&a, &b], "\"weight\" is missing");
    rejected(&[&a, &b, &weight, &a], "\"a\" is given twice");
    rejected(&[&a, &b, &weight.clone().with_name("w")], "no input \"w\"");
    rejected(&[&a, &b, &weight.clone().with_name("")], "has no name");
    rejected(
        &[&a, &b, &tensor("weight", &[1], 1.0)],
        "f32 tensor of shape [1]",
    );
    rejected(&[&a, &tensor("b", &[2, 1], 0.0), &weight], "shape [2, 1]");
}

#[test]
fn a_batch_and_an_integer_output_come_back_whole() {
    let net = load(&mean_colour());
    assert_eq!(net.inputs()[0].shape, [None, Some(3), None, None]);
    assert!(net.input_shape().is_empty());

    let blue_then_red = [1.0f32, 2.0, 3.0, 9.0, 5.0, 4.0];
    // An unnamed tensor is unambiguous for a network with one input.
    let input = NamedTensor::new("", [2, 3, 1, 1], blue_then_red.to_vec()).unwrap();
    let out = net.run(&[input]).unwrap();
    assert_eq!(
        out[0],
        NamedTensor::new("means", [2, 3], blue_then_red.to_vec()).unwrap()
    );
    assert_eq!(
        out[1],
        NamedTensor::new("strongest", [2], vec![2i64, 0]).unwrap()
    );
}

#[test]
fn a_free_shape_can_be_fixed_at_load_time() {
    let options = LoadOptions::new().input_shape("images", [2, 3, 4, 5]);
    let net = DnnNet::from_bytes(&mean_colour(), &options).unwrap();
    assert_eq!(net.input_shape(), [2, 3, 4, 5]);
    assert_eq!(net.outputs()[0].shape, [Some(2), Some(3)]);
    assert!(net.run(&[tensor("", &[2, 3, 4, 5], 0.0)]).is_ok());
    assert!(net.run(&[tensor("", &[1, 3, 4, 5], 0.0)]).is_err());

    let options = LoadOptions::new().input_shape("image", [2, 3, 4, 5]);
    let error = DnnNet::from_bytes(&mean_colour(), &options).err().unwrap();
    assert!(error.to_string().contains("\"images\""), "{error}");
}

#[test]
fn every_element_type_goes_in_and_comes_out() {
    let round_trip = |element, input: NamedTensor| {
        let model = Graph::default()
            .input("x", element, "3")
            .output("y", element, "3")
            .node("Identity", &["x"], &["y"], &[])
            .build();
        let out = load(&model).run(std::slice::from_ref(&input)).unwrap();
        assert_eq!(out, [input.with_name("y")]);
    };
    round_trip(
        onnx::FLOAT,
        NamedTensor::new("x", [3], vec![f32::MIN, 0.5, f32::MAX]).unwrap(),
    );
    round_trip(
        onnx::DOUBLE,
        NamedTensor::new("x", [3], vec![f64::MIN, 0.1, f64::MAX]).unwrap(),
    );
    round_trip(
        onnx::INT64,
        NamedTensor::new("x", [3], vec![i64::MIN, 0, i64::MAX]).unwrap(),
    );
    round_trip(
        onnx::INT32,
        NamedTensor::new("x", [3], vec![i32::MIN, 0, i32::MAX]).unwrap(),
    );
    round_trip(
        onnx::INT8,
        NamedTensor::new("x", [3], vec![i8::MIN, 0, i8::MAX]).unwrap(),
    );
    round_trip(
        onnx::UINT8,
        NamedTensor::new("x", [3], vec![0u8, 128, 255]).unwrap(),
    );
    round_trip(
        onnx::BOOL,
        NamedTensor::new("x", [3], vec![true, false, true]).unwrap(),
    );
}

/// tract has its own integer type for shapes; the caller should not notice.
#[test]
fn an_output_computed_from_a_shape_is_i64() {
    let model = Graph::default()
        .input("x", FLOAT, "N,4")
        .output("size", INT64, "2")
        .node("Shape", &["x"], &["size"], &[])
        .build();
    let net = load(&model);
    assert_eq!(net.outputs()[0].element_type, ElementType::I64);
    let out = net.run(&[tensor("x", &[7, 4], 0.0)]).unwrap();
    assert_eq!(
        out[0],
        NamedTensor::new("size", [2], vec![7i64, 4]).unwrap()
    );
}

/// A quantised network: 8-bit weights, and an output that stays 8-bit.
#[test]
fn a_quantised_network_runs() {
    let model = Graph::default()
        .input("x", FLOAT, "1,4")
        .floats("scale", &[], &[0.5])
        .constant("zero", onnx::UINT8, &[], &[10])
        .output("q", onnx::UINT8, "1,4")
        .output("y", FLOAT, "1,4")
        .node("QuantizeLinear", &["x", "scale", "zero"], &["q"], &[])
        .node("DequantizeLinear", &["q", "scale", "zero"], &["y"], &[])
        .build();
    let x = NamedTensor::new("x", [1, 4], vec![0.0f32, 1.0, -100.0, 3.1]).unwrap();
    let out = load(&model).run(&[x]).unwrap();
    assert_eq!(out[0].as_slice::<u8>(), Some(&[10, 12, 0, 16][..]));
    assert_eq!(out[1].as_slice::<f32>(), Some(&[0.0, 1.0, -5.0, 3.0][..]));
}

#[test]
fn nan_goes_through_and_an_empty_batch_is_not_a_panic() {
    let net = load(&onnx::identity("N,2"));
    let out = net.run(&[NamedTensor::new("x", [1, 2], vec![f32::NAN, 1.0]).unwrap()]);
    assert!(out.unwrap()[0].as_slice::<f32>().unwrap()[0].is_nan());
    let empty = NamedTensor::new("x", [0, 2], Vec::<f32>::new()).unwrap();
    assert_eq!(net.run(&[empty]).unwrap()[0].shape(), [0, 2]);
}

#[test]
fn a_file_that_is_not_a_model_is_an_error() {
    assert!(DnnNet::load("/does/not/exist.onnx").is_err());
    assert!(DnnNet::from_bytes(&[0xff; 40], &LoadOptions::default()).is_err());
    assert!(DnnNet::from_bytes(&[], &LoadOptions::default()).is_err());
}

#[test]
fn forward_says_when_a_network_is_beyond_it() {
    let image =
        cv_core::Tensor::from_vec(vec![0.0f32; 3], cv_core::TensorShape::new(3, 1, 1)).unwrap();
    let error = load(&mean_colour()).forward(&image).unwrap_err();
    assert!(
        error.to_string().contains("LoadOptions::input_shape"),
        "{error}"
    );

    let options = LoadOptions::new().input_shape("images", [1, 3, 1, 1]);
    let net = DnnNet::from_bytes(&mean_colour(), &options).unwrap();
    let error = net.forward(&image).unwrap_err();
    assert!(
        error.to_string().contains("\"strongest\" holds i64"),
        "{error}"
    );
}
