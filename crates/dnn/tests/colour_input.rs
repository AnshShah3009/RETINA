//! `DnnNet::preprocess` used to turn every image grey and copy the luma plane
//! into all channels, so a colour model got a wrong picture and no error.

mod common;

use common::{model_file, onnx};
use cv_dnn::DnnNet;
use cv_runtime::orchestrator::scheduler;
use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};

fn planes(image: DynamicImage, dims: &str) -> cv_dnn::Result<Vec<f32>> {
    let name = format!("colour_{}.onnx", dims.replace(',', "_"));
    let net = DnnNet::load(model_file(&name, &onnx::identity(dims))).expect("load");
    let group = scheduler().unwrap().get_default_group().unwrap();
    let tensor = net.preprocess(&image, &group)?;
    let input = tensor.as_slice().unwrap().to_vec();
    // What the model sees is what `preprocess` returned.
    assert_eq!(net.forward(&tensor)?[0].as_slice().unwrap(), input);
    Ok(input)
}

#[test]
fn a_three_channel_model_gets_the_colours() {
    let image = RgbImage::from_pixel(5, 3, Rgb([255, 51, 0]));
    let got = planes(image.into(), "1,3,2,2").unwrap();
    assert_eq!(got[..4], [1.0; 4], "red plane");
    assert_eq!(got[4..8], [51.0 / 255.0; 4], "green plane");
    assert_eq!(got[8..], [0.0; 4], "blue plane");
}

#[test]
fn a_grey_image_fills_all_three_planes() {
    let image = GrayImage::from_fn(2, 2, |x, y| Luma([(100 * x + 50 * y) as u8]));
    let got = planes(image.into(), "1,3,2,2").unwrap();
    assert_eq!(got[..4], got[4..8]);
    assert_eq!(got[..4], got[8..]);
    assert_eq!(got[..2], [0.0, 100.0 / 255.0]);
}

/// cv2 4.13 `cvtColor(RGB2GRAY)` gives 150 for pure green and 76 for pure red.
#[test]
fn a_one_channel_model_gets_opencv_luma() {
    let image = RgbImage::from_fn(2, 1, |x, _| {
        if x == 0 {
            Rgb([0, 255, 0])
        } else {
            Rgb([255, 0, 0])
        }
    });
    let got = planes(image.into(), "1,1,1,2").unwrap();
    assert_eq!(got, [150.0 / 255.0, 76.0 / 255.0]);
}

/// There is no way to know what a four-channel model wants in each plane.
#[test]
fn an_unknown_channel_layout_is_an_error() {
    let image = RgbImage::from_pixel(2, 2, Rgb([1, 2, 3]));
    let error = planes(image.into(), "1,4,2,2").unwrap_err().to_string();
    assert!(error.contains("4 channels"), "{error}");
}
