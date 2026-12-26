//! Learned features and LightGlue on networks that are written here, so that
//! every keypoint, descriptor and match is known beforehand.

mod common;

use common::onnx::{Attr, FLOAT, Graph, INT64};
use cv_dnn::features::{
    DetectorOptions, FeatureDetector, ImageFeatures, KeypointLayout, KeypointNormalization,
    LightGlue, Network, match_mutual_nearest,
};
use cv_dnn::{ElementType, Error, NamedTensor, Result, TensorSpec};
use image::{DynamicImage, GrayImage, Luma};
use std::sync::{Arc, Mutex};

/// A detector that finds the three brightest pixels of an 8x8 image. The score
/// is the pixel's value, and the descriptor `[value, 0.75]`, not of unit length.
/// `size` is how the file declares the image size.
fn brightest(size: &str, normalized: bool) -> Vec<u8> {
    let graph = Graph::default()
        .input("image", FLOAT, &format!("1,1,{size}"))
        .ints("flat", &[1], &[64])
        .ints("three", &[1], &[3])
        .ints("rows", &[2], &[3, 1])
        .ints("eight", &[], &[8])
        .floats("other", &[3, 1], &[0.75; 3])
        .floats("half", &[], &[3.5])
        .floats("one", &[], &[1.0])
        .node("Reshape", &["image", "flat"], &["pixels"], &[])
        .node("TopK", &["pixels", "three"], &["scores", "place"], &[])
        .node("Reshape", &["place", "rows"], &["places"], &[])
        .node("Mod", &["places", "eight"], &["x"], &[])
        .node("Div", &["places", "eight"], &["y"], &[])
        .node("Reshape", &["scores", "rows"], &["values"], &[])
        .node(
            "Concat",
            &["values", "other"],
            &["descriptors"],
            &[Attr::Int("axis", 1)],
        );
    let graph = if normalized {
        // As ALIKED does: x / (8 - 1) * 2 - 1.
        graph
            .node("Concat", &["x", "y"], &["xy"], &[Attr::Int("axis", 1)])
            .node("Cast", &["xy"], &["xyf"], &[Attr::Int("to", FLOAT)])
            .node("Div", &["xyf", "half"], &["scaled"], &[])
            .node("Sub", &["scaled", "one"], &["keypoints"], &[])
            .output("keypoints", FLOAT, "3,2")
    } else {
        graph
            .node(
                "Concat",
                &["x", "y"],
                &["keypoints"],
                &[Attr::Int("axis", 1)],
            )
            .output("keypoints", INT64, "3,2")
    };
    graph
        .output("scores", FLOAT, "3")
        .output("descriptors", FLOAT, "3,2")
        .build()
}

/// A black image with bright pixels.
fn dots(width: u32, height: u32, pixels: &[(u32, u32, u8)]) -> DynamicImage {
    let mut image = GrayImage::new(width, height);
    for &(x, y, value) in pixels {
        image.put_pixel(x, y, Luma([value]));
    }
    image.into()
}

fn positions(features: &ImageFeatures) -> Vec<(f64, f64)> {
    features.keypoints().iter().map(|k| (k.x, k.y)).collect()
}

fn close(got: &[(f64, f64)], expected: &[(f64, f64)]) {
    let near =
        |a: &(f64, f64), b: &(f64, f64)| (a.0 - b.0).abs() < 1e-5 && (a.1 - b.1).abs() < 1e-5;
    let all = got.len() == expected.len() && got.iter().zip(expected).all(|(a, b)| near(a, b));
    assert!(all, "{got:?} is not {expected:?}");
}

const DOTS: [(u32, u32, u8); 3] = [(0, 2, 102), (7, 7, 255), (3, 5, 51)];

#[test]
fn both_ways_to_write_positions_give_the_bright_pixels() -> Result<()> {
    for normalized in [false, true] {
        let model = brightest("8,8", normalized);
        let detector = FeatureDetector::from_bytes(&model, &DetectorOptions::new())?;
        let features = detector.detect(&dots(8, 8, &DOTS))?;
        close(&positions(&features), &[(7.0, 7.0), (0.0, 2.0), (3.0, 5.0)]);

        let responses: Vec<f64> = features.keypoints().iter().map(|k| k.response).collect();
        for (i, (response, value)) in responses.into_iter().zip([1.0f64, 0.4, 0.2]).enumerate() {
            assert!((response - value).abs() < 1e-6);
            let length = value.hypot(0.75);
            for (got, v) in features.descriptor(i).iter().zip([value, 0.75]) {
                assert!((f64::from(*got) - v / length).abs() < 1e-6);
            }
        }
    }
    Ok(())
}

/// Two pixels side by side become one pixel of the network input. The keypoint
/// belongs between the two.
#[test]
fn keypoints_of_a_resized_image_do_not_move() -> Result<()> {
    let image = dots(
        16,
        8,
        &[
            (0, 1, 255),
            (1, 1, 255),
            (14, 6, 204),
            (15, 6, 204),
            (6, 3, 153),
            (7, 3, 153),
        ],
    );
    for normalized in [false, true] {
        let model = brightest("8,8", normalized);
        let detector = FeatureDetector::from_bytes(&model, &DetectorOptions::new())?;
        let features = detector.detect(&image)?;
        assert_eq!(features.image_size(), (16, 8));
        close(
            &positions(&features),
            &[(0.5, 1.0), (14.5, 6.0), (6.5, 3.0)],
        );
    }
    Ok(())
}

#[test]
fn threshold_limit_and_mask_choose_among_the_keypoints() -> Result<()> {
    let model = brightest("8,8", false);
    let image = dots(8, 8, &DOTS);
    let detect = |options: DetectorOptions, mask: Option<&GrayImage>| {
        let detector = FeatureDetector::from_bytes(&model, &options)?;
        Ok::<_, Error>(positions(&match mask {
            Some(mask) => detector.detect_masked(&image, mask)?,
            None => detector.detect(&image)?,
        }))
    };
    let options = DetectorOptions::new;
    let two = [(7.0, 7.0), (0.0, 2.0)];
    assert_eq!(detect(options().max_keypoints(2), None)?, two);
    assert_eq!(detect(options().score_threshold(0.3), None)?, two);

    // Without the best one, the limit counts from the second.
    let mut mask = GrayImage::from_pixel(8, 8, Luma([255]));
    mask.put_pixel(7, 7, Luma([0]));
    assert_eq!(
        detect(options().max_keypoints(1), Some(&mask))?,
        [(0.0, 2.0)]
    );
    assert_eq!(detect(options(), Some(&GrayImage::new(8, 8)))?, []);
    let wrong = GrayImage::new(7, 8);
    assert!(matches!(
        detect(options(), Some(&wrong)),
        Err(Error::DimensionMismatch(_))
    ));
    Ok(())
}

#[test]
fn the_options_fix_an_open_input_size() -> Result<()> {
    let model = brightest("height,width", false);
    let options = DetectorOptions::new().input_size(8, 8);
    let detector = FeatureDetector::from_bytes(&model, &options)?;
    let shape = [Some(1), Some(1), Some(8), Some(8)];
    assert_eq!(detector.network().inputs()[0].shape, shape);
    let found = positions(&detector.detect(&dots(8, 8, &DOTS))?);
    assert_eq!(found, [(7.0, 7.0), (0.0, 2.0), (3.0, 5.0)]);

    // A size that the file fixes cannot be changed.
    let options = DetectorOptions::new().input_size(16, 8);
    let fixed = FeatureDetector::from_bytes(&brightest("8,8", false), &options);
    assert!(matches!(fixed, Err(Error::InvalidInput(_))));

    // Nor can the one side that it fixes.
    let model = brightest("8,width", false);
    let options = DetectorOptions::new().input_size(8, 8);
    let detector = FeatureDetector::from_bytes(&model, &options)?;
    assert_eq!(detector.network().inputs()[0].shape, shape);
    let options = DetectorOptions::new().input_size(4, 16);
    let other = FeatureDetector::from_bytes(&model, &options);
    assert!(matches!(other, Err(Error::InvalidInput(_))));
    Ok(())
}

/// A 32x32 network in XFeat's form: the logit of a pixel is 20 times its value,
/// the reliability is 0.5, and all descriptors point along (3, 4).
fn dense() -> Vec<u8> {
    let descriptors: Vec<f32> = [[3.0; 16], [4.0; 16]].concat();
    Graph::default()
        .input("input", FLOAT, "1,1,32,32")
        .floats("twenty", &[], &[20.0])
        .floats("none", &[1, 1, 4, 4], &[0.0; 16])
        .floats("half", &[1, 1, 4, 4], &[0.5; 16])
        .floats("feats", &[1, 2, 4, 4], &descriptors)
        .ints("cells", &[6], &[1, 4, 8, 4, 8, 1])
        .ints("map", &[4], &[1, 64, 4, 4])
        .node("Mul", &["input", "twenty"], &["scaled"], &[])
        .node("Reshape", &["scaled", "cells"], &["split"], &[])
        .node(
            "Transpose",
            &["split"],
            &["turned"],
            &[Attr::Ints("perm", &[0, 2, 4, 1, 3, 5])],
        )
        .node("Reshape", &["turned", "map"], &["pixels"], &[])
        .node(
            "Concat",
            &["pixels", "none"],
            &["output_keypoints"],
            &[Attr::Int("axis", 1)],
        )
        .node("Identity", &["feats"], &["output_feats"], &[])
        .node("Identity", &["half"], &["output_heatmap"], &[])
        .output("output_feats", FLOAT, "1,2,4,4")
        .output("output_keypoints", FLOAT, "1,65,4,4")
        .output("output_heatmap", FLOAT, "1,1,4,4")
        .build()
}

#[test]
fn a_dense_network_sees_the_image_between_black_borders() -> Result<()> {
    // Half the size, with 8 black rows above and below. The dots are 2x2 pixels
    // and become one pixel each.
    let block = |x, y, v| [(x, y, v), (x + 1, y, v), (x, y + 1, v), (x + 1, y + 1, v)];
    let image = dots(64, 32, &[block(40, 20, 255), block(22, 10, 204)].concat());
    let detector = FeatureDetector::from_bytes(&dense(), &DetectorOptions::new())?;
    let features = detector.detect(&image)?;
    close(&positions(&features), &[(40.5, 20.5), (22.5, 10.5)]);
    for i in 0..2 {
        // One logit of 20 or 16 against 64 of 0.
        let logit = [20.0f64, 16.0][i].exp();
        let score = features.keypoints().keypoints[i].response;
        assert!(
            (score - 0.5 * logit / (logit + 64.0)).abs() < 1e-6,
            "{score}"
        );
        let row = features.descriptor(i);
        assert!((row[0] - 0.6).abs() < 1e-6 && (row[1] - 0.8).abs() < 1e-6);
    }
    Ok(())
}

/// A stand-in for an engine outside this crate: remembers what it is given and
/// returns what it is told.
struct Scripted {
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    answer: Vec<NamedTensor>,
    seen: Arc<Mutex<Vec<NamedTensor>>>,
}

impl Scripted {
    fn new(inputs: Vec<TensorSpec>, answer: Vec<NamedTensor>) -> Self {
        let spec = |t: &NamedTensor| {
            let shape: Vec<_> = t.shape().iter().copied().map(Some).collect();
            TensorSpec::new(t.name(), t.element_type(), shape)
        };
        Self {
            inputs,
            outputs: answer.iter().map(spec).collect(),
            answer,
            seen: Arc::default(),
        }
    }
}

impl Network for Scripted {
    fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }

    fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    fn run(&self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>> {
        *self.seen.lock().unwrap() = inputs.to_vec();
        Ok(self.answer.clone())
    }
}

#[test]
fn another_engine_gets_the_image_and_the_limits_by_name() -> Result<()> {
    let free = [Some(1), Some(3), None, None];
    let network = Scripted::new(
        vec![
            TensorSpec::new("top_k", ElementType::I64, []),
            TensorSpec::new("min_score", ElementType::F32, [Some(1)]),
            TensorSpec::new("images", ElementType::F32, free),
        ],
        vec![
            NamedTensor::new("keypoints", [1, 1, 2], vec![2.5f32, 1.0])?,
            NamedTensor::new("scores", [1, 1], vec![0.9f32])?,
            NamedTensor::new("descriptors", [1, 1, 2], vec![0.0f32, 2.0])?,
        ],
    );
    let seen = network.seen.clone();
    let options = DetectorOptions::new()
        .max_keypoints(7)
        .score_threshold(0.25)
        .keypoint_layout(KeypointLayout::Pixels);
    let detector = FeatureDetector::with_network(Box::new(network), &options)?;
    let features = detector.detect(&dots(5, 4, &[(1, 0, 255)]))?;
    assert_eq!(positions(&features), [(2.5, 1.0)]);
    assert_eq!(features.descriptor(0), [0.0, 1.0]);

    let seen = seen.lock().unwrap();
    assert_eq!(seen[0], NamedTensor::new("top_k", [], vec![7i64])?);
    assert_eq!(seen[1], NamedTensor::new("min_score", [1], vec![0.25f32])?);
    // The image keeps its size, and grey fills all three planes.
    assert_eq!(
        (seen[2].name(), seen[2].shape()),
        ("images", &[1, 3, 4, 5][..])
    );
    let bright: Vec<usize> = (0..60)
        .filter(|i| seen[2].as_slice::<f32>().unwrap()[*i] == 1.0)
        .collect();
    assert_eq!(bright, [1, 21, 41]);
    Ok(())
}

/// A network with a limit applies it before the mask, so the limit has to be
/// larger with a mask, or the best keypoints outside the mask use it up.
#[test]
fn a_network_with_a_limit_is_asked_for_enough_keypoints() -> Result<()> {
    let limit = |max_keypoints: usize, masked: bool| -> Result<i64> {
        let network = Scripted::new(
            vec![
                TensorSpec::new("image", ElementType::F32, [Some(1), Some(3), None, None]),
                TensorSpec::new("top_k", ElementType::I64, [Some(1)]),
            ],
            vec![
                NamedTensor::new("keypoints", [2, 2], vec![0i64, 0, 3, 2])?,
                NamedTensor::new("scores", [2], vec![0.9f32, 0.8])?,
                NamedTensor::new("descriptors", [2, 1], vec![1.0f32; 2])?,
            ],
        );
        let seen = network.seen.clone();
        let options = DetectorOptions::new().max_keypoints(max_keypoints);
        let detector = FeatureDetector::with_network(Box::new(network), &options)?;
        let image = dots(5, 4, &[]);
        let mut mask = GrayImage::from_pixel(5, 4, Luma([1]));
        mask.put_pixel(0, 0, Luma([0]));
        let found = if masked {
            detector.detect_masked(&image, &mask)?
        } else {
            detector.detect(&image)?
        };
        let best = if masked { (3.0, 2.0) } else { (0.0, 0.0) };
        assert_eq!(positions(&found)[0], best);
        let seen = seen.lock().unwrap();
        Ok(seen[1].as_slice::<i64>().unwrap()[0])
    };
    assert_eq!(limit(1, false)?, 1);
    assert!(limit(1, true)? >= 1000);
    assert_eq!(limit(9000, true)?, 9000);
    assert_eq!(limit(usize::MAX, false)?, i64::MAX);
    Ok(())
}

#[test]
fn an_image_without_pixels_is_an_error() -> Result<()> {
    let detector = FeatureDetector::from_bytes(&brightest("8,8", false), &DetectorOptions::new())?;
    for (width, height) in [(0, 0), (0, 5), (5, 0)] {
        let found = detector.detect(&dots(width, height, &[]));
        assert!(matches!(found, Err(Error::InvalidInput(_))));
    }
    Ok(())
}

#[test]
fn networks_of_another_kind_are_refused() {
    let identity = common::onnx::identity("1,3,8,8");
    let error = FeatureDetector::from_bytes(&identity, &DetectorOptions::new());
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    let error = LightGlue::from_bytes(&identity, &Default::default());
    assert!(matches!(error, Err(Error::InvalidInput(_))));
}

fn features(points: &[(f64, f64)], descriptors: &[[f32; 3]], size: (u32, u32)) -> ImageFeatures {
    let keypoints = points.iter().map(|&(x, y)| cv_core::KeyPoint::new(x, y));
    let keypoints = cv_core::KeyPoints {
        keypoints: keypoints.collect(),
    };
    ImageFeatures::new(keypoints, descriptors.concat(), 3, size).unwrap()
}

/// A matcher in the form of `disk_lightglue.onnx`, with free numbers of
/// keypoints: the partner has the largest dot product, which is the score, and
/// the first image's keypoints without a partner get -1.
fn dot_product_glue() -> Vec<u8> {
    let best = |graph: Graph, scores: &str, side: &str| {
        let axes = [Attr::Ints("axes", &[2]), Attr::Int("keepdims", 0)];
        let axis = [Attr::Int("axis", 2), Attr::Int("keepdims", 0)];
        let (best, place) = (format!("mscores{side}"), format!("place{side}"));
        let (good, matches) = (format!("good{side}"), format!("matches{side}"));
        graph
            .node("ReduceMax", &[scores], &[&best], &axes)
            .node("ArgMax", &[scores], &[&place], &axis)
            .node("Greater", &[&best, "limit"], &[&good], &[])
            .node("Where", &[&good, &place, "nobody"], &[&matches], &[])
    };
    let graph = Graph::default()
        .input("kpts0", FLOAT, "1,N,2")
        .input("kpts1", FLOAT, "1,M,2")
        .input("desc0", FLOAT, "1,N,3")
        .input("desc1", FLOAT, "1,M,3")
        .floats("limit", &[], &[0.5])
        .ints("nobody", &[], &[-1])
        .node(
            "Transpose",
            &["desc1"],
            &["columns"],
            &[Attr::Ints("perm", &[0, 2, 1])],
        )
        .node("MatMul", &["desc0", "columns"], &["forward"], &[])
        .node(
            "Transpose",
            &["forward"],
            &["backward"],
            &[Attr::Ints("perm", &[0, 2, 1])],
        );
    best(best(graph, "forward", "0"), "backward", "1")
        .output("matches0", INT64, "1,N")
        .output("matches1", INT64, "1,M")
        .output("mscores0", FLOAT, "1,N")
        .output("mscores1", FLOAT, "1,M")
        .build()
}

#[test]
fn lightglue_with_a_partner_per_keypoint() -> Result<()> {
    let points = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)];
    let left = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
    let right = [[0.0, 0.8, 0.6], [1.0, 0.0, 0.0]];
    let left = features(&points, &left, (64, 48));
    let right = features(&points[..2], &right, (64, 48));
    let glue = LightGlue::from_bytes(&dot_product_glue(), &Default::default())?;
    let found = |glue: &LightGlue, a, b| -> Result<Vec<(i32, i32, f32)>> {
        let matches = glue.match_features(a, b)?.matches;
        Ok(matches
            .iter()
            .map(|m| (m.query_idx, m.train_idx, m.distance))
            .collect())
    };
    let expected = [(0, 1, 0.0), (1, 0, 1.0 - 0.6), (2, 0, 1.0 - 0.8f32)];
    assert_eq!(found(&glue, &left, &right)?, expected);
    // Two keypoints on the left look like one row of two indices.
    assert_eq!(
        found(&glue, &right, &left)?,
        [(0, 2, 1.0 - 0.8f32), (1, 0, 0.0)]
    );

    let glue = glue.with_min_score(0.7);
    assert_eq!(found(&glue, &left, &right)?, [expected[0], expected[2]]);

    let nothing = features(&[], &[], (64, 48));
    assert_eq!(found(&glue, &left, &nothing)?, []);
    let keypoints = left.keypoints().clone();
    let short = ImageFeatures::new(keypoints, vec![1.0; 6], 2, (64, 48))?;
    let error = glue.match_features(&short, &right);
    assert!(matches!(error, Err(Error::DimensionMismatch(_))));

    // Scaling by the size of an image needs one; pixels do not.
    let sizeless = features(&points[..2], &[[1.0, 0.0, 0.0]; 2], (0, 0));
    let error = glue.match_features(&left, &sizeless);
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    let glue = glue.with_normalization(KeypointNormalization::None);
    assert_eq!(found(&glue, &left, &sizeless)?, [(0, 0, 0.0)]);
    Ok(())
}

#[test]
fn lightglue_with_pairs_and_scaled_keypoints() -> Result<()> {
    let left = features(
        &[(80.0, 20.0), (0.0, 40.0)],
        &[[1.0, 0.0, 0.0]; 2],
        (160, 80),
    );
    let right = features(&[(10.0, 5.0)], &[[1.0, 0.0, 0.0]], (21, 41));
    let expected: [(_, &[f32], &[f32]); 4] = [
        (
            KeypointNormalization::LongestSide,
            &[0.0, -0.25, -1.0, 0.0],
            &[-0.5 / 20.5, -15.5 / 20.5],
        ),
        (
            KeypointNormalization::EachSide,
            &[0.0, -0.5, -1.0, 0.0],
            &[-1.0 / 21.0, -31.0 / 41.0],
        ),
        (
            KeypointNormalization::ZeroToOne,
            &[80.0 / 159.0, 20.0 / 79.0, 0.0, 40.0 / 79.0],
            &[0.5, 0.125],
        ),
        (
            KeypointNormalization::None,
            &[80.0, 20.0, 0.0, 40.0],
            &[10.0, 5.0],
        ),
    ];
    for (normalization, first, second) in expected {
        let free =
            |name: &str, len| TensorSpec::new(name, ElementType::F32, [Some(1), None, Some(len)]);
        let network = Scripted::new(
            vec![
                free("kpts0", 2),
                free("kpts1", 2),
                free("desc0", 3),
                free("desc1", 3),
            ],
            vec![
                // The second and third pair do not exist.
                NamedTensor::new("matches0", [3, 2], vec![1i64, 0, 2, 0, 0, -1])?,
                NamedTensor::new("mscores0", [3], vec![0.75f32, 0.9, 0.9])?,
            ],
        );
        let seen = network.seen.clone();
        let glue = LightGlue::with_network(Box::new(network))?.with_normalization(normalization);
        let matches = glue.match_features(&left, &right)?.matches;
        assert_eq!(matches.len(), 1);
        let only = &matches[0];
        assert_eq!(
            (only.query_idx, only.train_idx, only.distance),
            (1, 0, 0.25)
        );

        let seen = seen.lock().unwrap();
        let named = |name: &str| seen.iter().find(|t| t.name() == name).unwrap();
        for (name, expected) in [("kpts0", first), ("kpts1", second)] {
            assert_eq!(named(name).shape(), [1, expected.len() / 2, 2]);
            let got = named(name).as_slice::<f32>().unwrap();
            let near = got.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6);
            assert!(near, "{normalization:?}: {got:?} is not {expected:?}");
        }
        assert_eq!(named("desc1").shape(), [1, 1, 3]);
    }
    Ok(())
}

/// A 1 minus a cosine near 1 has no digits left for a small distance.
#[test]
fn distances_of_almost_equal_descriptors_are_exact() -> Result<()> {
    let same = unit_vectors(50, 128, 3);
    let matches = match_mutual_nearest(&same, &same, 0.9)?.matches;
    assert_eq!(matches.len(), 50);
    assert!(matches.iter().all(|m| m.distance == 0.0));

    // Turned by 1/1024: the chord is 2 sin(1/2048).
    let angle = 1.0f64 / 1024.0;
    let row = |angle: f64| [angle.cos() as f32, angle.sin() as f32, 0.0];
    let a = features(&[(0.0, 0.0)], &[row(0.0)], (9, 9));
    let b = features(&[(0.0, 0.0)], &[row(angle)], (9, 9));
    let distance = match_mutual_nearest(&a, &b, 0.9)?.matches[0].distance;
    let expected = 2.0 * (angle / 2.0).sin();
    assert!(
        (f64::from(distance) - expected).abs() < 1e-7,
        "{distance} {expected}"
    );
    Ok(())
}

/// 300 equal descriptors on both sides, spread over threads: the first ones
/// belong together, and nobody else is chosen by both.
#[test]
fn the_first_of_equal_descriptors_wins() -> Result<()> {
    let equal = features(&[(0.0, 0.0); 300], &[[0.0, 1.0, 0.0]; 300], (9, 9));
    let matches = match_mutual_nearest(&equal, &equal, -1.0)?.matches;
    let pairs: Vec<_> = matches.iter().map(|m| (m.query_idx, m.train_idx)).collect();
    assert_eq!(pairs, [(0, 0)]);
    Ok(())
}

/// Unit vectors from a fixed sequence of pseudo-random numbers.
fn unit_vectors(count: usize, len: usize, mut state: u64) -> ImageFeatures {
    let mut values = Vec::new();
    for _ in 0..count {
        let row: Vec<f32> = (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect();
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        values.extend(row.iter().map(|v| v / norm));
    }
    let keypoints = vec![cv_core::KeyPoint::new(0.0, 0.0); count];
    ImageFeatures::new(cv_core::KeyPoints { keypoints }, values, len, (9, 9)).unwrap()
}

#[test]
fn nearest_matches_are_those_of_an_exhaustive_search_on_any_number_of_threads() -> Result<()> {
    // 19 values: not a multiple of the eight that are added at once.
    let (left, right) = (unit_vectors(211, 19, 1), unit_vectors(157, 19, 2));
    let distance = |q: usize, t: usize| {
        let pairs = left.descriptor(q).iter().zip(right.descriptor(t));
        pairs
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let nearest = |count: usize, distance: &dyn Fn(usize) -> f64| {
        (0..count)
            .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .unwrap()
    };
    let expected: Vec<(usize, usize)> = (0..left.len())
        .map(|q| (q, nearest(right.len(), &|t| distance(q, t))))
        .filter(|&(q, t)| nearest(left.len(), &|q| distance(q, t)) == q)
        .collect();
    assert!(expected.len() > 50);

    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let found = pool
            .install(|| match_mutual_nearest(&left, &right, -1.0))?
            .matches;
        let pairs: Vec<_> = found
            .iter()
            .map(|m| (m.query_idx as usize, m.train_idx as usize))
            .collect();
        assert_eq!(pairs, expected);
        for m in &found {
            let truth = distance(m.query_idx as usize, m.train_idx as usize);
            assert!((f64::from(m.distance) - truth).abs() < 1e-5);
        }
        let near = pool
            .install(|| match_mutual_nearest(&left, &right, 0.6))?
            .matches;
        let limit = 0.8f64.sqrt(); // the distance at a similarity of 0.6
        let count = found
            .iter()
            .filter(|m| f64::from(m.distance) < limit)
            .count();
        assert!(
            near.len() == count && count > 0 && count < found.len(),
            "{count}"
        );
    }
    Ok(())
}
