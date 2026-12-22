//! Networks of realistic size with made-up weights, for timing and for
//! comparing engines. The speed of a convolution does not depend on its weights.
#![allow(dead_code)]

use super::onnx::{Attr, FLOAT, Graph};

/// Small deterministic weights with mean zero, scaled so activations keep
/// their size from layer to layer.
fn weights(n: usize, fan_in: i64, seed: &mut u32) -> Vec<f32> {
    let scale = (6.0 / fan_in as f32).sqrt();
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

struct Net {
    graph: Graph,
    seed: u32,
    layers: usize,
}

impl Net {
    fn conv(mut self, from: &str, to: &str, shape: [i64; 4], stride: i64, group: i64) -> Self {
        let [out, input_per_group, k, _] = shape;
        let name = format!("w{}", self.layers);
        let n = shape.iter().product::<i64>() as usize;
        let w = weights(n, input_per_group * k * k, &mut self.seed);
        let bias = vec![0.01; out as usize];
        self.graph = self
            .graph
            .floats(&name, &shape, &w)
            .floats(&format!("{name}b"), &[out], &bias)
            .node(
                "Conv",
                &[from, &name, &format!("{name}b")],
                &[to],
                &[
                    Attr::Ints("kernel_shape", &[k, k]),
                    Attr::Ints("strides", &[stride, stride]),
                    Attr::Ints("pads", &[k / 2; 4]),
                    Attr::Int("group", group),
                ],
            );
        self.layers += 1;
        self
    }

    fn relu(mut self, from: &str, to: &str) -> Self {
        self.graph = self.graph.node("Relu", &[from], &[to], &[]);
        self
    }

    fn classifier(mut self, from: &str, channels: i64) -> Vec<u8> {
        let w = weights((channels * 1000) as usize, channels, &mut self.seed);
        self.graph
            .floats("fc", &[channels, 1000], &w)
            .node("GlobalAveragePool", &[from], &["pooled"], &[])
            .node("Flatten", &["pooled"], &["flat"], &[])
            .node("Gemm", &["flat", "fc"], &["scores"], &[])
            .output("scores", FLOAT, "1,1000")
            .build()
    }
}

/// ResNet-18 for 224x224 images, with batch normalisation already folded into
/// the convolutions.
pub fn resnet18() -> Vec<u8> {
    let graph = Graph::default().input("image", FLOAT, "1,3,224,224");
    let mut net = Net {
        graph,
        seed: 1,
        layers: 0,
    }
    .conv("image", "stem", [64, 3, 7, 7], 2, 1)
    .relu("stem", "stem_relu");
    net.graph = net.graph.node(
        "MaxPool",
        &["stem_relu"],
        &["x0"],
        &[
            Attr::Ints("kernel_shape", &[3, 3]),
            Attr::Ints("strides", &[2, 2]),
            Attr::Ints("pads", &[1; 4]),
        ],
    );
    let (mut x, mut channels) = ("x0".to_owned(), 64);
    for block in 0..8i64 {
        let out = 64 << (block / 2);
        let stride = if out == channels { 1 } else { 2 };
        let n = |s: &str| format!("b{block}_{s}");
        net = net
            .conv(&x, &n("c1"), [out, channels, 3, 3], stride, 1)
            .relu(&n("c1"), &n("r1"))
            .conv(&n("r1"), &n("c2"), [out, out, 3, 3], 1, 1);
        if stride == 2 {
            net = net.conv(&x, &n("skip"), [out, channels, 1, 1], 2, 1);
            x = n("skip");
        }
        net.graph = net.graph.node("Add", &[&n("c2"), &x], &[&n("sum")], &[]);
        net = net.relu(&n("sum"), &n("out"));
        x = n("out");
        channels = out;
    }
    net.classifier(&x, 512)
}

/// Depthwise-separable convolutions, laid out like MobileNet v1.
pub fn mobilenet() -> Vec<u8> {
    let graph = Graph::default().input("image", FLOAT, "1,3,224,224");
    let mut net = Net {
        graph,
        seed: 2,
        layers: 0,
    }
    .conv("image", "stem", [32, 3, 3, 3], 2, 1)
    .relu("stem", "x0");
    let mut x = "x0".to_owned();
    let mut channels = 32;
    let layers = [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)]
        .into_iter()
        .chain([(512, 1); 5])
        .chain([(1024, 2), (1024, 1)]);
    for (i, (out, stride)) in layers.enumerate() {
        let n = |s: &str| format!("m{i}_{s}");
        net = net
            .conv(&x, &n("dw"), [channels, 1, 3, 3], stride, channels)
            .relu(&n("dw"), &n("dwr"))
            .conv(&n("dwr"), &n("pw"), [out, channels, 1, 1], 1, 1)
            .relu(&n("pw"), &n("out"));
        x = n("out");
        channels = out;
    }
    net.classifier(&x, 1024)
}
