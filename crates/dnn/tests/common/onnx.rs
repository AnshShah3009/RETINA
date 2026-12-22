//! A small ONNX writer, so that tests need no model files and no Python.
//!
//! Dimensions are written as `"1,3,224,224"`; a word such as `"N,4"` is a
//! symbolic dimension, `"?,4"` leaves one without a name, and `""` is a scalar.
#![allow(dead_code)]

pub const FLOAT: i64 = 1;
pub const UINT8: i64 = 2;
pub const INT8: i64 = 3;
pub const INT32: i64 = 6;
pub const INT64: i64 = 7;
pub const BOOL: i64 = 9;
pub const DOUBLE: i64 = 11;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn int(field: u64, v: i64, out: &mut Vec<u8>) {
    varint(field << 3, out);
    varint(v as u64, out);
}

fn bytes(field: u64, b: &[u8], out: &mut Vec<u8>) {
    varint(field << 3 | 2, out);
    varint(b.len() as u64, out);
    out.extend_from_slice(b);
}

pub enum Attr<'a> {
    Int(&'a str, i64),
    Ints(&'a str, &'a [i64]),
    Float(&'a str, f32),
}

#[derive(Default)]
pub struct Graph {
    nodes: Vec<u8>,
    initializers: Vec<u8>,
    inputs: Vec<u8>,
    outputs: Vec<u8>,
}

fn value_info(name: &str, element: i64, dims: &str) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims.split(',').filter(|d| !d.is_empty()) {
        let mut dim = Vec::new();
        match d.parse::<i64>() {
            Ok(v) => int(1, v, &mut dim),
            Err(_) if d == "?" => {}
            Err(_) => bytes(2, d.as_bytes(), &mut dim),
        }
        bytes(1, &dim, &mut shape);
    }
    let mut tensor = Vec::new();
    int(1, element, &mut tensor);
    bytes(2, &shape, &mut tensor);
    let mut ty = Vec::new();
    bytes(1, &tensor, &mut ty);
    let mut info = Vec::new();
    bytes(1, name.as_bytes(), &mut info);
    bytes(2, &ty, &mut info);
    info
}

impl Graph {
    pub fn input(mut self, name: &str, element: i64, dims: &str) -> Self {
        bytes(11, &value_info(name, element, dims), &mut self.inputs);
        self
    }

    pub fn output(mut self, name: &str, element: i64, dims: &str) -> Self {
        bytes(12, &value_info(name, element, dims), &mut self.outputs);
        self
    }

    pub fn node(mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Attr]) -> Self {
        let mut node = Vec::new();
        for i in inputs {
            bytes(1, i.as_bytes(), &mut node);
        }
        for o in outputs {
            bytes(2, o.as_bytes(), &mut node);
        }
        bytes(3, format!("{op}_{}", outputs[0]).as_bytes(), &mut node);
        bytes(4, op.as_bytes(), &mut node);
        for attr in attrs {
            let mut a = Vec::new();
            match attr {
                Attr::Int(name, v) => {
                    bytes(1, name.as_bytes(), &mut a);
                    int(3, *v, &mut a);
                    int(20, 2, &mut a);
                }
                Attr::Ints(name, v) => {
                    bytes(1, name.as_bytes(), &mut a);
                    for v in *v {
                        int(8, *v, &mut a);
                    }
                    int(20, 7, &mut a);
                }
                Attr::Float(name, v) => {
                    bytes(1, name.as_bytes(), &mut a);
                    varint(2 << 3 | 5, &mut a);
                    a.extend_from_slice(&v.to_le_bytes());
                    int(20, 1, &mut a);
                }
            }
            bytes(5, &a, &mut node);
        }
        bytes(1, &node, &mut self.nodes);
        self
    }

    /// A constant from its little-endian bytes.
    pub fn constant(mut self, name: &str, element: i64, dims: &[i64], raw: &[u8]) -> Self {
        let mut tensor = Vec::new();
        for d in dims {
            int(1, *d, &mut tensor);
        }
        int(2, element, &mut tensor);
        bytes(8, name.as_bytes(), &mut tensor);
        bytes(9, raw, &mut tensor);
        bytes(5, &tensor, &mut self.initializers);
        self
    }

    pub fn floats(self, name: &str, dims: &[i64], values: &[f32]) -> Self {
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.constant(name, FLOAT, dims, &raw)
    }

    pub fn ints(self, name: &str, dims: &[i64], values: &[i64]) -> Self {
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.constant(name, INT64, dims, &raw)
    }

    pub fn build(self) -> Vec<u8> {
        let mut graph = self.nodes;
        bytes(2, b"g", &mut graph);
        graph.extend(self.initializers);
        graph.extend(self.inputs);
        graph.extend(self.outputs);
        let mut opset = Vec::new();
        int(2, 13, &mut opset);
        let mut model = Vec::new();
        int(1, 7, &mut model); // ir_version
        bytes(7, &graph, &mut model);
        bytes(8, &opset, &mut model);
        model
    }
}

/// `y = x`, with the same shape on both sides.
pub fn identity(dims: &str) -> Vec<u8> {
    Graph::default()
        .input("x", FLOAT, dims)
        .output("y", FLOAT, dims)
        .node("Identity", &["x"], &["y"], &[])
        .build()
}
