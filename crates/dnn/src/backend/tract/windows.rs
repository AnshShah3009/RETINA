//! Undoes how PyTorch exports `Tensor.unfold` to older ONNX opsets.
//!
//! Cutting an axis of 640 into 80 windows of 8 takes one `Reshape`. The
//! exporter writes 80 times `Slice`, `Transpose`, `Unsqueeze` instead, and a
//! `Concat`. tract moves each slice up through the slices before it, so two
//! unfolded axes become 80 x 80 slices: XFeat took a minute to load.

use tract_onnx::prelude::*;
use tract_onnx::tract_core::internal::{AxisOp, DimLike, tvec};
use tract_onnx::tract_core::ops::array::{Slice, StridedSlice, TypedConcat};
use tract_onnx::tract_core::ops::change_axes::perm_to_ops;

/// Replace every concatenation of equal, adjacent windows that cover an axis by
/// a reshape and a transposition.
pub(super) fn fold_windows(model: &mut TypedModel) -> TractResult<()> {
    simplify_slices(model)?;
    for node in 0..model.nodes.len() {
        let Some(split) = Split::find(model, node) else {
            continue;
        };
        let name = model.node(node).name.clone();
        let mut patch = TypedModelPatch::default();
        let mut wire = patch.tap_model(model, split.source)?;
        for (i, op) in split.ops().into_iter().enumerate() {
            wire = patch.wire_node(format!("{name}.windows{i}"), op, &[wire])?[0];
        }
        patch.shunt_outside(model, node.into(), wire)?;
        patch.apply(model)?;
    }
    Ok(())
}

/// ONNX slices arrive as `StridedSlice`, which reads its bounds from inputs. Let
/// tract turn those with constant bounds into the `Slice` it uses later on.
fn simplify_slices(model: &mut TypedModel) -> TractResult<()> {
    for id in 0..model.nodes.len() {
        let node = model.node(id);
        if !node.op_is::<StridedSlice>() {
            continue;
        }
        let bounds = node.inputs[1..].iter().map(|&i| model.outlet_fact(i));
        let constant = bounds.collect::<TractResult<Vec<_>>>()?;
        if constant.iter().all(|fact| fact.konst.is_some())
            && let Some(patch) = node.op.declutter(model, node)?
        {
            patch.apply(model)?;
        }
    }
    Ok(())
}

/// One window: a slice of `source` followed by operations that only move axes.
struct Window {
    source: OutletId,
    axis: usize,
    start: usize,
    end: usize,
    moves: Vec<AxisOp>,
}

impl Window {
    fn find(model: &TypedModel, mut outlet: OutletId) -> Option<Self> {
        let mut moves = Vec::new();
        loop {
            let node = model.node(outlet.node);
            if let Some(slice) = node.op_as::<Slice>() {
                moves.reverse();
                return Some(Self {
                    source: node.inputs[0],
                    axis: slice.axis,
                    start: slice.start.to_usize().ok()?,
                    end: slice.end.to_usize().ok()?,
                    moves,
                });
            }
            let op @ (AxisOp::Add(_) | AxisOp::Move(..)) = node.op_as::<AxisOp>()? else {
                return None;
            };
            moves.push(op.clone());
            outlet = node.inputs[0];
        }
    }
}

/// `count` windows of `size` that make up an axis of `source`.
struct Split {
    source: OutletId,
    axis: usize,
    count: usize,
    size: usize,
    /// For every axis of the result, its axis in the reshaped source.
    order: Vec<usize>,
}

impl Split {
    fn find(model: &TypedModel, node: usize) -> Option<Self> {
        let node = model.node(node);
        let concat = node.op_as::<TypedConcat>()?;
        let count = node.inputs.len();
        let first = Window::find(model, node.inputs[0])?;
        let size = first.end - first.start;
        for (i, &input) in node.inputs.iter().enumerate() {
            let window = Window::find(model, input)?;
            let same = window.source == first.source
                && window.axis == first.axis
                && window.moves == first.moves;
            if !same || window.start != i * size || window.end != (i + 1) * size {
                return None;
            }
        }
        let shape = &model.outlet_fact(first.source).ok()?.shape;
        if shape[first.axis].to_usize().ok()? != count * size {
            return None;
        }

        // Where each axis of a window comes from; the added one has no origin.
        let mut origins: Vec<Option<usize>> = (0..shape.rank()).map(Some).collect();
        for op in &first.moves {
            match *op {
                AxisOp::Add(at) => origins.insert(at, None),
                AxisOp::Move(from, to) => {
                    let origin = origins.remove(from);
                    origins.insert(to, origin);
                }
                _ => return None,
            }
        }
        let added = origins.iter().filter(|o| o.is_none()).count();
        if added != 1 || origins[concat.axis].is_some() {
            return None;
        }
        let order = origins
            .into_iter()
            .map(|origin| match origin {
                None => first.axis,
                Some(axis) if axis < first.axis => axis,
                Some(axis) => axis + 1,
            })
            .collect();
        Some(Self {
            source: first.source,
            axis: first.axis,
            count,
            size,
            order,
        })
    }

    fn ops(&self) -> Vec<AxisOp> {
        let whole = tvec![(self.count * self.size).to_dim()];
        let parts = tvec![self.count.to_dim(), self.size.to_dim()];
        std::iter::once(AxisOp::Reshape(self.axis, whole, parts))
            .chain(perm_to_ops(&self.order))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{Attr, FLOAT, Graph};

    /// `x.unfold(1, size, size)` of a `[2, count * size, 3]` tensor, as PyTorch
    /// writes it: the window goes to the last axis.
    fn unfold(starts: &[i64], size: i64, rows: i64) -> TypedModel {
        let mut graph = Graph::default()
            .input("x", FLOAT, &format!("2,{rows},3"))
            .ints("axis", &[1], &[1]);
        let mut windows = Vec::new();
        for (i, &start) in starts.iter().enumerate() {
            let n = |s: &str| format!("{s}{i}");
            graph = graph
                .ints(&n("start"), &[1], &[start])
                .ints(&n("end"), &[1], &[start + size])
                .node(
                    "Slice",
                    &["x", &n("start"), &n("end"), "axis"],
                    &[&n("slice")],
                    &[],
                )
                .node(
                    "Transpose",
                    &[&n("slice")],
                    &[&n("turned")],
                    &[Attr::Ints("perm", &[0, 2, 1])],
                )
                .node("Unsqueeze", &[&n("turned"), "axis"], &[&n("window")], &[]);
            windows.push(n("window"));
        }
        let windows: Vec<&str> = windows.iter().map(String::as_str).collect();
        let count = starts.len();
        let bytes = graph
            .node("Concat", &windows, &["y"], &[Attr::Int("axis", 1)])
            .output("y", FLOAT, &format!("2,{count},3,{size}"))
            .build();
        tract_onnx::onnx()
            .model_for_read(&mut &*bytes)
            .and_then(|m| m.into_typed())
            .expect("a valid model")
    }

    /// The slices that the output still needs.
    fn slices(model: &TypedModel) -> usize {
        let nodes = model.eval_order().unwrap();
        let is_slice = |&&n: &&usize| model.node(n).op_is::<Slice>();
        nodes.iter().filter(is_slice).count()
    }

    fn run(model: TypedModel, input: &Tensor) -> Vec<f32> {
        let output = model
            .into_runnable()
            .unwrap()
            .run(tvec![input.clone().into()])
            .unwrap();
        let plain = output[0].try_as_plain_ram().unwrap();
        plain.as_slice::<f32>().unwrap().to_vec()
    }

    #[test]
    fn windows_become_a_reshape_with_the_same_result() {
        let mut model = unfold(&[0, 4, 8], 4, 12);
        fold_windows(&mut model).unwrap();
        assert_eq!(slices(&model), 0);

        // The value of x[b, r, c] says where it came from.
        let value = |b, r, c| (100 * b + 10 * r + c) as f32;
        let mut x = Vec::new();
        for (b, r, c) in
            (0..2).flat_map(|b| (0..12).flat_map(move |r| (0..3).map(move |c| (b, r, c))))
        {
            x.push(value(b, r, c));
        }
        let y = run(model, &Tensor::from_shape(&[2, 12, 3], &x).unwrap());
        for (i, y) in y.into_iter().enumerate() {
            let (b, w, c, k) = (i / 36, i / 12 % 3, i / 4 % 3, i % 4);
            assert_eq!(y, value(b, 4 * w + k, c), "y[{b}, {w}, {c}, {k}]");
        }
    }

    /// With two axes behind the window, the order of the axes and its inverse
    /// differ.
    #[test]
    fn a_window_moves_past_several_axes() {
        let mut graph = Graph::default()
            .input("x", FLOAT, "2,6,3,5")
            .ints("axis", &[1], &[1]);
        for (i, start) in [0, 2, 4].into_iter().enumerate() {
            let n = |s: &str| format!("{s}{i}");
            graph = graph
                .ints(&n("start"), &[1], &[start])
                .ints(&n("end"), &[1], &[start + 2])
                .node(
                    "Slice",
                    &["x", &n("start"), &n("end"), "axis"],
                    &[&n("slice")],
                    &[],
                )
                .node(
                    "Transpose",
                    &[&n("slice")],
                    &[&n("turned")],
                    &[Attr::Ints("perm", &[0, 2, 3, 1])],
                )
                .node("Unsqueeze", &[&n("turned"), "axis"], &[&n("window")], &[]);
        }
        let bytes = graph
            .node(
                "Concat",
                &["window0", "window1", "window2"],
                &["y"],
                &[Attr::Int("axis", 1)],
            )
            .output("y", FLOAT, "2,3,3,5,2")
            .build();
        let mut model = tract_onnx::onnx()
            .model_for_read(&mut &*bytes)
            .and_then(|m| m.into_typed())
            .unwrap();
        fold_windows(&mut model).unwrap();
        assert_eq!(slices(&model), 0);

        let x: Vec<f32> = (0..180).map(|v| v as f32).collect();
        let y = run(model, &Tensor::from_shape(&[2, 6, 3, 5], &x).unwrap());
        for (i, y) in y.into_iter().enumerate() {
            let (b, w, r, c, k) = (i / 90, i / 30 % 3, i / 10 % 3, i / 2 % 5, i % 2);
            let from = ((b * 6 + 2 * w + k) * 3 + r) * 5 + c;
            assert_eq!(y, from as f32, "y[{b}, {w}, {r}, {c}, {k}]");
        }
    }

    #[test]
    fn windows_that_do_not_tile_the_axis_are_left_alone() {
        // Out of order, overlapping, and not reaching the end.
        for (starts, rows) in [([4, 0, 8], 12), ([0, 2, 4], 12), ([0, 4, 8], 13)] {
            let mut model = unfold(&starts, 4, rows);
            fold_windows(&mut model).unwrap();
            assert_eq!(slices(&model), 3, "{starts:?} of {rows}");
        }
    }
}
