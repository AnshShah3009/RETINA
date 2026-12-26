//! Faster versions of two of tract's operators, which took most of the time in
//! networks for local features.

use tract_linalg::multithread::par_chunks_mut;
use tract_onnx::prelude::*;
use tract_onnx::tract_core::internal::*;
use tract_onnx::tract_core::ops::nn::grid_sample::{GridSample, InterpolationMode, PaddingMode};
use tract_onnx::tract_core::ops::nn::{Softmax, SoftmaxKind};

/// Put the faster operators wherever they fit. To be called on a decluttered
/// model, because decluttering knows more about tract's own operators.
pub(super) fn replace_slow_operators(model: &mut TypedModel) -> TractResult<()> {
    for id in 0..model.nodes.len() {
        let node = model.node(id);
        let Some(&input) = node.inputs.first() else {
            continue;
        };
        let fact = model.outlet_fact(input)?;
        if fact.datum_type != DatumType::F32 {
            continue;
        }
        let faster: Box<dyn TypedOp> = if let Some(op) = node.op_as::<GridSample>() {
            let bilinear = op.mode == InterpolationMode::Bilinear;
            if !bilinear || op.padding_mode != PaddingMode::Zeros || fact.rank() != 4 {
                continue;
            }
            Box::new(BilinearSample {
                align_corners: op.align_corners,
            })
        } else if let Some(op) = node.op_as::<Softmax>() {
            match op.axes[..] {
                [axis] if axis + 1 < fact.rank() && op.kind == SoftmaxKind::Softmax => {
                    Box::new(ColumnSoftmax { axis })
                }
                _ => continue,
            }
        } else {
            continue;
        };
        TypedModelPatch::replace_single_op(model, node, &node.inputs, faster)?.apply(model)?;
    }
    Ok(())
}

/// The parts of an operator that say nothing about what it does.
macro_rules! stateless_operator {
    ($op:ty, $name:literal) => {
        impl Op for $op {
            fn name(&self) -> StaticName {
                $name.into()
            }

            fn as_typed(&self) -> Option<&dyn TypedOp> {
                Some(self)
            }
        }

        impl EvalOp for $op {
            fn eval(&self, _: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
                self.compute(inputs)
            }

            fn eval_out_of_plan(&self, inputs: TVec<TValue>) -> TractResult<Option<TVec<TValue>>> {
                self.compute(inputs).map(Some)
            }
        }
    };
}

/// Bilinear `GridSample` of images, zero outside. tract's version works for any
/// number of axes and allocates several times for every value.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BilinearSample {
    align_corners: bool,
}

stateless_operator!(BilinearSample, "BilinearSample");

impl BilinearSample {
    /// Where the four pixels around a position are in a plane, and their
    /// weights. A pixel outside gets a place that no plane has.
    fn corners(&self, x: f32, y: f32, width: usize, height: usize) -> [(usize, f32); 4] {
        let (w, h) = (width as f32, height as f32);
        let pixel = |v: f32, size: f32| match self.align_corners {
            true => (v + 1.0) / 2.0 * (size - 1.0),
            false => ((v + 1.0) * size - 1.0) / 2.0,
        };
        let (x, y) = (pixel(x, w), pixel(y, h));
        let (left, top) = (x.floor(), y.floor());
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(right, below)| {
            let (column, row) = (left + right, top + below);
            // False for NaN too.
            let inside = column >= 0.0 && column < w && row >= 0.0 && row < h;
            if !inside {
                return (usize::MAX, 0.0);
            }
            let wx = if right == 0.0 {
                left + 1.0 - x
            } else {
                x - left
            };
            let wy = if below == 0.0 { top + 1.0 - y } else { y - top };
            (row as usize * width + column as usize, wx * wy)
        })
    }

    fn compute(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (images, grid) = args_2!(inputs);
        let (batch, channels, height, width, rows, columns) = match (images.shape(), grid.shape()) {
            (&[n, c, h, w], &[grids, rows, columns, 2]) if grids == n => {
                (n, c, h, w, rows, columns)
            }
            (images, grid) => bail!("cannot sample {images:?} at {grid:?}"),
        };
        let grid = grid.cast_to::<f32>()?;
        let grid = grid.try_as_plain_ram()?;
        let (positions, _) = grid.as_slice::<f32>()?.as_chunks::<2>();
        let samples: Vec<_> = positions
            .iter()
            .map(|&[x, y]| self.corners(x, y, width, height))
            .collect();

        let (plane, count) = (height * width, rows * columns);
        let mut out = vec![0.0f32; batch * channels * count];
        if !out.is_empty() && plane > 0 {
            let images = images.try_as_plain_ram()?;
            let images = images.as_slice::<f32>()?;
            let work = 4 * out.len();
            par_chunks_mut(&mut out, count, work, |first, planes| {
                for (i, out) in (first..).zip(planes.chunks_exact_mut(count)) {
                    let image = &images[i * plane..][..plane];
                    let samples = &samples[i / channels * count..][..count];
                    for (out, corners) in out.iter_mut().zip(samples) {
                        *out = corners
                            .iter()
                            .filter_map(|&(at, weight)| Some(weight * image.get(at)?))
                            .sum();
                    }
                }
                Ok(())
            })?;
        }
        let shape = [batch, channels, rows, columns];
        Ok(tvec![Tensor::from_shape(&shape, &out)?.into()])
    }
}

impl TypedOp for BilinearSample {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let (images, grid) = (&inputs[0].shape, &inputs[1].shape);
        let shape = [&images[0], &images[1], &grid[1], &grid[2]].map(Clone::clone);
        Ok(tvec![f32::fact(shape)])
    }

    fn as_op(&self) -> &dyn Op {
        self
    }

    fn as_op_mut(&mut self) -> &mut dyn Op {
        self
    }
}

/// Softmax along an axis that is not the last. tract's version walks down one
/// column after the other, and every step misses the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ColumnSoftmax {
    axis: usize,
}

stateless_operator!(ColumnSoftmax, "ColumnSoftmax");

impl ColumnSoftmax {
    fn compute(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let mut tensor = args_1!(inputs).into_tensor();
        let columns: usize = tensor.shape()[self.axis + 1..].iter().product();
        let block = tensor.shape()[self.axis] * columns;
        if tensor.len() > 0 {
            let mut plain = tensor.try_as_plain_ram_mut()?;
            for block in plain.as_slice_mut::<f32>()?.chunks_exact_mut(block) {
                softmax_columns(block, columns)?;
            }
        }
        Ok(tvec![tensor.into()])
    }
}

/// Softmax of every column of a matrix with `columns` columns.
fn softmax_columns(matrix: &mut [f32], columns: usize) -> TractResult<()> {
    let size = matrix.len();
    let mut max = vec![f32::NEG_INFINITY; columns];
    for row in matrix.chunks_exact(columns) {
        max.iter_mut()
            .zip(row)
            .for_each(|(max, &v)| *max = max.max(v));
    }
    par_chunks_mut(matrix, columns, size, |_, rows| {
        for row in rows.chunks_exact_mut(columns) {
            row.iter_mut()
                .zip(&max)
                .for_each(|(v, max)| *v = (*v - max).exp());
        }
        Ok(())
    })?;
    let mut sum = vec![0.0f32; columns];
    for row in matrix.chunks_exact(columns) {
        sum.iter_mut().zip(row).for_each(|(sum, v)| *sum += v);
    }
    par_chunks_mut(matrix, columns, size, |_, rows| {
        for row in rows.chunks_exact_mut(columns) {
            row.iter_mut().zip(&sum).for_each(|(v, sum)| *v /= sum);
        }
        Ok(())
    })
}

impl TypedOp for ColumnSoftmax {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec![f32::fact(inputs[0].shape.clone())])
    }

    fn as_op(&self) -> &dyn Op {
        self
    }

    fn as_op_mut(&mut self) -> &mut dyn Op {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from -1 to 1 that look random but are always the same.
    fn noise(shape: &[usize], scale: f32) -> Tensor {
        let mut state = 7u64;
        let values = (0..shape.iter().product()).map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        });
        Tensor::from_shape(shape, &values.collect::<Vec<f32>>()).unwrap()
    }

    /// Outputs of a model with only this operator, before and after replacing
    /// it, and the name of the operator that replaced it.
    fn both(op: impl Into<Box<dyn TypedOp>>, inputs: &[&Tensor]) -> (Vec<f32>, Vec<f32>, String) {
        let mut model = TypedModel::default();
        let sources: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, t)| {
                model
                    .add_source(format!("in{i}"), f32::fact(t.shape()))
                    .unwrap()
            })
            .collect();
        let out = model.wire_node("op", op, &sources).unwrap();
        model.select_output_outlets(&out).unwrap();
        let run = |model: &TypedModel| {
            let inputs = inputs.iter().map(|&t| t.clone().into()).collect();
            let out = model.clone().into_runnable().unwrap().run(inputs).unwrap();
            let plain = out[0].try_as_plain_ram().unwrap();
            plain.as_slice::<f32>().unwrap().to_vec()
        };
        let before = run(&model);
        replace_slow_operators(&mut model).unwrap();
        let name = model.node(model.outputs[0].node).op.name().to_string();
        (before, run(&model), name)
    }

    fn grid_sample(align_corners: bool) -> Box<dyn TypedOp> {
        Box::new(GridSample {
            mode: InterpolationMode::Bilinear,
            padding_mode: PaddingMode::Zeros,
            align_corners,
        })
    }

    #[test]
    fn bilinear_samples_have_the_values_of_the_definition() {
        let image = Tensor::from_shape(&[1, 1, 2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        // The centre; the middle of the left edge; a corner pixel; far away.
        let grid = [
            0.0f32,
            0.0,
            -1.0,
            0.0,
            1.0,
            1.0,
            5.0,
            0.0,
            f32::MAX,
            f32::MIN,
        ];
        let grid = Tensor::from_shape(&[1, 1, 5, 2], &grid).unwrap();
        // -1 and 1 are the centres of the outer pixels, or their outer edges,
        // where half or three quarters of the weight lie outside.
        let cases = [
            (true, [3.5, 2.5, 6.0, 0.0, 0.0]),
            (false, [3.5, 1.25, 1.5, 0.0, 0.0]),
        ];
        for (align_corners, expected) in cases {
            let sample = BilinearSample { align_corners };
            let inputs = tvec![image.clone().into(), grid.clone().into()];
            let out = sample.compute(inputs).unwrap();
            let plain = out[0].try_as_plain_ram().unwrap();
            assert_eq!(plain.as_slice::<f32>().unwrap(), expected);
        }
    }

    #[test]
    fn a_bad_first_pixel_does_not_reach_samples_outside() {
        let image = Tensor::from_shape(&[1, 1, 1, 2], &[f32::NAN, 4.0]).unwrap();
        let grid = Tensor::from_shape(&[1, 1, 2, 2], &[9.0f32, 0.0, 1.0, 0.0]).unwrap();
        let sample = BilinearSample {
            align_corners: false,
        };
        let out = sample.compute(tvec![image.into(), grid.into()]).unwrap();
        // Far away, and halfway between the last pixel and the outside.
        let plain = out[0].try_as_plain_ram().unwrap();
        assert_eq!(plain.as_slice::<f32>().unwrap(), [0.0, 2.0]);
    }

    #[test]
    fn a_grid_for_another_number_of_images_is_an_error() {
        let (images, grid) = (noise(&[2, 1, 3, 3], 1.0), noise(&[1, 4, 4, 2], 1.0));
        let sample = BilinearSample {
            align_corners: true,
        };
        assert!(sample.compute(tvec![images.into(), grid.into()]).is_err());
    }

    #[test]
    fn bilinear_samples_are_those_of_tract() {
        let images = noise(&[2, 5, 13, 17], 1.0);
        let grid = noise(&[2, 31, 7, 2], 1.3);
        for align_corners in [false, true] {
            let (tract, ours, name) = both(grid_sample(align_corners), &[&images, &grid]);
            assert_eq!(name, "BilinearSample");
            assert_eq!(ours.len(), 2 * 5 * 31 * 7);
            for (a, b) in tract.iter().zip(&ours) {
                assert!((a - b).abs() < 1e-6, "{a} {b}");
            }
        }
    }

    #[test]
    fn softmax_down_the_columns_is_that_of_tract() {
        let softmax = |axis| -> Box<dyn TypedOp> {
            Box::new(Softmax {
                axes: tvec![axis],
                quant_output_dt: None,
                kind: SoftmaxKind::Softmax,
            })
        };
        let x = noise(&[3, 65, 40], 9.0);
        for axis in [0, 1] {
            let (tract, ours, name) = both(softmax(axis), &[&x]);
            assert_eq!(name, "ColumnSoftmax");
            for (a, b) in tract.iter().zip(&ours) {
                assert!((a - b).abs() < 2e-6, "{a} {b}");
            }
        }
        // Along the last axis tract is fast.
        assert_eq!(both(softmax(2), &[&x]).2, "Softmax");

        // 1, e and e^2 over their sum.
        let one = Tensor::from_shape(&[3, 1], &[1.0f32, 2.0, 3.0]).unwrap();
        let out = ColumnSoftmax { axis: 0 }
            .compute(tvec![one.into()])
            .unwrap();
        let plain = out[0].try_as_plain_ram().unwrap();
        let expected = [0.090_030_57, 0.244_728_48, 0.665_240_94];
        for (got, expected) in plain.as_slice::<f32>().unwrap().iter().zip(expected) {
            assert!((got - expected).abs() < 1e-7, "{got} {expected}");
        }
    }
}
