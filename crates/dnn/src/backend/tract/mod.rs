//! The default engine: tract, pure Rust, on the CPU.

mod operators;
mod windows;

use super::{InferenceBackend, LoadOptions, ModelSource};
use crate::tensor::{ElementType, NamedTensor, TensorData, TensorSpec, with_data};
use cv_core::{Error, Result};
use cv_runtime::device_registry::DeviceId;
use cv_runtime::executor::Executor as Workers;
use std::sync::Arc;
use tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::internal::{DimLike, SimplePlan, bail};

pub(crate) struct TractBackend {
    model: Arc<SimplePlan<TypedFact, Box<dyn TypedOp>>>,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    threads: Threads,
}

/// Where the work of a network is done.
enum Threads {
    /// In whichever rayon pool `run` is called from.
    Caller,
    One,
    /// They are started again in a forked process, which has none of them.
    Own(Workers),
}

impl Threads {
    fn executor(&self) -> Executor {
        match self {
            Self::Caller => Executor::RayonGlobal,
            Self::One => Executor::SingleThread,
            Self::Own(workers) => Executor::MultiThread(workers.pool()),
        }
    }
}

fn failed(what: &str) -> impl Fn(TractError) -> Error + '_ {
    // `{:#}` keeps the chain of causes; the outermost one alone says little.
    move |e| Error::RuntimeError(format!("{what}: {e:#}"))
}

fn element_type(dt: DatumType) -> Option<ElementType> {
    Some(match dt {
        DatumType::F32 => ElementType::F32,
        DatumType::F64 => ElementType::F64,
        // TDim is tract's own integer for shapes, which are i64 in ONNX.
        DatumType::I64 | DatumType::TDim => ElementType::I64,
        DatumType::I32 => ElementType::I32,
        DatumType::I8 => ElementType::I8,
        DatumType::U8 => ElementType::U8,
        DatumType::Bool => ElementType::Bool,
        _ => return None,
    })
}

fn spec(name: String, fact: &TypedFact) -> Result<TensorSpec> {
    let element_type = element_type(fact.datum_type).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{name:?} holds {:?} values, which cv-dnn does not support",
            fact.datum_type
        ))
    })?;
    let shape = fact.shape.iter().map(|d| d.to_usize().ok()).collect();
    Ok(TensorSpec {
        name,
        element_type,
        shape,
    })
}

impl TractBackend {
    pub(crate) fn load(source: ModelSource<'_>, options: &LoadOptions) -> Result<Self> {
        let threads =
            match options.threads {
                None => Threads::Caller,
                Some(1) => Threads::One,
                Some(n) => Threads::Own(Workers::new(DeviceId(0), n, "cv-dnn").map_err(|e| {
                    Error::RuntimeError(format!("Failed to start {n} threads: {e}"))
                })?),
            };
        let onnx = tract_onnx::onnx();
        let mut model = match source {
            ModelSource::File(path) => onnx.model_for_path(path),
            ModelSource::Bytes(mut bytes) => onnx.model_for_read(&mut bytes),
        }
        .map_err(failed("Failed to load ONNX model"))?;

        // Optimising renames nodes but keeps the order of inputs and outputs.
        let names = |outlets: &[OutletId]| -> Vec<String> {
            outlets
                .iter()
                .map(|&o| match model.outlet_label(o) {
                    Some(label) => label.to_owned(),
                    None => model.node(o.node).name.clone(),
                })
                .collect()
        };
        let input_names = names(&model.inputs);
        let output_names = names(&model.outputs);

        for (name, shape) in &options.input_shapes {
            let i = input_names.iter().position(|n| n == name).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "cannot fix the shape of {name:?}: the model's inputs are {input_names:?}"
                ))
            })?;
            let fact = model
                .input_fact(i)
                .map_err(failed("Failed to read an input"))?;
            let fact = fact.clone().with_shape(shape);
            model
                .set_input_fact(i, fact)
                .map_err(failed("Failed to fix an input shape"))?;
        }

        let mut model = model
            .into_typed()
            .map_err(failed("Failed to analyse ONNX model"))?;
        windows::fold_windows(&mut model).map_err(failed("Failed to simplify ONNX model"))?;
        let optimize = |mut model: TypedModel| {
            model.declutter()?;
            operators::replace_slow_operators(&mut model)?;
            model.optimize()?;
            Ok(model)
        };
        let model = optimize(model)
            .map_err(failed("Failed to optimize ONNX model"))?
            .into_runnable()
            .map_err(failed("Failed to create runnable ONNX model"))?;
        let specs = |names: Vec<String>, outlets: &[OutletId]| {
            names
                .into_iter()
                .zip(outlets)
                .map(|(name, &o)| {
                    let fact = model
                        .model()
                        .outlet_fact(o)
                        .map_err(failed("Failed to read the model's inputs and outputs"))?;
                    spec(name, fact)
                })
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            inputs: specs(input_names, &model.model().inputs)?,
            outputs: specs(output_names, &model.model().outputs)?,
            model,
            threads,
        })
    }
}

impl InferenceBackend for TractBackend {
    fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }

    fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    fn run(&self, inputs: &[&NamedTensor]) -> Result<Vec<NamedTensor>> {
        let mut inputs = inputs
            .iter()
            .map(|t| with_data!(t.data(), v => Tensor::from_shape(t.shape(), v)).map(TValue::from))
            .collect::<TractResult<TVec<_>>>()
            .map_err(failed("Failed to create an input tensor"))?;
        // `SimplePlan::run` would forget what the free dimensions stood for in
        // this run, and an output computed from a shape still refers to them.
        let forward = || {
            let mut state = self.model.spawn()?;
            state.run_reuse(&mut inputs)?;
            let outputs = state.outputs()?;
            let dims = std::mem::take(&mut state.turn_state.resolved_symbols);
            TractResult::Ok((outputs, dims))
        };
        let (outputs, dims) = multithread_tract_scope(self.threads.executor(), forward)
            .map_err(failed("Model forward pass failed"))?;
        self.outputs
            .iter()
            .zip(outputs)
            .map(|(spec, t)| {
                let data = values(&t, &dims).map_err(failed("Failed to read an output"))?;
                NamedTensor::new(&*spec.name, t.shape(), data)
            })
            .collect()
    }
}

fn values(t: &Tensor, dims: &SymbolValues) -> TractResult<TensorData> {
    fn copy<T: Datum + Copy>(t: &Tensor) -> TractResult<TensorData>
    where
        TensorData: From<Vec<T>>,
    {
        Ok(t.try_as_plain_ram()?.as_slice::<T>()?.to_vec().into())
    }
    match t.datum_type() {
        DatumType::F32 => copy::<f32>(t),
        DatumType::F64 => copy::<f64>(t),
        DatumType::I64 => copy::<i64>(t),
        DatumType::TDim => {
            let plain = t.try_as_plain_ram()?;
            let values = plain.as_slice::<TDim>()?.iter();
            let values = values.map(|d| d.eval_to_i64(dims));
            Ok(values.collect::<TractResult<Vec<i64>>>()?.into())
        }
        DatumType::I32 => copy::<i32>(t),
        DatumType::I8 => copy::<i8>(t),
        DatumType::U8 => copy::<u8>(t),
        DatumType::Bool => copy::<bool>(t),
        other => bail!("cv-dnn does not support {other:?} values"),
    }
}
