//! ONNX Runtime, loaded at run time. Nothing links to it or downloads it.

use super::{Device, InferenceBackend, LoadOptions, ModelSource, npu_devices};
use crate::tensor::{ElementType, NamedTensor, TensorData, TensorSpec, with_data};
use cv_core::{Error, Result};
use ort::environment::Environment;
use ort::ep::{self, ArbitrarilyConfigurableExecutionProvider};
use ort::logging::LogLevel;
use ort::session::builder::SessionBuilder;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, TensorElementType, TensorRef, ValueType};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

pub(crate) struct OrtBackend {
    /// `ort` runs a session through `&mut`: its authors do not consider
    /// concurrent runs of one session safe.
    session: Mutex<Session>,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

/// The one library of this process, and where it came from.
static RUNTIME: Mutex<Option<(PathBuf, Environment)>> = Mutex::new(None);

/// `ort` panics when it has to find the library by itself and cannot, so every
/// use of it starts here, where the library is loaded explicitly.
fn environment(wanted: Option<&Path>) -> Result<Environment> {
    let mut runtime = RUNTIME.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((loaded, environment)) = &*runtime {
        return match wanted {
            Some(path) if path != loaded => Err(Error::InvalidInput(format!(
                "cannot load ONNX Runtime from {}: this process already uses {}",
                path.display(),
                loaded.display()
            ))),
            _ => Ok(environment.clone()),
        };
    }
    let path = wanted
        .map(Path::to_owned)
        .or_else(|| {
            let path = std::env::var_os("ORT_DYLIB_PATH")?;
            (!path.is_empty()).then(|| path.into())
        })
        .unwrap_or_else(|| {
            let (prefix, suffix) = (std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
            format!("{prefix}onnxruntime{suffix}").into()
        });
    // A path with folders means a file; a bare name goes to the system's search.
    let file = match path.components().count() {
        1 => path.clone(),
        _ => std::path::absolute(&path).unwrap_or_else(|_| path.clone()),
    };
    let environment = ort::init_from(&file)
        .map_err(|e| {
            Error::RuntimeError(format!(
                "cannot load ONNX Runtime: {e}. Install it, or give its path with \
                 LoadOptions::runtime_library or ORT_DYLIB_PATH"
            ))
        })?
        .with_name("cv-dnn")
        .with_telemetry(false)
        .build()
        .map_err(failed("cannot start ONNX Runtime"))?;
    *runtime = Some((path, environment.clone()));
    Ok(environment)
}

fn failed<E: Into<ort::Error>>(what: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::RuntimeError(format!("{what}: {}", e.into()))
}

fn commit(mut builder: SessionBuilder, source: ModelSource<'_>) -> ort::Result<Session> {
    match source {
        ModelSource::File(path) => builder.commit_from_file(path),
        ModelSource::Bytes(bytes) => builder.commit_from_memory(bytes),
    }
}

/// A session builder with the options and the device's provider in place.
fn builder(
    environment: &Environment,
    options: &LoadOptions,
    device: Device,
    dimensions: &[(String, i64)],
) -> ort::Result<SessionBuilder> {
    let mut builder = Session::builder(environment)?;
    if let Some(threads) = options.threads {
        builder = builder.with_intra_threads(threads)?;
    }
    for (name, size) in dimensions {
        builder = builder.with_dimension_override(name, *size)?;
    }
    fn configured<P: ArbitrarilyConfigurableExecutionProvider>(p: P, options: &LoadOptions) -> P {
        options
            .provider_options
            .iter()
            .fold(p, |p, (key, value)| p.with_arbitrary_config(key, value))
    }
    let provider = match device {
        Device::Cuda => configured(ep::CUDA::default(), options).build(),
        Device::Npu => configured(ep::Vitis::default(), options).build(),
        // Naming the CPU provider keeps ONNX Runtime from choosing another.
        Device::Cpu | Device::Auto => ep::CPU::default().build(),
    };
    Ok(builder.with_execution_providers([provider.error_on_failure()])?)
}

impl OrtBackend {
    /// `split` allows the processor to take single operators. Also returns
    /// whether the device runs all of them.
    pub(crate) fn load(
        source: ModelSource<'_>,
        options: &LoadOptions,
        device: Device,
        split: bool,
    ) -> Result<(Self, bool)> {
        let environment = environment(options.runtime_library.as_deref())?;
        let dimensions = free_dimensions(&environment, source, options)?;
        let build = || {
            builder(&environment, options, device, &dimensions).map_err(|e| {
                let hardware: Vec<_> = npu_devices().iter().map(ToString::to_string).collect();
                Error::RuntimeError(match (device, hardware.is_empty()) {
                    (Device::Npu, true) => format!("this machine has no NPU driver; {e}"),
                    (Device::Npu, false) => format!(
                        "found {}, but this ONNX Runtime cannot use it: {e}",
                        hardware.join(", ")
                    ),
                    _ => format!("ONNX Runtime has no {device:?} here: {e}"),
                })
            })
        };

        let mut complete = true;
        let session = if device == Device::Cpu {
            commit(build()?, source)
        } else {
            // ONNX Runtime hands operators to the processor without saying so.
            // Forbid that first, to learn whether the device can do it all.
            // Where the processor may help, failing this is no news for the log.
            let level = if split {
                LogLevel::Fatal
            } else {
                LogLevel::Warning
            };
            let strict = build()?
                .with_disable_cpu_fallback()
                .and_then(|builder| builder.with_log_level(level))
                .map_err(ort::Error::from)
                .and_then(|builder| commit(builder, source));
            match strict {
                Err(_) if split => {
                    complete = false;
                    commit(build()?, source)
                }
                strict => strict,
            }
        }
        .map_err(failed("ONNX Runtime cannot load the model"))?;

        let specs =
            |outlets: &[ort::value::Outlet]| outlets.iter().map(spec).collect::<Result<Vec<_>>>();
        let mut inputs = specs(session.inputs())?;
        // Dimensions without a name are still free for ONNX Runtime.
        for (name, shape) in &options.input_shapes {
            if let Some(input) = inputs.iter_mut().find(|i| i.name == *name) {
                input.shape = shape.iter().copied().map(Some).collect();
            }
        }
        let backend = Self {
            inputs,
            outputs: specs(session.outputs())?,
            session: Mutex::new(session),
        };
        Ok((backend, complete))
    }
}

/// The names of the free dimensions that `LoadOptions::input_shape` fixes, with
/// their sizes. ONNX Runtime fixes dimensions by name rather than by input, and
/// only a loaded model tells the names.
fn free_dimensions(
    environment: &Environment,
    source: ModelSource<'_>,
    options: &LoadOptions,
) -> Result<Vec<(String, i64)>> {
    if options.input_shapes.is_empty() {
        return Ok(Vec::new());
    }
    let model = Session::builder(environment)
        .and_then(|builder| {
            let cpu = ep::CPU::default().build();
            commit(builder.with_execution_providers([cpu])?, source)
        })
        .map_err(failed("ONNX Runtime cannot load the model"))?;
    let mut dimensions: Vec<(String, i64)> = Vec::new();
    for (name, wanted) in &options.input_shapes {
        let outlet = model.inputs().iter().find(|i| i.name() == name);
        let outlet = outlet.ok_or_else(|| {
            let names: Vec<_> = model.inputs().iter().map(|i| i.name()).collect();
            Error::InvalidInput(format!(
                "cannot fix the shape of {name:?}: the model's inputs are {names:?}"
            ))
        })?;
        if !spec(outlet)?.accepts(wanted) {
            return Err(Error::InvalidInput(format!(
                "shape {wanted:?} does not fit input {}",
                spec(outlet)?
            )));
        }
        if let ValueType::Tensor {
            shape,
            dimension_symbols,
            ..
        } = outlet.dtype()
        {
            for ((dim, symbol), &size) in shape.iter().zip(dimension_symbols.iter()).zip(wanted) {
                if *dim >= 0 || symbol.is_empty() {
                    continue;
                }
                let size = size as i64;
                match dimensions.iter().find(|(s, _)| s == symbol) {
                    Some((_, other)) if *other != size => {
                        return Err(Error::InvalidInput(format!(
                            "the shapes given for the inputs set dimension {symbol:?} to both \
                             {other} and {size}"
                        )));
                    }
                    Some(_) => {}
                    None => dimensions.push((symbol.clone(), size)),
                }
            }
        }
    }
    Ok(dimensions)
}

fn spec(outlet: &ort::value::Outlet) -> Result<TensorSpec> {
    let unsupported = |what: &dyn std::fmt::Debug| {
        Error::InvalidInput(format!(
            "{:?} holds {what:?} values, which cv-dnn does not support",
            outlet.name()
        ))
    };
    let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
        return Err(unsupported(outlet.dtype()));
    };
    let element_type = match ty {
        TensorElementType::Float32 => ElementType::F32,
        TensorElementType::Float64 => ElementType::F64,
        TensorElementType::Int64 => ElementType::I64,
        TensorElementType::Int32 => ElementType::I32,
        TensorElementType::Int8 => ElementType::I8,
        TensorElementType::Uint8 => ElementType::U8,
        TensorElementType::Bool => ElementType::Bool,
        other => return Err(unsupported(other)),
    };
    Ok(TensorSpec {
        name: outlet.name().to_owned(),
        element_type,
        shape: shape.iter().map(|&d| usize::try_from(d).ok()).collect(),
    })
}

fn values(value: &DynValue, element_type: ElementType) -> ort::Result<(Vec<usize>, TensorData)> {
    fn copy<T>(value: &DynValue) -> ort::Result<(Vec<usize>, TensorData)>
    where
        T: ort::value::PrimitiveTensorElementType + Copy,
        TensorData: From<Vec<T>>,
    {
        let (shape, values) = value.try_extract_tensor::<T>()?;
        let shape = shape.iter().map(|&d| d as usize).collect();
        Ok((shape, values.to_vec().into()))
    }
    match element_type {
        ElementType::F32 => copy::<f32>(value),
        ElementType::F64 => copy::<f64>(value),
        ElementType::I64 => copy::<i64>(value),
        ElementType::I32 => copy::<i32>(value),
        ElementType::I8 => copy::<i8>(value),
        ElementType::U8 => copy::<u8>(value),
        ElementType::Bool => copy::<bool>(value),
    }
}

impl InferenceBackend for OrtBackend {
    fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }

    fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    fn run(&self, inputs: &[&NamedTensor]) -> Result<Vec<NamedTensor>> {
        let feed = inputs
            .iter()
            .map(|t| {
                with_data!(t.data(), v => {
                    TensorRef::from_array_view((t.shape(), v.as_slice())).map(SessionInputValue::from)
                })
            })
            .collect::<ort::Result<Vec<_>>>()
            .map_err(failed("cannot pass an input to ONNX Runtime"))?;
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let outputs = session
            .run(feed.as_slice())
            .map_err(failed("Model forward pass failed"))?;
        self.outputs
            .iter()
            .map(|spec| {
                let value = outputs.get(&spec.name).ok_or_else(|| {
                    Error::RuntimeError(format!("ONNX Runtime gave no output {:?}", spec.name))
                })?;
                let (shape, data) = values(value, spec.element_type)
                    .map_err(failed("cannot read an output of ONNX Runtime"))?;
                NamedTensor::new(&*spec.name, shape, data)
            })
            .collect()
    }
}
