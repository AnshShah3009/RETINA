//! What runs a network, and the options that choose it.

mod npu;
#[cfg(feature = "ort")]
mod ort;
mod tract;

pub use npu::{NpuDevice, npu_devices};

use crate::tensor::{NamedTensor, TensorSpec};
use cv_core::{Error, Result};
use std::path::{Path, PathBuf};

/// A loaded network. `run` gets every input exactly once, checked against
/// `inputs` and in that order.
pub(crate) trait InferenceBackend: Send + Sync {
    fn inputs(&self) -> &[TensorSpec];
    fn outputs(&self) -> &[TensorSpec];
    fn run(&self, inputs: &[&NamedTensor]) -> Result<Vec<NamedTensor>>;
}

/// Where a model comes from.
#[derive(Clone, Copy)]
pub(crate) enum ModelSource<'a> {
    File(&'a Path),
    Bytes(&'a [u8]),
}

/// Where a network runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Device {
    /// The processor.
    #[default]
    Cpu,
    /// An Nvidia GPU, through ONNX Runtime. RETINA cannot split this work into
    /// short slices as it does its own, so a slow network holds up a desktop that
    /// the same GPU draws.
    ///
    /// Nvidia's library rounds the inputs of convolutions to 10 bits on GPUs
    /// that have TF32, which changes outputs by a few parts in 10,000. Set the
    /// environment variable `NVIDIA_TF32_OVERRIDE=0` for full precision.
    Cuda,
    /// A neural processing unit, through ONNX Runtime. Only AMD's Ryzen AI
    /// units (the VitisAI provider) are supported, and they need AMD's own
    /// build of ONNX Runtime.
    Npu,
    /// CUDA when it works, the processor otherwise. An NPU is never chosen
    /// without being asked for.
    Auto,
}

/// The library that runs a network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Engine {
    /// tract: pure Rust, always there, processor only.
    Tract,
    /// ONNX Runtime, loaded from the system when it is first used. Needs the
    /// `ort` feature of this crate.
    OnnxRuntime,
}

/// What to do when the requested device cannot run the whole network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fallback {
    /// Run on the processor whatever the device cannot: some operators, or the
    /// whole network. [`SessionReport`] tells which, and a warning is logged.
    #[default]
    Allow,
    /// Fail to load instead.
    Deny,
}

/// How to load a model. The default is what [`crate::DnnNet::load`] does: tract,
/// on the processor.
///
/// ```
/// use cv_dnn::{Device, Fallback, LoadOptions};
///
/// // A model exported with a free batch size, pinned to batches of 8, that
/// // has to run on the GPU.
/// let options = LoadOptions::new()
///     .input_shape("images", [8, 3, 640, 640])
///     .device(Device::Cuda)
///     .fallback(Fallback::Deny);
/// # let _ = options;
/// ```
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    input_shapes: Vec<(String, Vec<usize>)>,
    threads: Option<usize>,
    device: Device,
    engine: Option<Engine>,
    fallback: Fallback,
    #[cfg_attr(not(feature = "ort"), allow(dead_code))]
    runtime_library: Option<PathBuf>,
    #[cfg_attr(not(feature = "ort"), allow(dead_code))]
    provider_options: Vec<(String, String)>,
}

impl LoadOptions {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Fix the shape of one input.
    ///
    /// Models exported with free dimensions run without this, but a fixed shape
    /// lets the engine plan ahead, and some models only load with one.
    pub fn input_shape(mut self, input: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        self.input_shapes.push((input.into(), shape.into()));
        self
    }

    /// Run the network on `threads` threads of its own.
    ///
    /// Without this, tract uses the rayon pool that [`crate::DnnNet::run`] is
    /// called from, so `ResourceGroup::run(|| net.run(..))` keeps it on the
    /// threads of that group. ONNX Runtime starts one thread per core. The
    /// outputs of tract do not depend on the thread count. Zero counts as one.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    /// Where to run. The processor by default.
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Which library runs the network. By default tract does on the processor
    /// and ONNX Runtime does everywhere else.
    pub fn engine(mut self, engine: Engine) -> Self {
        self.engine = Some(engine);
        self
    }

    /// What to do when the device cannot run the whole network.
    pub fn fallback(mut self, fallback: Fallback) -> Self {
        self.fallback = fallback;
        self
    }

    /// The ONNX Runtime library file to load, version 1.22 or later.
    ///
    /// Without this, the `ORT_DYLIB_PATH` environment variable names it, and
    /// failing that the system's library search finds it. A process can only
    /// load one: asking for a second is an error.
    pub fn runtime_library(mut self, path: impl Into<PathBuf>) -> Self {
        self.runtime_library = Some(path.into());
        self
    }

    /// Pass a setting to ONNX Runtime's provider for the device, such as
    /// `device_id` or `gpu_mem_limit` for CUDA, and `config_file` or
    /// `cache_dir` for AMD's NPU.
    pub fn provider_option(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.provider_options.push((key.into(), value.into()));
        self
    }
}

/// What a network really runs on. See [`crate::DnnNet::report`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SessionReport {
    /// The device that was asked for.
    pub requested: Device,
    /// The device in use; never [`Device::Auto`].
    pub device: Device,
    /// The library in use.
    pub engine: Engine,
    /// False when ONNX Runtime left at least one operator to the processor,
    /// because the device's provider does not implement it or prefers not to
    /// run it. It does not say how many, and that can be all of them.
    pub all_operators_on_device: bool,
    /// Why the network does not run on the requested device, or not with the
    /// requested engine.
    pub fallback_reason: Option<String>,
}

type Loaded = (Box<dyn InferenceBackend>, bool);

/// Load a model with the first engine and device that the options allow.
pub(crate) fn open(
    source: ModelSource<'_>,
    options: &LoadOptions,
) -> Result<(Box<dyn InferenceBackend>, SessionReport)> {
    select(options, |engine, device, split| match engine {
        Engine::Tract => {
            let backend = tract::TractBackend::load(source, options)?;
            Ok((Box::new(backend) as Box<dyn InferenceBackend>, true))
        }
        Engine::OnnxRuntime => load_onnx_runtime(source, options, device, split),
    })
}

#[cfg(feature = "ort")]
fn load_onnx_runtime(
    source: ModelSource<'_>,
    options: &LoadOptions,
    device: Device,
    split: bool,
) -> Result<Loaded> {
    let (backend, complete) = ort::OrtBackend::load(source, options, device, split)?;
    Ok((Box::new(backend), complete))
}

#[cfg(not(feature = "ort"))]
fn load_onnx_runtime(_: ModelSource<'_>, _: &LoadOptions, _: Device, _: bool) -> Result<Loaded> {
    Err(Error::RuntimeError(
        "cv-dnn was built without its `ort` feature, so it cannot use ONNX Runtime".into(),
    ))
}

/// The selection policy. `load` gets an engine, a device, and whether the
/// processor may take single operators; it returns the network and whether the
/// device runs all of it.
fn select(
    options: &LoadOptions,
    mut load: impl FnMut(Engine, Device, bool) -> Result<Loaded>,
) -> Result<(Box<dyn InferenceBackend>, SessionReport)> {
    use Engine::{OnnxRuntime, Tract};
    let mut candidates = match (options.device, options.engine) {
        (Device::Cpu | Device::Auto, Some(Tract)) | (Device::Cpu, None) => {
            vec![(Tract, Device::Cpu)]
        }
        (device, Some(Tract)) => {
            return Err(Error::InvalidInput(format!(
                "tract only runs on the processor, not on {device:?}"
            )));
        }
        (Device::Auto, None) => vec![(OnnxRuntime, Device::Cuda), (Tract, Device::Cpu)],
        (Device::Auto, Some(_)) => vec![(OnnxRuntime, Device::Cuda), (OnnxRuntime, Device::Cpu)],
        (device, _) => vec![(OnnxRuntime, device)],
    };
    if options.fallback == Fallback::Allow && !candidates.contains(&(Tract, Device::Cpu)) {
        candidates.push((Tract, Device::Cpu));
    }
    let split = options.fallback == Fallback::Allow || options.device == Device::Auto;

    let mut reasons = Vec::new();
    let alone = candidates.len() == 1;
    for (engine, device) in candidates {
        match load(engine, device, split) {
            Ok((backend, all_operators_on_device)) => {
                let fallback_reason = (!reasons.is_empty()).then(|| reasons.join("; "));
                // `Auto` did what it promised; anything else is worth a warning.
                if options.device != Device::Auto {
                    if let Some(reason) = &fallback_reason {
                        tracing::warn!("network runs on {engine:?} {device:?} instead: {reason}");
                    } else if !all_operators_on_device {
                        tracing::warn!("{device:?} leaves some operators to the processor");
                    }
                }
                let report = SessionReport {
                    requested: options.device,
                    device,
                    engine,
                    all_operators_on_device,
                    fallback_reason,
                };
                return Ok((backend, report));
            }
            Err(e) if alone => return Err(e),
            Err(e) => reasons.push(format!("{engine:?} on {device:?}: {e}")),
        }
    }
    Err(Error::RuntimeError(format!(
        "nothing could load the network: {}",
        reasons.join("; ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Engine::{OnnxRuntime, Tract};

    struct Fake;
    impl InferenceBackend for Fake {
        fn inputs(&self) -> &[TensorSpec] {
            &[]
        }
        fn outputs(&self) -> &[TensorSpec] {
            &[]
        }
        fn run(&self, _: &[&NamedTensor]) -> Result<Vec<NamedTensor>> {
            Ok(Vec::new())
        }
    }

    /// Load when only `working` works. Returns the outcome and what was tried.
    fn load_with(
        options: LoadOptions,
        working: &[(Engine, Device)],
    ) -> (Result<SessionReport>, Vec<(Engine, Device, bool)>) {
        let mut tried = Vec::new();
        let result = select(&options, |engine, device, split| {
            tried.push((engine, device, split));
            if working.contains(&(engine, device)) {
                Ok((Box::new(Fake), true))
            } else {
                Err(Error::RuntimeError(format!("no {device:?} here")))
            }
        });
        (result.map(|(_, report)| report), tried)
    }

    const TRACT: (Engine, Device) = (Tract, Device::Cpu);

    #[test]
    fn the_default_is_tract_and_nothing_else_is_tried() {
        let (report, tried) = load_with(LoadOptions::new(), &[TRACT]);
        let report = report.unwrap();
        assert_eq!((report.engine, report.device), TRACT);
        assert_eq!(report.fallback_reason, None);
        assert_eq!(tried, [(Tract, Device::Cpu, true)]);
    }

    #[test]
    fn a_missing_device_falls_back_and_says_why() {
        for device in [Device::Cuda, Device::Npu] {
            let (report, _) = load_with(LoadOptions::new().device(device), &[TRACT]);
            let report = report.unwrap();
            assert_eq!(report.requested, device);
            assert_eq!((report.engine, report.device), TRACT);
            let reason = report.fallback_reason.unwrap();
            assert!(reason.contains(&format!("no {device:?} here")), "{reason}");
        }
    }

    #[test]
    fn deny_turns_a_missing_device_into_an_error() {
        let options = LoadOptions::new()
            .device(Device::Npu)
            .fallback(Fallback::Deny);
        let (report, tried) = load_with(options, &[TRACT]);
        assert!(report.unwrap_err().to_string().contains("no Npu here"));
        // Nor may the processor take single operators.
        assert_eq!(tried, [(OnnxRuntime, Device::Npu, false)]);
    }

    #[test]
    fn auto_prefers_cuda_and_never_tries_the_npu() {
        let cuda = (OnnxRuntime, Device::Cuda);
        let auto = LoadOptions::new().device(Device::Auto);
        let (report, _) = load_with(auto.clone(), &[cuda, TRACT]);
        assert_eq!(report.unwrap().device, Device::Cuda);

        for fallback in [Fallback::Allow, Fallback::Deny] {
            let (report, tried) = load_with(auto.clone().fallback(fallback), &[TRACT]);
            let report = report.unwrap();
            assert_eq!((report.engine, report.device), TRACT);
            assert!(report.fallback_reason.unwrap().contains("no Cuda here"));
            assert!(tried.iter().all(|t| t.1 != Device::Npu));
        }
    }

    #[test]
    fn a_chosen_engine_is_tried_first_on_the_processor_too() {
        let ort = LoadOptions::new().engine(OnnxRuntime);
        let (report, _) = load_with(ort.clone(), &[(OnnxRuntime, Device::Cpu), TRACT]);
        assert_eq!(report.unwrap().engine, OnnxRuntime);
        let (report, _) = load_with(ort.clone().fallback(Fallback::Deny), &[TRACT]);
        assert!(report.is_err());
        let (report, _) = load_with(ort.device(Device::Auto), &[(OnnxRuntime, Device::Cpu)]);
        assert_eq!(report.unwrap().device, Device::Cpu);
    }

    #[test]
    fn tract_on_a_gpu_is_a_contradiction() {
        let options = LoadOptions::new().engine(Tract).device(Device::Cuda);
        assert!(matches!(
            load_with(options, &[TRACT]).0,
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn when_nothing_works_the_error_lists_every_attempt() {
        let (report, _) = load_with(LoadOptions::new().device(Device::Cuda), &[]);
        let error = report.unwrap_err().to_string();
        assert!(
            error.contains("no Cuda here") && error.contains("no Cpu here"),
            "{error}"
        );
    }
}
