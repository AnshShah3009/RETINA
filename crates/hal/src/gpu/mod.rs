use crate::context::{
    BorderMode, ColorConversion, ComputeContext, MorphologyType, StereoMatchParams,
    TemplateMatchMethod, ThresholdType, WarpType,
};
use crate::{BackendType, DeviceId, SubmissionIndex};
use cv_core::{Tensor, storage::Storage};
use futures::executor::block_on;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::util::DeviceExt;
use wgpu::{Backends, Device, Instance, PowerPreference, Queue, RequestAdapterOptions};

#[cfg(target_os = "linux")]
pub(crate) mod exit;
mod launch;
pub(crate) mod pacing;
mod slice_shader;

pub use launch::KernelBatch;
pub use pacing::{ComputeKernel, LaunchReport};
use pacing::{KernelCost, Pacer};

static GLOBAL_CONTEXT: OnceLock<crate::Result<GpuContext>> = OnceLock::new();
/// Serializes first-time global init without holding a lock across `.await`.
static GLOBAL_INIT_LOCK: Mutex<()> = Mutex::new(());
static NEXT_GPU_ID: AtomicU32 = AtomicU32::new(1);

/// Which adapter to initialise the global context on.
///
/// `GpuContext::new` and `init_global` take what wgpu picks as the fastest
/// default adapter, which on a machine with more than one GPU is not
/// controllable — a discrete GPU and an integrated one are both present,
/// and results then depend on enumeration order. This makes the choice
/// explicit so a run can be pinned to a named device and reproduced.
///
/// Selection is by substring of the adapter name, matched
/// case-insensitively; a name that matches nothing is an error rather than a
/// silent fallback, so a typo cannot quietly measure the wrong device.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DeviceSelector {
    /// The fastest GPU: a discrete one if there is any, so that the GPU which
    /// draws the desktop is not chosen just for being listed first.
    #[default]
    Default,
    /// A discrete GPU.
    Discrete,
    /// An integrated GPU.
    Integrated,
    /// The first adapter whose name contains this substring.
    NameContains(String),
    /// The n-th adapter in enumeration order (0-based).
    Index(usize),
}

/// Opens the given backends. OpenGL is asked for only if the others have no GPU: NVIDIA's driver
/// 620.85 on Linux sometimes never came back from closing it, although it was not used.
fn instance_of(backends: Backends) -> Instance {
    Instance::new(wgpu::InstanceDescriptor {
        backends,
        // Conservative, to avoid driver panics on integrated GPUs.
        flags: wgpu::InstanceFlags::default()
            .difference(wgpu::InstanceFlags::DEBUG | wgpu::InstanceFlags::VALIDATION),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

/// Whether it is more than a program that stands in for a GPU.
fn is_gpu(adapter: &wgpu::Adapter) -> bool {
    adapter.get_info().device_type != wgpu::DeviceType::Cpu
}

/// Order in which [`DeviceSelector::Default`] prefers the kinds of adapter.
fn default_rank(kind: wgpu::DeviceType) -> u32 {
    match kind {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 2,
        wgpu::DeviceType::Cpu => 3,
    }
}

/// The limits [`GpuContext`] requests from an adapter with `adapter` limits.
///
/// * Buffer size and storage-binding size are the adapter's own. These were
///   capped at 256 MiB, which made a 4K float stack or a 20M-point cloud a
///   validation error on cards with gigabytes to spare. Since wgpu 29 the
///   binding limit is `u64` and the native backends report their real limits
///   (4 GiB buffers / 2 GiB bindings on an RTX 5070 Ti under Vulkan).
/// * Every other limit stays at `downlevel_defaults`, which is what the shader
///   corpus is validated against (`tests/shader_bindings_limits.rs`): a device
///   that allowed more would accept a non-portable shader here and fail on a
///   smaller adapter.
/// * Immediate data is the exception: 32 bytes where the adapter has any,
///   which [`GpuContext::run_kernel`] uses to split dispatches. Kernels do not
///   declare it themselves.
/// * Nothing is ever requested beyond the adapter, on any axis:
///   `request_device` refuses that outright. On adapters below downlevel
///   (WebGL2-class) the adapter's own, lower, values are used.
pub fn requested_device_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        max_buffer_size: adapter.max_buffer_size,
        max_immediate_size: slice_shader::IMMEDIATE_BYTES,
        ..wgpu::Limits::downlevel_defaults()
    }
    .or_worse_values_from(adapter)
}

/// Key of [`GpuContext`]'s pipeline cache: the full WGSL source and the entry
/// point. Hashed and compared by content, so a generated source never aliases
/// another one that happened to live at the same address.
#[derive(Debug, PartialEq, Eq)]
struct PipelineKey {
    source: Box<str>,
    entry: Box<str>,
}

/// Borrowed form of [`PipelineKey`] for lookups; hashes identically.
struct PipelineKeyRef<'a> {
    source: &'a str,
    entry: &'a str,
}

impl std::hash::Hash for PipelineKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        PipelineKeyRef {
            source: &self.source,
            entry: &self.entry,
        }
        .hash(state);
    }
}

impl std::hash::Hash for PipelineKeyRef<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.source.hash(state);
        self.entry.hash(state);
    }
}

impl hashbrown::Equivalent<PipelineKey> for PipelineKeyRef<'_> {
    fn equivalent(&self, key: &PipelineKey) -> bool {
        *self.source == *key.source && *self.entry == *key.entry
    }
}

/// Shared GPU Context containing Device and Queue.
#[derive(Debug, Clone)]
pub struct GpuContext {
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    gpu_index: u32,
    is_unified: bool,
    pipeline_cache: Arc<std::sync::Mutex<hashbrown::HashMap<PipelineKey, ComputeKernel>>>,
    last_submission: Arc<AtomicU64>,
    pacer: Arc<Pacer>,
}

impl GpuContext {
    /// Returns true if the GPU and CPU share the same physical memory (unified memory).
    pub fn is_unified_memory(&self) -> bool {
        self.is_unified
    }

    /// True when the device was created with `wgpu::Features::SHADER_F16`, so
    /// a WGSL module that says `enable f16;` can be compiled on it. The
    /// feature is requested whenever the adapter offers it.
    pub fn supports_f16(&self) -> bool {
        self.device.features().contains(wgpu::Features::SHADER_F16)
    }

    /// Safely downcasts a GpuStorage result to the requested generic storage S.
    /// Uses TypeId checks to avoid allocations when S is GpuStorage.
    #[allow(dead_code)]
    pub(crate) fn downcast_storage<
        T: Clone + Copy + std::fmt::Debug + bytemuck::Pod + 'static,
        S: Storage<T> + 'static,
    >(
        &self,
        result_gpu: Tensor<T, crate::storage::GpuStorage<T>>,
    ) -> crate::Result<Tensor<T, S>> {
        use std::marker::PhantomData;

        // Always use downcasting for safety.
        // The performance cost is negligible compared to GPU execution time.
        let storage_any = result_gpu.storage.as_any();

        if let Some(storage_s) = storage_any.downcast_ref::<S>() {
            Ok(Tensor {
                storage: storage_s.clone(),
                shape: result_gpu.shape,
                dtype: result_gpu.dtype,
                _phantom: PhantomData,
            })
        } else {
            Err(crate::Error::InvalidInput(
                "Failed to downcast GPU result to original storage type".into(),
            ))
        }
    }

    /// Get shader source for a named kernel.
    pub fn get_kernel_source(&self, name: &str) -> crate::Result<String> {
        let source = match name {
            "gaussian_blur" => include_str!("../../shaders/gaussian_blur_separable.wgsl"),
            "sobel" => include_str!("../../shaders/sobel.wgsl"),
            "sobel_f32" => include_str!("../../shaders/sobel_f32.wgsl"),
            "threshold" => include_str!("../../shaders/threshold.wgsl"),
            "threshold_f32" => include_str!("../../shaders/threshold_f32.wgsl"),
            "resize" => include_str!("../../shaders/resize.wgsl"),
            "resize_f32" => include_str!("../../shaders/resize_f32.wgsl"),
            "warp" => include_str!("../../shaders/warp.wgsl"),
            "morphology" => include_str!("../../shaders/morphology.wgsl"),
            "convolve_2d" => include_str!("../../shaders/convolve_2d.wgsl"),
            "color_cvt" => include_str!("../../shaders/color_cvt.wgsl"),
            "color_cvt_f32" => include_str!("../../shaders/color_cvt_f32.wgsl"),
            "bilateral" => include_str!("../../shaders/bilateral.wgsl"),
            "bilateral_f32" => include_str!("../../shaders/bilateral_f32.wgsl"),
            "fast" => include_str!("../../shaders/fast.wgsl"),
            "fast_f32" => include_str!("../../shaders/fast_f32.wgsl"),
            "fast_nms" => include_str!("../../shaders/fast_nms.wgsl"),
            "fast_nms_f32" => include_str!("../../shaders/fast_nms_f32.wgsl"),
            "canny" => include_str!("../../shaders/canny.wgsl"),
            "nms" => include_str!("../../shaders/nms.wgsl"),
            "matching" => include_str!("../../shaders/matching.wgsl"),
            "match_template" => include_str!("../../shaders/match_template.wgsl"),
            "stereo_match" => include_str!("../../shaders/stereo_match.wgsl"),
            "stereo_sgm" => include_str!("../../shaders/stereo_sgm.wgsl"),
            "hough" => include_str!("../../shaders/hough.wgsl"),
            "hough_f32" => include_str!("../../shaders/hough.wgsl"),
            "hough_circles" => include_str!("../../shaders/hough_circles.wgsl"),
            "subtract" => include_str!("../../shaders/subtract.wgsl"),
            "spmv" => include_str!("../../shaders/spmv.wgsl"),
            "vector_ops" => include_str!("../../shaders/vector_ops.wgsl"),
            "cast" => include_str!("../../shaders/cast.wgsl"),
            "lucas_kanade" => include_str!("../../shaders/lucas_kanade.wgsl"),
            "pointcloud_transform" => include_str!("../../shaders/pointcloud_transform.wgsl"),
            "remap" => include_str!("../../shaders/remap.wgsl"),
            "undistort" => include_str!("../../shaders/undistort.wgsl"),
            "lbvh_build" => include_str!("../../shaders/lbvh_build.wgsl"),
            "sift_extrema" => include_str!("../../shaders/sift_extrema.wgsl"),
            "sift_orientation" => include_str!("../../shaders/sift_orientation.wgsl"),
            "sift_descriptor" => include_str!("../../shaders/sift_descriptor.wgsl"),
            "akaze_derivatives" => include_str!("../../shaders/akaze_derivatives.wgsl"),
            "akaze_diffusion" => include_str!("../../shaders/akaze_diffusion.wgsl"),
            "akaze_contrast" => include_str!("../../shaders/akaze_contrast.wgsl"),
            "icp_dense" => include_str!("../../shaders/icp_dense.wgsl"),
            "icp_correspondence" => include_str!("../../shaders/icp_correspondence.wgsl"),
            "icp_accumulate" => include_str!("../../shaders/icp_accumulate.wgsl"),
            "tsdf_raycast" => include_str!("../../shaders/tsdf_raycast.wgsl"),
            "marching_cubes_count" => include_str!("../../shaders/marching_cubes_count.wgsl"),
            "marching_cubes_emit" => include_str!("../../shaders/marching_cubes_emit.wgsl"),
            "marching_cubes" => include_str!("../../shaders/marching_cubes.wgsl"),
            "mog2_update" => include_str!("../../shaders/mog2_update.wgsl"),
            "iou_matrix" => include_str!("../../shaders/iou_matrix.wgsl"),
            "matrix_multiply" => include_str!("../../shaders/matrix_multiply.wgsl"),
            _ => {
                return Err(crate::Error::InvalidInput(format!(
                    "Unknown kernel name: {}",
                    name
                )));
            }
        };
        Ok(source.to_string())
    }
}

include!("compute_context_impl.rs");

impl GpuContext {
    /// Compute dominant orientations for SIFT keypoints on GPU.
    ///
    /// Returns a Vec<f32> of orientation angles in degrees [0, 360) for each keypoint.
    pub fn compute_sift_orientations(
        &self,
        image: &Tensor<f32, crate::storage::GpuStorage<f32>>,
        keypoints: &[cv_core::KeyPoint],
    ) -> crate::Result<Vec<f32>> {
        if keypoints.is_empty() {
            return Ok(Vec::new());
        }

        let num_kps = keypoints.len();

        // Upload keypoints as vec4<f32> [x, y, size, octave]
        let kp_data: Vec<[f32; 4]> = keypoints
            .iter()
            .map(|kp| [kp.x as f32, kp.y as f32, kp.size as f32, kp.octave as f32])
            .collect();

        let kp_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SIFT Orientation Keypoints"),
                contents: bytemuck::cast_slice(&kp_data),
                usage: wgpu::BufferUsages::STORAGE,
            });

        // Output buffer: one f32 per keypoint
        let out_byte_size = (num_kps * 4) as u64;
        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SIFT Orientation Output"),
            size: out_byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let params = [
            image.shape.width as u32,
            image.shape.height as u32,
            num_kps as u32,
            0u32,
        ];
        let params_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SIFT Orientation Params"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let shader_source = include_str!("../../shaders/sift_orientation.wgsl");
        let pipeline = self.create_compute_pipeline(shader_source, "main");

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SIFT Orientation Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: image.storage.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: kp_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        self.run_kernel(
            &pipeline,
            &[&bind_group],
            crate::gpu_kernels::dispatch_1d(num_kps as u32, 64),
            1,
        );

        let orientations: Vec<f32> =
            pollster::block_on(crate::gpu_kernels::buffer_utils::read_buffer(
                self.device.clone(),
                &self.queue,
                &output_buffer,
                0,
                out_byte_size as usize,
            ))?;

        Ok(orientations)
    }

    /// Get the global GPU context. Returns an error if not yet initialized.
    pub fn global() -> crate::Result<&'static GpuContext> {
        GLOBAL_CONTEXT
            .get()
            .ok_or_else(|| {
                crate::Error::InitError(
                    "GPU Context not initialized. Call init_global() first.".into(),
                )
            })?
            .as_ref()
            .map_err(|e| crate::Error::InitError(e.to_string()))
    }

    /// Initialize the global GPU context asynchronously.
    ///
    /// Safe to call from a Tokio runtime: creation is awaited (no nested `block_on`),
    /// then published into `OnceLock` under a short sync lock.
    ///
    /// Concurrent callers may each attempt device creation; only a successful
    /// context is cached. Failures are not stored in `GLOBAL_CONTEXT`, so a
    /// losing/failed attempt cannot poison a concurrent success or block retries.
    pub async fn init_global() -> crate::Result<&'static GpuContext> {
        if let Some(res) = GLOBAL_CONTEXT.get() {
            return res
                .as_ref()
                .map_err(|e| crate::Error::InitError(e.to_string()));
        }

        // Create without holding GLOBAL_INIT_LOCK across the await point.
        let created = Self::new_async().await;

        let _guard = GLOBAL_INIT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if let Some(res) = GLOBAL_CONTEXT.get() {
            // Another task won the race; drop our spare context.
            drop(created);
            return res
                .as_ref()
                .map_err(|e| crate::Error::InitError(e.to_string()));
        }

        match created {
            Ok(ctx) => {
                let _ = GLOBAL_CONTEXT.set(Ok(ctx));
                GLOBAL_CONTEXT
                    .get()
                    .expect("GLOBAL_CONTEXT set above")
                    .as_ref()
                    .map_err(|e| crate::Error::InitError(e.to_string()))
            }
            Err(e) => Err(e),
        }
    }

    /// Initialize a new GPU context (synchronous wrapper).
    pub fn new() -> crate::Result<Self> {
        block_on(Self::new_async())
    }

    /// Initialize a new GPU context asynchronously.
    pub async fn new_async() -> crate::Result<Self> {
        Self::new_with_policy(PowerPreference::HighPerformance).await
    }

    pub async fn new_with_policy(preference: PowerPreference) -> crate::Result<Self> {
        let request = |backends| async move {
            let options = RequestAdapterOptions {
                power_preference: preference,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            };
            instance_of(backends).request_adapter(&options).await
        };
        let adapter = match request(Backends::PRIMARY).await {
            Ok(adapter) if is_gpu(&adapter) => adapter,
            _ => request(Backends::all()).await.map_err(|e| {
                crate::Error::InitError(format!("Failed to find a suitable GPU adapter: {}", e))
            })?,
        };

        Self::from_adapter(adapter).await
    }

    pub async fn from_adapter(adapter: wgpu::Adapter) -> crate::Result<Self> {
        // Request TIMESTAMP_QUERY if the adapter supports it (for GPU profiling)
        let mut features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        // Native f16 in WGSL (`enable f16;`). Optional: kernels that have an
        // f16 shader check `supports_f16` and fall back without it.
        if adapter.features().contains(wgpu::Features::SHADER_F16) {
            features |= wgpu::Features::SHADER_F16;
        }
        // Lets `run_kernel` tell a shader which slice of a dispatch it runs.
        let mut limits = requested_device_limits(&adapter.limits());
        if adapter.features().contains(wgpu::Features::IMMEDIATES)
            && limits.max_immediate_size >= slice_shader::IMMEDIATE_BYTES
        {
            features |= wgpu::Features::IMMEDIATES;
        } else {
            limits.max_immediate_size = 0;
            tracing::warn!("this GPU cannot split long compute work; the desktop may stutter");
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("CV-HAL Device"),
                required_features: features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::default(),
                experimental_features: wgpu::ExperimentalFeatures::default(),
                trace: wgpu::Trace::default(),
            })
            .await
            .map_err(|e| crate::Error::InitError(format!("Failed to create GPU device: {}", e)))?;

        let info = adapter.get_info();
        let is_unified = info.device_type == wgpu::DeviceType::IntegratedGpu
            || (info.backend == wgpu::Backend::Metal && info.name.contains("Apple"));

        let gpu_index = NEXT_GPU_ID.fetch_add(1, Ordering::Relaxed);

        let device = Arc::new(device);
        #[cfg(target_os = "linux")]
        exit::destroy_at_exit(&device);

        Ok(Self {
            device,
            queue: Arc::new(queue),
            gpu_index,
            is_unified,
            pipeline_cache: Arc::new(std::sync::Mutex::new(hashbrown::HashMap::new())),
            last_submission: Arc::new(AtomicU64::new(0)),
            pacer: Arc::new(Pacer::new(pacing::default_budget(
                info.device_type,
                is_unified,
            ))),
        })
    }

    /// Check if a GPU is available.
    pub fn is_available() -> bool {
        block_on(Self::is_available_async())
    }

    /// Check if a GPU is available asynchronously.
    pub async fn is_available_async() -> bool {
        !Self::enumerate_adapters().await.is_empty()
    }

    /// Enumerate the available adapters. Those of OpenGL are only among them if Vulkan, Metal
    /// and DirectX 12 have no GPU: otherwise they are the same GPUs once more.
    pub async fn enumerate_adapters() -> Vec<wgpu::Adapter> {
        let found = |backends| async move {
            let instance = instance_of(backends);
            instance.enumerate_adapters(backends).await
        };
        let adapters = found(Backends::PRIMARY).await;
        if adapters.iter().any(is_gpu) {
            return adapters;
        }
        found(Backends::all()).await
    }

    /// Resolve a selector to a concrete adapter.
    ///
    /// Falls back through the classes the selector allows, so a machine with
    /// only an integrated GPU still resolves `Discrete`-typed intent to the
    /// integrated one rather than failing — unless the caller asked for a
    /// specific name, which must match exactly.
    pub async fn select_adapter(selector: &DeviceSelector) -> crate::Result<wgpu::Adapter> {
        let adapters = Self::enumerate_adapters().await;
        if adapters.is_empty() {
            return Err(crate::Error::InitError(
                "no GPU adapter available for selection".into(),
            ));
        }
        let described: Vec<(wgpu::Adapter, String, wgpu::DeviceType)> = adapters
            .into_iter()
            .map(|a| {
                let info = a.get_info();
                let name = info.name.clone();
                let kind = info.device_type;
                (a, name, kind)
            })
            .collect();

        let pick = match selector {
            DeviceSelector::Default => described
                .iter()
                .min_by_key(|(_, _, k)| default_rank(*k))
                .map(|(a, _, _)| a.clone()),
            DeviceSelector::Discrete => described
                .iter()
                .find(|(_, _, k)| *k == wgpu::DeviceType::DiscreteGpu)
                .or_else(|| {
                    described
                        .iter()
                        .find(|(_, _, k)| *k == wgpu::DeviceType::IntegratedGpu)
                })
                .map(|(a, _, _)| a.clone()),
            DeviceSelector::Integrated => described
                .iter()
                .find(|(_, _, k)| *k == wgpu::DeviceType::IntegratedGpu)
                .or_else(|| {
                    described
                        .iter()
                        .find(|(_, _, k)| *k == wgpu::DeviceType::DiscreteGpu)
                })
                .map(|(a, _, _)| a.clone()),
            DeviceSelector::NameContains(needle) => {
                let lower = needle.to_ascii_lowercase();
                described
                    .iter()
                    .find(|(_, n, _)| n.to_ascii_lowercase().contains(&lower))
                    .map(|(a, _, _)| a.clone())
            }
            DeviceSelector::Index(i) => described.get(*i).map(|(a, _, _)| a.clone()),
        };

        pick.ok_or_else(|| {
            let available: Vec<String> = described
                .iter()
                .map(|(_, n, k)| format!("{n} ({k:?})"))
                .collect();
            crate::Error::InitError(format!(
                "no adapter matched {selector:?}; available: {}",
                available.join(", ")
            ))
        })
    }

    /// Initialise the global context on a specific adapter.
    ///
    /// The selector is honoured on the first call only, exactly as
    /// [`Self::init_global`] caches its result; a later call with a different
    /// selector returns the already-initialised context rather than rebuilding,
    /// so a run cannot believe it switched device mid-flight.
    pub async fn init_global_on(selector: &DeviceSelector) -> crate::Result<&'static GpuContext> {
        if let Some(existing) = GLOBAL_CONTEXT.get() {
            return existing
                .as_ref()
                .map_err(|e| crate::Error::InitError(e.to_string()));
        }
        let adapter = Self::select_adapter(selector).await?;
        let created = futures::executor::block_on(Self::from_adapter(adapter));

        let _guard = GLOBAL_INIT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(res) = GLOBAL_CONTEXT.get() {
            return res
                .as_ref()
                .map_err(|e| crate::Error::InitError(e.to_string()));
        }
        let ctx = created?;
        let _ = GLOBAL_CONTEXT.set(Ok(ctx));
        GLOBAL_CONTEXT
            .get()
            .expect("GLOBAL_CONTEXT set above")
            .as_ref()
            .map_err(|e| crate::Error::InitError(e.to_string()))
    }

    /// A human-readable description of every adapter the selector can see.
    ///
    /// Used by reports so a result states which device produced it.
    pub async fn describe_adapters() -> Vec<String> {
        Self::enumerate_adapters()
            .await
            .into_iter()
            .map(|a| {
                let i = a.get_info();
                format!("{} ({:?}, {:?})", i.name, i.device_type, i.backend)
            })
            .collect()
    }

    /// Get reference to device (convenience method)
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Get Arc to device
    pub fn device_arc(&self) -> Arc<Device> {
        self.device.clone()
    }

    /// Get Arc to queue
    pub fn queue_arc(&self) -> Arc<Queue> {
        self.queue.clone()
    }

    /// Estimate usable GPU memory in megabytes.
    ///
    /// wgpu does not expose total VRAM directly. This uses `max_buffer_size` from
    /// the device limits as a conservative lower bound (typically 25-50% of actual
    /// VRAM). Override with `CV_GPU_MEMORY_MB` env var for precise control.
    pub fn estimated_memory_mb(&self) -> u32 {
        if let Ok(val) = std::env::var("CV_GPU_MEMORY_MB")
            && let Ok(mb) = val.parse::<u32>()
        {
            return mb;
        }
        let max_buffer = self.device.limits().max_buffer_size;
        // max_buffer_size is the largest single allocation, typically 256MB-4GB
        // (the device requests the adapter's own value). Total VRAM is usually
        // 2-4x this value. We report max_buffer_size as a conservative usable
        // estimate to prevent overcommit. A backend may report a buffer limit
        // far beyond any real memory, so the conversion saturates rather than
        // wraps.
        u32::try_from(max_buffer / (1024 * 1024)).unwrap_or(u32::MAX)
    }

    /// Submit a command encoder (convenience method)
    pub fn submit(&self, encoder: wgpu::CommandEncoder) -> SubmissionIndex {
        let index = self.last_submission.fetch_add(1, Ordering::SeqCst) + 1;
        self.queue.submit(std::iter::once(encoder.finish()));
        SubmissionIndex(index)
    }

    /// Create a compute kernel from WGSL, to be launched by
    /// [`Self::run_kernel`]. Cached by source and entry point.
    pub fn create_compute_pipeline(&self, shader_source: &str, entry_point: &str) -> ComputeKernel {
        // Looked up by reference: a hit allocates and copies nothing (the key
        // used to be `format!("{source}:{entry}")`, a copy of the whole
        // shader on every call).
        let lookup = PipelineKeyRef {
            source: shader_source,
            entry: entry_point,
        };

        // Try to get from cache, handling mutex poison gracefully
        let cache_result = self.pipeline_cache.lock();
        match cache_result {
            Ok(cache) => {
                if let Some(pipeline) = cache.get(&lookup) {
                    return pipeline.clone();
                }
            }
            Err(_) => {
                // Cache is poisoned, continue without cached pipeline
            }
        }

        let rewritten = self
            .device
            .features()
            .contains(wgpu::Features::IMMEDIATES)
            .then(|| slice_shader::rewrite(shader_source))
            .flatten();
        let sliceable = rewritten.is_some();
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Compute Shader"),
                source: match rewritten {
                    Some(module) => wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module)),
                    None => wgpu::ShaderSource::Wgsl(shader_source.into()),
                },
            });

        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Compute Pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            });
        let pipeline = ComputeKernel {
            pipeline,
            sliceable,
            cost: KernelCost::default(),
        };

        // Try to insert into cache
        match self.pipeline_cache.lock() {
            Ok(mut cache) => {
                cache.insert(
                    PipelineKey {
                        source: shader_source.into(),
                        entry: entry_point.into(),
                    },
                    pipeline.clone(),
                );
            }
            Err(_) => {
                // Cache is poisoned, pipeline not cached
            }
        }

        pipeline
    }

    /// Get a pooled buffer.
    pub fn get_buffer(&self, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        crate::gpu_kernels::buffer_utils::global_pool().get(&self.device, size, usage)
    }

    /// Return a buffer to the pool.
    pub fn return_buffer(&self, buffer: wgpu::Buffer, usage: wgpu::BufferUsages) {
        crate::gpu_kernels::buffer_utils::global_pool().return_buffer(&self.device, buffer, usage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_context_creation() {
        let ctx = GpuContext::new();
        match ctx {
            Ok(c) => println!("GPU Context created: {:?}", c.device),
            Err(e) => println!("GPU initialization failed (expected on some CI): {}", e),
        }
    }

    #[test]
    fn test_gaussian_blur_gpu_parity() {
        let gpu = if let Ok(g) = GpuContext::global() {
            g
        } else {
            return;
        };
        let cpu = crate::cpu::CpuBackend::new().unwrap();

        let width = 64usize;
        let height = 64usize;
        let mut data = vec![0f32; width * height];
        for i in 0..data.len() {
            data[i] = (i % 255) as f32;
        }

        let shape = cv_core::TensorShape::new(1, height, width);
        let tensor_cpu = cv_core::CpuTensor::from_vec(data, shape).unwrap();

        // GPU execution
        use crate::tensor_ext::{TensorToCpu, TensorToGpu};
        let tensor_gpu = tensor_cpu.to_gpu_ctx(gpu).unwrap();
        let blurred_gpu = gpu.gaussian_blur(&tensor_gpu, 1.5, 7).unwrap();
        let res_gpu = blurred_gpu.to_cpu_ctx(gpu).unwrap();

        // CPU execution
        let res_cpu = cpu.gaussian_blur(&tensor_cpu, 1.5, 7).unwrap();

        // Check equality
        let slice_gpu = res_gpu.as_slice().unwrap();
        let slice_cpu = res_cpu.as_slice().unwrap();

        let mut diff_count = 0;
        for i in 0..slice_gpu.len() {
            if (slice_gpu[i] as i32 - slice_cpu[i] as i32).abs() > 1 {
                diff_count += 1;
            }
        }

        assert!(
            diff_count < (width * height) / 100,
            "Too many differences between GPU and CPU blur: {}",
            diff_count
        );
    }
}

#[cfg(test)]
mod selector_tests {
    use super::*;

    /// The integrated GPU usually draws the desktop. Only chosen without a
    /// selector when there is no other GPU, whatever the enumeration order.
    #[test]
    fn default_selector_leaves_the_integrated_gpu_alone() {
        let adapters = futures::executor::block_on(GpuContext::enumerate_adapters());
        let Ok(chosen) =
            futures::executor::block_on(GpuContext::select_adapter(&DeviceSelector::Default))
        else {
            assert!(adapters.is_empty());
            return;
        };
        let has_discrete = adapters
            .iter()
            .any(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu);
        if has_discrete {
            let kind = chosen.get_info().device_type;
            assert_eq!(kind, wgpu::DeviceType::DiscreteGpu);
        }
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu};
        assert!(default_rank(DiscreteGpu) < default_rank(IntegratedGpu));
        assert!(default_rank(IntegratedGpu) < default_rank(Cpu));
    }

    /// A name matching nothing must fail, not fall back: a run that believes it
    /// measured the integrated GPU while actually using the discrete one
    /// produces numbers nobody can reproduce.
    #[test]
    fn name_selector_that_matches_nothing_is_an_error() {
        let adapters = futures::executor::block_on(GpuContext::enumerate_adapters());
        if adapters.is_empty() {
            // No GPU on this machine (CI): selection cannot be exercised, and
            // the failure it would produce is "no adapter available" rather
            // than a name mismatch. Assert only that it does not succeed.
            let err = futures::executor::block_on(GpuContext::select_adapter(
                &DeviceSelector::NameContains("definitely-not-a-real-adapter".into()),
            ))
            .err()
            .map(|e| e.to_string())
            .expect("selection must fail when there is no adapter");
            assert!(err.contains("no GPU adapter"), "{err}");
            return;
        }
        let err = futures::executor::block_on(GpuContext::select_adapter(
            &DeviceSelector::NameContains("definitely-not-a-real-adapter".into()),
        ))
        .err()
        .map(|e| e.to_string())
        .expect("a name matching no adapter must fail");
        assert!(err.contains("definitely-not-a-real-adapter"), "{err}");
        assert!(
            err.contains("available"),
            "the error should list the adapters: {err}"
        );
    }

    #[test]
    fn selector_variants_are_comparable() {
        assert_ne!(DeviceSelector::Discrete, DeviceSelector::Integrated);
        assert_eq!(DeviceSelector::default(), DeviceSelector::Default);
        // Case-insensitivity is a property of resolution, not of the value, so
        // assert it there: a lower-case and an upper-case needle naming the same
        // adapter must both resolve.
        let adapters = futures::executor::block_on(GpuContext::enumerate_adapters());
        if let Some(first) = adapters.first() {
            let lower = first.get_info().name.to_ascii_lowercase();
            if !lower.is_empty() {
                let a = futures::executor::block_on(GpuContext::select_adapter(
                    &DeviceSelector::NameContains(lower.clone()),
                ));
                let b = futures::executor::block_on(GpuContext::select_adapter(
                    &DeviceSelector::NameContains(lower.to_uppercase()),
                ));
                assert!(a.is_ok() && b.is_ok(), "both cases must resolve");
            }
        }
    }
}
