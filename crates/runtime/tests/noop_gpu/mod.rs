//! A GPU device without a GPU: wgpu's "noop" backend keeps buffers in host
//! memory and runs copies between them, with wgpu's full validation. Uploads
//! and downloads can be checked with it on any machine; shaders do nothing.

use cv_hal::DeviceId;
use cv_hal::gpu::GpuContext;
use cv_runtime::device_registry::{BackendContext, registry};
use std::sync::Arc;

// Not every test binary that shares this module uses all of it.
#[allow(dead_code)]
pub struct NoopGpu {
    pub instance: wgpu::Instance,
    pub context: Arc<GpuContext>,
    pub id: DeviceId,
}

/// Create such a device and register it in the global registry.
pub fn register() -> NoopGpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions {
                enable: true,
                ..Default::default()
            },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let context = Arc::new(pollster::block_on(GpuContext::from_adapter(adapter)).unwrap());
    let device = BackendContext::Gpu(context.clone());
    let id = device.device_id();
    registry().unwrap().register_device(device, false);
    NoopGpu {
        instance,
        context,
        id,
    }
}
