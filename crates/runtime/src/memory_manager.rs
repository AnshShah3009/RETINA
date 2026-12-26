use cv_hal::DeviceId;
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages};

/// Hands out the buffers of a device.
///
/// A buffer needs no care when it is no longer used: wgpu frees the memory of a
/// dropped [`Buffer`] once the submissions that use it have finished.
pub struct MemoryManager {
    device_id: DeviceId,
}

impl MemoryManager {
    pub fn new(device_id: DeviceId) -> Self {
        Self { device_id }
    }

    pub fn device_id(&self) -> DeviceId {
        self.device_id
    }

    /// Get a buffer from the pool.
    pub fn get_buffer(&self, device: &Arc<wgpu::Device>, size: u64, usage: BufferUsages) -> Buffer {
        cv_hal::gpu_kernels::buffer_utils::global_pool().get(device, size, usage)
    }
}
