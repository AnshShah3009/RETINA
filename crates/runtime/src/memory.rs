use crate::Result;
use crate::device_registry::{SubmissionIndex, registry};
use cv_core::BufferHandle;
use cv_hal::DeviceId;
use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use wgpu::BufferUsages;

/// Atomic counter for generating unique BufferHandle IDs for UnifiedBuffer.
static NEXT_HANDLE_ID: AtomicU64 = AtomicU64::new(1);

/// Generate a unique BufferHandle ID.
#[inline]
fn generate_handle_id() -> u64 {
    NEXT_HANDLE_ID.fetch_add(1, Ordering::SeqCst)
}

pub struct BufferSlice {
    pub offset: u64,
    pub size: u64,
}

pub struct UnifiedBuffer<T> {
    /// Unique handle for this buffer (for Storage trait integration)
    handle: BufferHandle,
    host_data: Arc<RwLock<Vec<T>>>,
    device_data: Option<wgpu::Buffer>,
    device_id: Option<DeviceId>,

    /// The side with the larger version has the current data; with equal ones
    /// both have. Each write takes a version above both (see
    /// [`UnifiedBuffer::next_version`]).
    host_version: u64,
    device_version: Option<(DeviceId, u64)>,

    len: usize,

    slices: Vec<BufferSlice>,

    /// If true, automatically reserve VRAM on the coordinator during sync_to_device.
    auto_reserve: bool,
    /// Amount of VRAM currently reserved on the coordinator (in MB).
    reserved_mb: u32,
    /// The device ID for which the reservation was made.
    target_device_id: Option<DeviceId>,
}

/// `wgpu` writes and copies buffers in units of this many bytes.
const WORD: usize = wgpu::COPY_BUFFER_ALIGNMENT as usize;

/// Write `bytes` at `offset`, which is a multiple of [`WORD`]. If the length is
/// not one, zeros follow; the buffer is long enough for them.
fn write_words(queue: &wgpu::Queue, buffer: &wgpu::Buffer, offset: usize, bytes: &[u8]) {
    let (words, rest) = bytes.split_at(bytes.len() / WORD * WORD);
    queue.write_buffer(buffer, offset as u64, words);
    if !rest.is_empty() {
        let mut last = [0; WORD];
        last[..rest.len()].copy_from_slice(rest);
        queue.write_buffer(buffer, (offset + words.len()) as u64, &last);
    }
}

impl<T: bytemuck::Pod + Clone + Default + Send + 'static + std::fmt::Debug> UnifiedBuffer<T> {
    pub fn new(len: usize) -> Self {
        Self {
            handle: BufferHandle(generate_handle_id()),
            host_data: Arc::new(RwLock::new(vec![T::default(); len])),
            device_data: None,
            device_id: None,
            host_version: 1,
            device_version: None,
            len,
            slices: Vec::new(),
            auto_reserve: false,
            reserved_mb: 0,
            target_device_id: None,
        }
    }

    pub fn with_data(data: Vec<T>) -> Self {
        let len = data.len();
        Self {
            handle: BufferHandle(generate_handle_id()),
            host_data: Arc::new(RwLock::new(data)),
            device_data: None,
            device_id: None,
            host_version: 1,
            device_version: None,
            len,
            slices: Vec::new(),
            auto_reserve: false,
            reserved_mb: 0,
            target_device_id: None,
        }
    }

    /// Get the unique handle for this buffer.
    ///
    /// The handle can be used for storage trait integration and tracking.
    pub fn get_handle(&self) -> BufferHandle {
        self.handle
    }

    /// Create a UnifiedBuffer from an existing CpuStorage.
    ///
    /// This enables integration with the cv-core Storage trait,
    /// allowing data to flow between different storage backends.
    ///
    /// # Arguments
    ///
    /// * `storage` - A CpuStorage<T> containing the initial data
    ///
    /// # Returns
    ///
    /// A new UnifiedBuffer with the data cloned from storage.
    pub fn from_storage(storage: cv_core::CpuStorage<T>) -> Self
    where
        T: Clone,
    {
        Self::with_data(storage.to_vec())
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn host_view(&self) -> parking_lot::RwLockReadGuard<'_, Vec<T>> {
        self.host_data.read()
    }

    pub fn host_view_mut(&self) -> parking_lot::RwLockWriteGuard<'_, Vec<T>> {
        self.host_data.write()
    }

    pub fn host_data_valid(&self) -> bool {
        if let Some((_, dv)) = self.device_version {
            self.host_version >= dv
        } else {
            true
        }
    }

    /// Whether a device has the current data.
    pub fn device_data_valid(&self) -> bool {
        self.device_version
            .is_some_and(|(_, dv)| dv >= self.host_version)
    }

    pub fn ensure_host_current(&self) -> Result<bool> {
        if let Some((_, dv)) = self.device_version {
            Ok(dv <= self.host_version)
        } else {
            Ok(true)
        }
    }

    /// Record that the host copy was written, for example through
    /// [`host_view_mut`](Self::host_view_mut): it is the current data now, and
    /// the next [`sync_to_device`](Self::sync_to_device) uploads it.
    pub fn mark_host_dirty(&mut self) {
        self.host_version = self.next_version();
    }

    /// The version of a write that is made now, on either side.
    fn next_version(&self) -> u64 {
        let device_version = self.device_version.map_or(0, |(_, dv)| dv);
        self.host_version.max(device_version) + 1
    }

    /// The host data can be shared and resized through its `Vec`.
    fn check_host_len(&self, host: &[T]) -> Result<()> {
        if host.len() != self.len {
            return Err(crate::Error::MemoryError(format!(
                "The host data has {} elements now, the buffer has {}",
                host.len(),
                self.len
            )));
        }
        Ok(())
    }

    pub fn create_slice(&mut self, offset: usize, size: usize) -> Result<usize> {
        if offset + size > self.len {
            return Err(crate::Error::MemoryError(format!(
                "Slice [{}, {}) out of bounds for buffer of length {}",
                offset,
                offset + size,
                self.len
            )));
        }

        let slice_id = self.slices.len();
        self.slices.push(BufferSlice {
            offset: (offset * std::mem::size_of::<T>()) as u64,
            size: (size * std::mem::size_of::<T>()) as u64,
        });

        Ok(slice_id)
    }

    pub fn get_slice(&self, slice_id: usize) -> Option<&BufferSlice> {
        self.slices.get(slice_id)
    }

    /// Make `target_id` hold the current data. If another device has it, it is
    /// moved through the host.
    pub fn sync_to_device(&mut self, target_id: DeviceId) -> Result<()> {
        if let Some((did, dv)) = self.device_version
            && did == target_id
            && dv >= self.host_version
        {
            return Ok(());
        }

        let reg = registry()?;
        let runtime = reg.get_device(target_id).ok_or_else(|| {
            crate::Error::RuntimeError(format!("Device {:?} not found", target_id))
        })?;

        if !self.host_data_valid() {
            self.sync_to_host_blocking()?;
        }

        let host_guard = self.host_data.read();
        self.check_host_len(&host_guard)?;

        let size = (self.len * std::mem::size_of::<T>()) as u64;
        let usages = BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;

        // Auto-reserve logic
        if self.auto_reserve {
            let needed_mb = size.div_ceil(1024 * 1024) as u32;

            // If we are switching devices or the reservation amount changed, release old one
            if self.reserved_mb > 0
                && (self.target_device_id != Some(target_id) || self.reserved_mb != needed_mb)
                && let Some(old_id) = self.target_device_id
            {
                if let Ok(s) = crate::orchestrator::scheduler()
                    && let Err(e) =
                        s.release_device_memory((old_id.0 & 0xff) as u8, self.reserved_mb)
                {
                    #[cfg(feature = "tracing")]
                    tracing::warn!("Failed to release device reservation: {}", e);
                    let _ = e; // suppress unused variable warning when tracing is disabled
                }
                self.reserved_mb = 0;
                self.target_device_id = None;
            }

            // Reserve on new device if not already reserved
            if self.reserved_mb == 0
                && let Ok(s) = crate::orchestrator::scheduler()
            {
                s.reserve_device((target_id.0 & 0xff) as u8, needed_mb)?;
                self.reserved_mb = needed_mb;
                self.target_device_id = Some(target_id);
            }
        }

        // Ensure we release the reservation if any operation fails after this point
        let result = (|| -> Result<()> {
            let buffer = if let Some(ref b) = self.device_data {
                if b.size() >= size && self.device_id == Some(target_id) {
                    b.clone()
                } else {
                    self.device_data = None;

                    let device = match runtime.context() {
                        crate::device_registry::BackendContext::Gpu(ctx) => &ctx.device,
                        _ => {
                            return Err(crate::Error::NotSupported(
                                "sync_to_device only supports GPU".into(),
                            ));
                        }
                    };

                    runtime.memory().get_buffer(device, size, usages)
                }
            } else {
                let device = match runtime.context() {
                    crate::device_registry::BackendContext::Gpu(ctx) => &ctx.device,
                    _ => {
                        return Err(crate::Error::NotSupported(
                            "sync_to_device only supports GPU".into(),
                        ));
                    }
                };

                runtime.memory().get_buffer(device, size, usages)
            };

            self.device_data = Some(buffer.clone());
            self.device_id = Some(target_id);

            match runtime.context() {
                crate::device_registry::BackendContext::Gpu(gpu_ctx) => {
                    // The buffer comes from the global pool (created with
                    // `device.create_buffer`, not host-mapped), so host data
                    // must always be uploaded — even on unified-memory systems
                    // where CPU and GPU share physical RAM the buffer contents
                    // are not automatically shared. Only skip the copy for a
                    // buffer that is actually host-mapped.
                    if !buffer.usage().contains(BufferUsages::MAP_WRITE) {
                        write_words(
                            &gpu_ctx.queue,
                            &buffer,
                            0,
                            bytemuck::cast_slice(&host_guard),
                        );
                    }
                }
                _ => {
                    return Err(crate::Error::NotSupported(format!(
                        "sync_to_device not implemented for {:?}",
                        runtime.backend()
                    )));
                }
            }

            self.device_version = Some((target_id, self.host_version));
            Ok(())
        })();

        // If operation failed and we have a reservation, release it
        if result.is_err()
            && self.auto_reserve
            && self.reserved_mb > 0
            && self.target_device_id == Some(target_id)
        {
            if let Ok(s) = crate::orchestrator::scheduler() {
                let _ = s.release_device_memory((target_id.0 & 0xff) as u8, self.reserved_mb);
            }
            self.reserved_mb = 0;
            self.target_device_id = None;
        }

        result
    }

    /// Upload one slice of the host copy (see [`create_slice`](Self::create_slice)).
    ///
    /// Nothing else changes: a device result outside the slice stays the current
    /// data, and other host writes that were marked are still to be uploaded.
    pub fn sync_slice_to_device(&mut self, target_id: DeviceId, slice_id: usize) -> Result<()> {
        let slice = self
            .slices
            .get(slice_id)
            .ok_or_else(|| crate::Error::MemoryError(format!("Invalid slice id {}", slice_id)))?;
        let (offset, size) = (slice.offset as usize, slice.size as usize);

        if self.device_data.is_none() || self.device_id != Some(target_id) {
            return self.sync_to_device(target_id);
        }

        let reg = registry()?;
        let runtime = reg.get_device(target_id).ok_or_else(|| {
            crate::Error::RuntimeError(format!("Device {:?} not found", target_id))
        })?;
        let crate::device_registry::BackendContext::Gpu(gpu_ctx) = runtime.context() else {
            return Err(crate::Error::NotSupported(
                "sync_slice_to_device only supports GPU".into(),
            ));
        };

        let buffer = self
            .device_data
            .as_ref()
            .ok_or_else(|| crate::Error::MemoryError("Device buffer not allocated".into()))?;

        let host_guard = self.host_data.read();
        self.check_host_len(&host_guard)?;
        let host: &[u8] = bytemuck::cast_slice(&host_guard);

        // Only whole 4-byte words can be written, so the neighbours of the
        // slice go with it.
        let start = offset / WORD * WORD;
        let end = (offset + size).next_multiple_of(WORD).min(host.len());
        if self.host_data_valid() || (start, end) == (offset, offset + size) {
            write_words(&gpu_ctx.queue, buffer, start, &host[start..end]);
        } else {
            // The current neighbours are on the device.
            let mut bytes: Vec<u8> =
                futures::executor::block_on(cv_hal::gpu_kernels::buffer_utils::read_buffer(
                    gpu_ctx.device.clone(),
                    &gpu_ctx.queue,
                    buffer,
                    start as u64,
                    end - start,
                ))?;
            bytes[offset - start..][..size].copy_from_slice(&host[offset..offset + size]);
            write_words(&gpu_ctx.queue, buffer, start, &bytes);
        }
        Ok(())
    }

    pub async fn sync_to_host(&mut self) -> Result<()> {
        let (did, dv) = self
            .device_version
            .ok_or_else(|| crate::Error::MemoryError("No device data to sync from".into()))?;

        if self.host_version >= dv {
            return Ok(());
        }

        let reg = registry()?;
        let runtime = reg
            .get_device(did)
            .ok_or_else(|| crate::Error::RuntimeError(format!("Device {:?} not found", did)))?;

        let buffer = self
            .device_data
            .as_ref()
            .ok_or_else(|| crate::Error::MemoryError("No device buffer to sync from".into()))?;

        let size = self.len * std::mem::size_of::<T>();

        let data: Vec<T> = match runtime.context() {
            crate::device_registry::BackendContext::Gpu(gpu_ctx) => {
                cv_hal::gpu_kernels::buffer_utils::read_buffer(
                    gpu_ctx.device.clone(),
                    &gpu_ctx.queue,
                    buffer,
                    0,
                    size,
                )
                .await?
            }
            _ => {
                return Err(crate::Error::NotSupported(format!(
                    "sync_to_host not implemented for {:?}",
                    runtime.backend()
                )));
            }
        };

        {
            let mut host_guard = self.host_data.write();
            *host_guard = data;
        }

        self.host_version = dv;
        Ok(())
    }

    pub fn sync_to_host_blocking(&mut self) -> Result<()> {
        let (did, dv) = self
            .device_version
            .ok_or_else(|| crate::Error::MemoryError("No device data to sync from".into()))?;

        if self.host_version >= dv {
            return Ok(());
        }

        let reg = registry()?;
        let runtime = reg
            .get_device(did)
            .ok_or_else(|| crate::Error::RuntimeError(format!("Device {:?} not found", did)))?;

        let buffer = self
            .device_data
            .as_ref()
            .ok_or_else(|| crate::Error::MemoryError("No device buffer to sync from".into()))?;

        let size = self.len * std::mem::size_of::<T>();

        let data: Vec<T> = match runtime.context() {
            crate::device_registry::BackendContext::Gpu(gpu_ctx) => {
                futures::executor::block_on(cv_hal::gpu_kernels::buffer_utils::read_buffer(
                    gpu_ctx.device.clone(),
                    &gpu_ctx.queue,
                    buffer,
                    0,
                    size,
                ))?
            }
            _ => {
                return Err(crate::Error::NotSupported(format!(
                    "sync_to_host not implemented for {:?}",
                    runtime.backend()
                )));
            }
        };

        {
            let mut host_guard = self.host_data.write();
            *host_guard = data;
        }

        self.host_version = dv;
        Ok(())
    }

    pub async fn map_async(&self) -> Result<Vec<T>> {
        if !self.host_data_valid() {
            return Err(crate::Error::MemoryError(
                "Host data is stale. Call sync_to_host() first.".into(),
            ));
        }

        let guard = self.host_data.read();
        Ok(guard.clone())
    }

    /// Record that a kernel wrote the device copy: it is the current data now,
    /// and the next [`sync_to_host`](Self::sync_to_host) downloads it.
    pub fn mark_device_write(&mut self, _index: SubmissionIndex) {
        let version = self.next_version();
        if let Some((_, dv)) = &mut self.device_version {
            *dv = version;
        }
    }

    pub fn device_buffer(&self) -> Option<&wgpu::Buffer> {
        self.device_data.as_ref()
    }

    pub fn device_buffer_cloned(&self) -> Option<wgpu::Buffer> {
        self.device_data.clone()
    }

    pub fn device_id(&self) -> Option<DeviceId> {
        self.device_id
    }

    pub fn host_version(&self) -> u64 {
        self.host_version
    }

    pub fn device_version(&self) -> Option<(DeviceId, u64)> {
        self.device_version
    }

    pub fn into_host_data(self) -> Vec<T> {
        // Clone the Arc before consuming self so we hold a reference across the drop.
        // This is the safe, correct way to move out of a field in a type with Drop:
        //
        //   1. Clone bumps strong_count: N → N+1.
        //   2. `drop(self)` runs Drop normally — GPU buffer is released, strong_count: N+1 → N.
        //   3. `Arc::try_unwrap` succeeds (zero-copy) when strong_count is now 1,
        //      i.e. when this UnifiedBuffer was the sole owner.
        //   4. Otherwise falls back to a single Vec clone.
        //
        // The original implementation used `ManuallyDrop` + `unsafe ptr::read` which
        // bypassed the Drop impl, silently leaking any associated GPU buffer.
        let arc = Arc::clone(&self.host_data);
        drop(self); // runs Drop — releases the GPU buffer if present
        match Arc::try_unwrap(arc) {
            Ok(lock) => lock.into_inner(),
            Err(arc) => arc.read().clone(),
        }
    }

    pub fn share(&self) -> Arc<RwLock<Vec<T>>> {
        self.host_data.clone()
    }

    /// Enable automatic VRAM reservation for this buffer.
    ///
    /// When enabled, sync_to_device() will automatically reserve memory
    /// in the global coordinator for the target device.
    pub fn with_auto_reserve(mut self) -> Self {
        self.auto_reserve = true;
        self
    }
}

impl<T> Drop for UnifiedBuffer<T> {
    fn drop(&mut self) {
        // wgpu frees the memory once the submissions that use it have finished.
        self.device_data = None;

        // Release VRAM reservation if we held one
        if let (Some(id), true) = (self.target_device_id, self.reserved_mb > 0)
            && let Ok(s) = crate::orchestrator::scheduler()
        {
            let _ = s.release_device_memory((id.0 & 0xff) as u8, self.reserved_mb);
        }
    }
}

impl<T: bytemuck::Pod + Clone + Default + Send + 'static + std::fmt::Debug> From<Vec<T>>
    for UnifiedBuffer<T>
{
    fn from(data: Vec<T>) -> Self {
        Self::with_data(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unified_buffer_creation() {
        let buf: UnifiedBuffer<f32> = UnifiedBuffer::new(100);
        assert_eq!(buf.len(), 100);
        assert!(!buf.is_empty());
    }

    #[test]
    fn test_unified_buffer_with_data() {
        let data = vec![1.0f32, 2.0, 3.0];
        let buf = UnifiedBuffer::with_data(data.clone());
        assert_eq!(buf.len(), 3);

        let view = buf.host_view();
        assert_eq!(*view, data);
    }

    #[test]
    fn test_host_view() {
        let buf: UnifiedBuffer<i32> = UnifiedBuffer::new(5);

        {
            let mut view = buf.host_view_mut();
            view[0] = 42;
        }

        let view = buf.host_view();
        assert_eq!(view[0], 42);
    }

    #[test]
    fn test_slice_creation() {
        let mut buf: UnifiedBuffer<f32> = UnifiedBuffer::new(100);

        let slice_id = buf.create_slice(10, 20).unwrap();
        assert_eq!(slice_id, 0);

        let slice = buf.get_slice(slice_id).unwrap();
        assert_eq!(slice.offset, 40);
        assert_eq!(slice.size, 80);
    }

    #[test]
    fn test_slice_out_of_bounds() {
        let mut buf: UnifiedBuffer<f32> = UnifiedBuffer::new(10);

        let result = buf.create_slice(5, 10);
        assert!(result.is_err());
    }

    #[test]
    fn test_mark_host_dirty() {
        let mut buf: UnifiedBuffer<f32> = UnifiedBuffer::new(10);
        let v1 = buf.host_version();

        buf.mark_host_dirty();
        assert!(buf.host_version() > v1);
    }

    // ===== Handle-Based Access Tests (Task 6) =====

    #[test]
    fn test_unified_buffer_get_handle() {
        let buf: UnifiedBuffer<f32> = UnifiedBuffer::new(10);
        let handle = buf.get_handle();

        // Handle should be non-zero (from our generation function)
        assert_ne!(handle.0, 0);
    }

    #[test]
    fn test_unified_buffer_handle_uniqueness() {
        let buf1: UnifiedBuffer<f32> = UnifiedBuffer::new(10);
        let buf2: UnifiedBuffer<f32> = UnifiedBuffer::new(10);

        let handle1 = buf1.get_handle();
        let handle2 = buf2.get_handle();

        // Each buffer should have a unique handle
        assert_ne!(handle1, handle2);
    }

    #[test]
    fn test_unified_buffer_from_storage() {
        let cpu_storage = cv_core::CpuStorage::from_vec(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let buf = UnifiedBuffer::from_storage(cpu_storage);

        assert_eq!(buf.len(), 4);

        let view = buf.host_view();
        assert_eq!(*view, vec![1.0f32, 2.0, 3.0, 4.0]);
    }
}
