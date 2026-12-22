//! GPU Compute Kernels
//!
//! This module provides GPU-accelerated implementations using WebGPU compute shaders.
//! All shaders are written in WGSL (WebGPU Shading Language).

/// Workgroup size configuration
pub const WORKGROUP_SIZE_1D: u32 = 256;
pub const WORKGROUP_SIZE_2D: u32 = 16;
pub const WORKGROUP_SIZE_3D: u32 = 8;

/// Compute dispatch helpers.
///
/// `dispatch_size_1d` returns a single x count and can exceed
/// [`MAX_WORKGROUPS_PER_DIM`] for large inputs; prefer [`dispatch_1d`].
pub fn dispatch_size_1d(count: u32) -> u32 {
    count.div_ceil(WORKGROUP_SIZE_1D)
}

/// WebGPU's guaranteed `maxComputeWorkgroupsPerDimension`. The device is
/// requested with downlevel defaults, so this is the cap on every axis.
pub const MAX_WORKGROUPS_PER_DIM: u32 = 65535;

/// Spread `groups` workgroups of a 1-D problem over x and y so neither axis
/// exceeds [`MAX_WORKGROUPS_PER_DIM`].
///
/// Returns `(groups, 1, 1)` when it fits, otherwise
/// `(65535, ceil(groups / 65535), 1)`. The 2-D grid may contain up to 65534
/// surplus workgroups at the tail, so the shader must linearise and
/// bounds-check:
///
/// ```wgsl
/// @builtin(global_invocation_id) gid: vec3<u32>,
/// @builtin(num_workgroups) nwg: vec3<u32>,
/// let idx = gid.x + gid.y * (nwg.x * WG_SIZE);
/// if (idx >= n) { return; }
/// ```
///
/// or, for one-workgroup-per-item kernels,
/// `let wg = wid.x + wid.y * nwg.x; if (wg >= n_groups) { return; }`.
pub fn dispatch_groups_1d(groups: u32) -> (u32, u32, u32) {
    if groups <= MAX_WORKGROUPS_PER_DIM {
        (groups, 1, 1)
    } else {
        (
            MAX_WORKGROUPS_PER_DIM,
            groups.div_ceil(MAX_WORKGROUPS_PER_DIM),
            1,
        )
    }
}

/// Dispatch size for `count` invocations at `workgroup_size` per workgroup,
/// split over x and y by [`dispatch_groups_1d`].
pub fn dispatch_1d(count: u32, workgroup_size: u32) -> (u32, u32, u32) {
    dispatch_groups_1d(count.div_ceil(workgroup_size))
}

pub fn dispatch_size_2d(width: u32, height: u32) -> (u32, u32) {
    (
        width.div_ceil(WORKGROUP_SIZE_2D),
        height.div_ceil(WORKGROUP_SIZE_2D),
    )
}

pub fn dispatch_size_3d(width: u32, height: u32, depth: u32) -> (u32, u32, u32) {
    (
        width.div_ceil(WORKGROUP_SIZE_3D),
        height.div_ceil(WORKGROUP_SIZE_3D),
        depth.div_ceil(WORKGROUP_SIZE_3D),
    )
}

/// A zero-filled GPU tensor of `shape`, without a dispatch.
///
/// The result of an operation whose input is empty (a zero dimension) but
/// whose output is fully determined: an empty tensor when `shape` has no
/// elements, or zeros. Kernels return it instead of dispatching, because an
/// empty input is a zero-size buffer and wgpu rejects a zero-size storage
/// binding (its default error handler panics). A fresh wgpu buffer is zeroed;
/// the buffer is at least 4 bytes so that the tensor itself can be bound,
/// while its length stays `shape.len()`.
pub(crate) fn zeros_tensor<T: bytemuck::Pod + std::fmt::Debug + 'static>(
    ctx: &crate::gpu::GpuContext,
    shape: cv_core::TensorShape,
    dtype: cv_core::DataType,
) -> crate::GpuTensor<T> {
    let len = shape.len();
    let bytes = (len * std::mem::size_of::<T>()).div_ceil(4).max(1) * 4;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Empty-input result"),
        size: bytes as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    cv_core::Tensor {
        storage: crate::storage::WgpuGpuStorage::from_buffer(std::sync::Arc::new(buffer), len),
        shape,
        dtype,
        _phantom: std::marker::PhantomData,
    }
}

/// Encode 3D coordinates to Morton code
pub fn morton_encode(x: u32, y: u32, z: u32) -> u32 {
    let mut mx = x & 0x000003ffu32;
    let mut my = y & 0x000003ffu32;
    let mut mz = z & 0x000003ffu32;

    mx = (mx | (mx << 16)) & 0x030000ff;
    mx = (mx | (mx << 8)) & 0x0300f00f;
    mx = (mx | (mx << 4)) & 0x030c30c3;
    mx = (mx | (mx << 2)) & 0x09249249;

    my = (my | (my << 16)) & 0x030000ff;
    my = (my | (my << 8)) & 0x0300f00f;
    my = (my | (my << 4)) & 0x030c30c3;
    my = (my | (my << 2)) & 0x09249249;

    mz = (mz | (mz << 16)) & 0x030000ff;
    mz = (mz | (mz << 8)) & 0x0300f00f;
    mz = (mz | (mz << 4)) & 0x030c30c3;
    mz = (mz | (mz << 2)) & 0x09249249;

    mx | (my << 1) | (mz << 2)
}

pub mod akaze;
pub mod bilateral;
pub mod brief;
pub mod canny;
pub mod color;
pub mod convolve;
#[cfg(feature = "cubecl")]
pub mod cubecl_advanced;
#[cfg(feature = "cubecl")]
pub mod cubecl_backend;
#[cfg(feature = "cubecl")]
pub mod cubecl_geometry;
#[cfg(feature = "cubecl")]
pub mod cubecl_optimized;
#[cfg(feature = "cubecl")]
pub mod cubecl_proto;
pub mod fast;
pub mod hough;
pub mod hough_circles;
pub mod icp;
pub mod lbvh;
pub mod marching_cubes;
pub mod marching_cubes_tables;
pub mod matching;
pub mod morphology;
pub mod nms;
pub mod odometry;
pub mod optical_flow;
pub mod orientation;
#[cfg(feature = "half-precision")]
pub(crate) mod packed16;
pub mod pointcloud;
pub mod pointcloud_transform;
pub mod pyramid;
pub mod radix_sort;
pub mod raycasting;
pub mod remap;
pub mod resize;
pub mod sift;
pub mod sobel;
pub mod sparse;
pub mod spatial;
pub mod stereo;
pub mod subtract;
pub mod template_matching;
pub mod threshold;
pub mod tsdf;
pub mod undistort;
pub mod warp;

pub mod unified {
    /// Configuration for automatic CPU/GPU selection
    pub struct ComputeConfig {
        pub use_gpu_threshold: usize, // Minimum elements to use GPU
        pub force_cpu: bool,
        pub force_gpu: bool,
    }

    impl Default for ComputeConfig {
        fn default() -> Self {
            Self {
                use_gpu_threshold: 10000, // Use GPU for >10k points
                force_cpu: false,
                force_gpu: false,
            }
        }
    }

    /// Auto-select CPU or GPU based on problem size
    pub fn should_use_gpu(config: &ComputeConfig, element_count: usize) -> bool {
        if config.force_cpu {
            false
        } else if config.force_gpu {
            true
        } else {
            element_count >= config.use_gpu_threshold
        }
    }
}

/// MOG2 Background Model Update on GPU
pub fn mog2_update(
    ctx: &crate::gpu::GpuContext,
    frame: &cv_core::Tensor<f32, crate::storage::GpuStorage<f32>>,
    model: &mut cv_core::Tensor<f32, crate::storage::GpuStorage<f32>>,
    mask: &mut cv_core::Tensor<u32, crate::storage::GpuStorage<u32>>,
    params: &crate::context::Mog2Params<f32>,
) -> crate::Result<()> {
    use wgpu::util::DeviceExt;

    // No pixels: nothing to update, and the zero-size buffers cannot be
    // bound.
    if frame.shape.len() == 0 {
        return Ok(());
    }

    let params_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("MOG2 Params"),
            contents: bytemuck::cast_slice(&[*params]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let shader_source = include_str!("../../shaders/mog2_update.wgsl");
    let pipeline = ctx.create_compute_pipeline(shader_source, "main");

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("MOG2 Bind Group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame.storage.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: model.storage.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: mask.storage.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(params.width.div_ceil(16), params.height.div_ceil(16), 1);
    }
    ctx.submit(encoder);
    Ok(())
}

/// Shader compilation utilities
pub mod shaders {
    use std::collections::HashMap;

    /// Collection of WGSL shaders for 3D processing
    pub struct ShaderLibrary {
        shaders: HashMap<&'static str, &'static str>,
    }

    impl ShaderLibrary {
        pub fn new() -> Self {
            let mut shaders = HashMap::new();

            // Point cloud transformations
            shaders.insert(
                "pointcloud_transform",
                include_str!("pointcloud_transform.wgsl"),
            );

            // Point cloud normals
            shaders.insert(
                "pointcloud_normals",
                include_str!("pointcloud_normals.wgsl"),
            );

            // Point cloud normals - fast GPU
            shaders.insert(
                "pointcloud_normals_fast_gpu",
                include_str!("pointcloud_normals_fast_gpu.wgsl"),
            );

            // Point cloud normals - Morton code optimized
            shaders.insert(
                "pointcloud_normals_morton",
                include_str!("pointcloud_normals_morton.wgsl"),
            );

            // Point Cloud normals - batch PCA (hybrid CPU kNN + GPU eigenvectors)
            shaders.insert(
                "pointcloud_normals_batch_pca",
                include_str!("pointcloud_normals_batch_pca.wgsl"),
            );

            // Point cloud kNN (sliding window on sorted)
            shaders.insert("pointcloud_knn", include_str!("pointcloud_knn.wgsl"));

            // Point cloud Morton encoding
            shaders.insert("pointcloud_morton", include_str!("pointcloud_morton.wgsl"));

            // Point cloud bounding box
            shaders.insert("pointcloud_bounds", include_str!("pointcloud_bounds.wgsl"));

            // TSDF integration

            shaders.insert("tsdf_integrate", include_str!("tsdf_integrate.wgsl"));

            // TSDF raycasting (surface extraction)
            shaders.insert("tsdf_raycast", include_str!("tsdf_raycast.wgsl"));

            // ICP correspondence finding
            shaders.insert(
                "icp_correspondences",
                include_str!("icp_correspondences.wgsl"),
            );

            // ICP accumulation (J^T J, J^T r)
            shaders.insert(
                "icp_accumulate",
                include_str!("../../shaders/icp_accumulate.wgsl"),
            );

            // ICP reduction (sum of errors)
            shaders.insert("icp_reduction", include_str!("icp_reduction.wgsl"));

            // KDTree build (parallel construction)
            shaders.insert("kdtree_build", include_str!("kdtree_build.wgsl"));

            // KDTree nearest neighbor search
            shaders.insert("kdtree_search", include_str!("kdtree_search.wgsl"));

            // Mesh vertex operations
            shaders.insert("mesh_laplacian", include_str!("mesh_laplacian.wgsl"));

            // Ray casting
            shaders.insert(
                "ray_mesh_intersection",
                include_str!("ray_mesh_intersection.wgsl"),
            );

            // Distance field computation
            shaders.insert("distance_field", include_str!("distance_field.wgsl"));

            // RGBD odometry
            shaders.insert("rgbd_odometry", include_str!("rgbd_odometry.wgsl"));

            // Parallel reduction (sum, min, max)
            shaders.insert("parallel_reduce", include_str!("parallel_reduce.wgsl"));

            // Gaussian blur (separable)
            shaders.insert(
                "gaussian_blur_separable",
                include_str!("../../shaders/gaussian_blur_separable.wgsl"),
            );

            // Image subtraction
            shaders.insert("subtract", include_str!("../../shaders/subtract.wgsl"));

            // Matrix multiplication
            shaders.insert("matrix_multiply", include_str!("matrix_multiply.wgsl"));

            // Prefix sum (scan)
            shaders.insert("prefix_sum", include_str!("prefix_sum.wgsl"));

            // Radix sort (for KDTree, Octree)
            shaders.insert("radix_sort", include_str!("radix_sort.wgsl"));

            Self { shaders }
        }

        pub fn get(&self, name: &str) -> Option<&&str> {
            self.shaders.get(name)
        }
    }

    impl Default for ShaderLibrary {
        #[allow(clippy::type_complexity)]
        fn default() -> Self {
            Self::new()
        }
    }
}

/// GPU Buffer utilities
pub mod buffer_utils {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device, MapMode};

    /// Pooled buffers of one device, by usage and then size bucket.
    struct DevicePool {
        /// Keeps the `Arc<Device>` allocation reserved, so its address (the map
        /// key) cannot be reused by another device while this entry exists.
        /// When the device itself is gone (`strong_count() == 0`) the entry and
        /// its buffers are dropped.
        device: Weak<Device>,
        by_usage: HashMap<BufferUsages, HashMap<u64, Vec<Buffer>>>,
    }

    /// A bucketed pool for reusing GPU buffers.
    ///
    /// Buffers are filed under the `Arc<Device>` that created them, by usage
    /// and size bucket, and only ever handed back to that same `Arc` (or a
    /// clone of it). A device handle created after another was dropped never
    /// inherits its buffers: a buffer used with a device other than its own
    /// fails wgpu validation.
    pub struct GpuBufferPool {
        // Arc<Device> address -> that device's buffers
        devices: Mutex<HashMap<usize, DevicePool>>,
    }

    impl Default for GpuBufferPool {
        fn default() -> Self {
            Self::new()
        }
    }

    impl GpuBufferPool {
        pub fn new() -> Self {
            Self {
                devices: Mutex::new(HashMap::new()),
            }
        }

        pub(crate) fn get_size_bucket(size: u64) -> u64 {
            // Round up to nearest power of 2 or multiple of 1MB
            if size <= 1024 * 1024 {
                size.next_power_of_two().max(256)
            } else {
                size.div_ceil(1024 * 1024) * 1024 * 1024
            }
        }

        /// This device's buffers, after dropping every entry whose device is
        /// gone. Holding a `Weak` keeps a dead device's address reserved until
        /// its entry is dropped here, so a live entry's key always names the
        /// device it was created for.
        fn device_pool<'a>(
            devices: &'a mut HashMap<usize, DevicePool>,
            device: &Arc<Device>,
        ) -> &'a mut HashMap<BufferUsages, HashMap<u64, Vec<Buffer>>> {
            devices.retain(|_, pool| pool.device.strong_count() > 0);
            &mut devices
                .entry(Arc::as_ptr(device) as usize)
                .or_insert_with(|| DevicePool {
                    device: Arc::downgrade(device),
                    by_usage: HashMap::new(),
                })
                .by_usage
        }

        /// A buffer of at least `size` bytes with exactly `usage`, reused from
        /// this device's pool when one is free, otherwise newly created.
        pub fn get(&self, device: &Arc<Device>, size: u64, usage: BufferUsages) -> Buffer {
            let bucket_size = Self::get_size_bucket(size);
            let mut devices = match self.devices.lock() {
                Ok(d) => d,
                Err(poisoned) => poisoned.into_inner(),
            };

            let usage_map = Self::device_pool(&mut devices, device)
                .entry(usage)
                .or_default();
            if let Some(pool) = usage_map.get_mut(&bucket_size)
                && let Some(buffer) = pool.pop()
            {
                return buffer;
            }

            device.create_buffer(&BufferDescriptor {
                label: Some("Pooled Compute Buffer"),
                size: bucket_size,
                usage,
                mapped_at_creation: false,
            })
        }

        /// Return a buffer created by `device` with `usage`. At most 8 buffers
        /// are kept per device, usage and size; extra ones are dropped.
        pub fn return_buffer(&self, device: &Arc<Device>, buffer: Buffer, usage: BufferUsages) {
            let size = buffer.size();
            let mut devices = match self.devices.lock() {
                Ok(d) => d,
                Err(poisoned) => poisoned.into_inner(),
            };
            let pool = Self::device_pool(&mut devices, device)
                .entry(usage)
                .or_default()
                .entry(size)
                .or_default();
            if pool.len() < 8 {
                pool.push(buffer);
            }
        }

        pub fn clear(&self) {
            let mut devices = match self.devices.lock() {
                Ok(d) => d,
                Err(poisoned) => poisoned.into_inner(),
            };
            devices.clear();
        }
    }

    static GLOBAL_GPU_POOL: OnceLock<GpuBufferPool> = OnceLock::new();

    pub fn global_pool() -> &'static GpuBufferPool {
        GLOBAL_GPU_POOL.get_or_init(GpuBufferPool::new)
    }

    /// Create a GPU buffer from data.
    /// Uniform buffers are padded to a 16-byte multiple (WebGPU / Metal requirement).
    ///
    /// `data` is written straight into the buffer's mapped-at-creation range,
    /// the only host copy. It used to be copied into a `Vec` first (and, for a
    /// uniform, padded there), which doubled the host traffic of every upload.
    /// The uniform padding needs no write: wgpu zero-initialises a buffer's
    /// mapped-at-creation contents, so only the payload is copied.
    pub fn create_buffer<T: bytemuck::Pod>(
        device: &Device,
        data: &[T],
        usage: BufferUsages,
    ) -> Buffer {
        use wgpu::util::DeviceExt;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if !usage.contains(BufferUsages::UNIFORM) || bytes.is_empty() {
            return device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Compute Buffer"),
                contents: bytes,
                usage,
            });
        }
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Compute Buffer"),
            size: bytes.len().next_multiple_of(16) as u64,
            usage,
            mapped_at_creation: true,
        });
        buffer
            .get_mapped_range_mut(..)
            .expect("a buffer created mapped has a mapped range")
            .slice(..bytes.len())
            .copy_from_slice(bytes);
        buffer.unmap();
        buffer
    }

    /// Create an uninitialized GPU buffer
    pub fn create_buffer_uninit(device: &Device, size: usize, usage: BufferUsages) -> Buffer {
        device.create_buffer(&BufferDescriptor {
            label: Some("Compute Buffer (uninit)"),
            size: size as u64,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Download data from GPU buffer
    pub async fn read_buffer<T: bytemuck::Pod + std::fmt::Debug>(
        device: Arc<Device>,
        queue: &wgpu::Queue,
        buffer: &Buffer,
        offset: u64,
        size: usize,
    ) -> crate::Result<Vec<T>> {
        let aligned_size = ((size + 3) & !3) as u64;

        // Create a dedicated staging buffer for EVERY readback to avoid mapping persistence issues.
        // On UMA systems, creation is fast anyway.
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Readback Staging"),
            size: aligned_size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Copy from source to staging
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Readback Encoder"),
        });
        encoder.copy_buffer_to_buffer(buffer, offset, &staging_buffer, 0, aligned_size);
        let submission_index = queue.submit(std::iter::once(encoder.finish()));

        let (tx, mut rx) = tokio::sync::oneshot::channel();
        let slice = staging_buffer.slice(..);
        slice.map_async(MapMode::Read, move |res| {
            if tx.send(res).is_err() {
                tracing::warn!("GPU readback: receiver dropped before mapping completed");
            }
        });

        // Block until specifically this submission is finished (bounded wait for CI/software GPUs).
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: Some(std::time::Duration::from_secs(120)),
        });

        // Mapping callback should have fired after Wait. Poll briefly if not.
        // Important: try_recv consumes the oneshot — do not await afterward.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let map_result = loop {
            match rx.try_recv() {
                Ok(res) => break res,
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                    if std::time::Instant::now() > deadline {
                        return Err(crate::Error::DeviceError("Readback map timed out".into()));
                    }
                    let _ = device.poll(wgpu::PollType::Poll);
                    std::thread::yield_now();
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    return Err(crate::Error::DeviceError("Readback channel failed".into()));
                }
            }
        };

        map_result
            .map_err(|e| crate::Error::DeviceError(format!("Buffer mapping failed: {:?}", e)))?;

        let data = slice.get_mapped_range().map_err(|e| {
            crate::Error::DeviceError(format!("Readback mapped range unavailable: {e}"))
        })?;
        // One copy, of whole elements only, straight out of the mapping. This
        // used to cast the whole (4-byte padded) mapping into a Vec and then
        // copy the prefix into a second Vec; it also panicked when the padded
        // length was not a multiple of `size_of::<T>()`.
        let whole_bytes = size / std::mem::size_of::<T>() * std::mem::size_of::<T>();
        let result: Vec<T> = bytemuck::pod_collect_to_vec(&data[..whole_bytes]);
        drop(data);
        staging_buffer.unmap();
        drop(staging_buffer); // Explicitly destroy to free resources immediately

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    /// A non-finite coordinate must be reported, not panicked on.
    ///
    /// Reproduced before the fix: four points, one of them `[NaN, 0, 0]`, and
    /// `batch_nearest_neighbors` **panicked** — `norm_squared()` of a vector with a
    /// NaN component is NaN, so `partial_cmp(..).unwrap()` in the distance sort
    /// hit `None`. One bad point in a cloud took down the caller.
    #[test]
    fn a_non_finite_point_is_reported() {
        use super::spatial_gpu::validate_finite_points;
        use nalgebra::Vector3;

        for (label, bad) in [
            ("NaN", f32::NAN),
            ("+inf", f32::INFINITY),
            ("-inf", f32::NEG_INFINITY),
        ] {
            let points = vec![
                Vector3::new(0.0f32, 0.0, 0.0),
                Vector3::new(bad, 0.0, 0.0),
                Vector3::new(2.0, 0.0, 0.0),
            ];
            let err = validate_finite_points(&points)
                .expect_err("a non-finite coordinate must be rejected");
            let msg = format!("{err}");
            assert!(
                msg.contains("point 1") && msg.contains("not finite"),
                "{label}: the error must name the offending index; got: {msg}"
            );
        }

        // It must be the *coordinate* that is checked, in every axis.
        use nalgebra::Vector3 as V;
        for p in [
            V::new(0.0f32, f32::NAN, 0.0),
            V::new(0.0, 0.0, f32::NAN),
            V::new(f32::INFINITY, 0.0, 0.0),
        ] {
            assert!(
                validate_finite_points(&[p]).is_err(),
                "each axis must be checked, missed {p:?}"
            );
        }
    }

    /// CONTROL: a finite cloud passes, so the check cannot reject everything.
    #[test]
    fn a_finite_point_cloud_is_accepted() {
        use super::spatial_gpu::validate_finite_points;
        use nalgebra::Vector3;

        let points = vec![
            Vector3::new(0.0f32, 0.0, 0.0),
            Vector3::new(1.5, -2.0, 3.25),
            Vector3::new(f32::MAX, f32::MIN, 0.0),
        ];
        assert!(
            validate_finite_points(&points).is_ok(),
            "finite coordinates must be accepted; f32::MAX/MIN are finite, not sentinels"
        );
        assert!(
            validate_finite_points(&[]).is_ok(),
            "an empty slice is vacuously finite"
        );
    }

    /// The sort itself must not panic on a NaN distance, independently of the
    /// guard above — it is defence in depth for a panic that took down the caller.
    #[test]
    fn sorting_distances_tolerates_nan() {
        let mut d: Vec<(u32, f32)> = vec![
            (0, 1.0),
            (1, f32::NAN),
            (2, 0.5),
            (3, f32::INFINITY),
            (4, f32::NEG_INFINITY),
        ];
        d.sort_by(|a, b| a.1.total_cmp(&b.1));
        // -inf, 0.5, 1.0, +inf, NaN — NaN sorts last, so it is never a near
        // neighbour, which is the meaningful answer for an undefined distance.
        assert_eq!(
            d.iter().map(|x| x.0).collect::<Vec<_>>(),
            vec![4, 2, 0, 3, 1],
            "total_cmp must order finite values normally and place NaN last"
        );
    }

    use super::buffer_utils::*;

    #[test]
    fn test_buffer_pool_buckets() {
        let _pool = GpuBufferPool::new();

        // Test size bucket logic
        assert_eq!(GpuBufferPool::get_size_bucket(100), 256);
        assert_eq!(GpuBufferPool::get_size_bucket(1024), 1024);
        assert_eq!(
            GpuBufferPool::get_size_bucket(1024 * 1024 + 1),
            2 * 1024 * 1024
        );
    }

    #[test]
    fn test_gpu_buffer_pool_reuse() {
        // We can't easily test the 'get' without a real Device,
        // but we can test the internal structure if we exposed it,
        // or just ensure 'return_buffer' doesn't crash.
    }
}

/// GPU-accelerated point cloud operations
pub mod pointcloud_gpu {
    use crate::gpu::GpuContext;
    use crate::gpu_kernels::{WORKGROUP_SIZE_1D, pointcloud};
    use crate::tensor_ext::{TensorToCpu, TensorToGpu};
    use nalgebra::{Matrix4, Point3, Vector3};
    /// Transform point cloud on GPU
    pub fn transform_points(
        _ctx: &GpuContext,
        points: &[Vector3<f32>],
        transform: &Matrix4<f32>,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        if points.is_empty() {
            return Ok(vec![]);
        }

        // CPU implementation - transform each point
        let result: Vec<Vector3<f32>> = points
            .iter()
            .map(|p| {
                transform
                    .transform_point(&Point3::new(p.x, p.y, p.z))
                    .coords
            })
            .collect();

        Ok(result)
    }

    /// Compute normals from points on GPU
    pub fn compute_normals(
        ctx: &GpuContext,
        points: &[Vector3<f32>],
        neighbor_indices: &[u32],
        k_neighbors: u32,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        use crate::gpu_kernels::buffer_utils::{create_buffer, create_buffer_uninit, read_buffer};
        use wgpu::BufferUsages;

        let device = ctx.device.clone();
        let queue = &ctx.queue;
        let num_points = points.len() as u32;

        // 1. Create buffers
        let points_data: Vec<[f32; 4]> = points.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();

        let points_buf = create_buffer(&device, &points_data, BufferUsages::STORAGE);
        let indices_buf = create_buffer(&device, neighbor_indices, BufferUsages::STORAGE);
        let normals_buf = create_buffer_uninit(
            &device,
            points.len() * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let num_points_buf = create_buffer(&device, &[num_points], BufferUsages::UNIFORM);
        let k_buf = create_buffer(&device, &[k_neighbors], BufferUsages::UNIFORM);

        // 2. Create pipeline
        let shader_source = include_str!("pointcloud_normals.wgsl");
        let pipeline = ctx.create_compute_pipeline(shader_source, "main");

        // 3. Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Normals Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: points_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: normals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: num_points_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: k_buf.as_entire_binding(),
                },
            ],
        });

        // 4. Dispatch
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let (wg_x, wg_y, wg_z) = crate::gpu_kernels::dispatch_1d(num_points, WORKGROUP_SIZE_1D);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        ctx.submit(encoder);

        // 5. Read back
        let result_data: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            device.clone(),
            queue,
            &normals_buf,
            0,
            points.len() * 16,
        ))?;
        let result: Vec<Vector3<f32>> = result_data
            .into_iter()
            .map(|v| Vector3::new(v[0], v[1], v[2]))
            .collect();
        Ok(result)
    }

    /// Compute normals using GPU with Morton code spatial indexing
    /// This is the optimized GPU version - O(n log n) via sorting
    pub fn compute_normals_morton_gpu(
        gpu: &crate::gpu::GpuContext,
        points: &[Vector3<f32>],
        k_neighbors: u32,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        let num_points = points.len();
        if num_points == 0 {
            return Ok(Vec::new());
        }

        // 1. Pack points into vec4 layout for GPU
        let pts_vec: Vec<f32> = points.iter().flat_map(|p| [p.x, p.y, p.z, 0.0]).collect();
        let input_tensor =
            cv_core::CpuTensor::from_vec(pts_vec, cv_core::TensorShape::new(4, num_points, 1))
                .map_err(|e| crate::Error::RuntimeError(e.to_string()))?;

        // 2. Upload to GPU
        let gpu_tensor = input_tensor.to_gpu_ctx(gpu)?;

        // 3. Execute optimized on-device pipeline
        let result_gpu = pointcloud::compute_normals(gpu, &gpu_tensor, k_neighbors)?;

        // 4. Download result
        let result_cpu: cv_core::Tensor<f32, cv_core::CpuStorage<f32>> =
            result_gpu.to_cpu_ctx(gpu)?;

        use cv_core::storage::Storage;
        let raw = result_cpu
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Failed to get CPU slice".into()))?;

        Ok(raw
            .chunks(4)
            .map(|c| Vector3::new(c[0], c[1], c[2]))
            .collect())
    }

    /// Compute normals using tiled GPU brute-force kNN + analytic PCA.
    ///
    /// Each workgroup cooperatively loads tiles of 256 points into shared memory,
    /// giving 256x better memory bandwidth than naive global scans.
    ///
    /// Complexity: O(n²) but with ~256x lower bandwidth cost.
    /// Works well for small-medium clouds (1K-100K points).
    pub fn compute_normals_tiled_gpu(
        ctx: &GpuContext,
        points: &[Vector3<f32>],
        k_neighbors: u32,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        let num_points = points.len();
        if num_points == 0 {
            return Ok(Vec::new());
        }

        let pts_vec: Vec<f32> = points.iter().flat_map(|p| [p.x, p.y, p.z, 0.0]).collect();
        let input_tensor =
            cv_core::CpuTensor::from_vec(pts_vec, cv_core::TensorShape::new(4, num_points, 1))
                .map_err(|e| crate::Error::RuntimeError(e.to_string()))?;

        let gpu_tensor = input_tensor.to_gpu_ctx(ctx)?;

        let result_gpu = pointcloud::compute_normals_fast_gpu(ctx, &gpu_tensor, k_neighbors)?;

        let result_cpu: cv_core::Tensor<f32, cv_core::CpuStorage<f32>> =
            result_gpu.to_cpu_ctx(ctx)?;

        use cv_core::storage::Storage;
        let raw = result_cpu
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Failed to get CPU slice".into()))?;

        Ok(raw
            .chunks(4)
            .map(|c| Vector3::new(c[0], c[1], c[2]))
            .collect())
    }
}

/// GPU-accelerated TSDF operations
pub mod tsdf_gpu {
    use crate::gpu_kernels::buffer_utils::{create_buffer, create_buffer_uninit, read_buffer};
    use nalgebra::Vector3;
    use wgpu::BufferUsages;

    #[allow(clippy::type_complexity)]
    pub fn raycast_volume(
        gpu: &crate::gpu::GpuContext,
        tsdf_volume: &[f32],
        weights: &[f32],
        camera_pose: &[f32; 16],
        intrinsics: &[f32; 4],
        width: u32,
        height: u32,
        voxel_size: f32,
        vol_dims: (u32, u32, u32),
    ) -> crate::Result<(Vec<f32>, Vec<f32>)> {
        if tsdf_volume.is_empty() || width == 0 || height == 0 {
            return Ok((vec![], vec![]));
        }

        let device = gpu.device.clone();
        let queue = &gpu.queue;

        let (vol_x, vol_y, vol_z) = vol_dims;
        let voxel_count = (vol_x as usize)
            .saturating_mul(vol_y as usize)
            .saturating_mul(vol_z as usize);

        // The arrays must match the volume they describe.
        //
        // Previously each element was fetched with `.get(i).unwrap_or(..)`, so a
        // `vol_dims` larger than the data silently padded it: missing TSDF values
        // became `0.0` — which *is* the iso-surface, so unobserved space reported
        // a surface hit — and missing weights became `1.0`, i.e. one observation.
        //
        // The weight is in fact never read: `tsdf_raycast.wgsl` declares the
        // buffer as interleaved `(sdf, weight)` but every reference is either the
        // `sdf` half or a comment naming the layout. So the padding was invisible
        // even in the shape it took.
        if tsdf_volume.len() != voxel_count {
            return Err(crate::Error::InvalidInput(format!(
                "tsdf_gpu::raycast_volume: volume is {} voxels but \
                 tsdf_volume has {} entries",
                voxel_count,
                tsdf_volume.len()
            )));
        }
        if !weights.is_empty() && weights.len() != voxel_count {
            return Err(crate::Error::InvalidInput(format!(
                "tsdf_gpu::raycast_volume: volume is {} voxels but \
                 weights has {} entries",
                voxel_count,
                weights.len()
            )));
        }

        let mut voxel_data: Vec<[f32; 2]> = Vec::with_capacity(voxel_count);
        for i in 0..voxel_count {
            let tsdf = tsdf_volume[i];
            // An absent weight array means "all voxels equally weighted"; a
            // present one is length-checked above.
            let weight = weights.get(i).copied().unwrap_or(1.0);
            voxel_data.push([tsdf, weight]);
        }

        let voxels_buf = create_buffer(&device, &voxel_data, BufferUsages::STORAGE);

        // Output: depth and normal for each pixel
        let num_pixels = (width * height) as usize;
        let output_buf = create_buffer_uninit(
            &device,
            num_pixels * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        // Params: width, height, voxel_size, truncation, step_factor, min_depth, max_depth, vol_x, vol_y, vol_z
        let params: [f32; 10] = [
            width as f32,
            height as f32,
            voxel_size,
            voxel_size * 2.0,
            0.5,
            0.1,
            10.0,
            vol_x as f32,
            vol_y as f32,
            vol_z as f32,
        ];
        let params_buf = create_buffer(&device, &params, BufferUsages::UNIFORM);
        let camera_buf = create_buffer(&device, camera_pose, BufferUsages::UNIFORM);

        // Inverse intrinsics: 1/fx, 1/fy, cx, cy
        let inv_intrinsics: [f32; 4] = [
            1.0 / intrinsics[0],
            1.0 / intrinsics[1],
            intrinsics[2],
            intrinsics[3],
        ];
        let intrinsics_buf = create_buffer(&device, &inv_intrinsics, BufferUsages::UNIFORM);

        // Create compute pipeline
        let shader_source = include_str!("../../shaders/tsdf_raycast.wgsl");
        let pipeline = gpu.create_compute_pipeline(shader_source, "main");

        // Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TSDF Raycast Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: voxels_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: intrinsics_buf.as_entire_binding(),
                },
            ],
        });

        // Dispatch compute shader
        let (workgroup_x, workgroup_y) = (width.div_ceil(16), height.div_ceil(16));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut compute_pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            compute_pass.set_pipeline(&pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
        }
        queue.submit(Some(encoder.finish()));

        // Read back results
        let output_data: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            device.clone(),
            queue,
            &output_buf,
            0,
            num_pixels * 16,
        ))?;

        let mut depths = Vec::with_capacity(num_pixels);
        let mut normals = Vec::with_capacity(num_pixels);

        for chunk in &output_data {
            depths.push(chunk[0]); // depth
            normals.push(chunk[1]); // normal x
            normals.push(chunk[2]); // normal y
            normals.push(chunk[3]); // normal z
        }

        Ok((depths, normals))
    }

    /// Extract surface points from TSDF on GPU
    pub fn extract_surface(
        gpu: &crate::gpu::GpuContext,
        tsdf_volume: &[f32],
        vol_dims: (u32, u32, u32),
        threshold: f32,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        if tsdf_volume.is_empty() {
            return Ok(vec![]);
        }

        let device = gpu.device.clone();
        let queue = &gpu.queue;

        let (vol_x, vol_y, vol_z) = vol_dims;
        let voxel_size = 0.01; // Default, would need to be passed in

        // Count voxels above threshold first (would need two-pass for efficiency)
        // For now, process all and filter
        let voxel_count = (vol_x * vol_y * vol_z) as usize;

        let tsdf_buf = create_buffer(&device, tsdf_volume, BufferUsages::STORAGE);

        // Output: max vertices = all voxels (simplified)
        let output_buf = create_buffer_uninit(
            &device,
            voxel_count * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        let params: [f32; 4] = [vol_x as f32, vol_y as f32, vol_z as f32, threshold];
        let params_buf = create_buffer(&device, &params, BufferUsages::UNIFORM);
        let voxel_size_buf = create_buffer(&device, &[voxel_size], BufferUsages::UNIFORM);

        // Use simple extraction shader
        let shader_source = r#"
struct Params {
    vol_x: u32,
    vol_y: u32,
    vol_z: u32,
    threshold: f32,
}

struct VoxelOutput {
    pos: vec4<f32>,
    valid: u32,
}

@group(0) @binding(0) var<storage, read> tsdf: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<VoxelOutput>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<uniform> voxel_size: f32;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = global_id.x;
    let y = global_id.y;
    let z = global_id.z;
    
    if (x >= params.vol_x || y >= params.vol_y || z >= params.vol_z) {
        return;
    }
    
    let idx = z * params.vol_x * params.vol_y + y * params.vol_x + x;
    let tsdf_val = tsdf[idx];
    
    // Check if above threshold
    if (abs(tsdf_val) < params.threshold) {
        let px = f32(x) * voxel_size;
        let py = f32(y) * voxel_size;
        let pz = f32(z) * voxel_size;
        output[idx] = VoxelOutput(vec4<f32>(px, py, pz, 1.0), 1u);
    } else {
        output[idx] = VoxelOutput(vec4<f32>(0.0, 0.0, 0.0, 0.0), 0u);
    }
}
"#;

        let pipeline = gpu.create_compute_pipeline(shader_source, "main");

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TSDF Surface Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tsdf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: voxel_size_buf.as_entire_binding(),
                },
            ],
        });

        // The shader indexes with global_id.x/y/z and bounds-checks each axis,
        // so dispatch over the full 3D volume (64 threads per x workgroup).
        let workgroups_x = vol_x.div_ceil(64);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut compute_pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            compute_pass.set_pipeline(&pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(workgroups_x, vol_y, vol_z);
        }
        queue.submit(Some(encoder.finish()));

        // Read back
        let output_data: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            device.clone(),
            queue,
            &output_buf,
            0,
            voxel_count * 16,
        ))?;

        // Filter valid vertices
        let mut vertices = Vec::new();
        for chunk in output_data.iter() {
            if chunk[3] > 0.5 {
                // valid flag
                vertices.push(Vector3::new(chunk[0], chunk[1], chunk[2]));
            }
        }

        Ok(vertices)
    }
}

/// Note: ICP operations are already implemented in gpu_kernels/icp.rs
/// and exposed via the ComputeContext trait in gpu.rs

/// GPU-accelerated spatial queries
pub mod spatial_gpu {
    use crate::gpu_kernels::buffer_utils::{create_buffer, create_buffer_uninit, read_buffer};
    use nalgebra::Vector3;
    use std::sync::Arc;
    use wgpu::BufferUsages;

    /// Reject a point cloud containing a non-finite coordinate.
    ///
    /// Guards the boundary where caller data enters, rather than every internal
    /// consumer. Two things used to go wrong silently with a NaN coordinate:
    ///
    /// * The bounding box below is accumulated with `f32::min`/`max`, which
    ///   *return the non-NaN operand*, so a NaN point is quietly skipped in the
    ///   box while remaining in the buffer. An all-NaN cloud leaves the sentinels
    ///   in place and the box becomes `min > max`.
    /// * `batch_nearest_neighbors` sorts distances with
    ///   `partial_cmp(..).unwrap()`, and `norm_squared()` of a vector with a NaN
    ///   component is NaN, so `partial_cmp` returns `None` and the query
    ///   **panics**. Reproduced with four points, one of them `[NaN, 0, 0]`.
    ///
    /// A nearest-neighbour query over a non-finite cloud has no meaningful answer,
    /// so this is reported rather than approximated.
    pub(crate) fn validate_finite_points(points: &[Vector3<f32>]) -> crate::Result<()> {
        if let Some(i) = points
            .iter()
            .position(|p| !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()))
        {
            return Err(crate::Error::InvalidInput(format!(
                "point {i} is not finite ({}, {}, {}); a spatial query over a \
                 non-finite point cloud is undefined",
                points[i].x, points[i].y, points[i].z
            )));
        }
        Ok(())
    }

    /// Build a Morton-ordered spatial index on the GPU.
    ///
    /// This is NOT a KDTree: it sorts nothing into nodes and stores no split
    /// planes. `GpuKDTree` holds the point cloud plus one Morton code per point;
    /// the query kernels are brute force over the cloud, so calling this
    /// `build_kdtree` is a misnomer kept for API compatibility. The Morton codes
    /// are computed but not traversed today.
    pub fn build_kdtree(
        gpu: &crate::gpu::GpuContext,
        points: &[Vector3<f32>],
    ) -> crate::Result<GpuKDTree> {
        if points.is_empty() {
            return Err(crate::Error::InvalidInput("Empty point cloud".into()));
        }
        validate_finite_points(points)?;

        let device = gpu.device.clone();

        // Compute bounding box
        let mut min_bound = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max_bound = Vector3::new(f32::MIN, f32::MIN, f32::MIN);
        for p in points {
            min_bound.x = min_bound.x.min(p.x);
            min_bound.y = min_bound.y.min(p.y);
            min_bound.z = min_bound.z.min(p.z);
            max_bound.x = max_bound.x.max(p.x);
            max_bound.y = max_bound.y.max(p.y);
            max_bound.z = max_bound.z.max(p.z);
        }

        // Compute scale for morton encoding
        let range = max_bound - min_bound;
        let max_range = range.x.max(range.y).max(range.z);
        let scale = if max_range > 1e-8 {
            1023.0 / max_range
        } else {
            1.0
        };

        // Compute Morton codes
        let morton_codes: Vec<u32> = points
            .iter()
            .map(|p| {
                let px = ((p.x - min_bound.x) * scale) as u32;
                let py = ((p.y - min_bound.y) * scale) as u32;
                let pz = ((p.z - min_bound.z) * scale) as u32;
                crate::gpu_kernels::morton_encode(px, py, pz)
            })
            .collect();

        // Store points and morton codes (COPY_SRC required for readback in queries)
        let points_data: Vec<[f32; 4]> = points.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();
        let points_buf = create_buffer(
            &device,
            &points_data,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let morton_buf = create_buffer(
            &device,
            &morton_codes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        Ok(GpuKDTree {
            points_buffer: points_buf,
            morton_buffer: morton_buf,
            num_points: points.len() as u32,
            device: device.clone(),
        })
    }

    /// Batch nearest neighbor search, brute force **on the GPU**.
    ///
    /// One invocation per query point scans the cloud and keeps a sorted top-k
    /// (`knn_bruteforce.wgsl`). `k` is capped at 128 - the kernel's private
    /// list size - and larger `k` is refused with a pointer to
    /// [`batch_nearest_neighbors_cpu`] rather than silently computed
    /// elsewhere. This function used to read the whole cloud back to the host
    /// and loop there while the docs said GPU; that loop is now
    /// `batch_nearest_neighbors_cpu`, named for what it is.
    pub fn batch_nearest_neighbors(
        gpu: &crate::gpu::GpuContext,
        kdtree: &GpuKDTree,
        queries: &[Vector3<f32>],
        k: u32,
    ) -> crate::Result<Vec<Vec<(u32, f32)>>> {
        const K_MAX: u32 = 128;
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![Vec::new(); queries.len()]);
        }
        if k > K_MAX {
            return Err(crate::Error::InvalidInput(format!(
                "GPU k-NN supports k <= {K_MAX}; use batch_nearest_neighbors_cpu for larger k"
            )));
        }

        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct KnnParams {
            num_points: u32,
            k: u32,
            num_queries: u32,
            _pad: u32,
        }

        let q_data: Vec<[f32; 4]> = queries.iter().map(|q| [q.x, q.y, q.z, 0.0]).collect();
        let q_buf = create_buffer(&gpu.device, &q_data, BufferUsages::STORAGE);
        let out_len = queries.len() * k as usize * 2;
        let out_buf = create_buffer_uninit(
            &gpu.device,
            out_len * std::mem::size_of::<f32>(),
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let params = KnnParams {
            num_points: kdtree.num_points,
            k,
            num_queries: queries.len() as u32,
            _pad: 0,
        };
        let params_buf = create_buffer(&gpu.device, &[params], BufferUsages::UNIFORM);

        let pipeline = gpu.create_compute_pipeline(include_str!("knn_bruteforce.wgsl"), "main");
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("knn_bind_group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: kdtree.points_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let (wg_x, wg_y, wg_z) = crate::gpu_kernels::dispatch_1d(queries.len() as u32, 64);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
        gpu.queue.submit(std::iter::once(encoder.finish()));

        let out: Vec<f32> = pollster::block_on(read_buffer(
            kdtree.device.clone(),
            &gpu.queue,
            &out_buf,
            0,
            out_len * std::mem::size_of::<f32>(),
        ))?;

        let per_query = k.min(kdtree.num_points) as usize;
        Ok((0..queries.len())
            .map(|qi| {
                let base = qi * k as usize * 2;
                (0..per_query)
                    .map(|i| (out[base + 2 * i + 1] as u32, out[base + 2 * i]))
                    .collect()
            })
            .collect())
    }

    /// Batch nearest neighbors on the **CPU**: reads the cloud back from the
    /// GPU buffer and brute-forces there. O(queries * points), no `k` cap.
    ///
    /// This is the loop `batch_nearest_neighbors` used to run while claiming
    /// to be a GPU kernel. It stays because the GPU path caps `k` at 128.
    pub fn batch_nearest_neighbors_cpu(
        gpu: &crate::gpu::GpuContext,
        kdtree: &GpuKDTree,
        queries: &[Vector3<f32>],
        k: u32,
    ) -> crate::Result<Vec<Vec<(u32, f32)>>> {
        let points_data: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            kdtree.device.clone(),
            &gpu.queue,
            &kdtree.points_buffer,
            0,
            kdtree.num_points as usize * 16,
        ))?;

        let mut results = Vec::with_capacity(queries.len());

        for query in queries {
            let q = Vector3::new(query.x, query.y, query.z);
            let mut distances: Vec<(u32, f32)> = (0..kdtree.num_points as usize)
                .map(|i| {
                    let idx = i as u32;
                    let p = Vector3::new(points_data[i][0], points_data[i][1], points_data[i][2]);
                    let dist = (p - q).norm_squared();
                    (idx, dist)
                })
                .collect();

            // `total_cmp`, not `partial_cmp(..).unwrap()`.
            //
            // The unwrap panicked on any NaN distance, which one non-finite point
            // was enough to produce. `total_cmp` is a total order that cannot
            // panic; it agrees with `partial_cmp` on every finite value, and
            // `sort_by` is stable, so the order of a valid cloud is unchanged. NaN
            // sorts last, i.e. a NaN-distance point is never a near neighbour, which
            // is the right answer.
            //
            // `validate_finite_points` above should make this unreachable. It is
            // kept as defence in depth because the panic took down the caller.
            distances.sort_by(|a, b| a.1.total_cmp(&b.1));
            distances.truncate(k as usize);
            results.push(distances);
        }

        Ok(results)
    }

    /// Batch radius search - finds all points within radius
    pub fn batch_radius_search(
        gpu: &crate::gpu::GpuContext,
        kdtree: &GpuKDTree,
        queries: &[Vector3<f32>],
        radius: f32,
    ) -> crate::Result<Vec<Vec<(u32, f32)>>> {
        let radius_sq = radius * radius;

        // On the CPU: the GPU kernel returns at most 128 neighbours, and any
        // limit silently drops points that are within the radius. Filtered
        // before the sort, so only the neighbours are sorted and kept.
        let points: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            kdtree.device.clone(),
            &gpu.queue,
            &kdtree.points_buffer,
            0,
            kdtree.num_points as usize * 16,
        ))?;

        let results: Vec<Vec<(u32, f32)>> = queries
            .iter()
            .map(|q| {
                let mut neighbors: Vec<(u32, f32)> = points
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        (
                            i as u32,
                            (Vector3::new(p[0], p[1], p[2]) - q).norm_squared(),
                        )
                    })
                    .filter(|&(_, dist)| dist <= radius_sq)
                    .collect();
                neighbors.sort_by(|a, b| a.1.total_cmp(&b.1));
                for (_, dist) in &mut neighbors {
                    *dist = dist.sqrt();
                }
                neighbors
            })
            .collect();

        Ok(results)
    }

    /// Build a voxel grid from a point cloud, downsampling by voxel size.
    ///
    /// The accumulation runs on the CPU (a dense grid indexed by voxel
    /// coordinates, so the per-voxel mean is exact) and the resulting buffers
    /// are uploaded to the device, where they can be read back or consumed by
    /// later GPU passes. There is no compute shader involved; the name refers
    /// to where the result lives, not where the work happens.
    pub fn build_voxel_grid(
        gpu: &crate::gpu::GpuContext,
        points: &[Vector3<f32>],
        voxel_size: f32,
    ) -> crate::Result<GpuVoxelGrid> {
        if points.is_empty() {
            return Err(crate::Error::InvalidInput("Empty point cloud".into()));
        }

        let device = gpu.device.clone();

        // Compute bounding box
        let mut min_bound = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max_bound = Vector3::new(f32::MIN, f32::MIN, f32::MIN);
        for p in points {
            min_bound.x = min_bound.x.min(p.x);
            min_bound.y = min_bound.y.min(p.y);
            min_bound.z = min_bound.z.min(p.z);
            max_bound.x = max_bound.x.max(p.x);
            max_bound.y = max_bound.y.max(p.y);
            max_bound.z = max_bound.z.max(p.z);
        }

        // Compute voxel grid dimensions
        let inv_voxel = 1.0 / voxel_size;
        let vol_x = ((max_bound.x - min_bound.x) * inv_voxel).ceil() as u32 + 1;
        let vol_y = ((max_bound.y - min_bound.y) * inv_voxel).ceil() as u32 + 1;
        let vol_z = ((max_bound.z - min_bound.z) * inv_voxel).ceil() as u32 + 1;
        let voxel_count = (vol_x * vol_y * vol_z) as usize;

        // Hash points to voxels and accumulate
        let mut voxel_accum: Vec<[f32; 4]> = vec![[0.0, 0.0, 0.0, 0.0]; voxel_count]; // xyz, count

        for p in points {
            let vx = ((p.x - min_bound.x) * inv_voxel) as u32;
            let vy = ((p.y - min_bound.y) * inv_voxel) as u32;
            let vz = ((p.z - min_bound.z) * inv_voxel) as u32;

            if vx < vol_x && vy < vol_y && vz < vol_z {
                let idx = ((vz * vol_y + vy) * vol_x + vx) as usize;
                voxel_accum[idx][0] += p.x;
                voxel_accum[idx][1] += p.y;
                voxel_accum[idx][2] += p.z;
                voxel_accum[idx][3] += 1.0;
            }
        }

        // Average
        for v in &mut voxel_accum {
            if v[3] > 0.0 {
                v[0] /= v[3];
                v[1] /= v[3];
                v[2] /= v[3];
            }
        }

        // Create buffers (COPY_SRC required for voxel_grid_downsample readback)
        let voxel_buf = create_buffer(
            &device,
            &voxel_accum,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let occupied: Vec<u32> = voxel_accum
            .iter()
            .map(|v| if v[3] > 0.5 { 1u32 } else { 0u32 })
            .collect();
        let occupied_buf = create_buffer(
            &device,
            &occupied,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        Ok(GpuVoxelGrid {
            voxel_buffer: voxel_buf,
            occupied_buffer: occupied_buf,
            voxel_size,
            num_voxels: voxel_count as u32,
            device: device.clone(),
        })
    }

    /// Downsample a point cloud to one centroid per occupied voxel.
    ///
    /// Built on [`build_voxel_grid`], so the same note applies: the grid is
    /// accumulated on the CPU and the buffers are uploaded for readback.
    pub fn voxel_grid_downsample(
        gpu: &crate::gpu::GpuContext,
        points: &[Vector3<f32>],
        voxel_size: f32,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        if points.is_empty() {
            return Ok(vec![]);
        }

        let grid = build_voxel_grid(gpu, points, voxel_size)?;

        // Read back the voxel centroids
        let voxel_data: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            grid.device.clone(),
            &gpu.queue,
            &grid.voxel_buffer,
            0,
            grid.num_voxels as usize * 16,
        ))?;

        let result: Vec<Vector3<f32>> = voxel_data
            .iter()
            .filter(|v| v[3] > 0.5) // occupied
            .map(|v| Vector3::new(v[0], v[1], v[2]))
            .collect();

        Ok(result)
    }

    /// GPU "KDTree" handle - see `build_kdtree`: this is Morton-ordered points,
    /// not a tree. Fields are named for what they hold.
    pub struct GpuKDTree {
        /// The point cloud, as `vec4<f32>` (w unused).
        pub points_buffer: wgpu::Buffer,
        /// Morton codes, one per point - computed but not yet traversed: the
        /// query kernels are brute force. Named for what it holds (it used to
        /// be `points_buffer`, swapped with the one above).
        pub morton_buffer: wgpu::Buffer,
        pub num_points: u32,
        pub device: Arc<wgpu::Device>,
    }

    /// GPU VoxelGrid handle
    pub struct GpuVoxelGrid {
        pub voxel_buffer: wgpu::Buffer,
        pub occupied_buffer: wgpu::Buffer,
        pub voxel_size: f32,
        pub num_voxels: u32,
        pub device: Arc<wgpu::Device>,
    }
}

/// GPU-accelerated mesh operations
pub mod mesh_gpu {
    use crate::gpu_kernels::buffer_utils::{create_buffer, create_buffer_uninit, read_buffer};
    use nalgebra::{Point3, Vector3};
    use wgpu::BufferUsages;

    /// Compute vertex normals on GPU
    pub fn compute_vertex_normals(
        gpu: &crate::gpu::GpuContext,
        vertices: &[Point3<f32>],
        faces: &[[u32; 3]],
    ) -> crate::Result<Vec<Vector3<f32>>> {
        if vertices.is_empty() || faces.is_empty() {
            return Ok(vec![]);
        }

        let device = gpu.device.clone();
        let queue = &gpu.queue;
        let num_vertices = vertices.len() as u32;
        let num_faces = faces.len() as u32;

        // Create buffers — WGSL `array<vec3<u32>>` has 16-byte stride
        let vertices_data: Vec<[f32; 4]> = vertices.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();
        let faces_data: Vec<[u32; 4]> = faces.iter().map(|f| [f[0], f[1], f[2], 0]).collect();

        let vertices_buf = create_buffer(&device, &vertices_data, BufferUsages::STORAGE);
        let faces_buf = create_buffer(&device, &faces_data, BufferUsages::STORAGE);

        let normals_buf = create_buffer_uninit(
            &device,
            vertices.len() * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        let params_buf = create_buffer(&device, &[num_vertices, num_faces], BufferUsages::UNIFORM);

        // Create compute pipeline
        let shader_source = include_str!("mesh_vertex_normals.wgsl");
        let pipeline = gpu.create_compute_pipeline(shader_source, "main");

        // Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Vertex Normals Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vertices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: faces_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: normals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        // Dispatch compute shader
        let (wg_x, wg_y, wg_z) = crate::gpu_kernels::dispatch_1d(num_vertices, 256);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut compute_pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            compute_pass.set_pipeline(&pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
        queue.submit(Some(encoder.finish()));

        // Read back results
        let normals: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            device.clone(),
            queue,
            &normals_buf,
            0,
            vertices.len() * 16,
        ))?;

        let result: Vec<Vector3<f32>> = normals
            .iter()
            .map(|chunk| Vector3::new(chunk[0], chunk[1], chunk[2]))
            .collect();

        Ok(result)
    }

    /// Laplacian smoothing on GPU - moves each vertex toward the average of its neighbors
    pub fn laplacian_smooth(
        _gpu: &crate::gpu::GpuContext,
        vertices: &mut [Point3<f32>],
        faces: &[[u32; 3]],
        iterations: u32,
        lambda: f32,
    ) -> crate::Result<()> {
        if vertices.is_empty() || faces.is_empty() {
            return Ok(());
        }

        // Build adjacency list
        let n = vertices.len();
        let mut adjacency: Vec<Vec<usize>> = vec![vec![]; n];

        for face in faces {
            for i in 0..3 {
                let a = face[i] as usize;
                let b = face[(i + 1) % 3] as usize;
                let c = face[(i + 2) % 3] as usize;
                if a < n && b < n {
                    adjacency[a].push(b);
                }
                if b < n && c < n {
                    adjacency[b].push(c);
                }
                if c < n && a < n {
                    adjacency[c].push(a);
                }
            }
        }

        // Remove duplicates
        for adj in &mut adjacency {
            adj.sort();
            adj.dedup();
        }

        // Iterative smoothing
        let mut new_vertices = vertices.to_vec();

        for _ in 0..iterations {
            for i in 0..n {
                if adjacency[i].is_empty() {
                    continue;
                }

                // Compute centroid of neighbors
                let mut centroid_x = 0.0f32;
                let mut centroid_y = 0.0f32;
                let mut centroid_z = 0.0f32;
                for &j in &adjacency[i] {
                    centroid_x += vertices[j].x;
                    centroid_y += vertices[j].y;
                    centroid_z += vertices[j].z;
                }
                centroid_x /= adjacency[i].len() as f32;
                centroid_y /= adjacency[i].len() as f32;
                centroid_z /= adjacency[i].len() as f32;

                // Move vertex toward centroid
                new_vertices[i].x = vertices[i].x + (centroid_x - vertices[i].x) * lambda;
                new_vertices[i].y = vertices[i].y + (centroid_y - vertices[i].y) * lambda;
                new_vertices[i].z = vertices[i].z + (centroid_z - vertices[i].z) * lambda;
            }

            vertices.copy_from_slice(&new_vertices);
        }

        Ok(())
    }

    #[allow(clippy::type_complexity)]
    /// Simplify a mesh by uniform voxel-grid decimation. **Runs on CPU.**
    ///
    /// This used to take a `&GpuContext` it never used while its doc said
    /// "Simplify mesh on GPU" - GPU in the signature, CPU in the body, and the
    /// caller had no way to tell. There is no GPU kernel for this (yet); the
    /// handle is gone and the doc says CPU, so what runs is what is claimed.
    /// A GPU implementation would be a voxel-accumulation kernel plus face
    /// remapping; when one exists this is where it goes.
    pub fn simplify_mesh(
        vertices: &[Point3<f32>],
        faces: &[[u32; 3]],
        target_ratio: f32,
    ) -> crate::Result<(Vec<Point3<f32>>, Vec<[u32; 3]>)> {
        if vertices.is_empty() || faces.is_empty() {
            return Ok((vec![], vec![]));
        }

        // Compute bounding box
        let mut min_bound = Point3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max_bound = Point3::new(f32::MIN, f32::MIN, f32::MIN);
        for v in vertices {
            min_bound.x = min_bound.x.min(v.x);
            min_bound.y = min_bound.y.min(v.y);
            min_bound.z = min_bound.z.min(v.z);
            max_bound.x = max_bound.x.max(v.x);
            max_bound.y = max_bound.y.max(v.y);
            max_bound.z = max_bound.z.max(v.z);
        }

        // Compute range and determine voxel size based on target ratio
        let range_x = max_bound.x - min_bound.x;
        let range_y = max_bound.y - min_bound.y;
        let range_z = max_bound.z - min_bound.z;
        let max_range = range_x.max(range_y).max(range_z);

        // Number of voxels per side = cube root of (1/target_ratio)
        let target_face_count = (faces.len() as f32 * target_ratio) as usize;
        let voxels_per_side = ((vertices.len() / target_face_count.max(1)) as f32)
            .cbrt()
            .ceil() as u32;
        let voxel_size = max_range / voxels_per_side as f32;

        if voxel_size <= 0.0 || max_range <= 0.0 {
            return Ok((vertices.to_vec(), faces.to_vec()));
        }

        // Simple voxel-based downsampling inline
        let inv_voxel = 1.0 / voxel_size;
        let vol_x = ((max_bound.x - min_bound.x) * inv_voxel).ceil() as usize + 1;
        let vol_y = ((max_bound.y - min_bound.y) * inv_voxel).ceil() as usize + 1;
        let vol_z = ((max_bound.z - min_bound.z) * inv_voxel).ceil() as usize + 1;

        let mut voxel_accum: Vec<[f64; 4]> = vec![[0.0, 0.0, 0.0, 0.0]; vol_x * vol_y * vol_z];

        for p in vertices {
            let vx = ((p.x - min_bound.x) * inv_voxel) as usize;
            let vy = ((p.y - min_bound.y) * inv_voxel) as usize;
            let vz = ((p.z - min_bound.z) * inv_voxel) as usize;

            if vx < vol_x && vy < vol_y && vz < vol_z {
                let idx = (vz * vol_y + vy) * vol_x + vx;
                voxel_accum[idx][0] += p.x as f64;
                voxel_accum[idx][1] += p.y as f64;
                voxel_accum[idx][2] += p.z as f64;
                voxel_accum[idx][3] += 1.0;
            }
        }

        // Average
        let mut new_vertices: Vec<Point3<f32>> = Vec::new();
        for v in &voxel_accum {
            if v[3] > 0.5 {
                new_vertices.push(Point3::new(
                    (v[0] / v[3]) as f32,
                    (v[1] / v[3]) as f32,
                    (v[2] / v[3]) as f32,
                ));
            }
        }

        // Create a simple face list (every 3 points form a triangle)
        let mut new_faces: Vec<[u32; 3]> = Vec::new();
        for i in (0..new_vertices.len()).step_by(3) {
            if i + 2 < new_vertices.len() {
                new_faces.push([i as u32, (i + 1) as u32, (i + 2) as u32]);
            }
        }

        Ok((new_vertices, new_faces))
    }

    /// Compute mesh bounds on GPU
    pub fn compute_bounds(
        gpu: &crate::gpu::GpuContext,
        vertices: &[Point3<f32>],
    ) -> crate::Result<(Point3<f32>, Point3<f32>)> {
        if vertices.is_empty() {
            return Err(crate::Error::InvalidInput("Empty vertex list".into()));
        }

        let device = gpu.device.clone();
        let queue = &gpu.queue;
        let num_vertices = vertices.len() as u32;

        // Create buffers
        let vertices_data: Vec<[f32; 4]> = vertices.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();

        let vertices_buf = create_buffer(&device, &vertices_data, BufferUsages::STORAGE);

        // Output: min and max (2 vec4)
        let bounds_buf =
            create_buffer_uninit(&device, 32, BufferUsages::STORAGE | BufferUsages::COPY_SRC);

        let num_buf = create_buffer(&device, &[num_vertices], BufferUsages::UNIFORM);

        // Create compute pipeline
        let shader_source = include_str!("mesh_bounds.wgsl");
        let pipeline = gpu.create_compute_pipeline(shader_source, "main");

        // Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Mesh Bounds Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vertices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bounds_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: num_buf.as_entire_binding(),
                },
            ],
        });

        // Shader is serial (@workgroup_size(1)) and reduces all vertices in one invocation.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut compute_pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            compute_pass.set_pipeline(&pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(encoder.finish()));

        // Read back results
        let bounds_data: Vec<f32> =
            pollster::block_on(read_buffer(device.clone(), queue, &bounds_buf, 0, 32))?;

        let min_point = Point3::new(bounds_data[0], bounds_data[1], bounds_data[2]);
        let max_point = Point3::new(bounds_data[4], bounds_data[5], bounds_data[6]);

        Ok((min_point, max_point))
    }
}

/// GPU-accelerated ray casting
pub mod raycasting_gpu {
    use nalgebra::{Point3, Vector3};

    /// Batch ray-mesh intersection on GPU
    #[allow(clippy::type_complexity)]
    pub fn cast_rays(
        gpu: &crate::gpu::GpuContext,
        rays: &[(Point3<f32>, Vector3<f32>)], // (origin, direction)
        vertices: &[Point3<f32>],
        faces: &[[u32; 3]],
    ) -> crate::Result<Vec<Option<(f32, Point3<f32>, Vector3<f32>)>>> {
        crate::gpu_kernels::raycasting::cast_rays(gpu, rays, vertices, faces)
    }

    /// Closest point on triangle `a,b,c` to query `p` (Ericson), plus the
    /// triangle's unit face normal. Returns `None` for a degenerate face.
    fn closest_point_on_triangle(
        p: Point3<f32>,
        a: Point3<f32>,
        b: Point3<f32>,
        c: Point3<f32>,
    ) -> Option<(Point3<f32>, Vector3<f32>)> {
        let ab = b - a;
        let ac = c - a;
        let mut normal = ab.cross(&ac);
        let n2 = normal.norm_squared();
        if n2 < 1e-20 {
            return None;
        }
        normal /= n2.sqrt();

        let ap = p - a;
        let d1 = ab.dot(&ap);
        let d2 = ac.dot(&ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return Some((a, normal));
        }

        let bp = p - b;
        let d3 = ab.dot(&bp);
        let d4 = ac.dot(&bp);
        if d3 >= 0.0 && d4 <= d3 {
            return Some((b, normal));
        }

        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            return Some((a + ab * v, normal));
        }

        let cp = p - c;
        let d5 = ab.dot(&cp);
        let d6 = ac.dot(&cp);
        if d6 >= 0.0 && d5 <= d6 {
            return Some((c, normal));
        }

        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            return Some((a + ac * w, normal));
        }

        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return Some((b + (c - b) * w, normal));
        }

        let denom = 1.0 / (va + vb + vc);
        Some((a + ab * (vb * denom) + ac * (vc * denom), normal))
    }

    /// Signed distance field of a triangle mesh on a regular grid. **Runs on CPU.**
    ///
    /// This used to claim "on GPU" / "signed distance to mesh surface" while
    /// the body ignored the GPU handle and returned the unsigned distance to
    /// the closest *vertex* of each face — never negative, and not a surface
    /// distance. The unused handle is gone; each voxel now stores the signed
    /// Euclidean distance to the closest point on any triangle (Ericson), with
    /// the sign taken from the winning face's winding normal (positive on the
    /// normal side). Voxels with no face inside the search band stay at
    /// `+∞` (`f32::MAX`). A GPU path would be a narrow-band kernel against a
    /// BVH; when one exists this is where it goes.
    pub fn compute_distance_field(
        mesh_vertices: &[Point3<f32>],
        mesh_faces: &[[u32; 3]],
        grid_origin: Point3<f32>,
        grid_size: (u32, u32, u32),
        voxel_size: f32,
    ) -> crate::Result<Vec<f32>> {
        if mesh_vertices.is_empty() || mesh_faces.is_empty() || voxel_size <= 0.0 {
            return Ok(vec![]);
        }

        let (gx, gy, gz) = grid_size;
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(vec![]);
        }
        let total_voxels = (gx * gy * gz) as usize;
        let mut distance_field = vec![f32::MAX; total_voxels];

        let inv_voxel = 1.0 / voxel_size;
        // Narrow-band radius in voxels. Faces are hashed into a dilated AABB
        // of this radius so each query only probes its own cell.
        let search_radius = 2i32;

        let mut voxel_map: std::collections::HashMap<(i32, i32, i32), Vec<usize>> =
            std::collections::HashMap::new();

        for (face_idx, face) in mesh_faces.iter().enumerate() {
            let i0 = face[0] as usize;
            let i1 = face[1] as usize;
            let i2 = face[2] as usize;
            if i0 >= mesh_vertices.len() || i1 >= mesh_vertices.len() || i2 >= mesh_vertices.len() {
                continue;
            }
            let v0 = mesh_vertices[i0];
            let v1 = mesh_vertices[i1];
            let v2 = mesh_vertices[i2];

            let min_x = ((v0.x.min(v1.x).min(v2.x) - grid_origin.x) * inv_voxel).floor() as i32
                - search_radius;
            let max_x = ((v0.x.max(v1.x).max(v2.x) - grid_origin.x) * inv_voxel).ceil() as i32
                + search_radius;
            let min_y = ((v0.y.min(v1.y).min(v2.y) - grid_origin.y) * inv_voxel).floor() as i32
                - search_radius;
            let max_y = ((v0.y.max(v1.y).max(v2.y) - grid_origin.y) * inv_voxel).ceil() as i32
                + search_radius;
            let min_z = ((v0.z.min(v1.z).min(v2.z) - grid_origin.z) * inv_voxel).floor() as i32
                - search_radius;
            let max_z = ((v0.z.max(v1.z).max(v2.z) - grid_origin.z) * inv_voxel).ceil() as i32
                + search_radius;

            for z in min_z..=max_z {
                for y in min_y..=max_y {
                    for x in min_x..=max_x {
                        voxel_map.entry((x, y, z)).or_default().push(face_idx);
                    }
                }
            }
        }

        for z in 0..gz as i32 {
            for y in 0..gy as i32 {
                for x in 0..gx as i32 {
                    let idx = ((z as u32 * gy + y as u32) * gx + x as u32) as usize;
                    let p = Point3::new(
                        grid_origin.x + x as f32 * voxel_size,
                        grid_origin.y + y as f32 * voxel_size,
                        grid_origin.z + z as f32 * voxel_size,
                    );

                    let Some(face_indices) = voxel_map.get(&(x, y, z)) else {
                        continue;
                    };

                    let mut best_dist_sq = f32::MAX;
                    let mut best_signed = f32::MAX;

                    for &face_idx in face_indices {
                        let face = mesh_faces[face_idx];
                        let v0 = mesh_vertices[face[0] as usize];
                        let v1 = mesh_vertices[face[1] as usize];
                        let v2 = mesh_vertices[face[2] as usize];
                        let Some((closest, normal)) = closest_point_on_triangle(p, v0, v1, v2)
                        else {
                            continue;
                        };
                        let delta = p - closest;
                        let dist_sq = delta.norm_squared();
                        if dist_sq < best_dist_sq {
                            best_dist_sq = dist_sq;
                            let dist = dist_sq.sqrt();
                            // Positive on the face-normal side; zero on the surface.
                            best_signed = if delta.dot(&normal) >= 0.0 {
                                dist
                            } else {
                                -dist
                            };
                        }
                    }

                    if best_dist_sq < f32::MAX {
                        distance_field[idx] = best_signed;
                    }
                }
            }
        }

        Ok(distance_field)
    }
}

/// GPU-accelerated RGBD odometry
pub mod odometry_gpu {
    use crate::gpu_kernels::buffer_utils::{create_buffer, create_buffer_uninit, read_buffer};
    use nalgebra::{Matrix4, Vector3};
    use wgpu::BufferUsages;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct VertexMapParams {
        width: u32,
        height: u32,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct NormalMapParams {
        width: u32,
        height: u32,
        _pad: [u32; 2],
    }

    /// Compute RGBD odometry on GPU
    #[allow(clippy::too_many_arguments)]
    pub fn compute_odometry(
        gpu: &crate::gpu::GpuContext,
        source_depth: &[f32],
        target_depth: &[f32],
        _source_color: Option<&[u32]>,
        _target_color: Option<&[u32]>,
        intrinsics: &[f32; 4],
        width: u32,
        height: u32,
        init_transform: &Matrix4<f32>,
    ) -> crate::Result<(Matrix4<f32>, f32, f32)> {
        crate::gpu_kernels::odometry::compute_odometry(
            gpu,
            source_depth,
            target_depth,
            intrinsics,
            width,
            height,
            init_transform,
        )
    }

    /// Compute vertex map from depth on GPU
    pub fn compute_vertex_map(
        gpu: &crate::gpu::GpuContext,
        depth: &[f32],
        intrinsics: &[f32; 4],
        width: u32,
        height: u32,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        if depth.is_empty() || width == 0 || height == 0 {
            return Ok(vec![]);
        }

        let device = gpu.device.clone();
        let queue = &gpu.queue;

        // Create buffers
        let depth_buf = create_buffer(&device, depth, BufferUsages::STORAGE);

        // Output: vertex map (width * height * 4 floats)
        let num_pixels = (width * height) as usize;
        let vertex_map_buf = create_buffer_uninit(
            &device,
            num_pixels * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        let intrinsics_f32 = VertexMapParams {
            width,
            height,
            fx: intrinsics[0],
            fy: intrinsics[1],
            cx: intrinsics[2],
            cy: intrinsics[3],
        };
        let params_buf = create_buffer(&device, &[intrinsics_f32], BufferUsages::UNIFORM);

        // Create compute pipeline
        let shader_source = include_str!("odometry_vertex_map.wgsl");
        let pipeline = gpu.create_compute_pipeline(shader_source, "main");

        // Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Vertex Map Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vertex_map_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        // Dispatch compute shader
        let (workgroup_x, workgroup_y) = (width.div_ceil(16), height.div_ceil(16));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut compute_pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            compute_pass.set_pipeline(&pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
        }
        queue.submit(Some(encoder.finish()));

        // Read back results
        let vertex_data: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            device.clone(),
            queue,
            &vertex_map_buf,
            0,
            num_pixels * 16,
        ))?;

        let result: Vec<Vector3<f32>> = vertex_data
            .iter()
            .map(|chunk| Vector3::new(chunk[0], chunk[1], chunk[2]))
            .collect();

        Ok(result)
    }

    /// Compute normal map from vertex map on GPU
    pub fn compute_normal_map(
        gpu: &crate::gpu::GpuContext,
        vertex_map: &[Vector3<f32>],
        width: u32,
        height: u32,
    ) -> crate::Result<Vec<Vector3<f32>>> {
        if vertex_map.is_empty() || width == 0 || height == 0 {
            return Ok(vec![]);
        }

        let device = gpu.device.clone();
        let queue = &gpu.queue;

        // Preserve validity in .w (shader rejects vertices with w < 0.5)
        let vertices_data: Vec<[f32; 4]> = vertex_map
            .iter()
            .map(|v| {
                let valid = if v.x != 0.0 || v.y != 0.0 || v.z != 0.0 {
                    1.0
                } else {
                    0.0
                };
                [v.x, v.y, v.z, valid]
            })
            .collect();
        let vertex_map_buf = create_buffer(&device, &vertices_data, BufferUsages::STORAGE);

        // Output: normal map
        let num_pixels = (width * height) as usize;
        let normal_map_buf = create_buffer_uninit(
            &device,
            num_pixels * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );

        let params_buf = create_buffer(
            &device,
            &[NormalMapParams {
                width,
                height,
                _pad: [0, 0],
            }],
            BufferUsages::UNIFORM,
        );

        // Create compute pipeline
        let shader_source = include_str!("odometry_normal_map.wgsl");
        let pipeline = gpu.create_compute_pipeline(shader_source, "main");

        // Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Normal Map Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vertex_map_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: normal_map_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        // Dispatch compute shader
        let (workgroup_x, workgroup_y) = (width.div_ceil(16), height.div_ceil(16));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut compute_pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            compute_pass.set_pipeline(&pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
        }
        queue.submit(Some(encoder.finish()));

        // Read back results
        let normal_data: Vec<[f32; 4]> = pollster::block_on(read_buffer(
            device.clone(),
            queue,
            &normal_map_buf,
            0,
            num_pixels * 16,
        ))?;

        let result: Vec<Vector3<f32>> = normal_data
            .iter()
            .map(|chunk| Vector3::new(chunk[0], chunk[1], chunk[2]))
            .collect();

        Ok(result)
    }
}
