use crate::Result;
use crate::context::BorderMode;
use crate::gpu::GpuContext;
use crate::storage::GpuStorage;
use cv_core::Tensor;
use std::marker::PhantomData;
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SobelParams {
    width: u32,
    height: u32,
    border_mode: u32,
    /// Sample outside the image, for a constant border.
    border_value: f32,
}

/// [`sobel_with_border`] with the edge pixel repeated outside the image.
#[allow(clippy::type_complexity)]
pub fn sobel(
    ctx: &GpuContext,
    input: &Tensor<f32, GpuStorage<f32>>,
    dx: i32,
    dy: i32,
    ksize: usize,
) -> Result<(Tensor<f32, GpuStorage<f32>>, Tensor<f32, GpuStorage<f32>>)> {
    sobel_with_border(ctx, input, dx, dy, ksize, BorderMode::Replicate)
}

/// The 3x3 derivatives in x and y. Other sizes and orders are
/// [`Error::NotSupported`](crate::Error::NotSupported).
#[allow(clippy::type_complexity)]
pub fn sobel_with_border(
    ctx: &GpuContext,
    input: &Tensor<f32, GpuStorage<f32>>,
    dx: i32,
    dy: i32,
    ksize: usize,
    border: BorderMode<f32>,
) -> Result<(Tensor<f32, GpuStorage<f32>>, Tensor<f32, GpuStorage<f32>>)> {
    if dx != 1 || dy != 1 || ksize != 3 {
        return Err(crate::Error::NotSupported(
            "GPU Sobel only supports dx=1, dy=1, ksize=3 currently".into(),
        ));
    }

    let len = input.shape.len();
    let (h, w) = input.shape.hw();
    // An empty input would bind a zero-size buffer; both gradients are
    // empty.
    if len == 0 {
        return Ok((
            super::zeros_tensor(ctx, input.shape, input.dtype),
            super::zeros_tensor(ctx, input.shape, input.dtype),
        ));
    }
    // Each CHW plane is filtered on its own, one dispatch layer per plane
    // (`len > 0` makes the channel count at least 1).
    let planes = input.shape.channels as u32;
    let max_z = ctx.device.limits().max_compute_workgroups_per_dimension;
    if planes > max_z {
        return Err(crate::Error::NotSupported(format!(
            "GPU Sobel: {planes} channels exceed the dispatch limit {max_z}"
        )));
    }
    let byte_size = (len * 4) as u64;

    // Output buffers
    let gx_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Sobel Gx"),
        size: byte_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let gy_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Sobel Gy"),
        size: byte_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let (border_mode, border_value) = border.shader_parameters();
    let params = SobelParams {
        width: w as u32,
        height: h as u32,
        border_mode,
        border_value,
    };

    let params_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sobel Params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    // Use the f32 shader variant: reads array<f32> directly, one element per pixel,
    // and writes f32 gradient outputs without byte-packing.
    let shader_source = include_str!("../../shaders/sobel_f32.wgsl");
    let pipeline = ctx.create_compute_pipeline(shader_source, "main");

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Sobel Bind Group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.storage.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gx_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: gy_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params_buffer.as_entire_binding(),
            },
        ],
    });

    let wg_x = (w as u32).div_ceil(16);
    let wg_y = (h as u32).div_ceil(16);
    ctx.run_kernel(&pipeline, &[&bind_group], (wg_x, wg_y, planes), 1);

    Ok((
        Tensor {
            storage: GpuStorage::from_buffer(Arc::new(gx_buffer), len),
            shape: input.shape,
            dtype: input.dtype,
            _phantom: PhantomData,
        },
        Tensor {
            storage: GpuStorage::from_buffer(Arc::new(gy_buffer), len),
            shape: input.shape,
            dtype: input.dtype,
            _phantom: PhantomData,
        },
    ))
}
