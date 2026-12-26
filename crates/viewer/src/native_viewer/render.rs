//! A minimal wgpu point-cloud renderer for the viewer window.
//!
//! Point clouds are bags of independent samples, so this draws one screen-space
//! quad per point rather than meshing anything: no adjacency, no indices, no
//! lighting. The corners of each quad are discarded, so a dense cloud reads as a
//! cloud instead of a solid block.
//!
//! Integration is through `egui_wgpu::Callback`. The render pass viewport is the
//! callback's rect, so clip space spans the canvas; `projection.rs` turns the
//! camera into the matrix for a canvas of that shape.

use super::projection::clip_from_world;
use cv_core::point_cloud::PointCloud;
use eframe::wgpu::util::DeviceExt;
use std::sync::Arc;

/// Vertex data uploaded per point.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    /// Normalised RGB.
    color: [f32; 3],
    /// 1 when `color` came from the cloud, 0 when it came from the height ramp.
    has_color: f32,
}

/// Uniforms: the camera, the canvas and the point radius in pixels.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    /// Columns of the matrix from world to clip space.
    clip_from_world: [[f32; 4]; 4],
    /// The drawable area in **pixels**, `(width, height)`.
    ///
    /// This is the size of the **callback's rect**, not of the window: egui sets
    /// the render pass viewport to that rect, so NDC spans the rect and the
    /// shader's `point_radius / half_extent` conversion is only right against
    /// it. It was the window size, which scaled every sprite by
    /// `rect_height / window_height`.
    ///
    /// This was also once `viewport` and carried `(1, 1)` - the NDC half-extent
    /// while the shader used it as a pixel count. A point radius of 3 therefore
    /// became `3 / depth` in NDC units, which at depth 2.5 is 1.2: a sprite 192
    /// px in radius on a 320 px canvas, filling the frame with one disc.
    /// Renaming it to `pixel_size` is the fix as much as the value is; the two
    /// units are not interchangeable and the name said NDC while the use was
    /// pixels.
    pixel_size: [f32; 2],
    point_radius: f32,
    _pad: f32,
}

const SHADER: &str = include_str!("point_cloud.wgsl");

/// The vertex layout the pipeline, the shader and the vertex buffers agree on.
///
/// One `Vertex` per **point**: the buffer is stepped once per instance, and the
/// shader's `vertex_index` only selects a corner out of `CORNERS`. `draw_into`
/// draws six vertices per instance for exactly that reason.
///
/// `pub(crate)` so the readback test in `native_viewer.rs` can draw the demo
/// scene with this exact layout: a behavioural test that shares the source of
/// truth, rather than a second copy that can drift from it.
///
/// See the test module below for the measurement that pinned the step mode: with
/// `VertexStepMode::Vertex` every instance read the first six entries of the
/// buffer, so each sprite was assembled from points 0..6 (six different points
/// per quad), and a cloud of fewer than six points was not a drawable
/// configuration at all.
pub(crate) fn vertex_layout() -> eframe::wgpu::VertexBufferLayout<'static> {
    eframe::wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: eframe::wgpu::VertexStepMode::Instance,
        attributes: &[
            eframe::wgpu::VertexAttribute {
                format: eframe::wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            eframe::wgpu::VertexAttribute {
                format: eframe::wgpu::VertexFormat::Float32x3,
                offset: std::mem::size_of::<[f32; 3]>() as u64,
                shader_location: 1,
            },
            eframe::wgpu::VertexAttribute {
                format: eframe::wgpu::VertexFormat::Float32,
                offset: std::mem::size_of::<[f32; 6]>() as u64,
                shader_location: 2,
            },
        ],
    }
}

struct CloudBuffer {
    buffer: eframe::wgpu::Buffer,
    len: usize,
}

/// Owns the wgpu pipeline and the per-cloud vertex buffers.
pub struct PointCloudRenderer {
    device: eframe::wgpu::Device,
    queue: eframe::wgpu::Queue,
    pipeline: eframe::wgpu::RenderPipeline,
    uniform_buffer: eframe::wgpu::Buffer,
    bind_group_layout: eframe::wgpu::BindGroupLayout,
    clouds: Vec<CloudBuffer>,
    /// Shared with the egui callback, which needs `Send + Sync`.
    view: std::sync::Arc<std::sync::Mutex<[[f32; 4]; 4]>>,
    point_radius: std::sync::Arc<std::sync::Mutex<f32>>,
}

impl PointCloudRenderer {
    /// Build the pipeline from egui's render state.
    ///
    /// Takes the device egui already created rather than requesting a second
    /// one: the callback's render pass targets egui's own textures, and two
    /// devices on the same adapter cannot share them.
    ///
    /// This is for a window without a depth buffer: the points of the cloud drawn
    /// last lie on top. See [`Self::with_depth_format`].
    pub fn new(state: &egui_wgpu::RenderState) -> Option<Self> {
        Self::with_depth_format(state, None)
    }

    /// Like [`Self::new`], for a window whose depth buffer has this format, so
    /// that near points hide the far ones.
    ///
    /// It has to be the format eframe chose, or wgpu stops the program at the
    /// first frame: `egui_wgpu::depth_format_from_bits` of the `depth_buffer` and
    /// `stencil_buffer` in `eframe::NativeOptions`.
    pub fn with_depth_format(
        state: &egui_wgpu::RenderState,
        depth_format: Option<eframe::wgpu::TextureFormat>,
    ) -> Option<Self> {
        let device = state.device.clone();
        let queue = state.queue.clone();
        let format = state.target_format;

        let shader = device.create_shader_module(eframe::wgpu::ShaderModuleDescriptor {
            label: Some("Point Cloud Shader"),
            source: eframe::wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&eframe::wgpu::BindGroupLayoutDescriptor {
                label: Some("Point Cloud BGL"),
                entries: &[eframe::wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: eframe::wgpu::ShaderStages::VERTEX,
                    ty: eframe::wgpu::BindingType::Buffer {
                        ty: eframe::wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let layout = device.create_pipeline_layout(&eframe::wgpu::PipelineLayoutDescriptor {
            label: Some("Point Cloud PL"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&eframe::wgpu::RenderPipelineDescriptor {
            label: Some("Point Cloud Pipeline"),
            layout: Some(&layout),
            vertex: eframe::wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout())],
            },
            primitive: eframe::wgpu::PrimitiveState {
                topology: eframe::wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: depth_format.map(|format| eframe::wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(eframe::wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(eframe::wgpu::FragmentState {
                module: &shader,
                // A soft edge would hide what is behind it and show the
                // background instead.
                entry_point: Some(if depth_format.is_some() {
                    "fs_hard_edge"
                } else {
                    "fs_main"
                }),
                compilation_options: Default::default(),
                // Alpha blending, so a sparse cloud needs no depth sorting to
                // look right.
                targets: &[Some(eframe::wgpu::ColorTargetState {
                    format,
                    blend: Some(eframe::wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: eframe::wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&eframe::wgpu::BufferDescriptor {
            label: Some("Point Cloud Uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: eframe::wgpu::BufferUsages::UNIFORM | eframe::wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Some(Self {
            device,
            queue,
            pipeline,
            uniform_buffer,
            bind_group_layout,
            clouds: Vec::new(),
            view: std::sync::Arc::new(std::sync::Mutex::new(identity())),
            point_radius: std::sync::Arc::new(std::sync::Mutex::new(3.0)),
        })
    }

    /// Set the camera and point radius used by the next frame.
    ///
    /// `view` holds rows: `clip[i] = sum_j view[i][j] * p[j]`, where `clip[3]` is
    /// the depth in front of the camera.
    pub fn set_camera(&self, view: [[f32; 4]; 4], point_radius: f32) {
        if let Ok(mut v) = self.view.lock() {
            *v = view;
        }
        if let Ok(mut r) = self.point_radius.lock() {
            *r = point_radius;
        }
    }

    /// Append `pc`'s vertices, returning the slot used to update or drop it.
    ///
    /// Fails if the cloud does not fit in one buffer of this device.
    pub fn upload(&mut self, pc: &PointCloud) -> Result<usize, String> {
        check_size(pc.points.len(), self.device.limits().max_buffer_size)?;
        let (min_z, max_z) = z_range(pc);
        let verts = build_vertices(pc, min_z, max_z);
        let buffer = self
            .device
            .create_buffer_init(&eframe::wgpu::util::BufferInitDescriptor {
                label: Some("Point Cloud Vertices"),
                contents: bytemuck::cast_slice(&verts),
                usage: eframe::wgpu::BufferUsages::VERTEX,
            });
        self.clouds.push(CloudBuffer {
            len: verts.len(),
            buffer,
        });
        Ok(self.clouds.len() - 1)
    }

    /// Replace the vertices of an existing slot.
    pub fn update(&mut self, slot: usize, pc: &PointCloud) -> Result<(), String> {
        check_size(pc.points.len(), self.device.limits().max_buffer_size)?;
        let Some(existing) = self.clouds.get_mut(slot) else {
            return Err(format!("no cloud in slot {slot}"));
        };
        let (min_z, max_z) = z_range(pc);
        let verts = build_vertices(pc, min_z, max_z);
        existing.buffer =
            self.device
                .create_buffer_init(&eframe::wgpu::util::BufferInitDescriptor {
                    label: Some("Point Cloud Vertices"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: eframe::wgpu::BufferUsages::VERTEX,
                });
        existing.len = verts.len();
        Ok(())
    }

    pub fn clear(&mut self) {
        self.clouds.clear();
    }

    pub fn cloud_count(&self) -> usize {
        self.clouds.len()
    }

    pub fn point_count(&self) -> usize {
        self.clouds.iter().map(|c| c.len).sum()
    }

    /// An `egui::PaintCallback` that draws every uploaded cloud into `rect`.
    pub fn callback(self: &Arc<Self>, rect: egui::Rect) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(rect, CloudCallback(Arc::clone(self)))
    }

    fn draw_into(&self, pass: &mut eframe::wgpu::RenderPass<'static>, pixel_size: [f32; 2]) {
        let view = self.view.lock().map(|v| *v).unwrap_or_else(|_| identity());
        let radius = self.point_radius.lock().map(|r| *r).unwrap_or(3.0);
        let pixel_size = pixel_size.map(|side| side.max(1.0));
        let uniforms = Uniforms {
            clip_from_world: clip_from_world(&view, pixel_size),
            pixel_size,
            point_radius: radius,
            _pad: 0.0,
        };
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let bind_group = self
            .device
            .create_bind_group(&eframe::wgpu::BindGroupDescriptor {
                label: Some("Point Cloud BG"),
                layout: &self.bind_group_layout,
                entries: &[eframe::wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                }],
            });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        for cloud in &self.clouds {
            if cloud.len == 0 {
                continue;
            }
            pass.set_vertex_buffer(0, cloud.buffer.slice(..));
            // Six vertices per point: two triangles making a sprite.
            pass.draw(0..6, 0..cloud.len as u32);
        }
    }
}

/// Newtype so the callback trait can be implemented locally.
///
/// The orphan rule forbids `impl CallbackTrait for Arc<PointCloudRenderer>` -
/// both the trait and `Arc` are foreign - and the renderer needs to be behind an
/// `Arc` because egui stores the callback for the life of the window while the
/// window owns it. A local wrapper satisfies both constraints.
struct CloudCallback(Arc<PointCloudRenderer>);

impl egui_wgpu::CallbackTrait for CloudCallback {
    fn paint(
        &self,
        info: epaint::PaintCallbackInfo,
        render_pass: &mut eframe::wgpu::RenderPass<'static>,
        _resources: &egui_wgpu::CallbackResources,
    ) {
        self.0.draw_into(render_pass, sprite_viewport_px(&info));
    }
}

/// The viewport the sprite shader divides by, in **physical pixels**.
///
/// This is the callback's own rect, not the window: `egui_wgpu` calls
/// `set_viewport` with exactly this rect before invoking `paint`, so NDC spans
/// the rect and the shader's `radius_px / (pixels / 2)` conversion is only
/// correct against it.
fn sprite_viewport_px(info: &epaint::PaintCallbackInfo) -> [f32; 2] {
    let vp = info.viewport_in_pixels();
    [vp.width_px as f32, vp.height_px as f32]
}

/// Refuse a cloud whose vertices exceed the largest buffer of the device. wgpu
/// reports that as an uncaptured error, which ends the program.
fn check_size(points: usize, max_buffer_size: u64) -> Result<(), String> {
    let most = max_buffer_size / std::mem::size_of::<Vertex>() as u64;
    if points as u64 > most {
        return Err(format!(
            "the cloud has {points} points, and this device takes at most {most} in one buffer"
        ));
    }
    Ok(())
}

fn build_vertices(pc: &PointCloud, min_z: f32, max_z: f32) -> Vec<Vertex> {
    let mut verts: Vec<Vertex> = Vec::with_capacity(pc.points.len());
    for (i, p) in pc.points.iter().enumerate() {
        // The point's own colour when it has one, otherwise a height ramp. Both
        // are decided here so the shader stays trivial and the two choices stay
        // directly comparable.
        let (color, has_color) = match pc.colors.as_ref().and_then(|c| c.get(i)) {
            Some(c) => {
                // `PointCloud::colors` is already normalised RGB in [0, 1] - that
                // is what every producer in this workspace stores: the PLY reader
                // divides byte channels by 255, the PLY writer multiplies by 255,
                // and `NativeViewer::from_image` divides by 255. Scaling each
                // colour by its own largest component "normalised" it a second
                // time and destroyed it: measured, (0.25, 0.50, 0.75) was
                // uploaded as (0.333, 0.667, 1.0) and mid-grey (0.5, 0.5, 0.5)
                // as pure white, so every colour lost its brightness and was
                // pushed to full saturation. A colour is passed through as it
                // arrived; there is nothing to renormalise.
                ([c.x, c.y, c.z], 1.0)
            }
            None => (height_ramp(p.z, min_z, max_z), 0.0),
        };
        verts.push(Vertex {
            position: [p.x, p.y, p.z],
            color,
            has_color,
        });
    }
    verts
}

fn identity() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn z_range(pc: &PointCloud) -> (f32, f32) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for p in &pc.points {
        if p.z.is_finite() {
            min = min.min(p.z);
            max = max.max(p.z);
        }
    }
    if min.is_finite() && max > min {
        (min, max)
    } else {
        (0.0, 1.0)
    }
}

/// Blue-white-red ramp over `t` in `[0, 1]`.
fn height_ramp(z: f32, min: f32, max: f32) -> [f32; 3] {
    let t = if (max - min).abs() < 1e-9 {
        0.5
    } else {
        ((z - min) / (max - min)).clamp(0.0, 1.0)
    };
    if t < 0.5 {
        let k = t * 2.0;
        [0.0, k, 1.0 - k]
    } else {
        let k = (t - 0.5) * 2.0;
        [k, 1.0 - k, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Point3;

    /// The middle pixel of a frame with a red point and, added after it, a blue
    /// one further away on the same ray. `None` without a GPU.
    fn red_before_blue(depth_format: Option<eframe::wgpu::TextureFormat>) -> Option<[u8; 4]> {
        use eframe::wgpu;
        let config = egui_wgpu::WgpuConfiguration::default();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &config,
            &instance,
            None,
            egui_wgpu::RendererOptions {
                depth_stencil_format: depth_format,
                ..Default::default()
            },
        ))
        .map_err(|e| eprintln!("skipping: {e}"))
        .ok()?;
        let mut renderer = PointCloudRenderer::with_depth_format(&state, depth_format).unwrap();
        for (z, color) in [(2.0, [1.0, 0.0, 0.0]), (5.0, [0.0, 0.0, 1.0])] {
            let mut pc = PointCloud::default();
            pc.points.push(Point3::new(0.0, 0.0, z));
            pc.colors = Some(vec![Point3::from(color)]);
            renderer.upload(&pc).unwrap();
        }
        let mut view = identity();
        view[3] = [0.0, 0.0, 1.0, 0.0];
        renderer.set_camera(view, 6.0);

        let side = 64;
        let size = wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        };
        let texture = |format, usage| {
            state.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
            })
        };
        let target = texture(state.target_format, wgpu::TextureUsages::COPY_SRC);
        let target_view = target.create_view(&Default::default());
        let depth_view = depth_format.map(|format| {
            texture(format, wgpu::TextureUsages::empty()).create_view(&Default::default())
        });
        let mut encoder = state.device.create_command_encoder(&Default::default());
        let mut pass = encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: Default::default(),
                })],
                // As in `egui_wgpu::winit::Painter`.
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            })
            .forget_lifetime();
        renderer.draw_into(&mut pass, [side as f32; 2]);
        drop(pass);
        let buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(side) * 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            size,
        );
        state.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        state
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        let middle = (side / 2 * 256 + side / 2 * 4) as usize;
        let mut pixel: [u8; 4] = data[middle..middle + 4].try_into().unwrap();
        if matches!(
            state.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            pixel.swap(0, 2);
        }
        Some(pixel)
    }

    /// Clouds are drawn one after the other, so without a depth buffer the last
    /// one covers a nearer one.
    #[test]
    fn near_points_hide_far_ones_with_a_depth_buffer() {
        let Some([red, _, blue, _]) = red_before_blue(None) else {
            return;
        };
        assert!(blue > 200 && red < 50, "the last cloud lies on top");
        for bits in [24, 32] {
            let format = egui_wgpu::depth_format_from_bits(bits, 0);
            let [red, _, blue, _] = red_before_blue(format).unwrap();
            assert!(red > 200 && blue < 50, "{format:?}: red {red}, blue {blue}");
        }
    }

    /// The attribute fetch advances once per **instance**, because that is what
    /// `CORNERS[vertex_index]` + a six-vertex draw needs.
    ///
    /// This was `VertexStepMode::Vertex`, which made every one of the six
    /// vertices of a sprite fetch its own buffer entry: the sprite's six corners
    /// came from six different points, so a quad spanned the cloud instead of
    /// surrounding one point. A cloud of fewer than six points could not be
    /// drawn at all - measured with a one-point cloud, wgpu 27 rejected the
    /// draw: `Vertex 6 extends beyond limit 1 imposed by the buffer in slot 0`.
    /// The pixel-level consequence is measured in `tests/sprite_geometry.rs`.
    #[test]
    fn the_vertex_buffer_steps_once_per_point() {
        let layout = vertex_layout();
        assert_eq!(
            layout.step_mode,
            eframe::wgpu::VertexStepMode::Instance,
            "the buffer holds one vertex per point and is indexed by instance; \
             stepping it per vertex makes each sprite read six different points"
        );
        assert_eq!(
            layout.array_stride,
            std::mem::size_of::<Vertex>() as u64,
            "the stride must match the struct the shader describes"
        );
        assert_eq!(layout.array_stride, 28, "3 + 3 + 1 floats");
        let offsets: Vec<u64> = layout.attributes.iter().map(|a| a.offset).collect();
        assert_eq!(offsets, vec![0, 12, 24], "position, colour, has_color");
        let locations: Vec<u32> = layout
            .attributes
            .iter()
            .map(|a| a.shader_location)
            .collect();
        assert_eq!(locations, vec![0, 1, 2]);
    }

    /// A cloud's own colour reaches the GPU unchanged.
    ///
    /// The upload used to divide every channel by that colour's largest
    /// component, which is not a normalisation of RGB in [0, 1] - the range
    /// every producer in the workspace stores (the PLY reader and
    /// `NativeViewer::from_image` divide byte channels by 255, the PLY writer
    /// multiplies by 255). Measured before the fix: (0.25, 0.50, 0.75) was
    /// uploaded as (0.333, 0.667, 1.0) and mid-grey (0.5, 0.5, 0.5) became pure
    /// white, so every point lost its brightness and was driven to full
    /// saturation.
    #[test]
    fn cloud_colours_are_uploaded_unchanged() {
        let mut pc = PointCloud::default();
        pc.points.push(Point3::new(0.0, 0.0, 0.0));
        pc.points.push(Point3::new(0.0, 0.0, 1.0));
        pc.points.push(Point3::new(0.0, 0.0, 2.0));
        pc.colors = Some(vec![
            Point3::new(0.25, 0.5, 0.75),
            Point3::new(0.5, 0.5, 0.5),
            Point3::new(0.1, 0.2, 0.4),
        ]);

        let (min_z, max_z) = z_range(&pc);
        let verts = build_vertices(&pc, min_z, max_z);
        assert_eq!(verts.len(), 3);

        let cases = [
            ([0.25, 0.5, 0.75], [0.25, 0.5, 0.75]),
            ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ([0.1, 0.2, 0.4], [0.1, 0.2, 0.4]),
        ];
        for (i, (got, want)) in cases.iter().enumerate() {
            assert_eq!(verts[i].color, *want, "point {i} colour was altered");
            assert_eq!(
                verts[i].has_color, 1.0,
                "a colour that came from the cloud must be marked as the cloud's own"
            );
            let _ = got;
        }

        // Control: with no colour array the height ramp is used, and the vertex
        // is marked as *inferred* rather than measured.
        let mut bare = PointCloud::default();
        bare.points.push(Point3::new(0.0, 0.0, 0.0));
        bare.points.push(Point3::new(0.0, 0.0, 1.0));
        let (min_z, max_z) = z_range(&bare);
        let verts = build_vertices(&bare, min_z, max_z);
        assert_eq!(verts[0].has_color, 0.0);
        assert_eq!(verts[0].color, [0.0, 0.0, 1.0], "t = 0 is the blue end");
        assert_eq!(verts[1].color, [1.0, 0.0, 0.0], "t = 1 is the red end");
    }

    /// 256 MiB is the default limit of wgpu, and a point takes 28 bytes.
    #[test]
    fn a_cloud_beyond_the_buffer_limit_is_refused() {
        let limit = 256 << 20;
        assert_eq!(check_size(9_586_980, limit), Ok(()));
        let error = check_size(9_586_981, limit).unwrap_err();
        assert!(
            error.contains("9586981") && error.contains("9586980"),
            "{error}"
        );
    }

    /// The shader is valid WGSL and its uniforms have the layout of [`Uniforms`].
    /// This needs no GPU, unlike the tests that read pixels back.
    #[test]
    fn the_shader_is_valid_and_reads_the_uniforms_as_written() {
        use eframe::wgpu::naga;
        let module = naga::front::wgsl::parse_str(SHADER).expect("valid WGSL");
        naga::valid::Validator::new(Default::default(), Default::default())
            .validate(&module)
            .expect("a valid shader");
        let members = module
            .types
            .iter()
            .find_map(|(_, t)| match &t.inner {
                naga::TypeInner::Struct { members, .. }
                    if t.name.as_deref() == Some("Uniforms") =>
                {
                    Some(members)
                }
                _ => None,
            })
            .expect("the uniform block");
        let layout: Vec<(&str, u32)> = members
            .iter()
            .map(|m| (m.name.as_deref().unwrap_or(""), m.offset))
            .collect();
        let want = [
            (
                "clip_from_world",
                std::mem::offset_of!(Uniforms, clip_from_world),
            ),
            ("pixel_size", std::mem::offset_of!(Uniforms, pixel_size)),
            ("point_radius", std::mem::offset_of!(Uniforms, point_radius)),
            ("_pad", std::mem::offset_of!(Uniforms, _pad)),
        ];
        assert_eq!(layout, want.map(|(name, offset)| (name, offset as u32)));
    }

    /// The sprite shader must be told the size of the **callback's viewport**,
    /// not the size of the window.
    ///
    /// `egui_wgpu` calls `set_viewport(rect)` with the callback's own rect
    /// before invoking `paint`, so NDC spans that rect. The shader turns a pixel
    /// radius into NDC by dividing by half of the size it is given
    /// (`point_cloud.wgsl`: `radius_ndc_x = point_radius / half_width`). Feeding
    /// it the whole window therefore promises "half the window is 1 NDC" while
    /// the rasteriser maps 1 NDC onto half the *rect*. The sprite comes out
    /// scaled by `rect / window`: with the viewer's 420 pt tall canvas in an
    /// 800 px window at ppp 1, a 4 px radius draws as `4 * 420/800 = 2.1` px,
    /// and any other window height gives a different lie.
    #[test]
    fn the_sprite_viewport_is_the_canvas_rect_not_the_window() {
        // An 800x800 window, with the canvas rect the viewer allocates (420 pt
        // tall, full width, starting at y = 120 pt), at 1 pixel per point.
        let info = epaint::PaintCallbackInfo {
            viewport: egui::Rect::from_min_size(egui::pos2(0.0, 120.0), egui::vec2(800.0, 420.0)),
            clip_rect: egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 800.0)),
            pixels_per_point: 1.0,
            screen_size_px: [800, 800],
        };
        let got = sprite_viewport_px(&info);
        assert_eq!(
            got,
            [800.0, 420.0],
            "the shader's NDC spans the callback rect, so it must be given the \
             rect's pixel size; the window's 800 px would scale every sprite by \
             420/800 on this canvas"
        );

        // The contract is pixel-based, so a hidpi window doubles the rect size
        // it must be told - half a rect is 1 NDC at any scale factor.
        let hidpi = epaint::PaintCallbackInfo {
            viewport: egui::Rect::from_min_size(egui::pos2(0.0, 240.0), egui::vec2(800.0, 420.0)),
            clip_rect: egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 800.0)),
            pixels_per_point: 2.0,
            screen_size_px: [1600, 1600],
        };
        assert_eq!(
            sprite_viewport_px(&hidpi),
            [1600.0, 840.0],
            "at 2x the canvas is 1600x840 physical pixels, and a 4 px radius \
             must stay 4 physical pixels"
        );
    }
}
