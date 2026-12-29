// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The point cloud renderer.
//!
//! The scene is drawn off screen, to a colour and a range texture, and a
//! second pass shades it with eye-dome lighting into the texture the
//! interface shows. Drawing off screen means a frame is rendered only when
//! the camera or the data changed, however often the interface repaints, and
//! that the same code writes images to disk with no window at all.

use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;

use crate::camera::{Mat4, View};

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Position along the view of each pixel, packed into 8-bit channels, for the lighting pass.
const RANGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Points per GPU buffer: a buffer of positions stays well below the
/// 256 MiB a device is guaranteed to allow.
pub const CHUNK_POINTS: usize = 8_000_000;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    viewport: [f32; 2],
    point_size: f32,
    edl_strength: f32,
    near: f32,
    far: f32,
    ortho: u32,
    edl_radius: f32,
    background: [f32; 4],
    /// The section: the unit normal across it with the centre's place along
    /// that normal; the unit direction along it with the centre's place
    /// along that; and half its thickness, half its length, and 1 if it is on.
    section_across: [f32; 4],
    section_along: [f32; 4],
    section_half: [f32; 4],
}

/// A vertical slab of the scene outside which nothing is drawn, in the
/// scene's own coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clip {
    /// A point on the middle of the slab.
    pub centre: [f32; 3],
    /// Unit vector across the slab, and half its thickness that way (m).
    pub across: [f32; 3],
    pub half_thickness: f32,
    /// Unit vector along the slab, and half its length that way (m).
    pub along: [f32; 3],
    pub half_length: f32,
}

/// One end of an overlay line segment.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [u8; 4],
}

struct Chunk {
    pos: wgpu::Buffer,
    col: wgpu::Buffer,
    n: u32,
}

/// A cloud on the GPU: positions and colours, in the display order.
pub struct GpuCloud {
    chunks: Vec<Chunk>,
}

impl GpuCloud {
    pub fn len(&self) -> usize {
        self.chunks.iter().map(|c| c.n as usize).sum()
    }
}

/// Line segments on the GPU.
pub struct GpuLines {
    buf: wgpu::Buffer,
    n: u32,
}

impl GpuLines {
    /// Vertices held: two a line segment, three a triangle.
    pub fn len(&self) -> usize {
        self.n as usize
    }
}

struct Targets {
    size: [u32; 2],
    scene_view: wgpu::TextureView,
    range_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    out_tex: wgpu::Texture,
    out_view: wgpu::TextureView,
    edl_bind: wgpu::BindGroup,
}

/// What to draw in one frame.
pub struct Scene<'a> {
    pub view: View,
    /// Height of the view at the pivot (m), the scale of the orthographic shading.
    pub span: f32,
    /// Point diameter in pixels.
    pub point_size: f32,
    /// Eye-dome lighting strength; 0 switches it off.
    pub edl_strength: f32,
    /// Eye-dome lighting neighbourhood radius in pixels.
    pub edl_radius: f32,
    pub background: [f32; 3],
    /// Each cloud with the fraction of its points to draw and the matrix that
    /// places it in the scene. The display order is random, so a leading
    /// fraction is an even thinning of the cloud.
    pub clouds: Vec<(&'a GpuCloud, f32, Mat4)>,
    pub lines: Vec<&'a GpuLines>,
    /// Triangle lists, three vertices a triangle, in the vertex layout of the lines.
    pub meshes: Vec<&'a GpuLines>,
    /// Draw only what lies in this slab.
    pub section: Option<Clip>,
}

/// Bytes from the matrix of one cloud to the next: the alignment every device allows.
const MODEL_STRIDE: u64 = 256;

/// The matrices that place the clouds of a frame, and how many there is room for.
struct Models {
    buf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    room: usize,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    point_pipeline: wgpu::RenderPipeline,
    dot_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    mesh_pipeline: wgpu::RenderPipeline,
    edl_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    uniform_bind: wgpu::BindGroup,
    model_layout: wgpu::BindGroupLayout,
    models: std::sync::Mutex<Models>,
    edl_layout: wgpu::BindGroupLayout,
    targets: Option<Targets>,
}

impl Renderer {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Renderer {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sylva shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sylva uniforms"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let texture_entry = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let edl_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sylva edl textures"),
            entries: &[texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }), texture_entry(1, wgpu::TextureSampleType::Float { filterable: false })],
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sylva uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sylva uniforms"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() }],
        });
        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sylva scene"),
            bind_group_layouts: &[Some(&uniform_layout)],
            immediate_size: 0,
        });
        let model_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sylva model"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: std::num::NonZeroU64::new(64) },
                count: None,
            }],
        });
        let cloud_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sylva clouds"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&model_layout)],
            immediate_size: 0,
        });
        let screen_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sylva edl"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&edl_layout)],
            immediate_size: 0,
        });
        let depth_stencil = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        let target = |format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
        let scene_targets = [target(COLOR_FORMAT), target(RANGE_FORMAT)];
        let screen_targets = [target(COLOR_FORMAT)];
        let pipeline = |label: &str, layout: &wgpu::PipelineLayout, vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout<'_>>], topology, depth: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                depth_stencil: if depth { depth_stencil.clone() } else { None },
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(fs), compilation_options: Default::default(), targets: if depth { &scene_targets[..] } else { &screen_targets[..] } }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pos_attr = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 }];
        let col_attr = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 0, shader_location: 1 }];
        let line_attr = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 12, shader_location: 1 },
        ];
        let point_pipeline = pipeline(
            "sylva points",
            &cloud_layout,
            "vs_point",
            "fs_point",
            &[
                Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Instance, attributes: &pos_attr }),
                Some(wgpu::VertexBufferLayout { array_stride: 4, step_mode: wgpu::VertexStepMode::Instance, attributes: &col_attr }),
            ],
            wgpu::PrimitiveTopology::TriangleStrip,
            true,
        );
        let dot_pipeline = pipeline(
            "sylva dots",
            &cloud_layout,
            "vs_dot",
            "fs_point",
            &[
                Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &pos_attr }),
                Some(wgpu::VertexBufferLayout { array_stride: 4, step_mode: wgpu::VertexStepMode::Vertex, attributes: &col_attr }),
            ],
            wgpu::PrimitiveTopology::PointList,
            true,
        );
        let line_pipeline = pipeline(
            "sylva lines",
            &scene_layout,
            "vs_line",
            "fs_line",
            &[Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &line_attr })],
            wgpu::PrimitiveTopology::LineList,
            true,
        );
        let mesh_pipeline = pipeline(
            "sylva meshes",
            &scene_layout,
            "vs_line",
            "fs_line",
            &[Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &line_attr })],
            wgpu::PrimitiveTopology::TriangleList,
            true,
        );
        let edl_pipeline = pipeline("sylva edl", &screen_layout, "vs_screen", "fs_edl", &[], wgpu::PrimitiveTopology::TriangleList, false);
        let models = std::sync::Mutex::new(Self::models(&device, &model_layout, 16));
        Renderer { device, queue, point_pipeline, dot_pipeline, line_pipeline, mesh_pipeline, edl_pipeline, uniform_buf, uniform_bind, model_layout, models, edl_layout, targets: None }
    }

    fn models(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, room: usize) -> Models {
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("sylva models"), size: room as u64 * MODEL_STRIDE, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sylva models"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &buf, offset: 0, size: std::num::NonZeroU64::new(64) }) }],
        });
        Models { buf, bind, room }
    }

    /// A renderer with no window, on whichever adapter the system offers.
    pub fn headless() -> Result<Renderer, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .or_else(|_| pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { force_fallback_adapter: true, ..Default::default() })))
            .map_err(|e| format!("no graphics adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).map_err(|e| format!("no graphics device: {e}"))?;
        Ok(Renderer::new(device, queue))
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Size of the targets in pixels, `[0, 0]` before the first frame.
    pub fn size(&self) -> [u32; 2] {
        self.targets.as_ref().map_or([0, 0], |t| t.size)
    }

    /// The texture a frame ends up in. It is replaced when the size changes.
    pub fn output(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.out_view)
    }

    /// Make the targets `size` pixels; true if they were recreated.
    pub fn resize(&mut self, size: [u32; 2]) -> bool {
        let limit = self.device.limits().max_texture_dimension_2d;
        let size = [size[0].clamp(1, limit), size[1].clamp(1, limit)];
        if self.size() == size {
            return false;
        }
        let texture = |label, format, usage| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attach = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let scene_view = texture("sylva scene", COLOR_FORMAT, attach).create_view(&Default::default());
        let range_view = texture("sylva range", RANGE_FORMAT, attach).create_view(&Default::default());
        let depth_view = texture("sylva depth", DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let out_tex = texture("sylva output", COLOR_FORMAT, attach | wgpu::TextureUsages::COPY_SRC);
        let out_view = out_tex.create_view(&Default::default());
        let edl_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sylva edl textures"),
            layout: &self.edl_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&scene_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&range_view) },
            ],
        });
        self.targets = Some(Targets { size, scene_view, range_view, depth_view, out_tex, out_view, edl_bind });
        true
    }

    /// Put a cloud on the GPU. `positions` and `colors` are in display order and of one length.
    pub fn upload_cloud(&self, positions: &[[f32; 3]], colors: &[[u8; 4]]) -> GpuCloud {
        assert_eq!(positions.len(), colors.len());
        let chunks = positions
            .chunks(CHUNK_POINTS)
            .zip(colors.chunks(CHUNK_POINTS))
            .map(|(p, c)| Chunk {
                pos: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("sylva positions"), contents: bytemuck::cast_slice(p), usage: wgpu::BufferUsages::VERTEX }),
                col: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("sylva colours"),
                    contents: bytemuck::cast_slice(c),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
                n: p.len() as u32,
            })
            .collect();
        GpuCloud { chunks }
    }

    /// Replace the colours of a cloud; `colors` is as long as the cloud.
    pub fn update_colors(&self, cloud: &GpuCloud, colors: &[[u8; 4]]) {
        assert_eq!(cloud.len(), colors.len());
        for (chunk, c) in cloud.chunks.iter().zip(colors.chunks(CHUNK_POINTS)) {
            self.queue.write_buffer(&chunk.col, 0, bytemuck::cast_slice(c));
        }
    }

    /// Put line segments (two vertices each) or triangles (three each) on the GPU; None when there are none.
    pub fn upload_lines(&self, vertices: &[LineVertex]) -> Option<GpuLines> {
        if vertices.is_empty() {
            return None;
        }
        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("sylva lines"), contents: bytemuck::cast_slice(vertices), usage: wgpu::BufferUsages::VERTEX });
        Some(GpuLines { buf, n: vertices.len() as u32 })
    }

    /// Draw a frame into the output texture. [`Renderer::resize`] must have been called.
    pub fn render(&self, scene: &Scene<'_>) {
        let Some(t) = &self.targets else { return };
        let bg = scene.background;
        let uniforms = Uniforms {
            view_proj: scene.view.view_proj,
            viewport: [t.size[0] as f32, t.size[1] as f32],
            point_size: scene.point_size.max(1.0),
            edl_strength: scene.edl_strength,
            near: scene.view.near,
            far: scene.view.far,
            ortho: scene.view.ortho as u32,
            edl_radius: scene.edl_radius,
            background: [bg[0], bg[1], bg[2], scene.span],
            section_across: scene.section.map_or([0.0; 4], |c| [c.across[0], c.across[1], c.across[2], crate::camera::dot(c.across, c.centre)]),
            section_along: scene.section.map_or([0.0; 4], |c| [c.along[0], c.along[1], c.along[2], crate::camera::dot(c.along, c.centre)]),
            section_half: scene.section.map_or([0.0; 4], |c| [c.half_thickness, c.half_length, 1.0, 0.0]),
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let mut models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        if scene.clouds.len() > models.room {
            *models = Self::models(&self.device, &self.model_layout, scene.clouds.len().next_power_of_two());
        }
        if !scene.clouds.is_empty() {
            let mut bytes = vec![0u8; scene.clouds.len() * MODEL_STRIDE as usize];
            for ((_, _, m), slot) in scene.clouds.iter().zip(bytes.chunks_mut(MODEL_STRIDE as usize)) {
                slot[..64].copy_from_slice(bytemuck::bytes_of(m));
            }
            self.queue.write_buffer(&models.buf, 0, &bytes);
        }
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sylva frame") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sylva scene"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.scene_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: bg[0] as f64, g: bg[1] as f64, b: bg[2] as f64, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.range_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.uniform_bind, &[]);
            // Points of one pixel are drawn as such, at a vertex each where a square takes four.
            let dots = scene.point_size < 1.5;
            pass.set_pipeline(if dots { &self.dot_pipeline } else { &self.point_pipeline });
            for (k, (cloud, fraction, _)) in scene.clouds.iter().enumerate() {
                pass.set_bind_group(1, &models.bind, &[(k as u64 * MODEL_STRIDE) as u32]);
                for chunk in &cloud.chunks {
                    let n = ((chunk.n as f64 * fraction.clamp(0.0, 1.0) as f64).ceil() as u32).min(chunk.n);
                    if n == 0 {
                        continue;
                    }
                    pass.set_vertex_buffer(0, chunk.pos.slice(..));
                    pass.set_vertex_buffer(1, chunk.col.slice(..));
                    if dots {
                        pass.draw(0..n, 0..1);
                    } else {
                        pass.draw(0..4, 0..n);
                    }
                }
            }
            pass.set_pipeline(&self.mesh_pipeline);
            for mesh in &scene.meshes {
                pass.set_vertex_buffer(0, mesh.buf.slice(..));
                pass.draw(0..mesh.n - mesh.n % 3, 0..1);
            }
            pass.set_pipeline(&self.line_pipeline);
            for lines in &scene.lines {
                pass.set_vertex_buffer(0, lines.buf.slice(..));
                pass.draw(0..lines.n, 0..1);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sylva edl"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.edl_pipeline);
            pass.set_bind_group(0, &self.uniform_bind, &[]);
            pass.set_bind_group(1, &t.edl_bind, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
    }

    /// Wait until the frames sent so far are drawn, at most `limit`; true if they were.
    /// A frame is otherwise drawn in the background, so that its cost cannot be timed.
    pub fn finish(&self, limit: std::time::Duration) -> bool {
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(limit) }).is_ok()
    }

    /// The last frame as tightly packed RGBA rows, top row first.
    pub fn read_pixels(&self) -> Result<Vec<u8>, String> {
        let t = self.targets.as_ref().ok_or("nothing has been rendered")?;
        read_texture(&self.device, &self.queue, &t.out_tex, t.size)
    }
}

/// An RGBA texture of `size` pixels as tightly packed rows, top row first.
pub fn read_texture(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture, size: [u32; 2]) -> Result<Vec<u8>, String> {
    let [w, h] = size;
    let row = (4 * w).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("sylva readback"), size: row as u64 * h as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sylva readback") });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
    let data = buf.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(4 * w as usize * h as usize);
    for y in 0..h as usize {
        let start = y * row as usize;
        out.extend_from_slice(&data[start..start + 4 * w as usize]);
    }
    Ok(out)
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::camera::Camera;

    #[test]
    #[ignore = "a timing, not a check"]
    fn frame_time() {
        let mut r = Renderer::headless().unwrap();
        let n = 20_000_000usize;
        let mut s = 1u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        let pos: Vec<[f32; 3]> = (0..n).map(|_| [rnd() * 60.0 - 30.0, rnd() * 60.0 - 30.0, rnd() * rnd() * 30.0]).collect();
        let col = vec![[200u8, 180, 90, 255]; n];
        let cloud = r.upload_cloud(&pos, &col);
        r.resize([1400, 900]);
        let mut cam = Camera::default();
        cam.fit([-30.0, -30.0, 0.0], [30.0, 30.0, 30.0]);
        for size in [1.0f32, 2.0, 4.0] {
            for m in [1_000_000usize, 4_000_000, 20_000_000] {
                let mut t = Vec::new();
                for _ in 0..4 {
                    let t0 = std::time::Instant::now();
                    r.render(&Scene { view: cam.view(1400.0 / 900.0), span: cam.span(), point_size: size, edl_strength: 1.0, edl_radius: 1.0, background: [0.1; 3], clouds: vec![(&cloud, m as f32 / n as f32, crate::camera::IDENTITY)], lines: vec![], meshes: vec![], section: None });
                    assert!(r.finish(std::time::Duration::from_secs(10)));
                    t.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                eprintln!("size {size} points {m}: {:.0} ms", t[1..].iter().cloned().fold(f64::MAX, f64::min));
            }
        }
    }
}
