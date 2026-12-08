//! `wgpu` render pipelines, blend/stencil state matrix, and grow-only dynamic vertex/index buffers.

use bytemuck::{Pod, Zeroable};
use m2_motion::BlendMode;

/// Depth-stencil texture format used for M2LIB / E-mote stencil masking.
pub const STENCIL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;

/// Texture channel swizzle passed to `shader.wgsl`.
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum TextureSwizzle {
    /// Standard 4-channel RGBA (BC7 or RGBA8).
    Rgba = 0,
    /// Single-channel luminance (`R8Unorm` -> `(r, r, r, 1)`).
    L8 = 1,
    /// Single-channel alpha (`R8Unorm` -> `(1, 1, 1, r)`).
    A8 = 2,
}

/// GPU vertex matching `VertexIn` in `shader.wgsl` and `video.wgsl`.
///
/// `Copy` because it is a compact 56-byte POD vertex uploaded directly into the dynamic vertex buffer.
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct GpuVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color_mul: [f32; 4],
    pub color_add: [f32; 4],
    /// `[swizzle, premultiply_out]`.
    pub flags: [u32; 2],
}

impl GpuVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x2,
        1 => Float32x2,
        2 => Float32x4,
        3 => Float32x4,
        4 => Uint32x2,
    ];

    pub const fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Screen-space orthographic projection uniform matching `Globals` in WGSL.
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct GlobalsUniform {
    pub inv_screen: [f32; 4],
}

/// High-level pipeline selector for a draw batch.
///
/// `Copy` because it is a compact fieldless enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum SpritePipelineKind {
    Normal,
    Add,
    Multiply,
    Screen,
    Subtract,
    MaskWrite,
    VideoYuv,
    VideoNv12,
}

impl SpritePipelineKind {
    /// Maps an M2LIB / `m2-motion` [`BlendMode`] to a sprite pipeline kind and whether the
    /// fragment shader should premultiply RGB by alpha before blending.
    #[inline]
    pub const fn from_blend(blend: BlendMode) -> (Self, u32) {
        match blend {
            BlendMode::Normal | BlendMode::Unknown(_) => (Self::Normal, 0),
            BlendMode::Add => (Self::Add, 0),
            BlendMode::Multiply => (Self::Multiply, 1),
            BlendMode::Screen => (Self::Screen, 1),
            BlendMode::Subtract => (Self::Subtract, 0),
            BlendMode::Mask => (Self::MaskWrite, 0),
        }
    }

    /// Maps an M2LIB `LayerNode::blend_mode` integer to a sprite pipeline kind.
    #[inline]
    pub const fn from_layer_blend(raw: i32) -> (Self, u32) {
        match raw & 0x0f {
            1 => (Self::Add, 0),
            2 => (Self::Subtract, 0),
            3 => (Self::Multiply, 1),
            4 => (Self::Screen, 1),
            _ => (Self::Normal, 0),
        }
    }
}

/// Stencil test mode paired with a sprite pipeline.
///
/// `Copy` because it is a compact fieldless enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum StencilMode {
    /// Ignore stencil buffer (`Always`, `Keep`).
    Always,
    /// Write stencil reference on opaque fragments (`Always`, `Replace`).
    WriteReplace,
    /// Draw only where `reference <= stencil_buffer` (`LessEqual`, `Keep`), supporting nested
    /// stencil masks (e.g. E-mote full-body mask around nested eye/sleeve masks) without clears.
    TestMask,
}

/// All compiled `wgpu::RenderPipeline`s and shared bind group layouts for a target color format.
pub struct PipelineSet {
    pub target_format: wgpu::TextureFormat,
    pub globals_bgl: wgpu::BindGroupLayout,
    pub sprite_bgl: wgpu::BindGroupLayout,
    pub video_bgl: wgpu::BindGroupLayout,
    pub video_nv12_bgl: wgpu::BindGroupLayout,
    pub globals_buffer: wgpu::Buffer,
    pub globals_bg: wgpu::BindGroup,
    pub sampler_linear: wgpu::Sampler,
    pub sampler_nearest: wgpu::Sampler,
    // Unmasked pipelines
    pub normal: wgpu::RenderPipeline,
    pub add: wgpu::RenderPipeline,
    pub multiply: wgpu::RenderPipeline,
    pub screen: wgpu::RenderPipeline,
    pub subtract: wgpu::RenderPipeline,
    // Color + stencil-write pipelines (`WriteReplace` + alpha-test discard)
    pub normal_stencil_write: wgpu::RenderPipeline,
    pub add_stencil_write: wgpu::RenderPipeline,
    pub multiply_stencil_write: wgpu::RenderPipeline,
    pub screen_stencil_write: wgpu::RenderPipeline,
    pub subtract_stencil_write: wgpu::RenderPipeline,
    // Stencil-tested pipelines (`TestMask`: `ref <= stencil_buffer`)
    pub normal_masked: wgpu::RenderPipeline,
    pub add_masked: wgpu::RenderPipeline,
    pub multiply_masked: wgpu::RenderPipeline,
    pub screen_masked: wgpu::RenderPipeline,
    pub subtract_masked: wgpu::RenderPipeline,
    // Stencil-only write pipeline (no color writes)
    pub mask_write: wgpu::RenderPipeline,
    // Hardware YUV420p and NV12 video pipelines (unmasked + masked)
    pub video_yuv: wgpu::RenderPipeline,
    pub video_yuv_masked: wgpu::RenderPipeline,
    pub video_nv12: wgpu::RenderPipeline,
    pub video_nv12_masked: wgpu::RenderPipeline,
}

impl PipelineSet {
    /// Compiles all shaders and creates every blend/stencil pipeline for `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("m2_globals_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let sprite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("m2_sprite_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let video_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("m2_video_yuv_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let video_nv12_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("m2_video_nv12_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("m2_globals_ubo"),
            size: std::mem::size_of::<GlobalsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("m2_globals_bg"),
            layout: &globals_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buffer.as_entire_binding(),
            }],
        });

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("m2_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("m2_nearest_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let sprite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("m2_sprite_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let video_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("m2_video_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("video.wgsl").into()),
        });
        let video_nv12_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("m2_video_nv12_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("video_nv12.wgsl").into()),
        });

        let sprite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("m2_sprite_pl"),
            bind_group_layouts: &[&globals_bgl, &sprite_bgl],
            push_constant_ranges: &[],
        });
        let video_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("m2_video_pl"),
            bind_group_layouts: &[&globals_bgl, &video_bgl],
            push_constant_ranges: &[],
        });
        let video_nv12_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("m2_video_nv12_pl"),
            bind_group_layouts: &[&globals_bgl, &video_nv12_bgl],
            push_constant_ranges: &[],
        });

        let blend_normal = wgpu::BlendState::ALPHA_BLENDING;
        let blend_add = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        // Premultiplied multiply: `src_rgb * src_a * dst_rgb + dst_rgb * (1 - src_a)`.
        let blend_multiply = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Dst,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        // Premultiplied screen: `src_rgb * src_a * (1 - dst_rgb) + dst_rgb`.
        let blend_screen = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDst,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let blend_subtract = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::ReverseSubtract,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let make_sprite = |label: &str,
                           blend: Option<wgpu::BlendState>,
                           writes: wgpu::ColorWrites,
                           fs_entry: &str,
                           stencil: StencilMode| {
            create_pipeline(
                device,
                label,
                &sprite_pl,
                &sprite_shader,
                fs_entry,
                target_format,
                blend,
                writes,
                stencil,
            )
        };

        let normal = make_sprite(
            "m2_normal",
            Some(blend_normal),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::Always,
        );
        let add = make_sprite(
            "m2_add",
            Some(blend_add),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::Always,
        );
        let multiply = make_sprite(
            "m2_multiply",
            Some(blend_multiply),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::Always,
        );
        let screen = make_sprite(
            "m2_screen",
            Some(blend_screen),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::Always,
        );
        let subtract = make_sprite(
            "m2_subtract",
            Some(blend_subtract),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::Always,
        );

        let normal_stencil_write = make_sprite(
            "m2_normal_stencil_write",
            Some(blend_normal),
            wgpu::ColorWrites::ALL,
            "fs_sprite_stencil_write",
            StencilMode::WriteReplace,
        );
        let add_stencil_write = make_sprite(
            "m2_add_stencil_write",
            Some(blend_add),
            wgpu::ColorWrites::ALL,
            "fs_sprite_stencil_write",
            StencilMode::WriteReplace,
        );
        let multiply_stencil_write = make_sprite(
            "m2_multiply_stencil_write",
            Some(blend_multiply),
            wgpu::ColorWrites::ALL,
            "fs_sprite_stencil_write",
            StencilMode::WriteReplace,
        );
        let screen_stencil_write = make_sprite(
            "m2_screen_stencil_write",
            Some(blend_screen),
            wgpu::ColorWrites::ALL,
            "fs_sprite_stencil_write",
            StencilMode::WriteReplace,
        );
        let subtract_stencil_write = make_sprite(
            "m2_subtract_stencil_write",
            Some(blend_subtract),
            wgpu::ColorWrites::ALL,
            "fs_sprite_stencil_write",
            StencilMode::WriteReplace,
        );

        let normal_masked = make_sprite(
            "m2_normal_masked",
            Some(blend_normal),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::TestMask,
        );
        let add_masked = make_sprite(
            "m2_add_masked",
            Some(blend_add),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::TestMask,
        );
        let multiply_masked = make_sprite(
            "m2_multiply_masked",
            Some(blend_multiply),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::TestMask,
        );
        let screen_masked = make_sprite(
            "m2_screen_masked",
            Some(blend_screen),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::TestMask,
        );
        let subtract_masked = make_sprite(
            "m2_subtract_masked",
            Some(blend_subtract),
            wgpu::ColorWrites::ALL,
            "fs_sprite",
            StencilMode::TestMask,
        );

        let mask_write = make_sprite(
            "m2_mask_write",
            None,
            wgpu::ColorWrites::empty(),
            "fs_mask_write",
            StencilMode::WriteReplace,
        );

        let video_yuv = create_pipeline(
            device,
            "m2_video_yuv",
            &video_pl,
            &video_shader,
            "fs_yuv420",
            target_format,
            Some(blend_normal),
            wgpu::ColorWrites::ALL,
            StencilMode::Always,
        );
        let video_yuv_masked = create_pipeline(
            device,
            "m2_video_yuv_masked",
            &video_pl,
            &video_shader,
            "fs_yuv420",
            target_format,
            Some(blend_normal),
            wgpu::ColorWrites::ALL,
            StencilMode::TestMask,
        );
        let video_nv12 = create_pipeline(
            device,
            "m2_video_nv12",
            &video_nv12_pl,
            &video_nv12_shader,
            "fs_nv12",
            target_format,
            Some(blend_normal),
            wgpu::ColorWrites::ALL,
            StencilMode::Always,
        );
        let video_nv12_masked = create_pipeline(
            device,
            "m2_video_nv12_masked",
            &video_nv12_pl,
            &video_nv12_shader,
            "fs_nv12",
            target_format,
            Some(blend_normal),
            wgpu::ColorWrites::ALL,
            StencilMode::TestMask,
        );

        Self {
            target_format,
            globals_bgl,
            sprite_bgl,
            video_bgl,
            video_nv12_bgl,
            globals_buffer,
            globals_bg,
            sampler_linear,
            sampler_nearest,
            normal,
            add,
            multiply,
            screen,
            subtract,
            normal_stencil_write,
            add_stencil_write,
            multiply_stencil_write,
            screen_stencil_write,
            subtract_stencil_write,
            normal_masked,
            add_masked,
            multiply_masked,
            screen_masked,
            subtract_masked,
            mask_write,
            video_yuv,
            video_yuv_masked,
            video_nv12,
            video_nv12_masked,
        }
    }

    /// Selects the precompiled pipeline for `(kind, stencil)`.
    #[inline]
    pub fn select(&self, kind: SpritePipelineKind, stencil: StencilMode) -> &wgpu::RenderPipeline {
        match (kind, stencil) {
            (SpritePipelineKind::MaskWrite, _) => &self.mask_write,
            (SpritePipelineKind::Normal, StencilMode::Always) => &self.normal,
            (SpritePipelineKind::Add, StencilMode::Always) => &self.add,
            (SpritePipelineKind::Multiply, StencilMode::Always) => &self.multiply,
            (SpritePipelineKind::Screen, StencilMode::Always) => &self.screen,
            (SpritePipelineKind::Subtract, StencilMode::Always) => &self.subtract,
            (SpritePipelineKind::Normal, StencilMode::WriteReplace) => &self.normal_stencil_write,
            (SpritePipelineKind::Add, StencilMode::WriteReplace) => &self.add_stencil_write,
            (SpritePipelineKind::Multiply, StencilMode::WriteReplace) => {
                &self.multiply_stencil_write
            }
            (SpritePipelineKind::Screen, StencilMode::WriteReplace) => &self.screen_stencil_write,
            (SpritePipelineKind::Subtract, StencilMode::WriteReplace) => {
                &self.subtract_stencil_write
            }
            (SpritePipelineKind::Normal, StencilMode::TestMask) => &self.normal_masked,
            (SpritePipelineKind::Add, StencilMode::TestMask) => &self.add_masked,
            (SpritePipelineKind::Multiply, StencilMode::TestMask) => &self.multiply_masked,
            (SpritePipelineKind::Screen, StencilMode::TestMask) => &self.screen_masked,
            (SpritePipelineKind::Subtract, StencilMode::TestMask) => &self.subtract_masked,
            (SpritePipelineKind::VideoYuv, StencilMode::TestMask) => &self.video_yuv_masked,
            (SpritePipelineKind::VideoYuv, _) => &self.video_yuv,
            (SpritePipelineKind::VideoNv12, StencilMode::TestMask) => &self.video_nv12_masked,
            (SpritePipelineKind::VideoNv12, _) => &self.video_nv12,
        }
    }

    /// Updates the screen-space orthographic projection uniform for `(virtual_w, virtual_h)`.
    pub fn write_globals(&self, queue: &wgpu::Queue, virtual_w: f32, virtual_h: f32) {
        let u = GlobalsUniform {
            inv_screen: [2.0 / virtual_w.max(1.0), 2.0 / virtual_h.max(1.0), 0.0, 0.0],
        };
        queue.write_buffer(&self.globals_buffer, 0, bytemuck::bytes_of(&u));
    }
}

#[allow(clippy::too_many_arguments)]
fn create_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    target_format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    write_mask: wgpu::ColorWrites,
    stencil_mode: StencilMode,
) -> wgpu::RenderPipeline {
    let stencil_face = match stencil_mode {
        StencilMode::Always => wgpu::StencilFaceState::IGNORE,
        StencilMode::WriteReplace => wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op: wgpu::StencilOperation::Replace,
        },
        StencilMode::TestMask => wgpu::StencilFaceState {
            // In WebGPU/D3D12/Vulkan, `LessEqual` passes when `reference <= stencil_buffer`,
            // allowing nested inner masks (higher ref) to remain inside an outer mask (lower ref).
            compare: wgpu::CompareFunction::LessEqual,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op: wgpu::StencilOperation::Keep,
        },
    };
    let stencil_write_mask = if matches!(stencil_mode, StencilMode::WriteReplace) {
        0xFF
    } else {
        0x00
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[GpuVertex::layout()],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend,
                write_mask,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            // M2LIB flips sprites via negative scale, inverting winding; disable backface cull.
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: STENCIL_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Always,
            stencil: wgpu::StencilState {
                front: stencil_face,
                back: stencil_face,
                read_mask: 0xFF,
                write_mask: stencil_write_mask,
            },
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// Grow-only dynamic GPU vertex & index buffer pair reused across frames with zero steady-state
/// GPU buffer reallocations.
pub struct DynamicMeshBuffers {
    vertex_buf: wgpu::Buffer,
    vertex_cap: usize,
    index_buf: wgpu::Buffer,
    index_cap: usize,
}

impl DynamicMeshBuffers {
    /// Creates initial dynamic buffers sized for a typical visual novel scene.
    pub fn new(device: &wgpu::Device) -> Self {
        let vertex_cap = 8192;
        let index_cap = 24576;
        Self {
            vertex_buf: create_vertex_buf(device, vertex_cap),
            vertex_cap,
            index_buf: create_index_buf(device, index_cap),
            index_cap,
        }
    }

    /// Uploads `vertices` and `indices`, growing GPU buffers geometrically only when needed.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: &[GpuVertex],
        indices: &[u32],
    ) {
        if vertices.len() > self.vertex_cap {
            self.vertex_cap = vertices.len().next_power_of_two().max(1024);
            self.vertex_buf = create_vertex_buf(device, self.vertex_cap);
        }
        if indices.len() > self.index_cap {
            self.index_cap = indices.len().next_power_of_two().max(3072);
            self.index_buf = create_index_buf(device, self.index_cap);
        }
        if !vertices.is_empty() {
            queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(vertices));
        }
        if !indices.is_empty() {
            queue.write_buffer(&self.index_buf, 0, bytemuck::cast_slice(indices));
        }
    }

    #[inline]
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buf
    }

    #[inline]
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buf
    }
}

fn create_vertex_buf(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("m2_dynamic_vb"),
        size: (count * std::mem::size_of::<GpuVertex>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_index_buf(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("m2_dynamic_ib"),
        size: (count * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
