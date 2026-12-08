use std::{
    borrow::Cow,
    mem,
    ops::{Deref, DerefMut},
};

pub use wgpu::{AddressMode, FilterMode};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, BlendState, Buffer, BufferAddress,
    BufferDescriptor, BufferUsages, ColorTargetState, ColorWrites, Device, Extent3d, FragmentState,
    FrontFace, Label, MultisampleState, Origin3d, PipelineCompilationOptions,
    PipelineLayoutDescriptor, PolygonMode, PrimitiveState, PrimitiveTopology, Queue, RenderPass,
    RenderPipeline, RenderPipelineDescriptor, SamplerBindingType, SamplerDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, TexelCopyBufferLayout,
    TexelCopyTextureInfo, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
    VertexBufferLayout, VertexState, VertexStepMode, vertex_attr_array,
};

use image::{Rgba, RgbaImage};

/// Unit used to represent a quantity of pixels.
pub type PixelUnit = u32;

/// Unit used to represent length across a surface. `1.0` corresponds to one half-length of the surface along each respective axis.
pub type SurfaceUnit = f32;

/// Represents a coordinate on a surface, where `(0.0, 0.0)` is the center and `(1.0, 1.0)` is the top-right.
pub type SurfaceCoord = [SurfaceUnit; 2];

/// Unit used to represent length across a texture. `1.0` corresponds to one length of the texture along each respective axis.
pub type TextureUnit = f32;

/// Represents a coordinate on a texture, where `(0.0, 0.0)` is the top-left and `(1.0, 1.0)` is the bottom-right.
pub type TextureCoord = [TextureUnit; 2];

const IMAGE_TEXTURE_FORMAT: TextureFormat = TextureFormat::Bgra8UnormSrgb;

const BUFFER_USAGES_VERTEX: BufferUsages = BufferUsages::COPY_DST.union(BufferUsages::VERTEX);

/// Converts RGBA image buffer to vector of BGRA pixels.
fn rgba_to_bgra(mut image: RgbaImage) -> Vec<u8> {
    for Rgba(components) in image.pixels_mut() {
        components.swap(0, 2);
    }

    image.into_vec()
}

// Bind group contains `texture2d` at binding zero.
const TEXTURE_BINDING: u32 = 0;

/// Handle to an Rgba8 Texture on the GPU.
#[derive(Clone, Debug)]
pub struct Image {
    view: TextureView,
    pub(crate) bind_group: BindGroup,
    width: PixelUnit,
    height: PixelUnit,
}

impl Image {
    /// Creates a new image texture using a buffer on the gpu.
    pub fn new(device: &Device, queue: &Queue, label: Label<'_>, image: RgbaImage) -> Image {
        let (width, height) = image.dimensions();
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        // Create blank texture.
        let texture = device.create_texture(&TextureDescriptor {
            label,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: IMAGE_TEXTURE_FORMAT,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[], // No need for views that aren't Rgba8UnormSrgb.
            texture_binding_view_dimension: None,
        });

        // Write image data into blank texture.
        let copy_info = TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0, // No mips are being generated.
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All, // Copy depth, stencil, and colour (colour can't be selected by itself).
        };
        let bytes_per_row = width * 4; // Four channels (rgba) per pixel, one byte per channel.
        let rows_per_image = height;
        let buffer_layout = TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(rows_per_image),
        };
        let image_bgra = rgba_to_bgra(image);
        queue.write_texture(copy_info, &image_bgra, buffer_layout, size);

        // Create shader bind group.
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label,
            entries: &[BindGroupLayoutEntry {
                binding: TEXTURE_BINDING,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label,
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: TEXTURE_BINDING,
                resource: BindingResource::TextureView(&view),
            }],
        });

        Image {
            view,
            bind_group,
            width,
            height,
        }
    }

    pub fn width(&self) -> PixelUnit {
        self.width
    }

    pub fn height(&self) -> PixelUnit {
        self.height
    }

    pub fn size(&self) -> (PixelUnit, PixelUnit) {
        (self.width, self.height)
    }

    pub fn view(&self) -> &TextureView {
        &self.view
    }

    pub fn bind_group(&self) -> &BindGroup {
        &self.bind_group
    }
}

impl AsRef<Image> for Image {
    fn as_ref(&self) -> &Image {
        self
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SurfaceQuad(pub [SurfaceCoord; 4]);

impl SurfaceQuad {
    /// Quad that covers the entire surface.
    pub const FULL: SurfaceQuad = SurfaceQuad([[-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]);
}

impl Deref for SurfaceQuad {
    type Target = [SurfaceCoord; 4];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for SurfaceQuad {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TextureQuad(pub [TextureCoord; 4]);

impl TextureQuad {
    /// Quad that samples an entire image.
    pub const FULL: TextureQuad = TextureQuad([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
}

impl Deref for TextureQuad {
    type Target = [TextureCoord; 4];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for TextureQuad {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ImageVertex {
    pos: [f32; 2],
    uvs: [f32; 2],
}

impl ImageVertex {
    const VERTEX_BUFFER_LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: mem::size_of::<ImageVertex>() as BufferAddress,
        step_mode: VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x2, 1 => Float32x2],
    };
}

pub struct ImageRendererDesc<L> {
    pub label: L,
    pub address_mode: AddressMode,
    pub filter_mode: FilterMode,
}

type QuadVertices = [ImageVertex; 6];

const SAMPLER_BINDING: u32 = 0;

/// A renderer capable of rendering quads with images on them to the screen.
#[derive(Debug)]
pub struct ImageRenderer {
    sampler_bind_group: BindGroup,
    render_pipeline: RenderPipeline,
    buffer_vertex: Buffer,
    prepared: Vec<BindGroup>,
}

impl ImageRenderer {
    /// Creates a new [`ImageRenderer`].
    pub fn new<'a, L: Into<Label<'a>>>(
        device: &Device,
        desc: ImageRendererDesc<L>,
    ) -> ImageRenderer {
        let ImageRendererDesc {
            label,
            address_mode,
            filter_mode,
        } = desc;
        let label = label.into();

        // sampler created using address and filter modes from descriptor
        let sampler = device.create_sampler(&SamplerDescriptor {
            label,
            address_mode_u: address_mode,
            address_mode_v: address_mode,
            address_mode_w: address_mode,
            mag_filter: filter_mode,
            min_filter: filter_mode,
            ..SamplerDescriptor::default()
        });

        let sampler_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label,
                entries: &[BindGroupLayoutEntry {
                    binding: SAMPLER_BINDING,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                }],
            });

        let sampler_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label,
            layout: &sampler_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Sampler(&sampler),
            }],
        });

        let image_texture_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label,
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });

        let shader_module = device.create_shader_module(ShaderModuleDescriptor {
            label,
            source: ShaderSource::Wgsl(Cow::Borrowed(include_str!("./image.wgsl"))),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[
                Some(&sampler_bind_group_layout),
                Some(&image_texture_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let vertex = VertexState {
            module: &shader_module,
            entry_point: Some("vs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            buffers: &[Some(ImageVertex::VERTEX_BUFFER_LAYOUT)],
        };
        let primitive = PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        };
        let fragment = FragmentState {
            module: &shader_module,
            entry_point: Some("fs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            targets: &[Some(ColorTargetState {
                format: IMAGE_TEXTURE_FORMAT,
                blend: Some(BlendState::ALPHA_BLENDING),
                write_mask: ColorWrites::ALL,
            })],
        };

        let render_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label,
            layout: Some(&pipeline_layout),
            vertex,
            primitive,
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(fragment),
            cache: None,
            multiview_mask: None,
        });

        let buffer_vertex = device.create_buffer(&BufferDescriptor {
            label,
            size: mem::size_of::<QuadVertices>() as BufferAddress, // Set initial size to be able to hold one instance.
            usage: BUFFER_USAGES_VERTEX,
            mapped_at_creation: false,
        });

        ImageRenderer {
            sampler_bind_group,
            render_pipeline,
            buffer_vertex,
            prepared: Vec::new(),
        }
    }
}

/// Describes an instance of an image to render to the screen.
#[derive(Clone, Copy, Debug)]
pub struct Instance<'tex> {
    /// Image to use.
    pub image: &'tex Image,
    /// Vertices of the image on the surface.
    pub vertices: SurfaceQuad,
    /// Coordinates to sample from the image.
    pub uvs: TextureQuad,
}

/// Returns instance vertices in the correct format to be written to vertex buffer.
fn format_instance_verts(instance: &Instance<'_>) -> [ImageVertex; 6] {
    let tl = ImageVertex {
        pos: instance.vertices[0].into(),
        uvs: instance.uvs[0].into(),
    };
    let tr = ImageVertex {
        pos: instance.vertices[1].into(),
        uvs: instance.uvs[1].into(),
    };
    let bl = ImageVertex {
        pos: instance.vertices[2].into(),
        uvs: instance.uvs[2].into(),
    };
    let br = ImageVertex {
        pos: instance.vertices[3].into(),
        uvs: instance.uvs[3].into(),
    };

    [tr, tl, bl, bl, br, tr]
}

impl ImageRenderer {
    pub fn prepare<'img, I>(&mut self, device: &Device, queue: &Queue, instances: I)
    where
        I: IntoIterator<Item = Instance<'img>>,
    {
        self.prepared.clear();
        let mut vertices = Vec::new();

        // Collect all instance bind groups and formatted vertices.
        for instance in instances {
            self.prepared.push(instance.image.bind_group.clone());
            vertices.push(format_instance_verts(&instance));
        }

        // Create larger buffer if necessary.
        let size_current = self.buffer_vertex.size();
        let size_required = (vertices.len() * mem::size_of::<QuadVertices>()) as u64;
        if size_required > size_current {
            self.buffer_vertex = device.create_buffer(&BufferDescriptor {
                label: None,
                size: size_required,
                usage: BUFFER_USAGES_VERTEX,
                mapped_at_creation: false,
            });
        }

        // Write all instance vertices to vertex buffer.
        queue.write_buffer(&self.buffer_vertex, 0, bytemuck::cast_slice(&vertices));
    }

    /// Draws the provided instances in order using the provided render pass.
    pub fn render<'tex>(&self, pass: &mut RenderPass<'_>) {
        // Draw instances in order.
        pass.set_pipeline(&self.render_pipeline);
        pass.set_vertex_buffer(0, self.buffer_vertex.slice(..));
        pass.set_bind_group(0, &self.sampler_bind_group, &[]);
        for (index, bind_group) in self.prepared.iter().enumerate() {
            let vertex_start = (6 * index) as u32;
            let vertex_end = vertex_start + (6 as u32);
            let vertex_range = vertex_start..vertex_end;

            pass.set_bind_group(1, bind_group, &[]);
            pass.draw(vertex_range, 0..1);
        }
    }
}
