struct Vertex {
    @location(0) pos: vec2<f32>,
    @location(1) sample_coords: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) sample_coords: vec2<f32>,
}

@vertex
fn vs_main(vertex: Vertex) -> VertexOutput {
    var output: VertexOutput;

    output.clip_pos = vec4(vertex.pos, 0.0, 1.0);
    output.sample_coords = vertex.sample_coords;
    return output;
}

@group(0) @binding(0)
var image_texture_sampler: sampler;
@group(1) @binding(0)
var image_texture: texture_2d<f32>;

@fragment
fn fs_main(vertex_output: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(image_texture, image_texture_sampler, vertex_output.sample_coords);
}
