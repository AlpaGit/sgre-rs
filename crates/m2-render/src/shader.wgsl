// Pure-WGSL shaders for M2LIB 2D sprites, E-mote meshes, bitmap/vector glyphs,
// stencil mask writes, and hardware YUV420p video decoding.

struct Globals {
    // (2.0 / virtual_w, 2.0 / virtual_h, 0.0, 0.0)
    inv_screen: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> globals: Globals;

struct VertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color_mul: vec4<f32>,
    @location(3) color_add: vec4<f32>,
    // Packed flags: x = swizzle (0=RGBA, 1=L8, 2=A8), y = premultiply_out (0=straight, 1=premul)
    @location(4) flags: vec2<u32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color_mul: vec4<f32>,
    @location(2) color_add: vec4<f32>,
    @location(3) @interpolate(flat) flags: vec2<u32>,
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    let ndc_x = v.pos.x * globals.inv_screen.x - 1.0;
    let ndc_y = 1.0 - v.pos.y * globals.inv_screen.y;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = v.uv;
    out.color_mul = v.color_mul;
    out.color_add = v.color_add;
    out.flags = v.flags;
    return out;
}

@group(1) @binding(0)
var t_color: texture_2d<f32>;
@group(1) @binding(1)
var s_color: sampler;

fn sample_swizzled(uv: vec2<f32>, swizzle: u32) -> vec4<f32> {
    let raw = textureSample(t_color, s_color, uv);
    if swizzle == 1u {
        // L8 uploaded as R8Unorm -> (L, L, L, 1.0)
        return vec4<f32>(raw.r, raw.r, raw.r, 1.0);
    }
    if swizzle == 2u {
        // A8 uploaded as R8Unorm -> (1.0, 1.0, 1.0, A)
        return vec4<f32>(1.0, 1.0, 1.0, raw.r);
    }
    return raw;
}

@fragment
fn fs_sprite(in: VertexOut) -> @location(0) vec4<f32> {
    let tex = sample_swizzled(in.uv, in.flags.x);
    let rgb = clamp(tex.rgb * in.color_mul.rgb + in.color_add.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let a = clamp(tex.a * in.color_mul.a + in.color_add.a, 0.0, 1.0);
    if in.flags.y == 1u {
        // Premultiply RGB by alpha for Multiply/Screen blend pipelines.
        return vec4<f32>(rgb * a, a);
    }
    return vec4<f32>(rgb, a);
}

@fragment
fn fs_sprite_stencil_write(in: VertexOut) -> @location(0) vec4<f32> {
    let tex = sample_swizzled(in.uv, in.flags.x);
    let rgb = clamp(tex.rgb * in.color_mul.rgb + in.color_add.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let a = clamp(tex.a * in.color_mul.a + in.color_add.a, 0.0, 1.0);
    if a < 0.05 {
        discard;
    }
    if in.flags.y == 1u {
        return vec4<f32>(rgb * a, a);
    }
    return vec4<f32>(rgb, a);
}

@fragment
fn fs_mask_write(in: VertexOut) -> @location(0) vec4<f32> {
    let tex = sample_swizzled(in.uv, in.flags.x);
    let a = clamp(tex.a * in.color_mul.a + in.color_add.a, 0.0, 1.0);
    if a < 0.05 {
        discard;
    }
    return vec4<f32>(1.0, 1.0, 1.0, a);
}

