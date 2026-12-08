// Hardware NV12 (R8Unorm Y + Rg8Unorm interleaved UV) -> RGB (BT.709 studio range) video shader.

struct Globals {
    inv_screen: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> globals: Globals;

struct VertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color_mul: vec4<f32>,
    @location(3) color_add: vec4<f32>,
    @location(4) flags: vec2<u32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color_mul: vec4<f32>,
    @location(2) color_add: vec4<f32>,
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
    return out;
}

@group(1) @binding(0)
var t_y: texture_2d<f32>;
@group(1) @binding(1)
var t_uv: texture_2d<f32>;
@group(1) @binding(2)
var s_nv12: sampler;

@fragment
fn fs_nv12(in: VertexOut) -> @location(0) vec4<f32> {
    let y_raw = textureSample(t_y, s_nv12, in.uv).r;
    let uv_raw = textureSample(t_uv, s_nv12, in.uv).rg;

    let y = (y_raw - (16.0 / 255.0)) * (255.0 / 219.0);
    let u = (uv_raw.x - (128.0 / 255.0)) * (255.0 / 224.0);
    let v = (uv_raw.y - (128.0 / 255.0)) * (255.0 / 224.0);

    let r = clamp(y + 1.5748 * v, 0.0, 1.0);
    let g = clamp(y - 0.187324 * u - 0.468124 * v, 0.0, 1.0);
    let b = clamp(y + 1.8556 * u, 0.0, 1.0);

    let rgb = clamp(vec3<f32>(r, g, b) * in.color_mul.rgb + in.color_add.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let a = clamp(in.color_mul.a, 0.0, 1.0);
    return vec4<f32>(rgb, a);
}
