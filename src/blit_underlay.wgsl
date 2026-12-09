// Draws the retained zoom-transition underlay texture mapped from the live
// camera back into the underlay camera's pixel coordinates with linear
// filtering. Both textures hold premultiplied linear Display P3.

struct UnderlayParams {
    // x = inv_scale, y = inv_tx_px, z = inv_ty_px, w = unused
    transform: vec4<f32>,
}

@group(0) @binding(0) var underlay_tex: texture_2d<f32>;
@group(0) @binding(1) var underlay_sampler: sampler;
@group(0) @binding(2) var<uniform> params: UnderlayParams;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let src_px = position.xy * params.transform.x + params.transform.yz;
    let dims = vec2<f32>(textureDimensions(underlay_tex));
    let uv = src_px / dims;
    if uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 {
        discard;
    }
    return textureSampleLevel(underlay_tex, underlay_sampler, uv, 0.0);
}
