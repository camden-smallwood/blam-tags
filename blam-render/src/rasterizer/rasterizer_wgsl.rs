//! WGSL that our hand-written stages share, and the bytes of their blocks.
//!
//! Every such stage begins with [`blam_shade::engine_constants::DRAW_WGSL`]:
//! `view: DrawView` (group 3, binding 0), `instances: array<InstanceRow>`
//! (group 0, binding 0) and `world_position(row, p)`. The texts here follow
//! it, then the stage's own text. A stage's own block stands in group 3, at
//! binding 1 (its material's values) or 3 (the values of one draw).
//!
//! Depth is reversed everywhere: 1 at the near plane, 0 at the far plane and
//! where nothing drew. Targets keep the bottom row of the picture first,
//! because every vertex stage of the world ends in [`TO_CLIP_WGSL`].

use blam_sim::render::render_view::Mat4;

/// `to_clip(c)`: the last step of every hand-written vertex stage that draws
/// in the world. It turns y, as the translated stages do.
pub const TO_CLIP_WGSL: &str = r"
fn to_clip(c: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(c.x, -c.y, c.z, c.w);
}
";

/// `world_at(inverse_view_projection, frag, depth)`: the place in the world of
/// the pixel at `frag` (`@builtin(position).xy`) with the depth the scene
/// holds there. The matrix stands in the stage's own block; it is the inverse
/// of `view.view_projection`, worked out once per view. The size of the target
/// is `view.params.yz`. Rows run with clip y here, since [`TO_CLIP_WGSL`]
/// turned it.
pub const WORLD_AT_WGSL: &str = r"
fn world_at(inverse_view_projection: mat4x4<f32>, frag: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(frag.x / view.params.y * 2.0 - 1.0, frag.y / view.params.z * 2.0 - 1.0);
    let h = inverse_view_projection * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / h.w;
}
";

/// `bilinear(t, uv)`: a bilinear, clamped read of mip 0 of a texture whose
/// format cannot be filtered.
pub const BILINEAR_WGSL: &str = r"
fn bilinear(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(t));
    let p = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let lo = vec2<i32>(base);
    let last = size - vec2<i32>(1);
    let a = textureLoad(t, clamp(lo, vec2<i32>(0), last), 0);
    let b = textureLoad(t, clamp(lo + vec2<i32>(1, 0), vec2<i32>(0), last), 0);
    let c = textureLoad(t, clamp(lo + vec2<i32>(0, 1), vec2<i32>(0), last), 0);
    let d = textureLoad(t, clamp(lo + vec2<i32>(1, 1), vec2<i32>(0), last), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
";

/// `vs_screen`: one triangle over the whole target, drawn as three vertices
/// without a buffer. `uv` is 0 at the target's row 0, so a stage that reads
/// one target and writes another copies row for row. Only the last picture,
/// which leaves for the screen, has to turn its rows: `1 - uv.y`.
pub const SCREEN_TRIANGLE_WGSL: &str = r"
struct ScreenOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_screen(@builtin(vertex_index) v: u32) -> ScreenOut {
    let x = f32((v << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(v & 2u) * 2.0 - 1.0;
    var out: ScreenOut;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}
";

/// `values` as a uniform block: little endian, filled up with zeros to a
/// multiple of 16 bytes, which is the size WGSL gives a block of `vec4`s.
pub fn block(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((values.len() * 4).next_multiple_of(16));
    bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    bytes.resize(bytes.len().next_multiple_of(16), 0);
    bytes
}

/// The 16 values of `m` in the order a WGSL `mat4x4<f32>` holds them.
pub fn mat4_floats(m: &Mat4) -> impl Iterator<Item = f32> + '_ {
    m.iter().flatten().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::engine_constants::DRAW_WGSL;

    /// The texts only meet a compiler when a stage is made. Together with the
    /// shared header they must be one valid module.
    #[test]
    fn the_shared_texts_are_one_module() {
        let source = format!(
            "{DRAW_WGSL}{TO_CLIP_WGSL}{WORLD_AT_WGSL}{BILINEAR_WGSL}{SCREEN_TRIANGLE_WGSL}\n\
             @group(1) @binding(0) var picture: texture_2d<f32>;\n\
             @group(3) @binding(3) var<uniform> own: mat4x4<f32>;\n\
             @vertex fn vs_own(@location(0) p: vec3<f32>, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
                 return to_clip(view.view_projection * vec4<f32>(world_position(instances[i], p), 1.0));\n\
             }}\n\
             @fragment fn fs_own(s: ScreenOut) -> @location(0) vec4<f32> {{\n\
                 return bilinear(picture, s.uv) + vec4<f32>(world_at(own, s.position.xy, 0.5), 0.0);\n\
             }}\n"
        );
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn a_block_ends_on_16_bytes() {
        assert!(block(&[]).is_empty());
        assert_eq!(block(&[1.0]).len(), 16);
        assert_eq!(block(&[1.0; 4]).len(), 16);
        let five = block(&[0.0, 0.0, 0.0, 0.0, 2.0]);
        assert_eq!(five.len(), 32);
        assert_eq!(five[16..20], 2.0f32.to_le_bytes());
        assert!(five[20..].iter().all(|&b| b == 0));
    }
}
