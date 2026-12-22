//! What every Halo CE shader pass is made of: a request for the kit's files,
//! the depth, blend and channels a draw has, its textures, and the default
//! lights.

use crate::rasterizer::Filter;
use crate::render_methods::render_method_submit_dx9::{Dx9DrawTexture, Dx9TextureSource};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::{Halo1Vertex, PassRequest};
use blam_sim::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render_methods::render_method_forms::{BitmapUse, ExternTexture};
use blam_sim::render_methods::render_state_dx9::{Dx9Address, Dx9Compare, Dx9Cull, Dx9Depth};

/// The rows a vertex stage works its coordinates out with. In one of our own
/// stages each means what the stage says; for a kit file they are its
/// registers from c10 on.
pub(super) type Rows = [[f32; 4]; DX9_TEXTURE_ROWS];

// `default_object_lighting`: what the game falls back on with no level.
const AMBIENT: [f32; 3] = [0.2, 0.2, 0.2];
/// The first light's way: a pass's `light_direct`.
pub(super) const FIRST_LIGHT_DIRECTION: [f32; 3] = [-0.577, -0.577, -0.577];
const FIRST_LIGHT_COLOR: [f32; 3] = [1.0, 1.0, 1.0];
const SECOND_LIGHT_DIRECTION: [f32; 3] = [0.0, 0.0, 1.0];
const SECOND_LIGHT_COLOR: [f32; 3] = [0.4, 0.4, 0.5];

/// `AlphaTest_Greater7F`: between 0x7F and 0x80.
pub(super) const ALPHA_REFERENCE: f32 = 0.5;

/// What the game hands a shader that takes its reference as a constant:
/// 127 / 255 and a little.
pub(super) const HANDED_ALPHA_REFERENCE: f32 = 127.0 / 255.0 + 0.001;

/// How a transparent shader's `unfiltered` map is read: made smaller it takes
/// the nearest texel of the nearest level, enlarged it is filtered (0x7B1800,
/// 0x7B22D0, 0x7B2F90).
pub(super) const UNFILTERED: Filter = Filter::PointMinified;

pub(super) const RGB: [bool; 4] = [true, true, true, false];
pub(super) const ALPHA: [bool; 4] = [false, false, false, true];
pub(super) const NO_COLOR: [bool; 4] = [false; 4];

/// The depth a solid surface draws with.
pub(super) const SOLID: Dx9Depth = Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: true };
/// A surface that is seen through.
pub(super) const SEEN_THROUGH: Dx9Depth = Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: false };
/// A further draw of a surface whose depth is down.
pub(super) const AGAIN: Dx9Depth = Dx9Depth { compare: Some(Dx9Compare::Equal), write: false };

/// The kit's pixel shader `function` of `file` behind `vertex`.
/// `alpha_reference` is the alpha a pixel needs to be drawn, 0 for a shader
/// that tests none.
pub(super) fn request(vertex: Halo1Vertex, file: &str, function: &str, alpha_reference: f32) -> PassRequest {
    PassRequest::Halo1 {
        vertex,
        file: file.to_owned(),
        entry: function.to_owned(),
        alpha_reference: (alpha_reference > 0.0).then(|| alpha_reference.to_bits()),
    }
}

/// A vertex shader of the kit by its file.
pub(super) fn kit_vertex(file: &str) -> Halo1Vertex {
    Halo1Vertex::Kit(file.to_owned())
}

pub(super) fn blend(source: Dx9BlendFactor, destination: Dx9BlendFactor) -> Option<Dx9Blend> {
    Some(Dx9Blend { equation: Dx9BlendEquation::Add, source, destination, constant: [0; 4] })
}

pub(super) fn cull(two_sided: bool) -> Dx9Cull {
    if two_sided { Dx9Cull::None } else { Dx9Cull::Back }
}

/// 1 for a flag that is set, as the shaders take them.
pub(super) fn truth(on: bool) -> f32 {
    f32::from(u8::from(on))
}

/// Image `image` of a shader's map, trilinear.
pub(super) fn map(slot: u32, kind: TextureKind, bitmap: &BitmapUse, image: u32) -> Dx9DrawTexture {
    Dx9DrawTexture::of(slot, kind, Dx9TextureSource::Bitmap { bitmap: bitmap.clone(), image })
}

/// A picture the engine makes, trilinear.
pub(super) fn engine_map(slot: u32, which: ExternTexture) -> Dx9DrawTexture {
    Dx9DrawTexture::bitmap(slot, TextureKind::D2, BitmapUse::Extern(which))
}

/// `texture` repeating on every axis, whatever its bitmap says.
pub(super) fn wrapped(texture: Dx9DrawTexture) -> Dx9DrawTexture {
    Dx9DrawTexture { address: Some([Dx9Address::Wrap; 3]), ..texture }
}

/// `texture` clamped on every axis.
pub(super) fn clamped(texture: Dx9DrawTexture) -> Dx9DrawTexture {
    Dx9DrawTexture { address: Some([Dx9Address::Clamp; 3]), ..texture }
}

/// A picture the engine makes that has one level, clamped.
fn sheet(slot: u32, which: ExternTexture) -> Dx9DrawTexture {
    Dx9DrawTexture { filter: Filter::Bilinear, ..clamped(engine_map(slot, which)) }
}

/// The surface's lightmap page.
pub(super) fn lightmap_page(slot: u32) -> Dx9DrawTexture {
    sheet(slot, ExternTexture::LightmapIntensity)
}

/// The cube that turns a vector into a unit one.
pub(super) fn normalization(slot: u32) -> Dx9DrawTexture {
    Dx9DrawTexture::of(slot, TextureKind::Cube, Dx9TextureSource::Normalization)
}

/// The mirror view's picture, in the slot every mirror shader has it.
pub(super) fn mirror_picture() -> Dx9DrawTexture {
    sheet(3, ExternTexture::WaterReflection)
}

/// Whether a shader names this map, loaded or not.
pub(super) fn named(map: &BitmapUse) -> bool {
    match map {
        BitmapUse::Tag(_) | BitmapUse::Missing(_) | BitmapUse::Extern(_) => true,
        BitmapUse::Empty(_) => false,
    }
}

/// Whether there is a bump map to bend a reflection by. What stands in for
/// one that did not load holds no normals.
pub(super) fn bends(bump: &BitmapUse) -> bool {
    match bump {
        BitmapUse::Tag(_) | BitmapUse::Extern(_) => true,
        BitmapUse::Missing(_) | BitmapUse::Empty(_) => false,
    }
}

/// Writes the default lights to the rows the lit stages read, 4 to 7. An
/// object's own light takes their place.
pub(super) fn put_default_lights(rows: &mut Rows) {
    let vector = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
    rows[4] = vector(AMBIENT);
    rows[5] = vector(FIRST_LIGHT_COLOR);
    rows[6] = vector(SECOND_LIGHT_DIRECTION);
    rows[7] = vector(SECOND_LIGHT_COLOR);
}
