//! Halo CE's shaders as draw passes: for each of a surface's draws the kit's
//! shader files, their constants and textures, and the state it draws with, in
//! the game's order.
//!
//! `halo1_passes` is the only way in. It works on a loaded shader
//! ([`Halo1Shader`]) alone: it reads no tag and no file and translates
//! nothing, so a pass is data until
//! [`Dx9Material`](crate::render_methods::dx9_material::Dx9Material) asks for
//! its program. What a draw adds (the view, the fog, the light on an object)
//! is that material's too.

mod base;
mod camo;
mod environment;
mod fog_screen;
mod glass;
mod model;
mod shadow;
mod special;
mod transparent;

use crate::render_methods::dx9_material::Dx9Place;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use blam_shade::shader_library::PassRequest;
use blam_sim::render_methods::halo1_shader::Halo1Shader;
use blam_sim::render_methods::render_state_dx9::{Dx9Compare, Dx9Depth};

/// A wall's light: the lightmap, the bump map and the self-illumination.
pub(crate) const LIGHTMAP: EntryName = EntryName("ce structure lightmap");
/// A wall's color maps, multiplied over its light.
pub(crate) const DIFFUSE: EntryName = EntryName("ce structure diffuse");
/// The mirror's picture on a wall.
pub(crate) const MIRROR: EntryName = EntryName("ce structure mirror");
/// The lightmap's brightness in the frame's alpha, for the reflections.
pub(crate) const REFLECTION_MASK: EntryName = EntryName("ce structure reflection mask");
/// A wall's cube map.
pub(crate) const REFLECTION: EntryName = EntryName("ce structure reflection");
/// The fog over a wall.
pub(crate) const FOG: EntryName = EntryName("ce structure fog");
pub(crate) const FOG_SCREEN_DEPTH: EntryName = EntryName("ce fog screen depth");
pub(crate) const FOG_SCREEN_COVERAGE: EntryName = EntryName("ce fog screen coverage");
/// Glass of the `dynamic mirror` type, in a frame that has a mirror's picture.
pub(crate) const MIRROR_GLASS: EntryName = EntryName("ce mirror glass");
/// A level's transparent surfaces that draw as they are submitted, unsorted:
/// decals, and water with `draw before fog`.
pub(crate) const IMMEDIATE: EntryName = EntryName("ce structure immediate");
/// Water, and what is flagged `draw before water`.
pub(crate) const TRANSPARENT_WATER: EntryName = EntryName("ce transparent water");
/// An object's solid parts.
pub(crate) const OPAQUE: EntryName = EntryName("ce opaque");
/// An object's decal parts, solid or transparent: drawn with it, unsorted.
pub(crate) const DECAL: EntryName = EntryName("ce decal");
/// What is sorted by distance, and all of a sky.
pub(crate) const TRANSPARENT: EntryName = EntryName("ce transparent");
/// The depth of an object's transparent parts, for one with `transparent
/// self-occlusion`: drawn for all of them before the first (0x753E10).
pub(crate) const SELF_OCCLUSION: EntryName = EntryName("ce self-occlusion");
/// The depth of a camouflaged object's `shader_model` parts.
pub(crate) const CAMOUFLAGE_DEPTH: EntryName = EntryName("ce camouflage depth");
/// The camouflage itself.
pub(crate) const CAMOUFLAGE: EntryName = EntryName("ce camouflage");

/// What `shader` draws at `place`, in the order the game draws it.
/// `permutation` is the image of each bitmap to take, before it is wrapped by
/// how many the bitmap has: the material's own on a level, the object's
/// elsewhere (0x4C2240). An empty list draws nothing, which is what a
/// `shader_model` on a level and a glass with no map come to.
pub(crate) fn halo1_passes(shader: &Halo1Shader, permutation: i16, place: Dx9Place) -> Vec<Dx9DrawPass> {
    let image = u32::try_from(permutation).unwrap_or(0);
    let mut passes = match shader {
        Halo1Shader::Environment(shader) => match place {
            Dx9Place::Structure => environment::structure_passes(shader, image),
            Dx9Place::Object | Dx9Place::Sky | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => {
                model::environment_passes(shader, image)
            }
        },
        Halo1Shader::Model(shader) => match place {
            Dx9Place::Structure => Vec::new(),
            Dx9Place::Object | Dx9Place::Sky | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => {
                model::shader_model_passes(shader, image)
            }
        },
        Halo1Shader::TransparentGeneric(_)
        | Halo1Shader::TransparentChicago(_)
        | Halo1Shader::TransparentChicagoExtended(_)
        | Halo1Shader::Water(_)
        | Halo1Shader::Glass(_)
        | Halo1Shader::Meter(_)
        | Halo1Shader::Plasma(_) => transparent::transparent_passes(shader, image, place),
    };
    match place {
        Dx9Place::Structure | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => {}
        Dx9Place::Object => {
            passes.extend(camo::camouflage_passes(shader, image));
            passes.extend(shadow::shadow_pass(shader, image));
        }
        Dx9Place::Sky => passes.iter_mut().for_each(draw_in_sky),
    }
    if !passes.is_empty() {
        passes.extend(fog_screen::passes(shader, image, place).into_iter().flatten());
    }
    if matches!(place, Dx9Place::Structure | Dx9Place::Object | Dx9Place::Sky) {
        let skinned = matches!(place, Dx9Place::Object | Dx9Place::Sky);
        for pass in &mut passes {
            if let PassRequest::Halo1 { vertex, .. } = &mut pass.request {
                *vertex = vertex.for_mesh(skinned);
            }
        }
    }
    passes
}

/// A sky model is behind everything: no pass of it is tested or lays depth,
/// and its parts draw in one stage, in their own order.
fn draw_in_sky(pass: &mut Dx9DrawPass) {
    pass.entry = TRANSPARENT;
    pass.depth = Dx9Depth { compare: Some(Dx9Compare::Always), write: false };
}
