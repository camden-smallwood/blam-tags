//! Halo 2's object frame on the wgpu renderer (H2-B): the GL preview's dx9
//! drawing of an object (`dx9::pipeline::draw_dx9_passes` with Halo 2's
//! hooks) as a [`FrameDesc`], and the object preview's model built into a
//! [`Scene`] of [`H2PassMaterial`]s, so the GL preview is its pixel oracle
//! (as B-5's Halo 3 and R-B's Reach object frames).
//!
//! The stages, in `draw_dx9_passes`' order, all on the scene's depth:
//!
//! 1. **clear**: the LDR target to the background (alpha 1, `begin_scene`)
//!    and depth.
//! 2. **frame copy** (`copy_dx9_frame`, `sub_6BD480`): what lies behind the
//!    model, before any of it draws, into [`FRAME_COPY_TARGET`].
//! 3. **texaccum**, **light albedo** (`fill_dx9_texaccum`): into
//!    [`TEXACCUM_TARGET`], cleared to opaque black, its colour only.
//! 4. the lightmap layer (`Lightmap` with the default lights, else the
//!    object path's `ObjectLightmap`), PRT when on; without the default
//!    lights and with Self Shadow, the self shadow (below); environment,
//!    self-illumination, overlay; with the default lights each light's
//!    diffuse and specular (light 0 outside the self shadow when it is on);
//!    then the object's own sphere lights (`render_lights`, the GL preview's
//!    `draw_h2_point_lights`), each light's diffuse layer then its
//!    specular, as many times as `overbrighten` says; then its gel lights
//!    (`draw_h2_gel_lights`); then the hologram layer.
//! 5. **transparent**: far to near by the GL preview's sort points
//!    (`draw_order`).
//! 6. **shields** (MCC Sapien `0x81D150`'s shield shaders, the GL preview's
//!    `H2Game::shields`): the model's `shield damaged shader` while
//!    `current_shield_damage` is above nothing, then its `overshield shader`
//!    while `object_overshield_amount` is, each over every material of the
//!    object (`share_object_layers`), far to near as the transparents.
//! 6. **sprites** (SW-SP, `draw_dx9_sprites` with `H2Game`'s hooks, before
//!    the bloom): the object's light volumes, liquids, contrails and lens
//!    flares, in that order, the depth read for the flares' occlusion
//!    ([`object_sprites`](crate::render::render_transparents_halo2)).
//! 7. **bloom** (`draw_h2_bloom`, with Bloom on and the kit's DXBC library):
//!    alpha cleared to 0, the bloom layer (`selfibloomination`) and, while
//!    its control is up, the hologram bloom layer, far to near; then the
//!    game's bloom chain ([`object_screen`](crate::render::screen_postprocess_halo2)).
//!
//! With Active Camo on and some material ready for it (`dx9_camo_on`), the
//! camo layer (render layer 13, `ActiveCamo`, reading the frame copy)
//! replaces steps 3 and 4: the frame copies what is behind the model, draws
//! the camo passes, then the transparents and shields, every pass the camo
//! hides (`hidden_by_camo`) left out; a material then replaces the slots
//! when its transparent or camo passes are ready.
//!
//! **Self shadow** (SW-H2b, `draw_dx9_shadow` with `ShadowStyle::dx9`): the
//! casters' depth from the light (`ShadowCaster`, the GL preview's
//! orthographic box around the model, `shadow_matrix`) into
//! [`SHADOW_MAP_TARGET`] (2048², cleared far); then the model in view marks
//! the stencil where the map says the light cannot reach (`ShadowMask`,
//! stencil replace 1); then, without the default lights, the lightmap and
//! PRT layers again under `SHADOWED_LIGHT` where the stencil is 1; with
//! them, light 0's passes only where it is 0.
//!
//! **Gel lights** (SW-H2b, `draw_h2_gel_lights`), up to [`MAX_GEL_LIGHTS`]:
//! each lit one (shown, on: `H2GelLight::lit`, `overbrighten`) draws, when
//! its light has a specular colour, the gel mask (its gel's blue into the
//! picture's alpha) then its `LightFrustum` layer, else its `LightGel`
//! layer, as many times as `overbrighten` says, under its light and its
//! frustum's rows (`u_gel_rows`), its gel on the `Gel` unit; after any
//! masked light the picture's alpha is filled with 1 again.
//!
//! PRT draws through the GL preview's own PRT stages with the model's
//! cluster stream bound beside the vertex
//! ([`h2_prt_stream`](crate::render_methods::render_method_submit_halo2::h2_prt_stream)); every pass of a
//! scene with the stream names that layout.
//!
//! The scene's own lights, shields and bloom change with the frame:
//! [`H2ObjectScene::bake`] moves each light's materials to where it shines
//! this frame and gives the bloom its values; [`H2ObjectScene::frame_desc_sized`]
//! draws the lights that are on, the shields whose values are above nothing
//! and the bloom. Active Camo, Default Lights, PRT, Self Shadow, Bloom and
//! Render Backfaces change the parts, so a frame that changes them needs
//! another build.
//!
//! Every part is one (batch, layer, pass) with that pass's material, in the
//! GL preview's order: batches as the frame lists them, a batch's passes in
//! turn. Each stage draws back to front over parts that tie (one point for
//! every opaque part), so ties keep that order; transparent parts sort from
//! their batch's posed point, ties in submission order, as `draw_order`'s
//! stable sort.
//!
//! What draws follows `dx9_replaces_slots_when`: a material draws its layers
//! when its passes replace the preview's slots (a transparent pass, a
//! lightmap or PRT layer whose passes all build, or with no lightmap passes
//! an overlay, or a self-illumination with no base map); a layer draws only
//! when all its passes build (`dx9_material_ready`).
//!
//! **Particle systems** (SW-H2CE, `draw_dx9_particles`, first in the
//! sprite pass): the shown, non-distortion systems as one particle set at
//! the identity (the shared effects layer, `next::effects`), stepped at each
//! bake, drawn by the particle stage after the shields and before the
//! sprites. **Antennas** (`draw_antennas`) are among the sprites, after the
//! contrails and before the flares ([`object_sprites`](crate::render::render_transparents_halo2)).
//!
//! **The slots' own draw** (F3-H2CE, `Dx9Pipeline::shade` →
//! `draw_slot_batches`): a visible batch whose material's passes do not
//! replace the slots draws first, after the clear and before the frame copy,
//! through the shared program (SW-2's plain look, `stages::plain_object`,
//! its `SHADED` entry on a plain scene of those batches alone, merged in).
//!
//! Not ported (each noted where it applies): sphere lights past
//! [`MAX_POINT_LIGHTS`] and gel lights past [`MAX_GEL_LIGHTS`], and
//! decorators.

use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use crate::objects::cloth::ClothPatch;
use crate::rasterizer::rasterizer_vertex_definitions::SKINNED_STRIDE;
use crate::render_methods::render_method_submit_halo2::FRAME_COPY_TARGET;
use crate::render_methods::render_method_submit_halo2::H2_TARGET_FORMAT;
use crate::render_methods::render_method_submit_halo2::H2PassMaterial;
use crate::render_methods::render_method_submit_halo2::SHADOW_MAP_FORMAT;
use crate::render_methods::render_method_submit_halo2::SHADOW_MAP_SIDE;
use crate::render_methods::render_method_submit_halo2::SHADOW_MAP_TARGET;
use crate::render_methods::render_method_submit_halo2::TEXACCUM_TARGET;
use crate::render_methods::render_method_submit_halo2::h2_prt_stream;
use crate::rasterizer::rasterizer_vertex_definitions::skinned_vertex_bytes;
use crate::render_methods::render_method_submit_halo2::object_pass_stages;
use crate::render_methods::render_method_submit_halo2::stencil_equal;
use crate::render_methods::render_method_submit_halo2::stencil_mark;
use crate::render::screen_postprocess_halo2::ALPHA_CLEAR;
use crate::render::screen_postprocess_halo2::ALPHA_FILL;
use crate::render::screen_postprocess_halo2::H2AlphaFill;
use crate::render::screen_postprocess_halo2::H2ObjectBloom;
use crate::render::screen_postprocess_halo2::bloom_chain_stages;
use crate::render::screen_postprocess_halo2::bloom_targets;
use crate::render::screen_postprocess_halo2::kit_library;
use crate::render::screen_postprocess_halo2::screen_pass;
use crate::render::render_transparents_halo2::H2SpriteSlots;
use crate::render::render_transparents_halo2::add_h2_sprite_slots;
use crate::render::render_transparents_halo2::h2_sprite_stage;
use crate::render::render_transparents_halo2::has_object_sprites;
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::render::screen_postprocess_halo2::screen_quad;
use blam_sim::camera::orbiting_camera::eye_position;
use blam_sim::models::model_features::paths;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::models::render_models::VertexStreamKind;
use blam_sim::render::render_transparents_dx9::sort_points;
use blam_sim::render::render_lights_dx9::DEFAULT_LIGHTS;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_lights_dx9::Dx9Light;
use blam_sim::render::render_lights_dx9::SHADOWED_LIGHT;
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use crate::render::lighting_interface::gen3_lighting_constants;
use blam_sim::objects::lights_halo2::has_specular;
use blam_sim::objects::lights_halo2::overbrighten;
use blam_sim::models::render_models::has_vertex_stream;
use blam_sim::render_methods::material_resolve::slots::TextureSlot;
use blam_sim::render::render_view::View;
use crate::effects::effects::EffectsLayer;
use crate::effects::effects::particle_stage;
use crate::effects::particle_system::ParticleSet;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_states::StencilKey;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render::render_mesh::StreamDesc;
use crate::render::render_mesh::layout_id_with;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_instance::PickId;
use crate::render::render_scene::{ObjectSortPose, Scene};
use crate::render::render_mesh::SortPoint;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_plain_object::PLAIN_MODEL;
use crate::render::render_plain_object::PlainObjectScene;
use crate::render::render_plain_object::SHADED;
use crate::render::render_plain_object::plain_object_scene;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use blam_tags::tag_file_backends::TagSource;

/// The gate's objects: what the GL preview's Halo 2 snapshot shoots, and the
/// warthog.
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
pub const GATE_OBJECTS: [(&str, &str); 2] =
    [("objects\\characters\\masterchief\\masterchief", "biped"), ("objects\\vehicles\\warthog\\warthog", "vehicle")];

/// Each drawn layer's entry.
const LAYER_ENTRIES: [(Dx9Layer, &str); 10] = [
    (Dx9Layer::Texaccum, "h2 texaccum"),
    (Dx9Layer::LightAlbedo, "h2 light albedo"),
    (Dx9Layer::Lightmap, "h2 lightmap"),
    (Dx9Layer::ObjectLightmap, "h2 object lightmap"),
    (Dx9Layer::Prt, "h2 prt"),
    (Dx9Layer::Environment, "h2 environment"),
    (Dx9Layer::SelfIllumination, "h2 self-illumination"),
    (Dx9Layer::Overlay, "h2 overlay"),
    (Dx9Layer::Hologram, "h2 hologram"),
    (Dx9Layer::Transparent, "h2 transparent"),
];

/// Each default light's diffuse and specular entries.
const LIGHT_ENTRIES: [[&str; 2]; DEFAULT_LIGHTS.len()] = [["h2 light 0 diffuse", "h2 light 0 specular"], ["h2 light 1 diffuse", "h2 light 1 specular"]];

/// The entry `layer` draws for (with default light `light` for the light
/// layers); `None` for a layer this frame does not draw.
pub fn layer_entry(layer: Dx9Layer, light: Option<usize>) -> Option<EntryName> {
    match (layer, light) {
        (Dx9Layer::LightDiffuse, Some(light)) => LIGHT_ENTRIES.get(light).map(|names| EntryName(names[0])),
        (Dx9Layer::LightSpecular, Some(light)) => LIGHT_ENTRIES.get(light).map(|names| EntryName(names[1])),
        (_, Some(_)) => None,
        (layer, None) => LAYER_ENTRIES.iter().find(|(known, _)| *known == layer).map(|(_, name)| EntryName(name)),
    }
}

/// The camo layer's entry (render layer 13, `ActiveCamo`).
pub const ACTIVE_CAMO: EntryName = EntryName("h2 active camo");

/// The self shadow's caster (`ShadowCaster`, into the map).
pub const SHADOW_CASTER: EntryName = EntryName("h2 shadow caster");
/// The self shadow's stencil marking (`ShadowMask`).
pub const SHADOW_MASK: EntryName = EntryName("h2 shadow mask");
/// The lightmap layer again under `SHADOWED_LIGHT`, where the stencil is 1.
pub const LIGHTMAP_SHADOWED: EntryName = EntryName("h2 lightmap shadowed");
/// The PRT layer again under `SHADOWED_LIGHT`, where the stencil is 1.
pub const PRT_SHADOWED: EntryName = EntryName("h2 prt shadowed");

/// The bloom layer (`selfibloomination`, template layer `bloom`).
pub const BLOOM_LAYER: EntryName = EntryName("h2 bloom layer");
/// The hologram bloom layer, while the hologram's control is up.
pub const HOLOGRAM_BLOOM: EntryName = EntryName("h2 hologram bloom");

/// The shield layers, in the order `H2Game::shields` draws them: each
/// layer, its entry, and the function whose value above nothing turns it
/// on (MCC Sapien `0x81D54E`, `0x81D5B3`; `object_overshield_amount` is the
/// vitality past 1).
pub const SHIELD_LAYERS: [(Dx9Layer, EntryName, &str); 2] = [
    (Dx9Layer::ShieldDamaged, EntryName("h2 shield damaged"), "current_shield_damage"),
    (Dx9Layer::Overshield, EntryName("h2 overshield"), blam_sim::objects::damage_reach::OVERSHIELD),
];

/// The object's own sphere lights the frame draws, at most: each has its
/// own two entries (its passes take its place and colour). Past these a
/// light is left out, and noted.
pub const MAX_POINT_LIGHTS: usize = 8;

/// Each object sphere light's diffuse and specular entries.
const POINT_LIGHT_ENTRIES: [[&str; 2]; MAX_POINT_LIGHTS] = [
    ["h2 point light 0 diffuse", "h2 point light 0 specular"],
    ["h2 point light 1 diffuse", "h2 point light 1 specular"],
    ["h2 point light 2 diffuse", "h2 point light 2 specular"],
    ["h2 point light 3 diffuse", "h2 point light 3 specular"],
    ["h2 point light 4 diffuse", "h2 point light 4 specular"],
    ["h2 point light 5 diffuse", "h2 point light 5 specular"],
    ["h2 point light 6 diffuse", "h2 point light 6 specular"],
    ["h2 point light 7 diffuse", "h2 point light 7 specular"],
];

/// Object sphere light `slot`'s diffuse (or `specular`) entry.
pub fn point_light_entry(slot: usize, specular: bool) -> Option<EntryName> {
    POINT_LIGHT_ENTRIES.get(slot).map(|names| EntryName(names[usize::from(specular)]))
}

/// The object's own gel lights the frame draws, at most (SW-H2b): each has
/// its own three entries. Past these a light is left out, and noted.
pub const MAX_GEL_LIGHTS: usize = 4;

/// What one gel light draws: its mask, its `LightGel` layer (no specular)
/// and its `LightFrustum` layer (with).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GelRole {
    Mask,
    Gel,
    Frustum,
}

impl GelRole {
    const ALL: [Self; 3] = [Self::Mask, Self::Gel, Self::Frustum];

    fn layer(self) -> Dx9Layer {
        match self {
            Self::Mask => Dx9Layer::GelMask,
            Self::Gel => Dx9Layer::LightGel,
            Self::Frustum => Dx9Layer::LightFrustum,
        }
    }
}

/// Each gel light's mask, gel and frustum entries.
const GEL_LIGHT_ENTRIES: [[&str; 3]; MAX_GEL_LIGHTS] = [
    ["h2 gel light 0 mask", "h2 gel light 0 gel", "h2 gel light 0 frustum"],
    ["h2 gel light 1 mask", "h2 gel light 1 gel", "h2 gel light 1 frustum"],
    ["h2 gel light 2 mask", "h2 gel light 2 gel", "h2 gel light 2 frustum"],
    ["h2 gel light 3 mask", "h2 gel light 3 gel", "h2 gel light 3 frustum"],
];

/// Gel light `slot`'s entry for `role`.
pub fn gel_light_entry(slot: usize, role: GelRole) -> Option<EntryName> {
    GEL_LIGHT_ENTRIES.get(slot).map(|names| EntryName(names[role as usize]))
}

/// One gel light on this frame (SW-H2b).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H2GelOn {
    pub slot: usize,
    /// How many times its layer draws (`overbrighten`).
    pub draws: usize,
    /// Its light has a specular colour (`has_specular`): the mask, then
    /// the frustum layer; else the gel layer.
    pub specular: bool,
}

/// The screen quad's place, for the full-screen stages: its instance, and
/// the view its stages draw from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2ScreenOn {
    pub instance: u32,
    pub view: View,
}

/// The bloom on this frame (SW-H2b).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H2BloomOn {
    /// The picture's size: the bloom targets' sizes follow it.
    pub size: [u32; 2],
    /// The hologram bloom layer draws (its control is up).
    pub hologram: bool,
}

/// What one frame draws beside its layers: what changes from frame to
/// frame without another build of the scene.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H2FrameFeatures {
    /// Active Camo on and some material ready for it: the camo layer
    /// replaces the texaccum and lit layers (`dx9_camo_on`).
    pub camouflaged: bool,
    /// Each of [`SHIELD_LAYERS`] whose value is above nothing.
    pub shields: [bool; 2],
    /// Each object sphere light on this frame: its slot, and how many times
    /// its passes draw (`overbrighten`).
    pub point_lights: Vec<(usize, usize)>,
    /// Each gel light on this frame.
    pub gel_lights: Vec<H2GelOn>,
    /// The screen quad, where the scene has one: the alpha fills and the
    /// bloom chain draw on it (none, they are left out).
    pub screen: Option<H2ScreenOn>,
    /// The bloom, when on.
    pub bloom: Option<H2BloomOn>,
    /// The sprites' stage draws (the scene has their slots, SW-SP).
    pub sprites: bool,
    /// The particle stage draws (the scene has particle parts, SW-H2CE).
    pub particles: bool,
    /// The slots' own draw comes first (the scene has batches whose passes
    /// do not replace the slots, F3-H2CE).
    pub slots: bool,
}

/// What the frame draws beyond its fixed layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H2FrameOptions {
    /// The preview's Default Lights: the fallback lightmap layer and the two
    /// default lights' passes.
    pub default_lights: bool,
    /// PRT on, and the model has its stream.
    pub prt: bool,
    /// Self Shadow on (SW-H2b): the shadow map, the stencil marking, then
    /// the shadowed lightmap and PRT layers (no default lights) or light 0
    /// outside the shadow (default lights).
    pub self_shadow: bool,
}

impl H2FrameOptions {
    pub fn of(frame: &ModelGpuFrame) -> Self {
        Self { default_lights: frame.default_lights, prt: frame.prt && has_vertex_stream(&frame.preview, VertexStreamKind::Dx9Prt), self_shadow: frame.self_shadow }
    }
}

/// The layers drawn, in `draw_dx9_passes`' order, each with its default
/// light where it is a light's.
pub fn h2_object_layers(options: H2FrameOptions) -> Vec<(Dx9Layer, Option<usize>)> {
    let lightmap = if options.default_lights { Dx9Layer::Lightmap } else { Dx9Layer::ObjectLightmap };
    let mut layers = vec![(Dx9Layer::Texaccum, None), (Dx9Layer::LightAlbedo, None), (lightmap, None)];
    if options.prt {
        layers.push((Dx9Layer::Prt, None));
    }
    layers.extend([(Dx9Layer::Environment, None), (Dx9Layer::SelfIllumination, None), (Dx9Layer::Overlay, None)]);
    if options.default_lights {
        for light in 0..DEFAULT_LIGHTS.len() {
            layers.extend([(Dx9Layer::LightDiffuse, Some(light)), (Dx9Layer::LightSpecular, Some(light))]);
        }
    }
    layers.extend([(Dx9Layer::Hologram, None), (Dx9Layer::Transparent, None)]);
    layers
}

/// The frame's own targets: the texaccum target and the frame copy.
pub fn h2_object_targets() -> Vec<TargetDesc> {
    vec![
        TargetDesc { name: "texaccum", format: H2_TARGET_FORMAT, size: None },
        TargetDesc { name: "frame copy", format: H2_TARGET_FORMAT, size: None },
    ]
}

/// The frame's targets with the self shadow's map at place 2 (else, with
/// the bloom, a placeholder there) and the bloom's at places 3 to 7.
pub fn h2_object_targets_with(self_shadow: bool, bloom: Option<[u32; 2]>) -> Vec<TargetDesc> {
    let mut targets = h2_object_targets();
    if self_shadow {
        targets.push(TargetDesc { name: "shadow map", format: SHADOW_MAP_FORMAT, size: Some([SHADOW_MAP_SIDE; 2]) });
    } else if bloom.is_some() {
        targets.push(TargetDesc { name: "unused", format: H2_TARGET_FORMAT, size: Some([1, 1]) });
    }
    if let Some(size) = bloom {
        targets.extend(bloom_targets(size));
    }
    targets
}

/// Halo 2's object frame (see the module doc) over `background`, with no
/// camo, shield or object light.
#[cfg(test)]
pub fn h2_object_frame(background: [f32; 3], options: H2FrameOptions) -> FrameDesc {
    h2_object_frame_with(background, options, &H2FrameFeatures::default())
}

/// One drawing stage of the object frame: `entry`'s parts of `filter`,
/// back to front, into `target`.
fn object_stage(entry: EntryName, target: TargetRef, filter: PassFilter) -> StageDesc {
    StageDesc {
        name: entry.0,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![target], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::OBJECT, pass: filter },
        entry,
        order: DrawOrder::BackToFront,
        ..StageDesc::default()
    }
}

/// The transparent layer's stage, in the game's own order.
fn transparent_stage() -> StageDesc {
    let entry = layer_entry(Dx9Layer::Transparent, None).expect("the transparent layer has an entry");
    StageDesc { order: DrawOrder::Halo2Transparents, ..object_stage(entry, TargetRef::Ldr, PassFilter::Transparent) }
}

/// `draw_dx9_shadow`'s two stages: the casters into the cleared map from
/// the light, then the model in view marking the stencil with 1.
fn shadow_stages() -> [StageDesc; 2] {
    let caster = StageDesc {
        targets: TargetSet { color: Vec::new(), depth: Some(SHADOW_MAP_TARGET), inputs: Vec::new() },
        clear: Some(ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: None }),
        ..object_stage(SHADOW_CASTER, TargetRef::Ldr, PassFilter::Opaque)
    };
    let mask = StageDesc { stencil_reference: 1, ..object_stage(SHADOW_MASK, TargetRef::Ldr, PassFilter::Opaque) };
    [caster, mask]
}

/// The slots' own draw (F3-H2CE, `draw_slot_batches`): the batches whose
/// passes do not replace the slots, through the shared program (the plain
/// look's [`SHADED`] entry on their [`PLAIN_MODEL`] instance), depth tested
/// and written into the picture.
pub fn slots_stage() -> StageDesc {
    StageDesc {
        name: "h2 slots",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: PLAIN_MODEL, pass: PassFilter::All },
        entry: SHADED,
        order: DrawOrder::StateSorted,
        ..StageDesc::default()
    }
}

/// Halo 2's object frame (see the module doc) over `background`, drawing
/// what `features` turns on this frame.
pub fn h2_object_frame_with(background: [f32; 3], options: H2FrameOptions, features: &H2FrameFeatures) -> FrameDesc {
    let [r, g, b] = background.map(f64::from);
    let mut stages = vec![StageDesc {
        name: "clear",
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
        ..StageDesc::default()
    }];
    if features.slots {
        // `Dx9Pipeline::shade`: `draw_slot_batches` before
        // `draw_dx9_passes`, whose `copy_dx9_frame` keeps what they drew.
        stages.push(slots_stage());
    }
    stages.push(StageDesc { name: "frame copy", kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: FRAME_COPY_TARGET.index() }, ..StageDesc::default() });
    let mut shadowed = false;
    if features.camouflaged {
        // `draw_dx9_passes` with camo on: the camo layer alone, then the
        // transparents.
        stages.push(object_stage(ACTIVE_CAMO, TargetRef::Ldr, PassFilter::Opaque));
        stages.push(transparent_stage());
    } else {
        for (layer, light) in h2_object_layers(options) {
            if layer == Dx9Layer::Transparent {
                stages.push(transparent_stage());
                continue;
            }
            let Some(entry) = layer_entry(layer, light) else { continue };
            if layer == Dx9Layer::Environment && options.self_shadow && !options.default_lights {
                // The self shadow after the lightmap and PRT layers, then
                // both again under the shadowed light where it is marked.
                stages.extend(shadow_stages());
                stages.push(StageDesc { stencil_reference: 1, ..object_stage(LIGHTMAP_SHADOWED, TargetRef::Ldr, PassFilter::Opaque) });
                if options.prt {
                    stages.push(StageDesc { stencil_reference: 1, ..object_stage(PRT_SHADOWED, TargetRef::Ldr, PassFilter::Opaque) });
                }
                shadowed = true;
            }
            if layer == Dx9Layer::LightDiffuse && light == Some(0) && options.self_shadow && options.default_lights {
                // The shadow before the default lights; light 0's
                // materials test the stencil for 0 (the stage's reference).
                stages.extend(shadow_stages());
                shadowed = true;
            }
            if layer == Dx9Layer::Hologram {
                // `render_lights`: the object's own lights after the default
                // lights, each diffuse then specular, again per `overbrighten` draw.
                for &(slot, draws) in &features.point_lights {
                    let (Some(diffuse), Some(specular)) = (point_light_entry(slot, false), point_light_entry(slot, true)) else { continue };
                    for _ in 0..draws {
                        stages.push(object_stage(diffuse, TargetRef::Ldr, PassFilter::Opaque));
                        stages.push(object_stage(specular, TargetRef::Ldr, PassFilter::Opaque));
                    }
                }
                // `draw_h2_gel_lights`: a specular light masks first, its
                // frustum layer after; then the mask's alpha filled again.
                let mut masked = false;
                for gel in &features.gel_lights {
                    let role = if gel.specular { GelRole::Frustum } else { GelRole::Gel };
                    let (Some(mask), Some(entry)) = (gel_light_entry(gel.slot, GelRole::Mask), gel_light_entry(gel.slot, role)) else { continue };
                    if gel.specular {
                        stages.push(object_stage(mask, TargetRef::Ldr, PassFilter::Opaque));
                        masked = true;
                    }
                    for _ in 0..gel.draws {
                        stages.push(object_stage(entry, TargetRef::Ldr, PassFilter::Opaque));
                    }
                }
                if let (true, Some(screen)) = (masked, features.screen) {
                    stages.push(screen_pass("h2 gel alpha fill", ALPHA_FILL, TargetRef::Ldr, &screen.view, screen.instance));
                }
            }
            let texaccum = matches!(layer, Dx9Layer::Texaccum | Dx9Layer::LightAlbedo);
            stages.push(StageDesc {
                clear: (layer == Dx9Layer::Texaccum).then_some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: None, stencil: None }),
                ..object_stage(entry, if texaccum { TEXACCUM_TARGET } else { TargetRef::Ldr }, PassFilter::Opaque)
            });
        }
    }
    for ((_, entry, _), on) in SHIELD_LAYERS.iter().zip(features.shields) {
        if on {
            stages.push(object_stage(*entry, TargetRef::Ldr, PassFilter::Transparent));
        }
    }
    if features.particles {
        // `draw_dx9_sprites` → `draw_dx9_particles` (SW-H2CE): the particle
        // systems first, far to near within their sort layers, into the
        // picture, the depth tested and read only (no soft fade: the GL
        // gives Halo 2 no depth copy).
        stages.push(particle_stage(TargetRef::Ldr, TargetRef::Depth));
    }
    if features.sprites {
        // `Dx9Pipeline::finish`: the sprites after everything the passes
        // draw, before the bloom.
        stages.push(h2_sprite_stage());
    }
    let bloom = features.bloom.zip(features.screen);
    if let Some((bloom, screen)) = bloom {
        // `draw_h2_bloom`: alpha to 0, the bloom layers write the mask, then
        // the chain blooms the picture.
        stages.push(screen_pass("h2 bloom alpha clear", ALPHA_CLEAR, TargetRef::Ldr, &screen.view, screen.instance));
        stages.push(object_stage(BLOOM_LAYER, TargetRef::Ldr, PassFilter::Transparent));
        if bloom.hologram {
            stages.push(object_stage(HOLOGRAM_BLOOM, TargetRef::Ldr, PassFilter::Transparent));
        }
        stages.extend(bloom_chain_stages(&screen.view, screen.instance));
    }
    FrameDesc { targets: h2_object_targets_with(shadowed, bloom.map(|(bloom, _)| bloom.size)), stages, shaders: Vec::new() }
}

/// An object preview's model as a scene of Halo 2 pass materials.
pub struct H2ObjectScene {
    pub scene: Scene,
    sort_pose: Option<Arc<ObjectSortPose>>,
    /// Each scene material, with the preview material it draws a pass of
    /// (the screen quad's materials follow them in the scene).
    pub materials: Vec<(usize, Arc<H2PassMaterial>)>,
    pub options: H2FrameOptions,
    pub notes: Vec<String>,
    /// Active Camo replaced the lit layers when it was built.
    pub camouflaged: bool,
    /// Each object sphere light slot.
    pub point_lights: Vec<PointLightSlot>,
    /// Each gel light slot (SW-H2b).
    pub gel_lights: Vec<GelLightSlot>,
    /// The screen quad's instance, when the scene has one.
    pub screen: Option<u32>,
    /// The bloom chain, when Bloom is on and the kit has its shaders.
    pub bloom: Option<H2ObjectBloom>,
    /// Whether any part draws the bloom layer, and the hologram bloom layer.
    pub bloom_parts: (bool, bool),
    /// Inputs of the last successful bloom bake, or an update error.
    bloom_state: Mutex<BloomState>,
    /// When each light's function last came on (`attachments_update`), as
    /// the GL preview's slot keeps them.
    onsets: Mutex<EffectOnsets>,
    /// The sprites' slots and simulations, when the object has sprites
    /// (SW-SP).
    pub sprites: Option<H2SpriteSlots>,
    /// The object's particle systems attached to the scene (SW-H2CE), when
    /// some are shown and draw.
    pub particles: Option<EffectsLayer>,
    /// Which of the preview's particle systems the build took (not a
    /// distortion, while the frame draws sprites), in the set's order; each
    /// bake hides those on a permutation not shown ([`h2_shown_systems`]).
    particle_systems: Vec<bool>,
    /// The batches the slots draw themselves (F3-H2CE), when there are any.
    pub slots: Option<H2SlotBatches>,
    /// The object's cloth in the mesh, stepped each bake (`effects::cloth`:
    /// `H2Game::prepare`'s `cloth_update`).
    pub cloth: Option<ClothPatch>,
}

/// The slots' own draw (F3-H2CE): a plain scene of the batches whose passes
/// do not replace the slots, its model merged into the Halo 2 scene at
/// `instance`; kept to bake its pose and backfaces each frame.
pub struct H2SlotBatches {
    plain: PlainObjectScene,
    instance: u32,
}

/// `batches` (visible batches the slots draw themselves) as a plain scene
/// of `frame` with no overlay or highlight, its model's mesh, materials and
/// instance added to `scene` (its grid left out: the frame draws none).
/// `None` when none of them has triangles to draw.
fn add_h2_slot_batches(scene: &mut Scene, frame: &ModelGpuFrame, batches: Vec<usize>, notes: &mut Vec<String>) -> Option<H2SlotBatches> {
    let mut only = frame.clone();
    only.visible_batches = batches;
    only.overlay_batches.clear();
    only.highlight.clear();
    let plain = plain_object_scene(&only);
    notes.extend(plain.notes.iter().map(|note| format!("slots: {note}")));
    let model = plain.scene.instances.iter().find(|instance| instance.tags == PLAIN_MODEL)?.clone();
    let material_base = scene.materials.len() as u32;
    scene.materials.extend(plain.scene.materials.iter().map(|entry| MaterialEntry { passes: Arc::clone(&entry.passes) }));
    let mut desc = plain.scene.meshes.get(model.mesh.0 as usize)?.desc.clone();
    for part in &mut desc.parts {
        part.material = MaterialId(part.material.0 + material_base);
    }
    scene.meshes.push(MeshEntry { desc });
    scene.instances.push(Instance { mesh: MeshId(scene.meshes.len() as u32 - 1), ..model });
    Some(H2SlotBatches { plain, instance: scene.instances.len() as u32 - 1 })
}

/// One object sphere light's place in the scene: the light (its index in
/// the preview's `h2.point_lights`), and its diffuse and specular
/// materials (indices in [`H2ObjectScene::materials`]).
pub struct PointLightSlot {
    light: usize,
    diffuse: Vec<usize>,
    specular: Vec<usize>,
}

/// One gel light's place in the scene: the light (its index in the
/// preview's `h2.gel_lights`) and every material of its three layers.
pub struct GelLightSlot {
    light: usize,
    materials: Vec<usize>,
}

/// One layer's materials for one preview material: one per pass, `None`
/// where a pass did not build (the layer then draws nothing, as
/// `dx9_material_ready`).
type LayerMaterials = Option<Vec<MaterialId>>;

/// Which light a drawn layer's passes draw under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerLight {
    None,
    /// Default light `n`.
    Default(usize),
    /// Object sphere light slot `slot`'s diffuse or specular.
    Point { slot: usize, specular: bool },
    /// Gel light slot `slot`'s.
    Gel { slot: usize },
    /// The self shadow's `SHADOWED_LIGHT`.
    Shadowed,
}

/// How a drawn layer's parts draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    /// Opaque, in submission order, only where the passes replace the slots.
    Lit,
    /// Sorted far to near, whatever replaces the slots.
    Transparent,
    /// Sorted far to near, only where the passes replace the slots (the
    /// shields and the bloom layers).
    Shield,
}

/// One layer the scene builds parts for.
#[derive(Debug, Clone, Copy)]
struct DrawnLayer {
    layer: Dx9Layer,
    entry: EntryName,
    light: LayerLight,
    kind: LayerKind,
    /// The stencil its passes draw under (the self shadow's).
    stencil: StencilKey,
}

impl DrawnLayer {
    fn new(layer: Dx9Layer, entry: EntryName, light: LayerLight, kind: LayerKind) -> Self {
        Self { layer, entry, light, kind, stencil: StencilKey::NONE }
    }

    /// The light its materials are built under: a default light's, or a
    /// stand-in an object light's [`H2ObjectScene::bake`] replaces.
    fn initial_light(&self) -> Option<Dx9Light> {
        match self.light {
            LayerLight::None => None,
            LayerLight::Default(at) => DEFAULT_LIGHTS.get(at).copied(),
            LayerLight::Point { .. } | LayerLight::Gel { .. } | LayerLight::Shadowed => Some(SHADOWED_LIGHT),
        }
    }
}

/// What the scene builds parts for beside the frame's layers.
#[derive(Debug, Clone, Copy, Default)]
struct DrawnExtras<'a> {
    /// Each sphere light slot's diffuse layer.
    point_lights: &'a [(usize, Dx9Layer)],
    /// How many gel light slots.
    gel_lights: usize,
    /// The bloom layers.
    bloom: bool,
}

/// The layers a scene builds parts for (see the module doc): with camo the
/// camo layer and the transparents, else the frame's layers, the self
/// shadow's, each object sphere light's two and each gel light's three; the
/// shields and the bloom layers either way.
fn drawn_layers(options: H2FrameOptions, camouflaged: bool, extras: DrawnExtras<'_>) -> Vec<DrawnLayer> {
    let transparent = layer_entry(Dx9Layer::Transparent, None).expect("the transparent layer has an entry");
    let mut drawn = Vec::new();
    if camouflaged {
        drawn.push(DrawnLayer::new(Dx9Layer::ActiveCamo, ACTIVE_CAMO, LayerLight::None, LayerKind::Lit));
        drawn.push(DrawnLayer::new(Dx9Layer::Transparent, transparent, LayerLight::None, LayerKind::Transparent));
    } else {
        for (layer, light) in h2_object_layers(options) {
            let entry = layer_entry(layer, light).expect("every drawn layer has an entry");
            let kind = if layer == Dx9Layer::Transparent { LayerKind::Transparent } else { LayerKind::Lit };
            let mut at = DrawnLayer::new(layer, entry, light.map_or(LayerLight::None, LayerLight::Default), kind);
            if options.self_shadow && options.default_lights && light == Some(0) {
                // Light 0 only outside the shadow (stencil 0).
                at.stencil = stencil_equal();
            }
            drawn.push(at);
        }
        if options.self_shadow {
            drawn.push(DrawnLayer::new(Dx9Layer::ShadowCaster, SHADOW_CASTER, LayerLight::None, LayerKind::Lit));
            drawn.push(DrawnLayer { stencil: stencil_mark(), ..DrawnLayer::new(Dx9Layer::ShadowMask, SHADOW_MASK, LayerLight::None, LayerKind::Lit) });
            if !options.default_lights {
                drawn.push(DrawnLayer { stencil: stencil_equal(), ..DrawnLayer::new(Dx9Layer::ObjectLightmap, LIGHTMAP_SHADOWED, LayerLight::Shadowed, LayerKind::Lit) });
                if options.prt {
                    drawn.push(DrawnLayer { stencil: stencil_equal(), ..DrawnLayer::new(Dx9Layer::Prt, PRT_SHADOWED, LayerLight::Shadowed, LayerKind::Lit) });
                }
            }
        }
        for (slot, &(_, diffuse)) in extras.point_lights.iter().enumerate() {
            for (layer, specular) in [(diffuse, false), (Dx9Layer::LightSpecular, true)] {
                let Some(entry) = point_light_entry(slot, specular) else { continue };
                drawn.push(DrawnLayer::new(layer, entry, LayerLight::Point { slot, specular }, LayerKind::Lit));
            }
        }
        for slot in 0..extras.gel_lights.min(MAX_GEL_LIGHTS) {
            for role in GelRole::ALL {
                let Some(entry) = gel_light_entry(slot, role) else { continue };
                drawn.push(DrawnLayer::new(role.layer(), entry, LayerLight::Gel { slot }, LayerKind::Lit));
            }
        }
    }
    for (layer, entry, _) in SHIELD_LAYERS {
        drawn.push(DrawnLayer::new(layer, entry, LayerLight::None, LayerKind::Shield));
    }
    if extras.bloom {
        drawn.push(DrawnLayer::new(Dx9Layer::Bloom, BLOOM_LAYER, LayerLight::None, LayerKind::Shield));
        drawn.push(DrawnLayer::new(Dx9Layer::HologramBloom, HOLOGRAM_BLOOM, LayerLight::None, LayerKind::Shield));
    }
    drawn
}

/// The model `frame` shows as one skinned mesh placed once, tagged `OBJECT`
/// (see the module doc), with no bloom chain (no kit library).
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
pub fn h2_object_scene(frame: &ModelGpuFrame) -> Result<H2ObjectScene, String> {
    h2_object_scene_with(frame, None)
}

/// `h2_object_scene` with the kit `source` the bloom chain's shaders come
/// from (its `halo2_tag_test.exe`, SW-H2b).
pub fn h2_object_scene_with(frame: &ModelGpuFrame, source: Option<&TagSource>) -> Result<H2ObjectScene, String> {
    if !frame.game_shaders {
        return Err("Game Shaders are off: the GL preview draws the slots".to_owned());
    }
    let textures = frame.textures.as_ref().ok_or("the preview's materials are not resolved")?;
    let options = H2FrameOptions::of(frame);
    let mut notes = Vec::new();
    // `dx9_camo_on`: some material's camo passes all ready.
    let camouflaged = frame.active_camo
        && textures.iter().any(|material| {
            let passes = &material.dx9_layers[Dx9Layer::ActiveCamo as usize];
            !passes.is_empty() && passes.iter().all(|pass| object_pass_stages(pass).is_ok())
        });
    if frame.active_camo && !camouflaged {
        notes.push("active camo: no material is ready for it; the lit layers draw, as the GL preview's".to_owned());
    }
    let h2 = &frame.preview.h2;
    // The object's own sphere lights, each with its diffuse layer, and its
    // gel lights.
    let mut lights: Vec<(usize, Dx9Layer)> = Vec::new();
    let mut gels = 0;
    if !camouflaged {
        lights.extend(h2.point_lights.iter().enumerate().take(MAX_POINT_LIGHTS).map(|(at, point)| (at, point.diffuse_layer())));
        if h2.point_lights.len() > MAX_POINT_LIGHTS {
            notes.push(format!("{} sphere lights past the first {MAX_POINT_LIGHTS}: left out", h2.point_lights.len() - MAX_POINT_LIGHTS));
        }
        gels = h2.gel_lights.len().min(MAX_GEL_LIGHTS);
        if h2.gel_lights.len() > MAX_GEL_LIGHTS {
            notes.push(format!("{} gel lights past the first {MAX_GEL_LIGHTS}: left out", h2.gel_lights.len() - MAX_GEL_LIGHTS));
        }
    }
    // The bloom chain, from the kit's DXBC.
    let bloom = if frame.bloom {
        match source.and_then(kit_library) {
            Some(library) => match H2ObjectBloom::new(&library) {
                Ok(bloom) => Some(bloom),
                Err(why) => {
                    notes.push(format!("bloom: {why}"));
                    None
                }
            },
            None => {
                notes.push("bloom: no halo2_tag_test.exe beside the kit's tags: no bloom chain".to_owned());
                None
            }
        }
    } else {
        None
    };
    // The PRT stream, bound beside the vertex while PRT draws.
    let streams: Vec<StreamDesc> =
        h2.prt.as_ref().filter(|_| options.prt).map(|prt| h2_prt_stream(&prt.vertices, frame.preview.vertices.len())).into_iter().collect();
    let layout = layout_id_with(&skinned_layout(), &streams);
    let drawn = drawn_layers(options, camouflaged, DrawnExtras { point_lights: &lights, gel_lights: gels, bloom: bloom.is_some() });
    let mut point_lights: Vec<PointLightSlot> = lights.iter().map(|&(light, _)| PointLightSlot { light, diffuse: Vec::new(), specular: Vec::new() }).collect();
    let mut gel_lights: Vec<GelLightSlot> = (0..gels).map(|light| GelLightSlot { light, materials: Vec::new() }).collect();
    let gel_images: Vec<Option<&Arc<Image>>> = h2.gel_lights.iter().take(gels).map(|gel| gel.gel()).collect();
    let mut materials: Vec<(usize, Arc<H2PassMaterial>)> = Vec::new();
    let mut failures: HashMap<String, usize> = HashMap::new();
    // By preview material, then by place in `drawn`.
    let mut ready: Vec<Vec<LayerMaterials>> = Vec::with_capacity(textures.len());
    for (index, material) in textures.iter().enumerate() {
        let mut per_layer = Vec::with_capacity(drawn.len());
        for at in &drawn {
            let passes = &material.dx9_layers[at.layer as usize];
            if passes.is_empty() {
                per_layer.push(None);
                continue;
            }
            let gel = match at.light {
                LayerLight::Gel { slot } => gel_images.get(slot).copied().flatten(),
                _ => None,
            };
            let mut ids = Vec::with_capacity(passes.len());
            for pass in passes {
                match H2PassMaterial::with_gel(pass, index, at.entry, at.initial_light(), frame.show_backfaces, layout, gel) {
                    Ok(built) => {
                        match at.light {
                            LayerLight::Point { slot, specular } => {
                                let owner = &mut point_lights[slot];
                                let list = if specular { &mut owner.specular } else { &mut owner.diffuse };
                                list.push(materials.len());
                            }
                            LayerLight::Gel { slot } => gel_lights[slot].materials.push(materials.len()),
                            _ => {}
                        }
                        let built = if at.stencil == StencilKey::NONE { built } else { built.with_stencil(at.stencil) };
                        let built = match material.h2_sort_layer {
                            Some(sort_layer) => built.with_sort_layer(sort_layer),
                            None => built,
                        };
                        ids.push(MaterialId(materials.len() as u32));
                        materials.push((index, Arc::new(built)));
                    }
                    Err(why) => *failures.entry(format!("{:?}: {why}", at.layer)).or_default() += 1,
                }
            }
            per_layer.push((ids.len() == passes.len()).then_some(ids));
        }
        ready.push(per_layer);
    }
    for (why, count) in &failures {
        notes.push(format!("{count} passes left out: {why}"));
    }
    let lightmap_layer = if options.default_lights { Dx9Layer::Lightmap } else { Dx9Layer::ObjectLightmap };
    let place = |layer: Dx9Layer| drawn.iter().position(|known| known.layer == layer && known.light == LayerLight::None);
    let is_ready = |material: usize, layer: Dx9Layer| place(layer).is_some_and(|at| ready[material][at].is_some());
    // `dx9_replaces_slots_when`.
    let replaces = |material: usize| {
        if camouflaged {
            return is_ready(material, Dx9Layer::Transparent) || is_ready(material, Dx9Layer::ActiveCamo);
        }
        let has_passes = |layer: Dx9Layer| !textures[material].dx9_layers[layer as usize].is_empty();
        is_ready(material, Dx9Layer::Transparent)
            || is_ready(material, lightmap_layer)
            || is_ready(material, Dx9Layer::Prt)
            || (!has_passes(lightmap_layer)
                && (is_ready(material, Dx9Layer::Overlay)
                    || (textures[material].get(TextureSlot::Base).is_none() && is_ready(material, Dx9Layer::SelfIllumination))))
    };
    let points = sort_points(&frame.preview);
    let mut parts = Vec::new();
    let mut sort_nodes = Vec::new();
    let mut slot_batches = Vec::new();
    let mut bloom_parts = (false, false);
    for &batch_index in &frame.visible_batches {
        let Some(batch) = frame.preview.batches.get(batch_index) else { continue };
        let material = usize::from(batch.material_index);
        let end = u64::from(batch.index_start) + u64::from(batch.index_count);
        if batch.index_count == 0 || end > frame.preview.indices.len() as u64 {
            continue;
        }
        // `draw_slot_batches`: what the passes do not replace (a material
        // past the resolved ones has none) the slots draw.
        let replaced = material < textures.len() && replaces(material);
        if !replaced {
            slot_batches.push(batch_index);
        }
        if material >= textures.len() {
            continue;
        }
        // The game's own place, or for geometry no render model part gave,
        // the measured one.
        let (sort, node) = match h2.sort_position(batch, frame.h2.variant) {
            Some(place) => (SortPoint::of_batch(place, None), Some(place.node)),
            None => {
                let (position, node) = points.get(batch_index).copied().unwrap_or(([0.0; 3], None));
                (SortPoint { position, ..SortPoint::default() }, node)
            }
        };
        for (at, layer) in drawn.iter().enumerate() {
            if layer.kind != LayerKind::Transparent && !replaced {
                continue;
            }
            let Some(ids) = &ready[material][at] else { continue };
            let sorted = layer.kind != LayerKind::Lit;
            let passes = &textures[material].dx9_layers[layer.layer as usize];
            for (pass, id) in passes.iter().zip(ids) {
                if camouflaged && pass.hidden_by_camo {
                    continue;
                }
                if pass.numeric.as_ref().is_some_and(|numeric| !numeric.shows(&frame.outputs_of(material))) {
                    continue;
                }
                bloom_parts.0 |= layer.entry == BLOOM_LAYER;
                bloom_parts.1 |= layer.entry == HOLOGRAM_BLOOM;
                parts.push(MeshPart {
                    index_start: batch.index_start,
                    index_count: batch.index_count,
                    material: *id,
                    kind: if sorted { PartKind::Transparent } else { PartKind::Opaque },
                    sort: Some(if sorted { sort } else { SortPoint::default() }),
                });
                sort_nodes.push(if sorted { node } else { None });
            }
        }
    }
    if !slot_batches.is_empty() {
        notes.push(format!("{} visible batches draw through the slots (their passes do not replace them): the plain look's draw, first", slot_batches.len()));
    }
    let bounds = Aabb { min: frame.preview.bounds_min, max: frame.preview.bounds_max };
    let mesh = MeshDesc {
        layout: skinned_layout(),
        vertices: Arc::from(skinned_vertex_bytes(&frame.preview.vertices)),
        indices: Arc::from(frame.preview.indices.as_slice()),
        parts,
        streams,
        bounds,
    };
    let mut scene_materials: Vec<MaterialEntry> = materials.iter().map(|(_, material)| MaterialEntry { passes: material.clone() }).collect();
    let mut meshes = vec![MeshEntry { desc: mesh }];
    let mut instances = vec![Instance {
        mesh: MeshId(0),
        transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: DrawableTags::OBJECT,
        pick: PickId::object(0),
    }];
    // The screen quad: the alpha fills (the gel lights' and the bloom's)
    // and the bloom chain, one part each.
    let mut screen = None;
    if gels > 0 || bloom.is_some() {
        let mut screens: Vec<Arc<dyn MaterialPasses>> = Vec::new();
        for (entry, alpha) in [(ALPHA_FILL, 1.0), (ALPHA_CLEAR, 0.0)] {
            match H2AlphaFill::new(entry, alpha) {
                Ok(fill) => screens.push(Arc::new(fill)),
                Err(why) => notes.push(format!("{}: {why}", entry.0)),
            }
        }
        if let Some(bloom) = &bloom {
            screens.extend(bloom.materials.iter().map(|material| material.clone() as Arc<dyn MaterialPasses>));
        }
        let first = scene_materials.len() as u32;
        let ids: Vec<MaterialId> = (first..first + screens.len() as u32).map(MaterialId).collect();
        scene_materials.extend(screens.into_iter().map(|passes| MaterialEntry { passes }));
        meshes.push(MeshEntry { desc: screen_quad(&ids) });
        instances.push(screen_instance(MeshId(1)));
        screen = Some(1);
    }
    let mut scene = Scene { meshes, instances, objects: Vec::new(), materials: scene_materials, constants: Default::default(), bounds, moving: Default::default() };
    let sort_pose = scene.pose_sort_points(0, sort_nodes, frame.bones.clone());
    // The sprites' slots after the model and the screen quad.
    let sprites = has_object_sprites(frame).then(|| add_h2_sprite_slots(&mut scene));
    // The particle systems after them (SW-H2CE), sorted from the frame's
    // camera at a nominal size (a set's quads follow the view's frame, not
    // its size), with no depth copy for the soft fade (Halo 2's GL draw has
    // none: `ParticleTargets::depth_copy`).
    let particle_systems = h2_particle_systems(frame);
    let particles = h2_object_particles(frame, &particle_systems).map(|mut set| {
        set.set_shown(&h2_shown_systems(frame, &particle_systems));
        let view = View::of_orbit(&frame.camera, PARTICLE_VIEW_SIZE);
        EffectsLayer::attach(vec![set], &mut scene, &view, None)
    });
    if let Some(layer) = &particles {
        notes.extend(layer.notes.iter().cloned());
    }
    // The slots' own draw last in the scene (its stage draws it first).
    let slots = if slot_batches.is_empty() { None } else { add_h2_slot_batches(&mut scene, frame, slot_batches, &mut notes) };
    Ok(H2ObjectScene {
        scene,
        sort_pose,
        materials,
        options,
        notes,
        camouflaged,
        point_lights,
        gel_lights,
        screen,
        bloom,
        bloom_parts,
        bloom_state: Mutex::new(BloomState::default()),
        onsets: Mutex::new(EffectOnsets::default()),
        sprites,
        particles,
        particle_systems,
        slots,
        cloth: ClothPatch::new(frame, None, u64::from(SKINNED_STRIDE), Box::new(|vertices, _| Ok(skinned_vertex_bytes(vertices)))),
    })
}

/// The view size the particle set is attached at (as the host's Halo 3
/// draw attaches its own).
const PARTICLE_VIEW_SIZE: [u32; 2] = [1024, 768];

/// Which of `frame`'s particle systems the GL preview's
/// `draw_dx9_particles` can draw: not a distortion ("what bends the scene
/// draws only into gen3's distortion target, so none of it here"). Whether
/// each is shown (`paths::PARTICLES`) is decided each bake
/// ([`h2_shown_systems`]), so a permutation picked in the panel needs no
/// build.
fn h2_particle_systems(frame: &ModelGpuFrame) -> Vec<bool> {
    // `finish` draws the sprite pass only when the frame draws sprites.
    let sprites = crate::render::render_transparents_halo1::draws_object_sprites(frame);
    frame.preview.particles.iter().map(|system| sprites && system.look.shader.distortion.is_none()).collect()
}

/// For each system the set took (`taken`, by the preview's index), whether
/// `frame` shows it (`paths::PARTICLES`): the set's own order.
fn h2_shown_systems(frame: &ModelGpuFrame, taken: &[bool]) -> Vec<bool> {
    taken.iter().enumerate().filter(|(_, taken)| **taken).map(|(index, _)| frame.shown.is(paths::PARTICLES, index)).collect()
}

/// The object's drawn particle systems (`taken`) as one set at the
/// identity, run as the GL preview runs them for `frame`
/// (`advance_sprite_simulations` → `draw_particle_system`): its owners'
/// function values, pose, ground, lighting constants and load, advanced to
/// its time from its eye (Halo 3's `halo3_object_particles`, the shared
/// field). `None` when none is taken.
fn h2_object_particles(frame: &ModelGpuFrame, taken: &[bool]) -> Option<ParticleSet> {
    let systems: Vec<_> = frame.preview.particles.iter().zip(taken).filter(|(_, taken)| **taken).map(|(system, _)| Arc::clone(system)).collect();
    if systems.is_empty() {
        return None;
    }
    let values = systems.iter().filter_map(|system| frame.function_values_of_object(system.object).map(|values| (system.object, values.clone()))).collect();
    let mut set = ParticleSet::new("halo 2 object".to_owned(), systems, IDENTITY_TRANSFORM);
    set.values = values;
    set.ground = blam_sim::effects::particles::particle_ground(&frame.preview);
    set.lighting = gen3_lighting_constants(frame);
    set.bones.clone_from(&frame.bones);
    set.load = frame.geometry_id;
    set.advance_to(frame.time, camera_view_frame(&frame.camera).eye);
    Some(set)
}

/// A shown gel light: the light, its gel's projection, its gel slot and
/// whether it has a specular colour.
type LitGelLight = (Dx9Light, [[f32; 4]; 4], usize, bool);

/// The screen materials own their CPU-side blocks, which depend only on
/// the exact output size and the self-illumination flag.
#[derive(Default)]
struct BloomState {
    updated: Option<([u32; 2], bool)>,
    error: Option<String>,
}

impl BloomState {
    fn update(&mut self, size: [u32; 2], selfibloomination: bool, reuse: bool, write: impl FnOnce() -> Result<(), String>) {
        let inputs = (size, selfibloomination);
        if reuse && self.updated == Some(inputs) {
            return;
        }
        // On failure some passes may already have changed. Refresh them all
        // on the next bake, even when it returns to an earlier size.
        self.updated = None;
        self.error = write().err();
        self.updated = self.error.is_none().then_some(inputs);
    }
}

impl H2ObjectScene {
    /// The model, and the sprites' slots when the scene has them (the
    /// screen quad's stages name their own instance).
    pub fn visible(&self) -> VisibleSet {
        let sprites = self.sprites.iter().map(|sprites| (sprites.slots.instance, 1.0));
        let particles = self.particles.iter().flat_map(EffectsLayer::instances);
        let slots = self.slots.iter().map(|slots| (slots.instance, 1.0));
        VisibleSet { instances: std::iter::once((0, 1.0)).chain(sprites).chain(particles).chain(slots).collect(), objects: Vec::new() }
    }

    /// Each object sphere light slot's light this frame and its draws
    /// (`draw_h2_point_lights`: shown, on, then `overbrighten`); `None`
    /// where it is out.
    fn lit_point_lights(&self, frame: &ModelGpuFrame) -> Vec<Option<(Dx9Light, usize)>> {
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let mut onsets = self.onsets.lock().unwrap_or_else(PoisonError::into_inner);
        self.point_lights
            .iter()
            .map(|slot| {
                let point = frame.preview.h2.point_lights.get(slot.light)?;
                if !frame.shown.is(paths::H2_POINT_LIGHTS, slot.light) {
                    return None;
                }
                let values = frame.function_values_of_object(point.object);
                let onset = onsets.of(point.object, point.scale_name(), values, frame.time);
                let light = point.lit(values, bones, frame.time, onset)?;
                Some(overbrighten(&light))
            })
            .collect()
    }

    /// Each gel light slot's light this frame, its frustum's rows, its draws
    /// and whether it has a specular colour (`draw_h2_gel_lights`: shown,
    /// on, `has_specular` before `overbrighten`); `None` where it is out.
    fn lit_gel_lights(&self, frame: &ModelGpuFrame) -> Vec<Option<LitGelLight>> {
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let mut onsets = self.onsets.lock().unwrap_or_else(PoisonError::into_inner);
        self.gel_lights
            .iter()
            .map(|slot| {
                let gel = frame.preview.h2.gel_lights.get(slot.light)?;
                if !frame.shown.is(paths::H2_GEL_LIGHTS, slot.light) {
                    return None;
                }
                let values = frame.function_values_of_object(gel.object);
                let onset = onsets.of(gel.object, gel.scale_name(), values, frame.time);
                let (light, rows) = gel.lit(values, bones, frame.time, onset)?;
                let specular = has_specular(&light);
                let (light, draws) = overbrighten(&light);
                Some((light, rows.rows, draws, specular))
            })
            .collect()
    }

    /// Whether the hologram's control is up (MCC Sapien `0x81D5F8`: the object
    /// function `0x9CCDB0` above 0; `draw_h2_bloom`).
    pub fn hologram_on(frame: &ModelGpuFrame) -> bool {
        frame.preview.h2.hologram_control.as_deref().is_some_and(|name| {
            frame.function_values.as_ref().and_then(|values| values.get(name)).is_some_and(|value| *value > 0.0)
        })
    }

    /// What `frame` turns on beside the layers (see [`H2FrameFeatures`]),
    /// the bloom not among it (it needs the picture's size:
    /// [`Self::features_sized`]); the screen quad's stages drawn from a 1×1
    /// view (they read none of it).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn features(&self, frame: &ModelGpuFrame) -> H2FrameFeatures {
        self.features_at(frame, None)
    }

    /// `Self::features` for a picture of `size`, the bloom among it.
    pub fn features_sized(&self, frame: &ModelGpuFrame, size: [u32; 2]) -> H2FrameFeatures {
        self.features_at(frame, Some(size))
    }

    fn features_at(&self, frame: &ModelGpuFrame, size: Option<[u32; 2]>) -> H2FrameFeatures {
        let value = |name: &str| frame.function_values.as_ref().and_then(|values| values.get(name)).copied().unwrap_or(0.0);
        let (point_lights, gel_lights) = if self.camouflaged {
            (Vec::new(), Vec::new())
        } else {
            let points = self.lit_point_lights(frame).into_iter().enumerate().filter_map(|(slot, lit)| lit.map(|(_, draws)| (slot, draws))).collect();
            let gels =
                self.lit_gel_lights(frame).into_iter().enumerate().filter_map(|(slot, lit)| lit.map(|(_, _, draws, specular)| H2GelOn { slot, draws, specular })).collect();
            (points, gels)
        };
        let view = View::of_orbit(&frame.camera, size.unwrap_or([1, 1]));
        let screen = self.screen.map(|instance| H2ScreenOn { instance, view });
        let bloom = size.filter(|_| self.bloom.is_some()).map(|size| H2BloomOn { size, hologram: Self::hologram_on(frame) });
        let shields = SHIELD_LAYERS.map(|(_, _, name)| value(name) > 0.0);
        let particles = self.particles.as_ref().is_some_and(|layer| !layer.instances().is_empty());
        let slots = self.slots.is_some();
        H2FrameFeatures { camouflaged: self.camouflaged, shields, point_lights, gel_lights, screen, bloom, sprites: self.sprites.is_some(), particles, slots }
    }

    /// Every pass's block for `frame` drawn at `size`, each object light's
    /// materials first moved to where it shines; the bloom's values; the
    /// sprites' quads for the frame.
    pub fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        if let Some(pose) = &self.sort_pose {
            pose.bake(frame.bones.clone());
        }
        if let Some(sprites) = &self.sprites {
            sprites.feed.bake(frame);
        }
        // The slots' draw: the pose, Render Backfaces and the background.
        if let Some(slots) = &self.slots {
            slots.plain.bake(frame);
        }
        // The particle set stepped to the frame (the host's Halo 3 draw
        // does the same with its own).
        if let Some(layer) = &self.particles {
            let eye = eye_position(&frame.camera);
            for feed in &layer.feeds {
                feed.with_set(|set| {
                    // The frame's values (a play's pulse, a slider) and the
                    // shown permutations, as the GL slot read them each frame.
                    set.take_values(frame);
                    set.set_shown(&h2_shown_systems(frame, &self.particle_systems));
                    set.bones.clone_from(&frame.bones);
                });
                // Through the feed, which drops the quads it kept for the last
                // view: a still camera would otherwise keep the first frame's.
                feed.advance_to(frame.time, eye);
            }
        }
        for (slot, lit) in self.point_lights.iter().zip(self.lit_point_lights(frame)) {
            let Some((light, _)) = lit else { continue };
            // `draw_h2_point_lights`: the specular layer under the light's
            // specular colour.
            let specular = Dx9Light { color: light.specular, ..light };
            for (indices, under) in [(&slot.diffuse, light), (&slot.specular, specular)] {
                for &index in indices {
                    if let Some((_, material)) = self.materials.get(index) {
                        material.set_light(under);
                    }
                }
            }
        }
        // `draw_h2_gel_lights`: every layer of a gel under its light and
        // its frustum's rows (`gel_now`).
        for (slot, lit) in self.gel_lights.iter().zip(self.lit_gel_lights(frame)) {
            let Some((light, rows, _, _)) = lit else { continue };
            for &index in &slot.materials {
                if let Some((_, material)) = self.materials.get(index) {
                    material.set_light(light);
                    material.set_gel_rows(rows);
                }
            }
        }
        for (_, material) in &self.materials {
            material.bake(frame, size);
        }
        if let Some(bloom) = &self.bloom {
            // `F`: a bloom layer began this scene.
            let selfibloomination = self.bloom_parts.0 || (self.bloom_parts.1 && Self::hologram_on(frame));
            let reuse = !crate::render::render::frame_caches_off("campaign_object_view");
            self.bloom_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .update(size, selfibloomination, reuse, || bloom.update(size, selfibloomination));
        }
    }

    /// Why the last [`Self::bake`] could not set the bloom's values (its
    /// stages then draw with the last it could), if so.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn bloom_error(&self) -> Option<String> {
        self.bloom_state.lock().unwrap_or_else(PoisonError::into_inner).error.clone()
    }

    /// The frame this scene draws `frame` in, with no bloom (it needs the
    /// picture's size: [`Self::frame_desc_sized`]).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn frame_desc(&self, frame: &ModelGpuFrame) -> FrameDesc {
        h2_object_frame_with(frame.background, self.options, &self.features(frame))
    }

    /// The frame this scene draws `frame` in at `size`, the bloom included.
    pub fn frame_desc_sized(&self, frame: &ModelGpuFrame, size: [u32; 2]) -> FrameDesc {
        h2_object_frame_with(frame.background, self.options, &self.features_sized(frame, size))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn bloom_blocks_follow_size_and_self_illumination_and_retry_failed_writes() {
        let mut state = BloomState::default();
        let size = [640, 480];
        let tile = [320, 240];
        let writes = std::cell::Cell::new(0);
        let write = || {
            writes.set(writes.get() + 1);
            Ok(())
        };

        state.update(size, false, true, write);
        state.update(size, false, true, || panic!("rebuilt unchanged bloom blocks"));
        state.update(size, true, true, write);
        state.update(tile, true, true, write);
        assert_eq!(writes.get(), 3);

        state.update(size, true, true, || Err("partial write".into()));
        assert_eq!(state.error.as_deref(), Some("partial write"));
        state.update(tile, true, true, write);
        assert_eq!(state.error, None);
        state.update(tile, true, false, write);
        assert_eq!(writes.get(), 5);
    }

    /// The layers in `draw_dx9_passes`' order: texaccum first, the object
    /// path's lightmap without the default lights, both lights' diffuse
    /// then specular with them, hologram and transparent last; PRT only
    /// when on.
    #[test]
    fn layers_follow_the_gl_previews_order() {
        let plain = h2_object_layers(H2FrameOptions { default_lights: false, prt: false, self_shadow: false });
        let names: Vec<Dx9Layer> = plain.iter().map(|(layer, _)| *layer).collect();
        assert_eq!(
            names,
            [
                Dx9Layer::Texaccum,
                Dx9Layer::LightAlbedo,
                Dx9Layer::ObjectLightmap,
                Dx9Layer::Environment,
                Dx9Layer::SelfIllumination,
                Dx9Layer::Overlay,
                Dx9Layer::Hologram,
                Dx9Layer::Transparent
            ]
        );
        let lit = h2_object_layers(H2FrameOptions { default_lights: true, prt: true, self_shadow: false });
        assert_eq!(lit[2], (Dx9Layer::Lightmap, None));
        assert_eq!(lit[3], (Dx9Layer::Prt, None));
        assert_eq!(&lit[7..11], &[(Dx9Layer::LightDiffuse, Some(0)), (Dx9Layer::LightSpecular, Some(0)), (Dx9Layer::LightDiffuse, Some(1)), (Dx9Layer::LightSpecular, Some(1))]);
        // Every layer drawn has an entry of its own.
        let entries: std::collections::HashSet<_> = lit.iter().chain(&plain).map(|(layer, light)| layer_entry(*layer, *light).unwrap()).collect();
        assert_eq!(entries.len(), 14);
        assert_eq!(layer_entry(Dx9Layer::Bloom, None), None);
    }

    /// The frame clears, copies what is behind the model, fills the texaccum
    /// target (cleared opaque black, colour only), then draws the lit layers
    /// onto the picture, each back to front, and the transparents last, in
    /// the game's own order.
    #[test]
    fn the_frame_fills_texaccum_before_the_lit_layers() {
        let frame = h2_object_frame([0.1, 0.2, 0.3], H2FrameOptions { default_lights: false, prt: false, self_shadow: false });
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names[..4], ["clear", "frame copy", "h2 texaccum", "h2 light albedo"]);
        assert_eq!(*names.last().unwrap(), "h2 transparent");
        let texaccum = &frame.stages[2];
        assert_eq!(texaccum.targets.color, [TEXACCUM_TARGET]);
        let clear = texaccum.clear.unwrap();
        assert_eq!((clear.color, clear.depth), (Some([0.0, 0.0, 0.0, 1.0]), None), "the scene's depth is kept");
        assert!(frame.stages[3].clear.is_none());
        assert!(matches!(frame.stages[1].kind, StageKind::Copy { from: 1, to } if to == FRAME_COPY_TARGET.index()));
        let lit = &frame.stages[4];
        assert_eq!((lit.targets.color.as_slice(), lit.entry), (&[TargetRef::Ldr][..], EntryName("h2 object lightmap")));
        let (transparent, lit) = frame.stages[2..].split_last().unwrap();
        assert!(lit.iter().all(|stage| stage.order == DrawOrder::BackToFront));
        assert_eq!((transparent.order, transparent.select.pass), (DrawOrder::Halo2Transparents, PassFilter::Transparent));
        assert_eq!(frame.targets.len(), 2);
        assert_eq!(frame.target_named("frame copy"), Some(FRAME_COPY_TARGET));
    }

    /// With camo (SW-H2, `draw_dx9_passes`' camo branch) the frame copies
    /// what is behind the model, draws the camo layer and the transparents,
    /// and nothing of the texaccum, lit layers or lights. The control: the
    /// same options without camo fill the texaccum.
    #[test]
    fn camo_replaces_the_texaccum_and_lit_layers() {
        let options = H2FrameOptions { default_lights: true, prt: false, self_shadow: false };
        let camo = H2FrameFeatures { camouflaged: true, point_lights: vec![(0, 1)], ..H2FrameFeatures::default() };
        let frame = h2_object_frame_with([0.0; 3], options, &camo);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names, ["clear", "frame copy", "h2 active camo", "h2 transparent"], "a camouflaged object draws no light");
        assert_eq!(frame.stages[2].select.pass, PassFilter::Opaque);
        assert_eq!(frame.stages[2].targets.color, [TargetRef::Ldr]);
        let plain = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures::default());
        assert!(plain.stages.iter().any(|stage| stage.name == "h2 texaccum") && !plain.stages.iter().any(|stage| stage.entry == ACTIVE_CAMO));
    }

    /// The shields draw last, after the transparents, damage before
    /// overshield, each only while its value is above nothing, far to near
    /// (`H2Game::shields`); with camo too.
    #[test]
    fn shields_draw_after_the_transparents_while_on() {
        let options = H2FrameOptions { default_lights: false, prt: false, self_shadow: false };
        let both = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { shields: [true, true], ..H2FrameFeatures::default() });
        let names: Vec<&str> = both.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names[names.len() - 3..], ["h2 transparent", "h2 shield damaged", "h2 overshield"]);
        assert!(both.stages[names.len() - 2..].iter().all(|stage| stage.select.pass == PassFilter::Transparent && stage.order == DrawOrder::BackToFront));
        let over = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { shields: [false, true], ..H2FrameFeatures::default() });
        assert_eq!(over.stages.last().unwrap().entry, SHIELD_LAYERS[1].1);
        assert_eq!(over.stages.len(), both.stages.len() - 1);
        let camo = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { camouflaged: true, shields: [true, false], ..H2FrameFeatures::default() });
        assert_eq!(camo.stages.last().unwrap().entry, SHIELD_LAYERS[0].1);
        // The control: off, no shield stage.
        let off = h2_object_frame([0.0; 3], options);
        assert!(!off.stages.iter().any(|stage| SHIELD_LAYERS.iter().any(|(_, entry, _)| *entry == stage.entry)));
    }

    /// The object's sphere lights draw after the default lights and before
    /// the hologram layer, each diffuse then specular, again for each
    /// `overbrighten` draw; a slot past the table draws nothing.
    #[test]
    fn object_lights_draw_before_the_hologram_layer() {
        let options = H2FrameOptions { default_lights: true, prt: false, self_shadow: false };
        let features = H2FrameFeatures { point_lights: vec![(0, 2), (3, 1), (MAX_POINT_LIGHTS, 1)], ..H2FrameFeatures::default() };
        let frame = h2_object_frame_with([0.0; 3], options, &features);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        let first = names.iter().position(|name| *name == "h2 point light 0 diffuse").unwrap();
        assert_eq!(names[first - 1], "h2 light 1 specular", "after the default lights");
        assert_eq!(
            names[first..first + 7],
            [
                "h2 point light 0 diffuse",
                "h2 point light 0 specular",
                "h2 point light 0 diffuse",
                "h2 point light 0 specular",
                "h2 point light 3 diffuse",
                "h2 point light 3 specular",
                "h2 hologram"
            ]
        );
        assert_eq!(point_light_entry(MAX_POINT_LIGHTS, false), None);
        let entries: std::collections::HashSet<_> = (0..MAX_POINT_LIGHTS).flat_map(|slot| [point_light_entry(slot, false), point_light_entry(slot, true)]).collect();
        assert_eq!(entries.len(), 2 * MAX_POINT_LIGHTS, "every slot's entries are its own");
        // The control: no light on, no light stage.
        let none = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures::default());
        assert!(!none.stages.iter().any(|stage| stage.name.starts_with("h2 point light")));
    }

    /// The scene's layers: with camo the camo layer, the transparents and
    /// the shields; without, the frame's layers, each sphere light's diffuse
    /// layer (its own contrast's) and specular, then the shields, sorted
    /// only where the GL preview sorts.
    #[test]
    fn the_scene_builds_parts_for_the_layers_it_may_draw() {
        let options = H2FrameOptions { default_lights: false, prt: false, self_shadow: false };
        let lights = DrawnExtras { point_lights: &[(0, Dx9Layer::LightDiffuseLow)], ..DrawnExtras::default() };
        let camo = drawn_layers(options, true, lights);
        let layers: Vec<Dx9Layer> = camo.iter().map(|at| at.layer).collect();
        assert_eq!(layers, [Dx9Layer::ActiveCamo, Dx9Layer::Transparent, Dx9Layer::ShieldDamaged, Dx9Layer::Overshield]);
        assert_eq!(camo.iter().map(|at| at.kind).collect::<Vec<_>>(), [LayerKind::Lit, LayerKind::Transparent, LayerKind::Shield, LayerKind::Shield]);
        let lit = drawn_layers(options, false, lights);
        let light: Vec<&DrawnLayer> = lit.iter().filter(|at| matches!(at.light, LayerLight::Point { .. })).collect();
        assert_eq!(light.len(), 2);
        assert_eq!((light[0].layer, light[0].entry), (Dx9Layer::LightDiffuseLow, EntryName("h2 point light 0 diffuse")));
        assert_eq!((light[1].layer, light[1].entry), (Dx9Layer::LightSpecular, EntryName("h2 point light 0 specular")));
        assert_eq!(light[0].initial_light(), Some(SHADOWED_LIGHT), "a stand-in until the first bake");
        assert!(!lit.iter().any(|at| at.layer == Dx9Layer::ActiveCamo));
        assert_eq!(lit.len(), h2_object_layers(options).len() + 2 + SHIELD_LAYERS.len());
    }

    /// The self shadow (SW-H2b, `draw_dx9_passes`): without the default
    /// lights, after the lightmap and PRT layers, the caster into the map
    /// (depth only, cleared far), the mask (reference 1), then the lightmap
    /// and PRT layers again where the stencil is 1, before the environment;
    /// the map is target 2. With the default lights, the caster and mask
    /// just before light 0, nothing drawn again. The control: off, no
    /// shadow stage and no map.
    #[test]
    fn the_self_shadow_marks_then_relights() {
        let options = H2FrameOptions { default_lights: false, prt: true, self_shadow: true };
        let frame = h2_object_frame([0.0; 3], options);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        let at = |name: &str| names.iter().position(|known| *known == name).unwrap_or_else(|| panic!("no {name} in {names:?}"));
        let caster = at("h2 shadow caster");
        assert!(at("h2 prt") < caster);
        assert_eq!(names[caster..caster + 5], ["h2 shadow caster", "h2 shadow mask", "h2 lightmap shadowed", "h2 prt shadowed", "h2 environment"]);
        let stage = &frame.stages[caster];
        assert!(stage.targets.color.is_empty());
        assert_eq!(stage.targets.depth, Some(SHADOW_MAP_TARGET));
        assert_eq!(stage.clear.unwrap().depth, Some(DEPTH_CLEAR));
        assert!(frame.stages[caster + 1..caster + 4].iter().all(|stage| stage.stencil_reference == 1));
        assert_eq!(frame.target_named("shadow map"), Some(SHADOW_MAP_TARGET));
        assert_eq!(frame.targets[2].format, SHADOW_MAP_FORMAT);
        let lit = h2_object_frame([0.0; 3], H2FrameOptions { default_lights: true, prt: false, self_shadow: true });
        let names: Vec<&str> = lit.stages.iter().map(|stage| stage.name).collect();
        let mask = names.iter().position(|name| *name == "h2 shadow mask").unwrap();
        assert_eq!(names[mask + 1], "h2 light 0 diffuse");
        assert_eq!(lit.stages[mask + 1].stencil_reference, 0, "light 0 where the stencil is 0");
        assert!(!names.contains(&"h2 lightmap shadowed"));
        let off = h2_object_frame([0.0; 3], H2FrameOptions { self_shadow: false, ..options });
        assert!(!off.stages.iter().any(|stage| stage.entry == SHADOW_CASTER || stage.entry == SHADOW_MASK));
        assert_eq!(off.targets.len(), 2);
        // Camouflaged, no shadow either.
        let camo = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { camouflaged: true, ..H2FrameFeatures::default() });
        assert!(!camo.stages.iter().any(|stage| stage.entry == SHADOW_CASTER) && camo.targets.len() == 2);
    }

    /// The gel lights (SW-H2b, `draw_h2_gel_lights`) draw after the sphere
    /// lights and before the hologram layer: a specular one its mask then
    /// its frustum layer, per `overbrighten` draw; a plain one its gel
    /// layer; then the alpha filled again after a mask. The controls: no
    /// masked light, or no screen quad, no fill; no gel light, no stage.
    #[test]
    fn gel_lights_mask_then_light_before_the_hologram() {
        let options = H2FrameOptions { default_lights: false, prt: false, self_shadow: false };
        let screen = Some(H2ScreenOn { instance: 1, view: View { size: [64, 64], ..View::default() } });
        let gels = vec![H2GelOn { slot: 0, draws: 2, specular: true }, H2GelOn { slot: 1, draws: 1, specular: false }];
        let features = H2FrameFeatures { point_lights: vec![(0, 1)], gel_lights: gels.clone(), screen, ..H2FrameFeatures::default() };
        let frame = h2_object_frame_with([0.0; 3], options, &features);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        let first = names.iter().position(|name| *name == "h2 gel light 0 mask").unwrap();
        assert_eq!(names[first - 1], "h2 point light 0 specular", "after the sphere lights");
        assert_eq!(
            names[first..first + 6],
            ["h2 gel light 0 mask", "h2 gel light 0 frustum", "h2 gel light 0 frustum", "h2 gel light 1 gel", "h2 gel alpha fill", "h2 hologram"]
        );
        let fill = &frame.stages[first + 4];
        assert_eq!((fill.entry, fill.select.tags, fill.targets.depth), (ALPHA_FILL, crate::render::screen_postprocess_halo2::H2_SCREEN, None));
        assert_eq!(fill.view.as_ref().and_then(|own| own.visible.as_ref()).map(|visible| visible.instances.clone()), Some(vec![(1, 1.0)]));
        let plain_only = H2FrameFeatures { gel_lights: vec![gels[1]], screen, ..H2FrameFeatures::default() };
        assert!(!h2_object_frame_with([0.0; 3], options, &plain_only).stages.iter().any(|stage| stage.entry == ALPHA_FILL));
        let no_quad = H2FrameFeatures { gel_lights: gels, ..H2FrameFeatures::default() };
        assert!(!h2_object_frame_with([0.0; 3], options, &no_quad).stages.iter().any(|stage| stage.entry == ALPHA_FILL));
        assert!(!h2_object_frame([0.0; 3], options).stages.iter().any(|stage| stage.name.starts_with("h2 gel")));
        let entries: std::collections::HashSet<_> = (0..MAX_GEL_LIGHTS).flat_map(|slot| GelRole::ALL.map(|role| gel_light_entry(slot, role))).collect();
        assert_eq!(entries.len(), 3 * MAX_GEL_LIGHTS, "every slot's entries are its own");
        assert_eq!(gel_light_entry(MAX_GEL_LIGHTS, GelRole::Mask), None);
    }

    /// F3-H2CE: the slots' own draw (`Dx9Pipeline::shade` →
    /// `draw_slot_batches`) comes right after the clear and before the frame
    /// copy (`copy_dx9_frame` keeps what it drew), on the plain look's model
    /// through its shaded entry, and nowhere else. The control: with no
    /// slot batches there is no such stage and the copy follows the clear.
    #[test]
    fn the_slots_draw_before_the_frame_copy() {
        let options = H2FrameOptions { default_lights: false, prt: false, self_shadow: false };
        let with = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { slots: true, ..H2FrameFeatures::default() });
        let names: Vec<&str> = with.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names[..3], ["clear", "h2 slots", "frame copy"]);
        assert_eq!((with.stages[1].select.tags, with.stages[1].entry), (PLAIN_MODEL, SHADED));
        assert_eq!(with.stages.iter().filter(|stage| stage.select.tags == PLAIN_MODEL).count(), 1);
        let without = h2_object_frame([0.0; 3], options);
        let names: Vec<&str> = without.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names[..2], ["clear", "frame copy"]);
        assert!(!names.contains(&"h2 slots"));
    }

    /// The bloom (SW-H2b, `draw_h2_bloom`) comes last: alpha cleared to 0
    /// on the screen quad, the bloom layer, the hologram bloom layer while
    /// on, then the chain (resolve, threshold, copies, blurs, composite);
    /// the bloom's targets at places 3 to 7 behind a placeholder at 2. The
    /// controls: no bloom, or no screen quad, no bloom stage.
    #[test]
    fn the_bloom_follows_the_shields() {
        let options = H2FrameOptions { default_lights: false, prt: false, self_shadow: false };
        let screen = Some(H2ScreenOn { instance: 1, view: View { size: [640, 480], ..View::default() } });
        let bloom = Some(H2BloomOn { size: [640, 480], hologram: true });
        let frame = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { shields: [true, false], screen, bloom, ..H2FrameFeatures::default() });
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        let clear = names.iter().position(|name| *name == "h2 bloom alpha clear").unwrap();
        assert_eq!(names[clear - 1], "h2 shield damaged");
        assert_eq!(names[clear + 1..clear + 4], ["h2 bloom layer", "h2 hologram bloom", "resolve"]);
        let chain: Vec<&str> = crate::render::screen_postprocess_halo2::BLOOM_PASSES.iter().map(|(entry, ..)| entry.0).collect();
        assert_eq!(names[clear + 4..], chain[..]);
        assert_eq!(frame.stages[clear + 1].select.pass, PassFilter::Transparent);
        assert_eq!(frame.targets.len(), 8);
        assert_eq!(frame.targets[2].name, "unused");
        assert_eq!(frame.target_named("bloom primary"), Some(TargetRef::Frame(6)));
        let held = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { screen, bloom: Some(H2BloomOn { size: [640, 480], hologram: false }), ..H2FrameFeatures::default() });
        assert!(!held.stages.iter().any(|stage| stage.entry == HOLOGRAM_BLOOM));
        let no_quad = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { bloom, ..H2FrameFeatures::default() });
        assert!(!no_quad.stages.iter().any(|stage| stage.entry == BLOOM_LAYER) && no_quad.targets.len() == 2);
        assert!(!h2_object_frame([0.0; 3], options).stages.iter().any(|stage| stage.name == "resolve"));
    }

    /// The sprites (SW-SP) draw after the shields and before the bloom's
    /// alpha clear, the depth read-only; the control: a frame without them
    /// has no sprite stage.
    #[test]
    fn the_sprites_draw_between_the_shields_and_the_bloom() {
        use crate::render::render_transparents_halo2::H2_OBJECT_SPRITES;
        let options = H2FrameOptions { default_lights: false, prt: false, self_shadow: false };
        let screen = Some(H2ScreenOn { instance: 1, view: View { size: [640, 480], ..View::default() } });
        let bloom = Some(H2BloomOn { size: [640, 480], hologram: false });
        let features = H2FrameFeatures { shields: [true, false], screen, bloom, sprites: true, ..H2FrameFeatures::default() };
        let frame = h2_object_frame_with([0.0; 3], options, &features);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        let at = frame.stages.iter().position(|stage| stage.entry == H2_OBJECT_SPRITES).expect("a sprite stage");
        assert_eq!((names[at - 1], names[at + 1]), ("h2 shield damaged", "h2 bloom alpha clear"));
        assert!(frame.stages[at].depth_read_only);
        let without = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { sprites: false, ..features });
        assert!(!without.stages.iter().any(|stage| stage.entry == H2_OBJECT_SPRITES));
    }

    /// SW-H2CE: the particle systems draw first in the sprite pass
    /// (`draw_dx9_particles` before `draw_before_antennas`): after the
    /// shields, before the sprites, into the picture, the depth read only;
    /// the control: a frame without them has no particle stage.
    #[test]
    fn the_particles_draw_before_the_sprites() {
        use crate::render::render_transparents_halo2::H2_OBJECT_SPRITES;
        use crate::effects::effects::PARTICLES;
        let options = H2FrameOptions { default_lights: false, prt: false, self_shadow: false };
        let features = H2FrameFeatures { shields: [false, true], sprites: true, particles: true, ..H2FrameFeatures::default() };
        let frame = h2_object_frame_with([0.0; 3], options, &features);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        let at = names.iter().position(|name| *name == "particles").expect("a particle stage");
        assert_eq!(names[at - 1], "h2 overshield");
        assert_eq!(frame.stages[at + 1].entry, H2_OBJECT_SPRITES);
        let stage = &frame.stages[at];
        assert_eq!((stage.targets.color.as_slice(), stage.targets.depth, stage.select.tags, stage.depth_read_only), (&[TargetRef::Ldr][..], Some(TargetRef::Depth), PARTICLES, true));
        let without = h2_object_frame_with([0.0; 3], options, &H2FrameFeatures { particles: false, ..features });
        assert!(!without.stages.iter().any(|stage| stage.name == "particles"));
    }

    /// The scene's extra layers (SW-H2b): the self shadow's (the mask
    /// marking, the lightmap and PRT again testing, under the shadowed
    /// light), light 0 testing under the default lights, each gel light's
    /// three under a stand-in light, the bloom layers sorted where they
    /// replace the slots. The controls: none of them without their option.
    #[test]
    fn the_scene_builds_the_shadow_gel_and_bloom_layers() {
        let options = H2FrameOptions { default_lights: false, prt: true, self_shadow: true };
        let drawn = drawn_layers(options, false, DrawnExtras { gel_lights: 2, bloom: true, ..DrawnExtras::default() });
        let find = |entry: EntryName| *drawn.iter().find(|at| at.entry == entry).unwrap_or_else(|| panic!("no {entry:?}"));
        assert_eq!(find(SHADOW_MASK).stencil, stencil_mark());
        assert_eq!(find(SHADOW_CASTER).stencil, StencilKey::NONE);
        let relit = find(LIGHTMAP_SHADOWED);
        assert_eq!((relit.layer, relit.light, relit.stencil), (Dx9Layer::ObjectLightmap, LayerLight::Shadowed, stencil_equal()));
        assert_eq!(relit.initial_light(), Some(SHADOWED_LIGHT));
        assert_eq!(find(PRT_SHADOWED).layer, Dx9Layer::Prt);
        let gel = find(gel_light_entry(1, GelRole::Frustum).unwrap());
        assert_eq!((gel.layer, gel.light, gel.initial_light()), (Dx9Layer::LightFrustum, LayerLight::Gel { slot: 1 }, Some(SHADOWED_LIGHT)));
        assert_eq!(find(gel_light_entry(0, GelRole::Mask).unwrap()).layer, Dx9Layer::GelMask);
        assert_eq!((find(BLOOM_LAYER).kind, find(HOLOGRAM_BLOOM).layer), (LayerKind::Shield, Dx9Layer::HologramBloom));
        // The shadowed relighting is a replacing layer's twin, never its
        // stand-in: the readiness lookups find only the plain layer.
        assert_eq!(drawn.iter().filter(|at| at.layer == Dx9Layer::ObjectLightmap && at.light == LayerLight::None).count(), 1);
        let lit = drawn_layers(H2FrameOptions { default_lights: true, ..options }, false, DrawnExtras::default());
        let light = |entry: &'static str| lit.iter().find(|at| at.entry == EntryName(entry)).unwrap().stencil;
        assert_eq!((light("h2 light 0 diffuse"), light("h2 light 0 specular"), light("h2 light 1 diffuse")), (stencil_equal(), stencil_equal(), StencilKey::NONE));
        assert!(!lit.iter().any(|at| at.entry == LIGHTMAP_SHADOWED));
        let off = drawn_layers(H2FrameOptions { self_shadow: false, ..options }, false, DrawnExtras::default());
        assert!(off.iter().all(|at| at.stencil == StencilKey::NONE && at.entry != SHADOW_CASTER && at.entry != BLOOM_LAYER));
        assert!(!off.iter().any(|at| matches!(at.light, LayerLight::Gel { .. })));
        let camo = drawn_layers(options, true, DrawnExtras { gel_lights: 2, bloom: true, ..DrawnExtras::default() });
        assert!(!camo.iter().any(|at| at.entry == SHADOW_CASTER || matches!(at.light, LayerLight::Gel { .. })), "camo draws no shadow or light");
        assert!(camo.iter().any(|at| at.entry == BLOOM_LAYER), "the bloom blooms a camouflaged object too");
    }

}
