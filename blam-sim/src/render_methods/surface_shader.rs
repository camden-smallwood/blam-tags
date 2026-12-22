//! What a slot that names a shader draws with, in every game: the finished form
//! of the tag, the game's own stand-in for one that is empty or not there, or
//! why there is nothing.
//!
//! [`surface_shader`] is the only place that turns a reference into a shader.
//! Which form it is follows from the game and the group, and what each game
//! puts under a missing one stands in
//! [`MaterialRules`](crate::render_methods::material_rules::MaterialRules).

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::render_method::{AlphaBlendMode, DEFAULT_BITMAP, GlobalRenderMethodFlags, GlobalSortLayer, RenderMethodClass};
use blam_tags::{TagKey, TagLoadError, TagName, TagReferenceAt};

use crate::bitmaps::bitmap_images::{LodBias, Sampler};
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::halo1_shader::Halo1Shader;
use crate::render_methods::material_resolve::binding::SlotBitmap;
use crate::render_methods::material_resolve::slots::{SLOT_PARAMETERS, TextureSlot};
use crate::render_methods::material_resolve::textures::{DetailComposition, DetailFunction, MaterialTextures};
use crate::render_methods::render_method_definitions_halo2::Halo2Shader;
use crate::render_methods::render_method_forms::{
    BitmapUse, DecalKind, FinishedMaterial, FinishedParameter, FinishedRenderMethod, MethodBitmap, MethodPlace,
};
use crate::render_methods::render_method_options_halo1::CeDetailFunction;
use crate::render_methods::render_method_types::Gen3Value;
use crate::tag_files::Tags;
use crate::tag_files::tag_options_halo1::CeOption;

/// What one material slot of a model, BSP, decorator set or effect draws with.
#[derive(Debug, Clone)]
pub enum SurfaceShader {
    Method(Arc<FinishedRenderMethod>),
    Material(Arc<FinishedMaterial>),
    Halo1(Arc<Halo1Shader>),
    Halo2(Arc<Halo2Shader>),
    /// The shader could not be made, and the game has no stand-in for it: the
    /// slot draws nothing.
    Failed { shader: Option<TagKey>, why: Arc<str> },
}

/// What puts a part on a layer list and orders it there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceSort {
    /// Its parts go on the list of the transparents. Halo 2's opaque layers
    /// are drawn beside it ([`Halo2Shader::opaque_layers`]).
    pub transparent: bool,
    /// The game's own number, lowest first: Halo 3 to Halo 2 Anniversary by
    /// [`GlobalSortLayer`], Halo 2 0 to 3; Halo CE 0 for `draw before water`,
    /// 1 for water and 2 for the rest.
    pub layer: u8,
    /// Positive: farther, drawn earlier.
    pub offset: f32,
}

/// The shader a slot's reference draws with; `None` for an empty one.
///
/// What could not be made is noted once, but for an empty slot, which many
/// tags have on purpose.
pub fn surface_shader(tags: &Tags, slot: Option<TagReferenceAt<'_>>) -> SurfaceShader {
    let rules = tags.rules().materials;
    let named = slot.filter(|slot| !slot.name.is_empty());
    if let Some((replaced, drawn)) = rules.black_shader
        && named.is_none_or(|slot| TagName::new(slot.name) == TagName::new(replaced))
    {
        return finish(tags, tags.key((b"rmbk", drawn)));
    }
    match named {
        Some(slot) => finish(tags, tags.key(slot)),
        None => SurfaceShader::Failed { shader: None, why: "no shader is assigned".into() },
    }
}

/// The shader that stands in a struct of `tag` (a particle's, a decal's), or
/// `tag` itself. Its game puts no stand-in under one that is missing.
pub fn embedded_shader(tags: &Tags, tag: &TagKey, place: &MethodPlace) -> SurfaceShader {
    let made = match place {
        MethodPlace::Tag => shader_tag(tags, tag),
        MethodPlace::Embedded(_) if has_materials(tags.game()) => {
            tags.runtime::<FinishedMaterial>(tag, place).map(SurfaceShader::Material)
        }
        MethodPlace::Embedded(_) => tags.runtime::<FinishedRenderMethod>(tag, place).map(SurfaceShader::Method),
    };
    made.unwrap_or_else(|error| failed(tags, Some(tag.clone()), &error))
}

/// `key`'s shader, or the game's stand-in where that tag is not there.
fn finish(tags: &Tags, key: Result<TagKey, TagLoadError>) -> SurfaceShader {
    let key = match key {
        Ok(key) => key,
        Err(error) => return failed(tags, None, &error),
    };
    let error = match shader_tag(tags, &key) {
        Ok(shader) => return shader,
        Err(error) => error,
    };
    let stand_in = tags.rules().materials.missing_shader.and_then(|path| stand_in_group(tags.game(), key.group).map(|group| (group, path)));
    if let Some((group, path)) = stand_in
        && !matches!(error, TagLoadError::Cancelled)
        && !tags.exists(&key)
        && let Ok(shader) = tags.key((&group, path)).and_then(|stand_in| shader_tag(tags, &stand_in))
    {
        tags.note(format!("{error}; {path} is drawn in its place"));
        return shader;
    }
    failed(tags, Some(key), &error)
}

fn failed(tags: &Tags, shader: Option<TagKey>, error: &TagLoadError) -> SurfaceShader {
    let why: Arc<str> = error.to_string().into();
    if !matches!(error, TagLoadError::NoReference | TagLoadError::Cancelled) {
        tags.note(Arc::clone(&why));
    }
    SurfaceShader::Failed { shader, why }
}

/// Halo 4 and Halo 2 Anniversary put a `material` where the games before them
/// put a render method.
fn has_materials(game: Option<GameId>) -> bool {
    match game {
        Some(GameId::Halo4 | GameId::Halo2Amp) => true,
        Some(
            GameId::HaloCe
            | GameId::Halo2
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::CampaignEvolved
            | GameId::Halo5,
        )
        | None => false,
    }
}

/// The tag `key` as its game's shader.
fn shader_tag(tags: &Tags, key: &TagKey) -> Result<SurfaceShader, TagLoadError> {
    if key.group == u32::from_be_bytes(*b"mat ") {
        return tags.runtime::<FinishedMaterial>(key, &MethodPlace::Tag).map(SurfaceShader::Material);
    }
    match tags.game() {
        Some(GameId::HaloCe) => tags.runtime::<Halo1Shader>(key, &()).map(SurfaceShader::Halo1),
        Some(GameId::Halo2) => tags.runtime::<Halo2Shader>(key, &()).map(SurfaceShader::Halo2),
        Some(
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5,
        )
        | None => tags.runtime::<FinishedRenderMethod>(key, &MethodPlace::Tag).map(SurfaceShader::Method),
    }
}

/// The group the stand-in for a missing `group` is loaded from; `None` for one
/// whose place stays empty. Halo 3 (`0x1408070C0`) and ODST (`0x140890570`)
/// give every kind of surface shader the same `shader`. What they give a
/// terrain, a water or a decal is not known.
fn stand_in_group(game: Option<GameId>, group: u32) -> Option<[u8; 4]> {
    if game == Some(GameId::Halo2) {
        return Some(*b"shad");
    }
    match RenderMethodClass::from_group_tag(group.to_be_bytes())? {
        RenderMethodClass::Shader
        | RenderMethodClass::Black
        | RenderMethodClass::Custom
        | RenderMethodClass::Halogram
        | RenderMethodClass::Foliage
        | RenderMethodClass::Skin
        | RenderMethodClass::Cortana
        | RenderMethodClass::Screen => Some(*b"rmsh"),
        RenderMethodClass::Base
        | RenderMethodClass::Terrain
        | RenderMethodClass::Water
        | RenderMethodClass::Decal
        | RenderMethodClass::Beam
        | RenderMethodClass::LightVolume
        | RenderMethodClass::Particle
        | RenderMethodClass::Contrail
        | RenderMethodClass::Glass
        | RenderMethodClass::Mux
        | RenderMethodClass::MuxMaterial
        | RenderMethodClass::Fur
        | RenderMethodClass::FurStencil
        | RenderMethodClass::Waterfall
        | RenderMethodClass::Other(_) => None,
    }
}

/// Halo CE's sort layers (`rasterizer_transparent_geometry_draw`'s order, MCC
/// `0x83D720`): `draw before water`, water, then the rest far to near.
const HALO1_BEFORE_WATER: u8 = 0;
const HALO1_WATER: u8 = 1;
const HALO1_REST: u8 = 2;

impl SurfaceShader {
    /// Everything that decides which layer list a part is on, without building
    /// a material.
    pub fn sort(&self) -> SurfaceSort {
        match self {
            Self::Method(form) => SurfaceSort {
                // A decal ahead of the lights blends into the surface.
                transparent: form.blend != AlphaBlendMode::Opaque && form.decal != Some(DecalKind::PreLighting),
                layer: form.sort_layer as u8,
                offset: 0.0,
            },
            Self::Material(form) => SurfaceSort {
                transparent: form.submit.scene_blend() != AlphaBlendMode::Opaque && form.decal() != Some(DecalKind::PreLighting)
                    || form.submit.draws_opaque_among_transparents(),
                layer: form.submit.sort_layer() as u8,
                offset: form.submit.sort_offset(),
            },
            Self::Halo1(form) => SurfaceSort {
                transparent: match &**form {
                    Halo1Shader::Environment(_) | Halo1Shader::Model(_) => false,
                    Halo1Shader::TransparentGeneric(_)
                    | Halo1Shader::TransparentChicago(_)
                    | Halo1Shader::TransparentChicagoExtended(_)
                    | Halo1Shader::Water(_)
                    | Halo1Shader::Glass(_)
                    | Halo1Shader::Meter(_)
                    | Halo1Shader::Plasma(_) => true,
                },
                layer: halo1_layer(form),
                offset: 0.0,
            },
            Self::Halo2(form) => SurfaceSort { transparent: form.transparent(), layer: form.sort_layer, offset: 0.0 },
            Self::Failed { .. } => SurfaceSort { transparent: false, layer: GlobalSortLayer::Normal as u8, offset: 0.0 },
        }
    }

    /// What of it did not load, one line each. Nothing for one that failed as a
    /// whole, which says why itself.
    pub fn missing(&self) -> &[Arc<str>] {
        match self {
            Self::Method(form) => &form.missing,
            Self::Material(form) => &form.missing,
            Self::Halo1(form) => form.missing(),
            Self::Halo2(form) => &form.missing,
            Self::Failed { .. } => &[],
        }
    }

    /// Its bitmaps by role, for the plain picture and the light sampler's
    /// albedo.
    pub fn slots(&self) -> MaterialTextures {
        match self {
            Self::Method(form) => method_slots(form),
            Self::Material(form) => material_slots(form),
            Self::Halo1(form) => halo1_slots(form),
            Self::Halo2(form) => halo2_slots(form),
            Self::Failed { why, .. } => MaterialTextures::failed(&**why),
        }
    }
}

fn halo1_layer(form: &Halo1Shader) -> u8 {
    let before_water = match form {
        Halo1Shader::TransparentGeneric(shader) => shader.transparent.draw_before_water,
        Halo1Shader::TransparentChicago(shader) | Halo1Shader::TransparentChicagoExtended(shader) => shader.transparent.draw_before_water,
        Halo1Shader::Water(_) => return HALO1_WATER,
        Halo1Shader::Environment(_)
        | Halo1Shader::Model(_)
        | Halo1Shader::Glass(_)
        | Halo1Shader::Meter(_)
        | Halo1Shader::Plasma(_) => false,
    };
    if before_water { HALO1_BEFORE_WATER } else { HALO1_REST }
}

// ------------------------------------------------ slots

/// `map` as a slot has it. `None` for one that shows no bitmap of the shader's
/// own: an empty one, the plain white of an option's default, or a picture of
/// the frame.
fn slot(map: &MethodBitmap, scale: [f32; 2]) -> Option<SlotBitmap> {
    match &map.bitmap {
        BitmapUse::Tag(bitmap) | BitmapUse::Missing(bitmap) if bitmap.name.as_str() != DEFAULT_BITMAP => {
            Some(SlotBitmap { map: map.clone(), scale })
        }
        BitmapUse::Tag(_) | BitmapUse::Missing(_) | BitmapUse::Empty(_) | BitmapUse::Extern(_) => None,
    }
}

/// A parameter's bitmap, tiled by its transform at rest.
fn parameter_slot(parameter: &FinishedParameter) -> Option<SlotBitmap> {
    let scale = match parameter.value {
        Gen3Value::Floats([x, y, ..]) => [x, y],
        Gen3Value::Integer(_) | Gen3Value::FloatArray(_) => [1.0, 1.0],
    };
    slot(parameter.bitmap.as_ref()?, scale)
}

fn method_slots(form: &FinishedRenderMethod) -> MaterialTextures {
    let mut textures = MaterialTextures {
        shield_only: form.method.flags.contains(GlobalRenderMethodFlags::OnlyRenderForShields),
        never_shield: form.method.flags.contains(GlobalRenderMethodFlags::NeverRenderForShields),
        ..Default::default()
    };
    for (at, name) in SLOT_PARAMETERS {
        textures.set(at, form.parameter(name).and_then(parameter_slot));
    }
    // Foliage is the one family whose base alpha is coverage: leaves are
    // authored as cutouts in the base map, and the shader often names no
    // `alpha_test_map` at all. Everywhere else a base map's alpha carries a
    // mask, usually the specular one.
    if form.method.class == RenderMethodClass::Foliage {
        textures.alpha_test_from_base();
    }
    textures
}

/// A Halo 4 material shows its `color_map` alone: its shaders are written one
/// by one, and no other name means the same in all of them.
fn material_slots(form: &FinishedMaterial) -> MaterialTextures {
    let mut textures = MaterialTextures::default();
    textures.set(TextureSlot::Base, form.parameter("color_map").and_then(parameter_slot));
    textures
}

/// Halo CE's `ShaderModel` in the kit's `fx/model_common.h`, which draws a
/// `shader_environment` on a model as well, without a mask. The transparent
/// shaders have no such roles: they bind no slot.
fn halo1_slots(form: &Halo1Shader) -> MaterialTextures {
    let map = |bitmap: &BitmapUse, scale: [f32; 2]| slot(&wrapped(bitmap.clone()), scale);
    let mut textures = MaterialTextures::default();
    match form {
        Halo1Shader::Model(shader) => {
            let [u, v] = shader.map_scale;
            textures.set(TextureSlot::Base, map(&shader.base_map, shader.map_scale));
            textures.set(TextureSlot::Multipurpose, map(&shader.multipurpose_map, shader.map_scale));
            let [detail_u, detail_v] = shader.detail_scale;
            textures.set(TextureSlot::Detail, map(&shader.detail_map, [u * detail_u, v * detail_v]));
            textures.detail = DetailComposition {
                function: halo1_detail(shader.detail_function),
                mask: shader.detail_mask.number() as u8,
                xbox_channel_order: shader.multipurpose_xbox_order,
            };
            if !shader.not_alpha_tested && !shader.alpha_blended_decal {
                textures.alpha_test_from_base();
            }
        }
        Halo1Shader::Environment(shader) => {
            textures.set(TextureSlot::Base, map(&shader.base_map, [1.0; 2]));
            textures.set(TextureSlot::Detail, map(&shader.primary_detail.bitmap, [shader.primary_detail.scale; 2]));
            textures.detail = DetailComposition { function: halo1_detail(shader.detail_function), ..Default::default() };
            if shader.alpha_tested {
                textures.set(TextureSlot::AlphaTest, map(&shader.bump_map.bitmap, [1.0; 2]));
            }
        }
        Halo1Shader::TransparentGeneric(_)
        | Halo1Shader::TransparentChicago(_)
        | Halo1Shader::TransparentChicagoExtended(_)
        | Halo1Shader::Water(_)
        | Halo1Shader::Glass(_)
        | Halo1Shader::Meter(_)
        | Halo1Shader::Plasma(_) => {}
    }
    if textures.slots.iter().all(Option::is_none) {
        textures.error = Some("the shader names no base or detail map".to_owned());
    }
    textures
}

fn halo1_detail(function: CeDetailFunction) -> DetailFunction {
    match function {
        CeDetailFunction::DoubleBiasedMultiply => DetailFunction::BiasedMultiply,
        CeDetailFunction::Multiply => DetailFunction::Multiply,
        CeDetailFunction::DoubleBiasedAdd => DetailFunction::BiasedAdd,
    }
}

/// Halo 2's shaders name their bitmaps as Halo 3's do.
fn halo2_slots(form: &Halo2Shader) -> MaterialTextures {
    let mut textures = MaterialTextures {
        // Halo 2 combines the stored values, as every engine before sRGB did.
        detail: DetailComposition { function: DetailFunction::BiasedMultiply, ..Default::default() },
        ..Default::default()
    };
    for (at, name) in SLOT_PARAMETERS {
        let found = form.bitmap(name).and_then(|(path, scale)| {
            let bitmap = TagKey { store: form.template.store, group: u32::from_be_bytes(*b"bitm"), name: TagName::new(path) };
            slot(&wrapped(BitmapUse::Tag(bitmap)), scale)
        });
        textures.set(at, found);
    }
    // A template that tests alpha and has no `alpha_test_map` can only cut out
    // on the base map's. A transparent pass tests against 0 to skip what it
    // would not change.
    let cuts_out = form.levels.first().is_some_and(|level| {
        Dx9Layer::ALL
            .into_iter()
            .filter(|layer| !matches!(layer, Dx9Layer::Transparent | Dx9Layer::ActiveCamo))
            .flat_map(|layer| &level.layers[layer as usize])
            .any(|pass| pass.alpha_test.is_some())
    });
    if cuts_out {
        textures.alpha_test_from_base();
    }
    textures
}

/// The first image of `bitmap` as Halo CE and Halo 2 sample a surface's maps:
/// tiled, whatever the shader is.
fn wrapped(bitmap: BitmapUse) -> MethodBitmap {
    use blam_tags::render_method::{BitmapAddressMode::Wrap, BitmapFilterMode::Trilinear};
    let sampler = Sampler { address: [Wrap; 2], address_w: Wrap, filter: Trilinear, mips: [None, None] };
    MethodBitmap { bitmap, image: 0, sampler, lod_bias: LodBias::NONE }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::kit;

    fn at(group: [u8; 4], name: &str) -> Option<TagReferenceAt<'_>> {
        Some(TagReferenceAt { group: u32::from_be_bytes(group), name })
    }

    /// ODST's city names `z_black.shader`, which its kit does not have, and
    /// draws `rasterizer\black` there, as it does for an empty slot. A shader
    /// that is there stays itself.
    #[test]
    fn odst_draws_its_black_shader_for_z_black_and_for_nothing() {
        let Some(kit) = kit(GameId::Halo3Odst) else { return };
        let tags = kit.tags();
        let class = |slot| match surface_shader(&tags, slot) {
            SurfaceShader::Method(form) => form.method.class,
            other => panic!("{other:?}"),
        };
        assert_eq!(class(at(*b"rmsh", r"levels\atlas\shared\default\shaders\z_black")), RenderMethodClass::Black);
        assert_eq!(class(None), RenderMethodClass::Black);
        assert_eq!(class(at(*b"rmsh", r"levels\atlas\shared\default\shaders\d_blank_screens")), RenderMethodClass::Shader);
        assert!(tags.report().notes().is_empty(), "{:?}", tags.report().notes());
    }

    /// A shader that is not there draws `shaders\invalid`, with one note. An
    /// empty slot is no missing shader, and a terrain's place stays empty.
    #[test]
    fn halo_3_draws_its_invalid_shader_for_a_missing_one() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let SurfaceShader::Method(invalid) = surface_shader(&tags, at(*b"rmsh", r"shaders\invalid")) else { panic!("the kit has it") };
        let SurfaceShader::Method(missing) = surface_shader(&tags, at(*b"rmhg", r"no\such\shader")) else { panic!("it has a stand-in") };
        assert!(Arc::ptr_eq(&invalid, &missing));
        assert_eq!(tags.report().notes().len(), 1);
        assert!(matches!(surface_shader(&tags, None), SurfaceShader::Failed { shader: None, .. }));
        assert_eq!(tags.report().notes().len(), 1, "an empty slot is nothing to note");
        let terrain = surface_shader(&tags, at(*b"rmtr", r"no\such\terrain"));
        assert!(matches!(&terrain, SurfaceShader::Failed { shader: Some(_), .. }));
        assert!(!terrain.sort().transparent && terrain.slots().error.is_some());
    }

    #[test]
    fn halo_ce_slots_are_the_model_shaders_maps() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        // The cyborg's armor: every map, its detail masked by the reflection
        // channel in Xbox order, tiled ten times, alpha tested on the base.
        let armor = surface_shader(&tags, at(*b"soso", r"characters\cyborg\shaders\armor"));
        let slots = armor.slots();
        assert_eq!(slots.error, None);
        assert!(slots.get(TextureSlot::Base).is_some() && slots.get(TextureSlot::Multipurpose).is_some());
        assert_eq!(slots.detail, DetailComposition { function: DetailFunction::BiasedMultiply, mask: 2, xbox_channel_order: true });
        // `detail map v-scale` is 0 in the tag, which means 1.
        assert_eq!(slots.get(TextureSlot::Detail).map(|map| map.scale), Some([10.0, 10.0]));
        assert!(slots.get(TextureSlot::AlphaTest).is_some() && slots.get(TextureSlot::Bump).is_none());
        assert!(!armor.sort().transparent);

        // `not alpha-tested`.
        let metal = surface_shader(&tags, at(*b"soso", r"scenery\c_metalwide\shaders\c_metal")).slots();
        assert!(metal.get(TextureSlot::Base).is_some() && metal.get(TextureSlot::AlphaTest).is_none());

        // An environment shader tests its bump map's alpha.
        let teleporter = surface_shader(&tags, at(*b"senv", r"scenery\teleporter_base\shaders\teleporter_base")).slots();
        assert!(teleporter.get(TextureSlot::Base).is_some() && teleporter.get(TextureSlot::AlphaTest).is_some());
        assert_eq!(teleporter.detail.mask, 0);

        // The kit's own name of the group `smet`, Halo 4's `structure_meta`.
        let meter = surface_shader(&tags, at(*b"smet", r"vehicles\warthog\shaders\meter engine"));
        assert!(matches!(&meter, SurfaceShader::Halo1(form) if matches!(&**form, Halo1Shader::Meter(_))), "{meter:?}");
        assert_eq!(meter.sort(), SurfaceSort { transparent: true, layer: 2, offset: 0.0 });
    }

    /// The chief's detail tiling is a `bitmap scale x` and `y` of 9; his
    /// template would give 16.
    #[test]
    fn halo_2_slots_take_the_shaders_values_over_its_templates() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let chief = surface_shader(&kit.tags(), at(*b"shad", r"objects\characters\masterchief\shaders\masterchief"));
        let slots = chief.slots();
        assert_eq!(slots.get(TextureSlot::Detail).map(|map| map.scale), Some([9.0, 9.0]));
        assert_eq!(slots.get(TextureSlot::Base).map(|map| map.scale), Some([1.0, 1.0]));
        assert!(slots.get(TextureSlot::Bump).is_some());
        assert_eq!(slots.detail.function, DetailFunction::BiasedMultiply);
        assert!(slots.get(TextureSlot::AlphaTest).is_none(), "its template does not test alpha");
        assert!(!chief.sort().transparent);
    }
}
