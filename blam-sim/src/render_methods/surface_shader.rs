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
use blam_tags::render_method::{AlphaBlendMode, GlobalRenderMethodFlags, GlobalSortLayer, RenderMethodClass};
use blam_tags::{TagKey, TagLoadError, TagName, TagReferenceAt};

use crate::bitmaps::bitmap_images::{LodBias, Sampler};
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::halo1_shader::Halo1Shader;
use crate::render_methods::material_resolve::binding::SlotBitmap;
use crate::render_methods::material_resolve::slots::{MATERIAL_SLOT_PARAMETERS, SLOT_PARAMETERS, TextureSlot};
use crate::render_methods::material_resolve::textures::{DetailComposition, DetailFunction, MaterialTextures};
use crate::render_methods::render_method_definitions_halo2::Halo2Shader;
use crate::render_methods::render_method_forms::{
    BitmapUse, DecalKind, FinishedMaterial, FinishedParameter, FinishedRenderMethod, MethodBitmap, MethodPlace, Reading, SlotMaterial,
    SlotRenderMethod, is_default_white,
};
use crate::render_methods::render_method_options_halo1::CeDetailFunction;
use crate::render_methods::render_method_types::Gen3Value;
use crate::tag_files::Tags;
use crate::tag_files::tag_options_halo1::CeOption;

/// The group of Halo 4's and Halo 2 Anniversary's `material`.
const MATERIAL: u32 = u32::from_be_bytes(*b"mat ");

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
    read_shader(tags, slot, Reading::Whole)
}

/// [`surface_shader`] as the plain look reads it: its sort and its texture
/// slots ([`SurfaceShader::slots`]) are as `surface_shader`'s, but a Halo 3,
/// ODST or Reach render method finishes only the parameters of the slots
/// ([`SlotRenderMethod`]), and so does a Halo 4 or Halo 2 Anniversary
/// material ([`SlotMaterial`]): no bitmap the plain look does not draw is
/// read. Every other form is the whole one.
pub fn surface_slots(tags: &Tags, slot: Option<TagReferenceAt<'_>>) -> SurfaceShader {
    read_shader(tags, slot, Reading::Slots)
}

fn read_shader(tags: &Tags, slot: Option<TagReferenceAt<'_>>, reading: Reading) -> SurfaceShader {
    let rules = tags.rules().materials;
    let named = slot.filter(|slot| !slot.name.is_empty());
    if let Some((replaced, drawn)) = rules.black_shader
        && named.is_none_or(|slot| TagName::new(slot.name) == TagName::new(replaced))
    {
        return finish(tags, tags.key((b"rmbk", drawn)), reading);
    }
    match named {
        Some(slot) => finish(tags, tags.key(slot), reading),
        None => SurfaceShader::Failed { shader: None, why: "no shader is assigned".into() },
    }
}

/// [`surface_shader`] for a material slot of a model or a structure, where
/// Halo 4 and Halo 2 Anniversary fill what is empty or missing
/// ([`MaterialRules::missing_material`]).
///
/// [`MaterialRules::missing_material`]: crate::render_methods::material_rules::MaterialRules::missing_material
pub fn geometry_shader(tags: &Tags, slot: Option<TagReferenceAt<'_>>) -> SurfaceShader {
    let Some(path) = tags.rules().materials.missing_material else { return surface_shader(tags, slot) };
    let named = slot.filter(|slot| !slot.name.is_empty());
    let mut failed = None;
    if let Some(slot) = named {
        // A render method gives way to the material of the same name.
        let material = TagReferenceAt { group: MATERIAL, name: slot.name };
        for slot in [material, slot] {
            if tags.exists(slot) {
                let shader = surface_shader(tags, Some(slot));
                // Halo 4 `0x140BFA110` checks the material it settled on
                // (`0x140BFA2E6`) and puts `shaders\missing` in the place of
                // one that is "missing or invalid" (`0x140BFA392`): a material
                // that is there but can't be read too. A render method is
                // kept as it is.
                if slot.group != MATERIAL || !matches!(shader, SurfaceShader::Failed { .. }) {
                    return shader;
                }
                failed = Some(shader);
                break;
            }
        }
    }
    let stand_in = (b"mat ", path);
    if !tags.exists(stand_in) {
        return failed.unwrap_or_else(|| surface_shader(tags, slot));
    }
    if let Some(slot) = named {
        let why = if failed.is_some() { "can't be read" } else { "is not there" };
        tags.note(format!("{} {why}; {path} is drawn in its place", slot.name));
    }
    finish(tags, tags.key(stand_in), Reading::Whole)
}

/// The shader that stands in a struct of `tag` (a particle's, a decal's), or
/// `tag` itself. Its game puts no stand-in under one that is missing.
pub fn embedded_shader(tags: &Tags, tag: &TagKey, place: &MethodPlace) -> SurfaceShader {
    let made = match place {
        MethodPlace::Tag => shader_tag(tags, tag, Reading::Whole),
        MethodPlace::Embedded(_) if has_materials(tags.game()) => {
            tags.runtime::<FinishedMaterial>(tag, place).map(SurfaceShader::Material)
        }
        MethodPlace::Embedded(_) => tags.runtime::<FinishedRenderMethod>(tag, place).map(SurfaceShader::Method),
    };
    made.unwrap_or_else(|error| failed(tags, Some(tag.clone()), &error))
}

/// `key`'s shader, or the game's stand-in where that tag is not there.
fn finish(tags: &Tags, key: Result<TagKey, TagLoadError>, reading: Reading) -> SurfaceShader {
    let key = match key {
        Ok(key) => key,
        Err(error) => return failed(tags, None, &error),
    };
    let error = match shader_tag(tags, &key, reading) {
        Ok(shader) => return shader,
        Err(error) => error,
    };
    if let Some(path) = tags.rules().materials.missing_shader
        && has_stand_in(tags.game(), key.group)
        && (!tags.exists(&key) || matches!(error, TagLoadError::Unreadable { .. }))
        && !matches!(error, TagLoadError::Cancelled)
        && let Ok(shader) = tags.key(TagReferenceAt { group: key.group, name: path }).and_then(|stand_in| shader_tag(tags, &stand_in, reading))
    {
        tags.note(format!("{error}; {path} is drawn in its place"));
        return shader;
    }
    failed(tags, Some(key), &error)
}

/// The game's stand-in for `shader`, a shader that loaded but whose material
/// we could not make (its translation or its build failed). The game's
/// programs ship compiled, so it has no such failure; its nearest is a tag it
/// can't load, and that draws the stand-in of the tag's group by the same rule
/// as [`surface_shader`]'s. `None` where the game (Halo CE) or the group has
/// none, where `shader` is that stand-in already, or where the kit has no
/// readable one.
///
/// A `material` stands as [`MaterialRules::missing_material`], the one rule of
/// [`geometry_shader`] for a material that is missing or can't be read (Halo 4
/// `0x140BFA110`). Halo 2 Anniversary's kit has no `shaders\missing`, so there
/// the part keeps its empty slot.
///
/// [`MaterialRules::missing_material`]: crate::render_methods::material_rules::MaterialRules::missing_material
pub fn made_stand_in(tags: &Tags, shader: &TagKey) -> Option<SurfaceShader> {
    let path = made_stand_in_name(tags, shader.group)?;
    if shader.name == TagName::new(path) {
        return None;
    }
    let stand_in = tags.key(TagReferenceAt { group: shader.group, name: path }).ok()?;
    shader_tag(tags, &stand_in, Reading::Whole).ok()
}

/// The name [`made_stand_in`] loads for a shader of `group`, in its group.
pub fn made_stand_in_name(tags: &Tags, group: u32) -> Option<&'static str> {
    let rules = tags.rules().materials;
    if group == MATERIAL {
        return rules.missing_material;
    }
    rules.missing_shader.filter(|_| has_stand_in(tags.game(), group))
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
            | GameId::Halo5
            | GameId::HaloCeSpeartest,
        )
        | None => false,
    }
}

/// The tag `key` as its game's shader.
fn shader_tag(tags: &Tags, key: &TagKey, reading: Reading) -> Result<SurfaceShader, TagLoadError> {
    if key.group == MATERIAL {
        return match reading {
            Reading::Whole => tags.runtime::<FinishedMaterial>(key, &MethodPlace::Tag).map(SurfaceShader::Material),
            Reading::Slots => tags.runtime::<SlotMaterial>(key, &MethodPlace::Tag).map(|form| SurfaceShader::Material(Arc::clone(&form.0))),
        };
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
            | GameId::Halo5
            | GameId::HaloCeSpeartest,
        )
        | None => match reading {
            Reading::Whole => tags.runtime::<FinishedRenderMethod>(key, &MethodPlace::Tag).map(SurfaceShader::Method),
            Reading::Slots => tags.runtime::<SlotRenderMethod>(key, &MethodPlace::Tag).map(|form| SurfaceShader::Method(Arc::clone(&form.0))),
        },
    }
}

/// Whether the game's loader puts a stand-in under a shader of `group`: the
/// groups whose definition has the hook of [`MaterialRules::missing_shader`].
/// The stand-in is loaded from the group that was asked for, so a kit without
/// a `shaders\\invalid` of that group still leaves the place empty.
///
/// [`MaterialRules::missing_shader`]: crate::render_methods::material_rules::MaterialRules::missing_shader
fn has_stand_in(game: Option<GameId>, group: u32) -> bool {
    if game == Some(GameId::Halo2) {
        return group == u32::from_be_bytes(*b"shad");
    }
    let Some(class) = RenderMethodClass::from_group_tag(group.to_be_bytes()) else { return false };
    match class {
        RenderMethodClass::Shader
        | RenderMethodClass::Custom
        | RenderMethodClass::Halogram
        | RenderMethodClass::Foliage
        | RenderMethodClass::Skin
        | RenderMethodClass::Cortana => true,
        RenderMethodClass::Black => game == Some(GameId::Halo3Odst),
        RenderMethodClass::Screen => game != Some(GameId::Halo3),
        // Reach and later.
        RenderMethodClass::Fur | RenderMethodClass::FurStencil | RenderMethodClass::Glass | RenderMethodClass::MuxMaterial => true,
        RenderMethodClass::Base
        | RenderMethodClass::Terrain
        | RenderMethodClass::Water
        | RenderMethodClass::Decal
        | RenderMethodClass::Beam
        | RenderMethodClass::LightVolume
        | RenderMethodClass::Particle
        | RenderMethodClass::Contrail
        | RenderMethodClass::Mux
        | RenderMethodClass::Waterfall
        | RenderMethodClass::Other(_) => false,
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
        BitmapUse::Tag(bitmap) | BitmapUse::Missing(bitmap) if !is_default_white(bitmap) => {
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

fn material_slots(form: &FinishedMaterial) -> MaterialTextures {
    let mut textures = MaterialTextures::default();
    for (at, name) in MATERIAL_SLOT_PARAMETERS {
        textures.set(at, form.parameter(name).and_then(parameter_slot));
    }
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

    /// A shader that is not there draws `shaders\invalid` of its own group, with
    /// one note. The kit has that only as a `shader`. An empty slot is no missing
    /// shader, and a terrain has no stand-in.
    #[test]
    fn halo_3_draws_its_invalid_shader_for_a_missing_one() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let SurfaceShader::Method(invalid) = surface_shader(&tags, at(*b"rmsh", r"shaders\invalid")) else { panic!("the kit has it") };
        let SurfaceShader::Method(missing) = surface_shader(&tags, at(*b"rmsh", r"no\such\shader")) else { panic!("it has a stand-in") };
        assert!(Arc::ptr_eq(&invalid, &missing));
        assert_eq!(tags.report().notes().len(), 1);
        assert!(matches!(surface_shader(&tags, None), SurfaceShader::Failed { shader: None, .. }));
        assert_eq!(tags.report().notes().len(), 1, "an empty slot is nothing to note");
        let halogram = surface_shader(&tags, at(*b"rmhg", r"no\such\halogram"));
        assert!(matches!(&halogram, SurfaceShader::Failed { shader: Some(_), .. }));
        let terrain = surface_shader(&tags, at(*b"rmtr", r"no\such\terrain"));
        assert!(matches!(&terrain, SurfaceShader::Failed { shader: Some(_), .. }));
        assert!(!terrain.sort().transparent && terrain.slots().error.is_some());
    }

    /// A shader that loads but whose material can't be made stands as its
    /// game's stand-in for its group, by the rule of an unreadable one: Halo 2
    /// to Reach `shaders\invalid`; that one itself has none, a terrain has
    /// none, and Halo CE has none at all.
    #[test]
    fn a_shader_that_cant_be_made_stands_as_its_games_stand_in() {
        let cases = [
            (GameId::Halo2, *b"shad", r"objects\characters\jackal\shaders\jackal_legs"),
            (GameId::Halo3, *b"rmsh", r"objects\characters\masterchief\shaders\efp_mp_arms_metal"),
            (GameId::Halo3Odst, *b"rmsh", r"levels\atlas\shared\default\shaders\d_blank_screens"),
            (GameId::HaloReach, *b"rmsh", r"objects\characters\spartans\shaders\spartan_armor"),
        ];
        for (game, group, name) in cases {
            let Some(kit) = kit(game) else { continue };
            let tags = kit.tags();
            let key = |group: [u8; 4], name: &str| tags.key(at(group, name).unwrap()).unwrap();
            let invalid = surface_shader(&tags, at(group, r"shaders\invalid"));
            let made = made_stand_in(&tags, &key(group, name));
            match (&invalid, &made) {
                (SurfaceShader::Halo2(invalid), Some(SurfaceShader::Halo2(made))) => assert!(Arc::ptr_eq(invalid, made)),
                (SurfaceShader::Method(invalid), Some(SurfaceShader::Method(made))) => assert!(Arc::ptr_eq(invalid, made)),
                other => panic!("{game:?}: {other:?}"),
            }
            assert!(made_stand_in(&tags, &key(group, r"shaders\invalid")).is_none(), "{game:?}");
            if game != GameId::Halo2 {
                assert!(made_stand_in(&tags, &key(*b"rmtr", r"no\such\terrain")).is_none(), "{game:?}");
            }
        }
        if let Some(kit) = kit(GameId::HaloCe) {
            let tags = kit.tags();
            let key = tags.key(at(*b"soso", r"vehicles\warthog\shaders\decal buttons").unwrap()).unwrap();
            assert!(made_stand_in(&tags, &key).is_none());
        }
    }

    #[test]
    fn reach_draws_its_invalid_shader_for_a_missing_one() {
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let SurfaceShader::Method(invalid) = surface_shader(&tags, at(*b"rmsh", r"shaders\invalid")) else { panic!("the kit has it") };
        let SurfaceShader::Method(missing) = surface_shader(&tags, at(*b"rmsh", r"no\such\shader")) else { panic!("it has a stand-in") };
        assert!(Arc::ptr_eq(&invalid, &missing));
    }

    /// The empty slot of a model too, but not that of an effect.
    #[test]
    fn halo_4_models_draw_the_missing_material() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let SurfaceShader::Material(there) = surface_shader(&tags, at(*b"mat ", r"shaders\missing")) else { panic!("the kit has it") };
        for slot in [None, at(*b"mat ", ""), at(*b"mat ", r"no\such\material"), at(*b"rmsh", r"no\such\shader")] {
            let SurfaceShader::Material(drawn) = geometry_shader(&tags, slot) else { panic!("{slot:?} has a stand-in") };
            assert!(Arc::ptr_eq(&there, &drawn));
        }
        assert!(matches!(surface_shader(&tags, at(*b"mat ", r"no\such\material")), SurfaceShader::Failed { .. }));
        assert!(matches!(geometry_shader(&tags, at(*b"rmsh", r"shaders\invalid")), SurfaceShader::Material(_)), "the material of its name");
    }

    /// A material that loads but that we fail to make stands as the one Halo 4
    /// draws for a material that is missing or can't be read (`0x140BFA110`):
    /// `shaders\missing`, never its own stand-in. Halo 2 Anniversary's kit has
    /// no such tag, and the slot stays empty.
    #[test]
    fn a_material_that_cant_be_made_stands_as_the_missing_material() {
        let name = r"objects\characters\storm_cortana\materials\storm_cortana_default\storm_cortana_default_body";
        if let Some(kit) = kit(GameId::Halo4) {
            let tags = kit.tags();
            let key = |name: &str| tags.key(at(*b"mat ", name).unwrap()).unwrap();
            let SurfaceShader::Material(missing) = surface_shader(&tags, at(*b"mat ", r"shaders\missing")) else { panic!("the kit has it") };
            let Some(SurfaceShader::Material(made)) = made_stand_in(&tags, &key(name)) else { panic!("a material has a stand-in") };
            assert!(Arc::ptr_eq(&missing, &made));
            assert_eq!(made_stand_in_name(&tags, MATERIAL), Some(r"shaders\missing"));
            assert!(made_stand_in(&tags, &key(r"shaders\missing")).is_none());
        }
        if let Some(kit) = kit(GameId::Halo2Amp) {
            let tags = kit.tags();
            assert!(!tags.exists((b"mat ", r"shaders\missing")));
            let key = tags.key(at(*b"mat ", r"no\such\material").unwrap()).unwrap();
            assert!(made_stand_in(&tags, &key).is_none());
            assert!(matches!(geometry_shader(&tags, None), SurfaceShader::Failed { shader: None, .. }));
        }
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

    /// The slots of every material of the render model the `.model` at
    /// `model` names, in material order.
    fn model_slots(tags: &Tags, model: &str) -> Vec<MaterialTextures> {
        let model = tags.tag((b"hlmt", model)).unwrap_or_else(|error| panic!("{model}: {error}"));
        let render = model.root().reference("render model").expect("the model names its render model");
        let render = tags.tag(render).unwrap_or_else(|error| panic!("{error}"));
        render.root().elements("materials").iter().map(|material| surface_shader(tags, material.reference("render method")).slots()).collect()
    }

    /// The plain look of a Halo 4 or Halo 2 Anniversary material sorts it and
    /// fills its slots as the game's own form does, and of the bitmaps it names
    /// reads only those in the slots. The control: the game's form reads more.
    #[test]
    fn a_materials_slots_read_only_the_bitmaps_they_show() {
        let cases = [
            (GameId::Halo4, r"objects\weapons\pistol\storm_magnum\storm_magnum"),
            (GameId::Halo2Amp, r"objects\weapons\h2a_battle_rifle\h2a_br"),
        ];
        for (game, model) in cases {
            let Some(kit) = kit(game) else { continue };
            let render = kit.tags().tag((b"mode", model)).unwrap_or_else(|error| panic!("{error}"));
            // Each shader's sort and slots, and every bitmap that was asked for.
            let read = |shader: fn(&Tags, Option<TagReferenceAt<'_>>) -> SurfaceShader| {
                let tags = kit.tags();
                let mut looks = Vec::new();
                for material in render.root().elements("materials").iter() {
                    let shader = shader(&tags, material.reference("render method"));
                    assert!(matches!(shader, SurfaceShader::Material(_)), "{model}: {shader:?}");
                    looks.push((shader.sort(), shader.slots()));
                }
                let reads = tags.finish();
                let bitmaps: Vec<TagKey> = reads.iter().map(|(tag, _)| tag).filter(|tag| tag.group == u32::from_be_bytes(*b"bitm")).cloned().collect();
                (looks, bitmaps)
            };
            let (plain, plain_reads) = read(surface_slots);
            let (whole, whole_reads) = read(surface_shader);
            assert!(!plain.is_empty(), "{model} has no materials");
            assert_eq!(plain, whole, "{model}");
            let shown: Vec<&TagKey> = plain
                .iter()
                .flat_map(|(_, textures)| textures.slots.iter().flatten())
                .filter_map(|slot| match &slot.map.bitmap {
                    BitmapUse::Tag(bitmap) | BitmapUse::Missing(bitmap) => Some(bitmap),
                    BitmapUse::Empty(_) | BitmapUse::Extern(_) => None,
                })
                .collect();
            assert!(!shown.is_empty(), "{model}: no material shows a color map");
            let undrawn: Vec<&TagKey> = plain_reads.iter().filter(|tag| !shown.contains(tag)).collect();
            assert!(undrawn.is_empty(), "{model}: read and not shown: {undrawn:?}");
            assert!(whole_reads.len() > plain_reads.len(), "{model}: the game's form reads {whole_reads:?}");
        }
    }

    /// Checks that the plain look of the shader `name`, whose base slot ends at
    /// the kit's plain white, leaves that slot empty and reads the headers of
    /// the bitmaps in its slots and no other. The control: the game's own form
    /// reads one more at least, the white one's. `kit` has read no bitmap yet.
    fn shows_white_without_reading_it(kit: &crate::tag_files::TagKit, group: [u8; 4], name: &str) {
        let read = |shader: fn(&Tags, Option<TagReferenceAt<'_>>) -> SurfaceShader| {
            let tags = kit.tags_with_load_stats();
            let shader = shader(&tags, at(group, name));
            assert!(!matches!(shader, SurfaceShader::Failed { .. }), "{name}: {shader:?}");
            let mut slots = shader.slots();
            if group != *b"mat " {
                // The slots of a render method carry no Reach LOD bias.
                slots.slots.iter_mut().flatten().for_each(|slot| slot.map.lod_bias = LodBias::NONE);
            }
            // Of what these shaders read only a bitmap's header is a skim.
            (shader.sort(), slots, tags.load_stats().expect("the job counts").skim_requests)
        };
        let (plain_sort, plain_slots, plain_reads) = read(surface_slots);
        let (whole_sort, whole_slots, whole_reads) = read(surface_shader);
        assert_eq!((plain_sort, &plain_slots), (whole_sort, &whole_slots), "{name}");
        assert!(plain_slots.get(TextureSlot::Base).is_none(), "{name}: white fills no slot");
        let shown: std::collections::HashSet<TagKey> = plain_slots
            .slots
            .iter()
            .flatten()
            .filter_map(|slot| match &slot.map.bitmap {
                BitmapUse::Tag(bitmap) | BitmapUse::Missing(bitmap) => Some(bitmap.clone()),
                BitmapUse::Empty(_) | BitmapUse::Extern(_) => None,
            })
            .collect();
        assert_eq!(plain_reads, shown.len() as u64, "{name}: the slots show {shown:?}");
        assert!(whole_reads > 0, "{name}: the game's form reads its bitmaps");
    }

    /// Slots that end at the kit's plain white: shipped shaders of Halo 3 to
    /// Halo 2 Anniversary that name it for their base or color map, and built
    /// materials that name it or nothing at all.
    #[test]
    fn a_white_base_map_is_not_read_for_the_plain_look() {
        use blam_tags::render_method::DEFAULT_BITMAP;
        use blam_tags::{StringIdData, TagFieldData, TagFile, TagReferenceData};

        let empty = |group: &str| TagFile::new(blam_tags::test_kits::definition(&format!("halo4_mcc/{group}.json"))).unwrap();
        let set = |tag: &mut TagFile, path: &str, value: TagFieldData| {
            tag.root_mut().field_path_mut(path).unwrap_or_else(|| panic!("no {path}")).set(value).unwrap();
        };
        let reference = |group: [u8; 4], path: &str| {
            TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())) })
        };
        // A tag with one parameter, `color_map`; the first type is a bitmap.
        let with_color_map = |group: &str| {
            let mut tag = empty(group);
            tag.root_mut().field_mut("material parameters").unwrap().as_block_mut().unwrap().add_element();
            set(&mut tag, "material parameters[0]/parameter name", TagFieldData::StringId(StringIdData { string: "color_map".to_owned() }));
            tag
        };
        for named in [None, Some(DEFAULT_BITMAP)] {
            let mut material = with_color_map("material");
            set(&mut material, "material shader", reference(*b"mats", r"shaders\built"));
            if let Some(path) = named {
                set(&mut material, "material parameters[0]/bitmap", reference(*b"bitm", path));
            }
            let kit = crate::tag_files::test_kits::documents(GameId::Halo4, vec![
                (b"mat ", r"materials\built", material),
                (b"mats", r"shaders\built", with_color_map("material_shader")),
                (b"bitm", DEFAULT_BITMAP, empty("bitmap")),
            ]);
            shows_white_without_reading_it(&kit, *b"mat ", r"materials\built");
        }

        let airprobe = r"globals\airprobes\airprobe_debug_model\shaders\airprobe_debug_model";
        let superflare = r"objects\equipment\shaders\superflare";
        let cases = [
            (GameId::Halo3, *b"rmsh", superflare),
            (GameId::Halo3Odst, *b"rmsh", superflare),
            (GameId::HaloReach, *b"rmsh", r"objects\props\human\oni\furniture\lounge_bench_row_1seat\shaders\black_vinyl"),
            (GameId::Halo4, *b"mat ", airprobe),
            (GameId::Halo2Amp, *b"mat ", airprobe),
        ];
        for (game, group, name) in cases {
            let Some(kit) = kit(game) else { continue };
            shows_white_without_reading_it(&kit, group, name);
            let shader = surface_shader(&kit.tags(), at(group, name));
            let base = match &shader {
                SurfaceShader::Method(form) => form.parameter("base_map"),
                SurfaceShader::Material(form) => form.parameter("color_map"),
                other => panic!("{game:?}: {other:?}"),
            };
            let base = base.and_then(|parameter| parameter.bitmap.as_ref()).map(|map| &map.bitmap);
            assert!(matches!(base, Some(BitmapUse::Tag(bitmap)) if is_default_white(bitmap)), "{game:?}: the shader names white, not {base:?}");
            // What the plain look takes for granted of it.
            let white = kit.tags().runtime::<blam_tags::bitmap::BitmapHeader>((b"bitm", DEFAULT_BITMAP), &()).expect("the kit has the white bitmap");
            assert!(white.images.iter().all(|image| image.bitmap_type.get() != blam_tags::bitmap::BitmapType::CubeMap), "{game:?}");
        }
    }

    /// Render model, material, shader, its parameters and bitmaps, on shipped
    /// characters of Halo 3 and Reach: some material binds a base map, and
    /// every map a slot binds is a bitmap the kit has.
    #[test]
    fn a_shipped_character_resolves_to_real_textures_in_both_games() {
        let cases = [
            (GameId::Halo3, r"objects\characters\masterchief\masterchief"),
            (GameId::Halo3, r"objects\characters\dervish\dervish"),
            (GameId::HaloReach, r"objects\characters\brute\brute"),
        ];
        for (game, model) in cases {
            let Some(kit) = kit(game) else { continue };
            let tags = kit.tags();
            let slots = model_slots(&tags, model);
            assert!(!slots.is_empty(), "{model} has no materials");
            assert!(slots.iter().any(|textures| textures.get(TextureSlot::Base).is_some()), "{model}: no material binds a base map");
            for (at, name) in SLOT_PARAMETERS {
                for map in slots.iter().filter_map(|textures| textures.get(at)) {
                    match &map.map.bitmap {
                        BitmapUse::Tag(bitmap) => assert!(tags.exists(bitmap), "{model}: {name} names {bitmap:?}, which is not there"),
                        other => panic!("{model}: {name} binds {other:?}"),
                    }
                }
            }
        }
    }

    /// The chief's body binds diffuse, detail and normal maps on one material.
    #[test]
    fn masterchiefs_body_shader_carries_diffuse_detail_and_normal() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let slots = model_slots(&kit.tags(), r"objects\characters\masterchief\masterchief");
        assert!(slots.iter().any(|textures| [TextureSlot::Base, TextureSlot::Detail, TextureSlot::Bump].iter().all(|&at| textures.get(at).is_some())));
    }

    /// The dervish binds a `bump_detail_map` beside his `bump_map`.
    #[test]
    fn dervish_resolves_a_detail_normal_on_top_of_his_bump_map() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let slots = model_slots(&kit.tags(), r"objects\characters\dervish\dervish");
        assert!(slots.iter().any(|textures| textures.get(TextureSlot::Bump).is_some() && textures.get(TextureSlot::BumpDetail).is_some()));
    }

    /// The detail maps tile by the shader's own transform of them: the
    /// dervish's armor stores 16. The base map keeps its own 1.
    #[test]
    fn detail_tiling_comes_from_the_shaders_animator() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let armor = surface_shader(&kit.tags(), at(*b"rmsh", r"objects\characters\dervish\shaders\dervish_armor"));
        let slots = armor.slots();
        assert_eq!(slots.error, None);
        for slot in [TextureSlot::Detail, TextureSlot::BumpDetail] {
            assert_eq!(slots.get(slot).map(|map| map.scale), Some([16.0, 16.0]), "{slot:?}");
        }
        assert_eq!(slots.get(TextureSlot::Base).map(|map| map.scale), Some([1.0, 1.0]));
    }

    /// A Halo 2 shader that names no `detail_map` takes its template's, with
    /// the template's tiling of 16; a template that tests alpha and names no
    /// `alpha_test_map` cuts out on the base map.
    #[test]
    fn halo_2_shaders_resolve_parameters_over_template_defaults() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let shoulder = surface_shader(&tags, at(*b"shad", r"objects\characters\brute\shaders\brute_shoulder_armor")).slots();
        assert_eq!(shoulder.get(TextureSlot::Detail).map(|map| map.scale), Some([16.0, 16.0]), "the template's detail map");
        let shotgun = surface_shader(&tags, at(*b"shad", r"objects\weapons\rifle\shotgun\shaders\shotgun_primary")).slots();
        assert!(shotgun.get(TextureSlot::AlphaTest).is_some(), "shotgun_primary alpha tests");
    }
}
