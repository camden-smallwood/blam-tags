//! Halo CE's shader tags as the game has them once they are loaded: nine
//! groups, each read once, with the zeros its load step fills in
//! (`shader_postprocess`, sapien 0x5A6780) and the picture each stage takes
//! when its map is empty. Nothing that draws reads a shader tag again.
//!
//! A map says one of three things ([`BitmapUse`]): a bitmap, no bitmap (the
//! default picture of the stage's use, 0x4C2240 and 0x4C23D0: black, white,
//! gray or a flat normal), or a bitmap that is not there. For the last the
//! game does not load the level at all, so what stands in is ours.

use crate::render::pass_animation_halo1::{
    CeColorAnimation, CeGlow, CeMapAnimation, CeMeter, CeModelAnimation, CeNumeric, CePlasma, CePlasmaNoise, CeScroll, CeWaterScroll,
    TextureWave, color_channel, function_source,
};
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::render::render_method_resolve_halo1::{map_scale, reflection_distances};
use crate::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use crate::render_methods::render_method_options_halo1::{CeDetailFunction, CeDetailMask, ChicagoFunction, FirstMapType, GlassReflection};
use crate::render_methods::render_state_dx9::Dx9Address;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::tag_fields::{has_flag_in_any, scale_or_one};
use crate::tag_files::tag_options_halo1::{CeOption, FadeMode, PeriodicFunction, ce_options};
use blam_tags::bitmap::{BitmapHeader, BitmapType};
use blam_tags::{TagFieldData, TagKey, TagLoadError, TagStruct};
use std::sync::Arc;

/// A Halo CE shader, by its group.
#[derive(Debug, Clone, PartialEq)]
pub enum Halo1Shader {
    Environment(Halo1EnvironmentShader),
    Model(Halo1ModelShader),
    TransparentGeneric(Halo1GenericShader),
    TransparentChicago(Halo1ChicagoShader),
    /// Its `4 stage maps`. The `2 stage maps` are for cards with two texture
    /// stages, which the game no longer asks for.
    TransparentChicagoExtended(Halo1ChicagoShader),
    Water(Halo1WaterShader),
    Glass(Halo1GlassShader),
    Meter(Halo1MeterShader),
    Plasma(Halo1PlasmaShader),
}

impl Halo1Shader {
    /// The maps and extra layers that did not load, one line each, those of
    /// the extra layers among them.
    pub fn missing(&self) -> &[Arc<str>] {
        match self {
            Self::Environment(shader) => &shader.missing,
            Self::Model(shader) => &shader.missing,
            Self::TransparentGeneric(shader) => &shader.transparent.missing,
            Self::TransparentChicago(shader) | Self::TransparentChicagoExtended(shader) => &shader.transparent.missing,
            Self::Water(shader) => &shader.missing,
            Self::Glass(shader) => &shader.missing,
            Self::Meter(shader) => &shader.missing,
            Self::Plasma(shader) => &shader.missing,
        }
    }

    /// `decal` of the transparent groups that have the flag: drawn as it is
    /// submitted, unsorted, with a depth bias.
    pub fn decal(&self) -> bool {
        match self {
            Self::TransparentGeneric(shader) => shader.transparent.decal,
            Self::TransparentChicago(shader) | Self::TransparentChicagoExtended(shader) => shader.transparent.decal,
            Self::Glass(shader) => shader.decal,
            Self::Meter(shader) => shader.decal,
            Self::Environment(_) | Self::Model(_) | Self::Water(_) | Self::Plasma(_) => false,
        }
    }

    /// Whether it shows the mirror's picture (`shader_is_mirror`).
    pub fn mirror(&self) -> bool {
        match self {
            Self::Environment(shader) => shader.dynamic_mirror,
            Self::Glass(shader) => shader.reflection == GlassReflection::DynamicMirror,
            Self::Model(_)
            | Self::TransparentGeneric(_)
            | Self::TransparentChicago(_)
            | Self::TransparentChicagoExtended(_)
            | Self::Water(_)
            | Self::Meter(_)
            | Self::Plasma(_) => false,
        }
    }
}

impl RuntimeTag for Halo1Shader {
    type Params = ();
    const LAYER: u8 = layer::MATERIAL;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let mut reader = ShaderReader { cx, missing: Vec::new(), layers: LayerWalk(vec![cx.key().clone()]) };
        shader_postprocess_halo1(&mut reader, cx.key(), tag.root())
    }

    fn heap_bytes(&self) -> usize {
        let texts: usize = self.missing().iter().map(|line| line.len()).sum();
        let transparent = |shader: &Halo1TransparentShader| {
            std::mem::size_of_val(&*shader.maps)
                + shader.animation.maps.capacity() * size_of::<CeMapAnimation>()
                + shader.animation.colors.capacity() * size_of::<CeColorAnimation>()
                + shader.extra_layers.iter().map(|layer| size_of::<Self>() + layer.heap_bytes()).sum::<usize>()
        };
        texts
            + match self {
                Self::TransparentGeneric(shader) => std::mem::size_of_val(&*shader.stages) + transparent(&shader.transparent),
                Self::TransparentChicago(shader) | Self::TransparentChicagoExtended(shader) => transparent(&shader.transparent),
                Self::Model(shader) => {
                    shader.animation.maps.capacity() * size_of::<CeMapAnimation>()
                        + shader.animation.colors.capacity() * size_of::<CeColorAnimation>()
                }
                Self::Environment(_) | Self::Water(_) | Self::Glass(_) | Self::Meter(_) | Self::Plasma(_) => 0,
            }
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// A map and how often it repeats over the surface's coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1ScaledMap {
    pub bitmap: BitmapUse,
    pub scale: f32,
}

/// A detail map of an environment shader.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1DetailMap {
    pub bitmap: BitmapUse,
    /// The stored scale, 0 as 1.
    pub scale: f32,
    /// What a wall repeats it by: with `rescale detail maps` the scale times
    /// the base map's size over its own, axis by axis; else the scale twice.
    pub wall_scale: [f32; 2],
}

ce_options! {
    /// `shader_environment`'s first `type`: how its two detail maps meet.
    pub enum Halo1EnvironmentType {
        Normal = "normal",
        Blended = "blended",
        BlendedBaseSpecular = "blended base specular",
    }
}

ce_options! {
    /// `shader_environment`'s second `type`, its reflection's. The game draws
    /// `bumped radiosity` as `bumped cube-map` (0x686620).
    pub enum Halo1EnvironmentReflection {
        BumpedCubeMap = "bumped cube-map",
        FlatCubeMap = "flat cube-map",
        BumpedRadiosity = "bumped radiosity",
    }
}

/// `shader_environment` (step 0x5A5F80).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1EnvironmentShader {
    /// The bump map's alpha cuts it out.
    pub alpha_tested: bool,
    pub bump_map_is_specular_mask: bool,
    pub true_atmospheric_fog: bool,
    /// `use variant 2 for calculation bump attention`.
    pub bump_attenuation_variant_2: bool,
    pub kind: Halo1EnvironmentType,
    /// White when empty. On a wall it is read with 8x anisotropy (0x620E50).
    pub base_map: BitmapUse,
    pub detail_function: CeDetailFunction,
    /// Gray when empty, whatever the function (0x6213D0).
    pub primary_detail: Halo1DetailMap,
    pub secondary_detail: Halo1DetailMap,
    pub micro_detail_function: CeDetailFunction,
    pub micro_detail: Halo1DetailMap,
    /// Black is white.
    pub material_color: [f32; 3],
    /// A flat normal when empty.
    pub bump_map: Halo1ScaledMap,
    /// The base map's scroll along u and v.
    pub scroll: [CeScroll; 2],
    pub self_illumination: Halo1ScaledMap,
    /// `unfiltered`: the self-illumination map is read without a filter.
    pub self_illumination_unfiltered: bool,
    pub primary_glow: CeGlow,
    pub secondary_glow: CeGlow,
    pub plasma_glow: CeGlow,
    pub overbright: bool,
    /// The specular light's `brightness`; 0 draws none.
    pub specular_brightness: f32,
    /// `perpendicular color` and `parallel color`: the highlight's and the
    /// reflection's.
    pub perpendicular_color: [f32; 3],
    pub parallel_color: [f32; 3],
    pub dynamic_mirror: bool,
    pub reflection: Halo1EnvironmentReflection,
    pub lightmap_brightness_scale: f32,
    /// The reflection's two brightnesses, cut to 0..1.
    pub perpendicular_brightness: f32,
    pub parallel_brightness: f32,
    pub reflection_cube_map: BitmapUse,
    pub missing: Box<[Arc<str>]>,
}

/// `shader_model` (step 0x5A6250).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1ModelShader {
    pub detail_after_reflection: bool,
    pub two_sided: bool,
    pub not_alpha_tested: bool,
    pub alpha_blended_decal: bool,
    pub true_atmospheric_fog: bool,
    /// Past 8 units from the eye a two-sided surface is drawn once, uncut
    /// and with its normal as it is (0x61F1D0).
    pub disable_two_sided_culling: bool,
    pub multipurpose_xbox_order: bool,
    pub translucency: f32,
    /// `change color source`, 0 to 3.
    pub change_color: Option<usize>,
    /// `map u-scale` and `map v-scale` by [`map_scale`].
    pub map_scale: [f32; 2],
    /// White when empty, both.
    pub base_map: BitmapUse,
    pub multipurpose_map: BitmapUse,
    pub detail_function: CeDetailFunction,
    pub detail_mask: CeDetailMask,
    /// Gray when empty.
    pub detail_map: BitmapUse,
    /// `detail map scale`, and that times `detail map v-scale`, over the
    /// coordinates [`Self::map_scale`] leaves.
    pub detail_scale: [f32; 2],
    /// Its maps' transform, and with no detail mask its glow in register 0.
    pub animation: CeModelAnimation,
    /// The distances the reflection fades out between; both 0: it does not.
    pub reflection_falloff: f32,
    pub reflection_cutoff: f32,
    /// Red, green, blue and the brightness.
    pub perpendicular: [f32; 4],
    pub parallel: [f32; 4],
    pub reflection_cube_map: BitmapUse,
    pub missing: Box<[Arc<str>]>,
}

/// One map of a generic, chicago or chicago extended shader.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1StageMap {
    /// Opaque black when empty (0x7B1DB5, 0x7B28E2, 0x7B35D4).
    pub bitmap: BitmapUse,
    /// Made smaller, it takes the nearest texel of the nearest level;
    /// enlarged it is filtered.
    pub unfiltered: bool,
    /// `u-clamped`, `v-clamped`; W always wraps (0x7B1800, 0x7B22D0,
    /// 0x7B2F90).
    pub address: [Dx9Address; 3],
    /// Chicago's three; a generic shader's maps have none.
    pub alpha_replicate: bool,
    pub color_function: ChicagoFunction,
    pub alpha_function: ChicagoFunction,
}

/// What the generic, chicago and chicago extended shaders share.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1TransparentShader {
    /// `transparent lit`: the lit form of the vertex shader (0x601C80).
    pub lit: bool,
    pub alpha_tested: bool,
    pub decal: bool,
    pub two_sided: bool,
    pub first_map_in_screenspace: bool,
    pub draw_before_water: bool,
    pub ignore_effect: bool,
    /// The first map's scale grows with the distance along the view, so it
    /// keeps its size on screen.
    pub scale_first_map_with_distance: bool,
    /// The first map's digits, before they are split across passes: `digit`
    /// and `place` are 0.
    pub numeric: Option<CeNumeric>,
    /// `don't fade active-camouflage`.
    pub stays_in_camouflage: bool,
    pub first_map: FirstMapType,
    pub blend: FramebufferBlend,
    pub fade: FadeMode,
    /// Drawn before the shader itself, in this order, each with its own.
    pub extra_layers: Box<[Halo1Shader]>,
    /// The first four. A stage past them reads 0.
    pub maps: Box<[Halo1StageMap]>,
    /// The maps' transforms (a cube has none), the stages' colors and the
    /// `framebuffer fade source`.
    pub animation: CeModelAnimation,
    pub missing: Box<[Arc<str>]>,
}

/// One of `shader_transparent_generic`'s `stages`.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1GenericStage {
    pub color_mux: bool,
    pub alpha_mux: bool,
    /// What the stage's combiners read and write, the places of its options
    /// in tag order: the color's four inputs with their mappings, its three
    /// outputs with their functions and mapping, then the alpha's. Half the
    /// fields share a name with another, so they are told apart by place.
    pub combiners: [i32; 26],
    /// `color0 animation lower bound`, the constant that
    /// [`Halo1TransparentShader::animation`] moves (register: the stage).
    pub color0: [f32; 4],
    pub color1: [f32; 4],
}

/// `shader_transparent_generic` (step 0x5A63F0).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1GenericShader {
    pub transparent: Halo1TransparentShader,
    /// Seven at most.
    pub stages: Box<[Halo1GenericStage]>,
}

/// `shader_transparent_chicago`, `shader_transparent_chicago_extended`
/// (steps in 0x5A6780 and 0x5A6530).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1ChicagoShader {
    pub transparent: Halo1TransparentShader,
    pub custom_edition_blending: bool,
}

/// One of a water shader's `ripples`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1Ripple {
    pub contribution: f32,
    pub angle: f32,
    pub velocity: f32,
    pub offset: [f32; 2],
    /// `map repeats`, 0 as 1.
    pub repeats: f32,
    /// `map index`: the image of [`Halo1WaterShader::ripple_maps`].
    pub image: u16,
}

impl Halo1Ripple {
    /// A ripple the block does not hold (0x622740).
    pub const NONE: Self = Self { contribution: 0.0, angle: 0.0, velocity: 0.0, offset: [0.0; 2], repeats: 1.0, image: 0 };
}

/// `shader_transparent_water` (step in 0x5A6780).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1WaterShader {
    pub alpha_modulates_reflection: bool,
    pub color_modulates_background: bool,
    pub atmospheric_fog: bool,
    pub draw_before_fog: bool,
    /// White when empty; read clamped, so a mask covers one stretch of the
    /// water (0x623200).
    pub base_map: BitmapUse,
    /// Red, green, blue and the brightness. Only the parallel brightness
    /// reads 0 as 1.
    pub perpendicular: [f32; 4],
    pub parallel: [f32; 4],
    pub reflection_map: BitmapUse,
    /// The way the ripples run over the surface.
    pub scroll: CeWaterScroll,
    /// A flat normal when empty; wrapped.
    pub ripple_maps: BitmapUse,
    pub ripples: [Halo1Ripple; 4],
    /// `ripple mipmap levels`, 1 to 4: how many levels of the ripple picture
    /// are drawn.
    pub ripple_levels: u8,
    /// How flat the last of them is.
    pub ripple_fade: f32,
    pub ripple_detail_bias: f32,
    pub missing: Box<[Arc<str>]>,
}

/// `shader_transparent_glass` (step in 0x5A6780). No pass draws the two
/// specular maps.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1GlassShader {
    pub alpha_tested: bool,
    pub decal: bool,
    pub two_sided: bool,
    pub bump_map_is_specular_mask: bool,
    /// Black is white, so with no map either the tint pass changes nothing.
    pub background_tint: [f32; 3],
    /// White when empty.
    pub background_tint_map: Halo1ScaledMap,
    pub reflection: GlassReflection,
    /// Red, green, blue and the brightness.
    pub perpendicular: [f32; 4],
    pub parallel: [f32; 4],
    pub reflection_map: BitmapUse,
    /// A flat normal when empty.
    pub bump_map: Halo1ScaledMap,
    /// White when empty.
    pub diffuse_map: Halo1ScaledMap,
    /// Gray when empty.
    pub diffuse_detail_map: Halo1ScaledMap,
    pub missing: Box<[Arc<str>]>,
}

/// `shader_transparent_meter`, which has no load step.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1MeterShader {
    pub decal: bool,
    pub two_sided: bool,
    /// The map is read without a filter (0x753E10, case 10).
    pub unfiltered: bool,
    /// White when empty.
    pub map: BitmapUse,
    pub meter: CeMeter,
    pub missing: Box<[Arc<str>]>,
}

/// `shader_transparent_plasma` (step in 0x5A6780).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1PlasmaShader {
    pub plasma: CePlasma,
    /// Volumes, wrapped along all three axes (0x7B3BB0).
    pub primary_noise_map: BitmapUse,
    pub secondary_noise_map: BitmapUse,
    pub missing: Box<[Arc<str>]>,
}

/// The layers on the way from a shader down to the one being read. A layer is
/// a tag reference, so a shader can name itself, or two each other; a layer
/// two branches share is read under each of them.
struct LayerWalk<K>(Vec<K>);

impl<K: PartialEq> LayerWalk<K> {
    /// How deep a chain of layers may go. The kit's stack a handful.
    const LIMIT: usize = 32;

    /// Whether `layer` may be read from here.
    fn enter(&mut self, layer: K) -> bool {
        if self.0.len() > Self::LIMIT || self.0.contains(&layer) {
            return false;
        }
        self.0.push(layer);
        true
    }

    fn leave(&mut self) {
        self.0.pop();
    }
}

/// Reads one shader's references and keeps what is wrong with them.
struct ShaderReader<'c, 'b> {
    cx: &'c BuildContext<'b>,
    missing: Vec<Arc<str>>,
    layers: LayerWalk<TagKey>,
}

/// A stage's map with its bitmap's header, where there is one.
type ReadMap = (BitmapUse, Option<Arc<BitmapHeader>>);

impl ShaderReader<'_, '_> {
    fn tags(&self) -> &Tags {
        self.cx
    }

    fn note(&mut self, line: String) {
        let line: Arc<str> = line.into();
        self.cx.note(Arc::clone(&line));
        self.missing.push(line);
    }

    /// A reference that did not load is noted; a canceled job ends here.
    fn failed(&mut self, error: TagLoadError) -> Result<(), TagLoadError> {
        match error {
            TagLoadError::Cancelled | TagLoadError::Changed { .. } | TagLoadError::Cyclic { .. } => Err(error),
            TagLoadError::NoReference => Ok(()),
            other => {
                self.note(other.to_string());
                Ok(())
            }
        }
    }

    /// The map in `holder`'s `field` for a stage that reads `shape`. No
    /// reference, a bitmap with no image and one of another shape all take
    /// `empty`, as in the game.
    fn read_map(&mut self, holder: TagStruct<'_>, field: &str, shape: BitmapType, empty: DefaultImage) -> Result<ReadMap, TagLoadError> {
        let Some(reference) = holder.reference(field) else {
            return Ok((BitmapUse::Empty(empty), None));
        };
        if reference.group != u32::from_be_bytes(*b"bitm") {
            self.note(format!("{}: not a bitmap, though `{field}` names it", reference.name));
            return Ok((BitmapUse::Empty(empty), None));
        }
        let key = match self.tags().key(reference) {
            Ok(key) => key,
            Err(error) => {
                self.failed(error)?;
                return Ok((BitmapUse::Empty(empty), None));
            }
        };
        match self.cx.runtime::<BitmapHeader>(&key, &()) {
            Ok(header) if header.images.first().is_some_and(|image| image.bitmap_type.get() == shape) => Ok((BitmapUse::Tag(key), Some(header))),
            Ok(_) => {
                self.note(format!("{}.bitmap: holds no picture that `{field}` can show", key.name));
                Ok((BitmapUse::Empty(empty), None))
            }
            Err(error) => {
                self.failed(error)?;
                Ok((BitmapUse::Missing(key), None))
            }
        }
    }

    fn flat(&mut self, holder: TagStruct<'_>, field: &str, empty: DefaultImage) -> Result<BitmapUse, TagLoadError> {
        Ok(self.read_map(holder, field, BitmapType::TwoDimensional, empty)?.0)
    }

    fn cube(&mut self, holder: TagStruct<'_>, field: &str) -> Result<BitmapUse, TagLoadError> {
        Ok(self.read_map(holder, field, BitmapType::CubeMap, DefaultImage::OpaqueBlack)?.0)
    }

    fn volume(&mut self, holder: TagStruct<'_>, field: &str) -> Result<BitmapUse, TagLoadError> {
        Ok(self.read_map(holder, field, BitmapType::ThreeDimensional, DefaultImage::OpaqueBlack)?.0)
    }

    /// A flat map and the scale in the field `<field> scale`, 0 as 1.
    fn scaled(&mut self, root: TagStruct<'_>, field: &str, empty: DefaultImage) -> Result<Halo1ScaledMap, TagLoadError> {
        Ok(Halo1ScaledMap { bitmap: self.flat(root, field, empty)?, scale: one_for_zero(root, &format!("{field} scale")) })
    }

    fn take_missing(&mut self) -> Box<[Arc<str>]> {
        std::mem::take(&mut self.missing).into()
    }

    /// `extra layers`: the game draws each by the group its reference names
    /// (0x753E10). An environment or model shader draws nothing there.
    fn extra_layers(&mut self, root: TagStruct<'_>) -> Result<Box<[Halo1Shader]>, TagLoadError> {
        let mut layers = Vec::new();
        for element in root.elements("extra layers") {
            let Some(reference) = element.reference("shader") else { continue };
            let read = self.tags().key(reference).and_then(|key| Ok((self.tags().tag(&key)?, key)));
            let (tag, key) = match read {
                Ok(read) => read,
                Err(error) => {
                    self.failed(error)?;
                    continue;
                }
            };
            if matches!(&key.group.to_be_bytes(), b"senv" | b"soso") {
                self.note(format!("{}: an opaque shader as an extra layer draws nothing", key.name));
                continue;
            }
            if !self.layers.enter(key.clone()) {
                self.note(format!("{}: extra layers that lead back to themselves, or go deeper than {}", key.name, LayerWalk::<TagKey>::LIMIT));
                continue;
            }
            let outer = std::mem::take(&mut self.missing);
            let layer = shader_postprocess_halo1(self, &key, tag.root());
            self.layers.leave();
            self.missing = outer;
            match layer {
                Ok(layer) => {
                    self.missing.extend(layer.missing().iter().cloned());
                    layers.push(layer);
                }
                Err(error) => self.failed(error)?,
            }
        }
        Ok(layers.into())
    }
}

/// `shader_postprocess` (0x5A6780) and its group's own step, on the tag `key`
/// names.
fn shader_postprocess_halo1(reader: &mut ShaderReader<'_, '_>, key: &TagKey, root: TagStruct<'_>) -> Result<Halo1Shader, TagLoadError> {
    match &key.group.to_be_bytes() {
        b"senv" => environment_postprocess(reader, root).map(Halo1Shader::Environment),
        b"soso" => model_postprocess(reader, root).map(Halo1Shader::Model),
        b"sotr" => generic_postprocess(reader, key, root).map(Halo1Shader::TransparentGeneric),
        b"schi" => chicago_postprocess(reader, root, "maps").map(Halo1Shader::TransparentChicago),
        b"scex" => chicago_postprocess(reader, root, "4 stage maps").map(Halo1Shader::TransparentChicagoExtended),
        b"swat" => water_postprocess(reader, root).map(Halo1Shader::Water),
        b"sgla" => glass_postprocess(reader, root).map(Halo1Shader::Glass),
        b"smet" => meter_postprocess(reader, root).map(Halo1Shader::Meter),
        b"spla" => plasma_postprocess(reader, root).map(Halo1Shader::Plasma),
        _ => Err(not_usable(reader.cx, key, "not a shader of Halo CE")),
    }
}

fn not_usable(cx: &BuildContext<'_>, key: &TagKey, why: &str) -> TagLoadError {
    let group = cx.group_name(key.group);
    TagLoadError::NotUsable { file: format!("{}.{}", key.name, group.as_deref().unwrap_or("shader")), why: why.into() }
}

/// Whether the option `name` is set in any of the shader's `flags` (its own
/// and one per section) or in its `extra flags`; their options don't repeat.
fn flag(root: TagStruct<'_>, name: &str) -> bool {
    has_flag_in_any(root, "flags", name) || has_flag_in_any(root, "extra flags", name)
}

fn one_for_zero(root: TagStruct<'_>, name: &str) -> f32 {
    scale_or_one(root.read_real(name))
}

/// A color, or white for black.
fn white_for_black(color: [f32; 3]) -> [f32; 3] {
    if color == [0.0; 3] { [1.0; 3] } else { color }
}

/// A tint with its brightness as the fourth value.
fn tint(root: TagStruct<'_>, color: &str, brightness: f32) -> [f32; 4] {
    let [red, green, blue] = root.rgb(color);
    [red, green, blue, brightness]
}

fn periodic(root: TagStruct<'_>, name: &str) -> PeriodicFunction {
    PeriodicFunction::read(root, name).unwrap_or_default()
}

fn environment_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>) -> Result<Halo1EnvironmentShader, TagLoadError> {
    let (base_map, base) = reader.read_map(root, "base map", BitmapType::TwoDimensional, DefaultImage::White)?;
    let size = |header: &Option<Arc<BitmapHeader>>| {
        let image = header.as_ref()?.images.first()?;
        (image.width > 0 && image.height > 0).then(|| [f32::from(image.width), f32::from(image.height)])
    };
    let base_size = size(&base).filter(|_| flag(root, "rescale detail maps"));
    let mut detail = |field: &str| -> Result<Halo1DetailMap, TagLoadError> {
        let (bitmap, header) = reader.read_map(root, field, BitmapType::TwoDimensional, DefaultImage::Gray)?;
        let scale = one_for_zero(root, &format!("{field} scale"));
        let wall_scale = match (base_size, size(&header)) {
            (Some(base), Some(own)) => [scale * base[0] / own[0], scale * base[1] / own[1]],
            _ => [scale; 2],
        };
        Ok(Halo1DetailMap { bitmap, scale, wall_scale })
    };
    let [primary_detail, secondary_detail, micro_detail] =
        [detail("primary detail map")?, detail("secondary detail map")?, detail("micro detail map")?];
    let scroll = |axis: &str| CeScroll {
        function: periodic(root, &format!("{axis}-animation function")),
        period: one_for_zero(root, &format!("{axis}-animation period")),
        scale: one_for_zero(root, &format!("{axis}-animation scale")),
    };
    let glow = |name: &str| CeGlow {
        on: root.rgb(&format!("{name} on color")),
        off: root.rgb(&format!("{name} off color")),
        function: periodic(root, &format!("{name} animation function")),
        period: one_for_zero(root, &format!("{name} animation period")),
        phase: root.real(&format!("{name} animation phase")),
    };
    // Two fields are called `type`: the shader's, and its reflection's.
    let reflection = root
        .fields()
        .filter(|field| field.clean_name() == "type")
        .filter_map(|field| field.enum_option())
        .find_map(|held| {
            let held = blam_tags::option_display_name(held);
            Halo1EnvironmentReflection::NAMED.iter().find(|(_, name)| *name == held).map(|(option, _)| *option)
        })
        .unwrap_or(Halo1EnvironmentReflection::FlatCubeMap);
    Ok(Halo1EnvironmentShader {
        alpha_tested: flag(root, "alpha-tested"),
        bump_map_is_specular_mask: flag(root, "bump map is specular mask"),
        true_atmospheric_fog: flag(root, "true atmospheric fog"),
        bump_attenuation_variant_2: flag(root, "use variant 2 for calculation bump attention"),
        kind: Halo1EnvironmentType::read(root, "type").unwrap_or_default(),
        base_map,
        detail_function: CeDetailFunction::read(root, "detail map function").unwrap_or_default(),
        primary_detail,
        secondary_detail,
        micro_detail_function: CeDetailFunction::read(root, "micro detail map function").unwrap_or_default(),
        micro_detail,
        material_color: white_for_black(root.rgb("material color")),
        bump_map: reader.scaled(root, "bump map", DefaultImage::FlatNormal)?,
        scroll: [scroll("u"), scroll("v")],
        self_illumination: reader.scaled(root, "map", DefaultImage::White)?,
        self_illumination_unfiltered: flag(root, "unfiltered"),
        primary_glow: glow("primary"),
        secondary_glow: glow("secondary"),
        plasma_glow: glow("plasma"),
        overbright: flag(root, "overbright"),
        specular_brightness: root.real("brightness"),
        perpendicular_color: root.rgb("perpendicular color"),
        parallel_color: root.rgb("parallel color"),
        dynamic_mirror: flag(root, "dynamic mirror"),
        reflection,
        lightmap_brightness_scale: root.real("lightmap brightness scale"),
        perpendicular_brightness: root.real("perpendicular brightness").clamp(0.0, 1.0),
        parallel_brightness: root.real("parallel brightness").clamp(0.0, 1.0),
        reflection_cube_map: reader.cube(root, "reflection cube map")?,
        missing: reader.take_missing(),
    })
}

fn model_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>) -> Result<Halo1ModelShader, TagLoadError> {
    let detail_mask = CeDetailMask::read(root, "detail mask").unwrap_or_default();
    let scale = map_scale(root.real("map u-scale"), root.real("map v-scale"));
    let detail_scale = one_for_zero(root, "detail map scale");
    let [reflection_falloff, reflection_cutoff] =
        reflection_distances(root.real("reflection falloff distance"), root.real("reflection cutoff distance"));
    let animation = CeModelAnimation {
        maps: vec![map_animation(root, 0, scale, [0.0; 2], 0.0)],
        // The game sets this color only with no detail mask.
        colors: (detail_mask == CeDetailMask::None)
            .then(|| {
                let bound = |name: &str| {
                    let [red, green, blue] = root.rgb(name);
                    [red, green, blue, 0.0]
                };
                CeColorAnimation {
                    register: 0,
                    function: periodic(root, "animation function"),
                    period: one_for_zero(root, "animation period"),
                    lower: bound("animation color lower bound"),
                    upper: bound("animation color upper bound"),
                    animates_alpha: false,
                    channel: color_channel(root, "color source"),
                    follows_output: false,
                    random_phase: !flag(root, "no random phase"),
                }
            })
            .into_iter()
            .collect(),
        ..CeModelAnimation::default()
    };
    Ok(Halo1ModelShader {
        detail_after_reflection: flag(root, "detail after reflection"),
        two_sided: flag(root, "two-sided"),
        not_alpha_tested: flag(root, "not alpha-tested"),
        alpha_blended_decal: flag(root, "alpha-blended decal"),
        true_atmospheric_fog: flag(root, "true atmospheric fog"),
        disable_two_sided_culling: flag(root, "disable two-sided culling"),
        multipurpose_xbox_order: flag(root, "multipurpose map uses OG Xbox channel order"),
        translucency: root.real("translucency"),
        change_color: color_channel(root, "change color source"),
        map_scale: scale,
        base_map: reader.flat(root, "base map", DefaultImage::White)?,
        multipurpose_map: reader.flat(root, "multipurpose map", DefaultImage::White)?,
        detail_function: CeDetailFunction::read(root, "detail function").unwrap_or_default(),
        detail_mask,
        detail_map: reader.flat(root, "detail map", DefaultImage::Gray)?,
        detail_scale: [detail_scale, detail_scale * one_for_zero(root, "detail map v-scale")],
        animation,
        reflection_falloff,
        reflection_cutoff,
        perpendicular: tint(root, "perpendicular tint color", root.real("perpendicular brightness")),
        parallel: tint(root, "parallel tint color", root.real("parallel brightness")),
        reflection_cube_map: reader.cube(root, "reflection cube map")?,
        missing: reader.take_missing(),
    })
}

/// A map's animation after the load step: a period of 0 is 1, a scale of 0
/// is 1, a rotation's 360 degrees.
fn map_animation(holder: TagStruct<'_>, row: usize, scale: [f32; 2], offset: [f32; 2], rotation: f32) -> CeMapAnimation {
    let wave = |axis: &str, scale_for_zero: f32| {
        let mut wave = TextureWave::stored(holder, axis);
        if wave.period == 0.0 {
            wave.period = 1.0;
        }
        if wave.scale == 0.0 {
            wave.scale = scale_for_zero;
        }
        wave
    };
    let center = holder.read_point2d("rotation-animation center");
    CeMapAnimation {
        row,
        sources: [
            function_source(holder, "u-animation source"),
            function_source(holder, "v-animation source"),
            function_source(holder, "rotation-animation source"),
        ],
        waves: [wave("u", 1.0), wave("v", 1.0), wave("rotation", 360.0)],
        center: [center.x, center.y],
        scale,
        offset,
        rotation,
    }
}

/// The four texture stages a transparent shader's maps go to.
const TRANSPARENT_MAPS: usize = 4;

/// What the three transparent map shaders share; `maps` names their block.
fn transparent_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>, maps: &str) -> Result<Halo1TransparentShader, TagLoadError> {
    let first_map = FirstMapType::read_any(root);
    let mut stage_maps = Vec::new();
    let mut animations = Vec::new();
    let mut digits = None;
    for (slot, element) in root.elements(maps).into_iter().take(TRANSPARENT_MAPS).enumerate() {
        let cube = slot == 0 && first_map.is_cube();
        let shape = if cube { BitmapType::CubeMap } else { BitmapType::TwoDimensional };
        let (bitmap, header) = reader.read_map(element, "map", shape, DefaultImage::OpaqueBlack)?;
        if slot == 0 {
            digits = match bitmap {
                BitmapUse::Tag(_) | BitmapUse::Missing(_) => Some(header.map_or(1, |header| header.images.len())),
                BitmapUse::Empty(_) | BitmapUse::Extern(_) => None,
            };
        }
        let has = |option: &str| element.has_flag("flags", option);
        let address = |clamped: bool| if clamped { Dx9Address::Clamp } else { Dx9Address::Wrap };
        // A generic shader's maps have neither the functions nor the flag.
        let chicago = element.field("color function").is_some();
        stage_maps.push(Halo1StageMap {
            bitmap,
            unfiltered: has("unfiltered"),
            address: [address(has("u-clamped")), address(has("v-clamped")), Dx9Address::Wrap],
            alpha_replicate: chicago && has("alpha replicate"),
            color_function: ChicagoFunction::read(element, "color function").unwrap_or_default(),
            alpha_function: ChicagoFunction::read(element, "alpha function").unwrap_or_default(),
        });
        // A cube is looked up by a direction, which nothing scales or moves.
        if !cube {
            animations.push(map_animation(
                element,
                slot * 2,
                map_scale(element.real("map u-scale"), element.real("map v-scale")),
                [element.real("map u-offset"), element.real("map v-offset")],
                element.real("map rotation"),
            ));
        }
    }
    Ok(Halo1TransparentShader {
        lit: root.holder_of("detail level").is_some_and(|shader| shader.has_flag("flags", "transparent lit")),
        alpha_tested: flag(root, "alpha-tested"),
        decal: flag(root, "decal"),
        two_sided: flag(root, "two-sided"),
        first_map_in_screenspace: flag(root, "first map is in screenspace"),
        draw_before_water: flag(root, "draw before water"),
        ignore_effect: flag(root, "ignore effect"),
        scale_first_map_with_distance: flag(root, "scale first map with distance"),
        numeric: digits.filter(|_| flag(root, "numeric")).map(|count| CeNumeric {
            count,
            // A byte, whatever sign the definitions read it with.
            limit: i32::from(root.int("numeric counter limit") as u8),
            digit: 0,
            place: 0,
            timer: flag(root, "numeric countdown timer"),
        }),
        stays_in_camouflage: flag(root, "don't fade active-camouflage"),
        first_map,
        blend: FramebufferBlend::read(root),
        fade: FadeMode::read(root, "framebuffer fade mode").unwrap_or_default(),
        extra_layers: reader.extra_layers(root)?,
        maps: stage_maps.into(),
        animation: CeModelAnimation {
            maps: animations,
            fade_source: function_source(root, "framebuffer fade source"),
            ..CeModelAnimation::default()
        },
        missing: reader.take_missing(),
    })
}

/// The stages a generic shader draws: each stage's two colors take a register
/// in each half of 16, and the block's own maximum is 7.
const GENERIC_STAGES: usize = 7;

fn generic_postprocess(reader: &mut ShaderReader<'_, '_>, key: &TagKey, root: TagStruct<'_>) -> Result<Halo1GenericShader, TagLoadError> {
    let mut transparent = transparent_postprocess(reader, root, "maps")?;
    let mut stages = Vec::new();
    for (index, stage) in root.elements("stages").into_iter().take(GENERIC_STAGES).enumerate() {
        let combiners: [i32; 26] = options_after(stage, "color0 animation function")
            .try_into()
            .map_err(|_| not_usable(reader.cx, key, "a stage has the wrong number of options"))?;
        let has = |option: &str| stage.has_flag("flags", option);
        let lower = stage.argb("color0 animation lower bound");
        transparent.animation.colors.push(CeColorAnimation {
            register: index as u32,
            function: periodic(stage, "color0 animation function"),
            period: one_for_zero(stage, "color0 animation period"),
            lower,
            upper: stage.argb("color0 animation upper bound"),
            animates_alpha: true,
            channel: color_channel(stage, "color0 source"),
            follows_output: has("A-out controls color0 animation"),
            random_phase: false,
        });
        stages.push(Halo1GenericStage {
            color_mux: has("color mux"),
            alpha_mux: has("alpha mux"),
            combiners,
            color0: lower,
            color1: stage.argb("color1"),
        });
    }
    Ok(Halo1GenericShader { transparent, stages: stages.into() })
}

/// The places of a stage's options in tag order, from the field after `name`.
fn options_after(stage: TagStruct<'_>, name: &str) -> Vec<i32> {
    let mut started = false;
    stage
        .fields()
        .filter_map(|field| {
            let value = match field.value()? {
                TagFieldData::CharEnum { value, .. } => i32::from(value),
                TagFieldData::ShortEnum { value, .. } => i32::from(value),
                TagFieldData::LongEnum { value, .. } => value,
                _ => return None,
            };
            let keep = started;
            started |= field.clean_name() == name;
            keep.then_some(value)
        })
        .collect()
}

fn chicago_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>, maps: &str) -> Result<Halo1ChicagoShader, TagLoadError> {
    Ok(Halo1ChicagoShader {
        transparent: transparent_postprocess(reader, root, maps)?,
        custom_edition_blending: flag(root, "custom edition blending"),
    })
}

fn water_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>) -> Result<Halo1WaterShader, TagLoadError> {
    let mut ripples = [Halo1Ripple::NONE; 4];
    for (ripple, element) in ripples.iter_mut().zip(root.elements("ripples")) {
        let offset = element.read_vec2("map offset");
        *ripple = Halo1Ripple {
            contribution: element.real("contribution factor"),
            angle: element.real("animation angle"),
            velocity: element.real("animation velocity"),
            offset: [offset.i, offset.j],
            repeats: element.int("map repeats").max(1) as f32,
            image: u16::try_from(element.int("map index")).unwrap_or(0),
        };
    }
    // The weights divide by each pair's sum, so a pair of zeros counts its
    // second in full (0x622740).
    let (pairs, _) = ripples.as_chunks_mut::<2>();
    for [first, second] in pairs {
        if first.contribution == 0.0 && second.contribution == 0.0 {
            second.contribution = 1.0;
        }
    }
    Ok(Halo1WaterShader {
        alpha_modulates_reflection: flag(root, "base map alpha modulates reflection"),
        color_modulates_background: flag(root, "base map color modulates background"),
        atmospheric_fog: flag(root, "atmospheric fog"),
        draw_before_fog: flag(root, "draw before fog"),
        base_map: reader.flat(root, "base map", DefaultImage::White)?,
        perpendicular: tint(root, "view perpendicular tint color", root.real("view perpendicular brightness")),
        parallel: tint(root, "view parallel tint color", one_for_zero(root, "view parallel brightness")),
        reflection_map: reader.cube(root, "reflection map")?,
        scroll: CeWaterScroll {
            scale: one_for_zero(root, "ripple scale"),
            angle: root.real("ripple animation angle"),
            velocity: root.real("ripple animation velocity"),
        },
        ripple_maps: reader.flat(root, "ripple maps", DefaultImage::FlatNormal)?,
        ripples,
        ripple_levels: root.int("ripple mipmap levels").clamp(1, 4) as u8,
        ripple_fade: root.real("ripple mipmap fade factor"),
        ripple_detail_bias: root.real("ripple mipmap detail bias"),
        missing: reader.take_missing(),
    })
}

fn glass_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>) -> Result<Halo1GlassShader, TagLoadError> {
    Ok(Halo1GlassShader {
        alpha_tested: flag(root, "alpha-tested"),
        decal: flag(root, "decal"),
        two_sided: flag(root, "two-sided"),
        bump_map_is_specular_mask: flag(root, "bump map is specular mask"),
        background_tint: white_for_black(root.rgb("background tint color")),
        background_tint_map: reader.scaled(root, "background tint map", DefaultImage::White)?,
        reflection: GlassReflection::read(root, "reflection type").unwrap_or_default(),
        perpendicular: tint(root, "perpendicular tint color", root.real("perpendicular brightness")),
        parallel: tint(root, "parallel tint color", root.real("parallel brightness")),
        reflection_map: reader.cube(root, "reflection map")?,
        bump_map: reader.scaled(root, "bump map", DefaultImage::FlatNormal)?,
        diffuse_map: reader.scaled(root, "diffuse map", DefaultImage::White)?,
        diffuse_detail_map: reader.scaled(root, "diffuse detail map", DefaultImage::Gray)?,
        missing: reader.take_missing(),
    })
}

fn meter_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>) -> Result<Halo1MeterShader, TagLoadError> {
    Ok(Halo1MeterShader {
        decal: flag(root, "decal"),
        two_sided: flag(root, "two-sided"),
        unfiltered: flag(root, "unfiltered"),
        map: reader.flat(root, "map", DefaultImage::White)?,
        meter: CeMeter {
            sources: [
                function_source(root, "meter brightness source"),
                function_source(root, "flash brightness source"),
                function_source(root, "value source"),
                function_source(root, "flash-extension source"),
            ],
            flash: root.rgb("flash color"),
            maximum: root.rgb("gradient max color"),
            minimum: root.rgb("gradient min color"),
            background: root.rgb("background color"),
            tint: root.rgb("tint color"),
            transparency: flag(root, "tint mode-2").then(|| [root.real("meter transparency"), root.real("background transparency")]),
            negative: flag(root, "flash color is negative"),
        },
        missing: reader.take_missing(),
    })
}

/// `tint color source` is none in all of the kit's, so it is not read.
fn plasma_postprocess(reader: &mut ShaderReader<'_, '_>, root: TagStruct<'_>) -> Result<Halo1PlasmaShader, TagLoadError> {
    let noise = |name: &str| {
        let direction = root.read_vec3(&format!("{name} animation direction"));
        CePlasmaNoise {
            period: one_for_zero(root, &format!("{name} animation period")),
            direction: [direction.i, direction.j, direction.k],
            scale: root.real(&format!("{name} noise map scale")),
        }
    };
    Ok(Halo1PlasmaShader {
        plasma: CePlasma {
            intensity_source: function_source(root, "intensity source"),
            intensity_exponent: plasma_exponent(root.real("intensity exponent")),
            offset_source: function_source(root, "offset source"),
            offset_exponent: plasma_exponent(root.real("offset exponent")),
            offset_amount: root.real("offset amount"),
            perpendicular: tint(root, "perpendicular tint color", root.real("perpendicular brightness")),
            parallel: tint(root, "parallel tint color", root.real("parallel brightness")),
            primary: noise("primary"),
            secondary: noise("secondary"),
        },
        primary_noise_map: reader.volume(root, "primary noise map")?,
        secondary_noise_map: reader.volume(root, "secondary noise map")?,
        missing: reader.take_missing(),
    })
}

/// A plasma's `intensity exponent` or `offset exponent`: 0 or less is 1.
fn plasma_exponent(stored: f32) -> f32 {
    if stored <= 0.0 { 1.0 } else { stored }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 0x5A6780: glass with a black tint is not black, and a plasma's
    /// exponents are positive. The controls keep what is stored.
    #[test]
    fn the_load_step_fills_in_what_the_game_fills_in() {
        assert_eq!(white_for_black([0.0; 3]), [1.0; 3]);
        assert_eq!(white_for_black([0.0, 0.5, 0.0]), [0.0, 0.5, 0.0], "control");
        assert_eq!([plasma_exponent(0.0), plasma_exponent(-2.0)], [1.0; 2]);
        assert_eq!(plasma_exponent(0.25), 0.25, "control");
    }

    /// Two shaders that name each other are read once each on the way down,
    /// and a layer two branches share is read under both.
    #[test]
    fn extra_layers_that_lead_back_are_not_followed() {
        let mut walk = LayerWalk(vec![r"shaders\glass"]);
        assert!(!walk.enter(r"shaders\glass"), "a shader that names itself");
        assert!(walk.enter(r"shaders\water"));
        assert!(!walk.enter(r"shaders\glass"), "a cycle of two");
        walk.leave();
        assert!(walk.enter(r"shaders\water"), "a layer two branches share");
    }

    #[test]
    fn a_long_chain_of_extra_layers_ends() {
        let mut walk = LayerWalk(vec![0usize]);
        let entered = (1..100).take_while(|layer| walk.enter(*layer)).count();
        assert_eq!(entered, LayerWalk::<usize>::LIMIT);
    }

    /// With `BLAM_TEST_HCEEK`: the marine's eyes read their blink from
    /// `A out`, so eyes with no object behind them stay open and its output
    /// shuts them.
    #[test]
    fn an_eye_shader_reads_its_blink_from_an_object_function() {
        use crate::render::render_globals_dx9::DX9_TEXTURE_ROWS;
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::HaloCe) else { return };
        let tags = kit.tags();
        let tag = tags
            .tag((b"soso", r"characters\marine\shaders\eyes_charles"))
            .expect("the marine's eye shader reads");
        let animation = map_animation(tag.root(), 0, [1.0; 2], [0.0; 2], 0.0);
        assert_eq!(animation.sources, [None, Some(0), None]);
        let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
        animation.apply(&mut rows, 0.0, &[0.0; 4]);
        assert_eq!(rows[1][3], 0.0);
        animation.apply(&mut rows, 0.0, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(rows[1][3], -0.06);
        assert!(animation.moves(&[0.0; 4]));
    }
}
