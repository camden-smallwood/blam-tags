//! The shader tags of Halo 3 to Halo 2 Anniversary as the game has them when
//! it draws, one form for each tag.
//!
//! A `render_method` holds only what its artist changed. What it draws with
//! takes its definition, one option tag for each category and, in Reach, a
//! template shader and three load steps. [`FinishedRenderMethod`] is the one
//! place that runs them, in the game's order; every reader of a shader, levels
//! and objects, effects and decals, the plain picture and the light sampler,
//! takes the finished form and calls none of the steps itself.
//! [`FinishedMaterial`] is the same for Halo 4's `material`.
//!
//! A form names bitmaps and holds no pixels. Whether a slot is empty, names a
//! bitmap that is not there or is filled by the engine is kept apart
//! ([`BitmapUse`]), because each draws another picture.

use std::cell::RefCell;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::SourceText;
use blam_tags::bitmap::{BitmapHeader, BitmapType};
use blam_tags::game::GameId;
use blam_tags::material::{
    BakedMaterial, BakedTexture, Material, MaterialFunctionParameter, MaterialParameter, MaterialParameterType, MaterialShader,
    PIXEL_REGISTERS, TEXTURE_TRANSFORM_REGISTERS, VERTEX_REGISTERS, bake, shader_flags,
};
use blam_tags::render_method::{
    AlphaBlendMode, BitmapAddressMode, BitmapBinding, BitmapFilterMode, DEFAULT_BITMAP, Gen3Dialect, GlobalSortLayer,
    OptionChain, ParameterSource, RenderMethod, RenderMethodAnimatedParameterType, RenderMethodBitmapExternMode,
    RenderMethodClass, RenderMethodDefinition, RenderMethodExtern, RenderMethodOption, RenderMethodOptionParameter,
    RenderMethodParameter, RenderMethodParameterType, RenderMethodTemplate, ResolvedValue, bitmap_flags,
};
use blam_tags::{TagKey, TagLoadError};

use crate::bitmaps::bitmap_images::{LodBias, Sampler, reach_lod_bias};
use crate::objects::object_functions::names::FunctionName;
use crate::render::parameter_animation::{Gen3Animated, Gen3Animation, Gen3Clock, MaterialFunction};
use crate::render::render_blend::RenderMethodDefinitionBlend;
use crate::render_methods::material_halo4::{h4_extern_texture, h4_sampler};
use crate::render_methods::material_submit_halo4::{H4Submit, HologramKind};
use crate::render_methods::material_resolve::slots::{MATERIAL_SLOT_PARAMETERS, SLOT_PARAMETERS, TextureSlot};
use crate::render_methods::render_method_definitions::{DecalRenderPass, RenderMethodCategory, RenderMethodOptions};
use crate::render_methods::render_method_types::Gen3Value;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// A transform nothing scales or moves: scale x and y, offset x and y.
pub(crate) const IDENTITY_TRANSFORM: [f32; 4] = [1.0, 1.0, 0.0, 0.0];

// ------------------------------------------------ definitions, options, text

/// How `game` reads its render methods.
fn dialect(game: Option<GameId>) -> Gen3Dialect {
    match game {
        Some(GameId::HaloReach) => Gen3Dialect::Reach,
        Some(GameId::Halo4 | GameId::Halo2Amp) => Gen3Dialect::Halo4,
        Some(
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest,
        )
        | None => Gen3Dialect::Halo3,
    }
}

/// The error for the tag `key` that loads but cannot be used.
fn not_usable(tags: &Tags, key: &TagKey, why: impl Into<Arc<str>>) -> TagLoadError {
    let group = tags.group_name(key.group).unwrap_or_else(|| Arc::from("?"));
    TagLoadError::NotUsable { file: format!("{}.{group}", key.name), why: why.into() }
}

/// Every shader of a kit shares the few definitions and the few hundred
/// options of its game.
impl RuntimeTag for RenderMethodDefinition {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        RenderMethodDefinition::read(tag.root(), cx.key().name.as_str(), dialect(cx.game()))
            .ok_or_else(|| not_usable(cx, cx.key(), "it does not read as a render method definition"))
    }

    fn heap_bytes(&self) -> usize {
        let options = self.categories.iter().flat_map(|category| &category.options);
        options
            .map(|option| size_of_val(option) + option.option_name.len() + option.option_path.len())
            .chain(self.categories.iter().map(|category| size_of_val(category) + category.category_name.len()))
            .chain(self.entry_points.iter().map(|entry| size_of::<String>() + entry.len()))
            .sum()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl RuntimeTag for RenderMethodOption {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        RenderMethodOption::from_tag(&tag).map_err(|error| not_usable(cx, cx.key(), error.to_string()))
    }

    fn heap_bytes(&self) -> usize {
        let names = self.filter_mode_names.iter().chain(&self.address_mode_names).map(|name| size_of::<String>() + name.len());
        self.parameters
            .iter()
            .map(|parameter| {
                size_of_val(parameter)
                    + parameter.parameter_name.len()
                    + parameter.default_bitmap_path.len()
                    + parameter.help_text.len()
            })
            .chain(names)
            .sum()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// The shader's flags, parameters and vertex shader hashes. Its source, by far
/// the most of the tag, is [`ShaderText`]'s.
impl RuntimeTag for MaterialShader {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        Ok(MaterialShader::from_tag(&tag))
    }

    fn heap_bytes(&self) -> usize {
        self.parameters.iter().map(material_parameter_bytes).sum::<usize>()
            + self.vertex_shader_hashes.iter().map(|hashes| size_of_val(hashes) + size_of_val(hashes.as_slice())).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn material_parameter_bytes(parameter: &MaterialParameter) -> usize {
    size_of_val(parameter)
        + parameter.name.len()
        + parameter.bitmap.as_ref().map_or(0, String::len)
        + parameter.bitmap_path.len()
        + size_of_val(parameter.functions.as_slice())
}

/// The shader source a tag holds: an `hlsl_include` has one file, called as
/// the tag; a `material_shader` or `material_shader_bank` has the ones
/// embedded in it, in their order.
#[derive(Debug, Clone)]
pub struct ShaderText {
    pub files: Box<[(Box<str>, SourceText)]>,
}

impl ShaderText {
    /// By the name an include line uses, letter case aside.
    pub fn file(&self, name: &str) -> Option<&SourceText> {
        self.files.iter().find(|(known, _)| known.eq_ignore_ascii_case(name)).map(|(_, text)| text)
    }
}

impl RuntimeTag for ShaderText {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let files: Vec<(Box<str>, SourceText)> = match root.field("include file") {
            Some(include) => {
                vec![(cx.key().name.as_str().into(), SourceText::from_bytes(include.as_data().unwrap_or_default()))]
            }
            None => root
                .elements("source shader files")
                .into_iter()
                .filter_map(|file| {
                    let name = file.read_long_string("shader path").filter(|name| !name.is_empty())?;
                    let data = file.field("shader data");
                    let text = SourceText::from_bytes(data.as_ref().and_then(|data| data.as_data()).unwrap_or_default());
                    Some((name.into_boxed_str(), text))
                })
                .collect(),
        };
        Ok(Self { files: files.into() })
    }

    /// Equal texts are one allocation in the whole process, so this counts
    /// the shared includes of Halo 4 once for each shader that carries them.
    fn heap_bytes(&self) -> usize {
        self.files.iter().map(|file| size_of_val(file) + file.0.len() + file.1.text.len()).sum()
    }

    fn same(&self, old: &Self) -> bool {
        self.files.len() == old.files.len()
            && self.files.iter().zip(&old.files).all(|((name, text), (old_name, old_text))| name == old_name && text.hash == old_text.hash)
    }
}

// ------------------------------------------------ what a slot shows

/// Where in a tag a render method or material stands: the shader tag itself,
/// or a struct inside a particle, trail, decal system or light volume.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum MethodPlace {
    #[default]
    Tag,
    /// Path of the struct, with indices: `definitions[2]/actual material?`.
    Embedded(Arc<str>),
}

/// Four different states of a texture slot, with four different pictures.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BitmapUse {
    Tag(TagKey),
    /// The reference is empty: the slot's own default
    /// ([`EmptyMap::of`](crate::render_methods::material_rules::EmptyMap::of)).
    Empty(DefaultImage),
    /// Named, but it does not load:
    /// [`BitmapRules::missing`](crate::bitmaps::bitmap_rules::BitmapRules::missing),
    /// with a note.
    Missing(TagKey),
    /// Bound by the engine while drawing.
    Extern(ExternTexture),
}

/// The pictures of one color that stand in an empty slot. `Black` has no
/// coverage, `OpaqueBlack` full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DefaultImage {
    Black,
    White,
    Gray,
    FlatNormal,
    OpaqueBlack,
}

/// A texture the engine binds rather than the tag: the view's own pictures,
/// the light baked for the drawn part, and the rasterizer's tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ExternTexture {
    SceneColor,
    SceneCopy,
    Depth,
    Albedo,
    Normal,
    ShadowMask,
    DarkMask,
    RippleSlope,
    WaterReflection,
    FogTable,
    CamoSource,
    /// `bitmap extern RTT mode` 2. While no scope is up the parameter's own
    /// bitmap shows, which [`FinishedRenderMethod::method`] names.
    ScopeCamera,
    LightmapDirection,
    LightmapIntensity,
    LightmapDominant,
    LightmapAnalytic,
    LightmapBump,
    /// Halo 4 and Halo 2 Anniversary, `ps_bsp_lightprobe_hybrid_refinement`,
    /// `ps_lightmap_sharpen_falloff` and `ps_bsp_lightprobe_hybrid_overlay_*`.
    LightmapRefinement,
    SharpenFalloff,
    LightmapOverlayMicro,
    LightmapOverlayMacro,
    /// The light and occlusion baked for each vertex, which the vertex stage
    /// reads: `vs_bsp_lightprobe_data`, `vs_bsp_lightprobe_ao_data`.
    VertexLight,
    VertexOcclusion,
    DynamicCube0,
    DynamicCube1,
    AnalyticGobo,
    SunGel,
    CloudTexture,
    TableCc0236,
    TableDd0236,
    TableC78d78,
    Normalization,
    Default(DefaultImage),
    /// Reach's per-BSP packed vertex wetness bitmap, read by a vertex load.
    VertexWetness,
    /// `depth_map` of Halo 3's `soft_fade`: the scene's depth by the camera
    /// planes that `common.fx` compiles in.
    SoftFadeDepth,
}

/// One bitmap of a finished shader. The bitmap's header gives its size, format
/// and mips; the pixels are read when the card wants them.
#[derive(Debug, Clone, PartialEq)]
pub struct MethodBitmap {
    pub bitmap: BitmapUse,
    /// The stored image number, read unsigned: -1 is past the end like any
    /// other, which [`BitmapRules::past_end`](crate::bitmaps::bitmap_rules::BitmapRules::past_end)
    /// turns into an image.
    pub image: u32,
    pub sampler: Sampler,
    /// Reach, Halo 4 and Halo 2 Anniversary: `<name>_lod_bias`.
    pub lod_bias: LodBias,
}

/// One parameter of a finished shader.
#[derive(Debug, Clone, PartialEq)]
pub struct FinishedParameter {
    pub name: Box<str>,
    /// The value at rest; for a bitmap its transform, scale x and y and offset
    /// x and y.
    pub value: Gen3Value,
    pub bitmap: Option<MethodBitmap>,
    /// What moves the value, or picks the bitmap's image. In a
    /// [`FinishedMaterial`] only the latter: its other functions write registers
    /// rather than parameters and stand in its [`H4Submit`].
    pub animations: Box<[Gen3Animation]>,
}

impl FinishedParameter {
    fn heap_bytes(&self) -> usize {
        let value = match &self.value {
            Gen3Value::Floats(_) | Gen3Value::Integer(_) => 0,
            Gen3Value::FloatArray(rows) => size_of_val(rows.as_slice()),
        };
        self.name.len() + value + self.animations.iter().map(|animation| size_of_val(animation) + animation.uniform.len()).sum::<usize>()
    }
}

/// When a decal draws, its `render_pass` option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecalKind {
    /// Into the surface, ahead of its light.
    PreLighting,
    PostLighting,
    Transparent,
}

// ------------------------------------------------ what the two readers share

/// Loads what a shader names and keeps what is wrong with it.
struct ShaderReader<'c, 'b> {
    cx: &'c BuildContext<'b>,
    missing: Vec<Arc<str>>,
}

impl<'c, 'b> ShaderReader<'c, 'b> {
    fn new(cx: &'c BuildContext<'b>) -> Self {
        Self { cx, missing: Vec::new() }
    }

    fn tags(&self) -> &Tags {
        self.cx
    }

    /// Two parameters that name one missing tag give one line.
    fn note(&mut self, line: impl Into<Arc<str>>) {
        let line = line.into();
        if !self.missing.contains(&line) {
            self.cx.note(Arc::clone(&line));
            self.missing.push(line);
        }
    }

    /// A reference that did not load is noted; a canceled job ends here.
    fn failed(&mut self, error: TagLoadError) -> Result<(), TagLoadError> {
        match error {
            TagLoadError::Cancelled => Err(TagLoadError::Cancelled),
            TagLoadError::NoReference => Ok(()),
            other => {
                self.note(other.to_string());
                Ok(())
            }
        }
    }

    fn header(&mut self, key: &TagKey) -> Result<Option<Arc<BitmapHeader>>, TagLoadError> {
        match self.cx.runtime::<BitmapHeader>(key, &()) {
            Ok(header) => Ok(Some(header)),
            Err(error) => {
                self.failed(error)?;
                Ok(None)
            }
        }
    }

    /// The bitmap a slot of this shape names, with its header where it loads.
    fn bitmap(&mut self, path: &str, kind: TextureKind) -> Result<(BitmapUse, Option<Arc<BitmapHeader>>), TagLoadError> {
        let key = match self.tags().key((b"bitm", path)) {
            Ok(key) => key,
            Err(error) => {
                self.failed(error)?;
                return Ok((self.empty(kind), None));
            }
        };
        let header = self.header(&key)?;
        let shown = if header.is_some() { BitmapUse::Tag(key) } else { BitmapUse::Missing(key) };
        Ok((shown, header))
    }

    /// [`Self::bitmap`] of a parameter's own reference. For the slots the
    /// kit's plain white stands without its tag and header: no slot shows it.
    fn parameter_bitmap(
        &mut self,
        path: &str,
        kind: TextureKind,
        reading: Reading,
    ) -> Result<(BitmapUse, Option<Arc<BitmapHeader>>), TagLoadError> {
        if reading == Reading::Slots && self.tags().key((b"bitm", path)).is_ok_and(|key| is_default_white(&key)) {
            return Ok((BitmapUse::Empty(DefaultImage::White), None));
        }
        self.bitmap(path, kind)
    }

    fn empty(&self, kind: TextureKind) -> BitmapUse {
        self.cx.rules().materials.empty.of(kind, self.cx)
    }

    fn take_missing(&mut self) -> Box<[Arc<str>]> {
        std::mem::take(&mut self.missing).into()
    }
}

/// The shape a slot reads, by the parameter names the kits' sources give
/// their cubes and arrays: an empty reference has no bitmap to ask.
pub(crate) fn slot_kind(parameter: &str) -> TextureKind {
    const CUBES: [&str; 3] = ["spec_blend_map", "reflection_map", "layer2_reflMap"];
    let name = parameter.to_ascii_lowercase();
    if name.ends_with("environment_map")
        || name.ends_with("cubemap")
        || CUBES.iter().any(|cube| cube.eq_ignore_ascii_case(parameter))
    {
        TextureKind::Cube
    } else if name.ends_with("_array") {
        TextureKind::D2Array
    } else {
        TextureKind::D2
    }
}

// ------------------------------------------------ Halo 3, ODST and Reach

/// A Halo 3, ODST or Reach shader as the game has it when it draws: brought up
/// to date and laid over its reference (Reach), its options in range, every
/// parameter with the option's default where the shader sets none. Of a name
/// that two options declare the first in category order counts, its default
/// and bitmap with it.
#[derive(Debug, Clone, PartialEq)]
pub struct FinishedRenderMethod {
    /// As stored, with the reference merged: options, flags,
    /// `custom_fog_setting_index`, `group_tag`, `class`, `material_names`.
    pub method: RenderMethod,
    pub definition: TagKey,
    /// (category, option) by name, in category order.
    pub options: Box<[(Box<str>, Box<str>)]>,
    /// By name, sorted. Numbers and colors, and bitmaps with sampler and
    /// transform; a value the engine gives while drawing is not among them.
    pub parameters: Box<[FinishedParameter]>,
    pub blend: AlphaBlendMode,
    /// The tag's `sort layer`; one that names none is
    /// [`GlobalSortLayer::Normal`], as the load step makes it.
    pub sort_layer: GlobalSortLayer,
    pub decal: Option<DecalKind>,
    /// What did not load, one line each.
    pub missing: Box<[Arc<str>]>,
}

impl FinishedRenderMethod {
    pub fn parameter(&self, name: &str) -> Option<&FinishedParameter> {
        let at = self.parameters.binary_search_by(|parameter| (*parameter.name).cmp(name)).ok()?;
        self.parameters.get(at)
    }

    /// The option chosen in `category`, by name.
    pub fn option(&self, category: &str) -> Option<&str> {
        self.options.iter().find(|(known, _)| **known == *category).map(|(_, option)| &**option)
    }
}

impl RuntimeTag for FinishedRenderMethod {
    type Params = MethodPlace;
    const LAYER: u8 = layer::MATERIAL;

    fn build(cx: &BuildContext<'_>, place: &MethodPlace) -> Result<Self, TagLoadError> {
        ShaderReader::new(cx).finish_method(place, Reading::Whole)
    }

    fn heap_bytes(&self) -> usize {
        let method = self
            .method
            .parameters
            .iter()
            .map(|parameter| size_of_val(parameter) + parameter.parameter_name.len() + parameter.bitmap_path.len())
            .sum::<usize>();
        method
            + self.options.iter().map(|option| size_of_val(option) + option.0.len() + option.1.len()).sum::<usize>()
            + self.parameters.iter().map(|parameter| size_of_val(parameter) + parameter.heap_bytes()).sum::<usize>()
            + self.missing.iter().map(|line| line.len()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// A render method read for its sort and its texture slots alone, as the
/// plain look draws it ([`crate::render_methods::surface_shader::surface_slots`]):
/// of its parameters only those of [`SLOT_PARAMETERS`] are finished, so no
/// other bitmap the shader names (a self-illumination map, a display's
/// numbers, the engine's camouflage distortion) is read. Their bitmaps carry
/// no Reach LOD bias, which the plain look does not use.
#[derive(Debug, PartialEq)]
pub struct SlotRenderMethod(pub Arc<FinishedRenderMethod>);

impl RuntimeTag for SlotRenderMethod {
    type Params = MethodPlace;
    const LAYER: u8 = layer::MATERIAL;

    fn build(cx: &BuildContext<'_>, place: &MethodPlace) -> Result<Self, TagLoadError> {
        ShaderReader::new(cx).finish_method(place, Reading::Slots).map(|form| Self(Arc::new(form)))
    }

    fn heap_bytes(&self) -> usize {
        RuntimeTag::heap_bytes(&*self.0)
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// How much of a shader is finished: [`FinishedRenderMethod`] and
/// [`FinishedMaterial`] read the whole, [`SlotRenderMethod`] and
/// [`SlotMaterial`] the slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reading {
    /// Every parameter, as the game draws it.
    Whole,
    /// Only the parameters of the texture slots.
    Slots,
}

impl Reading {
    /// Whether parameter `name` is finished in a shader whose slots are `slots`.
    fn takes(self, slots: &[(TextureSlot, &str)], name: &str) -> bool {
        match self {
            Self::Whole => true,
            Self::Slots => slots.iter().any(|(_, slot)| *slot == name),
        }
    }
}

type Options = OptionChain<Arc<RenderMethodOption>>;

/// The part of a Reach template inherited by its users. It has no reference
/// of its own; keep its update and specular split shared by those users.
struct ReferenceMethod(Option<RenderMethod>);

impl RuntimeTag for ReferenceMethod {
    type Params = ();
    const LAYER: u8 = layer::CHAIN;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let mut reader = ShaderReader::new(cx);
        let mut method = reader.read_method(&MethodPlace::Tag)?;
        if !method.is_template {
            return Ok(Self(None));
        }
        let (_, Some(definition)) = reader.definition(&method.definition_path)? else {
            return Ok(Self(None));
        };
        bring_up_to_date(&mut method, &definition);
        method.apply_reference_shader(&definition, None);
        let options = reader.options(&method, &definition)?;
        method.specular_step(&definition, default_roughness(&options));
        Ok(Self(Some(method)))
    }

    fn heap_bytes(&self) -> usize {
        self.0.as_ref().map_or(0, |method| {
            size_of_val(method.parameters.as_slice()) + size_of_val(method.options.as_slice())
        })
    }

    fn same(&self, old: &Self) -> bool {
        self.0 == old.0
    }
}

impl ShaderReader<'_, '_> {
    fn finish_method(mut self, place: &MethodPlace, reading: Reading) -> Result<FinishedRenderMethod, TagLoadError> {
        let rules = self.cx.rules().materials;
        let mut method = self.read_method(place)?;
        let (definition_key, definition) = self.definition(&method.definition_path)?;
        let Some(definition) = definition else {
            return self.without_definition(method, definition_key, reading);
        };

        if rules.reach_finish {
            bring_up_to_date(&mut method, &definition);
        }
        let reference = if rules.reach_finish { self.reference(&method)? } else { None };
        method.apply_reference_shader(&definition, reference.as_deref().and_then(|reference| reference.0.as_ref()));
        let options = self.options(&method, &definition)?;
        if rules.reach_finish {
            method.specular_step(&definition, default_roughness(&options));
        }

        let clock = clock_of(rules.clock, method.class);
        let biased = if rules.reach_finish && reading == Reading::Whole { self.template_textures(&method, &definition)? } else { Vec::new() };
        let mut parameters = Vec::new();
        for declared in options.declared().into_iter().filter(|declared| reading.takes(&SLOT_PARAMETERS, &declared.parameter_name)) {
            if let Some(parameter) = self.parameter(&method, declared, clock, &biased, reading)? {
                parameters.push(parameter);
            }
        }
        if reading == Reading::Whole {
            add_undeclared_bitmaps(&method, clock, &mut parameters);
        }
        parameters.sort_by(|a, b| a.name.cmp(&b.name));

        let chosen: Vec<usize> = method.options.iter().map(|&option| usize::try_from(option).unwrap_or(0)).collect();
        let options = definition
            .categories
            .iter()
            .filter_map(|category| {
                let option = definition.chosen(&category.category_name, &chosen)?;
                Some((category.category_name.as_str().into(), option.into()))
            })
            .collect();
        Ok(FinishedRenderMethod {
            blend: definition.blend_of(&chosen, method.class == RenderMethodClass::Glass),
            sort_layer: method.sort_layer.get(),
            decal: definition.is_decal().then(|| decal_kind(&RenderMethodOptions::new(&definition, &chosen))),
            definition: definition_key,
            options,
            parameters: parameters.into(),
            missing: self.take_missing(),
            method,
        })
    }

    fn read_method(&self, place: &MethodPlace) -> Result<RenderMethod, TagLoadError> {
        let unusable = |why: String| not_usable(self.cx, self.cx.key(), why);
        let tag = self.cx.own()?;
        match place {
            MethodPlace::Tag => {
                let method = RenderMethod::from_tag(&tag).map_err(|error| unusable(error.to_string()))?;
                if method.definition_path.is_empty() {
                    return Err(unusable("it names no render method definition".to_owned()));
                }
                Ok(method)
            }
            MethodPlace::Embedded(path) => {
                let held = tag.root().descend(path).ok_or_else(|| unusable(format!("it has no shader at `{path}`")))?;
                let method = RenderMethod::from_struct(&held).map_err(|error| unusable(format!("`{path}`: {error}")))?;
                if method.definition_path.is_empty() {
                    return Err(TagLoadError::NoReference);
                }
                Ok(method)
            }
        }
    }

    /// The definition at `path` and its key, which stands also for one that
    /// does not load.
    fn definition(&mut self, path: &str) -> Result<(TagKey, Option<Arc<RenderMethodDefinition>>), TagLoadError> {
        let key = self.tags().key((b"rmdf", path))?;
        match self.cx.runtime::<RenderMethodDefinition>(&key, &()) {
            Ok(definition) => Ok((key, Some(definition))),
            Err(error) => {
                self.failed(error)?;
                Ok((key, None))
            }
        }
    }

    /// The options `method` has chosen, which are in range by now.
    fn options(&mut self, method: &RenderMethod, definition: &RenderMethodDefinition) -> Result<Options, TagLoadError> {
        let cx = self.cx;
        let mut failures = Vec::new();
        let options = OptionChain::load(method, definition, |path| {
            cx.runtime::<RenderMethodOption>((b"rmop", path), &()).map_err(|error| failures.push(error)).ok()
        });
        for error in failures {
            self.failed(error)?;
        }
        Ok(options)
    }

    /// Reach's reference shader, finished as it was when its own tag loaded:
    /// with **its** definition, its own specular step included. A template
    /// takes no reference itself, so this goes one step deep.
    fn reference(&mut self, method: &RenderMethod) -> Result<Option<Arc<ReferenceMethod>>, TagLoadError> {
        if method.is_template {
            return Ok(None);
        }
        let Some((group, path)) = &method.reference else { return Ok(None) };
        let key = match self.tags().key((*group, path.as_str())) {
            Ok(key) => key,
            Err(error) => {
                self.failed(error)?;
                return Ok(None);
            }
        };
        if key == *self.cx.key() {
            self.note(format!("{}: is its own reference, which counts as none", key.name));
            return Ok(None);
        }
        match self.cx.runtime::<ReferenceMethod>(&key, &()) {
            Ok(reference) => Ok(Some(reference)),
            Err(error) => {
                self.failed(error)?;
                Ok(None)
            }
        }
    }

    /// The textures of the compiled template Reach draws `method` with, which
    /// alone carry a LOD bias. The template is the one the tool baked into the
    /// shader, else the one it names after the options
    /// (`canonical_template_path`). Kits ship few of them, so one that is not
    /// there is nothing to note.
    fn template_textures(&self, method: &RenderMethod, definition: &RenderMethodDefinition) -> Result<Vec<String>, TagLoadError> {
        let baked = method.postprocess_definition.as_ref().map(|baked| baked.template_path.as_str()).filter(|path| !path.is_empty());
        let path = baked.map_or_else(
            || {
                let count = definition.categories.len().max(method.options.len());
                let options = method.options.iter().copied().chain(std::iter::repeat(0)).take(count);
                let name: String = options.map(|option| format!("_{option}")).collect();
                format!("{}_templates\\{name}", method.definition_path)
            },
            str::to_owned,
        );
        match self.cx.tag((b"rmt2", path.as_str())) {
            Ok(tag) => Ok(RenderMethodTemplate::from_tag(&tag).map(|template| template.textures).unwrap_or_default()),
            Err(TagLoadError::Cancelled) => Err(TagLoadError::Cancelled),
            Err(_) => Ok(Vec::new()),
        }
    }

    /// One declared parameter as the shader draws with it; `None` for a value
    /// the engine gives by name while it draws.
    fn parameter(
        &mut self,
        method: &RenderMethod,
        declared: &RenderMethodOptionParameter,
        clock: Gen3Clock,
        biased: &[String],
        reading: Reading,
    ) -> Result<Option<FinishedParameter>, TagLoadError> {
        let own = method.own_parameter(declared);
        let resolved = method.resolve_parameter(declared);
        let (value, bitmap) = match &resolved.source {
            ParameterSource::Inline(ResolvedValue::Real(value)) => (Gen3Value::Floats([*value; 4]), None),
            ParameterSource::Inline(ResolvedValue::Color(color)) => (Gen3Value::Floats(*color), None),
            ParameterSource::Inline(ResolvedValue::Int(value)) => (Gen3Value::Integer(*value), None),
            ParameterSource::Inline(ResolvedValue::Bool(value)) => (Gen3Value::Integer(i32::from(*value)), None),
            ParameterSource::Inline(ResolvedValue::Bitmap(binding)) => {
                let biased = biased.contains(&resolved.name);
                let bitmap = self.method_bitmap(declared, own, binding, biased, reading)?;
                (Gen3Value::Floats(own.map_or(IDENTITY_TRANSFORM, transform)), Some(bitmap))
            }
            ParameterSource::Extern(source) if resolved.parameter_type == RenderMethodParameterType::Bitmap => {
                let bitmap = self.extern_bitmap(*source, declared, biased.contains(&resolved.name))?;
                (Gen3Value::Floats(IDENTITY_TRANSFORM), Some(bitmap))
            }
            // A debug tint nobody set: white, without weight.
            ParameterSource::Extern(RenderMethodExtern::DebugTint) => (Gen3Value::Floats([1.0, 1.0, 1.0, 0.0]), None),
            ParameterSource::Extern(_) => return Ok(None),
        };
        // An engine value is not the shader's to animate.
        let animations = match &resolved.source {
            ParameterSource::Inline(_) => own.map(|own| animations(own, clock)).unwrap_or_default(),
            ParameterSource::Extern(_) => Vec::new(),
        };
        Ok(Some(FinishedParameter { name: resolved.name.into(), value, bitmap, animations: animations.into() }))
    }

    fn method_bitmap(
        &mut self,
        declared: &RenderMethodOptionParameter,
        own: Option<&RenderMethodParameter>,
        binding: &BitmapBinding,
        biased: bool,
        reading: Reading,
    ) -> Result<MethodBitmap, TagLoadError> {
        let own = own.filter(|own| !own.bitmap_path.is_empty());
        // The bake fills an empty reference with a white bitmap of the kit;
        // here an empty slot stays one.
        let named = own.is_some() || !declared.default_bitmap_path.is_empty();
        let (bitmap, header) = if named {
            self.parameter_bitmap(&binding.bitmap_path, slot_kind(&declared.parameter_name), reading)?
        } else {
            (self.empty(slot_kind(&declared.parameter_name)), None)
        };
        let bitmap = match binding.extern_texture_mode {
            Some(RenderMethodBitmapExternMode::TextureCameraZ) => BitmapUse::Extern(ExternTexture::ScopeCamera),
            Some(RenderMethodBitmapExternMode::Screen) => BitmapUse::Extern(ExternTexture::SceneCopy),
            // No such picture is drawn here, and the game shows the bitmap
            // while it has none either.
            Some(
                RenderMethodBitmapExternMode::TextureCamera
                | RenderMethodBitmapExternMode::Mirror
                | RenderMethodBitmapExternMode::Refraction
                | RenderMethodBitmapExternMode::Scope,
            )
            | None => bitmap,
        };
        let constant = own.and_then(|own| constant_image(own, header.as_deref()?));
        let lod_bias = match (biased, &header) {
            (true, Some(header)) => reach_lod_bias(own.map(|own| (own.bitmap_flags, own.bitmap_sharpen_mode)), header),
            (true, None) => ENGINE_TEXTURE_BIAS,
            (false, _) => LodBias::NONE,
        };
        Ok(MethodBitmap {
            bitmap,
            image: constant.unwrap_or(u32::from(binding.bitmap_index as u16)),
            sampler: Sampler {
                address: [binding.address_mode_x, binding.address_mode_y],
                address_w: binding.address_mode_x,
                filter: binding.filter_mode,
                mips: [None, None],
            },
            lod_bias,
        })
    }

    /// A texture an option takes from the engine.
    fn extern_bitmap(&mut self, source: RenderMethodExtern, declared: &RenderMethodOptionParameter, biased: bool) -> Result<MethodBitmap, TagLoadError> {
        use ExternTexture as Texture;
        use RenderMethodExtern as Extern;
        let own = |address: BitmapAddressMode, filter: BitmapFilterMode| Sampler {
            address: [address; 2],
            address_w: address,
            filter,
            mips: [None, None],
        };
        // The tables end at their edges: the entries of a grazing view are the
        // last ones, not a mix with the first (Halo 3 Sapien `0x14081BA07`).
        let clamped = own(BitmapAddressMode::Clamp, BitmapFilterMode::Bilinear);
        let cube = own(BitmapAddressMode::Clamp, BitmapFilterMode::Trilinear);
        let authored = own(declared.default_address_mode.get(), declared.default_filter_mode.get());
        let (bitmap, sampler) = match source {
            Extern::TextureCookTorranceCc0236 => (BitmapUse::Extern(Texture::TableCc0236), clamped),
            Extern::TextureCookTorranceDd0236 => (BitmapUse::Extern(Texture::TableDd0236), clamped),
            Extern::TextureCookTorranceC78d78 => (BitmapUse::Extern(Texture::TableC78d78), clamped),
            Extern::TextureDynamicEnvironmentMap0 => (BitmapUse::Extern(Texture::DynamicCube0), cube),
            Extern::TextureDynamicEnvironmentMap1 => (BitmapUse::Extern(Texture::DynamicCube1), cube),
            Extern::ActiveCamoDistortionTexture => {
                (self.bitmap(r"rasterizer\active_camouflage_distortion", TextureKind::D2)?.0, authored)
            }
            Extern::SceneLdrTexture
            | Extern::SceneHdrTexture
            | Extern::TextureGlobalTargetTexaccum
            | Extern::TextureGlobalTargetRefraction => (BitmapUse::Extern(Texture::SceneColor), clamped),
            Extern::TextureGlobalTargetNormal => (BitmapUse::Extern(Texture::Normal), clamped),
            Extern::TextureGlobalTargetZ => (BitmapUse::Extern(Texture::Depth), clamped),
            Extern::TextureGlobalTargetReflection => (BitmapUse::Extern(Texture::WaterReflection), clamped),
            Extern::ShadowMask => (BitmapUse::Extern(Texture::ShadowMask), clamped),
            Extern::TextureLightprobeTexture | Extern::DualVmfDirectionPs => (BitmapUse::Extern(Texture::LightmapDirection), clamped),
            Extern::TextureDominantLightIntensityMap => (BitmapUse::Extern(Texture::LightmapDominant), clamped),
            Extern::DualVmfIntensityPs => (BitmapUse::Extern(Texture::LightmapIntensity), clamped),
            _ => (self.empty(slot_kind(&declared.parameter_name)), authored),
        };
        let lod_bias = if biased { ENGINE_TEXTURE_BIAS } else { LodBias::NONE };
        Ok(MethodBitmap { bitmap, image: 0, sampler, lod_bias })
    }

    /// A shader whose definition does not load draws nothing of its own; its
    /// bitmaps are kept for the plain picture.
    fn without_definition(mut self, method: RenderMethod, definition: TagKey, reading: Reading) -> Result<FinishedRenderMethod, TagLoadError> {
        let clock = clock_of(self.cx.rules().materials.clock, method.class);
        let mut parameters = Vec::new();
        for own in method.parameters.iter().filter(|own| is_bitmap(own) && !own.parameter_name.is_empty() && reading.takes(&SLOT_PARAMETERS, &own.parameter_name)) {
            if parameters.iter().any(|known: &FinishedParameter| *known.name == *own.parameter_name) {
                continue;
            }
            let kind = slot_kind(&own.parameter_name);
            let bitmap = if own.bitmap_path.is_empty() { self.empty(kind) } else { self.parameter_bitmap(&own.bitmap_path, kind, reading)?.0 };
            let axis = |flag: i16, mode: BitmapAddressMode| {
                if own.bitmap_flags & flag != 0 {
                    mode
                } else if own.bitmap_flags & bitmap_flags::ADDRESS != 0 {
                    own.bitmap_address_mode
                } else {
                    BitmapAddressMode::Wrap
                }
            };
            let address = [
                axis(bitmap_flags::ADDRESS_X, own.bitmap_address_mode_x),
                axis(bitmap_flags::ADDRESS_Y, own.bitmap_address_mode_y),
            ];
            let filter = if own.bitmap_flags & bitmap_flags::FILTER != 0 { own.bitmap_filter_mode } else { BitmapFilterMode::Trilinear };
            parameters.push(FinishedParameter {
                name: own.parameter_name.as_str().into(),
                value: Gen3Value::Floats(transform(own)),
                bitmap: Some(MethodBitmap {
                    bitmap,
                    image: u32::from(own.real_parameter as i16 as u16),
                    sampler: Sampler { address, address_w: address[0], filter, mips: [None, None] },
                    lod_bias: LodBias::NONE,
                }),
                animations: animations(own, clock).into(),
            });
        }
        parameters.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(FinishedRenderMethod {
            sort_layer: match method.sort_layer.get() {
                GlobalSortLayer::Invalid => GlobalSortLayer::Normal,
                named => named,
            },
            blend: AlphaBlendMode::Opaque,
            decal: None,
            definition,
            options: Box::default(),
            parameters: parameters.into(),
            missing: self.take_missing(),
            method,
        })
    }
}

/// Reach's bias for a texture without a sharpen mode of the shader's own: -0.5
/// (tool `0x1411623C0`).
const ENGINE_TEXTURE_BIAS: LodBias = LodBias { mode: 10, by_height: false };

/// Reach's steps over a shader's own fields. Each asks for its own group and
/// version, but `version_update`, which is the `shader` group's.
fn bring_up_to_date(method: &mut RenderMethod, definition: &RenderMethodDefinition) {
    if method.class == RenderMethodClass::Shader {
        method.version_update(definition);
    }
    method.water_version_update();
    method.terrain_version_update();
}

/// The `analytical_roughness` of a shader that sets none.
fn default_roughness(options: &Options) -> Option<f32> {
    let declared = options.parameters().find(|parameter| parameter.parameter_name == "analytical_roughness")?;
    Some(declared.default_real_value)
}

/// ODST's screen shaders run more input names on the clock than its others
/// (`sub_14096D0E0`).
fn clock_of(game: Gen3Clock, class: RenderMethodClass) -> Gen3Clock {
    if game == Gen3Clock::ScaledIndexShift && class == RenderMethodClass::Screen { Gen3Clock::ScaledIndexScreen } else { game }
}

fn decal_kind(options: &RenderMethodOptions<'_>) -> DecalKind {
    match options.get(RenderMethodCategory::RenderPass) {
        Some(DecalRenderPass::PostLighting) => DecalKind::PostLighting,
        Some(DecalRenderPass::Transparent) => DecalKind::Transparent,
        Some(DecalRenderPass::PreLighting) | None => DecalKind::PreLighting,
    }
}

fn is_bitmap(parameter: &RenderMethodParameter) -> bool {
    parameter.parameter_type.is_some_and(|kind| kind.get() == RenderMethodParameterType::Bitmap)
}

/// A bitmap's scale and offset at rest. Tool's
/// `render_method_update_real_parameter` starts from identity and takes only
/// the shader's own functions; the option's `default bitmap scale` is not
/// used.
fn transform(parameter: &RenderMethodParameter) -> [f32; 4] {
    use RenderMethodAnimatedParameterType as Kind;
    let mut transform = IDENTITY_TRANSFORM;
    for animated in &parameter.animated_parameters {
        let (Some(kind), Some(function)) = (animated.parameter_type, animated.function.as_ref()) else { continue };
        let value = function.evaluate(0.0, 0.0);
        match kind.get() {
            Kind::ScaleUniform => transform[..2].fill(value),
            Kind::ScaleX => transform[0] = value,
            Kind::ScaleY => transform[1] = value,
            Kind::TranslationX => transform[2] = value,
            Kind::TranslationY => transform[3] = value,
            Kind::Value | Kind::Color | Kind::FrameIndex | Kind::Alpha => {}
        }
    }
    transform
}

/// The functions that move `parameter`. A constant one is in the value at rest
/// already.
fn animations(parameter: &RenderMethodParameter, clock: Gen3Clock) -> Vec<Gen3Animation> {
    use RenderMethodAnimatedParameterType as Kind;
    let name = &parameter.parameter_name;
    parameter
        .animated_parameters
        .iter()
        .filter_map(|animated| {
            let function = animated.function.as_ref().filter(|function| function.as_constant().is_none())?;
            let writes = match animated.parameter_type?.get() {
                Kind::Color => Gen3Animated::Color,
                Kind::ScaleUniform => Gen3Animated::ScaleUniform,
                Kind::Value | Kind::ScaleX => Gen3Animated::First,
                Kind::ScaleY => Gen3Animated::Second,
                Kind::TranslationX => Gen3Animated::Third,
                Kind::TranslationY | Kind::Alpha => Gen3Animated::Fourth,
                Kind::FrameIndex => Gen3Animated::Frame,
            };
            let uniform = match (writes, is_bitmap(parameter)) {
                (Gen3Animated::Frame, _) => format!("UserParameterTexture_{name}"),
                (_, true) => format!("UserParameter_{name}_xform"),
                (_, false) => format!("UserParameter_{name}"),
            };
            Some(Gen3Animation {
                uniform,
                writes,
                function: function.clone(),
                input: FunctionName::of(&animated.input_name),
                range: FunctionName::of(&animated.range_name),
                period: animated.time_period_in_seconds,
                clock,
                material: None,
            })
        })
        .collect()
}

/// The image a constant `frame index` function picks. It is chosen among the
/// bitmap's images as a moving one is, whatever image number the shader
/// stores.
fn constant_image(own: &RenderMethodParameter, header: &BitmapHeader) -> Option<u32> {
    let frame = own.animated_parameters.iter().find(|animated| {
        animated.parameter_type.is_some_and(|kind| kind.get() == RenderMethodAnimatedParameterType::FrameIndex)
            && animated.function.is_some()
    })?;
    let value = frame.function.as_ref()?.as_constant()?;
    let last = u32::try_from(header.images.len()).ok()?.checked_sub(1)?;
    Some(((value % (last + 1) as f32).floor() as u32).min(last))
}

/// The transforms of bitmaps that no option declares but the family's source
/// reads by name: a water's bump maps.
fn add_undeclared_bitmaps(method: &RenderMethod, clock: Gen3Clock, parameters: &mut Vec<FinishedParameter>) {
    for own in method.parameters.iter().filter(|own| is_bitmap(own) && !own.parameter_name.is_empty()) {
        if parameters.iter().any(|known| *known.name == *own.parameter_name) {
            continue;
        }
        parameters.push(FinishedParameter {
            name: own.parameter_name.as_str().into(),
            value: Gen3Value::Floats(transform(own)),
            bitmap: None,
            animations: animations(own, clock).into(),
        });
    }
}

// ------------------------------------------------ Halo 4 and Halo 2 Anniversary

/// A Halo 4 or Halo 2 Anniversary `material` with its shader's facts and its
/// submit constants.
#[derive(Debug, Clone, PartialEq)]
pub struct FinishedMaterial {
    pub material: Material,
    pub shader: TagKey,
    /// The shader's `flags` ([`blam_tags::material::shader_flags`]). Whether a
    /// material takes the atmosphere's fog is not among them: that is
    /// [`H4Submit::takes_atmosphere_fog`].
    pub shader_flags: u32,
    pub submit: H4Submit,
    /// The shader's parameters in the order `c_material::postprocess` walks
    /// them: the bitmaps first, then numbers, integers, switches and colors,
    /// each kind in the shader's own order. The light sampler's albedo lays
    /// its layers in this order.
    pub parameters: Box<[FinishedParameter]>,
    pub missing: Box<[Arc<str>]>,
}

impl FinishedMaterial {
    pub fn parameter(&self, name: &str) -> Option<&FinishedParameter> {
        self.parameters.iter().find(|parameter| *parameter.name == *name)
    }

    /// A decal's one technique (`techniques_decals.fxh`) writes the albedo
    /// target. It draws after the lights under the material's `decal post
    /// lighting`, ahead of them otherwise.
    pub fn decal(&self) -> Option<DecalKind> {
        const DECAL_POST_LIGHTING: u8 = 1 << 1;
        (self.shader_flags & shader_flags::IS_DECAL != 0).then_some(if self.material.flags & DECAL_POST_LIGHTING != 0 {
            DecalKind::PostLighting
        } else {
            DecalKind::PreLighting
        })
    }
}

impl RuntimeTag for FinishedMaterial {
    type Params = MethodPlace;
    const LAYER: u8 = layer::MATERIAL;

    fn build(cx: &BuildContext<'_>, place: &MethodPlace) -> Result<Self, TagLoadError> {
        ShaderReader::new(cx).finish_material(place, Reading::Whole)
    }

    fn heap_bytes(&self) -> usize {
        self.material.parameters.iter().map(material_parameter_bytes).sum::<usize>()
            + self.submit.heap_bytes()
            + self.parameters.iter().map(|parameter| size_of_val(parameter) + parameter.heap_bytes()).sum::<usize>()
            + self.missing.iter().map(|line| line.len()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// [`SlotRenderMethod`] of a material. It is baked whole but for its bitmaps:
/// of its parameters only those of [`MATERIAL_SLOT_PARAMETERS`] are finished,
/// and only their bitmaps are looked for. The other textures of its
/// [`H4Submit`] stand as the bake's white, which the plain look does not draw.
#[derive(Debug, PartialEq)]
pub struct SlotMaterial(pub Arc<FinishedMaterial>);

impl RuntimeTag for SlotMaterial {
    type Params = MethodPlace;
    const LAYER: u8 = layer::MATERIAL;

    fn build(cx: &BuildContext<'_>, place: &MethodPlace) -> Result<Self, TagLoadError> {
        ShaderReader::new(cx).finish_material(place, Reading::Slots).map(|form| Self(Arc::new(form)))
    }

    fn heap_bytes(&self) -> usize {
        RuntimeTag::heap_bytes(&*self.0)
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl ShaderReader<'_, '_> {
    fn finish_material(mut self, place: &MethodPlace, reading: Reading) -> Result<FinishedMaterial, TagLoadError> {
        let tag = self.cx.own()?;
        let material = match place {
            MethodPlace::Tag => Material::from_tag(&tag),
            MethodPlace::Embedded(path) => {
                let held = tag.root().descend(path);
                let held = held.ok_or_else(|| not_usable(self.cx, self.cx.key(), format!("it has no material at `{path}`")))?;
                Material::from_struct(&held)
            }
        };
        if material.shader.is_empty() {
            return Err(match place {
                MethodPlace::Tag => not_usable(self.cx, self.cx.key(), "it names no material shader"),
                MethodPlace::Embedded(_) => TagLoadError::NoReference,
            });
        }
        let shader_key = self.tags().key((b"mats", material.shader.as_str()))?;
        let shader = self.cx.runtime::<MaterialShader>(&shader_key, &())?;
        let baked = self.bake(&material, &shader, reading)?;

        let mut parameters = Vec::with_capacity(shader.parameters.len());
        for kind in MaterialParameterType::ALL {
            let taken = |declared: &&MaterialParameter| declared.kind == kind && reading.takes(&MATERIAL_SLOT_PARAMETERS, &declared.name);
            for declared in shader.parameters.iter().filter(taken) {
                parameters.push(self.material_parameter(&material, declared, &baked, reading)?);
            }
        }
        let hologram = if shader.flags & shader_flags::IS_BLENDED_HOLOGRAM != 0 {
            Some(HologramKind::Blended)
        } else {
            (shader.flags & shader_flags::IS_HOLOGRAM != 0).then_some(HologramKind::Plain)
        };
        Ok(FinishedMaterial {
            submit: H4Submit::new(baked, hologram, material.sort_offset),
            material,
            shader: shader_key,
            shader_flags: shader.flags,
            parameters: parameters.into(),
            missing: self.take_missing(),
        })
    }

    /// `c_material::postprocess`. It asks of a bitmap whether its tag is there
    /// and whether it is a cube; a texture that `reading` leaves out asks
    /// nothing.
    fn bake(&mut self, material: &Material, shader: &MaterialShader, reading: Reading) -> Result<BakedMaterial, TagLoadError> {
        let cx = self.cx;
        let failures = RefCell::new(Vec::new());
        let find = |parameter: &str, path: &str| -> Option<bool> {
            if !reading.takes(&MATERIAL_SLOT_PARAMETERS, parameter) {
                return None;
            }
            let key = Tags::key(cx, (b"bitm", path)).ok()?;
            if !cx.exists(&key) {
                return None;
            }
            // The white one is no cube, and no slot shows it: that it is there
            // is all the slots need.
            if reading == Reading::Slots && is_default_white(&key) {
                return Some(false);
            }
            // One that is there but does not read keeps its place, and is
            // `Missing` below.
            match cx.runtime::<BitmapHeader>(&key, &()) {
                Ok(header) => Some(is_cube(&header)),
                Err(error) => {
                    failures.borrow_mut().push(error);
                    Some(false)
                }
            }
        };
        let baked = bake(material, shader, &find);
        for error in failures.into_inner() {
            self.failed(error)?;
        }
        Ok(baked)
    }

    fn material_parameter(
        &mut self,
        material: &Material,
        declared: &MaterialParameter,
        baked: &BakedMaterial,
        reading: Reading,
    ) -> Result<FinishedParameter, TagLoadError> {
        let source = material.parameter(&declared.name).unwrap_or(declared);
        let mut animations: Box<[Gen3Animation]> = Box::default();
        let (value, bitmap) = match declared.kind {
            MaterialParameterType::Real => (Gen3Value::Floats(baked_lanes(baked, declared, usize::from(declared.register_count))), None),
            MaterialParameterType::Color => {
                let lanes = if declared.register_count >= 4 { 4 } else { 3 };
                (Gen3Value::Floats(baked_lanes(baked, declared, lanes)), None)
            }
            MaterialParameterType::Int | MaterialParameterType::Bool => (Gen3Value::Integer(source.int_bool), None),
            MaterialParameterType::Bitmap => {
                let texture = find_texture(baked, declared);
                let transform = texture
                    .filter(|texture| !texture.vertex && texture.sampler < TEXTURE_TRANSFORM_REGISTERS.1)
                    .and_then(|texture| baked.texture_constants.get(usize::from(texture.sampler)))
                    .copied()
                    .unwrap_or(IDENTITY_TRANSFORM);
                let bitmap = match texture {
                    Some(texture) => Some(self.material_bitmap(source, declared, texture, reading)?),
                    None => None,
                };
                let frame = texture.and_then(|texture| baked.functions.get(texture.frame_index_function?));
                animations = frame.and_then(|frame| self.material_frame(&declared.name, &frame.function)).into_iter().collect();
                (Gen3Value::Floats(transform), bitmap)
            }
        };
        Ok(FinishedParameter { name: declared.name.as_str().into(), value, bitmap, animations })
    }

    /// `function` as what picks the image of texture `name`. Without a curve it
    /// picks the first.
    fn material_frame(&self, name: &str, function: &MaterialFunctionParameter) -> Option<Gen3Animation> {
        Some(Gen3Animation {
            uniform: format!("{name}Texture"),
            writes: Gen3Animated::Frame,
            function: function.function.clone()?,
            input: FunctionName::of(&function.input_name),
            range: FunctionName::of(&function.range_name),
            period: function.time_period,
            clock: self.cx.rules().materials.clock,
            material: Some(Arc::new(MaterialFunction::of(function))),
        })
    }

    fn material_bitmap(
        &mut self,
        source: &MaterialParameter,
        declared: &MaterialParameter,
        texture: &BakedTexture,
        reading: Reading,
    ) -> Result<MethodBitmap, TagLoadError> {
        let kind = slot_kind(&declared.name);
        // The runtime submit clears a sampler with an unusable authored
        // reference (Halo 4 Sapien 0x140C279A0). Retain that reference even
        // when the postprocess used a white bitmap to lay out the register.
        let authored = source.bitmap.as_deref().filter(|path| !path.is_empty());
        let baked = Some(texture.bitmap.as_str()).filter(|path| *path != DEFAULT_BITMAP);
        let unresolved = || [&source.bitmap_path, &declared.bitmap_path].into_iter().map(String::as_str).find(|path| !path.is_empty());
        let bitmap = match (h4_extern_texture(texture), authored.or(baked).or_else(unresolved)) {
            (Some(picture), _) => BitmapUse::Extern(picture),
            (None, Some(path)) => self.parameter_bitmap(path, kind, reading)?.0,
            (None, None) => self.empty(kind),
        };
        Ok(MethodBitmap {
            bitmap,
            image: 0,
            sampler: h4_sampler(texture),
            lod_bias: LodBias { mode: texture.mip_bias_mode & 0xF, by_height: false },
        })
    }
}

/// Whether `bitmap` is the kit's plain white, [`DEFAULT_BITMAP`], which stands
/// for a bitmap that is not set. The plain look has no slot for it.
pub(crate) fn is_default_white(bitmap: &TagKey) -> bool {
    bitmap.name.as_str() == DEFAULT_BITMAP
}

fn is_cube(header: &BitmapHeader) -> bool {
    header.images.first().is_some_and(|image| image.bitmap_type.get() == BitmapType::CubeMap)
}

fn find_texture<'a>(baked: &'a BakedMaterial, declared: &MaterialParameter) -> Option<&'a BakedTexture> {
    baked.textures.iter().find(|texture| texture.vertex == declared.is_vertex() && texture.parameter == declared.name)
}

/// The `count` lanes the bake left for a number or color, zero where its
/// register is none of the material's.
fn baked_lanes(baked: &BakedMaterial, declared: &MaterialParameter, count: usize) -> [f32; 4] {
    let (vectors, first) = if declared.is_vertex() {
        (&baked.real_vertex_vectors, VERTEX_REGISTERS.0)
    } else {
        (&baked.real_vectors, PIXEL_REGISTERS.0)
    };
    let mut value = [0.0; 4];
    let start = declared.register_index.checked_sub(first).map(|slot| usize::from(slot) * 4 + usize::from(declared.register_offset));
    if let Some(held) = start.and_then(|start| vectors.as_flattened().get(start..)) {
        for (lane, held) in value.iter_mut().zip(held).take(count) {
            *lane = *held;
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::kit;

    #[test]
    fn slots_of_cubes_and_arrays_are_known_by_name() {
        assert_eq!(slot_kind("environment_map"), TextureKind::Cube);
        assert_eq!(slot_kind("flat_environment_map"), TextureKind::Cube);
        assert_eq!(slot_kind("layer2_reflMap"), TextureKind::Cube);
        assert_eq!(slot_kind("detail_array"), TextureKind::D2Array);
        assert_eq!(slot_kind("base_map"), TextureKind::D2, "the control");
    }

    /// Reach's headset: its `base_map` sets flag 0x20 with a sharpen mode of
    /// 12, a bias of -1. The controls: a texture without the flag has mode 10,
    /// and Halo 3 has no bias at all.
    #[test]
    fn a_reach_shader_keeps_its_textures_bias() {
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let headset = kit
            .tags()
            .runtime::<FinishedRenderMethod>((b"rmsh", r"objects\cinematics\headset\shaders\headset"), &MethodPlace::Tag)
            .expect("the headset's shader finishes");
        let bias = |name: &str| headset.parameter(name).and_then(|parameter| parameter.bitmap.as_ref()).map(|bitmap| bitmap.lod_bias.mode);
        assert_eq!(bias("base_map"), Some(12));
        let others: Vec<u8> = headset
            .parameters
            .iter()
            .filter(|parameter| &*parameter.name != "base_map")
            .filter_map(|parameter| parameter.bitmap.as_ref())
            .map(|bitmap| bitmap.lod_bias.mode)
            .collect();
        assert!(others.contains(&10), "{others:?}");
        assert!(headset.parameters.is_sorted_by(|a, b| a.name < b.name), "sorted, no name twice");
    }

    /// Finishing twice gives one answer, and every option of the definition
    /// has a choice.
    #[test]
    fn a_halo_3_shader_finishes_the_same_every_time() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let read = || {
            kit.tags()
                .runtime::<FinishedRenderMethod>((b"rmsh", r"objects\characters\marine\shaders\equipment"), &MethodPlace::Tag)
                .expect("the shader finishes")
        };
        let first = read();
        assert!(first.same(&read()));
        assert!(first.option("blend_mode").is_some() && first.option("no such category").is_none());
        assert!(first.parameter("base_map").is_some_and(|map| matches!(map.bitmap, Some(MethodBitmap { bitmap: BitmapUse::Tag(_), .. }))));
        assert!(first.parameters.iter().filter_map(|parameter| parameter.bitmap.as_ref()).all(|bitmap| bitmap.lod_bias == LodBias::NONE));
    }

    #[test]
    fn a_source_file_is_found_whatever_its_letter_case() {
        let text = |files: &[(&str, &str)]| ShaderText { files: files.iter().map(|(name, text)| ((*name).into(), SourceText::of(text))).collect() };
        let shader = text(&[("a.fx", "one"), ("Core\\b.fxh", "two")]);
        assert_eq!(shader.file(r"core\B.fxh").map(|file| &*file.text), Some("two"));
        assert!(shader.file("b.fxh").is_none());
        assert!(shader.same(&text(&[("a.fx", "one"), ("Core\\b.fxh", "two")])));
        assert!(!shader.same(&text(&[("a.fx", "one"), ("Core\\b.fxh", "three")])));
    }
}
