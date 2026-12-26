//! Halo 2's `shader` tag as the game has it once it is loaded: the shader's
//! parameters, what its template lets it change, and every pass of every level
//! of detail with its values ([`Dx9Pass`]). Level, object, decorator, light
//! pass and HUD draw from this one form; nothing that draws reads the tag, its
//! template or a pass.
//!
//! The step the game runs over a shader first (`shader_postprocess`, Sapien
//! 0x80B7C0, which calls 0x831990) removes what the template doesn't know:
//! 109 of the kit's shaders have a value their picture never shows.

use super::passes::{EMBLEM_INPUT, H2ShaderPass, ParameterLevel, Parameters, resolve_parameter};
use super::template::{H2TemplateCategory, bitmap_reference, flag_bits, read_categories};
use super::{Dx9ParameterValue, Dx9Pass, H2ShaderSwitches, H2ShaderTemplate, H2TemplateLevel, H2TemplateParameter, ParameterKind};
use crate::objects::object_functions::names::FunctionName;
use crate::render::parameter_animation::{Dx9Animation, Dx9AnimationKind, animation_function};
use crate::render::render_layers_dx9::{DX9_LAYER_COUNT, Dx9Layer};
use crate::render::render_primitive_halo2::{LAST_SORT_LAYER, LAYER_TRANSPARENT, render_layer_of, shader_sort_layer};
use crate::render_methods::render_state_dx9::Dx9DepthBias;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::{TagKey, TagLoadError, TagReferenceAt, TagStruct};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

/// A Halo 2 shader with its template, for every level of detail it draws.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2Shader {
    pub template: TagKey,
    pub lighting: H2ShaderLighting,
    /// Highest detail first. A level the shader's `shader LOD bias` never
    /// reaches is not here. One entry, without passes, for a template without
    /// levels.
    pub levels: Box<[Halo2ShaderLevel]>,
    /// Bits by the places of the options: `water`, `sort first`, `no active
    /// camo`.
    pub flags: u16,
    /// The shader tag's group.
    pub group: u32,
    /// 0 to 3, from the flags `water` and `sort first`
    /// ([`shader_sort_layer`]).
    pub sort_layer: u8,
    /// Bit n for each render layer the template draws in, at any of
    /// [`Self::levels`]; 10 and 11 are the shadow's generate and apply.
    pub available_layers: u32,
    /// The passes and maps that did not load, one line each.
    pub missing: Box<[Arc<str>]>,
}

/// One level of detail.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2ShaderLevel {
    /// The level is used below this size of the part on a 480-line screen, in
    /// pixels, down to the next level's (0xA7D620); infinite for the first.
    pub max_pixels: f32,
    /// The passes of each [`Dx9Layer`], in template order, each at the
    /// implementation the layer draws ([`Dx9Layer::implementation`]). The four
    /// lightmap layers so hold the lightmap pass's four implementations, and
    /// the light layers one pass at the kind of light they are for. Empty for
    /// a layer the template doesn't draw, one of whose passes did not load,
    /// or whose pass has no such implementation (the water's lightmap pass
    /// has the first alone).
    ///
    /// [`Dx9Layer::ActiveCamo`] holds the passes of the engine's own
    /// camouflage shader, but for a shader flagged `no active camo`.
    pub layers: [Box<[Dx9Pass]>; DX9_LAYER_COUNT],
    /// Bit n for each render layer the template's passes of this level draw
    /// in, loaded or not: what a part drawn at this level is drawn in (Sapien
    /// 0x82CBE7 takes the drawn level's bits).
    pub available_layers: u32,
}

/// Two scales every pass of a shader reads through the externs, for objects
/// and levels alike (0xA7D860).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2ShaderLighting {
    /// `lightmap specular brightness`.
    pub specular_brightness: f32,
    /// `lightmap ambient bias`: an object's ambient light is multiplied by one
    /// plus this.
    pub ambient_bias: f32,
}

/// The options of a shader's `flags`, each at its bit.
const SHADER_FLAGS: [&str; 3] = ["water", "sort first", NO_ACTIVE_CAMO];
const NO_ACTIVE_CAMO: &str = "no active camo";

/// The parameter naming the bump map the active camo layer reads.
const ACTIVE_CAMO_BUMP_MAP: &str = "active_camo_bump_map";
/// What the engine's camouflage shader calls the map it reads there.
const BUMP_MAP: &str = "bump_map";

impl Halo2Shader {
    /// Whether its `flags` have `water`: a section drawn with it reads the
    /// active BSP's first water definition in vertex registers c21 to c25
    /// (MCC Sapien `0xAA7C20`, `[shader+22h] & 1` before `0x812340`).
    pub fn water(&self) -> bool {
        SHADER_FLAGS.iter().position(|name| *name == "water").is_some_and(|bit| self.flags & (1 << bit) != 0)
    }

    /// Whether it draws in a layer other than the transparent one, so that its
    /// parts go on the opaque list.
    pub fn opaque_layers(&self) -> bool {
        self.available_layers & !(1 << LAYER_TRANSPARENT) != 0
    }

    /// Whether it draws in the transparent layer, so that its parts are
    /// sorted.
    pub fn transparent(&self) -> bool {
        self.available_layers & (1 << LAYER_TRANSPARENT) != 0
    }

    /// The bitmap parameter `name` as the first pass that reads it has it: the
    /// bitmap's path, and how often the map repeats along u and v. `None`
    /// where no pass reads it, or it is empty.
    pub fn bitmap(&self, name: &str) -> Option<(&str, [f32; 2])> {
        let own = Dx9Layer::ALL.into_iter().filter(|layer| *layer != Dx9Layer::ActiveCamo);
        let level = self.levels.first()?;
        own.flat_map(|layer| &level.layers[layer as usize]).find_map(|pass| {
            let named = pass.parameters.iter().find(|(parameter, _)| parameter == name).map(|(_, value)| value);
            let value = named.or_else(|| pass.textures.iter().find(|texture| texture.parameter == name).map(|texture| &texture.value));
            match value {
                Some(Dx9ParameterValue::Bitmap(path)) => Some((path.as_str(), pass.scale(name))),
                _ => None,
            }
        })
    }

    /// The first pass of the first level, at its first implementation,
    /// whichever layer it names: all a HUD widget draws its shader with.
    pub fn first_pass(&self) -> Option<&Dx9Pass> {
        self.levels.first()?.layers.iter().flatten().find(|pass| pass.place == 0 && pass.implementation == 0)
    }
}

impl RuntimeTag for Halo2Shader {
    type Params = ();
    const LAYER: u8 = layer::MATERIAL;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        shader_postprocess_halo2(cx, cx.own()?.root())
    }

    fn heap_bytes(&self) -> usize {
        let animation = |animations: &[Dx9Animation]| animations.iter().map(|one| size_of::<Dx9Animation>() + one.function.to_bytes().len()).sum::<usize>();
        let value = |value: &Dx9ParameterValue| match value {
            Dx9ParameterValue::Bitmap(text) | Dx9ParameterValue::Extern(text) => text.len(),
            Dx9ParameterValue::Value(_) | Dx9ParameterValue::Color(_) | Dx9ParameterValue::Missing => 0,
        };
        let pass = |pass: &Dx9Pass| {
            size_of::<Dx9Pass>()
                + pass.path.len()
                + pass.vertex_shader.len()
                + pass.textures.iter().map(|one| size_of_val(one) + one.parameter.len() + one.mode.len() + value(&one.value)).sum::<usize>()
                + pass.parameters.iter().map(|one| size_of_val(one) + one.0.len() + value(&one.1)).sum::<usize>()
                + pass.vertex_constants.iter().map(|one| size_of_val(one) + one.parameter.len()).sum::<usize>()
                + pass.animations.iter().map(|(name, list)| name.len() + animation(list)).sum::<usize>()
                + pass.image_animations.iter().map(|(name, one)| name.len() + animation(std::slice::from_ref(one))).sum::<usize>()
                + pass.scales.keys().map(|name| size_of::<(String, [f32; 2])>() + name.len()).sum::<usize>()
        };
        let levels = self.levels.iter().map(|level| size_of_val(level) + level.layers.iter().flatten().map(pass).sum::<usize>());
        levels.sum::<usize>() + self.missing.iter().map(|line| line.len()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// What a shader could not be made with, as the shader's own failure: a
/// template that is not there is no missing shader. What stops the whole job
/// goes on as it is.
fn not_usable(cx: &BuildContext<'_>, error: TagLoadError) -> TagLoadError {
    let why: Arc<str> = match error {
        TagLoadError::Cancelled | TagLoadError::Changed { .. } | TagLoadError::Cyclic { .. } => return error,
        TagLoadError::NoReference => "it names no template".into(),
        TagLoadError::UnknownGroup(_)
        | TagLoadError::NotFound { .. }
        | TagLoadError::Unreadable { .. }
        | TagLoadError::NotUsable { .. } => error.to_string().into(),
    };
    TagLoadError::NotUsable { file: format!("{}.shader", cx.key().name), why }
}

/// The lines for [`Halo2Shader::missing`], each once.
struct Missing<'a, 'c> {
    cx: &'a BuildContext<'c>,
    lines: Vec<Arc<str>>,
}

impl Missing<'_, '_> {
    fn note(&mut self, line: String) {
        if !self.lines.iter().any(|known| **known == *line) {
            let line: Arc<str> = line.into();
            self.cx.note(Arc::clone(&line));
            self.lines.push(line);
        }
    }

    /// A tag that did not load is noted; a canceled job ends here.
    fn failed(&mut self, error: TagLoadError) -> Result<(), TagLoadError> {
        match error {
            TagLoadError::Cancelled | TagLoadError::Changed { .. } | TagLoadError::Cyclic { .. } => Err(error),
            TagLoadError::NoReference => Ok(()),
            _ => {
                self.note(error.to_string());
                Ok(())
            }
        }
    }
}

/// The parameters a shader may set: those of its template and of its `light
/// response`. (No kit tag names one; the step looks in it all the same.)
struct ListedParameters<'a> {
    template: &'a H2ShaderTemplate,
    response: Box<[H2TemplateCategory]>,
}

impl ListedParameters<'_> {
    fn iter(&self) -> impl Iterator<Item = &H2TemplateParameter> {
        self.template.categories.iter().chain(&self.response).flat_map(|category| &category.parameters)
    }

    /// The parameter of that name **and** kind (0x831C90).
    fn get(&self, name: &str, kind: ParameterKind) -> Option<&H2TemplateParameter> {
        self.iter().find(|parameter| parameter.name.as_ref() == name && parameter.kind == Some(kind))
    }
}

/// What a shader hands every pass it draws.
struct ShaderValues {
    parameters: Parameters,
    template: Parameters,
    scales: BTreeMap<String, [f32; 2]>,
    image_animations: BTreeMap<String, Dx9Animation>,
    depth_bias: Dx9DepthBias,
    switches: H2ShaderSwitches,
    /// [`ShaderFields::implementation`].
    implementation: Option<usize>,
}

/// What an animation property drives, by its `type`. The rotation axes drive
/// nothing: the compiler has no flag for them.
fn animation_kind(property: &str) -> Option<Dx9AnimationKind> {
    Some(match property {
        "bitmap scale uniform" => Dx9AnimationKind::ScaleUniform,
        "bitmap scale x" => Dx9AnimationKind::ScaleX,
        "bitmap scale y" => Dx9AnimationKind::ScaleY,
        "bitmap scale z" => Dx9AnimationKind::ScaleZ,
        "bitmap translation x" => Dx9AnimationKind::TranslationX,
        "bitmap translation y" => Dx9AnimationKind::TranslationY,
        "bitmap translation z" => Dx9AnimationKind::TranslationZ,
        "bitmap rotation angle" => Dx9AnimationKind::Rotation,
        "value" => Dx9AnimationKind::Value,
        "color" => Dx9AnimationKind::Color,
        _ => return None,
    })
}

fn read_animation(property: TagStruct<'_>, kind: Dx9AnimationKind) -> Option<Dx9Animation> {
    let named = |field: &str| Some(property.string_id(field)).filter(|name| !name.is_empty()).map(FunctionName::of);
    Some(Dx9Animation {
        kind,
        period: property.real("time period"),
        held_input: named("input name"),
        range_input: named("range name"),
        function: Arc::new(animation_function(&property)?),
        moves: OnceLock::new(),
    })
}

/// How often a map repeats before anything moves it: the shader's own scales
/// at rest, `uniform` for both axes and `x` and `y` over it, and `inherited`
/// for an axis it leaves out or sets to nothing above 0.
fn scale_at_rest(animations: &[Dx9Animation], inherited: f32) -> [f32; 2] {
    let at_rest = |kind: Dx9AnimationKind| {
        let animation = animations.iter().find(|animation| animation.kind == kind)?;
        Some(animation.function.evaluate(0.0, 0.0)).filter(|scale| scale.is_finite())
    };
    let uniform = at_rest(Dx9AnimationKind::ScaleUniform);
    [Dx9AnimationKind::ScaleX, Dx9AnimationKind::ScaleY]
        .map(|axis| at_rest(axis).or(uniform).filter(|scale| *scale > 0.0).unwrap_or(inherited))
}

/// What the compiler makes of a value's or a color's `properties`, each with
/// whether it is one of the parameter's own `kind`: the number or the color
/// at rest where they give one, and the animation that runs.
///
/// A parameter is animated only if one of its functions varies (0x838578 asks
/// 0x6DF0F0). Then the draw runs the first property, varying or not, as the
/// kind the pass reads (0xA80C06 takes the first overlay, 0xA7CC41 its kind),
/// and the result stays a number. Else the first property of its own kind is
/// read once, at 0 (0x83D212 for a color, 0x83D2DC for a value), and becomes
/// the parameter's constant, which a pixel stage gets in bytes.
fn compiled_animation(properties: Vec<(bool, Dx9Animation)>, kind: Dx9AnimationKind) -> (Option<[f32; 3]>, Vec<Dx9Animation>) {
    if properties.iter().any(|(_, animation)| !animation.function.is_constant()) {
        return (None, properties.into_iter().take(1).map(|(_, animation)| animation).collect());
    }
    let own = properties.iter().find(|(own, _)| *own).map(|(_, animation)| {
        if kind == Dx9AnimationKind::Color {
            let color = animation.function.evaluate_color(0.0, 0.0);
            [color.red, color.green, color.blue]
        } else {
            [animation.function.evaluate(0.0, 0.0); 3]
        }
    });
    (own, Vec::new())
}

/// What the shader `root` hands its passes, after the step that deletes every
/// parameter and animation its template and light response don't take
/// (0x831990).
fn shader_values(root: TagStruct<'_>, listed: &ListedParameters<'_>) -> ShaderValues {
    shader_values_in(root, listed, ShaderFields::SHADER)
}

/// [`shader_values`] with the shader's parameters in the block
/// `fields.parameters`, after the load step only where `fields.load_step`.
fn shader_values_in(root: TagStruct<'_>, listed: &ListedParameters<'_>, fields: ShaderFields) -> ShaderValues {
    const PLAIN: [f32; 2] = [1.0; 2];
    let mut values = ShaderValues {
        parameters: Parameters::new(),
        template: Parameters::new(),
        scales: BTreeMap::new(),
        image_animations: BTreeMap::new(),
        // Added to the bias of every pass it draws, whichever layer (0xA7D860).
        depth_bias: Dx9DepthBias {
            offset: root.real("Added depth bias offset"),
            slope_scale: root.real("Added depth bias slope scale"),
        },
        switches: H2ShaderSwitches {
            specular_type: root.int("specular type") as i32,
            lightmap_type: root.int("lightmap type") as i32,
        },
        implementation: fields.implementation,
    };
    for parameter in listed.iter() {
        if values.template.contains_key(&*parameter.name) {
            continue;
        }
        if parameter.kind == Some(ParameterKind::Bitmap) {
            values.scales.insert(parameter.name.to_string(), [parameter.inherited_scale(); 2]);
        }
        let level = ParameterLevel {
            kind: parameter.kind,
            bitmap: parameter.default_bitmap.as_ref().map(|bitmap| bitmap.path.clone()).unwrap_or_default(),
            value: parameter.default_value,
            color: parameter.default_color,
            animations: Vec::new(),
        };
        values.template.insert(parameter.name.to_string(), level);
    }
    let mut hidden = false;
    let emblem = FunctionName::of(EMBLEM_INPUT);
    for parameter in root.elements(fields.parameters) {
        let name = parameter.string_id("name");
        let Some(kind) = ParameterKind::named(&parameter.option("type")) else { continue };
        let Some(taken) = listed.get(name, kind) else { continue };
        if values.parameters.contains_key(name) {
            continue;
        }
        let mut animations = Vec::new();
        // A value's or a color's animations run as its own kind, each with
        // whether it was written for that kind.
        let own = match kind {
            ParameterKind::Value => Some((Dx9AnimationKind::Value, "value")),
            ParameterKind::Color => Some((Dx9AnimationKind::Color, "color")),
            ParameterKind::Bitmap | ParameterKind::Switch => None,
        };
        let mut numbers = Vec::new();
        for property in parameter.elements("animation properties") {
            let drives = property.option("type");
            if !taken.takes_animation_after(&drives, fields.load_step) {
                continue;
            }
            if let Some((own, name)) = own {
                numbers.extend(read_animation(property, own).map(|animation| (drives == name, animation)));
            } else if drives == "bitmap index" {
                if let Some(animation) = read_animation(property, Dx9AnimationKind::Value) {
                    values.image_animations.entry(name.to_owned()).or_insert(animation);
                }
            } else if let Some(animation) = animation_kind(&drives).and_then(|kind| read_animation(property, kind)) {
                animations.push(animation);
            }
        }
        if kind == ParameterKind::Bitmap {
            values.scales.insert(name.to_owned(), scale_at_rest(&animations, taken.inherited_scale()));
        }
        // Only a player has an emblem, which a preview's object is not.
        let shows_emblem = numbers.iter().map(|(_, animation)| animation).chain(&animations).any(|animation| animation.held_input == Some(emblem));
        hidden |= shows_emblem;
        let mut value = parameter.real("const value");
        let mut color = parameter.rgb("const color");
        if let Some((own, _)) = own {
            let (rest, runs) = compiled_animation(numbers, own);
            animations = runs;
            match (rest, own) {
                (Some(rest), Dx9AnimationKind::Color) => color = rest,
                (Some([rest, ..]), _) => value = rest,
                (None, _) => {}
            }
        }
        let level = ParameterLevel {
            kind: Some(kind),
            bitmap: bitmap_reference(parameter, "bitmap").map(|bitmap| bitmap.name.to_owned()).unwrap_or_default(),
            value: if shows_emblem { 0.0 } else { value },
            color,
            animations,
        };
        values.parameters.insert(name.to_owned(), level);
    }
    if hidden {
        values.parameters.values_mut().for_each(|level| level.animations.clear());
    }
    values.scales.retain(|_, scale| *scale != PLAIN);
    values
}

/// A pass of a level, as its template names it.
struct LevelPass<'a> {
    render_layer: u8,
    place: u16,
    path: &'a str,
    /// `None` for one that did not load.
    pass: Option<Arc<H2ShaderPass>>,
}

fn read_level<'a>(level: &'a H2TemplateLevel, missing: &mut Missing<'_, '_>) -> Result<Vec<LevelPass<'a>>, TagLoadError> {
    let mut passes = Vec::with_capacity(level.passes.len());
    for (place, (render_layer, tag)) in level.passes.iter().enumerate() {
        let pass = match missing.cx.runtime::<H2ShaderPass>(tag, &()) {
            Ok(pass) => Some(pass),
            Err(error) => {
                missing.failed(error)?;
                None
            }
        };
        passes.push(LevelPass { render_layer: *render_layer, place: u16::try_from(place).unwrap_or(u16::MAX), path: &tag.path, pass });
    }
    Ok(passes)
}

/// The passes `layer` draws of a level, all or none: a layer without one of
/// its passes would show what the missing one was to cover.
fn layer_passes(layer: Dx9Layer, passes: &[LevelPass<'_>], values: &ShaderValues) -> Box<[Dx9Pass]> {
    let Some(render_layer) = render_layer_of(layer.tag_name()) else { return Box::default() };
    let drawn: Option<Box<[Dx9Pass]>> = passes
        .iter()
        .filter(|entry| entry.render_layer == render_layer)
        .map(|entry| {
            let pass = entry.pass.as_ref()?;
            let mut pass = pass.with_parameters(entry.path, values.implementation.unwrap_or(layer.implementation()), &values.parameters, &values.template)?;
            // What the shader says of a parameter goes to the passes that read it.
            let reads = |name: &String| {
                pass.textures.iter().any(|texture| texture.parameter == *name) || pass.parameters.iter().any(|(parameter, _)| parameter == name)
            };
            let scales = values.scales.iter().filter(|(name, _)| reads(name)).map(|(name, scale)| (name.clone(), *scale)).collect();
            let images = values.image_animations.iter().filter(|(name, _)| reads(name)).map(|(name, one)| (name.clone(), one.clone())).collect();
            pass.scales = scales;
            pass.image_animations = images;
            pass.place = entry.place;
            pass.depth_bias = pass.depth_bias + values.depth_bias;
            pass.switches = values.switches;
            Some(pass)
        })
        .collect();
    drawn.unwrap_or_default()
}

/// What the size on screen is multiplied by before a level is picked, by the
/// name of the `shader LOD bias` (table 0xE38718): each is how much larger the
/// part must be to keep its detail. `None` never leaves the first level. A
/// running cutscene makes `cinematic` 2, which a preview has none of.
fn lod_factor(bias: &str) -> Option<f32> {
    match bias {
        "4 times size" => Some(0.25),
        "2 times size" => Some(0.5),
        "1/2 size" => Some(2.0),
        "1/4 size" => Some(4.0),
        "never" => None,
        "lowest" => Some(0.0),
        // `none`, `cinematic`.
        _ => Some(1.0),
    }
}

/// The levels of a template a shader reaches, by their places, each with the
/// size below which it is used. The game takes the first level whose
/// `projected diameter` the size reaches (0xA7D620); the last one's counts as
/// 0 (0x83BAA0).
fn reached_levels(levels: &[H2TemplateLevel], factor: Option<f32>) -> Vec<(usize, f32)> {
    let mut reached = Vec::new();
    let mut below = f32::INFINITY;
    for (at, level) in levels.iter().enumerate() {
        let last = at + 1 == levels.len();
        let from = match factor {
            Some(factor) if !last && level.projected_diameter > 0.0 => level.projected_diameter / factor,
            _ => 0.0,
        };
        if from < below {
            reached.push((at, below));
            below = from;
        }
        if below <= 0.0 {
            break;
        }
    }
    reached
}

/// The engine's own camouflage shader (`globals\globals`, `rasterizer data`,
/// `global shader`), which it draws in place of every shader not flagged `no
/// active camo` on that layer
/// (`rasterizer_visible_section_build_rendered_geometry`). It keeps its own
/// parameters but for the bump map, which is `bump`: that of the shader it
/// stands in for. A kit without one draws no camouflage.
fn camouflage_passes(bump: Option<String>, missing: &mut Missing<'_, '_>) -> Result<Box<[Dx9Pass]>, TagLoadError> {
    let cx = missing.cx;
    let globals = match cx.tag((b"matg", r"globals\globals")) {
        Ok(globals) => globals,
        Err(TagLoadError::NotFound { .. } | TagLoadError::NoReference) => return Ok(Box::default()),
        Err(error) => {
            missing.failed(error)?;
            return Ok(Box::default());
        }
    };
    let Some(global) = globals.root().descend("rasterizer data[0]").and_then(|data| data.reference("global shader")) else {
        return Ok(Box::default());
    };
    let shader = match cx.tag(global) {
        Ok(shader) => shader,
        Err(error) => {
            missing.failed(error)?;
            return Ok(Box::default());
        }
    };
    let root = shader.root();
    let Some(template) = root.reference("template") else { return Ok(Box::default()) };
    let template = match cx.runtime::<H2ShaderTemplate>(template, &()) {
        Ok(template) => template,
        Err(error) => {
            missing.failed(error)?;
            return Ok(Box::default());
        }
    };
    let Some(level) = template.levels.first() else { return Ok(Box::default()) };
    let passes = read_level(level, missing)?;
    let values = shader_values(root, &ListedParameters { template: &template, response: Box::default() });
    let mut drawn = layer_passes(Dx9Layer::ActiveCamo, &passes, &values);
    if let Some(bump) = bump {
        for pass in &mut drawn {
            pass.parameters.retain(|(name, _)| name != BUMP_MAP);
            let at = pass.parameters.partition_point(|(name, _)| name.as_str() < BUMP_MAP);
            pass.parameters.insert(at, (BUMP_MAP.to_owned(), Dx9ParameterValue::Bitmap(bump.clone())));
        }
    }
    Ok(drawn)
}

/// Where a tag that is drawn with a template keeps its shader: a `shader`'s
/// `template` and `parameters`, a sprite `.particle`'s `shader template` and
/// `shader parameters` (the same `global_shader_parameter_block`). Both build
/// their postprocess from them with the same step (Sapien 0x818960, from the
/// shader's 0x8314B0 at 0x8316A5 and the particle's 0x6C6000 at 0x6C607B).
#[derive(Debug, Clone, Copy)]
struct ShaderFields {
    template: &'static str,
    parameters: &'static str,
    /// Whether the active camo layer is made: a particle has no such layer.
    camouflage: bool,
    /// Whether the shader's load step (0x831990) runs before the postprocess.
    /// A shader's does (0x80B82B); a particle's 0x6C6000 hands its parameters
    /// to 0x818960 as they are, so only what the compiler refuses is left out
    /// ([`H2TemplateParameter::takes_animation_after`]).
    load_step: bool,
    /// The implementation of every pass, where the draw names one of its own
    /// instead of its layer's ([`Dx9Layer::implementation`]).
    implementation: Option<usize>,
}

impl ShaderFields {
    const SHADER: Self = Self { template: "template", parameters: "parameters", camouflage: true, load_step: true, implementation: None };
    /// A sprite's draw takes implementation 0 (Sapien `0xA975F1`).
    const PARTICLE: Self =
        Self { template: "shader template", parameters: "shader parameters", camouflage: false, load_step: false, implementation: Some(0) };
    /// A particle model's draw takes implementation 1 (Sapien `0x6461E6`).
    const PARTICLE_MODEL: Self = Self { camouflage: false, implementation: Some(1), ..Self::SHADER };
}

/// A Halo 2 sprite `.particle`'s shader: its template's passes with its own
/// `shader parameters`, as a shader's are made ([`ShaderFields`]).
pub fn particle_shader_halo2(cx: &BuildContext<'_>, root: TagStruct<'_>) -> Result<Halo2Shader, TagLoadError> {
    shader_postprocess_with(cx, root, ShaderFields::PARTICLE)
}

/// The `shader` of a Halo 2 particle model as the model draws it
/// ([`ShaderFields::PARTICLE_MODEL`]).
pub fn particle_model_shader_halo2(cx: &BuildContext<'_>, shader: TagReferenceAt<'_>) -> Result<Halo2Shader, TagLoadError> {
    shader_postprocess_with(cx, cx.tag(shader)?.root(), ShaderFields::PARTICLE_MODEL)
}

/// `shader_postprocess` (Sapien 0x80B7C0) with what the compiler makes of its
/// result: the shader of `cx`, whose tag is `root`, brought together with its
/// template and its passes.
fn shader_postprocess_halo2(cx: &BuildContext<'_>, root: TagStruct<'_>) -> Result<Halo2Shader, TagLoadError> {
    shader_postprocess_with(cx, root, ShaderFields::SHADER)
}

fn shader_postprocess_with(cx: &BuildContext<'_>, root: TagStruct<'_>, fields: ShaderFields) -> Result<Halo2Shader, TagLoadError> {
    let named: TagReferenceAt<'_> = root.reference(fields.template).ok_or_else(|| not_usable(cx, TagLoadError::NoReference))?;
    let template = cx.runtime::<H2ShaderTemplate>(named, &()).map_err(|error| not_usable(cx, error))?;
    let mut missing = Missing { cx, lines: Vec::new() };

    let response = match (root.reference("light response"), &template.light_response) {
        (Some(own), _) => Some(cx.tag(own)),
        (None, Some(inherited)) => Some(cx.tag(inherited)),
        (None, None) => None,
    };
    let response = match response {
        Some(Ok(tag)) => read_categories(tag.root()),
        Some(Err(error)) => {
            missing.failed(error)?;
            Box::default()
        }
        None => Box::default(),
    };
    let values = shader_values_in(root, &ListedParameters { template: &template, response }, fields);

    let flags = if fields.camouflage { flag_bits(root, "flags", &SHADER_FLAGS) } else { 0 };
    let camouflage = if !fields.camouflage || root.has_flag("flags", NO_ACTIVE_CAMO) {
        None
    } else {
        let bump = resolve_parameter(&values.parameters, &values.template, &Parameters::new(), ACTIVE_CAMO_BUMP_MAP, Some(ParameterKind::Bitmap));
        let bump = if let Dx9ParameterValue::Bitmap(path) = bump { Some(path) } else { None };
        Some(camouflage_passes(bump, &mut missing)?)
    };

    // The game leaves the highlight's pass out for a shader with no specular.
    let specular = root.option("specular type") != "none";
    let mut levels = Vec::new();
    let mut available_layers = 0;
    for (at, max_pixels) in reached_levels(&template.levels, lod_factor(&root.option("shader LOD bias"))) {
        let passes = read_level(&template.levels[at], &mut missing)?;
        let level_layers = passes.iter().fold(0, |layers, pass| layers | (1u32 << pass.render_layer));
        available_layers |= level_layers;
        let layers = Dx9Layer::ALL.map(|layer| match (layer, &camouflage) {
            (Dx9Layer::ActiveCamo, Some(camouflage)) => camouflage.clone(),
            (Dx9Layer::LightSpecular, _) if !specular => Box::default(),
            _ => layer_passes(layer, &passes, &values),
        });
        levels.push(Halo2ShaderLevel { max_pixels, layers, available_layers: level_layers });
    }
    if levels.is_empty() {
        levels.push(Halo2ShaderLevel { max_pixels: f32::INFINITY, layers: std::array::from_fn(|_| Box::default()), available_layers: 0 });
    }

    note_missing_bitmaps(&levels, &mut missing);
    Ok(Halo2Shader {
        template: Tags::key(cx, named)?,
        lighting: H2ShaderLighting {
            specular_brightness: root.real_or("lightmap specular brightness", 1.0),
            ambient_bias: root.real("lightmap ambient bias"),
        },
        levels: levels.into(),
        flags,
        group: cx.key().group,
        // A `.particle` has no such flags, and the engine sorts every
        // particle in the last layer.
        sort_layer: if fields.load_step { shader_sort_layer(root) } else { LAST_SORT_LAYER },
        available_layers,
        missing: missing.lines.into(),
    })
}

/// A bitmap that is named and not there is no empty reference: it keeps its
/// name in the passes and draws the game's picture for a missing one, and the
/// shader says so.
fn note_missing_bitmaps(levels: &[Halo2ShaderLevel], missing: &mut Missing<'_, '_>) {
    let passes = levels.iter().flat_map(|level| level.layers.iter().flatten());
    let values = passes.flat_map(|pass| pass.parameters.iter().map(|(_, value)| value).chain(pass.textures.iter().map(|texture| &texture.value)));
    let named: BTreeSet<&str> = values
        .filter_map(|value| match value {
            Dx9ParameterValue::Bitmap(path) => Some(path.as_str()),
            _ => None,
        })
        .collect();
    for path in named {
        if !missing.cx.exists((b"bitm", path)) {
            missing.note(TagLoadError::NotFound { file: format!("{path}.bitmap") }.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::FunctionsAt;
    use crate::render::parameter_animation::{AnimationOwner, animated_vector};
    use crate::render_methods::material_rules::ConstantPrecision;
    use blam_tags::tag_function::{FunctionType, H2Function};
    use blam_tags::{StringIdData, TagFieldData, TagFile, TagReferenceData};

    fn new(group: &str) -> TagFile {
        TagFile::new(blam_tags::test_kits::definition(&format!("halo2_mcc/{group}.json"))).unwrap()
    }

    fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
        tag.root_mut().field_path_mut(path).unwrap_or_else(|| panic!("no {path}")).set(value).unwrap();
    }

    fn set_option(tag: &mut TagFile, path: &str, option: &str) {
        let index = tag.root().field_path(path).and_then(|field| field.option_index(option));
        let value = index.unwrap_or_else(|| panic!("no {option} in {path}")) as i16;
        set(tag, path, TagFieldData::ShortEnum { value, name: None });
    }

    fn set_flag(tag: &mut TagFile, path: &str, flag: &str) {
        let mut root = tag.root_mut();
        root.field_path_mut(path).unwrap_or_else(|| panic!("no {path}")).flag_mut(flag).unwrap_or_else(|| panic!("no {flag}")).set(true).unwrap();
    }

    fn set_name(tag: &mut TagFile, path: &str, name: &str) {
        set(tag, path, TagFieldData::StringId(StringIdData { string: name.to_owned() }));
    }

    fn add(tag: &mut TagFile, path: &str) {
        let mut root = tag.root_mut();
        root.field_path_mut(path).unwrap_or_else(|| panic!("no {path}")).as_block_mut().unwrap().add_element();
    }

    fn reference(group: [u8; 4], path: &str) -> TagFieldData {
        TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())) })
    }

    /// A template whose first category has `parameters`, by name and type.
    fn template_with(parameters: &[(&str, &str)]) -> TagFile {
        let mut tag = new("shader_template");
        add(&mut tag, "categories");
        for (at, (name, kind)) in parameters.iter().enumerate() {
            add(&mut tag, "categories[0]/parameters");
            set_name(&mut tag, &format!("categories[0]/parameters[{at}]/name"), name);
            set_option(&mut tag, &format!("categories[0]/parameters[{at}]/type"), kind);
        }
        tag
    }

    /// Adds a parameter to a shader and returns its path.
    fn add_parameter(shader: &mut TagFile, name: &str, kind: &str) -> String {
        let at = shader.root().elements("parameters").len();
        add(shader, "parameters");
        let path = format!("parameters[{at}]");
        set_name(shader, &format!("{path}/name"), name);
        set_option(shader, &format!("{path}/type"), kind);
        path
    }

    /// Adds an animation that holds at `value`.
    fn animate(shader: &mut TagFile, parameter: &str, property: &str, value: f32) {
        animate_with(shader, parameter, property, &H2Function::new_constant(value));
    }

    fn animate_with(shader: &mut TagFile, parameter: &str, property: &str, function: &H2Function) {
        let at = shader.root().elements(&format!("{parameter}/animation properties")).len();
        add(shader, &format!("{parameter}/animation properties"));
        let path = format!("{parameter}/animation properties[{at}]");
        set_option(shader, &format!("{path}/type"), property);
        for (byte, stored) in function.to_bytes().into_iter().enumerate() {
            add(shader, &format!("{path}/function/data"));
            set(shader, &format!("{path}/function/data[{byte}]/Value"), TagFieldData::CharInteger(stored as i8));
        }
    }

    /// Adds an animation that rises from 0 to 1 over its second.
    fn animate_ramp(shader: &mut TagFile, parameter: &str, property: &str) {
        let mut ramp = H2Function::new(FunctionType::Identity);
        ramp.set_clamp_range(0.0, 1.0).unwrap();
        animate_with(shader, parameter, property, &ramp);
    }

    fn values_of(shader: &TagFile, template: &TagFile) -> ShaderValues {
        let template = H2ShaderTemplate::read(template.root());
        shader_values(shader.root(), &ListedParameters { template: &template, response: Box::default() })
    }

    /// `shader`'s parameters as a particle has them: with no load step.
    fn particle_values_of(shader: &TagFile, template: &TagFile) -> ShaderValues {
        let template = H2ShaderTemplate::read(template.root());
        let fields = ShaderFields { load_step: false, ..ShaderFields::SHADER };
        shader_values_in(shader.root(), &ListedParameters { template: &template, response: Box::default() }, fields)
    }

    /// 0x831990: a parameter goes unless the template has its name and type,
    /// a value's animation unless the template's is `animated`; a bitmap's
    /// also needs its own flag, and what is refused leaves the template's
    /// `bitmap scale`.
    #[test]
    fn a_shader_keeps_what_its_template_takes() {
        let mut template = template_with(&[("still", "value"), ("moving", "value"), ("base_map", "bitmap"), ("detail_map", "bitmap")]);
        for at in 1..4 {
            set_flag(&mut template, &format!("categories[0]/parameters[{at}]/flags"), "animated");
        }
        set_flag(&mut template, "categories[0]/parameters[2]/bitmap animation flags", "scale uniform");
        set(&mut template, "categories[0]/parameters[3]/bitmap scale", TagFieldData::Real(16.0));
        set(&mut template, "categories[0]/parameters[3]/default bitmap", reference(*b"bitm", "default_detail"));

        let mut shader = new("shader");
        for (name, kind) in [("still", "value"), ("moving", "value"), ("base_map", "bitmap"), ("detail_map", "bitmap"), ("stray", "value"), ("moving", "color")] {
            let parameter = add_parameter(&mut shader, name, kind);
            match kind {
                "value" => {
                    set(&mut shader, &format!("{parameter}/const value"), TagFieldData::Real(0.75));
                    animate_ramp(&mut shader, &parameter, "value");
                }
                "bitmap" => {
                    animate(&mut shader, &parameter, "bitmap scale uniform", 2.0);
                    animate(&mut shader, &parameter, "bitmap scale x", 8.0);
                }
                _ => {}
            }
        }
        let values = values_of(&shader, &template);
        let mut kept: Vec<_> = values.parameters.iter().map(|(name, level)| (name.as_str(), level.kind, level.animations.len())).collect();
        kept.sort_by_key(|kept| kept.0);
        assert_eq!(kept, [
            ("base_map", Some(ParameterKind::Bitmap), 1),
            ("detail_map", Some(ParameterKind::Bitmap), 0),
            ("moving", Some(ParameterKind::Value), 1),
            ("still", Some(ParameterKind::Value), 0),
        ]);
        assert_eq!(values.parameters["still"].value, 0.75);
        assert_eq!(values.scales.get("base_map"), Some(&[2.0; 2]));
        assert_eq!(values.scales.get("detail_map"), Some(&[16.0; 2]));
        // It has the map and leaves it empty, so the template's is not asked.
        let map = resolve_parameter(&values.parameters, &values.template, &Parameters::new(), "detail_map", Some(ParameterKind::Bitmap));
        assert_eq!(map, Dx9ParameterValue::Missing);
        let without = values_of(&new("shader"), &template);
        let map = resolve_parameter(&without.parameters, &without.template, &Parameters::new(), "detail_map", Some(ParameterKind::Bitmap));
        assert_eq!(map, Dx9ParameterValue::Bitmap("default_detail".to_owned()));
    }

    #[test]
    fn a_wrong_group_in_a_bitmap_slot_does_not_name_a_missing_bitmap() {
        let template = template_with(&[("base_map", "bitmap")]);
        let mut shader = new("shader");
        let base = add_parameter(&mut shader, "base_map", "bitmap");
        set(&mut shader, &format!("{base}/bitmap"), reference(*b"scen", "same_name_as_a_bitmap"));
        let values = values_of(&shader, &template);
        let map = resolve_parameter(&values.parameters, &values.template, &Parameters::new(), "base_map", Some(ParameterKind::Bitmap));
        assert_eq!(map, Dx9ParameterValue::Missing);

        set(&mut shader, &format!("{base}/bitmap"), reference(*b"bitm", "named_bitmap"));
        let values = values_of(&shader, &template);
        let map = resolve_parameter(&values.parameters, &values.template, &Parameters::new(), "base_map", Some(ParameterKind::Bitmap));
        assert_eq!(map, Dx9ParameterValue::Bitmap("named_bitmap".to_owned()));
    }

    /// The game joins a pass's constant to the shader's animation by name
    /// alone (0x8391A5) and runs it as the pass's own kind (0xA7CC41); the
    /// constant a pass of the other kind has is not the shader's.
    #[test]
    fn a_pass_parameter_runs_the_animation_of_its_name_as_its_own_kind() {
        let mut template = template_with(&[("brightness", "value")]);
        set_flag(&mut template, "categories[0]/parameters[0]/flags", "animated");
        let mut shader = new("shader");
        let brightness = add_parameter(&mut shader, "brightness", "value");
        set(&mut shader, &format!("{brightness}/const value"), TagFieldData::Real(1.5));
        animate_ramp(&mut shader, &brightness, "value");
        let values = values_of(&shader, &template);
        let mut passes = Vec::new();
        for (place, kind) in ["value", "color"].into_iter().enumerate() {
            let mut pass = new("shader_pass");
            add_parameter(&mut pass, "brightness", kind);
            add(&mut pass, "implementations");
            set(&mut pass, "implementations[0]/vertex shader", reference(*b"vrtx", "test_vertex_shader"));
            passes.push(entry("overlay", place as u16, Some(Arc::new(H2ShaderPass::read(pass.root())))));
        }
        let layers = layer_passes(Dx9Layer::Overlay, &passes, &values);
        let [value, color] = layers.as_ref() else { panic!("both implementations must draw") };
        assert_eq!(value.parameters[0].1, Dx9ParameterValue::Value(1.5));
        let owner = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY };
        let animated = animated_vector(&value.animations["brightness"], 0.5, owner).unwrap();
        let precision = ConstantPrecision::Unorm8;
        assert_eq!(precision.pixel_constant([1.5; 4], false), [1.0; 4]);
        assert_eq!(precision.pixel_constant(animated, true), [0.5; 4]);
        assert_eq!(precision.pixel_constant(animated, false), [127.0 / 255.0; 4]);
        assert_ne!(color.parameters[0].1, Dx9ParameterValue::Value(1.5));
        // As a color the same ramp is a gray of whole bytes.
        let gray = animated_vector(&color.animations["brightness"], 0.5, owner).unwrap();
        assert_eq!(gray, [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0]);
    }

    /// 0x838578: a parameter whose functions all hold still is not animated.
    /// The first of its own kind is its constant, which a pixel stage gets in
    /// bytes; the tag's `const value` is not read.
    #[test]
    fn a_function_that_holds_still_is_the_constant() {
        let mut template = template_with(&[("brightness", "value")]);
        set_flag(&mut template, "categories[0]/parameters[0]/flags", "animated");
        let mut shader = new("shader");
        let brightness = add_parameter(&mut shader, "brightness", "value");
        set(&mut shader, &format!("{brightness}/const value"), TagFieldData::Real(0.75));
        animate(&mut shader, &brightness, "value", 0.5);
        let values = values_of(&shader, &template);
        let level = &values.parameters["brightness"];
        assert_eq!((level.value, level.animations.len()), (0.5, 0));
    }

    /// A particle's postprocess skips 0x831990, so a value keeps a property
    /// written for another kind: a varying one runs as the value (0x837C84,
    /// 0xA7CC41), the first of the list alone (0xA80C06); one that holds still
    /// is passed over for the value's own (0x83D2DC).
    #[test]
    fn a_particles_value_runs_an_animation_of_another_kind() {
        let mut template = template_with(&[("brightness", "value")]);
        set_flag(&mut template, "categories[0]/parameters[0]/flags", "animated");
        let owner = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY };

        let mut varying = new("shader");
        let brightness = add_parameter(&mut varying, "brightness", "value");
        set(&mut varying, &format!("{brightness}/const value"), TagFieldData::Real(0.75));
        animate_ramp(&mut varying, &brightness, "color");
        animate(&mut varying, &brightness, "value", 0.125);
        let level = &particle_values_of(&varying, &template).parameters["brightness"];
        assert_eq!(level.animations.len(), 1);
        assert_eq!(animated_vector(&level.animations, 0.5, owner), Some([0.5; 4]));
        // A shader's load step deletes the color's, and leaves the value's.
        let level = &values_of(&varying, &template).parameters["brightness"];
        assert_eq!((level.value, level.animations.len()), (0.125, 0));

        let mut still = new("shader");
        let brightness = add_parameter(&mut still, "brightness", "value");
        set(&mut still, &format!("{brightness}/const value"), TagFieldData::Real(0.75));
        animate(&mut still, &brightness, "color", 0.25);
        let level = &particle_values_of(&still, &template).parameters["brightness"];
        assert_eq!((level.value, level.animations.len()), (0.75, 0));
    }

    fn pass_with(depths: &[&str]) -> Arc<H2ShaderPass> {
        let mut tag = new("shader_pass");
        for (at, depth) in depths.iter().enumerate() {
            add(&mut tag, "implementations");
            set(&mut tag, &format!("implementations[{at}]/vertex shader"), reference(*b"vrtx", "test_vertex_shader"));
            add(&mut tag, &format!("implementations[{at}]/depth state"));
            set_option(&mut tag, &format!("implementations[{at}]/depth"), depth);
            set(&mut tag, &format!("implementations[{at}]/depth state[0]/depth bias"), TagFieldData::Real(-0.5));
            set(&mut tag, &format!("implementations[{at}]/depth state[0]/depth bias slope scale"), TagFieldData::Real(2.0));
        }
        Arc::new(H2ShaderPass::read(tag.root()))
    }

    fn entry(layer: &str, place: u16, pass: Option<Arc<H2ShaderPass>>) -> LevelPass<'static> {
        LevelPass { render_layer: render_layer_of(layer).unwrap(), place, path: "pass", pass }
    }

    /// Every pass draws at its own bias and its shader's, added; a pass whose
    /// depth is not `custom` has none of its own, whatever its state holds.
    #[test]
    fn a_shaders_depth_bias_adds_to_each_passes_own() {
        let passes = [entry("overlay", 0, Some(pass_with(&["custom"]))), entry("overlay", 1, Some(pass_with(&["default opaque"])))];
        let biases = |shader: &TagFile| -> Vec<Dx9DepthBias> {
            let values = values_of(shader, &new("shader_template"));
            layer_passes(Dx9Layer::Overlay, &passes, &values).iter().map(|pass| pass.depth_bias).collect()
        };
        let bias = |offset, slope_scale| Dx9DepthBias { offset, slope_scale };
        let mut shader = new("shader");
        assert_eq!(biases(&shader), [bias(-0.5, 2.0), bias(0.0, 0.0)]);
        set(&mut shader, "Added depth bias offset", TagFieldData::Real(0.25));
        set(&mut shader, "Added depth bias slope scale", TagFieldData::Real(-10.0));
        assert_eq!(biases(&shader), [bias(-0.25, -8.0), bias(0.25, -10.0)]);
    }

    /// A layer draws the implementation that is its own, and nothing where a
    /// pass has none or one of its passes is not there.
    #[test]
    fn a_layer_draws_its_own_implementation_or_nothing() {
        let values = values_of(&new("shader"), &new("shader_template"));
        let four = pass_with(&["custom", "disabled", "custom", "disabled"]);
        let drawn = |layer, passes: &[LevelPass<'_>]| layer_passes(layer, passes, &values).iter().map(|pass| (pass.place, pass.implementation)).collect::<Vec<_>>();
        let lightmap = [Dx9Layer::LightmapPerPixel, Dx9Layer::LightmapPerVertex, Dx9Layer::ObjectLightmap, Dx9Layer::Lightmap];
        for (implementation, layer) in lightmap.into_iter().enumerate() {
            let passes = [entry("texaccum", 0, None), entry("lightmap (indirect)", 1, Some(Arc::clone(&four)))];
            assert_eq!(drawn(layer, &passes), [(1, implementation)], "{layer:?}");
        }
        let one = [entry("lightmap (indirect)", 0, Some(pass_with(&["custom"])))];
        assert_eq!(drawn(Dx9Layer::LightmapPerPixel, &one), [(0, 0)]);
        assert!(drawn(Dx9Layer::Lightmap, &one).is_empty());
        let broken = [entry("overlay", 0, Some(four)), entry("overlay", 1, None)];
        assert!(drawn(Dx9Layer::Overlay, &broken).is_empty());
    }

    /// A template pass in layer `decal` (render layer 20, which MCC Sapien's
    /// opaque flush 0x82E860 draws) lands in [`Dx9Layer::Decal`], and in no
    /// other layer.
    #[test]
    fn a_decal_pass_lands_in_the_decal_layer() {
        let values = values_of(&new("shader"), &new("shader_template"));
        let passes = [entry("environment map", 0, Some(pass_with(&["custom"]))), entry("decal", 1, Some(pass_with(&["custom"])))];
        let drawn = |layer| layer_passes(layer, &passes, &values).iter().map(|pass| pass.place).collect::<Vec<_>>();
        assert_eq!(render_layer_of(Dx9Layer::Decal.tag_name()), Some(20));
        assert_eq!(drawn(Dx9Layer::Decal), [1]);
        assert_eq!(drawn(Dx9Layer::Environment), [0]);
        let others = Dx9Layer::ALL.into_iter().filter(|layer| !matches!(layer, Dx9Layer::Decal | Dx9Layer::Environment));
        assert!(others.map(drawn).all(|places| places.is_empty()));
    }

    /// 0xA7D620 and 0x83BAA0: the first level whose diameter the size reaches,
    /// the last one's read as 0. The bias scales the size, so a level's bounds
    /// go the other way.
    #[test]
    fn the_levels_follow_the_size_and_the_bias() {
        let levels = |diameters: &[f32]| -> Vec<H2TemplateLevel> {
            diameters.iter().map(|&projected_diameter| H2TemplateLevel { projected_diameter, passes: Box::default() }).collect()
        };
        let three = levels(&[150.0, 12.0, 5.0]);
        let reached = |bias: &str| reached_levels(&three, lod_factor(bias));
        assert_eq!(reached("none"), [(0, f32::INFINITY), (1, 150.0), (2, 12.0)]);
        assert_eq!(reached("2 times size"), [(0, f32::INFINITY), (1, 300.0), (2, 24.0)]);
        assert_eq!(reached("1/4 size"), [(0, f32::INFINITY), (1, 37.5), (2, 3.0)]);
        assert_eq!(reached("never"), [(0, f32::INFINITY)]);
        assert_eq!(reached("lowest"), [(2, f32::INFINITY)]);
        assert_eq!(reached_levels(&levels(&[64.0]), lod_factor("none")), [(0, f32::INFINITY)]);
        // A level that asks for more than the one before it is never reached.
        assert_eq!(reached_levels(&levels(&[12.0, 24.0, 0.0]), lod_factor("none")), [(0, f32::INFINITY), (2, 12.0)]);
    }

    /// Every Halo 2 shader not flagged `no active camo` draws the engine's own
    /// camouflage shader on that layer, with its own bump map: a brute names
    /// no camouflage shader and still takes it, and the chief's bump is not
    /// the brute's.
    #[test]
    fn every_h2_shader_takes_the_global_active_camo() {
        use crate::render_methods::surface_shader::{SurfaceShader, surface_shader};
        use blam_tags::game::GameId;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let camouflage_bump = |path: &str| {
            let SurfaceShader::Halo2(form) = surface_shader(&tags, Some(TagReferenceAt { group: u32::from_be_bytes(*b"shad"), name: path })) else {
                panic!("{path} is a Halo 2 shader")
            };
            let no_camo = SHADER_FLAGS.iter().position(|flag| *flag == NO_ACTIVE_CAMO).expect("the flag");
            assert_eq!(form.flags & (1 << no_camo), 0, "{path} is not flagged `no active camo`");
            let passes = &form.levels[0].layers[Dx9Layer::ActiveCamo as usize];
            assert_eq!(passes.len(), 1, "{path}: the camouflage shader's pass");
            let bump = passes[0].parameters.iter().find(|(name, _)| name == BUMP_MAP).map(|(_, value)| value.clone());
            match bump {
                Some(Dx9ParameterValue::Bitmap(bitmap)) if !bitmap.is_empty() => bitmap,
                other => panic!("{path}: the camouflage pass's bump map is {other:?}"),
            }
        };
        let chief = camouflage_bump(r"objects\characters\masterchief\shaders\masterchief");
        let brute = camouflage_bump(r"objects\characters\brute\shaders\brute");
        assert_ne!(chief, brute, "each shader brings its own bump");
    }

    fn halo2_kit() -> Option<Tags> {
        Some(crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo2)?.tags())
    }

    fn kit_shader(tags: &Tags, path: &str) -> Arc<Halo2Shader> {
        tags.runtime::<Halo2Shader>((b"shad", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"))
    }

    /// The kit's emblem shaders hold `emblem_active` at the constant 1 under
    /// an animation that reads the input `emblem_active`; only a player has an
    /// emblem, so a resolve that took the constant would leave it on.
    #[test]
    fn a_player_emblem_is_off_without_a_player() {
        let Some(tags) = halo2_kit() else { return };
        for path in [r"objects\characters\masterchief\shaders\mc_emblem", r"objects\characters\elite\shaders\elite_emblem"] {
            let shader = kit_shader(&tags, path);
            let pass = shader.levels[0].layers[Dx9Layer::Overlay as usize].first().unwrap_or_else(|| panic!("{path}: no overlay pass"));
            let value = pass.parameters.iter().find(|(name, _)| name == EMBLEM_INPUT).map(|(_, value)| value);
            assert_eq!(value, Some(&Dx9ParameterValue::Value(0.0)), "{path}");
        }
    }

    /// The ghost's `plasma_vent` holds `framebuffer_fade` at the constant 1
    /// and animates it by the object's `boost`: an idle ghost, whose `boost`
    /// is 0, does not glow as if boosting.
    #[test]
    fn an_idle_ghost_is_not_boosting() {
        let Some(tags) = halo2_kit() else { return };
        let path = r"objects\vehicles\ghost\shaders\plasma_vent";
        let shader = tags.tag((b"shad", path)).unwrap_or_else(|error| panic!("{path}: {error}"));
        let root = shader.root();
        let template = tags.runtime::<H2ShaderTemplate>(root.reference("template").expect("a template"), &()).expect("the template");
        let values = shader_values(root, &ListedParameters { template: &template, response: Box::default() });
        let fade = &values.parameters["framebuffer_fade"];
        assert_eq!(fade.value, 1.0, "the constant a resolve must not take");
        let idle = AnimationOwner::Object { functions: FunctionsAt::EMPTY, number: 0.0, interpolators: FunctionsAt::EMPTY };
        assert_eq!(animated_vector(&fade.animations, 3.0, idle).map(|value| value[0]), Some(0.0));
    }

    /// The kit's brute hair, whose one transparent pass drew untextured: the
    /// custom blend `one`, `1 - source alpha`; a depth test without writes;
    /// four vertex constants, the change color map in register 2; color only;
    /// no alpha test; its two maps the brute's own; the change color and the
    /// object light read from the engine. The pass `alpha_detail_masked`'s
    /// custom blend carries its constant.
    #[test]
    fn brute_hair_resolves_from_the_kit() {
        use crate::render::render_blend_dx9::Dx9BlendFactor;
        use crate::render_methods::render_method_definitions_halo2::ChannelMask;
        use crate::render_methods::render_state_dx9::{Dx9Compare, Dx9Depth};
        let Some(tags) = halo2_kit() else { return };
        let shader = kit_shader(&tags, r"objects\characters\brute\shaders\brute_hair");
        let passes = &shader.levels[0].layers[Dx9Layer::Transparent as usize];
        assert_eq!(passes.len(), 1);
        let pass = &passes[0];
        let blend = pass.blend.expect("a blend");
        assert_eq!((blend.source, blend.destination), (Dx9BlendFactor::One, Dx9BlendFactor::OneMinusSrcAlpha));
        assert_eq!(pass.depth, Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: false });
        assert_eq!(pass.vertex_constants.len(), 4);
        assert_eq!((pass.vertex_constants[2].parameter.as_str(), pass.vertex_constants[2].register), ("change_color_map", 2));
        assert_eq!(pass.channels, ChannelMask::ColorOnly);
        assert_eq!(pass.alpha_test, None);
        assert_eq!(pass.textures.len(), 2);
        assert_eq!(pass.textures[0].parameter, "alpha_blend_map");
        for texture in &pass.textures {
            assert!(matches!(&texture.value, Dx9ParameterValue::Bitmap(path) if path.contains("brute")), "{texture:?}");
        }
        let value_of = |name: &str| pass.parameters.iter().find(|(parameter, _)| parameter == name).map(|(_, value)| value.clone());
        assert_eq!(value_of("change_color_primary"), Some(Dx9ParameterValue::Extern("OBJECT change color primary".to_owned())));
        assert_eq!(value_of("global_light_hack"), Some(Dx9ParameterValue::Extern("LIGHTMAP object direct color".to_owned())));

        let custom = r"shaders\shader_passes\transparent\alpha_detail_masked";
        let masked = tags.runtime::<H2ShaderPass>((b"spas", custom), &()).expect(custom);
        let blend = masked.without_shader(custom, 0).and_then(|pass| pass.blend).expect("a custom blend");
        assert_eq!(blend.source, Dx9BlendFactor::ConstantColor);
        assert_eq!(blend.constant, [0, 255, 255, 255], "custom blends carry their constant");
    }

    /// The kit's deltatemple shaders put their own `lightmap specular
    /// brightness` in what every pass reads: `cliff_walls` 0.1, `rock_a` 0,
    /// `temple_stone` 1.
    #[test]
    fn kit_lightmap_passes_read_their_shaders_specular_brightness() {
        let Some(tags) = halo2_kit() else { return };
        for (path, brightness) in [
            (r"scenarios\shaders\solo\deltatemple\cliff_walls", 0.1f32),
            (r"scenarios\shaders\solo\deltatemple\rock_a", 0.0),
            (r"scenarios\shaders\solo\deltatemple\temple_stone", 1.0),
        ] {
            let read = kit_shader(&tags, path).lighting.specular_brightness;
            assert!((read - brightness).abs() < 1e-6, "{path}: {read} is not {brightness}");
        }
    }

    /// The arms of zanzibar's awnings (`matte_grey`): their lightmap pass names
    /// no vertex shader at the implementation for objects, whose pixel shader
    /// is a white stub, so an object of a level draws nothing there. The other
    /// implementations are whole.
    #[test]
    fn an_implementation_without_a_vertex_shader_draws_nothing() {
        let Some(tags) = halo2_kit() else { return };
        let shader = kit_shader(&tags, r"scenarios\shaders\human\urban\metals\matte_grey");
        let layers = &shader.levels[0].layers;
        let drawn = |layer: Dx9Layer| layers[layer as usize].iter().filter(|pass| pass.draws_geometry()).count();
        assert_eq!((layers[Dx9Layer::ObjectLightmap as usize].len(), drawn(Dx9Layer::ObjectLightmap)), (1, 0));
        for layer in [Dx9Layer::LightmapPerPixel, Dx9Layer::LightmapPerVertex, Dx9Layer::Lightmap] {
            assert_eq!(drawn(layer), 1, "{layer:?}");
        }
    }

    /// coagulation's cave pool (`coag_water_pool`) animates its bump map by
    /// `bitmap index`: the map on the first stage of a pass picks among the
    /// bitmap's 17 images, and the value moves with the time. The control:
    /// `temple_stone` authors none.
    #[test]
    fn kit_level_flipbooks_follow_the_bitmap_index() {
        use blam_tags::bitmap::BitmapHeader;
        let Some(tags) = halo2_kit() else { return };
        let pool = kit_shader(&tags, r"scenarios\shaders\multi\halo\coagulation\coag_water_pool");
        let passes = || pool.levels[0].layers.iter().flatten();
        let pass = passes().find(|pass| !pass.image_animations.is_empty()).expect("a flipbook");
        let stage = &pass.textures[0];
        let animation = &pass.image_animations[&stage.parameter];
        let Dx9ParameterValue::Bitmap(bitmap) = &stage.value else { panic!("{stage:?}") };
        let header = tags.runtime::<BitmapHeader>((b"bitm", bitmap.as_str()), &()).expect("the flipbook's bitmap");
        assert_eq!(header.images.len(), 17);
        let level = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY };
        let values: Vec<f32> = (0..8).map(|step| animation.scalar(f64::from(step) * 0.06, level)).collect();
        assert!(values.windows(2).any(|pair| pair[0] != pair[1]), "{values:?}");
        let stone = kit_shader(&tags, r"scenarios\shaders\solo\deltatemple\temple_stone");
        let stone_passes: Vec<_> = stone.levels[0].layers.iter().flatten().collect();
        assert!(!stone_passes.is_empty() && stone_passes.iter().all(|pass| pass.image_animations.is_empty()));
    }
}
