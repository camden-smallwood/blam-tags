//! Halo 2's `shader_pass` tag: its parameters with what they are when nobody
//! sets them, and its implementations, each with the pipeline states, texture
//! stages and vertex constants no shader can change. With a shader's and its
//! template's parameters an implementation becomes a [`Dx9Pass`].
//!
//! The kit has 168. A pass is read once and shared by every template and
//! shader that draws with it.

use super::{
    ChannelMask, ComponentMask, Dx9ParameterValue, Dx9Pass, Dx9PassTexture, Dx9VertexConstant, ParameterKind, RegisterBank,
};
use crate::render::parameter_animation::{Dx9Animation, Dx9AnimationKind};
use crate::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use crate::render_methods::render_state_dx9::{Dx9Address, Dx9Compare, Dx9Cull, Dx9Depth, Dx9DepthBias};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::render_method::{AlphaCompare, AlphaTest};
use blam_tags::{TagFieldData, TagLoadError, TagStruct};
use std::collections::HashMap;

/// The object function that shows a player's emblem.
pub const EMBLEM_INPUT: &str = "emblem_active";

pub const TEXACCUM_TARGET: &str = "GLOBAL target texaccum";

/// What the game copies the frame into, for what looks through a surface.
pub const FRAME_COPY: &str = "GLOBAL active camo";

/// The picture so far, which only a screen effect reads: it copies it first.
pub const FRAMEBUFFER_TARGET: &str = "GLOBAL target framebuffer";

pub const WATER_REFRACTION: &str = "GLOBAL water refraction";
pub const WATER_REFLECTION: &str = "GLOBAL water reflection";

/// Whether the extern `name` is drawn from the preview's copy of the frame.
/// One list, for what binds the copy and what lets a pass draw with it.
pub fn reads_frame_copy(name: &str) -> bool {
    name == FRAME_COPY || name == WATER_REFRACTION
}

/// What a live camera feeds, which a preview has none of: a dark screen.
pub const CAMERA_FEEDS: [&str; 2] = ["GLOBAL texture camera", "FIRST-PERSON scope"];

/// The bump of the shader the global one replaced: the shader's own bump map,
/// by another name. A pass has it as its `bump_map`, put there when the
/// shader is read ([`Halo2Shader`](super::Halo2Shader)).
pub const ACTIVE_CAMO_BUMP: &str = "SHADER active camo bump";

pub const LIGHT_FALLOFF: &str = "LIGHT falloff";

pub const LIGHT_GEL: &str = "LIGHT gel";

pub const ACTIVE_CAMO_AMOUNT: &str = "OBJECT active camo amount";

/// The one frame texture a preview can supply itself.
pub const VECTOR_NORMALIZATION: &str = "GLOBAL vector-normalization";

const NO_EXTERN: &str = "none";

/// What a stage asks for whose `min filter` is `anisotropic`: the game's
/// sampler for it (0xA8EEB0) takes its maximum from 0xF903EC, which is 8.
const ANISOTROPY: u16 = 8;

/// One parameter of a pass, as one of the three that may set it has it: the
/// shader, its template, or the pass itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParameterLevel {
    /// `None` for a `type` with no name.
    pub kind: Option<ParameterKind>,
    /// Empty for a reference to no bitmap.
    pub bitmap: String,
    pub value: f32,
    pub color: [f32; 3],
    /// A shader's own; a template and a pass have none.
    pub animations: Vec<Dx9Animation>,
}

pub type Parameters = HashMap<String, ParameterLevel>;

impl ParameterLevel {
    fn answer(&self, kind: ParameterKind) -> Dx9ParameterValue {
        match kind {
            ParameterKind::Bitmap if self.bitmap.is_empty() => Dx9ParameterValue::Missing,
            ParameterKind::Bitmap => Dx9ParameterValue::Bitmap(self.bitmap.clone()),
            ParameterKind::Value => Dx9ParameterValue::Value(self.value),
            ParameterKind::Color => Dx9ParameterValue::Color(self.color),
            ParameterKind::Switch => Dx9ParameterValue::Missing,
        }
    }
}

/// The game's lookup: the shader's parameter, else the template's, else the
/// pass's own, each answering for its own kind only. A shader that has a bitmap
/// parameter decides it, empty or not (0x83CF80: an empty one is
/// `rasterizer\default_2d`, not the template's map); a template that names no
/// bitmap leaves it to the pass.
pub(super) fn resolve_parameter(
    shader: &Parameters,
    template: &Parameters,
    pass: &Parameters,
    name: &str,
    kind: Option<ParameterKind>,
) -> Dx9ParameterValue {
    let Some(kind) = kind else { return Dx9ParameterValue::Missing };
    let of = |level: &Parameters| level.get(name).filter(|found| found.kind == Some(kind)).map(|found| found.answer(kind));
    of(shader)
        .or_else(|| of(template).filter(|value| *value != Dx9ParameterValue::Missing))
        .or_else(|| of(pass))
        .unwrap_or(Dx9ParameterValue::Missing)
}

/// A `shader_pass` tag before a shader and a template are known.
#[derive(Debug, Clone, PartialEq)]
pub struct H2ShaderPass {
    pub parameters: Parameters,
    /// By parameter: the option name of its `source extern`, where it has one.
    pub externs: HashMap<String, String>,
    pub implementations: Box<[H2PassImplementation]>,
}

/// What no shader can change of a pass; the names are [`Dx9Pass`]'s.
#[derive(Debug, Clone, PartialEq)]
pub struct H2PassImplementation {
    pub vertex_shader: String,
    /// `None` draws without blending.
    pub blend: Option<Dx9Blend>,
    pub depth: Dx9Depth,
    pub depth_bias: Dx9DepthBias,
    pub cull: Dx9Cull,
    pub channels: ChannelMask,
    pub custom_channels: Option<[bool; 4]>,
    pub alpha_test: Option<AlphaTest>,
    /// One per texture stage, in stage order.
    pub textures: Box<[H2PassTexture]>,
    pub vertex_constants: Box<[Dx9VertexConstant]>,
}

/// A texture stage before its texture is known; the names are
/// [`Dx9PassTexture`]'s.
#[derive(Debug, Clone, PartialEq)]
pub struct H2PassTexture {
    pub parameter: String,
    pub mode: String,
    /// The option name of the stage's `source extern`, where it has one: the
    /// engine's texture, whatever [`Self::parameter`] says.
    pub source_extern: Option<String>,
    pub address: Option<[Dx9Address; 3]>,
    /// 1 without a filter state.
    pub anisotropy: u16,
    pub sampler: H2Sampler,
}

/// Sampler state from the Halo 2 shader compiler (MCC 0x83C3C0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2Sampler {
    pub address: [Dx9Address; 3],
    pub border_axes: [bool; 3],
    pub border_argb: u32,
    /// D3D filter indices in magnification, minification, mip order.
    pub filters: [u8; 3],
}

/// Compiler defaults by the texture stage's `source extern` (0xD8E5E4):
/// address followed by mag/min/mip. Zero address means use the stage default.
const EXTERN_SAMPLERS: [[u8; 4]; 28] = [
    [0, 2, 2, 2], [3, 2, 2, 2], [3, 1, 1, 0], [3, 2, 2, 0],
    [3, 1, 1, 0], [3, 2, 2, 0], [3, 2, 2, 0], [3, 1, 1, 0],
    [4, 2, 2, 0], [4, 2, 2, 2], [4, 2, 2, 2], [3, 2, 2, 2],
    [4, 2, 2, 2], [4, 2, 2, 0], [3, 2, 2, 0], [3, 2, 2, 0],
    [3, 2, 2, 0], [3, 2, 2, 0], [4, 2, 2, 0], [3, 2, 2, 0],
    [3, 2, 2, 0], [0, 2, 2, 2], [0, 2, 2, 2], [3, 2, 2, 0],
    [3, 2, 2, 0], [3, 2, 2, 0], [0, 2, 2, 2], [0, 2, 2, 2],
];

fn read_sampler(texture: &TagStruct<'_>) -> H2Sampler {
    let extern_index = texture.read_int_any("source extern").and_then(|index| usize::try_from(index).ok()).unwrap_or(0);
    let [extern_address, mag, min, mip] = EXTERN_SAMPLERS.get(extern_index).copied().unwrap_or(EXTERN_SAMPLERS[0]);
    let default_address = if extern_index == 0 && texture.string_id("source parameter").is_empty() {
        3
    } else {
        extern_address.max(1)
    };
    let axes = match texture.read_int_any("mode") {
        Some(0 | 5..=8 | 11 | 14) => 2,
        Some(1 | 2 | 9 | 12 | 13 | 15..=17) => 3,
        _ => 0,
    };
    let mut address = [default_address; 3];
    if let Some(state) = texture.descend("address state[0]") {
        for (address, field) in address[..axes].iter_mut().zip(["U address mode", "V address mode", "W address mode"]) {
            *address = match state.read_int_any(field) {
                Some(0) => 1,
                Some(1) => 2,
                Some(2 | 4) => 3,
                Some(3) => 4,
                _ => default_address,
            };
        }
    }
    let mut filters = [mag, min, mip];
    if let Some(state) = texture.descend("filter state[0]") {
        for (axis, field) in ["mag filter", "min filter", "mip filter"].into_iter().enumerate() {
            filters[axis] = match state.read_int_any(field) {
                Some(1) => 1,
                Some(3) if axis != 0 => 3,
                Some(2..=5) => 2,
                _ => filters[axis],
            };
        }
    }
    let border_argb = texture.descend("misc state[0]")
        .and_then(|state| state.field("border color")?.value())
        .and_then(|value| match value { TagFieldData::ArgbColor(color) => Some(color.0), _ => None })
        .unwrap_or(0);
    H2Sampler {
        address: address.map(|mode| match mode {
            1 => Dx9Address::Wrap,
            2 => Dx9Address::Mirror,
            _ => Dx9Address::Clamp,
        }),
        border_axes: address.map(|mode| mode == 4),
        border_argb,
        filters,
    }
}

/// An enum option that names an extern; `None` for `none`.
fn extern_option(holder: TagStruct<'_>) -> Option<String> {
    Some(holder.option("source extern").into_owned()).filter(|source| !source.is_empty() && source != NO_EXTERN)
}

fn reference_path(holder: TagStruct<'_>, name: &str) -> String {
    holder.reference(name).map(|reference| reference.name.to_owned()).unwrap_or_default()
}

fn read_texture(texture: TagStruct<'_>) -> H2PassTexture {
    let address = texture.descend("address state[0]").and_then(|state| {
        let mode = |name: &str| Dx9Address::from_name(&state.option(name));
        Some([mode("U address mode")?, mode("V address mode")?, mode("W address mode")?])
    });
    let anisotropic = texture.descend("filter state[0]").is_some_and(|state| state.option("min filter") == "anisotropic");
    H2PassTexture {
        parameter: texture.string_id("source parameter").to_owned(),
        mode: texture.option("mode").into_owned(),
        source_extern: extern_option(texture),
        address,
        anisotropy: if anisotropic { ANISOTROPY } else { 1 },
        sampler: read_sampler(&texture),
    }
}

fn read_implementation(implementation: TagStruct<'_>) -> H2PassImplementation {
    H2PassImplementation {
        vertex_shader: reference_path(implementation, "vertex shader"),
        blend: read_blend(implementation),
        depth: read_depth(implementation),
        depth_bias: read_depth_bias(implementation),
        cull: read_cull(implementation),
        channels: ChannelMask::named(&implementation.option("channels")),
        custom_channels: read_custom_channels(implementation),
        alpha_test: read_alpha_test(implementation),
        textures: implementation.elements("textures").into_iter().map(read_texture).collect(),
        vertex_constants: implementation
            .elements("vs constants")
            .into_iter()
            .map(|constant| Dx9VertexConstant {
                parameter: constant.string_id("source parameter").to_owned(),
                bank: RegisterBank::named(&constant.option("register bank")),
                register: i32::try_from(constant.int("register index")).unwrap_or(0),
                components: ComponentMask::named(&constant.option("component mask")),
            })
            .collect(),
    }
}

/// A `custom` pass's own mask. None set, as on `z_prepass`, writes depth
/// alone.
fn read_custom_channels(implementation: TagStruct<'_>) -> Option<[bool; 4]> {
    if implementation.option("channels") != "custom" {
        return None;
    }
    let state = implementation.descend("channel state[0]");
    Some(["R", "G", "B", "A"].map(|channel| state.is_some_and(|state| state.has_flag("flags", channel))))
}

impl H2ShaderPass {
    pub(super) fn read(root: TagStruct<'_>) -> Self {
        let mut parameters = Parameters::new();
        let mut externs = HashMap::new();
        for parameter in root.elements("parameters") {
            let name = parameter.string_id("name");
            if name.is_empty() {
                continue;
            }
            if let Some(source) = extern_option(parameter) {
                externs.insert(name.to_owned(), source);
            }
            parameters.entry(name.to_owned()).or_insert_with(|| ParameterLevel {
                kind: ParameterKind::named(&parameter.option("type")),
                bitmap: super::template::bitmap_reference(parameter, "default bitmap").map(|bitmap| bitmap.name.to_owned()).unwrap_or_default(),
                value: parameter.real("default const value"),
                color: parameter.rgb("default const color"),
                animations: Vec::new(),
            });
        }
        let implementations = root.elements("implementations").into_iter().map(read_implementation).collect();
        Self { parameters, externs, implementations }
    }

    /// Implementation `index` of this pass, whose tag is `path`, drawn by a
    /// shader with the parameters `shader` under a template with `template`.
    /// `None` for an implementation the pass doesn't have.
    pub(super) fn with_parameters(&self, path: &str, index: usize, shader: &Parameters, template: &Parameters) -> Option<Dx9Pass> {
        let implementation = self.implementations.get(index)?;
        let resolve = |name: &str, kind| resolve_parameter(shader, template, &self.parameters, name, kind);
        let mut parameters: Vec<_> = self
            .parameters
            .iter()
            .map(|(name, level)| {
                let value = match self.externs.get(name) {
                    Some(source) => Dx9ParameterValue::Extern(source.clone()),
                    None => resolve(name, level.kind),
                };
                (name.clone(), value)
            })
            .collect();
        parameters.sort_by(|a, b| a.0.cmp(&b.0));
        let animations = self
            .parameters
            .iter()
            .filter(|(name, _)| !self.externs.contains_key(*name))
            .filter_map(|(name, default)| {
                let level = shader.get(name).filter(|level| !level.animations.is_empty())?;
                Some((name.clone(), animations_for(level, default.kind?)?))
            })
            .collect();
        let textures = implementation
            .textures
            .iter()
            .map(|texture| Dx9PassTexture {
                parameter: texture.parameter.clone(),
                mode: texture.mode.clone(),
                value: match &texture.source_extern {
                    Some(source) => Dx9ParameterValue::Extern(source.clone()),
                    None => resolve(&texture.parameter, Some(ParameterKind::Bitmap)),
                },
                address: texture.address,
                anisotropy: texture.anisotropy,
                sampler: Some(texture.sampler),
            })
            .collect();
        Some(Dx9Pass {
            path: path.to_owned(),
            implementation: index,
            vertex_shader: implementation.vertex_shader.clone(),
            blend: implementation.blend,
            depth: implementation.depth,
            depth_bias: implementation.depth_bias,
            cull: implementation.cull,
            channels: implementation.channels,
            custom_channels: implementation.custom_channels,
            alpha_test: implementation.alpha_test,
            textures,
            parameters,
            animations,
            vertex_constants: implementation.vertex_constants.to_vec(),
            ..Dx9Pass::default()
        })
    }

    /// Implementation `index` as the engine draws the pass by itself, with no
    /// shader and no template: every parameter is the pass's own. The planar
    /// fog is drawn so (`shaders\shader_passes\fog\fog_planar`: 0 with the
    /// atmospheric fog, 1 that alone, 2 the planar fog alone).
    pub fn without_shader(&self, path: &str, index: usize) -> Option<Dx9Pass> {
        self.with_parameters(path, index, &Parameters::new(), &Parameters::new())
    }
}

/// `level`'s animations as a pass reads them through a parameter of `kind`.
/// The game joins the two by the name alone (Sapien 0x8391A5, 0x8392B5). A
/// `#const` line of the pass asks a color parameter for `rgb` and a value for
/// one channel (0x83DDD7, 0x83DE4D), and the draw runs the function as that
/// (0xA7CC41), whichever of the two the shader's parameter is.
fn animations_for(level: &ParameterLevel, kind: ParameterKind) -> Option<Vec<Dx9Animation>> {
    let as_kind = match (level.kind?, kind) {
        (ParameterKind::Value | ParameterKind::Color, ParameterKind::Value) => Dx9AnimationKind::Value,
        (ParameterKind::Value | ParameterKind::Color, ParameterKind::Color) => Dx9AnimationKind::Color,
        (own, wanted) => return (own == wanted).then(|| level.animations.clone()),
    };
    Some(level.animations.iter().map(|animation| animation.run_as(as_kind)).collect())
}

impl RuntimeTag for H2ShaderPass {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        Ok(Self::read(cx.own()?.root()))
    }

    fn heap_bytes(&self) -> usize {
        let parameters = self.parameters.iter().map(|(name, level)| size_of::<(String, ParameterLevel)>() + name.len() + level.bitmap.len());
        let externs = self.externs.iter().map(|(name, source)| size_of::<(String, String)>() + name.len() + source.len());
        let implementations = self.implementations.iter().map(|implementation| {
            let textures = implementation.textures.iter().map(|texture| {
                size_of::<H2PassTexture>() + texture.parameter.len() + texture.mode.len() + texture.source_extern.as_ref().map_or(0, String::len)
            });
            let constants = implementation.vertex_constants.iter().map(|constant| size_of::<Dx9VertexConstant>() + constant.parameter.len());
            size_of::<H2PassImplementation>() + implementation.vertex_shader.len() + textures.sum::<usize>() + constants.sum::<usize>()
        });
        parameters.sum::<usize>() + externs.sum::<usize>() + implementations.sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn read_alpha_test(implementation: TagStruct<'_>) -> Option<AlphaTest> {
    let state = implementation.descend("alpha-test state[0]")?;
    if !state.has_flag("flags", "alpha-test enabled") {
        return None;
    }
    let compare = match state.read_enum_option("alpha compare function")?.as_str() {
        "greater" | "greater or equal" => AlphaCompare::Greater,
        "less" | "less or equal" => AlphaCompare::Less,
        "not equal" => AlphaCompare::NotEqual,
        _ => return None,
    };
    let reference = state.read_int_any("alpha-test ref")? as f32 / 255.0;
    Some(AlphaTest { compare, reference })
}

pub fn named_blend(mode: &str) -> Option<(Dx9BlendFactor, Dx9BlendFactor)> {
    use Dx9BlendFactor::*;
    Some(match mode {
        "add" => (One, One),
        "multiply" => (DstColor, Zero),
        "add src times dstalpha" => (DstAlpha, One),
        "add src times srcalpha" => (SrcAlpha, One),
        "add dst times srcalpha inverse" => (One, OneMinusSrcAlpha),
        "alpha blend" => (SrcAlpha, OneMinusSrcAlpha),
        _ => return None,
    })
}

fn blend_factor(name: &str) -> Option<Dx9BlendFactor> {
    use Dx9BlendFactor::*;
    Some(match name {
        "zero" => Zero,
        "one" => One,
        "srccolor" => SrcColor,
        "srccolor inverse" => OneMinusSrcColor,
        "srcalpha" => SrcAlpha,
        "srcalpha inverse" => OneMinusSrcAlpha,
        "dstcolor" => DstColor,
        "dstcolor inverse" => OneMinusDstColor,
        "dstalpha" => DstAlpha,
        "dstalpha inverse" => OneMinusDstAlpha,
        "srcalpha saturate" => SrcAlphaSaturate,
        "constant color" => ConstantColor,
        "constant color inverse" => OneMinusConstantColor,
        "constant alpha" => ConstantAlpha,
        "constant alpha inverse" => OneMinusConstantAlpha,
        _ => return None,
    })
}

/// The game draws a `logic-op` function, or `custom` with no state, unblended.
/// The signed functions are its add and subtract: MCC's shader compiler maps
/// them so (`sub_6DB880`, table 0xE9DB6C), where the Xbox had signed ops.
pub fn blend_equation(name: &str) -> Option<Dx9BlendEquation> {
    use Dx9BlendEquation::*;
    Some(match name {
        "add" | "add signed" => Add,
        "subtract" | "reverse subtract signed" => Subtract,
        "reverse subtract" => ReverseSubtract,
        "min" => Min,
        "max" => Max,
        _ => return None,
    })
}

fn read_blend(implementation: TagStruct<'_>) -> Option<Dx9Blend> {
    let mode = implementation.read_enum_option("alpha-blend")?;
    if mode != "custom" {
        let (source, destination) = named_blend(&mode)?;
        return Some(Dx9Blend {
            equation: Dx9BlendEquation::Add,
            source,
            destination,
            constant: [0; 4],
        });
    }
    let state = implementation.descend("alpha-blend state[0]")?;
    let color = match state.field("blend color").and_then(|field| field.value()) {
        Some(TagFieldData::ArgbColor(color)) => color.0,
        _ => 0,
    };
    Some(Dx9Blend {
        equation: blend_equation(&state.read_enum_option("blend function")?)?,
        source: blend_factor(&state.read_enum_option("blend src factor")?)?,
        destination: blend_factor(&state.read_enum_option("blend dst factor")?)?,
        constant: color.to_be_bytes(),
    })
}

fn compare(name: &str) -> Option<Dx9Compare> {
    use Dx9Compare::*;
    Some(match name {
        "never" => Never,
        "less" => Less,
        "equal" => Equal,
        "less or equal" => LessOrEqual,
        "greater" => Greater,
        "not equal" => NotEqual,
        "greater or equal" => GreaterOrEqual,
        "always" => Always,
        _ => return None,
    })
}

fn read_depth(implementation: TagStruct<'_>) -> Dx9Depth {
    const OFF: Dx9Depth = Dx9Depth {
        compare: None,
        write: false,
    };
    let test = |compare, write| Dx9Depth {
        compare: Some(compare),
        write,
    };
    match implementation.read_enum_option("depth").as_deref() {
        Some("default opaque") => test(Dx9Compare::Equal, false),
        Some("default opaque write") => test(Dx9Compare::LessOrEqual, true),
        Some("default transparent") => test(Dx9Compare::LessOrEqual, false),
        Some("custom") => implementation
            .descend("depth state[0]")
            .and_then(|state| {
                let function = state.read_enum_option("depth compare function")?;
                let write = state.has_flag("flags", "depth write");
                Some(test(compare(&function)?, write))
            })
            .unwrap_or(OFF),
        _ => OFF,
    }
}

/// The bias a pass implementation compiles in: its `depth state`'s, which only
/// a `custom` depth reads (halo2_tag_test 0x6DB880).
fn read_depth_bias(implementation: TagStruct<'_>) -> Dx9DepthBias {
    if implementation.read_enum_option("depth").as_deref() != Some("custom") {
        return Dx9DepthBias::default();
    }
    implementation
        .descend("depth state[0]")
        .map(|state| Dx9DepthBias {
            offset: state.real("depth bias"),
            slope_scale: state.real("depth bias slope scale"),
        })
        .unwrap_or_default()
}

/// A pass's `cull state` `mode` (`None` for an empty block) as the faces it
/// draws. MCC's shader compiler (`sub_6DB880`, `halo2_tag_test.exe`) sets
/// D3DRS_CULLMODE from table 0xE9DBC8 (`none` 1, `CW` 2, `CCW` 3) and, for an
/// empty block, 2; the value goes unchanged into the D3D11 rasterizer
/// desc's `CullMode` (`sub_91FF10`, front faces clockwise), and `front face`
/// is never read. The kit's ordinary passes (every lightmap pass, the
/// object passes) have an empty block, so CW is the game's culling of the
/// geometry's back faces: what the preview draws as `Frame`. `CCW` culls
/// the other side (`shadow_generate` implementation 2), and `none` neither
/// (decorators, water, the transparent and HUD passes).
pub fn cull_from_mode(mode: Option<&str>) -> Dx9Cull {
    match mode {
        Some("none") => Dx9Cull::None,
        Some("CCW") => Dx9Cull::Front,
        // `CW`, an empty block, and a value outside the enum (the table's
        // fourth entry is not a cull mode) keep the ordinary culling.
        _ => Dx9Cull::Frame,
    }
}

/// The faces a pass implementation draws, by its `cull state`
/// ([`cull_from_mode`]).
fn read_cull(implementation: TagStruct<'_>) -> Dx9Cull {
    let mode = implementation
        .descend("cull state[0]")
        .and_then(|state| state.read_enum_option("mode"));
    cull_from_mode(mode.as_deref())
}

/// Frame textures a pass needs that a preview has no way to produce. The
/// texaccum target counts unless this material's own texaccum pass fills it.
pub fn h2_pass_needs_frame_texture(pass: &Dx9Pass, has_texaccum: bool) -> bool {
    pass.textures.iter().any(|texture| {
        matches!(
            &texture.value,
            Dx9ParameterValue::Extern(name)
                if name != VECTOR_NORMALIZATION
                    && name != LIGHT_FALLOFF
                    && name != LIGHT_GEL
                    && !reads_frame_copy(name)
                    && name != ACTIVE_CAMO_BUMP
                    && !CAMERA_FEEDS.contains(&name.as_str())
                    && !(has_texaccum && name == TEXACCUM_TARGET)
        )
    })
}
