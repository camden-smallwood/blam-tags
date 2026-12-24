//! Halo 2's `shader_template` tag, read whole: the parameters a shader may
//! set with what they are when it doesn't, which of a shader's animations
//! reach a pass, and the passes of each level of detail.
//!
//! The kit has 183 for its 2,912 shaders, so a template is read once and
//! shared ([`Halo2Shader`](super::Halo2Shader) brings the two together).

use super::ParameterKind;
use crate::render::render_primitive_halo2::render_layer_of;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::tag_files::tag_data_text::{DataDefinitionInfo, text_from_data};
use blam_tags::{TagLoadError, TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

/// A `shader_template` tag.
#[derive(Debug, Clone, PartialEq)]
pub struct H2ShaderTemplate {
    pub documentation: Box<str>,
    pub default_material_name: Box<str>,
    /// Bits by the places of the options: `force active-camo`, `water`,
    /// `foliage`, `hide standard parameters`.
    pub flags: u16,
    pub categories: Box<[H2TemplateCategory]>,
    pub light_response: Option<TagReference>,
    /// Highest detail first, as stored.
    pub levels: Box<[H2TemplateLevel]>,
}

/// A heading of the shader editor and the parameters under it.
#[derive(Debug, Clone, PartialEq)]
pub struct H2TemplateCategory {
    pub name: Box<str>,
    pub parameters: Box<[H2TemplateParameter]>,
}

/// A parameter a shader of the template may set, and what it is when the
/// shader doesn't.
#[derive(Debug, Clone, PartialEq)]
pub struct H2TemplateParameter {
    pub name: Box<str>,
    pub explanation: Box<str>,
    /// `None` for a stored `type` past the end of its options.
    pub kind: Option<ParameterKind>,
    /// Bits by the places of the options: `animated`, `hide bitmap
    /// reference`.
    pub flags: u16,
    pub default_bitmap: Option<TagReference>,
    pub default_value: f32,
    pub default_color: [f32; 3],
    /// The option's name: `2D`, `3D`, `cube map`.
    pub bitmap_type: Box<str>,
    /// Bits by the places of the options: `scale uniform`, `scale`,
    /// `translation`, `rotation`, `index`.
    pub animation_flags: u16,
    /// How often the map repeats when the shader doesn't say; 16 for a
    /// `detail_map`. Many templates write once as 0.
    pub bitmap_scale: f32,
}

/// A level of detail: the size it is drawn from, and its passes.
#[derive(Debug, Clone, PartialEq)]
pub struct H2TemplateLevel {
    /// `projected diameter:pixels`, as stored. The game reads the last
    /// level's as 0 (0x83BAA0).
    pub projected_diameter: f32,
    /// The render layer each pass draws in, and its `shader_pass`; a pass
    /// that names none has an empty reference.
    pub passes: Box<[(u8, TagReference)]>,
}

/// The options of a template's and a parameter's flags, each at its bit.
const TEMPLATE_FLAGS: [&str; 4] = ["force active-camo", "water", "foliage", "hide standard parameters"];
const PARAMETER_FLAGS: [&str; 2] = [ANIMATED, "hide bitmap reference"];
const ANIMATION_FLAGS: [&str; 5] = ["scale uniform", "scale", "translation", "rotation", "index"];

const ANIMATED: &str = "animated";

/// Which of the flags `name` are set, the option `options[n]` at bit n.
pub(super) fn flag_bits(holder: TagStruct<'_>, name: &str, options: &[&str]) -> u16 {
    options.iter().enumerate().fold(0, |bits, (at, option)| bits | (u16::from(holder.has_flag(name, option)) << at))
}

/// Whether `bits` have `option`, of the same `options`.
fn has_bit(bits: u16, options: &[&str], option: &str) -> bool {
    options.iter().position(|name| *name == option).is_some_and(|at| bits & (1 << at) != 0)
}

fn owned_reference(reference: TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(reference.group), path: reference.name.to_owned() }
}

/// A text the tag keeps as data.
fn data_text(holder: TagStruct<'_>, name: &str) -> Box<str> {
    let bytes = holder.field(name).and_then(|field| field.as_data()).unwrap_or_default();
    text_from_data(bytes, DataDefinitionInfo { flags: 0, max_size: bytes.len() as u64 }).into()
}

impl H2TemplateParameter {
    /// A parameter of a `shader_template` or of a `shader_light_response`,
    /// which lay theirs out alike.
    fn read(parameter: TagStruct<'_>) -> Self {
        Self {
            name: parameter.string_id("name").into(),
            explanation: data_text(parameter, "explanation"),
            kind: ParameterKind::named(&parameter.option("type")),
            flags: flag_bits(parameter, "flags", &PARAMETER_FLAGS),
            default_bitmap: bitmap_reference(parameter, "default bitmap").map(owned_reference),
            default_value: parameter.real("default const value"),
            default_color: parameter.rgb("default const color"),
            bitmap_type: parameter.option("bitmap type").into(),
            animation_flags: flag_bits(parameter, "bitmap animation flags", &ANIMATION_FLAGS),
            bitmap_scale: parameter.real("bitmap scale"),
        }
    }

    /// How often the map repeats along each axis when the shader doesn't say:
    /// `bitmap scale`, or once where it is not above 0.
    pub fn inherited_scale(&self) -> f32 {
        if self.bitmap_scale > 0.0 { self.bitmap_scale } else { 1.0 }
    }

    /// Whether the shader's animation property `property` (the name of its
    /// `type`) reaches a pass through this parameter. Two functions of the
    /// game must let it through:
    ///
    /// 1. The shader's load step (Sapien 0x831990) deletes a property whose
    ///    parameter is not flagged `animated` here, a `value` or `color` on a
    ///    parameter of the other kind, and those for a volume or a cube
    ///    (scale z, translation z, the rotation axes) on a `2D` map.
    ///    `light_redw` carries a cream-colored function it was never meant to
    ///    draw: without this step Warlock's four base lights are one color.
    /// 2. The shader compiler (Sapien 0x837BF0, `halo2_mcc_tool` 0x8C3220)
    ///    applies what is left: a bitmap's where its `bitmap animation flags`
    ///    have the property's option (table 0x102E4E0: the rotation axes have
    ///    none), a value's and a color's always. `zanzibar_ground_beach`'s
    ///    `base_map` has scales `tex_bump_detail_blend` never applies.
    ///
    /// What is refused leaves [`Self::inherited_scale`], or the parameter's
    /// constant.
    pub fn takes_animation(&self, property: &str) -> bool {
        self.takes_animation_after(property, true)
    }

    /// [`Self::takes_animation`] where the load step ran (`load_step`) or not:
    /// a `.particle`'s postprocess (Sapien 0x6C6000) hands its parameters to
    /// the compiler (0x818960, at 0x6C607B) without 0x831990, so a volume's
    /// properties stay on its `2D` maps there. The compiler still takes an
    /// animation only on a parameter flagged `animated` (0x838546, 0x83D1F7).
    /// On a value or a color it takes any property there, whatever it was
    /// written for (0x837C84), and the draw runs it as the parameter's own kind
    /// (0xA7CC41).
    pub fn takes_animation_after(&self, property: &str, load_step: bool) -> bool {
        if !has_bit(self.flags, &PARAMETER_FLAGS, ANIMATED) {
            return false;
        }
        match self.kind {
            Some(ParameterKind::Value | ParameterKind::Color) if !load_step => true,
            Some(ParameterKind::Value) => property == "value",
            Some(ParameterKind::Color) => property == "color",
            Some(ParameterKind::Bitmap) => {
                let (option, for_depth) = match property {
                    "bitmap scale uniform" => ("scale uniform", false),
                    "bitmap scale x" | "bitmap scale y" => ("scale", false),
                    "bitmap scale z" => ("scale", true),
                    "bitmap translation x" | "bitmap translation y" => ("translation", false),
                    "bitmap translation z" => ("translation", true),
                    "bitmap rotation angle" => ("rotation", false),
                    "bitmap index" => ("index", false),
                    _ => return false,
                };
                has_bit(self.animation_flags, &ANIMATION_FLAGS, option)
                    && (!load_step || !for_depth || matches!(self.bitmap_type.as_ref(), "3D" | "cube map"))
            }
            Some(ParameterKind::Switch) | None => false,
        }
    }
}

/// A non-bitmap tag in a bitmap field does not name a missing bitmap.
pub(super) fn bitmap_reference<'a>(holder: TagStruct<'a>, field: &str) -> Option<TagReferenceAt<'a>> {
    holder.reference(field).filter(|reference| reference.group == u32::from_be_bytes(*b"bitm"))
}

/// The `categories` of a `shader_template` or a `shader_light_response`.
pub(super) fn read_categories(root: TagStruct<'_>) -> Box<[H2TemplateCategory]> {
    root.elements("categories")
        .into_iter()
        .map(|category| H2TemplateCategory {
            name: category.string_id("name").into(),
            parameters: category.elements("parameters").into_iter().map(H2TemplateParameter::read).collect(),
        })
        .collect()
}

impl H2ShaderTemplate {
    pub(super) fn read(root: TagStruct<'_>) -> Self {
        Self {
            documentation: data_text(root, "documentation"),
            default_material_name: root.string_id("default material name").into(),
            flags: flag_bits(root, "flags", &TEMPLATE_FLAGS),
            categories: read_categories(root),
            light_response: root.reference("light response").map(owned_reference),
            levels: root
                .elements("LODs")
                .into_iter()
                .map(|level| H2TemplateLevel {
                    projected_diameter: level.real("projected diameter"),
                    passes: level
                        .elements("pass")
                        .into_iter()
                        .filter_map(|pass| {
                            let tag = pass.reference("pass").map(owned_reference).unwrap_or_default();
                            Some((render_layer_of(&pass.option("layer"))?, tag))
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    /// The first parameter of that name, in category order.
    pub fn parameter(&self, name: &str) -> Option<&H2TemplateParameter> {
        self.categories.iter().flat_map(|category| &category.parameters).find(|parameter| &*parameter.name == name)
    }

    /// Whether an animation property of the shader's `parameter` reaches a
    /// pass ([`H2TemplateParameter::takes_animation`]). None does for a
    /// parameter the template doesn't have.
    pub fn takes_animation(&self, parameter: &str, property: &str) -> bool {
        self.parameter(parameter).is_some_and(|parameter| parameter.takes_animation(property))
    }
}

impl RuntimeTag for H2ShaderTemplate {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        Ok(Self::read(cx.own()?.root()))
    }

    fn heap_bytes(&self) -> usize {
        let path = |tag: &Option<TagReference>| tag.as_ref().map_or(0, |tag| tag.path.len());
        let parameters = self.categories.iter().flat_map(|category| &category.parameters);
        let passes = self.levels.iter().flat_map(|level| &level.passes);
        self.documentation.len()
            + self.default_material_name.len()
            + path(&self.light_response)
            + self.categories.iter().map(|category| size_of::<H2TemplateCategory>() + category.name.len()).sum::<usize>()
            + parameters
                .map(|parameter| {
                    size_of::<H2TemplateParameter>()
                        + parameter.name.len()
                        + parameter.explanation.len()
                        + parameter.bitmap_type.len()
                        + path(&parameter.default_bitmap)
                })
                .sum::<usize>()
            + self.levels.len() * size_of::<H2TemplateLevel>()
            + passes.map(|(_, tag)| size_of::<(u8, TagReference)>() + tag.path.len()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}
