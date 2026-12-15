//! Halo 4 materials: `material` (mat ) over `material_shader` (mats).
//!
//! A material names its material shader and overrides some of its
//! parameters by name. Neither tag ships a baked postprocess: the game
//! builds it at load (`c_material::postprocess`, MCC tag_test
//! 0x140881FD0, X360 0x83A7BC40), and [`bake`] reproduces that.
//!
//! The shader's parameters carry the register each value lands in; a
//! material's copies of them carry zeros there, which is why the bake reads
//! the registers from the shader and the values from the material.

mod bake;
mod submit;

pub use bake::{bake, postprocess_flags, BakedBool, BakedFunction, BakedMaterial, BakedTexture, BitmapLookup, LayerBlendMode};
pub use submit::{
    bitmap_index, color_degamma, evaluate_function_output, update_constants, FunctionContext, PIXEL_REGISTERS,
    TEXTURE_TRANSFORM_REGISTERS, VERTEX_REGISTERS,
};

use crate::tag_files::tag_groups::TagStruct;
use crate::tag_files::single_tag_file::TagFile;
use crate::render_method::GlobalSortLayer;
use crate::tag_function::TagFunction;

/// `material_shader_parameter_type_enum`.
///
/// Read by option name, not position, as every typed enum is.
#[derive(Debug, Clone, Copy, PartialEq, Eq,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum MaterialParameterType {
    #[strum(serialize = "bitmap")] Bitmap = 0,
    #[strum(serialize = "real")]   Real = 1,
    #[strum(serialize = "int")]    Int = 2,
    #[strum(serialize = "bool")]   Bool = 3,
    #[strum(serialize = "color")]  Color = 4,
}

impl MaterialParameterType {
    pub const ALL: [Self; 5] = [Self::Bitmap, Self::Real, Self::Int, Self::Bool, Self::Color];
}

/// `material_animated_parameter_type_enum`: what a parameter's function
/// drives.
/// Read by option name, not position, as every typed enum is.
#[derive(Debug, Clone, Copy, PartialEq, Eq,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum MaterialFunctionType {
    #[strum(serialize = "value")]         Value = 0,
    #[strum(serialize = "color")]         Color = 1,
    #[strum(serialize = "scale uniform")] ScaleUniform = 2,
    #[strum(serialize = "scale u")]       ScaleU = 3,
    #[strum(serialize = "scale v")]       ScaleV = 4,
    #[strum(serialize = "offset u")]      OffsetU = 5,
    #[strum(serialize = "offset v")]      OffsetV = 6,
    #[strum(serialize = "frame index")]   FrameIndex = 7,
    #[strum(serialize = "alpha")]         Alpha = 8,
}

impl MaterialFunctionType {

    /// A texture transform: scale or offset.
    pub fn is_transform(self) -> bool {
        matches!(self, Self::ScaleUniform | Self::ScaleU | Self::ScaleV | Self::OffsetU | Self::OffsetV)
    }
}

/// `materialFunctionOutputModEnum`: how a function's output combines with
/// the value its `Output Modifier Input` names.
/// Read by option name, not position, as every typed enum is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum MaterialOutputModifier {
    /// The blank option: the output is used as it is.
    #[default]
    #[strum(serialize = " ")]        None = 0,
    #[strum(serialize = "Add")]      Add = 1,
    #[strum(serialize = "Multiply")] Multiply = 2,
}

/// `register_set_enum`: which constant table a parameter's register is in,
/// the four pixel-stage tables then the same four for the vertex stage.
/// Read by option name, not position, as every typed enum is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum RegisterSet {
    #[default]
    #[strum(serialize = "bool")]           Bool = 0,
    #[strum(serialize = "int")]            Int = 1,
    #[strum(serialize = "float")]          Float = 2,
    #[strum(serialize = "sampler")]        Sampler = 3,
    #[strum(serialize = "vertex_bool")]    VertexBool = 4,
    #[strum(serialize = "vertex_int")]     VertexInt = 5,
    #[strum(serialize = "vertex_float")]   VertexFloat = 6,
    #[strum(serialize = "vertex_sampler")] VertexSampler = 7,
}

impl RegisterSet {
    /// One of the four vertex-stage tables.
    pub fn is_vertex(self) -> bool {
        matches!(self, Self::VertexBool | Self::VertexInt | Self::VertexFloat | Self::VertexSampler)
    }
}

/// Halo 4's and Halo 2 Anniversary's `alpha_blend_mode_enum`
/// (`rasterizer_states.cpp`): the blend a material draws under. Its first 13
/// options are Gen3's runtime [`AlphaBlendMode`](crate::render_method::AlphaBlendMode)
/// in the same order; the 12 after them are these games' own.
///
/// Read by option name, not position, as every typed enum is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum MaterialAlphaBlendMode {
    #[default]
    #[strum(serialize = "opaque")] Opaque = 0,
    #[strum(serialize = "additive")] Additive = 1,
    #[strum(serialize = "multiply")] Multiply = 2,
    #[strum(serialize = "alpha_blend")] AlphaBlend = 3,
    #[strum(serialize = "double_multiply")] DoubleMultiply = 4,
    #[strum(serialize = "pre_multiplied_alpha")] PreMultipliedAlpha = 5,
    #[strum(serialize = "maximum")] Maximum = 6,
    #[strum(serialize = "multiply_add")] MultiplyAdd = 7,
    #[strum(serialize = "add_src_times_dstalpha")] AddSrcTimesDstAlpha = 8,
    #[strum(serialize = "add_src_times_srcalpha")] AddSrcTimesSrcAlpha = 9,
    #[strum(serialize = "inv_alpha_blend")] InvAlphaBlend = 10,
    #[strum(serialize = "motion_blur_static")] MotionBlurStatic = 11,
    #[strum(serialize = "motion_blur_inhibit")] MotionBlurInhibit = 12,
    #[strum(serialize = "apply_shadow_into_shadow_mask")] ApplyShadowIntoShadowMask = 13,
    #[strum(serialize = "alpha_blend_constant")] AlphaBlendConstant = 14,
    #[strum(serialize = "overdraw_apply")] OverdrawApply = 15,
    #[strum(serialize = "wet_screen_effect")] WetScreenEffect = 16,
    #[strum(serialize = "minimum")] Minimum = 17,
    #[strum(serialize = "revsubtract")] RevSubtract = 18,
    #[strum(serialize = "forge_lightmap")] ForgeLightmap = 19,
    #[strum(serialize = "forge_lightmap_inv")] ForgeLightmapInv = 20,
    #[strum(serialize = "replace_all_channels")] ReplaceAllChannels = 21,
    #[strum(serialize = "alpha_blend_max")] AlphaBlendMax = 22,
    #[strum(serialize = "opaque_alpha_blend")] OpaqueAlphaBlend = 23,
    #[strum(serialize = "alpha_blend_additive_transparent")] AlphaBlendAdditiveTransparent = 24,
}

/// One `function parameters` element of a parameter.
#[derive(Debug, Clone)]
pub struct MaterialFunctionParameter {
    pub kind: MaterialFunctionType,
    pub input_name: String,
    pub range_name: String,
    /// An absent field or an option this build has no variant for reads as
    /// [`MaterialOutputModifier::None`].
    pub output_modifier: MaterialOutputModifier,
    pub output_modifier_input: String,
    pub time_period: f32,
    pub function: Option<TagFunction>,
}

impl MaterialFunctionParameter {
    fn from_struct(s: &TagStruct<'_>) -> Option<Self> {
        Some(Self {
            kind: s.enum_value::<MaterialFunctionType, i32>("type")?.known()?.get(),
            input_name: s.read_string_id("input name").unwrap_or_default(),
            range_name: s.read_string_id("range name").unwrap_or_default(),
            output_modifier: s.enum_or_default::<MaterialOutputModifier, i8>("Output Modifier").get(),
            output_modifier_input: s.read_string_id("Output Modifier Input").unwrap_or_default(),
            time_period: s.read_real("time period").unwrap_or(0.0),
            function: s
                .field("function")
                .and_then(|field| field.as_struct())
                .and_then(|inner| inner.field("data"))
                .and_then(|field| field.as_function()),
        })
    }

    /// The game queues a function to run per draw unless it is constant and
    /// unmodified (`c_material::postprocess`).
    pub fn is_dynamic(&self) -> bool {
        let constant = self.function.as_ref().is_none_or(TagFunction::is_constant);
        !constant || (self.output_modifier != MaterialOutputModifier::None && !self.output_modifier_input.is_empty())
    }
}

/// One `material parameters` element, of a material or its shader.
#[derive(Debug, Clone)]
pub struct MaterialParameter {
    /// The element's index in its `material parameters` block. An element
    /// whose `parameter type` can't be read is left out, so this is not
    /// always the parameter's position in the parsed list.
    pub index: usize,
    pub name: String,
    pub kind: MaterialParameterType,
    pub bitmap: Option<String>,
    pub bitmap_path: String,
    /// Alpha, red, green, blue, as stored.
    pub color: [f32; 4],
    pub real: f32,
    pub vector: [f32; 3],
    pub int_bool: i32,
    pub bitmap_flags: u16,
    pub bitmap_filter_mode: u16,
    pub bitmap_address_mode: u16,
    pub bitmap_address_mode_x: u16,
    pub bitmap_address_mode_y: u16,
    pub bitmap_sharpen_mode: u16,
    pub bitmap_extern_mode: u8,
    pub bitmap_min_mipmap: u8,
    pub bitmap_max_mipmap: u8,
    pub render_phases_used: u8,
    pub functions: Vec<MaterialFunctionParameter>,
    pub display_minimum: f32,
    pub display_maximum: f32,
    pub register_index: u8,
    pub register_offset: u8,
    pub register_count: u8,
    /// An absent field or an option this build has no variant for reads as
    /// [`RegisterSet::Bool`].
    pub register_set: RegisterSet,
}

impl MaterialParameter {
    fn from_struct(s: &TagStruct<'_>, index: usize) -> Option<Self> {
        let byte = |name: &str| s.read_int_any(name).unwrap_or(0) as u8;
        let word = |name: &str| s.read_int_any(name).unwrap_or(0) as u16;
        let color = match s.field("color").and_then(|field| field.value()) {
            Some(crate::tag_files::tag_fields::TagFieldData::RealArgbColor(color)) => [color.alpha, color.red, color.green, color.blue],
            _ => [0.0; 4],
        };
        let vector = s.read_vec3("vector");
        Some(Self {
            index,
            name: s.read_string_id("parameter name").unwrap_or_default(),
            kind: s.enum_value::<MaterialParameterType, i32>("parameter type")?.known()?.get(),
            bitmap: s.read_tag_ref_path("bitmap").filter(|path| !path.is_empty()),
            bitmap_path: s.read_string_id("bitmap path").unwrap_or_default(),
            color,
            real: s.read_real("real").unwrap_or(0.0),
            vector: [vector.i, vector.j, vector.k],
            int_bool: s.read_int_any("int\\bool").unwrap_or(0) as i32,
            bitmap_flags: word("bitmap flags"),
            bitmap_filter_mode: word("bitmap filter mode"),
            bitmap_address_mode: word("bitmap address mode"),
            bitmap_address_mode_x: word("bitmap address mode x"),
            bitmap_address_mode_y: word("bitmap address mode y"),
            bitmap_sharpen_mode: word("bitmap sharpen mode"),
            bitmap_extern_mode: byte("bitmap extern mode"),
            bitmap_min_mipmap: byte("bitmap min mipmap"),
            bitmap_max_mipmap: byte("bitmap max mipmap"),
            render_phases_used: byte("render phases used"),
            functions: s
                .field("function parameters")
                .and_then(|field| field.as_block())
                .map(|block| block.iter().filter_map(|element| MaterialFunctionParameter::from_struct(&element)).collect())
                .unwrap_or_default(),
            display_minimum: s.read_real("display minimum").unwrap_or(0.0),
            display_maximum: s.read_real("display maximum").unwrap_or(0.0),
            register_index: byte("register index"),
            register_offset: byte("register offset"),
            register_count: byte("register count"),
            register_set: s.enum_or_default::<RegisterSet, i8>("register set").get(),
        })
    }

    /// A vertex-stage register.
    pub fn is_vertex(&self) -> bool {
        self.register_set.is_vertex()
    }

    /// The phase mask the parameter's records carry: its `render phases
    /// used`, or every phase when that is 0.
    pub fn phase_mask(&self) -> u8 {
        if self.render_phases_used == 0 { 0xFF } else { self.render_phases_used }
    }
}

fn read_parameters(root: &TagStruct<'_>) -> Vec<MaterialParameter> {
    root.field("material parameters")
        .and_then(|field| field.as_block())
        .map(|block| {
            block
                .iter()
                .enumerate()
                .filter_map(|(index, element)| MaterialParameter::from_struct(&element, index))
                .collect()
        })
        .unwrap_or_default()
}

/// A material parameter's `bitmap flags` (Halo 4 and Halo 2 Anniversary):
/// the render-method bits ([`crate::render_method::bitmap_flags`], where
/// `0x20` gates "bitmap sharpen mode" here) plus three of the material's own,
/// as `c_material::postprocess` (`sub_14087FAD0`, halo2a_tag_test) reads them.
pub mod bitmap_flags {
    use crate::render_method::bitmap_flags as shared;

    pub const FILTER: u16 = shared::FILTER as u16;
    pub const ADDRESS: u16 = shared::ADDRESS as u16;
    pub const ADDRESS_X: u16 = shared::ADDRESS_X as u16;
    pub const ADDRESS_Y: u16 = shared::ADDRESS_Y as u16;
    pub const EXTERN: u16 = shared::EXTERN as u16;
    pub const SHARPEN: u16 = shared::COMPARISON_OR_SHARPEN as u16;
    /// Pushes a dynamic-cubemap extern (`UpdateRelatedPostprocessProperties`).
    pub const DYNAMIC_CUBEMAP: u16 = 0x40;
    pub const MIN_MIP: u16 = 0x80;
    pub const MAX_MIP: u16 = 0x100;
}

/// `material_shader_flags`.
pub mod shader_flags {
    pub const IS_DISTORTION: u32 = 1 << 0;
    pub const IS_DECAL: u32 = 1 << 1;
    pub const IS_VOLUME_FOG: u32 = 1 << 4;
    pub const IS_HOLOGRAM: u32 = 1 << 7;
    pub const IS_BLENDED_HOLOGRAM: u32 = 1 << 8;
    pub const IS_EMBLEM: u32 = 1 << 9;
    pub const IS_ALPHA_CLIP: u32 = 1 << 12;
    pub const IS_LIGHTABLE_TRANSPARENT: u32 = 1 << 13;
}

/// A `material_shader`'s parameters and which vertex shaders it compiled.
#[derive(Debug, Clone, Default)]
pub struct MaterialShader {
    pub flags: u32,
    pub parameters: Vec<MaterialParameter>,
    /// `vertex shader entry points[entry].vertex type shader indices[type].hash`.
    pub vertex_shader_hashes: Vec<Vec<i32>>,
}

impl MaterialShader {
    pub fn from_tag(tag: &TagFile) -> Self {
        let root = tag.root();
        let vertex_shader_hashes = root
            .field("vertex shader entry points")
            .and_then(|field| field.as_block())
            .map(|block| {
                block
                    .iter()
                    .map(|entry| {
                        entry
                            .field("vertex type shader indices")
                            .and_then(|field| field.as_block())
                            .map(|types| types.iter().map(|ty| ty.read_int_any("hash").unwrap_or(0) as i32).collect())
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self {
            flags: root.read_int_any("flags").unwrap_or(0) as u32,
            parameters: read_parameters(&root),
            vertex_shader_hashes,
        }
    }

    /// Whether the shader compiled a vertex shader for an entry point and
    /// vertex type (`sub_140880950`). The tag stores bank hashes; an absent
    /// shader is 0 or -1 [inferred: the bank lookup itself was not read].
    pub fn has_vertex_shader(&self, entry_point: usize, vertex_type: usize) -> bool {
        self.vertex_shader_hashes
            .get(entry_point)
            .and_then(|types| types.get(vertex_type))
            .is_some_and(|&hash| hash != 0 && hash != -1)
    }

    pub fn parameter(&self, name: &str) -> Option<&MaterialParameter> {
        self.parameters.iter().find(|parameter| parameter.name == name)
    }
}

/// A `material`: its shader and its overrides.
#[derive(Debug, Clone, Default)]
pub struct Material {
    pub shader: String,
    pub parameters: Vec<MaterialParameter>,
    pub sort_offset: f32,
    /// An absent field or an option this build has no variant for reads as
    /// [`MaterialAlphaBlendMode::Opaque`].
    pub alpha_blend_mode: MaterialAlphaBlendMode,
    /// An absent field or an option this build has no variant for reads as
    /// [`GlobalSortLayer::Invalid`], which the bake moves to normal outside
    /// screen materials.
    pub sort_layer: GlobalSortLayer,
    pub flags: u8,
    pub render_flags: u8,
    pub transparent_shadow_policy: u8,
}

impl Material {
    pub fn from_tag(tag: &TagFile) -> Self {
        Self::from_struct(&tag.root())
    }

    /// From a `material` struct, as a particle's or decal's embedded one.
    pub fn from_struct(root: &TagStruct<'_>) -> Self {
        let byte = |name: &str| root.read_int_any(name).unwrap_or(0) as u8;
        Self {
            shader: root.read_tag_ref_path("material shader").unwrap_or_default(),
            parameters: read_parameters(root),
            sort_offset: root.read_real("sort offset").unwrap_or(0.0),
            alpha_blend_mode: root.enum_or_default::<MaterialAlphaBlendMode, i8>("alpha blend mode").get(),
            sort_layer: root.enum_or_default::<GlobalSortLayer, i8>("sort layer").get(),
            flags: byte("flags"),
            render_flags: byte("render flags"),
            transparent_shadow_policy: byte("Transparent Shadow Policy"),
        }
    }

    pub fn parameter(&self, name: &str) -> Option<&MaterialParameter> {
        self.parameters.iter().find(|parameter| parameter.name == name)
    }
}

/// `c_material_shader::GetEntrypointRenderPhaseMask` (MCC 0x140880780,
/// X360 0x83A83DE0): which of a record's phase bits an entry point submits.
/// 0 submits every record.
pub fn entry_point_phase_mask(entry_point: usize) -> u8 {
    match entry_point {
        1 => 1,
        2..=11 | 34..=37 => 2,
        21..=24 | 31..=33 => 4,
        _ => 0,
    }
}

#[cfg(test)]
mod tests;
