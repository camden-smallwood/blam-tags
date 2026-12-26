//! Halo 2's shaders as the game has them once they are loaded (Ares
//! `render_methods/render_method_definitions.h` is Halo 3's counterpart).
//!
//! - [`template`]: the `shader_template` tag, which parameters there are and
//!   which passes draw at which size.
//! - [`passes`]: the `shader_pass` tag, a pass's states, stages and constants.
//! - [`shader`]: the `shader` tag brought together with both, every pass with
//!   its values ([`Dx9Pass`]). Nothing that draws reads any of the three tags.
//! - [`externs`]: the values a pass gets when it draws.

use crate::decorators::decorators_halo2::DecoratorSlot;
use crate::render::parameter_animation::Dx9Animation;
use crate::render::render_blend_dx9::Dx9Blend;
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_state_dx9::{Dx9Address, Dx9Cull, Dx9Depth, Dx9DepthBias};
use blam_tags::render_method::AlphaTest;
use std::collections::BTreeMap;

pub mod externs;
pub mod passes;
pub mod shader;
pub mod template;

pub use externs::*;
pub use shader::*;
pub use template::*;

#[cfg(test)]
mod tests;

/// How a Halo 2 material is drawn, beside its shader.
#[derive(Debug, Clone, Default)]
pub struct H2MaterialLook {
    /// Which of a model's damage or hologram shaders this is, drawn from no
    /// batch of its own while the object says so.
    pub shield: Option<Dx9Layer>,
    /// A decorator set's shader, and the classification of its vertex shader
    /// its class draws through. Without Game Shaders it cuts out on its base
    /// map's alpha.
    pub decorator: Option<DecoratorSlot>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Dx9ParameterValue {
    /// A path, as the tag that names it spells it. Whether that bitmap is there
    /// and has the shape the stage reads is for whoever binds it: a missing one
    /// draws another picture than an empty reference does.
    Bitmap(String),
    Value(f32),
    Color([f32; 3]),
    /// Filled at runtime, by this option name of the pass's `source extern`.
    Extern(String),
    /// Nothing in the shader, template or pass supplies it, or the shader has
    /// the bitmap parameter and leaves it empty: `rasterizer\default_2d`,
    /// `_3d` or `_cube_map`, image 0, black ([`EmptyMap`]).
    ///
    /// [`EmptyMap`]: crate::render_methods::material_rules::EmptyMap
    Missing,
}
/// A vertex constant's `component mask`, by option name: what of the
/// register it writes, and for a bitmap's tiling, in what form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentMask {
    /// `x (value)` .. `w (value)`: the one component.
    X,
    Y,
    Z,
    W,
    /// `xyz/rgb (color)`.
    Rgb,
    /// `xyw row1 (2D affine xform)` or `xyzw row1 (3D affine xform)`, and
    /// rows 2 and 3 likewise.
    Row1,
    Row2,
    Row3,
    /// `xyzw (2D simple xform)`.
    SimpleXform,
    /// `xy (2D scale)` and `zw (2D scale)`.
    ScaleXy,
    ScaleZw,
    /// The uniform scales, translations and 3D scale and translation, which
    /// write every component and fill no tiling row; and a number with no name.
    Other,
}

impl ComponentMask {
    /// The mask the option `name` names.
    pub fn named(name: &str) -> Self {
        match name {
            "x (value)" => Self::X,
            "y (value)" => Self::Y,
            "z (value)" => Self::Z,
            "w (value)" => Self::W,
            "xyz/rgb (color)" => Self::Rgb,
            "xyw row1 (2D affine xform)" | "xyzw row1 (3D affine xform)" => Self::Row1,
            "xyw row2 (2D affine xform)" | "xyzw row2 (3D affine xform)" => Self::Row2,
            "xyzw row3 (3D affine xform)" => Self::Row3,
            "xyzw (2D simple xform)" => Self::SimpleXform,
            "xy (2D scale)" => Self::ScaleXy,
            "zw (2D scale)" => Self::ScaleZw,
            _ => Self::Other,
        }
    }

    /// The component a `(value)` mask writes alone.
    pub fn value_channel(self) -> Option<usize> {
        match self {
            Self::X => Some(0),
            Self::Y => Some(1),
            Self::Z => Some(2),
            Self::W => Some(3),
            _ => None,
        }
    }
}

/// A vertex constant's `register bank`, by option name. The game writes a
/// pass's `Cn` constants from vertex register c18 on (MCC Sapien `0xA7ED5A`)
/// and its `Vn` constants from c192 on (`0xA7ECAB`), so `Cn n` is c(18 + n)
/// and `Vn n` is c(192 + n).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegisterBank {
    /// `Vn [0,15]`: c192 to c207. The kit's vertex shaders read `Vn10` to
    /// `Vn15` (c202 to c207): the tints facing the eye and at a glancing
    /// angle, and the lightmap colors and specular tints of a change-color
    /// lightmap pass.
    Vn,
    /// `Cn [0,12]`: c18 to c30, the texture rows and lights; and a number with
    /// no name.
    Cn,
}

impl RegisterBank {
    /// The bank the option `name` names, as `read_enum_option` gives it: the
    /// name the editors show, which drops the stored name's `[0,15]` as a
    /// range, so `Vn`.
    pub fn named(name: &str) -> Self {
        if name == "Vn" { Self::Vn } else { Self::Cn }
    }
}

/// A pass implementation's `channels`, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChannelMask {
    /// `all`, and a number with no name.
    #[default]
    All,
    ColorOnly,
    AlphaOnly,
    /// `custom`: the pass's `channel state` says.
    Custom,
}

impl ChannelMask {
    pub fn named(name: &str) -> Self {
        match name {
            "color only" => Self::ColorOnly,
            "alpha only" => Self::AlphaOnly,
            "custom" => Self::Custom,
            _ => Self::All,
        }
    }
}

/// A parameter's `type`, by option name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterKind {
    Bitmap,
    Value,
    Color,
    Switch,
}

impl ParameterKind {
    /// The kind the option `name` names; none for a number with no name.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "bitmap" => Some(Self::Bitmap),
            "value" => Some(Self::Value),
            "color" => Some(Self::Color),
            "switch" => Some(Self::Switch),
            _ => None,
        }
    }
}

/// A vertex constant the pass fills from a parameter: for a bitmap, a row of
/// its texture transform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dx9VertexConstant {
    pub parameter: String,
    pub bank: RegisterBank,
    pub register: i32,
    pub components: ComponentMask,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Dx9PassTexture {
    pub parameter: String,
    pub mode: String,
    pub value: Dx9ParameterValue,
    /// The stage's authored wrap/mirror/clamp modes, used by the special
    /// water submit path.
    pub address: Option<[Dx9Address; 3]>,
    /// 8 where the stage's `min filter` is `anisotropic` (Sapien 0x83C3C0),
    /// else 1.
    pub anisotropy: u16,
    /// MCC's compiled DX9 sampler state for the ordinary pass submitter.
    pub sampler: Option<passes::H2Sampler>,
}

/// The shader's own choices that its passes' pixel shaders switch on: the
/// places of the options, as `switch` externs 37 and 51 hand them over.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct H2ShaderSwitches {
    /// `specular type`: none, default, dull, shiny.
    pub specular_type: i32,
    /// `lightmap type`: diffuse, default specular, dull specular, shiny
    /// specular.
    pub lightmap_type: i32,
}

/// One implementation of a `shader_pass` with the values one shader gives it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dx9Pass {
    pub path: String,
    /// Its place among the passes of its template's level.
    pub place: u16,
    pub implementation: usize,
    pub vertex_shader: String,
    /// `None` draws without blending.
    pub blend: Option<Dx9Blend>,
    pub depth: Dx9Depth,
    /// Its own bias and its shader's, added.
    pub depth_bias: Dx9DepthBias,
    /// The faces it draws: its `cull state` (`passes::cull_from_mode`).
    pub cull: Dx9Cull,
    pub channels: ChannelMask,
    pub custom_channels: Option<[bool; 4]>,
    pub alpha_test: Option<AlphaTest>,
    /// One per texture stage, in stage order.
    pub textures: Vec<Dx9PassTexture>,
    /// By name. The numbers are the tags': only the translated pixel shader
    /// says which of them are its constants, which the game keeps in bytes
    /// ([`ConstantPrecision::Unorm8`]).
    ///
    /// [`ConstantPrecision::Unorm8`]: crate::render_methods::material_rules::ConstantPrecision::Unorm8
    pub parameters: Vec<(String, Dx9ParameterValue)>,
    pub vertex_constants: Vec<Dx9VertexConstant>,
    /// What the shader animates of `parameters`, by parameter.
    pub animations: BTreeMap<String, Vec<Dx9Animation>>,
    /// The `bitmap index` animation of a bitmap parameter, by parameter:
    /// [`Dx9Animation::scalar`] picks the image. It steps and never blends
    /// (Sapien 0xA7F050): image 0 below 1, else the whole part of the value
    /// modulo the number of images.
    pub image_animations: BTreeMap<String, Dx9Animation>,
    /// How often a bitmap parameter's map repeats, by parameter, where that is
    /// not once; see [`Self::scale`].
    pub scales: BTreeMap<String, [f32; 2]>,
    pub switches: H2ShaderSwitches,
}
impl Dx9Pass {
    /// Whether a surface draws it: one that names no vertex shader is passed
    /// over (`rasterizer_visible_section_build_rendered_geometry`, M
    /// `0x9493D0`). `lightmap_tex_env_no_bump` keeps a plain white stub for
    /// objects that way. A HUD widget brings its own vertices and draws it.
    pub fn draws_geometry(&self) -> bool {
        !self.vertex_shader.is_empty()
    }

    /// How often the map of the bitmap parameter `name` repeats along u and v
    /// before anything animates it.
    pub fn scale(&self, name: &str) -> [f32; 2] {
        self.scales.get(name).copied().unwrap_or([1.0; 2])
    }

    /// The kit's generated source for this pass's implementation.
    pub fn pixel_shader_file(&self) -> String {
        format!(
            "{}_{}.psh",
            self.path.replace(['\\', '/'], "_"),
            self.implementation
        )
    }
}
