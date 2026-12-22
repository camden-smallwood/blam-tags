//! What the games do differently when a shader becomes passes, as data: the
//! `materials` of [`RenderRules`](crate::render::render_rules::RenderRules).
//! The numbers of a game stand beside its entries
//! ([`gen3_entries`](crate::render_methods::gen3_entries)) or its register
//! banks ([`dx9_material`](crate::render_methods::dx9_material)).

use blam_shade::engine_constants::ConstantFamily;
use blam_tags::render_method::AlphaBlendMode;

use crate::rasterizer::rasterizer_states::{PassState, VertexLayoutId};
use crate::render_methods::dx9_material::Dx9Rules;
use crate::render_methods::gen3_entries::{ChangeColorRule, CubeChoice, ExposureForm, FogRule, LodBiasRule, SamplerSlots, StateRule};

#[derive(Clone, Copy, Debug)]
pub enum MaterialPassRules {
    /// Halo CE and Halo 2: register banks and DX9 stage states.
    Dx9(Dx9Rules),
    /// Halo 3 and later: named constants and blend modes.
    Gen3(Gen3Rules),
    /// No game's shaders are drawn.
    Plain,
}

impl MaterialPassRules {
    pub const HALO1: Self = Self::Dx9(Dx9Rules::HALO1);
    pub const HALO2: Self = Self::Dx9(Dx9Rules::HALO2);
    pub const HALO3: Self = Self::Gen3(Gen3Rules::HALO3);
    pub const ODST: Self = Self::Gen3(Gen3Rules::ODST);
    pub const REACH: Self = Self::Gen3(Gen3Rules::REACH);
    pub const HALO4: Self = Self::Gen3(Gen3Rules::HALO4);
    pub const H2A: Self = Self::Gen3(Gen3Rules::H2A);
    pub const PLAIN: Self = Self::Plain;
}

/// How a material of Halo 3, ODST, Reach, Halo 4 or Halo 2 Anniversary takes
/// what is not in its tag.
#[derive(Clone, Copy, Debug)]
pub struct Gen3Rules {
    pub family: ConstantFamily,
    /// Which shaders read the fog, and which of the view's rows.
    pub fog: FogRule,
    /// How a self-illumination exposure becomes a factor.
    pub exposure: ExposureForm,
    /// The names of the change colors and what they read without an object.
    pub change_colors: ChangeColorRule,
    pub lod_bias: LodBiasRule,
    /// One sampler a texture, or shared by state where a stage has more than
    /// 16 textures.
    pub samplers: SamplerSlots,
    /// What an object without camouflage gives the shader.
    pub camo_factor: [f32; 4],
    /// The row that moves trees, by the clock in seconds.
    pub tree_timer: fn(time: f32) -> [f32; 4],
    /// The dynamic cubemaps' blend. The rows mean different things: Halo 3
    /// (1, 0, 0, 0); Reach (0, 0, 0, 1) with the cubemap's size and offset.
    pub environment_blend: fn(cube: Option<CubeChoice>) -> [f32; 4],
    pub skinned_layout: VertexLayoutId,
    pub rigid_layout: VertexLayoutId,
    pub world_layout: VertexLayoutId,
    /// The state of an entry by its rule and the tag's blend mode.
    pub states: fn(StateRule, AlphaBlendMode) -> PassState,
}
