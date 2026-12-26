//! What the games' tools do around a shader compile (Ares
//! `shader_compiler/`): the entry points and defines a pass compiles with, and
//! where its includes come from.
//!
//! Everything here only says what to compile, as a `PassRecipe`; the
//! [library](crate::shader_library) reads the files, translates and keeps.

pub mod global_shaders_halo4;
pub mod material_shader_halo4;
pub mod shader_compile_gen3;
pub mod shader_compiler_gen3;
pub mod shader_define_gen3;
pub mod shader_include_gen3;

use crate::hlsl::emit::ScreenCoordinates;
use crate::hlsl::parse::{Expression, Program};
use crate::shader_library::Gen3Dialect;

/// Our triangle over the target for a `shader_screen`, whose pixel stage reads
/// a texture coordinate that runs down the picture, as a bitmap's does.
pub(crate) const SCREEN_VERTEX: &str = include_str!("screen.vert");

/// The same for the engine's passes, which read other targets with it: the
/// coordinate runs with the target's own rows.
pub(crate) const TARGET_VERTEX: &str = include_str!("screen_halo4.vert");

/// Both texts' function.
pub(crate) const SCREEN_VERTEX_ENTRY: &str = "baboon_screen_vs";

/// A pass before any of its files is read.
#[derive(Debug, Clone)]
pub(crate) struct PassRecipe {
    pub(crate) dialect: Gen3Dialect,
    pub(crate) vertex: StageRecipe,
    pub(crate) pixel: StageRecipe,
    /// `TranslateOptions` of the same names.
    pub(crate) lod_bias: bool,
    pub(crate) screen: ScreenCoordinates<'static>,
    pub(crate) turned_dfdy: bool,
    pub(crate) loaded: &'static [&'static str],
}

#[derive(Debug, Clone)]
pub(crate) struct StageRecipe {
    pub(crate) text: StageText,
    pub(crate) defines: Vec<(String, String)>,
    pub(crate) entry: StageEntry,
    /// Vertex inputs by semantic that arrive as integers.
    pub(crate) integer_inputs: &'static [&'static str],
    /// `TranslateOptions` of the same name.
    pub(crate) instance_vertices: Option<u32>,
}

/// Where a stage's text starts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum StageText {
    /// `#include` this: Halo 3's and Reach's sources are tags of their own.
    Include(String),
    /// The effect inside this `material_shader` tag.
    Effect(String),
    /// A text of ours.
    Own(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StageEntry {
    Function(String),
    /// The vertex function of a technique's pass; `from` names the technique
    /// that has it, or another pass of this one.
    Vertex { technique: String, pass: &'static str, from: Option<String> },
    /// The pixel function of a technique: its `_default` pass's, else that of
    /// the pass the vertex stage is from, else, with no such pass (our
    /// triangle stands in for it), the only one there is.
    Pixel { technique: String, pass: Option<&'static str>, from: Option<String> },
    /// The compute function of a technique, whatever pass has it.
    Compute { technique: String },
}

/// What an entry comes to in the parsed text.
pub(crate) enum Entry<'a> {
    /// The function, and what its `uniform` parameters are given.
    Function(&'a str, &'a [Expression]),
    /// The pass is there and has no pixel stage: it only writes depth.
    NoStage,
    Missing,
}

impl StageEntry {
    pub(crate) fn find<'a>(&'a self, program: &'a Program) -> Entry<'a> {
        match self {
            Self::Function(name) if program.functions.iter().any(|function| *function.name == **name) => Entry::Function(name, &[]),
            Self::Function(_) => Entry::Missing,
            Self::Vertex { technique, pass, from } => material_shader_halo4::vertex_entry(program, technique, pass, from.as_deref()),
            Self::Pixel { technique, pass, from } => material_shader_halo4::pixel_entry(program, technique, *pass, from.as_deref()),
            Self::Compute { technique } => material_shader_halo4::compute_entry(program, technique),
        }
    }
}
