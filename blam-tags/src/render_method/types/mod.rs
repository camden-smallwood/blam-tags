//! Render-method runtime types — verbatim mirror of Ares
//! `source/render_methods/render_method_definitions.h`.
//!
//! See `mod.rs` for the high-level overview. This file holds the type
//! definitions; the walkers from `&TagFile` / `&TagStruct` to the
//! corresponding Rust struct are in `parse.rs`.

use crate::math::ArgbColor;
use crate::tag_function::TagFunction;
use crate::typed_enums::{Enum, Flags};

mod enums;
mod halo2_shader;
mod parse;
pub use enums::*;
pub use halo2_shader::{AlphaCompare, AlphaTest, Halo2ShaderParameterType};

// =============================================================================
// Errors
// =============================================================================

#[derive(Debug)]
pub enum RenderMethodError {
    /// A required field was missing from the tag — schema mismatch
    /// or empty in the instance. Carries the dotted field path.
    MissingField(&'static str),
    /// Wrong tag group — caller passed a `TagFile` whose group_tag
    /// doesn't match the constructor's expected type. Carries the
    /// expected and actual 4-byte group tags.
    WrongGroup { expected: [u8; 4], actual: [u8; 4] },
}

impl std::fmt::Display for RenderMethodError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingField(p) => write!(f, "render_method: missing required field: {p}"),
            Self::WrongGroup { expected, actual } => write!(
                f,
                "render_method: wrong tag group (expected {:?}, got {:?})",
                std::str::from_utf8(expected).unwrap_or("????"),
                std::str::from_utf8(actual).unwrap_or("????"),
            ),
        }
    }
}

impl std::error::Error for RenderMethodError {}

// =============================================================================
// TagBlockRange — bit-packed (start_index : 10, count : 6)
// =============================================================================

/// 16-bit packed `(count, start_index)` range of another tag block's
/// elements. Bungie spells this `s_tag_block_index` (Ares
/// `render_methods/render_method_definitions.h:120`) with bitfields
/// `start_index : 10; count : 6;` — equivalently
/// `count = packed >> 10`, `start = packed & 0x3FF`. Named a range here: an
/// element index is the generated `TagBlockIndex<T>`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct TagBlockRange(pub u16);

impl TagBlockRange {
    /// Pack `start` and `count`, which must fit their 10 and 6 bits; out of
    /// range is a debug-build panic, and in release the high bits are lost.
    /// Use [`Self::try_new`] where the values come from tag data.
    pub fn new(start: u16, count: u16) -> Self {
        debug_assert!(start < 1024);
        debug_assert!(count < 64);
        Self((count << 10) | (start & 0x3FF))
    }

    /// Pack `start` and `count`, or `None` when either is too large for its
    /// field (`start` 1023, `count` 63 at most).
    pub fn try_new(start: usize, count: usize) -> Option<Self> {
        let start = u16::try_from(start).ok().filter(|start| *start < 1024)?;
        let count = u16::try_from(count).ok().filter(|count| *count < 64)?;
        Some(Self((count << 10) | start))
    }

    pub fn start(self) -> u16 { self.0 & 0x3FF }
    pub fn count(self) -> u16 { self.0 >> 10 }

    /// Half-open range `start..start+count`, ready to index a
    /// containing `Vec`.
    pub fn range(self) -> std::ops::Range<usize> {
        let s = self.start() as usize;
        s..s + self.count() as usize
    }
}

// =============================================================================
// Routing info
// =============================================================================

/// Per-pass routing entry — maps a constant-table source into a
/// destination D3D register. Mirrors `s_render_method_routing_info`
/// (4 bytes). On-disk layout: `[dest:u16, source:u8, type_specific:u8]`.
///
/// Per the H3 schema (`render_method_routing_info_block` in
/// `definitions/halo3_mcc/render_method_template.json`):
/// - byte 0..1 = `destination index` — D3D constant register or sampler index
/// - byte 2    = `source index` — index into `rmt2.float_constants[]` (the
///   source slot in the constant table this entry pulls from)
/// - byte 3    = `type specific` — "bitmap flags or shader component mask",
///   not used by `submit_static_ps_parameters` for the real-constant path
///
/// Verified against runtime dump of multiple riverworld rmt2s 2026-05-06:
/// byte 2 increments 0,1,2,3 across routing entries (= source_index per
/// schema), byte 3 is always 0 for real-constant routing. (Earlier docs
/// in this file labelled byte 2 as "overlay" — that was wrong; the engine
/// reads byte 2 as the source index.)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderMethodRoutingInfo {
    /// D3D constant index (or sampler index for textures).
    /// Byte offset 0..1 in the routing entry.
    pub destination_index: u16,
    /// Index into `rmt2.float_constants[]` — which slot's resolved
    /// vec4 to write at this destination. Byte offset 2.
    pub source_index: u8,
    /// "type specific" — bitmap flags or shader component mask.
    /// Engine `submit_static_ps_parameters` ignores this for the
    /// real-constant path; relevant for bitmap routing variants.
    /// Byte offset 3.
    pub type_specific: u8,
}

// =============================================================================
// Pass tables
// =============================================================================

/// Per-pass index table inside a [`RenderMethodPostprocessDefinition`]
/// (6 bytes). Three `TagBlockRange` slices into bitmaps, vertex real
/// constants, and pixel real constants — postprocess only ever needs
/// these three (other constant types are pre-baked).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderMethodPostprocessPass {
    pub bitmaps: TagBlockRange,
    pub vertex_real_constants: TagBlockRange,
    pub pixel_real_constants: TagBlockRange,
}

/// Per-pass index table inside a [`RenderMethodTemplate`] (32 bytes
/// in the MCC schema; Ares H3 is 32 bytes too but field-by-field
/// layout differs slightly — MCC stores 12 `s_tag_block_index` slots,
/// vs Ares 12 + four `u8` extern sizes + pad).
///
/// One slot per parameter-usage dimension; the runtime dispatches to a
/// different submit function per slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderMethodTemplatePass {
    pub bitmaps:                       TagBlockRange,
    pub vertex_real_constants:         TagBlockRange,
    pub vertex_int_constants:          TagBlockRange,
    pub vertex_bool_constants:         TagBlockRange,
    pub pixel_real_constants:          TagBlockRange,
    pub pixel_int_constants:           TagBlockRange,
    pub pixel_bool_constants:          TagBlockRange,
    pub extern_bitmaps:                TagBlockRange,
    pub extern_vertex_real_constants:  TagBlockRange,
    pub extern_vertex_int_constants:   TagBlockRange,
    pub extern_pixel_real_constants:   TagBlockRange,
    pub extern_pixel_int_constants:    TagBlockRange,
    /// Registers in the pass's pixel and vertex parameter cbuffers. Halo 4
    /// and H2A passes have no such fields, so both read as 0 there and the
    /// packers size the buffer from the routing instead.
    pub pixel_parameters_size:         u16,
    pub vertex_parameters_size:        u16,
    pub alpha_blend_mode:              i32,
}

// =============================================================================
// Texture / parameter records
// =============================================================================

/// Per-pass texture binding inside a postprocess definition. Mirrors
/// `s_render_method_postprocess_texture` (28 bytes in the MCC schema).
///
/// The `address_mode` byte at offset 0x12 in Ares is two 4-bit nibbles
/// (`address_mode_x : 4` low, `address_mode_y : 4` high). It is split
/// into the two enum fields here for direct use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderMethodPostprocessTexture {
    /// Path to the bound `bitmap` tag (empty when the slot uses an
    /// extern texture instead).
    pub bitmap_path: String,
    pub bitmap_index: i16,
    pub address_mode_x: BitmapAddressMode,
    pub address_mode_y: BitmapAddressMode,
    pub filter_mode: BitmapFilterMode,
    pub comparison_function: BitmapComparisonFunction,
    /// The render target to bind ahead of `bitmap_path`, when there is one
    /// live. `bitmap_path` still binds whenever there is not.
    pub extern_texture_mode: Option<RenderMethodBitmapExternMode>,
    pub texture_transform_constant_index: i8,
    pub texture_transform_overlay_indices: TagBlockRange,
}

/// One `locked parameters` element of a template: the parameter, by name and
/// type, that the shaders referencing it may not override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderMethodLockedParameter {
    pub parameter_name: String,
    pub parameter_type: Option<Enum<RenderMethodParameterType, i32>>,
    /// `animated parameter flags`: bit `n` locks one part of the parameter, an
    /// animated parameter type (`0..=8`) or a sampler field (`LockedPart`).
    pub animated_parameter_flags: u32,
}

/// One entry in [`RenderMethod::parameters`] — a per-instance
/// parameter the artist set on this rmsh. Mirrors
/// `s_render_method_parameter` (60 bytes). Optionally carries one or
/// more animated functions that re-evaluate the value each frame.
///
/// Enum-typed fields (`bitmap_filter_mode`, `bitmap_comparison_function`,
/// `bitmap_address_mode`, `bitmap_address_mode_x`, `bitmap_address_mode_y`)
/// are declared as `_field_short_integer` in the rmsh schema rather than
/// `_field_short_enum`, but the underlying values index the same enums
/// the rmop declares — they are stored as the strong enum type here so
/// downstream code can pattern-match without re-converting from i16.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderMethodParameter {
    pub parameter_name: String,
    pub parameter_type: Option<Enum<RenderMethodParameterType, i32>>,
    pub bitmap_path: String,
    pub real_parameter: f32,
    pub int_parameter: i32,
    /// The per-instance authored color (ARGB). Falls back to opaque-black
    /// when the slot has no `color` field.
    pub color_parameter: ArgbColor,
    pub bitmap_flags: i16,
    pub bitmap_filter_mode: BitmapFilterMode,
    pub bitmap_comparison_function: BitmapComparisonFunction,
    pub bitmap_address_mode: BitmapAddressMode,
    pub bitmap_address_mode_x: BitmapAddressMode,
    pub bitmap_address_mode_y: BitmapAddressMode,
    pub bitmap_anisotropy_amount: i16,
    /// `bitmap extern RTT mode`. Only takes effect when `bitmap_flags` has
    /// bit 4 set; see [`RenderMethodBitmapExternMode`].
    pub bitmap_extern_mode: Option<RenderMethodBitmapExternMode>,
    /// Reach's `bitmap sharpen mode`, which `bitmap_flags` bit 5 applies in
    /// place of Halo 3's comparison function. 0 where the field is absent.
    pub bitmap_sharpen_mode: i16,
    pub animated_parameters: Vec<RenderMethodAnimatedParameter>,
}

/// The render target a bitmap parameter asks for in place of its bitmap,
/// `e_render_method_extern_mode`. Separate from [`RenderMethodExtern`], whose
/// indices these are not. With none live the bitmap binds, so nothing about a
/// parameter's bitmap goes away because it has a mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderMethodBitmapExternMode {
    TextureCamera,
    TextureCameraZ,
    Mirror,
    Refraction,
    Scope,
    /// ODST's: the surface a `shader_screen` is drawn over.
    Screen,
}

impl RenderMethodBitmapExternMode {
    /// 0 is `nothing`, so it and anything out of range are `None`.
    pub fn from_index(index: i128) -> Option<Self> {
        match index {
            1 => Some(Self::TextureCamera),
            2 => Some(Self::TextureCameraZ),
            3 => Some(Self::Mirror),
            4 => Some(Self::Refraction),
            5 => Some(Self::Scope),
            6 => Some(Self::Screen),
            _ => None,
        }
    }
}

/// One entry in [`RenderMethodOption::parameters`] — a definition-time
/// parameter declared by the rmop with full default values. Mirrors
/// `s_render_method_option_parameter` (76 bytes in MCC schema).
#[derive(Debug, Clone, PartialEq)]
pub struct RenderMethodOptionParameter {
    pub parameter_name: String,
    pub parameter_type: Option<Enum<RenderMethodParameterType, i32>>,
    /// When non-`None`, this parameter is sourced from an engine extern
    /// rather than baked/animated values.
    pub source_extern: Option<Enum<RenderMethodExtern, i32>>,
    pub default_bitmap_path: String,
    pub default_real_value: f32,
    pub default_int_bool_value: i32,
    pub flags: i16,
    /// Resolved by the option's name in the tag's own schema, so a later
    /// game's mode (Reach's `texture array quadlinear`) gets its own variant;
    /// a name with no variant resolves to the default.
    /// [`Self::default_filter_mode_index`] is the value as stored.
    pub default_filter_mode: Enum<BitmapFilterMode, i16>,
    pub default_comparison_function: Enum<BitmapComparisonFunction, i16>,
    /// As [`Self::default_filter_mode`]: Halo 3's modes, with the stored
    /// value in [`Self::default_address_mode_index`].
    pub default_address_mode: Enum<BitmapAddressMode, i16>,
    /// `default filter mode` as stored: an index into
    /// [`RenderMethodOption::filter_mode_names`].
    pub default_filter_mode_index: i16,
    /// `default address mode` as stored: an index into
    /// [`RenderMethodOption::address_mode_names`].
    pub default_address_mode_index: i16,
    pub anisotropy_amount: i16,
    pub default_color: ArgbColor,
    pub default_bitmap_scale: f32,
    pub help_text: String,
}

/// One animator wrapping a [`TagFunction`] that drives a channel of an
/// owning [`RenderMethodParameter`]. Mirrors
/// `s_render_method_animated_parameter` (36 bytes).
#[derive(Debug, Clone)]
pub struct RenderMethodAnimatedParameter {
    pub parameter_type: Option<Enum<RenderMethodAnimatedParameterType, i32>>,
    pub input_name: String,
    pub range_name: String,
    pub time_period_in_seconds: f32,
    pub function: Option<TagFunction>,
}

/// Equal when every field is, the function by its stored bytes.
impl PartialEq for RenderMethodAnimatedParameter {
    fn eq(&self, other: &Self) -> bool {
        self.parameter_type == other.parameter_type
            && self.input_name == other.input_name
            && self.range_name == other.range_name
            && self.time_period_in_seconds == other.time_period_in_seconds
            && self.function.as_ref().map(TagFunction::to_bytes) == other.function.as_ref().map(TagFunction::to_bytes)
    }
}

// =============================================================================
// Postprocess definition (the fast-path resolved cbuffer layout)
// =============================================================================

/// Pre-baked, runtime-shaped resolution of an rmsh's parameters.
/// Mirrors `s_render_method_postprocess_definition` (140 bytes).
///
/// When this is non-empty, the runtime hot path uses it directly to
/// push constants — only animated params force a re-walk through
/// [`RenderMethod::parameters`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderMethodPostprocessDefinition {
    /// Path to the `rmt2` tag this postprocess was baked against.
    pub template_path: String,
    pub textures: Vec<RenderMethodPostprocessTexture>,
    /// Each entry is one `real_vector4d` (xyzw) ready to copy into a
    /// shader cbuffer slot — flattened as a `[f32; 4]`.
    pub real_constants: Vec<[f32; 4]>,
    pub int_constants: Vec<i32>,
    /// Bool constants are packed one bit per parameter into a single
    /// `u32` (Ares: `m_bool_constants`).
    pub bool_constants: u32,
    /// One `TagBlockRange` per [`EntryPoint`], indexing into `passes`.
    pub entry_points: Vec<TagBlockRange>,
    pub passes: Vec<RenderMethodPostprocessPass>,
    pub routing_info: Vec<RenderMethodRoutingInfo>,
    pub overlays: Vec<RenderMethodAnimatedParameter>,
    pub blend_mode: i32,
    pub flags: i32,
    /// `s_render_method_postprocess_definition::e_runtime_queryable_property`
    /// — 8 short indices, query helpers omitted.
    pub runtime_queryable_properties: [i16; 8],
}

// =============================================================================
// rmt2 — render_method_template
// =============================================================================

/// Compiled-shader metadata + routing tables. Mirrors
/// `c_render_method_template` (132 bytes).
///
/// In the MCC schema the top-level fields are the "current platform"
/// data (vs. the Ares C++ which exposes them via `m_current_platform`
/// nested).
#[derive(Debug, Clone, PartialEq)]
pub struct RenderMethodTemplate {
    pub vertex_shader_path: String,
    pub pixel_shader_path: String,
    /// One `TagBlockRange` per entry point, indexing into `passes`; a
    /// count of 0 is an entry point the template doesn't support. (The
    /// template's `available entry points` flags say the same and are not
    /// read: Halo 3's 18 names couldn't hold Reach's 30.)
    pub entry_points: Vec<TagBlockRange>,
    pub passes: Vec<RenderMethodTemplatePass>,
    pub routing_info: Vec<RenderMethodRoutingInfo>,
    /// Name table for float (real) constants. Index from a routing
    /// entry's `source_index` to get the parameter name.
    pub float_constants: Vec<String>,
    pub int_constants: Vec<String>,
    pub bool_constants: Vec<String>,
    pub textures: Vec<String>,
}

// =============================================================================
// rmop — render_method_option
// =============================================================================

/// One option's parameter declarations + defaults. Mirrors
/// `c_render_method_option` (12 bytes — single block of parameters).
#[derive(Debug, Clone, PartialEq)]
pub struct RenderMethodOption {
    pub parameters: Vec<RenderMethodOptionParameter>,
    /// This game's names for the bitmap filter modes, in schema order. The
    /// list differs by game — ODST, Reach and later replace Halo 3's last
    /// entries — so a stored mode is named from here, not from
    /// [`BitmapFilterMode`]. Empty when the option declares no parameters.
    pub filter_mode_names: Vec<String>,
    /// This game's names for the bitmap address modes, in schema order:
    /// Reach and later add `mirroronce` and `mirroronce border`.
    pub address_mode_names: Vec<String>,
}

// =============================================================================
// rmdf — render_method_definition
// =============================================================================

/// One row of the rmdf categories block. Names a category (e.g.,
/// "albedo") and lists the option choices available for it; each
/// option links to an `rmop`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderMethodDefinitionCategory {
    pub category_name: String,
    pub vertex_function: String,
    pub pixel_function: String,
    pub options: Vec<RenderMethodDefinitionCategoryOption>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderMethodDefinitionCategoryOption {
    pub option_name: String,
    /// Path to the `rmop` tag declaring this option's parameters.
    pub option_path: String,
    pub vertex_function: String,
    pub pixel_function: String,
}

/// rmdf top level. Mirrors `c_render_method_definition` (92 bytes).
///
/// [`Self::from_struct`] reads the definition's own fields;
/// [`Self::read`](super::definition_gen3) also reads what the Halo 3 and
/// Reach tools read to compile the family's shaders (its name and path, the
/// source file, `use automatic macros`, the entry points, Reach's shared-stage
/// rules and the pixel shaders' vertex type), which `from_struct` leaves
/// empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderMethodDefinition {
    pub global_options_path: String,
    pub categories: Vec<RenderMethodDefinitionCategory>,
    pub shared_pixel_shaders_path: String,
    pub shared_vertex_shaders_path: String,
    pub flags: u32,
    pub version: u32,
    /// The family: `shader`, `terrain`..
    pub name: String,
    /// The tag path it was read from: what tells two definitions of one
    /// file name in different folders apart.
    pub path: String,
    pub dialect: super::dialect::Gen3Dialect,
    /// The file it compiles, as an `#include` names it: Halo 3's `shader.fx`,
    /// Reach's `templated\shader.fx`.
    pub source_file: String,
    /// `use automatic macros`: categories and options named as defines too.
    pub automatic_macros: bool,
    pub entry_points: Vec<String>,
    /// Reach's shared-shader rules by entry point; Halo 3 has none, and
    /// compiles both stages with the material's options.
    pub shared: std::collections::BTreeMap<String, RenderMethodSharedStages>,
    /// The first `vertex_types` entry, which every pixel shader compiles with.
    pub pixel_vertex_type: usize,
}

/// What Reach's tool reads of an entry point's first pass to pick the
/// options each stage compiles with (`sub_140342850` builds the shared
/// shaders; `get_compiled_vertex_shader` 0x14119A2A0 and
/// `get_compiled_pixel_shader` 0x14119A170 choose among them).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderMethodSharedStages {
    /// Flag 0x1: the pixel shader is shared, not the material's own.
    pub shared_pixel: bool,
    /// Flag 0x2: the vertex shaders only tell the default option of their
    /// category from any other, so only options 0 and 1 are compiled.
    pub vertex_two_options: bool,
    pub vertex_category: Option<usize>,
    pub pixel_category: Option<usize>,
}

// =============================================================================
// rmsh / rm** — render_method
// =============================================================================

/// Top-level render_method. Mirrors `c_render_method` (64 bytes).
///
/// Subclasses (rmsh, rmtr, rmw, etc.) prepend their own struct on the
/// outside; the `c_render_method` portion is parsed from the inner
/// `render_method` struct field. This loader takes either form.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderMethod {
    pub definition_path: String,
    /// The tag's `version`: Reach's `shader` group runs
    /// [`RenderMethod::version_update`] on anything older than 9.
    pub version: u8,
    /// Reach's `reference`, as group and path: a template shader whose
    /// options and parameters fill in what this one leaves unset (see
    /// [`RenderMethod::apply_reference_shader`]). `None` without one, and in
    /// every game before Reach.
    pub reference: Option<(u32, String)>,
    /// Reach's `is template`: this shader is one others reference.
    pub is_template: bool,
    /// A template's `locked options`: bit `n` locks category `n` against the
    /// shaders that reference it. Foundation's rule only; tool never reads it
    /// (see [`RenderMethod::option_locked`]).
    pub locked_options: u32,
    /// A template's `locked parameters`, read only inside locked categories
    /// (see [`RenderMethod::parameter_locked`]).
    pub locked_parameters: Vec<RenderMethodLockedParameter>,
    /// One option index per rmdf category (in category order). The
    /// schema stores these as `short_block` of `short`.
    pub options: Vec<i16>,
    pub parameters: Vec<RenderMethodParameter>,
    /// Empty for tags that haven't been postprocessed yet — in that
    /// case, the walker resolves params on the fly via `parameters`
    /// and the rmop defaults.
    pub postprocess_definition: Option<RenderMethodPostprocessDefinition>,
    pub flags: Flags<GlobalRenderMethodFlags, u16>,
    pub sort_layer: Enum<GlobalSortLayer, i8>,
    pub runtime_flags: Flags<GlobalRenderMethodRuntimeFlags, u8>,
    pub custom_fog_setting_index: i32,
    pub prediction_atom_index: i32,
    /// FOURCC of the source tag — `'rmsh'`, `'rmtr'`, `'rmw '`, etc.
    /// The runtime `render_method_submit` chain is class-blind, but
    /// shader assemblers need this to dispatch to the right WGSL
    /// fragments (terrain → 4-layer blend body, water → wave body,
    /// etc.). Zero for `from_struct` callers that don't have the
    /// outer tag context.
    /// See `reference_rmtr_runtime_distinction.md`.
    pub group_tag: u32,
    /// Typed subclass discriminator. Resolved from `group_tag` by
    /// [`Self::from_tag`]; [`RenderMethodClass::Base`] for `from_struct`
    /// callers (embedded walkers set it explicitly). Prefer this over
    /// matching `group_tag` — it is collision-free where the raw fourccs
    /// alias (Contrail vs Cortana), and a group it doesn't list is
    /// [`RenderMethodClass::Other`], never `Base`.
    pub class: RenderMethodClass,
    /// `sted` global-material name(s) from the subclass's OUTER struct,
    /// as many as it declares: 4 for terrain (one per blend channel 0-3),
    /// up to 8 for Reach's mux, 1 for most others, empty for some. Only populated by
    /// [`Self::from_tag`] (the outer fields live above the embedded
    /// `c_render_method` and aren't reachable from `from_struct`).
    pub material_names: Vec<String>,
}

#[cfg(test)]
mod alpha_blend_mode_tests {
    use super::AlphaBlendMode;
    use std::str::FromStr;

    /// The runtime `e_alpha_blend_mode` value order (dllcache
    /// `set_alpha_blend_mode_no_cache @ 0x18066E930`). Locks `maximum`
    /// at 6 between `pre_multiplied_alpha` (5) and `multiply_add` (7).
    #[test]
    fn runtime_enum_value_order() {
        for (i, expected) in [
            (0, AlphaBlendMode::Opaque),
            (1, AlphaBlendMode::Additive),
            (2, AlphaBlendMode::Multiply),
            (3, AlphaBlendMode::AlphaBlend),
            (4, AlphaBlendMode::DoubleMultiply),
            (5, AlphaBlendMode::PreMultipliedAlpha),
            (6, AlphaBlendMode::Maximum),
            (7, AlphaBlendMode::MultiplyAdd),
            (8, AlphaBlendMode::AddSrcTimesDstAlpha),
            (9, AlphaBlendMode::AddSrcTimesSrcAlpha),
            (10, AlphaBlendMode::InvAlphaBlend),
            (11, AlphaBlendMode::MotionBlurStatic),
            (12, AlphaBlendMode::MotionBlurInhibit),
        ] {
            assert_eq!(AlphaBlendMode::from_index(i), Some(expected), "index {i}");
        }
        assert_eq!(AlphaBlendMode::from_index(13), None);
        assert_eq!(AlphaBlendMode::from_index(-1), None);
    }

    /// Names resolve to the runtime value regardless of where the
    /// authored category lists them — the crux of why positional decode
    /// is wrong. In `particle.rmdf`, `pre_multiplied_alpha` is the
    /// 11th `blend_mode` option (category index 10), but it is runtime
    /// value 5; a positional read would mis-decode it as `inv_alpha_blend`
    /// (runtime 10). Name resolution must give `PreMultipliedAlpha`.
    #[test]
    fn name_beats_category_index() {
        assert_eq!(
            AlphaBlendMode::from_str("pre_multiplied_alpha"),
            Ok(AlphaBlendMode::PreMultipliedAlpha)
        );
        // The value at that category index, had we (wrongly) decoded
        // positionally, is a DIFFERENT mode — proving the divergence.
        assert_eq!(AlphaBlendMode::from_index(10), Some(AlphaBlendMode::InvAlphaBlend));
        assert_ne!(
            AlphaBlendMode::from_str("pre_multiplied_alpha").unwrap(),
            AlphaBlendMode::from_index(10).unwrap()
        );
        // Same story for `maximum` (category 5 in particle.rmdf, runtime 6).
        assert_eq!(AlphaBlendMode::from_str("maximum"), Ok(AlphaBlendMode::Maximum));
        assert_eq!(AlphaBlendMode::from_index(5), Some(AlphaBlendMode::PreMultipliedAlpha));
    }

    /// Both underscore (tag option_name) and space (schema) forms parse,
    /// case-insensitively.
    #[test]
    fn name_aliases() {
        assert_eq!(AlphaBlendMode::from_str("add_src_times_dstalpha"), Ok(AlphaBlendMode::AddSrcTimesDstAlpha));
        assert_eq!(AlphaBlendMode::from_str("add src times dstalpha"), Ok(AlphaBlendMode::AddSrcTimesDstAlpha));
        assert_eq!(AlphaBlendMode::from_str("ALPHA_BLEND"), Ok(AlphaBlendMode::AlphaBlend));
        assert!(AlphaBlendMode::from_str("nonsense").is_err());
    }
}

#[cfg(test)]
mod render_method_extern_tests {
    use super::RenderMethodExtern;

    /// Every `source extern` name the shipped H3 editing kit's option tags offer.
    ///
    /// Collected from the option lists embedded in all 176 `render_method_option`
    /// and `render_method_definition` tags in the H3 kit. This is not decoration,
    /// and it matters for a different reason than it used to. A name with no
    /// variant used to panic in `Enum::resolve`, so a missing one was a crash and
    /// impossible to miss; the reader reports an unresolved value now (E01c-02), so
    /// a missing one means the parameter silently reads as something else — wrong
    /// output instead of a stack unwind. Three of these are selected by shipped tags
    /// today; the rest are one user edit away from being selected.
    #[test]
    fn every_h3_source_extern_name_resolves() {
        use std::str::FromStr;
        const H3_EMBEDDED_NAMES: &[&str] = &[
            "none", "texaccum target", "z target", "shadow 1 target", "shadow 2 target",
            "shadow 3 target", "shadow 4 target", "texture camera target", "reflection target",
            "refraction target", "lightmap", "irradiance map red", "irradiance map green",
            "irradiance map blue", "change color primary", "change color secondary",
            "change color tertiary", "change color quaternary", "dynamic environment map 1",
            "dynamic environment map 2", "cook torrance cc0236", "cook torrance dd0236",
            "cook torrance c78d78", "light dir 0", "light color 0", "light dir 1",
            "light color 1", "light dir 2", "light color 2", "light dir 3", "light color 3",
            "irradiance map extra red", "irradiance map extra green",
            "irradiance map extra blue", "dynamic light gel 0", "flat envmap matrix x",
            "flat envmap matrix y", "flat envmap matrix z", "debug tint", "screen constants",
            // Offered by the longer lists other option tags in the same kit embed.
            "unused 0", "ibr target", "cheap texture camera Z", "emblem clan chest texture",
            "emblem player shoulder texture", "bounding sphere", "change color primary anim",
            "change color secondary anim",
        ];
        for name in H3_EMBEDDED_NAMES {
            assert!(
                RenderMethodExtern::from_str(name).is_ok(),
                "no RenderMethodExtern variant for the shipped H3 name {name:?}"
            );
        }
    }

    /// The appended name-only variants keep the schema's indices in place
    /// (index-only decoding reads the same enum by position) and are mapped
    /// above them, up to `COUNT`.
    #[test]
    fn appended_externs_map_above_the_schema_range() {
        assert_eq!(RenderMethodExtern::from_index(0), Some(RenderMethodExtern::None));
        assert_eq!(
            RenderMethodExtern::from_index(20),
            Some(RenderMethodExtern::ObjectEmblemColorBackground)
        );
        assert_eq!(
            RenderMethodExtern::from_index(68),
            Some(RenderMethodExtern::EmblemBitmapsAndData)
        );
        assert_eq!(RenderMethodExtern::from_index(RenderMethodExtern::COUNT as i128), None);
    }
}

#[cfg(test)]
mod sampler_mode_name_tests {
    use super::*;
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::tag_files::single_tag_file::TagFile;

    /// A Reach option keeps its own sampler mode names and its stored
    /// defaults. Halo 3's typed modes have no `mirroronce` or `texture array
    /// quadlinear`, so through them a Reach default read as wrap / trilinear.
    #[test]
    fn a_reach_option_keeps_its_own_sampler_mode_names() {
        let mut tag = TagFile::new("../definitions/haloreach_mcc/render_method_option.json").unwrap();
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("parameters").unwrap();
            let mut block = field.as_block_mut().unwrap();
            block.add_element();
            let mut element = block.element_mut(0).unwrap();
            for (name, value) in [("default filter mode", 8), ("default address mode", 4)] {
                element
                    .field_mut(name)
                    .unwrap()
                    .set(TagFieldData::ShortEnum { value, name: None })
                    .unwrap();
            }
        }
        let option = RenderMethodOption::from_tag(&tag).unwrap();
        let parameter = &option.parameters[0];
        assert_eq!(
            option.filter_mode_names[parameter.default_filter_mode_index as usize],
            "texture array quadlinear"
        );
        assert_eq!(
            option.address_mode_names[parameter.default_address_mode_index as usize],
            "mirroronce"
        );
        assert_eq!(option.address_mode_names.len(), 6);
    }
}
