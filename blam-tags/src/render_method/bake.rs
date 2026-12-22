//! Engine-faithful rmsh → postprocess bake.
//!
//! Mirrors tool.exe's `update_postprocess @ 0x140C52530` and the four
//! parameter-update sub-functions. Populates a [`RenderMethod`]'s
//! `postprocess_definition` field in-place — after a successful bake the
//! `RenderMethod` looks like it shipped pre-baked from the cache.
//!
//! This file ports each phase, in the order `update_postprocess` runs them;
//! each function names the tool.exe routine it mirrors.

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};

use super::dialect::Gen3Dialect;

use crate::typed_enums::Enum;

use super::types::{
    BitmapAddressMode, BitmapComparisonFunction, BitmapFilterMode, RenderMethod,
    RenderMethodAnimatedParameter, RenderMethodAnimatedParameterType, RenderMethodDefinition,
    RenderMethodClass, RenderMethodDefinitionCategory, RenderMethodOption,
    RenderMethodOptionParameter, RenderMethodParameter, RenderMethodParameterType,
    RenderMethodPostprocessDefinition, RenderMethodPostprocessTexture, RenderMethodTemplate,
    TagBlockRange,
};

use super::cbuffer::{
    baked_time_period, compile_real_constant_at_time, DefaultEvalContext, RenderMethodEvalContext,
};

/// Errors raised by [`RenderMethod::bake`].
#[derive(Debug)]
pub enum BakeError {
    /// rmsh's postprocess block exists but lacks a template path — can't
    /// resolve the rmt2 to drive the bake.
    MissingTemplate,
    /// `rmt2.bool_constants.len() > 32` would overflow the packed
    /// `bool_constants` u32. The engine has the same assert.
    TooManyBooleanConstants,
    /// A packed index the bake writes does not fit its field: a
    /// `TagBlockRange` start past 1023 or count past 63, or an overlay index
    /// past 255 in a routing entry's one-byte source. Only a pathological
    /// tag (over a thousand overlays or routing entries) gets here.
    IndexOverflow,
}

impl std::fmt::Display for BakeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingTemplate => f.write_str("postprocess template path is empty"),
            Self::TooManyBooleanConstants => {
                f.write_str("rmt2.bool_constants.len() > 32 (engine cap)")
            }
            Self::IndexOverflow => f.write_str("a packed overlay or routing index does not fit its field"),
        }
    }
}

impl std::error::Error for BakeError {}

// =============================================================================
// Animated overlay split — sub_140C4F690
// =============================================================================

/// Per-rmop-parameter overlay TagBlockRange (start: index into
/// [`RenderMethodPostprocessDefinition::overlays`], count: how many).
#[derive(Debug, Clone, Default)]
struct OverlayMap {
    /// Flat list of dynamic animated_parameters that need per-frame
    /// re-evaluation. Static (constant) animated_parameters are baked
    /// into `real_constants` Stage 2 instead.
    overlays: Vec<RenderMethodAnimatedParameter>,
    /// Indexed by rmop-chain position: (overlay_start, overlay_count)
    /// packed as a [`TagBlockRange`] (start:10 / count:6) ready to write
    /// into a texture_constant's `texture_transform_overlay_index`.
    per_rmop_param: Vec<TagBlockRange>,
}

impl OverlayMap {
    fn for_rmop_param(&self, idx: usize) -> TagBlockRange {
        self.per_rmop_param
            .get(idx)
            .copied()
            .unwrap_or_default()
    }
}

/// Split an rmsh's animated_parameters into static-baked vs dynamic-overlay
/// groups. Static = `TagFunction::is_constant()` returns `true` (function
/// output is independent of input; baked into `real_constants` Stage 2).
/// Dynamic = everything else; appended to `overlays[]` and referenced
/// per-texture via `texture_transform_overlay_index`.
///
/// Mirrors `sub_140C4F690` in tool.exe.
fn split_animated_parameters(
    rmsh: &RenderMethod,
    rmop_chain: &[RenderMethodOptionParameter],
) -> Result<OverlayMap, BakeError> {
    let mut overlays: Vec<RenderMethodAnimatedParameter> = Vec::new();
    let mut per_rmop_param: Vec<TagBlockRange> = Vec::with_capacity(rmop_chain.len());

    for op in rmop_chain {
        let start = overlays.len();
        if let Some(rm_param) = find_rmsh_override(rmsh, op) {
            for anim in &rm_param.animated_parameters {
                let is_constant = anim
                    .function
                    .as_ref()
                    .map(|f| f.is_constant())
                    .unwrap_or(true);
                if !is_constant {
                    let mut overlay = anim.clone();
                    // `sub_140C4F690` stores a period of about 0 as 1.
                    overlay.time_period_in_seconds = baked_time_period(overlay.time_period_in_seconds);
                    overlays.push(overlay);
                }
            }
        }
        let count = overlays.len() - start;
        // Engine semantic (sub_140C4F690): when count == 0 the start field
        // is also zero. Avoids leaking the "next overlay slot" into idle
        // texture entries' texture_transform_overlay_index.
        let packed = if count == 0 {
            TagBlockRange::default()
        } else {
            TagBlockRange::try_new(start, count).ok_or(BakeError::IndexOverflow)?
        };
        per_rmop_param.push(packed);
    }

    Ok(OverlayMap { overlays, per_rmop_param })
}

// =============================================================================
// rmop chain build — sub_140C4EB10
// =============================================================================

/// `rmdf.flags` bit 0: the definition uses automatic macros, and each category
/// adds parameters carrying its chosen option.
const DEFINITION_AUTOMATIC_MACROS: u32 = 1;

/// What `sub_140C4EB10` leaves in a category marker's rmop `flags` slot.
const CATEGORY_MARKER: i16 = 0xABCDu16 as i16;

/// Every parameter a render method's options declare, `rmdf.global_options`
/// first and then each category in order. Mirrors `sub_140C4EB10`.
///
/// A negative option adds nothing and neither does one past the end, where
/// the shader macros clamp instead. A category `rm.options` has no entry for
/// takes its first option. Lookups take the first match, so a name a global
/// option declares shadows any later one.
///
/// `O` is the option itself or a shared handle on it: a kit's shaders use the
/// same few hundred options, so the chain borrows from them and copies none.
#[derive(Debug, Clone)]
pub struct OptionChain<O> {
    links: Vec<OptionLink<O>>,
}

#[derive(Debug, Clone)]
enum OptionLink<O> {
    Option(O),
    /// A category's marker parameters under automatic macros.
    Markers(Vec<RenderMethodOptionParameter>),
}

impl<O: Borrow<RenderMethodOption>> OptionChain<O> {
    /// The options `rm` has chosen, each loaded by path through `load`; one
    /// that does not load declares nothing.
    pub fn load(rm: &RenderMethod, rmdf: &RenderMethodDefinition, mut load: impl FnMut(&str) -> Option<O>) -> Self {
        let mut links = Vec::with_capacity(rmdf.categories.len() + 1);
        let mut add = |links: &mut Vec<OptionLink<O>>, path: &str| {
            if !path.is_empty()
                && let Some(option) = load(path) {
                    links.push(OptionLink::Option(option));
                }
        };

        add(&mut links, &rmdf.global_options_path);
        for (index, category) in rmdf.categories.iter().enumerate() {
            let chosen = rm.options.get(index).copied().unwrap_or(0);
            if let Some(option) = usize::try_from(chosen).ok().and_then(|at| category.options.get(at)) {
                add(&mut links, &option.option_path);
            }
            if rmdf.flags & DEFINITION_AUTOMATIC_MACROS != 0 {
                let mut markers = vec![category_marker(category, RenderMethodParameterType::Real, chosen)];
                if category.options.len() <= 2 {
                    markers.push(category_marker(category, RenderMethodParameterType::Bool, chosen));
                }
                links.push(OptionLink::Markers(markers));
            }
        }
        Self { links }
    }

    /// Every declaration in order, repeated names included.
    pub fn parameters(&self) -> impl Iterator<Item = &RenderMethodOptionParameter> {
        self.links
            .iter()
            .flat_map(|link| match link {
                OptionLink::Option(option) => {
                    let option: &RenderMethodOption = option.borrow();
                    option.parameters.as_slice()
                }
                OptionLink::Markers(markers) => markers.as_slice(),
            })
            .filter(|parameter| !parameter.parameter_name.is_empty())
    }

    /// The declaration that counts for each name, in order: the first, as the
    /// engine's linear scan finds it.
    pub fn declared(&self) -> Vec<&RenderMethodOptionParameter> {
        let mut seen = HashSet::new();
        self.parameters().filter(|parameter| seen.insert(parameter.parameter_name.as_str())).collect()
    }
}

/// [`OptionChain::parameters`] as the bake's lookup tables want it.
fn build_rmop_chain(
    rm: &RenderMethod,
    rmdf: &RenderMethodDefinition,
    load_rmop: impl FnMut(&str) -> Option<RenderMethodOption>,
) -> Vec<RenderMethodOptionParameter> {
    OptionChain::load(rm, rmdf, load_rmop).parameters().cloned().collect()
}

/// One of the parameters that hand a category's option to `category_<name>`.
pub(super) fn category_marker(
    category: &RenderMethodDefinitionCategory,
    kind: RenderMethodParameterType,
    chosen: i16,
) -> RenderMethodOptionParameter {
    RenderMethodOptionParameter {
        parameter_name: category.category_name.clone(),
        parameter_type: Some(Enum::from_variant(kind)),
        source_extern: None,
        default_bitmap_path: String::new(),
        default_real_value: f32::from(chosen),
        default_int_bool_value: i32::from(chosen),
        flags: CATEGORY_MARKER,
        default_filter_mode: Enum::default(),
        default_comparison_function: Enum::default(),
        default_address_mode: Enum::default(),
        default_filter_mode_index: 0,
        default_address_mode_index: 0,
        anisotropy_amount: 0,
        default_color: Default::default(),
        default_bitmap_scale: 0.0,
        help_text: String::new(),
    }
}

// =============================================================================
// Texture bake — sub_140C50260
// =============================================================================

/// The rmsh's own entry for an rmop parameter: `sub_140C51CA0` matches on name
/// and type both.
pub(super) fn find_rmsh_override<'a>(
    rmsh: &'a RenderMethod,
    op: &RenderMethodOptionParameter,
) -> Option<&'a RenderMethodParameter> {
    let kind = op.parameter_type.map(|kind| kind.get());
    rmsh.parameters
        .iter()
        .find(|p| p.parameter_name == op.parameter_name && p.parameter_type.map(|kind| kind.get()) == kind)
}

/// What a missing bitmap reference bakes to.
pub const DEFAULT_BITMAP: &str = "shaders\\default_bitmaps\\bitmaps\\color_white";

/// A bitmap parameter's binding, as `sub_140C50260` works it out.
///
/// A parameter without a bitmap of its own takes everything from the rmop,
/// whatever else it authors. One with a bitmap takes each sampler field only
/// when `bitmap_flags` says to; `bitmap_extern_mode` is gated the same way,
/// by bit 4. Its `real_parameter` is the image index, which a `FrameIndex`
/// animation replaces.
pub(super) fn bake_texture(
    op: &RenderMethodOptionParameter,
    rm: Option<&RenderMethodParameter>,
) -> RenderMethodPostprocessTexture {
    use super::bitmap_flags::{ADDRESS, ADDRESS_X, ADDRESS_Y, COMPARISON_OR_SHARPEN, EXTERN, FILTER};

    let default_address = op.default_address_mode.get();
    let mut texture = RenderMethodPostprocessTexture {
        bitmap_path: op.default_bitmap_path.clone(),
        bitmap_index: 0,
        address_mode_x: default_address,
        address_mode_y: default_address,
        filter_mode: op.default_filter_mode.get(),
        comparison_function: op.default_comparison_function.get(),
        extern_texture_mode: None,
        texture_transform_constant_index: -1,
        texture_transform_overlay_indices: TagBlockRange::default(),
    };
    if let Some(rm) = rm.filter(|rm| !rm.bitmap_path.is_empty()) {
        let set = |flag: i16| rm.bitmap_flags & flag != 0;
        texture.bitmap_path.clone_from(&rm.bitmap_path);
        texture.bitmap_index = rm.real_parameter as i32 as i16;
        if set(FILTER) {
            texture.filter_mode = rm.bitmap_filter_mode;
        }
        if set(COMPARISON_OR_SHARPEN) {
            texture.comparison_function = rm.bitmap_comparison_function;
        }
        if set(ADDRESS) {
            texture.address_mode_x = rm.bitmap_address_mode;
            texture.address_mode_y = rm.bitmap_address_mode;
        }
        if set(ADDRESS_X) {
            texture.address_mode_x = rm.bitmap_address_mode_x;
        }
        if set(ADDRESS_Y) {
            texture.address_mode_y = rm.bitmap_address_mode_y;
        }
        if set(EXTERN) {
            texture.extern_texture_mode = rm.bitmap_extern_mode;
        }
        for animated in &rm.animated_parameters {
            let kind = animated.parameter_type.map(|kind| kind.get());
            if kind == Some(RenderMethodAnimatedParameterType::FrameIndex) {
                let value = animated.function.as_ref().map_or(0.0, |f| f.evaluate(0.0, 0.0));
                texture.bitmap_index = value as i32 as i16;
            }
        }
    }
    if texture.bitmap_path.is_empty() {
        DEFAULT_BITMAP.clone_into(&mut texture.bitmap_path);
    }
    texture
}

/// Build one `texture_constant` slot: [`bake_texture`], and where its
/// transform and animation live.
fn bake_texture_constant(
    rmsh: &RenderMethod,
    rmop_chain: &[RenderMethodOptionParameter],
    rmop_idx_by_name: &HashMap<&str, usize>,
    overlays: &OverlayMap,
    rmt2_real_param_names: &[String],
    texture_name: &str,
) -> RenderMethodPostprocessTexture {
    let Some((op_idx, op)) = rmop_idx_by_name.get(texture_name).and_then(|&at| Some((at, rmop_chain.get(at)?))) else {
        // The engine logs a SHADER LINK ERROR and leaves the slot zeroed.
        return RenderMethodPostprocessTexture {
            bitmap_path: String::new(),
            bitmap_index: 0,
            address_mode_x: BitmapAddressMode::Wrap,
            address_mode_y: BitmapAddressMode::Wrap,
            filter_mode: BitmapFilterMode::Trilinear,
            comparison_function: BitmapComparisonFunction::Never,
            extern_texture_mode: None,
            texture_transform_constant_index: -1,
            texture_transform_overlay_indices: TagBlockRange::default(),
        };
    };
    let mut texture = bake_texture(op, find_rmsh_override(rmsh, op));
    // 0xFF (-1) means no xform applies (e.g., cubemap parameter).
    texture.texture_transform_constant_index = rmt2_real_param_names
        .iter()
        .position(|n| n == texture_name)
        .and_then(|i| i8::try_from(i).ok())
        .unwrap_or(-1);
    texture.texture_transform_overlay_indices = overlays.for_rmop_param(op_idx);
    texture
}

// =============================================================================
// Real / Int / Bool bake — sub_140C4FE00 / 0xC4FC00 / 0xC4F9C0
// =============================================================================

/// Mirrors `sub_140C4FE00` for one rmt2.float_constants slot. Stage 1 +
/// Stage 2 per parameter_type. Delegates to the existing
/// [`compile_real_constant_at_time`] which we've already verified
/// produces the same bytes as the engine.
fn bake_real_constant(
    rmsh: &RenderMethod,
    rmop_chain: &[RenderMethodOptionParameter],
    rmop_idx_by_name: &HashMap<&str, usize>,
    name: &str,
    ctx: &dyn RenderMethodEvalContext,
) -> [f32; 4] {
    let Some(op) = rmop_idx_by_name.get(name).and_then(|&at| rmop_chain.get(at)) else {
        return [0.0; 4];
    };
    let rm = find_rmsh_override(rmsh, op);
    let (slot, _is_xform) = compile_real_constant_at_time(op, rm, ctx);
    slot
}

/// Mirrors `sub_140C4FC00` for one rmt2.int_constants slot. rmsh override
/// is unconditional when the rmsh has the entry; no animated overlays.
fn bake_int_constant(
    rmsh: &RenderMethod,
    rmop_chain: &[RenderMethodOptionParameter],
    rmop_idx_by_name: &HashMap<&str, usize>,
    name: &str,
) -> u32 {
    let Some(op) = rmop_idx_by_name.get(name).and_then(|&at| rmop_chain.get(at)) else {
        return 0;
    };
    let kind = op.parameter_type.map(|kind| kind.get());
    if !matches!(kind, Some(RenderMethodParameterType::Int | RenderMethodParameterType::Bool)) {
        return 0;
    }
    if let Some(rm) = find_rmsh_override(rmsh, op) {
        rm.int_parameter as u32
    } else {
        op.default_int_bool_value as u32
    }
}

/// Mirrors `sub_140C4F9C0` for one rmt2.bool_constants bit. Returns
/// the bit's value (true → set, false → clear).
fn bake_bool_constant(
    rmsh: &RenderMethod,
    rmop_chain: &[RenderMethodOptionParameter],
    rmop_idx_by_name: &HashMap<&str, usize>,
    name: &str,
) -> bool {
    let Some(op) = rmop_idx_by_name.get(name).and_then(|&at| rmop_chain.get(at)) else {
        return false;
    };
    if op.parameter_type.map(|kind| kind.get()) != Some(RenderMethodParameterType::Bool) {
        return false;
    }
    if let Some(rm) = find_rmsh_override(rmsh, op) {
        rm.int_parameter != 0
    } else {
        op.default_int_bool_value != 0
    }
}

// =============================================================================
// Runtime queryable_properties population
// =============================================================================

/// Per-slot lookup names for `runtime_queryable_properties[0..7]`. Each
/// slot maps to one named parameter; the bake records its index into
/// `textures` (or `real_constants` for slot 4 = `_query_albedo_color`).
///
/// Anchored to Ares `e_runtime_queryable_property` (8 entries):
/// 0: `_query_blend_map`        → "blend_map"
/// 1: `_query_albedo_base_map_0` → "base_map" / "base_map_m_0"
/// 2: `_query_albedo_base_map_1` → "base_map_m_1"
/// 3: `_query_albedo_base_map_2` → "base_map_m_2"
/// 4: `_query_albedo_color`     → "albedo_color" (real_constants)
/// 5: `_query_albedo_base_map_3` → "base_map_m_3"
/// 6: `_query_alpha_map`        → "alpha_map"
/// 7: `_query_pad`              → unused (always -1)
///
/// Multi-name slots (1) handle the rmsh/rmhg "base_map" vs rmtr
/// "base_map_m_0" naming — both used as the engine's "albedo slot 0".
const QUERYABLE_NAMES: [&[&str]; 8] = [
    &["blend_map"],
    &["base_map", "base_map_m_0"],
    &["base_map_m_1"],
    &["base_map_m_2"],
    &["albedo_color"], // slot 4 — real_constants, not textures
    &["base_map_m_3"],
    &["alpha_map"],
    &[],
];

/// Fill `runtime_queryable_properties[0..7]` by looking up each slot's
/// canonical parameter name in the appropriate table (`textures` for
/// the texture-bearing slots; `real_constants` for slot 4). Slot 7 is
/// always -1 (engine `_query_pad`).
///
/// Mirrors tool.exe's post-loop queryable population. The exact tool.exe
/// function isn't yet IDA-anchored (queryable strings aren't referenced
/// directly — the bake probably uses string_ids), but the output matches
/// tagtool dumps across all 5 validation shaders.
fn populate_queryable_properties(
    pp: &mut RenderMethodPostprocessDefinition,
    rmt2: &RenderMethodTemplate,
) {
    pp.runtime_queryable_properties = [-1; 8];
    for (slot, candidates) in QUERYABLE_NAMES.iter().enumerate() {
        // Slot 4 (albedo_color) indexes real_constants; others index textures.
        let pool: &[String] = if slot == 4 {
            &rmt2.float_constants
        } else {
            &rmt2.textures
        };
        for name in *candidates {
            if let Some(idx) = pool.iter().position(|n| n == *name)
                && let Ok(idx_i16) = i16::try_from(idx) {
                    if let Some(property) = pp.runtime_queryable_properties.get_mut(slot) {
                        *property = idx_i16;
                    }
                    break;
                }
        }
    }
}

// =============================================================================
// Template path canonicalization
// =============================================================================

/// Rebuild the canonical template path by padding `rmsh.options` to
/// `rmdf.categories.len()` with trailing 0s and emitting
/// `<dir>\_{opt0}_{opt1}_..._{optN}` (the rmt2 naming convention).
///
/// Author-format rmsh tags often ship with the template_path truncated
/// at the last non-zero option (e.g. `_6_0_0_0_0_0_0_3_0_0`, 10 opts);
/// tool.exe rewrites this during bake to the fully-padded form
/// (`_6_0_0_0_0_0_0_3_0_0_0_0_0` for a 13-category rmdf). A loader that
/// globs the short form finds the template either way, so this is
/// cosmetic for the runtime — but produces byte-equal output to
/// tagtool's `exportcommands` dump.
///
/// Returns `None` if the existing `template_path` has no `\_` separator
/// the canonical form could anchor to (e.g. an empty path).
fn canonical_template_path(template_path: &str, rmsh_options: &[i16], category_count: usize) -> Option<String> {
    // Find the last path-separator + underscore boundary. Everything
    // before that stays as the directory portion. The engine constructs
    // the name as `<dir>\_{joined}.render_method_template`, but our
    // `template_path` here is just `<dir>\_{joined}` (no extension).
    let last_slash = template_path.rfind('\\')?;
    let dir = &template_path[..last_slash];
    let name_start = template_path.get(last_slash + 1..)?;
    // The name should start with `_`. If not, this isn't a canonical
    // rmt2 path; leave it alone.
    if !name_start.starts_with('_') {
        return None;
    }
    // Pad options to category_count with trailing 0s.
    let mut padded: Vec<i16> = rmsh_options.to_vec();
    padded.resize(category_count, 0);
    let mut name = String::with_capacity(name_start.len() + 8);
    for opt in &padded {
        name.push('_');
        // Engine writes the raw option index; negative values rare but
        // legal in the schema (rmdf flag-marker path).
        name.push_str(&opt.to_string());
    }
    Some(format!("{dir}\\{name}"))
}

// =============================================================================
// blend_mode resolution — sub_140C638C0
// =============================================================================

/// `blend_mode_from_string`'s table, `e_render_method_blend_mode`'s order.
pub const BLEND_MODES: [&str; 14] = [
    "opaque",
    "additive",
    "multiply",
    "alpha_blend",
    "double_multiply",
    "pre_multiplied_alpha",
    "maximum",
    "multiply_add",
    "add_src_times_dstalpha",
    "add_src_times_srcalpha",
    "inv_alpha_blend",
    "motion_blur_static",
    "motion_blur_inhibit",
    "add_src_times_srcalpha_accum_alpha",
];

/// Reach tool's `get_alpha_blend_mode_by_name` table (0x141167210). The first
/// thirteen match Halo 3's; the fourteenth and after are Reach's own.
pub const REACH_BLEND_MODES: [&str; 18] = [
    "opaque",
    "additive",
    "multiply",
    "alpha_blend",
    "double_multiply",
    "pre_multiplied_alpha",
    "maximum",
    "multiply_add",
    "add_src_times_dstalpha",
    "add_src_times_srcalpha",
    "inv_alpha_blend",
    "motion_blur_static",
    "motion_blur_inhibit",
    "apply_shadow_into_shadow_mask",
    "alpha_blend_constant",
    "overdraw_apply",
    "wet_screen_effect",
    "minimum",
];

/// Each game's rule for turning the chosen `blend_mode` option into a blend
/// mode. Both compare the name as a prefix, case and all, first match wins:
/// Halo 3 and ODST against [`BLEND_MODES`] (H3 tool `blend_mode_from_string`,
/// a `strncmp` loop), Reach against its longer [`REACH_BLEND_MODES`]; Reach
/// also gives `shader_glass` alpha blend when its definition has no
/// `blend_mode` category (ManagedBlam Reach `c_render_method::postprocess`,
/// sub_1807F2490). Halo 4 has no such option: its blend mode is a field of
/// the material, so it answers `opaque` to both.
impl Gen3Dialect {
    /// The option name's index into this dialect's table: the first entry
    /// the name starts with, or 0 (`opaque`) when none does.
    pub fn mode_index(self, option_name: &str) -> usize {
        let table: &[&str] = match self {
            Self::Halo3 => &BLEND_MODES,
            Self::Reach => &REACH_BLEND_MODES,
            Self::Halo4 => &[],
        };
        table.iter().position(|mode| option_name.starts_with(mode)).unwrap_or(0)
    }

    /// The blend mode `rmsh` bakes to under this dialect's rule.
    pub fn resolve(self, rmsh: &RenderMethod, rmdf: &RenderMethodDefinition) -> i32 {
        match self {
            Self::Halo3 => resolve_blend_mode(rmsh, rmdf),
            Self::Reach => resolve_reach_blend_mode(rmsh, rmdf),
            Self::Halo4 => 0,
        }
    }
}

/// Reach's blend mode as an index into [`REACH_BLEND_MODES`], as
/// `c_render_method::postprocess` (0x141165700) works it out: each entry is
/// compared as a prefix, case and all, and the first match wins, so
/// `alpha_blend_constant` reads as `alpha_blend`. A definition with no
/// `blend_mode` category blends only for `shader_glass` (`class`
/// [`RenderMethodClass::Glass`], set by [`RenderMethod::from_tag`]).
pub fn resolve_reach_blend_mode(rmsh: &RenderMethod, rmdf: &RenderMethodDefinition) -> i32 {
    let Some(at) = rmdf.categories.iter().position(|c| c.category_name == "blend_mode") else {
        return if rmsh.class == RenderMethodClass::Glass { 3 } else { 0 };
    };
    let option = rmsh.options.get(at).copied().unwrap_or(0);
    let Some(option) = usize::try_from(option).ok().and_then(|o| rmdf.categories.get(at)?.options.get(o)) else {
        return 0;
    };
    Gen3Dialect::Reach.mode_index(&option.option_name) as i32
}

/// The chosen `blend_mode` option as an index into [`BLEND_MODES`], which is
/// not the option's own index. The engine compares each entry as a prefix, in
/// order, case and all, so the longest name in the table can never match.
pub fn resolve_blend_mode(rmsh: &RenderMethod, rmdf: &RenderMethodDefinition) -> i32 {
    let Some(at) = rmdf.categories.iter().position(|c| c.category_name == "blend_mode") else {
        return 0;
    };
    let option = rmsh.options.get(at).copied().unwrap_or(0);
    let Some(option) = usize::try_from(option).ok().and_then(|o| rmdf.categories.get(at)?.options.get(o)) else {
        return 0;
    };
    Gen3Dialect::Halo3.mode_index(&option.option_name) as i32
}

// =============================================================================
// Routing inheritance — sub_140C4D8D0
// =============================================================================

/// Mirror of `sub_140C50660`. Iterates a slice of `rmt2.routing_info`
/// (`rmt2_range`), filters each entry by rmop parameter_type and by
/// animated-parameter type, and appends a new entry into
/// `pp.routing_info` for each matching `(rmop, overlay)` pair.
///
/// The output postprocess routing entry repacks the fields:
/// - `destination_index` ← unchanged (preserves the shader register index)
/// - `source_index`      ← OVERLAY INDEX in `pp.overlays` (not rmt2's source)
/// - `type_specific`     ← rmt2's original `source_index` (rmt2 param table idx)
///
/// Returns the count of entries appended; caller packs `(start, count)`
/// into a TagBlockRange for the per-pass field.
/// What every pass's routing is filtered against: the template's routing table, the
/// option parameters and their index by name, and the overlays they made.
#[derive(Clone, Copy)]
struct RoutingSources<'a> {
    rmt2_routing_info: &'a [super::types::RenderMethodRoutingInfo],
    rmop_chain: &'a [RenderMethodOptionParameter],
    rmop_idx_by_name: &'a HashMap<&'a str, usize>,
    overlay_map: &'a OverlayMap,
}

/// A pass field's filter: `1 << parameter_type` and `1 << animated_parameter_type`
/// bitmasks.
#[derive(Clone, Copy)]
struct RoutingFilter {
    types: u32,
    animated_types: u32,
}

fn filter_routing_pass(
    pp_routing_info: &mut Vec<super::types::RenderMethodRoutingInfo>,
    sources: RoutingSources<'_>,
    rmt2_pass_field: TagBlockRange,
    rmt2_param_names: &[String],
    filter: RoutingFilter,
) -> Result<usize, BakeError> {
    let RoutingSources { rmt2_routing_info, rmop_chain, rmop_idx_by_name, overlay_map } = sources;
    let RoutingFilter { types: type_filter, animated_types: anim_type_filter } = filter;
    let mut emitted = 0usize;
    let rmt2_start = rmt2_pass_field.start() as usize;
    let rmt2_count = rmt2_pass_field.count() as usize;
    for rmt2_i in rmt2_start..(rmt2_start + rmt2_count) {
        let Some(rt) = rmt2_routing_info.get(rmt2_i) else { break };
        // Resolve param name via rmt2's source-name table.
        let Some(param_name) = rmt2_param_names.get(rt.source_index as usize) else { continue };
        // Find this name in the rmop chain.
        let Some((op_idx, op)) = rmop_idx_by_name.get(param_name.as_str()).and_then(|&at| Some((at, rmop_chain.get(at)?))) else { continue };
        let Some(ptype) = op.parameter_type.map(|e| e.get()) else { continue };
        // Filter by parameter_type (engine encodes `a4` as a bitmask).
        if (type_filter & (1u32 << (ptype as u32))) == 0 {
            continue;
        }
        // Iterate this param's overlay range and filter by animation type.
        let overlay_range = overlay_map.for_rmop_param(op_idx);
        let ov_start = overlay_range.start() as usize;
        let ov_count = overlay_range.count() as usize;
        for ov_i in ov_start..(ov_start + ov_count) {
            let Some(anim) = overlay_map.overlays.get(ov_i) else { break };
            let Some(atype) = anim.parameter_type.map(|e| e.get()) else { continue };
            if (anim_type_filter & (1u32 << (atype as u32))) == 0 {
                continue;
            }
            // Emit one repacked routing entry.
            pp_routing_info.push(super::types::RenderMethodRoutingInfo {
                destination_index: rt.destination_index,
                source_index:      u8::try_from(ov_i).map_err(|_| BakeError::IndexOverflow)?, // overlay index
                type_specific:     rt.source_index,       // original rmop param index
            });
            emitted += 1;
        }
    }
    Ok(emitted)
}

/// Mirror of `sub_140C4D8D0`. Inherits `entry_points` and `passes` *count*
/// from the rmt2 template, then rebuilds `routing_info` and each pass's
/// 3 TagBlockRange fields by filtering rmt2.routing_info via
/// [`filter_routing_pass`] per (pass × field-category).
///
/// **Gated on overlay count**: the engine only runs this whole block
/// when `postprocess.overlays.count > 0`. Shaders with no dynamic
/// animated_parameters (assault_rifle, terrain, halogram, …) ship with
/// empty entry_points/passes/routing_info — verified against tagtool
/// dumps of those tags. The check is at `sub_140C4D8D0` line:
/// `if ((int)v5[23] > 0)` where `v5[23]` is overlays.count.
///
/// Per-pass filter rules (mirror tool.exe call sites verbatim):
/// - **textures**:      `type_filter = 1<<Bitmap (0x01)`,
///   `anim_type_filter = 1<<FrameIndex (0x80)`
/// - **vertex_real**:   `type_filter = 0xFFFFFFE7` (all except Int, Bool),
///   `anim_type_filter = 0xFFFFFFFF`
/// - **pixel_real**:    same as vertex_real
///
/// The output `pp.routing_info` is populated in entry-point traversal
/// order (not rmt2.passes order) — each pass's TagBlockRange slice is
/// contiguous in the final routing_info block.
fn populate_routing_from_rmt2(
    pp: &mut RenderMethodPostprocessDefinition,
    rmt2: &RenderMethodTemplate,
    rmop_chain: &[RenderMethodOptionParameter],
    rmop_idx_by_name: &HashMap<&str, usize>,
    overlay_map: &OverlayMap,
) -> Result<(), BakeError> {
    // Engine gate: no overlays → no entry_points/passes/routing_info.
    // Without this gate we'd populate everything from rmt2 unconditionally,
    // which diverges from tagtool dumps of any shader without dynamic
    // animated_parameters.
    if overlay_map.overlays.is_empty() {
        pp.entry_points.clear();
        pp.passes.clear();
        pp.routing_info.clear();
        return Ok(());
    }

    // Engine bitmasks (verbatim from sub_140C4D8D0 / sub_140C50660 args).
    const TEXTURE_TYPE_FILTER:    u32 = 1u32 << 0;          // Bitmap only
    const TEXTURE_ANIM_FILTER:    u32 = 1u32 << 7;          // FrameIndex only
    // -25 as i32 widened to u32 = 0xFFFFFFE7 — every type except 3 (Int)
    // and 4 (Bool). In practice covers Bitmap, Color, Real, ArgbColor.
    const REAL_TYPE_FILTER:       u32 = 0xFFFFFFE7;
    const REAL_ANIM_FILTER:       u32 = 0xFFFFFFFF;

    pp.entry_points.clone_from(&rmt2.entry_points);
    pp.routing_info.clear();
    pp.passes = Vec::with_capacity(rmt2.passes.len());

    // Build a per-rmt2-pass index list, ordered by entry-point traversal —
    // the engine populates passes in the order each entry-point references
    // them, so pp.routing_info ends up packed by that order. Walks each
    // rmt2.entry_points[i] and visits its pass-range.
    let mut visited = vec![false; rmt2.passes.len()];
    // Allocate pp.passes slots up front so per-pass writes can land in
    // the rmt2-defined index regardless of traversal order. Each slot
    // stays at Default::default() (all-zero TagBlockIndices) until
    // visited by an entry-point.
    pp.passes.resize(rmt2.passes.len(), super::types::RenderMethodPostprocessPass::default());

    for &ep in &rmt2.entry_points {
        let pass_start = ep.start() as usize;
        let pass_count = ep.count() as usize;
        for pass_idx in pass_start..(pass_start + pass_count) {
            match visited.get_mut(pass_idx) {
                Some(seen) if !*seen => *seen = true,
                _ => continue,
            }
            let Some(rmt2_pass) = rmt2.passes.get(pass_idx) else { continue };

            let sources = RoutingSources {
                rmt2_routing_info: &rmt2.routing_info,
                rmop_chain,
                rmop_idx_by_name,
                overlay_map,
            };
            // textures field
            let routing_start_t = pp.routing_info.len();
            let count_t = filter_routing_pass(
                &mut pp.routing_info,
                sources,
                rmt2_pass.bitmaps,
                &rmt2.textures,
                RoutingFilter { types: TEXTURE_TYPE_FILTER, animated_types: TEXTURE_ANIM_FILTER },
            )?;
            // vertex_real field
            let routing_start_vr = pp.routing_info.len();
            let count_vr = filter_routing_pass(
                &mut pp.routing_info,
                sources,
                rmt2_pass.vertex_real_constants,
                &rmt2.float_constants,
                RoutingFilter { types: REAL_TYPE_FILTER, animated_types: REAL_ANIM_FILTER },
            )?;
            // pixel_real field
            let routing_start_pr = pp.routing_info.len();
            let count_pr = filter_routing_pass(
                &mut pp.routing_info,
                sources,
                rmt2_pass.pixel_real_constants,
                &rmt2.float_constants,
                RoutingFilter { types: REAL_TYPE_FILTER, animated_types: REAL_ANIM_FILTER },
            )?;

            // Engine semantic (mirrors sub_140C4F690 overlay packing):
            // when `count == 0`, the start field is also zero. Avoids
            // leaking the "next free routing slot" into idle pass fields.
            fn pack(start: usize, count: usize) -> Result<TagBlockRange, BakeError> {
                if count == 0 {
                    Ok(TagBlockRange::default())
                } else {
                    TagBlockRange::try_new(start, count).ok_or(BakeError::IndexOverflow)
                }
            }
            let Some(pass_slot) = pp.passes.get_mut(pass_idx) else { continue };
            *pass_slot = super::types::RenderMethodPostprocessPass {
                bitmaps:               pack(routing_start_t,  count_t)?,
                vertex_real_constants: pack(routing_start_vr, count_vr)?,
                pixel_real_constants:  pack(routing_start_pr, count_pr)?,
            };
        }
    }
    Ok(())
}

// =============================================================================
// Top-level bake — sub_140C52530
// =============================================================================

impl RenderMethod {
    /// Engine-faithful tool.exe bake. Populates `self.postprocess_definition`
    /// with what tool.exe would have written into the cache at build time —
    /// matching the runtime view of `s_render_method_postprocess_definition`
    /// for the `(rmsh + rmdf + rmt2 + rmops)` quad.
    ///
    /// Idempotent: when the rmsh already ships pre-baked (`textures.len() > 0`
    /// or `real_constants.len() > 0`), returns `Ok(())` without touching
    /// the existing data.
    ///
    /// `dialect` picks the game's `blend_mode` rule: Halo 3 and Reach resolve
    /// the same option name to different modes.
    pub fn bake(
        &mut self,
        rmdf: &RenderMethodDefinition,
        rmt2: &RenderMethodTemplate,
        load_rmop: impl FnMut(&str) -> Option<RenderMethodOption>,
        dialect: Gen3Dialect,
        eval_time: f32,
    ) -> Result<(), BakeError> {
        self.bake_with_ctx(rmdf, rmt2, load_rmop, dialect, &DefaultEvalContext { eval_time })
    }

    /// Like [`Self::bake`] but threads a caller-supplied
    /// [`RenderMethodEvalContext`] so animated_parameter functions with
    /// named inputs (e.g., `"battery_empty"`) get resolved by the caller's
    /// game state. Most users should use [`Self::bake`] which defaults to
    /// time-only evaluation.
    pub fn bake_with_ctx(
        &mut self,
        rmdf: &RenderMethodDefinition,
        rmt2: &RenderMethodTemplate,
        load_rmop: impl FnMut(&str) -> Option<RenderMethodOption>,
        dialect: Gen3Dialect,
        ctx: &dyn RenderMethodEvalContext,
    ) -> Result<(), BakeError> {
        // Idempotency: bail if the rmsh already carries baked data. Skips
        // both the cache-baked case (textures/real_constants pre-filled)
        // and the "already baked once this session" case.
        if let Some(pp) = self.postprocess_definition.as_ref()
            && (!pp.textures.is_empty() || !pp.real_constants.is_empty()) {
                return Ok(());
            }

        if rmt2.bool_constants.len() > 32 {
            return Err(BakeError::TooManyBooleanConstants);
        }

        // Capture the template path before mutating. The author-format
        // rmsh's postprocess_definition has the template ref even when
        // the rest of the postprocess is empty.
        let template_path = self
            .postprocess_definition
            .as_ref()
            .map(|p| p.template_path.clone())
            .unwrap_or_default();
        if template_path.is_empty() {
            return Err(BakeError::MissingTemplate);
        }

        // Phase 2: rmop chain
        let rmop_chain = build_rmop_chain(self, rmdf, load_rmop);
        // Build a name → rmop-chain-index map so each baker can O(1) the lookup.
        // `sub_140C51C10` scans from the front, so the first of a name wins.
        let mut rmop_idx_by_name: HashMap<&str, usize> = HashMap::new();
        for (i, p) in rmop_chain.iter().enumerate() {
            rmop_idx_by_name.entry(p.parameter_name.as_str()).or_insert(i);
        }

        // Phase 3: animated overlay split (static-vs-dynamic)
        let overlays = split_animated_parameters(self, &rmop_chain)?;

        // Phase 5: four parameter bake loops
        let textures: Vec<RenderMethodPostprocessTexture> = rmt2
            .textures
            .iter()
            .map(|name| {
                bake_texture_constant(
                    self,
                    &rmop_chain,
                    &rmop_idx_by_name,
                    &overlays,
                    &rmt2.float_constants,
                    name,
                )
            })
            .collect();

        let real_constants: Vec<[f32; 4]> = rmt2
            .float_constants
            .iter()
            .map(|name| bake_real_constant(self, &rmop_chain, &rmop_idx_by_name, name, ctx))
            .collect();

        let int_constants: Vec<i32> = rmt2
            .int_constants
            .iter()
            .map(|name| bake_int_constant(self, &rmop_chain, &rmop_idx_by_name, name) as i32)
            .collect();

        let mut bool_constants: u32 = 0;
        for (bit, name) in rmt2.bool_constants.iter().enumerate() {
            if bake_bool_constant(self, &rmop_chain, &rmop_idx_by_name, name) {
                bool_constants |= 1u32 << bit;
            }
        }

        // Phase 8: blend_mode
        let blend_mode = dialect.resolve(self, rmdf);

        // Tool.exe rewrites the template_path during bake by padding
        // rmsh.options to rmdf.categories.len() and emitting the
        // canonical `_{opt0}_..._{optN}` form. The original author-format
        // path is often truncated.
        let canonical_path = canonical_template_path(
            &template_path,
            &self.options,
            rmdf.categories.len(),
        ).unwrap_or(template_path);

        // Phase 6: entry_points / passes / routing_info copy from rmt2.
        // Cloned rather than taken, so a routing overflow leaves the
        // unbaked definition in place; unbaked, it holds little more than
        // the template path.
        let mut pp = self
            .postprocess_definition
            .clone()
            .unwrap_or_default();
        pp.template_path = canonical_path;
        pp.textures = textures;
        pp.real_constants = real_constants;
        pp.int_constants = int_constants;
        pp.bool_constants = bool_constants;
        pp.blend_mode = blend_mode;
        // populate_routing_from_rmt2 reads pp.overlays via overlay_map's
        // `overlays` field, so move it AFTER routing is built. Avoids
        // having to keep `OverlayMap` alive past the texture loop.
        populate_routing_from_rmt2(
            &mut pp,
            rmt2,
            &rmop_chain,
            &rmop_idx_by_name,
            &overlays,
        )?;
        pp.overlays = overlays.overlays;
        populate_queryable_properties(&mut pp, rmt2);

        self.postprocess_definition = Some(pp);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::fixtures::{self, method};
    use super::super::types::RenderMethodBitmapExternMode;

    fn option_parameter(name: &str, kind: RenderMethodParameterType) -> RenderMethodOptionParameter {
        RenderMethodOptionParameter {
            default_bitmap_path: "default".to_owned(),
            default_address_mode: Enum::from_variant(BitmapAddressMode::Clamp),
            default_bitmap_scale: 16.0,
            ..category_marker_named(name, kind)
        }
    }

    fn category_marker_named(name: &str, kind: RenderMethodParameterType) -> RenderMethodOptionParameter {
        let category = RenderMethodDefinitionCategory {
            category_name: name.to_owned(),
            vertex_function: String::new(),
            pixel_function: String::new(),
            options: Vec::new(),
        };
        category_marker(&category, kind, 0)
    }

    fn bitmap_parameter(path: &str, flags: i16) -> RenderMethodParameter {
        RenderMethodParameter {
            parameter_name: "base_map".to_owned(),
            parameter_type: Some(Enum::from_variant(RenderMethodParameterType::Bitmap)),
            bitmap_path: path.to_owned(),
            real_parameter: 3.0,
            int_parameter: 0,
            color_parameter: Default::default(),
            bitmap_flags: flags,
            bitmap_filter_mode: BitmapFilterMode::Point,
            bitmap_comparison_function: BitmapComparisonFunction::Never,
            bitmap_address_mode: BitmapAddressMode::Mirror,
            bitmap_address_mode_x: BitmapAddressMode::BlackBorder,
            bitmap_address_mode_y: BitmapAddressMode::BlackBorder,
            bitmap_anisotropy_amount: 0,
            bitmap_extern_mode: Some(RenderMethodBitmapExternMode::TextureCamera),
            bitmap_sharpen_mode: 0,
            animated_parameters: Vec::new(),
        }
    }

    fn bitmap_option() -> RenderMethodOptionParameter {
        option_parameter("base_map", RenderMethodParameterType::Bitmap)
    }

    #[test]
    fn a_template_without_constants_still_builds_one_register_of_cbuffer() {
        let ctx = super::super::cbuffer::DefaultEvalContext { eval_time: 0.0 };
        let bytes = super::super::cbuffer::rebuild_cbuffer_bytes_at_time(&method(&[]), &empty_template(), &[], &ctx);
        assert_eq!(bytes.len(), 16);
    }

    #[test]
    fn the_cbuffer_takes_the_rmsh_entry_of_the_parameters_own_type() {
        let mut rmsh = method(&[]);
        rmsh.parameters = vec![
            RenderMethodParameter {
                parameter_name: "tint".to_owned(),
                parameter_type: Some(Enum::from_variant(RenderMethodParameterType::Int)),
                int_parameter: 9,
                real_parameter: 9.0,
                ..Default::default()
            },
            RenderMethodParameter {
                parameter_name: "tint".to_owned(),
                parameter_type: Some(Enum::from_variant(RenderMethodParameterType::Real)),
                real_parameter: 0.25,
                ..Default::default()
            },
        ];
        let ops = [option_parameter("tint", RenderMethodParameterType::Real)];
        let template = RenderMethodTemplate { float_constants: vec!["tint".to_owned()], ..empty_template() };
        let ctx = super::super::cbuffer::DefaultEvalContext { eval_time: 0.0 };
        let bytes = super::super::cbuffer::rebuild_cbuffer_bytes_at_time(&rmsh, &template, &ops, &ctx);
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 0.25);
    }

    fn definition(flags: u32, global: &str, options: &[&[&str]]) -> RenderMethodDefinition {
        RenderMethodDefinition { global_options_path: global.to_owned(), flags, ..fixtures::definition(options) }
    }

    /// Each path stands for an option declaring one real of that name.
    fn chain_names(rm: &RenderMethod, rmdf: &RenderMethodDefinition) -> Vec<String> {
        build_rmop_chain(rm, rmdf, |path| {
            Some(RenderMethodOption {
                parameters: vec![option_parameter(path, RenderMethodParameterType::Real)],
                filter_mode_names: Vec::new(),
                address_mode_names: Vec::new(),
            })
        })
        .into_iter()
        .map(|parameter| parameter.parameter_name)
        .collect()
    }

    #[test]
    fn a_parameter_with_no_bitmap_of_its_own_ignores_everything_it_authors() {
        let rm = bitmap_parameter("", 0x1F);
        let texture = bake_texture(&bitmap_option(), Some(&rm));
        assert_eq!(texture.bitmap_path, "default");
        assert_eq!(texture.bitmap_index, 0);
        assert_eq!(texture.address_mode_x, BitmapAddressMode::Clamp);
        assert_eq!(texture.extern_texture_mode, None);
    }

    #[test]
    fn a_missing_bitmap_bakes_to_white() {
        let mut option = bitmap_option();
        option.default_bitmap_path.clear();
        assert_eq!(bake_texture(&option, None).bitmap_path, DEFAULT_BITMAP);
    }

    #[test]
    fn the_image_index_is_the_real_parameter() {
        let rm = bitmap_parameter("own", 0);
        assert_eq!(bake_texture(&bitmap_option(), Some(&rm)).bitmap_index, 3);
    }

    #[test]
    fn bit_4_gates_the_extern_mode() {
        let off = bake_texture(&bitmap_option(), Some(&bitmap_parameter("own", 0x01)));
        assert_eq!(off.extern_texture_mode, None);
        assert_eq!(off.bitmap_path, "own");
        let on = bake_texture(&bitmap_option(), Some(&bitmap_parameter("own", 0x10)));
        assert_eq!(on.extern_texture_mode, Some(RenderMethodBitmapExternMode::TextureCamera));
    }

    #[test]
    fn address_flags_prefer_the_axis_over_the_unified_mode() {
        let unset = bake_texture(&bitmap_option(), Some(&bitmap_parameter("own", 0)));
        assert_eq!(unset.address_mode_x, BitmapAddressMode::Clamp);
        let unified = bake_texture(&bitmap_option(), Some(&bitmap_parameter("own", 0x02)));
        assert_eq!(unified.address_mode_y, BitmapAddressMode::Mirror);
        let axis = bake_texture(&bitmap_option(), Some(&bitmap_parameter("own", 0x06)));
        assert_eq!(axis.address_mode_x, BitmapAddressMode::BlackBorder);
        assert_eq!(axis.address_mode_y, BitmapAddressMode::Mirror);
    }

    #[test]
    fn a_parameter_of_another_type_is_not_an_override() {
        let mut rm = method(&[]);
        rm.parameters.push(bitmap_parameter("own", 0));
        let same = bitmap_option();
        assert!(find_rmsh_override(&rm, &same).is_some());
        let other = option_parameter("base_map", RenderMethodParameterType::Real);
        assert!(find_rmsh_override(&rm, &other).is_none());
    }

    #[test]
    fn the_chain_starts_with_global_options() {
        let names = chain_names(&method(&[0]), &definition(0, "global", &[&["first"]]));
        assert_eq!(names, ["global", "first"]);
    }

    #[test]
    fn a_missing_option_means_the_first_a_bad_one_adds_nothing() {
        let rmdf = definition(0, "", &[&["a", "b"], &["c"], &["d"]]);
        assert_eq!(chain_names(&method(&[1, -1]), &rmdf), ["b", "d"]);
        assert_eq!(chain_names(&method(&[9, 0, 0]), &rmdf), ["c", "d"]);
    }

    /// The first declaration of a name counts, and a shared option is read
    /// through its handle.
    #[test]
    fn the_first_declaration_of_a_name_wins() {
        let option = |value: f32| {
            std::sync::Arc::new(RenderMethodOption {
                parameters: vec![RenderMethodOptionParameter {
                    default_real_value: value,
                    ..option_parameter("tint", RenderMethodParameterType::Real)
                }],
                filter_mode_names: Vec::new(),
                address_mode_names: Vec::new(),
            })
        };
        let rmdf = definition(0, "", &[&["1"], &["2"]]);
        let chain = OptionChain::load(&method(&[0, 0]), &rmdf, |path| path.parse().ok().map(option));
        assert_eq!(chain.parameters().count(), 2);
        let declared = chain.declared();
        assert_eq!(declared.len(), 1);
        assert_eq!(declared[0].default_real_value, 1.0);
    }

    #[test]
    fn automatic_macros_add_the_category_and_its_bool_when_small() {
        let rmdf = definition(1, "", &[&["a", "b"], &["c", "d", "e"]]);
        assert_eq!(
            chain_names(&method(&[1, 2]), &rmdf),
            ["b", "category0", "category0", "e", "category1"],
        );
        let chain = build_rmop_chain(&method(&[1, 2]), &rmdf, |_| None);
        assert_eq!(chain[0].default_real_value, 1.0);
        assert_eq!(chain[1].default_int_bool_value, 1);
        assert_eq!(chain[2].default_real_value, 2.0);
        assert_eq!(chain[0].flags, CATEGORY_MARKER);
    }

    #[test]
    fn blend_mode_is_the_tables_index_not_the_options() {
        let mut rmdf = definition(0, "", &[&["opaque", "pre_multiplied_alpha", "ADDITIVE"]]);
        rmdf.categories[0].category_name = "blend_mode".to_owned();
        assert_eq!(resolve_blend_mode(&method(&[1]), &rmdf), 5);
        assert_eq!(resolve_blend_mode(&method(&[2]), &rmdf), 0, "case and all, so ADDITIVE matches nothing");
        assert_eq!(resolve_blend_mode(&method(&[7]), &rmdf), 0);
    }

    /// H3 tool's `blend_mode_from_string` (via `render_method_update_postprocess`
    /// 0x140C52530) is a `strncmp` over its table, case and all, so a
    /// capitalised option name matches nothing and bakes as `opaque`.
    #[test]
    fn halo3_matches_case_and_all() {
        assert_eq!(Gen3Dialect::Halo3.mode_index("Alpha_blend"), 0);
        assert_eq!(Gen3Dialect::Halo3.mode_index("alpha_blend"), 3);
    }

    /// Halo 4's materials hold their blend mode in a field, so no option name
    /// means one.
    #[test]
    fn halo4_has_no_blend_mode_option() {
        assert_eq!(Gen3Dialect::Halo4.mode_index("alpha_blend"), 0);
        let mut rmdf = definition(0, "", &[&["opaque", "additive"]]);
        rmdf.categories[0].category_name = "blend_mode".to_owned();
        assert_eq!(Gen3Dialect::Halo4.resolve(&method(&[1]), &rmdf), 0);
    }

    #[test]
    fn the_longest_blend_mode_matches_as_its_prefix() {
        let mut rmdf = definition(0, "", &[&["add_src_times_srcalpha_accum_alpha"]]);
        rmdf.categories[0].category_name = "blend_mode".to_owned();
        assert_eq!(resolve_blend_mode(&method(&[0]), &rmdf), 9);
    }

    #[test]
    fn reach_matches_case_and_all_and_takes_the_first_prefix() {
        let mut rmdf = definition(0, "", &[&["opaque", "ADDITIVE", "alpha_blend_constant", "minimum", "pre_multiplied_alpha"]]);
        rmdf.categories[0].category_name = "blend_mode".to_owned();
        assert_eq!(resolve_reach_blend_mode(&method(&[1]), &rmdf), 0, "neither game ignores case");
        assert_eq!(resolve_blend_mode(&method(&[1]), &rmdf), 0);
        assert_eq!(resolve_reach_blend_mode(&method(&[2]), &rmdf), 3, "alpha_blend comes first");
        assert_eq!(resolve_reach_blend_mode(&method(&[3]), &rmdf), 17);
        assert_eq!(resolve_reach_blend_mode(&method(&[4]), &rmdf), 5);
    }

    fn empty_template() -> RenderMethodTemplate {
        RenderMethodTemplate {
            vertex_shader_path: String::new(),
            pixel_shader_path: String::new(),
            entry_points: Vec::new(),
            passes: Vec::new(),
            routing_info: Vec::new(),
            float_constants: Vec::new(),
            int_constants: Vec::new(),
            bool_constants: Vec::new(),
            textures: Vec::new(),
        }
    }

    fn baked_blend_mode(mut rmsh: RenderMethod, rmdf: &RenderMethodDefinition, dialect: Gen3Dialect) -> i32 {
        rmsh.postprocess_definition = Some(RenderMethodPostprocessDefinition {
            template_path: r"shaders\shader_templates\_0".to_owned(),
            ..Default::default()
        });
        rmsh.bake(rmdf, &empty_template(), |_| None, dialect, 0.0).unwrap();
        rmsh.postprocess_definition.unwrap().blend_mode
    }

    /// The bake used Halo 3's table whatever the game, so a Reach shader's
    /// `minimum` or `apply_shadow_into_shadow_mask` baked as opaque and Reach
    /// glass without a `blend_mode` category did not blend.
    #[test]
    fn a_reach_bake_uses_reachs_blend_table() {
        let mut rmdf = definition(0, "", &[&["minimum", "apply_shadow_into_shadow_mask"]]);
        rmdf.categories[0].category_name = "blend_mode".to_owned();
        assert_eq!(baked_blend_mode(method(&[0]), &rmdf, Gen3Dialect::Reach), 17);
        assert_eq!(baked_blend_mode(method(&[1]), &rmdf, Gen3Dialect::Reach), 13);
        assert_eq!(baked_blend_mode(method(&[0]), &rmdf, Gen3Dialect::Halo3), 0);

        let plain = definition(0, "", &[&["a"]]);
        let mut glass = method(&[0]);
        glass.group_tag = u32::from_be_bytes(*b"rmgl");
        glass.class = RenderMethodClass::Glass;
        assert_eq!(baked_blend_mode(glass.clone(), &plain, Gen3Dialect::Reach), 3);
        assert_eq!(baked_blend_mode(glass, &plain, Gen3Dialect::Halo3), 0);
    }

    #[test]
    fn reach_glass_without_a_blend_mode_category_blends() {
        let rmdf = definition(0, "", &[&["a", "b"]]);
        let mut glass = method(&[0]);
        glass.group_tag = u32::from_be_bytes(*b"rmgl");
        glass.class = RenderMethodClass::Glass;
        assert_eq!(resolve_reach_blend_mode(&glass, &rmdf), 3);
        let mut foliage = method(&[0]);
        foliage.group_tag = u32::from_be_bytes(*b"rmfl");
        foliage.class = RenderMethodClass::Foliage;
        assert_eq!(resolve_reach_blend_mode(&foliage, &rmdf), 0);
    }

    #[test]
    fn block_index_packing_matches_engine() {
        // shrine_clouds_sandstorm detail_map: overlays start=0, count=2
        // → tagtool dumps `TextureTransformOverlayIndices.Integer 2048` = 0x800.
        let bi = TagBlockRange::new(0, 2);
        assert_eq!(bi.0, 0x800);
        // detail_map2: start=2, count=2 → tagtool dumps 2050 = 0x802.
        let bi = TagBlockRange::new(2, 2);
        assert_eq!(bi.0, 0x802);
    }

    /// A start or count past its bit field is refused rather than packed
    /// with its high bits lost.
    #[test]
    fn block_index_refuses_what_its_fields_cannot_hold() {
        assert_eq!(TagBlockRange::try_new(2, 2), Some(TagBlockRange::new(2, 2)));
        assert_eq!(TagBlockRange::try_new(1023, 63), Some(TagBlockRange::new(1023, 63)));
        assert_eq!(TagBlockRange::try_new(1024, 1), None);
        assert_eq!(TagBlockRange::try_new(0, 64), None);
        assert_eq!(TagBlockRange::try_new(70_000, 1), None);
    }
}
