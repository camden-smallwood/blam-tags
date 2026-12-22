//! Render-method parameter resolution — Bungie-runtime mirror.
//!
//! This is the "walker" that takes an `rmsh` + its `rmdf` + the
//! per-category `rmop` tags and produces a flat
//! `name → ResolvedParameter` map ready for a renderer to consume.
//!
//! Mirrors the resolution layer of
//! `render_method_submit_volatile_per_node`
//! (Ares `render_method_submit.cpp:700`, IDA `0x180683AF0`) — minus
//! the rmt2 cbuffer-routing step, which is a separate pass.
//!
//! ## Resolution rules (per parameter declared by the active rmops)
//!
//! 1. If the rmop declares a non-`None` `source_extern`, the parameter
//!    is engine-bound — emit [`ParameterSource::Extern`] and the
//!    renderer fills it in at draw time.
//! 2. Otherwise, look up the parameter by name in `rmsh.parameters`:
//!    - If present and animated, evaluate the function at `(0, 0)`
//!      (the static-resolve case; renderers that animate evaluate the
//!      parameter's function themselves each frame).
//!    - If present and static, take the inline `real_parameter` /
//!      `bitmap_path`.
//!    - If absent, fall back to the rmop's default.
//!
//! ## Active-options selection
//!
//! `rmsh.options[i]` is the chosen option index for `rmdf.categories[i]`.
//! When `options` is shorter than `categories` (a common case — newer
//! rmdfs add categories), missing entries default to option index 0.

use std::borrow::Borrow;

use super::bake::{bake_texture, find_rmsh_override, OptionChain};
use super::cbuffer::compile_real_constant;
use super::types::{
    BitmapAddressMode, BitmapFilterMode, RenderMethod, RenderMethodBitmapExternMode,
    RenderMethodDefinition, RenderMethodExtern, RenderMethodOption, RenderMethodOptionParameter,
    RenderMethodParameter, RenderMethodParameterType,
};

// =============================================================================
// Output types
// =============================================================================

/// One resolved parameter — the unit a renderer consumes per-material.
#[derive(Debug, Clone)]
pub struct ResolvedParameter {
    pub name: String,
    pub parameter_type: RenderMethodParameterType,
    pub source: ParameterSource,
}

/// Either a value baked in at resolve time or an extern that the
/// renderer pulls from engine state at draw time.
#[derive(Debug, Clone)]
pub enum ParameterSource {
    /// The value is fully resolved here. The variant inside matches
    /// the parameter's `RenderMethodParameterType`.
    Inline(ResolvedValue),
    /// The runtime sources this parameter from engine state at draw time.
    Extern(RenderMethodExtern),
}

/// Resolved per-parameter value. The variant axis matches Bungie's
/// `e_render_method_parameter_type`.
#[derive(Debug, Clone)]
pub enum ResolvedValue {
    Bitmap(BitmapBinding),
    /// `Color` and `ArgbColor` parameters both land here. The 4 slots
    /// are R, G, B, A in `[0, 1]` -- the constant-buffer order the bake
    /// writes (`compile_real_constant`), not the tag's ARGB packing; bit-pack
    /// via [`crate::math::ArgbColor`] if you need the original `u32`.
    Color([f32; 4]),
    Real(f32),
    Int(i32),
    Bool(bool),
}

/// Per-bitmap-parameter binding info. Mirrors the union of fields the
/// runtime samples per-texture (path + sampler state + extern mode).
///
/// `address_mode` is the unified axis mode — for materials that author
/// per-axis overrides (`bitmap_address_mode_x` / `_y` on the rmsh
/// parameter), see `address_mode_x` / `address_mode_y`.
#[derive(Debug, Clone)]
pub struct BitmapBinding {
    /// Tag-relative path to the `.bitmap` (e.g.,
    /// `objects\characters\grunt\bitmaps\grunt`). Never empty: a
    /// missing reference bakes to `color_white`.
    pub bitmap_path: String,
    /// Index into the bitmap tag's images block.
    pub bitmap_index: i16,
    pub filter_mode: BitmapFilterMode,
    /// Unified address mode — the rmsh parameter's `bitmap_address_mode`
    /// only when it sets `bitmap_flags` bit `0x02` and names a bitmap;
    /// otherwise the rmop's `default_address_mode`. Per-axis overrides
    /// (`bitmap_address_mode_x` / `_y`) are surfaced separately as
    /// `address_mode_x` / `address_mode_y`.
    pub address_mode: BitmapAddressMode,
    /// Per-axis U/X address mode, as the texture bake works it out: the
    /// rmsh's sampler fields count only when its parameter names a bitmap
    /// (see `bake_texture`); otherwise the rmop default.
    pub address_mode_x: BitmapAddressMode,
    /// Per-axis V/Y address mode, gated like [`Self::address_mode_x`].
    pub address_mode_y: BitmapAddressMode,
    /// A render target to bind ahead of `bitmap_path`, when one is live.
    pub extern_texture_mode: Option<RenderMethodBitmapExternMode>,
    /// The rmop's anisotropy. The bake does not carry it.
    pub anisotropy_amount: i16,
}

// =============================================================================
// Walker
// =============================================================================

/// A fully-resolved render_method, ready for a renderer to consume.
#[derive(Debug, Clone, Default)]
pub struct ResolvedRenderMethod {
    /// Lookup by Bungie parameter name (e.g., `"base_map"`,
    /// `"diffuse_coefficient"`). Insertion order follows the rmdf
    /// category order, then rmop parameter order — same order the
    /// runtime walks.
    pub parameters: Vec<ResolvedParameter>,
    /// FOURCC of the source rm** tag — `'rmsh'`, `'rmtr'`, `'rmw '`,
    /// etc. Threaded from `RenderMethod.group_tag`. The runtime
    /// `render_method_submit` chain ignores this (verified via
    /// dllcache decomp), but shader assemblers need it to dispatch
    /// to the right WGSL fragments.
    pub group_tag: u32,
}

impl ResolvedRenderMethod {
    /// Static resolve — evaluates animated functions at `(input, range)
    /// = (0, 0)`, which is what the runtime does at load time and what
    /// 99% of rmsh tags actually need (constant params).
    pub fn resolve(
        rm: &RenderMethod,
        rmdf: &RenderMethodDefinition,
        load_rmop: impl FnMut(&str) -> Option<RenderMethodOption>,
    ) -> Self {
        Self::of_chain(rm, &OptionChain::load(rm, rmdf, load_rmop))
    }

    /// [`Self::resolve`] over options already loaded, borrowed from whoever
    /// keeps them.
    pub fn of_chain<O: Borrow<RenderMethodOption>>(rm: &RenderMethod, chain: &OptionChain<O>) -> Self {
        let parameters = chain.declared().into_iter().map(|declared| rm.resolve_parameter(declared)).collect();
        Self { parameters, group_tag: rm.group_tag }
    }

    /// O(N) lookup by Bungie parameter name. For renderers that need
    /// random-access by-name, build their own `HashMap` once.
    pub fn find(&self, name: &str) -> Option<&ResolvedParameter> {
        self.parameters.iter().find(|p| p.name == name)
    }
}

// =============================================================================
// Per-parameter resolution
// =============================================================================

impl RenderMethod {
    /// The method's own entry for a parameter an option declares: name and
    /// type both match.
    pub fn own_parameter(&self, declared: &RenderMethodOptionParameter) -> Option<&RenderMethodParameter> {
        find_rmsh_override(self, declared)
    }

    /// One declared parameter with the method's own value laid over the
    /// option's default.
    pub fn resolve_parameter(&self, declared: &RenderMethodOptionParameter) -> ResolvedParameter {
        resolve_one(self, declared)
    }
}

fn resolve_one(rm: &RenderMethod, op_param: &RenderMethodOptionParameter) -> ResolvedParameter {
    let parameter_type = op_param.parameter_type.map(|e| e.get()).unwrap_or(RenderMethodParameterType::Real);

    // 1. Extern wins.
    if let Some(ext) = op_param.source_extern.map(|e| e.get())
        && ext != RenderMethodExtern::None {
            return ResolvedParameter {
                name: op_param.parameter_name.clone(),
                parameter_type,
                source: ParameterSource::Extern(ext),
            };
        }

    // 2. rmsh override. Curves evaluate at (0, 0), as the bake's do.
    let rm_param = find_rmsh_override(rm, op_param);

    let value = match parameter_type {
        RenderMethodParameterType::Bitmap => {
            ResolvedValue::Bitmap(resolve_bitmap(op_param, rm_param))
        }
        RenderMethodParameterType::Color | RenderMethodParameterType::ArgbColor => {
            let (slot, _) = compile_real_constant(op_param, rm_param);
            ResolvedValue::Color(slot)
        }
        RenderMethodParameterType::Real => {
            let (slot, _) = compile_real_constant(op_param, rm_param);
            ResolvedValue::Real(slot[0])
        }
        // Read the integer itself, as the int-constant bake does: a trip
        // through the f32 cbuffer lane drops low bits above 2^24.
        RenderMethodParameterType::Int => {
            ResolvedValue::Int(rm_param.map_or(op_param.default_int_bool_value, |p| p.int_parameter))
        }
        RenderMethodParameterType::Bool => {
            ResolvedValue::Bool(rm_param.map_or(op_param.default_int_bool_value, |p| p.int_parameter) != 0)
        }
    };

    ResolvedParameter {
        name: op_param.parameter_name.clone(),
        parameter_type,
        source: ParameterSource::Inline(value),
    }
}

fn resolve_bitmap(
    op_param: &RenderMethodOptionParameter,
    rm_param: Option<&RenderMethodParameter>,
) -> BitmapBinding {
    let texture = bake_texture(op_param, rm_param);
    // The unified mode is what the rmsh authored only when it applies.
    let address_mode = match rm_param {
        Some(p) if p.bitmap_flags & super::bitmap_flags::ADDRESS != 0 && !p.bitmap_path.is_empty() => p.bitmap_address_mode,
        _ => op_param.default_address_mode.get(),
    };
    BitmapBinding {
        bitmap_path: texture.bitmap_path,
        bitmap_index: texture.bitmap_index,
        filter_mode: texture.filter_mode,
        address_mode,
        address_mode_x: texture.address_mode_x,
        address_mode_y: texture.address_mode_y,
        extern_texture_mode: texture.extern_texture_mode,
        anisotropy_amount: op_param.anisotropy_amount,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::bake::category_marker;
    use super::super::types::RenderMethodDefinitionCategory;
    use crate::typed_enums::Enum;

    #[test]
    fn a_large_int_parameter_resolves_exactly() {
        let category = RenderMethodDefinitionCategory {
            category_name: "count".to_owned(),
            vertex_function: String::new(),
            pixel_function: String::new(),
            options: Vec::new(),
        };
        let op = RenderMethodOptionParameter {
            flags: 0,
            ..category_marker(&category, RenderMethodParameterType::Int, 0)
        };
        let rm = RenderMethod {
            parameters: vec![RenderMethodParameter {
                parameter_name: "count".to_owned(),
                parameter_type: Some(Enum::from_variant(RenderMethodParameterType::Int)),
                int_parameter: 16_777_217,
                ..Default::default()
            }],
            ..super::super::fixtures::method(&[])
        };
        match resolve_one(&rm, &op).source {
            ParameterSource::Inline(ResolvedValue::Int(value)) => assert_eq!(value, 16_777_217),
            other => panic!("expected an inline int, got {other:?}"),
        }
    }
}
