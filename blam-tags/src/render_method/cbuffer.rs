//! Cache-build replay: synthesize the per-rmsh `constants[]` array
//! that the runtime's `c_render_method_data::build_postprocess` would
//! pack into `s_render_method_postprocess_definition.real_constants`.
//!
//! ## Background
//!
//! The runtime cbuffer (`cb13` in pixl shader DXBC) is sourced from
//! `postprocess.real_constants[N]` at draw time — see
//! `submit_static_ps_parameters @ 0x180685860`:
//!   ```c
//!   *(_OWORD *)&buf[reg] = postprocess.real_constants[routing.source_index];
//!   ```
//! `update_constants @ 0x180685300` then OVERLAYS animated values from
//! `postprocess.overlays[routing.overlay_index]` onto specific channels.
//!
//! In the **CACHE format** of the rmsh both `real_constants` and
//! `overlays` are populated by the offline cache-build pipeline. In the
//! **TAG format** (what we load from `.shader` files) those blocks are
//! empty — the values live in:
//!  - `rmsh.parameters[i].real_parameter` / `animated_parameters` — per-instance
//!  - rmop defaults — per-option
//!
//! The cache-builder reads those, packs one vec4 per
//! `rmt2.float_constants[i]` slot name, and writes them out. This module
//! does the same thing at material-load time so a forward renderer can
//! upload a faithful per-material cbuffer without needing a built cache.
//!
//! ## Output
//!
//! [`ResolvedCbuffer`] has one slot per `rmt2.float_constants[i]` name.
//! Each slot is a `vec4<f32>`; the channel layout follows the runtime's
//! per-animated-parameter-type mapping (see `update_constants`):
//!  - Type 0 (Value)         → `.x`
//!  - Type 1 (Color)         → `.xyz`
//!  - Type 2 (ScaleUniform)  → `.x` AND `.y`
//!  - Type 3 (ScaleX)        → `.x`
//!  - Type 4 (ScaleY)        → `.y`
//!  - Type 5 (TranslationX)  → `.z`
//!  - Type 6 (TranslationY)  → `.w`
//!
//! Bitmap-typed parameters (`*_map`) implicitly carry an xform; with no
//! animated entries they default to identity `(1, 1, 0, 0)`.

use crate::tag_function::TagFunction;

use super::types::{
    EntryPoint, RenderMethod, RenderMethodAnimatedParameterType, RenderMethodOptionParameter,
    RenderMethodParameter, RenderMethodParameterType, RenderMethodTemplate, TagBlockIndex,
};
use crate::math::ArgbColor;

// The rmsh's entry for a parameter matches on name and type both, as the
// texture bake does; a same-named parameter of another type is not it.
use super::bake::find_rmsh_override;

/// One cbuffer slot mirroring `rmt2.float_constants[i]`.
#[derive(Debug, Clone)]
pub struct CbufferSlot {
    /// `rmt2.float_constants[i]` — the parameter name (e.g. `base_map`,
    /// `diffuse_coefficient`).
    pub source_name: String,
    /// Whether this slot carries a texture xform (.xy = scale, .zw =
    /// translation). True for any slot whose name resolves to a Bitmap
    /// parameter in the rmsh/rmop chain. Drives WGSL field naming
    /// (`<source_name>_xform` vs just `<source_name>`).
    pub is_xform: bool,
    /// Byte offset within the cbuffer: `i * 16` from
    /// `resolve_pixel_user_cbuffer_at_time`, the routed register `* 16`
    /// from the routing packers.
    pub byte_offset: u32,
    /// Resolved value as 4 f32s.
    pub value: [f32; 4],
}

/// The rmt2-aligned cbuffer for one material: slot table + pre-packed
/// upload bytes. Each slot's bytes sit at its [`CbufferSlot::byte_offset`].
/// Only `resolve_pixel_user_cbuffer_at_time` lays slots out 1:1 with
/// registers; the routing packers push one slot per routing entry, in
/// routing order, so slots can skip, reorder or repeat registers.
#[derive(Debug, Clone, Default)]
pub struct ResolvedCbuffer {
    pub slots: Vec<CbufferSlot>,
    pub total_bytes: u32,
    pub bytes: Vec<u8>,
}

impl ResolvedCbuffer {
    pub fn find(&self, source_name: &str) -> Option<&CbufferSlot> {
        self.slots.iter().find(|s| s.source_name == source_name)
    }
}

/// Synthesize the `constants[]` array for a `(rmsh, rmt2, rmop_chain)`
/// triple — the cache-build replay described in the module docs.
///
/// Iterates `rmt2.float_constants[]` in slot order. For each name:
///   1. Look up the matching `op_param` in the rmop chain (Stage 1: rmop
///      default sets the slot value).
///   2. Look up the matching `rmsh.parameters[]` entry (Stage 2: rmsh
///      override conditionally edits the slot per parameter type).
///
/// This mirrors `c_render_method::compile_single_real_constant
/// @ 0x826E42E8` (Reach tag-debug) — the canonical cache-builder bake.
/// `rmop_params` is the flat rmop chain parameter list, equivalent to
/// `c_render_method_definition::build_parameter_list @ 0x826E31D8`.
///
/// Names the rmop chain does not declare fall back to the
/// extern/multiplier defaults (engine-bound at runtime), whatever the rmsh
/// holds for them: the rmsh only overrides a parameter the chain declares.
///
/// Animated parameters are evaluated at `eval_time = 0.0` — the static
/// load-time bake. Use [`rebuild_cbuffer_bytes_at_time`] to re-evaluate
/// at a per-frame `current_time` for animated rmsh tags.
pub fn resolve_pixel_user_cbuffer(
    rmsh: &RenderMethod,
    rmt2: &RenderMethodTemplate,
    rmop_params: &[RenderMethodOptionParameter],
) -> ResolvedCbuffer {
    let ctx = DefaultEvalContext { eval_time: 0.0 };
    resolve_pixel_user_cbuffer_at_time(rmsh, rmt2, rmop_params, &ctx)
}

/// Time-aware variant — evaluates animated functions at `eval_time`
/// instead of 0. Engine equivalent at runtime: `update_constants @
/// 0x180685300` overlays animated values from `postprocess.overlays[]`
/// per frame. The overlays are pre-baked at startup; we re-evaluate
/// on the fly (cheaper than materializing 256-step tables, and we can
/// use float time directly).
///
/// Engine layout vs ours: the engine writes per `routing_info[N]`
/// where `dest_register = (destination_index & 0xFF)` may reorder
/// `float_constants[i]` to non-sequential registers. We use a simpler
/// sequential `byte_offset = i * 16` layout because our generated
/// WGSL declares its struct fields in `float_constants` order — so
/// our cbuffer layout matches our WGSL field offsets, even though it
/// doesn't match the engine's offline-DXBC register allocation.
/// Result is identical, the route is just different.
pub fn resolve_pixel_user_cbuffer_at_time(
    rmsh: &RenderMethod,
    rmt2: &RenderMethodTemplate,
    rmop_params: &[RenderMethodOptionParameter],
    ctx: &dyn RenderMethodEvalContext,
) -> ResolvedCbuffer {
    let names = &rmt2.float_constants;
    let n = names.len() as u32;
    let total_bytes = (n * 16).max(16);
    let mut slots = Vec::with_capacity(names.len());
    let mut bytes = vec![0u8; total_bytes as usize];

    for (i, name) in names.iter().enumerate() {
        let op_param = rmop_params.iter().find(|p| p.parameter_name == *name);

        let (value, is_xform) = match op_param {
            Some(op) => compile_real_constant_at_time(op, find_rmsh_override(rmsh, op), ctx),
            None => (default_for_unknown(name), name_is_xform(name)),
        };

        let byte_offset = (i as u32) * 16;
        let off = byte_offset as usize;
        write_register(&mut bytes, off, value);

        slots.push(CbufferSlot {
            source_name: name.clone(),
            is_xform,
            byte_offset,
            value,
        });
    }

    ResolvedCbuffer { slots, total_bytes, bytes }
}

/// Just the bytes — useful when a renderer caches the slot table from
/// a static `resolve_pixel_user_cbuffer` and only needs the per-frame
/// upload buffer. Walks the same path as `resolve_pixel_user_cbuffer_at_time`.
pub fn rebuild_cbuffer_bytes_at_time(
    rmsh: &RenderMethod,
    rmt2: &RenderMethodTemplate,
    rmop_params: &[RenderMethodOptionParameter],
    ctx: &dyn RenderMethodEvalContext,
) -> Vec<u8> {
    resolve_pixel_user_cbuffer_at_time(rmsh, rmt2, rmop_params, ctx).bytes
}

/// Time-aware re-resolve that handles both load-time paths:
/// - `Some(rmt2)` → walks `rmt2.float_constants[i]` order (the engine's
///   cache-built path, same as `resolve_pixel_user_cbuffer_at_time`).
/// - `None` → walks `rmop_params[i]` order (author-format tags with
///   empty `rmsh.postprocess_definition` — e.g. vahalla_waterfall).
///
/// Caller must use the SAME path here that was used at load time so
/// the produced bytes match the layout that `CbufferLayout` was built
/// against: pass the same `rmt2` (or `None`) the load-time build used.
pub fn rebuild_cbuffer_bytes_with_optional_rmt2(
    rmsh: &RenderMethod,
    rmt2: Option<&RenderMethodTemplate>,
    rmop_params: &[RenderMethodOptionParameter],
    ctx: &dyn RenderMethodEvalContext,
) -> Vec<u8> {
    match rmt2 {
        Some(rmt2) => resolve_pixel_user_cbuffer_at_time(rmsh, rmt2, rmop_params, ctx).bytes,
        None => {
            // The rmop fallback for a tag with no baked template: walks
            // rmop_params source order, evaluating each animated function
            // via the supplied context.
            // At least one register, as the other builders: wgpu refuses a
            // uniform buffer under 16 bytes.
            let mut bytes = vec![0u8; (rmop_params.len() * 16).max(16)];
            for (i, op) in rmop_params.iter().enumerate() {
                let (value, _is_xform) = compile_real_constant_at_time(op, find_rmsh_override(rmsh, op), ctx);
                let off = i * 16;
                write_register(&mut bytes, off, value);
            }
            bytes
        }
    }
}

/// Canonical per-slot merge — mirror of
/// `c_render_method::compile_single_real_constant @ 0x826E42E8` from
/// Reach tag-debug XEX. Reproduces the cache-builder's two-stage bake.
/// Animated functions evaluate at `(input, range) = (0, 0)` — what the
/// engine does at load time for the static cache. Use
/// [`compile_real_constant_at_time`] for the per-frame runtime overlay.
pub fn compile_real_constant(
    op_param: &RenderMethodOptionParameter,
    rmsh_param: Option<&RenderMethodParameter>,
) -> ([f32; 4], bool) {
    let ctx = DefaultEvalContext { eval_time: 0.0 };
    compile_real_constant_at_time(op_param, rmsh_param, &ctx)
}

/// Time-aware variant — animated functions evaluate at `ctx`'s time
/// instead of 0. How each function's input is formed (time over its
/// period, wrapped for every type but Periodic; `unique_id`; scenario
/// interpolators; named inputs) is documented in `eval_value_at`.
pub fn compile_real_constant_at_time(
    op_param: &RenderMethodOptionParameter,
    rmsh_param: Option<&RenderMethodParameter>,
    ctx: &dyn RenderMethodEvalContext,
) -> ([f32; 4], bool) {
    use RenderMethodAnimatedParameterType as A;
    use RenderMethodParameterType as P;

    let pt = op_param.parameter_type.map(|e| e.get());
    let is_xform = matches!(pt, Some(P::Bitmap));

    // ---- Stage 1: rmop default ----
    let mut slot: [f32; 4] = match pt {
        Some(P::Bitmap) => {
            // Bitmap xform Stage 1 default is identity scale + zero
            // translation. The rmop's `default_bitmap_scale` field is
            // NOT applied here despite the name — confirmed by shrine
            // sky shaders (e.g. shrine_clouds_sandstorm), where the
            // rmop authors default_bitmap_scale=16 for `detail_map_overlay`
            // but the runtime samples without tiling. The engine path
            // that uses `default_bitmap_scale` is in
            // `c_render_method_query::get_parameter` (stripped in MCC,
            // intact in Reach XEX) and only applies when the rmsh has
            // NO parameter entry at all — i.e., the editor-preview
            // path, not the rendered cbuffer fill which we're walking
            // here. The rmsh animated_parameters (Stage 2 below) carry
            // the artist's intended scale/translation when they author
            // a parameter entry at all.
            [1.0, 1.0, 0.0, 0.0]
        }
        Some(P::Color) => {
            let mut c = argb_u32_to_rgba(op_param.default_color);
            c[3] = 1.0; // type Color forces alpha=1
            c
        }
        Some(P::ArgbColor) => argb_u32_to_rgba(op_param.default_color),
        Some(P::Real) => [op_param.default_real_value; 4],
        Some(P::Int | P::Bool) => [op_param.default_int_bool_value as f32; 4],
        None => [0.0; 4],
    };

    // ---- Stage 2: rmsh override ----
    let Some(rm) = rmsh_param else { return (slot, is_xform) };

    match pt {
        Some(P::Bitmap) => {
            // Per-channel write based on each animated_parameter's type.
            for anim in &rm.animated_parameters {
                let v = anim.function.as_ref()
                    .map(|f| eval_value_at(f, anim.time_period_in_seconds, &anim.input_name, &anim.range_name, ctx))
                    .unwrap_or(0.0);
                match anim.parameter_type.map(|e| e.get()) {
                    Some(A::ScaleUniform) => { slot[0] = v; slot[1] = v; }
                    Some(A::ScaleX) => slot[0] = v,
                    Some(A::ScaleY) => slot[1] = v,
                    Some(A::TranslationX) => slot[2] = v,
                    Some(A::TranslationY) => slot[3] = v,
                    _ => {}
                }
            }
        }
        Some(P::Real) => {
            // Engine: starts with rmsh.m_real_parameter (even if 0),
            // then animated_parameters[Value] overrides via broadcast.
            slot = [rm.real_parameter; 4];
            for anim in &rm.animated_parameters {
                if matches!(anim.parameter_type.map(|e| e.get()), Some(A::Value)) {
                    let v = anim.function.as_ref()
                        .map(|f| eval_value_at(f, anim.time_period_in_seconds, &anim.input_name, &anim.range_name, ctx))
                        .unwrap_or(0.0);
                    slot = [v; 4];
                }
            }
        }
        Some(P::Int | P::Bool) => {
            slot = [rm.int_parameter as f32; 4];
        }
        Some(P::Color | P::ArgbColor) => {
            // Color: animated[Color] writes RGB, animated[Alpha] writes .w.
            // No animated entries → rmop default survives Stage 1.
            for anim in &rm.animated_parameters {
                match anim.parameter_type.map(|e| e.get()) {
                    Some(A::Color) => {
                        // Time-evaluate the color animation (NOT the static first
                        // color — that froze pulsing channels at their t=0 stop,
                        // e.g. the storm cloud's `channel_a/b/c` staying black).
                        if let Some(c) = anim.function.as_ref().and_then(|f| {
                            eval_color_at(
                                f,
                                anim.time_period_in_seconds,
                                &anim.input_name,
                                &anim.range_name,
                                ctx,
                            )
                        }) {
                            slot[0] = c[0]; slot[1] = c[1]; slot[2] = c[2];
                            // alpha kept from Stage 1 / earlier anim
                        }
                    }
                    Some(A::Alpha) => {
                        let v = anim.function.as_ref()
                            .map(|f| eval_value_at(f, anim.time_period_in_seconds, &anim.input_name, &anim.range_name, ctx))
                            .unwrap_or(0.0);
                        slot[3] = v;
                    }
                    _ => {}
                }
            }
        }
        None => {}
    }

    (slot, is_xform)
}

fn argb_u32_to_rgba(c: ArgbColor) -> [f32; 4] {
    let v = c.0;
    let a = ((v >> 24) & 0xff) as f32 / 255.0;
    let r = ((v >> 16) & 0xff) as f32 / 255.0;
    let g = ((v >> 8) & 0xff) as f32 / 255.0;
    let b = (v & 0xff) as f32 / 255.0;
    [r, g, b, a]
}

/// Names ending in `_map` are bitmap xforms by convention — give them
/// identity (1,1,0,0) when the rmsh has no matching parameter (engine
/// extern path, fills the value at draw time).
fn name_is_xform(name: &str) -> bool {
    name.ends_with("_map")
}

fn default_for_unknown(name: &str) -> [f32; 4] {
    if name_is_xform(name) {
        [1.0, 1.0, 0.0, 0.0]
    } else if name_is_multiplier(name) {
        // Tints, coefficients, contributions etc. default to 1.0 so
        // they're a no-op when the rmsh doesn't override them. With
        // a 0.0 default they'd zero out the term they multiply.
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [0.0; 4]
    }
}

fn name_is_multiplier(name: &str) -> bool {
    name == "global_albedo_tint"
        || name.starts_with("diffuse_coefficient")
        || name.starts_with("analytical_specular_contribution")
        || name.starts_with("area_specular_contribution")
        || name.starts_with("environment_specular_contribution")
        || name.starts_with("environment_map_specular_contribution")
}

/// Per-call evaluation context for animated render-method curves.
///
/// Engine analog: `c_render_method_data::m_context_interface` (a
/// function pointer set per object-render-context that resolves a
/// string_id input name to a runtime float). Implementations route to
/// the engine's `object_get_function_value` chain.
///
/// **blam-tags responsibility:** time-based inputs (`""` and `"time"`)
/// are handled INTERNALLY by `eval_value_at` using
/// `RenderMethodEvalContext::eval_time` — these only need the current
/// game time, no game state. blam-tags is intentionally state-agnostic.
///
/// **Caller (e.g. protomorph) responsibility:** `resolve_named` is
/// called for any non-time input. The caller routes it to its
/// `object_get_function_value` implementation. Returning 0.0 for
/// inputs that can't be resolved is engine-faithful — mirrors
/// `object_compute_function_value`'s LABEL_82 path which logs a
/// `c_event` and writes `value=0.0, active=false`.
pub trait RenderMethodEvalContext {
    /// Current game time in seconds, threaded into time-based inputs.
    /// Engine source: `game_time_get_safe_in_seconds()` per
    /// `evaluate_function @ 0x1806864D0`.
    fn eval_time(&self) -> f32;

    /// Resolve a named animation input (e.g. `"battery_empty"`) to
    /// its runtime value. Return 0.0 when no resolver is wired or
    /// when the engine's LABEL_82 fallback would apply (the same path
    /// the engine logs `objects:function: object %s failed to find
    /// function '%s'` and returns 0).
    fn resolve_named(&self, input_name: &str) -> f32;

    /// Engine `unique_id` input (`e_string_id_global` 692): a per-instance
    /// value added to game_time before the period divide, so repeated
    /// instances of an animated material don't pulse in lockstep
    /// (`evaluate_function @0x1806864d0`: `(game_time + m_context) / period`).
    /// Default 0 (no stagger). Used by e.g. pulsing light-strip shaders.
    fn unique_id(&self) -> f32 { 0.0 }

    /// Engine `scenario_interpolator1..4` inputs (`e_string_id_global`
    /// 693-696): the value of scenario interpolator `index` (0-3), used as the
    /// curve INPUT. The engine reads the live value when a script drives it,
    /// else the start value; with no script runtime we default to 0. (No
    /// shipped tag binds a material param to these — verified across the tag
    /// set — so this stays a 0 default unless a scnr-interpolator source is
    /// later wired.)
    fn scenario_interpolator(&self, _index: u8) -> f32 { 0.0 }
}

/// Default evaluation context — time-based only. Used when no caller-
/// supplied context is available (load-time bake, blam-tag-shell
/// `inspect`, tests). Named inputs return 0 — matches the engine's
/// "no object" / LABEL_82 fallback semantics.
pub struct DefaultEvalContext {
    pub eval_time: f32,
}

impl RenderMethodEvalContext for DefaultEvalContext {
    fn eval_time(&self) -> f32 { self.eval_time }
    fn resolve_named(&self, _input_name: &str) -> f32 { 0.0 }
}

/// The time period an animated parameter runs with: the bake
/// (`sub_140C4F690`) stores a period of about zero as 1, and the runtime
/// divides by what was stored, sign and all, so the per-frame path does the
/// same rather than dividing by a tiny period or ignoring a negative one.
pub(crate) fn baked_time_period(period: f32) -> f32 {
    if period.abs() < 0.0001 { 1.0 } else { period }
}

/// Time-aware scalar eval of one animated parameter's function: the
/// input comes from the time base, `unique_id`, a scenario interpolator
/// or a named context value, by the rules spelled out in the body.
fn eval_value_at(
    f: &TagFunction,
    time_period: f32,
    input_name: &str,
    range_name: &str,
    ctx: &dyn RenderMethodEvalContext,
) -> f32 {
    use crate::tag_function::FunctionType;
    // Mirror engine `evaluate_function @0x1806864d0` exactly:
    //   - NAMED input: `input = context(input_name)`,
    //     `range = context(range_name)` — passed straight to
    //     `evaluate_legacy`, NO time-wrap.
    //   - TIME input (empty / "time"): `input = game_time / time_period`,
    //     then `if (function_type != Periodic) input = fmod(input, 1.0)`.
    //     Periodic (type 3) functions get the UNWRAPPED, continuously-
    //     growing phase so their LUT advances smoothly; wrapping them (the
    //     old `resolve_one_input` did this for every type) resets the phase
    //     every period and produces the odd flicker. `range` stays 0 here
    //     (engine `v6` is never set on the time path).
    let (input, range) = match input_name {
        "" | "time" => {
            let raw = ctx.eval_time() / baked_time_period(time_period);
            let input = if f.function_type() == FunctionType::Periodic {
                raw
            } else {
                raw % 1.0
            };
            (input, 0.0)
        }
        // Engine `unique_id` (string-id 692): time base + a per-instance offset,
        // then the same Periodic-vs-other fmod rule — staggers animation phase.
        "unique_id" => {
            let base = ctx.eval_time() + ctx.unique_id();
            let raw = base / baked_time_period(time_period);
            let input = if f.function_type() == FunctionType::Periodic {
                raw
            } else {
                raw % 1.0
            };
            (input, 0.0)
        }
        // Engine scenario_interpolator1..4 (string-ids 693-696): the interpolator
        // value IS the curve input (named-input path → no time-wrap; range = 0,
        // engine `v6` unset here).
        "scenario_interpolator1" => (ctx.scenario_interpolator(0), 0.0),
        "scenario_interpolator2" => (ctx.scenario_interpolator(1), 0.0),
        "scenario_interpolator3" => (ctx.scenario_interpolator(2), 0.0),
        "scenario_interpolator4" => (ctx.scenario_interpolator(3), 0.0),
        other => {
            let range = match range_name {
                "" | "time" => 0.0,
                r => ctx.resolve_named(r),
            };
            (ctx.resolve_named(other), range)
        }
    };
    f.evaluate(input, range)
}

/// Color variant of [`eval_value_at`] — time-evaluates an animated color
/// function (engine `evaluate_function` → `c_function_definition::
/// evaluate_color`). Same input resolution as the scalar path (periodic =
/// unwrapped continuous phase, else `fmod(t, 1)`); returns the interpolated
/// RGB. A Scalar graph has no color stops and gives gray `(n, n, n)`, as the
/// engine's `update_constants` (Ares render_method_submit.cpp:860-880,
/// `0x180685300`) always calls `map_to_color_range_legacy` with no
/// scalar-graph guard. Always `Some` (the `Option` keeps the caller's shape).
/// The engine quantizes that gray to 8 bits (`pixel32`); the shared
/// [`TagFunction::evaluate_color`] does not yet, so `n` is unquantized here.
fn eval_color_at(
    f: &TagFunction,
    time_period: f32,
    input_name: &str,
    range_name: &str,
    ctx: &dyn RenderMethodEvalContext,
) -> Option<[f32; 3]> {
    use crate::tag_function::FunctionType;
    let (input, range) = match input_name {
        "" | "time" => {
            let raw = ctx.eval_time() / baked_time_period(time_period);
            let input = if f.function_type() == FunctionType::Periodic {
                raw
            } else {
                raw % 1.0
            };
            (input, 0.0)
        }
        // Engine `unique_id` (string-id 692): time base + a per-instance offset,
        // then the same Periodic-vs-other fmod rule — staggers animation phase.
        "unique_id" => {
            let base = ctx.eval_time() + ctx.unique_id();
            let raw = base / baked_time_period(time_period);
            let input = if f.function_type() == FunctionType::Periodic {
                raw
            } else {
                raw % 1.0
            };
            (input, 0.0)
        }
        // Engine scenario_interpolator1..4 (string-ids 693-696): the interpolator
        // value IS the curve input (named-input path → no time-wrap; range = 0,
        // engine `v6` unset here).
        "scenario_interpolator1" => (ctx.scenario_interpolator(0), 0.0),
        "scenario_interpolator2" => (ctx.scenario_interpolator(1), 0.0),
        "scenario_interpolator3" => (ctx.scenario_interpolator(2), 0.0),
        "scenario_interpolator4" => (ctx.scenario_interpolator(3), 0.0),
        other => {
            let range = match range_name {
                "" | "time" => 0.0,
                r => ctx.resolve_named(r),
            };
            (ctx.resolve_named(other), range)
        }
    };
    let c = f.evaluate_color(input, range);
    Some([c.red, c.green, c.blue])
}

// =============================================================================
// Cbuffer animation detection (P6.2)
// =============================================================================

/// Returns `true` if any of the rmsh's `animated_parameters` carries a
/// non-constant TagFunction — i.e., the cbuffer has a slot whose value
/// changes over the input domain.
///
/// Engine equivalent: `c_render_method::has_animated_parameters` (not
/// directly named in dllcache; engine drives per-frame
/// `update_constants @ 0x180685300` calls only for materials that
/// declared `m_overlays` non-empty). The engine walks the overlays at
/// tag-build time, dropping constant entries — so a non-empty
/// `animated_parameters` with at least one non-constant function is the
/// authoritative "this material animates" signal.
///
/// Previously this used an empirical `t=0` vs `t=1` byte comparison,
/// which silently false-negatived periodic TagFunctions where both
/// endpoints happen to evaluate equal (e.g. `sin(2πt)` at integer t).
/// The structural check below catches those.
///
/// Only `rmsh.animated_parameters` is consulted. If a future audit shows
/// the engine also pulls overlays from rmt2-side state, the template
/// becomes an input here.
///
/// O(N) in animated_parameters count (small — typically 0..10); meant to
/// be called once at material load and cached by the caller.
pub fn is_cbuffer_animated(rmsh: &RenderMethod) -> bool {
    rmsh.parameters.iter().any(|p| {
        p.animated_parameters.iter().any(|anim| match &anim.function {
            Some(f) => !f.is_constant(),
            None => false,
        })
    })
}

// =============================================================================
// Engine-faithful cb13 packer (P6.1)
//
// Mirrors `submit_static_ps_parameters @ 0x180685860` (dllcache,
// audit-verified 2026-05-13). Differs from
// `resolve_pixel_user_cbuffer_at_time` in two ways:
//   1. Bytes are keyed by `destination_index & 0xFF` (the
//      offline-DXBC-allocated register), NOT by source-index order.
//   2. Buffer size comes from `pass.pixel_parameters_size * 16`
//      (the engine's total cb13 size, not the source-name count).
//
// Engine cbuffer pool slots:
//   0x6E (110) = _ParametersVS  (cb13 vertex)
//   0x6F (111) = _ParametersPS  (cb13 pixel)
//
// Both ports below assert `(destination_index >> 8) == expected_pool_slot`
// to catch schema-version drift and corrupted routing tables.
// =============================================================================

const PARAMETERS_PS_POOL: u8 = 0x6F;
const PARAMETERS_VS_POOL: u8 = 0x6E;

/// Engine-faithful pixel cb13 packer. Walks the entry-point's pass's
/// `pixel_real_constants` routing range and lays out each source value
/// at the byte offset its `destination_index` decodes to.
///
/// Returns `None` if the rmt2 doesn't support the requested entry point
/// (the engine path equivalent is a no-op submit).
pub fn pack_pixel_cbuffer_at_time(
    rmsh: &RenderMethod,
    rmt2: &RenderMethodTemplate,
    rmop_params: &[RenderMethodOptionParameter],
    entry_point: EntryPoint,
    ctx: &dyn RenderMethodEvalContext,
) -> Option<ResolvedCbuffer> {
    pack_cbuffer_at_time(
        rmsh,
        rmt2,
        rmop_params,
        entry_point,
        ctx,
        Stage::Pixel,
    )
}

/// Engine-faithful vertex cb13 packer. Same shape as
/// [`pack_pixel_cbuffer_at_time`] but routes the
/// `vertex_real_constants` slot and asserts cbuffer pool 0x6E
/// (_ParametersVS).
pub fn pack_vertex_cbuffer_at_time(
    rmsh: &RenderMethod,
    rmt2: &RenderMethodTemplate,
    rmop_params: &[RenderMethodOptionParameter],
    entry_point: EntryPoint,
    ctx: &dyn RenderMethodEvalContext,
) -> Option<ResolvedCbuffer> {
    pack_cbuffer_at_time(
        rmsh,
        rmt2,
        rmop_params,
        entry_point,
        ctx,
        Stage::Vertex,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Pixel,
    Vertex,
}

fn pack_cbuffer_at_time(
    rmsh: &RenderMethod,
    rmt2: &RenderMethodTemplate,
    rmop_params: &[RenderMethodOptionParameter],
    entry_point: EntryPoint,
    ctx: &dyn RenderMethodEvalContext,
    stage: Stage,
) -> Option<ResolvedCbuffer> {
    // Look up the entry_point → pass mapping. `entry_points[ep]` is a
    // TagBlockIndex; `.start()` is the pass index. `.count() == 0` means
    // the entry point isn't supported by this rmt2.
    let entry_block = rmt2.entry_points.get(entry_point as usize)?;
    if entry_block.count() == 0 {
        return None;
    }
    let pass = rmt2.passes.get(entry_block.start() as usize)?;

    let (routing_block, parameters_size, expected_pool): (TagBlockIndex, u16, u8) = match stage {
        Stage::Pixel => (
            pass.pixel_real_constants,
            pass.pixel_parameters_size,
            PARAMETERS_PS_POOL,
        ),
        Stage::Vertex => (
            pass.vertex_real_constants,
            pass.vertex_parameters_size,
            PARAMETERS_VS_POOL,
        ),
    };

    let routing_range = routing_block.range();
    let routing_entries = rmt2
        .routing_info
        .get(routing_range)
        .unwrap_or(&[]);

    // Halo 4 and H2A passes have no parameters-size fields (they read as 0),
    // so there the buffer is sized to the highest register this pool routes
    // rather than cutting every entry past register 0.
    let parameters_size = if parameters_size == 0 {
        routing_entries
            .iter()
            .filter(|e| (e.destination_index >> 8) as u8 == expected_pool)
            .map(|e| (e.destination_index & 0xFF) + 1)
            .max()
            .unwrap_or(0)
    } else {
        parameters_size
    };

    // wgpu requires uniform buffers ≥ 16 bytes — clamp empty cbuffers.
    let total_bytes = (u32::from(parameters_size) * 16).max(16);
    let mut bytes = vec![0u8; total_bytes as usize];
    let mut slots = Vec::new();

    for entry in routing_entries {
        // The high byte names the constant pool the entry writes; one aimed
        // at another pool (schema drift or damaged routing in the tag) has
        // no slot in this cbuffer, so it is skipped rather than asserted on.
        let dest_high = (entry.destination_index >> 8) as u8;
        if dest_high != expected_pool {
            continue;
        }

        let entry_idx = (entry.destination_index & 0xFF) as u32;
        let byte_offset = entry_idx * 16;
        if byte_offset as usize + 16 > bytes.len() {
            // Routing entry exceeds the declared parameters_size — this
            // is malformed cache data; skip silently rather than
            // out-of-bounds write. Engine would assert here.
            continue;
        }

        let source_index = entry.source_index as usize;
        let name = match rmt2.float_constants.get(source_index) {
            Some(n) => n.clone(),
            None => continue,
        };
        let op_param = rmop_params.iter().find(|p| p.parameter_name == name);

        let (value, is_xform) = match op_param {
            Some(op) => compile_real_constant_at_time(op, find_rmsh_override(rmsh, op), ctx),
            None => (default_for_unknown(&name), name_is_xform(&name)),
        };

        let off = byte_offset as usize;
        write_register(&mut bytes, off, value);

        slots.push(CbufferSlot {
            source_name: name,
            is_xform,
            byte_offset,
            value,
        });
    }

    Some(ResolvedCbuffer {
        slots,
        total_bytes,
        bytes,
    })
}


/// Write one 16-byte register of four little-endian floats at `offset`; a
/// register past the end of `bytes` is left unwritten.
fn write_register(bytes: &mut [u8], offset: usize, value: [f32; 4]) {
    let Some(register) = offset.checked_add(16).and_then(|end| bytes.get_mut(offset..end)) else {
        return;
    };
    for (lane, v) in register.as_chunks_mut::<4>().0.iter_mut().zip(value) {
        *lane = v.to_le_bytes();
    }
}

#[cfg(test)]
mod input_tests {
    use super::*;
    use crate::tag_function::TagFunction;

    struct Ctx {
        t: f32,
        uid: f32,
        interp: [f32; 4],
    }
    impl RenderMethodEvalContext for Ctx {
        fn eval_time(&self) -> f32 { self.t }
        fn resolve_named(&self, _: &str) -> f32 { 0.0 }
        fn unique_id(&self) -> f32 { self.uid }
        fn scenario_interpolator(&self, i: u8) -> f32 { self.interp[i as usize] }
    }

    /// A color constant's slots are R, G, B, A: what `ResolvedValue::Color`
    /// carries and what a consumer has to destructure.
    #[test]
    fn a_color_constant_is_red_green_blue_alpha() {
        let [red, green, blue, alpha] = argb_u32_to_rgba(ArgbColor(0x80FF_4000));
        assert_eq!((red, blue), (1.0, 0.0));
        assert_eq!(green, 0x40 as f32 / 255.0);
        assert_eq!(alpha, 0x80 as f32 / 255.0);
    }

    /// Linear slope=1 offset=0, clamp_range [0,1] (no CLAMPED flag) → an
    /// identity map, so `evaluate(input) == input`.
    fn linear_identity() -> TagFunction {
        let mut blob = vec![0u8; 32];
        blob[0] = 4; // FunctionType::Linear
        blob[8..12].copy_from_slice(&1.0f32.to_le_bytes()); // clamp_max = 1
        blob[28..32].copy_from_slice(&8i32.to_le_bytes()); // compact_size = 8
        blob.extend_from_slice(&1.0f32.to_le_bytes()); // slope
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // offset
        TagFunction::parse(&blob).unwrap()
    }

    #[test]
    fn unique_id_offsets_time() {
        // #7: input "unique_id" → (eval_time + unique_id) / period.
        let f = linear_identity();
        let c0 = Ctx { t: 0.0, uid: 0.0, interp: [0.0; 4] };
        assert!(eval_value_at(&f, 1.0, "unique_id", "", &c0).abs() < 1e-5);
        let c1 = Ctx { t: 0.0, uid: 0.5, interp: [0.0; 4] };
        assert!((eval_value_at(&f, 1.0, "unique_id", "", &c1) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn a_near_zero_period_runs_at_one_second_as_the_bake_stores_it() {
        let f = linear_identity();
        let c = Ctx { t: 0.5, uid: 0.0, interp: [0.0; 4] };
        assert!((eval_value_at(&f, 1e-5, "", "", &c) - 0.5).abs() < 1e-5);
        assert!((eval_value_at(&f, 0.0, "time", "", &c) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn scenario_interpolator_is_the_input() {
        // #8: input "scenario_interpolatorN" → interpolator value used as the
        // curve input directly (no time-wrap).
        let f = linear_identity();
        let c = Ctx { t: 9.0, uid: 0.0, interp: [0.1, 0.3, 0.0, 0.0] };
        assert!((eval_value_at(&f, 1.0, "scenario_interpolator2", "", &c) - 0.3).abs() < 1e-5);
    }

    /// E08-a-S7-01: a Color animation with a Scalar graph writes gray, as the
    /// engine's `map_to_color_range_legacy` does; it is not ignored.
    #[test]
    fn a_scalar_graph_color_animation_writes_gray() {
        let f = linear_identity();
        assert_eq!(f.color_graph_type(), crate::tag_function::ColorGraphType::Scalar);
        let c = Ctx { t: 0.5, uid: 0.0, interp: [0.0; 4] };
        let rgb = eval_color_at(&f, 1.0, "", "", &c).expect("a scalar graph still writes a color");
        for channel in rgb {
            assert!((channel - 0.5).abs() < 1e-5, "{rgb:?}");
        }
    }
}
