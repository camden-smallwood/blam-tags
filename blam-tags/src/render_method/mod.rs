//! Halo render_method runtime types.
//!
//! Mirrors Bungie's runtime C++ from Ares (`source/render_methods/
//! render_method_definitions.h`) — verbatim type and field names so
//! that decompile / TagTool / Ares cross-references stay legible.
//!
//! The four tag groups in this universe and their runtime classes:
//!
//! ```text
//! rm**  (rmsh, rmtr, rmw, rmfl, rmd, rmhg, rmsk, rmct, rmcs, rmp,
//!        rmb, rmco, rmlv) ─► c_render_method
//!                              ├─ definition: c_render_method_definition  (rmdf)
//!                              │   └─ categories[].options[]: c_render_method_option  (rmop)
//!                              ├─ parameters[]: s_render_method_parameter  (per-instance, animated)
//!                              └─ postprocess_definition: s_render_method_postprocess_definition
//!                                  └─ template: c_render_method_template  (rmt2)
//! ```
//!
//! ## Parameter resolution paths
//!
//! Two paths feed values into the GPU constant buffer at slot 13:
//!
//! 1. **Per-instance, possibly animated.** [`RenderMethod::parameters`]
//!    holds `s_render_method_parameter` entries that the runtime
//!    re-evaluates each frame via [`crate::TagFunction`].
//! 2. **Pre-baked postprocess.** [`RenderMethodPostprocessDefinition`]
//!    holds the routed cbuffer layout and, when parameters are animated,
//!    the overlays with their `s_render_method_routing_info` table, passes
//!    and entry points (`bake` fills those only for animated overlays).
//!    It is used whether or not parameters animate.
//!
//! The walker (in a sibling module) gives a flat per-parameter name→value
//! list; routing into per-pass constants is `cbuffer`'s and `bake`'s.
//!
//! ## Finishing a shader
//!
//! The steps a loaded shader goes through before it draws stand here as
//! functions: [`RenderMethod::version_update`],
//! [`RenderMethod::water_version_update`],
//! [`RenderMethod::terrain_version_update`],
//! [`RenderMethod::apply_reference_shader`], [`RenderMethod::specular_step`],
//! then [`OptionChain`] with [`RenderMethod::resolve_parameter`]. Their order
//! matters, so one place runs them, blam-sim's `FinishedRenderMethod`; a
//! reader that wants a shader as the game draws it asks for that form.
//!
//! ## Naming
//!
//! Bungie C++ types drop their `c_` / `s_` / `e_` prefix and member `m_`
//! prefix on the way to Rust. Field names use Bungie's snake_case form
//! (which matches the IDA decompile), even where the on-disk schema
//! uses spaces and informal aliases ("postprocess" → `postprocess_definition`,
//! "shader flags*" → `flags`, etc.).

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

mod bake;
mod cbuffer;
pub(crate) use cbuffer::baked_time_period;
mod choices;
pub mod definition_gen3;
pub mod dialect;
pub mod editing;
pub mod editing_halo2;
#[cfg(test)]
mod fixtures;
mod reference;
pub use reference::LockedPart;
mod types;
mod version_update;
mod walker;

pub use bake::{
    resolve_blend_mode, resolve_reach_blend_mode, BakeError, OptionChain, BLEND_MODES,
    DEFAULT_BITMAP, REACH_BLEND_MODES,
};
pub use choices::{RenderMethodCategoryChoice, RenderMethodChoices};
pub use cbuffer::{
    compile_real_constant, compile_real_constant_at_time, rebuild_cbuffer_bytes_at_time,
    resolve_pixel_user_cbuffer, resolve_pixel_user_cbuffer_at_time, CbufferSlot,
    DefaultEvalContext, RenderMethodEvalContext, ResolvedCbuffer,
};
pub use dialect::Gen3Dialect;
pub use types::*;
pub use version_update::{SHADER_VERSION, color_by_angle, specular_power};

/// `bitmap_flags` bits of a render-method bitmap parameter: each says the
/// shader sets that sampler field itself rather than taking it from the
/// option default or the reference.
///
/// Bit `0x20` is one bit whose gated slot is named per game: Halo 3 calls the
/// slot "bitmap comparison function" (Ares `s_render_method_parameter` calls it
/// `m_anisotropy_amount`, render_method_definitions.h:254-262); ODST, Reach,
/// Halo 4 and Halo 2 Anniversary call it "bitmap sharpen mode". The bits are
/// the same in every game; Halo 4's material adds three more
/// (`crate::material::bitmap_flags`).
pub mod bitmap_flags {
    pub const FILTER: i16 = 0x01;
    pub const ADDRESS: i16 = 0x02;
    pub const ADDRESS_X: i16 = 0x04;
    pub const ADDRESS_Y: i16 = 0x08;
    pub const EXTERN: i16 = 0x10;
    pub const COMPARISON_OR_SHARPEN: i16 = 0x20;
}
pub use walker::{BitmapBinding, ParameterSource, ResolvedParameter, ResolvedRenderMethod, ResolvedValue};

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "render_method", 6);
    }
}
