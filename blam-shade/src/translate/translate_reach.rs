//! Reach's explicit shaders as text (no Ares file: the files, entries and vertex types of the explicit shaders a
//! Reach level and object draw, `shaders\\explicit\\`, `shaders\\shadows\\`, `shaders\\water\\`,
//! `shaders\\decorators\\`), and their translation and link through the gen3 translator. Binding a linked pass to
//! a vertex layout and keeping it is blam-render's (`rasterizer::rasterizer_shader_definitions_reach`).

use crate::hlsl::emit::{Backend, LinkedPass, Stage, TranslateOptions, link};
use crate::shader_compiler::shader_define_gen3::base_defines;
use crate::shader_compiler::shader_include_gen3::Gen3Sources;

/// The structure entries a Reach level's parts select, in the rmdf's names
/// (1-reach-level.md section 2.4; digest section 4). A definition without one
/// is skipped.
pub const LEVEL_ENTRIES: [&str; 11] = [
    "albedo",
    "static_per_pixel",
    "static_per_vertex",
    "static_sh",
    "static_per_vertex_color",
    "static_prt_ambient",
    "single_pass_per_pixel",
    "single_pass_per_vertex",
    "single_pass_single_probe",
    "single_pass_single_probe_ambient",
    "shadow_generate",
];

/// `shadow_apply`'s variants, by quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReachShadowQuality {
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    Point,
    #[allow(dead_code)]
    Bilinear,
    #[allow(dead_code)]
    Faster,
    #[allow(dead_code)]
    Fancy,
    /// MCC's `high_quality_shadows`.
    #[allow(dead_code)]
    Hq,
}

/// An explicit shader a Reach level draws, with the entry its source
/// renames (`screen_atm_fog`'s `#define screen_atm_fog_with_lights_vs static_sh_vs` ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReachExplicit {
    /// Explicit 128. `albedo` builds the 256² fog table, `default` the strip,
    /// `static_sh` with lights, `static_per_vertex` with desaturation,
    /// `static_per_pixel` both (1-reach-level.md section 5.3).
    ScreenAtmFog(&'static str),
    /// Explicit 144: the shadow mask onto the single-pass output (stage 8).
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    ShadowSinglePassApply,
    #[allow(dead_code)]
    ShadowApply(ReachShadowQuality),
    /// Explicit 56; `default` or `albedo`.
    #[allow(dead_code)]
    PatchyFog(&'static str),
    /// Explicit 142; `default` (the volume) or `albedo` (full screen).
    PlanarFog(&'static str),
    /// Explicit 117: `default` the polygon, `albedo` the atlas card.
    InstanceImposter(&'static str),
    /// A decorator set's shader, `shaders\decorators\<file>` (the
    /// `render shader` option's, `get_decorator_explicit_shader`).
    Decorator(&'static str),
    /// Explicit 58, `shaders\water\water_ripple`, by entry: `shadow_apply`
    /// the underwater fog (`#define underwater_vs shadow_apply_vs`), `albedo`
    /// the ripple apply (`ripple_apply`'s entry 1), `dynamic_light` the
    /// ripple slope (`ripple_slope`'s entry 9), whose vertex function Reach
    /// renames `default_dynamic_light_vs` ([`Self::vertex_function`]).
    WaterRipple(&'static str),
    /// `rasterizer_globals`' explicit shader 61, `explicit\shield_impact`
    /// (`false`), or 119, `explicit\shield_impact_procedural_uv` (`true`):
    /// `default`, on the skinned vertex (`//@generate skinned`), as the GL
    /// preview's `read_reach_shield` translates them
    /// (`Gen3Sources::explicit_pass`). Its vertex stage samples the noise
    /// maps by the pixel stage's names, where the game binds the
    /// oscillation textures to the vertex samplers (`shield_pass`'s
    /// `PLASMA` → `OSCILLATION`): the vertex compile renames them
    /// ([`SHIELD_OSCILLATION`]), so the linked pass binds each apart.
    ShieldImpact(bool),
}

/// What the shield impact's vertex stage reads the oscillation textures as:
/// `#define shield_impact_noise_texture<i> shield_oscillation_texture<i>`
/// in its compile alone. `PIXEL_TEXTURE_AND_SAMPLER` hands its name on
/// unpasted, so the define reaches the declaration (`GlobalTexture_` +
/// the new name) and the sample alike.
pub const SHIELD_OSCILLATION: [(&str, &str); 2] =
    [("shield_impact_noise_texture1", "shield_oscillation_texture1"), ("shield_impact_noise_texture2", "shield_oscillation_texture2")];

impl ReachExplicit {
    /// The file's include path under `shaders\`, without `.hlsl`.
    pub fn file(self) -> &'static str {
        match self {
            Self::ScreenAtmFog(_) => "explicit\\screen_atm_fog",
            Self::ShadowSinglePassApply => "shadows\\shadow_single_pass_apply",
            Self::ShadowApply(ReachShadowQuality::Point) => "shadows\\shadow_apply_point",
            Self::ShadowApply(ReachShadowQuality::Bilinear) => "shadows\\shadow_apply_bilinear",
            Self::ShadowApply(ReachShadowQuality::Faster) => "shadows\\shadow_apply_faster",
            Self::ShadowApply(ReachShadowQuality::Fancy) => "shadows\\shadow_apply_fancy",
            Self::ShadowApply(ReachShadowQuality::Hq) => "shadows\\shadow_apply_hq",
            Self::PatchyFog(_) => "explicit\\patchy_fog",
            Self::PlanarFog(_) => "explicit\\planar_fog",
            Self::InstanceImposter(_) => "explicit\\render_instance_imposter",
            Self::Decorator(file) => file,
            Self::WaterRipple(_) => "water\\water_ripple",
            Self::ShieldImpact(false) => "explicit\\shield_impact",
            Self::ShieldImpact(true) => "explicit\\shield_impact_procedural_uv",
        }
    }

    /// The entry: `<entry>_vs` / `<entry>_ps`.
    pub fn entry(self) -> &'static str {
        match self {
            Self::ScreenAtmFog(entry)
            | Self::PatchyFog(entry)
            | Self::PlanarFog(entry)
            | Self::InstanceImposter(entry)
            | Self::WaterRipple(entry) => entry,
            Self::ShadowSinglePassApply | Self::ShadowApply(_) | Self::Decorator(_) | Self::ShieldImpact(_) => "default",
        }
    }

    /// The vertex function: `<entry>_vs`, but for the ripple slope's
    /// (`#define ripple_slope_vs default_dynamic_light_vs`).
    pub fn vertex_function(self) -> String {
        match self {
            Self::WaterRipple("dynamic_light") => "default_dynamic_light_vs".to_owned(),
            _ => format!("{}_vs", self.entry()),
        }
    }

    /// The vertex type and deform its `//@generate` line names. Types
    /// without a deform of their own keep world's, which their sources never
    /// call.
    pub fn vertex_type(self) -> (&'static str, &'static str) {
        match self {
            Self::ShadowApply(_) => ("s_tiny_position_vertex", "deform_tiny_position"),
            Self::InstanceImposter(_) => ("s_instance_imposter_vertex", "deform_world"),
            Self::Decorator(_) => ("s_world_vertex", "deform_world"),
            // `//@generate ripple`: its own input struct, the corners from
            // `SV_VertexID` alone.
            Self::WaterRipple(_) => ("s_ripple_vertex", "deform_world"),
            Self::ShieldImpact(_) => ("s_skinned_vertex", "deform_skinned"),
            Self::ScreenAtmFog(_) | Self::ShadowSinglePassApply | Self::PatchyFog(_) | Self::PlanarFog(_) => ("s_screen_vertex", "deform_world"),
        }
    }
}

/// `shader`'s pass translated and linked: `<entry>_vs` and `<entry>_ps` of `shaders\\<file>.hlsl` under Reach's
/// base defines with the vertex type its source generates for, its textures sharing sampler slots by `states`.
pub fn translate_explicit(sources: &mut Gen3Sources, shader: ReachExplicit, states: &[(&str, u32)]) -> Result<LinkedPass, String> {
    let (vertex_type, deform) = shader.vertex_type();
    let main = match shader {
        ReachExplicit::Decorator(file) => format!("#include \"decorators\\{file}.hlsl\"\n"),
        _ => format!("#include \"{}.hlsl\"\n", shader.file()),
    };
    // Reach's decorators pack a placement's position into one `uint`,
    // `POSITION1`, fed as one (`Gen3Sources::decorator_pass`).
    let integer_inputs: &[&str] = if matches!(shader, ReachExplicit::Decorator(_)) { &["POSITION1"] } else { &[] };
    let target = TranslateOptions { backend: Backend::Wgpu450, sampler_states: states, integer_inputs, ..TranslateOptions::default() };
    let dialect = sources.dialect();
    let entry = shader.entry();
    let mut compile = |stage: Stage, function: &str| {
        let mut defines = base_defines(dialect, 0, stage);
        for (name, value) in &mut defines {
            match name.as_str() {
                "vertex_type" => vertex_type.clone_into(value),
                "deform" => deform.clone_into(value),
                _ => {}
            }
        }
        defines.push(("entry_point".to_owned(), entry.to_owned()));
        if matches!(shader, ReachExplicit::ShieldImpact(_)) && stage == Stage::Vertex {
            defines.extend(SHIELD_OSCILLATION.iter().map(|(from, to)| ((*from).to_owned(), (*to).to_owned())));
        }
        sources.compile_for(target, &defines, &main, function, stage)
    };
    compile(Stage::Vertex, &shader.vertex_function())
        .and_then(|vertex| Ok((vertex, compile(Stage::Pixel, &format!("{entry}_ps"))?)))
        .and_then(|(vertex, pixel)| link(&vertex, &pixel, states))
}

/// Every explicit shader [`ReachExplicit`] names, for the gates.
/// Every explicit shader [`ReachExplicit`] names, for the gate.
pub const EXPLICIT: [ReachExplicit; 20] = [
    ReachExplicit::ScreenAtmFog("albedo"),
    ReachExplicit::ScreenAtmFog("default"),
    ReachExplicit::ScreenAtmFog("static_sh"),
    ReachExplicit::ScreenAtmFog("static_per_vertex"),
    ReachExplicit::ScreenAtmFog("static_per_pixel"),
    ReachExplicit::ShadowSinglePassApply,
    ReachExplicit::ShadowApply(ReachShadowQuality::Point),
    ReachExplicit::ShadowApply(ReachShadowQuality::Bilinear),
    ReachExplicit::ShadowApply(ReachShadowQuality::Faster),
    ReachExplicit::ShadowApply(ReachShadowQuality::Fancy),
    ReachExplicit::ShadowApply(ReachShadowQuality::Hq),
    ReachExplicit::PatchyFog("default"),
    ReachExplicit::PatchyFog("albedo"),
    ReachExplicit::PlanarFog("default"),
    ReachExplicit::PlanarFog("albedo"),
    ReachExplicit::InstanceImposter("default"),
    ReachExplicit::InstanceImposter("albedo"),
    ReachExplicit::WaterRipple("shadow_apply"),
    ReachExplicit::WaterRipple("albedo"),
    ReachExplicit::WaterRipple("dynamic_light"),
];
