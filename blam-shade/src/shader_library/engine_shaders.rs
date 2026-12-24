//! The engine's own shaders as data: what `rasterizer_globals` lists beside
//! the materials (Ares `rasterizer/rasterizer_global_shaders.cpp`), and the
//! HUD's. Whoever draws one adds its row here.
//!
//! A row says which file, which entry and on which vertices. Halo 3, ODST and
//! Reach take the file by its name. Halo 4 and Halo 2 Anniversary take it
//! from `rasterizer_globals`, as the game does: the row holds the place in
//! its `explicit shaders` ([`EngineShader::explicit`]), so a kit or a mod that
//! names another shader there draws that one.

use crate::engine_constants::PassScope;
use crate::hlsl::emit::ScreenCoordinates;
use blam_tags::render_method::Gen3Dialect;

use super::VertexType;

/// One shader of the engine. Halo 3's rows are ODST's too, Halo 4's Halo 2
/// Anniversary's: each kit has its own text under the same name.
#[derive(Debug, Clone, Copy)]
pub struct EngineShader {
    pub dialect: Gen3Dialect,
    /// The include's path as the game's own source names it, without its
    /// `.hlsl`. Halo 4: the material shader's under
    /// `shaders\material_shaders`.
    pub file: &'static str,
    pub vertex: EngineVertex,
    /// The pixel function. Halo 4: the technique, by name (`_default`), or by
    /// its place where the source gives it none (`0`).
    pub pixel_entry: &'static str,
    /// Extra defines of [`PassRequest::Engine::case`](super::PassRequest), by
    /// index; one empty list when there is a single case. A define named
    /// [`TECHNIQUE`] is none: it is the case's technique, as `pixel_entry`
    /// writes one.
    pub cases: &'static [&'static [(&'static str, &'static str)]],
    /// [`PassScope::Screen`] for every row that has no object behind it: such
    /// a pass fills one block, `Draw`, and only the view's values come from
    /// somewhere else.
    pub scope: PassScope,
    /// How the stages meet a target whose first row is the bottom one.
    /// [`ScreenCoordinates::SourceRows`]: a HUD, which is drawn upright; a
    /// table, whose rows another shader looks up as the source wrote them; and
    /// a pass that finds its place in the picture by a clip position it hands
    /// on.
    pub screen: ScreenCoordinates<'static>,
    /// Textures read with four loads and mixed by hand where the game filters
    /// them: a depth texture cannot be filtered in wgpu.
    pub loaded: &'static [&'static str],
    /// Halo 4 and Halo 2 Anniversary: the field of `globals\rasterizer_globals`
    /// that names the shader the game draws, `explicit shaders[n]/explicit
    /// pixel shader` (the vertex shader is the same tag in every row). Its
    /// `file` is what the kits name there. `None`: a shader no row of the tag
    /// names, which is found by `file`.
    pub explicit: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineVertex {
    /// Our triangle over the target. It reads no vertex data, so any mesh of
    /// one triangle or quad will do.
    Screen,
    /// The shader's own vertex entry with this vertex type. Halo 4: `entry` is
    /// empty, the technique's pass for the type is taken.
    Own { entry: &'static str, vertex: VertexType },
}

/// The tag whose `explicit shaders` name Halo 4's rows' files.
pub const RASTERIZER_GLOBALS: &str = "globals\\rasterizer_globals";

/// The name in [`EngineShader::cases`] that picks a technique.
pub const TECHNIQUE: &str = "technique";

/// Index into [`ENGINE_SHADERS`]. The constants of this module are the only
/// ones there are, one a row, named after the family (`HALO3` with ODST,
/// `REACH`, `HALO4` with H2A), the file, and the entry unless it is `default`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
pub struct EngineShaderId(u16);

impl EngineShaderId {
    pub fn row(self) -> &'static EngineShader {
        &ENGINE_SHADERS[usize::from(self.0)]
    }

    /// For a shader that data names: a HUD widget's file (`chud_simple`,
    /// `chud_meter`, `chud_sensor`), with or without its folder and `.hlsl`.
    /// `None`: no such row.
    pub fn named(dialect: Gen3Dialect, file: &str) -> Option<Self> {
        let last = |path: &str| path.rsplit(['\\', '/']).next().unwrap_or_default().to_ascii_lowercase();
        let wanted = last(file);
        let wanted = wanted.strip_suffix(".hlsl").unwrap_or(&wanted);
        Self::all().find(|id| id.row().dialect == dialect && last(id.row().file) == wanted)
    }

    /// Every row, in the table's order.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..ENGINE_SHADERS.len() as u16).map(Self)
    }

    /// How `case`'s stages see the target.
    pub(crate) fn screen(self, case: u16) -> ScreenCoordinates<'static> {
        Self::rule(self, case).map_or(self.row().screen, |rule| rule.screen)
    }

    /// Whether the target `case` draws in keeps the bottom row first.
    pub(crate) fn is_upside_down(self, case: u16) -> bool {
        self.screen(case) != ScreenCoordinates::SourceRows
    }

    /// Whether `case`'s textures are a material's, sampled with the bias of
    /// their sampler (`TranslateOptions::lod_bias`).
    pub(crate) fn lod_bias(self, case: u16) -> bool {
        Self::rule(self, case).is_some_and(|rule| rule.lod_bias)
    }

    fn rule(self, case: u16) -> Option<&'static CaseRule> {
        CASE_RULES.iter().find(|rule| rule.shader == self && rule.case == case)
    }
}

/// A case that differs from its row in more than its defines.
struct CaseRule {
    shader: EngineShaderId,
    case: u16,
    screen: ScreenCoordinates<'static>,
    lod_bias: bool,
}

static CASE_RULES: &[CaseRule] = &[
    // The fog over the picture, after the four that draw its table.
    CaseRule { shader: HALO4_SCREEN_ATMOSPHERIC_FOG, case: 4, screen: ScreenCoordinates::Native, lod_bias: false },
    CaseRule { shader: HALO4_SCREEN_ATMOSPHERIC_FOG, case: 5, screen: ScreenCoordinates::Native, lod_bias: false },
    // `LightShaftRenderPS` walks in the picture's own coordinates, but takes
    // the angle for its mask, a bitmap, with `atan2`. The mask is the
    // `light_shafts` material's, drawn through its texture loop.
    CaseRule { shader: HALO4_LIGHT_SHAFTS, case: 1, screen: ScreenCoordinates::FlippedAtan2Y, lod_bias: true },
];

const fn own(entry: &'static str, vertex: VertexType) -> EngineVertex {
    EngineVertex::Own { entry, vertex }
}

/// Halo 4: the technique's own vertex pass for `vertex`.
const fn pass(vertex: VertexType) -> EngineVertex {
    EngineVertex::Own { entry: "", vertex }
}

/// A HUD widget's quad.
const CHUD: EngineVertex = own("default_vs", VertexType::ChudSimple);

const SCREEN: EngineVertex = EngineVertex::Screen;

const ROWS: ScreenCoordinates<'static> = ScreenCoordinates::SourceRows;

const ONE_CASE: &[&[(&str, &str)]] = &[&[]];

const fn row(dialect: Gen3Dialect, file: &'static str, vertex: EngineVertex, pixel_entry: &'static str) -> EngineShader {
    EngineShader {
        dialect,
        file,
        vertex,
        pixel_entry,
        cases: ONE_CASE,
        scope: PassScope::Screen,
        screen: ScreenCoordinates::Native,
        loaded: &[],
        explicit: None,
    }
}

/// [`EngineShader::explicit`] of place `n`.
macro_rules! explicit {
    ($index:literal) => {
        Some(concat!("explicit shaders[", $index, "]/explicit pixel shader"))
    };
}

/// Techniques by place: case `n` is the `n`th one of the source.
macro_rules! techniques {
    ($($place:literal)+) => { &[$(&[(TECHNIQUE, $place)]),+] };
}

/// The rows and a constant for each: `NAME = Dialect "file", vertex, "entry"`,
/// then what differs from [`row`].
macro_rules! engine_shaders {
    ($($(#[$doc:meta])* $name:ident = $dialect:ident $file:literal, $vertex:expr, $entry:literal $(, $field:ident: $value:expr)*;)*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[repr(u16)]
        enum Place { $($name),* }

        $($(#[$doc])* pub const $name: EngineShaderId = EngineShaderId(Place::$name as u16);)*

        /// The table: one row a shader.
        pub static ENGINE_SHADERS: &[EngineShader] =
            &[$(EngineShader { $($field: $value,)* ..row(Gen3Dialect::$dialect, $file, $vertex, $entry) }),*];
    };
}

engine_shaders! {
    // Halo 3 and ODST: `shaders\<file>_hlsl`.
    HALO3_SHADOW_GEOMETRY = Halo3 "shadow_geometry", own("default_vs", VertexType::TinyPosition), "default_ps";
    HALO3_SHADOW_APPLY = Halo3 "shadow_apply", own("default_vs", VertexType::TinyPosition), "default_ps";
    HALO3_SHADOW_APPLY_POINT = Halo3 "shadow_apply_point", own("default_vs", VertexType::TinyPosition), "default_ps";
    HALO3_SHADOW_APPLY_BILINEAR = Halo3 "shadow_apply_bilinear", own("default_vs", VertexType::TinyPosition), "default_ps";
    HALO3_SHADOW_APPLY_FANCY = Halo3 "shadow_apply_fancy", own("default_vs", VertexType::TinyPosition), "default_ps";
    HALO3_SHADOW_APPLY_FASTER = Halo3 "shadow_apply_faster", own("default_vs", VertexType::TinyPosition), "default_ps";
    HALO3_LENS_FLARE = Halo3 "lens_flare", own("default_vs", VertexType::Screen), "default_ps";
    HALO3_PATCHY_FOG = Halo3 "patchy_fog", own("default_vs", VertexType::PatchyFog), "default_ps";
    /// The rings into the height target (`ripple_apply`).
    HALO3_WATER_RIPPLE_ALBEDO = Halo3 "water_ripple", own("albedo_vs", VertexType::Ripple), "albedo_ps", screen: ROWS;
    /// Heights to slopes (`ripple_slope`).
    HALO3_WATER_RIPPLE_DYNAMIC_LIGHT = Halo3 "water_ripple", own("dynamic_light_vs", VertexType::Ripple), "dynamic_light_ps", screen: ROWS;
    /// The fog of a camera under water (`underwater`).
    HALO3_WATER_RIPPLE_SHADOW_APPLY = Halo3 "water_ripple", own("shadow_apply_vs", VertexType::Ripple), "shadow_apply_ps", screen: ROWS;
    HALO3_MOTION_BLUR = Halo3 "displacement_motion_blur", own("default_vs", VertexType::Screen), "default_ps";
    HALO3_FXAA = Halo3 "fxaa", own("default_vs", VertexType::Screen), "default_ps";
    /// ODST's VISR.
    HALO3_HUD_CAMERA_NIGHTVISION = Halo3 "hud_camera_nightvision", SCREEN, "default_ps";
    /// The picture in a scope's glass.
    HALO3_SNIPER_SCOPE = Halo3 "sniper_scope", SCREEN, "default_ps";
    HALO3_SHIELD_IMPACT = Halo3 "shield_impact", own("default_vs", VertexType::Skinned), "default_ps", scope: PassScope::Surface;
    /// ODST.
    HALO3_SHIELD_IMPACT_PROCEDURAL_UV = Halo3 "shield_impact_procedural_uv", own("default_vs", VertexType::Skinned), "default_ps",
        scope: PassScope::Surface;
    HALO3_DECORATOR_DEFAULT = Halo3 "decorator_default", own("default_vs", VertexType::Decorator), "default_ps";
    HALO3_DECORATOR_NO_WIND = Halo3 "decorator_no_wind", own("default_vs", VertexType::Decorator), "default_ps";
    HALO3_DECORATOR_STATIC = Halo3 "decorator_static", own("default_vs", VertexType::Decorator), "default_ps";
    HALO3_DECORATOR_SUN = Halo3 "decorator_sun", own("default_vs", VertexType::Decorator), "default_ps";
    HALO3_DECORATOR_WAVY = Halo3 "decorator_wavy", own("default_vs", VertexType::Decorator), "default_ps";
    HALO3_DECORATOR_SHADED = Halo3 "decorator_shaded", own("default_vs", VertexType::Decorator), "default_ps";
    HALO3_CHUD_CORTANA_CAMERA = Halo3 "chud_cortana_camera", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_CORTANA_COMPOSITE = Halo3 "chud_cortana_composite", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_CORTANA_OFFSCREEN = Halo3 "chud_cortana_offscreen", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_CORTANA_SCREEN = Halo3 "chud_cortana_screen", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_CORTANA_SCREEN_FINAL = Halo3 "chud_cortana_screen_final", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_CROSSHAIR = Halo3 "chud_crosshair", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_DIRECTIONAL_DAMAGE = Halo3 "chud_directional_damage", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_DIRECTIONAL_DAMAGE_APPLY = Halo3 "chud_directional_damage_apply", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_EMBLEM = Halo3 "chud_emblem", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_MEDAL = Halo3 "chud_medal", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_METER = Halo3 "chud_meter", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_METER_CHAPTER = Halo3 "chud_meter_chapter", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_METER_DOUBLE_GRADIENT = Halo3 "chud_meter_double_gradient", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_METER_GRADIENT = Halo3 "chud_meter_gradient", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_METER_RADIAL_GRADIENT = Halo3 "chud_meter_radial_gradient", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_METER_SHIELD = Halo3 "chud_meter_shield", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_METER_SINGLE_COLOR = Halo3 "chud_meter_single_color", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_NAVPOINT = Halo3 "chud_navpoint", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_OVERLAY_BLEND = Halo3 "chud_overlay_blend", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_REALLY_SIMPLE = Halo3 "chud_really_simple", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_SENSOR = Halo3 "chud_sensor", own("default_vs", VertexType::ChudFancy), "default_ps", screen: ROWS;
    HALO3_CHUD_SIMPLE = Halo3 "chud_simple", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_SOLID = Halo3 "chud_solid", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_TEXT_SIMPLE = Halo3 "chud_text_simple", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_TEXTURE_CAM = Halo3 "chud_texture_cam", CHUD, "default_ps", screen: ROWS;
    HALO3_CHUD_TURBULENCE = Halo3 "chud_turbulence", CHUD, "default_ps", screen: ROWS;

    // Reach: `shaders\<file>`.
    REACH_SHADOW_GEOMETRY = Reach "shadows\\shadow_geometry", own("default_vs", VertexType::TinyPosition), "default_ps";
    REACH_SHADOW_APPLY = Reach "shadows\\shadow_apply", own("default_vs", VertexType::TinyPosition), "default_ps";
    REACH_SHADOW_APPLY_POINT = Reach "shadows\\shadow_apply_point", own("default_vs", VertexType::TinyPosition), "default_ps";
    REACH_SHADOW_APPLY_BILINEAR = Reach "shadows\\shadow_apply_bilinear", own("default_vs", VertexType::TinyPosition), "default_ps";
    REACH_SHADOW_APPLY_FASTER = Reach "shadows\\shadow_apply_faster", own("default_vs", VertexType::TinyPosition), "default_ps";
    REACH_SHADOW_APPLY_FANCY = Reach "shadows\\shadow_apply_fancy", own("default_vs", VertexType::TinyPosition), "default_ps";
    REACH_SHADOW_APPLY_HQ = Reach "shadows\\shadow_apply_hq", own("default_vs", VertexType::TinyPosition), "default_ps";
    /// The shadow mask onto surfaces drawn in a single pass.
    REACH_SHADOW_SINGLE_PASS_APPLY = Reach "shadows\\shadow_single_pass_apply", own("default_vs", VertexType::Screen), "default_ps";
    /// The strip; its corners come from `SV_VertexID` alone.
    REACH_SCREEN_ATM_FOG = Reach "explicit\\screen_atm_fog", own("default_vs", VertexType::Screen), "default_ps";
    /// The fog table, 256 texels square.
    REACH_SCREEN_ATM_FOG_ALBEDO = Reach "explicit\\screen_atm_fog", own("albedo_vs", VertexType::Screen), "albedo_ps", screen: ROWS;
    /// The strip with lights.
    REACH_SCREEN_ATM_FOG_STATIC_SH = Reach "explicit\\screen_atm_fog", own("static_sh_vs", VertexType::Screen), "static_sh_ps";
    /// With desaturation.
    REACH_SCREEN_ATM_FOG_STATIC_PER_VERTEX = Reach "explicit\\screen_atm_fog", own("static_per_vertex_vs", VertexType::Screen), "static_per_vertex_ps";
    /// With both.
    REACH_SCREEN_ATM_FOG_STATIC_PER_PIXEL = Reach "explicit\\screen_atm_fog", own("static_per_pixel_vs", VertexType::Screen), "static_per_pixel_ps";
    /// The fog's volume.
    REACH_PLANAR_FOG = Reach "explicit\\planar_fog", own("default_vs", VertexType::Screen), "default_ps";
    /// Over the whole picture.
    REACH_PLANAR_FOG_ALBEDO = Reach "explicit\\planar_fog", own("albedo_vs", VertexType::Screen), "albedo_ps";
    REACH_PATCHY_FOG = Reach "explicit\\patchy_fog", own("default_vs", VertexType::Screen), "default_ps";
    REACH_PATCHY_FOG_ALBEDO = Reach "explicit\\patchy_fog", own("albedo_vs", VertexType::Screen), "albedo_ps";
    REACH_WATER_RIPPLE_ALBEDO = Reach "water\\water_ripple", own("albedo_vs", VertexType::Ripple), "albedo_ps", screen: ROWS;
    /// `water_ripple.hlsl` renames the slope's vertex function
    /// (`#define ripple_slope_vs default_dynamic_light_vs`).
    REACH_WATER_RIPPLE_DYNAMIC_LIGHT = Reach "water\\water_ripple", own("default_dynamic_light_vs", VertexType::Ripple), "dynamic_light_ps", screen: ROWS;
    REACH_WATER_RIPPLE_SHADOW_APPLY = Reach "water\\water_ripple", own("shadow_apply_vs", VertexType::Ripple), "shadow_apply_ps", screen: ROWS;
    /// The entry point picks the quality (`FXAA_PRESET_albedo` 12).
    REACH_FXAA = Reach "postprocess\\fxaa", own("albedo_vs", VertexType::Screen), "albedo_ps";
    REACH_LENS_FLARE = Reach "effects\\lens_flare", own("default_vs", VertexType::Screen), "default_ps";
    REACH_SNIPER_SCOPE = Reach "explicit\\sniper_scope", SCREEN, "default_ps";
    REACH_HUD_CAMERA_NIGHTVISION = Reach "chud\\hud_camera_nightvision", SCREEN, "default_ps";
    REACH_SHIELD_IMPACT = Reach "explicit\\shield_impact", own("default_vs", VertexType::Skinned), "default_ps", scope: PassScope::Surface;
    REACH_SHIELD_IMPACT_PROCEDURAL_UV = Reach "explicit\\shield_impact_procedural_uv", own("default_vs", VertexType::Skinned), "default_ps",
        scope: PassScope::Surface;
    /// The polygon.
    REACH_RENDER_INSTANCE_IMPOSTER = Reach "explicit\\render_instance_imposter", own("default_vs", VertexType::InstanceImposter), "default_ps";
    /// The card of the atlas.
    REACH_RENDER_INSTANCE_IMPOSTER_ALBEDO = Reach "explicit\\render_instance_imposter", own("albedo_vs", VertexType::InstanceImposter), "albedo_ps";
    REACH_RENDER_IMPOSTER = Reach "explicit\\render_imposter", own("default_vs", VertexType::ObjectImposter), "default_ps",
        scope: PassScope::Surface;
    /// Over the lit picture.
    REACH_RENDER_IMPOSTER_ALBEDO = Reach "explicit\\render_imposter", own("albedo_vs", VertexType::ObjectImposter), "albedo_ps",
        scope: PassScope::Surface;
    // Reach's decorators draw on world vertices; a placement's position is one
    // `uint`, `POSITION1`.
    REACH_DECORATOR_DEFAULT = Reach "decorators\\decorator_default", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_FAR_OBJECT = Reach "decorators\\decorator_far_object", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_MESH = Reach "decorators\\decorator_mesh", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_NO_WIND = Reach "decorators\\decorator_no_wind", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_SHADED = Reach "decorators\\decorator_shaded", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_STATIC = Reach "decorators\\decorator_static", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_STATIC_BILLBOARD = Reach "decorators\\decorator_static_billboard", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_SUN = Reach "decorators\\decorator_sun", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_UNDERWATER = Reach "decorators\\decorator_underwater", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_VOLUME = Reach "decorators\\decorator_volume", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_WAVY = Reach "decorators\\decorator_wavy", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_WIND_BILLBOARD = Reach "decorators\\decorator_wind_billboard", own("default_vs", VertexType::World), "default_ps";
    REACH_DECORATOR_WIND_VOLUME = Reach "decorators\\decorator_wind_volume", own("default_vs", VertexType::World), "default_ps";
    REACH_CHUD_CHEAP = Reach "chud\\chud_cheap", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_CORTANA_CAMERA = Reach "chud\\chud_cortana_camera", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_CORTANA_COMPOSITE = Reach "chud\\chud_cortana_composite", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_CORTANA_OFFSCREEN = Reach "chud\\chud_cortana_offscreen", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_CORTANA_SCREEN = Reach "chud\\chud_cortana_screen", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_CORTANA_SCREEN_FINAL = Reach "chud\\chud_cortana_screen_final", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_CROSSHAIR = Reach "chud\\chud_crosshair", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_DAMAGE_TRACKER = Reach "chud\\chud_damage_tracker", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_DIRECTIONAL_DAMAGE = Reach "chud\\chud_directional_damage", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_DIRECTIONAL_DAMAGE_APPLY = Reach "chud\\chud_directional_damage_apply", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_EMBLEM = Reach "chud\\chud_emblem", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_MEDAL = Reach "chud\\chud_medal", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_METER = Reach "chud\\chud_meter", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_METER_CHAPTER = Reach "chud\\chud_meter_chapter", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_METER_DOUBLE_GRADIENT = Reach "chud\\chud_meter_double_gradient", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_METER_GRADIENT = Reach "chud\\chud_meter_gradient", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_METER_RADIAL_GRADIENT = Reach "chud\\chud_meter_radial_gradient", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_METER_SHIELD = Reach "chud\\chud_meter_shield", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_METER_SINGLE_COLOR = Reach "chud\\chud_meter_single_color", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_NAVPOINT = Reach "chud\\chud_navpoint", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_OVERLAY_BLEND = Reach "chud\\chud_overlay_blend", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_REALLY_SIMPLE = Reach "chud\\chud_really_simple", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_SENSOR = Reach "chud\\chud_sensor", own("default_vs", VertexType::ChudFancy), "default_ps", screen: ROWS;
    REACH_CHUD_SIMPLE = Reach "chud\\chud_simple", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_SOLID = Reach "chud\\chud_solid", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_TEXT_SIMPLE = Reach "chud\\chud_text_simple", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_TEXTURE_CAM = Reach "chud\\chud_texture_cam", CHUD, "default_ps", screen: ROWS;
    REACH_CHUD_TURBULENCE = Reach "chud\\chud_turbulence", CHUD, "default_ps", screen: ROWS;

    // Halo 4 and Halo 2 Anniversary: `shaders\material_shaders\<file>`, as
    // both kits' `rasterizer_globals` name it at the place `explicit!` gives;
    // the places are the same in both games. The shadow applies are named by
    // theirs.
    HALO4_SHADOW_GEOMETRY = Halo4 "explicit_shaders\\shadows\\shadow_geometry", pass(VertexType::TinyPosition), "_default", explicit: explicit!(52);
    HALO4_SHADOW_APPLY_53 = Halo4 "explicit_shaders\\shadows\\shadow_apply", pass(VertexType::TinyPosition), "_default", explicit: explicit!(53);
    HALO4_SHADOW_APPLY_76 = Halo4 "explicit_shaders\\shadows\\shadow_apply_point", pass(VertexType::TinyPosition), "_default", explicit: explicit!(76);
    HALO4_SHADOW_APPLY_77 = Halo4 "explicit_shaders\\shadows\\shadow_apply_bilinear", pass(VertexType::TinyPosition), "_default", explicit: explicit!(77);
    HALO4_SHADOW_APPLY_78 = Halo4 "explicit_shaders\\shadows\\shadow_apply_fancy", pass(VertexType::TinyPosition), "_default", explicit: explicit!(78);
    HALO4_SHADOW_APPLY_79 = Halo4 "explicit_shaders\\shadows\\shadow_apply_faster", pass(VertexType::TinyPosition), "_default", explicit: explicit!(79);
    HALO4_SHADOW_APPLY_84 = Halo4 "explicit_shaders\\shadows\\shadow_apply_variance", pass(VertexType::TinyPosition), "_default", explicit: explicit!(84);
    HALO4_SHADOW_APPLY_86 = Halo4 "explicit_shaders\\shadows\\shadow_apply_blob", pass(VertexType::TinyPosition), "_default", explicit: explicit!(86);
    HALO4_SHADOW_APPLY_87 = Halo4 "explicit_shaders\\shadows\\shadow_apply_variance_no_normal_test", pass(VertexType::TinyPosition), "_default", explicit: explicit!(87);
    HALO4_SHADOW_APPLY_161 = Halo4 "explicit_shaders\\shadows\\shadow_apply_gaussian", pass(VertexType::TinyPosition), "_default", explicit: explicit!(161);
    HALO4_SHADOW_APPLY_162 = Halo4 "explicit_shaders\\shadows\\shadow_apply_poisson", pass(VertexType::TinyPosition), "_default", explicit: explicit!(162);
    HALO4_SHADOW_APPLY_181 = Halo4 "explicit_shaders\\shadows\\shadow_apply_poisson_8", pass(VertexType::TinyPosition), "_default", explicit: explicit!(181);
    HALO4_SHADOW_APPLY_182 = Halo4 "explicit_shaders\\shadows\\shadow_apply_poisson_6", pass(VertexType::TinyPosition), "_default", explicit: explicit!(182);
    HALO4_SHADOW_SINGLE_PASS_APPLY = Halo4 "explicit_shaders\\shadows\\shadow_single_pass_apply", SCREEN, "_default", explicit: explicit!(144);
    /// A light over the picture. The case is the technique
    /// (`MAKE_SS_LIGHT_TECHNIQUE`): 1 with a gobo, 2 with a shadow, 4 a spot,
    /// 8 with a highlight.
    HALO4_SCREEN_LIGHT = Halo4 "explicit_shaders\\lighting\\gobo_specular", SCREEN, "0",
        cases: techniques!("0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "10" "11" "12" "13" "14" "15"), explicit: explicit!(187);
    /// The same for a physically correct light.
    HALO4_SCREEN_LIGHT_PHYSICAL = Halo4 "explicit_shaders\\lighting\\pointphysicallycorrect", SCREEN, "0",
        cases: techniques!("0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "10" "11" "12" "13" "14" "15"), explicit: explicit!(204);
    HALO4_LENS_FLARE = Halo4 "explicit_shaders\\fx\\lens_flare", pass(VertexType::Screen), "0", explicit: explicit!(46);
    HALO4_PATCHY_FOG = Halo4 "explicit_shaders\\effects\\patchy_fog", pass(VertexType::Screen), "_default", explicit: explicit!(56);
    /// The two buffers the fog reads.
    HALO4_PATCHY_FOG_ALBEDO = Halo4 "explicit_shaders\\effects\\patchy_fog", pass(VertexType::Screen), "albedo", explicit: explicit!(56);
    /// Cases 0 to 3 draw the fog table, 4 and 5 the fog over the picture.
    HALO4_SCREEN_ATMOSPHERIC_FOG = Halo4 "explicit_shaders\\postprocess\\screen_atmospheric_fog", pass(VertexType::Screen), "0",
        cases: techniques!("0" "1" "2" "3" "4" "5"), screen: ROWS, loaded: &["ps_depth_sampler"], explicit: explicit!(128);
    HALO4_VOLUME_FOG = Halo4 "explicit_shaders\\effects\\volume_fog", SCREEN, "_default", explicit: explicit!(25);
    /// The depth where volumes overlap (`correct_fog_depth_vs`).
    HALO4_VOLUME_FOG_SHADOW_GENERATE = Halo4 "explicit_shaders\\effects\\volume_fog", pass(VertexType::Screen), "shadow_generate", explicit: explicit!(25);
    /// Case 0 takes the bright sky (`LightShaftNearMaskPS`), case 1 draws the
    /// shafts (`LightShaftRenderPS`).
    HALO4_LIGHT_SHAFTS = Halo4 "explicit_shaders\\postprocess\\volumetric_light_shafts", SCREEN, "0", cases: techniques!("0" "1"),
        screen: ScreenCoordinates::FlippedHalfResolution { source: "source_sampler", depth: "depth_sampler" };
    /// `add_three_ps`.
    HALO4_ADD_THREE = Halo4 "explicit_shaders\\copy\\add", SCREEN, "1", explicit: explicit!(10);
    HALO4_BLOOM_DOWNSAMPLE = Halo4 "explicit_shaders\\postprocess\\downsample_block_bloom_2x2", SCREEN, "3", explicit: explicit!(159);
    /// The fog of a camera under water, Halo 2 Anniversary (number 58, as the
    /// water ripple shader of the games before it).
    HALO4_WATER_RIPPLE = Halo4 "explicit_shaders\\water\\ca_under_water", pass(VertexType::TinyPosition), "_default", screen: ROWS, explicit: explicit!(58);
    /// Halo 4's rings: case 0 into the height target, case 1 heights to
    /// slopes.
    HALO4_RIPPLE_RENDER = Halo4 "explicit_shaders\\water\\d3d11_ripple_render", pass(VertexType::Ripple), "0", cases: techniques!("0" "1"), screen: ROWS, explicit: explicit!(241);
    /// Cases 0 to 2 the picture, 3 and 4 with the frame before mixed in.
    HALO4_COMPOSITE = Halo4 "explicit_shaders\\postprocess\\final_composite", SCREEN, "0", cases: techniques!("0" "1" "2" "3" "4"), explicit: explicit!(18);
    /// Its texture coordinates follow from the position, so the picture is
    /// copied row by row whichever way the rows run.
    HALO4_DISTORTION_APPLY = Halo4 "explicit_shaders\\copy\\displacement", pass(VertexType::Screen), "_default", screen: ROWS, explicit: explicit!(37);
    HALO4_FXAA = Halo4 "explicit_shaders\\postprocess\\fxaa", pass(VertexType::Screen), "0", cases: techniques!("0" "1" "2" "3" "4" "5" "6" "7"), explicit: explicit!(212);
    HALO4_STENCIL_STIPPLE = Halo4 "explicit_shaders\\copy\\stencil_stipple", pass(VertexType::Screen), "_default", explicit: explicit!(45);
    HALO4_SNIPER_SCOPE = Halo4 "explicit_shaders\\effects\\sniper_scope", SCREEN, "_default", explicit: explicit!(60);
    HALO4_HUD_CAMERA_NIGHTVISION = Halo4 "explicit_shaders\\chud\\hud_camera_nightvision", SCREEN, "_default", explicit: explicit!(93);
    /// The hologram's picture out of its own targets.
    HALO4_FINAL_COMPOSITE_HOLOGRAM = Halo4 "explicit_shaders\\postprocess\\final_composite_hologram", SCREEN, "0";
    /// And over the frame.
    HALO4_HOLOGRAM_COMPOSITE = Halo4 "explicit_shaders\\effects\\hologram_composite", SCREEN, "0", cases: techniques!("0" "1" "2");
    HALO4_SHIELD_IMPACT = Halo4 "explicit_shaders\\effects\\shield_impact", pass(VertexType::Skinned), "0", scope: PassScope::Surface, explicit: explicit!(61);
    HALO4_SHIELD_IMPACT_PROCEDURAL_UV = Halo4 "explicit_shaders\\effects\\shield_impact_procedural_uv", pass(VertexType::Skinned), "0",
        scope: PassScope::Surface, explicit: explicit!(119);
    HALO4_RENDER_INSTANCE_IMPOSTER = Halo4 "explicit_shaders\\imposters\\render_instance_imposter", pass(VertexType::InstanceImposter), "_default", explicit: explicit!(117);
    HALO4_RENDER_INSTANCE_IMPOSTER_ALBEDO = Halo4 "explicit_shaders\\imposters\\render_instance_imposter", pass(VertexType::InstanceImposter), "albedo", explicit: explicit!(117);
    HALO4_RENDER_IMPOSTER = Halo4 "explicit_shaders\\imposters\\render_imposter", pass(VertexType::ObjectImposter), "_default",
        scope: PassScope::Surface, explicit: explicit!(116);
    HALO4_RENDER_IMPOSTER_ALBEDO = Halo4 "explicit_shaders\\imposters\\render_imposter", pass(VertexType::ObjectImposter), "albedo",
        scope: PassScope::Surface, explicit: explicit!(116);
    HALO4_RENDER_IMPOSTER_ACTIVE_CAMO = Halo4 "explicit_shaders\\imposters\\render_imposter", pass(VertexType::ObjectImposter), "active_camo",
        scope: PassScope::Surface, explicit: explicit!(116);
    HALO4_RENDER_IMPOSTER_SHADOW_GENERATE = Halo4 "explicit_shaders\\imposters\\render_imposter", pass(VertexType::ObjectImposter), "shadow_generate",
        scope: PassScope::Surface, explicit: explicit!(116);
    // A placement's position is one `uint` here too.
    HALO4_DECORATOR_WIND_BILLBOARD = Halo4 "explicit_shaders\\decorators\\decorator_wind_billboard", pass(VertexType::Decorator), "_default", explicit: explicit!(47);
    HALO4_DECORATOR_STATIC_BILLBOARD = Halo4 "explicit_shaders\\decorators\\decorator_static_billboard", pass(VertexType::Decorator), "_default", explicit: explicit!(70);
    HALO4_DECORATOR_MESH = Halo4 "explicit_shaders\\decorators\\decorator_mesh", pass(VertexType::Decorator), "_default", explicit: explicit!(71);
    HALO4_DECORATOR_FAR_OBJECT = Halo4 "explicit_shaders\\decorators\\decorator_far_object", pass(VertexType::Decorator), "_default", explicit: explicit!(72);
    HALO4_DECORATOR_UNDERWATER = Halo4 "explicit_shaders\\decorators\\decorator_underwater", pass(VertexType::Decorator), "_default", explicit: explicit!(73);
    HALO4_DECORATOR_VOLUME = Halo4 "explicit_shaders\\decorators\\decorator_volume", pass(VertexType::Decorator), "_default", explicit: explicit!(82);
    HALO4_DECORATOR_WIND_VOLUME = Halo4 "explicit_shaders\\decorators\\decorator_wind_volume", pass(VertexType::Decorator), "_default", explicit: explicit!(203);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_is_the_place_of_its_row() {
        assert_eq!(HALO3_SHADOW_GEOMETRY.row().file, "shadow_geometry");
        assert_eq!(REACH_WATER_RIPPLE_DYNAMIC_LIGHT.row().file, "water\\water_ripple");
        assert_eq!(HALO4_SCREEN_LIGHT.row().cases.len(), 16);
        assert_eq!(HALO4_DECORATOR_WIND_VOLUME.row().file, "explicit_shaders\\decorators\\decorator_wind_volume");
        assert_eq!(EngineShaderId::all().count(), ENGINE_SHADERS.len());
        assert_eq!(EngineShaderId::all().last(), Some(HALO4_DECORATOR_WIND_VOLUME));
    }

    #[test]
    fn a_hud_widget_finds_its_shader_by_the_name_in_its_tag() {
        assert_eq!(EngineShaderId::named(Gen3Dialect::Halo3, "chud_simple"), Some(HALO3_CHUD_SIMPLE));
        assert_eq!(EngineShaderId::named(Gen3Dialect::Reach, "chud_simple"), Some(REACH_CHUD_SIMPLE));
        assert_eq!(EngineShaderId::named(Gen3Dialect::Reach, "chud\\CHUD_Sensor.hlsl"), Some(REACH_CHUD_SENSOR));
        assert_eq!(EngineShaderId::named(Gen3Dialect::Halo3, "chud_cheap"), None, "Reach alone has it");
        assert_eq!(REACH_CHUD_SENSOR.row().vertex, own("default_vs", VertexType::ChudFancy));
    }

    /// A pass over the picture finds none of its values in an object's row; a
    /// shield and an object's imposter read its light and its nodes there.
    #[test]
    fn only_shields_and_object_imposters_take_the_rows_of_an_object() {
        for id in EngineShaderId::all() {
            let row = id.row();
            let of_object = row.file.contains("shield_impact") || row.file.ends_with("\\render_imposter");
            assert_eq!(row.scope == PassScope::Surface, of_object, "{}", row.file);
            assert!(!row.cases.is_empty(), "{}", row.file);
        }
    }

    /// A Halo 4 row is found where both kits' `rasterizer_globals` name its
    /// file; the hologram and light shaft composites are `material`s there,
    /// read from the tag by their layers.
    #[test]
    fn a_halo_4_row_names_its_place_in_rasterizer_globals() {
        assert_eq!(HALO4_SCREEN_LIGHT.row().explicit, Some("explicit shaders[187]/explicit pixel shader"));
        assert_eq!(HALO4_VOLUME_FOG.row().explicit, Some("explicit shaders[25]/explicit pixel shader"));
        assert_eq!(HALO4_SHADOW_APPLY_161.row().explicit, Some("explicit shaders[161]/explicit pixel shader"));
        assert_eq!(HALO4_LIGHT_SHAFTS.row().explicit, None);
        for id in EngineShaderId::all() {
            let row = id.row();
            assert_eq!(row.explicit.is_some(), row.dialect == Gen3Dialect::Halo4 && !row.file.contains("hologram") && id != HALO4_LIGHT_SHAFTS, "{}", row.file);
        }
    }

    #[test]
    fn a_case_may_look_at_the_target_in_its_own_way() {
        assert_eq!(HALO4_SCREEN_ATMOSPHERIC_FOG.screen(0), ScreenCoordinates::SourceRows);
        assert_eq!(HALO4_SCREEN_ATMOSPHERIC_FOG.screen(4), ScreenCoordinates::Native);
        assert_eq!(HALO4_LIGHT_SHAFTS.screen(1), ScreenCoordinates::FlippedAtan2Y);
        assert!(HALO4_LIGHT_SHAFTS.lod_bias(1) && !HALO4_LIGHT_SHAFTS.lod_bias(0));
    }
}
