//! Halo 4's level frame as data, and what a level draw reads.
//!
//! The stage table is 4-h4-digest.md section 2 (`c_player_view::render`,
//! X 0x82A3A9E0, M 0x1408B63C0; 1-h4-level.md section 1):
//!
//! | # | Stage | Here |
//! |---|---|---|
//! | 3 | clear depth, albedo, normal | [`h4_level_frame`]'s first stage |
//! | 5 | single-pass lighting: decorators, imposters (packed RGBk into albedo) | [`H4Slot::Decorators`] |
//! | 6 | albedo: structure, objects, sky pass 0, decals | `albedo` ([`ALBEDO`]) into albedo + normal, laying depth; decals at [`H4Slot::Albedo`] |
//! | 9 | shadow mask | cleared to (0, 1, 1, 1): MCC's clear when nothing wrote it (ARGB 0xFF00FFFF, M 0x1408B8210; H2AMP white, [`with_engine_clears`]); casters at [`H4Slot::ShadowMask`] |
//! | 10 | fog volumes | [`H4Slot::FogVolumes`] |
//! | 11 | static lighting: objects, structure, sky pass 1 | `static lighting` ([`STATIC_LIGHTING`]), depth read-only, cleared to the lit clear colour ([`default_lit_clear`](blam_sim::render::lighting_interface_halo4::default_lit_clear)) |
//! | 12 | single-pass composite (explicit 144); the shadowed transparents (`RenderShadowedTransparents(…, 7)`) | [`H4Slot::SinglePassComposite`], then [`SHADOWED_TRANSPARENTS_STAGE`] ([`SHADOWED_TRANSPARENT`]) |
//! | 13 | screen-space lights | [`H4Slot::Lights`] |
//! | 14 | post-lighting decals, water | [`H4Slot::PostLighting`] |
//! | 15 | screen fog (explicit 128) | [`H4Slot::Fog`] |
//! | 16 | transparents: sky pass 2 (its own sort, first), then the misc transparents, the effects and the sorted list (with patchy fog) | [`REACH_SKY_TRANSPARENTS_STAGE`] (the sky's blended parts, far to near), [`H4Slot::Transparents`], then `transparents` ([`TRANSPARENT`], [`SORTED_TRANSPARENTS_SELECT`]) far to near |
//! | 17 | distortion, lens flares | [`H4Slot::Flares`] |
//! | 18 | post: bloom, composite, FXAA | Halo 4's composite on the screen quad, then the single-view resolve |
//!
//! Formats (1-h4 §1.2): albedo `R8G8B8A8` with the sRGB flag, normal and
//! shadow mask `R10G10B10A2`, the fog table `RGBA16F` at 256². The
//! accumulation uses `R11G11B10F` where renderable, otherwise `RGBA16F`.
//! The bloom curve follows the actual attachment, including on recovery.
//!
//! What a draw reads beyond its material ([`H4LevelLighting`], the
//! [`H4LevelGlobals`] of a level): per BSP the lightmap's constants and
//! textures (`SetLightmapCompressionConstants`, `SetPerBspLightmapConstants`,
//! `MaterialSubmitSetLightmapBSP`: 1-h4 §3.3–3.4, H4-A's
//! `halo4_bsp_lighting`), per instance its probe, its per-vertex offset and
//! its sun flag and its analytic `stli` light (`SetAnalyticLightConstants`),
//! the exposure (`setup_render_target_globals_with_exposure`: `(E/8, 8, E,
//! 1)`, [`H4Exposure`], per view from the camera cluster's camera fx), and
//! the default lighting where a BSP has no lightmap.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use blam_sim::scenario::scenario_lightmap_halo4::{Halo4BspLighting, Halo4InstanceLighting};
#[cfg(test)]
use blam_sim::scenario::scenario_lightmap_halo4::Halo4Entry;
use blam_sim::structures::structure_lighting_info_halo4::Halo4AnalyticLight;
use blam_tags::bitmap::BitmapFormat;

use crate::render_methods::render_method_submit_halo4::{H4LevelGlobals, H4_DYNAMIC_CUBEMAP, lit_bsp};
use crate::render::views::object_view_halo4::COMPOSITE;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render::camera_fx_settings_halo4::H4_DARK_MULTIPLIER;
use blam_sim::scenario::scenario_lightmap_halo4::DEFAULT_LIGHTING as H4_DEFAULT_VMF;
use blam_sim::render::camera_fx_settings_halo4::H4_OBJECT_VIEW_STOPS;
use blam_sim::render::camera_fx_settings_halo4::h4_exposure;
use crate::render::lighting_interface_halo4::{h4_frame_value, self_illum_exposure};
use blam_sim::render::render_objects_static_lighting_halo4::h4_illum_scale;
use crate::cache::texture_cache::{OwnedTexture, TextureKey, TextureSource};
use blam_sim::render::render_view::View;
use crate::render::views::render_player_view::BitmapSource;
use crate::rasterizer::{DEPTH_CLEAR, SamplerState};
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render::render_instance::Instance;
use crate::render::render_mesh::PartKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::{ClearValues, DrawOrder, FrameDesc, PassFilter, Select, StageDesc, StageKind, StageView, TargetDesc, TargetSet};

pub use crate::render_methods::render_method_submit_halo4::{ALBEDO, ALBEDO_AS_DECAL, ALBEDO_TARGET, NORMAL_TARGET, SHADOWED_TRANSPARENT};
use blam_sim::render::lighting_interface_halo4::{analytic_light_value, probe_sh_constants};

pub mod followers;
mod instance_visibility;
mod preload;

/// Stage 6's blended instance and object parts drawn as decals
/// ([`ALBEDO_AS_DECAL`]).
pub const ALBEDO_AS_DECAL_STAGE: &str = "albedo as decal";

/// The blended instance and object parts of a `render with material
/// (expensive)` material, lit under the shadow mask after the single-pass
/// composite and before the screen-space lights ([`SHADOWED_TRANSPARENT`]).
pub const SHADOWED_TRANSPARENTS_STAGE: &str = "shadowed transparents";

// AddShadowedElement: Halo 4 MCC tag_test 0x1408F0000, Sapien 0x140C76BB0;
// H2AMP MCC tag_test 0x1408ED740. Only the with-material cap differs.
const AS_DECAL_CAPACITY: usize = 256;
const HALO4_SHADOWED_CAPACITY: usize = 64;
const HALO2AMP_SHADOWED_CAPACITY: usize = 96;

/// Stage 11: the part's lit entry ([`structure_technique`](crate::render::render_structure_halo4::structure_technique)).
pub const STATIC_LIGHTING: EntryName = EntryName("halo4_static_lighting");
/// Stage 16: blended parts' lit entry.
pub const TRANSPARENT: EntryName = EntryName("halo4_transparent");

/// The screen shadow mask (frame target 2).
pub const SHADOW_MASK_TARGET: TargetRef = TargetRef::Frame(2);
/// The fog table (3).
pub const FOG_TABLE_TARGET: TargetRef = TargetRef::Frame(3);
/// The fog table's side (`atmosphere_fog_table_buffer`, 1-h4 §1.2).
pub const FOG_TABLE_SIDE: u32 = 256;

/// The shadow mask's clear when nothing wrote it: Halo 4's ARGB 0xFF00FFFF
/// (M 0x1408B8210).
pub const SHADOW_MASK_CLEAR: [f64; 4] = [0.0, 1.0, 1.0, 1.0];

/// Halo 2 Anniversary multiplayer's: ARGB 0xFFFFFFFF
/// (`render_fullscreen_shadow_buffer`, H2AMP MCC Sapien 0x140C70950 and
/// halo2a_tag_test 0x1408B5070). The shaders read `r` only outside the
/// floating-shadow cascade (`apply_shadow_mask_to_vmf`, identical in both
/// kits' `vmf.fxh`).
pub const HALO2AMP_SHADOW_MASK_CLEAR: [f64; 4] = [1.0; 4];

/// `frame` with `game`'s shadow-mask clear and shadowed transparency capacity
/// (the table is Halo 4's).
pub fn with_engine_clears(mut frame: FrameDesc, game: blam_tags::game::GameId) -> FrameDesc {
    if game == blam_tags::game::GameId::Halo2Amp {
        for stage in &mut frame.stages {
            if stage.name == "shadow mask" && let Some(clear) = stage.clear.as_mut() {
                clear.color = Some(HALO2AMP_SHADOW_MASK_CLEAR);
            } else if stage.name == SHADOWED_TRANSPARENTS_STAGE {
                stage.order = DrawOrder::ShadowedTransparents { capacity: HALO2AMP_SHADOWED_CAPACITY };
            }
        }
    }
    frame
}

/// The frame's own targets, in [`TargetRef::Frame`] order.
pub fn frame_targets() -> Vec<TargetDesc> {
    vec![
        TargetDesc { name: "albedo", format: wgpu::TextureFormat::Rgba8UnormSrgb, size: None },
        TargetDesc { name: "normal", format: wgpu::TextureFormat::Rgb10a2Unorm, size: None },
        TargetDesc { name: "shadow_mask", format: wgpu::TextureFormat::Rgb10a2Unorm, size: None },
        TargetDesc { name: "fog_table", format: wgpu::TextureFormat::Rgba16Float, size: Some([FOG_TABLE_SIDE; 2]) },
    ]
}

/// Where a layer's own stages go in the table (see the module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum H4Slot {
    Decorators,
    Albedo,
    ShadowMask,
    FogVolumes,
    SinglePassComposite,
    Lights,
    PostLighting,
    Fog,
    Transparents,
    Flares,
}

/// What the frame's own draw stages select.
pub use crate::render::views::render_player_view::SCENE_DRAWABLES as LEVEL_TAGS;

/// What the sorted transparents draw: the level's transparent parts, the
/// effects and patchy fog's apply. The engine queues them all on one
/// `c_transparency_renderer` (`add_element`'s callers in
/// `midnight_tag_debug.xex` include `c_particle_emitter::submit`,
/// `c_light_volume::submit` and `c_player_view::queue_patchy_fog`, at the
/// render camera's position + forward × the atmosphere globals'
/// `Transparent sort distance`). Their materials answer [`TRANSPARENT`]
/// through `effects::sorted`. Level objects' shields join them
/// (`level_shield`, [`DrawableTags::SHIELD`]).
pub use crate::render::views::render_player_view_reach::TRANSPARENTS_SELECT;

/// Halo 4's and H2AMP's sorted transparents leave the sky out, and the
/// sky's blended parts draw before everything else in the transparents, in
/// their own sort: Reach's rule, and Reach's stage and select set.
/// `c_player_view::render_transparents` (midnight_tag_debug X `0x82B15340`;
/// halo4_tag_test M `0x1408B8DB0`; halo2a_tag_test A `0x1408B5BF0`) submits
/// the default atmosphere, then calls
/// `c_object_renderer::submit_and_render_sky(2, …)` (X `0x82A12848`, M
/// `0x1408F7BC0`, A `0x1408F5310`) before `render_misc_transparents`,
/// `render_effects`, `c_transparency_renderer::sort` and `render`; its pass
/// 2 (`c_object_renderer::render_transparents`, X `0x83B20D78`; inline in
/// M and A) queues the sky's blended parts, then sorts and renders them at
/// once. In the shared sort the sky sorted at its origin, often behind the
/// eye (the nearest key), so its clouds drew last, over waterfalls and
/// effects along the skyline.
pub use crate::render::views::render_player_view_reach::{REACH_SKY_TRANSPARENTS_STAGE, SORTED_TRANSPARENTS_SELECT};

// Reach's level draw stage (same tags, same shape).
use crate::render::views::render_player_view_reach::draw;

/// Where `c_player_view::render_transparents` (X `0x82B15340`, M
/// `0x1408B8DB0`, A `0x1408B5BF0`) begins in `stages`: the sky's sort
/// ([`REACH_SKY_TRANSPARENTS_STAGE`]), else the sorted transparents, else
/// the end. What `c_player_view::render` (M `0x1408B63C0`) draws before
/// that call (the water, stage 14; the fog table and the screen fog, stage
/// 15) goes here, so the sky's blended parts read the fog table drawn this
/// frame and the water copies the scene before them.
pub fn render_transparents_at(stages: &[StageDesc]) -> usize {
    stages
        .iter()
        .position(|s| s.name == REACH_SKY_TRANSPARENTS_STAGE)
        .or_else(|| stages.iter().position(|s| s.name == "transparents"))
        .unwrap_or(stages.len())
}

/// Where `c_player_view::RenderScreenspaceLights` (stage 13) begins in
/// `stages`: after the shadowed transparents ([`SHADOWED_TRANSPARENTS_STAGE`]),
/// which `c_player_view::render` (X `0x82A3A9E0`, M `0x1408B3240`) draws just
/// before it; else after the static lighting; else the end.
pub fn screen_lights_at(stages: &[StageDesc]) -> usize {
    stages
        .iter()
        .position(|s| s.name == SHADOWED_TRANSPARENTS_STAGE)
        .or_else(|| stages.iter().position(|s| s.name == "static lighting"))
        .map_or(stages.len(), |i| i + 1)
}

/// Halo 4's level frame (see the module doc): the lit target cleared to
/// `lit_clear`, the composite drawn on scene instance `screen` (the screen
/// quad, given its own visible set so culling never drops it), `layers`
/// at their slots in the order given.
pub fn h4_level_frame(screen: u32, lit_clear: [f64; 4], mut layers: Vec<(H4Slot, StageDesc)>) -> FrameDesc {
    let depth = Some(TargetRef::Depth);
    let set = |color: Vec<TargetRef>| TargetSet { color, depth, inputs: Vec::new() };
    let mut take = |slot: H4Slot| -> Vec<StageDesc> {
        let (here, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut layers).into_iter().partition(|(at, _)| *at == slot);
        layers = rest;
        here.into_iter().map(|(_, stage)| stage).collect()
    };
    let mut stages = vec![StageDesc {
        name: "clear",
        kind: StageKind::Clear,
        targets: set(vec![ALBEDO_TARGET, NORMAL_TARGET]),
        clear: Some(ClearValues { color: Some([0.0; 4]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
        ..StageDesc::default()
    }];
    stages.extend(take(H4Slot::Decorators));
    stages.push(draw("albedo", set(vec![ALBEDO_TARGET, NORMAL_TARGET]), PassFilter::Opaque, ALBEDO));
    // The shadowed transparents as decals (`RenderShadowedTransparents(…,
    // 8)`, [`ALBEDO_AS_DECAL`]): after the structure, objects and sky,
    // before the albedo decals; depth tested, not written. The attachment
    // is writable all the same: the parts stamp their stencil
    // (`part_stencil_reference`), and none samples the depth.
    stages.push(StageDesc {
        order: DrawOrder::ShadowedTransparents { capacity: AS_DECAL_CAPACITY },
        ..draw(ALBEDO_AS_DECAL_STAGE, set(vec![ALBEDO_TARGET, NORMAL_TARGET]), PassFilter::Only(PartKind::TransparentAsDecal), ALBEDO_AS_DECAL)
    });
    stages.extend(take(H4Slot::Albedo));
    stages.push(StageDesc {
        name: "shadow mask",
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![SHADOW_MASK_TARGET], depth: None, inputs: Vec::new() },
        clear: Some(ClearValues { color: Some(SHADOW_MASK_CLEAR), depth: None, stencil: None }),
        ..StageDesc::default()
    });
    stages.extend(take(H4Slot::ShadowMask));
    stages.extend(take(H4Slot::FogVolumes));
    stages.push(StageDesc {
        clear: Some(ClearValues { color: Some(lit_clear), depth: None, stencil: None }),
        depth_read_only: true,
        ..draw("static lighting", set(vec![TargetRef::Hdr]), PassFilter::Opaque, STATIC_LIGHTING)
    });
    stages.extend(take(H4Slot::SinglePassComposite));
    // The shadowed transparents (`c_player_view::RenderShadowedTransparents`,
    // X `0x83AF3FD8`: `RenderShadowedTransparents(…, 7)`, [`SHADOWED_TRANSPARENT`]):
    // after `apply_lightmap_shadows_to_single_pass` and the first-person
    // static lighting, before `RenderScreenspaceLights` (`c_player_view::
    // render`, X `0x82A3A9E0`, H2AMP M `0x1408B3240`); into the light
    // buffer, depth tested, not written; the stencil as the as-decal parts'.
    stages.push(StageDesc {
        order: DrawOrder::ShadowedTransparents { capacity: HALO4_SHADOWED_CAPACITY },
        ..draw(SHADOWED_TRANSPARENTS_STAGE, set(vec![TargetRef::Hdr]), PassFilter::Only(PartKind::ShadowedTransparent), SHADOWED_TRANSPARENT)
    });
    stages.extend(take(H4Slot::Lights));
    stages.extend(take(H4Slot::PostLighting));
    stages.extend(take(H4Slot::Fog));
    // The sky's blended parts first, in their own sort
    // ([`REACH_SKY_TRANSPARENTS_STAGE`]); depth read-only, as the
    // transparents', so their fog and depth fade read it.
    let mut sky = draw(REACH_SKY_TRANSPARENTS_STAGE, set(vec![TargetRef::Hdr]), PassFilter::Transparent, TRANSPARENT);
    sky.select.tags = DrawableTags::SKY;
    stages.push(StageDesc { depth_read_only: true, order: DrawOrder::BackToFront, ..sky });
    stages.extend(take(H4Slot::Transparents));
    let mut transparents = draw("transparents", set(vec![TargetRef::Hdr]), PassFilter::Transparent, TRANSPARENT);
    transparents.select.tags = SORTED_TRANSPARENTS_SELECT;
    stages.push(StageDesc { depth_read_only: true, order: DrawOrder::BackToFront, ..transparents });
    stages.extend(take(H4Slot::Flares));
    // The composite captures its grading constants separately. This stage's
    // own view is only there to carry the quad's visible set.
    let screen_view = Arc::new(StageView { view: View::default(), visible: Some(VisibleSet { instances: vec![(screen, 1.0)], objects: Vec::new() }), viewport: None });
    stages.push(StageDesc {
        name: "composite",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: Vec::new() },
        clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: None, stencil: None }),
        select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
        entry: COMPOSITE,
        view: Some(screen_view),
        ..StageDesc::default()
    });
    FrameDesc { targets: frame_targets(), stages, shaders: Vec::new() }
}



/// The exposure a level's passes hold, set per view
/// (`c_camera_fx_values::update`, M `0x140875C40`, over the camera
/// cluster's camera fx: `Halo4Part::set_frame_cluster`). Every Halo 4 level
/// pass reads its view exposure through [`Self::value`]; one is shared by
/// the structure, objects, fog, lights and flares of a level.
#[derive(Debug)]
pub struct H4Exposure {
    stops: AtomicU32,
    illum: AtomicU32,
    /// The view's atmosphere as `submit_default_atmosphere` leaves it for
    /// the transparents ([`H4ViewAtmosphere`]); `None` without fog. Set per
    /// view by the screen fog's layer, which computes it.
    atmosphere: std::sync::Mutex<Option<H4ViewAtmosphere>>,
    /// The Fog layer is hidden: the view submits no atmosphere (its
    /// transparents and particles draw unfogged, as with no fog).
    fog_hidden: std::sync::atomic::AtomicBool,
}

/// What `c_player_view::render_transparents` (M `0x1408B8DB0`) submits
/// before the sky's and the sorted transparents (particles among them):
/// `submit_default_atmosphere(parameters, 0)` (M `0x140890BB0`, mode 0),
/// which, with fog on (`parameters + 384`), writes the LUT
/// `s_atmosphere_constant_0..3` (id `0x8B0000`, 4 vectors from `+536`), the
/// fog light `_4..6` (`0x8B0004`, 3 from `+456`) and
/// `s_atmosphere_fog_light_enable` (bool `0x8C0000` byte 0: `+80 > 0 && +96
/// > 0`, which is fog type bit 4, M `0x14090BA90`). `s_atmosphere_fog_enable`
/// (byte 4) is the screen fog's (`submit_default_atmosphere(…, 2)` writes 1,
/// M `0x1408B63C0`), so it is on with fog. The single-pass VS
/// (`single_pass_lighting.fxh`) and the particle VS (`particle.fxh`) read
/// them with the fog table (`vs_atmosphere_fog_table`, the screen fog's
/// > table target, drawn before the transparents).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4ViewAtmosphere {
    /// `s_atmosphere_constant_0..6`: the LUT then the fog light rows (zero
    /// without one).
    pub constants: [[f32; 4]; 7],
    pub fog_light: bool,
}

impl H4ViewAtmosphere {
    /// `name`'s value (`s_atmosphere_constant_0..9`, the two enables);
    /// `None` for any other name.
    pub fn value(&self, name: &str) -> Option<Gen3Value> {
        if let Some(index) = name.strip_prefix("s_atmosphere_constant_").and_then(|i| i.parse::<usize>().ok()) {
            return Some(Gen3Value::Floats(self.constants.get(index).copied().unwrap_or([0.0; 4])));
        }
        match name {
            "s_atmosphere_fog_enable" => Some(Gen3Value::Integer(1)),
            "s_atmosphere_fog_light_enable" => Some(Gen3Value::Integer(i32::from(self.fog_light))),
            _ => None,
        }
    }

    /// No fog: both enables 0 and the constants zero (the view submits none).
    pub fn off_value(name: &str) -> Option<Gen3Value> {
        match name {
            "s_atmosphere_fog_enable" | "s_atmosphere_fog_light_enable" => Some(Gen3Value::Integer(0)),
            name if name.starts_with("s_atmosphere_constant_") => Some(Gen3Value::Floats([0.0; 4])),
            _ => None,
        }
    }
}

/// A test's control: level transparents and particles drawn without the
/// view's atmosphere, as before H4-FALLS, on this thread only.
pub mod atmosphere_control {
    #[cfg(any(test, feature = "test-support"))]
    thread_local! {
        static OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Whether this thread's level draws ignore the view's atmosphere.
    pub fn off() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        return OFF.with(std::cell::Cell::get);
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    /// Draw (`true`) or stop drawing (`false`) without the atmosphere.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_off(off: bool) {
        OFF.with(|cell| cell.set(off));
    }
}

impl H4Exposure {
    /// At `stops`, self-illumination scaled by `illum`
    /// (`get_illum_render_scale`, X360 `0x829A1D50`).
    pub fn new(stops: f32, illum: f32) -> Self {
        Self { stops: AtomicU32::new(stops.to_bits()), illum: AtomicU32::new(illum.to_bits()), atmosphere: std::sync::Mutex::new(None), fog_hidden: std::sync::atomic::AtomicBool::new(false) }
    }

    /// This view's atmosphere (`None`: no fog).
    pub fn set_atmosphere(&self, atmosphere: Option<H4ViewAtmosphere>) {
        *self.atmosphere.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = atmosphere;
    }

    /// Hide (`true`) or show the Fog layer's atmosphere on the view's
    /// transparents and particles.
    pub fn set_fog_hidden(&self, hidden: bool) {
        self.fog_hidden.store(hidden, Ordering::Relaxed);
    }

    /// Whether the Fog layer is hidden.
    pub fn fog_hidden(&self) -> bool {
        self.fog_hidden.load(Ordering::Relaxed)
    }

    /// The atmosphere the view's transparents draw with: the view's, unless
    /// the Fog layer is hidden (or a test's control turned it off).
    fn drawn_atmosphere(&self) -> Option<H4ViewAtmosphere> {
        let atmosphere = *self.atmosphere.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        atmosphere.filter(|_| !atmosphere_control::off() && !self.fog_hidden.load(Ordering::Relaxed))
    }

    /// Whether the view's fog is on for its transparents (the player
    /// view's `+384`, which `set_alpha_blend_mode` reads for the blend
    /// constant: `blend_constant_in_view`).
    #[cfg(test)]
    pub fn atmosphere_on(&self) -> bool {
        self.drawn_atmosphere().is_some()
    }

    /// The view's atmosphere constant `name` for a level's single-pass and
    /// particle draws ([`H4ViewAtmosphere`]): the view's with fog, else off;
    /// `None` for any other name.
    pub fn atmosphere_value(&self, name: &str) -> Option<Gen3Value> {
        if !name.starts_with("s_atmosphere_") {
            return None;
        }
        match self.drawn_atmosphere() {
            Some(atmosphere) => atmosphere.value(name).or_else(|| H4ViewAtmosphere::off_value(name)),
            None => H4ViewAtmosphere::off_value(name),
        }
    }

    /// The object preview's camera fx (`H4_OBJECT_VIEW_STOPS`): where a level
    /// has no camera fx at all.
    pub fn preview() -> Self {
        Self::new(H4_OBJECT_VIEW_STOPS, h4_illum_scale(H4_OBJECT_VIEW_STOPS))
    }

    /// This view's exposure.
    pub fn set(&self, stops: f32, illum: f32) {
        self.stops.store(stops.to_bits(), Ordering::Relaxed);
        self.illum.store(illum.to_bits(), Ordering::Relaxed);
    }

    pub fn stops(&self) -> f32 {
        f32::from_bits(self.stops.load(Ordering::Relaxed))
    }

    pub fn illum(&self) -> f32 {
        f32::from_bits(self.illum.load(Ordering::Relaxed))
    }

    /// `E/8`: what the HDR target holds per unit of light (`ps_view_exposure.x`).
    pub fn dark_exposure(&self) -> f32 {
        h4_exposure(self.stops()) / H4_DARK_MULTIPLIER
    }

    /// The exposure constants by name (`setup_render_target_globals_with_
    /// exposure`; `restore_render_target_globals_with_exposure`, X360
    /// `0x82A23838`, for the self-illumination one), as the GL preview's
    /// `h4_frame_value` writes them at its fixed stops; `None` for any other.
    pub fn value(&self, name: &str) -> Option<Gen3Value> {
        let exposure = h4_exposure(self.stops());
        match name {
            "ps_view_exposure" | "vs_view_exposure" => Some(Gen3Value::Floats([exposure / H4_DARK_MULTIPLIER, H4_DARK_MULTIPLIER, exposure, 1.0])),
            "ps_view_self_illum_exposure" | "vs_view_self_illum_exposure" => {
                Some(Gen3Value::Floats(self_illum_exposure(exposure, self.illum())))
            }
            _ => None,
        }
    }
}

impl Default for H4Exposure {
    fn default() -> Self {
        Self::preview()
    }
}

/// An engine constant of a level pass: the view exposure from `exposure`,
/// the rest as the object preview's (`h4_frame_value`).
pub fn h4_level_frame_value(exposure: &H4Exposure, name: &str) -> Option<Gen3Value> {
    exposure.value(name).or_else(|| h4_frame_value(name))
}

/// Any level [`H4LevelGlobals`] (the objects' and sky's) with the view
/// exposure of `exposure` in place of its own.
pub struct H4ExposedGlobals {
    pub inner: Arc<dyn H4LevelGlobals>,
    pub exposure: Arc<H4Exposure>,
}

impl H4LevelGlobals for H4ExposedGlobals {
    /// The exposure's, the view's atmosphere (objects' and the sky's
    /// single-pass transparents fog themselves as the structure's do:
    /// `render_transparents` submits it before the sky and the sorted
    /// transparents), then the inner globals'.
    fn global(&self, name: &str, view: &View, instance: Option<&Instance>) -> Option<Gen3Value> {
        self.exposure.value(name).or_else(|| self.exposure.atmosphere_value(name)).or_else(|| self.inner.global(name, view, instance))
    }

    fn texture(&self, name: &str, instance: Option<&Instance>) -> Option<MaterialTexture> {
        match name.strip_suffix("_texture").unwrap_or(name) {
            "vs_atmosphere_fog_table" => Some(MaterialTexture::frame(FOG_TABLE_TARGET, BILINEAR_CLAMP)),
            _ => self.inner.texture(name, instance),
        }
    }

    fn object_change_colors(&self, instance: Option<&Instance>) -> Option<([[f32; 3]; 4], u8)> {
        self.inner.object_change_colors(instance)
    }
}

/// One BSP's lightmap as draws bind it: H4-A's constants and its textures by
/// the shader's names.
pub struct H4BspBindings {
    pub lighting: Halo4BspLighting,
    pub textures: HashMap<&'static str, MaterialTexture>,
}

/// The shader names of `HALO4_TEXTURES`' slots (1-h4 §3.3), each with the
/// sampler it reads through (`ps_bsp_bilinear_sampler`,
/// `ps_bsp_point_sampler`, the vertex fetch's point).
pub const LIGHTMAP_TEXTURE_NAMES: [(&str, bool); 8] = [
    ("ps_bsp_lightprobe_hdr_color", true),
    ("ps_bsp_lightprobe_dir_and_bandwidth", true),
    ("ps_bsp_lightprobe_analytic", true),
    ("ps_bsp_lightprobe_hybrid_overlay_micro", false),
    ("ps_bsp_lightprobe_hybrid_overlay_macro", false),
    ("ps_bsp_lightprobe_hybrid_refinement", true),
    ("vs_bsp_lightprobe_data", false),
    ("vs_bsp_lightprobe_ao_data", false),
];

/// A bitmap as Halo 4 and H2AMP upload it. The PC format tables (H4
/// `0x1408D93B0`, H2AMP `0x1408D6AA0`, H2AMP Sapien `0x140C45CD0`) give
/// `dxn_mono_alpha` a BC5_UNORM view and `dxn` a BC5_SNORM view.
/// `vmf.fxh` reads the analytic map's `.xy` as sunlight and occlusion.
/// The bitmap viewer expands mono/alpha to `(L,L,L,A)`; using that here
/// made both terms read the analytic channel on Ascension's terrain.
///
/// The lightmap's direction array is `dxn` and the static lighting reads it
/// as −1..1 with no remap (`sample_lightprobe_texture`, `vmf.fxh`: "DXN
/// [-1, 1]", then `w = sqrt(1 − |d|²)`); read unsigned, |d| passes 1, the
/// root is NaN and the lit pass writes `max(NaN, 0)` = 0 over every
/// per-pixel lightmapped surface (ca_warhouse's instances read back
/// exactly 0 after static lighting). The kit's own texels agree: of
/// ca_warhouse's direction blocks, 96 % are unit vectors read signed, 12 %
/// read as 2·unorm − 1.
pub struct H4Bitmap(pub BitmapSource);

impl H4Bitmap {
    pub fn texture(self, sampler: SamplerState) -> MaterialTexture {
        let key = TextureKey::in_source(self.0.source.root_path(), &format!("{}:{:?}:halo4", self.0.path, self.0.kind), self.0.image.max(0) as u32);
        MaterialTexture { key, sampler, source: Arc::new(self) }
    }
}

/// The format Halo 4 uploads a stored `format` as (see [`H4Bitmap`]).
pub fn halo4_upload_format(format: BitmapFormat) -> BitmapFormat {
    match format {
        BitmapFormat::DxnMonoAlpha => BitmapFormat::Dxn,
        BitmapFormat::Dxn => BitmapFormat::DxnSnorm,
        other => other,
    }
}

impl TextureSource for H4Bitmap {
    fn load(&self) -> Result<OwnedTexture, String> {
        let mut texture = self.0.load()?;
        if let OwnedTexture::Bitmap { format, .. } = &mut texture {
            *format = halo4_upload_format(*format);
        }
        Ok(texture)
    }
}

/// A linear, clamped sampler (`ps_bsp_bilinear_sampler`).
pub const BILINEAR_CLAMP: SamplerState =
    SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: crate::rasterizer::Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };

/// A level's [`H4LevelGlobals`]: per BSP its lightmap bindings, per scene
/// instance its lightmap record, the textures every draw shares.
pub struct H4LevelLighting {
    pub bsps: HashMap<u8, H4BspBindings>,
    /// Structure draw's validated BSP-specific image, by scene pick.
    /// Separate from the lightmap: a part can have a cube without a lightmap.
    pub reflections: Vec<Option<Arc<MaterialTexture>>>,
    /// By scene instance: the BSP and the instance's record (`None` for
    /// cluster parts, whose BSP the instance's cluster names, and layers).
    pub instances: Vec<Option<(u8, Halo4InstanceLighting)>>,
    /// `ps_lightmap_sharpen_falloff` (`rasterizer_globals.material
    /// textures[0]`).
    pub sharpen_falloff: Option<MaterialTexture>,
    /// By scene instance: its analytic `stli` light
    /// (`c_lighting_interface::GetAnalyticLightData`, M `0x1408C2550`, from
    /// the record's `analytical light index`; the sun index is the floating
    /// shadow's and never here).
    pub analytic: Vec<Option<Halo4AnalyticLight>>,
    /// The view's exposure.
    pub exposure: Arc<H4Exposure>,
}

impl H4LevelLighting {
    fn bsp_of(&self, instance: Option<&Instance>, index: Option<usize>) -> Option<&H4BspBindings> {
        let bsp = index.and_then(|i| self.instances.get(i).copied().flatten()).map(|(bsp, _)| bsp).or_else(|| lit_bsp(instance)).or_else(|| instance.and_then(|i| i.cluster).map(|(bsp, _)| bsp))?;
        self.bsps.get(&bsp)
    }

    /// The scene index of `instance` (a reference into the scene's own
    /// instances, by its pick) is not known here, so records are found by
    /// the instance's pick id, which the compose sets to its scene index.
    fn record(&self, instance: Option<&Instance>) -> Option<&Halo4InstanceLighting> {
        let index = instance.map(|i| i.pick.0 as usize)?;
        self.instances.get(index).and_then(|record| record.as_ref()).map(|(_, record)| record)
    }

    fn analytic_of(&self, instance: Option<&Instance>) -> Option<&Halo4AnalyticLight> {
        let index = instance.map(|i| i.pick.0 as usize)?;
        self.analytic.get(index).and_then(Option::as_ref).filter(|light| !light.is_sun)
    }
}

/// A test's control: probe instances given the cleared probe's
/// `ps_model_sh_lighting` (row 7 `w` 1, no SH) as before
/// [`probe_sh_constants`] was bound, on this thread only.
pub mod control {
    #[cfg(any(test, feature = "test-support"))]
    thread_local! {
        static CLEARED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Whether this thread's probe instances read the cleared probe's SH.
    pub fn cleared_probe_sh() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        return CLEARED.with(std::cell::Cell::get);
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    /// Give (`true`) or stop giving (`false`) probe instances the cleared
    /// probe's SH on this thread's draws.
    #[cfg(any(test, feature = "test-support"))]
    pub fn clear_probe_sh(cleared: bool) {
        CLEARED.with(|cell| cell.set(cleared));
    }
}

impl H4LevelGlobals for H4LevelLighting {
    fn global(&self, name: &str, view: &View, instance: Option<&Instance>) -> Option<Gen3Value> {
        let _ = view;
        let floats = |value: [f32; 4]| Some(Gen3Value::Floats(value));
        let record = self.record(instance);
        let bsp = self.bsp_of(instance, instance.map(|i| i.pick.0 as usize));
        let lighting = bsp.map(|bsp| &bsp.lighting);
        match name {
            // A single-probe instance's vMF (`set_lightmap_vmf_constants`);
            // the default lighting otherwise (`SetDefaultLighting`).
            "ps_lighting_constants" => {
                let vmf = record.and_then(|r| r.probe.as_ref()).map_or(H4_DEFAULT_VMF, |(vmf, _)| *vmf);
                Some(Gen3Value::FloatArray(vmf.to_vec()))
            }
            // A probe instance's SH (`update_cluster_instance_stream_and_
            // determine_lighting_attributes`, M `0x14088ECB0`: the probe's 27
            // halves as floats, `SetLightmapSHConstants(sh, no normal, 1.0)`,
            // so row 7 is `(0, 0, −1, 0)`). Its `w` 0 turns the vMF lobes'
            // diffuse off in the probe modes (`LinearSHClampedCosineConvolution`
            // multiplies by it); the quadratic SH, times the per-vertex
            // visibility, is their diffuse (`CompSH`). Left at the cleared
            // probe (`w` 1, no SH), the lobes lit `static_per_vertex_ao`
            // instances in full: Valhalla's boulders glowed in the cliff's
            // shadow (f15-2129).
            "ps_model_sh_lighting" => match record.and_then(|r| r.probe.as_ref()).filter(|_| !control::cleared_probe_sh()) {
                Some((_, sh)) => Some(Gen3Value::FloatArray(probe_sh_constants(sh).to_vec())),
                None => h4_level_frame_value(&self.exposure, name),
            },
            "ps_bsp_lightmap_compress_constant_1" => lighting.and_then(|l| floats(l.compress_1)),
            "ps_bsp_lightmap_compress_constant_2" => lighting.and_then(|l| floats(l.compress_2)),
            "vs_bsp_lightmap_compress_constant" => lighting.and_then(|l| floats(l.vs_compress)),
            "ps_bsp_lightmap_scale_constants" => lighting.and_then(|l| {
                #[cfg(test)]
                if let Some(minimum) = lighting_tests::shadow_minimum_override(l.bsp) {
                    let mut constants = l.scale_constants;
                    constants[1] = minimum;
                    return floats(constants);
                }
                floats(l.scale_constants)
            }),
            "ps_static_floating_shadow_sharpening" => lighting.and_then(|l| floats(l.floating_shadow_sharpening)),
            // The cascade extents (`.w`) are 0: the engine's own state when
            // floating shadows do not run, which leaves the baked sun.
            "ps_floating_shadow_light_direction" => lighting.and_then(|l| l.sun).and_then(|(direction, _)| floats([direction[0], direction[1], direction[2], 0.0])),
            "ps_floating_shadow_light_intensity" => lighting.and_then(|l| {
                let (_, intensity) = l.sun?;
                let scale = l.scale_constants[0];
                floats([intensity[0] * scale, intensity[1] * scale, intensity[2] * scale, 0.0])
            }),
            "ps_boolean_using_floating_sun" => {
                let sun = record.is_some_and(|r| r.analytical_light_index == blam_sim::scenario::scenario_lightmap_halo4::SUN_ANALYTICAL_LIGHT);
                Some(Gen3Value::Integer(i32::from(sun)))
            }
            // The record's analytic `stli` light (no gobo cube is bound).
            "ps_boolean_using_analytic_light" | "ps_analytic_light_position" | "ps_analytic_light_intensity" => analytic_light_value(self.analytic_of(instance), name),
            "ps_boolean_using_analytic_light_gobo" | "ps_boolean_using_static_lightmap_only" => Some(Gen3Value::Integer(0)),
            "vs_mesh_lightmap_compress_constant" => floats([0.0, 0.0, record.map_or(0.0, |r| r.pervertex_offset as f32), 0.0]),
            "ps_debug_ambient_intensity" => {
                let ambient = lighting.map_or(blam_sim::scenario::scenario_lightmap_halo4::DEBUG_AMBIENT_WITHOUT_LIGHTMAP, |l| l.debug_ambient);
                floats([ambient[0], ambient[1], ambient[2], 0.0])
            }
            // The view's atmosphere (`submit_default_atmosphere`, mode 0):
            // the single-pass transparents fog themselves in their VS.
            name if name.starts_with("s_atmosphere_") => self.exposure.atmosphere_value(name),
            _ => h4_level_frame_value(&self.exposure, name),
        }
    }

    fn texture(&self, name: &str, instance: Option<&Instance>) -> Option<MaterialTexture> {
        // The translated interface names a texture `<name>_texture` (the
        // HLSL `texture_sampler_2d` pair's texture); the engine's names lack
        // it. Without this every lightmap bound the solid stand-in and every
        // per-pixel lightmapped surface lit to exactly 0.
        let name = name.strip_suffix("_texture").unwrap_or(name);
        match name {
            H4_DYNAMIC_CUBEMAP => return self.reflections.get(instance?.pick.0 as usize)?.as_deref().cloned(),
            "ps_view_shadow_mask" => return Some(MaterialTexture::frame(SHADOW_MASK_TARGET, SamplerState::point_clamp())),
            "ps_lightmap_sharpen_falloff" => return self.sharpen_falloff.clone(),
            // The screen fog's table (sampler s2), drawn before the
            // transparents that read it ([`H4ViewAtmosphere`]).
            "vs_atmosphere_fog_table" => return Some(MaterialTexture::frame(FOG_TABLE_TARGET, BILINEAR_CLAMP)),
            _ => {}
        }
        let bsp = self.bsp_of(instance, instance.map(|i| i.pick.0 as usize))?;
        bsp.textures.get(name).cloned()
    }
}

#[cfg(test)]
mod lighting_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::lighting_interface_halo4::{DEFAULT_LIT_CLEAR, default_lit_clear};

    /// With the Halo 4 kit: `z11_valhalla`'s per-vertex AO bitmap (a `2D
    /// texture`) bound as `vs_bsp_lightprobe_ao_data` (an array) goes up as
    /// a one-layer array of its own 1024 × 152 texels; the boulder of the
    /// user's shot 314 (BSP instance 889, texels from 141632) reads sun 0
    /// there (before, `BitmapSource` answered the kind mismatch with white:
    /// sun 1). The control: the same image bound as a cube, still a
    /// mismatch, is the 1 × 1 zero stand-in, reported.
    #[test]
    fn valhalla_per_vertex_ao_bitmap_uploads_as_an_array() {
        use blam_shade::interface::TextureKind as Interface;
        use blam_tags::game::GameId;
        let Some(source) = blam_tags::test_kits::game_kit_tags(GameId::Halo4).map(|root| blam_tags::tag_file_backends::TagSource::LooseFolder { root, game: Some(GameId::Halo4), definitions_root: blam_tags::test_kits::definitions_root() }) else {
            eprintln!("valhalla_per_vertex_ao_bitmap_uploads_as_an_array: kit skipped (no Halo 4 kit)");
            return;
        };
        let path = "levels\\multi\\z11_valhalla\\z11_valhalla_z11_valhalla_bsp01_dualvmf_hybrid_vertex_ao_565";
        let bitmap = || BitmapSource { source: source.clone(), path: path.to_owned(), image: 0, kind: Interface::D2Array };
        let OwnedTexture::Bitmap { format, kind, width, height, bytes, .. } = H4Bitmap(bitmap()).load().expect("the AO bitmap loads") else { panic!("the AO bitmap came back as a stand-in") };
        assert_eq!((format, kind, width, height), (BitmapFormat::R5g6b5, crate::rasterizer::rasterizer_textures::TextureKind::D2Array(1), 1024, 152));
        let texel = |index: usize| u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
        assert!((141_632..141_874).all(|i| texel(i) >> 11 == 0), "the shadowed boulder's vertices read sun 0");
        let control = BitmapSource { kind: Interface::Cube, ..bitmap() }.load().expect("the control loads");
        assert!(
            matches!(control, OwnedTexture::Raw { width: 1, height: 1, ref bytes, .. } if bytes.iter().all(|b| *b == 0)),
            "the control: a cube binding of a 2D image is the zero stand-in"
        );
        assert!(crate::render::views::render_player_view::kind_mismatches().iter().any(|(p, _, bound)| p == path && bound == "Cube"), "the control's mismatch is reported");
    }
    use crate::render::render_stages::TargetFormats;


    fn names(frame: &FrameDesc) -> Vec<&'static str> {
        frame.stages.iter().map(|stage| stage.name).collect()
    }

    /// The direction array reads signed BC5; the analytic lightmap
    /// reads unsigned BC5. The intensity array and a single-channel
    /// analytic map keep their stored formats.
    #[test]
    fn halo4_uploads_dxn_signed() {
        assert_eq!(halo4_upload_format(BitmapFormat::Dxn), BitmapFormat::DxnSnorm);
        assert_eq!(halo4_upload_format(BitmapFormat::DxnSnorm), BitmapFormat::DxnSnorm);
        assert_eq!(halo4_upload_format(BitmapFormat::DxnMonoAlpha), BitmapFormat::Dxn);
        assert_eq!(halo4_upload_format(BitmapFormat::Dxt5a), BitmapFormat::Dxt5a);
        assert_eq!(halo4_upload_format(BitmapFormat::Dxt5), BitmapFormat::Dxt5);
    }

    /// The game's order: clear, albedo, the mask cleared before static
    /// lighting, transparents far to near, the composite last on the quad
    /// with its own visible set.
    #[test]
    fn the_table_follows_the_games_order() {
        let frame = h4_level_frame(7, DEFAULT_LIT_CLEAR, Vec::new());
        assert_eq!(names(&frame), ["clear", "albedo", ALBEDO_AS_DECAL_STAGE, "shadow mask", "static lighting", SHADOWED_TRANSPARENTS_STAGE, REACH_SKY_TRANSPARENTS_STAGE, "transparents", "composite"]);
        let stage = |name: &str| frame.stages.iter().find(|stage| stage.name == name).unwrap();
        assert_eq!(stage("albedo").targets.color, [ALBEDO_TARGET, NORMAL_TARGET]);
        assert!(stage("albedo").clear.is_none() && !stage("albedo").depth_read_only);
        assert!(stage("static lighting").depth_read_only && stage("transparents").depth_read_only);
        assert_eq!(stage("static lighting").clear.and_then(|c| c.color), Some(DEFAULT_LIT_CLEAR));
        assert_eq!(stage("shadow mask").clear.and_then(|c| c.color), Some([0.0, 1.0, 1.0, 1.0]), "r 0, g 1, b 1: the baked sun stands");
        assert_eq!(stage("transparents").order, DrawOrder::BackToFront);
        let composite = stage("composite");
        assert_eq!((composite.entry, composite.select.tags), (COMPOSITE, DrawableTags::SCREEN));
        assert_eq!(composite.view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.clone()), Some(vec![(7, 1.0)]));
    }

    /// H2AMP's clears (lit (32, 128, 255)/255, shadow mask white) against
    /// Halo 4's, the control: its table is unchanged.
    #[test]
    fn halo2amp_takes_its_own_clears() {
        use blam_tags::game::GameId;
        let clear = |frame: &FrameDesc, name: &str| frame.stages.iter().find(|s| s.name == name).and_then(|s| s.clear.and_then(|c| c.color));
        let h2a = with_engine_clears(h4_level_frame(7, default_lit_clear(GameId::Halo2Amp), Vec::new()), GameId::Halo2Amp);
        assert_eq!(clear(&h2a, "static lighting"), Some([32.0 / 255.0, 128.0 / 255.0, 1.0, 0.0]));
        assert_eq!(clear(&h2a, "shadow mask"), Some([1.0; 4]));
        let h4 = with_engine_clears(h4_level_frame(7, default_lit_clear(GameId::Halo4), Vec::new()), GameId::Halo4);
        assert_eq!(clear(&h4, "static lighting"), Some(DEFAULT_LIT_CLEAR), "control");
        assert_eq!(clear(&h4, "shadow mask"), Some([0.0, 1.0, 1.0, 1.0]), "control");
        assert_eq!(names(&h2a), names(&h4), "the same table");
    }


    /// `render_albedo` (X `0x82B1AC70`) draws the shadowed transparents as
    /// decals after the structure, objects and sky and before the albedo
    /// decals (H4Slot::Albedo), into the albedo and normal targets, depth
    /// tested and not written, selecting blended parts that answer
    /// [`ALBEDO_AS_DECAL`] alone; under `RenderShadowedTransparents(…, 8)`'s
    /// colour writes (RGB on the albedo, red and green on the normal) and the
    /// material's blend.
    #[test]
    fn as_decal_transparents_draw_into_the_albedo_before_the_decals() {
        use crate::render_methods::render_method_submit_halo4::albedo_as_decal_state;
        use blam_tags::render_method::AlphaBlendMode;
        let frame = h4_level_frame(0, DEFAULT_LIT_CLEAR, vec![(H4Slot::Albedo, StageDesc { name: "decals", ..StageDesc::default() })]);
        let at = |name| names(&frame).iter().position(|known| *known == name).unwrap();
        assert!(at("albedo") < at(ALBEDO_AS_DECAL_STAGE) && at(ALBEDO_AS_DECAL_STAGE) < at("decals") && at("decals") < at("shadow mask"));
        let stage = &frame.stages[at(ALBEDO_AS_DECAL_STAGE)];
        assert_eq!((stage.select.pass, stage.entry, stage.depth_read_only, stage.clear), (PassFilter::Only(PartKind::TransparentAsDecal), ALBEDO_AS_DECAL, false, None), "the parts stamp their stencil");
        assert_eq!(stage.targets.color, [ALBEDO_TARGET, NORMAL_TARGET]);
        assert!(stage.select.tags.intersects(DrawableTags::INSTANCE));
        let state = albedo_as_decal_state(AlphaBlendMode::AlphaBlend, false);
        let (rgb, red_green) = (wgpu::ColorWrites::COLOR.bits() as u8, (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN).bits() as u8);
        assert_eq!(state.write_mask, [rgb, red_green, 0, 0]);
        assert!(!state.depth_write);
        let lit = crate::render_methods::render_method_submit::pass_state(crate::render_methods::render_method_submit_halo4::LIT, AlphaBlendMode::AlphaBlend, false);
        assert_eq!(state.blend[0], lit.blend[0], "the material's own blend");
        assert_ne!(state.blend[0], crate::rasterizer::rasterizer_states::BlendKey::NONE);
    }

    /// `c_player_view::render` (X `0x82A3A9E0`, H2AMP M `0x1408B3240`) draws
    /// the shadowed transparents (`RenderShadowedTransparents(…, 7)`, X
    /// `0x82B1E248`) after the static lighting and the single-pass composite
    /// and before the screen-space lights, into the light buffer, depth
    /// tested and not written, selecting blended parts that answer
    /// [`SHADOWED_TRANSPARENT`] alone; under its colour writes (RGB on target
    /// 0) and the material's blend. The per-view screen lights land after it
    /// ([`screen_lights_at`]).
    #[test]
    fn shadowed_transparents_draw_before_the_screen_lights() {
        use crate::render_methods::render_method_submit_halo4::shadowed_transparent_state;
        use blam_tags::render_method::AlphaBlendMode;
        let layer = |name| StageDesc { name, ..StageDesc::default() };
        let frame = h4_level_frame(0, DEFAULT_LIT_CLEAR, vec![(H4Slot::SinglePassComposite, layer("single-pass composite")), (H4Slot::Lights, layer("lights"))]);
        let at = |name| names(&frame).iter().position(|known| *known == name).unwrap();
        assert!(at("static lighting") < at("single-pass composite") && at("single-pass composite") < at(SHADOWED_TRANSPARENTS_STAGE) && at(SHADOWED_TRANSPARENTS_STAGE) < at("lights"));
        let stage = &frame.stages[at(SHADOWED_TRANSPARENTS_STAGE)];
        assert_eq!((stage.select.pass, stage.entry, stage.depth_read_only, stage.clear), (PassFilter::Only(PartKind::ShadowedTransparent), SHADOWED_TRANSPARENT, false, None), "the parts stamp their stencil");
        assert_eq!(stage.targets.color, [TargetRef::Hdr]);
        assert!(stage.select.tags.intersects(DrawableTags::INSTANCE) && stage.select.tags.intersects(DrawableTags::OBJECT));
        assert_eq!(screen_lights_at(&frame.stages), at(SHADOWED_TRANSPARENTS_STAGE) + 1);
        let state = shadowed_transparent_state(AlphaBlendMode::AlphaBlend, false);
        assert_eq!(state.write_mask, [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0]);
        assert!(!state.depth_write);
        let lit = crate::render_methods::render_method_submit::pass_state(crate::render_methods::render_method_submit_halo4::LIT, AlphaBlendMode::AlphaBlend, false);
        assert_eq!(state.blend[0], lit.blend[0], "the material's own blend");
        assert_ne!(state.blend[0], crate::rasterizer::rasterizer_states::BlendKey::NONE);
    }

    /// Layers land after their stage and before the next.
    #[test]
    fn layers_land_at_their_slots() {
        let layer = |name| StageDesc { name, ..StageDesc::default() };
        let frame = h4_level_frame(0, DEFAULT_LIT_CLEAR, vec![(H4Slot::PostLighting, layer("water")), (H4Slot::Decorators, layer("decorators")), (H4Slot::Lights, layer("lights"))]);
        let at = |name| names(&frame).iter().position(|known| *known == name).unwrap();
        assert!(at("clear") < at("decorators") && at("decorators") < at("albedo"), "stage 5 writes the albedo before stage 6");
        assert!(at("static lighting") < at("lights") && at("lights") < at("water") && at("water") < at("transparents"));
    }

    /// `render_transparents`' order, Halo 4's and H2AMP's alike: the sky's
    /// blended parts in their own sort, first, then a layer at the
    /// transparents' slot (patchy fog's sheets, the particles), then the
    /// sorted list. The sky's stage selects the sky alone and the sorted one
    /// everything else but the sky (the control: particles, structure,
    /// instances, objects, patchy fog and shields stay in it), so no sky
    /// part can sort after an effect.
    #[test]
    fn the_sky_transparents_draw_first_in_their_own_sort() {
        use blam_tags::game::GameId;
        let layer = |name| StageDesc { name, ..StageDesc::default() };
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let frame = with_engine_clears(h4_level_frame(0, default_lit_clear(game), vec![(H4Slot::Transparents, layer("particles")), (H4Slot::Fog, layer("screen fog"))]), game);
            let at = |name: &str| frame.stages.iter().position(|stage| stage.name == name).unwrap();
            assert!(at("screen fog") < at(REACH_SKY_TRANSPARENTS_STAGE), "{game:?}: the atmosphere is submitted before the sky");
            assert!(at(REACH_SKY_TRANSPARENTS_STAGE) < at("particles") && at("particles") < at("transparents"), "{game:?}");
            let sky = &frame.stages[at(REACH_SKY_TRANSPARENTS_STAGE)];
            let sorted = &frame.stages[at("transparents")];
            assert_eq!(sky.select.tags, DrawableTags::SKY);
            assert_eq!((sky.select.pass, sky.entry, sky.order, sky.depth_read_only), (PassFilter::Transparent, TRANSPARENT, DrawOrder::BackToFront, true));
            assert_eq!(sky.targets.color, [TargetRef::Hdr]);
            assert!(!sorted.select.tags.intersects(DrawableTags::SKY), "{game:?}: no sky part in the sorted list");
            for kept in [DrawableTags::PARTICLES, DrawableTags::STRUCTURE, DrawableTags::INSTANCE, DrawableTags::OBJECT, DrawableTags::PATCHY_FOG, DrawableTags::SHIELD] {
                assert!(sorted.select.tags.intersects(kept), "{game:?}: control: {kept:?} stays in the sorted list");
            }
        }
    }

    /// What `c_player_view::render` draws before `render_transparents` (the
    /// water, the fog table and the screen fog, inserted per view) goes
    /// before the sky's sort, which reads the fog table: inserted at the
    /// sorted list, between the two, the sky read last frame's table (or
    /// none) and ca_sanctuary's picture changed with no time passing. The
    /// control: a frame without the sky's stage falls back to the sorted
    /// list, and one without either to the end.
    #[test]
    fn what_render_draws_before_the_transparents_goes_before_the_skys_sort() {
        let frame = h4_level_frame(0, DEFAULT_LIT_CLEAR, Vec::new());
        let at = |stages: &[StageDesc], name: &str| stages.iter().position(|stage| stage.name == name).unwrap();
        assert_eq!(render_transparents_at(&frame.stages), at(&frame.stages, REACH_SKY_TRANSPARENTS_STAGE));
        let mut stages = frame.stages.clone();
        stages.insert(render_transparents_at(&stages), StageDesc { name: "fog table", ..StageDesc::default() });
        assert!(at(&stages, "fog table") < at(&stages, REACH_SKY_TRANSPARENTS_STAGE));
        let mut without_sky = frame.stages;
        without_sky.retain(|stage| stage.name != REACH_SKY_TRANSPARENTS_STAGE);
        assert_eq!(render_transparents_at(&without_sky), at(&without_sky, "transparents"));
        without_sky.retain(|stage| stage.name != "transparents");
        assert_eq!(render_transparents_at(&without_sky), without_sky.len());
    }

    /// The game's formats, each target its own texture.
    #[test]
    fn targets_are_the_games_formats() {
        let frame = h4_level_frame(0, DEFAULT_LIT_CLEAR, Vec::new());
        let formats = TargetFormats::scene(&frame);
        assert_eq!(formats.of(ALBEDO_TARGET), Some(wgpu::TextureFormat::Rgba8UnormSrgb));
        assert_eq!(formats.of(NORMAL_TARGET), Some(wgpu::TextureFormat::Rgb10a2Unorm));
        assert_eq!(formats.of(SHADOW_MASK_TARGET), Some(wgpu::TextureFormat::Rgb10a2Unorm));
        assert_eq!(frame.target_size(3, [800, 600]), Some([FOG_TABLE_SIDE; 2]));
    }


    /// A level draw's globals: the BSP's compress constants and sun, the
    /// probe's vMF, the per-vertex offset, the sun flag; the default
    /// lighting and debug ambient without a lightmap.
    #[test]
    fn level_globals_follow_the_bsp_and_instance() {
        let mut lighting = Halo4BspLighting { compress_1: [1.0, 2.0, 3.0, 4.0], scale_constants: [2.0, 0.3, 0.0, 0.0], sun: Some(([0.0, 0.0, -1.0], [1.0, 2.0, 3.0])), ..Halo4BspLighting::default() };
        lighting.debug_ambient = [0.0; 3];
        let probe = [[9.0; 4]; 4];
        let record = Halo4InstanceLighting {
            entry: Halo4Entry::StaticProbe,
            analytical_light_index: blam_sim::scenario::scenario_lightmap_halo4::SUN_ANALYTICAL_LIGHT,
            pervertex_offset: 17,
            pervertex_block: None,
            probe: Some((probe, [[0.0; 9]; 3])),
            has_uvs: false,
        };
        let level = H4LevelLighting {
            bsps: HashMap::from([(0, H4BspBindings { lighting, textures: HashMap::new() })]),
            reflections: Vec::new(),
            instances: vec![Some((0, record)), None],
            sharpen_falloff: None,
            analytic: vec![Some(Halo4AnalyticLight { vector: [1.0, 2.0, 3.0], colour: [4.0, 5.0, 6.0], is_sun: false, index: 2 }), None],
            exposure: Arc::new(H4Exposure::new(2.0, 1.0)),
        };
        let instance = |pick: u32, cluster| Instance {
            mesh: crate::render::render_mesh::MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: crate::render::render_instance::InstanceLighting::None,
            cubemap: None,
            fade: Default::default(),
            cluster,
            tags: DrawableTags::INSTANCE,
            pick: crate::render::render_instance::PickId(pick),
        };
        let view = View::default();
        let lit = instance(0, Some((0, 0)));
        assert_eq!(level.global("ps_bsp_lightmap_compress_constant_1", &view, Some(&lit)), Some(Gen3Value::Floats([1.0, 2.0, 3.0, 4.0])));
        assert_eq!(level.global("ps_floating_shadow_light_intensity", &view, Some(&lit)), Some(Gen3Value::Floats([2.0, 4.0, 6.0, 0.0])));
        assert_eq!(level.global("ps_lighting_constants", &view, Some(&lit)), Some(Gen3Value::FloatArray(probe.to_vec())));
        assert_eq!(level.global("vs_mesh_lightmap_compress_constant", &view, Some(&lit)), Some(Gen3Value::Floats([0.0, 0.0, 17.0, 0.0])));
        assert_eq!(level.global("ps_boolean_using_floating_sun", &view, Some(&lit)), Some(Gen3Value::Integer(1)));
        assert_eq!(level.global("ps_debug_ambient_intensity", &view, Some(&lit)), Some(Gen3Value::Floats([0.0; 4])));
        // A cluster part of a BSP with no bindings: default lighting, the
        // debug ambient, no sun.
        let unlit = instance(1, Some((5, 0)));
        assert_eq!(level.global("ps_lighting_constants", &view, Some(&unlit)), Some(Gen3Value::FloatArray(H4_DEFAULT_VMF.to_vec())));
        assert_eq!(level.global("ps_debug_ambient_intensity", &view, Some(&unlit)), Some(Gen3Value::Floats([0.2, 0.2, 0.3, 0.0])));
        assert_eq!(level.global("ps_boolean_using_floating_sun", &view, Some(&unlit)), Some(Gen3Value::Integer(0)));
        assert_eq!(level.global("ps_bsp_lightmap_compress_constant_1", &view, Some(&unlit)), None);
        assert!(level.texture("ps_view_shadow_mask", Some(&unlit)).is_some_and(|t| t.frame_target() == Some(SHADOW_MASK_TARGET)));
        // The analytic `stli` light of instance 0; none (the control) for 1.
        assert_eq!(level.global("ps_boolean_using_analytic_light", &view, Some(&lit)), Some(Gen3Value::Integer(1)));
        assert_eq!(level.global("ps_analytic_light_position", &view, Some(&lit)), Some(Gen3Value::Floats([1.0, 2.0, 3.0, 0.0])));
        assert_eq!(level.global("ps_analytic_light_intensity", &view, Some(&lit)), Some(Gen3Value::Floats([4.0, 5.0, 6.0, 0.0])));
        assert_eq!(level.global("ps_boolean_using_analytic_light", &view, Some(&unlit)), Some(Gen3Value::Integer(0)));
        assert_eq!(level.global("ps_analytic_light_intensity", &view, Some(&unlit)), Some(Gen3Value::Floats([0.0; 4])));
        // The view's exposure, not the preview's (the control: 2 stops is
        // not the preview's 1).
        let Some(Gen3Value::Floats(exposure)) = level.global("ps_view_exposure", &view, Some(&lit)) else { panic!("no exposure") };
        assert!((exposure[2] - 4.0 / 1.493_801_6).abs() < 1e-5 && exposure[1] == 8.0);
        assert_ne!(level.global("ps_view_exposure", &view, Some(&lit)), h4_frame_value("ps_view_exposure"));
    }

    /// The exposure follows its last `set`; the sun's analytic record
    /// is the floating shadow's, never an analytic light (the control).
    #[test]
    fn the_exposure_follows_the_view() {
        let exposure = H4Exposure::new(0.0, 1.0);
        let at = |e: &H4Exposure| match e.value("ps_view_exposure") {
            Some(Gen3Value::Floats(v)) => v[0],
            _ => f32::NAN,
        };
        let dark = at(&exposure);
        exposure.set(1.0, 0.5);
        assert!((at(&exposure) - 2.0 * dark).abs() < 1e-6, "one stop doubles it");
        let Some(Gen3Value::Floats(illum)) = exposure.value("ps_view_self_illum_exposure") else { panic!("no self-illumination exposure") };
        assert!(illum[0] == 0.5 && (illum[1] - 0.5 * 2.0 * dark).abs() < 1e-6 && illum[3] == 1.0);
        assert_eq!(exposure.value("ps_lighting_constants"), None);
        assert!((exposure.dark_exposure() - at(&exposure)).abs() < 1e-7);
        let sun = Halo4AnalyticLight { vector: [0.0, 0.0, 1.0], colour: [1.0; 3], is_sun: true, index: 0xFFFF };
        let level = H4LevelLighting { bsps: HashMap::new(), reflections: Vec::new(), instances: vec![None], sharpen_falloff: None, analytic: vec![Some(sun)], exposure: Arc::new(exposure) };
        let instance = Instance {
            mesh: crate::render::render_mesh::MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: crate::render::render_instance::InstanceLighting::None,
            cubemap: None,
            fade: Default::default(),
            cluster: None,
            tags: DrawableTags::INSTANCE,
            pick: crate::render::render_instance::PickId(0),
        };
        assert_eq!(level.global("ps_boolean_using_analytic_light", &View::default(), Some(&instance)), Some(Gen3Value::Integer(0)));
    }

    /// A level's objects and sky (`H4ExposedGlobals`) fog their single-pass
    /// transparents with the view's atmosphere and bind its fog table, as
    /// the structure does; with the Fog layer hidden none of them does, and
    /// the fog flag is off. The controls: the object view's globals alone
    /// (`h4_frame_value`) answer no atmosphere, and showing the layer again
    /// brings it back.
    #[test]
    fn objects_take_the_views_fog_and_the_fog_layer_hides_it() {
        struct Plain;
        impl H4LevelGlobals for Plain {
            fn global(&self, name: &str, _: &View, _: Option<&Instance>) -> Option<Gen3Value> {
                h4_frame_value(name)
            }
        }
        let exposure = Arc::new(H4Exposure::new(0.0, 1.0));
        let mut constants = [[0.0; 4]; 7];
        constants[0] = [0.5, 0.25, -10.0, 90.0];
        exposure.set_atmosphere(Some(H4ViewAtmosphere { constants, fog_light: true }));
        let objects = H4ExposedGlobals { inner: Arc::new(Plain), exposure: exposure.clone() };
        let view = View::default();
        assert_eq!(Plain.global("s_atmosphere_constant_0", &view, None), None, "the control: the object view has no atmosphere");
        assert_eq!(objects.global("s_atmosphere_constant_0", &view, None), Some(Gen3Value::Floats(constants[0])));
        assert_eq!(objects.global("s_atmosphere_fog_enable", &view, None), Some(Gen3Value::Integer(1)));
        assert_eq!(objects.global("s_atmosphere_fog_light_enable", &view, None), Some(Gen3Value::Integer(1)));
        assert!(objects.texture("vs_atmosphere_fog_table_texture", None).is_some_and(|t| t.frame_target() == Some(FOG_TABLE_TARGET)));
        assert!(exposure.atmosphere_on());
        exposure.set_fog_hidden(true);
        assert!(!exposure.atmosphere_on());
        assert_eq!(objects.global("s_atmosphere_fog_enable", &view, None), Some(Gen3Value::Integer(0)));
        assert_eq!(objects.global("s_atmosphere_constant_0", &view, None), Some(Gen3Value::Floats([0.0; 4])));
        assert_eq!(exposure.atmosphere_value("s_atmosphere_fog_light_enable"), Some(Gen3Value::Integer(0)));
        exposure.set_fog_hidden(false);
        assert_eq!(objects.global("s_atmosphere_constant_0", &view, None), Some(Gen3Value::Floats(constants[0])), "shown again: the view's");
    }
}

// The level dressed for this frame (from Baboon's `next/level/halo4_compose`): its
// own module so its imports stay apart from the frame table's; its items are
// this module's.
pub mod level_compose {
//! A Halo 4 level dressed for its game frame, on the load's worker (H4-B).
//!
//! After `scene_build::build_level_scene` (every active BSP's meshes, its
//! clusters and its instances, the prefab merge already in the structure):
//!
//! 1. **Lightmaps.** Per BSP, H4-A's `halo4_bsp_lighting` (the `Lbsp` the
//!    loader kept as valid, or none): the compress, scale and sun constants,
//!    each instance's entry (`update_cluster_instance_stream_and_determine_
//!    lighting_attributes`, M 0x14088ECB0), and the six per-pixel and two
//!    per-vertex textures (`MaterialSubmitSetLightmapBSP`: 1-h4 §3.3), bound
//!    by the shader's names; `ps_lightmap_sharpen_falloff` is
//!    `rasterizer_globals.material textures[0]`.
//! 2. **Materials.** Each BSP material (a `material` tag) resolved as the GL
//!    preview resolves it (`resolve_h4_material`: the bake, the maps, the
//!    per-draw functions), then one [`H4Material`] per (material, lit
//!    technique, vertex type): `albedo` and the part's lit entry for opaque
//!    materials, the single-pass twin for blended ones (`world` for cluster
//!    parts, `rigid` for instances: 1-h4 §3.6). A cluster part takes
//!    per-pixel or per-vertex by its `per vertex lightmap part` flag
//!    (`render_cluster_mesh_part`, M 0x14088C6F0); an instance takes its
//!    record's entry. `vertex_color_lighting` (entry 17), which no kit shader
//!    compiles, takes the chosen deviation: `static_probe` under the default
//!    lighting (4-h4-digest.md section 4).
//! 3. **Meshes.** Every mesh re-laid as Halo 4's level vertex
//!    (`h4_level_layout`); a cluster's mesh takes its parts' materials; an
//!    instance whose entry reads the lightmap's UVs gets its own copy of its
//!    mesh with its `per_instance_lightmap_texcoords` in `TEXCOORD1` (the
//!    executor binds no second stream yet), the others share one copy per
//!    (mesh, entry).
//! 4. **The frame.** `h4_level_frame` with the level composite on the screen
//!    quad, followed by shader 212/0 unless the one-view throttle disables AA.
//!
//! 5. **Decorators** (H4-C, `games::halo4::decorators`): H4-A's rebuilt
//!    blocks drawn in stage 5 into the albedo under stencil mode 9, moved into
//!    the light by stage 12 (explicit 144, stencil mode 25). The set
//!    definitions are read again over the scenario tree
//!    (`halo4_decorator_inputs_load`), as the assembly's are.
//! 6. **Light cones** (H4-C, `games::halo4::light_cones`): each
//!    `structure_meta` cone a quad with its `licn` material among the
//!    transparents.
//!
//! 7. **Camera fx** (W1): the exposure from the level's `camera_fx_settings`
//!    (`c_camera_fx_values::update`, M `0x140875C40`: cluster palette entry →
//!    scenario `camera effects` → globals default, each parameter skipped
//!    while it says `use default`, then the palette entry's overrides, its
//!    bloom bit 3 by `halo4_bloom_override_applies`), held per view: the lead's
//!    `set_frame_cluster` sets the shared [`H4Exposure`] every level pass reads
//!    (structure, objects and sky, fog, Dynamic lights). A still view holds
//!    the target clamped into `[min, max]` (Halo 3's rule: no metering). The
//!    composite's filmic curve and grading follow the camera palette. Both
//!    bloom and composite take the active lookups after the screen effect
//!    competes for its slot (`SetColorGradingParameters`, M `0x1408BDB30`).
//! 8. **Analytic `stli` lights** (W1): each instance record's `analytical
//!    light index` resolved (`GetAnalyticLightData`, M `0x1408C2550`, through
//!    H4-A's `analytic_light_info`) and written as `ps_analytic_light_*`
//!    (`SetAnalyticLightConstants`, M `0x14088AD70`).
//! 9. **Lens flares**: the placed emitters' H4 reflections, resolved against
//!    the level depth and drawn with the current self-illumination exposure.
//!
//! 10. **Particles** (W2, `games::halo4::effects`) at `H4Slot::Transparents`.
//! 11. **Bloom** (W1b, `games::halo4::bloom`): `postprocess_player_view`'s
//!     chain (M `0x1408C0540`) on surfaces a fraction of the frame, after the
//!     flares; the composite adds its result. Its settings are each camera
//!     fx bloom struct chosen over the sources, the palette's bit 3 replacing
//!     inherent bloom and intensity ([`halo4_bloom_settings`]); one chain per
//!     distinct bloom, the view's picked by its camera cluster.
//! 12. **Instance imposters** (W8's `games::halo4::imposters`, W1c's
//!     compose): the BSP connect's build, drawn per view in stage 5 after
//!     the decorators, moved into the light by stage 12's composite (built
//!     here when the decorators did not); only those whose instance's
//!     cluster the view's walk reached (`H4Imposters::stages_in`).
//! 13. **Forward spots** (W1c, `games::halo4::forward_lights`): the Dynamic
//!     spots `RenderSpotlight` (X `0x83ADEC20`) does not draw screen-space,
//!     each re-drawing what it reaches with the materials' own
//!     `midnight_spotlight`, per view after the screen-space lights.
//! 14. **Water** (W1c, `games::halo4::water`): the still surface of 1-h4
//!     §8.3, entry 2 over each part's untessellated triangles, stage 14.
//! 15. **Decals** (W1c, `games::halo4::decals`): the scenario's, projected
//!     at load (`DecalManager::CreateFromScenario` X `0x830BBED0` →
//!     `BuildDecalGeometry` X `0x830BA518`), drawn by `RenderDecals` (M
//!     `0x14025EC50`) in the albedo stage or after the lighting.
//! 16. **Patchy fog and light shafts** (W1c, `games::halo4::patchy_fog`,
//!     `games::halo4::light_shafts`): explicit 56's sheets into two ¼
//!     buffers and their apply at the head of the transparents
//!     (`c_patchy_fog::render_patchy_fog` M `0x14090D980`); explicit 209's
//!     shafts (`RenderLightShaftBuffer` M `0x1408BD370`) added by the
//!     bloom's small add.
//! 17. **Object shadows** (W1c, `games::halo4::shadows`): each seen
//!     caster's variance shadow into the mask's G and B (stage 9).
//! 18. **Volume fog** (G-H4e, `games::halo4::volume_fog`): instances whose
//!     shader has `is_volume_fog`, drawn per view into surface 57 in stage
//!     10 (`RenderFogVolumes` M `0x1408B5310`), blurred, and applied
//!     (explicit 25, MCC's intensity × 32) at the head of the transparents.

use super::instance_visibility::{InstanceSelection, InstanceVisibility};
use super::{StageKind, View, VisibleSet};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use blam_sim::scenario::scenario_lightmap_halo4::{Halo4BspEntryLighting, Halo4Entry, halo4_bsp_lighting, uvs_of};
use blam_sim::scenario::scenario_level_assembly_halo4::{Halo4LevelAssembly, halo4_bloom_override_applies, halo4_level_assembly};
use blam_sim::structures::structure_lighting_info_halo4::analytic_light_info;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::tag_files::BackendTags;
use blam_tags::render_model::GeometryPartType;

use crate::render::render_structure::InstanceOrigin;
use crate::render::render_structure::LevelScene;
use blam_sim::tag_files::tag_fields::elements;
use blam_sim::effects::screen_effect::Gen3ScreenSettings;
use blam_tags::render_method::AlphaBlendMode;
use crate::render_methods::render_method_submit::Gen3Material;
use crate::render::color_grading_halo4::LevelGrading;
use crate::render_methods::render_method_submit_halo4::resolve_h4_read_material;
use crate::render_methods::render_method_submit_halo4::resolve_h4_shadow_policy_material;
use crate::render_methods::render_method_submit_halo4::resolve_h4_water_material;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::host::resolve_caches;
use blam_sim::render::render_view::DepthConvention;
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::render::screen_postprocess_halo2::screen_quad;
use crate::render::views::render_player_view::BitmapSource;
use crate::render::views::render_player_view::LevelSource;
use crate::render_methods::render_method_submit_halo4::{ALBEDO, ALBEDO_AS_DECAL, SHADOWED_TRANSPARENT};
use crate::render::views::render_player_view_halo4::render_transparents_at;
use crate::render::views::render_player_view_halo4::screen_lights_at;
use blam_tags::material::TransparentShadowPolicy;
use crate::render::views::render_player_view_halo4::BILINEAR_CLAMP;
use crate::render::views::render_player_view_halo4::H4Bitmap;
use crate::render::views::render_player_view_halo4::H4BspBindings;
use crate::render::views::render_player_view_halo4::H4LevelLighting;
use crate::render::views::render_player_view_halo4::LIGHTMAP_TEXTURE_NAMES;
use crate::render::views::render_player_view_halo4::STATIC_LIGHTING;
use crate::render::views::render_player_view_halo4::TRANSPARENT;
use blam_sim::render::lighting_interface_halo4::cluster_entry;
use crate::render::render_structure_halo4::entry_technique;
use crate::render::views::render_player_view_halo4::h4_level_frame;
use crate::render::render_structure_halo4::level_vertices;
use crate::render::render_structure_halo4::structure_technique;
use crate::render_methods::render_method_submit_halo4::H4LevelGlobals;
use crate::render_methods::render_method_submit_halo4::H4Material;
use crate::render_methods::render_method_submit_halo4::h4_level_layout;
use crate::decorators::decorators_halo4::H4SinglePassComposite;
use crate::decorators::decorators_halo4::composite_quad;
use crate::decorators::decorators_halo4::composite_stage;
use crate::decorators::decorators_halo4::decorator_stage;
use crate::decorators::decorators_halo4::h4_decorators_layer;
use crate::render::views::render_player_view_halo4::H4ExposedGlobals;
use crate::render::views::render_player_view_halo4::H4Exposure;
use crate::render::views::render_player_view_halo4::H4Slot;
use crate::render::views::render_player_view_halo4::frame_targets;
use blam_sim::render::render_lens_flares_halo4::h4_level_flare_sources;
use crate::render::render_lights_halo4::forward::H4ForwardGlobals;
use crate::render::render_lights_halo4::forward::H4ForwardLights;
use blam_sim::structures::structure_lighting_info_halo4::H4ForwardSpot;
use crate::render::render_lights_halo4::forward::forward_gobo_textures;
use crate::render::render_lights_halo4::forward::h4_forward_layer;
use blam_sim::structures::structure_lighting_info_halo4::h4_forward_spots;
use crate::render_methods::render_method_submit_halo4::SPOTLIGHT;
use crate::render::render_scene_followers::EditSlot;
use crate::render::render_lightmap_shadows_halo4::H4ObjectShadows;
use crate::render::render_lightmap_shadows_halo4::h4_object_shadows_layer;
use crate::render::render_water_halo4::H4Water;
use crate::render::render_water_halo4::h4_water_layer;
use crate::render::render_water_halo4::water_scene_copy_target;
use crate::sky_atm::volume_fog_halo4::H4VolumeFog;
use crate::sky_atm::volume_fog_halo4::H4VolumeFogApply;
use crate::sky_atm::volume_fog_halo4::H4VolumeFogFix;
use crate::sky_atm::volume_fog_halo4::H4VolumeFogFixPass;
use crate::sky_atm::volume_fog_halo4::H4VolumeFogGlobals;
use crate::sky_atm::volume_fog_halo4::H4VolumeFogPart;
use crate::sky_atm::volume_fog_halo4::VOLUME_FOG_DEPTH;
use crate::sky_atm::volume_fog_halo4::VOLUME_FOG_STENCIL;
use crate::sky_atm::volume_fog_halo4::depth_pass_state;
use crate::sky_atm::volume_fog_halo4::stencil_pass_state;
use crate::sky_atm::volume_fog_halo4::volume_fog_shaders;
use crate::sky_atm::volume_fog_halo4::volume_fog_targets;
use crate::render::screen_postprocess_halo4::H4BloomLayer;
use crate::render::screen_postprocess_halo4::H4BloomSettings;
use crate::render::screen_postprocess_halo4::bloom_result;
use crate::render::screen_postprocess_halo4::bloom_targets;
use crate::render::screen_postprocess_halo4::is_bloom_stage;
use crate::render::screen_postprocess_halo4::swap_bloom;
use blam_sim::render::camera_fx_settings::CameraFxValues;
use blam_sim::render::camera_fx_settings_halo4::{H4CameraFx, choose_struct};
use crate::render::views::render_player_view::Halo3Layer;
use crate::render::render_lens_flares_halo4::H4LevelFlares;
use crate::render::render_light_cones_halo4::h4_light_cones_layer;
use crate::render::views::object_view_halo4::H4Composite;
use crate::render::views::object_view_halo4::H4CompositeSettings;
use crate::sky_atm::atmosphere_fog_halo4::FOG_PASSES;
use crate::sky_atm::atmosphere_fog_halo4::H4FogPass;
use crate::sky_atm::atmosphere_fog_halo4::fog_entries;
use crate::sky_atm::atmosphere_fog_halo4::fog_quad;
use crate::sky_atm::atmosphere_fog_halo4::fog_stages;
use crate::render::render_lights_halo4::shadows::H4LightShadow;
use crate::render::render_lights_halo4::shadows::H4LightShadows;
use blam_sim::render::render_lights_halo4::{dynamic_light_search, gobo_aspect};
use blam_sim::objects::light_locations::{LightPartition, LightSearch};
use blam_sim::structures::structure_lighting_info_halo4::Halo4DynamicLight;
use blam_sim::structures::structures::cluster_at;
use crate::render::render_lights_halo4::H4LightListing;
use crate::render::render_lights_halo4::shadows::h4_light_shadows_layer;
use crate::render::render_lights_halo4::screen::H4Gobo;
use crate::render::render_lights_halo4::screen::H4ScreenLight;
use crate::render::render_lights_halo4::screen::LIGHT;
use blam_sim::objects::object_lights_halo4::dynamic_lit_light;
use blam_sim::objects::object_lights_halo4::shadowed_technique;
use crate::render::render_objects_halo4::imposters::H4ObjectImposters;
use crate::render::render_objects_halo4::imposters::H4ObjectToImpose;
use crate::render::render_objects_halo4::imposters::h4_object_imposters_layer;
use crate::render::render_objects_halo4::H4ObjectLighting;
use crate::render::render_objects_halo4::{H4ObjectMeshes, H4ObjectReflections};
use crate::render::render_objects_halo4::H4PassLight;
use crate::render::render_objects_halo4::level_object_change_colors;
use crate::render::render_objects_halo4::level_object_lights;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Vertex;
use crate::render::render_objects::halo3_level_objects;
use crate::render::render_objects::halo3_place_object_meshes;
use blam_sim::objects::object_placement::Halo3ObjectInputs;
use blam_sim::objects::object_definitions::{Halo3ObjectModel, halo3_object_definition};
use blam_tags::math::matrix_math::compose;
use crate::render::render_instance::DrawableTags;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::PickId;
use crate::render::render_objects::RegionMask;
use crate::render::render_scene::Scene;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render_methods::render_method_submit::EntryName;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::PartKind;
use crate::render::render_stages::FrameDesc;
use blam_shade::interface::TextureKind as InterfaceTextureKind;

/// What dressing a Halo 4 level made of it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo4ComposeStats {
    /// BSP materials resolved, and those that did not resolve or build.
    pub materials: usize,
    pub materials_failed: usize,
    /// Distinct (material, technique, vertex) materials built.
    pub built: usize,
    /// Parts or instances that took the `static_probe` deviation.
    pub deviations: usize,
    /// Instances given their own mesh for their lightmap UVs.
    pub uv_copies: usize,
    /// BSPs with a valid lightmap.
    pub lightmapped_bsps: usize,
    /// Dynamic `stli` lights drawn screen-space, and those left out
    /// (forward, too dark, or their pass did not build).
    pub lights: usize,
    pub lights_left_out: usize,
    /// Screen-space spots drawn with their gobo, and forward spots with one.
    pub gobos: usize,
    pub forward_gobos: usize,
    /// Screen fog passes built (of six).
    pub fog_passes: usize,
    /// Object instances placed, sky instances, object materials built and
    /// failed, and `Level::objects` H4-A sampled (not default lighting).
    pub objects: usize,
    pub sky: usize,
    pub object_materials: usize,
    pub object_materials_failed: usize,
    pub lit_objects: usize,
    /// Decorator blocks placed, the placements they hold, blocks left out
    /// (past the byte budget or a set that did not build), and whether the
    /// single-pass composite built.
    pub decorator_blocks: usize,
    pub decorator_instances: usize,
    pub decorator_blocks_left_out: usize,
    /// Placements the game does not draw ([`draws_placed_decorators`]).
    pub decorators_not_drawn: usize,
    pub single_pass_composite: bool,
    /// The throttle's `decorator fade dist scale`, ×1000.
    pub decorator_throttle_milli: i32,
    /// Light cones placed, and those left out (no tag, or the `licn` did not
    /// build).
    pub light_cones: usize,
    pub light_cones_left_out: usize,
    /// Scene instances with an analytic `stli` light.
    pub analytic_lights: usize,
    /// Lens flare sources, and the quads built for them.
    pub flare_sources: usize,
    pub flares: usize,
    /// The load's exposure (stops ×1000), from the level's camera fx.
    pub exposure_stops_milli: i32,
    /// Whether the composite's filmic curve is enabled.
    pub filmic: bool,
    /// Bloom chains built (one per distinct camera fx bloom; 0: no bloom).
    pub bloom_chains: usize,
    /// Instance imposters placed (W8's layer).
    pub imposters: usize,
    /// Forward spots drawn, and the instances they re-draw (W1c).
    pub forward_spots: usize,
    pub forward_duplicates: usize,
    /// Water parts placed (stage 14), their triangles, and parts left out
    /// (no triangles, or the material or its entry 2 did not build).
    pub water_parts: usize,
    pub water_triangles: usize,
    pub water_left_out: usize,
    /// Scenario decal meshes placed (W1c), and those whose material did not build.
    pub decals: usize,
    pub decals_left_out: usize,
    /// Whether the patchy fog's passes built (explicit 56), and the light
    /// shafts' (explicit 209, 159).
    pub patchy_fog: bool,
    pub light_shafts: bool,
    /// Object shadows (W1c): roots whose type casts a lightmap shadow,
    /// those with a drawn mesh, and the depth mirrors placed.
    pub shadow_casters: usize,
    pub shadow_casters_drawn: usize,
    pub shadow_mirrors: usize,
    /// Volume fog (G-H4e): instances with a volume-fog part, and the parts
    /// not drawn (a cluster's, or a material that did not build).
    pub volume_fog_parts: usize,
    pub volume_fog_left_out: usize,
    /// Shadowed screen-space spots drawn with their map (G-H4f).
    pub shadowed_lights: usize,
    /// Object imposters (G-H4g): objects drawn with their `impo`, and those
    /// whose `.model` names one the postprocess cleared or that did not load.
    pub object_imposters: usize,
    pub object_imposters_cleared: usize,
}

/// A Halo 4 level's game part of its [`LevelScene`].
pub struct Halo4Part {
    /// Each scenario sky's object instances, by sky index: a view draws only
    /// its camera BSP's `default sky` ([`Self::keep_visible_sky`]).
    pub skies: Vec<(u16, std::ops::Range<u32>)>,
    /// The placed objects' table (P3-F2: the seed of a single-object build,
    /// and the editor's object markers); empty without an assembly.
    pub objects: Arc<crate::render::render_objects::Halo3LevelObjects>,
    pub(crate) object_reflections: H4ObjectReflections,
    /// The level's frame without the per-view stages (the composite's quad
    /// has its own visible set); [`Self::frame_now`] adds the lights.
    pub frame: FrameDesc,
    /// The Dynamic lights' screen quad (a scene instance), when any light
    /// built.
    pub lights_quad: Option<u32>,
    /// Those of the quad's lights that are an object's, by the material each
    /// draws with.
    pub(crate) object_lights: Vec<(MaterialId, Arc<H4ScreenLight>)>,
    /// The clusters that list each light: the visibility collection picks
    /// from them for every view.
    pub(crate) light_lists: LightPartition,
    /// What hangs from the level's objects after the edit shown now.
    pub(crate) edited: EditSlot<super::followers::H4Followers>,
    /// The screen-space spots' gobos (each with its switch).
    pub gobos: Vec<crate::render::render_lights_halo4::screen::H4Gobo>,
    /// The last view ([`Self::set_frame_view`]): the lights' stage draws
    /// from it (their constants rebuild the world from the pixel).
    pub view: std::sync::Mutex<Option<blam_sim::render::render_view::View>>,
    /// The screen fog (stage 15), when the level has an atmosphere and its
    /// passes built.
    pub fog: Option<H4FogLayer>,
    /// The camera's cluster (`VisibleLevel::start`), for the fog's
    /// atmosphere palette entry ([`Self::set_frame_cluster`]).
    pub cluster: std::sync::Mutex<Option<(u8, u16)>>,
    /// The clusters the next frame's portal walk reached (`None`: every
    /// cluster, the all-clusters view; [`Self::set_frame_clusters`]): the
    /// fallback instance selection and the object imposters follow them.
    pub frame_clusters: std::sync::Mutex<Option<Vec<(u8, u16)>>>,
    /// Halo 4 or H2AMP ([`takes_instance_byte`]).
    pub(super) game: blam_tags::game::GameId,
    /// The decals' scene instances, all drawn in every view.
    decals: std::ops::Range<u32>,
    instance_visibility: InstanceVisibility,
    frame_instance_imposters: std::sync::Mutex<Option<(View, InstanceSelection)>>,
    /// The decorators' winds and clock: the camera's BSP picks the wind.
    pub decorator_wind: Option<Arc<crate::decorators::decorators_halo4::H4DecoratorWind>>,
    /// One block a decorator set, for the loading pass
    /// ([`H4DecoratorsBuilt::preload`](crate::decorators::decorators_halo4::H4DecoratorsBuilt)).
    pub(super) decorator_preload: Vec<(u32, bool)>,
    /// The decorator blocks' baked spheres
    /// ([`H4DecoratorsBuilt::spheres`](crate::decorators::decorators_halo4::H4DecoratorsBuilt)).
    pub(crate) decorator_spheres: Vec<blam_tags::math::real_math::BoundingSphere>,
    /// What the materials' draws read beyond themselves.
    pub lighting: Arc<H4LevelLighting>,
    /// The level's camera fx, for the exposure per view (`None` without an
    /// assembly: the preview's exposure stands).
    pub camera_fx: Option<H4CameraFx>,
    pub(super) grading: LevelGrading,
    /// The lens flares and their per-view stages.
    pub flares: Option<Arc<H4LevelFlares>>,
    /// The scenario's BSP default skies, using the same indices as `skies`.
    flare_skies_by_bsp: Vec<Option<u16>>,
    /// The level's particles (W2): effect scenery and the effects at flags, drawn per view.
    pub effects: Option<crate::gpu_particle::particle_block_halo4::H4Effects>,
    /// The bloom (W1b): its chains, one per camera fx bloom, swapped per
    /// view by the camera cluster's palette entry.
    pub bloom: Option<H4BloomLayer>,
    /// The instance imposters (W8), drawn per view in stage 5 after the
    /// decorators; `None` when no imposter placed.
    pub imposters: Option<Arc<crate::structures::structure_instance_imposters_halo4::H4Imposters>>,
    /// The forward spots and their duplicates, drawn per view after the
    /// screen-space lights (stage 13).
    pub forward: Option<H4ForwardLights>,
    /// The level's water (W1c): stage 14's copy, colour and depth draws.
    pub water: Option<H4Water>,
    /// The patchy fog (W1c): explicit 56's two passes per view.
    pub patchy_fog: Option<crate::render::render_patchy_fog_halo4::H4PatchyFogLayer>,
    /// The light shafts (W1c): explicit 209/159 per view, added into the bloom's small add.
    pub light_shafts: Option<crate::sky_atm::light_shafts_halo4::H4LightShafts>,
    /// The object shadows (W1c): per view, each seen caster's generate,
    /// variance blurs and apply into the mask (stage 9).
    pub object_shadows: Option<H4ObjectShadows>,
    /// The volume fog (G-H4e): stage 10's passes per part and the queued
    /// apply, per view.
    pub volume_fog: Option<H4VolumeFog>,
    /// The shadowed screen-space spots (G-H4f): per view each one's map, then the spot (stage 13).
    pub light_shadows: Option<H4LightShadows>,
    /// The object imposters (G-H4g): per view those past their imposter
    /// distance, in stage 5 after the instance imposters.
    pub object_imposters: Option<H4ObjectImposters>,
    /// The started effects' cheap particles (H4-FX-2, `cpem` parts), drawn
    /// right after the sorted transparents (`games::halo4::level_cheap`).
    pub effect_cheap: Option<Arc<crate::effects::cheap_particle_emitters_reach::ReachLevelCheap>>,
    /// The started effects' area screen effects and the scenario's global
    /// one (H4-FX-3, `games::halo4::level_screen`): their stops add to the
    /// camera fx's per view.
    pub screen_effects: Option<blam_sim::effects::screen_effect_halo4::H4LevelScreen>,
    /// H2AMP's water volumes and underwater pass (`games::halo4::h2a_water`):
    /// with the camera in a volume, the pass replaces the transparents per
    /// view.
    pub underwater: Option<crate::render::render_water_h2a::H2aUnderwater>,
    /// The exposure surface's stage per camera fx sensitivity (H4-EXPOSURE,
    /// `games::halo4::exposure`), with the bloom.
    pub exposure_stages: Option<H4ExposureStages>,
    /// An auto level's exposure meter, made by the first measurement;
    /// `None`: the view holds the starting target.
    pub exposure_meter: std::sync::Mutex<Option<blam_sim::render::camera_fx_settings_halo4::H4ExposureMeter>>,
    pub stats: Halo4ComposeStats,
    pub notes: Vec<String>,
    pub timings: Vec<(&'static str, std::time::Duration)>,
}

/// The materials of one BSP material, by (lit technique, vertex type).
#[derive(Default)]
pub struct Built {
    resolved: Option<(Arc<Gen3Material>, String)>,
    /// The material has no ordinary pass; only instanced policy parts use it.
    shadow_only: bool,
    by_entry: HashMap<(&'static str, H4Vertex), Option<MaterialId>>,
    /// Whether its `material_shader` has flag bit 4 `is_volume_fog`.
    volume_fog: bool,
    /// Its `Transparent Shadow Policy` ([`shadow_policy_entry`]).
    policy: TransparentShadowPolicy,
}

/// The technique of entry 24, which [`ALBEDO_AS_DECAL`] draws.
pub use crate::render_methods::render_method_submit_halo4::AS_DECAL_TECHNIQUE;

/// The entry and technique a blended part of a material with `policy` draws
/// with instead of the sorted transparents, for lighting `entry`, and whether
/// that technique deviates from the game's choice (as
/// [`single_pass_technique`]'s): `render as decal (cheap)` → pass 21, entry
/// 24 ([`ALBEDO_AS_DECAL`]); `render with material (expensive)` → pass 20,
/// [`shadowed_transparent_technique`] ([`SHADOWED_TRANSPARENT`]); `none` → none, the
/// sorted list. Read by `c_structure_renderer::render_instance_part` (X
/// `0x82AA0290`, M `0x140897800`) for an instance's blended part and
/// `c_object_renderer::add_transparent_mesh_part` (X `0x83B211B0`, M
/// `0x1408F1B90`) for an object's. Both queue from the policy alone.
/// At draw time the chosen entry needs a vertex shader (`sub_14087E430`
/// and `sub_1408A6910` from `sub_1408C7CE0`). When absent, `material_submit`
/// fails and `render_mesh_part_default` reports the missing entry without
/// drawing or submitting to another list (H2AMP M `0x1408CA2E0`; Halo 4 MCC
/// tag_test `0x1408CCBA0`, Sapien `0x140C29290`).
pub fn shadow_policy_entry(policy: TransparentShadowPolicy, entry: Halo4Entry) -> Option<(EntryName, &'static str, bool)> {
    match policy {
        TransparentShadowPolicy::None => None,
        TransparentShadowPolicy::RenderAsDecal => Some((ALBEDO_AS_DECAL, AS_DECAL_TECHNIQUE, false)),
        TransparentShadowPolicy::RenderWithMaterial => {
            let (technique, deviation) = shadowed_transparent_technique(entry);
            Some((SHADOWED_TRANSPARENT, technique, deviation))
        }
    }
}

/// Build the queued entry, keeping an empty pass set if it cannot draw.
/// Dropping the part itself would give its slot to a later element.
pub(crate) fn build_shadow_policy_material(
    shaders: &mut H4Shaders,
    shader: &str,
    gen3: Arc<Gen3Material>,
    entry: (EntryName, &'static str),
    vertex: H4Vertex,
    on_failure: impl FnOnce(String),
) -> Result<H4Material, String> {
    H4Material::with_entries(shaders, shader, gen3.clone(), &[entry], &[vertex], DepthConvention::Direct, false).or_else(|why| {
        on_failure(why);
        H4Material::with_entries(shaders, shader, gen3, &[], &[vertex], DepthConvention::Direct, false)
    })
}

/// The shadowed twin of lighting `entry` (pass 20's map in
/// `select_mesh_entry_point_for_pass`, X `0x82BCE448`, M `0x1408CB840`:
/// per-pixel → 31, per-vertex → 32, probe → 33, the
/// `single_pass_shadowed_no_fog_*` techniques), with
/// [`single_pass_technique`]'s deviation for vertex-colour lighting.
pub fn shadowed_transparent_technique(entry: Halo4Entry) -> (&'static str, bool) {
    let [per_pixel, per_vertex, probe] = crate::render_methods::render_method_submit_halo4::SHADOWED_TRANSPARENT_TECHNIQUES;
    match entry {
        Halo4Entry::StaticPerVertex | Halo4Entry::StaticPerVertexAo => (per_vertex, false),
        Halo4Entry::StaticProbe => (probe, false),
        Halo4Entry::VertexColorLighting => (probe, true),
        _ => (per_pixel, false),
    }
}

/// The lit technique a part of `blend` draws with for lighting `entry`:
/// opaque parts their static entry; blended parts the single-pass twin of
/// its kind (pass 7's map: per-pixel → 21, per-vertex → 22, probe → 23,
/// 1-h4 §2.4).
pub fn lit_technique(blend: AlphaBlendMode, entry: Halo4Entry, has: &mut dyn FnMut(&str) -> bool) -> (&'static str, bool) {
    if blend == AlphaBlendMode::Opaque {
        return structure_technique(entry, has);
    }
    single_pass_technique(entry, has)
}

/// The single-pass twin of lighting `entry` a part drawn among the
/// transparents takes (pass 7's map, [`lit_technique`]'s blended choice).
pub fn single_pass_technique(entry: Halo4Entry, has: &mut dyn FnMut(&str) -> bool) -> (&'static str, bool) {
    let twin = match entry {
        Halo4Entry::StaticPerVertex | Halo4Entry::StaticPerVertexAo => "single_pass_per_vertex",
        Halo4Entry::StaticProbe | Halo4Entry::VertexColorLighting => "single_pass_single_probe",
        _ => "single_pass_per_pixel",
    };
    if has(twin) { (twin, entry == Halo4Entry::VertexColorLighting) } else { ("single_pass_single_probe", true) }
}

/// Whether `technique` reads the lightmap's UV stream (entries 2–6, 9, 10,
/// 21, 31, 34–36: `render_submit_vertex_streams`, M 0x1408AB4B0; H2AMP M
/// `0x1408A82B0`, whose mask `0x1C8022067C` holds 31,
/// `single_pass_shadowed_no_fog_per_pixel`, which pass 20 draws).
pub fn reads_lightmap_uvs(technique: &str) -> bool {
    technique.starts_with("static_per_pixel") || technique == "single_pass_per_pixel" || technique == "single_pass_shadowed_no_fog_per_pixel"
}

/// The lit clear for `level` (`level_frame::zone_set_lit_clear`, Halo 4's
/// `render_static_lighting` M 0x1408B8930 and H2AMP Sapien 0x140C71050
/// alike): its current zone set's override colour, else the game's default,
/// black on map ids 12000/12100. A single-BSP view has no zone set.
pub fn level_lit_clear(reader: &TagLoader, level: &Level, game: blam_tags::game::GameId) -> [f64; 4] {
    let zone_set = match level.selection {
        blam_sim::scenario::scenario_zone_sets::BspSelection::ZoneSet(z) => Some(usize::from(z)),
        _ => None,
    };
    scenario_lit_clear(reader, &level.scenario.path, zone_set, game)
}

/// [`level_lit_clear`] from the scenario tag at `path` and zone set
/// `zone_set`.
pub fn scenario_lit_clear(reader: &TagLoader, path: &str, zone_set: Option<usize>, game: blam_tags::game::GameId) -> [f64; 4] {
    use blam_sim::render::lighting_interface_halo4::default_lit_clear;
    use blam_sim::render::lighting_interface_halo4::zone_set_lit_clear;
    let default = default_lit_clear(game);
    let Ok(tag) = reader.load(path, "scenario", *b"scnr") else { return default };
    let root = tag.root();
    let map_id = root.read_int_any("map id").unwrap_or(0) as i32;
    let zone = zone_set.and_then(|z| elements(root, "zone sets").into_iter().nth(z));
    let override_sky = zone.filter(|z| blam_sim::tag_files::tag_fields::has_flag(*z, "flags", "override sky clear color")).and_then(|z| {
        match z.field("sky clear color").and_then(|f| f.value()) {
            Some(blam_tags::TagFieldData::RealRgbColor(c)) => Some([c.red, c.green, c.blue]),
            _ => None,
        }
    });
    zone_set_lit_clear(default, override_sky, map_id)
}

/// Whether `game`'s level draws its placed decorators: Halo 4 does, Halo 2
/// Anniversary multiplayer does not (step 5 of [`dress_halo4`]).
pub fn draws_placed_decorators(game: blam_tags::game::GameId) -> bool {
    game != blam_tags::game::GameId::Halo2Amp
}

/// What dressing a Halo 4 level needs from its host: the level's tags read
/// through the host's instance table (its open documents and read
/// recording), a loader over a tag source, and whether a bitmap reference
/// loads.
pub trait H4LevelHost {
    /// The level's tags as the engine's level readers read them.
    fn level_tags(&self, source: &LevelSource) -> BackendTags;
    /// A loader over `source`, with Game Shaders.
    fn loader(&self, source: &blam_tags::tag_file_backends::TagSource) -> TagLoader;
    /// Whether the bitmap at `path` loads from `source`.
    fn bitmap_loads(&self, source: &blam_tags::tag_file_backends::TagSource, path: &str) -> bool;
}

/// `level`'s scene with Halo 4's frame (module doc). The lead's
/// `LevelScene` carries it as `halo4`.
pub fn build_halo4_level_scene(level: &Level, source: &LevelSource, host: &dyn H4LevelHost) -> LevelScene {
    build_halo4_level_scene_through(level, source, host, &mut host.level_tags(source))
}

/// Keep the request's snapshot of open tags through assembly and drawing.
/// Reopening the loose store here used to pair edited placements with the
/// on-disk scenario's lighting, fog and performance settings.
pub(crate) fn build_halo4_level_scene_through(level: &Level, source: &LevelSource, host: &dyn H4LevelHost, provider: &mut BackendTags) -> LevelScene {
    let started = Instant::now();
    let assembly = halo4_level_assembly(level, provider);
    let assembled = started.elapsed();
    let mut out = crate::render::render_structure::build_level_scene(level);
    let mut part = dress_halo4_through(level, &mut out, source, Some(&assembly), host, provider);
    part.timings.insert(0, ("halo4 level assembly (engine)", assembled));
    part.notes.extend(assembly.warnings.iter().take(20).map(|w| format!("assembly: {w}")));
    out.halo4 = Some(part);
    out
}

/// Dress `scene` (built from `level` by `build_level_scene`) for Halo 4's
/// frame, reading tags from `source`; with H4-A's `assembly`, its BSP
/// lighting (the scenario entries' authored probe and sharpening read) and
/// the placed objects and sky lit by it.
pub fn dress_halo4(level: &Level, scene: &mut LevelScene, source: &LevelSource, assembly: Option<&Halo4LevelAssembly>, host: &dyn H4LevelHost) -> Halo4Part {
    dress_halo4_through(level, scene, source, assembly, host, &mut host.level_tags(source))
}

fn dress_halo4_through(
    level: &Level, scene: &mut LevelScene, source: &LevelSource, assembly: Option<&Halo4LevelAssembly>, host: &dyn H4LevelHost, provider: &mut BackendTags,
) -> Halo4Part {
    let mut timings = Vec::new();
    let mut started = Instant::now();
    let mut step = |name: &'static str, timings: &mut Vec<(&'static str, std::time::Duration)>| {
        timings.push((name, started.elapsed()));
        started = Instant::now();
    };
    let tag_source = source.tag_source();
    let reader = host.loader(&tag_source);
    if let Ok(scenario) = provider.read_tag_shared("scenario", &level.scenario.path) {
        if let Some(path) = scenario.root().read_tag_ref_path("performance throttles").filter(|p| !p.is_empty())
            && let Ok(throttles) = provider.read_tag_shared("performance_throttles", &path)
        {
            reader.seed(&path, "performance_throttles", *b"perf", throttles);
        }
        reader.seed(&level.scenario.path, "scenario", *b"scnr", scenario);
    }
    // Bloom also reads the raw colours and highlight settings from cfxs.
    // Use the same version as the exposure and grading selection.
    if let Some(assembly) = assembly {
        for settings in &assembly.camera_fx.tags {
            if let Ok(tag) = provider.read_reference_shared(&settings.tag) {
                reader.seed(&settings.tag.path, "camera_fx_settings", *b"cfxs", tag);
            }
        }
    }
    let mut caches = resolve_caches(&tag_source);
    let mut shaders = H4Shaders::new(&source.host, &tag_source);
    let mut notes = Vec::new();
    let mut stats = Halo4ComposeStats::default();

    // 1. Lightmaps.
    let mut bsps = HashMap::new();
    for bsp in &level.bsps {
        let lighting = assembly
            .and_then(|a| a.bsps.iter().find(|b| b.index == bsp.index))
            .map(|b| b.lighting.clone())
            .unwrap_or_else(|| halo4_bsp_lighting(bsp.index, &bsp.structure, bsp.lightmap.as_ref(), &Halo4BspEntryLighting::default()));
        stats.lightmapped_bsps += usize::from(lighting.valid);
        let mut textures = HashMap::new();
        for (slot, reference) in lighting.textures.iter().enumerate() {
            let Some(&(name, bilinear)) = LIGHTMAP_TEXTURE_NAMES.get(slot) else { continue };
            if reference.path.is_empty() {
                continue;
            }
            let kind = if [0, 1, 6, 7].contains(&slot) { InterfaceTextureKind::D2Array } else { InterfaceTextureKind::D2 };
            let sampler = if bilinear { BILINEAR_CLAMP } else { SamplerState::point_clamp() };
            // Halo 4's upload: the direction array's `dxn` is BC5_SNORM (`H4Bitmap`).
            textures.insert(name, H4Bitmap(BitmapSource { source: tag_source.clone(), path: reference.path.clone(), image: 0, kind }).texture(sampler));
        }
        bsps.insert(bsp.index, H4BspBindings { lighting, textures });
    }
    let sharpen_falloff = reader
        .load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg")
        .ok()
        .and_then(|globals| elements(globals.root(), "material textures").first().and_then(|first| first.read_tag_ref_path("material textures")))
        .filter(|path| !path.is_empty())
        .map(|path| BitmapSource { source: tag_source.clone(), path, image: 0, kind: InterfaceTextureKind::D2 }.texture(BILINEAR_CLAMP));
    if sharpen_falloff.is_none() {
        notes.push("rasterizer_globals names no lightmap falloff sharpening texture".to_owned());
    }
    step("halo4 lightmaps", &mut timings);

    // Both object and structure passes use MaterialSubmitDynamicCubemap.
    // Structure selects by origin even when a mesh is shared or the
    // instance has no cluster: H2AMP Sapien 0x140C3AA40 reads the signed
    // index at +138, whereas 0x140C3A670 → 0x140C4FF60 takes the first
    // cluster entry or NONE. Both feed 0x140C22810 → 0x140C9A500.
    let (dynamic_cubemaps, cube_warnings) = crate::render::render_objects_halo4::H4DynamicCubemaps::load(level, source, provider);
    notes.extend(cube_warnings.into_iter().map(|w| format!("dynamic cubemaps: {w}")));
    let mut reflections = vec![None; scene.scene.instances.len()];
    let mut records = vec![None; scene.scene.instances.len()];
    for (index, origin) in scene.origins.iter().enumerate() {
        let bsp = match *origin {
            InstanceOrigin::Cluster { bsp, .. } | InstanceOrigin::Instance { bsp, .. } => bsp,
            InstanceOrigin::Layer { .. } => continue,
        };
        if let Some(loaded) = level.bsps.iter().find(|b| b.index == bsp)
            && let Some(placed) = scene.scene.instances.get_mut(index)
        {
            placed.cubemap = match *origin {
                InstanceOrigin::Cluster { cluster, .. } => assembly.and_then(|a| a.bsp(bsp))
                    .and_then(|b| b.cubemaps.cluster_image(usize::from(cluster))),
                InstanceOrigin::Instance { index, .. } => loaded.structure.instances.get(usize::from(index))
                    .and_then(|i| i.cubemap_index).and_then(|n| u16::try_from(n).ok()),
                InstanceOrigin::Layer { .. } => None,
            };
            reflections[index] = dynamic_cubemaps.structure(bsp, placed.cubemap);
        }
        if let InstanceOrigin::Instance { bsp, index: instance } = *origin
            && let Some(record) = bsps.get(&bsp).and_then(|b: &H4BspBindings| b.lighting.instances.get(usize::from(instance)))
            && let Some(slot) = records.get_mut(index)
        {
            *slot = Some((bsp, *record));
        }
    }
    // 7. The camera fx at load (no camera: the scenario's, then the
    // default's), and each record's analytic light.
    let camera_fx = assembly.map(H4CameraFx::from_assembly);
    let exposure = Arc::new(camera_fx.as_ref().map_or_else(H4Exposure::preview, |fx| {
        let values = fx.values(None);
        H4Exposure::new(values.stops(), values.illum_scale())
    }));
    stats.exposure_stops_milli = (exposure.stops() * 1000.0).round() as i32;
    let analytic: Vec<_> = records
        .iter()
        .map(|record| {
            let (bsp, record) = record.as_ref()?;
            let info = assembly?.lighting_info.iter().find(|(b, _)| b == bsp).map(|(_, info)| info);
            let sun = bsps.get(bsp).and_then(|b: &H4BspBindings| b.lighting.sun);
            analytic_light_info(record.analytical_light_index, info, sun).filter(|light| !light.is_sun)
        })
        .collect();
    stats.analytic_lights = analytic.iter().flatten().count();
    let lighting = Arc::new(H4LevelLighting { bsps, reflections, instances: records, sharpen_falloff, analytic, exposure });
    // Halo 4's level throttle can turn every dynamic light off: screen-space,
    // shadowed and forward.
    let dynamic_lights = blam_sim::render::rasterizer_performance_throttles::level_dynamic_lights_enabled(&reader, &level.scenario.path);
    // 12. The forward spots (W1c, `games::halo4::forward_lights`): known
    // before the materials, which then build `midnight_spotlight` too.
    let found_spots = assembly.filter(|_| dynamic_lights).map(|a| h4_forward_spots(a.bsps.iter().flat_map(|b| b.lights.iter()), &mut notes)).unwrap_or_default();
    // A gobo whose bitmap does not load is none (the game's −1 index).
    let (found_spots, spot_gobos) = forward_gobo_textures(&found_spots, &tag_source, |path| host.bitmap_loads(&tag_source, path));
    stats.forward_gobos = spot_gobos.iter().flatten().count();
    let spots: Arc<[H4ForwardSpot]> = Arc::from(found_spots);
    let spot_gobos: Arc<[Option<crate::render_methods::render_method_submit::MaterialTexture>]> = Arc::from(spot_gobos);
    // H2AMP's level draws read `ps_textureSize` (`games::halo4::h2a_water`).
    let globals: Arc<dyn H4LevelGlobals> = crate::render::render_water_h2a::H2aLevelGlobals::wrap(
        source.game,
        H4ForwardGlobals::wrap_with_gobos(lighting.clone(), &spots, &spot_gobos),
    );

    // Each BSP instance's world sphere (the tag's), by scene index: the
    // volume fog's per-part constants (G-H4e, `games::halo4::volume_fog`).
    let spheres: HashMap<u32, blam_tags::math::real_math::BoundingSphere> = scene
        .origins
        .iter()
        .enumerate()
        .filter_map(|(index, origin)| {
            let InstanceOrigin::Instance { bsp, index: instance } = *origin else { return None };
            let info = level.bsps.iter().find(|b| b.index == bsp)?.structure.instances.get(usize::from(instance))?;
            let c = info.world_sphere_center;
            Some((index as u32, blam_tags::math::real_math::BoundingSphere { center: [c.x, c.y, c.z], radius: info.world_sphere_radius }))
        })
        .collect();
    let spheres = Arc::new(spheres);
    let fog_globals: Arc<dyn H4LevelGlobals> = Arc::new(H4VolumeFogGlobals { inner: globals.clone(), spheres: spheres.clone() });

    // 2. Materials, resolved on first use.
    let mut built: HashMap<(u8, u16), Built> = HashMap::new();
    // `instance`: the part is an instanced geometry instance's (of the
    // structure, only `render_instance_part` reads the transparent shadow
    // policy; a cluster's blended part is always a sorted transparent).
    let mut material_for = |scene: &mut LevelScene, stats: &mut Halo4ComposeStats, notes: &mut Vec<String>, bsp: u8, material: u16, entry: Halo4Entry, vertex: H4Vertex, instance: bool| -> Option<(MaterialId, PartKind, bool)> {
        let slot = built.entry((bsp, material)).or_insert_with(|| {
            stats.materials += 1;
            let reference = level.bsps.iter().find(|b| b.index == bsp).and_then(|b| b.structure.materials.get(usize::from(material)));
            // (the resolve, whether its shader is volume fog)
            let mut policy = TransparentShadowPolicy::None;
            let mut shadow_only = false;
            let resolved = reference.and_then(|reference| {
                let tag = reader.load(&reference.path, "material", *b"mat ").map_err(|error| notes.push(format!("{}: {error}", reference.path))).ok()?;
                let read = blam_tags::material::Material::from_tag(&tag);
                // `c_material::GetTransparentPolicy` (X `0x82A182C8`), which
                // `render_instance_part` reads ([`shadow_policy_entry`]).
                policy = read.transparent_shadow_policy;
                let shader = &read.shader;
                // `c_material_shader::TestShaderFlag(shader, 4)` (M
                // `render_instance_part` 0x14088D060).
                let volume_fog = !shader.is_empty()
                    && reader
                        .load(shader, "material_shader", *b"mats")
                        .is_ok_and(|tag| blam_tags::material::MaterialShader::from_tag(&tag).flags & blam_tags::material::shader_flags::IS_VOLUME_FOG != 0);
                if volume_fog {
                    // `explicit_shaders\effects\volume_fog` compiles entries
                    // 28 and 29 alone: no object pass, so `resolve_h4_material`
                    // leaves it out ("no object pass compiled"). Baked as the
                    // water's (values and textures with no pass of its own).
                    return match resolve_h4_water_material(&reader, &tag, &mut caches, Vec::new()) {
                        Ok(gen3) => Some(((Arc::new(gen3), shader.clone()), true)),
                        Err(why) => {
                            notes.push(format!("{}: volume fog material not baked: {why}", reference.path));
                            None
                        }
                    };
                }
                let resolved = resolve_h4_read_material(&reader, &tag, &read, &mut caches);
                match resolved.gen3 {
                    Some(gen3) if !shader.is_empty() => Some(((gen3, shader.clone()), false)),
                    _ => {
                        if let Some(gen3) = resolve_h4_shadow_policy_material(&reader, &tag, &read, &mut caches, false).gen3 {
                            shadow_only = true;
                            return Some(((gen3, shader.clone()), false));
                        }
                        notes.push(format!("{}: {}", reference.path, resolved.description.error.unwrap_or_else(|| "not drawn".to_owned())));
                        None
                    }
                }
            });
            if resolved.is_none() {
                stats.materials_failed += 1;
            }
            let volume_fog = resolved.as_ref().is_some_and(|(_, fog)| *fog);
            Built { resolved: resolved.map(|(resolved, _)| resolved), by_entry: HashMap::new(), volume_fog, policy, shadow_only }
        });
        let (gen3, shader) = slot.resolved.clone()?;
        if slot.volume_fog {
            // Queued by `render_instance_part` alone: an instance's part is
            // drawn by stage 10's passes 14 and 15 (entries 28 and 29), never
            // in the albedo or among the transparents; a cluster's is not
            // drawn.
            if vertex != H4Vertex::Rigid {
                stats.volume_fog_left_out += 1;
                return None;
            }
            let id = (*slot.by_entry.entry(("volume_fog", vertex)).or_insert_with(|| {
                let wanted = [(VOLUME_FOG_STENCIL, "volume_fog_stencil"), (VOLUME_FOG_DEPTH, "volume_fog_depth")];
                match H4Material::with_entries(&mut shaders, &shader, gen3.clone(), &wanted, &[vertex], DepthConvention::Direct, false) {
                    Ok(material) => {
                        let material = material.with_entry_state(VOLUME_FOG_STENCIL, &stencil_pass_state()).with_entry_state(VOLUME_FOG_DEPTH, &depth_pass_state());
                        material.set_level(fog_globals.clone());
                        stats.built += 1;
                        let id = MaterialId(scene.scene.materials.len() as u32);
                        scene.scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                        Some(id)
                    }
                    Err(why) => {
                        notes.push(format!("{shader} volume fog: {why}"));
                        None
                    }
                }
            }))?;
            return Some((id, PartKind::Transparent, false));
        }
        // A blended instance part of a material with a transparent shadow
        // policy draws on the shadowed transparents, not among the sorted
        // ones: `render as decal (cheap)` `single_pass_as_decal` into the
        // albedo (pass 21, entry 24: `ALBEDO_AS_DECAL`), `render with material
        // (expensive)` its lighting's `single_pass_shadowed_no_fog_*` into the
        // light buffer (pass 20, entries 31–33: `SHADOWED_TRANSPARENT`).
        let shadowed = if instance && gen3.blend != AlphaBlendMode::Opaque { shadow_policy_entry(slot.policy, entry) } else { None };
        if let Some((policy_entry, technique, deviation)) = shadowed {
            let id = (*slot.by_entry.entry((technique, vertex)).or_insert_with(|| {
                let material = build_shadow_policy_material(&mut shaders, &shader, gen3.clone(), (policy_entry, technique), vertex, |why| {
                    notes.push(format!("{shader} {technique}: {why}"));
                });
                match material {
                    Ok(material) => {
                        material.set_level(globals.clone());
                        stats.built += 1;
                        let id = MaterialId(scene.scene.materials.len() as u32);
                        scene.scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                        Some(id)
                    }
                    Err(why) => {
                        notes.push(format!("{shader} {technique}: {why}"));
                        None
                    }
                }
            }))?;
            let kind = if policy_entry == ALBEDO_AS_DECAL { PartKind::TransparentAsDecal } else { PartKind::ShadowedTransparent };
            return Some((id, kind, deviation));
        }
        if slot.shadow_only {
            return None;
        }
        if gen3.draws_albedo_only() {
            // No deferred or spot redraw.
            let id = (*slot.by_entry.entry(("albedo", vertex)).or_insert_with(|| {
                match H4Material::packed_albedo(&mut shaders, &shader, gen3.clone(), vertex) {
                    Ok(material) => {
                        material.set_level(globals.clone());
                        stats.built += 1;
                        let id = MaterialId(scene.scene.materials.len() as u32);
                        scene.scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                        Some(id)
                    }
                    Err(why) => {
                        notes.push(format!("{shader} packed albedo: {why}"));
                        None
                    }
                }
            }))?;
            return Some((id, PartKind::Opaque, false));
        }
        // ZAN-FOG: an instance's opaque part whose material disables the
        // atmosphere fog goes to the transparency list, through its
        // single-pass twin, and nowhere else (`render_instance_part`, X360
        // 0x82AA0290: deferred only for `IsOpaque && !IsNoFog`, queued for
        // `IsTransparent || IsNoFog`). Clusters keep their passes
        // (`render_cluster` reads no fog flag).
        let among_transparents = instance && gen3.blend == AlphaBlendMode::Opaque && gen3.h4().is_some_and(|submit| submit.draws_opaque_among_transparents());
        let (technique, deviation) = if among_transparents {
            single_pass_technique(entry, &mut |technique| shaders.has_technique(&shader, technique))
        } else {
            lit_technique(gen3.blend, entry, &mut |technique| shaders.has_technique(&shader, technique))
        };
        let kind = if gen3.blend == AlphaBlendMode::Opaque && !among_transparents { PartKind::Opaque } else { PartKind::Transparent };
        let id = (*slot.by_entry.entry((technique, vertex)).or_insert_with(|| {
            let mut wanted: Vec<(EntryName, &'static str)> = Vec::new();
            if kind == PartKind::Opaque {
                if shaders.has_technique(&shader, "albedo") {
                    wanted.push((ALBEDO, "albedo"));
                }
                wanted.push((STATIC_LIGHTING, technique));
                if !spots.is_empty() && shaders.has_technique(&shader, "midnight_spotlight") {
                    wanted.push((SPOTLIGHT, "midnight_spotlight"));
                }
            } else {
                wanted.push((TRANSPARENT, technique));
            }
            match H4Material::with_entries(&mut shaders, &shader, gen3.clone(), &wanted, &[vertex], DepthConvention::Direct, false) {
                Ok(material) => {
                    material.set_level(globals.clone());
                    stats.built += 1;
                    let id = MaterialId(scene.scene.materials.len() as u32);
                    scene.scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                    Some(id)
                }
                Err(why) => {
                    notes.push(format!("{shader} {technique}: {why}"));
                    None
                }
            }
        }))?;
        Some((id, kind, deviation))
    };

    // 3. Meshes: clusters' own, instances' by entry (or their own UVs).
    let level_layout = h4_level_layout();
    let mut variants: HashMap<(u32, &'static str), MeshId> = HashMap::new();
    for index in 0..scene.scene.instances.len() {
        let Some(origin) = scene.origins.get(index).copied() else { continue };
        let Some(instance_mesh) = scene.scene.instances.get(index).map(|instance| instance.mesh) else { continue };
        let Some(mesh_origin) = scene.meshes.get(instance_mesh.0 as usize).copied() else { continue };
        let Some(bsp) = level.bsps.iter().find(|b| b.index == mesh_origin.bsp) else { continue };
        let Some(level_mesh) = bsp.geometry.meshes.get(usize::from(mesh_origin.mesh)) else { continue };
        let lightmapped = lighting.bsps.get(&bsp.index).is_some_and(|b| b.lighting.valid);
        let (entry, vertex, uvs) = match origin {
            InstanceOrigin::Cluster { .. } => (None, H4Vertex::World, None),
            InstanceOrigin::Instance { index: instance_index, .. } => {
                let record = lighting.instances.get(index).copied().flatten().map(|(_, record)| record);
                let entry = record.map_or(Halo4Entry::VertexColorLighting, |r| r.entry);
                let uvs = bsp.lightmap.as_ref().and_then(|lm| uvs_of(lm, usize::from(instance_index)));
                (Some(entry), H4Vertex::Rigid, uvs)
            }
            InstanceOrigin::Layer { .. } => continue,
        };
        let mut parts = Vec::new();
        let mut instance_entry = None;
        for part in level_mesh.parts.iter().filter(|part| part.part_type != GeometryPartType::LightmapOnly) {
            let part_entry = entry.unwrap_or_else(|| cluster_entry(lightmapped, part.flags.per_vertex_lightmap_part));
            let Some((material, kind, deviation)) = material_for(scene, &mut stats, &mut notes, bsp.index, part.material_index, part_entry, vertex, entry.is_some()) else { continue };
            stats.deviations += usize::from(deviation);
            instance_entry.get_or_insert(part_entry);
            parts.push(crate::render::render_mesh::MeshPart {
                index_start: part.index_start,
                index_count: part.index_count,
                material,
                kind,
                // The record's plane, which the cluster and instance
                // transparents hand `add_element` (Sapien `0x140C31510`,
                // `0x140C322E0`).
                sort: part.sort_position.map(|s| crate::render::render_mesh::SortPoint {
                    position: [s.position.x, s.position.y, s.position.z],
                    farther: 0.0,
                    plane: Some(crate::render::render_mesh::SortPlane { plane: [s.plane.i, s.plane.j, s.plane.k, s.plane.d], radius: s.radius }),
                }),
            });
        }
        let own_uvs = uvs.filter(|_| instance_entry.and_then(entry_technique).is_some_and(reads_lightmap_uvs));
        let entry_key = instance_entry.and_then(entry_technique).unwrap_or("deviation");
        let cluster = matches!(origin, InstanceOrigin::Cluster { .. });
        let reuse = if own_uvs.is_some() || cluster { None } else { variants.get(&(instance_mesh.0, entry_key)).copied() };
        let mesh = match reuse {
            Some(mesh) => mesh,
            None => {
                let base = &scene.scene.meshes[instance_mesh.0 as usize].desc;
                let desc = MeshDesc {
                    layout: level_layout.clone(),
                    vertices: Arc::from(level_vertices(level_mesh, own_uvs)),
                    indices: base.indices.clone(),
                    parts,
                    streams: Vec::new(),
                    bounds: base.bounds,
                };
                stats.uv_copies += usize::from(own_uvs.is_some());
                if cluster {
                    // A cluster's mesh is its own: re-laid in place.
                    scene.scene.meshes[instance_mesh.0 as usize].desc = desc;
                    instance_mesh
                } else {
                    let id = MeshId(scene.scene.meshes.len() as u32);
                    scene.scene.meshes.push(MeshEntry { desc });
                    scene.meshes.push(mesh_origin);
                    if own_uvs.is_none() {
                        variants.insert((instance_mesh.0, entry_key), id);
                    }
                    id
                }
            }
        };
        let lighting_kind = match (instance_entry, origin) {
            (Some(Halo4Entry::StaticPerVertex | Halo4Entry::StaticPerVertexAo), InstanceOrigin::Instance { .. }) => {
                let offset = lighting.instances.get(index).copied().flatten().map_or(0, |(_, r)| r.pervertex_offset.max(0) as u32);
                InstanceLighting::PerVertex { bsp: bsp.index, offset }
            }
            (Some(Halo4Entry::StaticProbe | Halo4Entry::VertexColorLighting) | None, _) => InstanceLighting::None,
            _ => InstanceLighting::PerPixel { bsp: bsp.index },
        };
        if let Some(placed) = scene.scene.instances.get_mut(index) {
            placed.mesh = mesh;
            placed.lighting = lighting_kind;
        }
    }
    step("halo4 materials and meshes", &mut timings);
    // Only an instance's packed albedo is stamped for the single-pass
    // composite (`part_stencil_reference`).
    let has_packed_albedo = built.values().any(|slot| {
        slot.resolved.as_ref().is_some_and(|(gen3, _)| gen3.draws_albedo_only())
            && slot.by_entry.iter().any(|((_, vertex), id)| *vertex == H4Vertex::Rigid && id.is_some())
    });
    // The volume-fog materials, by id, with their resolves (each part's
    // overlap fix reads its material's constants).
    let fog_materials: HashMap<u32, Arc<Gen3Material>> = built
        .values()
        .filter(|b| b.volume_fog)
        .flat_map(|b| {
            let gen3 = b.resolved.as_ref().map(|(gen3, _)| gen3.clone());
            b.by_entry.values().flatten().filter_map(move |id| gen3.clone().map(|gen3| (id.0, gen3)))
        })
        .collect();

    // Objects and the sky, lit by H4-A's samples.
    let mut flares = None;
    // The objects' attached lights (`games::halo4::attached_lights`), drawn
    // with the Dynamic ones, each with the object it goes dark with and
    // where the level looks for it (none for one no cluster lists: a cheap
    // light, an effect's).
    let mut attached_lights = Vec::new();
    // H4-FX-AUDIT: the started effects' `gldf` cheap lights, each with its
    // camera fades (`games::halo4::attached_lights::h4_effect_cheap_lights`).
    let mut effect_cheap_lights = Vec::new();
    let mut object_shadows = None;
    // Every scenario sky's instances (a view keeps its camera BSP's default
    // sky's, [`Halo4Part::keep_visible_sky`]).
    let mut skies: Vec<(u16, std::ops::Range<u32>)> = Vec::new();
    let mut object_imposters = None;
    let mut effect_cheap = None;
    let mut screen_effects = None;
    let mut kept_objects = Arc::default();
    let mut object_reflections = H4ObjectReflections::default();
    if let Some(assembly) = assembly {
        let mut objects = halo3_level_objects(level, &Halo3ObjectInputs::default(), provider);
        object_reflections = H4ObjectReflections::place(assembly, &mut objects);
        notes.extend(objects.warnings.iter().take(20).map(|w| format!("objects: {w}")));
        // Devices at their position (built into their meshes), and the gear
        // machines turning on the clock (`halo3::device_animation`).
        let device_animations: crate::render::render_objects::DeviceAnimations =
            crate::render::render_objects::halo3_device_poses(&source.host, &tag_source, provider, &mut objects, &mut notes).into();
        let (attached, attached_counts) = blam_sim::objects::object_lights_halo4::h4_attached_lights(&objects, &reader);
        notes.push(format!("attached lights: {}", attached_counts.summary()));
        attached_lights.extend(attached.into_iter().map(|made| (Some(made.object), made.light, made.search)));
        let flags = blam_sim::scenario::structure_meta_halo4::spawned_flag_effects(&assembly.effects);
        effect_cheap_lights = blam_sim::objects::object_lights_halo4::h4_effect_cheap_lights(&objects, &flags, &reader, &source.definitions_root);
        notes.push(format!("effect cheap lights: {}", effect_cheap_lights.len()));
        // H4-FX-2: the started effects' `ligh` marker lights, drawn with the
        // attached ones (`attached_lights::h4_effect_marker_lights`).
        let marker_lights = blam_sim::objects::object_lights_halo4::h4_effect_marker_lights(&objects, &flags, &reader, &source.definitions_root);
        notes.push(format!("effect marker lights: {}", marker_lights.len()));
        attached_lights.extend(marker_lights.into_iter().map(|(object, lit)| (object, lit, None)));
        // H4-FX-3: the started effects' area screen effects (`sefc` parts)
        // and the scenario's global one (`games::halo4::level_screen`).
        screen_effects = blam_sim::effects::screen_effect_halo4::h4_level_screen(
            &objects,
            &flags,
            &reader,
            &source.definitions_root,
            &level.scenario.path,
            blam_sim::game::game_time::STILL_TIME,
        );
        notes.push(format!("area screen effects: {}", screen_effects.as_ref().map_or(0, |screen| screen.len())));
        // H4-FX-2: the started effects' cheap particles (`cpem` parts).
        {
            use blam_sim::effects::cheap_attachments_halo4::h4_cheap_hosts;
            use crate::effects::cheap_particle_emitters_reach::{CheapExposure, ReachLevelCheap};
            let hosts = h4_cheap_hosts(&objects, assembly, &flags, &host.loader(&tag_source), &source.definitions_root);
            let exposure = CheapExposure::Halo4(lighting.exposure.clone());
            // The emitters' instances join the effects layer, keeping
            // `origins` one per instance (every later `name_layer` names a
            // range only from where `origins` stands).
            let (cheap_instance, cheap_mesh) = (scene.scene.instances.len() as u32, scene.scene.meshes.len() as u32);
            effect_cheap = ReachLevelCheap::attach_hosts(&source.host, &objects, hosts, &tag_source, &mut scene.scene, lighting.exposure.stops(), blam_sim::game::game_time::STILL_TIME, exposure).map(|cheap| {
                notes.extend(cheap.notes.iter().cloned());
                Arc::new(cheap)
            });
            name_layer(scene, EFFECTS_LAYER, cheap_instance..scene.scene.instances.len() as u32, cheap_mesh);
        }
        let mut lights = level_object_lights(&objects, &assembly.object_lights);
        let sky_light = lights.len() as u32;
        lights.push(H4PassLight::sky());
        let mut builder = H4ObjectMeshes::new(&source.host, &tag_source, &mut shaders);
        builder.spotlight = !spots.is_empty();
        let layer = 1u16;
        let first_mesh = scene.scene.meshes.len() as u32;
        let first_instance = scene.scene.instances.len() as u32;
        let placed = {
            let mut build = |s: &mut Scene, m: &Halo3ObjectModel, r: &RegionMask, pose: Option<&[[f32; 4]]>| -> Vec<(MeshId, [f32; 12])> { builder.build_posed(s, m, r, pose) };
            halo3_place_object_meshes(&mut scene.scene, &objects, &mut build)
        };
        crate::render::render_objects::sort_turning_devices(&mut scene.scene, placed.instances.clone(), &device_animations, builder.sort_nodes());
        // The placed cloth, stepped on the level's clock (`effects::cloth`):
        // Halo 4's records (each vertex's alpha and second UV from the
        // cloth's own preview, `h4_vertex_extra`, by the run's preview
        // indices), the node indices 64 bytes in.
        scene.cloth = crate::objects::cloth::LevelCloth::of_placed(
            &source.host,
            &tag_source,
            level.scenario.game,
            &placed.cloth,
            &scene.scene,
            u64::from(crate::render_methods::render_method_submit_halo4::H4_SKINNED_STRIDE),
            64,
            |spare, preview| {
                use crate::render::views::object_view_halo4::H4VertexExtra;
                use crate::render::views::object_view_halo4::h4_skinned_vertices_with;
                use crate::render::views::object_view_halo4::h4_vertex_extra;
                let preview = Arc::clone(preview);
                Box::new(move |vertices, origins| h4_skinned_vertices_with(vertices, &|i| origins.get(i).map_or(H4VertexExtra::NONE, |&o| h4_vertex_extra(&preview, o as usize)), spare))
            },
            &mut notes,
        );
        stats.objects = placed.instances.len();
        let (added, follow) = add_skies(level, provider, &mut scene.scene, &mut builder, sky_light, &mut notes);
        skies = added;
        stats.sky = scene.scene.instances.len() - first_instance as usize - stats.objects;
        // SHIELD-CAMO: the objects' shields at rest (a started effect's
        // `shit` part, or the object's own `render always` one), in the
        // transparents (`games::halo4::level_shield`).
        let level_shields = crate::render::render_objects_halo4::shield_impact::place_h4_level_shields(
            &mut scene.scene,
            &objects,
            &mut builder,
            &host.loader(&tag_source),
            crate::render::views::render_player_view_halo4::TRANSPARENT,
        );
        notes.extend(level_shields.notes.iter().map(|note| format!("shields: {note}")));
        name_layer(scene, layer, first_instance..scene.scene.instances.len() as u32, first_mesh);
        let object_lighting: Arc<dyn H4LevelGlobals> = crate::render::render_water_h2a::H2aLevelGlobals::wrap(
            source.game,
            H4ForwardGlobals::wrap_with_gobos(
                Arc::new(H4ExposedGlobals { inner: Arc::new(H4ObjectLighting { lights, sharpen_falloff: lighting.sharpen_falloff.clone(), change_colors: level_object_change_colors(&objects), dynamic_cubemaps }), exposure: lighting.exposure.clone() }),
                &spots,
                &spot_gobos,
            ),
        );
        builder.finish(&object_lighting);
        if device_animations.iter().any(Option::is_some) {
            builder.set_device_animations(&device_animations);
        }
        // Each object's function values, a turning gear's on the clock (as
        // Halo 3's level objects: `Halo3LevelObjectState`).
        builder.set_level_objects(&crate::render_methods::render_method_submit::Halo3LevelObjectState::of_animated(&objects, &device_animations));
        if !follow.is_empty() {
            builder.set_sky_follow(&Arc::new(follow));
        }
        level_shields.set_level(&object_lighting);
        (stats.object_materials, stats.object_materials_failed) = builder.counts();
        stats.lit_objects = assembly.object_lights.iter().filter(|l| l.sample.is_some()).count();
        notes.extend(builder.notes.iter().take(20).cloned());
        step("halo4 objects and sky", &mut timings);
        // 5c. Object imposters (G-H4g, `games::halo4::object_imposters`):
        // each object whose `.model` keeps its `impo` after the postprocess,
        // drawn per view in stage 5 past its imposter render distance; every
        // object's model instances take the Halo 4 model alpha as their fade.
        {
            let mut model_instances: HashMap<PickId, Vec<u32>> = HashMap::new();
            for i in placed.instances {
                model_instances.entry(scene.scene.instances[i as usize].pick).or_default().push(i);
            }
            let to_impose: Vec<H4ObjectToImpose> = objects
                .objects
                .iter()
                .enumerate()
                .filter_map(|(k, object)| {
                    let (Some(instance), Some(model)) = (objects.instance(k), object.model) else { return None };
                    let model = objects.models.get(model as usize)?;
                    let definition = object.definition.and_then(|d| objects.definitions.get(d as usize)).map(|d| (blam_sim::tag_files::reference_group_name(&d.tag).to_owned(), d.tag.path.clone()));
                    let permutations = (0..model.regions.len())
                        .map(|r| match object.permutations.get(r) {
                            Some(Some(index)) => Some(usize::from(*index)),
                            Some(None) => None,
                            None => Some(0),
                        })
                        .collect();
                    Some(H4ObjectToImpose {
                        object: k as u32,
                        sphere: object.sphere,
                        definition,
                        render_model: model.render_model.clone(),
                        permutations,
                        change_colors: object.change_colors,
                        pick: objects.instances.get(instance as usize)?.pick,
                        light: object.light,
                    })
                })
                .collect();
            let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
            let (mut made, built) = h4_object_imposters_layer(
                &mut scene.scene,
                &to_impose,
                &model_instances,
                &tag_source,
                &mut shaders,
                &object_lighting,
                // The level throttle's `object fade modifier` as tag_test uses it.
                blam_sim::render::rasterizer_performance_throttles::level_throttle_real(&reader, &level.scenario.path, "object fade modifier").unwrap_or(1.0),
                &mut notes,
            );
            name_layer(scene, OBJECT_IMPOSTER_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
            notes.push(format!("object imposters: {built:?}"));
            (stats.object_imposters, stats.object_imposters_cleared) = (built.drawn, built.cleared);
            made.hidden = objects.hidden.clone();
            object_imposters = (!made.entries.is_empty()).then_some(made);
            step("halo4 object imposters", &mut timings);
        }
        // 17. Object shadows (W1c, `games::halo4::shadows`): stage 9, each
        // casting root's depth mirrors and apply box.
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let (made, built) = h4_object_shadows_layer(&mut scene.scene, &objects, Some(Arc::clone(&device_animations)), &assembly.object_lights);
        name_layer(scene, SHADOW_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
        notes.extend(built.notes.iter().cloned());
        (stats.shadow_casters, stats.shadow_casters_drawn, stats.shadow_mirrors) = (built.casters, built.drawn, built.mirrors);
        object_shadows = (built.drawn > 0).then_some(made);
        step("halo4 object shadows", &mut timings);

        // 9. Lens flares: native H4 reflections for the level's emitters.
        let sources = h4_level_flare_sources(level, &objects, &assembly.lens_flares, &assembly.effects, provider, &reader);
        notes.extend(sources.warnings.into_iter().take(20).map(|w| format!("flares: {w}")));
        stats.flare_sources = sources.sources.len();
        kept_objects = Arc::new(objects);
        if !sources.sources.is_empty() {
            let (first_instance, first_mesh) = (scene.scene.instances.len() as u32, scene.scene.meshes.len() as u32);
            let result = crate::render::render_stages::TargetRef::Frame(frame_targets().len() as u32);
            if let Some(made) = H4LevelFlares::attach(sources.sources, kept_objects.clone(), &mut scene.scene, result, &mut notes) {
                name_layer(scene, FLARE_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
                stats.flares = made.reflections();
                flares = Some(Arc::new(made));
            }
        }
        step("halo4 lens flares", &mut timings);
    }

    // The clusters that list each light: the lighting infos', then the
    // objects'. A view draws the listed ones its walk collects.
    let info_lights: Vec<&Halo4DynamicLight> = assembly.filter(|_| dynamic_lights).map(|a| a.bsps.iter().flat_map(|b| b.lights.iter()).collect()).unwrap_or_default();
    let locate = |point: [f32; 3]| cluster_at(level, point);
    let light_searches: Vec<Option<LightSearch>> = info_lights
        .iter()
        .map(|light| Some(dynamic_light_search(light, &locate)))
        .chain(attached_lights.iter().map(|(_, _, search)| *search))
        .collect();
    let light_lists = LightPartition::of_level(level, light_searches.iter().copied());
    let listing = |index: usize| light_searches[index].map(|_| H4LightListing::new(&light_lists, index)).unwrap_or_default();

    // 12. The forward spots' duplicates: every structure, instance and object
    // instance each spot reaches, placed again for it.
    let mut forward = None;
    if !spots.is_empty() {
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let mut made = h4_forward_layer(&mut scene.scene, &spots);
        made.stand_ins.follow(&kept_objects.hidden);
        // The lights `h4_forward_spots` kept, in its order.
        made.listings = info_lights.iter().enumerate().filter(|(_, light)| H4ForwardSpot::of(light).is_some()).map(|(index, _)| listing(index)).collect();
        name_layer(scene, FORWARD_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
        stats.forward_spots = made.reached.iter().filter(|r| !r.is_empty()).count();
        stats.forward_duplicates = made.duplicates();
        if stats.forward_spots < spots.len() {
            notes.push(format!("{} of {} forward spots reach no drawn instance", spots.len() - stats.forward_spots, spots.len()));
        }
        forward = Some(made);
        step("halo4 forward spots", &mut timings);
    }

    // Dynamic `stli` lights (stage 13): one material each on their quad,
    // those that add first.
    let mut lights_quad = None;
    let mut object_lights = Vec::new();
    let mut light_shadows = None;
    let mut gobos = Vec::new();
    if assembly.is_some() && dynamic_lights {
        let mut built: Vec<H4ScreenLight> = Vec::new();
        for (index, &light) in info_lights.iter().enumerate() {
            let Some(lit) = dynamic_lit_light(light) else {
                stats.lights_left_out += 1;
                continue;
            };
            // A gobo whose bitmap does not load is none (the game's −1 index).
            let gobo = H4Gobo::of(light, &tag_source, |path| host.bitmap_loads(&tag_source, path));
            // A shadowed screen-space spot reads its map (G-H4f, `games::halo4::light_shadows`).
            let shadow = if light.definition.shadows { H4LightShadow::of(light, gobo_aspect(&reader, light)) } else { None };
            match H4ScreenLight::new(&mut shaders, &reader, lit, shadowed_technique(light, gobo.is_some(), shadow.is_some())) {
                Ok(made) => {
                    stats.gobos += usize::from(gobo.is_some());
                    built.push(made.with_exposure(lighting.exposure.clone()).with_gobo(gobo).with_shadow(shadow).listed(light_searches[index], listing(index)));
                }
                Err(why) => {
                    stats.lights_left_out += 1;
                    notes.push(format!("light {}: {why}", light.instance));
                }
            }
        }
        let first_attached = info_lights.len();
        for (index, (object, lit, search)) in (first_attached..).zip(attached_lights) {
            let technique = lit.first.technique();
            match H4ScreenLight::new(&mut shaders, &reader, lit.first, technique) {
                Ok(made) => built.push(made.with_exposure(lighting.exposure.clone()).with_relight(lit.live).with_owner(object, &kept_objects.hidden).listed(search, listing(index))),
                Err(why) => {
                    stats.lights_left_out += 1;
                    notes.push(format!("attached light: {why}"));
                }
            }
        }
        for (object, lit, fades) in effect_cheap_lights {
            let technique = lit.first.technique();
            match H4ScreenLight::new(&mut shaders, &reader, lit.first, technique) {
                Ok(made) => built.push(made.with_exposure(lighting.exposure.clone()).with_relight(lit.live).with_cheap_fades(fades).with_owner(object, &kept_objects.hidden)),
                Err(why) => {
                    stats.lights_left_out += 1;
                    notes.push(format!("effect cheap light: {why}"));
                }
            }
        }
        built.sort_by_key(H4ScreenLight::subtracts);
        gobos.extend(built.iter().filter_map(|light| light.gobo().cloned()));
        // Shadowed spots (G-H4f): each on its own quad, drawn after its map.
        let (shadowed, built): (Vec<H4ScreenLight>, Vec<H4ScreenLight>) = built.into_iter().partition(|light| light.shadow().is_some());
        if !shadowed.is_empty() {
            let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
            let (mut made, report) = h4_light_shadows_layer(&mut scene.scene, shadowed);
            made.stand_ins.follow(&kept_objects.hidden);
            name_layer(scene, LIGHT_SHADOW_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
            notes.push(format!("light shadows: {report:?}"));
            stats.shadowed_lights = report.lights;
            light_shadows = Some(made);
        }
        stats.lights = built.len();
        if !built.is_empty() {
            let first = scene.scene.materials.len() as u32;
            let ids: Vec<MaterialId> = (0..built.len() as u32).map(|k| MaterialId(first + k)).collect();
            for (&material, light) in ids.iter().zip(built) {
                let light = Arc::new(light);
                if light.owner().is_some() {
                    object_lights.push((material, light.clone()));
                }
                scene.scene.materials.push(MaterialEntry { passes: light });
            }
            let mesh = MeshId(scene.scene.meshes.len() as u32);
            scene.scene.meshes.push(MeshEntry { desc: screen_quad(&ids) });
            scene.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: 0, layer: Some(2) });
            lights_quad = Some(scene.scene.instances.len() as u32);
            scene.scene.instances.push(screen_instance(mesh));
            scene.origins.push(InstanceOrigin::Layer { layer: 2, pick: PickId::NONE });
        }
        step("halo4 dynamic lights", &mut timings);
    }

    // 13. Water (W1c, `games::halo4::water`): stage 14, after the lights,
    // before the screen fog and the transparents.
    let water = {
        let mut warnings = Vec::new();
        let found = blam_sim::geometry::water_halo4::halo4_water_load(provider, level, &mut warnings);
        notes.extend(warnings.into_iter().take(20).map(|w| format!("water: {w}")));
        let path = |bsp: u8, material: u16| level.bsps.iter().find(|b| b.index == bsp).and_then(|b| b.structure.materials.get(usize::from(material))).map(|m| m.path.clone());
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let globals: Arc<dyn H4LevelGlobals> = lighting.clone();
        let (made, built) = h4_water_layer(&mut scene.scene, &found, &path, &tag_source, &mut shaders, Some(&globals));
        name_layer(scene, WATER_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
        notes.extend(built.notes.iter().take(20).cloned());
        (stats.water_parts, stats.water_triangles, stats.water_left_out) = (built.parts, built.triangles, built.left_out);
        step("halo4 water", &mut timings);
        (built.parts > 0).then_some(made)
    };

    // The screen fog (stage 15): explicit `screen_atmospheric_fog`, found by
    // its path among `rasterizer_globals`' explicit shaders.
    let mut fog = None;
    if let Some(assembly) = assembly {
        let index = reader.load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg").ok().and_then(|globals| {
            elements(globals.root(), "explicit shaders").iter().position(|entry| {
                entry.read_tag_ref_path("explicit pixel shader").is_some_and(|path| path.to_ascii_lowercase().ends_with("postprocess\\screen_atmospheric_fog"))
            })
        });
        match index {
            Some(index) => {
                let mut passes = Vec::new();
                for (entry, technique) in FOG_PASSES {
                    match H4FogPass::new(&mut shaders, &tag_source, index, entry, technique) {
                        Ok(pass) => passes.push(Arc::new(pass.with_exposure(lighting.exposure.clone()))),
                        Err(why) => notes.push(format!("screen fog technique {technique}: {why}")),
                    }
                }
                if !passes.is_empty() {
                    let first = scene.scene.materials.len() as u32;
                    let ids: Vec<MaterialId> = (0..passes.len() as u32).map(|k| MaterialId(first + k)).collect();
                    scene.scene.materials.extend(passes.iter().map(|pass| MaterialEntry { passes: pass.clone() }));
                    let mesh = MeshId(scene.scene.meshes.len() as u32);
                    scene.scene.meshes.push(MeshEntry { desc: fog_quad(&ids) });
                    scene.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: 0, layer: Some(3) });
                    let quad = scene.scene.instances.len() as u32;
                    scene.scene.instances.push(screen_instance(mesh));
                    scene.origins.push(InstanceOrigin::Layer { layer: 3, pick: PickId::NONE });
                    let sun = assembly.bsps.iter().find_map(|b| b.lighting.sun);
                    stats.fog_passes = passes.len();
                    let atmosphere_index = assembly.bsps.iter().map(|b| (b.index, b.atmosphere.clone())).collect();
                    fog = Some(H4FogLayer { atmosphere: assembly.atmosphere.clone(), sun, atmosphere_index, quad, passes });
                }
            }
            None => notes.push("rasterizer_globals names no screen_atmospheric_fog".to_owned()),
        }
        step("halo4 screen fog", &mut timings);
    }

    // The atmosphere's per-view extras (patchy fog, volume fog, shafts),
    // read once for the volume fog and step 16.
    let fog_level = assembly.map(|assembly| {
        let fog_level = Arc::new(blam_sim::sky_atm::patchy_fog_halo4::halo4_patchy_fog_load(provider, &assembly.atmosphere));
        notes.extend(fog_level.warnings.iter().take(10).map(|w| format!("patchy fog: {w}")));
        fog_level
    });

    // 18. Volume fog (G-H4e, `games::halo4::volume_fog`): every instance
    // with a volume-fog part, its overlap fix on its own quad, and the
    // apply (explicit 25); drawn per view in stage 10 and queued among the
    // transparents.
    let mut volume_fog = None;
    if let (Some(assembly), Some(fog_level)) = (assembly, fog_level.as_ref())
        && !fog_materials.is_empty()
    {
        let fog_instances: Vec<u32> = (0..scene.scene.instances.len() as u32)
            .filter(|&index| {
                let mesh = scene.scene.instances[index as usize].mesh;
                scene.scene.meshes.get(mesh.0 as usize).is_some_and(|m| m.desc.parts.iter().any(|part| fog_materials.contains_key(&part.material.0)))
            })
            .collect();
        stats.volume_fog_parts = fog_instances.len();
        let made = H4VolumeFogFixPass::new(&mut shaders, &tag_source).and_then(|fix| Ok((Arc::new(fix), Arc::new(H4VolumeFogApply::new(&mut shaders, &tag_source)?))));
        match made {
            Ok((fix, apply)) if !fog_instances.is_empty() => {
                let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
                let add_quad = |scene: &mut LevelScene, passes: Arc<dyn crate::render_methods::render_method_submit::MaterialPasses>| -> u32 {
                    let material = MaterialId(scene.scene.materials.len() as u32);
                    scene.scene.materials.push(MaterialEntry { passes });
                    let mesh = MeshId(scene.scene.meshes.len() as u32);
                    scene.scene.meshes.push(MeshEntry { desc: fog_quad(&[material]) });
                    let quad = scene.scene.instances.len() as u32;
                    scene.scene.instances.push(screen_instance(mesh));
                    quad
                };
                let mut parts = Vec::with_capacity(fog_instances.len());
                for index in fog_instances {
                    let placed = &scene.scene.instances[index as usize];
                    let desc = &scene.scene.meshes[placed.mesh.0 as usize].desc;
                    let bounds = desc.bounds.transformed(&placed.transform);
                    let gen3 = desc.parts.iter().find_map(|part| fog_materials.get(&part.material.0)).cloned();
                    let (Some(gen3), Some(sphere)) = (gen3, spheres.get(&index).copied()) else { continue };
                    let fix_quad = add_quad(scene, Arc::new(H4VolumeFogFix::new(&fix, gen3, sphere, lighting.exposure.clone())));
                    parts.push(H4VolumeFogPart { instance: index, sphere, bounds, fix_quad });
                }
                let apply_quad = add_quad(scene, apply.clone());
                // The apply in the sorted transparents (`QueueVolumeFog`):
                // a quad per depth mode, at the view's nearest part
                // distance, in the atmosphere globals' sort layer.
                let sorted = {
                    use crate::render::render_transparents::SortedEntry;
                    use crate::render::render_transparents::ViewSorted;
                    use crate::render::views::render_player_view_halo4::TRANSPARENT;
                    use crate::sky_atm::volume_fog_halo4::VOLUME_FOG_APPLY;
                    use crate::sky_atm::volume_fog_halo4::VOLUME_FOG_APPLY_UNTESTED;
                    use crate::sky_atm::volume_fog_halo4::VolumeFogSorted;
                    let layer = crate::render_methods::render_method_submit::SortLayer(match fog_level.globals.as_ref().map_or(0, |g| g.transparent_sort_layer) {
                        layer @ 1..=3 => layer as u8,
                        _ => 2,
                    });
                    let mut quad_for = |own| {
                        let mut sorted = ViewSorted::new(apply.clone(), [0.0; 3], 0.0);
                        // Queued with its plane at the nearest part's
                        // distance (Sapien `0x140C70460`'s call for
                        // `0x140C732F0`, `apply_volume_fog`).
                        sorted.plane = true;
                        sorted.layer = Some(layer);
                        sorted.entry = Some(SortedEntry { sorted: TRANSPARENT, own });
                        sorted.set_shown(false);
                        let sorted = Arc::new(sorted);
                        let quad = add_quad(scene, sorted.clone());
                        let mesh = scene.scene.instances[quad as usize].mesh.0 as usize;
                        scene.scene.meshes[mesh].desc.parts[0].kind = PartKind::Transparent;
                        scene.scene.instances[quad as usize].tags = DrawableTags::PATCHY_FOG;
                        (quad, sorted)
                    };
                    let (tested_quad, tested) = quad_for(VOLUME_FOG_APPLY);
                    let (untested_quad, untested) = quad_for(VOLUME_FOG_APPLY_UNTESTED);
                    VolumeFogSorted { tested_quad, untested_quad, tested, untested }
                };
                name_layer(scene, VOLUME_FOG_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
                let atmosphere_index = assembly.bsps.iter().map(|b| (b.index, b.atmosphere.clone())).collect();
                let suns = assembly.bsps.iter().filter_map(|b| b.lighting.sun.map(|sun| (b.index, sun))).collect();
                let mut fog = H4VolumeFog::new(parts, apply, apply_quad, fog_level.clone(), assembly.atmosphere.clone(), atmosphere_index, suns);
                fog.sorted = Some(sorted);
                volume_fog = Some(fog);
            }
            Ok(_) => {}
            Err(why) => notes.push(format!("volume fog (explicit 25): {why}")),
        }
        step("halo4 volume fog", &mut timings);
    }

    // 5. Decorators (stage 5) and the single-pass composite (stage 12).
    // H2AMP draws no placed decorators: its `render_decorators` (MCC Sapien
    // 0x140BEC5C0, halo2a_tag_test 0x1408F6A60) keeps no per-cluster loop
    // and draws only Sapien's decorator-brush overlay (explicit 240, the
    // byte only the brush's setter 0x140BEC1B0 writes), so the level view
    // draws none ([`draws_placed_decorators`]).
    let mut layers = Vec::new();
    let mut stipple_added = false;
    let mut decorator_wind_held = None;
    let mut decorator_preload = Vec::new();
    let mut decorator_spheres = Vec::new();
    if let Some(assembly) = assembly
        && !draws_placed_decorators(source.game)
    {
        stats.decorators_not_drawn = assembly.decorators.bsps.iter().map(|b| b.placed).sum();
    }
    if let Some(assembly) = assembly
        && draws_placed_decorators(source.game)
        && assembly.decorators.bsps.iter().any(|b| b.placed > 0)
    {
        let mut warnings = Vec::new();
        let tree = blam_sim::scenario::scenario_level_assembly_halo4::scenario_layers(provider, level, &mut warnings);
        notes.extend(warnings.into_iter().map(|w| format!("decorators: {w}")));
        let inputs = blam_sim::decorators::decorator_bake_halo4::halo4_decorator_inputs_load(provider, &tree);
        drop(tree);
        let definitions: Vec<_> = inputs.sets.iter().map(|set| (set.set.clone(), set.definition.clone())).collect();
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let sun_of = |bsp: u8| lighting.bsps.get(&bsp).and_then(|b| b.lighting.sun);
        let throttle = blam_sim::decorators::decorators_halo4::decorator_throttle(&reader, level);
        let wind = Arc::new(decorator_wind(&reader, &tag_source, level));
        stats.decorator_throttle_milli = (throttle * 1000.0) as i32;
        let built = h4_decorators_layer(&mut scene.scene, &assembly.decorators.bsps, &definitions, provider, &tag_source, &mut shaders, &sun_of, throttle, &wind, &lighting.exposure);
        decorator_wind_held = Some(wind);
        name_layer(scene, 4, first_instance..scene.scene.instances.len() as u32, first_mesh);
        stats.decorator_blocks = built.blocks;
        stats.decorator_instances = built.instances;
        stats.decorator_blocks_left_out = built.left_out;
        decorator_preload = built.preload;
        decorator_spheres = built.spheres;
        notes.extend(built.notes.into_iter().take(20));
        if built.blocks > 0 {
            // `rasterizer_stipple_initialize`'s pattern first (explicit 45).
            stipple_added = add_stipple(scene, &mut shaders, &tag_source, &mut layers, &mut notes);
            layers.push((H4Slot::Decorators, decorator_stage()));
        }
        step("halo4 decorators", &mut timings);
    }
    if stats.decorator_blocks > 0 || has_packed_albedo {
        add_single_pass_composite(scene, &mut shaders, &tag_source, &mut layers, &mut stats, &mut notes);
    }

    // 15. Decals (W1c, `games::halo4::decals`): the scenario's, projected at
    // load (`structure_runtime_decals_halo4`), drawn in the albedo stage or
    // after the lighting by their definition's flag.
    let mut decal_instances = std::ops::Range::default();
    if assembly.is_some() {
        let (inputs, decals) = blam_sim::structures::structure_runtime_decals_halo4::halo4_decals_load(provider, level);
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let built = crate::effects::decals_halo4::h4_decals_layer(&mut scene.scene, &decals, &inputs, &tag_source, &mut shaders, &lighting.exposure);
        decal_instances = first_instance..scene.scene.instances.len() as u32;
        name_layer(scene, DECALS_LAYER, decal_instances.clone(), first_mesh);
        stats.decals = built.decals;
        stats.decals_left_out = built.left_out;
        notes.extend(decals.warnings.iter().take(10).map(|w| format!("decals: {w}")));
        notes.extend(built.notes.iter().take(20).cloned());
        notes.push(format!("decals: {:?}", decals.counts));
        layers.extend(built.stages());
        step("halo4 decals", &mut timings);
    }

    // 5b. Instance imposters (stage 5, after the decorators: W8's layer;
    // `c_imposter_renderer::render_instances`, M `0x1408A2AD0`). The build
    // runs at the BSP connect (`structure_bsp_build_instance_imposter_
    // resources`, X `0x8322D708`) for a BSP with instance groups and an
    // `instance imposters` tag; stage 12 moves what mode 9 stamped into the
    // light, so the composite is added here when the decorators did not.
    let mut imposters_held = None;
    let instance_visibility;
    {
        use crate::structures::structure_instance_imposters_halo4::h4_imposters_layer;
        use crate::structures::structure_instance_imposters_reach::apply_instance_fades;
        use blam_sim::structures::structure_instance_imposters_reach::instance_imposters_load;
        let found = instance_imposters_load(provider, level);
        // MCC's instance LOD: the level throttle's `IO fade modifier`
        // (`mcc_instance_lod_modifier`).
        let lod = {
            use crate::structures::structure_instance_imposters_reach::HALO4_TAG_IO_FADE_MODIFIER;
            use crate::structures::structure_instance_imposters_reach::mcc_instance_lod_modifier;
            let tag = blam_sim::render::rasterizer_performance_throttles::level_throttle_real(&reader, &level.scenario.path, "IO fade modifier");
            mcc_instance_lod_modifier(blam_sim::structures::structure_instance_imposters_reach::ImposterRules::Halo4, tag.unwrap_or(HALO4_TAG_IO_FADE_MODIFIER))
        };
        let faded = apply_instance_fades(&mut scene.scene, &scene.origins, level, &found, lod);
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let (mut imposters, built) = h4_imposters_layer(&mut scene.scene, &found, &tag_source, &mut shaders);
        imposters.selection.lod = Some(lod);
        imposters.selection.group_unscaled_by_view = true;
        // Preserve the own-cluster link for BSPs the group collector cannot use.
        let linked = imposters.selection.link_clusters(&scene.scene, &scene.origins);
        instance_visibility = InstanceVisibility::load(provider, level, scene, &found, &imposters, lod);
        name_layer(scene, IMPOSTER_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
        notes.extend(built.notes.iter().take(20).cloned());
        notes.push(format!("imposters: {:?}; {faded} instance fades from the build; {linked} imposters linked to their instances' clusters", built.placed));
        stats.imposters = built.placed.imposters;
        if built.placed.imposters > 0 {
            if !stats.single_pass_composite {
                add_single_pass_composite(scene, &mut shaders, &tag_source, &mut layers, &mut stats, &mut notes);
            }
            imposters_held = Some(Arc::new(imposters));
        }
        step("halo4 instance imposters", &mut timings);
    }
    if !stipple_added && (assembly.is_some() || instance_visibility.stipple_meshes().next().is_some()) {
        // MCC seeds the pattern independently of decorators (H2AMP tag_test
        // 0x1408B37A2): any object, one an editor adds later too, dissolves
        // over it. Keep whole BSP imposters if explicit 45 is unavailable.
        stipple_added = add_stipple(scene, &mut shaders, &tag_source, &mut layers, &mut notes);
    }
    if object_imposters.is_some() {
        // The object imposters stipple against the pattern (mode 20) and
        // stamp bit 7 for stage 12, as the decorators do: both are added
        // when the decorators did not add them.
        if !stats.single_pass_composite {
            add_single_pass_composite(scene, &mut shaders, &tag_source, &mut layers, &mut stats, &mut notes);
        }
        if !stipple_added {
            notes.push("object imposters draw with no stipple pattern: only whole imposters pass mode 20".to_owned());
        }
    }

    // 6. Light cones, among the transparents.
    if let Some(assembly) = assembly
        && !assembly.light_cones.is_empty()
    {
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let built = h4_light_cones_layer(&mut scene.scene, &assembly.light_cones, &reader, &mut shaders, &lighting.exposure);
        name_layer(scene, 5, first_instance..scene.scene.instances.len() as u32, first_mesh);
        stats.light_cones = built.cones;
        stats.light_cones_left_out = built.left_out;
        notes.extend(built.notes.into_iter().take(20));
        step("halo4 light cones", &mut timings);
    }

    // 10. Particles (W2): effect scenery and the flagged effects, drawn in
    // the sorted transparents (`SORTED_TRANSPARENTS_SELECT`).
    let mut effects = None;
    if let Some(assembly) = assembly {
        let (first_mesh, first_instance) = (scene.scene.meshes.len() as u32, scene.scene.instances.len() as u32);
        let view = crate::render::render_structure::starting_camera(&scene.scene).view([1280, 720]);
        let globals: Arc<dyn H4LevelGlobals> = lighting.clone();
        effects = crate::gpu_particle::particle_block_halo4::h4_effects_layer((level, &kept_objects.live), assembly, source, &mut scene.scene, &mut shaders, &view, Some(&globals));
        name_layer(scene, EFFECTS_LAYER, first_instance..scene.scene.instances.len() as u32, first_mesh);
        {
            use crate::effects::particle_emitter::PARTICLE_ENTRY;
            use crate::render::render_transparents::SortedEntry;
            use crate::render::render_transparents::sort_effects;
            use crate::render::views::render_player_view_halo4::TRANSPARENT;
            sort_effects(&mut scene.scene, first_instance, SortedEntry { sorted: TRANSPARENT, own: PARTICLE_ENTRY }, 1, |_, tags| tags.intersects(DrawableTags::PARTICLES));
        }
        if let Some(fx) = &effects {
            notes.extend(fx.notes.iter().take(20).cloned());
            notes.push(format!("particles: {:?}", fx.counts));
        }
        step("halo4 particles", &mut timings);
    }

    // 4. The screen quad, its composite, and the frame.
    let grading = LevelGrading::load(&reader, source.game, camera_fx.as_ref(), screen_effects.as_ref(), &mut notes);
    let fxaa = blam_sim::render::rasterizer_performance_throttles::level_fxaa_enabled(&reader, &level.scenario.path);
    stats.filmic = grading.filmic_enabled();
    // 11. Bloom (W1b): its seven surfaces after the frame's and the
    // flares' targets; the composite adds its result.
    let bloom_base = (frame_targets().len() + usize::from(flares.is_some())) as u32;
    let bloom = camera_fx.as_ref().map(|fx| {
        // H2AMP's bloom has no resolution scale (`H4BloomSettings::for_engine`).
        let load = halo4_bloom_settings(&reader, fx, None).for_engine(source.game);
        let entries: Vec<H4BloomSettings> = (0..fx.in_use.palette.len()).map(|entry| halo4_bloom_settings(&reader, fx, Some(entry)).for_engine(source.game)).collect();
        H4BloomLayer::for_palette(bloom_base, load, &entries, &grading.intensities())
    });
    stats.bloom_chains = bloom.as_ref().map_or(0, |b| b.chains.len());
    // 16. Patchy fog and light shafts (W1c): explicit 56 and 209 on screen
    // quads, their surfaces after the bloom's.
    let mut patchy_fog = None;
    let mut light_shafts = None;
    let mut atmosphere_targets = Vec::new();
    let mut shaft_shaders = Vec::new();
    if let (Some(assembly), Some(fog_level)) = (assembly, fog_level) {
        use crate::sky_atm::light_shafts_halo4::H4LightShafts;
        use crate::sky_atm::light_shafts_halo4::H4ShaftPass;
        use crate::sky_atm::light_shafts_halo4::ShaftPassKind;
        use crate::sky_atm::light_shafts_halo4::shaft_targets;
        use crate::sky_atm::light_shafts_halo4::shafted_add_shaders;
        use crate::render::render_patchy_fog_halo4::H4PatchyFogLayer;
        use crate::render::render_patchy_fog_halo4::H4PatchyPass;
        use crate::render::render_patchy_fog_halo4::PATCHY_APPLY;
        use crate::render::render_patchy_fog_halo4::PATCHY_PREPASS;
        use crate::render::render_patchy_fog_halo4::patchy_targets;
        use crate::render::render_stages::TargetRef;
        let atmosphere_index: Vec<(u8, Vec<Option<u16>>)> = assembly.bsps.iter().map(|b| (b.index, b.atmosphere.clone())).collect();
        let suns: crate::render::render_patchy_fog_halo4::BspSuns = assembly.bsps.iter().filter_map(|b| b.lighting.sun.map(|sun| (b.index, sun))).collect();
        let mut next_target = bloom_base + if bloom.is_some() { bloom_targets().len() as u32 } else { 0 };
        let add_quad = |scene: &mut LevelScene, entries: Vec<MaterialEntry>, layer: u16| -> u32 {
            let first = scene.scene.materials.len() as u32;
            let ids: Vec<MaterialId> = (0..entries.len() as u32).map(|k| MaterialId(first + k)).collect();
            scene.scene.materials.extend(entries);
            let mesh = MeshId(scene.scene.meshes.len() as u32);
            scene.scene.meshes.push(MeshEntry { desc: fog_quad(&ids) });
            scene.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: 0, layer: Some(layer) });
            let quad = scene.scene.instances.len() as u32;
            scene.scene.instances.push(screen_instance(mesh));
            scene.origins.push(InstanceOrigin::Layer { layer, pick: PickId::NONE });
            quad
        };
        if let Some(bitmap) = fog_level.globals.as_ref().and_then(|g| g.fog_bitmap.as_ref())
            && fog_level.extras.iter().any(|e| e.patchy.sheet_density > 0.0)
            && blam_sim::render::rasterizer_performance_throttles::level_patchy_fog_enabled(&reader, &level.scenario.path)
        {
            let buffers = [TargetRef::Frame(next_target), TargetRef::Frame(next_target + 1)];
            let sampler = SamplerState { filter: crate::rasterizer::rasterizer_sampler_state_cache::Filter::Bilinear, ..SamplerState::wrap() };
            let noise = BitmapSource { source: tag_source.clone(), path: bitmap.path.clone(), image: 0, kind: InterfaceTextureKind::D2 }.texture(sampler);
            let made = H4PatchyPass::new(&mut shaders, &tag_source, PATCHY_PREPASS, "albedo", noise.clone(), buffers)
                .and_then(|prepass| Ok((prepass, H4PatchyPass::new(&mut shaders, &tag_source, PATCHY_APPLY, "_default", noise, buffers)?)));
            match made {
                Ok((prepass, apply)) => {
                    let prepass = Arc::new(prepass.with_exposure(lighting.exposure.clone()));
                    let apply = Arc::new(apply.with_exposure(lighting.exposure.clone()));
                    let quad = add_quad(scene, vec![MaterialEntry { passes: prepass.clone() }], PATCHY_LAYER);
                    // The apply on a quad of its own in the sorted
                    // transparents, `Transparent sort distance` ahead of
                    // each view (its sort point: the instance's origin).
                    let globals = fog_level.globals.as_ref();
                    let mut sorted_apply = crate::render::render_transparents::ViewSorted::new(apply.clone(), [0.0; 3], globals.map_or(0.0, |g| g.transparent_sort_distance));
                    // Queued with its plane (Sapien `0x140C70460`'s call
                    // for `0x140C728B0`, `patchy_fog`).
                    sorted_apply.plane = true;
                    sorted_apply.layer = Some(crate::render_methods::render_method_submit::SortLayer(match globals.map_or(0, |g| g.transparent_sort_layer) {
                        layer @ 1..=3 => layer as u8,
                        _ => 2,
                    }));
                    sorted_apply.entry = Some(crate::render::render_transparents::SortedEntry {
                        sorted: crate::render::views::render_player_view_halo4::TRANSPARENT,
                        own: PATCHY_APPLY,
                    });
                    let sort = Arc::new(sorted_apply);
                    let sorted = add_quad(scene, vec![MaterialEntry { passes: sort.clone() }], PATCHY_LAYER);
                    {
                        let mesh = scene.scene.instances[sorted as usize].mesh.0 as usize;
                        scene.scene.meshes[mesh].desc.parts[0].kind = PartKind::Transparent;
                        scene.scene.instances[sorted as usize].tags = DrawableTags::PATCHY_FOG;
                    }
                    patchy_fog = Some(H4PatchyFogLayer {
                        level: fog_level.clone(),
                        atmosphere: assembly.atmosphere.clone(),
                        atmosphere_index: atmosphere_index.clone(),
                        suns: suns.clone(),
                        quad,
                        prepass,
                        apply,
                        buffers,
                        state: std::sync::Mutex::new(Default::default()),
                        sorted,
                        sort,
                        pending_dt: std::sync::Mutex::new(0.0),
                    });
                    atmosphere_targets.extend(patchy_targets());
                    next_target += 2;
                    stats.patchy_fog = true;
                }
                Err(why) => notes.push(format!("patchy fog (explicit 56): {why}")),
            }
        }
        if let Some(bloom_layer) = bloom.as_ref()
            // The final admission test uses absolute luminance after blending.
            && fog_level.extras.iter().any(|e| e.shaft.tint != [0.0; 3])
            && blam_sim::render::rasterizer_performance_throttles::level_light_shafts_enabled(&reader, &level.scenario.path)
        {
            let base = next_target;
            let made: Result<Vec<Arc<H4ShaftPass>>, String> = [ShaftPassKind::Extract, ShaftPassKind::Downsample, ShaftPassKind::March]
                .into_iter()
                .map(|kind| H4ShaftPass::new(&mut shaders, &tag_source, kind, base).map(|pass| Arc::new(pass.with_exposure(lighting.exposure.clone()))))
                .collect();
            match made.map(<[Arc<H4ShaftPass>; 3]>::try_from) {
                Ok(Ok(passes)) => {
                    let quad = add_quad(scene, passes.iter().map(|p| MaterialEntry { passes: p.clone() }).collect(), SHAFT_LAYER);
                    light_shafts = Some(H4LightShafts { level: fog_level, atmosphere: assembly.atmosphere.clone(), atmosphere_index, suns, quad, passes, base });
                    // Keep the preferred formats here. This scene can outlive
                    // the device on which it first draws.
                    atmosphere_targets.extend(shaft_targets(source.game));
                    shaft_shaders = shafted_add_shaders(bloom_layer);
                    stats.light_shafts = true;
                }
                Ok(Err(_)) => notes.push("light shafts: not three passes".to_owned()),
                Err(why) => notes.push(format!("light shafts (explicit 209/159): {why}")),
            }
        }
        step("halo4 patchy fog and light shafts", &mut timings);
    }
    let settings = H4CompositeSettings::new(&Gen3ScreenSettings::default(), None).for_engine(source.game);
    let composite = Arc::new(H4Composite::for_level(&settings, None, bloom.as_ref().map(|_| bloom_result(bloom_base)), fxaa));
    let composite_id = MaterialId(scene.scene.materials.len() as u32);
    scene.scene.materials.push(MaterialEntry { passes: composite });
    let quad = MeshId(scene.scene.meshes.len() as u32);
    scene.scene.meshes.push(MeshEntry { desc: screen_quad(&[composite_id]) });
    scene.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: 0, layer: Some(0) });
    let screen = scene.scene.instances.len() as u32;
    scene.scene.instances.push(screen_instance(quad));
    scene.origins.push(InstanceOrigin::Layer { layer: 0, pick: crate::render::render_instance::PickId::NONE });
    // The zone set's lit clear (`level_lit_clear`) and the game's shadow-mask clear.
    let mut frame = crate::render::views::render_player_view_halo4::with_engine_clears(
        h4_level_frame(screen, level_lit_clear(&reader, level, source.game), layers),
        source.game,
    );
    if effect_cheap.is_some() {
        // H4-FX-2: the cheap particles right after the sorted transparents
        // (`c_player_view::render`, M 0x1408B63C0: "cheap particles render"
        // follows `render_transparents`), into the light.
        let at = frame.stages.iter().position(|s| s.name == "transparents").map_or(frame.stages.len(), |i| i + 1);
        frame.stages.insert(at, crate::effects::cheap_particle_emitters_reach::cheap_stage());
    }
    if let Some(flares) = &flares {
        frame.targets.push(H4LevelFlares::target());
        frame.shaders.extend(flares.shaders());
    }
    if let Some(bloom) = &bloom {
        // Stage 18's bloom, after the flares (inserted per view before the
        // first bloom stage), before the composite.
        frame.targets.extend(bloom_targets());
        let at = frame.stages.iter().position(|s| s.name == "composite").unwrap_or(frame.stages.len());
        for (k, stage) in bloom.chain(None).stages.iter().enumerate() {
            frame.stages.insert(at + k, stage.clone());
        }
        frame.shaders.extend(bloom.shaders());
    }
    // The patchy buffers then the shaft surfaces, after the bloom's (the
    // bases `next_target` gave them), before the water's copy.
    frame.targets.extend(atmosphere_targets);
    frame.shaders.extend(shaft_shaders);
    if let Some(water) = &water {
        // Stage 14: the pre-water accumulation copied (`tex_ldr_buffer`),
        // the water over the read-only depth, then its depth; before
        // `render_transparents` (the sky's sort first: the screen fog is
        // inserted per view before it, so after the water, as M
        // 0x1408B63C0 orders them).
        let copy = frame.targets.len() as u32;
        frame.targets.push(water_scene_copy_target());
        water.set_scene_copy(copy);
        let at = render_transparents_at(&frame.stages);
        for (k, (_, stage)) in water.stages().into_iter().enumerate() {
            frame.stages.insert(at + k, stage);
        }
    }
    // H2AMP's underwater pass (`render_water` A 0x14089DFD0 → A 0x14089DD90):
    // its quad, material and copy target; per view, [`Halo4Part::frame_now`]
    // splices it in when the camera is in a water volume.
    let underwater = if source.game == blam_tags::game::GameId::Halo2Amp {
        use crate::render::render_water_h2a::H2aUnderwater;
        use crate::render::render_water_h2a::H2aUnderwaterPass;
        use blam_sim::physics::water_physics_h2a::read_water_volumes;
        use crate::render::render_water_h2a::underwater_copy_target;
        use crate::render::render_water_h2a::underwater_quad;
        let volumes = read_water_volumes(&reader, &level.scenario.path);
        if volumes.is_empty() {
            None
        } else {
            match H2aUnderwaterPass::new(&mut shaders, &tag_source, lighting.exposure.clone()) {
                Ok(pass) => {
                    let pass = Arc::new(pass);
                    pass.set_copy(frame.targets.len() as u32);
                    frame.targets.push(underwater_copy_target());
                    let material = MaterialId(scene.scene.materials.len() as u32);
                    scene.scene.materials.push(MaterialEntry { passes: pass.clone() });
                    let mesh = MeshId(scene.scene.meshes.len() as u32);
                    scene.scene.meshes.push(MeshEntry { desc: underwater_quad(material) });
                    scene.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: 0, layer: Some(0) });
                    let quad = scene.scene.instances.len() as u32;
                    scene.scene.instances.push(screen_instance(mesh));
                    scene.origins.push(InstanceOrigin::Layer { layer: 0, pick: crate::render::render_instance::PickId::NONE });
                    Some(H2aUnderwater { volumes: Arc::from(volumes), pass, quad })
                }
                Err(why) => {
                    notes.push(format!("underwater pass not built: {why}"));
                    None
                }
            }
        }
    } else {
        None
    };
    if let Some(shadows) = &object_shadows {
        // The depth map and the two variance targets, after the frame's.
        shadows.set_base(frame.targets.len() as u32);
        frame.targets.extend(H4ObjectShadows::targets());
        frame.shaders.extend(shadows.shaders());
    }
    if let Some(shadowed) = &light_shadows {
        // The light shadow map (`shadow_1`, 512²), every shadowed spot's in turn.
        shadowed.set_base(frame.targets.len() as u32);
        frame.targets.extend(H4LightShadows::targets());
    }
    if let Some(fog) = &volume_fog {
        // Surfaces 57–59, and the downsample and blur passes.
        fog.set_base(frame.targets.len() as u32);
        frame.targets.extend(volume_fog_targets());
        frame.shaders.extend(volume_fog_shaders());
    }
    // H4-EXPOSURE: the exposure surface (`downsample_generate`: 35 from the
    // mini right after the bloom's second gaussian), its 1 × 1 target last.
    let exposure_stages = match (&bloom, &camera_fx) {
        (Some(_), Some(fx)) => {
            use crate::render::screen_postprocess_halo4::bloom_mini;
            use crate::render::screen_postprocess_halo4::exposure::h4_exposure_stage;
            use crate::render::render_stages::TargetRef;
            let target = TargetRef::Frame(frame.targets.len() as u32);
            frame.targets.push(crate::render::render_stages::TargetDesc {
                name: crate::render::views::render_player_view::EXPOSURE_TARGET_NAME,
                format: wgpu::TextureFormat::Rgba16Float,
                size: Some([1, 1]),
            });
            let mut stages = H4ExposureStages { stages: Vec::new(), by_entry: Vec::new() };
            let add = |sensitivity: f32, stages: &mut H4ExposureStages, frame: &mut FrameDesc| -> usize {
                if let Some(known) = stages.stages.iter().position(|(s, _)| *s == sensitivity) {
                    return known;
                }
                let (stage, shader) = h4_exposure_stage(sensitivity, bloom_mini(bloom_base), target);
                frame.shaders.push(shader);
                stages.stages.push((sensitivity, stage));
                stages.stages.len() - 1
            };
            add(fx.values_of(None).exposure_sensitivity, &mut stages, &mut frame);
            for entry in 0..fx.in_use.palette.len() {
                let k = add(fx.values_of(Some(entry)).exposure_sensitivity, &mut stages, &mut frame);
                stages.by_entry.push(k);
            }
            let at = frame.stages.iter().position(|s| s.name == "halo4 bloom mini").map_or(frame.stages.len(), |i| i + 1);
            frame.stages.insert(at, stages.stages[0].1.clone());
            Some(stages)
        }
        _ => None,
    };
    // Sapien H2AMP 0x140C4A1C6 and Halo 4 0x140C4BC50 redirect the
    // ordinary composite to a UNORM surface. Its alpha is FXAA's luma.
    grading.bind(&mut frame, None, None, None, bloom.as_ref());
    if fxaa {
        crate::render::screen_postprocess_halo4::fxaa::append(&mut frame);
    }
    // The albedo draws' mode 16 reference: the structure's (M 0x14088BAD0).
    for stage in frame.stages.iter_mut().filter(|s| s.name == "albedo") {
        stage.stencil_reference = crate::decorators::decorators_halo4::ALBEDO_STENCIL_REFERENCE;
    }
    step("halo4 frame", &mut timings);
    if stats.deviations > 0 {
        notes.push(format!("{} parts draw static_probe under the default lighting (vertex_color_lighting, or a technique the shader lacks)", stats.deviations));
    }
    notes.push("not composed yet: forward and directional light shadows (none in the kit), dynamic object shadows".to_owned());
    Halo4Part {
        objects: kept_objects,
        object_reflections,
        frame,
        lights_quad,
        object_lights,
        light_lists,
        edited: EditSlot::default(),
        gobos,
        view: std::sync::Mutex::new(None),
        fog,
        cluster: std::sync::Mutex::new(None),
        frame_clusters: std::sync::Mutex::new(None),
        game: source.game,
        decals: decal_instances,
        instance_visibility,
        frame_instance_imposters: std::sync::Mutex::new(None),
        decorator_wind: decorator_wind_held,
        decorator_preload,
        decorator_spheres,
        lighting,
        camera_fx,
        grading,
        flares,
        flare_skies_by_bsp: level.scenario.bsps.iter().map(|bsp| bsp.default_sky).collect(),
        effects,
        bloom,
        imposters: imposters_held,
        forward,
        water,
        patchy_fog,
        light_shafts,
        object_shadows,
        volume_fog,
        light_shadows,
        object_imposters,
        effect_cheap,
        screen_effects,
        underwater,
        exposure_stages,
        exposure_meter: std::sync::Mutex::new(None),
        skies,
        stats,
        notes,
        timings,
    }
}

impl Halo4Part {
    /// A camera update happens once per level frame, independently of
    /// additional passes used to warm the view or meter its exposure.
    pub(crate) fn update_grading(&self, eye: [f32; 3], elapsed: f32) {
        let cluster = self.cluster.lock().ok().and_then(|held| *held);
        let entry = self.camera_fx.as_ref().and_then(|fx| fx.entry_index(cluster));
        self.grading.update(entry, eye, elapsed);
        if self.screen_effects.is_some() {
            self.set_view_exposure();
        }
    }

    /// Keep in `visible` only the sky Halo 4 draws from the camera's
    /// cluster `start`: `collect_objects_and_lights_from_regions` (the 360's
    /// 0x82b13b94) adds `ScenarioSkyObjectsHelper::GetSkyObjectFromBspIndex`
    /// of the collection's cluster's BSP (0x83299688): a script override
    /// (none run here), else the scenario's `structure bsps[bsp].default
    /// sky` where it names a sky, else none.
    pub fn keep_visible_sky(&self, level: &Level, visible: &mut crate::render::render_visibility::VisibleSet, start: Option<(u8, u16)>) {
        let count = level.scenario.skies.len();
        let sky = start
            .and_then(|(bsp, _)| level.scenario.bsps.get(usize::from(bsp)))
            .and_then(|bsp| bsp.default_sky)
            .filter(|&sky| usize::from(sky) < count);
        crate::render::render_sky::keep_visible_sky(visible, &self.skies, sky);
    }

    /// The view the next frame draws from (the lead calls it where the
    /// level's visible set is made each frame).
    pub fn set_frame_view(&self, view: blam_sim::render::render_view::View) {
        if let Ok(mut held) = self.view.lock() {
            *held = Some(view);
        }
        self.set_view_exposure();
        if let Some(wind) = &self.decorator_wind
            && let Ok(mut held) = wind.view.lock()
        {
            *held = Some(view);
        }
    }

    /// The cluster the camera stands in (BSP, cluster), `None` outside every
    /// leaf: the lead calls it beside [`Self::set_frame_view`].
    pub fn set_frame_cluster(&self, cluster: Option<(u8, u16)>) {
        if let Ok(mut held) = self.cluster.lock() {
            *held = cluster;
        }
        self.set_view_exposure();
        if let Some(wind) = &self.decorator_wind
            && let Ok(mut bsp) = wind.camera_bsp.lock()
        {
            *bsp = cluster.map(|(bsp, _)| bsp);
        }
    }

    /// The clusters the next frame's portal walk reached (`None`: every
    /// cluster): the lead calls it beside [`Self::set_frame_cluster`].
    pub fn set_frame_clusters(&self, clusters: Option<Vec<(u8, u16)>>) {
        if let Ok(mut held) = self.frame_clusters.lock() {
            *held = clusters;
        }
    }

    /// Apply the same per-view group result to BSP meshes and their stage-5
    /// imposters. All Clusters and a view without a seed have no usable region.
    pub(crate) fn collect_instance_visibility(&self, view: &View, region: Option<(&blam_sim::visibility::visibility_collection::VisibilityRegion, &mut VisibleSet)>) {
        let mut held = self.frame_instance_imposters.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *held = region.and_then(|(region, visible)| self.instance_visibility.apply(region, view, visible)).map(|set| (*view, set));
    }

    #[cfg(test)]
    pub(crate) fn expected_card(&self, region: &blam_sim::visibility::visibility_collection::VisibilityRegion, view: &View, entry: &crate::structures::structure_instance_imposters_reach::ImposterEntry) -> Option<bool> {
        self.instance_visibility.expected_card(region, view, entry.bsp, entry.imposter.group, entry.imposter.instance)
    }

    /// The shared exposure for the held cluster's camera fx and the held
    /// view's area screen effects (`setup_camera_fx_parameters(boost −
    /// deboost)`: `level_screen::h4_view_exposure`). The last step of the
    /// visible set runs it again, once the hidden objects are known.
    pub(crate) fn set_view_exposure(&self) {
        let Some(fx) = &self.camera_fx else { return };
        let cluster = self.cluster.lock().ok().and_then(|held| *held);
        let mut values = fx.values(cluster);
        // An auto level's metered exposure (H4-EXPOSURE).
        if values.exposure.auto {
            values.metered = self.exposure_meter.lock().ok().and_then(|meter| meter.as_ref().map(|m| m.exposure));
        }
        let view = self.view.lock().ok().and_then(|held| *held);
        let stops = match (&self.screen_effects, view) {
            (Some(screen), Some(view)) => screen.sample_after(&view, self.grading.elapsed()).0.stops(),
            _ => 0.0,
        };
        let (stops, illum) = blam_sim::effects::screen_effect_halo4::h4_view_exposure(&values, stops);
        self.lighting.exposure.set(stops, illum);
    }

    /// The held cluster's exposure parameter and its movement, when it
    /// meters (auto, with an exposure surface).
    fn metered_exposure(&self) -> Option<(blam_sim::render::camera_fx_settings::Exposure, blam_sim::render::camera_fx_settings_halo4::H4ExposureRule)> {
        let fx = self.camera_fx.as_ref().filter(|_| self.exposure_stages.is_some())?;
        let cluster = self.cluster.lock().ok().and_then(|held| *held);
        let entry = fx.entry_index(cluster);
        let exposure = fx.values_of(entry).exposure;
        exposure.auto.then(|| (exposure, fx.exposure_rule(entry)))
    }

    /// A live view's exposure update, once a frame: one
    /// `calculate_new_value` per exposure surface read back since the last
    /// frame (`measured`, oldest first). Nothing for a fixed level.
    pub fn meter_exposure(&self, measured: &[f32]) {
        let Some((exposure, rule)) = self.metered_exposure() else { return };
        if let Ok(mut meter) = self.exposure_meter.lock() {
            meter.get_or_insert_with(Default::default).step(&exposure, rule, measured);
        }
        self.set_view_exposure();
    }

    /// Before the view is first shown (FIRST-FRAME): the settle's search
    /// over live read-backs instead of the game's adaptation
    /// (`H4ExposureMeter::snap`). Whether the view may show (a fixed level
    /// always may).
    pub fn snap_exposure(&self, measured: &[f32]) -> bool {
        let Some((exposure, _)) = self.metered_exposure() else { return true };
        let settled = match self.exposure_meter.lock() {
            Ok(mut meter) => {
                let meter = meter.get_or_insert_with(Default::default);
                meter.snap(&exposure, measured);
                meter.settled
            }
            Err(_) => true,
        };
        self.set_view_exposure();
        settled
    }

    /// Settle an auto level's exposure for a still view
    /// (`H4ExposureMeter::settle`): `measure(e)` draws the view with the
    /// meter at `e` and reads its exposure surface. The settled stops;
    /// `None` for a fixed level.
    #[cfg(any(test, feature = "test-support"))]
    pub fn settle_exposure(&self, mut measure: impl FnMut(f32) -> Option<f32>) -> Option<f32> {
        use blam_sim::render::camera_fx_settings_halo4::H4ExposureMeter;
        let (exposure, _) = self.metered_exposure()?;
        let mut meter = self.exposure_meter.lock().ok()?.take().unwrap_or_default();
        let settled = meter.settle(&exposure, |e| {
            if let Ok(mut held) = self.exposure_meter.lock() {
                *held = Some(H4ExposureMeter::at(e));
            }
            self.set_view_exposure();
            measure(e)
        });
        if let Ok(mut held) = self.exposure_meter.lock() {
            *held = Some(meter);
        }
        self.set_view_exposure();
        Some(settled)
    }

    /// Add to the frame's visible set what draws beyond the walk's
    /// instances: every decal, and in the sorted transparents the effects
    /// (every set: they carry no cluster) and patchy fog's apply quad.
    pub fn add_frame_drawables(&self, visible: &mut crate::render::render_visibility::VisibleSet) {
        crate::effects::decals_halo4::draw_every_decal(visible, self.decals.clone());
        let mut add = |instance: u32| {
            if !visible.instances.iter().any(|&(i, _)| i == instance) {
                visible.instances.push((instance, 1.0));
            }
        };
        if let Some(fx) = &self.effects {
            for (instance, _) in fx.instances() {
                add(instance);
            }
        }
        if let Some(cheap) = &self.effect_cheap {
            for &instance in &cheap.instances {
                add(instance);
            }
        }
        if let Some(patchy) = &self.patchy_fog {
            add(patchy.sorted);
        }
        if let Some(sorted) = self.volume_fog.as_ref().and_then(|fog| fog.sorted.as_ref()) {
            add(sorted.tested_quad);
            add(sorted.untested_quad);
        }
    }

    pub(super) fn stipple_meshes(&self) -> impl Iterator<Item = u32> + '_ {
        self.instance_visibility.stipple_meshes()
    }

    /// The frame with the per-view stages: the Dynamic lights after static
    /// lighting (stage 13), drawn from the last view over their own quad.
    pub fn frame_now(&self) -> FrameDesc {
        let view = self.view.lock().ok().and_then(|held| *held);
        let Some(view) = view else { return self.frame.clone() };
        let mut frame = self.frame.clone();
        let edited = self.edited.get();
        let (object_shadows, light_shadows, forward) = match &edited {
            Some(edited) => (&edited.object_shadows, &edited.light_shadows, &edited.forward),
            None => (&self.object_shadows, &self.light_shadows, &self.forward),
        };
        if let Some(shadows) = object_shadows {
            // Stage 9: after the mask's clear, before the fog volumes and
            // static lighting (`render_fullscreen_shadow_buffer`, M 0x1408B8210).
            let at = frame.stages.iter().position(|s| s.name == "shadow mask").map_or(frame.stages.len(), |i| i + 1);
            for (k, stage) in shadows.stages(&view).into_iter().enumerate() {
                frame.stages.insert(at + k, stage);
            }
        }
        let cluster_now = self.cluster.lock().ok().and_then(|held| *held);
        let crate::sky_atm::volume_fog_halo4::VolumeFogStages { volumes: fog_volumes, apply: fog_apply, .. } =
            self.volume_fog.as_ref().map(|fog| fog.stages(&view, cluster_now)).unwrap_or_default();
        if !fog_volumes.is_empty() {
            // Stage 10: after the shadow mask (and its casters), before
            // static lighting (`RenderFogVolumes`, M 0x1408B5310).
            let at = frame.stages.iter().position(|s| s.name == "static lighting").unwrap_or(frame.stages.len());
            for (k, stage) in fog_volumes.into_iter().enumerate() {
                frame.stages.insert(at + k, stage);
            }
        }
        let collected = self.frame_instance_imposters.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let selection = collected.as_ref().filter(|(camera, _)| *camera == view).map(|(_, selection)| selection);
        // A fading instance's mesh draws under its byte whether or not an
        // imposter draws with it.
        let stippled = h4_instance_stipple_enabled(&frame, self.imposters.is_some());
        let stipple_bytes = selection.filter(|selection| stippled && !selection.stipple_bytes.is_empty()).map(|selection| Arc::new(selection.stipple_bytes.clone()));
        if let Some(bytes) = &stipple_bytes {
            stipple_instances(&mut frame, bytes, self.game);
        }
        if let Some(imposters) = &self.imposters {
            // Stage 5, after the decorators and before the albedo (the
            // single-pass slot keeps the order given: M 0x1408B63C0).
            let at = frame.stages.iter().position(|s| s.name == "albedo").unwrap_or(frame.stages.len());
            let clusters = self.frame_clusters.lock().ok().and_then(|held| held.clone());
            if let Some(selection) = selection {
                let visible = selection.imposters_in(imposters, &view, clusters.as_deref());
                if !visible.is_empty() {
                    let mut stage = crate::structures::structure_instance_imposters_halo4::h4_imposter_stage(&view, visible);
                    if let Some(bytes) = stipple_bytes {
                        stage.kind = StageKind::H4InstanceStipple { bytes, inverted: true };
                    }
                    frame.stages.insert(at, stage);
                }
            } else {
                for (k, (_, stage)) in imposters.stages_in(&view, clusters.as_deref()).into_iter().enumerate() {
                    frame.stages.insert(at + k, stage);
                }
            }
        }
        // Only those whose object the walk reached (`H4ObjectImposters::visible_in`).
        let clusters = self.frame_clusters.lock().ok().and_then(|held| held.clone());
        if let Some(stage) = self.object_imposters.as_ref().and_then(|imposters| imposters.stage_in(&view, clusters.as_deref())) {
            // Stage 5, pass 7: after the instance imposters
            // (`c_imposter_renderer::render`, M 0x1408A2900), before the albedo.
            let at = frame.stages.iter().position(|s| s.name == "instance imposters").map(|i| i + 1).or_else(|| frame.stages.iter().position(|s| s.name == "albedo")).unwrap_or(frame.stages.len());
            frame.stages.insert(at, stage);
        }
        if let Some(quad) = self.lights_quad {
            let at = screen_lights_at(&frame.stages);
            frame.stages.insert(at, lights_stage(quad, view));
        }
        if let Some(shadowed) = light_shadows {
            // Stage 13: each shadowed spot's map just before it (`RenderSpotlight`,
            // M 0x1408DEFC0), after the lights that need none.
            let at = frame.stages.iter().position(|s| s.name == "dynamic lights").map_or_else(|| screen_lights_at(&frame.stages), |i| i + 1);
            for (k, stage) in shadowed.stages(&view).into_iter().enumerate() {
                frame.stages.insert(at + k, stage);
            }
        }
        if let Some(stage) = forward.as_ref().and_then(|forward| forward.stage(view)) {
            // `MidnightLightParfait::Render` draws each light in its list,
            // screen-space or forward, in one loop (stage 13).
            let at = frame.stages.iter().position(|s| s.name == "dynamic lights").map_or_else(|| screen_lights_at(&frame.stages), |i| i + 1);
            frame.stages.insert(at, stage);
        }
        if let Some(fog) = &self.fog {
            // Stage 15, before `render_transparents` and so before the
            // sky's sort, which reads the fog table.
            let cluster = self.cluster.lock().ok().and_then(|held| *held);
            let at = render_transparents_at(&frame.stages);
            for (k, stage) in fog.stages(view, cluster).into_iter().enumerate() {
                frame.stages.insert(at + k, stage);
            }
        }
        // The particles (W2) and patchy fog's apply draw in the sorted
        // transparents, from the frame's visible set
        // ([`Self::add_frame_drawables`]).
        if let Some(patchy) = &self.patchy_fog {
            // The sheets pass, before the sorted list (the apply's sort
            // point follows the view here).
            let cluster = self.cluster.lock().ok().and_then(|held| *held);
            let at = frame.stages.iter().position(|s| s.name == "transparents").unwrap_or(frame.stages.len());
            for (k, stage) in patchy.stages(view, cluster).into_iter().enumerate() {
                frame.stages.insert(at + k, stage);
            }
        }
        if let Some(apply) = fog_apply {
            // Only without the sorted quads (`VolumeFogSorted`), which
            // draw it in the sorted transparents at its nearest distance.
            let at = frame.stages.iter().position(|s| s.name == "transparents").unwrap_or(frame.stages.len());
            frame.stages.insert(at, apply);
        }
        let entry = self.camera_fx.as_ref().and_then(|fx| fx.entry_index(cluster_now));
        if let Some(bloom) = &self.bloom {
            swap_bloom(&mut frame.stages, bloom.chain(entry));
        }
        self.grading.bind(&mut frame, entry, Some(&view), self.screen_effects.as_ref(), self.bloom.as_ref());
        if let Some(exposure) = &self.exposure_stages {
            // The camera cluster's sensitivity.
            let chosen = exposure.stage(entry).clone();
            if let Some(stage) = frame.stages.iter_mut().find(|s| s.name == crate::render::screen_postprocess_halo4::exposure::H4_EXPOSURE_STAGE) {
                *stage = chosen;
            }
        }
        if let Some(flares) = &self.flares {
            // Stage 17, after the transparents and before the bloom and
            // composite.
            let at = frame.stages.iter().position(|s| is_bloom_stage(s.name) || s.name == "composite").unwrap_or(frame.stages.len());
            let sky = cluster_now.and_then(|(bsp, _)| self.flare_skies_by_bsp.get(usize::from(bsp)).copied().flatten());
            frame.stages.insert(at, flares.stage(view, sky, &self.lighting.exposure));
        }
        // With the Fog layer hidden (Sapien's `render_atmosphere_fog 0`:
        // `sample_atmosphere`, A 0x140888EF0, then leaves the view's
        // parameters zeroed, so `RenderLightShaftBuffer`'s shaft weight
        // +364 is 0 and the small add takes no shafts), no shafts.
        if let Some(shafts) = self.light_shafts.as_ref().filter(|_| !self.lighting.exposure.fog_hidden()) {
            // H2AMP Sapien 0x140C4ADF5 → 0x140C4AE5A → 0x140C4AEF8:
            // the curve has written 21. The extract reads 12, not 16,
            // and the small add consumes the shafts in the blur chain.
            let made = shafts.stages(view, cluster_now);
            if !made.is_empty() {
                use crate::sky_atm::light_shafts_halo4::bloom_settings_of;
                use crate::sky_atm::light_shafts_halo4::shaft_result;
                use crate::sky_atm::light_shafts_halo4::shafted_small_add;
                if let Some(bloom) = &self.bloom {
                    shafted_small_add(&mut frame.stages, &bloom_settings_of(bloom, entry), shaft_result(shafts.base));
                }
                let at = frame.stages.iter().position(|s| s.name == "halo4 bloom tiny" || s.name == "composite").unwrap_or(frame.stages.len());
                for (k, stage) in made.into_iter().enumerate() {
                    frame.stages.insert(at + k, stage);
                }
            }
        }
        if let Some(underwater) = &self.underwater {
            // Under water: `render_water`'s pass, no transparents.
            underwater.apply(&mut frame, &view);
        }
        frame
    }
}

/// The scene layers the lens flares, the particles and the instance
/// imposters are named by.
pub const FLARE_LAYER: u16 = 8;
pub const EFFECTS_LAYER: u16 = 9;
pub const IMPOSTER_LAYER: u16 = 10;
pub const FORWARD_LAYER: u16 = 11;
pub const WATER_LAYER: u16 = 12;
pub const DECALS_LAYER: u16 = 14;
pub const PATCHY_LAYER: u16 = 15;
pub const SHAFT_LAYER: u16 = 16;
pub const SHADOW_LAYER: u16 = 13;
pub const VOLUME_FOG_LAYER: u16 = 17;
pub const LIGHT_SHADOW_LAYER: u16 = 18;
pub const OBJECT_IMPOSTER_LAYER: u16 = 19;

/// Whether the frame can dissolve instances: the pattern is there, and for
/// `imposters` stage 12, which lights what they stamp.
pub(super) fn h4_instance_stipple_enabled(frame: &FrameDesc, imposters: bool) -> bool {
    use crate::decorators::decorators_halo4::{SINGLE_PASS_COMPOSITE, STIPPLE};
    frame.stages.iter().any(|stage| stage.entry == STIPPLE)
        && (!imposters || frame.stages.iter().any(|stage| stage.entry == SINGLE_PASS_COMPOSITE))
}

/// Whether the parts `entry` draws take their BSP instance's fade byte. A
/// part queued on a transparency list, sorted or shadowed, takes it in
/// H2AMP; Halo 4 sets none for it, so it stays whole while the instance's
/// opaque parts dissolve
/// ([`part_stencil_reference`](crate::render_methods::render_method_submit_halo4::part_stencil_reference)).
pub(super) fn takes_instance_byte(entry: EntryName, game: blam_tags::game::GameId) -> bool {
    match entry {
        ALBEDO | STATIC_LIGHTING => true,
        TRANSPARENT | ALBEDO_AS_DECAL | SHADOWED_TRANSPARENT => game == blam_tags::game::GameId::Halo2Amp,
        _ => false,
    }
}

/// Draw the BSP instances of `bytes` under their fade bytes.
fn stipple_instances(frame: &mut FrameDesc, bytes: &Arc<HashMap<u32, u8>>, game: blam_tags::game::GameId) {
    for stage in frame.stages.iter_mut().filter(|stage| takes_instance_byte(stage.entry, game)) {
        stage.kind = StageKind::H4InstanceStipple { bytes: bytes.clone(), inverted: false };
    }
}

/// `rasterizer_stipple_initialize`'s pattern (explicit 45's four passes)
/// on its own quad, at the decorators' slot; whether it built.
pub fn add_stipple(
    scene: &mut LevelScene,
    shaders: &mut H4Shaders,
    tag_source: &blam_tags::tag_file_backends::TagSource,
    layers: &mut Vec<(H4Slot, crate::render::render_stages::StageDesc)>,
    notes: &mut Vec<String>,
) -> bool {
    match crate::decorators::decorators_halo4::H4StipplePass::all(shaders, tag_source) {
        Ok(passes) => {
            let first = scene.scene.materials.len() as u32;
            let ids: Vec<MaterialId> = (0..passes.len() as u32).map(|k| MaterialId(first + k)).collect();
            scene.scene.materials.extend(passes.into_iter().map(|pass| MaterialEntry { passes: Arc::new(pass) }));
            let mesh = MeshId(scene.scene.meshes.len() as u32);
            scene.scene.meshes.push(MeshEntry { desc: fog_quad(&ids) });
            scene.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: 0, layer: Some(7) });
            let quad = scene.scene.instances.len() as u32;
            scene.scene.instances.push(screen_instance(mesh));
            scene.origins.push(InstanceOrigin::Layer { layer: 7, pick: PickId::NONE });
            layers.push((H4Slot::Decorators, crate::decorators::decorators_halo4::stipple_stage(quad)));
            true
        }
        Err(why) => {
            notes.push(format!("stencil stipple (explicit 45): {why}"));
            false
        }
    }
}

/// Stage 12 moves packed albedo into the light buffer using explicit 144
/// and stencil mode 25 (`apply_lightmap_shadows_to_single_pass`,
/// M `0x1408B55C0`).
pub fn add_single_pass_composite(
    scene: &mut LevelScene,
    shaders: &mut H4Shaders,
    tag_source: &blam_tags::tag_file_backends::TagSource,
    layers: &mut Vec<(H4Slot, crate::render::render_stages::StageDesc)>,
    stats: &mut Halo4ComposeStats,
    notes: &mut Vec<String>,
) {
    match H4SinglePassComposite::new(shaders, tag_source) {
        Ok(made) => {
            let material = MaterialId(scene.scene.materials.len() as u32);
            scene.scene.materials.push(MaterialEntry { passes: Arc::new(made) });
            let mesh = MeshId(scene.scene.meshes.len() as u32);
            scene.scene.meshes.push(MeshEntry { desc: composite_quad(material) });
            scene.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: 0, layer: Some(6) });
            let quad = scene.scene.instances.len() as u32;
            scene.scene.instances.push(screen_instance(mesh));
            scene.origins.push(InstanceOrigin::Layer { layer: 6, pick: PickId::NONE });
            layers.push((H4Slot::SinglePassComposite, composite_stage(quad)));
            stats.single_pass_composite = true;
        }
        Err(why) => notes.push(format!("single-pass composite (explicit 144): {why}")),
    }
}

/// Append Halo 3's `layer` (the flare rig's) to `out`, its ids moved past the
/// scene's (as `Halo3Scene::add_layer`); its meshes start at `first_mesh`.
pub fn merge_layer(out: &mut LevelScene, layer: Halo3Layer, first_mesh: u32, name: u16) {
    let (instance_base, material_base) = (out.scene.instances.len() as u32, out.scene.materials.len() as u32);
    for mut mesh in layer.meshes {
        for part in &mut mesh.desc.parts {
            part.material = MaterialId(part.material.0 + material_base);
        }
        out.scene.bounds = out.scene.bounds.union(mesh.desc.bounds);
        out.scene.meshes.push(mesh);
    }
    out.scene.materials.extend(layer.materials);
    for mut instance in layer.instances {
        instance.mesh.0 += first_mesh;
        out.scene.instances.push(instance);
    }
    name_layer(out, name, instance_base..out.scene.instances.len() as u32, first_mesh);
}

/// The exposure stage per distinct camera fx sensitivity: the load's
/// first, and which one each palette entry takes.
#[derive(Debug, Clone)]
pub struct H4ExposureStages {
    pub stages: Vec<(f32, crate::render::render_stages::StageDesc)>,
    pub by_entry: Vec<usize>,
}

impl H4ExposureStages {
    /// The stage of a view whose camera cluster names palette entry `entry`.
    pub fn stage(&self, entry: Option<usize>) -> &crate::render::render_stages::StageDesc {
        let k = entry.and_then(|e| self.by_entry.get(e).copied()).unwrap_or(0);
        &self.stages.get(k).unwrap_or(&self.stages[0]).1
    }
}

/// The bloom of a view whose camera cluster names palette entry `entry`
/// (`None`: the load's, no camera): each of Halo 4's bloom structs chosen
/// over the sources as `c_camera_fx_values::update` chooses (the GL
/// preview's `H4BloomSettings::read` names), then the palette entry's
/// inherent bloom and intensity where its bit 3 says
/// ([`halo4_bloom_override_applies`]). A struct no tag carries falls back
/// to [`CameraFxValues`]' (tool's fill) for the inherent bloom and
/// intensity, white for the colours, and 0 for the highlight and
/// self-illumination bloom.
pub fn halo4_bloom_settings(reader: &TagLoader, fx: &H4CameraFx, entry: Option<usize>) -> H4BloomSettings {
    let paths: Vec<String> = fx.sources_of(entry).iter().flatten().map(|t| t.tag.path.clone()).collect();
    let tags: Vec<_> = paths.iter().filter_map(|path| reader.load(path, "camera_fx_settings", *b"cfxs").ok()).collect();
    let roots: Vec<blam_tags::TagStruct<'_>> = tags.iter().map(|t| t.root()).collect();
    let palette = entry.and_then(|e| fx.in_use.palette.get(e));
    let values = fx.values_of(entry);
    bloom_settings_of(&roots, palette, &values)
}

pub fn bloom_settings_of(roots: &[blam_tags::TagStruct<'_>], palette: Option<&blam_sim::scenario::scenario_level_assembly::CameraFxPaletteEntry>, values: &CameraFxValues) -> H4BloomSettings {
    let real = |holder: &str, name: &str| choose_struct(roots, holder).and_then(|(found, _)| found.read_real(name));
    let color = |holder: &str, name: &str| -> Option<[f32; 3]> {
        let (found, _) = choose_struct(roots, holder)?;
        match found.field(name).and_then(|field| field.value()) {
            Some(blam_tags::TagFieldData::RealRgbColor(c)) => Some([c.red, c.green, c.blue]),
            _ => None,
        }
    };
    let mut settings = H4BloomSettings {
        highlight: real("bloom_highlight", "highlight bloom").unwrap_or(0.0),
        inherent: real("bloom_inherent", "inherent bloom").unwrap_or(values.bloom_inherent),
        self_illum: real("bloom_self_illum", "self-illum bloom bloom").unwrap_or(0.0),
        intensity: real("bloom_intensity", "bloom intensity").unwrap_or(values.bloom_intensity),
        colors: [
            color("bloom_large_color", "large color").unwrap_or([1.0; 3]),
            color("bloom_medium_color", "medium color").unwrap_or([1.0; 3]),
            color("bloom_small_color", "small color").unwrap_or([1.0; 3]),
        ],
        resolution_scaled: true,
    };
    if let Some(entry) = palette.filter(|e| halo4_bloom_override_applies(e)) {
        settings.inherent = entry.inherent_bloom;
        settings.intensity = entry.bloom_intensity;
    }
    settings
}

/// The level's screen fog: H4-A's atmosphere, the camera BSP's sun, the
/// four passes on their quad.
pub struct H4FogLayer {
    pub atmosphere: blam_sim::sky_atm::atmosphere_fog_halo4::Halo4Atmosphere,
    pub sun: Option<([f32; 3], [f32; 3])>,
    /// Per BSP, each cluster's atmosphere palette entry (H4-A's nearest-
    /// centroid rebuild of `scenario cluster data`, 2-h4 §9).
    pub atmosphere_index: Vec<(u8, Vec<Option<u16>>)>,
    pub quad: u32,
    pub passes: Vec<Arc<H4FogPass>>,
}

impl H4FogLayer {
    /// Stage 15 for `view`: the table, then its apply, each pass given this
    /// view's constants (`Halo4Atmosphere::sample` at the eye, with the
    /// camera cluster's atmosphere index: `compute_atmosphere_values_from_
    /// camera`, X 0x82990CE8). None without fog.
    pub fn stages(&self, view: blam_sim::render::render_view::View, cluster: Option<(u8, u16)>) -> Vec<crate::render::render_stages::StageDesc> {
        let eye = blam_tags::math::RealPoint3d { x: view.position[0], y: view.position[1], z: view.position[2] };
        let (weights, blend, constants) = self.atmosphere.sample(self.palette_entry(cluster), eye, self.sun);
        let functions = self.atmosphere.function_tables(&weights, &blend);
        // The transparents' atmosphere (`render_transparents`'
        // `submit_default_atmosphere(…, 0)`): every pass shares the level's
        // exposure, the structure's and particles' globals among them.
        if let Some(pass) = self.passes.first() {
            pass.exposure().set_atmosphere(crate::sky_atm::atmosphere_fog_halo4::view_atmosphere(&constants));
        }
        let Some((table, apply)) = fog_entries(&constants, functions.is_some()) else { return Vec::new() };
        for pass in &self.passes {
            pass.set_constants(constants);
            pass.set_functions(functions.clone());
        }
        fog_stages(view, self.quad, table, apply, blend.distance_bias)
    }

    /// The camera cluster's atmosphere palette entry; `None` outside every
    /// cluster or where the cluster names none.
    pub fn palette_entry(&self, cluster: Option<(u8, u16)>) -> Option<u16> {
        let (bsp, cluster) = cluster?;
        let (_, clusters) = self.atmosphere_index.iter().find(|(b, _)| *b == bsp)?;
        clusters.get(usize::from(cluster)).copied().flatten()
    }
}

/// Stage 13: the lights' quad, additive into the light, from `view`.
pub fn lights_stage(quad: u32, view: blam_sim::render::render_view::View) -> crate::render::render_stages::StageDesc {
    use crate::render::render_stages::PassFilter;
    use crate::render::render_stages::Select;
    use crate::render::render_stages::StageDesc;
    use crate::render::render_stages::StageKind;
    use crate::render::render_stages::StageView;
    use crate::render::render_stages::TargetRef;
    use crate::render::render_stages::TargetSet;
    let visible = crate::render::render_visibility::VisibleSet { instances: vec![(quad, 1.0)], objects: Vec::new() };
    StageDesc {
        name: "dynamic lights",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
        select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
        entry: LIGHT,
        view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: None })),
        ..StageDesc::default()
    }
}

/// The level's decorator winds (`get_wind_definition` M `0x1416B3960`) as
/// blam-sim reads them (`read_decorator_winds`), with their gust textures
/// (a wind's own bitmap, else `rasterizer_globals` default bitmap 10, as
/// `setup_wind_constants` M `0x1416B39D0` binds it).
pub fn decorator_wind(reader: &TagLoader, source: &blam_tags::tag_file_backends::TagSource, level: &Level) -> crate::decorators::decorators_halo4::H4DecoratorWind {
    use crate::decorators::decorators_halo4::H4DecoratorWind;
    use blam_sim::scenario::wind_halo4::H4Wind;
    let winds = blam_sim::decorators::decorators_halo4::read_decorator_winds(reader, level);
    let mut out = H4DecoratorWind { by_bsp: winds.by_bsp, default: winds.default, ..H4DecoratorWind::default() };
    let fallback = winds.fallback_gust;
    let sampler = SamplerState { filter: crate::rasterizer::rasterizer_sampler_state_cache::Filter::Bilinear, ..SamplerState::wrap() };
    let texture = |wind: &H4Wind| {
        wind.gust_bitmap.clone().or_else(|| fallback.clone()).map(|path| BitmapSource { source: source.clone(), path, image: 0, kind: InterfaceTextureKind::D2 }.texture(sampler))
    };
    let mut textures = Vec::new();
    for (bsp, wind) in &out.by_bsp {
        if let Some(t) = texture(wind) {
            textures.push((Some(*bsp), t));
        }
    }
    if let Some(t) = out.default.as_deref().and_then(texture) {
        textures.push((None, t));
    }
    out.textures = textures;
    out
}

/// The pick kind of the composed sky (B-8's kinds are 3–6, the rig's 10–12,
/// Reach's sky 13).
pub const H4_SKY_PICK_KIND: u8 = 14;

/// Name the instances and meshes a layer added (R-B's `name_layer`).
pub fn name_layer(out: &mut LevelScene, layer: u16, instances: std::ops::Range<u32>, first_mesh: u32) {
    for i in instances {
        if out.origins.len() == i as usize {
            let pick = out.scene.instances[i as usize].pick;
            out.origins.push(InstanceOrigin::Layer { layer, pick });
        }
    }
    for (local, m) in (first_mesh..out.scene.meshes.len() as u32).enumerate() {
        if out.meshes.len() == m as usize {
            out.meshes.push(crate::render::render_structure::MeshOrigin { bsp: 0, mesh: u16::try_from(local).unwrap_or(u16::MAX), layer: Some(layer) });
        }
    }
}

/// Every scenario sky made an object at the origin
/// (`GetOrCreateSkyObjectFromScenarioSkyIndex`), its default variant's
/// regions, lit by `light` (the cleared sample), tagged `SKY` (2-h4 §4: the
/// ordinary object loop, no scale). A view keeps its camera BSP's `default
/// sky` ([`Halo4Part::keep_visible_sky`]). Returns each sky's instances, and
/// the camera-attached ones' follow (`If sky attaches to camera`, by its
/// `Sky parallax percent`, as Reach).
pub fn add_skies(
    level: &Level,
    provider: &mut blam_sim::tag_files::BackendTags,
    scene: &mut Scene,
    meshes: &mut H4ObjectMeshes<'_>,
    light: u32,
    notes: &mut Vec<String>,
) -> (Vec<(u16, std::ops::Range<u32>)>, crate::render_methods::render_method_submit_reach::SkyFollow) {
    let mut ranges = Vec::new();
    let mut follow = crate::render_methods::render_method_submit_reach::SkyFollow::new();
    if level.scenario.skies.is_empty() {
        notes.push("sky: the scenario has none".to_owned());
    }
    for (k, sky) in level.scenario.skies.iter().enumerate() {
        let Ok(sky_index) = u16::try_from(k) else { break };
        let Some(reference) = sky.sky.as_ref() else {
            notes.push(format!("sky {k}: no reference"));
            continue;
        };
        let mut warnings = Vec::new();
        let found = halo3_object_definition(provider, reference, &mut warnings);
        notes.extend(warnings.into_iter().map(|w| format!("sky {k}: {w}")));
        let Some((definition, Some(model))) = found else {
            notes.push(format!("sky {k}: {} has no model", reference.path));
            continue;
        };
        let variant = definition.variant("");
        let regions = RegionMask { permutations: model.region_permutations(variant), instances: 0 };
        let first = scene.instances.len() as u32;
        for (part, (mesh, node)) in meshes.build(scene, &model, &regions).into_iter().enumerate() {
            scene.instances.push(Instance {
                mesh,
                transform: compose(&blam_tags::math::matrix_math::IDENTITY_TRANSFORM, &node),
                lighting: InstanceLighting::Probe(light),
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: DrawableTags::SKY,
                pick: PickId::new(H4_SKY_PICK_KIND, (k as u32) << 16 | part as u32),
            });
        }
        let range = first..scene.instances.len() as u32;
        if let Some((root, parallax)) = blam_sim::render::render_sky_reach::sky_follow(provider, &reference.path, &model) {
            follow.extend(range.clone().map(|i| (i, (root, parallax))));
            notes.push(format!("sky {k}: follows the camera, parallax {parallax}"));
        }
        ranges.push((sky_index, range));
    }
    (ranges, follow)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Opaque parts take their static entry; blended ones the single-pass
    /// twin of its kind; a missing twin, or vertex colour lighting, the
    /// single probe and the deviation flag (the control: a twin the shader
    /// has is kept).
    #[test]
    fn blended_parts_take_the_single_pass_twin() {
        assert_eq!(lit_technique(AlphaBlendMode::Opaque, Halo4Entry::StaticPerPixel, &mut |_| true), ("static_per_pixel", false));
        assert_eq!(lit_technique(AlphaBlendMode::AlphaBlend, Halo4Entry::StaticPerPixelFloatingShadow, &mut |_| true), ("single_pass_per_pixel", false));
        assert_eq!(lit_technique(AlphaBlendMode::AlphaBlend, Halo4Entry::StaticPerVertex, &mut |_| true), ("single_pass_per_vertex", false));
        assert_eq!(lit_technique(AlphaBlendMode::Additive, Halo4Entry::VertexColorLighting, &mut |_| true), ("single_pass_single_probe", true));
        assert_eq!(lit_technique(AlphaBlendMode::AlphaBlend, Halo4Entry::StaticPerPixel, &mut |t| t != "single_pass_per_pixel"), ("single_pass_single_probe", true));
    }

    /// The camera cluster picks its BSP's palette entry; outside every
    /// cluster, past the clusters, or in another BSP, none (the control).
    #[test]
    fn the_camera_cluster_picks_the_fog_palette_entry() {
        let fog = H4FogLayer {
            atmosphere: Default::default(),
            sun: None,
            atmosphere_index: vec![(0, vec![None, Some(3)]), (2, vec![Some(1)])],
            quad: 0,
            passes: Vec::new(),
        };
        assert_eq!(fog.palette_entry(Some((0, 1))), Some(3));
        assert_eq!(fog.palette_entry(Some((2, 0))), Some(1));
        assert_eq!(fog.palette_entry(Some((0, 0))), None);
        assert_eq!(fog.palette_entry(Some((0, 9))), None);
        assert_eq!(fog.palette_entry(Some((1, 0))), None);
        assert_eq!(fog.palette_entry(None), None);
    }

    /// The per-pixel entries and their single-pass and shadowed twins read
    /// the lightmap's UVs; per-vertex and probe entries do not.
    #[test]
    fn only_per_pixel_techniques_read_lightmap_uvs() {
        assert!(reads_lightmap_uvs("static_per_pixel_floating_shadow_simple"));
        assert!(reads_lightmap_uvs("single_pass_per_pixel"));
        assert!(reads_lightmap_uvs("single_pass_shadowed_no_fog_per_pixel"));
        assert!(!reads_lightmap_uvs("static_per_vertex"));
        assert!(!reads_lightmap_uvs("static_probe"));
        assert!(!reads_lightmap_uvs("single_pass_shadowed_no_fog_per_vertex"));
    }

    /// `render_instance_part` (X `0x82AA0290`) and `add_transparent_mesh_part`
    /// (X `0x83B211B0`) send a blended part of either non-`none` policy to
    /// the shadowed transparents: `render as decal (cheap)` as entry 24,
    /// `render with material (expensive)` as pass 20, which
    /// `select_mesh_entry_point_for_pass` (X `0x82BCE448`) maps per-pixel →
    /// 31, per-vertex → 32, probe → 33. The control: `none` stays on the
    /// sorted list. The material's available entries do not choose its queue.
    #[test]
    fn shadow_policies_choose_their_entries() {
        assert_eq!(shadow_policy_entry(TransparentShadowPolicy::None, Halo4Entry::StaticPerPixel), None);
        assert_eq!(shadow_policy_entry(TransparentShadowPolicy::RenderAsDecal, Halo4Entry::StaticPerPixel), Some((ALBEDO_AS_DECAL, AS_DECAL_TECHNIQUE, false)));
        let with_material = |entry| shadow_policy_entry(TransparentShadowPolicy::RenderWithMaterial, entry);
        assert_eq!(with_material(Halo4Entry::StaticPerPixel), Some((SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_per_pixel", false)));
        assert_eq!(with_material(Halo4Entry::StaticPerVertex), Some((SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_per_vertex", false)));
        assert_eq!(with_material(Halo4Entry::StaticPerVertexAo), Some((SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_per_vertex", false)));
        assert_eq!(with_material(Halo4Entry::StaticProbe), Some((SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_single_probe", false)));
    }

    #[test]
    fn missing_shadow_policy_technique_has_no_sorted_fallback() {
        use crate::render_methods::render_method_submit::{MaterialPasses, VertexKind};
        use blam_sim::models::models::RenderModelMaterial;
        use blam_tags::game::GameId;
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(GameId::Halo4) else {
            eprintln!("no Halo 4 kit, skipped");
            return;
        };
        let host = crate::host::test_host();
        let reader = crate::host::loader_for(&host, &source, true);
        let mut caches = crate::host::resolve_caches(&source);
        let mut shaders = H4Shaders::new(&host, &source);
        for (path, has_technique) in [
            (r"environments\shared\materials\jungle\jungle_plant_whispfern_wind", false),
            (r"levels\multi\z11_valhalla\materials\tree_valhalla_leaves", true),
        ] {
            let wanted = RenderModelMaterial { shader_path: path.to_owned(), shader_group: u32::from_be_bytes(*b"mat "), ..Default::default() };
            let resolved = host.resolve_model_textures(&reader, &mut caches, &[wanted]).remove(0);
            let tag = reader.load(path, "material", *b"mat ").expect("the material reads");
            let mut read = blam_tags::material::Material::from_tag(&tag);
            let gen3 = if has_technique {
                resolved.gen3.unwrap_or_else(|| panic!("{path}: {:?}", resolved.description.error))
            } else {
                // The shipped whispfern uses FORCE_SINGLE_PASS: opaque, in
                // the albedo pass alone. Request a blended as-decal policy in
                // memory, through the queue's resolver.
                assert!(resolved.gen3.is_some_and(|gen3| gen3.draws_albedo_only()));
                read.alpha_blend_mode = AlphaBlendMode::AlphaBlend;
                read.transparent_shadow_policy = TransparentShadowPolicy::RenderAsDecal;
                resolve_h4_shadow_policy_material(&reader, &tag, &read, &mut caches, true)
                    .gen3.expect("the policy queue keeps the whispfern's baked material")
            };
            let shader = read.shader;
            shaders.program(&shader).expect("the material shader parses");
            assert_eq!(shaders.has_technique(&shader, AS_DECAL_TECHNIQUE), has_technique, "{shader}");
            let mut failure = None;
            let material = build_shadow_policy_material(&mut shaders, &shader, gen3, (ALBEDO_AS_DECAL, AS_DECAL_TECHNIQUE), H4Vertex::Skinned, |why| {
                failure = Some(why);
            }).expect("the element still has a material");
            assert_eq!(failure.is_none(), has_technique, "{shader}: {failure:?}");
            assert_eq!(material.pass(ALBEDO_AS_DECAL, VertexKind::Skinned).is_some(), has_technique, "{shader}");
            assert!(material.pass(TRANSPARENT, VertexKind::Skinned).is_none(), "{shader}: the queue never falls back to sorted");
        }
    }

    /// With the H2AMP kit: ca_zanzibar's `ca_zan_ground_sand_alpha` reads
    /// `render with material (expensive)` by option name and
    /// `ca_zan_decal_sheet_01` `render as decal (cheap)`; the control, a
    /// material with neither, reads `none`.
    #[test]
    fn kit_materials_read_their_shadow_policy() {
        use blam_tags::game::GameId;
        let Some(root) = blam_tags::test_kits::game_kit_tags(GameId::Halo2Amp) else {
            eprintln!("kit_materials_read_their_shadow_policy: kit skipped (no H2AMP kit)");
            return;
        };
        let read = |path: &str| {
            let tag = blam_tags::TagFile::read(root.join(path)).unwrap_or_else(|error| panic!("{path}: {error}"));
            blam_tags::material::Material::from_tag(&tag).transparent_shadow_policy
        };
        assert_eq!(read("levels/sway/ca_zanzibar/materials/ca_zan_ground_sand_alpha.material"), TransparentShadowPolicy::RenderWithMaterial);
        assert_eq!(read("levels/sway/ca_zanzibar/materials/ca_zan_decal_sheet_01.material"), TransparentShadowPolicy::RenderAsDecal);
        assert_eq!(read("levels/sway/ca_zanzibar/materials/ca_zan_beach_terrain_01.material"), TransparentShadowPolicy::None, "control");
    }
}
}

pub use level_compose::*;
