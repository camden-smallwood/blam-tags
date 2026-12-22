//! Halo 3's lens flares drawn: the patch each tests for occlusion, the GPU
//! pass that measures how much of each patch is visible, the projectile
//! flares' motion and the flare quads. Where the flares are and what each
//! is are the engine's (`render::render_lens_flares`). Owned by B-7.
//!
//! Sources (1-h3-level E.6.1): `lens` attachments of objects (sky scenery
//! included: a "sun flare" is a `lens_flare` attached to the sky), lights
//! with a `Lens Flare` (`light_submit_lens_flares`, G `0x1803A046C`, Ares
//! `objects/lights.cpp:1643`), and (G-FL) the `lens_flare` parts of the
//! effects objects' attachments start (`effect_generate_lens_flares`, Ares
//! `effects/effects.cpp:5882`), as Ares' three `lens_flares_create` callers
//! submit them. An object attachment's flare takes its primary × secondary
//! scale, each named one the object's function (inactive: 0; Ares
//! `render_objects.cpp:1805-1835`), and is created only when that is above
//! 0; an effect attachment starts when its primary scale is empty or active
//! (`attachments_update`, Ares `objects.cpp:10606`), and its flares take the
//! effect's scales where the part says so (`effect_generate_lens_flares`).
//!
//! Occlusion (E-6.2): the game draws a camera-facing quad at the flare
//! (`H4LensFlare::occlusion_patch`, by the game's own rules) against the
//! depth buffer and counts the pixels that pass; `visible = clamp(pixels /
//! expected, 0, 1)`, drawn when above 0.05, through the flare's `falloff
//! function`; `expected` is the patch's whole rectangle, not clipped to the
//! window (`lens_flare_render_internal`). wgpu's occlusion queries are
//! boolean, so the count is a resolve pass instead (proven in 3-wgpu-proof
//! §3a, 108 of 108 exact): one fragment per flare tests N×N taps of the
//! patch against the scene depth (G-FL's shared
//! `effects::flare_occlusion` taps) and writes passed / all taps, an
//! off-screen tap counting as hidden. A still has one moment: the share is
//! the same frame's, unsmoothed. Depth here is reversed: a tap passes when
//! the flare's depth is at least the scene's.
//!
//! Every reflection the game draws is one quad of the pass the gen3 games
//! share (`render_lens_flares_halo4`), from the one count of its flare
//! (H3 Sapien 0x140836330, ODST 0x1408C3900, Reach 0x140B93860).
//!
//! Lens flare occlusion for a still view, shared by every game's flare
//! layer (package G-FL).
//!
//! The games test a flare's occlusion area with a hardware occlusion query:
//! a camera-facing quad drawn depth tested against the scene, its passed
//! pixels counted and divided by the pixels the quad should cover, the
//! result smoothed over frames. A still preview has one moment and no
//! history, so the share is measured directly: N × N taps spread over the
//! area's rectangle on screen, each compared with the depth buffer, in the
//! same frame and after the opaque depth is final. Nothing reads a clock.
//!
//! The rule the games share:
//!
//! - **Halo 3** (Ares `render/render_lens_flares.cpp`, `lens_flares_render`
//!   `0x1806AF990`): `visible = clamp(pixels_visible /
//!   expected_pixel_count)`, the expected count the area's whole rectangle
//!   in pixels (`lens_flare_render_internal`, `occlusion_screen_extents`,
//!   not clipped to the window), so the share of an area hanging off the
//!   screen counts its off-screen part as hidden. ODST, Reach and Halo 4
//!   descend from it `[inferred: their own counts not read]`.
//! - **Halo 2** (`lens_flare_occlusion_callback` M `0x92DCD0`, read this
//!   round in `halo2_tag_test.exe`): the callback returns the projected
//!   square's whole area in pixels (`(2w)(2h)/4 × width × height`, not
//!   clipped) as the query's expected count; the same rule.
//! - **Halo CE** (`rasterizer_lens_flares_submit_occlusion_tests` MCC
//!   `0x83A9A0`): its count and history filter (`sub_83AD70`) were not read;
//!   W10's layer divides by the taps on screen and draws nothing when none
//!   is (`FlareTaps::visible_on_screen`).
//!
//! [`flare_taps_wgsl`] is the tap loop as a WGSL function each game's shader
//! includes; `flare_taps` is its CPU twin (the unit tests' reference), and
//! [`camera_facing_patch`] the screen rectangle of a camera-facing square of
//! a world radius (`sub_937170` in Halo 2, the same projection CE's layer
//! uses). Depth is reversed in this renderer: a tap passes when the area's
//! depth is at least the scene's (the games' `GREATEREQUAL` on their own
//! reversed buffers, `LESSEQUAL` on a forward one).

use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::tag_files::BackendTags;
use blam_tags::math::periodic_functions::transition_function_evaluate;

use crate::gpu_particle::light_volume_gpu::LevelFlights;
use blam_sim::objects::lights::Halo3Lights;
use crate::render::render_scene::InstanceMotion;
use std::borrow::Cow;
use std::sync::Arc;
use crate::render::render_objects::Halo3LevelObjects;
use blam_sim::effects::lens_flares_halo4::H4LensFlare;
use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::objects::object_functions::live::NamedFunctions;
use blam_sim::render::render_lens_flares::{FlareMap, FlareOwner, FlareSource, Halo3FlareTag, Halo3Flares, LiveFlare};
use blam_sim::render::render_lens_flares_halo4::H4FlareInput;
use blam_tags::math::real_math::{dot, length, unit_or_unchanged};
use blam_sim::render::render_view::View;

mod object;
pub(crate) use object::Gen3ObjectFlares;
pub use object::Halo3ObjectFlares;

/// The resolve target's format: a texel per flare (share, passed taps, all
/// taps, 1), as `flare_counts_wgsl` reads it.
pub const RESOLVE_FORMAT: wgpu::TextureFormat = crate::rasterizer::rasterizer_occlusion_queries::RESULT_FORMAT;
/// The resolve target's texels: one for each of a level's flares, more than
/// the 256 the game draws in a frame (`lens_flares_create`'s table).
pub const LEVEL_FLARES: u32 = 2048;

/// Every flare of the level (the engine's
/// `render_lens_flares::halo3_flare_sources`, under the kit's game's
/// simulation rules).
pub fn halo3_flare_sources(level: &Level, objects: &Halo3LevelObjects, lights: &Halo3Lights, time: f32, p: &BackendTags) -> Halo3Flares {
    blam_sim::render::render_lens_flares::halo3_flare_sources(level, objects, lights, time, p, crate::host::render_sim_rules(Some(p.game())))
}

/// A `lens_flare` part of a projectile's own effect (PROJ): its projectiles
/// are fired by an effect part of placed object `object`
/// ([`LevelFlights`]), and the flare rides each one while its effect runs.
pub struct ProjectileFlare {
    pub object: u32,
    pub part: u32,
    pub flare: String,
    pub flights: Arc<LevelFlights>,
    /// The projectile's effect's events, and the flare part's.
    pub times: Arc<blam_sim::effects::effects::EffectTimes>,
    pub event: usize,
}

/// Where a projectile's flare is each frame ([`InstanceMotion`]): on the
/// flight its slot shows (every `slots`-th from `slot`), at the scale
/// `effect_generate_lens_flares` gives an effect flare each frame (MCC
/// halo3.dll 0x1801536D8, Ares `effects.cpp:5894-5944`): every event not
/// stopped (event flags bit 1) draws its flares, scaled `1 − falloff(age)`
/// with `age = event->time / event->duration`. `effect_start_event`
/// (0x180152D54) runs an event's delay as a phase of its own, `time` from 0
/// over `duration` = the delay, so a flare draws through the delay too,
/// falling off over it, then again over the event's duration. Nowhere
/// while no flight of its slot flies.
struct ProjectileFlareMotion {
    flights: Arc<LevelFlights>,
    slot: usize,
    slots: usize,
    times: Arc<blam_sim::effects::effects::EffectTimes>,
    event: usize,
    falloff: u8,
}

impl InstanceMotion for ProjectileFlareMotion {
    fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
        // The scene's view time is the moment's; the level's clock is the
        // still's plus it (`advance_level`).
        let clock = blam_sim::game::game_time::STILL_TIME + time;
        let (fired, place) = self.flights.slot_at(clock, self.slot, self.slots)?;
        let since = clock - fired;
        let scale = match self.times.delay_progress(self.event, since) {
            Some(age) => 1.0 - transition_function_evaluate(self.falloff, age),
            None => {
                let age = self.times.age(self.event, since)?;
                if self.times.duration(self.event).is_some_and(|duration| duration > 0.0) {
                    1.0 - transition_function_evaluate(self.falloff, age)
                } else {
                    1.0
                }
            }
        };
        if scale <= 0.0 {
            return None;
        }
        let mut transform = place;
        transform[..9].iter_mut().for_each(|axis| *axis *= scale);
        Some(transform)
    }
}

/// Each slot of each of `parts` as a flare source of `flares` (owner
/// [`FlareOwner::Projectile`], placed where its projectiles are fired), and
/// the motion that carries its quad: the source's index and its
/// [`InstanceMotion`], for the compose to hang on the quad's instance.
pub fn add_projectile_flares(flares: &mut Halo3Flares, parts: &[ProjectileFlare], p: &BackendTags) -> Vec<(u32, Arc<dyn InstanceMotion>)> {
    let mut moving = Vec::new();
    for flare in parts {
        let Some(tag) = flares.tag(p, &flare.flare) else { continue };
        let falloff = flares.tags[tag as usize].falloff;
        let slots = blam_sim::effects::effects::projectiles::SetFlight::slots_for(&flare.flights.part);
        for slot in 0..slots {
            moving.push((flares.sources.len() as u32, Arc::new(ProjectileFlareMotion {
                flights: Arc::clone(&flare.flights),
                slot,
                slots,
                times: Arc::clone(&flare.times),
                event: flare.event,
                falloff,
            }) as Arc<dyn InstanceMotion>));
            flares.sources.push(FlareSource {
                owner: FlareOwner::Projectile { object: flare.object, part: flare.part, slot: slot as u32 },
                tag,
                position: flare.flights.origin(),
                forward: [0.0, 0.0, 1.0],
                tint: [1.0; 3],
                scale: 1.0,
                sky_follow: None,
                live: None,
                functions: None,
            });
        }
    }
    moving
}

// ---------------------------------------------------------------------------
// GPU: flares in the level frame (round 2)
//
// Two stages after the transparents, both drawing a mesh per flare source
// ([`FLARE`]; the source's index in the pick id, its position, forward and
// scale in the instance transform):
//
// 1. the resolve ([`FLARE_RESOLVE`]): each source's first quad covers texel
//    `index` of the occlusion target and writes what 16 × 16 taps of the
//    scene depth find over its patch ([`TappedPatch`]);
// 2. the draw ([`FLARE_DRAW`]): a quad per reflection, by the shared pass
//    (`render_lens_flares_halo4`), all of a source's reading that one texel.
//
// Each draw works its own block out from the frame's view and clock
// ([`LevelLens::at`]), so a source needs nothing baked between frames.

use crate::render::views::render_player_view::BitmapSource;
use crate::render::views::render_player_view::Halo3Layer;
use crate::render::views::render_player_view::Halo3Slot;
use crate::render::render_lens_flares_halo4::{FlareBlock, FlareOcclusion, SharedFlarePass, TransitionRows, level_flare_view, project_level, quad_mesh, quad_part, reflection_block};
use crate::render::render_lightmap_shadows::FlareQuad;
use crate::render::render_lightmap_shadows::Halo3LightingRig;
use crate::render::render_lightmap_shadows::RigTargets;
use crate::render::render_lightmap_shadows::block;
use crate::render::render_lightmap_shadows::quad_source;
use crate::render::render_lightmap_shadows::wgsl_stage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit_reach::sky_follow_transform;
use blam_tags::math::real_math::Aabb;
use blam_tags::tag_file_backends::TagSource;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::TargetRef;

/// Flare quads, drawn only by the flare stages.
pub const FLARE: DrawableTags = DrawableTags::FLARE;
/// The occlusion resolve, into the occlusion target.
pub const FLARE_RESOLVE: EntryName = EntryName("halo3_flare_resolve");
/// The reflections, added into the lit target.
pub const FLARE_DRAW: EntryName = EntryName("halo3_flare_draw");

/// The resolve's source: the quad over the flare's texel, the taps of its
/// patch (`TappedPatch::block`).
pub fn flare_resolve_source() -> String {
    format!(
        r"
struct Tested {{
    // x, y: the patch's center, pixels; z: its depth; w: its texel, negative
    // where there is no patch.
    center: vec4<f32>,
    // Its two half sides, pixels.
    sides: vec4<f32>,
}};
@group(0) @binding(0) var<uniform> tested: Tested;
@group(1) @binding(0) var zbuffer: texture_2d<f32>;

@vertex
fn vs_resolve(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {{
    if (tested.center.w < 0.0) {{
        return vec4<f32>(-2.0, -2.0, 0.0, 1.0);
    }}
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let corner = corners[index % 6u];
    return vec4<f32>((tested.center.w + corner.x) / {LEVEL_FLARES}.0 * 2.0 - 1.0, corner.y, 0.0, 1.0);
}}

@fragment
fn fs_resolve() -> @location(0) vec4<f32> {{
    // Ares' share: passed pixels over the whole area (`expected_pixel_count`
    // is the unclipped rectangle), so an off-screen tap counts as hidden.
    let taps = flare_occlusion_patch_taps(tested.center.xy, tested.sides.xy, tested.sides.zw, tested.center.z, {TAPS}u);
    return vec4<f32>(flare_occlusion_visible(taps), taps.x, taps.z, 1.0);
}}
{shared}",
        shared = flare_taps_wgsl("zbuffer", false),
    )
}

/// A flare's occlusion patch as the resolve taps it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TappedPatch {
    /// Its center, pixels from the target's top-left corner.
    pub center: [f32; 2],
    /// Half of each of its sides, pixels.
    pub sides: [[f32; 2]; 2],
    /// Its depth as the depth buffer holds it.
    pub depth: f32,
}

impl TappedPatch {
    /// The patch with `corners` in order around it
    /// (`H4LensFlare::occlusion_patch`), a pixel a side at least; none behind
    /// the eye.
    pub fn of_corners(view: &View, corners: [[f32; 3]; 4]) -> Option<Self> {
        let middle = std::array::from_fn(|axis| corners.iter().map(|corner| corner[axis]).sum::<f32>() * 0.25);
        let (center, depth) = project(view, middle)?;
        let (low, _) = project(view, corners[0])?;
        let half_side = |end: [f32; 3], least: [f32; 2]| {
            let (end, _) = project(view, end)?;
            let half = [0, 1].map(|axis| (end[axis] - low[axis]) * 0.5);
            let size = half[0].hypot(half[1]);
            Some(if size >= 0.5 {
                half
            } else if size > 0.0 {
                half.map(|axis| axis * 0.5 / size)
            } else {
                least
            })
        };
        Some(Self { center, sides: [half_side(corners[3], [0.5, 0.0])?, half_side(corners[1], [0.0, 0.5])?], depth })
    }

    /// The resolve's block for `patch`, counted into `texel`.
    fn block(patch: Option<Self>, texel: usize) -> Vec<u8> {
        let Some(Self { center: [x, y], sides: [across, along], depth }) = patch else {
            return block(&[0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]);
        };
        block(&[x, y, depth, texel as f32, across[0], across[1], along[0], along[1]])
    }
}

/// What a source's flare draws by, besides the place its quads stand at.
struct LevelFlare {
    /// Its light's color, or its attachment's change color.
    tint: [f32; 3],
    /// Its tint and scale where they move, in place of `tint` and its
    /// quads' scale.
    live: Option<LiveFlare>,
    /// Its age is the clock: a light's flare counts from the light's
    /// creation, which is the level's (H3 Sapien 0x140967F90, ODST
    /// 0x140A04C50, Reach 0x1410A2B60). Any other's age is 0 at rest.
    ages: bool,
    /// It hangs on an object, whose functions its color curves may name.
    object_attached: bool,
    /// Those functions; none where no curve names one.
    functions: Option<NamedFunctions>,
    /// Whether it fades with its age; only an effect's asks.
    effect_autofades: Option<bool>,
    sky_follow: Option<([f32; 3], f32)>,
}

impl LevelFlare {
    fn of(source: &FlareSource, tag: Option<&Halo3FlareTag>) -> Self {
        let lens = tag.and_then(|tag| tag.lens.as_ref());
        let by_effect = matches!(source.owner, FlareOwner::Effect { .. } | FlareOwner::Projectile { .. });
        Self {
            tint: source.tint,
            live: source.live.clone(),
            ages: matches!(source.owner, FlareOwner::Light(_) | FlareOwner::ObjectLight { .. }),
            object_attached: matches!(source.owner, FlareOwner::Object { .. } | FlareOwner::Sky { .. }),
            functions: source.functions.clone(),
            effect_autofades: lens.filter(|_| by_effect).map(|lens| lens.flags.autofades),
            sky_follow: source.sky_follow,
        }
    }

    /// What its color curves read as `draw` draws.
    fn values(&self, draw: &DrawContext<'_>) -> Option<Cow<'_, FunctionValues>> {
        Some(self.functions.as_ref()?.at(draw.scene.constants.view.time))
    }

    /// The flare as created this frame, its quads placed at `place`
    /// ([`flare_transform`]), `time` on the level's clock, for a camera at
    /// `eye`; none while its scale is 0. A camera-following sky's flares move
    /// as its parts do.
    fn input(&self, place: [f32; 12], time: f32, eye: [f32; 3]) -> Option<H4FlareInput> {
        // The effects, and what ages with them, ran before the clock started
        // (`advance_level`).
        let clock = blam_sim::game::game_time::STILL_TIME + time;
        let place = match self.sky_follow {
            Some((root, parallax)) => sky_follow_transform(place, root, parallax, eye),
            None => place,
        };
        let forward = [place[0], place[1], place[2]];
        let (tint, scale) = self.live.as_ref().map_or_else(|| (self.tint, length(forward)), |live| live.at(time));
        (scale > 0.0).then(|| H4FlareInput {
            position: [place[9], place[10], place[11]],
            forward: unit_or_unchanged(forward),
            scale,
            tint,
            time: clock,
            age: if self.ages { clock } else { 0.0 },
            object_attached: self.object_attached,
            effect_autofades: self.effect_autofades,
        })
    }
}

/// A flare tag's lens and the sources that draw it.
struct LevelLens {
    lens: Arc<H4LensFlare>,
    /// Every source of the level from the `first`th, whatever its tag.
    flares: Arc<[LevelFlare]>,
    first: usize,
}

impl LevelLens {
    /// The source `draw` is of, its place in the level's, and what it draws
    /// by this frame; none while it is nowhere.
    fn at(&self, draw: &DrawContext<'_>) -> Option<(usize, &LevelFlare, H4FlareInput)> {
        let index = quad_source(&draw.scene.instances, draw.instance)?;
        let flare = self.flares.get(index.checked_sub(self.first)?)?;
        Some((index, flare, flare.input(draw.scene.placed(draw.instance)?, draw.scene.constants.view.time, draw.view.position)?))
    }

    /// The resolve's block for `draw`.
    fn patch_block(&self, draw: &DrawContext<'_>) -> Vec<u8> {
        let projector = |position| project_level(draw.view, position);
        let tapped = self.at(draw).and_then(|(index, flare, input)| {
            let patch = self.lens.occlusion_patch(input, flare.values(draw).as_deref(), &level_flare_view(draw.view, &projector))?;
            Some((index, TappedPatch::of_corners(draw.view, patch.corners)?))
        });
        let (index, patch) = tapped.unzip();
        TappedPatch::block(patch, index.unwrap_or_default())
    }

    /// Reflection `reflection`'s block for `draw`; none when it draws nothing.
    fn reflection_block(&self, reflection: usize, draw: &DrawContext<'_>, exposure: f32) -> Option<FlareBlock> {
        let (index, flare, input) = self.at(draw)?;
        let projector = |position| project_level(draw.view, position);
        let made = self.lens.reflection_draw(reflection, input, flare.values(draw).as_deref(), &level_flare_view(draw.view, &projector))?;
        let rule = self.lens.occlusion_rule();
        let occlusion = if rule.tests { FlareOcclusion::Share { texel: index as u32 } } else { FlareOcclusion::Untested };
        Some(reflection_block(&made, occlusion, rule, exposure))
    }
}

/// The view's `ILLUM_EXPOSURE` (`g_alt_exposure.y`), which `lens_flare.hlsl`
/// multiplies a flare's brightness by (Halo 3 `lens_flare_hlsl`, Reach
/// `effects\lens_flare`: `tint_color.a × ILLUM_EXPOSURE × scale.r ×
/// modulation_factor.z`), set for each view the rig draws; unset, the
/// header's exposure (`eye.w`).
#[derive(Debug)]
pub struct FlareExposure(std::sync::atomic::AtomicU32);

impl Default for FlareExposure {
    fn default() -> Self {
        Self(std::sync::atomic::AtomicU32::new(Self::UNSET))
    }
}

impl FlareExposure {
    const UNSET: u32 = u32::MAX;

    /// Set the view's `ILLUM_EXPOSURE`.
    pub fn set(&self, exposure: f32) {
        self.0.store(exposure.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    /// The view's `ILLUM_EXPOSURE`, none while unset.
    pub fn get(&self) -> Option<f32> {
        let bits = self.0.load(std::sync::atomic::Ordering::Relaxed);
        (bits != Self::UNSET).then(|| f32::from_bits(bits))
    }
}

/// What counts the taps of a flare's patch.
struct FlareResolveMaterial {
    lens: Arc<LevelLens>,
    vertex: ShaderStage,
    fragment: ShaderStage,
    /// The scene's depth.
    depth: TargetRef,
}

impl MaterialPasses for FlareResolveMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        let mut state = PassState { depth_write: false, cull: CullKey::NONE, ..PassState::opaque() };
        state.write_mask[1..].fill(0);
        (entry == FLARE_RESOLVE).then(|| PassRef {
            vertex: self.vertex.id(),
            fragment: Some(self.fragment.id()),
            layout: placeholder_layout().id(),
            interface: None,
            state,
        })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn textures(&self, _entry: EntryName) -> Vec<MaterialTexture> {
        vec![MaterialTexture::frame(self.depth, SamplerState::point_clamp())]
    }

    /// Never: each draw's block holds its own flare.
    fn merges_instances(&self, _entry: EntryName) -> bool {
        false
    }

    fn draw_block(&self, _entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        Some(self.lens.patch_block(draw))
    }
}

/// One reflection of a flare tag.
struct FlareReflectionMaterial {
    lens: Arc<LevelLens>,
    /// Its place among the tag's reflections.
    reflection: usize,
    shared: Arc<SharedFlarePass>,
    map: MaterialTexture,
    /// The target the resolve counts into.
    occlusion: TargetRef,
    transition: StorageData,
    exposure: Arc<FlareExposure>,
}

impl MaterialPasses for FlareReflectionMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == FLARE_DRAW).then(|| self.shared.pass())
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.shared.stage(id)
    }

    fn textures(&self, _entry: EntryName) -> Vec<MaterialTexture> {
        vec![self.map.clone(), MaterialTexture::frame(self.occlusion, SamplerState::point_clamp())]
    }

    /// Never: each draw's block holds its own flare.
    fn merges_instances(&self, _entry: EntryName) -> bool {
        false
    }

    fn draw_block(&self, _entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        let exposure = self.exposure.get().unwrap_or(draw.scene.constants.view.exposure);
        Some(self.lens.reflection_block(self.reflection, draw, exposure).unwrap_or_default().bytes())
    }

    fn draw_storage(&self, _entry: EntryName, _draw: &DrawContext<'_>) -> Vec<StorageData> {
        vec![self.transition.clone()]
    }
}

/// Where a source's quad stands: its forward and a side as the axes, scaled
/// by the flare's own scale (1 where that moves), at its position.
pub fn flare_transform(s: &FlareSource) -> [f32; 12] {
    let k = if s.live.is_some() { 1.0 } else { s.scale.max(1e-6) };
    let f = unit_or_unchanged(s.forward);
    let f = if dot(f, f) > 0.5 { f } else { [1.0, 0.0, 0.0] };
    let side = if f[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
    let l = unit_or_unchanged(blam_tags::math::real_math::cross(side, f));
    let u = blam_tags::math::real_math::cross(f, l);
    let p = s.position;
    [f[0] * k, f[1] * k, f[2] * k, l[0] * k, l[1] * k, l[2] * k, u[0] * k, u[1] * k, u[2] * k, p[0], p[1], p[2]]
}

/// Makes the meshes and materials of a level's flare tags.
struct FlareMeshes<'a> {
    flares: Arc<[LevelFlare]>,
    first: usize,
    resolve: [ShaderStage; 2],
    shared: Arc<SharedFlarePass>,
    transitions: TransitionRows,
    targets: RigTargets,
    exposure: Arc<FlareExposure>,
    /// Reads the maps.
    source: &'a TagSource,
}

impl FlareMeshes<'_> {
    /// `tag`'s mesh in `layer`: the resolve's quad where `lens` tests
    /// occlusion, then a quad for each reflection it draws.
    fn mesh(&mut self, layer: &mut Halo3Layer, tag: &Halo3FlareTag, lens: &Arc<H4LensFlare>) -> MeshId {
        let level = Arc::new(LevelLens { lens: Arc::clone(lens), flares: Arc::clone(&self.flares), first: self.first });
        let mut material = |passes: Arc<dyn MaterialPasses>| {
            layer.materials.push(MaterialEntry { passes });
            MaterialId(layer.materials.len() as u32 - 1)
        };
        let mut parts = Vec::new();
        if lens.occlusion_rule().tests {
            let [vertex, fragment] = self.resolve.clone();
            let resolve = material(Arc::new(FlareResolveMaterial { lens: Arc::clone(&level), vertex, fragment, depth: self.targets.depth }));
            parts.push(MeshPart { index_start: 0, index_count: 6, material: resolve, kind: PartKind::Opaque, sort: None });
        }
        let transition = self.transitions.row(lens.falloff_function);
        for reflection in 0..lens.reflections.len() {
            let Some(map) = lens.reflection_image(reflection).and_then(|image| tag.maps.get(image)) else { continue };
            parts.push(quad_part(material(Arc::new(FlareReflectionMaterial {
                lens: Arc::clone(&level),
                reflection,
                shared: Arc::clone(&self.shared),
                map: self.map(map),
                occlusion: self.targets.flare_occlusion(),
                transition: transition.clone(),
                exposure: Arc::clone(&self.exposure),
            }))));
        }
        layer.meshes.push(MeshEntry { desc: quad_mesh(parts, Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] }) });
        MeshId(layer.meshes.len() as u32 - 1)
    }

    fn map(&self, map: &FlareMap) -> MaterialTexture {
        BitmapSource { source: self.source.clone(), path: map.bitmap.clone(), image: map.index, kind: blam_shade::interface::TextureKind::D2 }.texture(SamplerState::bilinear_clamp())
    }
}

/// Add an instance per flare source from the `first`th (at most
/// [`LEVEL_FLARES`] sources in all) to the rig's layer, its quads made once
/// per flare tag.
pub fn add_flare_quads(rig: &mut Halo3LightingRig, layer: &mut Halo3Layer, flares: &Halo3Flares, first: usize, lights: &Halo3Lights, source: &TagSource) {
    let resolve: Arc<str> = Arc::from(flare_resolve_source());
    let mut made = FlareMeshes {
        flares: flares.sources.iter().skip(first).map(|source| LevelFlare::of(source, flares.tags.get(source.tag as usize))).collect(),
        first,
        resolve: ["vs_resolve", "fs_resolve"].map(|entry| wgsl_stage("halo3 flare resolve", &resolve, entry)),
        shared: Arc::new(SharedFlarePass::new()),
        transitions: TransitionRows::default(),
        targets: rig.targets.clone(),
        exposure: Arc::clone(&rig.flare_exposure),
        source,
    };
    let mut meshes: Vec<Option<MeshId>> = vec![None; flares.tags.len()];
    for (index, s) in flares.sources.iter().enumerate().take(LEVEL_FLARES as usize).skip(first) {
        let Some(tag) = flares.tags.get(s.tag as usize) else { continue };
        let Some(lens) = &tag.lens else { continue };
        let mesh = *meshes[s.tag as usize].get_or_insert_with(|| made.mesh(layer, tag, lens));
        layer.instances.push(Instance {
            mesh,
            transform: flare_transform(s),
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: FLARE,
            pick: PickId::new(10, index as u32),
        });
        rig.flare_quads.push(FlareQuad {
            instance: (layer.instances.len() - 1) as u32,
            source: index as u32,
            owner: s.owner,
            object: s.owner.owner_object(lights),
        });
    }
    rig.stats.flares = rig.flare_quads.len();
}

/// This frame's flare stages for the flares `shown`: the resolve into the
/// occlusion target, then the draw.
pub fn flare_stages(rig: &Halo3LightingRig, instance_base: u32, view: &View, shown: impl Iterator<Item = FlareQuad>) -> Vec<(Halo3Slot, StageDesc)> {
    let visible: Vec<(u32, f32)> = shown.map(|quad| (instance_base + quad.instance, 1.0)).collect();
    if visible.is_empty() {
        return Vec::new();
    }
    let mut resolve = rig.volume_stage("halo3 flare resolve", (FLARE, FLARE_RESOLVE), view, visible.clone(), vec![rig.targets.flare_occlusion()]);
    resolve.select.pass = PassFilter::Opaque;
    resolve.clear = Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None });
    let lit = rig.targets.lit.first().copied().unwrap_or(TargetRef::Hdr);
    let mut draw = rig.volume_stage("halo3 flare draw", (FLARE, FLARE_DRAW), view, visible, vec![lit]);
    draw.select.pass = PassFilter::Transparent;
    vec![(Halo3Slot::AfterTransparents, resolve), (Halo3Slot::AfterTransparents, draw)]
}

/// [`flare_stages`] for the flares of every sky, whichever a view draws: what
/// a loading card asks for beside a frame's own.
pub(crate) fn sky_flare_stages(rig: &Halo3LightingRig, instance_base: u32, view: &View) -> Vec<(Halo3Slot, StageDesc)> {
    let skies = rig.flare_quads.iter().copied().filter(|quad| matches!(quad.owner, FlareOwner::Sky { .. }));
    flare_stages(rig, instance_base, view, skies)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_lens_flares::{FlareTable, attachment_scales, read_attachment_scales, flare_sources_with, sky_flare_sources};
    use blam_sim::objects::lights::OBJECT_FUNCTION_TIME;
    use blam_sim::objects::object_definitions::{elements, halo3_object_definition};
    use blam_sim::objects::object_functions::live::Live;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    /// A flare's patch reaches the resolve turned as its corners are, a pixel
    /// a side at least, and only from in front of the eye.
    #[test]
    fn a_patch_keeps_its_turn_and_its_pixel() {
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let view = camera.view([200, 100]);
        // Looking along x, 10 ahead: 5 pixels a unit.
        let patch = |x: f32, across: [f32; 3], along: [f32; 3]| {
            let corner = |a: f32, b: f32| std::array::from_fn(|axis| [x, 0.0, 0.0][axis] + a * across[axis] + b * along[axis]);
            TappedPatch::of_corners(&view, [corner(-1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0), corner(1.0, -1.0)])
        };
        let near = |a: [f32; 2], b: [f32; 2]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3);
        let turned = patch(10.0, [0.0, 2.0, 2.0], [0.0, -1.0, 1.0]).expect("ahead");
        assert!(near(turned.center, [100.0, 50.0]), "{turned:?}");
        let [across, along] = turned.sides;
        let lengths = [across[0].hypot(across[1]), along[0].hypot(along[1])];
        assert!(near(lengths, [200.0f32.sqrt(), 50.0f32.sqrt()]) && (across[0].abs() - across[1].abs()).abs() < 1e-3, "{turned:?}");
        let speck = patch(10.0, [0.0, 0.01, 0.0], [0.0; 3]).expect("ahead");
        assert!(near(speck.sides[0].map(f32::abs), [0.5, 0.0]) && near(speck.sides[1], [0.0, 0.5]), "{speck:?}");
        assert!(patch(-10.0, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).is_none(), "behind the eye");
        assert_eq!(TappedPatch::block(None, 7)[12..16], (-1.0f32).to_le_bytes(), "no patch, no texel");
        assert_eq!(TappedPatch::block(Some(turned), 7)[12..16], 7.0f32.to_le_bytes());
    }

    /// A camera-following sky's flare moves exactly as its parts do, and
    /// takes its scale and forward from where its quads stand; a light's
    /// ages by the level's clock.
    #[test]
    fn a_level_flare_draws_from_where_its_quads_stand() {
        let source = FlareSource {
            owner: FlareOwner::Sky { sky: 0, attachment: 0 },
            tag: 0,
            position: [100.0, 0.0, 50.0],
            forward: [0.0, -1.0, 0.0],
            tint: [0.5; 3],
            scale: 2.0,
            sky_follow: Some(([10.0, 0.0, 0.0], 0.25)),
            live: None,
            functions: None,
        };
        let (place, eye) = (flare_transform(&source), [18.0, 4.0, -8.0]);
        let sky = LevelFlare::of(&source, None).input(place, 1.0, eye).expect("it has a scale");
        let part = sky_follow_transform(place, [10.0, 0.0, 0.0], 0.25, eye);
        assert_eq!(sky.position, part[9..12]);
        assert_eq!(sky.position, [106.0, 3.0, 44.0]);
        assert_eq!((sky.forward, sky.scale, sky.time, sky.age), ([0.0, -1.0, 0.0], 2.0, 3.0, 0.0));
        let light = FlareSource { owner: FlareOwner::Light(0), sky_follow: None, ..source.clone() };
        let made = LevelFlare::of(&light, None).input(place, 1.0, eye).expect("it has a scale");
        assert_eq!((made.position, made.age), (source.position, 3.0));
        assert!(sky.object_attached && !made.object_attached);
        // One that moves is tinted and scaled for the frame, whatever its
        // quads stand at, and is not made while its scale is 0.
        let moving = FlareSource { live: Some(Live::new(|time| ([time; 3], time - 0.5))), ..light };
        let place = flare_transform(&moving);
        let at = |time: f32| LevelFlare::of(&moving, None).input(place, time, eye).map(|made| (made.tint, made.scale, made.forward));
        assert_eq!([0.0, 0.5, 1.0].map(at), [None, None, Some(([1.0; 3], 0.5, [0.0, -1.0, 0.0]))]);
    }

    #[test]
    fn a_flare_projects_where_the_view_puts_it() {
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let view = camera.view([200, 100]);
        let (pixel, depth) = project(&view, [10.0, 0.0, 0.0]).expect("in front");
        assert!((pixel[0] - 100.0).abs() < 1e-3 && (pixel[1] - 50.0).abs() < 1e-3, "{pixel:?}");
        assert!((0.0..1.0).contains(&depth));
        let (nearer, near_depth) = project(&view, [5.0, 0.0, 0.0]).unwrap();
        assert!(near_depth > depth, "reversed: nearer is deeper in the buffer");
        assert_eq!(nearer, pixel);
        assert!(project(&view, [-10.0, 0.0, 0.0]).is_none(), "behind the eye");
    }

    /// A kit level and its provider, or `None` (skip printed).
    fn kit_level(path: &str) -> Option<(Level, blam_sim::tag_files::BackendTags)> {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join(format!("{}.scenario", path.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return None;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, path, None, &CreationOptions::default()).expect("the level loads");
        Some((level, provider))
    }

    /// F11-SUN: riverworld's sun is no lens flare. Its sky scenery hangs no
    /// `lens_flare`, so the sky makes no flare source; the sun is the sky
    /// render model's own parts (`sundisk`, `sun_ring`, `sun_lines`,
    /// `sun_halves`, drawn as transparents). `s3d_powerhouse`'s sky hangs
    /// `m30_settlement_sun_flare`, but on a `sun_flare` marker its model
    /// lacks, and the game makes no flare without its marker (H3 Sapien
    /// 0x14085F990).
    #[test]
    fn a_sky_makes_a_flare_only_when_it_hangs_one() {
        let Some((river, river_provider)) = kit_level("levels\\multi\\riverworld\\riverworld") else { return };
        let mut table = FlareTable::default();
        let mut out = Halo3Flares::default();
        sky_flare_sources(&river, &mut table, &mut out, &river_provider);
        let sky_model = river_provider.read_tag("render_model", "levels\\multi\\riverworld\\sky\\sky").expect("riverworld's sky model");
        let methods: Vec<String> = elements(&sky_model.root(), "materials").iter().filter_map(|m| m.read_tag_ref_path("render method")).collect();
        println!("riverworld: {} sky flares ({:?}); sky model methods {methods:?}", out.sources.len(), out.warnings);
        assert!(out.sources.is_empty(), "riverworld's sky hangs no lens flare");
        for part in ["sundisk", "sun_ring", "sun_lines", "sun_halves"] {
            assert!(methods.iter().any(|m| m.ends_with(part)), "the sun is the sky model's {part}");
        }

        let Some((power, power_provider)) = kit_level("levels\\multi\\s3d_powerhouse\\s3d_powerhouse") else { return };
        let mut table = FlareTable::default();
        let mut out = Halo3Flares::default();
        sky_flare_sources(&power, &mut table, &mut out, &power_provider);
        println!("s3d_powerhouse: sky flares at {:?} ({:?})", out.sources.iter().map(|s| s.position).collect::<Vec<_>>(), out.warnings);
        let sky = power.scenario.skies[0].sky.as_ref().expect("s3d_powerhouse's sky");
        let (definition, model) = halo3_object_definition(&power_provider, sky, &mut out.warnings).expect("the sky's definition");
        let hung = definition.attachments.iter().find(|attachment| attachment.kind.path.ends_with("m30_settlement_sun_flare"));
        assert_eq!(hung.expect("the control: the sky hangs its sun flare").marker, "sun_flare");
        assert!(model.expect("the sky's model").markers.iter().all(|marker| !marker.group.eq_ignore_ascii_case("sun_flare")));
        assert!(out.sources.is_empty(), "no marker, no flare: {:?}", out.sources);
    }

    /// F14-GLOW: no parked vehicle in riverworld makes a lens flare at rest.
    /// In the game an idle, empty warthog, mongoose or banshee shows no
    /// glow: their flares and flare-carrying effects all hang on functions
    /// that read 0 with nobody in the driver's seat (warthog `headlights`
    /// effect on `headlights` = `driver_seat_power` × `flashlights_allowed`
    /// and `tail_lights` flare; mongoose `headlights` effect on
    /// `driver_seat_power`; banshee `running_lights` and `pod_flare` flares
    /// on `driver_seat_power`). The scale names were read at the tag's root,
    /// where the block is not, so every attachment read as unscaled and the
    /// effects' flares (warthog `fx_headlight`, mongoose `fx_headlights`) and
    /// the banshee's flares drew at 1.
    ///
    /// Prints, per vehicle definition, every attachment with its kind,
    /// marker, scale names and their values at rest, and the flares made.
    /// Controls: the root holds no `attachments` block (the old read); with
    /// every function forced on, each of the three vehicles makes flares.
    #[test]
    fn riverworld_parked_vehicles_make_no_flares_at_rest() {
        use crate::render::render_objects::halo3_level_objects;
        use blam_sim::objects::object_placement::Halo3ObjectInputs;
        use blam_sim::geometry::geometry_sampling::object_struct;
        use blam_sim::objects::object_placement::ObjectType;
        let Some((level, provider)) = kit_level("levels\\multi\\riverworld\\riverworld") else { return };
        let objects = halo3_level_objects(&level, &Halo3ObjectInputs::default(), &provider);
        let path_of = |i: usize| objects.definition_of(i).map(|d| d.tag.path.to_ascii_lowercase()).unwrap_or_default();

        // The read: the warthog's names come from its `object` struct.
        {
            let warthog = provider.read_tag("vehicle", "objects\\vehicles\\warthog\\warthog").expect("the warthog reads");
            assert!(elements(&warthog.root(), "attachments").is_empty(), "control: the tag's root holds no attachments block");
            let object = object_struct(warthog.root(), 0).expect("the warthog's object struct");
            let names = read_attachment_scales(&object);
            let primaries: Vec<&str> = names.iter().map(|n| n.primary.as_str()).collect();
            assert_eq!(primaries, ["headlights", "headlights", "tail_lights", "sound_engine_power", "sound_engine_power", "sound_engine_power"]);
        }

        let vehicles: Vec<usize> = (0..objects.objects.len()).filter(|&i| objects.objects[i].kind == ObjectType::Vehicle).collect();
        let mut listed = std::collections::HashSet::new();
        for &v in &vehicles {
            let Some(definition) = objects.definition_of(v) else { continue };
            if !listed.insert(path_of(v)) {
                continue;
            }
            let names = attachment_scales(&provider, &definition.tag);
            println!("{} (object {v}):", definition.tag.path);
            for (k, a) in definition.attachments.iter().enumerate() {
                let n = names.get(k).cloned().unwrap_or_default();
                let at = |name: &str| objects.function_at_rest(v, name, OBJECT_FUNCTION_TIME);
                println!(
                    "  [{k}] {}:{} at {:?}: primary {:?} = {:?}, secondary {:?} = {:?}",
                    blam_sim::tag_files::reference_group_name(&a.kind),
                    a.kind.path,
                    a.marker,
                    n.primary,
                    at(&n.primary),
                    n.secondary,
                    at(&n.secondary)
                );
            }
        }

        let object_of = |owner: FlareOwner| match owner {
            FlareOwner::Object { object, .. } | FlareOwner::Effect { object, .. } => Some(object as usize),
            _ => None,
        };
        let on_vehicles = |flares: &Halo3Flares| -> Vec<(String, FlareOwner, String)> {
            flares
                .sources
                .iter()
                .filter_map(|s| object_of(s.owner).filter(|o| vehicles.contains(o)).map(|o| (path_of(o), s.owner, flares.tags[s.tag as usize].path.clone())))
                .collect()
        };
        let at_rest = halo3_flare_sources(&level, &objects, &Halo3Lights::default(), 0.0, &provider);
        let lit = on_vehicles(&at_rest);
        println!("riverworld: {} vehicles, {} flares at rest on them: {lit:?} ({:?})", vehicles.len(), lit.len(), at_rest.warnings);
        assert!(at_rest.warnings.iter().all(|w| !w.contains("attachment scales")), "every definition's names read: {:?}", at_rest.warnings);
        assert!(lit.is_empty(), "no parked vehicle makes a flare at rest: {lit:?}");

        // Control: the same attachments with every function on draw.
        let forced = flare_sources_with(&level, &objects, &Halo3Lights::default(), 0.0, &provider, crate::host::render_sim_rules(Some(provider.game())), &|_: usize, _: &str| (1.0, true));
        let lit = on_vehicles(&forced);
        println!("with every function on: {} flares on vehicles: {lit:?}", lit.len());
        for vehicle in ["objects\\vehicles\\warthog\\warthog", "objects\\vehicles\\mongoose\\mongoose", "objects\\vehicles\\banshee\\banshee"] {
            assert!(lit.iter().any(|(path, ..)| path == vehicle), "control: {vehicle} makes flares when its functions are on");
        }
        assert!(
            lit.iter().any(|(path, owner, _)| path.ends_with("warthog") && matches!(owner, FlareOwner::Effect { .. })),
            "control: the warthog's headlights effect makes its flares"
        );
        assert!(
            lit.iter().any(|(path, owner, flare)| path.ends_with("banshee") && matches!(owner, FlareOwner::Object { .. }) && flare.ends_with("running_lights")),
            "control: the banshee's running lights"
        );
    }
}

use blam_sim::render::render_view::DepthConvention;

/// Taps a side the gen3 games and Halo 2 take (Halo 3's resolve, proven in
/// 3-wgpu-proof §3a).
pub const TAPS: u32 = 16;

/// An occlusion area on screen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OcclusionPatch {
    /// Its centre, pixels from the target's top-left corner (row = (ndc y +
    /// 1) / 2 × height: the renderer's shaders turn y at the end).
    pub center: [f32; 2],
    /// Half its width and height, pixels.
    pub half: [f32; 2],
    /// Its depth as the depth buffer holds it.
    pub depth: f32,
}

/// What the taps of one area found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(test, feature = "test-support"))]
pub struct FlareTaps {
    /// Taps on screen the scene does not hide.
    pub passed: u32,
    /// Taps on screen.
    pub on_screen: u32,
    /// Every tap (N × N).
    pub total: u32,
}

#[cfg(any(test, feature = "test-support"))]
impl FlareTaps {
    /// The games' share: passed over the whole area, off-screen taps
    /// hidden (module doc).
    #[cfg(any(test, feature = "test-support"))]
    pub fn visible(&self) -> f32 {
        if self.total == 0 { 0.0 } else { self.passed as f32 / self.total as f32 }
    }

    /// The share of the taps on screen, none when no tap is (Halo CE's
    /// layer).
    #[cfg(any(test, feature = "test-support"))]
    pub fn visible_on_screen(&self) -> Option<f32> {
        (self.on_screen > 0).then(|| self.passed as f32 / self.on_screen as f32)
    }
}

/// Where world point `p` lands in `view`'s target: pixels from the top-left
/// and buffer depth, none behind the eye. Depth is `z / w` (direct) or
/// `(z / w + 1) / 2` (the GL form).
pub fn project(view: &View, p: [f32; 3]) -> Option<([f32; 2], f32)> {
    let c = view.clip(p);
    if c[3] <= 1e-6 {
        return None;
    }
    let ndc = [c[0] / c[3], c[1] / c[3], c[2] / c[3]];
    let depth = match view.depth {
        DepthConvention::Direct => ndc[2],
        DepthConvention::GlFixup => (ndc[2] + 1.0) * 0.5,
    };
    let [w, h] = view.size.map(|s| s as f32);
    Some(([(ndc[0] + 1.0) * 0.5 * w, (ndc[1] + 1.0) * 0.5 * h], depth))
}

/// The screen rectangle of a camera-facing square of half side `radius`
/// (world units) centred at `center`: half extents `radius · P₀₀ / w` and
/// `radius · P₁₁ / w` of the half screen (`sub_937170`'s `a4`), none behind
/// the eye or with no extent.
pub fn camera_facing_patch(view: &View, center: [f32; 3], radius: f32) -> Option<OcclusionPatch> {
    if radius <= 0.0 {
        return None;
    }
    let (pixel, depth) = project(view, center)?;
    let [width, height] = view.size.map(|s| s as f32);
    // `P₀₀ / w` and `P₁₁ / w` of a standard projection, measured through the
    // view's own matrix (`shader::unit_spans`) over the distance along the
    // view, which holds for the object view too (its `P₁₁` is 0 centred,
    // and its w is not the distance).
    let frame = blam_sim::render::render_view::view_frame_of(view);
    let distance: f32 = (0..3).map(|k| (center[k] - frame.eye[k]) * frame.forward[k]).sum();
    if distance <= f32::EPSILON {
        return None;
    }
    let [across, up] = crate::effects::particle_emitter::unit_spans(view);
    let half = [radius * across / distance * width * 0.5, radius * up / distance * height * 0.5];
    Some(OcclusionPatch { center: pixel, half, depth })
}

/// Tap `(x, y)`'s texel over `patch` (`n` a side): the WGSL's rule.
#[cfg(any(test, feature = "test-support"))]
fn tap_texel(patch: &OcclusionPatch, x: u32, y: u32, n: u32) -> [i32; 2] {
    std::array::from_fn(|k| {
        let i = if k == 0 { x } else { y };
        let t = (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        (patch.center[k] + t * patch.half[k]).floor() as i32
    })
}

/// [`flare_taps_wgsl`] on the CPU: `depth_at` reads the buffer at a texel of
/// a `size` target.
#[cfg(any(test, feature = "test-support"))]
pub fn flare_taps(depth_at: impl Fn([i32; 2]) -> f32, size: [u32; 2], patch: &OcclusionPatch, n: u32) -> FlareTaps {
    let mut taps = FlareTaps { passed: 0, on_screen: 0, total: n * n };
    for y in 0..n {
        for x in 0..n {
            let texel = tap_texel(patch, x, y, n);
            if texel[0] >= 0 && texel[1] >= 0 && texel[0] < size[0] as i32 && texel[1] < size[1] as i32 {
                taps.on_screen += 1;
                if patch.depth >= depth_at(texel) {
                    taps.passed += 1;
                }
            }
        }
    }
    taps
}

/// The tap loop as WGSL, reading the module-scope texture `depth` (a
/// `texture_depth_2d` when `depth_texture`, else a `texture_2d<f32>` whose
/// red channel is the depth): `flare_occlusion_taps(center, half,
/// patch_depth, n)` returns (passed, on screen, total) as floats, the
/// arguments as in [`OcclusionPatch`]; `flare_occlusion_patch_taps(center,
/// across, along, patch_depth, n)` the same for a patch turned on screen
/// ([`TappedPatch`]). Callable from any stage.
pub fn flare_taps_wgsl(depth: &str, depth_texture: bool) -> String {
    let channel = if depth_texture { "" } else { ".r" };
    format!(
        r"
// Lens flare occlusion taps (effects::flare_occlusion): n x n taps over the
// area, its half sides `across` and `along`; an off-screen tap is not on
// screen and does not pass; reversed depth: a tap passes when the area is at
// least as near as the scene.
fn flare_occlusion_patch_taps(center: vec2<f32>, across: vec2<f32>, along: vec2<f32>, patch_depth: f32, n: u32) -> vec3<f32> {{
    let dims = vec2<i32>(textureDimensions({depth}));
    var passed = 0u;
    var on_screen = 0u;
    for (var y = 0u; y < n; y++) {{
        for (var x = 0u; x < n; x++) {{
            let t = (vec2<f32>(f32(x), f32(y)) + 0.5) / f32(n) * 2.0 - 1.0;
            let texel = vec2<i32>(floor(center + t.x * across + t.y * along));
            if (all(texel >= vec2<i32>(0)) && all(texel < dims)) {{
                on_screen++;
                if (patch_depth >= textureLoad({depth}, texel, 0){channel}) {{
                    passed++;
                }}
            }}
        }}
    }}
    return vec3<f32>(f32(passed), f32(on_screen), f32(n * n));
}}

// The same over an upright rectangle.
fn flare_occlusion_taps(center: vec2<f32>, half: vec2<f32>, patch_depth: f32, n: u32) -> vec3<f32> {{
    return flare_occlusion_patch_taps(center, vec2<f32>(half.x, 0.0), vec2<f32>(0.0, half.y), patch_depth, n);
}}

// The games' share (passed over the whole area); 0 for no taps.
fn flare_occlusion_visible(taps: vec3<f32>) -> f32 {{
    if (taps.z <= 0.0) {{
        return 0.0;
    }}
    return taps.x / taps.z;
}}
"
    )
}

#[cfg(test)]
mod tests_occlusion {
    use super::*;

    fn wall(texel: [i32; 2]) -> f32 {
        // A wall at depth 0.5 over the left half of a 256² target; open
        // (cleared, depth 0) on the right.
        if texel[0] < 128 { 0.5 } else { 0.0 }
    }

    fn patch(x: f32, y: f32, depth: f32) -> OcclusionPatch {
        OcclusionPatch { center: [x, y], half: [8.0, 8.0], depth }
    }

    /// Behind the wall nothing passes; clear of it all; across its edge half;
    /// in front of it all. Half off the screen the games' share counts the
    /// off-screen half hidden (14 of 16 columns on screen: 0.875), where the
    /// on-screen share (CE's) says 1: the control that the two rules differ.
    #[test]
    fn taps_measure_the_visible_share_of_the_whole_area() {
        let size = [256, 256];
        let at = |p: OcclusionPatch| flare_taps(wall, size, &p, TAPS);
        assert_eq!(at(patch(64.0, 128.0, 0.25)).visible(), 0.0, "behind the wall");
        assert_eq!(at(patch(192.0, 128.0, 0.25)).visible(), 1.0, "clear of it");
        assert_eq!(at(patch(128.0, 128.0, 0.25)).visible(), 0.5, "across its edge");
        assert_eq!(at(patch(64.0, 128.0, 0.75)).visible(), 1.0, "in front of it");
        let edge = at(patch(250.0, 128.0, 0.25));
        assert_eq!((edge.on_screen, edge.total), (224, 256));
        assert!((edge.visible() - 0.875).abs() < 1e-6, "{edge:?}");
        assert_eq!(edge.visible_on_screen(), Some(1.0));
        let gone = at(patch(-100.0, 128.0, 0.25));
        assert_eq!((gone.visible(), gone.visible_on_screen()), (0.0, None), "wholly off screen");
    }

    /// A camera-facing square straight ahead lands at the centre with the
    /// projection's extent; behind the eye or of no radius there is none.
    #[test]
    fn a_square_ahead_projects_to_the_centre() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_tags::math::RealPoint3d;
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let view = camera.view([200, 100]);
        let p = camera_facing_patch(&view, [10.0, 0.0, 0.0], 1.0).expect("ahead");
        assert!((p.center[0] - 100.0).abs() < 1e-3 && (p.center[1] - 50.0).abs() < 1e-3, "{p:?}");
        // fov 90° vertical: P11 = 1, so 1 unit at 10 is 1/10 of the half height.
        assert!((p.half[1] - 5.0).abs() < 1e-3, "{p:?}");
        let near = camera_facing_patch(&view, [5.0, 0.0, 0.0], 1.0).unwrap();
        assert!((near.half[1] - 2.0 * p.half[1]).abs() < 1e-3 && near.depth > p.depth, "nearer: larger, and deeper in the reversed buffer");
        assert!(camera_facing_patch(&view, [-10.0, 0.0, 0.0], 1.0).is_none());
        assert!(camera_facing_patch(&view, [10.0, 0.0, 0.0], 0.0).is_none());
    }

    /// Under the object view (`View::of_orbit`, whose depth sits in
    /// eye y) the patch spans what the sphere's edge projects to: one radius
    /// up from the centre, along the camera's up, lands `half[1]` pixels
    /// away. The control: the standard reading `P₁₁ / w` gives nothing for a
    /// centred object view.
    #[test]
    fn the_patch_holds_for_the_object_view() {
        use blam_sim::camera::orbiting_camera::OrbitProjection;
        const SIZE: [u32; 2] = [800, 600];
        let camera = OrbitProjection {
            center: [1.0, -2.0, 0.5],
            scale: 1.0,
            yaw: 0.6,
            pitch: 0.25,
            clip_scale: [2.0 * 300.0 / SIZE[0] as f32, 2.0 * 300.0 / SIZE[1] as f32],
            clip_offset: [0.0, 0.0],
            depth_scale: 0.02,
            depth_map: [0.9, -0.1],
            perspective: 0.08,
        };
        let view = View::of_orbit(&camera, SIZE);
        let frame = blam_sim::render::render_view::view_frame_of(&view);
        let center = camera.center;
        let radius = 0.05;
        let p = camera_facing_patch(&view, center, radius).expect("in view");
        let edge: [f32; 3] = std::array::from_fn(|k| center[k] + frame.up[k] * radius);
        let (low, high) = (view.clip(center), view.clip(edge));
        let pixels = (high[1] / high[3] - low[1] / low[3]).abs() * SIZE[1] as f32 * 0.5;
        assert!(pixels > 1.0, "the edge moves on screen: {pixels}");
        assert!((p.half[1] - pixels).abs() < 0.02 * pixels, "the patch's {} px, the edge's {pixels}", p.half[1]);
        let standard = radius * view.projection[1][1].abs() / low[3] * SIZE[1] as f32 * 0.5;
        assert!((standard - pixels).abs() > 0.5 * pixels, "the old reading {standard} must miss the edge's {pixels}");
    }

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    }

    const PROBE_WGSL: &str = r"
struct Params { count: vec4<u32>, patches: array<vec4<f32>, 16> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scene_depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let index = u32(at.x);
    if (index >= params.count.x) { return vec4<f32>(0.0); }
    let center = params.patches[index * 2u];
    let sides = params.patches[index * 2u + 1u];
    let taps = flare_occlusion_patch_taps(center.xy, sides.xy, sides.zw, center.z, params.count.y);
    return vec4<f32>(flare_occlusion_visible(taps), taps.y / taps.z, taps.x, 1.0);
}
";

    fn probe_source() -> String {
        format!("{PROBE_WGSL}{}", flare_taps_wgsl("scene_depth", true))
    }

    /// The function validates over both texture kinds.
    #[test]
    fn the_tap_function_validates() {
        validate(&probe_source());
        let float = format!(
            "@group(0) @binding(0) var zbuffer: texture_2d<f32>;\n{}\n@fragment fn fs() -> @location(0) vec4<f32> {{ return vec4<f32>(flare_occlusion_visible(flare_occlusion_taps(vec2<f32>(4.0), vec2<f32>(2.0), 0.5, 8u))); }}\n",
            flare_taps_wgsl("zbuffer", false)
        );
        validate(&float);
    }

    const OCCLUDER_WGSL: &str = r"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);
}
";

    /// GPU gate: a wall at depth 0.5 over the left half of a 256² depth
    /// buffer. An area behind it reads 0 (the flare draws nothing); the same
    /// area moved clear of it reads 1 (it draws: the control that must
    /// disagree); across the edge 0.5; in front of the wall 1; half off the
    /// screen 0.875 by the games' rule. Each matches the CPU twin. A strip
    /// that reaches past the edge clears it by a quarter, and not at all
    /// turned upright.
    #[test]
    fn a_wall_hides_the_area_and_the_open_screen_does_not() {
        use std::borrow::Cow;
        let Some(gpu) = crate::harness::device::gpu_for("a_wall_hides_the_area_and_the_open_screen_does_not") else { return };
        let device = &gpu.device;
        let size = 256u32;
        let format = wgpu::TextureFormat::Depth32Float;
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flare occlusion test depth"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let occluder_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("occluder"), source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(OCCLUDER_WGSL)) });
        let occluder = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("occluder"),
            layout: None,
            vertex: wgpu::VertexState { module: &occluder_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let probe_source = probe_source();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flare taps probe"), source: wgpu::ShaderSource::Wgsl(Cow::Owned(probe_source)) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flare taps probe"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("flare taps probe"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let out_format = wgpu::TextureFormat::Rgba32Float;
        let probe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("flare taps probe"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: out_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let patches = [patch(64.0, 128.0, 0.25), patch(192.0, 128.0, 0.25), patch(128.0, 128.0, 0.25), patch(64.0, 128.0, 0.75), patch(250.0, 128.0, 0.25)];
        let strip = |sides: [[f32; 2]; 2]| TappedPatch { center: [120.0, 128.0], sides, depth: 0.25 };
        let upright = patches.map(|p| TappedPatch { center: p.center, sides: [[p.half[0], 0.0], [0.0, p.half[1]]], depth: p.depth });
        let tapped: Vec<TappedPatch> = upright.into_iter().chain([strip([[16.0, 0.0], [0.0, 1.0]]), strip([[0.0, 16.0], [1.0, 0.0]])]).collect();
        let mut bytes: Vec<u8> = [tapped.len() as u32, TAPS, 0, 0].iter().flat_map(|word| word.to_le_bytes()).collect();
        bytes.extend(tapped.iter().flat_map(|&patch| TappedPatch::block(Some(patch), 0)));
        // The shader's whole table.
        bytes.resize(16 + 16 * 16, 0);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flare taps probe"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&params, 0, &bytes);
        let out = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flare taps out"),
            size: wgpu::Extent3d { width: 8, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: out_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flare taps probe"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth_view) },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare taps test") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occluder"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&occluder);
            pass.set_scissor_rect(0, 0, size / 2, size);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("flare taps probe"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&probe);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let read = crate::rasterizer::rasterizer_readback::read_back(gpu, &out, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
        let texel = |i: usize| -> [f32; 4] { std::array::from_fn(|k| f32::from_le_bytes(read[(i * 4 + k) * 4..(i * 4 + k) * 4 + 4].try_into().unwrap())) };
        let visible: Vec<f32> = (0..tapped.len()).map(|i| texel(i)[0]).collect();
        println!("flare occlusion gate: visible {visible:?}, edge on-screen share {}", texel(4)[1]);
        assert_eq!(visible[5..], [0.25, 0.0], "the strip across the edge, then turned");
        assert_eq!(visible[0], 0.0, "behind the wall: the flare draws nothing");
        assert_eq!(visible[1], 1.0, "clear of the wall: the flare draws (the control)");
        assert_eq!(visible[2], 0.5, "across the wall's edge");
        assert_eq!(visible[3], 1.0, "in front of the wall");
        assert!((visible[4] - 0.875).abs() < 1e-6, "half off the screen counts its off-screen part hidden: {}", visible[4]);
        assert!((texel(4)[1] - 0.875).abs() < 1e-6);
        for (i, p) in patches.iter().enumerate() {
            assert_eq!(visible[i], flare_taps(wall, [size, size], p, TAPS).visible(), "patch {i}: the GPU and its CPU twin agree");
        }
    }
}
