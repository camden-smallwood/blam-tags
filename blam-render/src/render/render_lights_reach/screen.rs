//! Reach's `stli` (structure lighting info) screen-space lights on the wgpu
//! renderer: stage 10's `render_screenspace_light` for the runtime lights
//! `lights_add_max_light_in_lighting_info` makes (R-E's `MaxLight`s), over
//! the albedo, normal and depth the albedo stage left, added into the
//! accumulation, so structure and objects alike take them.
//!
//! Read in the Xbox 360 symbolled build (X):
//!
//! - **Which**: `bungie light type` 3 `screen space light` only
//!   (`fade_and_process_highest_priority_visible_lights` X `0x826A4280`, 3-reach
//!   §3). Type 2 (inlined: constants in the static shaders' `simple_lights`)
//!   and 4 (re-render: `dynamic_light*` passes with a shadow map) are counted
//!   and left out; types 0 and 1 light nothing here (1 is the analytical light
//!   of what was baked with it, already in the lightmap draws).
//! - **Fade** (`render_screenspace_light`'s "preplaced ss light" branch, X
//!   `0x826A1270`): drawn while the eye is nearer than the instance's `fade
//!   out distance`, scaled by `min(1, (out − d) / (out − start))`.
//! - **Constants** (same): end = `far attenuation bounds` max, ratio = `1 /
//!   (max − min)`; a spot of circle shape has the cone `cos(cutoff / 2)`,
//!   `1 / (cos(size / 2) − cos(cutoff / 2))` (1 under 1e-4) and power =
//!   `hotspot falloff speed`; anything else `−2, 1, 1`; colour = definition
//!   colour × intensity (`light_update_max_light`) × exposure (`/
//!   2^HDR_target_stops`, as the GL preview's `screen_light_exposure` for a
//!   tag light) × the fade. Shader `99 + combo`: +2 for `screen space light
//!   has specular`, +1 for a frustum.
//! - **Geometry** (`light_get_geometry_from_lighting_info_definition`, X
//!   `0x82B770C0`): an omni is a sphere of the far maximum; a spot a frustum
//!   whose aspect is 1 for a circle (or an inlined light), else `1 /
//!   aspect`, angle `2·atan(tan(cutoff / 2) / √aspect)`.
//! - **The pixel math**: the kit's `lights\light_apply_base.hlsl`
//!   (`light_calculation`), ported to WGSL: `cosine = saturate(dot(−l, n) +
//!   0.06)`, `distance = saturate((end − d)·ratio)²`, `angle =
//!   saturate((cos − cutoff)·ratio)^power`, the specular lobe (`50 − 42·n.w /
//!   0.66`) for the specular variant, `albedo.a²`, gloss over 0.9 takes albedo
//!   0.09; `cheap_albedo_blend` 1 (`rasterizer_globals`, as the GL preview).
//!
//! Not the game's: each light is a full-screen triangle; the game draws its
//! sphere or frustum behind a stencil. An omni's falloff is 0 past its far
//! maximum, so the picture is the same; a frustum is kept to its pyramid in
//! the shader (from the light's origin, the aspect on `up` as the GL
//! preview's rotation rows carry it `[inferred: light_build_intermediate_
//! geometry not read]`). Gels and the rebuilt `shader reference` (combo +4,
//! +8) are not drawn.
//!
//! **Which a view takes**: the game picks from the lights in its visible
//! clusters (reach_tag_test `0x140470F10`, `0x140471220`), so a light behind
//! a wall takes no place from one in sight ([`ReachLightPlace`]). Of those
//! (Reach Sapien `0x140B96C10` and `0x140B96250`):
//! - with a `max screenspace dynamic lights` of 0 no screen-space light
//!   draws at all;
//! - a cheap light is no light datum: no cluster lists it, and it draws from
//!   a list of its own, at most [`MOST_CHEAP_LIGHTS`], outside the cap;
//! - an `stli` light always draws, outside the cap;
//! - an object's or effect's `light` takes one of the cap's places by its
//!   tag's priority (`throttle`). It is there or not: Reach fades none in or
//!   out.
//!
//! **Inlined lights** (type 2, [`ReachInlineLights`]) and **re-render
//! lights** (type 4, [`ReachRerenderLights`]) are in the second half of
//! this file. No kit `stli` has either (census of every
//! `levels\**\*.scenario_structure_lighting_info`: 0 of each), so both are
//! gated by synthetic tests only.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::{Arc, LazyLock};
use std::sync::atomic::{AtomicU32, Ordering};

use blam_sim::scenario::scenario_level_assembly_reach::ReachLevelAssembly;
use blam_sim::structures::structure_lighting_info_reach::{BungieLightType, GenericLightShape, GenericLightType, MaxLight, MaxLightKind};

use crate::render::views::render_player_view_reach::ReachSlot;
use crate::render::render_lightmap_shadows_reach::DRAW_HEADER_WGSL;
use crate::render::render_lightmap_shadows_reach::RECORDS_WGSL;
use crate::render::render_lightmap_shadows_reach::WORLD_AT_WGSL;
use crate::render::render_lightmap_shadows_reach::block;
use crate::render::render_lightmap_shadows_reach::mat4_floats;
use crate::render::render_lightmap_shadows_reach::wgsl_stage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::MAT4_IDENTITY;
use crate::render::render_lightmap_shadows::invert4;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::unit_above_or_unchanged;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::objects::light_locations::{LightPartition, LightSearch};
use blam_sim::objects::object_edits::{ObjectEdit, ObjectEdits, ObjectMove};
use blam_sim::objects::object_functions::live::Live;
use blam_sim::objects::object_placement::LevelObjects;
use blam_sim::decorators::decorator_draw::camera_fov_scale;
use blam_sim::render::render_lens_flares_reach::{ListedLight, cone_bounds};
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use blam_tags::math::real_math::cross;
pub(crate) use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
pub(crate) use crate::render::render_lightmap_shadows::CASTS as RERENDER_SHADOW_TAGS;

/// The light quads' tag (drawn only by the lights stage).
pub const REACH_LIGHT: DrawableTags = DrawableTags::LIGHT_VOLUME;
/// The lights stage's entry.
pub const LIGHT: EntryName = EntryName("reach_screen_light");
/// The pick kind of a light quad.
const LIGHT_PICK_KIND: u8 = 12;
/// The lights a view draws when the throttle names no cap `[inferred]`.
pub const DEFAULT_MAX_LIGHTS: usize = 32;

/// What the game lists a light in the level's clusters by
/// (`light_reconnect_to_map`, MCC Reach `0x1410A0680`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachLightPlace {
    /// Where it is looked for: the light itself, or for a lighting info's
    /// spot its near attenuation's start (`0x14109E140`).
    pub point: [f32; 3],
    pub bounds: BoundingSphere,
    pub rank: ReachLightRank,
}

/// What a listed light's priority comes from (Reach Sapien `0x1410A0500`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReachLightRank {
    /// An `stli` light's is the largest there is.
    Preplaced,
    /// A `light` tag's `(near, far)`; none for `never priority cull`.
    Tag(Option<(f32, f32)>),
}

impl ReachLightPlace {
    /// A light looked for at `point` that reaches `end` from `origin`: a
    /// sphere, or along `forward` a cone of full angle `cone`.
    pub fn new(point: [f32; 3], origin: [f32; 3], forward: [f32; 3], cone: Option<f32>, end: f32, rank: ReachLightRank) -> Self {
        let bounds = match cone {
            Some(angle) => cone_bounds(origin, forward, angle, end, 0.0),
            None => BoundingSphere { center: origin, radius: end },
        };
        Self { point, bounds, rank }
    }

    /// This place after its object's move. The radius is its tag's.
    fn moved(&self, by: &ObjectMove) -> Self {
        Self { point: by.point(self.point), bounds: BoundingSphere { center: by.point(self.bounds.center), ..self.bounds }, ..*self }
    }

    /// How the throttle takes this light as `view` lists it; none where its
    /// priority keeps it off the list ([`ListedLight`]).
    fn throttled(&self, view: &View) -> Option<Throttled> {
        let ReachLightRank::Tag(priority) = self.rank else { return Some(Throttled::By(f32::MAX)) };
        let listed = ListedLight { sphere: self.bounds, priority };
        let fov_scale = camera_fov_scale(view);
        (listed.priority_weight(view.position, fov_scale) > 0.0).then(|| listed.priority_from(view.position, fov_scale).map_or(Throttled::Always, Throttled::By))
    }
}

/// How the throttle takes a light a view lists.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Throttled {
    /// `never priority cull`: it draws, and takes a place.
    Always,
    /// By its priority.
    By(f32),
}

/// The lights the throttle's priority list holds.
const MOST_THROTTLED: usize = 256;

/// Which of the `listed` lights of one kind a pass draws, given `most`
/// places (`fade_and_process_highest_priority_visible_lights`, Reach Sapien
/// `0x140B96250`): those never culled, then those whose priority is above
/// that of the first light with no place left. So lights that tie with that
/// one all go, places or not. Highest first; of equals, the one listed first.
fn throttle(listed: impl IntoIterator<Item = (usize, Throttled)>, most: usize) -> Vec<usize> {
    let mut drawn = Vec::new();
    let mut ranked: Vec<(usize, f32)> = Vec::new();
    for (light, taken) in listed {
        match taken {
            Throttled::Always => drawn.push(light),
            Throttled::By(priority) => ranked.push((light, priority)),
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(MOST_THROTTLED);
    let bar = ranked.get(most.saturating_sub(drawn.len())).map_or(0.0, |&(_, priority)| priority);
    drawn.extend(ranked.into_iter().filter(|&(_, priority)| priority > bar).map(|(light, _)| light));
    drawn
}

/// List `lights` (each its place and its object) in `level`'s clusters.
fn list_lights(level: &Level, objects: &LevelObjects, lights: impl Iterator<Item = (Option<ReachLightPlace>, Option<u32>)>) -> LightPartition {
    LightPartition::of_level(
        level,
        lights.map(|(place, owner)| {
            place.map(|place| LightSearch {
                point: place.point,
                bounds: place.bounds,
                falls_back: true,
                owner: owner.and_then(|object| objects.light_owner(object as usize)),
                end: None,
            })
        }),
    )
}

/// One screen-space `stli` light as stage 10 draws it.
#[derive(Debug, Clone, PartialEq)]
pub struct ReachScreenLight {
    pub bsp: u8,
    pub instance: u32,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub left: [f32; 3],
    pub up: [f32; 3],
    /// Definition colour × intensity.
    pub color: [f32; 3],
    pub specular: bool,
    pub fade_out: f32,
    pub fade_start: f32,
    /// `light_attenuation`: end, ratio, cosine cutoff, angle ratio.
    pub attenuation: [f32; 4],
    /// `light_colour_falloff_power.w`.
    pub power: f32,
    /// A spot's frustum: `tan` of the half angle and the aspect on `up`.
    pub frustum: Option<[f32; 2]>,
    /// A cheap light's `closeup fading distance` (RH-FX), or a `light` tag's
    /// `near fading distance`; 0: none. Out within it of the eye, full past
    /// twice it.
    pub near_fading: f32,
    /// The object it is attached to (`LevelObjects::objects` index); a
    /// structure's light has none.
    pub owner: Option<u32>,
    /// None for a cheap light, which no cluster lists.
    pub place: Option<ReachLightPlace>,
    /// What changes of it as the level plays; none while it does not shine.
    pub live: Option<Live<Option<ReachLightNow>>>,
}

/// A changing [`ReachScreenLight`]'s `color` and `attenuation` at one time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachLightNow {
    pub color: [f32; 3],
    pub attenuation: [f32; 4],
}

impl ReachScreenLight {
    /// Whether it shines at `time` on the level's clock.
    pub fn shines(&self, time: f32) -> bool {
        self.live.as_ref().is_none_or(|live| live.at(time).is_some())
    }

    /// This light as it is at `time`, of no colour while it does not shine.
    pub fn at(&self, time: f32) -> Cow<'_, Self> {
        let Some(live) = &self.live else { return Cow::Borrowed(self) };
        let ReachLightNow { color, attenuation } = live.at(time).unwrap_or(ReachLightNow { color: [0.0; 3], attenuation: self.attenuation });
        Cow::Owned(Self { color, attenuation, ..self.clone() })
    }

    /// This light after its object's move. Its reach and cone are its tag's.
    pub fn moved(&self, by: &ObjectMove) -> Self {
        Self {
            position: by.point(self.position),
            forward: by.direction(self.forward),
            left: by.direction(self.left),
            up: by.direction(self.up),
            place: self.place.map(|place| place.moved(by)),
            ..self.clone()
        }
    }
}

/// What the level's `stli` lights were, by what they do.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReachLightCounts {
    pub created: usize,
    pub screen_space: usize,
    pub inlined: usize,
    pub rerender: usize,
    pub uber: usize,
    pub bake_only: usize,
    /// Screen-space lights with no definition or no colour.
    pub dark: usize,
}

/// The cone a definition gives (spot and circle only).
pub fn light_cone(light_type: GenericLightType, shape: GenericLightShape, size: f32, cutoff: f32, falloff: f32) -> [f32; 3] {
    if light_type != GenericLightType::Spot || shape != GenericLightShape::Circle {
        return [-2.0, 1.0, 1.0];
    }
    let c = (cutoff * 0.5).cos();
    let spread = (size * 0.5).cos() - c;
    [c, if spread >= 1e-4 { 1.0 / spread } else { 1.0 }, falloff]
}

/// A spot's frustum (`light_get_geometry_from_lighting_info_definition`):
/// `[tan(angle / 2), aspect]`.
pub fn light_frustum(shape: GenericLightShape, bungie: BungieLightType, aspect: f32, cutoff: f32) -> [f32; 2] {
    let a = if shape == GenericLightShape::Circle || bungie == BungieLightType::InlinedLight || aspect <= 0.0 { 1.0 } else { 1.0 / aspect };
    [(cutoff * 0.5).tan() / a.sqrt(), a]
}

/// The light's fade for an eye at `eye`, `None` past its fade out distance.
pub fn light_fade(light: &ReachScreenLight, eye: [f32; 3]) -> Option<f32> {
    let fade = instance_fade(light.position, eye, light.fade_out, light.fade_start)?;
    if light.near_fading <= 0.0 {
        return Some(fade);
    }
    // The effects' cheap lights (reach_tag_test 0x140372B60, its `gldf`
    // branch) and a `light` tag's (Reach Sapien 0x140B98720): `max(distance
    // / closeup − 1, 0)` held to 1, and a light at 1e-4 or less is not
    // drawn. A tag's is from the light itself, not a frustum's apex.
    let from = light.place.map_or(light.position, |place| place.point);
    let d = (0..3).map(|i| (from[i] - eye[i]).powi(2)).sum::<f32>().sqrt();
    let near = (d / light.near_fading - 1.0).clamp(0.0, 1.0);
    (near > 0.000_1).then_some(fade * near)
}

/// How far `eye` is from an `stli` instance, none from its `fade out
/// distance` on: a max light of any kind is dropped there (X `0x82B75BB0`,
/// Reach Sapien `0x1410A2F80`).
fn instance_distance(position: [f32; 3], eye: [f32; 3], fade_out: f32) -> Option<f32> {
    let d = (0..3).map(|i| (position[i] - eye[i]).powi(2)).sum::<f32>().sqrt();
    (d < fade_out).then_some(d)
}

/// A screen-space `stli` instance's fade by its `fade start` / `fade out`
/// distances (`render_screenspace_light` X `0x826A1270`).
pub fn instance_fade(position: [f32; 3], eye: [f32; 3], fade_out: f32, fade_start: f32) -> Option<f32> {
    let d = instance_distance(position, eye, fade_out)?;
    let span = fade_out - fade_start;
    Some(if span > 0.0 { ((fade_out - d) / span).min(1.0) } else { 1.0 })
}

/// Every screen-space light of `assembly`'s BSPs, and the counts by kind.
pub fn reach_screen_lights(assembly: &ReachLevelAssembly) -> (Vec<ReachScreenLight>, ReachLightCounts) {
    let mut counts = ReachLightCounts::default();
    let mut out = Vec::new();
    for bsp in &assembly.bsps {
        let info = assembly.lighting_info.iter().find(|(b, _)| *b == bsp.index).map(|(_, info)| info);
        for light in &bsp.lights {
            counts.created += 1;
            match light.kind {
                MaxLightKind::BakeOnly => counts.bake_only += 1,
                MaxLightKind::Uber => counts.uber += 1,
                MaxLightKind::Inlined => counts.inlined += 1,
                MaxLightKind::Rerender => counts.rerender += 1,
                MaxLightKind::ScreenSpace => {
                    counts.screen_space += 1;
                    match info.and_then(|info| screen_light(light, info)) {
                        Some(made) => out.push(made),
                        None => counts.dark += 1,
                    }
                }
            }
        }
    }
    (out, counts)
}

fn screen_light(light: &MaxLight, info: &blam_sim::structures::structure_lighting_info_reach::StructureLightingInfo) -> Option<ReachScreenLight> {
    let instance = info.instances.get(light.instance as usize)?;
    let definition = info.definition_of(instance)?;
    let color = [light.color.red, light.color.green, light.color.blue];
    if color.iter().map(|c| c.abs()).sum::<f32>() <= 1e-4 {
        return None;
    }
    let forward = unit_above_or_unchanged([light.forward.i, light.forward.j, light.forward.k], 1e-6);
    let up = unit_above_or_unchanged([light.up.i, light.up.j, light.up.k], 1e-6);
    let left = unit_above_or_unchanged(cross(up, forward), 1e-6);
    let far = definition.far_attenuation_bounds;
    let [cutoff, ratio, power] = light_cone(definition.light_type, definition.shape, definition.hotspot_size, definition.hotspot_cutoff_size, definition.hotspot_falloff_speed);
    let span = far.upper - far.lower;
    let position = light.origin.to_array();
    let frustum = (definition.light_type == GenericLightType::Spot).then(|| light_frustum(definition.shape, instance.bungie_light_type, definition.aspect, definition.hotspot_cutoff_size));
    Some(ReachScreenLight {
        bsp: light.bsp,
        instance: light.instance,
        position,
        forward,
        left,
        up,
        color,
        specular: instance.flags.screen_space_light_has_specular,
        fade_out: light.fade_out_distance,
        fade_start: light.fade_start_distance,
        attenuation: [far.upper, if span > 0.0 { 1.0 / span } else { 1.0e4 }, cutoff, ratio],
        power,
        frustum,
        near_fading: 0.0,
        owner: None,
        place: Some(ReachLightPlace::new(light.lens_flare_position.to_array(), position, forward, frustum.map(|[tangent, _]| 2.0 * tangent.atan()), far.upper, ReachLightRank::Preplaced)),
        live: None,
    })
}

/// Whether a light stays with the objects in `hidden` left out.
fn owner_shown(owner: Option<u32>, hidden: &HashSet<u32>) -> bool {
    owner.is_none_or(|object| !hidden.contains(&object))
}

/// The cheap lights a view's own list for them holds (Reach Sapien
/// `0x140B95CB0`).
pub const MOST_CHEAP_LIGHTS: usize = 120;

/// The lights `view` draws at `time` on the level's clock, each with its
/// fade: of those that shine then and are `considered` (by place in
/// `lights`; a cheap light always is), the ones in range that the module
/// doc's rules take at a cap of `max`; none of an object in `hidden`. A
/// light the throttle took keeps its place where its near fade then drops
/// it.
pub fn lights_for_view(lights: &[ReachScreenLight], view: &View, time: f32, max: usize, hidden: &HashSet<u32>, considered: &dyn Fn(usize) -> bool) -> Vec<(usize, f32)> {
    if max == 0 {
        return Vec::new();
    }
    let faded = |i: usize| light_fade(&lights[i], view.position).map(|fade| (i, fade));
    let (mut drawn, mut preplaced, mut throttled) = (Vec::new(), Vec::new(), Vec::new());
    for (i, light) in lights.iter().enumerate().filter(|(_, light)| owner_shown(light.owner, hidden) && light.shines(time)) {
        match light.place {
            None => drawn.extend(faded(i)),
            Some(_) if !considered(i) => {}
            Some(place) => match place.rank {
                ReachLightRank::Preplaced => preplaced.extend(faded(i)),
                ReachLightRank::Tag(_) => throttled.extend(place.throttled(view).map(|taken| (i, taken))),
            },
        }
    }
    drawn.truncate(MOST_CHEAP_LIGHTS);
    drawn.extend(preplaced);
    drawn.extend(throttle(throttled, max).into_iter().filter_map(faded));
    drawn
}

/// `light_apply_base.hlsl`'s `default_ps` in WGSL (module doc).
pub fn light_apply_source() -> String {
    format!(
        r"struct Draw {{
{DRAW_HEADER_WGSL}    inverse_view_proj: mat4x4<f32>,
    // The light; w: the far attenuation end.
    position: vec4<f32>,
    // w: the far attenuation ratio.
    forward: vec4<f32>,
    // w: the cosine cutoff.
    left: vec4<f32>,
    // w: the angle falloff ratio.
    up: vec4<f32>,
    // Exposed colour; w: the angle falloff power.
    colour: vec4<f32>,
    // x: tan of the frustum's half angle; y: its aspect on up; z: a frustum;
    // w: the specular variant.
    frustum: vec4<f32>,
    // The eye.
    eye_position: vec4<f32>,
    // The light's screen rectangle in NDC (min x, min y, max x, max y):
    // what the triangle covers ([`light_rect`]).
    rect: vec4<f32>,
}};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var zbuffer: texture_2d<f32>;
@group(1) @binding(2) var albedo_buffer: texture_2d<f32>;
@group(1) @binding(4) var normal_buffer: texture_2d<f32>;
{RECORDS_WGSL}
{WORLD_AT_WGSL}
struct VsOut {{
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) fade: f32,
}};

// The full-screen triangle (corners −1 and 3), its [−1, 1] square laid on
// the light's rectangle. The rectangle is in the view's NDC (y up); the
// renderer draws every pass with y = −y (`to_clip`, and `world_at` reads
// rows that way), so the rectangle is flipped the same way: unflipped, it
// lit the rows mirrored about the middle, and the frame caches' picture
// lost the light where the full-screen one had it (30_settlement).
@vertex
fn vs_light(@location(0) position: vec3<f32>, @builtin(instance_index) i: u32) -> VsOut {{
    var out: VsOut;
    let t = (position.xy + vec2<f32>(1.0)) * 0.5;
    let p = mix(draw.rect.xy, draw.rect.zw, t);
    out.clip = vec4<f32>(p.x, -p.y, 0.0, 1.0);
    out.fade = records[i].fade.x;
    return out;
}}

@fragment
fn fs_light(i: VsOut) -> @location(0) vec4<f32> {{
    let pix = vec2<i32>(i.clip.xy);
    let depth = textureLoad(zbuffer, pix, 0).r;
    if (depth <= 0.0) {{
        discard;
    }}
    let w = world_at(i.clip.xy, depth);
    // The game draws each light's sphere (or frustum), so a pixel whose
    // view ray misses the sphere of the far attenuation end takes nothing,
    // whatever position a far depth rebuilds (`world_at` is imprecise far
    // out): the ray's closest approach to the light, against the end. The
    // rectangle the frame caches draw ([`light_rect`]) bounds that sphere,
    // so both paths light the same pixels.
    let ray = normalize(w - draw.eye_position.xyz);
    let to_light = draw.position.xyz - draw.eye_position.xyz;
    let along_ray = max(dot(to_light, ray), 0.0);
    let closest = to_light - ray * along_ray;
    if (dot(closest, closest) > draw.position.w * draw.position.w) {{
        discard;
    }}
    let to_fragment = w - draw.position.xyz;
    let distance = length(to_fragment);
    if (distance <= 0.0) {{
        discard;
    }}
    let along = dot(to_fragment, draw.forward.xyz);
    if (draw.frustum.z > 0.5) {{
        let reach = along * draw.frustum.x;
        if (along <= 0.0 || abs(dot(to_fragment, draw.left.xyz)) > reach || abs(dot(to_fragment, draw.up.xyz)) > reach * draw.frustum.y) {{
            discard;
        }}
    }}
    let l = to_fragment / distance;
    let normal = textureLoad(normal_buffer, pix, 0) * 2.0 - 1.0;
    let n = normal.xyz;
    var albedo = textureLoad(albedo_buffer, pix, 0);
    albedo.w = albedo.w * albedo.w;
    let cosine_lobe = clamp(dot(-l, n) + 0.06, 0.0, 1.0);
    var distance_falloff = clamp((draw.position.w - distance) * draw.forward.w, 0.0, 1.0);
    distance_falloff = distance_falloff * distance_falloff;
    let angle = clamp((along / distance - draw.left.w) * draw.up.w, 0.0, 1.0);
    let angle_falloff = select(0.0, pow(angle, draw.colour.w), angle > 0.0);
    var specular_lobe = vec3<f32>(0.0);
    if (normal.w < 1.0) {{
        let power = 50.0 - (50.0 - 8.0) * normal.w / 0.66;
        let view_dir = -normalize(w - draw.eye_position.xyz);
        let view_dot_normal = dot(view_dir, n);
        let reflected = view_dot_normal * n * 2.0 - view_dir;
        let s = max(clamp(dot(-l, reflected), 0.0, 1.0), 1e-8);
        specular_lobe = pow(s, power) * (1.0 + power) * mix(vec3<f32>(1.0), albedo.rgb, 1.0);
    }}
    if (normal.w > 0.9) {{
        albedo = vec4<f32>(0.09, 0.09, 0.09, 0.0);
    }}
    let irradiance = draw.colour.rgb * distance_falloff * angle_falloff * i.fade;
    var lobes = cosine_lobe / 3.14159265 * albedo.rgb;
    if (draw.frustum.w > 0.5) {{
        lobes = lobes + specular_lobe * albedo.a;
    }}
    return vec4<f32>(irradiance * lobes, 0.0);
}}
"
    )
}

/// Added into the accumulation (RGB), no depth, nothing culled.
pub fn light_state() -> PassState {
    let mut state = PassState { depth_write: false, cull: CullKey::NONE, ..PassState::blended(BlendKey::additive()) };
    state.write_mask = [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0];
    state
}

/// The whole screen as a light's rectangle (NDC).
pub const FULL_SCREEN_RECT: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// The screen rectangle (NDC: min x, min y, max x, max y) a light reaching
/// `end` from `position` can light, seen by `view`: the bounds of its
/// sphere's box projected, a pixel wider each side; the whole screen when
/// the box reaches from in front of the eye to behind it, none when all of
/// it is behind.
///
/// FRAME-PERF: every light drew the whole screen (30_settlement's start
/// view: 33 of its 40 GPU ms at 2460×1568); the game draws each light's
/// sphere or frustum (`light_get_geometry_from_lighting_info_definition`).
/// The light adds nothing past its far end (`distance_falloff` is 0 there),
/// so a pixel outside the rectangle took nothing: the picture is the same.
pub fn light_rect(view: &View, position: [f32; 3], end: f32) -> [f32; 4] {
    use blam_sim::render::render_view::mat_vec;
    let vp = view.view_projection();
    let r = end.max(0.0);
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    let clips: Vec<[f32; 4]> = (0..8)
        .map(|corner: u32| {
            let p: [f32; 3] = std::array::from_fn(|k| position[k] + if corner >> k & 1 == 1 { r } else { -r });
            mat_vec(&vp, [p[0], p[1], p[2], 1.0])
        })
        .collect();
    // All behind the eye's plane: nothing on screen.
    if clips.iter().all(|clip| clip[3] <= 0.0) {
        return [2.0; 4];
    }
    for clip in clips {
        // Reaching to or behind the eye's plane: unbounded on screen.
        if clip[3].is_nan() || clip[3] <= 1e-4 {
            return FULL_SCREEN_RECT;
        }
        for k in 0..2 {
            let ndc = clip[k] / clip[3];
            lo[k] = lo[k].min(ndc);
            hi[k] = hi[k].max(ndc);
        }
    }
    let pad = [2.0 / view.size[0].max(1) as f32, 2.0 / view.size[1].max(1) as f32];
    let (x0, y0) = ((lo[0] - pad[0]).max(-1.0), (lo[1] - pad[1]).max(-1.0));
    // Off the screen: an empty rectangle (min = max), no pixel.
    [x0, y0, (hi[0] + pad[0]).min(1.0).max(x0), (hi[1] + pad[1]).min(1.0).max(y0)]
}

const SCREEN_CORNERS: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];

/// The full-screen triangle every light draws. They share its buffers, so
/// one light's upload serves those a turn of the camera brings in.
pub fn screen_triangle(material: MaterialId) -> MeshDesc {
    static VERTICES: LazyLock<Arc<[u8]>> = LazyLock::new(|| SCREEN_CORNERS.iter().flatten().flat_map(|v| v.to_le_bytes()).collect());
    static INDICES: LazyLock<Arc<[u32]>> = LazyLock::new(|| Arc::from([0, 1, 2]));
    MeshDesc {
        layout: position_layout(),
        vertices: Arc::clone(&VERTICES),
        indices: Arc::clone(&INDICES),
        parts: vec![MeshPart { index_start: 0, index_count: 3, material, kind: PartKind::Opaque, sort: None }],
        streams: Vec::new(),
        bounds: Aabb::from_points(SCREEN_CORNERS),
    }
}

/// The frame targets a light reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LightTargets {
    pub depth: TargetRef,
    pub albedo: TargetRef,
    pub normal: TargetRef,
}

/// One light's pass.
pub struct ReachLightMaterial {
    light: ReachScreenLight,
    /// The colour's exposure (`g_exposure.r` at the view's stops, `f32`
    /// bits), shared by every light ([`ReachLights::set_exposure`]).
    exposure: Arc<AtomicU32>,
    targets: LightTargets,
    layout: VertexLayoutId,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl ReachLightMaterial {
    /// The pass of `light`, its WGSL `source` ([`light_apply_source`]).
    fn entry(light: ReachScreenLight, exposure: &Arc<AtomicU32>, targets: LightTargets, source: &Arc<str>) -> MaterialEntry {
        MaterialEntry {
            passes: Arc::new(ReachLightMaterial {
                light,
                exposure: Arc::clone(exposure),
                targets,
                layout: position_layout().id(),
                vertex: wgsl_stage("reach screen light", source, "vs_light"),
                fragment: wgsl_stage("reach screen light", source, "fs_light"),
            }),
        }
    }

    /// The block after the header of `l`, this pass's light as the frame has
    /// it, for a view whose view-projection inverts to `inverse` from `eye`.
    pub fn values(&self, l: &ReachScreenLight, inverse: &blam_sim::render::render_view::Mat4, eye: [f32; 3]) -> Vec<f32> {
        let mut values: Vec<f32> = mat4_floats(inverse).collect();
        let v4 = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let exposure = f32::from_bits(self.exposure.load(Ordering::Relaxed));
        let colour = l.color.map(|c| c * exposure);
        let (tan, aspect, frustum) = l.frustum.map_or((1.0, 1.0, 0.0), |[t, a]| (t, a, 1.0));
        for row in [
            v4(l.position, l.attenuation[0]),
            v4(l.forward, l.attenuation[1]),
            v4(l.left, l.attenuation[2]),
            v4(l.up, l.attenuation[3]),
            v4(colour, l.power),
            [tan, aspect, frustum, if l.specular { 1.0 } else { 0.0 }],
            v4(eye, 1.0),
        ] {
            values.extend(row);
        }
        values
    }
}

impl MaterialPasses for ReachLightMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == LIGHT).then(|| PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: self.layout, interface: None, state: light_state() })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|s| s.id() == id).cloned()
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let _ = entry;
        let point = SamplerState::point_clamp();
        vec![MaterialTexture::frame(self.targets.depth, point), MaterialTexture::frame(self.targets.albedo, point), MaterialTexture::frame(self.targets.normal, point)]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        let inverse = invert4(&draw.view.view_projection()).unwrap_or(MAT4_IDENTITY);
        let light = self.light.at(draw.scene.constants.view.time);
        let mut values = self.values(&light, &inverse, draw.view.position);
        let rect = if crate::render::render::frame_caches_off("lights") {
            FULL_SCREEN_RECT
        } else {
            light_rect(draw.view, light.position, light.attenuation[0])
        };
        values.extend(rect);
        block(&values)
    }
}

/// The level's screen-space lights in the scene, and each view's stage.
pub struct ReachLights {
    pub lights: Vec<ReachScreenLight>,
    pub counts: ReachLightCounts,
    /// Per light, its scene instance.
    pub instances: Vec<u32>,
    /// `max screenspace dynamic lights`.
    pub max: usize,
    /// Every light's colour exposure (`g_exposure.r`, `f32` bits).
    pub exposure: Arc<AtomicU32>,
    /// The frame's time on the level's clock (`f32` bits).
    time: Arc<AtomicU32>,
    targets: LightTargets,
    /// The level's hidden objects, whose lights do not draw.
    pub hidden: HiddenObjects,
    /// The clusters that list each light ([`Self::connect`]).
    pub partition: LightPartition,
}

impl ReachLights {
    /// The exposure (`g_exposure.r`) every light's colour takes from the
    /// next draw on (the level sets it per view).
    pub fn set_exposure(&self, exposure: f32) {
        self.exposure.store(exposure.to_bits(), Ordering::Relaxed);
    }

    /// The next frame's time on the level's clock.
    pub fn set_frame_time(&self, time: f32) {
        self.time.store(time.to_bits(), Ordering::Relaxed);
    }

    /// A triangle and material per light in `scene`, the colour exposed at
    /// `exposure`.
    pub fn build(scene: &mut Scene, lights: Vec<ReachScreenLight>, counts: ReachLightCounts, targets: LightTargets, exposure: f32, max: usize) -> Self {
        let source: Arc<str> = Arc::from(light_apply_source());
        let mut instances = Vec::with_capacity(lights.len());
        let exposure = Arc::new(AtomicU32::new(exposure.to_bits()));
        for (index, light) in lights.iter().enumerate() {
            scene.materials.push(ReachLightMaterial::entry(light.clone(), &exposure, targets, &source));
            scene.meshes.push(MeshEntry { desc: screen_triangle(MaterialId((scene.materials.len() - 1) as u32)) });
            scene.instances.push(Instance {
                mesh: MeshId((scene.meshes.len() - 1) as u32),
                transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: REACH_LIGHT,
                pick: PickId::new(LIGHT_PICK_KIND, index as u32),
            });
            instances.push((scene.instances.len() - 1) as u32);
        }
        Self { lights, counts, instances, max, exposure, time: Arc::default(), targets, hidden: HiddenObjects::default(), partition: LightPartition::default() }
    }

    /// List each light in `level`'s clusters, from where it and the one of
    /// `objects` it hangs on now are.
    pub fn connect(&mut self, level: &Level, objects: &LevelObjects) {
        self.partition = list_lights(level, objects, self.lights.iter().map(|light| (light.place, light.owner)));
    }

    /// These lights after an edit of the level's objects, each light's pass
    /// in `scene` set to match: a moved object's follow it, one that is
    /// gone takes its lights with it. The exposure is shared. `level` lists
    /// them again, by the edited `objects`, where the edit had any of them.
    pub fn edited(&self, level: Option<&Level>, objects: &LevelObjects, scene: &mut Scene, edits: &ObjectEdits) -> Self {
        let mut out = Self {
            lights: Vec::with_capacity(self.lights.len()),
            counts: self.counts,
            instances: Vec::with_capacity(self.lights.len()),
            max: self.max,
            exposure: Arc::clone(&self.exposure),
            time: Arc::clone(&self.time),
            targets: self.targets,
            hidden: self.hidden.clone(),
            partition: self.partition.clone(),
        };
        let source: Arc<str> = Arc::from(light_apply_source());
        for (light, &instance) in self.lights.iter().zip(&self.instances) {
            let light = match edits.of(light.owner) {
                Some(ObjectEdit::Gone) => continue,
                Some(ObjectEdit::Moved(by)) => {
                    let moved = light.moved(&by);
                    let material = ReachLightMaterial::entry(moved.clone(), &self.exposure, self.targets, &source);
                    scene.set_volume(instance, blam_tags::math::matrix_math::IDENTITY_TRANSFORM, material);
                    moved
                }
                None => light.clone(),
            };
            out.lights.push(light);
            out.instances.push(instance);
        }
        if let Some(level) = level.filter(|_| self.lights.iter().any(|light| edits.of(light.owner).is_some())) {
            out.connect(level, objects);
        }
        out
    }

    /// The lights `view` draws, each with its fade.
    pub fn for_view(&self, view: &View) -> Vec<(usize, f32)> {
        lights_for_view(&self.lights, view, f32::from_bits(self.time.load(Ordering::Relaxed)), self.max, &self.hidden.current(), &self.partition.considered(view))
    }

    /// This view's lights stage (stage 10), or none with no light in range.
    pub fn stages(&self, view: &View) -> Vec<(ReachSlot, StageDesc)> {
        let drawn: Vec<(u32, f32)> = self.for_view(view).into_iter().map(|(i, fade)| (self.instances[i], fade)).collect();
        if drawn.is_empty() {
            return Vec::new();
        }
        vec![(ReachSlot::Lights, lights_stage(view, drawn))]
    }
}

/// Stage 10 over `visible` (each light's quad with its fade).
pub fn lights_stage(view: &View, visible: Vec<(u32, f32)>) -> StageDesc {
    StageDesc {
        name: "reach screen lights",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
        select: Select { tags: REACH_LIGHT, pass: PassFilter::All },
        entry: LIGHT,
        order: DrawOrder::StateSorted,
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: visible, objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

// ---------------------------------------------------------------------------
// Inlined lights (type 2): the static shaders' `simple_lights` constants.
//
// Read in X: `add_simple_light_callback` (`0x826A4C90`) per visible max
// light of kind `inlined`, `c_lights_view::add_simple_light_to_draw_list`
// (`0x826A4040`: at most 8; a far bound of 0 or less takes 5) and
// `initialize_simple_light` (`0x826A3ED0`) for the 80-byte record the
// kit's `lights\simple_lights.hlsl` reads as five float4 per light
// (`simple_lights[k_max_inline_lights][5]`, `k_max_inline_lights` 8):
//
// | Row | xyz | w |
// |---|---|---|
// | 0 | position | 0 |
// | 1 | −forward (the shader dots it with fragment→light) | 0 (`sphere`, unused) |
// | 2 | colour | 0 (`smooth`, unused) |
// | 3 | cosine cutoff, angle falloff ratio, angle falloff power | 0 |
// | 4 | far end², far end, 1 / max(end − start, 1e-4) | 0 |
//
// The colour is the max light's (definition colour × intensity) with no
// exposure: the static shaders apply `g_exposure` to everything they sum.
// Nor does an `stli` light's own distance fade reach it (Reach Sapien
// `0x140B956D0`, and `0x140B97710` for a re-render light): only the range
// gate does.
//
// Which: of the lights the walk collected and in range, those `throttle`
// takes at the throttle's `max gpu dynamic lights` (Reach Sapien
// `0x140B95FB0`), of which the first 8 are kept. An `stli` light's priority
// is the largest there is, so more of them than places leaves none.

/// `k_max_inline_lights`.
pub const MAX_SIMPLE_LIGHTS: usize = 8;
/// Float4 rows per light.
pub const SIMPLE_LIGHT_ROWS: usize = 5;
/// The far bound `add_simple_light_to_draw_list` puts in place of one at or
/// under 0.
pub const DEFAULT_SIMPLE_LIGHT_RANGE: f32 = 5.0;

/// One inlined or re-render `stli` light.
#[derive(Debug, Clone, PartialEq)]
pub struct ReachSimpleLight {
    pub bsp: u8,
    pub instance: u32,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// Definition colour × intensity.
    pub color: [f32; 3],
    /// Cosine cutoff, angle falloff ratio, angle falloff power.
    pub cone: [f32; 3],
    /// `far attenuation bounds` (lower, upper).
    pub far: [f32; 2],
    pub fade_out: f32,
    /// Whether the definition is a spot (it has a cone).
    pub spot: bool,
    /// As [`ReachScreenLight::owner`].
    pub owner: Option<u32>,
    pub place: ReachLightPlace,
    /// Its color as the level plays, where it changes; none while it does
    /// not shine.
    pub live: Option<Live<Option<[f32; 3]>>>,
}

impl ReachSimpleLight {
    /// This light as it is at `time` on the level's clock; none while it
    /// does not shine.
    pub fn at(&self, time: f32) -> Option<Cow<'_, Self>> {
        match &self.live {
            Some(live) => live.at(time).map(|color| Cow::Owned(Self { color, ..self.clone() })),
            None => Some(Cow::Borrowed(self)),
        }
    }

    /// This light after its object's move.
    pub fn moved(&self, by: &ObjectMove) -> Self {
        Self { position: by.point(self.position), forward: by.direction(self.forward), up: by.direction(self.up), place: self.place.moved(by), ..self.clone() }
    }
}

/// The cone the callback writes: R-E's inline parameters (non-omni:
/// `cos(cutoff / 2)` and the ratio; X `0x826A4C90` tests only the type, not
/// the shape, unlike the screen-space light's [`light_cone`]); an omni the
/// screen light's `−2, 1` `[inferred: the omni branch is not in the
/// decompile]`; the power is `hotspot falloff speed`.
pub fn inline_cone(cone: Option<(f32, f32)>, falloff: f32) -> [f32; 3] {
    match cone {
        Some((cutoff, ratio)) => [cutoff, ratio, falloff],
        None => [-2.0, 1.0, falloff],
    }
}

/// Every light of `kind` (inlined or re-render) of `assembly`'s BSPs.
pub fn reach_simple_lights(assembly: &ReachLevelAssembly, kind: MaxLightKind) -> Vec<ReachSimpleLight> {
    assembly
        .bsps
        .iter()
        .flat_map(|bsp| bsp.lights.iter())
        .filter(|light| light.kind == kind)
        .filter_map(|light| {
            let inline = light.inline?;
            let color = [light.color.red, light.color.green, light.color.blue];
            let position = light.origin.to_array();
            let forward = unit_above_or_unchanged([light.forward.i, light.forward.j, light.forward.k], 1e-6);
            let angle = inline.cone.map(|(cutoff, _)| 2.0 * cutoff.clamp(-1.0, 1.0).acos());
            (color.iter().map(|c| c.abs()).sum::<f32>() > 1e-4).then(|| ReachSimpleLight {
                bsp: light.bsp,
                instance: light.instance,
                position,
                forward,
                up: unit_above_or_unchanged([light.up.i, light.up.j, light.up.k], 1e-6),
                color,
                cone: inline_cone(inline.cone, inline.falloff),
                far: [inline.range.lower, inline.range.upper],
                fade_out: light.fade_out_distance,
                spot: inline.cone.is_some(),
                owner: None,
                place: ReachLightPlace::new(light.lens_flare_position.to_array(), position, forward, angle, inline.range.upper, ReachLightRank::Preplaced),
                live: None,
            })
        })
        .collect()
}

/// `initialize_simple_light`'s record for `light` (table above).
pub fn simple_light_rows(light: &ReachSimpleLight) -> [[f32; 4]; SIMPLE_LIGHT_ROWS] {
    let end = if light.far[1] > 0.0 { light.far[1] } else { DEFAULT_SIMPLE_LIGHT_RANGE };
    let p = light.position;
    let f = light.forward;
    let c = light.color;
    [
        [p[0], p[1], p[2], 0.0],
        [-f[0], -f[1], -f[2], 0.0],
        [c[0], c[1], c[2], 0.0],
        [light.cone[0], light.cone[1], light.cone[2], 0.0],
        [end * end, end, 1.0 / (end - light.far[0]).max(1e-4), 0.0],
    ]
}

/// The kit's `calculate_simple_light` on one record, behind its bounding
/// test (`dist² >= row 4.x` skips the light): `(radiance, fragment→light)`.
/// The CPU reference the shaders' reading is checked against.
#[cfg(test)]
pub fn simple_light_radiance(rows: &[[f32; 4]; SIMPLE_LIGHT_ROWS], world: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
    let to_light: [f32; 3] = std::array::from_fn(|i| rows[0][i] - world[i]);
    let d2: f32 = to_light.iter().map(|v| v * v).sum();
    if d2 >= rows[4][0] {
        return None;
    }
    let d = d2.sqrt();
    let l = to_light.map(|v| v / d);
    let distance = ((rows[4][1] - d) * rows[4][2]).clamp(0.0, 1.0).powi(2);
    let cosine = l[0] * rows[1][0] + l[1] * rows[1][1] + l[2] * rows[1][2];
    let angle = ((cosine - rows[3][0]) * rows[3][1]).clamp(0.0, 1.0);
    // `safe_pow`: 0 stays 0.
    let angle = if angle > 0.0 { angle.powf(rows[3][2]).abs() } else { 0.0 };
    Some((std::array::from_fn(|i| rows[2][i] * distance * angle), l))
}

/// What the static shaders read: `simple_light_count` and the 40 rows of
/// `simple_lights` (unused lights zero).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SimpleLightConstants {
    pub count: u32,
    pub rows: Vec<[f32; 4]>,
}

impl SimpleLightConstants {
    /// No light: count 0, every row zero.
    pub fn none() -> Self {
        Self { count: 0, rows: vec![[0.0; 4]; MAX_SIMPLE_LIGHTS * SIMPLE_LIGHT_ROWS] }
    }

    /// `lights`, in order, at most 8.
    pub fn of(lights: &[&ReachSimpleLight]) -> Self {
        let mut out = Self::none();
        for (k, light) in lights.iter().take(MAX_SIMPLE_LIGHTS).enumerate() {
            out.rows[k * SIMPLE_LIGHT_ROWS..(k + 1) * SIMPLE_LIGHT_ROWS].copy_from_slice(&simple_light_rows(light));
            out.count = k as u32 + 1;
        }
        out
    }
}

/// The lights `view` takes, in the order the throttle has them: of those
/// `considered` (by place in `lights`) and in range, the ones `throttle`
/// keeps at `cap` places; none of an object in `hidden`.
pub fn simple_lights_for_view(lights: &[ReachSimpleLight], view: &View, cap: usize, hidden: &HashSet<u32>, considered: &dyn Fn(usize) -> bool) -> Vec<usize> {
    let listed = lights
        .iter()
        .enumerate()
        .filter(|(i, light)| owner_shown(light.owner, hidden) && considered(*i) && instance_distance(light.position, view.position, light.fade_out).is_some())
        .filter_map(|(i, light)| Some((i, light.place.throttled(view)?)));
    throttle(listed, cap)
}

/// The level's inlined lights and the constants of the last view.
pub struct ReachInlineLights {
    pub lights: Vec<ReachSimpleLight>,
    /// `max gpu dynamic lights`. The shaders hold 8 whatever it is.
    pub cap: usize,
    /// The level's hidden objects, whose lights are not listed.
    pub hidden: HiddenObjects,
    /// The clusters that list each light ([`Self::connect`]).
    pub partition: LightPartition,
    /// As [`ReachLights`]'.
    time: Arc<AtomicU32>,
    /// An edit's copy shares it: the materials read the loaded lights'.
    current: Arc<std::sync::Mutex<Arc<SimpleLightConstants>>>,
}

impl ReachInlineLights {
    pub fn new(lights: Vec<ReachSimpleLight>, max_gpu_lights: usize, hidden: HiddenObjects) -> Self {
        Self {
            lights,
            cap: max_gpu_lights,
            hidden,
            partition: LightPartition::default(),
            time: Arc::default(),
            current: Arc::new(std::sync::Mutex::new(Arc::new(SimpleLightConstants::none()))),
        }
    }

    /// As [`ReachLights::set_frame_time`].
    pub fn set_frame_time(&self, time: f32) {
        self.time.store(time.to_bits(), Ordering::Relaxed);
    }

    /// As [`ReachLights::connect`].
    pub fn connect(&mut self, level: &Level, objects: &LevelObjects) {
        self.partition = list_lights(level, objects, self.lights.iter().map(|light| (Some(light.place), light.owner)));
    }

    /// These lights after an edit of the level's objects: a moved object's
    /// follow it, one that is gone takes its lights with it. The view's
    /// constants are shared, so every material reads the copy's. `level` and
    /// `objects` as [`ReachLights::edited`] takes them.
    pub fn edited(&self, level: Option<&Level>, objects: &LevelObjects, edits: &ObjectEdits) -> Self {
        let lights = self.lights.iter().filter_map(|light| match edits.of(light.owner) {
            Some(ObjectEdit::Gone) => None,
            Some(ObjectEdit::Moved(by)) => Some(light.moved(&by)),
            None => Some(light.clone()),
        });
        let mut out = Self {
            lights: lights.collect(),
            cap: self.cap,
            hidden: self.hidden.clone(),
            partition: self.partition.clone(),
            time: Arc::clone(&self.time),
            current: Arc::clone(&self.current),
        };
        if let Some(level) = level.filter(|_| self.lights.iter().any(|light| edits.of(light.owner).is_some())) {
            out.connect(level, objects);
        }
        out
    }

    /// The constants for `view` (`build_simple_light_draw_list` once per
    /// view), kept for [`Self::constants`].
    pub fn set_view(&self, view: &View) -> Arc<SimpleLightConstants> {
        let time = f32::from_bits(self.time.load(Ordering::Relaxed));
        let now: Vec<Option<Cow<'_, ReachSimpleLight>>> = self.lights.iter().map(|light| light.at(time)).collect();
        let considered = self.partition.considered(view);
        let chosen: Vec<&ReachSimpleLight> = simple_lights_for_view(&self.lights, view, self.cap, &self.hidden.current(), &|i| now[i].is_some() && considered(i))
            .into_iter()
            .filter_map(|i| now[i].as_deref())
            .collect();
        let made = Arc::new(SimpleLightConstants::of(&chosen));
        *self.current.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::clone(&made);
        made
    }

    /// The last view's constants (none before any view).
    pub fn constants(&self) -> Arc<SimpleLightConstants> {
        Arc::clone(&self.current.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }
}

// ---------------------------------------------------------------------------
// Re-render lights (type 4): `render_cpu_light_with_shadow`.
//
// Each light redraws what it reaches with the `dynamic_light` entry (pass
// 5; MCC picks `dynamic_light_hq_shadows`, 24, with its `high_quality_
// shadows` globals, both 1 by default, 1-reach §1.3), added into the
// accumulation in stage 10. The kit's `templated\entry_points.hlsl`
// `default_dynamic_light_ps` reads the light as **simple light 0**
// (`calculate_simple_light(0, …)`: the record above, count 1), projects the
// fragment by `Shadow_Projection`, compares in the light's map when
// `dynamic_light_shadowing` is set (PCF 3×3, or 5×5 at high resolution; the
// bias is forced to 0), and outputs `radiance · g_exposure.r · unshadowed`.
// `p_vmf_lighting_constant_1` carries the light's forward (and a half pixel
// the forced-0 bias never reads).
//
// Not read (open in 5-reach §C5): `c_lights_view::render` and
// `render_cpu_light_with_shadow`'s camera, so the shadow map here is
// `[inferred]`: a spot's own frustum (its cutoff angle, aspect 1) from 0.05
// wu to its far end into a 512² depth map, standard (not reversed) depth so
// the kit's `step(z, stored)` compare reads it as the game's; omni lights
// draw unshadowed. What the light itself sees is not collected: each light
// draws over the frame's visible set (its attenuation is zero past its far
// end). The cap is `max cpu dynamic lights`, with 0 none (Reach Sapien
// `0x140B96C10`), over the lights the view's walk collected; which, as the
// inlined ones.

/// Re-render lights a view can draw (one entry per light slot).
pub const MAX_RERENDER_LIGHTS: usize = 8;
/// The entries a re-render light's draw asks materials for, one per slot:
/// a material answers entry `k` with its `dynamic_light` pass and the
/// constants of [`ReachRerenderLights::constants`] for that entry.
pub const DYNAMIC_LIGHT_ENTRIES: [EntryName; MAX_RERENDER_LIGHTS] = [
    EntryName("reach_dynamic_light_0"),
    EntryName("reach_dynamic_light_1"),
    EntryName("reach_dynamic_light_2"),
    EntryName("reach_dynamic_light_3"),
    EntryName("reach_dynamic_light_4"),
    EntryName("reach_dynamic_light_5"),
    EntryName("reach_dynamic_light_6"),
    EntryName("reach_dynamic_light_7"),
];
/// The re-render shadow map's side `[inferred]`.
pub const RERENDER_SHADOW_SIDE: u32 = 512;
/// The shadow frustum's near plane `[inferred]`.
pub const RERENDER_SHADOW_NEAR: f32 = 0.05;

/// What a material's `dynamic_light` draw for one light reads.
#[derive(Debug, Clone, PartialEq)]
pub struct RerenderLightConstants {
    /// The light as simple light 0 (count 1).
    pub simple: SimpleLightConstants,
    /// `Shadow_Projection` as `S = T·P·V` (world → map texture u, v and
    /// depth, before the divide), column major as every `Mat4` here: the
    /// HLSL's `mul(float4(p, 1), Shadow_Projection)` takes HLSL row `i` =
    /// column `i` of `S` (the translator stores HLSL rows as columns).
    pub shadow_projection: blam_sim::render::render_view::Mat4,
    /// `p_vmf_lighting_constant_1`: forward, half a map texel.
    pub shadow_forward: [f32; 4],
    /// `dynamic_light_shadowing`.
    pub shadowing: bool,
}

/// A standard-depth (near 0, far 1) perspective for a map of `side`,
/// `Direct` convention: `depth = f/(f−n) − f·n / ((f−n)·distance)`.
pub fn standard_perspective(fov: f32, near: f32, far: f32) -> blam_sim::render::render_view::Mat4 {
    let f = 1.0 / (fov * 0.5).tan();
    let span = (far - near).max(1e-4);
    [[f, 0.0, 0.0, 0.0], [0.0, f, 0.0, 0.0], [0.0, 0.0, -far / span, -1.0], [0.0, 0.0, -far * near / span, 0.0]]
}

/// A spot's shadow view `[inferred]`; `None` for an omni light.
pub fn rerender_shadow_view(light: &ReachSimpleLight) -> Option<View> {
    if !light.spot {
        return None;
    }
    use blam_sim::render::render_view::{DepthConvention, look_along};
    let cutoff = light.cone[0].clamp(-1.0, 1.0).acos() * 2.0;
    let fov = cutoff.clamp(0.01, 3.1);
    let far = if light.far[1] > 0.0 { light.far[1] } else { DEFAULT_SIMPLE_LIGHT_RANGE };
    Some(View {
        position: light.position,
        view: look_along(light.position, light.forward, light.up),
        projection: standard_perspective(fov, RERENDER_SHADOW_NEAR, far.max(RERENDER_SHADOW_NEAR * 2.0)),
        size: [RERENDER_SHADOW_SIDE; 2],
        forward: light.forward,
        depth: DepthConvention::Direct,
    })
}

/// `Shadow_Projection` for `view`: clip x, y to texture `0.5·x + 0.5` (the
/// renderer's `y = −y` puts clip y up at map row `(1 + y)/2`, so v needs no
/// flip), depth kept.
pub fn shadow_projection(view: &View) -> blam_sim::render::render_view::Mat4 {
    use blam_sim::render::render_view::mat_mul;
    let texture = [[0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.0, 1.0]];
    mat_mul(&texture, &view.view_projection())
}

/// One light's constants.
pub fn rerender_constants(light: &ReachSimpleLight, shadows_allowed: bool) -> RerenderLightConstants {
    let shadow = rerender_shadow_view(light).filter(|_| shadows_allowed);
    let f = light.forward;
    RerenderLightConstants {
        simple: SimpleLightConstants::of(&[light]),
        shadow_projection: shadow.as_ref().map_or(MAT4_IDENTITY, shadow_projection),
        shadow_forward: [f[0], f[1], f[2], 0.5 / RERENDER_SHADOW_SIDE as f32],
        shadowing: shadow.is_some(),
    }
}

/// The level's re-render lights and the last view's slots.
pub struct ReachRerenderLights {
    pub lights: Vec<ReachSimpleLight>,
    /// `max cpu dynamic lights`. There are slots for 8 whatever it is.
    pub cap: usize,
    /// Throttle `disable dynamic lights shadow` clear.
    pub shadows: bool,
    /// The clusters that list each light ([`Self::connect`]).
    pub partition: LightPartition,
    current: std::sync::Mutex<Vec<RerenderLightConstants>>,
}

impl ReachRerenderLights {
    pub fn new(lights: Vec<ReachSimpleLight>, max_cpu_lights: usize, disable_shadows: bool) -> Self {
        Self { lights, cap: max_cpu_lights, shadows: !disable_shadows, partition: LightPartition::default(), current: std::sync::Mutex::new(Vec::new()) }
    }

    /// As [`ReachLights::connect`].
    pub fn connect(&mut self, level: &Level, objects: &LevelObjects) {
        self.partition = list_lights(level, objects, self.lights.iter().map(|light| (Some(light.place), light.owner)));
    }

    /// The constants a material's draw for `entry` reads (the last view's).
    pub fn constants(&self, entry: EntryName) -> Option<RerenderLightConstants> {
        let slot = DYNAMIC_LIGHT_ENTRIES.iter().position(|e| *e == entry)?;
        self.current.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(slot).cloned()
    }

    /// The map target's description (appended to the frame by the caller).
    pub fn map_desc() -> crate::render::render_stages::TargetDesc {
        crate::render::render_stages::TargetDesc { name: "reach rerender light shadow", format: wgpu::TextureFormat::Depth32Float, size: Some([RERENDER_SHADOW_SIDE; 2]) }
    }

    /// `view`'s stage-10 stages: per light it takes, its map (spots, shadows
    /// allowed: [`rerender_shadow_stage`]), then its draw.
    pub fn stages(&self, view: &View, map: TargetRef) -> Vec<(ReachSlot, StageDesc)> {
        // Only `stli` lights re-render: no object owns one.
        let mut chosen = simple_lights_for_view(&self.lights, view, self.cap, &HashSet::new(), &self.partition.considered(view));
        chosen.truncate(MAX_RERENDER_LIGHTS);
        let constants: Vec<RerenderLightConstants> = chosen.iter().map(|&i| rerender_constants(&self.lights[i], self.shadows)).collect();
        let mut out = Vec::new();
        for (slot, &i) in chosen.iter().enumerate() {
            if let Some(shadow) = rerender_shadow_view(&self.lights[i]).filter(|_| self.shadows) {
                out.push((ReachSlot::Lights, rerender_shadow_stage(map, shadow)));
            }
            out.push((ReachSlot::Lights, rerender_light_stage(DYNAMIC_LIGHT_ENTRIES[slot])));
        }
        *self.current.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = constants;
        out
    }
}

/// The opaque level's depth from a light into `map`, standard depth (cleared
/// to 1, less-equal), each part through its material's `shadow_generate`
/// (entry 10, pass 3 in both renderers above: the alpha-tested pixel stage
/// where the method has one, `ReachMaterial::add_shadow_generate`).
pub fn rerender_shadow_stage(map: TargetRef, view: View) -> StageDesc {
    use crate::rasterizer::rasterizer_states::CompareKey;
    use crate::render::render_stages::ClearValues;
    let side = view.size;
    StageDesc {
        name: "reach rerender light shadow",
        kind: StageKind::Draw,
        targets: TargetSet { color: Vec::new(), depth: Some(map), inputs: Vec::new() },
        clear: Some(ClearValues { color: None, depth: Some(1.0), stencil: None }),
        select: Select { tags: RERENDER_SHADOW_TAGS, pass: PassFilter::Opaque },
        entry: crate::render::render_lightmap_shadows::SHADOW_GENERATE,
        order: DrawOrder::StateSorted,
        state_override: Some(PassState { depth_write: true, depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual), cull: CullKey::BACK, ..PassState::default() }),
        view: Some(Arc::new(StageView { view, visible: None, viewport: Some([0, 0, side[0], side[1]]) })),
        ..StageDesc::default()
    }
}

/// One light's redraw of the opaque level into the accumulation, depth
/// tested read-only (the material's `dynamic_light` pass carries its blend).
pub fn rerender_light_stage(entry: EntryName) -> StageDesc {
    StageDesc {
        name: "reach rerender light",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: crate::render::views::render_player_view_reach::LEVEL_TAGS, pass: PassFilter::Opaque },
        entry,
        order: DrawOrder::StateSorted,
        depth_read_only: true,
        ..StageDesc::default()
    }
}

#[cfg(test)]
pub(crate) use tests::hiding_probes as light_hiding_probes;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;

    fn light() -> ReachScreenLight {
        ReachScreenLight {
            bsp: 0,
            instance: 0,
            position: [0.0; 3],
            forward: [0.0, 0.0, -1.0],
            left: [0.0, 1.0, 0.0],
            up: [1.0, 0.0, 0.0],
            color: [1.0; 3],
            specular: false,
            fade_out: 255.0,
            fade_start: 200.0,
            attenuation: [10.0, 0.1, -2.0, 1.0],
            power: 1.0,
            frustum: None,
            near_fading: 0.0,
            owner: None,
            place: Some(ReachLightPlace::new([0.0; 3], [0.0; 3], [0.0, 0.0, -1.0], None, 10.0, ReachLightRank::Preplaced)),
            live: None,
        }
    }

    /// `place` for a `light` tag's light of `priority` at any distance.
    fn tagged(place: ReachLightPlace, priority: f32) -> ReachLightPlace {
        ReachLightPlace { rank: ReachLightRank::Tag(Some((priority, priority))), ..place }
    }

    /// [`light`] as a `light` tag's, and [`simple`] as one.
    fn tag_light(priority: f32) -> ReachScreenLight {
        let light = light();
        ReachScreenLight { place: light.place.map(|place| tagged(place, priority)), ..light }
    }

    fn tag_simple(position: [f32; 3], priority: f32) -> ReachSimpleLight {
        let light = simple(position);
        ReachSimpleLight { place: tagged(light.place, priority), ..light }
    }

    /// Which `lights` a view from the origin draws at a cap of `max`.
    fn drawn_at(lights: &[ReachScreenLight], max: usize, hidden: &HashSet<u32>) -> Vec<usize> {
        lights_for_view(lights, &View::default(), 0.0, max, hidden, &|_| true).iter().map(|&(light, _)| light).collect()
    }

    /// Full to the fade start, linear to the fade out, absent from it.
    #[test]
    fn a_light_fades_by_its_instance_distances() {
        let l = light();
        assert_eq!(light_fade(&l, [100.0, 0.0, 0.0]), Some(1.0));
        assert_eq!(light_fade(&l, [227.5, 0.0, 0.0]), Some(0.5));
        assert_eq!(light_fade(&l, [255.0, 0.0, 0.0]), None);
        let mut near = vec![light(), light(), light()];
        near[0].position = [50.0, 0.0, 0.0];
        near[2].position = [300.0, 0.0, 0.0];
        assert_eq!(drawn_at(&near, 8, &HashSet::new()), [0, 1], "out of range left out");
    }

    /// A pass draws the lights above the first one with no place left. So
    /// lights that tie with it go too, and as many `stli` lights as one more
    /// than the places leave none. A light never culled draws, and takes a
    /// place. The control: with room for all, all draw, highest first.
    #[test]
    fn the_throttle_draws_what_is_above_the_first_light_left_out() {
        use Throttled::{Always, By};
        let taken = |listed: &[Throttled], most: usize| throttle(listed.iter().copied().enumerate(), most);
        assert_eq!(taken(&[By(0.5), By(0.9), By(0.7)], 3), [1, 2, 0], "control");
        assert_eq!(taken(&[By(0.5), By(0.9), By(0.7)], 2), [1, 2]);
        assert_eq!(taken(&[By(0.5), By(0.9), By(0.5)], 2), [1], "a tie at the last place");
        assert_eq!(taken(&[By(f32::MAX); 3], 3), [0, 1, 2]);
        assert_eq!(taken(&[By(f32::MAX); 3], 2), [0usize; 0], "`stli` lights all tie");
        assert_eq!(taken(&[By(0.9), Always, By(0.7)], 2), [1, 0]);
        assert_eq!(taken(&[By(0.9), Always, Always], 1), [1, 2], "past the places");
    }

    /// Only a `light` tag's screen-space lights take the cap's places. Cheap
    /// lights have a list of their own, and `stli` lights all draw; with a
    /// cap of 0 neither does.
    #[test]
    fn the_screen_cap_counts_tag_lights_only() {
        let mut lights = vec![ReachScreenLight { place: None, ..light() }; MOST_CHEAP_LIGHTS + 1];
        let first = lights.len();
        lights.extend([light(), light(), tag_light(0.7), tag_light(0.9), tag_light(0.2)]);
        let own: Vec<usize> = (0..MOST_CHEAP_LIGHTS).chain([first, first + 1]).collect();
        let none = HashSet::new();
        assert_eq!(drawn_at(&lights, 1, &none), [own.as_slice(), &[first + 3]].concat());
        assert_eq!(drawn_at(&lights, 8, &none), [own.as_slice(), &[first + 3, first + 2]].concat(), "a priority of 0.2 is not listed");
        assert!(drawn_at(&lights, 0, &none).is_empty());
        lights[first + 4].place = light().place.map(|place| ReachLightPlace { rank: ReachLightRank::Tag(None), ..place });
        assert_eq!(drawn_at(&lights, 1, &none), [own.as_slice(), &[first + 4]].concat(), "never culled, it takes the one place");
    }

    /// A light near enough to fade out still holds the place it took. The
    /// control: with no near fading distance it draws.
    #[test]
    fn a_light_faded_out_near_the_eye_keeps_its_place() {
        let mut lights = [tag_light(0.9), tag_light(0.7)];
        assert_eq!(drawn_at(&lights, 1, &HashSet::new()), [0], "control");
        lights[0].near_fading = 2.0;
        assert_eq!(drawn_at(&lights, 1, &HashSet::new()), [0usize; 0]);
        assert_eq!(drawn_at(&lights, 2, &HashSet::new()), [1]);
    }

    /// With room for one light of each kind, the higher of two takes no
    /// place while its cluster is not walked. Controls: it draws once its
    /// cluster is, where no level listed the lights, and as a cheap light,
    /// which no cluster lists.
    #[test]
    fn a_light_in_no_walked_cluster_takes_no_place() {
        use blam_sim::structures::structure_bsp_constants::ClusterReference;
        const SEEN: ClusterReference = ClusterReference { bsp: 0, cluster: 0 };
        const HIDDEN: ClusterReference = ClusterReference { bsp: 0, cluster: 1 };
        let places = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let targets = LightTargets { depth: TargetRef::Depth, albedo: TargetRef::Hdr, normal: TargetRef::Hdr };
        let view = View::default();
        let on_screen = vec![ReachScreenLight { position: places[0], ..tag_light(0.9) }, ReachScreenLight { position: places[1], ..tag_light(0.7) }];
        let simples = vec![tag_simple(places[0], 0.9), tag_simple(places[1], 0.7)];
        let mut screen = ReachLights::build(&mut Scene::default(), on_screen, ReachLightCounts::default(), targets, 1.0, 1);
        let mut inline = ReachInlineLights::new(simples.clone(), 1, HiddenObjects::default());
        let mut rerender = ReachRerenderLights::new(simples, 1, true);
        // How far along +x each kind's one light is.
        let drawn = |screen: &ReachLights, inline: &ReachInlineLights, rerender: &ReachRerenderLights| {
            let _ = rerender.stages(&view, TargetRef::Frame(20));
            let rerendered = rerender.constants(DYNAMIC_LIGHT_ENTRIES[0]).expect("a light");
            [screen.lights[screen.for_view(&view)[0].0].position[0], inline.set_view(&view).rows[0][0], rerendered.simple.rows[0][0]]
        };
        assert_eq!(drawn(&screen, &inline, &rerender), [1.0; 3], "control: no level listed them");
        let bounds = places.map(|center| BoundingSphere { center, radius: 5.0 });
        let partition = LightPartition::new(vec![Some((HIDDEN, bounds[0])), Some((SEEN, bounds[1]))], &|start, _| vec![start]);
        screen.partition = partition.clone();
        inline.partition = partition.clone();
        rerender.partition = partition.clone();
        partition.collect(Some(&[(SEEN.bsp, SEEN.cluster)]), &|_, _| true);
        assert_eq!(drawn(&screen, &inline, &rerender), [2.0; 3]);
        screen.lights[0].place = None;
        assert_eq!(drawn(&screen, &inline, &rerender), [1.0, 2.0, 2.0], "control: a cheap light");
        screen.lights[0].place = tag_light(0.9).place;
        partition.collect(Some(&[(SEEN.bsp, SEEN.cluster), (HIDDEN.bsp, HIDDEN.cluster)]), &|_, _| true);
        assert_eq!(drawn(&screen, &inline, &rerender), [1.0; 3], "control: both walked");
    }

    /// Objects 0's and 1's screen-space and inlined lights.
    pub(crate) fn hiding_probes(hidden: &HiddenObjects) -> Vec<HidingProbe> {
        let targets = LightTargets { depth: TargetRef::Depth, albedo: TargetRef::Hdr, normal: TargetRef::Hdr };
        let on_screen = |object: u32| ReachScreenLight { owner: Some(object), ..light() };
        let mut screen = ReachLights::build(&mut Scene::default(), vec![on_screen(0), on_screen(1)], ReachLightCounts::default(), targets, 1.0, 8);
        screen.hidden = hidden.clone();
        // Object 0's is 1 along +x, object 1's 2: the rows hold the place.
        let inlined = |object: u32| ReachSimpleLight { owner: Some(object), ..simple([object as f32 + 1.0, 0.0, 0.0]) };
        let inline = ReachInlineLights::new(vec![inlined(0), inlined(1)], 8, hidden.clone());
        vec![
            HidingProbe::new("screen-space lights", move |_| screen.for_view(&View::default()).iter().map(|&(light, _)| light as u32).collect()),
            HidingProbe::new("inlined lights", move |_| {
                let made = inline.set_view(&View::default());
                made.rows.chunks(SIMPLE_LIGHT_ROWS).take(made.count as usize).map(|rows| rows[0][0] as u32 - 1).collect()
            }),
        ]
    }

    /// A hidden object's light leaves its place under the cap to the next.
    /// The structure's own light (no object) stays.
    #[test]
    fn a_hidden_objects_lights_free_their_places() {
        let hidden = HashSet::from([7]);
        let mut screen = vec![tag_light(0.9), tag_light(0.8), tag_light(0.7), light()];
        screen[0].owner = Some(7);
        screen[1].owner = Some(8);
        assert_eq!(drawn_at(&screen, 2, &HashSet::new()), [3, 0, 1], "control");
        assert_eq!(drawn_at(&screen, 2, &hidden), [3, 1, 2]);
        let mut inline = vec![tag_simple([0.0; 3], 0.9), tag_simple([0.0; 3], 0.7)];
        inline[0].owner = Some(7);
        let level = HiddenObjects::default();
        let lights = ReachInlineLights::new(inline, 1, level.clone());
        let listed = || {
            let made = lights.set_view(&View::default());
            (made.count, simple_lights_for_view(&lights.lights, &View::default(), 1, &level.current(), &|_| true)[0])
        };
        assert_eq!(listed(), (1, 0), "control");
        level.set(hidden);
        assert_eq!(listed(), (1, 1));
    }

    /// A light that changes as the level plays is as the frame's time has it,
    /// and takes no place while it does not shine. An edit's lights keep the
    /// frame's time. Control: the ones beside it hold.
    #[test]
    fn a_changing_light_takes_a_place_only_while_it_shines() {
        let targets = LightTargets { depth: TargetRef::Depth, albedo: TargetRef::Hdr, normal: TargetRef::Hdr };
        // On from a second in, as bright as the time.
        let on = |time: f32| (time >= 1.0).then_some([time; 3]);
        let mut on_screen = vec![tag_light(0.9), tag_light(0.7)];
        on_screen[0].live = Some(Live::new(move |time| on(time).map(|color| ReachLightNow { color, attenuation: [time, 0.0, 0.0, 0.0] })));
        let mut inlined = vec![tag_simple([1.0, 0.0, 0.0], 0.9), tag_simple([2.0, 0.0, 0.0], 0.7)];
        inlined[0].live = Some(Live::new(on));
        let mut scene = Scene::default();
        let screen = ReachLights::build(&mut scene, on_screen, ReachLightCounts::default(), targets, 1.0, 1);
        let inline = ReachInlineLights::new(inlined, 1, HiddenObjects::default());
        let (none, objects) = (ObjectEdits::default(), LevelObjects::default());
        let edited = (screen.edited(None, &objects, &mut scene, &none), inline.edited(None, &objects, &none));
        for (time, taken, color) in [(0.0, 1usize, [2.0, 1.0, 0.5]), (2.0, 0, [2.0; 3]), (0.5, 1, [2.0, 1.0, 0.5])] {
            screen.set_frame_time(time);
            inline.set_frame_time(time);
            for (screen, inline) in [(&screen, &inline), (&edited.0, &edited.1)] {
                assert_eq!(screen.for_view(&View::default()).iter().map(|&(light, _)| light).collect::<Vec<_>>(), [taken], "at {time}");
                let made = inline.set_view(&View::default());
                assert_eq!((made.rows[0][0], &made.rows[2][..3]), (taken as f32 + 1.0, &color[..]), "at {time}");
            }
        }
        let now = |light: usize, time: f32| {
            let light = screen.lights[light].at(time);
            (light.color, light.attenuation[0])
        };
        assert_eq!((now(0, 0.0), now(0, 2.0)), (([0.0; 3], 10.0), ([2.0; 3], 2.0)));
        assert_eq!((now(1, 0.0), now(1, 2.0)), (([1.0; 3], 10.0), ([1.0; 3], 10.0)), "control");
    }

    /// An edited object's lights go where it went, or away with it, and
    /// each light's pass still draws that light. The structure's light and
    /// the loaded lists stay (the control).
    #[test]
    fn an_edited_objects_lights_follow_it() {
        let mut screen = vec![light(), light(), light()];
        screen[0].owner = Some(7);
        screen[1].owner = Some(8);
        let targets = LightTargets { depth: TargetRef::Depth, albedo: TargetRef::Hdr, normal: TargetRef::Hdr };
        let mut scene = Scene::default();
        let loaded = ReachLights::build(&mut scene, screen, ReachLightCounts::default(), targets, 1.0, 8);
        // A quarter turn about +z, then 10 along +x.
        let turned = ObjectMove([0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0]);
        let mut edits = ObjectEdits::default();
        edits.insert(7, ObjectEdit::Gone);
        edits.insert(8, ObjectEdit::Moved(turned));
        let objects = LevelObjects::default();
        let edited = loaded.edited(None, &objects, &mut scene, &edits);
        assert_eq!(edited.instances, loaded.instances[1..], "a light keeps its pass");
        assert_eq!(edited.lights[0].position, [10.0, 0.0, 0.0]);
        assert_eq!(edited.lights[0].up, [0.0, 1.0, 0.0]);
        assert_eq!(edited.lights[0].place, Some(ReachLightPlace::new([10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, -1.0], None, 10.0, ReachLightRank::Preplaced)));
        assert_eq!(edited.lights[1], loaded.lights[2], "control");
        let mut inline = vec![simple([1.0, 0.0, 0.0]), simple([1.0, 0.0, 0.0]), simple([1.0, 0.0, 0.0])];
        inline[0].owner = Some(7);
        inline[1].owner = Some(8);
        let loaded = ReachInlineLights::new(inline, 8, HiddenObjects::default());
        let edited = loaded.edited(None, &objects, &edits);
        assert_eq!(edited.lights.iter().map(|l| l.position).collect::<Vec<_>>(), [[10.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
        assert_eq!(edited.lights.iter().map(|l| l.place.point).collect::<Vec<_>>(), [[10.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
        edited.set_view(&View::default());
        assert_eq!(loaded.constants().count, 2, "the materials read the edited lights");
    }

    /// Only a circular spot has a cone (the control: a rectangular spot of
    /// the same angles has none); the frustum's aspect follows the shape.
    #[test]
    fn the_cone_and_frustum_follow_the_definition() {
        let spot = light_cone(GenericLightType::Spot, GenericLightShape::Circle, 1.0, 2.0, 5.0);
        assert!((spot[0] - 1f32.cos()).abs() < 1e-6 && (spot[1] - 1.0 / (0.5f32.cos() - 1f32.cos())).abs() < 1e-4 && spot[2] == 5.0);
        assert_eq!(light_cone(GenericLightType::Spot, GenericLightShape::Rectangle, 1.0, 2.0, 5.0), [-2.0, 1.0, 1.0]);
        assert_eq!(light_cone(GenericLightType::Omni, GenericLightShape::Circle, 1.0, 2.0, 5.0), [-2.0, 1.0, 1.0]);
        assert_eq!(light_cone(GenericLightType::Spot, GenericLightShape::Circle, 1.0, 1.0, 5.0)[1], 1.0, "no spread");
        let circle = light_frustum(GenericLightShape::Circle, BungieLightType::ScreenSpaceLight, 2.0, 1.0);
        assert_eq!(circle, [0.5f32.tan(), 1.0]);
        let wide = light_frustum(GenericLightShape::Rectangle, BungieLightType::ScreenSpaceLight, 2.0, 1.0);
        assert!((wide[1] - 0.5).abs() < 1e-6 && (wide[0] - 0.5f32.tan() / 0.5f32.sqrt()).abs() < 1e-5);
    }

    /// FRAME-PERF: every point a light can reach (inside its far end) seen
    /// in front of the camera projects inside its rectangle; a light the
    /// eye stands in takes the whole screen. The control: a small light far
    /// off takes a small part of the screen.
    #[test]
    fn a_light_rectangle_holds_everything_the_light_reaches() {
        let camera = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 1.2,
            speed: 1.0,
        };
        let view = camera.view([640, 360]);
        let vp = view.view_projection();
        let (position, end) = ([20.0, 3.0, 1.0], 4.0);
        let rect = light_rect(&view, position, end);
        let area = (rect[2] - rect[0]) * (rect[3] - rect[1]) / 4.0;
        assert!(area > 0.0 && area < 0.25, "a part of the screen: {rect:?}");
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let mut inside = 0;
        for _ in 0..20_000 {
            let p = [position[0] + next() * end, position[1] + next() * end, position[2] + next() * end];
            let d = ((p[0] - position[0]).powi(2) + (p[1] - position[1]).powi(2) + (p[2] - position[2]).powi(2)).sqrt();
            if d >= end {
                continue;
            }
            let clip = blam_sim::render::render_view::mat_vec(&vp, [p[0], p[1], p[2], 1.0]);
            let (x, y) = (clip[0] / clip[3], clip[1] / clip[3]);
            if x.abs() <= 1.0 && y.abs() <= 1.0 {
                inside += 1;
                assert!(x >= rect[0] && x <= rect[2] && y >= rect[1] && y <= rect[3], "{p:?} at ({x}, {y}) outside {rect:?}");
            }
        }
        assert!(inside > 1000);
        assert_eq!(light_rect(&view, [1.0, 0.0, 0.0], 4.0), FULL_SCREEN_RECT, "the eye inside the light: the whole screen");
        let behind = light_rect(&view, [-30.0, 0.0, 0.0], 4.0);
        assert!(behind[2] <= behind[0] || behind[3] <= behind[1], "a light behind the eye takes no pixel: {behind:?}");
    }

    /// The block carries the exposed colour, the attenuation and the
    /// variant bits in the order the WGSL reads them; the WGSL validates.
    #[test]
    fn the_light_block_and_shader_agree() {
        let source: Arc<str> = Arc::from(light_apply_source());
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module).expect("valid");
        let mut l = light();
        l.specular = true;
        l.frustum = Some([0.5, 2.0]);
        let material = ReachLightMaterial {
            light: l,
            exposure: Arc::new(AtomicU32::new(0.125f32.to_bits())),
            targets: LightTargets { depth: TargetRef::Depth, albedo: TargetRef::Frame(0), normal: TargetRef::Frame(1) },
            layout: position_layout().id(),
            vertex: wgsl_stage("t", &source, "vs_light"),
            fragment: wgsl_stage("t", &source, "fs_light"),
        };
        let v = material.values(&material.light, &MAT4_IDENTITY, [1.0, 2.0, 3.0]);
        assert_eq!(v.len(), 16 + 7 * 4);
        assert_eq!(&v[16..20], &[0.0, 0.0, 0.0, 10.0], "position, end");
        assert_eq!(v[23], 0.1, "ratio");
        assert_eq!(&v[32..36], &[0.125, 0.125, 0.125, 1.0], "the colour is exposed");
        // Per view: the shared exposure moves every light's colour (the
        // control: the value read before the change).
        material.exposure.store(0.5f32.to_bits(), Ordering::Relaxed);
        assert_eq!(&material.values(&material.light, &MAT4_IDENTITY, [1.0, 2.0, 3.0])[32..36], &[0.5, 0.5, 0.5, 1.0], "the view's exposure");
        assert_eq!(&v[36..40], &[0.5, 2.0, 1.0, 1.0], "frustum and specular");
        assert_eq!(&v[40..43], &[1.0, 2.0, 3.0]);
        assert_eq!(light_state().write_mask[0], 7, "RGB only");
    }

    fn simple(position: [f32; 3]) -> ReachSimpleLight {
        ReachSimpleLight {
            bsp: 0,
            instance: 0,
            position,
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            color: [2.0, 1.0, 0.5],
            cone: inline_cone(Some((0.5f32.cos(), 4.0)), 2.0),
            far: [1.0, 5.0],
            fade_out: 100.0,
            spot: true,
            owner: None,
            place: ReachLightPlace::new(position, position, [0.0, 0.0, -1.0], Some(1.0), 5.0, ReachLightRank::Preplaced),
            live: None,
        }
    }

    /// The record as `initialize_simple_light` lays it, read back through
    /// the kit's `calculate_simple_light`: a spot lights what is under it and
    /// nothing past its far end or outside its cone. The control: the
    /// forward stored un-negated lights nothing in the beam.
    #[test]
    fn a_simple_light_record_lights_its_beam() {
        let light = simple([0.0, 0.0, 3.0]);
        let rows = simple_light_rows(&light);
        assert_eq!(rows[1], [0.0, 0.0, 1.0, 0.0], "−forward");
        assert_eq!(rows[2], [2.0, 1.0, 0.5, 0.0], "colour");
        assert_eq!(rows[4], [25.0, 5.0, 0.25, 0.0], "end², end, 1/(end − start)");
        let (lit, to_light) = simple_light_radiance(&rows, [0.0, 0.0, 0.0]).expect("in range");
        assert!(lit[0] > 0.0 && (to_light[2] - 1.0).abs() < 1e-6, "{lit:?}");
        assert!(simple_light_radiance(&rows, [0.0, 0.0, -2.5]).is_none(), "past the bounding radius");
        let (side, _) = simple_light_radiance(&rows, [2.5, 0.0, 2.9]).expect("in range");
        assert_eq!(side, [0.0; 3], "outside the cone");
        let mut flipped = rows;
        flipped[1] = [0.0, 0.0, -1.0, 0.0];
        assert_eq!(simple_light_radiance(&flipped, [0.0, 0.0, 0.0]).map(|r| r.0), Some([0.0; 3]), "un-negated forward: the control");
        let mut unset = light;
        unset.far = [0.0, 0.0];
        assert_eq!(simple_light_rows(&unset)[4][1], DEFAULT_SIMPLE_LIGHT_RANGE);
    }

    /// The inline cone ignores the shape (the control: the screen-space rule
    /// gives a rectangular spot no cone); an omni gets none.
    #[test]
    fn the_inline_cone_follows_the_type_only() {
        assert_eq!(inline_cone(Some((0.8, 3.0)), 2.0), [0.8, 3.0, 2.0]);
        assert_eq!(inline_cone(None, 2.0), [-2.0, 1.0, 2.0]);
        assert_eq!(light_cone(GenericLightType::Spot, GenericLightShape::Rectangle, 1.0, 2.0, 2.0), [-2.0, 1.0, 1.0], "screen-space rule: the control");
    }

    /// The lights of highest priority, up to the cap, of which the shaders
    /// hold 8, zero rows after them; the view's constants are kept (control:
    /// before a view, none). Here the farthest light ranks highest. An
    /// `stli` light past its fade out distance is not listed.
    #[test]
    fn a_view_takes_the_eight_of_highest_priority_or_the_cap() {
        let mut lights: Vec<ReachSimpleLight> = (0..12).map(|i| tag_simple([i as f32 * 3.0, 0.0, 0.0], 0.6 + i as f32 * 0.03)).collect();
        lights.push(simple([200.0, 0.0, 0.0]));
        let view = View::default();
        let none = HashSet::new();
        assert_eq!(simple_lights_for_view(&lights, &view, 20, &none, &|_| true).len(), 12);
        assert_eq!(simple_lights_for_view(&lights, &view, 6, &none, &|_| true), [11, 10, 9, 8, 7, 6]);
        assert_eq!(ReachInlineLights::new(lights.clone(), 20, HiddenObjects::default()).set_view(&view).count, 8);
        let inline = ReachInlineLights::new(lights, 6, HiddenObjects::default());
        assert_eq!(inline.constants().count, 0, "no view yet: the control");
        let made = inline.set_view(&view);
        assert_eq!(made.count, 6);
        assert_eq!(made.rows.len(), MAX_SIMPLE_LIGHTS * SIMPLE_LIGHT_ROWS);
        assert_eq!(made.rows[0][0], 33.0, "the highest first");
        assert_eq!(made.rows[6 * SIMPLE_LIGHT_ROWS], [0.0; 4], "unused lights are zero");
        assert_eq!(*inline.constants(), *made);
    }

    /// A re-render light is simple light 0 with its shadow projection: the
    /// light's beam centre lands mid-map at a depth in (0, 1); an omni light
    /// is unshadowed (the control), as is any light under the throttle flag.
    #[test]
    fn a_rerender_light_projects_into_its_map() {
        let light = simple([0.0, 0.0, 3.0]);
        let c = rerender_constants(&light, true);
        assert!(c.shadowing && c.simple.count == 1);
        let p = blam_sim::render::render_view::mat_vec(&c.shadow_projection, [0.0, 0.0, 1.0, 1.0]);
        let (u, v, z) = (p[0] / p[3], p[1] / p[3], p[2] / p[3]);
        assert!((u - 0.5).abs() < 1e-4 && (v - 0.5).abs() < 1e-4 && z > 0.0 && z < 1.0, "{u} {v} {z}");
        let near = blam_sim::render::render_view::mat_vec(&c.shadow_projection, [0.0, 0.0, 2.0, 1.0]);
        assert!(near[2] / near[3] < z, "standard depth grows away from the light");
        let omni = ReachSimpleLight { spot: false, cone: inline_cone(None, 1.0), ..light.clone() };
        assert!(!rerender_constants(&omni, true).shadowing, "omni: the control");
        assert!(!rerender_constants(&light, false).shadowing);
        let lights = ReachRerenderLights::new(vec![light, omni], 2, false);
        let stages = lights.stages(&View::default(), TargetRef::Frame(20));
        assert_eq!(stages.iter().map(|(_, s)| s.name).collect::<Vec<_>>(), ["reach rerender light shadow", "reach rerender light", "reach rerender light"]);
        assert_eq!(stages[1].1.entry, DYNAMIC_LIGHT_ENTRIES[0]);
        assert!(lights.constants(DYNAMIC_LIGHT_ENTRIES[1]).is_some_and(|c| !c.shadowing));
        assert!(lights.constants(DYNAMIC_LIGHT_ENTRIES[2]).is_none());
    }
}
