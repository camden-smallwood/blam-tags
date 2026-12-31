//! The lights that hang on objects and those that effects make: what a view
//! needs of their tags, the cheap lights it takes, and the shadow maps of lamps
//! (`0x140B98720`). Addresses are those of Reach's Sapien.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::light_world::RunningLight;
use blam_sim::objects::object_lights_reach::{ReachLightMethod, ReachLitLight};
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin};
use blam_sim::render::render_lights_reach::ReachLightDetails;
use blam_sim::render::render_view::View;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_sim::visibility::visibility_collection::VisibilityRegion;
use blam_sim::visibility::visibility_projections_and_volumes::{self as volumes, visibility_volume_test_sphere};
use blam_tags::math::real_math::{BoundingSphere, SphereTest, distance, sphere_test};
use blam_tags_definitions::runtime::TagReference;

use super::programs::{DEPTH_COPY, INSIDE, LIGHT, LightRecord};
use super::screen::GelTable;
use crate::render::views::render_view_frame::Out;
use crate::main::preview_load::LoadCx;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, StageList, ViewContext};
use crate::render::render_lights_screen::{InlineLights, ScreenLight, screen_light_stage};
use crate::render::render_shadow_pass::{CasterBias, CasterMap, CasterSet, SHADOW_GENERATE, ShadowGenerate, map_key};
use crate::render::render_stages::{ClearValues, Read, StageDesc, StageKind, StageParts, TargetRef, TargetSet};
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::ReachGame;
use crate::render::views::render_view_frame::ViewInput;

/// Largest useful sides at the two video quality settings (`0x141152950`).
pub(super) const LAMP_MAP_SIDE: u32 = 800;
pub(super) const LAMP_MAP_SIDE_HIGH: u32 = 1600;

// ---------------------------------------------------------------------------
// Their tags

/// What a view needs of a `light` tag that the light itself, as it runs, does
/// not carry.
pub(super) struct LightTag {
    pub details: Option<Arc<ReachLightDetails>>,
    /// Flag `shadow casting`. Only frustums have a map (`0x140B969C0`).
    pub casts: bool,
    pub shadow_cutoff: f32,
}

/// Every `light` tag the world can run, by its reference. Only looked up, never
/// walked.
pub(super) struct LightTags(HashMap<TagReference, LightTag>);

fn definitions<'a>(cx: &LoadCx<'a>) -> impl Iterator<Item = &'a Arc<LightDefinition>> {
    let (carried, effects) = (cx.carried, cx.effects);
    carried.lights.iter().map(|light| &light.definition).chain(&effects.runnable().lights)
}

impl LightTags {
    /// Reads them, and puts their gels into `gels`.
    pub fn load(cx: &LoadCx<'_>, gels: &mut GelTable<'_>) -> Self {
        let mut tags = HashMap::new();
        for definition in definitions(cx) {
            let LightDefinition::Reach(light) = &**definition else { continue };
            if tags.contains_key(&light.tag) {
                continue;
            }
            if let Some(gel) = &light.gel {
                gels.add(&gel.bitmap, gel.image, light.frustum);
            }
            let details = cx.tags.noted(cx.tags.runtime::<ReachLightDetails>(&light.tag, &()));
            tags.insert(light.tag.clone(), LightTag { details, casts: light.shadow_casting && light.frustum, shadow_cutoff: light.shadow_cutoff });
        }
        Self(tags)
    }

    pub fn get(&self, tag: &TagReference) -> Option<&LightTag> {
        self.0.get(tag)
    }
}

/// Whether a light the world can run draws a shadow map.
pub(in crate::render) fn lamps_cast(cx: &LoadCx<'_>) -> bool {
    definitions(cx).any(|definition| matches!(&**definition, LightDefinition::Reach(light) if light.shadow_casting && light.frustum))
}

/// Whether the world can run a light that draws what it lights again.
pub(in crate::render) fn lamps_draw_again(cx: &LoadCx<'_>) -> bool {
    definitions(cx).any(|definition| matches!(&**definition, LightDefinition::Reach(light) if light.method == ReachLightMethod::Rerender))
}

// ---------------------------------------------------------------------------
// Which of them a view may draw

/// The light as it shines now. `None` while it is dark, and for one that only
/// the player who holds the thing sees.
pub(super) fn shining(light: &RunningLight) -> Option<&ReachLitLight> {
    let Some(LitLight::Reach(lit)) = &light.lit else { return None };
    let least = if light.cheap { 0.0 } else { LEAST_TAG_COLOR };
    (!light.policy.first_person_only && shows_color(lit.color, least)).then_some(lit)
}

/// A `light` tag's light takes no place in a view's list while no channel of
/// its color is above this (Sapien `0x1410A2F80`).
const LEAST_TAG_COLOR: f32 = 0.01;

fn shows_color(color: [f32; 3], least: f32) -> bool {
    color.iter().any(|&channel| channel > least)
}

/// Whether what `object` carries shines in a view. The lights of a hidden type
/// go with it; "only the selected" leaves all lights on.
pub(crate) fn carrier_shown(input: &ViewInput, objects: &LevelObjects, object: ObjectIndex) -> bool {
    carrier_shown_by(Out::of(input), input.only.is_some(), objects, object)
}

/// [`carrier_shown`] by a view's `hidden` types and whether it shows only
/// the selected, for what has no [`ViewInput`] at hand (a material's draw:
/// `ViewFrame::hidden`).
pub(crate) fn carrier_shown_by(out: Out<'_>, only: bool, objects: &LevelObjects, object: ObjectIndex) -> bool {
    out.is_empty() || only || !hidden_with(out, objects, object)
}

/// The longest chain of things that hold things.
const LONGEST_CHAIN: usize = 16;

/// Whether `out` leaves `object` out. For a variant's child or a held
/// weapon it is the placement it came with that counts.
fn hidden_with(out: Out<'_>, objects: &LevelObjects, object: ObjectIndex) -> bool {
    std::iter::successors(objects.get(object).map(|row| (object, row)), |(_, row)| {
        let parent = row.parent?;
        objects.get(parent).map(|row| (parent, row))
    })
    .take(LONGEST_CHAIN)
    .find(|(_, row)| !matches!(row.origin, ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. }))
    .is_some_and(|(at, row)| matches!(row.origin, ObjectOrigin::Placed { .. }) && out.leaves_out(row.kind, at))
}

/// Whether the `at`th cluster of the walk shows any of `sphere`.
pub(super) fn seen_in(region: &VisibilityRegion, at: usize, sphere: &BoundingSphere) -> bool {
    let Some(cluster) = region.clusters.get(at) else { return false };
    let center = engine_point(sphere.center);
    region.cluster_volumes(cluster).iter().any(|volume| visibility_volume_test_sphere(volume, center, sphere.radius) != volumes::SphereTest::Outside)
}

/// The cheap lights of a view, each with its fade: first those on the objects it
/// sees, in the objects' order, then those of all effects, wherever they are
/// (`0x140B71A30`: `0x140BDC8B0`, `0x1405C84B0`). Only one that shines takes one
/// of the places, so one faded to black near the camera takes none
/// (`0x140B95610`).
///
/// `running`: every light of the world; the number that comes back is its place
/// there. `places` are the places left after the structure's markers.
pub(super) fn cheap_lights<'a>(cx: &ViewContext<'_>, running: &[&'a RunningLight], places: usize) -> Vec<(u32, &'a ReachLitLight, f32)> {
    if places == 0 {
        return Vec::new();
    }
    let objects = cx.world.objects.objects();
    let eye = cx.input.view.position;
    let lit = |number: u32, light: &'a RunningLight| -> Option<(u32, &'a ReachLitLight, f32)> {
        if !light.object.is_none_or(|object| carrier_shown(cx.input, objects, object)) {
            return None;
        }
        let lit = shining(light)?;
        // Effects are culled only after multiplying by their near fade:
        // a positive faded color, however faint, takes a place.
        let fade = cheap_near_fade(distance(lit.position, eye), lit.near_fading);
        lit.color.iter().any(|&channel| channel * fade > 0.0).then_some((number, lit, fade))
    };
    let cheap = || (0u32..).zip(running.iter().copied()).filter(|(_, light)| light.cheap);
    let mut by_object = BTreeMap::<ObjectIndex, Vec<_>>::new();
    for (number, light) in cheap().filter(|(_, light)| !light.made_by_effect) {
        if let Some(object) = light.object {
            by_object.entry(object).or_default().push((number, light));
        }
    }
    let on_objects = cx.visible.into_iter().flat_map(|visible| &visible.set.instances).filter_map(|&(slot, _)| {
        by_object.remove(&cx.world.instance(slot).object?)
    }).flatten();
    let of_effects = cheap().filter(|(_, light)| light.made_by_effect);
    on_objects.chain(of_effects).filter_map(|(number, light)| lit(number, light)).take(places).collect()
}

fn cheap_near_fade(away: f32, near: f32) -> f32 {
    if near > 0.0 { (away / near - 1.0).clamp(0.0, 1.0) } else { 1.0 }
}

// ---------------------------------------------------------------------------
// Shadows of lamps

/// What the lights of one stage have in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LightDraw {
    /// Balls, drawn whole.
    Whole,
    /// Each volume is marked in the stencil and lit where the marks are. The
    /// depth is read from its copy ([`depth_copy`]).
    Marked,
    /// [`Self::Marked`], and they read the map drawn just before.
    Shadowed,
}

/// The depth that marked volumes read, before the first of them: once for the
/// boxes of the shadows and once for all lights. Solid particles and imposters
/// write the scene's depth between the two; the lights write none.
pub(in crate::render) fn depth_copy() -> StageDesc {
    StageDesc::copy(StageId::ShadowDepthCopy, TargetRef::Depth, DEPTH_COPY)
}

/// The stage that draws `lights` over the picture, each with the parts of its
/// mesh that its record in `records` asks for; one without a record with all.
pub(super) fn light_stage(view: &View, records: &InlineLights, lights: &[ScreenLight], how: LightDraw) -> StageDesc {
    let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
    let mut stage = screen_light_stage(StageId::ScreenLights, LIGHT, view, lights, targets);
    let mut parts: Vec<(u32, Arc<[u16]>)> =
        lights.iter().filter_map(|light| Some((light.instance, LightRecord::of(records, light.instance)?.ways()))).collect();
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    if let StageKind::Draw(draw) = &mut stage.kind {
        draw.parts = Some(Arc::new(StageParts(parts)));
    }
    let marked = how != LightDraw::Whole;
    if marked {
        stage.depth_read_only = false;
        stage.stencil_reference = INSIDE;
    }
    stage.reads = vec![
        (if marked { DEPTH_COPY } else { TargetRef::Depth }, Read::Material),
        (TargetRef::Frame(TargetId::Albedo), Read::Material),
        (TargetRef::Frame(TargetId::Normal), Read::Material),
    ];
    if how == LightDraw::Shadowed {
        stage.reads.push((TargetRef::Frame(TargetId::LightShadowMap), Read::Material));
    }
    stage
}

/// What casts in a lamp's map: the structure and every object that its frustum
/// meets, whether the camera sees them or not.
fn lamp_casters(cx: &FrameContext<'_>, casters: &CasterSet, camera: &View) -> Vec<u32> {
    let frustum = camera.frustum();
    let mut slots = Vec::new();
    casters.of_structure(&frustum, &mut slots);
    let objects = cx.world.objects.objects();
    for (object, _) in objects.iter() {
        let own = casters.of_object(object);
        if own.is_empty() {
            continue;
        }
        let row = cx.world.objects.row(object);
        if row.shown && sphere_test(&frustum, &row.sphere) != SphereTest::Outside && carrier_shown(cx.input, objects, object) {
            slots.extend_from_slice(own);
        }
    }
    slots.sort_unstable();
    slots
}

fn lamp_map(cx: &FrameContext<'_>, camera: View, casters: &[u32]) -> StageDesc {
    let ShadowRules { lamp, apply, .. } = ShadowRules::REACH;
    let bias = lamp.map_or(apply.caster, |lamp| CasterBias { constant: lamp.bias, slope: lamp.slope, ..apply.caster });
    // Depth rises away from the light, as the kit's shader compares it.
    let clear = ClearValues { color: None, depth: Some(1.0), stencil: None };
    let generate = ShadowGenerate { entry: SHADOW_GENERATE, state: Some(bias.map_state()), clear };
    // The light compares with its own camera; only the casters stand back.
    let camera = bias.map_camera(camera);
    let side = camera.size[0];
    let map = CasterMap {
        id: StageId::LightShadowMap,
        map: TargetId::LightShadowMap,
        format: wgpu::TextureFormat::Depth32Float,
        generate: &generate,
        view: camera,
        side,
        casters,
    };
    map.stage(cx, map_key(cx.world, &camera, side, StageId::LightShadowMap, casters))
}

/// The lights of the view that have a shadow: each one's map, then the light
/// itself, so that one target serves them all. They are drawn by the feature
/// that holds the casters; [`super::ReachLights`] copies the depth for them.
pub(in crate::render) fn push_shadowed_lights(cx: &FrameContext<'_>, casters: &CasterSet, out: &mut StageList<ReachGame>) {
    let Some(lights) = cx.game.reach().map(|view| &view.lights) else { return };
    for light in lights.screen.iter().filter(|light| light.shadow.is_some()) {
        let Some(camera) = LightRecord::of(&lights.inline, light.instance).and_then(|record| record.camera()) else { continue };
        let drawn = lamp_casters(cx, casters, &camera);
        out.push(ReachSlot::ShadowedLights, lamp_map(cx, camera, &drawn));
        out.push(ReachSlot::ShadowedLights, light_stage(&cx.input.view, &lights.inline, std::slice::from_ref(light), LightDraw::Shadowed));
    }
}

/// A map of every caster, for the programs it takes.
pub(in crate::render) fn warm_shadowed_lights(cx: &FrameContext<'_>, casters: &CasterSet, out: &mut StageList<ReachGame>) {
    let mut slots = Vec::new();
    // No plane leaves anything out.
    casters.of_structure(&[], &mut slots);
    for (object, _) in cx.world.objects.objects().iter() {
        slots.extend_from_slice(casters.of_object(object));
    }
    slots.sort_unstable();
    // The viewport's size does not affect the caster pipeline.
    let camera = View { size: [128; 2], ..cx.input.view };
    out.push(ReachSlot::ShadowedLights, lamp_map(cx, camera, &slots));
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::objects::object_placement::{ObjectType, test_placed_object};
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    /// With no volumes a cluster shows nothing, and past the walk's end there is
    /// none.
    #[test]
    fn a_cluster_without_volumes_shows_no_light() {
        let region = VisibilityRegion { clusters: Vec::new(), volumes: Vec::new(), overflowed: false };
        assert!(!seen_in(&region, 0, &BoundingSphere { center: [0.0; 3], radius: 1.0 }));
    }

    /// A tag's light that has all but gone out takes no place from another; a
    /// cheap one stays while it has any color.
    #[test]
    fn a_tags_light_needs_a_hundredth_of_color() {
        assert!(!shows_color([0.01, 0.005, 0.0], LEAST_TAG_COLOR));
        assert!(shows_color([0.0, 0.011, 0.0], LEAST_TAG_COLOR));
        assert!(shows_color([0.005, 0.0, 0.0], 0.0), "cheap");
    }

    #[test]
    fn a_cheap_effect_light_keeps_any_positive_near_fade() {
        assert_eq!(cheap_near_fade(1.0, 1.0), 0.0);
        assert!(cheap_near_fade(1.00001, 1.0) > 0.0);
        assert_eq!(cheap_near_fade(2.0, 1.0), 1.0);
    }

    /// The type that hides a light is that of the placement, not of what the
    /// placement brought along.
    #[test]
    fn a_light_on_a_held_weapon_goes_with_its_holder() {
        let row = |kind, origin, parent| {
            let mut row = test_placed_object(0, "", IDENTITY_TRANSFORM);
            (row.kind, row.origin, row.parent) = (kind, origin, parent);
            row
        };
        let placed = ObjectOrigin::Placed { created: 0, placement: 0 };
        let objects = LevelObjects {
            objects: vec![
                row(ObjectType::Biped, placed, None),
                row(ObjectType::Weapon, ObjectOrigin::Held { hand: 0 }, Some(ObjectIndex(0))),
                row(ObjectType::Weapon, placed, None),
                // A placement that hangs on another (Halo 3 on) goes by itself.
                row(ObjectType::Scenery, placed, Some(ObjectIndex(0))),
            ],
            ..LevelObjects::default()
        };
        let hidden = |kind| [0, 1, 2, 3].map(|object| hidden_with(Out { hidden: &[kind], left_out: &[] }, &objects, ObjectIndex(object)));
        assert_eq!(hidden(ObjectType::Biped), [true, true, false, false]);
        assert_eq!(hidden(ObjectType::Weapon), [false, false, true, false]);
        // Left out by itself, the biped takes the weapon it holds along.
        let left_out = |objects_out: &[ObjectIndex]| [0, 1, 2, 3].map(|object| hidden_with(Out { hidden: &[], left_out: objects_out }, &objects, ObjectIndex(object)));
        assert_eq!(left_out(&[ObjectIndex(0)]), [true, true, false, false]);
        assert_eq!(left_out(&[ObjectIndex(3)]), [false, false, false, true]);
    }
}
