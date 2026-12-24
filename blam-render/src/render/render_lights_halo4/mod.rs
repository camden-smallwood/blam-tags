//! Halo 4's and Halo 2 Anniversary's dynamic lights (Ares
//! `render/render_lights`; `MidnightLightParfait`): those of the level's
//! lighting infos and those that objects and effects run, all in one list
//! (`0x140C5C520`).
//!
//! - [`screen`]: point lights and most spots, drawn over the picture.
//! - [`forward`]: artistic spots that are not screen-space, which draw what they
//!   light once more (`RenderSpotlight` X `0x83ADEC20`).
//! - [`shadows`]: the maps of the spots that cast shadows.
//! - [`light_programs`]: the shaders of the first.
//!
//! Every adding light draws before every subtracting one (`0x140C5E6A0`),
//! whatever kind either is. What a light is before it is drawn is blam-sim's
//! (`structures::structure_lighting_info_halo4`, `objects::object_lights_halo4`,
//! `render::render_lights_halo4`).

use std::collections::BTreeMap;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::{EffectWorld, PartKey};
use blam_sim::effects::effects::started::RunId;
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::light_locations::{LightListing, LightPartition};
use blam_sim::objects::light_world::{LightWorld, RunningLight};
use blam_sim::objects::object_lights_halo4::H4LightDefinition;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::rasterizer_performance_throttles::{BudgetRules, BudgetState, DistanceRange};
use blam_sim::render::render_lights::LightChoiceRules;
use blam_sim::render::render_lights_halo4::{H4LevelLight, attached_light, gobo_aspect};
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4GoboTile};
use blam_sim::visibility::visibility_collection::VisibilityRegion;
use blam_sim::visibility::visibility_projections_and_volumes::{SphereTest, visibility_volume_test_sphere};
use blam_tags::math::real_math::{BoundingSphere, distance};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::render::render_game_frame::{FrameContext, ViewContext};
use crate::render::render_lights_screen::{LightBounds, LightCandidate, LightVolume, SMALLEST_NEAR_FADE, choose_lights_with};
use crate::render::render_rules::RenderRules;
use crate::render::render_view_features::FeatureGame;
use crate::render::render_visibility::VisibleLevel;
use crate::render::views::game_views::{Halo4Game, Halo4View};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::MaterialTexture;

pub mod forward;
pub mod light_programs;
pub mod screen;
pub mod shadows;

/// The list walked by `0x140C5E6A0` holds at most this many lights.
const DRAW_LIST_LIMIT: usize = 500;

// ------------------------------------------------------------- the gobos

/// A picture that spots throw.
struct Gobo {
    tag: TagReference,
    tile: Halo4GoboTile,
    texture: MaterialTexture,
    /// Height over width of its image.
    aspect: f32,
}

/// Image 0 of every gobo a world's lights can name. One whose bitmap does not
/// load is none.
#[derive(Default)]
struct Gobos(Vec<Gobo>);

impl Gobos {
    fn place(&self, tag: &TagReference, tile: Halo4GoboTile) -> Option<usize> {
        self.0.iter().position(|gobo| gobo.tile == tile && gobo.tag == *tag)
    }

    fn add(&mut self, cx: &MaterialBuild<'_>, tag: &TagReference, tile: Halo4GoboTile) -> Option<usize> {
        if let Some(place) = self.place(tag, tile) {
            return Some(place);
        }
        let aspect = gobo_aspect(cx.tags, tag)?;
        let texture = cx.textures.bitmap(cx.tags, Some(tag), DefaultImage::White, TextureKind::D2, gobo_sampler(tile));
        self.0.push(Gobo { tag: tag.clone(), tile, texture, aspect });
        Some(self.0.len() - 1)
    }

    /// For the pictures of lights that a first frame does not show.
    fn images(&self, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for gobo in &self.0 {
            visit(gobo.texture.clone(), TextureKind::D2);
        }
    }
}

/// The sampler `setup_gobo_sampler` (X `0x83AE3158`) gives a gobo by its `Tile
/// Behavior`.
fn gobo_sampler(tile: Halo4GoboTile) -> SamplerState {
    let address = match tile {
        Halo4GoboTile::Clamp => wgpu::AddressMode::ClampToEdge,
        Halo4GoboTile::Repeat => wgpu::AddressMode::Repeat,
        Halo4GoboTile::Mirror => wgpu::AddressMode::MirrorRepeat,
    };
    SamplerState { address: [address; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] }
}

// ------------------------------------------------------------- the list

/// The dynamic lights of a world, before they are split by technique.
struct LightList {
    rules: LightChoiceRules,
    gobos: Gobos,
    /// Of a level, whose clusters list its lights. An object by itself is seen
    /// whole, with all of its lights.
    in_level: bool,
    disable_object_attachment_lights: bool,
    effect_light_cap: EffectLightCap,
    level: Vec<LevelRow>,
    /// As [`LightWorld::iter`] gives them.
    attached: Vec<AttachedRow>,
    /// [`LightWorld::list_revision`] of [`Self::attached`].
    revision: Option<u64>,
    /// The level's rows, then the attached ones.
    partition: LightPartition,
    /// By the same number, the place in [`Self::shining`] of one that shines.
    places: Vec<Option<u32>>,
    /// Places of the lights in no cluster's list.
    unlisted: Vec<u32>,
    shining: Vec<Shining>,
}

/// The effect carries the result of the cap check for its whole run, including
/// events that have not started yet (H4 `0x14064E970`, H2A `0x14064C850`).
struct EffectLightCap {
    limit: Option<usize>,
    /// Effect lights submitted in the last frame with a view.
    submitted: usize,
    blocked: BTreeMap<RunId, bool>,
}

impl EffectLightCap {
    fn new(limit: Option<i32>) -> Self {
        let limit = limit.filter(|&limit| limit > 0).map(|limit| limit as usize);
        Self { limit, submitted: 0, blocked: BTreeMap::new() }
    }

    fn admit_new_runs(&mut self, runs: impl IntoIterator<Item = RunId>) {
        let Some(limit) = self.limit else { return };
        let blocked = self.submitted >= limit;
        self.blocked = runs.into_iter().map(|id| (id, self.blocked.get(&id).copied().unwrap_or(blocked))).collect();
    }

    fn blocks(&self, run: RunId) -> bool {
        self.blocked.get(&run).copied().unwrap_or(false)
    }
}

/// A light of the level's lighting infos.
struct LevelRow {
    light: H4LevelLight,
    listing: LightListing,
    gobo: Option<usize>,
}

/// What stays the same of a light that an object or an effect runs while the
/// list does.
struct AttachedRow {
    key: PartKey,
    listing: Option<LightListing>,
    /// It is drawn wherever it is: a cheap light, or any an effect makes, which
    /// `AddMarkerLightToDrawList` (`0x1408DB390`) puts on the draw list without
    /// a place in the level.
    unlisted: bool,
    gobo: Option<usize>,
    fade: DistanceRange,
}

/// A light of the last step that gives light, and which views draw it.
struct Shining {
    volume: LightVolume,
    owner: Option<ObjectIndex>,
    level_fade: Option<DistanceRange>,
    fade: DistanceRange,
    cheap: Option<PartKey>,
}

/// A light as it is now.
struct LightNow<'a> {
    light: &'a Halo4DynamicLight,
    gobo: Option<&'a Gobo>,
    casts: bool,
}

impl LightList {
    /// The world's placed lights and the gobos its running lights can name.
    fn load(cx: &LoadCx<'_>) -> Result<Self, LoadError> {
        let build = cx.materials()?;
        let mut gobos = Gobos::default();
        let mut level = Vec::new();
        if let Some(loaded) = cx.level {
            let placed = &loaded.assembly.lights.lights;
            for (at, light) in H4LevelLight::of_level(loaded, placed) {
                let rest = light.at(0.0);
                // One in no cluster is never drawn.
                let Some(listing) = placed.get(at as usize).and_then(|placed| LightListing::of_level(loaded, &placed.search)) else { continue };
                let tile = rest.definition.gobo_placement.tile;
                let gobo = rest.definition.gobo.as_ref().and_then(|gobo| gobos.add(build, gobo, tile));
                level.push(LevelRow { light, listing, gobo });
            }
        }
        for definition in halo4_lights(cx) {
            if let Some(gobo) = &definition.gobo {
                gobos.add(build, gobo, definition.gobo_placement.tile);
            }
        }
        let throttles = cx.level.map(|level| &level.throttles.set);
        Ok(Self {
            rules: RenderRules::of(cx.game).shadows.lights,
            gobos,
            in_level: cx.level.is_some(),
            disable_object_attachment_lights: throttles.is_some_and(|set| set.flags.disable_object_attachment_lights),
            effect_light_cap: EffectLightCap::new(throttles.and_then(|set| set.max_effect_lights)),
            level,
            attached: Vec::new(),
            revision: None,
            partition: LightPartition::default(),
            places: Vec::new(),
            unlisted: Vec::new(),
            shining: Vec::new(),
        })
    }

    /// Lists the attached lights anew where that has changed.
    fn relist(&mut self, effects: &EffectWorld) {
        let revision = Some(effects.lights.list_revision());
        if self.revision == revision {
            return;
        }
        self.revision = revision;
        let now: Vec<AttachedRow> = effects.lights.iter().map(|light| AttachedRow::of(light, effects, &self.gobos)).collect();
        let same = self.partition_holds(now.len()) && self.attached.iter().zip(&now).all(|(then, now)| then.key == now.key);
        if same {
            // One that moved goes to the head of its new lists, as where the
            // game connects it again.
            for (number, (then, now)) in (self.level.len() as u32..).zip(self.attached.iter().zip(&now)) {
                if then.listing != now.listing {
                    self.partition.relist(number, now.listing.clone());
                }
            }
        } else {
            let level = self.level.iter().map(|row| Some(row.listing.clone()));
            self.partition = LightPartition::new(level.chain(now.iter().map(|row| row.listing.clone())));
        }
        self.attached = now;
    }

    /// Whether the lists were made for as many attached lights.
    fn partition_holds(&self, attached: usize) -> bool {
        !self.attached.is_empty() && self.attached.len() == attached
    }

    /// The lights as they are at `seconds`. `take` keeps one that gives light
    /// under the next place, 0 the first, and answers with what it reaches.
    fn step(&mut self, seconds: f64, eye: Option<[f32; 3]>, effects: &EffectWorld, take: &mut dyn FnMut(LightNow<'_>) -> Option<LightVolume>) {
        self.relist(effects);
        self.effect_light_cap.admit_new_runs(effects.started.iter().map(|run| run.id));
        let count_eye = self.effect_light_cap.limit.and(eye);
        let mut submitted = 0;
        self.places.clear();
        self.unlisted.clear();
        self.shining.clear();
        for row in &self.level {
            let light = row.light.at(seconds as f32);
            let gobo = row.gobo.and_then(|place| self.gobos.0.get(place));
            let place = take(LightNow { light: &light, gobo, casts: true }).map(|volume| {
                self.shining.push(Shining {
                    volume,
                    owner: None,
                    level_fade: Some(DistanceRange { start: row.light.fade_start, end: row.light.cut }),
                    fade: camera_fade(light.definition.camera_fade),
                    cheap: None,
                });
                self.shining.len() as u32 - 1
            });
            self.places.push(place);
        }
        for (running, row) in effects.lights.iter().zip(&self.attached) {
            if attachment_light_is_disabled(self.disable_object_attachment_lights, running.cheap, running.made_by_effect)
                || running.made_by_effect && self.effect_light_cap.blocks(RunId(row.key.run))
            {
                self.places.push(None);
                continue;
            }
            let light = attached_now(running, &effects.lights);
            let gobo = row.gobo.and_then(|place| self.gobos.0.get(place));
            let place = light.and_then(|light| {
                // MCC counts effect submissions before draw-list and view
                // rejection, but after the cheap light's own camera fade
                // (H4 `0x1406486C0`, H2A `0x1406465B0`).
                if running.made_by_effect && count_eye.is_some_and(|eye| {
                    !running.cheap || effects.lights.camera_fade(row.key, distance(light.position, eye)) > 0.0
                }) {
                    submitted += 1;
                }
                let volume = take(LightNow { light: &light, gobo, casts: !running.policy.no_shadow })?;
                self.shining.push(Shining {
                    volume,
                    owner: running.object,
                    level_fade: None,
                    fade: row.fade,
                    cheap: running.cheap.then_some(row.key),
                });
                Some(self.shining.len() as u32 - 1)
            });
            if row.unlisted {
                self.unlisted.extend(place);
            }
            self.places.push(place.filter(|_| !row.unlisted));
        }
        if count_eye.is_some() {
            self.effect_light_cap.submitted = submitted;
        }
    }

    /// The places of the lights that a view collects: those of the clusters it
    /// sees, in the order the walk comes to them, then those in none.
    fn collect(&self, visible: Option<&VisibleLevel>) -> Vec<u32> {
        if !self.in_level {
            return (0..self.shining.len() as u32).take(DRAW_LIST_LIMIT).collect();
        }
        let Some(visible) = visible else { return Vec::new() };
        let mut numbers = Vec::new();
        match &visible.walk {
            Some(walk) => {
                let clusters: Vec<ClusterReference> = walk.region.clusters.iter().map(|reached| reached.cluster).collect();
                self.partition.collect(&clusters, &|at, sphere| sees(&walk.region, at, sphere), &mut numbers);
            }
            None => self.partition.collect(&visible.clusters, &|_, _| true, &mut numbers),
        }
        let listed = numbers.into_iter().filter_map(|number| self.places.get(number as usize).copied().flatten());
        listed.chain(self.unlisted.iter().copied()).take(DRAW_LIST_LIMIT).collect()
    }

    /// What a view draws of the lights: place, brightness and pixels, in the
    /// list's order. `limit`: the level's throttle.
    fn choose(&self, cx: &ViewContext<'_>, limit: usize, scale: &mut BudgetState, draws: impl Fn(u32) -> bool) -> Vec<(u32, f32, LightBounds)> {
        if cx.input.studio.as_ref().is_some_and(|studio| !studio.switches.lights) {
            return Vec::new();
        }
        let candidate = |place: u32| {
            if !draws(place) {
                return None;
            }
            let light = self.shining.get(place as usize)?;
            Some(LightCandidate { light: place, volume: light.volume, fade: light.fade, priority: 0.0, owner: light.owner, near_fade: if light.cheap.is_some() { SMALLEST_NEAR_FADE } else { 0.0 } })
        };
        let candidates: Vec<LightCandidate> = self.collect(cx.visible).into_iter().filter_map(candidate).collect();
        // Each light of the level has a cut of its own.
        let rules = LightChoiceRules { budget: self.rules.budget.map(|budget| BudgetRules { limit, ..budget }), cut: None, ..self.rules };
        choose_lights_with(&candidates, cx, &rules, scale, |place, distance| {
            let light = &self.shining[place as usize];
            if let Some(key) = light.cheap {
                return cx.sim.effects.lights.camera_fade(key, distance);
            }
            // Only structure lighting instances take the tag's fade pair
            // (`0x1412FBEB0`, Halo 2 Anniversary `0x1412FAA30`).
            light.level_fade.map_or(1.0, |fade| placed_fade(fade, distance))
        })
    }

    /// After an edit: the objects' lights may be others under the same numbers.
    fn edited(&mut self) {
        self.revision = None;
        self.attached.clear();
    }
}

/// Both games skip the `gldf` attachment group only (H4 `0x140C9B000`,
/// H2A `0x140C9E280`). The effect submission path has its own throttle.
fn attachment_light_is_disabled(disable_attachments: bool, cheap: bool, made_by_effect: bool) -> bool {
    disable_attachments && cheap && !made_by_effect
}

impl AttachedRow {
    fn of(light: &RunningLight, effects: &EffectWorld, gobos: &Gobos) -> Self {
        let definition = definition_of(light, &effects.lights);
        let fade = definition.map_or_else(DistanceRange::default, |definition| camera_fade((definition.fade[0], definition.fade[1])));
        Self {
            key: light.key,
            listing: light.listing.clone(),
            unlisted: light.cheap || light.made_by_effect,
            gobo: definition.and_then(|definition| gobos.place(definition.gobo.as_ref()?, definition.gobo_placement.tile)),
            fade,
        }
    }
}

/// `Camera Distance Fade Start` and `End` (`ApplyThrottles`, `0x140C5BB20`): an
/// end of 0 never fades.
fn camera_fade((start, end): (f32, f32)) -> DistanceRange {
    if end > 0.0 { DistanceRange { start: start.min(end), end } } else { DistanceRange::default() }
}

fn placed_fade(fade: DistanceRange, distance: f32) -> f32 {
    if distance < fade.end { fade.alpha(distance) } else { 0.0 }
}

fn halo4_light(definition: &LightDefinition) -> Option<&H4LightDefinition> {
    match definition {
        LightDefinition::Halo4(light) => Some(light),
        LightDefinition::Halo1(_) | LightDefinition::Halo2(_) | LightDefinition::Halo3(_) | LightDefinition::Reach(_) => None,
    }
}

/// Every `light` tag that something of the world can run.
fn halo4_lights<'a>(cx: &LoadCx<'a>) -> impl Iterator<Item = &'a H4LightDefinition> {
    let effects: &'a EffectWorld = cx.effects;
    effects.runnable().lights.iter().filter_map(|light| halo4_light(light))
}

/// `None` for a cheap light.
fn definition_of<'a>(light: &RunningLight, lights: &'a LightWorld) -> Option<&'a H4LightDefinition> {
    halo4_light(lights.definition(light.key)?)
}

/// `light` as it shines now; `None` while it is dark, and for one that only the
/// eyes of the unit it is on would see.
fn attached_now(light: &RunningLight, lights: &LightWorld) -> Option<Halo4DynamicLight> {
    let Some(LitLight::Halo4(lit)) = &light.lit else { return None };
    (!light.policy.first_person_only).then(|| attached_light(lit, definition_of(light, lights)))
}

/// Whether one of the volumes through which the `at`th cluster of the walk is
/// seen meets `sphere`.
fn sees(region: &VisibilityRegion, at: usize, sphere: &BoundingSphere) -> bool {
    let center = engine_point(sphere.center);
    let meets = |volume| visibility_volume_test_sphere(volume, center, sphere.radius) != SphereTest::Outside;
    region.clusters.get(at).is_some_and(|cluster| region.cluster_volumes(cluster).iter().any(meets))
}

/// Whether the level's throttle leaves its dynamic lights off (`0x140C5C520`,
/// `0x140C5E6A0`).
fn lights_are_off(cx: &LoadCx<'_>) -> bool {
    cx.level.is_some_and(|level| level.throttles.set.flags.disable_dynamic_lights)
}

fn has_runnable_lights(cx: &LoadCx<'_>) -> bool {
    !cx.carried.lights.is_empty()
        || !cx.carried.cheap_lights.is_empty()
        || !cx.effects.runnable().lights.is_empty()
        || !cx.effects.runnable().cheap_lights.is_empty()
}

/// Whether a light of these colors adds to the picture; one without a channel
/// above 0 takes away from it (`0x140C5F564`).
fn adds(color: [f32; 3]) -> bool {
    color.iter().any(|channel| *channel > 0.0)
}

/// `ps_view_exposure.x`, which the code multiplies the color of a screen light
/// by: the exposure and the screen effects' stops, over the tone curve's white
/// point and the target's eight.
fn view_exposure(cx: &FrameContext<'_>, view: &Halo4View) -> f32 {
    (cx.exposure.stops + Halo4Game::screen(view).sample.settings.stops()).exp2() / (1.493_801_6 * 8.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachment_throttle_skips_only_cheap_object_attachments() {
        assert!(!attachment_light_is_disabled(false, true, false));
        assert!(attachment_light_is_disabled(true, true, false));
        assert!(!attachment_light_is_disabled(true, false, false));
        assert!(!attachment_light_is_disabled(true, true, true));
        assert!(!attachment_light_is_disabled(true, false, true));
    }

    #[test]
    fn effect_cap_latches_at_creation_even_if_the_light_starts_later() {
        let [old, same_frame, blocked, later] = [RunId(0), RunId(1), RunId(2), RunId(3)];
        let mut cap = EffectLightCap::new(Some(2));
        cap.submitted = 1;
        cap.admit_new_runs([old, same_frame]);
        assert!(!cap.blocks(old));
        assert!(!cap.blocks(same_frame));

        cap.submitted = 2;
        cap.admit_new_runs([old, same_frame, blocked]);
        assert!(!cap.blocks(old));
        assert!(!cap.blocks(same_frame));
        assert!(cap.blocks(blocked));

        cap.submitted = 0;
        cap.admit_new_runs([blocked, later]);
        assert!(cap.blocks(blocked));
        assert!(!cap.blocks(later));
        assert!(!cap.blocked.contains_key(&old));
    }

    #[test]
    fn missing_or_nonpositive_effect_cap_does_not_block_new_runs() {
        for limit in [None, Some(0), Some(-1)] {
            let mut cap = EffectLightCap::new(limit);
            cap.submitted = 500;
            cap.admit_new_runs([RunId(0)]);
            assert!(!cap.blocks(RunId(0)));
        }
    }

    #[test]
    fn the_placed_light_fade_starts_at_200_and_cuts_at_255() {
        let default = DistanceRange { start: 200.0, end: 255.0 };
        assert_eq!([199.0, 200.0, 227.5, 255.0, 260.0].map(|distance| placed_fade(default, distance)), [1.0, 1.0, 0.5, 0.0, 0.0]);
        let hard = DistanceRange { start: 40.0, end: 40.0 };
        assert_eq!(placed_fade(hard, 40.0), 0.0);
        assert_eq!(camera_fade((0.0, 0.0)).alpha(260.0), 1.0);
    }

    #[test]
    fn any_positive_channel_puts_a_light_on_the_adding_list() {
        assert!(adds([-2.0, 0.1, 0.0]));
        assert!(!adds([-2.0, 0.0, -0.1]));
    }

    /// Sapien `0x140C5E6A0` draws each light with a channel above 0 as the
    /// list gives it (`0x140C5E780`..`0x140C5E80E`) and keeps the others for a
    /// second loop after the whole list (`0x140C5E842`). The subtracting
    /// slot comes after every slot an adding light of any kind draws in.
    #[test]
    fn slots_draw_adding_lights_first() {
        use crate::render::render_frame_slots::Halo4Slot;

        for adding in [Halo4Slot::DynamicLights, Halo4Slot::ShadowedLights] {
            assert!(adding < Halo4Slot::LightsSubtract, "{adding:?}");
        }
        let slot = |color: [f32; 3]| if adds(color) { Halo4Slot::ShadowedLights } else { Halo4Slot::LightsSubtract };
        let mut drawn = [[-1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2.0, -1.0, 0.0]].map(slot);
        drawn.sort();
        assert_eq!(drawn, [Halo4Slot::ShadowedLights, Halo4Slot::ShadowedLights, Halo4Slot::LightsSubtract, Halo4Slot::LightsSubtract]);
    }
}
