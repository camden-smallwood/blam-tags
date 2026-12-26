//! [`ReachLights`]: the lights a view of Halo: Reach draws, and how
//! (`0x140B71A30`, `0x140B96C10`).
//!
//! | Kind | From | Drawn as |
//! |---|---|---|
//! | cheap | objects, effects | over the picture, at most 120 |
//! | screen space | the structure | over the picture, all in range |
//! | screen space | a `light` tag | over the picture, by the throttle and the tag's priority; a frustum may have a shadow |
//! | inline | the structure, a `light` tag | constants of the lit shaders, by the throttle, at most 8 |
//! | re-render | the structure, a `light` tag | what it lights is drawn again, by the throttle |
//!
//! A light is listed by the clusters it reaches, and a view takes those of the
//! clusters it sees (`0x14078BDD0`, `0x140A539E0`), so a light behind a wall takes no place
//! from one in sight. A cheap light is in no cluster: it has a list and a limit
//! of its own. A `light` tag's light has its place or it has none; Reach fades
//! none in or out.
//!
//! What the lights look like is the kit's `lights\light_apply_base.hlsl`
//! (`programs`) and `lights\simple_lights.hlsl` (the materials).

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::PartKey;
use blam_sim::objects::light_locations::{LightListing, LightPartition};
use blam_sim::objects::light_rules::LightRules;
use blam_sim::objects::light_world::{LightWorld, RunningLight};
use blam_sim::objects::object_lights_reach::{ReachLightMethod, ReachLitLight};
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::render_lights::{SIMPLE_LIGHT_SLOTS, SimpleLightRows};
use blam_sim::render::render_lights_reach::{
    ReachLightPlace, ReachLightRank, ReachScreenLight, StructureCheapLights, highest_priority_lights, inline_cone, instance_fade, near_fade, shadow_strength,
    simple_light_rows,
};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::scenario::scenario_level_assembly::LevelLightDefinition;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::{BspLightingInfo, LoadedLevel};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_lighting_info_reach::{MaxLightKind, lights_add_max_light_in_lighting_info};
use blam_tags::math::real_math::{BoundingSphere, distance, dot};
use blam_tags_definitions::runtime::TagReference;

use super::attached::{
    LAMP_MAP_SIDE, LAMP_MAP_SIDE_HIGH, LightDraw, LightTags, carrier_shown, cheap_lights, depth_copy, lamps_cast, lamps_draw_again, light_stage, seen_in,
    shining,
};
use super::programs::{Gels, LampShadow, LightLook, LightRecord, VolumeKind, shader_rows, volume_ways};
use super::{VolumePool, world_throttles};
use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_light_patterns::{LightImage, LightPattern, REACH_RERENDER_MAP_SIDE, RerenderLight, RerenderRules, rerender_stages, rerender_with_casters};
use crate::render::render_lights::light_scale;
use crate::render::render_lights_screen::{InlineLights, LightBounds, LightVolume, ScreenLight, light_bounds};
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_receivers::{DrawAgain, ReceiverKinds, ReceiverQuery, draw_again};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::TargetDesc;
use crate::render::render_view_features::ReachLightsView;
use crate::render::render_volume_meshes::{cube_mesh, light_sphere_mesh};
use crate::render::render_world::SimWorld;
use crate::render::screen_picture_end::screen_sample;
use crate::render::views::game_views::{ReachGame, ReachView, ReachViewState};
use crate::render_methods::gen3_entries::DYNAMIC_LIGHT;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId, MaterialTexture};

/// Near plane of a re-render light's map.
const REDRAW_NEAR: f32 = 0.05;
const MOST_CHEAP_LIGHTS: usize = LightRules::REACH.cheap_lights as usize;
/// Volumes for lights that take no place of the cap (`never priority cull`) or
/// that tags bring after the load.
const SPARE_VOLUMES: u32 = 32;
/// The most lights with a shadow in one view. Others are drawn without.
const MOST_SHADOWED: u32 = 16;

// ---------------------------------------------------------------------------
// Pictures that lights throw

/// Gathers the gels of a world while it loads.
pub(super) struct GelTable<'a> {
    cx: &'a LoadCx<'a>,
    textures: &'a TextureTable,
    known: Vec<(TagReference, u32, bool)>,
    images: Vec<LightImage>,
}

impl<'a> GelTable<'a> {
    fn new(cx: &'a LoadCx<'a>) -> Result<Self, LoadError> {
        Ok(Self { cx, textures: cx.materials()?.textures, known: Vec::new(), images: Vec::new() })
    }

    /// The place of a gel. A frustum throws a flat picture, a sphere a cube
    /// (`light_apply_frustum_gel`, `light_apply_gel`).
    pub fn add(&mut self, bitmap: &TagReference, image: u32, frustum: bool) -> u32 {
        if let Some(at) = place_of_gel(&self.known, bitmap, image, frustum) {
            return at;
        }
        let kind = if frustum { TextureKind::D2 } else { TextureKind::Cube };
        let sampler = SamplerState::bilinear_clamp();
        let named = if image == 0 { None } else { self.cx.tags.key(bitmap).ok() };
        // The first picture is the usual one, and so what a gel falls back to.
        // It comes with the game's rule for a bitmap that is missing.
        let texture = named
            .and_then(|tag| self.textures.get(self.cx.tags, &BitmapUse::Tag(tag), image, kind, sampler))
            .unwrap_or_else(|| self.textures.bitmap(self.cx.tags, Some(bitmap), DefaultImage::White, kind, sampler));
        self.images.push(if frustum { LightImage::Flat(texture) } else { LightImage::Cube(texture) });
        self.known.push((bitmap.clone(), image, frustum));
        self.images.len() as u32 - 1
    }
}

fn place_of_gel(known: &[(TagReference, u32, bool)], bitmap: &TagReference, image: u32, frustum: bool) -> Option<u32> {
    known.iter().position(|(tag, of, flat)| *of == image && *flat == frustum && tag == bitmap).map(|at| at as u32)
}

// ---------------------------------------------------------------------------
// Lights of the structure

/// A light of a BSP's lighting info that is drawn at run time
/// (`lighting_info_light_place`).
struct StructureLight {
    kind: MaxLightKind,
    screen: ReachScreenLight,
    /// The same light as constants of a lit shader.
    rows: [[f32; 4]; 5],
    place: ReachLightPlace,
    /// Fade out distance, fade start distance.
    fade: [f32; 2],
    gel: Option<u32>,
}

/// The level's lights in the order of `LevelLights::lights`, whose numbers the
/// partition and the views use. `None`: one that no view draws.
fn structure_lights(level: &LoadedLevel, gels: &mut GelTable<'_>) -> Vec<Option<StructureLight>> {
    let mut by_bsp = BTreeMap::new();
    let made = level.assembly.lights.lights.iter().map(|light| {
        let LevelLightDefinition::Reach { bsp, instance } = light.definition else { return None };
        let BspLightingInfo::Reach(info) = &level.level.bsp(bsp)?.lighting_info else { return None };
        let lights = by_bsp.entry(bsp).or_insert_with(|| lights_add_max_light_in_lighting_info(bsp, info));
        let made = lights.get(lights.binary_search_by_key(&instance, |light| light.instance).ok()?)?;
        match made.kind {
            // Baked, or there for its flare or its rain alone.
            MaxLightKind::BakeOnly | MaxLightKind::Uber => return None,
            MaxLightKind::Inlined | MaxLightKind::ScreenSpace | MaxLightKind::Rerender => {}
        }
        let screen = ReachScreenLight::of_structure(made, info)?;
        let inline = made.inline.as_ref()?;
        let cone = inline_cone(inline.cone, inline.falloff);
        let gel = info.instances.get(instance as usize)?.gel_reference.as_ref().filter(|gel| !gel.is_none());
        Some(StructureLight {
            kind: made.kind,
            rows: simple_light_rows(screen.position, screen.forward, screen.color, cone, [inline.range.upper, inline.range.lower]),
            place: ReachLightPlace { bounds: light.search.bounds, rank: ReachLightRank::Preplaced },
            fade: [made.fade_out_distance, made.fade_start_distance],
            gel: gel.map(|gel| gels.add(gel, 0, screen.frustum.is_some())),
            screen,
        })
    });
    made.collect()
}

/// Those of the structure's lights that are drawn over the picture.
fn over_picture(structure: &[Option<StructureLight>]) -> impl Iterator<Item = &StructureLight> {
    structure.iter().flatten().filter(|light| light.kind == MaxLightKind::ScreenSpace)
}

/// How many of them have a `volume` of this kind.
fn preplaced(structure: &[Option<StructureLight>], volume: VolumeKind) -> usize {
    over_picture(structure).filter(|light| VolumeKind::of(&light.screen) == volume).count()
}

// ---------------------------------------------------------------------------
// The feature

/// Every light of a level or an object of its own: which of them each view
/// draws, and their stages. The lights of a view with a shadow are drawn by
/// `ReachShadows`, which holds the casters.
pub struct ReachLights {
    structure: Vec<Option<StructureLight>>,
    structure_cheap: BTreeMap<BspIndex, Arc<StructureCheapLights>>,
    /// Where the structure's lights are listed. `None`: an object of its own,
    /// where every view sees every light.
    listings: Option<Vec<Option<LightListing>>>,
    /// The other lights as `partition` lists them, after the structure's.
    listed: Vec<(PartKey, Option<LightListing>)>,
    revision: u64,
    partition: LightPartition,
    tags: LightTags,
    known_gels: Vec<(TagReference, u32, bool)>,
    gels: Gels,
    caps: Caps,
    /// `None`: the kit has not the shaders, and that was said. The lights that
    /// the materials themselves take stay.
    volumes: Option<Volumes>,
    /// Side of the screen-space lamp map; `None` when no such lamp casts.
    lamp_map_side: Option<u32>,
    /// Whether the world can have re-render lights.
    draws_again: bool,
}

/// The performance throttle's numbers.
#[derive(Debug, Clone, Copy)]
struct Caps {
    /// Of `light` tags; with 0 no light at all is drawn over the picture
    /// (`0x140B96C10`).
    screen: usize,
    inline: usize,
    redrawn: usize,
    shadows: bool,
    high_shadow_quality: bool,
}

/// How many volumes a world's views can need at once.
struct VolumeCounts {
    balls: usize,
    clipped: usize,
    frusta: usize,
    /// `None`: no light of the world casts.
    shadowed: Option<u32>,
}

/// The volumes that views give out to their lights over the picture. The parts
/// of their meshes are the ways to draw them ([`volume_ways`]).
#[derive(Clone, Copy)]
struct Volumes {
    balls: VolumePool,
    clipped: VolumePool,
    frusta: VolumePool,
    shadowed: Option<VolumePool>,
}

impl Volumes {
    fn load(cx: &MaterialBuild<'_>, sink: &mut SceneSink, look: &LightLook, counts: &VolumeCounts) -> Result<Self, String> {
        let round = volume_ways(cx, VolumeKind::Ball, false, look)?;
        let clipped = volume_ways(cx, VolumeKind::Clipped, false, look)?;
        let frusta = volume_ways(cx, VolumeKind::Frustum, false, look)?;
        let shadowed = counts.shadowed.map(|count| Ok::<_, String>((volume_ways(cx, VolumeKind::Frustum, true, look)?, count))).transpose()?;
        // Nothing is put into the world before every shader is there.
        let mut pool = |mesh: MeshDesc, ways: Vec<MaterialEntry>, count: u32| {
            let mesh = with_ways(sink, mesh, ways);
            let mesh = sink.mesh(mesh);
            VolumePool::new(sink, mesh, DrawableTags::LIGHT_VOLUME, Layer::Lights, count)
        };
        Ok(Self {
            balls: pool(light_sphere_mesh(MaterialId(0)), round, counts.balls as u32 + SPARE_VOLUMES),
            clipped: pool(cube_mesh(MaterialId(0)), clipped, counts.clipped as u32 + SPARE_VOLUMES),
            // A Reach frustum can have a rectangular section and a gel that
            // fills it. The cube's vertex shader places the corners exactly.
            frusta: pool(cube_mesh(MaterialId(0)), frusta, counts.frusta as u32 + SPARE_VOLUMES),
            shadowed: shadowed.map(|(ways, count)| pool(cube_mesh(MaterialId(0)), ways, count)),
        })
    }
}

/// `mesh`, which has one part, with a part for each of `ways`.
fn with_ways(sink: &mut SceneSink, mut mesh: MeshDesc, ways: Vec<MaterialEntry>) -> MeshDesc {
    let whole = mesh.parts.pop();
    for way in ways {
        let material = sink.material(way);
        mesh.parts.extend(whole.clone().map(|part| MeshPart { material, ..part }));
    }
    mesh
}

impl ReachLights {
    /// `None`: an object that has no light, not even in its effects. A level can
    /// get one by an edit.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let runs = !cx.carried.lights.is_empty()
            || !cx.carried.cheap_lights.is_empty()
            || !cx.effects.runnable().lights.is_empty()
            || !cx.effects.runnable().cheap_lights.is_empty();
        if cx.level.is_none() && !runs {
            return Ok(None);
        }
        let mut table = GelTable::new(cx)?;
        let tags = LightTags::load(cx, &mut table);
        let structure = cx.level.map(|level| structure_lights(level, &mut table)).unwrap_or_default();
        let structure_cheap = cx.level.into_iter().flat_map(|level| {
            level.bsps.iter().filter_map(move |bsp| {
                let reference = level.scenario.bsps.get(usize::from(bsp.index))?.structure.as_ref()?;
                let lights = cx.tags.noted(cx.tags.runtime::<StructureCheapLights>(reference, &()))?;
                Some((bsp.index, lights))
            })
        }).collect();
        let throttles = world_throttles(cx);
        let caps = Caps {
            screen: throttles.screen_lights,
            inline: throttles.inline_lights,
            redrawn: throttles.rerender_lights,
            shadows: !throttles.set.flags.disable_dynamic_light_shadows,
            high_shadow_quality: cx.options.video.high_shadow_quality,
        };
        let draws_again = caps.redrawn > 0
            && (lamps_draw_again(cx) || structure.iter().flatten().any(|light| light.kind == MaxLightKind::Rerender));
        let casts = caps.screen > 0 && caps.shadows && lamps_cast(cx);
        let lamp_side = if caps.high_shadow_quality { LAMP_MAP_SIDE_HIGH } else { LAMP_MAP_SIDE };
        let GelTable { known, images, .. } = table;
        let gels: Gels = images.into();
        let counts = VolumeCounts {
            balls: preplaced(&structure, VolumeKind::Ball) + MOST_CHEAP_LIGHTS + caps.screen,
            clipped: preplaced(&structure, VolumeKind::Clipped) + caps.screen,
            frusta: preplaced(&structure, VolumeKind::Frustum) + caps.screen,
            shadowed: casts.then_some(MOST_SHADOWED),
        };
        let albedo_blend = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals"))).map_or(0.0, |globals| globals.root().real_or("cheap albedo blend", 0.0));
        let names_shaders = over_picture(&structure).any(|light| light.screen.shader.is_some());
        let look = LightLook { gels: gels.clone(), albedo_blend, map_side: lamp_side, names_shaders };
        let volumes = match Volumes::load(cx.materials()?, sink, &look, &counts) {
            Ok(volumes) => Some(volumes),
            Err(why) => {
                cx.note(format!("the lights over the picture are left out: {why}"));
                None
            }
        };
        let listings = cx.level.map(|level| level.assembly.lights.lights.iter().map(|light| LightListing::of_level(&level.level, &light.search)).collect());
        let mut lights = Self {
            structure,
            structure_cheap,
            listings,
            listed: Vec::new(),
            revision: 0,
            partition: LightPartition::default(),
            tags,
            known_gels: known,
            gels,
            caps,
            volumes,
            lamp_map_side: casts.then_some(lamp_side),
            draws_again,
        };
        lights.list(&cx.effects.lights);
        Ok(Some(lights))
    }

    /// Lists every light where it is now.
    fn list(&mut self, running: &LightWorld) {
        self.revision = running.list_revision();
        let now: Vec<(PartKey, Option<LightListing>)> = running.iter().map(|light| (light.key, light.listing.clone())).collect();
        let first = self.structure.len() as u32;
        match &self.listings {
            None => self.partition = LightPartition::everywhere(first + now.len() as u32),
            Some(listings) => {
                let same = !self.listed.is_empty() && self.listed.len() == now.len() && self.listed.iter().zip(&now).all(|(old, new)| old.0 == new.0);
                if same {
                    // One that moved goes to the head of its new lists, as when
                    // the game connects it again.
                    for (light, (old, new)) in (first..).zip(self.listed.iter().zip(&now)) {
                        if old.1 != new.1 {
                            self.partition.relist(light, new.1.clone());
                        }
                    }
                } else {
                    self.partition = LightPartition::new(listings.iter().cloned().chain(now.iter().map(|(_, listing)| listing.clone())));
                }
            }
        }
        self.listed = now;
    }

    /// The lights of the clusters that the view sees, in the order the game
    /// comes to them.
    fn in_view(&self, cx: &ViewContext<'_>) -> Vec<u32> {
        let mut found = Vec::new();
        match cx.visible.and_then(|visible| visible.walk.as_deref()) {
            Some(walk) => {
                let clusters: Vec<ClusterReference> = walk.region.clusters.iter().map(|reached| reached.cluster).collect();
                self.partition.collect(&clusters, &|at, sphere| seen_in(&walk.region, at, sphere), &mut found);
            }
            // Every cluster is shown.
            None => found.extend((0..(self.structure.len() + self.listed.len()) as u32).filter(|&light| self.partition.is_located(light))),
        }
        found
    }

    fn gel_of(&self, lit: &ReachLitLight) -> Option<u32> {
        let gel = lit.gel.as_ref()?;
        place_of_gel(&self.known_gels, &gel.bitmap, gel.image, lit.frustum)
    }

    /// The shadow of a `light` tag's light, `away` from the camera
    /// (`0x140B98720`).
    fn shadow_of(&self, light: &RunningLight, lit: &ReachLitLight, away: f32) -> Option<LampShadow> {
        let tag = self.tags.get(&light.tag).filter(|tag| tag.casts && lit.frustum && !light.policy.no_shadow)?;
        let strength = shadow_strength(away, tag.shadow_cutoff)?;
        let side = tag.details.as_ref().map_or(REACH_RERENDER_MAP_SIDE, |details| details.shadow_side(self.caps.high_shadow_quality));
        Some(LampShadow { strength, side })
    }

    /// The light as the shader over the picture takes it.
    fn screen_form(&self, light: &RunningLight, lit: &ReachLitLight) -> ReachScreenLight {
        let details = self.tags.get(&light.tag).and_then(|tag| tag.details.as_deref());
        let mut form = ReachScreenLight::of_lit(lit, details);
        form.specular &= !light.policy.no_specular;
        form
    }
}

/// One light that a view lists and that shines.
#[derive(Clone, Copy)]
enum Shining<'a> {
    Structure(&'a StructureLight),
    Running(&'a RunningLight, &'a ReachLitLight),
}

/// How a light is drawn; what a cheap light has is a list of its own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    Screen,
    Inline,
    DrawnAgain,
}

impl Shining<'_> {
    fn way(self) -> Option<Way> {
        match self {
            Self::Structure(light) => match light.kind {
                MaxLightKind::ScreenSpace => Some(Way::Screen),
                MaxLightKind::Inlined => Some(Way::Inline),
                MaxLightKind::Rerender => Some(Way::DrawnAgain),
                MaxLightKind::BakeOnly | MaxLightKind::Uber => None,
            },
            Self::Running(_, lit) => Some(match lit.method {
                ReachLightMethod::Screenspace => Way::Screen,
                ReachLightMethod::Inline => Way::Inline,
                ReachLightMethod::Rerender => Way::DrawnAgain,
            }),
        }
    }

    fn place(self) -> ReachLightPlace {
        match self {
            Self::Structure(light) => light.place,
            Self::Running(light, _) => {
                let priority = if light.policy.never_priority_cull { None } else { light.policy.priority };
                ReachLightPlace { bounds: light.search.bounds, rank: ReachLightRank::Tag(priority) }
            }
        }
    }

    /// As constants of a lit shader. The distance fades of a light do not reach
    /// them: a light of the structure is there up to its fade out distance, and
    /// whole (`0x140B956D0`).
    fn rows(self, scale: f32) -> [[f32; 4]; 5] {
        let mut rows = match self {
            Self::Structure(light) => light.rows,
            Self::Running(_, lit) => lit.simple_light_rows(),
        };
        scaled(&mut rows[2], scale);
        rows
    }
}

/// `row`'s color, not what its fourth value holds.
fn scaled(row: &mut [f32; 4], scale: f32) {
    row[..3].iter_mut().for_each(|channel| *channel *= scale);
}

/// What `form` can light.
fn light_volume(form: &ReachScreenLight) -> Option<LightVolume> {
    let (ball, cone) = form.reach();
    match cone {
        Some(angle) => LightVolume::cone(ball.center, form.forward, ball.radius, angle),
        None => LightVolume::sphere(ball.center, ball.radius),
    }
}

/// The world to the picture of `form`'s gel, as the shader over the picture
/// projects it.
fn gel_rows(form: &ReachScreenLight) -> [[f32; 4]; 3] {
    let axis = |v: [f32; 3]| [v[0], v[1], v[2], -dot(v, form.position)];
    let [along, across, high] = [form.forward, form.left, form.up].map(axis);
    let Some([tangent, aspect]) = form.frustum else { return [high, across, along] };
    let flat = |v: [f32; 4], reach: f32| std::array::from_fn(|k| 0.5 * along[k] - 0.5 * v[k] / reach.max(1e-6));
    [flat(across, tangent), flat(high, tangent * aspect), along]
}

/// What a view draws one light over the picture with.
struct OverLight<'a> {
    light: u32,
    form: &'a ReachScreenLight,
    fade: f32,
    gel: Option<u32>,
    shadow: Option<LampShadow>,
    /// [`LightRecord::tip`].
    tip: f32,
    moves: bool,
}

impl<'a> OverLight<'a> {
    /// Whole, with no gel and no shadow.
    fn plain(light: u32, form: &'a ReachScreenLight, moves: bool) -> Self {
        Self { light, form, fade: 1.0, gel: None, shadow: None, tip: 0.0, moves }
    }
}

/// The lights over the picture while a view gathers them.
struct OverPicture<'a> {
    volumes: Volumes,
    view: &'a View,
    screen: Vec<ScreenLight>,
    /// Holds what each volume is drawn with.
    records: InlineLights,
    balls: usize,
    clipped: usize,
    frusta: usize,
    shadowed: usize,
    /// [`light_scale`].
    scale: f32,
}

impl OverPicture<'_> {
    fn add(&mut self, over: &OverLight<'_>) {
        let &OverLight { light, form, fade, gel, shadow, tip, moves } = over;
        let Some(bounds) = light_volume(form).and_then(|volume| light_bounds(self.view, &volume)) else { return };
        let mut record = LightRecord { rows: form.rows(), gel, shadow, tip, moves, scissor: bounds.scissor, shader: form.shader.as_ref().map(shader_rows) };
        scaled(&mut record.rows[4], self.scale * fade);
        // A frustum too wide for a camera has no map (`0x140B99580`).
        let with_map = self.volumes.shadowed.filter(|_| record.camera().is_some()).and_then(|pool| pool.slot(self.shadowed));
        let instance = match with_map {
            Some(instance) => {
                self.shadowed += 1;
                instance
            }
            None => {
                record.shadow = None;
                let (pool, used) = match record.volume() {
                    VolumeKind::Ball => (self.volumes.balls, &mut self.balls),
                    VolumeKind::Clipped => (self.volumes.clipped, &mut self.clipped),
                    VolumeKind::Frustum => (self.volumes.frusta, &mut self.frusta),
                };
                let Some(instance) = pool.slot(*used) else { return };
                *used += 1;
                instance
            }
        };
        record.put(instance, &mut self.records);
        // One target serves all maps, each until the next.
        self.screen.push(ScreenLight { light, instance, bounds, fade, subtract: false, shadow: with_map.map(|_| 0) });
    }
}

impl FrameFeature<ReachGame> for ReachLights {
    fn step(&mut self, _cx: &StepContext<'_>, sim: &mut SimWorld) {
        if sim.effects.lights.list_revision() != self.revision {
            self.list(&sim.effects.lights);
        }
    }

    fn view(&self, cx: &ViewContext<'_>, _state: &mut ReachViewState, out: &mut ReachView) {
        let view = &cx.input.view;
        let eye = view.position;
        // Under the stops of the screen effects too (Sapien 0x140B75F37).
        let scale = light_scale(cx.exposure.stops + screen_sample(cx).settings.stops(), &out.camera_effects);
        let first = self.structure.len() as u32;
        let running: Vec<&RunningLight> = cx.sim.effects.lights.iter().collect();
        let objects = cx.world.objects.objects();

        // What the view lists, by the way it is drawn. A light of the structure
        // is on no list from its fade out distance on.
        let find = |number: u32| -> Option<Shining<'_>> {
            if let Some(light) = self.structure.get(number as usize) {
                return light.as_ref().map(Shining::Structure);
            }
            let light = *running.get((number - first) as usize)?;
            let shown = !light.cheap && light.object.is_none_or(|object| carrier_shown(cx.input, objects, object));
            Some(Shining::Running(light, shining(light).filter(|_| shown)?))
        };
        let structure_fade = |light: &StructureLight| instance_fade(light.screen.position, eye, light.fade[0], light.fade[1]);
        let in_range = |light: Shining<'_>| match light {
            Shining::Structure(light) => structure_fade(light).is_some(),
            Shining::Running(..) => true,
        };
        let listed: Vec<(u32, Shining<'_>)> =
            self.in_view(cx).into_iter().filter_map(|number| Some((number, find(number).filter(|&light| in_range(light))?))).collect();
        let by_priority = |way: Way, places: usize, of: &dyn Fn(Shining<'_>) -> bool| -> Vec<(u32, Shining<'_>)> {
            let candidates = listed.iter().filter(|(_, light)| light.way() == Some(way) && of(*light));
            let taken = highest_priority_lights(candidates.filter_map(|&(number, light)| Some((number, light.place().taken(view)?))), places);
            taken.into_iter().filter_map(|number| Some((number, find(number)?))).collect()
        };

        // The constants every lit thing of the view reads.
        let mut simple = SimpleLightRows::default();
        let mut records = InlineLights::default();
        for (_, light) in by_priority(Way::Inline, self.caps.inline, &|_| true).into_iter().take(SIMPLE_LIGHT_SLOTS) {
            let (at, rows) = (simple.count as usize * 5, light.rows(scale));
            simple.rows[at..at + 5].copy_from_slice(&rows);
            simple.count += 1;
            records.rows.push(rows);
        }
        self.light_transparents(cx, &find, scale, &mut records);

        let mut screen = Vec::new();
        if let Some(volumes) = self.volumes.filter(|_| self.caps.screen > 0) {
            let mut over = OverPicture { volumes, view, screen, records, balls: 0, clipped: 0, frusta: 0, shadowed: 0, scale };
            let markers = cx.visible.into_iter().flat_map(|visible| &visible.clusters).filter_map(|cluster| {
                Some(self.structure_cheap.get(&cluster.bsp)?.shining(cluster.cluster, cx.time))
            }).flatten().take(MOST_CHEAP_LIGHTS);
            let mut places = MOST_CHEAP_LIGHTS;
            let first_marker = first + running.len() as u32;
            for (number, form) in markers.enumerate() {
                over.add(&OverLight::plain(first_marker + number as u32, &form, false));
                places -= 1;
            }
            for (number, lit, fade) in cheap_lights(cx, &running, places) {
                over.add(&OverLight { fade, ..OverLight::plain(first + number, &ReachScreenLight::of_lit(lit, None), true) });
            }
            // The structure's go before the cap and take none of its places.
            for &(number, light) in &listed {
                if let Shining::Structure(light) = light
                    && light.kind == MaxLightKind::ScreenSpace
                    && let Some(fade) = structure_fade(light)
                {
                    over.add(&OverLight { fade, gel: light.gel, ..OverLight::plain(number, &light.screen, false) });
                }
            }
            // One that the camera is too near to keeps its place, dark.
            for (number, light) in by_priority(Way::Screen, self.caps.screen, &|light| matches!(light, Shining::Running(..))) {
                let Shining::Running(light, lit) = light else { continue };
                let away = distance(lit.position, eye);
                let Some(fade) = near_fade(away, lit.near_fading) else { continue };
                let shadow = if cx.input.layers.shown(Layer::Shadows) { self.shadow_of(light, lit, away) } else { None };
                // The tip stands as far behind the light as makes the frustum
                // as wide as the light is there.
                let tip = if lit.frustum { distance(lit.position, lit.origin) } else { 0.0 };
                let form = self.screen_form(light, lit);
                over.add(&OverLight { fade, gel: self.gel_of(lit), shadow, tip, ..OverLight::plain(number, &form, true) });
            }
            OverPicture { screen, records, .. } = over;
        }
        records.by_slot.sort_unstable();

        let redrawn = if self.caps.redrawn > 0 { by_priority(Way::DrawnAgain, self.caps.redrawn, &|_| true) } else { Vec::new() };
        let redrawn: Vec<RerenderLight> = redrawn.into_iter().filter_map(|(number, light)| self.draw_again(cx, number, light, scale)).collect();
        out.lights = ReachLightsView { simple, screen, rerender: redrawn.into(), inline: Arc::new(records) };
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if let Some(side) = self.lamp_map_side {
            out.push(TargetDesc::sized(TargetId::LightShadowMap, wgpu::TextureFormat::Depth32Float, [side; 2]));
        }
        if self.volumes.is_some() {
            // `programs::DEPTH_COPY`.
            out.push(TargetDesc::full(TargetId::ShadowDepth, wgpu::TextureFormat::Depth32Float));
        }
        if self.caps.shadows && self.caps.redrawn > 0 {
            out.push(TargetDesc::sized(TargetId::RerenderShadowMap, wgpu::TextureFormat::Depth32Float, [REACH_RERENDER_MAP_SIDE; 2]));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let Some(lights) = cx.game.reach().map(|view| &view.lights) else { return };
        // Reach redraws the lit receivers before it lights the resolved surfaces
        // (`0x140B96C10`).
        self.push_redrawn(cx, &lights.rerender, out);
        let is_ball = |light: &ScreenLight| LightRecord::of(&lights.inline, light.instance).is_some_and(|record| record.volume() == VolumeKind::Ball);
        let (balls, marked): (Vec<ScreenLight>, Vec<ScreenLight>) =
            lights.screen.iter().filter(|light| light.shadow.is_none()).cloned().partition(is_ball);
        let shadowed = lights.screen.iter().any(|light| light.shadow.is_some());
        push_plain(&cx.input.view, &lights.inline, [&balls, &marked], shadowed, out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let [width, height] = cx.input.view.size;
        let bounds = LightBounds { scissor: [0, 0, width, height], covered: 1.0 };
        let light = |instance: u32, shadow: Option<u32>| ScreenLight { light: 0, instance, bounds, fade: 1.0, subtract: false, shadow };
        if let Some(volumes) = self.volumes {
            let view = &cx.input.view;
            // Without a record a volume is drawn in all its ways.
            let records = InlineLights::default();
            let one_of = |pools: &[VolumePool]| -> Vec<ScreenLight> { pools.iter().filter_map(|pool| pool.slot(0)).map(|slot| light(slot, None)).collect() };
            let shadowed = volumes.shadowed.and_then(|pool| pool.slot(0));
            push_plain(view, &records, [&one_of(&[volumes.balls]), &one_of(&[volumes.clipped, volumes.frusta])], shadowed.is_some(), out);
            if let Some(instance) = shadowed {
                out.push(ReachSlot::ShadowedLights, light_stage(view, &records, &[light(instance, Some(0))], LightDraw::Shadowed));
            }
        }
        // Any material may be lit by a light that draws again: any of the
        // kinds a light's receivers are taken from ([`Self::draw_again`]), and
        // nothing else (no sky, effect or flare quad).
        if self.draws_again {
            let Some(rules) = self.redraw_rules() else { return };
            let want = ReceiverKinds { structure: true, instances: true, objects: true, transparents: false };
            let receivers = cx.visible.set.instances.iter().copied().filter(|&(slot, _)| want.take(cx.world.instance(slot))).collect();
            let everything = RerenderLight {
                light: 0,
                color: [0.0; 3],
                volume: LightVolume::Cone { apex: cx.input.view.position, axis: cx.input.view.forward, reach: 1.0, half_angle: 0.5 },
                scissor: bounds.scissor,
                receivers: Arc::new(DrawAgain { instances: receivers, parts: Arc::default() }),
                pattern: None,
                shadow: self.caps.shadows.then_some(0),
                constants: [[0.0; 4]; 5],
            };
            rerender_with_casters(cx, &[everything], &rules, ReachSlot::ScreenLights, out, |_, _, slots| {
                slots.extend(cx.world.instances.iter().filter_map(|(slot, row)| row.tags.intersects(DrawableTags::SHADOW_CASTER).then_some(slot)));
            });
        }
    }

    /// The gels of the lights that are dark or out of view now.
    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for gel in self.gels.iter() {
            match gel {
                LightImage::Flat(texture) => visit(texture.clone(), TextureKind::D2),
                LightImage::Cube(texture) => visit(texture.clone(), TextureKind::Cube),
            }
        }
    }
}

impl ReachLights {
    /// Lights for the blended parts of objects, which the lights over the
    /// picture do not reach: up to 8 that touch the object's sphere come after
    /// the view's own constants (`0x140BB1DF0`, `0x1409E76C0`, `0x140B96A00`).
    /// Inline lights are among the view's already, whether they took a place or
    /// not, and cheap ones are in no cluster.
    fn light_transparents<'a>(&self, cx: &ViewContext<'_>, find: &dyn Fn(u32) -> Option<Shining<'a>>, scale: f32, records: &mut InlineLights) {
        let own = records.rows.clone();
        let room = SIMPLE_LIGHT_SLOTS - own.len();
        let Some(visible) = cx.visible.filter(|_| room > 0) else { return };
        let objects = cx.world.objects;
        let mut last: Option<(ObjectIndex, Vec<[[f32; 4]; 5]>)> = None;
        let mut found = Vec::new();
        for &(slot, _) in &visible.set.instances {
            let row = cx.world.instance(slot);
            let Some(object) = row.object else { continue };
            if !cx.world.mesh(row.mesh).desc.parts.iter().any(|part| part.kind != PartKind::Opaque) {
                continue;
            }
            // The instances of one object follow each other.
            if last.as_ref().is_none_or(|(of, _)| *of != object) {
                let state = objects.row(object);
                let sphere = state.sphere;
                self.partition.collect(state.cluster.as_slice(), &|_, light| touch(light, &sphere), &mut found);
                let lights = found.iter().filter_map(|&number| find(number)).filter(|light| {
                    light.way().is_some_and(|way| way != Way::Inline) && touch(&light.place().bounds, &sphere)
                });
                last = Some((object, lights.take(room).map(|light| light.rows(scale)).collect()));
            }
            let Some((_, near)) = last.as_ref().filter(|(_, near)| !near.is_empty()) else { continue };
            let first = records.rows.len() as u32;
            records.rows.extend(own.iter().chain(near).copied());
            records.by_slot.push((slot, first, (own.len() + near.len()) as u8));
        }
    }

    /// A light under which what it reaches is drawn again, wherever the camera
    /// looks: its map needs what stands behind the camera, too. `None`: it
    /// covers no pixel.
    fn draw_again(&self, cx: &ViewContext<'_>, number: u32, light: Shining<'_>, scale: f32) -> Option<RerenderLight> {
        let (form, gel) = match light {
            Shining::Structure(light) => (light.screen.clone(), light.gel),
            Shining::Running(light, lit) => (self.screen_form(light, lit), self.gel_of(lit)),
        };
        let casts = match light {
            Shining::Structure(_) => true,
            Shining::Running(light, _) => !light.policy.no_shadow,
        };
        let volume = light_volume(&form)?;
        let scissor = light_bounds(&cx.input.view, &volume)?.scissor;
        let want = ReceiverKinds { structure: true, instances: true, objects: true, transparents: false };
        let mut receivers = draw_again(&ReceiverQuery { world: cx.world, visible: None, sphere: volume.bounds(), planes: None, want });
        receivers.instances.retain(|&(slot, _)| cx.input.shows(cx.world, slot));
        let pattern = gel.and_then(|gel| self.gels.get(gel as usize)).map(|gel| {
            let image = match gel {
                LightImage::Flat(texture) => LightImage::Flat(texture.clone()),
                LightImage::Cube(texture) => LightImage::Cube(texture.clone()),
            };
            Arc::new(LightPattern { image, rows: gel_rows(&form), scroll: [0.0; 2] })
        });
        // A light that shines all round has no map.
        let shadow = casts && self.caps.shadows && form.frustum.is_some() && cx.input.layers.shown(Layer::Shadows);
        Some(RerenderLight {
            light: number,
            color: form.color.map(|channel| channel * scale),
            volume,
            scissor,
            receivers: Arc::new(receivers),
            pattern,
            shadow: shadow.then_some(0),
            constants: light.rows(scale),
        })
    }

    /// The kit forces the compare's bias of these lights to 0
    /// (`default_dynamic_light_ps`).
    fn redraw_rules(&self) -> Option<RerenderRules> {
        (self.caps.redrawn > 0).then_some(RerenderRules {
            entry: DYNAMIC_LIGHT, cap: self.caps.redrawn, map_side: REACH_RERENDER_MAP_SIDE, near: REDRAW_NEAR, bias: 0.0,
        })
    }

    fn push_redrawn(&self, cx: &FrameContext<'_>, lights: &[RerenderLight], out: &mut StageList<ReachGame>) {
        let Some(rules) = self.redraw_rules().filter(|_| !lights.is_empty()) else { return };
        rerender_stages(cx, lights, &rules, ReachSlot::ScreenLights, out);
    }
}

impl LayerOutput for ReachLights {
    fn rebase(&mut self, at: SceneBase) {
        let Some(volumes) = &mut self.volumes else { return };
        volumes.balls.rebase(at);
        volumes.clipped.rebase(at);
        volumes.frusta.rebase(at);
        if let Some(pool) = &mut volumes.shadowed {
            pool.rebase(at);
        }
    }
}

/// The lights without a shadow: the balls, then those whose volumes are marked.
/// The depth copy before these serves the `shadowed` lights too, which follow.
fn push_plain(view: &View, records: &InlineLights, [balls, marked]: [&[ScreenLight]; 2], shadowed: bool, out: &mut StageList<ReachGame>) {
    if !balls.is_empty() {
        out.push(ReachSlot::ScreenLights, light_stage(view, records, balls, LightDraw::Whole));
    }
    if shadowed || !marked.is_empty() {
        out.push(ReachSlot::ScreenLights, depth_copy());
    }
    if !marked.is_empty() {
        out.push(ReachSlot::ScreenLights, light_stage(view, records, marked, LightDraw::Marked));
    }
}

fn touch(a: &BoundingSphere, b: &BoundingSphere) -> bool {
    distance(a.center, b.center) <= a.radius + b.radius
}

/// Where the lights of a view reach that belong to an object or an effect.
/// What they light may not be drawn in a single pass.
pub fn moving_light_spheres(view: &ReachView) -> impl Iterator<Item = BoundingSphere> + '_ {
    let lights = &view.lights;
    let over = lights.screen.iter().filter_map(|light| LightRecord::of(&lights.inline, light.instance)).filter(|record| record.moves);
    over.map(|record| record.ball()).chain(lights.rerender.iter().map(|light| light.volume.bounds()))
}

#[cfg(test)]
mod tests {
    use blam_sim::render::render_lights_reach::LightClip;

    use super::*;

    use crate::render::render_frame_ids::StageId;

    fn frustum(frustum: Option<[f32; 2]>) -> ReachScreenLight {
        ReachScreenLight {
            position: [1.0, 2.0, 3.0],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            power: 1.0,
            attenuation: [10.0, 0.1, 0.0, 1.0],
            frustum,
            specular: true,
            cheap: false,
            clip: None,
            shader: None,
        }
    }

    fn at(rows: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
        rows.map(|row| row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3])
    }

    /// A frustum's gel fills it: its middle lies on the axis, its first corner
    /// left and up. Half the width is the tangent, the height is `aspect` times
    /// the width.
    #[test]
    fn a_flat_gel_fills_the_frustum() {
        let rows = gel_rows(&frustum(Some([0.5, 2.0])));
        assert_eq!(at(&rows, [5.0, 2.0, 3.0]), [2.0, 2.0, 4.0]);
        assert_eq!(at(&rows, [5.0, 4.0, 7.0]), [0.0, 0.0, 4.0]);
        assert_eq!(at(&rows, [5.0, 0.0, -1.0]), [4.0, 4.0, 4.0]);
    }

    /// No light writes the scene's depth, so all that read its copy share one.
    #[test]
    fn the_lights_of_a_frame_copy_the_depth_once() {
        let bounds = LightBounds { scissor: [0, 0, 8, 8], covered: 1.0 };
        let light = ScreenLight { light: 0, instance: 0, bounds, fade: 1.0, subtract: false, shadow: None };
        let copies = |marked: &[ScreenLight], shadowed: bool| {
            let mut out = StageList::new();
            push_plain(&View::default(), &InlineLights::default(), [std::slice::from_ref(&light), marked], shadowed, &mut out);
            out.finish().iter().filter(|stage| stage.id == StageId::ShadowDepthCopy).count()
        };
        let marked = std::slice::from_ref(&light);
        assert_eq!([copies(&[], false), copies(marked, false), copies(&[], true), copies(marked, true)], [0, 1, 1, 1]);
    }

    /// A cube gel is looked up by the direction from the light alone, in its
    /// own axes.
    #[test]
    fn a_cube_gel_turns_with_the_light() {
        assert_eq!(at(&gel_rows(&frustum(None)), [5.0, 4.0, 4.0]), [1.0, 2.0, 4.0]);
    }

    /// A light of the structure has its volume counted by what it is drawn with;
    /// one that is not drawn over the picture has none.
    #[test]
    fn a_clipped_structure_light_has_a_clipped_volume() {
        let light = |kind: MaxLightKind, tangents: Option<[f32; 2]>, clipped: bool| {
            let clip = clipped.then_some(LightClip { center: [0.0; 3], half: [1.0; 3] });
            Some(StructureLight {
                kind,
                screen: ReachScreenLight { clip, ..frustum(tangents) },
                rows: [[0.0; 4]; 5],
                place: ReachLightPlace { bounds: BoundingSphere { center: [0.0; 3], radius: 1.0 }, rank: ReachLightRank::Preplaced },
                fade: [0.0; 2],
                gel: None,
            })
        };
        let structure = [
            light(MaxLightKind::ScreenSpace, None, true),
            light(MaxLightKind::ScreenSpace, None, true),
            light(MaxLightKind::ScreenSpace, None, false),
            light(MaxLightKind::ScreenSpace, Some([1.0, 1.0]), false),
            light(MaxLightKind::Inlined, None, true),
            None,
        ];
        assert_eq!([VolumeKind::Ball, VolumeKind::Clipped, VolumeKind::Frustum].map(|volume| preplaced(&structure, volume)), [1, 2, 1]);
    }

    /// Only inlined lights go to the static pass; the others are drawn over the
    /// picture, again, or not at all. Of nine lights above the bar a throttle
    /// of six takes the six of highest priority, and the shader's slots hold
    /// that many.
    #[test]
    fn only_inline_lights_reach_the_static_pass_and_no_more_than_the_throttle() {
        use blam_sim::objects::light_priority::LightPriority;
        use blam_sim::render::render_lights_reach::TakenLight;

        let way = |kind: MaxLightKind| {
            let light = StructureLight {
                kind,
                screen: frustum(None),
                rows: [[0.0; 4]; 5],
                place: ReachLightPlace { bounds: BoundingSphere { center: [0.0; 3], radius: 1.0 }, rank: ReachLightRank::Preplaced },
                fade: [0.0; 2],
                gel: None,
            };
            Shining::Structure(&light).way()
        };
        let inline = [MaxLightKind::ScreenSpace, MaxLightKind::Inlined, MaxLightKind::Rerender, MaxLightKind::BakeOnly, MaxLightKind::Uber]
            .map(|kind| way(kind) == Some(Way::Inline));
        assert_eq!(inline, [false, true, false, false, false]);

        let view = View::default();
        let listed: Vec<(u32, TakenLight)> = (0..9u32).map(|number| {
            let priority = LightPriority { near: 1.0, far: 0.5 + number as f32 * 0.01, power: 1.0 };
            let bounds = BoundingSphere { center: [10.0, 0.0, 0.0], radius: 1.0 };
            let place = ReachLightPlace { bounds, rank: ReachLightRank::Tag(Some(priority)) };
            (number, place.taken(&view).expect("above the bar"))
        }).collect();
        let throttle = 6;
        let mut drawn = highest_priority_lights(listed, throttle);
        drawn.sort_unstable();
        assert_eq!(drawn, [3, 4, 5, 6, 7, 8]);
        assert!(throttle <= SIMPLE_LIGHT_SLOTS);
    }
}
