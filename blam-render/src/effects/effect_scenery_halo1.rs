//! Halo CE's effect scenery on the GPU: the running sets of an object's effects (`CeScenerySet`), the feed
//! that hands their quads to the particle stage, and the layer that places them in a level, with their lights,
//! decals and fog.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use blam_sim::physics::collisions::LeafLocator as _;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_tags::math::RealPoint3d;
use crate::effects::effects::add_effect_part;
use crate::effects::effects::corner_capacity;
use crate::effects::effects::placeholder_mesh;
use crate::effects::particle_emitter_material::CornerFeed;
use blam_tags::math::matrix_math::affine_inverse;
use blam_sim::render::render_view::view_frame_of;
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::effects::effects_halo1::CeAdvanceTo;
use blam_sim::effects::effects_halo1::CeEffectDef;
use blam_sim::effects::effects_halo1::CeEventPlays;
use blam_sim::effects::effects_halo1::CeObjectInputs;
use blam_sim::effects::effects_halo1::CeParticleField;
use blam_sim::effects::effects_halo1::CeParticleLight;
use blam_sim::effects::effects_halo1::def_key;
use blam_sim::effects::effects_halo1::reachable_defs;
use blam_sim::render::render_objects_static_lighting_halo1::light_particle;
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1BspAssembly, Halo1LevelAssembly};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::effects::particle_systems_halo1::CeParticleSystemField;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::render::render_view::ViewFrame;
use blam_sim::models::models::LoadedRenderModel;
use {blam_sim::camera::flying_camera::FlyingCamera, blam_sim::render::render_view::View};
use crate::render::render_structure::InstanceOrigin;
use crate::render::render_structure::LevelScene;
use crate::render::render_structure::MeshOrigin;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::matrix_math::max_axis_scale;
use blam_tags::math::real_math::unit_or_unchanged;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::matrix_math::transform_vector;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_scene::Scene;
use blam_sim::effects::particles::ParticleCorner;
use blam_sim::bitmaps::bitmap_group_halo1::CeSecondaryDraw;
use crate::render::views::render_player_view_halo1::level_view::CeLevelView;
use crate::render::render_transparents_halo1::CeFedSprites;
use crate::render::render_transparents_halo1::CeObjectSprite;
use crate::render::render_transparents_halo1::RunLook;
use crate::render::render_transparents_halo1::effect_sprite;
use crate::render::render_transparents_halo1::sprite_records;
use crate::effects::particle_emitter::PARTICLE_ENTRY;
use blam_sim::render::render_fog_halo1::{FogVertexConstants, vertex_fog_survival};
pub use crate::effects::decals_halo1::live::CeLiveDecals;

/// What makes a set's effects' decals on `collision` (CE-FX-AUDIT;
/// `decal_new` with `a5` 0, MCC tag_test `0x5209D0`): the request carried
/// to the world by `transform`, cast along its vector over the structure of
/// the BSP its start is in; `collision_test_vector` with `0x100061` also
/// tests media, so a cast from out of the water that meets the water before
/// the structure (the point just short of the hit under water, by `water`)
/// makes nothing, drawing nothing; else `decal_new_from_collision`
/// (blam-sim `halo1_decal_new_from_effect`) from the effects' random seed.
pub fn ce_decal_maker(
    collision: Arc<blam_sim::physics::collisions::LevelCollision>,
    active: blam_sim::scenario::scenario_constants::BspMask,
    inputs: Arc<blam_sim::structures::structure_runtime_decals_halo1::Halo1DecalInputs>,
    water: blam_sim::effects::effects_halo1::CeWater,
    transform: [f32; 12],
    cache: Arc<blam_sim::structures::structure_runtime_decals_halo1::CeDecalCache>,
) -> blam_sim::effects::effects_halo1::CeDecalMaker {
    use blam_sim::physics::collision_bsp::CollisionTestFlags;
    use blam_sim::structures::structure_runtime_decals_halo1::halo1_decal_new_from_effect;
    blam_sim::effects::effects_halo1::CeDecalMaker(Arc::new(move |request, seed| {
        let start = transform_point(&transform, request.start);
        let vector = transform_vector(&transform, request.vector);
        let at = RealPoint3d { x: start[0], y: start[1], z: start[2] };
        let Some(bsp) = collision.leaf_at(active, at).and_then(|(bsp, _)| collision.bsp(bsp)) else { return Vec::new() };
        let along = blam_tags::math::RealVector3d { i: vector[0], j: vector[1], k: vector[2] };
        if let Some(hit) = bsp.structure.test_vector(at, along, 1.0, CollisionTestFlags::front_facing()) {
            let short = (hit.t - 1.0e-3).max(0.0);
            let before: [f32; 3] = std::array::from_fn(|k| request.start[k] + request.vector[k] * short);
            if !(water.underwater)(request.start) && (water.underwater)(before) {
                return Vec::new();
            }
        }
        let reference = blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"deca")), path: request.definition.clone() };
        let mut cache: &blam_sim::structures::structure_runtime_decals_halo1::CeDecalCache = &cache;
        halo1_decal_new_from_effect(bsp, &inputs, &reference, start, vector, request.radius_modifier, seed, &mut cache).unwrap_or_default()
    }))
}

/// The cluster `object`'s origin is in (`Level::objects` index; the
/// collision's leaf at its placement, among its BSPs), `None` outside every
/// cluster or without an object.
pub fn object_cluster(level: &Level, object: Option<u32>) -> Option<(u8, u16)> {
    let created = level.objects.get(object? as usize)?;
    let placement = level.scenario.placements.get(created.placement as usize)?;
    level.collision.cluster_at(created.bsps, placement.position).map(|c| (c.bsp, c.cluster))
}

/// `instances` of `scene` put in `cluster`.
pub fn place_in_cluster(scene: &mut Scene, instances: &[u32], cluster: Option<(u8, u16)>) {
    for &index in instances {
        if let Some(instance) = scene.instances.get_mut(index as usize) {
            instance.cluster = cluster;
        }
    }
}

/// Name `instances` and the meshes from `first_mesh` on as layer `layer`'s
/// in `out.origins` and `out.meshes`, so the origins cover the scene
/// (Reach's `name_layer` rule, for a compose that pushed through `Scene`).
pub fn name_layer_origins(out: &mut LevelScene, layer: u16, instances: std::ops::Range<u32>, first_mesh: u32) {
    for index in instances {
        if out.origins.len() == index as usize {
            let pick = out.scene.instances[index as usize].pick;
            out.origins.push(InstanceOrigin::Layer { layer, pick });
        }
    }
    for (local, mesh) in (first_mesh..out.scene.meshes.len() as u32).enumerate() {
        if out.meshes.len() == mesh as usize {
            out.meshes.push(MeshOrigin { bsp: 0, mesh: u16::try_from(local).unwrap_or(u16::MAX), layer: Some(layer) });
        }
    }
}

/// How much nearer `sort bias` sorts a group
/// (`_rasterizer_dynamic_unlit_geometry_draw`); the executor's offset adds
/// to the distance, so it is taken off.
const CE_SORT_BIAS: f32 = 0.25;

/// The most corners one Halo CE part can draw: six a sprite for every
/// particle the game's two arrays hold (`particles`, 1024, and `particle
/// system particles`, 512, shared by the whole level), whatever moment the
/// layer was sized at.
const CE_PART_CORNERS: u32 = ((blam_sim::effects::effects_halo1::MOST_PARTICLES + blam_sim::effects::particle_systems_halo1::MOST_SYSTEM_PARTICLES) * 6) as u32;

/// The later moments (seconds past the still) a layer probes its sets at,
/// beside the still itself, to find every part they draw and its reach.
const PROBE_MOMENTS: [f32; 3] = [1.0, 3.0, 6.0];

/// What a sphere behind the eye covers on screen, for
/// `render_frustum_sphere_diameter_in_pixels`: drawn, at its own size.
pub(crate) const BEHIND_EYE: f32 = 1.0e6;

/// A build_sprite strip's corners (left bottom, right bottom, right top,
/// left top: `sprite_vertices`' 00, 01, 11, 10) as two triangles, each
/// wound as the strip winds it.
const STRIP_TRIANGLES: [usize; 6] = [0, 1, 2, 2, 1, 3];

/// Each strip corner's unit square place (the zsprite stream).
const STRIP_UNITS: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];

/// `render_frustum_sphere_diameter_in_pixels` (the GL preview's `pixels`):
/// how many pixels across a sphere of `radius` at `center` (world space)
/// covers in `view`, `right` its right axis, `half_width` half the
/// viewport's width. Behind the eye: [`BEHIND_EYE`].
pub(crate) fn screen_diameter(view: &View, center: [f32; 3], right: [f32; 3], radius: f32, half_width: f32) -> f32 {
    let middle = view.clip(center);
    let side = view.clip(std::array::from_fn(|k| center[k] + right[k] * radius));
    if middle[3] <= 1.0e-6 || side[3] <= 1.0e-6 {
        return BEHIND_EYE;
    }
    ((side[0] / side[3] - middle[0] / middle[3]).abs() * half_width * 2.0).max(0.0)
}

/// `world` in the space `to_world` takes to the world.
pub fn local_frame(to_world: &[f32; 12], world: &ViewFrame) -> ViewFrame {
    if *to_world == IDENTITY_TRANSFORM {
        return *world;
    }
    let inverse = affine_inverse(to_world);
    let turn = |v: [f32; 3]| unit_or_unchanged(transform_vector(&inverse, v));
    ViewFrame { eye: transform_point(&inverse, world.eye), forward: turn(world.forward), right: turn(world.right), up: turn(world.up) }
}

/// One Halo CE sprite strip (`[x, y, z, u, v]` in the object's space) as
/// two triangles in the world: each corner carried by `to_world`, its uv
/// and unit square kept, `color` (red, green, blue, alpha) on every corner,
/// facing `normal`.
pub fn ce_world_corners(corners: [[f32; 5]; 4], color: [f32; 4], to_world: &[f32; 12], normal: [f32; 3]) -> [ParticleCorner; 6] {
    STRIP_TRIANGLES.map(|k| {
        let [x, y, z, u, v] = corners[k];
        ParticleCorner { place: transform_point(to_world, [x, y, z]), sprite: [u, v], next_sprite: [u, v], billboard: STRIP_UNITS[k], color, normal, ..ParticleCorner::default() }
    })
}

/// The fog region `point` is in, from its cluster `cluster`
/// (`scenario_fog_region_index_from_location`, MCC tag_test `0x870B20`):
/// the cluster's region, or for a cluster cut by a fog plane the plane's
/// region where the point is behind the plane (`n·p − d`, plus the
/// region's fog's `distance to water plane` when that fog is water, below
/// 0), else none.
pub fn ce_fog_region(assembly: &Halo1LevelAssembly, cluster: ClusterReference, point: [f32; 3]) -> Option<(&Halo1BspAssembly, u16)> {
    use blam_sim::scenario::scenario_level_assembly_halo1::Halo1ClusterFog;
    let bsp = assembly.bsp(cluster.bsp)?;
    match bsp.clusters.get(usize::from(cluster.cluster))?.fog {
        Halo1ClusterFog::None => None,
        Halo1ClusterFog::Region(region) => Some((bsp, region)),
        Halo1ClusterFog::Plane(index) => {
            let plane = bsp.fog_planes.get(usize::from(index))?;
            let region = plane.front_region?;
            let offset = ce_region_fog(assembly, bsp, region).filter(|fog| fog.is_water).map_or(0.0, |fog| fog.distance_to_water_plane);
            let [a, b, c, d] = plane.plane;
            (a * point[0] + b * point[1] + c * point[2] - d + offset < 0.0).then_some((bsp, region))
        }
    }
}

/// A BSP's fog region's fog, through its fog palette entry.
pub(crate) fn ce_region_fog<'a>(assembly: &'a Halo1LevelAssembly, bsp: &Halo1BspAssembly, region: u16) -> Option<&'a blam_sim::render::render_fog_halo1::FogDefinition> {
    let palette = bsp.fog_regions.get(usize::from(region))?.fog_palette?;
    assembly.fogs.get(bsp.fog_palette.get(usize::from(palette)).copied().flatten()?)
}

/// `scenario_location_underwater` (MCC tag_test `0x8719D0`): the point's
/// fog region's fog is water.
pub fn ce_underwater(assembly: &Halo1LevelAssembly, cluster: ClusterReference, point: [f32; 3]) -> bool {
    ce_fog_region(assembly, cluster, point).and_then(|(bsp, region)| ce_region_fog(assembly, bsp, region)).is_some_and(|fog| fog.is_water)
}

/// `scenario_get_current`'s water answer (MCC tag_test `0x873A70`), which
/// `point_physics_update` reports as being in water: the point's fog
/// region names a fog palette entry and a weather palette entry, and its
/// fog is water.
pub fn ce_in_current(assembly: &Halo1LevelAssembly, cluster: ClusterReference, point: [f32; 3]) -> bool {
    let Some((bsp, region)) = ce_fog_region(assembly, cluster, point) else { return false };
    let has_weather = bsp.fog_regions.get(usize::from(region)).is_some_and(|r| r.weather_palette.is_some());
    has_weather && ce_region_fog(assembly, bsp, region).is_some_and(|fog| fog.is_water)
}

/// A set's water: points of its space carried by `to_world`. `underwater`
/// takes the point's cluster (an effect a particle spawned is located where
/// it was made); `located` the cluster of the set's object (the location an
/// effect the object holds asks with, `scenario_location_underwater`'s
/// first argument); `current` the point's cluster, else, for a point in no
/// cluster (in the solid, where the particle's tracked location keeps the
/// last cluster it was in, `scenario_location_from_point_tracked`), the
/// object's, the cluster it started from.
pub fn ce_water(
    assembly: Arc<Halo1LevelAssembly>,
    collision: Arc<blam_sim::physics::collisions::LevelCollision>,
    active: blam_sim::scenario::scenario_constants::BspMask,
    to_world: [f32; 12],
) -> blam_sim::effects::effects_halo1::CeWater {
    let origin = RealPoint3d { x: to_world[9], y: to_world[10], z: to_world[11] };
    let object = collision.cluster_at(active, origin);
    let at = move |point: [f32; 3], test: fn(&Halo1LevelAssembly, ClusterReference, [f32; 3]) -> bool, assembly: &Halo1LevelAssembly, collision: &blam_sim::physics::collisions::LevelCollision, fallback: Option<ClusterReference>| {
        let world = transform_point(&to_world, point);
        collision.cluster_at(active, RealPoint3d { x: world[0], y: world[1], z: world[2] }).or(fallback).is_some_and(|cluster| test(assembly, cluster, world))
    };
    let (a, c) = (Arc::clone(&assembly), Arc::clone(&collision));
    let underwater = Arc::new(move |point| at(point, ce_underwater, &a, &c, None));
    let a = Arc::clone(&assembly);
    let located = Arc::new(move |point: [f32; 3]| object.is_some_and(|cluster| ce_underwater(&a, cluster, transform_point(&to_world, point))));
    let current = Arc::new(move |point| at(point, ce_in_current, &assembly, &collision, object));
    blam_sim::effects::effects_halo1::CeWater { underwater, located, current }
}

/// The lights `sets`' effects can make (`light` parts, CE-FX-AUDIT;
/// `light_new_unattached` from `sub_7F9B00`), on the level clock: one level
/// dynamic light at each place a light part can make one
/// ([`CeParticleField::light_places`]: the effect's location instances, which
/// stand still on an object at rest), its `light` tag read as an attached
/// one is (blam-sim `halo1_light_definition_read`) and made `dynamic` (an
/// effect's light always is: the GL preview's `read_effect_light`). Each is
/// live ([`CeLiveLight`](blam_sim::objects::lights_halo1::dynamic_light::CeLiveLight)): [`CeSceneryFeed::advance_to`] gives it the value
/// the light at its place has (`CeEffectLightDef::at`: its age's), or none
/// while none is there. The level's light receivers are gathered once at
/// load, which is why every place is: lights the effects their particles
/// spawn make, where the particles land, are not among them.
pub fn ce_effect_lights(
    sets: &[CeScenerySet],
    reader: &blam_sim::tag_files::tag_loader::TagLoader,
    looks: &mut blam_sim::objects::lights_halo1::dynamic_light::CeLightLooks,
) -> CeEffectLights {
    use blam_sim::scenario::scenario_level_assembly_halo1::halo1_light_definition_read;
    use blam_sim::effects::effects_halo1::CeParticleField;
    use blam_sim::render::render_view::posed_on;
    use blam_sim::objects::lights_halo1::dynamic_light::CeDynamicLight;
    use blam_sim::objects::lights_halo1::dynamic_light::CeLiveLight;
    let mut definitions: HashMap<String, Option<blam_sim::scenario::scenario_level_assembly_halo1::Halo1LightDefinition>> = HashMap::new();
    let mut out = CeEffectLights::default();
    for (at, set) in sets.iter().enumerate() {
        let places = CeParticleField::light_places(&set.preview.ce.effects);
        if places.is_empty() {
            continue;
        }
        // How many lights each place holds at once: a copy run on, step by
        // step (an effect that loops makes its next light before the last
        // has gone).
        let mut most = vec![1usize; places.len()];
        let mut copy = set.fresh();
        let mut time = set.time();
        for _ in 0..(LIGHT_PROBE_SECONDS / LIGHT_PROBE_STEP) as usize {
            time += LIGHT_PROBE_STEP;
            copy.advance_to(time);
            for (k, place) in places.iter().enumerate() {
                most[k] = most[k].max(copy.effects.light_values_at(&copy.preview.ce.effects, place).len());
            }
        }
        for (place, most) in places.into_iter().zip(most) {
            for rank in 0..most {
            let Some(path) = set.defs.get(&place.effect).and_then(|def| def.lights.get(place.light)).map(|light| light.path.clone()) else { continue };
            let definition = definitions
                .entry(path.to_ascii_lowercase())
                .or_insert_with(|| {
                    let tag = reader.load(&path, "light", *b"ligh").ok()?;
                    let reference = blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"ligh")), path: path.clone() };
                    let mut definition = halo1_light_definition_read(reference, &tag.root());
                    definition.dynamic = true;
                    Some(definition)
                })
                .clone();
            let Some(definition) = definition else { continue };
            let (position, forward) = posed_on(place.node, place.position, place.forward, None);
            let forward = unit_or_unchanged(transform_vector(&set.transform, forward));
            let up = unit_or_unchanged(transform_vector(&set.transform, blam_tags::math::real_math::perpendicular(forward)));
            let live = Arc::new(CeLiveLight::default());
            live.set(set.effects.light_values_at(&set.preview.ce.effects, &place).get(rank).copied());
            out.lights.push(CeDynamicLight {
                object: set.object.map_or(usize::MAX, |object| object as usize),
                definition,
                look: looks.get(reader, &path),
                position: transform_point(&set.transform, position),
                forward,
                up,
                primary: None,
                change_color: None,
                change_colors: [[1.0; 3]; 4],
                functions: None,
                fixed: None,
                live: Some(Arc::clone(&live)),
                held: blam_sim::objects::lights_halo1::HeldLightColor::default(),
                edit: Default::default(),
            });
            out.slots.push(CeLightSlot { set: at, place, rank, live });
            }
        }
    }
    out
}

/// How long and by what steps [`ce_effect_lights`] runs a copy of a set to
/// find how many lights a place holds at once.
const LIGHT_PROBE_SECONDS: f32 = 10.0;

const LIGHT_PROBE_STEP: f32 = 0.25;

/// How far past their time [`ce_probe_decal_cells`] runs copies of the sets.
const DECAL_PROBE_SECONDS: f32 = 10.0;

/// The (key, cluster) cells `sets`' decals stand in now and over the next
/// [`DECAL_PROBE_SECONDS`] (copies run on), so the live decals have a
/// batch for each cluster they land in.
pub fn ce_probe_decal_cells(
    sets: &[CeScenerySet],
) -> Vec<(crate::effects::decals_halo1::live::LiveDecalKey, (u8, u16))> {
    let copies: Vec<CeScenerySet> = sets
        .iter()
        .filter(|set| set.decal_maker.is_some())
        .map(|set| {
            let mut copy = set.fresh();
            copy.advance_to(set.time() + DECAL_PROBE_SECONDS);
            copy
        })
        .collect();
    let mut cells = CeLiveDecals::cells_of(sets);
    for cell in CeLiveDecals::cells_of(&copies) {
        if !cells.contains(&cell) {
            cells.push(cell);
        }
    }
    cells
}

/// What [`ce_effect_lights`] gives: the lights, and the places the feed
/// keeps them up to date from ([`CeSceneryFeed::set_light_slots`]).
#[derive(Default)]
pub struct CeEffectLights {
    pub lights: Vec<blam_sim::objects::lights_halo1::dynamic_light::CeDynamicLight>,
    pub slots: Vec<CeLightSlot>,
}

/// One live effect light's place: its set, where in the set's effects, and
/// the value it shows.
pub struct CeLightSlot {
    pub set: usize,
    pub place: blam_sim::effects::effects_halo1::CeLightPlace,
    /// Which of the place's lights, newest first.
    pub rank: usize,
    pub live: Arc<blam_sim::objects::lights_halo1::dynamic_light::CeLiveLight>,
}

/// Each slot's light as its set has it now.
pub fn ce_update_effect_lights(sets: &[CeScenerySet], slots: &[CeLightSlot]) {
    for slot in slots {
        let Some(set) = sets.get(slot.set) else { continue };
        slot.live.set(set.effects.light_values_at(&set.preview.ce.effects, &slot.place).get(slot.rank).copied());
    }
}

/// `light_particle` for a set's effects (CE-FX-AUDIT): a point of the
/// set's space carried by `to_world` and sampled on the first BSP of `bsps`
/// (the object's) the assembly and collision both have, as
/// `halo1_object_light_at` picks its BSP; grey where none has it.
pub fn ce_particle_light(
    assembly: Arc<Halo1LevelAssembly>,
    collision: Arc<blam_sim::physics::collisions::LevelCollision>,
    bsps: blam_sim::scenario::scenario_constants::BspMask,
    to_world: [f32; 12],
) -> CeParticleLight {
    CeParticleLight(Arc::new(move |point| {
        let world = transform_point(&to_world, point);
        let found = assembly.bsps.iter().filter(|bsp| bsps.contains(bsp.index)).find_map(|bsp| collision.bsp(bsp.index).map(|c| (bsp, c)));
        match found {
            Some((bsp, c)) => light_particle(&bsp.lighting, c, world),
            None => CeParticleLight::at(None, world),
        }
    }))
}

/// What a Halo CE part draws: its sprite image, look (blend, nonlinear
/// tint, second map's mode), second map and sort bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CePartKey {
    /// The image's address (one decoded image per sheet entry).
    pub image: usize,
    /// The framebuffer blend's list number.
    pub blend: i32,
    pub sort_bias: bool,
    pub nonlinear: bool,
    /// The second map's mode (`Anchor::shader_mode`, 0 for none).
    pub mode: i32,
    /// The second map's image's address (0 for none).
    pub second: usize,
    /// The group it is drawn in: an effect's particles of one definition
    /// (`render_particles`), one contrail (`render_contrail`), one particle
    /// system (`particle_system_render`, whose draws are each a batch of
    /// their own: [`CeQuad::batch`]). `build_sprites_end` sorts a group by
    /// its centroid.
    pub group: (u8, usize, usize, usize),
}

/// [`CePartKey::group`]'s first field: which of `ce_groups`' sources.
const GROUP_EFFECT_SYSTEM: u8 = 0;

pub(crate) const GROUP_SYSTEM: u8 = 1;

const GROUP_CONTRAIL: u8 = 2;

pub(crate) const GROUP_PARTICLE: u8 = 3;

/// One Halo CE sprite in the world, and what it draws with.
pub struct CeQuad {
    pub key: CePartKey,
    pub image: Arc<Image>,
    pub blend: FramebufferBlend,
    pub corners: [ParticleCorner; 6],
    /// Whether it has a second map.
    pub secondary: bool,
    /// The sprite as the `effect` program draws it, its strip in the world.
    pub sprite: CeObjectSprite,
    /// The batch it is sent in (`particle_system_render` sends each draw of
    /// a particle state as its own, sorted from its own centroid); 0 where
    /// the group is the batch.
    pub batch: usize,
}

/// A Halo CE object's effects and particle systems placed in the world
/// (module doc), run by the GL preview's own simulations in the object's
/// space, at rest: no function on, white change colours, no pose.
pub struct CeScenerySet {
    /// What it is, for notes: the object definition and placement.
    pub name: String,
    /// The level object it belongs to (`Level::objects` index).
    pub object: Option<u32>,
    /// The object's space to the world.
    pub transform: [f32; 12],
    pub(crate) preview: Arc<LoadedRenderModel>,
    /// Every effect its effects can run, by `def_key`.
    pub(crate) defs: HashMap<usize, Arc<CeEffectDef>>,
    pub effects: CeParticleField,
    pub(crate) systems: CeParticleSystemField,
    /// Its contrails (`contrail_new` on its markers, `contrails_update`).
    pub(crate) contrails: blam_sim::effects::contrails_halo1::CeContrailField,
    /// What lights what its effects make (a level's structure).
    pub(crate) light: Option<CeParticleLight>,
    /// What its particles land on (a level's structure).
    pub(crate) surface: Option<Arc<dyn blam_sim::effects::particles::ParticleSurface>>,
    /// The level's water.
    pub(crate) water: Option<blam_sim::effects::effects_halo1::CeWater>,
    /// What makes its effects' decals on the level's structure.
    pub(crate) decal_maker: Option<blam_sim::effects::effects_halo1::CeDecalMaker>,
    pub(crate) ground: f32,
    pub(crate) load: u64,
    pub(crate) time: f32,
}

impl CeScenerySet {
    pub(crate) fn new(name: String, preview: Arc<LoadedRenderModel>, transform: [f32; 12], ground: f32, load: u64) -> Self {
        let defs = reachable_defs(&preview.ce.effects).into_iter().map(|def| (def_key(&def), def)).collect();
        Self { name, object: None, transform, preview, defs, effects: CeParticleField::default(), systems: CeParticleSystemField::default(), contrails: Default::default(), light: None, surface: None, water: None, decal_maker: None, ground, load, time: 0.0 }
    }

    /// A fresh copy of it (not yet run), for probing what it will draw.
    fn fresh(&self) -> Self {
        let mut copy = Self::new(self.name.clone(), Arc::clone(&self.preview), self.transform, self.ground, self.load);
        copy.object = self.object;
        copy.light.clone_from(&self.light);
        copy.surface.clone_from(&self.surface);
        copy.water.clone_from(&self.water);
        copy.decal_maker.clone_from(&self.decal_maker);
        copy.lit_and_landed();
        copy
    }

    /// Its simulations take its light and surface.
    pub(crate) fn lit_and_landed(&mut self) {
        self.effects.set_light(self.light.clone());
        self.effects.set_surface(self.surface.clone());
        self.systems.set_surface(self.surface.clone());
        self.effects.set_water(self.water.clone());
        self.systems.set_water(self.water.clone());
        self.effects.set_decal_maker(self.decal_maker.clone());
    }

    /// Where its object's space starts, in the world.
    pub fn origin(&self) -> [f32; 3] {
        [self.transform[9], self.transform[10], self.transform[11]]
    }

    /// The time it was last run to.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Run everything to `time` (seconds) as the GL preview does a frame:
    /// the effects first (`effects_update` in the tick, `advance_ce_effects`),
    /// then the attached particle systems (`particle_systems_update`), each
    /// counting the other's particles against the shared array; a fresh set
    /// starts a pre-roll short of `time`.
    pub fn advance_to(&mut self, time: f32) {
        let at_rest = |_object: u8| CeObjectInputs { outputs: [0.0; 4], active: [false; 4], change_colors: [[1.0; 3]; 4] };
        let others = self.systems.particle_count();
        let to = CeAdvanceTo { bones: None, ground: self.ground, time, load: self.load };
        self.effects.advance(&self.preview.ce.effects, &CeEventPlays::default(), at_rest, to, others);
        let others = self.effects.system_particle_count();
        let to = CeAdvanceTo { bones: None, ground: self.ground, time, load: self.load };
        self.systems.advance(&self.preview.ce.particle_systems, |_object: u8| ([0.0; 4], [false; 4], [[1.0; 3]; 4]), to, others);
        // At rest: a contrail with a primary scale is off, one without lets
        // its points go (`contrails_update` each frame).
        self.contrails.advance(&self.preview.ce.contrails, |_object: u8| ([0.0; 4], [false; 4]), None, self.ground, time, self.load);
        self.time = time;
    }

    /// Every sprite for `view` (world space), as `ce_groups` builds them:
    /// the particle systems effects' parts made, the attached particle
    /// systems, then the effects' particles; each with its image (a sprite
    /// whose image did not decode is left out).
    pub fn quads(&mut self, view: &View) -> Vec<CeQuad> {
        let world = view_frame_of(view);
        let to_world = self.transform;
        let local = local_frame(&to_world, &world);
        let scale = max_axis_scale(&to_world);
        let half_width = view.size[0].max(1) as f32 * 0.5;
        let right = world.right;
        let pixels = |center: [f32; 3], radius: f32| screen_diameter(view, transform_point(&to_world, center), right, radius * scale, half_width);
        let pixel_of = |center: [f32; 3]| 2.0 / pixels(center, 1.0).max(1.0e-4);
        let normal = world.forward.map(|axis| -axis);
        let preview = Arc::clone(&self.preview);
        let mut out = Vec::new();
        let mut push = |group: (u8, usize, usize, usize), batch: usize, image: Option<Arc<Image>>, blend: FramebufferBlend, nonlinear: bool, sort_bias: bool, second: Option<CeSecondaryDraw>, colors: [[f32; 4]; 4], corners: [[f32; 5]; 4]| {
            let color = colors[0];
            let Some(image) = image else { return };
            // The strip in the world; a zsprite's radius is in world units.
            let strip = corners.map(|[x, y, z, u, v]| {
                let [x, y, z] = transform_point(&to_world, [x, y, z]);
                [x, y, z, u, v]
            });
            let second = second.map(|mut draw| {
                draw.radius *= scale;
                draw
            });
            let sprite = effect_sprite(Arc::clone(&image), blend, nonlinear, second, colors, strip);
            let RunLook::Effect { mode, .. } = sprite.look else { return };
            let second_image = sprite.secondary.as_ref().map_or(0, |draw| Arc::as_ptr(&draw.map.image) as usize);
            let key = CePartKey { image: Arc::as_ptr(&image) as usize, blend: blend.shader_number(), sort_bias, nonlinear, mode, second: second_image, group };
            out.push(CeQuad { key, image, blend, corners: ce_world_corners(corners, color, &to_world, normal), secondary: sprite.secondary.is_some(), sprite, batch });
        };
        for (effect, system, quad) in self.effects.system_quads(&preview.ce.effects, &local, pixel_of) {
            let image = self
                .defs
                .get(&effect)
                .and_then(|def| def.systems.get(system))
                .and_then(|def| def.sheets.get(quad.sheet))
                .and_then(|sheet| sheet.images.get(quad.image))
                .cloned()
                .flatten();
            push((GROUP_EFFECT_SYSTEM, effect, system, 0), quad.group + 1, image, quad.blend, quad.nonlinear_tint, quad.sort_bias, quad.secondary, [quad.color; 4], quad.corners);
        }
        for quad in self.systems.quads(&preview.ce.particle_systems, &local, pixel_of) {
            let image = preview
                .ce
                .particle_systems
                .get(quad.system)
                .and_then(|system| system.def.sheets.get(quad.sheet))
                .and_then(|sheet| sheet.images.get(quad.image))
                .cloned()
                .flatten();
            push((GROUP_SYSTEM, quad.system, 0, 0), quad.group + 1, image, quad.blend, quad.nonlinear_tint, quad.sort_bias, quad.secondary, [quad.color; 4], quad.corners);
        }
        // `render_contrail`: a ribbon quad between each two points.
        for quad in self.contrails.quads(&preview.ce.contrails, |_object: u8| [[1.0; 3]; 4], &local) {
            let Some(contrail) = preview.ce.contrails.get(quad.contrail) else { continue };
            let image = contrail.def.images.get(quad.image).cloned().flatten();
            push((GROUP_CONTRAIL, quad.contrail, 0, 0), 0, image, contrail.def.blend, contrail.def.nonlinear_tint, contrail.def.sort_bias, None, quad.colors, quad.corners);
        }
        for quad in self.effects.quads(&preview.ce.effects, None, &local, pixels) {
            let image = self.defs.get(&quad.effect).and_then(|def| def.particles.get(quad.def)).and_then(|particle| particle.images.get(quad.image)).cloned().flatten();
            push((GROUP_PARTICLE, quad.effect, quad.def, 0), 0, image, quad.blend, quad.nonlinear_tint, quad.sort_bias, quad.secondary, [quad.color; 4], quad.corners);
        }
        out
    }
}

/// The sets' corners for the views they are drawn from, by part.
pub struct CeSceneryFeed {
    pub(crate) state: Mutex<CeFeedState>,
}

type CeSortGroup = (usize, (u8, usize, usize, usize));

pub(crate) struct CeFeedState {
    pub(crate) sets: Vec<CeScenerySet>,
    /// (set, key) → part index.
    pub(crate) parts: HashMap<(usize, CePartKey), usize>,
    /// The set and sort group of each part, in part index order.
    groups_by_part: Vec<CeSortGroup>,
    pub(crate) view: Option<View>,
    pub(crate) data: Vec<StorageData>,
    /// Per (set, group), the mean of its sprites' strip corners in `view`
    /// (`build_sprites_end`'s centroid), for every part of the group.
    pub(crate) centroids: HashMap<CeSortGroup, [f32; 3]>,
    /// The level's view fog, where the layer stands in a level.
    pub(crate) fog: Option<Arc<CeLevelView>>,
    /// The sets' effect lights on the level clock ([`ce_effect_lights`]).
    pub(crate) lights: Vec<CeLightSlot>,
    /// The sets' effect decals on the level clock ([`CeLiveDecals`]).
    pub(crate) decals: Option<Arc<CeLiveDecals>>,
}

impl CeSceneryFeed {
    /// Run every set to `time` and drop the corners kept for the last view,
    /// so the next view builds them again (the live level clock,
    /// `debug_frame::advance_level`, as `SetFeed::advance_to` does for the
    /// other games). Each set steps as the GL preview's CE simulations do a
    /// frame (`effects_update` per tick, then `particle_systems_update`);
    /// a time before its last starts it afresh. A time every set is already
    /// at changes nothing, so a paused clock holds the picture.
    pub fn advance_to(&self, time: f32) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut moved = false;
        // A time before a set's starts it afresh: so do the decals' cache.
        if let Some(decals) = &state.decals
            && state.sets.iter().any(|set| set.time() > time)
        {
            decals.cache().reset();
        }
        for set in &mut state.sets {
            if set.time() != time {
                set.advance_to(time);
                moved = true;
            }
        }
        if moved {
            state.view = None;
            ce_update_effect_lights(&state.sets, &state.lights);
            if let Some(decals) = &state.decals {
                decals.advance(&state.sets);
            }
        }
    }

    /// The effect lights it keeps on the clock.
    pub fn set_light_slots(&self, slots: Vec<CeLightSlot>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        ce_update_effect_lights(&state.sets, &slots);
        state.lights = slots;
    }

    /// The effect decals it keeps on the clock.
    pub fn set_decals(&self, decals: Arc<CeLiveDecals>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        decals.advance(&state.sets);
        state.decals = Some(decals);
    }

    /// How many parts it feeds (`CornerFeed::corners`' `part` runs below it).
    #[cfg(any(test, feature = "test-support"))]
    pub fn part_count(&self) -> usize {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).parts.len()
    }

    /// Every part's sprite records for `view` (`sprite_records`, the
    /// `effect` program's), kept for the next ask from the same view. In a
    /// level each corner's alpha takes the view's vertex fog, as every
    /// `effect*.vsh` folds `(1 − Af)(1 − Pf)` into `D0.w` from the window's
    /// fog constants (c6–c9, `_rasterizer_window_set_fog` MCC `0x83F900`;
    /// the effect draw in `rasterizer_transparent_geometry_group_draw`
    /// `0x85F3B0` sets c13, c18 and c26 only).
    fn refresh(state: &mut CeFeedState, view: &View) {
        if state.view.as_ref() == Some(view) {
            return;
        }
        let fog = state.fog.as_ref().map(|level| level.fog(view).vertex_constants());
        let mut records: Vec<Vec<f32>> = (0..state.parts.len()).map(|_| Vec::new()).collect();
        let mut sums: HashMap<CeSortGroup, ([f64; 3], usize)> = HashMap::new();
        for (set, scenery) in state.sets.iter_mut().enumerate() {
            let mut quads = scenery.quads(view);
            ce_order_batches(&mut quads, view);
            for mut quad in quads {
                let sum = sums.entry((set, quad.key.group)).or_insert(([0.0; 3], 0));
                for corner in &quad.sprite.corners {
                    for k in 0..3 {
                        sum.0[k] += f64::from(corner[k]);
                    }
                }
                sum.1 += 4;
                let Some(part) = state.parts.get(&(set, quad.key)).and_then(|&part| records.get_mut(part)) else { continue };
                if let Some(fog) = &fog {
                    fog_sprite(&mut quad.sprite, fog);
                }
                sprite_records(&quad.sprite, part);
            }
        }
        state.data = records.iter().map(|part| StorageData::new(Arc::from(part.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>()))).collect();
        state.centroids = sums.into_iter().map(|(group, (sum, count))| (group, sum.map(|v| (v / count.max(1) as f64) as f32))).collect();
        state.view = Some(*view);
    }
}

/// Within each group, its batches far to near by the distance of their
/// centroids along `view`'s forward (`particle_system_render`'s draws each
/// sort from their own centroid, so a group's farther particles draw
/// first); a group with one batch keeps its order. Stable, so quads of one
/// batch keep theirs.
pub fn ce_order_batches(quads: &mut [CeQuad], view: &View) {
    #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
    let mut centroids: HashMap<((u8, usize, usize, usize), usize), ([f32; 3], usize)> = HashMap::new();
    for quad in quads.iter().filter(|quad| quad.batch != 0) {
        let entry = centroids.entry((quad.key.group, quad.batch)).or_insert(([0.0; 3], 0));
        for corner in &quad.sprite.corners {
            (0..3).for_each(|k| entry.0[k] += corner[k]);
        }
        entry.1 += 4;
    }
    if centroids.is_empty() {
        return;
    }
    let depth = |quad: &CeQuad| -> f32 {
        let Some((sum, count)) = centroids.get(&(quad.key.group, quad.batch)) else { return f32::INFINITY };
        (0..3).map(|k| (sum[k] / *count as f32 - view.position[k]) * view.forward[k]).sum()
    };
    // Groups keep the order they first come in; only a group's own batches move.
    let mut first: HashMap<(u8, usize, usize, usize), usize> = HashMap::new();
    for quad in quads.iter() {
        let next = first.len();
        first.entry(quad.key.group).or_insert(next);
    }
    quads.sort_by(|a, b| first[&a.key.group].cmp(&first[&b.key.group]).then_with(|| depth(b).total_cmp(&depth(a))));
}

/// `sprite`'s corners' alpha times the vertex fog left at each corner
/// (`vertex_fog_survival`, the `effect*.vsh` fog block).
pub fn fog_sprite(sprite: &mut CeObjectSprite, fog: &FogVertexConstants) {
    for (color, corner) in sprite.colors.iter_mut().zip(&sprite.corners) {
        color[3] *= vertex_fog_survival(fog, [corner[0], corner[1], corner[2]]);
    }
}

impl CornerFeed for CeSceneryFeed {
    /// The part's group's centroid in `view` (the game sorts the group, not
    /// the part: `build_sprites_end`).
    fn sort_point(&self, part: usize, view: &View) -> Option<[f32; 3]> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        Self::refresh(&mut state, view);
        let group = state.groups_by_part.get(part)?;
        state.centroids.get(group).copied()
    }

    fn corners(&self, part: usize, view: &View) -> StorageData {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        Self::refresh(&mut state, view);
        state.data.get(part).cloned().unwrap_or_else(|| StorageData::new(Arc::from(Vec::new())))
    }
}

/// What a Halo CE layer attached.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CeSceneryCounts {
    pub sets: usize,
    /// Parts drawn (an image, blend and sort bias of a set).
    pub parts: usize,
    /// The most sprites the parts drew over the load's and probe views.
    pub quads: usize,
}

/// Halo CE's effect scenery in a scene (module doc).
pub struct CeSceneryLayer {
    pub feed: Option<Arc<CeSceneryFeed>>,
    instances: Vec<u32>,
    set_instances: Vec<Vec<u32>>,
    /// What was left out, and why.
    pub notes: Vec<String>,
    pub counts: CeSceneryCounts,
}

/// Six views of `origin`, each from six units off it, looking at it: four
/// round it level, one from above, one from below.
fn probe_views(origin: [f32; 3]) -> Vec<View> {
    const SIZE: [u32; 2] = [640, 360];
    let quarter = std::f32::consts::FRAC_PI_2;
    let turns = [(0.0, 0.0), (quarter, 0.0), (2.0 * quarter, 0.0), (-quarter, 0.0), (0.0, -1.4), (0.0, 1.4)];
    turns
        .iter()
        .map(|&(yaw, pitch)| {
            let camera = |p: [f32; 3]| FlyingCamera { position: RealPoint3d { x: p[0], y: p[1], z: p[2] }, yaw, pitch, fov_y: 1.2, speed: 1.0 };
            let forward = camera(origin).view(SIZE).forward;
            camera(std::array::from_fn(|k| origin[k] - forward[k] * 6.0)).view(SIZE)
        })
        .collect()
}

/// What one part of a set showed over the views it was sized from.
struct PartSeen {
    key: CePartKey,
    image: Arc<Image>,
    look: RunLook,
    second: Option<Arc<Image>>,
    most: usize,
    reach: Aabb,
}

impl CeSceneryLayer {
    /// `sets` into `scene`: per set, a material, placeholder mesh and
    /// instance (tagged [`PARTICLES`](crate::effects::effects::PARTICLES), in no
    /// cluster) for each part it showed from `view` (the load's camera) or
    /// from six units off it along each way, sized for twice its most
    /// sprites there and bounded by every corner it drew. A part no such
    /// view showed has no instance. Each part draws through the object
    /// view's `effect` program ([`CeFedSprites`]): its depth tested, not
    /// written, a zsprite's moved toward the eye. With `fog` (a level's
    /// view), each sprite takes the view's vertex fog
    /// ([`CeSceneryFeed::refresh`]).
    pub fn attach(mut sets: Vec<CeScenerySet>, scene: &mut Scene, view: &View, fog: Option<Arc<CeLevelView>>) -> Self {
        let mut layer = Self { feed: None, instances: Vec::new(), set_instances: Vec::new(), notes: Vec::new(), counts: CeSceneryCounts::default() };
        let mut seen: Vec<Vec<PartSeen>> = Vec::with_capacity(sets.len());
        let origins: Vec<[f32; 3]> = sets.iter().map(CeScenerySet::origin).collect();
        let owners: Vec<Option<u32>> = sets.iter().map(|set| set.object).collect();
        for (set, origin) in sets.iter_mut().zip(&origins) {
            let mut parts: Vec<PartSeen> = Vec::new();
            // The still, then fresh copies run on to later moments: a part
            // its definitions make only later (a system that starts after
            // the still, a sprite of another image) still gets an instance,
            // and its reach covers where its particles go on the clock.
            let mut moments: Vec<CeScenerySet> = PROBE_MOMENTS
                .iter()
                .map(|&later| {
                    let mut copy = set.fresh();
                    copy.advance_to(set.time() + later);
                    copy
                })
                .collect();
            let views: Vec<View> = std::iter::once(*view).chain(probe_views(*origin)).collect();
            for which in 0..=moments.len() {
                for probe in &views {
                let quads = if which == 0 { set.quads(probe) } else { moments[which - 1].quads(probe) };
                let mut drawn: HashMap<CePartKey, usize> = HashMap::new();
                for quad in quads {
                    *drawn.entry(quad.key).or_default() += 1;
                    let at = match parts.iter().position(|part| part.key == quad.key) {
                        Some(at) => at,
                        None => {
                            let reach = Aabb { min: *origin, max: *origin };
                            let second = quad.sprite.secondary.as_ref().map(|draw| Arc::clone(&draw.map.image));
                            parts.push(PartSeen { key: quad.key, image: Arc::clone(&quad.image), look: quad.sprite.look, second, most: 0, reach });
                            parts.len() - 1
                        }
                    };
                    let part = &mut parts[at];
                    for corner in &quad.corners {
                        part.reach.min = std::array::from_fn(|k| part.reach.min[k].min(corner.place[k]));
                        part.reach.max = std::array::from_fn(|k| part.reach.max[k].max(corner.place[k]));
                    }
                }
                for part in &mut parts {
                    part.most = part.most.max(drawn.get(&part.key).copied().unwrap_or(0));
                }
                }
            }
            seen.push(parts);
        }
        layer.counts.sets = sets.len();
        let feed = Arc::new(CeSceneryFeed {
            state: Mutex::new(CeFeedState {
                sets,
                parts: HashMap::new(),
                groups_by_part: Vec::new(),
                view: None,
                data: Vec::new(),
                centroids: HashMap::new(),
                fog,
                lights: Vec::new(),
                decals: None,
            }),
        });
        let mut keys: HashMap<(usize, CePartKey), usize> = HashMap::new();
        let mut groups_by_part = Vec::new();
        for (set, parts) in seen.into_iter().enumerate() {
            let mut own = Vec::new();
            for part in parts {
                // Room for the most it showed, and at least for what the
                // game's particle arrays can hold at once (`CE_PART_CORNERS`):
                // a part grows on the clock past what any probe saw.
                let capacity = if part.most == 0 { 0 } else { corner_capacity(part.most * STRIP_TRIANGLES.len()).max(CE_PART_CORNERS) };
                if capacity == 0 {
                    continue;
                }
                let index = groups_by_part.len();
                keys.insert((set, part.key), index);
                groups_by_part.push((set, part.key.group));
                let sort_offset = if part.key.sort_bias { -CE_SORT_BIAS } else { 0.0 };
                let fed = Arc::clone(&feed) as Arc<dyn CornerFeed>;
                scene.materials.push(MaterialEntry { passes: Arc::new(CeFedSprites::new(PARTICLE_ENTRY, part.look, part.image, part.second, fed, index, sort_offset)) });
                let material = MaterialId(scene.materials.len() as u32 - 1);
                let instance = add_effect_part(scene, placeholder_mesh(capacity, material, origins[set], part.reach), None, owners[set]);
                own.push(instance);
                layer.instances.push(instance);
                layer.counts.parts += 1;
                layer.counts.quads += part.most;
            }
            layer.set_instances.push(own);
        }
        {
            let mut state = feed.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.data = (0..keys.len()).map(|_| StorageData::new(Arc::from(Vec::new()))).collect();
            state.parts = keys;
            state.groups_by_part = groups_by_part;
        }
        layer.feed = Some(feed);
        layer
    }

    /// Set `set`'s scene instances (in the order the sets were given).
    #[cfg(any(test, feature = "test-support"))]
    pub fn instances_of(&self, set: usize) -> &[u32] {
        self.set_instances.get(set).map(Vec::as_slice).unwrap_or_default()
    }

    /// The layer's instances, for a stage's visible set.
    pub fn instances(&self) -> &[u32] {
        &self.instances
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_points_share_a_group_within_a_set_but_not_across_sets() {
        let view = FlyingCamera { fov_y: 1.2, ..Default::default() }.view([640, 360]);
        let group = (GROUP_SYSTEM, 0, 0, 0);
        let empty_group = (GROUP_PARTICLE, 0, 0, 0);
        let key = CePartKey { image: 0, blend: 0, sort_bias: false, nonlinear: false, mode: 0, second: 0, group };
        let first = [1.0, 2.0, 3.0];
        let second = [4.0, 5.0, 6.0];
        let feed = CeSceneryFeed {
            state: Mutex::new(CeFeedState {
                sets: Vec::new(),
                parts: HashMap::from([
                    ((0, key), 0),
                    ((0, CePartKey { image: 1, ..key }), 1),
                    ((1, key), 2),
                    ((1, CePartKey { group: empty_group, ..key }), 3),
                ]),
                groups_by_part: vec![(0, group), (0, group), (1, group), (1, empty_group)],
                view: Some(view),
                data: Vec::new(),
                centroids: HashMap::from([((0, group), first), ((1, group), second)]),
                fog: None,
                lights: Vec::new(),
                decals: None,
            }),
        };

        assert_eq!(feed.sort_point(0, &view), Some(first));
        assert_eq!(feed.sort_point(1, &view), Some(first));
        assert_eq!(feed.sort_point(2, &view), Some(second));
        assert_eq!(feed.sort_point(3, &view), None, "the group has no sprites in this view");
        assert_eq!(feed.sort_point(4, &view), None, "the part does not exist");
    }
}
