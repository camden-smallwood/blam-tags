//! Effect scenery's attached effects, loaded as the object view loads the object (Ares `effects/effect_scenery`):
//! the loader that reads a level's placed objects' effects into running particle sets, light volumes, beams,
//! tracers, ripples and screen effects. Its rules are the engine's (`blam_sim::effects::effect_scenery`); the
//! loader itself stays here while the sets it builds are this crate's (`ParticleSet`).

use blam_sim::effects::effect_scenery::object_group_tag;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::physics::collisions::LeafLocator as _;
use blam_sim::scenario::scenario::Placement;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_tags::math::RealPoint3d;
use crate::effects::particle_system::ParticleSet;
use crate::effects::particle_system::SetFlight;
use blam_sim::render::render_view::view_frame_of;
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::effects::effects_halo1::CeParticleField;
use blam_sim::render::render_objects_static_lighting_halo1::light_particle;
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1BspAssembly, Halo1LevelAssembly};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::render::render_view::PlacementTurn;
use blam_sim::effects::strips::Gen3StripAt;
use blam_sim::effects::effects::projectiles::ProjectilePartAt;
use blam_sim::models::models::LoadedRenderModel;
use {blam_sim::camera::flying_camera::FlyingCamera, blam_sim::render::render_view::View};
use blam_sim::math::bounds::IDENTITY_TRANSFORM;
use blam_sim::math::bounds::max_axis_scale;
use blam_sim::math::bounds::normalize;
use blam_sim::math::bounds::transform_point;
use blam_sim::math::bounds::transform_vector;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_scene::Scene;
use blam_sim::effects::particles::ParticleCorner;
use blam_sim::effects::particles::ParticleSystem;
use crate::render::views::render_player_view_halo1::CeLevelView;
use crate::render::render_transparents_halo1::CeFedSprites;
use crate::render::render_transparents_halo1::CeObjectSprite;
use crate::render::render_transparents_halo1::RunLook;
use crate::render::render_transparents_halo1::effect_sprite;
use crate::render::render_transparents_halo1::sprite_records;
use blam_sim::effects::particles::particle_ground;
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
pub use blam_sim::structures::structure_runtime_decals_halo1::CeLiveDecals;
use crate::effects::effect_scenery_halo1::BEHIND_EYE;
use crate::effects::effect_scenery_halo1::CeFeedState;
use crate::effects::effect_scenery_halo1::CePartKey;
use crate::effects::effect_scenery_halo1::CeQuad;
use crate::effects::effect_scenery_halo1::CeSceneryLayer;
use crate::effects::effect_scenery_halo1::CeScenerySet;
use crate::effects::effect_scenery_halo1::GROUP_PARTICLE;
use crate::effects::effect_scenery_halo1::GROUP_SYSTEM;
use blam_sim::effects::effect_scenery_halo2::H2LevelWind;
use blam_sim::effects::effect_scenery_halo2::H2Media;
use blam_sim::effects::effect_scenery_halo2::LevelSurface;
use blam_sim::effects::effect_scenery::SceneryFunctions;
use crate::effects::effect_scenery_halo1::ce_decal_maker;
use crate::effects::effect_scenery_halo1::ce_effect_lights;
use crate::effects::effect_scenery_halo1::ce_in_current;
use crate::effects::effect_scenery_halo1::ce_order_batches;
use crate::effects::effect_scenery_halo1::ce_particle_light;
use crate::effects::effect_scenery_halo1::ce_region_fog;
use crate::effects::effect_scenery_halo1::ce_underwater;
use crate::effects::effect_scenery_halo1::ce_water;
use crate::effects::effect_scenery_halo1::ce_world_corners;
use crate::effects::effect_scenery_halo1::fog_sprite;
use crate::effects::effect_scenery_halo1::local_frame;
use crate::effects::effect_scenery_halo1::object_cluster;
use blam_sim::effects::effect_scenery::placement_transform_of;
use blam_sim::effects::effect_scenery::runs_at_rest;
use crate::effects::effect_scenery_halo1::screen_diameter;
use blam_sim::effects::effect_scenery::starts_effects_at_rest;

/// Which created objects a level reads attached effects from (module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneryObjects {
    /// The effect scenery objects (`efsc`), whatever they attach.
    EffectScenery,
    /// Every created object whose definition attaches an effect (Halo CE:
    /// or a particle system) with no `primary scale`.
    Attached,
}

impl SceneryObjects {
    /// FX's rule for Halo 3 and ODST (effect scenery); every attaching
    /// object for Reach, Halo 4, Halo 2 and Halo CE (module doc).
    pub fn of_game(game: GameId) -> Self {
        match game {
            GameId::Halo3 | GameId::Halo3Odst => Self::EffectScenery,
            _ => Self::Attached,
        }
    }

    /// Whether objects of `kind` are read.
    pub fn takes(self, kind: ObjectType) -> bool {
        match self {
            Self::EffectScenery => kind == ObjectType::EffectScenery,
            Self::Attached => true,
        }
    }
}

/// `parts` on an object placed with `turn`: each that kept the world's axes
/// when its effect was made taken back through the turn by `place` (the
/// part's `placed_by`, [`PartFollow::placed_by`](blam_sim::render::render_view::PartFollow::placed_by)), so `to_world` lands it
/// where the game makes it; the rest shared as they are.
fn placed_by<T>(parts: &[Arc<T>], turn: &PlacementTurn, place: impl Fn(&T, &PlacementTurn) -> Option<T>) -> Vec<Arc<T>> {
    parts.iter().map(|part| place(part, turn).map_or_else(|| Arc::clone(part), Arc::new)).collect()
}

/// The space an object's particle `systems` run in, and the systems in it,
/// for a placement `to_world`. Halo 3 drops a placement's scale from its
/// particles: a location's matrix carries the object's scale only in its
/// position (`node × marker`, Ares `render_models.cpp:237`), and MCC Sapien's
/// `c_particle_emitter::calc_matrix` (0x1407A0410) copies it unscaled into
/// the emitter, whose spawn turns offsets and velocities by its 3×3 alone
/// (Ares `particle_emitter.cpp:652`) and whose draw uploads only its
/// forward, left, up and position (0x1408313B5: `+4`, `+0x10`, `+0x1C`,
/// `+0x28`, never the scale at `+0`). So a scale-2 altar's trails travel and
/// size as a scale-1 one's, from twice as far off its origin. Reach's MCC
/// Sapien does the same (`calc_matrix` 0x1409661E0, upload 0x140B8B4CE);
/// ODST is taken as Halo 3's (its engine, not read). Halo 4's GPU draw
/// uploads the same four rows (0x140C66372), but another of its draws reads
/// the matrix whole (0x140C63391), so Halo 4, and Halo 2 and Halo CE, keep
/// the scaled space.
fn particle_space(game: GameId, to_world: [f32; 12], systems: Vec<Arc<ParticleSystem>>) -> ([f32; 12], Vec<Arc<ParticleSystem>>) {
    let scale = max_axis_scale(&to_world);
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) || scale <= 0.0 || (scale - 1.0).abs() < 1e-6 {
        return (to_world, systems);
    }
    let mut space = to_world;
    for k in 0..3 {
        let axis = normalize([to_world[3 * k], to_world[3 * k + 1], to_world[3 * k + 2]]);
        space[3 * k..3 * k + 3].copy_from_slice(&axis);
    }
    let systems = systems
        .into_iter()
        .map(|system| {
            let mut placed = (*system).clone();
            placed.position = system.position.map(|v| v * scale);
            Arc::new(placed)
        })
        .collect();
    (space, systems)
}

/// A definition as the object preview loads it: its gen3/Halo 2 systems,
/// its Halo CE effects (when it has any), and where its particles land.
#[derive(Default)]
struct LoadedScenery {
    systems: Vec<Arc<ParticleSystem>>,
    /// Its started attachments' light volumes (`event_generate_part`'s
    /// `ltvl` parts), the same attachments as `systems`.
    volumes: Vec<blam_sim::effects::light_volumes::Gen3LightVolumeAt>,
    /// Its started attachments' beams (`beam` parts); a contrail on a still
    /// object draws nothing.
    beams: Vec<Arc<blam_sim::effects::strips::Gen3StripAt>>,
    /// Halo 4: its started attachments' point-to-point tracers (`trac`
    /// parts, RH-FX); a trailing one on a still object draws nothing.
    tracers: Vec<blam_sim::effects::tracers_halo4::H4TracerAt>,
    ce: Option<Arc<LoadedRenderModel>>,
    ground: f32,
    /// The gen3 games: what decides, per placement, which of its effect
    /// attachments start ([`SceneryFunctions`]).
    functions: Option<SceneryFunctions>,
    /// Halo 3, ODST: its started attachments' water ripple parts (`rwrd`,
    /// H3-RIPPLE), the same attachments as `systems`.
    ripples: Vec<blam_sim::effects::ripples::Gen3RippleAt>,
    /// Halo 3, ODST: its started attachments' area screen effects (`sefc`
    /// parts, H3-SCREENFX), the same attachments as `systems`.
    screens: Vec<blam_sim::effects::screen_effect::Gen3ScreenEffectAt>,
    /// Halo 3, ODST: its started attachments' parts that fire projectiles
    /// (`event_generate_part`'s object case, PROJ), the same attachments as
    /// `systems`.
    projectiles: Vec<Arc<blam_sim::effects::effects::projectiles::ProjectilePartAt>>,
}

/// What a projectile's own attachments draw as it flies (PROJ): their
/// effects' particle systems, light volumes and contrails, at its origin. A projectile has no
/// model (riverworld's `tower_pulse.projectile`), so it is not loaded as an
/// object preview: its attachments are read alone, and every location lands
/// on its origin (`part_markers`: no marker answers, the effect's own point).
/// Only the attachments `attachments_new` starts at rest: an unset primary
/// scale (one read from a function of the projectile is not traced).
#[derive(Default)]
struct ProjectileFeatures {
    systems: Vec<Arc<ParticleSystem>>,
    volumes: Vec<blam_sim::effects::light_volumes::Gen3LightVolumeAt>,
    contrails: Vec<Arc<blam_sim::effects::strips::Gen3StripAt>>,
    /// Its lens flare parts: the flare, its effect's events and the part's.
    flares: Vec<(String, Arc<blam_sim::effects::effects::EffectTimes>, usize)>,
}

/// A read object of a level: its `Level::objects` index, placement,
/// definition path and loaded definition, and (Halo 3, ODST) the function
/// values its systems read.
struct Placed<'l> {
    index: usize,
    placement: &'l Placement,
    path: &'l str,
    loaded: Rc<LoadedScenery>,
    values: Option<blam_sim::objects::object_functions::FunctionValues>,
}

/// Loads object definitions once each, and places them (module doc).
pub struct EffectSceneryLoader<'a> {
    source: &'a TagSource,
    game: GameId,
    objects: SceneryObjects,
    names: Option<Rc<crate::core::format::TagNameIndex>>,
    loaded: HashMap<(String, String), Option<Rc<LoadedScenery>>>,
    /// The projectiles effect parts fire, read once each (PROJ).
    projectiles: HashMap<String, Rc<ProjectileFeatures>>,
    /// The level's collision, once read ([`Self::level_collision`]).
    collision: Option<Arc<blam_sim::physics::collisions::LevelCollision>>,
    /// Halo CE: the decal definitions the last [`Self::ce_sets`]' effects
    /// can make, read once (the live decals' batch keys).
    pub decal_inputs: Option<Arc<blam_sim::structures::structure_runtime_decals_halo1::Halo1DecalInputs>>,
    /// Halo CE: the decal vertex cache and `decals` array those makers share.
    pub decal_cache: Option<Arc<blam_sim::structures::structure_runtime_decals_halo1::CeDecalCache>>,
    /// Read objects whatever they start at rest (a test's).
    pub every_object: bool,
    /// Halo 3 and ODST: the level's water, which colliders that `collide
    /// with media` meet ([`LevelSurface::with_water`]).
    water: Option<Arc<blam_sim::physics::water_physics::WaterVolumes>>,
    /// Halo 2: the level's media planes ([`H2Media`]).
    h2_media: Option<Arc<H2Media>>,
    /// Halo 2: the level's winds ([`H2LevelWind`]).
    h2_wind: Option<Arc<H2LevelWind>>,
    /// The level's placed objects' collision (`object_collision`), for
    /// colliders that meet objects.
    object_colliders: Option<Arc<dyn blam_sim::physics::collisions::ObjectColliders>>,
    /// Reach and Halo 4: the level view's collision heap
    /// ([`Self::with_collision_heap`]).
    heap: Option<Arc<blam_sim::effects::particles::collision_heap::CollisionHeap>>,
    /// The kit's root folder as the kit names it ([`Self::with_kit_root`]).
    kit_root: Option<std::path::PathBuf>,
    /// What did not load, and why.
    pub notes: Vec<String>,
}

impl<'a> EffectSceneryLoader<'a> {
    /// A loader reading `source` (a loose kit) of `game`, its objects
    /// [`SceneryObjects::of_game`].
    pub fn new(source: &'a TagSource, game: GameId) -> Self {
        Self { source, game, objects: SceneryObjects::of_game(game), names: None, loaded: HashMap::new(), projectiles: HashMap::new(), collision: None, decal_inputs: None, decal_cache: None, every_object: false, water: None, h2_media: None, h2_wind: None, object_colliders: None, heap: None, kit_root: None, notes: Vec::new() }
    }

    /// The level surface a set placed by `to_world` meets (as the loader's
    /// own sets'), scoring into the loader's heap as `key` where it has one;
    /// none where the game's colliders meet no level (REACH-FX-AUDIT: Halo
    /// 4's flag effects).
    pub fn surface_for(&mut self, level: &Level, to_world: [f32; 12], key: u64) -> Option<Arc<dyn blam_sim::effects::particles::ParticleSurface>> {
        let collision = self.level_collision(level)?;
        let mut surface = LevelSurface::new(collision, level.active, to_world);
        if let Some(objects) = &self.object_colliders {
            surface = surface.with_object_collision(Arc::clone(objects));
        }
        if let Some(heap) = &self.heap {
            surface = surface.with_budget(Arc::clone(heap), key);
        }
        Some(Arc::new(surface))
    }

    /// The same loader, its sets' colliders scoring into `heap` (Reach,
    /// Halo 4, REACH-FX-AUDIT): its sets come back unrun, for the caller to
    /// run together ([`advance_sets_lockstep`](crate::effects::particle_system::advance_sets_lockstep)).
    pub fn with_collision_heap(mut self, heap: Arc<blam_sim::effects::particles::collision_heap::CollisionHeap>) -> Self {
        self.heap = Some(heap);
        self
    }

    /// The same loader for a kit whose root folder is `kit_root` (`None`: the
    /// tags folder's parent), where Halo CE's Game Shaders find the kit's
    /// shader source.
    pub fn with_kit_root(mut self, kit_root: Option<std::path::PathBuf>) -> Self {
        self.kit_root = kit_root;
        self
    }

    /// The same loader, its Halo 2 particles blown by `wind` (H2-FX-AUDIT).
    pub fn with_h2_wind(mut self, wind: Arc<H2LevelWind>) -> Self {
        self.h2_wind = Some(wind);
        self
    }

    /// The same loader, its colliders meeting `objects` (the level's placed
    /// objects, `object_collision`).
    pub fn with_object_collision(mut self, objects: Arc<dyn blam_sim::physics::collisions::ObjectColliders>) -> Self {
        self.object_colliders = Some(objects);
        self
    }

    /// The same loader, its Halo 2 colliders meeting `media` (H2-FX-AUDIT).
    pub fn with_h2_media(mut self, media: Arc<H2Media>) -> Self {
        self.h2_media = Some(media);
        self
    }

    /// The same loader, its colliders meeting `water` (Halo 3, ODST).
    pub fn with_water(mut self, water: Arc<blam_sim::physics::water_physics::WaterVolumes>) -> Self {
        self.water = Some(water);
        self
    }

    /// The same loader reading `objects` instead.
    pub fn with_objects(mut self, objects: SceneryObjects) -> Self {
        self.objects = objects;
        self
    }

    /// `path` of `group` as the object preview loads it, once.
    fn definition(&mut self, path: &str, group: &str) -> Option<Rc<LoadedScenery>> {
        let key = (path.to_ascii_lowercase(), group.to_owned());
        if let Some(known) = self.loaded.get(&key) {
            return known.clone();
        }
        let loaded = match self.load(path, group) {
            Ok(loaded) => Some(Rc::new(loaded)),
            Err(why) => {
                self.notes.push(format!("{group} {path}: {why}"));
                None
            }
        };
        self.loaded.insert(key, loaded.clone());
        loaded
    }

    fn load(&mut self, path: &str, group: &str) -> Result<LoadedScenery, String> {
        use crate::core::format::TagNameIndexExt as _;
        let group_tag = object_group_tag(group).ok_or_else(|| format!("`{group}` is not an object group"))?;
        let root = self.source.loose_root().ok_or("only a loose kit's objects are read")?;
        let tag = crate::app::export::load_referenced_tag_from_source(self.source, path, group, group_tag).map_err(|error| error.to_string())?;
        // Effect scenery is read whatever it attaches (FX's rule); another
        // object only when it starts something at rest: the gen3 games by
        // its functions' values ([`SceneryFunctions`]), placement by
        // placement; other games while a scale is unset.
        let rest_game = blam_sim::objects::object_functions::RestGame::of(self.game);
        // Halo 2 the same way (H2-FX-AUDIT): `sub_7D2530` (MCC
        // halo2_mcc_tool) runs an attached effect while
        // `object_get_function_value` (0xA75D90) answers its A scale active,
        // through the type's exports (`sub_A68160`: device `power` 1 at
        // rest, `body_vitality` 1 with a body; `h2::function_exports`) and
        // the object's functions.
        let halo2 = self.game == GameId::Halo2;
        let functions = if self.objects == SceneryObjects::Attached && (rest_game.is_some() || halo2) {
            let model = blam_sim::tag_files::tag_fields::object_reference(&tag, "model")
                .filter(|path| !path.is_empty())
                .and_then(|path| crate::app::export::load_referenced_tag_from_source(self.source, &path, "model", *b"hlmt").ok());
            let functions = match rest_game {
                Some(rest_game) => SceneryFunctions::read(rest_game, &tag, model.as_ref()),
                None => SceneryFunctions::read_halo2(&tag, model.as_ref()),
            };
            if !functions.may_start() {
                return Ok(LoadedScenery::default());
            }
            Some(functions)
        } else {
            if self.objects == SceneryObjects::Attached && !self.every_object && !starts_effects_at_rest(&tag, self.game) {
                return Ok(LoadedScenery::default());
            }
            None
        };
        if self.names.is_none() {
            let definitions = self.source.definitions_root().ok_or("the source names no definitions")?;
            let names = crate::core::format::TagNameIndex::load_game(definitions, self.game).map_err(|error| error.to_string())?;
            self.names = Some(Rc::new(names));
        }
        let names = self.names.clone().ok_or("no tag names")?;
        let key = format!("{path}.{group}");
        let entry = blam_tags::tag_file_backends::TagEntry {
            display_path: key.clone(),
            group_tag: u32::from_be_bytes(group_tag),
            group_name: Some(blam_tags::tag_file_backends::intern_group_name(group)),
            location: blam_tags::tag_file_backends::TagEntryLocation::LooseFile(root.join(key.replace('\\', "/"))),
            key,
        };
        let settings = blam_sim::geometry::derived_geometry::PreviewLoadSettings { game_shaders: true, kit_root: self.kit_root.clone(), ..Default::default() };
        let data = blam_sim::tag_files::object_load::load_model_preview(&tag, &entry, &names, Some(self.source), &settings)?;
        let features = &data.model.ce;
        let ce = (!features.effects.is_empty() || !features.particle_systems.is_empty() || !features.contrails.is_empty()).then(|| Arc::clone(&data.model));
        let mut systems = data.model.particles.clone();
        let mut volumes = data.model.gen3.light_volumes.clone();
        let mut beams: Vec<_> = data.model.gen3.strips.iter().filter(|strip| strip.is_beam()).cloned().collect();
        let mut tracers: Vec<_> = data.model.h4.tracers.iter().filter(|tracer| !tracer.trails()).cloned().collect();
        if let Some(functions) = &functions {
            tracers.retain(|tracer| functions.scales.iter().any(|scale| scale == tracer.scale_name()));
            // A volume or beam of an attachment that starts, as a system's.
            volumes.retain(|volume| functions.scales.iter().any(|scale| scale == volume.scale_name()));
            beams.retain(|beam| functions.scales.iter().any(|scale| scale == beam.scale_name()));
            // Only the attachments start with the object (`attachments_new`,
            // Ares `objects.cpp:10430`): the object's and model's event effects
            // (a turret's `transition effect`, damage effects) wait on their
            // events, which a level at rest never sends. A child goes with
            // the system before it that starts it.
            let mut kept = true;
            systems.retain(|system| {
                if !system.is_child() {
                    kept = functions.scales.iter().any(|scale| scale == system.scale_name());
                }
                kept
            });
        }
        // H3-RIPPLE: a ripple part of an attachment that starts, as a system's.
        let mut ripples = data.model.gen3.ripples.clone();
        if let Some(functions) = &functions {
            ripples.retain(|ripple| functions.scales.iter().any(|scale| scale == ripple.scale_name()));
        }
        // H3-SCREENFX: a screen effect of an attachment that starts, as a system's.
        let mut screens = data.model.gen3.screen_effects.clone();
        if let Some(functions) = &functions {
            screens.retain(|screen| functions.scales.iter().any(|scale| scale == screen.scale_name()));
        }
        // PROJ: the parts that fire projectiles, at the object's own markers.
        let mut projectiles = Vec::new();
        if matches!(self.game, GameId::Halo3 | GameId::Halo3Odst) {
            let reader = blam_sim::tag_files::tag_loader::TagLoader::new(self.source);
            // On the object's own markers with their nodes' binds, as its
            // other parts (`read_h3_object_features`).
            let nodes = &data.model.nodes;
            let own = |marker: &blam_sim::models::render_model_markers::RenderModelPreviewMarker| {
                blam_sim::objects::object_markers::own_marker_frame_on(marker, nodes)
            };
            projectiles = blam_sim::effects::effects::projectiles::read_projectile_parts(&reader, &tag, 0, &data.model.markers, own);
            if let Some(functions) = &functions {
                projectiles.retain(|part| functions.scales.contains(&part.scale_by));
            }
        }
        let projectiles = projectiles.into_iter().map(Arc::new).collect();
        Ok(LoadedScenery { systems, volumes, beams, tracers, ce, ground: particle_ground(&data.model), functions, ripples, screens, projectiles })
    }

    /// A projectile's [`ProjectileFeatures`], read once.
    fn projectile(&mut self, path: &str) -> Rc<ProjectileFeatures> {
        let key = path.to_ascii_lowercase();
        if let Some(known) = self.projectiles.get(&key) {
            return Rc::clone(known);
        }
        let read = match crate::app::export::load_referenced_tag_from_source(self.source, path, "projectile", *b"proj") {
            Ok(tag) => {
                let reader = blam_sim::tag_files::tag_loader::TagLoader::with_game_shaders(self.source, true);
                let own = blam_sim::objects::object_markers::own_marker_frame;
                let unscaled = |name: &str| name.is_empty();
                let mut volumes = blam_sim::effects::light_volumes::read_h3_light_volumes(&reader, &tag, 0, &[], own);
                volumes.retain(|volume| unscaled(volume.scale_name()));
                let strips = blam_sim::effects::strips::read_h3_strips(&reader, &tag, 0, &[], own);
                let contrails = strips.into_iter().filter(|strip| !strip.is_beam() && unscaled(strip.scale_name())).map(Arc::new).collect();
                // A child system goes with the system before it that starts it.
                let mut kept = true;
                let mut systems = blam_sim::effects::particles::read_particles(&reader, &tag, 0, &[], own);
                systems.retain(|system| {
                    if !system.is_child() {
                        kept = unscaled(system.scale_name());
                    }
                    kept
                });
                let systems = systems.into_iter().map(Arc::new).collect();
                let mut flares = Vec::new();
                let flare_group = u32::from_be_bytes(*b"lens");
                blam_sim::effects::effects::for_each_attached_part(&reader, &tag, |part| {
                    if part.group == flare_group && unscaled(&part.effect.scale_by) {
                        flares.push((part.path.clone(), Arc::clone(&part.times), part.event));
                    }
                });
                ProjectileFeatures { systems, volumes, contrails, flares }
            }
            Err(error) => {
                self.notes.push(format!("projectile {path}: {error}"));
                ProjectileFeatures::default()
            }
        };
        let read = Rc::new(read);
        self.projectiles.insert(key, Rc::clone(&read));
        read
    }

    /// Every created object of `level` this loader reads, with its
    /// placement, definition path and loaded definition.
    /// With `only`, just the created objects it names (`Level::objects` indices).
    fn placed<'l>(&mut self, level: &'l Level, time: f32, only: Option<&[u32]>) -> Vec<Placed<'l>> {
        let mut out = Vec::new();
        for (index, object) in level.objects.iter().enumerate() {
            if only.is_some_and(|only| !only.contains(&(index as u32))) {
                continue;
            }
            let Some(placement) = level.scenario.placements.get(object.placement as usize) else { continue };
            if !self.objects.takes(placement.kind) || !runs_at_rest(self.game, placement) {
                continue;
            }
            let Some(definition) = placement.definition.as_ref().filter(|d| !d.path.is_empty()) else { continue };
            let Some(loaded) = self.definition(&definition.path, &definition.group) else { continue };
            let values = match &loaded.functions {
                Some(functions) => match functions.values_if_started(level, index, placement, time) {
                    Some(values) => Some(values),
                    None => continue,
                },
                None => None,
            };
            out.push(Placed { index, placement, path: definition.path.as_str(), loaded, values });
        }
        out
    }

    /// The level's structure for Halo 3's, ODST's and Halo 2's colliders
    /// (FX-AUDIT, H2-FX-AUDIT: `update_particles_collider`, Halo 2's
    /// `sub_53DF20`, cast against it), shared by every set
    /// and read once a load.
    fn level_collision(&mut self, level: &Level) -> Option<Arc<blam_sim::physics::collisions::LevelCollision>> {
        // Reach's colliders meet the level as its view's heap picks them
        // (REACH-FX-AUDIT, `with_budget`).
        if !matches!(self.game, GameId::Halo3 | GameId::Halo3Odst | GameId::Halo2 | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
            return None;
        }
        Some(Arc::clone(self.collision.get_or_insert_with(|| Arc::new(level.collision.clone()))))
    }

    /// A set for every read object of `level` whose definition has gen3 or
    /// Halo 2 particle systems, each run to `time` as seen from `eye` (the
    /// eye picks each system's level of detail; `None` sees each from
    /// [`STILL_EYE_OFFSET`](crate::effects::particle_system::STILL_EYE_OFFSET) off its place,
    /// whole for unset LODs). None for Halo CE ([`Self::ce_sets`]).
    pub fn sets(&mut self, level: &Level, time: f32, eye: Option<[f32; 3]>) -> Vec<ParticleSet> {
        self.sets_where(level, time, eye, None)
    }

    fn sets_where(&mut self, level: &Level, time: f32, eye: Option<[f32; 3]>, only: Option<&[u32]>) -> Vec<ParticleSet> {
        let game = self.game;
        let mut sets = Vec::new();
        for Placed { index, placement, path, loaded, values } in self.placed(level, time, only) {
            let to_world = placement_transform_of(game, placement);
            let turn = PlacementTurn::of(&to_world);
            // PROJ: each projectile part's own effect's systems, a set per
            // slot of its flights ([`SetFlight`]), on the object's space.
            let mut made = Vec::new();
            for part in &placed_by(&loaded.projectiles, &turn, ProjectilePartAt::placed_by) {
                let projectile = self.projectile(&part.path);
                if projectile.systems.is_empty() {
                    continue;
                }
                let slots = SetFlight::slots_for(part);
                for slot in 0..slots {
                    let name = format!("{path} (object {index}) projectile {} slot {slot}", part.path);
                    let set = ParticleSet::new(name, projectile.systems.clone(), to_world).with_flight(SetFlight::new(Arc::clone(part), slot, slots));
                    made.push((set, None));
                }
            }
            if !loaded.systems.is_empty() {
                let systems = placed_by(&loaded.systems, &turn, ParticleSystem::placed_by);
                let (space, systems) = particle_space(game, to_world, systems);
                let mut set = ParticleSet::new(format!("{path} (object {index})"), systems, space);
                set.ground = loaded.ground;
                made.insert(0, (set, values));
            }
            for (number, (mut set, values)) in made.into_iter().enumerate() {
                set.object = Some(index as u32);
                set.surface = self.set_surface(level, set.transform, index);
                set.load = index as u64 ^ ((number as u64) << 32);
                if let Some(values) = values {
                    // The object's own systems are owner 0.
                    set.values.insert(0, values);
                }
                match (eye, &self.heap) {
                    // Run together by the caller.
                    (_, Some(_)) => {}
                    (Some(eye), None) => set.advance_to(time, eye),
                    (None, None) => set.advance_still(time),
                }
                sets.push(set);
            }
        }
        sets
    }

    /// The level surface a set of object `index` placed by `to_world` meets
    /// (FX-AUDIT): the structure, Halo 2's media and winds, the placed
    /// objects, Halo 3's water and Reach's and Halo 4's heap, as each game's
    /// colliders meet them; none where the game's meet no level.
    fn set_surface(&mut self, level: &Level, to_world: [f32; 12], index: usize) -> Option<Arc<dyn blam_sim::effects::particles::ParticleSurface>> {
        let collision = self.level_collision(level)?;
        let mut surface = if self.game == GameId::Halo2 {
            let mut surface = LevelSurface::halo2(collision, level.active, to_world);
            if let Some(media) = &self.h2_media {
                surface = surface.with_h2_media(Arc::clone(media));
            }
            if let Some(wind) = &self.h2_wind {
                surface = surface.with_h2_wind(Arc::clone(wind));
            }
            if let Some(objects) = &self.object_colliders {
                surface = surface.with_object_collision(Arc::clone(objects));
            }
            surface
        } else {
            let mut surface = LevelSurface::new(collision, level.active, to_world);
            // Reach's and Halo 4's colliders meet placed objects too
            // (REACH-FX-AUDIT).
            if let Some(objects) = &self.object_colliders {
                surface = surface.with_object_collision(Arc::clone(objects));
            }
            surface
        };
        if let Some(water) = &self.water {
            surface = surface.with_water(Arc::clone(water));
        }
        if let Some(heap) = &self.heap {
            surface = surface.with_budget(Arc::clone(heap), index as u64);
        }
        Some(Arc::new(surface))
    }

    /// The light volumes and beams of every read object of `level` that
    /// starts any (Halo 3, ODST: `next::games::halo3::level_volumes`), at
    /// `time`, each with its `Level::objects` index: function values for the
    /// object's own (owner 0).
    pub fn effect_parts(&mut self, level: &Level, time: f32) -> Vec<(usize, crate::gpu_particle::light_volume_gpu::LevelPart)> {
        use crate::gpu_particle::beam_gpu::LevelBeam;
        use crate::gpu_particle::contrail_gpu::LevelContrail;
        use crate::gpu_particle::light_volume_gpu::LevelFlights;
        use crate::gpu_particle::light_volume_gpu::LevelPart;
        use crate::gpu_particle::light_volume_gpu::LevelVolume;
        let game = self.game;
        let mut out = Vec::new();
        for Placed { index, placement, loaded, values, .. } in self.placed(level, time, None) {
            let to_world = placement_transform_of(game, placement);
            let values = values.map(Arc::new);
            let own = |object: u8| values.clone().filter(|_| object == 0);
            let turn = PlacementTurn::of(&to_world);
            for at in &loaded.volumes {
                let at = at.placed_by(&turn).unwrap_or_else(|| at.clone());
                let values = own(at.object);
                out.push((index, LevelPart::Volume(LevelVolume { at, to_world, values, time, flights: None })));
            }
            for strip in &placed_by(&loaded.beams, &turn, Gen3StripAt::placed_by) {
                out.push((index, LevelPart::Beam(LevelBeam { strip: Arc::clone(strip), to_world, values: own(strip.object), time, lighting: [[0.0; 4]; 10] })));
            }
            // PROJ: each projectile part's own effect's volumes and
            // contrails, drawn on its flights.
            for part in &placed_by(&loaded.projectiles, &turn, ProjectilePartAt::placed_by) {
                let projectile = self.projectile(&part.path);
                let flights = Arc::new(LevelFlights { part: Arc::clone(part), to_world });
                for at in &projectile.volumes {
                    out.push((index, LevelPart::Volume(LevelVolume { at: at.clone(), to_world, values: None, time, flights: Some(Arc::clone(&flights)) })));
                }
                for strip in &projectile.contrails {
                    let flights = Arc::clone(&flights);
                    out.push((index, LevelPart::Contrail(LevelContrail { strip: Arc::clone(strip), flights, lighting: [[0.0; 4]; 10], time })));
                }
            }
        }
        out
    }

    /// The lens flares of every read object's projectiles' own effects
    /// (PROJ): each projectile part's flare parts, riding its flights.
    pub fn projectile_flares(&mut self, level: &Level, time: f32) -> Vec<crate::render::render_lens_flares::ProjectileFlare> {
        use crate::render::render_lens_flares::ProjectileFlare;
        use crate::gpu_particle::light_volume_gpu::LevelFlights;
        let game = self.game;
        let mut out = Vec::new();
        for Placed { index, placement, loaded, .. } in self.placed(level, time, None) {
            let to_world = placement_transform_of(game, placement);
            let parts = placed_by(&loaded.projectiles, &PlacementTurn::of(&to_world), ProjectilePartAt::placed_by);
            for (number, part) in parts.iter().enumerate() {
                let projectile = self.projectile(&part.path);
                let flights = Arc::new(LevelFlights { part: Arc::clone(part), to_world });
                for (flare, times, event) in &projectile.flares {
                    out.push(ProjectileFlare { object: index as u32, part: number as u32, flare: flare.clone(), flights: Arc::clone(&flights), times: Arc::clone(times), event: *event });
                }
            }
        }
        out
    }

    /// Halo 4: the point-to-point tracers of every read object of `level`
    /// that starts any (RH-FX, `next::games::halo4::level_strips`), at
    /// `time`, each with its `Level::objects` index, its placement and the
    /// object's own function values.
    #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
    pub fn effect_tracers(&mut self, level: &Level, time: f32) -> Vec<(usize, blam_sim::effects::tracers_halo4::H4TracerAt, [f32; 12], Option<Arc<blam_sim::objects::object_functions::FunctionValues>>)> {
        let game = self.game;
        let mut out = Vec::new();
        for Placed { index, placement, loaded, values, .. } in self.placed(level, time, None) {
            let to_world = placement_transform_of(game, placement);
            let values = values.map(Arc::new);
            let turn = PlacementTurn::of(&to_world);
            for tracer in &loaded.tracers {
                let placed = tracer.placed_by(&turn).unwrap_or_else(|| tracer.clone());
                out.push((index, placed, to_world, values.clone().filter(|_| tracer.object == 0)));
            }
        }
        out
    }

    /// The water ripple parts (`rwrd`) of every read object of `level` that
    /// starts any (Halo 3, ODST: `next::games::halo3::ripples`), at `time`,
    /// each with its `Level::objects` index and its origin in the world.
    pub fn ripple_parts(&mut self, level: &Level, time: f32) -> Vec<(usize, blam_sim::effects::ripples::Gen3RippleAt, [f32; 3])> {
        let game = self.game;
        let mut out = Vec::new();
        for Placed { index, placement, loaded, .. } in self.placed(level, time, None) {
            let to_world = placement_transform_of(game, placement);
            let turn = PlacementTurn::of(&to_world);
            for ripple in &loaded.ripples {
                let ripple = ripple.placed_by(&turn).unwrap_or_else(|| ripple.clone());
                let origin = transform_point(&to_world, ripple.origin());
                out.push((index, ripple, origin));
            }
        }
        out
    }

    /// The area screen effects of every read object of `level` that starts
    /// any (Halo 3, ODST: `next::games::halo3::level_screen`, H3-SCREENFX),
    /// at `time`, each placement's in the world with its function values
    /// (owner 0).
    pub fn screen_effects(&mut self, level: &Level, time: f32) -> Vec<blam_sim::effects::screen_effect::LevelScreenPlacement> {
        use blam_sim::effects::screen_effect::LevelScreenPlacement;
        let game = self.game;
        let mut out = Vec::new();
        for Placed { placement, loaded, values, .. } in self.placed(level, time, None) {
            if loaded.screens.is_empty() {
                continue;
            }
            out.push(LevelScreenPlacement::new(&loaded.screens, &placement_transform_of(game, placement), values.map(Arc::new)));
        }
        out
    }

    /// Halo CE: a set for every read object of `level` whose definition
    /// brings effects or particle systems, each run to `time`. With
    /// `assembly` (the level's), the particles and systems its effects make
    /// are lit by the structure under them ([`ce_particle_light`]); without,
    /// grey, as in an object preview.
    pub fn ce_sets(&mut self, level: &Level, time: f32, assembly: Option<&Arc<Halo1LevelAssembly>>) -> Vec<CeScenerySet> {
        let game = self.game;
        let collision = assembly.map(|_| Arc::clone(self.collision.get_or_insert_with(|| Arc::new(level.collision.clone()))));
        let mut sets = Vec::new();
        let mut landed = Vec::new();
        for Placed { index, placement, path, loaded, .. } in self.placed(level, time, None) {
            let Some(preview) = &loaded.ce else { continue };
            let transform = placement_transform_of(game, placement);
            let mut set = CeScenerySet::new(format!("{path} (object {index})"), Arc::clone(preview), transform, loaded.ground, index as u64);
            set.object = Some(index as u32);
            if let (Some(assembly), Some(collision), Some(created)) = (assembly, &collision, level.objects.get(index)) {
                set.light = Some(ce_particle_light(Arc::clone(assembly), Arc::clone(collision), created.bsps, transform));
                set.surface = Some(Arc::new(LevelSurface::halo1(Arc::clone(collision), level.active, transform)));
                set.water = Some(ce_water(Arc::clone(assembly), Arc::clone(collision), level.active, transform));
                landed.push(sets.len());
            }
            sets.push(set);
        }
        // Every decal definition the landed sets' effects can make, read
        // once, so each set's effects make their decals inline as they run.
        if let Some(collision) = &collision
            && !landed.is_empty()
        {
            let inputs = Arc::new(self.ce_decal_inputs(landed.iter().map(|&at| &sets[at])));
            let permanent = assembly.map_or(&[][..], |assembly| assembly.decals.meshes.as_slice());
            let cache = Arc::new(blam_sim::structures::structure_runtime_decals_halo1::CeDecalCache::game(permanent));
            for &at in &landed {
                let set = &mut sets[at];
                let water = set.water.clone().expect("a landed set has its water");
                set.decal_maker = Some(ce_decal_maker(Arc::clone(collision), level.active, Arc::clone(&inputs), water, set.transform, Arc::clone(&cache)));
            }
            self.decal_inputs = Some(inputs);
            self.decal_cache = Some(cache);
        }
        for &at in &landed {
            sets[at].lit_and_landed();
        }
        for set in &mut sets {
            set.advance_to(time);
        }
        sets
    }

    /// The decal definitions `sets`' effects' `decal` parts name, and the
    /// chains they lead (`halo1_decal_inputs_add`).
    fn ce_decal_inputs<'s>(&self, sets: impl Iterator<Item = &'s CeScenerySet>) -> blam_sim::structures::structure_runtime_decals_halo1::Halo1DecalInputs {
        use blam_sim::structures::structure_runtime_decals_halo1::{Halo1DecalInputs, halo1_decal_inputs_add};
        let mut paths: Vec<String> = Vec::new();
        for set in sets {
            for def in set.defs.values() {
                for path in def.decal_definitions() {
                    if !path.is_empty() && !paths.iter().any(|p| p.eq_ignore_ascii_case(path)) {
                        paths.push(path.to_owned());
                    }
                }
            }
        }
        let mut inputs = Halo1DecalInputs::default();
        if let blam_tags::tag_file_backends::TagSource::LooseFolder { root, definitions_root, .. } = self.source {
            let provider = crate::core::source::store::loose_tags(root, self.game, definitions_root);
            halo1_decal_inputs_add(&provider, &mut inputs, paths.into_iter().map(|path| blam_sim::tag_files::TagRef { group: "decal".to_owned(), path }));
        }
        inputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::game::game_time::STILL_TIME;
    use blam_sim::math::bounds::translation;
    use blam_sim::objects::object_placement::CreationOptions;
    use blam_sim::scenario::scenario_zone_state::level_load;

    /// Halo 3 and ODST read only effect scenery; Reach, Halo 4, Halo 2 and
    /// Halo CE read scenery too (control: Halo 3 does not).
    #[test]
    fn objects_follow_the_game() {
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let objects = SceneryObjects::of_game(game);
            assert!(objects.takes(ObjectType::EffectScenery), "{game:?}");
            assert!(!objects.takes(ObjectType::Scenery), "{game:?} keeps FX's rule");
        }
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2, GameId::HaloCe] {
            let objects = SceneryObjects::of_game(game);
            assert!(objects.takes(ObjectType::Scenery) && objects.takes(ObjectType::EffectScenery), "{game:?}");
        }
    }

    /// Group names give their tags; a name that is no object group none.
    #[test]
    fn object_groups_name_their_tags() {
        assert_eq!(object_group_tag("effect_scenery"), Some(*b"efsc"));
        assert_eq!(object_group_tag("scenery"), Some(*b"scen"));
        assert_eq!(object_group_tag("device_machine"), Some(*b"mach"));
        assert_eq!(object_group_tag("effect"), None);
        assert_eq!(object_group_tag("Scenery"), None, "names are the definitions' own, lower case");
    }

    /// A strip becomes the two triangles it draws, (0, 1, 2) and (2, 1, 3),
    /// each corner keeping its uv, unit square and colour; a placement
    /// carries every corner (control: at rest they stay put, moved they
    /// all move).
    #[test]
    fn ce_quads_become_two_triangles_in_the_world() {
        let strip = [[0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0, 0.0]];
        let color = [0.25, 0.5, 0.75, 1.0];
        let at_rest = ce_world_corners(strip, color, &IDENTITY_TRANSFORM, [0.0, 0.0, 1.0]);
        let places: Vec<[f32; 3]> = at_rest.iter().map(|c| c.place).collect();
        let corner = |k: usize| [strip[k][0], strip[k][1], strip[k][2]];
        assert_eq!(places, vec![corner(0), corner(1), corner(2), corner(2), corner(1), corner(3)]);
        assert_eq!((at_rest[5].sprite, at_rest[5].billboard), ([1.0, 0.0], [1.0, 1.0]));
        assert_eq!((at_rest[1].sprite, at_rest[1].billboard), ([1.0, 1.0], [0.0, 1.0]));
        assert!(at_rest.iter().all(|c| c.color == color && c.next_sprite == c.sprite));
        let moved = ce_world_corners(strip, color, &translation([10.0, -2.0, 0.5]), [0.0, 0.0, 1.0]);
        for (a, b) in at_rest.iter().zip(&moved) {
            assert_eq!(b.place, [a.place[0] + 10.0, a.place[1] - 2.0, a.place[2] + 0.5]);
            assert_ne!(a.place, b.place, "a placement moves every corner");
        }
    }

    /// A sphere twice as far covers half as many pixels; behind the eye it
    /// counts as drawn ([`BEHIND_EYE`]); a bigger sphere covers more.
    #[test]
    fn screen_diameter_follows_distance() {
        let view = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.0, speed: 1.0 }.view([640, 480]);
        let frame = view_frame_of(&view);
        let ahead = |d: f32| std::array::from_fn::<f32, 3, _>(|k| frame.forward[k] * d);
        let near = screen_diameter(&view, ahead(10.0), frame.right, 1.0, 320.0);
        let far = screen_diameter(&view, ahead(20.0), frame.right, 1.0, 320.0);
        assert!(near > 0.0 && (near / far - 2.0).abs() < 1e-3, "{near} {far}");
        assert!(screen_diameter(&view, ahead(10.0), frame.right, 2.0, 320.0) > near * 1.9);
        assert_eq!(screen_diameter(&view, ahead(-10.0), frame.right, 1.0, 320.0), BEHIND_EYE);
    }

    /// `scenario` of `game`'s kit, loaded by the engine alone (no compose),
    /// and the kit as a tag source; `None` (skipped) without the kit.
    fn kit_level(game: GameId, scenario: &str) -> Option<(Level, TagSource)> {
        kit_level_in(game, scenario, None)
    }

    /// [`kit_level`] with BSP selection `selection`.
    fn kit_level_in(game: GameId, scenario: &str, selection: Option<blam_sim::scenario::scenario_zone_sets::BspSelection>) -> Option<(Level, TagSource)> {
        let tags = blam_sim::tag_files::test_kits::kit_tags(game);
        let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing(blam_tags::test_kits::kit_var(game).unwrap_or("a kit"), &file);
            return None;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::core::source::store::loose_tags(&tags, game, &definitions);
        let Ok(level) = level_load(&provider, scenario, selection, &CreationOptions::default()) else { panic!("the level loads") };
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, game);
        Some((level, source))
    }

    /// A camera six units behind `origin` along x, a little up, looking at it.
    fn behind(origin: [f32; 3]) -> FlyingCamera {
        FlyingCamera { position: RealPoint3d { x: origin[0] - 6.0, y: origin[1], z: origin[2] + 1.0 }, yaw: 0.0, pitch: -0.15, fov_y: 1.2, speed: 1.0 }
    }

    /// A gen3 or Halo 2 level's sets load as the object preview loads each
    /// object; a still holds one moment (the same time twice from fresh
    /// loads gives the same corners, another time others); some set stands
    /// in a cluster. The counts print.
    fn sets_run_to_one_moment(game: GameId, scenario: &str) {
        let Some((level, source)) = kit_level(game, scenario) else { return };
        let quads = |time: f32| {
            let mut loader = EffectSceneryLoader::new(&source, game);
            let mut sets = loader.sets(&level, time, None);
            let systems: usize = sets.iter().map(ParticleSet::len).sum();
            let clustered = sets.iter().filter(|set| object_cluster(&level, set.object).is_some()).count();
            let mut unplaced = Vec::new();
            let corners: Vec<Vec<[f32; 3]>> = sets
                .iter_mut()
                .flat_map(|set| {
                    let frame = view_frame_of(&behind(set.origin()).view([640, 360]));
                    let name = set.name.clone();
                    set.quads(&frame).into_iter().map(move |q| (name.clone(), q))
                })
                .map(|(name, q)| {
                    let places: Vec<[f32; 3]> = q.corners.iter().map(|c| c.place).collect();
                    let bad = places.iter().filter(|p| p.iter().any(|v| !v.is_finite())).count();
                    if bad > 0 {
                        unplaced.push(format!("{name} system {}: {bad} of {} corners", q.system, places.len()));
                    }
                    places
                })
                .collect();
            (sets.len(), systems, clustered, corners, loader.notes, unplaced)
        };
        let (count, systems, clustered, first, notes, unplaced) = quads(STILL_TIME);
        let total: usize = first.iter().map(Vec::len).sum();
        println!("{scenario}: {count} sets ({clustered} in a cluster), {systems} systems, {total} corners at {STILL_TIME} s; notes {notes:?}");
        // A non-finite corner is no place (and no moment equals itself).
        assert!(unplaced.is_empty(), "non-finite corners: {unplaced:?}");
        assert!(count > 0, "{scenario} places objects whose attached effects have particle systems");
        assert!(total > 0, "something is in flight at the still's moment");
        assert!(clustered > 0, "the collision puts some set's object in a cluster");
        let (_, _, _, again, _, _) = quads(STILL_TIME);
        assert_eq!(first, again, "the same moment twice is the same particles");
        let (_, _, _, later, _, _) = quads(STILL_TIME + 0.5);
        assert_ne!(first, later, "another moment is other particles");
    }

    /// The names of the sets `objects` reads in `level`, and which are
    /// vehicles' (`Level::objects` index in the name).
    fn set_names(level: &Level, source: &TagSource, game: GameId, objects: SceneryObjects) -> (Vec<String>, usize) {
        let mut loader = EffectSceneryLoader::new(source, game).with_objects(objects);
        let names: Vec<String> = loader.sets(level, STILL_TIME, None).into_iter().map(|set| set.name).collect();
        let vehicles = level
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| level.scenario.placements.get(o.placement as usize).is_some_and(|p| p.kind == ObjectType::Vehicle))
            .filter(|(i, _)| names.iter().any(|n| n.ends_with(&format!("(object {i})"))))
            .count();
        (names, vehicles)
    }

    /// Halo 4: `attachments_new` runs for every created object (X360
    /// 0x84A4DC88), so ca_blood_crash's grav-lift crate starts its unscaled
    /// grav-lift effect (the map has no effect scenery: FX's old rule
    /// started nothing, the control); no parked vehicle starts one (the
    /// ghosts' antigrav lifts wait on `driver_seat_power`, the banshee's
    /// trails on its engine). The outside cannons make no set: their
    /// unscaled `ff_grav_lift` effect is a light volume alone, and sits on
    /// `fx_gravlift`, a marker their render model lacks (Halo 4's lookup
    /// then gives no marker, `internal_object_get_markers_by_string_id`).
    #[test]
    fn halo4_every_objects_attachments_start_by_their_scale() {
        let Some((level, source)) = kit_level(GameId::Halo4, "levels\\multi\\ca_blood_crash\\ca_blood_crash") else { return };
        assert_eq!(SceneryObjects::of_game(GameId::Halo4), SceneryObjects::Attached);
        let (names, vehicles) = set_names(&level, &source, GameId::Halo4, SceneryObjects::of_game(GameId::Halo4));
        println!("ca_blood_crash: {} sets {names:?}, {vehicles} vehicle sets", names.len());
        assert!(!names.iter().any(|n| n.contains("outsidecannon")), "the outside cannons attach no particles at a marker they have");
        assert!(names.iter().any(|n| n.contains("ca_crash_gravlift")), "the grav-lift crate's effect starts");
        assert_eq!(vehicles, 0, "a parked vehicle's effects all wait on a scale that is off");
        let (fx, _) = set_names(&level, &source, GameId::Halo4, SceneryObjects::EffectScenery);
        assert!(fx.is_empty(), "control: the effect-scenery rule starts nothing here: {fx:?}");
    }

    /// Reach 35_island: the Covenant heat vents' unscaled grav-lift effect
    /// starts on every vent crate (the control), but no parked vehicle's:
    /// every effect with particles they attach waits on a scale off at rest
    /// (the ghosts' antigrav lifts on `driver_seat_power`, the banshees'
    /// trails and boosts, the Falcons' thrusters). The mounted plasma
    /// turrets start their unscaled tripod effect, a light volume alone;
    /// their model's `transition effect` particles wait on the event.
    #[test]
    fn reach_parked_vehicles_start_no_effects() {
        let Some((level, source)) = kit_level(GameId::HaloReach, "levels\\multi\\35_island\\35_island") else { return };
        let (names, vehicles) = set_names(&level, &source, GameId::HaloReach, SceneryObjects::of_game(GameId::HaloReach));
        let vents = names.iter().filter(|n| n.contains("covy_heat_vent")).count();
        println!("35_island: {} sets, {vents} heat vent sets, {vehicles} vehicle sets", names.len());
        assert!(vents > 1, "the heat vents' unscaled effects start: {names:?}");
        assert_eq!(vehicles, 0, "no parked vehicle starts an effect: {names:?}");
    }

    /// Reach: forge_halo's effect scenery and attaching scenery.
    #[test]
    fn reach_effect_scenery_runs_to_one_moment() {
        sets_run_to_one_moment(GameId::HaloReach, "levels\\multi\\forge_halo\\forge_halo");
    }

    /// Halo 2: elongation's fire, steam and spark scenery
    /// (`effects\scenery\...` scenery, each attaching its effect).
    #[test]
    fn halo2_effect_scenery_runs_to_one_moment() {
        sets_run_to_one_moment(GameId::Halo2, "scenarios\\multi\\elongation\\elongation");
    }

    /// The first of Halo CE's a10 and b40 whose objects bring effects or
    /// particle systems (steam jets, flames, sparks), loaded: its sets and
    /// level. `None` without the kit.
    fn ce_level_with_sets(time: f32) -> Option<(Level, TagSource, Vec<CeScenerySet>, Vec<String>)> {
        let mut last = None;
        for scenario in ["levels\\a10\\a10", "levels\\b40\\b40"] {
            let (level, source) = kit_level(GameId::HaloCe, scenario)?;
            let mut loader = EffectSceneryLoader::new(&source, GameId::HaloCe);
            let sets = loader.ce_sets(&level, time, None);
            println!("{scenario}: {} Halo CE effect scenery sets; notes {:?}", sets.len(), loader.notes);
            let found = !sets.is_empty();
            let notes = loader.notes;
            last = Some((level, source, sets, notes));
            if found {
                break;
            }
        }
        last
    }

    /// CE-FX-AUDIT, with `BLAM_TEST_HCEEK`: a30's waterfall spray
    /// (`spray_emitter_medium`, `jetspray_medium.effect`, `waterspray.particle`:
    /// its second map `zmap_noisy_large` anchored `zsprite`), seen from the
    /// user's camera, draws every sprite as a zsprite with its second map
    /// and a radius of the particle's (3 to 3.5, the radius scale unset);
    /// the view's fog takes alpha off a sprite far off (control: none at
    /// the eye). `light_particle` on a30's structure lights a point just
    /// above the ground there (control: a point far above every BSP stays
    /// grey).
    #[test]
    fn ce_a30_spray_is_a_lit_fogged_zsprite() {
        use crate::render::views::render_player_view_halo1::CeLevelView;
        use blam_sim::scenario::scenario_level_assembly_halo1::halo1_level_assembly;
        let Some((level, source)) = kit_level(GameId::HaloCe, "levels\\a30\\a30") else { return };
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::HaloCe);
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::core::source::store::loose_tags(&tags, GameId::HaloCe, &definitions);
        let assembly = Arc::new(halo1_level_assembly(&level, &provider));
        let mut loader = EffectSceneryLoader::new(&source, GameId::HaloCe);
        let mut sets = loader.ce_sets(&level, STILL_TIME, Some(&assembly));
        let spray = sets.iter().position(|set| set.name.contains("spray_emitter_medium")).expect("a30 places the waterfall spray");
        let view = FlyingCamera { position: RealPoint3d { x: 56.41, y: -58.18, z: 63.96 }, yaw: 1.75, pitch: -0.3, fov_y: 1.2, speed: 1.0 }.view([1280, 800]);
        let quads = sets[spray].quads(&view);
        println!("a30 spray: {} sprites", quads.len());
        assert!(!quads.is_empty(), "the spray is in flight at the still");
        for quad in &quads {
            assert_eq!(quad.key.mode, 3, "anchored zsprite");
            assert_ne!(quad.key.second, 0, "with its second map");
            let radius = quad.sprite.secondary.as_ref().map_or(0.0, |draw| draw.radius);
            assert!((2.9..=3.6).contains(&radius), "the zsprite radius is the particles' ({radius})");
        }
        // Fog.
        let level_view = CeLevelView::new(Arc::clone(&assembly));
        level_view.update(&level, &view);
        let fog = level_view.fog(&view).vertex_constants();
        let far: [f32; 3] = std::array::from_fn(|k| view.position[k] + view.forward[k] * 600.0);
        let at = |place: [f32; 3]| {
            let mut sprite = quads[0].sprite.clone();
            sprite.corners = [[place[0], place[1], place[2], 0.0, 0.0]; 4];
            sprite.colors = [[1.0; 4]; 4];
            fog_sprite(&mut sprite, &fog);
            sprite.colors[0][3]
        };
        let (near, away) = (at(view.position), at(far));
        println!("a30 fog: alpha {near} at the eye, {away} 600 units on");
        assert_eq!(near, 1.0, "control: no fog at the eye");
        assert!(away < 0.9, "fog takes alpha off a far sprite ({away})");
        // Light.
        let created = level.objects.get(sets[spray].object.expect("an object") as usize).expect("created");
        let light = ce_particle_light(Arc::clone(&assembly), Arc::new(level.collision.clone()), created.bsps, IDENTITY_TRANSFORM);
        let origin = sets[spray].origin();
        let (lit, diffuse) = (light.0)([origin[0], origin[1], origin[2] + 1.0]);
        let (high, high_diffuse) = (light.0)([origin[0], origin[1], origin[2] + 5000.0]);
        println!("a30 light_particle over the pool: light {lit:?} diffuse {diffuse:?}; far above {high:?} {high_diffuse:?}");
        assert_eq!((high, high_diffuse), ([0.5; 3], [0.5; 3]), "control: nothing under it is grey");
        assert_ne!(lit, [0.5; 3], "the structure lights a point over it");
        // The structure its point physics meets: front faces, from above.
        use blam_sim::effects::particles::ParticleSurface as _;
        let surface = LevelSurface::halo1(Arc::new(level.collision.clone()), level.active, IDENTITY_TRANSFORM);
        let above = [origin[0], origin[1], origin[2] + 1.0];
        let down = surface.first_hit(above, [0.0, 0.0, -20.0]).expect("the pool's floor is under the spray");
        println!("a30 spray floor at {:?}, normal {:?}", down.point, down.normal);
        assert!(down.normal[2] > 0.5 && down.point[2] < above[2], "a floor facing up");
        let from_below = [down.point[0], down.point[1], down.point[2] - 0.5];
        assert!(surface.first_hit(from_below, [0.0, 0.0, 1.0]).is_none(), "control: the floor's back face is not met");
        sets.clear();
    }

    /// CE-FX-AUDIT, with `BLAM_TEST_HCEEK`: x10's space battle devices (no
    /// primary scale; their effect has `light` parts) are placed `not
    /// automatically`, so a level at rest has none: once its script makes
    /// one, its effect holds lights that join the level's dynamic lights,
    /// dynamic, at the effect's value for their age. Built here at one
    /// placement as the script would. Control: a30, whose effects have no
    /// light parts, gives none at rest.
    #[test]
    fn ce_x10_space_battle_lights_join_the_dynamic_lights() {
        use blam_sim::objects::lights_halo1::dynamic_light::CeLightLooks;
        let Some((level, source)) = kit_level(GameId::HaloCe, "levels\\a10\\x10") else { return };
        let reader = blam_sim::tag_files::tag_loader::TagLoader::new(&source);
        let mut loader = EffectSceneryLoader::new(&source, GameId::HaloCe);
        let placement = level
            .scenario
            .placements
            .iter()
            .find(|p| p.definition.as_ref().is_some_and(|d| d.path.ends_with("space_battle")))
            .expect("x10 places the space battle");
        assert!(!runs_at_rest(GameId::HaloCe, placement), "its script makes it");
        let definition = placement.definition.as_ref().expect("a definition");
        let loaded = loader.definition(&definition.path, &definition.group).expect("the device loads");
        let preview = loaded.ce.as_ref().expect("its effects are read");
        let mut set = CeScenerySet::new("space battle".to_owned(), Arc::clone(preview), placement_transform_of(GameId::HaloCe, placement), loaded.ground, 1);
        let mut found = Vec::new();
        for step in 0..40 {
            set.advance_to(STILL_TIME + step as f32 * 0.25);
            found = ce_effect_lights(std::slice::from_ref(&set), &reader, &mut CeLightLooks::default()).lights;
            if found.iter().any(|light| light.present()) {
                break;
            }
        }
        println!("x10 space battle: {} effect lights", found.len());
        assert!(!found.is_empty(), "the space battle's effect holds lights");
        assert!(found.iter().any(|light| light.present()), "a light is there at some step");
        // A place has a light per light it holds at once (newest first):
        // slot `rank` lights exactly while the place holds more than `rank`
        // lights. Control: a rank past what the place holds is dark.
        let made = ce_effect_lights(std::slice::from_ref(&set), &reader, &mut CeLightLooks::default());
        let mut ranks: HashMap<String, usize> = HashMap::new();
        for slot in &made.slots {
            let held = set.effects.light_values_at(&set.preview.ce.effects, &slot.place).len();
            assert_eq!(slot.live.get().is_some(), held > slot.rank, "rank {} of a place holding {held}", slot.rank);
            let entry = ranks.entry(format!("{:?}", slot.place.position)).or_default();
            *entry = (*entry).max(slot.rank + 1);
        }
        println!("x10 space battle: {} places, {} slots, most at one place {}", ranks.len(), made.slots.len(), ranks.values().max().copied().unwrap_or(0));
        for light in &found {
            assert!(light.definition.dynamic, "an effect's light is dynamic");
            let live = light.live.as_ref().expect("an effect's light is live");
            if let Some(value) = live.get() {
                assert!((0.0..=1.0).contains(&value), "{value}");
                assert_eq!(light.value(0.0), value);
            }
        }
        let Some((a30, a30_source)) = kit_level(GameId::HaloCe, "levels\\a30\\a30") else { return };
        let mut sets = EffectSceneryLoader::new(&a30_source, GameId::HaloCe).ce_sets(&a30, STILL_TIME, None);
        for set in &mut sets {
            set.advance_to(STILL_TIME + 1.0);
        }
        let a30_reader = blam_sim::tag_files::tag_loader::TagLoader::new(&a30_source);
        assert!(ce_effect_lights(&sets, &a30_reader, &mut CeLightLooks::default()).lights.is_empty(), "control: a30's effects make no lights");
    }

    /// F16 issue 15, with `BLAM_TEST_H3EK`: salvation's guardian hologram
    /// (`altar_holo`, placed at scale 2) runs its trails in an unscaled space
    /// ([`particle_space`]): unit axes, each location still at twice its
    /// marker's offset (the `fx` markers sit 0.195 above the origin, so 0.39
    /// above the placement's 5.058). Control: a scale-1 object's set keeps
    /// its placement's matrix and its systems' places as they were.
    #[test]
    fn kit_halo3_scaled_placement_keeps_its_particles_unscaled() {
        let Some((level, source)) = kit_level(GameId::Halo3, "levels\\multi\\salvation\\salvation") else { return };
        // The level's loader takes every attaching object (`HALO3_EFFECT_OBJECTS`), not only effect scenery.
        let sets = EffectSceneryLoader::new(&source, GameId::Halo3).with_objects(SceneryObjects::Attached).sets(&level, STILL_TIME, None);
        let axis_length = |set: &ParticleSet, k: usize| blam_sim::math::bounds::length([set.transform[3 * k], set.transform[3 * k + 1], set.transform[3 * k + 2]]);
        let holo = sets.iter().find(|set| set.name.contains("altar_holo")).expect("salvation's guardian hologram has trails");
        for k in 0..3 {
            assert!((axis_length(holo, k) - 1.0).abs() < 1e-4, "the scale-2 altar's particles run unscaled (axis {k}: {})", axis_length(holo, k));
        }
        for system in holo.systems() {
            let at = transform_point(&holo.transform, system.position);
            assert!((at[2] - (5.058_373 + 2.0 * 0.195_3)).abs() < 2e-3, "the location keeps the object's scale in its place: {at:?}");
        }
        let plain = sets.iter().find(|set| !set.name.contains("altar_holo") && (axis_length(set, 0) - 1.0).abs() < 1e-4).expect("control: a scale-1 object has a set");
        let object = &level.objects[plain.object.expect("an object's set") as usize];
        let placement = &level.scenario.placements[object.placement as usize];
        assert_eq!(plain.transform, placement_transform_of(GameId::Halo3, placement), "control: a scale-1 placement's matrix is kept");
        let scaled = &level.scenario.placements[level.objects[holo.object.expect("an object's set") as usize].placement as usize];
        assert!((max_axis_scale(&placement_transform_of(GameId::Halo3, scaled)) - 2.0).abs() < 1e-4, "the altar is placed at scale 2");
    }

    /// FX-AUDIT `tint from diffuse texture`, with `BLAM_TEST_H3EK`: guardian's
    /// object lighting keeps its sample's diffuse as the game's does (Ares
    /// `object_lights.cpp`, `geometry_sampling.cpp`): 0 for every stored or
    /// air probe and the default sample, 1 for the default sky probe, and
    /// for a ray the hit's albedo, which some object has (not all 0).
    /// Control: the probe-lit objects, whose light is real, still read 0.
    #[test]
    fn kit_halo3_object_lighting_keeps_the_sample_diffuse() {
        use blam_sim::render::render_objects_static_lighting::LightingSource;
        let Some((level, _)) = kit_level(GameId::Halo3, "levels\\multi\\guardian\\guardian") else { return };
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::core::source::store::loose_tags(&tags, GameId::Halo3, &definitions);
        let assembly = blam_sim::scenario::scenario_level_assembly::halo3_level_assembly(&level, &provider);
        let mut by_source: HashMap<String, (usize, usize)> = HashMap::new();
        for light in &assembly.object_lights {
            let entry = by_source.entry(format!("{:?}", light.source)).or_default();
            entry.0 += 1;
            entry.1 += usize::from(light.diffuse != [0.0; 3]);
            match light.source {
                LightingSource::AirProbes | LightingSource::NamedAirProbe | LightingSource::SceneryProbe | LightingSource::MachineProbe | LightingSource::Default => {
                    assert_eq!(light.diffuse, [0.0; 3], "a probe or the default sample has no diffuse ({:?})", light.source);
                }
                LightingSource::Sky => assert!(light.diffuse == [0.0; 3] || light.diffuse == [1.0; 3], "the sky's: 0 or 1"),
                LightingSource::Ray => assert!(light.diffuse.iter().all(|c| (0.0..=1.0).contains(c)), "an albedo"),
                LightingSource::Parent => {}
            }
        }
        println!("guardian object lighting, by source (objects, with a diffuse): {by_source:?}");
        let rays = by_source.get("Ray").copied().unwrap_or_default();
        assert!(rays.1 > 0, "some ray-lit object reads its hit's albedo");
        let probes: usize = ["SceneryProbe", "MachineProbe", "AirProbes", "NamedAirProbe"].iter().filter_map(|k| by_source.get(*k)).map(|v| v.0).sum();
        assert!(probes > 0, "control: guardian has probe-lit objects, all 0");
    }

    /// CE-FX-AUDIT, with `BLAM_TEST_HCEEK`: the glowing drip emitters (c10,
    /// c20, d20, d40) drop `glowingdrip bits`, whose collision effect's
    /// `decal` part asks for a decal straight down where a drip hits the
    /// structure; the sets make them as they run (their decal maker), and
    /// the live decals stand on the level clock: `glowingdrip.decal` (layer
    /// primary, add), more as the clock runs on. A request's radius is the
    /// definition's times its modifier (`decal_new_from_collision`'s `a4`):
    /// twice the modifier, twice the radius (control: modifier 1). And a
    /// decal draws from the effects' random: from the same seed, the same
    /// decal, leaving the seed where the game's would be (control: another
    /// seed, another decal).
    #[test]
    fn ce_glowing_drips_leave_decals() {
        use blam_sim::scenario::scenario_level_assembly_halo1::halo1_level_assembly;
        use blam_sim::structures::structure_runtime_decals_halo1::{Halo1DecalInputs, halo1_decal_inputs_add, halo1_decal_new_from_effect};
        let definitions = blam_tags::test_kits::definitions_root();
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::HaloCe);
        // The drips hang in interiors, which the initial BSP may not be:
        // each BSP alone, until one's drips meet its structure.
        let selections = (0..8u16).map(|bsp| Some(blam_sim::scenario::scenario_zone_sets::BspSelection::SingleBsp(bsp as _)));
        for (scenario, selection) in ["levels\\c10\\c10", "levels\\d20\\d20", "levels\\c20\\c20", "levels\\d40\\d40"].into_iter().flat_map(|scenario| selections.clone().map(move |selection| (scenario, selection))) {
            let tags_file = blam_sim::tag_files::test_kits::kit_tags(GameId::HaloCe).join(format!("{}.scenario", scenario.replace('\\', "/")));
            if !tags_file.exists() {
                return;
            }
            let Some((level, source)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kit_level_in(GameId::HaloCe, scenario, selection))).ok().flatten() else { continue };
            let provider = crate::core::source::store::loose_tags(&tags, GameId::HaloCe, &definitions);
            let assembly = Arc::new(halo1_level_assembly(&level, &provider));
            let mut loader = EffectSceneryLoader::new(&source, GameId::HaloCe);
            let mut sets = loader.ce_sets(&level, STILL_TIME, Some(&assembly));
            sets.retain(|set| set.name.contains("glowingdrip"));
            if sets.is_empty() {
                continue;
            }
            let keys = blam_sim::structures::structure_runtime_decals_halo1::live_decal_keys(loader.decal_inputs.as_deref().expect("the sets' decal definitions"));
            let cache = loader.decal_cache.clone().expect("the sets' decal cache");
            let live = blam_sim::structures::structure_runtime_decals_halo1::CeLiveDecals::new(keys.clone(), Vec::new(), Arc::clone(&cache));
            live.advance(&sets);
            let at_still = live.counts().0;
            for set in &mut sets {
                set.advance_to(STILL_TIME + 8.0);
            }
            live.advance(&sets);
            let requests: usize = sets.iter().map(|set| set.effects.decal_requests().len()).sum();
            if requests == 0 {
                println!("{scenario} {selection:?}: {} drip sets, no requests (no structure under them here)", sets.len());
                continue;
            }
            let (standing, gone, unkeyed) = live.counts();
            // Per cluster: with the cells the decals stand in, every decal
            // goes to its cluster's batch and none to a key's batch of no
            // cluster; control: with none known, all go to those.
            let clustered = blam_sim::structures::structure_runtime_decals_halo1::CeLiveDecals::new(keys, CeLiveDecals::cells_of(&sets), Arc::clone(&cache));
            clustered.advance(&sets);
            let bytes = |live: &CeLiveDecals, with_cell: bool| -> usize { live.keys().into_iter().filter(|((_, cell), _)| cell.is_some() == with_cell).map(|(_, at)| live.records(at).bytes.len()).sum() };
            assert!(bytes(&clustered, true) > 0 && bytes(&clustered, false) == 0, "each decal in its cluster's batch");
            assert!(bytes(&live, true) == 0 && bytes(&live, false) > 0, "control: no cells known, the keys' batches take them");
            println!("{scenario}: {} drip sets, {requests} decal requests; standing {at_still} at the still, {standing} 8 s on ({gone} gone, {unkeyed} unkeyed)", sets.len());
            assert!(standing > 0, "the drips' decals stand on the clock");
            assert!(standing > at_still, "more as the clock runs on");
            assert_eq!(unkeyed, 0, "every decal has its batch");
            let made: Vec<&blam_sim::structures::structure_runtime_decals_halo1::Halo1DecalMesh> = sets.iter().flat_map(|set| set.effects.decal_requests().iter().filter_map(|r| r.made.as_deref())).flatten().collect();
            assert!(made.iter().all(|mesh| mesh.definition.path.ends_with("glowingdrip") && mesh.blend_function == 3 && !mesh.indices.is_empty()));
            // Control: a request whose own ray made a decal, pointed up.
            let mut inputs = Halo1DecalInputs::default();
            let reference = |path: &str| blam_sim::tag_files::TagRef { group: "decal".to_owned(), path: path.to_owned() };
            let all: Vec<_> = sets.iter().flat_map(|set| set.effects.decal_requests().iter().map(move |request| (set, request.clone()))).collect();
            halo1_decal_inputs_add(&provider, &mut inputs, all.iter().map(|(_, request)| reference(&request.definition)));
            let found = all.iter().find_map(|(set, request)| {
                let start = transform_point(&set.transform, request.start);
                let vector = transform_vector(&set.transform, request.vector);
                let collision = level.collision.leaf_at(level.active, RealPoint3d { x: start[0], y: start[1], z: start[2] }).and_then(|(bsp, _)| level.collision.bsp(bsp))?;
                let make = |modifier: f32, seed: u32| {
                    let mut seed = seed;
                    let meshes = halo1_decal_new_from_effect(collision, &inputs, &reference(&request.definition), start, vector, modifier, &mut seed, &mut blam_sim::structures::structure_runtime_decals_halo1::UnlimitedDecalCache).ok()?;
                    Some((meshes.first()?.clone(), seed))
                };
                let (one, left) = make(1.0, 12345)?;
                let (two, _) = make(2.0, 12345)?;
                let (again, left_again) = make(1.0, 12345)?;
                let (other, _) = make(1.0, 54321)?;
                Some((one, two, again, other, left, left_again))
            });
            let (one, two, again, other, left, left_again) = found.expect("some request's own ray meets the structure");
            println!("radius at modifier 1: {}, at 2: {}", one.radius, two.radius);
            assert!((two.radius - 2.0 * one.radius).abs() < 1e-6 && one.radius > 0.0, "the radius modifier scales the definition's radius");
            assert!(left != 12345 && left == left_again, "the decal draws from the seed it is given and leaves it where it ends");
            assert_eq!((one.color, one.lifetime, one.vertices.len()), (again.color, again.lifetime, again.vertices.len()), "the same seed, the same decal");
            assert!(one.color != other.color || one.lifetime != other.lifetime || one.vertices.iter().zip(&other.vertices).any(|(a, b)| a.position != b.position), "control: another seed, another decal");
            return;
        }
        panic!("no kit level places a glowing drip emitter at load");
    }

    /// CE-FX-AUDIT, with `BLAM_TEST_HCEEK`: contrails on a level's objects.
    /// The banshee's wingtip contrails, unscaled (as an object at rest with
    /// no primary scale runs them), let points go from its `wingtip`
    /// markers and the set draws their ribbons (`render_contrail`). Control:
    /// as the tag has them, scaled by `C out` (off at rest), none. And the
    /// game's rule for a missing marker: b40_cinema's holo halo ring names
    /// `bracket contrail` markers its model lacks, and
    /// `object_get_markers_by_string` (MCC tag_test 0x8035A0) finds none for
    /// a name it does not hold, so `contrail_add_points` (0x51E3E0) adds no
    /// point: no BSP of b40_cinema makes a set of the ring.
    #[test]
    fn ce_level_contrails_draw_where_their_markers_are() {
        let Some((_, source)) = kit_level(GameId::HaloCe, "levels\\a10\\a10") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::HaloCe);
        loader.every_object = true;
        let banshee = loader.definition("vehicles\\banshee\\banshee", "vehicle").expect("the banshee loads");
        let preview = banshee.ce.as_ref().expect("the banshee's contrails are read");
        assert!(!preview.ce.contrails.is_empty(), "wingtip contrails");
        let ribbons = |contrails: Vec<blam_sim::effects::contrails_halo1::CeContrailAt>| -> usize {
            let mut changed = (**preview).clone();
            changed.ce.contrails = contrails;
            let mut set = CeScenerySet::new("banshee".to_owned(), Arc::new(changed), IDENTITY_TRANSFORM, banshee.ground, 1);
            set.advance_to(STILL_TIME + 2.0);
            let view = view_frame_of(&behind(set.origin()).view([640, 360]));
            let drawn = set.quads(&behind(set.origin()).view([640, 360])).len();
            let local = local_frame(&set.transform, &view);
            let own = set.contrails.quads(&set.preview.ce.contrails, |_object: u8| [[1.0; 3]; 4], &local).len();
            assert!(drawn >= own, "the set draws its contrails");
            own
        };
        let on = ribbons(preview.ce.contrails.iter().cloned().map(|c| c.without_primary()).collect());
        let at_rest = ribbons(preview.ce.contrails.clone());
        println!("banshee wingtips: {on} ribbon quads unscaled, {at_rest} as tagged");
        assert!(on > 0, "unscaled, the wingtips trail");
        assert_eq!(at_rest, 0, "control: scaled by C out, off at rest");
        // The ring: no BSP of b40_cinema makes it a set.
        if blam_sim::tag_files::test_kits::kit_tags(GameId::HaloCe).join("levels/b40/b40_cinema.scenario").exists() {
            for bsp in 0..11u8 {
                let selection = Some(blam_sim::scenario::scenario_zone_sets::BspSelection::SingleBsp(bsp));
                let Some((level, source)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kit_level_in(GameId::HaloCe, "levels\\b40\\b40_cinema", selection))).ok().flatten() else { continue };
                let sets = EffectSceneryLoader::new(&source, GameId::HaloCe).ce_sets(&level, STILL_TIME, None);
                assert!(!sets.iter().any(|set| set.name.contains("holo halo ring")), "BSP {bsp}: the ring's contrails find no markers");
            }
        }
    }

    /// CE-FX-AUDIT, with `BLAM_TEST_HCEEK`: a set's water takes the effect's
    /// own location. An object standing in b30's water: `located` (the
    /// object's cluster) says a point is under water where its plane says
    /// so, whatever cluster the point is in; `current` for a point in no
    /// cluster takes the object's cluster (the tracked location's last),
    /// as `ce_in_current` there says. Control: `underwater` (the point's own
    /// cluster) says a point in no cluster is dry.
    #[test]
    fn ce_water_asks_with_the_effects_own_location() {
        use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1ClusterFog, halo1_level_assembly};
        let Some((level, _)) = kit_level(GameId::HaloCe, "levels\\b30\\b30") else { return };
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::HaloCe);
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::core::source::store::loose_tags(&tags, GameId::HaloCe, &definitions);
        let assembly = Arc::new(halo1_level_assembly(&level, &provider));
        let collision = Arc::new(level.collision.clone());
        let mut found = None;
        'search: for bsp in &assembly.bsps {
            for (index, cluster) in bsp.clusters.iter().enumerate() {
                let Halo1ClusterFog::Plane(plane) = cluster.fog else { continue };
                let Some(fog_plane) = bsp.fog_planes.get(usize::from(plane)) else { continue };
                let Some(region) = fog_plane.front_region else { continue };
                if !ce_region_fog(&assembly, bsp, region).is_some_and(|fog| fog.is_water) {
                    continue;
                }
                let reference = ClusterReference { bsp: bsp.index, cluster: index as u16 };
                let [a, b, c, d] = fog_plane.plane;
                for depth in [1.0f32, 2.0, 5.0, 10.0, 20.0] {
                    let point: [f32; 3] = std::array::from_fn(|k| [a, b, c][k] * (d - depth));
                    let here = level.collision.cluster_at(level.active, RealPoint3d { x: point[0], y: point[1], z: point[2] });
                    if here == Some(reference) && ce_underwater(&assembly, reference, point) {
                        found = Some((reference, point));
                        break 'search;
                    }
                }
            }
        }
        let Some((reference, point)) = found else {
            println!("b30: no water cluster holds its own plane's point; nothing to test");
            return;
        };
        let mut to_world = IDENTITY_TRANSFORM;
        to_world[9..12].copy_from_slice(&point);
        let water = ce_water(Arc::clone(&assembly), Arc::clone(&collision), level.active, to_world);
        assert!((water.located)([0.0; 3]), "the object stands under the water");
        let far = [0.0, 0.0, -1.0e5];
        assert!(level.collision.cluster_at(level.active, RealPoint3d { x: point[0], y: point[1], z: point[2] - 1.0e5 }).is_none(), "far below the level is in no cluster");
        let world_far = [point[0], point[1], point[2] - 1.0e5];
        assert_eq!((water.current)(far), ce_in_current(&assembly, reference, world_far), "a point in no cluster takes the object's");
        assert_eq!((water.located)(far), ce_underwater(&assembly, reference, world_far), "located asks with the object's cluster");
        assert!((water.located)(far), "below the plane, so under water");
        assert!(!(water.underwater)(far), "control: by its own cluster (none), a point in no cluster is dry");
    }

    /// CE-FX-AUDIT, with `BLAM_TEST_HCEEK`: b30's water. Some cluster cut by
    /// a fog plane whose region's fog is water holds a point under the
    /// water (`scenario_location_underwater`); the same point lifted 100
    /// units in the same cluster is above the plane (control). Prints what
    /// `scenario_get_current` says there (a region with a weather palette
    /// entry).
    #[test]
    fn ce_b30_water_is_below_its_fog_plane() {
        use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1ClusterFog, halo1_level_assembly};
        let Some((level, _)) = kit_level(GameId::HaloCe, "levels\\b30\\b30") else { return };
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::HaloCe);
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::core::source::store::loose_tags(&tags, GameId::HaloCe, &definitions);
        let assembly = halo1_level_assembly(&level, &provider);
        let mut checked = 0;
        for bsp in &assembly.bsps {
            for (index, cluster) in bsp.clusters.iter().enumerate() {
                let Halo1ClusterFog::Plane(plane) = cluster.fog else { continue };
                let Some(fog_plane) = bsp.fog_planes.get(usize::from(plane)) else { continue };
                let Some(region) = fog_plane.front_region else { continue };
                if !ce_region_fog(&assembly, bsp, region).is_some_and(|fog| fog.is_water) {
                    continue;
                }
                let reference = ClusterReference { bsp: bsp.index, cluster: index as u16 };
                let [a, b, c, d] = fog_plane.plane;
                // A point on the plane's normal through the origin, 10 units behind it.
                let behind: [f32; 3] = std::array::from_fn(|k| [a, b, c][k] * (d - 10.0));
                let wet = ce_underwater(&assembly, reference, behind);
                let lifted: [f32; 3] = std::array::from_fn(|k| behind[k] + [a, b, c][k] * 100.0);
                let dry = ce_underwater(&assembly, reference, lifted);
                println!("b30 cluster {index}: under water {wet}, lifted {dry}, current {}", ce_in_current(&assembly, reference, behind));
                assert!(wet, "behind the water plane is under water");
                assert!(!dry, "control: in front of it is not");
                checked += 1;
            }
        }
        assert!(checked > 0, "b30 has clusters cut by a water plane");
    }

    /// Halo CE: a level's objects' effects and particle systems run to one
    /// moment (two fresh loads give the same sprites from the same views);
    /// a load run on half a second before it draws gives others. A fresh load starts
    /// its pre-roll `PRE_ROLL` short of the time from fixed seeds
    /// (`CeParticleField::advance`), so its picture does not depend on the
    /// time it is loaded at: time is seen by running on, as a frame does.
    /// Gen3 sets are none there.
    #[test]
    fn ce_effect_scenery_runs_to_one_moment() {
        let places = |sets: &mut [CeScenerySet]| -> Vec<Vec<[f32; 3]>> {
            sets.iter_mut().map(|set| set.quads(&behind(set.origin()).view([640, 360])).iter().flat_map(|q| q.corners.iter().map(|c| c.place)).collect()).collect()
        };
        let Some((level, source, mut sets, _)) = ce_level_with_sets(STILL_TIME) else { return };
        let gen3 = EffectSceneryLoader::new(&source, GameId::HaloCe).sets(&level, STILL_TIME, None).len();
        let first = places(&mut sets);
        let count = sets.len();
        let total: usize = first.iter().map(Vec::len).sum();
        println!("Halo CE: {count} sets, {total} corners at {STILL_TIME} s");
        assert!(count > 0, "a10 or b40 places objects that attach effects or particle systems");
        assert!(total > 0, "something is in flight at the still's moment");
        assert_eq!(gen3, 0, "Halo CE's systems are its own, not gen3 sets");
        let (_, _, mut fresh, _) = ce_level_with_sets(STILL_TIME).expect("the kit is there");
        assert_eq!(first, places(&mut fresh), "the same moment twice is the same sprites");
        // A third load, run on before it draws: its sprites draw from the
        // same draw-random state as the first's (`quads` advances it, a run
        // does not), so only the simulation's time can tell them apart.
        let (_, _, mut run_on, _) = ce_level_with_sets(STILL_TIME).expect("the kit is there");
        for set in &mut run_on {
            set.advance_to(STILL_TIME + 0.5);
        }
        let later = places(&mut run_on);
        println!("Halo CE: {} corners at {} s", later.iter().map(Vec::len).sum::<usize>(), STILL_TIME + 0.5);
        assert_ne!(first, later, "another moment is other sprites");
    }

    /// Halo 2 (H2-FX-AUDIT): 03a's `e2_hunter_smoke` (a
    /// `pelican_crash_smoke_medium` scenery flagged `not automatically`,
    /// which the game's load does not create: 0xA69800 →
    /// `sub_A6B4B0(.., 0)`) is in the level's objects but starts no smoke at
    /// rest. Control: the same definition placed at load (four more in 03a)
    /// still smokes. The level is made with Sapien's `not automatically`
    /// option (the only load that holds such objects).
    #[test]
    fn halo2_script_created_objects_start_no_effects_at_rest() {
        let Some((_, source)) = kit_level(GameId::Halo2, "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa") else { return };
        let level = {
            let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo2);
            let definitions = blam_tags::test_kits::definitions_root();
            let provider = crate::core::source::store::loose_tags(&tags, GameId::Halo2, &definitions);
            let options = CreationOptions { not_automatically: true, ..CreationOptions::default() };
            level_load(&provider, "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa", None, &options).expect("03a loads")
        };
        let sets = EffectSceneryLoader::new(&source, GameId::Halo2).sets(&level, STILL_TIME, None);
        let started: Vec<u32> = sets.iter().filter_map(|set| set.object).collect();
        let object_of = |placement: usize| level.objects.iter().position(|o| o.placement as usize == placement).map(|i| i as u32);
        let placement = level.scenario.object_names.iter().find(|n| n.name == "e2_hunter_smoke").and_then(|n| n.placement).expect("03a names it") as usize;
        assert!(level.scenario.placements[placement].flags.not_automatically, "e2_hunter_smoke waits for its script");
        let object = object_of(placement).expect("the level's objects hold it");
        assert!(!started.contains(&object), "e2_hunter_smoke starts no smoke at rest");
        let smoke = |p: &Placement| p.definition.as_ref().is_some_and(|d| d.path.eq_ignore_ascii_case("effects\\scenarios\\solo\\earthcity\\pelican_crash_smoke_medium"));
        let placed: Vec<u32> = level.scenario.placements.iter().enumerate().filter(|(_, p)| smoke(p) && !p.flags.not_automatically).filter_map(|(i, _)| object_of(i)).collect();
        println!("03a: {} sets; pelican smoke placed at load: {placed:?}, waiting: {object}", sets.len());
        assert!(!placed.is_empty(), "03a places the smoke at load");
        assert!(placed.iter().all(|object| started.contains(object)), "the smoke placed at load still smokes");
    }

    /// Halo 2 (H2-FX-AUDIT): an attached effect starts at rest when its
    /// named scale reads active (`sub_7D2530` → `object_get_function_value`):
    /// 06a's covenant watchtowers start their `antigravity_particles`
    /// (scale `power`, a device's 1 at rest). Control: plasma pistols placed
    /// at load start no `charging_bolt` (scale `primary_charged`, 0 at rest).
    #[test]
    fn halo2_attachments_start_by_their_scale_at_rest() {
        let scenario = "scenarios\\solo\\06a_sentinelwalls\\06a_sentinelwalls";
        let Some((first, _)) = kit_level(GameId::Halo2, scenario) else { return };
        // The watchtowers stand in a later BSP than the initial one: the
        // first BSP whose objects hold one.
        let holds = |level: &Level| level.objects.iter().any(|o| level.scenario.placements.get(o.placement as usize).and_then(|p| p.definition.as_ref()).is_some_and(|d| d.path.ends_with("cov_watchtower_base")));
        let (level, source) = (0..first.scenario.bsps.len())
            .filter_map(|bsp| kit_level_in(GameId::Halo2, scenario, Some(blam_sim::scenario::scenario_zone_sets::BspSelection::SingleBsp(bsp as u8))))
            .find(|(level, _)| holds(level))
            .expect("some BSP of 06a holds the watchtowers");
        let sets = EffectSceneryLoader::new(&source, GameId::Halo2).sets(&level, STILL_TIME, None);
        let started: Vec<u32> = sets.iter().filter_map(|set| set.object).collect();
        let of = |level: &Level, needle: &str| -> Vec<u32> {
            level.objects.iter().enumerate()
                .filter(|(_, o)| level.scenario.placements.get(o.placement as usize).and_then(|p| p.definition.as_ref()).is_some_and(|d| d.path.ends_with(needle)))
                .map(|(i, _)| i as u32)
                .collect()
        };
        let towers = of(&level, "cov_watchtower_base");
        println!("06a: {} sets; towers {towers:?}", sets.len());
        assert!(!towers.is_empty() && towers.iter().all(|t| started.contains(t)), "every watchtower starts its antigravity particles");
        // Control, in the initial BSP: plasma pistols placed at load.
        let first_sets = EffectSceneryLoader::new(&source, GameId::Halo2).sets(&first, STILL_TIME, None);
        let first_started: Vec<u32> = first_sets.iter().filter_map(|set| set.object).collect();
        let pistols = of(&first, "plasma_pistol");
        println!("plasma pistols {pistols:?}");
        assert!(!pistols.is_empty(), "06a places plasma pistols at load");
        assert!(pistols.iter().all(|p| !first_started.contains(p)), "control: no pistol is charging at rest");
    }

    /// Halo CE: a10's cryotube steam (`cryotube_1_steam_1`..`_2_steam_2`,
    /// `steam jets` scenery flagged `not placed / automatically`, created by
    /// `help_a10.hsc` while a pod opens) is in the level's objects (Sapien
    /// creates it) but starts no effect at rest: the game does not create
    /// it at load. Control: a `steam jets` placement the game places at
    /// load still runs its particle system.
    #[test]
    fn ce_script_created_objects_start_no_effects_at_rest() {
        let Some((level, source)) = kit_level(GameId::HaloCe, "levels\\a10\\a10") else { return };
        let sets = EffectSceneryLoader::new(&source, GameId::HaloCe).ce_sets(&level, STILL_TIME, None);
        let started: Vec<u32> = sets.iter().filter_map(|set| set.object).collect();
        let object_of = |placement: usize| level.objects.iter().position(|o| o.placement as usize == placement).map(|i| i as u32);
        let named = |name: &str| {
            let placement = level.scenario.object_names.iter().find(|n| n.name == name).and_then(|n| n.placement).expect("a10 names it") as usize;
            (placement, object_of(placement).expect("Sapien creates every placement"))
        };
        for name in ["cryotube_1_steam_1", "cryotube_1_steam_2", "cryotube_2_steam_1", "cryotube_2_steam_2"] {
            let (placement, object) = named(name);
            assert!(level.scenario.placements[placement].flags.not_automatically, "{name} waits for its script");
            assert!(!started.contains(&object), "{name} starts no steam at rest");
        }
        // Control: the same steam jets definition, placed at load.
        let steam = |p: &Placement| p.definition.as_ref().is_some_and(|d| d.path.eq_ignore_ascii_case("scenery\\emitters\\steam jets\\steam jets"));
        let placed: Vec<u32> = level.scenario.placements.iter().enumerate().filter(|(_, p)| steam(p) && !p.flags.not_automatically).filter_map(|(i, _)| object_of(i)).collect();
        println!("a10: {} sets; steam jets placed at load: {placed:?}", sets.len());
        assert!(!placed.is_empty(), "a10 places steam jets at load");
        assert!(placed.iter().all(|object| started.contains(object)), "steam jets placed at load still steam");
        // The rule alone: every game (Halo 2 traced by H2-FX-AUDIT).
        let mut waiting = level.scenario.placements[named("cryotube_1_steam_1").0].clone();
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4] {
            assert!(!runs_at_rest(game, &waiting), "{game:?}");
        }
        waiting.flags.not_automatically = false;
        assert!(runs_at_rest(GameId::HaloCe, &waiting) && runs_at_rest(GameId::HaloReach, &waiting), "control: placed at load");
    }

    /// Halo CE: a layer sized at the still holds its sets run on the clock.
    /// Every sprite a set draws seconds later, from the still's views and
    /// from a turned one, has a part, and no part is fed more corners than
    /// its instance draws. Control: the same check counts a sprite whose
    /// part is taken away as dropped.
    #[test]
    fn ce_effect_scenery_parts_hold_the_running_sets() {
        let Some((_, _, sets, _)) = ce_level_with_sets(STILL_TIME) else { return };
        let origins: Vec<[f32; 3]> = sets.iter().map(CeScenerySet::origin).collect();
        let mut scene = Scene::default();
        let load_view = behind(origins[0]).view([1280, 720]);
        let layer = CeSceneryLayer::attach(sets, &mut scene, &load_view, None);
        let feed = layer.feed.clone().expect("a feed");
        // Each part's instance capacity, by part index.
        let capacity_of = |part: usize| -> usize {
            let parts = feed.state.lock().unwrap().parts.clone();
            let Some(set) = parts.iter().find(|entry| *entry.1 == part).map(|entry| entry.0.0) else { return 0 };
            // A set's instances are its parts in part order.
            let ordinal = parts.iter().filter(|entry| entry.0.0 == set && *entry.1 < part).count();
            layer.instances_of(set).get(ordinal).map_or(0, |&i| scene.meshes[scene.instances[i as usize].mesh.0 as usize].desc.parts.first().map_or(0, |p| p.index_count as usize))
        };
        let check = |parts: &HashMap<(usize, CePartKey), usize>, state: &mut CeFeedState, view: &View| -> (usize, usize, Vec<usize>) {
            let (mut drawn, mut dropped) = (0usize, 0usize);
            // By part index (the control's map lacks one, so size by the largest).
            let mut fed = vec![0usize; parts.values().max().map_or(0, |&most| most + 1)];
            for (set, scenery) in state.sets.iter_mut().enumerate() {
                for quad in scenery.quads(view) {
                    drawn += 1;
                    match parts.get(&(set, quad.key)) {
                        Some(&part) => fed[part] += quad.corners.len(),
                        None => dropped += 1,
                    }
                }
            }
            (drawn, dropped, fed)
        };
        feed.advance_to(STILL_TIME + 5.0);
        let mut total = 0usize;
        for (k, origin) in origins.iter().enumerate().take(8) {
            for view in [behind(*origin).view([1280, 720]), FlyingCamera { yaw: 2.0, ..behind(*origin) }.view([1280, 720])] {
                let mut state = feed.state.lock().unwrap();
                let parts = state.parts.clone();
                let (drawn, dropped, fed) = check(&parts, &mut state, &view);
                drop(state);
                total += drawn;
                assert_eq!(dropped, 0, "set {k}: {dropped} of {drawn} sprites have no part");
                for (part, &corners) in fed.iter().enumerate() {
                    let room = capacity_of(part);
                    assert!(corners <= room, "part {part}: fed {corners} corners, draws {room}");
                }
                // Control: without one of the parts it drew, its sprites are counted dropped.
                if let Some(key) = parts.iter().find(|entry| fed.get(*entry.1).is_some_and(|&c| c > 0)).map(|entry| *entry.0) {
                    let mut fewer = parts.clone();
                    fewer.remove(&key);
                    let mut state = feed.state.lock().unwrap();
                    let (_, dropped, _) = check(&fewer, &mut state, &view);
                    assert!(dropped > 0, "control: a missing part drops its sprites");
                }
            }
        }
        println!("Halo CE: {total} sprites five seconds on, every one in a part with room");
        assert!(total > 0, "the sets draw five seconds on");
    }

    /// CE-FX-AUDIT: a particle system's draws are each a batch of their own
    /// (`particle_system_render`), so within its group the farther draw's
    /// quads come first, whatever order the system made them in. Control: a
    /// group that is its own batch (an effect's particles of a definition,
    /// `render_particles`) keeps its order.
    #[test]
    fn a_systems_farther_draw_comes_first_in_its_group() {
        use blam_sim::bitmaps::bitmap_texels::TextureImage;
        let image = Arc::new(Image::Flat(TextureImage { rgba: Arc::new(vec![255; 4].into()), width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0; 2] }));
        let view = behind([0.0, 0.0, 0.0]).view([640, 360]);
        // `behind` looks along +x: x is the distance.
        let quad = |group: (u8, usize, usize, usize), batch: usize, x: f32| {
            let corners = [[x, -1.0, -1.0, 0.0, 0.0], [x, 1.0, -1.0, 1.0, 0.0], [x, -1.0, 1.0, 0.0, 1.0], [x, 1.0, 1.0, 1.0, 1.0]];
            let sprite = effect_sprite(Arc::clone(&image), FramebufferBlend::Add, false, None, [[1.0; 4]; 4], corners);
            let key = CePartKey { image: 0, blend: 3, sort_bias: false, nonlinear: false, mode: 0, second: 0, group };
            CeQuad { key, image: Arc::clone(&image), blend: FramebufferBlend::Add, corners: [ParticleCorner::default(); 6], secondary: false, sprite, batch }
        };
        let forward = view.forward;
        let along = |x: f32| x * forward[0];
        let system = (GROUP_SYSTEM, 0, 0, 0);
        let particles = (GROUP_PARTICLE, 7, 0, 0);
        let mut quads = vec![quad(system, 1, 5.0), quad(particles, 0, 5.0), quad(system, 2, 20.0), quad(particles, 0, 20.0)];
        ce_order_batches(&mut quads, &view);
        let order: Vec<((u8, usize, usize, usize), f32)> = quads.iter().map(|q| (q.key.group, q.sprite.corners[0][0])).collect();
        println!("{order:?} (forward {forward:?})");
        let (near, far) = if along(20.0) > along(5.0) { (5.0, 20.0) } else { (20.0, 5.0) };
        assert_eq!(order[..2], [(system, far), (system, near)], "the system's farther draw first");
        assert_eq!(order[2..], [(particles, 5.0), (particles, 20.0)], "control: a group that is its batch keeps its order");
    }

    /// CE-FX-AUDIT: a Halo CE part sorts from its group's centroid (the
    /// game's `ce_groups` key, `build_sprites_end`), not its own: every part
    /// of one group answers the mean of all the group's strip corners in
    /// the view, worked out here from the set's sprites. Control: parts of
    /// different groups answer different points.
    #[test]
    fn ce_parts_sort_from_their_groups_centroid() {
        let Some((_, _, sets, _)) = ce_level_with_sets(STILL_TIME) else { return };
        let origins: Vec<[f32; 3]> = sets.iter().map(CeScenerySet::origin).collect();
        let mut scene = Scene::default();
        let view = behind(origins[0]).view([1280, 720]);
        let layer = CeSceneryLayer::attach(sets, &mut scene, &view, None);
        let feed = layer.feed.expect("a feed");
        let parts = feed.state.lock().unwrap().parts.clone();
        // The feed's own records for the view, summed per group (six records
        // a sprite: strip corners 0, 1, 2 then 2, 1, 3).
        let any = *parts.values().next().expect("a part");
        let _ = feed.sort_point(any, &view);
        #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
        let mut expected: HashMap<(usize, (u8, usize, usize, usize)), ([f64; 3], usize)> = HashMap::new();
        {
            let state = feed.state.lock().unwrap();
            let float = |bytes: &[u8], at: usize| f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
            for (&(set, key), &part) in &parts {
                let bytes = &state.data[part].bytes;
                let sprite_bytes = 6 * crate::render::render_transparents_halo1::RECORD_FLOATS * 4;
                let sum = expected.entry((set, key.group)).or_insert(([0.0; 3], 0));
                for sprite in 0..bytes.len() / sprite_bytes {
                    for record in [0usize, 1, 2, 5] {
                        let at = sprite * sprite_bytes + record * crate::render::render_transparents_halo1::RECORD_FLOATS * 4;
                        (0..3).for_each(|k| sum.0[k] += f64::from(float(bytes, at + 4 * k)));
                        sum.1 += 1;
                    }
                }
            }
        }
        #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
        let mut points: Vec<((usize, (u8, usize, usize, usize)), [f32; 3])> = Vec::new();
        for (&(set, key), &part) in &parts {
            let Some(point) = feed.sort_point(part, &view) else { continue };
            let (sum, count) = expected[&(set, key.group)];
            if count == 0 {
                continue;
            }
            let mean = sum.map(|v| (v / count as f64) as f32);
            assert!((0..3).all(|k| (point[k] - mean[k]).abs() < 1e-3), "part {part}: {point:?}, its group's mean {mean:?}");
            points.push(((set, key.group), point));
        }
        assert!(!points.is_empty(), "some part sorts from its group");
        let distinct: std::collections::HashSet<[u32; 3]> = points.iter().map(|(_, p)| p.map(f32::to_bits)).collect();
        let groups: std::collections::HashSet<(usize, (u8, usize, usize, usize))> = points.iter().map(|(g, _)| *g).collect();
        println!("{} parts in {} groups at {} points", points.len(), groups.len(), distinct.len());
        assert!(groups.len() < 2 || distinct.len() > 1, "control: different groups sort from different points");
    }

    /// Halo CE's layer drawn by FX's particle stage over a grey clear
    /// changes the picture from a camera behind one of its sets; control:
    /// the same frame with the stage selecting objects draws the bare
    /// clear. Prints the counts.
    #[test]
    fn ce_effect_scenery_draws_through_the_particle_stage() {
        use crate::effects::effects::particle_stage;
        use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
        use crate::harness::device;
        use crate::harness::shot::shoot;
        use crate::render::render_instance::DrawableTags;
        use crate::render::render_stages::ClearValues;
        use crate::render::render_stages::FrameDesc;
        use crate::render::render_stages::StageDesc;
        use crate::render::render_stages::StageKind;
        use crate::render::render_stages::TargetRef;
        use crate::render::render_stages::TargetSet;
        const SIZE: [u32; 2] = [640, 360];
        let Some((_, _, sets, _)) = ce_level_with_sets(STILL_TIME) else { return };
        assert!(!sets.is_empty(), "a10 or b40 brings Halo CE effect scenery");
        let Some(_gpu) = device::gpu_for("ce_effect_scenery_draws_through_the_particle_stage") else { return };
        let origins: Vec<[f32; 3]> = sets.iter().map(CeScenerySet::origin).collect();
        let mut scene = Scene::default();
        let load_view = behind(origins[0]).view([1280, 720]);
        let layer = CeSceneryLayer::attach(sets, &mut scene, &load_view, None);
        println!("Halo CE layer: {:?}; notes {:?}", layer.counts, layer.notes);
        assert!(layer.counts.parts > 0, "some part drew from the load or probe views");
        let clear = StageDesc {
            name: "clear",
            kind: StageKind::Clear,
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: Some(ClearValues { color: Some([0.5, 0.5, 0.5, 1.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
            ..StageDesc::default()
        };
        let frame = |tags: DrawableTags| {
            let mut stage = particle_stage(TargetRef::Ldr, TargetRef::Depth);
            stage.select.tags = tags;
            FrameDesc { targets: Vec::new(), stages: vec![clear.clone(), stage], shaders: Vec::new() }
        };
        let differing = |a: &[u8], b: &[u8]| a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()).filter(|(x, y)| x != y).count();
        let mut best = 0;
        for (set, origin) in origins.iter().enumerate().take(6) {
            if layer.instances_of(set).is_empty() {
                continue;
            }
            let view = behind(*origin).view(SIZE);
            let with = shoot(&scene, &frame(crate::effects::effects::PARTICLES), &view, SIZE);
            let control = shoot(&scene, &frame(DrawableTags::OBJECT), &view, SIZE);
            let bare = control.ldr.as_chunks::<4>().0.first().copied().unwrap_or_default();
            let off_clear = control.ldr.as_chunks::<4>().0.iter().filter(|px| **px != bare).count();
            let changed = differing(&with.ldr, &control.ldr);
            println!("  set {set} at {origin:?}: the particles change {changed} px; the control leaves {off_clear} px off the clear");
            assert_eq!(off_clear, 0, "a stage selecting another tag draws nothing");
            best = best.max(changed);
        }
        assert!(best >= 50, "no camera saw the Halo CE particles change the picture (best {best} px)");
    }

    /// With `BLAM_TEST_H3EK` (PROJ, issue 9): riverworld's tower pulses
    /// (`tower_pulse.scenery`, its looping effect's `firing` event makes
    /// `tower_pulse.projectile` at 30 world units a second up from the null
    /// model's `marker`) fire projectiles whose own effect's contrails and
    /// light volume fly with them: two seconds in, each is 60 up; past the
    /// 300 range (ten seconds) it is gone. Control: the same parts draw at
    /// two seconds and not at eleven, and the old compose made no contrail
    /// part at all.
    #[test]
    fn halo3_riverworld_tower_pulses_fire_to_the_sky() {
        use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;
        use crate::gpu_particle::light_volume_gpu::LevelPart;
        use crate::render::views::render_player_view::HALO3_EFFECT_OBJECTS;
        let Some((level, source)) = kit_level(GameId::Halo3, "levels\\multi\\riverworld\\riverworld") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::Halo3).with_objects(HALO3_EFFECT_OBJECTS);
        let parts = loader.effect_parts(&level, STILL_TIME);
        let contrails: Vec<_> = parts.iter().filter_map(|(_, part)| match part { LevelPart::Contrail(contrail) => Some(contrail), _ => None }).collect();
        let flying: Vec<_> = parts.iter().filter_map(|(_, part)| match part { LevelPart::Volume(volume) if volume.flights.is_some() => Some(volume), _ => None }).collect();
        println!("riverworld: {} contrails and {} volumes on projectiles", contrails.len(), flying.len());
        for note in loader.notes.iter().filter(|note| note.contains("projectile") || note.contains("tower_pulse")) {
            println!("  note: {note}");
        }
        assert!(contrails.len() >= 2 && flying.len() >= 2, "both towers' projectiles carry contrails and a volume");
        let exposure = [H3_RENDER_EXPOSURE; 2];
        for contrail in &contrails {
            let start = contrail.flights.origin();
            let alive = contrail.flights.alive_at(2.0);
            assert_eq!(alive.len(), 1, "one projectile in flight two seconds in");
            let place = [alive[0].1[9], alive[0].1[10], alive[0].1[11]];
            println!("  fired from {start:?}, at 2 s {place:?}");
            assert!((place[0] - start[0]).abs() < 1e-2 && (place[1] - start[1]).abs() < 1e-2, "straight up");
            assert!((place[2] - start[2] - 60.0).abs() < 1.0, "30 a second for two seconds");
            assert!(contrail.flights.alive_at(11.0).is_empty(), "detonated at its 300 range");
            let view = behind([start[0], start[1], start[2] + 55.0]).view([640, 360]);
            let drawn = contrail.corners(&view, None, exposure, 2.0);
            println!("  contrail corners at 2 s: {}, z {:?}", drawn.len(), drawn.iter().map(|c| c.place[2]).fold((f32::MAX, f32::MIN), |(lo, hi), z| (lo.min(z), hi.max(z))));
            assert!(!drawn.is_empty(), "the contrail draws two seconds in");
            // Its profiles live 1.25 s (1.5 s for the second) behind a
            // projectile 60 up: from some 20 up to the projectile.
            assert!(drawn.iter().all(|corner| (start[2] + 15.0..start[2] + 65.0).contains(&corner.place[2])), "it trails the projectile, high up");
            // Its last profiles outlive it by their lifespan (1.25 s, 1.5 s):
            // gone by 12 s.
            assert!(contrail.corners(&view, None, exposure, 12.0).is_empty(), "control: nothing once its profiles are gone");
        }
        // The smoke (`projectile.effect`'s world particle system, 60 a
        // second, living a quarter to a whole second) rides the flight: at
        // 4 s, the projectile 120 up, it trails within some 30 below it;
        // control: at 15 s, five seconds after it is gone, none is left.
        let mut sets: Vec<_> = loader.sets(&level, STILL_TIME, None).into_iter().filter(|set| set.name.contains("projectile")).collect();
        println!("  {} projectile particle sets", sets.len());
        assert!(sets.len() >= 2, "each tower's projectile part has its smoke");
        let mut smoked = 0;
        for set in &mut sets {
            let start = set.origin();
            let frame = view_frame_of(&behind([start[0], start[1], start[2] + 110.0]).view([640, 360]));
            set.advance_still(4.0);
            let corners: Vec<_> = set.quads(&frame).into_iter().flat_map(|quads| quads.corners).collect();
            let low = corners.iter().map(|corner| corner.place[2]).fold(f32::MAX, f32::min);
            println!("  {}: {} corners at 4 s, lowest {low}", set.name, corners.len());
            if !corners.is_empty() {
                smoked += 1;
                assert!(low > start[2] + 80.0, "the smoke rides the projectile, high up");
            }
            set.advance_still(15.0);
            assert!(set.quads(&frame).iter().all(|quads| quads.corners.is_empty()), "control: none after it is gone");
        }
        assert!(smoked >= 2, "both towers' projectiles smoke");
        // The flare (`projectile.lens_flare`) rides each projectile: at
        // moment 47.8 (the level clock is the still's 2 s plus the moment:
        // 49.8, 0.8 s after the second firing) its quad's motion puts it 24
        // up, scaled by its effect's falloff; past the range it is nowhere.
        // Control: the source's own place is the tower's, where the static
        // rig would have drawn it.
        let definitions = blam_tags::test_kits::definitions_root();
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let provider = crate::core::source::store::loose_tags(&tags, GameId::Halo3, &definitions);
        let parts = loader.projectile_flares(&level, STILL_TIME);
        let mut flares = blam_sim::render::render_lens_flares::Halo3Flares::default();
        let moving = crate::render::render_lens_flares::add_projectile_flares(&mut flares, &parts, &provider);
        println!("  {} projectile flare parts, {} moving flares", parts.len(), moving.len());
        assert!(parts.len() >= 2 && !moving.is_empty(), "both towers' projectiles carry their flare");
        let mut placed = 0;
        for (source, motion) in &moving {
            let start = flares.sources[*source as usize].position;
            if let Some(at) = motion.transform_at(47.8) {
                placed += 1;
                println!("  flare {source} at moment 47.8: {:?}", [at[9], at[10], at[11]]);
                assert!((at[11] - start[2] - 24.0).abs() < 1.0, "24 up with its projectile");
            }
            assert!(motion.transform_at(58.5).is_none(), "nowhere once its projectile is gone");
        }
        assert!(placed >= 2, "each tower's second projectile shows its flare");
        // The volume's `length` reads `light volume lifespan`, a state
        // tool.exe's enum no longer has: the layout's enum fixup (MCC tool.exe
        // 0x140B1C2A0) maps it by name to 0, `profile position`, which
        // `c_light_volume_definition::postprocess` (0x140A80410) forbids for
        // `length` and sets invalid (0), where its curve is 0. So it draws no
        // profile; it is checked only to be where its projectile is.
        for volume in &flying {
            let start = volume.origin();
            let view = behind([start[0], start[1], start[2] + 60.0]).view([640, 360]);
            let corners = volume.corners(&view, None, exposure, 2.0);
            println!("  volume corners at 2 s: {}", corners.len());
            assert!(corners.iter().all(|corner| corner.place[2] > start[2] + 40.0), "the volume flies with it");
            assert!(volume.corners(&view, None, exposure, 11.0).is_empty(), "control: no volume once it is gone");
        }
    }

    /// With `BLAM_TEST_H3EK` (FX-AUDIT): guardian's started attachments carry
    /// light volumes (the man cannons', holy light's and minilift's `ltvl`
    /// parts, which `event_generate_part` makes and the compose once left
    /// out), and some draw from a camera behind them at the view's
    /// `V_ILLUM_EXPOSURE`. Control: at twice the exposure their colour
    /// doubles and their alpha holds, so the colour is the exposed one.
    #[test]
    fn halo3_guardian_attachments_carry_their_light_volumes() {
        use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;
        use crate::gpu_particle::light_volume_gpu::LevelPart;
        use crate::render::views::render_player_view::HALO3_EFFECT_OBJECTS;
        let Some((level, source)) = kit_level(GameId::Halo3, "levels\\multi\\guardian\\guardian") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::Halo3).with_objects(HALO3_EFFECT_OBJECTS);
        let parts = loader.effect_parts(&level, STILL_TIME);
        let volumes: Vec<_> = parts.iter().filter_map(|(_, part)| match part { LevelPart::Volume(volume) => Some(volume), _ => None }).collect();
        println!("guardian: {} effect parts, {} light volumes", parts.len(), volumes.len());
        assert!(!volumes.is_empty(), "guardian's lifts and man cannons start light volumes");
        let mut drawn = 0;
        for volume in &volumes {
            let view = behind(volume.origin()).view([640, 360]);
            let once = volume.corners(&view, None, [H3_RENDER_EXPOSURE; 2], STILL_TIME);
            if once.is_empty() {
                continue;
            }
            drawn += 1;
            let twice = volume.corners(&view, None, [H3_RENDER_EXPOSURE, 2.0 * H3_RENDER_EXPOSURE], STILL_TIME);
            assert_eq!(once.len(), twice.len());
            for (a, b) in once.iter().zip(&twice) {
                assert_eq!(a.place, b.place);
                assert!((b.color[0] - 2.0 * a.color[0]).abs() <= 1e-4 * a.color[0].abs().max(1.0), "the colour doubles");
                assert_eq!(a.color[3], b.color[3], "the alpha holds");
            }
        }
        assert!(drawn > 0, "some volume draws from behind it");
    }

    /// Avalanche's man cannon effect scenery (`av_mancannon`, every one
    /// placed rolled about π and yawed along its cannon): its effect's one
    /// location is `up`, a world vector at the object's origin
    /// (`effect_new_looping`, halo3.dll 0x18014D0B8), whose frame
    /// `effect_marker_list_get_marker` (0x18014FE30) builds in the object's
    /// space: forward the world's up, up `perpendicular3d` of it there, which
    /// the roll and yaw make horizontal along the cannon. Each light volume
    /// (its part pitched 65°) starts at its placement and runs out of its
    /// cannon's mouth: 0.42 up, the rest away from the nearest man cannon
    /// machine (the barrel). Its systems face the world's up. Controls: the
    /// volumes as loaded, carried by their placements' turn, run elsewhere,
    /// and the systems as loaded face down.
    #[test]
    fn halo3_avalanche_man_cannon_effects_run_out_of_their_cannons() {
        use blam_sim::render::render_view::view_frame_of;
        use crate::gpu_particle::light_volume_gpu::LevelPart;
        use crate::gpu_particle::light_volume_gpu::LevelVolume;
        use crate::render::views::render_player_view::HALO3_EFFECT_OBJECTS;
        let Some((level, source)) = kit_level(GameId::Halo3, "levels\\multi\\s3d_avalanche\\s3d_avalanche") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::Halo3).with_objects(HALO3_EFFECT_OBJECTS);
        let path = "levels\\multi\\s3d_avalanche\\fx\\mancannon\\av_mancannon";
        let pitch = 65f32.to_radians();
        let machines: Vec<[f32; 3]> = level.scenario.placements.iter()
            .filter(|placement| placement.definition.as_ref().is_some_and(|d| d.path.contains("avalanche_man_cannon_0")))
            .map(|placement| [placement.position.x, placement.position.y, placement.position.z])
            .collect();
        assert_eq!(machines.len(), 8, "the eight man cannon machines (the crates named for other levels' cannons are not)");
        let direction = |volume: &LevelVolume| {
            let view = behind(volume.origin()).view([640, 360]);
            let local = local_frame(&volume.to_world, &view_frame_of(&view));
            let layout = volume.at.layout(volume.values.as_deref(), None, &local, STILL_TIME, 0.0).expect("the volume draws");
            normalize(transform_vector(&volume.to_world, layout.direction))
        };
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let loaded = loader.definition(path, "effect_scenery").expect("av_mancannon loads");
        let parts = loader.effect_parts(&level, STILL_TIME);
        let mut cannons = 0;
        for (index, part) in &parts {
            let LevelPart::Volume(volume) = part else { continue };
            let placement = &level.scenario.placements[level.objects[*index].placement as usize];
            if !placement.definition.as_ref().is_some_and(|definition| definition.path.eq_ignore_ascii_case(path)) {
                continue;
            }
            cannons += 1;
            let p = placement.position;
            let origin = volume.origin();
            assert!((0..3).all(|k| (origin[k] - [p.x, p.y, p.z][k]).abs() < 1e-3), "at the object's origin: {origin:?}");
            let distance = |m: &[f32; 3]| (m[0] - p.x).powi(2) + (m[1] - p.y).powi(2);
            let barrel = machines.iter().min_by(|a, b| distance(a).total_cmp(&distance(b))).expect("a machine");
            let out = normalize([p.x - barrel[0], p.y - barrel[1], 0.0]);
            let expected = [out[0] * pitch.sin(), out[1] * pitch.sin(), pitch.cos()];
            let along = direction(volume);
            assert!(dot(along, expected) > 0.99, "object {index}: {along:?}, not out of the mouth {expected:?}");
            let at = loaded.volumes[0].clone();
            let turned = LevelVolume { at, to_world: volume.to_world, values: volume.values.clone(), time: STILL_TIME, flights: None };
            let as_loaded = direction(&turned);
            assert!(dot(as_loaded, expected) < 0.9, "the control: object {index} turned by its placement points {as_loaded:?}");
        }
        assert_eq!(cannons, 8, "the eight man cannon effects");
        // Its particle systems sit on the same location: forward is the
        // world's up. Control: as loaded, carried by the placement's roll,
        // it would face down.
        let sets = loader.sets(&level, STILL_TIME, None);
        let mut systems = 0;
        for set in sets.iter().filter(|set| set.name.starts_with(path) && !set.name.contains("projectile")) {
            for (system, as_loaded) in set.systems().iter().zip(&loaded.systems) {
                systems += 1;
                let forward = normalize(transform_vector(&set.transform, system.axes[0]));
                assert!(dot(forward, [0.0, 0.0, 1.0]) > 0.999, "{}: forward {forward:?}", set.name);
                let turned = normalize(transform_vector(&set.transform, as_loaded.axes[0]));
                assert!(dot(turned, [0.0, 0.0, 1.0]) < -0.99, "the control: {} as loaded faces {turned:?}", set.name);
            }
        }
        assert_eq!(systems, 8 * loaded.systems.len(), "every cannon's systems");
    }

    /// The one rule for a part that kept the world's axes when its effect was
    /// made (`PartFollow::placed_by`), checked where the placement then lands
    /// it, on a placement turned half a turn about (1, −1, 0), at (10, 20, 30)
    /// and scale 2: its x, y, z go to −y, −x, −z, exactly (a yaw of a
    /// quarter turn and a roll of half, but `euler_basis`'s float sines
    /// leave components of 1e-8 to 1e-15 that `perpendicular3d`, as in the
    /// game, would pick its branch by):
    /// - at the world vector `up`: `effect_marker_list_get_marker` turns it
    ///   into the object's space (−z) and builds up there, `perpendicular3d`
    ///   (0, −1, 0), which the placement takes to the world's +x; a point
    ///   laid out 0.906 along up and 0.423 along forward lands
    ///   (1.812, 0, 0.846) off the origin, scaled;
    /// - `use parent position but world orientation` with an anchor
    ///   (`effect_get_node_matrix`: the node's origin, no turn, scale 1): the
    ///   anchor goes with the placement, the offset from it stays as laid out;
    /// - one without an anchor keeps its place, its directions the world's.
    ///
    /// Controls: a part at a marker turns with its object (none); the vector
    /// frame built on the world's axes (up the world's +y) would land the
    /// point at (0, 1.812, 0.846) off; carried as loaded, elsewhere again.
    #[test]
    fn parts_that_keep_the_worlds_axes_land_where_the_game_makes_them() {
        use blam_sim::render::render_view::PartFollow;
        let axes = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
        let to_world = blam_sim::math::bounds::frame(axes, [10.0, 20.0, 30.0], 2.0);
        let turn = PlacementTurn::of(&to_world);
        let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4);
        let laid_out = [0.0, 0.906, 0.423];
        let up = PartFollow::Vector { direction: [0.0, 0.0, 1.0], up_in_world: false }.placed_by(&turn).expect("a vector part is placed");
        let landed = transform_point(&to_world, up.point(laid_out));
        assert!(near(landed, [11.812, 20.0, 30.846]), "{landed:?}");
        assert!(near(normalize(transform_vector(&to_world, up.direction([0.0, 0.0, 1.0]))), [0.0, 0.0, 1.0]), "forward stays up");
        assert!(near(normalize(transform_vector(&to_world, up.direction([0.0, 1.0, 0.0]))), [1.0, 0.0, 0.0]), "up is the object's");
        assert!(!near(landed, [10.0, 21.812, 30.846]), "the control: a frame on the world's axes lands elsewhere");
        // Halo 4's vectors carry their up from the world (MCC sapien
        // 0x140645570): the frame stays the world's, up +y.
        let world = PartFollow::Vector { direction: [0.0, 0.0, 1.0], up_in_world: true }.placed_by(&turn).expect("placed");
        let landed_h4 = transform_point(&to_world, world.point(laid_out));
        assert!(near(landed_h4, [10.0, 21.812, 30.846]), "{landed_h4:?}");
        let as_loaded = transform_point(&to_world, laid_out);
        assert!(!near(as_loaded, landed), "the control: carried as loaded it lands at {as_loaded:?}");
        let anchor = [1.0, 0.0, 0.0];
        let anchored = PartFollow::World { anchor: Some(anchor) }.placed_by(&turn).expect("world-oriented");
        let origin = transform_point(&to_world, anchor);
        let landed = transform_point(&to_world, anchored.point([1.0, 3.0, 0.0]));
        let offset = [origin[0], origin[1] + 3.0, origin[2]];
        assert!(near(landed, offset), "the anchor's place plus the unturned, unscaled offset: {landed:?}");
        assert!(near(normalize(transform_vector(&to_world, anchored.direction([1.0, 0.0, 0.0]))), [1.0, 0.0, 0.0]), "world axes");
        let loose = PartFollow::World { anchor: None }.placed_by(&turn).expect("world-oriented");
        assert_eq!(loose.point([1.0, 3.0, 0.0]), [1.0, 3.0, 0.0]);
        assert_eq!(PartFollow::Turned.placed_by(&turn), None, "the control: a marker's part turns with its object");
    }

    /// With `BLAM_TEST_HREK` (RH-FX): 45_aftship's man cannons start light
    /// volumes, every one fogging (`fog` `on`), which Reach's level parts
    /// draw from behind at the view's `V_ILLUM_EXPOSURE`; Beaver Creek's
    /// skyward lasers start beams, which draw too. Control: one stop up a
    /// volume's colour grows by `V_ILLUM_EXPOSURE`'s ratio and its alpha
    /// holds, so the colour is the view's exposed one.
    #[test]
    fn reach_level_cannons_and_lasers_draw_their_volumes_and_beams() {
        use blam_sim::render::render_exposure::stops_alt_exposure;
        use crate::gpu_particle::light_volume_gpu::LevelPart;
        use crate::gpu_particle::light_volume_gpu_reach::ReachLevelParts;
        use crate::gpu_particle::light_volume_gpu_reach::VOLUME_RECORD_FLOATS;
        use crate::render::render_stages::TargetRef;
        let floats = |data: StorageData| data.bytes.chunks(4).map(|word| f32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<f32>>();
        let Some((level, source)) = kit_level(GameId::HaloReach, "levels\\multi\\45_aftship\\45_aftship") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::HaloReach);
        let parts = loader.effect_parts(&level, STILL_TIME);
        let volumes = parts.iter().filter(|(_, part)| matches!(part, LevelPart::Volume(_))).count();
        println!("45_aftship: {} effect parts, {volumes} light volumes", parts.len());
        assert!(volumes >= 5, "the five man cannons start light volumes");
        // The five cannons (effect scenery, census: seven volumes, every
        // `light_volumes` entry `_0_8_1_1`) fog.
        let mut cannon_volumes = 0;
        for (object, part) in &parts {
            let LevelPart::Volume(volume) = part else { continue };
            let placement = &level.scenario.placements[level.objects[*object].placement as usize];
            let path = placement.definition.as_ref().map_or("", |d| d.path.as_str());
            println!("  volume of {:?} {path}: fog {}", placement.kind, volume.at.definition.fog);
            // A loose weapon is not `turned_on` in Reach (functions'
            // `a_loose_reach_weapon_is_not_turned_on`): the energy sword's
            // `blade_effects` volumes do not start.
            assert_ne!(placement.kind, ObjectType::Weapon, "{path}: a loose weapon's blade is off");
            if placement.kind == ObjectType::EffectScenery && path.contains("cannon") {
                cannon_volumes += 1;
                assert!(volume.at.definition.fog, "{path}: the cannon's volume fogs");
            }
        }
        assert_eq!(cannon_volumes, 7, "the census's seven cannon volumes");
        let origins: Vec<[f32; 3]> = parts.iter().map(|(_, part)| match part { LevelPart::Volume(volume) => volume.origin(), LevelPart::Beam(beam) => beam.origin(), LevelPart::Contrail(contrail) => contrail.origin() }).collect();
        let attached = ReachLevelParts::attach(parts, &mut Scene::default(), 0.0, TargetRef::Frame(0)).expect("the volumes draw");
        assert_eq!(attached.volumes, volumes);
        let ratio = stops_alt_exposure(1.0)[1] / stops_alt_exposure(0.0)[1];
        let mut drawn = 0;
        for (part, origin) in origins.iter().enumerate() {
            let view = behind(*origin).view([640, 360]);
            attached.feed.set_view_terms(0.0, None);
            let once = floats(attached.feed.corners(part, &view));
            attached.feed.set_view_terms(1.0, None);
            let twice = floats(attached.feed.corners(part, &view));
            assert_eq!(once.len(), twice.len());
            for (a, b) in once.chunks(VOLUME_RECORD_FLOATS).zip(twice.chunks(VOLUME_RECORD_FLOATS)) {
                if a[8] <= 0.0 {
                    continue;
                }
                drawn += 1;
                assert_eq!(&a[..3], &b[..3], "the same place");
                assert!((b[8] - ratio * a[8]).abs() <= 1e-4 * a[8].max(1.0), "the colour takes the view's illumination exposure: {} {}", a[8], b[8]);
                assert_eq!(a[11], b[11], "the alpha holds");
            }
        }
        assert!(drawn > 0, "some volume draws from behind it");

        let Some((level, source)) = kit_level(GameId::HaloReach, "levels\\dlc\\cex_beaver_creek\\cex_beaver_creek") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::HaloReach);
        let parts = loader.effect_parts(&level, STILL_TIME);
        let beams: Vec<[f32; 3]> = parts.iter().filter_map(|(_, part)| match part { LevelPart::Beam(beam) => Some(beam.origin()), _ => None }).collect();
        println!("cex_beaver_creek: {} effect parts, {} beams", parts.len(), beams.len());
        assert!(!beams.is_empty(), "the skyward lasers start beams");
        let first_beam = parts.iter().position(|(_, part)| matches!(part, LevelPart::Beam(_))).unwrap();
        let attached = ReachLevelParts::attach(parts, &mut Scene::default(), 0.0, TargetRef::Frame(0)).expect("the beams draw");
        assert_eq!(attached.beams, beams.len());
        let view = behind(beams[0]).view([640, 360]);
        assert!(!attached.feed.corners(first_beam, &view).bytes.is_empty(), "a beam draws from behind it");
        assert!(attached.feed.drawn()[first_beam] > 0);
    }

    /// With `BLAM_TEST_HREK` (RH-FX): ff45_corvette's fires and sparks are all
    /// `not automatically` placed (reach_tag_test 0x140D31560 makes none of
    /// them at load). Loaded with Sapien's option, the objects are made (their
    /// models draw) but start no effect at rest. Control: the same load's
    /// objects placed at load still start theirs.
    #[test]
    fn reach_scripted_placements_start_no_effects_at_rest() {
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::HaloReach);
        let scenario = "levels\\firefight\\ff45_corvette\\ff45_corvette";
        if !tags.join(format!("{}.scenario", scenario.replace('\\', "/"))).exists() {
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::core::source::store::loose_tags(&tags, GameId::HaloReach, &definitions);
        let options = CreationOptions { not_automatically: true, ..CreationOptions::default() };
        let Ok(level) = level_load(&provider, scenario, None, &options) else { panic!("the level loads") };
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::HaloReach);
        let scripted = |index: u32| level.scenario.placements[level.objects[index as usize].placement as usize].flags.not_automatically;
        let made_scripted = level.objects.iter().filter(|o| level.scenario.placements[o.placement as usize].flags.not_automatically).count();
        let mut loader = EffectSceneryLoader::new(&source, GameId::HaloReach);
        let sets = loader.sets(&level, STILL_TIME, None);
        let started: Vec<u32> = sets.iter().filter_map(|set| set.object).collect();
        println!("ff45_corvette with the option: {made_scripted} scripted objects made; {} sets", sets.len());
        assert!(made_scripted > 0, "the option makes the scripted placements (their models draw)");
        assert!(started.iter().all(|&object| !scripted(object)), "a scripted placement starts no effect at rest");
        assert!(!started.is_empty(), "control: objects placed at load still start theirs");
    }

    /// With `BLAM_TEST_HREK` (RH-FX): dlc_invasion's `dlc_invasion_cavefog`
    /// scenery (created at load: placement flags 0; ff20_courtyard's
    /// interpolator is `not automatically` created, and the game makes no
    /// screen effect of it) starts an area screen effect, which Reach's
    /// level samples by the view's distance:
    /// at the effect it moves the composite or the stops from what a view
    /// far outside it gets. Control: two far views agree.
    #[test]
    fn reach_invasion_area_screen_effect_changes_the_view() {
        use blam_sim::effects::screen_effect::Halo3LevelScreen;
        use crate::render::screen_postprocess_reach::ReachLevelScreen;
        use crate::render::views::object_view_reach::ReachCompositeSettings;
        let Some((level, source)) = kit_level(GameId::HaloReach, "levels\\multi\\dlc\\dlc_invasion\\dlc_invasion") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::HaloReach);
        let placements = loader.screen_effects(&level, STILL_TIME);
        let places: Vec<[f32; 3]> = placements.iter().flat_map(|placement| placement.effects.iter().map(|effect| effect.place())).collect();
        let reaches: Vec<f32> = placements.iter().flat_map(|placement| placement.effects.iter().map(|effect| effect.reach())).collect();
        for effect in placements.iter().flat_map(|placement| placement.effects.iter()) {
            for at in [0.0, 0.5, 1.0, 1.5, STILL_TIME] {
                println!("  timing at {at} s: {:?}", effect.timing_at(at));
            }
        }
        println!("dlc_invasion: {} area screen effects at {places:?}", places.len());
        assert!(!places.is_empty(), "the cave fog starts an area screen effect");
        let screen = ReachLevelScreen::new(Halo3LevelScreen::read(placements, &blam_sim::tag_files::tag_loader::TagLoader::new(&source), &level.scenario.path).expect("screen effects"), STILL_TIME);
        let seen = |at: [f32; 3]| {
            let settings = screen.settings(&behind(at).view([640, 360]));
            (ReachCompositeSettings::from_screen(&settings), settings.stops())
        };
        let far = seen([1.0e4, 1.0e4, 1.0e4]);
        assert_eq!(far, seen([-1.0e4, 1.0e4, 1.0e4]), "control: far views agree");
        // What each place shows from behind it and from its centre, and
        // the definitions' reach and timing, for a failure to say which
        // falloff (distance or lifetime) left the view as it was.
        for (&at, reach) in places.iter().zip(&reaches) {
            let inside = screen.settings(&FlyingCamera { position: RealPoint3d { x: at[0], y: at[1], z: at[2] }, ..behind(at) }.view([640, 360]));
            println!("  effect at {at:?}: reach {reach}; behind {:?}; inside stops {} ({:?})", seen(at), inside.stops(), ReachCompositeSettings::from_screen(&inside));
        }
        println!("  far {far:?}");
        assert!(places.iter().any(|&at| seen(at) != far), "at the effect the view changes");
    }

    /// With `BLAM_TEST_H4EK` (RH-FX): ff87_chopperbowl's Covenant watchtowers
    /// start their grav lifts' light volumes, drawn through the volume's
    /// Halo 4 material (every one has one), each worked out in the world:
    /// a profile stands within its lift's reach of the watchtower. Control:
    /// the same draw in the object's own space stands by that space's
    /// origin, elsewhere.
    #[test]
    fn halo4_watchtower_lifts_start_material_light_volumes() {
        use crate::gpu_particle::light_volume_gpu::LevelPart;
        use crate::effects::tracers_halo4::H4LevelStrip;
        use crate::effects::tracers_halo4::H4PlacedStrip;
        let Some((level, source)) = kit_level(GameId::Halo4, "levels\\firefight\\ff87_chopperbowl\\ff87_chopperbowl") else { return };
        let mut loader = EffectSceneryLoader::new(&source, GameId::Halo4);
        let parts = loader.effect_parts(&level, STILL_TIME);
        let volumes: Vec<_> = parts
            .into_iter()
            .filter_map(|(_, part)| match part {
                LevelPart::Volume(volume) => Some(volume),
                _ => None,
            })
            .collect();
        println!("ff87_chopperbowl: {} light volumes", volumes.len());
        assert!(volumes.len() >= 4, "the watchtowers' lifts start light volumes");
        use crate::gpu_particle::light_volume_gpu_halo4::H4LightVolume as _;
        assert!(volumes.iter().all(|volume| volume.at.h4_material().is_some()), "each draws through its Halo 4 material");
        let mut drawn = 0;
        for volume in volumes {
            let origin = volume.origin();
            let frame = view_frame_of(&behind(origin).view([640, 360]));
            let placed = H4PlacedStrip { strip: H4LevelStrip::Volume(volume.at.clone()), to_world: volume.to_world, values: volume.values.clone(), time: STILL_TIME };
            let Some(draw) = placed.draw(&frame, STILL_TIME) else { continue };
            drawn += 1;
            let first = [0, 1, 2].map(|at| f32::from_bits(draw.states[0][at]));
            let near = |p: [f32; 3]| (0..3).map(|k| (p[k] - origin[k]).powi(2)).sum::<f32>().sqrt();
            assert!(near(first) < 30.0, "a profile stands by its lift: {first:?} from {origin:?}");
            let local = H4PlacedStrip { to_world: blam_sim::math::bounds::IDENTITY_TRANSFORM, ..placed };
            let at_origin = local.draw(&local_frame(&volume.to_world, &frame), STILL_TIME).expect("the same draw in its own space");
            let own = [0, 1, 2].map(|at| f32::from_bits(at_origin.states[0][at]));
            let from_origin = own.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(from_origin < 30.0, "in its own space it stands by the object's origin: {own:?}");
            assert!((0..3).any(|k| (own[k] - first[k]).abs() > 1.0), "control: the world place is not the object's own: {own:?} {first:?}");
        }
        assert!(drawn > 0, "some lift's volume draws");
    }

    /// With `BLAM_TEST_H3EK` (FX-AUDIT): a Halo 3 collider's step meets the
    /// level as `update_particles_collider`'s `collision_test_vector` does.
    /// From a metre above each of s3d_turf's respawn points, a step three
    /// units down meets a floor it can stand on, in the set's own space
    /// (placed off the identity); control: the same step pointed up meets
    /// nothing within half a unit.
    #[test]
    fn halo3_colliders_meet_the_level() {
        use blam_sim::effects::particles::ParticleSurface;
        let Some((level, _source)) = kit_level(GameId::Halo3, "levels\\multi\\s3d_turf\\s3d_turf") else { return };
        let collision = Arc::new(level.collision.clone());
        // A set two units east of the world: its space is the world's moved.
        let to_world = { let mut m = IDENTITY_TRANSFORM; m[9] = 2.0; m };
        let surface = LevelSurface::new(Arc::clone(&collision), level.active, to_world);
        let points: Vec<[f32; 3]> = level.scenario.placements.iter()
            .filter(|p| p.definition.as_ref().is_some_and(|d| d.path.ends_with("respawn_point")))
            .map(|p| [p.position.x - 2.0, p.position.y, p.position.z + 1.0])
            .take(8)
            .collect();
        assert!(!points.is_empty(), "s3d_turf has respawn points");
        let mut floors = 0;
        for from in &points {
            if let Some(hit) = surface.first_hit(*from, [0.0, 0.0, -3.0]) {
                assert!((hit.point[0] - from[0]).abs() < 1e-3, "the hit is in the set's space: {hit:?} from {from:?}");
                assert!(hit.point[2] < from[2] && hit.point[2] > from[2] - 3.0);
                if hit.world_up > 0.8 { floors += 1; }
            }
            assert!(surface.first_hit(*from, [0.0, 0.0, 0.5]).is_none(), "control: nothing above {from:?}");
        }
        assert!(floors * 2 >= points.len(), "most respawn points stand on a floor ({floors} of {})", points.len());
    }
}
