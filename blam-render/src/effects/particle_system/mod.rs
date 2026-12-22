//! A placed set of particle systems: the GL preview's own systems (read by
//! `particles::read_particles` or the object preview's load), run by its own
//! `ParticleField` (`effects_frame_advance`'s fixed steps, the pre-roll, the
//! seeds), and turned into world-space quads for a view by its own
//! `ParticleField::vertices`. Nothing here re-implements the simulation; it
//! places it.
//!
//! The systems live in their object's space, at rest (no pose): a set's
//! `transform` takes that space to the world. The view is taken into the
//! object's space for the quads (billboards face the camera there), and the
//! corners are carried back out. A set at the identity is left untouched, so
//! an object view draws exactly the corners the GL preview draws.

use std::collections::HashMap;
use std::sync::Arc;
use blam_sim::render::render_view::ViewFrame;
use blam_sim::render::render_view::view_frame_of;
use blam_sim::effects::effects::EffectOnsets;
use blam_sim::effects::effects::projectiles::SetFlight;
use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::objects::object_functions::live::EffectValues;
use blam_sim::render::render_view::View;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::matrix_math::affine_inverse;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::length;
use blam_tags::math::matrix_math::max_axis_scale;
use blam_tags::math::real_math::unit_or_unchanged;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::matrix_math::transform_vector;
use blam_tags::math::matrix_math::translation;
use blam_sim::sky_atm::atmosphere::{AtmosphereConstants, compute_scattering};
use blam_tags::render_method::AlphaBlendMode;
use blam_sim::effects::particles::FieldWorld;
use blam_sim::effects::particles::ParticleCorner;
use blam_sim::effects::particles::ParticleDraw;
use blam_sim::effects::particles::ParticleField;
use blam_sim::effects::particles::ParticleLook;
use blam_sim::effects::particles::ParticleSystem;
use blam_sim::effects::particles::particle_exposure;
use blam_sim::effects::particles::SimFrame;
use blam_sim::effects::particles::SpriteShader;
use blam_sim::effects::particles::lod_amount;

/// Where a still sees each set from, off its place, unless its systems'
/// LOD bands want nearer ([`still_eye_for`]): a system's level of detail is
/// nothing at its own place (`lod_amount`: at or inside `LOD in distance`, 0
/// when unset) and past `LOD out distance` (20 wu unset), and whole between
/// `in + feather in` (1 wu unset) and `out − feather out` (15 wu unset).
/// Five units up sits inside that band for unset LODs. (A set that follows
/// the camera, the weather, sits at the eye, where the engine's own reading
/// is not traced: `[inferred]` whole.)
pub const STILL_EYE_OFFSET: [f32; 3] = [0.0, 0.0, 5.0];

/// How far up from its place a still sees `systems` from
/// ([`STILL_EYE_OFFSET`]), so the still shows each whole: five units where
/// every system is whole there, else the middle of where all their whole
/// bands meet, else the middle of the one band that leaves the most detail
/// in all (summed `lod_amount`). A system's emission stops at a level of
/// detail of nothing (`with_lod`), so a system whose band ends short of
/// five units (Halo 3 cyberdyne's lift sparks,
/// `fx\particles\energy\spark_ember`: out 5, feather 3) would never start
/// in a still seen from five units; the game, from the lift's floor, draws
/// them.
pub fn still_eye_for(systems: &[Arc<ParticleSystem>]) -> [f32; 3] {
    let bands: Vec<[f32; 4]> = systems.iter().filter_map(|system| system.lod_band()).collect();
    let whole = |[near, far, feather_in, feather_out]: [f32; 4]| (near + feather_in, far - feather_out);
    let mut candidates = vec![STILL_EYE_OFFSET[2]];
    if !bands.is_empty() {
        let (low, high) = bands.iter().map(|&band| whole(band)).fold((f32::MIN, f32::MAX), |(a, b), (low, high)| (a.max(low), b.min(high)));
        if low <= high {
            candidates.push((low + high) * 0.5);
        }
        candidates.extend(bands.iter().map(|&band| {
            let (low, high) = whole(band);
            (low + high) * 0.5
        }));
    }
    let detail = |distance: f32| bands.iter().map(|&band| lod_amount(Some(band), distance)).sum::<f32>();
    let mut best = (STILL_EYE_OFFSET[2], detail(STILL_EYE_OFFSET[2]));
    for distance in candidates.into_iter().skip(1).filter(|d| d.is_finite() && *d > 0.0) {
        let amount = detail(distance);
        if amount > best.1 + 1e-6 {
            best = (distance, amount);
        }
    }
    [0.0, 0.0, best.0]
}

/// The ten lighting constants of the default light probe
/// (`c_geometry_sampler::m_default_lightprobe_sample` through
/// `calculate_and_set_ravi_constants_internal`): what the GL preview lights
/// every particle with (`gen3_lighting_constants`, the probe of an object
/// with no level around it). A level whose particle lighting is not traced
/// (Reach's, Halo 2's) takes it: `[inferred]` the GL preview's reading.
pub fn default_probe_lighting() -> [[f32; 4]; 10] {
    use blam_sim::geometry::geometry_sampling::{DEFAULT_LIGHTPROBE, Sh9Light};
    use blam_sim::geometry::lightprobe_definitions::Sh9Rgb;
    let probe = Sh9Light { sh: Sh9Rgb(DEFAULT_LIGHTPROBE), ..Sh9Light::default() };
    blam_sim::render::render_objects_static_lighting::ravi_constants(&probe, 1.0)
}

/// The world's axes in the space `transform` places in the world
/// ([`FieldWorld`]): its inverse's turn of each.
pub fn field_world_of(transform: &[f32; 12]) -> FieldWorld {
    if *transform == IDENTITY_TRANSFORM {
        return FieldWorld::default();
    }
    let inverse = affine_inverse(transform);
    FieldWorld::of_axes([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|axis| transform_vector(&inverse, axis)))
}

/// `particle_render.hlsl`'s `fog` `on`, for a corner in the world seen from
/// `eye`: `compute_scattering(Camera_Position, position)`, then
/// `m_color.xyz *= extinction` and `m_color_add += inscatter * v_exposure.x`
/// (`exposure`). The vertex's lighting multiplies `m_color` afterwards, which
/// the corner's colour already holds; a product is the same either way.
pub fn fog_corner(atmosphere: &AtmosphereConstants, eye: [f32; 3], exposure: f32, corner: &mut ParticleCorner) {
    let (extinction, inscatter) = compute_scattering(atmosphere, eye, corner.place);
    for k in 0..3 {
        corner.color[k] *= extinction[k];
        corner.add[k] += inscatter[k] * exposure;
    }
}

/// What a Halo 3 look's corners, built at the object preview's fixed
/// exposure (`particle_exposure`), are scaled by to stand at the view's:
/// `default_vs` multiplies by `V_ILLUM_EXPOSURE` under `additive` and
/// `add_src_times_srcalpha` (`BLEND_MODE_SELF_ILLUM`), by `v_exposure.x`
/// otherwise, and by nothing under `multiply`. Reach's, Halo 2's and
/// unexposed looks keep theirs.
pub fn view_exposure_scale(look: &ParticleLook, [exposure, illum]: [f32; 2]) -> f32 {
    if !look.exposed || look.later_look || look.shader.blend == AlphaBlendMode::Multiply {
        return 1.0;
    }
    let fixed = particle_exposure(look.shader.blend, look.exposed, look.later_look, 0.0);
    let wanted = if matches!(look.shader.blend, AlphaBlendMode::Additive | AlphaBlendMode::AddSrcTimesSrcAlpha) { illum } else { exposure };
    wanted / fixed
}

/// One system's quads this view: its index in the set, how far it sorts
/// (`ParticleField::distance`, `add_element`'s sort bias included), and its
/// triangle list in the world.
#[derive(Debug, Clone)]
pub struct SystemQuads {
    pub system: usize,
    pub distance: f32,
    pub corners: Vec<ParticleCorner>,
}

impl SystemQuads {
    #[cfg(any(test, feature = "test-support"))]
    pub fn corner_count(&self) -> usize {
        self.corners.len()
    }
}

/// A set of systems placed in the world (module doc).
pub struct ParticleSet {
    /// What it is, for notes: the effect or object and placement.
    pub name: String,
    systems: Vec<Arc<ParticleSystem>>,
    field: ParticleField,
    onsets: EffectOnsets,
    /// The systems' space to the world.
    pub transform: [f32; 12],
    /// The level object it belongs to, if any (`Level::objects` index), for
    /// the compose to light it.
    pub object: Option<u32>,
    /// The ten lighting constants lit looks read (`ravi_constants` of the
    /// placement's probe; the GL preview's `gen3_lighting_constants`).
    pub lighting: [[f32; 4]; 10],
    /// The placement's lighting sample's diffuse (blam-sim
    /// `ObjectLight::diffuse`), for `tint from diffuse texture`; the default
    /// sample's 0 where no level lights it.
    pub diffuse: [f32; 3],
    /// Halo 2: the placement's radiosity sample's lightmap and diffuse
    /// colours (blam-sim `Halo2Radiosity`), which make the lit systems'
    /// colour (`particles::h2_system_color`); the effect's initial grey
    /// (`0x808080`, `sub_7CCFB0`) where no level lights it.
    pub h2_radiosity: [[f32; 3]; 2],
    /// Reach's exposure stops: the view's in a level
    /// ([`SetFeed::set_exposure_stops`](crate::effects::effects::SetFeed::set_exposure_stops)),
    /// the area screen effects' in the object preview.
    pub stops: f32,
    /// Where particles land, in the systems' space (`particle_ground`).
    pub ground: f32,
    /// A level's structure in the systems' space, which world systems'
    /// colliders meet in place of `ground` (FX-AUDIT); none in the preview.
    pub surface: Option<Arc<dyn blam_sim::effects::particles::ParticleSurface>>,
    /// Each owner's function values (`function_values_of_object`); none at rest.
    pub values: HashMap<u8, FunctionValues>,
    /// What owner 0's values move with, in a level ([`Self::follow`]).
    follows: Option<EffectValues>,
    /// The pose the systems' markers ride on, where there is one.
    pub bones: Option<Arc<Vec<[f32; 4]>>>,
    /// The load the field runs for: another starts it again.
    pub load: u64,
    /// Attached to the camera, as `effect_new_weather` attaches weather:
    /// placed at the eye each refresh.
    pub follows_camera: bool,
    /// What a camera-attached set's `gpu occlusion` weather hides under
    /// ([`blam_sim::effects::weather_particle_systems::OcclusionMap`]); `None` shelters nothing.
    pub shelter: Option<Arc<blam_sim::effects::weather_particle_systems::WeatherShelter>>,
    /// Where [`Self::advance_still`] sees it from, off its place
    /// ([`still_eye_for`] its systems).
    pub still_eye: [f32; 3],
    /// The view's atmosphere constants (`v_atmosphere_constant_*`), which a
    /// system whose shader fogs (`SpriteShader::fog`) is drawn through;
    /// none draws it unfogged.
    pub atmosphere: Option<AtmosphereConstants>,
    /// The view's `v_exposure.x` and `V_ILLUM_EXPOSURE` (`v_alt_exposure.y`)
    /// from its camera fx, which Halo 3's particle vertices are exposed at
    /// (`particle_render.hlsl`); none keeps the object preview's fixed
    /// exposure the corners are built at.
    pub exposure: Option<[f32; 2]>,
    /// Reach's particle fog for the view (the fog table's LUT constants, fog
    /// light and exposure), which its fogging looks' vertices take on the
    /// card; none draws them unfogged.
    pub reach_fog: Option<crate::effects::particle_emitter::ReachParticleFog>,
    /// Halo 2's particle fog for the view (c12..c15), which every look's
    /// alpha takes on the card; none draws them unfogged.
    pub h2_fog: Option<crate::effects::particle_emitter::H2ParticleFog>,
    /// Which systems draw, by index ([`Self::set_shown`]); empty draws all.
    shown: Vec<bool>,
    time: f32,
    /// A projectile's own effect's systems (PROJ): which flights it shows
    /// and the one it last ran ([`SetFlight`]).
    flight: Option<SetFlight>,
}

/// The render camera a view's collision heap scores by
/// (`particles::collision_heap`): its eye and forward, its vertical field of
/// view (from the projection), and `field_of_view_scale` as the decorators
/// take it (`camera_fov_scale`).
pub fn heap_camera_of(view: &View) -> blam_sim::effects::particles::collision_heap::HeapCamera {
    let py = view.projection[1][1].abs();
    blam_sim::effects::particles::collision_heap::HeapCamera {
        position: view.position,
        forward: unit_or_unchanged(view.forward),
        vertical_fov: if py > 0.0 { 2.0 * (1.0 / py).atan() } else { std::f32::consts::FRAC_PI_2 },
        fov_scale: crate::decorators::decorators::camera_fov_scale(view),
    }
}

/// How long one lockstep frame is: the fields' pre-roll frame.
pub const LOCKSTEP_FRAME: f32 = 1.0 / 60.0;

/// Every set of a level view run to `time` together, a frame at a time,
/// with `heap` (REACH-FX-AUDIT, Reach and Halo 4): each frame begins the
/// heap (`frame_advance_all` flags last frame's picks and clears it), then
/// steps every set one frame, so every collider's scores are in before the
/// next frame picks. Sets not yet run together start a pre-roll short of
/// `time` with no pre-roll of their own; sets already in step carry on from
/// where they are (a time behind them starts them all again). `eye` picks
/// the systems' level of detail as [`ParticleSet::advance_to`]'s does;
/// `None` sees each set from its still eye ([`ParticleSet::advance_still`]),
/// as the level's still picture is run. The heap scores from `view` either
/// way.
pub fn advance_sets_lockstep(sets: &mut [&mut ParticleSet], heap: &blam_sim::effects::particles::collision_heap::CollisionHeap, time: f32, view: &View, eye: Option<[f32; 3]>) {
    use blam_sim::effects::particles::PRE_ROLL;
    if sets.is_empty() {
        return;
    }
    let camera = heap_camera_of(view);
    let eye_of = |set: &ParticleSet| eye.unwrap_or_else(|| set.still_eye_point());
    let together = sets.iter().all(|set| set.field.no_pre_roll && set.time <= time && set.time > time - PRE_ROLL && set.time == sets[0].time);
    let mut now = if together {
        sets[0].time
    } else {
        let start = time - PRE_ROLL;
        for set in sets.iter_mut() {
            set.field.no_pre_roll = true;
            // A time behind where its field ran (or none run) starts it
            // again, at `start`, with nothing stepped.
            let eye = eye_of(set);
            set.advance_to(start, eye);
        }
        start
    };
    while now < time {
        let next = (now + LOCKSTEP_FRAME).min(time);
        heap.begin_frame(camera);
        for set in sets.iter_mut() {
            let eye = eye_of(set);
            set.advance_to(next, eye);
        }
        now = next;
    }
}

impl ParticleSet {
    /// `systems` placed by `transform`, not yet run.
    pub fn new(name: String, systems: Vec<Arc<ParticleSystem>>, transform: [f32; 12]) -> Self {
        let still_eye = still_eye_for(&systems);
        Self {
            name,
            systems,
            field: ParticleField::default(),
            onsets: EffectOnsets::default(),
            transform,
            object: None,
            lighting: [[0.0; 4]; 10],
            diffuse: [0.0; 3],
            h2_radiosity: [[0.5; 3]; 2],
            stops: 0.0,
            ground: 0.0,
            surface: None,
            values: HashMap::new(),
            follows: None,
            bones: None,
            load: 0,
            follows_camera: false,
            shelter: None,
            still_eye,
            atmosphere: None,
            exposure: None,
            reach_fog: None,
            h2_fog: None,
            shown: Vec::new(),
            time: 0.0,
            flight: None,
        }
    }

    /// Which systems draw, by index (an object's `FeatureShown` list for
    /// `particles`): a system on a marker of a permutation the object does
    /// not show still runs but draws nothing, as the GL preview's
    /// `draw_system` skipped it (`object_get_markers_by_string_id` finds only
    /// the shown permutations' markers). Empty, or short, draws the rest.
    pub fn set_shown(&mut self, shown: &[bool]) {
        if self.shown != shown {
            self.shown = shown.to_vec();
        }
    }

    /// Whether system `index` draws ([`Self::set_shown`]).
    pub fn drawn(&self, index: usize) -> bool {
        self.shown.get(index).copied().unwrap_or(true)
    }

    /// Each owner's function values as `frame` has them, for the systems'
    /// next advance: what a play (an event function pulsed by the panel's
    /// Effects card) or a slider sets reaches the field only through these,
    /// so every bake takes them (a set's values taken once when it was
    /// built hold the object at rest).
    pub fn take_values(&mut self, frame: &crate::render::render::ModelGpuFrame) {
        let mut values = HashMap::new();
        for system in &self.systems {
            if !values.contains_key(&system.object)
                && let Some(of) = frame.function_values_of_object(system.object)
            {
                values.insert(system.object, of.clone());
            }
        }
        self.values = values;
    }

    /// Read the function values of a level object, owner 0, from `values`:
    /// as each advance's time has them, where they move.
    pub fn follow(&mut self, values: EffectValues) {
        match values {
            EffectValues::Still(values) => {
                self.values.insert(0, Arc::unwrap_or_clone(values));
            }
            EffectValues::Live(..) => self.follows = Some(values),
        }
    }

    pub fn systems(&self) -> &[Arc<ParticleSystem>] {
        &self.systems
    }

    /// Each system's look's shader, in system order.
    pub fn looks(&self) -> Vec<Arc<SpriteShader>> {
        self.systems.iter().map(|system| Arc::clone(&system.look.shader)).collect()
    }

    /// The particles that carry `strip` (`ParticleField::tracks_of`): id and
    /// place, in the set's space.
    pub fn strip_tracks(&self, strip: &Arc<blam_sim::effects::strips::Gen3StripAt>) -> Vec<(u64, [f32; 3])> {
        self.field.tracks_of(&self.systems, strip).into_iter().map(|track| (track.id, track.place)).collect()
    }

    /// Whether system `index` draws through a material of its own (Halo 4's
    /// particle materials), which this renderer's quads do not.
    /// The `index`-th system.
    #[cfg(any(test, feature = "test-support"))]
    pub fn system(&self, index: usize) -> &ParticleSystem {
        &self.systems[index]
    }

    pub fn own_material(&self, index: usize) -> bool {
        self.systems.get(index).is_some_and(|system| system.look.material.is_some())
    }

    pub fn len(&self) -> usize {
        self.systems.len()
    }

    /// Whether it holds none ([`Self::len`] is zero).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The time it was last run to.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// How many particles system `index` holds.
    pub fn particle_count(&self, index: usize) -> usize {
        self.field.particle_count(index)
    }

    /// A camera-attached set (`follows_camera`, the weather) brought to
    /// `view`: its space moved to the eye with every world system's
    /// particles left where they were in the world, then each weather
    /// system's wrapped into its tile around the view
    /// ([`blam_sim::effects::weather_particle_systems::WeatherTile`]). The game wraps on every update
    /// from the camera of that frame; here on every new view, which is the
    /// same picture for a view that holds still, and turning or moving
    /// carries only the flakes the box leaves.
    pub fn follow_camera(&mut self, view: &View) {
        use blam_sim::effects::weather_particle_systems::OcclusionMap;
        use blam_sim::effects::weather_particle_systems::TileLens;
        use blam_sim::effects::weather_particle_systems::WeatherTile;
        let frame = view_frame_of(view);
        let from = self.origin();
        let shift: [f32; 3] = std::array::from_fn(|k| from[k] - frame.eye[k]);
        self.transform = translation(frame.eye);
        let lens = TileLens::of(view);
        let systems = &self.systems;
        for (index, system) in systems.iter().enumerate() {
            let tile = system.weather_tile().map(|band| WeatherTile::new([0.0; 3], frame.forward, frame.up, band, lens));
            if tile.is_none() && shift == [0.0; 3] {
                continue;
            }
            // Only a world system's particles stand in the world.
            if !system.is_world() {
                continue;
            }
            self.field.move_particles(index, |p| {
                let moved = std::array::from_fn(|k| p[k] + shift[k]);
                tile.map_or(moved, |tile| tile.wrap(moved))
            });
        }
        // `update_particle_state_collision`, after the tiling: each
        // occluding weather system's particles hidden under the map around
        // the camera, whose box is as wide as the widest of them wants.
        let Some(shelter) = self.shelter.as_deref() else { return };
        let occluding: Vec<(usize, f32)> = systems
            .iter()
            .enumerate()
            .filter(|(_, system)| system.weather_occluded() && system.is_world())
            .filter_map(|(index, system)| system.weather_tile().map(|[_, far]| (index, far)))
            .collect();
        let Some(widest) = occluding.iter().map(|&(_, far)| far * 1.5).reduce(f32::max) else { return };
        let mut map = OcclusionMap::new(shelter, frame.eye, widest);
        for &(index, _) in &occluding {
            self.field.shelter_particles(index, |p| map.sheltered(std::array::from_fn(|k| p[k] + frame.eye[k])));
        }
    }

    /// Where its systems' space starts, in the world.
    pub fn origin(&self) -> [f32; 3] {
        [self.transform[9], self.transform[10], self.transform[11]]
    }

    /// `view` (world space) in the systems' space.
    fn local_view(&self, view: &ViewFrame) -> ViewFrame {
        if self.transform == IDENTITY_TRANSFORM {
            return *view;
        }
        let inverse = affine_inverse(&self.transform);
        let turn = |v: [f32; 3]| unit_or_unchanged(transform_vector(&inverse, v));
        ViewFrame { eye: transform_point(&inverse, view.eye), forward: turn(view.forward), right: turn(view.right), up: turn(view.up) }
    }

    /// Run everything to `time` (seconds) as seen from `eye` (world space;
    /// the eye picks each system's level of detail), a frame at a time as
    /// the GL preview runs it: a fresh set starts a pre-roll short of `time`;
    /// a time before the last starts afresh.
    pub fn advance_to(&mut self, time: f32, eye: [f32; 3]) {
        let local = if self.transform == IDENTITY_TRANSFORM { eye } else { transform_point(&affine_inverse(&self.transform), eye) };
        if self.flight.is_some() {
            self.advance_flight(time, local);
            return;
        }
        if let Some(follows) = &self.follows {
            let values = follows.follow(&mut self.onsets, time);
            self.values.insert(0, Arc::unwrap_or_clone(values));
        }
        // The systems run in the placement's space; a world system's gravity
        // and self-acceleration are the world's (`FieldWorld`).
        self.field.world = field_world_of(&self.transform);
        self.field.surface = self.surface.clone();
        let values = &self.values;
        let bones = self.bones.as_deref().map(Vec::as_slice);
        self.field.advance(&self.systems, |object| values.get(&object), &mut self.onsets, SimFrame { bones, eye: local, time, load: self.load }, self.ground);
        self.time = time;
    }

    /// A projectile's set ([`SetFlight`]) to `time`: the flight its slot
    /// shows then, run on the flight's own clock from when it was fired,
    /// its systems on the flight's pose; a new flight starts the field again.
    fn advance_flight(&mut self, time: f32, eye: [f32; 3]) {
        use blam_sim::effects::effects::projectiles::FlightPose;
        let Some(flight) = self.flight.as_mut() else { return };
        flight.current = flight.at(time);
        self.time = time;
        let Some((index, shown)) = flight.current.clone() else { return };
        self.field.world = field_world_of(&self.transform);
        self.field.surface = self.surface.clone();
        self.field.mover = Some(Arc::new(FlightPose(shown.clone())));
        let values = &self.values;
        let load = self.load ^ ((index as u64 + 1) << 40);
        self.field.advance(&self.systems, |object| values.get(&object), &mut self.onsets, SimFrame { bones: None, eye, time: time - shown.fired, load }, self.ground);
    }

    /// The clock its systems run and draw on, and their pose now: the
    /// level's and its bones, or a projectile's own from its firing.
    fn clock(&self) -> (f32, Option<Arc<Vec<[f32; 4]>>>) {
        match &self.flight {
            Some(flight) => match &flight.current {
                Some((_, shown)) => (self.time - shown.fired, shown.bones_at(self.time).map(Arc::new)),
                None => (self.time, None),
            },
            None => (self.time, self.bones.clone()),
        }
    }

    /// The same set following `flight` ([`SetFlight`]).
    pub fn with_flight(mut self, flight: SetFlight) -> Self {
        self.flight = Some(flight);
        self
    }

    /// The view just drawn (world space, `View::frustum`'s outward planes),
    /// which the next advance's pulses read as `c_particle_emitter::submit`'s
    /// visibility flags are read the frame after (`particles::sim`'s
    /// `onscreen`); `None` forgets it (every location on the screen).
    pub fn set_drawn_view(&mut self, planes: Option<&[[f32; 4]]>) {
        self.field.seen = planes.map(|planes| planes.iter().map(|plane| local_plane(&self.transform, *plane)).collect());
    }

    /// The current performance throttle's particle terms (`ParticleThrottle`).
    pub fn set_throttle(&mut self, throttle: blam_sim::effects::particles::ParticleThrottle) {
        self.field.throttle = throttle;
    }

    /// The observer's field-of-view scale for the LOD distance
    /// (`FieldOfViewScale`), from the view the next advance runs for.
    pub fn set_field_of_view(&mut self, scale: blam_sim::effects::particles::FieldOfViewScale) {
        self.field.field_of_view = scale;
    }

    /// Start a level set with the throttle used by its first location advance.
    pub(crate) fn pre_roll(&mut self, time: f32, eye: Option<[f32; 3]>, throttle: blam_sim::effects::particles::ParticleThrottle) {
        self.set_throttle(throttle);
        match eye {
            Some(eye) => self.advance_to(time, eye),
            None => self.advance_still(time),
        }
    }

    /// Run everything to `time` seen from `still_eye` off its place (whole
    /// detail for unset LODs).
    pub fn advance_still(&mut self, time: f32) {
        let eye = self.still_eye_point();
        self.advance_to(time, eye);
    }

    /// The world point [`Self::advance_still`] sees it from.
    pub fn still_eye_point(&self) -> [f32; 3] {
        let origin = self.origin();
        std::array::from_fn(|k| origin[k] + self.still_eye[k])
    }

    /// Where system `index` sorts from in the world, and its sort offset:
    /// `ParticleField::distance` is `forward · (origin − eye) − bias` (the
    /// system's place, or its first run's, and `sort bias × 0.05`), so it
    /// read along each axis both ways gives the place (half the difference)
    /// and the bias (minus half the sum). The executor's `z_sort` is
    /// `−forward · (point − eye) − offset`, so the offset is minus the bias.
    /// Both at the scale the placement gives.
    pub fn sort_place(&self, index: usize) -> ([f32; 3], f32) {
        let Some(system) = self.systems.get(index) else {
            return (self.origin(), 0.0);
        };
        let (_, posed) = self.clock();
        let bones = posed.as_deref().map(Vec::as_slice);
        let along = |axis: usize, sign: f32| {
            let mut forward = [0.0; 3];
            forward[axis] = sign;
            let view = ViewFrame { eye: [0.0; 3], forward, right: [0.0; 3], up: [0.0; 3] };
            self.field.distance(index, system, bones, &view)
        };
        let mut place = [0.0; 3];
        let mut bias = 0.0;
        for (axis, value) in place.iter_mut().enumerate() {
            let (ahead, behind) = (along(axis, 1.0), along(axis, -1.0));
            *value = (ahead - behind) * 0.5;
            bias = -(ahead + behind) * 0.5;
        }
        (transform_point(&self.transform, place), -bias * max_axis_scale(&self.transform))
    }

    /// Halo 2: system `index`'s location bounding sphere in the world, as the
    /// game leaves it after the last advance
    /// ([`ParticleField::h2_location_sphere`]); what its cluster's volumes
    /// or the view test as it is submitted. None for no such system.
    pub fn h2_location_sphere(&self, index: usize) -> Option<blam_tags::math::real_math::BoundingSphere> {
        let system = self.systems.get(index)?;
        let (_, posed) = self.clock();
        let bones = posed.as_deref().map(Vec::as_slice);
        let (center, radius) = self.field.h2_location_sphere(index, system, bones, |point| transform_point(&self.transform, point))?;
        Some(blam_tags::math::real_math::BoundingSphere { center, radius })
    }

    /// Every system's quads for `view` (world space), in system order, as
    /// `draw_particle_system` builds them: hidden systems and those with a
    /// material of their own give none.
    pub fn quads(&mut self, view: &ViewFrame) -> Vec<SystemQuads> {
        let mut out = Vec::with_capacity(self.systems.len());
        self.each_quad(view, true, |quad| out.push(quad));
        out
    }

    /// Send each system's corners to the level feed as soon as they are
    /// ready. The feed only needs the storage bytes; sorting uses
    /// [`Self::sort_place`] separately.
    pub(super) fn each_quad(&mut self, view: &ViewFrame, sort_distance: bool, mut emit: impl FnMut(SystemQuads)) {
        let local = self.local_view(view);
        let identity = self.transform == IDENTITY_TRANSFORM;
        let (clock, posed) = self.clock();
        let bones = posed.as_deref().map(Vec::as_slice);
        let sort_scale = if sort_distance && !identity { max_axis_scale(&self.transform) } else { 1.0 };
        for (index, system) in self.systems.iter().enumerate() {
            if system.look.material.is_some() || !self.shown.get(index).copied().unwrap_or(true) {
                emit(SystemQuads { system: index, distance: 0.0, corners: Vec::new() });
                continue;
            }
            let values = self.values.get(&system.object);
            let onset = self.onsets.of(system.object, system.scale_name(), values, clock);
            let draw = ParticleDraw { values, bones, view: &local, lighting: &self.lighting, time: clock, onset, stops: self.stops, diffuse: self.diffuse };
            let mut corners = self.field.vertices(index, system, draw);
            // Halo 2's lit particles (`add_particle`): twice the system's
            // colour, clamped.
            if system.look.h2_lighting.iter().any(|&on| on) {
                let tint = blam_sim::effects::particles::h2_system_color(system.look.h2_lighting, self.h2_radiosity[0], self.h2_radiosity[1]);
                for corner in &mut corners {
                    for k in 0..3 {
                        corner.color[k] = (corner.color[k] * 2.0 * tint[k]).clamp(0.0, 1.0);
                    }
                }
            }
            // The sort distance is the local one scaled back to the world's
            // (a placement turns and scales uniformly).
            let distance = if sort_distance { self.field.distance(index, system, bones, &local) * sort_scale } else { 0.0 };
            if !identity {
                for corner in &mut corners {
                    place_corner(&self.transform, corner);
                }
            }
            let look = &system.look;
            if let Some(exposure) = self.exposure {
                let scale = view_exposure_scale(look, exposure);
                if scale != 1.0 {
                    for corner in &mut corners {
                        corner.color[..3].iter_mut().for_each(|channel| *channel *= scale);
                    }
                }
            }
            if let Some(atmosphere) = self.atmosphere.as_ref().filter(|_| look.shader.fog) {
                // `inscatter * v_exposure.x`, whatever the blend.
                let exposure = match self.exposure {
                    Some([exposure, _]) if look.exposed && !look.later_look => exposure,
                    _ => particle_exposure(AlphaBlendMode::AlphaBlend, look.exposed, look.later_look, self.stops),
                };
                for corner in &mut corners {
                    fog_corner(atmosphere, view.eye, exposure, corner);
                }
            }
            emit(SystemQuads { system: index, distance, corners });
        }
    }

    /// System `index`'s live emitters for `view` (world space), as the GL
    /// preview reads them for a material of its own (`H4Game`'s
    /// `Gen3Sprite::System` arm: `ParticleField::live_emitters` with the
    /// owner's values, the pose, the view, the time and the onset), in the
    /// systems' space (the caller carries `to_world` out by `transform`).
    pub fn live_emitters(&mut self, index: usize, view: &ViewFrame) -> Vec<blam_sim::effects::particles::LiveEmitter> {
        let Some(system) = self.systems.get(index).filter(|_| self.drawn(index)) else { return Vec::new() };
        let local = self.local_view(view);
        let values = self.values.get(&system.object);
        let (clock, posed) = self.clock();
        let onset = self.onsets.of(system.object, system.scale_name(), values, clock);
        let bones = posed.as_deref().map(Vec::as_slice);
        let at = blam_sim::effects::particles::LiveFrame { values, bones, view: &local, time: clock, onset };
        self.field.live_emitters(index, system, at)
    }
}

/// A world plane `(n, d)` (`n·p − d`, outward) in the space `transform`
/// carries into the world: `(Aᵀn, d − n·t)` over `|Aᵀn|`, so distances come
/// out in that space's units.
fn local_plane(transform: &[f32; 12], plane: [f32; 4]) -> [f32; 4] {
    let n = [plane[0], plane[1], plane[2]];
    let column = |c: usize| [transform[3 * c], transform[3 * c + 1], transform[3 * c + 2]];
    let local = [dot(column(0), n), dot(column(1), n), dot(column(2), n)];
    let size = length(local).max(1e-12);
    let d = plane[3] - dot(n, [transform[9], transform[10], transform[11]]);
    [local[0] / size, local[1] / size, local[2] / size, d / size]
}

/// `corner` carried from the systems' space to the world by `transform`:
/// its place, its distortion sides (at scale) and its normal (unit length).
fn place_corner(transform: &[f32; 12], corner: &mut ParticleCorner) {
    corner.place = transform_point(transform, corner.place);
    corner.lean = corner.lean.map(|side| transform_vector(transform, side));
    let normal = transform_vector(transform, corner.normal);
    let size = length(normal);
    if size > 0.0 {
        corner.normal = normal.map(|value| value / size);
    }
}

#[cfg(test)]
mod set_tests {
    use super::*;
    use blam_sim::game::game_time::STILL_TIME;
    use blam_tags::math::real_math::cross;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::matrix_math::scale_translation;
    use blam_tags::math::RealPoint3d;

    /// A Halo 3 look's corners, built at the object preview's fixed exposure,
    /// stand at the view's in a level: an `add_src_times_srcalpha` spark at
    /// `V_ILLUM_EXPOSURE`, an alpha-blended steam puff at `v_exposure.x`, a
    /// multiply at neither. s3d_turf's metered view (about 3 stops, render
    /// exposure 5.4) drew its particles eight times too dark against the
    /// level, as grey streaks. Controls: an unexposed (Halo 2) look and a
    /// Reach look keep theirs.
    #[test]
    fn halo3_particles_stand_at_the_views_exposure() {
        use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;
        let look = |blend: AlphaBlendMode, exposed: bool, later: bool| ParticleLook {
            exposed,
            later_look: later,
            shader: Arc::new(SpriteShader::plain(blend)),
            ..ParticleLook::for_test()
        };
        let terms = [5.4, 2.7];
        let spark = view_exposure_scale(&look(AlphaBlendMode::AddSrcTimesSrcAlpha, true, false), terms);
        let steam = view_exposure_scale(&look(AlphaBlendMode::AlphaBlend, true, false), terms);
        assert!((spark * H3_RENDER_EXPOSURE - 2.7).abs() < 1e-5, "the spark at V_ILLUM_EXPOSURE: {spark}");
        assert!((steam * H3_RENDER_EXPOSURE - 5.4).abs() < 1e-5, "the steam at v_exposure.x: {steam}");
        assert_eq!(view_exposure_scale(&look(AlphaBlendMode::Multiply, true, false), terms), 1.0, "a multiply is not exposed");
        assert_eq!(view_exposure_scale(&look(AlphaBlendMode::AlphaBlend, false, false), terms), 1.0, "control: unexposed");
        assert_eq!(view_exposure_scale(&look(AlphaBlendMode::AlphaBlend, true, true), terms), 1.0, "control: Reach's");
    }

    /// `fog` `on` (s3d_turf's steam and smoke): a corner twenty units off
    /// in a haze is dimmed by the extinction and gains the in-scatter at the
    /// exposure, the CPU `compute_scattering` the level's lit passes use;
    /// with the atmosphere disabled (`disable_atmosphere`, constant 1's w
    /// below 0) it is left as it was. Control for the sums: extinction and
    /// in-scatter recomputed here directly.
    #[test]
    fn a_fogged_corner_dims_and_gains_the_inscatter() {
        use blam_sim::sky_atm::atmosphere::{DISABLED, WeightedAtmosphere, atmosphere_constants};
        let haze = atmosphere_constants(&WeightedAtmosphere {
            enabled: true,
            sun_intensity: [2.0, 1.8, 1.5],
            sun_direction: [0.3, 0.2, -0.9],
            max_fog_thickness: 500.0,
            beta_m: [0.004, 0.004, 0.004],
            beta_p: [0.002, 0.003, 0.005],
            beta_m_angular: [0.001; 3],
            beta_p_angular: [0.0005; 3],
            heyey_greenstein: 0.2,
            mie_height: 30.0,
            rayleigh_height: 80.0,
            ..WeightedAtmosphere::default()
        });
        let eye = [0.0, 0.0, 2.0];
        let start = ParticleCorner { place: [20.0, 0.0, 3.0], color: [0.5, 0.6, 0.7, 0.4], ..ParticleCorner::default() };
        let mut fogged = start;
        fog_corner(&haze, eye, 0.75, &mut fogged);
        let (extinction, inscatter) = compute_scattering(&haze, eye, start.place);
        println!("extinction {extinction:?}, inscatter {inscatter:?}");
        for k in 0..3 {
            assert!(extinction[k] < 1.0 && inscatter[k] > 0.0, "the haze fogs channel {k}");
            assert_eq!(fogged.color[k], start.color[k] * extinction[k]);
            assert_eq!(fogged.add[k], inscatter[k] * 0.75);
        }
        assert_eq!(fogged.color[3], start.color[3], "alpha is not fogged");
        let mut clear = start;
        fog_corner(&DISABLED, eye, 0.75, &mut clear);
        assert_eq!((clear.color, clear.add), (start.color, [0.0; 3]), "control: no atmosphere, no fog");
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4)
    }

    /// The free camera's frame: right is forward × world up, up is right ×
    /// forward, all unit and square; a mirrored first row turns right round.
    #[test]
    fn a_views_frame_is_square_and_right_handed() {
        for (yaw, pitch) in [(0.0, 0.0), (0.9, -0.3), (-2.0, 0.6)] {
            let view = FlyingCamera { position: RealPoint3d { x: 3.0, y: -1.0, z: 7.0 }, yaw, pitch, fov_y: 1.0, speed: 1.0 }.view([640, 480]);
            let frame = view_frame_of(&view);
            let right = unit_or_unchanged(cross(frame.forward, [0.0, 0.0, 1.0]));
            assert!(close(frame.right, right), "{yaw} {pitch}: {:?} for {right:?}", frame.right);
            assert!(close(frame.up, cross(right, frame.forward)));
            assert!(frame.up[2] > 0.0, "up points up at a level pitch");
            assert!(close(frame.eye, view.position));
            let mut mirrored = view;
            for column in &mut mirrored.view {
                column[0] = -column[0];
            }
            assert!(!close(view_frame_of(&mirrored).right, frame.right), "the frame reads the view's first row");
        }
    }

    /// A system sorts from its place carried into the world, with no offset
    /// at no sort bias; another placement moves it with the placement.
    #[test]
    fn a_system_sorts_from_its_place_in_the_world() {
        let system = Arc::new(ParticleSystem::for_test(0, "", Vec::new()));
        let mut set = ParticleSet::new("test".to_owned(), vec![system], scale_translation(1.0, [5.0, 6.0, 7.0]));
        let (place, offset) = set.sort_place(0);
        assert!(close(place, [5.0, 6.0, 7.0]), "{place:?}");
        assert!(offset.abs() < 1e-6);
        set.transform = scale_translation(2.0, [-1.0, 0.0, 0.0]);
        assert!(close(set.sort_place(0).0, [-1.0, 0.0, 0.0]));
        assert_eq!(set.sort_place(9).0, set.origin(), "no such system sorts from the origin");
    }

    /// A level object's set reads its functions at each time it is run to:
    /// an effect its scale starts is as old as the scale's last start, after
    /// a rewind too. One that holds still keeps its values.
    #[test]
    fn a_set_follows_its_objects_functions() {
        use blam_sim::objects::object_functions::live::blinking_test_level;
        let set_of = |values: EffectValues| {
            let system = Arc::new(ParticleSystem::for_test(0, "blink", Vec::new()));
            let mut set = ParticleSet::new("test".to_owned(), vec![system], IDENTITY_TRANSFORM);
            set.follow(values);
            set
        };
        let objects = blinking_test_level();
        let object = Arc::clone(objects.live.get(0).expect("its functions move"));
        let mut set = set_of(EffectValues::following(object, &["blink".to_owned()]).expect("it comes on"));
        let moments: [(f32, Option<f32>); 5] = [(2.25, None), (2.75, Some(2.5)), (3.25, None), (3.9, Some(3.5)), (2.75, Some(2.5))];
        for (time, began) in moments {
            set.advance_still(time);
            let values = &set.values[&0];
            assert_eq!(values["blink"] > 0.0, began.is_some(), "at {time}");
            if let Some(began) = began {
                let onset = set.onsets.of(0, "blink", Some(values), time);
                assert!((onset - began).abs() < 0.05, "at {time}: {onset}");
            }
        }
        let mut still = set_of(EffectValues::Still(Arc::new(FunctionValues::from([("blink".to_owned(), 0.5)]))));
        for time in [2.25, 2.75] {
            still.advance_still(time);
            assert_eq!(still.values[&0]["blink"], 0.5, "at {time}");
        }
    }

    /// The default lighting is the GL preview's probe packed as the engine
    /// packs it: the engine's default probe is the preview's, term for
    /// term; the ambient row is its first terms and row 1 is (r3, r1, −r2);
    /// control: a probe of zeros packs to zeros, not to these.
    #[test]
    fn default_lighting_is_the_preview_probe_packed() {
        use blam_sim::render::render_objects_static_lighting::DEFAULT_PROBE;
        let engine = blam_sim::geometry::geometry_sampling::DEFAULT_LIGHTPROBE;
        assert_eq!(engine, DEFAULT_PROBE, "the engine's default probe is the GL preview's");
        let lighting = default_probe_lighting();
        let [r, g, b] = DEFAULT_PROBE;
        assert_eq!(lighting[0], [r[0], g[0], b[0], 0.0]);
        assert_eq!(lighting[1], [r[3], r[1], -r[2], 0.0]);
        assert_eq!(lighting[9][3], b[6] * 3f32.sqrt());
        let zeros = blam_sim::render::render_objects_static_lighting::ravi_constants(&blam_sim::geometry::geometry_sampling::Sh9Light::default(), 1.0);
        assert_ne!(zeros, lighting, "another probe packs otherwise");
    }

    /// A corner carried out keeps its distortion sides at the placement's
    /// scale and its normal unit length.
    #[test]
    fn corners_are_carried_into_the_world() {
        let m = scale_translation(3.0, [1.0, 2.0, 3.0]);
        let mut corner = ParticleCorner { place: [1.0, 0.0, 0.0], normal: [0.0, 0.0, 2.0], lean: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ..ParticleCorner::default() };
        place_corner(&m, &mut corner);
        assert!(close(corner.place, [4.0, 2.0, 3.0]));
        assert!(close(corner.lean[0], [3.0, 0.0, 0.0]));
        assert!(close(corner.normal, [0.0, 0.0, 1.0]));
    }

    /// A still sees a set from five units up while every system is whole
    /// there; a system whose band ends short of five units brings the eye
    /// into the bands' meeting (control: the same systems without that band
    /// stay at five units).
    #[test]
    fn a_still_comes_in_for_a_short_lod_band() {
        let system = |lod: Option<[f32; 4]>| Arc::new(ParticleSystem::for_test(0, "", Vec::new()).with_lod(lod));
        let wide = system(Some([0.0, 20.0, 1.0, 10.0]));
        let short = system(Some([0.0, 5.0, 1.0, 3.0]));
        assert_eq!(still_eye_for(&[Arc::clone(&wide), system(None)]), STILL_EYE_OFFSET, "control: whole at five units");
        let eye = still_eye_for(&[Arc::clone(&wide), Arc::clone(&short)]);
        assert_eq!(eye, [0.0, 0.0, 1.5], "the middle of [1, 2]");
        for band in [&wide, &short] {
            assert_eq!(lod_amount(band.lod_band(), eye[2]), 1.0);
        }
        assert_eq!(lod_amount(short.lod_band(), STILL_EYE_OFFSET[2]), 0.0, "five units is past the short band");
        // Bands that never meet: the eye goes where most detail is left.
        let far = system(Some([10.0, 30.0, 1.0, 1.0]));
        let eye = still_eye_for(&[Arc::clone(&short), Arc::clone(&far), system(Some([10.0, 40.0, 1.0, 1.0]))]);
        assert!(eye[2] > 11.0, "two of three whole: {eye:?}");
    }

    /// F15-LIFT: Halo 3 cyberdyne's air lifts
    /// (`levels\multi\cyberdyne\fx\airlift\airlift`) draw their rising sparks (system 1, `spark_ember`, LOD out 5
    /// feather 3) in a still; control: the same set seen from five units up
    /// starts none.
    #[test]
    fn cyberdyne_lift_sparks_start_in_a_still() {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/cyberdyne/cyberdyne.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::host::test_host().loose_tags(&tags, GameId::Halo3, &definitions);
        let level = level_load(&provider, "levels\\multi\\cyberdyne\\cyberdyne", None, &CreationOptions::default()).expect("cyberdyne loads");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let mut loader = EffectSceneryLoader::new(&crate::host::test_host(), &source, GameId::Halo3);
        let lifts: Vec<ParticleSet> = loader.sets(&level, STILL_TIME, None).into_iter().filter(|set| set.name.to_ascii_lowercase().contains("airlift")).collect();
        assert_eq!(lifts.len(), 2, "two lifts; notes {:?}", loader.notes);
        let sparks = |set: &mut ParticleSet| {
            let origin = set.origin();
            let eye = [origin[0] + 1.5, origin[1] + 0.8, origin[2] + 1.2];
            let forward = unit_or_unchanged([origin[0] - eye[0], origin[1] - eye[1], origin[2] + 1.0 - eye[2]]);
            let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
            let view = ViewFrame { eye, forward, right, up: cross(right, forward) };
            set.quads(&view).into_iter().find(|quads| quads.system == 1).map_or(0, |quads| quads.corner_count())
        };
        for mut set in lifts {
            println!("{}: still eye {:?}", set.name, set.still_eye);
            assert!(set.still_eye[2] < 5.0, "{}: comes in for the sparks", set.name);
            let ours = sparks(&mut set);
            let mut control = ParticleSet::new(set.name.clone(), set.systems.clone(), set.transform);
            control.load = set.load;
            control.still_eye = STILL_EYE_OFFSET;
            control.advance_still(STILL_TIME);
            let theirs = sparks(&mut control);
            println!("{}: spark corners {ours}, from five units {theirs}", set.name);
            assert!(ours > 0, "{}: sparks drawn", set.name);
            assert_eq!(theirs, 0, "{}: control, five units up starts none", set.name);
        }
    }

    /// F15-LIFT, live: a cyberdyne lift set run frame by frame (the level
    /// view's `advance_level`, Animate on) with the eye far (the spawn's
    /// distance) for three seconds and then two units off for three starts
    /// its sparks once the eye is near; control: near the whole time.
    #[test]
    fn cyberdyne_lift_sparks_start_when_the_live_eye_comes_near() {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/cyberdyne/cyberdyne.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::host::test_host().loose_tags(&tags, GameId::Halo3, &definitions);
        let level = level_load(&provider, "levels\\multi\\cyberdyne\\cyberdyne", None, &CreationOptions::default()).expect("cyberdyne loads");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let mut loader = EffectSceneryLoader::new(&crate::host::test_host(), &source, GameId::Halo3);
        let lift = loader.sets(&level, STILL_TIME, None).into_iter().find(|set| set.name.to_ascii_lowercase().contains("airlift")).expect("a lift");
        let origin = lift.origin();
        let near = [-15.63, 11.66, 0.04];
        let far = [origin[0] + 40.0, origin[1], origin[2] + 5.0];
        let sparks = |set: &mut ParticleSet| {
            let forward = unit_or_unchanged([origin[0] - near[0], origin[1] - near[1], origin[2] + 1.0 - near[2]]);
            let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
            let view = ViewFrame { eye: near, forward, right, up: cross(right, forward) };
            set.quads(&view).into_iter().find(|quads| quads.system == 1).map_or(0, |quads| quads.corner_count())
        };
        let run = |first: [f32; 3]| {
            let mut set = ParticleSet::new(lift.name.clone(), lift.systems.clone(), lift.transform);
            set.load = lift.load;
            set.advance_still(STILL_TIME);
            let mut counts = Vec::new();
            for frame in 1..=360 {
                let eye = if frame <= 180 { first } else { near };
                set.advance_to(STILL_TIME + frame as f32 / 60.0, eye);
                if frame == 180 || frame == 360 {
                    counts.push(sparks(&mut set));
                }
            }
            counts
        };
        let ours = run(far);
        let control = run(near);
        println!("far then near: {ours:?}; near throughout: {control:?}");
        assert!(control[0] > 0 && control[1] > 0, "control: near, sparks throughout");
        assert!(ours[1] > 0, "sparks once the eye comes near");
    }

    /// A still is the same every time: riverworld's sets, made twice by the
    /// loader and each asked for its quads twice from the spawn looking up
    /// (`riverworld_sky_and_objects_toggle_off`'s camera), give the same
    /// corners. Prints the sets [`still_eye_for`] brings in from five units.
    #[test]
    fn riverworld_stills_are_the_same_every_time() {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        use crate::render::views::render_player_view::HALO3_EFFECT_OBJECTS;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::host::test_host().loose_tags(&tags, GameId::Halo3, &definitions);
        let level = level_load(&provider, "levels\\multi\\riverworld\\riverworld", None, &CreationOptions::default()).expect("riverworld loads");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let make = || EffectSceneryLoader::new(&crate::host::test_host(), &source, GameId::Halo3).with_objects(HALO3_EFFECT_OBJECTS).sets(&level, STILL_TIME, None);
        let (mut first, mut second) = (make(), make());
        assert_eq!(first.len(), second.len());
        let corners = |set: &mut ParticleSet, eye: [f32; 3]| {
            let forward = unit_or_unchanged([0.0, 1.0, 0.5]);
            let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
            let view = ViewFrame { eye, forward, right, up: cross(right, forward) };
            set.quads(&view).into_iter().map(|quads| quads.corners.iter().map(|c| format!("{:?}", c.place)).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        let mut nearer = Vec::new();
        for (a, b) in first.iter_mut().zip(second.iter_mut()) {
            if a.still_eye != STILL_EYE_OFFSET {
                nearer.push((a.name.clone(), a.still_eye[2]));
            }
            let eye = a.origin();
            let eye = [eye[0] + 3.0, eye[1] - 6.0, eye[2] + 1.0];
            let once = corners(a, eye);
            a.advance_to(STILL_TIME, eye);
            let twice = corners(a, eye);
            let other = corners(b, eye);
            assert_eq!(once, twice, "{}: the same set asked twice", a.name);
            assert_eq!(once, other, "{}: the same set made twice", a.name);
        }
        println!("riverworld: {} sets; brought in from five units: {nearer:?}", first.len());
    }

    /// s3d_turf's `sparks_large` (placement 628) just after a burst, seen
    /// from the user's camera above it (11.12, -4.60, 6.02): each system's
    /// quads measured as drawn, their long side over their short. The orange
    /// sparks (`environment_spark_orange`, `parallel to direction` on a
    /// 128×64 `spark_long`, aspect 0.25 to 5 over the age) are long streaks
    /// along their velocity, as `particle_render.hlsl`'s `billboard_basis`
    /// and `planar_pos.x *= aspect` make them. Control: the ember
    /// (`spark_ember`, screen facing) is about square. Prints every system.
    #[test]
    fn s3d_turf_sparks_draw_as_streaks() {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        use crate::render::views::render_player_view::HALO3_EFFECT_OBJECTS;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/s3d_turf/s3d_turf.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::host::test_host().loose_tags(&tags, GameId::Halo3, &definitions);
        let level = level_load(&provider, "levels\\multi\\s3d_turf\\s3d_turf", None, &CreationOptions::default()).expect("the map loads");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let mut loader = EffectSceneryLoader::new(&crate::host::test_host(), &source, GameId::Halo3).with_objects(HALO3_EFFECT_OBJECTS);
        let mut sets = loader.sets(&level, STILL_TIME, None);
        let set = sets.iter_mut().find(|s| s.name.contains("sparks_large")).expect("the sparks' set");
        let eye = [11.12, -4.60, 6.02];
        let origin = set.origin();
        let forward = unit_or_unchanged(std::array::from_fn(|k| origin[k] - eye[k]));
        let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
        let view = ViewFrame { eye, forward, right, up: cross(right, forward) };
        let mut streaks = Vec::new();
        // Just after the first burst past the still (the passes are rolled
        // from the effect's seed, FX-AUDIT `effects::rolls`).
        let burst = set.systems()[0].next_pass(STILL_TIME, STILL_TIME + 10.0).expect("a burst after the still");
        for frame in 1..=12 {
            set.advance_to(burst + frame as f32 / 60.0, eye);
            let names: Vec<String> = set.systems().iter().map(|s| format!("{:?}", s.look.billboard)).collect();
            for quads in set.quads(&view) {
                let stretch: Vec<f32> = quads.corners.chunks(6).map(|q| {
                    // Two triangles: the quad's sides from its first corner.
                    let side = |a: usize, b: usize| length(std::array::from_fn(|k| q[b].place[k] - q[a].place[k]));
                    let (one, two) = (side(0, 1), side(1, 2));
                    one.max(two) / one.min(two).max(1e-6)
                }).collect();
                let mean = stretch.iter().sum::<f32>() / stretch.len().max(1) as f32;
                let bright = quads.corners.iter().map(|c| c.color[3]).fold(0.0, f32::max);
                println!("t+{frame}/60 system {} ({}): {} quads, mean long/short {mean:.2}, max alpha {bright:.3}", quads.system, names[quads.system], stretch.len());
                if quads.system == 0 && !stretch.is_empty() {
                    streaks.push(mean);
                }
            }
        }
        assert!(streaks.iter().any(|m| *m > 2.0), "the orange sparks draw as streaks: {streaks:?}");
    }

    /// The layer gives each system room from its definition: s3d_turf's
    /// `sparks_large` orange sparks burst 30 to 45 at each pass (no rate, no
    /// max count), so 46 quads. Control: a layer built between bursts sees
    /// no corner of them, which is all the old sizing went by, so the
    /// system got no part and never drew. And the burst due at the still's
    /// own moment is made (control: the same time reached in one run).
    #[test]
    fn a_burst_between_passes_still_gets_room_to_draw() {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        use crate::render::views::render_player_view::HALO3_EFFECT_OBJECTS;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_sim::effects::particles::ParticleField;
        use blam_tags::game::GameId;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/s3d_turf/s3d_turf.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::host::test_host().loose_tags(&tags, GameId::Halo3, &definitions);
        let level = level_load(&provider, "levels\\multi\\s3d_turf\\s3d_turf", None, &CreationOptions::default()).expect("the map loads");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let mut loader = EffectSceneryLoader::new(&crate::host::test_host(), &source, GameId::Halo3).with_objects(HALO3_EFFECT_OBJECTS);
        let mut sets = loader.sets(&level, STILL_TIME, None);
        let set = sets.iter_mut().find(|s| s.name.contains("sparks_large")).expect("the sparks' set");
        let origin = set.origin();
        let eye = [origin[0] + 3.0, origin[1], origin[2] + 1.0];
        let forward = unit_or_unchanged([-3.0, 0.0, -1.0]);
        let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
        let view = ViewFrame { eye, forward, right, up: cross(right, forward) };
        // A layer built between bursts (1.4 s or more into a pass, every
        // orange spark of 0.8 to 1.3 s gone; the passes are rolled from the
        // effect's seed) sees nothing of them: the old rule, sizing from
        // what was seen, gave the system no part, so it never drew a later
        // burst. The room from its definition does not depend on the moment.
        let mut between = loader.sets(&level, STILL_TIME, None).into_iter().find(|s| s.name.contains("sparks_large")).expect("the set");
        let quiet = (0..400).map(|k| STILL_TIME + k as f32 * 0.05).find(|&t| between.systems()[0].into_pass(t).is_some_and(|into| into >= 1.4)).expect("a quiet moment");
        between.advance_to(quiet, eye);
        let seen = between.quads(&view)[0].corner_count();
        let bound = ParticleField::corner_bound(&between.systems()[0]);
        println!("orange sparks: {seen} corners between bursts, room for {bound}");
        assert_eq!(seen, 0, "control: nothing to see between bursts");
        assert_eq!(bound, 46 * 6, "45 at most a burst, and one more");
        // The first burst after the still is made: run on from the still,
        // the sparks are there. Control: run straight to the same time, they
        // are too.
        let burst = set.systems()[0].next_pass(STILL_TIME, STILL_TIME + 10.0).expect("a burst after the still");
        set.advance_to(burst + 0.05, eye);
        let after_still = set.particle_count(0);
        let mut straight = sets.into_iter().find(|s| s.name.contains("sparks_large")).expect("the set");
        straight.advance_to(0.5, eye);
        straight.advance_to(burst + 0.05, eye);
        let control = straight.particle_count(0);
        println!("sparks 0.05 s past the still: {after_still}; run there in one go: {control}");
        assert!(control > 0, "control: the burst at the pass");
        assert!(after_still > 0, "the still's own burst is not lost between two runs ({control} in one)");
    }

    /// F15-TURF diagnostic: every effect scenery placement of s3d_turf,
    /// whether it is created and has a set, and per system its corners in
    /// the still and after three live seconds from three units off.
    #[test]
    fn s3d_turf_effect_census() {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        use crate::render::views::render_player_view::HALO3_EFFECT_OBJECTS;
        use blam_sim::objects::object_placement::{CreationOptions, ObjectType};
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        // `BABOON_CENSUS_MAP` names another multiplayer map (s3d_edge).
        let map = std::env::var("BABOON_CENSUS_MAP").unwrap_or_else(|_| "s3d_turf".to_owned());
        let file = tags.join(format!("levels/multi/{map}/{map}.scenario"));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = crate::host::test_host().loose_tags(&tags, GameId::Halo3, &definitions);
        let level = level_load(&provider, &format!("levels\\multi\\{map}\\{map}"), None, &CreationOptions::default()).expect("the map loads");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let placed: Vec<usize> = level.scenario.placements.iter().enumerate().filter(|(_, p)| p.kind == ObjectType::EffectScenery).map(|(i, _)| i).collect();
        let created: Vec<(usize, u32)> = level.objects.iter().enumerate().filter(|(_, o)| level.scenario.placements[o.placement as usize].kind == ObjectType::EffectScenery).map(|(i, o)| (i, o.placement)).collect();
        println!("{map}: {} effect scenery placements, {} created", placed.len(), created.len());
        let mut loader = EffectSceneryLoader::new(&crate::host::test_host(), &source, GameId::Halo3).with_objects(HALO3_EFFECT_OBJECTS);
        let mut sets = loader.sets(&level, STILL_TIME, None);
        println!("notes {:?}", loader.notes);
        for &placement in &placed {
            let p = &level.scenario.placements[placement];
            let object = created.iter().find(|(_, at)| *at as usize == placement).map(|(i, _)| *i);
            let name = p.definition.as_ref().map_or(String::new(), |d| d.path.clone());
            let set = object.and_then(|o| sets.iter_mut().find(|s| s.object == Some(o as u32)));
            let Some(set) = set else {
                println!("placement {placement} {name} at {:?}: object {object:?}, NO SET", [p.position.x, p.position.y, p.position.z]);
                continue;
            };
            let origin = set.origin();
            let eye = [origin[0] + 3.0, origin[1], origin[2] + 1.0];
            let forward = unit_or_unchanged([-3.0, 0.0, 0.0]);
            let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
            let view = ViewFrame { eye, forward, right, up: cross(right, forward) };
            let still: Vec<usize> = set.quads(&view).iter().map(|q| q.corner_count()).collect();
            // `BABOON_CENSUS_TIME`: seconds past the still the live count is
            // taken at (three by default).
            let live_for: f32 = std::env::var("BABOON_CENSUS_TIME").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3.0);
            for frame in 1..=(live_for * 60.0).round() as u32 {
                set.advance_to(STILL_TIME + frame as f32 / 60.0, eye);
            }
            let live: Vec<usize> = set.quads(&view).iter().map(|q| q.corner_count()).collect();
            // `BABOON_CENSUS_DUMP=<placement>`: that set's lighting and a
            // sample of its corners (place, colour) from `BABOON_CENSUS_EYE`
            // (`x,y,z`, else three units off) looking at its place.
            if std::env::var("BABOON_CENSUS_DUMP").is_ok_and(|v| v.trim() == placement.to_string()) {
                let eye = std::env::var("BABOON_CENSUS_EYE").ok().map_or(eye, |v| {
                    let n: Vec<f32> = v.split(',').map(|n| n.trim().parse().expect("a number")).collect();
                    [n[0], n[1], n[2]]
                });
                let forward = unit_or_unchanged([origin[0] - eye[0], origin[1] - eye[1], origin[2] - eye[2]]);
                let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
                let view = ViewFrame { eye, forward, right, up: cross(right, forward) };
                println!("  transform {:?}", set.transform);
                println!("  lighting {:?}", &set.lighting[..3]);
                for quads in set.quads(&view) {
                    let corners = &quads.corners;
                    let mean = |k: usize| corners.iter().map(|c| c.place[k]).sum::<f32>() / corners.len().max(1) as f32;
                    println!("  system {}: {} corners, mean place {:?}", quads.system, corners.len(), [mean(0), mean(1), mean(2)]);
                    // Every sixth corner, up to `BABOON_CENSUS_CORNERS` (6).
                    let shown: usize = std::env::var("BABOON_CENSUS_CORNERS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6);
                    for c in corners.iter().step_by(6).take(shown) {
                        println!("    place {:?} colour {:?} add {:?}", c.place, c.color, c.add);
                    }
                }
            }
            println!("placement {placement} {name} at {:?}: object {object:?}, still eye {:?}, corners still {still:?} live {live:?}", [p.position.x, p.position.y, p.position.z], set.still_eye[2]);
        }
    }
}
