//! Particle sets in a scene, and the stage that draws them.
//!
//! The scene a level view draws is immutable (the host holds an
//! `Arc<LevelScene>`), and the GL preview builds its quads from the view
//! each frame (billboards face it). So [`EffectsLayer::attach`] gives each
//! system of each set a placeholder mesh of as many indices as the system
//! can draw, one instance tagged [`PARTICLES`] (transparent, at the
//! identity: the corners are world space) and one material, and the material
//! asks the set's [`SetFeed`] for the draw's corners, which builds every
//! system's quads once per view (`ParticleSet::quads`) and keeps them while
//! the view holds.
//!
//! Each part sorts from its system's place with its sort bias as the offset
//! ([`ParticleSet::sort_place`]), so the executor's back-to-front order
//! (`c_transparency_renderer`'s layer then `z_sort`) is the GL preview's
//! sorted sprite queue (`SpriteQueue`, by `ParticleField::distance`).
//!
//! A game frame adds [`particle_stage`] where its transparents draw (Halo 3:
//! after the transparents, into the lit target, before the composite), and
//! adds [`EffectsLayer::instances`] to its visible set (a set that follows
//! the camera has no fixed bounds to cull by).
//!
//! Distortion systems (W3) are attached like the rest: their materials
//! answer only the distortion entry, so the particle stage skips them and
//! the distortion stage ([`crate::render::render_distortions`]) draws them
//! ([`LayerCounts::distortions`] says whether a frame needs that stage).
//! Halo 2's frame distortion draws through the particle stage when the frame
//! gives the layer a copy of the frame ([`EffectsLayer::attach_reading`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use crate::effects::particle_emitter_material::CornerFeed;
use crate::effects::particle_emitter_material::MaterialFeed;
use crate::effects::particle_emitter_material::ParticleMaterial;
use crate::effects::particle_emitter_material::distorts;
use crate::effects::particle_emitter_material::left_out;
use crate::effects::particle_emitter::PARTICLE_ENTRY;
use crate::effects::particle_emitter::pack_corners;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::effects::particle_system::ParticleSet;
use crate::effects::particle_system::SystemQuads;
use blam_sim::render::render_view::view_frame_of;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::ViewFrame;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::unit_or_unchanged as normalize;
use crate::render::render_instance::DrawableTags;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::StorageData;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_scene::Scene;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use blam_sim::effects::particles::{LodScaling, ParticleCorner, ParticleField};
use blam_sim::sky_atm::atmosphere::AtmosphereConstants;

/// The particles' drawable tag ([`DrawableTags::PARTICLES`]).
pub const PARTICLES: DrawableTags = DrawableTags::PARTICLES;

/// The stage that draws the particles into `color`, tested against `depth`,
/// which the soft fade reads (so the depth is attached read only), far to
/// near within each sort layer.
pub fn particle_stage(color: TargetRef, depth: TargetRef) -> StageDesc {
    StageDesc {
        name: "particles",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![color], depth: Some(depth), inputs: Vec::new() },
        clear: None,
        select: Select { tags: PARTICLES, pass: PassFilter::Transparent },
        entry: PARTICLE_ENTRY,
        order: DrawOrder::BackToFront,
        depth_read_only: true,
        ..StageDesc::default()
    }
}

/// How many corners a part draws at most, for `corners` drawn when it was
/// attached: twice as many (a view can bring particles out of the near
/// fade), in whole triangles, at least one quad. A part with none at all
/// draws none.
pub fn corner_capacity(corners: usize) -> u32 {
    if corners == 0 {
        return 0;
    }
    ((corners * 2).max(6).div_ceil(3) * 3) as u32
}

/// A part's placeholder mesh: `capacity` indices over as many unread
/// floats, one transparent part of `material` sorting from `sort`, bounded
/// by `bounds` (none when it draws nothing).
pub fn placeholder_mesh(capacity: u32, material: MaterialId, sort: [f32; 3], bounds: Aabb) -> MeshDesc {
    let parts = if capacity >= 3 {
        vec![MeshPart { index_start: 0, index_count: capacity, material, kind: PartKind::Transparent, sort: Some(SortPoint { position: sort, farther: 0.0, plane: None }) }]
    } else {
        Vec::new()
    };
    MeshDesc {
        layout: placeholder_layout(),
        vertices: Arc::from(vec![0u8; capacity as usize * 4]),
        indices: Arc::from((0..capacity).collect::<Vec<u32>>()),
        parts,
        streams: Vec::new(),
        bounds,
    }
}

/// Where a part's corners can reach: their box grown by the longest edge of
/// any of their triangles (a billboard turns about its centre), or the point
/// `rest` with none.
pub fn reach_of(corners: &[ParticleCorner], rest: [f32; 3]) -> Aabb {
    if corners.is_empty() {
        return Aabb { min: rest, max: rest };
    }
    let mut longest = 0.0f32;
    for triangle in corners.as_chunks::<3>().0 {
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let edge: f32 = (0..3).map(|k| (triangle[a].place[k] - triangle[b].place[k]).powi(2)).sum::<f32>().sqrt();
            longest = longest.max(edge);
        }
    }
    let boxed = Aabb::from_points(corners.iter().map(|corner| corner.place));
    Aabb { min: boxed.min.map(|v| v - longest), max: boxed.max.map(|v| v + longest) }
}

/// One scene instance of a part: the placeholder mesh and the instance,
/// tagged [`PARTICLES`] in `cluster`.
pub fn add_part(scene: &mut Scene, mesh: MeshDesc, cluster: Option<(u8, u16)>) -> u32 {
    scene.meshes.push(MeshEntry { desc: mesh });
    let mesh = crate::render::render_mesh::MeshId(scene.meshes.len() as u32 - 1);
    scene.instances.push(Instance {
        mesh,
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster,
        tags: PARTICLES,
        pick: PickId::NONE,
    });
    scene.instances.len() as u32 - 1
}

/// [`add_part`] for an effect of the object `created` (its `Level::objects`
/// index), so that it stops drawing with the object; `None`: no object
/// started it (weather, a flag's effect, a preview's).
pub fn add_effect_part(scene: &mut Scene, mesh: MeshDesc, cluster: Option<(u8, u16)>, created: Option<u32>) -> u32 {
    let instance = add_part(scene, mesh, cluster);
    scene.instances[instance as usize].pick = created.map_or(PickId::NONE, PickId::effect);
    instance
}

/// Six views of `origin`, each from six units off along one axis, looking
/// at it.
fn probe_frames(origin: [f32; 3]) -> Vec<ViewFrame> {
    let axes = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    axes.iter()
        .map(|&forward: &[f32; 3]| {
            let lift = if forward[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
            let right = normalize(cross(forward, lift));
            let up = cross(right, forward);
            ViewFrame { eye: std::array::from_fn(|k| origin[k] - forward[k] * 6.0), forward, right, up }
        })
        .collect()
}

/// Whether `a` and `b` look from the same place the same way: a set's quads
/// follow the view's frame alone, not its size (the distortion stage draws
/// from the frame's view at half its size, which builds nothing again).
fn same_frame(a: &View, b: &View) -> bool {
    View { size: [0, 0], ..*a } == View { size: [0, 0], ..*b }
}

/// A set's corners for the views it is drawn from (module doc).
pub struct SetFeed {
    state: Mutex<FeedState>,
}

struct FeedState {
    set: ParticleSet,
    view: Option<View>,
    parts: Vec<StorageData>,
}

impl SetFeed {
    pub fn new(set: ParticleSet) -> Self {
        Self { state: Mutex::new(FeedState { set, view: None, parts: Vec::new() }) }
    }

    /// The set's quads for `view`, kept for the next ask from the same view.
    fn refresh(state: &mut FeedState, view: &View) {
        if state.view.as_ref().is_some_and(|last| same_frame(last, view)) {
            return;
        }
        let frame = view_frame_of(view);
        if state.set.follows_camera {
            state.set.follow_camera(view);
        }
        let pack = |q: &SystemQuads| StorageData::new(Arc::from(pack_corners(&q.corners)));
        if crate::render::render::frame_caches_off("campaign_effects") {
            let quads = state.set.quads(&frame);
            state.parts = quads.iter().map(pack).collect();
        } else {
            let FeedState { set, parts, .. } = state;
            parts.clear();
            parts.reserve(set.len());
            set.each_quad(&frame, false, |quad| parts.push(pack(&quad)));
        }
        state.view = Some(*view);
    }

    /// Run `with` on the set.
    pub fn with_set<R>(&self, with: impl FnOnce(&mut ParticleSet) -> R) -> R {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        with(&mut state.set)
    }

    /// Run the set to `time` seen from `eye` (world space) and drop the
    /// quads kept for the last view, so the next view builds them again (the
    /// live level clock, `debug_frame::advance_level`). A time the set is
    /// already at changes nothing.
    pub fn advance_to(&self, time: f32, eye: [f32; 3]) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.set.time() == time {
            return;
        }
        state.set.advance_to(time, eye);
        state.view = None;
    }

    /// Every feed's set run to `time` together with `heap` (Reach, Halo 4:
    /// [`advance_sets_lockstep`](crate::effects::particle_system::advance_sets_lockstep)),
    /// their kept quads dropped: the live clock's lockstep.
    pub fn advance_together(feeds: &[Arc<SetFeed>], heap: &blam_sim::effects::particles::collision_heap::CollisionHeap, time: f32, view: &View) {
        let mut states: Vec<_> = feeds.iter().map(|feed| feed.state.lock().unwrap_or_else(PoisonError::into_inner)).collect();
        if states.iter().all(|state| state.set.time() == time) {
            return;
        }
        let mut sets: Vec<&mut ParticleSet> = states.iter_mut().map(|state| &mut state.set).collect();
        crate::effects::particle_system::advance_sets_lockstep(&mut sets, heap, time, view, Some(view.position));
        for state in &mut states {
            state.view = None;
        }
    }

    /// Draw the set through the view's atmosphere constants (its fogging
    /// systems') and at the view's exposure (`v_exposure.x`,
    /// `V_ILLUM_EXPOSURE`), dropping the quads kept when either changes.
    pub fn set_view_terms(&self, atmosphere: Option<AtmosphereConstants>, exposure: Option<[f32; 2]>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.set.atmosphere != atmosphere || state.set.exposure != exposure {
            state.set.atmosphere = atmosphere;
            state.set.exposure = exposure;
            state.view = None;
        }
    }

    /// Reach's exposure stops for the view to come ([`ParticleSet::stops`]),
    /// dropping the quads kept at others: their colours carry the exposure.
    pub fn set_exposure_stops(&self, stops: f32) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.set.stops != stops {
            state.set.stops = stops;
            state.view = None;
        }
    }

    /// Reach's particle fog for the view to come
    /// ([`ParticleSet::reach_fog`]).
    pub fn set_reach_fog(&self, fog: Option<crate::effects::particle_emitter::ReachParticleFog>) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).set.reach_fog = fog;
    }

    /// Halo 2's particle fog for the view to come
    /// ([`ParticleSet::h2_fog`](crate::effects::particle_system::ParticleSet)).
    pub fn set_h2_fog(&self, fog: Option<crate::effects::particle_emitter::H2ParticleFog>) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).set.h2_fog = fog;
    }

}

impl CornerFeed for SetFeed {
    fn corners(&self, part: usize, view: &View) -> StorageData {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        Self::refresh(&mut state, view);
        state.parts.get(part).cloned().unwrap_or_else(|| StorageData::new(Arc::from(Vec::new())))
    }

    fn illum_exposure(&self) -> Option<f32> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).set.exposure.map(|[_, illum]| illum)
    }

    fn exposure_stops(&self) -> Option<f32> {
        Some(self.state.lock().unwrap_or_else(PoisonError::into_inner).set.stops)
    }

    fn reach_fog(&self) -> Option<crate::effects::particle_emitter::ReachParticleFog> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).set.reach_fog
    }

    fn h2_fog(&self) -> Option<crate::effects::particle_emitter::H2ParticleFog> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).set.h2_fog
    }
}

/// What a layer attached.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerCounts {
    pub sets: usize,
    pub systems: usize,
    /// Systems drawn (with corners when attached).
    pub drawn: usize,
    /// Triangles when attached.
    pub triangles: usize,
    /// Drawn systems that bend the scene (gen3 distortion): a frame with
    /// any adds the distortion stages.
    pub distortions: usize,
}

/// Particle sets in a scene (module doc).
pub struct EffectsLayer {
    pub feeds: Vec<Arc<SetFeed>>,
    /// Scene instances of the drawn systems.
    instances: Vec<u32>,
    /// Per set, the scene instances of its drawn systems.
    set_instances: Vec<Vec<u32>>,
    /// Per set, which of its systems each of those instances draws.
    set_systems: Vec<Vec<usize>>,
    /// What was left out, and why.
    pub notes: Vec<String>,
    pub counts: LayerCounts,
}

impl EffectsLayer {
    /// `sets` into `scene`, sized and sorted from `view` (the load's
    /// camera), their soft fade reading `depth` (`None` for a game with no
    /// depth copy: Halo 2).
    pub fn attach(sets: Vec<ParticleSet>, scene: &mut Scene, view: &View, depth: Option<TargetRef>) -> Self {
        Self::attach_reading(sets, scene, view, depth, None)
    }

    /// [`Self::attach`], Halo 2's frame distortions reading `frame_copy`
    /// (a copy of the frame the frame makes before its particle stage:
    /// `GLOBAL particle distortion`); without one they are left out.
    pub fn attach_reading(sets: Vec<ParticleSet>, scene: &mut Scene, view: &View, depth: Option<TargetRef>, frame_copy: Option<TargetRef>) -> Self {
        Self::attach_with(sets, scene, view, (depth, frame_copy, None))
    }

    /// [`Self::attach_reading`], Reach's fogging looks reading `fog_table`
    /// (the level's fog table target) for their particle fog.
    pub fn attach_with(sets: Vec<ParticleSet>, scene: &mut Scene, view: &View, (depth, frame_copy, fog_table): (Option<TargetRef>, Option<TargetRef>, Option<TargetRef>)) -> Self {
        let frame = view_frame_of(view);
        let mut layer = Self { feeds: Vec::with_capacity(sets.len()), instances: Vec::new(), set_instances: Vec::new(), set_systems: Vec::new(), notes: Vec::new(), counts: LayerCounts::default() };
        let mut left: HashMap<&'static str, usize> = HashMap::new();
        let mut own = 0usize;
        for mut set in sets {
            layer.counts.sets += 1;
            if set.follows_camera {
                set.follow_camera(view);
            }
            let quads: Vec<SystemQuads> = set.quads(&frame);
            // What each system can draw: the most corners it shows from the
            // load's view or from six units off its set along each axis,
            // looking at it (a particle behind a view, or inside its near
            // fade, gives none there).
            let mut most: Vec<usize> = quads.iter().map(|q| q.corners.len()).collect();
            for probe in probe_frames(set.origin()) {
                for q in set.quads(&probe) {
                    if let Some(count) = most.get_mut(q.system) {
                        *count = (*count).max(q.corners.len());
                    }
                }
            }
            // A camera-attached set's particles come round in front of any
            // view (its tile): room for every one it holds.
            if set.follows_camera {
                for (index, count) in most.iter_mut().enumerate() {
                    *count = (*count).max(set.particle_count(index) * 6);
                }
            }
            // A burst between passes can show nothing from any probe. Use
            // the emitter budget as a floor; an ODST child budget already
            // covers every run, so the sampled count alone gets headroom.
            let capacities: Vec<_> = most.iter_mut().zip(set.systems()).map(|(count, system)| {
                let bound = ParticleField::corner_bound(system);
                if system.is_child() && system.lod_scaling == LodScaling::ScaledDistance {
                    corner_capacity(*count).max(bound as u32)
                } else {
                    *count = (*count).max(bound);
                    corner_capacity(*count)
                }
            }).collect();
            let looks = set.looks();
            let places: Vec<([f32; 3], f32)> = (0..set.len()).map(|index| set.sort_place(index)).collect();
            let (lighting, stops, origin, object) = (set.lighting, set.stops, set.origin(), set.object);
            let feed = Arc::new(SetFeed::new(set));
            let mut own_instances = Vec::new();
            let mut own_systems = Vec::new();
            for (quad, (look, (place, offset))) in quads.iter().zip(looks.into_iter().zip(places)) {
                layer.counts.systems += 1;
                if feed.with_set(|set| set.own_material(quad.system)) {
                    own += 1;
                    continue;
                }
                if let Some(why) = left_out(&look, frame_copy.is_some()) {
                    *left.entry(why).or_default() += 1;
                    continue;
                }
                let capacity = capacities[quad.system];
                if capacity == 0 {
                    continue;
                }
                layer.counts.drawn += 1;
                layer.counts.triangles += most.get(quad.system).copied().unwrap_or(0) / 3;
                if distorts(&look) {
                    layer.counts.distortions += 1;
                }
                let fed = MaterialFeed { feed: Arc::clone(&feed) as Arc<dyn CornerFeed>, part: quad.system, sort_offset: offset };
                let mut material = ParticleMaterial::new(look, lighting, stops, depth, fed);
                if let Some(copy) = frame_copy {
                    material = material.reading_frame(copy);
                }
                if let Some(table) = fog_table {
                    material = material.reading_fog_table(table);
                }
                scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                let material = MaterialId(scene.materials.len() as u32 - 1);
                let mesh = placeholder_mesh(capacity, material, place, reach_of(&quad.corners, origin));
                let instance = add_effect_part(scene, mesh, None, object);
                layer.instances.push(instance);
                own_instances.push(instance);
                own_systems.push(quad.system);
            }
            layer.feeds.push(feed);
            layer.set_instances.push(own_instances);
            layer.set_systems.push(own_systems);
        }
        if own > 0 {
            layer.notes.push(format!("{own} particle systems draw through a material of their own (Halo 4: halo4_material)"));
        }
        for (why, count) in left {
            layer.notes.push(format!("{count} particle systems left out: {why}"));
        }
        layer
    }

    /// Set `set`'s scene instances (in the order the sets were given).
    pub fn instances_of(&self, set: usize) -> &[u32] {
        self.set_instances.get(set).map(Vec::as_slice).unwrap_or_default()
    }

    /// Set `set`'s systems, one for each of [`Self::instances_of`].
    pub fn systems_of(&self, set: usize) -> &[usize] {
        self.set_systems.get(set).map(Vec::as_slice).unwrap_or_default()
    }

    /// The layer's instances, whole (fade 1), for a frame's visible set.
    pub fn instances(&self) -> Vec<(u32, f32)> {
        self.instances.iter().map(|&instance| (instance, 1.0)).collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use blam_tags::render_method::AlphaBlendMode;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use crate::render::render_visibility::VisibleSet;
    use crate::render_methods::render_method_submit::MaterialPasses;
    use crate::render::render_stages::FrameDesc;
    use crate::render::render_stages::TargetFormats;
    use crate::render::render::plan_frame;
    use blam_sim::effects::particles::SpriteShader;
    use blam_tags::math::RealPoint3d;

    /// Particles of objects 0 and 1 and of no object, attached to `scene`:
    /// their draws, in that order.
    pub(crate) fn particles_of_objects(scene: &mut Scene) -> Vec<u32> {
        let sets = [Some(0), Some(1), None].map(|object| {
            let mut set = ParticleSet::new("hiding".into(), vec![Arc::new(odst_burst(None))], IDENTITY_TRANSFORM);
            set.object = object;
            set
        });
        EffectsLayer::attach(sets.into(), scene, &burst_view(10.0), None).instances
    }

    /// Room for twice the corners, in whole triangles; none for none.
    #[test]
    fn capacity_is_whole_triangles_with_room() {
        assert_eq!(corner_capacity(0), 0);
        assert_eq!(corner_capacity(3), 6);
        assert_eq!(corner_capacity(6), 12);
        assert_eq!(corner_capacity(7), 15);
    }

    /// A placeholder is one transparent part over its capacity, in the
    /// particle layout; no capacity is no part.
    #[test]
    fn a_placeholder_is_one_transparent_part() {
        let bounds = Aabb { min: [0.0; 3], max: [1.0; 3] };
        let mesh = placeholder_mesh(12, MaterialId(3), [1.0, 2.0, 3.0], bounds);
        assert_eq!(mesh.parts.len(), 1);
        assert_eq!((mesh.parts[0].index_count, mesh.parts[0].kind, mesh.parts[0].material), (12, PartKind::Transparent, MaterialId(3)));
        assert_eq!(mesh.parts[0].sort.map(|s| s.position), Some([1.0, 2.0, 3.0]));
        assert_eq!((mesh.vertices.len(), mesh.indices.len()), (48, 12));
        assert_eq!(mesh.layout, placeholder_layout());
        assert!(placeholder_mesh(0, MaterialId(3), [0.0; 3], bounds).parts.is_empty());
    }

    /// A billboard's reach covers it turned: its box grown by its longest edge.
    #[test]
    fn a_parts_reach_covers_its_quads_turned() {
        let corner = |y: f32, z: f32| ParticleCorner { place: [5.0, y, z], ..ParticleCorner::default() };
        let quad = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0)];
        let reach = reach_of(&quad, [0.0; 3]);
        let longest = 8f32.sqrt();
        assert!((reach.min[0] - (5.0 - longest)).abs() < 1e-5 && (reach.max[1] - (1.0 + longest)).abs() < 1e-5);
        let rest = reach_of(&[], [7.0, 8.0, 9.0]);
        assert_eq!((rest.min, rest.max), ([7.0, 8.0, 9.0], [7.0, 8.0, 9.0]));
    }

    /// A view at another size is the same frame (the quads are kept); a
    /// view moved or turned is not (the control).
    #[test]
    fn a_view_at_another_size_keeps_the_quads() {
        let camera = FlyingCamera { position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }, yaw: 0.4, pitch: 0.1, fov_y: 1.0, speed: 1.0 };
        let view = camera.view([640, 360]);
        assert!(same_frame(&view, &View { size: [320, 180], ..view }));
        assert!(!same_frame(&view, &FlyingCamera { yaw: 0.5, ..camera }.view([640, 360])));
        let mut moved = view;
        moved.position[0] += 1.0;
        assert!(!same_frame(&view, &moved));
    }

    fn odst_burst(lod: Option<[f32; 4]>) -> blam_sim::effects::particles::ParticleSystem {
        use blam_sim::effects::particles::{EmissionShape, Emitter, ParticleAxis, ParticleProperty, ParticleSystem, ParticleUpdate};

        let fixed = |value| ParticleProperty::fixed(value).unwrap();
        let emitter = Emitter {
            update: ParticleUpdate::Gpu,
            card_lerps: false,
            card_at_rest: false,
            spawn_slack: 0.0,
            controllers: Vec::new(),
            shape: EmissionShape::Sprayer,
            points: Vec::new(),
            scroll: [0.0; 2],
            axis: ParticleAxis::Constant,
            reference_axis: 0,
            axis_angle: fixed(0.0),
            offset: fixed(0.0),
            direction: fixed(0.0),
            radius: fixed(0.0),
            angle: fixed(0.0),
            starting: fixed(1.0),
            most: fixed(1.0),
            rate: fixed(0.0),
            lifespan: fixed(10.0),
            acceleration: ParticleProperty::fixed_vector([0.0; 3]).unwrap(),
            speed: fixed(0.0),
            rotation: fixed(0.0),
            rotation_rate: fixed(0.0),
            size: fixed(1.0),
            scale: fixed(1.0),
            tint: ParticleProperty::fixed_color(0xFFFF_FFFF).unwrap(),
            alpha: fixed(1.0),
            black_point: fixed(0.0),
            physics: None,
            flock: None,
            wind: None,
            collider: None,
            one_at_a_time: false,
            persistent: false,
            bunched: true,
            rotation_given: false,
            volume_random: false,
            axis_scale: [1.0; 3],
            turbulence: None,
            global_force: None,
            update_terms: None,
            bounding_radius: 1.0,
        };
        let mut system = ParticleSystem::for_test(0, "", vec![Arc::new(emitter)]).with_lod(lod);
        system.lod_scaling = LodScaling::ScaledDistance;
        system.near_range = 1.0;
        let look = Arc::get_mut(&mut system.look).unwrap();
        look.corner = [-0.5, -0.5, 1.0, 1.0];
        look.frames.push([0.0, 0.0, 1.0, 1.0]);
        look.color = ParticleProperty::fixed_color(0xFFFF_FFFF).unwrap();
        system
    }

    fn burst_view(distance: f32) -> View {
        FlyingCamera { position: RealPoint3d { x: -distance, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.0, speed: 1.0 }.view([640, 360])
    }

    #[test]
    fn odst_triggered_particles_attach_outside_lod_and_draw_inside_it() {
        use blam_sim::effects::particles::{ParticleThrottle, ParticleTrigger};

        let mut parent = odst_burst(None);
        parent.attached.push((ParticleTrigger::Birth, 1));
        let mut child = odst_burst(Some([8.0, 15.0, 1.0, 1.0]));
        child.child = true;
        let mut set = ParticleSet::new("ODST birth effect".into(), vec![Arc::new(parent), Arc::new(child)], IDENTITY_TRANSFORM);
        let inside = burst_view(10.0);
        let outside = burst_view(6.0); // All six attachment probes are also six units out.
        set.pre_roll(2.0, Some(inside.position), ParticleThrottle::NONE);
        assert!(set.quads(&view_frame_of(&outside))[1].corners.is_empty());
        assert!(!set.quads(&view_frame_of(&inside))[1].corners.is_empty(), "the birth trigger has a live child");

        let mut scene = Scene::default();
        let layer = EffectsLayer::attach(vec![set], &mut scene, &outside, None);
        let part = layer.systems_of(0).iter().position(|&system| system == 1).expect("the child must get a draw part");
        let instance = &scene.instances[layer.instances_of(0)[part] as usize];
        let mesh = &scene.meshes[instance.mesh.0 as usize];
        assert!(mesh.desc.parts[0].index_count >= 6);
        let feed = &layer.feeds[0];
        assert!(feed.corners(1, &outside).bytes.is_empty());
        assert!(!feed.corners(1, &inside).bytes.is_empty(), "the attached part supplies corners on an in-band view");
    }

    #[test]
    fn odst_first_particle_feed_draw_uses_the_pre_roll_throttle() {
        use blam_sim::effects::particles::ParticleThrottle;

        let make_set = || ParticleSet::new("ODST throttle control".into(), vec![Arc::new(odst_burst(Some([0.0, 15.0, 1.0, 1.0])))], IDENTITY_TRANSFORM);
        let sim_eye = burst_view(10.0).position;
        let draw = burst_view(5.0);
        let throttle = ParticleThrottle::of(0.5, false);
        let mut primed = make_set();
        // The simulation distance doubles to 20, past LOD out. The draw
        // distance doubles to 10, so submit itself does not hide anything.
        primed.pre_roll(2.0, Some(sim_eye), throttle);

        let mut late = make_set();
        late.advance_to(2.0, sim_eye);
        late.set_throttle(throttle);
        let layer = EffectsLayer::attach(vec![primed, late], &mut Scene::default(), &draw, None);
        for feed in &layer.feeds {
            feed.advance_to(2.0, draw.position);
        }
        assert!(layer.feeds[0].corners(0, &draw).bytes.is_empty());
        assert!(!layer.feeds[1].corners(0, &draw).bytes.is_empty(), "installing the throttle after pre-roll leaves the old particles");
    }

    #[test]
    fn streamed_particle_storage_matches_collected_quads() {
        let view = burst_view(10.0);
        let mut set = ParticleSet::new(
            "particle storage control".into(),
            vec![Arc::new(odst_burst(None)), Arc::new(odst_burst(None))],
            IDENTITY_TRANSFORM,
        );
        set.advance_to(2.0, view.position);
        set.set_shown(&[true, false]);
        let frame = view_frame_of(&view);
        let expected: Vec<_> = set.quads(&frame).iter().map(|quad| pack_corners(&quad.corners)).collect();
        assert!(!expected[0].is_empty());
        assert!(expected[1].is_empty());
        let mut streamed = Vec::new();
        set.each_quad(&frame, false, |quad| streamed.push(pack_corners(&quad.corners)));
        assert_eq!(streamed, expected);
    }

    /// Reach's particles stand at the view's exposure stops, not at those
    /// the set was loaded with: a still view's quads are built again in the
    /// new colour, and the light the material adds moves with them. The
    /// control: Halo 3's look takes no stops.
    #[test]
    fn reach_particles_follow_the_views_exposure_stops() {
        use blam_sim::render::render_exposure::{stops_alt_exposure, stops_exposure};
        use crate::effects::particle_emitter::particle_block;
        use crate::render::render_mesh::MeshId;
        use crate::render_methods::render_method_submit::VertexKind;

        const LOADED: f32 = 0.0;
        const VIEWED: f32 = 3.0;
        let view = burst_view(10.0);
        let frame = view_frame_of(&view);
        // The first corner's red, the corners the card reads and the
        // material's block, at the loaded stops and then at the view's.
        let drawn = |reach: bool, blend: AlphaBlendMode| {
            let mut system = odst_burst(None);
            let shader = Arc::new(SpriteShader { add: [1.0, 0.5, 0.25], add_at_illum: reach, ..SpriteShader::plain(blend) });
            let look = Arc::get_mut(&mut system.look).unwrap();
            look.exposed = true;
            look.later_look = reach;
            look.shader = Arc::clone(&shader);
            let mut set = ParticleSet::new("exposure".into(), vec![Arc::new(system)], IDENTITY_TRANSFORM);
            set.stops = LOADED;
            set.advance_to(2.0, view.position);
            let mut scene = Scene::default();
            let layer = EffectsLayer::attach(vec![set], &mut scene, &view, None);
            let feed = &layer.feeds[0];
            let material = &scene.materials[0].passes;
            let pass = material.pass(PARTICLE_ENTRY, VertexKind::World).expect("the sprite draws");
            [LOADED, VIEWED].map(|stops| {
                feed.set_exposure_stops(stops);
                let context = crate::render_methods::render_method_submit::DrawContext {
                    stage: "particles", view: &view, scene: &scene, instance: 0, instances: &[0], mesh: MeshId(0), part: 0, pass: &pass,
                };
                let block = material.draw_uniforms(PARTICLE_ENTRY, &context);
                assert_eq!(block, particle_block(&shader, &[[0.0; 4]; 10], stops, false, &view), "Reach {reach}, {stops} stops: the added light");
                let red = feed.with_set(|set| set.quads(&frame)[0].corners[0].color[0]);
                (red, feed.corners(0, &view).bytes, block)
            })
        };
        for (blend, exposure) in [
            (AlphaBlendMode::AlphaBlend, [LOADED, VIEWED].map(|stops| stops_exposure(stops)[0])),
            (AlphaBlendMode::Additive, [LOADED, VIEWED].map(|stops| stops_alt_exposure(stops)[1])),
        ] {
            let [loaded, viewed] = drawn(true, blend);
            assert!(loaded.0 > 0.0, "{blend:?}: the sprite has a colour");
            let (ratio, expected) = (viewed.0 / loaded.0, exposure[1] / exposure[0]);
            assert!((ratio - expected).abs() < 1e-3 * expected, "{blend:?}: {ratio} against the exposure's {expected}");
            assert_ne!(viewed.1, loaded.1, "{blend:?}: the still view's quads are built again");
            assert_ne!(viewed.2, loaded.2, "{blend:?}: and the added light moves");
            let [loaded, viewed] = drawn(false, blend);
            assert_eq!(viewed, loaded, "{blend:?}: control, Halo 3's look");
        }
    }

    struct Fixed;

    impl CornerFeed for Fixed {
        fn corners(&self, part: usize, view: &View) -> StorageData {
            let _ = (part, view);
            StorageData::new(Arc::from(Vec::new()))
        }
    }

    /// The stage draws only the particles' transparent parts with their
    /// entry, far to near by the point each part sorts from, a sort bias
    /// (the offset) moving a part as if it were that much farther; a stage
    /// selecting another tag draws neither; the read-only depth is written
    /// by none.
    #[test]
    fn the_stage_draws_particles_far_to_near_by_their_sort_points() {
        let view = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.0, speed: 1.0 }.view([320, 240]);
        let frame = view_frame_of(&view);
        let ahead = |d: f32| std::array::from_fn::<f32, 3, _>(|k| frame.eye[k] + frame.forward[k] * d);
        let plan = |parts: [(f32, f32); 2]| {
            let mut scene = Scene::default();
            for (distance, offset) in parts {
                let fed = MaterialFeed { feed: Arc::new(Fixed), part: 0, sort_offset: offset };
                let material = ParticleMaterial::new(Arc::new(SpriteShader::plain(AlphaBlendMode::Additive)), [[0.0; 4]; 10], 0.0, Some(TargetRef::Depth), fed);
                assert!(material.pass(PARTICLE_ENTRY, crate::render_methods::render_method_submit::VertexKind::World).is_some());
                scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                let id = MaterialId(scene.materials.len() as u32 - 1);
                let bounds = Aabb { min: ahead(distance), max: ahead(distance) };
                add_part(&mut scene, placeholder_mesh(6, id, ahead(distance), bounds), None);
            }
            let desc = FrameDesc { targets: Vec::new(), stages: vec![particle_stage(TargetRef::Hdr, TargetRef::Depth)], shaders: Vec::new() };
            let vis = VisibleSet { instances: vec![(0, 1.0), (1, 1.0)], objects: Vec::new() };
            let planned = plan_frame(&desc, &scene, &vis, &view, &TargetFormats::scene(&desc));
            assert!(planned.stages[0].batches.iter().all(|b| !b.key.state.depth_write), "the read-only stage writes no depth");
            let mut other = desc;
            other.stages[0].select.tags = DrawableTags::OBJECT;
            assert!(plan_frame(&other, &scene, &vis, &view, &TargetFormats::scene(&other)).stages[0].batches.is_empty());
            planned.stages[0].batches.iter().map(|b| b.instance).collect::<Vec<u32>>()
        };
        assert_eq!(plan([(10.0, 0.0), (20.0, 0.0)]), vec![1, 0], "the farther first");
        assert_eq!(plan([(20.0, 0.0), (10.0, 0.0)]), vec![0, 1]);
        // A sort bias of 15 (offset 15) sorts the nearer as at 25.
        assert_eq!(plan([(10.0, 15.0), (20.0, 0.0)]), vec![0, 1], "the offset moves it back");
    }
}
