//! Reach's cheap particles in a level (RH-FX): what the effects a level's
//! objects start emit through their `cpem` parts.
//!
//! `event_generate_part` (reach_tag_test 0x140374BC0) makes nothing of a
//! `cpem` part: the effect update every frame (0x140372B60) walks each live
//! effect's running events and, for each `cpem` part at each of its
//! location's markers, submits the emitter (0x1403E7D70: the location's
//! frame, the emitter tag, the effect's A × B scale where the part's `A/B
//! scales values` flags take it, the object's intensity). The one global
//! `s_cheap_particle_system` updates, spawns and renders them in stage 14
//! (`level_frame`'s "the cheap particles and rain alone"), after the
//! sorted transparents (a stage of their own, [`cheap_stage`], before the
//! rain's).
//!
//! Each object's started effects' emitters, read at its markers in the
//! world and run by its own `CheapField` on its functions at rest, are the
//! engine's (`blam_sim::effects::cheap_attachments_reach`: `CheapHost`,
//! `ObjectCheap`), to the still's moment from the first view's eye. Each
//! view's quads (`each_vertex`, facing that view) are drawn by
//! the object view's cheap program (`object_sprites::CHEAP_WGSL`, the render
//! texture array at the view's exposure, Reach's one exposure twice),
//! premultiplied, tested and not written.
//!
//! Not the game's `[named]`: each object runs a field of its own, so the
//! global pool of `k_max_particles` (0x2000) is per object here (no level
//! in the census comes near it); the objects' fields advance on the first
//! view's eye and hold (a still), or on the level's live clock.

use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::render::render_exposure::stops_exposure;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::ViewFrame;
use crate::effects::effects::add_effect_part;
use crate::effects::effects::placeholder_mesh;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use blam_sim::render::render_view::view_frame_of;
use crate::render::render_objects::Halo3LevelObjects;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use blam_sim::effects::cheap_particles_reach::CheapRenderTexture;
use blam_sim::effects::cheap_attachments_reach::{CheapHost, ObjectCheap, object_hosts};
use blam_sim::effects::cheap_particles_reach::SparseCheapField;
use blam_shade::interface::{SamplerBinding, StorageBinding, TextureBinding, TextureKind as InterfaceTextureKind, WgpuInterface, sampler_binding, texture_binding};
use blam_tags::tag_file_backends::TagSource;

use crate::gpu_particle::light_volume_gpu_reach::CHEAP_CORNERS;
use crate::gpu_particle::light_volume_gpu_reach::CHEAP_RECORD_FLOATS;

/// The cheap particles' entry: their own stage's, which draws them alone.
pub const CHEAP_ENTRY: EntryName = EntryName("reach level cheap particles");

/// `c_player_view::render` (reach_tag_test 0x140834490) draws the cheap
/// particles (`sub_1403E8C90`, "cheap particles render") at a fixed point:
/// right after `c_player_view::render_transparents` and before
/// `render_rain` and `apply_distortions`. Their stage: the particles' state
/// (into the light, depth tested and read only), selecting only them.
pub fn cheap_stage() -> crate::render::render_stages::StageDesc {
    use crate::render::render_stages::TargetRef;
    crate::render::render_stages::StageDesc {
        name: "reach cheap particles",
        entry: CHEAP_ENTRY,
        ..crate::effects::effects::particle_stage(TargetRef::Hdr, TargetRef::Depth)
    }
}

/// Where the particles reach: anywhere (no bounds to cull by).
const REACH: f32 = 1.0e5;

struct FeedState {
    view: Option<(View, ViewFrame)>,
    /// The level's clock: the still's moment until the live view runs it.
    time: f32,
    /// The view's exposure in stops.
    stops: f32,
    objects: Vec<ObjectCheap<SparseCheapField>>,
    parts: Vec<Option<StorageData>>,
    empty: StorageData,
}

/// Every object's cheap particles for the views they are drawn from.
pub struct CheapFeed {
    state: Mutex<FeedState>,
    exposure: CheapExposure,
}

/// The two exposures `cheap_particles_render`'s pixel shader mixes by the
/// texel's alpha: `lerp(ps_view_exposure.x, ps_view_self_illum_exposure.y,
/// a)`.
pub enum CheapExposure {
    /// Reach's one exposure twice, at the view's stops (`set_stops`).
    Reach,
    /// Halo 4's pair (H4EK `cheap_particles_render.fx`, the kit's
    /// `cheap_particles_render` material shader's source): the view's
    /// `E/8` and its self-illumination's `illum·E/8`, as the level's
    /// exposure holds them per view.
    Halo4(Arc<crate::render::views::render_player_view_halo4::H4Exposure>),
}

impl CheapExposure {
    fn pair(&self, stops: f32) -> [f32; 2] {
        match self {
            Self::Reach => {
                let exposure = stops_exposure(stops)[0];
                [exposure, exposure]
            }
            Self::Halo4(exposure) => {
                use blam_sim::render_methods::render_method_types::Gen3Value;
                let at = |name: &str, k: usize| match exposure.value(name) {
                    Some(Gen3Value::Floats(value)) => value[k],
                    _ => 1.0,
                };
                [at("ps_view_exposure", 0), at("ps_view_self_illum_exposure", 1)]
            }
        }
    }
}

impl CheapFeed {
    fn lock(&self) -> std::sync::MutexGuard<'_, FeedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Draw at the view's exposure `stops`.
    pub fn set_stops(&self, stops: f32) {
        self.lock().stops = stops;
    }

    /// Run to the level's clock `time`.
    pub fn advance_to(&self, time: f32) {
        let mut state = self.lock();
        if state.time != time {
            state.time = time;
            state.view = None;
        }
    }

    fn prepare(state: &mut FeedState, view: &View, eager: bool) -> ViewFrame {
        if let Some((last, frame)) = state.view
            && (View { size: [0, 0], ..last }) == (View { size: [0, 0], ..*view })
        {
            return frame;
        }
        let frame = view_frame_of(view);
        let time = state.time;
        // Every field advances from the first draw's eye, including hosts
        // that have no draw in this view. Only their vertex work is deferred.
        for (object, records) in state.objects.iter_mut().zip(&mut state.parts) {
            #[cfg(any(test, feature = "test-support"))]
            object.field.use_dense_for_test(crate::render::render::frame_caches_off("campaign_field"));
            object.advance(frame.eye, time);
            *records = eager.then(|| object_records(object, &frame).unwrap_or_else(empty_records));
        }
        state.view = Some((*view, frame));
        frame
    }

    fn stops_for(&self, view: &View) -> f32 {
        let mut state = self.lock();
        Self::prepare(&mut state, view, crate::render::render::frame_caches_off("campaign_effects"));
        state.stops
    }

    fn records(&self, part: usize, view: &View) -> StorageData {
        let mut state = self.lock();
        let frame = Self::prepare(&mut state, view, crate::render::render::frame_caches_off("campaign_effects"));
        let FeedState { objects, parts, empty, .. } = &mut *state;
        match (objects.get(part), parts.get_mut(part)) {
            (Some(object), Some(records)) => {
                records.get_or_insert_with(|| object_records(object, &frame).unwrap_or_else(|| empty.clone())).clone()
            }
            _ => empty.clone(),
        }
    }
}

const CHEAP_RECORD_BYTES: usize = CHEAP_RECORD_FLOATS * size_of::<f32>();

/// A binding always holds a whole triangle; three zero records draw nothing.
fn empty_records() -> StorageData {
    StorageData::new(Arc::from([0; 3 * CHEAP_RECORD_BYTES]))
}

/// Pack one object's already-advanced field straight into its storage bytes.
fn object_records(object: &ObjectCheap<SparseCheapField>, frame: &ViewFrame) -> Option<StorageData> {
    let first = object.emitters.first()?;
    let mut bytes = Vec::new();
    object.field.each_vertex(first.library(), frame, |vertex| {
        if bytes.len() == CHEAP_CORNERS as usize * CHEAP_RECORD_BYTES {
            return;
        }
        let ([x, y, z], [u, v, layer]) = (vertex.place, vertex.texcoord);
        for value in [x, y, z, 1.0, u, v, layer, 0.0].into_iter().chain(vertex.color) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    });
    (!bytes.is_empty()).then(|| StorageData::new(Arc::from(bytes)))
}

struct CheapSource {
    render: CheapRenderTexture,
}

impl TextureSource for CheapSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        cheap_texture_bytes(&self.render)
    }
}

fn cheap_shader(entry: &str) -> ShaderStage {
    ShaderStage { label: "reach level cheap particles", source: StageSource::Wgsl(Arc::from(CHEAP_WGSL)), entry: entry.to_owned() }
}

/// One object's cheap particles (module doc).
pub struct CheapLevelPart {
    texture: MaterialTexture,
    interface: Arc<WgpuInterface>,
    state: PassState,
    feed: Arc<CheapFeed>,
    part: usize,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl MaterialPasses for CheapLevelPart {
    fn corner_stride(&self, _: EntryName) -> Option<usize> {
        Some(CHEAP_RECORD_BYTES)
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == CHEAP_ENTRY).then(|| PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: placeholder_layout().id(), interface: Some(Arc::clone(&self.interface)), state: self.state.clone() })
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == CHEAP_ENTRY { vec![self.texture.clone()] } else { Vec::new() }
    }

    /// The game's exposure pair ([`CheapExposure`]) at the view's stops.
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry != CHEAP_ENTRY {
            return Vec::new();
        }
        let stops = self.feed.stops_for(draw.view);
        let [exposure, illum] = self.feed.exposure.pair(stops);
        [exposure, illum, 0.0, 0.0].iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        if entry != CHEAP_ENTRY {
            return Vec::new();
        }
        vec![self.feed.records(self.part, draw.view)]
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// A level's cheap particles in its scene (module doc).
pub struct ReachLevelCheap {
    pub feed: Arc<CheapFeed>,
    /// Each host's instance.
    pub instances: Vec<u32>,
    /// The hosts' objects (a flag's effect has none).
    pub objects: Vec<usize>,
    /// Each object's cluster (`Halo3LevelObject::cluster`), its part's.
    pub clusters: Vec<Option<(u8, u16)>>,
    /// Emitters read, over every object.
    pub emitters: usize,
    pub notes: Vec<String>,
}

impl ReachLevelCheap {
    /// Every object of `objects` whose started effects emit cheap
    /// particles, one part each in `scene`, at `stops` until a view gives
    /// its own, run to `time`; none when none does.
    /// `intensity_of` gives object `index`'s effect lightprobe intensity
    /// (`ProbeParticleLight::intensity` of its sample), none for 1.
    pub fn attach(host: &crate::host::Host, objects: &Halo3LevelObjects, source: &TagSource, scene: &mut Scene, stops: f32, time: f32, intensity_of: &dyn Fn(usize) -> Option<f32>) -> Option<Self> {
        let hosts = object_hosts(objects, &crate::host::loader(host, source), intensity_of);
        Self::attach_hosts(host, objects, hosts, source, scene, stops, time, CheapExposure::Reach)
    }

    /// [`Self::attach`] for any `hosts`, drawn at `exposure`.
    #[allow(clippy::too_many_arguments, reason = "the renderer's host beside the cheap hosts and the level's draw inputs")]
    pub fn attach_hosts(host: &crate::host::Host, objects: &Halo3LevelObjects, hosts: Vec<CheapHost>, source: &TagSource, scene: &mut Scene, stops: f32, time: f32, exposure: CheapExposure) -> Option<Self> {
        let reader = crate::host::loader(host, source);
        let mut held = Vec::new();
        let mut kept = Vec::new();
        let mut render: Option<(CheapRenderTexture, usize)> = None;
        let mut notes = Vec::new();
        for (at, host) in hosts.into_iter().enumerate() {
            let Some(object) = ObjectCheap::read(objects, &host, at, &reader) else { continue };
            let first = &object.emitters[0];
            if render.is_none() {
                match first.library().render_texture() {
                    Some(texture) => render = Some((texture.clone(), Arc::as_ptr(first.library()) as usize)),
                    None => notes.push("cheap particles: their library has no render texture (the game draws none)".to_owned()),
                }
            }
            held.push(object.into_sparse());
            kept.push(host);
        }
        let (render, library) = render?;
        let emitters = held.iter().map(|object| object.emitters.len()).sum();
        let parts = vec![None; held.len()];
        let feed = Arc::new(CheapFeed { state: Mutex::new(FeedState { view: None, time, stops, objects: held, parts, empty: empty_records() }), exposure });
        let interface = Arc::new(WgpuInterface {
            textures: vec![TextureBinding { name: "render".to_owned(), kind: InterfaceTextureKind::D2Array, binding: texture_binding(0), sampler_slot: 0 }],
            samplers: vec![SamplerBinding { slot: 0, binding: sampler_binding(0) }],
            buffers: vec![StorageBinding { name: "corners".to_owned(), binding: 0 }],
            ..WgpuInterface::default()
        });
        // `upload_cheap_render_texture`: clamped, trilinear.
        let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
        let texture = MaterialTexture { key: TextureKey::new(&format!("<reach cheap render {library:x}>"), 0), sampler, source: Arc::new(CheapSource { render }) };
        let mut instances = Vec::with_capacity(kept.len());
        // These meshes read their actual vertices from storage. Only the
        // sort centre and material vary; all hosts use the same immutable
        // sequential indices and dummy vertex data.
        let bounds = Aabb { min: [-REACH; 3], max: [REACH; 3] };
        let placeholder = placeholder_mesh(CHEAP_CORNERS, MaterialId(0), [0.0; 3], bounds);
        let vertex = cheap_shader("vs_cheap");
        let fragment = cheap_shader("fs_cheap");
        for (part, host) in kept.iter().enumerate() {
            let material = CheapLevelPart {
                texture: texture.clone(),
                interface: Arc::clone(&interface),
                state: cheap_state(),
                feed: Arc::clone(&feed),
                part,
                vertex: vertex.clone(),
                fragment: fragment.clone(),
            };
            let id = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: Arc::new(material) });
            let mut mesh = placeholder.clone();
            mesh.parts[0].material = id;
            mesh.parts[0].sort.as_mut().expect("particle sort point").position = host.origin;
            instances.push(add_effect_part(scene, mesh, None, host.object.and_then(|index| objects.created_with(index))));
        }
        notes.push(format!("cheap particles: {} objects and effects, {emitters} emitters", kept.len()));
        let clusters = kept.iter().map(|host| host.cluster).collect();
        let objects = kept.iter().filter_map(|host| host.object).collect();
        Some(Self { feed, instances, objects, clusters, emitters, notes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::effects::cheap_particles_reach::{CheapEmitterAt, CheapEmitterDefinition, CheapField, CheapLibrary, CheapParticle, CheapTexels, CheapType};
    use blam_sim::effects::effects::EffectTimes;
    use blam_sim::game::game_clock::SimClock;
    use blam_tags::math::RealPoint3d;
    use blam_tags::BlobFunction;

    #[test]
    fn an_empty_draw_binds_a_whole_triangle() {
        assert_eq!(empty_records().bytes.as_ref(), &[0; 3 * CHEAP_RECORD_BYTES]);
    }

    fn cheap_host() -> ObjectCheap<SparseCheapField> {
        let texels = CheapTexels { width: 1, height: 1, texels: vec![[0.0; 4]] };
        let library = Arc::new(CheapLibrary {
            names: vec!["test".into()],
            types: vec![CheapType {
                rows: [[0.0; 4], [0.0; 4], [1.0; 4], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]],
                texture: 0,
            }],
            random: texels.clone(),
            turbulence: Vec::new(),
            render: None,
            turbulence_per_type: false,
            type_offset: 0,
        });
        let definition = Arc::new(CheapEmitterDefinition {
            correlate: false,
            position_local: false,
            velocity_local: false,
            normalize: false,
            rotate_up: false,
            spawn_rate: Arc::new(BlobFunction::new_constant(0.0).into()),
            input: String::new(),
            range: String::new(),
            lod: [0.0; 2],
            parameters: [[0.0; 4]; 5],
            lighting: [1.0; 4],
            position: Arc::new(texels.clone()),
            velocity: Arc::new(texels),
            library,
        });
        let times = Arc::new(EffectTimes { events: Vec::new(), loop_start: 0, parallel: false, once: false, offset: 0.0, rolls: None });
        let emitter = CheapEmitterAt {
            object: 0,
            node: 0,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            only_under: None,
            scale_by: String::new(),
            secondary_by: String::new(),
            scaled: false,
            b_scaled: false,
            times,
            event: 0,
            definition,
            follow: Default::default(),
            intensity: 1.0,
            needs_duration: false,
            objectless: false,
        };
        let mut field = CheapField::fresh(1);
        field.clock = SimClock::starting_at(0.0, 1);
        field.particles[0] = CheapParticle {
            position: [1.0, 0.0, 0.0], age: 0.25, velocity: [0.0, 1.0, 0.0], delta_age: 1.0, parameters: [0, 1, 63, 0],
        };
        ObjectCheap { emitters: vec![emitter], functions: Default::default(), field, onsets: Default::default(), load: 1 }.into_sparse()
    }

    #[test]
    fn unrequested_hosts_advance_but_do_not_pack_corners() {
        let feed = || CheapFeed {
            state: Mutex::new(FeedState {
                view: None, time: 0.02, stops: 0.0, objects: vec![cheap_host(), cheap_host()], parts: vec![None; 2], empty: empty_records(),
            }),
            exposure: CheapExposure::Reach,
        };
        let view = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.0, speed: 1.0 }.view([640, 360]);
        let eager = feed();
        CheapFeed::prepare(&mut eager.lock(), &view, true);
        let lazy = feed();
        CheapFeed::prepare(&mut lazy.lock(), &view, false);
        assert_eq!(lazy.lock().objects[1].field.clock.last(), Some(0.02));
        assert!(lazy.lock().objects[1].field.particles[0].position[1] > 0.0);
        assert!(lazy.lock().parts.iter().all(Option::is_none));

        let records = lazy.records(0, &view);
        assert_eq!(records.bytes.len(), 6 * CHEAP_RECORD_BYTES);
        assert_eq!(records.bytes.as_ref(), eager.lock().parts[0].as_ref().unwrap().bytes.as_ref());
        assert!(lazy.lock().parts[1].is_none());
    }
}

mod object;
pub use object::*;
