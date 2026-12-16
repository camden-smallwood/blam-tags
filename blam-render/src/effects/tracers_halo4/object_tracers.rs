//! Halo 4's trailing tracers on the wgpu object frame (OF-H4): the GL
//! preview's `Gen3Sprite::Tracer` for a tracer that trails its location
//! (`H4Game::draw_own_sprite`, `h4.trails.draw`), drawn through its
//! material's `tracer` pass as [`crate::effects::tracers_halo4::object_strips`] draws a
//! point-to-point one (`TracerGpu::Render`, X360 0x83B3E870, MCC
//! 0x1408E9A10; `h4::effects::tracer_pass::draw_h4_tracer`).
//!
//! - **The simulation** is the GL preview's own: an [`H4TracerField`]
//!   (`Tracer::PlaceProfilesToPoint` X 0x82995628, `TracerGpu::FrameAdvance`,
//!   `tracer_update.fx`) with its effect onsets, kept in the scene. Each bake
//!   steps it to the frame's time once, from the frame's pose and eye, as
//!   `H4Game::advance_own_sprites` steps it once per paint: the gap since
//!   the last bake is one step, a time behind the last starts it again, and
//!   a bake at the same time steps nothing (`SimClock::gap`). A still view
//!   bakes at one time and keeps what the bakes before it laid down. An
//!   object at rest lays down one profile and draws nothing, as in GL
//!   (`Render` skips one profile or fewer).
//! - **The draw** is the field's (`H4TracerField::draw`): the overall state
//!   member by member, the profiles' packed states, its strips. Its onset is
//!   the field's onsets' (`EffectOnsets::of` at the frame's time, as
//!   `draw_own_sprite` reads `cx.onsets`). A hidden tracer steps but draws
//!   nothing (`paths::H4_TRACERS`).
//! - **The mesh** holds room for a strip's most profiles
//!   ([`TRAIL_PROFILES`], `Tracer::k_maxProfiles` = `k_maxRowsPerStrip` ×
//!   `TracerGpu::k_profilesPerRow`): each strip a list of `2 · 128`
//!   vertices with the instance read as 0, as the point-to-point mesh is.
//!   The GL preview draws `strips` instances of a `2N`-vertex strip for the
//!   frame's `N` profiles; here `numProfiles` is the mesh's 128 and the
//!   profiles past `N` are dead (`age` 1: `DoSomeBungieStuff` puts their
//!   corners at `vs_hiddenFromCompilerNaN`, so every triangle touching one
//!   is dropped, as GL drops a dead profile inside a trail). The first dead
//!   profile sits one step past the last live one (`2·p[N−1] − p[N−2]`), so
//!   `ProfileDirection` of the last live profile, which reads profile `N`
//!   where GL's (off the end) reads `N−2` backwards, gives the same
//!   direction. Nothing else in the tracer pass reads `numProfiles`
//!   (`CalcStripProfileAndOffset`, `ProfileDirection`; the kit's
//!   `tracer_base`). [`TrailLayout::Exact`] draws GL's own `N` instead (the
//!   GPU test's twin).
//! - **Order**: the particle stage, among the particles, far to near by sort
//!   layer from its location at attach, pulled nearer by its sort bias.
//!
//! Not carried `[named]`: the sort place follows the location at attach
//! (GL sorts each frame from `tracer.origin(bones)`); the mesh's bounds are
//! a wide box (a trail runs wherever its object went).

#[allow(unused_imports)]
use crate::gpu_particle::tracer_gpu_halo4::H4TracerDraws as _;
#[allow(unused_imports)]
use crate::gpu_particle::tracer_gpu_halo4::H4TracerFieldDraw as _;
#[allow(unused_imports)]
use crate::gpu_particle::tracer_gpu_halo4::H4TracerMaterial as _;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::material::MaterialAlphaBlendMode;

use crate::render_methods::render_method_submit_halo4::H4ObjectValues;
use crate::render_methods::render_method_submit_halo4::normal_axis;
use crate::render_methods::render_method_submit_halo4::write_mat3;
use crate::effects::tracers_halo4::object_strips::ROWS_PER_STRIP;
use crate::effects::tracers_halo4::object_strips::element_words;
use crate::effects::tracers_halo4::object_strips::strip_state_bytes;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_sim::models::model_features::paths;
use blam_sim::render::render_quads::GlobalSortLayer;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use crate::rasterizer::hlsl_constant_mapping_gen3::camera_to_world;
use crate::rasterizer::hlsl_constant_mapping_gen3::view_projection;
use blam_sim::render_methods::render_method_types::Gen3Values;
use crate::render::lighting_interface_halo4::h4_frame_values;
use blam_sim::render_methods::material_submit_halo4::DrawnObject;
use blam_sim::render_methods::material_submit_halo4::H4Draw;
use crate::gpu_particle::tracer_gpu_halo4::H4TracerDraw;
use blam_sim::effects::tracers_halo4::H4TracerField;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::DepthConvention;
use crate::gpu_particle::particle_emitter_gpu_halo4::ParticlePass;
use crate::gpu_particle::particle_emitter_gpu_halo4::model_indices;
use crate::gpu_particle::particle_emitter_gpu_halo4::object_effect_value;
use crate::gpu_particle::particle_emitter_gpu_halo4::particle_state;
use crate::gpu_particle::particle_emitter_gpu_halo4::pass_textures;
use crate::gpu_particle::particle_emitter_gpu_halo4::sampler_groups;
use crate::gpu_particle::particle_emitter_gpu_halo4::translate_effect_pass;
use crate::gpu_particle::particle_emitter_gpu_halo4::write_floats;
use crate::effects::effects::add_part;
use crate::effects::particle_emitter::PARTICLE_ENTRY;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::write_member;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::ShaderId;
use blam_sim::math::bounds::Aabb;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render_methods::render_method_submit::StorageData;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::TargetRef;
use blam_sim::effects::particles::SimFrame;
use blam_shade::interface::{UniformBlock, UniformMember, ValueType};

/// `TracerGpu::k_profilesPerRow`.
pub const PROFILES_PER_ROW: usize = 16;

/// A strip's most profiles: `Tracer::k_maxProfiles` (the GL preview's
/// `MOST_PROFILES`), eight rows of sixteen.
pub const TRAIL_PROFILES: usize = ROWS_PER_STRIP * PROFILES_PER_ROW;

/// Words of a packed tracer profile (`RawTracerProfileState`).
const PROFILE_WORDS: usize = 16;

/// `vs_tracerOverallState.inputs`' members `SetMaterialState` sends.
const TRACER_INPUTS: usize = 18;

/// Half the side of a trail mesh's box (module doc).
const TRAIL_REACH: f32 = 1.0e4;

/// How many profiles a trail's mesh is laid out for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailLayout {
    /// [`TRAIL_PROFILES`], the dead past the frame's (the app's).
    Capacity,
    /// The frame's own count at attach, as GL draws it (the GPU test's
    /// twin; a tracer drawing nothing then is left out).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
    Exact,
}

/// The trailing tracers' simulation between bakes: the GL preview's field
/// and the onsets its tracers read.
#[derive(Debug, Clone, Default)]
pub struct TrailSim {
    field: H4TracerField,
    onsets: EffectOnsets,
}

/// The frame as the field reads it: pose, eye, time and load.
fn sim_frame(frame: &ModelGpuFrame) -> SimFrame<'_> {
    SimFrame { bones: frame.bones.as_ref().map(|bones| bones.as_slice()), eye: camera_view_frame(&frame.camera).eye, time: frame.time, load: frame.geometry_id }
}

impl TrailSim {
    /// `advance_own_sprites`: the trailing tracers run to the frame's time,
    /// when it has any.
    pub fn advance(&mut self, frame: &ModelGpuFrame) {
        let tracers = &frame.preview.h4.tracers;
        if !tracers.iter().any(|tracer| tracer.trails()) {
            return;
        }
        let values = |object: u8| frame.function_values_of_object(object);
        self.field.advance(tracers, values, &mut self.onsets, sim_frame(frame));
    }

    /// `draw_own_sprite`'s trailing branch for tracer `index`: none while it
    /// is hidden, does not trail, or has one profile or fewer.
    pub fn draw(&mut self, frame: &ModelGpuFrame, index: usize) -> Option<H4TracerDraw> {
        let at = frame.preview.h4.tracers.get(index)?;
        if !at.trails() || !frame.shown.is(paths::H4_TRACERS, index) {
            return None;
        }
        let values = frame.function_values_of_object(at.object);
        let onset = self.onsets.of(at.object, at.scale_name(), values, frame.time);
        let draw = self.field.draw(index, at, values, sim_frame(frame), onset)?;
        (draw.states.len() > 1 && draw.strips > 0).then_some(draw)
    }
}

/// `vs_tracerOverallState` member by member (`each_overall_member`), its
/// `numProfiles` the mesh's `profiles`.
pub fn trail_members(draw: &H4TracerDraw, profiles: usize) -> Vec<(String, Vec<f32>)> {
    let overall = "vs_tracerOverallState";
    let mut members: Vec<(String, Vec<f32>)> = vec![
        (format!("{overall}.profileShape"), vec![draw.shape]),
        (format!("{overall}.ngonSides"), vec![draw.ngon_sides]),
        (format!("{overall}.appearanceFlags"), vec![draw.appearance]),
        (format!("{overall}.numProfiles"), vec![profiles as f32]),
        (format!("{overall}.percentileStep"), vec![draw.percentile_step]),
        (format!("{overall}.cappedLength"), vec![draw.capped_length]),
        (format!("{overall}.offset"), vec![draw.offset]),
        (format!("{overall}.localSpaceOffset_gameTime"), vec![0.0, 0.0, 0.0, draw.game_time]),
        (format!("{overall}.uvTilingRate"), draw.uv_tiling.to_vec()),
        (format!("{overall}.uvScrollRate"), draw.uv_scroll.to_vec()),
        (format!("{overall}.uvOffset"), draw.uv_offset.to_vec()),
        (format!("{overall}.origin"), draw.origin.to_vec()),
        (format!("{overall}.direction"), draw.direction.to_vec()),
        (format!("{overall}.fade._originRange_originCutoff_edgeRange_edgeCutoff"), draw.fade.to_vec()),
    ];
    members.extend(draw.inputs.iter().take(TRACER_INPUTS).enumerate().map(|(at, value)| (format!("{overall}.inputs[{at}].value"), vec![*value])));
    members
}

/// A packed profile's place (its first three words).
fn place_of(state: &[u32; 16]) -> [f32; 3] {
    [0, 1, 2].map(|at| f32::from_bits(state[at]))
}

/// `states` laid out for a mesh of `profiles` (module doc): the live ones
/// (no more than `profiles`), then dead ones (`age` 1), the first a step
/// past the last live one so the last's direction is GL's.
pub fn padded_states(states: &[[u32; 16]], profiles: usize) -> Vec<Vec<u32>> {
    let mut laid: Vec<Vec<u32>> = states.iter().take(profiles).map(|state| state.to_vec()).collect();
    if laid.len() >= profiles {
        return laid;
    }
    let past = match states {
        [.., before, last] => {
            let (before, last) = (place_of(before), place_of(last));
            std::array::from_fn(|axis| last[axis] + (last[axis] - before[axis]))
        }
        [last] => place_of(last),
        [] => [0.0; 3],
    };
    let mut dead = [0u32; PROFILE_WORDS];
    for (word, value) in dead.iter_mut().zip(past) {
        *word = value.to_bits();
    }
    dead[3] = 1.0f32.to_bits();
    laid.resize(profiles, dead.to_vec());
    laid
}

/// Four bytes at `at`, where the block has room.
fn put(bytes: &mut [u8], at: usize, word: [u8; 4]) {
    if let Some(slot) = bytes.get_mut(at..at + 4) {
        slot.copy_from_slice(&word);
    }
}

/// The strip's rows in order (`strip_rows`: row `n` is buffer row `n`) into
/// a `vs_tracerStrip.row` member whose name ends `rest` (`[n]` names its
/// first row; nothing, row 0). The twin of `object_strips`' (private there).
fn write_rows(bytes: &mut [u8], member: &UniformMember, rest: &str) {
    let first = rest.strip_prefix('[').and_then(|rest| rest.strip_suffix(']')).and_then(|index| index.parse::<usize>().ok()).unwrap_or(0);
    let count = member.count.max(1) as usize;
    let stride = if count > 1 { member.stride.max(16) as usize } else { 0 };
    for element in 0..count {
        let row = first + element;
        if row >= ROWS_PER_STRIP {
            break;
        }
        let at = member.offset as usize + element * stride;
        let word = match member.ty {
            ValueType::Int => (row as i32).to_le_bytes(),
            ValueType::UInt => (row as u32).to_le_bytes(),
            _ => (row as f32).to_le_bytes(),
        };
        put(bytes, at, word);
    }
}

/// What a trail's draws read this frame.
struct TrailFrame {
    values: H4ObjectValues,
    functions: Gen3Values,
    baked: Gen3Values,
    mode: MaterialAlphaBlendMode,
    members: Vec<(String, Vec<f32>)>,
    states: StorageData,
    /// It draws this frame (more than one profile, shown).
    draws: bool,
}

/// What every trail of one effect material shares.
struct TrailPass {
    pass: ParticlePass,
    state: PassState,
    textures: Vec<MaterialTexture>,
    words: usize,
}

/// One trailing tracer (module doc).
pub struct H4TrailMaterial {
    /// `preview.h4.tracers[index]`.
    pub index: usize,
    shared: Arc<TrailPass>,
    /// Profiles the mesh is laid out for.
    profiles: usize,
    sort_layer: SortLayer,
    sort_offset: f32,
    frame: Mutex<Option<Arc<TrailFrame>>>,
}

impl H4TrailMaterial {
    /// Every uniform its pass reads, by name.
    pub fn uniform_names(&self) -> Vec<&str> {
        self.shared.pass.interface.block.as_ref().map(|block| block.members.iter().map(|member| member.name.as_str()).collect()).unwrap_or_default()
    }

    /// Whether its last bake draws.
    pub fn draws(&self) -> bool {
        self.frame.lock().unwrap_or_else(PoisonError::into_inner).as_ref().is_some_and(|frame| frame.draws)
    }

    /// `frame`'s values drawn at `size` with the field's `draw` (none: every
    /// profile dead, its members kept from the last draw).
    pub fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2], draw: Option<&H4TracerDraw>) {
        let Some(at) = frame.preview.h4.tracers.get(self.index) else { return };
        let material = at.definition.h4_material();
        let last = self.frame.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let members = match draw {
            Some(draw) => trail_members(draw, self.profiles),
            None => last.as_ref().map(|last| last.members.clone()).unwrap_or_default(),
        };
        let states = padded_states(draw.map_or(&[][..], |draw| draw.states.as_slice()), self.profiles);
        let object = at.object;
        let size = size.map(|side| side as i32);
        let globals = self.uniform_names().into_iter().filter_map(|name| h4_frame_values(frame, name, size, 0.0).map(|value| (name.to_owned(), value))).collect();
        let values = H4ObjectValues {
            view_projection: view_projection(&frame.camera),
            camera_to_world: camera_to_world(frame),
            globals,
            time: frame.time,
            owner: object,
            functions: frame.function_values_of_object(object).cloned(),
            ..H4ObjectValues::default()
        };
        // `material_functions`: the material's submit for the owner's draw.
        let drawn = DrawnObject { values: frame.function_values_of_object(object), time: frame.time, owner: object };
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let functions = material.submit.draw_values(H4Draw::Lit, &drawn, identity);
        let states = StorageData::new(Arc::from(strip_state_bytes(&states, self.shared.words, self.profiles)));
        let made = TrailFrame { values, functions, baked: material.values.clone(), mode: material.blend_mode, members, states, draws: draw.is_some() };
        *self.frame.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(made));
    }

    fn block_bytes(block: &UniformBlock, frame: &TrailFrame) -> Vec<u8> {
        let mut bytes = vec![0u8; block.size as usize];
        let own: HashMap<&str, &[f32]> = frame.members.iter().map(|(name, value)| (name.as_str(), value.as_slice())).collect();
        for member in &block.members {
            let name = member.name.as_str();
            if let Some(value) = own.get(name) {
                write_floats(&mut bytes, member, value);
                continue;
            }
            if let Some(rest) = name.strip_prefix("vs_tracerStrip").and_then(|rest| rest.strip_prefix(".row")) {
                write_rows(&mut bytes, member, rest);
                continue;
            }
            match name {
                "vs_view_view_projection_matrix" => {
                    write_member(&mut bytes, member, &MemberValue::Matrix(frame.values.view_projection));
                    continue;
                }
                "vs_view_camera_to_world_matrix" | "ps_camera_to_world_matrix" => {
                    write_member(&mut bytes, member, &MemberValue::Matrix(frame.values.camera_to_world));
                    continue;
                }
                "ps_worldspace_normal_axis" => {
                    write_mat3(&mut bytes, member, &normal_axis(&frame.values.camera_to_world));
                    continue;
                }
                _ => {}
            }
            if let Some(value) = object_effect_value(name, &frame.values, &frame.functions, &frame.baked, frame.mode) {
                write_member(&mut bytes, member, &MemberValue::Value(value));
            }
        }
        bytes
    }
}

impl MaterialPasses for H4TrailMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == PARTICLE_ENTRY).then(|| PassRef {
            vertex: self.shared.pass.vertex.id(),
            fragment: Some(self.shared.pass.fragment.id()),
            layout: placeholder_layout().id(),
            interface: Some(Arc::clone(&self.shared.pass.interface)),
            state: self.shared.state.clone(),
        })
    }

    /// Never: each draw's block holds its own tracer.
    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == PARTICLE_ENTRY { self.shared.textures.clone() } else { Vec::new() }
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = draw;
        if entry != PARTICLE_ENTRY {
            return Vec::new();
        }
        let (Some(block), Some(frame)) = (self.shared.pass.interface.block.as_ref(), self.frame.lock().unwrap_or_else(PoisonError::into_inner).clone()) else { return Vec::new() };
        Self::block_bytes(block, &frame)
    }

    /// The pass's storage buffers in its interface's order: the profiles; an
    /// empty buffer for anything else.
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        let _ = draw;
        if entry != PARTICLE_ENTRY {
            return Vec::new();
        }
        let frame = self.frame.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let mut buffers: Vec<_> = self.shared.pass.interface.buffers.iter().collect();
        buffers.sort_by_key(|buffer| buffer.binding);
        buffers
            .iter()
            .map(|buffer| match (&frame, buffer.name == "vs_tracer_profile_state_buffer") {
                (Some(frame), true) => frame.states.clone(),
                _ => StorageData::new(Arc::from(Vec::new())),
            })
            .collect()
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.shared.pass.vertex, &self.shared.pass.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn sort_layer(&self) -> SortLayer {
        self.sort_layer
    }

    fn sort_offset(&self) -> f32 {
        self.sort_offset
    }
}

/// `gen3_sort_layer`'s layer as the renderer's.
fn sort_layer_of(layer: GlobalSortLayer) -> SortLayer {
    match layer {
        GlobalSortLayer::PrePass => SortLayer::PRE,
        GlobalSortLayer::PostPass => SortLayer::POST,
        _ => SortLayer::NORMAL,
    }
}

/// The object's trailing tracers in its scene (module doc).
pub struct H4ObjectTrails {
    pub materials: Vec<Arc<H4TrailMaterial>>,
    /// Each material's scene instance.
    instances: Vec<u32>,
    sim: Mutex<TrailSim>,
    pub notes: Vec<String>,
}

impl H4ObjectTrails {
    /// Every trailing tracer of `frame`, added to `scene` (tagged
    /// `PARTICLES`, drawn by the particle stage) with room for a strip's most
    /// profiles, each pass translated through `shaders` for `depth`, the soft
    /// fade reading the scene's depth. `None` (said in `notes`) with none.
    pub fn attach(frame: &ModelGpuFrame, scene: &mut Scene, shaders: &mut H4Shaders, depth: DepthConvention, notes: &mut Vec<String>) -> Option<Self> {
        Self::attach_with(frame, scene, shaders, depth, TrailSim::default(), TrailLayout::Capacity, notes)
    }

    /// [`Self::attach`] picking up `sim`, laid out as `layout` says.
    pub fn attach_with(
        frame: &ModelGpuFrame,
        scene: &mut Scene,
        shaders: &mut H4Shaders,
        depth: DepthConvention,
        sim: TrailSim,
        layout: TrailLayout,
        notes: &mut Vec<String>,
    ) -> Option<Self> {
        let mut trails = Self { materials: Vec::new(), instances: Vec::new(), sim: Mutex::new(TrailSim::default()), notes: Vec::new() };
        let mut passes: HashMap<usize, Result<Arc<TrailPass>, String>> = HashMap::new();
        for (index, at) in frame.preview.h4.tracers.iter().enumerate() {
            if !at.trails() {
                continue;
            }
            let profiles = match layout {
                TrailLayout::Capacity => TRAIL_PROFILES,
                #[cfg(any(test, feature = "test-support"))]
                TrailLayout::Exact => match sim.clone().draw(frame, index) {
                    Some(draw) => draw.states.len().min(TRAIL_PROFILES),
                    None => continue,
                },
            };
            let material = at.definition.h4_material();
            let key = std::ptr::from_ref(material) as usize;
            let shared = passes
                .entry(key)
                .or_insert_with(|| {
                    let groups = sampler_groups(&material.textures);
                    let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
                    translate_effect_pass(shaders, &material.shader, "tracer", &states, depth).map(|pass| {
                        let StageSource::Glsl { source, .. } = &pass.vertex.source else { unreachable!("the effect's stages are GLSL") };
                        let words = element_words(source, "vs_tracer_profile_state_buffer").unwrap_or(PROFILE_WORDS);
                        let textures = pass_textures(&pass.interface, &material.textures, Some(TargetRef::Depth));
                        Arc::new(TrailPass { state: particle_state(material.blend_mode), pass, textures, words })
                    })
                })
                .clone();
            let shared = match shared {
                Ok(shared) => shared,
                Err(why) => {
                    if !trails.notes.contains(&why) {
                        trails.notes.push(why);
                    }
                    continue;
                }
            };
            if shared.words != PROFILE_WORDS {
                trails.notes.push(format!("tracer {index}: the pass reads {} words a profile where the GL preview packs {PROFILE_WORDS}", shared.words));
            }
            let strips = at.strips();
            if strips == 0 {
                continue;
            }
            let vertices = 2 * profiles as u32;
            let list = model_indices(strips, vertices);
            let made = Arc::new(H4TrailMaterial {
                index,
                shared,
                profiles,
                sort_layer: sort_layer_of(at.sort_layer()),
                // GL's `distance − bias` under the executor's `−depth − offset`.
                sort_offset: -at.sort_bias(),
                frame: Mutex::new(None),
            });
            scene.materials.push(MaterialEntry { passes: made.clone() });
            let id = MaterialId(scene.materials.len() as u32 - 1);
            let origin = at.origin(frame.bones.as_ref().map(|bones| bones.as_slice()));
            let mesh = MeshDesc {
                layout: placeholder_layout(),
                vertices: Arc::from(vec![0u8; (strips * vertices) as usize * 4]),
                parts: vec![MeshPart { index_start: 0, index_count: list.len() as u32, material: id, kind: PartKind::Transparent, sort: Some(SortPoint { position: origin, farther: 0.0, plane: None }) }],
                indices: Arc::from(list),
                streams: Vec::new(),
                bounds: Aabb { min: [-TRAIL_REACH; 3], max: [TRAIL_REACH; 3] },
            };
            trails.instances.push(add_part(scene, mesh, None));
            trails.materials.push(made);
        }
        trails.notes.push(format!("trails: {} trailing tracers, laid out for {layout:?}", trails.materials.len()));
        notes.extend(trails.notes.iter().cloned());
        if trails.materials.is_empty() {
            notes.push("no trailing tracer draws".to_owned());
            return None;
        }
        *trails.sim.get_mut().unwrap_or_else(PoisonError::into_inner) = sim;
        Some(trails)
    }

    /// The simulation as it stands (a twin picks it up).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
    pub fn sim(&self) -> TrailSim {
        self.sim.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The instances of the trails whose last bake draws, whole.
    pub fn instances(&self) -> Vec<(u32, f32)> {
        self.materials.iter().zip(&self.instances).filter(|(material, _)| material.draws()).map(|(_, &instance)| (instance, 1.0)).collect()
    }

    pub fn register(&self, cache: &mut ShaderCache) {
        for material in &self.materials {
            cache.register(material.shared.pass.vertex.clone());
            cache.register(material.shared.pass.fragment.clone());
        }
    }

    /// The field stepped to `frame`'s time (module doc), then every trail's
    /// values for `frame` drawn at `size`.
    pub fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        let mut sim = self.sim.lock().unwrap_or_else(PoisonError::into_inner);
        sim.advance(frame);
        for material in &self.materials {
            let draw = sim.draw(frame, material.index);
            material.bake(frame, size, draw.as_ref());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(place: [f32; 3]) -> [u32; PROFILE_WORDS] {
        let mut words = [7u32; PROFILE_WORDS];
        words[0] = place[0].to_bits();
        words[1] = place[1].to_bits();
        words[2] = place[2].to_bits();
        words[3] = 0.25f32.to_bits();
        words
    }

    /// The live profiles go first and whole; the dead fill the mesh, `age`
    /// 1, the first one step past the last live one, so the last live
    /// profile's direction toward it is GL's (off the end, from the one
    /// before) (the control: without the step, at the last live place, the
    /// direction would be zero).
    #[test]
    fn dead_profiles_fill_the_mesh_one_step_on() {
        let states = [profile([0.0, 0.0, 0.0]), profile([1.0, 2.0, 0.5])];
        let laid = padded_states(&states, 5);
        assert_eq!(laid.len(), 5);
        assert_eq!(laid[0], states[0].to_vec());
        assert_eq!(laid[1], states[1].to_vec());
        let place = |state: &[u32]| [0, 1, 2].map(|at| f32::from_bits(state[at]));
        assert_eq!(place(&laid[2]), [2.0, 4.0, 1.0]);
        for dead in &laid[2..] {
            assert_eq!(f32::from_bits(dead[3]), 1.0, "dead: DoSomeBungieStuff kills age >= 1");
        }
        let gl_direction: Vec<f32> = (0..3).map(|axis| -(place(&laid[0])[axis] - place(&laid[1])[axis])).collect();
        let ours: Vec<f32> = (0..3).map(|axis| place(&laid[2])[axis] - place(&laid[1])[axis]).collect();
        assert_eq!(gl_direction, ours);
        assert_ne!(place(&laid[2]), place(&laid[1]));
    }

    /// A full mesh takes no dead profile; more live profiles than the mesh
    /// holds are cut; none live leaves every profile dead.
    #[test]
    fn a_full_or_empty_mesh_is_laid_out_whole() {
        let states: Vec<_> = (0..4).map(|at| profile([at as f32, 0.0, 0.0])).collect();
        assert_eq!(padded_states(&states, 4).len(), 4);
        assert_eq!(padded_states(&states, 3).len(), 3);
        let empty = padded_states(&[], 3);
        assert!(empty.iter().all(|dead| f32::from_bits(dead[3]) == 1.0));
    }

    /// The overall state names the mesh's profiles, not the frame's (the
    /// control: two layouts differ there and nowhere else).
    #[test]
    fn the_overall_state_names_the_meshs_profiles() {
        let draw = H4TracerDraw {
            shape: 0.0,
            ngon_sides: 0.0,
            appearance: 64.0,
            percentile_step: 0.25,
            capped_length: 4.0,
            offset: 0.0,
            game_time: 1.5,
            uv_tiling: [1.0, 1.0],
            uv_scroll: [0.0, 0.0],
            uv_offset: [0.0, 0.0],
            origin: [1.0, 2.0, 3.0],
            direction: [0.0, 0.0, 1.0],
            fade: [0.0; 4],
            inputs: std::array::from_fn(|at| at as f32),
            strips: 1,
            states: vec![[0; 16]; 5],
        };
        let wide = trail_members(&draw, TRAIL_PROFILES);
        let exact = trail_members(&draw, 5);
        let value = |members: &[(String, Vec<f32>)], name: &str| members.iter().find(|(known, _)| known == name).map(|(_, value)| value.clone());
        assert_eq!(value(&wide, "vs_tracerOverallState.numProfiles"), Some(vec![128.0]));
        assert_eq!(value(&exact, "vs_tracerOverallState.numProfiles"), Some(vec![5.0]));
        let differing = wide.iter().zip(&exact).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 1);
        assert_eq!(value(&wide, "vs_tracerOverallState.inputs[18].value"), None);
        assert_eq!(TRAIL_PROFILES, 128);
    }

    /// The rows go in order (the control: a row past the strip's eight is
    /// not written).
    #[test]
    fn the_strip_rows_go_in_order() {
        let member = UniformMember { name: "vs_tracerStrip.row".to_owned(), ty: ValueType::Float, offset: 0, stride: 16, count: 8 };
        let mut bytes = vec![0u8; 128];
        write_rows(&mut bytes, &member, "");
        assert_eq!(f32::from_le_bytes(bytes[112..116].try_into().unwrap()), 7.0);
        let past = UniformMember { name: "vs_tracerStrip.row[8]".to_owned(), ty: ValueType::Int, offset: 0, stride: 0, count: 1 };
        let mut none = vec![0u8; 4];
        write_rows(&mut none, &past, "[8]");
        assert_eq!(none, [0; 4]);
    }
}
