//! Halo 3's, ODST's and Reach's particles, for levels, object previews and
//! weather. The simulation leaves each particle's state; the kit's own
//! `particle_render` (Reach's cheap ones: its `static_default`) makes the
//! corners and the colors from it (`c_particle_emitter_gpu::render`, Reach
//! Sapien 0x140B8B3B0).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::PassScope;
use blam_shade::shader_library::VertexType;
use blam_sim::effects::effect_world::{PartKey, RunningPart};
use blam_sim::effects::particles::sim::ParticleWorld;
use blam_sim::effects::particles::system::ParticleSystemDefinition;
use blam_sim::effects::particles::{LiveEmitter, LiveParticle, ParticleLook, SpriteShader};
use blam_sim::render::render_exposure::probe_of_lighting;
use blam_sim::render::render_view::View;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::unit_vector_quantization::pack_dec3n;
use blam_tags::render_method::AlphaBlendMode;

use super::effect_feed::{
    DefinitionId, EffectStage, EffectStageDraw, EffectViewTerms, ParticleDrawProperties, ParticleFog, carried_shown, in_stored_pvs,
    stage_with_effects,
};
use super::particle_emitter::{SOLID_PARTICLE_ENTRY, default_probe_lighting, screen_constants};
use crate::gpu_particle::common_gpu::{pack_argb8, pack_half2, pack_ushort2n};
use crate::gpu_particle::contrail_gpu::pack_initial_color;
use crate::gpu_particle::particle_block_halo4::H4ParticleModel;
use crate::gpu_particle::particle_emitter_gpu_halo4::{
    EffectBatch, EffectRoute, NativeConstants, NativeEffectDraw, NativeMaterial, PARTICLE_STATE, billboard_indices, sort_key, storage_of,
};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_distortions::DISTORTION_ENTRY;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_object_model::PrtKind;
use crate::render::render_quad_batches::quad_mesh;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawStage, Read, StageDesc, TargetRef, TargetSet};
use crate::render::render_structure::LightKind;
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_view_features::FeatureGame;
use crate::render::views::game_views::{Halo3Game, ReachGame};
use crate::render_methods::engine_rows::fade_depth_constants;
use crate::render_methods::gen3_entries::{EntrySpec, ShaderEntry, StateRule, halo3::odst_particle_entry};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, guarded_result};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, Pass, StorageData, VertexKind};

/// `_max_sprite_frames` and `_max_mesh_variants` (`particle_render_state.fx`).
const MOST_LISTED: usize = 15;

/// `s_raw_particle_state`, in words.
type RawParticle = [u32; 20];

/// The rows of one draw, in the order [`emitter_rows`] writes them.
const TO_WORLD: usize = 0;
const FADE: usize = 3;
const UV_SCROLL: usize = 4;
const LIGHTING: usize = 5;
const DEPTH: usize = 15;
const SCREEN: usize = 16;
const DRAW_ROWS: usize = 17;

/// Which picture a look's particles go to.
pub(super) fn route_of(shader: &SpriteShader) -> EffectRoute {
    if shader.distortion.is_some() {
        EffectRoute::Distortion
    } else if shader.alpha_test || shader.blend == AlphaBlendMode::Opaque {
        // Opaque debris must cover what is later drawn behind it.
        EffectRoute::Solid
    } else {
        EffectRoute::Sorted
    }
}

fn entry_of(route: EffectRoute) -> EntryName {
    match route {
        EffectRoute::Sorted => TRANSPARENT_ENTRY,
        EffectRoute::Solid => SOLID_PARTICLE_ENTRY,
        EffectRoute::Distortion => DISTORTION_ENTRY,
    }
}

/// By vertex type, `uses cheap shader` and route.
fn entry_spec(model: bool, cheap: bool, route: EffectRoute) -> &'static [EntrySpec] {
    static SPECS: LazyLock<[[[[EntrySpec; 1]; 3]; 2]; 2]> = LazyLock::new(|| {
        [VertexType::Particle, VertexType::ParticleModel].map(|vertex| {
            ["default", "static_default"].map(|entry| {
                [EffectRoute::Sorted, EffectRoute::Solid, EffectRoute::Distortion].map(|route| {
                    [EntrySpec {
                        entry: entry_of(route),
                        shader: ShaderEntry::Effect { entry, vertex },
                        vertex: VertexKind::World,
                        layout: placeholder_layout().id(),
                        when: |_| true,
                        state: StateRule::Effect,
                        scope: PassScope::Screen,
                    }]
                })
            })
        })
    });
    let route = match route {
        EffectRoute::Sorted => 0,
        EffectRoute::Solid => 1,
        EffectRoute::Distortion => 2,
    };
    &SPECS[usize::from(model)][usize::from(cheap)][route]
}

/// The states of `c_particle_emitter_gpu::render` over the blend's own: `double-sided`
/// alone lifts the cull (`0x140B402A0(1)`), and a distortion draws without a
/// depth test, its shader looking at the depth picture itself.
fn state_of(own: &PassState, look: &ParticleLook, route: EffectRoute) -> PassState {
    let mut state = own.clone();
    state.cull = if look.double_sided { CullKey::NONE } else { CullKey::BACK };
    state.depth_write = route == EffectRoute::Solid;
    if route == EffectRoute::Distortion {
        state.depth_compare = CompareKey::new(wgpu::CompareFunction::Always);
        state.write_mask.fill(wgpu::ColorWrites::ALL.bits() as u8);
        return state;
    }
    let writes_alpha = matches!(look.shader.blend, AlphaBlendMode::Opaque | AlphaBlendMode::AlphaBlend | AlphaBlendMode::PreMultipliedAlpha);
    let mask = if writes_alpha { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::COLOR };
    // A target the shader leaves alone (`ldr_only`) stays masked.
    for own in state.write_mask.iter_mut().filter(|own| **own != 0) {
        *own = mask.bits() as u8;
    }
    state
}

/// A particle model as `mesh_vertices` and `g_all_mesh_variants` hold it.
struct ParticleMesh {
    vertices: StorageData,
    /// `m_mesh_variant_list__count__max_size`, then each variant's first and
    /// last vertex.
    variants: Vec<[f32; 4]>,
    vertex_count: u32,
    position: [[f32; 4]; 2],
    texcoord: [f32; 4],
}

/// The meshes are triangle lists here, so one particle's vertices are its
/// indices: the shader holds a shorter variant at its last vertex.
fn particle_mesh(meshes: &[Vec<blam_tags::ParticleVertex>], reach: bool) -> Option<ParticleMesh> {
    let mut vertices = Vec::new();
    let mut variants = Vec::new();
    for mesh in meshes.iter().take(MOST_LISTED).filter(|mesh| !mesh.is_empty()) {
        variants.push((vertices.len(), vertices.len() + mesh.len() - 1));
        vertices.extend_from_slice(mesh);
    }
    let max_size = variants.iter().map(|(first, last)| last - first + 1).max()?;
    if reach {
        let model = H4ParticleModel::of(&blam_tags::ParticleModelStrip { vertices, variants, max_size })?;
        let listed = model.variants[0][0] as usize;
        return Some(ParticleMesh {
            vertices: storage_of(&model.vertices),
            variants: model.variants[..=listed].to_vec(),
            vertex_count: model.vertex_count,
            position: model.position,
            texcoord: model.texcoord,
        });
    }
    let raw: Vec<[f32; 8]> = vertices.iter().map(|vertex| {
        let (position, normal, uv) = (vertex.position, vertex.normal, vertex.texcoord);
        [position.x, position.y, position.z, uv.x, uv.y, normal.i, normal.j, normal.k]
    }).collect();
    let listed = [variants.len() as f32, max_size as f32, 0.0, 0.0];
    Some(ParticleMesh {
        vertices: storage_of(&raw),
        variants: [listed].into_iter().chain(variants.iter().map(|&(first, last)| [first as f32, last as f32, 0.0, 0.0])).collect(),
        vertex_count: u32::try_from(max_size).ok()?,
        position: [[1.0, 1.0, 1.0, 0.0], [0.0; 4]],
        texcoord: [1.0, 1.0, 0.0, 0.0],
    })
}

fn scalar(value: f32) -> [f32; 4] {
    [value, 0.0, 0.0, 0.0]
}

/// `m_appearance_flags` and `m_animation_flags`, the bits the shader reads.
fn flags_of(look: &ParticleLook) -> [u32; 2] {
    let bits = |of: &[(u32, bool)]| of.iter().fold(0, |flags, &(bit, on)| flags | u32::from(on) << bit);
    [
        bits(&[
            (0, look.flip_u),
            (1, look.flip_v),
            (2, look.random_rotation),
            (5, look.vertical),
            (6, look.intensity_fades),
            (7, look.edge_fade.is_some()),
            (8, look.blur_aspect.is_some()),
            (9, look.double_sided),
            (15, look.model.is_some()),
        ]),
        bits(&[(0, look.one_shot), (1, look.backwards)]),
    ]
}

/// `particle_render_registers.fx` and the externs of `particle_render`, those
/// a look fixes and the places of those a draw gives.
fn constants_of(look: &ParticleLook, mesh: Option<&ParticleMesh>, reach: bool) -> NativeConstants {
    let mut constants = NativeConstants::empty();
    let model = f32::from(u8::from(mesh.is_some()));
    constants.value("hidden_from_compiler", [f32::NAN, model, f32::NAN, f32::NAN]);
    // The observer stands still: the camera's own motion stretches nothing.
    constants.value("g_motion_blur_state.m_observer_velocity", [0.0; 4]);
    constants.value("g_motion_blur_state.m_observer_rotation", [0.0; 4]);
    constants.value("g_motion_blur_state.m_motion_blur_aspect_scale", scalar(look.blur_aspect.unwrap_or(0.0)));
    constants.value("g_sprite.m_corner", look.corner);
    let [appearance, animation] = flags_of(look);
    let vertices = mesh.map_or(4, |mesh| mesh.vertex_count);
    for (member, value) in [
        ("m_main_flags", 0.0),
        ("m_appearance_flags", appearance as f32),
        ("m_animation_flags", animation as f32),
        ("m_first_person", 0.0),
        ("m_curvature", look.curvature),
        // The scroll comes from the simulation's clock, already multiplied.
        ("m_game_time", 1.0),
        ("m_billboard_type", look.billboard as i32 as f32),
        ("m_vertex_count", vertices as f32),
    ] {
        constants.value(format!("g_render_state.{member}"), scalar(value));
    }
    if reach {
        constants.value("g_render_state.custom_vertex_0", [0.0, 0.0, 1.0, 0.0]);
        constants.value("g_render_state.custom_vertex_1", [1.0, 1.0, 0.0, 1.0]);
        constants.value("depth_transform", [1.0, 1.0, 0.0, 0.0]);
    }
    let frames = &look.frames[..look.frames.len().min(MOST_LISTED)];
    constants.value("g_all_sprite_frames.m_sprite_frame_list__count__max_size", [frames.len() as f32, MOST_LISTED as f32, 0.0, 0.0]);
    for (index, frame) in frames.iter().enumerate() {
        constants.value(format!("g_all_sprite_frames.m_sprite_frames[{index}].m_data"), *frame);
    }
    if let Some(mesh) = mesh {
        constants.value("g_all_mesh_variants.m_mesh_variant_list__count__max_size", mesh.variants[0]);
        for (index, variant) in mesh.variants[1..].iter().enumerate() {
            constants.value(format!("g_all_mesh_variants.m_mesh_variants[{index}].m_data"), *variant);
        }
        constants.value("Position_Compression_Scale", mesh.position[0]);
        constants.value("Position_Compression_Offset", mesh.position[1]);
        constants.value("UV_Compression_Scale_Offset", mesh.texcoord);
    }
    // The index list numbers the particles, and the simulation has collided.
    constants.value("particle_index_range", [0.0; 4]);
    constants.value("collision", [0.0; 4]);

    constants.draw.push(("local_to_world".to_owned(), TO_WORLD..TO_WORLD + 3));
    constants.row("g_render_state.m_fade.m__near_range__near_cutoff__edge_range__edge_cutoff", FADE);
    constants.row("g_render_state.m_uv_scroll_rate", UV_SCROLL);
    for index in 0..10 {
        constants.row(format!("p_lighting_constant_{index}"), LIGHTING + index);
        constants.row(format!("v_lighting_constant_{index}"), LIGHTING + index);
    }
    constants.row("depth_constants", DEPTH);
    constants.row("screen_constants", SCREEN);
    constants.row("UserParameter_screen_constants", SCREEN);
    constants
}

/// The kit's `particle_render` for `look`, reading the frame's states.
fn particle_material(build: &MaterialBuild<'_>, game: GameId, look: &ParticleLook, mesh: Option<&ParticleMesh>) -> Result<NativeMaterial, String> {
    let reach = game == GameId::HaloReach;
    let route = route_of(&look.shader);
    let cheap = look.cheap && match game {
        GameId::Halo3Odst => odst_particle_entry(look.cheap) == "static_default",
        GameId::HaloReach => true,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::Halo3 | GameId::Halo4 | GameId::Halo5 | GameId::HaloCeSpeartest | GameId::CampaignEvolved => false,
    };
    let inputs = SurfaceInputs {
        storage: mesh.map(|mesh| ("mesh_vertices", mesh.vertices.clone())).into_iter().collect(),
        ..SurfaceInputs::default()
    };
    let specs = entry_spec(mesh.is_some(), cheap, route);
    let inner = Gen3Material::new(build, &look.shader.material, specs, LightKind::None, PrtKind::None, inputs)?;
    let base = inner.entry(entry_of(route), VertexKind::World).map(|entry| entry.pass.clone()).ok_or("the particle shader has no pass")?;
    let interface = base.interface.as_deref().ok_or("the particle shader has no interface")?;
    let binding = interface.buffers.iter().find(|buffer| buffer.name == PARTICLE_STATE)
        .ok_or_else(|| format!("the particle shader does not read {PARTICLE_STATE}"))?.binding;
    let own = Arc::new(Pass {
        vertex: base.vertex.clone(),
        fragment: base.fragment.clone(),
        layout: base.layout,
        interface: base.interface.clone(),
        state: state_of(&base.state, look, route),
        rows: base.rows,
    });
    Ok(NativeMaterial::over(build, inner, own, binding, constants_of(look, mesh, reach)))
}

/// One look's scene instance and what its draws need of it.
#[derive(Clone, Copy)]
pub(super) struct ParticleDraw {
    pub instance: u32,
    pub route: EffectRoute,
    /// The vertices of one particle's model; none for a sprite.
    model: Option<u32>,
    reach: bool,
}

/// A look's material before it has its place in the scene, so that looks can
/// be made at once.
pub(super) struct PreparedParticle {
    passes: Arc<NativeMaterial>,
    route: EffectRoute,
    model: Option<u32>,
    reach: bool,
}

impl PreparedParticle {
    pub fn of(build: &MaterialBuild<'_>, game: GameId, look: &ParticleLook) -> Result<Self, String> {
        let reach = game == GameId::HaloReach;
        let mesh = look.model.as_deref().map(|meshes| particle_mesh(meshes, reach).ok_or("its model has no triangles")).transpose()?;
        let passes = guarded_result(build.tags, None, || particle_material(build, game, look, mesh.as_ref()))?;
        Ok(Self { passes: Arc::new(passes), route: route_of(&look.shader), model: mesh.map(|mesh| mesh.vertex_count), reach })
    }

    /// Its instance on `layer`.
    pub fn placed(self, sink: &mut SceneSink, layer: Layer) -> ParticleDraw {
        let Self { passes, route, model, reach } = self;
        let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
        let mesh_id = sink.mesh(quad_mesh(material));
        let instance = sink.instance(Instance {
            mesh: mesh_id,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: Default::default(),
            cluster: None,
            tags: DrawableTags::PARTICLES,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::None,
            layer,
        });
        ParticleDraw { instance, route, model, reach }
    }
}

/// One view's particles as the shader reads them, and the draws of them.
pub(super) struct ParticleGather<'a> {
    view: &'a View,
    default_light: [[f32; 4]; 10],
    /// `depth_constants` and `screen_constants`.
    rows: [[f32; 4]; 2],
    states: Vec<RawParticle>,
    emitters: Vec<LiveEmitter>,
}

/// The draws of one route and the index list they take ranges of.
#[derive(Default)]
pub(super) struct ParticleDraws {
    draws: Vec<EffectStageDraw>,
    indices: Vec<u32>,
}

impl ParticleDraws {
    pub fn stage(self, storage: StorageData, terms: Arc<EffectViewTerms>) -> Option<Arc<EffectStage>> {
        (!self.draws.is_empty()).then(|| Arc::new(EffectStage::new(self.draws, self.indices, storage, terms)))
    }
}

impl<'a> ParticleGather<'a> {
    pub fn new(view: &'a View, terms: &EffectViewTerms) -> Self {
        let [across, down, span] = screen_constants(view);
        Self {
            view,
            default_light: terms.studio_lighting.unwrap_or_else(default_probe_lighting),
            rows: [fade_depth_constants(view), [across, down, span, 0.0]],
            states: Vec::new(),
            emitters: Vec::new(),
        }
    }

    pub fn storage(&self) -> StorageData {
        storage_of(&self.states)
    }

    /// The emitters of one part, a draw each, their alpha scaled by `weight`.
    pub fn add(&mut self, world: &ParticleWorld, part: &RunningPart<'_, ParticleSystemDefinition>, draw: &ParticleDraw, weight: f32, out: &mut ParticleDraws) {
        let definition = &**part.definition;
        let [.., x, y, z] = part.now.frame;
        let mut emitters = std::mem::take(&mut self.emitters);
        self.live(world, part.key, &mut emitters);
        for emitter in emitters.drain(..) {
            // Reach sorts each emitter by itself.
            let center = if draw.reach { emitter.center } else { [x, y, z] };
            let Some(indices) = self.pack(draw, &emitter, weight, &mut out.indices) else { continue };
            // A weather is a world of its own, whose keys start over.
            #[cfg(test)]
            if !definition.weather {
                crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Particles, part.key);
            }
            let lighting = lighting_rows(emitter.lighting.as_ref().unwrap_or(&self.default_light), draw.reach);
            let rows = emitter_rows(&definition.look, &emitter, &lighting, self.rows);
            let sort = sort_key(self.view, definition.look.shader.sort_layer, definition.sort.offset(), center);
            let native = NativeEffectDraw { owner: part.now.object, rows: rows.into() };
            let mut submission = EffectStageDraw::new(draw.instance, indices, Some(sort)).with_native(native);
            submission.particle = ParticleDrawProperties { center: Some(center), bucketed: emitter.bucketed, ..ParticleDrawProperties::default() };
            out.draws.push(submission);
        }
        self.emitters = emitters;
    }

    fn live(&self, world: &ParticleWorld, key: PartKey, emitters: &mut Vec<LiveEmitter>) {
        emitters.clear();
        world.live(key, self.view, emitters);
    }

    /// Appends the particles that show and their triangles; the range of those.
    fn pack(&mut self, draw: &ParticleDraw, emitter: &LiveEmitter, weight: f32, indices: &mut Vec<u32>) -> Option<Range<u32>> {
        let first = u32::try_from(self.states.len()).ok()?;
        let shown = emitter.particles.iter().filter(|particle| particle.size > 0.0 && particle.color[3] * weight > 0.0);
        self.states.extend(shown.map(|particle| pack_particle(particle, weight, draw.reach)));
        let count = u32::try_from(self.states.len()).ok()? - first;
        if count == 0 {
            return None;
        }
        let start = u32::try_from(indices.len()).ok()?;
        match draw.model {
            // `default_vs` divides the index by `m_vertex_count`.
            Some(vertices) => indices.extend(first.checked_mul(vertices)?..(first + count).checked_mul(vertices)?),
            None => indices.extend(billboard_indices(count).map(|index| 4 * first + index)),
        }
        Some(start..u32::try_from(indices.len()).ok()?)
    }
}

/// `pack_particle_state` (`particle_pack.fx`). Reach's animation word holds two
/// numbers more, and Halo 3's and ODST's state ends in a word of padding.
fn pack_particle(state: &LiveParticle, weight: f32, reach: bool) -> RawParticle {
    let [x, y, z] = state.position.map(f32::to_bits);
    let [vx, vy, vz] = state.velocity;
    let [_, _, first, second] = state.random;
    let [third, fourth, fifth, sixth] = state.random2;
    let [red, green, blue] = std::array::from_fn(|channel| {
        let initial = state.initial_color[channel];
        if initial > 0.0 { state.color[channel] / initial } else { 0.0 }
    });
    let head = [
        x,
        y,
        z,
        state.size.to_bits(),
        pack_half2(vx, vy),
        pack_half2(vz, state.aspect),
        // The seeds: the shader's mirrors are bit 0 of 256 times the first three.
        pack_ushort2n(first, second),
        pack_ushort2n(third, fourth),
        pack_ushort2n(fifth, sixth),
        0,
        pack_ushort2n(state.physical_rotation, state.manual_rotation),
        pack_ushort2n(state.animated_frame, state.manual_frame),
        pack_half2(state.birth_time, state.inverse_lifespan),
        pack_half2(state.age, state.intensity),
        pack_half2(state.rotation_rate, state.frame_rate),
    ];
    let points = pack_ushort2n(state.black_point, state.palette);
    let axis = pack_dec3n(state.axis[0], state.axis[1], state.axis[2]);
    let color = pack_argb8([red, green, blue, state.color[3] * weight]);
    let [red, green, blue, _] = state.initial_color;
    let initial = pack_initial_color([red, green, blue]);
    let tail = if reach {
        [pack_half2(state.simulation[0], state.simulation[1]), points, axis, color, initial]
    } else {
        [points, axis, color, initial, 0]
    };
    let mut words = [0; 20];
    words[..15].copy_from_slice(&head);
    words[15..].copy_from_slice(&tail);
    words
}

/// The ten lighting constants of Halo 3 and ODST. Reach's particles take the
/// probe's direction, bright and dark on the pixel and its ambient on the
/// vertex.
fn lighting_rows(lighting: &[[f32; 4]; 10], reach: bool) -> [[f32; 4]; 10] {
    if !reach {
        return *lighting;
    }
    let probe = probe_of_lighting(lighting);
    let mut rows = [[0.0; 4]; 10];
    for (row, [x, y, z]) in rows.iter_mut().zip([probe.direction, probe.bright, probe.dark, probe.ambient]) {
        *row = [x, y, z, 0.0];
    }
    rows
}

fn emitter_rows(look: &ParticleLook, emitter: &LiveEmitter, lighting: &[[f32; 4]; 10], [depth, screen]: [[f32; 4]; 2]) -> [[f32; 4]; DRAW_ROWS] {
    let mut rows = [[0.0; 4]; DRAW_ROWS];
    // `mul(local_to_world, float4(position, 1))`: a row for each world axis.
    for (axis, row) in rows[TO_WORLD..FADE].iter_mut().enumerate() {
        *row = emitter.to_world.map(|column| column[axis]);
    }
    let [near_range, near_cutoff] = emitter.near;
    let [edge_range, edge_cutoff] = look.edge_fade.unwrap_or_default();
    rows[FADE] = [near_range, near_cutoff, edge_range, edge_cutoff];
    let [across, down] = emitter.scroll;
    rows[UV_SCROLL] = [across, down, 0.0, 0.0];
    rows[LIGHTING..DEPTH].copy_from_slice(lighting);
    rows[DEPTH] = depth;
    rows[SCREEN] = screen;
    rows
}

/// The scene instances of a world's particles, one per system definition.
#[derive(Clone)]
pub struct MethodParticles {
    looks: HashMap<DefinitionId, ParticleDraw>,
    /// Reach's fogged shaders read the level's fog table.
    reads_fog: bool,
    /// Halo 3 and ODST draw into the dark target too.
    dark: bool,
}

impl MethodParticles {
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let game = cx.known_game()?;
        if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) {
            return Ok(None);
        }
        let mut layer = Self { looks: HashMap::new(), reads_fog: false, dark: game != GameId::HaloReach };
        let build = cx.materials()?;
        let definitions = &cx.effects.runnable().particles;
        let prepared = cx.map(definitions, |definition| {
            let made = PreparedParticle::of(build, game, &definition.look);
            Ok(made.map_err(|why| cx.note(format!("particle shader: {why}"))).ok())
        })?;
        for (definition, prepared) in definitions.iter().zip(prepared) {
            let Some(prepared) = prepared else { continue };
            layer.reads_fog |= definition.look.shader.reach_fog;
            layer.looks.entry(DefinitionId::of(definition)).or_insert_with(|| prepared.placed(sink, Layer::Particles));
        }
        Ok((!layer.looks.is_empty()).then_some(layer))
    }

    /// The draws of the wanted routes: those that blend or distort, and the
    /// solid ones.
    fn gather(&self, cx: &FrameContext<'_>, terms: &EffectViewTerms, distorting: bool) -> ([ParticleDraws; 2], StorageData) {
        let world = &cx.sim.effects.particles;
        let mut gather = ParticleGather::new(&cx.input.view, terms);
        let mut draws = [ParticleDraws::default(), ParticleDraws::default()];
        for part in world.parts() {
            let Some(draw) = self.looks.get(&DefinitionId::of(part.definition)) else { continue };
            if (draw.route == EffectRoute::Distortion) != distorting || !carried_shown(cx.input, cx.world.objects, part.now.object) {
                continue;
            }
            // Each emitter is tested against the view by its own radius, as
            // `submit` does, and nothing else culls the system.
            let location = part.definition.walk_location(part.pvs_location());
            if !in_stored_pvs(cx, location).unwrap_or(true) {
                continue;
            }
            gather.add(world, &part, draw, 1.0, &mut draws[usize::from(draw.route == EffectRoute::Solid)]);
        }
        let storage = gather.storage();
        (draws, storage)
    }

    /// Appended to the one distortion map before its copy and apply.
    pub(crate) fn distortion<G: FeatureGame>(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        if !self.has_distortion() {
            return None;
        }
        let terms = Arc::new(G::effect_terms(cx));
        let ([distorting, _], storage) = self.gather(cx, &terms, true);
        distorting.stage(storage, terms)
    }

    pub(crate) fn warm_distortion<G: FeatureGame>(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        self.warm(EffectRoute::Distortion, Arc::new(G::effect_terms(cx)))
    }

    pub(crate) fn has_distortion(&self) -> bool {
        self.looks.values().any(|look| look.route == EffectRoute::Distortion)
    }

    /// Whether what `effects` draws samples the view's fog table.
    pub(crate) fn reads_fog_table(&self, effects: &EffectStage) -> bool {
        self.reads_fog && matches!(&effects.terms.fog, ParticleFog::Reach(_))
    }

    /// Every material of a route on one empty triangle: no particle need live.
    fn warm(&self, route: EffectRoute, terms: Arc<EffectViewTerms>) -> Option<Arc<EffectStage>> {
        let (batch, storage) = EffectBatch::warm(self.looks.values().filter(|look| look.route == route).map(|look| look.instance));
        batch.stage_with(storage, terms)
    }

    fn color_stage(&self, solid: bool, effects: Arc<EffectStage>) -> StageDesc {
        let mut color = vec![TargetRef::Hdr];
        if self.dark {
            color.push(TargetRef::Frame(TargetId::Dark));
        }
        let targets = TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let mut stage = if solid {
            let draw = DrawStage { entry: SOLID_PARTICLE_ENTRY, order: DrawOrder::FrontToBack, ..DrawStage::default() };
            StageDesc { targets, ..StageDesc::draw(StageId::SolidParticles, draw) }
        } else {
            transparents_stage(StageId::Transparents, targets, TRANSPARENT_ENTRY)
        };
        if self.reads_fog_table(&effects) {
            stage.reads.push((TargetRef::Frame(TargetId::FogTable), Read::Material));
        }
        stage_with_effects(stage, effects)
    }

    fn stages<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, slot: G::Slot) {
        let terms = Arc::new(G::effect_terms(cx));
        let ([sorted, solid], storage) = self.gather(cx, &terms, false);
        if let Some(effects) = solid.stage(storage.clone(), terms.clone()) {
            out.push(slot, self.color_stage(true, effects));
        }
        if let Some(effects) = sorted.stage(storage, terms) {
            out.push(G::TRANSPARENTS, self.color_stage(false, effects));
        }
    }

    fn warm_stages<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, slot: G::Slot) {
        let terms = Arc::new(G::effect_terms(cx));
        if let Some(effects) = self.warm(EffectRoute::Solid, terms.clone()) {
            out.push(slot, self.color_stage(true, effects));
        }
        if let Some(effects) = self.warm(EffectRoute::Sorted, terms) {
            out.push(G::TRANSPARENTS, self.color_stage(false, effects));
        }
    }
}

impl LayerOutput for MethodParticles {
    fn rebase(&mut self, at: SceneBase) {
        for look in self.looks.values_mut() {
            look.instance += at.instance;
        }
    }
}

macro_rules! feature {
    ($($game:ty => $solid:expr),+ $(,)?) => {$(
        impl FrameFeature<$game> for MethodParticles {
            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.stages::<$game>(cx, out, $solid);
            }

            fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.warm_stages::<$game>(cx, out, $solid);
            }
        }
    )+};
}

feature!(
    Halo3Game => Halo3Slot::SolidParticles,
    ReachGame => ReachSlot::SolidParticles,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench;
    use crate::render_methods::render_method_submit::MaterialPasses;

    #[test]
    fn a_blend_and_its_options_choose_the_picture() {
        let plain = SpriteShader::plain;
        assert!(route_of(&plain(AlphaBlendMode::AlphaBlend)) == EffectRoute::Sorted);
        assert!(route_of(&plain(AlphaBlendMode::Opaque)) == EffectRoute::Solid, "it covers what is later drawn behind it");
        assert!(route_of(&SpriteShader { alpha_test: true, ..plain(AlphaBlendMode::AlphaBlend) }) == EffectRoute::Solid);
        assert!(route_of(&SpriteShader { distortion: Some(1.0), ..plain(AlphaBlendMode::Additive) }) == EffectRoute::Distortion);
    }

    #[test]
    fn warm_stages_hold_every_look_without_live_particles() {
        let draw = |instance, route| ParticleDraw { instance, route, model: None, reach: false };
        let looks = [EffectRoute::Sorted, EffectRoute::Solid, EffectRoute::Distortion].into_iter().zip(0u32..);
        let looks = looks.map(|(route, instance)| (DefinitionId::of(&Arc::new(instance)), draw(instance, route))).collect();
        let layer = MethodParticles { looks, reads_fog: false, dark: true };
        for (route, instance, id) in [(EffectRoute::Sorted, 0, StageId::Transparents), (EffectRoute::Solid, 1, StageId::SolidParticles)] {
            let effects = layer.warm(route, Arc::default()).expect("a loaded look");
            assert_eq!(effects.draws.iter().map(|draw| (draw.instance, draw.indices.clone())).collect::<Vec<_>>(), [(instance, 0..3)]);
            let stage = layer.color_stage(route == EffectRoute::Solid, effects);
            assert_eq!(stage.id, id);
            assert_eq!(stage.targets.color, [TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)]);
            assert_eq!(stage.depth_read_only, route == EffectRoute::Sorted);
        }
        let distorting = layer.warm(EffectRoute::Distortion, Arc::default()).expect("a loaded look");
        assert_eq!(distorting.draws[0].instance, 2);
    }

    /// The words stand where `unpack_particle_state` takes them from.
    #[test]
    fn a_state_packs_as_the_shader_unpacks_it() {
        let state = LiveParticle {
            position: [1.0, 2.0, 3.0], size: 0.5, velocity: [1.0, 2.0, 0.5], aspect: 1.0, random: [0.0, 0.0, 1.0, 0.0],
            random2: [1.0, 0.0, 0.0, 1.0], physical_rotation: 1.0, manual_rotation: 0.0,
            animated_frame: 0.0, manual_frame: 1.0, birth_time: 2.0, inverse_lifespan: 0.5, age: 0.5, intensity: 1.0, rotation_rate: 0.0,
            frame_rate: 1.0, simulation: [1.0, 2.0], black_point: 0.0, white_point: 1.0, palette: 1.0, axis: [0.0, 0.0, 1.0],
            color: [0.5, 1.0, 0.0, 1.0], initial_color: [1.0, 1.0, 1.0, 0.0],
        };
        let halo3 = pack_particle(&state, 1.0, false);
        assert_eq!(halo3[..4], [1.0f32, 2.0, 3.0, 0.5].map(f32::to_bits));
        assert_eq!(halo3[4..9], [0x4000_3C00, 0x3C00_3800, 0x0000_FFFF, 0x0000_FFFF, 0xFFFF_0000]);
        assert_eq!(halo3[15], 0xFFFF_0000, "the black point and the palette");
        assert_eq!(halo3[17..], [0xFF7F_FF00, 0x00FF_FFFF, 0]);
        let reach = pack_particle(&state, 0.5, true);
        assert_eq!(reach[..15], halo3[..15]);
        assert_eq!(reach[15], 0x4000_3C00, "the simulation's numbers");
        assert_eq!(reach[16..18], halo3[15..17]);
        assert_eq!(reach[18] >> 24, 127, "its weight is in the alpha");
    }

    /// With the kits of Halo 3, ODST and Reach: sprites, models, cheap ones and
    /// distortions draw through their own render methods, which read the state
    /// buffer and the draw's rows by the names we give them.
    #[test]
    fn kit_particles_draw_through_their_render_methods() {
        const PATHS: [(&str, bool); 4] = [
            (r"fx\particles\material\rocks", false),
            (r"fx\particles\distortion\distortion_ring", false),
            (r"fx\particles\models\debris\blowing_paper\blowing_paper", true),
            (r"fx\particles\models\weapons\needler_shards\needler_shards", true),
        ];
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let Some(bench) = Bench::of(game) else { continue };
            for (path, model) in PATHS {
                // Reach alone is known to ship every one of them.
                if game != GameId::HaloReach && !bench.tags.exists((b"prt3", path)) {
                    continue;
                }
                let look = bench.tags.runtime::<ParticleLook>((b"prt3", path), &()).unwrap_or_else(|error| panic!("{game:?} {path}: {error}"));
                let route = route_of(&look.shader);
                let mesh = look.model.as_deref().map(|meshes| particle_mesh(meshes, game == GameId::HaloReach).expect("triangles"));
                assert!(!model || mesh.is_some(), "{game:?} {path}: a model");
                let material = bench.with(|build| particle_material(build, game, &look, mesh.as_ref())).unwrap_or_else(|why| panic!("{game:?} {path}: {why}"));
                let pass = material.pass(entry_of(route), VertexKind::World).expect("the route's pass");
                let interface = pass.interface.as_deref().expect("an interface");
                assert!(interface.attributes.is_empty(), "{game:?} {path}: its vertices come from buffers");
                assert_eq!(interface.buffers.iter().any(|buffer| buffer.name == "mesh_vertices"), mesh.is_some(), "{game:?} {path}");
                assert_eq!(pass.state.depth_write, route == EffectRoute::Solid);
                assert_eq!(pass.state.cull == CullKey::NONE, look.double_sided);
                let rows = material.row_names();
                assert!(rows.contains(&"local_to_world"), "{game:?} {path}: {rows:?}");
                if route == EffectRoute::Distortion {
                    assert!(rows.iter().any(|name| name.ends_with("screen_constants")), "{game:?} {path}: {rows:?}");
                }
            }
        }
    }
}
