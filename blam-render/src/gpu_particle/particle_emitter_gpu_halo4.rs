//! Binding and submission of the effects that draw through the kit's own vertex
//! stage, which reads their records from a buffer: Halo 4's and H2A's, and the
//! light volumes, beams and contrails of Halo 3, ODST and Reach.

use std::ops::Range;
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::PassScope;
use blam_shade::interface::{BlockLifetime, TextureKind, UniformBlock, UniformMember, ValueType};
use blam_shade::shader_library::{PARTICLE_MODEL, STRIP_VERTICES, VertexType};
use blam_sim::effects::effect_world::RunningPart;
use blam_sim::effects::particles::shader::SpriteShader;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::camera_fx_settings::ExposureStops;
use blam_sim::render::render_view::View;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags::render_method::GlobalSortLayer;

use crate::effects::effect_feed::{EffectStage, EffectStageDraw, EffectViewTerms, stage_with_effects};
use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_distortions::DISTORTION_ENTRY;
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_stages::{DrawOrder, DrawStage, Read, StageDesc, TargetRef, TargetSet};
use crate::render::render_structure::LightKind;
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_view_features::FeatureGame;
use crate::render::views::game_views::Halo4Game;
use crate::render_methods::gen3_entries::{EntrySpec, ShaderEntry, StateRule};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, guarded_result};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialSort, MaterialTexture,
    Pass, PassRef, Sharing, SortLayer, StorageData, VertexKind, next_revision,
};

pub(crate) const PARTICLE_STATE: &str = "vs_particle_state_buffer";
pub(crate) const VOLUME_STATE: &str = "vs_light_volume_state_buffer";
pub(crate) const TRACER_STATE: &str = "vs_tracer_profile_state_buffer";
pub(crate) const SOLID: EntryName = EntryName("halo4_solid_particles");

/// Draw-local rows, in the effect pass's order. The material resolves offsets at load.
#[derive(Debug, Clone)]
pub struct NativeEffectDraw {
    pub owner: Option<ObjectIndex>,
    pub rows: Box<[[f32; 4]]>,
}

#[derive(Clone, Copy)]
pub(crate) enum NativeEffect {
    Particle { model: bool },
    Volume,
    Tracer,
    /// Halo 3's, ODST's and Reach's, templates of their render methods.
    LightVolume,
    Beam,
    Contrail,
}

impl NativeEffect {
    fn vertex(self) -> &'static str {
        match self {
            Self::Particle { model: false } => "particle",
            Self::Particle { model: true } => PARTICLE_MODEL,
            Self::Volume => "light_volume",
            Self::Tracer => "tracer",
            Self::LightVolume => "light volume",
            Self::Beam => "beam",
            Self::Contrail => "contrail",
        }
    }

    fn shader(self) -> ShaderEntry {
        let method = |vertex| ShaderEntry::Effect { entry: "default", vertex };
        match self {
            Self::Particle { .. } | Self::Volume | Self::Tracer => ShaderEntry::Technique { name: "_default", vertex_from: Some(self.vertex()) },
            Self::LightVolume => method(VertexType::LightVolume),
            Self::Beam => method(VertexType::Beam),
            Self::Contrail => method(VertexType::Contrail),
        }
    }

    fn scope(self) -> PassScope {
        match self {
            Self::Particle { model: true } => PassScope::ParticleModel,
            Self::Particle { model: false } | Self::Volume | Self::Tracer => PassScope::Surface,
            Self::LightVolume | Self::Beam | Self::Contrail => PassScope::Screen,
        }
    }

    fn buffer(self) -> &'static str {
        match self {
            Self::Particle { .. } => PARTICLE_STATE,
            Self::Volume => VOLUME_STATE,
            Self::Tracer => TRACER_STATE,
            Self::LightVolume => "vs_light_volume_profile_state_buffer",
            Self::Beam => "vs_beam_profile_state_buffer",
            Self::Contrail => "vs_contrail_profile_state_buffer",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Particle { model: false } => 0,
            Self::Particle { model: true } => 1,
            Self::Volume => 2,
            Self::Tracer => 3,
            Self::LightVolume => 4,
            Self::Beam => 5,
            Self::Contrail => 6,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EffectRoute {
    Sorted,
    Solid,
    Distortion,
}

impl EffectRoute {
    fn entry(self) -> EntryName {
        match self {
            Self::Sorted => TRANSPARENT_ENTRY,
            Self::Solid => SOLID,
            Self::Distortion => DISTORTION_ENTRY,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Sorted => 0,
            Self::Solid => 1,
            Self::Distortion => 2,
        }
    }
}

static ENTRIES: LazyLock<[[[EntrySpec; 1]; 3]; 7]> = LazyLock::new(|| {
    [
        NativeEffect::Particle { model: false },
        NativeEffect::Particle { model: true },
        NativeEffect::Volume,
        NativeEffect::Tracer,
        NativeEffect::LightVolume,
        NativeEffect::Beam,
        NativeEffect::Contrail,
    ]
    .map(|effect| {
        [EffectRoute::Sorted, EffectRoute::Solid, EffectRoute::Distortion].map(|route| {
            [EntrySpec {
                entry: route.entry(),
                shader: effect.shader(),
                vertex: VertexKind::World,
                layout: placeholder_layout().id(),
                when: |_| true,
                state: StateRule::Effect,
                scope: effect.scope(),
            }]
        })
    })
});

/// Offsets of the native rows in a pass. An optimized shader need not read
/// every member of its game's state block.
pub(crate) struct NativeConstants {
    pub fixed: Vec<(String, Vec<[f32; 4]>)>,
    pub draw: Vec<(String, Range<usize>)>,
}

impl NativeConstants {
    pub fn empty() -> Self {
        Self { fixed: Vec::new(), draw: Vec::new() }
    }

    pub fn value(&mut self, name: impl Into<String>, row: [f32; 4]) {
        self.fixed.push((name.into(), vec![row]));
    }

    pub fn row(&mut self, name: impl Into<String>, index: usize) {
        self.draw.push((name.into(), index..index + 1));
    }
}

struct DrawRows {
    fixed: Box<[(UniformMember, Vec<[f32; 4]>)]>,
    draw: Box<[(UniformMember, Range<usize>)]>,
    exposure: Option<UniformMember>,
    alternate_exposure: Option<UniformMember>,
}

impl DrawRows {
    fn of(block: &UniformBlock, constants: NativeConstants) -> Self {
        let member = |name: &str| block.members.iter().find(|member| member.name == name).cloned();
        let fixed = constants.fixed.into_iter().filter_map(|(name, rows)| Some((member(&name)?, rows))).collect();
        let draw = constants.draw.into_iter().filter_map(|(name, rows)| Some((member(&name)?, rows))).collect();
        Self {
            fixed, draw,
            exposure: member("vs_bungie_exposure"),
            alternate_exposure: member("vs_bungie_additive_scale_and_exposure"),
        }
    }

    fn write(&self, bytes: &mut [u8], draw: &NativeEffectDraw, exposure: ExposureStops) {
        for (member, rows) in &self.fixed {
            write_rows(bytes, member, rows);
        }
        for (member, range) in &self.draw {
            if let Some(rows) = draw.rows.get(range.clone()) {
                write_rows(bytes, member, rows);
            }
        }
        if let Some(member) = &self.exposure {
            write_rows(bytes, member, &[exposure.exposure()]);
        }
        if let Some(member) = &self.alternate_exposure {
            write_rows(bytes, member, &[exposure.alt_exposure()]);
        }
    }
}

/// The pass already wrote its material's values. Patch only the native
/// members, without clearing their neighbors or resolving another name.
fn write_rows(bytes: &mut [u8], member: &UniformMember, rows: &[[f32; 4]]) {
    let (columns, lanes) = match member.ty {
        ValueType::Float | ValueType::Int | ValueType::UInt => (1, 1),
        ValueType::Vec2 | ValueType::IVec2 | ValueType::UVec2 => (1, 2),
        ValueType::Vec3 | ValueType::IVec3 | ValueType::UVec3 => (1, 3),
        ValueType::Vec4 | ValueType::IVec4 | ValueType::UVec4 => (1, 4),
        ValueType::Mat3 => (3, 3),
        ValueType::Mat4 => (4, 4),
        ValueType::Mat4x3 => (4, 3),
    };
    let count = member.count.max(1) as usize;
    for (index, row) in rows.iter().take(count * columns).enumerate() {
        let start = member.offset as usize + index / columns * member.stride as usize + index % columns * 16;
        for (lane, &value) in row.iter().take(lanes).enumerate() {
            let word = match member.ty {
                ValueType::Int | ValueType::IVec2 | ValueType::IVec3 | ValueType::IVec4 => (value as i32).to_ne_bytes(),
                ValueType::UInt | ValueType::UVec2 | ValueType::UVec3 | ValueType::UVec4 => (value as u32).to_ne_bytes(),
                ValueType::Float | ValueType::Vec2 | ValueType::Vec3 | ValueType::Vec4 |
                ValueType::Mat3 | ValueType::Mat4 | ValueType::Mat4x3 => value.to_ne_bytes(),
            };
            let offset = start + lane * 4;
            if let Some(writable) = bytes.get_mut(offset..offset + 4) {
                writable.copy_from_slice(&word);
            }
        }
    }
}

/// The same shader material works for every running copy. The submitted
/// owner, records and ranges come from the immutable packet for this view.
pub(crate) struct NativeMaterial {
    revision: u64,
    inner: Arc<dyn MaterialPasses>,
    /// The inner material's pass in the state its draws have.
    own: Option<PassRef>,
    binding: u32,
    constants: Option<DrawRows>,
}

impl NativeMaterial {
    fn load(cx: &MaterialBuild<'_>, shader: &SpriteShader, kind: NativeEffect, route: EffectRoute, mut constants: NativeConstants, inputs: SurfaceInputs, cull: CullKey) -> Result<Self, String> {
        let specs = &ENTRIES[kind.index()][route.index()];
        let inner = Gen3Material::new(cx, &shader.material, specs, LightKind::None, PrtKind::None, inputs)?;
        let base = inner.entry(route.entry(), VertexKind::World).map(|entry| entry.pass.clone())
            .ok_or_else(|| format!("{} has no pass", kind.vertex()))?;
        let interface = base.interface.as_deref()
            .ok_or_else(|| format!("{} has no shader interface", kind.vertex()))?;
        let binding = interface.buffers.iter().find(|buffer| buffer.name == kind.buffer())
            .ok_or_else(|| format!("{} does not read {}", kind.vertex(), kind.buffer()))?.binding;
        let blend = [f32::from(shader.blend as u8), 0.0, 0.0, 0.0];
        constants.value("vs_alpha_blend_mode", blend);
        constants.value("ps_alpha_blend_mode", blend);
        constants.value("vs_hiddenFromCompilerNaN", [f32::NAN, 0.0, 0.0, f32::NAN]);
        let own = match kind {
            // They draw among the transparents, which hold the depth read only.
            NativeEffect::LightVolume | NativeEffect::Beam | NativeEffect::Contrail => Some(Arc::new(Pass {
                vertex: base.vertex.clone(),
                fragment: base.fragment.clone(),
                layout: base.layout,
                interface: base.interface.clone(),
                state: PassState { cull, depth_write: false, ..base.state.clone() },
                rows: base.rows,
            })),
            NativeEffect::Particle { .. } | NativeEffect::Volume | NativeEffect::Tracer => None,
        };
        let constants = interface.block(BlockLifetime::Draw).map(|block| DrawRows::of(block, constants));
        Ok(Self { revision: next_revision(), inner, own, binding, constants })
    }

    /// `inner` drawn by `own`, whose vertex stage reads the frame's records at
    /// `binding`.
    pub fn over(cx: &MaterialBuild<'_>, inner: Arc<dyn MaterialPasses>, own: PassRef, binding: u32, constants: NativeConstants) -> Self {
        cx.sink.stage(&own.vertex);
        let block = own.interface.as_deref().and_then(|interface| interface.block(BlockLifetime::Draw));
        let constants = block.map(|block| DrawRows::of(block, constants));
        Self { revision: next_revision(), inner, own: Some(own), binding, constants }
    }

    /// The members its draws' rows go to.
    #[cfg(test)]
    pub fn row_names(&self) -> Vec<&str> {
        self.constants.iter().flat_map(|rows| rows.draw.iter()).map(|(member, _)| member.name.as_str()).collect()
    }
}

impl MaterialPasses for NativeMaterial {
    fn revision(&self) -> u64 { self.revision }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let pass = self.inner.pass(entry, vertex)?;
        Some(self.own.clone().unwrap_or(pass))
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Draw, ..self.inner.facts(entry) }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind(entry, draw, out);
        if let Some(effect) = draw.effect {
            out.storage(self.binding, &effect.storage);
        }
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind_draw(entry, draw, out);
        if let (Some(constants), Some(effect), Some(native)) =
            (&self.constants, draw.effect, draw.effect_draw.and_then(|draw| draw.native.as_ref()))
        {
            out.patch_draw(&mut |bytes| constants.write(bytes, native, effect.terms.exposure));
        }
    }

    fn live_indices(&self, _entry: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        Some(draw.effect_draw.map_or(0..0, |effect| effect.indices.clone()))
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) { self.inner.images(visit); }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        self.inner.passes(&mut |entry, vertex, pass| visit(entry, vertex, self.own.as_ref().unwrap_or(pass)));
    }
}

pub(crate) fn native_instance(
    cx: &LoadCx<'_>, sink: &mut SceneSink, shader: &SpriteShader, kind: NativeEffect,
    route: EffectRoute, constants: NativeConstants, inputs: SurfaceInputs,
) -> Result<u32, String> {
    // Every pass of these games' effects shows both faces.
    instance_of(cx, sink, |build| NativeMaterial::load(build, shader, kind, route, constants, inputs, CullKey::NONE))
}

/// A light volume, a beam or a contrail of Halo 3, ODST or Reach. They sort
/// among the transparents and never distort.
pub(crate) fn method_instance(
    cx: &LoadCx<'_>, sink: &mut SceneSink, shader: &SpriteShader, kind: NativeEffect, cull: CullKey, constants: NativeConstants,
) -> Result<u32, String> {
    instance_of(cx, sink, |build| NativeMaterial::load(build, shader, kind, EffectRoute::Sorted, constants, SurfaceInputs::default(), cull))
}

pub(crate) fn instance_of(cx: &LoadCx<'_>, sink: &mut SceneSink, make: impl FnOnce(&MaterialBuild<'_>) -> Result<NativeMaterial, String>) -> Result<u32, String> {
    let build = cx.materials().map_err(|error| error.to_string())?;
    let material = guarded_result(build.tags, None, || make(build))?;
    let material = sink.material(MaterialEntry { passes: Arc::new(material), origin: None, wants_scope_camera: false });
    // Its real indices arrive with the frame, and only the kit's storage
    // fetch supplies the vertex. The scene's ordinary lists skip this slot.
    let part = MeshPart { kind: PartKind::Transparent, ..MeshPart::new(0, 3, material) };
    let mesh = sink.mesh(MeshDesc::new(placeholder_layout(), vec![0u8; 4], vec![0u32; 3], vec![part], Aabb::default()));
    Ok(sink.instance(Instance {
        mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None,
        fade: Default::default(), cluster: None, tags: DrawableTags::PARTICLES, pick: PickId::NONE,
        object: None, parts: PartChoice::None, layer: Layer::Particles,
    }))
}

pub(crate) fn sort_key(view: &View, layer: GlobalSortLayer, offset: f32, center: [f32; 3]) -> SortKey {
    let layer = match layer {
        GlobalSortLayer::PrePass => SortLayer::PRE,
        GlobalSortLayer::Normal | GlobalSortLayer::Invalid => SortLayer::NORMAL,
        GlobalSortLayer::PostPass => SortLayer::POST,
    };
    SortKey::new(view, &MaterialSort { layer, offset }, 0, center)
}

/// Whether the object an effect part hangs on is there to carry it. How far
/// away the object is does not matter: the games draw no part fainter for its
/// object's level of detail, and drop none with it (Halo 4 Sapien 0x1409C4FE0,
/// 0x1409BF380 and 0x1409BAC80; Halo 2 Anniversary 0x1409C3420, 0x1409BD920
/// and 0x1409B9260).
pub(crate) fn owner_shown(cx: &FrameContext<'_>, owner: Option<ObjectIndex>) -> bool {
    owner.is_none_or(|owner| owner.at() < cx.world.objects.len() && cx.world.objects.row(owner).shown)
}

/// Whether its carrier shows and the view's PVS keeps it. The view's planes are
/// the caller's to ask: a particle system's emitters are each tested by their
/// own radius ([`ParticleWorld::live`](blam_sim::effects::particles::sim::ParticleWorld::live)), as `submit` does.
pub(crate) fn part_seen<D>(cx: &FrameContext<'_>, part: &RunningPart<'_, D>) -> bool {
    if !crate::effects::effect_feed::carried_shown(cx.input, cx.world.objects, part.now.object) {
        return false;
    }
    let sphere = &part.bounds;
    // Halo 4 and Halo 2 Anniversary choose effects by the camera cluster's
    // stored PVS row (`effect_update`, Sapien 0x140653A90 and 0x140651970).
    if let Some(kept) = crate::effects::effect_feed::in_stored_pvs(cx, part.pvs_location()) {
        return kept;
    }
    if let (Some(walk), Some(_)) = (&cx.visible.walk, part.pvs_location().cluster()) {
        return cx.visible.clusters.iter().any(|cluster| walk.region.test_sphere(*cluster, engine_point(sphere.center), sphere.radius));
    }
    true
}

#[derive(Default)]
pub(crate) struct EffectBatch {
    draws: Vec<EffectStageDraw>,
    indices: Vec<u32>,
}

impl EffectBatch {
    pub fn add(&mut self, instance: u32, sort: SortKey, owner: Option<ObjectIndex>, rows: Vec<[f32; 4]>, indices: impl IntoIterator<Item = u32>) {
        let start = self.indices.len() as u32;
        self.indices.extend(indices);
        let end = self.indices.len() as u32;
        if start != end {
            self.draws.push(EffectStageDraw::new(instance, start..end, Some(sort))
                .with_native(NativeEffectDraw { owner, rows: rows.into_boxed_slice() }));
        }
    }

    /// The point the last draw's key was made of, for a sort that splits by planes.
    pub fn center_last(&mut self, center: [f32; 3]) {
        if let Some(draw) = self.draws.last_mut() {
            draw.particle.center = Some(center);
        }
    }

    pub fn stage(self, cx: &FrameContext<'_>, storage: StorageData) -> Option<Arc<EffectStage>> {
        if self.draws.is_empty() {
            return None;
        }
        self.stage_with(storage, Arc::new(Halo4Game::effect_terms(cx)))
    }

    pub fn stage_with(self, storage: StorageData, terms: Arc<EffectViewTerms>) -> Option<Arc<EffectStage>> {
        (!self.draws.is_empty()).then(|| Arc::new(EffectStage::new(self.draws, self.indices, storage, terms)))
    }

    /// Warm plans prepare draws without recording them. Every material can
    /// share one degenerate triangle and buffer; no live simulation is needed.
    pub fn warm_stage(cx: &FrameContext<'_>, instances: impl Iterator<Item = u32>) -> Option<Arc<EffectStage>> {
        let (batch, storage) = Self::warm(instances);
        batch.stage(cx, storage)
    }

    pub fn warm(instances: impl Iterator<Item = u32>) -> (Self, StorageData) {
        static STORAGE: LazyLock<StorageData> = LazyLock::new(|| storage_of(&[0u32; 32]));
        let mut draws: Vec<_> = instances.map(|instance| EffectStageDraw::new(instance, 0..3, None)).collect();
        draws.sort_unstable_by_key(|draw| draw.instance);
        (Self { draws, indices: vec![0; 3] }, STORAGE.clone())
    }

    pub fn push(self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>, route: EffectRoute, storage: StorageData) {
        if let Some(batch) = self.stage(cx, storage) {
            route.push(out, batch);
        }
    }
}

impl EffectRoute {
    pub fn push(self, out: &mut StageList<Halo4Game>, batch: Arc<EffectStage>) {
        let hdr = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let (slot, stage) = match self {
            Self::Sorted => (Halo4Slot::Transparents, transparents_stage(StageId::Transparents, hdr, TRANSPARENT_ENTRY)),
            Self::Solid => (Halo4Slot::SolidParticles, StageDesc {
                targets: hdr, depth_read_only: true, reads: vec![(TargetRef::Depth, Read::Material)],
                ..StageDesc::draw(StageId::SolidParticles, DrawStage { entry: SOLID, order: DrawOrder::FrontToBack, ..DrawStage::default() })
            }),
            // The single distortion feature clears the accumulation target
            // and applies all of its feeds together.
            Self::Distortion => return,
        };
        out.push(slot, stage_with_effects(stage, batch));
    }
}

/// A particle and a light-volume profile both use a four-vertex strip. Kits
/// swap vertices 2 and 3 in the vertex stage before fetching the corner.
pub(crate) fn billboard_indices(particles: u32) -> impl Iterator<Item = u32> {
    (0..particles).flat_map(|particle| [0, 1, 2, 2, 1, 3].map(|corner| 4 * particle + corner))
}

/// Two-sided strips: successive triangles may retain their alternate winding.
pub(crate) fn model_indices(strips: u32, vertices: u32) -> impl Iterator<Item = u32> {
    let triangles = vertices.saturating_sub(2);
    (0..strips).flat_map(move |strip| (0..triangles).flat_map(move |corner| [corner, corner + 1, corner + 2].map(|index| strip * vertices + index)))
}

/// Strips of which one side may be culled: every triangle winds as the first
/// one of its strip does. A strip starts at a multiple of [`STRIP_VERTICES`].
pub(crate) fn strip_indices(strips: u32, profiles: u32) -> impl Iterator<Item = u32> {
    let triangles = (2 * profiles).saturating_sub(2);
    (0..strips).flat_map(move |strip| {
        (0..triangles).flat_map(move |at| {
            let turned = at % 2;
            [at + turned, at + 1 - turned, at + 2].map(|index| strip * STRIP_VERTICES + index)
        })
    })
}

pub(crate) fn storage_of<T: bytemuck::Pod>(records: &[T]) -> StorageData {
    StorageData::new(Arc::from(bytemuck::cast_slice(records)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::effects::light_volumes::LightVolumeDefinition;
    use blam_sim::effects::trail_world::TrailDefinition;
    use blam_sim::tag_files::{Tags, test_kits::kit};
    use blam_tags::game::GameId;

    use crate::cache::texture_table::TextureTable;
    use crate::gpu_particle::contrail_gpu::strip_constants;
    use crate::gpu_particle::light_volume_gpu::volume_constants;
    use crate::main::load_pool::RequestSink;
    use crate::render::render_world::MaterialStores;
    use crate::render_methods::material_build::PassStore;

    /// A kit with the stores a load has.
    pub(crate) struct Bench {
        game: GameId,
        pub tags: Tags,
        stores: MaterialStores,
    }

    impl Bench {
        pub fn of(game: GameId) -> Option<Self> {
            let kit = kit(game)?;
            let tags = kit.tags();
            let stores = MaterialStores {
                shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
                passes: PassStore::default(),
                textures: TextureTable::new(kit),
                anisotropy_level: 1.0,
                sink: RequestSink::none(),
            };
            Some(Self { game, tags, stores })
        }

        pub fn with<T>(&self, make: impl FnOnce(&MaterialBuild<'_>) -> T) -> T {
            let session = self.stores.session(&self.tags);
            make(&self.stores.build(self.game, &self.tags, &session))
        }

        fn strip(&self, group: [u8; 4], path: &str, kind: NativeEffect) -> NativeMaterial {
            let trail = self.tags.runtime::<TrailDefinition>((&group, path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            let TrailDefinition::Strip(strip) = &*trail else { panic!("{path}: a strip") };
            self.method(&strip.look.shader, kind, CullKey::BACK, strip_constants())
        }

        fn volume(&self, path: &str) -> NativeMaterial {
            let volume = self.tags.runtime::<LightVolumeDefinition>((b"ltvl", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            let LightVolumeDefinition::Later(volume) = &*volume else { panic!("{path}: a later volume") };
            self.method(&volume.shader, NativeEffect::LightVolume, CullKey::NONE, volume_constants())
        }

        fn method(&self, shader: &SpriteShader, kind: NativeEffect, cull: CullKey, constants: NativeConstants) -> NativeMaterial {
            self.with(|build| NativeMaterial::load(build, shader, kind, EffectRoute::Sorted, constants, SurfaceInputs::default(), cull))
                .unwrap_or_else(|why| panic!("{}: {why}", kind.vertex()))
        }
    }

    fn numbered(material: &NativeMaterial, names: &[&str]) {
        let pass = material.pass(TRANSPARENT_ENTRY, VertexKind::World).expect("the sorted pass");
        assert!(!pass.state.depth_write);
        assert!(!pass.vertex.source().text().contains("gl_InstanceIndex"));
        let rows = material.row_names();
        for name in names {
            assert!(rows.contains(name), "{name} is not among {rows:?}");
        }
    }

    /// With `BLAM_TEST_H3EK` and `BLAM_TEST_HREK`: a beam, a contrail and a light
    /// volume draw through their own render methods, which read the profiles'
    /// rows and the state by the names we give them.
    #[test]
    fn kit_strips_and_volumes_draw_through_their_render_methods() {
        if let Some(bench) = Bench::of(GameId::Halo3) {
            let beam = bench.strip(*b"beam", r"objects\equipment\autoturret\fx\projectile", NativeEffect::Beam);
            numbered(&beam, &["g_strip.m_row", "g_all_state.m_profile_type", "g_all_state.m_direction", "g_all_state.m_capped_length"]);
            let volume = bench.volume(r"objects\characters\masterchief\fx\flashlight");
            numbered(&volume, &["g_strip.m_row", "g_all_state.m_direction", "g_all_state.m_profile_distance", "g_all_state.m_num_profiles"]);
        }
        if let Some(bench) = Bench::of(GameId::HaloReach) {
            let beam = bench.strip(*b"beam", r"objects\weapons\rifle\focus_rifle\fx\projectile_3p", NativeEffect::Beam);
            numbered(&beam, &["g_strip.m_row", "g_all_state.m_direction", "g_all_state.m_floats.m__profile_type__ngon_sides__appearance_flags__offset"]);
            let contrail = bench.strip(*b"cntl", r"cinematics\050lb_reunited\fx\missile_trail", NativeEffect::Contrail);
            numbered(&contrail, &["g_strip.m_row", "g_all_state.m_profile_type", "g_all_state.m_num_profiles"]);
            // `headlights` fades by the scene's depth.
            let volume = bench.volume(r"objects\vehicles\human\civilian\cargo_truck\fx\headlights");
            numbered(&volume, &["g_strip.m_row", "g_all_state.m_origin", "g_all_state.m_profile_distance", "depth_constants"]);
        }
    }

    #[test]
    fn the_native_patch_preserves_baked_uniforms_and_respects_row_stride() {
        let mut bytes = [0xAA; 48];
        let member = UniformMember { name: "row".to_owned(), offset: 4, ty: ValueType::UInt, count: 3, stride: 16 };
        write_rows(&mut bytes, &member, &[[7.0; 4], [11.0; 4]]);
        assert_eq!(&bytes[4..8], &7u32.to_ne_bytes());
        assert_eq!(&bytes[20..24], &11u32.to_ne_bytes());
        assert_eq!(&bytes[..4], &[0xAA; 4]);
        assert_eq!(&bytes[8..20], &[0xAA; 12]);
        assert_eq!(&bytes[24..], &[0xAA; 24]);
    }

    /// Sorted particles draw over the accumulation in the transparents,
    /// tested against the scene's depth attached read only (the soft fade
    /// samples it), far to near; solid ones near to far in their own stage,
    /// and distortion adds no stage here (the control).
    #[test]
    fn the_object_particles_draw_over_the_accumulation() {
        use crate::effects::effect_feed::EffectViewTerms;
        use crate::render::render_stages::StageKind;
        let stages = |route: EffectRoute| {
            let batch = EffectStage::new(Vec::new(), Vec::new(), storage_of(&[0u32; 4]), Arc::new(EffectViewTerms::default()));
            let mut list = StageList::<Halo4Game>::new();
            route.push(&mut list, Arc::new(batch));
            list.finish()
        };
        let sorted = stages(EffectRoute::Sorted);
        assert_eq!(sorted.len(), 1);
        let stage = &sorted[0];
        assert_eq!((stage.id, &stage.targets.color, stage.targets.depth), (StageId::Transparents, &vec![TargetRef::Hdr], Some(TargetRef::Depth)));
        assert!(stage.depth_read_only);
        assert!(stage.reads.contains(&(TargetRef::Depth, Read::Material)));
        let StageKind::Draw(draw) = &stage.kind else { panic!("a draw stage") };
        assert_eq!((draw.order, draw.entry), (DrawOrder::BackToFront, TRANSPARENT_ENTRY));
        let solid = stages(EffectRoute::Solid);
        let StageKind::Draw(draw) = &solid[0].kind else { panic!("a draw stage") };
        assert_eq!((solid[0].id, draw.order, draw.entry), (StageId::SolidParticles, DrawOrder::FrontToBack, SOLID));
        assert!(solid[0].depth_read_only);
        assert!(stages(EffectRoute::Distortion).is_empty());
    }

    #[test]
    fn a_strips_triangles_share_its_winding() {
        let indices: Vec<_> = strip_indices(2, 2).collect();
        assert_eq!(indices, [0, 1, 2, 2, 1, 3, 256, 257, 258, 258, 257, 259]);
        assert_eq!(strip_indices(1, 128).max(), Some(STRIP_VERTICES - 1));
        assert_eq!(strip_indices(3, 0).count(), 0);
    }

    #[test]
    fn positive_effect_bias_draws_farther() {
        let view = View::default();
        let unbiased = sort_key(&view, GlobalSortLayer::Normal, 0.0, [0.0; 3]);
        let biased = sort_key(&view, GlobalSortLayer::Normal, 0.1, [0.0; 3]);
        assert!(biased.z_sort < unbiased.z_sort);
    }
}
