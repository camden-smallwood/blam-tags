//! Shader stages by id, and the bind group layouts of the binding
//! convention (`blam_shade::interface`). A pipeline worker compiles a
//! stage from its source; nothing here blocks on the GPU. Owned by B-2.
//!
//! Halo 3's shaders for the wgpu renderer (S-2, docs/scenario-preview-build.md
//! section 5): a level's render-method passes and the engine's explicit
//! shaders, translated from the kit's own HLSL with the emitter's wgpu back
//! end and linked so both stages of a pass agree on every binding.
//!
//! What a level needs (4-h3-odst-digest.md section 4): on structure the
//! entries `albedo`, `static_per_pixel`, `static_per_vertex`, `static_sh`
//! and `static_prt_*` on `world` (clusters) and `rigid` (instances)
//! vertices; `water`'s `static_per_vertex`, whose source declares its own
//! vertex (`water_fx`: "ignore the vertex_type, input vertex type defined
//! locally"); decals on `world` and `flat world`; and the explicit
//! `patchy_fog`, `shadow_apply_*`, `shadow_geometry`, decorator and
//! `lens_flare` shaders, each on the vertex type its `//@generate` line
//! names. `stipple` is ODST's (1-odst section 2.2) and is refused here.
//!
//! A pass is translated once per (definition, options, entry, vertex type,
//! sampler states); its stages are kept by [`ShaderId`] (a hash of the
//! linked source), which the renderer's shader cache turns into modules.

use crate::host::RenderLoader as _;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::rasterizer::rasterizer_states::{PipelineLayoutKey, ShaderCode, StandardLayoutId};
use crate::rasterizer::rasterizer_states::ShaderStageDesc;
use crate::rasterizer::Gpu;
use crate::rasterizer::PipelineKey;
use crate::rasterizer::ShaderId;
use blam_shade::interface::{TextureKind, sampler_binding, texture_binding};
use crate::cache::cache_budget::Owners;
use crate::render::render_stages::TargetSet;

/// Loaders shared across one model's materials (moved from the host's
/// material resolver; made by [`crate::host::resolve_caches`]).
///
/// A render_model's materials overwhelmingly share a render-method definition
/// and its options — all seven of masterchief's resolve through
/// `shaders\shader.render_method_definition` — so caching across the batch
/// turns N of those reads into one.
#[derive(Default)]
pub struct ResolveCaches {
    /// Halo 4's: its material shaders, bitmap kinds, hologram screens and
    /// camo texture.
    pub h4: crate::render_methods::render_method_submit_halo4::H4ResolveCaches,
    pub gen3_shield: blam_sim::tag_files::lazy::Tried<Arc<blam_sim::render_methods::render_method_types::Gen3Shield>>,
    pub gen3_sources: Option<crate::rasterizer::rasterizer_shader_definitions_gen3::Gen3Sources>,
    /// What the materials' descriptions share
    /// ([`blam_sim::render_methods::material_resolve::resolve::DescriptionCaches`]):
    /// render method definitions, options and reference shaders, decoded
    /// bitmaps and the kit's own group names.
    pub description: blam_sim::render_methods::material_resolve::resolve::DescriptionCaches,
    /// Halo 2's: its shader templates and the kit's camo shader.
    pub h2: crate::render_methods::render_method_submit_halo2::prepare::H2ResolveCaches,
    /// Pass maps by path and shape; a shader samples each in only one shape.
    /// By path, shape and image.
    pub dx9_images: HashMap<(String, blam_tags::bitmap::SamplerKind, usize), Option<Arc<blam_sim::bitmaps::bitmap_images::Image>>>,
    /// Halo CE's: its camouflage, bitmap image counts and model shader.
    pub ce: crate::render_methods::render_method_submit_halo1::resolve::CeResolveCaches,
}

/// A stage's source.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StageSource {
    Wgsl(Arc<str>),
    /// GLSL 450, entry `main` (what the HLSL emitter's wgpu back end writes).
    Glsl { source: Arc<str>, fragment: bool },
}

/// A registered stage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShaderStage {
    pub label: &'static str,
    pub source: StageSource,
    pub entry: String,
}

impl ShaderStage {
    /// These translated stages emit a single parameter block and do not
    /// read the renderer's instance records. On Metal, put the frequently
    /// changing dynamic offset after the stable textures and probe bindings.
    /// Leave any unfamiliar declaration on the ordinary layout.
    fn uniform_last(&self) -> Option<Self> {
        use crate::render_methods::render_method_submit::BLOCK_OPENING;
        let StageSource::Glsl { source, fragment } = &self.source else { return None };
        if !matches!(self.label, "reach object" | "reach decorator" | "halo3 object" | "halo3 pass"
            | "halo3 layer pass" | "halo4 material" | "ce structure vertex" | "ce structure pixel"
            | "ce object vertex" | "ce object pixel")
            || !source.contains(BLOCK_OPENING) || source.matches("set = 0").count() != 1
            || source.contains("set = 3") || source.contains("set=3")
        {
            return None;
        }
        let opening = BLOCK_OPENING.replace("set = 0", "set = 3");
        let text = source.replacen(BLOCK_OPENING, &opening, 1);
        Some(Self { source: StageSource::Glsl { source: Arc::from(text), fragment: *fragment }, ..self.clone() })
    }

    /// The stage's id: a stable hash of its source and entry, so the same
    /// stage registered twice is one stage.
    pub fn id(&self) -> ShaderId {
        let mut hasher = std::hash::DefaultHasher::new();
        self.source.hash(&mut hasher);
        self.entry.hash(&mut hasher);
        ShaderId(hasher.finish())
    }

    /// What a pipeline worker compiles.
    pub fn desc(&self) -> ShaderStageDesc {
        match &self.source {
            StageSource::Wgsl(source) => ShaderStageDesc { code: ShaderCode::Wgsl(source.to_string()), entry: self.entry.clone() },
            StageSource::Glsl { source, fragment } => {
                let stage = if *fragment { wgpu::naga::ShaderStage::Fragment } else { wgpu::naga::ShaderStage::Vertex };
                ShaderStageDesc::glsl(source.to_string(), stage)
            }
        }
    }
}

/// The bind group layouts of a pass under the binding convention.
pub struct StandardLayout {
    pub(crate) id: StandardLayoutId,
    /// Groups 0 (uniform block, dynamic offset), 1 (textures and
    /// samplers), 2 (storage buffers, when the pass reads any) and 3 (instance records).
    pub groups: [Arc<wgpu::BindGroupLayout>; 4],
    /// The texture supplying each sampler state is fixed by the layout.
    pub(crate) sampler_sources: Vec<Option<usize>>,
}

impl StandardLayout {
    pub(crate) fn pipeline_key(&self, uniform_last: bool) -> PipelineLayoutKey {
        PipelineLayoutKey::Standard { id: self.id, uniform_last }
    }
}

/// A [`StandardLayout`]'s key: the texture kinds, their sampler slots, the
/// unfilterable mask and the storage buffer count.
type LayoutKey = (Vec<TextureKind>, Vec<u32>, u64, u32);

/// Shader stages and layouts.
#[derive(Default)]
pub struct ShaderCache {
    stages: HashMap<ShaderId, ShaderStage>,
    uniform_last: HashMap<ShaderId, (ShaderId, ShaderStage)>,
    layouts: HashMap<LayoutKey, Arc<StandardLayout>>,
    full_screen: HashMap<(usize, Option<wgpu::BufferBindingType>), Arc<wgpu::BindGroupLayout>>,
    /// The pipeline each full-screen stage last drew with
    /// ([`Self::drew_full_screen`]).
    full_screen_drawn: HashMap<FullScreenSlot, (FullScreenBindings, Arc<wgpu::RenderPipeline>)>,
    /// The tabs that registered or drew with each stage, and each
    /// full-screen slot's last pipeline: what a closed tab lets go of.
    stage_owners: HashMap<ShaderId, Owners>,
    slot_owners: HashMap<FullScreenSlot, Owners>,
    /// The tab drawing now (`ResourceCaches::set_owner`).
    owner: Option<u64>,
    /// The view drawing now (`ResourceCaches::set_view`): a full-screen
    /// slot's last pipeline is that view's own.
    view: Option<u64>,
}

/// A full-screen stage's place in one view. A matching slot locates the
/// last pipeline; its bindings must also match before it can be reused.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FullScreenSlot {
    /// The view it was drawn in (set by the cache, not the caller).
    pub view: Option<u64>,
    pub stage: &'static str,
    pub key: PipelineKey,
}

impl FullScreenSlot {
    pub fn new(stage: &'static str, key: &PipelineKey) -> Self {
        Self { view: None, stage, key: PipelineKey { fragment: None, ..key.clone() } }
    }
}

pub(crate) type FullScreenTarget = (&'static str, wgpu::TextureFormat, [u32; 3]);

/// The resources and shader variant a fallback is allowed to consume.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct FullScreenBindings {
    pub targets: TargetSet,
    pub attachments: Vec<FullScreenTarget>,
    pub inputs: Vec<FullScreenTarget>,
    pub hdr_variant: Option<wgpu::TextureFormat>,
    /// Even equal byte lengths don't prove two shader layouts agree.
    pub constants: Option<(ShaderId, usize)>,
}

impl ShaderCache {
    /// Register `stage`; its id.
    pub fn register(&mut self, stage: ShaderStage) -> ShaderId {
        let id = stage.id();
        self.stages.entry(id).or_insert_with(|| {
            if cfg!(target_os = "macos") && let Some(alternate) = stage.uniform_last() {
                self.uniform_last.insert(id, (alternate.id(), alternate));
            }
            stage
        });
        self.stage_owners.entry(id).or_default().note(self.owner);
        id
    }

    /// Note that the tab drawing now uses stage `id`, registered before
    /// (by it or another tab).
    pub fn note_use(&mut self, id: ShaderId) {
        if let Some(owners) = self.stage_owners.get_mut(&id) {
            owners.note(self.owner);
        }
    }

    /// Note what is registered or drawn from now on as `owner`'s (a tab's
    /// token; `None`: no tab's, kept).
    pub fn set_owner(&mut self, owner: Option<u64>) {
        self.owner = owner;
    }

    /// Note what draws from now on as view `view`'s (`None`: no view's, a
    /// harness or a shot): its full-screen slots are its own.
    pub fn set_view(&mut self, view: Option<u64>) {
        self.view = view;
    }

    /// Let go of the full-screen slots of views `alive` says are gone.
    pub fn retain_views(&mut self, alive: impl Fn(u64) -> bool) {
        let keep = |slot: &FullScreenSlot| slot.view.is_none_or(&alive);
        self.full_screen_drawn.retain(|slot, _| keep(slot));
        self.slot_owners.retain(|slot, _| keep(slot));
    }

    /// Let go of the stages and full-screen pipelines only `owner` (a
    /// closed tab) used; how many stages went. The layouts stay: a handful,
    /// keyed by shape, shared by every pass.
    pub fn release(&mut self, owner: u64) -> u64 {
        let stages: Vec<ShaderId> = self.stage_owners.iter_mut().filter_map(|(id, owners)| owners.release(owner).then_some(*id)).collect();
        for id in &stages {
            self.stages.remove(id);
            self.uniform_last.remove(id);
            self.stage_owners.remove(id);
        }
        let slots: Vec<FullScreenSlot> = self.slot_owners.iter_mut().filter_map(|(slot, owners)| owners.release(owner).then(|| slot.clone())).collect();
        for slot in &slots {
            self.full_screen_drawn.remove(slot);
            self.slot_owners.remove(slot);
        }
        stages.len() as u64
    }

    /// Full-screen slots holding the pipeline they last drew with.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
    pub fn full_screen_drawn_len(&self) -> usize {
        self.full_screen_drawn.len()
    }

    pub fn stage(&self, id: ShaderId) -> Option<&ShaderStage> {
        self.stages.get(&id)
    }

    pub(crate) fn uniform_last(&self, id: ShaderId) -> Option<&(ShaderId, ShaderStage)> {
        self.uniform_last.get(&id)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn len(&self) -> usize {
        self.stages.len()
    }

    /// Whether it holds none ([`Self::len`] is zero).
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `Self::standard_layout_with` where texture `i` is sampled through
    /// sampler slot `slots[i]` (`TextureBinding::sampler_slot`): one sampler
    /// entry a slot, not a texture.
    pub fn standard_layout_slotted(&mut self, gpu: &Gpu, textures: &[TextureKind], slots: &[u32], unfilterable: u64, storage: u32) -> Arc<StandardLayout> {
        let key = (textures.to_vec(), slots.to_vec(), unfilterable, storage);
        if let Some(found) = self.layouts.get(&key) {
            return found.clone();
        }
        let visibility = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let make = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            Arc::new(gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries }))
        };
        let uniforms = make(
            "pass uniforms",
            &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        );
        let mut texture_entries: Vec<wgpu::BindGroupLayoutEntry> = textures
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let filterable = i >= 64 || (unfilterable >> i) & 1 == 0;
                let view_dimension = match kind {
                    TextureKind::D2 => wgpu::TextureViewDimension::D2,
                    TextureKind::D2Array => wgpu::TextureViewDimension::D2Array,
                    TextureKind::Cube => wgpu::TextureViewDimension::Cube,
                    TextureKind::D3 => wgpu::TextureViewDimension::D3,
                };
                wgpu::BindGroupLayoutEntry {
                    binding: texture_binding(i as u32),
                    visibility,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false },
                    count: None,
                }
            })
            .collect();
        let filtering = slot_filtering(slots, unfilterable);
        let sampler_sources = sampler_sources(slots, unfilterable, &filtering);
        texture_entries.extend(filtering.into_iter().enumerate().map(|(slot, filtering)| wgpu::BindGroupLayoutEntry {
            binding: sampler_binding(slot as u32),
            visibility,
            ty: wgpu::BindingType::Sampler(if filtering { wgpu::SamplerBindingType::Filtering } else { wgpu::SamplerBindingType::NonFiltering }),
            count: None,
        }));
        let texture_group = make("pass textures", &texture_entries);
        let storage_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..storage)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            })
            .collect();
        let storage = make("pass storage", &storage_entries);
        let records = make(
            "instance records",
            &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        );
        // Give each interned shape an identity independent of addresses and
        // of the lifetime of this shader cache.
        static NEXT_LAYOUT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_LAYOUT.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("standard layout IDs exhausted");
        let layout = Arc::new(StandardLayout { id: StandardLayoutId(id), groups: [uniforms, texture_group, storage, records], sampler_sources });
        self.layouts.insert(key, layout.clone());
        layout
    }

    /// Note that the full-screen stage of `slot` drew with `pipeline`.
    pub(crate) fn drew_full_screen(&mut self, slot: FullScreenSlot, bindings: FullScreenBindings, pipeline: Arc<wgpu::RenderPipeline>) {
        let slot = FullScreenSlot { view: self.view, ..slot };
        self.slot_owners.entry(slot.clone()).or_default().note(self.owner);
        self.full_screen_drawn.insert(slot, (bindings, pipeline));
    }

    /// The pipeline the full-screen stage of `slot` last drew with: what it
    /// draws with while its own is still being built
    /// (`stages::executor::prepare_full_screen`).
    pub(crate) fn last_full_screen(&self, slot: &FullScreenSlot, bindings: &FullScreenBindings) -> Option<Arc<wgpu::RenderPipeline>> {
        let (previous, pipeline) = self.full_screen_drawn.get(&FullScreenSlot { view: self.view, ..slot.clone() })?;
        (previous == bindings).then(|| Arc::clone(pipeline))
    }

    /// Full-screen inputs, and when `constants` a uniform block at
    /// binding `inputs` (`StageKind::FullScreenWith`).
    pub fn full_screen_layout_with(&mut self, gpu: &Gpu, inputs: usize, constants: bool) -> Arc<wgpu::BindGroupLayout> {
        self.full_screen_layout_for_constants(gpu, inputs, constants.then_some(wgpu::BufferBindingType::Uniform))
            .expect("the ordinary full-screen layout does not use storage")
    }

    pub(crate) fn full_screen_layout_for_constants(
        &mut self,
        gpu: &Gpu,
        inputs: usize,
        constants: Option<wgpu::BufferBindingType>,
    ) -> Result<Arc<wgpu::BindGroupLayout>, wgpu::Error> {
        let key = (inputs, constants);
        if let Some(layout) = self.full_screen.get(&key) {
            return Ok(Arc::clone(layout));
        }
        let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..inputs as u32)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            })
            .collect();
        if let Some(ty) = constants {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: inputs as u32,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            });
        }
        let make = || gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-screen inputs"),
            entries: &entries,
        });
        let layout = Arc::new(if matches!(constants, Some(wgpu::BufferBindingType::Storage { .. })) {
            crate::rasterizer::with_error_scope(gpu, make)?
        } else {
            make()
        });
        self.full_screen.insert(key, Arc::clone(&layout));
        Ok(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_are_identified_by_source_and_entry() {
        let source: Arc<str> = Arc::from("@vertex fn a() -> @builtin(position) vec4<f32> { return vec4<f32>(); }");
        let stage = |entry: &str| ShaderStage { label: "test", source: StageSource::Wgsl(source.clone()), entry: entry.to_owned() };
        let mut cache = ShaderCache::default();
        let a = cache.register(stage("a"));
        assert_eq!(cache.register(stage("a")), a, "registering again is the same stage");
        assert_ne!(cache.register(stage("b")), a, "another entry is another stage");
        assert_eq!(cache.len(), 2);
        let glsl = ShaderStage { label: "test", source: StageSource::Glsl { source: source.clone(), fragment: false }, entry: "a".to_owned() };
        assert_ne!(glsl.id(), a, "the language is part of the source");
        assert_eq!(cache.stage(a).map(|s| s.entry.as_str()), Some("a"));
    }

    /// A closed tab's stages go; one another tab uses stays (the control),
    /// and one registered with no tab (the built-in stages) is kept.
    #[test]
    fn a_closed_tabs_stages_go_and_shared_ones_stay() {
        let source: Arc<str> = Arc::from("@vertex fn a() -> @builtin(position) vec4<f32> { return vec4<f32>(); }");
        let stage = |entry: &str| ShaderStage { label: "test", source: StageSource::Wgsl(source.clone()), entry: entry.to_owned() };
        let mut cache = ShaderCache::default();
        let built_in = cache.register(stage("built_in"));
        cache.set_owner(Some(1));
        let own = cache.register(stage("own"));
        let shared = cache.register(stage("shared"));
        cache.note_use(built_in);
        cache.set_owner(Some(2));
        cache.note_use(shared);
        cache.set_owner(None);
        assert_eq!(cache.release(1), 1);
        assert!(cache.stage(own).is_none(), "only tab 1 used it");
        assert!(cache.stage(shared).is_some(), "tab 2 still uses it");
        assert!(cache.stage(built_in).is_some(), "registered with no tab: kept");
        assert_eq!(cache.release(2), 1);
        assert!(cache.stage(shared).is_none());
        assert_eq!(cache.len(), 1);
    }
}

/// Each sampler slot of a pass whose texture `i` samples through `slots[i]`,
/// 0..=max: whether it filters (no texture through it is unfilterable, bit
/// `i` of `unfilterable`).
pub fn slot_filtering(slots: &[u32], unfilterable: u64) -> Vec<bool> {
    let count = slots.iter().max().map_or(0, |max| *max as usize + 1);
    let mut filtering = vec![true; count];
    for (i, slot) in slots.iter().enumerate() {
        if i < 64 && (unfilterable >> i) & 1 == 1 {
            filtering[*slot as usize] = false;
        }
    }
    filtering
}

/// Filtering slots take their first texture, point slots their first
/// unfilterable texture. A hole in the slot numbering uses the default.
fn sampler_sources(slots: &[u32], unfilterable: u64, filtering: &[bool]) -> Vec<Option<usize>> {
    let mut sources = vec![None; filtering.len()];
    for (i, &slot) in slots.iter().enumerate() {
        let slot = slot as usize;
        if filtering[slot] || (i < 64 && unfilterable & (1 << i) != 0) {
            sources[slot].get_or_insert(i);
        }
    }
    sources
}

#[cfg(test)]
mod slot_tests {
    use crate::rasterizer::rasterizer_shader_definitions::slot_filtering;
    use blam_shade::hlsl::wgpu_layout::assign_sampler_slots;
    use blam_shade::interface::MAX_SAMPLERS;

    /// 18 textures over 3 states make 3 sampler entries; the control, a slot
    /// a texture (the old layout), makes 18, past 16. An unfilterable texture
    /// makes its slot non-filtering.
    #[test]
    fn a_pass_of_18_textures_declares_a_sampler_a_slot() {
        let names: Vec<String> = (0..18).map(|i| format!("t{i}")).collect();
        let states: Vec<(&str, u32)> = names.iter().enumerate().map(|(i, n)| (n.as_str(), (i % 3) as u32)).collect();
        let grouped = assign_sampler_slots(&names, &states).unwrap();
        assert_eq!(slot_filtering(&grouped, 0).len(), 3);
        assert!(slot_filtering(&grouped, 0).len() as u32 <= MAX_SAMPLERS);
        let ungrouped: Vec<u32> = (0..18).collect();
        assert_eq!(slot_filtering(&ungrouped, 0).len(), 18);
        assert!(slot_filtering(&ungrouped, 0).len() as u32 > MAX_SAMPLERS);
        assert_eq!(slot_filtering(&grouped, 1 << 4), vec![true, false, true]);
        let slots = [2, 0, 0, 2, 0];
        assert_eq!(super::sampler_sources(&slots, 0, &slot_filtering(&slots, 0)), [Some(1), None, Some(0)]);
        let mask = (1 << 2) | (1 << 4);
        assert_eq!(super::sampler_sources(&slots, mask, &slot_filtering(&slots, mask)), [Some(2), None, Some(0)]);
    }
}

#[cfg(test)]
mod view_slot_tests {
    use super::*;
    use crate::rasterizer::rasterizer_states::PassState;
    use crate::rasterizer::TargetSetId;
    use crate::rasterizer::VertexLayoutId;
    use crate::harness::device;

    /// A full-screen stage's last pipeline is its view's: two views (a CE
    /// and a Halo 3 level in a split) with a stage of one name and shape,
    /// one view's pipeline is never what the other draws while its own
    /// builds. The control: within one view the last pipeline is found, and
    /// with no view set (a harness) as before; a gone view's slots go.
    #[test]
    fn a_full_screen_slot_is_its_views_own() {
        let Some(gpu) = device::gpu_for("full-screen slots by view") else { return };
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("slot test"),
            source: wgpu::ShaderSource::Wgsl("@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }".into()),
        });
        let pipeline = Arc::new(gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("slot test"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        }));
        let key = PipelineKey {
            vertex: ShaderId(1),
            fragment: Some(ShaderId(2)),
            layout: VertexLayoutId(0),
            bind_layout: PipelineLayoutKey::FullScreen { inputs: 0, constants: None },
            targets: TargetSetId(0),
            state: PassState::default(),
        };
        let slot = FullScreenSlot::new("final", &key);
        let bindings = || FullScreenBindings {
            targets: TargetSet::default(),
            attachments: Vec::new(),
            inputs: Vec::new(),
            hdr_variant: None,
            constants: None,
        };
        let mut cache = ShaderCache::default();
        cache.set_view(Some(10));
        cache.drew_full_screen(slot.clone(), bindings(), Arc::clone(&pipeline));
        assert!(cache.last_full_screen(&slot, &bindings()).is_some(), "control: the view finds its own last pipeline");
        let alternate_fragment = FullScreenSlot::new("final", &PipelineKey { fragment: Some(ShaderId(3)), ..key.clone() });
        assert!(cache.last_full_screen(&alternate_fragment, &bindings()).is_some(), "a compatible pending variant can reuse it");
        let alternate_layout = FullScreenSlot::new("final", &PipelineKey {
            bind_layout: PipelineLayoutKey::FullScreen { inputs: 1, constants: None },
            ..key
        });
        assert!(cache.last_full_screen(&alternate_layout, &bindings()).is_none(), "a different layout cannot reuse it");
        cache.set_view(Some(20));
        assert!(cache.last_full_screen(&slot, &bindings()).is_none(), "another view never draws view 10's pipeline");
        cache.set_view(None);
        assert!(cache.last_full_screen(&slot, &bindings()).is_none(), "nor does a harness");
        cache.drew_full_screen(slot.clone(), bindings(), pipeline);
        assert!(cache.last_full_screen(&slot, &bindings()).is_some(), "control: with no view, as before");
        cache.retain_views(|view| view != 10);
        cache.set_view(Some(10));
        assert!(cache.last_full_screen(&slot, &bindings()).is_none(), "a gone view's slots go");
        cache.set_view(None);
        assert!(cache.last_full_screen(&slot, &bindings()).is_some(), "control: the unviewed slot stays");
    }
}

use blam_sim::render::render_blend::RenderMethodDefinitionBlend;
use blam_sim::render::render_lightmap_shadows::ShadowApplyQuality;

use blam_tags::render_method::AlphaBlendMode;
use blam_tags::render_method::RenderMethodDefinition;
use crate::rasterizer::rasterizer_shader_definitions_gen3::Gen3Sources;
use crate::rasterizer::rasterizer_shader_definitions_odst::{STIPPLE_ENTRY, stipple_state};
use blam_shade::shader_compiler::shader_define_gen3::base_defines;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::hlsl::emit::{Backend, LinkedPass, Stage, TranslateOptions, link};
use blam_shade::interface::WgpuInterface;
use blam_tags::tag_file_backends::TagSource;

/// A Halo 3 vertex type a render-method pass compiles for: an index into
/// `gen3::shaders::VERTEX_TYPES` (tool's table of `s_<type>_vertex` and
/// `deform_<type>` names, `sub_140C587A0`'s defines).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halo3Vertex {
    World,
    Rigid,
    Skinned,
    /// Decals on structure: `s_flat_world_vertex`.
    FlatWorld,
    /// Decals on instances: `s_flat_rigid_vertex`.
    FlatRigid,
}

impl Halo3Vertex {
    fn index(self) -> usize {
        match self {
            Self::World => 0,
            Self::Rigid => 1,
            Self::Skinned => 2,
            Self::FlatWorld => 3,
            Self::FlatRigid => 4,
        }
    }
}

impl From<VertexKind> for Halo3Vertex {
    fn from(kind: VertexKind) -> Self {
        match kind {
            VertexKind::World => Self::World,
            VertexKind::Rigid => Self::Rigid,
            VertexKind::Skinned => Self::Skinned,
        }
    }
}

/// The vertex buffer layout a Halo 3 pass reads. The attributes themselves
/// are in the pass's interface, at the fixed locations of
/// `core::hlsl::wgpu` (by semantic), so the renderer builds each layout from
/// a mesh's streams and the interface's attributes.
pub const fn halo3_layout(vertex: Halo3Vertex) -> VertexLayoutId {
    VertexLayoutId(0x0300 + vertex as u32)
}

/// The water vertex: `water_fx`'s PC shading vertex (three source vertices
/// packed in `POSITION0..7`, `TEXCOORD0..2`, `NORMAL0..4`, under
/// `PC_WATER_TESSELLATION`, which the source defines for `pc`).
pub const WATER_LAYOUT: VertexLayoutId = VertexLayoutId(0x0310);
/// `s_tiny_position_vertex`: the shadow apply and shadow geometry boxes.
pub const TINY_POSITION_LAYOUT: VertexLayoutId = VertexLayoutId(0x0311);
/// `s_decorator_vertex`.
pub const DECORATOR_LAYOUT: VertexLayoutId = VertexLayoutId(0x0312);
/// `s_screen_vertex`: lens flares.
pub const SCREEN_LAYOUT: VertexLayoutId = VertexLayoutId(0x0313);
/// `patchy_fog`'s own vertex.
pub const PATCHY_FOG_LAYOUT: VertexLayoutId = VertexLayoutId(0x0314);
/// `water_ripple`'s vertex type (`s_ripple_vertex`, 19): no attributes, the
/// corners come from `SV_VertexID` (`water_ripple_hlsl`'s
/// `s_ripple_vertex_input` under DX11).
pub const RIPPLE_LAYOUT: VertexLayoutId = VertexLayoutId(0x0315);
/// A HUD quad's vertex (`interface::chud::chud_rasterizer`): what of it a
/// pass reads is its vertex stage's own.
pub const CHUD_LAYOUT: VertexLayoutId = VertexLayoutId(0x0316);

/// The decorator shaders the kit ships (`shaders\decorator_*`), each a
/// variant of `decorators.hlsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halo3Decorator {
    Default,
    NoWind,
    Static,
    Sun,
    Wavy,
    Shaded,
}

/// The `water_ripple` explicit shader's entries the water renderer draws
/// (`water_ripple_hlsl`'s renames; Ares `render_water.cpp`): each names
/// the render-method entry the engine passes to `set_explicit_shaders`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaterRippleEntry {
    /// `ripple_apply` (`albedo`, MCC `0x180281F78`): the particles into the
    /// height buffer, `DrawInstanced(strip, 4, 8192)` reading the ripple
    /// structured buffer.
    Apply,
    /// `ripple_slope` (`dynamic_light`): the height buffer's slope, one
    /// full-screen strip.
    Slope,
    /// `underwater` (`shadow_apply`, `render_underwater_fog`): the
    /// full-screen fog while the camera is under water.
    Underwater,
}

/// An explicit shader a level draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halo3Explicit {
    PatchyFog,
    ShadowApply(ShadowApplyQuality),
    ShadowGeometry,
    Decorator(Halo3Decorator),
    LensFlare,
    WaterRipple(WaterRippleEntry),
}

impl Halo3Explicit {
    /// Its file under `shaders\`, without `.hlsl`.
    fn file(self) -> &'static str {
        match self {
            Self::PatchyFog => "patchy_fog",
            Self::ShadowApply(ShadowApplyQuality::Point) => "shadow_apply_point",
            Self::ShadowApply(ShadowApplyQuality::Bilinear) => "shadow_apply_bilinear",
            Self::ShadowApply(ShadowApplyQuality::Faster) => "shadow_apply_faster",
            Self::ShadowApply(ShadowApplyQuality::Fancy) => "shadow_apply_fancy",
            Self::ShadowGeometry => "shadow_geometry",
            Self::Decorator(Halo3Decorator::Default) => "decorator_default",
            Self::Decorator(Halo3Decorator::NoWind) => "decorator_no_wind",
            Self::Decorator(Halo3Decorator::Static) => "decorator_static",
            Self::Decorator(Halo3Decorator::Sun) => "decorator_sun",
            Self::Decorator(Halo3Decorator::Wavy) => "decorator_wavy",
            Self::Decorator(Halo3Decorator::Shaded) => "decorator_shaded",
            Self::LensFlare => "lens_flare",
            Self::WaterRipple(_) => "water_ripple",
        }
    }

    /// Its vertex and pixel entry functions: `default_vs`/`default_ps`, or
    /// for `water_ripple` the entry its rename maps the stage to.
    fn entries(self) -> (&'static str, &'static str) {
        match self {
            Self::WaterRipple(WaterRippleEntry::Apply) => ("albedo_vs", "albedo_ps"),
            Self::WaterRipple(WaterRippleEntry::Slope) => ("dynamic_light_vs", "dynamic_light_ps"),
            Self::WaterRipple(WaterRippleEntry::Underwater) => ("shadow_apply_vs", "shadow_apply_ps"),
            _ => ("default_vs", "default_ps"),
        }
    }

    /// The vertex type and deform its `//@generate` line names
    /// (`tiny_position_only`, `decorator`, `screen`, `patchy_fog`), and the
    /// layout that reads it. Types without a deform of their own keep
    /// world's, which their sources never read.
    fn vertex(self) -> (&'static str, &'static str, VertexLayoutId) {
        match self {
            Self::ShadowApply(_) | Self::ShadowGeometry => {
                ("s_tiny_position_vertex", "deform_tiny_position", TINY_POSITION_LAYOUT)
            }
            Self::Decorator(_) => ("s_decorator_vertex", "deform_decorator", DECORATOR_LAYOUT),
            Self::LensFlare => ("s_screen_vertex", "deform_world", SCREEN_LAYOUT),
            Self::PatchyFog => ("s_patchy_fog_vertex", "deform_world", PATCHY_FOG_LAYOUT),
            Self::WaterRipple(_) => ("s_ripple_vertex", "deform_world", RIPPLE_LAYOUT),
        }
    }
}

/// One translated stage, by its [`ShaderId`].
#[derive(Debug, Clone)]
pub struct Halo3Stage {
    pub source: Arc<str>,
    pub stage: Stage,
}

/// What a pass is translated from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PassKey {
    Method { definition: String, options: Vec<usize>, entry: String, vertex: Halo3Vertex, states: Vec<(String, u32)> },
    Explicit { shader: Halo3Explicit, states: Vec<(String, u32)> },
    Object { file: String, states: Vec<(String, u32)> },
}

/// A kit's Halo 3 passes for the wgpu renderer, translated on first ask.
pub struct Halo3Shaders {
    sources: Gen3Sources,
    stages: HashMap<ShaderId, Halo3Stage>,
    passes: HashMap<PassKey, Result<PassRef, Arc<str>>>,
}

/// FNV-1a over `text`, the stage kind first: a stage's identity.
pub fn shader_id(text: &str, stage: Stage) -> ShaderId {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let kind = [u8::from(stage == Stage::Pixel)];
    for byte in kind.iter().chain(text.as_bytes()) {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    ShaderId(hash)
}

/// Whether a pass draws `entry` with depth writes: the albedo pass lays
/// depth and the lit passes after it test equal against it
/// (`c_player_view::render`'s order, 1-h3-level.md section 1). The compare
/// function and blend are the frame stage's (`StageDesc::state_override`),
/// whose encodings are B-1's.
fn entry_state(entry: &str) -> PassState {
    PassState { depth_write: entry == "albedo", ..PassState::default() }
}

impl Halo3Shaders {
    pub fn new(host: &crate::host::Host, source: &TagSource) -> Self {
        Self { sources: Gen3Sources::new(host, source), stages: HashMap::new(), passes: HashMap::new() }
    }

    /// The host its sources' reader was made for.
    pub fn host(&self) -> &crate::host::Host {
        self.sources.host()
    }

    /// The render method definition at `path`, read once.
    pub fn definition(&mut self, path: &str) -> Option<Arc<RenderMethodDefinition>> {
        self.sources.definition(path)
    }

    /// A stage a pass names.
    pub fn stage(&self, id: ShaderId) -> Option<&Halo3Stage> {
        self.stages.get(&id)
    }

    /// `definition`'s pass for `entry` on `vertex`, with `options` (the
    /// render method's, one per category). See [`Self::method_pass`].
    #[cfg(test)]
    pub fn halo3_passes(
        &mut self,
        definition: &RenderMethodDefinition,
        options: &[usize],
        entry: &str,
        vertex: VertexKind,
    ) -> Result<PassRef, String> {
        self.method_pass(definition, options, entry, vertex.into(), &[])
    }

    /// `definition`'s pass for `entry` on `vertex`, its textures sharing
    /// sampler slots by `states` (texture name → state id; needed where a
    /// material's textures need more than 16 samplers). A blended method
    /// compiles its own albedo (`sub_140C587A0`'s `maybe_calc_albedo`).
    /// Water ignores `vertex` and reads [`WATER_LAYOUT`].
    /// What [`Self::method_pass`] translates for `definition`'s `entry` on
    /// `vertex` with `states`, for a prewarm (LOAD-PERF F); `None` where it
    /// translates nothing.
    pub fn prewarm_pass(definition: &Arc<RenderMethodDefinition>, options: &[usize], entry: &str, vertex: Halo3Vertex, states: &[(&str, u32)]) -> Option<blam_shade::shader_compiler::shader_prewarm_gen3::PrewarmPass> {
        if entry == STIPPLE_ENTRY || !definition.entry_points.iter().any(|known| known == entry) {
            return None;
        }
        let vertex = if definition.name == "water" { Halo3Vertex::World } else { vertex };
        Some(blam_shade::shader_compiler::shader_prewarm_gen3::PrewarmPass {
            definition: Arc::clone(definition),
            options: options.to_vec(),
            entry: entry.to_owned(),
            vertex_type: vertex.index(),
            own_albedo: definition.blend(options) != AlphaBlendMode::Opaque,
            backend: Backend::Wgpu450,
            states: states.iter().map(|(name, id)| ((*name).to_owned(), *id)).collect(),
        })
    }

    pub fn method_pass(
        &mut self,
        definition: &RenderMethodDefinition,
        options: &[usize],
        entry: &str,
        vertex: Halo3Vertex,
        states: &[(&str, u32)],
    ) -> Result<PassRef, String> {
        if entry == STIPPLE_ENTRY {
            return Err("stipple is ODST's fade pre-pass (1-odst section 2.2); Halo 3 has none".to_owned());
        }
        self.translated_pass(definition, options, entry, vertex, states)
    }

    /// ODST's fade pre-pass, `definition`'s `stipple` entry on `vertex`, in
    /// [`stipple_state`]. A definition that lists none (every Halo 3 one) is
    /// refused.
    pub fn stipple_pass(&mut self, definition: &RenderMethodDefinition, options: &[usize], vertex: Halo3Vertex, states: &[(&str, u32)]) -> Result<PassRef, String> {
        let pass = self.translated_pass(definition, options, STIPPLE_ENTRY, vertex, states)?;
        Ok(PassRef { state: stipple_state(), ..pass })
    }

    /// `definition`'s pass for `entry`, whichever entry it is.
    fn translated_pass(
        &mut self,
        definition: &RenderMethodDefinition,
        options: &[usize],
        entry: &str,
        vertex: Halo3Vertex,
        states: &[(&str, u32)],
    ) -> Result<PassRef, String> {
        if !definition.entry_points.iter().any(|known| known == entry) {
            return Err(format!("{} has no entry point {entry}", definition.path));
        }
        let water = definition.name == "water";
        let vertex = if water { Halo3Vertex::World } else { vertex };
        let key = PassKey::Method {
            definition: definition.path.clone(),
            options: options.to_vec(),
            entry: entry.to_owned(),
            vertex,
            states: states.iter().map(|(name, id)| ((*name).to_owned(), *id)).collect(),
        };
        if let Some(known) = self.passes.get(&key) {
            return known.clone().map_err(|error| error.to_string());
        }
        let own_albedo = definition.blend(options) != AlphaBlendMode::Opaque;
        let layout = if water { WATER_LAYOUT } else { halo3_layout(vertex) };
        let made = self
            .sources
            .translate_entry_for(Backend::Wgpu450, states, definition, options, entry, vertex.index(), own_albedo)
            .and_then(|(vertex_stage, pixel_stage)| {
                // These passes always supply an explicit pipeline layout.
                // The vertex uniforms form its prefix; declarations used
                // only by the pixel shader must not split a shared VS.
                use blam_shade::hlsl::emit::{LinkedVertexBindings, link_with_vertex_bindings};
                let bindings = if crate::render::render::frame_caches_off("vertex_bindings") {
                    LinkedVertexBindings::Pass
                } else {
                    LinkedVertexBindings::VertexOnly
                };
                link_with_vertex_bindings(&vertex_stage, &pixel_stage, states, bindings)
            })
            .map(|linked| self.keep(linked, layout, entry_state(entry)))
            .map_err(|error| Arc::<str>::from(format!("{} {entry}: {error}", definition.path)));
        self.passes.insert(key, made.clone());
        made.map_err(|error| error.to_string())
    }

    /// An explicit shader's pass, on the vertex type its source generates
    /// for: `default_vs` and `default_ps` of `shaders\<file>.hlsl` (for
    /// `water_ripple`, the entry's renamed pair), under `sub_140C587A0`'s
    /// defines with that vertex type.
    pub fn explicit(&mut self, shader: Halo3Explicit, states: &[(&str, u32)]) -> Result<PassRef, String> {
        let key = PassKey::Explicit { shader, states: states.iter().map(|(name, id)| ((*name).to_owned(), *id)).collect() };
        if let Some(known) = self.passes.get(&key) {
            return known.clone().map_err(|error| error.to_string());
        }
        let (vertex_type, deform, layout) = shader.vertex();
        let main = format!("#include \"{}.hlsl\"\n", shader.file());
        let target = TranslateOptions { backend: Backend::Wgpu450, sampler_states: states, ..TranslateOptions::default() };
        let dialect = self.sources.dialect();
        let mut compile = |stage: Stage, entry: &str| {
            let mut defines = base_defines(dialect, 0, stage);
            for (name, value) in &mut defines {
                match name.as_str() {
                    "vertex_type" => vertex_type.clone_into(value),
                    "deform" => deform.clone_into(value),
                    _ => {}
                }
            }
            self.sources.compile_for(target, &defines, &main, entry, stage)
        };
        let (vertex_entry, pixel_entry) = shader.entries();
        let made = compile(Stage::Vertex, vertex_entry)
            .and_then(|vertex| Ok((vertex, compile(Stage::Pixel, pixel_entry)?)))
            .and_then(|(vertex, pixel)| link(&vertex, &pixel, states))
            .map(|linked| self.keep(linked, layout, PassState::default()))
            .map_err(|error| Arc::<str>::from(format!("{}: {error}", shader.file())));
        self.passes.insert(key, made.clone());
        made.map_err(|error| error.to_string())
    }

    /// An explicit shader an object's parts draw, as the GL preview's
    /// `Gen3Sources::explicit_pass` compiles it: `default_vs` and
    /// `default_ps` of `shaders\<file>.hlsl` on the skinned vertex
    /// (`VERTEX_SKINNED`): the shield impact (`shield_impact`, ODST's
    /// `shield_impact_procedural_uv`).
    pub fn object_explicit(&mut self, file: &str, states: &[(&str, u32)]) -> Result<PassRef, String> {
        let key = PassKey::Object { file: file.to_owned(), states: states.iter().map(|(name, id)| ((*name).to_owned(), *id)).collect() };
        if let Some(known) = self.passes.get(&key) {
            return known.clone().map_err(|error| error.to_string());
        }
        let main = format!("#include \"{file}.hlsl\"\n");
        let target = TranslateOptions { backend: Backend::Wgpu450, sampler_states: states, ..TranslateOptions::default() };
        let dialect = self.sources.dialect();
        let vertex = Halo3Vertex::Skinned;
        let mut compile = |stage: Stage, entry: &str| {
            let defines = base_defines(dialect, vertex.index(), stage);
            self.sources.compile_for(target, &defines, &main, entry, stage)
        };
        let made = compile(Stage::Vertex, "default_vs")
            .and_then(|vertex_stage| Ok((vertex_stage, compile(Stage::Pixel, "default_ps")?)))
            .and_then(|(vertex_stage, pixel_stage)| link(&vertex_stage, &pixel_stage, states))
            .map(|linked| self.keep(linked, halo3_layout(vertex), PassState::default()))
            .map_err(|error| Arc::<str>::from(format!("{file}: {error}")));
        self.passes.insert(key, made.clone());
        made.map_err(|error| error.to_string())
    }

    /// A linked pair's stages kept by id, as a pass.
    fn keep(&mut self, linked: LinkedPass, layout: VertexLayoutId, state: PassState) -> PassRef {
        let LinkedPass { vertex, pixel, interface } = linked;
        let vertex_id = shader_id(&vertex, Stage::Vertex);
        let pixel_id = shader_id(&pixel, Stage::Pixel);
        self.stages.entry(vertex_id).or_insert_with(|| Halo3Stage { source: Arc::from(vertex), stage: Stage::Vertex });
        self.stages.entry(pixel_id).or_insert_with(|| Halo3Stage { source: Arc::from(pixel), stage: Stage::Pixel });
        PassRef {
            vertex: vertex_id,
            fragment: Some(pixel_id),
            layout,
            interface: Some(Arc::<WgpuInterface>::new(interface)),
            state,
        }
    }
}

#[cfg(test)]
mod tests_halo3 {
    use super::*;
    use blam_sim::tag_files::test_kits::kit_root;
    use blam_sim::tag_files::test_kits::kit_source_at;
    use blam_sim::tag_files::tag_loader::TagLoader;
    use blam_tags::game::GameId;
    use blam_shade::hlsl::naga_check::{block_disagreement, naga_check};
    use blam_tags::render_method::RenderMethod;
    use std::collections::{BTreeMap, BTreeSet};

    /// The structure entries a level's parts select (1-h3-level.md section
    /// 2; 4-h3-odst-digest.md section 4), each tried on every structure
    /// vertex type; a definition without one is skipped.
    const STRUCTURE_ENTRIES: [&str; 7] = [
        "albedo",
        "static_per_pixel",
        "static_per_vertex",
        "static_sh",
        "static_prt_ambient",
        "static_prt_linear",
        "static_prt_quadratic",
    ];

    /// A render method by its tag reference: definition path and options.
    fn method(reader: &TagLoader, group: u32, path: &str) -> Option<RenderMethod> {
        let extension = blam_tags::paths::group_tag_to_extension(group)?;
        let tag = reader.load(path, extension, group.to_be_bytes()).ok()?;
        RenderMethod::from_tag(&tag).ok()
    }

    fn options_of(method: &RenderMethod) -> Vec<usize> {
        method.options.iter().map(|option| (*option).max(0) as usize).collect()
    }

    /// Both stages of `pass` through naga, its block where naga puts it;
    /// the error names what failed.
    fn validate(shaders: &Halo3Shaders, pass: &PassRef) -> Result<(), String> {
        let interface = pass.interface.as_deref().ok_or("a pass without an interface")?;
        for id in [Some(pass.vertex), pass.fragment].into_iter().flatten() {
            let stage = shaders.stage(id).ok_or("a pass naming a stage not kept")?;
            let module = naga_check(&stage.source, stage.stage)?;
            if let Some(error) = block_disagreement(&module, interface) {
                return Err(error);
            }
        }
        Ok(())
    }

    /// The gate (S-2): every structure material of `040_voi`'s BSPs, each
    /// level entry its definition has on `world` and `rigid` (water's own
    /// vertex for water), every decal of its decal palette on `world` and
    /// `flat world`, and the explicit shaders, translated, linked and
    /// validated in naga. Prints the passes and the distinct stage pairs
    /// (Phase 0 counted 645 core pipelines for the `intro` zone set, objects
    /// included: 7-phase0-measurements.md); fails on any refusal.
    #[test]
    fn halo3_040_voi_level_passes_validate_in_naga() {
        let Some(root) = kit_root(GameId::Halo3) else {
            return;
        };
        let source = kit_source_at(&root, GameId::Halo3);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let Ok(scenario) = reader.load("levels\\solo\\040_voi\\040_voi", "scenario", *b"scnr") else {
            eprintln!("kit skipped: no levels\\solo\\040_voi\\040_voi.scenario");
            return;
        };
        let mut shaders = Halo3Shaders::new(&crate::host::test_host(), &source);
        let mut methods: BTreeMap<String, (String, Vec<usize>)> = BTreeMap::new();
        let mut decals: BTreeMap<String, (String, Vec<usize>)> = BTreeMap::new();
        let mut bsps = 0;
        let root_struct = scenario.root();
        for bsp in blam_sim::tag_files::tag_fields::elements(root_struct, "structure bsps") {
            let Some(path) = bsp.read_tag_ref_path("structure bsp") else {
                continue;
            };
            let Ok(sbsp) = reader.load(&path, "scenario_structure_bsp", *b"sbsp") else {
                continue;
            };
            bsps += 1;
            for material in blam_sim::tag_files::tag_fields::elements(sbsp.root(), "materials") {
                let Some((group, method_path)) = material.read_tag_ref_with_group("render method") else {
                    continue;
                };
                if let Some(found) = method(&reader, group, &method_path) {
                    let options = options_of(&found);
                    methods.insert(method_path, (found.definition_path, options));
                }
            }
        }
        for palette in blam_sim::tag_files::tag_fields::elements(root_struct, "decal palette") {
            let Some(path) = palette.read_tag_ref_path("reference") else {
                continue;
            };
            let Ok(system) = reader.load(&path, "decal_system", *b"decs") else {
                continue;
            };
            for (at, decal) in blam_sim::tag_files::tag_fields::elements(system.root(), "decals").into_iter().enumerate() {
                // The layout names it `actual shader?`; the `?` is part of the name.
                let field = decal.field("actual shader?").or_else(|| decal.field("actual shader"));
                let Some(shader) = field.and_then(|field| field.as_struct()) else {
                    continue;
                };
                if let Ok(found) = RenderMethod::from_struct(&shader) {
                    let options = options_of(&found);
                    decals.insert(format!("{path}#{at}"), (found.definition_path, options));
                }
            }
        }
        let (mut passes, mut failures) = (0usize, Vec::new());
        // Tags that did not read, kept apart while `attempt` borrows `failures`.
        let mut unread: Vec<String> = Vec::new();
        let mut pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut entries: BTreeMap<String, usize> = BTreeMap::new();
        let mut attempt = |shaders: &mut Halo3Shaders, made: Result<PassRef, String>, what: String, entry: &str| match made {
            Ok(pass) => match validate(shaders, &pass) {
                Ok(()) => {
                    passes += 1;
                    *entries.entry(entry.to_owned()).or_default() += 1;
                    pairs.insert((pass.vertex.0, pass.fragment.map_or(0, |id| id.0)));
                }
                Err(error) => failures.push(format!("{what}: {}", error.lines().take(4).collect::<Vec<_>>().join(" "))),
            },
            Err(error) => failures.push(format!("{what}: {error}")),
        };
        for (tag, (definition_path, options)) in &methods {
            let Some(definition) = shaders.definition(definition_path) else {
                unread.push(format!("{tag}: {definition_path} did not read"));
                continue;
            };
            let water = definition.name == "water";
            let level_entries: &[&str] = if water { &["static_per_vertex"] } else { &STRUCTURE_ENTRIES };
            let vertices: &[Halo3Vertex] = if water { &[Halo3Vertex::World] } else { &[Halo3Vertex::World, Halo3Vertex::Rigid] };
            for entry in level_entries.iter().filter(|entry| definition.entry_points.iter().any(|known| known.as_str() == **entry)) {
                for vertex in vertices {
                    let made = shaders.method_pass(&definition, options, entry, *vertex, &[]);
                    attempt(&mut shaders, made, format!("{tag} {entry} {vertex:?}"), entry);
                }
            }
        }
        for (tag, (definition_path, options)) in &decals {
            let Some(definition) = shaders.definition(definition_path) else {
                unread.push(format!("{tag}: {definition_path} did not read"));
                continue;
            };
            for vertex in [Halo3Vertex::World, Halo3Vertex::FlatWorld] {
                let made = shaders.method_pass(&definition, options, "default", vertex, &[]);
                attempt(&mut shaders, made, format!("{tag} default {vertex:?}"), "decal default");
            }
        }
        let explicit = [
            Halo3Explicit::PatchyFog,
            Halo3Explicit::ShadowApply(ShadowApplyQuality::Point),
            Halo3Explicit::ShadowApply(ShadowApplyQuality::Bilinear),
            Halo3Explicit::ShadowApply(ShadowApplyQuality::Faster),
            Halo3Explicit::ShadowApply(ShadowApplyQuality::Fancy),
            Halo3Explicit::ShadowGeometry,
            Halo3Explicit::Decorator(Halo3Decorator::Default),
            Halo3Explicit::Decorator(Halo3Decorator::NoWind),
            Halo3Explicit::Decorator(Halo3Decorator::Static),
            Halo3Explicit::Decorator(Halo3Decorator::Sun),
            Halo3Explicit::Decorator(Halo3Decorator::Wavy),
            Halo3Explicit::Decorator(Halo3Decorator::Shaded),
            Halo3Explicit::LensFlare,
        ];
        for shader in explicit {
            let made = shaders.explicit(shader, &[]);
            attempt(&mut shaders, made, format!("{shader:?}"), "explicit");
        }
        failures.extend(unread);
        eprintln!(
            "NOTE 040_voi: {bsps} BSPs, {} structure render methods, {} decals; {passes} passes valid, {} distinct stage pairs, {} failed",
            methods.len(),
            decals.len(),
            pairs.len(),
            failures.len()
        );
        for (entry, count) in &entries {
            eprintln!("NOTE 040_voi entry {entry}: {count}");
        }
        for failure in failures.iter().take(40) {
            eprintln!("NOTE 040_voi FAIL {failure}");
        }
        assert!(bsps > 0 && !methods.is_empty(), "040_voi's BSPs or materials did not read");
        assert!(failures.is_empty(), "{} level passes failed; the NOTE lines say which", failures.len());
    }

    /// `water_ripple`'s entries (W5): the underwater fog (`shadow_apply`)
    /// and the ripple slope (`dynamic_light`) translate, link and validate
    /// in naga on `s_ripple_vertex`; the fog's interface names the two
    /// frame textures and the constants `render_underwater_fog` sets, which
    /// `water.rs` binds by name. `ripple_apply` (`albedo`) reads the ripple
    /// structured buffer by `SV_InstanceID`, which nothing draws yet: its
    /// result is printed, not gated.
    #[test]
    fn halo3_water_ripple_entries_validate_in_naga() {
        let Some(root) = kit_root(GameId::Halo3) else {
            return;
        };
        let source = kit_source_at(&root, GameId::Halo3);
        let mut shaders = Halo3Shaders::new(&crate::host::test_host(), &source);
        for entry in [WaterRippleEntry::Underwater, WaterRippleEntry::Slope] {
            let pass = shaders.explicit(Halo3Explicit::WaterRipple(entry), &[]).unwrap_or_else(|error| panic!("{entry:?}: {error}"));
            validate(&shaders, &pass).unwrap_or_else(|error| panic!("{entry:?}: {error}"));
            assert_eq!(pass.layout, RIPPLE_LAYOUT);
        }
        let fog = shaders.explicit(Halo3Explicit::WaterRipple(WaterRippleEntry::Underwater), &[]).unwrap();
        let interface = fog.interface.as_deref().unwrap();
        // Globals come out of the translator as `GlobalTexture_<name>`.
        let textures: Vec<&str> = interface.textures.iter().map(|t| t.name.strip_prefix("GlobalTexture_").unwrap_or(t.name.as_str())).collect();
        let members: Vec<&str> = interface.block.iter().flat_map(|b| b.members.iter().map(|m| m.name.as_str())).collect();
        eprintln!("NOTE underwater fog: textures {textures:?}; members {members:?}; attributes {}", interface.attributes.len());
        assert!(textures.contains(&"tex_ldr_buffer") && textures.contains(&"tex_depth_buffer"), "{textures:?}");
        for name in ["k_water_view_xform_inverse", "k_ps_camera_position", "k_ps_underwater_murkiness", "k_ps_underwater_fog_color"] {
            assert!(members.contains(&name), "{name} not in {members:?}");
        }
        assert!(interface.attributes.is_empty(), "the corners come from SV_VertexID: {:?}", interface.attributes);
        match shaders.explicit(Halo3Explicit::WaterRipple(WaterRippleEntry::Apply), &[]) {
            Ok(pass) => eprintln!("NOTE ripple_apply translates: {:?}", validate(&shaders, &pass)),
            Err(error) => eprintln!("NOTE ripple_apply does not translate (not drawn): {}", error.lines().next().unwrap_or("")),
        }
    }

    /// Water's shading pass carries the engine's tessellation switch
    /// (`k_is_water_tessellated`, `WaterPS`) and samples the wave
    /// displacement in its vertex stage, so `water.rs` draws the 15-level
    /// patch for it (W5). The control: a `shader` pass has neither.
    #[test]
    fn halo3_water_pass_declares_the_tessellation_switch() {
        let Some(root) = kit_root(GameId::Halo3) else {
            return;
        };
        let source = kit_source_at(&root, GameId::Halo3);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let path = "levels\\multi\\riverworld\\shaders\\riverworld_water_rough";
        let Some(found) = method(&reader, u32::from_be_bytes(*b"rmw "), path) else {
            eprintln!("kit skipped: no {path}.shader_water");
            return;
        };
        let mut shaders = Halo3Shaders::new(&crate::host::test_host(), &source);
        let definition = shaders.definition(&found.definition_path).expect("water's definition reads");
        let pass = shaders.method_pass(&definition, &options_of(&found), "static_per_vertex", Halo3Vertex::World, &[]).unwrap();
        assert_eq!(pass.layout, WATER_LAYOUT);
        let switch = |pass: &PassRef| {
            pass.interface.as_deref().and_then(|i| i.block.as_ref()).is_some_and(|b| b.members.iter().any(|m| m.name == "k_is_water_tessellated"))
        };
        assert!(switch(&pass), "water's block lacks k_is_water_tessellated");
        let vertex = shaders.stage(pass.vertex).unwrap();
        assert!(vertex.source.contains("wave_displacement_array"), "the vertex stage does not sample the displacement");
        let plain = shaders.definition("shaders\\shader").expect("shader's definition reads");
        let albedo = shaders.method_pass(&plain, &[0; 32], "albedo", Halo3Vertex::World, &[]).unwrap();
        assert!(!switch(&albedo), "a shader pass must not read as tessellated water");
    }

    /// Off the kit: `stipple` and an entry the definition lacks are refused,
    /// and the linked pass's stages meet (the pixel stage reads only what
    /// the vertex stage writes) for one Halo 3 `shader` template, which the
    /// kit sample in `harness/wgpu_sweeps.rs` covers more widely.
    #[test]
    fn halo3_a_shader_pass_is_linked_and_stipple_is_refused() {
        let Some(root) = kit_root(GameId::Halo3) else {
            return;
        };
        let source = kit_source_at(&root, GameId::Halo3);
        let mut shaders = Halo3Shaders::new(&crate::host::test_host(), &source);
        let definition = shaders.definition("shaders\\shader").expect("Halo 3's shader definition reads");
        // Every category at its first option (extra entries are ignored).
        let options = vec![0; 32];
        let stipple = shaders.method_pass(&definition, &options, "stipple", Halo3Vertex::World, &[]).unwrap_err();
        assert!(stipple.contains("ODST"), "{stipple}");
        assert!(shaders.method_pass(&definition, &options, "no_such_entry", Halo3Vertex::World, &[]).is_err());
        let pass = shaders.halo3_passes(&definition, &options, "albedo", VertexKind::World).unwrap();
        assert!(pass.state.depth_write);
        assert_eq!(pass.layout, halo3_layout(Halo3Vertex::World));
        validate(&shaders, &pass).unwrap();
        let interface = pass.interface.as_deref().unwrap();
        assert!(interface.attributes.iter().any(|attribute| attribute.semantic == "POSITION0"));
        let lit = shaders.halo3_passes(&definition, &options, "static_sh", VertexKind::Rigid).unwrap();
        assert!(!lit.state.depth_write);
        assert_ne!(lit.vertex, pass.vertex, "another entry on another vertex is another stage");
        validate(&shaders, &lit).unwrap();
        let again = shaders.halo3_passes(&definition, &options, "albedo", VertexKind::World).unwrap();
        assert_eq!((again.vertex, again.fragment), (pass.vertex, pass.fragment), "a pass is translated once");
    }
}

// ---- from Baboon app/model_preview/gen3/materials/prepare.rs

use crate::render_methods::render_method_submit::LIT_ENTRIES;
use crate::render_methods::render_method_submit::POSTPROCESS_SINGLE_PASS;
// (split from Baboon `app/model_preview/gen3/materials/prepare.rs`)

use blam_sim::tag_files::tag_loader::TagLoader;
use blam_shade::shader_compiler::shader_compiler_gen3::Gen3Pass;
use blam_tags::render_method::dialect::RenderMethodDialect;
use blam_tags::render_method::RenderMethod;

/// What a render method's definition compiles to for its options: its
/// passes, and the flags its blend and family set.
pub struct CompiledPasses {
    pub(crate) dialect: RenderMethodDialect,
    pub(crate) blend: AlphaBlendMode,
    pub(crate) decal: bool,
    pub(crate) decal_modulates_specular: bool,
    pub(crate) after_lighting: bool,
    /// Whether the definition is `screen`'s, which its clock follows.
    pub(crate) screen: bool,
    pub(crate) lit: Arc<Gen3Pass>,
    pub(crate) albedo: Option<Arc<Gen3Pass>>,
    pub(crate) camo: Option<Arc<Gen3Pass>>,
    pub(crate) shadow_generate: Option<Arc<Gen3Pass>>,
    pub(crate) dynamic_light: Option<Arc<Gen3Pass>>,
    pub(crate) prt: [Option<Arc<Gen3Pass>>; 3],
}

/// The method's definition read, and each entry point it draws through
/// compiled for its options: their wgpu reflections (GL removal P4).
pub fn compile_passes(
    reader: &TagLoader,
    method: &RenderMethod,
    caches: &mut ResolveCaches,
) -> Result<CompiledPasses, String> {
    let sources = caches
        .gen3_sources
        .get_or_insert_with(|| Gen3Sources::new(crate::host::RenderLoader::host(reader), reader.source()));
    // A level load translates no entry here (LOAD-PERF E3): each pass is
    // kept empty, for what the material draws through, and the bindings
    // come from its parameters ([`parameter_pass`]).
    let reflection = blam_shade::hlsl::program_memo::reflection_only();
    let untranslated = || Arc::new(Gen3Pass { fullscreen: false, vertex: String::new(), pixel: String::new(), uniforms: Vec::new(), textures: Vec::new() });
    let definition = sources
        .definition(&method.definition_path)
        .ok_or_else(|| format!("{} did not read", method.definition_path))?;
    let options: Vec<usize> = method
        .options
        .iter()
        .map(|option| (*option).max(0) as usize)
        .collect();
    let glass = method.group_tag == u32::from_be_bytes(*b"rmgl");
    let blend = definition.blend_of(&options, glass);
    // ODST's `black` has only `albedo`, which is all it needs to be black.
    let lit_entry = LIT_ENTRIES
        .iter()
        .chain(&["albedo"])
        .find(|entry| definition.entry_points.iter().any(|known| known == *entry))
        .ok_or("no lit entry point")?;
    let opaque = blend == AlphaBlendMode::Opaque;
    let dialect = sources.dialect();
    let rules = reader.render_rules().gen3;
    let has = |entry: &str| definition.entry_points.iter().any(|known| known == entry);
    // See `Gen3Rules::single_pass_entries`.
    let single_pass_entries =
        (rules.single_pass_entries && !opaque && has("single_pass_single_probe")).then_some((
            "single_pass_single_probe",
            "single_pass_single_probe_ambient",
        ));
    let lit_entry = single_pass_entries
        .as_ref()
        .map_or(lit_entry, |(entry, _)| entry);
    // `render_method_update_postprocess`: the single pass flag counts as blended.
    let single_pass = method
        .postprocess_definition
        .as_ref()
        .is_some_and(|baked| baked.flags & POSTPROCESS_SINGLE_PASS != 0);
    let own_albedo = !opaque || single_pass;
    // `render_albedo_decals`: into the albedo target, to be lit with what's under.
    let decal = definition.is_decal();
    let lit_entry = if decal { &"default" } else { lit_entry };
    let lit = if reflection {
        untranslated()
    } else if definition.name == "screen" {
        sources.screen_pass(&definition, &options)?
    } else {
        sources.pass(&definition, &options, lit_entry, own_albedo)?
    };
    let mut pass = |entry: &str, own_albedo: bool| -> Result<Arc<Gen3Pass>, String> {
        if reflection { Ok(untranslated()) } else { sources.pass(&definition, &options, entry, own_albedo) }
    };
    let albedo = (opaque
        && definition
            .entry_points
            .iter()
            .any(|entry| entry == "albedo"))
    .then(|| pass("albedo", false))
    .transpose()?;
    let camo = (definition
        .entry_points
        .iter()
        .any(|entry| entry == "active_camo"))
    .then(|| pass("active_camo", false))
    .transpose()?;
    let shadow_generate = (rules.shadow_generate && opaque && has("shadow_generate"))
        .then(|| pass("shadow_generate", false))
        .transpose()?;
    let dynamic_light = (opaque
        && definition
            .entry_points
            .iter()
            .any(|entry| entry == "dynamic_light"))
    .then(|| pass("dynamic_light", false))
    .transpose()?;
    // `render_mesh_part_default`: a mesh's `PRT vertex type` picks one.
    let mut prt = [None, None, None];
    for (slot, entry) in prt.iter_mut().zip([
        "static_prt_ambient",
        "static_prt_linear",
        "static_prt_quadratic",
    ]) {
        if opaque && has(entry) {
            *slot = Some(pass(entry, own_albedo)?);
        }
    }
    if let Some((_, ambient)) = single_pass_entries.filter(|(_, ambient)| has(ambient)) {
        prt[0] = Some(pass(ambient, own_albedo)?);
    }
    Ok(CompiledPasses {
        dialect,
        blend,
        decal,
        decal_modulates_specular: decal && blam_sim::render_methods::render_method_definitions::RenderMethodOptions::new(&definition, &options).decal_modulates_specular(),
        after_lighting: blam_sim::render_methods::render_method_definitions::RenderMethodOptions::new(&definition, &options).after_lighting(),
        screen: definition.name == "screen",
        lit,
        albedo,
        camo,
        shadow_generate,
        dynamic_light,
        prt,
    })
}

pub use blam_sim::bitmaps::bitmap_images::reach_lod_bias_with;
