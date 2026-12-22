//! Reach's object imposters on the wgpu renderer: the `imposter_model` a
//! placed object's `.model` names, drawn in its model's place as MCC
//! haloreach.dll draws it (`ida_q4_reach_imposters.md`, every rule M).
//!
//! # Which imposter, which alpha
//!
//! `sub_18024B84C` gives each object a model and an imposter alpha
//! ([`reach_compute_lod_and_alpha`](blam_sim::render::render_objects_reach::reach_compute_lod_and_alpha);
//! the hand-over [`ReachImposterSwap`]): an `imposter model` and a policy
//! other than `never`. `always` gives the imposter the model's alpha and
//! the model 0; `default` keeps the model until the imposter render
//! distance (times the object fade modifier) and ramps the imposter in over
//! the last `min(1.5, R·g1)` before it. The model's byte only gates its
//! draw (`sub_18029A960`, `> 0`); its fade here is the object's existing one.
//!
//! The game unloads an `impo` whose regions and permutations do not lie as
//! its render model's; such an object draws no imposter and keeps its model.
//!
//! # The draw (`c_imposter_renderer::render` M `sub_18025AFFC`)
//!
//! Explicit 116 (`explicit\render_imposter`), vertex type 27
//! (`s_object_imposter_vertex`), cull 2. With `b` the imposter byte
//! (`(int)(alpha · 255)`), `sub_18029A73C`:
//! - `b = 255`: the single-pass lighting pass (6), right after the instance
//!   imposters: entry `default`, colour write 15 (shared surface 16 and the
//!   normal), depth tested and written ([`object_imposter_state`]).
//! - `0 < b < 255`: the static-lighting pass (2): entry `albedo`, colour
//!   write rgb, alpha blend mode 15 (`src·1 + dst·srcα`): the shader writes
//!   `lit · (1 − a) · shadow mask` with `a = k_ps_imposter_blend_alpha = 1 −
//!   b/255`, so `dst = lit·shadow·b/255 + dst·(1 − b/255)`. Depth tested; it
//!   is written too where the model's byte is 0 (`set_z_buffer_mode(model
//!   byte ≠ 0)`), [`object_imposter_blend_state`].
//!
//! Per object (`sub_180299AB4`): `setup_per_object_render_state` (the
//! object's lighting, as its model's; the fade byte 255 at bits 0xA0, which
//! passes everywhere: no stipple), the four change colours
//! (`k_ps_imposter_changing_color_0..3`), `k_ps_imposter_blend_alpha` `1 −
//! b/255`; then (`sub_180299C64`) `k_ps_imposter_adjustment_constants` =
//! (`brightness adjustment` + 1, 0, 0, 0), the rigid bool (`node maps` ≤ 1),
//! and per render-model region the `impo` mesh at the **render model's**
//! mesh index of the object's permutation, its part 0.
//!
//! # Here
//!
//! - The vertex records are Halo 4's (`ObjectImposterPacking::Halo4`, which
//!   MCC Reach tool's PC branch writes byte for byte), the geometry read by
//!   [`read_imposter_geometry_for`].
//! - The object stands at rest: every node is the object's transform (as
//!   its model's parts, built in object space).
//! - `k_ps_texture_vmf_diffuse` is `rasterizer\diffusetable`.
//! - The cloud texture (sampler 1, `k_ps_texture_cloud`) is the one
//!   `render_object_imposters_begin` (`sub_18025AC70`) binds: the scenario's
//!   `skies[0]` `cloud texture` where that sky names one (`scenario +0x88`
//!   count, its element's `+0x28` tag index, `sub_18025A168(1, …)`), else
//!   `rasterizer_globals` `default bitmaps[0]`, `default 2D texture
//!   (white)` (game globals `+0x554`) ([`ReachObjectImposters::set_gel`]).
//!   MCC's DX11 shaders never sample it: `templated\analytical_mask.fx`'s
//!   `get_analytical_mask` returns 1 outside `SCOPE_LIGHTING`, so the
//!   translated passes declare no such texture and it changes no pixel.
//! - The model, imposter and instance alphas all take the object's own
//!   model's distances and imposter policy, over its own sphere.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use blam_shade::hlsl::emit::Stage;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, WgpuInterface};
use blam_sim::objects::object_lod_halo4::region_meshes;
use blam_sim::render::render_exposure::{stops_alt_exposure, stops_exposure};
use blam_sim::render::render_objects_reach::{ReachImposterSwap, reach_lod_byte};
use blam_sim::render::render_objects_static_lighting_reach::ReachObjectLighting;
use blam_sim::render::render_view::{DepthConvention, View};
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};
use blam_tags::tag_file_backends::TagSource;

use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::rasterizer::rasterizer_shader_definitions_reach::{ReachExplicit, ReachShaders};
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState, ShaderId};
use crate::render::render_instance::{Instance, InstanceLighting, PickId};
use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart, PartKind};
use crate::render::render_objects::Halo3LevelObjects;
use crate::render::render_objects_halo4::imposters::{ImposterGeometry, ObjectImposterPacking, object_imposter_layout_for, read_imposter_geometry_for};
use crate::render::render_scene::Scene;
use crate::render::render_stages::{PassFilter, Select, StageDesc, StageKind, StageView, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;
use crate::render::views::render_player_view::{BitmapSource, constant_texture};
use crate::render::views::render_player_view_reach::{ALBEDO_TARGET, NORMAL_TARGET, ReachSlot, SHADOW_MASK_TARGET, reach_stencil_mode};
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, MemberValue, PassRef, VertexKind, node_rows, patch_stage, write_member};
use crate::render_methods::render_method_submit_reach::{reach_level_global, reach_object_light_drawn};
use crate::structures::structure_instance_imposters_reach::{IMPOSTER_SELECT, IMPOSTER_TAGS, imposter_wetness};

/// The whole imposters' entry (pass 6, `default`).
pub const OBJECT_IMPOSTER: EntryName = EntryName("reach_object_imposter");
/// The partial imposters' entry (pass 2, `albedo`) where the model still
/// draws: depth tested only.
pub const OBJECT_IMPOSTER_BLEND: EntryName = EntryName("reach_object_imposter_blend");
/// The same where the model's byte is 0: depth written too.
pub const OBJECT_IMPOSTER_BLEND_Z: EntryName = EntryName("reach_object_imposter_blend_z");

/// The stencil reference every object draw sets
/// (`rasterizer_stipple_set_fade_byte(255, 0xA0, 0)`: mode 16 at level 4).
pub fn object_imposter_reference() -> u32 {
    crate::rasterizer::rasterizer_stipple_reach::fade_value(255, crate::rasterizer::rasterizer_stipple_reach::SINGLE_PASS_BITS)
}

/// Pass 6's state (module doc): back faces culled, depth tested and
/// written, mode 16 (which the fade byte 255 passes everywhere), the
/// shared surface 16 and the normal written.
pub fn object_imposter_state() -> PassState {
    PassState {
        depth_write: true,
        cull: CullKey::BACK,
        stencil: reach_stencil_mode(crate::rasterizer::rasterizer_stipple_reach::MODE_FADE),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, wgpu::ColorWrites::ALL.bits() as u8, 0, 0],
        ..PassState::default()
    }
}

/// Alpha blend mode 15 (`sub_1802524BC`, `0x3C9444A2`): `src·ONE +
/// dst·SRC_ALPHA`, alpha likewise.
pub fn imposter_blend() -> wgpu::BlendState {
    let component = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add };
    wgpu::BlendState { color: component, alpha: component }
}

/// Pass 2's state (module doc): blend mode 15, rgb written, depth tested
/// and written only when `writes_depth` (the model's byte 0).
pub fn object_imposter_blend_state(writes_depth: bool) -> PassState {
    PassState {
        blend: [BlendKey::new(Some(imposter_blend())), BlendKey::NONE, BlendKey::NONE, BlendKey::NONE],
        depth_write: writes_depth,
        cull: CullKey::BACK,
        stencil: reach_stencil_mode(crate::rasterizer::rasterizer_stipple_reach::MODE_FADE),
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0],
        ..PassState::default()
    }
}

/// Which pass an imposter draws in at byte `b` with the model's byte
/// `model` (`sub_18029A73C`): `None` for none.
pub fn imposter_entry(b: u8, model: u8) -> Option<EntryName> {
    match b {
        0 => None,
        255 => Some(OBJECT_IMPOSTER),
        _ if model != 0 => Some(OBJECT_IMPOSTER_BLEND),
        _ => Some(OBJECT_IMPOSTER_BLEND_Z),
    }
}

/// An `impo` loaded for one `.model`: its geometry, or why the game would
/// not draw it.
type LoadedImposter = Result<Arc<ImposterGeometry>, String>;

/// Per (`impo`, render model): the imposter, and the render model's
/// regions' permutations' `(mesh index, mesh count)`.
type LoadedPair = (LoadedImposter, Vec<Vec<(i64, i64)>>);

/// One object's imposter, as [`ReachObjectImposters::load`] found it.
#[derive(Debug, Clone)]
struct Found {
    /// `Halo3LevelObjects::objects` index.
    object: usize,
    geometry: Arc<ImposterGeometry>,
    /// The render model's mesh index per region and permutation.
    meshes: Vec<Vec<(i64, i64)>>,
}

/// One drawn imposter.
#[derive(Debug, Clone)]
pub struct ReachObjectImposterEntry {
    /// `Halo3LevelObjects::objects` index.
    pub object: u32,
    /// The imposter's scene instance.
    pub scene: u32,
    /// Its fade ([`FadeRange::of_object_imposter`]) and its model's
    /// ([`FadeRange::of_object`]), over the object's sphere.
    pub fade: FadeRange,
    pub model: FadeRange,
    pub sphere: BoundingSphere,
    /// The object's cluster: a view whose walk does not reach it draws
    /// neither the model nor its imposter.
    pub cluster: Option<(u8, u16)>,
}

impl ReachObjectImposterEntry {
    /// The imposter's and the model's bytes from `view`.
    pub fn bytes(&self, view: &View) -> (u8, u8) {
        (reach_lod_byte(self.fade.alpha(view, &self.sphere)), reach_lod_byte(self.model.alpha(view, &self.sphere)))
    }
}

/// The level's object imposters, chosen per view.
#[derive(Debug, Clone, Default)]
pub struct ReachObjectImposters {
    pub entries: Vec<ReachObjectImposterEntry>,
    found: Vec<Found>,
    /// The exposure every imposter material reads, in stops (`f32` bits).
    pub stops: Arc<AtomicU32>,
    /// The cloud texture every imposter material binds
    /// ([`Self::set_gel`]); white until it is set.
    pub cloud: Arc<std::sync::Mutex<Option<MaterialTexture>>>,
    /// The level's hidden objects, whose imposters do not draw.
    pub hidden: HiddenObjects,
}

/// What [`ReachObjectImposters::load`] and [`ReachObjectImposters::place`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReachObjectImpostersBuilt {
    /// Objects whose model names an imposter (policy not `never`), those
    /// whose imposter loaded, and those drawn with one.
    pub named: usize,
    pub loaded: usize,
    pub drawn: usize,
}

impl ReachObjectImposters {
    /// Every object of `objects` whose `.model` names an imposter it draws
    /// (policy not `never`, the `impo` read and laid out as its render
    /// model): its geometry kept, and its fade given the hand-over
    /// ([`ReachImposterSwap`]) — before its model is meshed, so the model's
    /// instances take it. An `impo` the game would unload is noted and left.
    pub fn load(host: &crate::host::Host, source: &TagSource, objects: &mut Halo3LevelObjects, notes: &mut Vec<String>) -> (Self, ReachObjectImpostersBuilt) {
        use blam_sim::render::render_objects::ObjectFade;
        use blam_sim::render::render_objects_reach::REACH_OBJECT_FADE_MODIFIER;
        let mut out = Self { hidden: objects.hidden.clone(), ..Self::default() };
        let mut built = ReachObjectImpostersBuilt::default();
        let reader = crate::host::loader(host, source);
        let packing = ObjectImposterPacking::Halo4;
        let mut loaded: HashMap<(String, String), LoadedPair> = HashMap::new();
        for index in 0..objects.objects.len() {
            if objects.instance(index).is_none() {
                continue;
            }
            let Some(definition) = objects.definition_of(index) else { continue };
            let (Some(lod), Some(impo_path)) = (definition.reach_lod, definition.imposter_model.clone()) else { continue };
            if !lod.has_imposter() {
                continue;
            }
            let Some(model) = objects.objects[index].model.and_then(|m| objects.models.get(m as usize)) else { continue };
            built.named += 1;
            let render_path = model.render_model.clone();
            let (geometry, meshes) = loaded
                .entry((impo_path.clone(), render_path.clone()))
                .or_insert_with(|| {
                    let render = reader.load(&render_path, "render_model", *b"mode").map(|tag| region_meshes(&tag)).unwrap_or_default();
                    let geometry = reader
                        .load(&impo_path, "imposter_model", *b"impo")
                        .map_err(|error| error.to_string())
                        .and_then(|impo| {
                            // The render model's region and permutation layout,
                            // or the game unloads it ("render model
                            // region/permutation mismatch").
                            let own = region_meshes(&impo);
                            let same = own.len() == render.len() && own.iter().zip(&render).all(|(a, b)| a.len() == b.len());
                            if !same {
                                return Err("its regions and permutations do not lie as its render model's (unloaded)".to_owned());
                            }
                            read_imposter_geometry_for(&impo, packing).map(Arc::new)
                        });
                    (geometry, render)
                })
                .clone();
            match geometry {
                Ok(geometry) => {
                    built.loaded += 1;
                    let object = &mut objects.list.objects[index];
                    if let ObjectFade::Reach { imposter, .. } = &mut object.fade {
                        *imposter = ReachImposterSwap::of(&lod, REACH_OBJECT_FADE_MODIFIER, true);
                    }
                    out.found.push(Found { object: index, geometry, meshes });
                }
                Err(why) => {
                    let note = format!("object imposter {impo_path}: {why}");
                    if !notes.contains(&note) {
                        notes.push(note);
                    }
                }
            }
        }
        (out, built)
    }

    /// The loaded imposters into `scene`: a mesh and instance each (tagged
    /// as the instance imposters, a rig bit, so only their stages draw
    /// them), its material translated through `shaders`, lit from `lights`
    /// by the object's probe. Returns the stages the materials name, and
    /// how many imposters it placed.
    pub fn place(&mut self, scene: &mut Scene, objects: &Halo3LevelObjects, source: &TagSource, shaders: &mut ReachShaders, lights: &Arc<[ReachObjectLighting]>, notes: &mut Vec<String>) -> (Vec<ShaderStage>, usize) {
        let mut new_stages = Vec::new();
        let mut drawn = 0;
        if self.found.is_empty() {
            return (new_stages, drawn);
        }
        let layout = match object_imposter_layout_for(ObjectImposterPacking::Halo4) {
            Ok(layout) => layout,
            Err(why) => {
                notes.push(format!("object imposters left out: {why}"));
                return (new_stages, drawn);
            }
        };
        let passes = match object_imposter_passes(shaders) {
            Ok(passes) => passes,
            Err(why) => {
                notes.push(format!("object imposters (explicit 116): {why}"));
                return (new_stages, drawn);
            }
        };
        new_stages.extend(passes.stages.iter().cloned());
        let diffuse_table = BitmapSource {
            source: source.clone(),
            path: blam_sim::scenario::scenario_lightmap_reach::DIFFUSE_TABLE.to_owned(),
            image: 0,
            kind: InterfaceTextureKind::D2,
        }
        .texture(SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] });
        for found in std::mem::take(&mut self.found) {
            let object = &objects.objects[found.object];
            let Some(instance) = objects.instance(found.object) else { continue };
            // Per region, the render model's mesh at the object's
            // permutation, its part 0 in the `impo`.
            let parts: Vec<(u32, u32)> = found
                .meshes
                .iter()
                .zip(&object.permutations)
                .filter_map(|(permutations, chosen)| {
                    let (mesh, _) = permutations.get(usize::from((*chosen)?))?;
                    found.geometry.mesh_spans.get(usize::try_from(*mesh).ok()?).copied().flatten()
                })
                .collect();
            if parts.is_empty() {
                continue;
            }
            let Some(fade) = FadeRange::of_object_imposter(object.fade) else { continue };
            let material = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry {
                passes: Arc::new(ReachObjectImposterMaterial {
                    passes: passes.clone(),
                    brightness: found.geometry.brightness,
                    rigid: found.geometry.rigid,
                    change_colors: object.change_colors,
                    lights: Arc::clone(lights),
                    diffuse_table: diffuse_table.clone(),
                    stops: Arc::clone(&self.stops),
                    cloud: Arc::clone(&self.cloud),
                }),
            });
            let mesh = MeshId(scene.meshes.len() as u32);
            scene.meshes.push(MeshEntry {
                desc: MeshDesc {
                    layout: layout.clone(),
                    vertices: Arc::clone(&found.geometry.vertices),
                    indices: Arc::clone(&found.geometry.indices),
                    parts: parts.into_iter().map(|(index_start, index_count)| MeshPart { index_start, index_count, material, kind: PartKind::Opaque, sort: None }).collect(),
                    streams: Vec::new(),
                    bounds: found.geometry.bounds,
                },
            });
            let at = scene.instances.len() as u32;
            scene.instances.push(Instance {
                mesh,
                transform: object.transform,
                lighting: InstanceLighting::Probe(object.light),
                cubemap: None,
                fade,
                cluster: object.cluster,
                tags: IMPOSTER_TAGS,
                pick: objects.instances.get(instance as usize).map_or(PickId::NONE, |i| i.pick),
            });
            self.entries.push(ReachObjectImposterEntry { object: found.object as u32, scene: at, fade, model: FadeRange::of_object(object.fade), sphere: object.sphere, cluster: object.cluster });
            drawn += 1;
        }
        (new_stages, drawn)
    }

    /// The cloud texture `render_object_imposters_begin` binds
    /// (`sub_18025AC70`, module doc): `gel`'s first sky's, else white.
    pub fn set_gel(&self, gel: &crate::render::lighting_interface_reach::ReachGel) {
        *self.cloud.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = gel.texture(0).cloned();
    }

    /// The cloud texture the imposters bind: [`Self::set_gel`]'s, or `None`
    /// for the white default.
    pub fn cloud_texture(&self) -> Option<MaterialTexture> {
        self.cloud.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// The exposure every imposter takes from the next draw on.
    pub fn set_exposure_stops(&self, stops: f32) {
        self.stops.store(stops.to_bits(), Ordering::Relaxed);
    }

    /// The imposters `view` draws by entry (module doc): in the frustum,
    /// in a cluster its walk reached (`clusters`; `None` every cluster),
    /// their byte above 0, their object not hidden.
    pub fn drawn(&self, view: &View, clusters: Option<&[(u8, u16)]>) -> Vec<(EntryName, u32)> {
        let frustum = view.frustum();
        let hidden = self.hidden.current();
        self.entries
            .iter()
            .filter(|entry| !hidden.contains(&entry.object))
            .filter(|entry| crate::structures::structure_instance_imposters_reach::imposter_reached(clusters, entry.cluster))
            .filter(|entry| sphere_test(&frustum, &entry.sphere) != SphereTest::Outside)
            .filter_map(|entry| {
                let (b, model) = entry.bytes(view);
                Some((imposter_entry(b, model)?, entry.scene))
            })
            .collect()
    }

    /// `view`'s stages: the whole imposters after the instance imposters in
    /// the single-pass slot, the partial ones after static lighting; none
    /// where nothing shows.
    pub fn stages(&self, view: &View, clusters: Option<&[(u8, u16)]>) -> Vec<(ReachSlot, StageDesc)> {
        let drawn = self.drawn(view, clusters);
        let mut out = Vec::new();
        for (entry, slot, name) in [
            (OBJECT_IMPOSTER, ReachSlot::SinglePass, "object imposters"),
            (OBJECT_IMPOSTER_BLEND, ReachSlot::StaticLighting, "object imposters blended"),
            (OBJECT_IMPOSTER_BLEND_Z, ReachSlot::StaticLighting, "object imposters blended, depth written"),
        ] {
            let visible: Vec<(u32, f32)> = drawn.iter().filter(|(e, _)| *e == entry).map(|&(_, scene)| (scene, 1.0)).collect();
            if !visible.is_empty() {
                out.push((slot, object_imposter_stage(view, visible, entry, name)));
            }
        }
        out
    }
}

/// One stage of object imposters from `view` over `visible`, drawing
/// `entry`: pass 6's into shared surface 16 and the normal, pass 2's into
/// the accumulation with the shadow mask an input.
pub fn object_imposter_stage(view: &View, visible: Vec<(u32, f32)>, entry: EntryName, name: &'static str) -> StageDesc {
    let targets = if entry == OBJECT_IMPOSTER {
        TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() }
    } else {
        TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: vec![SHADOW_MASK_TARGET] }
    };
    StageDesc {
        name,
        kind: StageKind::Draw,
        targets,
        select: Select { tags: IMPOSTER_SELECT, pass: PassFilter::All },
        entry,
        stencil_reference: object_imposter_reference(),
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: visible, objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

/// The three passes of explicit 116, made once.
#[derive(Clone)]
struct ObjectImposterPasses {
    whole: PassRef,
    blend: PassRef,
    blend_z: PassRef,
    whole_interface: Arc<WgpuInterface>,
    blend_interface: Arc<WgpuInterface>,
    stages: Arc<[ShaderStage]>,
}

/// Entry `entry` of explicit 116, its stages patched for the renderer.
fn object_imposter_pass(shaders: &mut ReachShaders, entry: &'static str, stages: &mut Vec<ShaderStage>) -> Result<(ShaderId, Option<ShaderId>, Arc<WgpuInterface>), String> {
    let made = shaders.explicit(ReachExplicit::ObjectImposter(entry), &[])?;
    let interface = made.interface.clone().ok_or("an object imposter pass without an interface")?;
    let mut keep = |id: ShaderId, kind: Stage| -> Result<ShaderId, String> {
        let kept = shaders.stage(id).ok_or("an object imposter stage not kept")?;
        let text = patch_stage(&kept.source, kind, DepthConvention::Direct)?;
        let stage = ShaderStage { label: "reach object imposter", source: StageSource::Glsl { source: Arc::from(text), fragment: kind == Stage::Pixel }, entry: "main".to_owned() };
        let id = stage.id();
        stages.push(stage);
        Ok(id)
    };
    let vertex = keep(made.vertex, Stage::Vertex)?;
    let fragment = made.fragment.map(|id| keep(id, Stage::Pixel)).transpose()?;
    Ok((vertex, fragment, interface))
}

fn object_imposter_passes(shaders: &mut ReachShaders) -> Result<ObjectImposterPasses, String> {
    let layout = object_imposter_layout_for(ObjectImposterPacking::Halo4)?.id();
    let mut stages = Vec::new();
    let (vertex, fragment, whole_interface) = object_imposter_pass(shaders, "default", &mut stages)?;
    let whole = PassRef { vertex, fragment, layout, interface: Some(whole_interface.clone()), state: object_imposter_state() };
    let (vertex, fragment, blend_interface) = object_imposter_pass(shaders, "albedo", &mut stages)?;
    let blend = PassRef { vertex, fragment, layout, interface: Some(blend_interface.clone()), state: object_imposter_blend_state(false) };
    let blend_z = PassRef { state: object_imposter_blend_state(true), ..blend.clone() };
    Ok(ObjectImposterPasses { whole, blend, blend_z, whole_interface, blend_interface, stages: Arc::from(stages) })
}

/// One object's imposter material (module doc).
pub struct ReachObjectImposterMaterial {
    passes: ObjectImposterPasses,
    brightness: f32,
    rigid: bool,
    change_colors: [[f32; 3]; 4],
    lights: Arc<[ReachObjectLighting]>,
    diffuse_table: MaterialTexture,
    stops: Arc<AtomicU32>,
    cloud: Arc<std::sync::Mutex<Option<MaterialTexture>>>,
}

impl ReachObjectImposterMaterial {
    fn interface(&self, entry: EntryName) -> &Arc<WgpuInterface> {
        if entry == OBJECT_IMPOSTER { &self.passes.whole_interface } else { &self.passes.blend_interface }
    }

    fn value(&self, name: &str, count: usize, draw: &DrawContext<'_>, instance: Option<&Instance>) -> Option<MemberValue> {
        let view = draw.view;
        let stops = f32::from_bits(self.stops.load(Ordering::Relaxed));
        let floats = |v: [f32; 4]| Some(MemberValue::Value(Gen3Value::Floats(v)));
        match name {
            "View_Projection" => {
                let vp = view.view_projection();
                return Some(MemberValue::Matrix(std::array::from_fn(|i| vp[i / 4][i % 4])));
            }
            // Reach's shaders read `Camera_Position` out of its columns
            // (the level materials' `camera_matrices`).
            "Camera_To_World" | "View" => {
                let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
                let (view_matrix, camera_to_world) = crate::render_methods::render_method_submit::camera_matrices(view.forward, row(1), view.position);
                return Some(MemberValue::Matrix(if name == "View" { view_matrix } else { camera_to_world }));
            }
            "Camera_Position" | "Camera_Position_PS" => {
                let [x, y, z] = view.position;
                return floats([x, y, z, 0.0]);
            }
            "Camera_Backward" => {
                let [x, y, z] = view.forward;
                return floats([-x, -y, -z, 0.0]);
            }
            "Position_Compression_Scale" => return floats([1.0; 4]),
            "Position_Compression_Offset" => return floats([0.0; 4]),
            "Nodes" => return Some(MemberValue::Value(Gen3Value::FloatArray(node_rows(count, &[], instance.map(|i| &i.transform))))),
            "k_bool_render_rigid_imposter" => return Some(MemberValue::Value(Gen3Value::Integer(i32::from(self.rigid)))),
            "k_ps_wetness_coefficients" => return floats(imposter_wetness(stops_exposure(stops)[0])),
            "g_exposure" => return floats(stops_exposure(stops)),
            "g_alt_exposure" => return floats(stops_alt_exposure(stops)),
            name if name.contains("imposter_adjustment_constants") => return floats([self.brightness, 0.0, 0.0, 0.0]),
            name if name.contains("imposter_blend_alpha") => {
                let alpha = instance.and_then(|i| Some(i.fade.alpha(view, &crate::render::render_visibility::instance_sphere(draw.scene, draw.instance)?))).unwrap_or(1.0);
                let a = 1.0 - f32::from(reach_lod_byte(alpha)) / 255.0;
                return floats([a; 4]);
            }
            name if name.contains("imposter_changing_color_") => {
                let k: usize = name.rsplit('_').next().and_then(|k| k.parse().ok())?;
                let [r, g, b] = *self.change_colors.get(k)?;
                return floats([r, g, b, 0.0]);
            }
            _ => {}
        }
        let light = match instance.map(|i| i.lighting) {
            Some(InstanceLighting::Probe(index)) => self.lights.get(index as usize),
            _ => None,
        };
        let drawn = light.and_then(|l| reach_object_light_drawn(l, instance, view, stops));
        reach_level_global(name, view, drawn.as_ref().or(light)).map(MemberValue::Value)
    }
}

impl MaterialPasses for ReachObjectImposterMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        match entry {
            OBJECT_IMPOSTER => Some(self.passes.whole.clone()),
            OBJECT_IMPOSTER_BLEND => Some(self.passes.blend.clone()),
            OBJECT_IMPOSTER_BLEND_Z => Some(self.passes.blend_z.clone()),
            _ => None,
        }
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    /// `rasterizer\diffusetable` at `k_ps_texture_vmf_diffuse`, the shadow
    /// mask for the blended entry, the cloud texture at
    /// `k_ps_texture_cloud` (white without one), white for the rest.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = draw;
        let mut bindings: Vec<_> = self.interface(entry).textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        bindings
            .iter()
            .map(|binding| {
                if binding.name.contains("vmf_diffuse") {
                    self.diffuse_table.clone()
                } else if binding.name.contains("shadow_mask") {
                    MaterialTexture::frame(SHADOW_MASK_TARGET, SamplerState::point_clamp())
                } else if let Some(cloud) = binding.name.contains("texture_cloud").then(|| self.cloud.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()).flatten() {
                    cloud
                } else {
                    constant_texture(binding.kind, [255; 4])
                }
            })
            .collect()
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let Some(block) = self.interface(entry).block.as_ref() else { return Vec::new() };
        let instance = draw.scene.instance_now(draw.instance);
        let mut bytes = vec![0u8; block.size as usize];
        for member in &block.members {
            if let Some(value) = self.value(&member.name, member.count as usize, draw, instance.as_deref()) {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.passes.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;
    use blam_sim::render::render_objects::ObjectFade;
    use blam_sim::render::render_objects_reach::{ReachFadeThrottle, ReachLodView, reach_compute_lod_and_alpha};
    use blam_sim::visibility::visibility_collection::collection_lod_scale;

    /// A view down +x whose LOD distance to the sphere (`center`, `radius`)
    /// is `lod`.
    fn view_at(center: [f32; 3], radius: f32, lod: f32) -> View {
        let camera = |x: f32| blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x, y: center[1], z: center[2] }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        let k = collection_lod_scale(&camera(0.0));
        camera(center[0] - radius - lod / k)
    }

    /// Objects 0's and 1's imposters, both ahead of the view.
    pub(crate) fn hiding_probe(hidden: &HiddenObjects) -> HidingProbe {
        let sphere = BoundingSphere { center: [20.0, 0.0, 0.0], radius: 1.0 };
        let entry = |object| ReachObjectImposterEntry { object, scene: object, fade: FadeRange::default(), model: FadeRange::default(), sphere, cluster: None };
        let imposters = ReachObjectImposters { entries: vec![entry(0), entry(1)], hidden: hidden.clone(), ..ReachObjectImposters::default() };
        HidingProbe::new("imposters", move |_| imposters.drawn(&view_at(sphere.center, sphere.radius, 10.0), None).iter().map(|&(_, scene)| scene).collect())
    }

    /// The pass a byte pair picks (`sub_18029A73C`): none at 0, pass 6 whole,
    /// pass 2 blended between, its depth written once the model's byte is 0.
    #[test]
    fn the_imposter_byte_picks_its_pass() {
        assert_eq!(imposter_entry(0, 255), None);
        assert_eq!(imposter_entry(255, 255), Some(OBJECT_IMPOSTER));
        assert_eq!(imposter_entry(254, 9), Some(OBJECT_IMPOSTER_BLEND));
        assert_eq!(imposter_entry(1, 0), Some(OBJECT_IMPOSTER_BLEND_Z));
        // Blend mode 15 over a red model at b = 64: `lit · b/255 + dst · (1 − b/255)`.
        let a = 1.0 - 64.0 / 255.0;
        let (lit, dst) = (0.8_f32, 1.0_f32);
        let src = lit * (1.0 - a);
        assert!((src + dst * a - (lit * 64.0 / 255.0 + dst * (1.0 - 64.0 / 255.0))).abs() < 1e-6);
        assert_eq!(object_imposter_reference(), 0xA4, "mode 16 at level 4 with bits 0xA0");
    }

    /// With the Reach kit: a placed `generator_x_large` (its `.model` names
    /// an imposter, policy `default`) loads its `impo`, hands its model
    /// over and draws the imposter: across the imposter render distance the
    /// model's and the imposter's alphas are `sub_18024B84C`'s
    /// (`reach_compute_lod_and_alpha` at MCC's throttle) and the pass
    /// follows the byte: none inside the ramp's start, blended in the ramp
    /// (the model still drawn), whole past it (the model gone), none past
    /// the disappear distance. The passes translate, reading the blend alpha,
    /// the brightness, the change colours and the diffuse table. Control:
    /// the same object without the hand-over keeps its model past the
    /// imposter distance.
    #[test]
    fn kit_generator_hands_its_model_to_its_imposter() {
        use blam_sim::objects::object_placement::ObjectType;
        let path = "objects\\props\\human\\unsc\\generator_x_large\\generator_x_large";
        let placing = crate::render::render_objects_reach::shield_impact::level::tests::kit_objects_placing(
            blam_tags::game::GameId::HaloReach,
            "levels\\multi\\35_island\\35_island",
            &[(ObjectType::Machine, "device_machine", path)],
        );
        let Some((mut objects, source, added)) = placing else { return };
        let object = added[0];
        let lod = objects.definition_of(object).and_then(|d| d.reach_lod).expect("a Reach model");
        let before = objects.objects[object].fade;
        let host = crate::host::test_host();
        let mut notes = Vec::new();
        let (mut imposters, mut built) = ReachObjectImposters::load(&host, &source, &mut objects, &mut notes);
        eprintln!("NOTE generator: {lod:?}; {built:?}; {notes:?}");
        assert!(lod.has_imposter(), "the generator's model names an imposter");
        assert!(built.loaded >= 1, "its impo loads: {notes:?}");
        let ObjectFade::Reach { center, radius, begin, disappear, imposter, .. } = objects.objects[object].fade else { panic!("a Reach fade") };
        let far = lod.imposter_render * blam_sim::render::render_objects_reach::REACH_OBJECT_FADE_MODIFIER;
        assert_eq!(imposter, ReachImposterSwap::Past { far }, "policy default");
        let mut shaders = ReachShaders::new(&host, &source);
        let lights: Arc<[ReachObjectLighting]> = Arc::from(vec![blam_sim::render::render_objects_static_lighting_reach::reach_default_object_lighting(0.0); objects.objects.len() + 1]);
        let mut scene = Scene::default();
        let (stages, drawn) = imposters.place(&mut scene, &objects, &source, &mut shaders, &lights, &mut notes);
        built.drawn = drawn;
        assert!(!stages.is_empty() && built.drawn > 0, "the passes translate: {notes:?}");
        let entry = imposters.entries.iter().find(|e| e.object as usize == object).expect("the generator's imposter is placed").clone();
        assert!(!scene.meshes[scene.instances[entry.scene as usize].mesh.0 as usize].desc.parts.is_empty());
        // MCC's alphas at LOD distance `d` (a living object, no camouflage).
        let game = |d: f32| {
            let mut own = lod;
            (own.begin, own.disappear) = (begin / blam_sim::render::render_objects_reach::REACH_OBJECT_FADE_MODIFIER, disappear / blam_sim::render::render_objects_reach::REACH_OBJECT_FADE_MODIFIER);
            reach_compute_lod_and_alpha(&own, &ReachFadeThrottle::MCC, &ReachLodView { distance: d, camo: 0.0, shadow_scale: 1.0, ticks_since_death: None })
        };
        let plain = FadeRange::of_object(before);
        let ramp = 1.5_f32.min(far);
        let mut seen = Vec::new();
        for (d, expected) in [
            (far - ramp - 0.5, None),
            (far - 0.5 * ramp, Some(OBJECT_IMPOSTER_BLEND)),
            (far + 0.5, Some(OBJECT_IMPOSTER)),
            (disappear + 1.0, None),
        ] {
            let view = view_at(center, radius, d);
            let alphas = game(d);
            let (b, model) = entry.bytes(&view);
            let (imposter_alpha, model_alpha) = (entry.fade.alpha(&view, &entry.sphere), entry.model.alpha(&view, &entry.sphere));
            eprintln!("NOTE d {d}: game {alphas:?}; here model {model_alpha} imposter {imposter_alpha}");
            assert!((imposter_alpha - alphas.imposter).abs() < 1e-3 && (model_alpha - alphas.model).abs() < 1e-3, "at {d}");
            assert_eq!(imposter_entry(b, model), expected, "the pass at {d}");
            // This object's imposter's stage, of the level's.
            let drawn: Vec<_> = imposters
                .stages(&view, None)
                .into_iter()
                .filter(|(_, stage)| stage.view.as_ref().and_then(|v| v.visible.as_ref()).is_some_and(|v| v.instances.iter().any(|(i, _)| *i == entry.scene)))
                .map(|(slot, stage)| (slot, stage.entry))
                .collect();
            seen.push(drawn.clone());
            match expected {
                Some(OBJECT_IMPOSTER) => assert!(drawn.contains(&(ReachSlot::SinglePass, OBJECT_IMPOSTER)), "{drawn:?}"),
                Some(entry) => assert!(drawn.contains(&(ReachSlot::StaticLighting, entry)), "{drawn:?}"),
                None => assert!(drawn.is_empty(), "{drawn:?}"),
            }
            if d > far && d < disappear {
                assert_eq!(model_alpha, 0.0, "past the imposter distance the model is gone");
                assert!(plain.alpha(&view, &entry.sphere) > 0.0, "control: without the hand-over the model stays");
            }
        }
        // The passes read what the game sets.
        let passes = object_imposter_passes(&mut shaders).expect("explicit 116 translates");
        let names = |interface: &WgpuInterface| -> Vec<String> {
            interface.block.iter().flat_map(|b| b.members.iter().map(|m| m.name.clone())).chain(interface.textures.iter().map(|t| t.name.clone())).collect()
        };
        let (whole, blend) = (names(&passes.whole_interface), names(&passes.blend_interface));
        eprintln!("NOTE default reads {whole:?}\nNOTE albedo reads {blend:?}");
        for wanted in ["imposter_adjustment_constants", "changing_color_0", "vmf_diffuse", "p_lighting_constant_0", "Nodes"] {
            assert!(whole.iter().any(|n| n.contains(wanted)), "default reads {wanted}");
        }
        for wanted in ["imposter_blend_alpha", "shadow_mask"] {
            assert!(blend.iter().any(|n| n.contains(wanted)), "albedo reads {wanted}");
        }
        // `get_analytical_mask` is 1 outside `SCOPE_LIGHTING`: the cloud
        // texture MCC binds is read by neither pass.
        assert!(!whole.iter().chain(&blend).any(|n| n.contains("texture_cloud")), "no pass samples the cloud texture");
    }
}
