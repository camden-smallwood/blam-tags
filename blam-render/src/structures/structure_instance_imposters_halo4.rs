//! Halo 4's instance imposters on the wgpu renderer (package W8): the BSP
//! connect's build (`blam_sim::structures::structure_instance_imposters_reach`,
//! Reach's builder; Halo 4's own not read) drawn in the single-pass lighting
//! stage (stage 5: decorators and imposters, packed RGBk into the albedo,
//! 1-h4-level.md §2.3), then moved into the light by stage 12's composite
//! where their stencil bit 7 is set.
//!
//! # The draw (`c_imposter_renderer::render_instances` X `0x82A980F8`, 1-h4 §2.3)
//!
//! Explicit 117 (`rasterizer_globals.explicit shaders[117]`,
//! `explicit_shaders\imposters\render_instance_imposter`) on vertex type 26,
//! its `_default` technique (the polygon) for every imposter but the cards,
//! `albedo` (the card) for the cards, each on its `structure_instance_imposter`
//! pass. The polygon's colour is `rgb · 2^(a · 63.75 − 31.75) · brightness.x`
//! with `brightness` = the instance's `imposter brightness` + 1; the pixel
//! stage writes `PackRGBk(colour)` into the albedo and the encoded normal
//! into the normal. Z test and write, no cull, stencil mode 9 (stamps 0xA0:
//! bit 7 is stage 12's composite test).
//!
//! The vertex is Reach's ([`crate::structures::structure_instance_imposters_reach`]: four floats of world
//! position, the ARGB dword as D3DCOLOR's bytes), the mesh compression the
//! identity (`vs_mesh_position_compression_scale` 1, `_offset` 0). The
//! player view's group collector selects imposters together with BSP
//! geometry. [`ImposterSelection`] supplies the standalone frustum and
//! cluster selection for unsupported BSPs and All Clusters.
//!
//! An individual paired transition uses mode 20 at `0xA0 | (mesh_byte >> 4)`
//! (tag_test: H4 `0x1408A2AD0`, H2AMP `0x14089F9D0`). Both draws pass at stencil
//! equality; groups and the unpaired fallback stamp mode 9.
//! A group no cluster lists (`cluster count` 0) is left out at placing, as
//! the game's collector never reaches it (`AddInstanceGroupsToVisibilityViaFrusta`, X
//! `0x82AA1450`, M `0x14077D4F0`, A `0x140774680`;
//! [`place_imposters`]'s module). Halo 4's builder is taken to be Reach's
//! (`[inferred]`, W1 to confirm in M).
//!
//! # Which clusters reach an imposter
//!
//! `c_visibility_collection::collect_structure_elements_from_regions` (X
//! `0x8385C2D8`) walks the view's visibility region cluster by cluster and,
//! for each whose `instance imposter cluster mopp index` (cluster `+0x42`)
//! is set, calls `AddInstanceGroupsToVisibilityViaFrusta` for that cluster
//! alone: its MOPP is queried with each of the cluster's volumes, and each
//! group hit (once per BSP, a bit set over the groups) either goes whole to
//! `visibility_add_structure_instance_impostor_group_to_global_list` (X
//! `0x8385CB40`, M `0x14077EC90`, A `0x140775E20`) past `IO fade modifier ·
//! maximum imposter distance + minimum centrifugal distance`, or its members
//! to `visibility_add_all_structure_instances_to_global_list` (X
//! `0x82A8FAE0`; `visibility_add_instance_group_members_r4` in M) or
//! `visibility_add_structure_instances_to_global_list` (X `0x82A93030`; M
//! `0x14077F010`, a group's own MOPP's hits), both of which add a member's
//! own imposter through `MaybeAddInstanceImposter` (X `0x82A93390`, called
//! from those two alone). The group add and `0x82A93030` are called from
//! `AddInstanceGroupsToVisibilityViaFrusta` alone; `0x82A8FAE0` also from
//! `AddAllInstanceGroupsToVisibility` (X `0x8385C220`, every group of the
//! BSP), the collection's debug branch, still taken per visible cluster. So
//! no imposter draws unless the walk reached a cluster that lists its group.
//! The player view uses the assembled group memberships and conservative
//! bounds through those six-plane volumes. The fallback
//! [`H4Imposters::stages_in`] uses each member's own cluster and the full
//! frustum when that group data or a complete region is unavailable.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::structures::structure_instance_imposters_reach::{InstanceImposter, InstanceImposterKind, LevelInstanceImposters};

use crate::decorators::decorators_halo4::h4_stencil_mode;
use crate::decorators::decorators_halo4::share_slot_samplers;
use crate::decorators::decorators_halo4::translated_pass;
use crate::render_methods::render_method_submit::ALBEDO_TARGET;
use crate::render::views::render_player_view_halo4::H4Slot;
use crate::render_methods::render_method_submit::NORMAL_TARGET;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::render::lighting_interface_halo4::h4_frame_value;
use blam_shade::shader_compiler::material_shader_halo4::ExplicitStage;
use crate::rasterizer::rasterizer_shader_definitions_halo4::h4_explicit_path;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use crate::render::views::render_player_view::BitmapSource;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::write_member;
use crate::structures::structure_instance_imposters_reach::IMPOSTER_SELECT;
use crate::structures::structure_instance_imposters_reach::IMPOSTER_STENCIL_REFERENCE;
use crate::structures::structure_instance_imposters_reach::ImposterSelection;
use crate::structures::structure_instance_imposters_reach::ImpostersPlaced;
use crate::structures::structure_instance_imposters_reach::imposter_layout;
use crate::structures::structure_instance_imposters_reach::place_imposters;
use crate::structures::structure_instance_imposters_reach::try_imposter_layout;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_mesh::{MeshDesc, PartKind};
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetSet;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, WgpuInterface};
use blam_tags::tag_file_backends::TagSource;

/// The imposter stage's entry.
pub const H4_IMPOSTER: EntryName = EntryName("halo4_instance_imposter");

/// `render_instance_imposter`'s place in `rasterizer_globals.explicit shaders`.
pub const INSTANCE_IMPOSTER_EXPLICIT: usize = 117;

/// The technique pass both techniques draw on (`pass structure_instance_imposter`).
pub const IMPOSTER_PASS: &str = "structure_instance_imposter";

/// The state imposters draw in (module doc): both targets written.
pub fn h4_imposter_state() -> PassState {
    PassState {
        depth_write: true,
        cull: CullKey::NONE,
        stencil: h4_stencil_mode(9),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, wgpu::ColorWrites::ALL.bits() as u8, 0, 0],
        ..PassState::default()
    }
}

/// The imposter stage from `view` over `visible`: into the albedo and the
/// normal with the depth, mode 9's reference.
pub fn h4_imposter_stage(view: &View, visible: Vec<(u32, f32)>) -> StageDesc {
    StageDesc {
        name: "instance imposters",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: IMPOSTER_SELECT, pass: PassFilter::All },
        entry: H4_IMPOSTER,
        stencil_reference: IMPOSTER_STENCIL_REFERENCE,
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: visible, objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

/// Whether the planner can concatenate the already ordered imposter draws
/// for this stage. Explicit 117 reads the world-space vertices and the
/// view/material bindings. A run is bounded by its stencil state and
/// dynamic reference.
pub(crate) fn h4_imposter_runs(stage: &StageDesc) -> bool {
    stage.entry == H4_IMPOSTER
        && matches!(stage.kind, StageKind::Draw | StageKind::H4InstanceStipple { .. })
        && stage.state_override.as_ref().is_none_or(|state| state.polygon.topology() == wgpu::PrimitiveTopology::TriangleList)
        && !crate::render::render::frame_caches_off("campaign_cards")
}

/// The exact triangle-list indices of a placed imposter part. These are
/// already relative to the BSP's shared vertex buffer. The planner appends
/// them in submission order and extends only the immediately preceding
/// run with the same pipeline, material (including brightness and atlas)
/// and vertex allocation. A gap in the BSP buffer is not part of the run.
pub(crate) fn h4_imposter_run_indices(mesh: &MeshDesc, part: u32) -> Option<&[u32]> {
    let part = mesh.parts.get(part as usize)?;
    if !mesh.streams.is_empty() || part.kind != PartKind::Opaque || !part.index_count.is_multiple_of(3) {
        return None;
    }
    let end = part.index_start.checked_add(part.index_count)?;
    mesh.indices.get(part.index_start as usize..end as usize)
}

/// The sampler groups of an imposter pass: the atlas apart, one for the
/// rest (constant textures).
pub fn imposter_sampler_group(name: &str) -> u32 {
    u32::from(!name.contains("imposter_atlas"))
}

/// One imposter material: a technique's pass, the atlas for a card, the
/// brightness of its instances.
pub struct H4ImposterMaterial {
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Arc<[ShaderStage]>,
    atlas: Option<MaterialTexture>,
    atlas_scale: [f32; 2],
    /// `imposter brightness` + 1.
    brightness: f32,
}

impl H4ImposterMaterial {
    fn value(&self, name: &str, view: &View) -> Option<MemberValue> {
        let floats = |v: [f32; 4]| Some(MemberValue::Value(Gen3Value::Floats(v)));
        match name {
            "vs_view_view_projection_matrix" => {
                let vp = view.view_projection();
                return Some(MemberValue::Matrix(std::array::from_fn(|i| vp[i / 4][i % 4])));
            }
            "vs_view_camera_position" | "ps_camera_position" => {
                let [x, y, z] = view.position;
                return floats([x, y, z, 0.0]);
            }
            "vs_view_camera_backward" => {
                let [x, y, z] = view.forward;
                return floats([-x, -y, -z, 0.0]);
            }
            "vs_mesh_position_compression_scale" => return floats([1.0, 1.0, 1.0, 0.0]),
            "vs_mesh_position_compression_offset" => return floats([0.0; 4]),
            name if name.contains("atlas_tile_texcoord_scalar") => return floats([self.atlas_scale[0], self.atlas_scale[1], 0.0, 0.0]),
            name if name.contains("brightness") => return floats([self.brightness; 4]),
            _ => {}
        }
        h4_frame_value(name).map(MemberValue::Value)
    }
}

impl MaterialPasses for H4ImposterMaterial {
    fn shares_imposter_parameters(&self, entry: EntryName) -> bool {
        entry == H4_IMPOSTER
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == H4_IMPOSTER).then(|| self.pass.clone())
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    /// The atlas at `k_ps_texture_imposter_atlas`; white for the vMF table,
    /// which neither technique samples.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = (entry, draw);
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings
            .iter()
            .map(|binding| match (&self.atlas, binding.name.contains("imposter_atlas")) {
                (Some(atlas), true) => atlas.clone(),
                _ => constant_texture(binding.kind, [255; 4]),
            })
            .collect();
        share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        for member in &block.members {
            if let Some(value) = self.value(&member.name, draw.view) {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// Technique `technique` of explicit 117 on its imposter pass, translated
/// and patched, on the imposter layout in the imposter state; the paths it
/// read (so a gate can name the file).
pub fn h4_imposter_pass(shaders: &mut H4Shaders, source: &TagSource, technique: &str) -> Result<(PassRef, Arc<WgpuInterface>, Vec<ShaderStage>, String), String> {
    let reader = crate::host::loader(shaders.host(), source);
    let vertex_path = h4_explicit_path(&reader, INSTANCE_IMPOSTER_EXPLICIT, ExplicitStage::Vertex)?;
    let pixel_path = h4_explicit_path(&reader, INSTANCE_IMPOSTER_EXPLICIT, ExplicitStage::Pixel)?;
    let (stages, vertex, fragment, interface) =
        translated_pass(shaders, &vertex_path, &pixel_path, technique, (IMPOSTER_PASS, IMPOSTER_PASS), &[], &imposter_sampler_group, "halo4 instance imposter")?;
    let pass = PassRef { vertex, fragment: Some(fragment), layout: imposter_layout().id(), interface: Some(interface.clone()), state: h4_imposter_state() };
    Ok((pass, interface, stages, vertex_path))
}

/// The level's imposters, made per view.
#[derive(Debug, Clone, Default)]
pub struct H4Imposters {
    pub selection: ImposterSelection,
}

impl H4Imposters {
    /// `view`'s imposter stage at the decorators' slot (stage 5) for a view
    /// whose portal walk reached `clusters` (`None`: every cluster), none
    /// when no imposter shows. An imposter whose instance sits in a cluster
    /// the walk did not reach is left out ([`ImposterSelection::drawn_in`]),
    /// as its instance is: the game reaches both only through a visible
    /// cluster's instance-group query (module doc).
    pub fn stages_in(&self, view: &View, clusters: Option<&[(u8, u16)]>) -> Vec<(H4Slot, StageDesc)> {
        let visible: Vec<(u32, f32)> = self.selection.drawn_in(view, clusters).into_iter().map(|(scene, alpha, _)| (scene, alpha)).collect();
        if visible.is_empty() {
            return Vec::new();
        }
        vec![(H4Slot::Decorators, h4_imposter_stage(view, visible))]
    }
}

/// What [`h4_imposters_layer`] added.
#[derive(Debug, Clone, Default)]
pub struct H4ImpostersBuilt {
    pub placed: ImpostersPlaced,
    pub notes: Vec<String>,
}

type MadePass = Result<(PassRef, Arc<WgpuInterface>, Arc<[ShaderStage]>), String>;

/// Every Halo 4 BSP's imposters into `scene` (module doc): one material per
/// BSP, technique and brightness, individual bounds and visibility, and
/// shared BSP vertex and index buffers for the planner's visible runs.
pub fn h4_imposters_layer(scene: &mut Scene, found: &LevelInstanceImposters, source: &TagSource, shaders: &mut H4Shaders) -> (H4Imposters, H4ImpostersBuilt) {
    let mut built = H4ImpostersBuilt::default();
    if let Err(why) = try_imposter_layout() {
        built.notes.push(format!("imposters left out: {why}"));
        return (H4Imposters::default(), built);
    }
    let mut passes: HashMap<&'static str, MadePass> = HashMap::new();
    let mut materials: HashMap<(u8, bool, u32), MaterialId> = HashMap::new();
    let atlas_of: HashMap<u8, (Option<String>, [f32; 2])> = found.bsps.iter().map(|b| (b.bsp, (b.atlas.as_ref().map(|a| a.path.clone()), b.atlas_tile_scale))).collect();
    let mut material_for = |scene: &mut Scene, bsp: u8, imposter: &InstanceImposter| -> Result<MaterialId, String> {
        let card = imposter.kind == InstanceImposterKind::Card;
        let brightness = imposter.brightness + 1.0;
        let key = (bsp, card, brightness.to_bits());
        if let Some(&known) = materials.get(&key) {
            return Ok(known);
        }
        let technique = if card { "albedo" } else { "_default" };
        let made = passes
            .entry(technique)
            .or_insert_with(|| h4_imposter_pass(shaders, source, technique).map(|(pass, interface, stages, _)| (pass, interface, Arc::from(stages))));
        let (pass, interface, stages) = made.as_ref().map_err(Clone::clone)?;
        let (atlas_path, atlas_scale) = atlas_of.get(&bsp).cloned().unwrap_or((None, [0.0; 2]));
        if card && atlas_path.is_none() {
            return Err("a card in a BSP whose imposter tag names no atlas".to_owned());
        }
        let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };
        let atlas = atlas_path.filter(|_| card).map(|path| BitmapSource { source: source.clone(), path, image: 0, kind: InterfaceTextureKind::D2 }.texture(sampler));
        let id = MaterialId(scene.materials.len() as u32);
        scene.materials.push(MaterialEntry {
            passes: Arc::new(H4ImposterMaterial { pass: pass.clone(), interface: Arc::clone(interface), stages: Arc::clone(stages), atlas, atlas_scale, brightness }),
        });
        materials.insert(key, id);
        Ok(id)
    };
    let (selection, placed) = place_imposters(scene, found, &mut material_for);
    built.placed = placed;
    built.notes.extend(found.warnings.iter().map(|w| format!("imposters: {w}")));
    (H4Imposters { selection }, built)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The state writes both targets in mode 9; the stage draws into the
    /// albedo and normal at the decorators' slot, stamping bit 7 (what stage
    /// 12's mode 25 composites), where the decorators' whole reference 0xAF
    /// also does (the control: mode 25 fails on a pixel without bit 7).
    #[test]
    fn h4_imposters_stamp_the_composite_bit() {
        let state = h4_imposter_state();
        assert_eq!(state.stencil, h4_stencil_mode(9));
        let stamped = IMPOSTER_STENCIL_REFERENCE & state.stencil.state().write_mask;
        let composite = h4_stencil_mode(25).state();
        assert_eq!(stamped & composite.read_mask, 0x80);
        assert_eq!(0x20 & composite.read_mask, 0, "a pixel with bit 5 alone is not composited");
        let stage = h4_imposter_stage(&View::default(), vec![(1, 1.0)]);
        assert_eq!(stage.targets.color, vec![ALBEDO_TARGET, NORMAL_TARGET]);
        assert_eq!((imposter_sampler_group("k_ps_texture_imposter_atlas"), imposter_sampler_group("k_ps_texture_vmf_diffuse")), (0, 1));
    }

    /// A view whose walk misses an imposter's instance cluster frames no
    /// imposter stage for it (`AddInstanceGroupsToVisibilityViaFrusta` runs
    /// per visible cluster); the controls: the cluster reached, and every
    /// cluster (`None`, the old rule), each frame it.
    #[test]
    fn h4_imposters_follow_the_walks_clusters() {
        use crate::structures::structure_instance_imposters_reach::ImposterEntry;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_tags::math::RealPoint3d;
        use blam_tags::math::real_math::BoundingSphere;
        let imposter = InstanceImposter { transition_distance: 100.0, world_center: [0.0; 3], world_radius: 1.0, ..InstanceImposter::default() };
        let entry = ImposterEntry { scene: 7, bsp: 0, imposter, sphere: BoundingSphere { center: [0.0; 3], radius: 1.0 }, instance: None, cluster: Some((0, 3)) };
        let imposters = H4Imposters { selection: ImposterSelection { entries: vec![entry], ..ImposterSelection::default() } };
        let view = FlyingCamera { position: RealPoint3d { x: 200.0, y: 0.0, z: 0.0 }, yaw: std::f32::consts::PI, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        let framed = |clusters: Option<&[(u8, u16)]>| -> Vec<u32> {
            imposters.stages_in(&view, clusters).iter().flat_map(|(_, stage)| stage.view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.iter().map(|&(i, _)| i).collect::<Vec<_>>()).unwrap_or_default()).collect()
        };
        assert!(framed(Some(&[(0, 1), (1, 3)])).is_empty(), "the walk misses (0, 3)");
        assert_eq!(framed(Some(&[(0, 3)])), [7], "control: the cluster reached");
        assert_eq!(framed(None), [7], "control: every cluster");
    }

    #[test]
    fn h4_imposter_runs_keep_visible_indices_in_submission_order() {
        use blam_sim::structures::structure_instance_imposters_reach::{BspInstanceImposters, ImposterBuild, ImposterVertex};
        use crate::render::render::{FRAME_PART_OFF, FramePlan, frame_caches_off, plan_frame};
        use crate::render::render_stages::{FrameDesc, TargetDesc, TargetFormats};

        let card = |index: u16| InstanceImposter {
            kind: InstanceImposterKind::Card,
            instance: index,
            vertices: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|[x, y]| ImposterVertex {
                position: [x, y, f32::from(index)],
                color: u32::from(index),
            }).to_vec(),
            triangles: vec![[2, 0, 1]],
            ..InstanceImposter::default()
        };
        let bsp = |bsp, imposters| BspInstanceImposters {
            bsp,
            build: ImposterBuild { imposters, ..ImposterBuild::default() },
            ..BspInstanceImposters::default()
        };
        let found = LevelInstanceImposters {
            bsps: vec![bsp(0, (0..6).map(card).collect()), bsp(1, (6..8).map(card).collect())],
            ..LevelInstanceImposters::default()
        };
        let mut scene = Scene::default();
        let interface = Arc::new(WgpuInterface::default());
        let pass = PassRef {
            vertex: ShaderId(1),
            fragment: Some(ShaderId(2)),
            layout: imposter_layout().id(),
            interface: Some(interface.clone()),
            state: h4_imposter_state(),
        };
        for brightness in [1.0, 2.0] {
            scene.materials.push(MaterialEntry {
                passes: Arc::new(H4ImposterMaterial {
                    pass: pass.clone(), interface: interface.clone(), stages: Arc::default(),
                    atlas: None, atlas_scale: [0.0; 2], brightness,
                }),
            });
        }
        // Same pipeline, different brightness on card 3. Keep the same
        // material on BSP 1 to exercise the independent vertex-buffer boundary.
        place_imposters(&mut scene, &found, &mut |_, _, imposter| Ok(MaterialId(u32::from(imposter.instance == 3))));
        let view = View::default();
        let frame = FrameDesc {
            targets: vec![TargetDesc::default(); 2],
            stages: vec![h4_imposter_stage(&view, vec![(7, 1.0), (5, 1.0), (4, 1.0), (3, 1.0), (2, 0.5), (0, 1.0)])],
            ..FrameDesc::default()
        };
        let plan = |frame: &FrameDesc| plan_frame(frame, &scene, &VisibleSet::default(), &view, &TargetFormats::scene(frame));
        let control = FRAME_PART_OFF.with(|off| {
            let previous = off.replace(Some("campaign_cards"));
            let control = plan(&frame);
            off.set(previous);
            control
        });
        let batches = |plan: &FramePlan| plan.stages[0].batches.iter().map(|batch| batch.instance).collect::<Vec<_>>();
        assert_eq!(batches(&control), [0, 2, 4, 5, 7, 3]);
        assert!(control.frame_indices.is_empty());
        let optimized = plan(&frame);
        if frame_caches_off("campaign_cards") {
            assert_eq!(batches(&optimized), batches(&control));
            return;
        }
        assert_eq!(batches(&optimized), [0, 7, 3]);
        let triangles = |plan: &FramePlan| {
            plan.stages[0].batches.iter().flat_map(|batch| {
                let mesh = &scene.meshes[batch.mesh.0 as usize].desc;
                let part = &mesh.parts[batch.part as usize];
                let indices = match &batch.frame_indices {
                    Some(run) => &plan.frame_indices[run.start as usize..run.end as usize],
                    None => &mesh.indices[part.index_start as usize..(part.index_start + part.index_count) as usize],
                };
                indices.iter().map(move |&index| (mesh.vertices.as_ptr(), index, batch.material))
            }).collect::<Vec<_>>()
        };
        assert_eq!(triangles(&optimized), triangles(&control));

        let mut faded = frame;
        faded.stages[0].kind = StageKind::H4InstanceStipple {
            bytes: Arc::new([(0, 112), (2, 127), (4, 128), (5, 0), (7, 0)].into()),
            inverted: true,
        };
        let combined = plan(&faded);
        assert_eq!(batches(&combined), [0, 4, 5, 7, 3]);
        assert_eq!(triangles(&combined), triangles(&control), "reference changes preserve triangle order");
        let references: Vec<_> = combined.stages[0].batches.iter()
            .map(|batch| (faded.stages[0].h4_stipple_reference(batch.instance, None), batch.key.state.stencil))
            .collect();
        let inverted = h4_stencil_mode(20);
        assert_eq!(references, [
            (Some(0xA7), inverted), (Some(0xA8), inverted), (Some(0xA0), inverted),
            (Some(0xA0), inverted), (None, h4_stencil_mode(9)),
        ]);
    }

}
