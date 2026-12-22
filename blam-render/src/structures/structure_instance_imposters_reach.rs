//! Reach's instance imposters on the wgpu renderer (package W8): the BSP
//! connect's build (`blam_sim::structures::structure_instance_imposters_reach`,
//! `s_instance_imposter_builder::build` X `0x833BFAE8`) drawn as
//! `c_imposter_renderer::render_instances` (X `0x8278B7E8`) draws it, in the
//! single-pass lighting stage (stage 4: decorators, then imposters, M
//! `0x1408137D0` order), past each instance's transition distance.
//!
//! # The draw
//!
//! Explicit 117 (`explicit\render_instance_imposter`) on vertex type 26:
//! entry `default` (the polygon: `rgb · 2^(a · 63.75 − 31.75) · wetness.y`,
//! the normal from the position's derivatives) for every imposter but the
//! cards, entry `albedo` (the card: the atlas at `k_ps_texture_imposter_atlas`
//! through `k_vs_atlas_tile_texcoord_scalar`, clipped at alpha 0.95) for
//! the cards. Sapien `0x140B688E0` selects those two entries, and its
//! `0x140B686D0` submits the card atlas as image 0 at slot 2, with
//! `256 / (tile resolution · tile count)` per axis.
//! Both entries scale by `k_ps_wetness_coefficients.y`, which is
//! where the exposure comes in: `setup_wetness_constants_special_objects`
//! (X `0x8275BB78`, M `0x140814A20`) writes `(wet, wet · 1.3 ·
//! g_current_exposure.x, 1, 1)`, `g_current_exposure` being `g_exposure`
//! (`restore_render_target_globals_with_exposure` X `0x82666F08`); dry, wet
//! is 1 ([`imposter_wetness`]). `render_single_pass_lighting` (X
//! `0x8272D250`) sets it with object type 0 right before
//! `c_imposter_renderer::render` (type 1 is the decorators', set before
//! them); the type only picks the wet coefficient, so dry both are 1. The
//! kit's compiled pixel shaders (`rasterizer\shaders\render_instance_imposter`,
//! both entries) are `o0.rgb = colour · cb0[5].y` and nothing else: no
//! `g_exposure`, no fog, no lighting of their own; the colour is the tool's
//! bake. Z test and write, colour writes to shared sRGB surface 16 and
//! normal 17 (`set_color_write_enable(0 | 1, 15)`), stencil mode 9 set
//! (stamps 0xA0) then mode 20 per imposter (the cross-fade, below), back
//! faces culled: `render_instances` sets no cull mode, but its caller
//! `c_imposter_renderer::render` (X `0x8278D1B0`, M `0x1408137D0`) sets
//! cull mode 2 right before it, the mode the object imposters drawn after
//! it keep ([`crate::render::render_objects_reach::imposters`]); strips keep
//! their windings.
//!
//! # The vertex
//!
//! The game feeds `(UHenDN3 position, ARGB dword)` (`build_group_buffers` X
//! `0x833BDF90`) under the group's compression. Here the position is the
//! build's world position as four floats (w 1) with the compression the
//! identity (`Position_Compression_Scale` 1, `_Offset` 0), and the dword in
//! its memory order (little-endian: B, G, R, A of the ARGB reading), as the
//! MCC builds copy it (`*(u32*)(vertex + 12) = color`: Reach M
//! `0x14028A6A0`, Halo 4 M `0x14039D2E0`) and `COLOR0` reads it as
//! `R8G8B8A8_UNORM`: `.x` the dword's low byte, `.z` its bits 16–23, `.w`
//! the exponent (or the card's HDR scale). The cards settle the order: in
//! every kit (Reach, Halo 4, H2AMP) a card's vertices hold small tile
//! indices in bits 16–23 (0x00, 0x01, 0x10, 0x11, 0x20…: `.z` in the
//! shader, 16 to a row) and its texcoord in the low byte and bits 8–15
//! (`.xy`), together a compact patch of the atlas. Read as D3DCOLOR (`.z`
//! the low byte) the tile jumped across each card, drawing foliage as
//! striped slats, and the polygons' red and blue crossed (blue rocks). Strips become triangle lists with their windings
//! (`strip_to_list`).
//!
//! # Which imposters a view draws
//!
//! The imposters are scene instances tagged [`IMPOSTER_TAGS`] (a rig bit,
//! so the frame's cull leaves them out); `ReachImposters::stages` gives
//! the stage its own visible set per view: each imposter whose fade
//! ([`imposter_alpha`]: 1 − its instance's fade, 1 past its group's
//! distance) is above 0 and whose sphere meets the view's frustum.
//!
//! An imposter whose instance group no cluster lists (`cluster count` 0,
//! in no `cluster to instance group spheres` list) is not placed at all
//! ([`place_imposters`], every game's): the game reaches groups only through a
//! visible cluster's MOPP over that cluster's list
//! (`s_visibility_structure_collector::collect_cluster_instanced_geometry_from_projections`
//! X `0x82EE90D0`, the list at sbsp `+572`, the MOPP index the cluster's
//! `instance imposter cluster mopp index`), and `add_instance_impostor` (X
//! `0x82EEAB40`) and `add_instance_impostor_group` (X `0x82EEA468`) are
//! called only from that collection (`add_single_structure_instance` X
//! `0x82EEA678`, `collect_fully_visible_group` X `0x82EEBB10`,
//! `collect_partially_visible_group` X `0x82EE9D18`); MCC's walk is the
//! same (haloreach.dll `sub_18022638C` → `sub_18022684C` / `sub_1802269F0`).
//! Such a group is never drawn, neither its instances nor its imposters. In
//! the kit `cluster count` equals the number of clusters listing the group
//! in every Reach sbsp. m10_030's groups 415, 416 and 419 (boulders, a stump
//! and `tree_vasewillow_a` #217 at y ≈ 12, z ≈ 0; five boulders at (165–171,
//! 27–30, 3–8)) lie outside every m10_030 cluster: their imposters hung in
//! the air over the chasm and dissolved on approach.
//!
//! Halo 4 and H2AMP reach groups the same way:
//! `c_visibility_collection::AddInstanceGroupsToVisibilityViaFrusta`
//! (midnight_tag_debug X `0x82AA1450`, halo4_tag_test M `0x14077D4F0`,
//! halo2a_tag_test A `0x140774680`) walks the view's visible clusters,
//! queries each one's `cluster to instance group mopps` (the cluster's
//! `instance imposter cluster mopp index`, cluster `+0x42`) with the
//! projection's frustum and hands each group hit to
//! `visibility_add_structure_instance_impostor_group_to_global_list` (X
//! `0x8385CB40`, M `0x14077EC90`, A `0x140775E20`) or its members to the
//! instance list; that function is the group list's only writer. The
//! cluster's MOPP is built over that cluster's groups alone
//! (`c_instance_group_builder::build_instance_group_mopps_and_save_to_tag`
//! X `0x8307DB68`: `c_cluster_instance_groups_shape` per cluster, its
//! groups written to the cluster's `instance group indices`), and a group's
//! `cluster count` is the bit count of its members' cluster set (the same
//! function's assert), so a group of `cluster count` 0 is in no cluster's
//! MOPP and is never drawn. No stored group in the Halo 4 or H2AMP kit has
//! `cluster count` 0; the rebuilt groups of a prefab BSP
//! (`structure_instance_groups_halo4`) can, when a merged prefab instance
//! lies in no cluster's buckets.
//!
//! # The cross-fade
//!
//! Every imposter draws through `rasterizer_stipple_set_fade_byte(byte, 160,
//! inverted)` (mode 20), `byte` its instance's own visibility byte
//! (`add_instance_impostor` X `0x82EEAB40`, from
//! `add_single_structure_instance`'s alpha when below 1), while the
//! instance draws mode 16 at that byte ([`crate::rasterizer::rasterizer_stipple_reach`]): inside the
//! band the two take complementary pixels of the stipple pattern, never
//! both. Here an imposter takes its instance's fade from the instance's own
//! scene rule ([`ImposterSelection::link_instances`]), so both sides read
//! one alpha; the stage splits by level (`ReachImposters::stages`).
//!
//! Reach uses the mesh collector's group and instance hits in the player
//! view. Without that walk the editor falls back to cluster and sphere tests.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_instance_groups_halo4::InstanceGroup;
use blam_sim::structures::structure_instance_imposters_reach::{
    ImposterRules, ImposterVertex, InstanceImposter, InstanceImposterKind, LevelInstanceImposters, POLICY_NEVER_OR_RAINBOW, imposter_alpha,
};

use crate::render::views::render_player_view_reach::{ALBEDO_TARGET, NORMAL_TARGET};
use crate::render::views::render_player_view_reach::ReachSlot;
use crate::render::views::render_player_view_reach::reach_stencil_mode;
use crate::rasterizer::rasterizer_shader_definitions_reach::ReachExplicit;
use crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders;
use blam_sim::render::render_exposure::stops_exposure;
use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::DepthConvention;
use crate::render::views::render_player_view::BitmapSource;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::patch_stage;
use crate::render_methods::render_method_submit::write_member;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render::render_structure::InstanceOrigin;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use blam_tags::math::real_math::Aabb;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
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
use blam_shade::hlsl::emit::Stage;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, WgpuInterface};
use blam_tags::tag_file_backends::TagSource;

#[cfg(test)]
mod lighting_tests;

/// The imposter stage's entry.
pub const IMPOSTER: EntryName = EntryName("reach_instance_imposter");

/// What the imposter stage selects: a bit no other stage names.
pub const IMPOSTER_SELECT: DrawableTags = DrawableTags::IMPOSTER;

/// An imposter's tags: [`IMPOSTER_SELECT`] and a rig bit, so the frame's
/// cull (`scene::cull`) and picking leave imposters to their own stage's
/// visible set. The shadow boxes' stages draw only their own visible sets.
pub const IMPOSTER_TAGS: DrawableTags = IMPOSTER_SELECT.union(DrawableTags::SHADOW_VOLUME);

/// The bits imposters pass `set_fade_byte` (160): bits 7 and 5, as
/// decorators; with level 0 (an instance faded out) also the reference of
/// an imposter drawn everywhere.
pub const IMPOSTER_STENCIL_REFERENCE: u32 = crate::rasterizer::rasterizer_stipple_reach::SINGLE_PASS_BITS;

/// Bytes of one vertex: four floats of position, four colour bytes.
pub const IMPOSTER_STRIDE: u32 = 20;

/// The vertex's attributes by DX11 semantic (`s_imposter_vertex`: `float4
/// position : POSITION`, `float4 color : COLOR0`), as fed.
const IMPOSTER_ATTRIBUTES: [(&str, VertexFormat, u32); 2] = [("POSITION0", VertexFormat::Float32x4, 0), ("COLOR0", VertexFormat::Unorm8x4, 16)];

/// The imposter vertex, or the semantics the translator's attribute table
/// does not place.
pub fn try_imposter_layout() -> Result<VertexLayout, String> {
    let missing: Vec<&str> = IMPOSTER_ATTRIBUTES.iter().filter(|(semantic, _, _)| blam_shade::hlsl::wgpu_layout::attribute_location(semantic).is_none()).map(|(semantic, _, _)| *semantic).collect();
    if missing.is_empty() {
        Ok(imposter_layout())
    } else {
        Err(format!("the imposter vertex's {} not in the translator's attribute table", missing.join(", ")))
    }
}

/// The imposter vertex (module doc).
pub fn imposter_layout() -> VertexLayout {
    VertexLayout {
        stride: IMPOSTER_STRIDE,
        attributes: IMPOSTER_ATTRIBUTES
            .iter()
            .filter_map(|&(semantic, format, offset)| blam_shade::hlsl::wgpu_layout::attribute_location(semantic).map(|location| VertexAttribute { location, format, offset }))
            .collect(),
    }
}

/// The colour dword as the vertex buffer holds it (module doc): its
/// little-endian bytes, which `Unorm8x4` reads as `R8G8B8A8_UNORM` does.
pub fn argb_bytes(color: u32) -> [u8; 4] {
    color.to_le_bytes()
}

/// `vertices` in the imposter layout.
pub fn imposter_vertices(vertices: &[ImposterVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * IMPOSTER_STRIDE as usize);
    for v in vertices {
        for x in [v.position[0], v.position[1], v.position[2], 1.0] {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        bytes.extend_from_slice(&argb_bytes(v.color));
    }
    bytes
}

/// The polygon's colour as the vertex stage makes it: `rgb · 2^(a · 63.75 −
/// 31.75)` (the gate's reading of a dword).
#[cfg(test)]
pub fn polygon_colour(color: u32) -> [f32; 3] {
    let [r, g, b, a] = argb_bytes(color).map(|x| f32::from(x) / 255.0);
    let scale = (a * 63.75 - 31.75).exp2();
    [r * scale, g * scale, b * scale]
}

/// `k_ps_wetness_coefficients` as `setup_wetness_constants_special_objects`
/// writes it for a dry view (M `0x140814A20`): `(1, 1.3 · exposure, 1, 1)`,
/// `exposure` the view's `g_exposure.r`.
pub fn imposter_wetness(exposure: f32) -> [f32; 4] {
    [1.0, 1.3 * exposure, 1.0, 1.0]
}

/// The state imposters draw in (module doc): back faces culled (cull mode
/// 2, set by `c_imposter_renderer::render` before `render_instances`).
pub fn imposter_state() -> PassState {
    PassState {
        depth_write: true,
        cull: CullKey::BACK,
        stencil: reach_stencil_mode(crate::rasterizer::rasterizer_stipple_reach::MODE_FADE_INVERTED),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, wgpu::ColorWrites::ALL.bits() as u8, 0, 0],
        ..PassState::default()
    }
}

/// The imposter stage from `view` over `visible` (scene instance, fade):
/// onto shared surface 16 and the normal with the depth, at the reference
/// of an instance faded out (level 0: drawn everywhere).
pub fn imposter_stage(view: &View, visible: Vec<(u32, f32)>) -> StageDesc {
    imposter_stage_at(view, visible, IMPOSTER_STENCIL_REFERENCE)
}

/// `imposter_stage` at `reference` (`fade_value(instance byte, 160)`).
pub fn imposter_stage_at(view: &View, visible: Vec<(u32, f32)>, reference: u32) -> StageDesc {
    StageDesc {
        name: "instance imposters",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: IMPOSTER_SELECT, pass: PassFilter::All },
        entry: IMPOSTER,
        stencil_reference: reference,
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: visible, objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

/// One placed imposter as the per-view selection reads it.
#[derive(Debug, Clone)]
pub struct ImposterEntry {
    /// Its scene instance.
    pub scene: u32,
    pub bsp: u8,
    /// The build's record without its geometry.
    pub imposter: InstanceImposter,
    /// Its mesh's sphere.
    pub sphere: BoundingSphere,
    /// Its instance's scene fade and sphere, as the frame's cull reads
    /// them ([`ImposterSelection::link_instances`]); `None` takes the
    /// build's (`imposter_alpha`).
    pub instance: Option<(FadeRange, BoundingSphere)>,
    /// Its instance's cluster (BSP, cluster), from the same link: the game
    /// reaches an imposter through its visible clusters' queries, so a view
    /// whose walk does not reach that cluster draws neither the instance
    /// nor its imposter ([`ImposterSelection::drawn_in`]).
    pub cluster: Option<(u8, u16)>,
}

/// Every placed imposter and its BSP's groups: which a view draws.
#[derive(Debug, Clone, Default)]
pub struct ImposterSelection {
    pub entries: Vec<ImposterEntry>,
    /// Per BSP, the build's groups (their distances taken again).
    pub groups: Vec<(u8, Vec<InstanceGroup>)>,
    /// The throttle's instance modifier as MCC applies it
    /// ([`mcc_instance_lod_modifier`]); `None` scales by 1. The instances'
    /// distances scale per view by it over the collection's LOD
    /// (`instance_lod_scale`); so do Reach's groups.
    pub lod: Option<f32>,
    /// Halo 4's group rule: the group's distance scales by the modifier
    /// alone, without the collection's LOD
    /// (`c_visibility_collection__AddInstanceGroupsToVisibilityViaFrusta`,
    /// MCC tag_test `0x14077D4F0`: `|eye − centre| > IO fade modifier ·
    /// maximum imposter distance + minimum centrifugal distance`, outside a
    /// cinematic). Reach's (`sub_18022684C` M) takes the collector's `s`.
    pub group_unscaled_by_view: bool,
}

impl ImposterSelection {
    /// Private loading targets: one representative per BSP/material also
    /// uploads the shared geometry of the cards outside the current frustum.
    pub(crate) fn warm_materials(&self, scene: &Scene) -> Vec<(u32, f32)> {
        let mut seen = std::collections::HashSet::new();
        self.entries.iter().filter_map(|e| {
            let instance = scene.instances.get(e.scene as usize)?;
            let part = scene.meshes.get(instance.mesh.0 as usize)?.desc.parts.first()?;
            seen.insert((e.bsp, part.material.0)).then_some((e.scene, 1.0))
        }).collect()
    }

    /// The imposters `view` draws, with their fades: fade above 0, sphere
    /// not outside the frustum.
    pub fn visible(&self, view: &View) -> Vec<(u32, f32)> {
        self.drawn(view).into_iter().map(|(scene, alpha, _)| (scene, alpha)).collect()
    }

    /// [`Self::visible`] with each imposter's instance byte (the fade
    /// byte `set_fade_byte` takes): the linked instance's own alpha from
    /// `view` (0 where the group draws whole), else `1 − ` the imposter's.
    pub fn drawn(&self, view: &View) -> Vec<(u32, f32, u8)> {
        self.drawn_in(view, None)
    }

    /// [`Self::drawn`] for a view whose portal walk reached `clusters`
    /// (`None`: every cluster): an imposter whose instance sits in a cluster
    /// the walk did not reach is left out, as its instance is (the game finds
    /// imposters through the visible clusters' queries).
    pub fn drawn_in(&self, view: &View, clusters: Option<&[(u8, u16)]>) -> Vec<(u32, f32, u8)> {
        self.drawn_collected(view, clusters, None)
    }

    fn drawn_collected(&self, view: &View, clusters: Option<&[(u8, u16)]>, collected: Option<&crate::render::render_visibility_reach::CollectedImposters>) -> Vec<(u32, f32, u8)> {
        let frustum = view.frustum();
        let scale = self.lod.map_or(1.0, |lod| blam_sim::visibility::visibility_collection::instance_lod_scale(view, lod));
        let group_scale = if self.group_unscaled_by_view { self.lod.unwrap_or(1.0) } else { scale };
        self.entries
            .iter()
            .filter_map(|e| {
                let hit = collected.and_then(|set| set.reached(e.bsp, e.imposter.group, e.imposter.instance));
                use crate::render::render_visibility_reach::ImposterHit;
                let whole = match hit {
                    Some(ImposterHit::Culled) => return None,
                    Some(ImposterHit::Group) => true,
                    Some(ImposterHit::Member) => false,
                    None => {
                        if !imposter_reached(clusters, e.cluster) || sphere_test(&frustum, &e.sphere) == SphereTest::Outside { return None; }
                        let group = self.groups.iter().find(|(b, _)| *b == e.bsp).and_then(|(_, g)| g.get(usize::from(e.imposter.group)));
                        group.is_some_and(|g| blam_sim::structures::structure_instance_imposters_reach::group_draws_as_imposter(g, view.position, group_scale))
                    }
                };
                let alpha = match &e.instance {
                    _ if whole => 1.0,
                    Some((fade, _)) if hit.is_some() => 1.0 - fade.alpha(view, &BoundingSphere { center: e.imposter.world_center, radius: e.imposter.world_radius }),
                    Some((fade, sphere)) => 1.0 - fade.alpha(view, sphere),
                    None => imposter_alpha(&e.imposter, None, view.position, scale),
                };
                let byte = crate::rasterizer::rasterizer_stipple_reach::fade_byte(1.0 - alpha);
                (alpha > 0.0 && byte < 255).then_some((e.scene, alpha, byte))
            })
            .collect()
    }

    /// Each imposter given its sbsp instance's scene fade and sphere:
    /// `origins` the scene's instance origins (the imposters' own
    /// instances, placed after them, have none).
    pub fn link_instances(&mut self, scene: &Scene, origins: &[InstanceOrigin]) -> usize {
        let at = placed_instances(origins);
        let mut linked = 0;
        for entry in &mut self.entries {
            let index = at.get(&(entry.bsp, entry.imposter.instance)).copied();
            let found = index.and_then(|i| {
                let sphere = crate::render::render_visibility::instance_sphere(scene, i)?;
                Some((scene.instances.get(i as usize)?.fade, sphere))
            });
            linked += usize::from(found.is_some());
            entry.instance = found;
            entry.cluster = index.and_then(|i| scene.instances.get(i as usize)?.cluster);
        }
        linked
    }

    /// Each imposter given its sbsp instance's cluster alone, its fade left
    /// the build's (Halo 4 and H2AMP): [`Self::drawn_in`] then leaves out
    /// the imposters of instances in clusters the walk did not reach, as
    /// [`Self::link_instances`] does for Reach. Returns how many found a
    /// cluster.
    pub fn link_clusters(&mut self, scene: &Scene, origins: &[InstanceOrigin]) -> usize {
        let at = placed_instances(origins);
        let mut linked = 0;
        for entry in &mut self.entries {
            entry.cluster = at.get(&(entry.bsp, entry.imposter.instance)).and_then(|&i| scene.instances.get(i as usize)?.cluster);
            linked += usize::from(entry.cluster.is_some());
        }
        linked
    }
}

/// Each placed sbsp instance's scene index by (BSP, instance), from the
/// scene's instance `origins`.
fn placed_instances(origins: &[InstanceOrigin]) -> HashMap<(u8, u16), u32> {
    origins
        .iter()
        .enumerate()
        .filter_map(|(i, origin)| match *origin {
            InstanceOrigin::Instance { bsp, index } => Some(((bsp, index), i as u32)),
            _ => None,
        })
        .collect()
}

/// An imposter's material in its BSP: made or found by the game's layer.
pub type MaterialFor<'a> = dyn FnMut(&mut Scene, u8, &InstanceImposter) -> Result<MaterialId, String> + 'a;

/// What [`place_imposters`] added.
#[derive(Debug, Clone, Default)]
pub struct ImpostersPlaced {
    pub imposters: usize,
    pub polygons: usize,
    pub cards: usize,
    pub rainbow_boxes: usize,
    pub bytes: u64,
    /// Imposters left out because no cluster reaches their group
    /// (`cluster count` 0; module doc).
    pub unreached: usize,
    /// Imposters left without a material, and why.
    pub notes: Vec<String>,
}

/// Every built imposter of `found` into `scene`: a mesh and instance each
/// (tagged [`IMPOSTER_TAGS`], no cluster: the stage's own visible set
/// places them), its material from `material_for` (`None`: left out).
/// An imposter whose group no cluster lists is left out, Reach's, Halo 4's
/// and H2AMP's alike (module doc).
pub fn place_imposters(
    scene: &mut Scene,
    found: &LevelInstanceImposters,
    material_for: &mut MaterialFor<'_>,
) -> (ImposterSelection, ImpostersPlaced) {
    let mut selection = ImposterSelection::default();
    let mut placed = ImpostersPlaced::default();
    let layout = imposter_layout();
    let mut failed: HashMap<String, usize> = HashMap::new();
    for bsp in &found.bsps {
        selection.groups.push((bsp.bsp, bsp.build.groups.clone()));
        // Keep each card's bounds, material, ordering and instance fade.
        // The immutable buffers can be uploaded once for the entire BSP.
        let mut packed_vertices = Vec::new();
        let mut packed_indices = Vec::new();
        let mut packed_meshes = Vec::new();
        for imposter in &bsp.build.imposters {
            if !group_reached_by_a_cluster(&bsp.build.groups, imposter.group) {
                placed.unreached += 1;
                continue;
            }
            let material = match material_for(scene, bsp.bsp, imposter) {
                Ok(m) => m,
                Err(why) => {
                    *failed.entry(why).or_default() += 1;
                    continue;
                }
            };
            let vertices = imposter_vertices(&imposter.vertices);
            let base = (packed_vertices.len() / IMPOSTER_STRIDE as usize) as u32;
            let index_start = packed_indices.len() as u32;
            packed_vertices.extend_from_slice(&vertices);
            packed_indices.extend(imposter.triangles.iter().flatten().map(|&i| base + i));
            let index_count = packed_indices.len() as u32 - index_start;
            let bounds = Aabb::from_points(imposter.vertices.iter().map(|v| v.position));
            placed.bytes += vertices.len() as u64;
            packed_meshes.push(scene.meshes.len());
            scene.meshes.push(MeshEntry {
                desc: MeshDesc {
                    layout: layout.clone(),
                    vertices: Arc::default(),
                    parts: vec![MeshPart { index_start, index_count, material, kind: PartKind::Opaque, sort: None }],
                    indices: Arc::default(),
                    streams: Vec::new(),
                    bounds,
                },
            });
            let scene_index = scene.instances.len() as u32;
            scene.instances.push(Instance {
                mesh: MeshId(scene.meshes.len() as u32 - 1),
                transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: IMPOSTER_TAGS,
                pick: PickId::NONE,
            });
            match imposter.kind {
                InstanceImposterKind::Polygon => placed.polygons += 1,
                InstanceImposterKind::Card => placed.cards += 1,
                InstanceImposterKind::RainbowBox => placed.rainbow_boxes += 1,
            }
            placed.imposters += 1;
            selection.entries.push(ImposterEntry {
                scene: scene_index,
                bsp: bsp.bsp,
                imposter: InstanceImposter { vertices: Vec::new(), triangles: Vec::new(), ..imposter.clone() },
                sphere: bounds.sphere(),
                instance: None,
                cluster: None,
            });
        }
        let vertices: Arc<[u8]> = packed_vertices.into();
        let indices: Arc<[u32]> = packed_indices.into();
        for mesh in packed_meshes {
            scene.meshes[mesh].desc.vertices = vertices.clone();
            scene.meshes[mesh].desc.indices = indices.clone();
        }
    }
    let mut failed: Vec<_> = failed.into_iter().collect();
    failed.sort();
    placed.notes.extend(failed.into_iter().map(|(why, n)| format!("{n} imposters left out: {why}")));
    if placed.unreached > 0 {
        placed.notes.push(format!("{} imposters left out: their instance group is in no cluster's list", placed.unreached));
    }
    (selection, placed)
}

/// Whether some cluster lists instance group `group` of `groups` (its
/// `cluster count` above 0): the game reaches a group only through a
/// visible cluster's list (module doc). A group index past `groups` is
/// taken as reached (nothing known against it).
pub fn group_reached_by_a_cluster(groups: &[InstanceGroup], group: u16) -> bool {
    groups.get(usize::from(group)).is_none_or(|g| g.cluster_count > 0)
}

/// Whether the walk that reached `clusters` (`None`: every cluster) reaches
/// an imposter whose instance sits in `cluster`. The game finds imposters
/// only through the visible clusters' instance-group queries (MCC
/// haloreach.dll `sub_18022638C` → `sub_18022684C` / `sub_1802269F0`): a
/// walk that reaches no cluster (the camera lost: m52's seam slab, where
/// MCC reach_tag_test's leaf test `0x14008B660` finds none too) draws no
/// imposter at all. An instance with no cluster of its own (its group is
/// reached through another cluster's query, which the preview's cluster
/// list does not carry) follows any walk that reached something.
pub fn imposter_reached(clusters: Option<&[(u8, u16)]>, cluster: Option<(u8, u16)>) -> bool {
    match (clusters, cluster) {
        (None, _) => true,
        (Some(reached), Some(cluster)) => reached.contains(&cluster),
        (Some(reached), None) => !reached.is_empty(),
    }
}

/// A placed instance's fade once the imposter build has run (the BSP
/// connect writes the build's distance and policy onto the sbsp instance):
///
/// - Reach: faded over the build's distance (the stored one for an instance
///   no group names) when above 0, as `scene_build` fades it; the
///   visibility fades every instance (5-reach-visibility-sapien §A4).
/// - Halo 4: only in a BSP with an `instance imposters` tag, and not for
///   policy 5 (`rainbow box`), which keeps its geometry; elsewhere whole
///   (`visibility_instance_fade_or_imposter_r4` M `0x14077E0F0`,
///   5-h4-visibility-sapien §A.4).
///
/// `lod` the throttle's instance modifier as MCC applies it
/// ([`mcc_instance_lod_modifier`]): the distance is scaled per view
/// ([`FadeRange::transition_lod`]).
pub fn imposter_instance_fade(rules: ImposterRules, has_tag: bool, built: Option<(f32, i8)>, stored: f32, lod: f32) -> FadeRange {
    let distance = built.map_or(stored, |(d, _)| d);
    let policy = built.map(|(_, p)| p);
    let faded = match rules {
        ImposterRules::Reach => distance > 0.0,
        ImposterRules::Halo4 => has_tag && policy != Some(POLICY_NEVER_OR_RAINBOW) && distance > 0.0,
    };
    if faded { FadeRange::transition_lod(distance, lod) } else { FadeRange::default() }
}

/// Reach's tags' `structure instance lod modifier` (entry 0 of the level's
/// throttle; 1 in most kit tags) when no tag is found.
pub const REACH_TAG_INSTANCE_LOD_MODIFIER: f32 = 1.0;

/// Halo 4's tags' `IO fade modifier` when no tag is found (1 in the
/// default throttles).
pub const HALO4_TAG_IO_FADE_MODIFIER: f32 = 1.0;

/// The instance LOD modifier MCC draws with, from the tag's:
/// - Reach: `structure instance lod modifier` (+36) times 0.5, 1 or 3 for
///   video setting 0, 1 or 2, kept in [0.1, 8] (`sub_18003AEF8` M, the
///   setting the decorators' scale reads, default 2: `sub_1800062C4`
///   writes `0x02020202`), so the tags' 1 is 3;
/// - Halo 4: `IO fade modifier` (+32) as the tag holds it, times the
///   debug global `0x14234CF54` (1.0, written nowhere)
///   (`visibility_instance_fade_or_imposter_r4`, MCC tag_test `0x14077E0F0`).
///   tag_test has the video-settings scale too (`sub_1400DE8B0`: ×3 at
///   setting 2 on +8, +12, +20, +24, +32), but `sub_1408883E0` calls it only
///   when a check that returns 0 in tag_test passes, so the throttle stays
///   as the tag holds it; tag_test is Halo 4's game reference.
#[allow(clippy::manual_clamp, reason = "max then min sends NaN to the lower bound; clamp would keep it NaN")]
pub fn mcc_instance_lod_modifier(rules: ImposterRules, tag: f32) -> f32 {
    match rules {
        ImposterRules::Reach => {
            let scale = match crate::decorators::decorators_reach::MCC_VIDEO_SETTING {
                0 => 0.5,
                2 => 3.0,
                _ => 1.0,
            };
            (scale * tag).max(0.1).min(8.0)
        }
        ImposterRules::Halo4 => tag,
    }
}

/// Every placed instance of `scene` (by `origins`) given its fade after the
/// build ([`imposter_instance_fade`]); how many changed.
pub fn apply_instance_fades(scene: &mut Scene, origins: &[InstanceOrigin], level: &Level, found: &LevelInstanceImposters, lod: f32) -> usize {
    let Some(rules) = found.rules else { return 0 };
    let mut changed = 0;
    for (instance, origin) in scene.instances.iter_mut().zip(origins) {
        let InstanceOrigin::Instance { bsp, index } = *origin else { continue };
        let Some(loaded) = level.bsps.iter().find(|b| b.index == bsp) else { continue };
        let Some(info) = loaded.structure.instances.get(usize::from(index)) else { continue };
        let build = found.bsp(bsp).map(|b| &b.build);
        let built = build.and_then(|b| Some((b.transition_distances.get(usize::from(index)).copied().flatten()?, b.policies.get(usize::from(index)).copied().flatten()?)));
        let fade = imposter_instance_fade(rules, found.with_tag.contains(&bsp), built, info.imposter_transition_distance, lod);
        if fade != instance.fade {
            instance.fade = fade;
            changed += 1;
        }
    }
    changed
}

/// One imposter material: entry 117's pass, the atlas for a card.
pub struct ReachImposterMaterial {
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Arc<[ShaderStage]>,
    atlas: Option<MaterialTexture>,
    /// `k_vs_atlas_tile_texcoord_scalar` (x, y).
    atlas_scale: [f32; 2],
    /// The view's exposure in stops (`f32` bits), shared by the level's
    /// imposter materials ([`ReachImposters::set_exposure_stops`]).
    stops: Arc<AtomicU32>,
}

impl ReachImposterMaterial {
    fn value(&self, name: &str, view: &View) -> Option<MemberValue> {
        let floats = |v: [f32; 4]| Some(MemberValue::Value(Gen3Value::Floats(v)));
        match name {
            "View_Projection" => {
                let vp = view.view_projection();
                Some(MemberValue::Matrix(std::array::from_fn(|i| vp[i / 4][i % 4])))
            }
            "Camera_Position" | "Camera_Position_PS" => {
                let [x, y, z] = view.position;
                floats([x, y, z, 0.0])
            }
            "Camera_Backward" => {
                let [x, y, z] = view.forward;
                floats([-x, -y, -z, 0.0])
            }
            "Position_Compression_Scale" => floats([1.0; 4]),
            "Position_Compression_Offset" => floats([0.0; 4]),
            // `setup_wetness_constants_special_objects(view, 0)` right
            // before the imposters (X `0x8272D250`): `.y` carries the
            // exposure (M `0x140814A20`); dry, the type does not matter.
            "k_ps_wetness_coefficients" => floats(imposter_wetness(stops_exposure(f32::from_bits(self.stops.load(Ordering::Relaxed)))[0])),
            name if name.contains("atlas_tile_texcoord_scalar") => floats([self.atlas_scale[0], self.atlas_scale[1], 0.0, 0.0]),
            _ => None,
        }
    }
}

impl MaterialPasses for ReachImposterMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == IMPOSTER).then(|| self.pass.clone())
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    /// The atlas at `k_ps_texture_imposter_atlas` (white without one); the
    /// vMF and cloud textures, which neither entry samples, white.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = (entry, draw);
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        bindings
            .iter()
            .map(|binding| match (&self.atlas, binding.name.contains("imposter_atlas")) {
                (Some(atlas), true) => atlas.clone(),
                _ => constant_texture(binding.kind, [255; 4]),
            })
            .collect()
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

/// Entry `entry` of explicit 117, its stages patched for the renderer
/// (header first, vertex y turned), on the imposter layout in the imposter
/// state.
fn imposter_pass(shaders: &mut ReachShaders, entry: &'static str) -> Result<(PassRef, Arc<WgpuInterface>, Vec<ShaderStage>), String> {
    let made = shaders.explicit(ReachExplicit::InstanceImposter(entry), &[])?;
    let interface = made.interface.clone().ok_or("an imposter pass without an interface")?;
    let mut stages = Vec::new();
    let mut keep = |id: ShaderId, kind: Stage| -> Result<ShaderId, String> {
        let kept = shaders.stage(id).ok_or("an imposter stage not kept")?;
        let text = patch_stage(&kept.source, kind, DepthConvention::Direct)?;
        let stage = ShaderStage { label: "reach instance imposter", source: StageSource::Glsl { source: Arc::from(text), fragment: kind == Stage::Pixel }, entry: "main".to_owned() };
        let id = stage.id();
        stages.push(stage);
        Ok(id)
    };
    let vertex = keep(made.vertex, Stage::Vertex)?;
    let fragment = made.fragment.map(|id| keep(id, Stage::Pixel)).transpose()?;
    let pass = PassRef { vertex, fragment, layout: imposter_layout().id(), interface: Some(interface.clone()), state: imposter_state() };
    Ok((pass, interface, stages))
}

/// The level's imposters (module doc), made per view.
#[derive(Debug, Clone, Default)]
pub struct ReachImposters {
    pub selection: ImposterSelection,
    /// The exposure every imposter material reads, in stops (`f32` bits).
    pub stops: Arc<AtomicU32>,
}

impl ReachImposters {
    /// The exposure (`k_ps_wetness_coefficients.y`) every imposter takes
    /// from the next draw on.
    pub fn set_exposure_stops(&self, stops: f32) {
        self.stops.store(stops.to_bits(), Ordering::Relaxed);
    }

    /// `view`'s imposter stages at the single-pass slot (after the
    /// decorators), one per stipple level of the instances' bytes (mode 20
    /// at `fade_value(byte, 160)`), levels ascending; none when no imposter
    /// shows.
    #[cfg(test)]
    pub fn stages(&self, view: &View) -> Vec<(ReachSlot, StageDesc)> {
        self.stages_in(view, None)
    }

    /// `Self::stages` for a view whose walk reached `clusters`
    /// ([`ImposterSelection::drawn_in`]).
    pub fn stages_in(&self, view: &View, clusters: Option<&[(u8, u16)]>) -> Vec<(ReachSlot, StageDesc)> {
        self.stages_collected(view, clusters, None)
    }

    pub(crate) fn stages_collected(&self, view: &View, clusters: Option<&[(u8, u16)]>, collected: Option<&crate::render::render_visibility_reach::CollectedImposters>) -> Vec<(ReachSlot, StageDesc)> {
        let mut levels: Vec<(u32, Vec<(u32, f32)>)> = Vec::new();
        for (scene, alpha, byte) in self.selection.drawn_collected(view, clusters, collected) {
            let level = crate::rasterizer::rasterizer_stipple_reach::fade_level(byte);
            match levels.iter_mut().find(|(l, _)| *l == level) {
                Some((_, set)) => set.push((scene, alpha)),
                None => levels.push((level, vec![(scene, alpha)])),
            }
        }
        levels.sort_by_key(|(level, _)| *level);
        levels
            .into_iter()
            .map(|(level, visible)| (ReachSlot::SinglePass, imposter_stage_at(view, visible, (IMPOSTER_STENCIL_REFERENCE & crate::rasterizer::rasterizer_stipple_reach::FADE_WRITE_BITS) | level)))
            .collect()
    }
}

/// An entry's pass, its interface and stages, made once.
type MadePass = Result<(PassRef, Arc<WgpuInterface>, Arc<[ShaderStage]>), String>;

/// What [`reach_imposters_layer`] added.
#[derive(Debug, Clone, Default)]
pub struct ReachImpostersBuilt {
    pub placed: ImpostersPlaced,
    pub notes: Vec<String>,
    /// Stages the materials name (registered with the frame).
    pub stages: Vec<ShaderStage>,
}

/// Every Reach BSP's imposters into `scene` (module doc): one material per
/// BSP and entry (the atlas is the BSP's tag's), a mesh and instance each.
pub fn reach_imposters_layer(scene: &mut Scene, found: &LevelInstanceImposters, source: &TagSource, shaders: &mut ReachShaders, stops: f32) -> (ReachImposters, ReachImpostersBuilt) {
    let mut built = ReachImpostersBuilt::default();
    if let Err(why) = try_imposter_layout() {
        built.notes.push(format!("imposters left out: {why}"));
        return (ReachImposters::default(), built);
    }
    let shared_stops = Arc::new(AtomicU32::new(stops.to_bits()));
    let mut passes: HashMap<&'static str, MadePass> = HashMap::new();
    let mut materials: HashMap<(u8, bool), MaterialId> = HashMap::new();
    let mut new_stages: Vec<ShaderStage> = Vec::new();
    let atlas_of: HashMap<u8, (Option<String>, [f32; 2])> = found.bsps.iter().map(|b| (b.bsp, (b.atlas.as_ref().map(|a| a.path.clone()), b.atlas_tile_scale))).collect();
    let mut material_for = |scene: &mut Scene, bsp: u8, imposter: &InstanceImposter| -> Result<MaterialId, String> {
        let card = imposter.kind == InstanceImposterKind::Card;
        if let Some(&known) = materials.get(&(bsp, card)) {
            return Ok(known);
        }
        let entry = if card { "albedo" } else { "default" };
        let made = passes.entry(entry).or_insert_with(|| {
            imposter_pass(shaders, entry).map(|(pass, interface, stages)| {
                new_stages.extend(stages.iter().cloned());
                (pass, interface, Arc::from(stages))
            })
        });
        let (pass, interface, stages) = made.as_ref().map_err(Clone::clone)?;
        let (atlas_path, atlas_scale) = atlas_of.get(&bsp).cloned().unwrap_or((None, [0.0; 2]));
        if card && atlas_path.is_none() {
            return Err("a card in a BSP whose imposter tag names no atlas".to_owned());
        }
        let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };
        let atlas = atlas_path.filter(|_| card).map(|path| BitmapSource { source: source.clone(), path, image: 0, kind: InterfaceTextureKind::D2 }.texture(sampler));
        let id = MaterialId(scene.materials.len() as u32);
        scene.materials.push(MaterialEntry {
            passes: Arc::new(ReachImposterMaterial { pass: pass.clone(), interface: Arc::clone(interface), stages: Arc::clone(stages), atlas, atlas_scale, stops: Arc::clone(&shared_stops) }),
        });
        materials.insert((bsp, card), id);
        Ok(id)
    };
    let (selection, placed) = place_imposters(scene, found, &mut material_for);
    built.stages = new_stages;
    built.placed = placed;
    built.notes.extend(found.warnings.iter().map(|w| format!("imposters: {w}")));
    (ReachImposters { selection, stops: shared_stops }, built)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    /// The exposure reaches the imposters through `k_ps_wetness_coefficients.y`
    /// (M `0x140814A20`): at the default 0 stops `g_exposure.r` is 1/8 (the
    /// lit target's three stops down), so `.y` is 1.3/8; the old constant 1
    /// (the control) drew the imposters 2^3/1.3 too bright beside instances
    /// that take `g_exposure`. One stop up doubles it; `.x`, `.z`, `.w` stay 1.
    #[test]
    fn the_imposters_take_the_exposure_through_wetness_y() {
        let at = |stops: f32| imposter_wetness(stops_exposure(stops)[0]);
        assert_eq!(stops_exposure(0.0)[0], 0.125);
        assert!((at(0.0)[1] - 1.3 / 8.0).abs() < 1e-6, "{:?}", at(0.0));
        assert_ne!(at(0.0), [1.0; 4], "the control: the constant the imposters took before");
        assert!((at(1.0)[1] - 2.0 * at(0.0)[1]).abs() < 1e-6);
        assert_eq!([at(1.0)[0], at(1.0)[2], at(1.0)[3]], [1.0; 3]);
        let imposters = ReachImposters::default();
        imposters.set_exposure_stops(1.5);
        assert_eq!(f32::from_bits(imposters.stops.load(Ordering::Relaxed)), 1.5);
    }

    /// The dword's bytes in memory order and the polygon's colour: 0x77F46740
    /// is exponent 0x77 (2^−2) over (0x40, 0x67, 0xF4) as `.rgb`. Two kit
    /// cards (Reach `20_sword_slayer` imposter 251, H2AMP `ca_sanctuary_bsp01`
    /// imposter 212; their first 16 vertices) each stay within half of a
    /// 256 px block (`.xy` + the tile `.z`, 16 to a row, in block units)
    /// read so; the control: read as D3DCOLOR (`.z` the low byte) the same
    /// cards sweep many blocks, the striped slats.
    #[test]
    fn the_colour_reads_in_memory_order() {
        assert_eq!(argb_bytes(0x77F4_6740), [0x40, 0x67, 0xF4, 0x77]);
        let [r, g, b] = polygon_colour(0x77F4_6740);
        let scale = (f32::from(0x77u8) / 255.0 * 63.75 - 31.75).exp2();
        assert!((scale - 0.25).abs() < 1e-3, "{scale}");
        assert!((b - 0xF4 as f32 / 255.0 * scale).abs() < 1e-6 && r < g && g < b);
        // Exponent byte 0 (the rainbow box): black.
        assert!(polygon_colour(0x0080_8080).iter().all(|c| *c < 1e-9));
        let reach: [u32; 16] = [
            0x70CAE6F5, 0x1600807C, 0x1600467C, 0x16008080, 0x16004680, 0x16004400, 0x16004100, 0x1600447A, 0x1600417A, 0x16008000, 0x16004600, 0x1600807A, 0x1600467A,
            0x16003F7C, 0x1600057C, 0x16003F80,
        ];
        let h2amp: [u32; 16] = [
            0x16449EDD, 0x1320006F, 0x1310D46F, 0x13200080, 0x1310D480, 0x1310D200, 0x1310C100, 0x1310D26D, 0x1310C16D, 0x13200000, 0x1310D400, 0x1320006D, 0x1310D46D,
            0x1310BF6F, 0x1310936F, 0x1310BF80,
        ];
        // The card's texcoord span in 256 px blocks, as the card stage
        // reads `bytes` (the first vertex of each list is the strip's lead,
        // left out).
        let span = |card: &[u32], read: &dyn Fn(u32) -> [u8; 4]| {
            let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
            for &c in &card[1..] {
                let [x, y, z, _] = read(c);
                let uv = [f32::from(x) / 255.0 + f32::from(z % 16), f32::from(y) / 255.0 + f32::from(z / 16)];
                for k in 0..2 {
                    lo[k] = lo[k].min(uv[k]);
                    hi[k] = hi[k].max(uv[k]);
                }
            }
            (hi[0] - lo[0]).max(hi[1] - lo[1])
        };
        let d3dcolor = |c: u32| {
            let [a, r, g, b] = c.to_be_bytes();
            [r, g, b, a]
        };
        for (name, card) in [("reach", &reach[..]), ("h2amp", &h2amp[..])] {
            let read = span(card, &argb_bytes);
            let control = span(card, &d3dcolor);
            assert!(read <= 0.55, "{name}: the card spans {read} blocks read in memory order");
            assert!(control > 1.0, "{name}: read as D3DCOLOR the card spans only {control} blocks");
        }
        let layout = try_imposter_layout().expect("both semantics have locations");
        assert_eq!(layout.attributes.len(), 2);
        let bytes = imposter_vertices(&[ImposterVertex { position: [1.0, 2.0, 3.0], color: 0x7F01_0203 }]);
        assert_eq!(bytes.len(), IMPOSTER_STRIDE as usize);
        assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), 1.0);
        assert_eq!(&bytes[16..20], &[3, 2, 1, 0x7F]);
    }

    /// The state: mode 20 (the inverted stipple) at 0xA0 | level, both
    /// targets written, back faces culled (cull mode 2, set by
    /// `c_imposter_renderer::render` X `0x8278D1B0` / M `0x1408137D0` before
    /// `render_instances`; the object imposters drawn after it keep it, and
    /// take the same key); the
    /// stage selects only the imposter bit, which is a rig bit's partner so
    /// the frame's cull leaves imposters out (the control: the level's own
    /// tags do not reach them).
    #[test]
    fn imposters_draw_in_mode_twenty_on_their_own_bit() {
        let state = imposter_state();
        assert_eq!(state.stencil, reach_stencil_mode(20));
        assert_ne!(state.stencil, reach_stencil_mode(9), "control: the old stamp");
        assert_eq!(state.cull, CullKey::BACK, "cull mode 2, as the object imposters");
        assert_eq!(state.cull, crate::render::render_objects_reach::imposters::object_imposter_state().cull, "one cull mode for the whole imposter render");
        assert_ne!(state.cull, CullKey::NONE, "control: the old state drew both faces");
        assert_eq!((state.write_mask[1], state.write_mask[2]), (wgpu::ColorWrites::ALL.bits() as u8, 0));
        assert!(IMPOSTER_TAGS.intersects(DrawableTags::RIG));
        assert_eq!(DrawableTags::NAMED.iter().filter(|named| named.intersects(IMPOSTER_SELECT)).count(), 1, "the imposter bit is its own");
        assert!(!crate::render::views::render_player_view_reach::LEVEL_TAGS.intersects(IMPOSTER_SELECT));
        let view = View::default();
        let stage = imposter_stage(&view, vec![(4, 0.5)]);
        assert_eq!(stage.stencil_reference, IMPOSTER_STENCIL_REFERENCE);
        assert_eq!(stage.targets.color, vec![ALBEDO_TARGET, NORMAL_TARGET]);
        assert_eq!(stage.view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.clone()), Some(vec![(4, 0.5)]));
    }

    /// A group no cluster lists (`cluster count` 0) is reached by no view:
    /// its imposters are not placed (m10_030's groups 415, 416 and 419,
    /// hanging over the chasm). Controls: a listed group, and an index past
    /// the groups (nothing known against it).
    #[test]
    fn a_group_no_cluster_lists_is_never_reached() {
        let groups = [InstanceGroup { cluster_count: 0, ..InstanceGroup::default() }, InstanceGroup { cluster_count: 2, ..InstanceGroup::default() }];
        assert!(!group_reached_by_a_cluster(&groups, 0), "no cluster lists group 0");
        assert!(group_reached_by_a_cluster(&groups, 1), "control: two clusters list group 1");
        assert!(group_reached_by_a_cluster(&groups, 7), "control: an unknown group is not held against");
    }

    /// Placing leaves out the imposters of a group no cluster lists under
    /// Halo 4's rules (Halo 4 and H2AMP) as under Reach's: the game's
    /// collector reaches a group only through a visible cluster's MOPP
    /// (`AddInstanceGroupsToVisibilityViaFrusta`, X `0x82AA1450`, M
    /// `0x14077D4F0`, A `0x140774680`). The control: the listed group's
    /// imposter is placed, its material asked for.
    #[test]
    fn placing_leaves_out_unlisted_groups_under_every_rule() {
        use blam_sim::structures::structure_instance_imposters_reach::{BspInstanceImposters, ImposterBuild};
        let corner = |position| ImposterVertex { position, color: 0 };
        let imposter = |group: u16| InstanceImposter {
            instance: group,
            group,
            vertices: vec![corner([0.0; 3]), corner([1.0, 0.0, 0.0]), corner([0.0, 1.0, 0.0])],
            triangles: vec![[0, 1, 2]],
            ..InstanceImposter::default()
        };
        let groups = vec![InstanceGroup { cluster_count: 0, ..InstanceGroup::default() }, InstanceGroup { cluster_count: 1, ..InstanceGroup::default() }];
        let build = ImposterBuild { imposters: vec![imposter(0), imposter(1)], groups, ..ImposterBuild::default() };
        for rules in [ImposterRules::Reach, ImposterRules::Halo4] {
            let found = LevelInstanceImposters { rules: Some(rules), bsps: vec![BspInstanceImposters { bsp: 0, build: build.clone(), ..BspInstanceImposters::default() }], ..LevelInstanceImposters::default() };
            let mut scene = Scene::default();
            let mut asked = Vec::new();
            let (selection, placed) = place_imposters(&mut scene, &found, &mut |_: &mut Scene, _: u8, imposter: &InstanceImposter| -> Result<MaterialId, String> {
                asked.push(imposter.group);
                Ok(MaterialId(0))
            });
            assert_eq!(selection.entries.iter().map(|e| e.imposter.group).collect::<Vec<_>>(), [1], "{rules:?}: only the listed group's imposter is placed");
            assert_eq!((placed.imposters, placed.unreached, scene.instances.len()), (1, 1, 1), "{rules:?}");
            assert_eq!(asked, [1], "{rules:?}: control: the listed group's material is asked for");
        }
    }

    /// m10's far rocks: a view whose walk does not reach the imposter's
    /// instance cluster draws neither (the game finds imposters through the
    /// visible clusters), so an out-of-cluster camera no longer shows the
    /// imposters of instances it culls, fading out as those fade in. The
    /// controls: the same view with the cluster reached draws it, and with
    /// every cluster (`None`) too.
    #[test]
    fn imposters_follow_their_instances_clusters() {
        let imposter = InstanceImposter { transition_distance: 100.0, world_center: [0.0; 3], world_radius: 1.0, ..InstanceImposter::default() };
        let selection = ImposterSelection {
            entries: vec![ImposterEntry { scene: 7, bsp: 2, imposter, sphere: BoundingSphere { center: [0.0; 3], radius: 1.0 }, instance: None, cluster: Some((2, 5)) }],
            groups: Vec::new(),
            lod: None,
            group_unscaled_by_view: false,
        };
        let view = FlyingCamera { position: RealPoint3d { x: 200.0, y: 0.0, z: 0.0 }, yaw: std::f32::consts::PI, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        assert!(selection.drawn_in(&view, Some(&[(0, 1)])).is_empty(), "the walk misses the instance's cluster");
        assert_eq!(selection.drawn_in(&view, Some(&[(0, 1), (2, 5)])).len(), 1, "control: the cluster reached");
        assert_eq!(selection.drawn_in(&view, None).len(), 1, "control: every cluster");
        // A lost camera (the walk reached nothing) draws no imposter, not
        // even one whose instance has no cluster; the control: any reached
        // cluster lets the clusterless one through.
        assert!(selection.drawn_in(&view, Some(&[])).is_empty(), "a lost camera draws no imposter");
        assert!(!imposter_reached(Some(&[]), None));
        assert!(imposter_reached(Some(&[(0, 1)]), None), "control");
    }

    /// Halo 4's and H2AMP's link ([`ImposterSelection::link_clusters`]):
    /// each imposter takes its sbsp instance's cluster and nothing else, so
    /// the walk gates it ([`ImposterSelection::drawn_in`]) while its fade
    /// stays the build's (`instance` `None`). Imposter 0's instance sits in
    /// cluster (1, 4); imposter 1's instance has no cluster; imposter 2's
    /// instance is not placed (the controls: neither gets one).
    #[test]
    fn link_clusters_takes_the_instances_cluster_alone() {
        let placed = |cluster| Instance {
            mesh: MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::transition(100.0),
            cluster,
            tags: DrawableTags::INSTANCE,
            pick: PickId::NONE,
        };
        let scene = Scene { instances: vec![placed(Some((1, 4))), placed(None)], ..Scene::default() };
        let origins = [InstanceOrigin::Instance { bsp: 1, index: 10 }, InstanceOrigin::Instance { bsp: 1, index: 11 }];
        let entry = |instance: u16| ImposterEntry {
            scene: 0,
            bsp: 1,
            imposter: InstanceImposter { instance, ..InstanceImposter::default() },
            sphere: BoundingSphere { center: [0.0; 3], radius: 1.0 },
            instance: None,
            cluster: None,
        };
        let mut selection = ImposterSelection { entries: vec![entry(10), entry(11), entry(12)], ..ImposterSelection::default() };
        assert_eq!(selection.link_clusters(&scene, &origins), 1);
        assert_eq!(selection.entries.iter().map(|e| e.cluster).collect::<Vec<_>>(), [Some((1, 4)), None, None]);
        assert!(selection.entries.iter().all(|e| e.instance.is_none()), "the fade stays the build's");
        // The control: Reach's link takes the fade too.
        let mut reach = selection.clone();
        reach.link_instances(&scene, &origins);
        assert_eq!(reach.entries.iter().map(|e| e.cluster).collect::<Vec<_>>(), [Some((1, 4)), None, None]);
    }

    /// A view 200 wu from an imposter whose instance completes at 100 draws
    /// it whole; 50 wu away it draws none; a view looking away draws none
    /// (the frustum control).
    #[test]
    fn a_view_draws_the_imposters_past_their_distance() {
        let imposter = InstanceImposter { transition_distance: 100.0, world_center: [0.0; 3], world_radius: 1.0, ..InstanceImposter::default() };
        let selection = ImposterSelection {
            entries: vec![ImposterEntry { scene: 7, bsp: 0, imposter, sphere: BoundingSphere { center: [0.0; 3], radius: 1.0 }, instance: None, cluster: None }],
            groups: Vec::new(),
            lod: None,
            group_unscaled_by_view: false,
        };
        let at = |x: f32, yaw: f32| {
            FlyingCamera { position: RealPoint3d { x, y: 0.0, z: 0.0 }, yaw, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360])
        };
        // Yaw π looks down −x, back at the origin.
        assert_eq!(selection.visible(&at(200.0, std::f32::consts::PI)), vec![(7, 1.0)]);
        assert!(selection.visible(&at(50.0, std::f32::consts::PI)).is_empty());
        assert!(selection.visible(&at(200.0, 0.0)).is_empty(), "looking away");
        assert!(ReachImposters { selection, ..ReachImposters::default() }.stages(&at(50.0, std::f32::consts::PI)).is_empty());
    }

    /// Inside the band an imposter draws mode 20 at its instance's own
    /// level: linked, the instance's scene rule sets the byte both halves
    /// read, so the imposter's reference is `0xA0 | L` of the instance's
    /// alpha; whole (the instance at 1) no imposter draws. Control: the
    /// build's centre 1 wu off gives another level at the same camera.
    #[test]
    fn imposters_take_their_instances_level() {
        use crate::rasterizer::rasterizer_stipple_reach::fade_byte;
        use crate::rasterizer::rasterizer_stipple_reach::fade_level;
        let sphere = BoundingSphere { center: [0.0; 3], radius: 1.0 };
        let imposter = InstanceImposter { transition_distance: 100.0, world_center: [-1.0, 0.0, 0.0], world_radius: 1.0, ..InstanceImposter::default() };
        let fade = FadeRange::transition(100.0);
        let entry = |instance| ImposterEntry { scene: 7, bsp: 0, imposter: imposter.clone(), sphere, instance, cluster: None };
        let linked = ReachImposters { selection: ImposterSelection { entries: vec![entry(Some((fade, sphere)))], groups: Vec::new(), lod: None, group_unscaled_by_view: false }, ..ReachImposters::default() };
        let unlinked = ReachImposters { selection: ImposterSelection { entries: vec![entry(None)], groups: Vec::new(), lod: None, group_unscaled_by_view: false }, ..ReachImposters::default() };
        let at = |x: f32| FlyingCamera { position: RealPoint3d { x, y: 0.0, z: 0.0 }, yaw: std::f32::consts::PI, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        // 98.6 wu: the instance's alpha (100 − 98.6) / 3 ≈ 0.47, level 2.
        let view = at(98.6);
        let instance_alpha = fade.alpha(&view, &sphere);
        let level = fade_level(fade_byte(instance_alpha));
        assert_eq!(level, 2);
        let stages = linked.stages(&view);
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].1.stencil_reference, 0xA0 | level);
        let other = unlinked.stages(&view);
        assert_ne!(other[0].1.stencil_reference, 0xA0 | level, "control: the build's own centre");
        assert!(linked.stages(&at(50.0)).is_empty(), "the instance whole");
        let gone = linked.stages(&at(150.0));
        assert_eq!(gone[0].1.stencil_reference, 0xA0, "the instance gone: level 0, drawn everywhere");
    }

    /// The original exterior camera exercises automatic distance selection.
    /// Removing only 117 must change depth before the mask and final RGB.
    /// Its 1,557 imposters win depth at only a couple of pixels from that
    /// far, so it can't judge where they stand or their colour.
    /// The recorded interior camera exercises Sapien's forced endpoints:
    /// the stand-in must be far nearer its own geometry than the hole. Its
    /// colour is held to the bake in `hdr_tests` and `lighting_tests`.
    #[test]
    fn sword_slayer_imposters_stand_in_for_far_instances() {
        use crate::cache::cache_budget::Budget;
        use crate::cache::ResourceCaches;
        use crate::render::views::render_player_view::LevelSource;
        use crate::rasterizer::{Gpu, SceneTargets, read_back_hdr, read_back_rgba8};
        use crate::rasterizer::rasterizer_readback::read_back_depth;
        use crate::render::render::draw_until_ready;
        use crate::render::render_stages::FrameDesc;
        use crate::render::render_visibility::{VisibleSet, visible_level};
        use crate::render::views::render_player_view_reach::{STATIC_LIGHTING, build_reach_level_scene};
        use blam_sim::visibility::visibility_collection::CameraClusterState;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_level_assembly_reach::reach_level_assembly;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        const SIZE: [u32; 2] = [640, 360];
        let scenario = "levels\\multi\\20_sword_slayer\\20_sword_slayer";
        let tags = blam_tags::test_kits::game_kit_tags(GameId::HaloReach).unwrap_or_default();
        let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
            return;
        }
        let source = LevelSource { host: crate::host::test_host(), tags_root: tags, game: GameId::HaloReach, definitions_root: blam_tags::test_kits::definitions_root(), kit_root: None };
        let provider = blam_sim::tag_files::BackendTags::kit_folder(source.game, &source.tags_root, &source.definitions_root);
        let level = level_load(&provider, scenario, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{scenario}: {e:?}"));
        let assembly = reach_level_assembly(&level, &provider);
        let scene = build_reach_level_scene(&level, &source, &assembly);
        let part = scene.reach.as_ref().expect("a Reach part");
        let imposter_notes: Vec<&String> = part.notes.iter().filter(|n| n.contains("imposter")).collect();
        println!("sword_slayer imposters: {imposter_notes:?}");
        let imposters = Arc::clone(part.imposters.as_ref().unwrap_or_else(|| panic!("sword_slayer composes no imposters: {imposter_notes:?}")));
        let placed = imposters.selection.entries.len();
        assert!(placed > 100, "{placed} imposters placed");
        let mut buffers = HashMap::new();
        for entry in &imposters.selection.entries {
            let instance = &scene.scene.instances[entry.scene as usize];
            let desc = &scene.scene.meshes[instance.mesh.0 as usize].desc;
            let key = crate::cache::geometry_cache::MeshKey::of(desc);
            let (shared, next) = buffers.entry(entry.bsp).or_insert_with(|| (key.clone(), 0));
            assert_eq!(*shared, key, "one upload per BSP");
            let part = &desc.parts[0];
            assert_eq!(*next, part.index_start);
            *next += part.index_count;
            for &i in &desc.indices[part.index_start as usize..*next as usize] {
                assert!((i as usize) < desc.vertices.len() / IMPOSTER_STRIDE as usize);
            }
        }
        let Ok(gpu) = Gpu::windowless() else {
            eprintln!("{scenario}: skip the frame: no wgpu adapter");
            return;
        };
        let bounds = scene.scene.bounds;
        let (centre, radius) = (bounds.center(), bounds.radius());
        // Past every transition distance from anywhere in the level.
        let farthest = imposters.selection.entries.iter().map(|e| e.imposter.transition_distance).fold(0.0f32, f32::max);
        let off = (2.0 * radius).max(farthest + 1.5 * radius);
        let at = [centre[0] + off * 0.8, centre[1] + off * 0.4, centre[2] + off * 0.45];
        let d: [f32; 3] = std::array::from_fn(|k| centre[k] - at[k]);
        let camera = FlyingCamera {
            position: RealPoint3d { x: at[0], y: at[1], z: at[2] },
            yaw: d[1].atan2(d[0]),
            pitch: (d[2] / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()).asin(),
            fov_y: 0.9,
            speed: 1.0,
        };
        let view = camera.view(SIZE);
        part.set_frame_view(view);
        let mut caches = ResourceCaches::new(&gpu, Budget { limit_bytes: u64::MAX });
        // The instances of a group no cluster lists are drawn in no picture:
        // the game reaches a group's instances and its imposters alike only
        // through a visible cluster's list (module doc,
        // `collect_cluster_instanced_geometry_from_projections` X
        // `0x82EE90D0`), and `place_imposters` leaves those imposters out,
        // so the whole picture must not show their geometry either.
        let unreached: std::collections::HashSet<(u8, u16)> = imposters
            .selection
            .groups
            .iter()
            .flat_map(|(bsp, groups)| groups.iter().filter(|g| g.cluster_count == 0).flat_map(move |g| g.instances.iter().map(move |&i| (*bsp, i))))
            .collect();
        let dropped: Vec<bool> = scene.origins.iter().map(|o| matches!(o, InstanceOrigin::Instance { bsp, index } if unreached.contains(&(*bsp, *index)))).collect();
        println!("sword_slayer: {} instances in groups no cluster lists, left out of every picture", dropped.iter().filter(|d| **d).count());
        let mut visible = crate::render::render_visibility::cull(&scene.scene, &view, None);
        visible.instances.retain(|&(i, _)| !dropped.get(i as usize).copied().unwrap_or(false));
        part.set_frame_visible(&visible);
        let with_imposters = part.frame();
        let mut without_imposters = with_imposters.clone();
        without_imposters.stages.retain(|stage| stage.entry != IMPOSTER);
        let removed = with_imposters.stages.len() - without_imposters.stages.len();
        assert!(removed > 0, "the far view draws no imposter stage");
        assert_eq!(removed, imposters.stages(&view).len(), "the frame holds the imposter stages once");
        assert!(with_imposters.stages.iter().filter(|stage| stage.entry == IMPOSTER).all(|stage| {
            stage.targets.color == [ALBEDO_TARGET, NORMAL_TARGET] && stage.targets.depth == Some(TargetRef::Depth)
        }), "117 writes shared surfaces 16/17 and depth");
        let mut draw = |frame: &FrameDesc, visible: &VisibleSet, view: &View, targets: &SceneTargets| {
            let stats = draw_until_ready(&gpu, frame, &scene.scene, visible, &mut caches, view, targets);
            assert!(stats.errors.is_empty() && stats.draws_waiting == 0, "{stats:?}");
        };
        let targets = SceneTargets::new(&gpu, SIZE);
        let shown = imposters.selection.visible(&view).len();
        assert!(shown > 100, "the far view shows {shown} imposters");
        let [game, holes] = [&with_imposters, &without_imposters].map(|frame| {
            draw(frame, &visible, &view, &targets);
            read_back_rgba8(&gpu, &targets.ldr)
        });
        let differences = game.as_chunks::<4>().0.iter().zip(holes.as_chunks::<4>().0).filter(|(b, c)| b[..3] != c[..3]).count();
        assert!(differences > 0, "the imposters changed nothing");
        let [game_depth, hole_depth] = [with_imposters, without_imposters].map(|mut frame| {
            let end = frame.stages.iter().position(|stage| stage.name == "single pass objects").expect("end of imposter draws");
            frame.stages.truncate(end);
            draw(&frame, &visible, &view, &targets);
            read_back_depth(&gpu, &targets.depth)
        });
        let owned = game_depth.iter().zip(&hole_depth).filter(|(b, c)| b > c).count();
        println!("sword_slayer exterior: {shown} selected, {owned} pixels owned before 144, {differences} changed final RGB");
        assert!(owned > 0, "117 did not win depth at any pixel of the unchanged exterior camera");

        // The established roof-panel view, with the game walk. Sapien
        // 0x140A553A0 -> 0x140A55770 reaches the group first; the
        // never/always branches at 0x140A561F9 and 0x140A56679 then choose
        // the visible placement's endpoint.
        let camera = FlyingCamera {
            position: RealPoint3d { x: -128.52466, y: 45.030823, z: 23.738752 },
            yaw: 0.0,
            pitch: std::f32::consts::FRAC_PI_2.next_down(),
            fov_y: 0.9,
            speed: 1.0,
        };
        let size = [384, 216];
        let view = camera.view(size);
        let walk = visible_level(&level, &scene, &camera, size, false, &mut CameraClusterState::default());
        let original = placed_instances(&scene.origins)[&(0, 1631)];
        let entry = imposters.selection.entries.iter().find(|entry| entry.bsp == 0 && entry.imposter.instance == 1631).expect("authored roof-panel imposter");
        assert!(entry.instance.is_some());
        assert_eq!(entry.imposter.kind, InstanceImposterKind::Polygon);
        assert!(walk.start.is_some_and(|start| start.bsp == 0 && start.cluster == 13));
        assert!(walk.visible.instances.contains(&(original, 1.0)), "the walk must reach the whole original");
        let targets = SceneTargets::new(&gpu, size);
        let [hole, whole, game] = [None, Some(original), Some(entry.scene)].map(|selected| {
            let mut visible = walk.visible.clone();
            visible.instances.retain(|&(id, _)| id != original);
            if selected == Some(original) {
                visible.instances.push((original, 1.0));
            }
            part.set_frame_visible(&visible);
            let mut frame = part.frame();
            for stage in frame.stages.iter_mut().filter(|stage| stage.entry == IMPOSTER) {
                Arc::make_mut(stage.view.as_mut().expect("117 view")).visible.as_mut().expect("117 instances").instances.retain(|&(id, _)| id != entry.scene);
            }
            if selected == Some(entry.scene) {
                use crate::render::render_objects_reach::imposters::OBJECT_IMPOSTER;
                let at = frame.stages.iter().position(|stage| stage.entry == OBJECT_IMPOSTER)
                    .or_else(|| frame.stages.iter().position(|stage| stage.name == "single pass objects"))
                    .expect("end of imposter phase");
                frame.stages.insert(at, imposter_stage(&view, vec![(entry.scene, 1.0)]));
            }
            let last = frame.stages.iter().rposition(|stage| crate::rasterizer::rasterizer_stipple_reach::unfade(stage.entry).0 == STATIC_LIGHTING).expect("static lighting");
            frame.stages.truncate(last + 1);
            draw(&frame, &visible, &view, &targets);
            (read_back_depth(&gpu, &targets.depth), read_back_hdr(&gpu, &targets.hdr))
        });
        // Colour verifies a surviving draw, not just a z prepass. Its
        // distance from the original is not a location test: 117/0 uses
        // the bake (Sapien 0x140B688E0), while the original shades live.
        let owns = |shot: &(Vec<f32>, Vec<u16>), p: usize| {
            shot.0[p] > hole.0[p] && shot.1[4*p..4*p+3] != hole.1[4*p..4*p+3]
        };
        let [width, height] = size.map(|axis| axis as usize);
        let mut covered = 0;
        let mut on_b = 0.0;
        let mut on_c = 0.0;
        for y in 2..height - 2 {
            for x in 2..width - 2 {
                if !(y - 2..=y + 2).all(|row| (x - 2..=x + 2).all(|col| owns(&whole, row * width + col))) {
                    continue;
                }
                let p = y * width + x;
                let replaced = owns(&game, p);
                covered += usize::from(replaced);
                let depth = if replaced { game.0[p] } else { hole.0[p] };
                on_b += f64::from((whole.0[p] - depth).abs());
                on_c += f64::from(whole.0[p] - hole.0[p]);
            }
        }
        println!("sword_slayer 1631: {covered} original interior pixels covered, depth distances {on_b} vs {on_c}");
        assert!(covered >= 16_384, "the known interior fixture lost its depth and colour overlap: {covered}");
        // The pixels the stand-in leaves open count at the hole's distance, so
        // a misplaced or shrunken one can't pass on a few close pixels.
        assert!(on_b * 3.0 < on_c, "the stand-in must be at least three times nearer the original depth than the hole: {on_b} vs {on_c}");
    }

    /// Reach fades every instance over its build distance; Halo 4 only in a
    /// BSP with the tag and not at policy 5 (the controls: the same inputs
    /// under the other rule).
    #[test]
    fn the_instance_fade_follows_each_games_visibility() {
        let built = Some((120.0, 0i8));
        let lod = 3.0;
        assert_eq!(imposter_instance_fade(ImposterRules::Reach, true, built, 30.0, lod), FadeRange::transition_lod(120.0, lod));
        assert_eq!(imposter_instance_fade(ImposterRules::Reach, false, None, 30.0, lod), FadeRange::transition_lod(30.0, lod));
        assert_eq!(imposter_instance_fade(ImposterRules::Reach, false, None, 0.0, lod), FadeRange::default());
        assert_eq!(imposter_instance_fade(ImposterRules::Halo4, true, built, 30.0, 1.0), FadeRange::transition_lod(120.0, 1.0));
        assert_eq!(imposter_instance_fade(ImposterRules::Halo4, false, None, 30.0, 1.0), FadeRange::default(), "no tag: the geometry stays");
        assert_eq!(imposter_instance_fade(ImposterRules::Halo4, true, Some((400.0, POLICY_NEVER_OR_RAINBOW)), 30.0, 1.0), FadeRange::default());
        assert_eq!(imposter_instance_fade(ImposterRules::Reach, true, Some((400.0, POLICY_NEVER_OR_RAINBOW)), 30.0, lod), FadeRange::transition_lod(400.0, lod));
    }

    /// MCC's instance modifier: Reach's tag 1 at the default video setting
    /// is 3 (`sub_18003AEF8`), kept in [0.1, 8]; Halo 4's is the tag's
    /// (MCC tag_test). Controls: Reach's 4 clamps to 8, Halo 4's 1.65 stays.
    #[test]
    fn the_instance_lod_modifier_is_mccs() {
        assert_eq!(mcc_instance_lod_modifier(ImposterRules::Reach, 1.0), 3.0);
        assert_eq!(mcc_instance_lod_modifier(ImposterRules::Reach, 4.0), 8.0);
        assert_eq!(mcc_instance_lod_modifier(ImposterRules::Reach, 0.0), 0.1);
        assert_eq!(mcc_instance_lod_modifier(ImposterRules::Halo4, 1.65), 1.65);
    }

    /// An imposter group draws whole past `maximum imposter distance · s +
    /// minimum centrifugal distance`, `s` the view's LOD scale: at MCC
    /// Reach's modifier 3 and a 60° view (`s` = 3 / (1.047 / 0.86) ≈ 2.46)
    /// a group of distance 100 still draws its instances at 200 wu. The
    /// control: unscaled (`lod: None`), the same view draws the group whole.
    #[test]
    fn imposter_groups_scale_by_the_views_lod() {
        let imposter = InstanceImposter { transition_distance: 100.0, world_center: [0.0; 3], world_radius: 1.0, group: 0, ..InstanceImposter::default() };
        let group = InstanceGroup { maximum_imposter_distance: 100.0, ..InstanceGroup::default() };
        let mut selection = ImposterSelection {
            entries: vec![ImposterEntry { scene: 7, bsp: 0, imposter, sphere: BoundingSphere { center: [0.0; 3], radius: 1.0 }, instance: None, cluster: None }],
            groups: vec![(0, vec![group])],
            lod: Some(3.0),
            group_unscaled_by_view: false,
        };
        let view = FlyingCamera { position: RealPoint3d { x: 200.0, y: 0.0, z: 0.0 }, yaw: std::f32::consts::PI, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_3, speed: 1.0 }.view([640, 360]);
        assert!(selection.visible(&view).is_empty(), "MCC's scale keeps the instance at 200 wu");
        selection.lod = None;
        assert_eq!(selection.visible(&view), vec![(7, 1.0)], "control: unscaled, the group draws whole");
        // Halo 4's group rule takes the modifier alone: at 1.0 the group
        // (100) draws whole at 200 wu whatever the view, though the
        // instance's own fade (100 · 1/1.218 = 82) would also hide it.
        selection.lod = Some(1.0);
        selection.group_unscaled_by_view = true;
        assert_eq!(selection.visible(&view), vec![(7, 1.0)]);
        // ...and at 2.5 (250 > 200) the group stays instances; the instance
        // (100 · 2.5/1.218 = 205 > 200) is whole, so no imposter.
        selection.lod = Some(2.5);
        assert!(selection.visible(&view).is_empty(), "Halo 4: the group's 250 keeps the instances");
    }

}
