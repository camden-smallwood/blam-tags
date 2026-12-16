//! Halo 3's scenario decals: E-G's meshes (walked over collision surfaces,
//! `structure_runtime_decals.rs`), drawn in their two passes. Package B-8.
//! Sources: 1-h3 E.1, 2-h3 §6.
//!
//! - **Pass.** `_pass_post_albedo` (the decal's `runtime pass` 0) draws into
//!   the albedo target after object, structure and sky albedo;
//!   `_pass_post_static_lighting` (1, option `render_pass` = `post_lighting`)
//!   into the accumulation after static lighting (E.1.5; T `0x140A87A20`
//!   derives the field, 2-h3 §6.2). Post-lighting decals carry
//!   [`DECAL_LIT`], the rest [`DrawableTags::DECAL`].
//! - **Vertex.** `rasterizer_vertex_world` (E.1.4), drawn on vertex type
//!   `world` when the decal bump-modulates, else `flat_world` (Ares
//!   `decals.cpp:3264`; MCC `4 * ((flags & 2) == 0)`). On PC both read
//!   `s_world_vertex`'s float position, texcoord, normal, tangent and
//!   binormal: [`decal_layout`].
//! - **Strip.** E-G's mesh is the game's strip with degenerate joins; it is
//!   drawn here as the triangle list the strip makes (odd triangles turned
//!   back), the same triangles, since decals draw with no culling.
//! - **State** (2-h3 §6.3, E.1.5): depth tested, not written; the `decals`
//!   z-mode's slope bias −0.5, sign turned for the reversed float depth
//!   (+0.5); no culling; blend from the render method's `blend_mode`; the
//!   albedo pass writes RGB of the albedo target (RGBA when it
//!   specular-modulates) and nothing of the normal target; the lit pass
//!   writes RGB. Stencil mode `decals` rejects a pixel where a decorator set
//!   bit 32: tested here as "bit 32 clear" (`Equal` against the reference 0
//!   with read mask 32, the same predicate as the engine's `NotEqual` 32).
//! - **Fade.** `get_distance_fade` (MCC `0x1801C1B54`): `clamp((end − d) /
//!   (end − start))` over the system's `distance fade range` (0/0 → 10/15,
//!   `end ≥ start + 0.0001` at cache build) is [`DistanceFade::LinearFrom`],
//!   `d` measured from the system's collision point ([`decal_fade`]). A
//!   decal faded to 0 is not drawn.
//! - **Clusters.** A system is drawn when any of the clusters its
//!   collision point's sphere reaches is visible ([`decal_system_clusters`],
//!   [`place_decal_clusters`]).
//!
//! - **Bump** (`c_decal::render`, Ares `decals.cpp:3244-3343`): a
//!   bump-modulating post-albedo decal draws twice: first with the normal
//!   target's writes off, then with the albedo target's off, the normal
//!   target's all, blended `alpha_blend`. The second draws are a stage of
//!   their own after the first ([`DECAL_BUMP`]), so where two bump decals
//!   overlap the engine's per-decal interleave is not kept.
//! - **Specular**: a specular-modulating albedo draw writes the albedo
//!   target's alpha too, with the separate alpha blend `to_constant`
//!   (`rasterizer_states.cpp:609`: `BLEND_FACTOR`, `INV_SRC_ALPHA`, add) and
//!   the blend factor `real_alpha_to_pixel32(specular multiplier)`
//!   ([`LayerMaterial::blend_constant`]; the executor sets no blend constant
//!   yet, so wgpu's 0 is used until it does).
//!
//! Not drawn as the engine does: the
//! constant depth bias (−0.000005 of the D3D9 range: no float-depth
//! equivalent), the per-decal `fade` constant (the material's, 1) and a
//! sprite chosen per decal (the material's is the definition's).

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::geometry::geometry_sampling::quaternion_basis;
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::cluster_partitions::structure_clusters_in_sphere;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_runtime_decals::{
    DecalMesh, DecalPass, DecalSystemDefinition, RuntimeDecalInputs, runtime_decal_test_point,
};
use blam_tags::math::{RealPoint3d, RealVector3d};

use blam_sim::render::render_blend::Gen3Blend;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_states::PassState;
use blam_sim::math::bounds::Aabb;
use blam_sim::math::bounds::IDENTITY_TRANSFORM;
use blam_sim::visibility::visibility_collection::DistanceFade;
use crate::render::render_picking::Picked;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::VertexLayout;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetRef;

use crate::render_methods::render_method_submit::LIT;
use crate::render_methods::render_method_submit::pass_state;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use crate::render::render_transparents::DECAL_BUMP;
use crate::render::render_transparents::DECAL_LIT;
use crate::render::render::FrameSlot;
use crate::render::render::Layer;
use crate::render::render::LayerMaterial;
use crate::render::render::LayerMaterials;
use crate::render::render::LayerOutput;
use crate::render::render::LayerStage;
use crate::render::render::LayerTargets;
use crate::render::render::MethodRef;
use crate::render::render::attribute;
use crate::render::render::pick_kind;
use crate::render::render::push_f32s;

/// The stage entries of the two passes, and of the bump decals' second draw.
pub const DECAL_ALBEDO_ENTRY: EntryName = EntryName("halo3_decal_post_albedo");
pub const DECAL_BUMP_ENTRY: EntryName = EntryName("halo3_decal_bump");
pub const DECAL_LIT_ENTRY: EntryName = EntryName("halo3_decal_post_lighting");

/// The render-method entry a decal draws (`decal_fx` `default_vs/ps`).
pub const DECAL_METHOD_ENTRY: &str = "default";

/// Bytes per decal vertex.
pub const DECAL_VERTEX_BYTES: u32 = 56;

/// `s_world_vertex` on PC (`hlsl_vertex_types_fx:39`), floats, at the
/// semantics' fixed locations.
pub fn decal_layout() -> VertexLayout {
    use crate::render::render_mesh::VertexFormat::Float32x2;
    use crate::render::render_mesh::VertexFormat::Float32x3;
    VertexLayout {
        stride: DECAL_VERTEX_BYTES,
        attributes: vec![
            attribute("POSITION0", Float32x3, 0),
            attribute("TEXCOORD0", Float32x2, 12),
            attribute("NORMAL0", Float32x3, 20),
            attribute("TANGENT0", Float32x3, 32),
            attribute("BINORMAL0", Float32x3, 44),
        ],
    }
}

/// The triangles of a strip with degenerate joins: triangle `i` is
/// `(s[i], s[i+1], s[i+2])`, odd ones turned back so every triangle keeps
/// the strip's winding; a triangle naming one vertex twice is a join.
pub fn strip_triangles(strip: &[u16]) -> Vec<u32> {
    let mut out = Vec::with_capacity(strip.len().saturating_sub(2) * 3);
    for (i, w) in strip.windows(3).enumerate() {
        let (a, b, c) = (u32::from(w[0]), u32::from(w[1]), u32::from(w[2]));
        if a == b || b == c || a == c {
            continue;
        }
        if i % 2 == 0 {
            out.extend_from_slice(&[a, b, c]);
        } else {
            out.extend_from_slice(&[b, a, c]);
        }
    }
    out
}

/// `blend_mode_from_string`'s modes (`e_render_method_blend_mode` order,
/// blam_tags `BLEND_MODES`).
const HALO3_BLENDS: [Gen3Blend; 14] = [
    Gen3Blend::Opaque,
    Gen3Blend::Additive,
    Gen3Blend::Multiply,
    Gen3Blend::AlphaBlend,
    Gen3Blend::DoubleMultiply,
    Gen3Blend::PreMultiplied,
    Gen3Blend::Maximum,
    Gen3Blend::MultiplyAdd,
    Gen3Blend::AddSrcTimesDstAlpha,
    Gen3Blend::AddSrcTimesSrcAlpha,
    Gen3Blend::InvAlphaBlend,
    Gen3Blend::MotionBlurStatic,
    Gen3Blend::MotionBlurInhibit,
    Gen3Blend::AddSrcTimesSrcAlphaAccumAlpha,
];

/// A decal's blend mode by its `blend_mode` option name, as the bake reads
/// it (a prefix match in the table's order, `opaque` when none).
pub fn decal_blend(options: &[(String, String)]) -> Gen3Blend {
    let blend_mode = blam_sim::render_methods::render_method_definitions::RenderMethodCategory::BlendMode.name();
    let name = options.iter().find(|(category, _)| category == blend_mode).map_or("opaque", |(_, option)| option.as_str());
    HALO3_BLENDS[blam_tags::render_method::BlendDialect::Halo3.mode_index(name)]
}

/// The decals' constant bias on the reversed float depth: one wgpu step is
/// `2^(e − 23)` of the fragment's depth, so 8192 steps pull a decal about
/// 0.1% of its distance toward the camera (1 cm at 10 wu). The game's
/// −0.000005 of a fixed 24-bit range has no float equivalent, and the
/// engine-clipped decal triangles are not bit-coplanar with the structure's
/// decompressed positions: without it 45 of 48 guardian cameras saw no
/// decal pixel (measured: 0 → 8192 steps turns them on; 100 does not).
pub const DECAL_FLOAT_BIAS: i32 = 8192;

fn decal_stencil() -> StencilKey {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Equal,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Keep,
    };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 32, write_mask: 0 })
}

/// The `decals` z-mode, stencil mode and cull, with `blend` and `write_mask`.
fn decal_base(blend: [BlendKey; 4], write_mask: [u8; 4]) -> PassState {
    // H3-FERNS diagnostic (tests only): `BABOON_DECAL_BIAS=<constant>,<slope>`
    // replaces the decals' depth bias; `BABOON_DECAL_DEPTH=always` turns
    // their depth test off.
    #[cfg(test)]
    let (bias, depth_compare) = {
        let bias = std::env::var("BABOON_DECAL_BIAS").ok().map_or(DepthBiasKey::new(DECAL_FLOAT_BIAS, 0.5), |v| {
            let (c, s) = v.split_once(',').expect("BABOON_DECAL_BIAS: constant,slope");
            DepthBiasKey::new(c.trim().parse().expect("a constant"), s.trim().parse().expect("a slope"))
        });
        let always = std::env::var("BABOON_DECAL_DEPTH").is_ok_and(|v| v == "always");
        (bias, if always { Some(wgpu::CompareFunction::Always) } else { None })
    };
    #[cfg(not(test))]
    let (bias, depth_compare): (DepthBiasKey, Option<wgpu::CompareFunction>) = (DepthBiasKey::new(DECAL_FLOAT_BIAS, 0.5), None);
    let state = PassState {
        blend,
        depth_write: false,
        stencil: decal_stencil(),
        cull: CullKey::NONE,
        bias,
        write_mask,
        ..PassState::default()
    };
    match depth_compare {
        Some(compare) => PassState { depth_compare: crate::rasterizer::rasterizer_states::CompareKey::new(compare), ..state },
        None => state,
    }
}

/// `_separate_alpha_blend_to_constant`: alpha `src·K + dst·(1 − src.a)`.
pub const TO_CONSTANT: wgpu::BlendComponent = wgpu::BlendComponent {
    src_factor: wgpu::BlendFactor::Constant,
    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
    operation: wgpu::BlendOperation::Add,
};

/// The state a decal's (first) draw is in (module doc).
pub fn decal_state(blend: Gen3Blend, pass: DecalPass, specular_modulate: bool) -> PassState {
    // The method's blend as an object's blended pass takes it.
    let blended = pass_state(LIT, if blend == Gen3Blend::Opaque { Gen3Blend::AlphaBlend } else { blend }, true);
    let mut blend_keys = if blend == Gen3Blend::Opaque { PassState::default().blend } else { blended.blend };
    let rgb = wgpu::ColorWrites::COLOR.bits() as u8;
    let all = wgpu::ColorWrites::ALL.bits() as u8;
    let specular = specular_modulate && pass == DecalPass::PostAlbedo;
    if specular {
        let color = blend_keys[0].state().map_or(wgpu::BlendComponent::REPLACE, |state| state.color);
        blend_keys[0] = BlendKey::new(Some(wgpu::BlendState { color, alpha: TO_CONSTANT }));
    }
    let write_mask = match pass {
        DecalPass::PostAlbedo => [if specular { all } else { rgb }, 0, 0, 0],
        DecalPass::PostStaticLighting => [rgb; 4],
    };
    decal_base(blend_keys, write_mask)
}

/// A bump-modulating decal's second draw: the normal target only, every
/// channel, `alpha_blend`.
pub fn decal_bump_state() -> PassState {
    // `_alpha_blend_alpha_blend`, as an object's blended pass takes it.
    let alpha = pass_state(LIT, Gen3Blend::AlphaBlend, true).blend[0];
    // H3-FERNS diagnostic (tests only): `BABOON_DECAL_BUMP_BLEND=none`
    // writes the bump pass's normal unblended.
    #[cfg(test)]
    let alpha = if std::env::var("BABOON_DECAL_BUMP_BLEND").is_ok_and(|v| v == "none") { BlendKey::NONE } else { alpha };
    decal_base([BlendKey::NONE, alpha, BlendKey::NONE, BlendKey::NONE], [0, wgpu::ColorWrites::ALL.bits() as u8, 0, 0])
}

/// `real_alpha_to_pixel32(multiplier)` as the blend constant: the
/// multiplier through a byte.
pub fn specular_blend_constant(multiplier: f32) -> [f64; 4] {
    let k = f64::from((multiplier.clamp(0.0, 1.0) * 255.0).round()) / 255.0;
    [k; 4]
}

/// A system's distance fade as a scene fade, measured from `center`, the
/// system's primary collision point (E-G's `hit_point`): `(0, 0)` is
/// already E-G's `(10, 15)`; the end is kept past the start. MCC scales the
/// distance by `1 / decal fade distance scale` (throttle +0x1C, MCC
/// `0x1801C0E19`), which `performance_throttles_apply_video_settings_mcc`
/// (`0x1800D862C`) leaves at the tags' 1, so no scale is taken.
pub fn decal_fade(system: &DecalSystemDefinition, center: [f32; 3]) -> FadeRange {
    let (start, end) = system.distance_fade_range;
    let end = end.max(start + 0.0001);
    FadeRange { distance: Some(DistanceFade::LinearFrom { center, begin: start, disappear: end }), ..FadeRange::default() }
}

/// The most clusters a decal system is listed in: MCC halo3.dll's
/// `c_decal_system::collide` asks `structure_clusters_in_sphere` for 6
/// (`0x1801C13DC`); the 360's (Ares `decals.h:56` `k_max_cluster_count`) 4.
pub const DECAL_SYSTEM_MAX_CLUSTERS: usize = 6;

/// The cluster of a decal system's primary collision, as
/// `collision_test_vector` locates it: a structure hit at the last leaf the
/// ray was in (Ares `collisions.cpp:930`), an instance hit at its point
/// (`scenario_location_from_point`, `collisions.cpp:1136`). The ray is
/// E-G's (`origin − 0.01·forward`, one unit along `forward = −M.up`).
fn decal_hit_location(level: &Level, decal: &DecalMesh) -> Option<ClusterReference> {
    if decal.instance.is_some() {
        return level.collision.cluster_at(level.active, decal.hit_point);
    }
    let placed = level.scenario.decals.get(decal.scenario_decal as usize)?;
    let rotation = placed.rotation?;
    let origin = runtime_decal_test_point(placed.position, rotation);
    let up = quaternion_basis(rotation)[2];
    let length = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    let forward = if length > 0.0 { up.map(|v| -v / length) } else { [1.0, 0.0, 0.0] };
    let start = RealPoint3d { x: origin.x - 0.01 * forward[0], y: origin.y - 0.01 * forward[1], z: origin.z - 0.01 * forward[2] };
    let v = RealVector3d { i: forward[0], j: forward[1], k: forward[2] };
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let (bsp, hit) = level
        .collision
        .bsps
        .iter()
        .filter(|b| level.active.contains(b.index))
        .filter_map(|b| b.structure.test_vector(start, v, 1.0, flags).map(|hit| (b, hit)))
        .min_by(|a, b| a.1.t.total_cmp(&b.1.t))?;
    let cluster = bsp.cluster_of_leaf(hit.leaf)?;
    Some(ClusterReference { bsp: bsp.index, cluster })
}

/// The clusters `decal`'s system is listed in (`c_decal_system::collide`,
/// MCC `0x1801C13C6`–`0x1801C1442`): the primary collision's cluster, then
/// every cluster the sphere at the collision point of radius
/// `max(r, r/2)` reaches through the portals, `r` the system's `runtime max
/// radius`, at most [`DECAL_SYSTEM_MAX_CLUSTERS`]. `c_decal_system::submit`
/// (MCC `0x1801C0DEC`, Ares `decals.cpp:2701`) draws the system's decals
/// when any of them is visible, with no frustum test.
pub fn decal_system_clusters(level: &Level, decal: &DecalMesh, radius: f32) -> Vec<(u8, u16)> {
    let fallback = ClusterReference { bsp: decal.bsp, cluster: decal.hit_cluster.unwrap_or(decal.cluster) };
    let start = decal_hit_location(level, decal).unwrap_or(fallback);
    let reached = structure_clusters_in_sphere(&level.portals, start, decal.hit_point, radius.max(0.5 * radius), DECAL_SYSTEM_MAX_CLUSTERS);
    let clusters: Vec<(u8, u16)> = reached.into_iter().map(|c| (c.bsp, c.cluster)).collect();
    if clusters.is_empty() { vec![(start.bsp, start.cluster)] } else { clusters }
}

/// Put the decal instances of `scene` in `span` (the decal layer's, as
/// added) in their systems' clusters ([`decal_system_clusters`]): each
/// instance's own cluster becomes the first, and every cluster is returned
/// as a `(cluster, instance)` listing for the walk's `RegionCluster::whole`,
/// so a decal is drawn when any of its clusters is visible, with no volume
/// test, as `c_decal_system::submit` draws it.
pub fn place_decal_clusters(
    level: &Level,
    decals: &[DecalMesh],
    systems: &RuntimeDecalInputs,
    scene: &mut Scene,
    span: std::ops::Range<u32>,
) -> Vec<((u8, u16), u32)> {
    let mut by_decal: HashMap<u32, Vec<(u8, u16)>> = HashMap::new();
    for decal in decals {
        if by_decal.contains_key(&decal.scenario_decal) {
            continue;
        }
        let Some(system) = systems.system(&decal.definition) else { continue };
        by_decal.insert(decal.scenario_decal, decal_system_clusters(level, decal, system.runtime_max_radius));
    }
    let mut listings = Vec::new();
    for index in span {
        let Some(instance) = scene.instances.get_mut(index as usize) else { continue };
        let Picked::Other(pick_kind::DECAL, scenario_decal) = instance.pick.decode() else { continue };
        let Some(clusters) = by_decal.get(&scenario_decal).filter(|c| !c.is_empty()) else { continue };
        instance.cluster = Some(clusters[0]);
        listings.extend(clusters.iter().map(|&cluster| (cluster, index)));
    }
    listings
}

/// The decal stages: post-albedo decals into the albedo targets, the bump
/// decals' second draw into them, and post-lighting decals into the lit
/// targets.
pub fn decal_stages(targets: &LayerTargets) -> Vec<LayerStage> {
    let stage = |name: &'static str, tags: DrawableTags, entry: EntryName, color: &[TargetRef]| StageDesc {
        name,
        kind: StageKind::Draw,
        targets: targets.set(color),
        clear: None,
        select: Select { tags, pass: PassFilter::All },
        entry,
        // Preplaced decals draw in submit order (E.1.5): the scene order.
        order: DrawOrder::StateSorted,
        state_override: None,
        stencil_reference: 0,
        depth_read_only: false,
        view: None,
        blend_constant: None,
        scissor: None,
    };
    vec![
        LayerStage { slot: FrameSlot::AlbedoDecals, stage: stage("halo3 decals post albedo", DrawableTags::DECAL, DECAL_ALBEDO_ENTRY, targets.albedo.as_slice()) },
        LayerStage { slot: FrameSlot::AlbedoDecals, stage: stage("halo3 decals bump", DECAL_BUMP, DECAL_BUMP_ENTRY, targets.albedo.as_slice()) },
        LayerStage { slot: FrameSlot::StaticLightingDecals, stage: stage("halo3 decals post lighting", DECAL_LIT, DECAL_LIT_ENTRY, targets.lit.as_slice()) },
    ]
}

/// One decal's vertex bytes.
pub fn decal_vertices(mesh: &DecalMesh) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * DECAL_VERTEX_BYTES as usize);
    for v in &mesh.vertices {
        push_f32s(&mut bytes, &[v.position.x, v.position.y, v.position.z, v.texcoord[0], v.texcoord[1]]);
        push_f32s(&mut bytes, &v.normal);
        push_f32s(&mut bytes, &v.tangent);
        push_f32s(&mut bytes, &v.binormal);
    }
    bytes
}

/// [`halo3_decals`] as a layer for the level frame (`decals`: E-H's
/// `Halo3LevelAssembly::decals`; `systems`: the decal systems they name).
pub fn halo3_decals_layer(decals: &[DecalMesh], systems: &RuntimeDecalInputs, materials: &mut dyn LayerMaterials, targets: &LayerTargets) -> Layer {
    let mut scene = Scene::default();
    let output = halo3_decals(&mut scene, decals, systems, materials, targets);
    Layer::from_output("halo3 decals", scene, output, Vec::new())
}

/// Add `decals` (E-H's runtime decal meshes) to `scene`, each its own mesh
/// placed in the cluster it hit, and return the stages that draw them.
pub fn halo3_decals(
    scene: &mut Scene,
    decals: &[DecalMesh],
    systems: &RuntimeDecalInputs,
    materials: &mut dyn LayerMaterials,
    targets: &LayerTargets,
) -> LayerOutput {
    let mut out = LayerOutput::default();
    let layout = decal_layout();
    let layout_id = layout.id();
    let mut made: HashMap<(String, u16), Option<MaterialId>> = HashMap::new();
    let (mut no_system, mut no_material, mut vision_only, mut empty) = (0usize, 0usize, 0usize, 0usize);
    for decal in decals {
        let Some(system) = systems.system(&decal.definition) else {
            no_system += 1;
            continue;
        };
        if system.flags.draws_only_in_vision_mode {
            vision_only += 1;
            continue;
        }
        let Some(definition) = system.decals.get(usize::from(decal.decal_index)) else {
            no_system += 1;
            continue;
        };
        let indices = strip_triangles(&decal.indices);
        if indices.is_empty() {
            empty += 1;
            continue;
        }
        let key = (decal.definition.path.to_ascii_lowercase(), decal.decal_index);
        let material = *made.entry(key).or_insert_with(|| {
            let vertex = if definition.bump_modulate { Halo3Vertex::World } else { Halo3Vertex::FlatWorld };
            let method = MethodRef::Decal { system: &decal.definition.path, decal: decal.decal_index };
            let (inner, inner_entry) = materials.method(&method, vertex, DECAL_METHOD_ENTRY)?;
            let entry = match definition.pass {
                DecalPass::PostAlbedo => DECAL_ALBEDO_ENTRY,
                DecalPass::PostStaticLighting => DECAL_LIT_ENTRY,
            };
            let state = decal_state(decal_blend(&definition.options), definition.pass, definition.specular_modulate);
            let mut passes = LayerMaterial::new(inner, layout_id, entry, state, inner_entry);
            if definition.pass == DecalPass::PostAlbedo {
                if definition.bump_modulate {
                    passes.entries.push((DECAL_BUMP_ENTRY, decal_bump_state()));
                }
                if definition.specular_modulate {
                    passes.blend_constant = Some(specular_blend_constant(definition.specular_multiplier));
                }
            }
            let id = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: Arc::new(passes) });
            Some(id)
        });
        let Some(material) = material else {
            no_material += 1;
            continue;
        };
        let vertices = decal_vertices(decal);
        let bounds = Aabb::from_points(decal.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]));
        out.bytes += (vertices.len() + indices.len() * 4) as u64;
        let count = indices.len() as u32;
        let mesh = MeshId(scene.meshes.len() as u32);
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: layout.clone(),
                vertices: Arc::from(vertices),
                indices: Arc::from(indices),
                parts: vec![MeshPart { index_start: 0, index_count: count, material, kind: PartKind::Opaque, sort: None }],
                streams: Vec::new(),
                bounds,
            },
        });
        let tags = match definition.pass {
            DecalPass::PostAlbedo if definition.bump_modulate => DrawableTags::DECAL.union(DECAL_BUMP),
            DecalPass::PostAlbedo => DrawableTags::DECAL,
            DecalPass::PostStaticLighting => DECAL_LIT,
        };
        scene.instances.push(Instance {
            mesh,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: decal_fade(system, [decal.hit_point.x, decal.hit_point.y, decal.hit_point.z]),
            cluster: Some((decal.bsp, decal.hit_cluster.unwrap_or(decal.cluster))),
            tags,
            pick: PickId::new(pick_kind::DECAL, decal.scenario_decal),
        });
        out.meshes += 1;
        out.instances += 1;
    }
    for (count, why) in [
        (no_system, "had no decal system or decal definition"),
        (no_material, "had no material"),
        (vision_only, "draw only in vision mode"),
        (empty, "had no triangles"),
    ] {
        if count > 0 {
            out.notes.push(format!("decals: {count} {why}"));
        }
    }
    if out.instances > 0 {
        out.stages = decal_stages(targets);
    }
    out
}
