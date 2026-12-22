//! A [`Scene`](crate::render::render_scene::Scene) built from a
//! loaded level. Owned by B-4 (stage 2).
//!
//! Every active BSP's meshes become scene meshes, in BSP then mesh order.
//! Each cluster with a mesh becomes a structure instance (identity
//! transform, its own cluster), and each placed instance of an instance
//! definition becomes an instanced-geometry instance placed by its
//! `real_matrix4x3` (scale, forward, left, up, position). A mesh no cluster
//! or definition names (`geometry_definitions::UNOWNED`) is kept but placed
//! nowhere: the game never draws it. Instances flagged `not for render` (MCC
//! `0x1802807EC`, 1-h3 §2.6) are left out.
//!
//! An instance's cluster is the first cluster whose instance buckets list
//! it (the portal walk's per-cluster lists, 2-h3 §7); with no bucket, the
//! cluster holding its world sphere's centre, located through the level's
//! collision (`LeafLocator`). Halo 3's portal walk admits placed instances
//! only through the buckets; the stored cluster also supplies placement
//! metadata for the other view paths.
//!
//! Vertices are written in [`LEVEL_VERTEX_STRIDE`]-byte records: position,
//! normal and lightmap texcoord, little-endian `f32`s: B-2's
//! `VertexLayout::plain`. Each BSP material is a `PlainMaterial` of its own
//! flat colour.
//!
//! Fades: Halo 3 and ODST instances take `FadeRange::halo3_instance` from
//! their own fade pixels and the scenario BSP reference's default (a tag's
//! 0/0 is the engine's 36/30, `compute_instance_alpha`); Reach and Halo 4
//! fade over the instance's transition distance; Halo CE and Halo 2
//! instances do not fade.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

use blam_sim::geometry::geometry_definitions::LevelMesh;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask};
use blam_tags::game::GameFamily;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_tags::math::{RealMatrix4x3, RealPoint3d};
use blam_tags::render_model::GeometryPartType;

#[cfg(test)]
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::Aabb;
use crate::render::render_instance::DrawableTags;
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
use crate::render::render_mesh::SortPlane;
use crate::render::render_mesh::SortPoint;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_visibility::VisibleSet;

use crate::render::render_debug_structure::{DebugColour, debug_frame, material_colour};
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::render::views::render_player_view::{
    Halo3BuildStats, Halo3LevelState, Halo3MaterialBuilder, Halo3Slot, LevelSource, MaterialAsk, base_layout,
    halo3_frame, halo3_level_state_through, per_vertex_layout, vertex_records,
};
use blam_sim::render::lighting_interface::Halo3Lighting;
use blam_sim::scenario::scenario_level_assembly::Halo3LevelAssembly;
use blam_sim::scenario::scenario_level_assembly_odst::OdstLevelAssembly;
use blam_sim::render::camera_fx_settings::CameraFxLayer;
use crate::render::views::render_player_view::BuiltMethod;
use crate::render::vision_mode_odst::VisrOverlay;
use crate::render::render_stages::{FrameDesc, StageDesc};
use blam_sim::camera::flying_camera::FlyingCamera;
use crate::render::render_plain::PlainMaterial;
use crate::render::screen_postprocess::PostChainOf as _;

#[path = "render_structure_halo3.rs"]
pub(crate) mod halo3_visibility;

/// Bytes per vertex: position (3), normal (3), lightmap texcoord (2).
pub const LEVEL_VERTEX_STRIDE: usize = 32;

/// Where a scene instance came from in the level. A structure instance's
/// [`PickId`] is its index in [`LevelScene::origins`]; a layer's carries
/// its own kind and index (objects `PickId::object`, B-8's kinds 3–6, the
/// rig's 10–12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceOrigin {
    /// A cluster's own mesh.
    Cluster { bsp: BspIndex, cluster: u16 },
    /// A placed instance of an instance definition (`instances[index]`).
    Instance { bsp: BspIndex, index: u16 },
    /// A drawable a composed layer added (`Halo3Part::layers[layer]`):
    /// an object, decal, decorator group, water, patchy fog or the rig's.
    Layer { layer: u16, pick: PickId },
}

/// Where a scene mesh came from: its BSP and its index in that BSP's
/// `LevelGeometry.meshes`, or for a layer's mesh (`layer` set) its index
/// among that layer's meshes (`bsp` 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshOrigin {
    pub bsp: BspIndex,
    pub mesh: u16,
    pub layer: Option<u16>,
}

/// A level's scene and what each part of it came from.
pub struct LevelScene {
    pub scene: Scene,
    /// By scene mesh.
    pub meshes: Vec<MeshOrigin>,
    /// By scene instance (and so by [`PickId`]).
    pub origins: Vec<InstanceOrigin>,
    /// The first scene material of each active BSP, in `level.bsps` order:
    /// a part's material is `material_base[bsp] + its BSP material index`.
    pub material_base: Vec<(BspIndex, u32)>,
    /// Clusters per BSP, for the all-clusters count.
    pub cluster_counts: Vec<(BspIndex, u16)>,
    /// The placed instances each cluster's instance buckets list (scene
    /// instance indices), for B-2's `RegionCluster::instances`.
    pub bucket_instances: HashMap<(BspIndex, u16), Vec<u32>>,
    /// A Halo 3 level's game frame: its materials, state and stages. With
    /// it, [`Self::scene`] holds the Halo 3 meshes and materials (which
    /// answer the debug colourings too), in the same instance order.
    pub halo3: Option<Halo3Part>,
    /// A Reach level's game frame (LV-R).
    pub reach: Option<crate::render::views::render_player_view_reach::ReachPart>,
    /// A Halo 4 level's game frame (H4-B).
    pub halo4: Option<crate::render::views::render_player_view_halo4::Halo4Part>,
    /// A Halo 2 level's game frame (LV-2).
    pub halo2: Option<crate::render::views::render_player_view_halo2::Halo2Part>,
    /// A Halo CE level's game frame (LV-C).
    pub ce: Option<crate::render::views::render_player_view_halo1::CePart>,
    /// The portal walk's door state and object partition (W12).
    pub walk: crate::render::render_visibility::LevelWalk,
    /// The placed objects' cloth, each in a mesh of its own, stepped on the
    /// level's clock (`crate::render::render::advance_level`) and written before each
    /// frame (`effects::cloth`).
    pub cloth: crate::objects::cloth::LevelCloth,
}

/// What the Halo 3 frame adds to a level's scene.
pub struct Halo3Part {
    pub state: Arc<Halo3LevelState>,
    /// Stages layers added, by slot.
    pub stages: Vec<(Halo3Slot, StageDesc)>,
    pub shaders: Vec<ShaderStage>,
    /// Per scene material: its BSP and its index among the BSP's materials.
    pub material_origin: Vec<(BspIndex, u16)>,
    pub stats: Halo3BuildStats,
    /// What did not read (tags, a lightmap block of the wrong size).
    pub warnings: Vec<String>,
    /// What the composed layers update each frame.
    pub frame: crate::render::views::render_player_view::Halo3Frame,
    /// What composing placed and left out.
    pub placed: crate::render::render_objects::PlacedObjects,
    pub notes: Vec<String>,
    /// Layer names, in the order added.
    pub layers: Vec<&'static str>,
    /// The lighting rig (its stages come through `frame.per_view`).
    pub rig: Option<Arc<crate::render::views::render_player_view::LevelRig>>,
    /// An ODST level's additions.
    pub odst: Option<OdstPart>,
    /// Wall time per step of the dressing, in order.
    pub timings: Vec<(&'static str, std::time::Duration)>,
    /// Scene instances each cluster draws whole when visible (the walk's
    /// `RegionCluster::whole`): the decal systems in every cluster they
    /// reach (`effects::decals::level_decals_layer`).
    pub whole_instances: HashMap<(BspIndex, u16), Vec<u32>>,
    pub(crate) cluster_parts: halo3_visibility::ClusterParts,
}

impl LevelScene {
    /// The frame `colour` draws: the Halo 3 frame for a Halo 3 level in
    /// [`DebugColour::Game`], else the debug frame in that colouring (a
    /// level without a game frame shows flat colours for `Game`).
    pub fn frame(&self, colour: DebugColour) -> FrameDesc {
        if let (Some(reach), DebugColour::Game) = (&self.reach, colour) {
            return reach.frame();
        }
        if let (Some(halo4), DebugColour::Game) = (&self.halo4, colour) {
            return halo4.frame_now();
        }
        if let (Some(halo2), DebugColour::Game) = (&self.halo2, colour) {
            return halo2.frame();
        }
        if let (Some(ce), DebugColour::Game) = (&self.ce, colour) {
            return ce.frame();
        }
        match (&self.halo3, colour) {
            (Some(halo3), DebugColour::Game) => {
                let post = halo3.state.view().camera_fx.post_chain();
                let view = halo3.state.frame_view();
                let mut stages = halo3.stages.clone();
                if let Some(view) = &view {
                    for made in &halo3.frame.per_view {
                        stages.extend(made(view));
                    }
                }
                let mut frame = match &halo3.odst {
                    // ODST: the fade stages from the last culled set, VISR
                    // when shown (`odst::frame::odst_frame`).
                    Some(odst) => {
                        use crate::render::views::render_player_view_odst::{OdstFrameExtras, odst_frame};
                        let sets = odst.stipple_sets();
                        let visr = odst.visr.as_ref().filter(|_| odst.visr_shown());
                        let extras = OdstFrameExtras { view: view.as_ref(), stipple: sets.as_ref(), visr };
                        odst_frame(&post, &stages, &halo3.shaders, &extras).0
                    }
                    // Halo 3: the dither its fades test, laid each view and
                    // taken off again under the shadow boxes.
                    None => {
                        use crate::rasterizer::rasterizer_stipple_halo3::{clear_under_shadow_volumes, insert_pattern};
                        let mut frame = halo3_frame(&post, &stages, &halo3.shaders);
                        insert_pattern(&mut frame);
                        clear_under_shadow_volumes(&mut frame);
                        frame
                    }
                };
                halo3.cluster_parts.select(&mut frame);
                // The per-view stages' own targets (the rig's), after the
                // frame's; a frame of another size leaves them out (its
                // stages then report the missing target).
                if let Some((base, targets)) = &halo3.frame.targets
                    && frame.targets.len() == *base as usize
                {
                    frame.targets.extend(targets.iter().cloned());
                }
                frame
            }
            (_, colour) => debug_frame(colour),
        }
    }

    /// The material a pick names, as [`Self::material_base`] numbers it
    /// (the BSP's first material plus its own index): a Halo 3 scene keeps
    /// a material per lighting, numbered otherwise.
    pub fn pick_material(&self, material: MaterialId) -> MaterialId {
        let Some(halo3) = &self.halo3 else { return material };
        let Some(&(bsp, local)) = halo3.material_origin.get(material.0 as usize) else { return material };
        self.material_base
            .iter()
            .find(|(b, _)| *b == bsp)
            .map_or(material, |&(_, base)| MaterialId(base + u32::from(local)))
    }
}

/// The vertex records of `mesh`.
pub fn vertex_bytes(mesh: &LevelMesh) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * LEVEL_VERTEX_STRIDE);
    for v in &mesh.vertices {
        for value in [
            v.position.x,
            v.position.y,
            v.position.z,
            v.normal.i,
            v.normal.j,
            v.normal.k,
            v.lightmap_texcoord.x,
            v.lightmap_texcoord.y,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// Vertex `i`'s position in `vertices`, written by [`vertex_bytes`].
#[cfg(test)]
pub fn vertex_position(vertices: &[u8], i: usize) -> [f32; 3] {
    vertex_position_at(vertices, LEVEL_VERTEX_STRIDE, i)
}

/// Vertex `i`'s position in `desc`, whose layout starts each vertex with
/// its position (the plain and the Halo 3 layouts both do).
pub fn mesh_vertex_position(desc: &MeshDesc, i: usize) -> [f32; 3] {
    vertex_position_at(&desc.vertices, desc.layout.stride.max(12) as usize, i)
}

fn vertex_position_at(vertices: &[u8], stride: usize, i: usize) -> [f32; 3] {
    let at = i * stride;
    std::array::from_fn(|k| {
        let o = at + k * 4;
        vertices.get(o..o + 4).map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    })
}

/// A `real_matrix4x3` as a scene transform: each axis scaled, then moved.
pub fn transform_of(m: &RealMatrix4x3) -> [f32; 12] {
    let s = m.scale;
    [
        m.forward.i * s,
        m.forward.j * s,
        m.forward.k * s,
        m.left.i * s,
        m.left.j * s,
        m.left.k * s,
        m.up.i * s,
        m.up.j * s,
        m.up.k * s,
        m.position.x,
        m.position.y,
        m.position.z,
    ]
}

fn mesh_bounds(mesh: &LevelMesh) -> Aabb {
    Aabb::from_points(mesh.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]))
}

fn mesh_desc(mesh: &LevelMesh, material_base: u32) -> MeshDesc {
    let vertices = vertex_bytes(mesh);
    let parts = mesh
        .parts
        .iter()
        // `part_is_renderable` skips lightmap-only parts (H3 MCC
        // `0x18069eb90`): invisible surfaces kept for the lightmapper.
        .filter(|part| part.part_type != GeometryPartType::LightmapOnly)
        .map(|part| MeshPart {
            index_start: part.index_start,
            index_count: part.index_count,
            material: MaterialId(material_base + u32::from(part.material_index)),
            kind: if part.flags.transparent { PartKind::Transparent } else { PartKind::Opaque },
            sort: part.sort_position.map(|s| SortPoint { position: [s.position.x, s.position.y, s.position.z], farther: 0.0, plane: None }),
        })
        .collect();
    MeshDesc {
        layout: VertexLayout::plain(),
        vertices: Arc::from(vertices),
        indices: Arc::from(mesh.indices.as_slice()),
        parts,
        streams: Vec::new(),
        bounds: mesh_bounds(mesh),
    }
}

/// The scene of `level`, with where each mesh and instance came from.
pub fn build_level_scene(level: &Level) -> LevelScene {
    build_level_scene_inner(level, None)
}

/// The same placement and picking metadata for a builder that replaces all
/// mesh and material arrays before publishing the scene. Keep one bounds
/// entry per source mesh for framing and for the replacement meshes.
pub(crate) fn build_level_scene_for_dressing(level: &Level) -> LevelScene {
    let bounds_only = MeshDesc {
        layout: VertexLayout::default(),
        vertices: Arc::from([]),
        indices: Arc::from([]),
        parts: Vec::new(),
        streams: Vec::new(),
        bounds: Aabb::EMPTY,
    };
    build_level_scene_inner(level, Some(&bounds_only))
}

fn build_level_scene_inner(level: &Level, bounds_only: Option<&MeshDesc>) -> LevelScene {
    let mut scene = Scene::default();
    let mut meshes = Vec::new();
    let mut origins = Vec::new();
    let mut material_base = Vec::new();
    let mut cluster_counts = Vec::new();
    let mut bucket_instances: HashMap<(BspIndex, u16), Vec<u32>> = HashMap::new();
    let mut bounds = Aabb::EMPTY;
    let mut material_count = 0;
    let family = level.scenario.family;
    for bsp in &level.bsps {
        let base_material = material_count as u32;
        material_base.push((bsp.index, base_material));
        cluster_counts.push((bsp.index, bsp.structure.clusters.len() as u16));
        let materials = bsp.structure.materials.len().max(
            bsp.geometry.meshes.iter().flat_map(|m| m.parts.iter()).map(|p| usize::from(p.material_index) + 1).max().unwrap_or(0),
        );
        material_count += materials;
        if bounds_only.is_none() {
            for material in 0..materials {
                let colour = material_colour(base_material + material as u32);
                scene.materials.push(MaterialEntry { passes: Arc::new(PlainMaterial::new(colour)) });
            }
        }
        let first_mesh = scene.meshes.len() as u32;
        for (index, mesh) in bsp.geometry.meshes.iter().enumerate() {
            let desc = match bounds_only {
                Some(empty) => MeshDesc { bounds: mesh_bounds(mesh), ..(*empty).clone() },
                None => mesh_desc(mesh, base_material),
            };
            scene.meshes.push(MeshEntry { desc });
            meshes.push(MeshOrigin { bsp: bsp.index, mesh: index as u16, layer: None });
        }
        let mesh_id = |mesh: u16| (usize::from(mesh) < bsp.geometry.meshes.len()).then(|| MeshId(first_mesh + u32::from(mesh)));
        let mut push = |scene: &mut Scene, instance: Instance, origin: InstanceOrigin| {
            let local = scene.meshes[instance.mesh.0 as usize].desc.bounds;
            bounds = bounds.union(local.transformed(&instance.transform));
            scene.instances.push(Instance { pick: PickId(origins.len() as u32), ..instance });
            origins.push(origin);
        };
        for (c, cluster) in bsp.structure.clusters.iter().enumerate() {
            let Some(mesh) = cluster.mesh.and_then(mesh_id) else { continue };
            let tags = if cluster.flags.is_the_sky { DrawableTags::STRUCTURE.union(DrawableTags::SKY) } else { DrawableTags::STRUCTURE };
            push(
                &mut scene,
                Instance {
                    mesh,
                    transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: Some((bsp.index, c as u16)),
                    tags,
                    pick: PickId(0),
                },
                InstanceOrigin::Cluster { bsp: bsp.index, cluster: c as u16 },
            );
        }
        // An instance's cluster: the first whose buckets list it; every
        // listing cluster reaches it.
        let mut bucket_cluster: Vec<Option<u16>> = vec![None; bsp.structure.instances.len()];
        let mut listed: Vec<(u16, u16)> = Vec::new();
        for (c, cluster) in bsp.structure.clusters.iter().enumerate() {
            for bucket in &cluster.instance_buckets {
                for &i in &bucket.instances {
                    if let Some(slot) = bucket_cluster.get_mut(usize::from(i)) {
                        slot.get_or_insert(c as u16);
                        listed.push((c as u16, i));
                    }
                }
            }
        }
        let default_fade = level
            .scenario
            .bsps
            .get(usize::from(bsp.index))
            .and_then(|b| b.default_instance_fade)
            .unwrap_or((0, 0));
        let mut scene_index_of: HashMap<u16, u32> = HashMap::new();
        for (i, instance) in bsp.structure.instances.iter().enumerate() {
            // `cinema only` (Halo 4 family): the game's per-instance
            // visibility skips it outside a cinematic, and the level view is
            // never one (MCC H2AMP `halo2a_tag_test` 0x140775960; Halo 4 M
            // 0x14077E7D0). Forge skyboxes' `tempcubeshape` is one.
            if instance.flags.not_for_render || instance.flags.cinema_only {
                continue;
            }
            let definition = instance.definition.and_then(|d| bsp.structure.definitions.get(usize::from(d)));
            let Some(mesh) = definition.and_then(|d| d.mesh).or(instance.mesh).and_then(mesh_id) else { continue };
            let cluster = bucket_cluster[i].or_else(|| {
                level
                    .collision
                    .cluster_at(BspMask::single(bsp.index), instance.world_sphere_center)
                    .filter(|c: &ClusterReference| c.bsp == bsp.index)
                    .map(|c| c.cluster)
            });
            push(
                &mut scene,
                Instance {
                    mesh,
                    transform: transform_of(&instance.transform),
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: match family {
                        GameFamily::Halo3 => FadeRange::halo3_instance(instance.fade_pixels, default_fade),
                        // MCC's instance LOD at the tags' usual throttle (1):
                        // the composes put the level's own throttle on.
                        GameFamily::Reach if instance.imposter_transition_distance > 0.0 => FadeRange::transition_lod(
                            instance.imposter_transition_distance,
                            crate::structures::structure_instance_imposters_reach::mcc_instance_lod_modifier(
                                blam_sim::structures::structure_instance_imposters_reach::ImposterRules::Reach,
                                crate::structures::structure_instance_imposters_reach::REACH_TAG_INSTANCE_LOD_MODIFIER,
                            ),
                        ),
                        GameFamily::Halo4 if instance.imposter_transition_distance > 0.0 => FadeRange::transition_lod(
                            instance.imposter_transition_distance,
                            crate::structures::structure_instance_imposters_reach::mcc_instance_lod_modifier(
                                blam_sim::structures::structure_instance_imposters_reach::ImposterRules::Halo4,
                                crate::structures::structure_instance_imposters_reach::HALO4_TAG_IO_FADE_MODIFIER,
                            ),
                        ),
                        _ => FadeRange::default(),
                    },
                    cluster: cluster.map(|c| (bsp.index, c)),
                    tags: DrawableTags::INSTANCE,
                    pick: PickId(0),
                },
                InstanceOrigin::Instance { bsp: bsp.index, index: i as u16 },
            );
            scene_index_of.insert(i as u16, scene.instances.len() as u32 - 1);
        }
        for (c, i) in listed {
            if let Some(&index) = scene_index_of.get(&i) {
                bucket_instances.entry((bsp.index, c)).or_default().push(index);
            }
        }
    }
    scene.bounds = bounds;
    LevelScene { scene, meshes, origins, material_base, cluster_counts, bucket_instances, halo3: None, reach: None, halo4: None, halo2: None, ce: None, walk: Default::default(), cloth: Default::default() }
}

/// The scene of `level`, with Halo 3's game frame when it is a Halo 3 level
/// and `halo3` gives where its tags are and E-H's assembly of it.
pub fn build_level_scene_with(level: &Level, halo3: Option<(&LevelSource, &Halo3LevelAssembly)>) -> LevelScene {
    if let Some((source, assembly)) = halo3
        && level.scenario.game == blam_tags::game::GameId::Halo3
    {
        build_halo3_level_scene_through(level, source, assembly, None, &source.tags())
    } else {
        build_level_scene(level)
    }
}

/// An ODST level's scene: dressed as Halo 3's from O-E's assembly (its
/// Halo 3 part with ODST's object lighting and decorators), its opaque
/// structure materials wrapped in O-B's `OdstEntries` (the `stipple` fade),
/// VISR ready (off), camera fx by ODST's rule each view.
pub fn build_odst_level_scene(level: &Level, source: &LevelSource, odst: &OdstLevelAssembly) -> LevelScene {
    if level.scenario.game == blam_tags::game::GameId::Halo3Odst {
        build_halo3_level_scene_through(level, source, &odst.assembly, Some(odst), &source.tags())
    } else {
        build_level_scene(level)
    }
}

/// Dress the Halo 3 or ODST scene through the provider that assembled it.
pub(crate) fn build_halo3_level_scene_through(
    level: &Level,
    source: &LevelSource,
    assembly: &Halo3LevelAssembly,
    odst: Option<&OdstLevelAssembly>,
    provider: &blam_sim::tag_files::BackendTags,
) -> LevelScene {
    let mut scene = build_level_scene_for_dressing(level);
    dress_halo3(level, &mut scene, source, assembly, odst, provider);
    scene
}

/// What an ODST level adds to its Halo 3 part.
pub struct OdstPart {
    /// VISR as a still view shows it, when the vision mode read.
    pub visr: Option<VisrOverlay>,
    /// The vision mode's `camera fx overlay`, applied while VISR shows.
    pub overlay: Option<CameraFxLayer>,
    /// The panel's VISR toggle (off by default).
    pub show_visr: AtomicBool,
    /// The level view's last culled set, split by fade for the `stipple`
    /// stages when the frame is built ([`Self::set_frame_visible`]).
    visible: RwLock<Option<VisibleSet>>,
    /// Whether the kit has the dither the `stipple` pre-pass reads.
    pub dithers: bool,
    /// Opaque structure materials wrapped in `OdstEntries`.
    pub wrapped: usize,
    /// Wrapping or VISR that did not build, and why.
    pub notes: Vec<String>,
}

impl OdstPart {
    pub fn visr_shown(&self) -> bool {
        self.show_visr.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Show or hide VISR (the panel's toggle).
    pub fn set_visr(&self, on: bool) {
        self.show_visr.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// The next frame's culled set, which the fade stages split. Call it
    /// again whenever the set is corrected after the walk (hidden layers or
    /// types, live edits): those stages draw lists of their own.
    pub fn set_frame_visible(&self, visible: &VisibleSet) {
        *self.visible.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(visible.clone());
    }

    /// The last culled set, split by fade; none before the first walk, nor
    /// in a kit without the dither, where every part draws whole.
    fn stipple_sets(&self) -> Option<crate::rasterizer::rasterizer_stipple_odst::StippleSets> {
        if !self.dithers {
            return None;
        }
        let visible = self.visible.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        visible.as_ref().map(crate::rasterizer::rasterizer_stipple_odst::StippleSets::split)
    }
}

/// Wrap each opaque material of `built` in `OdstEntries`, its pre-pass
/// translated from its method, reading the kit's dither. Returns how many
/// were wrapped, or why the kit fades nothing.
fn odst_wrap(materials: &mut [MaterialEntry], built: &[Option<BuiltMethod>], source: &LevelSource, state: &Arc<Halo3LevelState>, notes: &mut Vec<String>) -> Result<usize, String> {
    use crate::rasterizer::rasterizer_shader_definitions_odst::OdstShaders;
    use crate::rasterizer::rasterizer_stipple_odst::{OdstEntries, level_dither, stipple_passes};
    let dither = level_dither(source)?;
    let mut shaders = OdstShaders::new(&source.host, &source.tag_source());
    let mut wrapped = 0;
    for (entry, method) in materials.iter_mut().zip(built) {
        let Some(method) = method.as_ref().filter(|m| !m.transparent) else { continue };
        match stipple_passes(&mut shaders, &method.definition, &method.options, &method.vertices, method.layout) {
            Ok(passes) => {
                entry.passes = Arc::new(OdstEntries::new(Arc::clone(&entry.passes), passes, dither.clone(), Arc::clone(state)));
                wrapped += 1;
            }
            Err(why) => notes.push(format!("odst stipple: {}: {why}", method.definition.path)),
        }
    }
    Ok(wrapped)
}

/// VISR and its camera fx overlay from O-E's vision mode.
fn odst_visr(source: &LevelSource, odst: &OdstLevelAssembly, notes: &mut Vec<String>) -> (Option<VisrOverlay>, Option<CameraFxLayer>) {
    use blam_sim::scenario::scenario_level_assembly_odst::VisionMode;
    let Some(mode) = &odst.vision_mode else {
        notes.push("odst: no vision mode; VISR cannot show".to_owned());
        return (None, None);
    };
    let overlay = mode.camera_fx_overlay.as_ref().map(|c| CameraFxLayer::from_tag(&c.settings));
    let provider = source.tags();
    let visr = match provider.read_reference(&mode.tag) {
        Ok(tag) => Some(VisrOverlay::still(VisionMode::from_root(tag.root()))),
        Err(error) => {
            notes.push(format!("odst: {}: {error:?}", mode.tag.path));
            None
        }
    };
    (visr, overlay)
}

/// What a part of a Halo 3 mesh draws as: its material, its kind, its
/// sorting point (`mesh_desc`'s rule, water surfaces left to the water
/// layer: `render_cluster_mesh_part` skips them, 1-h3 §2.3) with the
/// record's plane and radius, which `add_element` takes for the plane split
/// (Ares `render_structure.cpp:483, 586`).
fn halo3_renderable_part(part: &blam_tags::render_model::RenderMeshPart) -> bool {
    part.part_type != GeometryPartType::LightmapOnly && !part.flags.is_water_surface
}

fn halo3_parts(mesh: &LevelMesh, mut material: impl FnMut(&blam_tags::render_model::RenderMeshPart) -> u32) -> Vec<MeshPart> {
    mesh.parts
        .iter()
        .filter(|part| halo3_renderable_part(part))
        .map(|part| MeshPart {
            index_start: part.index_start,
            index_count: part.index_count,
            material: MaterialId(material(part)),
            kind: if part.flags.transparent { PartKind::Transparent } else { PartKind::Opaque },
            sort: part.sort_position.map(|s| SortPoint { position: [s.position.x, s.position.y, s.position.z], farther: 0.0, plane: Some(SortPlane { plane: [s.plane.i, s.plane.j, s.plane.k, s.plane.d], radius: s.radius }) }),
        })
        .collect()
}

/// Each Halo 3 structure part's kind by its render method, as
/// `c_structure_renderer::submit_visibility` (MCC `0x18068E860`, Ares
/// `render/render_structure.cpp`) routes cluster and instance parts:
/// `c_render_method::get_is_transparent` (`0x1806917C0`: the method's blend
/// mode is not opaque) sends a part to the transparents' sort and keeps it
/// out of the opaque passes. Halo 3 parts carry no `transparent` flag (only
/// Reach and Halo 4 parts do), so [`halo3_parts`] cannot tell; a method
/// that did not read stays opaque (no pass answers it). `meshes`' part
/// materials index `built` (the builder's request order). Returns how many
/// parts are transparent.
fn halo3_part_kinds(meshes: &mut [MeshEntry], built: &[Option<BuiltMethod>]) -> usize {
    let mut transparent = 0;
    for part in meshes.iter_mut().flat_map(|m| m.desc.parts.iter_mut()) {
        let blended = built.get(part.material.0 as usize).and_then(Option::as_ref).is_some_and(|m| m.transparent);
        part.kind = if blended { PartKind::Transparent } else { PartKind::Opaque };
        transparent += usize::from(blended);
    }
    transparent
}

/// Replace `out`'s meshes and materials with Halo 3's, instance for
/// instance: each cluster's parts lit as `cluster_part_lighting` decides,
/// each placed instance as `instance_lighting` decides, with its own
/// lightmap texcoords (per pixel) or lighting stream (per vertex) where it
/// has them; instances lit alike share one mesh's GPU buffers.
fn dress_halo3(
    level: &Level,
    out: &mut LevelScene,
    source: &LevelSource,
    assembly: &Halo3LevelAssembly,
    odst: Option<&OdstLevelAssembly>,
    provider: &blam_sim::tag_files::BackendTags,
) {
    use blam_sim::scenario::scenario_lightmap::{LightmapRecordKind, cluster_part_lighting, instance_lighting};
    use crate::render_methods::render_method_submit::VertexKind;

    use blam_sim::cubemaps::cubemap::{Halo3Cubemaps, instance_cubemap, structure_part_cubemap};
    let mut timings = Timings::start();
    let mut warnings = Vec::new();
    let mut state = halo3_level_state_through(level, assembly, provider, &mut warnings);
    state.cubemaps = Halo3Cubemaps::new(level);
    {
        let provider = source.tags();
        warnings.extend(state.cubemaps.read_image_counts(&provider));
    }
    state.source = Some(source.clone());
    let state = Arc::new(state);
    timings.step("level state (skies, cubemap counts)");
    let mut builder = Halo3MaterialBuilder::new(&source.host, &source.tag_source(), &source.definitions_root, Arc::clone(&state));
    let game = level.scenario.game;
    let mut meshes: Vec<MeshEntry> = Vec::new();
    let mut mesh_origins: Vec<MeshOrigin> = Vec::new();
    // The base records of each (BSP, mesh), shared by the meshes lit alike.
    type SharedRecords = HashMap<(BspIndex, u16), (Arc<[u8]>, Arc<[u32]>)>;
    let mut shared: SharedRecords = HashMap::new();
    // A shared mesh per (BSP, mesh, lighting).
    let mut shared_meshes: HashMap<(BspIndex, u16, Halo3Lighting), MeshId> = HashMap::new();
    let base_of = |bsp: BspIndex| out.material_base.iter().find(|(b, _)| *b == bsp).map_or(0, |&(_, base)| base);
    let mut instances = std::mem::take(&mut out.scene.instances);
    for (i, instance) in instances.iter_mut().enumerate() {
        let Some(origin) = out.origins.get(i).copied() else { continue };
        let (bsp_index, mesh_index) = match origin {
            // Layer drawables (objects, decals, decorators, water) are built
            // by their layers, not from the structure.
            InstanceOrigin::Layer { .. } => continue,
            InstanceOrigin::Cluster { bsp, cluster } => {
                let Some(b) = level.bsps.iter().find(|b| b.index == bsp) else { continue };
                let Some(mesh) = b.structure.clusters.get(usize::from(cluster)).and_then(|c| c.mesh) else { continue };
                (bsp, mesh)
            }
            InstanceOrigin::Instance { bsp, index } => {
                let Some(b) = level.bsps.iter().find(|b| b.index == bsp) else { continue };
                let info = &b.structure.instances[usize::from(index)];
                let definition = info.definition.and_then(|d| b.structure.definitions.get(usize::from(d)));
                let Some(mesh) = definition.and_then(|d| d.mesh).or(info.mesh) else { continue };
                (bsp, mesh)
            }
        };
        let Some(loaded) = level.bsps.iter().find(|b| b.index == bsp_index) else { continue };
        let Some(mesh) = loaded.geometry.meshes.get(usize::from(mesh_index)) else { continue };
        let lightmap = loaded.lightmap.as_ref();
        let bounds = out.scene.meshes.get(instance.mesh.0 as usize).map_or(Aabb::EMPTY, |m| m.desc.bounds);
        let colour = |material: u16| material_colour(base_of(bsp_index) + u32::from(material));
        let material_ref = |material: u16| loaded.structure.materials.get(usize::from(material));
        let (vertices, indices) = shared
            .entry((bsp_index, mesh_index))
            .or_insert_with(|| (Arc::from(vertex_records(mesh, None, None)), Arc::from(mesh.indices.as_slice())))
            .clone();
        let push = |meshes: &mut Vec<MeshEntry>, origins: &mut Vec<MeshOrigin>, desc: MeshDesc| {
            meshes.push(MeshEntry { desc });
            origins.push(MeshOrigin { bsp: bsp_index, mesh: mesh_index, layer: None });
            MeshId(meshes.len() as u32 - 1)
        };
        match origin {
            InstanceOrigin::Layer { .. } => continue,
            InstanceOrigin::Cluster { cluster, .. } => {
                let record = lightmap.and_then(|l| l.clusters.get(usize::from(cluster)));
                // The MCC-only per-vertex cluster branch: its block, sized to the mesh.
                let per_vertex = record
                    .filter(|r| r.kind == LightmapRecordKind::PerVertex)
                    .and_then(|r| r.pervertex_block)
                    .and_then(|b| lightmap?.per_vertex.get(usize::from(b)))
                    .filter(|b| b.vertex_count() == mesh.vertices.len());
                let parts = halo3_parts(mesh, |part| {
                    let kind = cluster_part_lighting(game, lightmap, usize::from(cluster), part, material_ref(part.material_index));
                    let mut lighting = Halo3Lighting::from_record(kind, None);
                    if lighting == Halo3Lighting::PerVertex && per_vertex.is_none() {
                        lighting = Halo3Lighting::Default;
                    }
                    builder.request(MaterialAsk {
                        bsp: bsp_index,
                        material: part.material_index,
                        method: material_ref(part.material_index),
                        lighting,
                        vertex: VertexKind::World,
                        per_vertex_layout: per_vertex.is_some(),
                        colour: colour(part.material_index),
                    })
                });
                let (layout, vertices) = match per_vertex {
                    Some(block) => (per_vertex_layout(), Arc::from(vertex_records(mesh, None, Some((block, 0))))),
                    None => (base_layout(), vertices),
                };
                instance.mesh = push(&mut meshes, &mut mesh_origins, MeshDesc { layout, vertices, indices, parts, streams: Vec::new(), bounds });
                // `render_cluster_mesh_part`'s cubemap: entry 0 of the cluster's list.
                let lists = level.bsps.iter().position(|b| b.index == bsp_index).and_then(|p| assembly.bsps.get(p)).and_then(|b| b.cubemaps.as_ref());
                instance.cubemap = loaded
                    .structure
                    .clusters
                    .get(usize::from(cluster))
                    .and_then(|info| structure_part_cubemap(lists, info, cluster));
                instance.lighting = match (per_vertex, lightmap) {
                    (Some(_), _) => InstanceLighting::PerVertex { bsp: bsp_index, offset: 0 },
                    (None, Some(_)) => InstanceLighting::PerPixel { bsp: bsp_index },
                    (None, None) => InstanceLighting::None,
                };
            }
            InstanceOrigin::Instance { index, .. } => {
                let index = usize::from(index);
                let record = lightmap.and_then(|l| l.instances.get(index));
                // Its stored `cubemap 0 bitmap index`, as stored.
                instance.cubemap = Some(instance_cubemap(&loaded.structure.instances[index]));
                // PRT streams are not uploaded yet: a PRT instance draws its
                // probe with `static_sh` (`render_mesh_part_default` with no PRT).
                let mut lighting = Halo3Lighting::from_record(instance_lighting(&loaded.structure, lightmap, index), None);
                let mut per_vertex = None;
                let mut uvs = None;
                match lighting {
                    Halo3Lighting::PerVertex => {
                        per_vertex = record
                            .and_then(|r| r.pervertex_block)
                            .and_then(|b| lightmap?.per_vertex.get(usize::from(b)))
                            .filter(|b| b.vertex_count() == mesh.vertices.len());
                        if per_vertex.is_none() {
                            warnings.push(format!("BSP {bsp_index} instance {index}: per-vertex block missing or of another size"));
                            lighting = Halo3Lighting::Default;
                        }
                    }
                    Halo3Lighting::PerPixel => {
                        uvs = loaded.structure.instances[index]
                            .lightmap_texcoord_block
                            .and_then(|b| lightmap?.per_instance_uvs.get(usize::from(b)))
                            .filter(|u| u.uvs.len() == mesh.vertices.len());
                        if uvs.is_none() {
                            lighting = Halo3Lighting::Default;
                        }
                    }
                    _ => {}
                }
                let probe = record.and_then(|r| r.probe_block).and_then(|k| {
                    let base = state.probe_bases.iter().find(|(b, _)| *b == bsp_index)?.1;
                    Some(base + u32::from(k))
                });
                let parts = halo3_parts(mesh, |part| {
                    builder.request(MaterialAsk {
                        bsp: bsp_index,
                        material: part.material_index,
                        method: material_ref(part.material_index),
                        lighting,
                        vertex: VertexKind::Rigid,
                        per_vertex_layout: per_vertex.is_some(),
                        colour: colour(part.material_index),
                    })
                });
                instance.mesh = match (per_vertex, uvs) {
                    (Some(block), _) => {
                        let vertices = Arc::from(vertex_records(mesh, None, Some((block, 0))));
                        push(&mut meshes, &mut mesh_origins, MeshDesc { layout: per_vertex_layout(), vertices, indices, parts, streams: Vec::new(), bounds })
                    }
                    (None, Some(uvs)) => {
                        let vertices = Arc::from(vertex_records(mesh, Some(&uvs.uvs), None));
                        push(&mut meshes, &mut mesh_origins, MeshDesc { layout: base_layout(), vertices, indices, parts, streams: Vec::new(), bounds })
                    }
                    (None, None) => *shared_meshes.entry((bsp_index, mesh_index, lighting)).or_insert_with(|| {
                        push(&mut meshes, &mut mesh_origins, MeshDesc { layout: base_layout(), vertices, indices, parts, streams: Vec::new(), bounds })
                    }),
                };
                instance.lighting = match lighting {
                    Halo3Lighting::PerPixel => InstanceLighting::PerPixel { bsp: bsp_index },
                    Halo3Lighting::PerVertex => InstanceLighting::PerVertex { bsp: bsp_index, offset: 0 },
                    Halo3Lighting::Probe | Halo3Lighting::Prt(_) => probe.map_or(InstanceLighting::None, InstanceLighting::Probe),
                    Halo3Lighting::Default => InstanceLighting::None,
                };
            }
        }
    }
    let material_origin = builder.origins();
    timings.step("structure meshes and material requests");
    let (mut materials, mut shaders, stats, built) = builder.finish_with_methods();
    halo3_part_kinds(&mut meshes, &built);
    timings.step("structure materials (methods read, passes translated)");
    let odst = odst.map(|odst| {
        let mut notes = Vec::new();
        let wrapped = odst_wrap(&mut materials, &built, source, &state, &mut notes);
        let dithers = wrapped.is_ok();
        let wrapped = wrapped.unwrap_or_else(|why| {
            notes.push(format!("odst: {why}"));
            0
        });
        timings.step("odst stipple passes");
        let (visr, overlay) = odst_visr(source, odst, &mut notes);
        OdstPart { visr, overlay, show_visr: AtomicBool::new(false), visible: RwLock::new(None), dithers, wrapped, notes }
    });
    out.scene.instances = instances;
    out.scene.meshes = meshes;
    out.meshes = mesh_origins;
    out.scene.materials = materials;
    // The objects and B-8's layers after the structure: instance indices of
    // the structure (picking, buckets) stay as they are.
    let mut composed_scene = crate::render::views::render_player_view::Halo3Scene {
        scene: std::mem::take(&mut out.scene),
        ..Default::default()
    };
    let mut composed = crate::render::views::render_player_view::compose_halo3_layers_through(level, assembly, source, &state, &mut composed_scene, provider);
    timings.extend(&composed.timings);
    out.scene = composed_scene.scene;
    let mut whole_instances: HashMap<(BspIndex, u16), Vec<u32>> = HashMap::new();
    for &(cluster, instance) in &composed.whole {
        whole_instances.entry(cluster).or_default().push(instance);
    }
    // The placed cloth, stepped on the level's clock (`effects::cloth`):
    // Halo 3's records, the node indices 56 bytes in.
    out.cloth = crate::objects::cloth::LevelCloth::of_placed(&source.host,
        &source.tag_source(),
        source.game,
        &composed.placed.cloth,
        &out.scene,
        u64::from(crate::rasterizer::rasterizer_vertex_definitions::SKINNED_STRIDE),
        56,
        |spare, _| Box::new(move |vertices, _| crate::render::views::object_view::skinned_vertices(vertices, spare)),
        &mut composed.notes,
    );
    // Name every layer instance and mesh, so the origins cover the scene
    // (picking names layer drawables by them).
    name_layers(out, &composed_scene.spans);
    // Each stage hashed once (LOAD-PERF D), in the same order as before.
    let mut kept: std::collections::HashSet<_> = shaders.iter().map(ShaderStage::id).collect();
    for stage in composed_scene.shaders.into_iter().chain(composed.shaders) {
        if kept.insert(stage.id()) {
            shaders.push(stage);
        }
    }
    let cluster_parts = halo3_visibility::ClusterParts::read(level, source, &out.origins);
    timings.step("cluster part MOPPs");
    out.halo3 = Some(Halo3Part {
        state,
        stages: composed_scene.stages,
        shaders,
        material_origin,
        stats,
        warnings,
        frame: composed.frame,
        placed: composed.placed,
        notes: composed.notes,
        layers: composed_scene.layers,
        rig: composed.rig,
        odst,
        timings: timings.done(),
        whole_instances,
        cluster_parts,
    });
}

/// Wall time per load step, for the gates' reports.
pub struct Timings {
    last: std::time::Instant,
    steps: Vec<(&'static str, std::time::Duration)>,
}

impl Timings {
    pub fn start() -> Self {
        Self { last: std::time::Instant::now(), steps: Vec::new() }
    }

    /// Close the step `name` (the time since the last).
    pub fn step(&mut self, name: &'static str) {
        let now = std::time::Instant::now();
        self.steps.push((name, now - self.last));
        self.last = now;
    }

    /// Steps timed elsewhere, taking their time as this one's.
    pub fn extend(&mut self, steps: &[(&'static str, std::time::Duration)]) {
        self.steps.extend_from_slice(steps);
        self.last = std::time::Instant::now();
    }

    pub fn done(self) -> Vec<(&'static str, std::time::Duration)> {
        self.steps
    }
}

/// Extend `out`'s origins over the layers `spans` place (each span's
/// instances and meshes follow the ones already named).
fn name_layers(out: &mut LevelScene, spans: &[crate::render::views::render_player_view::LayerSpan]) {
    for (layer, span) in spans.iter().enumerate() {
        let layer = u16::try_from(layer).unwrap_or(u16::MAX);
        for i in span.instances.clone() {
            if out.origins.len() == i as usize {
                let pick = out.scene.instances[i as usize].pick;
                out.origins.push(InstanceOrigin::Layer { layer, pick });
            }
        }
        for (local, m) in span.meshes.clone().enumerate() {
            if out.meshes.len() == m as usize {
                out.meshes.push(MeshOrigin { bsp: 0, mesh: u16::try_from(local).unwrap_or(u16::MAX), layer: Some(layer) });
            }
        }
    }
}

/// The camera a level view starts with. Sapien's own initial camera is
/// editor persistence (`map_editor_camera_point`, 5-h2-visibility-sapien,
/// not read), so the view frames the drawn structure instead: B-2's
/// `FlyingCamera::framing` over the bounds of every non-sky structure
/// instance, else the scene's. Outside the level, Halo CE and Halo 2 walk
/// no clusters until the camera enters one (the engine's rule); Halo 3 on
/// start from the first active BSP's last or first cluster.
pub fn starting_camera(scene: &Scene) -> FlyingCamera {
    let structure = scene
        .instances
        .iter()
        .filter(|i| i.tags.intersects(DrawableTags::STRUCTURE) && !i.tags.intersects(DrawableTags::SKY))
        .map(|i| scene.meshes[i.mesh.0 as usize].desc.bounds.transformed(&i.transform))
        .fold(Aabb::EMPTY, Aabb::union);
    let bounds = if structure.is_empty() { scene.bounds } else { structure };
    let bounds = if bounds.is_empty() { Aabb { min: [-1.0; 3], max: [1.0; 3] } } else { bounds };
    aim_at_bounds(&bounds)
}

/// A camera above and off `bounds`, far enough that the sphere holding them
/// fits the vertical field of view, aimed at their centre (yaw and pitch
/// from its position to the centre), with a speed that crosses them in
/// about eight seconds.
pub fn aim_at_bounds(bounds: &Aabb) -> FlyingCamera {
    use blam_sim::camera::flying_camera::FLYING_CAMERA_FOV_Y;
    let centre = bounds.center();
    let radius = bounds.radius().max(1.0);
    let distance = radius / (FLYING_CAMERA_FOV_Y * 0.5).sin();
    // From the south-west, a little above.
    let (yaw, pitch) = (std::f32::consts::FRAC_PI_4, -0.35_f32);
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let position = [centre[0] - cy * cp * distance, centre[1] - sy * cp * distance, centre[2] - sp * distance];
    let to = [centre[0] - position[0], centre[1] - position[1], centre[2] - position[2]];
    let length = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt().max(f32::MIN_POSITIVE);
    FlyingCamera {
        position: point3d(position),
        yaw: to[1].atan2(to[0]),
        pitch: (to[2] / length).clamp(-1.0, 1.0).asin(),
        fov_y: FLYING_CAMERA_FOV_Y,
        speed: radius / 4.0,
    }
}

/// A scene point as the engine's.
pub fn point3d(p: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: p[0], y: p[1], z: p[2] }
}

// ---------------------------------------------------------------------------
// Instance-range replacement (P3-C)

/// Drawables built apart from a scene (one object by a single-object
/// builder): instance mesh ids index [`Self::meshes`], and each mesh's part
/// material ids index [`Self::materials`].
#[derive(Default)]
pub struct SceneParts {
    pub meshes: Vec<MeshEntry>,
    pub materials: Vec<MaterialEntry>,
    pub instances: Vec<Instance>,
    /// The instances' motions ([`Scene::moving`]), by index in
    /// [`Self::instances`].
    pub moving: std::collections::HashMap<u32, Arc<dyn crate::render::render_scene::InstanceMotion>>,
}

/// What [`replace_instances`] did: the instances it retired (kept in
/// place, drawn by nothing) and where the new ones went.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplacedInstances {
    pub retired: Vec<u32>,
    pub added: std::ops::Range<u32>,
}

/// Replace instances `retired` of `scene` with `parts`, without moving any
/// other instance: every index the level's walk, picking and placement
/// index hold stays valid. The retired instances stay where they are with
/// no tags (no stage selects them; the object partition and the placement
/// index's boxes skip them) and the caller drops them from the visible
/// set; `parts`' meshes and materials are appended with their ids rebased,
/// then its instances with their motions.
pub fn replace_instances(scene: &mut Scene, retired: &[u32], parts: SceneParts) -> ReplacedInstances {
    let mut kept = Vec::with_capacity(retired.len());
    for &i in retired {
        if let Some(instance) = scene.instances.get_mut(i as usize) {
            instance.tags = DrawableTags(0);
            kept.push(i);
        }
    }
    let mesh_base = scene.meshes.len() as u32;
    let material_base = scene.materials.len() as u32;
    scene.materials.extend(parts.materials);
    for mut mesh in parts.meshes {
        for part in &mut mesh.desc.parts {
            part.material = MaterialId(material_base + part.material.0);
        }
        scene.meshes.push(mesh);
    }
    let start = scene.instances.len() as u32;
    scene.moving.extend(parts.moving.into_iter().map(|(local, motion)| (start + local, motion)));
    for instance in parts.instances {
        let instance = Instance { mesh: MeshId(mesh_base + instance.mesh.0), ..instance };
        if let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) {
            scene.bounds = scene.bounds.union(mesh.desc.bounds.transformed(&instance.transform));
        }
        scene.instances.push(instance);
    }
    ReplacedInstances { retired: kept, added: start..scene.instances.len() as u32 }
}

/// A one-triangle mesh owned by `owner`, with one part of `material` and
/// `part_type`, moved `offset` along x: for tests here and in picking.
#[cfg(test)]
pub(crate) fn test_triangle(
    owner: blam_sim::geometry::geometry_definitions::MeshOwner,
    material: u16,
    offset: f32,
    part_type: GeometryPartType,
) -> LevelMesh {
    use blam_tags::render_model::{RenderMesh, RenderMeshPart, RenderVertex};
    use blam_tags::math::{RealPoint2d, RealVector3d};
    let v = |x: f32, y: f32| RenderVertex {
        position: RealPoint3d { x: x + offset, y, z: 0.0 },
        normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        lightmap_texcoord: RealPoint2d { x, y },
        ..Default::default()
    };
    LevelMesh {
        mesh: RenderMesh {
            vertices: vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0)],
            indices: vec![0, 1, 2],
            parts: vec![RenderMeshPart { material_index: material, index_start: 0, index_count: 3, part_type, sort_position: None, flags: Default::default() }],
            ..Default::default()
        },
        owner,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::geometry::geometry_definitions::MeshOwner;
    use blam_tags::math::RealVector3d;

    fn triangle(owner: MeshOwner, material: u16, offset: f32) -> LevelMesh {
        test_triangle(owner, material, offset, GeometryPartType::OpaqueNonShadowing)
    }

    /// The set published last is the one the fade stages split, so what a
    /// hidden type or a live edit changed after the walk reaches them.
    #[test]
    fn odst_fade_stages_follow_the_visible_set_published_last() {
        let part = |dithers| OdstPart { visr: None, overlay: None, show_visr: AtomicBool::new(false), visible: RwLock::new(None), dithers, wrapped: 0, notes: Vec::new() };
        let set = |instances| VisibleSet { instances, objects: Vec::new() };
        let odst = part(true);
        assert!(odst.stipple_sets().is_none(), "nothing walked yet");
        let walked = set(vec![(0, 1.0), (1, 0.4), (2, 0.4)]);
        odst.set_frame_visible(&walked);
        let sets = odst.stipple_sets().expect("the walk's");
        assert_eq!((sets.whole.instances, sets.faded.instances), (vec![(0, 1.0)], vec![(1, 0.4), (2, 0.4)]));
        // 1's type hidden, 2 moved near and 3 appended by an edit.
        odst.set_frame_visible(&set(vec![(0, 1.0), (2, 1.0), (3, 0.6)]));
        let sets = odst.stipple_sets().expect("the corrected set");
        assert_eq!((sets.whole.instances, sets.faded.instances), (vec![(0, 1.0), (2, 1.0)], vec![(3, 0.6)]));
        // Without the dither no pre-pass draws, so nothing may leave the
        // ordinary stages.
        let plain = part(false);
        plain.set_frame_visible(&walked);
        assert!(plain.stipple_sets().is_none());
    }

    #[test]
    fn lightmap_only_parts_are_not_drawn() {
        let mesh = test_triangle(MeshOwner::Cluster(0), 0, 0.0, GeometryPartType::LightmapOnly);
        assert!(mesh_desc(&mesh, 0).parts.is_empty());
        assert_eq!(mesh_desc(&triangle(MeshOwner::Cluster(0), 0, 0.0), 0).parts.len(), 1);
    }

    #[test]
    fn vertices_round_trip_through_their_records() {
        let mesh = triangle(MeshOwner::Cluster(0), 0, 5.0);
        let bytes = vertex_bytes(&mesh);
        assert_eq!(bytes.len(), 3 * LEVEL_VERTEX_STRIDE);
        assert_eq!(vertex_position(&bytes, 1), [6.0, 0.0, 0.0]);
        assert_eq!(vertex_position(&bytes, 2), [5.0, 1.0, 0.0]);
    }

    #[test]
    fn dressing_seed_keeps_structure_metadata_without_plain_draw_payloads() {
        use blam_sim::geometry::geometry_definitions::{GeometrySource, LevelGeometry};
        use blam_sim::scenario::scenario::scenario_load;
        use blam_sim::scenario::scenario_zone_sets::BspSelection;
        use blam_sim::scenario::scenario_zone_state::LoadedBsp;
        use blam_sim::structures::structures::{ClusterFlagsByName, InstanceBucket, InstanceInfo, StructureClusterInfo, structure_bsp_read};
        use blam_sim::tag_files::BackendTags;
        use blam_tags::{TagFile, game::GameId};

        let game = GameId::Halo3;
        let definitions = blam_tags::test_kits::definitions_root().join("halo3_mcc");
        let tags = BackendTags::documents_only(game).with_document(
            "scenario", "seed", TagFile::new(definitions.join("scenario.json")).unwrap(),
        );
        let sbsp = TagFile::new(definitions.join("scenario_structure_bsp.json")).unwrap();
        let mut structure = structure_bsp_read(&sbsp, game).unwrap();
        structure.clusters = vec![
            StructureClusterInfo {
                mesh: Some(0),
                instance_buckets: vec![InstanceBucket { instances: vec![0, 1, 99], ..Default::default() }],
                ..Default::default()
            },
            StructureClusterInfo { mesh: Some(99), ..Default::default() },
            StructureClusterInfo { mesh: Some(1), ..Default::default() },
        ];
        structure.instances = vec![
            InstanceInfo {
                mesh: Some(0),
                transform: RealMatrix4x3 {
                    scale: 1.0,
                    forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
                    left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
                    up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
                    position: point3d([10.0, 0.0, 0.0]),
                },
                fade_pixels: (4, 2),
                ..Default::default()
            },
            InstanceInfo { mesh: Some(99), ..Default::default() },
        ];
        let mut sky = structure_bsp_read(&sbsp, game).unwrap();
        sky.clusters.push(StructureClusterInfo {
            mesh: Some(0),
            flags: ClusterFlagsByName { is_the_sky: true, ..Default::default() },
            ..Default::default()
        });
        let bsp = |index, structure, meshes| LoadedBsp {
            index, structure, geometry: LevelGeometry { source: GeometrySource::Structure, meshes },
            lightmap: None, prefabs: None, instance_groups: None,
        };
        let level = Level {
            scenario: scenario_load(&tags, "seed").unwrap(),
            active: BspMask(0b101),
            bsps: vec![
                bsp(0, structure, vec![
                    triangle(MeshOwner::Cluster(0), 2, 0.0),
                    LevelMesh::default(),
                    test_triangle(MeshOwner::Cluster(0), 5, 50.0, GeometryPartType::LightmapOnly),
                ]),
                bsp(2, sky, vec![triangle(MeshOwner::Cluster(0), 1, -100.0)]),
            ],
            collision: Default::default(),
            portals: Default::default(),
            objects: Vec::new(),
            selection: BspSelection::SingleBsp(0),
            warnings: Vec::new(),
            stats: Default::default(),
        };
        let plain = build_level_scene_with(&level, None);
        let seed = build_level_scene_for_dressing(&level);
        assert_eq!(seed.material_base, [(0, 0), (2, 6)], "even an unused lightmap-only part counts toward the next base");
        assert_eq!(seed.material_base, plain.material_base);
        assert_eq!(seed.cluster_counts, plain.cluster_counts);
        assert_eq!(seed.origins, plain.origins);
        assert_eq!(seed.meshes, plain.meshes);
        assert_eq!(seed.bucket_instances, plain.bucket_instances);
        assert_eq!(seed.bucket_instances[&(0, 0)], [2], "invalid placements do not get scene IDs");
        assert_eq!(seed.scene.instances.len(), 4);
        for (seed, plain) in seed.scene.instances.iter().zip(&plain.scene.instances) {
            assert_eq!((seed.mesh, seed.pick, seed.cluster, seed.tags), (plain.mesh, plain.pick, plain.cluster, plain.tags));
            assert_eq!((seed.transform, seed.fade, seed.lighting, seed.cubemap), (plain.transform, plain.fade, plain.lighting, plain.cubemap));
        }
        assert_eq!(seed.scene.bounds, plain.scene.bounds);
        let frame = |scene: &Scene| {
            let camera = starting_camera(scene);
            (camera.position.to_array(), camera.forward())
        };
        assert_eq!(frame(&seed.scene), frame(&plain.scene));
        assert_eq!(seed.scene.meshes[1].desc.bounds, Aabb::EMPTY);
        for (seed, plain) in seed.scene.meshes.iter().zip(&plain.scene.meshes) {
            assert_eq!(seed.desc.bounds, plain.desc.bounds);
            assert!(seed.desc.vertices.is_empty() && seed.desc.indices.is_empty() && seed.desc.parts.is_empty());
        }
        assert!(seed.scene.materials.is_empty());
        assert_eq!(plain.scene.materials.len(), 8);
        assert_eq!(plain.scene.meshes[3].desc.parts[0].material, MaterialId(7));
        assert_eq!(plain.scene.meshes[0].desc.indices.as_ref(), [0, 1, 2]);
        assert_eq!(plain.scene.meshes[0].desc.vertices.len(), 3 * LEVEL_VERTEX_STRIDE);
    }

    /// Follow a converted BSP all the way to a draw record. There is no
    /// lightmap BSP from which the renderer could recover substitute meshes.
    #[test]
    fn halo2_cluster_triangles_reach_the_halo3_frame_without_a_lightmap() {
        use blam_sim::geometry::geometry_definitions::{GeometrySource, level_geometry_read_with};
        use blam_sim::scenario::scenario::scenario_load;
        use blam_sim::scenario::scenario_zone_sets::BspSelection;
        use blam_sim::scenario::scenario_zone_state::LoadedBsp;
        use blam_sim::structures::structures::structure_bsp_read;
        use blam_sim::tag_files::BackendTags;
        use blam_tags::TagFile;
        use blam_tags::convert::{ConversionOptions, analyze, read_tag_for_conversion};
        use blam_tags::game::GameId;
        use blam_tags::render_model::read_h2_render_vertex;
        use crate::render::render::plan_frame;
        use crate::render::render_plain::{PlainColour, plain_frame};
        use crate::render::render_stages::TargetFormats;

        let Some(kit) = blam_tags::test_kits::game_kit_tags(GameId::Halo2) else { return };
        let definitions = blam_tags::test_kits::definitions_root();
        let tags = BackendTags::documents_only(GameId::Halo3).with_document(
            "scenario", "converted", TagFile::new(definitions.join("halo3_mcc/scenario.json")).unwrap(),
        );
        let frame = plain_frame(PlainColour::Material, false);
        for (name, count) in [("soccer", 1), ("example", 4), ("elongation", 42)] {
            let file = kit.join(format!("scenarios/multi/{name}/{name}.scenario_structure_bsp"));
            let original = read_tag_for_conversion(&file, Some("halo2_mcc"), Some(&definitions), u32::from_be_bytes(*b"sbsp")).unwrap();
            let draft = analyze(&original, "halo2_mcc", "halo3_mcc", &definitions, None, &ConversionOptions::default()).unwrap();
            let target = TagFile::read_from_bytes(&draft.tag.write_to_bytes().unwrap()).unwrap();
            let structure = structure_bsp_read(&target, GameId::Halo3).expect("read target metadata");
            let geometry = level_geometry_read_with(&target, &structure, None).expect("read target geometry");
            assert_eq!(geometry.source, GeometrySource::Structure);
            assert_eq!(structure.clusters.len(), count);
            for (i, cluster) in structure.clusters.iter().enumerate() {
                let mesh = &geometry.meshes[usize::from(cluster.mesh.expect("cluster mesh"))];
                assert_eq!(mesh.owner, MeshOwner::Cluster(i as u16));
            }
            for (i, definition) in structure.definitions.iter().enumerate() {
                let mesh = &geometry.meshes[usize::from(definition.mesh.expect("instance mesh"))];
                assert_eq!(mesh.owner, MeshOwner::InstanceDefinition(i as u16));
            }
            let level = Level {
                scenario: scenario_load(&tags, "converted").unwrap(),
                active: BspMask::single(0),
                bsps: vec![LoadedBsp { index: 0, structure, geometry, lightmap: None, prefabs: None, instance_groups: None }],
                collision: Default::default(),
                portals: Default::default(),
                objects: Vec::new(),
                selection: BspSelection::SingleBsp(0),
                warnings: Vec::new(),
                stats: Default::default(),
            };
            let scene = build_level_scene(&level);
            let visible = VisibleSet {
                instances: (0..scene.origins.len() as u32).map(|i| (i, 1.0)).collect(),
                objects: Vec::new(),
            };
            let view = starting_camera(&scene.scene).view([640, 360]);
            let plan = plan_frame(&frame, &scene.scene, &visible, &view, &TargetFormats::scene(&frame));
            assert_eq!((plan.layout_mismatches, plan.parts_without_pass), (0, 0));
            let batches = &plan.stages[frame.stages.iter().position(|s| s.name == "unlit colour").unwrap()].batches;
            assert!(!batches.is_empty(), "{name} drew no opaque parts");
            let cluster_draws: Vec<_> = batches.iter().filter(|b| matches!(scene.origins[b.instance as usize], InstanceOrigin::Cluster { .. })).collect();
            assert!(!cluster_draws.is_empty(), "{name} has no cluster draw");
            eprintln!("{name}: {count} clusters, {} cluster draws, {} opaque batches without a lightmap", cluster_draws.len(), batches.len());
            if name == "soccer" {
                let draw = cluster_draws[0];
                let mesh = &scene.scene.meshes[draw.mesh.0 as usize].desc;
                assert_eq!(mesh.indices.len(), 1584);
                assert_eq!(mesh.vertices.len(), 909 * LEVEL_VERTEX_STRIDE);
                let section = original.root().descend("clusters[0]/cluster data[0]/section").unwrap();
                let indices = section.field("strip indices").unwrap().as_block().unwrap();
                let vertices = section.field("raw vertices").unwrap().as_block().unwrap();
                let part = &mesh.parts[draw.part as usize];
                assert!(part.index_count >= 3);
                let start = part.index_start as usize;
                for (i, &id) in mesh.indices[start..start+3].iter().enumerate() {
                    assert_eq!(i128::from(id), indices.element(start+i).unwrap().read_int_any("index").unwrap());
                    let vertex = read_h2_render_vertex(&vertices.element(id as usize).unwrap());
                    assert_eq!(mesh_vertex_position(mesh, id as usize), vertex.position.to_array());
                }
            }
        }
    }

    #[test]
    fn an_instance_matrix_scales_each_axis_then_moves() {
        let m = RealMatrix4x3 {
            scale: 2.0,
            forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            left: RealVector3d { i: -1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d { x: 10.0, y: 0.0, z: 3.0 },
        };
        let t = transform_of(&m);
        // Forward is +y: a point 1 forward lands 2 along y from the origin.
        assert_eq!(transform_point(&t, [1.0, 0.0, 0.0]), [10.0, 2.0, 3.0]);
        assert_eq!(transform_point(&t, [0.0, 1.0, 0.0]), [8.0, 0.0, 3.0]);
    }

    #[test]
    fn the_starting_camera_looks_at_the_structure_from_outside() {
        let mesh = triangle(MeshOwner::Cluster(0), 0, 0.0);
        let entry = MeshEntry { desc: mesh_desc(&mesh, 0) };
        let at = |t: [f32; 3], tags| Instance {
            mesh: MeshId(0),
            transform: blam_tags::math::matrix_math::translation(t),
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: Some((0, 0)),
            tags,
            pick: PickId(0),
        };
        let scene = Scene {
            meshes: vec![entry],
            instances: vec![at([100.0, 0.0, 0.0], DrawableTags::STRUCTURE), at([-900.0, 0.0, 0.0], DrawableTags::STRUCTURE.union(DrawableTags::SKY))],
            ..Default::default()
        };
        let camera = starting_camera(&scene);
        // The structure's centre and its whole sphere are inside the view.
        let view = camera.view([320, 200]);
        let frustum = view.frustum();
        let centre = blam_tags::math::real_math::BoundingSphere { center: [100.5, 0.5, 0.0], radius: 0.0 };
        assert_eq!(
            blam_tags::math::real_math::sphere_test(&frustum, &centre),
            blam_tags::math::real_math::SphereTest::Inside
        );
        let whole = blam_tags::math::real_math::BoundingSphere { radius: 0.7, ..centre };
        assert_eq!(
            blam_tags::math::real_math::sphere_test(&frustum, &whole),
            blam_tags::math::real_math::SphereTest::Inside
        );
        // A camera turned away must not see it: the check can disagree.
        let away = FlyingCamera { yaw: camera.yaw + std::f32::consts::PI, ..camera };
        assert_eq!(
            blam_tags::math::real_math::sphere_test(&away.view([320, 200]).frustum(), &centre),
            blam_tags::math::real_math::SphereTest::Outside
        );
        let p = [camera.position.x, camera.position.y, camera.position.z];
        let to: [f32; 3] = std::array::from_fn(|i| [100.5, 0.5, 0.0][i] - p[i]);
        let f = camera.forward();
        let length = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt();
        // It faces the structure, not the sky far behind it.
        assert!((to[0] * f[0] + to[1] * f[1] + to[2] * f[2]) / length > 0.9);
        assert!(length < 50.0, "framed on the structure's bounds, not the sky's");
    }

    /// Replacing an object's instances keeps every other index: the retired
    /// ones stay with no tags, the new ones come after, their mesh and
    /// material ids rebased; a replacement of nothing adds without retiring
    /// (the control).
    #[test]
    fn replacing_instances_appends_and_retires_in_place() {
        use crate::render::render_scene::InstanceMotion;
        struct Still;
        impl InstanceMotion for Still {
            fn transform_at(&self, _time: f32) -> Option<[f32; 12]> {
                Some(blam_tags::math::matrix_math::IDENTITY_TRANSFORM)
            }
        }
        let mesh = triangle(MeshOwner::Cluster(0), 0, 0.0);
        let instance = |mesh: u32, pick: PickId| Instance {
            mesh: MeshId(mesh),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick,
        };
        let mut scene = Scene {
            meshes: vec![MeshEntry { desc: mesh_desc(&mesh, 0) }, MeshEntry { desc: mesh_desc(&mesh, 1) }],
            materials: vec![
                MaterialEntry { passes: Arc::new(PlainMaterial::new([1.0, 0.0, 0.0, 1.0])) },
                MaterialEntry { passes: Arc::new(PlainMaterial::new([0.0, 1.0, 0.0, 1.0])) },
            ],
            instances: vec![instance(0, PickId::object(0)), instance(1, PickId::object(1)), instance(0, PickId::object(0))],
            ..Default::default()
        };
        let parts = SceneParts {
            meshes: vec![MeshEntry { desc: mesh_desc(&mesh, 0) }],
            materials: vec![MaterialEntry { passes: Arc::new(PlainMaterial::new([0.0, 0.0, 1.0, 1.0])) }],
            instances: vec![instance(0, PickId::object(0))],
            moving: [(0, Arc::new(Still) as Arc<dyn InstanceMotion>)].into(),
        };
        let replaced = replace_instances(&mut scene, &[0, 2, 99], parts);
        assert_eq!(replaced, ReplacedInstances { retired: vec![0, 2], added: 3..4 });
        assert_eq!(scene.moving.keys().copied().collect::<Vec<_>>(), [3], "its motion comes along");
        assert_eq!(scene.instances.len(), 4);
        assert_eq!(scene.instances[0].tags, DrawableTags(0));
        assert_eq!(scene.instances[2].tags, DrawableTags(0));
        assert_eq!(scene.instances[1].tags, DrawableTags::OBJECT, "the other object's instance is untouched");
        assert_eq!(scene.instances[1].mesh, MeshId(1));
        assert_eq!(scene.instances[3].mesh, MeshId(2), "the new mesh follows the scene's two");
        assert_eq!(scene.meshes[2].desc.parts[0].material, MaterialId(2), "its material follows the scene's two");
        assert_eq!(scene.materials.len(), 3);
        let again = replace_instances(&mut scene, &[], SceneParts::default());
        assert_eq!(again, ReplacedInstances { retired: vec![], added: 4..4 });
    }

    #[test]
    fn mesh_parts_name_their_bsp_material() {
        let mesh = triangle(MeshOwner::Cluster(0), 3, 0.0);
        let desc = mesh_desc(&mesh, 10);
        assert_eq!(desc.parts[0].material, MaterialId(13));
        assert_eq!(desc.bounds.max, [1.0, 1.0, 0.0]);
    }
}
