//! The loaded level: the active zone set's BSPs read and assembled, with
//! collision, the portal graph and the objects created (Ares
//! `scenario/scenario_zone_state.cpp`). Package E-A, stage 2.
//!
//! [`level_load`] does what Sapien does on open, in this order:
//!
//! 1. the scenario with its resources or children merged, its zone sets run
//!    through the editor's postprocess, and Sapien's first selection (zone
//!    set 0; Halo CE and Halo 2 BSP 0);
//! 2. each active BSP: its collision, its structure (Halo 4: its prefabs
//!    merged and its instance groups rebuilt), its geometry (the lightmap's
//!    copy where the lightmap is valid), its lightmap records, each sbsp
//!    parsed once;
//! 3. the portal graph of the active BSPs with the zone set's stored PVS, its
//!    audio clusters and attached skies rebuilt where the PVS is stale, the
//!    `audio_cluster` flags located through the level's collision;
//! 4. the placements' bounding spheres from their definitions, the tools'
//!    attach pass (`can attach to bsp flags`, skies' `active on bsps`), and
//!    the objects Sapien creates for the active BSPs.
//!
//! The parsed sbsp tags are held until the portal graph is built (it reads
//! every active BSP's portals and seams together), then dropped.

use std::collections::HashMap;
use std::time::Instant;

use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::game::GameId;
use blam_tags::math::{RealPlane3d, RealPoint3d};
use blam_tags::{TagFile, TagStruct};

use crate::geometry::geometry_definitions::{LevelGeometry, level_geometry_read_with};
use crate::objects::object_placement::{CreatedObject, CreationOptions, ObjectType, object_placement_attach, objects_create_from_scenario};
use crate::physics::collision_bsp::CollisionBspModel;
use crate::physics::collisions::{BspCollision, LevelCollision};
use crate::physics::havok_environment_halo4::{HavokEnvironment, HavokGroupFilter, QsTransform};
use crate::scenario::scenario::{ScenarioError, ScenarioModel, scenario_load};
use crate::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily};
use crate::scenario::scenario_lightmap::{LightmapBsp, ScenarioLightmapInfo, lightmap_bsp_read, lightmap_bsp_validity, scenario_lightmap_read};
use crate::scenario::scenario_pvs::{CutsceneFlagInput, PvsRepairInputs, StoredZoneSetPvs, scenario_zone_set_pvs_repair_with, stored_zone_set_pvs};
use crate::scenario::scenario_zone_sets::{BspSelection, ZoneSetMode, active_bsps, sapien_initial_selection, scenario_postprocess_zone_sets};
use crate::structures::structure_instance_groups_halo4::{InstanceGroups, structure_instance_groups_build_halo4};
use crate::structures::structure_prefabs_halo4::{PrefabReferenceOutcome, StructurePrefabMerge, prefab_geometry_append_halo4, structure_bsp_prefab_merge_halo4};
use crate::structures::structures::{StructureBspModel, StructureError, structure_bsp_read, tag_ref_field};
use crate::structures::structures_halo1::structure_bsp_read_halo1;
use crate::structures::structures_halo2::structure_bsp_read_halo2;
use crate::tag_files::{TagLoadError, TagProvider, TagRef};
use crate::visibility::visibility_collection::{PortalGraph, portal_graph_build_with};

/// A level ready to draw and query, owned and `Send`.
#[derive(Debug)]
pub struct Level {
    pub scenario: ScenarioModel,
    pub active: BspMask,
    pub bsps: Vec<LoadedBsp>,
    pub collision: LevelCollision,
    pub portals: PortalGraph,
    pub objects: Vec<CreatedObject>,
    /// What the load selected (Sapien's first selection unless given).
    pub selection: BspSelection,
    /// What the load could not use (a BSP or lightmap tag that would not
    /// read, a collision that would not decode).
    pub warnings: Vec<String>,
    pub stats: LevelStats,
}

/// One active BSP.
#[derive(Debug)]
pub struct LoadedBsp {
    pub index: BspIndex,
    pub structure: StructureBspModel,
    pub geometry: LevelGeometry,
    /// The lightmap records: Halo CE's and Halo 2's from their readers; from
    /// Halo 3 on, the `Lbsp` when it is valid for this structure.
    pub lightmap: Option<LightmapBsp>,
    /// Halo 4: the prefab merge's record (`structure` already holds the
    /// merged instances, meshes and materials); `None` for the other games.
    pub prefabs: Option<StructurePrefabMerge>,
    /// Halo 4: the instance groups rebuilt over the merged instances (the
    /// loose tags' are stale), when the merge ran; the stored ones are
    /// `structure_instance_groups_read_halo4` of the sbsp.
    pub instance_groups: Option<InstanceGroups>,
}

/// How long each step took and how much it read.
#[derive(Debug, Clone, Default)]
pub struct LevelStats {
    /// `(step, milliseconds)`, in load order.
    pub steps: Vec<(&'static str, f64)>,
    /// Tags read through the provider.
    pub tags_read: usize,
    /// Distinct object definitions read for their bounding spheres.
    pub definitions_read: usize,
}

impl LevelStats {
    fn step(&mut self, name: &'static str, since: &mut Instant) {
        self.steps.push((name, since.elapsed().as_secs_f64() * 1000.0));
        *since = Instant::now();
    }

    /// The whole load, in milliseconds.
    pub fn total_ms(&self) -> f64 {
        self.steps.iter().map(|(_, ms)| ms).sum()
    }
}

/// Why a level couldn't be loaded.
#[derive(Debug, Clone)]
pub enum LevelError {
    Scenario(ScenarioError),
    Structure(StructureError),
}

impl From<ScenarioError> for LevelError {
    fn from(e: ScenarioError) -> Self {
        LevelError::Scenario(e)
    }
}

impl From<StructureError> for LevelError {
    fn from(e: StructureError) -> Self {
        LevelError::Structure(e)
    }
}

// A level is built on a worker and handed back.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<Level>();
};

/// A provider that counts its reads.
struct Counting<'a> {
    inner: &'a mut dyn TagProvider,
    reads: usize,
}

impl TagProvider for Counting<'_> {
    fn game(&self) -> GameId {
        self.inner.game()
    }

    fn read_tag(&mut self, group: &str, path: &str) -> Result<TagFile, TagLoadError> {
        self.reads += 1;
        self.inner.read_tag(group, path)
    }

    fn read_tag_shared(&mut self, group: &str, path: &str) -> Result<std::sync::Arc<TagFile>, TagLoadError> {
        self.reads += 1;
        self.inner.read_tag_shared(group, path)
    }
}

/// The level of `scenario` for `sel` (Sapien's initial selection when
/// `None`), each tag read once and dropped.
pub fn level_load(p: &mut dyn TagProvider, scenario: &str, sel: Option<BspSelection>, o: &CreationOptions) -> Result<Level, LevelError> {
    let mut p = Counting { inner: p, reads: 0 };
    let mut stats = LevelStats::default();
    let mut warnings = Vec::new();
    let mut clock = Instant::now();

    // 1. The scenario and the selection.
    let mut m = scenario_load(&mut p, scenario)?;
    scenario_postprocess_zone_sets(&mut m, ZoneSetMode::Editor);
    let selection = sel.unwrap_or_else(|| sapien_initial_selection(&m));
    let active = active_bsps(&m, selection);
    let game = m.game;
    let gen3 = matches!(m.family, LevelFamily::Halo3 | LevelFamily::Reach | LevelFamily::Halo4);
    stats.step("scenario", &mut clock);

    // 2. Each active BSP.
    let lightmaps = if gen3 {
        match m.lightmap.as_ref().map(|r| p.read_tag_shared(&r.group, &r.path)) {
            Some(Ok(t)) => scenario_lightmap_read(&t, game),
            Some(Err(e)) => {
                warnings.push(format!("scenario lightmap: {e}"));
                ScenarioLightmapInfo::default()
            }
            None => ScenarioLightmapInfo::default(),
        }
    } else {
        ScenarioLightmapInfo::default()
    };
    let mut collision = LevelCollision::new();
    let mut bsps = Vec::new();
    let mut sbsp_tags: Vec<(BspIndex, std::sync::Arc<TagFile>)> = Vec::new();
    for b in active.iter() {
        let Some(r) = m.bsps.get(b as usize).and_then(|x| x.structure.clone()) else { continue };
        let tag = match p.read_tag_shared(&r.group, &r.path) {
            Ok(t) => t,
            Err(e) => {
                warnings.push(format!("bsp {b} {}: {e}", r.path));
                continue;
            }
        };
        // The collision first: Halo 4's prefab merge places each prefab
        // instance in clusters through it. Decoded once, then kept.
        let mut bsp_collision = BspCollision::from_structure_bsp(b, tag.root(), game);
        let structure_collision = bsp_collision.as_ref().ok().map(|c| &c.structure);
        bsps.push(read_bsp(&mut p, &m, b, &tag, structure_collision, &lightmaps, &mut warnings)?);
        // Halo 4: the prefabs' Havok shapes join the BSP's environment.
        if let (Ok(c), Some(merge)) = (bsp_collision.as_mut(), bsps.last().and_then(|l| l.prefabs.as_ref())) {
            let w = halo4_add_prefab_havok(&mut p, merge, &mut c.instances.havok);
            warnings.extend(w.into_iter().map(|w| format!("bsp {b} prefab havok: {w}")));
        }
        match bsp_collision {
            Ok(c) => collision.insert(c),
            Err(e) => warnings.push(format!("bsp {b} collision: {e}")),
        }
        sbsp_tags.push((b, tag));
    }
    if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
        collision.havok_filter = halo4_havok_group_filter(&mut p, &mut warnings);
        for b in &collision.bsps {
            if let Some(e) = &b.instances.havok_error {
                warnings.push(format!("bsp {}: {e}", b.index));
            }
        }
    }
    stats.step("bsps", &mut clock);

    // 3. The portal graph, with the zone set's stored PVS repaired where stale.
    // The zone set's stored PVS (Halo 3 on), in the visibility package's form.
    let stored: Option<StoredZoneSetPvs> = match selection {
        BspSelection::ZoneSet(z) => stored_zone_set_pvs(&m, z),
        BspSelection::SingleBsp(_) => None,
    };
    let seams = match m.structure_seams.as_ref().map(|r| p.read_tag_shared(&r.group, &r.path)) {
        Some(Ok(t)) => Some(t),
        Some(Err(e)) => {
            warnings.push(format!("structure seams: {e}"));
            None
        }
        None => None,
    };
    let mut portals = {
        let no_planes: &[RealPlane3d] = &[];
        let inputs: Vec<(BspIndex, TagStruct<'_>, &[RealPlane3d])> = sbsp_tags
            .iter()
            .map(|(b, t)| (*b, t.root(), collision.bsp(*b).map_or(no_planes, |c| c.structure.planes.as_slice())))
            .collect();
        portal_graph_build_with(game, &inputs, stored.as_ref(), seams.as_deref())
    };
    if let Some(stored) = stored {
        let inputs = PvsRepairInputs {
            game: Some(game),
            stored: Some(stored),
            cutscene_flags: m.cutscene_flags.iter().map(|f| CutsceneFlagInput { name: f.name.clone(), position: f.position }).collect(),
            sky_count: m.skies.len(),
            default_skies: active
                .iter()
                .map(|b| (b, m.bsps.get(b as usize).and_then(|x| x.default_sky).and_then(|s| i16::try_from(s).ok())))
                .collect(),
        };
        scenario_zone_set_pvs_repair_with(&inputs, &portals, Some(&collision)).apply(&mut portals);
    }
    drop(sbsp_tags);
    drop(seams);
    stats.step("portals", &mut clock);

    // 4. Placements: bounds, the attach pass, the objects.
    if gen3 {
        stats.definitions_read = read_placement_bounds(&mut p, &mut m);
    } else if m.family == LevelFamily::Halo1 {
        stats.definitions_read = read_halo1_placement_bounds(&mut p, &mut m);
    }
    let cluster_skies: Vec<(BspIndex, Vec<Option<i16>>)> =
        bsps.iter().map(|b: &LoadedBsp| (b.index, b.structure.clusters.iter().map(|c| c.sky).collect())).collect();
    object_placement_attach(&mut m, active, &cluster_skies, &collision);
    let objects = objects_create_from_scenario(&m, active, o, &collision);
    stats.step("objects", &mut clock);
    stats.tags_read = p.reads;

    Ok(Level { scenario: m, active, bsps, collision, portals, objects, selection, warnings, stats })
}

/// Halo 4's Havok group filter: the globals' `havok collision filter` tag
/// (what `sub_1406D55B0` in Sapien reads through the global `hcfd` tag).
fn halo4_havok_group_filter(p: &mut dyn TagProvider, warnings: &mut Vec<String>) -> Option<HavokGroupFilter> {
    let globals = match p.read_tag_shared("globals", "globals\\globals") {
        Ok(t) => t,
        Err(e) => {
            warnings.push(format!("globals: {e} (no Havok collision filter: Halo 4 rays meet the structure BSP)"));
            return None;
        }
    };
    let Some(r) = tag_ref_field(&globals.root(), "havok collision filter") else {
        warnings.push("globals: no havok collision filter (Halo 4 rays meet the structure BSP)".into());
        return None;
    };
    drop(globals);
    match p.read_tag_shared(&r.group, &r.path) {
        Ok(t) => HavokGroupFilter::from_tag(t.root()),
        Err(e) => {
            warnings.push(format!("havok collision filter {}: {e}", r.path));
            None
        }
    }
}

/// Each merged prefab reference's Havok shapes placed in `env`
/// (`PrefabBuilder::AddExternalReferencesToBSP` → `AddHavokDataToBSP` /
/// `AddHavokInstanceToBSP`, Sapien M `0x14057E470` → `0x14057FAE0` /
/// `0x1405806B0`): skipped when the reference's `instance flags Mask` and
/// `override flags` both set `render only` (bit 1, M `0x14057F214`); placed
/// by the reference's composed matrix with `userData` the level's instance
/// count before its instances were appended (M `0x14057F347`, `+0x274`).
/// Each prefab BSP's blobs are read once.
fn halo4_add_prefab_havok(p: &mut dyn TagProvider, merge: &StructurePrefabMerge, env: &mut HavokEnvironment) -> Vec<String> {
    let mut warnings = Vec::new();
    let mut palette: HashMap<u16, Option<usize>> = HashMap::new();
    for r in &merge.references {
        let PrefabReferenceOutcome::Merged { prefab_bsp, first_instance, .. } = r.outcome else { continue };
        if r.flags_mask & 2 != 0 && r.override_flags & 2 != 0 {
            continue;
        }
        let slot = *palette.entry(prefab_bsp).or_insert_with(|| {
            let bsp = &merge.prefab_bsps.get(usize::from(prefab_bsp))?.bsp;
            let tag = match p.read_tag_shared(&bsp.group, &bsp.path) {
                Ok(t) => t,
                Err(e) => {
                    warnings.push(format!("{}: {e}", bsp.path));
                    return None;
                }
            };
            match HavokEnvironment::from_structure_bsp(tag.root()) {
                Ok(h) => {
                    env.prefabs.push(h.compounds);
                    Some(env.prefabs.len() - 1)
                }
                Err(e) => {
                    warnings.push(format!("{}: {e}", bsp.path));
                    None
                }
            }
        });
        let Some(slot) = slot else { continue };
        let m = &r.transform;
        let t = QsTransform::from_matrix(
            m.scale,
            [m.forward.i, m.forward.j, m.forward.k],
            [m.left.i, m.left.j, m.left.k],
            [m.up.i, m.up.j, m.up.k],
            [m.position.x, m.position.y, m.position.z],
        );
        env.place_prefab(slot, t, first_instance);
    }
    warnings
}

/// One active BSP's structure, geometry and lightmap, by family.
fn read_bsp(
    p: &mut dyn TagProvider,
    m: &ScenarioModel,
    b: BspIndex,
    sbsp: &TagFile,
    collision: Option<&CollisionBspModel>,
    lightmaps: &ScenarioLightmapInfo,
    warnings: &mut Vec<String>,
) -> Result<LoadedBsp, StructureError> {
    let game = m.game;
    match m.family {
        LevelFamily::Halo1 => {
            let (mut structure, geometry, lightmap) = structure_bsp_read_halo1(sbsp)?;
            structure.bsp_index = Some(b);
            Ok(LoadedBsp { index: b, structure, geometry, lightmap: Some(lightmap), prefabs: None, instance_groups: None })
        }
        LevelFamily::Halo2 => {
            // The BSP's `structure lightmap` (`scenario_structure_lightmap`).
            let ltmp = read_optional(p, m.bsps.get(b as usize).and_then(|x| x.lightmap.as_ref()), warnings);
            let (mut structure, geometry, lightmap) = structure_bsp_read_halo2(sbsp, ltmp.as_deref())?;
            structure.bsp_index = Some(b);
            Ok(LoadedBsp { index: b, structure, geometry, lightmap: Some(lightmap), prefabs: None, instance_groups: None })
        }
        _ => {
            let mut structure = structure_bsp_read(sbsp, game)?;
            structure.bsp_index = Some(b);
            // Halo 4: the prefab merge, then the instance groups over every
            // instance, as the sbsp's load runs them (M `0x14015AD40`); the
            // lightmap's validity below sees the merged counts.
            let prefabs = (m.family == LevelFamily::Halo4).then(|| structure_bsp_prefab_merge_halo4(p, sbsp, &mut structure, collision));
            if let Some(merge) = &prefabs {
                warnings.extend(merge.warnings.iter().map(|w| format!("bsp {b} prefabs: {w}")));
            }
            let instance_groups = prefabs.as_ref().filter(|merge| merge.ran).map(|merge| structure_instance_groups_build_halo4(&mut structure, merge));
            // The `Lbsp` of the scenario lightmap's per-pixel set at the BSP's
            // index; Halo 3 and ODST fall back to the per-vertex set.
            let mut lbsp = read_optional(p, lightmaps.per_pixel.get(b as usize).and_then(Option::as_ref), warnings);
            let valid = |l: &std::sync::Arc<TagFile>| lightmap_bsp_validity(&structure, l).any_valid(game);
            if matches!(game, GameId::Halo3 | GameId::Halo3Odst)
                && !lbsp.as_ref().is_some_and(valid)
                && let Some(pv) = read_optional(p, lightmaps.per_vertex.get(b as usize).and_then(Option::as_ref), warnings)
            {
                lbsp = Some(pv);
            }
            if let Some(l) = &lbsp
                && l.root().read_int_any("bsp reference index").is_some_and(|i| i != i128::from(b))
            {
                warnings.push(format!("bsp {b}: its lightmap names another bsp reference index"));
            }
            let mut geometry = level_geometry_read_with(sbsp, &structure, lbsp.as_deref())?;
            // Drawn from the structure's own geometry, the prefab meshes come
            // from their prefab BSPs.
            if let Some(merge) = &prefabs {
                warnings.extend(prefab_geometry_append_halo4(p, merge, &mut geometry).into_iter().map(|w| format!("bsp {b} prefab geometry: {w}")));
            }
            let lightmap = match &lbsp {
                Some(l) if valid(l) => match lightmap_bsp_read(l, game) {
                    Ok(x) => Some(x),
                    Err(e) => {
                        warnings.push(format!("bsp {b} lightmap: {e}"));
                        None
                    }
                },
                _ => None,
            };
            Ok(LoadedBsp { index: b, structure, geometry, lightmap, prefabs, instance_groups })
        }
    }
}

fn read_optional(p: &mut dyn TagProvider, r: Option<&TagRef>, warnings: &mut Vec<String>) -> Option<std::sync::Arc<TagFile>> {
    let r = r?;
    match p.read_tag_shared(&r.group, &r.path) {
        Ok(t) => Some(t),
        Err(e) => {
            warnings.push(format!("{} {}: {e}", r.group, r.path));
            None
        }
    }
}

/// Every placement's definition's `bounding offset` and `bounding radius`
/// (the object struct's, reached through the type's parent structs), each
/// definition read once; returns how many were read. The tools' attach pass
/// tests this sphere (T `0x140D23F40`; the render model's node-0 default
/// matrix it also composes is not applied).
fn read_placement_bounds(p: &mut dyn TagProvider, m: &mut ScenarioModel) -> usize {
    let mut cache: HashMap<(String, String), Option<(RealPoint3d, f32)>> = HashMap::new();
    for placement in &mut m.placements {
        let Some(def) = &placement.definition else { continue };
        let key = (def.group.clone(), def.path.to_ascii_lowercase());
        let bounds = *cache.entry(key).or_insert_with(|| {
            let tag = p.read_tag_shared(&def.group, &def.path).ok()?;
            let bounds = object_bounds(tag.root(), 0)?;
            // Reach, Halo 4 and Halo 2 Anniversary fill a radius <= 0 (and the offset) from the
            // model's runtime sphere at load (`object_postprocess`, Reach X
            // 0x82CADB08, M 0x140D88C20): kit tags store 0.
            if bounds.1 <= 0.0 && matches!(p.game(), GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
                let (offset, radius) = crate::objects::object_definitions_reach::object_postprocess_bounding_sphere(p, &tag.root());
                return Some((offset, radius));
            }
            // Halo 3 and ODST fill them from the model's `model object
            // data[0]` (the object group's postprocess, H3 S `0x1409AB180`).
            if bounds.1 <= 0.0 && matches!(p.game(), GameId::Halo3 | GameId::Halo3Odst) {
                return Some(halo3_model_object_bounds(p, &tag.root()).unwrap_or(bounds));
            }
            Some(bounds)
        });
        placement.bounds = bounds;
    }
    cache.len()
}

/// Halo CE: the definition `bounding offset` and `bounding radius` of the
/// scenery and light fixture placements, the two types whose BSP test
/// falls back to the offset (`halo1_bsps`); each definition read once;
/// returns how many were read. The others keep `None`.
fn read_halo1_placement_bounds(p: &mut dyn TagProvider, m: &mut ScenarioModel) -> usize {
    let mut cache: HashMap<(String, String), Option<(RealPoint3d, f32)>> = HashMap::new();
    for placement in &mut m.placements {
        if !matches!(placement.kind, ObjectType::Scenery | ObjectType::LightFixture) {
            continue;
        }
        let Some(def) = &placement.definition else { continue };
        let key = (def.group.clone(), def.path.to_ascii_lowercase());
        placement.bounds = *cache.entry(key).or_insert_with(|| object_bounds(p.read_tag_shared(&def.group, &def.path).ok()?.root(), 0));
    }
    cache.len()
}

/// Halo 3's object postprocess for a definition whose `bounding radius` is
/// 0 or less (H3 MCC Sapien `0x1409AB180`; kit tags such as Deadlock's
/// chain-link gates store 0): the radius and offset of its model's `model
/// object data[0]`, the offset carried through the render model's first
/// node's inverse matrix when the element's `type` is `user defined` or
/// `auto generated` (`type - 1 <= 1`). `None` without a model or element
/// (the definition keeps its own).
pub fn halo3_model_object_bounds(p: &mut dyn TagProvider, definition: &TagStruct<'_>) -> Option<(RealPoint3d, f32)> {
    use crate::objects::object_definitions_reach::{matrix4x3_transform_point, render_model_node0_inverse};
    let object = crate::geometry::geometry_sampling::object_struct(*definition, 0)?;
    let model_ref = crate::structures::structures::tag_ref_field(&object, "model")?;
    let model = p.read_tag_shared(&model_ref.group, &model_ref.path).ok()?;
    let root = model.root();
    let data = root.field("model object data")?.as_block()?.iter().next()?;
    let mut offset = data.read_point3d("offset");
    let radius = data.read_real("radius").unwrap_or(0.0);
    let kind = data.read_enum_name("type").map(|n| n.split('#').next().unwrap_or("").trim().to_ascii_lowercase());
    if matches!(kind.as_deref(), Some("user defined" | "auto generated"))
        && let Some(render) = crate::structures::structures::tag_ref_field(&root, "render model")
        && let Ok(render) = p.read_tag_shared(&render.group, &render.path)
        && let Some(inverse) = render_model_node0_inverse(&render.root())
    {
        offset = matrix4x3_transform_point(&inverse, offset);
    }
    Some((offset, radius))
}

/// The object struct's bounding sphere: in `s`, or in its first struct field
/// (`scenery` → `object`, `biped` → `unit` → `object`).
fn object_bounds(s: TagStruct<'_>, depth: u32) -> Option<(RealPoint3d, f32)> {
    if let Some(r) = s.read_real("bounding radius") {
        return Some((s.read_point3d("bounding offset"), r));
    }
    if depth >= 4 {
        return None;
    }
    let inner = s.fields().find(|f| f.field_type() == TagFieldType::Struct)?.as_struct()?;
    object_bounds(inner, depth + 1)
}
