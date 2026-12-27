//! The runtime forms of the structures, their meshes and their lightmaps, over
//! every level of every kit: a census of clusters, instances, parts and how
//! each part is lit, per BSP and per kit, with the gates of the build design
//! (§1.3, "Structure") and, for each, a case that must disagree.
//!
//! Every BSP a kit scenario references is read once, alone, in a job of its
//! own: its tags and forms are dropped before the next. A counting allocator
//! measures each BSP's peak (the parsed structure and lightmap tags, the
//! structure, the meshes and the lightmap records together) beside the two
//! files' size, which shows the readers never decode a BSP whole into
//! generated structs: a parsed tag alone peaks at 7–14 times its file size (01
//! §inventory), so a reader that decoded the vertex blocks into structs would
//! show many times more.
//!
//! Kits from `BLAM_TEST_HCEEK`, `BLAM_TEST_H2EK`, `BLAM_TEST_H3EK`,
//! `BLAM_TEST_ODSTEK`, `BLAM_TEST_HREK`, `BLAM_TEST_H4EK` (kit roots),
//! through `blam_tags::test_kits::kit_tags`. The census tests take a lock so
//! the allocator's peak belongs to one BSP at a time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use blam_sim::geometry::geometry_definitions::{GeometrySource, LevelGeometry, UNOWNED, level_geometry};
use blam_sim::scenario::scenario_lightmap::{
    LightmapBsp, LightmapRecordKind, LightmapValidity, PerVertexEncoding, cluster_part_lighting, instance_lighting, lightmap_bsp_validity,
    scenario_lightmap_read,
};
use blam_sim::structures::structure_prefabs_halo4::structure_prefab_merge_halo4;
use blam_sim::structures::structures::{StructureBspModel, StructureError, StructureOwn};
use blam_sim::structures::structures_halo1::Halo1ReadStats;
use blam_sim::tag_files::{TagKit, TagLoadError, Tags};
use blam_tags::game::GameId;
use blam_tags::render_geometry::GeometryMesh;
use blam_tags::render_model::RenderMeshPart;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags::{TagKey, TagStruct};
use blam_tags_definitions::runtime::TagReference;

// ---------------------------------------------------------------------------
// Peak memory.

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed) + new_size - layout.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// One census at a time, so a peak belongs to one BSP.
static SERIAL: Mutex<()> = Mutex::new(());

/// Bytes allocated above what was live when it started.
struct PeakMeter(usize);

impl PeakMeter {
    fn start() -> Self {
        let now = CURRENT.load(Ordering::Relaxed);
        PEAK.store(now, Ordering::Relaxed);
        PeakMeter(now)
    }
    fn peak(&self) -> usize {
        PEAK.load(Ordering::Relaxed).saturating_sub(self.0)
    }
}

const MB: f64 = 1024.0 * 1024.0;

// ---------------------------------------------------------------------------
// Kits and the BSPs their scenarios reference.

/// The kit in the folder that `var` names, and its `tags` folder.
fn kit(var: &str, game: GameId) -> Option<(TagKit, PathBuf)> {
    let root = kit_tags(var)?;
    let definitions_root = definitions_root();
    let source = TagSource::LooseFolder { root: root.clone(), game: Some(game), definitions_root: definitions_root.clone() };
    Some((TagKit::of_source(&source, &definitions_root), root))
}

fn walk(root: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, ext, out);
        } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case(ext)) {
            out.push(p);
        }
    }
}

fn reference(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    s.reference(name).map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() })
}

/// One BSP to read: its scenario, index, structure and the scenario's
/// lightmap reference.
struct BspJob {
    scenario: String,
    index: usize,
    sbsp: TagReference,
    /// Halo 2: the BSP's `structure lightmap`. Gen3: the scenario's
    /// `new lightmaps`.
    lightmap: Option<TagReference>,
}

fn kit_jobs(kit: &TagKit, folder: &Path, game: GameId) -> Vec<BspJob> {
    let mut scenarios = Vec::new();
    walk(folder, "scenario", &mut scenarios);
    scenarios.sort();
    let mut seen = HashSet::new();
    let mut jobs = Vec::new();
    for file in scenarios {
        let rel = file.strip_prefix(folder).unwrap().with_extension("");
        let path = rel.to_string_lossy().replace('/', "\\");
        let Ok(tag) = kit.tags().raw(("scenario", path.as_str())) else { continue };
        let root = tag.root();
        let new_lightmaps = reference(&root, "new lightmaps");
        for (index, b) in root.elements("structure bsps").iter().enumerate() {
            let Some(sbsp) = reference(b, "structure bsp") else { continue };
            if !seen.insert(sbsp.path.to_ascii_lowercase()) {
                continue;
            }
            let lightmap = if game == GameId::Halo2 { reference(b, "structure lightmap") } else { new_lightmaps.clone() };
            jobs.push(BspJob { scenario: path.clone(), index, sbsp, lightmap });
        }
    }
    jobs
}

fn file_size(folder: &Path, path: &str, group: &str) -> u64 {
    let rel: PathBuf = path.split('\\').collect();
    std::fs::metadata(folder.join(rel).with_extension(group)).map_or(0, |m| m.len())
}

// ---------------------------------------------------------------------------
// Counting.

#[derive(Default, Debug, Clone)]
struct Census {
    bsps: usize,
    clusters: usize,
    instances: usize,
    definitions: usize,
    meshes: usize,
    /// Parts of every mesh, each counted once.
    mesh_parts: usize,
    /// Parts drawn: every cluster mesh's parts, and every instance's mesh's
    /// parts once per instance.
    drawn_parts: usize,
    kinds: BTreeMap<String, usize>,
    sources: BTreeMap<String, usize>,
    material_out_of_range: usize,
    checksum_matches: usize,
    /// Checksum matches but another check fails: the copy is not drawn.
    checksum_match_but_invalid: usize,
    lightmap_copies: usize,
    missing_lightmap: usize,
    unowned_meshes: usize,
    per_vertex_blocks: usize,
    per_vertex_bad_stride: usize,
    per_vertex_count_mismatch: usize,
    per_vertex_count_checked: usize,
    /// Halo 4: BSPs with prefabs merged into them, without which their
    /// lightmap fits none.
    prefabs_merged: usize,
    /// Indices naming a vertex past their mesh's, and part ranges past
    /// their mesh's index buffer: the readers' invariants.
    bad_indices: usize,
    bad_part_ranges: usize,
    peak_max: (usize, String),
    peak_ratio_max: (f64, String),
    read_errors: Vec<String>,
    /// BSPs a kit scenario references that are not on disk: reported and
    /// skipped (Reach and Halo 4 `campaign_shared_usage` names
    /// `levels\test\box\box`).
    missing: Vec<String>,
}

impl Census {
    fn kind(&mut self, k: LightmapRecordKind, n: usize) {
        *self.kinds.entry(format!("{k:?}")).or_default() += n;
    }
    fn add(&mut self, o: &Census) {
        self.bsps += o.bsps;
        self.clusters += o.clusters;
        self.instances += o.instances;
        self.definitions += o.definitions;
        self.meshes += o.meshes;
        self.mesh_parts += o.mesh_parts;
        self.drawn_parts += o.drawn_parts;
        for (k, v) in &o.kinds {
            *self.kinds.entry(k.clone()).or_default() += v;
        }
        for (k, v) in &o.sources {
            *self.sources.entry(k.clone()).or_default() += v;
        }
        self.material_out_of_range += o.material_out_of_range;
        self.checksum_matches += o.checksum_matches;
        self.checksum_match_but_invalid += o.checksum_match_but_invalid;
        self.lightmap_copies += o.lightmap_copies;
        self.missing_lightmap += o.missing_lightmap;
        self.unowned_meshes += o.unowned_meshes;
        self.per_vertex_blocks += o.per_vertex_blocks;
        self.per_vertex_bad_stride += o.per_vertex_bad_stride;
        self.per_vertex_count_mismatch += o.per_vertex_count_mismatch;
        self.per_vertex_count_checked += o.per_vertex_count_checked;
        self.prefabs_merged += o.prefabs_merged;
        self.bad_indices += o.bad_indices;
        self.bad_part_ranges += o.bad_part_ranges;
        if o.peak_max.0 > self.peak_max.0 {
            self.peak_max = o.peak_max.clone();
        }
        if o.peak_ratio_max.0 > self.peak_ratio_max.0 {
            self.peak_ratio_max = o.peak_ratio_max.clone();
        }
        self.read_errors.extend(o.read_errors.iter().cloned());
        self.missing.extend(o.missing.iter().cloned());
    }
}

fn parts(mesh: &GeometryMesh) -> impl Iterator<Item = &RenderMeshPart> {
    mesh.pieces.iter().flat_map(|piece| piece.parts.iter())
}

fn vertex_count(mesh: &GeometryMesh) -> usize {
    mesh.pieces.iter().map(|piece| piece.vertex_count as usize).sum()
}

fn meshes(geometry: &LevelGeometry) -> impl Iterator<Item = &GeometryMesh> {
    (0..geometry.len()).filter_map(move |mesh| geometry.mesh(mesh))
}

/// The mesh an instance draws.
fn instance_mesh<'a>(model: &StructureBspModel, geometry: &'a LevelGeometry, instance: usize) -> Option<&'a GeometryMesh> {
    let definition = model.instances.get(instance)?.definition?;
    geometry.mesh(usize::from(model.definitions.get(usize::from(definition))?.mesh?))
}

/// Count a read BSP: meshes, parts, and how each drawn part is lit.
fn count(model: &StructureBspModel, geometry: &LevelGeometry, lightmap: Option<&LightmapBsp>, c: &mut Census) {
    c.bsps += 1;
    c.clusters += model.clusters.len();
    c.instances += model.instances.len();
    c.definitions += model.definitions.len();
    c.meshes += geometry.len();
    c.unowned_meshes += geometry.owners.iter().filter(|&&owner| owner == UNOWNED).count();
    *c.sources.entry(format!("{:?}", geometry.source)).or_default() += 1;
    for piece in meshes(geometry).flat_map(|mesh| mesh.pieces.iter()) {
        c.mesh_parts += piece.parts.len();
        c.bad_indices += piece.indices.iter().filter(|&i| i >= piece.vertex_count).count();
        for p in piece.parts.iter() {
            if p.material_index as usize >= model.materials.len() {
                c.material_out_of_range += 1;
            }
            if p.index_start as usize + p.index_count as usize > piece.indices.iter().len() {
                c.bad_part_ranges += 1;
            }
        }
    }
    for (ci, cluster) in model.clusters.iter().enumerate() {
        let Some(mesh) = cluster.mesh.and_then(|m| geometry.mesh(usize::from(m))) else { continue };
        for p in parts(mesh) {
            c.drawn_parts += 1;
            let k = cluster_part_lighting(model.game, lightmap, ci, p, model.materials.get(p.material_index as usize));
            c.kind(k, 1);
        }
    }
    for ii in 0..model.instances.len() {
        let Some(mesh) = instance_mesh(model, geometry, ii) else { continue };
        let drawn = parts(mesh).count();
        c.drawn_parts += drawn;
        c.kind(instance_lighting(model, lightmap, ii), drawn);
    }
}

/// Halo 3 / ODST: each per-vertex block holds 15 halves a vertex, as many
/// vertices as the lightmap copy's mesh of each instance that uses it.
fn check_per_vertex(model: &StructureBspModel, geometry: &LevelGeometry, lightmap: &LightmapBsp, c: &mut Census) {
    c.per_vertex_blocks += lightmap.per_vertex.len();
    for b in &lightmap.per_vertex {
        let want = match b.encoding {
            PerVertexEncoding::Halo3Halves => 15,
            PerVertexEncoding::ReachConverted => 9,
            _ => continue,
        };
        if b.stride != want && b.vertex_count() > 0 {
            c.per_vertex_bad_stride += 1;
        }
    }
    if geometry.source == GeometrySource::Structure {
        return;
    }
    for (ii, rec) in lightmap.instances.iter().enumerate() {
        let Some(block) = rec.pervertex_block.and_then(|b| lightmap.per_vertex.get(b as usize)) else { continue };
        if block.vertex_count() == 0 {
            continue;
        }
        let Some(mesh) = instance_mesh(model, geometry, ii) else { continue };
        c.per_vertex_count_checked += 1;
        if block.vertex_count() != vertex_count(mesh) {
            c.per_vertex_count_mismatch += 1;
        }
    }
}

/// The gen3 `Lbsp` for scenario BSP `index`: the per-pixel reference whose
/// tag's `bsp reference index` is the index (MCC `0x18024EBC8`); the entry at
/// the same index is tried first.
fn find_lbsp<'a>(tags: &Tags, refs: &'a [Option<TagReference>], index: usize) -> Option<&'a TagReference> {
    let own = refs.get(index).into_iter();
    let others = refs.iter().enumerate().filter(|(at, _)| *at != index).map(|(_, r)| r);
    own.chain(others).flatten().find(|r| tags.skim(*r).is_ok_and(|tag| tag.root().int_or("bsp reference index", -1) == index as i64))
}

/// A BSP as its level draws it: the structure, the meshes, and the lightmap
/// unless the engine rejects it.
struct ReadBsp {
    model: Arc<StructureBspModel>,
    geometry: LevelGeometry,
    lightmap: Option<Arc<LightmapBsp>>,
}

/// `lightmap`: the tag that holds the BSP's light, in Halo CE the BSP itself.
fn read_bsp(tags: &Tags, sbsp: &TagReference, lightmap: Option<&TagReference>, game: GameId, c: &mut Census) -> Result<ReadBsp, StructureError> {
    // Two forms are made from this tag, which goes with this function.
    let _held = tags.raw(sbsp);
    let key = tags.key(sbsp).map_err(StructureError::Tag)?;
    let mut model = tags.runtime::<StructureBspModel>(sbsp, &()).map_err(StructureError::Tag)?;
    let merge = match structure_prefab_merge_halo4(tags, &model, &model.parts.collision) {
        Some((merged, merge)) if merge.ran => {
            c.prefabs_merged += usize::from(merge.own.external_references > 0);
            model = Arc::new(merged);
            Some(merge)
        }
        Some(_) | None => None,
    };
    let light: Option<(TagKey, Arc<LightmapBsp>, LightmapValidity)> = match lightmap {
        Some(tag) => {
            let form = tags.runtime::<LightmapBsp>(tag, &()).map_err(StructureError::Tag)?;
            let validity = lightmap_bsp_validity(&model, &form);
            Some((tags.key(tag).map_err(StructureError::Tag)?, form, validity))
        }
        None => None,
    };
    let geometry = level_geometry(tags, &key, &model, light.as_ref().map(|(tag, _, validity)| (tag, validity)), merge.as_ref())?;
    let copy = geometry.source != GeometrySource::Structure;
    c.lightmap_copies += usize::from(copy);
    match &light {
        Some((_, _, validity)) if game != GameId::HaloCe && validity.checksum => {
            c.checksum_matches += 1;
            c.checksum_match_but_invalid += usize::from(!copy);
        }
        Some(_) => {}
        None => c.missing_lightmap += 1,
    }
    let lightmap = light.filter(|_| copy || game == GameId::HaloCe).map(|(_, form, _)| form);
    Ok(ReadBsp { model, geometry, lightmap })
}

/// Halo 2: the sections' fields that no runtime form keeps.
#[derive(Default)]
struct Halo2Sections {
    parts: usize,
    /// Parts with `override triangle list`.
    lists: usize,
    /// Sections with `has lm colors`.
    colored: usize,
}

impl Halo2Sections {
    /// The sections that the elements of `block` have at `section`, and what
    /// they have at `info` about them.
    fn count(&mut self, owner: &TagStruct<'_>, block: &str, section: &str, info: &str) {
        for element in owner.elements(block) {
            self.colored += usize::from(element.descend(info).is_some_and(|info| info.has_flag("section lighting flags", "has lm colors")));
            let Some(section) = element.descend(section) else { continue };
            for part in section.elements("parts") {
                self.parts += 1;
                self.lists += usize::from(part.has_flag("flags", "override triangle list"));
            }
        }
    }

    fn of_structure(&mut self, root: &TagStruct<'_>) {
        self.count(root, "clusters", "cluster data[0]/section", "section info");
        self.count(root, "instanced geometries definitions", "render info/render data[0]/section", "render info/section info");
    }

    fn of_lightmap(&mut self, root: &TagStruct<'_>) {
        for block in ["clusters", "poop definitions"] {
            self.count(root, &format!("lightmap groups[0]/{block}"), "cache data[0]/geometry", "geometry info");
        }
    }
}

/// Whether the structure's own checksum, in the pad behind its import info,
/// differs from the one on its clusters.
fn halo2_checksums_disagree(root: &TagStruct<'_>, model: &StructureBspModel) -> bool {
    root.descend("clusters[0]").is_some_and(|cluster| cluster.int("checksum from structure") as u32 != model.import_checksum)
}

// ---------------------------------------------------------------------------
// The census per kit.

#[derive(Default)]
struct KitResult {
    total: Census,
    /// Halo 2: of the structures, and of the lightmaps' copies that are drawn.
    h2_structure: Halo2Sections,
    h2_lightmap: Halo2Sections,
    h2_checksum_disagree: usize,
    /// Halo CE.
    ce: Halo1ReadStats,
    per_scenario: BTreeMap<String, Census>,
}

fn census(var: &str, game: GameId) -> Option<KitResult> {
    let (kit, folder) = kit(var, game)?;
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let jobs = kit_jobs(&kit, &folder, game);
    eprintln!("{}: {} BSPs referenced by kit scenarios", game.as_str(), jobs.len());
    let mut result = KitResult::default();
    let mut lightmap_refs: Option<(TagReference, Vec<Option<TagReference>>)> = None;
    for job in &jobs {
        let mut c = Census::default();
        let size = file_size(&folder, &job.sbsp.path, "scenario_structure_bsp");
        let meter = PeakMeter::start();
        // A job for each BSP: its tags and forms go with it.
        let tags = kit.tags();
        let bsp_label = format!("{} [{}] {}", job.scenario, job.index, job.sbsp.path);
        let (lightmap, lightmap_group) = match game {
            GameId::HaloCe => (Some(&job.sbsp), None),
            GameId::Halo2 => (job.lightmap.as_ref().filter(|lightmap| tags.exists(*lightmap)), Some("scenario_structure_lightmap")),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
                if let Some(sldt) = &job.lightmap
                    && lightmap_refs.as_ref().is_none_or(|(read, _)| read != sldt)
                {
                    let refs = tags.raw(sldt).map(|tag| scenario_lightmap_read(&tag, game).per_pixel).unwrap_or_default();
                    lightmap_refs = Some((sldt.clone(), refs));
                }
                let refs = lightmap_refs.as_ref().filter(|(read, _)| job.lightmap.as_ref() == Some(read)).map_or(&[][..], |(_, refs)| refs.as_slice());
                (find_lbsp(&tags, refs, job.index), Some("scenario_lightmap_bsp_data"))
            }
        };
        let lightmap_size = lightmap.zip(lightmap_group).map_or(0, |(lightmap, group)| file_size(&folder, &lightmap.path, group));
        let read = read_bsp(&tags, &job.sbsp, lightmap, game, &mut c);
        let peak = meter.peak();
        match read {
            Ok(ReadBsp { model, geometry, lightmap: drawn_light }) => {
                count(&model, &geometry, drawn_light.as_deref(), &mut c);
                if let Some(l) = &drawn_light
                    && matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach)
                {
                    check_per_vertex(&model, &geometry, l, &mut c);
                }
                if let Ok(tag) = tags.raw(&job.sbsp) {
                    let root = tag.root();
                    if game == GameId::Halo2 {
                        result.h2_structure.of_structure(&root);
                        result.h2_checksum_disagree += usize::from(halo2_checksums_disagree(&root, &model));
                    }
                    if game == GameId::HaloCe
                        && let Ok(s) = Halo1ReadStats::read(&root)
                    {
                        let ce = &mut result.ce;
                        ce.materials += s.materials;
                        ce.lit_materials += s.lit_materials;
                        ce.lit_with_lightmap_stream += s.lit_with_lightmap_stream;
                        ce.refused_blobs += s.refused_blobs;
                        ce.surfaces += s.surfaces;
                        ce.unowned_surfaces += s.unowned_surfaces;
                        ce.shared_surfaces += s.shared_surfaces;
                        ce.dropped_triangles += s.dropped_triangles;
                        ce.surfaces_past_materials += s.surfaces_past_materials;
                    }
                }
                if game == GameId::Halo2
                    && geometry.source == GeometrySource::LightmapCopy
                    && let Some(Ok(tag)) = lightmap.map(|lightmap| tags.raw(lightmap))
                {
                    result.h2_lightmap.of_lightmap(&tag.root());
                }
                let files = (size + lightmap_size).max(1) as f64;
                let ratio = peak as f64 / files;
                c.peak_max = (peak, bsp_label.clone());
                c.peak_ratio_max = (ratio, bsp_label.clone());
                eprintln!(
                    "  {bsp_label}: {} clusters, {} instances, {} defs, {} meshes, {} parts ({} drawn), {:?}; peak {:.1} MB for {:.1} MB of tags ({ratio:.1}x)",
                    model.clusters.len(),
                    model.instances.len(),
                    model.definitions.len(),
                    geometry.len(),
                    c.mesh_parts,
                    c.drawn_parts,
                    geometry.source,
                    peak as f64 / MB,
                    files / MB,
                );
            }
            Err(StructureError::Tag(e @ TagLoadError::NotFound { .. })) => {
                eprintln!("  {bsp_label}: not on disk, skipped: {e}");
                c.missing.push(format!("{bsp_label}: {e}"));
            }
            Err(e) => {
                eprintln!("  {bsp_label}: unreadable: {e}");
                c.read_errors.push(format!("{bsp_label}: {e}"));
            }
        }
        result.per_scenario.entry(job.scenario.clone()).or_default().add(&c);
        result.total.add(&c);
    }
    let t = &result.total;
    eprintln!(
        "{} total: {} BSPs, {} clusters, {} instances, {} definitions, {} meshes ({} unowned), {} mesh parts, {} drawn parts",
        game.as_str(),
        t.bsps,
        t.clusters,
        t.instances,
        t.definitions,
        t.meshes,
        t.unowned_meshes,
        t.mesh_parts,
        t.drawn_parts
    );
    eprintln!("  drawn parts by lighting: {:?}", t.kinds);
    eprintln!("  geometry source: {:?}", t.sources);
    eprintln!(
        "  lightmap: {} checksum matches, {} drawn from the lightmap copy, {} matched but rejected, {} BSPs with no lightmap found",
        t.checksum_matches, t.lightmap_copies, t.checksum_match_but_invalid, t.missing_lightmap
    );
    eprintln!(
        "  per-vertex blocks: {} ({} with a wrong stride); {} instance blocks checked against their mesh, {} disagree",
        t.per_vertex_blocks, t.per_vertex_bad_stride, t.per_vertex_count_checked, t.per_vertex_count_mismatch
    );
    eprintln!(
        "  material index out of range: {}; indices past their mesh's vertices: {}; part ranges past their index buffer: {}",
        t.material_out_of_range, t.bad_indices, t.bad_part_ranges
    );
    if game == GameId::Halo4 {
        eprintln!(
            "  halo4 lightmaps: {} drawn, {} BSPs with prefabs merged into them",
            t.lightmap_copies, t.prefabs_merged
        );
    }
    eprintln!("  peak: {:.1} MB ({}); worst ratio {:.1}x ({})", t.peak_max.0 as f64 / MB, t.peak_max.1, t.peak_ratio_max.0, t.peak_ratio_max.1);
    eprintln!("  referenced BSPs not on disk (skipped): {}; unreadable: {}", t.missing.len(), t.read_errors.len());
    Some(result)
}

/// The readers' invariants; every data-dependent count is printed, not
/// asserted.
fn assert_common(game: GameId, r: &KitResult) {
    let t = &r.total;
    assert!(t.bsps > 0, "{}: no BSP read (a skipped kit prints why)", game.as_str());
    assert_eq!(t.bad_indices, 0, "{}: an index names a vertex past its mesh's", game.as_str());
    assert_eq!(t.bad_part_ranges, 0, "{}: a part's range runs past its mesh's index buffer", game.as_str());
    // A lightmap copy is drawn only where the checksum matches.
    assert!(t.lightmap_copies <= t.checksum_matches, "{}: a lightmap copy drawn without its checksum", game.as_str());
    // A tag that is on disk but doesn't read is a reader failure.
    assert!(t.read_errors.is_empty(), "{}: unreadable BSPs: {:#?}", game.as_str(), t.read_errors);
    // The lightmapper sizes each per-vertex block to the lightmap copy of
    // the mesh that uses it (1-h3 §3.9): measured 0 of 42,864 (H3), 0 of
    // 49,537 (ODST), 0 of 91,402 (Reach) in round 1.
    assert_eq!(t.per_vertex_count_mismatch, 0, "{}: a per-vertex block sized off its mesh", game.as_str());
}

#[test]
fn halo3_census() {
    let Some(r) = census("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    assert_common(GameId::Halo3, &r);
    // 040_voi, every BSP of the scenario.
    let voi = r.per_scenario.get("levels\\solo\\040_voi\\040_voi").expect("040_voi read");
    eprintln!(
        "040_voi: {} instances, {} definitions, {} mesh parts, {} drawn parts",
        voi.instances, voi.definitions, voi.mesh_parts, voi.drawn_parts
    );
    eprintln!("040_voi, the design's numbers (§1.3): 6,573 instances of 1,000 definitions, 15,408 parts");
    assert!(voi.instances > 0 && voi.definitions > 0 && voi.mesh_parts > 0, "040_voi read nothing");
}

#[test]
fn odst_census() {
    let Some(r) = census("BLAM_TEST_ODSTEK", GameId::Halo3Odst) else { return };
    assert_common(GameId::Halo3Odst, &r);
}

#[test]
fn reach_census() {
    let Some(r) = census("BLAM_TEST_HREK", GameId::HaloReach) else { return };
    assert_common(GameId::HaloReach, &r);
}

#[test]
fn halo4_census() {
    let Some(r) = census("BLAM_TEST_H4EK", GameId::Halo4) else { return };
    assert_common(GameId::Halo4, &r);
}

#[test]
fn halo2_census() {
    let Some(r) = census("BLAM_TEST_H2EK", GameId::Halo2) else { return };
    assert_common(GameId::Halo2, &r);
    let (structure, lightmap) = (&r.h2_structure, &r.h2_lightmap);
    eprintln!(
        "halo2 parts: {} structure parts ({} lists), {} lightmap parts ({} lists); root/cluster checksum disagree on {} BSPs; {} structure and {} lightmap sections with lightmap colors",
        structure.parts,
        structure.lists,
        lightmap.parts,
        lightmap.lists,
        r.h2_checksum_disagree,
        structure.colored,
        lightmap.colored
    );
    eprintln!("halo2 research (5-h2 §C1): 38,491 structure and 41,832 lightmap parts, all with `override triangle list`");
    // The reader takes every part as a list; a part without the flag is read
    // as a list all the same, which is what the count shows.
    assert!(structure.parts > 0, "no Halo 2 structure part read");
}

#[test]
fn halo1_census() {
    let Some(r) = census("BLAM_TEST_HCEEK", GameId::HaloCe) else { return };
    assert_common(GameId::HaloCe, &r);
    let ce = &r.ce;
    eprintln!("haloce: {ce:?}");
    eprintln!(
        "haloce: {} materials, {} lit, {} of those with the lightmap vertex stream; {} blobs the postprocess refuses",
        ce.materials, ce.lit_materials, ce.lit_with_lightmap_stream, ce.refused_blobs
    );
    assert!(ce.lit_with_lightmap_stream <= ce.lit_materials);
}

// ---------------------------------------------------------------------------
// Cases that must disagree.

/// A BSP that a test reads by name.
struct Level<'a> {
    tags: &'a Tags,
    sbsp: TagKey,
    model: Arc<StructureBspModel>,
}

impl<'a> Level<'a> {
    fn read(tags: &'a Tags, path: &str) -> Self {
        let sbsp = ("scenario_structure_bsp", path);
        Self { tags, sbsp: tags.key(sbsp).unwrap(), model: tags.runtime::<StructureBspModel>(sbsp, &()).unwrap() }
    }

    /// The meshes with the lightmap `(group, path)`, its form, and its checks.
    fn with_lightmap(&self, lightmap: (&str, &str)) -> (LevelGeometry, Arc<LightmapBsp>, LightmapValidity) {
        let form = self.tags.runtime::<LightmapBsp>(lightmap, &()).unwrap();
        let validity = lightmap_bsp_validity(&self.model, &form);
        let key = self.tags.key(lightmap).unwrap();
        (level_geometry(self.tags, &self.sbsp, &self.model, Some((&key, &validity)), None).unwrap(), form, validity)
    }

    fn unlit(&self) -> LevelGeometry {
        level_geometry(self.tags, &self.sbsp, &self.model, None, None).unwrap()
    }
}

/// Another BSP's lightmap fails the checksum: the structure's own geometry
/// is drawn, and the validity says why.
#[test]
fn a_mismatched_lightmap_is_rejected() {
    let Some((kit, _)) = kit("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    let tags = kit.tags();
    let level = Level::read(&tags, "levels\\solo\\040_voi\\040_bsp_010");
    let (copy, _, mine) = level.with_lightmap(("scenario_lightmap_bsp_data", "levels\\solo\\040_voi\\040_bsp_010"));
    let (other, _, theirs) = level.with_lightmap(("scenario_lightmap_bsp_data", "levels\\solo\\040_voi\\040_bsp_000"));
    eprintln!("own: {mine:?}\nother: {theirs:?}");
    assert!(mine.per_pixel_valid(GameId::Halo3));
    assert!(!theirs.checksum && !theirs.per_pixel_valid(GameId::Halo3));
    assert_eq!(other.source, GeometrySource::Structure);
    assert_eq!(copy.source, GeometrySource::LightmapCopy);
    // The copies differ where the lightmapper split vertices along seams.
    let structure = level.unlit();
    let differ = meshes(&copy).zip(meshes(&structure)).filter(|(a, b)| vertex_count(a) != vertex_count(b)).count();
    let lightmap_uvs = |geometry: &LevelGeometry| -> usize {
        let pieces = meshes(geometry).flat_map(|mesh| mesh.pieces.iter());
        pieces.map(|piece| (0..piece.vertex_count).filter(|&v| piece.view().lightmap_texcoord(v) != [0.0; 2]).count()).sum()
    };
    let (uvs, structure_uvs) = (lightmap_uvs(&copy), lightmap_uvs(&structure));
    eprintln!("{differ} meshes differ in vertex count; {uvs} lightmap UVs in the copy, {structure_uvs} in the structure");
    assert_eq!(structure_uvs, 0, "the structure's own vertices carry no lightmap UVs (1-h3 §3.9)");
    assert!(uvs > 0);
}

/// The per-vertex halves read from the element bytes agree with the same
/// halves read field by field, and the instance reading the block gets
/// per-vertex lighting while a per-pixel one doesn't.
#[test]
fn per_vertex_halves_match_their_fields() {
    let Some((kit, _)) = kit("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    let tags = kit.tags();
    let lightmap = ("scenario_lightmap_bsp_data", "levels\\solo\\040_voi\\040_bsp_000");
    let tag = tags.raw(lightmap).unwrap();
    let l = tags.runtime::<LightmapBsp>(lightmap, &()).unwrap();
    let block = &l.per_vertex[0];
    assert_eq!(block.stride, 15);
    let words = block.words::<15>(0).unwrap();
    let first = tag.root().descend("bsp per-vertex data[0]/lightprobe data[0]").unwrap();
    let red0 = first.descend("red lightprobe terms[0]").unwrap().int("coefficient") as u16;
    assert_eq!(words[0], first.int("dominant light intensity r") as u16);
    assert_eq!(words[3], red0);
    // The disagreeing case: the green intensity is not the red one.
    assert_ne!(words[0], first.int("dominant light intensity g") as u16);
    let kinds: BTreeMap<String, usize> = l.instances.iter().fold(BTreeMap::new(), |mut m, r| {
        *m.entry(format!("{:?}", r.kind)).or_default() += 1;
        m
    });
    eprintln!("040_bsp_000 instance records: {kinds:?}");
    assert!(kinds.contains_key("PerVertex") && kinds.contains_key("PerPixel"));
}

/// A Halo 2 lightmap whose checksum isn't the structure's is not swapped in:
/// the structure's own sections are drawn, and it fits the level in nothing.
#[test]
fn a_mismatched_halo2_lightmap_is_not_swapped_in() {
    let Some((kit, _)) = kit("BLAM_TEST_H2EK", GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = Level::read(&tags, "scenarios\\multi\\ascension\\ascension");
    let (copy, lightmap, mine) = level.with_lightmap(("scenario_structure_lightmap", "scenarios\\multi\\ascension\\ascension_ascension_lightmap"));
    let (own, _, theirs) =
        level.with_lightmap(("scenario_structure_lightmap", "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa_earthcity_1_lightmap"));
    eprintln!("ascension, own: {mine:?}\nother: {theirs:?}");
    assert!(mine.any_valid(GameId::Halo2));
    assert_eq!(copy.source, GeometrySource::LightmapCopy);
    // ascension cluster 0: 1,479 structure vertices, 1,695 in the lightmap copy (1-h2 §3.1).
    assert_eq!(copy.mesh(0).map(vertex_count), Some(1695));
    assert!(lightmap.clusters.iter().all(|r| r.kind == LightmapRecordKind::PerPixel));
    assert!(!theirs.checksum && !theirs.any_valid(GameId::Halo2));
    assert_eq!(own.source, GeometrySource::Structure);
    assert_eq!(own.mesh(0).map(vertex_count), Some(1479));
    assert_eq!(level.model.clusters.len(), 7);
}

/// A Halo CE cluster's surfaces come from its subclusters; another cluster's
/// mesh does not hold them.
#[test]
fn halo1_clusters_keep_their_own_surfaces() {
    let Some((kit, _)) = kit("BLAM_TEST_HCEEK", GameId::HaloCe) else { return };
    let tags = kit.tags();
    let path = "levels\\a30\\a30_a";
    let level = Level::read(&tags, path);
    let (g, l, _) = level.with_lightmap(("scenario_structure_bsp", path));
    let s = Halo1ReadStats::read(&tags.raw(("scenario_structure_bsp", path)).unwrap().root()).unwrap();
    let m = &level.model;
    eprintln!("a30_a: {s:?}; {} clusters, {} materials", m.clusters.len(), m.materials.len());
    let triangles: usize = meshes(&g).flat_map(|mesh| mesh.pieces.iter()).map(|piece| piece.view().triangle_count() as usize).sum();
    assert_eq!(triangles + s.unowned_surfaces + s.dropped_triangles, s.surfaces - s.surfaces_past_materials);
    let StructureOwn::Halo1(own) = &m.own else { panic!("missing Halo CE visibility") };
    for (mesh, addresses) in own.visibility.mesh_triangles.iter().enumerate() {
        let triangles = g.mesh(mesh).unwrap().pieces.iter().map(|piece| piece.view().triangle_count() as usize).sum::<usize>();
        assert_eq!(triangles, addresses.len(), "draw addresses for mesh {mesh}");
    }
    // A surface two clusters name is in one mesh only (the game draws it
    // once, one bit per surface), in a shared run listing both clusters.
    assert!(s.shared_surfaces > 0, "a30_a has surfaces on cluster boundaries");
    let mut shared_triangles = 0;
    for (ci, cluster) in m.clusters.iter().enumerate() {
        for run in &cluster.shared_parts {
            assert!(run.clusters.len() > 1 && usize::from(run.clusters[0]) == ci, "{run:?} of cluster {ci}");
            let mesh = g.mesh(ci).unwrap();
            let shared = parts(mesh).skip(usize::from(run.parts.start)).take(run.parts.len());
            shared_triangles += shared.map(|part| part.index_count as usize / 3).sum::<usize>();
        }
    }
    assert!(shared_triangles > 0 && shared_triangles <= s.shared_surfaces, "{shared_triangles} shared triangles, {} extra memberships", s.shared_surfaces);
    // a30_a lightmaps[0]/materials[0], vertex 0 (1-ce §2.2).
    let first = meshes(&g).flat_map(|mesh| mesh.pieces.iter()).find(|piece| piece.parts.iter().any(|p| p.material_index == 0)).unwrap();
    assert!(
        (0..first.vertex_count).any(|v| (first.view().position(v)[0] - 86.204).abs() < 1e-3),
        "a30_a material 0's first vertex decodes little-endian"
    );
    // Unlit materials (the `bitmap = −1` lightmap) take default lighting.
    assert!(l.material_bitmaps.contains(&-1));
}

/// Halo 2 water is the BSP's `water definitions`: zanzibar's one has a field
/// of view, so it has a grid, and holds no section, since the game builds the
/// surface around the camera; ascension has none.
#[test]
fn halo2_water_definitions_are_read() {
    let Some((kit, _)) = kit("BLAM_TEST_H2EK", GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = Level::read(&tags, "scenarios\\multi\\zanzibar\\zanzibar");
    let (m, g) = (&level.model, level.unlit());
    let sections = m.water_definitions.iter().filter(|w| w.mesh.is_some()).count();
    eprintln!("zanzibar water: {:?}; {} water parts, {sections} sections", m.water_definitions, m.water.len());
    assert_eq!(m.water_definitions.len(), 1);
    let w = &m.water_definitions[0];
    assert!(w.fov != 0.0);
    assert_eq!(w.height, -3.0);
    assert_eq!(w.shader.as_ref().map(|s| s.path.as_str()), Some("scenarios\\shaders\\multi\\zanzibar\\water_static"));
    // Every water part names a mesh the geometry has.
    assert!(m.water.iter().all(|p| g.mesh(usize::from(p.mesh)).is_some_and(|mesh| usize::from(p.part) < parts(mesh).count())));
    // The disagreeing case: a level without water.
    let dry = Level::read(&tags, "scenarios\\multi\\ascension\\ascension");
    assert!(dry.model.water_definitions.is_empty() && dry.model.water.is_empty());
}

/// `cluster_palettes` on 040_voi: BSP 0's cluster data is current (E-F
/// measured BSPs 0–7 current), so cluster `c` takes element `c`. Handed
/// another BSP's element, the data is stale and clusters match by nearest
/// centroid instead.
#[test]
fn cluster_palettes_follow_the_bsp_index() {
    use blam_sim::scenario::scenario::ScenarioModel;
    use blam_sim::structures::structure_cluster_palettes::cluster_palettes;
    let Some((kit, _)) = kit("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    let tags = kit.tags();
    let scenario = ScenarioModel::load(&tags, "levels\\solo\\040_voi\\040_voi").unwrap();
    let level = Level::read(&tags, "levels\\solo\\040_voi\\040_bsp_000");
    let palettes = &level.model.parts.palettes;
    eprintln!("040_voi: {} cluster data elements, BSP 0 has {} clusters", scenario.cluster_data.len(), level.model.clusters.len());
    let own = cluster_palettes(&scenario, 0, palettes);
    eprintln!("BSP 0's data: stale {}, {:?}", own.stale, own.clusters);
    assert!(!own.stale);
    assert_eq!(own.clusters.len(), level.model.clusters.len());
    assert!(own.clusters.iter().enumerate().all(|(c, e)| e.source == Some(c as u32)));
    // The disagreeing case: BSP 1's element for BSP 0's clusters.
    let wrong = cluster_palettes(&scenario, 1, palettes);
    eprintln!("BSP 1's data: stale {}, {:?}", wrong.stale, wrong.clusters);
    assert!(wrong.stale);
    assert_ne!(wrong, own);
}
