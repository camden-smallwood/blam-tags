//! The structure and lightmap readers over every level of every kit: a
//! census of clusters, instances, parts and how each part is lit, per BSP and
//! per kit, with the gates of the build design (§1.3, "Structure") and, for
//! each, a case that must disagree.
//!
//! Every BSP a kit scenario references is read once, alone: the parsed tags
//! are dropped before the next. A counting allocator measures each BSP's
//! peak (the parsed structure and lightmap tags, the model, the geometry and
//! the lightmap records together) beside the two files' size, which shows
//! the readers never decode a BSP whole into generated structs: a parsed tag
//! alone peaks at 7–14 times its file size (01 §inventory), so a reader that
//! decoded the vertex blocks into structs would show many times more.
//!
//! Kits from `BLAM_TEST_HCEEK`, `BLAM_TEST_H2EK`, `BLAM_TEST_H3EK`,
//! `BLAM_TEST_ODSTEK`, `BLAM_TEST_HREK`, `BLAM_TEST_H4EK` (kit roots),
//! through `blam_tags::test_kits::kit_tags`. The census tests take a lock so
//! the allocator's peak belongs to one BSP at a time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use blam_sim::bitmaps::bitmap_stored::stored_bitmap;
use blam_sim::geometry::geometry_definitions::{GeometrySource, LevelGeometry, MeshOwner, level_geometry_read_with};
use blam_sim::scenario::scenario_lightmap::{
    LightmapBsp, LightmapKind, LightmapRecordKind, PerVertexEncoding, cluster_part_lighting, instance_lighting, lightmap_bsp_read,
    lightmap_bsp_validity, scenario_lightmap_read,
};
use blam_sim::structures::structures::{StructureBspModel, structure_bsp_read};
use blam_sim::structures::structures_halo1::structure_bsp_read_halo1_with_stats;
use blam_sim::structures::structures_halo2::structure_bsp_read_halo2_with_stats;
use blam_sim::tag_files::{KitFolder, TagProvider, TagRef};
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags::{TagFile, TagStruct};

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

/// A tag reference field, the path without an extension a classic tag spells
/// into it.
fn reference(s: &TagStruct<'_>, name: &str) -> Option<TagRef> {
    let (group, path) = s.read_tag_ref_with_group(name)?;
    if path.is_empty() {
        return None;
    }
    let group = blam_tags::paths::group_tag_to_extension(group).unwrap_or_default().to_owned();
    let path = match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case(&group) => stem.to_owned(),
        _ => path,
    };
    Some(TagRef { group, path })
}

/// One BSP to read: its scenario, index, structure and the scenario's
/// lightmap reference.
struct BspJob {
    scenario: String,
    index: usize,
    sbsp: String,
    /// Halo 2: the BSP's `structure lightmap`. Gen3: the scenario's
    /// `new lightmaps`.
    lightmap: Option<String>,
}

fn kit_jobs(kit: &mut KitFolder, tags: &Path) -> Vec<BspJob> {
    let mut scenarios = Vec::new();
    walk(tags, "scenario", &mut scenarios);
    scenarios.sort();
    let mut seen = HashSet::new();
    let mut jobs = Vec::new();
    for file in scenarios {
        let rel = file.strip_prefix(tags).unwrap().with_extension("");
        let path = rel.to_string_lossy().replace('/', "\\");
        let Ok(tag) = kit.read_tag("scenario", &path) else { continue };
        let root = tag.root();
        let new_lightmaps = reference(&root, "new lightmaps").map(|r| r.path);
        let Some(bsps) = root.field_path("structure bsps").and_then(|f| f.as_block()) else { continue };
        for (index, b) in bsps.iter().enumerate() {
            let Some(sbsp) = reference(&b, "structure bsp") else { continue };
            if !seen.insert(sbsp.path.to_ascii_lowercase()) {
                continue;
            }
            let lightmap = match kit.game() {
                GameId::Halo2 => reference(&b, "structure lightmap").map(|r| r.path),
                _ => new_lightmaps.clone(),
            };
            jobs.push(BspJob { scenario: path.clone(), index, sbsp: sbsp.path, lightmap });
        }
    }
    jobs
}

fn file_size(tags: &Path, path: &str, group: &str) -> u64 {
    let rel: PathBuf = path.split('\\').collect();
    std::fs::metadata(tags.join(rel).with_extension(group)).map_or(0, |m| m.len())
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
    peak_max: (usize, String),
    peak_ratio_max: (f64, String),
    read_errors: Vec<String>,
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
        if o.peak_max.0 > self.peak_max.0 {
            self.peak_max = o.peak_max.clone();
        }
        if o.peak_ratio_max.0 > self.peak_ratio_max.0 {
            self.peak_ratio_max = o.peak_ratio_max.clone();
        }
        self.read_errors.extend(o.read_errors.iter().cloned());
    }
}

/// Count a read BSP: meshes, parts, and how each drawn part is lit.
fn count(model: &StructureBspModel, geometry: &LevelGeometry, lightmap: Option<&LightmapBsp>, c: &mut Census) {
    c.bsps += 1;
    c.clusters += model.clusters.len();
    c.instances += model.instances.len();
    c.definitions += model.definitions.len();
    c.meshes += geometry.meshes.len();
    *c.sources.entry(format!("{:?}", geometry.source)).or_default() += 1;
    for mesh in &geometry.meshes {
        c.mesh_parts += mesh.parts.len();
        if mesh.owner == MeshOwner::Cluster(u16::MAX) {
            c.unowned_meshes += 1;
        }
        for p in &mesh.parts {
            if p.material as usize >= model.materials.len() {
                c.material_out_of_range += 1;
            }
        }
    }
    for (ci, cluster) in model.clusters.iter().enumerate() {
        let Some(mesh) = cluster.mesh.and_then(|m| geometry.meshes.get(m as usize)) else { continue };
        for p in &mesh.parts {
            c.drawn_parts += 1;
            let k = cluster_part_lighting(model.game, lightmap, ci, p, model.materials.get(p.material as usize));
            c.kind(k, 1);
        }
    }
    for (ii, inst) in model.instances.iter().enumerate() {
        let Some(mesh) = inst
            .definition
            .and_then(|d| model.definitions.get(d as usize))
            .and_then(|d| d.mesh)
            .and_then(|m| geometry.meshes.get(m as usize))
        else {
            continue;
        };
        c.drawn_parts += mesh.parts.len();
        let k = match model.game {
            GameId::Halo2 => lightmap.and_then(|l| l.instances.get(ii)).map_or(LightmapRecordKind::DefaultSky, |r| r.kind),
            _ => instance_lighting(model, lightmap, ii),
        };
        c.kind(k, mesh.parts.len());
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
        let Some(mesh) = model
            .instances
            .get(ii)
            .and_then(|i| i.definition)
            .and_then(|d| model.definitions.get(d as usize))
            .and_then(|d| d.mesh)
            .and_then(|m| geometry.meshes.get(m as usize))
        else {
            continue;
        };
        c.per_vertex_count_checked += 1;
        if block.vertex_count() != mesh.vertices.len() {
            c.per_vertex_count_mismatch += 1;
        }
    }
}

/// The lightmap bitmaps a lightmap names.
fn lightmap_bitmaps(lightmap: &LightmapBsp) -> Vec<TagRef> {
    let mut out = Vec::new();
    match &lightmap.kind {
        LightmapKind::Halo1Pages { bitmap } => out.push(bitmap.clone()),
        LightmapKind::Halo2 { bitmaps, truecolor } => {
            out.push(bitmaps.clone());
            out.extend(truecolor.clone());
        }
        LightmapKind::Halo3Sh { lightprobe, intensity, .. } => out.extend([lightprobe.clone(), intensity.clone()]),
        LightmapKind::ReachDualVmf { a, b, .. } => out.extend([a.clone(), b.clone()]),
        LightmapKind::Halo4Vmf { textures } => out.extend(textures.iter().cloned()),
    }
    out.retain(|r| !r.path.is_empty());
    out
}

#[derive(Default, Debug)]
struct BitmapCensus {
    tags: usize,
    images: usize,
    computed_mismatch: usize,
    declared_mismatch: usize,
    unreadable: usize,
    formats: BTreeMap<String, usize>,
}

fn check_bitmaps(kit: &mut KitFolder, refs: &[TagRef], seen: &mut HashSet<String>, b: &mut BitmapCensus) {
    for r in refs {
        if !seen.insert(r.path.to_ascii_lowercase()) {
            continue;
        }
        let Ok(tag) = kit.read_tag("bitmap", &r.path) else {
            b.unreadable += 1;
            continue;
        };
        b.tags += 1;
        for image in 0.. {
            match stored_bitmap(&tag, image) {
                Ok(s) => {
                    b.images += 1;
                    *b.formats.entry(format!("{:?} {:?}", s.format, s.kind)).or_default() += 1;
                    if s.bytes.len() as u64 != s.computed_size() {
                        b.computed_mismatch += 1;
                    }
                    if s.declared_size.is_some_and(|d| u64::from(d) != s.bytes.len() as u64) {
                        b.declared_mismatch += 1;
                    }
                }
                Err(blam_tags::bitmap::BitmapError::NoSuchSurface { .. }) => break,
                Err(_) => {
                    b.unreadable += 1;
                    if image > 4096 {
                        break;
                    }
                }
            }
        }
    }
}

/// The gen3 `Lbsp` for scenario BSP `index`: the per-pixel reference whose
/// tag's `bsp reference index` is the index (MCC `0x18024EBC8`); the entry at
/// the same index is tried first.
fn find_lbsp(kit: &mut KitFolder, refs: &[Option<TagRef>], index: usize) -> Option<(TagFile, String)> {
    let mut order: Vec<usize> = (0..refs.len()).collect();
    if index < refs.len() {
        order.retain(|&i| i != index);
        order.insert(0, index);
    }
    for i in order {
        let Some(r) = refs[i].as_ref() else { continue };
        let Ok(tag) = kit.read_tag("scenario_lightmap_bsp_data", &r.path) else { continue };
        if tag.root().read_int_any("bsp reference index") == Some(index as i128) {
            return Some((tag, r.path.clone()));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// The census per kit.

struct KitResult {
    total: Census,
    bitmaps: BitmapCensus,
    /// Halo 2: sbsp parts and lightmap parts, and those with `override
    /// triangle list`.
    h2_parts: (usize, usize, usize, usize),
    h2_checksum_disagree: usize,
    h2_color_sections: usize,
    /// Halo CE.
    ce: blam_sim::structures::structures_halo1::Halo1ReadStats,
    per_scenario: BTreeMap<String, Census>,
}

fn census(var: &str, game: GameId) -> Option<KitResult> {
    let tags = kit_tags(var)?;
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut kit = KitFolder::new(game, &tags, definitions_root());
    let jobs = kit_jobs(&mut kit, &tags);
    eprintln!("{}: {} BSPs referenced by kit scenarios", game.as_str(), jobs.len());
    let mut result = KitResult {
        total: Census::default(),
        bitmaps: BitmapCensus::default(),
        h2_parts: (0, 0, 0, 0),
        h2_checksum_disagree: 0,
        h2_color_sections: 0,
        ce: Default::default(),
        per_scenario: BTreeMap::new(),
    };
    let mut bitmap_seen = HashSet::new();
    let mut sldt_cache: Option<(String, Vec<Option<TagRef>>)> = None;
    for job in &jobs {
        let mut c = Census::default();
        let size = file_size(&tags, &job.sbsp, "scenario_structure_bsp");
        let meter = PeakMeter::start();
        let mut lightmap_size = 0;
        let bsp_label = format!("{} [{}] {}", job.scenario, job.index, job.sbsp);
        let read: Result<(StructureBspModel, LevelGeometry, Option<LightmapBsp>), String> = (|| {
            let sbsp = kit.read_tag("scenario_structure_bsp", &job.sbsp).map_err(|e| e.to_string())?;
            match game {
                GameId::HaloCe => {
                    let (m, g, l, s) = structure_bsp_read_halo1_with_stats(&sbsp).map_err(|e| e.to_string())?;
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
                    Ok((m, g, Some(l)))
                }
                GameId::Halo2 => {
                    let ltmp = job.lightmap.as_ref().and_then(|p| kit.read_tag("scenario_structure_lightmap", p).ok());
                    if let Some(p) = &job.lightmap {
                        lightmap_size = file_size(&tags, p, "scenario_structure_lightmap");
                    }
                    let (m, g, l, s) = structure_bsp_read_halo2_with_stats(&sbsp, ltmp.as_ref()).map_err(|e| e.to_string())?;
                    // The structure's own sections, counted besides.
                    let (_, _, _, own) = structure_bsp_read_halo2_with_stats(&sbsp, None).map_err(|e| e.to_string())?;
                    result.h2_parts.0 += own.sections.parts;
                    result.h2_parts.1 += own.sections.list_parts;
                    if g.source == GeometrySource::LightmapCopy {
                        result.h2_parts.2 += s.sections.parts;
                        result.h2_parts.3 += s.sections.list_parts;
                    }
                    if s.cluster_checksum.is_some_and(|cc| s.root_checksum != 0 && cc != s.root_checksum) {
                        result.h2_checksum_disagree += 1;
                    }
                    result.h2_color_sections += s.color_sections;
                    if s.lightmap_checksum.is_some() {
                        if s.lightmap_checksum == Some(m.import_checksum) {
                            c.checksum_matches += 1;
                            if g.source != GeometrySource::LightmapCopy {
                                c.checksum_match_but_invalid += 1;
                            }
                        }
                    } else {
                        c.missing_lightmap += 1;
                    }
                    if g.source == GeometrySource::LightmapCopy {
                        c.lightmap_copies += 1;
                    }
                    Ok((m, g, Some(l)))
                }
                _ => {
                    let model = structure_bsp_read(&sbsp, game).map_err(|e| e.to_string())?;
                    let mut lbsp = None;
                    if let Some(sldt_path) = &job.lightmap {
                        let refs = match &sldt_cache {
                            Some((p, r)) if p == sldt_path => r.clone(),
                            _ => {
                                let r = kit
                                    .read_tag("scenario_lightmap", sldt_path)
                                    .map(|t| scenario_lightmap_read(&t, game).per_pixel)
                                    .unwrap_or_default();
                                sldt_cache = Some((sldt_path.clone(), r.clone()));
                                r
                            }
                        };
                        lbsp = find_lbsp(&mut kit, &refs, job.index);
                    }
                    let (geometry, lightmap) = match &lbsp {
                        Some((tag, path)) => {
                            lightmap_size = file_size(&tags, path, "scenario_lightmap_bsp_data");
                            let v = lightmap_bsp_validity(&model, tag);
                            if v.checksum {
                                c.checksum_matches += 1;
                            }
                            let g = level_geometry_read_with(&sbsp, &model, Some(tag)).map_err(|e| e.to_string())?;
                            if v.checksum && g.source == GeometrySource::Structure {
                                c.checksum_match_but_invalid += 1;
                            }
                            if g.source != GeometrySource::Structure {
                                c.lightmap_copies += 1;
                            }
                            let l = lightmap_bsp_read(tag, game).map_err(|e| e.to_string())?;
                            // A lightmap the engine rejects lights nothing.
                            let l = (g.source != GeometrySource::Structure).then_some(l);
                            (g, l)
                        }
                        None => {
                            c.missing_lightmap += 1;
                            (level_geometry_read_with(&sbsp, &model, None).map_err(|e| e.to_string())?, None)
                        }
                    };
                    Ok((model, geometry, lightmap))
                }
            }
        })();
        let peak = meter.peak();
        match read {
            Ok((model, geometry, lightmap)) => {
                count(&model, &geometry, lightmap.as_ref(), &mut c);
                if let Some(l) = &lightmap
                    && matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach)
                {
                    check_per_vertex(&model, &geometry, l, &mut c);
                }
                if let Some(l) = &lightmap {
                    check_bitmaps(&mut kit, &lightmap_bitmaps(l), &mut bitmap_seen, &mut result.bitmaps);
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
                    geometry.meshes.len(),
                    c.mesh_parts,
                    c.drawn_parts,
                    geometry.source,
                    peak as f64 / MB,
                    files / MB,
                );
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
    eprintln!("  material index out of range: {}", t.material_out_of_range);
    let b = &result.bitmaps;
    eprintln!(
        "  lightmap bitmaps: {} tags, {} images, {} sized off the format, {} disagree with their tag's pixels size, {} unreadable; {:?}",
        b.tags, b.images, b.computed_mismatch, b.declared_mismatch, b.unreadable, b.formats
    );
    eprintln!("  peak: {:.1} MB ({}); worst ratio {:.1}x ({})", t.peak_max.0 as f64 / MB, t.peak_max.1, t.peak_ratio_max.0, t.peak_ratio_max.1);
    if !t.read_errors.is_empty() {
        eprintln!("  unreadable BSPs: {}", t.read_errors.len());
    }
    Some(result)
}

fn assert_common(game: GameId, r: &KitResult) {
    let t = &r.total;
    assert!(t.bsps > 0, "{}: no BSP read", game.as_str());
    assert!(t.read_errors.is_empty(), "{}: unreadable BSPs: {:#?}", game.as_str(), t.read_errors);
    assert_eq!(t.material_out_of_range, 0, "{}: a part names a material past the BSP's", game.as_str());
    assert_eq!(r.bitmaps.computed_mismatch, 0, "{}: a stored bitmap's bytes differ from its format's size", game.as_str());
    assert_eq!(t.per_vertex_bad_stride, 0, "{}: a per-vertex block with the wrong stride", game.as_str());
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
    assert_eq!((voi.instances, voi.definitions), (6573, 1000), "040_voi instances and definitions (design §1.3)");
    assert_eq!(voi.mesh_parts, 15408, "040_voi parts (design §1.3)");
    assert_eq!(r.total.per_vertex_count_mismatch, 0, "a per-vertex block sized off its mesh");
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
    let (sbsp, sbsp_lists, ltmp, ltmp_lists) = r.h2_parts;
    eprintln!(
        "halo2 parts: {sbsp} structure parts ({sbsp_lists} lists), {ltmp} lightmap parts ({ltmp_lists} lists); root/cluster checksum disagree on {} BSPs; {} sections with lightmap colours",
        r.h2_checksum_disagree, r.h2_color_sections
    );
    assert_eq!(sbsp, sbsp_lists, "every Halo 2 structure part is a list (5-h2 §C1)");
    assert_eq!(ltmp, ltmp_lists, "every Halo 2 lightmap part is a list (5-h2 §C1)");
}

#[test]
fn halo1_census() {
    let Some(r) = census("BLAM_TEST_HCEEK", GameId::HaloCe) else { return };
    assert_common(GameId::HaloCe, &r);
    let ce = &r.ce;
    eprintln!("haloce: {ce:?}");
    assert_eq!(ce.refused_blobs, 0, "a vertex blob the game's postprocess refuses");
    assert_eq!(ce.lit_materials, ce.lit_with_lightmap_stream, "a lit material without its lightmap vertex stream");
}

// ---------------------------------------------------------------------------
// Cases that must disagree.

/// Another BSP's lightmap fails the checksum: the structure's own geometry
/// is drawn, and the validity says why.
#[test]
fn a_mismatched_lightmap_is_rejected() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
    let mut kit = KitFolder::new(GameId::Halo3, &tags, definitions_root());
    let sbsp = kit.read_tag("scenario_structure_bsp", "levels\\solo\\040_voi\\040_bsp_010").unwrap();
    let own = kit.read_tag("scenario_lightmap_bsp_data", "levels\\solo\\040_voi\\040_bsp_010").unwrap();
    let other = kit.read_tag("scenario_lightmap_bsp_data", "levels\\solo\\040_voi\\040_bsp_000").unwrap();
    let model = structure_bsp_read(&sbsp, GameId::Halo3).unwrap();
    let mine = lightmap_bsp_validity(&model, &own);
    let theirs = lightmap_bsp_validity(&model, &other);
    eprintln!("own: {mine:?}\nother: {theirs:?}");
    assert!(mine.per_pixel_valid(GameId::Halo3));
    assert!(!theirs.checksum && !theirs.per_pixel_valid(GameId::Halo3));
    let g = level_geometry_read_with(&sbsp, &model, Some(&other)).unwrap();
    assert_eq!(g.source, GeometrySource::Structure);
    let g = level_geometry_read_with(&sbsp, &model, Some(&own)).unwrap();
    assert_eq!(g.source, GeometrySource::LightmapCopy);
    // The copies differ where the lightmapper split vertices along seams.
    let structure = level_geometry_read_with(&sbsp, &model, None).unwrap();
    let differ = g.meshes.iter().zip(&structure.meshes).filter(|(a, b)| a.vertices.len() != b.vertices.len()).count();
    let uvs = g.meshes.iter().flat_map(|m| &m.vertices).filter(|v| v.lightmap_texcoord.x != 0.0 || v.lightmap_texcoord.y != 0.0).count();
    let structure_uvs =
        structure.meshes.iter().flat_map(|m| &m.vertices).filter(|v| v.lightmap_texcoord.x != 0.0 || v.lightmap_texcoord.y != 0.0).count();
    eprintln!("{differ} meshes differ in vertex count; {uvs} lightmap UVs in the copy, {structure_uvs} in the structure");
    assert_eq!(structure_uvs, 0, "the structure's own vertices carry no lightmap UVs (1-h3 §3.9)");
    assert!(uvs > 0);
}

/// The per-vertex halves read from the element bytes agree with the same
/// halves read field by field, and the instance reading the block gets
/// per-vertex lighting while a per-pixel one doesn't.
#[test]
fn per_vertex_halves_match_their_fields() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
    let mut kit = KitFolder::new(GameId::Halo3, &tags, definitions_root());
    let tag = kit.read_tag("scenario_lightmap_bsp_data", "levels\\solo\\040_voi\\040_bsp_000").unwrap();
    let l = lightmap_bsp_read(&tag, GameId::Halo3).unwrap();
    let block = &l.per_vertex[0];
    assert_eq!(block.stride, 15);
    let first = tag.root().field_path("bsp per-vertex data[0]/lightprobe data[0]").and_then(|f| f.as_struct()).unwrap();
    let r = first.read_int_any("dominant light intensity r").unwrap() as i16 as u16;
    let red0 = first.field_path("red lightprobe terms[0]").and_then(|f| f.as_struct()).unwrap().read_int_any("coefficient").unwrap() as i16 as u16;
    assert_eq!(block.halves[0], r);
    assert_eq!(block.halves[3], red0);
    // The disagreeing case: the green intensity is not the red one.
    let g = first.read_int_any("dominant light intensity g").unwrap() as i16 as u16;
    assert_ne!(block.halves[0], g);
    let kinds: BTreeMap<String, usize> = l.instances.iter().fold(BTreeMap::new(), |mut m, r| {
        *m.entry(format!("{:?}", r.kind)).or_default() += 1;
        m
    });
    eprintln!("040_bsp_000 instance records: {kinds:?}");
    assert!(kinds.contains_key("PerVertex") && kinds.contains_key("PerPixel"));
}

/// A Halo 2 lightmap whose checksum isn't the structure's is not swapped in:
/// the structure's own sections are drawn and nothing is lightmapped.
#[test]
fn a_mismatched_halo2_lightmap_is_not_swapped_in() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = KitFolder::new(GameId::Halo2, &tags, definitions_root());
    let sbsp = kit.read_tag("scenario_structure_bsp", "scenarios\\multi\\ascension\\ascension").unwrap();
    let own = kit.read_tag("scenario_structure_lightmap", "scenarios\\multi\\ascension\\ascension_ascension_lightmap").unwrap();
    let other = kit
        .read_tag("scenario_structure_lightmap", "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa_earthcity_1_lightmap")
        .unwrap();
    let (m, g, l, s) = structure_bsp_read_halo2_with_stats(&sbsp, Some(&own)).unwrap();
    eprintln!("ascension: {s:?}");
    assert_eq!(g.source, GeometrySource::LightmapCopy);
    // ascension cluster 0: 1,479 structure vertices, 1,695 in the lightmap copy (1-h2 §3.1).
    assert_eq!(g.meshes[0].vertices.len(), 1695);
    assert!(l.clusters.iter().all(|r| r.kind == LightmapRecordKind::PerPixel));
    let (_, g2, l2, _) = structure_bsp_read_halo2_with_stats(&sbsp, Some(&other)).unwrap();
    assert_eq!(g2.source, GeometrySource::Structure);
    assert_eq!(g2.meshes[0].vertices.len(), 1479);
    assert!(l2.clusters.iter().all(|r| r.kind == LightmapRecordKind::DefaultSky));
    assert_eq!(m.clusters.len(), 7);
}

/// A Halo CE cluster's surfaces come from its subclusters; another cluster's
/// mesh does not hold them.
#[test]
fn halo1_clusters_keep_their_own_surfaces() {
    let Some(tags) = kit_tags("BLAM_TEST_HCEEK") else { return };
    let mut kit = KitFolder::new(GameId::HaloCe, &tags, definitions_root());
    let sbsp = kit.read_tag("scenario_structure_bsp", "levels\\a30\\a30_a").unwrap();
    let (m, g, l, s) = structure_bsp_read_halo1_with_stats(&sbsp).unwrap();
    eprintln!("a30_a: {s:?}; {} clusters, {} materials", m.clusters.len(), m.materials.len());
    let triangles: usize = g.meshes.iter().map(|m| m.indices.len() / 3).sum();
    assert_eq!(triangles + s.unowned_surfaces + s.dropped_triangles, s.surfaces + s.shared_surfaces - s.surfaces_past_materials);
    // a30_a lightmaps[0]/materials[0], vertex 0 (1-ce §2.2).
    let first = &g.meshes.iter().flat_map(|m| m.parts.iter().map(move |p| (m, p))).find(|(_, p)| p.material == 0).unwrap();
    let v = first.0.vertices.iter().find(|v| (v.position.x - 86.204).abs() < 1e-3);
    assert!(v.is_some(), "a30_a material 0's first vertex decodes little-endian");
    // Unlit materials (the `bitmap = −1` lightmap) take default lighting.
    assert!(l.material_bitmaps.contains(&-1));
}
