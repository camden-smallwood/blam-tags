//! Halo 2 structure BSPs read natively: metadata, section geometry (the
//! lightmap tag's copy where its checksum matches, parts as lists) and the
//! lightmap. No Ares counterpart. Owned by package E-B.
//!
//! Rules (MCC `halo2.dll`, from 1-h2 §2–§3 and 5-h2 §C1):
//! - The geometry drawn is the lightmap tag's: when a BSP becomes active and
//!   `ltmp.lightmap groups[0]` has flag bit 1 clear and its `structure
//!   checksum` equals the structure's, every cluster's and instance
//!   definition's section is replaced by `groups[0].clusters[i]` /
//!   `poop definitions[i]` `cache data` (`scenario_structure_bsp_merge_lightmap_geometry`
//!   M `0x410320`).
//! - Lightmaps are available when, besides, `groups[0].bitmap group` is set
//!   (`render_lightmaps_available` M `0x91F550`); then every cluster draws
//!   lightmap mode 0 (per pixel), an instance mode 0 for `per-pixel` and 1
//!   for `per-vertex` (`render_visible_section_get_lightmap_mode` M
//!   `0x6C2830`); everything else, and everything when unavailable, mode 3
//!   (default lighting).
//! - Image per draw: `cluster render info[c].bitmap index` /
//!   `instance render info[i].bitmap index`; −1 binds `default_2d`.
//! - Clusters and instance definitions are one section each, so their meshes
//!   are clusters first, then definitions: cluster `c` is mesh `c`,
//!   definition `d` mesh `clusters + d`.

use blam_tags::game::GameId;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::geometry::geometry_definitions_new::GeometryMaterial;
use blam_tags_definitions::structures::instanced_geometry_definitions::StructureInstancedGeometryInstance;
use blam_tags_definitions::structures::structure_bsp_definitions::StructureMarker as MarkerRecord;

use crate::geometry::geometry_definitions::{GeometrySource, LevelGeometry, MeshOwner, UNOWNED};
use crate::geometry::geometry_definitions_halo2::{SectionStats, bucket_vertex, read_section};
use crate::geometry::lightprobe_definitions::Sh9Rgb;
use crate::scenario::scenario_lightmap::{
    LightmapBsp, LightmapKind, LightmapRecord, LightmapRecordKind, ObjectProbe, PerVertexBlock, PerVertexEncoding,
};
use crate::structures::structures::{
    InstanceDefinitionInfo, InstanceFlagsByName, InstanceInfo, LightmappingPolicy, MeshInfo, StructureBspModel, StructureClusterInfo,
    StructureError, StructureMarker, WaterDefinition, WaterPartRef, field_index, first_int, first_real, flag_named, index16, read_environment_objects, read_leaves, tag_ref, tag_ref_field,
};
use crate::tag_files::decode_block;

const GAME: GameId = GameId::Halo2;

/// What reading a Halo 2 BSP found, for the census.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo2ReadStats {
    /// The structure checksum the engine compares (sbsp +12) and the one the
    /// clusters carry (`checksum from structure`).
    pub root_checksum: u32,
    pub cluster_checksum: Option<u32>,
    pub lightmap_checksum: Option<u32>,
    /// `groups[0].flags` bit 1, the "merged" runtime mark.
    pub lightmap_merged_mark: bool,
    pub sections: SectionStats,
    /// Sections whose lighting flags say `has lm colors`.
    pub color_sections: usize,
    /// Water definitions whose `section` block holds a section.
    pub water_sections: usize,
}

/// A Halo 2 structure BSP with its geometry and lightmap (`ltmp`).
pub fn structure_bsp_read_halo2(sbsp: &TagFile, ltmp: Option<&TagFile>) -> Result<(StructureBspModel, LevelGeometry, LightmapBsp), StructureError> {
    structure_bsp_read_halo2_with_stats(sbsp, ltmp).map(|(m, g, l, _)| (m, g, l))
}

/// The structure checksum at sbsp +12, where the game keeps it (the pad after
/// `import info`; 1-h2 §3.1), read little-endian.
fn root_checksum(root: &TagStruct<'_>) -> u32 {
    root.raw().get(12..16).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// [`structure_bsp_read_halo2`] with what it found along the way.
pub fn structure_bsp_read_halo2_with_stats(
    sbsp: &TagFile,
    ltmp: Option<&TagFile>,
) -> Result<(StructureBspModel, LevelGeometry, LightmapBsp, Halo2ReadStats), StructureError> {
    let root = sbsp.root();
    let mut stats = Halo2ReadStats::default();
    let cluster_block = root.field_path("clusters").and_then(|f| f.as_block()).ok_or_else(|| StructureError::Missing("clusters".into()))?;
    stats.cluster_checksum = cluster_block.element(0).and_then(|c| c.read_int_any("checksum from structure")).map(|v| v as u32);
    stats.root_checksum = root_checksum(&root);
    // A tag whose pad is empty keeps the checksum on its clusters alone.
    let import_checksum = if stats.root_checksum != 0 { stats.root_checksum } else { stats.cluster_checksum.unwrap_or(0) };

    let group = ltmp.and_then(|l| l.root().descend("lightmap groups[0]"));
    stats.lightmap_checksum = group.as_ref().and_then(|g| g.read_int_any("structure checksum")).map(|v| v as u32);
    stats.lightmap_merged_mark = group.as_ref().and_then(|g| g.read_int_any("flags")).is_some_and(|f| f & 0x2 != 0);
    let swap = stats.lightmap_checksum == Some(import_checksum) && !stats.lightmap_merged_mark;
    let bitmap_group = group.as_ref().and_then(|g| tag_ref_field(g, "bitmap group"));
    let lightmaps_available = swap && bitmap_group.is_some();

    let cluster_count = cluster_block.len();
    let def_block = root.field_path("instanced geometries definitions").and_then(|f| f.as_block());
    let def_count = def_block.as_ref().map_or(0, |b| b.len());

    // Geometry: each cluster and definition section, from the lightmap copy
    // when it swaps in.
    let ltmp_clusters = group.as_ref().and_then(|g| g.field("clusters").and_then(|f| f.as_block()));
    let ltmp_poops = group.as_ref().and_then(|g| g.field("poop definitions").and_then(|f| f.as_block()));
    let mut meshes = Vec::with_capacity(cluster_count + def_count);
    let mut mesh_infos = Vec::with_capacity(cluster_count + def_count);
    let mut add = |section: Option<TagStruct<'_>>, info: Option<TagStruct<'_>>, owner: MeshOwner, stats: &mut Halo2ReadStats| {
        let (mesh, s) = match section {
            Some(section) => read_section(&section, info.as_ref(), owner),
            None => read_section(&root, None, owner),
        };
        stats.sections.parts += s.parts;
        stats.sections.list_parts += s.list_parts;
        stats.sections.dropped_triangles += s.dropped_triangles;
        stats.color_sections += usize::from(s.has_lightmap_colors);
        mesh_infos.push(MeshInfo {
            vertex_type: mesh.vertex_type,
            part_count: mesh.parts.len() as u32,
            ..MeshInfo::default()
        });
        meshes.push(mesh);
    };
    for ci in 0..cluster_count {
        let (section, info) = if swap {
            let e = ltmp_clusters.as_ref().and_then(|b| b.element(ci));
            (
                e.as_ref().and_then(|e| e.field_path("cache data[0]/geometry").and_then(|f| f.as_struct())),
                e.as_ref().and_then(|e| e.field("geometry info").and_then(|f| f.as_struct())),
            )
        } else {
            let e = cluster_block.element(ci);
            (
                e.as_ref().and_then(|e| e.field_path("cluster data[0]/section").and_then(|f| f.as_struct())),
                e.as_ref().and_then(|e| e.field("section info").and_then(|f| f.as_struct())),
            )
        };
        add(section, info, MeshOwner::Cluster(ci as u16), &mut stats);
    }
    for di in 0..def_count {
        let (section, info) = if swap {
            let e = ltmp_poops.as_ref().and_then(|b| b.element(di));
            (
                e.as_ref().and_then(|e| e.field_path("cache data[0]/geometry").and_then(|f| f.as_struct())),
                e.as_ref().and_then(|e| e.field("geometry info").and_then(|f| f.as_struct())),
            )
        } else {
            let e = def_block.as_ref().and_then(|b| b.element(di));
            (
                e.as_ref().and_then(|e| e.field_path("render info/render data[0]/section").and_then(|f| f.as_struct())),
                e.as_ref().and_then(|e| e.field_path("render info/section info").and_then(|f| f.as_struct())),
            )
        };
        add(section, info, MeshOwner::InstanceDefinition(di as u16), &mut stats);
    }
    // Water: the definitions' own sections, after the clusters' and
    // definitions' meshes. Kit tags leave them empty (the game builds the
    // surface around the camera), so usually nothing is added.
    let water_block = root.field_path("water definitions").and_then(|f| f.as_block());
    let mut water = Vec::new();
    let mut water_definitions = Vec::new();
    for w in water_block.iter().flat_map(|b| b.iter()) {
        let section = w.field("section").and_then(|f| f.as_block()).and_then(|b| b.element(0));
        let mesh = section.as_ref().map(|_| (cluster_count + def_count + stats.water_sections) as u16);
        if let Some(section) = section {
            stats.water_sections += 1;
            add(Some(section), None, UNOWNED, &mut stats);
        }
        let rgb = |name: &str| w.read_rgb(name);
        let real = |name: &str| w.read_real(name).unwrap_or(0.0);
        water_definitions.push(WaterDefinition {
            shader: tag_ref_field(&w, "shader"),
            mesh,
            fov: real("fov"),
            height: real("height"),
            horizon_color: rgb("horizon color"),
            sun_spot_color: rgb("sun spot color"),
            reflection_tint: rgb("reflection tint"),
            refraction_tint: rgb("refraction tint"),
            sun_specular_power: real("sun specular power"),
            reflection_bump_scale: real("reflection bump scale"),
            refraction_bump_scale: real("refraction bump scale"),
            fresnel_scale: real("fresnel scale"),
            fog_near: real("fog near"),
            fog_far: real("fog far"),
        });
    }
    for d in &water_definitions {
        if let Some(m) = d.mesh {
            let parts = meshes.get(m as usize).map_or(0, |mesh| mesh.parts.len());
            water.extend((0..parts).map(|p| WaterPartRef { mesh: m, part: p as u16 }));
        }
    }
    let geometry = LevelGeometry { source: if swap { GeometrySource::LightmapCopy } else { GeometrySource::Structure }, meshes };

    // Metadata.
    let clusters = cluster_block
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            let index8 = |name: &str| c.read_int_any(name).filter(|&v| v >= 0).map(|v| v as i16);
            StructureClusterInfo {
                mesh: Some(ci as u16),
                portals: portal_indices(&c),
                sky: index8("scenario sky index"),
                visible_sky: index8("scenario visible sky index"),
                atmosphere: index8("scenario atmospheric fog index"),
                camera_fx: None,
                weather: index8("weather"),
                bounds: [c.read_real_bounds("bounds x"), c.read_real_bounds("bounds y"), c.read_real_bounds("bounds z")],
                instance_buckets: instance_indices(&c),
                ..StructureClusterInfo::default()
            }
        })
        .collect();
    let definitions: Vec<InstanceDefinitionInfo> = def_block
        .as_ref()
        .map(|b| {
            b.iter()
                .enumerate()
                .map(|(di, d)| InstanceDefinitionInfo {
                    mesh: Some((cluster_count + di) as u16),
                    compression_index: None,
                    bounding_sphere_center: d.read_point3d("bounding sphere center"),
                    bounding_sphere_radius: d.read_real("bounding sphere radius").unwrap_or(0.0),
                    checksum: d.read_int_any("checksum").unwrap_or(0) as i32,
                    ..InstanceDefinitionInfo::default()
                })
                .collect()
        })
        .unwrap_or_default();
    let (instance_records, _) = decode_block::<StructureInstancedGeometryInstance>(root, "instanced geometry instances", GAME);
    let instances: Vec<InstanceInfo> = instance_records
        .iter()
        .map(|i| InstanceInfo {
            definition: i.definition_block_index.index.and_then(|d| u16::try_from(d).ok()),
            transform: blam_tags::math::RealMatrix4x3 { scale: i.scale, forward: i.forward, left: i.left, up: i.up, position: i.position },
            flags: InstanceFlagsByName {
                not_for_render: flag_named(&i.flags, "not for render"),
                render_only: flag_named(&i.flags, "render only"),
                collidable: flag_named(&i.flags, "collidable"),
                not_in_lightprobes: flag_named(&i.flags, "not in lightprobes"),
                ..InstanceFlagsByName::default()
            },
            lightmapping_policy: i.lightmapping_policy.name().map(LightmappingPolicy::from_name).unwrap_or_default(),
            name: i.name.0.clone(),
            ..InstanceInfo::default()
        })
        .collect();
    // The runtime world sphere (the skipped `sizeof(real_point3d)` and
    // `sizeof(real)` at +60 and +72 that the cluster walk tests,
    // `0x671BE0`): the definition's sphere through the instance's transform
    // `[inferred: the writer was not read]`.
    let mut instances = instances;
    for instance in &mut instances {
        let Some(d) = instance.definition.and_then(|d| definitions.get(usize::from(d))) else { continue };
        let t = &instance.transform;
        let c = d.bounding_sphere_center;
        instance.world_sphere_center = blam_tags::math::RealPoint3d {
            x: t.position.x + t.scale * (c.x * t.forward.i + c.y * t.left.i + c.z * t.up.i),
            y: t.position.y + t.scale * (c.x * t.forward.j + c.y * t.left.j + c.z * t.up.j),
            z: t.position.z + t.scale * (c.x * t.forward.k + c.y * t.left.k + c.z * t.up.k),
        };
        instance.world_sphere_radius = d.bounding_sphere_radius * t.scale;
    }
    let (materials, _) = decode_block::<GeometryMaterial>(root, "materials", GAME);
    let materials = materials.iter().map(|m| m.shader.as_ref().and_then(tag_ref).unwrap_or_default()).collect();
    let (marker_records, _) = decode_block::<MarkerRecord>(root, "markers", GAME);
    let markers = marker_records
        .into_iter()
        .map(|m| StructureMarker { name: m.name.unwrap_or_default(), rotation: m.rotation, position: m.position, marker_type: None, parameter: String::new() })
        .collect();

    let model = StructureBspModel {
        game: GAME,
        import_checksum,
        clusters,
        instances,
        definitions,
        materials,
        leaves: read_leaves(&root),
        markers,
        environment_objects: read_environment_objects(&root, GAME),
        water,
        meshes: mesh_infos,
        compression_info_count: 0,
        instance_geometry_tag_instance_count: None,
        external_reference_count: 0,
        bsp_index: None,
        water_definitions,
    };

    let lightmap = read_lightmap(group.as_ref(), &model, lightmaps_available, bitmap_group);
    Ok((model, geometry, lightmap, stats))
}

/// A cluster's `portals` block, each element's index.
/// A cluster's `instanced geometry indices`, as one bucket: the instances
/// the cluster lists. Halo 2 draws an instance when a visible cluster lists
/// it (`visibility_collection.cpp`, Sapien `0x671BE0`: per region cluster,
/// each of `cluster+172`'s indices not yet marked is tested against the
/// cluster's volumes, then marked); an instance no cluster lists is never
/// drawn.
pub(crate) fn instance_indices(cluster: &TagStruct<'_>) -> Vec<crate::structures::structures::InstanceBucket> {
    let instances: Vec<u16> = cluster
        .field("instanced geometry indices")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().filter_map(|i| first_int(&i).and_then(|v| index16(v as i64))).collect())
        .unwrap_or_default();
    if instances.is_empty() {
        return Vec::new();
    }
    vec![crate::structures::structures::InstanceBucket { mesh: None, definition: None, instances }]
}

pub(crate) fn portal_indices(cluster: &TagStruct<'_>) -> Vec<u16> {
    cluster
        .field("portals")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().filter_map(|p| first_int(&p).and_then(|v| index16(v as i64))).collect())
        .unwrap_or_default()
}

/// The lightmap group's records, buckets and probes.
fn read_lightmap(group: Option<&TagStruct<'_>>, model: &StructureBspModel, available: bool, bitmap_group: Option<crate::tag_files::TagRef>) -> LightmapBsp {
    let render_info = |name: &str| -> Vec<Option<i16>> {
        group
            .and_then(|g| g.field(name).and_then(|f| f.as_block()))
            .map(|b| b.iter().map(|e| e.read_int_any("bitmap index").map(|v| v as i16)).collect())
            .unwrap_or_default()
    };
    let cluster_bitmaps = render_info("cluster render info");
    let instance_bitmaps = render_info("instance render info");
    let bucket_refs: Vec<Option<(u16, u16)>> = group
        .and_then(|g| g.field("instance bucket refs").and_then(|f| f.as_block()))
        .map(|b| {
            b.iter()
                .map(|r| {
                    let bucket = field_index(&r, "bucket index")?;
                    let offset = r
                        .field("section offsets")
                        .and_then(|f| f.as_block())
                        .and_then(|o| o.element(0))
                        .and_then(|o| o.read_int_any("section offset"))
                        .unwrap_or(0) as u16;
                    Some((bucket, offset))
                })
                .collect()
        })
        .unwrap_or_default();
    let clusters = (0..model.clusters.len())
        .map(|ci| LightmapRecord {
            kind: if available { LightmapRecordKind::PerPixel } else { LightmapRecordKind::DefaultSky },
            bitmap_index: cluster_bitmaps.get(ci).copied().flatten(),
            ..LightmapRecord::default()
        })
        .collect();
    let instances = model
        .instances
        .iter()
        .enumerate()
        .map(|(ii, i)| {
            let bucket = bucket_refs.get(ii).copied().flatten();
            let kind = match (available, i.lightmapping_policy) {
                (false, _) => LightmapRecordKind::DefaultSky,
                (true, LightmappingPolicy::PerPixel | LightmappingPolicy::PerPixelShared | LightmappingPolicy::PerPixelSeparate) => {
                    LightmapRecordKind::PerPixel
                }
                (true, LightmappingPolicy::PerVertex) if bucket.is_some() => LightmapRecordKind::PerVertex,
                _ => LightmapRecordKind::DefaultSky,
            };
            LightmapRecord { kind, bitmap_index: instance_bitmaps.get(ii).copied().flatten(), bucket, ..LightmapRecord::default() }
        })
        .collect();
    let per_vertex = group
        .and_then(|g| g.field("geometry buckets").and_then(|f| f.as_block()))
        .map(|b| {
            b.iter()
                .map(|bucket| {
                    let flags = bucket.read_int_any("flags").unwrap_or(0);
                    let mut halves = Vec::new();
                    if let Some(raw) = bucket.field("raw vertices").and_then(|f| f.as_block()) {
                        halves.reserve(raw.len() * 12);
                        for v in raw.iter() {
                            for value in bucket_vertex(&v) {
                                let bits = value.to_bits();
                                halves.push(bits as u16);
                                halves.push((bits >> 16) as u16);
                            }
                        }
                    }
                    PerVertexBlock {
                        halves,
                        stride: 12,
                        encoding: PerVertexEncoding::Halo2Bucket,
                        vertex_buffer_index: -1,
                        hdr_scale: 0.0,
                        has_incident_direction: flags & 1 != 0,
                        has_color: flags & 2 != 0,
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let probes = group
        .and_then(|g| g.field("lighting environments").and_then(|f| f.as_block()))
        .map(|b| {
            b.iter()
                .map(|env| {
                    let mut sh = [[0.0f32; 9]; 3];
                    for (channel, name) in sh.iter_mut().zip(["red coefficients", "green coefficients", "blue coefficients"]) {
                        if let Some(a) = env.field(name).and_then(|f| f.as_array()) {
                            for (slot, e) in channel.iter_mut().zip(a.iter()) {
                                *slot = first_real(&e).unwrap_or(0.0);
                            }
                        }
                    }
                    Sh9Rgb(sh)
                })
                .collect()
        })
        .unwrap_or_default();
    // `scenery object bucket refs`, parallel to `scenery object info`: each
    // entry's bucket and its per-section first vertices (F16 H2-MAT).
    let scenery_buckets: Vec<Option<(u16, Vec<u16>)>> = group
        .and_then(|g| g.field("scenery object bucket refs").and_then(|f| f.as_block()))
        .map(|b| {
            b.iter()
                .map(|r| {
                    let bucket = field_index(&r, "bucket index")?;
                    let offsets = r
                        .field("section offsets")
                        .and_then(|f| f.as_block())
                        .map(|o| o.iter().map(|e| e.read_int_any("section offset").or_else(|| e.read_int_any("section offset*")).unwrap_or(0) as u16).collect())
                        .unwrap_or_default();
                    Some((bucket, offsets))
                })
                .collect()
        })
        .unwrap_or_default();
    let scenery_probes = group
        .and_then(|g| g.field("scenery object info").and_then(|f| f.as_block()))
        .map(|b| {
            b.iter()
                // The fields are `unique ID` and `origin BSP index` (field
                // names match exactly: `unique id` read every id as 0, so no
                // scenery ever found its entry).
                .enumerate()
                .map(|(i, s)| ObjectProbe {
                    unique_id: s.read_int_any("unique ID").unwrap_or(0) as i32,
                    origin_bsp: field_index(&s, "origin BSP index"),
                    object_type: s.read_int_any("type").map(|t| t.to_string()),
                    bucket: scenery_buckets.get(i).cloned().flatten(),
                    ..ObjectProbe::default()
                })
                .collect()
        })
        .unwrap_or_default();
    LightmapBsp {
        kind: LightmapKind::Halo2 { bitmaps: bitmap_group.unwrap_or_default(), truecolor: None },
        clusters,
        instances,
        per_vertex,
        probes,
        airprobes: Vec::new(),
        scenery_probes,
        machine_probes: Vec::new(),
        per_instance_uvs: Vec::new(),
        bsp_reference_index: -1,
        import_checksum: group.and_then(|g| g.read_int_any("structure checksum")).unwrap_or(0) as u32,
        mesh_count: (model.clusters.len() + model.definitions.len()) as u32,
        stored_probes: Vec::new(),
        flags: Vec::new(),
        compression_scalars: Vec::new(),
        floating_shadow: None,
        halo4_counts: None,
        compression_info_count: 0,
        material_bitmaps: Vec::new(),
        triangle_mapping: Vec::new(),
    }
}

// A lightmap's `lighting environments` as `prt_sample_lightprobes` reads them
// (F16 H2-MAT; from Baboon's next/level/halo2_compose). The lightmap read
// above keeps their coefficients alone (`Sh9Rgb`).

/// One of a Halo 2 lightmap's `lighting environments` (F16 H2-MAT): its
/// `sample_point`, its order-3 SH (red, green, blue) and its `bump
/// direction`, what `prt_sample_lightprobes` (M `0x6CA4C0`) reads of the
/// 220-byte element (+0, +12/+48/+84, +164).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H2Probe {
    pub point: [f32; 3],
    pub sh: [[f32; 9]; 3],
    pub bump: [f32; 3],
}

/// The probes of a lightmap tag's root: `lightmap groups[0]/lighting
/// environments` (`global_structure_lightmap_get` + 128, element 0, + 84).
pub fn h2_probes_of(root: &blam_tags::TagStruct<'_>) -> Vec<H2Probe> {
    fn field<'a>(s: &blam_tags::TagStruct<'a>, name: &str) -> Option<blam_tags::TagField<'a>> {
        s.field(name).or_else(|| s.field(&format!("{name}*")))
    }
    let Some(group) = field(root, "lightmap groups").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { return Vec::new() };
    let Some(block) = field(&group, "lighting environments").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|env| {
            let point = |name: &str| {
                let p = env.read_point3d(name);
                if p == blam_tags::math::RealPoint3d::ZERO { env.read_point3d(&format!("{name}*")) } else { p }
            };
            let p = point("sample_point");
            let b = env.read_vec3("bump direction");
            let mut sh = [[0.0f32; 9]; 3];
            for (channel, name) in sh.iter_mut().zip(["red coefficients", "green coefficients", "blue coefficients"]) {
                if let Some(array) = field(&env, name).and_then(|f| f.as_array()) {
                    for (k, slot) in channel.iter_mut().enumerate() {
                        *slot = array.element(k).and_then(|e| e.fields().next().and_then(|f| e.read_real(f.name()))).unwrap_or(0.0);
                    }
                }
            }
            H2Probe { point: [p.x, p.y, p.z], sh, bump: [b.i, b.j, b.k] }
        })
        .collect()
}

/// `prt_sample_lightprobes` (M `0x6CA4C0`) at `at`: one probe as it is;
/// else the nearest, and the nearest of those on the far side of `at` from
/// it (`(at − p)·(at − p0) ≤ 0`); `at` projected on the segment between
/// them, clamped, lerps the coefficients and the bump direction. `None`
/// with no probes (the game's green stand-in from below is not taken).
pub fn h2_probe_sample(probes: &[H2Probe], at: [f32; 3]) -> Option<([[f32; 9]; 3], [f32; 3])> {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let distance = |p: &H2Probe| dot(sub(p.point, at), sub(p.point, at));
    let (first, p0) = probes.iter().enumerate().fold(None, |best: Option<(usize, &H2Probe)>, (i, p)| match best {
        Some((_, b)) if distance(b) <= distance(p) => best,
        _ => Some((i, p)),
    })?;
    if probes.len() == 1 {
        return Some((p0.sh, p0.bump));
    }
    let away = sub(at, p0.point);
    let p1 = probes
        .iter()
        .enumerate()
        .filter(|(i, p)| *i != first && dot(sub(at, p.point), away) <= 0.0)
        .fold(None, |best: Option<&H2Probe>, (_, p)| match best {
            Some(b) if distance(b) <= distance(p) => best,
            _ => Some(p),
        });
    let Some(p1) = p1 else { return Some((p0.sh, p0.bump)) };
    let span = sub(p0.point, p1.point);
    let length = dot(span, span);
    let t = if length.sqrt() > 1e-4 { dot(span, sub(p0.point, at)) / length } else { 0.0 };
    if t <= 0.0 {
        return Some((p0.sh, p0.bump));
    }
    if t >= 1.0 {
        return Some((p1.sh, p1.bump));
    }
    let lerp = |a: f32, b: f32| (b - a) * t + a;
    let sh = std::array::from_fn(|c| std::array::from_fn(|k| lerp(p0.sh[c][k], p1.sh[c][k])));
    let bump = std::array::from_fn(|k| lerp(p0.bump[k], p1.bump[k]));
    Some((sh, bump))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// F16 H2-MAT: `prt_sample_lightprobes`' choice: one probe as it is;
    /// between the nearest and the nearest across from it, a lerp by the
    /// projection; past either end, that probe alone; the control, no
    /// probes, samples nothing.
    #[test]
    fn prt_probe_sampling_follows_the_game() {
        let probe = |x: f32, red: f32, bump: [f32; 3]| {
            let mut sh = [[0.0; 9]; 3];
            sh[0][0] = red;
            H2Probe { point: [x, 0.0, 0.0], sh, bump }
        };
        let a = probe(0.0, 1.0, [0.0, 0.0, 1.0]);
        let b = probe(10.0, 3.0, [1.0, 0.0, 0.0]);
        assert_eq!(h2_probe_sample(&[], [0.0; 3]), None);
        assert_eq!(h2_probe_sample(&[b], [-50.0, 0.0, 0.0]).map(|(sh, _)| sh[0][0]), Some(3.0));
        // 4 from a, 6 from b: a is nearest, b across; t = 0.4.
        let (sh, bump) = h2_probe_sample(&[a, b], [4.0, 0.0, 0.0]).unwrap();
        assert!((sh[0][0] - 1.8).abs() < 1e-5 && (bump[0] - 0.4).abs() < 1e-5 && (bump[2] - 0.6).abs() < 1e-5);
        // Outside the pair on a's side: no probe across, a alone.
        assert_eq!(h2_probe_sample(&[a, b], [-3.0, 0.0, 0.0]).map(|(sh, _)| sh[0][0]), Some(1.0));
        // A third probe on the same side as b but farther is not chosen.
        let c = probe(30.0, 9.0, [0.0; 3]);
        let (sh, _) = h2_probe_sample(&[c, a, b], [4.0, 0.0, 0.0]).unwrap();
        assert!((sh[0][0] - 1.8).abs() < 1e-5);
    }
}
