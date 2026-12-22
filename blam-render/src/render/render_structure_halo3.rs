//! Halo 3 / ODST cluster part visibility. Placed instances use their own
//! bucket collector and are never narrowed by these masks.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use blam_sim::geometry::geometry_definitions::GeometrySource;
use blam_sim::scenario::scenario_lightmap::{lightmap_bsp_validity, scenario_lightmap_read};
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_instance_group_visibility_reach::{MoppCode, MoppHits, MoppVariant, mopp_query_planes};
use blam_tags::TagStruct;

use crate::render::render_stages::{FrameDesc, StageKind};
use crate::render::render_structure::{InstanceOrigin, halo3_renderable_part};
use crate::render::render_visibility::{ClusterVolume, VisibilityRegionView};
use crate::render::views::render_player_view::{LevelSource, TRANSPARENTS_STAGE};

pub(crate) type ClusterPartMasks = HashMap<u32, Box<[usize]>>;

#[derive(Default)]
pub(crate) struct ClusterParts {
    clusters: HashMap<(u8, u16), Cluster>,
    frame: RwLock<Option<Arc<ClusterPartMasks>>>,
}

struct Cluster {
    instance: u32,
    mopp: PartMopp,
    /// Original tag part ordinals, in the submitted mesh's part order.
    draw_parts: Vec<usize>,
}

impl ClusterParts {
    pub(crate) fn read(level: &Level, source: &LevelSource, origins: &[InstanceOrigin]) -> Self {
        let provider = source.tags();
        let lightmaps = level.scenario.lightmap.as_ref().and_then(|r| provider.read_reference_shared(r).ok())
            .map(|tag| scenario_lightmap_read(&tag, level.scenario.game)).unwrap_or_default();
        let mut out = Self::default();
        for bsp in &level.bsps {
            let index = usize::from(bsp.index);
            let (tag, geometry) = match bsp.geometry.source {
                GeometrySource::Structure => (
                    level.scenario.bsps.get(index).and_then(|b| b.structure.as_ref()).and_then(|r| provider.read_reference_shared(r).ok()),
                    "render geometry",
                ),
                kind @ (GeometrySource::LightmapCopy | GeometrySource::PerVertexSet) => {
                    // Match level loading's choice before checking which
                    // imported geometry it actually used for this BSP.
                    let read = |refs: &[_]| refs.get(index).and_then(Option::as_ref).and_then(|r| provider.read_reference_shared(r).ok());
                    let valid = |tag: &blam_tags::TagFile| lightmap_bsp_validity(&bsp.structure, tag);
                    let pixel = read(&lightmaps.per_pixel).filter(|tag| valid(tag).any_valid(level.scenario.game));
                    let tag = pixel.or_else(|| read(&lightmaps.per_vertex)).filter(|tag| {
                        let validity = valid(tag);
                        if validity.per_pixel_valid(level.scenario.game) {
                            kind == GeometrySource::LightmapCopy
                        } else {
                            kind == GeometrySource::PerVertexSet && validity.per_vertex_set_valid()
                        }
                    });
                    (tag, "imported geometry")
                }
            };
            let Some(tag) = tag else { continue };
            let Some(geometry) = tag.root().field(geometry).and_then(|field| field.as_struct()) else { continue };
            let Some(rows) = geometry.field("per mesh mopp").and_then(|field| field.as_block()) else { continue };
            let Some(raw_meshes) = geometry.field("meshes").and_then(|field| field.as_block()) else { continue };
            for (instance, origin) in origins.iter().enumerate() {
                let InstanceOrigin::Cluster { bsp: origin_bsp, cluster } = *origin else { continue };
                if origin_bsp != bsp.index { continue; }
                let Some(mesh_index) = bsp.structure.clusters.get(usize::from(cluster)).and_then(|c| c.mesh).map(usize::from) else { continue };
                let Some(mesh) = bsp.geometry.meshes.get(mesh_index) else { continue };
                let Some(row) = rows.element(mesh_index) else { continue };
                let Some(raw_mesh) = raw_meshes.element(mesh_index) else { continue };
                let block_len = |name| raw_mesh.field(name).and_then(|field| field.as_block()).map_or(0, |block| block.len());
                let part_count = block_len("parts");
                if part_count != mesh.parts.len() { continue; }
                let Some(mopp) = PartMopp::read(&row, part_count, block_len("subparts")) else { continue };
                let draw_parts = mesh.parts.iter().enumerate().filter_map(|(part, data)| halo3_renderable_part(data).then_some(part)).collect();
                out.clusters.insert((origin_bsp, cluster), Cluster { instance: instance as u32, mopp, draw_parts });
            }
        }
        out
    }

    pub(crate) fn update(&self, region: Option<&VisibilityRegionView>) {
        let masks = region.filter(|_| !self.clusters.is_empty()).map(|region| {
            region.clusters.iter().filter_map(|reached| {
                let cluster = self.clusters.get(&reached.cluster)?;
                let parts = cluster.mopp.visible_parts(&reached.volumes)?;
                let draw_parts: Box<[usize]> = cluster.draw_parts.iter().enumerate()
                    .filter_map(|(draw, &tag_part)| parts[tag_part].then_some(draw)).collect();
                (draw_parts.len() < cluster.draw_parts.len()).then_some((cluster.instance, draw_parts))
            }).collect::<ClusterPartMasks>()
        }).filter(|masks| !masks.is_empty());
        *self.frame.write().unwrap() = masks.map(Arc::new);
    }

    pub(crate) fn select(&self, frame: &mut FrameDesc) {
        let Some(masks) = self.frame.read().unwrap().clone() else { return };
        for stage in &mut frame.stages {
            // These stages consume the camera's c_structure_renderer part
            // list. Independent shadow views, water and decorators do not.
            if matches!(stage.name, "halo3 albedo" | "halo3 static lighting" | TRANSPARENTS_STAGE) && matches!(stage.kind, StageKind::Draw) {
                stage.kind = StageKind::Halo3ClusterParts(Arc::clone(&masks));
            }
        }
    }
}

struct PartMopp {
    code: MoppCode,
    order: Vec<usize>,
    reorder: Vec<usize>,
}

impl PartMopp {
    fn read(row: &TagStruct<'_>, part_count: usize, subpart_count: usize) -> Option<Self> {
        if part_count == 0 || subpart_count == 0 { return None; }
        let table = row.field("mopp reorder table")?.as_block()?;
        let start = 2 * subpart_count;
        let map = |start| {
            (start..start + part_count).map(|i| usize::try_from(table.element(i)?.read_int_any("index")?).ok()).collect::<Option<Vec<_>>>()
        };
        let order = map(start)?;
        let reorder = map(start + part_count)?;
        if order.iter().enumerate().any(|(index, &part)| reorder.get(part) != Some(&index)) { return None; }
        let code = second_code(row.field("mopp code")?.as_data()?)?;

        // A loose tag may contain unsupported bytecode or a stale/partial
        // part tree. Enumerate a fully contained tree once and only narrow
        // rendering if every original part has a terminal.
        let mut hits = MoppHits::default();
        mopp_query_planes(&code, &[[0.0, 0.0, 0.0, 1.0]], MoppVariant::Flat, &mut hits).ok()?;
        let mut ids = hits.whole;
        ids.extend(hits.partial);
        ids.sort_unstable();
        if !ids.into_iter().eq(0..u32::try_from(part_count).ok()?) { return None; }
        Some(Self { code, order, reorder })
    }

    fn visible_parts(&self, volumes: &[ClusterVolume]) -> Option<Vec<bool>> {
        // Empty volume lists are not a projection query in the preview.
        if volumes.is_empty() { return None; }
        let mut hits = MoppHits::default();
        for volume in volumes {
            if volume.planes.is_empty() || !volume.planes.iter().flatten().all(|value| value.is_finite()) {
                return None;
            }
            mopp_query_planes(&self.code, &volume.planes, MoppVariant::Ranges, &mut hits).ok()?;
        }
        let mut visible = vec![false; self.order.len()];
        // MCC 0x180251A40 (ODST tag_test 0x140832870): ranges are endpoints in
        // tree order; partial keys are direct part IDs.
        for [first, last] in hits.ranges {
            let first = *self.reorder.get(first as u16 as usize)?;
            let last = *self.reorder.get(last as u16 as usize)?;
            for &part in self.order.get(first..=last)? {
                *visible.get_mut(part)? = true;
            }
        }
        for part in hits.partial {
            *visible.get_mut(part as usize)? = true;
        }
        Some(visible)
    }
}

/// MCC `0x180251BB4`: a 48-byte `hkMoppCode` header, then bytecode,
/// with the next header starting on a 16-byte boundary. The header's
/// offset/scale and byte count are stored little-endian in MCC loose tags.
fn second_code(data: &[u8]) -> Option<MoppCode> {
    const HEADER_BYTES: usize = 48;
    fn word(data: &[u8], at: usize) -> Option<u32> {
        Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
    }
    if word(data, 4)? & 0xffff != HEADER_BYTES as u32 { return None; }
    let first_end = HEADER_BYTES.checked_add(word(data, 40)? as usize)?;
    let second_at = first_end.checked_add(15)? & !15;
    let second = data.get(second_at..)?;
    if word(second, 4)? & 0xffff != HEADER_BYTES as u32 { return None; }
    let bytes = word(second, 40)? as usize;
    let offset = [f32::from_bits(word(second, 16)?), f32::from_bits(word(second, 20)?), f32::from_bits(word(second, 24)?)];
    let scale = f32::from_bits(word(second, 28)?);
    if bytes == 0 || !offset.iter().all(|v| v.is_finite()) || !scale.is_finite() || scale <= 0.0 { return None; }
    Some(MoppCode { offset, scale, data: second.get(HEADER_BYTES..HEADER_BYTES.checked_add(bytes)?)?.to_vec() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_visibility::RegionCluster;

    #[test]
    fn halo3_second_mopp_is_aligned_and_little_endian() {
        let mut blob = [0u8; 128];
        // The first 5-byte code occupies 64 padded bytes. Only the second
        // header's scale and offsets belong to the cluster part tree.
        blob[4..8].copy_from_slice(&0x0080_0030u32.to_le_bytes());
        blob[40..44].copy_from_slice(&5u32.to_le_bytes());
        blob[64 + 4..64 + 8].copy_from_slice(&0x0080_0030u32.to_le_bytes());
        for (offset, value) in [(16, -40.0f32), (20, 60.0), (24, -80.0), (28, 65536.0)] {
            blob[64 + offset..68 + offset].copy_from_slice(&value.to_le_bytes());
        }
        blob[104..108].copy_from_slice(&3u32.to_le_bytes());
        blob[112..115].copy_from_slice(&[0x30, 0x31, 0x32]);
        let code = second_code(&blob).unwrap();
        assert_eq!(code.offset, [-40.0, 60.0, -80.0]);
        assert_eq!(code.scale, 65536.0);
        assert_eq!(code.data, [0x30, 0x31, 0x32]);
        assert!(second_code(&blob[..64]).is_none());
        assert!(second_code(&blob[..114]).is_none());
    }

    fn four_parts() -> PartMopp {
        // Split at x=128, then 64/192. The tree orders tag parts 2, 0, 3, 1.
        PartMopp {
            code: MoppCode {
                offset: [0.0; 3],
                scale: 65_536.0,
                data: vec![16, 128, 128, 6, 16, 64, 64, 1, 50, 48, 16, 192, 192, 1, 51, 49],
            },
            order: vec![2, 0, 3, 1],
            reorder: vec![1, 3, 0, 2],
        }
    }

    #[test]
    fn halo3_cluster_parts_union_ranges_and_partial_hits_and_reset() {
        // The first volume admits tag parts 2 (whole) and 0 (partial); the
        // second admits 1 (partial). Tag part 2 is not a submitted mesh part.
        let volumes = vec![
            ClusterVolume { planes: vec![[1.0, 0.0, 0.0, 100.0]] },
            ClusterVolume { planes: vec![[-1.0, 0.0, 0.0, -220.0]] },
        ];
        let mopp = four_parts();
        assert_eq!(mopp.visible_parts(&volumes).unwrap(), [true, true, true, false]);
        assert_eq!(mopp.visible_parts(&volumes[..1]).unwrap(), [true, false, true, false]);
        assert!(mopp.visible_parts(&[]).is_none(), "a missing projection uses editor fallback");
        let view = VisibilityRegionView {
            clusters: vec![RegionCluster { cluster: (0, 0), volumes, ..RegionCluster::default() }],
        };
        let parts = ClusterParts {
            clusters: [((0, 0), Cluster { instance: 7, mopp, draw_parts: vec![0, 1, 3] })].into(),
            ..ClusterParts::default()
        };
        parts.update(Some(&view));
        assert_eq!(parts.frame.read().unwrap().as_ref().unwrap().get(&7).unwrap().as_ref(), [0, 1]);
        parts.update(None);
        assert!(parts.frame.read().unwrap().is_none(), "All Clusters clears the projection mask");
    }

    #[test]
    fn kit_halo3_and_odst_imported_geometry_contains_cluster_part_mopps() {
        use blam_tags::game::GameId;
        for (game, path, mesh_index, part_count, code_bytes) in [
            (GameId::Halo3, r"levels\multi\s3d_avalanche\s3d_avalanche", 318, 3, 35),
            (GameId::Halo3Odst, r"levels\atlas\sc110\sc110_000", 57, 6, 53),
        ] {
            let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { continue };
            let source = LevelSource {
                tags_root: tags,
                game,
                definitions_root: blam_tags::test_kits::definitions_root(),
                kit_root: None,
                host: crate::host::test_host(),
            };
            let provider = source.tags();
            let tag = provider.read_tag("scenario_lightmap_bsp_data", path).expect("stock lightmap BSP data");
            let root = tag.root();
            let meshes = root.field_path("imported geometry/meshes").unwrap().as_block().unwrap();
            let mesh = meshes.element(mesh_index).unwrap();
            let parts = mesh.field("parts").unwrap().as_block().unwrap().len();
            let subparts = mesh.field("subparts").unwrap().as_block().unwrap().len();
            let rows = root.field_path("imported geometry/per mesh mopp").unwrap().as_block().unwrap();
            let mopp = PartMopp::read(&rows.element(mesh_index).unwrap(), parts, subparts).expect("stock cluster part MOPP");
            assert_eq!((parts, mopp.code.data.len()), (part_count, code_bytes), "{game:?}");
            let containing = ClusterVolume { planes: vec![[0.0, 0.0, 0.0, 1.0]] };
            let disjoint = ClusterVolume { planes: vec![[0.0, 0.0, 0.0, -1.0]] };
            assert_eq!(mopp.visible_parts(&[containing]).unwrap(), vec![true; part_count], "{game:?}");
            assert_eq!(mopp.visible_parts(&[disjoint]).unwrap(), vec![false; part_count], "{game:?}");
        }
    }
}
