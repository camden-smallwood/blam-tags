//! Halo 4's water (`geometry::water::water_parts`) on the editing kit.
//!
//! The kit's BSPs and their prefab bodies have 44 cluster parts flagged `is
//! water surface`: `ca_gore_valley` 12, `z11_valhalla` 12, `ff92_valhalla` 12,
//! `ff155_breach` 5, `ff151_mezzanine` 2, `dlc_forge_island` 1. A loaded level
//! holds only the BSPs of its zone set, so fewer are found here; the counts
//! print.
//!
//! - Every part belongs to a cluster, and its corners are what the tag says
//!   when it is read row by row: the raw vertex the corner names, and the
//!   water vertex of the part's own index list. The control: the raw vertex
//!   after it is another one.
//! - `ca_warhouse` has no water.
//!
//! The kit's folder is `BLAM_TEST_H4EK`; without it the tests pass over.

use blam_sim::geometry::geometry_definitions::GeometrySource;
use blam_sim::geometry::water::{WaterCorner, WaterPart, water_parts};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs, LoadedBsp};
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags::{TagHandle, TagStruct};

const WITH_WATER: [&str; 6] = [
    r"levels\multi\ca_gore_valley\ca_gore_valley",
    r"levels\multi\z11_valhalla\z11_valhalla",
    r"levels\firefight\ff92_valhalla\ff92_valhalla",
    r"levels\dlc\ff155_breach\ff155_breach",
    r"levels\dlc\ff151_mezzanine\ff151_mezzanine",
    r"levels\dlc\dlc_forge_island\dlc_forge_island",
];

fn kit() -> Option<TagKit> {
    let root = kit_tags("BLAM_TEST_H4EK")?;
    let definitions_root = definitions_root();
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo4), definitions_root: definitions_root.clone() };
    Some(TagKit::of_source(&source, &definitions_root))
}

fn load(kit: &TagKit, scenario: &str) -> (Tags, Level) {
    let tags = kit.tags();
    let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
    let level = Level::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error:?}"));
    (tags, level)
}

/// The tag whose meshes the BSP draws, and the name of its render geometry.
fn drawn_tag(tags: &Tags, level: &Level, bsp: &LoadedBsp) -> Option<(TagHandle, &'static str)> {
    if bsp.geometry.source == GeometrySource::Structure {
        let structure = level.scenario.bsps.get(usize::from(bsp.index))?.structure.as_ref()?;
        return Some((tags.raw(structure).ok()?, "render geometry"));
    }
    let lightmap = tags.raw(level.scenario.settings.lightmap.as_ref()?).ok()?;
    let row = lightmap.root().elements("lightmap BSP references").get(usize::from(bsp.index)).copied()?;
    Some((tags.raw(row.reference("lightmap bsp data reference")?).ok()?, "imported geometry"))
}

fn near<const N: usize>(a: [f32; N], b: [f32; N]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3)
}

/// A mesh's rows, found by name and read one at a time.
struct TagRows<'a> {
    starts: Vec<TagStruct<'a>>,
    vertices: Vec<TagStruct<'a>>,
    water_indices: Vec<TagStruct<'a>>,
    water_vertices: Vec<TagStruct<'a>>,
}

impl<'a> TagRows<'a> {
    fn of(tag: &'a TagHandle, geometry: &str, mesh: u16) -> Self {
        let root = tag.root();
        let raw = format!("{geometry}/per mesh temporary[{mesh}]");
        Self {
            starts: root.elements(&format!("{geometry}/meshes[{mesh}]/water indices start")),
            vertices: root.elements(&format!("{raw}/raw vertices")),
            water_indices: root.elements(&format!("{raw}/raw water data[0]/raw water indices")),
            water_vertices: root.elements(&format!("{raw}/raw water data[0]/raw water vertices")),
        }
    }

    fn vertex_is(&self, vertex: u32, corner: &WaterCorner) -> bool {
        self.vertices.get(vertex as usize).is_some_and(|row| {
            let (position, color) = (row.read_point3d("position"), row.read_point3d("vertex color"));
            near([position.x, position.y, position.z], corner.position) && near([color.x], [corner.water_scale])
        })
    }

    /// Whether corner `at` of the part has the base texcoord of its water
    /// vertex.
    fn water_is(&self, part: &WaterPart, at: usize, corner: &WaterCorner) -> bool {
        let word = |rows: &[TagStruct<'_>], row: usize| rows.get(row).map(|row| usize::from(row.int("word") as u16));
        let water = word(&self.starts, usize::from(part.part)).and_then(|start| word(&self.water_indices, start + at)).and_then(|row| self.water_vertices.get(row));
        water.is_some_and(|row| {
            let base = row.read_point2d("base texcoord");
            near([base.x, base.y, 0.0], corner.base_texcoord)
        })
    }
}

#[test]
fn water_parts_are_what_the_tags_say() {
    let Some(kit) = kit() else { return };
    let mut levels_with_water = 0;
    for scenario in WITH_WATER {
        let (tags, level) = load(&kit, scenario);
        let parts = water_parts(&level, &tags);
        let triangles: usize = parts.iter().map(|part| part.triangles.len()).sum();
        eprintln!("{scenario}: {} water parts, {triangles} triangles", parts.len());
        levels_with_water += usize::from(!parts.is_empty());
        let (mut corners, mut next_is_same) = (0usize, 0usize);
        for part in &parts {
            let at = format!("{scenario}, BSP {} mesh {} part {}", part.bsp, part.mesh, part.part);
            assert!(part.cluster.is_some(), "{at}: no cluster");
            let bsp = level.bsps.iter().find(|bsp| bsp.index == part.bsp).unwrap_or_else(|| panic!("{at}: not a loaded BSP"));
            let (tag, geometry) = drawn_tag(&tags, &level, bsp).unwrap_or_else(|| panic!("{at}: no tag"));
            let rows = TagRows::of(&tag, geometry, part.mesh);
            for (k, corner) in part.triangles.iter().flatten().enumerate() {
                assert!(rows.vertex_is(corner.vertex_index, corner), "{at}: corner {k} is not raw vertex {}", corner.vertex_index);
                assert!(rows.water_is(part, k, corner), "{at}: corner {k} has another water vertex");
                corners += 1;
                next_is_same += usize::from(rows.vertex_is(corner.vertex_index + 1, corner));
            }
        }
        assert!(next_is_same * 10 <= corners, "{scenario}: {next_is_same} of {corners} corners are the next raw vertex as well");
    }
    assert!(levels_with_water >= 2, "{levels_with_water} levels with water");
}

#[test]
fn a_dry_level_has_no_water() {
    let Some(kit) = kit() else { return };
    let (tags, level) = load(&kit, r"levels\multi\ca_warhouse\ca_warhouse");
    assert!(water_parts(&level, &tags).is_empty());
}
