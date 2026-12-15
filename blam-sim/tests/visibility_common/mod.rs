//! Kit levels for the visibility gates: scenarios, their BSPs, collision
//! planes (package E-C's collision model) and a point locator over E-C's
//! `LevelCollision`. Scenario fields the gates need are read raw, as tests
//! may.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use blam_sim::physics::collisions::{BspCollision, LeafLocator, LevelCollision};
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::{BackendTags, TagProvider};
use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::math::{RealPlane3d, RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

/// `(variable, game)` of each kit with levels.
pub const KITS: [(&str, GameId); 6] = [
    ("BLAM_TEST_HCEEK", GameId::HaloCe),
    ("BLAM_TEST_H2EK", GameId::Halo2),
    ("BLAM_TEST_H3EK", GameId::Halo3),
    ("BLAM_TEST_ODSTEK", GameId::Halo3Odst),
    ("BLAM_TEST_HREK", GameId::HaloReach),
    ("BLAM_TEST_H4EK", GameId::Halo4),
];

pub fn kit(game: GameId) -> Option<BackendTags> {
    let var = KITS.iter().find(|(_, g)| *g == game)?.0;
    let tags = kit_tags(var)?;
    Some(BackendTags::kit_folder(game, tags, definitions_root()))
}

/// Every `.scenario` under a kit's tags folder, as tag paths (`\`-separated,
/// no extension), sorted.
pub fn scenarios(tags: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![tags.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "scenario") {
                let rel: PathBuf = path.strip_prefix(tags).unwrap().with_extension("");
                out.push(rel.to_string_lossy().replace('/', "\\"));
            }
        }
    }
    out.sort();
    out
}

/// The scenario's `structure bsps[]` paths (`None` where a reference is
/// empty).
pub fn bsp_paths(scenario: &TagFile) -> Vec<Option<String>> {
    let Some(block) = scenario.root().field("structure bsps").and_then(|f| f.as_block()) else { return Vec::new() };
    block.iter().map(|e| e.read_tag_ref_path("structure bsp").filter(|p| !p.is_empty())).collect()
}

/// Zone set `zs`'s BSP mask (`bsp zone flags`), Halo 3 onward.
pub fn zone_set_mask(scenario: &TagFile, zs: usize) -> Option<BspMask> {
    let block = scenario.root().field("zone sets").and_then(|f| f.as_block())?;
    let e = block.element(zs)?;
    Some(BspMask(e.read_int_any("bsp zone flags")? as u32))
}

pub fn zone_set_count(scenario: &TagFile) -> usize {
    scenario.root().field("zone sets").and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

/// The cutscene flags' names and positions.
pub fn cutscene_flags(scenario: &TagFile) -> Vec<(String, RealPoint3d)> {
    let Some(block) = scenario.root().field("cutscene flags").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|e| {
            let name = e.read_string_id("name").or_else(|| e.read_string("name")).unwrap_or_default();
            (name, e.read_point3d("position"))
        })
        .collect()
}

/// The scenario's sky count and each BSP's `default sky`.
pub fn skies(scenario: &TagFile) -> (usize, Vec<(BspIndex, Option<i16>)>) {
    let root = scenario.root();
    let count = root.field("skies").and_then(|f| f.as_block()).map_or(0, |b| b.len());
    let defaults = root
        .field("structure bsps")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .enumerate()
                .map(|(i, e)| (i as BspIndex, e.field("default sky").map(|_| e.read_block_index("default sky")).filter(|&s| s >= 0)))
                .collect()
        })
        .unwrap_or_default();
    (count, defaults)
}

/// The tests' locator over package E-C's [`LevelCollision`] (its leaf
/// walk, kd supernodes included for Reach and Halo 4).
#[derive(Default)]
pub struct TestLocator {
    pub collision: LevelCollision,
}

impl TestLocator {
    /// The leaf holding `p` in one BSP.
    pub fn leaf(&self, bsp: &BspCollision, p: RealPoint3d) -> Option<u32> {
        bsp.structure.bsp3d_test_point(p)
    }

    /// The cluster holding `p` in BSP `bsp` alone.
    pub fn cluster_in(&self, bsp: BspIndex, p: RealPoint3d) -> Option<u16> {
        let b = self.collision.bsp(bsp)?;
        b.cluster_of_leaf(self.leaf(b, p)?)
    }

    pub fn planes(&self, bsp: BspIndex) -> &[RealPlane3d] {
        self.collision.bsp(bsp).map_or(&[], |b| b.structure.planes.as_slice())
    }
}

impl LeafLocator for TestLocator {
    fn cluster_at(&self, active: BspMask, p: RealPoint3d) -> Option<ClusterReference> {
        self.collision
            .bsps
            .iter()
            .filter(|b| active.contains(b.index))
            .find_map(|b| self.leaf(b, p).map(|l| (b.index, b.cluster_of_leaf(l))))
            .and_then(|(bsp, c)| c.map(|cluster| ClusterReference { bsp, cluster }))
    }
}

/// A loaded level: the scenario and the BSPs of one zone set (or one BSP for
/// Halo CE and Halo 2).
pub struct Level {
    pub game: GameId,
    pub family: LevelFamily,
    pub path: String,
    pub scenario: TagFile,
    pub bsps: Vec<(BspIndex, TagFile)>,
    pub locator: TestLocator,
    /// BSPs whose collision E-C could not read.
    pub collision_errors: Vec<String>,
}

impl Level {
    /// The scenario at `path` with the BSPs of `mask` (missing BSPs are
    /// skipped).
    pub fn load(kit: &mut BackendTags, path: &str, mask: Option<BspMask>) -> Option<Level> {
        let game = kit.game();
        let family = LevelFamily::of(game)?;
        let scenario = kit.read_tag("scenario", path).ok()?;
        let paths = bsp_paths(&scenario);
        let mask = mask.unwrap_or(BspMask::single(0));
        let mut bsps = Vec::new();
        let mut locator = TestLocator::default();
        let mut collision_errors = Vec::new();
        for (i, p) in paths.iter().enumerate() {
            let i = i as BspIndex;
            let Some(p) = p else { continue };
            if !mask.contains(i) {
                continue;
            }
            let Ok(sbsp) = kit.read_tag("scenario_structure_bsp", p) else { continue };
            match BspCollision::from_structure_bsp(i, sbsp.root(), game) {
                Ok(c) => locator.collision.insert(c),
                Err(e) => collision_errors.push(format!("{p}: {e:?}")),
            }
            bsps.push((i, sbsp));
        }
        Some(Level { game, family, path: path.to_owned(), scenario, bsps, locator, collision_errors })
    }

    pub fn mask(&self) -> BspMask {
        self.bsps.iter().fold(BspMask::EMPTY, |m, (i, _)| m.with(*i))
    }

    pub fn planes(&self, bsp: BspIndex) -> &[RealPlane3d] {
        self.locator.planes(bsp)
    }
}

pub fn point(x: f32, y: f32, z: f32) -> RealPoint3d {
    RealPoint3d { x, y, z }
}

/// A unit vector perpendicular to `v`, for a camera's up.
pub fn perpendicular(v: RealVector3d) -> RealVector3d {
    let a = if v.k.abs() < 0.9 { RealVector3d { i: 0.0, j: 0.0, k: 1.0 } } else { RealVector3d { i: 1.0, j: 0.0, k: 0.0 } };
    let p = a - v * a.dot(v);
    p.normalized()
}
