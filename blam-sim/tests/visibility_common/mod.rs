//! Kit levels for the visibility gates: scenarios, their BSPs, collision
//! planes and a point locator of the tests' own.
//!
//! The locator walks each BSP's collision `bsp3d nodes` itself (all three
//! layouts, and Halo 2's opaque 8-byte node) so the gates run before package
//! E-C's `LevelCollision` lands; it is a test helper, not the engine's
//! locator. It reads the tags raw, as tests may.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use blam_sim::physics::collisions::LeafLocator;
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::{KitFolder, TagProvider};
use blam_tags::TagFile;
use blam_tags::TagStruct;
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

pub fn kit(game: GameId) -> Option<KitFolder> {
    let var = KITS.iter().find(|(_, g)| *g == game)?.0;
    let tags = kit_tags(var)?;
    Some(KitFolder::new(game, tags, definitions_root()))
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

/// One BSP's collision tree, as the tests walk it.
pub enum Nodes {
    /// Halo CE and the large layout: plane, back, front; a negative child is
    /// a leaf (`child & 0x7FFFFFFF`), −1 outside.
    Large(Vec<[i32; 3]>),
    /// Halo 2 onward's packed node: plane s16, children s24; bit 23 marks a
    /// leaf, 0xFFFFFF is outside.
    Small(Vec<(u32, u32, u32)>),
}

/// A kd supernode (Reach, Halo 4): 15 split values over a 4-level heap,
/// 16 children, and 2 bits of axis per split. In memory the children follow
/// the splits and the axis word comes last (Halo 4 360
/// `bsp3d_super_nodes_test_point_internal` `0x82A2C220`, axis at dword 31,
/// `bsp3d_kd_super_node_child_index_get` = `2n + 1 + side`), whatever the
/// tag definition's field names say.
pub struct SuperNode {
    pub splits: [f32; 15],
    pub children: [i32; 16],
    pub axes: u32,
}

pub struct BspCollision {
    pub bsp: BspIndex,
    pub nodes: Nodes,
    pub supernodes: Vec<SuperNode>,
    pub planes: Vec<RealPlane3d>,
    pub leaf_clusters: Vec<u16>,
}

impl BspCollision {
    /// The leaf holding `p`: front where `n·p − d ≥ 0`.
    pub fn leaf(&self, p: RealPoint3d) -> Option<u32> {
        let side = |plane: usize| {
            let pl = self.planes.get(plane)?;
            Some(pl.i * p.x + pl.j * p.y + pl.k * p.z - pl.d >= 0.0)
        };
        match &self.nodes {
            Nodes::Large(nodes) => {
                let mut node = 0i32;
                for _ in 0..nodes.len().max(1) {
                    let [plane, back, front] = *nodes.get(node as usize)?;
                    let child = if side(plane as usize)? { front } else { back };
                    if child == -1 {
                        return None;
                    }
                    if child < 0 {
                        return Some((child as u32) & 0x7FFF_FFFF);
                    }
                    node = child;
                }
                None
            }
            Nodes::Small(nodes) => {
                let mut node = 0u32;
                if !self.supernodes.is_empty() {
                    let mut sn = 0usize;
                    let child = loop {
                        let s = self.supernodes.get(sn)?;
                        let mut n = 0usize;
                        for _ in 0..4 {
                            let axis = ((s.axes >> (2 * n)) & 3) as usize;
                            let v = [p.x, p.y, p.z][axis.min(2)];
                            n = 2 * n + 1 + usize::from(v - s.splits[n] >= 0.0);
                        }
                        let c = s.children[n - 15];
                        if (c as u32) & 0xC000_0000 != 0 {
                            break c;
                        }
                        sn = c as usize;
                    };
                    if child < 0 {
                        return (child != -1).then_some((child as u32) & 0x7F_FFFF);
                    }
                    node = (child as u32) & 0xBFFF_FFFF;
                }
                for _ in 0..nodes.len().max(1) {
                    let (plane, back, front) = *nodes.get(node as usize)?;
                    let child = if side(plane as usize)? { front } else { back };
                    if child == 0xFF_FFFF {
                        return None;
                    }
                    if child & 0x80_0000 != 0 {
                        return Some(child & 0x7F_FFFF);
                    }
                    node = child;
                }
                None
            }
        }
    }

    pub fn cluster(&self, p: RealPoint3d) -> Option<u16> {
        self.leaf(p).and_then(|l| self.leaf_clusters.get(l as usize).copied())
    }
}

/// The tests' locator over the loaded BSPs: index order, first leaf wins.
#[derive(Default)]
pub struct TestLocator {
    pub bsps: Vec<BspCollision>,
}

impl LeafLocator for TestLocator {
    fn cluster_at(&self, active: BspMask, p: RealPoint3d) -> Option<ClusterReference> {
        let mut bsps: Vec<&BspCollision> = self.bsps.iter().filter(|b| active.contains(b.bsp)).collect();
        bsps.sort_by_key(|b| b.bsp);
        bsps.into_iter().find_map(|b| b.cluster(p).map(|c| ClusterReference { bsp: b.bsp, cluster: c }))
    }
}

/// The collision BSP struct of a structure BSP: inline `collision bsp[0]`
/// (Halo CE, Halo 2), else the resource's `collision bsp[0]` when that block
/// has one element, else its `large collision bsp[0]`.
fn collision_struct<'a>(root: &TagStruct<'a>, family: LevelFamily) -> Option<(TagStruct<'a>, bool)> {
    match family {
        LevelFamily::Halo1 | LevelFamily::Halo2 => Some((root.descend("collision bsp[0]")?, false)),
        _ => {
            let raw = root.descend("resource interface/raw_resources[0]/raw_items")?;
            if raw.field("collision bsp").and_then(|f| f.as_block()).is_some_and(|b| b.len() == 1) {
                Some((raw.descend("collision bsp[0]")?, false))
            } else {
                Some((raw.descend("large collision bsp[0]")?, true))
            }
        }
    }
}

/// The BSP's collision planes, nodes and leaf clusters.
pub fn bsp_collision(sbsp: &TagFile, bsp: BspIndex, family: LevelFamily) -> Option<BspCollision> {
    let root = sbsp.root();
    let (c, large) = collision_struct(&root, family)?;
    let planes: Vec<RealPlane3d> =
        c.field("planes").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| e.read_plane3d("plane")).collect()).unwrap_or_default();
    let node_block = c.field("bsp3d nodes").and_then(|f| f.as_block())?;
    let nodes = if family == LevelFamily::Halo1 || large {
        Nodes::Large(
            node_block
                .iter()
                .map(|e| {
                    [
                        e.read_int_any("plane").unwrap_or(-1) as i32,
                        e.read_int_any("back child").unwrap_or(-1) as i32,
                        e.read_int_any("front child").unwrap_or(-1) as i32,
                    ]
                })
                .collect(),
        )
    } else if family == LevelFamily::Halo2 {
        // An opaque 8-byte node: plane s16, back s24, front s24, in the
        // tag's byte order; take the order whose first node is in range.
        let raws: Vec<&[u8]> = node_block.iter().map(|e| e.raw()).collect();
        let decode = |r: &[u8], le: bool| {
            let u16v = if le { u16::from_le_bytes([r[0], r[1]]) } else { u16::from_be_bytes([r[0], r[1]]) } as u32;
            let c24 = |b: &[u8]| if le { u32::from_le_bytes([b[0], b[1], b[2], 0]) } else { u32::from_be_bytes([0, b[0], b[1], b[2]]) };
            (u16v, c24(&r[2..5]), c24(&r[5..8]))
        };
        let plausible = |le: bool| {
            raws.iter().take(64).all(|r| {
                let (p, b, f) = decode(r, le);
                let ok = |c: u32| c == 0xFF_FFFF || c & 0x80_0000 != 0 || (c as usize) < raws.len();
                (p as usize) < planes.len() && ok(b) && ok(f)
            })
        };
        let le = plausible(true) || !plausible(false);
        Nodes::Small(raws.iter().map(|r| decode(r, le)).collect())
    } else {
        Nodes::Small(
            node_block
                .iter()
                .map(|e| {
                    let v = e.read_int_any("node data designator").unwrap_or(-1) as i64 as u64;
                    ((v & 0xFFFF) as u32, ((v >> 16) & 0xFF_FFFF) as u32, ((v >> 40) & 0xFF_FFFF) as u32)
                })
                .collect(),
        )
    };
    let leaf_clusters = match root.field("leaves") {
        Some(f) => match f.as_data() {
            Some(bytes) => bytes.iter().map(|&b| u16::from(b)).collect(),
            None => f.as_block().map(|b| b.iter().map(|e| e.read_int_any("cluster").unwrap_or(-1) as u16).collect()).unwrap_or_default(),
        },
        None => Vec::new(),
    };
    let supernodes = c
        .field("bsp3d supernodes")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let mut splits = [0f32; 15];
                    let mut ints = Vec::new();
                    for (i, f) in e.fields().enumerate() {
                        if i < 15 {
                            splits[i] = e.read_real(f.name()).unwrap_or(0.0);
                        } else if let Some(x) = e.read_int_any(f.name()) {
                            ints.push(x as i64 as u32);
                        }
                    }
                    let alt = std::env::var_os("VIS_ALT").is_some();
                    let (first, axes) = if alt { (1, 0) } else { (0, 16) };
                    let mut children = [0i32; 16];
                    for (k, c) in children.iter_mut().enumerate() {
                        *c = ints.get(k + first).copied().unwrap_or(0) as i32;
                    }
                    SuperNode { splits, children, axes: ints.get(axes).copied().unwrap_or(0) }
                })
                .collect()
        })
        .unwrap_or_default();
    Some(BspCollision { bsp, nodes, supernodes, planes, leaf_clusters })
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
}

impl Level {
    /// The scenario at `path` with the BSPs of `mask` (missing BSPs are
    /// skipped).
    pub fn load(kit: &mut KitFolder, path: &str, mask: Option<BspMask>) -> Option<Level> {
        let game = kit.game();
        let family = LevelFamily::of(game)?;
        let scenario = kit.read_tag("scenario", path).ok()?;
        let paths = bsp_paths(&scenario);
        let mask = mask.unwrap_or(BspMask::single(0));
        let mut bsps = Vec::new();
        let mut locator = TestLocator::default();
        for (i, p) in paths.iter().enumerate() {
            let i = i as BspIndex;
            let Some(p) = p else { continue };
            if !mask.contains(i) {
                continue;
            }
            let Ok(sbsp) = kit.read_tag("scenario_structure_bsp", p) else { continue };
            if let Some(c) = bsp_collision(&sbsp, i, family) {
                locator.bsps.push(c);
            }
            bsps.push((i, sbsp));
        }
        Some(Level { game, family, path: path.to_owned(), scenario, bsps, locator })
    }

    pub fn mask(&self) -> BspMask {
        self.bsps.iter().fold(BspMask::EMPTY, |m, (i, _)| m.with(*i))
    }

    pub fn planes(&self, bsp: BspIndex) -> &[RealPlane3d] {
        self.locator.bsps.iter().find(|b| b.bsp == bsp).map_or(&[], |b| b.planes.as_slice())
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
