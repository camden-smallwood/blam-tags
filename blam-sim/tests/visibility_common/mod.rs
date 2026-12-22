//! What the tests of levels share: a game's editing kit
//! (`blam_tags::test_kits::game_kit_tags`), documents over its files or without
//! any, and a level's BSPs without the objects, which a sweep over a whole kit
//! can afford.

#![allow(dead_code, reason = "each test binary that includes this module uses only part of it")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::physics::collisions::{LeafLocator, LevelCollision};
use blam_sim::scenario::scenario::ScenarioModel;
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs, LoadedLevel};
use blam_sim::structures::structure_runtime_decals::{DecalMesh, PlacedDecals};
use blam_sim::structures::structures::StructureBspModel;
use blam_sim::tag_files::runtime_tag::RuntimeTags;
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags::math::{RealBounds, RealPoint3d, RealVector3d};
use blam_tags::tag_file_backends::TagSource;
use blam_tags::tag_files::{TagFileName, TagFilesBackend, TagFilesError};
use blam_tags::test_kits::{definitions_root, game_kit_tags};
use blam_tags::{
    ChangeCause, ChangedParts, OpenTag, OpenTags, StoreId, TagChange, TagFile, TagInstances, TagInstancesPolicy, TagKey, TagStore, TagVersion,
};

/// The kits the sweeps over portals and clusters read. Halo 2 Anniversary's
/// levels are Halo 4's in every rule they ask.
pub const KITS: [GameId; 6] = [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4];

/// What the tables of a test keep of the tags nobody holds.
const KEPT_BYTES: usize = 256 << 20;

fn source(game: GameId) -> Option<TagSource> {
    Some(TagSource::LooseFolder { root: game_kit_tags(game)?, game: Some(game), definitions_root: definitions_root() })
}

/// `game`'s editing kit, or `None` (it says which variable to set).
pub fn kit(game: GameId) -> Option<TagKit> {
    Some(TagKit::of_source(&source(game)?, &definitions_root()))
}

/// Documents a test opens and edits, over a kit's files or alone.
pub struct Documents {
    pub kit: TagKit,
    open: OpenTags,
}

impl Documents {
    /// Over the files of `game`'s editing kit, which stay as they are.
    pub fn over_kit(game: GameId) -> Option<Self> {
        Some(Self::over(Arc::new(source(game)?)))
    }

    /// Without files: every tag that is not opened is missing.
    pub fn alone(game: GameId) -> Self {
        Self::over(Arc::new(NoTagFiles(game)))
    }

    fn over(files: Arc<dyn TagFilesBackend>) -> Self {
        let open = OpenTags::default();
        let store = TagStore::new(files, TagInstances::new(TagInstancesPolicy { kept_bytes: KEPT_BYTES }), open.clone());
        Self { kit: TagKit::new(store, definitions_root().into(), RuntimeTags::new(KEPT_BYTES)), open }
    }

    /// Opens `tag`, or puts it in the place of the one that is open under this
    /// name: each time a version no job has seen.
    pub fn open(&self, group: &[u8; 4], name: &str, tag: TagFile) -> TagKey {
        let key = self.key(group, name);
        self.put(&key, tag);
        key
    }

    pub fn key(&self, group: &[u8; 4], name: &str) -> TagKey {
        self.kit.tags().key((group, name)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The tag as it is now, open or on disk.
    pub fn now(&self, key: &TagKey) -> TagFile {
        let handle = self.kit.tags().raw(key).unwrap_or_else(|error| panic!("{}: {error}", key.name.as_str()));
        TagFile::clone(&handle.tag)
    }

    /// `edit` in the open document (or in the file, which is opened for it),
    /// and what a level is told about it.
    pub fn edit(&self, key: &TagKey, edit: impl FnOnce(&mut TagFile)) -> TagChange {
        let mut tag = self.now(key);
        edit(&mut tag);
        self.replace(key, tag, ChangeCause::Edit)
    }

    /// `tag` in the place of what is open under `key` now.
    pub fn replace(&self, key: &TagKey, tag: TagFile, cause: ChangeCause) -> TagChange {
        let before = self.kit.tags().raw(key).unwrap_or_else(|error| panic!("{}: {error}", key.name.as_str()));
        let parts = ChangedParts::between(&before.tag, &tag, 256);
        let to = self.put(key, tag);
        TagChange { tag: key.clone(), from: before.version.clone(), to, parts, cause, settled: true }
    }

    fn put(&self, key: &TagKey, tag: TagFile) -> TagVersion {
        static OPENED: AtomicU64 = AtomicU64::new(1);
        let version = TagVersion::Document { id: OPENED.fetch_add(1, Ordering::Relaxed), revision: 0 };
        self.open.set(key.clone(), OpenTag { tag: Arc::new(tag), version: version.clone() });
        version
    }
}

/// A store without a file.
struct NoTagFiles(GameId);

impl TagFilesBackend for NoTagFiles {
    fn store_id(&self) -> StoreId {
        StoreId::of(self.root_directory_path(), Some(self.0), None)
    }

    fn game(&self) -> Option<GameId> {
        Some(self.0)
    }

    fn root_directory_path(&self) -> &Path {
        Path::new("")
    }

    fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
        Err(TagFilesError::NotFound(format!("{}: no such tag", tag.name).into()))
    }

    fn tag_version(&self, _: &TagFileName) -> TagVersion {
        TagVersion::Missing
    }

    fn tag_file_read_only(&self, _: &TagFileName) -> bool {
        true
    }

    fn tag_file_path(&self, _: &TagFileName) -> Option<PathBuf> {
        None
    }

    fn tag_file_name_from_path(&self, _: &Path) -> Option<TagFileName> {
        None
    }
}

/// Every scenario of a kit as a tag path, sorted.
pub fn scenarios(kit: &TagKit) -> Vec<String> {
    tags_of(kit, "scenario")
}

/// Every tag of a group's `extension` in a kit's folder as a tag path, sorted.
pub fn tags_of(kit: &TagKit, extension: &str) -> Vec<String> {
    let root = kit.store().backend().root_directory_path().to_path_buf();
    let mut found = Vec::new();
    let mut folders = vec![root.clone()];
    while let Some(folder) = folders.pop() {
        for path in std::fs::read_dir(&folder).into_iter().flatten().flatten().map(|entry| entry.path()) {
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|found| found == extension) {
                let name = path.strip_prefix(&root).unwrap_or(&path).with_extension("");
                found.push(name.to_string_lossy().replace('/', "\\"));
            }
        }
    }
    found.sort();
    found
}

/// What a level of the tests is loaded with: Sapien's own choice where nothing
/// is chosen.
pub fn inputs(scenario: &str, selection: Option<BspSelection>) -> LevelInputs<'_> {
    LevelInputs { scenario, selection, creation: CreationOptions::default(), previous: None, threads: 4 }
}

/// The level without its assembly and its objects' tables.
pub fn level(tags: &Tags, scenario: &str, selection: Option<BspSelection>) -> Level {
    Level::load(tags, &inputs(scenario, selection)).unwrap_or_else(|error| panic!("{scenario}: {error}"))
}

/// The whole level.
pub fn loaded_level(tags: &Tags, scenario: &str, selection: Option<BspSelection>) -> LoadedLevel {
    LoadedLevel::load(tags, &inputs(scenario, selection)).unwrap_or_else(|error| panic!("{scenario}: {error}"))
}

/// The scenario and BSPs of it, without lightmaps, meshes or objects.
pub struct BspSet {
    pub scenario: ScenarioModel,
    pub bsps: Vec<(BspIndex, Arc<StructureBspModel>)>,
    pub collision: LevelCollision,
}

impl BspSet {
    /// The scenario at `path` with the BSPs of zone set `zone_set`, or with BSP
    /// 0 where it has no zone sets. A BSP that cannot be read is left out, as
    /// the level leaves it out.
    pub fn load(tags: &Tags, path: &str, zone_set: u16) -> Option<Self> {
        let scenario = Self::scenario(tags, path)?;
        let mask = scenario.zone_sets.get(usize::from(zone_set)).map_or(BspMask::single(0), |set| set.bsps);
        Some(Self::of(tags, scenario, |index| mask.contains(index)))
    }

    /// The scenario at `path` with every BSP it names.
    pub fn whole(tags: &Tags, path: &str) -> Option<Self> {
        Some(Self::of(tags, Self::scenario(tags, path)?, |_| true))
    }

    fn scenario(tags: &Tags, path: &str) -> Option<ScenarioModel> {
        ScenarioModel::load(tags, path).map_err(|error| eprintln!("{path}: {error:?}")).ok()
    }

    fn of(tags: &Tags, scenario: ScenarioModel, wanted: impl Fn(BspIndex) -> bool) -> Self {
        let mut set = Self { scenario, bsps: Vec::new(), collision: LevelCollision::new() };
        for (index, row) in (0..).zip(set.scenario.bsps.iter()) {
            let Some(structure) = row.structure.as_ref().filter(|_| wanted(index)) else { continue };
            let Some(bsp) = tags.noted(tags.runtime::<StructureBspModel>(structure, &())) else { continue };
            set.collision.insert(index, Arc::clone(&bsp.parts.collision));
            set.bsps.push((index, bsp));
        }
        set
    }

    /// The cluster holding `point` in BSP `bsp`, whatever else holds it too.
    pub fn cluster_in(&self, bsp: BspIndex, point: RealPoint3d) -> Option<u16> {
        self.collision.cluster_at(BspMask::single(bsp), point).map(|found| found.cluster)
    }
}

/// A decal is at most this many pieces.
const PIECES_PER_DECAL: usize = 16;

/// What holds for a level's decals in every game that places them: each piece
/// is a mesh of a system that was read, has at least one cluster membership,
/// and stands by cluster, then by decal, then by row of the system.
pub fn check_decals(name: &str, level: &Level, decals: &PlacedDecals) {
    let mut named = vec![0usize; decals.meshes.len()];
    let list_by_hit_only = matches!(level.scenario.game, GameId::Halo4 | GameId::Halo2Amp);
    for (cluster, meshes) in &decals.clusters {
        let cluster_count = level.bsp(cluster.bsp).map_or(0, |bsp| bsp.structure.clusters.len());
        assert!(usize::from(cluster.cluster) < cluster_count, "{name}: decal list for inactive cluster {cluster:?}");
        assert!(meshes.is_sorted_by(|a, b| a < b), "{name}: repeated or out-of-order meshes in {cluster:?}");
        for &index in meshes {
            let mesh = decals.meshes.get(index as usize).unwrap_or_else(|| panic!("{name}: no mesh {index}"));
            if list_by_hit_only {
                assert_eq!(mesh.cluster, *cluster, "{name}: mesh {index}");
            }
            named[index as usize] += 1;
        }
    }
    assert!(named.iter().all(|&times| times > 0 && (!list_by_hit_only || times == 1)), "{name}: a mesh with the wrong cluster membership");
    let mut pieces: BTreeMap<(BspIndex, u32, u16), usize> = BTreeMap::new();
    for mesh in &decals.meshes {
        *pieces.entry((mesh.cluster.bsp, mesh.scenario_decal, mesh.decal)).or_default() += 1;
        assert!((mesh.scenario_decal as usize) < level.scenario.decals.len(), "{name}");
        assert!(decals.systems[usize::from(mesh.system)].1.is_some(), "{name}: decal {} of a system that was not read", mesh.scenario_decal);
        let bsp = level.bsp(mesh.cluster.bsp).unwrap_or_else(|| panic!("{name}: decal {} in BSP {}, which is not active", mesh.scenario_decal, mesh.cluster.bsp));
        assert!(usize::from(mesh.cluster.cluster) < bsp.structure.clusters.len(), "{name}: {:?}", mesh.cluster);
        assert!(mesh.instance.is_none_or(|instance| usize::from(instance) < bsp.structure.instances.len()), "{name}: {:?}", mesh.instance);
        assert!(mesh.indices.len() >= 3, "{name}: {} indices", mesh.indices.len());
        assert!(mesh.indices.iter().all(|index| usize::from(*index) < mesh.vertices.len()), "{name}: an index past the vertices");
    }
    let most = pieces.values().copied().max().unwrap_or(0);
    assert!(most <= PIECES_PER_DECAL, "{name}: a decal of {most} pieces");
    let place = |mesh: &DecalMesh| (mesh.cluster.bsp, mesh.cluster.cluster, mesh.scenario_decal, mesh.decal);
    assert!(decals.meshes.is_sorted_by_key(place), "{name}: the meshes are not in their order");
}

pub fn point(x: f32, y: f32, z: f32) -> RealPoint3d {
    RealPoint3d { x, y, z }
}

/// The middle of a cluster's bounds. `None`: empty bounds, stored as infinity.
pub fn center_of([x, y, z]: [RealBounds; 3]) -> Option<RealPoint3d> {
    let middle = |bounds: RealBounds| (bounds.lower + bounds.upper) / 2.0;
    let center = point(middle(x), middle(y), middle(z));
    (center.x.is_finite() && center.y.is_finite() && center.z.is_finite()).then_some(center)
}

/// A unit vector perpendicular to `v`, for a camera's up.
pub fn perpendicular(v: RealVector3d) -> RealVector3d {
    let a = if v.k.abs() < 0.9 { RealVector3d { i: 0.0, j: 0.0, k: 1.0 } } else { RealVector3d { i: 1.0, j: 0.0, k: 0.0 } };
    let p = a - v * a.dot(v);
    p.normalized()
}
