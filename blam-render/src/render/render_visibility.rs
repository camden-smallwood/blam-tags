//! What a view sees of a world: the portal walk of a level ([`walk_level`])
//! and the plain frustum ([`cull_all`], [`cull_from`]).
//!
//! The walk goes from the camera's cluster through the portals that the level's
//! doors leave open, and gives the clusters it reached with the volumes they
//! are seen through. The rules after it are the engine's
//! (`c_visibility_collection`, H3 MCC `0x180250E14`):
//! - Reaching a cluster draws its structure mesh.
//! - A placed structure instance is reached through the lists of the visible
//!   clusters. Its stored world sphere is tested against that cluster's
//!   volumes, then faded; an alpha of 0 is not drawn. It is drawn once, however
//!   many clusters list it.
//! - An object is in every cluster its sphere reaches from the one that holds
//!   it (`object_reconnect_to_map`, `cluster_partition_reconnect`,
//!   `structure_clusters_in_sphere`; Reach through its BSPs' super node
//!   trees, `object_clusters_in_sphere`), and its sphere is tested against
//!   the volumes of those. One outside the map is in none and is not drawn.
//! - A decal draws with its cluster, without a test of its own (Halo CE
//!   `rasterizer_decals_draw`, haloce_mcc tag_test `0x842B50`; Halo 2 MCC
//!   Sapien `0xA711E0`; Halo 3 `c_decal_system::submit`, halo3.dll
//!   `0x1801C0DEC`). Halo 4 (Sapien `0x14050BEC0`) and Halo 2 Anniversary
//!   (Sapien `0x14050A050`) draw every decal of the level.
//! - The sky draws when any cluster is visible. Which of several skies, and
//!   what else follows the camera (rain, imposters, levels of detail), is each
//!   game's own and comes after the walk.
//!
//! Instances tagged [`DrawableTags::RIG`] are in no set: only the stages that
//! were made for them draw them.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::physics::collisions::{LeafLocator, LevelCollision};
use blam_sim::render::render_view::{View, mat_vec, view_frame_of};
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask};
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::cluster_partitions::{MAXIMUM_CLUSTERS_PER_OBJECT, casts_lightmap_shadow, engine_point, object_clusters_in_sphere};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structures::StructureBspModel;
use blam_sim::visibility::visibility_collection::{
    CameraClusterState, OutsideRule, PortalGraph, VisibilityRegion, VisibilityRules, starting_cluster,
};
use blam_sim::visibility::visibility_doors_level::LevelDoors;
use blam_sim::visibility::visibility_portal_activation::PortalActivity;
use blam_sim::visibility::visibility_portal_traversal::visibility_build_region;
use blam_sim::visibility::visibility_portal_traversal_halo1::limit_volumes;
use blam_sim::visibility::visibility_projections_and_volumes::{
    SphereTest, VisibilityProjection, VisibilityVolume, visibility_volume_test_sphere,
};
use blam_tags::game::{GameFamily, GameId};
use blam_tags::math::real_math::{Aabb, BoundingSphere, dot, minus, plane_distance, unit_or_unchanged};
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::effects::effect_feed::effect_pvs_row;
use crate::render::render_game_frame::ViewContext;
use crate::render::render_instance::DrawableTags;
use crate::render::render_rules::RenderRules;
use crate::render::render_structure::{InstanceOrigin, SceneOrigins};
use crate::render::render_world::{ClusterLists, WorldRef};
use crate::render::views::render_view_frame::ViewInput;

/// Decals, whichever pass draws them.
const DECALS: DrawableTags = DrawableTags::DECAL.union(DrawableTags::DECAL_LIT).union(DrawableTags::DECAL_BUMP);

/// A set of instance slots.
#[derive(Debug, Clone, Default)]
pub(crate) struct SlotBits(Vec<u64>);

impl SlotBits {
    /// `false`: `slot` was in the set already.
    pub(crate) fn insert(&mut self, slot: u32) -> bool {
        let (word, bit) = Self::place(slot);
        if word >= self.0.len() {
            self.0.resize(word + 1, 0);
        }
        let new = self.0[word] & bit == 0;
        self.0[word] |= bit;
        new
    }

    pub(crate) fn contains(&self, slot: u32) -> bool {
        let (word, bit) = Self::place(slot);
        self.0.get(word).is_some_and(|bits| bits & bit != 0)
    }

    /// Empties the set and keeps its memory.
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    fn place(slot: u32) -> (usize, u64) {
        (slot as usize / 64, 1 << (slot % 64))
    }
}

/// What survives culling.
#[derive(Debug, Clone, Default)]
pub struct VisibleSet {
    /// Instance slot and fade (0 < fade <= 1), in the order the walk reached
    /// them. That order decides ties.
    pub instances: Vec<(u32, f32)>,
    /// Part choices of this view where they differ from the instance's own
    /// (level of detail by distance or size), sorted by slot.
    pub parts: Vec<(u32, Arc<[u16]>)>,
    /// Halo 2: what stands in the cluster that owns the visible sky, taken out of
    /// [`Self::instances`]: it draws in the place the sky gives it, takes no
    /// fog, and no light's or shadow's collection has it (0x671700 adds that
    /// cluster to the camera's alone).
    pub with_sky: Vec<(u32, f32)>,
    pub(crate) occluder_filter: OccluderFilter,
    /// The slots of [`Self::instances`], with their number when the set was
    /// made.
    pub(super) members: OnceLock<(usize, SlotBits)>,
}

impl VisibleSet {
    pub(crate) fn new(instances: Vec<(u32, f32)>, parts: Vec<(u32, Arc<[u16]>)>) -> Self {
        Self { instances, parts, ..Self::default() }
    }

    pub fn parts_of(&self, slot: u32) -> Option<&Arc<[u16]>> {
        let at = self.parts.binary_search_by_key(&slot, |(slot, _)| *slot).ok()?;
        Some(&self.parts[at].1)
    }

    /// Moves the slots that `carried` accepts to [`Self::with_sky`].
    pub(crate) fn part_with_sky(&mut self, carried: impl Fn(u32) -> bool) {
        let (with_sky, instances) = std::mem::take(&mut self.instances).into_iter().partition(|&(slot, _)| carried(slot));
        (self.with_sky, self.instances) = (with_sky, instances);
        self.members = OnceLock::new();
    }

    /// Whether `slot` is in [`Self::instances`], over a bit set that the first
    /// call makes. Ask when the list is finished: a list that was made shorter
    /// or longer since is searched from end to end.
    pub fn contains(&self, slot: u32) -> bool {
        let (count, members) = self.members.get_or_init(|| {
            let mut members = SlotBits::default();
            for &(slot, _) in &self.instances {
                members.insert(slot);
            }
            (self.instances.len(), members)
        });
        if *count == self.instances.len() {
            members.contains(slot)
        } else {
            self.instances.iter().any(|&(listed, _)| listed == slot)
        }
    }
}

/// View controls that can remove geometry from the depth buffer even when
/// the camera and the queried structure rows did not change.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct OccluderFilter {
    pub hidden: Arc<[ObjectType]>,
    pub left_out: Arc<[ObjectIndex]>,
    pub only: Option<Arc<[u32]>>,
    pub layers_off: u32,
    pub all_clusters: bool,
}

impl From<&ViewInput> for OccluderFilter {
    fn from(input: &ViewInput) -> Self {
        Self {
            hidden: input.hidden.clone(),
            left_out: Arc::clone(&input.left_out),
            only: input.only.clone(),
            layers_off: input.layers.off,
            all_clusters: input.all_clusters,
        }
    }
}

/// What the camera sees of a world.
#[derive(Debug, Clone, Default)]
pub struct VisibleLevel {
    pub set: VisibleSet,
    /// The clusters the walk reached, in its order; every cluster when all are
    /// shown.
    pub clusters: Vec<ClusterReference>,
    /// The cluster the walk started from. `None`: the camera has never been in
    /// a leaf, and Halo CE and Halo 2 then draw nothing.
    pub start: Option<ClusterReference>,
    /// The camera is in no leaf at the moment ([`Self::start`] is then the last
    /// good cluster). Halo 2 draws no sky and no sky flares then (`0x826D70`),
    /// Halo CE and ODST keep the sky (`0x504B40`, `0x140879320`); Halo CE and
    /// Halo 2 draw the collision outline.
    pub outside: bool,
    /// The walk hit a limit of the game: clusters are missing.
    pub overflowed: bool,
    /// What the walk found, for all who ask more of it than the set. `None`
    /// when there was no walk: an object preview, all clusters shown.
    pub walk: Option<Arc<Walk>>,
}

/// `projection.z_far` is what the portals were tested with; `far` what the
/// collected things are.
#[derive(Debug, Clone)]
pub struct Walk {
    pub region: VisibilityRegion,
    pub projection: VisibilityProjection,
    pub far: Option<f32>,
    /// Halo CE and Halo 2: the objects that hang on nothing and that the walk
    /// collected, in that order, also those of which nothing draws. Empty for
    /// the others.
    pub roots: Vec<ObjectIndex>,
    /// Halo 3, ODST and Reach: the objects whose shadow may show, ascending
    /// ([`SHADOW_BOUNDS_SCALE`]). Halo 4 and Halo 2 Anniversary: those whose own
    /// sphere shows (Halo 4 Sapien `0x140B47310`). Empty for the others.
    pub casters: Vec<ObjectIndex>,
    /// Halo 4 and Halo 2 Anniversary: every object that a reached cluster
    /// lists, ascending. One with `requires shadow bounds visibility test`
    /// casts without being seen.
    pub listed: Vec<ObjectIndex>,
}

/// Halo 3, ODST and Reach look for an object's shadow in a cluster that lists the
/// object, through that cluster's volumes, by its sphere three times as wide
/// (Halo 3 Sapien `0x1407748A0`, `0x140775380`, `0x1408279B0`; ODST Sapien
/// `0x1407FDD80`, `0x1407FE950`; Reach Sapien `0x140A53F80`, `0x140A80520`,
/// `0x140BA6490`).
const SHADOW_BOUNDS_SCALE: f32 = 3.0;

/// What a walk's region lets one see.
struct Collected {
    /// Each instance once.
    set: VisibleSet,
    /// [`Walk::roots`].
    roots: Vec<ObjectIndex>,
    /// [`Walk::casters`].
    casters: Vec<ObjectIndex>,
    /// [`Walk::listed`].
    listed: Vec<ObjectIndex>,
}

/// How far the walk sees from this cluster, when that is nearer than the
/// picture's far plane. `portals`: the portals stop there too (Halo CE: only
/// without a visible sky model, `0x896530`; Halo 2: yes).
#[derive(Debug, Clone, Copy, Default)]
pub struct WalkLimit {
    pub far: Option<f32>,
    pub portals: bool,
}

/// The walk's data of one level: portals, leaves, doors, and what each cluster
/// holds.
pub struct LevelVisibility {
    rules: &'static VisibilityRules,
    pub(super) portals: Arc<PortalGraph>,
    collision: Arc<LevelCollision>,
    active: BspMask,
    /// Only objects in the active clusters are active ([`activates_by_pvs`]).
    activates: bool,
    /// The portals the doors leave open at rest.
    activity: PortalActivity,
    /// Whose instances are culled by the sphere their tag stores
    /// ([`Self::listed_only`]); empty for the other games.
    structures: Vec<(BspIndex, Arc<StructureBspModel>)>,
    kept: Mutex<Kept>,
}

/// Whether Sapien activates the objects of the scenario at `path` by the PVS
/// of the camera's cluster. A game that is no campaign has all of its clusters
/// active:
/// - Halo 3 and ODST: `object_should_be_active` asks for the game's mode
///   (`0x1409578B0`, `0x1409F3880`), and Sapien runs every scenario as a
///   campaign (`main_game_launch` `0x140416C80`, `0x14047BCF0`);
/// - Reach: `game_new` (`0x1404BC0F0`) computes the masks for a campaign alone;
///   `main_game_launch` (`0x1404E76B0`) makes these three paths firefight;
/// - Halo 4, Halo 2 Anniversary: the same (`0x14052CBF0`, `0x140530790`);
///   `main_game_launch` (`0x1405528B0`, `0x140550E70`) makes `levels\multi\`
///   multiplayer and `levels\firefight\` firefight.
///
/// Halo CE has a mask of its own ([`LevelVisibility::extend_active_clusters`]).
fn activates_by_pvs(game: GameId, path: &str) -> bool {
    let path = path.replace('/', "\\").to_ascii_lowercase();
    let lies_in = |folders: &[&str]| folders.iter().any(|folder| path.contains(folder));
    match game {
        GameId::Halo3 | GameId::Halo3Odst => true,
        GameId::HaloReach => !lies_in(&[r"levels\firefight\", r"levels\dlc\ff_unearthed", r"levels\dlc\cex_ff_halo"]),
        GameId::Halo4 | GameId::Halo2Amp => !lies_in(&[r"levels\multi\", r"levels\firefight\"]),
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
    }
}

/// What is worked out from the world's rows and stays while they do.
#[derive(Default)]
struct Kept {
    index: Arc<RowIndex>,
    objects: ObjectPartition,
    /// Per-walk deduplication scratch, reused by the next view under the lock.
    seen: SlotBits,
    owners_seen: SlotBits,
}

impl VisibleLevel {
    /// The cluster the camera stands in now, for what asks 0x826D70 first:
    /// `None` outside the map, where [`Self::start`] is the last good one.
    pub(crate) fn camera_cluster(&self) -> Option<ClusterReference> {
        self.start.filter(|_| !self.outside)
    }

    /// Whether the view collected what `object` hangs on. Halo CE and Halo 2
    /// draw an object's widgets and those of its children with their root
    /// (Halo CE Sapien 0x66FAC0 collects it, 0x5E72C0 goes through its family;
    /// Halo 2 0x81FF80 and 0x8210B0), wherever the widget itself is. Always so
    /// without a walk, and for what a sky carries.
    pub(crate) fn collected_carrier(&self, objects: &ObjectStates, object: Option<ObjectIndex>) -> bool {
        let (Some(walk), Some(object)) = (&self.walk, object) else { return true };
        let placed = |object: ObjectIndex| objects.objects().get(object);
        let root = placed(object).map_or(object, |placed| placed.root);
        placed(root).is_some_and(|placed| matches!(placed.origin, ObjectOrigin::Sky { .. })) || walk.roots.contains(&root)
    }
}

impl LevelVisibility {
    /// `doors`: `None` leaves every portal open (Halo 2's `no-way` ones stay
    /// closed).
    pub fn new(level: &Level, doors: Option<LevelDoors>) -> Self {
        let rules = GameRules::of(Some(level.scenario.game)).visibility;
        let activity = doors.map_or_else(|| PortalActivity::all_open(&level.portals), |doors| doors.activity);
        let bsps = level.bsps.iter().filter(|_| Self::listed_only(rules));
        Self {
            rules,
            portals: Arc::clone(&level.portals),
            collision: Arc::clone(&level.collision),
            active: level.active,
            activates: activates_by_pvs(level.scenario.game, &level.scenario.path),
            activity,
            structures: bsps.map(|bsp| (bsp.index, Arc::clone(&bsp.structure))).collect(),
            kept: Mutex::default(),
        }
    }

    /// The clusters that are active for a simulation eye; none where it stands
    /// outside the map. Halo CE: the stored PVS of the eye's cluster, whichever
    /// way it looks and whatever its doors do. Every tick writes it into the
    /// players' globals at +C8h (Sapien `0x4C7B90`, `0x4CBB10`), from the camera
    /// (observer 0, `0x4DD4F0`) and not from a player. The others:
    /// [`Self::extend_walked_clusters`].
    pub(crate) fn extend_active_clusters(&self, view: &View, clusters: &mut Vec<ClusterReference>) {
        let start = self.collision.cluster_at(self.active, engine_point(view.position));
        match start.and_then(|start| self.active_row(start)) {
            Some(row) => clusters.extend(row),
            None => self.extend_walked_clusters(view, clusters),
        }
    }

    /// The clusters whose effects a view with its camera in `start` shows
    /// ([`effect_pvs_row`]). Where the game computes no masks it leaves
    /// `cluster_pvs` full ([`activates_by_pvs`]; Reach `0x1404BC0F0`, asserted
    /// each frame by `0x1404C2C80`), wherever the camera is: only an effect
    /// outside every BSP is hidden there.
    pub(crate) fn effect_pvs_row(&self, start: Option<ClusterReference>, all_clusters: bool) -> Option<Arc<[ClusterReference]>> {
        let full = match self.rules.family {
            GameFamily::Halo1 | GameFamily::Halo2 => false,
            GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => !self.activates,
        };
        if full && !all_clusters {
            return Some(self.portals.every_cluster().collect());
        }
        effect_pvs_row(&self.portals, start, all_clusters)
    }

    /// Whether an object of this level sleeps outside the active clusters.
    pub(crate) fn activates_objects(&self) -> bool {
        self.activates
    }

    /// The cluster whose stored PVS row is active for an eye at `position`,
    /// from Halo 3 on. An eye outside the map keeps its last cluster, as the
    /// picture's walk does ([`walk_level`]), so no object that a picture can
    /// show sleeps.
    pub(crate) fn activation_start(&self, position: [f32; 3], kept: &mut CameraClusterState) -> Option<ClusterReference> {
        starting_cluster(&*self.collision, &self.portals, self.active, engine_point(position), kept)
    }

    /// The clusters active around `start`: its stored PVS row, whichever way
    /// the eye looks (Halo 3 Sapien `0x140422150`, ODST `0x140432670`, Reach
    /// `0x1404B9BA0`, Halo 4 `0x14052A9A0`, Halo 2 Anniversary `0x140528FC0`).
    /// `None` where the level has no PVS.
    pub(crate) fn activation_row(&self, start: ClusterReference) -> Option<Vec<ClusterReference>> {
        self.portals.pvs_row(start)
    }

    /// Halo CE: the stored PVS row of `start`. `None` where the BSP has no PVS.
    fn active_row(&self, start: ClusterReference) -> Option<Vec<ClusterReference>> {
        match self.rules.family {
            GameFamily::Halo1 => self.portals.pvs_row(start),
            GameFamily::Halo2 | GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => None,
        }
    }

    /// Clusters a view reaches through the level's portals and doors, without
    /// gathering or culling any draws.
    pub(crate) fn extend_walked_clusters(&self, view: &View, clusters: &mut Vec<ClusterReference>) {
        let eye = engine_point(view.position);
        let Some(start) = self.collision.cluster_at(self.active, eye) else { return };
        let walk = self.portal_region(view, start, WalkLimit::default());
        clusters.extend(walk.region.clusters.into_iter().map(|reached| reached.cluster));
    }

    /// What a view reaches from `start` ([`Self::activation_start`]), as the
    /// picture's walk does.
    pub(crate) fn region_from(&self, view: &View, start: ClusterReference) -> VisibilityRegion {
        self.portal_region(view, start, WalkLimit::default()).region
    }

    /// Whether a view of this level submits the cheap emitters of the objects
    /// it collected alone (Reach Sapien `0x140BDC8B0`, Halo 4 `0x140C9AF70`,
    /// Halo 2 Anniversary `0x140C9E1F0`).
    pub(crate) fn submits_by_object(&self) -> bool {
        match self.rules.family {
            GameFamily::Reach | GameFamily::Halo4 => true,
            GameFamily::Halo1 | GameFamily::Halo2 | GameFamily::Halo3 => false,
        }
    }

    /// Adds those of `roots` that `view`, in cluster `start`, collects: a
    /// reached cluster that lists the object shows its sphere or, of one that
    /// casts, its shadow's (Reach Sapien `0x140A541B0`, `0x1408412E0`,
    /// `0x140A53F80`). The game then also asks whether the shadow's own box
    /// shows (`0x140BA6520`), which is not asked here. What stands in no cluster
    /// is in no list; a sky object goes with its sky, which every view may show.
    pub(crate) fn extend_seen_objects(
        &self, view: &View, start: ClusterReference, objects: &ObjectStates, roots: &[ObjectIndex], seen: &mut Vec<ObjectIndex>,
    ) {
        let walk = self.portal_region(view, start, WalkLimit::default());
        for &root in roots {
            if seen.contains(&root) {
                continue;
            }
            let Some(from) = objects.row(root).cluster else {
                if objects.objects().get(root).is_some_and(|object| matches!(object.origin, ObjectOrigin::Sky { .. })) {
                    seen.push(root);
                }
                continue;
            };
            let sphere = objects.attached_sphere(root);
            let casts = casts_lightmap_shadow(objects.objects(), root);
            let clusters = object_clusters_in_sphere(&self.portals, from, sphere, casts, MAXIMUM_CLUSTERS_PER_OBJECT);
            let radius = if casts { sphere.radius * SHADOW_BOUNDS_SCALE } else { sphere.radius };
            let shows = |volume: &VisibilityVolume| visibility_volume_test_sphere(volume, engine_point(sphere.center), radius) != SphereTest::Outside;
            let reached = walk.region.clusters.iter().filter(|reached| clusters.contains(&reached.cluster));
            if reached.map(|reached| walk.region.cluster_volumes(reached)).any(|volumes| volumes.is_empty() || volumes.iter().any(shows)) {
                seen.push(root);
            }
        }
    }

    /// The cluster that holds `point`.
    pub(crate) fn cluster_of(&self, point: [f32; 3]) -> Option<ClusterReference> {
        self.collision.cluster_at(self.active, engine_point(point))
    }

    /// The walk of a view that stands in a cluster, with no draws gathered.
    #[cfg(test)]
    pub(crate) fn walk_from(&self, view: &View, limit: WalkLimit) -> Option<Walk> {
        Some(self.portal_region(view, self.cluster_of(view.position)?, limit))
    }

    fn portal_region(&self, view: &View, start: ClusterReference, limit: WalkLimit) -> Walk {
        let mut projection = walk_projection(view);
        if let Some(far) = limit.far {
            if limit.portals {
                projection.z_far = Some(projection.z_far.map_or(far, |own| own.min(far)));
            } else if self.rules.family == GameFamily::Halo1 {
                // A visible CE sky model disables the portal distance test.
                // Receivers still use the finite distance stored in `Walk::far`.
                projection.z_far = None;
            }
        }
        let mut region = visibility_build_region(&self.portals, self.rules, &projection, start, &self.activity);
        if let Some(far) = limit.far.filter(|_| self.rules.family == GameFamily::Halo1) {
            limit_volumes(&mut region, &projection, far);
        }
        Walk { region, projection, far: limit.far, roots: Vec::new(), casters: Vec::new(), listed: Vec::new() }
    }

    /// Placed structure instances draw only from the list of a cluster, so one
    /// that no cluster lists never does, and are measured by the world sphere
    /// their tag stores: Halo 2 (MCC Sapien `0x671BE0`: the list at cluster
    /// +172, the sphere at +60 and +72) and Halo 3 with ODST (MCC
    /// `0x180250E14`, for the volumes and for the fade). The games after them
    /// collect theirs through instance groups.
    fn listed_only(rules: &VisibilityRules) -> bool {
        match rules.family {
            GameFamily::Halo2 | GameFamily::Halo3 => true,
            GameFamily::Halo1 | GameFamily::Reach | GameFamily::Halo4 => false,
        }
    }

    /// Every decal draws, whatever the walk reached.
    fn every_decal(&self) -> bool {
        match self.rules.family {
            GameFamily::Halo4 => true,
            GameFamily::Halo1 | GameFamily::Halo2 | GameFamily::Halo3 | GameFamily::Reach => false,
        }
    }

    /// A cluster's placed instances come before its mesh:
    /// [`DrawOrder::ClusterTwoPass`](crate::render::render_stages::DrawOrder::ClusterTwoPass)
    /// takes the cluster of an instance from the mesh that follows it.
    fn pieces_first(&self) -> bool {
        match self.rules.family {
            GameFamily::Halo3 | GameFamily::Reach => true,
            GameFamily::Halo1 | GameFamily::Halo2 | GameFamily::Halo4 => false,
        }
    }

    /// The world sphere the tag stores for a placed structure instance.
    fn stored_sphere(&self, origin: InstanceOrigin) -> Option<BoundingSphere> {
        match origin {
            InstanceOrigin::Instance { bsp, index } => {
                let (_, structure) = self.structures.iter().find(|(held, _)| *held == bsp)?;
                let instance = structure.instances.get(usize::from(index))?;
                let center = instance.world_sphere_center;
                Some(BoundingSphere { center: [center.x, center.y, center.z], radius: instance.world_sphere_radius })
            }
            InstanceOrigin::Cluster { .. } | InstanceOrigin::Layer { .. } => None,
        }
    }

    /// Halo 2 shader LOD uses the placement sphere or the authored cluster
    /// bounds (Sapien 0x673030 and 0x616CD0), regardless of which parts draw.
    pub(crate) fn halo2_shader_lod_sphere(&self, origin: InstanceOrigin) -> Option<(BoundingSphere, bool)> {
        match origin {
            InstanceOrigin::Instance { .. } => Some((self.stored_sphere(origin)?, true)),
            InstanceOrigin::Cluster { bsp, cluster } => {
                let (_, structure) = self.structures.iter().find(|(held, _)| *held == bsp)?;
                let bounds = structure.clusters.get(usize::from(cluster))?.bounds;
                let bounds = Aabb { min: bounds.map(|axis| axis.lower), max: bounds.map(|axis| axis.upper) };
                Some((bounds.sphere(), false))
            }
            InstanceOrigin::Layer { .. } => None,
        }
    }

    /// What is kept for `world`, made anew when rows or objects were added.
    fn kept(&self, world: WorldRef<'_>) -> MutexGuard<'_, Kept> {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if !kept.index.is_of(world) {
            let index = RowIndex::new(world, self);
            kept.objects = ObjectPartition { order: ListOrder::of(self.rules.family), ..ObjectPartition::new(index.owners.len()) };
            kept.index = Arc::new(index);
        }
        kept
    }

    fn index(&self, world: WorldRef<'_>) -> Arc<RowIndex> {
        Arc::clone(&self.kept(world).index)
    }

    /// Halo 2: adds the objects of `owner`, the cluster that owns the visible sky,
    /// to what a walk found, and gives the roots among them. The camera's
    /// collection takes them last, when the walk reached any cluster (end of
    /// 0x671700): from the two lists of the cluster (0x9C4E90, 0x9C4EE0), without
    /// a look at the portals or the sphere (0x6752A0), but none that has faded out
    /// where it really stands (0x81B3F0). Its lights and its structure are not
    /// added. One that the walk had met already goes with the sky as well
    /// (0x6749B0), and children go with their root (0x672760).
    pub(crate) fn collect_with_sky(
        &self, world: WorldRef<'_>, input: &ViewInput, owner: ClusterReference, visible: &mut VisibleLevel,
    ) -> Vec<ObjectIndex> {
        if visible.clusters.is_empty() {
            return Vec::new();
        }
        let mut kept = self.kept(world);
        let Kept { index, objects, .. } = &mut *kept;
        let index: &RowIndex = index;
        objects.update(&self.portals, world.objects, &index.owners);
        let placed = world.objects.objects();
        let stands_alone = |object: &ObjectIndex| {
            world.objects.row(*object).shown && placed.get(*object).is_some_and(|object| object.parent.is_none())
        };
        let roots: Vec<ObjectIndex> =
            objects.within(owner).iter().map(|&at| index.owners[at as usize].object).filter(stands_alone).collect();
        if roots.is_empty() {
            return roots;
        }
        let culler = Culler::new(world, input, &input.view, Some(index));
        let mut seen = SlotBits::default();
        visible.set.instances.iter().for_each(|&(slot, _)| {
            seen.insert(slot);
        });
        for root in &roots {
            let family = index.owners.iter().filter(|owner| placed.get(owner.object).is_some_and(|object| object.root == *root));
            for &slot in family.flat_map(|owner| &owner.slots) {
                if !seen.insert(slot) || !culler.shown(slot) {
                    continue;
                }
                let fade = culler.fade(slot, &culler.sphere(slot));
                if fade > 0.0 {
                    visible.set.instances.push((slot, fade));
                }
            }
        }
        visible.set.members = OnceLock::new();
        if let Some(walk) = &mut visible.walk {
            let walk = Arc::make_mut(walk);
            let new: Vec<ObjectIndex> = roots.iter().copied().filter(|root| !walk.roots.contains(root)).collect();
            walk.roots.extend(new);
        }
        roots
    }

    fn collect(
        &self, world: WorldRef<'_>, input: &ViewInput, region: &VisibilityRegion, limit: WalkLimit, outside: bool,
    ) -> Collected {
        let mut kept = self.kept(world);
        let Kept { index, objects, seen, owners_seen } = &mut *kept;
        let index: &RowIndex = index;
        objects.update(&self.portals, world.objects, &index.owners);
        seen.clear();
        owners_seen.clear();
        let mut found = Found {
            culler: Culler::new(world, input, &input.view, Some(index)),
            far: limit.far,
            structure_far: limit.far.filter(|_| !limit.portals),
            seen,
            instances: Vec::new(),
        };
        let mut roots = Vec::new();
        let mut casters = Vec::new();
        let mut listed = Vec::new();
        let pieces_first = self.pieces_first();
        let nothing = ClusterRows::default();
        for reached in &region.clusters {
            let volumes = region.cluster_volumes(reached);
            let placed = world.instances.placed_in(reached.cluster);
            let rows = index.clusters.get(&reached.cluster).unwrap_or(&nothing);
            let mut own = [&rows.structure, &rows.pieces, &rows.others];
            if pieces_first {
                own.swap(0, 1);
                for &slot in placed {
                    if world.instance(slot).tags.intersects(DrawableTags::INSTANCE) {
                        found.row(slot, volumes);
                    }
                }
            }
            for &slot in own.into_iter().flatten() {
                found.loaded_row(slot, volumes);
            }
            for &slot in placed {
                found.row(slot, volumes);
            }
            for &at in objects.within(reached.cluster) {
                let (Owner { object, slots }, sphere) = (&index.owners[at as usize], objects.places[at as usize].sphere);
                let caster_bounds = match self.rules.family {
                    GameFamily::Halo3 | GameFamily::Reach => Some(BoundingSphere { radius: sphere.radius * SHADOW_BOUNDS_SCALE, ..sphere }),
                    GameFamily::Halo4 => {
                        listed.push(*object);
                        Some(sphere)
                    }
                    GameFamily::Halo1 | GameFamily::Halo2 => None,
                };
                if caster_bounds.is_some_and(|bounds| found.sees(volumes, &bounds)) {
                    casters.push(*object);
                }
                if !owners_seen.contains(at) && found.sees(volumes, &sphere) {
                    owners_seen.insert(at);
                    if matches!(self.rules.family, GameFamily::Halo1 | GameFamily::Halo2)
                        && world.objects.row(*object).shown
                        && world.objects.objects().get(*object).is_some_and(|object| object.parent.is_none())
                    {
                        roots.push(*object);
                    }
                    for &slot in slots {
                        found.add(slot, &sphere);
                    }
                }
            }
            for &slot in &rows.decals {
                found.loaded_row(slot, volumes);
            }
        }
        if !region.clusters.is_empty() {
            let sky_shows = match self.rules.outside {
                OutsideRule::LastCluster => true,
                OutsideRule::LastClusterWithoutSky => !outside,
            };
            let sky = index.sky.iter().filter(|_| sky_shows);
            for &slot in index.decals.iter().chain(sky) {
                let sphere = found.culler.sphere(slot);
                found.add(slot, &sphere);
            }
        }
        // An object may be met in several clusters.
        for objects in [&mut casters, &mut listed] {
            objects.sort_unstable();
            objects.dedup();
        }
        Collected { set: VisibleSet::new(found.instances, Vec::new()), roots, casters, listed }
    }
}

/// The rows one cluster holds as loaded, by how the walk takes them; each list
/// ascending.
#[derive(Debug, Default)]
struct ClusterRows {
    /// The cluster's own mesh.
    structure: Vec<u32>,
    /// Placed structure instances.
    pieces: Vec<u32>,
    decals: Vec<u32>,
    others: Vec<u32>,
}

impl ClusterRows {
    fn put(&mut self, slot: u32, tags: DrawableTags) {
        let list = if tags.intersects(DrawableTags::INSTANCE) {
            &mut self.pieces
        } else if tags.intersects(DrawableTags::STRUCTURE) {
            &mut self.structure
        } else if tags.intersects(DECALS) {
            &mut self.decals
        } else {
            &mut self.others
        };
        list.push(slot);
    }

    fn sort(&mut self) {
        for list in [&mut self.structure, &mut self.pieces, &mut self.decals, &mut self.others] {
            list.sort_unstable();
        }
    }
}

/// The object whose sphere decides, and the rows of all it decides for.
#[derive(Debug)]
struct Owner {
    object: ObjectIndex,
    slots: Vec<u32>,
}

/// How the walk finds each row. It holds no transform, fade or view, so it
/// stays good while things move; a row that an edit replaced is found through
/// the clusters the edit gave it.
#[derive(Debug, Default)]
struct RowIndex {
    /// The numbers of rows and objects, and the lists it was made from.
    rows: usize,
    objects: usize,
    lists: Arc<ClusterLists>,
    clusters: HashMap<ClusterReference, ClusterRows>,
    sky: Vec<u32>,
    /// Those that draw whatever the walk reached.
    decals: Vec<u32>,
    /// Ascending by object.
    owners: Vec<Owner>,
    /// By slot: the sphere the tag stores for a placed structure instance.
    spheres: Vec<Option<BoundingSphere>>,
}

impl RowIndex {
    fn is_of(&self, world: WorldRef<'_>) -> bool {
        self.rows == world.instances.len() && self.objects == world.objects.len() && Arc::ptr_eq(&self.lists, &world.assets.clusters)
    }

    fn new(world: WorldRef<'_>, level: &LevelVisibility) -> Self {
        let WorldRef { assets, instances, objects } = world;
        let count = instances.len() as u32;
        let mut out = Self { rows: instances.len(), objects: objects.len(), lists: Arc::clone(&assets.clusters), ..Self::default() };
        let family = RenderRules::of(assets.game).family_sphere;
        let mut owners: BTreeMap<ObjectIndex, Vec<u32>> = BTreeMap::new();
        // What draws with a cluster.
        let mut clustered = SlotBits::default();
        for slot in 0..count {
            let row = instances.get(slot);
            if row.tags.intersects(DrawableTags::RIG) {
                continue;
            }
            if row.tags.intersects(DrawableTags::SKY) && row.cluster.is_none() {
                out.sky.push(slot);
            } else if let Some(object) = row.object.filter(|object| object.at() < objects.len()) {
                let root = objects.objects().get(object).map(|object| object.root).filter(|root| family && root.at() < objects.len());
                owners.entry(root.unwrap_or(object)).or_default().push(slot);
            } else if level.every_decal() && row.tags.intersects(DECALS) {
                out.decals.push(slot);
            } else {
                clustered.insert(slot);
            }
        }
        if matches!(level.rules.family, GameFamily::Halo1 | GameFamily::Halo2) {
            // Halo CE and Halo 2 collect an object whether it has a model or
            // not (Halo CE Sapien 0x66FAC0 asks for the sphere alone, 0x5E72C0
            // draws the widgets of one without a model).
            for (at, object) in objects.objects().iter().filter(|(at, object)| object.root == *at && object.definition.is_some()) {
                if at.at() < objects.len() && object.parent.is_none() {
                    owners.entry(at).or_default();
                }
            }
        }
        out.owners = owners.into_iter().map(|(object, slots)| Owner { object, slots }).collect();

        let mut listed = SlotBits::default();
        for &(cluster, _) in &assets.clusters.starts {
            let rows = out.clusters.entry(cluster).or_default();
            for &slot in assets.clusters.of(cluster).iter().filter(|slot| clustered.contains(**slot)) {
                rows.put(slot, instances.get(slot).tags);
                listed.insert(slot);
            }
        }
        // What no list names draws with the cluster it says itself.
        let listed_only = LevelVisibility::listed_only(level.rules);
        for slot in (0..count).filter(|slot| clustered.contains(*slot) && !listed.contains(*slot)) {
            if listed_only && matches!(assets.origins.instances.get(slot as usize), Some(InstanceOrigin::Instance { .. })) {
                continue;
            }
            let row = instances.get(slot);
            if let Some((bsp, cluster)) = row.cluster {
                out.clusters.entry(ClusterReference { bsp, cluster }).or_default().put(slot, row.tags);
            }
        }
        out.clusters.values_mut().for_each(ClusterRows::sort);
        if listed_only {
            out.spheres = assets.origins.instances.iter().map(|&origin| level.stored_sphere(origin)).collect();
        }
        out
    }
}

/// The order of the objects in a cluster's list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ListOrder {
    #[default]
    ByIndex,
    /// Halo 2 keeps two lists for a cluster and walks "collideable object"
    /// before "noncollideable object" (MCC Sapien 0x671700); an object with a
    /// collision model is in the first (0x9CF08E to 0x9CF0A8, 0x9D11C2). An
    /// object connects at the head of its list (0xA64348), so the one
    /// connected last comes first. A level connects its objects as it creates
    /// them, and one that moved connects anew ([`ObjectPartition::connect`]).
    NewestFirst,
}

impl ListOrder {
    fn of(family: GameFamily) -> Self {
        match family {
            GameFamily::Halo2 => Self::NewestFirst,
            GameFamily::Halo1 | GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => Self::ByIndex,
        }
    }
}

/// Which clusters each object is seen from (`cluster_partition_reconnect`).
#[derive(Debug, Default)]
struct ObjectPartition {
    order: ListOrder,
    /// How many times an object was connected.
    connections: u64,
    /// By index in [`RowIndex::owners`].
    places: Vec<ObjectPlace>,
    /// Indices of owners, in [`Self::order`].
    by_cluster: HashMap<ClusterReference, Vec<u32>>,
}

#[derive(Debug, Clone, Default)]
struct ObjectPlace {
    /// The object's when it was last looked at; `None` before the first time.
    revision: Option<u64>,
    /// [`ObjectStates::set_down`] then.
    set_down: u64,
    /// What [`Self::clusters`] was worked out from.
    from: Option<ClusterReference>,
    sphere: BoundingSphere,
    clusters: Vec<ClusterReference>,
    /// The sphere it was last connected by, and which connection that was.
    connected: Option<(BoundingSphere, u64)>,
    /// Whether it has a collision model.
    collides: bool,
}

impl ObjectPartition {
    fn new(owners: usize) -> Self {
        Self { places: vec![ObjectPlace::default(); owners], ..Self::default() }
    }

    /// Connects an object by `sphere`, and says whether it did: Halo 2 leaves
    /// one connected as it is until its center is more than 0.1 away from
    /// where it was connected or its radius is another (MCC Sapien 0x9C7870,
    /// 0x9C7ADA to 0x9C7B52). `set_down`: an edit put it there, which
    /// connects it anew however near (`object_set_position`, 0x9D5118 and
    /// 0x9D523F). Nothing else that moves an object here runs through that:
    /// the ticks of the game do for bodies its physics moves (0x9D25F0) and
    /// for what lets go of its parent (0x9CBF12).
    fn connect(&mut self, at: usize, sphere: BoundingSphere, set_down: bool) -> bool {
        const MOVED_SQUARED: f32 = 0.01;
        let place = &mut self.places[at];
        if let Some((from, _)) = place.connected.filter(|_| !set_down) {
            let away = minus(sphere.center, from.center);
            if dot(away, away) <= MOVED_SQUARED && sphere.radius == from.radius {
                return false;
            }
        }
        self.connections += 1;
        place.connected = Some((sphere, self.connections));
        true
    }

    fn within(&self, cluster: ClusterReference) -> &[u32] {
        self.by_cluster.get(&cluster).map(Vec::as_slice).unwrap_or_default()
    }

    /// Finds the clusters anew for the objects that changed place or size since
    /// the last call.
    fn update(&mut self, portals: &PortalGraph, objects: &ObjectStates, owners: &[Owner]) {
        let changed: Vec<usize> = (0..owners.len())
            .filter(|&at| {
                let (object, place) = (owners[at].object, &self.places[at]);
                (place.revision, place.set_down) != (Some(objects.revision(object)), objects.set_down(object))
            })
            .collect();
        let changed = match self.order {
            ListOrder::NewestFirst if !changed.is_empty() => {
                let is_early = |at: &usize| objects.objects().definition_of(owners[*at].object).is_some_and(|definition| definition.early_mover);
                let early: Vec<usize> = (0..owners.len()).filter(is_early).take(EARLY_MOVERS).collect();
                // What is new is connected as it was created.
                early_movers_first(changed, |at| self.places[at].revision.is_some() && early.binary_search(&at).is_ok())
            }
            _ => changed,
        };
        for at in changed {
            let owner = &owners[at];
            let place = &mut self.places[at];
            // The first time it is connected as it was created.
            let set_down = place.revision.is_some() && place.set_down != objects.set_down(owner.object) && self.order == ListOrder::NewestFirst;
            place.revision = Some(objects.revision(owner.object));
            place.set_down = objects.set_down(owner.object);
            let row = objects.row(owner.object);
            let sphere = objects.attached_sphere(owner.object);
            if (place.from, place.sphere) == (row.cluster, sphere) && !set_down {
                continue;
            }
            (place.from, place.sphere) = (row.cluster, sphere);
            // Reach connects by its super node trees, a shadow caster by three
            // times its radius (`object_clusters_in_sphere`).
            let casts = casts_lightmap_shadow(objects.objects(), owner.object);
            let clusters = row.cluster.map_or_else(Vec::new, |start| {
                object_clusters_in_sphere(portals, start, sphere, casts, MAXIMUM_CLUSTERS_PER_OBJECT)
            });
            let definition = objects.objects().definition_of(owner.object);
            self.places[at].collides = definition.is_some_and(|definition| definition.collision.is_some());
            let connected = self.connect(at, sphere, set_down);
            self.put(at, clusters, connected);
        }
    }

    /// `connected`: the object's place in the lists may be another.
    fn put(&mut self, at: usize, clusters: Vec<ClusterReference>, connected: bool) {
        let owner = at as u32;
        let before = std::mem::replace(&mut self.places[at].clusters, clusters);
        let now = &self.places[at].clusters;
        if before == *now && !(connected && self.order == ListOrder::NewestFirst) {
            return;
        }
        for cluster in &before {
            if let Some(list) = self.by_cluster.get_mut(cluster) {
                list.retain(|listed| *listed != owner);
            }
        }
        let key = |owner: u32| match self.order {
            ListOrder::ByIndex => (false, Reverse(0), owner),
            ListOrder::NewestFirst => {
                let place = &self.places[owner as usize];
                (!place.collides, Reverse(place.connected.map_or(0, |(_, connection)| connection)), owner)
            }
        };
        for &cluster in now {
            let list = self.by_cluster.entry(cluster).or_default();
            if let Err(place) = list.binary_search_by_key(&key(owner), |listed| key(*listed)) {
                list.insert(place, owner);
            }
        }
    }
}

/// The objects the list of early movers has room for (MCC Halo 2 Sapien
/// 0xA4075F).
const EARLY_MOVERS: usize = 32;

/// The order Halo 2 moves, and so connects, the objects `changed` in one tick
/// (MCC Sapien 0x9D8C20): its list of early movers, which an object joins when
/// it is created (0x9CFC0A) while that has room ([`EARLY_MOVERS`]), then the others
/// as they were created.
fn early_movers_first(changed: Vec<usize>, early: impl Fn(usize) -> bool) -> Vec<usize> {
    let (mut first, rest): (Vec<usize>, Vec<usize>) = changed.into_iter().partition(|&at| early(at));
    first.extend(rest);
    first
}

/// What every cull asks of an instance.
struct Culler<'a> {
    world: WorldRef<'a>,
    input: &'a ViewInput,
    /// What distances and sizes on screen are measured from.
    eye: &'a View,
    index: Option<&'a RowIndex>,
    /// A fade below 1/255 is none.
    whole_bytes: bool,
}

impl<'a> Culler<'a> {
    fn new(world: WorldRef<'a>, input: &'a ViewInput, eye: &'a View, index: Option<&'a RowIndex>) -> Self {
        let whole_bytes = match GameRules::of(world.assets.game).visibility.family {
            GameFamily::Halo3 | GameFamily::Halo4 => true,
            GameFamily::Halo1 | GameFamily::Halo2 | GameFamily::Reach => false,
        };
        Self { world, input, eye, index, whole_bytes }
    }

    /// The sphere `slot` is tested and measured by. A placed structure instance
    /// that an edit changed since the load has its mesh's, as all others.
    fn sphere(&self, slot: u32) -> BoundingSphere {
        let stored = self.index.and_then(|index| *index.spheres.get(slot as usize)?);
        match stored {
            Some(sphere) if self.world.instances.row_revision(slot) == 0 => sphere,
            Some(_) | None => self.world.sphere(slot),
        }
    }

    /// Not deleted, not gone with its object, not hidden by the editor.
    fn shown(&self, slot: u32) -> bool {
        let instances = self.world.instances;
        instances.resolve(instances.handle(slot)).is_some()
            && self.world.object_of(slot).is_none_or(|object| object.shown)
            && self.input.shows(self.world, slot)
    }

    /// 0: not drawn.
    ///
    /// Halo 3 and later keep the alpha of a placed instance and of an object as
    /// a byte, and one of 0 draws nothing, not even its transparents: Halo 3
    /// (Sapien `0x1407F4F00`, `0x1407F59F0`), ODST (atlas_tag_test
    /// `0x1409403D0`, `0x140940CD0`), Halo 4 (Sapien `0x140C30D50`,
    /// `0x140C7C6A0`) and Halo 2 Anniversary (Sapien `0x140C39A50`,
    /// `0x140C7AD10`). The lowest step of the dither would still draw a pixel
    /// here and there. Reach's own rules come with its instance groups.
    fn fade(&self, slot: u32, sphere: &BoundingSphere) -> f32 {
        let row = self.world.instance(slot);
        let fade = row.fade.drawn(self.eye, sphere);
        let kept_as_byte = || {
            row.tags.intersects(DrawableTags::OBJECT)
                || matches!(self.world.assets.origins.instances.get(slot as usize), Some(InstanceOrigin::Instance { .. }))
        };
        let cut = self.whole_bytes && (fade * 255.0) as u8 == 0 && kept_as_byte();
        if fade > 0.0 && !cut { fade } else { 0.0 }
    }
}

/// The set of a walk, while it is made.
struct Found<'a> {
    culler: Culler<'a>,
    /// Nothing that lies wholly beyond is taken.
    far: Option<f32>,
    /// The same for the clusters' own meshes. `None` also where the portals
    /// stopped at the limit: what lies behind one that is near enough is taken
    /// whole.
    structure_far: Option<f32>,
    seen: &'a mut SlotBits,
    instances: Vec<(u32, f32)>,
}

impl Found<'_> {
    fn beyond(&self, far: Option<f32>, sphere: &BoundingSphere) -> bool {
        far.is_some_and(|far| self.culler.eye.depth_of(sphere.center) - sphere.radius > far)
    }

    /// Whether a sphere shows through one of a cluster's volumes. A cluster
    /// without volumes is seen whole.
    fn sees(&self, volumes: &[VisibilityVolume], sphere: &BoundingSphere) -> bool {
        let through = |volume: &VisibilityVolume| visibility_volume_test_sphere(volume, engine_point(sphere.center), sphere.radius) != SphereTest::Outside;
        !self.beyond(self.far, sphere) && (volumes.is_empty() || volumes.iter().any(through))
    }

    /// A row that its cluster holds since the load, unless an edit gave it
    /// other clusters.
    fn loaded_row(&mut self, slot: u32, volumes: &[VisibilityVolume]) {
        if self.culler.world.instances.clusters_of(slot).is_none() {
            self.row(slot, volumes);
        }
    }

    /// A row of a cluster that is seen through `volumes`.
    fn row(&mut self, slot: u32, volumes: &[VisibilityVolume]) {
        if self.seen.contains(slot) {
            return;
        }
        let row = self.culler.world.instance(slot);
        if row.tags.intersects(DrawableTags::RIG) {
            return;
        }
        let sphere = self.culler.sphere(slot);
        let with_cluster = row.object.is_none();
        let sees = if with_cluster && row.tags.intersects(DECALS) {
            true
        } else if with_cluster && row.tags.intersects(DrawableTags::STRUCTURE) {
            !self.beyond(self.structure_far, &sphere)
        } else {
            self.sees(volumes, &sphere)
        };
        if sees {
            self.add(slot, &sphere);
        }
    }

    /// What passed the tests of its place.
    fn add(&mut self, slot: u32, sphere: &BoundingSphere) {
        if self.seen.insert(slot) && self.culler.shown(slot) {
            let fade = self.culler.fade(slot, sphere);
            if fade > 0.0 {
                self.instances.push((slot, fade));
            }
        }
    }
}

/// The answer for the camera's point, so that the leaves are asked once.
struct Here(Option<ClusterReference>);

impl LeafLocator for Here {
    fn cluster_at(&self, _active: BspMask, _point: RealPoint3d) -> Option<ClusterReference> {
        self.0
    }
}

/// The camera as the portals are asked. A picture whose middle lies off the
/// view axis (a tile of a large one) is covered by the view around the axis.
fn walk_projection(view: &View) -> VisibilityProjection {
    let vector = |[i, j, k]: [f32; 3]| RealVector3d { i, j, k };
    let frame = view_frame_of(view);
    let k = view.depth_to_distance();
    let distance = |depth: f32| (k[0] + k[1] * depth) / (k[2] + k[3] * depth);
    let far = distance(0.0);
    let tan_half = |axis: usize| (1.0 + view.projection[2][axis].abs()) / view.projection[axis][axis].abs().max(f32::MIN_POSITIVE);
    VisibilityProjection {
        position: engine_point(view.position),
        forward: vector(frame.forward),
        up: vector(frame.up),
        tan_half: [tan_half(0), tan_half(1)],
        z_near: distance(1.0),
        z_far: (far.is_finite() && far > 0.0).then_some(far),
    }
}

/// The walk every game's `GameFrame::visible` starts from; what it adds (rain,
/// wide decals, imposters) is that game's. Hidden types, what is not selected
/// while only selected items draw, and deleted placements are left out here.
///
/// `limit` is asked once, with the starting cluster. Halo CE: the opaque
/// distance of the atmospheric fog at maximum density 1 and of the planar fog
/// in mode 2, at least near + 0.01 (`0x504B40`). Halo 2: `view_max_distance` of
/// the cluster's fog (`0x80C8A0`, `0x801A80`): clusters, instances and objects
/// beyond it are not gathered; what is gathered is not cut there. All others:
/// `|_| WalkLimit::default()`. The picture's projection never follows it.
///
/// Without a level, and with all clusters shown, the frustum decides alone.
pub fn walk_level(cx: &ViewContext<'_>, cluster: &mut CameraClusterState, limit: impl FnOnce(ClusterReference) -> WalkLimit) -> VisibleLevel {
    let (world, input) = (cx.world, cx.input);
    let view = &input.view;
    let Some(level) = world.assets.visibility.as_deref() else {
        return VisibleLevel { set: cull_all(cx, view), ..VisibleLevel::default() };
    };
    let eye = engine_point(view.position);
    let here = Here(level.collision.cluster_at(level.active, eye));
    let start = starting_cluster(&here, &level.portals, level.active, eye, cluster);
    let outside = here.0.is_none();
    if input.all_clusters {
        let clusters = every_cluster(&world.assets.origins);
        return VisibleLevel { set: cull_all(cx, view), clusters, start, outside, ..VisibleLevel::default() };
    }
    let Some(start) = start else {
        return VisibleLevel { outside, ..VisibleLevel::default() };
    };
    let limit = limit(start);
    #[cfg(test)]
    crate::harness::drawn_parts::note_limit(limit);
    let mut walk = level.portal_region(view, start, limit);
    let Collected { set, roots, casters, listed } = level.collect(world, input, &walk.region, limit, outside);
    (walk.roots, walk.casters, walk.listed) = (roots, casters, listed);
    VisibleLevel {
        set,
        clusters: walk.region.clusters.iter().map(|reached| reached.cluster).collect(),
        start: Some(start),
        outside,
        overflowed: walk.region.overflowed,
        walk: Some(Arc::new(walk)),
    }
}

pub(crate) fn every_cluster(origins: &SceneOrigins) -> Vec<ClusterReference> {
    let of_bsp = |&(bsp, count): &(BspIndex, usize)| (0..count).map(move |cluster| ClusterReference { bsp, cluster: cluster as u16 });
    origins.cluster_counts.iter().flat_map(of_bsp).collect()
}

/// Frustum only, with [`ViewInput::shows`]: object previews, all clusters
/// shown, warm frames. In slot order.
pub fn cull_all(cx: &ViewContext<'_>, view: &View) -> VisibleSet {
    cull_frustum(cx.world, cx.input, view, view, 0..cx.world.instances.len() as u32)
}

/// For a light's or a mirror's camera: the same rules without the portal walk.
/// `slots` are the caller's, a slot named twice counts once: Halo 2 cuts
/// receivers and casters by the camera's set first, Halo 4 never does. Fades
/// are measured from the picture's camera, not from `view` (Halo 4 Sapien
/// `0x140C5CA20`, `0x1409370B0`).
pub fn cull_from(world: WorldRef<'_>, input: &ViewInput, view: &View, slots: impl Iterator<Item = u32>) -> VisibleSet {
    cull_frustum(world, input, view, &input.view, slots)
}

fn cull_frustum(world: WorldRef<'_>, input: &ViewInput, view: &View, eye: &View, slots: impl Iterator<Item = u32>) -> VisibleSet {
    let index = world.assets.visibility.as_deref().map(|level| level.index(world));
    let culler = Culler::new(world, input, eye, index.as_deref());
    let frustum = view.frustum();
    let mut seen = SlotBits::default();
    let mut instances = Vec::new();
    for slot in slots {
        let tags = world.instance(slot).tags;
        if tags.intersects(DrawableTags::RIG) || !seen.insert(slot) || !culler.shown(slot) {
            continue;
        }
        let sphere = culler.sphere(slot);
        let outside = || frustum.iter().any(|plane| plane_distance(plane, sphere.center) > sphere.radius);
        // The sky is around the camera, wherever its mesh stands.
        if !tags.intersects(DrawableTags::SKY) && outside() {
            continue;
        }
        let fade = culler.fade(slot, &sphere);
        if fade > 0.0 {
            instances.push((slot, fade));
        }
    }
    VisibleSet::new(instances, Vec::new())
}

/// The ray through the viewport point `ndc` (-1 to 1, y up): where it starts
/// and its unit direction. It starts in the eye, or on the near plane where the
/// view is orthographic.
pub fn camera_ray(view: &View, ndc: [f32; 2]) -> ([f32; 3], [f32; 3]) {
    let relative = view.relative_world();
    let pixel = |axis: usize| (ndc[axis] + 1.0) * 0.5 * view.size[axis].max(1) as f32;
    // The ray's point at a stored depth, homogeneous and from the eye, is
    // `at + depth * along`.
    let at = mat_vec(&relative, [pixel(0), pixel(1), 0.0, 1.0]);
    let along = relative[2];
    // Against the derivative of `xyz / w` by the depth, which falls with the
    // distance.
    let away: [f32; 3] = std::array::from_fn(|i| at[i] * along[3] - along[i] * at[3]);
    let through_eye = view.depth_to_distance()[3] != 0.0;
    let origin = if through_eye {
        view.position
    } else {
        std::array::from_fn(|i| view.position[i] + (at[i] + along[i]) / (at[3] + along[3]))
    };
    (origin, unit_or_unchanged(away))
}

struct ClipPlane {
    outward: [f64; 4],
    error: [f64; 4],
}

/// Homogeneous clipping for world-space geometry projected directly by the
/// view matrix. In particular, this includes CE's oblique mirror plane.
pub(crate) struct WorldClipVolume([ClipPlane; 6]);

impl WorldClipVolume {
    /// `None` for a view whose matrix is not finite.
    pub(crate) fn new(view: &View) -> Option<Self> {
        let matrix = view.view_projection();
        if !matrix.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let [x, y, z, w] = [0, 1, 2, 3].map(|row| matrix.map(|column| f64::from(column[row])));
        Some(Self([(x, w), (x.map(|v| -v), w), (y, w), (y.map(|v| -v), w), (z, w), (z.map(|v| -v), [0.0; 4])].map(|(a, b)| {
            let outward = std::array::from_fn(|i| a[i] - b[i]);
            // Allow for f32 vertex dot products, including cancellation between clip rows.
            let error = std::array::from_fn(|i| (a[i].abs() + b[i].abs()) * f64::from(32.0 * f32::EPSILON));
            ClipPlane { outward, error }
        })))
    }

    /// A box is definitely clipped only when its nearest point is outside
    /// one plane, with room for rounding error.
    pub(crate) fn excludes(&self, bounds: &Aabb) -> bool {
        self.0.iter().any(|plane| {
            let nearest = (0..3).map(|axis| {
                let edge = if plane.outward[axis] < 0.0 { bounds.max[axis] } else { bounds.min[axis] };
                plane.outward[axis] * f64::from(edge)
            });
            let distance = plane.outward[3] + nearest.sum::<f64>();
            let margin = plane.error[3] + (0..3).map(|axis| plane.error[axis] * f64::from(bounds.min[axis].abs().max(bounds.max[axis].abs()))).sum::<f64>();
            distance > margin
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_instance::{Instance, InstanceLighting, InstanceTable, PartChoice, PickId};
    use crate::render::render_layer_filter::{Layer, LevelLayers};
    use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId};
    use crate::render::render_scene::Scene;
    use crate::render::render_world::{RenderWorld, WorldMoment};
    use crate::render::views::render_view_frame::ExposureValue;
    use blam_sim::animations::clip_poses::ObjectClips;
    use blam_sim::effects::{effect_world::PartLocation, particles::sim::seen_from_cluster};
    use blam_sim::game::world_clock::WorldClock;
    use blam_sim::objects::object_placement::{LevelObject, LevelObjects, test_placed_object};
    use blam_sim::physics::{collision_bsp::{Bsp3dNodes, CollisionBspModel}, collisions::BspCollision};
    use blam_sim::render::render_view::{look_along, reversed_projection};
    use blam_sim::scenario::scenario_pvs::ZoneSetPvs;
    use blam_sim::tag_files::test_kits;
    use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, ClusterPvs, FadeRange, Portal, PortalFlags, VisibleCluster};
    use blam_sim::visibility::visibility_doors_level::{LevelMachine, level_doors_from};
    use blam_sim::visibility::visibility_portal_activation::DoorPortals;
    use blam_tags::math::RealPlane3d;
    use blam_tags::math::matrix_math::translation;

    /// A box of side 2: its sphere has the radius of the square root of 3.
    fn unit_mesh() -> MeshEntry {
        let bounds = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        MeshEntry { desc: MeshDesc::new(VertexLayout::plain(), vec![0u8; 32], vec![0u32; 3], Vec::new(), bounds) }
    }

    fn instance(at: [f32; 3], tags: DrawableTags, cluster: Option<u16>) -> Instance {
        Instance {
            mesh: MeshId(0),
            transform: translation(at),
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: cluster.map(|cluster| (0, cluster)),
            tags,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::All,
            layer: Layer::Structure,
        }
    }

    fn world_of(game: GameId, instances: Vec<Instance>) -> RenderWorld {
        RenderWorld::of_scene(game, Scene { meshes: vec![unit_mesh()], instances, ..Scene::default() })
    }

    fn parts(world: &RenderWorld) -> WorldRef<'_> {
        WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects }
    }

    fn rows(world: &mut RenderWorld) -> &mut InstanceTable {
        Arc::make_mut(&mut world.instances)
    }

    /// Names the slots that each cluster lists since the load.
    fn list(world: &mut RenderWorld, clusters: &[&[u32]]) {
        let mut lists = ClusterLists::default();
        for (cluster, slots) in (0..).zip(clusters) {
            lists.starts.push((at(cluster), lists.slots.len() as u32));
            lists.slots.extend_from_slice(slots);
        }
        Arc::make_mut(&mut world.assets).clusters = Arc::new(lists);
    }

    fn name_origins(world: &mut RenderWorld, instances: Vec<InstanceOrigin>) {
        Arc::make_mut(&mut world.assets).origins = Arc::new(SceneOrigins { instances, ..SceneOrigins::default() });
    }

    fn at(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    /// Looks along +x, 90 degrees high, 16:9, without a far plane.
    fn view(position: [f32; 3]) -> View {
        let forward = [1.0, 0.0, 0.0];
        View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(std::f32::consts::FRAC_PI_2, 16.0 / 9.0, 0.0078125, None),
            size: [1280, 720],
            forward,
            ..View::default()
        }
    }

    fn input(view: View) -> ViewInput {
        ViewInput {
            view,
            layers: LevelLayers::ALL_ON,
            color: None,
            all_clusters: false,
            app_frame: 1,
            overlay: Arc::default(),
            labels: None,
            hidden: Arc::default(),
            left_out: Arc::default(),
            only: None,
            studio: None,
        }
    }

    fn level(rules: &'static VisibilityRules, portals: PortalGraph, doors: Option<LevelDoors>) -> LevelVisibility {
        LevelVisibility {
            rules,
            activity: doors.map_or_else(|| PortalActivity::all_open(&portals), |doors| doors.activity),
            portals: Arc::new(portals),
            collision: Arc::default(),
            active: BspMask::EMPTY.with(0),
            activates: false,
            structures: Vec::new(),
            kept: Mutex::default(),
        }
    }

    /// Sapien plays every Halo 3 map as a campaign, and Halo 4's by folder.
    #[test]
    fn the_folder_of_a_scenario_decides_whether_its_objects_sleep() {
        let sleeps = activates_by_pvs;
        assert!(sleeps(GameId::Halo3, r"levels\multi\guardian\guardian"));
        assert!(sleeps(GameId::HaloReach, r"levels\multi\forge_halo\forge_halo"));
        assert!(!sleeps(GameId::HaloReach, r"levels\dlc\ff_unearthed\ff_unearthed"));
        assert!(sleeps(GameId::Halo4, r"levels\solo\m10_crash\m10_crash"));
        assert!(!sleeps(GameId::Halo4, r"Levels/Multi/z11_valhalla/z11_valhalla"));
        assert!(!sleeps(GameId::Halo2, r"scenarios\solo\03a_oldmombasa\oldmombasa"));
    }

    /// On a level that is no campaign every cluster's effects show, whatever
    /// the camera's cluster stores, and from outside the map too. The control:
    /// a campaign's go by the row.
    #[test]
    fn a_level_without_masks_shows_the_effects_of_every_cluster() {
        let of = |rules, activates| {
            let mut portals = door_tunnel();
            let mut pvs = ZoneSetPvs::of_clusters(&[(0, 6)]);
            pvs.set_visible(at(2), at(4), true);
            portals.zone_set_pvs = Some(Arc::new(pvs));
            LevelVisibility { activates, ..level(rules, portals, None) }
        };
        let every: Vec<ClusterReference> = (0..6).map(at).collect();
        for rules in [&VisibilityRules::REACH, &VisibilityRules::HALO4] {
            let firefight = of(rules, false);
            assert_eq!(firefight.effect_pvs_row(Some(at(2)), false).as_deref(), Some(&every[..]));
            assert_eq!(firefight.effect_pvs_row(None, false).as_deref(), Some(&every[..]));
            assert!(firefight.effect_pvs_row(Some(at(2)), true).is_none(), "the pane shows every cluster itself");
            let campaign = of(rules, true);
            assert_eq!(campaign.effect_pvs_row(Some(at(2)), false).as_deref(), Some(&[at(4)][..]));
            assert_eq!(campaign.effect_pvs_row(None, false).as_deref(), Some(&[][..]));
        }
    }

    /// An eye outside the map keeps its cluster, whose stored row is what is
    /// active; without a PVS there is no mask.
    #[test]
    fn the_active_clusters_are_the_stored_row_of_the_kept_cluster() {
        let mut portals = door_tunnel();
        assert_eq!(level(&VisibilityRules::HALO3, door_tunnel(), None).activation_row(at(2)), None);
        let mut pvs = ZoneSetPvs::of_clusters(&[(0, 6)]);
        for to in [1, 2, 4] {
            pvs.set_visible(at(2), at(to), true);
        }
        portals.zone_set_pvs = Some(Arc::new(pvs));
        let level = level(&VisibilityRules::HALO3, portals, None);
        let mut kept = CameraClusterState { last: Some(at(2)) };
        let start = level.activation_start([99.0; 3], &mut kept);
        assert_eq!(start, Some(at(2)));
        assert_eq!(level.activation_row(at(2)), Some([1, 2, 4].map(at).to_vec()));
    }

    /// Clusters by number, each seen through one volume bounded by the planes
    /// given, whole without any.
    fn region(clusters: &[(u16, &[RealPlane3d])]) -> VisibilityRegion {
        let mut out = VisibilityRegion::default();
        for &(cluster, planes) in clusters {
            let first_volume = out.volumes.len() as u16;
            if !planes.is_empty() {
                let mut volume = VisibilityVolume::default();
                volume.planes[..planes.len()].copy_from_slice(planes);
                out.volumes.push(volume);
            }
            out.clusters.push(VisibleCluster { cluster: at(cluster), first_volume, volume_count: u16::from(!planes.is_empty()) });
        }
        out
    }

    const fn side(j: f32, d: f32) -> RealPlane3d {
        RealPlane3d { i: 0.0, j, k: 0.0, d }
    }

    /// Between y = -2 and y = 2.
    const NARROW: &[RealPlane3d] = &[side(1.0, 2.0), side(-1.0, 2.0)];

    fn slots(set: &VisibleSet) -> Vec<u32> {
        set.instances.iter().map(|(slot, _)| *slot).collect()
    }

    fn collected(world: &RenderWorld, rules: &'static VisibilityRules, region: &VisibilityRegion) -> Vec<u32> {
        let level = level(rules, PortalGraph::default(), None);
        slots(&level.collect(parts(world), &input(view([0.0; 3])), region, WalkLimit::default(), false).set)
    }

    fn all(world: &RenderWorld, input: &ViewInput) -> VisibleSet {
        cull_from(parts(world), input, &input.view, 0..world.instances.len() as u32)
    }

    #[test]
    fn the_frustum_keeps_what_the_view_sees() {
        let tags = DrawableTags::INSTANCE;
        let mut world = world_of(GameId::HaloReach, vec![
            instance([10.0, 0.0, 0.0], tags, None),  // ahead
            instance([-10.0, 0.0, 0.0], tags, None), // behind
            instance([10.0, 0.0, 30.0], tags, None), // above the top plane
            instance([10.0, 0.0, 11.5], tags, None), // across the top plane
            instance([-10.0, 0.0, 0.0], DrawableTags::SKY, None),
            instance([1.0e5, 0.0, 0.0], tags, None), // far: the view has no far plane
            instance([10.0, 0.0, 0.0], DrawableTags::SHADOW_CASTER, None),
        ]);
        let input = input(view([0.0; 3]));
        let set = all(&world, &input);
        assert_eq!(slots(&set), [0, 3, 4, 5]);
        assert!(set.instances.iter().all(|(_, fade)| *fade == 1.0));
        rows(&mut world).retire(3);
        assert_eq!(slots(&all(&world, &input)), [0, 4, 5], "a deleted one is gone");
        let twice = cull_from(parts(&world), &input, &input.view, [5, 0, 5].into_iter());
        assert_eq!(slots(&twice), [5, 0]);
    }

    /// A light's camera decides what is in its picture, the player's how far
    /// away it is.
    #[test]
    fn fades_are_measured_from_the_pictures_camera() {
        let mut far = instance([500.0, 0.0, 0.0], DrawableTags::INSTANCE, None);
        far.fade = FadeRange::transition(100.0);
        let world = world_of(GameId::Halo4, vec![far]);
        let near = view([490.0, 0.0, 0.0]);
        assert!(slots(&cull_from(parts(&world), &input(view([0.0; 3])), &near, 0..1)).is_empty());
        assert_eq!(slots(&cull_from(parts(&world), &input(near), &view([0.0; 3]), 0..1)), [0]);
    }

    #[test]
    fn a_zero_fade_byte_drops_placed_instances_and_objects() {
        // The sphere is 124.7 pixels high.
        let faded = |tags, start_px| {
            let mut row = instance([10.0, 0.0, 0.0], tags, None);
            row.fade = FadeRange { start_px, end_px: 124.0, ..FadeRange::default() };
            row
        };
        let (below_one, one) = (478.0, 244.0);
        let placed = |index| InstanceOrigin::Instance { bsp: 0, index };
        let layer = InstanceOrigin::Layer { layer: 0, pick: PickId::NONE };
        for (game, cuts) in [
            (GameId::HaloCe, false),
            (GameId::Halo2, false),
            (GameId::Halo3, true),
            (GameId::Halo3Odst, true),
            (GameId::HaloReach, false),
            (GameId::Halo4, true),
            (GameId::Halo2Amp, true),
        ] {
            let mut world = world_of(game, vec![
                faded(DrawableTags::INSTANCE, below_one),
                faded(DrawableTags::INSTANCE, one),
                faded(DrawableTags::DECAL, below_one),
                faded(DrawableTags::OBJECT, below_one),
                faded(DrawableTags::OBJECT, one),
            ]);
            name_origins(&mut world, vec![placed(0), placed(1), layer, layer, layer]);
            let set = all(&world, &input(view([0.0; 3])));
            let expected: &[u32] = if cuts { &[1, 2, 4] } else { &[0, 1, 2, 3, 4] };
            assert_eq!(slots(&set), expected, "{game:?}: {:?}", set.instances);
        }
    }

    #[test]
    fn halo2_and_halo3_reach_placed_instances_only_through_the_clusters_lists() {
        let tags = DrawableTags::INSTANCE;
        let mut instances = vec![instance([10.0, 0.0, 0.0], tags, Some(0)); 5];
        instances[1].fade = FadeRange::halo3_instance((95, 45), (0, 0));
        let mut world = world_of(GameId::Halo3, instances);
        let mut origins: Vec<InstanceOrigin> = (0..4).map(|index| InstanceOrigin::Instance { bsp: 0, index }).collect();
        origins.push(InstanceOrigin::Layer { layer: 0, pick: PickId::NONE });
        name_origins(&mut world, origins);
        list(&mut world, &[&[2, 3], &[1, 3], &[1, 3]]);
        let region = region(&[(0, &[side(1.0, 0.0)]), (1, &[side(-1.0, 0.0)]), (2, &[side(-1.0, 0.0)])]);
        // The tag's spheres stand away from the meshes' boxes.
        let stored = Some(BoundingSphere { center: [10.0, 10.0, 0.0], radius: 1.0 });
        for rules in [&VisibilityRules::HALO2, &VisibilityRules::HALO3] {
            let level = level(rules, PortalGraph::default(), None);
            let mut index = RowIndex::new(parts(&world), &level);
            index.spheres = vec![stored, stored, stored, stored, None];
            *level.kept.lock().expect("no test panicked here") = Kept { index: Arc::new(index), ..Kept::default() };
            let Collected { set, .. } = level.collect(parts(&world), &input(view([0.0; 3])), &region, WalkLimit::default(), false);
            // 0 is in no list; 2 only in that of a cluster whose volume its
            // sphere is outside of; 3 fails there too and is seen through the
            // next. 4 is no placed instance and goes by its own cluster.
            assert_eq!(slots(&set), [4, 1, 3], "{:?}", rules.family);
            assert!((0.5..0.6).contains(&set.instances[1].1), "72 pixels high by the stored sphere");
        }
        // The games after them collect theirs by groups: here one without a
        // list is found by its own cluster.
        for rules in [&VisibilityRules::HALO1, &VisibilityRules::REACH, &VisibilityRules::HALO4] {
            let index = RowIndex::new(parts(&world), &level(rules, PortalGraph::default(), None));
            assert_eq!(index.clusters[&at(0)].pieces, [0, 2, 3, 4], "{:?}", rules.family);
        }
    }

    #[test]
    fn a_region_shows_its_clusters_and_what_their_volumes_let_through() {
        let mut world = world_of(GameId::Halo3, vec![
            instance([10.0, 50.0, 0.0], DrawableTags::STRUCTURE, Some(0)), // drawn with its cluster
            instance([10.0, 0.0, 0.0], DrawableTags::STRUCTURE, Some(1)),  // of a cluster not reached
            instance([10.0, 0.0, 0.0], DrawableTags::INSTANCE, None),      // listed by 0, inside
            instance([10.0, 8.0, 0.0], DrawableTags::INSTANCE, None),      // listed by 0, outside
            instance([10.0, 8.0, 0.0], DrawableTags::INSTANCE, None),      // listed by 0 and 2
            instance([10.0, 0.0, 0.0], DrawableTags::INSTANCE, None),      // in no list
            instance([0.0; 3], DrawableTags::SKY, None),
            instance([10.0, 0.0, 0.0], DrawableTags::SHADOW_CASTER, Some(0)),
        ]);
        list(&mut world, &[&[0, 2, 3, 4], &[1], &[2, 4]]);
        let region = region(&[(0, NARROW), (2, &[])]);
        // A piece stands before the mesh of its cluster: the two-pass order
        // finds the cluster by the mesh that follows.
        assert_eq!(collected(&world, &VisibilityRules::HALO3, &region), [2, 0, 4, 6]);
        assert_eq!(collected(&world, &VisibilityRules::HALO2, &region), [0, 2, 4, 6]);
        assert!(collected(&world, &VisibilityRules::HALO3, &VisibilityRegion::default()).is_empty(), "not even the sky");
        // What an edit says of an instance's clusters holds over the load's.
        rows(&mut world).set_clusters(3, vec![at(2)]);
        rows(&mut world).set_clusters(4, vec![at(1)]);
        assert_eq!(collected(&world, &VisibilityRules::HALO2, &region), [0, 2, 3, 6]);
    }

    /// Whatever the volumes of its cluster are; anything else is held to them.
    #[test]
    fn a_decal_draws_with_its_cluster() {
        for (tags, cluster, drawn, in_halo4) in [
            (DrawableTags::DECAL, 0, true, true),
            (DrawableTags::DECAL_LIT, 0, true, true),
            (DrawableTags::DECAL_BUMP, 0, true, true),
            (DrawableTags::DECAL, 1, false, true),
            (DrawableTags::DECORATOR, 0, false, false),
        ] {
            let world = world_of(GameId::Halo3, vec![instance([10.0, 8.0, 0.0], tags, Some(cluster))]);
            let region = region(&[(0, NARROW)]);
            assert_eq!(!collected(&world, &VisibilityRules::HALO3, &region).is_empty(), drawn, "{tags:?} of cluster {cluster}");
            assert_eq!(!collected(&world, &VisibilityRules::HALO4, &region).is_empty(), in_halo4, "{tags:?} of cluster {cluster}");
        }
    }

    /// Halo 2 leaves the sky out while the camera is in no leaf; the others
    /// keep that of the last cluster.
    #[test]
    fn halo2_draws_no_sky_from_outside() {
        let world = world_of(GameId::Halo2, vec![instance([0.0; 3], DrawableTags::SKY, None)]);
        let region = region(&[(0, &[])]);
        for (rules, shows) in [(&VisibilityRules::HALO1, true), (&VisibilityRules::HALO2, false), (&VisibilityRules::HALO3, true)] {
            let level = level(rules, PortalGraph::default(), None);
            let sees = |outside| !level.collect(parts(&world), &input(view([0.0; 3])), &region, WalkLimit::default(), outside).set.instances.is_empty();
            assert!(sees(false));
            assert_eq!(sees(true), shows, "{:?}", rules.family);
        }
    }

    /// A tunnel of six clusters along +x, a unit long each; portal 2 is a door
    /// of device 77.
    fn door_tunnel() -> PortalGraph {
        let mut bsp = BspPortals { index: 0, clusters: vec![ClusterPortals::default(); 6], ..BspPortals::default() };
        for i in 0..5_u16 {
            let x = f32::from(i) + 1.0;
            let corner = |y: f32, z: f32| RealPoint3d { x, y, z };
            bsp.portals.push(Portal {
                back: i,
                front: i + 1,
                plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x },
                vertices: vec![corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)],
                flags: PortalFlags { door: i == 2, ..PortalFlags::default() },
                centroid: corner(0.0, 0.0),
                radius: 2f32.sqrt(),
            });
            bsp.clusters[usize::from(i)].portals.push(i);
            bsp.clusters[usize::from(i) + 1].portals.push(i);
        }
        let mut graph = PortalGraph { family: Some(GameFamily::Halo3), bsps: vec![bsp], ..PortalGraph::default() };
        graph.doors.push(DoorPortals { bsp: 0, portals: vec![2], device_id: Some(77) });
        graph
    }

    /// [`door_tunnel`] of Halo CE or Halo 2, with a leaf for each cluster, so
    /// an eye is found in it; outside for x < 0. Halo CE's portals face their
    /// back cluster. Cluster 2 has 0 to 3 in its PVS, the others only themselves.
    fn classic_tunnel(rules: &'static VisibilityRules) -> LevelVisibility {
        let mut tunnel = door_tunnel();
        tunnel.family = Some(rules.family);
        if rules.family == GameFamily::Halo1 {
            for portal in &mut tunnel.bsps[0].portals {
                std::mem::swap(&mut portal.front, &mut portal.back);
            }
        }
        let rows: Vec<u8> = [1_u32, 2, 0b1111, 8, 16, 32].into_iter().flat_map(u32::to_le_bytes).collect();
        tunnel.bsps[0].pvs = ClusterPvs::from_cluster_data(&rows, 6);
        let leaf = |leaf: i32| leaf | i32::MIN;
        let mut nodes = vec![[0, -1, 1]];
        nodes.extend((1..=5).map(|k| [k, leaf(k - 1), if k < 5 { k + 1 } else { leaf(5) }]));
        let structure = CollisionBspModel {
            planes: (0..=5u8).map(|x| RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: f32::from(x) }).collect(),
            nodes: Bsp3dNodes::Classic(nodes),
            ..CollisionBspModel::default()
        };
        let bsp = BspCollision { structure: Arc::new(structure), leaf_clusters: Arc::from([0, 1, 2, 3, 4, 5]), ..BspCollision::default() };
        let collision = LevelCollision { bsps: vec![(0, Arc::new(bsp))], ..LevelCollision::default() };
        LevelVisibility { collision: Arc::new(collision), ..level(rules, tunnel, None) }
    }

    /// Steps nothing, as a paused world does each frame.
    fn look_from(world: &mut RenderWorld, views: &[View]) {
        world.step(&WorldMoment { time: 0.0, dt: 0.0, step: WorldClock::new(30.0).advance_ticks(0) }, views);
    }

    /// The masks of Halo CE's effects: the stored PVS of the eye's cluster is
    /// active (0x4CBB10) and what the picture's walk reaches is drawn
    /// (0x66E3F0), also of a paused world and of an eye that left the map.
    #[test]
    fn ce_effects_go_by_the_clusters_the_picture_shows() {
        let mut world = world_of(GameId::HaloCe, Vec::new());
        Arc::make_mut(&mut world.assets).visibility = Some(Arc::new(classic_tunnel(&VisibilityRules::HALO1)));
        let masks = |world: &RenderWorld| {
            let of = |which: usize| (0..6).filter(|&cluster| world.sim.effects.classic.masks(at(cluster))[which]).collect::<Vec<u16>>();
            (of(0), of(1))
        };
        let all: Vec<u16> = (0..6).collect();
        look_from(&mut world, &[]);
        assert_eq!(masks(&world), (all.clone(), all.clone()), "no view yet hides nothing");
        look_from(&mut world, &[view([2.5, 0.0, 0.0])]);
        assert_eq!(masks(&world), (vec![0, 1, 2, 3], vec![2, 3]));
        assert_eq!(awake(&world), masks(&world).0, "effects go by the active ones (0x4D4D30)");
        look_from(&mut world, &[]);
        assert_eq!(masks(&world), (vec![0, 1, 2, 3], vec![2, 3]), "no view changes nothing");
        look_from(&mut world, &[view([-0.5, 0.0, 0.0])]);
        assert_eq!(masks(&world).0, Vec::<u16>::new(), "none is active around an eye outside the map");
        assert_eq!(awake(&world), Vec::<u16>::new());
        assert!(masks(&world).1.contains(&2), "the picture goes on from the last cluster, and so does what is drawn");
        world.every_cluster = true;
        look_from(&mut world, &[view([-0.5, 0.0, 0.0])]);
        assert_eq!(masks(&world), (all.clone(), all), "with every cluster shown none sleeps");
    }

    /// The clusters whose effects are awake.
    fn awake(world: &RenderWorld) -> Vec<u16> {
        (0..6).filter(|&cluster| world.sim.effects.started.awake_in(at(cluster))).collect()
    }

    /// Halo 2's effects are awake in the stored PVS of every view's cluster
    /// (0x5E64E0), whichever way it looks, and go by the last one there of an
    /// eye that left the map (0x5A7FE0).
    #[test]
    fn halo2_effects_are_awake_in_the_pvs_of_the_views() {
        let mut world = world_of(GameId::Halo2, Vec::new());
        Arc::make_mut(&mut world.assets).visibility = Some(Arc::new(classic_tunnel(&VisibilityRules::HALO2)));
        look_from(&mut world, &[]);
        assert_eq!(awake(&world), [0, 1, 2, 3, 4, 5], "no view yet");
        look_from(&mut world, &[view([2.5, 0.0, 0.0])]);
        assert_eq!(awake(&world), [0, 1, 2, 3], "two of them behind the eye");
        look_from(&mut world, &[view([-0.5, 0.0, 0.0])]);
        assert_eq!(awake(&world), [0, 1, 2, 3]);
        look_from(&mut world, &[view([2.5, 0.0, 0.0]), view([4.5, 0.0, 0.0])]);
        assert_eq!(awake(&world), [0, 1, 2, 3, 4]);
        world.every_cluster = true;
        look_from(&mut world, &[view([2.5, 0.0, 0.0])]);
        assert_eq!(awake(&world), [0, 1, 2, 3, 4, 5]);
    }

    /// Halo 2's particles get one region a view, from the cluster it was last
    /// in, and none at all with every cluster shown.
    #[test]
    fn halo2_particles_go_by_the_regions_of_the_views() {
        let mut world = world_of(GameId::Halo2, Vec::new());
        Arc::make_mut(&mut world.assets).visibility = Some(Arc::new(classic_tunnel(&VisibilityRules::HALO2)));
        let reached = |world: &RenderWorld| {
            let sorted = |region: &VisibilityRegion| {
                let mut clusters: Vec<u16> = region.clusters.iter().map(|reached| reached.cluster.cluster).collect();
                clusters.sort_unstable();
                clusters
            };
            world.sim.effects.particles.walks().map(|walks| walks.iter().map(sorted).collect::<Vec<_>>())
        };
        look_from(&mut world, &[]);
        assert_eq!(reached(&world), None);
        look_from(&mut world, &[view([2.5, 0.0, 0.0]), view([4.5, 0.0, 0.0])]);
        assert_eq!(reached(&world), Some(vec![vec![2, 3, 4, 5], vec![4, 5]]));
        world.every_cluster = true;
        look_from(&mut world, &[view([2.5, 0.0, 0.0])]);
        assert_eq!(reached(&world), None);
    }

    /// Halo 2 looks for a part through its own cluster alone (0x786680), however
    /// far it reaches into others, and never outside the map (0x786D30).
    #[test]
    fn halo2_sees_a_part_through_its_own_cluster() {
        let region = classic_tunnel(&VisibilityRules::HALO2).region_from(&view([2.5, 0.0, 0.0]), at(2));
        let near = BoundingSphere { center: [3.0, 0.0, 0.0], radius: 2.0 };
        let seen = |location, sphere| seen_from_cluster(&region, location, &sphere);
        assert_eq!(seen(PartLocation::Cluster(at(3)), near), Some(true));
        assert_eq!(seen(PartLocation::Cluster(at(1)), near), Some(false), "its cluster is not reached");
        assert_eq!(seen(PartLocation::Cluster(at(3)), BoundingSphere { center: [3.5, 50.0, 0.0], radius: 1.0 }), Some(false));
        assert_eq!(seen(PartLocation::Outside, near), Some(false));
        assert_eq!(seen(PartLocation::Unknown, near), None);
    }

    /// Halo CE and Halo 2 draw what an object wears with the root they
    /// collected, and a sky's always.
    #[test]
    fn a_widget_goes_with_the_root_of_its_object() {
        let object = |index: u32, root: u32, origin: ObjectOrigin| LevelObject {
            origin,
            root: ObjectIndex(root),
            parent: (index != root).then_some(ObjectIndex(root)),
            ..test_placed_object(index, "", translation([0.0; 3]))
        };
        let placed = ObjectOrigin::Placed { created: 0, placement: 0 };
        let objects = vec![object(0, 0, placed), object(1, 0, placed), object(2, 2, placed), object(3, 3, ObjectOrigin::Sky { index: 0 })];
        let objects = LevelObjects { game: GameId::HaloCe, objects, ..LevelObjects::default() };
        let tags = test_kits::documents(GameId::HaloCe, Vec::new()).tags();
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags));
        let mut walk = classic_tunnel(&VisibilityRules::HALO1).portal_region(&view([2.5, 0.0, 0.0]), at(2), WalkLimit::default());
        walk.roots.push(ObjectIndex(0));
        let shown = |visible: &VisibleLevel| [0, 1, 2, 3].map(|object| visible.collected_carrier(&states, Some(ObjectIndex(object))));
        assert_eq!(shown(&VisibleLevel { walk: Some(Arc::new(walk)), ..VisibleLevel::default() }), [true, true, false, true]);
        assert_eq!(shown(&VisibleLevel::default()), [true; 4], "no walk hides nothing");

        // Both feeds go by it: collected, nothing of the thing's own is tested.
        use crate::objects::antennas::worn_bounds;
        let own = Some(BoundingSphere { center: [900.0, 0.0, 0.0], radius: 0.1 });
        let mut walk = classic_tunnel(&VisibilityRules::HALO1).portal_region(&view([2.5, 0.0, 0.0]), at(2), WalkLimit::default());
        walk.roots.push(ObjectIndex(0));
        let visible = VisibleLevel { walk: Some(Arc::new(walk)), ..VisibleLevel::default() };
        assert!(matches!(worn_bounds(&visible, &states, Some(ObjectIndex(1)), own), Some(None)));
        assert!(worn_bounds(&visible, &states, Some(ObjectIndex(2)), own).is_none());
        // So do Halo 2's light volumes and liquids, but for an effect's.
        use blam_sim::effects::effect_world::CarriedNow;
        use blam_sim::objects::object_functions::names::{FunctionValue, FunctionsAt};
        let queued = |object: u32, made_by_effect: bool| {
            let now = CarriedNow {
                object: Some(ObjectIndex(object)), frame: translation([0.0; 3]), functions: FunctionsAt::EMPTY, change_color: None,
                scales: [FunctionValue::ON; 2], time: 0.0, age: 0.0, made_by_effect,
            };
            crate::gpu_particle::light_volume_gpu::is_queued(&visible, &states, &now)
        };
        assert_eq!([queued(1, false), queued(2, false), queued(2, true)], [true, false, true]);
        let later = Arc::new(LevelObjects { game: GameId::Halo3, ..LevelObjects::default() });
        let later = ObjectStates::new(later, &ObjectClips::new(&tags));
        assert!(matches!(worn_bounds(&visible, &later, Some(ObjectIndex(2)), own), Some(Some(_))), "control: Halo 3 tests the thing itself");
    }

    /// The tunnel with an object of radius 0.25 at `x`, its instance in slot 0.
    fn tunnel_world(x: f32, doors: Option<LevelDoors>) -> RenderWorld {
        let mut row = instance([x, 0.0, 0.0], DrawableTags::OBJECT, None);
        row.object = Some(ObjectIndex(0));
        let mut world = world_of(GameId::Halo3, vec![row]);
        let object = LevelObject {
            definition: None,
            model: None,
            sphere: BoundingSphere { center: [x, 0.0, 0.0], radius: 0.25 },
            cluster: Some(at(x as u16)),
            ..test_placed_object(0, "", translation([x, 0.0, 0.0]))
        };
        let objects = LevelObjects { game: GameId::Halo3, objects: vec![object], ..LevelObjects::default() };
        let tags = test_kits::documents(GameId::Halo3, Vec::new()).tags();
        world.objects = Arc::new(ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags)));
        let level = level(&VisibilityRules::HALO3, door_tunnel(), doors);
        Arc::make_mut(&mut world.assets).visibility = Some(Arc::new(level));
        world
    }

    /// Halo 2 collects what stands in a cluster whether anything of it draws
    /// or not (MCC Sapien 0x6746F0 asks for the sphere alone), the one connected
    /// last first; the order counts for the groups (0x6735D0).
    #[test]
    fn halo2_collects_objects_that_draw_nothing() {
        let mut row = instance([3.0, 0.0, 0.0], DrawableTags::OBJECT, None);
        row.object = Some(ObjectIndex(0));
        let mut world = world_of(GameId::Halo2, vec![row]);
        let object = |index| LevelObject {
            model: None,
            sphere: BoundingSphere { center: [3.0, 0.0, 0.0], radius: 0.25 },
            cluster: Some(at(3)),
            root: ObjectIndex(index),
            ..test_placed_object(index, "", translation([3.0, 0.0, 0.0]))
        };
        let objects = LevelObjects { game: GameId::Halo2, objects: vec![object(0), object(1)], ..LevelObjects::default() };
        let tags = test_kits::documents(GameId::Halo2, Vec::new()).tags();
        world.objects = Arc::new(ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags)));
        let region = region(&[(3, &[])]);
        let collect = |rules: &'static VisibilityRules| {
            let level = level(rules, door_tunnel(), None);
            let Collected { set, roots, .. } = level.collect(parts(&world), &input(view([0.5, 0.0, 0.0])), &region, WalkLimit::default(), false);
            (slots(&set), roots)
        };
        assert_eq!(collect(&VisibilityRules::HALO2), (vec![0], vec![ObjectIndex(1), ObjectIndex(0)]));
        assert_eq!(collect(&VisibilityRules::HALO1), (vec![0], vec![ObjectIndex(0), ObjectIndex(1)]), "Halo CE too (0x66FAC0)");
        assert_eq!(collect(&VisibilityRules::HALO3), (vec![0], Vec::new()), "control: another game asks for none");
    }

    /// The end of Halo 2's 0x671700: the objects of the cluster that owns the
    /// visible sky are collected though the walk never reaches it, with what
    /// hangs on them and wherever they stand, and those the walk had met go with
    /// the sky too. Nothing is when the walk reached no cluster.
    #[test]
    fn halo2_collects_what_stands_in_the_cluster_that_owns_the_sky() {
        let row = |x: f32, object: u32| {
            let mut row = instance([x, 0.0, 0.0], DrawableTags::OBJECT, None);
            row.object = Some(ObjectIndex(object));
            row
        };
        // Object 1 hangs on object 0 behind the eye; object 2 stands in view.
        let mut world = world_of(GameId::Halo2, vec![row(-50.0, 0), row(-90.0, 1), row(3.0, 2)]);
        let object = |index: u32, root: u32, x: f32, cluster: u16| LevelObject {
            model: None,
            sphere: BoundingSphere { center: [x, 0.0, 0.0], radius: 0.25 },
            cluster: Some(at(cluster)),
            root: ObjectIndex(root),
            parent: (index != root).then_some(ObjectIndex(root)),
            ..test_placed_object(index, "", translation([x, 0.0, 0.0]))
        };
        let objects = vec![object(0, 0, -50.0, 5), object(1, 0, -90.0, 4), object(2, 2, 3.0, 3)];
        let tags = test_kits::documents(GameId::Halo2, Vec::new()).tags();
        let objects = LevelObjects { game: GameId::Halo2, objects, ..LevelObjects::default() };
        world.objects = Arc::new(ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags)));
        let level = level(&VisibilityRules::HALO2, door_tunnel(), None);
        let input = input(view([0.5, 0.0, 0.0]));
        let found = |owner: u16, clusters: Vec<ClusterReference>| {
            let set = VisibleSet::new(vec![(2, 1.0)], Vec::new());
            let mut visible = VisibleLevel { set, clusters, ..VisibleLevel::default() };
            let roots = level.collect_with_sky(parts(&world), &input, at(owner), &mut visible);
            let of = |slot: u32| world.instances.get(slot).object.and_then(|object| world.objects.objects().get(object)).map(|object| object.root);
            visible.set.part_with_sky(|slot| of(slot).is_some_and(|root| roots.contains(&root)));
            let slots = |list: &[(u32, f32)]| list.iter().map(|(slot, _)| *slot).collect::<Vec<u32>>();
            (roots, slots(&visible.set.with_sky), slots(&visible.set.instances))
        };
        assert_eq!(found(5, vec![at(0)]), (vec![ObjectIndex(0)], vec![0, 1], vec![2]));
        assert_eq!(found(3, vec![at(0)]), (vec![ObjectIndex(2)], vec![2], vec![]), "met by the walk before");
        assert_eq!(found(1, vec![at(0)]), (vec![], vec![], vec![2]), "nothing stands there");
        assert_eq!(found(5, Vec::new()), (vec![], vec![], vec![2]), "no cluster was reached");
    }

    /// An object beside the volume its cluster is seen through casts into the
    /// picture while its sphere three times as wide reaches that volume. One
    /// that no reached cluster lists casts nothing there.
    #[test]
    fn shadows_come_from_the_clusters_that_list_the_object() {
        let casters = |rules: &'static VisibilityRules, clusters: &[(u16, &[RealPlane3d])]| {
            let world = tunnel_world(4.1, None);
            let collected = level(rules, door_tunnel(), None).collect(
                parts(&world), &input(view([0.5, 0.0, 0.0])), &region(clusters), WalkLimit::default(), false,
            );
            (slots(&collected.set), collected.casters)
        };
        // Its center is in cluster 4 and its sphere of 0.35 also reaches 3.
        let whole: &[RealPlane3d] = &[];
        assert_eq!(casters(&VisibilityRules::REACH, &[(3, whole)]).1, vec![ObjectIndex(0)], "Reach's rule is the same");
        assert_eq!(casters(&VisibilityRules::REACH, &[(2, whole)]).1, Vec::new());
        assert_eq!(casters(&VisibilityRules::HALO3, &[(3, whole), (4, whole)]), (vec![0], vec![ObjectIndex(0)]));
        assert_eq!(casters(&VisibilityRules::HALO3, &[(3, whole)]), (vec![0], vec![ObjectIndex(0)]), "seen from its neighbor alone");
        assert_eq!(casters(&VisibilityRules::HALO3, &[(2, whole)]), (Vec::new(), Vec::new()));
        // y at most -0.5, then at most -2.
        assert_eq!(casters(&VisibilityRules::HALO3, &[(4, &[side(1.0, -0.5)])]), (Vec::new(), vec![ObjectIndex(0)]));
        assert_eq!(casters(&VisibilityRules::HALO3, &[(4, &[side(1.0, -2.0)])]), (Vec::new(), Vec::new()));
        assert_eq!(casters(&VisibilityRules::HALO2, &[(4, whole)]).1, Vec::new(), "control: another game gathers its own");
    }

    /// Halo 4 asks for the object itself, and also lists the unseen for those
    /// whose definition wants its shadow's bounds tested.
    #[test]
    fn halo4_lists_the_objects_of_a_cluster_beside_those_it_sees() {
        let found = |clusters: &[(u16, &[RealPlane3d])]| {
            let world = tunnel_world(4.1, None);
            let collected = level(&VisibilityRules::HALO4, door_tunnel(), None).collect(
                parts(&world), &input(view([0.5, 0.0, 0.0])), &region(clusters), WalkLimit::default(), false,
            );
            (collected.casters, collected.listed)
        };
        assert_eq!(found(&[(4, &[])]), (vec![ObjectIndex(0)], vec![ObjectIndex(0)]));
        // y at most -0.5: three times its sphere would reach it.
        assert_eq!(found(&[(4, &[side(1.0, -0.5)])]), (Vec::new(), vec![ObjectIndex(0)]));
        assert_eq!(found(&[(2, &[])]), (Vec::new(), Vec::new()));
    }

    #[test]
    fn halo_4_submits_the_cheap_emitters_of_the_objects_a_view_collects() {
        for (rules, by_object) in [(&VisibilityRules::REACH, true), (&VisibilityRules::HALO4, true), (&VisibilityRules::H2A, true), (&VisibilityRules::HALO3, false)] {
            assert_eq!(level(rules, door_tunnel(), None).submits_by_object(), by_object);
        }
    }

    /// An object is collected through the portals the view looks along, never
    /// for being near: a camera turned away leaves it out.
    #[test]
    fn a_view_collects_the_objects_its_portals_show() {
        let world = tunnel_world(5.5, None);
        let seen = |x: f32| {
            let (position, forward) = ([0.5, 0.0, 0.0], [x, 0.0, 0.0]);
            let view = View { view: look_along(position, forward, [0.0, 0.0, 1.0]), forward, ..view(position) };
            let mut seen = Vec::new();
            level(&VisibilityRules::HALO3, door_tunnel(), None).extend_seen_objects(&view, at(0), &world.objects, &[ObjectIndex(0)], &mut seen);
            seen
        };
        assert_eq!(seen(1.0), vec![ObjectIndex(0)]);
        assert!(seen(-1.0).is_empty(), "the camera looks away");
    }

    /// The walk from the middle of the tunnel's first cluster.
    fn walk(world: &RenderWorld, limit: WalkLimit) -> VisibleLevel {
        let input = input(view([0.5, 0.0, 0.0]));
        let exposure = ExposureValue { value: 1.0, stops: 0.0, settled: true };
        let cx = ViewContext { world: parts(world), sim: &world.sim, input: &input, time: 0.0, dt: 0.0, visible: None, exposure, grain_frame: 0 };
        // There are no leaves here: the camera stays in its last cluster.
        let visible = walk_level(&cx, &mut CameraClusterState { last: Some(at(0)) }, |start| {
            assert_eq!(start, at(0));
            limit
        });
        assert!(visible.outside);
        assert_eq!(visible.start, Some(at(0)));
        visible
    }

    #[test]
    fn a_closed_door_hides_the_object_behind_it() {
        let doors = |position| {
            let machine = LevelMachine {
                created: 0,
                placement: 0,
                unique_id: 77,
                position,
                center: engine_point([3.0, 0.0, 0.0]),
                radius: 1.0,
                door: true,
                cluster: Some(at(2)),
            };
            Some(level_doors_from(&door_tunnel(), vec![machine], Vec::new()))
        };
        for (doors, clusters, drawn) in [(doors(0.0), 3, false), (doors(1.0), 6, true), (None, 6, true)] {
            let visible = walk(&tunnel_world(5.5, doors), WalkLimit::default());
            assert_eq!((visible.clusters.len(), visible.set.contains(0)), (clusters, drawn));
        }
    }

    /// An object is seen from every cluster its sphere reaches, not only from
    /// the one that holds it.
    #[test]
    fn an_object_is_in_every_cluster_its_sphere_reaches() {
        let clusters = |x: f32| -> Vec<u16> {
            let world = tunnel_world(x, None);
            let level = world.assets.visibility.as_deref().expect("the tunnel");
            level.collect(parts(&world), &input(view([0.5, 0.0, 0.0])), &VisibilityRegion::default(), WalkLimit::default(), false);
            let kept = level.kept(parts(&world));
            (0..6).filter(|cluster| kept.objects.within(at(*cluster)) == [0]).collect()
        };
        assert_eq!(clusters(4.5), [4]);
        assert_eq!(clusters(4.1), [3, 4]);

        // It leaves the clusters it no longer reaches.
        let mut partition = ObjectPartition::new(2);
        partition.put(1, vec![at(3), at(4)], true);
        partition.put(0, vec![at(4)], true);
        assert_eq!(partition.within(at(4)), [0, 1]);
        partition.put(1, vec![at(5)], true);
        assert!(partition.within(at(3)).is_empty());
        assert_eq!(partition.within(at(4)), [0]);
        assert_eq!(partition.within(at(5)), [1]);
    }

    /// Halo 2 walks a cluster's objects with a collision model first, then the
    /// others, the one connected last first (MCC Sapien 0x671700, 0xA64348);
    /// one that moved more than 0.1 connects anew (0x9C7B01). The control: the
    /// other games' lists ascend.
    #[test]
    fn halo2_lists_the_object_connected_last_first() {
        let mut lists = [ListOrder::of(GameFamily::Halo2), ListOrder::of(GameFamily::Halo3)]
            .map(|order| ObjectPartition { order, ..ObjectPartition::new(3) });
        let mut place = |owner: usize, x: f32, set_down: bool| {
            lists.each_mut().map(|partition| {
                partition.places[owner].collides = owner != 1;
                let connected = partition.connect(owner, BoundingSphere { center: [x, 0.0, 0.0], radius: 1.0 }, set_down);
                partition.put(owner, vec![at(4)], connected);
                partition.within(at(4)).to_vec()
            })
        };
        place(0, 0.0, false);
        place(1, 0.0, false);
        assert_eq!(place(2, 0.0, false), [vec![2, 0, 1], vec![0, 1, 2]]);
        assert_eq!(place(0, 0.05, false), [vec![2, 0, 1], vec![0, 1, 2]], "a small move connects nothing");
        assert_eq!(place(0, 0.2, false), [vec![0, 2, 1], vec![0, 1, 2]]);
        assert_eq!(place(2, 0.01, true), [vec![2, 0, 1], vec![0, 1, 2]], "an edit connects it anew however near");
        assert_eq!(place(0, 0.4, false), [vec![0, 2, 1], vec![0, 1, 2]]);
        assert_eq!(early_movers_first(vec![0, 1, 2, 3], |at| at == 2 || at == 3), [2, 3, 0, 1], "an early mover moves first (0x9D8C20)");
        assert_eq!(place(1, 5.0, false), [vec![0, 2, 1], vec![0, 1, 2]], "no collision model: always after the others");
    }

    #[test]
    fn moving_the_camera_clears_and_reuses_deduplication_sets() {
        let world = tunnel_world(4.1, None);
        let level = world.assets.visibility.as_deref().expect("the tunnel");
        // The same object can be reached through both clusters.
        let region = region(&[(3, &[]), (4, &[])]);
        let collect = |x| {
            let input = input(view([x, 0.0, 0.0]));
            let limit = WalkLimit { far: Some(2.0), portals: false };
            slots(&level.collect(parts(&world), &input, &region, limit, false).set)
        };
        assert_eq!(collect(3.0), [0]);
        let capacities = {
            let kept = level.kept(parts(&world));
            assert!(kept.seen.contains(0) && kept.owners_seen.contains(0));
            (kept.seen.0.capacity(), kept.owners_seen.0.capacity())
        };
        assert!(collect(1.0).is_empty());
        {
            let kept = level.kept(parts(&world));
            assert!(!kept.seen.contains(0) && !kept.owners_seen.contains(0));
            assert_eq!((kept.seen.0.capacity(), kept.owners_seen.0.capacity()), capacities);
        }
        assert_eq!(collect(2.5), [0]);
    }

    #[test]
    fn a_limit_shortens_the_walk_and_not_the_picture() {
        let world = tunnel_world(4.5, None);
        let open = walk(&world, WalkLimit::default());
        assert!(open.set.contains(0));
        // The portals go on, the object is too far.
        let gathered = walk(&world, WalkLimit { far: Some(2.0), portals: false });
        assert_eq!(gathered.clusters.len(), 6);
        assert!(!gathered.set.contains(0));
        let walked = gathered.walk.expect("a walk");
        assert_eq!((walked.projection.z_far, walked.far), (None, Some(2.0)));
        let stopped = walk(&world, WalkLimit { far: Some(2.0), portals: true });
        assert!(stopped.clusters.len() < 6 && !stopped.set.contains(0));
        assert_eq!(stopped.walk.expect("a walk").projection.z_far, Some(2.0));
    }

    #[test]
    fn a_ce_sky_removes_the_portal_far_plane_but_keeps_the_receiver_limit() {
        let level = level(&VisibilityRules::HALO1, PortalGraph::default(), None);
        let mut view = view([0.5, 0.0, 0.0]);
        view = view.with_planes(0.0078125, Some(1024.0));
        assert_eq!(walk_projection(&view).z_far, Some(1024.0));

        let sky = level.portal_region(&view, at(0), WalkLimit { far: Some(80.0), portals: false });
        assert_eq!((sky.projection.z_far, sky.far), (None, Some(80.0)));

        let indoor = level.portal_region(&view, at(0), WalkLimit { far: Some(80.0), portals: true });
        assert_eq!((indoor.projection.z_far, indoor.far), (Some(80.0), Some(80.0)));
    }

    /// Halo CE's active clusters are the stored row (Sapien `0x4CBB10`): also
    /// the ones behind the eye, which the walk never reaches. Halo 3 has no
    /// such row.
    #[test]
    fn a_ce_eye_activates_the_stored_pvs_of_its_cluster() {
        let mut tunnel = door_tunnel();
        for portal in &mut tunnel.bsps[0].portals {
            std::mem::swap(&mut portal.front, &mut portal.back);
        }
        // Cluster 2 sees 0 to 3, the others only themselves.
        let rows: Vec<u8> = [1_u32, 2, 0b1111, 8, 16, 32].into_iter().flat_map(u32::to_le_bytes).collect();
        tunnel.bsps[0].pvs = ClusterPvs::from_cluster_data(&rows, 6);
        let ce = level(&VisibilityRules::HALO1, tunnel, None);
        assert_eq!(ce.active_row(at(2)), Some([0, 1, 2, 3].map(at).to_vec()));
        let walked = ce.portal_region(&view([2.5, 0.0, 0.0]), at(2), WalkLimit::default()).region;
        let mut walked: Vec<u16> = walked.clusters.iter().map(|reached| reached.cluster.cluster).collect();
        walked.sort_unstable();
        assert_eq!(walked, [2, 3], "control: the walk looks ahead only");

        assert_eq!(level(&VisibilityRules::HALO1, door_tunnel(), None).active_row(at(2)), None, "no PVS stored");
        assert_eq!(level(&VisibilityRules::HALO3, door_tunnel(), None).active_row(at(2)), None);
    }

    #[test]
    fn a_ce_light_is_not_seen_past_the_far_plane_under_a_sky() {
        // Halo CE's portals face their back cluster.
        let mut tunnel = door_tunnel();
        for portal in &mut tunnel.bsps[0].portals {
            std::mem::swap(&mut portal.front, &mut portal.back);
        }
        let level = level(&VisibilityRules::HALO1, tunnel, None);
        let walked = |limit| level.portal_region(&view([0.5, 0.0, 0.0]), at(0), limit).region;
        let ahead = engine_point([4.5, 0.0, 0.0]);
        let seen = |region: &VisibilityRegion, radius| region.clusters.iter().any(|row| region.test_sphere(row.cluster, ahead, radius));
        assert!(seen(&walked(WalkLimit::default()), 0.1));
        // The portals go on past it, a sphere has to reach back to it.
        let limited = walked(WalkLimit { far: Some(2.0), portals: false });
        assert_eq!(limited.clusters.len(), 6);
        assert!(!seen(&limited, 0.1) && seen(&limited, 3.0));
        assert!(limited.volumes.iter().all(|volume| volume.world_bounds.is_some()));
    }

    #[test]
    fn a_set_answers_for_the_list_it_has_now() {
        let parts: Arc<[u16]> = Arc::from([3]);
        let mut set = VisibleSet::new(vec![(70, 1.0), (2, 0.5)], vec![(2, Arc::clone(&parts)), (70, Arc::from([1]))]);
        assert!(set.contains(70) && set.contains(2) && !set.contains(3) && !set.contains(700));
        assert_eq!(set.parts_of(2), Some(&parts));
        assert_eq!(set.parts_of(3), None);
        set.instances.retain(|(slot, _)| *slot != 70);
        assert!(!set.contains(70) && set.contains(2));
    }

    #[test]
    fn a_ray_goes_through_the_point_it_was_asked_for() {
        let forward = [0.6, 0.0, -0.8];
        let position = [100.0, 2000.0, 30.0];
        let picture = |far| View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 1.5, 0.0078125, far),
            size: [300, 200],
            forward,
            ..View::default()
        };
        for far in [None, Some(1024.0)] {
            let view = picture(far);
            let (origin, middle) = camera_ray(&view, [0.0, 0.0]);
            assert_eq!(origin, position);
            assert!((dot(middle, forward) - 1.0).abs() < 1e-5, "{middle:?}");
            let frame = view_frame_of(&view);
            let half = 0.5_f32.tan();
            let (_, edge) = camera_ray(&view, [1.0, 0.0]);
            assert!((dot(edge, frame.right) / dot(edge, forward) - 1.5 * half).abs() < 1e-4);
            let (_, top) = camera_ray(&view, [0.0, 1.0]);
            assert!((dot(top, frame.up) / dot(top, forward) - half).abs() < 1e-4);
        }
        // Orthographic: parallel rays, each from its own point.
        let mut flat = picture(None);
        flat.projection = [[0.1, 0.0, 0.0, 0.0], [0.0, 0.1, 0.0, 0.0], [0.0, 0.0, 0.01, 0.0], [0.0, 0.0, 1.0, 1.0]];
        let frame = view_frame_of(&flat);
        let (from, direction) = camera_ray(&flat, [0.5, 0.0]);
        assert!((dot(direction, forward) - 1.0).abs() < 1e-5);
        let beside: [f32; 3] = std::array::from_fn(|i| from[i] - position[i]);
        assert!((dot(beside, frame.right) - 5.0).abs() < 1e-2, "{beside:?}");
    }
}
