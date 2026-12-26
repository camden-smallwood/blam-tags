//! Instances of meshes: structure, instanced geometry, sky, objects, decals,
//! water, decorators; and the table that holds a world's.
//!
//! A slot of the table belongs to one instance for the life of the world: a
//! retired slot is not used again, and new rows go to the end. Slot order
//! decides the ties of every sort, so it is part of the picture.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::real_math::BoundingSphere;

use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshEntry, MeshId};
use crate::render::render_picking::Picked;

/// The kinds of [`PickId`]s beside instances, objects and effects.
pub mod pick_kind {
    pub const WATER: u8 = 3;
    pub const DECAL: u8 = 4;
    pub const DECORATOR: u8 = 5;
    pub const PATCHY_FOG: u8 = 6;
}

/// What picking names: the kind in the top four bits, the index below.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PickId(pub u32);

impl PickId {
    pub const NONE: PickId = PickId(0);
    const INDEX_BITS: u32 = 28;
    const INDEX_MASK: u32 = (1 << Self::INDEX_BITS) - 1;

    /// `kind` (1..=15) and `index` (below 2^28).
    pub const fn new(kind: u8, index: u32) -> PickId {
        PickId(((kind as u32) << Self::INDEX_BITS) | (index & Self::INDEX_MASK))
    }

    pub const fn instance(index: u32) -> PickId {
        Self::new(1, index)
    }

    pub const fn object(index: u32) -> PickId {
        Self::new(2, index)
    }

    /// The kind of [`Self::effect`]: no drawable of any game's takes it.
    const EFFECT_KIND: u8 = 8;

    /// An effect of the object `created`, its `Level::objects` index. It
    /// selects nothing, but stops drawing with its object.
    pub const fn effect(created: u32) -> PickId {
        Self::new(Self::EFFECT_KIND, created)
    }

    /// What `kind` was given to [`Self::new`]; 0 for [`Self::NONE`].
    pub const fn kind(self) -> u8 {
        (self.0 >> Self::INDEX_BITS) as u8
    }

    pub fn decode(self) -> Picked {
        let index = self.0 & Self::INDEX_MASK;
        match self.kind() {
            0 => Picked::Nothing,
            1 => Picked::Instance(index),
            2 => Picked::Object(index),
            Self::EFFECT_KIND => Picked::Effect(index),
            kind => Picked::Other(kind, index),
        }
    }
}

/// What kind of drawable an instance is, for stage selection. The first 32 bits
/// are named; the rest are free.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DrawableTags(pub u64);

impl DrawableTags {
    pub const STRUCTURE: DrawableTags = DrawableTags(1 << 0);
    pub const INSTANCE: DrawableTags = DrawableTags(1 << 1);
    pub const SKY: DrawableTags = DrawableTags(1 << 2);
    pub const OBJECT: DrawableTags = DrawableTags(1 << 3);
    pub const DECAL: DrawableTags = DrawableTags(1 << 4);
    pub const WATER: DrawableTags = DrawableTags(1 << 5);
    pub const DECORATOR: DrawableTags = DrawableTags(1 << 6);
    /// Decals drawn after static lighting, apart from those [`Self::DECAL`]
    /// draws into the albedo.
    pub const DECAL_LIT: DrawableTags = DrawableTags(1 << 7);
    /// Patchy fog's sheets, drawn in the transparents' sort.
    pub const PATCHY_FOG: DrawableTags = DrawableTags(1 << 8);
    /// Caster stand-ins, drawn only by the stages that make a shadow map. A rig
    /// bit.
    pub const SHADOW_CASTER: DrawableTags = DrawableTags(1 << 9);
    /// Shadow boxes, drawn only by the stages that apply a shadow. A rig bit.
    pub const SHADOW_VOLUME: DrawableTags = DrawableTags(1 << 10);
    /// The volumes of lights drawn on the screen. A rig bit.
    pub const LIGHT_VOLUME: DrawableTags = DrawableTags(1 << 11);
    /// Flare quads. A rig bit.
    pub const FLARE: DrawableTags = DrawableTags(1 << 12);
    /// The second draw of Halo 3's decals that change the bump map after the
    /// albedo.
    pub const DECAL_BUMP: DrawableTags = DrawableTags(1 << 13);
    /// Halo 4's shadow boxes: only the apply stage selects them, with
    /// [`Self::SHADOW_VOLUME`].
    pub const H4_SHADOW_BOX: DrawableTags = DrawableTags(1 << 14);
    /// Halo 4's object shadow casters: only the stage that makes the map
    /// selects them, with [`Self::SHADOW_CASTER`].
    pub const H4_SHADOW_MIRROR: DrawableTags = DrawableTags(1 << 15);
    /// Particle quads: effect scenery, weather and flock particles.
    pub const PARTICLES: DrawableTags = DrawableTags(1 << 16);
    /// The plain look's model batches.
    pub const PLAIN_MODEL: DrawableTags = DrawableTags(1 << 17);
    /// Halo CE's detail objects: drawn only by their own stage.
    pub const CE_DETAIL_OBJECT: DrawableTags = DrawableTags(1 << 18);
    /// The plain look's collision and physics batches drawn over the model.
    pub const PLAIN_OVERLAY: DrawableTags = DrawableTags(1 << 19);
    /// A quad over the whole screen that a game's frame draws in its own stage
    /// (Halo 2's fog, bloom and gamma passes, Halo CE's fog screen).
    pub const SCREEN: DrawableTags = DrawableTags(1 << 20);
    /// Reach's and Halo 4's imposters: only the imposter stage selects them,
    /// with [`Self::SHADOW_VOLUME`].
    pub const IMPOSTER: DrawableTags = DrawableTags(1 << 21);
    /// The plain look's hovered material (the Material Editor's highlight).
    pub const PLAIN_HIGHLIGHT: DrawableTags = DrawableTags(1 << 22);
    /// What Halo 4's forward lights draw again: only their stage selects it,
    /// with [`Self::SHADOW_VOLUME`].
    pub const H4_FORWARD_LIGHT: DrawableTags = DrawableTags(1 << 23);
    /// Halo 4's casters of a light's shadow: only the stage that makes that map
    /// selects them, with [`Self::SHADOW_CASTER`].
    pub const H4_LIGHT_SHADOW_MIRROR: DrawableTags = DrawableTags(1 << 24);
    /// A lone Halo 4 object: the quad of its lights.
    pub const H4_OBJECT_LIGHTS: DrawableTags = DrawableTags(1 << 25);
    /// A lone Halo 4 object: the bloom curve's quad.
    pub const H4_BLOOM_CURVE: DrawableTags = DrawableTags(1 << 26);
    /// A lone Halo 4 object: the caster of its self shadow.
    pub const H4_SELF_SHADOW_MIRROR: DrawableTags = DrawableTags(1 << 27);
    /// A lone Halo 4 object: the quad that applies its self shadow.
    pub const H4_SELF_SHADOW_APPLY: DrawableTags = DrawableTags(1 << 28);
    /// A lone Halo 4 object: what active camouflage draws of it.
    pub const H4_CAMO: DrawableTags = DrawableTags(1 << 29);
    /// An object's shield mesh, of Halo 4 and Reach.
    pub const SHIELD: DrawableTags = DrawableTags(1 << 30);
    /// The plain look's ground grid.
    pub const PLAIN_GRID: DrawableTags = DrawableTags(1 << 31);
    /// Model rows eligible for Halo 4's independent floating sun map after edits.
    pub const H4_FLOATING_SHADOW_SOURCE: DrawableTags = DrawableTags(1 << 32);
    /// Halo 3, ODST and Reach: the objects a scope shows in green.
    pub const SCOPE_TARGET: DrawableTags = DrawableTags(1 << 33);
    /// What a level's rig adds only for its own stages: never drawn by the
    /// frame's stages, never picked.
    pub const RIG: DrawableTags =
        Self::SHADOW_CASTER.union(Self::SHADOW_VOLUME).union(Self::LIGHT_VOLUME).union(Self::FLARE);
    pub const ALL: DrawableTags = DrawableTags(u64::MAX);
    /// Every named bit: the test keeps them apart.
    #[cfg(any(test, feature = "test-support"))]
    pub const NAMED: [DrawableTags; 34] = [
        Self::STRUCTURE,
        Self::INSTANCE,
        Self::SKY,
        Self::OBJECT,
        Self::DECAL,
        Self::WATER,
        Self::DECORATOR,
        Self::DECAL_LIT,
        Self::PATCHY_FOG,
        Self::SHADOW_CASTER,
        Self::SHADOW_VOLUME,
        Self::LIGHT_VOLUME,
        Self::FLARE,
        Self::DECAL_BUMP,
        Self::H4_SHADOW_BOX,
        Self::H4_SHADOW_MIRROR,
        Self::PARTICLES,
        Self::PLAIN_MODEL,
        Self::CE_DETAIL_OBJECT,
        Self::PLAIN_OVERLAY,
        Self::SCREEN,
        Self::IMPOSTER,
        Self::PLAIN_HIGHLIGHT,
        Self::H4_FORWARD_LIGHT,
        Self::H4_LIGHT_SHADOW_MIRROR,
        Self::H4_OBJECT_LIGHTS,
        Self::H4_BLOOM_CURVE,
        Self::H4_SELF_SHADOW_MIRROR,
        Self::H4_SELF_SHADOW_APPLY,
        Self::H4_CAMO,
        Self::SHIELD,
        Self::PLAIN_GRID,
        Self::H4_FLOATING_SHADOW_SOURCE,
        Self::SCOPE_TARGET,
    ];

    pub const fn union(self, other: DrawableTags) -> DrawableTags {
        DrawableTags(self.0 | other.0)
    }

    pub const fn intersects(self, other: DrawableTags) -> bool {
        self.0 & other.0 != 0
    }
}

/// How an instance is lit.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum InstanceLighting {
    #[default]
    None,
    /// By `page` of its BSP's lightmap.
    PerPixel { bsp: u8, page: u16 },
    /// By the BSP's buffer of vertex light, its first vertex at `offset`;
    /// `scale` is what the stored values are multiplied by.
    PerVertex { bsp: u8, offset: u32, scale: f32 },
    Probe(u32),
    Prt,
}

/// Which parts of the mesh the instance draws at the moment (level of detail,
/// region permutations). A stage's own part list wins, then the visible set's,
/// then this.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum PartChoice {
    #[default]
    All,
    Some(Arc<[u16]>),
    None,
}

/// One placed mesh.
#[derive(Debug, Clone)]
pub struct Instance {
    pub mesh: MeshId,
    /// Where it was placed, at rest: a 4x3 matrix, column major (see
    /// `blam_tags::math::matrix_math`). What moves gets its transform from its
    /// object's row, or from [`InstanceTable::set_transform`].
    pub transform: [f32; 12],
    pub lighting: InstanceLighting,
    pub cubemap: Option<u16>,
    pub fade: FadeRange,
    /// BSP and cluster.
    pub cluster: Option<(u8, u16)>,
    pub tags: DrawableTags,
    pub pick: PickId,
    /// The row in `ObjectStates` of the object it belongs to.
    pub object: Option<ObjectIndex>,
    pub parts: PartChoice,
    /// What the layer menu hides it with.
    pub layer: Layer,
}

/// A slot that is still the same instance: held by followers, edits and lists
/// that outlive an edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InstanceHandle {
    pub slot: u32,
    pub generation: u32,
}

/// One slot of the table.
#[derive(Clone)]
struct Row {
    instance: Instance,
    /// The mesh's sphere under the instance's transform.
    sphere: BoundingSphere,
    /// The table revision when this row last changed.
    revision: u64,
    generation: u32,
    live: bool,
}

/// Slots whose clusters were given after the load, both ways.
#[derive(Clone, Default)]
struct PlacedClusters {
    by_slot: BTreeMap<u32, Arc<[ClusterReference]>>,
    /// Slots ascending. Only looked up, never walked.
    by_cluster: HashMap<ClusterReference, Vec<u32>>,
}

impl PlacedClusters {
    fn put(&mut self, slot: u32, clusters: Vec<ClusterReference>) {
        if let Some(before) = self.by_slot.remove(&slot) {
            for cluster in before.iter() {
                if let Some(slots) = self.by_cluster.get_mut(cluster)
                    && let Ok(at) = slots.binary_search(&slot)
                {
                    slots.remove(at);
                }
            }
        }
        for cluster in &clusters {
            let slots = self.by_cluster.entry(*cluster).or_default();
            if let Err(at) = slots.binary_search(&slot) {
                slots.insert(at, slot);
            }
        }
        self.by_slot.insert(slot, clusters.into());
    }
}

/// Rows of one block: what a change copies while a packet still holds the
/// table.
const BLOCK_ROWS: usize = 256;

/// All instances of a world, by slot. A clone copies `Arc`s; a change after it
/// copies the block of the row it touches.
#[derive(Clone)]
pub struct InstanceTable {
    /// [`BLOCK_ROWS`] rows each, the last one fewer.
    blocks: Vec<Arc<Vec<Row>>>,
    len: usize,
    /// The meshes' own spheres, by mesh.
    spheres: Arc<Vec<BoundingSphere>>,
    placed: Arc<PlacedClusters>,
    revision: u64,
}

fn placed_sphere(spheres: &[BoundingSphere], instance: &Instance) -> BoundingSphere {
    spheres.get(instance.mesh.0 as usize).copied().unwrap_or_default().transformed(&instance.transform)
}

impl InstanceTable {
    pub fn from_rows(rows: Vec<Instance>) -> Self {
        let mut table = Self {
            blocks: Vec::with_capacity(rows.len().div_ceil(BLOCK_ROWS)),
            len: 0,
            spheres: Arc::default(),
            placed: Arc::default(),
            revision: 0,
        };
        for row in rows {
            table.add(row);
        }
        table
    }

    fn add(&mut self, instance: Instance) -> u32 {
        let slot = self.len;
        let row = Row { sphere: placed_sphere(&self.spheres, &instance), instance, revision: self.revision, generation: 0, live: true };
        match self.blocks.last_mut() {
            Some(block) if !slot.is_multiple_of(BLOCK_ROWS) => Arc::make_mut(block).push(row),
            _ => {
                let mut block = Vec::with_capacity(BLOCK_ROWS);
                block.push(row);
                self.blocks.push(Arc::new(block));
            }
        }
        self.len += 1;
        slot as u32
    }

    fn row(&self, slot: u32) -> &Row {
        &self.blocks[slot as usize / BLOCK_ROWS][slot as usize % BLOCK_ROWS]
    }

    fn change(&mut self, slot: u32, change: impl FnOnce(&mut Row)) {
        let Self { blocks, spheres, revision, .. } = self;
        *revision += 1;
        let row = &mut Arc::make_mut(&mut blocks[slot as usize / BLOCK_ROWS])[slot as usize % BLOCK_ROWS];
        change(row);
        row.sphere = placed_sphere(spheres, &row.instance);
        row.revision = *revision;
    }

    /// Takes the spheres of `meshes`, the world's list: [`Self::sphere`] needs
    /// them. To be called when meshes were added, before rows that name them.
    pub(crate) fn measure(&mut self, meshes: &[MeshEntry]) {
        let known = self.spheres.len();
        if meshes.len() == known {
            return;
        }
        let spheres: Arc<Vec<BoundingSphere>> = Arc::new(meshes.iter().map(MeshEntry::local_sphere).collect());
        for block in &mut self.blocks {
            if block.iter().any(|row| row.instance.mesh.0 as usize >= known) {
                for row in Arc::make_mut(block).iter_mut() {
                    row.sphere = placed_sphere(&spheres, &row.instance);
                }
            }
        }
        self.spheres = spheres;
    }

    /// Slots, retired ones included.
    #[allow(clippy::len_without_is_empty)] // nobody asks whether a world has no instance
    pub fn len(&self) -> usize {
        self.len
    }

    /// The row in `slot`, below [`Self::len`]; a retired one as it last stood.
    pub fn get(&self, slot: u32) -> &Instance {
        &self.row(slot).instance
    }

    /// Live rows, in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &Instance)> {
        let rows = self.blocks.iter().flat_map(|block| block.iter());
        rows.enumerate().filter(|(_, row)| row.live).map(|(slot, row)| (slot as u32, &row.instance))
    }

    pub fn handle(&self, slot: u32) -> InstanceHandle {
        InstanceHandle { slot, generation: self.row(slot).generation }
    }

    /// The handle's slot; `None` once it is retired.
    pub fn resolve(&self, handle: InstanceHandle) -> Option<u32> {
        if handle.slot as usize >= self.len {
            return None;
        }
        let row = self.row(handle.slot);
        (row.live && row.generation == handle.generation).then_some(handle.slot)
    }

    /// The mesh's bounds under the row's transform, world space: right for what
    /// is no object. Culls ask `WorldRef::sphere`.
    pub fn sphere(&self, slot: u32) -> BoundingSphere {
        self.row(slot).sphere
    }

    pub fn set_transform(&mut self, slot: u32, transform: [f32; 12]) {
        if self.get(slot).transform != transform {
            self.change(slot, |row| row.instance.transform = transform);
        }
    }

    pub fn set_parts(&mut self, slot: u32, parts: PartChoice) {
        if self.get(slot).parts != parts {
            self.change(slot, |row| row.instance.parts = parts);
        }
    }

    /// Another row for the same instance: handles to it stay good.
    pub fn replace(&mut self, slot: u32, row: Instance) {
        self.change(slot, |held| held.instance = row);
    }

    /// New rows go to the end; a retired slot is not used again while the world
    /// lives, so slot order (which decides ties in every sort) never changes
    /// for what was there.
    pub fn push(&mut self, row: Instance, clusters: &[ClusterReference]) -> u32 {
        self.revision += 1;
        let slot = self.add(row);
        Arc::make_mut(&mut self.placed).put(slot, clusters.to_vec());
        slot
    }

    pub fn retire(&mut self, slot: u32) {
        if !self.row(slot).live {
            return;
        }
        self.change(slot, |row| {
            row.live = false;
            row.generation += 1;
        });
        Arc::make_mut(&mut self.placed).put(slot, Vec::new());
    }

    /// The object partition entry of a moved object: the clusters it is seen
    /// from.
    pub fn set_clusters(&mut self, slot: u32, clusters: Vec<ClusterReference>) {
        if self.clusters_of(slot) != Some(clusters.as_slice()) {
            self.revision += 1;
            Arc::make_mut(&mut self.placed).put(slot, clusters);
        }
    }

    /// The clusters given to `slot` since the load; `None`: those of
    /// `LevelAssets::clusters` still hold. Empty for a retired slot.
    pub(crate) fn clusters_of(&self, slot: u32) -> Option<&[ClusterReference]> {
        self.placed.by_slot.get(&slot).map(|clusters| &**clusters)
    }

    /// The slots that [`Self::set_clusters`] and [`Self::push`] put into
    /// `cluster`, ascending: they are not in `LevelAssets::clusters`.
    pub(crate) fn placed_in(&self, cluster: ClusterReference) -> &[u32] {
        self.placed.by_cluster.get(&cluster).map(Vec::as_slice).unwrap_or_default()
    }

    /// Goes up with every change.
    #[cfg(test)]
    fn revision(&self) -> u64 {
        self.revision
    }

    /// The table revision when the row in `slot` last changed: rows above the
    /// number a reader last saw are the ones to write again.
    pub(crate) fn row_revision(&self, slot: u32) -> u64 {
        self.row(slot).revision
    }
}

/// One row as the GPU has it: 80 bytes, `@group(0) @binding(0)`. Rows stay in
/// one storage buffer indexed by slot; only those that changed are written.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceRow {
    /// Three rows of four, world from model.
    pub transform: [f32; 12],
    pub fade: f32,
    pub pad: [u32; 3],
    pub material: u32,
    /// `bsp << 16 | cluster`, `!0` for none.
    pub cluster: u32,
    pub instance: u32,
    pub pick: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_mesh::MeshDesc;
    use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, scale_translation};
    use blam_tags::math::real_math::Aabb;

    /// Every named tag is one bit and no two share it; the rig's set holds
    /// only the rig's.
    #[test]
    fn drawable_tag_bits_are_apart() {
        let mut seen = 0u64;
        for tag in DrawableTags::NAMED {
            assert_eq!(tag.0.count_ones(), 1, "{tag:?}");
            assert_eq!(seen & tag.0, 0, "{tag:?} shares a bit");
            seen |= tag.0;
        }
        assert!(!DrawableTags::RIG.intersects(DrawableTags::DECAL_BUMP.union(DrawableTags::OBJECT).union(DrawableTags::STRUCTURE)));
        assert!(DrawableTags::RIG.intersects(DrawableTags::FLARE));
    }

    #[test]
    fn pick_ids_round_trip() {
        assert_eq!(PickId::instance(12345).decode(), Picked::Instance(12345));
        assert_eq!(PickId::object(7).decode(), Picked::Object(7));
        assert_eq!(PickId::NONE.decode(), Picked::Nothing);
        assert_eq!(PickId::effect(7).decode(), Picked::Effect(7));
        assert_eq!(PickId::new(9, 3).decode(), Picked::Other(9, 3));
        assert_eq!(PickId::new(pick_kind::DECORATOR, 3).kind(), pick_kind::DECORATOR);
    }

    fn instance(mesh: u32) -> Instance {
        Instance {
            mesh: MeshId(mesh),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::INSTANCE,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::All,
            layer: Layer::Instances,
        }
    }

    #[test]
    fn a_retired_slot_is_never_another_instance() {
        let mut table = InstanceTable::from_rows((0..300).map(|_| instance(0)).collect());
        let (kept, gone) = (table.handle(299), table.handle(7));
        table.retire(7);
        assert_eq!((table.resolve(kept), table.resolve(gone)), (Some(299), None));
        assert_eq!(table.resolve(table.handle(7)), None, "a handle taken afterwards does not bring it back");
        assert_eq!(table.push(instance(0), &[]), 300);
        assert_eq!((table.len(), table.iter().count()), (301, 300));
        assert!(table.iter().all(|(slot, _)| slot != 7));
        table.replace(299, instance(0));
        assert_eq!(table.resolve(kept), Some(299));
    }

    #[test]
    fn a_change_leaves_the_copy_alone_and_marks_its_row() {
        let bounds = Aabb { min: [-1.0, 0.0, 0.0], max: [1.0, 0.0, 0.0] };
        let desc = MeshDesc::new(Default::default(), Vec::<u8>::new(), Vec::<u32>::new(), Vec::new(), bounds);
        let mut table = InstanceTable::from_rows(vec![instance(0), instance(0)]);
        table.measure(&[MeshEntry { desc }]);
        assert_eq!(table.sphere(1), BoundingSphere { center: [0.0; 3], radius: 1.0 });
        let (before, seen) = (table.clone(), table.revision());
        table.set_transform(1, scale_translation(2.0, [5.0, 0.0, 0.0]));
        assert_eq!(table.sphere(1), BoundingSphere { center: [5.0, 0.0, 0.0], radius: 2.0 });
        assert_eq!(before.get(1).transform, IDENTITY_TRANSFORM);
        assert!(table.row_revision(1) > seen && table.row_revision(0) <= seen);
        let now = table.revision();
        table.set_transform(1, scale_translation(2.0, [5.0, 0.0, 0.0]));
        assert_eq!(table.revision(), now, "the same place again is no change");
    }

    #[test]
    fn clusters_given_later_replace_the_loaded_ones() {
        let cluster = |cluster| ClusterReference { bsp: 0, cluster };
        let mut table = InstanceTable::from_rows(vec![instance(0), instance(0), instance(0)]);
        assert_eq!(table.clusters_of(1), None);
        table.set_clusters(2, vec![cluster(4)]);
        table.set_clusters(1, vec![cluster(4), cluster(5)]);
        assert_eq!(table.placed_in(cluster(4)), [1, 2]);
        table.set_clusters(1, vec![cluster(5)]);
        assert_eq!((table.placed_in(cluster(4)), table.placed_in(cluster(5))), (&[2][..], &[1][..]));
        table.retire(2);
        assert_eq!((table.placed_in(cluster(4)), table.clusters_of(2)), (&[][..], Some(&[][..])));
    }
}
