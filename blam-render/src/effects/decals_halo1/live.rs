//! Halo CE's effect decals on the level clock (CE-FX-AUDIT): the decals the
//! effects' `decal` parts make as they run (`decal_new` with `a5` 0,
//! MCC tag_test `0x5209D0`),
//! each aged and faded as `decals_update` (`0x523D10`) does and dropped
//! past its lifetime, drawn as the structure's decal batches are
//! ([`crate::effects::decals_halo1`]: `decal.vsh` + `decal_shader.psh`, by blend function,
//! map and image, in the layer's stage).
//!
//! The decals change every step, so a batch is a storage-fed part (the kit's
//! vertex shader reading the batch's triangles from a storage buffer by vertex
//! index, [`LIVE_DECAL_FEED`]), one per batch key any of the level's effect
//! decal definitions can make.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::vertex_feed::VertexFeed;
use blam_sim::effects::effect_world::DecalRequest;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_runtime_decals_halo1::{CeDecalCache, Halo1DecalInputs, Halo1DecalMesh, MOST_DECALS, halo1_decal_new_from_effect, live_decal_alpha};

/// Floats of one decal vertex record: position (w 1), colour (RGBA), uv.
pub const LIVE_DECAL_FLOATS: usize = 12;

/// The most triangle corners one batch draws a frame: a batch of no cluster
/// (decals in a cluster no probe found), and one of a cluster.
const BATCH_CORNERS: u32 = 3 * 16384;
const CLUSTER_BATCH_CORNERS: u32 = 3 * 4096;

/// A batch: its key, and the cluster it is drawn with (`(bsp, cluster)`;
/// none for the batch that takes decals of clusters no probe found).
pub type LiveDecalCell = (LiveDecalKey, Option<(u8, u16)>);

/// The corners of a batch in front of `decal.vsh`: the records of its triangles,
/// three rows each ([`LIVE_DECAL_FLOATS`]), by vertex index.
pub(super) const LIVE_DECAL_FEED: VertexFeed<'static> = VertexFeed {
    textures: &[],
    functions: "",
    code: "    int record = int(gl_VertexIndex) * 3;\n",
    inputs: &[
        ("POSITION0", "uintBitsToFloat(feed_buffer[record])"),
        ("COLOR0", "uintBitsToFloat(feed_buffer[record + 1])"),
        ("TEXCOORD0", "uintBitsToFloat(feed_buffer[record + 2])"),
    ],
    registers: &[],
    constants: &[],
};

// The three rows that `LIVE_DECAL_FEED` spells out.
const _: () = assert!(LIVE_DECAL_FLOATS == 3 * 4);

/// What a decal batch is keyed by (`rasterizer_decals_batch_add_decal`:
/// blend function, map and image; the layer picks the stage).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LiveDecalKey {
    pub layer: u8,
    pub blend_function: u8,
    pub map: Option<String>,
    pub bitmap_index: usize,
}

impl LiveDecalKey {
    pub fn of(mesh: &Halo1DecalMesh) -> Self {
        Self { layer: mesh.layer, blend_function: mesh.blend_function, map: mesh.map.as_ref().map(|m| m.path.to_ascii_lowercase()), bitmap_index: mesh.bitmap_index }
    }
}

/// Every batch key `inputs`' definitions can make: each definition's layer,
/// blend and map with each image of the map (one without a map).
pub fn live_decal_keys(inputs: &Halo1DecalInputs) -> Vec<LiveDecalKey> {
    let mut keys: Vec<LiveDecalKey> = Vec::new();
    let mut names: Vec<&String> = inputs.definitions.keys().collect();
    names.sort();
    for name in names {
        let d = &inputs.definitions[name];
        if d.water_effect {
            continue;
        }
        let images = d.sheet.sizes.len().max(1);
        for bitmap_index in 0..images {
            let key = LiveDecalKey { layer: d.layer, blend_function: d.blend_function, map: d.map.as_ref().map(|m| m.path.to_ascii_lowercase()), bitmap_index };
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    keys
}

/// The level's effect decals on its clock (module doc).
#[derive(Debug, Default)]
pub struct CeLiveDecals {
    keys: HashMap<LiveDecalCell, usize>,
    state: Mutex<LiveState>,
    /// The level's decal vertex cache and `decals` array, which the sets'
    /// decal makers allocate from as they run.
    cache: Arc<CeDecalCache>,
}

type ClusterOrder = Vec<(usize, std::ops::Range<usize>, Option<ObjectIndex>)>;
#[derive(Debug, Default)]
struct LiveState {
    batches: Vec<Vec<u8>>,
    /// When each was made, and the object of the effect that made it.
    meshes: Vec<(f64, Option<ObjectIndex>, Halo1DecalMesh)>,
    last_time: Option<f64>,
    /// The cluster lists, newest first. Their byte spans address the batches
    /// without regrouping an A/B/A sequence into A/A/B. Each with the object
    /// that made it.
    order: HashMap<ClusterReference, ClusterOrder>,
}

impl CeLiveDecals {
    /// A batch for each key with no cluster, and one for each of `cells`.
    pub fn new(keys: Vec<LiveDecalKey>, cells: Vec<(LiveDecalKey, (u8, u16))>, cache: Arc<CeDecalCache>) -> Self {
        cache.set_cells(cells.iter().map(|(_, cell)| *cell));
        let all: Vec<LiveDecalCell> = keys.into_iter().map(|key| (key, None)).chain(cells.into_iter().map(|(key, cell)| (key, Some(cell)))).collect();
        let count = all.len();
        let keys = all.into_iter().enumerate().map(|(at, key)| (key, at)).collect();
        let batches = vec![Vec::new(); count];
        Self { keys, state: Mutex::new(LiveState { batches, ..LiveState::default() }), cache }
    }

    pub fn keys(&self) -> Vec<(LiveDecalCell, usize)> {
        let mut keys: Vec<(LiveDecalCell, usize)> = self.keys.iter().map(|(key, &at)| (key.clone(), at)).collect();
        keys.sort_by_key(|(_, at)| *at);
        keys
    }

    /// Drain requests once. Expired or evicted geometry never makes another draw.
    pub(super) fn advance_requests(&self, level: &LoadedLevel, inputs: &Halo1DecalInputs, requests: Vec<DecalRequest>, time: f64) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.last_time.is_some_and(|previous| time < previous) {
            self.cache.reset();
            state.meshes.clear();
        }
        state.last_time = Some(time);
        self.cache.step();
        for request in requests {
            let Some(bsp) = request.bsp.or_else(|| level.cluster_at(request.origin).map(|cluster| cluster.bsp)) else { continue };
            let mut cache = self.cache.as_ref();
            let mut seed = request.seed;
            let meshes = halo1_decal_new_from_effect(&level.level, bsp, inputs, &request.decal, request.origin, request.direction, request.scale, &mut seed, &mut cache);
            if let Ok(meshes) = meshes {
                state.meshes.extend(meshes.into_iter().map(|mesh| (request.time, request.owner, mesh)));
            }
        }
        state.meshes.retain(|(born, _, mesh)| {
            let alive = mesh.cache_id.is_none_or(|id| self.cache.alive(id));
            let age = (time - born) as f32;
            if alive && live_decal_alpha((mesh.lifetime, mesh.decay, mesh.intensity), age).is_some() {
                return true;
            }
            if let Some(id) = mesh.cache_id {
                self.cache.free(id);
            }
            false
        });
        let mut records: Vec<Vec<u8>> = vec![Vec::new(); self.keys.len()];
        let mut order: HashMap<_, Vec<_>> = HashMap::new();
        let mut standing = 0;
        state.meshes.sort_by(|(a, _, _), (b, _, _)| a.total_cmp(b));
        for (born, owner, mesh) in state.meshes.iter().rev() {
            if mesh.cache_id.is_none() && standing >= MOST_DECALS {
                continue;
            }
            let Some(alpha) = live_decal_alpha((mesh.lifetime, mesh.decay, mesh.intensity), (time - born) as f32) else { continue };
            let key = LiveDecalKey::of(mesh);
            let cell = (key.clone(), Some((mesh.bsp, mesh.cluster)));
            let Some(&at) = self.keys.get(&cell).or_else(|| self.keys.get(&(key, None))) else {
                continue;
            };
            let out = &mut records[at];
            if out.len() / (LIVE_DECAL_FLOATS * 4) + mesh.indices.len() > self.capacity(at) as usize {
                continue;
            }
            let [_, r, g, b] = mesh.color;
            let color = [r, g, b, alpha].map(|byte| f32::from(byte) / 255.0);
            let start = out.len();
            for triangle in mesh.indices.as_chunks::<3>().0 {
                if triangle.iter().any(|&index| index as usize >= mesh.vertices.len()) {
                    continue;
                }
                for &index in triangle {
                    let v = &mesh.vertices[index as usize];
                    let place = [v.position[0], v.position[1], v.position[2], 1.0];
                    let uv = [v.texcoord[0], v.texcoord[1], 0.0, 0.0];
                    out.extend([place, color, uv].into_iter().flatten().flat_map(f32::to_le_bytes));
                }
            }
            standing += 1;
            let cluster = ClusterReference { bsp: mesh.bsp, cluster: mesh.cluster };
            if start != out.len() {
                order.entry(cluster).or_default().push((at, start..out.len(), *owner));
            }
        }
        state.batches = records;
        state.order = order;
    }

    /// The decals of `cluster`, without those made by an object that `shows`
    /// leaves out.
    pub(super) fn in_cluster(&self, cluster: ClusterReference, shows: impl Fn(ObjectIndex) -> bool, mut append: impl FnMut(usize, &[u8])) {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(order) = state.order.get(&cluster) {
            self.cache.touch(Some((cluster.bsp, cluster.cluster)));
            self.cache.touch(None);
            for (key, range, owner) in order {
                if owner.is_none_or(&shows) {
                    append(*key, &state.batches[*key][range.clone()]);
                }
            }
        }
    }

    /// How many corners batch `at` draws at most.
    pub(super) fn capacity(&self, at: usize) -> u32 {
        let clustered = self.keys.iter().any(|((_, cell), &slot)| slot == at && cell.is_some());
        if clustered { CLUSTER_BATCH_CORNERS } else { BATCH_CORNERS }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revisiting_a_material_does_not_reorder_a_cluster_list() {
        let cell = |cluster| ClusterReference { bsp: 0, cluster };
        let state = LiveState {
            batches: vec![vec![3, 1], vec![2, 0]],
            order: HashMap::from([(cell(0), vec![(0, 0..1, None), (1, 0..1, None), (0, 1..2, None)]), (cell(1), vec![(1, 1..2, None)])]),
            ..LiveState::default()
        };
        let live = CeLiveDecals { state: Mutex::new(state), ..CeLiveDecals::default() };
        let mut shown = Vec::new();
        live.in_cluster(cell(0), |_| true, |key, bytes| shown.push((key, bytes[0])));
        assert_eq!(shown, [(0, 3), (1, 2), (0, 1)]);
    }

    /// A decal made by an object of a type the view hides is left out with it;
    /// one of no object, or of a shown one, stays.
    #[test]
    fn a_hidden_objects_decals_go_with_it() {
        let cell = ClusterReference { bsp: 0, cluster: 0 };
        let state = LiveState {
            batches: vec![vec![3, 1, 2]],
            order: HashMap::from([(cell, vec![(0, 0..1, Some(ObjectIndex(4))), (0, 1..2, None), (0, 2..3, Some(ObjectIndex(5)))])]),
            ..LiveState::default()
        };
        let live = CeLiveDecals { state: Mutex::new(state), ..CeLiveDecals::default() };
        let mut shown = Vec::new();
        live.in_cluster(cell, |object| object != ObjectIndex(4), |_, bytes| shown.push(bytes[0]));
        assert_eq!(shown, [1, 2]);
    }
}
