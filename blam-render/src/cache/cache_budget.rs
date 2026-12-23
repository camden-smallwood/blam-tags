//! The memory budget: unreferenced textures and meshes are evicted least
//! recently used first.
//!
//! "Unreferenced" means not used in the present app frame and not pinned.
//! An app frame is one pass of the host over all of its views, so what two
//! visible views need never evicts each other: an app frame that needs more
//! than the budget keeps all it uses and goes over, and every picture is
//! whole; what the views stop using goes first. The budget covers textures,
//! meshes and what the views draw into together. The targets are not kept
//! here and never evicted by it: they take their part first, the caches
//! share the rest.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::Ordering;

use crate::cache::MeshCache;
use crate::cache::TextureCache;
use crate::rasterizer::{CreateError, Gpu};
use crate::rasterizer::PipelineCache;
use crate::rasterizer::SamplerCache;
use crate::render::render_mesh::MeshDesc;
use crate::render::views::render_view_frame::OwnerId;

const MIB: u64 = 1 << 20;

/// App frames between two questions to the driver.
const ASK_EVERY: u64 = 120;

/// The budget, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub limit_bytes: u64,
}

impl Budget {
    /// No limit.
    #[cfg(any(test, feature = "test-support"))]
    pub const UNLIMITED: Budget = Budget { limit_bytes: u64::MAX };

    /// What the driver gives this process, as a limit. Caches made with it
    /// ask again every 120 app frames ([`ResourceCaches::begin_app_frame`]):
    /// the answer shrinks while other programs take memory.
    pub fn of(gpu: &Gpu) -> Budget {
        let integrated = gpu.info.device_type == wgpu::DeviceType::IntegratedGpu;
        let budget = Self::from_driver(gpu.driver_memory(), integrated);
        gpu.driver_budget.store(budget.limit_bytes, Ordering::Relaxed);
        budget
    }

    /// 70 % of what the driver gives, at most 4 GiB, at least 512 MiB. The
    /// rest is for the app's own pictures, pipelines and what the driver
    /// keeps; past 4 GiB nothing of a level is left to hold. Without an
    /// answer 2 GiB, on an integrated GPU 1 GiB: its memory is the
    /// machine's.
    fn from_driver(memory: Option<u64>, integrated: bool) -> Budget {
        let limit_bytes = match memory {
            Some(bytes) => (bytes / 10 * 7).clamp(512 * MIB, 4096 * MIB),
            None if integrated => 1024 * MIB,
            None => 2048 * MIB,
        };
        Budget { limit_bytes }
    }
}

impl Default for Budget {
    /// 2 GiB: the default zone set of the largest level measured draws
    /// 1.9 GiB of bitmaps (Halo 4's `m60_rescue`, zone set `peak`).
    fn default() -> Self {
        Budget { limit_bytes: 2048 * MIB }
    }
}

/// What a cache did, counted since it was made.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
}

/// Who uses a cached entry: the tabs that drew with it, and whether
/// anything used it with no tab (a harness, a shot, a built-in stage), which
/// keeps it for good. Closing a tab releases its id; an entry no tab uses
/// any more and nothing else kept goes with the last ([`Owners::release`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Owners {
    tabs: Vec<OwnerId>,
    kept: bool,
}

impl Owners {
    /// Note a use by `owner` (`None`: used with no tab, kept).
    pub fn note(&mut self, owner: Option<OwnerId>) {
        match owner {
            Some(owner) if !self.tabs.contains(&owner) => self.tabs.push(owner),
            Some(_) => {}
            None => self.kept = true,
        }
    }

    /// Forget `owner`; whether that was the last use, so the entry goes:
    /// `owner` used it, no other tab does, and nothing kept it.
    pub fn release(&mut self, owner: OwnerId) -> bool {
        let before = self.tabs.len();
        self.tabs.retain(|tab| *tab != owner);
        self.tabs.len() != before && self.tabs.is_empty() && !self.kept
    }

    /// Note every use `other` noted.
    pub fn merge(&mut self, other: &Owners) {
        for &owner in &other.tabs {
            self.note(Some(owner));
        }
        self.kept |= other.kept;
    }

    /// Whether `owner` uses it.
    pub fn has(&self, owner: OwnerId) -> bool {
        self.tabs.contains(&owner)
    }
}

struct LruEntry<V> {
    value: V,
    bytes: u64,
    last_used: u64,
    /// Which insert made it: of two unused since the same frame, the older
    /// one goes first.
    made: u64,
    pinned: u32,
    owners: Owners,
}

/// Values by key with their sizes and the frame each was last used in.
pub struct LruStore<K, V> {
    entries: HashMap<K, LruEntry<V>>,
    bytes: u64,
    frame: u64,
    pub stats: CacheStats,
    /// The tab drawing now ([`Self::set_owner`]): what it gets or inserts
    /// is noted as its.
    owner: Option<OwnerId>,
}

impl<K, V> Default for LruStore<K, V> {
    fn default() -> Self {
        Self { entries: HashMap::new(), bytes: 0, frame: 1, stats: CacheStats::default(), owner: None }
    }
}

impl<K: Eq + Hash + Clone, V> LruStore<K, V> {
    /// Start a frame: what was used before it is unreferenced until used
    /// again.
    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }

    /// Note what is got or inserted from now on as `owner`'s (`None`: as
    /// no tab's, kept).
    pub fn set_owner(&mut self, owner: Option<OwnerId>) {
        self.owner = owner;
    }

    /// `key`'s value, marked used this frame; counts a hit or a miss.
    pub fn get(&mut self, key: &K) -> Option<&V> {
        self.lookup(key, true)
    }

    /// Speculative references still establish ownership, but must not
    /// refresh visible recency or protect an entry against pressure.
    pub(super) fn lookup(&mut self, key: &K, required: bool) -> Option<&V> {
        let frame = self.frame;
        match self.entries.get_mut(key) {
            Some(entry) => {
                self.stats.hits += 1;
                if required {
                    entry.last_used = frame;
                }
                entry.owners.note(self.owner);
                Some(&entry.value)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    pub fn contains(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    /// Keep `value` under `key`, `bytes` large, used this frame.
    pub fn insert(&mut self, key: K, value: V, bytes: u64) -> &V {
        let mut owners = Owners::default();
        owners.note(self.owner);
        self.insert_owned(key, value, bytes, owners)
    }

    /// [`Self::insert`] as `owners`' rather than the owner set now (a
    /// decode several tabs asked for, uploaded while another draws).
    pub fn insert_owned(&mut self, key: K, value: V, bytes: u64, owners: Owners) -> &V {
        self.admit(key, value, bytes, owners, true)
    }

    pub(super) fn admit(&mut self, key: K, value: V, bytes: u64, mut owners: Owners, required: bool) -> &V {
        // Frame zero precedes every real frame. Warm-only entries leave
        // first, oldest insertion first, until a view actually uses them.
        let mut last_used = if required { self.frame } else { 0 };
        if let Some(old) = self.entries.remove(&key) {
            last_used = last_used.max(old.last_used);
            self.bytes -= old.bytes;
            owners.merge(&old.owners);
        }
        self.bytes += bytes;
        self.stats.inserts += 1;
        let made = self.stats.inserts;
        &self.entries.entry(key).or_insert(LruEntry { value, bytes, last_used, made, pinned: 0, owners }).value
    }

    /// Forget `owner` (its tab closed), evicting what no other tab uses and
    /// nothing kept, pinned or not; how many went.
    pub fn release(&mut self, owner: OwnerId) -> u64 {
        let gone: Vec<K> = self
            .entries
            .iter_mut()
            .filter_map(|(key, entry)| entry.owners.release(owner).then(|| key.clone()))
            .collect();
        for key in &gone {
            self.evict(key);
        }
        gone.len() as u64
    }

    /// Entries `owner` uses.
    #[cfg(any(test, feature = "test-support"))]
    pub fn owned_by(&self, owner: OwnerId) -> usize {
        self.entries.values().filter(|entry| entry.owners.has(owner)).count()
    }

    /// Keep `key` however long it goes unused, until unpinned.
    #[cfg(any(test, feature = "test-support"))]
    pub fn pin(&mut self, key: &K) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.pinned += 1;
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn unpin(&mut self, key: &K) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.pinned = entry.pinned.saturating_sub(1);
        }
    }

    /// Bytes held.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// A diagnostic walk, matching the selection in `free_down_to`. Do not
    /// touch the LRU while measuring it.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn reclaimable_bytes(&self) -> u64 {
        self.entries.values().filter(|e| e.pinned == 0 && e.last_used < self.frame).map(|e| e.bytes).sum()
    }

    /// Read-only inventory: key, value, insertion order, and eviction eligibility.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn inventory(&self) -> impl Iterator<Item = (&K, &V, u64, bool)> {
        self.entries.iter().map(|(key, entry)| (key, &entry.value, entry.made, entry.pinned == 0 && entry.last_used < self.frame))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drop `key`, counting an eviction.
    pub fn evict(&mut self, key: &K) -> bool {
        self.remove(key).is_some()
    }

    fn remove(&mut self, key: &K) -> Option<LruEntry<V>> {
        let entry = self.entries.remove(key)?;
        self.bytes -= entry.bytes;
        self.stats.evictions += 1;
        self.stats.evicted_bytes += entry.bytes;
        Some(entry)
    }

    /// Evict least recently used unreferenced entries until at most `bytes`
    /// are held or none is left to evict.
    pub fn free_down_to(&mut self, bytes: u64) -> Released {
        self.free_observing(bytes, |_, _| Some(0), |_, _, _| {})
    }

    pub(super) fn free_observing(
        &mut self, bytes: u64, preference: impl Fn(&K, bool) -> Option<u32>, mut observe: impl FnMut(K, &V, u64),
    ) -> Released {
        let mut released = Released::default();
        if self.bytes <= bytes {
            return released;
        }
        let mut evictable: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.pinned == 0 && entry.last_used < self.frame)
            .filter_map(|(key, entry)| {
                // Predictions break ties only between never-drawn images.
                let rank = preference(key, entry.last_used == 0)?;
                Some(((entry.last_used, rank, entry.made), key.clone()))
            })
            .collect();
        evictable.sort_unstable_by_key(|(age, _)| *age);
        for (_, key) in evictable {
            if self.bytes <= bytes {
                break;
            }
            let Some(entry) = self.remove(&key) else { continue };
            observe(key, &entry.value, entry.bytes);
            released += Released { entries: 1, bytes: entry.bytes };
        }
        released
    }

    /// [`Self::free_down_to`]; how many entries went.
    #[cfg(any(test, feature = "test-support"))]
    pub fn trim(&mut self, limit: u64) -> u64 {
        u64::from(self.free_down_to(limit).entries)
    }
}

/// What went out of a cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Released {
    pub entries: u32,
    pub bytes: u64,
}

impl std::ops::AddAssign for Released {
    fn add_assign(&mut self, other: Self) {
        self.entries += other.entries;
        self.bytes += other.bytes;
    }
}

/// Bytes on the GPU, by what they are for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeldBytes {
    pub textures: u64,
    pub meshes: u64,
    /// What the views draw into.
    pub targets: u64,
    /// What the views write each app frame: rows, blocks, instance lists.
    pub buffers: u64,
}

impl HeldBytes {
    /// Everything the budget counts.
    pub fn total(self) -> u64 {
        self.textures + self.meshes + self.targets + self.buffers
    }
}

/// How far each of two caches goes down so that both together hold `room`:
/// each gives in proportion to what it holds.
fn shares(textures: u64, meshes: u64, room: u64) -> (u64, u64) {
    let held = u128::from(textures) + u128::from(meshes);
    if held <= u128::from(room) {
        return (textures, meshes);
    }
    let textures_to = (u128::from(room) * u128::from(textures) / held) as u64;
    (textures_to, room - textures_to)
}

/// A cache that gives bytes back, its longest unused entries first and none
/// that the present app frame used.
trait Gives {
    fn holds(&self) -> u64;
    fn give_down_to(&mut self, bytes: u64) -> Released;

    fn give_warm_down_to(&mut self, _bytes: u64) -> Released {
        Released::default()
    }
}

impl Gives for TextureCache {
    fn holds(&self) -> u64 {
        self.held_bytes()
    }

    fn give_down_to(&mut self, bytes: u64) -> Released {
        self.free_down_to(bytes)
    }

    fn give_warm_down_to(&mut self, bytes: u64) -> Released {
        self.free_unranked_down_to(bytes)
    }
}

impl Gives for MeshCache {
    fn holds(&self) -> u64 {
        self.held_bytes()
    }

    fn give_down_to(&mut self, bytes: u64) -> Released {
        self.free_down_to(bytes)
    }

    fn give_warm_down_to(&mut self, bytes: u64) -> Released {
        self.free_warm_down_to(bytes)
    }
}

/// Bring `textures` and `meshes` down to `room` bytes together, where what
/// is in use leaves that.
fn give_together(textures: &mut impl Gives, meshes: &mut impl Gives, room: u64) -> Released {
    let (texture_bytes, mesh_bytes) = (textures.holds(), meshes.holds());
    let excess = texture_bytes.saturating_add(mesh_bytes).saturating_sub(room);
    if excess == 0 {
        return Released::default();
    }
    // An unranked speculative picture can be refilled on a worker. Uploading
    // an evicted vertex page again runs on the drawing thread.
    let mut released = textures.give_warm_down_to(texture_bytes.saturating_sub(excess));
    let left = excess.saturating_sub(released.bytes);
    if left == 0 {
        return released;
    }
    released += meshes.give_warm_down_to(mesh_bytes.saturating_sub(left));
    let (textures_to, meshes_to) = shares(textures.holds(), meshes.holds(), room);
    released += textures.give_down_to(textures_to);
    released += meshes.give_down_to(meshes_to);
    // Either can be in use to more than its share: the other gives the rest.
    released += textures.give_down_to(room.saturating_sub(meshes.holds()));
    released += meshes.give_down_to(room.saturating_sub(textures.holds()));
    released
}

/// Every cache a frame draws from, shared by all views of a device.
///
/// The host calls [`Self::begin_app_frame`] once before its first view,
/// [`Self::set_owner`] around each view, and [`Self::trim`] once after the
/// last.
pub struct ResourceCaches {
    pub textures: TextureCache,
    pub meshes: MeshCache,
    pub pipelines: PipelineCache,
    pub samplers: SamplerCache,
    pub budget: Budget,
    gpu: Gpu,
    /// The driver's own answer, where `budget` is one: then it is asked
    /// again. A limit of the caller's choice stays.
    driver: Option<Budget>,
    /// The app frame of the last question.
    asked: Option<u64>,
    app_frame: Option<u64>,
    /// Of the views' targets and buffers, which the host keeps
    /// ([`Self::note_frame_bytes`]).
    targets: u64,
    buffers: u64,
}

impl ResourceCaches {
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn fix_budget(&mut self, bytes: u64) {
        self.driver = None;
        self.budget.limit_bytes = bytes;
        self.refresh_texture_room();
    }

    fn refresh_texture_room(&mut self) {
        let other = self.targets.saturating_add(self.buffers).saturating_add(self.meshes.held_bytes());
        self.textures.set_room(self.budget.limit_bytes.saturating_sub(other));
    }

    /// Speculation can use unclaimed room without evicting another backing.
    pub(crate) fn warm_mesh(&mut self, mesh: &MeshDesc, vertex_only: bool) -> Result<(), CreateError> {
        let other = self.targets.saturating_add(self.buffers).saturating_add(self.textures.held_bytes());
        let room = self.budget.limit_bytes.saturating_sub(other);
        self.meshes.warm(&self.gpu, mesh, vertex_only, room)
    }

    /// Empty caches on `gpu` under `budget`: [`Budget::of`] for one that
    /// follows the driver, any other for one that stays.
    pub fn new(gpu: &Gpu, budget: Budget) -> Self {
        Self::with_texture_workers(gpu, budget, PipelineCache::threads())
    }

    /// The decoder count is independent of the pipeline worker count.
    pub(crate) fn with_texture_workers(gpu: &Gpu, budget: Budget, threads: usize) -> Self {
        Self {
            textures: TextureCache::new(gpu, threads),
            meshes: MeshCache::default(),
            pipelines: PipelineCache::new(gpu, PipelineCache::threads()),
            samplers: SamplerCache::default(),
            budget,
            gpu: gpu.clone(),
            driver: (gpu.driver_budget.load(Ordering::Relaxed) == budget.limit_bytes).then_some(budget),
            asked: None,
            app_frame: None,
            targets: 0,
            buffers: 0,
        }
    }

    /// Start an app frame: everything becomes unreferenced until a view
    /// uses it. Once, before the first view.
    pub fn begin_app_frame(&mut self, app_frame: u64) {
        if self.app_frame.replace(app_frame) == Some(app_frame) {
            return;
        }
        self.textures.begin_frame(app_frame);
        self.meshes.begin_frame(app_frame);
        self.pipelines.begin_frame();
        let asked = *self.asked.get_or_insert(app_frame);
        if self.driver == Some(self.budget) && app_frame.saturating_sub(asked) >= ASK_EVERY {
            self.asked = Some(app_frame);
            self.budget = Budget::of(&self.gpu);
            self.driver = Some(self.budget);
        }
        self.refresh_texture_room();
    }

    /// What the views' targets and the buffers they write hold now. They
    /// count against the budget, and [`Self::held`] names them.
    pub fn note_frame_bytes(&mut self, targets: u64, buffers: u64) {
        if targets.saturating_add(buffers) < self.targets.saturating_add(self.buffers) {
            self.pipelines.retry_without_memory();
        }
        self.targets = targets;
        self.buffers = buffers;
        self.refresh_texture_room();
    }

    /// Bring textures and meshes down to what the budget leaves them, the
    /// longest unused first. Once an app frame, after the last view; nothing
    /// a view used in it goes. If a pipeline found no memory, half of the rest
    /// goes too.
    pub fn trim(&mut self) {
        let room = self.budget.limit_bytes.saturating_sub(self.targets.saturating_add(self.buffers));
        let trimmed = give_together(&mut self.textures, &mut self.meshes, room);
        if self.pipelines.lacked_memory() && !self.free_for_retry() && trimmed.bytes > 0 {
            self.pipelines.retry_without_memory();
        }
    }

    /// Out of memory: free down to half of what is held. True if anything
    /// went, and a second try is worth it. What the present app frame used
    /// stays, so the views already drawn in it keep their pictures.
    /// Pipelines that found no memory are then built again when a view asks.
    ///
    /// The frame targets are the host's: it lets those of other sizes than
    /// its views' go first.
    pub fn free_for_retry(&mut self) -> bool {
        let half = self.textures.held_bytes().saturating_add(self.meshes.held_bytes()) / 2;
        let freed = give_together(&mut self.textures, &mut self.meshes, half).bytes > 0;
        if freed {
            self.pipelines.retry_without_memory();
        }
        freed
    }

    /// Note what every cache hands out from now on as `owner`'s, a tab
    /// (`None`: no tab's, kept for good): the host sets it around each
    /// view.
    pub fn set_owner(&mut self, owner: Option<OwnerId>) {
        self.textures.set_owner(owner);
        self.meshes.set_owner(owner);
        self.pipelines.set_owner(owner);
    }

    /// Let go of what only `owner` (a closed tab) used: its textures (and
    /// their decodes still queued), meshes and pipelines (those still
    /// queued are never built). What another tab uses stays.
    pub fn release(&mut self, owner: OwnerId) -> Released {
        let mut released = self.textures.release(owner);
        released += self.meshes.release(owner);
        released.entries += self.pipelines.release(owner) as u32;
        if released.bytes > 0 {
            self.pipelines.retry_without_memory();
        }
        released
    }

    /// What is on the GPU now.
    pub fn held(&self) -> HeldBytes {
        HeldBytes { textures: self.textures.held_bytes(), meshes: self.meshes.held_bytes(), targets: self.targets, buffers: self.buffers }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_only_entries_leave_before_visible_history_and_cannot_displace_another_pane() {
        let mut store = LruStore::default();
        store.insert(1, (), 64);
        store.begin_frame();
        store.admit(2, (), 64, Owners::default(), false);
        store.admit(3, (), 64, Owners::default(), false);
        assert!(store.get(&3).is_some());
        assert!(store.lookup(&3, false).is_some());
        assert!(store.lookup(&2, false).is_some());
        assert_eq!(store.trim(128), 1);
        assert!(!store.contains(&2));
        assert!(store.contains(&1));
        assert_eq!(store.trim(0), 1);
        assert!(store.contains(&3));
    }

    #[test]
    fn lru_evicts_the_oldest_unreferenced_first() {
        let mut store: LruStore<&str, u32> = LruStore::default();
        store.insert("a", 1, 100);
        store.begin_frame();
        store.insert("b", 2, 100);
        store.begin_frame();
        store.insert("c", 3, 100);
        assert_eq!(store.get(&"a"), Some(&1), "a is used again in frame 3");
        assert_eq!(store.get(&"z"), None);
        assert_eq!((store.stats.hits, store.stats.misses), (1, 1));
        store.begin_frame();
        // Frame 4: a was used in 3, b in 2, c in 3. Over a 150-byte limit b
        // goes first, then the older of a and c.
        assert_eq!(store.trim(250), 1);
        assert!(!store.contains(&"b") && store.contains(&"a") && store.contains(&"c"));
        assert_eq!(store.trim(150), 1);
        assert_eq!(store.len(), 1);
        assert_eq!(store.stats.evictions, 2);
        assert_eq!(store.stats.evicted_bytes, 200);
    }

    #[test]
    fn what_this_frame_uses_or_pins_stays_over_budget() {
        let mut store: LruStore<u32, ()> = LruStore::default();
        for key in 0..4 {
            store.insert(key, (), 100);
        }
        // All used this frame: nothing can go, however small the limit.
        assert_eq!(store.trim(0), 0);
        assert_eq!(store.bytes(), 400);
        store.begin_frame();
        store.pin(&2);
        let _ = store.get(&3);
        assert_eq!(store.reclaimable_bytes(), 200);
        assert_eq!(store.trim(0), 2, "0 and 1 go; 2 is pinned, 3 used this frame");
        assert_eq!(store.reclaimable_bytes(), 0);
        assert!(store.contains(&2) && store.contains(&3));
        store.begin_frame();
        store.unpin(&2);
        assert_eq!(store.trim(0), 2);
        assert!(store.is_empty() && store.bytes() == 0);
        // A replaced value's bytes are not counted twice.
        store.insert(9, (), 10);
        store.insert(9, (), 30);
        assert_eq!(store.bytes(), 30);
    }

    /// Two caches share a limit by what each holds, and never go below it
    /// together; held within it, neither gives.
    #[test]
    fn two_caches_give_in_proportion_to_what_they_hold() {
        assert_eq!(shares(300, 100, 200), (150, 50));
        assert_eq!(shares(300, 100, 400), (300, 100));
        assert_eq!(shares(300, 100, 0), (0, 0));
        assert_eq!(shares(0, 100, 30), (0, 30));
        let (textures, meshes) = shares(u64::MAX / 2, u64::MAX / 3, u64::MAX / 4);
        assert_eq!(textures + meshes, u64::MAX / 4, "no overflow, no byte lost");
    }

    /// Of entries unused since the same frame the older one goes first, in
    /// every run: the order never comes from the map.
    #[test]
    fn entries_of_one_age_go_in_the_order_they_came() {
        let mut store: LruStore<u32, ()> = LruStore::default();
        for key in 0..64 {
            store.insert(key, (), 10);
        }
        store.begin_frame();
        assert_eq!(store.free_down_to(320), Released { entries: 32, bytes: 320 });
        assert!((0..32).all(|key| !store.contains(&key)) && (32..64).all(|key| store.contains(&key)));
        assert_eq!(store.free_down_to(320), Released::default(), "within the limit nothing goes");
    }

    impl Gives for LruStore<u32, ()> {
        fn holds(&self) -> u64 {
            self.bytes()
        }

        fn give_down_to(&mut self, bytes: u64) -> Released {
            self.free_down_to(bytes)
        }

        fn give_warm_down_to(&mut self, bytes: u64) -> Released {
            self.free_observing(bytes, |_, warm| warm.then_some(0), |_, _, _| {})
        }
    }

    #[test]
    fn unranked_warm_images_go_before_synchronous_mesh_refills() {
        let (mut textures, mut meshes) = (LruStore::default(), LruStore::default());
        textures.admit(1, (), 64, Owners::default(), false);
        textures.insert(2, (), 64);
        meshes.admit(3, (), 512, Owners::default(), false);
        assert_eq!(give_together(&mut textures, &mut meshes, 600), Released { entries: 1, bytes: 64 });
        assert!(textures.contains(&2) && meshes.contains(&3));
        assert!(!textures.contains(&1));
    }

    #[test]
    fn warm_geometry_can_cover_pressure_without_evicting_live_history() {
        let (mut textures, mut meshes) = (LruStore::default(), LruStore::default());
        textures.insert(1, (), 100);
        meshes.insert(1, (), 100);
        textures.begin_frame();
        meshes.begin_frame();
        meshes.admit(2, (), 100, Owners::default(), false);

        assert_eq!(give_together(&mut textures, &mut meshes, 200), Released { entries: 1, bytes: 100 });
        assert!(textures.contains(&1) && meshes.contains(&1));
        assert!(!meshes.contains(&2));
    }

    /// Textures and meshes go down to one limit together. Where one of them
    /// is in use to more than its share, the other gives more; where both
    /// are, the limit is exceeded and nothing in use goes.
    #[test]
    fn one_limit_covers_textures_and_meshes() {
        let filled = || {
            let mut store: LruStore<u32, ()> = LruStore::default();
            for key in 0..4 {
                store.insert(key, (), 100);
            }
            store.begin_frame();
            store
        };
        let (mut textures, mut meshes) = (filled(), filled());
        assert_eq!(give_together(&mut textures, &mut meshes, u64::MAX), Released::default());
        assert_eq!(give_together(&mut textures, &mut meshes, 400), Released { entries: 4, bytes: 400 });
        assert_eq!((textures.len(), meshes.len()), (2, 2));

        let (mut textures, mut meshes) = (filled(), filled());
        for key in 0..4 {
            assert!(textures.get(&key).is_some());
        }
        assert_eq!(give_together(&mut textures, &mut meshes, 500), Released { entries: 3, bytes: 300 }, "the meshes give for both");
        assert_eq!((textures.len(), meshes.len()), (4, 1));
        for key in 0..4 {
            let _ = meshes.get(&key);
        }
        assert_eq!(give_together(&mut textures, &mut meshes, 0), Released::default(), "all in use: over the limit, and whole");
    }

    /// Two views of one app frame over a limit neither fits under: what each
    /// uses stays, frame after frame, and only what both stopped using goes.
    #[test]
    fn two_views_over_the_limit_do_not_evict_each_other() {
        let mut store: LruStore<u32, ()> = LruStore::default();
        for frame in 0..3 {
            store.begin_frame();
            for view in 0..2 {
                store.set_owner(Some(OwnerId(view)));
                for key in 0..4 {
                    let key = view as u32 * 4 + key;
                    if store.get(&key).is_none() {
                        assert_eq!(frame, 0, "made once");
                        store.insert(key, (), 100);
                    }
                }
            }
            assert_eq!(store.free_down_to(100), Released::default());
        }
        store.begin_frame();
        assert!(store.get(&0).is_some());
        assert_eq!(store.free_down_to(100), Released { entries: 7, bytes: 700 });
        assert!(store.contains(&0));
    }

    /// 70 % of the driver's answer within its ends; without one by the kind
    /// of the GPU.
    #[test]
    fn the_budget_is_part_of_what_the_driver_gives() {
        let limit = |memory, integrated| Budget::from_driver(memory, integrated).limit_bytes / MIB;
        assert_eq!(limit(Some(4000 * MIB), false), 2800);
        assert_eq!(limit(Some(4000 * MIB), true), 2800, "an answer counts, whatever the GPU");
        assert_eq!(limit(Some(24 << 30), false), 4096);
        assert_eq!(limit(Some(256 * MIB), false), 512);
        assert_eq!((limit(None, false), limit(None, true)), (2048, 1024));
    }

    /// Caches under the driver's budget ask again after 120 app frames; a
    /// limit of the caller's own stays. What the host says of its targets
    /// and buffers counts as held.
    #[test]
    fn only_a_budget_of_the_driver_is_asked_again() {
        let Some(gpu) = crate::harness::device::own_gpu_for("only_a_budget_of_the_driver_is_asked_again") else { return };
        let given = Budget::of(&gpu);
        let mut following = ResourceCaches::new(&gpu, given);
        let fixed_limit = Budget { limit_bytes: 77 * MIB };
        let mut fixed = ResourceCaches::new(&gpu, fixed_limit);
        assert_eq!((following.driver, fixed.driver), (Some(given), None));
        for caches in [&mut following, &mut fixed] {
            for app_frame in [10, 129, 130, 131] {
                caches.begin_app_frame(app_frame);
                let asked = if caches.driver.is_some() && app_frame >= 130 { 130 } else { 10 };
                assert_eq!(caches.asked, Some(asked), "app frame {app_frame}");
            }
        }
        assert_eq!(fixed.budget, fixed_limit);

        fixed.note_frame_bytes(5, 7);
        let held = fixed.held();
        assert_eq!((held.targets, held.buffers), (5, 7));
        assert_eq!(held.total(), held.textures + held.meshes + 12);
    }

    /// Closing a tab evicts what only it used: an entry two tabs used stays
    /// for the other (the control), and one used with no tab (a harness,
    /// the built-in stages) is kept for good.
    #[test]
    fn releasing_a_tab_evicts_only_what_no_one_else_uses() {
        let mut store: LruStore<&str, ()> = LruStore::default();
        store.insert("kept", (), 10);
        let (one, two) = (OwnerId(1), OwnerId(2));
        store.set_owner(Some(one));
        store.insert("one's", (), 10);
        store.insert("shared", (), 10);
        assert!(store.get(&"kept").is_some());
        store.set_owner(Some(two));
        assert!(store.get(&"shared").is_some());
        store.insert("two's", (), 10);
        store.set_owner(None);
        assert_eq!((store.owned_by(one), store.owned_by(two)), (3, 2));
        assert_eq!(store.release(one), 1, "only tab 1's own entry goes");
        assert!(!store.contains(&"one's"));
        assert!(store.contains(&"shared") && store.contains(&"two's") && store.contains(&"kept"));
        assert_eq!(store.bytes(), 30);
        assert_eq!(store.release(one), 0, "releasing again finds nothing");
        assert_eq!(store.release(two), 2, "the last tab takes the shared entry with it");
        assert!(store.contains(&"kept"), "used with no tab: kept");
        assert_eq!((store.len(), store.bytes()), (1, 10));
    }
}
