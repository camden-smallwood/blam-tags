//! Halo 4 `structure_meta` and prefab BSP merges: an extension point only,
//! read in Phase 5. No Ares counterpart. Owned by package E-A.

use crate::scenario::scenario::ScenarioModel;
use crate::tag_files::TagProvider;

/// Merge a Halo 4 scenario's `structure_meta` and prefab BSPs into `m`. Not
/// read yet (Phase 5): the scenario loads without them.
pub fn structure_meta_merge_halo4(p: &mut dyn TagProvider, m: &mut ScenarioModel) {
    let _ = (p, m);
    unimplemented!("Halo 4 structure_meta is read in Phase 5")
}
