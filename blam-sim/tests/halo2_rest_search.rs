//! G-H2d's rest search gate (`object_rest_pose_halo2::halo2_rest_search`,
//! MCC Sapien's `animation_search_path_iterator`) on the kit's graphs:
//!
//! - an unarmed elite or grunt at rest holds `combat:unarmed:any:idle`
//!   (both kit graphs have it; an earlier reading that they lacked it was
//!   never run and was wrong);
//! - the control: the elite armed with a rifle (`combat:rifle:any`) and the
//!   grunt with a fuel rod (`missile`) find one.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_rest_pose_halo2::{halo2_graph_entries, halo2_rest_search};
use blam_sim::tag_files::{BackendTags, TagProvider};
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

#[test]
fn unarmed_elites_and_grunts_hold_the_unarmed_idle() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    for (graph, armed) in [("objects\\characters\\elite\\elite", "rifle"), ("objects\\characters\\grunt\\grunt", "missile")] {
        let file = kit.read_tag("model_animation_graph", graph).unwrap_or_else(|e| panic!("{graph}: {e}"));
        let entries = halo2_graph_entries(file.root());
        let unarmed = halo2_rest_search(&entries, "combat", "unarmed", "any", "idle");
        let with_weapon = halo2_rest_search(&entries, "combat", armed, "any", "idle");
        eprintln!("{graph}: {} entries; unarmed idle {unarmed:?}; {armed} idle {with_weapon:?}", entries.len());
        assert!(entries.len() > 10, "{graph}: the graph's modes were read");
        assert_eq!(unarmed, Some(("combat".to_owned(), "unarmed".to_owned(), "any".to_owned())), "{graph}: an unarmed unit holds combat:unarmed:any:idle");
        assert!(with_weapon.is_some(), "{graph}: the {armed} control finds no idle");
    }
}
