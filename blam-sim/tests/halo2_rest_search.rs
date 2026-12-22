//! The search for an action in Halo 2's animation graphs
//! (`AnimationGraphChain::find_action`, MCC Sapien's
//! `animation_search_path_iterator` `0x7CB820`), on the kit:
//!
//! - an unarmed elite or grunt finds `combat:unarmed:any:idle`;
//! - so does a weapon type its graph does not know;
//! - the elite armed with a rifle and the grunt with a fuel rod (`missile`)
//!   find an idle too, and an action nobody has is not found.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::animations::model_animations::{AnimationGraphChain, ClipRef};
use blam_sim::tag_files::TagKit;
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};

/// The clip that stands under these very names in the object's own graph.
fn stored(chain: &AnimationGraphChain, [mode, class, kind, action]: [&str; 4]) -> Option<ClipRef> {
    let mode = chain.graphs[0].modes.iter().find(|entry| entry.label == mode)?;
    let class = mode.weapon_classes.iter().find(|entry| entry.label == class)?;
    let kind = class.weapon_types.iter().find(|entry| entry.label == kind)?;
    let action = kind.sets.iter().flat_map(|set| &set.actions).find(|entry| entry.label == action)?;
    Some(ClipRef { graph: 0, clip: u16::try_from(action.animation.index).ok()? })
}

#[test]
fn unarmed_elites_and_grunts_hold_the_unarmed_idle() {
    let Some(root) = kit_tags("BLAM_TEST_H2EK") else { return };
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo2), definitions_root: definitions_root() };
    let tags = TagKit::of_source(&source, &definitions_root()).tags();
    for (graph, armed) in [("objects\\characters\\elite\\elite", "rifle"), ("objects\\characters\\grunt\\grunt", "missile")] {
        let chain = tags.runtime::<AnimationGraphChain>((b"jmad", graph), &()).unwrap_or_else(|error| panic!("{graph}: {error}"));
        let unarmed = stored(&chain, ["combat", "unarmed", "any", "idle"]);
        assert!(unarmed.is_some(), "{graph} has combat:unarmed:any:idle");
        assert_eq!(chain.find_action("combat", "unarmed", "any", "idle"), unarmed, "{graph}");
        assert_eq!(chain.find_action("combat", "unarmed", "no_such_type", "idle"), unarmed, "{graph}: `any` stands in for the type");
        assert!(chain.find_action("combat", armed, "any", "idle").is_some(), "{graph}: the idle with a {armed}");
        assert_eq!(chain.find_action("combat", "unarmed", "any", "no_such_action"), None, "{graph}");
    }
}
