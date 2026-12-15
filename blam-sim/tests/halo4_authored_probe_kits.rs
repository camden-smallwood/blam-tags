//! F18's authored-probe gate (`render_objects_static_lighting_halo4`), on the
//! Halo 4 kit: `z11_valhalla.authored_light_probe` stores zeros in its root's
//! runtime fields (both scales, `raw sh data`) and its light in `Lights[0]`
//! (1.5 and 1); the game's postprocess (H4 MCC Sapien `0x140C0B400`) fills
//! the root from the element, so the probe reads those scales and a lit SH.
//! The control: the root as stored is all zero, the value every biped and
//! vehicle took before (`a = 0`, black).
//!
//! Kit from `BLAM_TEST_H4EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::render::render_objects_static_lighting_halo4::halo4_authored_probe_read;
use blam_sim::tag_files::{BackendTags, TagProvider};
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

#[test]
fn valhalla_authored_probe_reads_postprocessed() {
    let Some(tags) = kit_tags("BLAM_TEST_H4EK") else { return };
    let mut kit = BackendTags::kit_folder(GameId::Halo4, tags, definitions_root());
    let tag = kit.read_tag("authored_light_probe", "levels\\multi\\z11_valhalla\\z11_valhalla").expect("z11_valhalla's authored light probe");
    let root = tag.root();
    let stored = (root.read_real("Authored Light Probe Intensity Scale"), root.read_real("Generated Air Probe Intensity Scale"));
    assert_eq!(stored, (Some(0.0), Some(0.0)), "the control: the root's runtime fields are stored as zeros");
    let probe = halo4_authored_probe_read(root);
    eprintln!("z11_valhalla authored probe: scales {} / {}, sh {:?}", probe.authored_scale, probe.generated_scale, probe.sh);
    assert_eq!((probe.authored_scale, probe.generated_scale), (1.5, 1.0));
    assert!(probe.sh.iter().all(|channel| channel[0] > 0.0), "both lights add to every channel's constant term");
}
