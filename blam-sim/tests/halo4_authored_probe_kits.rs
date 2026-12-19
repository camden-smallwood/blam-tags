//! Authored light probes in Halo 4 and H2AMP.
//! `z11_valhalla.authored_light_probe` stores zeros in its root's
//! runtime fields (both scales, `raw sh data`) and its light in `Lights[0]`
//! (1.5 and 1); the game's postprocess (H4 MCC Sapien `0x140C0B400`) fills
//! the root from the element, so the probe reads those scales and a lit SH.
//! The control: the root as stored is all zero, the value every biped and
//! vehicle took before (`a = 0`, black).
//!
//! Kits from `BLAM_TEST_H4EK` and `BLAM_TEST_H2AEK` through `blam_tags::test_kits`.

use blam_sim::render::render_objects_static_lighting_halo4::halo4_authored_probe_read;
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

#[test]
fn valhalla_authored_probe_reads_postprocessed() {
    let Some(tags) = kit_tags("BLAM_TEST_H4EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo4, tags, definitions_root());
    let tag = kit.read_tag("authored_light_probe", "levels\\multi\\z11_valhalla\\z11_valhalla").expect("z11_valhalla's authored light probe");
    let root = tag.root();
    let stored = (root.read_real("Authored Light Probe Intensity Scale"), root.read_real("Generated Air Probe Intensity Scale"));
    assert_eq!(stored, (Some(0.0), Some(0.0)), "the control: the root's runtime fields are stored as zeros");
    let probe = halo4_authored_probe_read(root);
    eprintln!("z11_valhalla authored probe: scales {} / {}, sh {:?}", probe.authored_scale, probe.generated_scale, probe.sh);
    assert_eq!((probe.authored_scale, probe.generated_scale), (1.5, 1.0));
    assert!(probe.sh.iter().all(|channel| channel[0] > 0.0), "both lights add to every channel's constant term");
}

/// `SetPerBspLightmapConstants` takes the shadow minimum from the BSP's
/// authored probe even though its SH and intensity scales are rebuilt.
#[test]
fn ascension_structure_uses_its_authored_shadow_minimum() {
    use blam_sim::objects::object_placement::CreationOptions;
    use blam_sim::scenario::scenario_level_assembly_halo4::{Halo4AssemblyOptions, halo4_level_assembly_with};
    use blam_sim::scenario::scenario_lightmap_halo4::{Halo4BspEntryLighting, halo4_bsp_lighting};
    use blam_sim::scenario::scenario_zone_state::level_load;

    let Some(tags) = kit_tags("BLAM_TEST_H2AEK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2Amp, tags, definitions_root());
    let level = level_load(&kit, r"levels\sway\ca_ascension\ca_ascension", None, &CreationOptions::default()).expect("Ascension loads");
    let options = Halo4AssemblyOptions { object_lighting: false, decorators: false, light_decorators: false };
    let assembly = halo4_level_assembly_with(&level, &kit, &options);
    let bsp = level.bsps.iter().find(|b| b.index == 0).expect("BSP 0 is active");
    let control = halo4_bsp_lighting(0, &bsp.structure, bsp.lightmap.as_ref(), &Halo4BspEntryLighting::default());
    assert_eq!(control.scale_constants[1], 0.3, "minimum without an authored probe");
    let lit = &assembly.bsp(0).expect("BSP lighting").lighting;
    assert_eq!(lit.scale_constants[1], 0.53, "Ascension's authored minimum reaches the structure shader");
}
