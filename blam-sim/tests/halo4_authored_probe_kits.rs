//! Authored light probes in Halo 4 and Halo 2 Anniversary.
//! `z11_valhalla.authored_light_probe` stores zeros in its root's
//! runtime fields (both scales, `raw sh data`) and its light in `Lights[0]`
//! (1.5 and 1); the game's postprocess (Halo 4 Sapien `0x140C0B400`) fills
//! the root from the element, so the probe reads those scales and a lit SH.
//! The control: the root as stored is all zero, which would leave every biped
//! and vehicle black.
//!
//! Kits from `BLAM_TEST_H4EK` and `BLAM_TEST_H2AEK` through `blam_tags::test_kits`.

use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::objects::object_placement::{CreationOptions, ObjectOrigin};
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::render::render_objects_static_lighting_halo4::halo4_authored_probe_read;
use blam_sim::scenario::scenario_lightmap_halo4::{Halo4BspEntryLighting, halo4_bsp_lighting};
use blam_sim::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
use blam_sim::tag_files::TagKit;
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, game_kit_tags};

/// `game`'s editing kit, or `None` (it says which variable to set).
fn kit(game: GameId) -> Option<TagKit> {
    let source = TagSource::LooseFolder { root: game_kit_tags(game)?, game: Some(game), definitions_root: definitions_root() };
    Some(TagKit::of_source(&source, &definitions_root()))
}

#[test]
fn valhalla_authored_probe_reads_postprocessed() {
    let Some(kit) = kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let tag = tags.tag(("authored_light_probe", r"levels\multi\z11_valhalla\z11_valhalla")).expect("z11_valhalla's authored light probe");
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
    let Some(kit) = kit(GameId::Halo2Amp) else { return };
    let tags = kit.tags();
    let scenario = r"levels\sway\ca_ascension\ca_ascension";
    let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
    let loaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error}"));
    let bsp = loaded.level.bsp(0).expect("BSP 0 is active");
    let control = halo4_bsp_lighting(0, &bsp.structure, bsp.lightmap.as_deref(), &Halo4BspEntryLighting::default());
    assert_eq!(control.scale_constants[1], 0.3, "minimum without an authored probe");
    let assembly = loaded.assembly.halo4().expect("a Halo 4 assembly");
    let lit = &assembly.bsp(0).expect("BSP lighting").lighting;
    assert_eq!(lit.scale_constants[1], 0.53, "Ascension's authored minimum reaches the structure shader");

    let mut states = ObjectStates::new(Arc::clone(&loaded.objects), &ObjectClips::new(&tags));
    loaded.lighter.light_all(&mut states);
    let placed = loaded.objects.iter().find(|(_, object)| matches!(object.origin, ObjectOrigin::Placed { .. }))
        .expect("Ascension has a placed object");
    let ObjectLight::Halo4(light) = &states.row(placed.0).light else { panic!("a placed object has Halo 4 family light") };
    assert_eq!(light.minimum_direct, 0.3, "object lighting has its own shadow minimum");
}

/// The lightmap constants Ascension's structure draws with
/// (`SetPerBspLightmapConstants`, H2AMP Sapien 0x140C4EB60): each compression
/// scale times 512/511 and its negative over 511, then the sharpening factor
/// 0.65 (read from 0x1427822E4 at 0x140C4ECCE), 1, the lightmap's width and
/// half a texel of it.
#[test]
fn ascension_lightmap_compression_constants_are_the_games() {
    let Some(kit) = kit(GameId::Halo2Amp) else { return };
    let tags = kit.tags();
    let scenario = r"levels\sway\ca_ascension\ca_ascension";
    let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
    let loaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error}"));
    let bsp = loaded.level.bsp(0).expect("BSP 0 is active");
    let lightmap = bsp.lightmap.as_deref().expect("BSP 0 has its lightmap");
    let (d, i) = (lightmap.compression_scalars[0], lightmap.compression_scalars[1]);
    let assembly = loaded.assembly.halo4().expect("a Halo 4 assembly");
    let lit = &assembly.bsp(0).expect("BSP lighting").lighting;
    assert_eq!(lit.compress_1, [d * 512.0 / 511.0, i * 512.0 / 511.0, -d / 511.0, -i / 511.0]);
    assert_eq!(lit.compress_2, [0.65, 1.0, 1792.0, 0.5 / 1792.0]);
}
