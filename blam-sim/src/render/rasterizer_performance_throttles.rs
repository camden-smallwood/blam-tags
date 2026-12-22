//! A level's performance throttle (Ares `rasterizer/rasterizer_performance_throttles.cpp`): the
//! particle terms and raster flags of its current entry, and MCC's video-setting scale of the
//! effect LOD distance.


/// The particle terms of a level's current performance throttle, as
/// `c_performance_throttles::update_current_performance_throttles` picks it
/// for one view (Ares `rasterizer_performance_throttles.cpp:127`; Halo 4 MCC
/// tag_test `sub_1408883E0`): entry 0 of the scenario's `performance
/// throttles`, else of `globals\globals`' rasterizer globals' `default
/// performance throttles`, else the built-in entry 0 (Halo 3: flags 0, scale
/// 1, Ares `m_default_throttles[0]`; Halo 4: the same, MCC 0x142492EB0: so
/// [`crate::effects::particles::ParticleThrottle::NONE`]; Reach's built-in table not read, taken as
/// the same). Halo 4's `disable particles continue offscreen` is read where
/// the layout has it.
///
/// The scale is MCC's ([`mcc_effect_lod_distance_scale`]) for `game`.
pub fn level_particle_throttle(reader: &crate::tag_files::tag_loader::TagLoader, scenario: &str, game: blam_tags::game::GameId) -> crate::effects::particles::ParticleThrottle {
    use crate::tag_files::tag_fields::elements;
    use crate::tag_files::tag_fields::has_flag;
    use crate::effects::particles::ParticleThrottle;
    let Some(tag) = level_throttles_tag(reader, scenario) else { return ParticleThrottle::NONE };
    let Some(first) = elements(tag.root(), "Performance Throttles").into_iter().next() else { return ParticleThrottle::NONE };
    let scale = mcc_effect_lod_distance_scale(game, first.read_real("effect lod distance scale").unwrap_or(1.0));
    ParticleThrottle::of(scale, has_flag(first, "flags", "disable particles continue offscreen"))
}

/// MCC's video setting the effect LOD scale is drawn at: 2, the default
/// (Halo 3 `0x182D3A24C`, Reach `0x1829F5908`: `0x02020202`) and highest.
pub const MCC_EFFECTS_SETTING: u8 = 2;

/// The throttle's `effect lod distance scale` as MCC draws it: Halo 3 MCC
/// (`performance_throttles_apply_video_settings_mcc` `0x1800D862C`, field
/// +12) and Reach MCC (`sub_18003AEF8`, +12) multiply it by 0.5, 1 or 3 for
/// setting 0, 1 or 2 and keep it in [0, 8]: the tags' 1 is 3, so particle
/// LOD distances reach 3 times as far. ODST, Halo 4 and Halo 2 Anniversary
/// multiplayer: as the tag holds it (their MCC game DLLs are not on hand;
/// Halo 4's tag_test copies the throttle unchanged, `sub_1408883E0`, and
/// H2AMP's MCC Sapien the same way, `sub_140C098A0`).
#[allow(clippy::manual_clamp, reason = "max then min sends NaN to the lower bound; clamp would keep it NaN")]
pub fn mcc_effect_lod_distance_scale(game: blam_tags::game::GameId, tag: f32) -> f32 {
    use blam_tags::game::GameId;
    match game {
        GameId::Halo3 | GameId::HaloReach => {
            let f = match MCC_EFFECTS_SETTING {
                0 => 0.5,
                2 => 3.0,
                _ => 1.0,
            };
            (tag * f).max(0.0).min(8.0)
        }
        _ => tag,
    }
}

/// The level's `performance_throttles` tag as
/// `update_current_performance_throttles` finds it: the scenario's
/// `performance throttles`, else `globals\globals`' rasterizer globals'
/// `default performance throttles` ([`level_particle_throttle`]).
pub fn level_throttles_tag(reader: &crate::tag_files::tag_loader::TagLoader, scenario: &str) -> Option<std::sync::Arc<blam_tags::TagFile>> {
    let tag_at = |path: Option<String>| path.filter(|path| !path.is_empty()).and_then(|path| reader.load(&path, "performance_throttles", *b"perf").ok());
    let from_scenario = reader.load(scenario, "scenario", *b"scnr").ok().and_then(|tag| tag.root().read_tag_ref_path("performance throttles"));
    tag_at(from_scenario).or_else(|| {
        let globals = reader.load("globals\\globals", "globals", *b"matg").ok()?;
        let rasterizer = globals.root().read_tag_ref_path("rasterizer_globals_ref").filter(|path| !path.is_empty())?;
        let rasterizer = reader.load(&rasterizer, "rasterizer_globals", *b"rasg").ok()?;
        tag_at(rasterizer.root().read_tag_ref_path("default performance throttles"))
    })
}

/// A real of the level's current throttle (entry 0, one view), as the tag
/// holds it (before MCC's video settings); `None` with no throttle tag.
pub fn level_throttle_real(reader: &crate::tag_files::tag_loader::TagLoader, scenario: &str, field: &str) -> Option<f32> {
    let tag = level_throttles_tag(reader, scenario)?;
    let first = crate::tag_files::tag_fields::elements(tag.root(), "Performance Throttles").into_iter().next()?;
    first.read_real(field)
}

/// Ordinary single-view level rendering, outside screenshot mode. Both
/// titles initialize `mlaa_mode` to 2 (H2AMP Sapien `0x140BD2681`, H4 tag
/// test `0x140847601`). The first throttle's `disable anti aliasing` flag
/// suppresses the composite redirect (`0x140C4AF6B`, `0x1408C0B6B`); the
/// built-in single-view rows have this flag clear.
pub fn level_fxaa_enabled(reader: &crate::tag_files::tag_loader::TagLoader, scenario: &str) -> bool {
    level_throttles_tag(reader, scenario).is_none_or(|tag| !first_throttle_has_flag(&tag, "disable anti aliasing"))
}

/// Ordinary single-view shaft admission, before looking up the fog light.
/// Halo 4 Sapien `0x140C491A0 → 0x140C0A5D0` and H2AMP tag test
/// `0x1408BA4D0 → 0x140885670` both check `disable light shafts` on the
/// selected throttle. The built-in one-view row leaves the flag clear.
pub fn level_light_shafts_enabled(reader: &crate::tag_files::tag_loader::TagLoader, scenario: &str) -> bool {
    level_throttles_tag(reader, scenario).is_none_or(|tag| !first_throttle_has_flag(&tag, "disable light shafts"))
}

/// Explicit 56 tests the current throttle after the fog density and bitmap
/// gates (H2AMP Sapien `0x140C9D8B0 → 0x140C09070`, H4 tag_test `0x14090D980`).
/// ODST tests it before it queues the fog (ODST Sapien `0x1408746C0`).
/// Halo 3's layout has no such flag, so its fog is always on. Reach's has
/// one its Sapien never reads (queue `0x140B718A0`, draw `0x140BD5620`), so
/// Reach does not ask here.
pub fn level_patchy_fog_enabled(reader: &crate::tag_files::tag_loader::TagLoader, scenario: &str) -> bool {
    level_throttles_tag(reader, scenario).is_none_or(|tag| !first_throttle_has_flag(&tag, "disable patchy fog"))
}

/// Halo 4's `disable dynamic lights`: Sapien then collects no light
/// (`0x140C5C520`) and its light renderer returns before drawing one,
/// screen-space, shadowed or forward (`0x140C5E6A0`). H2AMP's layout has no
/// such flag and its Sapien no such test, so its lights are always on.
pub fn level_dynamic_lights_enabled(reader: &crate::tag_files::tag_loader::TagLoader, scenario: &str) -> bool {
    level_throttles_tag(reader, scenario).is_none_or(|tag| !first_throttle_has_flag(&tag, "disable dynamic lights"))
}

fn first_throttle_has_flag(tag: &blam_tags::TagFile, flag: &str) -> bool {
    use crate::tag_files::tag_fields::{elements, has_flag};
    elements(tag.root(), "Performance Throttles").first()
        .is_some_and(|&row| has_flag(row, "flags", flag))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_single_view_throttle_can_disable_level_fxaa() {
        assert_only_first_throttle_controls("disable anti aliasing", &["halo4_mcc", "halo2amp_mcc"]);
    }

    #[test]
    fn only_the_single_view_throttle_can_disable_level_light_shafts() {
        assert_only_first_throttle_controls("disable light shafts", &["halo4_mcc", "halo2amp_mcc"]);
    }

    #[test]
    fn only_the_single_view_throttle_can_disable_level_patchy_fog() {
        assert_only_first_throttle_controls("disable patchy fog", &["halo3odst_mcc", "halo4_mcc", "halo2amp_mcc"]);
        assert_layout_lacks("disable patchy fog", "halo3_mcc");
    }

    #[test]
    fn only_the_single_view_throttle_can_disable_level_dynamic_lights() {
        assert_only_first_throttle_controls("disable dynamic lights", &["halo4_mcc"]);
        assert_layout_lacks("disable dynamic lights", "halo2amp_mcc");
    }

    /// A game whose layout has no `flag` never disables what it names.
    fn assert_layout_lacks(flag: &str, game: &str) {
        let schema = blam_tags::test_kits::definitions_root().join(game).join("performance_throttles.json");
        let mut tag = blam_tags::TagFile::new(schema).unwrap();
        tag.root_mut().field_mut("Performance Throttles").unwrap().as_block_mut().unwrap().resize(1);
        let row = tag.root().field_path("Performance Throttles[0]/flags").unwrap();
        assert!(row.flag(flag).is_none(), "{game}");
        assert!(!first_throttle_has_flag(&tag, flag), "{game}");
    }

    fn assert_only_first_throttle_controls(flag: &str, games: &[&str]) {
        for game in games {
            let schema = blam_tags::test_kits::definitions_root().join(game).join("performance_throttles.json");
            let mut tag = blam_tags::TagFile::new(schema).unwrap();
            assert!(!first_throttle_has_flag(&tag, flag));
            tag.root_mut().field_mut("Performance Throttles").unwrap().as_block_mut().unwrap().resize(2);
            let set = |tag: &mut blam_tags::TagFile, row, on| {
                tag.root_mut().field_path_mut(&format!("Performance Throttles[{row}]/flags")).unwrap()
                    .flag_mut(flag).unwrap().set(on).unwrap();
            };
            set(&mut tag, 1, true);
            assert!(!first_throttle_has_flag(&tag, flag));
            set(&mut tag, 0, true);
            assert!(first_throttle_has_flag(&tag, flag));
            set(&mut tag, 0, false);
            assert!(!first_throttle_has_flag(&tag, flag));
        }
    }

    #[test]
    fn the_installed_one_view_throttles_admit_zanzibar_and_fortsw_shafts() {
        use crate::tag_files::test_kits::{kit_loader, kit_root, kit_source_at};
        use blam_tags::game::GameId;

        for (game, scenario, lod_scale) in [
            (GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar", 1.0),
            (GameId::Halo4, r"levels\firefight\ff90_fortsw\ff90_fortsw", 0.75),
        ] {
            let Some(root) = kit_root(game) else {
                eprintln!("{game:?} throttle fixture skipped (no kit)");
                continue;
            };
            let source = kit_source_at(&root, game);
            let reader = kit_loader(&source);
            let tag = level_throttles_tag(&reader, scenario).expect("scenario throttle tag");
            assert_eq!(level_throttle_real(&reader, scenario, "effect lod distance scale"), Some(lod_scale));
            assert!(level_light_shafts_enabled(&reader, scenario));
            if game == GameId::Halo2Amp {
                let rows = crate::tag_files::tag_fields::elements(tag.root(), "Performance Throttles");
                assert!(crate::tag_files::tag_fields::has_flag(rows[2], "flags", "disable light shafts"));
            }
        }
    }

    /// With the Reach and Halo 3 kits: a level's throttle is entry 0 of its
    /// scenario's `performance throttles` (`level_particle_throttle`).
    /// Reach's ff45_corvette sets `effect lod distance scale` 0.9, so its
    /// LOD distances read 1/0.9 as far; riverworld's entry 0 is 1, as is the
    /// rasterizer globals' default a scenario without one falls back to (the
    /// controls: a different answer from the same reader).
    #[test]
    fn a_levels_particle_throttle_is_its_scenarios_first_entry() {
        use crate::tag_files::test_kits::kit_root;
        use crate::tag_files::test_kits::kit_source_at;
        use crate::effects::particles::ParticleThrottle;
        use blam_tags::game::GameId;
        if let Some(root) = kit_root(GameId::HaloReach) {
            let source = kit_source_at(&root, GameId::HaloReach);
            let reader = crate::tag_files::test_kits::kit_loader(&source);
            let corvette = level_particle_throttle(&reader, "levels\\firefight\\ff45_corvette\\ff45_corvette", GameId::HaloReach);
            assert!((corvette.lod_distance_scale - 1.0 / (0.9 * 3.0)).abs() < 1e-4, "{corvette:?}");
            assert!(!corvette.continue_offscreen_disabled, "Reach's throttles have no such flag");
            assert_eq!(level_particle_throttle(&reader, "levels\\no_such\\level", GameId::HaloReach), ParticleThrottle::of(3.0, false), "the control: the rasterizer default's entry 0, at MCC's 3");
        }
        if let Some(root) = kit_root(GameId::Halo3) {
            let source = kit_source_at(&root, GameId::Halo3);
            let reader = crate::tag_files::test_kits::kit_loader(&source);
            assert_eq!(level_particle_throttle(&reader, "levels\\multi\\riverworld\\riverworld", GameId::Halo3), ParticleThrottle::of(3.0, false), "riverworld's entry 0 is 1, MCC's 3");
        }
    }

    /// With the Reach kit: the level throttle's reals are the scenario's
    /// own entry 0. m05 sets `decorator fade dist scale` 7 (MCC: ×3 into
    /// [0, 8] = 8: blam-render's Reach decorator tests), m70 0.95; the control: a scenario without one falls back
    /// to the rasterizer globals' default (1).
    #[test]
    fn a_levels_throttle_reals_are_its_scenarios() {
        use crate::tag_files::test_kits::kit_root;
        use crate::tag_files::test_kits::kit_source_at;
        use blam_tags::game::GameId;
        let Some(root) = kit_root(GameId::HaloReach) else { return };
        let source = kit_source_at(&root, GameId::HaloReach);
        let reader = crate::tag_files::test_kits::kit_loader(&source);
        let field = "decorator fade dist scale";
        assert_eq!(level_throttle_real(&reader, "levels\\solo\\m05\\m05", field), Some(7.0));
        assert_eq!(level_throttle_real(&reader, "levels\\solo\\m70\\m70", field), Some(0.95));
        assert_eq!(level_throttle_real(&reader, "levels\\no_such\\level", field), Some(1.0), "the control: the default throttle");
    }

    /// MCC's effect LOD scale: Halo 3's and Reach's tag 1 is 3 at the
    /// default setting, 4 clamps to 8, 0 stays 0; the controls: Halo 4 and
    /// ODST keep the tag's, and setting 1 would too.
    #[test]
    fn the_effect_lod_scale_is_mccs() {
        use blam_tags::game::GameId;
        assert_eq!(mcc_effect_lod_distance_scale(GameId::Halo3, 1.0), 3.0);
        assert_eq!(mcc_effect_lod_distance_scale(GameId::HaloReach, 0.9), 0.9 * 3.0);
        assert_eq!(mcc_effect_lod_distance_scale(GameId::HaloReach, 4.0), 8.0);
        assert_eq!(mcc_effect_lod_distance_scale(GameId::Halo3, 0.0), 0.0);
        assert_eq!(mcc_effect_lod_distance_scale(GameId::Halo4, 0.5), 0.5, "control: Halo 4 unscaled");
        // H2AMP's throttle copy (MCC Sapien `sub_140C098A0`) is Halo 4's.
        assert_eq!(mcc_effect_lod_distance_scale(GameId::Halo2Amp, 0.5), 0.5, "H2AMP unscaled");
        assert_eq!(mcc_effect_lod_distance_scale(GameId::Halo3Odst, 1.0), 1.0, "control: ODST unscaled");
    }
}
