//! A level's performance throttle (Ares `rasterizer/rasterizer_performance_throttles.cpp`): the
//! particle terms of its current entry, and MCC's video-setting scale of the effect LOD distance.

use std::sync::Arc;

/// The particle terms of a level's current performance throttle, as
/// `c_performance_throttles::update_current_performance_throttles` picks it
/// for one view (Ares `rasterizer_performance_throttles.cpp:127`; Halo 4 MCC
/// tag_test `sub_1408883E0`): entry 0 of the scenario's `performance
/// throttles`, else of `globals\globals`' rasterizer globals' `default
/// performance throttles`, else the built-in entry 0 (Halo 3: flags 0, scale
/// 1, Ares `m_default_throttles[0]`; Halo 4: the same, MCC 0x142492EB0: so
/// [`ParticleThrottle::NONE`]; Reach's built-in table not read, taken as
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::bounds::cross;
    use crate::camera::flying_camera::FlyingCamera;
    use crate::math::bounds::scale_translation;
    use blam_tags::math::RealPoint3d;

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
        use crate::tag_files::tag_loader::TagLoader;
        use crate::effects::particles::ParticleThrottle;
        use blam_tags::game::GameId;
        if let Some(root) = kit_root(GameId::HaloReach) {
            let source = kit_source_at(&root, GameId::HaloReach);
            let reader = TagLoader::new(&source);
            let corvette = level_particle_throttle(&reader, "levels\\firefight\\ff45_corvette\\ff45_corvette", GameId::HaloReach);
            assert!((corvette.lod_distance_scale - 1.0 / (0.9 * 3.0)).abs() < 1e-4, "{corvette:?}");
            assert!(!corvette.continue_offscreen_disabled, "Reach's throttles have no such flag");
            assert_eq!(level_particle_throttle(&reader, "levels\\no_such\\level", GameId::HaloReach), ParticleThrottle::of(3.0, false), "the control: the rasterizer default's entry 0, at MCC's 3");
        }
        if let Some(root) = kit_root(GameId::Halo3) {
            let source = kit_source_at(&root, GameId::Halo3);
            let reader = TagLoader::new(&source);
            assert_eq!(level_particle_throttle(&reader, "levels\\multi\\riverworld\\riverworld", GameId::Halo3), ParticleThrottle::of(3.0, false), "riverworld's entry 0 is 1, MCC's 3");
        }
    }

    /// With the Reach kit: the level throttle's reals are the scenario's
    /// own entry 0. m05 sets `decorator fade dist scale` 7 (MCC: ×3 into
    /// [0, 8] = 8), m70 0.95; the control: a scenario without one falls back
    /// to the rasterizer globals' default (1).
    #[test]
    fn a_levels_throttle_reals_are_its_scenarios() {
        use crate::tag_files::test_kits::kit_root;
        use crate::tag_files::test_kits::kit_source_at;
        use crate::tag_files::tag_loader::TagLoader;
        use blam_render::decorators::decorators_reach::MCC_VIDEO_SETTING;
        use blam_render::decorators::decorators_reach::mcc_decorator_throttle;
        use blam_tags::game::GameId;
        let Some(root) = kit_root(GameId::HaloReach) else { return };
        let source = kit_source_at(&root, GameId::HaloReach);
        let reader = TagLoader::new(&source);
        let field = "decorator fade dist scale";
        assert_eq!(level_throttle_real(&reader, "levels\\solo\\m05\\m05", field), Some(7.0));
        assert_eq!(mcc_decorator_throttle(7.0, MCC_VIDEO_SETTING), 8.0);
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
