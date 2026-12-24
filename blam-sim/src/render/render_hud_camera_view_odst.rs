//! ODST's VISR for one view (`c_hud_camera_view`): where its settings stand,
//! how far its sweep is, and what an object is to the player.
//!
//! The settings themselves and the numbers the composite reads are
//! [`VisionMode`]'s and [`VisrConstants`]'.

use blam_tags::TagFile;

use crate::scenario::scenario_level_assembly_odst::{VisionMode, VisrCamera, VisrConstants, visr_constants};
use crate::tag_files::Tags;

/// The class of a pixel with no object over it. The view clears its stencil to
/// 254, and `(stencil + 32) >> 6` takes that to the last class (`0x14089E4F0`).
pub const NOTHING_CLASS: usize = 4;

/// `hud_camera_view`'s table by object type, and `game_team_is_friend` against
/// the player, for an object shown alone. Without a scenario no team but the
/// player's own is anyone's ally or enemy, and what has no `default team` of its
/// own is on none. A creature is no unit: ODST's `creature_new` (tag_test
/// 0x140AE8DF0) gives it the `default team` beside its own `flags`, which
/// `object_get_team` reads.
pub fn vision_class(object: &TagFile) -> usize {
    let root = object.root();
    let team = match &object.header.group_tag.to_be_bytes() {
        b"bipd" | b"gint" => root.descend("unit").and_then(|unit| unit.field("default team")),
        b"crea" => root.field("default team"),
        b"vehi" | b"weap" | b"eqip" | b"mach" | b"ctrl" => return 0,
        b"argd" | b"term" => return 3,
        _ => return NOTHING_CLASS,
    };
    usize::from(team.is_some_and(|team| team.enum_is("player")))
}

impl VisionMode {
    /// The vision mode of the rasterizer globals, for an object shown alone. A
    /// level has its own, which a scenario may name
    /// ([`OdstLevelAssembly::vision_mode`]).
    ///
    /// [`OdstLevelAssembly::vision_mode`]: crate::scenario::scenario_level_assembly_odst::OdstLevelAssembly::vision_mode
    pub fn read(tags: &Tags) -> Option<Self> {
        let globals = tags.noted(tags.tag((b"rasg", r"globals\rasterizer_globals")))?;
        let settings = tags.noted(tags.tag(globals.root().reference("Vision Mode Settings")?))?;
        Some(Self::from_root(settings.root()))
    }

    /// The phase of the sweep after `seconds` in the vision mode
    /// (`0x14064F740`): it comes up from nothing, and after the first turn it
    /// only wraps, within 1..2.
    pub fn phase(&self, camera: VisrCamera, seconds: f64) -> f32 {
        /// What the divisors of a zeroed tag are floored at.
        const SLOWEST: f32 = 1e-4;
        const SHORTEST: f32 = 0.01;
        let ping = self.ping(camera);
        let period = (ping.cycle() / ping.speed.max(SLOWEST)).max(SHORTEST);
        let turns = seconds / f64::from(period);
        if turns < 1.0 { turns as f32 } else { (1.0 + turns.fract()) as f32 }
    }
}

impl VisrConstants {
    /// What the composite reads after `seconds` in the vision mode. `amount`: the
    /// screen effect's share, 1 for all of it.
    pub fn read(mode: &VisionMode, camera: VisrCamera, seconds: f64, amount: f32) -> Self {
        visr_constants(mode, camera, mode.phase(camera, seconds), amount)
    }

    /// The same with every pixel of one class, for an object shown alone.
    pub fn for_class(self, class: usize) -> Self {
        Self { colors: [self.colors[class.min(NOTHING_CLASS)]; 5], ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::scenario_level_assembly_odst::{PingSettings, visr_mask_and_pulse};

    fn vision(ping: PingSettings) -> VisionMode {
        let mut mode = VisionMode { pings: [ping; 3], ..VisionMode::default() };
        for (class, alpha) in mode.classes.iter_mut().zip([0.1, 0.2, 0.3, 0.4, 0.5]) {
            class.alpha = alpha;
            class.dimming = 0.05;
        }
        mode
    }

    const PING: PingSettings = PingSettings { radius: 30.0, speed: 10.0, width: 30.0, falloff: 2.0, delay: 0.0 };

    fn after(mode: &VisionMode, seconds: f64) -> VisrConstants {
        VisrConstants::read(mode, VisrCamera::OnFoot, seconds, 1.0)
    }

    /// A zeroed `vision_mode` still hands the shader finite constants.
    #[test]
    fn a_zeroed_vision_mode_gives_finite_constants() {
        let zeroed = vision(PingSettings::default());
        for seconds in [0.0, 0.5, 10.0] {
            let constants = after(&zeroed, seconds);
            assert!(constants.falloff.iter().chain(&constants.ping).all(|value| value.is_finite()), "{constants:?}");
        }
    }

    #[test]
    fn the_first_sweep_grows_its_reach_and_later_ones_only_wrap() {
        let mode = vision(PING);
        let early = after(&mode, 1.0);
        assert!((early.ping[0] - 10.0).abs() < 1e-3, "{early:?}");
        assert!((early.ping[1] - 10.0).abs() < 1e-3, "nothing past the first wavefront yet: {early:?}");
        let later = after(&mode, 7.0);
        assert!((later.ping[0] - 10.0).abs() < 1e-3, "{later:?}");
        assert_eq!(later.ping[1], 30.0, "the second time round it all shows");
        assert_eq!(later.ping[2], -1.0 / 30.0);
    }

    /// The hours of an open level do not take the sweep's smoothness.
    #[test]
    fn the_phase_stays_exact_after_a_day() {
        let mode = vision(PING);
        let day = 6.0 * 14_400.0;
        let phase = |seconds: f64| mode.phase(VisrCamera::OnFoot, seconds);
        assert!((phase(day + 1.5) - phase(6.0 + 1.5)).abs() < 1e-5);
    }

    #[test]
    fn a_delay_holds_the_sweep_past_its_radius() {
        // A turn takes six seconds, with two of delay eight.
        assert!((vision(PING).phase(VisrCamera::OnFoot, 3.0) - 0.5).abs() < 1e-6);
        assert!((vision(PingSettings { delay: 2.0, ..PING }).phase(VisrCamera::OnFoot, 4.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn the_amount_scales_the_alpha_but_not_the_dimming() {
        let half = VisrConstants::read(&vision(PING), VisrCamera::OnFoot, 0.0, 0.5);
        assert_eq!((half.colors[4][0][3], half.colors[4][1][3]), (0.25, 0.05));
    }

    /// One object is shown in its own class wherever it is.
    #[test]
    fn one_class_for_every_pixel() {
        let constants = after(&vision(PING), 0.0);
        let one = constants.for_class(1);
        assert!(one.colors.iter().all(|colors| *colors == constants.colors[1]));
        assert_eq!((one.ping, one.falloff), (constants.ping, constants.falloff));
        assert_eq!(constants.for_class(9), constants.for_class(NOTHING_CLASS));
    }

    /// The picture is gone by the radius, and the ping lights what it has just
    /// passed and nothing ahead of it.
    #[test]
    fn the_ping_lights_what_it_has_passed() {
        let mode = vision(PING);
        // A turn takes six seconds: in the second one, 20 units out.
        let moving = after(&mode, 8.0);
        assert!((visr_mask_and_pulse(&moving, 30.0).0 - 1.0 / 256.0).abs() < 1e-4);
        assert_eq!(visr_mask_and_pulse(&moving, 30.5).0, 0.0);
        assert!(visr_mask_and_pulse(&moving, 19.5).1 > 0.9);
        assert_eq!(visr_mask_and_pulse(&moving, 20.5).1, 0.0);
        // A view that stands still holds the wavefront past all that shows.
        let settled = visr_constants(&mode, VisrCamera::OnFoot, mode.ping(VisrCamera::OnFoot).settled_phase(), 1.0);
        assert_eq!(visr_mask_and_pulse(&settled, 25.0).1, 0.0);
    }

    /// A creature's team is its own `default team`, not a unit's: ODST's
    /// glowbug stores `player`, its lod banshee `covenant` (kit tags).
    #[test]
    fn a_creature_is_classed_by_its_own_default_team() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo3Odst) else { return };
        let tags = kit.tags();
        let class = |path: &str| vision_class(&tags.tag((b"crea", path)).unwrap_or_else(|error| panic!("{path}: {error}")));
        assert_eq!(class(r"objects\levels\multi\guardian\glowbug\glowbug"), 1);
        assert_eq!(class(r"objects\characters\ambient_life\lod_banshee\lod_banshee"), 0);
    }
}
