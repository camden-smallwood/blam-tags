//! Each game's cloth rules: limits, tick rates, gravity and the sheet basis.

/// `k_maximum_vertices_per_cloth`.
pub const MOST_VERTICES: usize = 121;

/// `k_maximum_attachments_per_cloth`.
pub const MOST_ATTACHMENTS: usize = 6;

/// `k_maximum_collision_spheres_per_cloth`.
pub const MOST_SPHERES: usize = 8;

/// `cloth_constrain_positions_relaxation`'s, past the tag's own limit because
/// a moving object adds to them; a preview's stands still.
pub const MOST_ITERATIONS: i32 = 15;

/// Its passes, a sheet that keeps coming apart included.
pub const MOST_PASSES: usize = 16;

/// How far `cloth_enforce_attachments` (Reach's on the 360 0x82C8F9B0, Halo 2
/// Sapien 0xA53BA0) lets the object's bounding sphere move before it carries the whole sheet along.
pub const CENTER_JUMP: f32 = 0.4;

/// The relaxations `cloth_new_attachment` (Reach's on the 360 0x82C8E2F0,
/// Halo 2 Sapien 0xA541B0) settles a new sheet with.
pub const NEW_SHEET_RELAXATIONS: usize = 5;

pub const ERROR_MAX: f32 = 2.0;

/// How many links it keeps of those that touch a pin.
pub const MOST_HELD_LINKS: usize = 1210;

/// The shortest a link is measured at, and how near a sphere's centre a point
/// has no way out but `global_left3d`.
pub const NEARLY_ZERO: f32 = 0.0001;

/// Where the games' cloth differs, decision by decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClothRules {
    /// The game's ticks a second: `cloth_update` runs each cloth at most once
    /// a tick (`last_update_tick`), whatever the frame's time. Every game's
    /// MCC rate is 60 ([`MCC_TICK_RATE`](crate::game::game_rules::MCC_TICK_RATE)).
    pub tick_rate: f32,
    /// The most vertices a sheet keeps (`cloth_generate_flag_grid`).
    pub most_vertices: usize,
    /// Reach's `create_cloth_grid_data` spans the texture across each side by
    /// its own step, where the others span a square across the longer side.
    pub spans_texture_per_side: bool,
    /// The most attachment markers a sheet pins to: Reach takes ten to the
    /// others' six.
    pub most_attachments: usize,
    /// Whether the sheet's last vertex pins to the secondary marker. Reach's
    /// would pin it to a slot that is never filled.
    pub pins_secondary: bool,
    /// Whether the tag's properties are held to `tool.exe`'s ranges. Halo 2's
    /// tool limits none of them.
    pub clamps_properties: bool,
    /// How `cloth_render_opaque` frames each side.
    pub sheet_basis: ClothSheetBasis,
    /// Whether the name the preview lists a sheet by keeps the tag's
    /// `.cloth` ([`Self::sheet_name`]).
    pub region_keeps_extension: bool,
    /// `cloth_reset_flag_to_default_positions`: Halo 3 moves the sheet up to
    /// its first pin; Halo 2's and Reach's leave it at the world's origin.
    pub rests_at_first_pin: bool,
    /// Halo 2's and Reach's `cloth_enforce_attachments` first carries the whole sheet with
    /// the object's bounding sphere, where that has jumped.
    pub follows_center: bool,
    /// `cloth_constrain_positions_relaxation`'s limits: the iterations a pass
    /// runs, and the passes before it gives up.
    pub most_iterations: i32,
    pub most_passes: usize,
    /// Halo 2's and Reach's `cloth_new_attachment` pins a new sheet and
    /// relaxes it five times.
    pub settles_new_sheet: bool,
    /// Whose wind blows the sheets.
    pub wind: ClothWind,
    /// Whether the sheet relaxes as Halo 2's does.
    pub relaxes_by_pull: bool,
    /// Halo 2 adds to what the normal was, so each carries a little of the
    /// last tick, and an unset one points up; the others start from nothing
    /// and point along x.
    pub normals_carry_over: bool,
    /// The sign of the back side's normal: Halo 2 turns it over, Halo 3 and
    /// Reach keep the one normal.
    pub back_normal_sign: f32,
    /// Whether each vertex's binormal follows its normal, as Reach's does.
    pub derives_binormal: bool,
    /// The view affects cadence, without stopping a sheet that is offscreen.
    pub distance_cadence: bool,
}

/// How a cloth's two sides are framed in the model's vertices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClothSheetBasis {
    /// Halo 2's `cloth_render` turns the whole frame over with the side.
    TurnsOver,
    /// Halo 3's binormal turns over, as loaded.
    BinormalTurns,
    /// Both sides one frame, from the rest normal, `global_left3d`.
    RestNormal,
}

/// Whose wind blows a slot's cloth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClothWind {
    /// Halo 2's: one wind, held from straight up.
    HeldFromUp,
    /// Halo 3 and ODST: the level shares the procedural force with leaves.
    Level,
    /// Reach's moves as each cloth's verlet asks, on its own clock.
    PerCloth,
}

/// `cloth_update_positions_verlet`'s gravity for one tick at `rate`.
pub fn gravity_per_tick(rate: f32) -> f32 {
    -9.78 * 0.328_084 / rate / 32.0
}
impl ClothRules {
    pub const HALO1: Self = Self {
        tick_rate: crate::game::game_rules::HALO1_TICK_RATE,
        most_vertices: 224,
        sheet_basis: ClothSheetBasis::RestNormal,
        ..Self::HALO2
    };
    pub const HALO2: Self = super::cloth_rules_halo2::CLOTH;
    pub const HALO3: Self = super::cloth_rules_halo3::CLOTH;
    pub const ODST: Self = Self::HALO3;
    pub const REACH: Self = super::cloth_rules_reach::CLOTH;
    /// Reach's, and Halo 3's distance test (0x1412F63C0).
    pub const HALO4: Self = Self { distance_cadence: true, ..Self::REACH };
    pub const H2A: Self = Self::HALO4;
    pub const PLAIN: Self = Self { distance_cadence: false, ..Self::REACH };

    /// The name the preview lists the sheet of the tag at `path` by, beside
    /// the model's regions; no game lists sheets. It is the tag's name; Reach's
    /// keeps its `.cloth`, since Reach's models have variants that name regions
    /// the render model lacks, one of them the flag's `flag`.
    pub fn sheet_name(&self, path: &str) -> String {
        let name = path.rsplit('\\').next().unwrap_or(path);
        if self.region_keeps_extension { format!("{name}.cloth") } else { name.to_owned() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A still Reach sheet far away steps every second, fourth or eighth tick
    /// (Sapien 0x14115D7B0), as Halo 3's and Halo 4's (Sapien 0x1412F63C0) do.
    #[test]
    fn reach_slows_a_still_sheet_far_away() {
        assert!([ClothRules::HALO3, ClothRules::REACH, ClothRules::HALO4].iter().all(|rules| rules.distance_cadence));
        const { assert!(!ClothRules::PLAIN.distance_cadence, "control") };
    }

    /// Reach lists a sheet as its tag's whole name, apart from any region a
    /// model's variant names; the others as the tag's name.
    #[test]
    fn a_reach_sheet_is_listed_by_its_tags_whole_name() {
        let path = "objects\\weapons\\multiplayer\\flag\\flag";
        assert_eq!(ClothRules::REACH.sheet_name(path), "flag.cloth");
        assert_eq!(ClothRules::HALO4.sheet_name(path), "flag.cloth");
        assert_eq!(ClothRules::HALO3.sheet_name(path), "flag");
        assert_eq!(ClothRules::HALO2.sheet_name(path), "flag");
        assert_eq!(ClothRules::HALO1.sheet_name("flag"), "flag");
    }
}

