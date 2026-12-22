//! What the games' objects do differently (`GameRules::objects`): how a
//! variant is picked, what a marker name means to each reader, how a placed
//! vehicle rests, what a dead object changes, and how an object is lit.
//!
//! Every value is a number, a flag or the name of a rule; the code that
//! follows them is one for all games.

use crate::objects::object_markers::{MarkerFallback, MarkerRule, MarkerUse};
use crate::objects::placed_state::DeadRules;
use crate::render::render_objects_static_lighting::{LightBlend, LightSourceStep, LightingRules};

/// One game's objects.
#[derive(Clone, Copy, Debug)]
pub struct ObjectRules {
    pub variants: VariantRule,
    pub markers: MarkerRules,
    pub dead: DeadRules,
    pub vehicles: VehicleRestRule,
    /// In its `order`, [`LightSourceStep::Sideways`] is for an object that
    /// searches the cardinal directions (its tag's flag; an elevator in Halo
    /// CE or Halo 2). After `Ray` it casts `sideways` in place of the ordinary rays,
    /// before `Ray` it casts both.
    pub lighting: LightingRules,
    /// Whether the lights, flares and effects of a placement marked `not
    /// placed` (`not automatically`) run where such an object is shown. Sapien
    /// makes it as it makes any other: Halo CE's never reads the flag
    /// (0x4DC800, 0x4A2A90), and with the option to draw them on, Halo 2
    /// (0x9DBA70) and Halo 3 (0x14095F890) hand them to the ordinary
    /// `object_new` with everything attached.
    pub runs_not_placed: bool,
    /// Whether a held weapon places the hands by the graph's `weapon ik`. Halo
    /// 4's graphs use data-driven animation, which places them by IK sets and
    /// chains (`biped_postprocess_node_matrices`, X 0x84B1A738).
    pub legacy_weapon_ik: bool,
    pub weapon_hand_marker: HandMarkerRule,
    /// Whether a unit's IK reaches for its held weapon's markers where they
    /// ride: Reach's IK chains, Halo 4's IK sets.
    pub ik_markers_on_weapons: bool,
    /// Whether a variant without an instance group shows every instance of the
    /// render model (Halo 4 X 0x8325C1B8) in place of none.
    pub none_instance_takes_all: bool,
}

/// How a placement's variant and permutations are picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariantRule {
    /// Halo CE: by the placement's `desired permutation`, a number.
    ByNumber,
    /// Halo 2, Halo 3 and ODST: a variant's permutations by their weights.
    Weighted,
    /// Reach on: the permutation a variant chooses for the region's state.
    ChosenState,
}

/// One row per [`MarkerUse`], in its order.
#[derive(Debug, Clone, Copy)]
pub struct MarkerRules {
    pub rows: [MarkerRule; 9],
}

impl MarkerRules {
    pub fn of(&self, use_: MarkerUse) -> MarkerRule {
        self.rows[use_ as usize]
    }
}

/// Where a unit's hand holds a weapon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandMarkerRule {
    /// At the unit's `right hand` and `left hand`.
    UnitHands,
    /// Reach on: at the marker that the unit's entry for the weapon's class
    /// names, else as [`Self::UnitHands`].
    WeaponThenUnit,
}

/// Which game's `chocolate_mountain` definition brightens objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MountainRule {
    None,
    Halo3,
    Odst,
    Reach,
}

/// Where the rays that light an object start from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeasuredFrom {
    Origin,
    /// The center of its bounding sphere.
    Center,
}

/// How a placed vehicle rests. Turrets and emitters are vehicles, a variant's
/// child too; the flag of a biped does nothing. A clip that the graph lacks
/// leaves `idle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VehicleRestRule {
    /// Whether a vehicle stands open unless its placement's flag says
    /// otherwise: its function `unit_open` is 1 and `unit_closed` 0. Halo 2 to
    /// ODST call the flag `closed`, Reach on `opened`.
    pub open_by_default: bool,
    /// An open one holds the last frame of `combat:opening`.
    pub opening_clip: bool,
    /// A closed one holds the last frame of `combat:closing`.
    pub closing_clip: bool,
    /// Its `idle` stands on frame 0, and so do the overlays that run by speed:
    /// a vehicle that nothing moves falls asleep.
    pub idle_sleeps: bool,
}

const fn marker(empty: MarkerFallback, missing: MarkerFallback, most: u8) -> MarkerRule {
    MarkerRule { empty, missing, most }
}

/// Markers of an effect's location at most, in every game
/// (`effect_build_locations`). An empty name is the origin where the effect has
/// no vectors; what a name does that finds nothing is the location's flag's.
const EFFECT_LOCATION: MarkerRule = marker(MarkerFallback::Origin, MarkerFallback::None, 16);
/// An antenna from Halo 2 on is not made without its marker.
const ANTENNA: MarkerRule = marker(MarkerFallback::None, MarkerFallback::None, 1);

/// `object_get_marker_by_name` (0x4A4120, for several 0x4A42B0): no name is the
/// origin, found; a missing one finds none, but leaves the origin in the first
/// slot, which who asks for one reads without looking at the count.
const HALO1_MARKERS: MarkerRules = MarkerRules {
    rows: [
        // Trail: a contrail has four lines (0x5C5250).
        marker(MarkerFallback::Origin, MarkerFallback::None, 4),
        // Light: as many of its flares are submitted (0x500020).
        marker(MarkerFallback::Origin, MarkerFallback::None, 8),
        // Flare.
        marker(MarkerFallback::Origin, MarkerFallback::None, 16),
        // Particles: the systems of a `pctl`.
        marker(MarkerFallback::Origin, MarkerFallback::None, 8),
        // Child.
        marker(MarkerFallback::Origin, MarkerFallback::Origin, 1),
        EFFECT_LOCATION,
        // Sound: its loop is not made.
        marker(MarkerFallback::Origin, MarkerFallback::None, 1),
        // Antenna, cloth.
        marker(MarkerFallback::Origin, MarkerFallback::Origin, 1),
        marker(MarkerFallback::Origin, MarkerFallback::Origin, 1),
    ],
};

/// `object_get_markers_by_string_id` (0x9CD000), whose callers each bring a
/// buffer of their own length.
const HALO2_MARKERS: MarkerRules = MarkerRules {
    rows: [
        // Trail, light, flare.
        marker(MarkerFallback::Root, MarkerFallback::None, 4),
        marker(MarkerFallback::Root, MarkerFallback::None, 1),
        marker(MarkerFallback::Root, MarkerFallback::None, 65),
        // Particles: no object attaches any.
        marker(MarkerFallback::Root, MarkerFallback::None, 16),
        // Child (0x9C5970).
        marker(MarkerFallback::Root, MarkerFallback::Root, 1),
        EFFECT_LOCATION,
        // Sound.
        marker(MarkerFallback::Origin, MarkerFallback::Root, 1),
        ANTENNA,
        // Cloth: as many as `cloth_setup_attachments` pins.
        marker(MarkerFallback::None, MarkerFallback::None, 6),
    ],
};

/// Halo 3 and ODST.
const HALO3_MARKERS: MarkerRules = MarkerRules {
    rows: [
        // Trail.
        marker(MarkerFallback::Root, MarkerFallback::None, 16),
        // Light: a failed named lookup prevents cluster registration
        // (Halo 3 0x1409672D0, ODST 0x140A03F60).
        marker(MarkerFallback::Root, MarkerFallback::None, 1),
        // Flare (Halo 3 0x14085F990, ODST 0x1408D4820), particles.
        marker(MarkerFallback::Root, MarkerFallback::None, 16),
        marker(MarkerFallback::Root, MarkerFallback::None, 16),
        // Child (Halo 3 0x140944640, ODST 0x1409DF950).
        marker(MarkerFallback::Root, MarkerFallback::Root, 1),
        EFFECT_LOCATION,
        // Sound.
        marker(MarkerFallback::Origin, MarkerFallback::Root, 1),
        ANTENNA,
        // Cloth.
        marker(MarkerFallback::None, MarkerFallback::None, 6),
    ],
};

/// Reach, Halo 4 and Halo 2 Anniversary.
const REACH_MARKERS: MarkerRules = MarkerRules {
    rows: [
        // Trail.
        marker(MarkerFallback::Root, MarkerFallback::None, 16),
        // Light: `light_new_attached` (X 0x82B45B00).
        marker(MarkerFallback::Root, MarkerFallback::None, 8),
        // Flare (Reach 0x140BDC940, Halo 4 0x140C9B000, Halo 2 Anniversary
        // 0x140C9E280), particles.
        marker(MarkerFallback::Root, MarkerFallback::None, 16),
        marker(MarkerFallback::Root, MarkerFallback::None, 16),
        // Child: a variant's object whose marker is missing is not made.
        marker(MarkerFallback::Origin, MarkerFallback::None, 1),
        EFFECT_LOCATION,
        // Sound.
        marker(MarkerFallback::Origin, MarkerFallback::Origin, 1),
        ANTENNA,
        // Cloth.
        marker(MarkerFallback::None, MarkerFallback::None, 10),
    ],
};

/// A dead object changes nothing.
const DEAD_AS_ALIVE: DeadRules = DeadRules { biped_shadow: true, shadow_reach: 1.0, shadow_fade: 1.0, fade_distance: 1.0 };

/// A vehicle without a state: Halo CE's take the first animation of `stand`.
const VEHICLE_STANDS: VehicleRestRule =
    VehicleRestRule { open_by_default: true, opening_clip: false, closing_clip: false, idle_sleeps: false };
/// Halo 2, Halo 3 and ODST.
const VEHICLE_OPENS: VehicleRestRule = VehicleRestRule { opening_clip: true, closing_clip: true, ..VEHICLE_STANDS };
/// Reach on: `idle` is all there is.
const VEHICLE_SLEEPS: VehicleRestRule = VehicleRestRule { open_by_default: false, idle_sleeps: true, ..VEHICLE_STANDS };

/// Sideways rays of Halo CE's elevator machines, the first that hits (MCC
/// 0xB28518).
const HALO1_SIDEWAYS: [[f32; 3]; 4] = [[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, -10.0, 0.0], [0.0, 10.0, 0.0]];

/// Halo 2's, for an object that searches the cardinal directions; the ray down
/// follows them.
const HALO2_SIDEWAYS: [[f32; 3]; 5] = [[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, -10.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, -40.0]];

/// Halo 3's (halo3.dll 0x180F41DD0). The later games have the same table (ODST
/// 0x14138D7D0) and stretch it by the object's radius, 0.05 at least (ODST
/// 0x140B8EBA0).
const HALO3_SIDEWAYS: [[f32; 3]; 9] = [
    [-10.0, 0.0, -5.0],
    [10.0, 0.0, -5.0],
    [0.0, -10.0, -5.0],
    [0.0, 10.0, -5.0],
    [0.0, 0.0, -40.0],
    [-10.0, 0.0, 5.0],
    [10.0, 0.0, 5.0],
    [0.0, -10.0, 5.0],
    [0.0, 10.0, 5.0],
];

/// `lights_prepare_for_object_static` (MCC 0x7FAEE0): the structure 10 units
/// below the middle and four points around it, their mean; where none hits,
/// what the BSP names as its default, else the engine's.
const HALO1_LIGHTING: LightingRules = LightingRules {
    down_ray: 10.0,
    sideways: &HALO1_SIDEWAYS,
    lift: 0.0,
    measured_from: MeasuredFrom::Center,
    order: &[LightSourceStep::Ray, LightSourceStep::Sideways, LightSourceStep::Cluster, LightSourceStep::Default],
    dead_biped_rays: false,
    ceiling_ray: false,
    flying_types: 0,
    rays_meet_objects: false,
    bounce: false,
    authored_probe: false,
    mountain: MountainRule::None,
    blend: LightBlend::AtOnce,
};

const HALO2_LIGHTING: LightingRules = LightingRules {
    sideways: &HALO2_SIDEWAYS,
    order: &[LightSourceStep::Sideways, LightSourceStep::Ray, LightSourceStep::Default],
    rays_meet_objects: true,
    ..HALO1_LIGHTING
};

/// `lights_distant_lighting_at_point_new` (Ares
/// `render_objects_static_lighting.cpp:455`, halo3.dll 0x1803AEC3C). From here
/// on `down_ray` counts in radii of the object, 0.4 at least, and `lift` in
/// radii above its middle.
const HALO3_LIGHTING: LightingRules = LightingRules {
    down_ray: 10.0,
    sideways: &HALO3_SIDEWAYS,
    lift: 1.0,
    measured_from: MeasuredFrom::Center,
    order: &[
        LightSourceStep::Stored,
        LightSourceStep::Ray,
        LightSourceStep::Sideways,
        LightSourceStep::AirProbe,
        LightSourceStep::Sky,
        LightSourceStep::Default,
    ],
    dead_biped_rays: true,
    ceiling_ray: false,
    // By `vehicle_type`: those that fly look down and up.
    flying_types: 0x94,
    rays_meet_objects: true,
    bounce: false,
    authored_probe: false,
    mountain: MountainRule::Halo3,
    blend: LightBlend::Halo3,
};

const ODST_LIGHTING: LightingRules = LightingRules { mountain: MountainRule::Odst, ..HALO3_LIGHTING };

const REACH_LIGHTING: LightingRules = LightingRules {
    dead_biped_rays: false,
    ceiling_ray: true,
    flying_types: 0x2924,
    // haloreach.dll 0x18020C3B8, Sapien 0x14052A320.
    bounce: true,
    mountain: MountainRule::Reach,
    blend: LightBlend::Reach,
    ..HALO3_LIGHTING
};

const HALO4_LIGHTING: LightingRules = LightingRules {
    order: &[LightSourceStep::Ray, LightSourceStep::Sideways, LightSourceStep::AirProbe, LightSourceStep::Default],
    dead_biped_rays: true,
    bounce: false,
    authored_probe: true,
    mountain: MountainRule::None,
    blend: LightBlend::Halo4,
    ..REACH_LIGHTING
};

const H2A_LIGHTING: LightingRules = LightingRules { blend: LightBlend::Halo2A, ..HALO4_LIGHTING };

impl ObjectRules {
    pub const HALO1: Self = Self {
        variants: VariantRule::ByNumber,
        markers: HALO1_MARKERS,
        dead: DEAD_AS_ALIVE,
        vehicles: VEHICLE_STANDS,
        lighting: HALO1_LIGHTING,
        runs_not_placed: true,
        legacy_weapon_ik: true,
        weapon_hand_marker: HandMarkerRule::UnitHands,
        ik_markers_on_weapons: false,
        none_instance_takes_all: false,
    };

    pub const HALO2: Self = Self {
        variants: VariantRule::Weighted,
        markers: HALO2_MARKERS,
        dead: DeadRules { biped_shadow: false, ..DEAD_AS_ALIVE },
        vehicles: VEHICLE_OPENS,
        lighting: HALO2_LIGHTING,
        ..Self::HALO1
    };

    pub const HALO3: Self = Self {
        markers: HALO3_MARKERS,
        dead: DeadRules { biped_shadow: false, fade_distance: 3.125, ..DEAD_AS_ALIVE },
        lighting: HALO3_LIGHTING,
        ..Self::HALO2
    };

    pub const ODST: Self = Self { lighting: ODST_LIGHTING, ..Self::HALO3 };

    pub const REACH: Self = Self {
        variants: VariantRule::ChosenState,
        markers: REACH_MARKERS,
        dead: DeadRules { shadow_reach: 0.3, fade_distance: 1.5, ..DEAD_AS_ALIVE },
        vehicles: VEHICLE_SLEEPS,
        lighting: REACH_LIGHTING,
        weapon_hand_marker: HandMarkerRule::WeaponThenUnit,
        ik_markers_on_weapons: true,
        none_instance_takes_all: true,
        ..Self::HALO3
    };

    pub const HALO4: Self = Self {
        dead: DeadRules { shadow_fade: 3.0, fade_distance: 1.5, ..DEAD_AS_ALIVE },
        lighting: HALO4_LIGHTING,
        legacy_weapon_ik: false,
        ..Self::REACH
    };

    pub const H2A: Self = Self { lighting: H2A_LIGHTING, ..Self::HALO4 };

    /// A game whose objects were not read: names and weights as Halo 3 has
    /// them, and nothing that only one game does.
    pub const PLAIN: Self = Self {
        dead: DEAD_AS_ALIVE,
        vehicles: VEHICLE_STANDS,
        lighting: LightingRules { mountain: MountainRule::None, blend: LightBlend::AtOnce, ..HALO3_LIGHTING },
        ..Self::HALO3
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows stand in the order of [`MarkerUse`]: each reader's own number
    /// of markers tells them apart.
    #[test]
    fn a_marker_row_is_its_readers() {
        let most = |rules: &ObjectRules, use_| rules.markers.of(use_).most;
        assert_eq!([MarkerUse::Trail, MarkerUse::Light, MarkerUse::Flare].map(|use_| most(&ObjectRules::HALO2, use_)), [4, 1, 65]);
        assert_eq!([MarkerUse::Light, MarkerUse::Cloth].map(|use_| most(&ObjectRules::REACH, use_)), [8, 10]);
        for rules in [ObjectRules::HALO1, ObjectRules::HALO2, ObjectRules::HALO3, ObjectRules::REACH] {
            assert_eq!(rules.markers.of(MarkerUse::EffectLocation), EFFECT_LOCATION);
            assert_eq!([MarkerUse::Child, MarkerUse::Sound, MarkerUse::Antenna].map(|use_| most(&rules, use_)), [1; 3]);
        }
    }
}
