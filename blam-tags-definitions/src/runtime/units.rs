//! Units as types, so a value can't be read as another unit than it is:
//! Halo CE's trigger rates are per tick and Halo 3's barrel rates per second,
//! and a simulation that ticks at 30 Hz must not add one to the other.
//!
//! A field gets its unit from its definitions' `:units` markup (`seconds`,
//! `world units per second`…) or, for an `angle`, from how it is stored
//! (radians, whatever the editor shows); runtime fields the markup doesn't
//! cover get theirs by attribute (`#[tag(field = "…", unit = "PerTick")]`).
//! Where games disagree on a field's unit it stays a plain `f32`. A
//! postprocess fills runtime fields but never changes the unit of an
//! authored one: where tool rewrites one in place (Halo CE's projectile
//! velocities ÷ 30), the simulation converts at its tick rate instead.

use blam_tags_core::{TagField, TagFieldMut};

use super::{DecodeContext, EncodeContext, Path, TagDecode, TagEncode};

macro_rules! unit {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Default, PartialEq, PartialOrd)]
        #[repr(transparent)]
        pub struct $name(pub f32);

        impl $name {
            pub fn get(self) -> f32 {
                self.0
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Debug::fmt(&self.0, f)
            }
        }

        impl TagDecode for $name {
            fn decode(field: TagField<'_>, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
                $name(f32::decode(field, member, path, cx))
            }
        }

        impl TagEncode for $name {
            fn encode(&self, field: TagFieldMut<'_>, member: u32, path: &str, cx: &mut EncodeContext) {
                self.0.encode(field, member, path, cx)
            }
        }
    )*};
}

unit! {
    /// A duration in seconds.
    Seconds,
    /// A rate per second (`1 / seconds`): Halo 3 on's runtime rates.
    PerSecond,
    /// A rate per game tick: Halo CE's runtime rates, `(1/30) / seconds`.
    PerTick,
    /// A distance in world units.
    WorldUnits,
    /// A speed in world units per second.
    WorldUnitsPerSecond,
    /// An acceleration in world units per second squared.
    WorldUnitsPerSecondSquared,
    /// A speed in world units per tick.
    WorldUnitsPerTick,
    /// An angle in radians: how every `angle` field is stored.
    Radians,
    /// An angular speed in radians per second.
    RadiansPerSecond,
}

impl Seconds {
    /// The rate that takes this long: `1 / seconds`.
    pub fn rate(self) -> PerSecond {
        PerSecond(1.0 / self.0)
    }
}

impl PerSecond {
    /// The same rate per tick of a simulation running at `ticks_per_second`.
    pub fn per_tick(self, ticks_per_second: f32) -> PerTick {
        PerTick(self.0 / ticks_per_second)
    }
}

impl WorldUnitsPerSecond {
    /// The same speed per tick of a simulation running at `ticks_per_second`.
    pub fn per_tick(self, ticks_per_second: f32) -> WorldUnitsPerTick {
        WorldUnitsPerTick(self.0 / ticks_per_second)
    }
}
