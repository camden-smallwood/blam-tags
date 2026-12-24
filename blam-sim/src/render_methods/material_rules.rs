//! What the games do differently with materials: which stand-in a missing
//! shader or an empty slot draws, which clock animated values run on, and what
//! an animation reads where no object stands behind the draw. A constant for
//! each game ([`GameRules::materials`](crate::game::game_rules::GameRules::materials));
//! nobody else asks which game it is.

use blam_shade::interface::TextureKind;

use crate::render::parameter_animation::Gen3Clock;
use crate::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use crate::tag_files::Tags;

/// The cube Halo 3 to Halo 2 Anniversary draw for an empty cube slot: entry 2
/// of `rasterizer_globals`' default textures (Halo 3 Sapien `0x14081DAE0`).
const DEFAULT_CUBE: &str = r"shaders\default_bitmaps\bitmaps\default_dynamic_cube_map";

/// The shader the loader puts in the place of one that isn't there or can't be
/// read: Halo 2 `0x750EA0`, Halo 3 `0x1408070C0`, ODST `0x140890570`, Reach
/// `0x140B32D20`, Halo 4 `0x140C03F90`. Halo CE's loader (`0x498280`) has none.
const INVALID_SHADER: &str = r"shaders\invalid";

#[derive(Clone, Copy, Debug)]
pub struct MaterialRules {
    /// What a slot draws whose shader is named but can't be loaded. `None`:
    /// nothing but a note. The picture for a missing bitmap is
    /// [`BitmapRules::missing`](crate::bitmaps::bitmap_rules::BitmapRules::missing).
    pub missing_shader: Option<&'static str>,
    /// What a slot of a model or a structure draws that names no `material`, or
    /// one that is not there. Halo 4 (`0x140BFA110`) and Halo 2 Anniversary
    /// (`0x140BF8A50`) see to it when such a tag loads, an empty slot included.
    pub missing_material: Option<&'static str>,
    /// ODST's step on every geometry material (`0x140744030`): a slot that
    /// names the first tag, or none, draws the second, a `shader_black`.
    pub black_shader: Option<(&'static str, &'static str)>,
    pub empty: EmptyMap,
    /// A shader animation whose input is an object function, on a surface
    /// that has no object.
    pub no_object: NoObjectInput,
    /// Which input names run on the clock, and what a copy's number does to
    /// it.
    pub clock: Gen3Clock,
    /// The clock of materials.
    pub time: MaterialTime,
    pub pixel_constants: ConstantPrecision,
    /// Reach brings a shader up to date, lays its `reference` under it and
    /// works out its specular values when it loads.
    pub reach_finish: bool,
}

impl MaterialRules {
    pub const HALO1: Self = Self {
        missing_shader: None,
        missing_material: None,
        black_shader: None,
        empty: EmptyMap { flat: DefaultImage::White, array: DefaultImage::White, cube: None },
        no_object: NoObjectInput::Zero,
        clock: Gen3Clock::IndexShift,
        time: MaterialTime::Running,
        pixel_constants: ConstantPrecision::Float,
        reach_finish: false,
    };
    pub const HALO2: Self = Self {
        missing_shader: Some(INVALID_SHADER),
        empty: EmptyMap { flat: DefaultImage::Black, array: DefaultImage::Black, cube: None },
        pixel_constants: ConstantPrecision::Unorm8,
        ..Self::HALO1
    };
    pub const HALO3: Self = Self {
        missing_shader: Some(INVALID_SHADER),
        missing_material: None,
        black_shader: None,
        empty: EmptyMap { flat: DefaultImage::White, array: DefaultImage::Black, cube: Some(DEFAULT_CUBE) },
        no_object: NoObjectInput::Clock,
        clock: Gen3Clock::IndexShift,
        time: MaterialTime::Ticks,
        pixel_constants: ConstantPrecision::Float,
        reach_finish: false,
    };
    pub const ODST: Self = Self {
        black_shader: Some((r"levels\atlas\shared\default\shaders\z_black", r"rasterizer\black")),
        clock: Gen3Clock::ScaledIndexShift,
        ..Self::HALO3
    };
    pub const REACH: Self = Self {
        clock: Gen3Clock::PeriodicIndexShift,
        time: MaterialTime::Signed7200,
        reach_finish: true,
        ..Self::HALO3
    };
    pub const HALO4: Self = Self { missing_material: Some(r"shaders\missing"), reach_finish: false, ..Self::REACH };
    pub const H2A: Self = Self::HALO4;
    /// A game whose materials were not read: Halo 3's, without stand-ins.
    pub const PLAIN: Self = Self { missing_shader: None, ..Self::HALO3 };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoObjectInput {
    /// Halo 2: a named input reads 0, and so does every range.
    Zero,
    /// Halo 3 to Halo 2 Anniversary: the function runs on the clock, whatever
    /// its input names (Halo 3 Sapien `0x14081E880`, ODST `0x1408A8080`, Reach
    /// `0x140B58EC0`, Halo 4 `0x140C26550`).
    Clock,
}

/// The clock of a game's materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialTime {
    /// Runs between ticks and never comes around: Halo CE (`0x5053B0`), Halo 2.
    Running,
    /// Whole game ticks of 1/60 s, which never come around and stand still in
    /// a pause: Halo 3 (`0x140401C10`), ODST.
    Ticks,
    /// Comes around at 7,200 s to -7,200 s: Reach (`0x140B87330`), Halo 4 and
    /// Halo 2 Anniversary (`0x140C769F0`).
    Signed7200,
}

impl MaterialTime {
    /// Seconds as this game's material functions read them. The one place
    /// that rounds or wraps; everybody else hands on the world's clock. A time
    /// that went through already stays the same.
    pub fn of(self, time: f64) -> f64 {
        match self {
            Self::Running => time,
            Self::Ticks => {
                let rate = f64::from(crate::game::game_rules::MCC_TICK_RATE);
                // A whole number of ticks in seconds can come out a hair low.
                (time * rate + 1e-6).floor() / rate
            }
            Self::Signed7200 => (time + 7200.0).rem_euclid(14400.0) - 7200.0,
        }
    }
}

/// What an empty reference draws. Halo 2: image 0, black, of
/// `rasterizer\default_2d`, `_3d` and `_cube_map` (`0x83CF80`, `0xA7E160`; a
/// light's gel: white). Halo 3 to Halo 2 Anniversary: white for a flat map, a
/// cube of their own, black for an array. Halo 4's Sapien leaves the slot as
/// the draw before set it (`0x140C279A0`), which nobody can copy: ours stays
/// white. Halo CE's stages each name their picture when their shader is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmptyMap {
    pub flat: DefaultImage,
    pub array: DefaultImage,
    /// `None`: `flat` on six faces.
    pub cube: Option<&'static str>,
}

impl EmptyMap {
    /// What stands in an empty slot of this shape.
    pub fn of(&self, kind: TextureKind, tags: &Tags) -> BitmapUse {
        match kind {
            TextureKind::Cube => {
                let own = self.cube.and_then(|name| tags.key((b"bitm", name)).ok()).filter(|key| tags.exists(key));
                own.map_or(BitmapUse::Empty(self.flat), BitmapUse::Tag)
            }
            TextureKind::D2Array => BitmapUse::Empty(self.array),
            TextureKind::D2 | TextureKind::D3 => BitmapUse::Empty(self.flat),
        }
    }
}

/// How the numbers a tag gives a pixel shader reach it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantPrecision {
    Float,
    /// Halo 2: bytes ([`Self::pixel_constant`]). The vertex stage's stay
    /// numbers.
    Unorm8,
}

impl ConstantPrecision {
    /// A pixel constant that came from a tag, as the shader reads it. Halo 2
    /// cuts each to 0..1; one that nothing animates is packed into bytes when
    /// the shader is compiled (`0x83AEA0`), rounded down (`0x5C7A30`), one that
    /// a function moves stays a number (`0xA7FA80`).
    pub fn pixel_constant(self, value: [f32; 4], animated: bool) -> [f32; 4] {
        match self {
            Self::Float => value,
            Self::Unorm8 => value.map(|channel| {
                let cut = channel.clamp(0.0, 1.0);
                if animated { cut } else { (cut * 255.0).floor() / 255.0 }
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Halo 3's materials step with the game tick; a time that is a whole
    /// tick stays, however often it goes through.
    #[test]
    fn halo_3_materials_read_whole_ticks() {
        let ticks = MaterialTime::Ticks;
        assert_eq!(ticks.of(0.0), 0.0);
        assert_eq!(ticks.of(1.0 / 60.0), ticks.of(1.9 / 60.0));
        assert_ne!(ticks.of(1.0 / 60.0), ticks.of(2.1 / 60.0));
        for tick in [1u32, 7, 59, 61, 3_599, 432_001] {
            let time = f64::from(tick) / 60.0;
            assert!((ticks.of(time) - time).abs() < 1e-9, "tick {tick}");
            assert_eq!(ticks.of(ticks.of(time)), ticks.of(time), "tick {tick}");
        }
        assert!((ticks.of(100_000.0) - 100_000.0).abs() < 1e-6, "never comes around");
    }

    /// Reach's and later clocks run to 7,200 s and go on at -7,200 s. The
    /// control: Halo CE's and Halo 2's run on.
    #[test]
    fn later_materials_come_around_at_two_hours() {
        let signed = MaterialTime::Signed7200;
        assert_eq!(signed.of(7199.5), 7199.5);
        assert_eq!(signed.of(7200.0), -7200.0);
        assert_eq!(signed.of(14_400.25), 0.25);
        assert_eq!(signed.of(signed.of(9000.0)), signed.of(9000.0));
        assert_eq!(MaterialTime::Running.of(14_400.25), 14_400.25);
    }

    /// Halo 2's pixel constants: the Covenant wall panel's reflection at 35
    /// times is 1. The controls: a moving one keeps its fraction, and the
    /// other games' stay as they are.
    #[test]
    fn halo_2_cuts_pixel_constants_to_bytes() {
        let bytes = MaterialRules::HALO2.pixel_constants;
        assert_eq!(bytes.pixel_constant([35.0, -1.0, 0.5, 1.0], false), [1.0, 0.0, 127.0 / 255.0, 1.0]);
        assert_eq!(bytes.pixel_constant([35.0, -1.0, 0.5, 1.0], true), [1.0, 0.0, 0.5, 1.0]);
        assert_eq!(MaterialRules::HALO3.pixel_constants.pixel_constant([35.0; 4], false), [35.0; 4]);
    }
}
