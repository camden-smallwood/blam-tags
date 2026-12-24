//! Halo CE's active camouflage: what `globals\globals`' `rasterizer data[0]`
//! gives every object's camo (`rasterizer_active_camouflage_draw`). The pass
//! the kit's shader draws it with is the renderer's.

use blam_tags::TagLoadError;

use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// How much a camouflage bends and how it tints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeCamoLook {
    /// Pixels.
    pub refraction: f32,
    pub falloff: f32,
    pub tint: [f32; 3],
}

/// `rasterizer data[0]`'s active camouflage settings: a form of the `globals`
/// tag.
#[derive(Debug, Clone, PartialEq)]
pub struct CeActiveCamo {
    /// `tint edge density`: the shader's `T0_P1` entry rather than `T0_P0`.
    pub tint_edge_density: bool,
    /// `refraction amount`.
    pub refraction: f32,
    /// `distance falloff`.
    pub falloff: f32,
    /// `tint color`.
    pub tint: [f32; 3],
    /// The `hyper-stealth` set: refraction, distance falloff and tint color.
    pub hyper_stealth: CeCamoLook,
    /// `active camouflage distortion`.
    pub distortion: Option<String>,
}

impl CeActiveCamo {
    /// The look of a camouflage that is `hyper_stealth` of the way to the
    /// hyper-stealth set (`rasterizer_active_camouflage_draw`, MCC Sapien
    /// 0x62E850 to 0x62E95E): each value of the first set times `1 -
    /// hyper_stealth` plus that of the second times `hyper_stealth`. The game
    /// takes the camouflaged unit's [`CeUnitCamo::hyper_stealth`] (+364h,
    /// 0x5E754F), or 0.7 while a multiplayer game variant has flag 0x80000
    /// (0x4F97A0).
    pub fn look(&self, hyper_stealth: f32) -> CeCamoLook {
        let mix = |own: f32, hyper: f32| own * (1.0 - hyper_stealth) + hyper * hyper_stealth;
        let hyper = &self.hyper_stealth;
        CeCamoLook {
            refraction: mix(self.refraction, hyper.refraction),
            falloff: mix(self.falloff, hyper.falloff),
            tint: std::array::from_fn(|at| mix(self.tint[at], hyper.tint[at])),
        }
    }
}

/// A Halo CE unit's camouflage as its update moves it, one tick at a time
/// (MCC Sapien `unit_update`, 0x548362 to 0x548493).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CeUnitCamo {
    /// How camouflaged the unit is (+360h), 0 to 1.
    pub amount: f32,
    /// How far its look has gone to the hyper-stealth set (+364h), 0 to 1:
    /// the weight [`CeActiveCamo::look`] takes.
    pub hyper_stealth: f32,
}

/// What the unit's flags (+1D4h) ask of its camouflage in a tick.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CeCamoAsked {
    /// Flag 2: the camouflage is on.
    pub active: bool,
    /// Flag 4: it was given while it was already on. Only the cheats set it
    /// (`cheat_active_camouflage` 0x55FAA5, `cheat_active_camouflage_local_player`
    /// 0x55FB1E): with flag 2 already set they add flag 4.
    pub again: bool,
    /// The held weapon's `active camo regrowth rate` (tag +4D0h) where it is
    /// not 0, taken while a game engine runs and the unit has fired since it
    /// was in full (+406h is 1, set by the weapon's `active camo ding`,
    /// 0x5ED3BC).
    pub regrowth: Option<f32>,
}

impl CeUnitCamo {
    /// What the amount gains or loses in a tick without a regrowth rate
    /// (0x9DF6DC).
    pub const RATE: f32 = 1.0 / 120.0;
    /// What the hyper-stealth weight gains or loses in a tick (0x9DF6EC).
    pub const HYPER_STEALTH_RATE: f32 = 1.0 / 90.0;

    /// One tick: the amount grows while the camouflage is on and fades while it
    /// is off (0x5483E6 to 0x548442); the hyper-stealth weight grows while it
    /// was given again and fades otherwise (0x54844C to 0x548493). Both stay
    /// in 0 to 1.
    pub fn step(&mut self, asked: CeCamoAsked) {
        self.amount = if asked.active {
            (self.amount + asked.regrowth.unwrap_or(Self::RATE)).min(1.0)
        } else {
            (self.amount - Self::RATE).max(0.0)
        };
        self.hyper_stealth = if asked.again {
            (self.hyper_stealth + Self::HYPER_STEALTH_RATE).min(1.0)
        } else {
            (self.hyper_stealth - Self::HYPER_STEALTH_RATE).max(0.0)
        };
    }
}

impl RuntimeTag for CeActiveCamo {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let globals = cx.own()?;
        let root = globals.root();
        let Some(data) = root.elements("rasterizer data").into_iter().next() else {
            return Err(TagLoadError::NotUsable {
                file: format!("{}.globals", cx.key().name),
                why: "it has no rasterizer data, which holds the active camouflage".into(),
            });
        };
        Ok(Self {
            tint_edge_density: data.has_flag("flags", "tint edge density"),
            refraction: data.real("refraction amount"),
            falloff: data.real("distance falloff"),
            tint: data.rgb("tint color"),
            hyper_stealth: CeCamoLook {
                refraction: data.real("hyper-stealth refraction"),
                falloff: data.real("hyper-stealth distance falloff"),
                tint: data.rgb("hyper-stealth tint color"),
            },
            distortion: data.reference("active camouflage distortion").map(|bitmap| bitmap.name.to_owned()),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.distortion.as_ref().map_or(0, String::capacity)
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hyper-stealth set is mixed in by its weight, and none of it at 0.
    #[test]
    fn the_hyper_stealth_set_is_mixed_in_by_its_weight() {
        let camo = CeActiveCamo {
            tint_edge_density: false,
            refraction: 2.0,
            falloff: 4.0,
            tint: [1.0, 0.0, 0.5],
            hyper_stealth: CeCamoLook { refraction: 12.0, falloff: 0.0, tint: [0.0, 1.0, 0.5] },
            distortion: None,
        };
        assert_eq!(camo.look(0.0), CeCamoLook { refraction: 2.0, falloff: 4.0, tint: [1.0, 0.0, 0.5] });
        assert_eq!(camo.look(1.0), camo.hyper_stealth);
        let look = camo.look(0.7);
        assert!((look.refraction - 9.0).abs() < 1e-5 && (look.falloff - 1.2).abs() < 1e-5);
        assert!((look.tint[0] - 0.3).abs() < 1e-5 && (look.tint[1] - 0.7).abs() < 1e-5);
    }

    /// The hyper-stealth weight takes 90 ticks to come in full while the
    /// camouflage is given again, and as long to go; the amount takes 120.
    #[test]
    fn a_units_hyper_stealth_weight_comes_and_goes_by_the_tick() {
        let mut camo = CeUnitCamo::default();
        let twice = CeCamoAsked { active: true, again: true, regrowth: None };
        for _ in 0..45 {
            camo.step(twice);
        }
        assert!((camo.hyper_stealth - 0.5).abs() < 1e-4 && (camo.amount - 0.375).abs() < 1e-4, "{camo:?}");
        for _ in 0..200 {
            camo.step(twice);
        }
        assert_eq!(camo, CeUnitCamo { amount: 1.0, hyper_stealth: 1.0 });
        let once = CeCamoAsked { again: false, ..twice };
        for _ in 0..45 {
            camo.step(once);
        }
        assert!((camo.hyper_stealth - 0.5).abs() < 1e-4, "it fades once given only once: {camo:?}");
        assert_eq!(camo.amount, 1.0);
        camo.step(CeCamoAsked { active: true, again: false, regrowth: Some(0.5) });
        assert_eq!(camo.amount, 1.0, "never more than in full");
        for _ in 0..200 {
            camo.step(CeCamoAsked::default());
        }
        assert_eq!(camo, CeUnitCamo::default());
    }
}
