//! Which objects a shield impact of Halo 3 or ODST is drawn on. What it is
//! drawn with is [`shield_quantities`], and the sphere it takes is the one of
//! the object's whole family, which the object's row has.

use blam_tags::TagStruct;

use crate::objects::object_functions::names::FunctionsAt;
use crate::objects::object_placement::ObjectType;
use crate::render::render_shield_reach::shield_quantities;

/// The object functions behind the shield's two quantities.
pub const SHIELD_DAMAGE: &str = "current_shield_damage";

pub const OVERSHIELD: &str = "object_overshield_amount";

/// What one definition says of its shield impact.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShieldImpactRule {
    /// A biped, vehicle or giant (`_object_mask_unit`). No other object keeps
    /// the two quantities (`render_object_get_object_values`, halo3.dll
    /// 0x1805757F0).
    pub unit: bool,
    /// The model's flag `has shield impact effect`: damage shows, not only an
    /// overshield.
    pub impact_effect: bool,
}

impl ShieldImpactRule {
    /// `model`: the root struct of the object's `.model`.
    pub fn read(kind: ObjectType, model: Option<&TagStruct<'_>>) -> Self {
        Self {
            unit: matches!(kind, ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant),
            impact_effect: model.is_some_and(|model| model.has_flag("flags", "has shield impact effect")),
        }
    }

    /// `shield_dynamic_quantities` of an object with these `functions` at
    /// `time`; `None` where nothing is drawn.
    pub fn quantities(self, functions: FunctionsAt<'_>, time: f64) -> Option<[f32; 4]> {
        if self.unit { shield_quantities(self.impact_effect, functions, time) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::names::FunctionName;

    /// Damage shows on a unit whose model asks for it, an overshield on every
    /// unit, and neither on anything else.
    #[test]
    fn a_shield_shows_on_units() {
        let (damage, overshield) = ([(FunctionName::of(SHIELD_DAMAGE), 0.5)], [(FunctionName::of(OVERSHIELD), 5.0)]);
        let shows = |kind, impact_effect, values: &[(FunctionName, f32)]| {
            let rule = ShieldImpactRule { impact_effect, ..ShieldImpactRule::read(kind, None) };
            rule.quantities(FunctionsAt::fixed(values), 2.0).is_some()
        };
        assert!(shows(ObjectType::Biped, true, &damage));
        assert!(!shows(ObjectType::Biped, false, &damage));
        assert!(shows(ObjectType::Vehicle, false, &overshield));
        assert!(!shows(ObjectType::Crate, true, &damage));
        assert!(!shows(ObjectType::Crate, true, &overshield));
        assert!(!shows(ObjectType::Giant, true, &[]));
    }
}
