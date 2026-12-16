//! Reach's runtime decals where they differ from Halo 3's
//! ([`structure_runtime_decals`](crate::structures::structure_runtime_decals)):
//! which write the specular mask.

use crate::structures::structure_runtime_decals::RuntimeDecalInputs;

/// Reach's rule for which pre-lighting decals write the albedo target's
/// alpha (the specular mask), applied to `systems` before Halo 3's decal
/// layer reads `specular_modulate`. Halo 3 writes it for every decal whose
/// `specular` option is `modulate` (Ares `effects/decals.cpp`
/// `c_decal::render`). Reach's decal postprocess (M `0x1407F3870`) keeps
/// `real_alpha_to_pixel32(clamp(specular_multiplier, 0, 1))` (1 for
/// `leave`), and `c_decal::render_core` (M `0x1404C2660`) writes only the
/// colour when that is `0xFF000000`, else all four channels with the
/// alpha to the constant: a `modulate` decal whose multiplier is 1
/// leaves the specular mask alone. Without the rule such a decal
/// (m10's `scorch_1`: multiply, `modulate`, its multiplier a constant
/// 1) set the mask across its whole quad, a darker rectangle where the
///    lit pass reads it.
pub fn reach_decal_specular_writes(systems: &mut RuntimeDecalInputs) {
    for system in systems.systems.values_mut() {
        for decal in &mut system.decals {
            // `(int)(m · 255) << 24` against `0xFF000000`: the byte, truncated.
            let byte = (decal.specular_multiplier.clamp(0.0, 1.0) * 255.0) as u32;
            decal.specular_modulate &= byte != 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::structure_runtime_decals::{DecalDefinition, DecalSystemDefinition};

    /// Reach's specular rule (`reach_decal_specular_writes`): a `modulate`
    /// decal whose multiplier is 1 writes colour alone, one below 1 (and
    /// one truncating below 255) still writes the mask, a `leave` decal
    /// never. Control: Halo 3's rule, the option alone, has all three
    /// `modulate` decals write it.
    #[test]
    fn a_reach_decal_with_multiplier_one_leaves_the_specular_mask() {
        let decal = |modulate: bool, multiplier: f32| DecalDefinition { specular_modulate: modulate, specular_multiplier: multiplier, ..DecalDefinition::default() };
        let system = DecalSystemDefinition { decals: vec![decal(true, 1.0), decal(true, 0.5), decal(true, 0.999), decal(false, 0.5)], ..DecalSystemDefinition::default() };
        let mut systems = RuntimeDecalInputs::default();
        systems.systems.insert("scorch".to_owned(), system);
        let halo3: Vec<bool> = systems.systems["scorch"].decals.iter().map(|d| d.specular_modulate).collect();
        assert_eq!(halo3, [true, true, true, false], "control: the option alone");
        reach_decal_specular_writes(&mut systems);
        let reach: Vec<bool> = systems.systems["scorch"].decals.iter().map(|d| d.specular_modulate).collect();
        assert_eq!(reach, [false, true, true, false]);
    }
}
