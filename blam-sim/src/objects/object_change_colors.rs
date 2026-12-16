//! A placed object's change colours: the placement's own, else its
//! definition's initial permutations (`object_set_initial_change_colors`,
//! Ares `objects.cpp:5989`). Halo 2's picker is
//! [`object_change_colors_halo2`](super::object_change_colors_halo2).

use crate::objects::object_definitions::{Halo3ObjectDefinition, InitialPermutation};
use crate::scenario::scenario::Placement;

/// The colours of `active change colors`, else the definition's
/// ([`definition_change_colors`]) picked by the placement's position (its
/// relative position: a placement's stored position, in its parent's space
/// when it has one).
pub fn object_change_colors(p: &Placement, definition: Option<&Halo3ObjectDefinition>, variant: &str) -> [[f32; 3]; 4] {
    if let Some(colors) = &p.change_colors {
        return colors.map(|c| [c.red, c.green, c.blue]);
    }
    definition_change_colors(definition, variant, Some(p.position.to_array()))
}

/// Per change colour of `definition`, the initial permutation that fits
/// `variant` (an empty name, or the variant's): with a
/// [`Halo3ObjectDefinition::seeded_change_colors`] definition and a
/// `position`, as the game picks ([`seeded_change_color`]); else the first
/// fitting one's lower bound. White without one.
pub fn definition_change_colors(definition: Option<&Halo3ObjectDefinition>, variant: &str, position: Option<[f32; 3]>) -> [[f32; 3]; 4] {
    let mut out = [[1.0; 3]; 4];
    if let Some(definition) = definition {
        for (channel, (slot, permutations)) in out.iter_mut().zip(&definition.change_colors).enumerate() {
            let seeded = position.filter(|_| definition.seeded_change_colors);
            if let Some(position) = seeded {
                *slot = seeded_change_color(permutations, variant, position, channel);
            } else if let Some(fit) = permutations.iter().find(|e| e.variant.is_empty() || e.variant == variant) {
                *slot = fit.lower;
            }
        }
    }
    out
}

/// Halo 3's `object_set_initial_change_colors` for change colour `channel`
/// (MCC halo3_sapien `0x140954B90`, Ares `objects.cpp:5989`): two values
/// from the object's relative position, `fract(|x·315.89313 + y·587.12946 +
/// z·744.12415 + channel·431.12894|)` and `fract(|channel·0.71211 + y|)`;
/// the first, times the fitting permutations' weight sum, picks the first
/// whose running weight reaches it (else the last that fits); the second
/// places the colour between its bounds in HSV (`rgb_colors_interpolate`
/// with flags 1, `0x1403E89E0`). Clamped to [0, 1]; white when nothing fits
/// or the weights sum to zero.
pub fn seeded_change_color(permutations: &[InitialPermutation], variant: &str, [x, y, z]: [f32; 3], channel: usize) -> [f32; 3] {
    let index = channel as f32;
    let pick = (x * 315.893_13 + y * 587.129_46 + z * 744.124_15 + index * 431.128_94).abs() % 1.0;
    let between = (index * 0.712_11 + y).abs() % 1.0;
    let fits = |e: &&InitialPermutation| e.variant.is_empty() || e.variant == variant;
    let total: f32 = permutations.iter().filter(fits).map(|e| e.weight).sum();
    let last = permutations.iter().filter(fits).count();
    if last == 0 || total <= 0.0 {
        return [1.0; 3];
    }
    let target = pick * total;
    let mut running = 0.0;
    let chosen = permutations.iter().filter(fits).enumerate().find(|(at, e)| {
        running += e.weight;
        *at + 1 == last || running >= target
    });
    let Some((_, chosen)) = chosen else { return [1.0; 3] };
    let color = crate::objects::object_change_colors_halo2::rgb_colors_interpolate(chosen.lower, chosen.upper, between, true, false);
    color.map(|c| c.clamp(0.0, 1.0))
}
