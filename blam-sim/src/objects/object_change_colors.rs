//! Objects' change colours: the four colours an object's shaders read
//! as `OBJECT change color primary … quaternary`, chosen when the object is
//! created and then worked by its change colour functions (MCC
//! `halo2_tag_test.exe`, `objects\objects.cpp`; read for package W9b).
//!
//! [`choose_change_colors`] is `object_choose_change_colors` (M `0x8758A0`,
//! called from `object_new` with the placement's override mask and colours):
//! per change colour `i` of the definition's `change colors`,
//!
//! 1. an override bit set: the placement's colour;
//! 2. else white (`M 0xBAA154` = (1, 1, 1)) and, when the colour has
//!    initial permutations, a pick: the permutations that fit the object's
//!    variant (`variant name` empty, or the name of the variant the object
//!    chose; an object with no variant takes only the unnamed ones); their
//!    weights summed; `r₁ = frac(|x·315.89313 + y·587.12946 + z·744.12415 +
//!    i·431.12894|)` of the object's origin, and the first fitting
//!    permutation whose running weight reaches `r₁·sum` (or the last fitting
//!    one); the colour between its bounds at `r₂ = frac(|i·0.71211 (0.71210998) +
//!    y|)`, interpolated in HSV the short way round (`rgb_colors_interpolate`
//!    M `0x4B80C0` with flag 1);
//! 3. clamped to 0..1, and copied as the object's current colour too.
//!
//! Halo 3 picks the same way (MCC Sapien `0x140954B90`, Ares
//! `objects.cpp:5989` `object_set_initial_change_colors`): one implementation
//! for both, [`initial_change_color`] (`recheck-2026-12-14/ida_change_colors.md`:
//! the same constants, matching and tag postprocess). Halo 3's placements
//! read it through [`object_change_colors`] and [`definition_change_colors`].
//!
//! [`compute_change_colors`] is `object_compute_change_colors` (M
//! `0x86A0A0`, at creation and every update): the current colour starts
//! from the chosen one; each change colour function with a `scale by`
//! moves it to the colour between the function's bounds at that function
//! value (0 when the object has no such function), with the function's
//! `scale flags` (`blend in hsv`, `more colors`); then each with a `darken
//! by` multiplies it by that value; then it is clamped. The game runs this
//! only when the definition's runtime flag (object +28 bit 0) is set; the
//! tool's postprocess that sets it was not read, so here it runs whenever a
//! colour has functions (`[inferred]`; with no functions it is a copy).
//!
//! The kit's tags store `weight` 0 for every permutation of a colour (the
//! elite's 19); `object_postprocess` shares such a block out evenly (the
//! object preview's reading, `functions/change_colors.rs`), so all-zero
//! weights count as 1 each here.

use blam_tags::TagStruct;

use crate::geometry::geometry_sampling::{object_struct, read_tag};
use crate::objects::object_definitions::{Halo3ObjectDefinition, InitialPermutation};
use crate::scenario::scenario::Placement;
use crate::tag_files::{BackendTags, TagRef};

/// Halo 3's placements (Ares `objects.cpp:5989`): the colours of `active
/// change colors`, else the definition's ([`definition_change_colors`])
/// picked by the placement's position (its relative position: a placement's
/// stored position, in its parent's space when it has one).
pub fn object_change_colors(p: &Placement, definition: Option<&Halo3ObjectDefinition>, variant: &str) -> [[f32; 3]; 4] {
    if let Some(colors) = &p.change_colors {
        return colors.map(|c| [c.red, c.green, c.blue]);
    }
    definition_change_colors(definition, variant, Some(p.position.to_array()))
}

/// Per change colour of `definition`, the initial permutation that fits
/// `variant` (an empty name, or the variant's; an empty `variant` is no
/// variant): with a [`Halo3ObjectDefinition::seeded_change_colors`]
/// definition and a `position`, as the game picks
/// ([`initial_change_color`]); else the first fitting one's lower bound (a
/// stand-in: the game always picks). White without one.
pub fn definition_change_colors(definition: Option<&Halo3ObjectDefinition>, variant: &str, position: Option<[f32; 3]>) -> [[f32; 3]; 4] {
    let mut out = [[1.0; 3]; 4];
    if let Some(definition) = definition {
        for (channel, (slot, permutations)) in out.iter_mut().zip(&definition.change_colors).enumerate() {
            let seeded = position.filter(|_| definition.seeded_change_colors);
            if let Some(position) = seeded {
                *slot = initial_change_color(permutations, Some(variant).filter(|v| !v.is_empty()), position, channel);
            } else if let Some(fit) = permutations.iter().find(|e| e.variant.is_empty() || e.variant == variant) {
                *slot = fit.lower;
            }
        }
    }
    out
}

/// One change colour function (40 bytes in the tag).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChangeColorFunction {
    /// `scale flags` bit 0: interpolate in HSV.
    pub blend_in_hsv: bool,
    /// `scale flags` bit 1: in HSV, the long way round the hue circle.
    pub more_colors: bool,
    pub lower: [f32; 3],
    pub upper: [f32; 3],
    /// The object function that darkens the colour, if any.
    pub darken_by: Option<String>,
    /// The object function that picks the colour between the bounds.
    pub scale_by: Option<String>,
}

/// One element of the definition's `change colors`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChangeColorDefinition {
    pub permutations: Vec<InitialPermutation>,
    pub functions: Vec<ChangeColorFunction>,
}

/// What an object definition gives its change colours: the definition's
/// `change colors` (at most four are used), its `default model variant` and
/// the variant names its model declares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2ChangeColors {
    pub colors: Vec<ChangeColorDefinition>,
    pub default_variant: Option<String>,
    pub model_variants: Vec<String>,
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

fn block<'a>(s: &TagStruct<'a>, name: &str) -> Vec<TagStruct<'a>> {
    s.field(name).and_then(|f| f.as_block()).map(|b| b.iter().collect()).unwrap_or_default()
}

/// The field whose clean name is `name` (the tag spells `variant name` with
/// its explanation after `#`).
fn string_id_ci(s: &TagStruct<'_>, name: &str) -> Option<String> {
    match s.field_ci(name)?.value()? {
        blam_tags::tag_files::tag_fields::TagFieldData::StringId(sid) | blam_tags::tag_files::tag_fields::TagFieldData::OldStringId(sid) => Some(sid.string).filter(|v| !v.is_empty()),
        _ => None,
    }
}

impl Halo2ChangeColors {
    /// The `change colors` of an object definition's root struct (the
    /// object struct is found through `unit`, `item` and so on).
    pub fn from_definition(root: TagStruct<'_>) -> Halo2ChangeColors {
        let Some(object) = object_struct(root, 0) else { return Halo2ChangeColors::default() };
        let colors = block(&object, "change colors")
            .iter()
            .map(|color| ChangeColorDefinition {
                permutations: block(color, "initial permutations")
                    .iter()
                    .map(|p| InitialPermutation {
                        weight: p.read_real("weight").unwrap_or(0.0),
                        lower: rgb(p, "color lower bound"),
                        upper: rgb(p, "color upper bound"),
                        variant: string_id_ci(p, "variant name").unwrap_or_default(),
                    })
                    .collect(),
                functions: block(color, "functions")
                    .iter()
                    .map(|f| {
                        let flags = f.read_flag_names("scale flags").unwrap_or_default();
                        ChangeColorFunction {
                            blend_in_hsv: flags.iter().any(|(bit, _)| *bit == 0),
                            more_colors: flags.iter().any(|(bit, _)| *bit == 1),
                            lower: rgb(f, "color lower bound"),
                            upper: rgb(f, "color upper bound"),
                            darken_by: string_id_ci(f, "darken by"),
                            scale_by: string_id_ci(f, "scale by"),
                        }
                    })
                    .collect(),
            })
            .collect();
        Halo2ChangeColors { colors, default_variant: object.read_string_id("default model variant"), model_variants: Vec::new() }
    }

    /// The variant `object_choose_variant` settles on: the placement's name
    /// when the model declares it, else the definition's default when it
    /// does, else none (variant index `0xFF`).
    pub fn variant<'a>(&'a self, placement: Option<&'a str>) -> Option<&'a str> {
        let known = |name: &str| self.model_variants.iter().any(|v| v.eq_ignore_ascii_case(name));
        placement.filter(|name| known(name)).or_else(|| self.default_variant.as_deref().filter(|name| known(name)))
    }

    /// Whether any colour has functions (the compute step does anything).
    pub fn has_functions(&self) -> bool {
        self.colors.iter().any(|c| !c.functions.is_empty())
    }
}

/// The definition `r`'s change colours, with its model's variant names.
pub fn halo2_change_colors_load(p: &BackendTags, r: &TagRef, warnings: &mut Vec<String>) -> Option<Halo2ChangeColors> {
    let tag = read_tag(p, r, warnings)?;
    let mut out = Halo2ChangeColors::from_definition(tag.root());
    let model = object_struct(tag.root(), 0).and_then(|o| crate::structures::structures::tag_ref_field(&o, "model"));
    if let Some(model) = model.and_then(|m| read_tag(p, &m, warnings)) {
        out.model_variants = block(&model.root(), "variants").iter().filter_map(|v| v.read_string_id("name")).collect();
    }
    Some(out)
}

/// `rgb_to_hsv` (M `0x4B7F40`): hue in 0..1.
pub fn rgb_to_hsv(c: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = c;
    let max = r.max(g.max(b));
    let min = r.min(g.min(b));
    let delta = max - min;
    let s = if max == 0.0 { 0.0 } else { delta / max };
    if s == 0.0 {
        return [0.0, 0.0, max];
    }
    let h = if r == max {
        (g - b) / delta
    } else if g == max {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    } / 6.0;
    [if h < 0.0 { h + 1.0 } else { h }, s, max]
}

/// `hsv_to_rgb` (M `0x4B7BE0`).
pub fn hsv_to_rgb(c: [f32; 3]) -> [f32; 3] {
    let [h, s, v] = c;
    if s == 0.0 {
        return [v; 3];
    }
    let h6 = h * 6.0;
    let mut sector = h6 as i32 - 1;
    if (h6 as i32) as f32 <= h6 {
        sector = h6 as i32;
    }
    let f = h6 - sector as f32;
    let p = (1.0 - s) * v;
    let q = (1.0 - s * f) * v;
    let t = (1.0 - (1.0 - f) * s) * v;
    match sector {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// `rgb_colors_interpolate` (M `0x4B80C0`): `lower` to `upper` by `t`; in
/// HSV when `hsv`, the hue the short way round unless `more_colors`.
pub fn rgb_colors_interpolate(lower: [f32; 3], upper: [f32; 3], t: f32, hsv: bool, more_colors: bool) -> [f32; 3] {
    let u = 1.0 - t;
    if !hsv {
        return std::array::from_fn(|k| lower[k] * u + upper[k] * t);
    }
    let a = rgb_to_hsv(lower);
    let b = rgb_to_hsv(upper);
    let (mut ha, mut hb) = (a[0], b[0]);
    if ((ha - hb).abs() > 0.5) != more_colors {
        if hb <= ha {
            hb += 1.0;
        } else {
            ha += 1.0;
        }
    }
    let mut h = ha * u + hb * t;
    if h > 1.0 {
        h -= 1.0;
    }
    hsv_to_rgb([h, a[1] * u + b[1] * t, a[2] * u + b[2] * t])
}

fn clamp01(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| if v >= 0.0 { v.min(1.0) } else { 0.0 })
}

fn frac_abs(v: f32) -> f32 {
    v.abs() % 1.0
}

/// `object_set_initial_change_colors` / `object_choose_change_colors` for
/// change colour `index` with no override (module doc, step 2): the
/// permutation of `permutations` that fits `variant` picked by the object's
/// relative position `origin`, between its bounds in HSV, clamped; white when
/// there is none, or nothing fits. The weights are read as the object group's
/// postprocess leaves them (H2 `0x8DDEA0`, H3 `0x1409AB180`): at or below 0
/// they are 0, and all are 1 when none is above 0.
pub fn initial_change_color(permutations: &[InitialPermutation], variant: Option<&str>, origin: [f32; 3], index: usize) -> [f32; 3] {
    let [x, y, z] = origin;
    let mut chosen = [1.0; 3];
    if !permutations.is_empty() {
        let index = index as f32;
        let r1 = frac_abs(x * 315.89313 + y * 587.12946 + z * 744.12415 + index * 431.12894);
        let r2 = frac_abs(index * 0.71211 + y);
        let unweighted = permutations.iter().all(|p| p.weight <= 0.0);
        let weight = |p: &InitialPermutation| if unweighted { 1.0 } else { p.weight.max(0.0) };
        let fits = |p: &InitialPermutation| p.variant.is_empty() || variant.is_some_and(|v| same_string_id(&p.variant, v));
        let fitting: Vec<&InitialPermutation> = permutations.iter().filter(|p| fits(p)).collect();
        let sum: f32 = fitting.iter().map(|p| weight(p)).sum();
        if !fitting.is_empty() && sum > 0.0 {
            let target = r1 * sum;
            let mut running = 0.0;
            let last = fitting.len() - 1;
            for (k, p) in fitting.iter().enumerate() {
                running += weight(p);
                if k == last || running >= target {
                    chosen = rgb_colors_interpolate(p.lower, p.upper, r2, true, false);
                    break;
                }
            }
        }
    }
    clamp01(chosen)
}

/// `object_choose_change_colors` (module doc) for an object at `origin`
/// whose variant is `variant`, with the placement's `override_mask` bits and
/// `overrides` colours.
pub fn choose_change_colors(definition: &Halo2ChangeColors, origin: [f32; 3], variant: Option<&str>, override_mask: u8, overrides: &[[f32; 3]; 4]) -> [[f32; 3]; 4] {
    let mut out = [[1.0; 3]; 4];
    for (i, color) in definition.colors.iter().take(4).enumerate() {
        if override_mask & (1 << i) != 0 {
            out[i] = clamp01(overrides[i]);
            continue;
        }
        out[i] = initial_change_color(&color.permutations, variant, origin, i);
    }
    out
}

/// Whether two names make the same string id: ids are interned after
/// lowercasing A–Z and turning `' '` and `'-'` into `'_'` (H2 `0x45D8E0`, H3
/// `0x1403E4670`, Ares `string_id_convert_static_string`).
fn same_string_id(a: &str, b: &str) -> bool {
    let fold = |c: u8| match c {
        b' ' | b'-' => b'_',
        c => c.to_ascii_lowercase(),
    };
    a.len() == b.len() && a.bytes().zip(b.bytes()).all(|(x, y)| fold(x) == fold(y))
}

/// `object_compute_change_colors` (module doc): `chosen` worked by the
/// colours' functions, `value` the object's function values (`None`: the
/// object has no such function, read as 0).
pub fn compute_change_colors(definition: &Halo2ChangeColors, chosen: &[[f32; 3]; 4], value: &dyn Fn(&str) -> Option<f32>) -> [[f32; 3]; 4] {
    let mut out = *chosen;
    if !definition.has_functions() {
        return out;
    }
    for (i, color) in definition.colors.iter().take(4).enumerate() {
        let mut c = chosen[i];
        for f in &color.functions {
            if let Some(name) = &f.scale_by {
                let t = value(name).unwrap_or(0.0);
                c = rgb_colors_interpolate(f.lower, f.upper, t, f.blend_in_hsv, f.more_colors);
            }
        }
        for f in &color.functions {
            if let Some(name) = &f.darken_by {
                let k = value(name).unwrap_or(0.0);
                c = c.map(|v| v * k);
            }
        }
        out[i] = clamp01(c);
    }
    out
}

/// A placement's change colour overrides as `object_new` hands them to
/// `object_choose_change_colors`: the mask of `active change colors` and the
/// colours. The scenario reader keeps the colours with white where a bit is
/// clear and drops the mask, so a white slot is read as a clear bit
/// (`[inferred]`: a placement that sets a bit and stores pure white then
/// picks; the reader's mask is requested in notes-w9b.md).
pub fn placement_change_colors(colors: Option<&[blam_tags::math::RealRgbColor; 4]>) -> (u8, [[f32; 3]; 4]) {
    let Some(colors) = colors else { return (0, [[1.0; 3]; 4]) };
    let overrides = colors.map(|c| [c.red, c.green, c.blue]);
    let mask = overrides.iter().enumerate().filter(|(_, c)| **c != [1.0; 3]).fold(0u8, |m, (i, _)| m | (1 << i));
    (mask, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn permutation(weight: f32, color: [f32; 3], variant: &str) -> InitialPermutation {
        InitialPermutation { weight, lower: color, upper: color, variant: variant.to_owned() }
    }

    fn pick(permutations: Vec<InitialPermutation>, variant: Option<&str>) -> [f32; 3] {
        let definition = Halo2ChangeColors { colors: vec![ChangeColorDefinition { permutations, functions: Vec::new() }], ..Default::default() };
        choose_change_colors(&definition, [0.0, 0.0, 0.0], variant, 0, &[[0.0; 3]; 4])[0]
    }

    /// At the origin, colour 0's draw is 0: the first fitting entry whose
    /// running weight reaches 0 wins.
    #[test]
    fn a_negative_weight_counts_as_zero_beside_a_positive_one() {
        // raw, -1 + 1 = 0 would fail the `sum > 0` guard and give white
        let red = [1.0, 0.0, 0.0];
        assert_eq!(pick(vec![permutation(-1.0, [0.0, 1.0, 0.0], ""), permutation(1.0, red, "")], None), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn all_zero_weights_pick_evenly_rather_than_white() {
        assert_eq!(pick(vec![permutation(0.0, [0.0, 0.0, 1.0], "")], None), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn variant_names_compare_as_string_ids() {
        let blue = [0.0, 0.0, 1.0];
        assert_eq!(pick(vec![permutation(1.0, blue, "Blue Team")], Some("blue_team")), blue);
        assert_eq!(pick(vec![permutation(1.0, blue, "blue-team")], Some("BLUE TEAM")), blue);
        assert_eq!(pick(vec![permutation(1.0, blue, "red_team")], Some("blue_team")), [1.0; 3]);
    }

    /// A placement's colours become overrides where they are not white;
    /// the control: no colours, no mask (every colour is picked).
    #[test]
    fn placement_overrides_read_white_as_clear() {
        use blam_tags::math::RealRgbColor;
        let c = |red, green, blue| RealRgbColor { red, green, blue };
        let colors = [c(0.5, 0.1, 0.0), c(1.0, 1.0, 1.0), c(1.0, 1.0, 1.0), c(0.0, 0.0, 1.0)];
        let (mask, overrides) = placement_change_colors(Some(&colors));
        assert_eq!(mask, 0b1001);
        assert_eq!(overrides[0], [0.5, 0.1, 0.0]);
        assert_eq!(placement_change_colors(None).0, 0);
    }
}
