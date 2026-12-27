//! An object's change colors: the four colors its shaders read as `OBJECT
//! change color primary … quaternary`, chosen as the object is created and
//! then worked by its change color functions.
//!
//! # The initial colors
//!
//! `object_choose_change_colors` (Halo 2 tag_test `0x8758A0`, called from
//! `object_new` with the placement's override mask and colors; Halo 3 Sapien
//! `0x140954B90`, Ares `objects.cpp:5989`
//! `object_set_initial_change_colors`; Halo CE `sub_800830`, from
//! `object_new_with_datum_role_control`) does per change color `i`:
//!
//! 1. an override bit set: the placement's color;
//! 2. else white and, when the color has initial permutations, a pick: the
//!    permutations that fit the object's variant (`variant name` empty, or
//!    the name of the variant the object chose; an object with no variant takes
//!    only the unnamed ones); their weights summed; `r₁ = frac(|x·315.89313 +
//!    y·587.12946 + z·744.12415 + i·431.12894|)` of the object's origin, and
//!    the first fitting permutation whose running weight reaches `r₁·sum` (or
//!    the last fitting one); the color between its bounds at `r₂ =
//!    frac(|i·0.71211 + y|)`, interpolated in HSV the short way round;
//! 3. clamped to 0..1.
//!
//! It is the same in seven games: the place decides, so an object that is
//! dragged and dropped can change its colors, and two at one place are alike.
//! What Halo CE has no field for (a variant) fits every permutation. The
//! object group's postprocess makes a weight at or below 0 into 0, and all of
//! them 1 where none is above 0 (Halo 2 `0x8DDEA0`, Halo 3 `0x1409AB180`).
//!
//! # The functions
//!
//! `object_compute_change_colors` (Halo 2 `0x86A0A0`; at creation and every
//! update) is [`change_colors_at`].

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::RealRgbColor;
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1, rgb_colors_interpolate_halo2};

use crate::objects::object_functions::names::{FunctionName, FunctionsAt};
use crate::tag_files::tag_fields::function_slot_of;

const WHITE: [f32; 3] = [1.0; 3];

/// A definition's `change colors`, all games.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChangeColors {
    /// The `initial permutations` of all four, in the tag's order.
    pub initial: Vec<InitialColor>,
    pub functions: [Vec<ChangeColorFunction>; 4],
    /// How many elements the `change colors` block has. The object keeps
    /// that many colors (Halo 4 Sapien asserts
    /// `object_definition->object.change_colors.count==number_of_change_colors`
    /// at 0x141208A11), and `render_object_update_change_colors` (Halo 4 X360
    /// debug 0x82934148) counts the first four of them for the shader.
    pub count: usize,
}

/// One element of a change color's `initial permutations`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InitialColor {
    /// Which of the four colors it is one of, 0 to 3.
    pub channel: usize,
    pub weight: f32,
    pub lower: [f32; 3],
    pub upper: [f32; 3],
    /// The model variant it is for; empty for any.
    pub variant: String,
}

/// One element of a change color's `functions`. [`FunctionName::NONE`] in
/// either name is a field left empty, which does nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ChangeColorFunction {
    /// `blend in hsv`.
    pub blend_in_hsv: bool,
    /// `more colors`: in HSV, the long way round the hue circle.
    pub more_colors: bool,
    pub lower: [f32; 3],
    pub upper: [f32; 3],
    /// The object function that darkens the color.
    pub darken_by: FunctionName,
    /// The object function that picks the color between the bounds.
    pub scale_by: FunctionName,
}

/// What an object's initial colors are picked by.
#[derive(Debug, Clone, Copy)]
pub struct ColorPick<'a> {
    pub game: GameId,
    /// Where the object is created. A model variant's child is created at its
    /// parent's position moved to the parent's node, before it is attached.
    pub origin: [f32; 3],
    /// The variant the object chose, if its model has any.
    pub variant: Option<&'a str>,
    /// The colors its placement gives it.
    pub placed: Option<&'a [RealRgbColor; 4]>,
}

impl ChangeColors {
    /// Of `object`, the root struct of an object's tag.
    pub fn read(object: &TagStruct<'_>, game: GameId) -> Self {
        let mut colors = Self::default();
        if game == GameId::HaloCeSpeartest {
            // A list for each of two colors, and no functions.
            colors.count = 2;
            for (channel, list) in ["primary change colors", "secondary change colors"].into_iter().enumerate() {
                colors.initial.extend(object.elements(list).iter().map(|color| InitialColor {
                    channel,
                    weight: color.real("weight"),
                    lower: color.rgb("color1"),
                    upper: color.rgb("color0"),
                    variant: String::new(),
                }));
            }
            return colors;
        }
        let elements = object.holder_of("change colors").map(|holder| holder.elements("change colors")).unwrap_or_default();
        colors.count = elements.len();
        for (channel, (element, functions)) in elements.iter().zip(&mut colors.functions).enumerate() {
            let in_halo1 = game == GameId::HaloCe;
            let permutations = element.elements(if in_halo1 { "permutations" } else { "initial permutations" });
            colors.initial.extend(permutations.iter().map(|permutation| InitialColor {
                channel,
                weight: permutation.real("weight"),
                lower: permutation.rgb("color lower bound"),
                upper: permutation.rgb("color upper bound"),
                variant: if in_halo1 { String::new() } else { permutation.string_id("variant name").to_owned() },
            }));
            if in_halo1 {
                functions.extend(ChangeColorFunction::read_halo1(element));
            } else {
                functions.extend(element.elements("functions").iter().map(ChangeColorFunction::read));
            }
        }
        colors
    }

    /// How many colors the shader counts (`ps_material_object_parameters` w
    /// = 1): the first four of the `change colors` block, whether or not they
    /// have initial permutations (`render_object_update_change_colors`, Halo 4
    /// X360 debug 0x82934148, counts each `object_get_change_color` that
    /// finds its index under the block's count).
    pub fn shader_count(&self) -> u8 {
        self.count.min(4) as u8
    }

    /// `object_choose_change_colors`.
    pub fn pick(&self, by: &ColorPick<'_>) -> [[f32; 3]; 4] {
        let (mask, overrides) = placement_change_colors(by.placed);
        std::array::from_fn(|channel| {
            if mask & (1 << channel) != 0 {
                return clamp01(overrides[channel]);
            }
            let fits = |color: &&InitialColor| {
                color.channel == channel
                    && (color.variant.is_empty() || by.variant.is_some_and(|variant| same_string_id(&color.variant, variant)))
            };
            let fitting: Vec<&InitialColor> = self.initial.iter().filter(fits).collect();
            // The postprocess looks at all of them, whatever their variant.
            let unweighted = self.initial.iter().filter(|color| color.channel == channel).all(|color| color.weight <= 0.0);
            initial_change_color(&fitting, unweighted, by.game, by.origin, channel)
        })
    }
}

impl ChangeColorFunction {
    fn read(function: &TagStruct<'_>) -> Self {
        Self {
            blend_in_hsv: function.has_flag("scale flags", "blend in hsv"),
            more_colors: function.has_flag("scale flags", "...more colors"),
            lower: function.rgb("color lower bound"),
            upper: function.rgb("color upper bound"),
            darken_by: FunctionName::of(function.string_id("darken by")),
            scale_by: FunctionName::of(function.string_id("scale by")),
        }
    }

    /// Halo CE has one function a color, in the color itself, and names its
    /// outputs by number.
    fn read_halo1(color: &TagStruct<'_>) -> Option<Self> {
        let output = |field: &str| function_slot_of(*color, field).map_or(FunctionName::NONE, |slot| FunctionName::HALO1_OUTPUTS[slot]);
        let [darken_by, scale_by] = ["darken by", "scale by"].map(output);
        let reads = !(darken_by.is_none() && scale_by.is_none());
        reads.then(|| Self {
            blend_in_hsv: color.has_flag("scale flags", "blend in hsv"),
            more_colors: color.has_flag("scale flags", "...more colors"),
            lower: color.rgb("color lower bound"),
            upper: color.rgb("color upper bound"),
            darken_by,
            scale_by,
        })
    }
}

fn clamp01(color: [f32; 3]) -> [f32; 3] {
    color.map(|value| if value >= 0.0 { value.min(1.0) } else { 0.0 })
}

fn frac_abs(value: f32) -> f32 {
    value.abs() % 1.0
}

/// Change color `channel` of an object made at `origin`, one of `fitting`;
/// white when there is none. `unweighted`: no element of the color has a
/// weight, so all count alike.
fn initial_change_color(fitting: &[&InitialColor], unweighted: bool, game: GameId, origin: [f32; 3], channel: usize) -> [f32; 3] {
    let [x, y, z] = origin;
    let channel = channel as f32;
    if game == GameId::HaloCeSpeartest {
        // `blambeta.exe` 0x44B3C0: the first whose own weight reaches the draw,
        // white where none does, and a plain mix. Both draws are random there;
        // these are the later games', so that an object keeps its colors.
        let draw = frac_abs(x * 315.89313 + y * 587.12946 + z * 744.12415 + channel * 431.12894);
        let share = frac_abs(channel * 0.71211 + y);
        let picked = fitting.iter().find(|color| color.weight > 0.0 && draw <= color.weight);
        return picked.map_or(WHITE, |color| clamp01(std::array::from_fn(|at| (1.0 - share) * color.lower[at] + share * color.upper[at])));
    }
    let weight = |color: &InitialColor| if unweighted { 1.0 } else { color.weight.max(0.0) };
    let sum: f32 = fitting.iter().map(|color| weight(color)).sum();
    let Some(last) = fitting.last().filter(|_| sum > 0.0) else {
        return WHITE;
    };
    let target = frac_abs(x * 315.89313 + y * 587.12946 + z * 744.12415 + channel * 431.12894) * sum;
    let mut running = 0.0;
    let reaches = |color: &&&InitialColor| {
        running += weight(color);
        running >= target
    };
    let picked = fitting.iter().find(reaches).unwrap_or(last);
    let share = frac_abs(channel * 0.71211 + y);
    clamp01(between(RgbInterpolation { hsv: true, long_way: false }, game, picked.lower, picked.upper, share))
}

/// The game's `rgb_colors_interpolate`.
fn between(flags: RgbInterpolation, game: GameId, lower: [f32; 3], upper: [f32; 3], share: f32) -> [f32; 3] {
    if game != GameId::HaloCe {
        return rgb_colors_interpolate_halo2(flags, lower, upper, share);
    }
    // A hue of exactly 1 writes nothing in Halo CE and leaves the color the
    // placement filled in, which is white (`object_placement_data_new`
    // `sub_805740`).
    let mut color = WHITE;
    rgb_colors_interpolate_halo1(flags, lower, upper, share, &mut color);
    color
}

/// Whether two names make the same string id: ids are interned after
/// lowercasing A–Z and turning `' '` and `'-'` into `'_'` (H2 `0x45D8E0`, H3
/// `0x1403E4670`, Ares `string_id_convert_static_string`).
fn same_string_id(a: &str, b: &str) -> bool {
    let fold = |letter: u8| match letter {
        b' ' | b'-' => b'_',
        letter => letter.to_ascii_lowercase(),
    };
    a.len() == b.len() && a.bytes().zip(b.bytes()).all(|(x, y)| fold(x) == fold(y))
}

/// `object_compute_change_colors`: the `initial` colors worked by an object's
/// change color functions, a list per color, at the moment of `value`. Every
/// `scale by` in turn moves the color to the one between its function's bounds
/// at that object function's value, then every `darken by` multiplies it;
/// then it is clamped. A name the object has no function for is 0.
pub fn change_colors_at(initial: [[f32; 3]; 4], functions: &[Vec<ChangeColorFunction>], value: FunctionsAt<'_>) -> [[f32; 3]; 4] {
    let mut colors = initial;
    for (color, functions) in colors.iter_mut().zip(functions).filter(|(_, functions)| !functions.is_empty()) {
        for function in functions.iter().filter(|function| !function.scale_by.is_none()) {
            let flags = RgbInterpolation { hsv: function.blend_in_hsv, long_way: function.more_colors };
            *color = rgb_colors_interpolate_halo2(flags, function.lower, function.upper, value.get(function.scale_by).value);
        }
        for function in functions.iter().filter(|function| !function.darken_by.is_none()) {
            let share = value.get(function.darken_by).value;
            *color = color.map(|value| value * share);
        }
        *color = clamp01(*color);
    }
    colors
}

/// A placement's change color overrides as `object_new` hands them to
/// `object_choose_change_colors`: the mask of `active change colors` and the
/// colors. The scenario's reader keeps white where a bit is clear, so a white
/// one is read as a clear bit: a placement that asks for pure white picks.
pub fn placement_change_colors(colors: Option<&[RealRgbColor; 4]>) -> (u8, [[f32; 3]; 4]) {
    let Some(colors) = colors else { return (0, [WHITE; 4]) };
    let overrides = colors.map(|color| [color.red, color.green, color.blue]);
    let set = |mask: u8, (channel, color): (usize, &[f32; 3])| if *color == WHITE { mask } else { mask | (1 << channel) };
    (overrides.iter().enumerate().fold(0, set), overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    fn initial(channel: usize, weight: f32, color: [f32; 3], variant: &str) -> InitialColor {
        InitialColor { channel, weight, lower: color, upper: color, variant: variant.to_owned() }
    }

    fn pick_in(game: GameId, initial: &[InitialColor], variant: Option<&str>) -> [[f32; 3]; 4] {
        let colors = ChangeColors { initial: initial.to_vec(), ..ChangeColors::default() };
        colors.pick(&ColorPick { game, origin: [0.0; 3], variant, placed: None })
    }

    fn pick(initial: &[InitialColor], variant: Option<&str>) -> [f32; 3] {
        pick_in(GameId::Halo2, initial, variant)[0]
    }

    /// The 1999 build takes the first color whose weight reaches the draw, by
    /// itself and not summed, and gives white where none does.
    #[test]
    fn the_1999_build_picks_by_each_weight_alone() {
        let pick = |initial: &[InitialColor], origin| {
            let colors = ChangeColors { initial: initial.to_vec(), ..ChangeColors::default() };
            colors.pick(&ColorPick { game: GameId::HaloCeSpeartest, origin, variant: None, placed: None })[0]
        };
        let two = [initial(0, 0.0, RED, ""), initial(0, 0.5, GREEN, "")];
        assert_eq!(pick(&two, [0.0; 3]), GREEN, "a weight of 0 is never picked");
        // 0.89313 of the way: past every weight, though the two make 1.
        let halves = [initial(0, 0.5, RED, ""), initial(0, 0.5, GREEN, "")];
        assert_eq!(pick(&halves, [1.0, 0.0, 0.0]), WHITE);
        let mix = [InitialColor { upper: BLUE, ..initial(0, 1.0, RED, "") }];
        assert_eq!(pick(&mix, [0.0, 0.25, 0.0]), [0.75, 0.0, 0.25]);
    }

    /// The shader counts the block's colors, not their initial permutations:
    /// one color with three permutations is one, two colors with none are
    /// two, and more than four are four.
    #[test]
    fn the_shader_counts_the_change_colors_not_their_permutations() {
        let initial = vec![initial(0, 1.0, RED, ""), initial(0, 1.0, GREEN, ""), initial(0, 1.0, BLUE, "")];
        let one = ChangeColors { initial, count: 1, ..ChangeColors::default() };
        assert_eq!(one.shader_count(), 1);
        let bare = ChangeColors { count: 2, ..ChangeColors::default() };
        assert_eq!(bare.shader_count(), 2);
        assert_eq!(ChangeColors { count: 6, ..ChangeColors::default() }.shader_count(), 4);
        assert_eq!(ChangeColors::default().shader_count(), 0);
    }

    /// At the origin the first color's draw is 0: the first fitting entry
    /// whose running weight reaches 0 wins.
    #[test]
    fn a_negative_weight_counts_as_zero_beside_a_positive_one() {
        // As stored, -1 + 1 = 0 would leave it white.
        assert_eq!(pick(&[initial(0, -1.0, GREEN, ""), initial(0, 1.0, RED, "")], None), GREEN);
    }

    #[test]
    fn all_zero_weights_pick_evenly_rather_than_white() {
        assert_eq!(pick(&[initial(0, 0.0, BLUE, "")], None), BLUE);
        // A weight on another variant's entry still counts for the color.
        let list = [initial(0, 1.0, RED, "major"), initial(0, 0.0, BLUE, "minor")];
        assert_eq!([Some("major"), Some("minor")].map(|variant| pick(&list, variant)), [RED, WHITE]);
    }

    #[test]
    fn variant_names_compare_as_string_ids() {
        assert_eq!(pick(&[initial(0, 1.0, BLUE, "Blue Team")], Some("blue_team")), BLUE);
        assert_eq!(pick(&[initial(0, 1.0, BLUE, "blue-team")], Some("BLUE TEAM")), BLUE);
        assert_eq!(pick(&[initial(0, 1.0, BLUE, "red_team")], Some("blue_team")), WHITE);
        assert_eq!(pick(&[initial(0, 1.0, BLUE, "red_team")], None), WHITE);
    }

    /// At the world's origin the hash leaves only the color's number: 0 for
    /// the first, 0.129 for the second, 0.387 for the fourth.
    #[test]
    fn an_object_at_the_origin_picks_by_color_in_every_game() {
        let list: Vec<InitialColor> = (0..4).flat_map(|channel| [initial(channel, 0.3, RED, ""), initial(channel, 0.7, BLUE, "")]).collect();
        let even: Vec<InitialColor> = list.iter().map(|color| InitialColor { weight: 0.0, ..color.clone() }).collect();
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::HaloReach, GameId::Halo4] {
            let picked = pick_in(game, &list, None);
            assert_eq!([picked[0], picked[1], picked[3]], [RED, RED, BLUE], "{game:?}");
            assert_eq!(pick_in(game, &even, None)[3], RED, "{game:?}: 0.387 is the first of two");
        }
        assert_eq!(pick_in(GameId::HaloCe, &[], None), [WHITE; 4]);
    }

    /// A placement's colors become overrides where they are not white;
    /// without any every color is picked.
    #[test]
    fn placement_overrides_read_white_as_clear() {
        let color = |red, green, blue| RealRgbColor { red, green, blue };
        let placed = [color(0.5, 0.1, 0.0), color(1.0, 1.0, 1.0), color(1.0, 1.0, 1.0), color(0.0, 0.0, 1.0)];
        let (mask, overrides) = placement_change_colors(Some(&placed));
        assert_eq!((mask, overrides[0]), (0b1001, [0.5, 0.1, 0.0]));
        assert_eq!(placement_change_colors(None).0, 0);
        let colors = ChangeColors { initial: vec![initial(0, 1.0, RED, ""), initial(1, 1.0, GREEN, "")], ..ChangeColors::default() };
        let by = ColorPick { game: GameId::Halo3, origin: [0.0; 3], variant: None, placed: Some(&placed) };
        assert_eq!(colors.pick(&by), [[0.5, 0.1, 0.0], GREEN, WHITE, BLUE]);
    }
}
