//! Halo 2's screen effects that a scenario draws over the picture: its
//! `screen effect references`, each driven by two of its `interpolators` (MCC
//! Sapien `0xA6AA60`, `0xAADC40`).
//!
//! An entry draws while one of its two values is not 0, wherever the camera
//! is. Every interpolator stands at 0 when a map starts (`0x73B8C0`) and only a
//! script moves it (`interpolator_start` and the others, `0x73AED0`), so in a
//! level that is just open each function is read at 0.

use blam_tags::{TagFunction, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::math::function_definitions::tag_function_at;
use crate::tag_files::Tags;

/// An entry of the list that draws, with its `screen_effect` tag.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2ScreenEffect {
    /// The tag's path.
    pub path: String,
    pub shader: TagReference,
    pub passes: Vec<Halo2ScreenPass>,
}

/// One of its `pass references` that draws at the entry's two values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Halo2ScreenPass {
    /// The pass of the shader's `transparent` layer.
    pub layer_pass: usize,
    /// The implementation of that pass.
    pub implementation: usize,
    /// What it asks for beyond the picture under its own pixel, drawn back into
    /// the picture. Nothing here draws such a pass.
    pub beyond: Option<&'static str>,
}

/// One of the scenario's `interpolators`.
#[derive(Debug, Clone)]
struct Interpolator {
    name: String,
    multiplier: String,
    /// `None`: its bytes don't read.
    function: Option<TagFunction>,
}

impl Interpolator {
    fn read(element: &TagStruct<'_>) -> Self {
        Self {
            name: element.string_id("name").to_owned(),
            multiplier: element.string_id("multiplier name").to_owned(),
            function: tag_function_at(element, "function/function"),
        }
    }
}

fn named<'a>(interpolators: &'a [Interpolator], name: &str) -> Option<&'a Interpolator> {
    interpolators.iter().find(|one| !name.is_empty() && one.name == name)
}

/// The value of the interpolator `name` before any script has run (`0x73B3B0`,
/// `0x73B1E0`): 0 where there is none.
fn value_at_rest(interpolators: &[Interpolator], name: &str) -> f32 {
    let Some(one) = named(interpolators, name) else { return 0.0 };
    let Some(function) = &one.function else { return 0.0 };
    let Some(multiplier) = named(interpolators, &one.multiplier) else { return function.evaluate(0.0, 0.0) };
    // A multiplier that has one itself gives 0.
    if named(interpolators, &multiplier.multiplier).is_some() {
        return 0.0;
    }
    // The curve is multiplied before it is brought into its range (`0x6DF5D0`).
    let curve = function.evaluate_legacy(0.0, 0.0) * value_at_rest(interpolators, &multiplier.name);
    function.as_h2().map_or(0.0, |function| function.map_to_output_range(curve))
}

/// The field with the implementation for these values.
fn implementation_field([primary, secondary]: [f32; 2]) -> &'static str {
    match (primary == 0.0, secondary == 0.0) {
        (true, true) => "primary=0 and secondary=0",
        (false, true) => "primary>0 and secondary=0",
        (true, false) => "primary=0 and secondary>0",
        (false, false) => "primary>0 and secondary>0",
    }
}

fn read_pass(at: usize, pass: &TagStruct<'_>, values: [f32; 2]) -> Option<Halo2ScreenPass> {
    // NONE does not draw. Without a layer pass the element's own place counts.
    let implementation = usize::try_from(pass.int_or(implementation_field(values), -1)).ok()?;
    let layer_pass = match pass.int_or("layer pass index", -1) {
        -1 => at,
        index => usize::try_from(index).ok()?,
    };
    // The vertices cover the whole screen, so `default` and the two modes from 0
    // to 1 all give a pixel its own place in the picture.
    let own_pixel = matches!(&*pass.option("stage 0 mode"), "default" | "viewport normalized" | "framebuffer relative");
    let beyond = if pass.option("target") != "framebuffer" {
        Some("another target")
    } else if !pass.elements("convolution").is_empty() {
        Some("a convolution")
    } else if !pass.elements("advanced control").is_empty() {
        Some("an advanced control")
    } else if !own_pixel {
        Some("other texture coordinates")
    } else {
        None
    };
    Some(Halo2ScreenPass { layer_pass, implementation, beyond })
}

/// The entries of `scenario` that draw in a level just open, in the order they
/// are drawn.
pub fn screen_effects_at_rest(scenario: &TagStruct<'_>, tags: &Tags) -> Vec<Halo2ScreenEffect> {
    let entries = scenario.elements("screen effect references");
    if entries.is_empty() {
        return Vec::new();
    }
    let interpolators: Vec<_> = scenario.elements("interpolators").iter().map(Interpolator::read).collect();
    entries.iter().filter_map(|entry| {
        let effect = entry.reference("screen effect")?;
        let values = ["primary input", "secondary input"].map(|input| value_at_rest(&interpolators, entry.string_id(input)));
        if values == [0.0; 2] {
            return None;
        }
        let tag = tags.noted(tags.tag(effect))?;
        let root = tag.root();
        let shader = root.reference("shader")?;
        let passes = root.elements("pass references");
        Some(Halo2ScreenEffect {
            path: effect.name.to_owned(),
            shader: TagReference { group: Some(shader.group), path: shader.name.to_owned() },
            passes: passes.iter().enumerate().filter_map(|(at, pass)| read_pass(at, pass, values)).collect(),
        })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::kit;
    use blam_tags::game::GameId;
    use blam_tags::{FunctionEncoding, FunctionType, H2Function};

    fn interpolator(name: &str, multiplier: &str, kind: FunctionType, range: [f32; 2]) -> Interpolator {
        let mut bytes = H2Function::new(kind).to_bytes();
        bytes[4..8].copy_from_slice(&range[0].to_le_bytes());
        bytes[8..12].copy_from_slice(&range[1].to_le_bytes());
        let function = TagFunction::parse_encoded(FunctionEncoding::H2, &bytes).ok();
        Interpolator { name: name.to_owned(), multiplier: multiplier.to_owned(), function }
    }

    #[test]
    fn an_interpolator_at_rest_is_its_function_at_zero() {
        let all = [
            interpolator("still", "", FunctionType::Identity, [0.0, 1.0]),
            interpolator("on", "", FunctionType::Constant, [1.0, 1.0]),
            interpolator("raised", "", FunctionType::Identity, [0.25, 1.0]),
            interpolator("multiplied", "on", FunctionType::Identity, [0.5, 1.0]),
            interpolator("twice", "multiplied", FunctionType::Constant, [1.0, 1.0]),
        ];
        let values = ["still", "on", "raised", "multiplied", "twice", "", "missing"].map(|name| value_at_rest(&all, name));
        assert_eq!(values, [0.0, 1.0, 0.25, 0.5, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn the_two_values_pick_the_implementation() {
        let fields = [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]].map(implementation_field);
        assert_eq!(fields, ["primary=0 and secondary=0", "primary>0 and secondary=0", "primary=0 and secondary>0", "primary>0 and secondary>0"]);
    }

    /// The main menu lists a blur, which only its script starts, and a
    /// desaturation that a constant holds on. Old Mombasa lists a blur alone.
    #[test]
    fn the_main_menu_is_desaturated_from_the_start() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let drawn = |scenario: &str| {
            let tag = tags.skim(("scenario", scenario)).unwrap_or_else(|why| panic!("{scenario}: {why}"));
            assert!(!tag.root().elements("screen effect references").is_empty(), "{scenario} lists screen effects");
            screen_effects_at_rest(&tag.root(), &tags)
        };
        let menu = drawn(r"scenarios\ui\mainmenu\mainmenu");
        assert_eq!(menu.iter().map(|effect| effect.path.as_str()).collect::<Vec<_>>(), [r"effects\screen_effects\desaturate"]);
        assert_eq!(menu[0].passes, [Halo2ScreenPass { layer_pass: 0, implementation: 0, beyond: None }]);
        assert!(drawn(r"scenarios\solo\03a_oldmombasa\03a_oldmombasa").is_empty());
    }
}
