//! Halo CE's HUD shaders: the kit's own `shaders\\fx` pixel shaders over its
//! `shaders\\vsh` vertex shaders, as its screen geometry draws (Sapien
//! `0x571F70`), and its screen effect for a scope's mask (`0x67F290`).

use std::borrow::Cow;

use blam_shade::shader_library::{Halo1Vertex, PassRequest, TranslatedPass};
use blam_sim::interface::chud::chud_layout::{GameStates, Values};
use blam_sim::interface::chud::hud_interfaces_halo1::{CeLook, MapBlend, ScopeFilter};
use blam_sim::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use blam_sim::render::render_blend_halo1::FramebufferBlend;

use super::chud_draw::Blend;
use super::chud_shader_definitions::{HudPass, Registers};

/// The rows of `screen.vsh`'s bank, `SCREENPROJ_OFFSET` (c13) and up
/// (`rasterizer_dx9_vsh_constants.h`): the projection's four rows, then the
/// texture scale. Its vertices are sent already in clip space and its texture
/// coordinates as they are.
const SCREENPROJ: Registers = &[
    (0, [1.0, 0.0, 0.0, 0.0]),
    (1, [0.0, 1.0, 0.0, 0.0]),
    (2, [0.0, 0.0, 1.0, 0.0]),
    (3, [0.0, 0.0, 0.0, 1.0]),
    (4, [1.0; 4]),
];

/// The same for `screen2.vsh`, whose bank goes on at `SCREENPROJ2_OFFSET`
/// (c18): two more texture scales, whether each map is read by the screen's
/// position or by the texture coordinate (always the second), and the maps'
/// offsets and scales, which each overlay gives.
const SCREENPROJ2: Registers = &[
    (0, [1.0, 0.0, 0.0, 0.0]),
    (1, [0.0, 1.0, 0.0, 0.0]),
    (2, [0.0, 0.0, 1.0, 0.0]),
    (3, [0.0, 0.0, 0.0, 1.0]),
    (4, [1.0; 4]),
    (5, [1.0; 4]),
    (6, [0.0, 1.0, 0.0, 1.0]),
    (MASK_2_OFFSET_0, [0.0, 1.0, 0.0, 0.0]),
    (OFFSETS_1_2, [0.0; 4]),
    (SCALES_0_1, [1.0; 4]),
    (SCALES_2, [1.0; 4]),
];
const MASK_2_OFFSET_0: u32 = 7;
const OFFSETS_1_2: u32 = 8;
const SCALES_0_1: u32 = 9;
const SCALES_2: u32 = 10;

/// `convolution.vsh`'s four texture coordinates, two rows each: all the
/// vertex's own. The game spreads the picture's three by the blur's radius,
/// which one flat color behind the HUD does not show.
const CONVOLUTION: Registers = &[
    (0, [1.0, 0.0, 0.0, 0.0]),
    (1, [0.0, 1.0, 0.0, 0.0]),
    (2, [1.0, 0.0, 0.0, 0.0]),
    (3, [0.0, 1.0, 0.0, 0.0]),
    (4, [1.0, 0.0, 0.0, 0.0]),
    (5, [0.0, 1.0, 0.0, 0.0]),
    (6, [1.0, 0.0, 0.0, 0.0]),
    (7, [0.0, 1.0, 0.0, 0.0]),
];

/// The `screen_effect.psh` entries a scope's mask ends with. The engine picks
/// one by what is on (`0x67F290`; `0x61A0B7` numbers them). An effect that does
/// not blur ends with `main_T7_P2`, which over one flat color gives the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopePass {
    Mask,
    Light,
    Desaturation,
    LightAndDesaturation,
}

impl ScopePass {
    const ALL: [Self; 4] = [Self::Mask, Self::Light, Self::Desaturation, Self::LightAndDesaturation];

    fn of(light: bool, desaturation: bool) -> Self {
        match (light, desaturation) {
            (false, false) => Self::Mask,
            (true, false) => Self::Light,
            (false, true) => Self::Desaturation,
            (true, true) => Self::LightAndDesaturation,
        }
    }

    /// The one that draws `filter` under `values` and `states`.
    fn shown(filter: &ScopeFilter, values: &Values, states: &GameStates) -> Self {
        Self::of(filter.light.shown(values, states) > 0.0, filter.desaturation.shown(values, states) > 0.0)
    }

    /// Its name among the HUD's passes.
    fn name(self) -> &'static str {
        match self {
            Self::Mask => "screen_effect",
            Self::Light => "screen_effect light",
            Self::Desaturation => "screen_effect desaturation",
            Self::LightAndDesaturation => "screen_effect light and desaturation",
        }
    }

    fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|pass| pass.name() == name)
    }

    fn entry(self) -> &'static str {
        match self {
            Self::Mask => "main_T9_P0",
            Self::Light => "main_T1_P0",
            Self::Desaturation => "main_T2_P0",
            Self::LightAndDesaturation => "main_T0_P0",
        }
    }
}

const SCREEN_MULTITEXTURE: &str = "screen_multitex_";

/// The slots a scope's mask reads the picture behind the HUD from. The mask
/// itself is on slot 0.
pub(super) const PICTURE_SLOTS: [u32; 3] = [1, 2, 3];

/// One over the steps of a meter's gradient: `1 / max(gradient * 8, 1)`, the
/// gradient always 1 (Sapien `0x571F70`).
const GRADIENT_STEP: f32 = 1.0 / 8.0;

/// The least a meter's `min alpha` counts as: the shader divides by it.
const LEAST_ALPHA: f32 = 0.001;

/// The names of every pass `look` may draw with.
pub(super) fn ce_passes(look: &CeLook) -> Vec<Cow<'static, str>> {
    match look {
        CeLook::ScopeMask(filter) => {
            let (light, desaturation) = (filter.light.intensity > 0.0, filter.desaturation.intensity > 0.0);
            let mut passes = vec![ScopePass::Mask];
            for pass in [ScopePass::of(light, false), ScopePass::of(false, desaturation), ScopePass::of(light, desaturation)] {
                if !passes.contains(&pass) {
                    passes.push(pass);
                }
            }
            passes.into_iter().map(|pass| Cow::Borrowed(pass.name())).collect()
        }
        CeLook::Tint(_) | CeLook::Meter { .. } | CeLook::Multitexture(_) => {
            vec![ce_pass(look, &Values::default(), &GameStates::default())]
        }
    }
}

/// The name of the pass `look` draws with: its `shaders\\fx` file without the
/// extension, and for a scope's mask what the effect does besides.
pub(super) fn ce_pass(look: &CeLook, values: &Values, states: &GameStates) -> Cow<'static, str> {
    match look {
        CeLook::Tint(_) => Cow::Borrowed("screen_clr_const"),
        CeLook::Meter { .. } => Cow::Borrowed("screen_meter"),
        CeLook::ScopeMask(filter) => Cow::Borrowed(ScopePass::shown(filter, values, states).name()),
        CeLook::Multitexture(maps) => {
            let [first, second] = maps.blends;
            let first = match first {
                MapBlend::Add => "add",
                MapBlend::Subtract => "sub",
                MapBlend::Multiply => "mul",
                MapBlend::Multiply2x => "mul2x",
                MapBlend::Dot => "dot",
            };
            // Without a third map the engine takes the first of the five files.
            let second = match maps.tertiary.as_ref().map_or(MapBlend::Add, |_| second) {
                MapBlend::Add => "add",
                MapBlend::Subtract => "subtract",
                MapBlend::Multiply => "mul",
                MapBlend::Multiply2x => "mul2x",
                MapBlend::Dot => "dot",
            };
            Cow::Owned(format!("{SCREEN_MULTITEXTURE}{first}_{second}"))
        }
    }
}

/// What the shader library makes the pass `name` ([`ce_pass`]) from.
pub(super) fn ce_request(name: &str) -> PassRequest {
    let (vertex, file, entry) = match ScopePass::named(name) {
        Some(scope) => ("convolution.vsh", "screen_effect", scope.entry()),
        None if name.starts_with(SCREEN_MULTITEXTURE) => ("screen2.vsh", name, "main"),
        None => ("screen.vsh", name, "main"),
    };
    PassRequest::Halo1 {
        vertex: Halo1Vertex::Kit(vertex.to_owned()),
        file: format!("{file}.psh"),
        entry: entry.to_owned(),
        alpha_reference: None,
    }
}

/// `pass`, of `name`, as the HUD draws it. `screen_meter` reads its bitmap
/// twice, the second time (`s1`) without a filter, for the pixels' order
/// (Sapien `0x571F70` sets stage 1's filters to point).
pub(super) fn ce_hud_pass(name: &str, pass: &TranslatedPass) -> Result<HudPass, String> {
    let registers = match ScopePass::named(name) {
        Some(_) => CONVOLUTION,
        None if name.starts_with(SCREEN_MULTITEXTURE) => SCREENPROJ2,
        None => SCREENPROJ,
    };
    HudPass::of_placed(pass, registers, (name == "screen_meter").then_some(1))
}

/// How `look` mixes over what is under it.
pub fn ce_blend(look: &CeLook) -> Blend {
    let add = |source, destination| Blend::Dx9(Dx9Blend { equation: Dx9BlendEquation::Add, source, destination, constant: [0; 4] });
    match look {
        // Blend 7 of the engine's table (0x5CB030).
        CeLook::Tint(_) => Blend::Dx9(FramebufferBlend::AlphaMultiplyAdd.gl()),
        // It writes its color already faded, and in its alpha how much of what
        // is behind shows through.
        CeLook::Meter { .. } => add(Dx9BlendFactor::One, Dx9BlendFactor::SrcAlpha),
        CeLook::Multitexture(maps) => Blend::Dx9(maps.framebuffer.gl()),
        // It writes the whole picture behind, darkened.
        CeLook::ScopeMask(_) => add(Dx9BlendFactor::OneMinusSrcAlpha, Dx9BlendFactor::Zero),
    }
}

/// What one element gives its pass.
pub(super) struct CeDraw {
    /// The pixel shader's constants, by register.
    pub constants: Vec<(u32, [f32; 4])>,
    /// The rows of the vertex shader's bank that are the element's own.
    pub vertex_constants: Vec<(u32, [f32; 4])>,
    /// The color of its vertices.
    pub vertex_color: [f32; 4],
}

/// What `look` gives its pass under `values` and `states`, with the widget's
/// fade `alpha`.
///
/// `screen_meter`'s constants are the meter's own fields (Sapien `0x5C9780`
/// reads them, `0x571F70` puts them in the registers). It lights the pixels
/// whose blue (the order they light in: the ammo meters' bullets count up 4, 8,
/// 12... in their A8Y8 bitmaps) is under the meter's place, from the least color
/// to the most along the bar, and draws the rest in the empty color, both
/// through the bitmap's alpha, its shape. The flash (`c2`'s color) lasts while a
/// shield layer charges, which the preview has none of.
pub(super) fn ce_draw(look: &CeLook, values: &Values, states: &GameStates, alpha: f32) -> CeDraw {
    let mut draw = CeDraw { constants: Vec::new(), vertex_constants: Vec::new(), vertex_color: [1.0; 4] };
    match look {
        // `screen_clr_const` takes the tint from the vertices where `c1.y` is 1
        // (`0x571F70`). The color is added as it is, so a fade takes all four.
        CeLook::Tint(tint) => {
            draw.vertex_color = tint.map(|channel| channel * alpha);
            draw.constants = vec![(0, [1.0; 4]), (1, [1.0, 1.0, 0.0, 0.0])];
        }
        CeLook::Meter { min, max, empty, input, place, opacity, translucency, least_alpha, health } => {
            let value = values.get(input);
            // A weapon with no rounds sends every color and the place as 0,
            // the empty color with its alpha: nothing shows.
            let spent = input.ends_with("ammo") && value <= 0.0;
            let most = match health {
                Some(health) if value <= health.least_below => *min,
                Some(health) if value < health.medium_below => health.medium,
                Some(_) | None => *max,
            };
            let place = if spent { 0.0 } else { place.of(value) };
            let [least, most] = if spent { [[0.0; 3]; 2] } else { [*min, most] };
            let [red, green, blue, cover] = if spent { [0.0; 4] } else { *empty };
            let tint = 1.0 - opacity;
            draw.constants = vec![
                (0, [least[0], least[1], least[2], place]),
                (1, [most[0], most[1], most[2], GRADIENT_STEP]),
                (2, [0.0, 0.0, 0.0, place]),
                (3, [red, green, blue, 1.0 - cover]),
                (4, [tint, tint, tint, *translucency]),
                (5, [0.0, 0.0, 0.0, least_alpha.max(LEAST_ALPHA)]),
            ];
        }
        // c0 to c2: each map's tint and fade. c4.a: whether there is a third.
        CeLook::Multitexture(maps) => {
            let [red, green, blue, opacity] = maps.color;
            draw.vertex_color = [red, green, blue, opacity * alpha];
            let shown = maps.shown(values, states);
            draw.constants = (0..).zip(shown).map(|(slot, map)| {
                let [red, green, blue] = map.tint;
                (slot, [red, green, blue, map.fade])
            }).collect();
            draw.constants.push((4, [0.0, 0.0, 0.0, if maps.tertiary.is_some() { 1.0 } else { 0.0 }]));
            let [first, second, third] = shown;
            draw.vertex_constants = vec![
                (MASK_2_OFFSET_0, [0.0, 1.0, first.offset.i, first.offset.j]),
                (OFFSETS_1_2, [second.offset.i, second.offset.j, third.offset.i, third.offset.j]),
                (SCALES_0_1, [first.scale.i, first.scale.j, second.scale.i, second.scale.j]),
                (SCALES_2, [third.scale.i, third.scale.j, 0.0, 0.0]),
            ];
        }
        // c0: the tint and how much of it. c1: whether the mask weakens the
        // light, whether it weakens the tint, whether the tint adds, and how
        // much light.
        CeLook::ScopeMask(filter) => {
            let set = |on: bool| if on { 1.0 } else { 0.0 };
            let [red, green, blue] = filter.tint;
            draw.constants = vec![
                (0, [red, green, blue, filter.desaturation.shown(values, states)]),
                (1, [
                    set(filter.light.masked),
                    set(filter.desaturation.masked),
                    set(filter.additive),
                    filter.light.shown(values, states),
                ]),
            ];
        }
    }
    draw
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::interface::chud::hud_interfaces_halo1::{FLASHLIGHT, HealthColors, MeterPlace, ScopeStrength};

    fn meter(input: &str, health: Option<HealthColors>) -> CeLook {
        CeLook::Meter {
            min: [1.0, 0.0, 0.0],
            max: [0.0, 0.0, 1.0],
            empty: [0.2, 0.4, 0.6, 0.25],
            input: input.to_owned(),
            place: MeterPlace { scale: 1.0, multiplier: 4.0, bias: 0.0, least: 0 },
            opacity: 0.5,
            translucency: 0.75,
            least_alpha: 0.0,
            health,
        }
    }

    /// The pixel constants of `look` where the game value `input` is `value`.
    fn constants(look: &CeLook, input: &str, value: f32) -> Vec<(u32, [f32; 4])> {
        let mut values = Values::default();
        values.0.insert(input.to_owned(), value);
        ce_draw(look, &values, &GameStates::default(), 1.0).constants
    }

    /// The tint goes to the vertices with its alpha as it is, so one of alpha
    /// 0 adds its color and covers nothing.
    #[test]
    fn a_tint_of_no_alpha_only_adds() {
        let look = CeLook::Tint([0.25, 0.5, 1.0, 0.0]);
        let draw = ce_draw(&look, &Values::default(), &GameStates::default(), 0.5);
        assert_eq!(draw.vertex_color, [0.125, 0.25, 0.5, 0.0]);
        assert_eq!(draw.constants, [(0, [1.0; 4]), (1, [1.0, 1.0, 0.0, 0.0])]);
        let Blend::Dx9(blend) = ce_blend(&look) else { panic!("a sprite blends as Direct3D 9's") };
        assert_eq!((blend.source, blend.destination), (Dx9BlendFactor::One, Dx9BlendFactor::OneMinusSrcAlpha));
    }

    /// The registers of `screen_meter` come from the meter at 0x571F70.
    #[test]
    fn a_meters_registers_are_its_own_fields() {
        let look = meter("weapon loaded ammo", None);
        // 15 rounds of 4 each: the place is the byte 60.
        let place = 60.0 / 255.0;
        let expected = vec![
                (0, [1.0, 0.0, 0.0, place]),
                (1, [0.0, 0.0, 1.0, 0.125]),
                (2, [0.0, 0.0, 0.0, place]),
                (3, [0.2, 0.4, 0.6, 0.75]),
                (4, [0.5, 0.5, 0.5, 0.75]),
                (5, [0.0, 0.0, 0.0, 0.001]),
        ];
        assert_eq!(constants(&look, "weapon loaded ammo", 15.0), expected);
    }

    /// 0x67F290: the light and the desaturation each pick the pass while they
    /// show, and c0 and c1 say how. The sniper rifle's follow the flashlight.
    #[test]
    fn a_scopes_light_and_tint_pick_its_pass() {
        let strength = |intensity: f32, masked: bool| ScopeStrength { intensity, only_zoomed: true, by_flashlight: true, masked };
        let filter = |light: f32, desaturation: f32| CeLook::ScopeMask(ScopeFilter {
            light: strength(light, false),
            desaturation: strength(desaturation, true),
            tint: [0.0, 1.0, 0.0],
            additive: true,
        });
        let zoomed: GameStates = ["zoom lvl 1".to_owned()].into();
        let mut half = Values::default();
        half.0.insert(FLASHLIGHT.to_owned(), 0.5);
        let sniper = filter(1.0, 0.5);
        assert_eq!(ce_pass(&sniper, &Values::default(), &zoomed), "screen_effect");
        assert_eq!(ce_pass(&sniper, &half, &GameStates::default()), "screen_effect");
        assert_eq!(ce_pass(&sniper, &half, &zoomed), "screen_effect light and desaturation");
        assert_eq!(ce_pass(&filter(1.0, 0.0), &half, &zoomed), "screen_effect light");
        assert_eq!(ce_pass(&filter(0.0, 1.0), &half, &zoomed), "screen_effect desaturation");
        assert_eq!(ce_draw(&sniper, &half, &zoomed, 1.0).constants, [(0, [0.0, 1.0, 0.0, 0.25]), (1, [0.0, 1.0, 1.0, 0.5])]);
        // It is made ready for every pass it may end with, and no other.
        assert_eq!(ce_passes(&sniper).len(), 4);
        assert_eq!(ce_passes(&filter(1.0, 0.0)), ["screen_effect", "screen_effect light"]);
        assert_eq!(ce_passes(&filter(0.0, 0.0)), ["screen_effect"]);
        for pass in ScopePass::ALL {
            let PassRequest::Halo1 { file, entry, .. } = ce_request(pass.name()) else { panic!("a pass of Halo CE's") };
            assert_eq!((file.as_str(), entry.as_str()), ("screen_effect.psh", pass.entry()));
        }
    }

    #[test]
    fn a_weapon_with_no_rounds_shows_no_meter() {
        let ammunition = constants(&meter("weapon loaded ammo", None), "weapon loaded ammo", 0.0);
        assert_eq!(ammunition[0].1, [0.0; 4]);
        assert_eq!(ammunition[1].1[..3], [0.0; 3]);
        assert_eq!(ammunition[2].1, [0.0; 4]);
        assert_eq!(ammunition[3].1, [0.0, 0.0, 0.0, 1.0]);
        // Any other meter at 0 still shows its empty color.
        let heat = constants(&meter("weapon heat", None), "weapon heat", 0.0);
        assert_eq!(heat[3].1, [0.2, 0.4, 0.6, 0.75]);
    }

    #[test]
    fn healths_second_color_goes_by_its_value() {
        let health = HealthColors { medium: [1.0, 1.0, 0.0], medium_below: 0.5, least_below: 0.25 };
        let look = meter("unit health", Some(health));
        let second = |value: f32| constants(&look, "unit health", value)[1].1;
        assert_eq!(second(1.0), [0.0, 0.0, 1.0, 0.125]);
        assert_eq!(second(0.4), [1.0, 1.0, 0.0, 0.125]);
        assert_eq!(second(0.25), [1.0, 0.0, 0.0, 0.125]);
    }
}
