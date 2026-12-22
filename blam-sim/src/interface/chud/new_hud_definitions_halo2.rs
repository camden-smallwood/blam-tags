//! A Halo 2 `new_hud_definition` read into what the layout places:
//! a flat list of bitmap and text widgets, each placed by its own anchor
//! with an offset and registration point per screen mode, and shown by
//! `[Y]` and `[N]` state flags. They are gathered into one collection per
//! anchor.
//!
//! Halo 2 has no curvature. Its HUD art is drawn at half size on a 640 by
//! 480 screen, so a unit is a 960th of the screen's height, the screen is
//! as wide as its shape, and the anchors sit 48 units (5% of the height)
//! in from its edges: measured against an in-game shot of the Master
//! Chief's HUD, where the battle rifle's 206-unit panel and the shield
//! meter 192 units above the motion sensor anchor land on the game's.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::{Point2d, RealPoint2d, RealVector2d};
use blam_tags::tag_function::FunctionEncoding;
use blam_tags::{TagFile, TagFunction};
use blam_tags_definitions::classic::new_hud_definition as nhdt;
use blam_tags_definitions::runtime::{FlagStorage, TagFlags, TagOptionList, TagStructDecode};

use super::chud_definitions::{
    Base, Condition, FieldsAt, HudDefinition, Placement, PlacementWrite, ScreenMode, ScreenModes, States, TextFormat, Widget,
    WidgetKind,
};
use super::chud_globals_definitions::{Curvature, HudGlobals};
use super::named;

/// The `new_hud_definition` group.
pub const NHDT: u32 = u32::from_be_bytes(*b"nhdt");

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpecialHudType {
    #[default]
    Unspecial,
    SbPlayerEmblem,
    SbOtherPlayerEmblem,
    SbPlayerScoreMeter,
    SbOtherPlayerScoreMeter,
    UnitShieldMeter,
    MotionSensor,
    TerritoryMeter,
}

/// A unit's share of the screen's height.
pub const UNITS_HIGH: f32 = 960.0;

/// How a split screen's units compare with the full screen's: a unit is
/// the original game's, a 480th of the whole television's height, where
/// MCC's full screen halved it for art at twice the size. So a player's
/// window is 240 high, and art is half as many units as full screen.
///
/// Read from the shipped tags, not measured in game: their split offsets
/// are half the full screen's (an ammo meter 205 wide sits at -204, and at
/// -98 in split screen), and the two sides of a scope, 94 wide, meet only
/// drawn 47 wide.
pub const SPLIT_ART: f32 = 0.5;

/// The units a player's window is high in `mode`.
fn units_high(mode: ScreenMode) -> f32 {
    if mode.is_split() { UNITS_HIGH * SPLIT_ART / mode.split()[1] } else { UNITS_HIGH }
}
/// How far in from the screen's edges the anchors sit, in units. Measured:
/// `hud_globals`' `anchor offset` (0 by 60 in the shipped tag) is its
/// messages', as CE's is.
pub const ANCHOR_INSET: f32 = 48.0;
/// How far below the screen's centre the crosshair and lock-on anchors
/// sit, in units: measured in Tag Test at 1080p (17 Dec 2026), 0.081 of
/// the screen's height.
pub const CROSSHAIR_DROP: f32 = 78.0;

/// Whether the bitmap at `path` is Halo 2's crosshair sheet, which the
/// game draws at half its texels wherever it's used: its one HUD bitmap
/// made at twice the size, with no flag to say so.
pub fn is_half_sized(path: &str) -> bool {
    super::chud_sources::tag_path_key(path) == r"ui\hud\bitmaps\new_hud\crosshairs\hud_reticles"
}

/// The screen modes each of a widget's three placements covers.
const FULLSCREEN: ScreenModes = ScreenModes::of(&[ScreenMode::FullscreenWide, ScreenMode::FullscreenStandard]);
const HALFSCREEN: ScreenModes = ScreenModes::of(&[ScreenMode::Halfscreen]);
const QUARTERSCREEN: ScreenModes = ScreenModes::of(&[ScreenMode::QuarterscreenWide, ScreenMode::QuarterscreenStandard]);

/// `tag`, a Halo 2 `new_hud_definition`, with the sprites, fonts and text
/// sizes its widgets name for the screen `mode`: split screen has smaller
/// ones of its own.
pub(super) fn read_h2_hud_definition(tag: &TagFile, mode: ScreenMode) -> HudDefinition {
    let (definition, _) = nhdt::NewHudDefinitionBlockStruct::decode_root(tag.root(), GameId::Halo2);
    let mut hud = HudDefinition::default();
    for (index, widget) in definition.bitmap_widgets.iter().enumerate() {
        hud.add(widget.anchor.name().unwrap_or_default(), bitmap_widget(widget, index, mode));
    }
    for (index, widget) in definition.text_widgets.iter().enumerate() {
        hud.add(widget.anchor.name().unwrap_or_default(), text_widget(widget, index, mode));
    }
    hud
}

/// Which of a widget's fullscreen, halfscreen and quarterscreen values
/// `mode` shows.
fn of_mode<T>(mode: ScreenMode, [full, half, quarter]: [T; 3]) -> T {
    if HALFSCREEN.covers(mode) {
        half
    } else if QUARTERSCREEN.covers(mode) {
        quarter
    } else {
        full
    }
}

fn bitmap_widget(widget: &nhdt::HudBitmapWidgetsStruct, index: usize, mode: ScreenMode) -> Widget {
    use nhdt::HudBitmapWidgetsStructFlags as Flag;
    // No sequence (-1, the scoreboard's in quarter screen) draws nothing
    // there.
    let sequence = of_mode(
        mode,
        [widget.fullscreen_sequence_index, widget.halfscreen_sequence_index, widget.quarterscreen_sequence_index],
    );
    let sequence = usize::try_from(sequence).ok();
    let anchor = widget.anchor.name().unwrap_or_default();
    let place = |index, modes, name: &str, offset: Point2d, registration: RealPoint2d| Placement {
        modes,
        anchor: anchor.to_owned(),
        // A share of the sprite from its top left, where Reach's origin runs
        // -1 to 1.
        origin: registration.as_vector() * 2.0 - RealVector2d::ONE,
        offset: RealVector2d { i: f32::from(offset.x), j: f32::from(offset.y) },
        scale: RealVector2d::ZERO,
        index,
        templated: false,
        write: Some(Arc::new(PlacementWrite {
            offset: format!("{name} offset"),
            origin: Some(format!("{name} registration point")),
            sign: RealVector2d::ONE,
            shift: RealVector2d::ZERO,
        })),
    };
    let placements = vec![
        place(0, FULLSCREEN, "fullscreen", widget.fullscreen_offset, widget.fullscreen_registration_point),
        place(1, HALFSCREEN, "halfscreen", widget.halfscreen_offset, widget.halfscreen_registration_point),
        place(2, QUARTERSCREEN, "quarterscreen", widget.quarterscreen_offset, widget.quarterscreen_registration_point),
    ];
    let inputs = inputs_of(&widget.unnamed);
    let h2_effect = widget.effect.first().and_then(|effect| read_effect(effect, &inputs)).map(Arc::new);
    // A shield meter's shader is handed the shield by the game: input 1 is
    // how far the bar is lit (`flash_extension`), input 2 where the shield
    // stood before a hit (`flash_leading_edge_position`), the part between
    // flashing as the shield lost. With nothing lost, both are the shield.
    let h2_special = match widget.special_hud_type.name() {
        Some("s.b. player emblem") => SpecialHudType::SbPlayerEmblem,
        Some("s.b. other player emblem") => SpecialHudType::SbOtherPlayerEmblem,
        Some("s.b. player score meter") => SpecialHudType::SbPlayerScoreMeter,
        Some("s.b. other player score meter") => SpecialHudType::SbOtherPlayerScoreMeter,
        Some("unit shield meter") => SpecialHudType::UnitShieldMeter,
        Some("motion sensor") => SpecialHudType::MotionSensor,
        Some("territory meter") => SpecialHudType::TerritoryMeter,
        _ => SpecialHudType::Unspecial,
    };
    let external_inputs = if h2_special == SpecialHudType::UnitShieldMeter {
        ["UNIT shield".to_owned(), "UNIT shield".to_owned()]
    } else {
        let [first, second, _, _] = inputs;
        [first, second]
    };
    Widget {
        source: ("bitmap widgets", index),
        base: Base {
            name: widget.name.0.clone(),
            h2_effect,
            h2_special,
            fields_at: Some(Arc::new(FieldsAt { hud: None, steps: vec![("bitmap widgets", index)], run: None })),
            external_inputs,
            flat: true,
            h2_shader: named(&widget.shader.path),
            states: read_states(&widget.unnamed_2),
            placements,
            ..Base::default()
        },
        kind: WidgetKind::Bitmap {
            bitmap: sequence.and_then(|_| named(&widget.bitmap.path)),
            sequence: sequence.unwrap_or(0),
            manual: None,
            mirror_horizontal: widget.flags.contains(Flag::ScopeMirrorHorizontally),
            mirror_vertical: widget.flags.contains(Flag::ScopeMirrorVertically),
            flip: [widget.flags.contains(Flag::FlipHorizontally), widget.flags.contains(Flag::FlipVertically)],
            permute: false,
            extend_border: widget.flags.contains(Flag::ScopeStretch),
        },
    }
}

fn text_widget(widget: &nhdt::HudTextWidgetsStruct, index: usize, mode: ScreenMode) -> Widget {
    use nhdt::{HudTextWidgetsStructFullscreenFontIndex as Font, HudTextWidgetsStructJustification as Justification};
    let font = of_mode(mode, [widget.fullscreen_font_index, widget.halfscreen_font_index, widget.quarterscreen_font_index]);
    let anchor = widget.anchor.name().unwrap_or_default();
    // Text has no registration point: its justification is where its offset
    // holds it, its top left, top middle or top right.
    let origin = match widget.justification.get() {
        Some(Justification::Center) => RealVector2d { i: 0.0, j: -1.0 },
        Some(Justification::Right) => RealVector2d { i: 1.0, j: -1.0 },
        _ => -RealVector2d::ONE,
    };
    let place = |index, modes, name: &str, offset: Point2d, scale: f32| Placement {
        modes,
        anchor: anchor.to_owned(),
        origin,
        offset: RealVector2d { i: f32::from(offset.x), j: f32::from(offset.y) },
        // Text has a size of its own; sprites don't.
        scale: RealVector2d::ONE * scale,
        index,
        templated: false,
        write: Some(Arc::new(PlacementWrite {
            offset: format!("{name} offset"),
            origin: None,
            sign: RealVector2d::ONE,
            shift: RealVector2d::ZERO,
        })),
    };
    let placements = vec![
        place(0, FULLSCREEN, "fullscreen", widget.fullscreen_offset, widget.fullscreen_scale),
        place(1, HALFSCREEN, "halfscreen", widget.halfscreen_offset, widget.halfscreen_scale),
        place(2, QUARTERSCREEN, "quarterscreen", widget.quarterscreen_offset, widget.quarterscreen_scale),
    ];
    let inputs = inputs_of(&widget.unnamed);
    let h2_effect = widget.effect.first().and_then(|effect| read_effect(effect, &inputs)).map(Arc::new);
    let [first, second, _, _] = inputs;
    Widget {
        source: ("text widgets", index),
        base: Base {
            name: widget.name.0.clone(),
            h2_effect,
            fields_at: Some(Arc::new(FieldsAt { hud: None, steps: vec![("text widgets", index)], run: None })),
            external_inputs: [first, second],
            flat: true,
            h2_shader: named(&widget.shader.path),
            states: read_states(&widget.unnamed_2),
            placements,
            ..Base::default()
        },
        kind: WidgetKind::Text {
            // The engine's font slot, a line of `font_table.txt`: `default`
            // is the full screen HUD message font (6), `number font` the HUD
            // number font (8).
            font: if font.get() == Some(Font::NumberFont) { 8 } else { 6 },
            input: widget.string.0.clone(),
            format: TextFormat {
                number: widget.flags.contains(nhdt::HudTextWidgetsStructFlags::StringIsANumber),
                ..TextFormat::default()
            },
        },
    }
}

/// The game values a widget's inputs read (`hud_input1` to `hud_input4`).
fn inputs_of(inputs: &nhdt::HudWidgetInputsStruct2) -> [String; 4] {
    use nhdt::HudWidgetInputsStruct2Input1 as Input;
    [inputs.input_1, inputs.input_2, inputs.input_3, inputs.input_4].map(|input| match input.get() {
        None | Some(Input::BasicZero) => "zero".to_owned(),
        Some(input) => input.name().to_owned(),
    })
}

/// One of a widget effect's functions: what it reads, and its curve.
#[derive(Debug, Clone)]
pub struct EffectFunction {
    /// The game value it reads (`input name`), or the time when unnamed.
    input: Option<String>,
    /// The game value its range reads (`range name`), or 1 when unnamed.
    range: Option<String>,
    /// Seconds to a cycle of the time.
    period: f32,
    /// None where its bytes don't read, when it stands still.
    function: Option<TagFunction>,
}

impl EffectFunction {
    /// Its value at the game `values`, `clock` milliseconds since the HUD
    /// last changed (infinite once settled, which reads the time as 0), or
    /// `rest` with no function.
    pub fn value(&self, values: &super::chud_layout::Values, clock: f32, rest: f32) -> f32 {
        let Some(function) = &self.function else {
            return rest;
        };
        let input = match &self.input {
            Some(name) => values.get(name),
            None if self.period > 0.0 && clock.is_finite() => (clock / 1000.0 / self.period).rem_euclid(1.0),
            None => 0.0,
        };
        let range = self.range.as_ref().map_or(1.0, |name| values.get(name));
        function.evaluate(input, range)
    }
}

/// A widget's `effect`: its scale across and down, turn (clockwise, in
/// radians) and offset across and down (in units), each where its flag
/// applies it.
#[derive(Debug, Clone, Default)]
pub struct H2Effect {
    pub scale: Option<[EffectFunction; 2]>,
    pub theta: Option<EffectFunction>,
    pub offset: Option<[EffectFunction; 2]>,
}

impl H2Effect {
    /// The game values its applied functions read.
    pub fn reads(&self) -> impl Iterator<Item = &String> {
        let scale = self.scale.iter().flatten();
        let offset = self.offset.iter().flatten();
        scale.chain(&self.theta).chain(offset).flat_map(|function| function.input.iter().chain(&function.range))
    }

    /// `pose` with the effect applied at the game `values`.
    pub fn apply(&self, pose: &mut super::chud_layout::Pose, values: &super::chud_layout::Values, clock: f32) {
        if let Some(scale) = &self.scale {
            for (axis, function) in scale.iter().enumerate() {
                pose.scale[axis] *= function.value(values, clock, 1.0);
            }
        }
        if let Some(theta) = &self.theta {
            pose.rotation += theta.value(values, clock, 0.0);
        }
        if let Some(offset) = &self.offset {
            for (axis, function) in offset.iter().enumerate() {
                pose.offset[axis] += function.value(values, clock, 0.0);
            }
        }
    }
}

/// A widget's `effect`, its five functions in order: horizontal and
/// vertical scale, theta, horizontal and vertical offset. `inputs` are the
/// game values the widget's `hud_input1` to `4` read.
fn read_effect(effect: &nhdt::HudWidgetEffectBlockStruct, inputs: &[String; 4]) -> Option<H2Effect> {
    use nhdt::HudWidgetEffectBlockStructFlags as Flag;
    let value_named = |name: &str| {
        // `hud_inputN` reads the widget's input N; other names are read as
        // they are.
        let slot = name.strip_prefix("hud_input").and_then(|slot| slot.parse::<usize>().ok());
        match slot.and_then(|slot| inputs.get(slot.checked_sub(1)?)) {
            Some(input) => Some(input.clone()),
            None => named(name),
        }
    };
    let function = |holder: &nhdt::HudWidgetEffectFunctionStruct2| EffectFunction {
        input: value_named(&holder.input_name.0),
        range: value_named(&holder.range_name.0),
        period: holder.time_period_in_seconds,
        function: TagFunction::parse_encoded(FunctionEncoding::H2, &holder.function.function.data.0).ok(),
    };
    let applies = |flag| effect.flags.contains(flag);
    let effect = H2Effect {
        scale: applies(Flag::ApplyScale).then(|| [function(&effect.your_mom), function(&effect.your_mom_2)]),
        theta: applies(Flag::ApplyTheta).then(|| function(&effect.your_mom_3)),
        offset: applies(Flag::ApplyOffset).then(|| [function(&effect.your_mom_4), function(&effect.your_mom_5)]),
    };
    (effect.scale.is_some() || effect.theta.is_some() || effect.offset.is_some()).then_some(effect)
}

/// The `[Y]` words: each with a bit set is a group, any of whose bits will
/// do. Any `[N]` bit hides the widget.
fn read_states(state: &nhdt::HudWidgetStateDefinitionStruct2) -> States {
    fn conditions<E: TagOptionList, S: FlagStorage>(word: &TagFlags<E, S>) -> Vec<Condition> {
        word.iter().map(|flag| Condition { name: flag.name().to_owned(), invert: false }).collect()
    }
    let mut active = vec![
        conditions(&state.y_unit_flags),
        conditions(&state.y_extra_flags),
        conditions(&state.y_weapon_flags),
        conditions(&state.y_game_engine_state_flags),
    ];
    active.retain(|group| !group.is_empty());
    let mut hidden = conditions(&state.n_unit_flags);
    hidden.extend(conditions(&state.n_extra_flags));
    hidden.extend(conditions(&state.n_weapon_flags));
    hidden.extend(conditions(&state.n_game_engine_state_flags));
    States { active, hidden: if hidden.is_empty() { Vec::new() } else { vec![hidden] }, ..States::default() }
}

/// Halo 2's screen in each mode: flat, [`units_high`], with nothing kept
/// back for a title-safe area and the anchors inset instead, by as much of
/// the television in split screen as in full. The crosshair is as far down
/// its window in each.
pub fn h2_hud_globals() -> HudGlobals {
    HudGlobals::flat(units_high, |screen| {
        let high = screen.virtual_size.j;
        let inset = if high < UNITS_HIGH { ANCHOR_INSET * SPLIT_ART } else { ANCHOR_INSET };
        Curvature {
            anchor_inset: RealVector2d::ONE * inset,
            sensor_origin: RealPoint2d { x: inset, y: high - inset },
            crosshair: RealVector2d { i: 0.0, j: CROSSHAIR_DROP * high / UNITS_HIGH },
            ..screen
        }
    })
}
