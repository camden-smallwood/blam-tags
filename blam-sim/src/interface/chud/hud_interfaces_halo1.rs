//! Halo: Combat Evolved's HUDs: a unit's `unit_hud_interface` (its shield
//! and health panels and motion sensor), a weapon's `weapon_hud_interface`
//! (and the child HUD it names) and the `grenade_hud_interface`, read into
//! the layout's widgets.
//!
//! CE draws no shaders: each element is a bitmap's sprite tinted by its
//! colour, or a meter, a bitmap whose alpha orders its pixels so the lit
//! ones show the value. Its screen is flat and 960 units high; an element's
//! offset counts in from its anchor's corner to the same corner of its
//! sprite. A unit HUD's motion sensor always sits at the bottom left.

use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::math::{ArgbColor, RealPoint2d, RealVector2d, RgbColor};
use blam_tags_definitions::classic::grenade_hud_interface as grhi;
use blam_tags_definitions::classic::hud_number::HudNumberBlockStruct;
use blam_tags_definitions::classic::unit_hud_interface as unhi;
use blam_tags_definitions::classic::weapon_hud_interface::{self as wphi, WeaponHudInterfaceBlockStruct as WeaponHud};
use blam_tags_definitions::game::game_globals::InterfaceTagReferencesStruct;
use blam_tags_definitions::runtime::{TagOptionList, TagReference, TagStructDecode};

use super::chud_definitions::{
    Base, Condition, FieldsAt, HudDefinition, Placement, PlacementWrite, ScreenMode, ScreenModes, StateTree, TextFormat, Widget,
    WidgetKind,
};
use super::chud_globals_definitions::{Curvature, HudGlobals};
use super::{argb_parts, named};
use crate::tag_files::decode_block;
use crate::tag_files::Tags;

/// CE's three HUD groups.
pub const UNHI: u32 = u32::from_be_bytes(*b"unhi");
pub const WPHI: u32 = u32::from_be_bytes(*b"wphi");
pub const GRHI: u32 = u32::from_be_bytes(*b"grhi");

/// The screen's height in CE's units.
const UNITS_HIGH: f32 = 960.0;

/// How far in from the screen's edges CE's anchors sit, across and down:
/// measured on an MCC capture at 1920 by 1080 (the weapon panel, shield
/// panel and crosshair), about 45 by 34 of the original 640 by 480. No field
/// holds it: `hud_globals`' `anchor offset` (0 by 120 in the shipped tag) and
/// its width and height scales (0) are its messaging parameters, where pickup
/// messages go.
const ANCHOR_INSET: RealVector2d = RealVector2d { i: 88.0, j: 68.0 };

/// How a CE element draws.
#[derive(Debug, Clone, PartialEq)]
pub enum CeLook {
    /// Its sprite, tinted by an ARGB colour.
    Tint([f32; 4]),
    /// A meter: its sprite's pixels lit, in a colour from `min` to `max`
    /// as the value rises, where their brightness (the order they light
    /// in) is within the value of the game value `input`, and the rest in
    /// `empty`.
    Meter {
        min: [f32; 3],
        max: [f32; 3],
        empty: [f32; 4],
        input: String,
        place: MeterPlace,
        opacity: f32,
        translucency: f32,
        least_alpha: f32,
        health: Option<HealthColors>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeterPlace {
    pub scale: f32,
    pub multiplier: f32,
    pub bias: f32,
    pub least: u8,
}

impl MeterPlace {
    /// The byte computed by 0x5C9780, normalized for the pixel shader.
    pub fn of(&self, value: f32) -> f32 {
        let byte = (self.bias + value * self.scale * self.multiplier).round() as u8;
        f32::from(byte.max(self.least)) / 255.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HealthColors {
    pub medium: [f32; 3],
    pub medium_below: f32,
    pub least_below: f32,
}

/// CE's screen in each mode: flat, 960 units high (twice the original
/// 480, which MCC's HUD art, made at twice the size and flagged `hud scale
/// 0.5`, fits at half its texels), the anchors in from the
/// window's edges by [`ANCHOR_INSET`].
pub fn ce_hud_globals() -> HudGlobals {
    HudGlobals::flat(|_| UNITS_HIGH, |screen| Curvature {
        anchor_inset: ANCHOR_INSET,
        sensor_origin: RealPoint2d { x: ANCHOR_INSET.i, y: UNITS_HIGH - ANCHOR_INSET.j },
        ..screen
    })
}

/// The HUD in `tag`, a unit's, a weapon's or the grenades', with a weapon
/// HUD's child HUDs after its own elements.
pub(super) fn read_ce_hud_definition(tags: &Tags, tag: &TagFile, mode: ScreenMode) -> HudDefinition {
    let mut hud = Hud {
        digit_cell: hud_digits(tags).map_or(0.0, |(_, digits)| f32::from(digits.bitmap_digit_width)),
        split: mode.is_split(),
        ..Hud::default()
    };
    match tag.group().tag {
        UNHI => hud.unit(&unhi::UnitHudInterfaceBlockStruct::decode_root(tag.root(), GameId::HaloCe).0),
        GRHI => hud.grenades(&grhi::GrenadeHudInterfaceBlockStruct::decode_root(tag.root(), GameId::HaloCe).0),
        WPHI => {
            let (own, _) = WeaponHud::decode_root(tag.root(), GameId::HaloCe);
            hud.weapon(&own);
            for (path, child) in child_huds(tags, &own) {
                hud.child = Some(path);
                hud.weapon(&child);
            }
        }
        _ => {}
    }
    hud.definition
}

/// The weapon HUDs `hud` names as its child, that one's child, and so on,
/// with their paths: held to a few, as a tag could name itself.
fn child_huds(tags: &Tags, hud: &WeaponHud) -> Vec<(String, WeaponHud)> {
    let mut children: Vec<(String, WeaponHud)> = Vec::new();
    let mut next = named(&hud.child_hud.path);
    while let Some(path) = next {
        if children.len() == 4 || children.iter().any(|(known, _)| *known == path) {
            break;
        }
        let Ok(tag) = tags.tag((b"wphi", path.as_str())) else { break };
        let (child, _) = WeaponHud::decode_root(tag.root(), GameId::HaloCe);
        next = named(&child.child_hud.path);
        children.push((path, child));
    }
    children
}

/// The weapon HUDs a CE weapon HUD (`tag`) draws as its children (`child
/// hud`, then the child's own), by path.
pub fn ce_child_huds(tags: &Tags, tag: &TagFile) -> Vec<String> {
    if tag.group().tag != WPHI {
        return Vec::new();
    }
    let (own, _) = WeaponHud::decode_root(tag.root(), GameId::HaloCe);
    child_huds(tags, &own).into_iter().map(|(path, _)| path).collect()
}

/// The game globals' `hud digits definition`, the `hud_number` every CE
/// number is written with, and its path.
pub(super) fn hud_digits(tags: &Tags) -> Option<(String, HudNumberBlockStruct)> {
    let globals = super::chud_sources::game_globals(tags)?;
    let (interfaces, _) = decode_block::<InterfaceTagReferencesStruct>(globals.root(), "interface bitmaps", GameId::HaloCe);
    let path = interfaces.iter().find_map(|interface| named(&interface.hud_digits_definition.path))?;
    let digits = tags.tag((b"hud#", path.as_str())).ok()?;
    Some((path, HudNumberBlockStruct::decode_root(digits.root(), GameId::HaloCe).0))
}

/// Where an element's fields put it: its offset from its anchor and its
/// scale.
#[derive(Clone, Copy)]
struct Spot {
    offset: RealVector2d,
    scale: RealVector2d,
}

/// The [`Spot`] an element's fields give, the `suffix`ed ones where the tag
/// repeats an element's fields under the same names and the definitions
/// number each repeat.
macro_rules! spot {
    ($element:expr) => {
        spot!($element, anchor_offset, width_scale, height_scale)
    };
    ($element:expr, $offset:ident, $width:ident, $height:ident) => {
        Spot {
            offset: RealVector2d { i: f32::from($element.$offset.x), j: f32::from($element.$offset.y) },
            scale: RealVector2d { i: $element.$width, j: $element.$height },
        }
    };
}

/// A bitmap and how it draws, with the sequence it shows.
struct Sprite {
    spot: Spot,
    bitmap: Option<String>,
    look: CeLook,
    sequence: i16,
}

/// The packed meter fields at +52..+88 in CE's 0x5C9780.
macro_rules! meter {
    ($item:expr, [$min:ident, $max:ident, $empty:ident, $least:ident, $multiplier:ident, $bias:ident,
        $opacity:ident, $translucency:ident, $alpha:ident], $input:expr, $scale:expr, $health:expr) => {
        CeLook::Meter {
            min: rgb_parts($item.$min),
            max: rgb_parts($item.$max),
            empty: argb_parts($item.$empty),
            input: $input,
            place: MeterPlace {
                scale: $scale,
                multiplier: f32::from($item.$multiplier as u8),
                bias: f32::from($item.$bias as u8),
                least: $item.$least as u8,
            },
            opacity: $item.$opacity,
            translucency: $item.$translucency,
            least_alpha: $item.$alpha.clamp(0.001, 1.0),
            health: $health,
        }
    };
    ($item:expr, $input:expr, $scale:expr) => {
        meter!($item, [color_at_meter_minimum, color_at_meter_maximum, empty_color, minumum_meter_value,
            alpha_multiplier, alpha_bias, opacity, translucency, min_alpha], $input, $scale, None)
    };
}

impl Sprite {
    /// A static element: its bitmap tinted. One with no colour at all draws
    /// nothing: the alpha masks some meters are given as statics.
    fn tinted(spot: Spot, bitmap: &TagReference, color: ArgbColor, sequence: i16) -> Self {
        let bitmap = if color.0 == 0 { None } else { named(&bitmap.path) };
        Self { spot, bitmap, look: CeLook::Tint(argb_parts(color)), sequence }
    }

    /// An overlay or crosshair item: a sprite of the bitmap its block names.
    fn of_sheet(spot: Spot, sheet: &TagReference, color: ArgbColor, sequence: i16) -> Self {
        Self { spot, bitmap: named(&sheet.path), look: CeLook::Tint(argb_parts(color)), sequence }
    }

    /// A meter reading `input`, its colours from the least to the most.
    fn meter(spot: Spot, bitmap: &TagReference, sequence: i16, look: CeLook) -> Self {
        Self { spot, bitmap: named(&bitmap.path), look, sequence }
    }

    /// Its widget, or `None` where it has no bitmap to draw.
    fn widget(self, name: &str, anchor: &str, source: (&'static str, usize)) -> Option<Widget> {
        let input = match &self.look {
            CeLook::Meter { input, .. } => input.clone(),
            CeLook::Tint(_) => "zero".to_owned(),
        };
        Some(Widget {
            source,
            kind: WidgetKind::Bitmap {
                bitmap: Some(self.bitmap?),
                sequence: usize::try_from(self.sequence).unwrap_or(0),
                manual: None,
                mirror_horizontal: false,
                mirror_vertical: false,
                flip: [false, false],
                permute: false,
                extend_border: false,
            },
            base: Base {
                name: name.to_owned(),
                external_inputs: [input, "zero".to_owned()],
                flat: true,
                placements: vec![place(anchor, self.spot)],
                ce: Some(self.look),
                ..Base::default()
            },
        })
    }
}

/// An `rgb_color` as 0 to 1.
fn rgb_parts(color: RgbColor) -> [f32; 3] {
    let [_, r, g, b] = color.0.to_be_bytes().map(|channel| f32::from(channel) / 255.0);
    [r, g, b]
}

/// How a number is written: what an ammo count's fields and the grenade
/// count's share.
struct Number {
    spot: Spot,
    color: ArgbColor,
    digits: i8,
    decimals: i8,
    leading_zeros: bool,
    trailing_m: bool,
    only_zoomed: bool,
}

/// Zoomed in, by either level.
fn zoomed() -> StateTree {
    vec![["zoom lvl 1", "zoom lvl 2"].map(|name| Condition { name: name.to_owned(), invert: false }).to_vec()]
}

/// A HUD as it is read.
#[derive(Default)]
struct Hud {
    definition: HudDefinition,
    /// The digits' `bitmap digit width`: a number's offset is the right edge
    /// of its first digit's cell (measured on an MCC capture: the ammo and
    /// grenade counts sit a cell left of their offsets).
    digit_cell: f32,
    /// The child HUD being read, whose path its widgets' fields carry.
    child: Option<String>,
    /// Read for a split screen, whose own elements show in place of the full
    /// screen's.
    split: bool,
}

impl Hud {
    /// Adds `widget` to `group`, its fields found by `steps` (and `run`) in
    /// the tag being read.
    fn add(&mut self, group: &str, widget: Option<Widget>, steps: &[(&'static str, usize)], run: Option<usize>) {
        if let Some(mut widget) = widget {
            widget.base.fields_at = Some(Arc::new(FieldsAt { hud: self.child.clone(), steps: steps.to_vec(), run }));
            self.definition.add(group, widget);
        }
    }

    /// The game value `input` written in the game globals' digits (font 0,
    /// `hud digits definition`), tinted, starting a digit cell left of its
    /// offset.
    fn number(&self, number: &Number, name: &str, anchor: &str, input: &str, source: (&'static str, usize)) -> Widget {
        let count = |digits: i8| usize::try_from(digits).unwrap_or(0);
        let format = TextFormat {
            number: true,
            digits: if number.leading_zeros { count(number.digits) } else { 0 },
            decimals: count(number.decimals),
            meters: number.trailing_m,
            ..TextFormat::default()
        };
        let mut placement = place(anchor, number.spot);
        placement.offset.i -= self.digit_cell;
        if let Some(write) = &mut placement.write {
            Arc::make_mut(write).shift.i += self.digit_cell;
        }
        let mut base = Base {
            name: name.to_owned(),
            external_inputs: [input.to_owned(), "zero".to_owned()],
            flat: true,
            placements: vec![placement],
            ce: Some(CeLook::Tint(argb_parts(number.color))),
            ..Base::default()
        };
        // Shown only zoomed in (a sniper's range), as a scope mask is.
        if number.only_zoomed {
            base.states.active = zoomed();
        }
        Widget { source, base, kind: WidgetKind::Text { font: 0, input: input.to_owned(), format } }
    }

    /// A unit's: its background, shield and health panels and motion
    /// sensor, in that order, then its auxiliary overlays and meters. The
    /// motion sensor always sits at the bottom left.
    fn unit(&mut self, unit: &unhi::UnitHudInterfaceBlockStruct) {
        let anchor = unit.anchor.name().unwrap_or_default();
        let background = Sprite::tinted(spot!(unit), &unit.interface_bitmap, unit.default_color, unit.sequence_index);
        let shield = Sprite::tinted(
            spot!(unit, anchor_offset_2, width_scale_2, height_scale_2),
            &unit.interface_bitmap_2,
            unit.default_color_2,
            unit.sequence_index_2,
        );
        let shield_meter = Sprite::meter(
            spot!(unit, anchor_offset_3, width_scale_3, height_scale_3),
            &unit.meter_bitmap,
            unit.sequence_index_3,
            meter!(unit, "unit shield".to_owned(), unit_meter_scale(unit.value_scale, 255.0)),
        );
        let health = Sprite::tinted(
            spot!(unit, anchor_offset_4, width_scale_4, height_scale_4),
            &unit.interface_bitmap_3,
            unit.default_color_3,
            unit.sequence_index_4,
        );
        let health_meter = Sprite::meter(
            spot!(unit, anchor_offset_5, width_scale_5, height_scale_5),
            &unit.meter_bitmap_2,
            unit.sequence_index_5,
            meter!(
                unit,
                [color_at_meter_minimum_2, color_at_meter_maximum_2, empty_color_2, minumum_meter_value_2,
                    alpha_multiplier_2, alpha_bias_2, opacity_2, translucency_2, min_alpha_2],
                "unit health".to_owned(),
                unit_meter_scale(unit.value_scale_2, 8.0),
                Some(HealthColors {
                    medium: rgb_parts(unit.medium_health_left_color),
                    medium_below: unit.max_color_health_fraction_cutoff,
                    least_below: unit.min_color_health_fraction_cutoff,
                })
            ),
        );
        let sensor_background = Sprite::tinted(
            spot!(unit, anchor_offset_6, width_scale_6, height_scale_6),
            &unit.interface_bitmap_4,
            unit.default_color_4,
            unit.sequence_index_6,
        );
        let sensor_foreground = Sprite::tinted(
            spot!(unit, anchor_offset_7, width_scale_7, height_scale_7),
            &unit.interface_bitmap_5,
            unit.default_color_5,
            unit.sequence_index_7,
        );
        let elements = [
            ("hud background", "panels", anchor, background),
            ("shield background", "shield", anchor, shield),
            ("shield meter", "shield", anchor, shield_meter),
            ("health background", "health", anchor, health),
            ("health meter", "health", anchor, health_meter),
            ("motion sensor background", "motion sensor", "bottom left", sensor_background),
            ("motion sensor foreground", "motion sensor", "bottom left", sensor_foreground),
        ];
        for (index, (name, group, anchor, sprite)) in elements.into_iter().enumerate() {
            self.add(group, sprite.widget(name, anchor, ("elements", index)), &[], Some(index));
        }
        let overlay_anchor = unit.anchor_2.name().unwrap_or_default();
        for (index, overlay) in unit.overlays.iter().enumerate() {
            let sprite = Sprite::tinted(spot!(overlay), &overlay.interface_bitmap, overlay.default_color, overlay.sequence_index);
            let widget = sprite.widget(&format!("overlay {index}"), overlay_anchor, ("overlays", index));
            self.add("overlays", widget, &[("overlays", index)], None);
        }
        for (index, meter) in unit.meters.iter().enumerate() {
            // Shown only while in use, as the integrated light is.
            if meter.flags_2.contains(unhi::UnitHudAuxilaryPanelBlockStructFlags2::ShowOnlyWhenActive) {
                continue;
            }
            let name = meter.r#type.name().unwrap_or_default();
            let parts = [
                Sprite::tinted(spot!(meter), &meter.interface_bitmap, meter.default_color, meter.sequence_index),
                Sprite::meter(
                    spot!(meter, anchor_offset_2, width_scale_2, height_scale_2),
                    &meter.meter_bitmap,
                    meter.sequence_index_2,
                    meter!(meter, "unit health".to_owned(), f32::from(meter.value_scale)),
                ),
            ];
            for (part, sprite) in parts.into_iter().enumerate() {
                let widget = sprite.widget(name, anchor, ("meters", index * 2 + part));
                self.add("meters", widget, &[("meters", index)], Some(part));
            }
        }
    }

    /// A weapon's static, meter, number and overlay elements, its scope
    /// masks and its aiming crosshair.
    fn weapon(&mut self, hud: &WeaponHud) {
        use wphi::WeaponHudStaticBlockStructAnchor as Anchor;
        use wphi::WeaponHudStaticBlockStructCanUseOnMapType as Screens;
        let parent = hud.anchor.name().unwrap_or_default();
        let anchor_of = |anchor: Option<Anchor>| match anchor {
            None | Some(Anchor::FromParent) => parent,
            Some(anchor) => anchor.name(),
        };
        // Made for the other kind of screen, full or split.
        let other = if self.split { Screens::Fullscreen } else { Screens::Splitscreen };
        let fits = |screens: Option<Screens>| screens != Some(other);
        for (index, item) in hud.static_elements.iter().enumerate().filter(|(_, item)| fits(item.can_use_on_map_type.get())) {
            let sprite = Sprite::tinted(spot!(item), &item.interface_bitmap, item.default_color, item.sequence_index);
            let widget = sprite.widget(&format!("static {index}"), anchor_of(item.anchor.get()), ("static elements", index));
            self.add("weapon", widget, &[("static elements", index)], None);
        }
        for (index, item) in hud.meter_elements.iter().enumerate().filter(|(_, item)| fits(item.can_use_on_map_type.get())) {
            let state = item.state_attached_to.name().unwrap_or_default();
            // 0x641170: heat is in 255ths and remaining age in hundredths.
            let scale = match state {
                "heat" => 255.0,
                "age" => 100.0,
                _ => 1.0,
            };
            let sprite = Sprite::meter(
                spot!(item),
                &item.meter_bitmap,
                item.sequence_index,
                meter!(item, format!("weapon {state}"), scale),
            );
            let widget = sprite.widget(&format!("meter {index}"), anchor_of(item.anchor.get()), ("meter elements", index));
            self.add("weapon", widget, &[("meter elements", index)], None);
        }
        for (index, item) in hud.number_elements.iter().enumerate().filter(|(_, item)| fits(item.can_use_on_map_type.get())) {
            use wphi::WeaponHudNumberBlockStructFlags as Flag;
            let number = Number {
                spot: spot!(item),
                color: item.default_color,
                digits: item.maximum_number_of_digits,
                decimals: item.number_of_fractional_digits,
                leading_zeros: item.flags.contains(Flag::ShowLeadingZeros),
                trailing_m: item.flags.contains(Flag::DrawATrailingM),
                only_zoomed: item.flags.contains(Flag::OnlyShowWhenZoomed),
            };
            // Divided by the clip size, a count of magazines.
            let by_clip = wphi::WeaponHudNumberBlockStructWeaponSpecificFlags::DivideNumberByClipSize;
            let input = if item.weapon_specific_flags.contains(by_clip) {
                "weapon magazines".to_owned()
            } else {
                format!("weapon {}", item.state_attached_to.name().unwrap_or_default())
            };
            let anchor = anchor_of(item.anchor.get());
            let widget = self.number(&number, &format!("number {index}"), anchor, &input, ("number elements", index));
            self.add("weapon", Some(widget), &[("number elements", index)], None);
        }
        for (index, item) in hud.overlay_elements.iter().enumerate().filter(|(_, item)| fits(item.can_use_on_map_type.get())) {
            use wphi::WeaponHudOverlayBlockStructRType as Shown;
            let anchor = anchor_of(item.anchor.get());
            for (part, overlay) in item.overlays.iter().enumerate() {
                // Those that show with the weapon at rest.
                if !overlay.r#type.contains(Shown::ShowAlways) && !overlay.r#type.contains(Shown::ShowOnDefault) {
                    continue;
                }
                let sprite = Sprite::of_sheet(spot!(overlay), &item.overlay_bitmap, overlay.default_color, overlay.sequence_index);
                let widget = sprite.widget(&format!("overlay {index}.{part}"), anchor, ("overlay elements", index));
                self.add("weapon", widget, &[("overlay elements", index), ("Overlays", part)], None);
            }
        }
        for (index, effect) in hud.screen_effect.iter().enumerate() {
            self.scope_mask(index, effect);
        }
        for (index, crosshair) in hud.crosshairs.iter().enumerate() {
            let aims = crosshair.crosshair_type.get() == Some(wphi::WeaponHudCrosshairBlockStructCrosshairType::Aim);
            if aims && fits(crosshair.can_use_on_map_type.get()) {
                self.crosshair(index, crosshair);
            }
        }
    }

    /// A scope mask, over the whole screen while zoomed in. Only its alpha
    /// darkens: its colours (a grey plate round a white frame) never show, so
    /// it draws black.
    fn scope_mask(&mut self, index: usize, effect: &wphi::GlobalHudScreenEffectDefinitionStruct) {
        let mask = Sprite {
            spot: Spot { offset: RealVector2d::ZERO, scale: RealVector2d::ZERO },
            bitmap: named(if self.split { &effect.mask_splitscreen.path } else { &effect.mask_fullscreen.path }),
            look: CeLook::Tint([0.0, 0.0, 0.0, 1.0]),
            sequence: 0,
        };
        let Some(mut widget) = mask.widget(&format!("scope mask {index}"), "center", ("screen effect", index)) else { return };
        widget.base.fills_screen = true;
        widget.base.placements.clear();
        // The mask's own `flags`, the first of the effect's four.
        if effect.flags.contains(wphi::GlobalHudScreenEffectDefinitionStructFlags::OnlyWhenZoomed) {
            widget.base.states.active = zoomed();
        }
        self.definition.add("scope", widget);
    }

    fn crosshair(&mut self, index: usize, crosshair: &wphi::WeaponHudCrosshairBlockStruct) {
        for (part, overlay) in crosshair.crosshair_overlays.iter().enumerate() {
            if overlay.flags.contains(wphi::WeaponHudCrosshairItemBlockStructFlags::ShowOnlyWhenZoomed) {
                continue;
            }
            let mut sprite =
                Sprite::of_sheet(spot!(overlay), &crosshair.crosshair_bitmap, overlay.default_color, overlay.sequence_index);
            // A crosshair's colour leaves its alpha at nothing: it shows
            // whole.
            if let CeLook::Tint(tint) = &mut sprite.look
                && tint[3] == 0.0
            {
                tint[3] = 1.0;
            }
            let widget = sprite.widget(&format!("crosshair {part}"), "crosshair", ("crosshairs", index));
            self.add("crosshair", widget, &[("crosshairs", index), ("Crosshair overlays", part)], None);
        }
    }

    /// The grenades': their background and the total's, the total, then the
    /// overlays shown at rest.
    fn grenades(&mut self, hud: &grhi::GrenadeHudInterfaceBlockStruct) {
        use grhi::{GrenadeHudInterfaceBlockStructFlags as Flag, GrenadeHudOverlayBlockStructRType as Shown};
        let anchor = hud.anchor.name().unwrap_or_default();
        let background = Sprite::tinted(spot!(hud), &hud.interface_bitmap, hud.default_color, hud.sequence_index);
        self.add("grenades", background.widget("background", anchor, ("elements", 0)), &[], Some(0));
        let total_background = Sprite::tinted(
            spot!(hud, anchor_offset_2, width_scale_2, height_scale_2),
            &hud.interface_bitmap_2,
            hud.default_color_2,
            hud.sequence_index_2,
        );
        self.add("grenades", total_background.widget("total background", anchor, ("elements", 1)), &[], Some(1));
        let total = Number {
            spot: spot!(hud, anchor_offset_3, width_scale_3, height_scale_3),
            color: hud.default_color_3,
            digits: hud.maximum_number_of_digits,
            decimals: hud.number_of_fractional_digits,
            leading_zeros: hud.flags.contains(Flag::ShowLeadingZeros),
            trailing_m: hud.flags.contains(Flag::DrawATrailingM),
            only_zoomed: hud.flags.contains(Flag::OnlyShowWhenZoomed),
        };
        let widget = self.number(&total, "count", anchor, "unit grenade count", ("elements", 2));
        self.add("grenades", Some(widget), &[], Some(2));
        for (index, overlay) in hud.overlays.iter().enumerate() {
            if !overlay.r#type.contains(Shown::ShowAlways) && !overlay.r#type.contains(Shown::ShowOnDefault) {
                continue;
            }
            let sprite = Sprite::of_sheet(spot!(overlay), &hud.overlay_bitmap, overlay.default_color, overlay.sequence_index);
            let widget = sprite.widget(&format!("overlay {index}"), anchor, ("Overlays", index));
            self.add("grenades", widget, &[("Overlays", index)], None);
        }
    }
}

/// Where an element sits: its anchor's corner, the same corner of its
/// sprite, and its offset, counted inward across from that corner and
/// down the screen whichever its corner (measured on an MCC capture: the
/// motion sensor's 20 at the bottom left sits it lower). The centre
/// anchor counts from the sprite's top left.
fn place(anchor: &str, spot: Spot) -> Placement {
    let anchor = anchor.replace('_', " ");
    let (x, y) = match anchor.as_str() {
        "top right" => (1.0, -1.0),
        "bottom left" => (-1.0, 1.0),
        "bottom right" => (1.0, 1.0),
        "top center" => (0.0, -1.0),
        "bottom center" => (0.0, 1.0),
        "left center" => (-1.0, 0.0),
        "right center" => (1.0, 0.0),
        "center" | "crosshair" => (0.0, 0.0),
        _ => (-1.0, -1.0),
    };
    // A crosshair centres on the screen's middle; another element anchored
    // there hangs from its sprite's top left.
    let centred = anchor == "center";
    let origin = if centred { -RealVector2d::ONE } else if anchor == "crosshair" { RealVector2d::ZERO } else { RealVector2d { i: x, j: y } };
    // Inward from the right edge is left.
    let inward = |axis: f32, value: f32| if axis > 0.0 { -value } else { value };
    Placement {
        // CE's elements have one placement.
        modes: ScreenModes::ALL,
        anchor: if centred { "crosshair".to_owned() } else { anchor },
        origin,
        offset: RealVector2d { i: inward(x, spot.offset.i), j: spot.offset.j },
        // CE finishes a nonpositive stored scale as 1 (0x5A7970, 0x5A7D30, 0x5A7E60).
        scale: RealVector2d::from_fn(|axis| {
            let scale = spot.scale[axis];
            if scale <= 0.0 { 1.0 } else { scale }
        }),
        index: 0,
        templated: false,
        write: Some(Arc::new(PlacementWrite {
            offset: "anchor offset".to_owned(),
            origin: None,
            sign: RealVector2d { i: if x > 0.0 { -1.0 } else { 1.0 }, j: 1.0 },
            shift: RealVector2d::ZERO,
        })),
    }
}

/// 0x63E810 supplies a default scale only for the two primary unit meters.
fn unit_meter_scale(stored: i16, default: f32) -> f32 {
    if stored == 0 { default } else { f32::from(stored) }
}
