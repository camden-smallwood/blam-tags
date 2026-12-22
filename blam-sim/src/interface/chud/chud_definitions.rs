//! What a HUD's tag says: its widgets, each placed, shown, animated and
//! shaded, in the collections that group them. [`HudDefinition`] reads
//! Halo 3's, ODST's and Reach's `chud_definition`; Halo 2's and CE's readers
//! fill the same shape.
//!
//! A Reach widget's placement, state, animation and render data are either
//! its own or a template tag's (`chud_widget_*_template`): the template wins
//! when the widget names one, as Reach's tools read them.

use std::sync::Arc;

use blam_tags::{TagFieldData, TagFile, TagStruct};
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint2d, RealVector2d};
use blam_tags_definitions::interface::chud::chud_definitions as chud;
use blam_tags_definitions::interface::chud::chud_globals_definitions::ChudCurvatureInfoSupportedResFlags;
use blam_tags_definitions::runtime::{EnumStorage, FlagStorage, TagEnum, TagFlags, TagOptionList, TagReference, TagStructDecode};

use super::{argb_parts, named, real_argb_parts};
use crate::tag_files::load_steps::LoadStepContext;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};

/// The screen modes a placement or curvature can cover
/// (`chud_curvature_res_flags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScreenMode {
    FullscreenWide,
    FullscreenStandard,
    Halfscreen,
    QuarterscreenWide,
    QuarterscreenStandard,
}

impl ScreenMode {
    /// The player's window's shape, width over height.
    pub fn aspect(self) -> f32 {
        match self {
            Self::FullscreenWide | Self::QuarterscreenWide => 16.0 / 9.0,
            Self::FullscreenStandard | Self::QuarterscreenStandard => 4.0 / 3.0,
            // The top half of a widescreen television.
            Self::Halfscreen => 32.0 / 9.0,
        }
    }

    /// How many players' windows split the screen across and down.
    pub fn split(self) -> RealVector2d {
        match self {
            Self::FullscreenWide | Self::FullscreenStandard => RealVector2d::ONE,
            Self::Halfscreen => RealVector2d { i: 1.0, j: 2.0 },
            Self::QuarterscreenWide | Self::QuarterscreenStandard => RealVector2d { i: 2.0, j: 2.0 },
        }
    }

    /// Whether other players share the screen.
    pub fn is_split(self) -> bool {
        !matches!(self, Self::FullscreenWide | Self::FullscreenStandard)
    }

    /// The conditions that hold in this mode: Reach's `chud_state_enum`
    /// one, then Halo 3's `window state` bits for it (480p and 480i both
    /// standard).
    pub fn conditions(self) -> &'static [&'static str] {
        match self {
            Self::FullscreenWide => &["fullscreen wide", "720p fullscreen"],
            Self::FullscreenStandard => &["fullscreen standard", "480p fullscreen", "480i fullscreen"],
            Self::Halfscreen => &["halfscreen", "720p halfscreen", "480 halfscreen"],
            Self::QuarterscreenWide => &["quarterscreen wide", "720p quarterscreen"],
            Self::QuarterscreenStandard => &["quarterscreen standard", "480p quarterscreen", "480i quarterscreen"],
        }
    }

    /// Every mode.
    pub const ALL: [ScreenMode; 5] = [
        Self::FullscreenWide,
        Self::FullscreenStandard,
        Self::Halfscreen,
        Self::QuarterscreenWide,
        Self::QuarterscreenStandard,
    ];

    /// The mode a condition or flag names, if it names one.
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.conditions().contains(&name))
    }
}

/// The screen modes a placement or curvature covers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScreenModes([bool; ScreenMode::ALL.len()]);

impl ScreenModes {
    /// None of them.
    pub const NONE: Self = Self([false; ScreenMode::ALL.len()]);
    /// Every one.
    pub const ALL: Self = Self([true; ScreenMode::ALL.len()]);

    pub const fn of(modes: &[ScreenMode]) -> Self {
        let mut all = Self::NONE;
        let mut index = 0;
        while index < modes.len() {
            all.0[modes[index] as usize] = true;
            index += 1;
        }
        all
    }

    pub fn covers(self, mode: ScreenMode) -> bool {
        self.0[mode as usize]
    }

    /// Those a Reach `window state` or a curvature's `res flags` sets: Halo
    /// 3's and ODST's name a standard screen's 480p and 480i apart.
    pub(super) fn of_flags<S: FlagStorage>(flags: &TagFlags<ChudCurvatureInfoSupportedResFlags, S>) -> Self {
        use ChudCurvatureInfoSupportedResFlags as Flag;
        let mut all = Self::NONE;
        for flag in flags.iter() {
            let mode = match flag {
                Flag::V0720pFullscreen => ScreenMode::FullscreenWide,
                Flag::V2480pFullscreen | Flag::V3480iFullscreen => ScreenMode::FullscreenStandard,
                Flag::V1720pHalfscreen | Flag::V5480Halfscreen => ScreenMode::Halfscreen,
                Flag::V4720pQuarterscreen => ScreenMode::QuarterscreenWide,
                Flag::V6480pQuarterscreen | Flag::V7480iQuarterscreen => ScreenMode::QuarterscreenStandard,
            };
            all.0[mode as usize] = true;
        }
        all
    }
}

/// One condition of a state tree, perhaps inverted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Condition {
    /// As `chud_state_enum` names it: `"zoomed"`.
    pub name: String,
    pub invert: bool,
}

/// One of a widget's Active, Flash or Hidden trees: every group must hold,
/// and a group holds when any of its conditions does. Empty means unset.
pub type StateTree = Vec<Vec<Condition>>;

#[derive(Debug, Clone, Default)]
pub struct States {
    pub active: StateTree,
    pub flash: StateTree,
    pub hidden: StateTree,
}

impl States {
    /// Every condition any of the three trees names.
    pub fn conditions(&self) -> impl Iterator<Item = &Condition> {
        [&self.active, &self.flash, &self.hidden]
            .into_iter()
            .flatten()
            .flatten()
    }
}

/// Where a widget or collection sits in one or more screen modes.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// The `window state`s it covers; none means it is the default.
    pub modes: ScreenModes,
    /// As `chud_anchor_type_enum` names it: `"top right"`, `"crosshair"`.
    pub anchor: String,
    /// The pivot, -1 to 1 on each axis from the left or top edge.
    pub origin: RealVector2d,
    pub offset: RealVector2d,
    /// 0 on an axis means 1.
    pub scale: RealVector2d,
    /// Its element of its `placement data` block.
    pub index: usize,
    /// It comes from a placement template another tag holds, which other
    /// widgets may share: an editor moving one leaves it be.
    pub templated: bool,
    /// Halo 2's and CE's: the fields of its widget an editor writes a move
    /// into, which aren't a `placement data` element.
    pub write: Option<Arc<PlacementWrite>>,
}

/// How a move of a Halo 2 or CE placement is written: its offset (and
/// registration point, Halo 2's) fields of the widget's own, found as
/// [`FieldsAt`] says. A placement's offset is `sign` times the stored one,
/// less `shift` (CE counts inward from a right anchor, and starts a number
/// a digit cell left of its offset).
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementWrite {
    pub offset: String,
    /// A registration point: a share of the sprite, 0 to 1, where the
    /// placement's origin runs -1 to 1.
    pub origin: Option<String>,
    pub sign: RealVector2d,
    pub shift: RealVector2d,
}

impl PlacementWrite {
    /// The stored offset for a placement's `offset`, whole units.
    pub fn stored(&self, offset: RealVector2d) -> RealVector2d {
        RealVector2d::from_fn(|axis| (self.sign[axis] * (offset[axis] + self.shift[axis])).round())
    }
}

/// Where a Halo 2 or CE widget's fields sit in its tag, which groups them
/// by anchor rather than in blocks of its own: an editor shows them
/// and writes into them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FieldsAt {
    /// The tag they're in, where it isn't the HUD read (a CE weapon HUD's
    /// child).
    pub hud: Option<String>,
    /// The blocks from the tag's root to its element, and the element.
    pub steps: Vec<(&'static str, usize)>,
    /// CE's fixed elements: the run of the element's fields from its
    /// `n`th `anchor offset` to the next; `None` for the whole element.
    pub run: Option<usize>,
}

/// How a widget is shaded: its shader type and what feeds its inputs.
#[derive(Debug, Clone, Default)]
pub struct Render {
    /// That type's name (`meter`, `crosshair`), which names its file.
    pub shader_name: String,
    pub custom_colors: [[f32; 4]; 4],
    pub custom_scalars: [f32; 4],
    /// `chud_render_color_output_enum` names for outputs A to F.
    pub color_outputs: [String; 6],
    /// `chud_render_scalar_output_enum` names for outputs A to F.
    pub scalar_outputs: [String; 6],
    /// `render_blend_mode`'s name: `"alpha blend"`.
    pub blend: String,
}

/// What a widget draws.
#[derive(Debug, Clone)]
pub enum WidgetKind {
    Bitmap {
        bitmap: Option<String>,
        sequence: usize,
        /// `manual texture coordinates`: the part of the bitmap it shows,
        /// in pixels (left, top, right, bottom), when set.
        manual: Option<[f32; 4]>,
        mirror_horizontal: bool,
        mirror_vertical: bool,
        /// Halo 2's `flip horizontally` and `flip vertically`: drawn turned
        /// over in place, across and down.
        flip: [bool; 2],
        /// `auto permute external input1`: in a collection drawn once per
        /// datasource entry, each copy shows the sequence that many past
        /// `sequence` (the frag's schematic, then the plasma's).
        permute: bool,
        /// `extend border`: its edge pixels stretch out past the screen (a
        /// scope's dark surround).
        extend_border: bool,
    },
    /// A string from the HUD's messages, or a number the game gives.
    Text {
        /// The engine's font id (`font type`).
        font: usize,
        /// `input string`: a HUD message's name, or for a number, which
        /// scalar output it shows (`chud_out_a`).
        input: String,
        format: TextFormat,
    },
}

/// How a text widget writes its string (`flags`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextFormat {
    pub number: bool,
    /// Zero-padded to at least this many digits.
    pub digits: usize,
    pub decimals: usize,
    /// Shown as a gain: `+12`.
    pub kudos: bool,
    pub meters: bool,
    pub times: bool,
    pub brackets: bool,
    /// Minutes and seconds: `1:05`.
    pub time: bool,
}

impl Base {
    /// Every game value it reads: its external inputs, then those its
    /// Halo 2 effect follows.
    pub fn reads(&self) -> impl Iterator<Item = &String> {
        let effect = self.h2_effect.iter().flat_map(|effect| effect.reads());
        self.external_inputs.iter().chain(effect).chain(&self.shader_reads)
    }
}

/// The fields widgets and their collections share (`base`).
#[derive(Debug, Clone, Default)]
pub struct Base {
    pub name: String,
    pub sort_layer: i32,
    pub inherit_sort_layer: bool,
    /// `no curvature (and on top)`.
    pub flat: bool,
    /// Halo 3's `die on active`: gone once booted, as the boot-up's wipes
    /// are.
    pub die_on_active: bool,
    /// Stretched over the 4:3 screen it was made for, in the screen's
    /// middle, its left and right edges reaching on out to the sides:
    /// Halo CE's scope masks.
    pub fills_screen: bool,
    /// Halo 2's: the `shader` tag a widget draws with.
    pub h2_shader: Option<String>,
    pub h2_special: super::new_hud_definitions_halo2::SpecialHudType,
    /// Halo CE's way of drawing it: a tinted sprite or a meter.
    pub ce: Option<super::hud_interfaces_halo1::CeLook>,
    /// Halo 2's `effect`: functions that scale, turn and move it.
    pub h2_effect: Option<Arc<super::new_hud_definitions_halo2::H2Effect>>,
    /// The game values a Halo 2 widget's shader reads besides the widget's
    /// own inputs (`hud_elite`, `hud_unit_shield`): its colours' animations.
    pub shader_reads: Vec<String>,
    /// Halo 2's and CE's: where its fields sit in its tag.
    pub fields_at: Option<Arc<FieldsAt>>,
    pub states: States,
    pub placements: Vec<Placement>,
    pub render: Option<Render>,
    /// `chud_render_external_input_enum` names for external inputs A and B:
    /// the game values its animations and shader read.
    pub external_inputs: [String; 2],
    /// The animation it plays while active, which places, turns and fades
    /// it by its input (a crosshair's pieces spreading as it blooms).
    pub active_animation: Option<Arc<HudAnimation>>,
    /// The input belongs to the widget binding, so two widgets can use the
    /// same tracks with different inputs.
    pub active_animation_input: String,
    /// The animation it plays as the HUD boots up (`initializing`), read
    /// with the input [`BOOTED`]: played as the HUD comes up.
    pub boot_animation: Option<Arc<HudAnimation>>,
}

/// One track's keyframes: a time in milliseconds and the value there.
pub type Track<T> = Vec<(f32, T)>;

/// The tracks of a `chud_animation_definition`, shared by the widgets that play it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HudAnimation {
    /// The period computed from all authored tracks by the game's load step.
    pub period_ms: Option<f32>,
    pub position: Track<RealVector2d>,
    /// About the screen's axis, in radians.
    pub rotation: Track<f32>,
    pub scale: Track<RealVector2d>,
    pub alpha: Track<f32>,
    /// The part of its bitmap it shows: scale then offset on each axis
    /// (x scale, y scale, x offset, y offset), in shares of the sprite.
    /// The compass shows 39% of its strip, slid along it as the camera
    /// turns.
    pub texture: Track<[f32; 4]>,
    /// `do not adjust position for scale (AKA the not broken behavior)`:
    /// the animation's slide is in virtual pixels whatever the widget's
    /// scale. Unflagged, the game divides it by the scale.
    pub slide_keeps_scale: bool,
    /// How a `time` animation plays on past its end: held there, from its
    /// start again (`loop`), or back and forth (`loop seesaw`).
    pub repeat: Repeat,
}

/// How a `time` animation plays past its last keyframe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Repeat {
    /// Held at its end: the DMR's zoom needle, swung to 3.0x.
    #[default]
    Once,
    Loop,
    Seesaw,
}

#[derive(Debug, Clone)]
pub struct Widget {
    pub base: Base,
    pub kind: WidgetKind,
    /// Where it sits in its collection: the block (`bitmap widgets`, `text
    /// widgets`) and its element there.
    pub source: (&'static str, usize),
}

#[derive(Debug, Clone)]
pub struct Collection {
    pub base: Base,
    pub widgets: Vec<Widget>,
    /// Its element of its HUD's `widget collections` (a grenade copy keeps
    /// its original's).
    pub source: usize,
    /// Whose HUD it came from, when a biped's shows its weapons' too.
    pub layer: Layer,
    /// The game list it is drawn once per entry of (`"grenades"`), until
    /// [`HudDefinition::repeat_grenades`] makes the copies.
    pub datasource: Option<String>,
}

/// The placeholder Reach's grenade collection names its grenade by, in
/// conditions and inputs: `<grenade> selected`, `<grenade> count`.
const GRENADE: &str = "<grenade>";

/// Whose HUD a collection is part of: the page's own, or a weapon's the
/// unit holds in hand or carries on its back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Layer {
    #[default]
    Own,
    Held,
    /// Halo 2's and Halo 3's second weapon, dual wielded in the left hand.
    Secondary,
    Backpacked,
}

#[derive(Debug, Clone, Default)]
pub struct HudDefinition {
    pub collections: Vec<Collection>,
}

impl HudDefinition {
    /// `widget` added to the collection called `group`, made when it's the
    /// first: Halo 2's and CE's HUDs keep their widgets in none.
    pub fn add(&mut self, group: &str, widget: Widget) {
        match self.collections.iter_mut().find(|collection| collection.base.name == group) {
            Some(collection) => collection.widgets.push(widget),
            None => self.collections.push(Collection {
                base: Base { name: group.to_owned(), ..Base::default() },
                widgets: vec![widget],
                source: self.collections.len(),
                layer: Layer::default(),
                datasource: None,
            }),
        }
    }

    /// Draws each grenade collection once per grenade the game globals
    /// list (`grenades`, by name: "frag grenade"), as the game does: each
    /// copy's conditions and inputs name its grenade in place of
    /// `<grenade>`, and a permuted bitmap shows that grenade's sequence.
    pub fn repeat_grenades(&mut self, grenades: &[String]) {
        let collections = std::mem::take(&mut self.collections);
        for collection in collections {
            if collection.datasource.as_deref() != Some("grenades") {
                self.collections.push(collection);
                continue;
            }
            for (index, grenade) in grenades.iter().enumerate() {
                let mut copy = collection.clone();
                copy.datasource = None;
                name_grenade(&mut copy.base, grenade);
                for widget in &mut copy.widgets {
                    name_grenade(&mut widget.base, grenade);
                    if let WidgetKind::Bitmap { sequence, permute: true, .. } = &mut widget.kind {
                        *sequence += index;
                    }
                }
                self.collections.push(copy);
            }
        }
    }

    /// Every condition any widget or collection names, sorted, once each.
    pub fn conditions(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .collections
            .iter()
            .flat_map(|collection| {
                std::iter::once(&collection.base)
                    .chain(collection.widgets.iter().map(|widget| &widget.base))
            })
            .flat_map(|base| base.states.conditions())
            .map(|condition| condition.name.clone())
            .collect();
        names.sort();
        names.dedup();
        names
    }
}

/// The engine's font id (its `global_font_id`, the font package's own
/// numbering) for a text widget's `font type`, by the option's name: Reach
/// stores the id itself, while Halo 3's and ODST's
/// `chud_widget_text_font_type_enum` lists the same fonts in another order
/// ("full screen hud message" first).
fn font_id(name: &str) -> usize {
    const IDS: [&str; 11] = [
        "terminal",
        "body text",
        "title",
        "super large",
        "large body text",
        "split screen hud message",
        "full screen hud message",
        "english body text",
        "hud number",
        "subtitle",
        "main menu",
    ];
    let name = name.strip_suffix(" font").unwrap_or(name);
    IDS.iter().position(|id| *id == name).unwrap_or(0)
}

/// An enum field's option by name, empty for one its list lacks or a game
/// without the field.
fn option_name<E: TagOptionList, S: EnumStorage>(option: impl Into<Option<TagEnum<E, S>>>) -> String {
    option.into().and_then(|option| option.name()).unwrap_or_default().to_owned()
}

/// A point field's parts, at nothing in a game without it.
fn pair(point: impl Into<Option<RealPoint2d>>) -> RealVector2d {
    point.into().unwrap_or_default().as_vector()
}

fn state_tree(groups: &[chud::ChudWidgetStateAnd]) -> StateTree {
    groups
        .iter()
        .map(|and| {
            and.or
                .iter()
                .map(|or| Condition {
                    name: option_name(or.condition),
                    invert: or.flags.contains(chud::ChudWidgetStateOrFlags::InvertCondition),
                })
                .collect()
        })
        .collect()
}

/// Reach's state trees.
fn read_states(element: &chud::ChudWidgetStateDataBase) -> States {
    States {
        active: state_tree(&element.active_state),
        flash: state_tree(&element.flash_state),
        hidden: state_tree(&element.hidden_state),
    }
}

/// A word of state flags as a group of conditions, any of which will do,
/// added to `tree` where it has any set.
fn add_word<E: TagOptionList, S: FlagStorage>(tree: &mut StateTree, word: Option<TagFlags<E, S>>) {
    let Some(word) = word else { return };
    let group: Vec<Condition> =
        word.iter().map(|flag| Condition { name: flag.name().to_owned(), invert: false }).collect();
    if !group.is_empty() {
        tree.push(group);
    }
}

/// Halo 3's and ODST's state data: a word of flags for each kind of state
/// (game, skin, window, unit zoom, weapon armed...). A widget is active
/// when each word with any bit set has one that holds, so each word is a
/// group of conditions, any of which will do; `hidden state` hides it when
/// one of its bits holds, and the two flash words flash it. ODST's `not
/// hidden state` is what stays up while the PDA hides the rest, and is left
/// out: nothing here opens the PDA.
fn read_flag_states(element: &chud::ChudWidgetStateData) -> States {
    let mut states = States::default();
    macro_rules! active {
        ($($word:ident),* $(,)?) => { $(add_word(&mut states.active, element.$word);)* };
    }
    active!(
        game_state,
        game_state_flags,
        skin_state_flags,
        game_team_and_voice_flags,
        window_state_flags,
        game_engine_state_flags,
        misc_state_flags,
        hindsight_state,
        skull_state,
        survival_round_state,
        survival_wave_state,
        survival_lives_state,
        difficulty_state,
        pda_state,
        sandbox_state_flags,
        hindsight_state_flags,
        unit_armed_state,
        unit_misc_state,
        weapon_impulse_state,
        weapon_armed_state,
        weapon_crosshair_state,
        weapon_misc_state,
    );
    add_word(&mut states.flash, element.non_weapon_flash);
    add_word(&mut states.flash, element.weapon_flash);
    add_word(&mut states.hidden, element.hidden_state);
    states
}

/// Reach's placements, each for the screen modes it names.
fn read_placements(elements: &[chud::ChudWidgetPlacementDataBase], templated: bool) -> Vec<Placement> {
    let authored: Vec<_> = elements
        .iter()
        .enumerate()
        .map(|(index, element)| Placement {
            modes: ScreenModes::of_flags(&element.window_state),
            anchor: option_name(element.anchor_type),
            origin: pair(element.widget_origin),
            offset: pair(element.origin_offset),
            scale: unit_scale(pair(element.widget_scale)),
            index,
            templated,
            write: None,
        })
        .collect();
    let Some(first) = authored.first() else { return authored };

    // Reach 0x140BF1A40 copies the last matching row into each screen slot,
    // using the first row if that mode is not named. Keep its source index
    // and authored origin for editing.
    ScreenMode::ALL.into_iter().map(|mode| {
        let placement = authored.iter().rfind(|placement| placement.modes.covers(mode)).unwrap_or(first);
        Placement { modes: ScreenModes::of(&[mode]), ..placement.clone() }
    }).collect()
}

fn unit_scale(scale: RealVector2d) -> RealVector2d {
    RealVector2d::from_fn(|axis| if scale[axis] == 0.0 { 1.0 } else { scale[axis] })
}

/// Halo 3's and ODST's placements, which name no screen mode.
fn read_flat_placements(elements: &[chud::ChudWidgetPlacementData]) -> Vec<Placement> {
    elements
        .iter()
        .enumerate()
        .map(|(index, element)| Placement {
            modes: ScreenModes::NONE,
            anchor: option_name(element.anchor_type),
            origin: pair(element.widget_origin),
            offset: pair(element.origin_offset),
            scale: unit_scale(pair(element.widget_scale)),
            index,
            templated: false,
            write: None,
        })
        .collect()
}

/// Halo 3's and ODST's render data, which names no blend mode.
fn read_flat_render(data: &chud::ChudWidgetStateData3) -> Render {
    Render {
        shader_name: option_name(data.shader_type),
        custom_colors: [data.custom_color_a, data.custom_color_b, data.custom_color_c, data.custom_color_d].map(|color| color.map_or([0.0; 4], argb_parts)),
        custom_scalars: [data.custom_scalar_a, data.custom_scalar_b, data.custom_scalar_c, data.custom_scalar_d].map(Option::unwrap_or_default),
        color_outputs: [
            data.color_output_a,
            data.color_output_b,
            data.color_output_c,
            data.color_output_d,
            data.color_output_e,
            data.color_output_f,
        ]
        .map(option_name),
        scalar_outputs: [
            data.scalar_output_a,
            data.scalar_output_b,
            data.scalar_output_c,
            data.scalar_output_d,
            data.scalar_output_e,
            data.scalar_output_f,
        ]
        .map(option_name),
        blend: String::new(),
    }
}

/// Reach's render data.
fn read_render(data: &chud::ChudWidgetRenderDataBase) -> Render {
    Render {
        shader_name: option_name(data.shader_type),
        custom_colors: [data.custom_color_a, data.custom_color_b, data.custom_color_c, data.custom_color_d].map(real_argb_parts),
        custom_scalars: [data.custom_scalar_a, data.custom_scalar_b, data.custom_scalar_c, data.custom_scalar_d],
        color_outputs: [
            data.color_output_a,
            data.color_output_b,
            data.color_output_c,
            data.color_output_d,
            data.color_output_e,
            data.color_output_f,
        ]
        .map(option_name),
        scalar_outputs: [
            data.scalar_output_a,
            data.scalar_output_b,
            data.scalar_output_c,
            data.scalar_output_d,
            data.scalar_output_e,
            data.scalar_output_f,
        ]
        .map(option_name),
        blend: option_name(data.alpha_blend_mode),
    }
}

/// Reach 0x140BF4390: insert render data when neither the widget nor its
/// template supplies a row.
fn reach_default_render() -> Render {
    Render {
        shader_name: "anti-alias".to_owned(),
        color_outputs: [
            "primary background", "secondary background", "highlight", "flash", "custom color A", "custom color A",
        ].map(str::to_owned),
        scalar_outputs: std::array::from_fn(|_| "zero".to_owned()),
        blend: "alpha blend".to_owned(),
        ..Render::default()
    }
}

/// Each Reach datasource position row (0x140BF0F80). Unlike a widget's own
/// scale, a datasource's axis defaults to 1 even when it is merely near zero.
pub(crate) fn datasource_positions_postprocess(tag: &mut TagFile, _: &LoadStepContext<'_>) {
    let rows: Vec<_> = tag.root().elements("widget collections").into_iter().enumerate().flat_map(|(collection, widget)| {
        widget.elements("datasource/datasource").into_iter().enumerate().flat_map(move |(datasource, source)| {
            source.elements("positions").into_iter().enumerate().filter_map(move |(position, row)| {
                let TagFieldData::RealPoint2d(mut scale) = row.field("widget scale")?.value()? else { return None };
                let old = scale;
                if scale.x.abs() < 0.0001 {
                    scale.x = 1.0;
                }
                if scale.y.abs() < 0.0001 {
                    scale.y = 1.0;
                }
                (scale.x.to_bits() != old.x.to_bits() || scale.y.to_bits() != old.y.to_bits())
                    .then_some((collection, datasource, position, scale))
            })
        })
    }).collect();
    for (collection, datasource, position, scale) in rows {
        let path = format!("widget collections[{collection}]/datasource/datasource[{datasource}]/positions[{position}]/widget scale");
        if let Some(mut field) = tag.root_mut().field_path_mut(&path) {
            let _ = field.set(TagFieldData::RealPoint2d(scale));
        }
    }
}

/// The input of the animation a widget plays as the HUD boots up: the
/// layout shows the HUD booted, at that animation's end.
pub const BOOTED: &str = "booted";

impl TextFormat {
    fn of_flags<S: FlagStorage>(flags: &TagFlags<chud::ChudWidgetBase4Flags, S>) -> Self {
        use chud::ChudWidgetBase4Flags as Flag;
        let digits = if flags.contains(Flag::Force3DigitNumber) {
            3
        } else if flags.contains(Flag::Force2DigitNumber) {
            2
        } else {
            0
        };
        let decimals = [(Flag::Decimal5Digits, 5), (Flag::Decimal3Digits, 3), (Flag::Decimal2Digits, 2), (Flag::Decimal1Digit, 1)]
            .into_iter()
            .find_map(|(flag, count)| flags.contains(flag).then_some(count))
            .unwrap_or(0);
        Self {
            number: flags.contains(Flag::StringIsANumber),
            digits,
            decimals,
            kudos: flags.contains(Flag::Kudos),
            meters: flags.contains(Flag::PostfixMForMeters),
            times: flags.contains(Flag::PostfixX),
            brackets: flags.contains(Flag::WrapWithBrackets),
            time: flags.contains(Flag::FormatAsTime) || flags.contains(Flag::FormatAsHhMmSsTime),
        }
    }
}

/// Reads one `chud_definition`'s widgets, with the templates and animations
/// they name.
struct Reader<'a> {
    tags: &'a Tags,
    /// The HUD is laid out as Reach lays them out, its data in templates or
    /// blocks of their own.
    templated: bool,
}

impl RuntimeTag for HudAnimation {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        use chud::ChudWidgetBaseFlags as Flag;
        let game = hud_game(cx)?;
        let tag = cx.own()?;
        let (data, _) = chud::ChudWidgetBase::decode_root(tag.root(), game);
        // Milliseconds: whole numbers until Reach.
        let time = |base: &chud::ChudKeyframeBase| {
            base.time_offset_haloreach.or(base.time_offset_ms.map(|time| time as u32 as f32)).unwrap_or_default()
        };
        macro_rules! track {
            ($track:ident, |$key:ident| $value:expr) => {
                data.$track
                    .first()
                    .map(|track| track.keyframe_block.iter().map(|$key| (time(&$key.base), $value)).collect())
            };
        }
        let mut position = track!(position, |key| RealVector2d { i: key.position.x, j: key.position.y });
        let mut rotation = track!(rotation, |key| key.angles.yaw);
        let mut scale = track!(scale, |key| RealVector2d { i: key.scale.i, j: key.scale.j });
        let mut alpha = track!(alpha, |key| key.scalar_value);
        let mut texture = track!(texture, |key| {
            [key.texture_scale.i, key.texture_scale.j, key.texture_offset.i, key.texture_offset.j]
        });
        let period_ms = animation_postprocess(
            game, tag.root(), &mut position, &mut rotation, &mut scale, &mut alpha, &mut texture,
        );
        Ok(Self {
            period_ms,
            position: position.unwrap_or_default(),
            rotation: rotation.unwrap_or_default(),
            scale: scale.unwrap_or_default(),
            alpha: alpha.unwrap_or_default(),
            texture: texture.unwrap_or_default(),
            slide_keeps_scale: data.flags.contains(Flag::DoNotAdjustPositionForScaleAkaTheNotBrokenBehavior),
            repeat: if data.flags.contains(Flag::LoopSeesaw) {
                Repeat::Seesaw
            } else if data.flags.contains(Flag::Loop) {
                Repeat::Loop
            } else {
                Repeat::Once
            },
        })
    }

    fn heap_bytes(&self) -> usize {
        self.position.capacity() * size_of::<(f32, RealVector2d)>()
            + self.rotation.capacity() * size_of::<(f32, f32)>()
            + self.scale.capacity() * size_of::<(f32, RealVector2d)>()
            + self.alpha.capacity() * size_of::<(f32, f32)>()
            + self.texture.capacity() * size_of::<(f32, [f32; 4])>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackRule {
    Halo3,
    Odst,
    Reach,
}

fn repair_track<T: Copy>(keys: &mut Track<T>, rule: TrackRule, zero: T) -> f32 {
    let count = keys.len();
    match (rule, keys.as_slice()) {
        (TrackRule::Halo3, &[(first, value)]) | (TrackRule::Reach, &[(first, value)]) => {
            keys.push((first + 10.0, value));
        }
        (TrackRule::Odst, []) => keys.push((0.0, zero)),
        (TrackRule::Reach, []) => keys.extend([(0.0, zero), (1000.0, zero)]),
        (TrackRule::Halo3 | TrackRule::Odst | TrackRule::Reach, _) => {}
    }
    // Halo 3 computes the period from the original key count, including
    // when it just added a second key to a one-key track.
    let count = if rule == TrackRule::Halo3 { count } else { keys.len() };
    let mut last = 0.0;
    for (index, (time, _)) in keys.iter_mut().take(count).enumerate() {
        if index != 0 && (*time < last || (rule == TrackRule::Halo3 && *time == last)) {
            *time = last + 10.0;
        }
        last = *time;
    }
    last
}

fn extend_track<T: Copy>(track: &mut Option<Track<T>>, end: f32) {
    if let Some(track) = track
        && let Some(&(last, value)) = track.last()
        && last < end
    {
        track.push((end, value));
    }
}

/// MCC Halo 3 0x1408860C0, ODST 0x140912940, Reach 0x140BF0920.
fn animation_postprocess(
    game: GameId,
    root: TagStruct<'_>,
    position: &mut Option<Track<RealVector2d>>,
    rotation: &mut Option<Track<f32>>,
    scale: &mut Option<Track<RealVector2d>>,
    alpha: &mut Option<Track<f32>>,
    texture: &mut Option<Track<[f32; 4]>>,
) -> Option<f32> {
    let rule = match game {
        GameId::Halo3 => TrackRule::Halo3,
        GameId::Halo3Odst => TrackRule::Odst,
        GameId::HaloReach => TrackRule::Reach,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::Halo4
        | GameId::CampaignEvolved | GameId::Halo5 => return None,
    };
    let mut end = [
        position.as_mut().map_or(0.0, |keys| repair_track(keys, rule, RealVector2d::ZERO)),
        rotation.as_mut().map_or(0.0, |keys| repair_track(keys, rule, 0.0)),
        scale.as_mut().map_or(0.0, |keys| repair_track(keys, rule, RealVector2d::ZERO)),
        alpha.as_mut().map_or(0.0, |keys| repair_track(keys, rule, 0.0)),
        texture.as_mut().map_or(0.0, |keys| repair_track(keys, rule, [0.0; 4])),
    ].into_iter().fold(0.0, f32::max);
    // Color, flash and Reach's external inputs do not affect layout directly,
    // but their last keys still set the period of the tracks we draw.
    let other_tracks: &[&str] = if rule == TrackRule::Reach {
        &["color", "flash", "external input A", "external input B"]
    } else {
        &["color", "flash"]
    };
    for name in other_tracks {
        let Some(track) = root.elements(name).into_iter().next() else { continue };
        let mut times = track.elements("keyframes").into_iter().map(|key| {
            let path = "base/time offset";
            let time = match key.field_path(path).and_then(|field| field.value()) {
                Some(TagFieldData::Real(time)) => time,
                Some(TagFieldData::LongInteger(time)) => time as u32 as f32,
                _ => 0.0,
            };
            (time, ())
        }).collect();
        end = end.max(repair_track(&mut times, rule, ()));
    }
    // ODST clamps the end before extending tracks; Halo 3 and Reach do so
    // only when storing the period.
    if rule == TrackRule::Odst {
        end = end.max(10.0);
    }
    extend_track(position, end);
    extend_track(rotation, end);
    extend_track(scale, end);
    extend_track(alpha, end);
    extend_track(texture, end);
    Some(end.max(10.0))
}

/// A Reach widget template, decoded once even when many widgets name it.
pub struct HudTemplate(TemplateData);

enum TemplateData {
    States(Option<States>),
    Placements(Vec<Placement>),
    Animations(Option<(chud::ChudWidgetAnimationBlock, chud::ChudWidgetAnimationBlock)>),
    Render(Option<Box<Render>>),
    Datasource(Option<String>),
}

impl RuntimeTag for HudTemplate {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let game = hud_game(cx)?;
        let tag = cx.own()?;
        let root = tag.root();
        let data = match tag.group().tag.to_be_bytes() {
            [b'w', b's', b'd', b't'] => {
                let (template, _) = chud::ChudWidgetStateDataTemplate::decode_root(root, game);
                TemplateData::States(template.state_data.first().map(read_states))
            }
            [b'w', b'p', b'd', b't'] => {
                let (template, _) = chud::ChudWidgetPlacementDataTemplate::decode_root(root, game);
                TemplateData::Placements(read_placements(&template.placement_data, true))
            }
            [b'w', b'a', b'd', b't'] => {
                let (template, _) = chud::ChudWidgetAnimationDataTemplate::decode_root(root, game);
                TemplateData::Animations(template.animation_data.into_iter().next().map(|data| (data.initializing, data.active)))
            }
            [b'w', b'r', b'd', b't'] => {
                let (template, report) = chud::ChudWidgetRenderDataTemplate::decode_root(root, game);
                let render = template.render_data.first().map(|data| {
                    let mut render = read_render(data);
                    // A template saved before it had a blend mode names none.
                    if report.missing.contains_key("render_data/alpha_blend_mode") {
                        render.blend.clear();
                    }
                    Box::new(render)
                });
                TemplateData::Render(render)
            }
            [b'w', b'd', b's', b't'] => {
                let source = root.elements("datasource").first().and_then(|data| data.read_enum_option("type"));
                TemplateData::Datasource(source)
            }
            _ => return Err(TagLoadError::NotUsable {
                file: cx.key().name.to_string(),
                why: "not a CHUD widget template".into(),
            }),
        };
        Ok(Self(data))
    }

    fn heap_bytes(&self) -> usize {
        match &self.0 {
            TemplateData::States(states) => states.as_ref().map_or(0, states_heap_bytes),
            TemplateData::Placements(placements) => placements_heap_bytes(placements),
            TemplateData::Animations(blocks) => blocks.as_ref().map_or(0, |(boot, active)| {
                boot.animation_tag.path.capacity() + active.animation_tag.path.capacity()
            }),
            TemplateData::Render(render) => render.as_deref().map_or(0, |render| size_of::<Render>() + render_heap_bytes(render)),
            TemplateData::Datasource(source) => source.as_ref().map_or(0, String::capacity),
        }
    }
}

pub(super) fn hud_game(cx: &BuildContext<'_>) -> Result<GameId, TagLoadError> {
    cx.game().ok_or_else(|| TagLoadError::NotUsable {
        file: cx.key().name.to_string(),
        why: "the HUD has no game".into(),
    })
}

#[derive(Default)]
struct Animations {
    active: Option<Arc<HudAnimation>>,
    input: String,
    boot: Option<Arc<HudAnimation>>,
}

impl Reader<'_> {
    fn template(&self, reference: Option<&TagReference>, group: [u8; 4]) -> Option<Arc<HudTemplate>> {
        let path = &reference.filter(|reference| !reference.path.is_empty())?.path;
        self.tags.runtime::<HudTemplate>((u32::from_be_bytes(group), path.as_str()), &()).ok()
    }

    fn animation(&self, reference: &TagReference) -> Option<Arc<HudAnimation>> {
        if reference.path.is_empty() {
            return None;
        }
        self.tags.runtime::<HudAnimation>((b"chad", reference.path.as_str()), &()).ok()
    }

    /// A widget's `active` and `initializing` (boot) animations. A widget
    /// with no active animation rests where its boot animation leaves it:
    /// the boot sequence's wipes, faded out.
    fn animations(
        &self,
        initializing: Option<&chud::ChudWidgetAnimationBlock>,
        active: Option<&chud::ChudWidgetAnimationBlock>,
    ) -> Animations {
        let boot = initializing.and_then(|block| self.animation(&block.animation_tag));
        let (active, input) = match active.filter(|block| !block.animation_tag.path.is_empty()) {
            Some(block) => (self.animation(&block.animation_tag), option_name(block.input_type)),
            None => (boot.clone(), BOOTED.to_owned()),
        };
        Animations { active, input, boot }
    }

    fn base(&self, base: &chud::ChudWidgetBase3) -> Base {
        use chud::ChudWidgetBase3BaseFlags as Flag;
        use chud::ChudWidgetBase3SortLayer as Layer;
        let shared = Base {
            name: base.artist_name.0.clone(),
            flat: base.base_flags.contains(Flag::NoCurvatureAndOnTop),
            die_on_active: base.base_flags.contains(Flag::DieOnActive),
            ..Base::default()
        };
        if self.templated {
            return self.reach_base(base, shared);
        }
        let layer = base.sort_layer.and_then(|layer| layer.get());
        let render = base.render_data.first();
        let Animations { active, input, boot } =
            base.animation_data.first().map(|data| self.animations(data.initializing.as_ref(), data.active.as_ref())).unwrap_or_default();
        Base {
            sort_layer: match layer {
                None | Some(Layer::Background) => 0,
                Some(Layer::Flashes) => 1,
                Some(Layer::Parent) => 2,
                Some(Layer::Middle) => 3,
                Some(Layer::Child) => 4,
                Some(Layer::Foreground) => 5,
                Some(Layer::Inherited) => 6,
                Some(Layer::SavedFilm) => 7,
            },
            inherit_sort_layer: layer == Some(Layer::Inherited),
            states: base.state_data.first().map(read_flag_states).unwrap_or_default(),
            placements: read_flat_placements(&base.placement_data),
            external_inputs: render
                .map(|data| [option_name(data.external_input_a), option_name(data.external_input_b)])
                .unwrap_or_default(),
            render: render.map(read_flat_render),
            active_animation: active,
            active_animation_input: input,
            boot_animation: boot,
            ..shared
        }
    }

    /// Reach's: each kind of data its own or a template's.
    fn reach_base(&self, base: &chud::ChudWidgetBase3, shared: Base) -> Base {
        use chud::ChudWidgetBase3BaseFlags as Flag;
        let states = base.state_data.first().and_then(|data| {
            let template = self.template(data.state_data_template.as_ref(), *b"wsdt");
            match template.as_deref() {
                Some(HudTemplate(TemplateData::States(states))) => states.clone(),
                _ => data.state_data.as_ref()?.first().map(read_states),
            }
        });
        let placements = base.placement_data.first().map(|data| {
            let template = self.template(data.placement_data_template.as_ref(), *b"wpdt");
            match template.as_deref() {
                Some(HudTemplate(TemplateData::Placements(placements))) => placements.clone(),
                _ => read_placements(data.placement_data.as_deref().unwrap_or_default(), false),
            }
        });
        let animations = base.animation_data.first().and_then(|data| {
            let template = self.template(data.animation_data_template.as_ref(), *b"wadt");
            let (boot, active) = match template.as_deref() {
                Some(HudTemplate(TemplateData::Animations(blocks))) => {
                    let (boot, active) = blocks.as_ref()?;
                    (boot, active)
                }
                _ => {
                    let data = data.animation_data.as_ref()?.first()?;
                    (&data.initializing, &data.active)
                }
            };
            Some(self.animations(Some(boot), Some(active)))
        });
        let render = base.render_data.first().and_then(|data| {
            let template = self.template(data.render_data_template.as_ref(), *b"wrdt");
            match template.as_deref() {
                Some(HudTemplate(TemplateData::Render(render))) => render.as_deref().cloned(),
                _ => data.render_data.as_ref()?.first().map(read_render),
            }
        });
        let Animations { active, input, boot } = animations.unwrap_or_default();
        Base {
            sort_layer: base.sort_layer_haloreach.map_or(0, i32::from),
            inherit_sort_layer: base.base_flags.contains(Flag::InheritSortLayer),
            states: states.unwrap_or_default(),
            placements: placements.unwrap_or_default(),
            render: Some(render.unwrap_or_else(reach_default_render)),
            external_inputs: [option_name(base.external_input_a), option_name(base.external_input_b)],
            active_animation: active,
            active_animation_input: input,
            boot_animation: boot,
            ..shared
        }
    }

    fn bitmap_widget(&self, index: usize, widget: &chud::ChudWidgetBitmap) -> Widget {
        use chud::ChudWidgetBitmapFlags as Flag;
        Widget {
            source: ("bitmap widgets", index),
            base: self.base(&widget.base),
            kind: WidgetKind::Bitmap {
                bitmap: named(&widget.bitmap_reference.path),
                sequence: usize::try_from(widget.fullscreen_sequence_index).unwrap_or(0),
                manual: widget.manual_texture_coordinates.and_then(|rect| {
                    // Reach 0x140BEF140 recomputes the runtime bit rather
                    // than trusting the flag saved in the file.
                    let edges = [rect.left, rect.top, rect.right, rect.bottom];
                    edges.iter().any(|&edge| edge != 0).then(|| edges.map(f32::from))
                }),
                mirror_horizontal: widget.flags.contains(Flag::MirrorHorizontal),
                mirror_vertical: widget.flags.contains(Flag::MirrorVertical),
                flip: [false, false],
                permute: widget.flags.contains(Flag::AutoPermuteExternalInput1),
                extend_border: widget.flags.contains(Flag::ExtendBorder),
            },
        }
    }

    fn text_widget(&self, index: usize, widget: &chud::ChudWidgetBase4) -> Widget {
        Widget {
            source: ("text widgets", index),
            base: self.base(&widget.base),
            kind: WidgetKind::Text {
                font: font_id(widget.font_type.name().unwrap_or_default()),
                input: widget.input_string.0.clone(),
                format: TextFormat::of_flags(&widget.flags),
            },
        }
    }
}

impl RuntimeTag for HudDefinition {
    type Params = ScreenMode;
    const LAYER: u8 = layer::MODEL;

    fn build(cx: &BuildContext<'_>, mode: &ScreenMode) -> Result<Self, TagLoadError> {
        let game = hud_game(cx)?;
        let tag = cx.own()?;
        Ok(match game {
            GameId::HaloCe => super::hud_interfaces_halo1::read_ce_hud_definition(cx, &tag, *mode),
            GameId::Halo2 => super::new_hud_definitions_halo2::read_h2_hud_definition(&tag, *mode),
            GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4
            | GameId::CampaignEvolved | GameId::Halo5 => read_gen3_hud(cx, &tag, game),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.collections.capacity() * size_of::<Collection>()
            + self.collections.iter().map(|collection| {
                base_heap_bytes(&collection.base)
                    + collection.datasource.as_ref().map_or(0, String::capacity)
                    + collection.widgets.capacity() * size_of::<Widget>()
                    + collection.widgets.iter().map(|widget| {
                        base_heap_bytes(&widget.base) + match &widget.kind {
                            WidgetKind::Bitmap { bitmap, .. } => bitmap.as_ref().map_or(0, String::capacity),
                            WidgetKind::Text { input, .. } => input.capacity(),
                        }
                    }).sum::<usize>()
            }).sum::<usize>()
    }
}

fn states_heap_bytes(states: &States) -> usize {
    [&states.active, &states.flash, &states.hidden].into_iter().map(|tree| {
        tree.capacity() * size_of::<Vec<Condition>>()
            + tree.iter().map(|group| {
                group.capacity() * size_of::<Condition>() + group.iter().map(|condition| condition.name.capacity()).sum::<usize>()
            }).sum::<usize>()
    }).sum()
}

fn placements_heap_bytes(placements: &Vec<Placement>) -> usize {
    placements.capacity() * size_of::<Placement>()
        + placements.iter().map(|placement| {
            placement.anchor.capacity() + placement.write.as_ref().map_or(0, |write| {
                size_of::<PlacementWrite>() + write.offset.capacity() + write.origin.as_ref().map_or(0, String::capacity)
            })
        }).sum::<usize>()
}

fn render_heap_bytes(render: &Render) -> usize {
    render.shader_name.capacity() + render.blend.capacity()
        + render.color_outputs.iter().chain(&render.scalar_outputs).map(String::capacity).sum::<usize>()
}

fn base_heap_bytes(base: &Base) -> usize {
    base.name.capacity()
        + states_heap_bytes(&base.states)
        + placements_heap_bytes(&base.placements)
        + base.render.as_ref().map_or(0, render_heap_bytes)
        + base.external_inputs.iter().map(String::capacity).sum::<usize>()
        + base.active_animation_input.capacity()
        + base.h2_shader.as_ref().map_or(0, String::capacity)
        + base.fields_at.as_ref().map_or(0, |at| {
            size_of::<FieldsAt>() + at.hud.as_ref().map_or(0, String::capacity)
                + at.steps.capacity() * size_of::<(&'static str, usize)>()
        })
}

fn read_gen3_hud(tags: &Tags, tag: &TagFile, game: GameId) -> HudDefinition {
    let (mut definition, report) = chud::ChudDefinitionInfo::decode_root(tag.root(), game);
    let mut templated = game == GameId::HaloReach;
    // Reach's kit still holds HUDs saved in Halo 3's layout (the Ghost's and
    // Banshee's crosshairs), whose widgets have no inputs of their own.
    if templated && report.missing.contains_key("widget_collections/base/external_input_a") {
        definition = chud::ChudDefinitionInfo::decode_root(tag.root(), GameId::Halo3).0;
        templated = false;
    }
    let reader = Reader { tags, templated };
    let raw_collections = if templated { tag.root().elements("widget collections") } else { Vec::new() };
    let collections = definition
        .widget_collections
        .iter()
        .enumerate()
        .map(|(source, collection)| {
            let bitmaps = collection.bitmap_widgets.iter().enumerate().map(|(index, widget)| reader.bitmap_widget(index, widget));
            let texts = collection.text_widgets.iter().enumerate().map(|(index, widget)| reader.text_widget(index, widget));
            let template = raw_collections.get(source)
                .and_then(|collection| collection.field("datasource")?.as_struct()?.reference("datasource template"))
                .and_then(|reference| tags.runtime::<HudTemplate>((b"wdst", reference.name), &()).ok());
            let datasource = match template.as_deref() {
                Some(HudTemplate(TemplateData::Datasource(source))) => source.clone(),
                _ => collection.datasource.as_ref()
                    .and_then(|source| source.datasource.first()?.r#type.name())
                    .map(str::to_owned),
            };
            Collection {
                base: reader.base(&collection.base),
                widgets: bitmaps.chain(texts).collect(),
                source,
                layer: Layer::Own,
                datasource,
            }
        })
        .collect();
    HudDefinition { collections }
}

/// `base`'s conditions and inputs with `<grenade>` naming `grenade`.
fn name_grenade(base: &mut Base, grenade: &str) {
    let states = &mut base.states;
    for condition in [&mut states.active, &mut states.flash, &mut states.hidden].into_iter().flatten().flatten() {
        condition.name = condition.name.replace(GRENADE, grenade);
    }
    for input in &mut base.external_inputs {
        *input = input.replace(GRENADE, grenade);
    }
}
