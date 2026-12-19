//! Kit tests: each game's HUDs read and laid out from its editing kit, a
//! kit not set up skipped.

use blam_tags::game::GameId;
use blam_tags::math::{RealPoint2d, RealVector2d};

use super::chud_definitions::{HudDefinition, ScreenMode, TextFormat, WidgetKind, read_hud_definition};
use super::chud_globals_definitions::read_hud_globals;
use super::chud_layout::{Extent, Motion, Pose, Values, anchor_point, boot_length, default_states, lay_out, placement_for, scale_of};
use super::chud_sources::{grenade_names, object_huds};
use super::chud_text::HudText;
use super::hud_interfaces_halo1::{CeLook, ce_hud_globals, load_ce_hud};
use super::new_hud_definitions_halo2::{h2_hud_globals, read_h2_hud_definition};
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::test_kits::{kit_loader, kit_root, kit_source, tags_under};

/// Settled: booted, with no animation playing.
const STILL: Motion = Motion { animate: false, boot: None, clock: f32::INFINITY };

/// A whole bitmap `side` units on each side.
fn square(side: f32) -> Extent {
    Extent { size: RealVector2d::ONE * side, reach: RealVector2d::ONE * side }
}

/// The kit's folder, which holds its fonts: its `tags` folder's parent.
fn kit_folder(source: &blam_tags::tag_file_backends::TagSource) -> Option<&std::path::Path> {
    match source {
        blam_tags::tag_file_backends::TagSource::LooseFolder { root, .. } => root.parent(),
        _ => None,
    }
}

/// Reach's assault rifle HUD reads its templates, and its widgets land on
/// screen in the default game state: some showing, all inside the virtual
/// screen give or take a margin.
#[test]
fn the_assault_rifle_hud_reads_and_lays_out() {
    let Some(source) = kit_source(GameId::HaloReach) else {
        return;
    };
    let loader = kit_loader(&source);
    let tag = loader.load(r"ui\chud\assault_rifle", "chud_definition", *b"chdt").unwrap();
    let hud = read_hud_definition(&loader, &tag);
    let globals = read_hud_globals(&loader, 0);
    assert!(!hud.collections.is_empty());
    assert_eq!(globals.shader_files.len(), 21, "{:?}", globals.shader_files);
    assert_eq!(globals.shader_files[2].as_deref(), Some("chud_meter"));
    let curvature = globals.curvature(ScreenMode::FullscreenWide);
    assert_eq!(curvature.virtual_size.to_array(), [1280.0, 720.0]);
    // Templates fill in placements the widgets leave to them.
    let placed = hud
        .collections
        .iter()
        .flat_map(|collection| &collection.widgets)
        .filter(|widget| !widget.base.placements.is_empty())
        .count();
    assert!(placed > 0);
    let quads = lay_out(&hud, ScreenMode::FullscreenWide, &curvature, &default_states(), &Values::default(), STILL, &|_, _| Some(square(32.0)));
    // The crosshair's five and the ammo area's three, the rest waiting on
    // ammo, a backpack or a zoom.
    assert_eq!(quads.len(), 11);
    // Each widget's shader file is the one its type names, not the
    // globals' entry at its index: the meter is type 1 but `chud_meter` is
    // third in the list.
    let shader_of = |name: &str| {
        let widget = hud.collections.iter().flat_map(|collection| &collection.widgets).find(|widget| widget.base.name == name);
        widget.and_then(|widget| globals.shader_file(widget.base.render.as_ref()?))
    };
    assert_eq!(shader_of("meter"), Some("chud_meter"));
    assert_eq!(shader_of("l_crosshair"), Some("chud_crosshair"));
    // The schematic is a HUD message whose text is the rifle's icon, drawn
    // from the kit's font package at a third of its texels.
    let text = HudText::read(&loader, kit_folder(&source), &hud, &globals);
    let format = TextFormat::default();
    assert_eq!(text.string("assault_rifle", format, 0.0), "\u{e112}");
    let icon = text.image(6, "\u{e112}").expect("the rifle's icon draws");
    assert_eq!(icon.size.to_array(), [135.0, 44.0]);
    assert!(text.image(8, "600").is_some_and(|number| number.size[1] > 20.0));
    assert!(hud.conditions().iter().any(|name| name == "weapon is backpacked"));
}

/// The Spartan's grenade collection draws once per grenade in the game
/// globals, frag then plasma, each naming its grenade and showing its own
/// schematic.
#[test]
fn grenades_draw_once_per_grenade() {
    let Some(source) = kit_source(GameId::HaloReach) else {
        return;
    };
    let loader = kit_loader(&source);
    let tag = loader.load(r"ui\chud\spartan", "chud_definition", *b"chdt").unwrap();
    let mut hud = read_hud_definition(&loader, &tag);
    let grenades = grenade_names(&loader);
    assert_eq!(grenades, ["frag grenade", "plasma grenade"]);
    hud.repeat_grenades(&grenades);
    let copies: Vec<_> = hud.collections.iter().filter(|collection| collection.base.name == "grenades").collect();
    assert_eq!(copies.len(), 2);
    let sequences = copies.iter().map(|copy| match &copy.widgets[0].kind {
        WidgetKind::Bitmap { sequence, .. } => *sequence,
        WidgetKind::Text { .. } => usize::MAX,
    });
    assert_eq!(sequences.collect::<Vec<_>>(), [0, 1]);
    let conditions = hud.conditions();
    assert!(conditions.iter().any(|name| name == "plasma grenade selected"));
    assert!(!conditions.iter().any(|name| name.contains("<grenade>")));
}

/// Each kind of object names its HUDs: a player biped through the globals'
/// player representations (the elite in the Dervish skin), a weapon its
/// own, a vehicle each seat's.
#[test]
fn objects_name_their_huds() {
    let Some(source) = kit_source(GameId::HaloReach) else {
        return;
    };
    let loader = kit_loader(&source);
    let huds = |path: &str, extension: &str, group: [u8; 4]| {
        let tag = loader.load(path, extension, group).unwrap();
        object_huds(&loader, &tag, &format!("{path}.{extension}"))
            .into_iter()
            .map(|choice| (choice.label, choice.path, choice.skin))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        huds(r"objects\characters\elite\elite", "biped", *b"bipd"),
        [("Player HUD".to_owned(), r"ui\chud\elite".to_owned(), 1)]
    );
    assert_eq!(
        huds(r"objects\weapons\rifle\assault_rifle\assault_rifle", "weapon", *b"weap"),
        [("HUD".to_owned(), r"ui\chud\assault_rifle".to_owned(), 0)]
    );
    assert_eq!(
        huds(r"objects\vehicles\human\warthog\warthog", "vehicle", *b"vehi"),
        [("Driver Seat".to_owned(), r"ui\chud\v_driver".to_owned(), 0)]
    );
}

/// The Spartan's boot-up: its wipes and grid cover the screen partway
/// through it, and rest hidden (faded out or slid off the screen) once it
/// is over, whether or not the HUD's animations play.
#[test]
fn the_boot_up_plays_then_rests_hidden() {
    let Some(source) = kit_source(GameId::HaloReach) else {
        return;
    };
    let loader = kit_loader(&source);
    let tag = loader.load(r"ui\chud\spartan", "chud_definition", *b"chdt").unwrap();
    let hud = read_hud_definition(&loader, &tag);
    let curvature = read_hud_globals(&loader, 0).curvature(ScreenMode::FullscreenWide);
    assert!(boot_length(&hud) > 1000.0);
    let boot_alpha = |motion: Motion| {
        lay_out(&hud, ScreenMode::FullscreenWide, &curvature, &default_states(), &Values::default(), motion, &|_, _| Some(square(32.0)))
            .into_iter()
            .filter(|quad| hud.collections[quad.collection].base.name == "boot_sequence")
            // Slid off the screen counts as hidden: the wipes end 400
            // pixels away.
            .filter(|quad| {
                let RealPoint2d { x, y } = quad.transform.apply(RealPoint2d { x: 0.5, y: 0.5 });
                (0.0..=1280.0).contains(&x) && (0.0..=720.0).contains(&y)
            })
            .map(|quad| quad.alpha)
            .fold(0.0, f32::max)
    };
    let settled = f32::INFINITY;
    assert!(boot_alpha(Motion { animate: true, boot: Some(300.0), clock: 300.0 }) > 0.0);
    assert_eq!(boot_alpha(Motion { animate: true, boot: None, clock: settled }), 0.0);
    assert_eq!(boot_alpha(STILL), 0.0);
}

/// Halo 3's Spartan HUD reads as Reach's does: its placements straight off
/// each widget's base, its states from flag words, and its globals' sphere bending
/// the corners onto the safe area's.
#[test]
fn halo_3s_spartan_hud_reads_and_lays_out() {
    let Some(source) = kit_source(GameId::Halo3) else {
        return;
    };
    let loader = kit_loader(&source);
    let tag = loader.load(r"ui\chud\spartan", "chud_definition", *b"chdt").unwrap();
    let hud = read_hud_definition(&loader, &tag);
    let tracker = hud.collections.iter().find(|collection| collection.base.name == "motion_tracker").unwrap();
    let placement = &tracker.base.placements[0];
    assert_eq!(placement.anchor, "bottom left");
    // Offsets count down the screen, as Reach's do.
    assert_eq!(placement.offset.to_array(), [5.0, 3.0]);
    // The shield meter waits on its shield, among other states.
    let shield = hud.collections.iter().find(|collection| collection.base.name == "shield_meter").unwrap();
    assert!(shield.base.states.active.iter().flatten().any(|condition| condition.name == "shield available"));
    let globals = read_hud_globals(&loader, 0);
    let curvature = globals.curvature(ScreenMode::FullscreenWide);
    let sphere = curvature.sphere.unwrap();
    for (corner, expected) in [([0.0, 0.0], [-1.0, -1.0]), ([1.0, 1.0], [1.0, 1.0])] {
        let bent = sphere.bend(RealPoint2d::from(corner));
        assert!((bent[0] - expected[0]).abs() < 1e-3 && (bent[1] - expected[1]).abs() < 1e-3, "{bent:?}");
    }
    assert!(curvature.grenade_spacing > 0.0);
    let quads = lay_out(&hud, ScreenMode::FullscreenWide, &curvature, &default_states(), &Values::default(), STILL, &|_, _| Some(square(32.0)));
    assert!(quads.len() > 5, "{}", quads.len());
}

/// Halo 2's Master Chief HUD: its widgets gathered by anchor, placed by
/// their own offsets, shown by `[Y]` words any of whose bits will do and
/// hidden by any `[N]` bit, on a flat screen 960 units high.
#[test]
fn halo_2s_master_chief_hud_reads_and_lays_out() {
    let Some(source) = kit_source(GameId::Halo2) else {
        return;
    };
    let loader = kit_loader(&source);
    let tag = h2_hud(&loader, "masterchief", r"objects\characters\unsc\masterchief\masterchief");
    let hud = read_h2_hud_definition(&tag, ScreenMode::FullscreenWide);
    let widget = |name: &str| {
        hud.collections
            .iter()
            .flat_map(|collection| &collection.widgets)
            .find(|widget| widget.base.name == name)
            .unwrap()
    };
    let shield = widget("shield_meter");
    assert_eq!(shield.base.placements[0].anchor, "motion sensor");
    assert_eq!(shield.base.placements[0].offset.to_array(), [-1.0, -192.0]);
    assert!(shield.base.states.active.iter().flatten().any(|state| state.name == "shield enabled"));
    assert!(shield.base.states.hidden.iter().flatten().any(|state| state.name == "binoculars enabled"));
    assert!(shield.base.h2_shader.is_some());
    // The frag panel shows only with frag grenades picked.
    let frag = widget("frag_grenade_default");
    assert!(frag.base.states.active.iter().flatten().any(|state| state.name == "grenade type is frag"));
    let globals = h2_hud_globals();
    let curvature = globals.curvature(ScreenMode::FullscreenWide);
    assert_eq!(curvature.virtual_size[1], 960.0);
    assert_eq!(anchor_point("health and shield", &curvature).to_array(), [curvature.virtual_size.i - 48.0, 48.0]);
    let laid_out = lay_out(
        &hud,
        ScreenMode::FullscreenWide,
        &curvature,
        &default_states(),
        &Values::default(),
        STILL,
        &|_, _| Some(square(10.0)),
    );
    assert!(laid_out.len() >= 4, "{} widgets drawn", laid_out.len());
}

/// A Halo 2 HUD definition: the stock kit keeps it at `ui\hud\<name>`,
/// some kits (Halo 2 Rebalanced's) beside its object at `elsewhere`.
fn h2_hud(loader: &TagLoader, name: &str, elsewhere: &str) -> std::sync::Arc<blam_tags::TagFile> {
    let stock = format!(r"ui\hud\{name}");
    loader
        .load(&stock, "new_hud_definition", *b"nhdt")
        .or_else(|_| loader.load(elsewhere, "new_hud_definition", *b"nhdt"))
        .unwrap_or_else(|error| panic!("{name}'s HUD, at {stock} or {elsewhere}: {error}"))
}

#[test]
fn halo_ces_unit_and_weapon_huds_read_their_elements() {
    let Some(source) = kit_source(GameId::HaloCe) else { return };
    let loader = kit_loader(&source);
    let unit = load_ce_hud(&loader, r"ui\hud\cyborg", ScreenMode::FullscreenWide).expect("the Cyborg's HUD");
    let shield = unit
        .collections
        .iter()
        .flat_map(|collection| &collection.widgets)
        .find(|widget| widget.base.name == "shield meter")
        .expect("a shield meter");
    // Anchored top right, 14 in from the right edge.
    let placement = &shield.base.placements[0];
    assert_eq!((placement.anchor.as_str(), placement.offset.to_array(), placement.origin.to_array()), ("top right", [-14.0, 0.0], [1.0, -1.0]));
    assert!(matches!(&shield.base.ce, Some(CeLook::Meter { input, .. }) if input == "unit shield"));
    // The motion sensor sits at the bottom left.
    let sensor = unit.collections.iter().find(|collection| collection.base.name == "motion sensor").expect("a motion sensor");
    assert!(sensor.widgets.iter().all(|widget| widget.base.placements[0].anchor == "bottom left"));
    // Its offset of 20 counts down the screen, as every CE offset does.
    assert_eq!(sensor.widgets[0].base.placements[0].offset.to_array(), [20.0, 20.0]);
    // The assault rifle's HUD and its child's: statics, overlays and its
    // aiming crosshair at the centre.
    let weapon = load_ce_hud(&loader, r"weapons\assault rifle\assault rifle", ScreenMode::FullscreenWide).expect("the rifle's HUD");
    let names: Vec<&str> = weapon.collections.iter().map(|collection| collection.base.name.as_str()).collect();
    assert!(names.contains(&"weapon") && names.contains(&"crosshair"), "{names:?}");
    // Its total ammo, from the child HUD, starts a digit cell (24) left of
    // its offset of 58, three digits with leading zeros; the split-screen
    // numbers are left out.
    let numbers: Vec<_> = weapon
        .collections
        .iter()
        .flat_map(|collection| &collection.widgets)
        .filter_map(|widget| match &widget.kind {
            WidgetKind::Text { input, format, .. } => Some((input.as_str(), format.digits, widget.base.placements[0].offset.to_array())),
            WidgetKind::Bitmap { .. } => None,
        })
        .collect();
    assert_eq!(numbers, [("weapon total ammo", 3, [34.0, 6.0])]);
    // The digits make a font: every digit, written a screen digit width
    // (18) apart, the last as wide as its sprite.
    let text = HudText::read(&loader, None, &weapon, &ce_hud_globals());
    let image = text.image(0, "0123456789").expect("the digits");
    assert!(image.size[0] > 9.0 * 18.0 && image.size[0] < 9.0 * 18.0 + 48.0, "{:?}", image.size);
    // A point is narrower than a digit (12 to 18).
    let width = |written: &str| text.image(0, written).expect("the digits").size[0];
    assert_eq!(width("1.1") - width("11"), 12.0);
    // Split screen shows its own numbers in place of the full screen's.
    let split = load_ce_hud(&loader, r"weapons\assault rifle\assault rifle", ScreenMode::Halfscreen).expect("the rifle's HUD");
    let offsets: Vec<_> = split
        .collections
        .iter()
        .flat_map(|collection| &collection.widgets)
        .filter(|widget| matches!(widget.kind, WidgetKind::Text { .. }))
        .map(|widget| widget.base.placements[0].offset.to_array())
        .collect();
    assert!(!offsets.is_empty() && offsets != [[34.0, 6.0]], "{offsets:?}");
}

/// A Halo 2 widget draws the sequence, font and text size it names for the
/// screen it is on: split screen's are its own, and -1 draws nothing.
#[test]
fn halo_2s_split_screens_have_sprites_and_text_of_their_own() {
    use blam_tags::TagFieldData;
    let mut tag = blam_tags::TagFile::new(blam_tags::test_kits::definitions_root().join("halo2_mcc").join("new_hud_definition.json")).unwrap();
    for block in ["bitmap widgets", "text widgets"] {
        tag.root_mut().field_path_mut(block).unwrap().as_block_mut().unwrap().add_element();
    }
    let mut set = |path: &str, value: TagFieldData| {
        tag.root_mut().field_path_mut(path).unwrap_or_else(|| panic!("no {path}")).set(value).unwrap();
    };
    let plate = blam_tags::TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"bitm"), "ui\\plate".to_owned())) };
    set("bitmap widgets[0]/bitmap", TagFieldData::TagReference(plate));
    set("bitmap widgets[0]/fullscreen sequence index", TagFieldData::CharInteger(2));
    set("bitmap widgets[0]/halfscreen sequence index", TagFieldData::CharInteger(7));
    set("bitmap widgets[0]/quarterscreen sequence index", TagFieldData::CharInteger(-1));
    set("text widgets[0]/halfscreen scale", TagFieldData::Real(0.75));
    set("text widgets[0]/halfscreen font index", TagFieldData::CharEnum { value: 1, name: None });
    let read = |mode: ScreenMode| {
        let hud = read_h2_hud_definition(&tag, mode);
        let (mut sprite, mut text) = (None, None);
        for widget in hud.collections.iter().flat_map(|collection| &collection.widgets) {
            match &widget.kind {
                WidgetKind::Bitmap { bitmap, sequence, .. } => sprite = bitmap.as_ref().map(|_| *sequence),
                WidgetKind::Text { font, .. } => {
                    let placement = placement_for(&widget.base.placements, mode).unwrap();
                    text = Some((*font, scale_of(placement).to_array()));
                }
            }
        }
        (sprite, text)
    };
    assert_eq!(read(ScreenMode::FullscreenWide), (Some(2), Some((6, [1.0, 1.0]))));
    assert_eq!(read(ScreenMode::Halfscreen), (Some(7), Some((8, [0.75, 0.75]))));
    assert_eq!(read(ScreenMode::QuarterscreenWide), (None, Some((6, [1.0, 1.0]))));
    // A window of a split screen is half the original's 480 units high, and
    // keeps the full screen's margins.
    let globals = h2_hud_globals();
    let full = globals.curvature(ScreenMode::FullscreenWide);
    let half = globals.curvature(ScreenMode::Halfscreen);
    let quarter = globals.curvature(ScreenMode::QuarterscreenWide);
    assert_eq!((full.virtual_size.to_array(), full.anchor_inset.to_array()), ([1707.0, 960.0], [48.0, 48.0]));
    assert_eq!((half.virtual_size.to_array(), half.anchor_inset.to_array()), ([853.0, 240.0], [24.0, 24.0]));
    assert_eq!((quarter.virtual_size.to_array(), quarter.anchor_inset.to_array()), ([427.0, 240.0], [24.0, 24.0]));
}

/// With `BLAM_TEST_H2EK`: Halo 2's widget effects scale, turn and move a
/// widget by their functions, read with the game values its inputs name.
#[test]
fn halo_2s_widget_effects_scale_turn_and_move() {
    let Some(source) = kit_source(GameId::Halo2) else {
        return;
    };
    let loader = kit_loader(&source);
    let effect = |path: (&str, &str), name: &str| {
        let tag = h2_hud(&loader, path.0, path.1);
        let hud = read_h2_hud_definition(&tag, ScreenMode::FullscreenWide);
        let widget = hud.collections.iter().flat_map(|collection| &collection.widgets).find(|widget| widget.base.name == name).unwrap();
        (widget.base.clone(), widget.base.h2_effect.clone().expect("an effect"))
    };
    let mut values = Values::default();
    // The battle rifle's headshot crosshair grows 1.1 times its input 4.
    let (base, headshot) = effect(("battle_rifle", r"objects\weapons\rifle\battle_rifle\battle_rifle"), "crosshair_headshot");
    let input = base.reads().next().unwrap().clone();
    values.0.insert(input, 1.0);
    let mut pose = Pose::REST;
    headshot.apply(&mut pose, &values, f32::INFINITY);
    assert!((pose.scale[0] - 1.1).abs() < 1e-4 && (pose.scale[1] - 1.1).abs() < 1e-4, "{pose:?}");
    assert_eq!(pose.rotation, 0.0);
    // The warthog's pointer turns a whole turn, clockwise, over its input
    // 2, its scale and offset functions left unapplied.
    let (base, pointer) = effect(("warthog", r"objects\vehicles\warthog\warthog"), "pointer");
    assert!(pointer.scale.is_none() && pointer.offset.is_none());
    let input = base.reads().next().unwrap().clone();
    values.0.insert(input, 0.25);
    let mut pose = Pose::REST;
    pointer.apply(&mut pose, &values, f32::INFINITY);
    assert!((pose.rotation - std::f32::consts::FRAC_PI_2).abs() < 1e-3, "{pose:?}");
}

/// With `BLAM_TEST_H2EK` and `BLAM_TEST_HCEEK`: Halo 2's and CE's widgets
/// say where an editor writes a move, as their own fields rather than a
/// `placement data` element.
#[test]
fn halo_2_and_ce_widgets_name_the_fields_a_move_writes() {
    let find = |hud: &HudDefinition, name: &str| {
        hud.collections.iter().flat_map(|collection| &collection.widgets).find(|widget| widget.base.name == name).cloned().unwrap()
    };
    if let Some(source) = kit_source(GameId::Halo2) {
        let loader = kit_loader(&source);
        let tag = h2_hud(&loader, "battle_rifle", r"objects\weapons\rifle\battle_rifle\battle_rifle");
        let hud = read_h2_hud_definition(&tag, ScreenMode::FullscreenWide);
        let meter = find(&hud, "ammo_meter_single");
        // Each screen mode's offset and registration point, of the widget.
        let fullscreen = &meter.base.placements[0];
        let write = fullscreen.write.as_deref().expect("a write");
        assert_eq!((write.offset.as_str(), write.origin.as_deref()), ("fullscreen offset", Some("fullscreen registration point")));
        assert_eq!(write.stored(fullscreen.offset), fullscreen.offset);
        let at = meter.base.fields_at.as_deref().expect("its fields");
        assert_eq!((at.hud.as_deref(), at.steps.as_slice(), at.run), (None, &[("bitmap widgets", meter.source.1)][..], None));
    }
    if let Some(source) = kit_source(GameId::HaloCe) {
        let loader = kit_loader(&source);
        let unit = load_ce_hud(&loader, r"ui\hud\cyborg", ScreenMode::FullscreenWide).unwrap();
        // The shield meter, a fixed run of the unit HUD's fields: its
        // anchor offset counts inward from the right edge.
        let shield = find(&unit, "shield meter");
        let placement = &shield.base.placements[0];
        assert_eq!(placement.write.as_deref().unwrap().stored(placement.offset).to_array(), [14.0, 0.0]);
        assert!(shield.base.fields_at.as_deref().is_some_and(|at| at.steps.is_empty() && at.run.is_some()));
        // The rifle's ammo count is its child HUD's, a digit cell left of
        // its anchor offset of 58.
        let weapon = load_ce_hud(&loader, r"weapons\assault rifle\assault rifle", ScreenMode::FullscreenWide).unwrap();
        let count = find(&weapon, "number 0");
        let placement = &count.base.placements[0];
        assert_eq!(placement.write.as_deref().unwrap().stored(placement.offset).to_array(), [58.0, 6.0]);
        let at = count.base.fields_at.as_deref().unwrap();
        assert_eq!((at.hud.as_deref(), at.steps.as_slice()), (Some(r"ui\hud\master rounds"), &[("number elements", 0)][..]));
    }
}

/// Every game value that rests at nothing is spelled as a game's input
/// list spells it, but the few Halo 2's shaders name themselves.
#[test]
fn rest_values_are_named_as_the_games_name_them() {
    use blam_tags_definitions::classic::new_hud_definition::HudWidgetInputsStruct2Input1;
    use blam_tags_definitions::interface::chud::chud_definitions::{ChudWidgetBase3ExternalInputA, ChudWidgetStateData3ExternalInputA};
    use blam_tags_definitions::runtime::TagOptionList;
    let lists = [HudWidgetInputsStruct2Input1::NAMES, ChudWidgetBase3ExternalInputA::NAMES, ChudWidgetStateData3ExternalInputA::NAMES];
    let shaders = [super::chud_layout::ELITE, "emblem_toggle_foreground", "hud_wp_theta", "hud_wp_os_amt"];
    for rest in super::chud_layout::AT_REST {
        assert!(lists.iter().any(|names| names.contains(rest)) || shaders.contains(rest), "no game has {rest:?}");
    }
}

/// Halo 3's, ODST's and Reach's `window state` and `res flags` options all
/// name a screen mode, whatever order they come in.
#[test]
fn every_window_state_names_a_screen_mode() {
    use blam_tags_definitions::interface::chud::chud_definitions::ChudWidgetStateDataWindowStateFlags;
    use blam_tags_definitions::interface::chud::chud_globals_definitions::ChudCurvatureInfoSupportedResFlags;
    use blam_tags_definitions::runtime::TagOptionList;
    for name in ChudWidgetStateDataWindowStateFlags::NAMES.iter().chain(ChudCurvatureInfoSupportedResFlags::NAMES) {
        assert!(super::chud_definitions::ScreenMode::named(name).is_some(), "{name:?}");
    }
}

/// With the gen3 kits set: every shader type a kit's HUDs use finds its
/// file in the kit's HUD globals by name.
#[test]
fn every_huds_shaders_are_found_by_name() {
    for game in [GameId::HaloReach, GameId::Halo3, GameId::Halo3Odst] {
        let Some((source, root)) = kit_source(game).zip(kit_root(game)) else { continue };
        let loader = kit_loader(&source);
        let globals = read_hud_globals(&loader, 0);
        let mut read = 0;
        for path in tags_under(&root, &root.join("ui").join("chud"), "chud_definition") {
            let Ok(tag) = loader.load(&path, "chud_definition", *b"chdt") else { continue };
            read += 1;
            let hud = read_hud_definition(&loader, &tag);
            for render in hud.collections.iter().flat_map(|collection| &collection.widgets).filter_map(|widget| widget.base.render.as_ref()) {
                assert!(globals.shader_file(render).is_some(), "{game:?} {path}: no file for {:?}", render.shader_name);
            }
        }
        assert!(read > 0, "{game:?}: no HUDs read");
    }
}
