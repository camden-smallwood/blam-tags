//! Kit tests: each game's HUDs read and laid out from its editing kit, a
//! kit not set up skipped.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::{RealPoint2d, RealVector2d};

use super::chud_definitions::{HudAnimation, HudDefinition, ScreenMode, TextFormat, WidgetKind};
use super::chud_globals_definitions::{Curvature, GLOBALS_PATH, HudGlobals, HudSkin};
use super::chud_layout::{Extent, Motion, Pose, Values, anchor_point, boot_length, default_states, lay_out, placement_for, scale_of};
use super::chud_sources::{grenade_names, object_huds};
use super::chud_text::HudText;
use super::hud_interfaces_halo1::{CeLook, MeterPlace, ce_hud_globals};
use super::new_hud_definitions_halo2::{SpecialHudType, h2_hud_globals};
use crate::tag_files::Tags;
use crate::tag_files::test_kits::{documents, documents_in, kit, kit_root, open_document, tags_under};

/// Settled: booted, with no animation playing.
const STILL: Motion = Motion { animate: false, boot: None, clock: f32::INFINITY };

/// A whole bitmap `side` units on each side.
fn square(side: f32) -> Extent {
    Extent { size: RealVector2d::ONE * side, reach: RealVector2d::ONE * side }
}

fn globals(tags: &Tags) -> Arc<HudGlobals> {
    tags.runtime::<HudGlobals>((b"chgd", GLOBALS_PATH), &HudSkin::default()).expect("the kit's CHUD globals")
}

fn hud(tags: &Tags, group: [u8; 4], path: &str, mode: ScreenMode) -> Arc<HudDefinition> {
    tags.runtime::<HudDefinition>((&group, path), &mode).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// Reach's assault rifle HUD reads its templates, and its widgets land on
/// screen in the default game state: some showing, all inside the virtual
/// screen give or take a margin.
#[test]
fn the_assault_rifle_hud_reads_and_lays_out() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let hud = hud(&tags, *b"chdt", r"ui\chud\assault_rifle", ScreenMode::FullscreenWide);
    let globals = globals(&tags);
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
    let text = HudText::read(&tags, &hud, &globals);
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
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let mut hud = HudDefinition::clone(&hud(&tags, *b"chdt", r"ui\chud\spartan", ScreenMode::FullscreenWide));
    let grenades = grenade_names(&tags);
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
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let huds = |path: &str, extension: &str, group: [u8; 4]| {
        let tag = tags.tag((&group, path)).unwrap();
        object_huds(&tags, &tag, &format!("{path}.{extension}"))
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
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let hud = hud(&tags, *b"chdt", r"ui\chud\spartan", ScreenMode::FullscreenWide);
    let curvature = globals(&tags).curvature(ScreenMode::FullscreenWide);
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
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let hud = hud(&tags, *b"chdt", r"ui\chud\spartan", ScreenMode::FullscreenWide);
    let tracker = hud.collections.iter().find(|collection| collection.base.name == "motion_tracker").unwrap();
    let placement = &tracker.base.placements[0];
    assert_eq!(placement.anchor, "bottom left");
    // Offsets count down the screen, as Reach's do.
    assert_eq!(placement.offset.to_array(), [5.0, 3.0]);
    // The shield meter waits on its shield, among other states.
    let shield = hud.collections.iter().find(|collection| collection.base.name == "shield_meter").unwrap();
    assert!(shield.base.states.active.iter().flatten().any(|condition| condition.name == "shield available"));
    let globals = globals(&tags);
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
    let Some(kit) = kit(GameId::Halo2) else { return };
    let hud = h2_hud(&kit.tags(), "masterchief", r"objects\characters\unsc\masterchief\masterchief");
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
    assert_eq!(shield.base.h2_special, SpecialHudType::UnitShieldMeter);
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
fn h2_hud(tags: &Tags, name: &str, elsewhere: &str) -> Arc<HudDefinition> {
    let stock = format!(r"ui\hud\{name}");
    let mode = ScreenMode::FullscreenWide;
    tags.runtime::<HudDefinition>((b"nhdt", stock.as_str()), &mode)
        .or_else(|_| tags.runtime::<HudDefinition>((b"nhdt", elsewhere), &mode))
        .unwrap_or_else(|error| panic!("{name}'s HUD, at {stock} or {elsewhere}: {error}"))
}

#[test]
fn halo_ces_unit_and_weapon_huds_read_their_elements() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let unit = hud(&tags, *b"unhi", r"ui\hud\cyborg", ScreenMode::FullscreenWide);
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
    let weapon = hud(&tags, *b"wphi", r"weapons\assault rifle\assault rifle", ScreenMode::FullscreenWide);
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
    let text = HudText::read(&tags, &weapon, &ce_hud_globals());
    let image = text.image(0, "0123456789").expect("the digits");
    assert!(image.size[0] > 9.0 * 18.0 && image.size[0] < 9.0 * 18.0 + 48.0, "{:?}", image.size);
    // A point is narrower than a digit (12 to 18).
    let width = |written: &str| text.image(0, written).expect("the digits").size[0];
    assert_eq!(width("1.1") - width("11"), 12.0);
    // Split screen shows its own numbers in place of the full screen's.
    let split = hud(&tags, *b"wphi", r"weapons\assault rifle\assault rifle", ScreenMode::Halfscreen);
    let offsets: Vec<_> = split
        .collections
        .iter()
        .flat_map(|collection| &collection.widgets)
        .filter(|widget| matches!(widget.kind, WidgetKind::Text { .. }))
        .map(|widget| widget.base.placements[0].offset.to_array())
        .collect();
    assert!(!offsets.is_empty() && offsets != [[34.0, 6.0]], "{offsets:?}");
}

/// Most of Halo CE's crosshair colors have no alpha, which its blend takes as
/// a color to add: it is read as the tag has it.
#[test]
fn halo_ces_crosshairs_keep_the_alpha_of_their_colors() {
    use blam_tags_definitions::classic::weapon_hud_interface::WeaponHudInterfaceBlockStruct;
    use blam_tags_definitions::runtime::TagStructDecode as _;

    let Some((kit, folder)) = kit(GameId::HaloCe).zip(kit_root(GameId::HaloCe)) else { return };
    let tags = kit.tags();
    let mut without_alpha = 0;
    for path in tags_under(&folder, &folder, "weapon_hud_interface") {
        let tag = tags.tag((b"wphi", path.as_str())).unwrap_or_else(|error| panic!("{path}: {error}"));
        let (stored, _) = WeaponHudInterfaceBlockStruct::decode_root(tag.root(), GameId::HaloCe);
        without_alpha += stored.crosshairs.iter().flat_map(|crosshair| &crosshair.crosshair_overlays)
            .filter(|overlay| overlay.default_color.0 >> 24 == 0).count();
        let read = hud(&tags, *b"wphi", &path, ScreenMode::FullscreenWide);
        for widget in read.collections.iter().filter(|group| group.base.name == "crosshair").flat_map(|group| &group.widgets) {
            let at = widget.base.fields_at.as_ref().expect("a crosshair's fields");
            let [(_, crosshair), (_, part)] = at.steps[..] else { panic!("{path}: {:?}", at.steps) };
            if at.hud.is_some() {
                continue;
            }
            let color = stored.crosshairs[crosshair].crosshair_overlays[part].default_color;
            assert_eq!(widget.base.ce, Some(CeLook::Tint(super::argb_parts(color))), "{path}: {}", widget.base.name);
        }
    }
    assert!(without_alpha >= 163, "{without_alpha} crosshair overlays without alpha");
}

/// The sniper rifle's angle ticks: two bitmaps multiplied over two statics,
/// the second moved by the player's pitch and shown only zoomed in.
#[test]
fn halo_ces_sniper_ticks_follow_the_pitch_and_the_zoom() {
    use super::hud_interfaces_halo1::MapBlend;

    let Some(kit) = kit(GameId::HaloCe) else { return };
    let hud = hud(&kit.tags(), *b"wphi", r"weapons\sniper rifle\sniper rifle", ScreenMode::FullscreenWide);
    let overlays: Vec<_> = hud.collections.iter().flat_map(|collection| &collection.widgets).filter_map(|widget| match &widget.base.ce {
        Some(CeLook::Multitexture(maps)) => Some((widget, maps)),
        _ => None,
    }).collect();
    assert_eq!(overlays.len(), 2);
    for (widget, maps) in overlays {
        assert_eq!(widget.base.external_inputs[0], "camera pitch");
        assert_eq!((maps.blends[0], maps.primary.wraps, maps.secondary.wraps), (MapBlend::Multiply, true, false));
        assert!(maps.tertiary.is_none());
        let shown = |pitch: f32, zoom: Option<&str>| {
            let mut values = Values::default();
            values.0.insert("camera pitch".to_owned(), pitch);
            maps.shown(&values, &zoom.into_iter().map(str::to_owned).collect())[1]
        };
        let (level, up, down) = (shown(0.0, None), shown(1.5, Some("zoom lvl 1")), shown(-1.5, Some("zoom lvl 2")));
        assert_eq!((level.fade, up.fade, down.fade), (0.0, 1.0, 1.0));
        assert!((down.offset.j - up.offset.j - 1.0).abs() < 1e-5 && (level.offset.j - up.offset.j - 0.5).abs() < 1e-4, "{level:?} {up:?} {down:?}");
    }
}

/// A scope's mask is a unit of the 640 by 480 screen for each of its own, and
/// keeps its shape on a wide one.
#[test]
fn a_scope_mask_keeps_its_shape_on_a_wide_screen() {
    use super::hud_interfaces_halo1::scope_mask_place;

    let curvature = ce_hud_globals().curvature(ScreenMode::FullscreenWide);
    let size = RealVector2d { i: 512.0, j: 256.0 };
    let known = scope_mask_place(r"weapons\sniper rifle\bitmaps\sniper_scope_mask2", size, &curvature);
    assert_eq!((known.across.i, known.down.j), (1024.0, 512.0));
    let other = scope_mask_place(r"ui\mask", size, &curvature);
    assert!((other.across.i - curvature.virtual_size.i * 0.8).abs() < 0.01 && other.down.j == 512.0, "{other:?}");
}

#[test]
fn ce_meter_fields_use_unsigned_bytes_and_its_placement_does_not_mirror() {
    use blam_tags::{TagFieldData, TagFile, TagReferenceData};

    let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join("haloce_mcc/weapon_hud_interface.json")).unwrap();
    tag.root_mut().field_path_mut("meter elements").unwrap().as_block_mut().unwrap().add_element();
    let mut set = |name: &str, value| {
        tag.root_mut().field_path_mut(&format!("meter elements[0]/{name}")).unwrap().set(value).unwrap();
    };
    set("meter bitmap", TagFieldData::TagReference(TagReferenceData {
        group_tag_and_name: Some((u32::from_be_bytes(*b"bitm"), r"ui\meter".to_owned())),
    }));
    set("width scale", TagFieldData::Real(-1.0));
    set("height scale", TagFieldData::Real(0.0));
    set("alpha multiplier", TagFieldData::CharInteger(-56)); // byte 200
    set("alpha bias", TagFieldData::CharInteger(-128)); // byte 128
    set("minumum meter value", TagFieldData::CharInteger(-106)); // byte 150
    set("opacity", TagFieldData::Real(0.25));
    set("translucency", TagFieldData::Real(0.75));

    let tags = documents(GameId::HaloCe, vec![(b"wphi", "meter", tag)]).tags();
    let definition = hud(&tags, *b"wphi", "meter", ScreenMode::FullscreenWide);
    let meter = &definition.collections[0].widgets[0].base;
    assert_eq!(meter.placements[0].scale, RealVector2d::ONE);
    let Some(CeLook::Meter { place, opacity, translucency, least_alpha, .. }) = &meter.ce else {
        panic!("the CE reader did not produce a meter");
    };
    assert_eq!(*place, MeterPlace { scale: 1.0, multiplier: 200.0, bias: 128.0, least: 150 });
    assert_eq!(place.of(0.0), 150.0 / 255.0);
    assert_eq!(place.of(0.4), 208.0 / 255.0);
    assert_eq!(place.of(1.0), 1.0);
    assert_eq!((*opacity, *translucency, *least_alpha), (0.25, 0.75, 0.001));
}

#[test]
fn a_ce_hud_form_tracks_a_missing_child_that_appears() {
    use blam_tags::{OpenTags, TagFieldData, TagFile, TagReferenceData};

    let schema = blam_tags::test_kits::definitions_root().join("haloce_mcc/weapon_hud_interface.json");
    let mut parent = TagFile::new(&schema).unwrap();
    parent.root_mut().field_path_mut("child hud").unwrap().set(TagFieldData::TagReference(TagReferenceData {
        group_tag_and_name: Some((u32::from_be_bytes(*b"wphi"), "child".to_owned())),
    })).unwrap();
    let open = OpenTags::default();
    let kit = documents_in(GameId::HaloCe, &open);
    open_document(&kit, &open, *b"wphi", "parent", parent);
    let first = hud(&kit.tags(), *b"wphi", "parent", ScreenMode::FullscreenWide);
    assert!(first.collections.is_empty());

    let mut child = TagFile::new(&schema).unwrap();
    child.root_mut().field_path_mut("number elements").unwrap().as_block_mut().unwrap().add_element();
    open_document(&kit, &open, *b"wphi", "child", child);
    let second = hud(&kit.tags(), *b"wphi", "parent", ScreenMode::FullscreenWide);
    let fields = second.collections[0].widgets[0].base.fields_at.as_ref().unwrap();
    assert_eq!(fields.hud.as_deref(), Some("child"));
    assert!(first.collections.is_empty());
}

#[test]
fn hud_animation_forms_follow_each_games_key_and_period_repairs() {
    use blam_tags::{TagFieldData, TagFile};

    for (game, folder, period, alpha, scale) in [
        (GameId::Halo3, "halo3_mcc", 50.0, &[30.0, 40.0, 50.0][..], &[4.0, 14.0, 50.0][..]),
        (GameId::Halo3Odst, "halo3odst_mcc", 40.0, &[30.0, 30.0, 40.0][..], &[4.0, 40.0][..]),
        (GameId::HaloReach, "haloreach_mcc", 1000.0, &[30.0, 30.0, 40.0, 1000.0][..], &[4.0, 14.0, 1000.0][..]),
    ] {
        let schema = blam_tags::test_kits::definitions_root().join(folder).join("chud_animation_definition.json");
        let mut tag = TagFile::new(schema).unwrap();
        for (track, times) in [("alpha", &[30, 30, 15][..]), ("scale", &[4][..]), ("rotation", &[][..])] {
            tag.root_mut().field_path_mut(track).unwrap().as_block_mut().unwrap().add_element();
            let keys = format!("{track}[0]/keyframes");
            for (index, &time) in times.iter().enumerate() {
                tag.root_mut().field_path_mut(&keys).unwrap().as_block_mut().unwrap().add_element();
                let field = format!("{keys}[{index}]/base/time offset");
                let value = if game == GameId::HaloReach { TagFieldData::Real(time as f32) } else { TagFieldData::LongInteger(time) };
                tag.root_mut().field_path_mut(&field).unwrap().set(value).unwrap();
            }
        }
        let tags = documents(game, vec![(b"chad", "repair", tag)]).tags();
        let animation = tags.runtime::<HudAnimation>((b"chad", "repair"), &()).unwrap();
        assert_eq!(animation.period_ms, Some(period), "{game:?}");
        assert_eq!(animation.alpha.iter().map(|&(time, _)| time).collect::<Vec<_>>(), alpha, "{game:?}");
        assert_eq!(animation.scale.iter().map(|&(time, _)| time).collect::<Vec<_>>(), scale, "{game:?}");
        match game {
            GameId::Halo3 => assert!(animation.rotation.is_empty()),
            GameId::Halo3Odst | GameId::HaloReach => assert_eq!(animation.rotation, [(0.0, 0.0), (period, 0.0)]),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => unreachable!(),
        }
    }
}

#[test]
fn reach_hud_defaults_rendering_and_uses_the_last_row_for_a_screen() {
    use blam_tags::{TagFieldData, TagFile};

    let schema = blam_tags::test_kits::definitions_root().join("haloreach_mcc/chud_definition.json");
    let mut tag = TagFile::new(schema).unwrap();
    tag.root_mut().field_path_mut("widget collections").unwrap().as_block_mut().unwrap().add_element();
    let rows = "widget collections[0]/base/placement data/placement data";
    for (index, offset) in [2.0, 4.0].into_iter().enumerate() {
        tag.root_mut().field_path_mut(rows).unwrap().as_block_mut().unwrap().add_element();
        let row = format!("{rows}[{index}]");
        tag.root_mut().field_path_mut(&format!("{row}/window state")).unwrap()
            .set(TagFieldData::ByteFlags { value: 1, names: Vec::new() }).unwrap();
        tag.root_mut().field_path_mut(&format!("{row}/origin offset")).unwrap()
            .set(TagFieldData::RealPoint2d(RealPoint2d { x: offset, y: 0.0 })).unwrap();
        tag.root_mut().field_path_mut(&format!("{row}/widget scale")).unwrap()
            .set(TagFieldData::RealPoint2d(RealPoint2d { x: 0.0, y: -1.0 })).unwrap();
    }
    let tags = documents(GameId::HaloReach, vec![(b"chdt", "defaults", tag)]).tags();
    let definition = hud(&tags, *b"chdt", "defaults", ScreenMode::FullscreenWide);
    let base = &definition.collections[0].base;
    let wide = placement_for(&base.placements, ScreenMode::FullscreenWide).unwrap();
    let half = placement_for(&base.placements, ScreenMode::Halfscreen).unwrap();
    assert_eq!((wide.index, wide.offset.i), (1, 4.0));
    assert_eq!((half.index, half.offset.i), (0, 2.0));
    assert_eq!(wide.scale.to_array(), [1.0, -1.0]);
    let render = base.render.as_ref().unwrap();
    assert_eq!((render.shader_name.as_str(), render.blend.as_str()), ("anti-alias", "alpha blend"));
    assert_eq!(render.color_outputs[0], "primary background");
    assert_eq!(render.scalar_outputs[0], "zero");
}

#[test]
fn reach_defaults_only_near_zero_datasource_scales_and_flattened_curvature() {
    use blam_tags::{TagFieldData, TagFile};

    let schemas = blam_tags::test_kits::definitions_root().join("haloreach_mcc");
    let mut hud_tag = TagFile::new(schemas.join("chud_definition.json")).unwrap();
    let datasource = "widget collections[0]/datasource/datasource";
    let positions = format!("{datasource}[0]/positions");
    for path in ["widget collections", datasource, positions.as_str()] {
        hud_tag.root_mut().field_path_mut(path).unwrap().as_block_mut().unwrap().add_element();
    }
    let scale = format!("{positions}[0]/widget scale");
    let authored = TagFieldData::RealPoint2d(RealPoint2d { x: -0.00005, y: -0.01 });
    hud_tag.root_mut().field_path_mut(&scale).unwrap().set(authored).unwrap();

    let mut globals_tag = TagFile::new(schemas.join("chud_globals_definition.json")).unwrap();
    for path in ["skins", "skins[0]/curvature infos"] {
        globals_tag.root_mut().field_path_mut(path).unwrap().as_block_mut().unwrap().add_element();
    }
    let tags = documents(GameId::HaloReach, vec![(b"chdt", "defaults", hud_tag), (b"chgd", GLOBALS_PATH, globals_tag)]).tags();
    let tag = tags.tag((b"chdt", "defaults")).unwrap();
    let Some(TagFieldData::RealPoint2d(scale)) = tag.root().field_path(&scale).and_then(|field| field.value()) else {
        panic!("missing datasource scale");
    };
    assert_eq!(scale, RealPoint2d { x: 1.0, y: -0.01 });
    assert_eq!(globals(&tags).curvatures[0].points, Curvature::flat().points);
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
    let tags = documents(GameId::Halo2, vec![(b"nhdt", "widget_modes", tag)]).tags();
    let read = |mode: ScreenMode| {
        let hud = hud(&tags, *b"nhdt", "widget_modes", mode);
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
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let effect = |path: (&str, &str), name: &str| {
        let hud = h2_hud(&tags, path.0, path.1);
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
    if let Some(kit) = kit(GameId::Halo2) {
        let hud = h2_hud(&kit.tags(), "battle_rifle", r"objects\weapons\rifle\battle_rifle\battle_rifle");
        let meter = find(&hud, "ammo_meter_single");
        // Each screen mode's offset and registration point, of the widget.
        let fullscreen = &meter.base.placements[0];
        let write = fullscreen.write.as_deref().expect("a write");
        assert_eq!((write.offset.as_str(), write.origin.as_deref()), ("fullscreen offset", Some("fullscreen registration point")));
        assert_eq!(write.stored(fullscreen.offset), fullscreen.offset);
        let at = meter.base.fields_at.as_deref().expect("its fields");
        assert_eq!((at.hud.as_deref(), at.steps.as_slice(), at.run), (None, &[("bitmap widgets", meter.source.1)][..], None));
    }
    if let Some(kit) = kit(GameId::HaloCe) {
        let tags = kit.tags();
        let unit = hud(&tags, *b"unhi", r"ui\hud\cyborg", ScreenMode::FullscreenWide);
        // The shield meter, a fixed run of the unit HUD's fields: its
        // anchor offset counts inward from the right edge.
        let shield = find(&unit, "shield meter");
        let placement = &shield.base.placements[0];
        assert_eq!(placement.write.as_deref().unwrap().stored(placement.offset).to_array(), [14.0, 0.0]);
        assert!(shield.base.fields_at.as_deref().is_some_and(|at| at.steps.is_empty() && at.run.is_some()));
        // The rifle's ammo count is its child HUD's, a digit cell left of
        // its anchor offset of 58.
        let weapon = hud(&tags, *b"wphi", r"weapons\assault rifle\assault rifle", ScreenMode::FullscreenWide);
        let count = find(&weapon, "number 0");
        let placement = &count.base.placements[0];
        assert_eq!(placement.write.as_deref().unwrap().stored(placement.offset).to_array(), [58.0, 6.0]);
        let at = count.base.fields_at.as_deref().unwrap();
        assert_eq!((at.hud.as_deref(), at.steps.as_slice()), (Some(r"ui\hud\master rounds"), &[("number elements", 0)][..]));
    }
}

/// Every game value that rests at nothing is spelled as a game's input
/// list spells it, but the few Halo 2's shaders name themselves and Halo
/// CE's flashlight, which its scopes read from the unit by no name.
#[test]
fn rest_values_are_named_as_the_games_name_them() {
    use blam_tags_definitions::classic::new_hud_definition::HudWidgetInputsStruct2Input1;
    use blam_tags_definitions::interface::chud::chud_definitions::{ChudWidgetBase3ExternalInputA, ChudWidgetStateData3ExternalInputA};
    use blam_tags_definitions::runtime::TagOptionList;
    let lists = [HudWidgetInputsStruct2Input1::NAMES, ChudWidgetBase3ExternalInputA::NAMES, ChudWidgetStateData3ExternalInputA::NAMES];
    let shaders = [super::chud_layout::ELITE, "emblem_toggle_foreground", "hud_wp_theta", "hud_wp_os_amt"];
    for rest in super::chud_layout::AT_REST {
        let named = lists.iter().any(|names| names.contains(rest)) || shaders.contains(rest);
        assert!(named || *rest == super::hud_interfaces_halo1::FLASHLIGHT, "no game has {rest:?}");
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
        let Some((kit, root)) = kit(game).zip(kit_root(game)) else { continue };
        let globals = globals(&kit.tags());
        let mut read = 0;
        for path in tags_under(&root, &root.join("ui").join("chud"), "chud_definition") {
            let tags = kit.tags();
            let Ok(hud) = tags.runtime::<HudDefinition>((b"chdt", path.as_str()), &ScreenMode::FullscreenWide) else { continue };
            read += 1;
            for render in hud.collections.iter().flat_map(|collection| &collection.widgets).filter_map(|widget| widget.base.render.as_ref()) {
                assert!(globals.shader_file(render).is_some(), "{game:?} {path}: no file for {:?}", render.shader_name);
            }
        }
        assert!(read > 0, "{game:?}: no HUDs read");
    }
}
