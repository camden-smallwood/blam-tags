//! The effect's load step. The resulting blocks are shared by picture and sound.

use super::definition::{DISABLED, effect_bounds, is_set};
use crate::tag_files::load_steps::LoadStepContext;
use blam_tags::game::GameId;
use blam_tags::math::RealBounds;
use blam_tags::{StringIdData, TagFieldData, TagFile, TagReferenceAt, TagReferenceData, TagStruct, TagStructMut};
use std::collections::BTreeMap;

const DURATION: &str = "real_bounds:duration bounds";

pub(crate) fn effect_postprocess(tag: &mut TagFile, cx: &LoadStepContext<'_>) {
    finish(tag, cx.game(), |part| cx.raw(part).is_ok());
}

fn finish(tag: &mut TagFile, game: GameId, present: impl Fn(TagReferenceAt<'_>) -> bool) {
    let (tick, relocate) = match game {
        GameId::Halo2 => (1.0 / 30.0, false),
        GameId::Halo3 | GameId::Halo3Odst => (1.0 / 60.0, false),
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => (1.0 / 60.0, true),
        GameId::HaloCe => return finish_ce(tag),
        GameId::CampaignEvolved | GameId::Halo5 => return,
    };
    let root = tag.root();
    let sources = root.elements("locations");
    let events = root.elements("events");
    let mut kept = 0;
    let event_map: Vec<_> = events.iter().map(|event| {
        if is_set(*event, "flags", DISABLED) {
            return None;
        }
        let number = kept;
        kept += 1;
        Some(number)
    }).collect();
    let instantaneous = events.iter().all(|event| effect_bounds(*event, DURATION)[1] <= 0.0);
    // Halo 4 0x1406B6190 / H2A 0x1406B4970 give an unplaced part the
    // same world-up location as a part that names it explicitly.
    let needs_up = relocate && events.iter().zip(&event_map).any(|(event, kept)| {
        kept.is_some() && event.elements("parts").iter().any(|part| {
            part.reference("type").is_some() && !is_set(*part, "flags", DISABLED) && named_location(*part, &sources).is_none()
        })
    });
    let existing_up = sources.iter().position(|source| source.string_id("marker name").eq_ignore_ascii_case("up"));
    let mut root = tag.root_mut();
    let up = existing_up.or_else(|| {
        if !needs_up {
            return None;
        }
        let mut field = root.field_mut("locations")?;
        let mut block = field.as_block_mut()?;
        let slot = block.add_element();
        let mut location = block.element_mut(slot)?;
        write_name(&mut location, "marker name", "up".to_owned()).then_some(slot)
    });
    let locations = root.as_ref().elements("locations").len();
    let blank: Vec<_> = root.as_ref().elements("locations").iter().map(|location| location.string_id("marker name").is_empty()).collect();

    if let Some(mut field) = root.field_mut("events") {
        if let Some(mut block) = field.as_block_mut() {
            for (i, kept) in event_map.iter().enumerate().rev() {
                if kept.is_none() {
                    let _ = block.delete_element(i);
                    continue;
                }
                let Some(mut event) = block.element_mut(i) else { continue };
                // The later load steps name the authored slot before they
                // remove disabled events (Halo 4 0x1406B5498).
                if game != GameId::Halo2 && event.as_ref().string_id("event name").is_empty() {
                    write_name(&mut event, "event name", format!("event {i}"));
                }
                // Halo 2 0x6C56E0, Halo 4 0x1406B4E90: if zero is possible
                // the entire duration range becomes one game tick.
                let [lower, upper] = effect_bounds(event.as_ref(), DURATION);
                if lower <= 0.0 && upper >= 0.0 {
                    write(&mut event, DURATION, TagFieldData::RealBounds(RealBounds { lower: tick, upper: tick }));
                }
                for (name, reference) in [("parts", "type"), ("particle systems", "particle")] {
                    let Some(mut field) = event.field_mut(name) else { continue };
                    let Some(mut rows) = field.as_block_mut() else { continue };
                    for index in (0..rows.len()).rev() {
                        let Some(mut row) = rows.element_mut(index) else { continue };
                        let view = row.as_ref();
                        let h2_part = game == GameId::Halo2 && name == "parts";
                        let authored = view.index("location").filter(|&at| at < locations);
                        let disabled = if h2_part { view.int("flags") & 8 != 0 } else { is_set(view, "flags", DISABLED) };
                        let at = if name == "parts" && relocate {
                            authored.filter(|&at| !blank[at]).or(up)
                        } else {
                            authored
                        };
                        let keeps = !disabled && at.is_some() && view.reference(reference).is_some_and(|tag| !h2_part || present(tag));
                        if !keeps {
                            let _ = rows.delete_element(index);
                        } else if at != authored {
                            write_index(&mut row, "location", at);
                        }
                    }
                }
            }
        }
    }
    if game == GameId::Halo2 {
        // Halo 2 0x6C56E0: an effect whose authored events take no time.
        if let Some(mut flags) = root.field_mut("flags") {
            if let Some(mut value) = flags.as_ref().value() {
                value.set_flag_bit(1, instantaneous);
                let _ = flags.set(value);
            }
        }
        compact_h2_locations(&mut root);
    }
    remap_event(&mut root, "loop start event", &event_map);
    remap_event(&mut root, "loop stop event", &event_map);
    remap_sound(&mut root, &event_map);
    if let Some(mut field) = root.field_mut("looping sounds") {
        if let Some(mut sounds) = field.as_block_mut() {
            sounds.for_each_element_mut(|mut sound| remap_sound(&mut sound, &event_map));
        }
    }
    if matches!(game, GameId::Halo4 | GameId::Halo2Amp) && root.as_ref().real_or("global size scale", 1.0) < 1e-4 {
        write(&mut root, "global size scale", TagFieldData::Real(1.0));
    }
    if game != GameId::Halo2 && root.as_ref().real("death_delay") == 0.0 {
        write(&mut root, "death_delay", TagFieldData::Real(0.1));
    }
}

fn finish_ce(tag: &mut TagFile) {
    // 0x5A41A0 maps the reference's group to its base; 0x5A4230 clears
    // the stored deterministic flag and sets it for damage, objects and lights.
    let deterministic = tag.root().elements("events").iter().any(|event| {
        event.elements("parts").iter().any(|part| {
            part.reference("type").is_some_and(|part| matches!(
                &part.group.to_be_bytes(),
                b"jpt!" | b"ligh" | b"obje" | b"unit" | b"bipd" | b"vehi" | b"item" | b"weap" | b"eqip"
                | b"garb" | b"devi" | b"ctrl" | b"lifi" | b"mach" | b"proj" | b"scen" | b"ssce" | b"plac"
            ))
        })
    });
    tag.root_mut().set_flags("flags", &["must_be_deterministic"], deterministic);
}

// Halo 2 0x6C5C40: identical names share their first location, and only
// locations used by a part or by the effect's looping sound are retained.
fn compact_h2_locations(root: &mut TagStructMut<'_>) {
    const USES: [&str; 4] = ["parts", "particle systems", "beams", "accelerations"];
    let view = root.as_ref();
    let locations = view.elements("locations");
    let mut names = BTreeMap::new();
    let mut used = vec![false; locations.len()];
    let first: Vec<_> = locations.iter().enumerate().map(|(at, row)| *names.entry(row.string_id("marker name")).or_insert(at)).collect();
    let mut mark = |holder: TagStruct<'_>| {
        if let Some(location) = holder.index("location").and_then(|at| first.get(at)) {
            used[*location] = true;
        }
    };
    mark(view);
    for event in view.elements("events") {
        for block in USES {
            event.elements(block).into_iter().for_each(&mut mark);
        }
    }
    let mut kept = 0;
    let compact: Vec<_> = used.iter().map(|&used| {
        used.then(|| {
            let index = kept;
            kept += 1;
            index
        })
    }).collect();
    let mut remap = |mut holder: TagStructMut<'_>| {
        let Some(old) = holder.as_ref().index("location") else { return };
        let new = first.get(old).and_then(|&first| compact[first]);
        if new != Some(old) {
            write_index(&mut holder, "location", new);
        }
    };
    if let Some(old) = view.index("location") {
        let new = first.get(old).and_then(|&first| compact[first]);
        if new != Some(old) {
            write_index(root, "location", new);
        }
    }
    if let Some(mut field) = root.field_mut("events") {
        if let Some(mut events) = field.as_block_mut() {
            events.for_each_element_mut(|mut event| {
                for name in USES {
                    if let Some(mut field) = event.field_mut(name) {
                        if let Some(mut rows) = field.as_block_mut() {
                            rows.for_each_element_mut(&mut remap);
                        }
                    }
                }
            });
        }
    }
    if let Some(mut field) = root.field_mut("locations") {
        if let Some(mut locations) = field.as_block_mut() {
            for (at, used) in used.into_iter().enumerate().rev() {
                if !used {
                    let _ = locations.delete_element(at);
                }
            }
        }
    }
}

fn named_location(part: TagStruct<'_>, locations: &[TagStruct<'_>]) -> Option<usize> {
    part.index("location").filter(|&at| locations.get(at).is_some_and(|location| !location.string_id("marker name").is_empty()))
}

fn remap_event(holder: &mut TagStructMut<'_>, field: &str, map: &[Option<usize>]) {
    let Some(old) = holder.as_ref().index(field) else { return };
    let new = map.get(old).copied().flatten();
    if new != Some(old) {
        write_index(holder, field, new);
    }
}

fn remap_sound(holder: &mut TagStructMut<'_>, map: &[Option<usize>]) {
    const BIND: &str = "bind scale to event";
    if holder.as_ref().index(BIND).is_some_and(|old| map.get(old) == Some(&None)) {
        // A sound that only ran with a deleted event must not become an
        // unbound sound that plays for the entire effect.
        write(holder, "looping sound", TagFieldData::TagReference(TagReferenceData { group_tag_and_name: None }));
    }
    remap_event(holder, BIND, map);
}

fn write_index(holder: &mut TagStructMut<'_>, field: &str, index: Option<usize>) {
    let index = index.and_then(|index| i64::try_from(index).ok()).unwrap_or(-1);
    if let Some(mut field) = holder.field_mut(field) {
        if let Some(value) = field.as_ref().value().and_then(|value| value.with_int(index)) {
            let _ = field.set(value);
        }
    }
}

fn write(holder: &mut TagStructMut<'_>, field: &str, value: TagFieldData) {
    if let Some(mut field) = holder.field_path_mut(field) {
        let _ = field.set(value);
    }
}

fn write_name(holder: &mut TagStructMut<'_>, field: &str, name: String) -> bool {
    let Some(mut field) = holder.field_mut(field) else { return false };
    let name = StringIdData { string: name };
    let value = match field.as_ref().value() {
        Some(TagFieldData::StringId(_)) => TagFieldData::StringId(name),
        Some(TagFieldData::OldStringId(_)) => TagFieldData::OldStringId(name),
        _ => return false,
    };
    field.set(value).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::definitions_root;

    #[test]
    fn ce_determinism_follows_the_parts_base_group() {
        let mut tag = TagFile::new(definitions_root().join("haloce_mcc/effect.json")).expect("effect schema");
        let part_type = |tag: &mut TagFile, group: [u8; 4], add: bool| {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("events").expect("events field");
            let mut events = field.as_block_mut().expect("events block");
            if add {
                events.add_element();
            }
            let mut event = events.element_mut(0).expect("event");
            let mut field = event.field_mut("parts").expect("parts field");
            let mut parts = field.as_block_mut().expect("parts block");
            if add {
                parts.add_element();
            }
            let mut part = parts.element_mut(0).expect("part");
            write(&mut part, "type", TagFieldData::TagReference(TagReferenceData {
                group_tag_and_name: Some((u32::from_be_bytes(group), r"fx\object".to_owned())),
            }));
        };
        part_type(&mut tag, *b"garb", true);
        finish(&mut tag, GameId::HaloCe, |_| true);
        assert!(is_set(tag.root(), "flags", "must_be_deterministic"));
        part_type(&mut tag, *b"snd!", false);
        finish(&mut tag, GameId::HaloCe, |_| true);
        assert!(!is_set(tag.root(), "flags", "must_be_deterministic"));
    }

    #[test]
    fn halo4_removes_disabled_events_and_places_the_surviving_flare() {
        let mut tag = TagFile::new(definitions_root().join("halo4_mcc/effect.json")).expect("effect schema");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("events").expect("events field");
            let mut events = field.as_block_mut().expect("events block");
            let disabled = events.add_element();
            let surviving = events.add_element();
            assert_eq!(events.element_mut(disabled).expect("event").set_flags("flags", &[DISABLED], true), 1);
            let mut event = events.element_mut(surviving).expect("event");
            let mut field = event.field_mut("parts").expect("parts field");
            let mut parts = field.as_block_mut().expect("parts block");
            let slot = parts.add_element();
            let mut part = parts.element_mut(slot).expect("part");
            write_index(&mut part, "location", None);
            write(&mut part, "type", TagFieldData::TagReference(TagReferenceData {
                group_tag_and_name: Some((u32::from_be_bytes(*b"lens"), r"fx\flare".to_owned())),
            }));
            write_index(&mut root, "loop start event", Some(surviving));
        }
        finish(&mut tag, GameId::Halo4, |_| true);
        let root = tag.root();
        let events = root.elements("events");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].string_id("event name"), "event 1");
        assert_eq!(root.index("loop start event"), Some(0));
        assert_eq!(effect_bounds(events[0], DURATION), [1.0 / 60.0; 2]);
        let parts = events[0].elements("parts");
        let location = parts[0].index("location").expect("placed");
        assert_eq!(root.elements("locations")[location].string_id("marker name"), "up");
    }

    #[test]
    fn halo2_inline_beam_keeps_its_location_when_duplicates_merge() {
        let mut tag = TagFile::new(definitions_root().join("halo2_mcc/effect.json")).expect("effect schema");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("locations").expect("locations field");
            let mut locations = field.as_block_mut().expect("locations block");
            let original = locations.add_element();
            let duplicate = locations.add_element();
            for slot in [original, duplicate] {
                assert!(write_name(&mut locations.element_mut(slot).expect("location"), "marker name", "beam".to_owned()));
            }

            let mut field = root.field_mut("events").expect("events field");
            let mut events = field.as_block_mut().expect("events block");
            let slot = events.add_element();
            let mut event = events.element_mut(slot).expect("event");
            let mut field = event.field_mut("beams").expect("beams field");
            let mut beams = field.as_block_mut().expect("beams block");
            let slot = beams.add_element();
            write_index(&mut beams.element_mut(slot).expect("beam"), "location", Some(duplicate));
        }
        finish(&mut tag, GameId::Halo2, |_| true);
        let root = tag.root();
        assert_eq!(root.elements("locations").len(), 1);
        let beam = root.elements("events")[0].elements("beams")[0];
        assert_eq!(beam.index("location"), Some(0));
        assert_eq!(root.elements("locations")[0].string_id("marker name"), "beam");
    }
}
