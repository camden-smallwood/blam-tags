//! Ares `sound/sound_scenery`: the scenario's sound scenery for the debug
//! views (`blam_render::sound::sound_manager_debug` draws it) and the card's
//! audition: each placement's volume (Halo 2 on: the element's
//! `sound_scenery/volume type`, `height`, `override distance bounds`; Halo CE
//! has only spheres) and its distances.
//!
//! **The distances.** The element's override when its upper bound is above
//! zero; else the definition's: the `sound_scenery` tag's `lsnd`
//! attachments, their tracks' and detail sounds' `sound` tags, each sound's
//! `minimum distance` / `maximum distance` (Halo 3: `playback/…`, Reach:
//! `playback/distance parameters/…`), the smallest minimum and the largest
//! maximum **[inferred: the looping sound's `runtime distance bounds` are
//! tool-computed and zero in loose tags; their rule was not read]**. A sound
//! whose distances are all zero takes its sound class's defaults in the
//! engine: **[U]** (not read).

use std::collections::HashMap;

use blam_tags::TagStruct;

use crate::objects::object_placement::ObjectType;
use blam_tags::math::matrix_math::euler_basis;
use crate::scenario::scenario_lights::{OwnerTags, elements_of, with_element};
use blam_tags::math::real_math::unit_by_reciprocal_over_pico as normalize;
use crate::scenario::scenario_subjects::{SubjectBlockId, SubjectOrientation, SubjectRef, SubjectTable};
use crate::scenario::scenario_zone_state::Level;
use crate::sound::sound_acoustics_definitions::{AcousticKind, AcousticTransition, AcousticVolume, acoustic_transitions, volume_of};
use crate::tag_files::BackendTags;

/// A sound scenery's volume (`sound_scenery/volume type`; Halo CE has only
/// spheres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SoundVolume {
    Sphere,
    /// Up the element's up axis by `height`.
    Cylinder { height: f32 },
    Pill { height: f32 },
}

/// Where a sound scenery's distances came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceSource {
    /// The element's `override distance bounds`.
    Override,
    /// Its definition's looping sounds' sounds.
    Definition,
}

/// One sound scenery.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundSceneryMarker {
    pub subject: SubjectRef,
    pub name: Option<String>,
    /// The `sound_scenery` tag.
    pub definition: Option<String>,
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub volume: SoundVolume,
    /// Minimum and maximum distance; `None` when neither the override nor
    /// the definition gives one above zero.
    pub distance: Option<(f32, f32)>,
    pub distance_source: Option<DistanceSource>,
    /// The definition's `sound_looping` tags (what the card auditions).
    pub loops: Vec<String>,
}

impl SoundSceneryMarker {
    pub fn summary(&self) -> String {
        let volume = match self.volume {
            SoundVolume::Sphere => String::new(),
            SoundVolume::Cylinder { height } => format!(", cylinder {height:.2} high"),
            SoundVolume::Pill { height } => format!(", pill {height:.2} high"),
        };
        match (self.distance, self.distance_source) {
            (Some((min, max)), Some(DistanceSource::Override)) => format!("{min:.2}–{max:.2} wu (override){volume}"),
            (Some((min, max)), _) => format!("{min:.2}–{max:.2} wu{volume}"),
            (None, _) if self.definition.is_none() => "no definition".to_owned(),
            (None, _) => "distance from its sound class (not read)".to_owned(),
        }
    }
}

/// What the sound card and its overlays show of one level.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SoundData {
    pub scenery: Vec<SoundSceneryMarker>,
    pub volumes: Vec<AcousticVolume>,
    pub transitions: Vec<AcousticTransition>,
    pub warnings: Vec<String>,
}

impl SoundData {
    pub fn count(&self, kind: AcousticKind) -> usize {
        self.volumes.iter().filter(|v| v.kind == kind).count()
    }
}

/// The real named `name` in `s` or in a struct inside it (at most `depth`
/// levels down).
fn find_real(s: &TagStruct<'_>, name: &str, depth: usize) -> Option<f32> {
    if let Some(value) = s.read_real(name) {
        return Some(value);
    }
    if depth == 0 {
        return None;
    }
    s.fields().filter_map(|f| f.as_struct()).find_map(|inner| find_real(&inner, name, depth - 1))
}

/// The block named `name` in `s` or in a struct inside it (Halo CE keeps
/// an object's `attachments` at the root, later games under `object`).
fn find_block_elements<'a>(s: &TagStruct<'a>, name: &str, depth: usize) -> Option<Vec<TagStruct<'a>>> {
    if s.field(name).and_then(|f| f.as_block()).is_some() {
        return Some(elements_of(s, name));
    }
    if depth == 0 {
        return None;
    }
    s.fields().filter_map(|f| f.as_struct()).find_map(|inner| find_block_elements(&inner, name, depth - 1))
}

/// The paths of every tag reference of group `group` (four bytes, as
/// stored) among `s`'s own fields.
fn refs_of_group(s: &TagStruct<'_>, group: [u8; 4], extension: &str) -> Vec<String> {
    s.field_names()
        .filter_map(|name| s.read_tag_ref_with_group(name))
        .filter(|(g, path)| g.to_be_bytes() == group && !path.is_empty())
        .map(|(_, path)| strip_extension(path, extension))
        .collect()
}

fn strip_extension(path: String, extension: &str) -> String {
    match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case(extension) => stem.to_owned(),
        _ => path,
    }
}

/// A sound scenery definition's looping sounds and the distances their
/// sounds give.
#[derive(Debug, Clone, Default, PartialEq)]
struct DefinitionSound {
    loops: Vec<String>,
    distance: Option<(f32, f32)>,
}

fn definition_sound(p: &BackendTags, path: &str, sounds: &mut HashMap<String, Option<(f32, f32)>>, warnings: &mut Vec<String>) -> DefinitionSound {
    let mut out = DefinitionSound::default();
    let definition = match p.read_tag("sound_scenery", path) {
        Ok(tag) => tag,
        Err(error) => {
            warnings.push(format!("sound_scenery {path}: {error}"));
            return out;
        }
    };
    let root = definition.root();
    for attachment in find_block_elements(&root, "attachments", 2).unwrap_or_default() {
        out.loops.extend(refs_of_group(&attachment, *b"lsnd", "sound_looping"));
    }
    let (mut min, mut max) = (f32::INFINITY, 0.0f32);
    for looping in &out.loops {
        let Ok(tag) = p.read_tag("sound_looping", looping) else {
            warnings.push(format!("sound_looping {looping}: did not read"));
            continue;
        };
        let root = tag.root();
        let mut parts: Vec<String> = Vec::new();
        for block in ["track", "detail sound"] {
            if let Some(b) = root.block_containing(block) {
                for e in (0..b.len()).filter_map(|i| b.element(i)) {
                    parts.extend(refs_of_group(&e, *b"snd!", "sound"));
                }
            }
        }
        for sound in parts {
            let bounds = *sounds.entry(sound.clone()).or_insert_with(|| {
                let tag = p.read_tag("sound", &sound).ok()?;
                let root = tag.root();
                Some((find_real(&root, "minimum distance", 3)?, find_real(&root, "maximum distance", 3)?))
            });
            if let Some((lo, hi)) = bounds
                && hi > 0.0
            {
                min = min.min(lo);
                max = max.max(hi);
            }
        }
    }
    if max > 0.0 {
        out.distance = Some((min.min(max), max));
    }
    out
}

/// The element's `sound_scenery` struct (Halo 2 on): volume, override.
fn element_sound(element: &TagStruct<'_>) -> Option<(SoundVolume, Option<(f32, f32)>)> {
    let s = element.descend("sound_scenery")?;
    let height = s.read_real("height").unwrap_or(0.0);
    let volume = match s.field("volume type") {
        Some(f) if f.enum_is("vertical cylinder") => SoundVolume::Cylinder { height },
        Some(f) if f.enum_is("pill") => SoundVolume::Pill { height },
        _ => SoundVolume::Sphere,
    };
    let bounds = s.read_real_bounds("override distance bounds");
    Some((volume, (bounds.upper > 0.0).then_some((bounds.lower, bounds.upper))))
}

/// The up axis of an element's orientation (`euler_basis`'s third row).
fn up_of(orientation: &SubjectOrientation) -> [f32; 3] {
    match orientation {
        SubjectOrientation::Euler(angles) => euler_basis(*angles)[2],
        SubjectOrientation::Basis { up: Some(up), .. } => up.to_array(),
        _ => [0.0, 0.0, 1.0],
    }
}

/// The level's sound markers: the subject table's sound scenery (with each
/// definition's distances read through `p`) and acoustic volumes, and the
/// acoustic transitions (the scenario's sound scenery resource when it
/// names one, else the inline block).
pub fn read_sound(level: &Level, table: &SubjectTable, p: &BackendTags) -> SoundData {
    let mut out = SoundData::default();
    let mut owners = OwnerTags::new(&level.scenario.path);
    let mut definitions: HashMap<String, DefinitionSound> = HashMap::new();
    let mut sounds: HashMap<String, Option<(f32, f32)>> = HashMap::new();
    let id = SubjectBlockId::Object(ObjectType::SoundScenery);
    if let Some(block) = table.block(id) {
        for e in &block.elements {
            let definition = e.definition.as_ref().map(|d| d.path.clone());
            let read = match &definition {
                Some(path) => {
                    if !definitions.contains_key(path) {
                        let value = definition_sound(p, path, &mut sounds, &mut out.warnings);
                        definitions.insert(path.clone(), value);
                    }
                    definitions.get(path).cloned().unwrap_or_default()
                }
                None => DefinitionSound::default(),
            };
            let (volume, over) = with_element(&mut owners, p, table, block.row, e, |s| element_sound(&s)).flatten().unwrap_or((SoundVolume::Sphere, None));
            let (distance, distance_source) = match (over, read.distance) {
                (Some(d), _) => (Some(d), Some(DistanceSource::Override)),
                (None, Some(d)) => (Some(d), Some(DistanceSource::Definition)),
                (None, None) => (None, None),
            };
            out.scenery.push(SoundSceneryMarker {
                subject: SubjectRef::element(e.source.into(), id, e.index),
                name: e.name.clone(),
                definition,
                position: e.position.to_array(),
                up: normalize(up_of(&e.orientation)),
                volume,
                distance,
                distance_source,
                loops: read.loops,
            });
        }
    }
    for kind in [AcousticKind::Space, AcousticKind::Sector, AcousticKind::AtmosphereDumpling, AcousticKind::WeatherDumpling] {
        let Some(block) = table.block(kind.block()) else { continue };
        out.volumes.extend(block.elements.iter().filter_map(|e| volume_of(kind, e)));
    }
    out.transitions = acoustic_transitions(level, table.game, p, &mut out.warnings);
    out
}
