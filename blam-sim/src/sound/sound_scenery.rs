//! Ares `sound/sound_scenery`: the scenario's sound scenery for the debug
//! views (`blam_render::sound::sound_manager_debug` draws it) and the card's
//! audition: each placement's volume (Halo 2 on: the element's
//! `sound_scenery/volume type`, `height`, `override distance bounds`, as the
//! level read them,
//! [`SoundPlacement`](crate::sound::structure_sound::SoundPlacement); Halo CE
//! has only spheres) and its distances.
//!
//! [`resolve_scenery_distances`] applies the definition's load-time bounds
//! and then the placement override. Halo CE still resolves individual
//! loop components through the same distance rules as the voices.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::io::slice::f32_at;
use blam_tags::math::matrix_math::euler_basis;
use blam_tags::math::real_math::{dot, length, minus, plus, scaled, unit_by_reciprocal_over_pico as normalize};

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario_subjects::{SubjectBlockId, SubjectOrientation, SubjectRef, SubjectTable};
use crate::scenario::scenario_zone_state::Level;
use crate::sound::game_sound_spatialization::{loop_distance_bounds, placement_distance};
use crate::sound::looping_sound_definitions::LoopingSoundDefinition;
use crate::sound::sound_acoustics_definitions::{AcousticKind, AcousticTransition, AcousticVolume, volume_of};
use crate::sound::sound_classes::SoundTables;
use crate::sound::sound_definitions::{SoundDefinition, SoundParams, number};
use crate::sound::sound_rules::SoundRules;
use crate::tag_files::Tags;

/// A sound scenery's volume (`sound_scenery/volume type`; Halo CE has only
/// spheres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SoundVolume {
    Sphere,
    /// Up the element's up axis by `height`.
    Cylinder { height: f32 },
    Pill { height: f32 },
}

/// Below this a cylinder's or pill's axis has no length (spatial.md:
/// "height < 0.001").
const SHORT_AXIS: f32 = 0.001;

/// The listener's distance to a sound scenery's volume (spatial.md
/// "Shapes"; Ares `sound_manager.cpp:1636`, Reach / H4 360 `0x82D30B50` /
/// `0x82C7DF78`): a sphere measures to its origin; a vertical cylinder
/// projects onto its up axis, `t = dot(listener − origin, up) / height`,
/// and is out of reach (`None`: the engine's largest finite float) when
/// the height is below 0.001 or `t` is outside `[0, 1]`, else measures to
/// the axis at `t` (flat ends, no spherical caps); a pill measures to the
/// clamped segment, end caps included, and a short axis reduces to its
/// origin. `up` need not be normalized; a zero `up` is world up.
pub fn volume_distance(volume: SoundVolume, origin: [f32; 3], up: [f32; 3], listener: [f32; 3]) -> Option<f32> {
    let relative = minus(listener, origin);
    let up = unit_or_world_up(up);
    match volume {
        SoundVolume::Sphere => Some(length(relative)),
        SoundVolume::Cylinder { height } => {
            if !(height.is_finite() && height >= SHORT_AXIS) {
                return None;
            }
            let along = dot(relative, up);
            let t = along / height;
            if !(0.0..=1.0).contains(&t) {
                return None;
            }
            Some(length(minus(relative, scaled(up, along))))
        }
        SoundVolume::Pill { height } => {
            let t = if height.is_finite() && height >= SHORT_AXIS { (dot(relative, up) / height).clamp(0.0, 1.0) } else { 0.0 };
            let height = if height.is_finite() { height } else { 0.0 };
            Some(length(minus(relative, scaled(up, height * t))))
        }
    }
}

/// Where a sound scenery's voice appears to be for panning (Reach MCC
/// `0x1400CF490`): the origin moved up its axis by the listener's clamped
/// projection, `origin + up · height · clamp(t, 0, 1)`, with zero
/// projection on a short axis; a sphere is its origin. The flat-cylinder
/// rejection stays in [`volume_distance`] (audibility), not here.
pub fn volume_apparent_position(volume: SoundVolume, origin: [f32; 3], up: [f32; 3], listener: [f32; 3]) -> [f32; 3] {
    let height = match volume {
        SoundVolume::Sphere => return origin,
        SoundVolume::Cylinder { height } | SoundVolume::Pill { height } => height,
    };
    if !(height.is_finite() && height >= SHORT_AXIS) {
        return origin;
    }
    let up = unit_or_world_up(up);
    let t = (dot(minus(listener, origin), up) / height).clamp(0.0, 1.0);
    plus(origin, scaled(up, height * t))
}

fn unit_or_world_up(v: [f32; 3]) -> [f32; 3] {
    let l = length(v);
    if l.is_finite() && l > 1.0e-6 { scaled(v, 1.0 / l) } else { [0.0, 0.0, 1.0] }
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
    /// The element's authored `override distance bounds` as read (`None`
    /// when neither bound is positive), for a host that re-resolves the
    /// distances with the shared bounds resolver: Reach applies a lone
    /// positive minimum, the other titles need a positive maximum.
    pub override_bounds: Option<(f32, f32)>,
    /// The definition's `sound_looping` tags (what the card auditions).
    pub loops: Vec<String>,
    /// The definition's processed inner and outer cone angles in radians.
    /// Placement overrides and the playback sound's gain remain separate.
    pub definition_cone: Option<[f32; 2]>,
    /// Stored definition maximum, before the attached loops are accounted for.
    stored_maximum: Option<f32>,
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
            (None, _) => "no distance: its loops resolve no maximum".to_owned(),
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

/// The block named `name` in `s` or in a struct inside it (Halo CE keeps
/// an object's `attachments` at the root, later games under `object`).
fn find_block_elements<'a>(s: &TagStruct<'a>, name: &str, depth: usize) -> Option<Vec<TagStruct<'a>>> {
    if s.field(name).and_then(|f| f.as_block()).is_some() {
        return Some(s.elements(name));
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

/// A sound scenery definition's looping sounds.
#[derive(Debug, Clone, Default, PartialEq)]
struct DefinitionSound {
    loops: Vec<String>,
    stored_maximum: Option<f32>,
}

fn definition_sound(tags: &Tags, path: &str, warnings: &mut Vec<String>) -> DefinitionSound {
    let mut out = DefinitionSound::default();
    let definition = match tags.tag((b"ssce", path)) {
        Ok(tag) => tag,
        Err(error) => {
            warnings.push(format!("sound_scenery {path}: {error}"));
            return out;
        }
    };
    let root = definition.root();
    out.stored_maximum = match tags.game() {
        // Halo 2 0x6CC9C0: the second word of the trailing pad.
        Some(GameId::Halo2) if root.size() == 272 => f32_at(root.raw(), 260, definition.endian).ok(),
        // H3/ODST/Reach and H4/H2AMP: the second of the four trailing words
        // is stored as integer bits, including H4's +472 (0x1406E9BA0).
        Some(GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) => Some(f32::from_bits(root.int("YJNXHAWAO2") as u32)),
        Some(GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => None,
    }.filter(|maximum| maximum.is_finite() && *maximum > 0.0);
    for attachment in find_block_elements(&root, "attachments", 2).unwrap_or_default() {
        out.loops.extend(refs_of_group(&attachment, *b"lsnd", "sound_looping"));
    }
    out
}

/// Resolve the definition's loop bounds and cone, and then the distance
/// override of the placement. Unreadable loops are reported once.
pub fn resolve_scenery_distances(data: &mut SoundData, tags: &Tags, tables: &SoundTables) {
    let Some(game) = tags.game() else { return };
    // A tag that did not read is no contributor: its empty definition would
    // otherwise lend the class's bounds.
    let sound = |path: &str| -> Option<Arc<SoundDefinition>> {
        let definition = tags.runtime::<SoundDefinition>((b"snd!", path), &SoundParams::default()).ok()?;
        (!definition.notes.iter().any(|note| note.starts_with("MissingTag"))).then_some(definition)
    };
    let class = |index: Option<u16>| tables.classes.class(index).cloned();
    let wwise = SoundRules::of(game).wwise;
    let mut loops = HashMap::new();
    for scenery in &mut data.scenery {
        let mut bounds = scenery.stored_maximum.map(|maximum| (f32::MAX, maximum));
        let mut cone = scenery.definition_cone.map(|_| [std::f32::consts::PI; 2]);
        for path in &scenery.loops {
            let resolved = *loops.entry(path.to_ascii_lowercase()).or_insert_with(|| match tags.runtime::<LoopingSoundDefinition>((b"lsnd", path.as_str()), &()) {
                Ok(looping) if wwise => Some((wwise_definition_distances(&looping, &sound), None)),
                Ok(looping) if matches!(game, GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) => loop_distance_bounds(game, &looping, &sound, &class).map(|b| ((b.minimum, b.maximum), None)),
                Ok(looping) => {
                    let bounds = if game == GameId::Halo2 {
                        // Halo 2 0x6CC9C0 reads the two runtime floats inside
                        // the loop tag's padding, +28 and +32.
                        tags.tag((b"lsnd", path.as_str())).ok().and_then(|tag| {
                            let root = tag.root();
                            if root.size() != 76 {
                                return loop_distance_bounds(game, &looping, &sound, &class).map(|b| (b.minimum, b.maximum));
                            }
                            Some((f32_at(root.raw(), 28, tag.endian).ok()?, f32_at(root.raw(), 32, tag.endian).ok()?))
                        }).unwrap_or(looping.distance_bounds)
                    } else {
                        looping.distance_bounds
                    };
                    Some((bounds, legacy_definition_cone(game, &looping, tags)))
                }
                Err(error) => {
                    data.warnings.push(format!("sound_looping {path}: {error}"));
                    None
                }
            });
            if let Some(((min, max), angles)) = resolved {
                bounds = Some(bounds.map_or((min, max), |(lo, hi)| (lo.min(min), hi.max(max))));
                if angles.is_some() {
                    cone = angles;
                }
            }
        }
        let bounds = bounds.filter(|(_, hi)| *hi > 0.0).map(|(lo, hi)| (lo.min(hi), hi));
        let (distance, source) = resolved_distance(game, scenery.override_bounds, bounds);
        scenery.distance = distance;
        scenery.distance_source = source;
        scenery.definition_cone = cone;
    }
}

/// Halo 2 0x6CC9C0, H3 0x1405C8C90, ODST 0x140651B80, Reach
/// 0x14064F580: the last eligible attachment's first track `loop` wins.
/// Sapien reads the referenced sound itself, before any preview edition or
/// language selection. The eligibility bit is not the angle magnitude.
fn legacy_definition_cone(game: GameId, looping: &LoopingSoundDefinition, tags: &Tags) -> Option<[f32; 2]> {
    let sound = looping.tracks.first()?.r#loop.as_deref()?;
    let tag = tags.skim((b"snd!", sound)).ok()?;
    let root = tag.root();
    let playback = root.descend("playback").unwrap_or(root);
    let blocked = match game {
        GameId::Halo2 => root.field("flags").and_then(|field| field.flag_bits()).unwrap_or(0) & 0x4000 != 0,
        GameId::Halo3 | GameId::Halo3Odst => playback.int("internal flags") & 0x10 != 0,
        GameId::HaloReach => playback.int("internal flags") & 1 != 0,
        GameId::HaloCe | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return None,
    };
    if blocked {
        return None;
    }
    Some([number(&playback, "inner cone angle")?, number(&playback, "outer cone angle")?])
}

/// The scenery load step overrides the object's stored bounding radius in
/// Reach 0x14064F580, Halo 4 0x1406E9BA0 and H2AMP 0x1406E8290.
pub(crate) fn loaded_bounding_radius(game: GameId) -> Option<f32> {
    match game {
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => Some(1.0),
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    }
}

/// What one attached looping sound gives a Halo 4 or H2AMP `sound_scenery`
/// as the game loads it (`0x1406E9BA0`, H2AMP `0x1406E8290`): the minimum is
/// its lower `runtime distance bounds`; the maximum the largest of its upper
/// one and the `Max Radius` of its first track's `in` and `loop`. The caller
/// also includes the scenery definition's stored maximum.
fn wwise_definition_distances(looping: &LoopingSoundDefinition, sound: &dyn Fn(&str) -> Option<Arc<SoundDefinition>>) -> (f32, f32) {
    let (lower, upper) = looping.distance_bounds;
    let radius = |path: &Option<String>| path.as_deref().and_then(sound).map_or(0.0, |s| s.events.max_radius);
    let track = looping.tracks.first().map_or(0.0, |track| radius(&track.r#in).max(radius(&track.r#loop)));
    let maximum = if upper.is_finite() { upper.max(track) } else { track };
    let minimum = if lower.is_finite() { lower.max(0.0) } else { 0.0 };
    (minimum, maximum)
}

/// Culling uses the finished sound range even before the listener starts.
/// The object's load-time radius of one remains the fallback for a silent tag.
pub(crate) fn wwise_scenery_reach(tags: &Tags, path: &str) -> Option<f32> {
    let definition = definition_sound(tags, path, &mut Vec::new());
    let sound = |name: &str| tags.runtime::<SoundDefinition>((b"snd!", name), &SoundParams::default()).ok();
    definition.loops.iter()
        .filter_map(|name| tags.runtime::<LoopingSoundDefinition>((b"lsnd", name.as_str()), &()).ok())
        .map(|looping| wwise_definition_distances(&looping, &sound).1)
        .chain(definition.stored_maximum)
        .filter(|maximum| maximum.is_finite() && *maximum > 0.0)
        .reduce(f32::max)
}

/// An authored override's distance pair as the bounds resolver wants it:
/// `None` when neither bound is a positive finite distance.
fn override_of(lower: f32, upper: f32) -> Option<(f32, f32)> {
    let positive = |v: f32| v.is_finite() && v > 0.0;
    (positive(lower) || positive(upper)).then_some((lower, upper))
}

/// A marker's distances from the placement override and the definition's,
/// by the same per-game rule as [`sound_distance_bounds`]
/// ([`placement_distance`]: Halo 3 on take each positive bound
/// independently, Halo 2 needs a positive maximum; the minimum is clamped
/// to the maximum).
///
/// [`sound_distance_bounds`]: crate::sound::game_sound_spatialization::sound_distance_bounds
fn resolved_distance(game: GameId, over: Option<(f32, f32)>, definition: Option<(f32, f32)>) -> (Option<(f32, f32)>, Option<DistanceSource>) {
    match placement_distance(game, definition, over) {
        Some((bounds, true)) => (Some(bounds), Some(DistanceSource::Override)),
        Some((bounds, false)) => (Some(bounds), Some(DistanceSource::Definition)),
        None => (None, None),
    }
}

/// The up axis of an element's orientation (`euler_basis`'s third row).
fn up_of(orientation: &SubjectOrientation) -> [f32; 3] {
    match orientation {
        SubjectOrientation::Euler(angles) => euler_basis(*angles)[2],
        SubjectOrientation::Basis { up: Some(up), .. } => up.to_array(),
        _ => [0.0, 0.0, 1.0],
    }
}

/// The level's sound markers: the subject table's sound scenery (each
/// definition's looping sounds read through `tags`; its distances are the
/// element's override alone until the caller runs
/// [`resolve_scenery_distances`] with the classes it plays) and acoustic
/// volumes, and the scenario's acoustic transitions, joined over its layers
/// (Reach's sound scenery resource, Halo 4's child scenarios).
pub fn read_sound(level: &Level, table: &SubjectTable, tags: &Tags) -> SoundData {
    let mut out = SoundData::default();
    let mut definitions: HashMap<String, DefinitionSound> = HashMap::new();
    let id = SubjectBlockId::Object(ObjectType::SoundScenery);
    if let Some(block) = table.block(id) {
        for e in &block.elements {
            let definition = e.definition.as_ref().map(|d| d.path.clone());
            let read = match &definition {
                Some(path) => {
                    if !definitions.contains_key(path) {
                        let value = definition_sound(tags, path, &mut out.warnings);
                        definitions.insert(path.clone(), value);
                    }
                    definitions.get(path).cloned().unwrap_or_default()
                }
                None => DefinitionSound::default(),
            };
            let subject = SubjectRef::element(e.source, id, e.index);
            let placement = level.scenario.slot_of(&subject).and_then(|slot| level.scenario.placements[slot].sound);
            let over = placement.and_then(|p| p.distances).and_then(|p| p.distance_bounds()).and_then(|(lo, hi)| override_of(lo, hi));
            // The override alone: the caller resolves the loops' bounds
            // with the classes of its edition (`resolve_scenery_distances`).
            let (distance, distance_source) = resolved_distance(table.game, over, None);
            out.scenery.push(SoundSceneryMarker {
                subject,
                name: e.name.clone(),
                definition,
                position: e.position.to_array(),
                up: normalize(up_of(&e.orientation)),
                volume: placement.map_or(SoundVolume::Sphere, |p| p.volume),
                distance,
                distance_source,
                override_bounds: over,
                loops: read.loops,
                definition_cone: (!matches!(table.game, GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest)).then_some([std::f32::consts::PI; 2]),
                stored_maximum: read.stored_maximum,
            });
        }
    }
    for kind in [AcousticKind::Space, AcousticKind::Sector, AcousticKind::AtmosphereDumpling, AcousticKind::WeatherDumpling] {
        let Some(block) = table.block(kind.block()) else { continue };
        out.volumes.extend(block.elements.iter().filter_map(|e| volume_of(kind, e)));
    }
    if SoundRules::of(table.game).acoustic_volumes {
        let transitions = level.scenario.acoustics.transitions.iter().enumerate();
        out.transitions = transitions
            .map(|(index, t)| AcousticTransition { index, center: t.center, forward: t.forward, up: t.up, half_width: t.width, half_height: t.height })
            .collect();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const UP: [f32; 3] = [0.0, 0.0, 1.0];

    #[test]
    fn a_cylinder_measures_to_its_axis_and_rejects_beyond_its_ends() {
        let c = SoundVolume::Cylinder { height: 4.0 };
        assert_eq!(volume_distance(c, [0.0; 3], UP, [3.0, 0.0, 2.0]), Some(3.0));
        // Above the top or below the base: out of reach (no caps).
        assert_eq!(volume_distance(c, [0.0; 3], UP, [3.0, 0.0, 5.0]), None);
        assert_eq!(volume_distance(c, [0.0; 3], UP, [0.0, 0.0, -0.5]), None);
        // A flat cylinder is never in reach.
        assert_eq!(volume_distance(SoundVolume::Cylinder { height: 0.0005 }, [0.0; 3], UP, [0.0; 3]), None);
    }

    #[test]
    fn a_pill_measures_to_its_clamped_segment() {
        let p = SoundVolume::Pill { height: 4.0 };
        assert_eq!(volume_distance(p, [0.0; 3], UP, [3.0, 0.0, 2.0]), Some(3.0));
        assert_eq!(volume_distance(p, [0.0; 3], UP, [0.0, 0.0, 7.0]), Some(3.0), "the end cap");
        // A degenerate pill is a sphere at its origin.
        assert_eq!(volume_distance(SoundVolume::Pill { height: 0.0 }, [0.0; 3], UP, [0.0, 0.0, 2.0]), Some(2.0));
        assert_eq!(volume_distance(SoundVolume::Sphere, [1.0, 0.0, 0.0], UP, [4.0, 4.0, 0.0]), Some(5.0));
    }

    #[test]
    fn the_apparent_position_clamps_along_the_axis() {
        let c = SoundVolume::Cylinder { height: 4.0 };
        assert_eq!(volume_apparent_position(c, [0.0; 3], UP, [3.0, 0.0, 2.0]), [0.0, 0.0, 2.0]);
        assert_eq!(volume_apparent_position(c, [0.0; 3], UP, [3.0, 0.0, 9.0]), [0.0, 0.0, 4.0]);
        assert_eq!(volume_apparent_position(c, [1.0, 1.0, 1.0], UP, [3.0, 0.0, -9.0]), [1.0, 1.0, 1.0]);
        assert_eq!(volume_apparent_position(SoundVolume::Sphere, [1.0, 2.0, 3.0], UP, [0.0; 3]), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn a_minimum_only_override_survives_for_reach() {
        assert_eq!(override_of(3.0, 0.0), Some((3.0, 0.0)), "kept for the resolver");
        assert_eq!(override_of(0.0, 0.0), None);
        assert_eq!(override_of(f32::NAN, -1.0), None);
        let def = Some((1.0, 10.0));
        // Reach: the lone minimum replaces the definition's.
        assert_eq!(resolved_distance(GameId::HaloReach, Some((3.0, 0.0)), def), (Some((3.0, 10.0)), Some(DistanceSource::Override)));
        assert_eq!(resolved_distance(GameId::HaloReach, Some((30.0, 0.0)), def).0, Some((10.0, 10.0)), "clamped to the maximum");
        // Halo 3 too (Ares `game_sound.cpp:3094–3151`: each positive
        // bound independently); Halo 2 ignores it without a positive maximum.
        assert_eq!(resolved_distance(GameId::Halo3, Some((3.0, 0.0)), def), (Some((3.0, 10.0)), Some(DistanceSource::Override)));
        assert_eq!(resolved_distance(GameId::Halo2, Some((3.0, 0.0)), def), (def, Some(DistanceSource::Definition)));
        // A full override wins everywhere; a zero minimum keeps the definition's.
        assert_eq!(resolved_distance(GameId::Halo3, Some((2.0, 20.0)), def).0, Some((2.0, 20.0)));
        assert_eq!(resolved_distance(GameId::Halo2, Some((0.0, 20.0)), def).0, Some((1.0, 20.0)));
    }

    #[test]
    fn wwise_scenery_reads_the_stored_maximum_as_float_bits() {
        use blam_tags::{TagFieldData, TagFile};
        use crate::scenario::scenario::PlacementSource;
        use crate::tag_files::test_kits::{definitions_root, documents};

        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let mut tag = TagFile::new(definitions_root().join(game.as_str()).join("sound_scenery.json")).expect("the scenery definition");
            let mut root = tag.root_mut();
            root.field_mut("YJNXHAWAO2").expect("the stored maximum").set(TagFieldData::LongInteger(54.25_f32.to_bits() as i32)).expect("a long integer");
            let kit = documents(game, vec![(b"ssce", "scenery\\emitter", tag)]);
            let mut warnings = Vec::new();
            let read = definition_sound(&kit.tags(), "scenery\\emitter", &mut warnings);
            assert_eq!(read.stored_maximum, Some(54.25), "{game:?}: {warnings:?}");
            assert_eq!(wwise_scenery_reach(&kit.tags(), "scenery\\emitter"), Some(54.25));
            let mut data = SoundData {
                scenery: vec![SoundSceneryMarker {
                    subject: SubjectRef::Placement { source: PlacementSource::Scenario, kind: ObjectType::SoundScenery, block_index: 0 },
                    name: None,
                    definition: Some("scenery\\emitter".into()),
                    position: [0.0; 3],
                    up: UP,
                    volume: SoundVolume::Sphere,
                    distance: None,
                    distance_source: None,
                    override_bounds: None,
                    loops: read.loops,
                    definition_cone: Some([std::f32::consts::PI; 2]),
                    stored_maximum: read.stored_maximum,
                }],
                ..SoundData::default()
            };
            resolve_scenery_distances(&mut data, &kit.tags(), &SoundTables::empty(game));
            assert_eq!(data.scenery[0].distance, Some((54.25, 54.25)), "the stored maximum seeds the bounds even without an attached loop");
        }
    }

    #[test]
    fn legacy_scenery_uses_only_an_eligible_first_track_loop_for_its_cone() {
        use blam_tags::{TagFieldData, TagFile};
        use crate::sound::looping_sound_definitions::LoopTrack;
        use crate::tag_files::test_kits::{definitions_root, documents};

        for (game, blocked_bit) in [(GameId::Halo3, 0x10), (GameId::Halo3Odst, 0x10), (GameId::HaloReach, 1)] {
            let definitions = definitions_root().join(game.as_str());
            let sound = |bits| {
                let mut tag = TagFile::new(definitions.join("sound.json")).expect("a sound");
                let mut root = tag.root_mut();
                root.field_path_mut("playback/internal flags").expect("internal flags").set(TagFieldData::LongInteger(bits)).expect("an integer");
                root.field_path_mut("playback/inner cone angle").expect("inner angle").set(TagFieldData::Angle(0.25)).expect("an angle");
                root.field_path_mut("playback/outer cone angle").expect("outer angle").set(TagFieldData::Angle(0.75)).expect("an angle");
                tag
            };
            let looping = TagFile::new(definitions.join("sound_looping.json")).expect("a looping sound");
            let kit = documents(game, vec![(b"snd!", "allowed", sound(0)), (b"snd!", "blocked", sound(blocked_bit)), (b"lsnd", "scenery_loop", looping)]);
            let tags = kit.tags();
            let mut looping = tags.runtime::<LoopingSoundDefinition>((b"lsnd", "scenery_loop"), &()).expect("the looping sound");
            let tracks = &mut Arc::make_mut(&mut looping).tracks;
            tracks.push(LoopTrack { r#in: Some("allowed".into()), r#loop: Some("blocked".into()), ..LoopTrack::default() });
            tracks.push(LoopTrack { r#loop: Some("allowed".into()), ..LoopTrack::default() });
            assert_eq!(legacy_definition_cone(game, &looping, &tags), None, "{game:?}: a blocked first track never falls through");
            Arc::make_mut(&mut looping).tracks[0].r#loop = Some("allowed".into());
            assert_eq!(legacy_definition_cone(game, &looping, &tags), Some([0.25, 0.75]), "{game:?}");
        }
    }
}
