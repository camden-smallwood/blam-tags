//! Ares `sound/sound_scenery`: the scenario's sound scenery for the debug
//! views (`blam_render::sound::sound_manager_debug` draws it) and the card's
//! audition: each placement's volume (Halo 2 on: the element's
//! `sound_scenery/volume type`, `height`, `override distance bounds`; Halo CE
//! has only spheres) and its distances.
//!
//! **The distances** ([`resolve_scenery_distances`]): the voices' own
//! resolver, not an inference: each `lsnd` attachment's
//! `loop_distance_bounds` (its tracks' and details' sounds by role, class
//! defaults included, the tag's runtime bounds when none contributes), over
//! the definition's loops the smallest minimum and the largest maximum, then
//! the element's override by the game's rule (`placement_distance`).

use std::collections::HashMap;

use blam_tags::TagStruct;

use crate::objects::object_placement::ObjectType;
use blam_tags::math::matrix_math::euler_basis;
use crate::scenario::scenario_lights::{OwnerTags, elements_of, with_element};
use blam_tags::math::real_math::unit_by_reciprocal_over_pico as normalize;
use crate::scenario::scenario_subjects::{SubjectBlockId, SubjectOrientation, SubjectRef, SubjectTable};
use crate::scenario::scenario_zone_state::Level;
use crate::sound::sound_acoustics_definitions::{AcousticKind, AcousticTransition, AcousticVolume, acoustic_transitions, volume_of};
use crate::sound::game_sound_spatialization::{PlacementOverride, placement_distance};
use crate::sound::sound_definitions::DistanceEnvelope;
use crate::tag_files::BackendTags;
use blam_tags::game::GameId;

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
    let relative = sub3(listener, origin);
    let up = unit_or_world_up(up);
    match volume {
        SoundVolume::Sphere => Some(length3(relative)),
        SoundVolume::Cylinder { height } => {
            if !(height.is_finite() && height >= SHORT_AXIS) {
                return None;
            }
            let along = dot3(relative, up);
            let t = along / height;
            if !(0.0..=1.0).contains(&t) {
                return None;
            }
            Some(length3(sub3(relative, scale3(up, along))))
        }
        SoundVolume::Pill { height } => {
            let t = if height.is_finite() && height >= SHORT_AXIS { (dot3(relative, up) / height).clamp(0.0, 1.0) } else { 0.0 };
            let height = if height.is_finite() { height } else { 0.0 };
            Some(length3(sub3(relative, scale3(up, height * t))))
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
    let t = (dot3(sub3(listener, origin), up) / height).clamp(0.0, 1.0);
    add3(origin, scale3(up, height * t))
}

fn unit_or_world_up(v: [f32; 3]) -> [f32; 3] {
    let l = length3(v);
    if l.is_finite() && l > 1.0e-6 { scale3(v, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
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

/// A sound scenery definition's looping sounds.
#[derive(Debug, Clone, Default, PartialEq)]
struct DefinitionSound {
    loops: Vec<String>,
}

fn definition_sound(p: &BackendTags, path: &str, warnings: &mut Vec<String>) -> DefinitionSound {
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
    out
}

/// Every sound scenery's distances as the engine resolves them, through the
/// resolver the voices use (native.md §1 "Consequence": "replace the
/// overlay's inferred all-reference min/max with a shared, game-aware
/// resolver"): each looping sound's [`loop_distance_bounds`] (its tracks'
/// and details' sounds by role, class defaults from `classes`, the tag's
/// runtime bounds when none contributes), the smallest minimum and largest
/// maximum over the definition's loops, then the element's override
/// ([`placement_distance`]). A loop or sound that does not read
/// contributes nothing (the loop is noted once in the warnings).
///
/// [`loop_distance_bounds`]: crate::sound::game_sound_spatialization::loop_distance_bounds
pub fn resolve_scenery_distances(data: &mut SoundData, p: &BackendTags, classes: &crate::sound::sound_classes::SoundClasses, options: &crate::sound::sound_definitions::SoundReadOptions) {
    use crate::sound::game_sound_spatialization::DistanceBounds;
    use crate::sound::looping_sound_definitions::read_looping_sound;
    use crate::sound::sound_definitions::{SoundDefinition, read_sound_definition};
    use std::cell::RefCell;
    use std::sync::Arc;
    if data.scenery.is_empty() {
        return;
    }
    let game = p.game();
    let sounds: RefCell<HashMap<String, Option<Arc<SoundDefinition>>>> = RefCell::new(HashMap::new());
    let sound = |path: &str| -> Option<Arc<SoundDefinition>> {
        let key = path.to_ascii_lowercase();
        if let Some(known) = sounds.borrow().get(&key) {
            return known.clone();
        }
        let definition = read_sound_definition(p, path, options);
        // A tag that did not read is no contributor (its empty definition
        // would otherwise lend the class's bounds).
        let read = (!definition.notes.iter().any(|note| note.starts_with("MissingTag"))).then_some(definition);
        sounds.borrow_mut().insert(key, read.clone());
        read
    };
    let class = |index: Option<u16>| classes.class(index).cloned();
    let mut loops: HashMap<String, Option<DistanceBounds>> = HashMap::new();
    let mut warnings = Vec::new();
    for scenery in &mut data.scenery {
        let mut bounds: Option<(f32, f32)> = None;
        for path in &scenery.loops {
            let resolved = *loops.entry(path.to_ascii_lowercase()).or_insert_with(|| match read_looping_sound(p, path) {
                // H4 / H2AMP: the loop's own `maximum radius` (< 0.1 → 7.0,
                // native.md §2) when nothing else bounds it.
                Ok(looping) => crate::sound::game_sound_spatialization::loop_distance_bounds_with_radius(game, &looping, crate::sound::game_sound_spatialization::read_loop_maximum_radius(p, path), &sound, &class),
                Err(error) => {
                    warnings.push(error);
                    None
                }
            });
            if let Some(b) = resolved {
                bounds = Some(bounds.map_or((b.minimum, b.maximum), |(lo, hi)| (lo.min(b.minimum), hi.max(b.maximum))));
            }
        }
        let (distance, source) = resolved_distance(game, scenery.override_bounds, bounds);
        scenery.distance = distance;
        scenery.distance_source = source;
    }
    data.warnings.extend(warnings);
}

/// The element's `sound_scenery` struct (Halo 2 on): volume, override.
///
/// The override ([`PlacementOverride`]) carries every field the element
/// authors, each overriding on its own (producers.md: Ares
/// `game_sound.cpp:3094–3151`, positive minimum, maximum, inner and outer
/// cone **independently**, the outer cone gain when below unity; Reach
/// `0x140263140` replaces each nonzero field of its `override distance
/// parameters` independently, spatial.md):
///
/// - Halo 2 / 3 / ODST: `override distance bounds` (minimum, maximum).
/// - Reach on: `override distance parameters` (the whole
///   `sound_distance_parameters_struct`: don't obstruct, don't play, attack,
///   minimum, sustain begin and end, maximum, sustain dB).
/// - Every title: `override cone angle bounds` (inner, outer) and
///   `override outer cone gain` dB.
///
/// `None` when nothing overrides. A minimum-only override is kept so
/// [`sound_distance_bounds`] can apply the game's rule.
///
/// [`sound_distance_bounds`]: crate::sound::game_sound_spatialization::sound_distance_bounds
pub(crate) fn element_sound(element: &TagStruct<'_>) -> Option<(SoundVolume, Option<PlacementOverride>)> {
    let s = element.descend("sound_scenery")?;
    let height = s.read_real("height").unwrap_or(0.0);
    let volume = match s.field("volume type") {
        Some(f) if f.enum_is("vertical cylinder") => SoundVolume::Cylinder { height },
        Some(f) if f.enum_is("pill") => SoundVolume::Pill { height },
        _ => SoundVolume::Sphere,
    };
    let mut over = PlacementOverride::default();
    if let Some(parameters) = s.field("override distance parameters").and_then(|f| f.as_struct()) {
        let real = |name: &str| crate::sound::sound_definitions::number(&parameters, name).unwrap_or(0.0);
        over.minimum = real("minimum distance");
        over.maximum = real("maximum distance");
        over.envelope = DistanceEnvelope {
            dont_obstruct: real("don't obstruct distance"),
            dont_play: real("don't play distance"),
            attack: real("attack distance"),
            sustain_begin: real("sustain begin distance"),
            sustain_end: real("sustain end distance"),
            sustain_db: real("sustain db"),
        };
    } else {
        let bounds = s.read_real_bounds("override distance bounds");
        over.minimum = bounds.lower;
        over.maximum = bounds.upper;
    }
    let cone = s.read_angle_bounds("override cone angle bounds");
    over.inner_cone_angle = cone.lower;
    over.outer_cone_angle = cone.upper;
    over.outer_cone_gain_db = crate::sound::sound_definitions::number(&s, "override outer cone gain").unwrap_or(0.0);
    Some((volume, (!over.is_empty()).then_some(over)))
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
/// definition's looping sounds read through `p`; its distances are the
/// element's override alone until the caller runs
/// [`resolve_scenery_distances`] with the classes it plays) and acoustic
/// volumes, and the
/// acoustic transitions (the scenario's sound scenery resource when it
/// names one, else the inline block).
pub fn read_sound(level: &Level, table: &SubjectTable, p: &BackendTags) -> SoundData {
    let mut out = SoundData::default();
    let mut owners = OwnerTags::new(&level.scenario.path);
    let mut definitions: HashMap<String, DefinitionSound> = HashMap::new();
    let id = SubjectBlockId::Object(ObjectType::SoundScenery);
    if let Some(block) = table.block(id) {
        for e in &block.elements {
            let definition = e.definition.as_ref().map(|d| d.path.clone());
            let read = match &definition {
                Some(path) => {
                    if !definitions.contains_key(path) {
                        let value = definition_sound(p, path, &mut out.warnings);
                        definitions.insert(path.clone(), value);
                    }
                    definitions.get(path).cloned().unwrap_or_default()
                }
                None => DefinitionSound::default(),
            };
            let (volume, placement) = with_element(&mut owners, p, table, block.row, e, |s| element_sound(&s)).flatten().unwrap_or((SoundVolume::Sphere, None));
            let over = placement.and_then(|p| p.distance_bounds()).and_then(|(lo, hi)| override_of(lo, hi));
            // The override alone: the caller resolves the loops' bounds
            // with the classes of its edition (`resolve_scenery_distances`).
            let (distance, distance_source) = resolved_distance(table.game, over, None);
            out.scenery.push(SoundSceneryMarker {
                subject: SubjectRef::element(e.source.into(), id, e.index),
                name: e.name.clone(),
                definition,
                position: e.position.to_array(),
                up: normalize(up_of(&e.orientation)),
                volume,
                distance,
                distance_source,
                override_bounds: over,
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
}
