//! Halo 3's lens flares in a level as the game makes them: where they are
//! and what each is (sources, 1-h3-level E.6.1): `lens` attachments of
//! objects (sky scenery included: a "sun flare" is a `lens_flare` attached
//! to the sky), lights with a `Lens Flare` (`light_submit_lens_flares`, G
//! `0x1803A046C`, Ares `objects/lights.cpp:1643`), and the `lens_flare`
//! parts of the effects objects' attachments start
//! (`effect_generate_lens_flares`, Ares `effects/effects.cpp:5882`), as
//! Ares' three `lens_flares_create` callers submit them. An object
//! attachment's flare takes its primary × secondary scale, each named one
//! the object's function at rest (inactive: 0; Ares
//! `render_objects.cpp:1805-1835`), and is created only when that is above
//! 0; an effect attachment starts when its primary scale is empty or active
//! (`attachments_update`, Ares `objects.cpp:10606`), and its flares take the
//! effect's scales where the part says so. Every one makes a flare for each
//! marker of its name, 16 at most, and none where the model has no such
//! marker. The occlusion test and the draw are the renderer's. Reach and
//! Halo 4 take their sources from here; every game's tag is read by its own
//! rules ([`FlareRules`]).

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::math::periodic_functions::transition_function_evaluate;

use crate::effects::effects::{MOST_MARKERS, PartPlace};
use crate::effects::lens_flares::{FlareRules, bitmap_aspect};
use crate::effects::lens_flares_halo4::H4LensFlare;
use crate::game::game_rules::SimRules;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::lights::{Halo3Lights, OBJECT_FUNCTION_TIME};
use crate::objects::object_definitions::{elements, halo3_object_definition, has_flag, tag_ref};
use crate::objects::object_functions::live::{Live, NamedFunctions};
use crate::objects::object_lights_reach::{placed_markers, world_markers_up_to};
use crate::objects::object_placement::LevelObjects;
use crate::render::render_sky_reach::sky_follow;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// One map a level's flare draws with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlareMap {
    /// The bitmap tag's path.
    pub bitmap: String,
    pub index: i16,
}

/// A `lens_flare` tag of the level's table, read by its game's rules.
#[derive(Debug, Clone)]
pub struct Halo3FlareTag {
    pub path: String,
    pub first_person_only: bool,
    /// `falloff function`, a transition table index.
    pub falloff: u8,
    /// What it draws; none when no reflection has anything to draw.
    pub lens: Option<Arc<H4LensFlare>>,
    /// Its reflections' maps, by their `image`.
    pub maps: Vec<FlareMap>,
}

/// Two readings of one tag are the same.
impl PartialEq for Halo3FlareTag {
    fn eq(&self, other: &Self) -> bool {
        self.path.eq_ignore_ascii_case(&other.path)
    }
}

impl Halo3FlareTag {
    /// The flare tag at `path`, `aspect_of` giving each map's stretch
    /// ([`bitmap_aspect`]).
    pub fn read(path: &str, root: &TagStruct<'_>, rules: &'static FlareRules, aspect_of: impl Fn(&FlareMap) -> [f32; 2]) -> Self {
        let mut maps: Vec<(FlareMap, [f32; 2])> = Vec::new();
        let lens = H4LensFlare::read(*root, rules, &mut |bitmap, index| {
            let map = FlareMap { bitmap: bitmap.to_owned(), index };
            let place = maps.iter().position(|(known, _)| *known == map).unwrap_or_else(|| {
                let aspect = aspect_of(&map);
                maps.push((map, aspect));
                maps.len() - 1
            });
            Some((place, maps[place].1))
        });
        Self {
            path: path.to_owned(),
            first_person_only: has_flag(root, "flags", "only render in first person"),
            falloff: root.read_int_any("falloff function").and_then(|i| u8::try_from(i).ok()).unwrap_or(0),
            lens: lens.map(Arc::new),
            maps: maps.into_iter().map(|(map, _)| map).collect(),
        }
    }

    /// The flare tag at `path` by the rules of `p`'s game.
    pub fn load(p: &BackendTags, path: &str) -> Result<Self, String> {
        let tag = p.read_tag_shared("lens_flare", path).map_err(|error| format!("lens_flare {path}: {error}"))?;
        Ok(Self::read(path, &tag.root(), FlareRules::of_game(Some(p.game())), |map| map_aspect(p, map)))
    }

    /// The object functions its color curves name.
    pub fn color_inputs(&self) -> Vec<String> {
        let Some(lens) = &self.lens else { return Vec::new() };
        lens.color_inputs().filter(|name| !name.is_empty()).map(str::to_owned).collect()
    }
}

/// `map`'s stretch from the size its bitmap tag gives the image; square for a
/// bitmap or an image that does not read.
fn map_aspect(p: &BackendTags, map: &FlareMap) -> [f32; 2] {
    let size = || {
        let tag = p.read_tag_shared("bitmap", &map.bitmap).ok()?;
        let image = elements(&tag.root(), "bitmaps").into_iter().nth(usize::try_from(map.index).ok()?)?;
        Some((image.read_int_any("width")? as f32, image.read_int_any("height")? as f32))
    };
    size().map_or([1.0; 2], |(width, height)| bitmap_aspect(width, height))
}

/// What a flare hangs from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareOwner {
    /// A light in [`Halo3Lights::lights`].
    Light(u32),
    /// An object's attachment.
    Object { object: u32, attachment: u32 },
    /// A `light` an object attaches (Reach's `light_submit_lens_flares`),
    /// `light` its place among the object's attached lights.
    ObjectLight { object: u32, light: u32 },
    /// A sky's scenery attachment (`ScenarioModel::skies` index).
    Sky { sky: u32, attachment: u32 },
    /// A lens flare part of the effect an object's attachment starts.
    Effect { object: u32, attachment: u32, part: u32 },
    /// A lens flare part of a projectile's own effect, the projectile fired
    /// by an effect part of an object's (PROJ): one slot of its flights
    /// (`blam_render::render::render_lens_flares::ProjectileFlare`).
    Projectile { object: u32, part: u32, slot: u32 },
}

impl FlareOwner {
    /// Whether it draws in a view that draws `sky` (`ScenarioModel::skies`
    /// index): a sky's attachments are submitted with the sky, so those of a
    /// sky the view does not draw are not (Reach Sapien 0x140BB2AC0).
    pub fn shown_under(self, sky: Option<u16>) -> bool {
        match self {
            Self::Sky { sky: own, .. } => sky.map(u32::from) == Some(own),
            _ => true,
        }
    }
}

/// One flare in the level.
#[derive(Debug, Clone, PartialEq)]
pub struct FlareSource {
    pub owner: FlareOwner,
    /// An index into [`Halo3Flares::tags`].
    pub tag: u32,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// The light's colour, or the attachment's change colour.
    pub tint: [f32; 3],
    pub scale: f32,
    /// The root and parallax of the camera-following sky it hangs on, as for
    /// the sky's geometry ([`sky_follow`]).
    pub sky_follow: Option<([f32; 3], f32)>,
    /// Its `tint` and `scale` as the level plays, where they move.
    pub live: Option<LiveFlare>,
    /// The functions its tag's color curves name, of the object it is
    /// attached to; none where no curve names one.
    pub functions: Option<NamedFunctions>,
}

/// A flare's tint and scale by the level's clock: a light's color runs with
/// its age, an attachment's scale with the functions it names.
pub type LiveFlare = Live<([f32; 3], f32)>;

/// A flare that is not drawn, as a [`LiveFlare`] gives it.
pub const FLARE_OFF: ([f32; 3], f32) = ([0.0; 3], 0.0);

/// Object `index`'s attachment's flare, `tint`ed and scaled by `scales` over
/// its own `scale`; none where the scales it names hold still. `part` is as
/// [`AttachmentScales::scale`]'s.
fn live_attachment_flare(objects: &LevelObjects, index: usize, scales: &AttachmentScales, part: Option<[bool; 2]>, (tint, scale): ([f32; 3], f32)) -> Option<LiveFlare> {
    let object = Arc::clone(objects.live.moving(index, [scales.primary.as_str(), scales.secondary.as_str()])?);
    let scales = scales.clone();
    Some(Live::new(move |time| (tint, scale * scales.scale(part, |name| object.value_at(name, time)))))
}

/// The level's flares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo3Flares {
    pub tags: Vec<Halo3FlareTag>,
    pub sources: Vec<FlareSource>,
    pub warnings: Vec<String>,
}

impl Halo3Flares {
    /// The place in [`Self::tags`] of the flare tag at `path`, read when it is
    /// new; none for one that does not read or draws only in first person.
    pub fn tag(&mut self, p: &BackendTags, path: &str) -> Option<u32> {
        if let Some(known) = self.tags.iter().position(|tag| tag.path.eq_ignore_ascii_case(path)) {
            return Some(known as u32);
        }
        match Halo3FlareTag::load(p, path) {
            Ok(tag) => (!tag.first_person_only).then(|| {
                self.tags.push(tag);
                (self.tags.len() - 1) as u32
            }),
            Err(error) => {
                self.warnings.push(error);
                None
            }
        }
    }
}

#[derive(Default)]
pub struct FlareTable {
    pub tags: Vec<Halo3FlareTag>,
    by_path: std::collections::HashMap<String, Option<u32>>,
}

impl FlareTable {
    pub fn get(&mut self, p: &BackendTags, path: &str, warnings: &mut Vec<String>) -> Option<u32> {
        if let Some(&known) = self.by_path.get(path) {
            return known;
        }
        let read = match Halo3FlareTag::load(p, path) {
            Ok(flare) => (!flare.first_person_only).then(|| {
                self.tags.push(flare);
                (self.tags.len() - 1) as u32
            }),
            Err(error) => {
                warnings.push(error);
                None
            }
        };
        self.by_path.insert(path.to_owned(), read);
        read
    }
}

fn is_flare(r: &TagReference) -> bool {
    r.group == Some(u32::from_be_bytes(*b"lens"))
}

/// The marker name a `lens` attachment is looked up by: `root` is the root
/// node, as an empty name is, whatever the model's markers are called.
fn flare_marker_name(name: &str) -> &str {
    if name.eq_ignore_ascii_case("root") { "" } else { name }
}

/// Where object `index`'s `lens` attachment on `marker` puts its flares, in
/// the world (H3 Sapien 0x14085F990, ODST 0x1408D4820, Reach 0x140BDC940,
/// Halo 4 0x140C9B000, H2AMP 0x140C9E280): an empty name and `root` are the
/// root node, one flare; any other name is each of its markers the object
/// draws, at most 16, and none when the model has no such marker.
pub fn flare_attachment_places(objects: &LevelObjects, index: usize, marker: &str) -> Vec<RenderModelPreviewMarker> {
    world_markers_up_to(objects, index, flare_marker_name(marker), MOST_MARKERS)
}

/// An object attachment's two scale function names (empty for none), in the
/// order of B-7's `Halo3ObjectDefinition::attachments` (elements with a
/// `type`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AttachmentScales {
    pub primary: String,
    pub secondary: String,
}

impl AttachmentScales {
    /// A flare attachment's scale (`render_object`, Ares
    /// `render_objects.cpp:1805-1835`): 1, the primary's value when it names
    /// a function, times the secondary's; a named function that is not
    /// active reads 0. `value` is `object_get_function_value`: the value and
    /// whether it is active.
    pub fn flare_scale(&self, value: impl Fn(&str) -> (f32, bool)) -> f32 {
        let mut scale = 1.0;
        for name in [self.primary.as_str(), self.secondary.as_str()] {
            if !name.is_empty() {
                let (found, active) = value(name);
                scale *= if active { found } else { 0.0 };
            }
        }
        scale
    }

    /// Whether an effect attachment starts (`attachments_update`, Ares
    /// `objects.cpp:10606`): no primary scale, or an active one.
    pub fn effect_starts(&self, value: impl Fn(&str) -> (f32, bool)) -> bool {
        self.primary.is_empty() || value(self.primary.as_str()).1
    }

    /// The started effect's `scale_a` and `scale_b` (`effect_update`, Ares
    /// `effects.cpp:5775`): each scale's function value, 1 where it names
    /// none (`effect_new`'s default).
    pub fn effect_scales(&self, value: impl Fn(&str) -> (f32, bool)) -> [f32; 2] {
        [self.primary.as_str(), self.secondary.as_str()].map(|name| if name.is_empty() { 1.0 } else { value(name).0 })
    }

    /// What they scale a flare by: the attachment's own, or one of the
    /// effect it starts whose part takes `part` of the effect's scales
    /// ([`EffectFlarePart::scales`]), 0 while the effect is stopped.
    pub fn scale(&self, part: Option<[bool; 2]>, value: impl Fn(&str) -> (f32, bool)) -> f32 {
        match part {
            None => self.flare_scale(value),
            Some(part) if self.effect_starts(&value) => effect_part_scale(part, self.effect_scales(value)),
            Some(_) => 0.0,
        }
    }
}

/// The attachments' scale names of object definition `tag`.
///
/// F14-GLOW: the block sits in the definition's `object` struct, under its
/// type's (`vehicle` → `unit` → `object`), as B-7's
/// `Halo3ObjectDefinition::attachments` reads it, not at the tag's root.
/// Read at the root it was never found, so every attachment took
/// [`AttachmentScales::default`] (no names): each `lens_flare` attachment
/// drew at scale 1 and each effect attachment started, which lit every
/// parked vehicle (warthog `headlights` effect flares on `fx_headlight`,
/// mongoose `headlights`, banshee `running_lights` and `pod_flare`).
pub fn attachment_scales(p: &BackendTags, tag: &TagReference) -> Vec<AttachmentScales> {
    let Ok(file) = p.read_reference(tag) else { return Vec::new() };
    let Some(object) = crate::geometry::geometry_sampling::object_struct(file.root(), 0) else { return Vec::new() };
    read_attachment_scales(&object)
}

/// Each attachment's scale names (elements with a `type`) of an object
/// definition's `object` struct.
pub fn read_attachment_scales(object: &TagStruct<'_>) -> Vec<AttachmentScales> {
    elements(object, "attachments")
        .iter()
        .filter(|e| tag_ref(e, "type").is_some())
        .map(|e| AttachmentScales { primary: e.read_string_id("primary scale").unwrap_or_default(), secondary: e.read_string_id("secondary scale").unwrap_or_default() })
        .collect()
}

/// A `lens_flare` part of an effect's first event.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectFlarePart {
    pub flare: TagReference,
    pub place: PartPlace,
    /// The event has a duration (`event->duration != 0`), so the flare's age
    /// input runs and its scale takes `1 − falloff(age)`.
    pub lasts: bool,
    /// Its `A scales values:` / `B scales values:` take `type-specific
    /// scale` (`_effect_part_type_scale_bit`): the flare's scale is the
    /// effect's `scale_a` / times its `scale_b`.
    pub scales: [bool; 2],
}

/// The lens flare parts `effect_generate_lens_flares` (Ares
/// `effects.cpp:5882`, `0x180302A20`) creates at the effect's start: a
/// looping effect's first event `[inferred: the event playing at the still's
/// moment, time 0]`, each part whose `type` is a `lens_flare` and whose
/// `location` is valid, but not one `only in first person` (the camera
/// mode `effect_location_get_next_instance` filters by). `sim` is the game's
/// rules.
pub fn read_effect_flare_parts(root: &TagStruct<'_>, sim: &SimRules) -> Vec<EffectFlarePart> {
    let locations = elements(root, "locations");
    let Some(event) = elements(root, "events").into_iter().next() else { return Vec::new() };
    let lasts = event.read_real_bounds("duration bounds").upper != 0.0;
    elements(&event, "parts")
        .iter()
        .filter_map(|part| {
            let flare = tag_ref(part, "type").filter(is_flare)?;
            if part.read_enum_option("camera mode").is_some_and(|m| m.starts_with("only in first person")) {
                return None;
            }
            let place = PartPlace::read(*root, &locations, *part, sim)?;
            let scales = ["A scales values:", "B scales values:"].map(|field| has_flag(part, field, "type-specific scale"));
            Some(EffectFlarePart { flare, place, lasts, scales })
        })
        .collect()
}

fn effect_flare_parts(p: &BackendTags, sim: &SimRules, effect: &TagReference, warnings: &mut Vec<String>) -> Vec<EffectFlarePart> {
    match p.read_tag("effect", &effect.path) {
        Ok(file) => read_effect_flare_parts(&file.root(), sim),
        Err(error) => {
            warnings.push(format!("effect {}: {error}", effect.path));
            Vec::new()
        }
    }
}

/// An effect flare's scale at the still's moment (age 0): 1, times `1 −
/// falloff(0)` when its event lasts (`effect_generate_lens_flares`, the
/// flare's `falloff function` = `effect_falloff_function`).
pub fn effect_flare_scale(falloff: u8, lasts: bool) -> f32 {
    if lasts { 1.0 - transition_function_evaluate(falloff, 0.0) } else { 1.0 }
}

/// An effect flare part's share of its effect's scales
/// (`effect_generate_lens_flares`, Ares `effects.cpp:5916`, Reach Sapien
/// 0x1405BFA30, Halo 4 Sapien 0x14064C880): 1, `scale_a` where the part's A
/// scales take it, times `scale_b` where its B scales do.
pub fn effect_part_scale(takes: [bool; 2], effect: [f32; 2]) -> f32 {
    let mut scale = 1.0;
    if takes[0] {
        scale = effect[0];
    }
    if takes[1] {
        scale *= effect[1];
    }
    scale
}

/// Every flare: lights' `Lens Flare`s (at the light's position and forward,
/// tinted by its colour at `time`), objects' and skies' `lens_flare`
/// attachments at their markers (skies at the origin, scale 1), and the
/// lens flare parts of the effects objects' attachments start (G-FL). An
/// object attachment's scale functions read the object's functions at rest
/// ([`LevelObjects::function_at_rest`] at `OBJECT_FUNCTION_TIME`;
/// module doc), and as they move ([`FlareSource::live`]).
pub fn halo3_flare_sources(level: &Level, objects: &LevelObjects, lights: &Halo3Lights, time: f32, p: &BackendTags, sim: &SimRules) -> Halo3Flares {
    let at_rest = |object: usize, name: &str| objects.function_at_rest(object, name, OBJECT_FUNCTION_TIME);
    flare_sources_with(level, objects, lights, time, p, sim, &at_rest)
}

/// [`halo3_flare_sources`] with `value(object, name)` as
/// `object_get_function_value` (the value and whether it is active) at rest;
/// `sim` the game's simulation rules.
pub fn flare_sources_with(
    level: &Level,
    objects: &LevelObjects,
    lights: &Halo3Lights,
    time: f32,
    p: &BackendTags,
    sim: &SimRules,
    value: &dyn Fn(usize, &str) -> (f32, bool),
) -> Halo3Flares {
    let mut table = FlareTable::default();
    let mut out = Halo3Flares::default();
    for (index, light) in lights.lights.iter().enumerate() {
        let Some(flare) = &lights.tags[light.tag as usize].lens_flare else { continue };
        let Some(tag) = table.get(p, &flare.path, &mut out.warnings) else { continue };
        out.sources.push(FlareSource {
            owner: FlareOwner::Light(index as u32),
            tag,
            position: light.position,
            forward: light.forward,
            tint: lights.color(light, time),
            scale: 1.0,
            sky_follow: None,
            live: Some({
                let (light, tag) = (light.clone(), lights.tags[light.tag as usize].clone());
                Live::new(move |time| (light.color(&tag, time), 1.0))
            }),
            functions: None,
        });
    }
    let mut scales: HashMap<u32, Vec<AttachmentScales>> = HashMap::new();
    let mut effects: HashMap<String, Vec<EffectFlarePart>> = HashMap::new();
    for (object_index, object) in objects.objects.iter().enumerate() {
        let Some(definition) = objects.definition_of(object_index) else { continue };
        let Some(definition_index) = object.definition else { continue };
        let named = scales
            .entry(definition_index)
            .or_insert_with(|| {
                let named = attachment_scales(p, &definition.tag);
                if named.len() != definition.attachments.len() {
                    out.warnings.push(format!("{}: {} attachment scales read for {} attachments", definition.tag.path, named.len(), definition.attachments.len()));
                }
                named
            })
            .clone();
        let at_rest = |name: &str| value(object_index, name);
        for (attachment_index, attachment) in definition.attachments.iter().enumerate() {
            // `render_object` (Ares `render_objects.cpp:1805-1835`, Reach
            // Sapien 0x140BDCD72): the flare's scale is its primary ×
            // secondary scale function (an inactive one 0), created only
            // above 0; an effect starts when its primary scale is empty or
            // active (`attachments_update`).
            // An attachment whose names did not read keeps the primary scale
            // B-7 read, so it is never taken for unscaled.
            let scales_of = named
                .get(attachment_index)
                .cloned()
                .unwrap_or_else(|| AttachmentScales { primary: attachment.primary_scale.clone(), secondary: String::new() });
            if is_flare(&attachment.kind) {
                let tint = attachment.change_color.and_then(|c| object.change_colors.get(c).copied()).unwrap_or([1.0; 3]);
                let live = live_attachment_flare(objects, object_index, &scales_of, None, (tint, 1.0));
                let scale = scales_of.flare_scale(at_rest);
                if scale <= 0.0 && live.is_none() {
                    continue;
                }
                let places = flare_attachment_places(objects, object_index, &attachment.marker);
                if places.is_empty() {
                    continue;
                }
                let Some(tag) = table.get(p, &attachment.kind.path, &mut out.warnings) else { continue };
                let named = table.tags[tag as usize].color_inputs();
                let functions = (!named.is_empty()).then(|| NamedFunctions::of(objects, object_index, &named));
                out.sources.extend(places.iter().map(|place| FlareSource {
                    owner: FlareOwner::Object { object: object_index as u32, attachment: attachment_index as u32 },
                    tag,
                    position: place.position,
                    forward: place.axes[0],
                    tint,
                    scale,
                    sky_follow: None,
                    live: live.clone(),
                    functions: functions.clone(),
                }));
            } else if attachment.kind.group == Some(u32::from_be_bytes(*b"effe")) {
                if objects.live.moving(object_index, [scales_of.primary.as_str()]).is_none() && !scales_of.effect_starts(at_rest) {
                    continue;
                }
                let parts = effects.entry(attachment.kind.path.to_ascii_lowercase()).or_insert_with(|| effect_flare_parts(p, sim, &attachment.kind, &mut out.warnings)).clone();
                for (part_index, part) in parts.iter().enumerate() {
                    let places = part.place.level_frames(objects, object_index, &attachment.marker, sim);
                    if places.is_empty() {
                        continue;
                    }
                    let Some(tag) = table.get(p, &part.flare.path, &mut out.warnings) else { continue };
                    let own = effect_flare_scale(table.tags[tag as usize].falloff, part.lasts);
                    let live = live_attachment_flare(objects, object_index, &scales_of, Some(part.scales), ([1.0; 3], own));
                    let scale = own * scales_of.scale(Some(part.scales), at_rest);
                    if own <= 0.0 || (scale <= 0.0 && live.is_none()) {
                        continue;
                    }
                    out.sources.extend(places.iter().map(|place| FlareSource {
                        owner: FlareOwner::Effect { object: object_index as u32, attachment: attachment_index as u32, part: part_index as u32 },
                        tag,
                        position: place.position,
                        forward: place.axes[0],
                        tint: [1.0; 3],
                        scale,
                        sky_follow: None,
                        live: live.clone(),
                        functions: None,
                    }));
                }
            }
        }
    }
    sky_flare_sources(level, &mut table, &mut out, p);
    out.tags = table.tags;
    out
}

/// The skies' `lens_flare` attachments at their markers, a sky object at
/// the origin with scale 1 (`create_sky_object`); none on a marker the sky's
/// model lacks, as on any other object. A world-stationary H4/H2AMP
/// sky can also start a looping effect that supplies its flare. In contrast,
/// riverworld's sun is its sky model's own geometry (`sundisk`, `sun_ring`,
/// `sun_lines`, `sun_halves`).
pub fn sky_flare_sources(level: &Level, table: &mut FlareTable, out: &mut Halo3Flares, p: &BackendTags) {
    let effect_sky = single_h4_effect_sky(level, p.game());
    collect_sky_flares(level, table, out, p, |sky| effect_sky == Some(sky));
}

/// The H4 level renderer has a sky selection for each view. Keep candidates
/// for every active BSP's default sky; the caller must admit only the source
/// whose [`FlareOwner::Sky`] matches the view's selected sky.
pub fn view_selected_sky_flare_sources(level: &Level, table: &mut FlareTable, out: &mut Halo3Flares, p: &BackendTags) {
    let active: Vec<_> = h4_effect_sky_defaults(level, p.game()).flatten().collect();
    collect_sky_flares(level, table, out, p, |sky| active.contains(&sky));
}

fn collect_sky_flares(
    level: &Level,
    table: &mut FlareTable,
    out: &mut Halo3Flares,
    p: &BackendTags,
    effect_sky_active: impl Fn(u16) -> bool,
) {
    for (sky_index, sky) in level.scenario.skies.iter().enumerate() {
        let Some(r) = &sky.sky else { continue };
        let Some((definition, model)) = halo3_object_definition(p, r, &mut out.warnings) else { continue };
        // The variant an unnamed sky object takes (`model_find_variant_by_name`:
        // the default, else the first): its regions decide which markers exist.
        let variant = definition.variant_index("").and_then(|i| definition.variants.get(i));
        let regions = model.as_ref().map(|m| m.region_permutations(variant)).unwrap_or_default();
        // Read for the first flare alone: most skies hang none.
        let mut follow = None;
        let effect_scales = u16::try_from(sky_index).is_ok_and(&effect_sky_active)
            .then(|| world_sky_attachment_scales(p, r)).flatten();
        for (attachment_index, attachment) in definition.attachments.iter().enumerate() {
            let effect;
            let (flare, marker, from_effect) = if is_flare(&attachment.kind) {
                (&attachment.kind, flare_marker_name(&attachment.marker), false)
            } else {
                let Some(scales) = effect_scales.as_ref().and_then(|rows| rows.get(attachment_index)) else { continue };
                if attachment.kind.group != Some(u32::from_be_bytes(*b"effe"))
                    || !scales.primary.is_empty() || !scales.secondary.is_empty()
                {
                    continue;
                }
                let Ok(tag) = p.read_reference_shared(&attachment.kind) else { continue };
                let Some(part) = persistent_sky_flare(tag.root()) else { continue };
                effect = part;
                let location = if effect.1.eq_ignore_ascii_case(crate::effects::effects::REPLACE) { &attachment.marker } else { &effect.1 };
                (&effect.0, location.as_str(), true)
            };
            if from_effect {
                let Some(m) = &model else { continue };
                // MCC Sapien 0x14064A680 resolves a named effect location
                // against the object, then 0x14064C880 walks its instances.
                // Our stationary source represents one authored location.
                if marker.is_empty()
                    || m.markers.iter().filter(|m| m.group.eq_ignore_ascii_case(marker)).take(2).count() != 1
                    || m.marker(&attachment.marker, &regions).is_none()
                {
                    continue;
                }
            }
            let places = placed_markers(model.as_ref(), &regions, &IDENTITY_TRANSFORM, marker, MOST_MARKERS);
            if places.is_empty() {
                continue;
            }
            let Some(tag) = table.get(p, &flare.path, &mut out.warnings) else { continue };
            // H4 Sapien 0x14064CC29 submits the marker transform and
            // passes 1 separately as the radius multiplier. The flare's
            // effect scale takes the event falloff, not the marker's scale.
            let scale = if from_effect { effect_flare_scale(table.tags[tag as usize].falloff, true) } else { 1.0 };
            if scale <= 0.0 {
                continue;
            }
            let sky_follow = *follow.get_or_insert_with(|| model.as_ref().and_then(|model| sky_follow(p, &r.path, model)));
            out.sources.extend(places.iter().map(|place| FlareSource {
                owner: FlareOwner::Sky { sky: sky_index as u32, attachment: attachment_index as u32 },
                tag,
                position: place.position,
                forward: place.axes[0],
                tint: [1.0; 3],
                scale,
                sky_follow,
                live: None,
                functions: None,
            }));
        }
    }
}

/// H4's sky objects are created for the active BSP defaults, rather than the
/// loose tag's `active on bsps` bits (H4 tag_test `0x140480A90`, `0x140E2D180`).
/// This static source table cannot choose between different skies per view.
fn single_h4_effect_sky(level: &Level, game: blam_tags::game::GameId) -> Option<u16> {
    let mut active = h4_effect_sky_defaults(level, game);
    let sky = active.next()??;
    active.all(|default| default == Some(sky)).then_some(sky)
}

fn h4_effect_sky_defaults(level: &Level, game: blam_tags::game::GameId) -> impl Iterator<Item = Option<u16>> + '_ {
    use blam_tags::game::GameId;

    level.active.iter().filter(move |_| matches!(game, GameId::Halo4 | GameId::Halo2Amp))
        .map(|bsp| level.scenario.bsps.get(usize::from(bsp)).and_then(|reference| reference.default_sky))
}

fn world_sky_attachment_scales(p: &BackendTags, sky: &TagReference) -> Option<Vec<AttachmentScales>> {
    let scenery = p.read_reference_shared(sky).ok()?;
    let object = crate::geometry::geometry_sampling::object_struct(scenery.root(), 0)?;
    let model = p.read_reference_shared(&tag_ref(&object, "model")?).ok()?;
    // `adjust_sky_object_position` (H4 tag_test 0x1408F47C0): the one authored
    // location stands for the effect only while its sky does not move.
    let flags = model.root().read_flag_names("flags")?;
    if flags.iter().any(|(_, name)| name.starts_with("If sky attaches to camera")) {
        return None;
    }
    Some(read_attachment_scales(&object))
}

/// The immediate, unscaled single-part loop authored by Zanzibar and Tower.
/// A zero-duration event bakes to one tick, at age zero on each iteration.
/// Delayed, conditional and multi-event effects need the effect clock, not a
/// permanent source in the level table.
fn persistent_sky_flare(root: TagStruct<'_>) -> Option<(TagReference, String)> {
    let only_flag = |tag: TagStruct<'_>, allowed: Option<&str>| {
        tag.read_flag_names("flags").is_some_and(|flags| flags.iter().all(|(_, name)| Some(name.as_str()) == allowed))
    };
    if !only_flag(root, Some("run events in parallel"))
        || root.read_block_index("loop start event") != 0
        || ["restart if within", "continue if within", "always play distance", "never play distance"]
            .iter().any(|field| root.read_real(field).unwrap_or(0.0) != 0.0)
        || ["scale A override", "scale B override"].iter().any(|field| root.read_string_id(field).is_some_and(|name| !name.is_empty()))
        || root.read_real("global size scale").unwrap_or(1.0) != 1.0
    {
        return None;
    }
    let events = elements(&root, "events");
    let [event] = events.as_slice() else { return None };
    let is_zero = |name| {
        let bounds = event.read_real_bounds(name);
        bounds.lower == 0.0 && bounds.upper == 0.0
    };
    if !is_zero("delay bounds") || !is_zero("duration bounds")
        || event.read_real("skip fraction").unwrap_or(0.0) != 0.0 || !only_flag(*event, None)
    {
        return None;
    }
    let parts = elements(event, "parts");
    let [part] = parts.as_slice() else { return None };
    if !only_flag(*part, None)
        || part.read_enum_option("create in").as_deref() != Some("any environment")
        || part.read_enum_option("violence mode").as_deref() != Some("either mode")
        || part.read_enum_option("camera mode").as_deref() != Some("independent of camera mode")
        || part.read_enum_option("game mode").as_deref() != Some("any")
        || crate::effects::effects::read_part_placement(*part) != ([0.0; 3], 0.0, 0.0)
    {
        return None;
    }
    let flare = tag_ref(part, "type").filter(is_flare)?;
    let index = usize::try_from(part.read_block_index("location")).ok()?;
    let locations = elements(&root, "locations");
    let location = locations.get(index)?;
    if !only_flag(*location, None) {
        return None;
    }
    let marker = location.read_string_id("marker name").filter(|name| !name.is_empty())?;
    Some((flare, marker))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;

    fn kit(game: GameId) -> Option<BackendTags> {
        let Some(root) = crate::tag_files::test_kits::kit_root(game) else {
            eprintln!("{game:?} sky flare fixture skipped (no kit)");
            return None;
        };
        Some(BackendTags::kit_folder(game, root, blam_tags::test_kits::definitions_root()))
    }

    fn kit_level(p: &BackendTags, scenario: &str) -> Level {
        crate::scenario::scenario_zone_state::level_load(p, scenario, None, &Default::default()).expect("sky flare fixture loads")
    }

    #[test]
    fn zanzibar_sun_flare_is_the_world_sky_markers_single_effect_source() {
        let Some(p) = kit(GameId::Halo2Amp) else { return };
        let mut level = kit_level(&p, r"levels\sway\ca_zanzibar\ca_zanzibar");
        let objects = crate::objects::object_placement::level_objects(&level, &Default::default(), &p);
        let sun = r"levels\sway\ca_zanzibar\fx\zanz_sunflare";
        let draw_sources = |level: &Level| halo3_flare_sources(level, &objects, &Halo3Lights::default(), 0.0, &p, SimRules::of_game(Some(GameId::Halo2Amp)));
        let result = draw_sources(&level);
        let sources: Vec<_> = result.sources.iter().filter(|s| result.tags[s.tag as usize].path == sun).collect();
        assert_eq!(sources.len(), 1, "{:?}", result.warnings);
        let flare = sources[0];
        assert_eq!(flare.owner, FlareOwner::Sky { sky: 0, attachment: 0 });
        assert_eq!(flare.scale, 1.0);
        // The render-model marker is on the identity root; it is neither
        // the atmosphere's direction nor a point relative to the camera.
        for (actual, expected) in flare.position.into_iter().zip([-2424.4585, 2721.6052, 1329.6736]) {
            assert!((actual - expected).abs() < 0.001);
        }
        for (actual, expected) in flare.forward.into_iter().zip([0.588927, -0.728477, -0.349981]) {
            assert!((actual - expected).abs() < 1e-5);
        }
        assert_eq!(single_h4_effect_sky(&level, GameId::HaloReach), None, "Reach keeps its existing sky attachment path");
        level.scenario.bsps[0].default_sky = None;
        let inactive = draw_sources(&level);
        assert!(!inactive.sources.iter().any(|s| inactive.tags[s.tag as usize].path == sun));
    }

    #[test]
    fn view_selected_sky_flares_keep_each_active_default_once() {
        use crate::scenario::scenario_constants::BspMask;

        let Some(p) = kit(GameId::Halo2Amp) else { return };
        let mut level = kit_level(&p, r"levels\sway\ca_zanzibar\ca_zanzibar");
        // Three sky rows reference the real fixture; only two are chosen
        // by active BSPs, with the first sky chosen by two BSPs.
        let sky = level.scenario.skies[0].clone();
        level.scenario.skies.extend([sky.clone(), sky]);
        let bsp = level.scenario.bsps[0].clone();
        level.scenario.bsps.extend([
            bsp.clone(),
            crate::scenario::scenario::ScenarioBsp { default_sky: Some(1), ..bsp }
        ]);
        level.active = BspMask::single(0).with(1).with(2);
        let mut table = FlareTable::default();
        let mut legacy = Halo3Flares::default();
        sky_flare_sources(&level, &mut table, &mut legacy, &p);
        assert!(legacy.sources.is_empty(), "the ungated renderer cannot choose a sky");

        let mut selected = Halo3Flares::default();
        view_selected_sky_flare_sources(&level, &mut table, &mut selected, &p);
        let owners: Vec<_> = selected.sources.iter().map(|source| source.owner).collect();
        assert_eq!(owners, [
            FlareOwner::Sky { sky: 0, attachment: 0 },
            FlareOwner::Sky { sky: 1, attachment: 0 },
        ]);
        assert_eq!(selected.sources[0].tag, selected.sources[1].tag, "two emitters share one tag");
    }

    #[test]
    fn tower_emits_each_stationary_sun_attachment_but_dropoff_does_not_freeze_lightning_on() {
        let Some(p) = kit(GameId::Halo4) else { return };
        let level = kit_level(&p, r"levels\multi\ca_tower\ca_tower");
        let mut out = Halo3Flares::default();
        let mut table = FlareTable::default();
        sky_flare_sources(&level, &mut table, &mut out, &p);
        for path in [r"levels\multi\ca_tower\fx\ca_tower_sun_01a", r"levels\multi\ca_tower\fx\ca_tower_sun_02a"] {
            let matching: Vec<_> = out.sources.iter().filter(|s| table.tags[s.tag as usize].path == path).collect();
            assert_eq!(matching.len(), 1, "{path}: {:?}", out.warnings);
            assert!(matches!(matching[0].owner, FlareOwner::Sky { sky: 0, .. }));
        }

        let delayed = p.read_tag("effect", r"levels\dlc\ca_dropoff\fx\dropoff_electlightning_02a").expect("Dropoff lightning");
        assert!(!read_effect_flare_parts(&delayed.root(), SimRules::of_game(Some(GameId::Halo4))).is_empty(), "the first event really contains flare parts");
        assert!(persistent_sky_flare(delayed.root()).is_none());
    }

    #[test]
    fn a_static_sky_flare_rejects_a_delayed_or_skippable_loop() {
        use blam_tags::TagFieldData;
        use blam_tags::math::RealBounds;

        let Some(p) = kit(GameId::Halo2Amp) else { return };
        let mut effect = p.read_tag("effect", r"levels\sway\ca_zanzibar\fx\zanz_sunflare").expect("Zanzibar flare effect");
        assert!(persistent_sky_flare(effect.root()).is_some());
        let delay = |tag: &mut blam_tags::TagFile, value| {
            tag.root_mut().field_path_mut("events[0]/delay bounds").unwrap()
                .set(TagFieldData::RealBounds(RealBounds { lower: value, upper: value })).unwrap();
        };
        delay(&mut effect, 0.1);
        assert!(persistent_sky_flare(effect.root()).is_none());
        delay(&mut effect, 0.0);
        assert!(persistent_sky_flare(effect.root()).is_some());
        effect.root_mut().field_path_mut("events[0]/skip fraction").unwrap()
            .set(TagFieldData::RealFraction(0.5)).unwrap();
        assert!(persistent_sky_flare(effect.root()).is_none());
    }

    /// A Halo 3 flare made for the MCC keeps its radius and brightness in
    /// its curves alone, and its maps on its reflections: it reads whole.
    #[test]
    fn a_flare_with_no_bounds_reads_its_curves() {
        use crate::effects::lens_flares::FlareCurve;

        let Some(p) = kit(GameId::Halo3) else { return };
        let flare = Halo3FlareTag::load(&p, r"levels\multi\s3d_sky_bridgenew\shaders\lighting\flare_projector_illum").expect("the flare reads");
        assert_eq!(flare.maps.len(), 3, "{:?}", flare.maps);
        let lens = flare.lens.expect("it draws");
        assert_eq!(lens.reflections.len(), 3);
        for reflection in &lens.reflections {
            assert!(matches!((&reflection.radius, &reflection.brightness), (FlareCurve::Function(_), FlareCurve::Function(_))), "{reflection:?}");
        }
    }

    /// ODST's engineer hangs one petal glow on nine markers, all on the
    /// sacks only its slaveform draws: nine flares, or none.
    #[test]
    fn the_engineers_petals_each_glow() {
        use crate::objects::object_placement::test_placed_object;

        let Some(p) = kit(GameId::Halo3Odst) else { return };
        let engineer = TagReference { group: Some(u32::from_be_bytes(*b"bipd")), path: r"objects\characters\engineer\engineer".into() };
        let mut warnings = Vec::new();
        let (definition, model) = halo3_object_definition(&p, &engineer, &mut warnings).expect("the engineer reads");
        let glow = definition.attachments.iter().find(|attachment| attachment.kind.path.ends_with("petal_glow")).expect("it hangs its petal glow");
        let model = model.expect("the engineer's model");
        let regions = model.regions.clone();
        let mut objects = LevelObjects { objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)], models: vec![model], ..Default::default() };
        let glows = ["slaveform", "freeform"].map(|form| {
            objects.objects[0].permutations = regions
                .iter()
                .map(|(region, permutations)| if region == "sacks" { permutations.iter().position(|name| name == form).map(|drawn| drawn as u16) } else { Some(0) })
                .collect();
            flare_attachment_places(&objects, 0, &glow.marker).len()
        });
        assert_eq!(glows, [9, 0], "{warnings:?}");
    }

    /// An effect flare at the still's moment: whole when its event has no
    /// duration; `1 − falloff(0)` when it lasts: linear gives 1, `one`
    /// (function 6, the table's row reads 255 at 0) gives 0, so that flare
    /// is not created (the control that the falloff is read).
    #[test]
    fn effect_flares_follow_the_engine() {
        assert_eq!(effect_flare_scale(0, false), 1.0);
        assert_eq!(effect_flare_scale(0, true), 1.0);
        assert_eq!(effect_flare_scale(6, true), 0.0);
        for f in 0..8u8 {
            assert_eq!(effect_flare_scale(f, false), 1.0, "no duration: no age input");
        }
    }

    /// `render_object`'s flare scale (Ares `render_objects.cpp:1805-1835`):
    /// primary × secondary, each named function's value, an inactive one 0
    /// (no flare); no names is 1. An effect starts with no primary or an
    /// active one, its flare parts taking `scale_a`/`scale_b` only where
    /// their scale flags say. Controls: the old rule (any name is off)
    /// would give 0 for the active `power` and `on`; an unnamed secondary
    /// does not zero the scale.
    #[test]
    fn attachment_scales_read_the_objects_functions_at_rest() {
        let functions = |name: &str| match name {
            "power" => (0.5, true),
            "on" => (1.0, true),
            "dim" => (0.25, true),
            "off" => (0.75, false),
            _ => (0.0, false),
        };
        let scales = |primary: &str, secondary: &str| AttachmentScales { primary: primary.into(), secondary: secondary.into() };
        assert_eq!(AttachmentScales::default().flare_scale(functions), 1.0, "no names: whole");
        assert_eq!(scales("power", "").flare_scale(functions), 0.5, "an active primary is its value");
        assert_eq!(scales("", "on").flare_scale(functions), 1.0, "an active secondary alone");
        assert_eq!(scales("power", "dim").flare_scale(functions), 0.125, "primary × secondary");
        assert_eq!(scales("off", "").flare_scale(functions), 0.0, "inactive reads 0, whatever its value");
        assert_eq!(scales("power", "off").flare_scale(functions), 0.0, "an inactive secondary zeroes it");
        assert_eq!(scales("missing", "").flare_scale(functions), 0.0, "a name the object lacks");

        assert!(AttachmentScales::default().effect_starts(functions));
        assert!(scales("power", "off").effect_starts(functions), "only the primary decides");
        assert!(!scales("off", "on").effect_starts(functions));
        assert_eq!(scales("power", "").effect_scales(functions), [0.5, 1.0]);
        assert_eq!(scales("", "dim").effect_scales(functions), [1.0, 0.25]);

        assert_eq!(effect_part_scale([false, false], [0.5, 0.25]), 1.0, "the part takes neither");
        assert_eq!(effect_part_scale([true, false], [0.5, 0.25]), 0.5);
        assert_eq!(effect_part_scale([false, true], [0.5, 0.25]), 0.25);
        assert_eq!(effect_part_scale([true, true], [0.5, 0.25]), 0.125);
        assert_eq!(scales("off", "power").scale(Some([false; 2]), functions), 0.0, "a stopped effect's flare");
        assert_eq!(scales("on", "off").scale(Some([false, true]), functions), 0.75, "an effect's scale is the value, active or not");
        assert_eq!(scales("on", "off").scale(None, functions), 0.0, "control: an attachment's own flare");
    }

    /// A flare whose attachment names a function that moves is scaled by it
    /// frame by frame; one that names only constants holds its scale.
    #[test]
    fn a_flare_follows_a_scale_that_moves() {
        let objects = crate::objects::object_functions::live::blinking_test_level();
        let live = |object: usize, primary: &str, secondary: &str, part: Option<[bool; 2]>| {
            live_attachment_flare(&objects, object, &AttachmentScales { primary: primary.into(), secondary: secondary.into() }, part, ([0.5; 3], 1.0))
        };
        assert_eq!(live(0, "steady", "", None), None);
        assert_eq!(live(0, "", "", None), None);
        assert_eq!(live(2, "blink", "", None), None, "a placed object lacks the name");
        // Its value, and scaled by the constant beside it.
        for (primary, secondary, part, shown) in [
            ("blink", "", None, 0.75),
            ("steady", "blink", None, 0.375),
            ("blink", "steady", Some([false, true]), 0.5),
            ("blink", "", Some([true, false]), 0.75),
            ("blink", "", Some([false; 2]), 1.0),
        ] {
            for object in [0, 1] {
                let flare = live(object, primary, secondary, part).expect("moves");
                assert_eq!([0.0, 0.25].map(|time| flare.at(time)), [([0.5; 3], 0.0); 2], "{primary} {secondary} {part:?}");
                assert!((flare.at(0.75).1 - shown).abs() < 1e-2, "{primary} {secondary} {part:?}: {flare:?}");
            }
        }
    }
}
