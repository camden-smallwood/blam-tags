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
//! effect's scales where the part says so. The occlusion test and the draw
//! are the renderer's. Reach and Halo 4 take their sources from here; their
//! flare reads are `effects::lens_flares_gen3` and `lens_flares_halo4`.

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::math::periodic_functions::transition_function_evaluate;

use crate::effects::lens_flares::{FlareFade, OcclusionOffset, occlusion_inner_scale};
use crate::game::game_rules::SimRules;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, compose};
use blam_tags::math::real_math::unit_or_unchanged;
use crate::objects::lights::{Halo3Lights, OBJECT_FUNCTION_TIME};
use crate::objects::object_definitions::{elements, halo3_object_definition, has_flag, tag_ref};
use crate::objects::object_placement::LevelObjects;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// The most flares a frame resolves (`lens_flares_create`'s table holds 256).
pub const MAX_FLARES: usize = 256;
/// `occlusion offset direction`: where the patch moves from the flare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareOffset {
    TowardViewer,
    MarkerForward,
    None,
}

/// What occlusion needs of a `lens_flare` tag, by field name.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo3FlareTag {
    pub path: String,
    pub tests_occlusion: bool,
    pub first_person_only: bool,
    /// `falloff function`, a transition table index.
    pub falloff: u8,
    pub occlusion_offset: f32,
    pub offset_direction: FlareOffset,
    /// The patch's share of the radius (`occlusion inner radius scale`).
    pub inner_share: f32,
    /// Reflection 0's `radius` bounds.
    pub radius: [f32; 2],
    /// Reflection 0's `radius scaled by distance`.
    pub radius_by_distance: bool,
    /// Reflection 0's `bitmapOverride`, else the flare's `bitmap`.
    pub bitmap: Option<String>,
    /// Reflection 0's `bitmap index`.
    pub bitmap_index: i16,
    /// Reflection 0's `color`.
    pub color: [f32; 3],
    /// Reflection 0's `modulation factor`.
    pub modulation: f32,
    /// Reflection 0's `tint power` (≤ 1e-4 → 4).
    pub tint_power: f32,
    /// Reflection 0's `brightness` bounds.
    pub brightness: [f32; 2],
    /// Reflection 0's `use legacy H3 flares system`.
    pub legacy: bool,
    /// The fades by distance and the cone off the flare's forward
    /// (`lens_flare_evaluate_parameters`, [`FlareFade::at`]).
    pub fade: FlareFade,
}

impl Halo3FlareTag {
    pub fn read(path: &str, root: &TagStruct<'_>) -> Self {
        let reflection = elements(root, "reflections").into_iter().next();
        let radius = reflection.as_ref().map_or([0.0; 2], |r| {
            let b = r.read_real_bounds("radius");
            [b.lower, b.upper]
        });
        let brightness = reflection.as_ref().map_or([1.0; 2], |r| {
            let b = r.read_fraction_bounds("brightness");
            [b.lower, b.upper]
        });
        let ref_path = |s: &TagStruct<'_>, name: &str| s.read_tag_ref_path(name).filter(|p| !p.is_empty());
        let bitmap = reflection.as_ref().and_then(|r| ref_path(r, "bitmapOverride")).or_else(|| ref_path(root, "bitmap"));
        Self {
            path: path.to_owned(),
            tests_occlusion: !has_flag(root, "flags", "no occlusion test"),
            first_person_only: has_flag(root, "flags", "only render in first person"),
            falloff: root.read_int_any("falloff function").and_then(|i| u8::try_from(i).ok()).unwrap_or(0),
            occlusion_offset: root.read_real("occlusion offset distance").unwrap_or(0.0),
            offset_direction: match OcclusionOffset::read(*root, OcclusionOffset::TowardViewer) {
                OcclusionOffset::TowardViewer => FlareOffset::TowardViewer,
                OcclusionOffset::MarkerForward => FlareOffset::MarkerForward,
                OcclusionOffset::None => FlareOffset::None,
            },
            inner_share: occlusion_inner_scale(*root).unwrap_or(1.0),
            radius,
            radius_by_distance: reflection.as_ref().is_some_and(|r| has_flag(r, "flags", "radius scaled by distance")),
            bitmap,
            bitmap_index: reflection.as_ref().and_then(|r| r.read_int_any("bitmap index")).and_then(|i| i16::try_from(i).ok()).unwrap_or(0),
            color: reflection.as_ref().map_or([1.0; 3], |r| {
                let c = r.read_rgb("color");
                [c.red, c.green, c.blue]
            }),
            modulation: reflection.as_ref().and_then(|r| r.read_real("modulation factor")).unwrap_or(0.0),
            tint_power: reflection.as_ref().and_then(|r| r.read_real("tint power")).filter(|p| *p > 1e-4).unwrap_or(4.0),
            brightness,
            legacy: reflection.as_ref().is_some_and(|r| has_flag(r, "flags", "use legacy H3 flares system")),
            fade: FlareFade::read(*root),
        }
    }

    /// The drawn radius at `scale`: `(upper − lower)·scale + lower`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn radius_at(&self, scale: f32) -> f32 {
        (self.radius[1] - self.radius[0]) * scale + self.radius[0]
    }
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
}

/// The level's flares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo3Flares {
    pub tags: Vec<Halo3FlareTag>,
    pub sources: Vec<FlareSource>,
    pub warnings: Vec<String>,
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
        let read = match p.read_tag("lens_flare", path) {
            Ok(tag) => {
                let flare = Halo3FlareTag::read(path, &tag.root());
                (!flare.first_person_only).then(|| {
                    self.tags.push(flare);
                    (self.tags.len() - 1) as u32
                })
            }
            Err(error) => {
                warnings.push(format!("lens_flare {path}: {error}"));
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
    /// Its location's `marker name` (empty: the effect's own origin, here the
    /// attachment's marker `[inferred]`).
    pub marker: String,
    /// The event has a duration (`event->duration != 0`), so the flare's age
    /// input runs and its scale takes `1 − falloff(age)`.
    pub lasts: bool,
    /// Its `A scales values:` / `B scales values:` take `type-specific
    /// scale` (`_effect_part_type_scale_bit`): the flare's scale is the
    /// effect's `scale_a` / times its `scale_b`.
    pub scales: [bool; 2],
    /// Its `relative offset` and `relative orientation (yaw, pitch)` on its
    /// location (`effect_get_part_to_node`).
    pub placement: ([f32; 3], f32, f32),
    /// Its effect's `use parent position but world orientation`.
    pub world_oriented: bool,
}

impl EffectFlarePart {
    /// Its place and forward in the world on object `index` of `objects`,
    /// its effect attached at `attachment_marker`, by `rules` (the game's):
    /// laid out as every effect part is in the object's space (its location a
    /// marker, or one of the effect's world vectors, `effect_new_looping`,
    /// halo3.dll 0x18014D0B8; on world axes when world-oriented,
    /// `effect_get_node_matrix` 0x180154CE0; then its own offset and turn),
    /// then put in the world through the object's placement by the shared
    /// rule ([`PartFollow::placed_by`](crate::render::render_view::PartFollow::placed_by)).
    /// None when its location finds no marker.
    pub fn world_place(&self, objects: &LevelObjects, index: usize, attachment_marker: &str, rules: &crate::game::game_rules::SimRules) -> Option<([f32; 3], [f32; 3])> {
        use crate::effects::effects::{ObjectEffect, REPLACE, WORLD_AXES, part_frame, vector_axes};
        use crate::objects::object_markers::MarkerFrame;
        use crate::render::render_view::PartFollow;
        use crate::render::render_view::PlacementTurn;
        use blam_tags::math::matrix_math::transform_point;
        use blam_tags::math::matrix_math::transform_vector;
        let effect = ObjectEffect {
            path: String::new(),
            marker: attachment_marker.to_owned(),
            scale_by: String::new(),
            secondary_by: String::new(),
            change_color: None,
            once: false,
            vectors: rules.effect_vectors,
            vectors_at_origin: rules.effect_vectors_at_origin,
            vector_up_in_world: rules.effect_vector_up_in_world,
            offset: 0.0,
        };
        let name = if self.marker.is_empty() || self.marker.eq_ignore_ascii_case(REPLACE) { attachment_marker } else { self.marker.as_str() };
        let to_world = objects.transform(index)?;
        let location = match effect.vector(name) {
            Some(direction) => MarkerFrame { axes: vector_axes(direction), ..MarkerFrame::ORIGIN },
            None => {
                let m = objects.marker_local(index, name)?;
                MarkerFrame { axes: [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]], position: [m[9], m[10], m[11]], ..MarkerFrame::ORIGIN }
            }
        };
        // The level's markers carry no node binds: a world-oriented part keeps
        // its place and the world's axes (`EffectPart::placed`'s unanchored form).
        let (location, follow) = if self.world_oriented {
            (MarkerFrame { axes: WORLD_AXES, ..location }, PartFollow::World { anchor: None })
        } else {
            (location, effect.location_follow(name))
        };
        let (offset, yaw, pitch) = self.placement;
        let part = part_frame(&location, offset, yaw, pitch);
        let (position, forward) = match follow.placed_by(&PlacementTurn::of(&to_world)) {
            Some(placed) => (placed.point(part.position), placed.direction(part.axes[0])),
            None => (part.position, part.axes[0]),
        };
        Some((transform_point(&to_world, position), unit_or_unchanged(transform_vector(&to_world, forward))))
    }
}

/// The lens flare parts `effect_generate_lens_flares` (Ares
/// `effects.cpp:5882`, `0x180302A20`) creates at the effect's start: a
/// looping effect's first event `[inferred: the event playing at the still's
/// moment, time 0]`, each part whose `type` is a `lens_flare` and whose
/// `location` is valid, but not one `only in first person` (the camera
/// mode `effect_location_get_next_instance` filters by).
pub fn read_effect_flare_parts(root: &TagStruct<'_>) -> Vec<EffectFlarePart> {
    let locations: Vec<String> = elements(root, "locations").iter().map(|l| l.read_string_id("marker name").unwrap_or_default()).collect();
    let world_oriented = crate::effects::effects::ObjectEffect::world_oriented(*root);
    let Some(event) = elements(root, "events").into_iter().next() else { return Vec::new() };
    let lasts = event.read_real_bounds("duration bounds").upper != 0.0;
    elements(&event, "parts")
        .iter()
        .filter_map(|part| {
            let flare = tag_ref(part, "type").filter(is_flare)?;
            if part.read_enum_option("camera mode").is_some_and(|m| m.starts_with("only in first person")) {
                return None;
            }
            let location = usize::try_from(part.read_int_any("location")?).ok()?;
            let marker = locations.get(location)?.clone();
            let scales = ["A scales values:", "B scales values:"].map(|field| has_flag(part, field, "type-specific scale"));
            let placement = crate::effects::effects::read_part_placement(*part);
            Some(EffectFlarePart { flare, marker, lasts, scales, placement, world_oriented })
        })
        .collect()
}

fn effect_flare_parts(p: &BackendTags, effect: &TagReference, warnings: &mut Vec<String>) -> Vec<EffectFlarePart> {
    match p.read_tag("effect", &effect.path) {
        Ok(file) => read_effect_flare_parts(&file.root()),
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
/// (`effect_generate_lens_flares`, Ares `effects.cpp:5916`): 1, `scale_a`
/// where the part's A scales take it, times `scale_b` where its B scales do.
pub fn effect_part_scale(part: &EffectFlarePart, effect: [f32; 2]) -> f32 {
    let mut scale = 1.0;
    if part.scales[0] {
        scale = effect[0];
    }
    if part.scales[1] {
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
/// module doc).
pub fn halo3_flare_sources(level: &Level, objects: &LevelObjects, lights: &Halo3Lights, time: f32, p: &BackendTags, sim: &SimRules) -> Halo3Flares {
    // Only Halo 3 and ODST objects' functions are followed here; Reach's
    // and Halo 4's (which share this walk) keep the old rule: a named scale
    // is off, and an effect's flares take no scale.
    let rest = matches!(p.game(), blam_tags::game::GameId::Halo3 | blam_tags::game::GameId::Halo3Odst);
    let at_rest = |object: usize, name: &str| if rest { objects.function_at_rest(object, name, OBJECT_FUNCTION_TIME) } else { (0.0, false) };
    flare_sources_with(level, objects, lights, time, p, sim, rest, &at_rest)
}

/// [`halo3_flare_sources`] with `value(object, name)` as
/// `object_get_function_value` (the value and whether it is active), and
/// `scaled` whether a started effect's flares take its scales; `sim` the
/// game's simulation rules.
#[allow(clippy::too_many_arguments)]
pub fn flare_sources_with(
    level: &Level,
    objects: &LevelObjects,
    lights: &Halo3Lights,
    time: f32,
    p: &BackendTags,
    sim: &SimRules,
    scaled: bool,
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
            // `render_object` (Ares `render_objects.cpp:1805-1835`): the
            // flare's scale is its primary × secondary scale function at
            // rest (an inactive one 0), created only above 0; an effect starts
            // when its primary scale is empty or active (`attachments_update`).
            // An attachment whose names did not read keeps the primary scale
            // B-7 read, so it is never taken for unscaled.
            let scales_of = named
                .get(attachment_index)
                .cloned()
                .unwrap_or_else(|| AttachmentScales { primary: attachment.primary_scale.clone(), secondary: String::new() });
            if is_flare(&attachment.kind) {
                let scale = scales_of.flare_scale(at_rest);
                if scale <= 0.0 {
                    continue;
                }
                let Some(at) = objects.marker_frame(object_index, &attachment.marker) else { continue };
                let Some(tag) = table.get(p, &attachment.kind.path, &mut out.warnings) else { continue };
                out.sources.push(FlareSource {
                    owner: FlareOwner::Object { object: object_index as u32, attachment: attachment_index as u32 },
                    tag,
                    position: [at[9], at[10], at[11]],
                    forward: unit_or_unchanged([at[0], at[1], at[2]]),
                    tint: attachment.change_color.and_then(|c| object.change_colors.get(c).copied()).unwrap_or([1.0; 3]),
                    scale,
                });
            } else if attachment.kind.group == Some(u32::from_be_bytes(*b"effe")) && scales_of.effect_starts(at_rest) {
                let effect_scales = if scaled { scales_of.effect_scales(at_rest) } else { [1.0; 2] };
                let parts = effects.entry(attachment.kind.path.to_ascii_lowercase()).or_insert_with(|| effect_flare_parts(p, &attachment.kind, &mut out.warnings)).clone();
                for (part_index, part) in parts.iter().enumerate() {
                    let Some((position, forward)) = part.world_place(objects, object_index, &attachment.marker, sim) else { continue };
                    let Some(tag) = table.get(p, &part.flare.path, &mut out.warnings) else { continue };
                    let falloff = table.tags[tag as usize].falloff;
                    let scale = effect_part_scale(part, effect_scales) * effect_flare_scale(falloff, part.lasts);
                    if scale <= 0.0 {
                        continue;
                    }
                    out.sources.push(FlareSource {
                        owner: FlareOwner::Effect { object: object_index as u32, attachment: attachment_index as u32, part: part_index as u32 },
                        tag,
                        position,
                        forward,
                        tint: [1.0; 3],
                        scale,
                    });
                }
            }
        }
    }
    sky_flare_sources(level, &mut table, &mut out, p);
    out.tags = table.tags;
    out
}

/// The skies' `lens_flare` attachments at their markers, a sky object at
/// the origin with scale 1 (`create_sky_object`). A sky need not have one:
/// riverworld's sun is its sky model's own geometry (`sundisk`, `sun_ring`,
/// `sun_lines`, `sun_halves`), and of the kit's Halo 3 skies only
/// `s3d_powerhouse`'s `sky_settlement` hangs a flare (`sun_flare`).
pub fn sky_flare_sources(level: &Level, table: &mut FlareTable, out: &mut Halo3Flares, p: &BackendTags) {
    for (sky_index, sky) in level.scenario.skies.iter().enumerate() {
        let Some(r) = &sky.sky else { continue };
        let Some((definition, model)) = halo3_object_definition(p, r, &mut out.warnings) else { continue };
        // The variant an unnamed sky object takes (`model_find_variant_by_name`:
        // the default, else the first): its regions decide which markers exist.
        let variant = definition.variant_index("").and_then(|i| definition.variants.get(i));
        let regions = model.as_ref().map(|m| m.region_permutations(variant)).unwrap_or_default();
        for (attachment_index, attachment) in definition.attachments.iter().enumerate() {
            if !is_flare(&attachment.kind) {
                continue;
            }
            let at = match &model {
                Some(m) => m.marker(&attachment.marker, &regions),
                None => attachment.marker.is_empty().then_some(IDENTITY_TRANSFORM),
            };
            let Some(at) = at.map(|local| compose(&IDENTITY_TRANSFORM, &local)) else { continue };
            let Some(tag) = table.get(p, &attachment.kind.path, &mut out.warnings) else { continue };
            out.sources.push(FlareSource {
                owner: FlareOwner::Sky { sky: sky_index as u32, attachment: attachment_index as u32 },
                tag,
                position: [at[9], at[10], at[11]],
                forward: unit_or_unchanged([at[0], at[1], at[2]]),
                tint: [1.0; 3],
                scale: 1.0,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let part = |scales: [bool; 2]| EffectFlarePart {
            flare: TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: "f".into() },
            marker: String::new(),
            lasts: false,
            scales,
            placement: ([0.0; 3], 0.0, 0.0),
            world_oriented: false,
        };
        assert_eq!(effect_part_scale(&part([false, false]), [0.5, 0.25]), 1.0, "the part takes neither");
        assert_eq!(effect_part_scale(&part([true, false]), [0.5, 0.25]), 0.5);
        assert_eq!(effect_part_scale(&part([false, true]), [0.5, 0.25]), 0.25);
        assert_eq!(effect_part_scale(&part([true, true]), [0.5, 0.25]), 0.125);
    }
}
