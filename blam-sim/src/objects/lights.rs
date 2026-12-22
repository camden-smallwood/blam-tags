//! Halo 3's lights in a level: where they come from and what they are
//! (2-h3-placed §7.1). Sources:
//! - scenario `light volumes[]` (`light_new_from_scenario`, Ares
//!   `objects/lights.cpp:1909`, G `0x18039DCF8`): every element, `not
//!   automatically` too, except `lightmap type` = `lightmaps only` without a
//!   `Lens Flare`;
//! - each active BSP's `markers[]` with a `marker light palette index`
//!   (`structure_bsp_light_place`, Ares `lights.cpp:2014`, G `0x18039D81C`);
//! - `ligh` attachments of objects, and effects' light parts.
//!
//! Which a view draws, and how, is
//! [`render_lights`](crate::render::render_lights).

use blam_tags::math::real_math::{BoundingSphere, dot, length, unit_or_unchanged as normalize};
use crate::effects::effects::PartPlace;
use crate::game::game_rules::SimRules;
use crate::math::function_definitions::NamedFunction;
use crate::objects::light_locations::LightPartition;
use crate::objects::object_definitions::{elements, has_flag, tag_ref};
use crate::objects::object_functions::live::{EffectRuns, LiveFunction};
use crate::objects::object_markers::MarkerFrame;
use crate::objects::object_placement::LevelObjects;
use crate::render::render_lights::{LightFades, ONE_TICK_HALF};
use blam_tags::math::matrix_math::{compose, euler_basis};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::TagStruct;
use blam_tags::math::RealVector3d;

/// A `light` tag (2-h3-placed §7.2), read by field name.
#[derive(Debug, Clone)]
pub struct Halo3LightTag {
    pub path: String,
    /// `allow shadows and gels`: "expensive".
    pub allow_shadows_and_gels: bool,
    pub shadow_casting: bool,
    pub first_person_only: bool,
    pub never_priority_cull: bool,
    pub frustum: bool,
    pub maximum_distance: f32,
    pub near_width: f32,
    pub height_scale: f32,
    /// Radians (loose tags hold degrees, 2-h3-placed §14).
    pub field_of_view: f32,
    pub color: Option<NamedFunction>,
    pub intensity: Option<NamedFunction>,
    pub gel: Option<String>,
    /// `distance diffusion`, the light's size.
    pub diffusion: f32,
    pub smoothness: f32,
    pub spherical: f32,
    pub destroy_after: f32,
    /// `near priority`, `far priority`, `transition distance` option indices.
    pub priority: (usize, usize, usize),
    pub lens_flare: Option<TagReference>,
}

impl Halo3LightTag {
    fn read(path: &str, root: &TagStruct<'_>) -> Self {
        let index = |name: &str| root.field(name).and_then(|f| f.enum_index()).map_or(0, |i| i.max(0) as usize);
        Self {
            path: path.to_owned(),
            allow_shadows_and_gels: has_flag(root, "flags", "allow shadows and gels"),
            shadow_casting: has_flag(root, "flags", "shadow casting"),
            first_person_only: has_flag(root, "flags", "render first person only"),
            never_priority_cull: has_flag(root, "flags", "never priority cull"),
            frustum: root.field("type").is_some_and(|f| f.enum_is("frustum")),
            maximum_distance: root.read_real("maximum distance").unwrap_or(0.0),
            near_width: root.read_real("frustum near width").unwrap_or(0.0),
            height_scale: root.read_real("frustum height scale").unwrap_or(1.0),
            field_of_view: root.read_real("frustum field of view").unwrap_or(0.0).to_radians(),
            color: NamedFunction::read(*root, "color"),
            intensity: NamedFunction::read(*root, "intensity"),
            gel: root.read_tag_ref_path("gel bitmap").filter(|g| !g.is_empty()),
            diffusion: root.read_real("distance diffusion").unwrap_or(0.0),
            smoothness: root.read_real("angular smoothness").unwrap_or(0.0),
            spherical: root.read_real("percent spherical").unwrap_or(0.0),
            destroy_after: root.read_real("destroy light after").unwrap_or(0.0),
            priority: (index("near priority"), index("far priority"), index("transition distance")),
            lens_flare: tag_ref(root, "Lens Flare"),
        }
    }

    /// `light_update_state`'s colour: colour(in, range) × intensity(in,
    /// range), `in` the seconds since creation (÷ `destroy light after` when
    /// set), range 0.5 (no object function is named for an unattached light).
    pub fn color_at(&self, seconds: f32) -> [f32; 3] {
        let input = if self.destroy_after > 0.0 { seconds / self.destroy_after } else { seconds };
        let color = self.color.as_ref().map_or([1.0; 3], |f| {
            let c = f.function.evaluate_color(input, 0.5);
            [c.red, c.green, c.blue]
        });
        let intensity = self.intensity.as_ref().map_or(1.0, |f| f.function.evaluate(input, 0.5));
        color.map(|c| c * intensity)
    }

    /// Whether it is the expensive kind that draws: flagged, and a frustum
    /// with a field of view under π − 1e-4 (a sphere draws nothing there:
    /// `setup_shadow_camera_and_projection` fails, G `0x1802A3BFC`).
    pub fn expensive(&self) -> bool {
        self.allow_shadows_and_gels && self.frustum && self.field_of_view < std::f32::consts::PI - 1e-4
    }
}

/// Where a light came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightSource {
    /// A scenario `light volumes` element.
    Scenario(u32),
    /// A BSP marker.
    Marker { bsp: BspIndex, marker: u32 },
    /// An object's attachment: the object's index in
    /// `blam_render::render::render_objects::Halo3LevelObjects::objects` and the attachment's.
    Object { object: u32, attachment: u32 },
    /// A `light` part of the effect an object's attachment starts.
    Effect { object: u32, attachment: u32 },
}

/// A light's shape as placed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightGeometry {
    pub frustum: bool,
    /// Sphere radius, or the frustum's cutoff.
    pub radius: f32,
    pub near_width: f32,
    pub height_scale: f32,
    /// Radians.
    pub field_of_view: f32,
    pub falloff: f32,
    pub cutoff: f32,
}

/// One light in the level.
#[derive(Debug, Clone)]
pub struct Halo3Light {
    pub source: LightSource,
    /// An index into [`Halo3Lights::tags`].
    pub tag: u32,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub target: [f32; 3],
    pub geometry: LightGeometry,
    pub cinematic_only: bool,
    /// The attachment's change colour, multiplied in.
    pub tint: Option<[f32; 3]>,
    /// For a light an effect's part makes, when it is on
    /// ([`EffectLightClock`]); none for one that lasts.
    pub effect: Option<EffectLightClock>,
    /// The attachment's primary scale function, where it moves: an attached
    /// light's intensity takes its value beside `tint`, an effect's runs of
    /// events follow its coming on.
    pub scale: Option<LiveFunction>,
}

/// When an effect's `light` part is on: `effect_start_event` makes it as its
/// event begins (`event_generate_parts`), and `destroy light after` (when
/// set) puts it out that long after; its functions run on its age, over
/// `destroy light after` where set (`light_update_state`). Each pass of the
/// effect's loop makes it again.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectLightClock {
    pub times: std::sync::Arc<crate::effects::effects::EffectTimes>,
    /// The event whose part it is.
    pub event: usize,
    /// Whether only the event's first pass makes the light:
    /// `event_generate_part` makes a light only while the event is not
    /// `_event_running_already` (Ares `effects.cpp:6499`), which
    /// `effect_start_event` sets after its first start unless the effect
    /// has `do not re-use parts when looping` (`effects.cpp:5544`), and
    /// `effect_set_event` clears only when the event datum moves to another
    /// event index (`effects.cpp:4084`). So a parallel effect, or an event
    /// that loops back to itself, lights once.
    pub first_only: bool,
}

impl EffectLightClock {
    /// Its age `time` seconds after its effect began, or none while no
    /// light of the part is alive. `light_new_unattached` makes it as a pass
    /// that makes parts starts ([`Self::first_only`]); one with a duration
    /// (`destroy light after`) is deleted that long after
    /// (`lights_update`, Ares `lights.cpp:762`), whether or not the event
    /// still runs; one without stays (nothing else of the effect deletes it).
    pub fn age(&self, time: f32, destroy_after: f32) -> Option<f32> {
        self.age_in_run(time, None, destroy_after)
    }

    /// [`Self::age`] in a run of the effect that `attachments_update` stopped
    /// (its scale off, Ares `objects.cpp:10640`) `stopped` seconds after it
    /// made it: what an event had made by then lives on.
    pub fn age_in_run(&self, time: f32, stopped: Option<f32>, destroy_after: f32) -> Option<f32> {
        let first = self.times.first_begins(self.event)? - ONE_TICK_HALF;
        let ran = stopped.map_or(time, |stopped| time.min(stopped));
        if ran < first {
            return None;
        }
        let since = if self.first_only || destroy_after <= 0.0 {
            time - first
        } else {
            self.times.since_begun(self.event, ran)? + (time - ran)
        };
        (destroy_after <= 0.0 || since < destroy_after).then_some(since)
    }

    /// [`Self::age`] at `time` on the level's clock, of an effect that runs
    /// from its start or while `gate` is on.
    pub fn age_under(&self, gate: Option<&LiveFunction>, time: f32, destroy_after: f32) -> Option<f32> {
        // The level's particle sets run on the same clock: the still's
        // moment plus the level's time (`debug_frame::advance_level`).
        let Some(gate) = gate else { return self.age(OBJECT_FUNCTION_TIME + time, destroy_after) };
        let run = gate.last_on(time)?;
        self.age_in_run(time - run.began, run.ended.map(|ended| ended - run.began), destroy_after)
    }
}

impl Halo3Light {
    /// Its bounding (and level-of-detail) sphere: the sphere's own, or for a
    /// frustum the sphere round its cutoff length `[inferred]` (Ares
    /// `light_update_bounding_sphere`'s frustum branch was not read).
    pub fn sphere(&self) -> BoundingSphere {
        let g = &self.geometry;
        if !g.frustum {
            return BoundingSphere { center: self.position, radius: g.radius };
        }
        let half = g.cutoff * 0.5;
        let spread = half * (g.field_of_view * 0.5).tan() + g.near_width * 0.5;
        BoundingSphere { center: std::array::from_fn(|i| self.position[i] + self.forward[i] * half), radius: (half * half + spread * spread).sqrt() }
    }
}

/// Every light of a level.
#[derive(Debug, Clone, Default)]
pub struct Halo3Lights {
    pub tags: Vec<Halo3LightTag>,
    pub lights: Vec<Halo3Light>,
    /// Scenario lights not created (`lightmaps only` without a flare).
    pub lightmap_only: usize,
    pub warnings: Vec<String>,
    /// The view's per-light fades once it animates ([`Self::tick_fades`]);
    /// a still draws every pick at full fade.
    pub fades: std::sync::Arc<std::sync::Mutex<LightFades>>,
    /// The level's hidden objects: their lights are not submitted.
    pub hidden: crate::visibility::hidden_objects::HiddenObjects,
    /// The clusters that list each light, and the lights the view's walk
    /// collected ([`Self::connect`]).
    pub partition: LightPartition,
}

/// One BSP's marker lights: its `marker light palette` and, parallel to
/// its `markers`, each marker's `marker light palette index`.
#[derive(Debug, Clone, Default)]
pub struct MarkerLightPalette {
    pub bsp: BspIndex,
    pub palette: Vec<Option<TagReference>>,
    pub index: Vec<i16>,
}

/// Each active BSP's marker-light palette, read from its sbsp. This reads
/// every active sbsp tag once more (E-B's model does not carry the two
/// blocks); a caller that cannot afford it passes none to
/// [`halo3_level_lights`].
pub fn structure_marker_light_palettes_load(level: &Level, p: &BackendTags) -> (Vec<MarkerLightPalette>, Vec<String>) {
    let mut out = Vec::new();
    let mut warnings = Vec::new();
    for bsp in &level.bsps {
        let Some(structure) = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|b| b.structure.as_ref()) else { continue };
        let tag = match p.read_reference(structure) {
            Ok(tag) => tag,
            Err(error) => {
                warnings.push(format!("{}: {error}", structure.path));
                continue;
            }
        };
        let root = tag.root();
        let palette: Vec<Option<TagReference>> = elements(&root, "marker light palette").iter().map(|e| tag_ref(e, "light tag")).collect();
        if palette.is_empty() {
            continue;
        }
        let index = elements(&root, "marker light palette index")
            .iter()
            .map(|e| e.read_int_any("palette index").and_then(|v| i16::try_from(v).ok()).unwrap_or(-1))
            .collect();
        out.push(MarkerLightPalette { bsp: bsp.index, palette, index });
    }
    (out, warnings)
}

/// The geometry the tag gives (no custom geometry): sphere radius = the
/// tag's `maximum distance`; frustum near width, height scale, field of view
/// from the tag, falloff = cutoff = `maximum distance` (Ares
/// `lights.cpp:968–1039`).
pub fn tag_geometry(tag: &Halo3LightTag) -> LightGeometry {
    LightGeometry {
        frustum: tag.frustum,
        radius: tag.maximum_distance,
        near_width: tag.near_width,
        height_scale: tag.height_scale,
        field_of_view: tag.field_of_view,
        falloff: tag.maximum_distance,
        cutoff: tag.maximum_distance,
    }
}

/// `light_new_from_scenario`'s aim: `t = normalize(target − position)`, zero
/// length → forward; a frustum with `t·forward < 0.5` → forward; the target
/// at `t × (sphere ? radius : (forward·t) × cutoff)`; a `shadow casting`
/// tag moves the position 0.001 along `t`. Returns (position, target).
pub fn aim(position: [f32; 3], forward: [f32; 3], target_point: [f32; 3], geometry: &LightGeometry, shadow_casting: bool) -> ([f32; 3], [f32; 3]) {
    let delta: [f32; 3] = std::array::from_fn(|i| target_point[i] - position[i]);
    let mut t = if length(delta) == 0.0 { forward } else { normalize(delta) };
    if geometry.frustum && dot(t, forward) < 0.5 {
        t = forward;
    }
    let distance = if geometry.frustum { dot(forward, t) * geometry.cutoff } else { geometry.radius };
    let target = std::array::from_fn(|i| position[i] + t[i] * distance);
    let position = if shadow_casting { std::array::from_fn(|i| position[i] + t[i] * 0.001) } else { position };
    (position, target)
}

#[derive(Default)]
struct TagTable {
    tags: Vec<Halo3LightTag>,
    by_path: std::collections::HashMap<String, Option<u32>>,
}

impl TagTable {
    fn get(&mut self, p: &BackendTags, r: &TagReference, warnings: &mut Vec<String>) -> Option<u32> {
        if let Some(&known) = self.by_path.get(&r.path) {
            return known;
        }
        let read = match p.read_tag("light", &r.path) {
            Ok(tag) => {
                let light = Halo3LightTag::read(&r.path, &tag.root());
                self.tags.push(light);
                Some((self.tags.len() - 1) as u32)
            }
            Err(error) => {
                warnings.push(format!("light {}: {error}", r.path));
                None
            }
        };
        self.by_path.insert(r.path.clone(), read);
        read
    }
}

/// The scenario's and the BSPs' lights, and the objects' attached ones.
pub fn halo3_level_lights(level: &Level, markers: &[MarkerLightPalette], objects: Option<&LevelObjects>, p: &BackendTags) -> Halo3Lights {
    let mut table = TagTable::default();
    let mut out = Halo3Lights { hidden: objects.map(|o| o.hidden.clone()).unwrap_or_default(), ..Halo3Lights::default() };

    // Scenario light volumes, with each element's `light data` read from the
    // scenario's block (E-A keeps only position, rotation and flags).
    let scenario = p.read_tag("scenario", &level.scenario.path).ok();
    let blocks = scenario.as_ref().map(|t| elements(&t.root(), "light volumes")).unwrap_or_default();
    if !level.scenario.light_volumes.is_empty() && blocks.len() != level.scenario.light_volumes.len() {
        out.warnings.push(format!(
            "light volumes: the model has {}, the scenario's block {}; light data from the block is not used",
            level.scenario.light_volumes.len(),
            blocks.len()
        ));
    }
    for (index, placement) in level.scenario.light_volumes.iter().enumerate() {
        let Some(definition) = &placement.definition else { continue };
        let Some(tag_index) = table.get(p, definition, &mut out.warnings) else { continue };
        let tag = &table.tags[tag_index as usize];
        let data = (blocks.len() == level.scenario.light_volumes.len()).then(|| blocks[index].descend("light data")).flatten();
        let lightmap_only = data.as_ref().and_then(|d| d.read_enum_option("lightmap type")).as_deref() == Some("lightmaps only");
        if lightmap_only && tag.lens_flare.is_none() {
            out.lightmap_only += 1;
            continue;
        }
        let custom = data.as_ref().is_some_and(|d| has_flag(d, "flags", "custom geometry"));
        let cinematic_only = data.as_ref().is_some_and(|d| has_flag(d, "flags", "cinematic_only"));
        let mut geometry = tag_geometry(tag);
        if custom && let Some(d) = &data {
            geometry.frustum = d.field("type").is_some_and(|f| f.enum_is("frustum"));
            let cutoff = d.read_real("cutoff distance").unwrap_or(0.0);
            geometry.radius = cutoff;
            geometry.near_width = d.read_real("width").unwrap_or(0.0).max(1e-4);
            geometry.height_scale = d.read_real("height scale").unwrap_or(1.0);
            // An `angle` field: stored in radians.
            geometry.field_of_view = d.read_real("field of view").unwrap_or(0.0);
            geometry.falloff = d.read_real("falloff distance").unwrap_or(0.0);
            geometry.cutoff = cutoff;
        }
        // Zero rotation points +z: forward = M.up, up = M.left.
        let [_, left, up_axis] = euler_basis(placement.rotation);
        let position = placement.position.to_array();
        let target_point = data.as_ref().map_or(position, |d| d.read_point3d("target point").to_array());
        let (position, target) = aim(position, up_axis, target_point, &geometry, tag.shadow_casting);
        out.lights.push(Halo3Light {
            source: LightSource::Scenario(index as u32),
            tag: tag_index,
            position,
            forward: up_axis,
            up: left,
            target,
            geometry,
            cinematic_only,
            tint: None,
            effect: None,
            scale: None,
        });
    }

    // Marker lights: forward and "up" are rows 0 and 1 of the marker's
    // rotation matrix, scale 1.
    for palette in markers {
        let Some(bsp) = level.bsps.iter().find(|b| b.index == palette.bsp) else { continue };
        for (marker_index, &entry) in palette.index.iter().enumerate() {
            let Some(light) = usize::try_from(entry).ok().and_then(|i| palette.palette.get(i)).and_then(Option::as_ref) else { continue };
            let Some(marker) = bsp.structure.markers.get(marker_index) else { continue };
            let Some(tag_index) = table.get(p, light, &mut out.warnings) else { continue };
            let tag = &table.tags[tag_index as usize];
            let q = marker.rotation.normalized();
            let forward = (q * RealVector3d { i: 1.0, j: 0.0, k: 0.0 }).to_array();
            let up = (q * RealVector3d { i: 0.0, j: 1.0, k: 0.0 }).to_array();
            let geometry = tag_geometry(tag);
            let position = marker.position.to_array();
            let target = std::array::from_fn(|i| position[i] + forward[i] * geometry.cutoff);
            out.lights.push(Halo3Light {
                source: LightSource::Marker { bsp: palette.bsp, marker: marker_index as u32 },
                tag: tag_index,
                position,
                forward,
                up,
                target,
                geometry,
                cinematic_only: false,
                tint: None,
                effect: None,
                scale: None,
            });
        }
    }

    if let Some(objects) = objects {
        object_lights(objects, (&mut table, p), &mut out);
    }

    out.tags = table.tags;
    out.connect(level, objects);
    out
}

/// The lights of `objects`' attachments alone, in no cluster yet
/// ([`Halo3Lights::connect`]): what a rebuilt object brings.
pub fn halo3_object_lights(objects: &LevelObjects, p: &BackendTags) -> Halo3Lights {
    let mut table = TagTable::default();
    let mut out = Halo3Lights { hidden: objects.hidden.clone(), ..Halo3Lights::default() };
    object_lights(objects, (&mut table, p), &mut out);
    out.tags = table.tags;
    out
}

/// The lights attached to `objects`, at each attachment's marker.
fn object_lights(objects: &LevelObjects, (table, p): (&mut TagTable, &BackendTags), out: &mut Halo3Lights) {
    for (object_index, object) in objects.objects.iter().enumerate() {
        let Some(definition) = objects.definition_of(object_index) else { continue };
        for (attachment_index, attachment) in definition.attachments.iter().enumerate() {
            if attachment.kind.group == Some(u32::from_be_bytes(*b"effe")) {
                effect_part_lights(objects, (object_index, attachment_index), attachment, (&mut *table, p), out);
                continue;
            }
            if attachment.kind.group != Some(u32::from_be_bytes(*b"ligh")) {
                continue;
            }
            // `light_update` (Ares `lights.cpp:2101`): a weapon lying
            // loose (no parent) gives no light at all; otherwise the
            // intensity is scaled by the attachment's primary scale
            // function's value (`object_get_function_value_simple`,
            // `lights.cpp:2170`; `LevelObjects::function_at_rest`, each
            // frame where it moves: `Halo3Lights::color`), and a light of
            // colour 0 is not active.
            if object.kind == crate::objects::object_placement::ObjectType::Weapon && object.parent.is_none() {
                continue;
            }
            let moving = objects.live.function(object_index, &attachment.primary_scale);
            let (scale, on) = if moving.is_some() { (1.0, true) } else { objects.function_at_rest(object_index, &attachment.primary_scale, OBJECT_FUNCTION_TIME) };
            if !on || scale <= 0.0 {
                continue;
            }
            let Some(at) = attached_light_frame(objects, object_index, &attachment.marker) else { continue };
            let Some(tag_index) = table.get(p, &attachment.kind, &mut out.warnings) else { continue };
            let tag = &table.tags[tag_index as usize];
            if tag.first_person_only {
                continue;
            }
            let forward = normalize([at[0], at[1], at[2]]);
            let up = normalize([at[6], at[7], at[8]]);
            let position = [at[9], at[10], at[11]];
            let geometry = tag_geometry(tag);
            out.lights.push(Halo3Light {
                source: LightSource::Object { object: object_index as u32, attachment: attachment_index as u32 },
                tag: tag_index,
                position,
                forward,
                up,
                target: std::array::from_fn(|i| position[i] + forward[i] * geometry.cutoff),
                geometry,
                cinematic_only: false,
                tint: Some(attachment.change_color.and_then(|c| object.change_colors.get(c).copied()).unwrap_or([1.0; 3]).map(|c| c * scale)),
                effect: None,
                scale: moving,
            });
        }
    }
}

/// The world frame of object `index`'s `light` attachment on `marker`
/// (`light_update`, H3 Sapien 0x1409672D0): the first marker of the name the
/// object draws, or the root node for an empty name. A name the model has no
/// marker of, `root` too, turns the light off, so there is none.
fn attached_light_frame(objects: &LevelObjects, index: usize, marker: &str) -> Option<[f32; 12]> {
    let object = objects.objects.get(index)?;
    if marker.is_empty() {
        return Some(object.transform);
    }
    let model = objects.models.get(object.model? as usize)?;
    let found = model.drawn_markers(marker, &object.permutations).next()?;
    Some(compose(&object.transform, &found.frame))
}

/// The `light` parts of the effect an object's attachment starts
/// (`attachments_update`: its primary scale unset or active, Ares
/// `objects.cpp:10586`; from each time it comes on, where it moves), one at
/// each marker of its location on the object
/// ([`PartPlace::level_frames`]), with an [`EffectLightClock`] on the
/// effect's events (the effect looping from its start,
/// `effect_new_looping`). s3d_turf's `sparks_large` flashes its
/// `hangar_light` for half a second at each burst.
fn effect_part_lights(
    objects: &LevelObjects,
    (object_index, attachment_index): (usize, usize),
    attachment: &crate::objects::object_definitions::ObjectAttachment,
    (table, p): (&mut TagTable, &BackendTags),
    out: &mut Halo3Lights,
) {
    let Some(runs) = EffectRuns::of(objects, object_index, &attachment.primary_scale) else { return };
    let effect = match p.read_tag("effect", &attachment.kind.path) {
        Ok(effect) => effect,
        Err(error) => {
            out.warnings.push(format!("effect {}: {error}", attachment.kind.path));
            return;
        }
    };
    let root = effect.root();
    // The passes roll their delays and durations from the effect's seed, as
    // the particle systems of the same attachment do (`EffectTimes::rolled`).
    let seed = crate::effects::effects::effect_seed(root, &attachment.kind.path);
    let times = std::sync::Arc::new(crate::effects::effects::EffectTimes::read(root, true).rolled(root, seed, true));
    let events = elements(&root, "events").len();
    let loop_start = usize::try_from(root.read_block_index("loop start event")).unwrap_or(0).min(events.saturating_sub(1));
    let parallel = has_flag(&root, "flags", "run events in parallel");
    let reuse = !has_flag(&root, "flags", "do not re-use parts when looping");
    let rules = SimRules::of_game(Some(p.game()));
    let locations = elements(&root, "locations");
    for (event_index, event) in elements(&root, "events").iter().enumerate() {
        for part in elements(event, "parts") {
            let Some(light) = tag_ref(&part, "type").filter(|r| r.group == Some(u32::from_be_bytes(*b"ligh"))) else { continue };
            let Some(place) = PartPlace::read(root, &locations, part, rules) else { continue };
            let frames = place.level_frames(objects, object_index, &attachment.marker, rules);
            if frames.is_empty() {
                continue;
            }
            let Some(tag_index) = table.get(p, &light, &mut out.warnings) else { continue };
            let tag = &table.tags[tag_index as usize];
            if tag.first_person_only {
                continue;
            }
            let geometry = tag_geometry(tag);
            out.lights.extend(frames.iter().map(|&MarkerFrame { position, axes: [forward, _, up], .. }| Halo3Light {
                source: LightSource::Effect { object: object_index as u32, attachment: attachment_index as u32 },
                tag: tag_index,
                position,
                forward,
                up,
                target: std::array::from_fn(|i| position[i] + forward[i] * geometry.cutoff),
                geometry,
                cinematic_only: false,
                tint: None,
                effect: Some(EffectLightClock {
                    times: std::sync::Arc::clone(&times),
                    event: event_index,
                    // A pass makes its light again only where the event
                    // datum came from another event: a sequential loop of
                    // two or more events.
                    first_only: reuse && (parallel || events - loop_start <= 1 || event_index < loop_start),
                }),
                scale: runs.gate().cloned(),
            }));
        }
    }
}

/// The game time object lights read their attachments' functions at: the
/// level's still moment ([`STILL_TIME`](crate::game::game_time::STILL_TIME)),
/// which a periodic function's value depends on.
pub const OBJECT_FUNCTION_TIME: f32 = crate::game::game_time::STILL_TIME;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_definitions::{Halo3ObjectModel, ModelMarker};
    use crate::objects::object_placement::test_placed_object;
    use blam_tags::math::matrix_math::translation;

    /// An attached light takes the first marker of its name, the object's
    /// origin for an empty name, and is off for a name the model lacks, `root`
    /// too, whatever a child object would do there.
    #[test]
    fn an_attached_light_sits_on_the_first_marker_and_needs_one() {
        let marker = |x| ModelMarker { group: "lamp".to_owned(), region: None, permutation: None, frame: translation([x, 0.0, 0.0]) };
        for missing_marker_gives_none in [false, true] {
            let objects = LevelObjects {
                objects: vec![test_placed_object(0, "", translation([100.0, 0.0, 0.0]))],
                models: vec![Halo3ObjectModel { markers: vec![marker(1.0), marker(2.0)], missing_marker_gives_none, ..Default::default() }],
                ..Default::default()
            };
            let place = |name: &str| attached_light_frame(&objects, 0, name).map(|frame| frame[9]);
            assert_eq!(place("Lamp"), Some(101.0));
            assert_eq!(place(""), Some(100.0));
            assert_eq!(place("lost"), None);
            assert_eq!(place("root"), None);
        }
    }
}
