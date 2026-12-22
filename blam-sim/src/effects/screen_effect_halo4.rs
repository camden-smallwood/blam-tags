//! Halo 4's area screen effects in a level (H4-FX-3, fx-audit-h4 §J), beside
//! Halo 3's [`screen_effect`](crate::effects::screen_effect).
//!
//! # What MCC does (`halo4_tag_test`, "M")
//!
//! - **Creation.** `event_generate_part` (M 0x14037A7B0, case `sefc`) makes
//!   an `s_screen_effect_datum` (`screen_effect_new`, M 0x1403BDA10) at the
//!   part's place, on the effect's object where it has one (types 1 and 2)
//!   and on none at a `structure_meta` flag (type 0). It makes none while the
//!   event datum is running already (its flag bit 2) unless the part says
//!   `create even when event loops back to self` (part flag 8).
//! - **Definitions.** The element postprocess (M 0x1403BC540) holds
//!   `maximum distance` ≥ 1e-4 and `delay`, `lifetime` ≥ 0, and sets the
//!   hidden flag `render thread` when any camera setting is on
//!   ([`renders`]); the block's (M 0x1403BC7B0) gives `play sequentially`
//!   effects each the last one's end as its delay.
//! - **Sample.** `screen_effect_sample` (M 0x1403BDC50, from
//!   `c_player_view::render` M 0x1408B63C0) starts from nothing, accumulates
//!   the scenario's `global screen effect` (scenario +1832; M 0x1403BD6B0:
//!   every `render thread` definition at strength 1, no falloff, no flag
//!   test), then every live datum: each `render thread` definition that
//!   `is_visible` (M 0x1403BD4B0) at the datum's age, at the strength
//!   `evaluate_falloff` (M 0x1403BD2D0) gives from the datum's distance and
//!   angle to the camera, accumulated (M 0x1403BCC70) when above 0. A
//!   `draw precisely one` definition (flag 7) is taken once per frame.
//!   A valid color-grading lookup replaces the current one only at a
//!   strictly greater clamped strength, so ties keep the earlier definition.
//! - **Use.** `setup_camera_fx_parameters(boost − deboost)`
//!   (M 0x1408BA170) hands the stops to `c_camera_fx_values::update`
//!   (M 0x140875C40), which stores them as its +516: the render exposure is
//!   `2^(S + boost)` and the self-illumination's stops are taken at
//!   `S + boost` too (`get_illum_render_scale` M 0x1408B61E0, the +0x258
//!   update writes), so the boost acts as stops added to the view's
//!   ([`h4_view_exposure`]).
//!
//! # Here
//!
//! The started effects are `attached_lights::effect_hosts`' (objects'
//! attachments, and the flags' effects on their stand-in object). Each
//! `sefc` part makes one [`H4PlacedScreen`] per location, its age the time
//! since its event last began (or first began, where it is made only once).
//! [`H4LevelScreen::sample_with_grading`] samples from a view. The level
//! renderer adds the exposure stops to camera FX and uses the hue/saturation
//! color matrix, contrast, and selected lookup in the final composite.
//!
//! Not drawn `[named]`: blur, screen shaders, motion suck,
//! and the update thread's `fov`, `hud fade` and `screen shake`
//! (M 0x1403BE440); the weather's two rain screen effects and the director's
//! ten. `[inferred]`: one datum per part per location, aged from the event's
//! latest start (a looping event makes a datum every pass; with `lifetime`
//! 0 the older ones live on, and differ only where the time falloff reads
//! the raw age); the `draw precisely
//! one` key is the effect and definition (MCC adds the definition index to
//! the tag index); the motion suck's direction stays in the world (MCC turns
//! it into the view).

use std::sync::Arc;

use blam_tags::{TagFunction, TagStruct};

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::has_flag_labelled;
use crate::math::function_definitions::tag_function_at;
use crate::effects::effects::EffectTimes;
use crate::effects::effects::ONE_TICK;
use crate::effects::screen_effect::FALLOFF_RANGE;
use crate::effects::screen_effect::Gen3ScreenSettings;
use crate::effects::screen_effect::read_h4_screen_settings;
use crate::objects::object_functions::{FunctionValues, object_value};
use crate::objects::object_functions::live::{EffectRuns, NamedFunctions};
use crate::tag_files::tag_loader::TagLoader;
use crate::render::render_view::View;
use crate::render::render_view::view_frame_of;
use crate::render::camera_fx_settings::CameraFxValues;
use crate::visibility::hidden_objects::HiddenObjects;

/// `k_real_epsilon` in `evaluate_falloff` (M 0x1403BD2D0's `0.000099999997`).
const REAL_EPSILON: f32 = 1.0e-4;

/// How many `draw precisely one` keys one sample keeps (M 0x1403BDC50's 8).
const MOST_PRECISELY_ONE: usize = 8;

/// `flags`' options by their labels (the definition's names, with the
/// older names in braces).
const DEBUG_DISABLE: [&str; 1] = ["debug disable"];
const OUTSIDE_RADIUS: [&str; 1] = ["allow effect outside radius"];
const UNATTACHED: [&str; 1] = ["unattached"];
const FIRST_PERSON: [&str; 2] = ["first person", "first person only"];
const THIRD_PERSON: [&str; 2] = ["third person", "third person only"];
const NO_CAMERA_FALLOFFS: [&str; 2] = ["disable camera falloffs", "cinematic"];
const ONLY_ATTACHED_OBJECT: [&str; 1] = ["only affects attached object"];
const PRECISELY_ONE: [&str; 2] = ["draw precisely one (ask Bill before you check this)", "draw precisely one"];
const INSTANT: [&str; 1] = ["instant duration"];
const GRADING_FIELD: &str = "color grading look-up-texture";

/// A definition's `object falloff`.
#[derive(Debug, Clone)]
struct H4ObjectFalloff {
    /// `Input Variable`, empty for none (the time input).
    input: String,
    /// `Range Variable`, empty for the default range.
    range: String,
    mapping: TagFunction,
}

#[derive(Debug, Clone, Copy, Default)]
struct H4ObjectFalloffValues {
    input: Option<f32>,
    range: Option<f32>,
}

/// One `s_single_screen_effect_definition` that renders (module doc).
#[derive(Debug, Clone)]
struct H4ScreenDefinition {
    settings: Gen3ScreenSettings,
    grading: Option<String>,
    radius: f32,
    delay: f32,
    lifetime: f32,
    /// `instant duration`: its lifetime is one tick.
    instant: bool,
    debug_disable: bool,
    outside_radius: bool,
    no_camera_falloffs: bool,
    unattached: bool,
    first_person: bool,
    third_person: bool,
    only_attached_object: bool,
    precisely_one: bool,
    distance_falloff: Option<TagFunction>,
    time_falloff: Option<TagFunction>,
    angle_falloff: Option<TagFunction>,
    object_falloff: Option<H4ObjectFalloff>,
}

/// The element postprocess's `render thread` test (M 0x1403BC540): any
/// camera setting the render thread's sample reads is on.
fn renders(element: TagStruct<'_>) -> bool {
    let real = |name: &str| element.read_real(name).unwrap_or(0.0);
    let reference = |name: &str| element.read_tag_ref_path(name).is_some_and(|path| !path.is_empty());
    let above = [
        "horizontal blur",
        "vertical blur",
        "vision mode",
        "contrast enhance",
        "desaturation",
        "exposure boost",
        "exposure deboost",
        "gamma enhance",
        "gamma reduce",
        "hue left",
        "hue right",
        "bright noise",
        "dark noise",
        "saturation",
        "tron",
        "color replace strength",
        "hud fade",
    ];
    let filter = element.read_rgb("color filter");
    let floor = element.read_rgb("color floor");
    above.iter().any(|name| real(name) > 0.0)
        || real("motion suck") != 0.0
        || real("bloom buffer motion suck") != 0.0
        || [filter.red, filter.green, filter.blue].iter().any(|c| *c < 1.0)
        || [floor.red, floor.green, floor.blue].iter().any(|c| *c > 0.0)
        || reference(GRADING_FIELD)
        || reference("shader effect")
}

fn authored_grading_path(reference: Option<(u32, String)>) -> Option<String> {
    let (group, path) = reference?;
    (group == u32::from_be_bytes(*b"bitm") && !path.trim().is_empty()).then_some(path)
}

impl H4ScreenDefinition {
    fn read(element: TagStruct<'_>, delay: f32, reader: &TagLoader) -> Self {
        let flagged = |labels: &[&str]| has_flag_labelled(element, "flags", labels);
        let real = |name: &str| element.read_real(name).unwrap_or(0.0);
        let falloff = |name: &str| element.descend(name).and_then(|holder| tag_function_at(&holder, "Mapping"));
        let object_falloff = element.descend("object falloff").and_then(|holder| {
            Some(H4ObjectFalloff {
                input: holder.read_string_id("Input Variable").unwrap_or_default(),
                range: holder.read_string_id("Range Variable").unwrap_or_default(),
                mapping: tag_function_at(&holder, "Mapping")?,
            })
        });
        Self {
            settings: read_h4_screen_settings(element),
            grading: authored_grading_path(element.read_tag_ref_with_group(GRADING_FIELD))
                .filter(|path| reader.load(path, "bitmap", *b"bitm").is_ok()),
            // The element postprocess's floors.
            radius: real("maximum distance").max(REAL_EPSILON),
            delay: delay.max(0.0),
            lifetime: real("lifetime").max(0.0),
            instant: flagged(&INSTANT),
            debug_disable: flagged(&DEBUG_DISABLE),
            outside_radius: flagged(&OUTSIDE_RADIUS),
            no_camera_falloffs: flagged(&NO_CAMERA_FALLOFFS),
            unattached: flagged(&UNATTACHED),
            first_person: flagged(&FIRST_PERSON),
            third_person: flagged(&THIRD_PERSON),
            only_attached_object: flagged(&ONLY_ATTACHED_OBJECT),
            precisely_one: flagged(&PRECISELY_ONE),
            distance_falloff: falloff("distance falloff"),
            time_falloff: falloff("time falloff"),
            angle_falloff: falloff("angle falloff"),
            object_falloff,
        }
    }

    /// `settings` at full strength within 3 units, for as long as its event
    /// runs.
    #[cfg(any(test, feature = "test-support"))]
    fn of(settings: Gen3ScreenSettings) -> Self {
        Self {
            settings,
            grading: None,
            radius: 3.0,
            delay: 0.0,
            lifetime: 0.0,
            instant: false,
            debug_disable: false,
            outside_radius: false,
            no_camera_falloffs: false,
            unattached: false,
            first_person: false,
            third_person: false,
            only_attached_object: false,
            precisely_one: false,
            distance_falloff: None,
            time_falloff: None,
            angle_falloff: None,
            object_falloff: None,
        }
    }

    /// `accumulate_settings` (M 0x1403BCC70): an invalid lookup cannot win,
    /// and a valid one wins only at strictly greater strength.
    fn accumulate<'a>(
        &'a self,
        settings: &mut Gen3ScreenSettings,
        grading: &mut Option<(&'a str, f32)>,
        strength: f32,
        toward: [f32; 3],
    ) {
        settings.accumulate(&self.settings, strength, toward);
        let strength = strength.clamp(0.0, 1.0);
        if let Some(path) = self.grading.as_deref()
            && strength > grading.map_or(0.0, |(_, strength)| strength)
        {
            *grading = Some((path, strength));
        }
    }

    /// The lifetime `is_visible` and `evaluate_falloff` take: a tick for
    /// `instant duration`.
    fn life(&self) -> f32 {
        if self.instant { ONE_TICK } else { self.lifetime }
    }

    /// `is_visible` (M 0x1403BD4B0) at `age`, for a viewer who is nobody's
    /// unit: on no object (a flag's) an effect naming a person shows only
    /// if it is `unattached`; on an object that is not the viewer's, `only
    /// affects attached object` shows only `unattached`, else `third
    /// person` shows (`sub_1408A8FA0`: the object is not the viewer's).
    fn visible(&self, age: f32, on_object: bool) -> bool {
        if self.debug_disable {
            return false;
        }
        let life = self.life();
        if life > 0.0 && (age <= self.delay || self.delay + life < age) {
            return false;
        }
        if !(self.first_person || self.third_person || self.unattached) {
            return true;
        }
        if !on_object || self.only_attached_object {
            return self.unattached;
        }
        self.third_person
    }

    /// What its object falloff names, by its object's `values`.
    fn object_values(&self, values: &FunctionValues) -> H4ObjectFalloffValues {
        let Some(falloff) = &self.object_falloff else { return H4ObjectFalloffValues::default() };
        let named = |name: &str| (!name.is_empty()).then(|| object_value(Some(values), name));
        H4ObjectFalloffValues { input: named(&falloff.input), range: named(&falloff.range) }
    }

    /// `evaluate_falloff` (M 0x1403BD2D0): the range is 0.5 unless the
    /// object mapping names a range variable. No object means no object factor.
    fn strength(&self, distance: f32, angle: f32, age: f32, object: Option<H4ObjectFalloffValues>) -> f32 {
        if !self.outside_radius && !self.no_camera_falloffs && distance > self.radius {
            return 0.0;
        }
        let at = |function: &Option<TagFunction>, input: f32| function.as_ref().map_or(1.0, |function| function.evaluate(input, FALLOFF_RANGE));
        let mut strength = if self.no_camera_falloffs { 1.0 } else { at(&self.distance_falloff, (distance / self.radius).clamp(0.0, 1.0)) };
        let life = self.life();
        let time_input = if life > REAL_EPSILON { ((age - self.delay) / life).clamp(0.0, 1.0) } else { age };
        strength *= at(&self.time_falloff, time_input);
        if !self.no_camera_falloffs {
            strength *= at(&self.angle_falloff, (angle / std::f32::consts::PI).clamp(0.0, 1.0));
        }
        if let (Some(falloff), Some(object)) = (&self.object_falloff, object) {
            let input = object.input.unwrap_or(time_input).clamp(0.0, 1.0);
            strength *= falloff.mapping.evaluate(input, object.range.unwrap_or(FALLOFF_RANGE));
        }
        strength
    }
}

/// An `area_screen_effect`'s rendering definitions.
#[derive(Debug)]
pub struct H4AreaScreenEffect {
    path: String,
    definitions: Vec<H4ScreenDefinition>,
}

impl H4AreaScreenEffect {
    /// The tag at `path`, None where it does not load or no definition renders.
    pub fn read(reader: &TagLoader, path: &str) -> Option<Arc<Self>> {
        let tag = reader.load(path, "area_screen_effect", *b"sefc").ok()?;
        let root = tag.root();
        let in_turn = has_flag(root, "global flags", "play sequentially - ignore delay settings");
        let mut start = 0.0;
        let mut definitions = Vec::new();
        for element in elements(root, "screen effects") {
            let lifetime = element.read_real("lifetime").unwrap_or(0.0).max(0.0);
            let delay = if in_turn { start } else { element.read_real("delay").unwrap_or(0.0) };
            start += lifetime;
            if renders(element) {
                definitions.push(H4ScreenDefinition::read(element, delay, reader));
            }
        }
        (!definitions.is_empty()).then(|| Arc::new(Self { path: path.to_owned(), definitions }))
    }

    /// Every rendering definition at full strength: the scenario's global
    /// screen effect (M 0x1403BD6B0).
    fn as_global(&self) -> (Gen3ScreenSettings, Option<String>) {
        let mut settings = Gen3ScreenSettings::default();
        let mut grading = None;
        for definition in &self.definitions {
            definition.accumulate(&mut settings, &mut grading, 1.0, [0.0; 3]);
        }
        (settings, grading.map(|(path, _)| path.to_owned()))
    }

    /// How many of its definitions render.
    pub fn definition_count(&self) -> usize {
        self.definitions.len()
    }

    /// The most any definition reaches.
    pub fn reach(&self) -> f32 {
        self.definitions.iter().map(|definition| definition.radius).fold(0.0, f32::max)
    }
}

/// When a placed datum was made.
#[derive(Debug, Clone)]
struct H4ScreenClock {
    times: Arc<EffectTimes>,
    event: usize,
    /// Made only on the event's first pass (module doc).
    first_only: bool,
}

impl H4ScreenClock {
    /// The datum's age at `time`, None before it is made.
    fn age(&self, time: f32) -> Option<f32> {
        if self.first_only {
            let begins = self.times.first_begins(self.event)?;
            return (time >= begins).then_some(time - begins);
        }
        self.times.since_begun(self.event, time)
    }
}

/// One screen effect datum of a level (module doc).
#[derive(Debug, Clone)]
pub struct H4PlacedScreen {
    pub position: [f32; 3],
    effect: Arc<H4AreaScreenEffect>,
    clock: H4ScreenClock,
    /// When the effect that makes it runs.
    runs: EffectRuns,
    /// On an object: the functions its definitions' object falloffs name.
    object: Option<NamedFunctions>,
    /// The object, by its index in the level's list.
    owner: Option<u32>,
}

impl H4PlacedScreen {
    pub fn path(&self) -> &str {
        &self.effect.path
    }

    pub fn reach(&self) -> f32 {
        self.effect.reach()
    }

    /// The effect the datum is of.
    pub fn effect(&self) -> &Arc<H4AreaScreenEffect> {
        &self.effect
    }

    /// A datum of `effect` at `position` (in the world) on no object, made
    /// once at time 0 and running on (tests).
    pub fn at_rest(effect: Arc<H4AreaScreenEffect>, position: [f32; 3]) -> Self {
        let clock = H4ScreenClock { times: Arc::new(EffectTimes::lasting()), event: 0, first_only: false };
        Self { position, effect, clock, runs: EffectRuns::default(), object: None, owner: None }
    }
}

/// A Halo 4 level's screen effects (module doc).
pub struct H4LevelScreen {
    global: Option<Gen3ScreenSettings>,
    global_grading: Option<String>,
    placed: Vec<H4PlacedScreen>,
    time: f32,
    /// The level's hidden objects, whose effects are left out.
    hidden: HiddenObjects,
}

impl H4LevelScreen {
    /// None when nothing is placed and there is no global effect.
    pub fn new(placed: Vec<H4PlacedScreen>, global: Option<Gen3ScreenSettings>, time: f32) -> Option<Self> {
        (!placed.is_empty() || global.is_some()).then_some(Self { global, global_grading: None, placed, time, hidden: HiddenObjects::default() })
    }

    /// Each of `effects` running at the world's origin on an object (its
    /// index in the level's list), those of the objects `hidden` holds left
    /// out.
    #[cfg(any(test, feature = "test-support"))]
    pub fn on_objects(effects: &[(u32, Gen3ScreenSettings)], hidden: &HiddenObjects) -> Self {
        let placed = effects.iter().map(|&(object, settings)| {
            let effect = H4AreaScreenEffect { path: String::new(), definitions: vec![H4ScreenDefinition::of(settings)] };
            H4PlacedScreen { owner: Some(object), ..H4PlacedScreen::at_rest(Arc::new(effect), [0.0; 3]) }
        });
        Self { global: None, global_grading: None, placed: placed.collect(), time: 1.0, hidden: hidden.clone() }
    }

    pub fn len(&self) -> usize {
        self.placed.len()
    }

    /// Whether it holds none ([`Self::len`] is zero).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn placed(&self) -> &[H4PlacedScreen] {
        &self.placed
    }

    /// The lookup paths to load for the level: the winning global lookup, if
    /// any, and the placed definitions' lookups before view and time filtering.
    pub fn grading_paths(&self) -> impl Iterator<Item = &str> {
        self.global_grading.as_deref().into_iter().chain(
            self.placed.iter().flat_map(|placed| {
                placed.effect.definitions.iter().filter_map(|definition| definition.grading.as_deref())
            }),
        )
    }

    /// `screen_effect_sample` without the selected color-grading lookup.
    pub fn sample(&self, view: &View) -> Gen3ScreenSettings {
        self.sample_with_grading(view).0
    }

    /// `screen_effect_sample` with the winning lookup path and its strength.
    pub fn sample_with_grading(&self, view: &View) -> (Gen3ScreenSettings, Option<(&str, f32)>) {
        self.sample_after(view, 0.0)
    }

    /// Sample the placed effects at `elapsed` seconds after the starting
    /// instant. Age is derived from the event clock, so drawing the same
    /// moment twice does not advance a falloff or restart a timed effect.
    pub fn sample_after(&self, view: &View, elapsed: f32) -> (Gen3ScreenSettings, Option<(&str, f32)>) {
        let frame = view_frame_of(view);
        let mut settings = self.global.unwrap_or_default();
        let mut grading = self.global_grading.as_deref().map(|path| (path, 1.0));
        let mut taken: Vec<(*const H4AreaScreenEffect, usize)> = Vec::new();
        let hidden = self.hidden.current();
        for placed in self.placed.iter().filter(|placed| placed.owner.is_none_or(|owner| !hidden.contains(&owner))) {
            // One whose scale comes and goes starts again each time.
            let run = if placed.runs.gate().is_some() { placed.runs.elapsed(elapsed) } else { Some(self.time + elapsed) };
            let Some(age) = run.and_then(|run| placed.clock.age(run)) else { continue };
            let values = placed.object.as_ref().map(|functions| functions.at(elapsed));
            let toward: [f32; 3] = std::array::from_fn(|axis| placed.position[axis] - frame.eye[axis]);
            let distance = toward.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
            let along: f32 = (0..3).map(|axis| toward[axis] * frame.forward[axis]).sum();
            let angle = (along / distance.max(f32::EPSILON)).clamp(-1.0, 1.0).acos();
            for (index, definition) in placed.effect.definitions.iter().enumerate() {
                if !definition.visible(age, placed.object.is_some()) {
                    continue;
                }
                let key = (Arc::as_ptr(&placed.effect), index);
                if definition.precisely_one && taken.contains(&key) {
                    continue;
                }
                let object = values.as_deref().map(|values| definition.object_values(values));
                let strength = definition.strength(distance, angle, age, object);
                if strength > 0.0 {
                    definition.accumulate(&mut settings, &mut grading, strength, toward);
                    if definition.precisely_one && taken.len() < MOST_PRECISELY_ONE {
                        taken.push(key);
                    }
                }
            }
        }
        (settings, grading)
    }
}

/// The view's exposure stops and self-illumination scale with the screen
/// effects' `stops` (boost − deboost) added (module doc: M 0x140875C40,
/// 0x1408B61E0): `S' = S + stops`, the illum scale
/// `2^((S' − p)·s + p − S')`.
pub fn h4_view_exposure(values: &CameraFxValues, stops: f32) -> (f32, f32) {
    let total = values.stops() + stops;
    let preferred = values.self_illum_preferred;
    let illum = ((total - preferred) * values.self_illum_scale + preferred - total).exp2();
    (total, illum)
}

/// Every screen effect datum the started effects of a level make at rest
/// (module doc), with the scenario's global effect.
pub fn h4_level_screen(
    objects: &crate::objects::object_placement::LevelObjects,
    flags: &[&crate::scenario::scenario_level_assembly_halo4::Halo4AttachedAtFlag],
    reader: &TagLoader,
    definitions: &std::path::Path,
    scenario: &str,
    time: f32,
) -> Option<H4LevelScreen> {
    use crate::effects::effects::part_frame;
    use crate::effects::effects::read_part_placement;
    use crate::objects::object_lights_reach::world_frame;
    use blam_tags::math::matrix_math::transform_point;
    let group = u32::from_be_bytes(*b"sefc");
    let mut placed = Vec::new();
    let mut read: Vec<(String, Option<Arc<H4AreaScreenEffect>>)> = Vec::new();
    crate::objects::object_lights_halo4::effect_hosts(objects, flags, reader, definitions, &mut |host| {
        crate::effects::effects::for_each_attached_part(reader, host.tag, |part| {
            if part.group != group || part.effect.once {
                return;
            }
            let Some(runs) = host.runs(&part.effect.scale_by) else { return };
            let effect = match read.iter().find(|(path, _)| *path == part.path) {
                Some((_, effect)) => effect.clone(),
                None => {
                    let effect = H4AreaScreenEffect::read(reader, &part.path);
                    read.push((part.path.clone(), effect.clone()));
                    effect
                }
            };
            let Some(effect) = effect else { return };
            let every_pass = has_flag(part.part, "flags", "create even when event loops back to self");
            let clock = H4ScreenClock { times: Arc::clone(&part.times), event: part.event, first_only: !every_pass && part.times.loops_back_to_itself(part.event) };
            // On an object, its definitions' object falloff variables.
            let falloffs = effect.definitions.iter().filter_map(|definition| definition.object_falloff.as_ref());
            let object = host.object.is_some().then(|| host.functions(falloffs.flat_map(|falloff| [&falloff.input, &falloff.range])));
            let (offset, yaw, pitch) = read_part_placement(part.part);
            for marker in part.effect.locations(host.markers, &part.marker, &world_frame) {
                let (place, node) = world_frame(&marker);
                let (place, _, _) = part.placed(place, node);
                let place = part_frame(&place, offset, yaw, pitch);
                let position = host.to_world.map_or(place.position, |to_world| transform_point(to_world, place.position));
                placed.push(H4PlacedScreen { position, effect: Arc::clone(&effect), clock: clock.clone(), runs: runs.clone(), object: object.clone(), owner: host.object });
            }
        });
    });
    let global = reader
        .load(scenario, "scenario", *b"scnr")
        .ok()
        .and_then(|tag| tag.root().read_tag_ref_path("global screen effect"))
        .filter(|path| !path.is_empty())
        .and_then(|path| H4AreaScreenEffect::read(reader, &path));
    let (global, global_grading) = match global {
        Some(effect) => {
            let (settings, grading) = effect.as_global();
            (Some(settings), grading)
        }
        None => (None, None),
    };
    let mut screen = H4LevelScreen::new(placed, global, time)?;
    screen.global_grading = global_grading;
    screen.hidden = objects.hidden.clone();
    Some(screen)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::tag_function::{BlobFunction, FunctionFlags, FunctionType};

    fn definition() -> H4ScreenDefinition {
        H4ScreenDefinition::of(Gen3ScreenSettings::default())
    }

    fn graded(reference: (u32, &str), strength: f32) -> H4ScreenDefinition {
        H4ScreenDefinition {
            grading: authored_grading_path(Some((reference.0, reference.1.to_owned()))),
            time_falloff: Some(TagFunction::Blob(BlobFunction::new_constant(strength))),
            ..definition()
        }
    }

    #[test]
    fn grading_load_paths_and_strict_falloff_order() {
        let bitmap = u32::from_be_bytes(*b"bitm");
        let effect = Arc::new(H4AreaScreenEffect {
            path: r"levels\test\placed_effect".to_owned(),
            definitions: vec![
                graded((bitmap, r"levels\test\weak"), 0.25),
                graded((bitmap, r"levels\test\first"), 0.75),
                graded((bitmap, r"levels\test\tied"), 0.75),
                graded((bitmap, r"levels\test\inactive"), 0.0),
                graded((bitmap, " "), 1.0),
                graded((u32::from_be_bytes(*b"sefc"), r"levels\test\wrong_group"), 1.0),
            ],
        });
        let placed = H4PlacedScreen::at_rest(effect, [1.0, 0.0, 0.0]);
        let mut screen = H4LevelScreen::new(vec![placed], None, 1.0).unwrap();
        let view = View::default();
        let paths: Vec<_> = screen.grading_paths().collect();
        assert_eq!(paths, [r"levels\test\weak", r"levels\test\first", r"levels\test\tied", r"levels\test\inactive"]);
        let (settings, grading) = screen.sample_with_grading(&view);
        assert_eq!(grading, Some((r"levels\test\first", 0.75)));
        assert_eq!(settings, screen.sample(&view));

        let global = H4AreaScreenEffect {
            path: r"levels\test\global_effect".to_owned(),
            definitions: vec![
                graded((bitmap, ""), 1.0),
                graded((bitmap, r"levels\test\global_first"), 0.0),
                graded((bitmap, r"levels\test\global_later"), 1.0),
            ],
        };
        let (settings, grading) = global.as_global();
        screen.global = Some(settings);
        screen.global_grading = grading;
        let full_strength = Arc::new(H4AreaScreenEffect {
            path: r"levels\test\another_effect".to_owned(),
            definitions: vec![graded((bitmap, r"levels\test\placed_full"), 1.0)],
        });
        screen.placed.push(H4PlacedScreen::at_rest(full_strength, [1.0, 0.0, 0.0]));
        assert_eq!(screen.grading_paths().next(), Some(r"levels\test\global_first"));
        assert_eq!(screen.sample_with_grading(&view).1, Some((r"levels\test\global_first", 1.0)));
    }

    #[test]
    fn a_placed_screen_effect_uses_the_frame_age_for_both_exposure_and_grading() {
        let mut timed = graded((u32::from_be_bytes(*b"bitm"), r"levels\test\timed"), 0.75);
        timed.settings.exposure_boost = 2.0;
        timed.delay = 1.0;
        timed.lifetime = 0.5;
        let effect = Arc::new(H4AreaScreenEffect { path: r"levels\test\screen".into(), definitions: vec![timed] });
        let screen = H4LevelScreen::new(vec![H4PlacedScreen::at_rest(effect, [1.0, 0.0, 0.0])], None, 0.75).unwrap();
        let view = View::default();
        let sample = |time| {
            let (settings, lookup) = screen.sample_after(&view, time);
            (settings.stops(), lookup)
        };
        let active = (1.5, Some((r"levels\test\timed", 0.75)));
        assert_eq!(sample(0.25), (0.0, None), "delay is exclusive");
        assert_eq!(sample(0.5), active);
        assert_eq!(sample(0.75), active, "end is inclusive");
        assert_eq!(sample(0.76), (0.0, None));
        assert_eq!(sample(0.5), active, "seeking back reconstructs the same effect");
    }

    /// A datum of an effect whose scale comes and goes shows while it is on,
    /// its age from when it came on, and its object falloff reads the
    /// object's function then. The control: one that always runs.
    #[test]
    fn a_placed_screen_effect_follows_its_objects_functions() {
        let objects = crate::objects::object_functions::live::blinking_test_level();
        let mut boosted = definition();
        boosted.settings.exposure_boost = 2.0;
        let mut identity = BlobFunction::new(FunctionType::Identity);
        identity.set_clamp_range(0.0, 1.0);
        boosted.object_falloff = Some(H4ObjectFalloff { input: "blink".to_owned(), range: String::new(), mapping: TagFunction::Blob(identity) });
        let still = Arc::new(H4AreaScreenEffect { path: String::new(), definitions: vec![boosted.clone()] });
        let stops = |effect: Arc<H4AreaScreenEffect>, runs: EffectRuns, object: Option<NamedFunctions>, time: f32| {
            let placed = H4PlacedScreen { runs, object, ..H4PlacedScreen::at_rest(effect, [1.0, 0.0, 0.0]) };
            H4LevelScreen::new(vec![placed], None, crate::game::game_time::STILL_TIME).expect("one").sample_after(&View::default(), time).0.stops()
        };
        let blinks = || EffectRuns::of(&objects, 0, "blink").expect("it comes on");
        let named = || Some(NamedFunctions::of(&objects, 0, ["blink"]));
        assert_eq!(stops(Arc::clone(&still), EffectRuns::default(), None, 0.25), 2.0, "the control");
        assert_eq!(stops(Arc::clone(&still), blinks(), None, 0.25), 0.0, "its scale is off");
        assert_eq!(stops(Arc::clone(&still), blinks(), None, 0.75), 2.0);
        assert!((stops(still, blinks(), named(), 0.75) - 1.5).abs() < 1e-2, "three quarters of the boost");
        // Alive for a fifth of a second after it came on, at the half.
        boosted.lifetime = 0.2;
        let brief = Arc::new(H4AreaScreenEffect { path: String::new(), definitions: vec![boosted] });
        assert_eq!([0.6, 0.9].map(|time| stops(Arc::clone(&brief), blinks(), None, time)), [2.0, 0.0]);
    }

    #[test]
    fn color_replacement_uses_unclamped_mean_and_carries_clamped_weight() {
        let mut sample = Gen3ScreenSettings::default();
        let replace = |color_replace| Gen3ScreenSettings { color_replace, color_replace_strength: 1.0, ..Gen3ScreenSettings::default() };
        sample.accumulate(&replace([1.0, 0.0, 0.0]), 0.5, [0.0; 3]);
        assert_eq!(sample.color_replace, [1.0, 0.0, 0.0]);
        let matrix = sample.color_matrix();
        assert!((matrix[0][0] - 0.5).abs() < 1e-6);
        assert!((matrix[3][0] - 0.5).abs() < 1e-6);

        sample.accumulate(&replace([0.0, 1.0, 0.0]), 1.0, [0.0; 3]);
        assert_eq!(sample.color_replace_strength, 1.0);
        assert_eq!(sample.color_replace, [1.0 / 3.0, 2.0 / 3.0, 0.0]);
        sample.accumulate(&replace([0.0, 0.0, 1.0]), 1.0, [0.0; 3]);
        assert_eq!(sample.color_replace, [1.0 / 6.0, 1.0 / 3.0, 0.5]);
    }

    /// `is_visible`'s person rule: a flag's effect naming a person shows
    /// only `unattached`; on someone else's object `third person` shows.
    /// Controls: no person flags show anywhere; `debug disable` and a
    /// lifetime's window hide.
    #[test]
    fn visibility_follows_is_visible() {
        let plain = definition();
        assert!(plain.visible(5.0, false) && plain.visible(5.0, true), "control: no person flags");
        let third = H4ScreenDefinition { third_person: true, ..definition() };
        assert!(!third.visible(5.0, false), "on no object, not unattached");
        assert!(third.visible(5.0, true), "on another's object, third person shows");
        let unattached = H4ScreenDefinition { unattached: true, ..definition() };
        assert!(unattached.visible(5.0, false));
        assert!(!unattached.visible(5.0, true), "on an object, unattached alone is not third person");
        let only = H4ScreenDefinition { third_person: true, only_attached_object: true, ..definition() };
        assert!(!only.visible(5.0, true), "only affects attached object: unattached decides");
        assert!(!H4ScreenDefinition { debug_disable: true, ..definition() }.visible(5.0, false));
        let timed = H4ScreenDefinition { delay: 1.0, lifetime: 2.0, ..definition() };
        assert!(!timed.visible(1.0, false), "strict on the delay");
        assert!(timed.visible(2.0, false));
        assert!(!timed.visible(3.5, false), "past its life");
        let instant = H4ScreenDefinition { instant: true, ..definition() };
        assert!(!instant.visible(1.0, false), "instant duration lasts a tick");
    }

    /// `evaluate_falloff`: nothing past the radius unless allowed; on no
    /// object the object falloff is not read (control: on an object its
    /// mapping, here absent, leaves 1).
    #[test]
    fn strength_stops_at_the_radius() {
        let plain = definition();
        assert_eq!(plain.strength(2.0, 0.0, 1.0, None), 1.0);
        assert_eq!(plain.strength(3.5, 0.0, 1.0, None), 0.0, "past the radius");
        let outside = H4ScreenDefinition { outside_radius: true, ..definition() };
        assert_eq!(outside.strength(3.5, 0.0, 1.0, None), 1.0);
        assert_eq!(plain.strength(2.0, 0.0, 1.0, Some(H4ObjectFalloffValues::default())), 1.0);
    }

    #[test]
    fn falloff_mappings_use_half_range_except_for_named_object_range() {
        let mut ranged = BlobFunction::new(FunctionType::Constant);
        ranged.set_flag(FunctionFlags::RANGE, true);
        ranged.set_clamp_range(0.0, 1.0);
        let ranged = TagFunction::Blob(ranged);
        assert_eq!(ranged.evaluate(0.25, 0.75), 0.75);
        let mut definition = H4ScreenDefinition {
            distance_falloff: Some(ranged.clone()),
            time_falloff: Some(ranged.clone()),
            angle_falloff: Some(ranged.clone()),
            object_falloff: Some(H4ObjectFalloff { input: String::new(), range: "object range".to_owned(), mapping: ranged }),
            ..definition()
        };
        let defaults = H4ObjectFalloffValues::default();
        assert_eq!(definition.strength(1.0, 0.0, 0.25, None), 0.125);
        assert_eq!(definition.strength(1.0, 0.0, 0.25, Some(defaults)), 0.0625);
        let named_range = H4ObjectFalloffValues { range: Some(0.75), ..defaults };
        assert_eq!(definition.strength(1.0, 0.0, 0.25, Some(named_range)), 0.09375);

        let mapping = &mut definition.object_falloff.as_mut().unwrap().mapping;
        let mut identity = BlobFunction::new(FunctionType::Identity);
        // A new graph has a zero-width scalar output range. Use a unit
        // range to distinguish normalized time from the named input.
        identity.set_clamp_range(0.0, 1.0);
        *mapping = TagFunction::Blob(identity);
        assert_eq!(mapping.evaluate(0.25, 0.75), 0.25);
        assert_eq!(definition.strength(1.0, 0.0, 0.25, Some(defaults)), 0.03125);
        let named_input = H4ObjectFalloffValues { input: Some(0.75), ..defaults };
        assert_eq!(definition.strength(1.0, 0.0, 0.25, Some(named_input)), 0.09375);
    }

    /// The screen effects' stops act as the view's own: `2^(S + b)` and the
    /// illum scale at `S + b`. Control: no screen stops leave the camera
    /// fx's values.
    #[test]
    fn screen_stops_add_to_the_view() {
        let values = CameraFxValues::default();
        let (stops, illum) = h4_view_exposure(&values, 0.0);
        assert_eq!(stops, values.stops());
        assert!((illum - values.illum_scale()).abs() < 1e-6, "control");
        let (boosted, boosted_illum) = h4_view_exposure(&values, 3.0);
        assert!((boosted - values.stops() - 3.0).abs() < 1e-6);
        let preferred = values.self_illum_preferred;
        let expected = ((values.stops() + 3.0 - preferred) * values.self_illum_scale + preferred - values.stops() - 3.0).exp2();
        assert!((boosted_illum - expected).abs() < 1e-6);
    }
}
