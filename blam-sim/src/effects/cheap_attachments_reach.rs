//! What Reach level objects' started effects submit beside their particles:
//! their `shit` (shield impact) and `cmoe` (camo effect) parts (REACH-SHIELDCAMO), as `effects_submit_cheap_attachments`
//! (the 360's 0x82EA9570) submits them each frame: for each live effect on
//! an object, each running event (event flags bit 0 set, bit 1 clear), each
//! part with a type and a location:
//!
//! - **`shit`**: at the part's location's first instance,
//!   `c_render_shield::add_effect_object_to_transparency_list` (0x82790A40)
//!   with the object, the shield tag and the event's age over its
//!   duration. It refuses a shield flagged `dont render third person`
//!   (`s_shield_parameters::get`, flag 8), keeps the effect object
//!   (`add_effect_object`, 0x827839C0: visibility, object, tag, age and
//!   point) and adds it to the transparency list at the object's bounding
//!   sphere. `render_effect_object_callback` (0x82790CC8) then draws the
//!   object's shield parts as the object's own shield draws them
//!   (`render_object_internal`, 0x82790E30), with recent and current damage
//!   1, vitality 1, `event_time` the age, and a hit at the point
//!   (`ShieldSettings::effect_state`, `effect_impact`). The renderer draws
//!   each as a mesh of the object's parts that take a shield, in the
//!   transparents stage (the frame's far-to-near list), placed as the
//!   object is.
//! - **`cmoe`**: `s_camo_effect_definition::evaluate` (0x833B1170) reads
//!   the camo's two functions (`Active Camo Amount` at +4, `Shadow Amount`
//!   at +32) at the event's age, each `(int)(v · 255 + 0.5)`, and the walk
//!   adds them to the object's render visibility bytes +80 (the camo amount
//!   `c_render_active_camo::render_object_callback` draws by) and +124,
//!   clamped to 0..255; with the camo's flag 0 (`also apply to object
//!   children`) the object's children take them too ([`level_camo`]).
//!
//! An effect runs while its attachment's primary scale is unset or on,
//! and an event effect waits on its event, which a level at rest never
//! sends (`object_lights_reach::effect_cheap_lights`' rules). The camo parts,
//! which no level frame draws, are read at the level's still moment
//! (`OBJECT_FUNCTION_TIME`).
//!
//! Their `cpem` (cheap particle emitter) parts (RH-FX): the level's hosts
//! of cheap emitters and each host's field.
//!
//! Each object's started effects' emitters are read as the object view
//! reads them (`read_reach_cheap_emitters`), at the object's markers in the
//! world (`object_lights_reach::effect_markers`, Reach's marker rule), and
//! run by the object view's own `CheapField` (`submission`'s event, scale
//! and distance gates, `update_particles`, `spawn_particles`) on the
//! object's functions, to the still's moment from the first view's
//! eye; the renderer draws each view's quads (`each_vertex`, facing that
//! view).

use std::sync::Arc;

use crate::effects::cheap_particles_reach::{CheapEmitterAt, CheapField, SparseCheapField, read_reach_cheap_emitters};
use crate::objects::object_types::object_type_from_group_tag;
use crate::effects::effects::EffectOnsets;
use crate::effects::particles::SimFrame;
use crate::game::game_time::STILL_TIME;
use crate::math::function_definitions::NamedFunction;
use crate::objects::lights::OBJECT_FUNCTION_TIME;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_functions::live::{EffectRuns, NamedFunctions, Shown};
use crate::objects::object_lights_reach::{effect_markers, world_frame};
use crate::objects::object_placement::LevelObjects;
use crate::tag_files::tag_loader::TagLoader;

/// The `shit` part group.
const SHIELD_GROUP: u32 = u32::from_be_bytes(*b"shit");
/// The `cmoe` part group.
const CAMO_GROUP: u32 = u32::from_be_bytes(*b"cmoe");

/// One started effect's `shit` part on a level object.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectShieldPart {
    /// The object's index in [`LevelObjects::objects`].
    pub object: usize,
    /// The `shield_impact` tag.
    pub path: String,
    /// The event's age over its duration; none while it does not run.
    pub age: Shown<f32>,
    /// The part's location's first instance, in the world.
    pub point: [f32; 3],
}

/// The `shit` parts object `index`'s effects submit (module doc): each with
/// its event's age and the first instance of its location
/// (`effect_location_get_next_instance` once), placed as the part places it.
pub fn effect_shield_parts(objects: &LevelObjects, index: usize, tag: &blam_tags::TagFile, reader: &TagLoader) -> Vec<EffectShieldPart> {
    use crate::effects::effects::part_frame;
    use crate::effects::effects::read_part_placement;
    use crate::objects::object_lights_reach::{effect_markers, world_frame};
    let markers = effect_markers(objects, index, tag, reader);
    let mut out = Vec::new();
    crate::effects::effects::for_each_attached_part(reader, tag, |part| {
        if part.group != SHIELD_GROUP || part.effect.once {
            return;
        }
        let Some(runs) = EffectRuns::of(objects, index, &part.effect.scale_by) else { return };
        let (times, event) = (Arc::clone(&part.times), part.event);
        let Some(age) = Shown::of(NamedFunctions::default(), true, move |_, time| runs.event_age(&times, event, time)) else { return };
        let Some(marker) = part.effect.locations(&markers, &part.marker, &world_frame).into_iter().next() else { return };
        let (place, node) = world_frame(&marker);
        let (place, _, _) = part.placed(place, node);
        let (offset, yaw, pitch) = read_part_placement(part.part);
        let place = part_frame(&place, offset, yaw, pitch);
        out.push(EffectShieldPart { object: index, path: part.path, age, point: place.position });
    });
    out
}

/// The object's own third-person shield ([`shield_impact_path`](crate::render::render_shield_reach::shield_impact_path)
/// of its model) where it is flagged `render always`:
/// `object_get_active_shield_render_parameters` (MCC `haloreach.dll`
/// 0x18049DFE4, called by `get_object_values` 0x18024B2F4 when the model's
/// runtime flag 0x400 `model can have shield impact effect` is set; the
/// 360's 0x82B96818 and 0x830701B8 for names) returns it with no shield
/// damage taken only then. Its walk stops at the last section that is live
/// (vitality, a `rendering` element, a shield material, not disabled and
/// health above 0: a `starts inactive` section is disabled by
/// `object_initialize_damage_sections`): that section's third-person
/// parameters or nothing, never an earlier section's.
pub fn always_shield(reader: &TagLoader, tag: &blam_tags::TagFile) -> Option<(Arc<crate::render::render_shield_reach::ReachShield>, String)> {
    let model = crate::tag_files::tag_fields::object_block(tag, "model")?.read_tag_ref_path("model").filter(|path| !path.is_empty())?;
    let model = reader.load(&model, "model", *b"hlmt").ok()?;
    let path = crate::render::render_shield_reach::shield_impact_path(&model)?;
    let shield = crate::render::render_shield_reach::read_reach_shield_at(reader, &path)?;
    shield.settings.showing(0.0).then_some((shield, path))
}

/// Whether an attachment's effect scaled by `scale` has started on object
/// `index` at rest: unset, or on.
pub fn started(objects: &LevelObjects, index: usize, scale: &str, value: impl Fn(Option<&FunctionValues>, &str) -> f32) -> bool {
    if scale.is_empty() {
        return true;
    }
    let values = objects.function_values_at_rest(index, &[scale.to_owned()], OBJECT_FUNCTION_TIME);
    value(Some(&values), scale) > 0.0
}

/// A `camo` tag (`s_camo_effect_definition`): its flags' `also apply to
/// object children` and its two functions.
#[derive(Debug, Clone)]
pub struct CamoEffect {
    pub children: bool,
    pub active: Option<NamedFunction>,
    pub shadow: Option<NamedFunction>,
}

/// What an unnamed camo function input reads (`eval_string_id`'s default,
/// `flt_854B0430`): 0 in the 360 build (REACH-FX-AUDIT's read). Every kit
/// camo names `event_time`.
const CAMO_UNNAMED_INPUT: f32 = 0.0;

impl CamoEffect {
    pub fn read(reader: &TagLoader, path: &str) -> Option<Self> {
        let tag = reader.load(path, "camo", *b"cmoe").ok()?;
        let root = tag.root();
        Some(Self {
            children: crate::tag_files::tag_fields::has_flag(root, "Flags", "also apply to object children"),
            active: NamedFunction::read(root, "Active Camo Amount"),
            shadow: NamedFunction::read(root, "Shadow Amount"),
        })
    }

    /// `s_camo_effect_definition::evaluate` at the event's `age` (and the
    /// render `time`), the object's functions `values`: the camo and shadow
    /// amounts, each `(int)(v · 255 + 0.5)`. `s_camo_function_state::
    /// eval_string_id` (0x833B12D8) reads its state's `time` and `age` for
    /// two names (string ids 438 and 1194), else the object's function
    /// (`object_get_function_value_simple`), the caller's value for none;
    /// the range unnamed is a fresh random number.
    pub fn evaluate(&self, age: f32, time: f32, values: Option<&FunctionValues>) -> (i32, i32) {
        let lookup = |name: &str, default: f32| -> f32 {
            match name {
                "" => default,
                // [inferred] string id 1194 is `event_time` (state +8, the
                // age), as every kit camo reads it; 438 the render time.
                "event_time" => age,
                "render_time" => time,
                other => crate::objects::object_functions::object_value(values, other),
            }
        };
        let scalar = |function: &Option<NamedFunction>, salt: u32| -> f32 {
            function.as_ref().map_or(0.0, |function| {
                let input = lookup(&function.input, CAMO_UNNAMED_INPUT);
                let range = lookup(&function.range, crate::math::random_math::hashed_real(time, salt));
                function.function.evaluate(input, range)
            })
        };
        let byte = |value: f32| (value * 255.0 + 0.5) as i32;
        (byte(scalar(&self.active, 0)), byte(scalar(&self.shadow, 1)))
    }
}

/// What the camo parts leave in each object's render visibility: the camo
/// amount (+80) and the shadow byte (+124), by object index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LevelCamo {
    pub by_object: std::collections::BTreeMap<usize, (u8, u8)>,
}

impl LevelCamo {
    /// The walk's accumulation for one `cmoe` part on object `index`
    /// (`effects_submit_cheap_attachments`' `cmoe` case): nothing when both
    /// amounts are 0; else the object (and, with `children`, every object
    /// under it) adds them to its bytes, clamped to 0..255.
    pub fn add(&mut self, objects: &[Option<u32>], index: usize, amounts: (i32, i32), children: bool) {
        if amounts == (0, 0) {
            return;
        }
        let mut stack = vec![index];
        while let Some(at) = stack.pop() {
            let (camo, shadow) = self.by_object.entry(at).or_default();
            *camo = (i32::from(*camo) + amounts.0).clamp(0, 255) as u8;
            *shadow = (i32::from(*shadow) + amounts.1).clamp(0, 255) as u8;
            if children {
                stack.extend(objects.iter().enumerate().filter(|(_, parent)| **parent == Some(at as u32)).map(|(child, _)| child));
            }
        }
    }
}

/// The camo amounts the level objects' started effects' `cmoe` parts leave
/// at rest (module doc).
pub fn level_camo(objects: &LevelObjects, reader: &TagLoader) -> LevelCamo {
    use crate::objects::object_functions::object_value;
    let parents: Vec<Option<u32>> = objects.objects.iter().map(|object| object.parent).collect();
    let mut out = LevelCamo::default();
    for index in 0..objects.objects.len() {
        let Some(definition) = objects.definition_of(index) else { continue };
        let Some(group) = definition.tag.group.map(u32::to_be_bytes).filter(|&tag| object_type_from_group_tag(blam_tags::game::GameId::HaloReach, tag).is_some()) else { continue };
        let Ok(tag) = reader.load(&definition.tag.path, crate::tag_files::reference_group_name(&definition.tag), group) else { continue };
        let mut found = Vec::new();
        crate::effects::effects::for_each_attached_part(reader, &tag, |part| {
            if part.group != CAMO_GROUP || part.effect.once || !started(objects, index, &part.effect.scale_by, object_value) {
                return;
            }
            if let Some(age) = part.times.age(part.event, OBJECT_FUNCTION_TIME) {
                found.push((part.path.clone(), age));
            }
        });
        for (path, age) in found {
            let Some(camo) = CamoEffect::read(reader, &path) else { continue };
            let values = objects.function_values_at_rest(index, &[], OBJECT_FUNCTION_TIME);
            out.add(&parents, index, camo.evaluate(age, OBJECT_FUNCTION_TIME, Some(&values)), camo.children);
        }
    }
    out
}

// ------------------------------------------------------ cheap emitters

/// The load key each object's field runs for (another starts it again).
const LOAD_BASE: u64 = 0xC4EA_0000_0000;
/// Past every object's key: a flag effect's, by its place among the hosts.
const FLAG_LOADS: u64 = 0x1_0000_0000;

/// What starts cheap emitters in a level: an object, or (Halo 4) a
/// `structure_meta` flag's effect on its stand-in object.
pub struct CheapHost {
    pub tag: Arc<blam_tags::TagFile>,
    /// Its effects' markers, in the world.
    pub markers: Vec<crate::models::render_model_markers::RenderModelPreviewMarker>,
    /// Where its part sits (the draw's sort and cull point).
    pub origin: [f32; 3],
    pub cluster: Option<(u8, u16)>,
    /// Its effect lightprobe's intensity, none for 1.
    pub intensity: Option<f32>,
    /// Its object, for its functions at rest; none for a flag's effect,
    /// whose scales A and B are 1 and which has no object functions.
    pub object: Option<usize>,
}

/// One host's cheap emitters and what runs them: its object's functions,
/// its own field (the object view's `CheapField`: `submission`'s
/// event, scale and distance gates, `update_particles`,
/// `spawn_particles`), its effects' onsets and the load key it runs for.
pub struct ObjectCheap<Field = CheapField> {
    pub emitters: Vec<CheapEmitterAt>,
    pub functions: NamedFunctions,
    pub field: Field,
    pub onsets: EffectOnsets,
    pub load: u64,
}

impl ObjectCheap {
    /// Host `host`, the `at`th, read: its started effects' emitters at its
    /// markers in the world, each at its effect lightprobe's intensity and
    /// objectless for a flag's effect, with its object's functions (none for
    /// a flag's); none when it emits nothing.
    pub fn read(objects: &LevelObjects, host: &CheapHost, at: usize, reader: &TagLoader) -> Option<Self> {
        let mut emitters = read_reach_cheap_emitters(reader, &host.tag, 0, &host.markers, world_frame);
        if let Some(intensity) = host.intensity {
            emitters.iter_mut().for_each(|at| at.intensity = intensity);
        }
        if host.object.is_none() {
            emitters.iter_mut().for_each(|at| at.objectless = true);
        }
        emitters.first()?;
        let functions = host.object.map(|index| NamedFunctions::of(objects, index, emitters.iter().flat_map(|at| at.scale_names()))).unwrap_or_default();
        Some(Self { emitters, functions, field: CheapField::default(), onsets: EffectOnsets::default(), load: LOAD_BASE + host.object.map_or(FLAG_LOADS + at as u64, |index| index as u64) })
    }

    /// Its field run to `time` ([`STILL_TIME`] and the level's clock) from
    /// `eye`; none when it has no emitters.
    pub fn advance(&mut self, eye: [f32; 3], time: f32) {
        self.advance_with(eye, time, |field, emitters, values, onsets, frame| {
            field.advance(emitters, &[], |_| Some(values), onsets, frame);
        });
    }

    /// Keep the same host and sim state, with sparse slot iteration.
    pub fn into_sparse(self) -> ObjectCheap<SparseCheapField> {
        let Self { emitters, functions, field, onsets, load } = self;
        ObjectCheap { emitters, functions, field: field.into_sparse(), onsets, load }
    }
}

impl ObjectCheap<SparseCheapField> {
    /// As [`ObjectCheap::advance`].
    pub fn advance(&mut self, eye: [f32; 3], time: f32) {
        self.advance_with(eye, time, |field, emitters, values, onsets, frame| {
            field.advance(emitters, &[], |_| Some(values), onsets, frame);
        });
    }
}

impl<Field> ObjectCheap<Field> {
    fn advance_with(
        &mut self,
        eye: [f32; 3],
        time: f32,
        advance: impl FnOnce(&mut Field, &[CheapEmitterAt], &FunctionValues, &mut EffectOnsets, SimFrame<'_>),
    ) {
        if self.emitters.is_empty() {
            return;
        }
        let frame = SimFrame { bones: None, eye, time, load: self.load };
        let values = self.functions.at(time - STILL_TIME);
        advance(&mut self.field, &self.emitters, &values, &mut self.onsets, frame);
    }
}

/// Every object of `objects` as a [`CheapHost`]; `intensity_of` gives
/// object `index`'s effect lightprobe intensity, none for 1.
pub fn object_hosts(objects: &LevelObjects, reader: &TagLoader, intensity_of: &dyn Fn(usize) -> Option<f32>) -> Vec<CheapHost> {
    let mut hosts = Vec::new();
    for index in 0..objects.objects.len() {
        let Some(definition) = objects.definition_of(index) else { continue };
        let Some(group) = definition.tag.group.map(u32::to_be_bytes).filter(|&tag| object_type_from_group_tag(blam_tags::game::GameId::HaloReach, tag).is_some()) else { continue };
        let Ok(tag) = reader.load(&definition.tag.path, crate::tag_files::reference_group_name(&definition.tag), group) else { continue };
        let markers = effect_markers(objects, index, &tag, reader);
        let origin = objects.objects[index].transform;
        hosts.push(CheapHost { tag, markers, origin: [origin[9], origin[10], origin[11]], cluster: objects.objects[index].cluster, intensity: intensity_of(index), object: Some(index) });
    }
    hosts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walk adds each amount to the bytes and clamps at 255 (and 0 for a
    /// negative one); a part whose amounts are both 0 changes nothing;
    /// `children` reaches every object under the effect's, and without it
    /// only the effect's own (the control).
    #[test]
    fn camo_amounts_accumulate_clamped_down_the_children() {
        // 0 ← 1 ← 2, and 3 alone.
        let parents = [None, Some(0), Some(1), None];
        let mut camo = LevelCamo::default();
        camo.add(&parents, 0, (200, 10), true);
        camo.add(&parents, 0, (100, -20), true);
        assert_eq!(camo.by_object.get(&2), Some(&(255, 0)), "clamped at both ends, down to the grandchild");
        assert_eq!(camo.by_object.get(&3), None, "not a child");
        let mut own = LevelCamo::default();
        own.add(&parents, 0, (200, 10), false);
        assert_eq!(own.by_object.keys().copied().collect::<Vec<_>>(), vec![0], "control: no children without the flag");
        own.add(&parents, 3, (0, 0), true);
        assert_eq!(own.by_object.get(&3), None, "both 0: nothing");
    }
}
