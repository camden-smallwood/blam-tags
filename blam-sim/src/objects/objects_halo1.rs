//! A Halo CE object when it is opened (Ares `objects/objects.cpp`,
//! `object_new`'s attachments and widgets, as Halo CE makes them): the
//! gbxmodel it names, the weapon it holds (`unit_add_initial_weapons`), and
//! the lights, widgets and effects hung on each at its markers.

use crate::effects::effects_halo1::CeEffectCache;
use crate::models::models::{LoadedObject, LoadedRenderModel, RenderModelMaterial, selection_of};
use crate::models::render_model_markers::ModelRegionSelection;
use crate::models::render_models::render_model_geometry_at;
use crate::objects::object_features_halo1::CeFeatures;
use crate::objects::object_functions::object_functions_halo1::{
    CeFunctionInputs, CeObjectFunctions, ce_change_colors, object_time, read_ce_forced_permutation,
    read_ce_modifier_shader, read_ce_object_functions,
};
use crate::objects::object_functions::read_change_colors;
use crate::objects::object_markers_halo1::{CeMarker, CeMarkerPicks, CeObjectMarkers, marker_picks};
use crate::tag_files::object_load::load_guard::{feature, feature_into};
use crate::tag_files::tag_fields::object_reference;
use crate::tag_files::tag_loader::TagLoader;
use crate::units::units_halo1::{
    CeAttachedObject, CeBipedWeapons, CeEquippable, attach_ce_weapon, biped_weapons, first_weapon,
};
use blam_tags::TagFile;
use std::collections::HashMap;

/// What an opened Halo CE object loads beside its geometry.
#[derive(Clone, Default)]
pub struct CeObjectData {
    /// The object's functions.
    pub functions: Option<CeObjectFunctions>,
    /// What the object brings with it.
    pub attached: Vec<CeAttachedObject>,
    /// Bipeds: what the unit can hold.
    pub weapons: Option<CeBipedWeapons>,
    /// The region picks its markers were found under, given back to the
    /// host when the load lands.
    pub picks: Option<HashMap<String, ModelRegionSelection>>,
    /// Those of them a pick could move a marker in: another pick there
    /// loads it again (`object_markers_halo1::picks_match`).
    pub marker_picks: Option<CeMarkerPicks>,
}

/// Its picks by region name alone (a region selection is not `Debug`).
impl std::fmt::Debug for CeObjectData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut picked: Option<Vec<&String>> = self.picks.as_ref().map(|picks| picks.keys().collect());
        if let Some(picked) = picked.as_mut() {
            picked.sort();
        }
        f.debug_struct("CeObjectData")
            .field("functions", &self.functions)
            .field("attached", &self.attached)
            .field("weapons", &self.weapons)
            .field("picks", &picked)
            .field("marker_picks", &self.marker_picks)
            .finish()
    }
}

impl LoadedObject {
    /// The clips the unit's own held weapon hides, where its game picks them
    /// itself: Halo CE's, by the graph's weapon labels.
    pub fn own_hidden_clips(&self) -> Option<&std::collections::BTreeSet<usize>> {
        self.ce.weapons.as_ref().map(|weapons| &weapons.hidden_clips)
    }
}

/// What a Halo CE object's load takes from the host: the level of detail,
/// the weapon chosen for a biped, an earlier load's list of what it can hold
/// and the region picks its markers are found under, once a load gave some.
#[derive(Debug, Clone, Copy, Default)]
pub struct CeObjectLoad<'a> {
    /// The gbxmodel's level of detail, by index, lowest first; `None` for
    /// the highest.
    pub detail_level: Option<usize>,
    pub weapon: Option<&'a str>,
    pub equippable: Option<&'a [CeEquippable]>,
    pub picks: Option<&'a HashMap<String, ModelRegionSelection>>,
}

/// A Halo CE object's own lights, antennas, effects, contrails, light volumes,
/// lightning, glows, particle systems, flags and the effects it names for its
/// events, then those of the weapon it holds, as object 1: each at its
/// markers under the permutations `picks` shows, a held weapon's in the hand.
/// A held weapon with no model hangs all it has at its origin, and its event
/// effects go on the opened object.
pub fn read_ce_object_features(
    reader: &TagLoader,
    model_tag: &TagFile,
    attached: Option<&CeAttachedObject>,
    picks: &HashMap<String, ModelRegionSelection>,
    preview: &mut LoadedRenderModel,
) {
    // Each object's markers as `object_get_marker_by_name` finds them under
    // the permutations shown: the opened one's, and the held weapon's in the
    // hand, as object 1.
    let own =
        CeObjectMarkers::of_markers(&preview.markers, &preview.regions, picks, CeMarker::ORIGIN);
    let held = attached.and_then(|held| {
        let weapon = reader.load(&held.path, "weapon", *b"weap").ok()?;
        let markers =
            CeObjectMarkers::of_markers(&held.markers, &preview.regions, picks, held.origin);
        Some((weapon, markers, held.hidden))
    });
    let objects = std::iter::once((model_tag, 0, &own)).chain(
        held.iter()
            .map(|(weapon, markers, _)| (weapon.as_ref(), 1, markers)),
    );
    // Without Game Shaders, the flags alone (`TagLoader::game_shaders`).
    if !reader.game_shaders() {
        read_flags(reader, objects, preview);
        return;
    }
    // Whatever hangs on each, the opened object's first: `render_object_list`
    // skips a hidden object's model alone, so a held weapon with none still
    // lights and draws its widgets.
    // One cache for every effect and system both objects bring.
    let mut cache = CeEffectCache::default();
    for (object, owner, markers) in objects.clone() {
        let lights = crate::objects::lights_halo1::read_ce_lights(reader, object, owner, markers);
        preview.ce.lights.extend(lights);
        read_ce_features(reader, (object, owner, markers), &mut cache, &mut preview.ce);
    }
    // What each names for its events, which the panel plays: the weapon's on
    // the weapon, as `weapon_effect_new` makes them, or on the unit when the
    // weapon is hidden.
    let events = crate::effects::effects_halo1::read_ce_event_effects(reader, model_tag, 0, &own, &mut cache);
    preview.ce.effects.extend(events);
    if let Some((weapon, markers, hidden)) = &held {
        let (on, at) = if *hidden { (0, &own) } else { (1, markers) };
        preview
            .ce
            .effects
            .extend(crate::effects::effects_halo1::read_ce_event_effects(
                reader, weapon, on, at, &mut cache,
            ));
    }
    let own_firing =
        crate::items::weapons_halo1::read_ce_weapon_firing(model_tag, 0, 0, &preview.ce.effects);
    let held_firing = held.as_ref().and_then(|(weapon, _, hidden)| {
        let effects_on = if *hidden { 0 } else { 1 };
        crate::items::weapons_halo1::read_ce_weapon_firing(weapon, 1, effects_on, &preview.ce.effects)
    });
    preview.ce.firing = own_firing.into_iter().chain(held_firing).collect();
    read_flags(reader, objects, preview);
}

/// The flags each object hangs: the opened one's, then its held weapon's.
fn read_flags<'a>(
    reader: &TagLoader,
    objects: impl Iterator<Item = (&'a TagFile, u8, &'a CeObjectMarkers)>,
    preview: &mut LoadedRenderModel,
) {
    preview.ce.flags.clear();
    for (object, owner, markers) in objects {
        let flags = crate::objects::flags_halo1::geometry::read_ce_flags(reader, object, owner, markers, preview);
        preview.ce.flags.extend(flags);
    }
}

/// What hangs on a Halo CE object, the opened one or the weapon it holds, as
/// `owner` at `markers`: its antennas, effects, contrails, light volumes,
/// lightning, glows and particle systems, added after what `ce` holds.
fn read_ce_features(
    reader: &TagLoader,
    (object, owner, markers): (&TagFile, u8, &CeObjectMarkers),
    cache: &mut CeEffectCache,
    ce: &mut CeFeatures,
) {
    ce.antennas
        .extend(crate::objects::antennas::antenna_halo1::read_ce_antennas(reader, object, markers));
    ce.effects
        .extend(crate::effects::effects_halo1::read_ce_effects(
            reader, object, owner, markers, cache,
        ));
    ce.contrails
        .extend(crate::effects::contrails_halo1::read_ce_contrails(
            reader, object, owner, markers,
        ));
    ce.light_volumes
        .extend(crate::objects::widgets_halo1::read_ce_light_volumes(
            reader, object, owner, markers,
        ));
    ce.lightning
        .extend(crate::objects::widgets_halo1::read_ce_lightning(
            reader, object, owner, markers,
        ));
    ce.glows.extend(crate::objects::widgets_halo1::read_ce_glows(
        reader, object, owner, markers,
    ));
    ce.particle_systems.extend(
        crate::effects::particle_systems_halo1::read_ce_particle_systems(
            reader, object, owner, markers, cache,
        ),
    );
}

/// Halo CE object-family tags are the equivalent of later engines' model
/// wrapper: the object directly names its gbxmodel, collision, animation,
/// and legacy physics tags. Start with the render reference here; collision
/// is added by the host's overlay path. The object's model is named with its
/// extension (`<path>.gbxmodel`): a bare path is a later game's
/// `render_model`.
pub fn load_ce_object(
    reader: &TagLoader,
    model_tag: &TagFile,
    load: &CeObjectLoad<'_>,
) -> Result<LoadedObject, String> {
    let reference =
        object_reference(model_tag, "model").ok_or("This object references no gbxmodel.")?;
    let render = reader
        .load(&reference, "gbxmodel", *b"mod2")
        .map_err(|error| format!("Could not load {reference}.gbxmodel: {error}"))?;
    let mut preview = render_model_geometry_at(&render, reader.game(), load.detail_level)?;
    if preview.batches.is_empty() {
        return Err("Referenced gbxmodel has no previewable draw batches.".to_owned());
    }
    if let Some((shader_group, shader_path)) = read_ce_modifier_shader(model_tag) {
        preview.materials.push(RenderModelMaterial {
            shader_path,
            shader_group,
            ce: crate::render::render_method_resolve_halo1::CeMaterialLook {
                overlay: true,
                permutation: 0,
            },
            h2: Default::default(),
            object: 0,
            surface: String::new(),
        });
    }
    // `render_model_parts`: an object's own index wins over each shader's.
    let forced = read_ce_forced_permutation(model_tag);
    if forced != 0 {
        preview
            .materials
            .iter_mut()
            .for_each(|material| material.ce.permutation = forced);
    }
    let mut notes = Vec::new();
    // A vehicle's guns are part of it. A biped holds what it is handed.
    let is_biped = model_tag.header.group_tag == u32::from_be_bytes(*b"bipd");
    let chosen = load.weapon;
    let weapons = feature(&mut notes, "the biped's weapons", || {
        is_biped
            .then(|| biped_weapons(reader, model_tag, chosen, load.equippable))
            .flatten()
    });
    // A biped holds what was chosen: one its list has, or, before the list,
    // any it was handed.
    let held = match (is_biped, &weapons) {
        (true, Some(weapons)) => chosen
            .filter(|path| {
                weapons.equippable.as_ref().is_none_or(|listed| {
                    listed.iter().any(|weapon| weapon.option.path == *path)
                })
            })
            .map(str::to_owned),
        (true, None) => None,
        (false, _) => first_weapon(model_tag),
    };
    let attached = held.and_then(|path| {
        let attach =
            |preview: &mut LoadedRenderModel| attach_ce_weapon(reader, model_tag, &path, preview);
        let attached = feature_into(&mut notes, "the held weapon", &mut preview, attach);
        if attached.is_none() {
            notes.push(format!("the weapon {path} could not be attached"));
        }
        attached
    });
    // The permutations its markers are found under: the host's, once a load
    // gave it some, else those it starts in.
    let mut picks = selection_of(&preview, None);
    if let Some(chosen) = load.picks {
        for (region, selection) in chosen {
            if let Some(kept) = picks.get_mut(region) {
                *kept = selection.clone();
            }
        }
    }
    let every_marker: Vec<_> = preview
        .markers
        .iter()
        .chain(attached.iter().flat_map(|held| &held.markers))
        .cloned()
        .collect();
    let marker_picks = marker_picks(&every_marker, &preview.regions, &picks);
    feature_into(
        &mut notes,
        "its lights and effects",
        &mut preview,
        |preview| {
            read_ce_object_features(reader, model_tag, attached.as_ref(), &picks, preview);
        },
    );
    let mut object = LoadedObject::new(format!("{reference}.gbxmodel"), preview, Vec::new());
    object.ce.picks = Some(picks);
    object.ce.marker_picks = Some(marker_picks);
    // Standalone vehicle sound also consumes the root's function outputs,
    // even in an unshaded view.
    if reader.game_shaders() {
        object.change_colors = feature(&mut notes, "its change colors", || {
            read_change_colors(model_tag)
        });
    }
    if reader.game_shaders() || model_tag.header.group_tag == u32::from_be_bytes(*b"vehi") {
        object.ce.functions = feature(&mut notes, "its functions", || {
            read_ce_object_functions(model_tag)
        });
    }
    object.ce.attached.extend(attached);
    object.ce.weapons = weapons;
    object.notes = notes;
    Ok(object)
}

/// What the parts an object owns draw with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeObjectState {
    pub outputs: [f32; 4],
    /// Which outputs are on, as `object_get_function_value` answers.
    pub active: [bool; 4],
    pub change_colors: [[f32; 3]; 4],
}

/// The opened object's functions, then those of what is attached to it.
pub fn object_functions(object: &LoadedObject) -> impl Iterator<Item = &CeObjectFunctions> {
    object.ce.functions.iter().chain(
        object
            .ce
            .attached
            .iter()
            .filter_map(|attached| attached.functions.as_ref()),
    )
}

/// Each object's outputs and change colors at `time`, the opened one first,
/// with the inputs `set` gives them and the `shots` fired from their
/// triggers; `geometry_id` is the host's identity of this load, which the
/// inputs and shots are keyed by.
pub fn object_states(
    object: &LoadedObject,
    geometry_id: u64,
    set: &CeFunctionInputs,
    shots: &crate::items::weapons_halo1::CeShots,
    time: f32,
) -> Vec<CeObjectState> {
    let state = |functions: Option<&CeObjectFunctions>, owner, colors| {
        let (outputs, active) = functions.map_or(([0.0; 4], [false; 4]), |functions| {
            let fired = crate::items::weapons_halo1::fired_input(
                &object.model.ce.firing,
                shots,
                geometry_id,
                owner,
                time,
            );
            let inputs =
                functions.with_fired(functions.inputs_for(set, (geometry_id, owner)), fired);
            functions.outputs_active(&inputs, object_time(time, owner))
        });
        CeObjectState {
            outputs,
            active,
            change_colors: ce_change_colors(colors),
        }
    };
    let mut states = vec![state(object.ce.functions.as_ref(), 0, &object.change_colors)];
    for (index, attached) in object.ce.attached.iter().enumerate() {
        states.push(state(
            attached.functions.as_ref(),
            index as u8 + 1,
            &attached.change_colors,
        ));
    }
    states
}

/// The plays of `object`'s event effects, by index among its effects, as
/// `counts` (keyed by the host's `geometry_id` of this load) has them.
pub fn event_plays(
    object: &LoadedObject,
    geometry_id: u64,
    counts: &crate::objects::object_functions::object_functions_halo1::CeEventCounts,
    scales: [f32; 2],
) -> crate::effects::effects_halo1::CeEventPlays {
    let effects = &object.model.ce.effects;
    let count = |index| counts.get(&(geometry_id, index)).copied().unwrap_or(0);
    crate::effects::effects_halo1::CeEventPlays {
        counts: (0..effects.len()).map(count).collect(),
        scales,
    }
}

/// What a frame holds of Halo CE's: each object's state, its point lights and
/// the panel's plays of its event effects.
#[derive(Clone, Default)]
pub struct CeFrame {
    /// Each object's `A out` to `D out` and change colors this frame, the
    /// opened one first. Empty with none.
    pub objects: Vec<CeObjectState>,
    /// Each object's point lights this frame, in step with `objects`.
    pub points: Vec<[[f32; 4]; crate::objects::lights_halo1::CE_POINT_LIGHT_ROWS]>,
    /// The panel's plays of the event effects.
    pub plays: crate::effects::effects_halo1::CeEventPlays,
}

impl CeFrame {
    /// `object`'s `A out` to `D out` this frame; none for one it has not.
    pub fn outputs_of(&self, object: u8) -> Option<[f32; 4]> {
        self.objects.get(object as usize).map(|state| state.outputs)
    }

    /// `object`'s outputs and change colors this frame; for one it has not,
    /// zero outputs and white change colors.
    pub fn state_of(&self, object: u8) -> ([f32; 4], [[f32; 3]; 4]) {
        let state = self.objects.get(usize::from(object));
        (
            state.map_or([0.0; 4], |state| state.outputs),
            state.map_or([[1.0; 3]; 4], |state| state.change_colors),
        )
    }

    /// `object`'s change colors this frame; none for one it has not.
    pub fn change_colors_of(&self, object: u8) -> Option<[[f32; 3]; 4]> {
        self.objects
            .get(object as usize)
            .map(|state| state.change_colors)
    }
}
