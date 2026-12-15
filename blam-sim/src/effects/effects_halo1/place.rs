//! Where Halo CE effects hang on an object: its attachments' effects and those its events name.

use crate::objects::object_attachments::attachments_of;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_markers_halo1::CeObjectMarkers;
use crate::effects::effects_halo1::read::CeEffectCache;
use crate::effects::effects_halo1::read::CeEffectDef;
use crate::effects::effects_halo1::function_slot_of;
use blam_tags::TagFile;
use std::sync::Arc;

/// Where a location sits on the model: one per marker of its name.
#[derive(Debug, Clone, Copy)]
pub struct CeLocation {
    pub node: usize,
    pub position: [f32; 3],
    /// Forward, left and up.
    pub axes: [[f32; 3]; 3],
}

/// What `effect_new_unattached_from_markers` gives an effect a particle
/// makes: its scales, its color, and its velocity per tick.
#[derive(Debug, Clone, Copy)]
pub struct CeSpawn {
    pub scales: [f32; 2],
    pub color: [f32; 3],
    pub velocity: [f32; 3],
}

impl CeSpawn {
    /// Its velocity per second, as what it makes moves: one place for the
    /// conversion, so its particles and its systems inherit the same.
    pub fn velocity_per_second(&self) -> [f32; 3] {
        self.velocity.map(|axis| axis / crate::game::game_time_halo1::STEP)
    }
}

/// An effect hung on the object by one of its `attachments`, one the object
/// names for an event, or made by a particle on its own.
#[derive(Debug, Clone)]
pub struct CeEffectAt {
    pub object: u8,
    pub def: Arc<CeEffectDef>,
    /// What made it, if not an attachment: it then runs its events once.
    pub spawn: Option<CeSpawn>,
    /// When it is one the object names for an event (`firing effect`,
    /// `shield depleted effect`, ...): it never runs itself, and each play
    /// runs a copy, as each event makes a new one.
    pub event: Option<CeEventEffect>,
    /// `A out`.. of `primary scale`, `secondary scale` and `change color`.
    pub primary: Option<usize>,
    pub secondary: Option<usize>,
    pub change_color: Option<usize>,
    pub locations: Vec<Vec<CeLocation>>,
}

/// An effect an object names for an event.
#[derive(Debug, Clone, PartialEq)]
pub struct CeEventEffect {
    /// What the panel plays it by: the field that names it, and its name.
    pub name: String,
    pub path: String,
}

impl crate::objects::object_functions::object_functions_halo1::ReadsOutputs for CeEffectAt {
    fn object(&self) -> u8 {
        self.object
    }
    /// One a particle or an event made reads none.
    fn outputs_read(&self) -> Vec<usize> {
        if self.spawn.is_some() || self.event.is_some() {
            return Vec::new();
        }
        [self.primary, self.secondary]
            .into_iter()
            .flatten()
            .collect()
    }
}

/// The effects among `object`'s attachments.
pub fn read_ce_effects(
    reader: &dyn TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &CeObjectMarkers,
    cache: &mut CeEffectCache,
) -> Vec<CeEffectAt> {
    let effect_group = u32::from_be_bytes(*b"effe");
    let mut effects = Vec::new();
    for (path, attachment) in attachments_of(object, effect_group) {
        let Some(def) = cache.effect(reader, &path) else {
            continue;
        };
        let locations = locate(&def, markers);
        effects.push(CeEffectAt {
            object: owner,
            def,
            spawn: None,
            event: None,
            primary: function_slot_of(attachment, "primary scale"),
            secondary: function_slot_of(attachment, "secondary scale"),
            change_color: function_slot_of(attachment, "change color"),
            locations,
        });
    }
    effects
}

/// `effect_build_locations` with `object_get_marker_by_name`: each of an
/// effect's locations at the markers of its name found, up to 16; no name is
/// the origin, a missing one nothing at all.
pub fn locate(def: &CeEffectDef, markers: &CeObjectMarkers) -> Vec<Vec<CeLocation>> {
    const MOST_PER_LOCATION: usize = 16;
    def.locations
        .iter()
        .map(|name| {
            markers
                .get(name, MOST_PER_LOCATION)
                .found()
                .iter()
                .map(|marker| CeLocation {
                    node: marker.node,
                    position: marker.position,
                    axes: marker.axes,
                })
                .collect()
        })
        .collect()
}

/// The effects `object` names for its events (every effect reference but
/// its `attachments`), each by the name the panel plays it by. The game
/// makes them with `effect_new_from_object` on the object's markers: not
/// looping, white, and deleted once their events have run.
pub fn read_ce_event_effects(
    reader: &dyn TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &CeObjectMarkers,
    cache: &mut CeEffectCache,
) -> Vec<CeEffectAt> {
    let mut named = Vec::new();
    crate::effects::effects::collect_event_effects(object.root(), &mut named);
    let mut seen = std::collections::HashSet::new();
    let mut effects = Vec::new();
    // Halo CE's events name no marker beside their effects.
    for crate::effects::effects::EventEffectRef { field, path, .. } in named {
        if !seen.insert(path.clone()) {
            continue;
        }
        // One with nothing the preview draws, such as a sound alone, has
        // nothing to play.
        let Some(def) = cache.effect(reader, &path) else {
            continue;
        };
        let locations = locate(&def, markers);
        effects.push(CeEffectAt {
            object: owner,
            def,
            spawn: None,
            event: Some(CeEventEffect {
                name: crate::effects::effects::event_function_name(&field, &path),
                path: path.clone(),
            }),
            primary: None,
            secondary: None,
            change_color: None,
            locations,
        });
    }
    effects
}
