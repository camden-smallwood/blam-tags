//! A loaded level's door state for the still view: which door portals its
//! placed machines close (Ares `visibility/visibility_portal_activation.cpp`
//! with `devices/device_machines.cpp`). Owned by package W12.
//!
//! [`PortalActivity::from_devices`] holds the rules; this module gives them
//! the level's machines:
//!
//! - Halo 3 and ODST: `portal_activation_door_portal_search_for_doors`
//!   (Ares, H3 MCC `0x18033F2C0`; ODST `0x14050FED0`) matches each
//!   `portal=>device mapping` association to a live **machine** by object
//!   id, and `machine_update_occlusion` (Ares `device_machines.cpp:338`, H3
//!   MCC `0x18087DCF0`) keeps its portals active while the position is not
//!   0. The id is the placement's `unique id`; an association no created
//!   machine answers keeps its portals open (nothing ever clears them).
//! - Halo 2, Reach, Halo 4: the nearest door machine owns each `door`
//!   portal (H2 MCC `0x57DCB0`; Reach 360 `0x832AD470`; Halo 4 360
//!   `0x82DD1660`). A machine competes when its tag's `type` is `door`, or
//!   (Reach, Halo 4) its `flags` carry `is portal blocker`.
//! - Halo CE has no door portals: every portal stays open.
//!
//! A machine's position is its device's position at rest
//! ([`CreatedObject::device_position`](crate::objects::object_placement::CreatedObject::device_position)):
//! its position group's `initial value`, else 1 when `initially open`. No
//! script or unit moves a door in the still view (5-h3 §B4, 5-h2 §B4,
//! 5-reach §A3.5), so a door at rest at 0 hides what lies behind it. A
//! machine without device data reads 0: Ares' occlusion update leaves the
//! portals inactive when the machine has no position group.
//!
//! Not modelled: Halo 2's power-group branch (`machine_update` `0x9051E0`
//! also opens a door portal while power group flag `0x100` is set and power
//! is not 0); H3's "can move toward a non-zero desired position" (a still
//! view's desired value is its position).

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::math::RealPoint3d;

use crate::objects::object_placement::ObjectType;
use crate::physics::collisions::LeafLocator;
use crate::render::render_objects_static_lighting::placement_bounding_sphere;
use crate::scenario::scenario_constants::LevelFamily;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::TagProvider;
use crate::visibility::visibility_collection::PortalGraph;
use crate::visibility::visibility_portal_activation::{MachineSphere, PortalActivity};

/// One created machine as the door rules read it.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelMachine {
    /// Its index in `Level::objects`.
    pub created: u32,
    /// Its placement's index in `ScenarioModel::placements`.
    pub placement: u32,
    /// The placement's `object id / unique id` (the Halo 3 and ODST match).
    pub unique_id: u32,
    /// The device's position at rest.
    pub position: f32,
    /// The world bounding sphere (the definition's bounds through the
    /// placement; the position and 0 without them).
    pub center: RealPoint3d,
    pub radius: f32,
    /// Its tag's `type` is `door`, or (Reach, Halo 4) it is a portal blocker.
    pub door: bool,
    /// The cluster holding the sphere's centre; `None` outside the level.
    pub cluster: Option<ClusterReference>,
}

/// A level's door state.
#[derive(Debug, Clone, Default)]
pub struct LevelDoors {
    pub machines: Vec<LevelMachine>,
    /// The portals open in the still view.
    pub activity: PortalActivity,
    /// Door portals the graph lists (Halo 3, ODST: the associations'
    /// portals; Halo 2, Reach, Halo 4: the `door` portals).
    pub door_portals: usize,
    /// Of those, the ones a machine owns (Halo 3, ODST: matched by id).
    pub owned: usize,
    /// Of those, the ones closed.
    pub closed: usize,
    /// Machine tags that did not read.
    pub warnings: Vec<String>,
}

impl LevelDoors {
    /// Every portal open (Halo 2's `no-way` portals closed), for a level
    /// whose doors were not read.
    pub fn all_open(g: &PortalGraph) -> Self {
        LevelDoors { activity: PortalActivity::all_open(g), ..LevelDoors::default() }
    }
}

/// Whether a machine definition competes for door portals: its `type` is
/// `door` (every game), or its `flags` carry `is portal blocker` (Reach and
/// Halo 4: "machines of type door and all other machines with this flag
/// checked can block a door portal"). Options are read by name.
pub fn machine_definition_blocks_portals(root: TagStruct<'_>, family: LevelFamily) -> bool {
    if root.read_enum_name("type").is_some_and(|t| option_stem(&t) == "door") {
        return true;
    }
    matches!(family, LevelFamily::Reach | LevelFamily::Halo4)
        && root.read_flag_names("flags").unwrap_or_default().iter().any(|(_, name)| option_stem(name) == "is portal blocker")
}

/// An option's name without its `#` explanation, lower case.
fn option_stem(name: &str) -> String {
    name.split('#').next().unwrap_or("").trim().to_ascii_lowercase()
}

/// The level's created machines, their tags read through `p` (once per
/// definition) for the door test.
pub fn level_machines(level: &Level, p: &mut dyn TagProvider) -> (Vec<LevelMachine>, Vec<String>) {
    let m = &level.scenario;
    let family = m.family;
    // Halo 3 and ODST match by id: the tag's type is not read.
    let reads_type = matches!(family, LevelFamily::Halo2 | LevelFamily::Reach | LevelFamily::Halo4);
    let mut doors: HashMap<(String, String), bool> = HashMap::new();
    let mut warnings = Vec::new();
    let mut machines = Vec::new();
    for (created_index, created) in level.objects.iter().enumerate() {
        let Some(placement) = m.placements.get(created.placement as usize) else { continue };
        if placement.kind != ObjectType::Machine {
            continue;
        }
        let door = match (&placement.definition, reads_type) {
            (Some(def), true) => *doors.entry((def.group.clone(), def.path.to_ascii_lowercase())).or_insert_with(|| match p.read_tag_shared(&def.group, &def.path) {
                Ok(tag) => machine_definition_blocks_portals(tag.root(), family),
                Err(e) => {
                    warnings.push(format!("machine {}: {e:?}", def.path));
                    false
                }
            }),
            _ => false,
        };
        let (center, radius) = placement_bounding_sphere(placement);
        machines.push(LevelMachine {
            created: created_index as u32,
            placement: created.placement,
            unique_id: placement.unique_id,
            position: created.device_position.unwrap_or(0.0),
            center,
            radius,
            door,
            cluster: level.collision.cluster_at(level.active, center),
        });
    }
    (machines, warnings)
}

/// The portals `machines` leave open in `g` (the still view's activation).
pub fn level_door_activity(g: &PortalGraph, machines: &[LevelMachine]) -> PortalActivity {
    match g.family {
        Some(LevelFamily::Halo2 | LevelFamily::Reach | LevelFamily::Halo4) => {
            // The nearest-door rule: ids are positions in `machines`.
            let spheres: Vec<MachineSphere> = machines
                .iter()
                .enumerate()
                .map(|(i, m)| MachineSphere { id: i as u32, center: m.center, radius: m.radius, door: m.door, cluster: m.cluster })
                .collect();
            PortalActivity::from_devices(g, &|id| machines.get(id as usize).map_or(1.0, |m| m.position), &spheres)
        }
        // By id. An association no created machine answers is skipped, as
        // the search's `break` never reaches it: its portals keep whatever
        // the others left (`from_devices` would reopen them).
        _ => {
            let mut a = PortalActivity::all_open(g);
            for door in &g.doors {
                let Some(m) = door.device_id.and_then(|id| machines.iter().find(|m| m.unique_id == id)) else { continue };
                for &p in &door.portals {
                    if let Some(i) = g.portal_flat_index(door.bsp, p) {
                        a.set(i, m.position != 0.0);
                    }
                }
            }
            a
        }
    }
}

/// The door portals of `g` (flat indices) and whether a machine owns each.
fn door_portal_owners(g: &PortalGraph, machines: &[LevelMachine]) -> Vec<(usize, bool)> {
    // Nearest-door rule: a portal is owned when it closes with every machine
    // at 0 (and it was open before: Halo 2's `no-way` portals never are).
    let nearest = g.doors.iter().any(|d| d.device_id.is_none());
    let every_closed = nearest.then(|| {
        let closed: Vec<LevelMachine> = machines.iter().map(|m| LevelMachine { position: 0.0, ..m.clone() }).collect();
        level_door_activity(g, &closed)
    });
    let all = PortalActivity::all_open(g);
    let mut out = Vec::new();
    for door in &g.doors {
        for &p in &door.portals {
            let Some(i) = g.portal_flat_index(door.bsp, p) else { continue };
            let owned = match (door.device_id, &every_closed) {
                (Some(id), _) => machines.iter().any(|m| m.unique_id == id),
                (None, Some(closed)) => all.is_active(i) && !closed.is_active(i),
                (None, None) => false,
            };
            out.push((i, owned));
        }
    }
    out
}

/// The level's door state: its machines (tags through `p`) and the portals
/// they leave open.
pub fn level_doors(level: &Level, p: &mut dyn TagProvider) -> LevelDoors {
    let (machines, warnings) = level_machines(level, p);
    level_doors_from(&level.portals, machines, warnings)
}

/// [`level_doors`] from machines already read.
pub fn level_doors_from(g: &PortalGraph, machines: Vec<LevelMachine>, warnings: Vec<String>) -> LevelDoors {
    let activity = level_door_activity(g, &machines);
    let owners = door_portal_owners(g, &machines);
    let all = PortalActivity::all_open(g);
    LevelDoors {
        door_portals: owners.len(),
        owned: owners.iter().filter(|(_, o)| *o).count(),
        closed: owners.iter().filter(|(i, _)| all.is_active(*i) && !activity.is_active(*i)).count(),
        machines,
        activity,
        warnings,
    }
}
