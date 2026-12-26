//! A loaded level's door state for the still view: which door portals its
//! placed machines close (Ares `visibility/visibility_portal_activation.cpp`
//! with `devices/device_machines.cpp`).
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
//!   A machine an edit took away ([`CreatedObject::gone`]) answers nothing.
//! - Halo 2, Reach, Halo 4: the nearest door machine owns each `door`
//!   portal (H2 MCC `0x57DCB0`; Reach 360 `0x832AD470`; Halo 4 360
//!   `0x82DD1660`). A machine competes when its tag's `type` is `door`, or
//!   (Reach, Halo 4) its `flags` carry `is portal blocker`.
//! - Halo CE has no door portals: every portal stays open.
//!
//! A machine's position is its device's position at rest
//! ([`CreatedObject::device_position`]): its position group's `initial value`,
//! else 1 when `initially open`. No script or unit moves a door in the still
//! view (5-h3 §B4, 5-h2 §B4, 5-reach §A3.5), so a door at rest at 0 hides what
//! lies behind it. A machine without device data reads 0: Ares' occlusion
//! update leaves the portals inactive when the machine has no position group.
//!
//! Not modeled: Halo 2's power-group branch (`machine_update` `0x9051E0`
//! also opens a door portal while power group flag `0x100` is set and power
//! is not 0); H3's "can move toward a non-zero desired position" (a still
//! view's desired value is its position).
//!
//! [`CreatedObject::gone`]: crate::objects::object_placement::CreatedObject::gone
//! [`CreatedObject::device_position`]: crate::objects::object_placement::CreatedObject::device_position

use std::collections::{BTreeSet, HashMap};

use blam_tags::TagStruct;
use blam_tags::game::GameFamily;
use blam_tags::math::RealPoint3d;

use crate::objects::object_bounds::ObjectBounds;
use crate::objects::object_definitions::ObjectDefinition;
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin, ObjectType, placement_transform};
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_sky::sky_children;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;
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
    /// The cluster holding the sphere's center; `None` outside the level.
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
pub fn machine_definition_blocks_portals(root: TagStruct<'_>, family: GameFamily) -> bool {
    if root.read_enum_name("type").is_some_and(|t| option_stem(&t) == "door") {
        return true;
    }
    matches!(family, GameFamily::Reach | GameFamily::Halo4)
        && root.read_flag_names("flags").unwrap_or_default().iter().any(|(_, name)| option_stem(name) == "is portal blocker")
}

/// An option's name without its `#` explanation, lower case.
fn option_stem(name: &str) -> String {
    name.split('#').next().unwrap_or("").trim().to_ascii_lowercase()
}

/// A placed object's bounding sphere in the world: its definition's sphere
/// through the placement's rotation and scale, the position and 0 without one.
fn placed_sphere(p: &Placement, definition_bounds: Option<ObjectBounds>) -> (RealPoint3d, f32) {
    let bounds = p.bounds.map(|(center, radius)| ObjectBounds { center: center.to_array(), radius }).or(definition_bounds);
    let Some(bounds) = bounds else { return (p.position, 0.0) };
    let world = bounds.world(&placement_transform(p));
    let [x, y, z] = world.center;
    (RealPoint3d { x, y, z }, world.radius)
}

/// The roots among `objects` whose activity is not that of their own cluster:
/// - what hangs from a sky, which is active with it;
/// - a machine that owns door portals, active while a cluster on either side
///   of one is (the custom activation that `object_should_be_active` asks
///   for, Halo 4 Sapien `0x14122E2B0`). It counts as active everywhere here.
pub fn always_active_roots(level: &Level, doors: Option<&LevelDoors>, objects: &LevelObjects) -> BTreeSet<ObjectIndex> {
    let hung = sky_children(level, objects).into_iter().filter_map(|(object, _)| Some(objects.get(ObjectIndex(object))?.root));
    // Halo 3 and ODST name a door's machine by its id, the others by its tag.
    let owns = |machine: &&LevelMachine| machine.door || level.portals.doors.iter().any(|door| door.device_id == Some(machine.unique_id));
    let owners: BTreeSet<u32> = doors.into_iter().flat_map(|doors| &doors.machines).filter(owns).map(|machine| machine.placement).collect();
    let machines = objects.iter().filter_map(|(_, object)| match object.origin {
        ObjectOrigin::Placed { placement, .. } if owners.contains(&placement) => Some(object.root),
        _ => None,
    });
    hung.chain(machines).collect()
}

/// The level's created machines, their tags read through `tags` (once per
/// definition) for the door test.
pub fn level_machines(level: &Level, tags: &Tags) -> (Vec<LevelMachine>, Vec<String>) {
    let m = &level.scenario;
    let family = m.family;
    // Halo 3 and ODST match by id: the tag's type is not read.
    let reads_type = matches!(family, GameFamily::Halo2 | GameFamily::Reach | GameFamily::Halo4);
    let mut doors: HashMap<(Option<u32>, String), (bool, Option<ObjectBounds>)> = HashMap::new();
    let mut warnings = Vec::new();
    let mut machines = Vec::new();
    for (created_index, created) in level.objects.iter().enumerate().filter(|(_, created)| !created.gone) {
        let Some(placement) = m.placements.get(created.placement as usize) else { continue };
        if placement.kind != ObjectType::Machine {
            continue;
        }
        let (door, bounds) = match placement.definition.as_ref().filter(|_| reads_type) {
            Some(def) => *doors.entry((def.group, def.path.to_ascii_lowercase())).or_insert_with(|| match tags.tag(def) {
                Ok(tag) => {
                    let door = machine_definition_blocks_portals(tag.root(), family);
                    // Halo 2's BSP attach pass needs no placement bounds,
                    // but the door mapping still uses the machine's sphere.
                    let bounds = (door && family == GameFamily::Halo2)
                        .then(|| tags.noted(tags.runtime::<ObjectDefinition>(def, &())).map(|definition| definition.cull_bounds))
                        .flatten();
                    (door, bounds)
                }
                Err(error) => {
                    warnings.push(format!("machine {}: {error}", def.path));
                    (false, None)
                }
            }),
            None => (false, None),
        };
        let (center, radius) = placed_sphere(placement, bounds);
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
        Some(GameFamily::Halo2 | GameFamily::Reach | GameFamily::Halo4) => {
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
        Some(GameFamily::Halo1 | GameFamily::Halo3) | None => {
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

/// The level's door state: its machines (tags through `tags`) and the portals
/// they leave open.
pub fn level_doors(level: &Level, tags: &Tags) -> LevelDoors {
    let (machines, warnings) = level_machines(level, tags);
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
