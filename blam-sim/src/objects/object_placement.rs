//! Objects created from the scenario's placements as Sapien creates them:
//! creation rules, BSP membership, devices at rest (Ares
//! `objects/object_placement.cpp`). Owned by package E-A.
//!
//! `not automatically` placements only under the option; the BSP test
//! bypassed for `startup` placements and those whose parent exists; palette
//! NONE skipped; no multiplayer filter in the editor path; Halo CE creates
//! every placement with a valid palette entry.
//!
//! # Per family
//!
//! - **Halo CE** (5-ce §B.2): Sapien's sync (S `0x4DC800`, from
//!   `editor_renderer.cpp` `0x432E70`) creates one object per placement with
//!   a valid palette entry and a tag, testing no flag and no BSP.
//! - **Halo 2** (5-h2 §B2): `editor_scenario_object_refresh` (S `0x9DBA70`)
//!   creates a placement when `scenario_object_belongs_on_current_bsp`
//!   (S `0x9DCD10`) holds: `not automatically` clear or the option set; then
//!   manual policy → the BSP's bit of `manual bsp flags`; else `origin bsp
//!   index` NONE or the BSP, or named, or created at map load (`S 0x9DD010`:
//!   `not automatically` clear and (always created, named, or runtime policy
//!   other than origin BSP)). `never placed` is not tested there.
//! - **Halo 3 and ODST** (5-h3 §B2): `object_new_from_scenario_editor_mcc`
//!   (S `0x14095F890`): `not automatically` only under the option; the BSP
//!   test — `can attach to bsp flags` meets the active BSPs, and the
//!   placement's position (else its bounding centre) lies in an active BSP
//!   (S `0x1409618B0`) — bypassed for (`startup` and not `not
//!   automatically`) or a parent that exists; palette NONE skipped; no
//!   `never placed` test and no multiplayer filter. `can attach to bsp
//!   flags` is the tools' value: Sapien's `object_placement_attach`
//!   (S `0x14095D6F0` → T `0x140D27C30`) ORs in, per BSP loaded, the BSPs
//!   holding the bounding sphere and the policy's BSPs (origin or manual); a
//!   child takes its parent's. ODST's Sapien is not in any database: the
//!   Halo 3 rule is used (the shared walkers match, 2-odst §2.2).
//! - **Reach and Halo 4** (5-reach §B2, 5-h4 §B.2): the shared code's editor
//!   branches. Global pass (`startup`, not `not automatically`) and zone-set
//!   pass (`can attach to bsp flags` meets the active BSPs), `pvs bound`
//!   placements ordinary, `never placed` and palette NONE skipped (X
//!   `0x82BD5388`, H4 X `0x84A5F0E8`), no game variant so no multiplayer
//!   filter. `can attach` recomputed (Reach `scenario_object_update_can_
//!   place_flags*` X `0x82BD7F70`; H4 M `0x140E2CA30`): manual policy → the
//!   manual flags; otherwise the BSPs holding the starting bounding sphere,
//!   OR the stored value (Reach) or the origin BSP (H4 origin policy); a
//!   child takes its ultimate parent's OR its own manual flags.
//!
//!   Reach, read in MCC Sapien (ZONE-OBJ): the zone-set pass (S
//!   `0x1410970B0`) creates a placement when `can attach to bsp flags`
//!   meets the active BSPs (on a switch, the BSPs not active before), `not
//!   automatically` is clear and it is not placed globally (S `0x14109A8E0`:
//!   `startup`, not `not automatically`, and in the game not `pvs bound`).
//!   No position test follows (S `0x141086920` → `0x141096AD0` is the game
//!   engine's filter only). The flags come from the attach pass for each
//!   BSP not yet attached (S `0x14109B1A0`, from `object_placement_attach bsp
//!   %d` S `0x141096CB0`): with the runtime policy's bits — `1 << origin bsp
//!   index` for a `default` type that does not follow the object, `manual
//!   bsp flags` for manual policy, none otherwise — manual policy takes those
//!   bits alone, every other placement those bits OR its stored value OR the
//!   loaded BSPs holding its starting bounding sphere; a child takes its
//!   ultimate parent's flags OR its own policy bits. So a placement whose
//!   bits name only BSPs outside the zone set is not created, and one whose
//!   stored bits name a loaded BSP is, wherever its position lies.
//!
//! Every family: a name already held by a created object skips the
//! placement (`object_new_from_scenario_internal`, H3 G `0x18034B294`).

use std::collections::HashMap;

use blam_tags::math::RealPoint3d;

use crate::physics::collisions::BspPointQuery;
use crate::scenario::scenario::{BspPolicy, ObjectIdSource, Placement, ScenarioModel, Symmetry};
use crate::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily};

/// A placement's object type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ObjectType {
    Biped,
    Vehicle,
    Weapon,
    Equipment,
    Scenery,
    Machine,
    Control,
    Terminal,
    SoundScenery,
    Crate,
    Creature,
    Giant,
    EffectScenery,
    /// Halo CE and Halo 2.
    LightFixture,
    /// ODST.
    ArgDevice,
    /// Halo 4.
    Dispenser,
    /// Halo 4.
    Spawner,
}

impl ObjectType {
    /// The family's object types in its engine's enum order: the order both
    /// creation passes walk them, each block in element order.
    ///
    /// - CE MCC table `0xC50FDC` (garbage, projectile and placeholder have no
    ///   block).
    /// - H2 M `0xEAB48C` (13 entries).
    /// - H3 G `off_180815160`; ODST `0x1419A3D60` (arg device at 4); Reach X
    ///   `0x82BD76A0`; H4 M `0x1425DB420` (16 entries).
    pub fn creation_order(family: LevelFamily) -> &'static [ObjectType] {
        use ObjectType::*;
        match family {
            LevelFamily::Halo1 => &[Biped, Vehicle, Weapon, Equipment, Scenery, Machine, Control, LightFixture, SoundScenery],
            LevelFamily::Halo2 => &[Biped, Vehicle, Weapon, Equipment, Scenery, Machine, Control, LightFixture, SoundScenery, Crate, Creature],
            LevelFamily::Halo3 => {
                &[Biped, Vehicle, Weapon, Equipment, ArgDevice, Terminal, Scenery, Machine, Control, SoundScenery, Crate, Creature, Giant, EffectScenery]
            }
            LevelFamily::Reach => &[Biped, Vehicle, Weapon, Equipment, Terminal, Scenery, Machine, Control, SoundScenery, Crate, Creature, Giant, EffectScenery],
            LevelFamily::Halo4 => &[
                Biped, Vehicle, Weapon, Equipment, Terminal, Scenery, Machine, Control, Dispenser, SoundScenery, Crate, Creature, Giant, EffectScenery,
                Spawner,
            ],
        }
    }

    /// A device: its position comes from a device group.
    pub fn is_device(self) -> bool {
        matches!(self, ObjectType::Machine | ObjectType::Control | ObjectType::Terminal | ObjectType::LightFixture | ObjectType::ArgDevice | ObjectType::Dispenser)
    }

    /// Halo 2's types that are always created (`object_type_is_always_
    /// created` M `0x8E4C20`, mask `0x199F`: biped, vehicle, weapon,
    /// equipment, garbage, machine, control, crate, creature).
    fn halo2_always_created(self) -> bool {
        matches!(
            self,
            ObjectType::Biped | ObjectType::Vehicle | ObjectType::Weapon | ObjectType::Equipment | ObjectType::Machine | ObjectType::Control | ObjectType::Crate | ObjectType::Creature
        )
    }

    /// The types whose `default` BSP policy follows the object rather than
    /// its origin BSP: H2 M `0x8E4B20` mask `0x181F` (biped, vehicle, weapon,
    /// equipment, garbage, crate, creature); H3 G `0x18037867C` and Reach X
    /// `0x82BD99B0` mask `0x1C0F`, H4 `0x380F` (the same types plus giant).
    fn follows_object(self) -> bool {
        matches!(
            self,
            ObjectType::Biped | ObjectType::Vehicle | ObjectType::Weapon | ObjectType::Equipment | ObjectType::Crate | ObjectType::Creature | ObjectType::Giant
        )
    }
}

/// A multiplayer game engine, for filtering placements by game mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GameEngine {
    Ctf,
    #[default]
    Slayer,
    Oddball,
    King,
    Juggernaut,
    Territories,
    Assault,
    Vip,
    Infection,
    Medic,
    Headhunter,
    Race,
    /// Sandbox / Forge.
    Forge,
    /// A Reach or Halo 4 custom (megalo) game.
    Megalo,
    Campaign,
    Firefight,
}

/// Which game mode's placements to create (off in the editor path; an
/// option for a preview of one mode).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GameModeFilter {
    pub engine: GameEngine,
    /// The game is symmetric (Halo 3 on: `symmetric` placements need it,
    /// `asymmetric` ones need it off; skipped in Forge).
    pub symmetric: bool,
    /// Show Reach and Halo 4 placements flagged `hide unless megalo
    /// required` (the mode props a variant asks for).
    pub show_megalo_props: bool,
}

/// Sapien's creation options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreationOptions {
    /// Sapien's checkbox; off by default.
    pub not_automatically: bool,
    /// No game-mode filter in the editor path unless asked.
    pub game_mode: Option<GameModeFilter>,
}

/// An object created from a placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreatedObject {
    /// The placement's index in [`ScenarioModel::placements`].
    pub placement: u32,
    /// The active BSPs it belongs to.
    pub bsps: BspMask,
    /// A device's position at rest: its position group's `initial value`,
    /// else 1 when `initially open`, else 0 (CE MCC `0x51C6E0`, H2 M
    /// `0x8A9160`, ODST M `0x140B3AC10`). `position reversed` is applied by
    /// the pose (`1 − position`), not here.
    pub device_position: Option<f32>,
}

/// The objects Sapien creates for the active BSPs, in placement order.
pub fn objects_create_from_scenario(m: &ScenarioModel, active: BspMask, o: &CreationOptions, q: &dyn BspPointQuery) -> Vec<CreatedObject> {
    let mut created: Vec<CreatedObject> = Vec::new();
    // Name → the created object's BSPs.
    let mut names: HashMap<u16, BspMask> = HashMap::new();
    let mut deferred = Vec::new();

    for (i, p) in m.placements.iter().enumerate() {
        if p.parent.is_some() && matches!(m.family, LevelFamily::Halo3 | LevelFamily::Reach | LevelFamily::Halo4) {
            deferred.push(i);
            continue;
        }
        try_create(m, i, p, active, o, q, None, &mut names, &mut created);
    }
    // Children after every pass, as `scenario_objects_synchronize_parent_
    // placement` attaches them (H3 G `0x180379874`, H4 X `0x84A65218`): a
    // live parent bypasses the BSP test and lends its BSPs.
    for i in deferred {
        let p = &m.placements[i];
        let parent = p.parent.as_ref().and_then(|r| parent_bsps(m, r.name, active, &names));
        try_create(m, i, p, active, o, q, parent, &mut names, &mut created);
    }
    created.sort_by_key(|c| c.placement);
    created
}

/// A parent that exists: a created object of that name, or a sky object of
/// that name whose `active on bsps` meets the active BSPs.
fn parent_bsps(m: &ScenarioModel, name: u16, active: BspMask, names: &HashMap<u16, BspMask>) -> Option<BspMask> {
    if let Some(b) = names.get(&name) {
        return Some(*b);
    }
    m.skies.iter().find(|s| s.name == Some(name) && s.active_on_bsps.0 & active.0 != 0).map(|s| BspMask(s.active_on_bsps.0 & active.0))
}

#[allow(clippy::too_many_arguments)]
fn try_create(
    m: &ScenarioModel,
    i: usize,
    p: &Placement,
    active: BspMask,
    o: &CreationOptions,
    q: &dyn BspPointQuery,
    parent: Option<BspMask>,
    names: &mut HashMap<u16, BspMask>,
    created: &mut Vec<CreatedObject>,
) {
    // Palette NONE, or a palette entry with no tag: nothing (every family).
    if p.definition.is_none() {
        return;
    }
    if let Some(n) = p.name
        && names.contains_key(&n)
    {
        return;
    }
    if let Some(filter) = &o.game_mode
        && !allowed_by_game_mode(m.family, p, filter)
    {
        return;
    }
    let bsps = match m.family {
        LevelFamily::Halo1 => Some(halo1_bsps(p, active, q)),
        LevelFamily::Halo2 => halo2_bsps(p, active, o),
        LevelFamily::Halo3 => halo3_bsps(p, active, o, q, parent),
        LevelFamily::Reach | LevelFamily::Halo4 => reach_bsps(m.family, p, active, o, q, parent),
    };
    let Some(bsps) = bsps else { return };
    if let Some(n) = p.name {
        names.insert(n, bsps);
    }
    created.push(CreatedObject { placement: i as u32, bsps, device_position: device_position(m, p) });
}

/// Halo CE: created whatever its flags and BSP; it belongs to the active BSP
/// holding its position, if any. Scenery and light fixtures that stand in
/// no leaf try their definition's `bounding offset` carried by the
/// placement (rotation and position) as well: `object_types_place_objects`
/// (MCC tag_test `0x7FE5D0` inlined, HCEX `0x83702C10`, read) sets a
/// placement's BSP bit when `scenario_leaf_index_from_point(position)` or,
/// failing that, the same call on that point is not −1, for those two types
/// only (the others are created whatever BSP they stand in). Needs
/// [`Placement::bounds`], which the level load reads for them.
fn halo1_bsps(p: &Placement, active: BspMask, q: &dyn BspPointQuery) -> BspMask {
    let fallback = || {
        let (offset, _) = p.bounds.filter(|_| matches!(p.kind, ObjectType::Scenery | ObjectType::LightFixture))?;
        let (centre, _) = crate::render::render_objects_static_lighting::bounding_sphere(p.position, p.rotation, 1.0, Some((offset, 0.0)));
        q.bsp_containing(active, centre)
    };
    q.bsp_containing(active, p.position).or_else(fallback).map_or(BspMask::EMPTY, BspMask::single)
}

/// Halo 2's runtime BSP policy (`scenario_object_get_runtime_bsp_policy`
/// M `0x8E4B20`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Halo2Policy {
    FollowsObject,
    OriginBsp,
    Manual,
}

fn halo2_policy(p: &Placement) -> Halo2Policy {
    match p.bsp_policy {
        BspPolicy::AlwaysPlaced => Halo2Policy::FollowsObject,
        BspPolicy::ManualBspPlacement => Halo2Policy::Manual,
        BspPolicy::Default => match p.id_source {
            Some(ObjectIdSource::Structure) => Halo2Policy::OriginBsp,
            _ if p.origin_bsp.is_none() || p.kind.follows_object() => Halo2Policy::FollowsObject,
            _ => Halo2Policy::OriginBsp,
        },
    }
}

/// Halo 2, per active BSP (`scenario_object_belongs_on_current_bsp`
/// S `0x9DCD10`). Scenery whose model has `new damage info` is also always
/// created; that needs the definition and is not read here.
fn halo2_bsps(p: &Placement, active: BspMask, o: &CreationOptions) -> Option<BspMask> {
    if p.flags.not_automatically && !o.not_automatically {
        return None;
    }
    let named = p.name.is_some();
    let policy = halo2_policy(p);
    let at_map_load = !p.flags.not_automatically && (p.kind.halo2_always_created() || named || policy != Halo2Policy::OriginBsp);
    let mut bsps = BspMask::EMPTY;
    for b in active.iter() {
        let belongs = if policy == Halo2Policy::Manual {
            p.manual_bsps.contains(b)
        } else {
            p.origin_bsp.is_none_or(|o| o == b) || named || at_map_load
        };
        if belongs {
            bsps = bsps.with(b);
        }
    }
    (!bsps.is_empty()).then_some(bsps)
}

/// The BSPs whose volume holds the placement's bounding-sphere centre, or
/// whose collision the sphere touches (`position_bits`, H3 T
/// `0x140D23F40`; Reach `calculate_object_creation_bsp_attachment`). Without
/// the definition's bounds, the position itself.
fn position_bits(p: &Placement, active: BspMask, q: &dyn BspPointQuery) -> BspMask {
    let (centre, radius) = match p.bounds {
        Some((offset, r)) => (bounding_centre(p, offset), r * p.scale_or_one()),
        None => (p.position, 0.0),
    };
    let mut bits = q.bsps_touching_sphere(active, centre, radius);
    if let Some(b) = q.bsp_containing(active, centre) {
        bits = bits.with(b);
    }
    BspMask(bits.0 & active.0)
}

/// The bounding offset carried through the placement's rotation and scale
/// (forward/left/up from yaw, pitch, roll: H3 G `0x1800A1540`).
fn bounding_centre(p: &Placement, offset: RealPoint3d) -> RealPoint3d {
    let (sy, cy) = p.rotation.yaw.sin_cos();
    let (sp, cp) = p.rotation.pitch.sin_cos();
    let (sr, cr) = p.rotation.roll.sin_cos();
    let forward = [cy * cp, sy * cr - sp * sr * cy, sp * cr * cy + sy * sr];
    let left = [-sy * cp, sp * sr * sy + cy * cr, cy * sr - sp * cr * sy];
    let up = [-sp, -cp * sr, cp * cr];
    let s = p.scale_or_one();
    let at = |k: usize| p.position_component(k) + s * (offset.x * forward[k] + offset.y * left[k] + offset.z * up[k]);
    RealPoint3d { x: at(0), y: at(1), z: at(2) }
}

impl Placement {
    fn position_component(&self, k: usize) -> f32 {
        match k {
            0 => self.position.x,
            1 => self.position.y,
            _ => self.position.z,
        }
    }
}

/// The policy's own BSPs: origin BSP (origin policy) or manual flags
/// (manual policy); nothing for a type that follows the object.
fn policy_bits(p: &Placement) -> BspMask {
    match p.bsp_policy {
        BspPolicy::ManualBspPlacement => p.manual_bsps,
        BspPolicy::AlwaysPlaced => BspMask::EMPTY,
        BspPolicy::Default if p.kind.follows_object() => BspMask::EMPTY,
        BspPolicy::Default => p.origin_bsp.map_or(BspMask::EMPTY, BspMask::single),
    }
}

/// Halo 3's editor test that a placement stands in an active BSP
/// (`scenario_object_in_active_bsp`, H3 MCC Sapien S `0x1409618B0`): its
/// position in a leaf of an active BSP; failing that, its bounding-sphere
/// centre in one; failing that, the sphere touching an active BSP's
/// collision (`object_placement_find_initial_location` S `0x14095ECE0`).
/// The position comes first, so a marker whose sphere sits under the
/// ground (riverworld's `respawn_point`, offset z −0.49) still counts.
fn halo3_in_active_bsp(p: &Placement, active: BspMask, q: &dyn BspPointQuery) -> bool {
    q.bsp_containing(active, p.position).is_some() || !position_bits(p, active, q).is_empty()
}

/// Halo 3 and ODST (S `0x14095F890`): `can attach to bsp flags` meet the
/// active BSPs, and [`halo3_in_active_bsp`].
fn halo3_bsps(p: &Placement, active: BspMask, o: &CreationOptions, q: &dyn BspPointQuery, parent: Option<BspMask>) -> Option<BspMask> {
    if p.flags.not_automatically && !o.not_automatically {
        return None;
    }
    if let Some(parent) = parent {
        // A child belongs where its parent does (T `0x140D27C30` step 3).
        return Some(BspMask((parent.0 | policy_bits(p).0) & active.0));
    }
    let inside = position_bits(p, active, q);
    let attach = BspMask(p.stored_can_attach.0 | inside.0 | policy_bits(p).0);
    if p.flags.startup && !p.flags.not_automatically {
        return Some(BspMask(attach.0 & active.0));
    }
    (attach.0 & active.0 != 0 && halo3_in_active_bsp(p, active, q)).then_some(BspMask(attach.0 & active.0))
}

/// Reach and Halo 4: the shared code's global and zone-set passes in editor
/// mode.
fn reach_bsps(family: LevelFamily, p: &Placement, active: BspMask, o: &CreationOptions, q: &dyn BspPointQuery, parent: Option<BspMask>) -> Option<BspMask> {
    if p.flags.never_placed {
        return None;
    }
    if p.flags.not_automatically && !o.not_automatically {
        return None;
    }
    let attach = match parent {
        // Reach: the parent's OR the child's policy bits (S `0x14109B1A0`).
        Some(parent) if family == LevelFamily::Reach => BspMask(parent.0 | policy_bits(p).0),
        Some(parent) => BspMask(parent.0 | p.manual_bsps.0),
        None => match p.bsp_policy {
            BspPolicy::ManualBspPlacement => p.manual_bsps,
            _ => {
                let geometric = position_bits(p, active, q);
                let extra = if family == LevelFamily::Reach {
                    // Reach keeps the stored value and adds the runtime
                    // policy's bits (S `0x14109B1A0`; X `0x82BD7F70`).
                    BspMask(p.stored_can_attach.0 | policy_bits(p).0)
                } else {
                    // Halo 4: the origin BSP for an origin-policy type.
                    policy_bits(p)
                };
                BspMask(geometric.0 | extra.0)
            }
        },
    };
    if (p.flags.startup && !p.flags.not_automatically) || parent.is_some() {
        return Some(BspMask(attach.0 & active.0));
    }
    (attach.0 & active.0 != 0).then_some(BspMask(attach.0 & active.0))
}

/// A game mode's filter (only when asked; never in the editor path).
///
/// - Halo CE vehicles (CE MCC `0x7FF250`): the engine's `allowed` bit; in a
///   default vehicle set, its `default` bit too.
/// - Halo 2 scenery (M `0x8E5620`): `valid multiplayer games` names the
///   engine, or none or all.
/// - Halo 3 on (H3 G `0x18037867C` steps 2–3; Reach X `0x82BD5B98`; H4 X
///   `0x84A5FA08`): symmetry outside Forge; `game engine flags`, when any,
///   name the engine; Reach and Halo 4 `hide unless megalo required` hidden
///   unless asked. Definition-level rules (`only visible in editor`, the
///   definition's own engine flags) need the definitions and are not read.
pub fn allowed_by_game_mode(family: LevelFamily, p: &Placement, f: &GameModeFilter) -> bool {
    let Some(mp) = &p.multiplayer else { return true };
    if family == LevelFamily::Halo1 {
        return mp.engines.contains(&f.engine) && (mp.default_engines.is_empty() || mp.default_engines.contains(&f.engine));
    }
    if f.engine != GameEngine::Forge {
        match mp.symmetry {
            Symmetry::Symmetric if !f.symmetric => return false,
            Symmetry::Asymmetric if f.symmetric => return false,
            _ => {}
        }
    }
    if !mp.engines.is_empty() && f.engine != GameEngine::Forge && !mp.engines.contains(&f.engine) {
        return false;
    }
    if mp.hide_unless_megalo_required && !f.show_megalo_props {
        return false;
    }
    true
}

fn device_position(m: &ScenarioModel, p: &Placement) -> Option<f32> {
    if !p.kind.is_device() {
        return None;
    }
    let d = p.device.as_ref()?;
    Some(match d.position_group.and_then(|g| m.device_groups.get(g as usize)) {
        Some(g) => g.initial_value,
        None if d.initially_open => 1.0,
        None => 0.0,
    })
}

/// `object_placement_attach` for the BSPs in `mask` as they load, the tools'
/// pass that Sapien also runs (the `object_placement` game system's slot-5
/// proc: H3 T `0x140D24590` → `0x140D27C30`, S `0x14095D6F0`; 2-h3 §1.7):
///
/// 1. skies: for each BSP being attached, bit `i` of every sky's `active on
///    bsps` is set exactly when a cluster of BSP `i` names that sky
///    (`cluster_skies`: per BSP, each cluster's `scenario sky index`);
/// 2. every placement without a parent whose `can attach to bsp flags` lacks
///    some of `mask` gains the BSPs of `mask` holding its bounding-sphere
///    centre or touched by the sphere (`position_bits`, T `0x140D23F40`),
///    and its policy's BSPs (origin BSP, or manual flags);
/// 3. every placement with a parent: its own policy bits OR its parent's
///    flags (a sky parent's `active on bsps`).
///
/// Reach and Halo 4 recompute the same flags at zone activation
/// (`scenario_object_update_can_place_flags*`, Reach X `0x82BD7F70`, H4 M
/// `0x140E2CA30`): manual policy → the manual flags; otherwise the stored
/// value and the policy's bits (Reach, S `0x14109B1A0`) or the origin BSP
/// (Halo 4) OR the geometric BSPs; a child takes its ultimate parent's OR
/// its policy bits (Reach) or manual flags (Halo 4). Their skies keep a
/// stored mask and take step 1 only where none is stored `[inferred: the
/// tools' fill read in Halo 3 only]`. Halo CE and Halo 2 have no such flags.
pub fn object_placement_attach(m: &mut ScenarioModel, mask: BspMask, cluster_skies: &[(BspIndex, Vec<Option<i16>>)], q: &dyn BspPointQuery) {
    let family = m.family;
    if matches!(family, LevelFamily::Halo1 | LevelFamily::Halo2) {
        return;
    }
    // 1. Skies.
    for (k, sky) in m.skies.iter_mut().enumerate() {
        if family != LevelFamily::Halo3 && !sky.active_on_bsps.is_empty() {
            continue;
        }
        for (bsp, clusters) in cluster_skies {
            let used = clusters.iter().any(|c| c.is_some_and(|c| c as usize == k));
            sky.active_on_bsps = if used { sky.active_on_bsps.with(*bsp) } else { BspMask(sky.active_on_bsps.0 & !BspMask::single(*bsp).0) };
        }
    }
    // 2. Placements without a parent.
    for p in m.placements.iter_mut().filter(|p| p.parent.is_none()) {
        p.stored_can_attach = match family {
            LevelFamily::Halo3 => {
                if p.stored_can_attach.0 & mask.0 != mask.0 {
                    BspMask(p.stored_can_attach.0 | position_bits(p, mask, q).0 | policy_bits(p).0)
                } else {
                    p.stored_can_attach
                }
            }
            _ => match p.bsp_policy {
                BspPolicy::ManualBspPlacement => p.manual_bsps,
                _ => {
                    let extra = if family == LevelFamily::Reach { BspMask(p.stored_can_attach.0 | policy_bits(p).0) } else { policy_bits(p) };
                    BspMask(position_bits(p, mask, q).0 | extra.0)
                }
            },
        };
    }
    // 3. Placements with a parent, through their chain to the ultimate parent.
    let n = m.placements.len();
    for i in 0..n {
        let Some(parent) = m.placements[i].parent.as_ref().map(|r| r.name) else { continue };
        let inherited = parent_flags(m, parent, 0);
        let p = &m.placements[i];
        let own = if matches!(family, LevelFamily::Halo3 | LevelFamily::Reach) { policy_bits(p) } else { p.manual_bsps };
        m.placements[i].stored_can_attach = BspMask(own.0 | inherited.0);
    }
}

/// A parent's `can attach to bsp flags`: a sky's `active on bsps`, else the
/// named placement's, followed up its own parents (bounded against cycles).
fn parent_flags(m: &ScenarioModel, name: u16, depth: u32) -> BspMask {
    if let Some(sky) = m.skies.iter().find(|s| s.name == Some(name)) {
        return sky.active_on_bsps;
    }
    let Some(p) = m.object_names.get(name as usize).and_then(|n| n.placement).and_then(|i| m.placements.get(i as usize)) else {
        return BspMask::EMPTY;
    };
    match &p.parent {
        Some(r) if depth < 16 => BspMask(parent_flags(m, r.name, depth + 1).0 | p.manual_bsps.0),
        _ => p.stored_can_attach,
    }
}

/// Which object types a test meets: a bit per [`ObjectType`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObjectKinds(pub u32);

impl ObjectKinds {
    pub const NONE: Self = Self(0);
    pub const BIPEDS: Self = Self::of(ObjectType::Biped);
    pub const VEHICLES: Self = Self::of(ObjectType::Vehicle);
    pub const SCENERY: Self = Self::of(ObjectType::Scenery);
    #[cfg(any(test, feature = "test-support"))]
    pub const CRATES: Self = Self::of(ObjectType::Crate);

    /// The bit of `kind`.
    pub const fn of(kind: ObjectType) -> Self {
        Self(1 << kind as u32)
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, kind: ObjectType) -> bool {
        self.0 & Self::of(kind).0 != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::scenario::{PlacementFlags, PlacementSource};
    use crate::tag_files::TagRef;
    use blam_tags::math::RealEulerAngles3d;

    fn placement(kind: ObjectType) -> Placement {
        Placement {
            kind,
            definition: Some(TagRef { group: "scenery".into(), path: "x".into() }),
            name: None,
            position: RealPoint3d::default(),
            rotation: RealEulerAngles3d::default(),
            scale: 0.0,
            flags: PlacementFlags::default(),
            stored_can_attach: BspMask::EMPTY,
            manual_bsps: BspMask::EMPTY,
            origin_bsp: None,
            unique_id: 0,
            source: PlacementSource::Scenario,
            editor_folder: None,
            parent: None,
            variant: None,
            change_colors: None,
            device: None,
            multiplayer: None,
            id_source: Some(ObjectIdSource::Editor),
            bsp_policy: BspPolicy::Default,
            block_index: 0,
            bounds: None,
        }
    }

    /// A query that puts every point in one BSP.
    struct InBsp(u8);
    impl BspPointQuery for InBsp {
        fn bsps_touching_sphere(&self, active: BspMask, _c: RealPoint3d, _r: f32) -> BspMask {
            BspMask(BspMask::single(self.0).0 & active.0)
        }
        fn bsp_containing(&self, active: BspMask, _p: RealPoint3d) -> Option<u8> {
            active.contains(self.0).then_some(self.0)
        }
    }

    /// A query that puts the points with `x >= 0` in one BSP.
    struct PositiveX(u8);
    impl BspPointQuery for PositiveX {
        fn bsps_touching_sphere(&self, _active: BspMask, _c: RealPoint3d, _r: f32) -> BspMask {
            BspMask::EMPTY
        }
        fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<u8> {
            (p.x >= 0.0 && active.contains(self.0)).then_some(self.0)
        }
    }

    /// Halo CE scenery whose position is in no leaf belongs to the BSP its
    /// bounding offset (through the placement's yaw) lands in. Controls: a
    /// biped placed the same way, and the scenery with no bounds, belong
    /// nowhere; an offset that lands outside too gives nothing.
    #[test]
    fn halo1_scenery_outside_tries_its_bounding_offset() {
        let mut s = placement(ObjectType::Scenery);
        s.position = RealPoint3d { x: -0.5, y: 0.0, z: 0.0 };
        s.rotation.yaw = std::f32::consts::PI;
        // −1 along x turned by π: +1 along x, at x = 0.5.
        s.bounds = Some((RealPoint3d { x: -1.0, y: 0.0, z: 0.0 }, 1.0));
        let active = BspMask::single(2);
        assert_eq!(halo1_bsps(&s, active, &PositiveX(2)), BspMask::single(2));
        let mut light = s.clone();
        light.kind = ObjectType::LightFixture;
        assert_eq!(halo1_bsps(&light, active, &PositiveX(2)), BspMask::single(2));
        let mut biped = s.clone();
        biped.kind = ObjectType::Biped;
        assert_eq!(halo1_bsps(&biped, active, &PositiveX(2)), BspMask::EMPTY, "only scenery and light fixtures");
        let mut bare = s.clone();
        bare.bounds = None;
        assert_eq!(halo1_bsps(&bare, active, &PositiveX(2)), BspMask::EMPTY);
        let mut away = s.clone();
        away.rotation.yaw = 0.0;
        assert_eq!(halo1_bsps(&away, active, &PositiveX(2)), BspMask::EMPTY, "the offset point outside as well");
    }

    #[test]
    fn halo2_origin_bsp_scenery_follows_its_bsp() {
        let mut p = placement(ObjectType::Scenery);
        p.origin_bsp = Some(1);
        let o = CreationOptions::default();
        assert_eq!(halo2_bsps(&p, BspMask::single(1), &o), Some(BspMask::single(1)));
        // The disagreeing case: another BSP.
        assert_eq!(halo2_bsps(&p, BspMask::single(0), &o), None);
        // Named: always created.
        p.name = Some(0);
        assert_eq!(halo2_bsps(&p, BspMask::single(0), &o), Some(BspMask::single(0)));
        // A biped with an origin BSP still follows the object.
        let mut b = placement(ObjectType::Biped);
        b.origin_bsp = Some(1);
        assert_eq!(halo2_bsps(&b, BspMask::single(0), &o), Some(BspMask::single(0)));
    }

    #[test]
    fn halo2_not_automatically_waits_for_the_option() {
        let mut p = placement(ObjectType::Biped);
        p.flags.not_automatically = true;
        assert_eq!(halo2_bsps(&p, BspMask::single(0), &CreationOptions::default()), None);
        let o = CreationOptions { not_automatically: true, game_mode: None };
        assert_eq!(halo2_bsps(&p, BspMask::single(0), &o), Some(BspMask::single(0)));
    }

    #[test]
    fn halo3_needs_an_active_bsp_unless_startup() {
        let p = placement(ObjectType::Crate);
        let o = CreationOptions::default();
        assert_eq!(halo3_bsps(&p, BspMask::single(2), &o, &InBsp(2), None), Some(BspMask::single(2)));
        // The disagreeing case: its BSP is not active.
        assert_eq!(halo3_bsps(&p, BspMask::single(0), &o, &InBsp(2), None), None);
        let mut s = placement(ObjectType::Crate);
        s.flags.startup = true;
        assert!(halo3_bsps(&s, BspMask::single(0), &o, &InBsp(2), None).is_some());
        // A live parent bypasses the test.
        assert!(halo3_bsps(&p, BspMask::single(0), &o, &InBsp(2), Some(BspMask::single(0))).is_some());
    }

    /// A query that puts the points with `z >= 0` in one BSP and touches
    /// nothing (open ground at z = 0).
    struct AboveGround(u8);
    impl BspPointQuery for AboveGround {
        fn bsps_touching_sphere(&self, _active: BspMask, _c: RealPoint3d, _r: f32) -> BspMask {
            BspMask::EMPTY
        }
        fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<u8> {
            (p.z >= 0.0 && active.contains(self.0)).then_some(self.0)
        }
    }

    /// Halo 3 Sapien tests the position before the bounding sphere (S
    /// `0x1409618B0`): riverworld's `respawn_point` (offset z −0.49, radius
    /// 0.45) stands on the ground with its sphere's centre below it and is
    /// created. Control: the same marker with its position under the ground
    /// too is not.
    #[test]
    fn halo3_position_in_a_bsp_creates_whatever_the_sphere() {
        let o = CreationOptions::default();
        let active = BspMask::single(0);
        let mut p = placement(ObjectType::Scenery);
        p.stored_can_attach = BspMask::single(0);
        p.bounds = Some((RealPoint3d { x: 0.0, y: 0.0, z: -0.49 }, 0.45));
        p.position.z = 0.1;
        assert!(position_bits(&p, active, &AboveGround(0)).is_empty(), "the sphere alone finds no BSP");
        assert_eq!(halo3_bsps(&p, active, &o, &AboveGround(0), None), Some(BspMask::single(0)));
        p.position.z = -0.1;
        assert_eq!(halo3_bsps(&p, active, &o, &AboveGround(0), None), None, "position and sphere both outside");
    }

    #[test]
    fn reach_never_placed_is_skipped_and_halo3_is_not() {
        let mut p = placement(ObjectType::Crate);
        p.flags.never_placed = true;
        let o = CreationOptions::default();
        assert_eq!(reach_bsps(LevelFamily::Reach, &p, BspMask::single(0), &o, &InBsp(0), None), None);
        assert!(halo3_bsps(&p, BspMask::single(0), &o, &InBsp(0), None).is_some());
    }

    /// Reach's zone-set pass (S `0x1410970B0`): created only when the flags
    /// meet the active BSPs, whatever the position.
    #[test]
    fn reach_placement_of_an_unloaded_bsp_is_not_created() {
        let o = CreationOptions::default();
        // Stored flags naming BSP 1 only; the zone set loads BSPs 0 and 3.
        let active = BspMask::single(0).with(3);
        let mut p = placement(ObjectType::EffectScenery);
        p.bsp_policy = BspPolicy::AlwaysPlaced;
        p.stored_can_attach = BspMask::single(1);
        assert_eq!(reach_bsps(LevelFamily::Reach, &p, active, &o, &InBsp(1), None), None);
        // Manual policy naming an unloaded BSP, its position in a loaded one.
        let mut m = placement(ObjectType::Scenery);
        m.bsp_policy = BspPolicy::ManualBspPlacement;
        m.manual_bsps = BspMask::single(1);
        assert_eq!(reach_bsps(LevelFamily::Reach, &m, active, &o, &InBsp(0), None), None);
        // The control: the same placements with a loaded BSP's bit.
        p.stored_can_attach = BspMask::single(3);
        assert_eq!(reach_bsps(LevelFamily::Reach, &p, active, &o, &InBsp(1), None), Some(BspMask::single(3)));
        m.manual_bsps = BspMask::single(0);
        assert_eq!(reach_bsps(LevelFamily::Reach, &m, active, &o, &InBsp(1), None), Some(BspMask::single(0)));
    }

    /// Reach's attach pass (S `0x14109B1A0`) adds the runtime policy's bits:
    /// a `default` static type its origin BSP; neither a type that follows
    /// the object nor `always placed` takes its `manual bsp flags`.
    #[test]
    fn reach_policy_bits_are_the_origin_bsp_not_the_manual_flags() {
        let o = CreationOptions::default();
        let active = BspMask::single(2);
        // Position in no loaded BSP (InBsp(7)), nothing stored.
        let mut s = placement(ObjectType::Scenery);
        s.origin_bsp = Some(2);
        assert_eq!(reach_bsps(LevelFamily::Reach, &s, active, &o, &InBsp(7), None), Some(BspMask::single(2)));
        // The disagreeing cases: a crate follows the object, so its origin
        // BSP adds nothing; `always placed` with manual flags adds nothing.
        let mut c = placement(ObjectType::Crate);
        c.origin_bsp = Some(2);
        assert_eq!(reach_bsps(LevelFamily::Reach, &c, active, &o, &InBsp(7), None), None);
        let mut a = placement(ObjectType::Scenery);
        a.bsp_policy = BspPolicy::AlwaysPlaced;
        a.manual_bsps = BspMask::single(2);
        assert_eq!(reach_bsps(LevelFamily::Reach, &a, active, &o, &InBsp(7), None), None);
    }

    #[test]
    fn halo4_manual_policy_uses_only_its_flags() {
        let mut p = placement(ObjectType::Scenery);
        p.bsp_policy = BspPolicy::ManualBspPlacement;
        p.manual_bsps = BspMask::single(3);
        let o = CreationOptions::default();
        assert_eq!(reach_bsps(LevelFamily::Halo4, &p, BspMask::single(3), &o, &InBsp(0), None), Some(BspMask::single(3)));
        // The disagreeing case: its position is in BSP 0, but manual policy
        // ignores the geometry.
        assert_eq!(reach_bsps(LevelFamily::Halo4, &p, BspMask::single(0), &o, &InBsp(0), None), None);
    }

    #[test]
    fn attach_gives_halo3_placements_their_bsp_and_skies_their_clusters() {
        use crate::scenario::scenario::{ObjectName, ParentRef, ScenarioModel};
        use crate::scenario::scenario_sky::ScenarioSky;
        let mut child = placement(ObjectType::Scenery);
        child.parent = Some(ParentRef { name: 0, parent_marker: String::new(), connection_marker: String::new() });
        let mut m = ScenarioModel {
            game: blam_tags::game::GameId::Halo3,
            family: LevelFamily::Halo3,
            path: String::new(),
            bsps: Vec::new(),
            zone_sets: Vec::new(),
            zone_set_pvs: Vec::new(),
            skies: vec![ScenarioSky { sky: None, name: Some(0), active_on_bsps: BspMask::single(5) }, ScenarioSky::default()],
            placements: vec![placement(ObjectType::Crate), child],
            object_names: vec![ObjectName { name: "main_sky".into(), placement: None }],
            device_groups: Vec::new(),
            decals: Vec::new(),
            decorators: Vec::new(),
            light_volumes: Vec::new(),
            cubemaps: Vec::new(),
            cluster_data: Vec::new(),
            atmosphere_palette: Vec::new(),
            camera_fx_palette: Vec::new(),
            weather_palette: Vec::new(),
            cutscene_flags: Vec::new(),
            structure_seams: None,
            lightmap: None,
            global_lighting: None,
            editor_folders: Vec::new(),
            merges: Default::default(),
            structure_meta: None,
        };
        // BSP 2 loads; its clusters name sky 0 only.
        object_placement_attach(&mut m, BspMask::single(2), &[(2, vec![Some(0), None])], &InBsp(2));
        assert_eq!(m.placements[0].stored_can_attach, BspMask::single(2));
        // Sky 0 gains BSP 2 and keeps 5; sky 1 is used by no cluster.
        assert_eq!(m.skies[0].active_on_bsps, BspMask::single(5).with(2));
        assert!(m.skies[1].active_on_bsps.is_empty());
        // The child parented to the sky follows the sky.
        assert_eq!(m.placements[1].stored_can_attach, BspMask::single(5).with(2));
        // The disagreeing case: a crate outside every loaded BSP gains nothing.
        let mut m2 = m.clone();
        m2.placements[0].stored_can_attach = BspMask::EMPTY;
        object_placement_attach(&mut m2, BspMask::single(2), &[], &InBsp(7));
        assert!(m2.placements[0].stored_can_attach.is_empty());
    }
}
