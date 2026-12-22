//! Objects created from the scenario's placements as Sapien creates them:
//! creation rules, BSP membership, devices at rest (Ares
//! `objects/object_placement.cpp`). Owned by package E-A.
//!
//! `not automatically` placements only under the option; BSP rules depend on
//! the game; palette NONE skipped; the editor path's multiplayer filter is
//! Sapien's own game (Reach on, [`SAPIEN_GAME`]); Halo CE creates every
//! placement with a valid palette entry.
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
//! - **Halo 3** (5-h3 §B2): `object_new_from_scenario_editor_mcc`
//!   (S `0x14095F890`): `not automatically` only under the option; the BSP
//!   test — `can attach to bsp flags` meets the active BSPs, and the
//!   placement's position (else its bounding centre) lies in an active BSP
//!   (S `0x1409618B0`) — bypassed for (`startup` and not `not
//!   automatically`) or a parent that exists; palette NONE skipped; no
//!   `never placed` test and no multiplayer filter. `can attach to bsp
//!   flags` is the tools' value: Sapien's `object_placement_attach`
//!   (S `0x14095D6F0` → T `0x140D27C30`) ORs in, per BSP loaded, the BSPs
//!   holding the bounding sphere and the policy's BSPs (origin or manual); a
//!   child takes its parent's flags plus its policy's BSPs.
//! - **ODST** (MCC Sapien): initial placement (`0x1409FB850`) places `startup`
//!   objects without the attachment-mask gate (`0x1409FCE90`), then ordinary
//!   objects whose `can attach to bsp flags` meet the active BSPs (`0x1409FA3D0`).
//!   Both passes skip `not automatically`; the placement-data builder
//!   (`0x1409FAD70`) rejects `never placed` and missing palette tags. The
//!   field-change handler (`0x1400CD7F0`) refreshes the edited rows through
//!   `0x1409FC4B0`, which separately checks location (`0x1409FE5B0`).
//!   The preview's optional manual placements use that location check and
//!   are considered after the automatic passes.
//!   The attach pass (`0x1409FE030` → `0x1409FDA20`) supplies the masks.
//! - **Reach and Halo 4** (5-reach §B2, 5-h4 §B.2): the shared code's editor
//!   branches. Global pass (`startup`, not `not automatically`) and zone-set
//!   pass (`can attach to bsp flags` meets the active BSPs), `pvs bound`
//!   placements ordinary, `never placed` and palette NONE skipped (X
//!   `0x82BD5388`, H4 X `0x84A5F0E8`), the multiplayer filter with
//!   Sapien's own game ([`SAPIEN_GAME`]). `can attach` recomputed (Reach `scenario_object_update_can_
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
//!
//! # Game-mode objects
//!
//! A level's game-mode objects (flag stands, hills, Halo 2 Anniversary's
//! Ricochet goals: `storm_mp_circle.crate` at Relic, labelled
//! `rico_ballspawn`) are ordinary placements whose `multiplayer data /
//! spawn flags` has `hide unless megalo required`. Map-variant palettes
//! create nothing: they are the Forge menu (2-reach §1.7). Every placement
//! passes `object_placement_allowed_by_game_engine` (H4 tag_test M
//! `0x140E289F0`, H2AMP Sapien S `0x141228FB0`, H4 Sapien S `0x141228420`,
//! Reach Sapien S `0x141096AD0`) when the game has a mode (campaign,
//! multiplayer or firefight); it tests, in order, `game engine symmetric
//! placement` against the variant's symmetry (not in sandbox), `game engine
//! flags` against the running engine's bit, and `hide unless megalo
//! required` by asking the engine.
//!
//! - **In a game** the engine's answer decides: a custom game's (megalo)
//!   variant asks for the labels its script uses, so the Ricochet goals
//!   exist only in Ricochet; the campaign engine outside the editor never
//!   asks (2-h4 §1.7). With no game type the shared `main_game_launch`
//!   (read in H2AMP Sapien, S `0x140550E70`) launches a level outside
//!   `levels\multi\` (every H2AMP map is under `levels\sway\`) as
//!   campaign, so none is created.
//! - **In Sapien** (`game_in_editor()`: true unless Sapien runs as
//!   `SAPIEN_NO_RENDER`, H2AMP S `0x1401650E0`, `0x1401414A0`) they are
//!   created. Halo 4 and H2AMP skip the megalo question in the editor
//!   (`!game_in_editor()` before the engine call); Reach asks the campaign
//!   engine, whose answer is `game_in_editor()` (S `0x14095E010`). Sapien
//!   opens a level as the game launches one (`CMainFrame::OnFileOpenScenario`
//!   → `main_game_launch`, Reach S `0x1404E76B0`, H2AMP S `0x140550E70`):
//!   campaign with the campaign variant (Reach `game_options_new` S
//!   `0x1404BFAA0`; H2AMP's starts with no mode, S `0x14052CC30`, and the
//!   launch picks campaign), switched only for firefight paths and, in
//!   H2AMP, `levels\multi\`. Halo 4 Sapien's launch was not read. The
//!   campaign variant reports a symmetric game (vtable +88 Reach S
//!   `0x14073E900`, +96 H2AMP S `0x14008CBF0`: `return 1`), so Sapien drops
//!   the `asymmetric` placements, and a placement whose `game engine flags`
//!   lack `campaign` (the item and shortcut gates pass: the base variant's
//!   defaults set all five bits, Reach S `0x1408A6850`). No editor test was
//!   found in the attachments update (H4 tag_test M `0x140E362A0`) nor among
//!   the 134 callers of H2AMP Sapien's `game_in_editor` (none references a
//!   sound string), so a created game-mode object keeps its attachments,
//!   `force always on` ones included; the looping-sound start itself was
//!   not traced.
//! - **Halo 3 and ODST**: Sapien's own creation has no multiplayer filter;
//!   the game filters only in a multiplayer game (Ares
//!   `object_placement_data_new_from_scenario_object`).

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::math::RealPoint3d;

use crate::cubemaps::cubemap::{ClusterCubemaps, ObjectCubemap, cluster_at, nearest_cluster_cubemap};
use crate::devices::devices::{DeviceAnimation, DeviceRest, device_rest};
use crate::game::game_time::STILL_TIME;
use crate::geometry::geometry_sampling::Sh9Light;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, compose, affine_inverse, frame, transform_point};
use crate::models::render_model_markers::skin_rows;
use crate::objects::light_locations::LightOwner;
use crate::objects::object_change_colors::{definition_change_colors, object_change_colors};
use crate::objects::object_definitions::{Halo3ObjectDefinition, Halo3ObjectModel, ObjectTables, VariantChild, VariantObject};
use crate::objects::object_types::{object_type_definitions, object_type_from_group_tag};
use blam_tags::game::GameId;
use crate::objects::object_functions::{DeviceRestValues, FunctionValues, halo3_rest_inputs, live::LiveObjects};
use crate::objects::object_rest_pose::stored_poses;
use crate::render::render_objects::{ObjectFade, object_fade, object_fades_from_itself};
use crate::render::render_objects_static_lighting::{Halo3ObjectLight, casts_lightmap_shadow};
use blam_tags::math::matrix_math::euler_basis;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;

use crate::physics::collisions::BspPointQuery;
use crate::scenario::scenario::{BspPolicy, ObjectIdSource, Placement, ScenarioModel, Symmetry};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::visibility::hidden_objects::HiddenObjects;
use blam_tags::game::GameFamily;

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
    /// No placement block.
    Garbage,
    /// No placement block.
    Projectile,
    /// Halo CE; no placement block.
    Placeholder,
}

impl ObjectType {
    /// `game`'s placeable object types in its engine's enum order
    /// ([`object_type_definitions`]): the order both creation passes walk
    /// them, each block in element order. Garbage, projectiles and Halo CE's
    /// placeholders have no placement block. Halo 3 has its own (terminal at
    /// 4, `0x180815160`, `ida_q_halo3_odst.md`); ODST's has the arg device at
    /// 4.
    pub fn creation_order(game: GameId) -> Vec<ObjectType> {
        object_type_definitions(game).iter().map(|d| d.object_type).filter(|kind| kind.is_placeable()).collect()
    }

    /// A type with a scenario placement block: not garbage, a projectile or a
    /// placeholder.
    pub fn is_placeable(self) -> bool {
        !matches!(self, ObjectType::Garbage | ObjectType::Projectile | ObjectType::Placeholder)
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

/// The game Sapien runs while it edits a Reach, Halo 4 or H2AMP level: the
/// campaign engine with the campaign variant, which reports a symmetric game,
/// and whose megalo question is answered yes in the editor (Reach S
/// `0x14095E010`; Halo 4 and H2AMP do not ask it there). Read in Reach and
/// H2AMP Sapien; Halo 4 Sapien's launch is not read and taken as theirs
/// `[inferred]`. See the module's "Game-mode objects".
pub const SAPIEN_GAME: GameModeFilter = GameModeFilter { engine: GameEngine::Campaign, symmetric: true, show_megalo_props: true };

/// The editor path's multiplayer filter: [`SAPIEN_GAME`] for Reach and the
/// Halo 4 family; none for the older games (Halo 3 and ODST Sapien create
/// without one).
fn sapien_game(family: GameFamily) -> Option<GameModeFilter> {
    matches!(family, GameFamily::Reach | GameFamily::Halo4).then_some(SAPIEN_GAME)
}

/// Sapien's creation options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreationOptions {
    /// Sapien's checkbox; off by default. For ODST this also includes
    /// placements eligible through the editor refresh.
    pub not_automatically: bool,
    /// A game of this mode instead of Sapien's own ([`SAPIEN_GAME`] for
    /// Reach on, nothing before).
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

    if m.family == GameFamily::Halo3 && m.game == GameId::Halo3Odst {
        let placements = m.placements.iter().enumerate();
        let startup = placements.clone().filter(|(_, p)| p.flags.startup && !p.flags.not_automatically);
        let zone = placements.clone().filter(|(_, p)| !p.flags.startup && !p.flags.not_automatically);
        // The editor walks rows of a block in ascending order
        // (0x1400CD5F0 → 0x1400CD760 → 0x1409FC4B0). A manual child
        // can use an already live parent, including one from either pass.
        let manual = placements.filter(|(_, p)| o.not_automatically && p.flags.not_automatically);

        for (i, p) in startup.chain(zone).chain(manual) {
            let parent = p.parent.as_ref().filter(|_| p.flags.not_automatically).and_then(|r| parent_bsps(m, r.name, active, &names));
            try_create(m, i, p, active, o, q, parent, &mut names, &mut created);
        }
    } else {
        let mut deferred = Vec::new();
        for (i, p) in m.placements.iter().enumerate() {
            if p.parent.is_some() && matches!(m.family, GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4) {
                deferred.push(i);
                continue;
            }
            try_create(m, i, p, active, o, q, None, &mut names, &mut created);
        }
        // Children after every pass, as `scenario_objects_synchronize_parent_
        // placement` attaches them (H3 G `0x180379874`, H4 X `0x84A65218`):
        // a live parent can lend its BSPs.
        for i in deferred {
            let p = &m.placements[i];
            let parent = p.parent.as_ref().and_then(|r| parent_bsps(m, r.name, active, &names));
            try_create(m, i, p, active, o, q, parent, &mut names, &mut created);
        }
    }
    // Name ownership follows the creation passes; consumers pick in placement order.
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
    if !allowed_by_creation_mode(m.family, p, o) {
        return;
    }
    let bsps = match m.family {
        GameFamily::Halo1 => Some(halo1_bsps(p, active, q)),
        GameFamily::Halo2 => halo2_bsps(p, active, o),
        GameFamily::Halo3 if m.game == GameId::Halo3Odst => odst_bsps(p, active, o, q, parent),
        GameFamily::Halo3 => halo3_bsps(p, active, o, q, parent),
        GameFamily::Reach | GameFamily::Halo4 => reach_bsps(m.family, p, active, o, q, parent),
    };
    let Some(bsps) = bsps else { return };
    if let Some(n) = p.name {
        names.insert(n, bsps);
    }
    created.push(CreatedObject { placement: i as u32, bsps, device_position: crate::devices::devices::device_position(m, p) });
}

fn allowed_by_creation_mode(family: GameFamily, p: &Placement, o: &CreationOptions) -> bool {
    o.game_mode.or_else(|| sapien_game(family)).is_none_or(|filter| allowed_by_game_mode(family, p, &filter))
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

/// The classic Halo 2 first creation pass (`0x8E5500`), independent of the
/// current BSP, with the same definition inputs as [`halo2_bsps`].
pub(crate) fn halo2_created_at_map_load(p: &Placement) -> bool {
    !p.flags.not_automatically && (p.kind.halo2_always_created() || p.name.is_some() || halo2_policy(p) != Halo2Policy::OriginBsp)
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
    let at_map_load = halo2_created_at_map_load(p);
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

/// The editor test that a placement stands in an active BSP
/// (`scenario_object_in_active_bsp`, H3 MCC Sapien `0x1409618B0`,
/// ODST MCC Sapien `0x1409FE5B0`): its
/// position in a leaf of an active BSP; failing that, its bounding-sphere
/// centre in one; failing that, the sphere touching an active BSP's
/// collision (`object_placement_find_initial_location` S `0x14095ECE0`).
/// The position comes first, so a marker whose sphere sits under the
/// ground (riverworld's `respawn_point`, offset z −0.49) still counts.
fn halo3_in_active_bsp(p: &Placement, active: BspMask, q: &dyn BspPointQuery) -> bool {
    q.bsp_containing(active, p.position).is_some() || !position_bits(p, active, q).is_empty()
}

/// Halo 3 (S `0x14095F890`): `can attach to bsp flags` meet the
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

/// ODST Sapien's startup and zone passes check `never placed` via the shared
/// placement-data builder. Zone creation uses the attachment mask; the
/// independent position test belongs to editor refresh.
fn odst_bsps(p: &Placement, active: BspMask, o: &CreationOptions, q: &dyn BspPointQuery, parent: Option<BspMask>) -> Option<BspMask> {
    if p.flags.never_placed || (p.flags.not_automatically && !o.not_automatically) {
        return None;
    }
    let bsps = odst_attachment(p, active, q);
    if p.flags.not_automatically {
        // Editor refresh: a live parent bypasses the mask gate but not the
        // separate location check at 0x1409FE5B0.
        return ((!bsps.is_empty() || parent.is_some()) && halo3_in_active_bsp(p, active, q)).then_some(bsps);
    }
    (p.flags.startup || !bsps.is_empty()).then_some(bsps)
}

fn odst_attachment(p: &Placement, active: BspMask, q: &dyn BspPointQuery) -> BspMask {
    let attach = if p.parent.is_some() {
        // The attach pass has already resolved the parent chain, including sky parents.
        p.stored_can_attach
    } else {
        halo3_attachment_flags(p, active, q)
    };
    BspMask(attach.0 & active.0)
}

/// Whether a field edit placed a new pose, kept the existing startup datum,
/// or left no object.
pub(crate) enum OdstRefreshResult {
    Placed(CreatedObject),
    KeptStartup,
    Absent,
}

/// Refresh one edited ODST placement. Sapien `0x1409FC4B0` tests location
/// even when the placement is automatic. A live parent (`0x1409FA390`) or
/// startup (`0x1409FD8E0`) bypasses the attachment gate, not the location
/// test. If location fails, an existing same-definition startup object
/// survives the refresh.
pub(crate) fn odst_refresh_placement(
    m: &ScenarioModel,
    level: &Level,
    placement: u32,
    same_live_definition: bool,
    names: &HashMap<u16, BspMask>,
    options: &CreationOptions,
) -> OdstRefreshResult {
    let p = &m.placements[placement as usize];
    if p.definition.is_none() || p.flags.never_placed || !allowed_by_creation_mode(m.family, p, options) {
        return OdstRefreshResult::Absent;
    }
    // The caller has released this row's own name, so a hit belongs to
    // another live row even if this row was already live before the edit.
    if p.name.is_some_and(|name| names.contains_key(&name)) {
        return OdstRefreshResult::Absent;
    }
    let active = level.active;
    let bsps = odst_attachment(p, active, &level.collision);
    let startup = p.flags.startup && !p.flags.not_automatically;
    let parent = p.parent.as_ref().and_then(|parent| parent_bsps(m, parent.name, active, names));
    let attached = !bsps.is_empty() && (!p.flags.not_automatically || options.not_automatically);
    if !(startup || parent.is_some() || attached) {
        return OdstRefreshResult::Absent;
    }
    if !halo3_in_active_bsp(p, active, &level.collision) {
        return if startup && same_live_definition { OdstRefreshResult::KeptStartup } else { OdstRefreshResult::Absent };
    }
    OdstRefreshResult::Placed(CreatedObject { placement, bsps, device_position: crate::devices::devices::device_position(m, p) })
}

/// The creation data for a placement already accepted by the editor.
pub(crate) fn odst_placement_record(m: &ScenarioModel, level: &Level, placement: u32) -> CreatedObject {
    let p = &m.placements[placement as usize];
    CreatedObject {
        placement,
        bsps: odst_attachment(p, level.active, &level.collision),
        device_position: crate::devices::devices::device_position(m, p),
    }
}

/// Reach and Halo 4: the shared code's global and zone-set passes in editor
/// mode.
fn reach_bsps(family: GameFamily, p: &Placement, active: BspMask, o: &CreationOptions, q: &dyn BspPointQuery, parent: Option<BspMask>) -> Option<BspMask> {
    if p.flags.never_placed {
        return None;
    }
    if p.flags.not_automatically && !o.not_automatically {
        return None;
    }
    let attach = match parent {
        // Reach: the parent's OR the child's policy bits (S `0x14109B1A0`).
        Some(parent) if family == GameFamily::Reach => BspMask(parent.0 | policy_bits(p).0),
        Some(parent) => BspMask(parent.0 | p.manual_bsps.0),
        None => match p.bsp_policy {
            BspPolicy::ManualBspPlacement => p.manual_bsps,
            _ => {
                let geometric = position_bits(p, active, q);
                let extra = if family == GameFamily::Reach {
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

/// A game mode's filter: the mode asked for, or Sapien's own game in the
/// editor path ([`SAPIEN_GAME`], Reach on).
///
/// - Halo CE vehicles (CE MCC `0x7FF250`): the engine's `allowed` bit; in a
///   default vehicle set, its `default` bit too.
/// - Halo 2 scenery (M `0x8E5620`): `valid multiplayer games` names the
///   engine, or none or all.
/// - Halo 3 on (H3 G `0x18037867C` steps 2–3; Reach X `0x82BD5B98`; H4 X
///   `0x84A5FA08`): symmetry outside Forge; `game engine flags`, when any,
///   name the engine. Halo 3 and ODST test the flags only for the engines
///   they list (Ares: a sandbox game falls to the switch's default), Reach
///   on test the running engine's bit, sandbox's included (Reach S
///   `0x141096AD0`, H4 M `0x140E289F0`). Reach and Halo 4 `hide unless
///   megalo required` hidden unless asked. Definition-level rules (`only
///   visible in editor`, the definition's own engine flags) need the
///   definitions and are not read.
pub fn allowed_by_game_mode(family: GameFamily, p: &Placement, f: &GameModeFilter) -> bool {
    let Some(mp) = &p.multiplayer else { return true };
    if family == GameFamily::Halo1 {
        return mp.engines.contains(&f.engine) && (mp.default_engines.is_empty() || mp.default_engines.contains(&f.engine));
    }
    if f.engine != GameEngine::Forge {
        match mp.symmetry {
            Symmetry::Symmetric if !f.symmetric => return false,
            Symmetry::Asymmetric if f.symmetric => return false,
            _ => {}
        }
    }
    let sandbox_unfiltered = f.engine == GameEngine::Forge && !matches!(family, GameFamily::Reach | GameFamily::Halo4);
    if !mp.engines.is_empty() && !sandbox_unfiltered && !mp.engines.contains(&f.engine) {
        return false;
    }
    if mp.hide_unless_megalo_required && !f.show_megalo_props {
        return false;
    }
    true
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
    if matches!(family, GameFamily::Halo1 | GameFamily::Halo2) {
        return;
    }
    // 1. Skies.
    for (k, sky) in m.skies.iter_mut().enumerate() {
        if family != GameFamily::Halo3 && !sky.active_on_bsps.is_empty() {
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
            GameFamily::Halo3 => halo3_attachment_flags(p, mask, q),
            _ => match p.bsp_policy {
                BspPolicy::ManualBspPlacement => p.manual_bsps,
                _ => {
                    let extra = if family == GameFamily::Reach { BspMask(p.stored_can_attach.0 | policy_bits(p).0) } else { policy_bits(p) };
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
        let own = if matches!(family, GameFamily::Halo3 | GameFamily::Reach) { policy_bits(p) } else { p.manual_bsps };
        m.placements[i].stored_can_attach = BspMask(own.0 | inherited.0);
    }
}

/// Attach an unparented placement to any newly loaded BSPs. Halo 3 Tool
/// `0x140D27C30`, ODST Sapien `0x1409FDA20`.
fn halo3_attachment_flags(p: &Placement, active: BspMask, q: &dyn BspPointQuery) -> BspMask {
    if p.stored_can_attach.0 & active.0 != active.0 {
        BspMask(p.stored_can_attach.0 | position_bits(p, active, q).0 | policy_bits(p).0)
    } else {
        p.stored_can_attach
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
        Some(r) if depth < 16 => {
            let inherited = parent_flags(m, r.name, depth + 1);
            if m.game == GameId::Halo3Odst {
                // ODST Sapien 0x140CF0E00 resolves the chain to the outermost
                // parent; 0x1409FE030 adds only the child's own policy bits.
                inherited
            } else {
                BspMask(inherited.0 | p.manual_bsps.0)
            }
        }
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

// ---------------------------------------------------------------------------
// The level's objects as created (Halo 3's pass; Reach and Halo 4 share it)
//
// For each created object (2-h3-placed §1.5, `object_placement_create`'s
// field application, H3 G `0x18037867C`), [`level_objects`] keeps what the
// game knows of it ([`LevelObject`]):
//
// - its world matrix from the placement's yaw, pitch and roll (G
//   `0x1800A1540` → `0x18011FCE8`, `euler_basis`) and `scale > 0 ? scale :
//   1`; a child is attached to its parent's marker (`object_attach_to_marker`,
//   G `0x180343FF8`);
// - its variant (`variant name`, else the definition's `default model
//   variant`, Ares `objects.cpp:3804`), resolved through the model's variant
//   inheritance to a permutation per render-model region;
// - its change colours (the placement's, else the definition's initial
//   permutations);
// - devices at rest: the position and power their groups give (§12);
// - its lighting: E-H's `Sh9Light`, a child taking its ultimate parent's
//   (`object_update_cached_render_lighting`, Ares
//   `render_objects_static_lighting.cpp:821`, G `0x18028B678`), packed as
//   `calculate_and_set_ravi_constants_internal` packs it (G `0x180298CC4`);
//   Halo 3 and ODST: its type's chocolate mountain minimum;
// - whether it casts a lightmap shadow (`render_object_has_lightmap_shadow`,
//   Ares `render_objects_static_lighting.cpp:645`, G `0x18028B22C`);
// - its dynamic cubemap: the nearest entry of the list of the cluster that
//   holds its bounding-sphere centre (Ares `cubemaps/cubemap_sample.cpp:68`,
//   G `sub_1802B6BC8`), blend 1 for a still view;
// - its fade as numbers ([`ObjectFade`]), by its ultimate parent's sphere
//   and model (`visibility_render_objects_compute_lod_transparency`, Ares
//   `visibility_render_objects.cpp:299`), from Reach on by its own;
// - its stored pose, where the game keeps it (`object_rest_pose`).
//
// Sound scenery draws nothing and gets no record (2-h3-placed §1.6). After
// the placed objects come their model variants' children
// (`object_create_children`, Ares `objects.cpp:6147`; the MP warthog's
// turret): each attached at its parent's marker, lit by its ultimate parent,
// listed in [`LevelObjects::variant_children`]. A unit's initial weapons
// (`unit_add_initial_weapons`) are not created.
//
// The list holds no renderer type: the renderer builds its instance table
// (region masks, fade ranges, scene instances and their attachments) from
// it.

/// A placement's world matrix: the placement's axes (`euler_basis`, H3 G
/// `0x1800A1540`: forward, left, up) scaled by `scale_or_one`, at its
/// position.
pub fn placement_transform(p: &Placement) -> [f32; 12] {
    frame(euler_basis(p.rotation), p.position.to_array(), p.scale_or_one())
}

/// One created object, drawn or not.
#[derive(Debug, Clone)]
pub struct LevelObject {
    /// Its `Level::objects` index; `u32::MAX` for an object no placement
    /// made (a model variant's child, a flock's boid).
    pub created: u32,
    /// Its placement's index; `u32::MAX` as for `created`.
    pub placement: u32,
    pub kind: ObjectType,
    /// An index into [`LevelObjects::definitions`].
    pub definition: Option<u32>,
    /// An index into [`LevelObjects::models`].
    pub model: Option<u32>,
    pub name: Option<String>,
    /// The variant asked for (empty for the model's base selection).
    pub variant: String,
    /// Per render-model region, the permutation it draws (`None`: the
    /// region draws nothing): the variant's choice
    /// ([`Halo3ObjectModel::region_permutations`]).
    pub permutations: Vec<Option<u16>>,
    pub change_colors: [[f32; 3]; 4],
    pub transform: [f32; 12],
    pub sphere: BoundingSphere,
    /// The parent object's index in [`LevelObjects::objects`].
    pub parent: Option<u32>,
    /// The ultimate parent (itself for a root).
    pub root: u32,
    pub bsps: BspMask,
    /// The cluster holding its bounding-sphere centre.
    pub cluster: Option<(u8, u16)>,
    pub device: Option<DeviceRest>,
    /// An index into [`LevelObjects::lights`].
    pub light: u32,
    /// Whether it casts a lightmap shadow (a root object only).
    pub casts_shadow: bool,
    pub cubemap: Option<ObjectCubemap>,
    /// By its ultimate parent's sphere and model, or its own
    /// ([`object_fades_from_itself`]).
    pub fade: ObjectFade,
    /// The pose stored with its placement, where the game keeps it
    /// ([`stored_pose_block`](crate::objects::object_rest_pose::stored_pose_block)): its
    /// skinning rows in object space (three a node); `None` draws the
    /// default pose.
    pub pose: Option<Arc<[[f32; 4]]>>,
}

/// What the level's objects need from other packages.
#[derive(Clone, Copy, Default)]
pub struct Halo3ObjectInputs<'a> {
    /// Per `Level::objects` index, E-H's sample (missing: the default sample).
    pub lighting: &'a [Sh9Light],
    /// Per `Level::bsps` index (position), its clusters' cubemap lists.
    pub cubemaps: &'a [Option<ClusterCubemaps>],
}

/// The level's objects: what the game knows of each object it created
/// (placed ones, then their model variants' children), with the
/// definitions, models and lights they index. The renderer builds its
/// instance table from it.
#[derive(Clone, Default)]
pub struct LevelObjects {
    pub objects: Vec<LevelObject>,
    pub definitions: Vec<Halo3ObjectDefinition>,
    pub models: Vec<Halo3ObjectModel>,
    pub lights: Vec<Halo3ObjectLight>,
    /// The objects model variants created, after the placed ones.
    pub variant_children: Vec<VariantChild>,
    pub warnings: Vec<String>,
    /// The objects the level's view leaves out, by index in
    /// [`Self::objects`]; a clone of the list shares them.
    pub hidden: HiddenObjects,
    /// Those whose functions move as the level plays.
    pub live: LiveObjects,
    /// Whether each fades from its own sphere, not its root object's
    /// ([`object_fades_from_itself`]).
    pub own_fades: bool,
}

/// Bytes of one light in [`LevelObjects::lighting_buffer`].
#[cfg(any(test, feature = "test-support"))]
pub const LIGHT_RECORD_BYTES: usize = 12 * 16;

impl LevelObjects {
    /// Every light, std430: the ten constants, `(dominant direction, 1)`
    /// and `(dominant intensity, 1)` (`set_object_dominant_light_direction_
    /// and_intensity`, G `0x180298F68`: registers 11 and 13).
    #[cfg(any(test, feature = "test-support"))]
    pub fn lighting_buffer(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.lights.len() * LIGHT_RECORD_BYTES);
        for light in &self.lights {
            let d = light.sample.dominant_direction;
            let i = light.sample.dominant_intensity;
            for v in light.constants.iter().chain([&[d[0], d[1], d[2], 1.0], &[i[0], i[1], i[2], 1.0]]) {
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        out
    }

    /// The definition of object `index`.
    pub fn definition_of(&self, index: usize) -> Option<&Halo3ObjectDefinition> {
        let d = self.objects.get(index)?.definition?;
        self.definitions.get(d as usize)
    }

    /// The `Level::objects` index of the placed object that object `index`
    /// came with: its own, or for one no placement made (a model variant's
    /// child) that of the object it was made with, up the chain of parents;
    /// `None` for a sky or a boid.
    pub fn created_with(&self, mut index: usize) -> Option<u32> {
        // Bounded, in case the parents form a loop.
        for _ in 0..self.objects.len() {
            let object = self.objects.get(index)?;
            if object.created != u32::MAX {
                return Some(object.created);
            }
            index = object.parent? as usize;
        }
        None
    }

    /// What a light attached to object `index` is located by where its own
    /// point is in no cluster: the object's ultimate parent's
    /// [`object_attached_sphere`](crate::objects::objects::object_attached_sphere)
    /// and position.
    pub fn light_owner(&self, index: usize) -> Option<LightOwner> {
        let root_index = self.objects.get(index)?.root;
        let root = self.objects.get(root_index as usize)?;
        let descendants = self.objects.iter().enumerate().filter(|&(at, object)| object.root == root_index && at != root_index as usize);
        let t = &root.transform;
        Some(LightOwner {
            sphere: crate::objects::objects::object_attached_sphere(&root.sphere, descendants.map(|(_, object)| object.sphere)),
            position: [t[9], t[10], t[11]],
        })
    }

    /// The render model instance placements object `index`'s variant's
    /// instance group chooses ([`Halo3ObjectDefinition::variant_instances`]),
    /// as `model_select_initial_instances` sets the object's bitfield at its
    /// creation (`ida_q4_reach_imposters.md` §B): a NONE group all, no
    /// variant none; a `choose one` group rolled by member probability as
    /// the game rolls it, from a fixed stand-in seed rather than the game's
    /// clock-seeded local seed, so every object of a variant shows the same
    /// choice (`ida_q5_instance_choice.md`).
    pub fn chosen_instances(&self, index: usize) -> u128 {
        let Some(object) = self.objects.get(index) else { return 0 };
        self.definition_of(index).and_then(|d| d.variant_instances.get(d.variant_index(&object.variant)?).copied()).unwrap_or(0)
    }

    /// What object `index`'s placement gives its functions at rest
    /// ([`halo3_rest_inputs`]): its index for the handle, its variant, its
    /// device state.
    pub fn rest_inputs(&self, index: usize) -> FunctionValues {
        let Some(object) = self.objects.get(index) else { return FunctionValues::new() };
        // The shared rest variant (`object_functions::rest_variant`).
        let variant = self.definition_of(index).and_then(|d| crate::objects::object_functions::rest_variant(d, &object.variant));
        let device = object.device.map(|d| DeviceRestValues { position: d.position, power: d.power });
        halo3_rest_inputs(index as u32, variant, device)
    }

    /// `object_get_function_value` of `name` for object `index` at rest,
    /// `time` seconds in (Ares `objects.cpp:4022`, MCC `halo3.dll`
    /// `sub_1803463B0`): `""` and `one` 1 and on, `zero` 0, else its
    /// definition's functions with Halo 3's exporters
    /// ([`ObjectFunctions::at_rest`](crate::objects::object_functions::ObjectFunctions::at_rest)); a model variant's child (created with
    /// its parent) asks the parent for a name it does not answer itself, one
    /// its own functions read too; an object whose definition has no
    /// function block reads only the constants. What moves on its own
    /// ([`Self::live`]: a periodic function, a turning gear, loose
    /// equipment) reads as it is at `time`. The value and whether it is on.
    pub fn function_at_rest(&self, index: usize, name: &str, time: f32) -> (f32, bool) {
        self.function_up(index, name, time, 0)
    }

    /// [`Self::function_at_rest`] as the level plays, `clock` seconds on its
    /// clock: 0 is a still view's moment.
    pub fn function_at(&self, index: usize, name: &str, clock: f32) -> (f32, bool) {
        match self.live.get(index) {
            Some(live) => live.value_at(name, clock),
            None => self.function_at_rest(index, name, STILL_TIME),
        }
    }

    /// [`Self::function_values_at_rest`] as the level plays, `clock` seconds
    /// on its clock.
    pub fn function_values_at(&self, index: usize, extra: &[String], clock: f32) -> FunctionValues {
        match self.live.get(index) {
            Some(live) => live.values_with(extra, clock),
            None => self.function_values_at_rest(index, extra, STILL_TIME),
        }
    }

    /// The table with its [`Self::live`] functions found, no gear turning
    /// yet.
    fn with_live(mut self) -> Self {
        self.find_live(&[]);
        self
    }

    /// Find [`Self::live`] again, the gears turning as `turning` has them
    /// (by object index).
    pub fn find_live(&mut self, turning: &[Option<Arc<DeviceAnimation>>]) {
        self.live = LiveObjects::of(self, turning);
    }

    /// The object whose model variant made object `index`, for a variant's
    /// child: what it asks for a function it does not answer.
    pub fn variant_parent(&self, index: usize) -> Option<usize> {
        self.variant_children.iter().find(|c| c.object as usize == index).map(|c| c.parent as usize)
    }

    /// [`Self::function_at_rest`], `depth` parents up from the object first
    /// asked: a child of a child asks on up (the shared
    /// [`rest_value`](crate::objects::object_functions::rest_value)), capped
    /// as the children are.
    fn function_up(&self, index: usize, name: &str, time: f32, depth: usize) -> (f32, bool) {
        use crate::objects::object_functions::{DEEPEST_REST_PARENT, ParentValue, rest_value};
        if depth >= DEEPEST_REST_PARENT {
            return (0.0, false);
        }
        if let Some(live) = self.live.get(index) {
            return live.value_at(name, time - STILL_TIME);
        }
        let functions = self.definition_of(index).and_then(|d| d.functions.as_deref());
        let parent = self.variant_parent(index);
        let ask = |name: &str| parent.map_or((0.0, false), |parent| self.function_up(parent, name, time, depth + 1));
        let parent_value: Option<ParentValue<'_>> = if parent.is_some() { Some(&ask) } else { None };
        rest_value(functions, name, || self.rest_inputs(index), time, index as u32, parent_value)
    }

    /// Every name object `index`'s functions make or read, and `extra`, at
    /// rest, as its attachments' systems read them by name; a model
    /// variant's child takes its parent's for the names it does not answer.
    pub fn function_values_at_rest(&self, index: usize, extra: &[String], time: f32) -> FunctionValues {
        use crate::objects::object_functions::ParentValue;
        let mut values = if let Some(live) = self.live.get(index) {
            FunctionValues::clone(&live.values_at(time - STILL_TIME))
        } else {
            let parent = self.variant_parent(index);
            let ask = |name: &str| parent.map_or((0.0, false), |parent| self.function_at_rest(parent, name, time));
            let parent_value: Option<ParentValue<'_>> = if parent.is_some() { Some(&ask) } else { None };
            self.definition_of(index)
                .and_then(|d| d.functions.as_deref())
                .map(|f| f.values_at_rest_under(&self.rest_inputs(index), &[], time, index as u32, parent_value))
                .unwrap_or_default()
        };
        for name in extra {
            values.insert(name.clone(), self.function_at_rest(index, name, time).0);
        }
        values
    }

    /// The world frame of marker `name` of object `index` (none when the
    /// model has no such marker).
    pub fn marker_frame(&self, index: usize, name: &str) -> Option<[f32; 12]> {
        marker_world(&self.objects, &self.models, index, name)
    }

    /// Marker `name` of object `index` in the object's own space, as
    /// [`Self::marker_frame`] finds it.
    pub fn marker_local(&self, index: usize, name: &str) -> Option<[f32; 12]> {
        marker_local(&self.objects, &self.models, index, name)
    }

    /// Object `index`'s space to the world's.
    pub fn transform(&self, index: usize) -> Option<[f32; 12]> {
        self.objects.get(index).map(|object| object.transform)
    }
}

fn marker_world(objects: &[LevelObject], models: &[Halo3ObjectModel], index: usize, name: &str) -> Option<[f32; 12]> {
    let local = marker_local(objects, models, index, name)?;
    Some(compose(&objects.get(index)?.transform, &local))
}

/// Marker `name` of object `index` in its own space: the model's, or with no
/// model the origin for an empty name.
fn marker_local(objects: &[LevelObject], models: &[Halo3ObjectModel], index: usize, name: &str) -> Option<[f32; 12]> {
    let object = objects.get(index)?;
    match object.model.and_then(|m| models.get(m as usize)) {
        Some(model) => model.marker(name, &object.permutations),
        None => name.is_empty().then_some(IDENTITY_TRANSFORM),
    }
}

/// The ultimate parent of object `index` (at most 16 links, as a cycle
/// would otherwise never end).
fn ultimate_parent(objects: &[LevelObject], index: usize) -> usize {
    let mut root = index;
    for _ in 0..16 {
        match objects[root].parent {
            Some(parent) if parent as usize != root => root = parent as usize,
            _ => break,
        }
    }
    root
}

/// A world sphere from a definition's bounds under `transform`.
pub fn world_sphere(transform: &[f32; 12], definition: Option<&Halo3ObjectDefinition>) -> BoundingSphere {
    let (offset, radius) = definition.map_or(([0.0; 3], 0.0), |d| (d.bounding_offset, d.bounding_radius));
    let scale = blam_tags::math::matrix_math::max_axis_scale(transform);
    BoundingSphere { center: transform_point(transform, offset), radius: radius * scale }
}

/// Every object Sapien creates in `level`.
pub fn level_objects(level: &Level, inputs: &Halo3ObjectInputs<'_>, p: &BackendTags) -> LevelObjects {
    build_objects(ObjectsLevel::of(level), inputs, p, ObjectTables::default(), None)
}

/// [`level_objects`] reading definitions and models from `cache` first
/// (the loaded table): the objects-layer rebuild. The same records; a tag
/// `cache` holds keeps its index.
pub fn level_objects_cached(level: &Level, inputs: &Halo3ObjectInputs<'_>, cache: &LevelObjects, p: &BackendTags) -> LevelObjects {
    build_objects(ObjectsLevel::of(level), inputs, p, ObjectTables::seeded(cache), None)
}

/// The level the object pass reads: a loaded level as it loaded, or its
/// placements and creation as an edited document gives them (the editor's
/// single-object rebuild, [`single_object`]), over the loaded BSPs,
/// collision, skies and selection, which a placement edit leaves alone.
#[derive(Clone, Copy)]
pub struct ObjectsLevel<'a> {
    pub level: &'a Level,
    /// `level.scenario`, or the edited one (the same scenario: its skies,
    /// names and device groups are the loaded ones).
    pub scenario: &'a ScenarioModel,
    /// `level.objects`, or the creation over the edited scenario.
    pub objects: &'a [crate::objects::object_placement::CreatedObject],
}

impl<'a> ObjectsLevel<'a> {
    /// `level` as it loaded.
    pub fn of(level: &'a Level) -> Self {
        Self { level, scenario: &level.scenario, objects: &level.objects }
    }
}

/// The placement pass of [`level_objects`], with `tables` as the
/// definitions and models already read, over the created objects `keep`
/// marks (by `Level::objects` index; `None`: every one). The single-object
/// build ([`single_object`]) runs this same pass over its subset, so
/// the two cannot drift.
fn build_objects(edited: ObjectsLevel<'_>, inputs: &Halo3ObjectInputs<'_>, p: &BackendTags, mut tables: ObjectTables, keep: Option<&[bool]>) -> LevelObjects {
    let (level, m) = (edited.level, edited.scenario);
    let mut objects: Vec<LevelObject> = Vec::new();
    // Placement name → object index, for parents.
    let mut named: HashMap<u16, u32> = HashMap::new();
    let mut parents: Vec<Option<(u16, String, String)>> = Vec::new();

    for (created_index, created) in edited.objects.iter().enumerate() {
        if keep.is_some_and(|keep| !keep.get(created_index).copied().unwrap_or(false)) {
            continue;
        }
        let Some(placement) = m.placements.get(created.placement as usize) else { continue };
        if placement.kind == ObjectType::SoundScenery {
            continue;
        }
        let definition = placement.definition.as_ref().and_then(|r| tables.definition(p, r));
        let def = definition.and_then(|d| tables.definitions.get(d as usize));
        let model = def.and_then(|d| d.model);
        let variant_name = placement.variant.clone().filter(|v| !v.is_empty()).or_else(|| def.map(|d| d.default_variant.clone())).unwrap_or_default();
        let variant = def.and_then(|d| d.variant(&variant_name));
        let permutations = model.and_then(|i| tables.models.get(i as usize)).map(|mo| mo.region_permutations(variant)).unwrap_or_default();
        let change_colors = object_change_colors(placement, def, &def.map(|d| d.variant_name(&variant_name)).unwrap_or_default());
        let index = objects.len() as u32;
        if let Some(name) = placement.name {
            named.insert(name, index);
        }
        parents.push(placement.parent.as_ref().map(|r| (r.name, r.parent_marker.clone(), r.connection_marker.clone())));
        let transform = placement_transform(placement);
        objects.push(LevelObject {
            created: created_index as u32,
            placement: created.placement,
            kind: placement.kind,
            definition,
            model,
            name: placement.name.and_then(|n| m.object_names.get(usize::from(n))).map(|n| n.name.clone()),
            variant: variant_name,
            permutations,
            change_colors,
            transform,
            sphere: world_sphere(&transform, def),
            parent: None,
            root: index,
            bsps: created.bsps,
            cluster: None,
            device: device_rest(m, placement, created.device_position),
            light: 0,
            casts_shadow: false,
            cubemap: None,
            fade: ObjectFade::None,
            pose: None,
        });
    }

    // Parents: attach children at the parent's marker, in as many passes as
    // the deepest chain needs (a child may come before its parent).
    for (index, parent) in parents.iter().enumerate() {
        if let Some((name, _, _)) = parent
            && let Some(&p_index) = named.get(name)
            && p_index as usize != index
        {
            objects[index].parent = Some(p_index);
        }
    }
    let sky_parents = sky_parent_frames(level, &parents, &named, &mut tables, p);
    let mut placed = vec![false; objects.len()];
    for _pass in 0..8 {
        let mut progressed = false;
        let waiting: Vec<usize> = (0..objects.len()).filter(|&i| !placed[i]).collect();
        for index in waiting {
            let attach = match (&parents[index], objects[index].parent) {
                (Some((_, parent_marker, _)), Some(parent)) => {
                    if !placed[parent as usize] {
                        continue;
                    }
                    // A marker the parent lacks: the parent's origin.
                    marker_world(&objects, &tables.models, parent as usize, parent_marker).or(Some(objects[parent as usize].transform))
                }
                (Some((name, marker, _)), None) => sky_parents.get(&(*name, marker.clone())).copied(),
                _ => None,
            };
            if let Some(at) = attach {
                let connection = parents[index].as_ref().map_or("", |(_, _, c)| c.as_str());
                let object = &objects[index];
                let own = object
                    .model
                    .and_then(|mo| tables.models.get(mo as usize))
                    .and_then(|mo| mo.marker(connection, &object.permutations))
                    .unwrap_or(IDENTITY_TRANSFORM);
                let scale = m.placements[object.placement as usize].scale_or_one();
                let scale = frame([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3], scale);
                // The child's connection marker onto the parent's marker.
                let transform = compose(&compose(&at, &affine_inverse(&own)), &scale);
                let sphere = world_sphere(&transform, object.definition.and_then(|d| tables.definitions.get(d as usize)));
                objects[index].transform = transform;
                objects[index].sphere = sphere;
            }
            placed[index] = true;
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    for (index, done) in placed.iter().enumerate() {
        if !done {
            tables.warnings.push(format!("object {index}: its parent chain did not resolve; placed as stored"));
        }
    }

    stored_poses(m, &mut objects, &tables.definitions, &tables.models, p, &mut tables.warnings);
    crate_physics_spheres(&mut objects, &tables.definitions, &tables.models, &mut tables.warnings);

    let variant_children = create_variant_children(&mut objects, &mut tables, p);

    // Roots, lighting, shadows, fade, cluster, cubemap.
    let roots: Vec<usize> = (0..objects.len()).map(|i| ultimate_parent(&objects, i)).collect();
    let root_info: Vec<(u32, Option<u32>)> = roots.iter().map(|&r| (objects[r].created, objects[r].definition)).collect();
    let mut lights = Vec::with_capacity(objects.len());
    let root_spheres: Vec<BoundingSphere> = roots.iter().map(|&r| objects[r].sphere).collect();
    // Halo 3 and ODST: each object's type's chocolate mountain minimum
    // (Reach lights its objects through its own path).
    let mountain = matches!(m.game, blam_tags::game::GameId::Halo3 | blam_tags::game::GameId::Halo3Odst)
        .then(|| crate::render::chocolate_mountain_definitions::chocolate_mountain_load(p, level, &mut tables.warnings))
        .flatten();
    for (index, object) in objects.iter_mut().enumerate() {
        let (root_created, root_definition) = root_info[index];
        object.root = roots[index] as u32;
        let sample = inputs.lighting.get(root_created as usize).copied().unwrap_or_else(Sh9Light::default_sample);
        object.light = lights.len() as u32;
        let mut light = Halo3ObjectLight::new(sample);
        light.mountain_min_luminance = mountain.as_ref().and_then(|c| c.for_type(m.game, object.kind)).map_or(0.0, |d| d.min_luminance);
        lights.push(light);
        let def = object.definition.and_then(|d| tables.definitions.get(d as usize));
        object.casts_shadow =
            object.parent.is_none() && def.is_some_and(|d| casts_lightmap_shadow(object.kind, d.lightmap_shadow_mode, d.does_not_cast_shadow));
        let root_def = root_definition.and_then(|d| tables.definitions.get(d as usize));
        object.fade = placed_object_fade(m.game, (&object.sphere, def), (&root_spheres[index], root_def));
        // Its own model's detail distances cull its own parts (Reach).
        object.fade = crate::render::render_objects_reach::with_reach_details(object.fade, def.and_then(|d| d.reach_lod.as_ref()));
        let center = object.sphere.center;
        if let Some((bsp, cluster)) = cluster_at(level, center) {
            object.cluster = Some((bsp, cluster));
            let lists = level.bsps.iter().position(|b| b.index == bsp).and_then(|i| inputs.cubemaps.get(i)).and_then(Option::as_ref);
            if let Some((bitmap_index, scenario_cubemap)) = lists.and_then(|l| nearest_cluster_cubemap(l, cluster, center)) {
                object.cubemap = Some(ObjectCubemap { bsp, cluster, bitmap_index, scenario_cubemap });
            }
        }
    }

    LevelObjects {
        objects,
        definitions: tables.definitions,
        models: tables.models,
        lights,
        variant_children,
        warnings: tables.warnings,
        own_fades: object_fades_from_itself(m.game),
        ..LevelObjects::default()
    }
    .with_live()
}

/// An object's fade, from the sphere and definition `game` measures it by
/// ([`object_fades_from_itself`]): its `own`, or its `root` object's.
fn placed_object_fade(game: GameId, own: (&BoundingSphere, Option<&Halo3ObjectDefinition>), root: (&BoundingSphere, Option<&Halo3ObjectDefinition>)) -> ObjectFade {
    let (sphere, definition) = if object_fades_from_itself(game) { own } else { root };
    definition.map_or(ObjectFade::Halo3 { root: *sphere, begin: 0.0, disappear: 0.0 }, |d| object_fade(d.fade, d.reach_fade, game, sphere))
}

/// A 3×4 row-major matrix as a column-major affine one.
fn rows_to_columns(r: [[f32; 4]; 3]) -> [f32; 12] {
    [r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1], r[0][2], r[1][2], r[2][2], r[0][3], r[1][3], r[2][3]]
}

/// A column-major affine matrix as an `hkTransform` (scale dropped).
fn hk_transform(m: &[f32; 12]) -> crate::physics::havok_broadphase_halo3::HkTransform {
    crate::physics::havok_broadphase_halo3::HkTransform::from_scaled_columns(m)
}

/// Each crate whose definition stores no radius and whose Havok component
/// holds more than one rigid body takes the physics bounding sphere
/// (`object_compute_bounding_sphere_recursive` S `0x140946F90` →
/// `calculate_physics_bounding_sphere` S `0x1404E6AF0`; blam-sim
/// `physics::havok_broadphase_halo3`). The bodies stand at the object's node
/// matrices as placed (its stored pose, else the render model's default),
/// `object node i` = physics node `i` (`s_physics_model_instance::
/// get_node_matrix` G `0x180482DC0`; the model postprocess requires the
/// physics nodes to match the model's).
///
/// The mapping (G `0x180402480`, `0x1804029F0`): a physics-model body counts
/// when its region is the physics region of a model region (by name: the
/// model postprocess, tool `0x140A7C300`; the model's runtime regions are the
/// render model's) whose drawn permutation's physics permutation is the
/// body's ([`model_physics_permutations`]: same name, else the sorted
/// neighbour, else `wildcard`). `[divergence]` Where the pick rests on sort
/// records `0x140A7AE40` never writes (the game reads stack memory: no
/// defined value), the object keeps its definition's sphere, noted.
///
/// `[divergence]` Sapien steps physics while its window is active
/// (`game_tick` S `0x140427520` → `havok_update` S `0x140447980`). A crate
/// placed `create at rest` sits in an island made inactive at load
/// (`havok_set_initial_simulation_island_activity` G `0x1802D59B0`) and keeps
/// the boxes it was added with: this value. One placed without it simulates
/// (gravity, constraints) and its boxes move; it gets this placed-pose value,
/// the game's before its first step.
fn crate_physics_spheres(objects: &mut [LevelObject], definitions: &[Halo3ObjectDefinition], models: &[Halo3ObjectModel], warnings: &mut Vec<String>) {
    use crate::physics::havok_broadphase_halo3::{AxisSweep, HALO3_SAPIEN_TICK_RATE, PhysicsPermutation, halo3_world_collision_tolerance, havok_bodies, havok_body_shape, model_physics_permutations, physics_bounding_sphere};
    for object in objects.iter_mut() {
        if object.kind != ObjectType::Crate {
            continue;
        }
        let Some(definition) = object.definition.and_then(|d| definitions.get(d as usize)) else { continue };
        let Some(crate_physics) = definition.crate_physics.as_deref() else { continue };
        let physics = &crate_physics.model;
        let Some(model) = object.model.and_then(|m| models.get(m as usize)) else { continue };
        // Each physics region's drawn physics permutation (the model
        // postprocess's mapping for the model region of its name).
        let mut drawn_physics: Vec<Option<usize>> = Vec::with_capacity(physics.regions.len());
        let mut undefined = None;
        for (k, (physics_region, physics_permutations)) in physics.regions.iter().enumerate() {
            let Some(r) = model.regions.iter().position(|(name, _)| name == physics_region) else {
                drawn_physics.push(None);
                continue;
            };
            let Some(drawn) = object.permutations.get(r).copied().flatten().map(usize::from) else {
                drawn_physics.push(None);
                continue;
            };
            let variant = crate_physics.first_variant.get(k).and_then(|(_, v)| v.as_deref());
            let mapping = model_physics_permutations(&model.regions[r].1, variant, physics_permutations);
            drawn_physics.push(match mapping.get(drawn) {
                Some(PhysicsPermutation::Index(p)) => Some(*p),
                Some(PhysicsPermutation::Undefined) => {
                    undefined = Some(k);
                    None
                }
                _ => None,
            });
        }
        if let Some(region) = undefined {
            warnings.push(format!(
                "crate {}: its drawn permutation of region `{}` has no physics permutation of its name and the game picks one by sort records it never writes (stack memory); the definition's sphere stands",
                definition.tag.path, physics.regions[region].0
            ));
            continue;
        }
        let mapped = |b: usize| -> bool {
            let body = &physics.rigid_bodies[b];
            usize::try_from(body.region).ok().and_then(|r| drawn_physics.get(r)).copied().flatten().is_some_and(|p| p as i16 == body.permutation)
        };
        let bodies = havok_bodies(physics, mapped);
        if bodies.len() <= 1 {
            continue;
        }
        let nodes = &model.nodes;
        let rows: Vec<[f32; 4]> = match &object.pose {
            Some(pose) if pose.len() == nodes.len() * 3 => pose.to_vec(),
            _ => skin_rows(nodes, |_, node| {
                let [i, j, k, w] = node.bind_rotation;
                let [x, y, z] = node.bind_translation;
                (blam_tags::math::RealQuaternion { i, j, k, w }, blam_tags::math::RealVector3d { i: x, j: y, k: z }, 1.0)
            }),
        };
        let inverse_bind = |n: usize| nodes.get(n).map(|node| rows_to_columns(node.inverse_bind));
        let node_world = |n: i16| -> Option<[f32; 12]> {
            if n < 0 {
                return Some(object.transform);
            }
            let n = n as usize;
            let skin = rows_to_columns([*rows.get(3 * n)?, *rows.get(3 * n + 1)?, *rows.get(3 * n + 2)?]);
            Some(compose(&object.transform, &compose(&skin, &affine_inverse(&inverse_bind(n)?))))
        };
        let mut placed = Vec::with_capacity(bodies.len());
        for body in &bodies {
            let first = &physics.rigid_bodies[body[0]];
            let shape = havok_body_shape(
                physics,
                body,
                |n| usize::try_from(n).ok().and_then(inverse_bind).map(|m| hk_transform(&affine_inverse(&m))),
                |n| usize::try_from(n).ok().and_then(inverse_bind).map(|m| hk_transform(&m)),
            );
            let (Some(shape), Some(world)) = (shape, node_world(first.node)) else {
                placed.clear();
                break;
            };
            let pad = body.iter().map(|&b| physics.rigid_bodies[b].bounding_sphere_pad).fold(0.0f32, f32::max);
            placed.push((shape, hk_transform(&world), pad));
        }
        if let Some((center, radius)) = physics_bounding_sphere(&placed, halo3_world_collision_tolerance(HALO3_SAPIEN_TICK_RATE), &AxisSweep::halo3()) {
            object.sphere = BoundingSphere { center, radius };
        }
    }
}

/// How deep model variant children nest before creation stops (a variant
/// naming its own object would otherwise never end).
const MAX_VARIANT_CHILD_DEPTH: u8 = 4;

/// Every object's model variant children, appended to `objects`
/// (`object_create_children`, Ares `objects.cpp:6147`, which `object_new`
/// runs through `object_type_create_children` for every new object, its
/// children included): for each element of the object's variant's
/// `objects` with a `child object`, a child of that definition, its
/// `child variant name` (empty: the child's default variant), placed at the
/// object's origin and attached by its `child marker` to the object's
/// `parent marker` (`object_attach_to_marker`; a marker the parent lacks:
/// its origin, as placed children are). The H3 MP warthog's `default`
/// variant makes its chaingun turret this way. No variant (the model lacks
/// the name): no children. A predicted multiplayer client skips the
/// children the host makes; Sapien and a host make them all.
fn create_variant_children(objects: &mut Vec<LevelObject>, tables: &mut ObjectTables, p: &BackendTags) -> Vec<VariantChild> {
    let mut out = Vec::new();
    let mut depth = vec![0u8; objects.len()];
    let mut parent = 0;
    while parent < objects.len() {
        let index = parent;
        parent += 1;
        if depth[index] >= MAX_VARIANT_CHILD_DEPTH {
            continue;
        }
        let wanted: Vec<VariantObject> = match objects[index].definition.and_then(|d| tables.definitions.get(d as usize)) {
            Some(def) => def.variant_children(&objects[index].variant).to_vec(),
            None => continue,
        };
        for (element, child) in wanted.iter().enumerate() {
            let Some(kind) = child.child.group.and_then(|tag| object_type_from_group_tag(p.game(), tag.to_be_bytes())) else {
                tables.warnings.push(format!("object {index}: variant child {} {} is no object", p.group_name(&child.child), child.child.path));
                continue;
            };
            let definition = tables.definition(p, &child.child);
            let def = definition.and_then(|d| tables.definitions.get(d as usize));
            let model = def.and_then(|d| d.model);
            let variant_name = if child.child_variant.is_empty() { def.map(|d| d.default_variant.clone()).unwrap_or_default() } else { child.child_variant.clone() };
            let variant = def.and_then(|d| d.variant(&variant_name));
            let model_data = model.and_then(|i| tables.models.get(i as usize));
            let permutations = model_data.map(|mo| mo.region_permutations(variant)).unwrap_or_default();
            let at = marker_world(objects.as_slice(), &tables.models, index, &child.parent_marker).unwrap_or(objects[index].transform);
            let own = model_data.and_then(|mo| mo.marker(&child.child_marker, &permutations)).unwrap_or(IDENTITY_TRANSFORM);
            let transform = compose(&at, &affine_inverse(&own));
            let bsps = objects[index].bsps;
            let object = objects.len() as u32;
            objects.push(LevelObject {
                created: u32::MAX,
                placement: u32::MAX,
                kind,
                definition,
                model,
                name: None,
                // A variant child's relative position (at its parent's marker)
                // is not kept here: its colours take the unseeded pick.
                change_colors: definition_change_colors(def, &def.map(|d| d.variant_name(&variant_name)).unwrap_or_default(), None),
                variant: variant_name,
                permutations,
                transform,
                sphere: world_sphere(&transform, def),
                parent: Some(index as u32),
                root: object,
                bsps,
                cluster: None,
                device: None,
                light: 0,
                casts_shadow: false,
                cubemap: None,
                fade: ObjectFade::None,
                pose: None,
            });
            depth.push(depth[index] + 1);
            out.push(VariantChild { object, parent: index as u32, variant_object: element as u16 });
        }
    }
    out
}

/// For children whose parent is a sky (H3 `020_base` parents
/// `ark_closed_base` to `main_sky`): the sky object's marker frames, the sky
/// at the origin, scale 1 (2-h3-placed §1.7; skies are drawn by the level
/// frame, not here).
fn sky_parent_frames(
    level: &Level,
    parents: &[Option<(u16, String, String)>],
    named: &HashMap<u16, u32>,
    tables: &mut ObjectTables,
    p: &BackendTags,
) -> HashMap<(u16, String), [f32; 12]> {
    // Keyed by sky name and marker: one sky parents several children at
    // different markers (Standoff's dishes at `dish_00`, `dish_01`,
    // `dish_03`).
    let mut out = HashMap::new();
    for (name, marker, _) in parents.iter().flatten() {
        let key = (*name, marker.clone());
        if named.contains_key(name) || out.contains_key(&key) {
            continue;
        }
        let Some(sky) = level.scenario.skies.iter().find(|s| s.name == Some(*name)) else { continue };
        let Some(definition) = sky.sky.as_ref().and_then(|r| tables.definition(p, r)) else { continue };
        let def = &tables.definitions[definition as usize];
        let variant = def.variant("");
        let at = def
            .model
            .and_then(|mo| tables.models.get(mo as usize))
            .and_then(|mo| mo.marker(marker, &mo.region_permutations(variant)))
            .unwrap_or(IDENTITY_TRANSFORM);
        out.insert(key, at);
    }
    out
}

// ---------------------------------------------------------------------------
// One placement's objects alone (the editor's live patch)

/// Why [`single_object`] cannot patch the loaded table: indices past the
/// family would move, so the objects layer is rebuilt instead
/// ([`level_objects_cached`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)] // each names what changed
pub enum SingleObjectRefusal {
    /// The created objects differ from the loaded table's (one created or
    /// no longer created: off every active BSP, palette NONE, an element
    /// added or removed).
    CreatedSetChanged,
    /// Family object `object` makes other model variant children than it
    /// made (a palette or variant change).
    VariantChildrenChanged { object: u32 },
    /// Family object `object` gained or lost its model.
    DrawnSetChanged { object: u32 },
}

impl std::fmt::Display for SingleObjectRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CreatedSetChanged => write!(f, "the created objects changed"),
            Self::VariantChildrenChanged { object } => write!(f, "object {object} makes other model variant children"),
            Self::DrawnSetChanged { object } => write!(f, "object {object} gained or lost its model"),
        }
    }
}

/// One placement's objects, built alone ([`single_object`]).
#[derive(Clone)]
pub struct SingleObject {
    /// Shaped as the loaded table: the same object count and indices, so
    /// light indices, `root` / `parent` and the functions' object hash agree
    /// with the full build. Objects outside [`Self::family`] are inert (the
    /// loaded record without definition or model), so any per-table builder
    /// run on this gives the family's part alone. `definitions` / `models`
    /// are the loaded table's, then any read for the first time; `lights`
    /// the loaded table's with the family's rebuilt; `variant_children` the
    /// family's.
    pub objects: LevelObjects,
    /// The placement's own object, `None` when it is not created (then the
    /// family is empty).
    pub object: Option<u32>,
    /// The rebuilt objects, ascending: the placement's object, every placed
    /// object whose parent chain reaches it (in the edited level or the
    /// loaded table), and their model variant children at any depth.
    pub family: Vec<u32>,
}

impl LevelObjects {
    /// Write `family` of `single` (built against this table,
    /// [`single_object`]) into this table: records and lights by index, the
    /// family's variant children, and any definition or model read for the
    /// first time. The table then holds what [`level_objects`] gives for
    /// the edited level (warnings aside).
    pub fn splice(&mut self, single: &LevelObjects, family: &[u32]) {
        if single.definitions.len() > self.definitions.len() {
            let from = self.definitions.len();
            self.definitions.extend(single.definitions[from..].iter().cloned());
        }
        if single.models.len() > self.models.len() {
            let from = self.models.len();
            self.models.extend(single.models[from..].iter().cloned());
        }
        for &index in family {
            let (Some(new), Some(old)) = (single.objects.get(index as usize), self.objects.get_mut(index as usize)) else { continue };
            *old = new.clone();
            if let (Some(light), Some(to)) = (single.lights.get(new.light as usize), self.lights.get_mut(new.light as usize)) {
                *to = *light;
            }
        }
        for child in &single.variant_children {
            if let Some(entry) = self.variant_children.iter_mut().find(|e| e.object == child.object) {
                *entry = *child;
            }
        }
        self.live.splice(&single.live, family);
    }
}

/// Whether `index`'s chain of parents reaches `target` (itself counts),
/// over at most [`ultimate_parent`]'s 16 links.
fn chain_reaches(parent: impl Fn(usize) -> Option<usize>, index: usize, target: usize) -> bool {
    let mut at = index;
    for _ in 0..=16 {
        if at == target {
            return true;
        }
        match parent(at) {
            Some(next) if next != at => at = next,
            _ => return false,
        }
    }
    false
}

/// An object outside the family: its indices kept, nothing drawn.
fn inert(object: &LevelObject) -> LevelObject {
    LevelObject { definition: None, model: None, ..object.clone() }
}

/// Object `index` and every object whose `parent` chain reaches it (placed
/// children and model variant children), ascending: what moves with it.
pub fn object_family(objects: &LevelObjects, index: u32) -> Vec<u32> {
    let parent = |i: usize| objects.objects.get(i).and_then(|o| o.parent).map(|p| p as usize);
    (0..objects.objects.len()).filter(|&i| chain_reaches(parent, i, index as usize)).map(|i| i as u32).collect()
}

/// Placement `placement`'s objects built alone against `seed`, the level's
/// loaded table (from [`level_objects`] or a splice since), for the edited
/// `level` (its `Level::objects` re-created over the document's
/// placements) with `inputs` as the full build takes them.
///
/// The same pass as the full build (`build_objects`) runs over the
/// family's placed objects and their ancestors (the ancestors only so each
/// parent marker's frame is the full build's); definitions and models come
/// from `seed` (only a new tag is read); each object then takes its index
/// in `seed`: a placed one by its created index, a variant child by its
/// parent and `objects` element. Refused when those indices would move
/// ([`SingleObjectRefusal`]).
pub fn single_object(
    edited: ObjectsLevel<'_>,
    inputs: &Halo3ObjectInputs<'_>,
    placement: u32,
    seed: &LevelObjects,
    p: &BackendTags,
) -> Result<SingleObject, SingleObjectRefusal> {
    let m = edited.scenario;
    // The placed objects as the full pass meets them: position = object index.
    let placed: Vec<(u32, u32)> = edited
        .objects
        .iter()
        .enumerate()
        .filter(|(_, c)| m.placements.get(c.placement as usize).is_some_and(|pl| pl.kind != ObjectType::SoundScenery))
        .map(|(i, c)| (i as u32, c.placement))
        .collect();
    let seed_placed = seed.objects.iter().take_while(|o| o.created != u32::MAX).map(|o| (o.created, o.placement));
    if !placed.iter().copied().eq(seed_placed) {
        return Err(SingleObjectRefusal::CreatedSetChanged);
    }
    let Some(target) = placed.iter().position(|&(_, pl)| pl == placement) else {
        let objects = LevelObjects {
            objects: seed.objects.iter().map(inert).collect(),
            definitions: seed.definitions.clone(),
            models: seed.models.clone(),
            lights: seed.lights.clone(),
            own_fades: seed.own_fades,
            ..LevelObjects::default()
        };
        return Ok(SingleObject { objects, object: None, family: Vec::new() });
    };

    // Parents by the full pass's rule: the last object of a name answers,
    // never the object itself.
    let mut named: HashMap<u16, usize> = HashMap::new();
    for (k, &(_, pl)) in placed.iter().enumerate() {
        if let Some(name) = m.placements[pl as usize].name {
            named.insert(name, k);
        }
    }
    let parent_of: Vec<Option<usize>> = placed
        .iter()
        .enumerate()
        .map(|(k, &(_, pl))| m.placements[pl as usize].parent.as_ref().and_then(|r| named.get(&r.name).copied()).filter(|&q| q != k))
        .collect();
    let seed_parent = |k: usize| seed.objects.get(k).and_then(|o| o.parent).map(|q| q as usize);
    let members: Vec<bool> =
        (0..placed.len()).map(|k| chain_reaches(|i| parent_of[i], k, target) || chain_reaches(seed_parent, k, target)).collect();
    // The members and their ancestors, by created index.
    let mut keep = vec![false; edited.objects.len()];
    for k in (0..placed.len()).filter(|&k| members[k]) {
        let mut at = k;
        loop {
            let created = placed[at].0 as usize;
            if keep[created] {
                break;
            }
            keep[created] = true;
            match parent_of[at] {
                Some(next) => at = next,
                None => break,
            }
        }
    }
    let built = build_objects(edited, inputs, p, ObjectTables::seeded(seed), Some(&keep));

    // Each built object's index in `seed`, and whether it is the family's.
    let mut full_of: Vec<Option<u32>> = vec![None; built.objects.len()];
    let mut live = vec![false; built.objects.len()];
    for (local, object) in built.objects.iter().enumerate() {
        if object.created == u32::MAX {
            continue;
        }
        if let Ok(k) = placed.binary_search_by_key(&object.created, |&(c, _)| c) {
            full_of[local] = Some(k as u32);
            live[local] = members[k];
        }
    }
    for child in &built.variant_children {
        let (object, parent) = (child.object as usize, child.parent as usize);
        if !live[parent] {
            continue;
        }
        let Some(full_parent) = full_of[parent] else { continue };
        let Some(theirs) = seed.variant_children.iter().find(|c| c.parent == full_parent && c.variant_object == child.variant_object) else {
            return Err(SingleObjectRefusal::VariantChildrenChanged { object: full_parent });
        };
        full_of[object] = Some(theirs.object);
        live[object] = true;
    }
    let mut order: Vec<(u32, usize)> = (0..built.objects.len()).filter(|&l| live[l]).filter_map(|l| Some((full_of[l]?, l))).collect();
    order.sort_unstable();
    for &(full, local) in &order {
        let ours = built.variant_children.iter().filter(|c| c.parent as usize == local).count();
        let theirs = seed.variant_children.iter().filter(|c| c.parent == full).count();
        if ours != theirs {
            return Err(SingleObjectRefusal::VariantChildrenChanged { object: full });
        }
        // A drawn object is one with a model.
        if seed.objects.get(full as usize).map(|o| o.model.is_some()) != Some(built.objects[local].model.is_some()) {
            return Err(SingleObjectRefusal::DrawnSetChanged { object: full });
        }
    }

    // The table, shaped as `seed`.
    let map = |local: u32| full_of.get(local as usize).copied().flatten();
    let mut objects: Vec<LevelObject> = seed.objects.iter().map(inert).collect();
    let mut lights = seed.lights.clone();
    for &(full, local) in &order {
        let source = &built.objects[local];
        let mut object = source.clone();
        object.parent = source.parent.and_then(map);
        object.root = map(source.root).unwrap_or(full);
        object.light = seed.objects[full as usize].light;
        if let (Some(light), Some(to)) = (built.lights.get(source.light as usize), lights.get_mut(object.light as usize)) {
            *to = *light;
        }
        objects[full as usize] = object;
    }
    let variant_children = built
        .variant_children
        .iter()
        .filter(|c| live[c.object as usize])
        .filter_map(|c| Some(VariantChild { object: map(c.object)?, parent: map(c.parent)?, variant_object: c.variant_object }))
        .collect();
    let family = order.iter().map(|&(full, _)| full).collect();
    let LevelObjects { definitions, models, warnings, .. } = built;
    Ok(SingleObject {
        objects: LevelObjects { objects, definitions, models, lights, variant_children, warnings, own_fades: seed.own_fades, ..LevelObjects::default() }.with_live(),
        object: Some(target as u32),
        family,
    })
}

#[cfg(any(test, feature = "test-support"))]
/// For tests: a placed vehicle of definition (and model) `definition`.
pub fn test_placed_object(definition: u32, variant: &str, transform: [f32; 12]) -> LevelObject {
    LevelObject {
        created: 0,
        placement: 0,
        kind: ObjectType::Vehicle,
        definition: Some(definition),
        model: Some(definition),
        name: None,
        variant: variant.into(),
        permutations: Vec::new(),
        change_colors: [[1.0; 3]; 4],
        transform,
        sphere: BoundingSphere { center: [transform[9], transform[10], transform[11]], radius: 1.0 },
        parent: None,
        root: 0,
        bsps: BspMask::EMPTY,
        cluster: None,
        device: None,
        light: 0,
        casts_shadow: false,
        cubemap: None,
        fade: ObjectFade::None,
        pose: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::scenario::{PlacementFlags, PlacementSource};
    use blam_tags_definitions::runtime::TagReference;
    use blam_tags::math::RealEulerAngles3d;

    fn placement(kind: ObjectType) -> Placement {
        Placement {
            kind,
            definition: Some(TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "x".into() }),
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

    /// A scenario of `family` holding only `placements`.
    fn model(family: GameFamily, placements: Vec<Placement>) -> ScenarioModel {
        ScenarioModel {
            game: blam_tags::game::GameId::HaloReach,
            family,
            path: String::new(),
            bsps: Vec::new(),
            zone_sets: Vec::new(),
            zone_set_pvs: Vec::new(),
            skies: Vec::new(),
            placements,
            object_names: Vec::new(),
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
            performance_throttles: None,
            atmosphere_globals: None,
            camera_effects: None,
            level_digest: Default::default(),
            editor_folders: Vec::new(),
            merges: Default::default(),
            structure_meta: None,
        }
    }

    fn multiplayer(symmetry: Symmetry, engines: Vec<GameEngine>, megalo_prop: bool) -> Option<crate::scenario::scenario::MultiplayerData> {
        Some(crate::scenario::scenario::MultiplayerData { symmetry, engines, hide_unless_megalo_required: megalo_prop, ..Default::default() })
    }

    /// The editor path runs Sapien's campaign game from Reach on: megalo
    /// props kept, `asymmetric` and non-campaign engine placements dropped.
    /// Halo 3 creates all three (Sapien has no filter there).
    #[test]
    fn the_editor_path_filters_with_sapiens_campaign_game_from_reach_on() {
        let mut prop = placement(ObjectType::Crate);
        prop.flags.startup = true;
        let mut asymmetric = prop.clone();
        let mut survival = prop.clone();
        prop.multiplayer = multiplayer(Symmetry::Ignore, Vec::new(), true);
        asymmetric.multiplayer = multiplayer(Symmetry::Asymmetric, Vec::new(), false);
        survival.multiplayer = multiplayer(Symmetry::Ignore, vec![GameEngine::Firefight], false);
        let mut m = model(GameFamily::Reach, vec![prop, asymmetric, survival]);
        let made = |m: &ScenarioModel| objects_create_from_scenario(m, BspMask::single(0), &CreationOptions::default(), &InBsp(0)).iter().map(|c| c.placement).collect::<Vec<_>>();
        assert_eq!(made(&m), [0]);
        m.family = GameFamily::Halo4;
        assert_eq!(made(&m), [0]);
        m.family = GameFamily::Halo3;
        assert_eq!(made(&m), [0, 1, 2]);
    }

    /// A sandbox game ignores symmetry everywhere; it skips `game engine
    /// flags` in Halo 3 (not one of its listed engines) but tests the
    /// sandbox bit from Reach on.
    #[test]
    fn a_sandbox_game_tests_engine_flags_from_reach_on() {
        let forge = GameModeFilter { engine: GameEngine::Forge, symmetric: false, show_megalo_props: false };
        let mut p = placement(ObjectType::Scenery);
        p.multiplayer = multiplayer(Symmetry::Symmetric, vec![GameEngine::Firefight], false);
        assert!(allowed_by_game_mode(GameFamily::Halo3, &p, &forge));
        assert!(!allowed_by_game_mode(GameFamily::Reach, &p, &forge));
        assert!(!allowed_by_game_mode(GameFamily::Halo4, &p, &forge));
        p.multiplayer = multiplayer(Symmetry::Symmetric, vec![GameEngine::Forge], false);
        assert!(allowed_by_game_mode(GameFamily::Halo4, &p, &forge));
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
        let mut away = s;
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
        assert_eq!(reach_bsps(GameFamily::Reach, &p, BspMask::single(0), &o, &InBsp(0), None), None);
        assert!(halo3_bsps(&p, BspMask::single(0), &o, &InBsp(0), None).is_some());
    }

    #[test]
    fn odst_zone_load_uses_attachment_and_both_passes_reject_never_placed() {
        let active = BspMask::single(0);
        let mut attached = placement(ObjectType::Crate);
        attached.stored_can_attach = active;
        attached.multiplayer = multiplayer(Symmetry::Asymmetric, vec![GameEngine::Slayer], false);
        let mut unattached = attached.clone();
        unattached.stored_can_attach = BspMask::single(1);
        let mut startup = unattached.clone();
        startup.flags.startup = true;
        startup.flags.pvs_bound = true;
        let mut never_in_zone = attached.clone();
        never_in_zone.flags.never_placed = true;
        let mut never_at_startup = startup.clone();
        never_at_startup.flags.never_placed = true;
        let mut missing_palette = startup.clone();
        missing_palette.definition = None;

        let mut m = model(GameFamily::Halo3, vec![attached, unattached, startup, never_in_zone, never_at_startup, missing_palette]);
        m.game = GameId::Halo3Odst;
        let created = objects_create_from_scenario(&m, active, &CreationOptions::default(), &InBsp(1));
        let created: Vec<_> = created.iter().map(|object| (object.placement, object.bsps)).collect();
        assert_eq!(created, [(0, active), (2, BspMask::EMPTY)]);
    }

    #[test]
    fn odst_startup_claims_a_name_before_an_earlier_zone_row() {
        use crate::scenario::scenario::ObjectName;

        let active = BspMask::single(0);
        let mut zone = placement(ObjectType::Crate);
        zone.name = Some(0);
        zone.stored_can_attach = active;
        let mut startup = zone.clone();
        startup.block_index = 1;
        startup.flags.startup = true;
        startup.stored_can_attach = BspMask::EMPTY;
        startup.position.x = -1.0;

        let mut m = model(GameFamily::Halo3, vec![zone, startup]);
        m.game = GameId::Halo3Odst;
        m.object_names = vec![ObjectName { name: "shared".into(), placement: Some(0) }];
        let created = |m: &ScenarioModel| {
            objects_create_from_scenario(m, active, &CreationOptions::default(), &PositiveX(0))
                .iter()
                .map(|object| (object.placement, object.bsps))
                .collect::<Vec<_>>()
        };
        assert_eq!(created(&m), [(1, BspMask::EMPTY)]);

        // An ineligible startup row does not reserve the name.
        m.placements[1].flags.never_placed = true;
        assert_eq!(created(&m), [(0, active)]);
        m.placements[1].flags.never_placed = false;
        m.game = GameId::Halo3;
        assert_eq!(created(&m), [(0, active)]);
    }

    #[test]
    fn odst_optional_manual_rows_follow_automatic_rows_and_keep_picking_order() {
        use crate::scenario::scenario::{ObjectName, ParentRef};

        let active = BspMask::single(0);
        let mut manual = placement(ObjectType::Crate);
        manual.flags.not_automatically = true;
        manual.name = Some(0);
        // No inherited attachment bits: the manual child needs its live parent.
        let mut child = placement(ObjectType::Crate);
        child.flags.not_automatically = true;
        child.parent = Some(ParentRef { name: 1, ..ParentRef::default() });
        let mut zone = placement(ObjectType::Crate);
        zone.name = Some(0);
        let mut startup = placement(ObjectType::Crate);
        startup.flags.startup = true;
        let mut parent = placement(ObjectType::Crate);
        parent.flags.not_automatically = true;
        parent.name = Some(1);

        let mut m = model(GameFamily::Halo3, vec![manual, child.clone(), zone, startup, parent, child]);
        m.game = GameId::Halo3Odst;
        m.object_names = vec![ObjectName { name: "shared".into(), placement: Some(0) }, ObjectName { name: "parent".into(), placement: Some(4) }];
        let created = |not_automatically| {
            let options = CreationOptions { not_automatically, ..CreationOptions::default() };
            objects_create_from_scenario(&m, active, &options, &PositiveX(0)).iter().map(|object| object.placement).collect::<Vec<_>>()
        };
        assert_eq!(created(false), [2, 3]);
        // The zone row keeps the name. Only the child after its manual
        // parent can rely on that parent when it has no attachment bits.
        assert_eq!(created(true), [2, 3, 4, 5]);
    }

    #[test]
    fn odst_not_automatically_option_requires_the_editor_location_check() {
        let active = BspMask::single(0);
        let mut inside = placement(ObjectType::Scenery);
        inside.stored_can_attach = active;
        inside.flags.not_automatically = true;
        inside.flags.startup = true;
        let mut outside = inside.clone();
        outside.position.x = -1.0;

        let mut m = model(GameFamily::Halo3, vec![inside, outside]);
        m.game = GameId::Halo3Odst;
        let query = PositiveX(0);
        assert!(objects_create_from_scenario(&m, active, &CreationOptions::default(), &query).is_empty());
        let options = CreationOptions { not_automatically: true, ..CreationOptions::default() };
        let created = objects_create_from_scenario(&m, active, &options, &query);
        let created: Vec<_> = created.iter().map(|object| object.placement).collect();
        assert_eq!(created, [0]);
    }

    #[test]
    fn odst_child_attachment_uses_the_outermost_parent_and_its_own_policy() {
        use crate::scenario::scenario::{ObjectName, ParentRef};

        let mut root = placement(ObjectType::Crate);
        root.name = Some(0);
        root.stored_can_attach = BspMask::single(1);
        let mut middle = placement(ObjectType::Crate);
        middle.name = Some(1);
        middle.parent = Some(ParentRef { name: 0, ..ParentRef::default() });
        middle.bsp_policy = BspPolicy::ManualBspPlacement;
        middle.manual_bsps = BspMask::single(2);
        let mut child = placement(ObjectType::Crate);
        child.parent = Some(ParentRef { name: 1, ..ParentRef::default() });
        child.bsp_policy = BspPolicy::ManualBspPlacement;
        child.manual_bsps = BspMask::single(3);
        let mut m = model(GameFamily::Halo3, vec![root, middle, child]);
        m.game = GameId::Halo3Odst;
        m.object_names = vec![ObjectName { name: "root".into(), placement: Some(0) }, ObjectName { name: "middle".into(), placement: Some(1) }];

        let active = BspMask::single(2);
        let query = InBsp(1);
        object_placement_attach(&mut m, active, &[], &query);
        assert_eq!(m.placements[1].stored_can_attach, BspMask::single(1).with(2));
        assert_eq!(m.placements[2].stored_can_attach, BspMask::single(1).with(3));
        let created = objects_create_from_scenario(&m, active, &CreationOptions::default(), &query);
        let created: Vec<_> = created.iter().map(|object| object.placement).collect();
        assert_eq!(created, [1]);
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
        assert_eq!(reach_bsps(GameFamily::Reach, &p, active, &o, &InBsp(1), None), None);
        // Manual policy naming an unloaded BSP, its position in a loaded one.
        let mut m = placement(ObjectType::Scenery);
        m.bsp_policy = BspPolicy::ManualBspPlacement;
        m.manual_bsps = BspMask::single(1);
        assert_eq!(reach_bsps(GameFamily::Reach, &m, active, &o, &InBsp(0), None), None);
        // The control: the same placements with a loaded BSP's bit.
        p.stored_can_attach = BspMask::single(3);
        assert_eq!(reach_bsps(GameFamily::Reach, &p, active, &o, &InBsp(1), None), Some(BspMask::single(3)));
        m.manual_bsps = BspMask::single(0);
        assert_eq!(reach_bsps(GameFamily::Reach, &m, active, &o, &InBsp(1), None), Some(BspMask::single(0)));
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
        assert_eq!(reach_bsps(GameFamily::Reach, &s, active, &o, &InBsp(7), None), Some(BspMask::single(2)));
        // The disagreeing cases: a crate follows the object, so its origin
        // BSP adds nothing; `always placed` with manual flags adds nothing.
        let mut c = placement(ObjectType::Crate);
        c.origin_bsp = Some(2);
        assert_eq!(reach_bsps(GameFamily::Reach, &c, active, &o, &InBsp(7), None), None);
        let mut a = placement(ObjectType::Scenery);
        a.bsp_policy = BspPolicy::AlwaysPlaced;
        a.manual_bsps = BspMask::single(2);
        assert_eq!(reach_bsps(GameFamily::Reach, &a, active, &o, &InBsp(7), None), None);
    }

    #[test]
    fn halo4_manual_policy_uses_only_its_flags() {
        let mut p = placement(ObjectType::Scenery);
        p.bsp_policy = BspPolicy::ManualBspPlacement;
        p.manual_bsps = BspMask::single(3);
        let o = CreationOptions::default();
        assert_eq!(reach_bsps(GameFamily::Halo4, &p, BspMask::single(3), &o, &InBsp(0), None), Some(BspMask::single(3)));
        // The disagreeing case: its position is in BSP 0, but manual policy
        // ignores the geometry.
        assert_eq!(reach_bsps(GameFamily::Halo4, &p, BspMask::single(0), &o, &InBsp(0), None), None);
    }

    #[test]
    fn attach_gives_halo3_placements_their_bsp_and_skies_their_clusters() {
        use crate::scenario::scenario::{ObjectName, ParentRef, ScenarioModel};
        use crate::scenario::scenario_sky::ScenarioSky;
        let mut child = placement(ObjectType::Scenery);
        child.parent = Some(ParentRef { name: 0, parent_marker: String::new(), connection_marker: String::new() });
        let mut m = ScenarioModel {
            game: blam_tags::game::GameId::Halo3,
            family: GameFamily::Halo3,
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
            performance_throttles: None,
            atmosphere_globals: None,
            camera_effects: None,
            level_digest: Default::default(),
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

/// The level's objects without tags: placement, the shadow rule, region
/// choice, lighting records, change colours, cubemaps, variant children and
/// functions at rest.
#[cfg(test)]
mod level_object_tests {
    use super::*;
    use crate::geometry::geometry_sampling::DEFAULT_LIGHTPROBE;
    use crate::geometry::lightprobe_definitions::Sh9Rgb;
    use crate::models::models::ModelVariant;
    use crate::objects::object_definitions::{InitialPermutation, ModelMarker};
    use crate::render::render_objects_static_lighting::{LightmapShadowMode, ravi_constants};
    use crate::scenario::scenario_constants::BspMask;
    use blam_tags_definitions::runtime::TagReference;
    use blam_tags::math::RealEulerAngles3d;
    use std::collections::{HashMap as Map, HashSet};

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4)
    }

    #[test]
    fn a_placement_places_its_bounding_offset_as_the_engine_does() {
        let rotation = RealEulerAngles3d { yaw: 1.0, pitch: 0.25, roll: -0.5 };
        let position = RealPoint3d { x: 10.0, y: -4.0, z: 2.0 };
        let offset = RealPoint3d { x: 0.5, y: 0.25, z: 1.0 };
        let (center, radius) = crate::render::render_objects_static_lighting::bounding_sphere(position, rotation, 3.0, Some((offset, 2.0)));
        let t = frame(euler_basis(rotation), position.to_array(), 3.0);
        let def = Halo3ObjectDefinition { bounding_offset: offset.to_array(), bounding_radius: 2.0, ..Default::default() };
        let sphere = world_sphere(&t, Some(&def));
        assert!(close(sphere.center, center.to_array()), "{:?} vs {:?}", sphere.center, center);
        assert!((sphere.radius - radius).abs() < 1e-4);
        // Zero rotation: forward is +x.
        let zero = frame(euler_basis(RealEulerAngles3d { yaw: 0.0, pitch: 0.0, roll: 0.0 }), [0.0; 3], 1.0);
        assert!(close(transform_point(&zero, [1.0, 0.0, 0.0]), [1.0, 0.0, 0.0]));
    }

    #[test]
    fn the_shadow_rule_follows_the_lightmap_shadow_mode() {
        use LightmapShadowMode as M;
        assert!(casts_lightmap_shadow(ObjectType::Biped, M::Default, false));
        assert!(casts_lightmap_shadow(ObjectType::Weapon, M::Default, false));
        assert!(!casts_lightmap_shadow(ObjectType::Scenery, M::Default, false), "default: units and weapons only");
        assert!(casts_lightmap_shadow(ObjectType::Scenery, M::Always, false));
        assert!(casts_lightmap_shadow(ObjectType::Crate, M::Blur, false));
        assert!(!casts_lightmap_shadow(ObjectType::Equipment, M::Always, false));
        assert!(!casts_lightmap_shadow(ObjectType::Biped, M::Never, false));
        assert!(!casts_lightmap_shadow(ObjectType::Biped, M::Always, true), "does not cast shadow wins");
    }

    fn model() -> Halo3ObjectModel {
        Halo3ObjectModel {
            render_model: "m".into(),
            lod_render_model: None,
            instance_names: Vec::new(),
            regions: vec![
                ("body".into(), vec!["~damaged".into(), "base".into()]),
                ("hat".into(), vec!["red".into(), "blue".into()]),
                ("gun".into(), vec!["rifle".into()]),
            ],
            markers: vec![
                ModelMarker { group: "tip".into(), region: Some(2), permutation: Some(0), frame: frame([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 2.0], 1.0) },
                ModelMarker { group: "tip".into(), region: None, permutation: None, frame: frame([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [9.0, 0.0, 0.0], 1.0) },
            ],
            missing_marker_gives_none: false,
            nodes: Vec::new(),
        }
    }

    #[test]
    fn a_variant_chooses_each_regions_permutation() {
        let m = model();
        let base = m.region_permutations(None);
        assert_eq!(base, vec![Some(1), Some(0), Some(0)], "the first permutation not starting with ~");
        let variant = ModelVariant {
            name: "blue".into(),
            regions: Map::from([("hat".to_owned(), "blue".to_owned()), ("body".to_owned(), "missing".to_owned())]),
            hidden_regions: HashSet::from(["gun".to_owned()]),
            muted_nodes: Vec::new(),
        };
        let mask = m.region_permutations(Some(&variant));
        assert_eq!(mask, vec![None, Some(1), None], "a name the model lacks draws nothing; a hidden region nothing");
        // The marker under a drawn region wins; with the gun hidden the
        // region-free marker answers.
        assert_eq!(m.marker("tip", &base).map(|f| f[11]), Some(2.0));
        assert_eq!(m.marker("tip", &mask).map(|f| f[9]), Some(9.0));
        assert_eq!(m.marker("", &mask), Some(IDENTITY_TRANSFORM));
        // No such marker, or none under the drawn permutations: the root node,
        // as the game falls back (the control: a found marker is not the root).
        assert_eq!(m.marker("nothing", &mask), Some(IDENTITY_TRANSFORM));
        assert_ne!(m.marker("tip", &mask), Some(IDENTITY_TRANSFORM));
    }

    /// z11_valhalla's Mongoose: no placement variant, no `default model
    /// variant`, one model variant `default`, and render-model permutations
    /// out of name order (`hull_front`: major, default, medium, destroyed).
    /// The game takes the model's first variant for an empty name
    /// (`model_find_variant_by_name`), so each region draws the variant's
    /// permutation, not the region's first.
    #[test]
    fn an_empty_variant_name_takes_the_models_first_variant() {
        let m = Halo3ObjectModel {
            render_model: "mongoose".into(),
            lod_render_model: None,
            instance_names: Vec::new(),
            regions: vec![
                ("default".into(), vec!["default".into(), "destroyed".into()]),
                ("hull_front".into(), vec!["major".into(), "default".into(), "medium".into(), "destroyed".into()]),
            ],
            markers: Vec::new(),
            missing_marker_gives_none: false,
            nodes: Vec::new(),
        };
        let default = ModelVariant {
            name: "default".into(),
            regions: Map::from([("default".to_owned(), "default".to_owned()), ("hull_front".to_owned(), "default".to_owned())]),
            hidden_regions: HashSet::new(),
            muted_nodes: Vec::new(),
        };
        let def = Halo3ObjectDefinition {
            variants: vec![default],
            variant_objects: vec![("default".into(), Vec::new())],
            change_colors: vec![vec![InitialPermutation { weight: 1.0, lower: [0.5, 0.25, 0.125], upper: [1.0; 3], variant: "default".into() }]],
            ..Default::default()
        };
        let variant = def.variant("");
        assert_eq!(variant.map(|v| v.name.as_str()), Some("default"));
        // The control: region `default` lists `default` first, so it draws
        // that either way; `hull_front` only with the variant.
        assert_eq!(m.region_permutations(None), vec![Some(0), Some(0)], "without a variant: each region's first (hull_front major)");
        assert_eq!(m.region_permutations(variant), vec![Some(0), Some(1)], "the variant's: hull_front default");
        // The change colour fits the chosen variant's name, not the empty one.
        assert_eq!(definition_change_colors(Some(&def), &def.variant_name(""), None), [[0.5, 0.25, 0.125], [1.0; 3], [1.0; 3], [1.0; 3]]);
        assert_eq!(definition_change_colors(Some(&def), "", None), [[1.0; 3]; 4]);
        // A name the model lacks is none (Halo 3), and a model with no
        // variants has none to take.
        assert!(def.variant("missing").is_none());
        assert!(Halo3ObjectDefinition::default().variant("").is_none());
        // Reach and Halo 4 retry a name the model lacks with the default variant
        // (here empty: the first). The control: a name it has is still that
        // one, and a default it lacks too stays none.
        let h4 = Halo3ObjectDefinition { unknown_variant_takes_default: true, ..def.clone() };
        assert_eq!(h4.variant("missing").map(|v| v.name.as_str()), Some("default"));
        assert_eq!(h4.variant("default").map(|v| v.name.as_str()), Some("default"));
        let h4_bad_default = Halo3ObjectDefinition { default_variant: "gone".into(), ..h4 };
        assert!(h4_bad_default.variant("missing").is_none());
        assert!(h4_bad_default.variant("").is_none());
        // A `default model variant` the object names wins over the first.
        let named = Halo3ObjectDefinition {
            default_variant: "second".into(),
            variants: ["first", "second"].map(|name| ModelVariant { name: name.into(), regions: Map::new(), hidden_regions: HashSet::new(), muted_nodes: Vec::new() }).into(),
            ..Default::default()
        };
        assert_eq!(named.variant("").map(|v| v.name.as_str()), Some("second"));
    }

    #[test]
    fn a_child_takes_its_ultimate_parents_lighting_constants() {
        let sky = Sh9Light { sh: Sh9Rgb(DEFAULT_LIGHTPROBE), dominant_direction: [0.0, 0.6, 0.8], dominant_intensity: [1.0; 3], contrast: 5.0 };
        let light = Halo3ObjectLight::new(sky);
        assert_eq!(light.constants, ravi_constants(&sky, 1.0));
        assert!(close(light.shadow_direction, [0.0, -0.6, -0.8]), "{:?}", light.shadow_direction);
        // A light from below still throws its shadow down.
        let below = Halo3ObjectLight::new(Sh9Light { dominant_direction: [0.0, 0.0, -1.0], ..sky });
        assert!(below.shadow_direction[2] <= -0.1);
        // Never sampled: straight down.
        let none = Halo3ObjectLight::new(Sh9Light::default_sample());
        assert!(close(none.shadow_direction, [0.0, 0.0, -1.0]));
        let objects = LevelObjects { lights: vec![light, none], ..Default::default() };
        let bytes = objects.lighting_buffer();
        assert_eq!(bytes.len(), 2 * LIGHT_RECORD_BYTES);
        let word = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(word(0), DEFAULT_LIGHTPROBE[0][0], "constant 0 is (r0, g0, b0, 0)");
        assert_eq!((word(10 * 4 + 1), word(10 * 4 + 3)), (0.6, 1.0), "then (dominant direction, 1)");
    }

    /// Halo 3 and ODST fade all a root object carries by the root's sphere
    /// and model; from Reach on a carried object goes by its own.
    #[test]
    fn a_carried_object_fades_by_what_its_game_measures() {
        let at = |x: f32, radius: f32| BoundingSphere { center: [x, 0.0, 0.0], radius };
        let (carrier, carried) = (at(0.0, 4.0), at(3.0, 0.5));
        for (game, own) in [(GameId::Halo3, false), (GameId::Halo3Odst, false), (GameId::HaloReach, true), (GameId::Halo4, true), (GameId::Halo2Amp, true)] {
            let reach_fade = game == GameId::HaloReach;
            let definition = |fade: (f32, f32)| Halo3ObjectDefinition { fade, reach_fade, ..Default::default() };
            let (hull, gun) = (definition((100.0, 120.0)), definition((20.0, 30.0)));
            let made = |object: Option<&Halo3ObjectDefinition>| placed_object_fade(game, (&carried, object), (&carrier, Some(&hull)));
            let by_root = object_fade((100.0, 120.0), reach_fade, game, &carrier);
            let by_itself = object_fade((20.0, 30.0), reach_fade, game, &carried);
            assert_ne!(by_root, by_itself, "{game:?}");
            assert_eq!(made(Some(&gun)), if own { by_itself } else { by_root }, "{game:?}");
            let unread = ObjectFade::Halo3 { root: carried, begin: 0.0, disappear: 0.0 };
            assert_eq!(made(None), if own { unread } else { by_root }, "{game:?}: with no definition of its own");
        }
    }

    #[test]
    fn change_colors_take_the_placement_then_the_definition() {
        let mut p = Placement {
            kind: ObjectType::Biped,
            definition: None,
            name: None,
            position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            rotation: RealEulerAngles3d { yaw: 0.0, pitch: 0.0, roll: 0.0 },
            scale: 0.0,
            flags: Default::default(),
            stored_can_attach: BspMask::EMPTY,
            manual_bsps: BspMask::EMPTY,
            origin_bsp: None,
            unique_id: 0,
            source: Default::default(),
            editor_folder: None,
            parent: None,
            variant: None,
            change_colors: None,
            device: None,
            multiplayer: None,
            id_source: None,
            bsp_policy: Default::default(),
            block_index: 0,
            bounds: None,
        };
        let def = Halo3ObjectDefinition {
            change_colors: vec![vec![
                InitialPermutation { weight: 1.0, lower: [0.5, 0.0, 0.0], upper: [0.5, 0.0, 0.0], variant: "red".into() },
                InitialPermutation { weight: 1.0, lower: [0.0, 0.5, 0.0], upper: [0.0, 0.5, 0.0], variant: String::new() },
            ]],
            ..Default::default()
        };
        assert_eq!(object_change_colors(&p, Some(&def), "red")[0], [0.5, 0.0, 0.0]);
        assert_eq!(object_change_colors(&p, Some(&def), "blue")[0], [0.0, 0.5, 0.0], "a permutation for another variant is skipped");
        assert_eq!(object_change_colors(&p, Some(&def), "blue")[1], [1.0; 3]);
        let white = blam_tags::math::RealRgbColor { red: 0.1, green: 0.2, blue: 0.3 };
        p.change_colors = Some([white; 4]);
        assert_eq!(object_change_colors(&p, Some(&def), "red")[0], [0.1, 0.2, 0.3], "the placement's colours win");
    }

    /// zanzibar's container (`crate_tech_semi_short_closed`, `crates[48]`,
    /// no active change colours): its primary colour has three permutations
    /// of weight 0.33, red, green and blue. At its position the game's seed
    /// (`object_set_initial_change_colors`) reaches 0.518 of the weights,
    /// the second, green (Sapien's olive container), placed 0.075 of the
    /// way between its bounds; we took the first's lower bound, red.
    /// Controls: at the origin the seed is 0, the first; a definition that
    /// does not seed (another game) keeps the first fitting lower bound.
    #[test]
    fn change_colors_are_picked_by_the_placements_position() {
        let flat = |c: [f32; 3]| InitialPermutation { weight: 0.33, lower: c, upper: c, variant: String::new() };
        let red = [0.525_49, 0.266_667, 0.266_667];
        let green = InitialPermutation { lower: [0.329_412, 0.474_51, 0.262_745], upper: [0.341_176, 0.482_353, 0.278_431], ..flat([0.0; 3]) };
        let blue = [0.262_745, 0.325_49, 0.447_059];
        let mut def = Halo3ObjectDefinition { change_colors: vec![vec![flat(red), green.clone(), flat(blue)]], seeded_change_colors: true, ..Default::default() };
        let at = [-3.392_881_6, -25.074_514, 2.119_607];
        let picked = definition_change_colors(Some(&def), "", Some(at))[0];
        let expected = blam_tags::math::color_math::rgb_colors_interpolate_halo2(blam_tags::math::color_math::RgbInterpolation { hsv: true, long_way: false }, green.lower, green.upper, 0.074_514_39);
        assert!(picked.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4), "green: {picked:?} vs {expected:?}");
        assert!(picked[1] > picked[0] && picked[1] > picked[2], "olive: {picked:?}");
        // The pick goes through HSV and back, so a picked red comes back
        // within float rounding, not bit for bit.
        let zero_seed = definition_change_colors(Some(&def), "", Some([0.0; 3]))[0];
        assert!(zero_seed.iter().zip(red).all(|(a, b)| (a - b).abs() < 1e-5), "control: a zero seed takes the first: {zero_seed:?}");
        assert_eq!(definition_change_colors(Some(&def), "", Some(at))[1], [1.0; 3], "no second colour: white");
        def.seeded_change_colors = false;
        assert_eq!(definition_change_colors(Some(&def), "", Some(at))[0], red, "control: an unseeded definition");
        // Only the permutations that fit count: one for another variant is
        // skipped, and the last that fits is taken when the seed passes it.
        let mut other = flat(blue);
        other.variant = "other".into();
        let only_red = Halo3ObjectDefinition { change_colors: vec![vec![flat(red), other]], seeded_change_colors: true, ..Default::default() };
        let picked = definition_change_colors(Some(&only_red), "", Some(at))[0];
        assert!(picked.iter().zip(red).all(|(a, b)| (a - b).abs() < 1e-5), "only red fits: {picked:?}");
    }

    /// Halo 3 picks as Halo 2 does, with the game's rules
    /// (`recheck-2026-12-14/ida_change_colors.md`: Sapien `0x140954B90`, the
    /// object postprocess `0x1409AB180`, string-id interning `0x1403E4670`):
    /// a block whose weights are all 0 picks evenly (it used to give white);
    /// a negative weight beside a positive one counts as 0; variant names
    /// match as string ids (case and space/hyphen folded; they used to match
    /// case-sensitively). Controls: a variant of another name still does not
    /// fit, and the unseeded stand-in is unchanged.
    #[test]
    fn halo3_change_colors_follow_the_games_rules() {
        let flat = |weight: f32, c: [f32; 3], variant: &str| InitialPermutation { weight, lower: c, upper: c, variant: variant.into() };
        let (red, green) = ([0.5, 0.0, 0.0], [0.0, 0.5, 0.0]);
        let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        let seeded = |colors: Vec<InitialPermutation>| Halo3ObjectDefinition { change_colors: vec![colors], seeded_change_colors: true, ..Default::default() };
        // At the origin colour 0's draw is 0: the first fitting entry wins.
        let zero = seeded(vec![flat(0.0, red, ""), flat(0.0, green, "")]);
        assert!(close(definition_change_colors(Some(&zero), "", Some([0.0; 3]))[0], red), "all-zero weights pick, not white");
        let negative = seeded(vec![flat(-1.0, green, ""), flat(1.0, red, "")]);
        assert!(close(definition_change_colors(Some(&negative), "", Some([0.0; 3]))[0], green), "-1 counts as 0, not against the sum");
        let named = seeded(vec![flat(1.0, red, "Blue Team")]);
        assert!(close(definition_change_colors(Some(&named), "blue_team", Some([0.0; 3]))[0], red), "string-id match");
        assert!(close(definition_change_colors(Some(&named), "BLUE-TEAM", Some([0.0; 3]))[0], red), "string-id match, hyphen");
        assert_eq!(definition_change_colors(Some(&named), "red_team", Some([0.0; 3]))[0], [1.0; 3], "control: another variant");
        assert_eq!(definition_change_colors(Some(&named), "", Some([0.0; 3]))[0], [1.0; 3], "control: no variant takes only unnamed ones");
        let unseeded = Halo3ObjectDefinition { seeded_change_colors: false, ..zero };
        assert_eq!(definition_change_colors(Some(&unseeded), "", Some([0.0; 3]))[0], red, "control: the unseeded stand-in");
    }

    #[test]
    fn the_nearest_cubemap_of_the_cluster_wins() {
        use crate::cubemaps::cubemap::ClusterCubemap;
        let entry = |x: f32, bitmap: u16| ClusterCubemap { position: RealPoint3d { x, y: 0.0, z: 0.0 }, scenario_cubemap_index: bitmap + 10, cubemap_bitmap_index: bitmap };
        let lists = ClusterCubemaps { clusters: vec![vec![entry(0.0, 0), entry(10.0, 1)], vec![]], assigned: Vec::new(), dropped: 0 };
        assert_eq!(nearest_cluster_cubemap(&lists, 0, [7.0, 0.0, 0.0]), Some((1, 11)));
        assert_eq!(nearest_cluster_cubemap(&lists, 0, [2.0, 0.0, 0.0]), Some((0, 10)));
        assert_eq!(nearest_cluster_cubemap(&lists, 0, [5.0, 0.0, 0.0]), Some((0, 10)), "a tie keeps the first");
        assert_eq!(nearest_cluster_cubemap(&lists, 1, [0.0; 3]), None, "an empty list gives none");
    }


    /// A store holding no tags (definitions come from the tables).
    fn no_tags() -> BackendTags {
        BackendTags::documents_only(blam_tags::game::GameId::Halo3)
    }

    fn translation_of(m: &[f32; 12]) -> [f32; 3] {
        [m[9], m[10], m[11]]
    }

    /// `object_create_children`: the variant the object takes (empty: the
    /// default) creates each of its `objects`, attached by the child marker
    /// to the parent's marker; a variant with no objects, or one the model
    /// lacks, creates none; a variant naming its own object stops at the
    /// depth cap.
    #[test]
    fn a_variant_creates_its_children_at_the_parents_marker() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let turret_ref = TagReference { group: Some(u32::from_be_bytes(*b"vehi")), path: "turret".into() };
        let loop_ref = TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "loop".into() };
        let marker = |group: &str, at: [f32; 3]| ModelMarker { group: group.into(), region: None, permutation: None, frame: frame(identity, at, 1.0) };
        let model = |name: &str, markers: Vec<ModelMarker>| Halo3ObjectModel { render_model: name.into(), lod_render_model: None, instance_names: Vec::new(), regions: Vec::new(), markers, missing_marker_gives_none: false, nodes: Vec::new() };
        let child = |r: &TagReference, marker: &str| VariantObject { parent_marker: "turret".into(), child_marker: marker.into(), child_variant: String::new(), child: r.clone() };
        let hog = Halo3ObjectDefinition {
            model: Some(0),
            default_variant: "default".into(),
            variant_objects: vec![
                ("no_turret".into(), Vec::new()),
                ("default".into(), vec![child(&turret_ref, "")]),
                ("based".into(), vec![child(&turret_ref, "base")]),
            ],
            ..Default::default()
        };
        let gun = Halo3ObjectDefinition { model: Some(1), variant_objects: vec![("default".into(), Vec::new())], ..Default::default() };
        let looped = Halo3ObjectDefinition { model: Some(2), variant_objects: vec![("default".into(), vec![child(&loop_ref, "")])], ..Default::default() };
        assert_eq!(hog.variant_index(""), Some(1), "empty takes the default variant by name");
        assert_eq!(looped.variant_index(""), Some(0), "no default name: the first variant");
        assert_eq!(hog.variant_index("missing"), None);
        let mut tables = ObjectTables {
            definitions: vec![hog, gun, looped],
            models: vec![
                model("hull", vec![marker("turret", [-1.0, 0.0, 1.5])]),
                model("gun", vec![marker("base", [0.0, 0.0, 0.25])]),
                model("loop", vec![marker("turret", [0.0, 0.0, 1.0])]),
            ],
            ..Default::default()
        };
        tables.by_definition.insert(turret_ref, Some(1));
        tables.by_definition.insert(loop_ref, Some(2));
        // A quarter turn of yaw, at (10, 0, 0): x goes to +y.
        let yawed = frame([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [10.0, 0.0, 0.0], 1.0);
        let mut objects = vec![test_placed_object(0, "", yawed), test_placed_object(0, "based", yawed), test_placed_object(0, "no_turret", yawed), test_placed_object(0, "missing", yawed)];
        let children = create_variant_children(&mut objects, &mut tables, &no_tags());
        assert_eq!(children.len(), 2, "the default and `based` variants make a turret each; `no_turret` and a missing variant none");
        assert_eq!(objects.len(), 6);
        assert_eq!(children[0], VariantChild { object: 4, parent: 0, variant_object: 0 });
        assert_eq!(children[1], VariantChild { object: 5, parent: 1, variant_object: 0 });
        let turret = &objects[4];
        assert_eq!((turret.kind, turret.definition, turret.model, turret.parent), (ObjectType::Vehicle, Some(1), Some(1), Some(0)));
        assert_eq!((turret.created, turret.placement), (u32::MAX, u32::MAX), "no placement made it");
        // The hull's marker (-1, 0, 1.5) turned a quarter: (10, -1, 1.5).
        assert!(close(translation_of(&turret.transform), [10.0, -1.0, 1.5]), "{:?}", translation_of(&turret.transform));
        assert!(close([turret.transform[0], turret.transform[1], turret.transform[2]], [0.0, 1.0, 0.0]), "it turns with its parent");
        // Must disagree: not at the parent's origin.
        assert!(!close(translation_of(&turret.transform), translation_of(&yawed)));
        // By its `base` marker, 0.25 up its own z: its origin sits 0.25 below.
        assert!(close(translation_of(&objects[5].transform), [10.0, -1.0, 1.25]), "{:?}", translation_of(&objects[5].transform));

        let mut objects = vec![test_placed_object(2, "", IDENTITY_TRANSFORM)];
        let children = create_variant_children(&mut objects, &mut tables, &no_tags());
        assert_eq!(children.len(), usize::from(MAX_VARIANT_CHILD_DEPTH), "a self-naming variant stops at the cap");
        assert!(close(translation_of(&objects[4].transform), [0.0, 0.0, 4.0]), "each a marker above the last");
    }

    /// `object_get_function_value` at rest on a level's objects: a name
    /// the definition's functions make reads their value (a constant curve
    /// its constant), a powered seat nobody sits in reads 0 and off, `""`
    /// reads 1; a model variant's child asks its parent for a name it does
    /// not answer, and a placed object with no such name reads 0 (control).
    #[test]
    fn level_objects_read_their_functions_at_rest_and_children_ask_their_parent() {
        use crate::objects::object_functions::halo3_test_functions;
        let parent = Halo3ObjectDefinition {
            functions: Some(std::sync::Arc::new(halo3_test_functions(*b"vehi", 1, &[("", "lamp", 0.7), ("driver_seat_power", "engine_glow", 0.0)]))),
            ..Default::default()
        };
        let child = Halo3ObjectDefinition { functions: Some(std::sync::Arc::new(halo3_test_functions(*b"vehi", 0, &[]))), ..Default::default() };
        let mut objects = LevelObjects { definitions: vec![parent, child], ..Default::default() };
        objects.objects.push(test_placed_object(0, "", IDENTITY_TRANSFORM));
        let mut turret = test_placed_object(1, "", IDENTITY_TRANSFORM);
        turret.parent = Some(0);
        objects.objects.push(turret.clone());
        // The same child placed by the scenario, not created with a parent.
        objects.objects.push(turret);
        objects.variant_children.push(VariantChild { object: 1, parent: 0, variant_object: 0 });
        let near = |(value, on): (f32, bool), want: f32| on && (value - want).abs() < 1e-6;
        assert!(near(objects.function_at_rest(0, "lamp", 2.0), 0.7), "{:?}", objects.function_at_rest(0, "lamp", 2.0));
        assert_eq!(objects.function_at_rest(0, "driver_seat_power", 2.0), (0.0, false), "a parked vehicle");
        assert_eq!(objects.function_at_rest(0, "engine_glow", 2.0), (0.0, false), "a constant 0 curve");
        assert_eq!(objects.function_at_rest(0, "", 2.0), (1.0, true));
        assert!(near(objects.function_at_rest(1, "lamp", 2.0), 0.7), "the variant's child asks its parent");
        assert_eq!(objects.function_at_rest(2, "lamp", 2.0), (0.0, false), "control: a placed child does not");
        assert_eq!(objects.function_at_rest(1, "can_blink", 2.0), (1.0, true), "its own unit part answers first");
        let values = objects.function_values_at_rest(1, &["lamp".to_owned()], 2.0);
        assert!((values["lamp"] - 0.7).abs() < 1e-6);
        // What the child's own function is made from asks up too.
        let mut own = halo3_test_functions(*b"vehi", 0, &[("one", "glow", 1.0)]);
        own.functions[0].scale_by = "lamp".to_owned();
        objects.definitions[1].functions = Some(std::sync::Arc::new(own));
        assert!(near(objects.function_at_rest(1, "glow", 2.0), 0.7), "scaled by its parent's lamp");
        assert!((objects.function_values_at_rest(1, &[], 2.0)["glow"] - 0.7).abs() < 1e-6);
        assert_eq!(objects.function_at_rest(2, "glow", 2.0), (0.0, false), "control: a placed child has no lamp");
    }
}
