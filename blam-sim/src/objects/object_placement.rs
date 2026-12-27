//! Objects created from the scenario's placements as Sapien creates them:
//! creation rules, BSP membership, devices at rest (Ares
//! `objects/object_placement.cpp`), and the table of the objects themselves
//! ([`level_objects`]), which an object preview fills with one opened object
//! ([`opened_object`]).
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
//!   placement's position (else its bounding center) lies in an active BSP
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

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::game::{GameFamily, GameId};
use blam_tags::math::{RealPoint3d, RealRgbColor};
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, affine_inverse, compose, euler_basis, frame, transform_vector, translation};
use blam_tags::math::real_math::BoundingSphere;
use blam_tags_definitions::runtime::TagReference;

use crate::cubemaps::cubemap::{ClusterCubemaps, ObjectCubemap};
use crate::devices::devices::{DeviceRest, MachineLock, device_position, placed_device_rest};
use crate::game::game_rules::GameRules;
use crate::math::random_math::Random;
use crate::models::models::{ModelVariant, VariantRoll};
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::light_locations::LightOwner;
use crate::objects::object_change_colors::ColorPick;
use crate::objects::object_definitions::{ObjectDefinition, ObjectModel, ObjectRole, ShadowKind};
use crate::objects::object_functions::names::{FunctionName, FunctionValue};
use crate::objects::object_functions::read::FunctionInputs;
use crate::objects::object_functions::state::{FunctionDriver, ObjectFunctionState};
use crate::objects::object_markers::{MarkerAt, MarkerFallback, MarkerRule, MarkerUse};
use crate::objects::object_rest_pose::stored_poses;
use crate::objects::object_rules::VariantRule;
use crate::objects::object_types::{object_type_definitions, object_type_of_tag};
use crate::objects::objects_halo1::VehiclePhysics;
use crate::objects::placed_state::{Life, PlacedState, dead_region_states, region_in_state};
use crate::physics::collisions::BspPointQuery;
use crate::scenario::scenario::{BspPolicy, ObjectIdSource, Placement, ScenarioModel, Symmetry};
use crate::scenario::scenario_constants::{BspIndex, BspMask, PlacementSlot};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;
use crate::units::units::arm_unit;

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
    /// Its placement was deleted, or stopped being created, since the level
    /// was opened: nothing of it is there, but its row keeps its index.
    pub gone: bool,
}

/// The objects Sapien creates for the active BSPs, in the placements' order.
pub fn objects_create_from_scenario(m: &ScenarioModel, active: BspMask, o: &CreationOptions, q: &dyn BspPointQuery) -> Vec<CreatedObject> {
    let mut created: Vec<CreatedObject> = Vec::new();
    // Name → the created object's BSPs.
    let mut names: HashMap<u16, BspMask> = HashMap::new();

    if m.family == GameFamily::Halo3 && m.game == GameId::Halo3Odst {
        let placements: Vec<(usize, &Placement)> = m.placements.living().map(|(slot, p)| (slot.at(), p.as_ref())).collect();
        let startup = placements.iter().filter(|(_, p)| p.flags.startup && !p.flags.not_automatically);
        let zone = placements.iter().filter(|(_, p)| !p.flags.startup && !p.flags.not_automatically);
        // The editor walks rows of a block in ascending order
        // (0x1400CD5F0 → 0x1400CD760 → 0x1409FC4B0). A manual child
        // can use an already live parent, including one from either pass.
        let manual = placements.iter().filter(|(_, p)| o.not_automatically && p.flags.not_automatically);

        for &(i, p) in startup.chain(zone).chain(manual) {
            let parent = p.parent.as_ref().filter(|_| p.flags.not_automatically).and_then(|r| parent_bsps(m, r.name, active, &names));
            try_create(m, i, p, active, o, q, parent, &mut names, &mut created);
        }
    } else {
        let mut deferred = Vec::new();
        for (slot, p) in m.placements.living() {
            let i = slot.at();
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
    let mut order = vec![usize::MAX; m.placements.slots()];
    for (at, (slot, _)) in m.placements.living().enumerate() {
        order[slot.at()] = at;
    }
    created.sort_by_key(|c| order[c.placement as usize]);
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
    created.push(CreatedObject { placement: i as u32, bsps, device_position: device_position(m, p), gone: false });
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
        q.bsp_containing(active, bounding_center(p, offset))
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
/// S `0x9DCD10`). `[divergence]` Scenery whose model has `new damage info`
/// is also always created (S `0x9DD010`); that needs the definition and is
/// not read here, so such scenery is there only on its origin BSP.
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

/// The BSPs whose volume holds the placement's bounding-sphere center, or
/// whose collision the sphere touches (`position_bits`, H3 T
/// `0x140D23F40`; Reach `calculate_object_creation_bsp_attachment`). Without
/// the definition's bounds, the position itself.
fn position_bits(p: &Placement, active: BspMask, q: &dyn BspPointQuery) -> BspMask {
    let (center, radius) = match p.bounds {
        Some((offset, r)) => (bounding_center(p, offset), r * p.scale_or_one()),
        None => (p.position, 0.0),
    };
    let mut bits = q.bsps_touching_sphere(active, center, radius);
    if let Some(b) = q.bsp_containing(active, center) {
        bits = bits.with(b);
    }
    BspMask(bits.0 & active.0)
}

/// The bounding offset carried through the placement's rotation and scale
/// (forward/left/up from yaw, pitch, roll: H3 G `0x1800A1540`).
fn bounding_center(p: &Placement, offset: RealPoint3d) -> RealPoint3d {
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
/// center in one; failing that, the sphere touching an active BSP's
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
    let collision: &dyn BspPointQuery = &*level.collision;
    let bsps = odst_attachment(p, active, collision);
    let startup = p.flags.startup && !p.flags.not_automatically;
    let parent = p.parent.as_ref().and_then(|parent| parent_bsps(m, parent.name, active, names));
    let attached = !bsps.is_empty() && (!p.flags.not_automatically || options.not_automatically);
    if !(startup || parent.is_some() || attached) {
        return OdstRefreshResult::Absent;
    }
    if !halo3_in_active_bsp(p, active, collision) {
        return if startup && same_live_definition { OdstRefreshResult::KeptStartup } else { OdstRefreshResult::Absent };
    }
    OdstRefreshResult::Placed(CreatedObject { placement, bsps, device_position: device_position(m, p), gone: false })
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
///    center or touched by the sphere (`position_bits`, T `0x140D23F40`),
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
    for (k, sky) in Arc::make_mut(&mut m.skies).iter_mut().enumerate() {
        if family != GameFamily::Halo3 && !sky.active_on_bsps.is_empty() {
            continue;
        }
        for (bsp, clusters) in cluster_skies {
            let used = clusters.iter().any(|c| c.is_some_and(|c| c as usize == k));
            sky.active_on_bsps = if used { sky.active_on_bsps.with(*bsp) } else { BspMask(sky.active_on_bsps.0 & !BspMask::single(*bsp).0) };
        }
    }
    let slots: Vec<PlacementSlot> = m.placements.living().map(|(slot, _)| slot).collect();
    // A row whose flags stand is left alone, so that it stays shared.
    let attach = |m: &mut ScenarioModel, slot: PlacementSlot, flags: BspMask| {
        if m.placements[slot].stored_can_attach != flags {
            m.placements.edit(slot).stored_can_attach = flags;
        }
    };
    // 2. Placements without a parent.
    for &slot in &slots {
        let p = &m.placements[slot];
        if p.parent.is_some() {
            continue;
        }
        let flags = match family {
            GameFamily::Halo3 => halo3_attachment_flags(p, mask, q),
            GameFamily::Halo1 | GameFamily::Halo2 | GameFamily::Reach | GameFamily::Halo4 => match p.bsp_policy {
                BspPolicy::ManualBspPlacement => p.manual_bsps,
                _ => {
                    let extra = if family == GameFamily::Reach { BspMask(p.stored_can_attach.0 | policy_bits(p).0) } else { policy_bits(p) };
                    BspMask(position_bits(p, mask, q).0 | extra.0)
                }
            },
        };
        attach(m, slot, flags);
    }
    // 3. Placements with a parent, through their chain to the ultimate parent.
    for &slot in &slots {
        let p = &m.placements[slot];
        let Some(parent) = p.parent.as_ref().map(|r| r.name) else { continue };
        let own = if matches!(family, GameFamily::Halo3 | GameFamily::Reach) { policy_bits(p) } else { p.manual_bsps };
        let flags = BspMask(own.0 | parent_flags(m, parent, 0).0);
        attach(m, slot, flags);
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
    let Some(p) = m.object_names.get(name as usize).and_then(|n| n.placement).and_then(|i| m.placements.get(i as usize)).filter(|p| !p.gone) else {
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
// The objects of a level, or of one definition opened alone
//
// One pass for seven games (2-h3-placed §1.5, `object_placement_create`'s
// field application, H3 G `0x18037867C`). [`level_objects`] keeps of each
// created object what the game knows of it ([`LevelObject`]):
//
// - its world matrix from the placement's yaw, pitch and roll (G
//   `0x1800A1540` → `0x18011FCE8`, `euler_basis`) and `scale > 0 ? scale :
//   1`; in Halo CE that of its model ([`placed_object_transform`]); a child
//   is attached to its parent's marker (`object_attach_to_marker`, G
//   `0x180343FF8`);
// - its variant (`variant name`, else the definition's `default model
//   variant`, Ares `objects.cpp:3804`), and what each region of its render
//   model draws of it: one roll per object, kept with it
//   ([`VariantRoll`]);
// - its change colors: the placement's, else the definition's, picked by the
//   place it is made at (`object_change_colors`);
// - its life and, of a vehicle, whether it stands open ([`PlacedState`]);
// - devices at rest: the position and power their groups give (§12);
// - whether it casts a shadow, and whose sphere it fades by
//   ([`ObjectFade`]);
// - its dynamic cubemap: the nearest entry of the list of the cluster that
//   holds its bounding sphere's center (Ares `cubemaps/cubemap_sample.cpp:68`,
//   G `sub_1802B6BC8`), blend 1 for a still view;
// - its stored pose, where the game keeps it (`object_rest_pose`);
// - its functions at any moment.
//
// `not placed` and `not automatically` change nothing here: an object that is
// shown at all runs its lights and effects. Sapien makes it as any other: Halo
// CE's never reads the flag (0x4DC800, 0x4A2A90), and with the option on Halo 2
// (0x9DBA70), Halo 3 (0x14095F890), ODST (0x1409FC4B0) and Reach (0x141099480)
// hand it to the ordinary `object_new`. So does Halo 4 (0x14122B420).
//
// Order of the rows: the created objects, the skies, then what those make
// (`object_create_children`, Ares `objects.cpp:6147`;
// `unit_add_initial_weapons`, Halo CE `0x5545B0`, Halo 2 `0x9E5F50`, Reach
// `0x1410A8250`), each after its maker. Sound scenery has a row too, without a
// model.
//
// The list holds no renderer type: the renderer builds its instance table
// (region masks, distances, scene instances and their attachments) from it.

/// A placement's world matrix: the placement's axes (`euler_basis`, H3 G
/// `0x1800A1540`: forward, left, up) scaled by `scale_or_one`, at its
/// position.
pub fn placement_transform(p: &Placement) -> [f32; 12] {
    frame(euler_basis(p.rotation), p.position.to_array(), p.scale_or_one())
}

/// The transform a placement gives the model of its object:
/// [`placement_transform`], which in Halo CE goes through the object's
/// `physics` and its `origin offset`. A change of the definition or of the
/// placement's rotation changes both.
pub fn placed_object_transform(p: &Placement, game: GameId, tags: &Tags) -> [f32; 12] {
    let place = placement_transform(p);
    match game {
        GameId::HaloCe => p.definition.as_ref().map_or(place, |definition| Halo1Stand::read(definition, tags).stand(&place)),
        GameId::Halo2
        | GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => place,
    }
}

/// What lies between a Halo CE object's place and its model's origin
/// (`0x4A7930` builds node 0 from the place, minus the physics' `center of
/// mass`, plus the `origin offset`, each turned with the object).
///
/// Of the center of mass only the sideways part is taken. Sapien puts an
/// object with physics half its bounding radius above its placement
/// (`0x4DC800`) and lets it fall; at rest its origin stands about on the
/// floor, which is where a placement's height is.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Halo1Stand {
    center_of_mass: [f32; 3],
    origin_offset: [f32; 3],
}

impl Halo1Stand {
    fn read(definition: &TagReference, tags: &Tags) -> Self {
        let Some(tag) = tags.noted(tags.tag(definition)) else { return Self::default() };
        let root = tag.root();
        let physics = root.holder_of("physics").and_then(|object| object.reference("physics"));
        Self {
            center_of_mass: physics
                .and_then(|physics| tags.noted(tags.runtime::<VehiclePhysics>(physics, &())))
                .map_or([0.0; 3], |physics| physics.center_of_mass),
            origin_offset: root.holder_of("origin offset").map_or([0.0; 3], |object| object.read_point3d("origin offset").to_array()),
        }
    }

    fn stand(&self, place: &[f32; 12]) -> [f32; 12] {
        let [x, y, _] = transform_vector(place, self.center_of_mass);
        let mut stands = *place;
        stands[9] -= x;
        stands[10] -= y;
        compose(&stands, &translation(self.origin_offset))
    }
}

/// Index in [`LevelObjects::objects`]. Never reused and never shifted while a
/// world lives: an added object is appended, a deleted one keeps its row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct ObjectIndex(pub u32);

impl ObjectIndex {
    /// The index as an index of a table by object.
    pub fn at(self) -> usize {
        self.0 as usize
    }

    /// The handle the game gives an object made as this one of a fresh table:
    /// the index, and above it the table's counter, one more for each object.
    /// The counter starts at the first two letters of the table's name,
    /// `object`, with the top bit set, and goes round to 0x8000 (Ares
    /// `memory/data.cpp:347`, `:1098`; the wrap Halo 2 Sapien `0x60C2B0`,
    /// Halo 4 `0x140224C50`). An object the game made and dropped before it
    /// moves the game's counter on, not ours.
    pub fn handle(self) -> u32 {
        const START: u32 = u16::from_le_bytes(*b"ob") as u32 & 0x7FFF;
        let counter = 0x8000 | (START.wrapping_add(self.0) & 0x7FFF);
        counter << 16 | self.0 & 0xFFFF
    }
}

/// Who made an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectOrigin {
    /// `created`: index in `Level::objects`; `placement`: index in
    /// `ScenarioModel::placements`.
    Placed { created: u32, placement: u32 },
    /// A model variant's child: element of the variant's `objects`.
    VariantChild { element: u16 },
    /// A weapon in a unit's hand (`0` right, `1` left), or an equipment on it
    /// ([`STOWED`]).
    Held { hand: u8 },
    /// Index in `ScenarioModel::skies`.
    Sky { index: u8 },
    /// A flock's member, an imposter's stand-in: drawn and stepped, not in the
    /// scenario.
    Made,
    /// The root of an object preview.
    Opened,
}

/// [`ObjectOrigin::Held`]'s `hand` of an equipment that a unit wears.
pub const STOWED: u8 = 2;

/// Whose bounding sphere and whose distances decide how far an object is seen.
/// The distances are [`ObjectDefinition::distances`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ObjectFade {
    /// Seen at any distance: a sky.
    #[default]
    None,
    /// Its own (Reach `0x140A541B0`, `0x140A53C30`; Halo 4 `0x140B46CA0`,
    /// `0x140ADF560`; Halo 2 Anniversary `0x140B4B3A0`, `0x140ADDC90`).
    Own,
    /// Its root's (`visibility_render_objects_compute_lod_transparency`, Ares
    /// `visibility_render_objects.cpp:299`).
    Root,
}

impl ObjectFade {
    /// An object's in `game`, but a sky's.
    pub fn of(game: GameId) -> Self {
        match game {
            // Halo 2 0x81B3F0 reads the root's fade distances for attachments.
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => Self::Root,
            GameId::HaloCe
            | GameId::Halo2Amp
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => Self::Own,
        }
    }
}

/// One created object, drawn or not.
#[derive(Debug, Clone)]
pub struct LevelObject {
    pub origin: ObjectOrigin,
    pub kind: ObjectType,
    /// An index into [`LevelObjects::definitions`].
    pub definition: Option<u32>,
    /// An index into [`LevelObjects::models`].
    pub model: Option<u32>,
    pub name: Option<String>,
    /// The variant asked for, else the definition's default (empty: the
    /// model's base selection). Halo CE: the `desired permutation`, a number.
    pub variant: String,
    /// What its random choices are drawn from: the placement's `unique id`,
    /// never its index or its place, so that adding, deleting or moving an
    /// object changes no other. Halo CE has no id: the placement's index.
    pub roll: VariantRoll,
    /// Per render model region, the permutation it draws (`None`: the region
    /// draws nothing).
    pub permutations: Arc<[Option<u16>]>,
    /// The render model instances its variant's instance group chooses
    /// (`model_select_initial_instances`): a group NONE all, no variant none.
    pub instances: u128,
    /// The colors it was made with; its functions work on them.
    pub change_colors: [[f32; 3]; 4],
    /// Halo 4 and Halo 2 Anniversary's four numbers of the creation position.
    /// No draw reader is known.
    pub random_numbers: [f32; 4],
    /// At rest.
    pub transform: [f32; 12],
    /// At rest.
    pub sphere: BoundingSphere,
    /// The object it hangs on. `None` also for a child of a sky: its transform
    /// is what the sky's marker gives, and it is a root of its own
    /// ([`sky_children`](crate::scenario::scenario_sky::sky_children) finds its
    /// sky).
    pub parent: Option<ObjectIndex>,
    /// The ultimate parent; itself for a root.
    pub root: ObjectIndex,
    /// How it hangs on its parent; `None` for a root. Follows the parent's
    /// pose.
    pub attach: Option<AttachedTo>,
    pub bsps: BspMask,
    /// The stored location, including the game's retry if the center is outside.
    pub cluster: Option<ClusterReference>,
    pub device: Option<DeviceRest>,
    pub placed: PlacedState,
    pub casts_shadow: bool,
    pub cubemap: Option<ObjectCubemap>,
    pub fade: ObjectFade,
    /// The pose stored with its placement, where the game keeps it
    /// (`object_rest_pose`): its skinning rows in object space, three a node.
    /// `None`: the default pose.
    pub pose: Option<Arc<[[f32; 4]]>>,
    pub functions: Arc<ObjectFunctionState>,
}

/// Where an object hangs on its parent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttachedTo {
    /// The parent's.
    pub node: u16,
    /// The object's transform in the space of that node.
    pub local: [f32; 12],
}

impl LevelObject {
    /// Sound ranges and computed physics bounds replace the node-relative
    /// sphere both at initial cluster assignment and in later pose updates.
    pub(super) fn uses_stored_sphere(&self, definition: &ObjectDefinition) -> bool {
        self.kind == ObjectType::SoundScenery
            || (matches!(&definition.role, ObjectRole::Crate(Some(_))) && self.sphere != definition.bounds.world(&self.transform))
    }

    pub fn random_numbers(&self) -> [f32; 4] {
        self.random_numbers
    }
}

/// Halo 4 `0x14121BC20` and Halo 2 Anniversary `0x1411D81C0`, from `object_new`.
fn creation_random_numbers(game: GameId, [x, y, z]: [f32; 3]) -> [f32; 4] {
    match game {
        GameId::Halo4 | GameId::Halo2Amp => {
            const SHIFT: f32 = 0.793_151;
            std::array::from_fn(|index| {
                let sum = (x + SHIFT) * 315.893_13 + y * 587.129_46 + z * 744.124_15 + (index as f32 + SHIFT) * 431.853_4;
                sum.abs().fract()
            })
        }
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach
        | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => [0.0; 4],
    }
}

/// The objects of a level (all games), or of an object preview (index 0 is the
/// opened object, then what it carries), with the definitions and models they
/// index.
#[derive(Clone)]
pub struct LevelObjects {
    pub game: GameId,
    /// The scenario's north in radians, for object compass functions.
    pub local_north: f32,
    pub objects: Vec<LevelObject>,
    pub definitions: Vec<Arc<ObjectDefinition>>,
    pub models: Vec<Arc<ObjectModel>>,
    pub warnings: Vec<String>,
}

/// No objects. The game is Halo 3's until its maker says which.
impl Default for LevelObjects {
    fn default() -> Self {
        Self { game: GameId::Halo3, local_north: 0.0, objects: Vec::new(), definitions: Vec::new(), models: Vec::new(), warnings: Vec::new() }
    }
}

/// The most links a chain of parents is followed. A chain that closes on
/// itself ends here.
const LONGEST_PARENT_CHAIN: usize = 16;

impl LevelObjects {
    pub fn definition_of(&self, object: ObjectIndex) -> Option<&Arc<ObjectDefinition>> {
        self.definitions.get(self.get(object)?.definition? as usize)
    }

    pub fn model_of(&self, object: ObjectIndex) -> Option<&Arc<ObjectModel>> {
        self.models.get(self.get(object)?.model? as usize)
    }

    pub fn get(&self, object: ObjectIndex) -> Option<&LevelObject> {
        self.objects.get(object.at())
    }

    pub fn iter(&self) -> impl Iterator<Item = (ObjectIndex, &LevelObject)> {
        self.objects.iter().enumerate().map(|(at, object)| (ObjectIndex(at as u32), object))
    }

    /// The object placement `placement` stands for now: the last one made of
    /// it, since a deleted object keeps its row and an undo makes another.
    pub fn of_placement(&self, placement: u32) -> Option<ObjectIndex> {
        let made_of = |object: &LevelObject| matches!(object.origin, ObjectOrigin::Placed { placement: own, .. } if own == placement);
        self.objects.iter().rposition(made_of).map(|at| ObjectIndex(at as u32))
    }

    /// The `Level::objects` index of the placed object that `object` came with:
    /// its own, or for one no placement made (a model variant's child, a held
    /// weapon) that of the object it was made with, up the chain of parents;
    /// `None` for a sky or a flock's member.
    pub fn created_with(&self, object: ObjectIndex) -> Option<u32> {
        let mut at = object;
        for _ in 0..LONGEST_PARENT_CHAIN {
            let row = self.get(at)?;
            if let ObjectOrigin::Placed { created, .. } = row.origin {
                return Some(created);
            }
            at = row.parent?;
        }
        None
    }

    /// What a light attached to `object` is located by where its own point is
    /// in no cluster: the object's ultimate parent's
    /// [`object_attached_sphere`](crate::objects::objects::object_attached_sphere)
    /// and position.
    pub fn light_owner(&self, object: ObjectIndex) -> Option<LightOwner> {
        let root_index = self.get(object)?.root;
        let root = self.get(root_index)?;
        let descendants = self.iter().filter(|&(at, object)| object.root == root_index && at != root_index);
        Some(LightOwner {
            sphere: crate::objects::objects::object_attached_sphere(&root.sphere, descendants.map(|(_, object)| object.sphere)),
            position: position_of(&root.transform),
        })
    }

    /// What `object` hangs on, from its parent up.
    pub fn ancestors(&self, object: ObjectIndex) -> impl Iterator<Item = ObjectIndex> {
        let parent = |&at: &ObjectIndex| self.get(at).and_then(|object| object.parent);
        std::iter::successors(parent(&object), parent).take(LONGEST_PARENT_CHAIN)
    }

    /// `object` and everything whose parent chain reaches it, ascending: what
    /// moves with it.
    pub fn family(&self, object: ObjectIndex) -> Vec<ObjectIndex> {
        let parent = |at: usize| self.objects.get(at).and_then(|object| object.parent).map(ObjectIndex::at);
        (0..self.objects.len()).filter(|&at| chain_reaches(parent, at, object.at())).map(|at| ObjectIndex(at as u32)).collect()
    }

    /// Value of `name` at `time` (seconds on the world clock, 0 = the still
    /// view), a pure function of time: any reader may ask for any moment. Frame
    /// code reads `ObjectStates` instead.
    pub fn function_at(&self, object: ObjectIndex, name: FunctionName, time: f64) -> FunctionValue {
        self.get(object).map_or(FunctionValue::OFF, |object| object.functions.value_at(name, time))
    }

    /// Rest frame of a marker by `rule`; the first one only.
    pub fn marker_at_rest(&self, object: ObjectIndex, name: &str, rule: &MarkerRule) -> Option<MarkerAt> {
        let row = self.get(object)?;
        let found = match self.model_of(object) {
            Some(model) => model.find(object, name, &row.permutations, rule),
            None => ObjectModel::default().find(object, name, &[], rule),
        };
        found.into_iter().next()
    }

    /// Node `node` of `object` in the object's own space, as it stands at rest.
    fn node_at_rest(&self, object: ObjectIndex, node: u16) -> [f32; 12] {
        let pose = self.get(object).and_then(|object| object.pose.as_deref());
        self.model_of(object).and_then(|model| node_at_rest(&model.nodes, pose, usize::from(node))).unwrap_or(IDENTITY_TRANSFORM)
    }

    /// The index of `definition`, added where the table lacks it.
    fn add_definition(&mut self, definition: Arc<ObjectDefinition>) -> u32 {
        add_shared(&mut self.definitions, definition)
    }

    /// The index of `model`, added where the table lacks it.
    fn add_model(&mut self, model: Arc<ObjectModel>) -> u32 {
        add_shared(&mut self.models, model)
    }

    /// The functions of `object` from what its row says of it: its place in the
    /// table, its definition, its variant, its life and its device. A model
    /// variant's child asks its parent for a name it does not answer itself,
    /// what a unit holds asks it for the few its game passes on. A gear is
    /// driven by whoever has its clip, whose frames its turn depends on.
    fn functions_of(&self, object: ObjectIndex) -> Option<Arc<ObjectFunctionState>> {
        let row = self.get(object)?;
        let definition = self.definition_of(object);
        let variant = definition.and_then(|definition| Some((definition.variant_index(&row.variant)?, definition.variants.len())));
        let mut inputs = FunctionInputs::at_rest(object, row.kind, row.placed, variant, row.device, self.game);
        match self.game {
            GameId::HaloCe | GameId::Halo2 => {}
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp
            | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
                let root = compose(&row.transform, &self.node_at_rest(object, 0));
                inputs.set_compass(&root, self.local_north);
            }
        }
        let functions = ObjectFunctionState::new(definition.and_then(|definition| definition.functions.clone()), inputs, object);
        let maker = row.parent.and_then(|maker| self.get(maker)).map(|maker| maker.functions.clone());
        let asks = match (row.origin, maker) {
            (ObjectOrigin::VariantChild { .. }, Some(maker)) => functions.child_of(maker, 0.0),
            (ObjectOrigin::Held { .. }, Some(holder)) => functions.held_by(holder, GameRules::of(Some(self.game)).sound.held_weapon_exports, 0.0),
            (
                ObjectOrigin::Placed { .. }
                | ObjectOrigin::Sky { .. }
                | ObjectOrigin::VariantChild { .. }
                | ObjectOrigin::Held { .. }
                | ObjectOrigin::Made
                | ObjectOrigin::Opened,
                _,
            ) => functions,
        };
        // `item_new` gives a placed equipment no owner: it lies loose. What a
        // unit wears or a model carries is no pickup, and one opened alone
        // waits to be used.
        if let (ObjectOrigin::Placed { .. }, Some(ObjectRole::Equipment(equipment))) = (row.origin, definition.map(|definition| &definition.role)) {
            return Some(Arc::new(asks.with_driver(FunctionDriver::Equipment(equipment.clone()), 0.0)));
        }
        Some(Arc::new(asks))
    }

    /// What `object` draws when its roll is `roll`. Halo 2's damage takes no
    /// roll, so a region that death changed (it draws something else than its
    /// own roll gave it) keeps what it draws.
    fn permutations_rolled(&self, object: &LevelObject, roll: VariantRoll) -> Arc<[Option<u16>]> {
        let Some(model) = object.model.and_then(|model| self.models.get(model as usize)) else {
            return object.permutations.clone();
        };
        let definition = object.definition.and_then(|definition| self.definitions.get(definition as usize));
        let variant = definition.and_then(|definition| variant_of(definition, &object.variant));
        let rolled = model.region_permutations(variant.as_deref(), roll);
        match object.placed.life {
            Life::Alive => rolled,
            Life::PlacedDead => {
                let stood = model.region_permutations(variant.as_deref(), object.roll);
                let regions = rolled.iter().zip(stood.iter()).zip(object.permutations.iter());
                regions.map(|((rolled, stood), draws)| if draws == stood { *rolled } else { *draws }).collect()
            }
        }
    }

    /// A child of `parent` that hangs from `at` by its own marker `connection`:
    /// what a unit holds in `hand`, or wears ([`STOWED`]). It has its default
    /// variant, a roll of its own and every column a row has, and what it makes
    /// itself stands behind it. `None`: `tag` is no object of the game.
    pub(crate) fn add_held(&mut self, parent: ObjectIndex, hand: u8, tag: &TagReference, at: &MarkerAt, connection: &str, tags: &Tags) -> Option<ObjectIndex> {
        let mut pass = ObjectPass::over(std::mem::take(self), None, ObjectInputs { cubemaps: &[], held_weapons: false }, tags);
        let made = pass.child(parent, &NewChild { origin: ObjectOrigin::Held { hand }, tag, variant: "", salt: HELD_SALT | u32::from(hand) }, at, connection);
        pass.make_children(None);
        pass.finish();
        *self = pass.out;
        made
    }
}

/// Tells what a unit holds from its variant's children, whose number is a `u16`.
const HELD_SALT: u32 = 1 << 16;

/// The index of `item` in `list`, by address; pushed where it is not there.
fn add_shared<T>(list: &mut Vec<Arc<T>>, item: Arc<T>) -> u32 {
    let at = list.iter().position(|held| Arc::ptr_eq(held, &item)).unwrap_or_else(|| {
        list.push(item);
        list.len() - 1
    });
    at as u32
}

/// A transform's position.
fn position_of(transform: &[f32; 12]) -> [f32; 3] {
    [transform[9], transform[10], transform[11]]
}

/// Node `node` of a model with `nodes`, in object space: as `pose`'s skinning
/// rows put it, else in the default pose.
fn node_at_rest(nodes: &[RenderModelPreviewNode], pose: Option<&[[f32; 4]]>, node: usize) -> Option<[f32; 12]> {
    let bind = affine_inverse(&rows_to_columns(nodes.get(node)?.inverse_bind));
    Some(match pose.and_then(|rows| rows.get(node * 3..node * 3 + 3)) {
        Some([x, y, z]) => compose(&rows_to_columns([*x, *y, *z]), &bind),
        _ => bind,
    })
}

/// A 3×4 row-major matrix as a column-major affine one.
fn rows_to_columns(r: [[f32; 4]; 3]) -> [f32; 12] {
    [r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1], r[0][2], r[1][2], r[2][2], r[0][3], r[1][3], r[2][3]]
}

/// Whether `index`'s chain of parents reaches `target` (itself counts).
fn chain_reaches(parent: impl Fn(usize) -> Option<usize>, index: usize, target: usize) -> bool {
    let mut at = index;
    for _ in 0..=LONGEST_PARENT_CHAIN {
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

/// The variant `definition` has under `name`. Halo CE's models have none: there
/// the name is a number that the permutations' own names end in
/// ([`VariantRule::ByNumber`]).
fn variant_of<'d>(definition: &'d ObjectDefinition, name: &str) -> Option<Cow<'d, ModelVariant>> {
    match GameRules::of(Some(definition.game)).objects.variants {
        VariantRule::ByNumber => (!name.is_empty()).then(|| Cow::Owned(ModelVariant { name: name.to_owned(), ..ModelVariant::default() })),
        VariantRule::Weighted | VariantRule::ChosenState => definition.variant(name).map(Cow::Borrowed),
    }
}

/// Whether an edit makes `game` roll an object's permutations again. Halo 2's
/// Sapien makes an edited object anew (`editor_scenario_object_refresh`
/// `0x9DBA70`); the others keep it.
fn rolls_at_edits(game: GameId) -> bool {
    match game {
        GameId::Halo2 => true,
        GameId::HaloCe
        | GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => false,
    }
}

/// What a level gives the pass beside its placements.
#[derive(Clone, Copy)]
pub struct ObjectInputs<'a> {
    /// Per `Level::bsps` index (position), its clusters' cubemap lists.
    pub cubemaps: &'a [Option<ClusterCubemaps>],
    /// Whether living units hold the first weapon their definition names.
    pub held_weapons: bool,
}

/// Every object the game creates, in creation order, seven games; sound scenery
/// and effect scenery have rows too. Reads definitions through `tags`; order of
/// the result does not depend on threads.
pub fn level_objects(level: &Level, inputs: &ObjectInputs<'_>, tags: &Tags) -> LevelObjects {
    let empty = LevelObjects { game: level.scenario.game, ..LevelObjects::default() };
    build_objects(ObjectsLevel::of(level), inputs, None, &[], empty, tags)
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
    pub objects: &'a [CreatedObject],
}

impl<'a> ObjectsLevel<'a> {
    /// `level` as it loaded.
    pub fn of(level: &'a Level) -> Self {
        Self { level, scenario: &level.scenario, objects: &level.objects }
    }
}

/// The pass of [`level_objects`] into `out`, which holds no object yet and the
/// definitions and models already read, over the created objects `keep` marks
/// (by `Level::objects` index; `None`: every one). [`single_object`] runs this
/// same pass over its subset, so the two cannot drift.
fn build_objects(
    edited: ObjectsLevel<'_>,
    inputs: &ObjectInputs<'_>,
    keep: Option<&[bool]>,
    rolls: &[Option<VariantRoll>],
    mut out: LevelObjects,
    tags: &Tags,
) -> LevelObjects {
    out.local_north = edited.scenario.settings.local_north;
    let mut pass = ObjectPass::over(out, Some(edited.level), *inputs, tags);
    let hangs = pass.place(edited, keep, rolls);
    pass.skies(edited.level);
    // Before anything hangs on them: a marker lies where the pose has it.
    let LevelObjects { objects, definitions, models, warnings, .. } = &mut pass.out;
    stored_poses(edited.scenario, objects, definitions, models, tags, warnings);
    for index in 0..pass.out.objects.len() {
        if pass.out.objects[index].pose.is_some() {
            pass.set_functions(ObjectIndex(index as u32));
        }
    }
    pass.hang(edited.scenario, &hangs);
    drop(hangs);
    pass.make_children(None);
    pass.finish_with_scenario(Some(edited.scenario));
    pass.out
}

/// What the user picked for an opened object. `None`: what the game would take.
/// A reference without a path is nothing: an empty hand.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectPicks {
    pub variant: Option<String>,
    pub primary: Option<TagReference>,
    pub secondary: Option<TagReference>,
    pub equipment: Option<TagReference>,
    /// Halo CE and Halo 2 level of detail; `None` the finest.
    pub detail_level: Option<usize>,
}

/// One definition opened alone: the root, its variant children, the weapons and
/// equipment `picks` name. It stands at the origin, takes the likeliest of
/// every choice, and a device is powered and closed.
pub fn opened_object(definition: &TagReference, picks: &ObjectPicks, tags: &Tags) -> Result<LevelObjects, String> {
    let root = tags.runtime::<ObjectDefinition>(definition, &()).map_err(|error| format!("{}: {error}", definition.path))?;
    let out = LevelObjects { game: root.game, ..LevelObjects::default() };
    let mut pass = ObjectPass::over(out, None, ObjectInputs { cubemaps: &[], held_weapons: true }, tags);
    let mut row = pass.row(&NewObject {
        origin: ObjectOrigin::Opened,
        kind: root.kind,
        definition: Some(definition),
        variant: picks.variant.as_deref().unwrap_or(""),
        roll: VariantRoll::Likeliest,
        own_colors: None,
        made_at: [0.0; 3],
        placed: PlacedState::default(),
    });
    row.device = matches!(root.role, ObjectRole::Device(_)).then_some(DeviceRest {
        position: 0.0,
        power: 1.0,
        reversed: false,
        machine: (root.kind == ObjectType::Machine).then(MachineLock::default),
    });
    let opened = pass.push(row);
    pass.make_children(Some(opened));

    if let ObjectRole::Unit(unit) = &root.role {
        let weapons = [picked(picks.primary.as_ref(), unit.weapons.first()), picked(picks.secondary.as_ref(), None)];
        if weapons.iter().any(Option::is_some) {
            arm_unit(&mut pass.out, opened, weapons, tags);
        }
        if let Some(equipment) = picked(picks.equipment.as_ref(), None) {
            stow_equipment(&mut pass.out, opened, equipment, tags);
        }
    }
    pass.finish();
    Ok(pass.out)
}

/// What `pick` says, else the unit's `own`; nothing for a reference without a
/// path.
fn picked<'t>(pick: Option<&'t TagReference>, own: Option<&'t TagReference>) -> Option<&'t TagReference> {
    pick.or(own).filter(|tag| !tag.path.is_empty())
}

/// Hang `equipment` on `unit` where it wears it while it is not used: its
/// marker `equipment_stow_anchor` on the unit's `unit stow marker name` (Reach,
/// Halo 4 and Halo 2 Anniversary). One that names no such marker, or one the
/// unit lacks, is not seen on it.
fn stow_equipment(objects: &mut LevelObjects, unit: ObjectIndex, equipment: &TagReference, tags: &Tags) {
    let seen = MarkerRule { empty: MarkerFallback::None, missing: MarkerFallback::None, most: 1 };
    let Some(tag) = tags.noted(tags.tag(equipment)) else { return };
    let root = tag.root();
    let marker = root.holder_of("unit stow marker name").map_or("", |holder| holder.string_id("unit stow marker name"));
    if let Some(at) = objects.marker_at_rest(unit, marker, &seen) {
        objects.add_held(unit, STOWED, equipment, &at, "equipment_stow_anchor", tags);
    }
}

/// An object no placement names: a creature of a flock, an imposter's stand-in.
#[derive(Debug, Clone)]
pub struct MadeObject {
    pub definition: TagReference,
    /// Empty: the definition's default.
    pub variant: String,
    pub transform: [f32; 12],
}

impl LevelObjects {
    /// Append `made` as roots, one index each in their order, and after them
    /// what those make. They get all an object gets: a roll and, for life, the
    /// change colors of their first position (creatures of a flock are made with
    /// `object_new` like any other, Halo 3 `0x1401644E0`), with `level` also
    /// the cluster and cubemap of the place they stand in: without a cluster no
    /// view collects an object, nor what it carries. They stand in every BSP;
    /// whoever moves one says in which cluster it is.
    pub fn add_made(&mut self, made: &[MadeObject], level: Option<(&Level, &[Option<ClusterCubemaps>])>, tags: &Tags) -> Vec<ObjectIndex> {
        if made.is_empty() {
            return Vec::new();
        }
        let (level, cubemaps) = level.map_or((None, &[][..]), |(level, cubemaps)| (Some(level), cubemaps));
        let mut pass = ObjectPass::over(std::mem::take(self), level, ObjectInputs { cubemaps, held_weapons: true }, tags);
        let mut out = Vec::with_capacity(made.len());
        for object in made {
            let place = position_of(&object.transform);
            let mut row = pass.row(&NewObject {
                origin: ObjectOrigin::Made,
                // No object's tag reads as no definition below.
                kind: object_type_of_tag(pass.out.game, &object.definition).unwrap_or(ObjectType::Placeholder),
                definition: Some(&object.definition),
                variant: &object.variant,
                roll: VariantRoll::Seeded(Random::seeded(&place.map(f32::to_bits)).0),
                own_colors: None,
                made_at: place,
                placed: PlacedState::default(),
            });
            row.transform = object.transform;
            out.push(pass.push(row));
        }
        pass.make_children(None);
        pass.finish();
        *self = pass.out;
        out
    }
}

/// How deep model variant children nest before creation stops (a variant
/// naming its own object would otherwise never end).
const MAX_VARIANT_CHILD_DEPTH: u8 = 4;

/// The object's origin, whatever the name: where a placed child hangs whose
/// parent lacks its marker in a game that has no other place for it.
const AT_ORIGIN: MarkerRule = MarkerRule { empty: MarkerFallback::Origin, missing: MarkerFallback::Origin, most: 1 };

/// What a new object is made of, before its definition has its say.
struct NewObject<'n> {
    origin: ObjectOrigin,
    kind: ObjectType,
    definition: Option<&'n TagReference>,
    /// Empty: the definition's default.
    variant: &'n str,
    roll: VariantRoll,
    /// Its placement's `active change colors`, which win.
    own_colors: Option<&'n [RealRgbColor; 4]>,
    /// Where it is made, before it hangs on a parent: what picks its other
    /// change colors.
    made_at: [f32; 3],
    placed: PlacedState,
}

/// What a parent makes.
struct NewChild<'n> {
    origin: ObjectOrigin,
    tag: &'n TagReference,
    /// Empty: the definition's default.
    variant: &'n str,
    /// Tells the children of one parent apart in their rolls.
    salt: u32,
}

/// What a placement hangs its object on (`parent id`).
struct HangsOn {
    /// An object name.
    parent: u16,
    parent_marker: String,
    connection_marker: String,
    /// The placement's own.
    scale: f32,
}

/// The placed rows' parents by name, and which row has each name.
struct Hangs {
    /// By row, the placed ones only.
    on: Vec<Option<HangsOn>>,
    /// The last object made of a name has it. Looked up, never walked.
    named: HashMap<u16, ObjectIndex>,
}

/// The pass that makes objects, over the table it appends them to.
struct ObjectPass<'a> {
    out: LevelObjects,
    /// The first row this pass made. Those before it stand as they are.
    from: usize,
    /// `None`: an object opened alone, or one made beside a level that stands.
    level: Option<&'a Level>,
    inputs: ObjectInputs<'a>,
    tags: &'a Tags,
    /// The definition of each reference asked for. Looked up, never walked.
    known: HashMap<TagReference, Option<u32>>,
    /// Halo CE: what lies between place and model of each definition.
    stands: HashMap<TagReference, Halo1Stand>,
    /// The next row whose children are to be made.
    childless: usize,
    /// By row from `from` on, how many makers it has above it;
    /// [`MAX_VARIANT_CHILD_DEPTH`] where nothing more is to be made.
    depth: Vec<u8>,
    /// What a row has until its own functions are found, which ask for its
    /// index.
    no_functions: Arc<ObjectFunctionState>,
}

impl<'a> ObjectPass<'a> {
    fn over(out: LevelObjects, level: Option<&'a Level>, inputs: ObjectInputs<'a>, tags: &'a Tags) -> Self {
        let from = out.objects.len();
        Self {
            out,
            from,
            level,
            inputs,
            tags,
            known: HashMap::new(),
            stands: HashMap::new(),
            childless: from,
            depth: Vec::new(),
            no_functions: no_functions(),
        }
    }

    fn definition(&mut self, tag: &TagReference) -> Option<u32> {
        if let Some(known) = self.known.get(tag) {
            return *known;
        }
        let read = self.tags.noted(self.tags.runtime::<ObjectDefinition>(tag, &()));
        let index = read.map(|definition| self.out.add_definition(definition));
        self.known.insert(tag.clone(), index);
        index
    }

    /// The row of a new object that stands at the origin and hangs on nothing.
    fn row(&mut self, new: &NewObject<'_>) -> LevelObject {
        let index = new.definition.and_then(|tag| self.definition(tag));
        let definition = index.and_then(|index| self.out.definitions.get(index as usize)).cloned();
        let definition = definition.as_deref();
        // A sound's object draws nothing.
        let model = definition.and_then(|definition| definition.model.clone()).filter(|_| new.kind != ObjectType::SoundScenery);
        let variant = match definition {
            Some(definition) if new.variant.is_empty() => definition.default_variant.clone(),
            _ => new.variant.to_owned(),
        };
        let permutations = match (definition, &model) {
            (Some(definition), Some(model)) => self.permutations(definition, model, &variant, new.roll, new.placed.life),
            _ => Arc::from(Vec::new()),
        };
        LevelObject {
            origin: new.origin,
            kind: new.kind,
            definition: index,
            model: model.map(|model| self.out.add_model(model)),
            name: None,
            roll: new.roll,
            permutations,
            instances: definition.and_then(|definition| definition.variant_instances.get(definition.variant_index(&variant)?).copied()).unwrap_or(0),
            change_colors: definition.map_or([[1.0; 3]; 4], |definition| initial_colors(definition, &variant, new.own_colors, new.made_at)),
            random_numbers: creation_random_numbers(self.out.game, new.made_at),
            variant,
            transform: IDENTITY_TRANSFORM,
            sphere: BoundingSphere { center: [0.0; 3], radius: 0.0 },
            parent: None,
            root: ObjectIndex::default(),
            attach: None,
            bsps: BspMask(u32::MAX),
            cluster: None,
            device: None,
            placed: new.placed,
            casts_shadow: false,
            cubemap: None,
            fade: ObjectFade::of(self.out.game),
            pose: None,
            functions: self.no_functions.clone(),
        }
    }

    /// What each region of `model` draws of `variant`.
    fn permutations(&self, definition: &ObjectDefinition, model: &ObjectModel, variant: &str, roll: VariantRoll, life: Life) -> Arc<[Option<u16>]> {
        let variant = variant_of(definition, variant);
        let drawn = model.region_permutations(variant.as_deref(), roll);
        match (life, variant.as_deref()) {
            (Life::PlacedDead, _) if self.out.game == GameId::HaloCe => definition.without_shield(drawn),
            (Life::PlacedDead, Some(variant)) => self.dead_permutations(definition, model, variant, roll, &drawn).unwrap_or(drawn),
            (Life::PlacedDead, None) | (Life::Alive, _) => drawn,
        }
    }

    /// `drawn` after the object died: each region that its death puts in a
    /// damage state draws what the variant names for the state
    /// (`placed_state`). `None`: nothing changes.
    fn dead_permutations(&self, definition: &ObjectDefinition, model: &ObjectModel, variant: &ModelVariant, roll: VariantRoll, drawn: &[Option<u16>]) -> Option<Arc<[Option<u16>]>> {
        let object = self.tags.noted(self.tags.tag(&definition.tag))?;
        let object = object.root();
        let model_tag = self.tags.noted(self.tags.tag(object.holder_of("model")?.reference("model")?))?;
        let model_tag = model_tag.root();
        let states = dead_region_states(&model_tag, Some(variant), roll, self.out.game);
        let mut drawn = drawn.to_vec();
        for (region, state) in variant.regions.iter().zip(&states) {
            let Some(state) = state else { continue };
            let Some(at) = model.regions.iter().position(|own| own.name.eq_ignore_ascii_case(&region.name)) else { continue };
            let Some(draws) = drawn.get_mut(at) else { continue };
            let permutations = &model.regions[at].permutations;
            let name = draws.and_then(|at| permutations.get(usize::from(at))).map(|permutation| permutation.name.as_str());
            if let Some(name) = region_in_state(&model_tag, &variant.name, &region.name, name, state) {
                *draws = name.and_then(|name| permutations.iter().position(|permutation| permutation.name.eq_ignore_ascii_case(&name))).and_then(|at| u16::try_from(at).ok());
            }
        }
        Some(drawn.into())
    }

    /// Append `row` and find its functions.
    fn push(&mut self, row: LevelObject) -> ObjectIndex {
        let index = ObjectIndex(self.out.objects.len() as u32);
        self.out.objects.push(row);
        self.set_functions(index);
        index
    }

    fn set_functions(&mut self, index: ObjectIndex) {
        if let Some(functions) = self.out.functions_of(index) {
            self.out.objects[index.at()].functions = functions;
        }
    }

    /// A row for each created object that `keep` marks, and what it hangs on.
    fn place(&mut self, edited: ObjectsLevel<'_>, keep: Option<&[bool]>, rolls: &[Option<VariantRoll>]) -> Hangs {
        let m = edited.scenario;
        let mut hangs = Hangs { on: Vec::new(), named: HashMap::new() };
        for (at, created) in edited.objects.iter().enumerate() {
            if created.gone || keep.is_some_and(|keep| !keep.get(at).copied().unwrap_or(false)) {
                continue;
            }
            let Some(placement) = m.placements.get(created.placement as usize) else { continue };
            let roll = rolls.get(at).copied().flatten().unwrap_or_else(|| placement_roll(m.game, created.placement, placement));
            let mut row = self.row(&NewObject {
                origin: ObjectOrigin::Placed { created: at as u32, placement: created.placement },
                kind: placement.kind,
                definition: placement.definition.as_ref(),
                variant: placement.variant.as_deref().unwrap_or(""),
                roll,
                own_colors: placement.change_colors.as_ref(),
                // As stored: in its parent's space where it has one.
                made_at: placement.position.to_array(),
                placed: placement.state(m.game),
            });
            row.name = placement.name.and_then(|name| m.object_names.get(usize::from(name))).map(|name| name.name.clone());
            row.transform = self.stand(placement);
            row.bsps = created.bsps;
            if let Some(definition) = row.definition.and_then(|definition| self.out.definitions.get(definition as usize))
                && let ObjectRole::Device(device) = &definition.role
            {
                row.device = placed_device_rest(m, placement, device);
            }
            let index = self.push(row);
            if let Some(name) = placement.name {
                hangs.named.insert(name, index);
            }
            hangs.on.push(placement.parent.as_ref().map(|parent| HangsOn {
                parent: parent.name,
                parent_marker: parent.parent_marker.clone(),
                connection_marker: parent.connection_marker.clone(),
                scale: placement.scale_or_one(),
            }));
        }
        hangs
    }

    /// [`placed_object_transform`], reading each definition once.
    fn stand(&mut self, placement: &Placement) -> [f32; 12] {
        let place = placement_transform(placement);
        let Some(definition) = placement.definition.as_ref().filter(|_| self.out.game == GameId::HaloCe) else { return place };
        if let Some(stand) = self.stands.get(definition) {
            return stand.stand(&place);
        }
        let stand = Halo1Stand::read(definition, self.tags);
        self.stands.insert(definition.clone(), stand);
        stand.stand(&place)
    }

    /// A row for each of the scenario's skies, which stand at the origin and
    /// are never faded. From Halo 3 on a sky is a scenery object
    /// (`create_sky_object`); the `sky ` tag of Halo CE and Halo 2 is no object
    /// and gives its model alone.
    fn skies(&mut self, level: &Level) {
        for (at, sky) in level.scenario.skies.iter().enumerate() {
            let Ok(index) = u8::try_from(at) else { break };
            let own_tag = match self.out.game {
                GameId::HaloCe => Some("model"),
                GameId::Halo2 => Some("render model"),
                GameId::Halo2Amp
                | GameId::Halo3
                | GameId::Halo3Odst
                | GameId::HaloReach
                | GameId::Halo4
                | GameId::CampaignEvolved
                | GameId::Halo5
                | GameId::HaloCeSpeartest => None,
            };
            let object = sky.sky.as_ref().filter(|_| own_tag.is_none());
            if own_tag.is_none() && object.and_then(|tag| object_type_of_tag(self.out.game, tag)) != Some(ObjectType::Scenery) {
                let named = object.map_or("no reference", |tag| tag.path.as_str());
                self.out.warnings.push(format!("sky {at}: sky objects need to be scenery objects ({named})"));
                continue;
            }
            let mut row = self.row(&NewObject {
                origin: ObjectOrigin::Sky { index },
                kind: ObjectType::Scenery,
                definition: object,
                variant: "",
                roll: VariantRoll::Likeliest,
                own_colors: None,
                made_at: [0.0; 3],
                placed: PlacedState::default(),
            });
            if let (Some(field), Some(tag)) = (own_tag, &sky.sky)
                && let Some(model) = self.sky_model(tag, field)
            {
                row.permutations = model.region_permutations(None, VariantRoll::Likeliest);
                row.model = Some(self.out.add_model(model));
            }
            row.name = sky.name.and_then(|name| level.scenario.object_names.get(usize::from(name))).map(|name| name.name.clone());
            row.bsps = if matches!(self.out.game, GameId::Halo4 | GameId::Halo2Amp) {
                // The BSP's default sky is the one made with its effects
                // (Halo 4 tag_test 0x140480A90, 0x140E2D180).
                level.active.iter()
                    .filter(|&bsp| level.scenario.bsps.get(usize::from(bsp)).and_then(|bsp| bsp.default_sky) == Some(u16::from(index)))
                    .fold(BspMask::EMPTY, BspMask::with)
            } else {
                level.active
            };
            row.fade = ObjectFade::None;
            self.push(row);
        }
    }

    /// The model that a `sky ` tag names in `field`.
    fn sky_model(&self, sky: &TagReference, field: &str) -> Option<Arc<ObjectModel>> {
        let sky = self.tags.noted(self.tags.tag(sky))?;
        let model = sky.root().reference(field)?;
        // Some of Halo CE's references keep the group of the older `model`;
        // every model of the kit is a `gbxmodel`.
        let read = match self.out.game {
            GameId::HaloCe => self.tags.runtime::<ObjectModel>((b"mod2", model.name), &()),
            GameId::Halo2
            | GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => self.tags.runtime::<ObjectModel>(model, &()),
        };
        self.tags.noted(read)
    }

    /// Hang the placed rows on their parents, in as many rounds as the deepest
    /// chain needs (a child may come before its parent). A child of a sky (H3
    /// `020_base` hangs `ark_closed_base` on `main_sky`) takes the place of the
    /// sky's marker and stays a root.
    fn hang(&mut self, m: &ScenarioModel, hangs: &Hangs) {
        let sky_of = |name: u16| {
            let index = m.skies.iter().position(|sky| sky.name == Some(name))?;
            let made = |object: &LevelObject| matches!(object.origin, ObjectOrigin::Sky { index: own } if usize::from(own) == index);
            Some(ObjectIndex(self.out.objects.iter().position(made)? as u32))
        };
        // The row each hangs on, and whether that is an object of the level.
        let parents: Vec<Option<(ObjectIndex, bool)>> = hangs
            .on
            .iter()
            .enumerate()
            .map(|(at, on)| {
                let name = on.as_ref()?.parent;
                match hangs.named.get(&name) {
                    Some(parent) => (parent.at() != at).then_some((*parent, true)),
                    None => sky_of(name).map(|sky| (sky, false)),
                }
            })
            .collect();
        for (at, parent) in parents.iter().enumerate() {
            self.out.objects[at].parent = parent.filter(|(_, is_parent)| *is_parent).map(|(parent, _)| parent);
        }
        let mut stands = vec![false; hangs.on.len()];
        for _ in 0..LONGEST_PARENT_CHAIN {
            let mut progressed = false;
            for (at, on) in hangs.on.iter().enumerate() {
                if stands[at] {
                    continue;
                }
                if let (Some(on), Some((parent, _))) = (on, parents[at]) {
                    // A sky, behind the placed rows, always stands.
                    if stands.get(parent.at()) == Some(&false) {
                        continue;
                    }
                    let rule = MarkerRule::of(self.out.game, MarkerUse::Child);
                    let place = self.out.marker_at_rest(parent, &on.parent_marker, rule).or_else(|| self.out.marker_at_rest(parent, "", &AT_ORIGIN));
                    if let Some(place) = place {
                        self.attach(ObjectIndex(at as u32), &place, &on.connection_marker, on.scale);
                    }
                }
                stands[at] = true;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        for (at, stands) in stands.iter().enumerate() {
            if !stands {
                self.out.objects[at].parent = None;
                self.out.warnings.push(format!("object {at}: its parent chain did not resolve; placed as stored"));
            }
        }
    }

    /// Put `child` where its marker `connection` meets the place `at`
    /// (`object_attach_to_marker`). One question serves both markers, so a name
    /// that the child lacks is its own node 0 where the game's rule says so
    /// (Halo 3 `0x140944640`), else its origin.
    fn attach(&mut self, child: ObjectIndex, at: &MarkerAt, connection: &str, scale: f32) {
        let own = self
            .out
            .marker_at_rest(child, connection, MarkerRule::of(self.out.game, MarkerUse::Child))
            .map_or(IDENTITY_TRANSFORM, |own| compose(&self.out.node_at_rest(child, own.node), &own.local));
        let scale = frame([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3], scale);
        let local = compose(&compose(&at.local, &affine_inverse(&own)), &scale);
        let node = self.out.node_at_rest(at.object, at.node);
        let parent = self.out.get(at.object).map_or(IDENTITY_TRANSFORM, |parent| parent.transform);
        let Some(object) = self.out.objects.get_mut(child.at()) else { return };
        object.transform = compose(&compose(&parent, &node), &local);
        object.attach = object.parent.map(|_| AttachedTo { node: at.node, local });
        self.set_functions(child);
    }

    /// Append what `parent` makes, hanging from `at` by its own marker
    /// `connection`. `None`, with a warning: it is no object of the game.
    fn child(&mut self, parent: ObjectIndex, new: &NewChild<'_>, at: &MarkerAt, connection: &str) -> Option<ObjectIndex> {
        let maker = self.out.get(parent)?;
        let (roll, made_at) = (child_roll(maker.roll, new.salt), position_of(&maker.transform));
        let Some(kind) = object_type_of_tag(self.out.game, new.tag) else {
            self.out.warnings.push(format!("object {}: what it makes, {}, is no object", parent.0, new.tag.path));
            return None;
        };
        let mut row = self.row(&NewObject {
            origin: new.origin,
            kind,
            definition: Some(new.tag),
            variant: new.variant,
            roll,
            own_colors: None,
            // It is made at its parent's place and hung on it afterward
            // (Reach `0x14107E000`, Halo 4 `0x14120BD80`).
            made_at,
            placed: PlacedState::default(),
        });
        row.parent = Some(parent);
        let child = self.push(row);
        self.attach(child, at, connection, 1.0);
        Some(child)
    }

    /// Every object's model variant children, appended
    /// (`object_create_children`, Ares `objects.cpp:6147`, which `object_new`
    /// runs for every new object, its children included): for each element of
    /// its variant's `objects` a child of that definition, its `child marker`
    /// on the object's `parent marker`. The H3 MP warthog's `default` variant makes its
    /// chaingun turret this way. No variant (the model lacks the name): no
    /// children. Those of an object placed dead live. A predicted multiplayer
    /// client skips the children the host makes; Sapien and a host make them
    /// all. After an object's children its weapons; `armed` has its own
    /// already.
    fn make_children(&mut self, armed: Option<ObjectIndex>) {
        while self.childless < self.out.objects.len() {
            let maker = ObjectIndex(self.childless as u32);
            self.childless += 1;
            // Rows that nobody noted are the pass's first ones.
            self.depth.resize(self.out.objects.len() - self.from, 0);
            let depth = self.depth[maker.at() - self.from];
            let (origin, life) = (self.out.objects[maker.at()].origin, self.out.objects[maker.at()].placed.life);
            if depth >= MAX_VARIANT_CHILD_DEPTH || matches!(origin, ObjectOrigin::Sky { .. }) {
                continue;
            }
            let Some(definition) = self.out.definition_of(maker).cloned() else { continue };
            self.make_variant_children(maker, &definition);
            self.depth.resize(self.out.objects.len() - self.from, depth + 1);
            // The weapons of a unit that is placed dead are deleted (Halo 2
            // `0x9ECB30`, Halo 3 `unit_place`).
            if let ObjectRole::Unit(unit) = &definition.role
                && let Some(weapon) = unit.weapons.first()
                && self.inputs.held_weapons
                && life == Life::Alive
                && armed != Some(maker)
            {
                arm_unit(&mut self.out, maker, [Some(weapon), None], self.tags);
                // A weapon comes with all it makes.
                self.depth.resize(self.out.objects.len() - self.from, MAX_VARIANT_CHILD_DEPTH);
            }
        }
    }

    fn make_variant_children(&mut self, maker: ObjectIndex, definition: &ObjectDefinition) {
        let variant = self.out.objects[maker.at()].variant.clone();
        let rule = MarkerRule::of(self.out.game, MarkerUse::Child);
        for (element, child) in definition.variant_children(&variant).iter().enumerate() {
            let Ok(element) = u16::try_from(element) else { break };
            // From Reach on a parent without the marker makes no such child.
            let Some(at) = self.out.marker_at_rest(maker, &child.parent_marker, rule) else { continue };
            let new = NewChild { origin: ObjectOrigin::VariantChild { element }, tag: &child.child, variant: &child.child_variant, salt: u32::from(element) };
            self.child(maker, &new, &at, &child.child_marker);
        }
    }

    /// What follows from the rows' places: roots, spheres, clusters and their
    /// cubemaps, shadows.
    fn finish(&mut self) {
        self.finish_with_scenario(None);
    }

    fn finish_with_scenario(&mut self, scenario: Option<&ScenarioModel>) {
        let made = self.from..self.out.objects.len();
        let mut sound_ranges = HashMap::new();
        for at in made.clone() {
            let object = &self.out.objects[at];
            let definition = self.out.definition_of(ObjectIndex(at as u32));
            let mut sphere = definition.map_or(
                BoundingSphere { center: position_of(&object.transform), radius: 0.0 },
                |definition| definition.bounds.world(&object.transform),
            );
            if object.kind == ObjectType::SoundScenery && matches!(self.out.game, GameId::Halo4 | GameId::Halo2Amp) {
                let placed = match (scenario, object.origin) {
                    (Some(scenario), ObjectOrigin::Placed { placement, .. }) => scenario.placements.get(placement as usize)
                        .and_then(|row| row.sound?.distances)
                        .map(|bounds| bounds.maximum)
                        .filter(|value| value.is_finite() && *value > 0.0),
                    _ => None,
                };
                let reach = placed.or_else(|| {
                    let path = &definition?.tag.path;
                    *sound_ranges.entry(object.definition?).or_insert_with(|| {
                        crate::sound::sound_scenery::wwise_scenery_reach(self.tags, path)
                    })
                });
                if let Some(radius) = reach {
                    sphere = BoundingSphere { center: position_of(&object.transform), radius };
                }
            }
            let root = ultimate_parent(&self.out.objects, at);
            let object = &mut self.out.objects[at];
            object.sphere = sphere;
            object.root = root;
        }
        let LevelObjects { objects, definitions, models, warnings, .. } = &mut self.out;
        crate_physics_spheres(&mut objects[made.clone()], definitions, models, warnings);
        for at in made {
            let object = &self.out.objects[at];
            let is_sky = matches!(object.origin, ObjectOrigin::Sky { .. });
            let maker = match object.origin {
                ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } => object.parent.and_then(|parent| self.out.get(parent)),
                ObjectOrigin::Placed { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened => None,
            };
            let bsps = maker.map_or(object.bsps, |maker| maker.bsps);
            let (cluster, cubemap) = match self.level {
                Some(level) if !is_sky => self.lies_in(level, ObjectIndex(at as u32), object),
                Some(_) => (None, None),
                None => maker.map_or((None, None), |maker| (maker.cluster, maker.cubemap)),
            };
            let casts_shadow = !is_sky
                && self.out.definition_of(ObjectIndex(at as u32)).is_some_and(|definition| {
                    definition.shadow.kind(object.kind, object.parent.is_some(), object.placed.life, self.out.game) != ShadowKind::None
                });
            let object = &mut self.out.objects[at];
            object.bsps = bsps;
            object.cluster = cluster;
            object.cubemap = cubemap;
            object.casts_shadow = casts_shadow;
        }
    }

    /// Use the same initial location as attached lights. For example, the
    /// New Mombasa bridge cars can have their sphere centers outside a leaf.
    fn lies_in(&self, level: &Level, index: ObjectIndex, object: &LevelObject) -> (Option<ClusterReference>, Option<ObjectCubemap>) {
        // The culling offset is relative to node zero. Using the placement
        // matrix alone can put the initial contact in the room below the
        // visible mesh (Guardian's respawn points). Keep the special sound
        // and physics spheres, just as object_states::update_bounds does.
        let sphere = match self.out.definition_of(index) {
            Some(definition) if !object.uses_stored_sphere(definition) => {
                let root = compose(&object.transform, &self.out.node_at_rest(index, 0));
                definition.cull_bounds.world(&root)
            }
            _ => object.sphere,
        };
        let owner = LightOwner { sphere, position: position_of(&object.transform) };
        let Some(at) = super::light_locations::owner_cluster(level, &owner) else { return (None, None) };
        let center = sphere.center;
        let lists = level.bsps.iter().position(|bsp| bsp.index == at.bsp).and_then(|bsp| self.inputs.cubemaps.get(bsp)).and_then(Option::as_ref);
        let cubemap = lists.and_then(|lists| ObjectCubemap::nearest(level.scenario.game, lists, at, center));
        (Some(at), cubemap)
    }
}

/// The functions of an object that has none.
fn no_functions() -> Arc<ObjectFunctionState> {
    Arc::new(ObjectFunctionState::new(None, FunctionInputs::default(), ObjectIndex::default()))
}

/// The change colors of an object of `definition` in its variant `variant`,
/// made at `origin` with its placement's own colors `placed`.
fn initial_colors(definition: &ObjectDefinition, variant: &str, placed: Option<&[RealRgbColor; 4]>, origin: [f32; 3]) -> [[f32; 3]; 4] {
    let variant = Some(definition.variant_name(variant)).filter(|name| !name.is_empty());
    definition.change_colors.pick(&ColorPick { game: definition.game, origin, variant, placed })
}

/// The roll of the object that placement `slot` makes: of its `unique id`, or
/// of its index in Halo CE, whose placements have none, and for a row that no
/// tag gave one.
fn placement_roll(game: GameId, slot: u32, placement: &Placement) -> VariantRoll {
    let seed = match placement.unique_id {
        0 | u32::MAX => slot,
        _ if game == GameId::HaloCe => slot,
        id => id,
    };
    VariantRoll::Seeded(Random::seeded(&[seed]).0)
}

/// The roll of a child of an object that has `parent`'s.
fn child_roll(parent: VariantRoll, salt: u32) -> VariantRoll {
    match parent {
        VariantRoll::Likeliest => VariantRoll::Likeliest,
        VariantRoll::Seeded(seed) => VariantRoll::Seeded(Random::seeded(&[seed, salt]).0),
    }
}

/// The ultimate parent of object `index`.
fn ultimate_parent(objects: &[LevelObject], index: usize) -> ObjectIndex {
    let mut root = index;
    for _ in 0..LONGEST_PARENT_CHAIN {
        match objects.get(root).and_then(|object| object.parent) {
            Some(parent) if parent.at() != root => root = parent.at(),
            _ => break,
        }
    }
    ObjectIndex(root as u32)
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
/// neighbor, else `wildcard`). `[divergence]` Where the pick rests on sort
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
fn crate_physics_spheres(objects: &mut [LevelObject], definitions: &[Arc<ObjectDefinition>], models: &[Arc<ObjectModel>], warnings: &mut Vec<String>) {
    use crate::physics::havok_broadphase_halo3::{AxisSweep, HALO3_SAPIEN_TICK_RATE, PhysicsPermutation, halo3_world_collision_tolerance, havok_bodies, havok_body_shape, model_physics_permutations, physics_bounding_sphere};
    for object in objects.iter_mut() {
        if object.kind != ObjectType::Crate {
            continue;
        }
        let Some(definition) = object.definition.and_then(|d| definitions.get(d as usize)) else { continue };
        let ObjectRole::Crate(Some(crate_physics)) = &definition.role else { continue };
        let physics = &crate_physics.model;
        let Some(model) = object.model.and_then(|m| models.get(m as usize)) else { continue };
        // Each physics region's drawn physics permutation (the model
        // postprocess's mapping for the model region of its name).
        let mut drawn_physics: Vec<Option<usize>> = Vec::with_capacity(physics.regions.len());
        let mut undefined = None;
        for (k, (physics_region, physics_permutations)) in physics.regions.iter().enumerate() {
            let Some(r) = model.regions.iter().position(|region| region.name == *physics_region) else {
                drawn_physics.push(None);
                continue;
            };
            let Some(drawn) = object.permutations.get(r).copied().flatten().map(usize::from) else {
                drawn_physics.push(None);
                continue;
            };
            let variant = crate_physics.first_variant.get(k).and_then(|(_, v)| v.as_deref());
            let permutations: Vec<String> = model.regions[r].permutations.iter().map(|permutation| permutation.name.clone()).collect();
            let mapping = model_physics_permutations(&permutations, variant, physics_permutations);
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
        let inverse_bind = |n: usize| nodes.get(n).map(|node| rows_to_columns(node.inverse_bind));
        let node_world = |n: i16| -> Option<[f32; 12]> {
            let Ok(n) = usize::try_from(n) else { return Some(object.transform) };
            Some(compose(&object.transform, &node_at_rest(nodes, object.pose.as_deref(), n)?))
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

// ---------------------------------------------------------------------------
// One placement's objects alone (an edit)

/// Why [`single_object`] cannot patch the loaded table: its rows no longer
/// stand for the created objects they were made of, so all is loaded again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SingleObjectRefusal {
    /// `Level::objects` was made anew: an index of the table's rows names
    /// another placement, or none. One object more at its end, or one marked
    /// `gone`, is no reason.
    CreatedSetChanged,
}

impl std::fmt::Display for SingleObjectRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CreatedSetChanged => write!(f, "the created objects changed"),
        }
    }
}

/// One placement's objects, built alone ([`single_object`]).
#[derive(Clone)]
pub struct SingleObject {
    /// Shaped as the loaded table: its rows at their indices, then the rows the
    /// edit added, so `root`, `parent` and the functions of an object agree
    /// with the spliced table. Rows outside [`Self::family`] are inert (the
    /// loaded row without definition or model). `definitions` and `models` are
    /// the loaded table's, then any that came with the edit.
    pub objects: LevelObjects,
    /// The placement's own object; `None` when it is not created.
    pub object: Option<ObjectIndex>,
    /// The rows to take over, ascending: the placement's object, every placed
    /// object whose parent chain reaches it (in the edited level or the loaded
    /// table), and all that those make, at any depth. What the edit took away
    /// is here too, as an inert row: a deleted object, a child that the new
    /// variant does not make.
    pub family: Vec<ObjectIndex>,
}

/// A row that draws nothing and carries nothing; what it was made of stays.
fn inert(object: &LevelObject) -> LevelObject {
    LevelObject { definition: None, model: None, instances: 0, ..object.clone() }
}

/// One placement built again after an edit. `Err`: indices would move, build
/// all again.
///
/// `seed` is the level's table (from [`level_objects`] or a splice since),
/// `edited` the level over the document's placements, `inputs` as the full
/// build takes them. The same pass (`build_objects`) runs over the family's
/// placed objects and their ancestors (the ancestors only so that each parent
/// marker is where the full build has it), with the definitions `Tags` holds
/// already. Then each object takes its row in `seed`: a placed one by its
/// created index, what an object made by its maker and its place there. What has
/// no row yet is appended.
pub fn single_object(edited: ObjectsLevel<'_>, inputs: &ObjectInputs<'_>, placement: u32, seed: &LevelObjects, tags: &Tags) -> Result<SingleObject, SingleObjectRefusal> {
    let m = edited.scenario;
    let count = edited.objects.len();
    // The row of each created object.
    let mut rows: Vec<Option<ObjectIndex>> = vec![None; count];
    for (row, object) in seed.iter() {
        let ObjectOrigin::Placed { created, placement } = object.origin else { continue };
        match edited.objects.get(created as usize) {
            Some(now) if now.placement == placement => rows[created as usize] = Some(row),
            _ => return Err(SingleObjectRefusal::CreatedSetChanged),
        }
    }
    let living = |created: usize| edited.objects.get(created).filter(|object| !object.gone).and_then(|object| m.placements.get(object.placement as usize));
    let is_edited = |created: usize| edited.objects[created].placement == placement;

    // Parents by the full pass's rule: the last object of a name answers,
    // never the object itself.
    let mut named: HashMap<u16, usize> = HashMap::new();
    for created in 0..count {
        if let Some(name) = living(created).and_then(|placement| placement.name) {
            named.insert(name, created);
        }
    }
    let parent_of = |created: usize| living(created)?.parent.as_ref().and_then(|parent| named.get(&parent.name).copied()).filter(|&parent| parent != created);

    // The family's placed objects, by created index.
    let target = (0..count).rev().find(|&created| is_edited(created) && living(created).is_some());
    let mut members: Vec<bool> = (0..count).map(|created| target.is_some_and(|target| chain_reaches(parent_of, created, target))).collect();
    for row in (0..count).filter(|&created| is_edited(created)).filter_map(|created| rows[created]) {
        for hung in seed.family(row) {
            if let Some(ObjectOrigin::Placed { created, .. }) = seed.get(hung).map(|object| object.origin) {
                members[created as usize] |= living(created as usize).is_some();
            }
        }
    }
    // And their ancestors. One without a row yet needs one now.
    let mut keep = members.clone();
    for created in 0..count {
        if !members[created] {
            continue;
        }
        let mut at = created;
        while let Some(parent) = parent_of(at).filter(|&parent| !keep[parent]) {
            keep[parent] = true;
            members[parent] = rows[parent].is_none();
            at = parent;
        }
    }

    let empty = LevelObjects { game: seed.game, definitions: seed.definitions.clone(), models: seed.models.clone(), ..LevelObjects::default() };
    // Resolve placement markers against the retained roll before hanging
    // children. The edited block may already have been rerolled.
    let mut rolls = Vec::new();
    if rolls_at_edits(m.game) {
        rolls.extend(rows.iter().map(|row| row.and_then(|row| seed.get(row)).map(|object| object.roll)));
    }
    let built = build_objects(edited, inputs, Some(&keep), &rolls, empty, tags);

    // The row each built object takes, and which of them the family has.
    let mut row_of: Vec<Option<ObjectIndex>> = vec![None; built.objects.len()];
    let mut taken: Vec<(ObjectIndex, usize)> = Vec::new();
    let mut next = seed.objects.len() as u32;
    let mut object = None;
    for (at, new) in built.objects.iter().enumerate() {
        let (standing, belongs) = match new.origin {
            ObjectOrigin::Placed { created, .. } => (rows[created as usize], members[created as usize]),
            ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } => {
                let maker = new.parent.and_then(|maker| row_of[maker.at()]).filter(|maker| taken.iter().any(|(row, _)| row == maker));
                let Some(maker) = maker else { continue };
                let same = |(_, old): &(ObjectIndex, &LevelObject)| old.parent == Some(maker) && old.origin == new.origin;
                (seed.iter().find(same).map(|(row, _)| row), true)
            }
            ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened => continue,
        };
        row_of[at] = standing;
        if !belongs {
            continue;
        }
        let row = standing.unwrap_or_else(|| {
            next += 1;
            ObjectIndex(next - 1)
        });
        row_of[at] = Some(row);
        taken.push((row, at));
        if matches!(new.origin, ObjectOrigin::Placed { created, .. } if Some(created as usize) == target) {
            object = Some(row);
        }
    }
    taken.sort_unstable();

    // The table, shaped as `seed`.
    let mut objects = LevelObjects {
        game: seed.game,
        local_north: built.local_north,
        objects: seed.objects.iter().map(inert).collect(),
        definitions: built.definitions,
        models: built.models,
        warnings: built.warnings,
    };
    for &(row, at) in &taken {
        let mut new = built.objects[at].clone();
        new.parent = new.parent.and_then(|parent| row_of[parent.at()]);
        new.root = row_of[new.root.at()].unwrap_or(row);
        if let Some(old) = seed.get(row) {
            objects.keep_roll(&mut new, old.roll);
            let same_definition = |index: Option<u32>| index.and_then(|index| objects.definitions.get(index as usize)).map(|definition| &definition.tag);
            if same_definition(new.definition) == seed.definition_of(row).map(|definition| &definition.tag) {
                new.random_numbers = old.random_numbers;
            }
        }
        match objects.objects.get_mut(row.at()) {
            Some(old) => *old = new,
            None => objects.objects.push(new),
        }
        // Its functions ask for its final index and its parent's functions,
        // which stand before it.
        if let Some(functions) = objects.functions_of(row) {
            objects.objects[row.at()].functions = functions;
        }
    }

    // What stood in the table for these objects and is not made any more.
    let mut family: Vec<ObjectIndex> = taken.iter().map(|&(row, _)| row).collect();
    let gone = seed.iter().filter(|(row, old)| {
        let of_family = seed.created_with(*row).is_some_and(|created| members[created as usize] || is_edited(created as usize));
        of_family && (old.definition.is_some() || old.model.is_some()) && taken.binary_search_by_key(row, |&(row, _)| row).is_err()
    });
    family.extend(gone.map(|(row, _)| row));
    family.sort_unstable();
    Ok(SingleObject { objects, object, family })
}

impl LevelObjects {
    /// Write `family` of `single` (built against this table,
    /// [`single_object`]) into this table. The table then holds what
    /// [`level_objects`] gives for the edited level, but for the order of rows
    /// that an edit added. Halo 2: the roll that stands in the table stays, and
    /// the new rows' permutations follow it.
    pub fn splice(&mut self, single: &LevelObjects, family: &[ObjectIndex]) {
        for &row in family {
            let Some(mut new) = single.get(row).cloned() else { continue };
            new.definition = single.definition_of(row).cloned().map(|definition| self.add_definition(definition));
            new.model = single.model_of(row).cloned().map(|model| self.add_model(model));
            if let Some(standing) = self.get(row).map(|old| old.roll) {
                self.keep_roll(&mut new, standing);
            }
            match self.objects.get_mut(row.at()) {
                Some(old) => *old = new,
                None => self.objects.push(new),
            }
        }
    }

    /// Give `new`, a row of this table's definitions, the roll `standing` in a
    /// game that rolls at edits: only [`Self::roll_again`] changes it there. In
    /// every other game its roll is the placement's own already.
    fn keep_roll(&self, new: &mut LevelObject, standing: VariantRoll) {
        if rolls_at_edits(self.game) && new.roll != standing {
            new.permutations = self.permutations_rolled(new, standing);
            new.roll = standing;
        }
    }

    /// Halo 2, one refresh of edited rows (`editor_scenario_object_refresh`
    /// `0x9DBA70`, which makes the objects anew): the roll of each object in
    /// `roots` and of what it made becomes the next one, their permutations
    /// follow. Gives the roots of which something else is drawn now. The other
    /// games keep an object's roll for life: nothing changes, none is given.
    pub fn roll_again(&mut self, roots: &[ObjectIndex]) -> Vec<ObjectIndex> {
        let mut changed = Vec::new();
        if !rolls_at_edits(self.game) {
            return changed;
        }
        for &root in roots {
            // What it made stands behind it; what a placement hung on it has a
            // roll of its own.
            let mut made = vec![root];
            for (row, object) in self.iter().skip(root.at() + 1) {
                let is_made = matches!(object.origin, ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. });
                if is_made && object.parent.is_some_and(|parent| made.contains(&parent)) {
                    made.push(row);
                }
            }
            let mut looks_other = false;
            for row in made {
                let Some(object) = self.get(row) else { continue };
                let roll = object.roll.again();
                let permutations = self.permutations_rolled(object, roll);
                looks_other |= permutations != object.permutations;
                let object = &mut self.objects[row.at()];
                object.roll = roll;
                object.permutations = permutations;
            }
            if looks_other {
                changed.push(root);
            }
        }
        changed
    }
}

/// For tests: a placed vehicle of definition (and model) `definition`.
#[cfg(any(test, feature = "test-support"))]
pub fn test_placed_object(definition: u32, variant: &str, transform: [f32; 12]) -> LevelObject {
    LevelObject {
        origin: ObjectOrigin::Placed { created: 0, placement: 0 },
        kind: ObjectType::Vehicle,
        definition: Some(definition),
        model: Some(definition),
        name: None,
        variant: variant.into(),
        roll: VariantRoll::Likeliest,
        permutations: Arc::from(Vec::new()),
        instances: 0,
        change_colors: [[1.0; 3]; 4],
        random_numbers: [0.0; 4],
        transform,
        sphere: BoundingSphere { center: position_of(&transform), radius: 1.0 },
        parent: None,
        root: ObjectIndex(0),
        attach: None,
        bsps: BspMask::EMPTY,
        cluster: None,
        device: None,
        placed: PlacedState::default(),
        casts_shadow: false,
        cubemap: None,
        fade: ObjectFade::None,
        pose: None,
        functions: no_functions(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::scenario::scenario::{ObjectName, PlacementFlags, PlacementSource, Placements};
    use crate::scenario::scenario_ai_shapes::AiShapes;
    use crate::scenario::scenario_sky::ScenarioSky;
    use crate::scenario::scenario_subjects::SubjectTable;
    use blam_tags::math::RealEulerAngles3d;

    /// A placement of `kind` at the origin that says nothing else.
    pub(crate) fn placement(kind: ObjectType) -> Placement {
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
            palette: None,
            editing_bsp: None,
            stored_pose: None,
            light_airprobe: None,
            lightmap_policy: None,
            light_channels: u32::MAX,
            sound: None,
            gone: false,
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

    /// A scenario of `family` holding only `placements`, one block after the
    /// other.
    fn model(family: GameFamily, mut placements: Vec<Placement>) -> ScenarioModel {
        for (at, placement) in placements.iter_mut().enumerate() {
            placement.block_index = at as u32;
        }
        let game = match family {
            GameFamily::Halo1 => GameId::HaloCe,
            GameFamily::Halo2 => GameId::Halo2,
            GameFamily::Halo3 => GameId::Halo3,
            GameFamily::Reach => GameId::HaloReach,
            GameFamily::Halo4 => GameId::Halo4,
        };
        ScenarioModel {
            game,
            family,
            halo2_decorators: None,
            path: String::new(),
            layers: Arc::default(),
            merges: Arc::default(),
            settings: Arc::default(),
            bsps: Arc::default(),
            zone_sets: Arc::default(),
            zone_set_pvs: Arc::default(),
            skies: Arc::default(),
            placements: Placements::new(placements),
            palettes: Arc::default(),
            object_names: Arc::default(),
            device_groups: Arc::default(),
            editor_folders: Arc::default(),
            decals: Arc::default(),
            decal_palette: Arc::default(),
            decorators: Arc::default(),
            light_volumes: Arc::default(),
            cubemaps: Arc::default(),
            cluster_data: Arc::default(),
            cluster_palettes: Arc::default(),
            cutscene_flags: Arc::default(),
            detail_objects: Arc::default(),
            subjects: Arc::new(SubjectTable { game, blocks: Vec::new(), unresolved: Vec::new(), absent_in_layout: Vec::new() }),
            ai: Arc::new(AiShapes { game, zones: Vec::new(), hints: Vec::new(), patrols: Vec::new(), absent_in_layout: Vec::new(), unresolved: Vec::new() }),
            flocks: Arc::default(),
            acoustics: Arc::default(),
            structure_meta: None,
            level_digest: Default::default(),
        }
    }

    /// Object names in order, each with the placement that has it.
    fn names(names: &[(&str, Option<u32>)]) -> Arc<Vec<ObjectName>> {
        Arc::new(names.iter().map(|&(name, placement)| ObjectName { name: name.to_owned(), placement }).collect())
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
    /// 0.45) stands on the ground with its sphere's center below it and is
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
        let active = BspMask::single(0);
        let mut zone = placement(ObjectType::Crate);
        zone.name = Some(0);
        zone.stored_can_attach = active;
        let mut startup = zone.clone();
        startup.flags.startup = true;
        startup.stored_can_attach = BspMask::EMPTY;
        startup.position.x = -1.0;

        let mut m = model(GameFamily::Halo3, vec![zone, startup]);
        m.game = GameId::Halo3Odst;
        m.object_names = names(&[("shared", Some(0))]);
        let created = |m: &ScenarioModel| {
            objects_create_from_scenario(m, active, &CreationOptions::default(), &PositiveX(0))
                .iter()
                .map(|object| (object.placement, object.bsps))
                .collect::<Vec<_>>()
        };
        assert_eq!(created(&m), [(1, BspMask::EMPTY)]);

        // An ineligible startup row does not reserve the name.
        m.placements.edit(PlacementSlot(1)).flags.never_placed = true;
        assert_eq!(created(&m), [(0, active)]);
        m.placements.edit(PlacementSlot(1)).flags.never_placed = false;
        m.game = GameId::Halo3;
        assert_eq!(created(&m), [(0, active)]);
    }

    #[test]
    fn odst_optional_manual_rows_follow_automatic_rows_and_keep_picking_order() {
        use crate::scenario::scenario::ParentRef;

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
        m.object_names = names(&[("shared", Some(0)), ("parent", Some(4))]);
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
        use crate::scenario::scenario::ParentRef;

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
        m.object_names = names(&[("root", Some(0)), ("middle", Some(1))]);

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
        use crate::scenario::scenario::ParentRef;
        let mut child = placement(ObjectType::Scenery);
        child.parent = Some(ParentRef { name: 0, ..ParentRef::default() });
        let mut m = model(GameFamily::Halo3, vec![placement(ObjectType::Crate), child]);
        m.skies = Arc::new(vec![ScenarioSky { name: Some(0), active_on_bsps: BspMask::single(5), ..ScenarioSky::default() }, ScenarioSky::default()]);
        m.object_names = names(&[("main_sky", None)]);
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
        m2.placements.edit(PlacementSlot(0)).stored_can_attach = BspMask::EMPTY;
        object_placement_attach(&mut m2, BspMask::single(2), &[], &InBsp(7));
        assert!(m2.placements[0].stored_can_attach.is_empty());
    }
}

/// The object table without tags: places, families, rolls and edits.
#[cfg(test)]
mod level_object_tests {
    use super::*;
    use crate::objects::object_markers::Follow;
    use crate::tag_files::test_kits;
    use blam_tags::math::RealEulerAngles3d;
    use blam_tags::math::matrix_math::transform_point;

    const UPRIGHT: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    /// A quarter turn to the left: forward is +y, left is -x.
    const LEFT: [[f32; 3]; 3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4)
    }

    /// A row of its own origin and parent, without a definition.
    fn row(origin: ObjectOrigin, parent: Option<u32>) -> LevelObject {
        let mut row = test_placed_object(0, "", IDENTITY_TRANSFORM);
        (row.origin, row.definition, row.model, row.parent) = (origin, None, None, parent.map(ObjectIndex));
        row
    }

    fn placed(created: u32, placement: u32) -> ObjectOrigin {
        ObjectOrigin::Placed { created, placement }
    }

    /// `rows` with their roots found.
    fn table(game: GameId, rows: Vec<LevelObject>) -> LevelObjects {
        let mut objects = LevelObjects { game, objects: rows, ..LevelObjects::default() };
        for at in 0..objects.objects.len() {
            objects.objects[at].root = ultimate_parent(&objects.objects, at);
        }
        objects
    }

    fn at(rows: &[u32]) -> Vec<ObjectIndex> {
        rows.iter().copied().map(ObjectIndex).collect()
    }

    /// A model whose node 0 stands `up` above the object's origin.
    fn raised_model(up: f32) -> Arc<ObjectModel> {
        let node = RenderModelPreviewNode {
            inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -up]],
            ..Default::default()
        };
        Arc::new(ObjectModel { nodes: vec![node].into(), ..ObjectModel::default() })
    }

    #[test]
    fn a_placement_turns_scales_and_moves_its_object() {
        let mut placement = tests::placement(ObjectType::Scenery);
        placement.position = RealPoint3d { x: 10.0, y: -4.0, z: 2.0 };
        placement.rotation = RealEulerAngles3d { yaw: std::f32::consts::FRAC_PI_2, pitch: 0.0, roll: 0.0 };
        placement.scale = 3.0;
        assert!(close(transform_point(&placement_transform(&placement), [1.0, 0.0, 1.0]), [10.0, -1.0, 5.0]));
        placement.scale = 0.0;
        assert!(close(transform_point(&placement_transform(&placement), [1.0, 0.0, 1.0]), [10.0, -3.0, 3.0]), "0 is no scale");
    }

    /// Halo CE: the center of mass moves the model sideways only, the `origin
    /// offset` every way, both turned with the object.
    #[test]
    fn a_halo1_model_stands_beside_its_center_of_mass() {
        let place = frame(LEFT, [10.0, 0.0, 3.0], 1.0);
        let stand = Halo1Stand { center_of_mass: [0.5, 0.0, 2.0], origin_offset: [0.25, 0.0, 1.0] };
        assert!(close(position_of(&stand.stand(&place)), [10.0, -0.25, 4.0]), "{:?}", position_of(&stand.stand(&place)));
        assert_eq!(Halo1Stand::default().stand(&place), place, "scenery without either stands where it is placed");
    }

    #[test]
    fn a_family_is_what_hangs_on_an_object_at_any_depth() {
        let objects = table(
            GameId::Halo3,
            vec![
                row(placed(0, 7), None),
                row(placed(1, 3), Some(0)),
                row(ObjectOrigin::Sky { index: 0 }, None),
                row(ObjectOrigin::VariantChild { element: 0 }, Some(1)),
                row(ObjectOrigin::Held { hand: 0 }, Some(3)),
                // Placement 7 once more, after a deletion was taken back.
                row(placed(2, 7), None),
            ],
        );
        assert_eq!(objects.family(ObjectIndex(0)), at(&[0, 1, 3, 4]));
        assert_eq!(objects.family(ObjectIndex(3)), at(&[3, 4]));
        assert_eq!(objects.get(ObjectIndex(4)).map(|object| object.root), Some(ObjectIndex(0)));
        assert_eq!(objects.created_with(ObjectIndex(4)), Some(1), "made with the placed object it hangs from first");
        assert_eq!(objects.created_with(ObjectIndex(2)), None, "a sky came with nothing");
        assert_eq!(objects.of_placement(7), Some(ObjectIndex(5)), "the last one made of it");
        assert_eq!(objects.of_placement(1), None);
    }

    /// A chain of parents that closes on itself ends.
    #[test]
    fn a_ring_of_parents_ends() {
        let objects = table(GameId::Halo3, vec![row(placed(0, 0), Some(1)), row(placed(1, 1), Some(0)), row(placed(2, 2), None)]);
        assert_eq!(objects.family(ObjectIndex(2)), at(&[2]));
        assert_eq!(objects.family(ObjectIndex(0)), at(&[0, 1]));
    }

    /// A child hangs from the parent's node as it stands: in the default pose,
    /// then in a stored one that lifts the node by 5 more.
    #[test]
    fn a_child_hangs_from_the_node_as_it_stands() {
        let kit = test_kits::documents(GameId::Halo3, Vec::new());
        let tags = kit.tags();
        let hang = |pose: Option<Arc<[[f32; 4]]>>| {
            let mut parent = row(placed(0, 0), None);
            parent.transform = frame(LEFT, [10.0, 0.0, 0.0], 1.0);
            (parent.model, parent.pose) = (Some(0), pose);
            let mut objects = table(GameId::Halo3, vec![parent, row(ObjectOrigin::VariantChild { element: 0 }, Some(0))]);
            objects.local_north = std::f32::consts::FRAC_PI_4;
            objects.models.push(raised_model(1.0));
            let mut pass = ObjectPass::over(objects, None, ObjectInputs { cubemaps: &[], held_weapons: false }, &tags);
            let marker = MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: frame(UPRIGHT, [2.0, 0.0, 0.0], 1.0), follow: Follow::Node };
            pass.attach(ObjectIndex(1), &marker, "", 1.0);
            let child = pass.out.objects[1].clone();
            assert_eq!(child.functions.inputs().get(FunctionName::COMPASS), Some(0.125));
            (position_of(&child.transform), child.attach)
        };
        let (place, attach) = hang(None);
        assert!(close(place, [10.0, 2.0, 1.0]), "{place:?}");
        assert!(attach.is_some_and(|attach| attach.node == 0 && close(position_of(&attach.local), [2.0, 0.0, 0.0])), "{attach:?}");
        let (place, _) = hang(Some(Arc::from(vec![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 5.0]])));
        assert!(close(place, [10.0, 2.0, 6.0]), "{place:?}");
    }

    /// A roll is of the unique id, so another place in the list keeps it; Halo
    /// CE has no id, and a row without one falls back to its slot.
    #[test]
    fn an_object_rolls_by_its_unique_id() {
        let mut placement = tests::placement(ObjectType::Crate);
        placement.unique_id = 0x1234;
        assert_eq!(placement_roll(GameId::Halo3, 1, &placement), placement_roll(GameId::Halo3, 9, &placement));
        assert_ne!(placement_roll(GameId::HaloCe, 1, &placement), placement_roll(GameId::HaloCe, 9, &placement));
        placement.unique_id = 0;
        assert_ne!(placement_roll(GameId::Halo3, 1, &placement), placement_roll(GameId::Halo3, 9, &placement));
        let parent = VariantRoll::Seeded(5);
        assert_ne!(child_roll(parent, 0), child_roll(parent, 1), "two children of one parent");
        assert_eq!(child_roll(VariantRoll::Likeliest, 1), VariantRoll::Likeliest, "all of an opened object is the likeliest");
    }

    /// Halo 2 makes an edited object anew, with all it makes itself; what a
    /// placement hung on it is another object. The other games keep a roll.
    #[test]
    fn only_halo2_rolls_an_edited_object_again() {
        let rows = || {
            let mut rows = vec![row(placed(0, 0), None), row(placed(1, 1), Some(0)), row(ObjectOrigin::VariantChild { element: 0 }, Some(0))];
            rows.iter_mut().for_each(|row| row.roll = VariantRoll::Seeded(5));
            rows
        };
        let rolls = |objects: &LevelObjects| objects.objects.iter().map(|object| object.roll).collect::<Vec<_>>();
        let mut halo2 = table(GameId::Halo2, rows());
        assert!(halo2.roll_again(&[ObjectIndex(0)]).is_empty(), "nothing with a choice looks the same");
        let (kept, next) = (VariantRoll::Seeded(5), VariantRoll::Seeded(5).again());
        assert_eq!(rolls(&halo2), [next, kept, next]);
        let mut halo3 = table(GameId::Halo3, rows());
        halo3.roll_again(&[ObjectIndex(0)]);
        assert_eq!(rolls(&halo3), [kept; 3]);
    }

    /// A splice writes the family and nothing else, appends what is new, and
    /// brings the models that came with it. In Halo 2 the table's roll stands.
    #[test]
    fn a_splice_takes_the_family_alone() {
        for game in [GameId::Halo2, GameId::Halo3] {
            let mut objects = table(game, vec![row(placed(0, 0), None), row(placed(1, 1), None)]);
            objects.models.push(raised_model(1.0));
            objects.objects[1].roll = VariantRoll::Seeded(1);

            let mut single = table(game, vec![inert(&objects.objects[0]), objects.objects[1].clone(), row(ObjectOrigin::VariantChild { element: 0 }, Some(1))]);
            let came_with_it = raised_model(2.0);
            single.models = vec![objects.models[0].clone(), came_with_it.clone()];
            single.objects[0].name = Some("not of the family".to_owned());
            single.objects[1].model = Some(1);
            single.objects[1].roll = VariantRoll::Seeded(2);

            objects.splice(&single, &at(&[1, 2]));
            assert_eq!(objects.objects.len(), 3);
            assert_eq!(objects.objects[0].name, None);
            assert!(objects.model_of(ObjectIndex(1)).is_some_and(|model| Arc::ptr_eq(model, &came_with_it)));
            assert_eq!(objects.family(ObjectIndex(1)), at(&[1, 2]));
            let stands = if game == GameId::Halo2 { VariantRoll::Seeded(1) } else { VariantRoll::Seeded(2) };
            assert_eq!(objects.objects[1].roll, stands, "{game:?}");
        }
    }
}
