//! Halo 4 / H2AMP: `sound_combiner` (`scmb`) tags, and the one place the
//! game plays them.
//!
//! A combiner is one block, `entries` (definitions `halo4_mcc` /
//! `halo2amp_mcc` `sound_combiner.json`, identical in both: at most 32
//! rows, `k_maximum_sound_combiner_defintion_entry_count`), each row a
//! `sound` reference (`snd!` only).
//!
//! # Where the game resolves one (traced, `halo4_tag_test` / `halo2a_tag_test`)
//!
//! A byte search of each build's code for the group tag `scmb`
//! (`0x73636D62`) finds exactly one function that names it: the object
//! impulse, H4 `0x14020D230` (compare at `0x14020D329`), H2AMP
//! `0x140208ED0` (`0x140208FC9`). Every other path that is handed an
//! `scmb` tag index treats it as a sound: the emitter post (message `0x27`
//! from H4 `0x1402047D0` / the object emitter post `0x14020CF80`, handled by
//! the dispatcher `0x140207D40` and posted by `0x140204DF0`) calls
//! `tag_get('snd!', index)` (`0x1400F5390`), which on a group mismatch logs
//! "tag_get(0x%x) expected group '%s' but got group '%s'" and reads the
//! combiner's data as a sound definition. That is no rule to reproduce: the
//! preview leaves such a post out and says so.
//!
//! The object impulse (H4 `0x14020D230(object, sound, marker, position,
//! forward, …)`, H2AMP `0x140208ED0`, the same shape):
//!
//! - **A `snd!`** posts the sound (`0x14020D460`) with the object's
//!   first-person flag (`0x140204BC0`) and the playback parameters of
//!   `0x14020D070` (the callback table `0x1419570F8` when the sound's
//!   `flags` has `link count to owner unit` and the object is of type 2,
//!   else the default `0x1419570D8`; see "The object impulse's other
//!   inputs" below) — unless the global pair below
//!   equals `(object, sound)`.
//! - **An `scmb`**: nothing when the combiner has no entries, or when entry
//!   0's sound is `NONE`. Otherwise the post's location is built from
//!   entry 0's sound (`0x14020D140`: the marker, position and forward, and
//!   the location bit 0 when entry 0's sound `flags` has `ignore node
//!   transform`), and the sound posted is the **last non-`NONE` entry**
//!   (the walk keeps the previous index across a `NONE`; with entry 0 set
//!   it never ends at `NONE`). The post takes the default parameters
//!   (`0x1419570D8`; H2AMP `0x141956AE0`) and first-person flag 0, and the
//!   global pair is not consulted. Only one sound plays: the combiner's
//!   other entries are not posted.
//!
//! [`combiner_impulse_pick`] is that rule; [`read_sound_combiner`] reads a
//! tag's entries with a reference to a tag the store does not hold read as
//! `NONE` (the game's tag index of an unloaded reference), and whether
//! entry 0's sound has `ignore node transform`.
//!
//! # The object impulse's global guard (traced: dead in both builds)
//!
//! The `snd!` branch skips its post when the global pair H4
//! `dword_14222A8D8` / `dword_14222A8DC` (H2AMP `dword_14222B980` /
//! `dword_14222B984`) equals `(object, sound)`. Cross-references to the
//! pair in each build: the impulse's two reads (H4 `0x14020D280` /
//! `0x14020D288`; H2AMP `0x140208F20` / `0x140208F28`) and two writes, both
//! of the constant `NONE` (`0xFFFFFFFF`) at the end of the deferred update
//! in `game_sound_dispatch_main_to_audio` (H4 `0x140207980`, writes at
//! `0x140207CC8` / `0x140207CD2`; H2AMP `0x1402035C0`, `0x140203908` /
//! `0x140203912`). Nothing stores a real object or sound there, and the
//! branch is entered only with a sound other than `NONE`, so the guard never
//! skips a post in these builds (a "last posted object and sound" dedupe
//! whose store was compiled out). The preview has nothing to model; this
//! note is the record ([`IMPULSE_GUARD_IS_DEAD`]).
//!
//! # An object's emitter (object `+604`): who has one (traced, H4)
//!
//! Several producers post on the object's own Wwise emitter when it has one
//! and through the object impulse when it does not; only the impulse
//! resolves a combiner, so whether the object has an emitter decides what
//! an `scmb` does there.
//!
//! - **Bipeds**: the biped update (`0x140F02A80`) calls `0x140EFF660`
//!   immediately before the sweetener producer (`0x140F02710`; call sites
//!   `0x140F033DF`, `0x140F033ED`). `0x140EFF660` releases the emitter
//!   (`0x1402048C0`, `+604 = 0`) when the unit's word `+364` has bit
//!   `0x4` (a runtime bit with no definition name: "the unit is dead"; it
//!   is set by the unit kill `0x140EE8D20`, the function that asserts
//!   "depleter", and cleared by `0x140E4F160` / `0x140F32920`), and
//!   otherwise allocates one when `+604` is zero (`0x140203EA0`, a pool;
//!   a full pool returns `NONE`, which is not zero). So a living biped
//!   always posts on its emitter, and a dead one through the impulse
//!   ([`biped_has_emitter`]).
//! - **Vehicles**: the vehicle update (`0x140F20CB0`, disassembled
//!   `0x140F21062` – `0x140F21198`) runs the seat walk (below) and keeps an
//!   emitter (allocating one at `0x140F21133` when `+604` is zero) while
//!   **any** seated unit has its word `+1156` (`0x484`) or `+1180`
//!   (`0x49C`) other than `NONE` — the walk's `isAnybodyInVehicle` — and
//!   releases it (`0x140F21193`) when none has. The emitter's player bit
//!   (`+0xF48` bit `0x4000`, re-sent through `0x140204B40` when it
//!   changes) is `isPlayerInVehicle`: a seated unit's `+1180` is a local
//!   user's player (`0x140204D10`). `+1180` is the unit's player index
//!   (`0x140EFF660` marks a biped's emitter as the player's from it);
//!   `+1156` is the unit's AI `actor_index`: the unit delete `0x140E7A360`
//!   (`units.cpp`) asserts `unit->player_index==k_player_index_none` on
//!   `+1180`, `unit->actor_index==NONE` on `+1156` and
//!   `unit->simulation_actor_index==NONE` on `+1160` (Ares H3
//!   `_unit_datum::actor_index`, `player_index`)
//!   ([`vehicle_has_emitter`], [`vehicle_seat_query`]).
//! - **Weapons**: `weapon_ready` (`0x140EA8880`, the " ws: %s immediate"
//!   log; called by the unit's weapon readying `0x140F444B0` at
//!   `0x140F44982`, the function that logs "unit %s weapon-class %s:%s:%s
//!   failed", and by `0x140F189B0`, the equipment (`eqip`) routine that,
//!   when its use ends, readies the unit's current weapon again through
//!   `0x140F452C0(unit, unit +1598)` or `0x140E67B60`; so `weapon_ready`
//!   only ever readies the weapon in a unit's hands) allocates one when
//!   `+604` is zero
//!   (`0x140EA8CB3`; its guard `0x14006FE10` is the constant 0) and marks
//!   it the player's (`+1593`, from `0x140E935D0`). The unit's weapon
//!   put-away `0x140F443E0` releases it through `0x140EAD7F0` (`+604 = 0`),
//!   and so does `0x140EAB010` (the weapon stowed on its owner). So a
//!   weapon has an emitter only while a unit holds it readied; a weapon
//!   lying in the world, stowed, or created as a model variant child has
//!   none ([`weapon_has_emitter`]).
//! - **Every other type**: none. The only allocations of the emitter pool
//!   (`0x140203EA0`; its code cross-references) are the three above (biped
//!   `0x140EFF750`, vehicle `0x140F21133`, weapon `0x140EA8CB3`) and the
//!   audio reset `0x140E58B80` (`0x140E58C8E`), which walks every object
//!   and re-creates an emitter only where `+604` is already set. The other
//!   writers of `+604` set no emitter: object creation `0x140E48050`
//!   zeroes it (`0x140E48819`; Hex-Rays fails there, disassembled), and
//!   `0x140EB7240` / `0x140EEEAA0` are member-wise copies of a state
//!   record and of `ObjectInstance` (copy constructors). So equipment,
//!   scenery, crates, devices, projectiles, giants and every other type
//!   never have one, and a producer that prefers the emitter takes the
//!   impulse there ([`object_has_emitter`]).
//!
//! # The vehicle seat walk (traced, H4 `0x140E6B550` / `0x140E6BED0`)
//!
//! `0x140F20770` (the impulse's seat query, and the vehicle update's own
//! copy of the loop) starts the walk with `0x140E6B550(vehicle)`: it climbs
//! from the object to its parent (`+36`) while the object has a parent,
//! has `_object_created_with_parent_bit` (`0x1000000`) in its object flags
//! `+16` (named by the flag dump `0x1406AFE20`, "objectFlags", every
//! caller passing object `+0x10`; H2AMP `0x1406AD487`), its own unit
//! definition (`tag_get('unit', [object +8])`, `0x140E6B584`: the
//! climbing object's definition index, which Hex-Rays drops; flags at
//! `+468`) has no `top level for AOE damage` (`unit_flags_part1`, mask
//! `0x40000`), and the parent is a unit (type
//! mask `0x2003`: biped, vehicle, giant). Then `0x140E6BED0` yields every
//! unit among the walk root's children (the `+32` first child, `+28` next
//! sibling chain), and then, for each child of the root that is a unit and
//! has `_object_created_with_parent_bit`, every unit among that child's
//! children. A unit
//! yielded is "seated": `isAnybodyInVehicle` when its `+1156` or `+1180`
//! is set, `isPlayerInVehicle` when its `+1180` names a local user's
//! player. H2AMP is the same (`0x140F1F680` → `0x140E6A6B0` /
//! `0x140E6B030`, vehicle update `0x140F1FBC0` at `0x140F1FF7D` –
//! `0x140F200AA`) ([`vehicle_seat_query`]).
//!
//! `_object_created_with_parent_bit`'s writer: object creation
//! `0x140E48050` sets it through the bitset setter at `0x140E489A7`
//! (`0x140E5B7E0(&flags, 24, object +0xB3 == 5)`): the identifier's source
//! byte (`+0xB3`, beside the type byte `+0xB2` the walk reads) is
//! `_object_source_parent` (5, Ares `e_object_source`), an object made by
//! its parent's model variant (`object_create_children`). Ares clears it
//! only when the child is detached (`object_detach_immediate`,
//! `objects.cpp:3332`); a seat entry does not set it. So the walk climbs
//! from, and looks one level into, a unit that is its parent's model
//! variant child (a turret on its vehicle), never a unit seated by entry.
//!
//! H2AMP's emitter writers follow H4's one for one, from the pool's
//! cross-references: allocation `0x1401FFAC0` from the reset
//! `0x140E57C80`, `weapon_ready` `0x140EA72E0` (decompiled: the same guard,
//! constant 0 `0x14006FD70`; player byte `+1601`), the biped `0x140EFE560`
//! and the vehicle `0x140F1FBC0`; release `0x140200500` from `0x140EA9A70`
//! and `0x140EAC890` (the two weapon releases, by position; not
//! decompiled), the biped, the vehicle and three delete paths.
//!
//! # The emitter post with a combiner (traced, H4)
//!
//! The emitter post (`0x140204DF0`) reads the tag with `tag_get('snd!')`:
//! for a combiner that is the combiner's 12-byte root (the `entries` block
//! header) read as a sound definition, whose `flags` word is the entry
//! count and whose event ids (`+12`, `+16`, `+20`) lie past the combiner's
//! root. What plays is whatever those bytes name: not a rule; the preview
//! plays nothing there and says so.
//!
//! # The object impulse's other inputs (traced, H4)
//!
//! - **The callback table** (`0x14020D070`): `0x1419570F8` when the sound's
//!   `flags` has `link count to owner unit` and the object's type is 2
//!   (weapon), else `0x1419570D8`. The two tables differ only in slot 3:
//!   the default's `0x140203D60` (an object-has-a-facial-animation
//!   predicate), the other's null. Slot 3 is read only by the frame's
//!   "facial animation" resource prediction pass (`0x1401F8270` →
//!   `0x1403529F0`), which preloads a tracked sound's lipsync resource. It
//!   changes no voice, gain or location: nothing for the preview to play
//!   differently ([`impulse_callbacks`]).
//! - **The first-person bit** (`0x140204BC0(object, 1)`, posted as request
//!   flag `0x800`): for a vehicle (type 1) the answer of its parent's
//!   vehicle seat query (`0x140F20770`, decompiled: its `isPlayerInVehicle`
//!   output, 1 when a unit seated in the parent has a player, unit `+1180`,
//!   that is a local user's player, `0x140204D10`) when its parent is a
//!   vehicle, else 0; for any other object, 1 when one of the four local players' units
//!   is the object or related to it (`0x140E464D0` either way round). A
//!   combiner's post passes 0 ([`impulse_first_person`]).
//! - **The location** (`0x14020D140`, consumed by slot 0 `0x1402036D0`):
//!   the marker's node (node 0 for `NONE`) and the given point and
//!   forward; with the located sound's `flags` `ignore node transform` the
//!   point is used as a world point, not transformed by the node
//!   ([`impulse_location`], [`impulse_world_point`]). The sweetener
//!   producers pass the point `(0, 0, 0)` and forward `(1, 0, 0)`
//!   (`off_1421E5978` / `off_1421E5998`), so such a post lands at the world
//!   origin.
//! - **Slot 0** (`0x1402036D0`, decompiled): after the point is placed
//!   (node-transformed, or taken as a world point), for an object of type
//!   0, 1 or 13 (the mask `0x2003`) it first asks `0x140F68820(object)`
//!   — the object is not `NONE` and one of its mover's four tasks
//!   (`0x140F5A180`, mover types `0x3003`, 28-byte rows) is active (`+0`
//!   and `+8` not `NONE`, byte `+26` set, `0x140F201C0`) with kind `+4`
//!   equal to 1 (`0x140F3EE20(object, 1)`) — and when it holds,
//!   `0x1400A2C60(location, point)` recomputes the post's **cluster
//!   reference** (the BSP leaf under the point: `collision_bsp_reference_
//!   test_point`, then the leaf's cluster) in place of the object's own
//!   (`0x140E441B0`). The point is not changed by it: the preview places
//!   every voice by its point and derives the cluster from it, which is
//!   what that recompute gives, so there is nothing more to model
//!   ([`IMPULSE_CLUSTER_FROM_POINT_TYPES`]). Then, for a biped (type 0)
//!   only, it adds `0.4 · (0, 0, 1)` (`off_1421E59A8` holds `(0, 0, 1)`)
//!   to the point, whether it was node-transformed or a world point
//!   ([`BIPED_IMPULSE_RAISE`], [`impulse_raise`]).
//!
//! # H2AMP (re-traced, `halo2a_tag_test`)
//!
//! - The impulse `0x140208ED0`: the same two branches (`snd!` → playerness
//!   `0x140200800(object, 1)`, location `0x140208DD0`, callbacks
//!   `0x140208D00`, post `0x140209100`; `scmb` → entry 0 located, the last
//!   non-`NONE` entry posted with the default table `0x141956AE0` and
//!   first-person 0).
//! - The location `0x140208DD0` **differs**: location bit 0 is set when
//!   the located sound's `flags` has `ignore node transform` **or** its
//!   event id (`Event Name`, `+12`) is `0x935E7602` or `0x9A646C81`. The
//!   same pair is tested by the emitter post `0x14020CF90` and by
//!   `0x14020B840`; H4's `0x14020D140` tests the flag only
//!   ([`H2AMP_WORLD_POINT_EVENT_IDS`], [`impulse_world_point`]). The two
//!   ids are the Wwise short ids (FNV-1 32 of the lowercased name) of the
//!   `Event Name` of two kit sounds, the UNSC turret's fire:
//!   `ca_wpn_turret_unsc_fire_nonplayer` (`0x935E7602`,
//!   `sound\sway\weapons\turret_unsc\ca_wpn_turret_unsc_fire`) and
//!   `ca_wpn_turret_unsc_fire_lod` (`0x9A646C81`,
//!   `…\ca_wpn_turret_unsc_fire_lod`); recovered by hashing every `Event
//!   Name`, `Player Event Name` and `Fallback Event Name` of the 4,785
//!   `sound` tags in the H2AMP kit (5,499 distinct names), and these two
//!   were the only matches, both `Event Name`. So `+12` is the `Event
//!   Name`'s short id, as the post's event id is.
//! - The callback tables (`0x140208D00`): `0x141956B00` for a weapon whose
//!   sound has `link count to owner unit` (flags bit `0x4`, type mask
//!   `0x4`), else `0x141956AE0`; slot 0 `0x1401FF2F0` in both, slot 3
//!   `0x1401FF980` in the default and null in the other (as H4's).
//! - Slot 0 `0x1401FF2F0`: H4's `0x1402036D0` line for line (types
//!   `0x2003`, `0x140F65F70` → `0x14009F990` cluster recompute, the biped
//!   raise `0.4 · (0, 0, 1)` from `off_1421E6A18`).
//! - The first-person bit `0x140200800(object, 1)`: H4's `0x140204BC0`
//!   (a vehicle asks its vehicle parent's seat query `0x140F1F680`; any
//!   other object, the four local players' units through `0x140E455A0`
//!   either way round).
//! - The biped emitter: the biped update `0x140F01980` calls `0x140EFE560`
//!   (`0x140F022DF`) just before the sweetener producer `0x140F01610`
//!   (`0x140F022ED`); `0x140EFE560` releases the emitter (`0x140200500`,
//!   `+604 = 0`) when the unit's word `+364` has bit `0x4`, and otherwise
//!   allocates one (`0x1401FFAC0`) when `+604` is zero: H4's
//!   `0x140EFF660`.
//! - The animation cue callback `0x140E3A450`: the emitter post
//!   `0x140200410` when the sound's `flags` byte has no `has lipsync data`
//!   and object `+604` is set, else the impulse `0x140208ED0` (H4's
//!   `0x140E3B3A0`).
//!
//! What `0x140E464D0` (H4) / `0x140E455A0` (H2AMP) answers, decompiled:
//! `(a, b)` is true when `a` is `b` or one of `b`'s ancestors (the parent
//! walk through object `+36`); "either way round" makes the first-person
//! bit true for the local player's unit itself, any object under it (a
//! carried weapon) and any object above it (the vehicle it rides).

//! # Where the preview meets a combiner
//!
//! | Reference | Path in the game | Preview |
//! |---|---|---|
//! | vehicle, weapon, equipment `Sound Sweeteners` | object impulse `0x14020D230` | played: the last non-`NONE` entry ([`resolve_sweetener_combiners`]), at the world origin when entry 0's sound ignores the node transform |
//! | biped `Sound Sweeteners` | the biped's emitter (`0x1402047D0`, object `+604`) while it lives, the impulse once it is dead (above) | resolved, played only when the owner has no emitter ([`crate::sound::sound_object_sweeteners::SweetenerOwner::has_emitter`]); the preview's bipeds never die, so not played, and the plan says so |
//! | animation `sound references` (`sound^`, `scmb` allowed) | the cue callback `0x140E3B3A0` (from the frame-event walk `0x1403DD9F0`, called by `0x1415A9000`): the emitter (`0x1402047D0`) when the object has one and the sound's `flags` byte has no `has lipsync data` (a combiner's entry count never sets it), else the impulse `0x14020D230` | resolved by the graph reader ([`crate::sound::game_sound::COMBINER_CUE_PREFIX`]); played only on an owner without an emitter (`game_sound::cue_permission`); a plain sound with `has lipsync data` takes the impulse's placement on any owner (`game_sound::cue_post`) |
//! | acoustics `entry sound` / `exit sound` | the palette cue `0x14020BA30` → `0x140205870` → `0x1400D0EC0`: `tag_get('snd!')` and the emitter post `0x140204DF0`; no combiner resolution | not played: the reader drops the reference and notes it (`sound_environment_definitions`) |
//! | device control `action denied sound` | the interaction handler `0x1401C6C60` (case 2, control `+720`) → `0x14020CF80` on the **denied player's unit**: its emitter when it has one (the emitter post above), nothing when it has none, the impulse only for object `NONE` | not played: the device reader notes it (`game_sound::read_device_sounds`); the preview has no interaction producer |
//! | device sounds through `0x140F2BE40` (`hold start`, machine and control edges) | `effe` → the effect, `snd!` → the impulse (marker `NONE`, point `(0, 0, 0)`; no emitter check), anything else → `halt()` (an assert; nothing posts) | the definition allows no `scmb` there; a device's sounds are posted as object impulses at the origin point (`SoundWorld::device_impulse`) |
//! | effect parts (`type`, no `scmb` in the allowed list) | `event_generate_part` `0x14037A7B0`: on an effect's object, not detached, the object's emitter when it has one, else the impulse (marker node and node-local point); detached or objectless, the world post | the definition does not allow one; a part on an owner without an emitter takes the impulse's placement (`SoundWorld::effect_part_object_impulse`) |
//! | footsteps (`material effects` sounds) | the material effect play `0x14050E340`: the object's emitter, else the located post `0x14020D660` at the contact point; never the impulse | not an object impulse |

use std::collections::HashSet;

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario_lights::elements_of;
use crate::sound::sound_commands::SilenceReason;
use crate::sound::sound_object_sweeteners::{ObjectSweetenerRow, SweetenerEmitter, SweetenerSound, sweetener_emitter};
use crate::sound::sound_scene::{PlanDiagnostic, strip_tag_extension};
use crate::tag_files::BackendTags;

/// The object impulse's `(object, sound)` guard never skips a post in the
/// MCC builds: its pair is only ever written `NONE` (H4 `0x140207980`,
/// H2AMP `0x1402035C0`; see the module note). Kept as a named fact for the
/// tests and the plan's readers.
pub const IMPULSE_GUARD_IS_DEAD: bool = true;

/// Whether `game` has `sound_combiner` tags the object impulse resolves
/// (Halo 4 and H2AMP; Reach's kit has the group too, but this rule was
/// traced only in these two builds).
pub fn has_sound_combiners(game: GameId) -> bool {
    matches!(game, GameId::Halo4 | GameId::Halo2Amp)
}

/// A combiner's `entries`: each row's `sound` path without extension, or
/// `None` where the game's tag index is `NONE` (an empty reference, or a
/// tag the store does not hold).
pub fn read_combiner_entries(root: &TagStruct<'_>, exists: impl Fn(&str) -> bool) -> Vec<Option<String>> {
    elements_of(root, "entries")
        .iter()
        .map(|e| {
            let path = e.read_tag_ref_path("sound")?;
            let path = strip_tag_extension(&path, &["sound"]);
            (!path.is_empty() && exists(&path)).then_some(path)
        })
        .collect()
}

/// A combiner as the object impulse reads it: its entries
/// ([`read_combiner_entries`]) and the location flag of entry 0's sound.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CombinerEntries {
    pub entries: Vec<Option<String>>,
    /// Entry 0's sound sets location bit 0 ([`impulse_world_point`]: its
    /// `flags` `ignore node transform`, H4 `0x14020D140`; in H2AMP also its
    /// event id, `0x140208DD0`). False when entry 0 is `NONE` or its tag
    /// does not read.
    pub first_ignores_node_transform: bool,
}

impl CombinerEntries {
    /// Entries with no location flag (tests, hosts that read no sound).
    pub fn new(entries: Vec<Option<String>>) -> Self {
        CombinerEntries { entries, first_ignores_node_transform: false }
    }
}

/// Whether a sound tag's `flags` has `ignore node transform` (Halo 4 /
/// H2AMP `SoundEventDefinitionFlags`; read by option name).
pub fn sound_ignores_node_transform(root: &TagStruct<'_>) -> bool {
    crate::sound::sound_definitions::flag(root, "flags", "ignore node transform")
}

/// Whether a sound tag, as the impulse's located sound, makes the impulse
/// take its point as a world point ([`impulse_world_point`]: its `flags`
/// `ignore node transform`, and in H2AMP its `Event Name`'s id).
pub fn sound_located_at_world_point(game: GameId, root: &TagStruct<'_>) -> bool {
    let event = crate::sound::sound_definitions::named(root, "event name").and_then(|field| match field.value()? {
        blam_tags::TagFieldData::StringId(sid) | blam_tags::TagFieldData::OldStringId(sid) => Some(sid.string).filter(|s| !s.is_empty()),
        _ => None,
    });
    impulse_world_point(game, sound_ignores_node_transform(root), event.as_deref())
}

/// Read the combiner at `path` (no extension) from `tags`: its entries as
/// [`read_combiner_entries`] reads them, an entry being `NONE` when its
/// sound is not a tag of the store, and entry 0's location flag.
pub fn read_sound_combiner(tags: &BackendTags, path: &str) -> Result<CombinerEntries, String> {
    let tag = tags.read_tag_shared("sound_combiner", path).map_err(|error| error.to_string())?;
    let exists = |sound: &str| {
        let name = blam_tags::tag_files::TagFileName::new(u32::from_be_bytes(*b"snd!"), "sound", sound.replace('/', "\\"));
        blam_tags::tag_files::TagFilesBackend::tag_file_exists(&**tags.backend(), &name) || tags.read_tag_shared("sound", sound).is_ok()
    };
    let entries = read_combiner_entries(&tag.root(), exists);
    let first_ignores_node_transform = entries.first().cloned().flatten().is_some_and(|first| tags.read_tag_shared("sound", &first).is_ok_and(|sound| sound_located_at_world_point(tags.game(), &sound.root())));
    Ok(CombinerEntries { entries, first_ignores_node_transform })
}

/// What the object impulse does with a combiner (H4 `0x14020D230`, H2AMP
/// `0x140208ED0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CombinerPick {
    /// It posts `sound` (the last non-`NONE` entry), located by entry 0's
    /// sound, `location`.
    Post { sound: String, location: String },
    /// The combiner has no entries: nothing posts.
    NoEntries,
    /// Entry 0's sound is `NONE`: nothing posts, whatever the later
    /// entries hold.
    FirstEntryNone,
}

/// The object impulse's pick from `entries` (see the module note).
pub fn combiner_impulse_pick(entries: &[Option<String>]) -> CombinerPick {
    let Some(first) = entries.first() else { return CombinerPick::NoEntries };
    let Some(location) = first else { return CombinerPick::FirstEntryNone };
    // The walk: an entry's index, or the previous one when it is `NONE`.
    // Entry 0 is set, so the walk ends on a sound.
    let sound = entries.iter().flatten().next_back().unwrap_or(location).clone();
    CombinerPick::Post { sound, location: location.clone() }
}

// ---- the object impulse's inputs (H4 0x14020D230) ----

/// Whether a biped has its own emitter (object `+604`) when its producers
/// run: `0x140EFF660`, called by the biped update `0x140F02A80` just before
/// the sweetener producer, releases it for a dead unit (unit word `+364`
/// bit `0x4`, set by the unit kill `0x140EE8D20`) and creates it otherwise.
pub fn biped_has_emitter(dead: bool) -> bool {
    !dead
}

/// Whether a weapon has its own emitter: only while a unit holds it
/// readied (`weapon_ready` H4 `0x140EA8880` allocates it, the put-away
/// `0x140F443E0` → `0x140EAD7F0` and the stow `0x140EAB010` release it;
/// H2AMP `0x140EA72E0`). A weapon lying in the world has none.
pub fn weapon_has_emitter(readied: bool) -> bool {
    readied
}

/// Whether a vehicle has its own emitter: while the seat walk finds anybody
/// seated (`isAnybodyInVehicle`: a seated unit's `+1156` or `+1180` set;
/// the vehicle update H4 `0x140F20CB0` at `0x140F21113`, H2AMP
/// `0x140F1FBC0` at `0x140F20025`), whether or not a player.
pub fn vehicle_has_emitter(seats: SeatQuery) -> bool {
    seats.anybody
}

/// The object types whose emitter something allocates (the module note:
/// the pool `0x140203EA0` has no other caller than these three and the
/// audio reset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitterKind {
    Biped,
    Weapon,
    Vehicle,
    /// Every other type (equipment, scenery, crates, devices, projectiles,
    /// giants, …): nothing allocates one.
    Other,
}

impl EmitterKind {
    pub fn of(kind: ObjectType) -> EmitterKind {
        match kind {
            ObjectType::Biped => EmitterKind::Biped,
            ObjectType::Weapon => EmitterKind::Weapon,
            ObjectType::Vehicle => EmitterKind::Vehicle,
            _ => EmitterKind::Other,
        }
    }
}

/// The state [`object_has_emitter`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EmitterInputs {
    /// A biped: the unit is dead (unit word `+364` bit `0x4`).
    pub dead: bool,
    /// A weapon: a unit holds it readied.
    pub readied: bool,
    /// A vehicle: its seat walk ([`vehicle_seat_query`]).
    pub seats: SeatQuery,
}

/// Whether an object has its own emitter (object `+604`) when a producer
/// that prefers it runs (the module note, H4 / H2AMP): a biped while it
/// lives ([`biped_has_emitter`]), a weapon while readied
/// ([`weapon_has_emitter`]), a vehicle while anybody is seated
/// ([`vehicle_has_emitter`]), and no other type ever.
pub fn object_has_emitter(kind: EmitterKind, inputs: EmitterInputs) -> bool {
    match kind {
        EmitterKind::Biped => biped_has_emitter(inputs.dead),
        EmitterKind::Weapon => weapon_has_emitter(inputs.readied),
        EmitterKind::Vehicle => vehicle_has_emitter(inputs.seats),
        EmitterKind::Other => false,
    }
}

/// One object as the seat walk sees it (H4 `0x140E6B550` /
/// `0x140E6BED0`, H2AMP `0x140E6A6B0` / `0x140E6B030`; module note).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SeatNode {
    /// Its parent object (`+36`), as an index into the walk's slice.
    pub parent: Option<usize>,
    /// A unit (type mask `0x2003`: biped, vehicle, giant).
    pub is_unit: bool,
    /// Its object flags (`+16`) have `_object_created_with_parent_bit`
    /// (`0x1000000`; set by object creation `0x140E48050` for an object
    /// whose source is `_object_source_parent`, a model variant child, and
    /// cleared on detach; module note): the walk climbs through it and
    /// looks one level into a root child that has it.
    pub seat_link: bool,
    /// Its own unit definition's `flags` (`unit_flags_part1`) has `top
    /// level for AOE damage` (`+468` mask `0x40000`): the climb stops
    /// there. The definition is the climbing object's own (`tag_get('unit',
    /// [object +8])`, disassembled at `0x140E6B584`).
    pub top_level_for_aoe_damage: bool,
    /// Unit `actor_index` (`+1156`) is not `NONE`: an AI controls it (the
    /// unit delete `0x140E7A360` asserts `unit->actor_index==NONE` there).
    pub has_actor: bool,
    /// Unit word `+1180` (its player index) is not `NONE`.
    pub has_player: bool,
    /// That player is one of the local users' (`0x140204D10`).
    pub local_player: bool,
}

/// The seat query's two outputs (H4 `0x140F20770`, H2AMP `0x140F1F680`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SeatQuery {
    /// `isAnybodyInVehicle`: a seated unit with `+1156` or `+1180` set.
    pub anybody: bool,
    /// `isPlayerInVehicle`: a seated unit whose player is a local user's.
    pub player: bool,
}

/// The seat walk from `vehicle` over `nodes` (module note): climb while the
/// object links to a unit parent, then every unit child of the root and
/// every unit child of a root child that is a linked unit.
pub fn vehicle_seat_query(nodes: &[SeatNode], vehicle: usize) -> SeatQuery {
    if vehicle >= nodes.len() {
        return SeatQuery::default();
    }
    let mut root = vehicle;
    // The climb (`0x140E6B550`); bounded by the node count against a cycle
    // the game's object graph cannot have.
    for _ in 0..nodes.len() {
        let node = &nodes[root];
        match node.parent {
            Some(parent) if node.seat_link && !node.top_level_for_aoe_damage && nodes.get(parent).is_some_and(|p| p.is_unit) => root = parent,
            _ => break,
        }
    }
    let children = move |of: usize| nodes.iter().enumerate().filter(move |(_, n)| n.parent == Some(of));
    let mut seated: Vec<&SeatNode> = children(root).filter(|(_, n)| n.is_unit).map(|(_, n)| n).collect();
    for (link, _) in children(root).filter(|(_, n)| n.is_unit && n.seat_link) {
        seated.extend(children(link).filter(|(_, n)| n.is_unit).map(|(_, n)| n));
    }
    SeatQuery { anybody: seated.iter().any(|n| n.has_actor || n.has_player), player: seated.iter().any(|n| n.has_player && n.local_player) }
}

/// Where the object impulse locates its post (`0x14020D140`, consumed by
/// the callback table's slot 0 `0x1402036D0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImpulseLocation {
    /// The marker's node (node 0 for `NONE`) transforms the given point:
    /// for the sweetener producers' `(0, 0, 0)`, the node's origin.
    ObjectNode,
    /// `ignore node transform`: the given point is a world point (for the
    /// sweetener producers, the world origin).
    WorldPoint([f32; 3]),
}

/// [`ImpulseLocation`] for a post given `point` (object space unless the
/// located sound ignores the node transform): a combiner is located by
/// its entry 0's sound, a `snd!` by itself.
pub fn impulse_location(ignore_node_transform: bool, point: [f32; 3]) -> ImpulseLocation {
    if ignore_node_transform { ImpulseLocation::WorldPoint(point) } else { ImpulseLocation::ObjectNode }
}

/// The height slot 0 (H4 `0x1402036D0`, H2AMP `0x1401FF2F0`) adds to a
/// biped's (object type 0) impulse point, along the world up `(0, 0, 1)`
/// (H4 `off_1421E59A8`, H2AMP `off_1421E6A18`, both read `(0, 0, 1)`):
/// `0.4 · up`, after the point is placed (node-transformed or a world
/// point). The world adds it to every object impulse of a biped owner
/// ([`impulse_raise`]).
pub const BIPED_IMPULSE_RAISE: f32 = 0.4;

/// The object types (H4 enum indices) for which slot 0 may recompute the
/// post's cluster reference from its point (mask `0x2003`: 0, 1, 13), when
/// the object's mover has an active task of kind 1 (`0x140F68820`). Only
/// the cluster changes, never the point; the preview derives a voice's
/// cluster from its point already (see the module note).
pub const IMPULSE_CLUSTER_FROM_POINT_TYPES: u32 = 0x2003;

/// Whether `game`'s object impulse is the one traced here (H4
/// `0x14020D230`, H2AMP `0x140208ED0`): its location, slot 0 and
/// first-person bit apply.
pub fn object_impulse_traced(game: GameId) -> bool {
    matches!(game, GameId::Halo4 | GameId::Halo2Amp)
}

/// What slot 0 adds to an object impulse's point on an object of type
/// `kind`: `(0, 0, 0.4)` for a biped ([`BIPED_IMPULSE_RAISE`]), nothing
/// otherwise and in other titles.
pub fn impulse_raise(game: GameId, kind: Option<ObjectType>) -> [f32; 3] {
    if object_impulse_traced(game) && kind == Some(ObjectType::Biped) { [0.0, 0.0, BIPED_IMPULSE_RAISE] } else { [0.0; 3] }
}

/// The two event ids for which H2AMP's location (`0x140208DD0`; also the
/// emitter post `0x14020CF90` and `0x14020B840`) sets location bit 0 even
/// without `ignore node transform`. H4's `0x14020D140` has no such test.
/// The compared word (`+12`) is the Wwise short id of the sound's `Event
/// Name`: the ids hash `ca_wpn_turret_unsc_fire_nonplayer` and
/// `ca_wpn_turret_unsc_fire_lod`, the `Event Name`s of the H2AMP kit's
/// `sound\sway\weapons\turret_unsc\ca_wpn_turret_unsc_fire` and
/// `…_fire_lod` (the only matches among the kit's event names; module
/// note).
pub const H2AMP_WORLD_POINT_EVENT_IDS: [u32; 2] = [0x935E_7602, 0x9A64_6C81];

/// Whether the object impulse takes its given point as a world point for
/// a located sound with `ignore node transform` = `ignore_node_transform`
/// and `Event Name` = `event` (location bit 0: H4 `0x14020D140`, H2AMP
/// `0x140208DD0`).
pub fn impulse_world_point(game: GameId, ignore_node_transform: bool, event: Option<&str>) -> bool {
    impulse_world_point_by_id(game, ignore_node_transform, event.map(crate::sound::sound_media::wwise_short_id))
}

/// [`impulse_world_point`] given the event's id itself.
pub fn impulse_world_point_by_id(game: GameId, ignore_node_transform: bool, event_id: Option<u32>) -> bool {
    ignore_node_transform || (game == GameId::Halo2Amp && event_id.is_some_and(|id| H2AMP_WORLD_POINT_EVENT_IDS.contains(&id)))
}

/// The object impulse's callback table (`0x14020D070`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpulseCallbacks {
    /// `0x1419570D8`: slot 3 is the facial-animation predicate
    /// `0x140203D60`.
    Default,
    /// `0x1419570F8`: slot 3 null (no lipsync resource prediction).
    OwnerUnit,
}

impl ImpulseCallbacks {
    /// Whether the frame's facial-animation prediction pass (`0x1401F8270`
    /// → `0x1403529F0`) asks this post's object about its lipsync
    /// resource. The only difference between the tables: no voice, gain or
    /// location changes with it.
    pub fn predicts_facial_animation(self) -> bool {
        self == ImpulseCallbacks::Default
    }
}

/// The table a `snd!` impulse takes: [`ImpulseCallbacks::OwnerUnit`] when
/// the sound's `flags` has `link count to owner unit` and the object is a
/// weapon (type 2), else the default. A combiner's post always takes the
/// default (`0x14020D230` passes `0x1419570D8` itself).
pub fn impulse_callbacks(link_count_to_owner_unit: bool, kind: Option<ObjectType>) -> ImpulseCallbacks {
    if link_count_to_owner_unit && kind == Some(ObjectType::Weapon) { ImpulseCallbacks::OwnerUnit } else { ImpulseCallbacks::Default }
}

/// What `0x140204BC0(object, 1)` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FirstPersonInputs {
    /// The object is a vehicle (type 1).
    pub object_is_vehicle: bool,
    /// Its parent object (`+36`) is a vehicle.
    pub parent_is_vehicle: bool,
    /// The parent vehicle's seat query (`0x140F20770`) answer.
    pub parent_vehicle_says_first_person: bool,
    /// One of the four local players' units is the object, one of its
    /// ancestors or one of its descendants (H4 `0x140E464D0`, H2AMP
    /// `0x140E455A0`, either way round: the parent walk through `+36`).
    pub related_to_local_player_unit: bool,
}

/// The impulse's first-person bit (request flag `0x800`): a `snd!`'s from
/// H4 `0x140204BC0` / H2AMP `0x140200800` (`(object, 1)`), a combiner's 0
/// (both impulses pass 0 to the post).
pub fn impulse_first_person(combiner: bool, inputs: FirstPersonInputs) -> bool {
    if combiner {
        return false;
    }
    if inputs.object_is_vehicle {
        return inputs.parent_is_vehicle && inputs.parent_vehicle_says_first_person;
    }
    inputs.related_to_local_player_unit
}

/// The diagnostic for a combiner posted on an object's own emitter (the
/// emitter post reads it as a sound; see the module note).
pub fn emitter_combiner_note(what: &str, combiner: &str) -> String {
    format!(
        "{what}: `{combiner}` is a sound_combiner posted on the object's own emitter (0x1402047D0 → 0x140204DF0), which reads it with tag_get('snd!') as a sound definition (its entry count as flags, its event ids from past the combiner's 12-byte root): no rule to play, not played; the object impulse (0x14020D230) resolves it only when the object has no emitter"
    )
}

/// Resolve each `scmb` row of an owner definition's `Sound Sweeteners`
/// as the object impulse would post it: the combiner's pick becomes the
/// row's [`SweetenerSound::Combined`], located at the world origin when
/// entry 0's sound ignores the node transform. A biped posts that pick only
/// when it has no emitter ([`biped_has_emitter`]: once dead), so its row is
/// resolved too and the plan says that a living biped's emitter post plays
/// nothing; a combiner that posts nothing leaves the row unplayed, with a
/// diagnostic (one a row, as the definition is read once). `kind`: the
/// owner definition's type (`None`: no producer, nothing to say).
///
/// `load` reads a combiner ([`read_sound_combiner`] in the plan).
pub fn resolve_sweetener_combiners(game: GameId, kind: Option<ObjectType>, owner: &str, rows: &mut [ObjectSweetenerRow], mut load: impl FnMut(&str) -> Result<CombinerEntries, String>, diagnostics: &mut Vec<PlanDiagnostic>) {
    if !has_sound_combiners(game) {
        return;
    }
    let Some(emitter) = kind.and_then(sweetener_emitter) else { return };
    let mut said: HashSet<String> = HashSet::new();
    for row in rows.iter_mut() {
        let SweetenerSound::Combiner(combiner) = &row.sound else { continue };
        let combiner = combiner.clone();
        let diagnose = |reason: SilenceReason, detail: String, out: &mut Vec<PlanDiagnostic>| out.push(PlanDiagnostic { reason, subject: owner.to_owned(), detail });
        match load(&combiner) {
            Ok(read) => match combiner_impulse_pick(&read.entries) {
                CombinerPick::Post { sound, .. } => {
                    if emitter == SweetenerEmitter::ObjectEmitter {
                        diagnose(
                            SilenceReason::UnsupportedVersion,
                            format!("{} (a living biped always has one: 0x140EFF660; once dead it would post `{sound}`, which the preview does not simulate)", emitter_combiner_note(&format!("Sound Sweeteners row {}", row.row), &combiner)),
                            &mut *diagnostics,
                        );
                    }
                    let world_origin = matches!(impulse_location(read.first_ignores_node_transform, [0.0; 3]), ImpulseLocation::WorldPoint(_));
                    row.sound = SweetenerSound::Combined { combiner, sound, world_origin };
                }
                CombinerPick::NoEntries => diagnose(SilenceReason::NoTrigger, format!("Sound Sweeteners row {}: sound_combiner `{combiner}` has no entries; the object impulse (0x14020D230) posts nothing", row.row), &mut *diagnostics),
                CombinerPick::FirstEntryNone => diagnose(SilenceReason::NoTrigger, format!("Sound Sweeteners row {}: sound_combiner `{combiner}`'s first entry names no loaded sound; the object impulse (0x14020D230) posts nothing", row.row), &mut *diagnostics),
            },
            Err(error) => {
                if said.insert(combiner.to_ascii_lowercase()) {
                    diagnose(SilenceReason::MissingTag, format!("Sound Sweeteners row {}: sound_combiner `{combiner}`: {error}", row.row), &mut *diagnostics);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_object_sweeteners::{SweetenerMode, plan_object_sweeteners};

    fn s(path: &str) -> Option<String> {
        Some(path.to_owned())
    }

    #[test]
    fn impulse_posts_the_last_set_entry() {
        let entries = [s("a"), s("b"), None, s("c"), None];
        assert_eq!(combiner_impulse_pick(&entries), CombinerPick::Post { sound: "c".into(), location: "a".into() });
        assert_eq!(combiner_impulse_pick(&[s("only")]), CombinerPick::Post { sound: "only".into(), location: "only".into() });
        // Trailing NONEs keep the earlier index.
        assert_eq!(combiner_impulse_pick(&[s("a"), None, None]), CombinerPick::Post { sound: "a".into(), location: "a".into() });
    }

    #[test]
    fn impulse_posts_nothing_without_a_first_entry() {
        assert_eq!(combiner_impulse_pick(&[]), CombinerPick::NoEntries);
        assert_eq!(combiner_impulse_pick(&[None, s("b"), s("c")]), CombinerPick::FirstEntryNone);
    }

    #[test]
    fn the_impulse_guard_is_recorded_dead() {
        // The pair is written only `NONE` (H4 0x140207980, H2AMP
        // 0x1402035C0): no post is ever skipped.
        const { assert!(IMPULSE_GUARD_IS_DEAD) };
    }

    fn combiner_row(row: u16, combiner: &str) -> ObjectSweetenerRow {
        ObjectSweetenerRow { row, function: "one".into(), sound: SweetenerSound::Combiner(combiner.into()), switch_point: 0.5, mode: SweetenerMode::Decreasing }
    }

    #[test]
    fn impulse_types_post_the_combiners_pick() {
        for kind in [ObjectType::Vehicle, ObjectType::Weapon, ObjectType::Equipment] {
            let mut rows = vec![combiner_row(0, "sound\\comb")];
            let mut diagnostics = Vec::new();
            resolve_sweetener_combiners(GameId::Halo4, Some(kind), "objects\\x", &mut rows, |_| Ok(CombinerEntries::new(vec![s("sound\\a"), s("sound\\b")])), &mut diagnostics);
            assert!(diagnostics.is_empty());
            assert_eq!(rows[0].sound, SweetenerSound::Combined { combiner: "sound\\comb".into(), sound: "sound\\b".into(), world_origin: false });
            let planned = plan_object_sweeteners(&rows, Some(kind), |_| None);
            assert_eq!(planned.len(), 1);
            assert_eq!(planned[0].sound, "sound\\b");
        }
    }

    /// A biped's combiner row is resolved (a dead biped posts it through
    /// the impulse) and said: a living biped posts it on its emitter, which
    /// plays nothing (H4 `0x140F02710`, `0x140EFF660`).
    #[test]
    fn biped_combiner_rows_resolve_and_are_said() {
        let mut rows = vec![combiner_row(2, "sound\\comb")];
        let mut diagnostics = Vec::new();
        resolve_sweetener_combiners(GameId::Halo2Amp, Some(ObjectType::Biped), "objects\\b", &mut rows, |_| Ok(CombinerEntries { entries: vec![s("sound\\a"), s("sound\\b")], first_ignores_node_transform: true }), &mut diagnostics);
        assert_eq!(rows[0].sound, SweetenerSound::Combined { combiner: "sound\\comb".into(), sound: "sound\\b".into(), world_origin: true });
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].reason, SilenceReason::UnsupportedVersion);
        let planned = plan_object_sweeteners(&rows, Some(ObjectType::Biped), |_| None);
        assert_eq!(planned.len(), 1);
        assert!(!planned[0].emitter_post_plays);
        assert!(planned[0].world_origin);
    }

    #[test]
    fn a_biped_has_an_emitter_while_it_lives() {
        assert!(biped_has_emitter(false));
        assert!(!biped_has_emitter(true));
        assert!(object_has_emitter(EmitterKind::Biped, EmitterInputs::default()));
        assert!(!object_has_emitter(EmitterKind::Biped, EmitterInputs { dead: true, ..EmitterInputs::default() }));
    }

    /// The emitter pool's only allocations (H4 `0x140203EA0`): a weapon
    /// while readied (`0x140EA8880`), a vehicle while anybody sits in it
    /// (`0x140F20CB0`), never any other type.
    #[test]
    fn every_type_answers_whether_it_has_an_emitter() {
        let none = EmitterInputs::default();
        assert!(!object_has_emitter(EmitterKind::Weapon, none), "a weapon lying in the world");
        assert!(object_has_emitter(EmitterKind::Weapon, EmitterInputs { readied: true, ..none }));
        assert!(!object_has_emitter(EmitterKind::Vehicle, none), "an empty vehicle");
        let ai = SeatQuery { anybody: true, player: false };
        assert!(object_has_emitter(EmitterKind::Vehicle, EmitterInputs { seats: ai, ..none }), "an AI driver keeps one too");
        for kind in [ObjectType::Equipment, ObjectType::Scenery, ObjectType::Crate, ObjectType::Machine, ObjectType::Control, ObjectType::Projectile, ObjectType::Giant, ObjectType::SoundScenery] {
            assert_eq!(EmitterKind::of(kind), EmitterKind::Other, "{kind:?}");
            let all = EmitterInputs { dead: false, readied: true, seats: SeatQuery { anybody: true, player: true } };
            assert!(!object_has_emitter(EmitterKind::of(kind), all), "{kind:?}");
        }
        assert_eq!(EmitterKind::of(ObjectType::Biped), EmitterKind::Biped);
        assert_eq!(EmitterKind::of(ObjectType::Weapon), EmitterKind::Weapon);
        assert_eq!(EmitterKind::of(ObjectType::Vehicle), EmitterKind::Vehicle);
    }

    /// The seat walk (H4 `0x140E6B550` / `0x140E6BED0`): unit children of
    /// the vehicle are seated; a linked unit child (bit `0x1000000`) is
    /// looked into one level; a linked vehicle climbs to its unit parent
    /// unless its definition has `top level for AOE damage`; a non-unit
    /// child seats nothing.
    #[test]
    fn the_seat_walk_finds_the_seated_units() {
        let unit = |parent| SeatNode { parent: Some(parent), is_unit: true, ..SeatNode::default() };
        let hog = SeatNode { is_unit: true, ..SeatNode::default() };
        // 0 the hog; 1 its turret (linked); 2 a player in the turret; 3 a
        // weapon on the hog (not a unit) carrying 4 a unit under it.
        let player = SeatNode { has_player: true, local_player: true, ..unit(1) };
        let turret = SeatNode { seat_link: true, ..unit(0) };
        let weapon = SeatNode { parent: Some(0), ..SeatNode::default() };
        let nodes = [hog, turret, player, weapon, unit(3)];
        assert_eq!(vehicle_seat_query(&nodes, 0), SeatQuery { anybody: true, player: true }, "the turret's gunner sits in the hog");
        assert_eq!(vehicle_seat_query(&nodes, 1), SeatQuery { anybody: true, player: true }, "the linked turret climbs to the hog");
        let top = SeatNode { top_level_for_aoe_damage: true, ..turret };
        let nodes_top = [hog, top, player, weapon, unit(3)];
        assert_eq!(vehicle_seat_query(&nodes_top, 1), SeatQuery { anybody: true, player: true }, "the turret's own child");
        // Not linked: the hog does not look into the turret.
        let plain = SeatNode { seat_link: false, ..turret };
        let nodes_plain = [hog, plain, player, weapon, unit(3)];
        assert_eq!(vehicle_seat_query(&nodes_plain, 0), SeatQuery::default(), "the turret itself has no controller");
        // A remote player is anybody, not a local player.
        let remote = SeatNode { local_player: false, ..player };
        assert_eq!(vehicle_seat_query(&[hog, turret, remote], 0), SeatQuery { anybody: true, player: false });
        // An AI actor.
        let actor = SeatNode { has_actor: true, ..unit(0) };
        assert_eq!(vehicle_seat_query(&[hog, actor], 0), SeatQuery { anybody: true, player: false });
        assert_eq!(vehicle_seat_query(&[hog], 0), SeatQuery::default());
        assert_eq!(vehicle_seat_query(&[hog], 5), SeatQuery::default());
    }

    /// `0x14020D140`: `ignore node transform` takes the given point as a
    /// world point; otherwise the node transforms it.
    #[test]
    fn impulse_location_follows_ignore_node_transform() {
        assert_eq!(impulse_location(true, [0.0; 3]), ImpulseLocation::WorldPoint([0.0; 3]));
        assert_eq!(impulse_location(false, [0.0; 3]), ImpulseLocation::ObjectNode);
        assert_eq!(BIPED_IMPULSE_RAISE, 0.4);
    }

    /// Location bit 0: the flag in both titles; H2AMP's two event ids too
    /// (`0x140208DD0`), never in H4 (`0x14020D140`).
    #[test]
    fn impulse_world_point_follows_the_flag_and_h2amp_event_ids() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert!(impulse_world_point(game, true, None));
            assert!(impulse_world_point(game, true, Some("any_event")));
            assert!(!impulse_world_point(game, false, None));
            assert!(!impulse_world_point(game, false, Some("any_event")));
        }
        for id in H2AMP_WORLD_POINT_EVENT_IDS {
            assert!(impulse_world_point_by_id(GameId::Halo2Amp, false, Some(id)));
            assert!(!impulse_world_point_by_id(GameId::Halo4, false, Some(id)), "H4 tests the flag only");
        }
        assert_eq!(H2AMP_WORLD_POINT_EVENT_IDS, [0x935E_7602, 0x9A64_6C81]);
        // The two ids are the short ids of the UNSC turret's fire events.
        assert_eq!(crate::sound::sound_media::wwise_short_id("ca_wpn_turret_unsc_fire_nonplayer"), 0x935E_7602);
        assert_eq!(crate::sound::sound_media::wwise_short_id("ca_wpn_turret_unsc_fire_lod"), 0x9A64_6C81);
        assert!(impulse_world_point(GameId::Halo2Amp, false, Some("CA_WPN_TURRET_UNSC_FIRE_LOD")), "short ids hash the lowercased name");
        assert!(!impulse_world_point(GameId::Halo4, false, Some("ca_wpn_turret_unsc_fire_lod")));
        assert!(!impulse_world_point_by_id(GameId::Halo2Amp, false, Some(0x1234_5678)));
    }

    /// Slot 0 (H4 `0x1402036D0`, H2AMP `0x1401FF2F0`): only a biped's point
    /// is raised, by 0.4 along +z; other types and titles are not.
    #[test]
    fn slot_zero_raises_a_bipeds_impulse_point() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(impulse_raise(game, Some(ObjectType::Biped)), [0.0, 0.0, 0.4]);
            for kind in [Some(ObjectType::Vehicle), Some(ObjectType::Weapon), Some(ObjectType::Equipment), Some(ObjectType::Giant), None] {
                assert_eq!(impulse_raise(game, kind), [0.0; 3], "{kind:?}");
            }
        }
        assert_eq!(impulse_raise(GameId::HaloReach, Some(ObjectType::Biped)), [0.0; 3]);
        // The cluster recompute's type mask: biped, vehicle and type 13.
        assert_eq!(IMPULSE_CLUSTER_FROM_POINT_TYPES, (1 << 0) | (1 << 1) | (1 << 13));
    }

    /// `0x14020D070`: the owner-unit table only for a weapon whose sound
    /// links its count to the owner unit; the tables differ only in the
    /// facial-animation prediction slot.
    #[test]
    fn impulse_callbacks_take_the_owner_unit_table_for_weapons_only() {
        assert_eq!(impulse_callbacks(true, Some(ObjectType::Weapon)), ImpulseCallbacks::OwnerUnit);
        for kind in [Some(ObjectType::Biped), Some(ObjectType::Vehicle), Some(ObjectType::Equipment), None] {
            assert_eq!(impulse_callbacks(true, kind), ImpulseCallbacks::Default);
        }
        assert_eq!(impulse_callbacks(false, Some(ObjectType::Weapon)), ImpulseCallbacks::Default);
        assert!(ImpulseCallbacks::Default.predicts_facial_animation());
        assert!(!ImpulseCallbacks::OwnerUnit.predicts_facial_animation());
    }

    /// `0x140204BC0(object, 1)`: a vehicle answers through its parent
    /// vehicle's seat query only; other objects by the local players'
    /// units; a combiner's post is never first-person.
    #[test]
    fn impulse_first_person_bit() {
        let player = FirstPersonInputs { related_to_local_player_unit: true, ..FirstPersonInputs::default() };
        assert!(impulse_first_person(false, player));
        assert!(!impulse_first_person(true, player), "the combiner branch passes 0");
        let vehicle = FirstPersonInputs { object_is_vehicle: true, related_to_local_player_unit: true, ..FirstPersonInputs::default() };
        assert!(!impulse_first_person(false, vehicle), "a vehicle does not ask the local players");
        let turret = FirstPersonInputs { object_is_vehicle: true, parent_is_vehicle: true, parent_vehicle_says_first_person: true, ..FirstPersonInputs::default() };
        assert!(impulse_first_person(false, turret));
        assert!(!impulse_first_person(false, FirstPersonInputs::default()));
    }

    #[test]
    fn empty_and_missing_combiners_are_diagnosed() {
        let mut rows = vec![combiner_row(0, "sound\\empty"), combiner_row(1, "sound\\first_none"), combiner_row(2, "sound\\missing"), combiner_row(3, "sound\\missing")];
        let mut diagnostics = Vec::new();
        resolve_sweetener_combiners(
            GameId::Halo4,
            Some(ObjectType::Weapon),
            "objects\\w",
            &mut rows,
            |path| match path {
                "sound\\empty" => Ok(CombinerEntries::new(Vec::new())),
                "sound\\first_none" => Ok(CombinerEntries::new(vec![None, s("sound\\b")])),
                _ => Err("not found".into()),
            },
            &mut diagnostics,
        );
        assert!(rows.iter().all(|r| matches!(r.sound, SweetenerSound::Combiner(_))));
        let reasons: Vec<SilenceReason> = diagnostics.iter().map(|d| d.reason).collect();
        // The missing combiner is said once.
        assert_eq!(reasons, vec![SilenceReason::NoTrigger, SilenceReason::NoTrigger, SilenceReason::MissingTag]);
    }

    #[test]
    fn other_titles_leave_rows_alone() {
        let mut rows = vec![combiner_row(0, "sound\\comb")];
        let mut diagnostics = Vec::new();
        resolve_sweetener_combiners(GameId::Halo3, Some(ObjectType::Weapon), "objects\\w", &mut rows, |_| panic!("not read"), &mut diagnostics);
        assert!(diagnostics.is_empty());
        assert_eq!(rows[0].sound, SweetenerSound::Combiner("sound\\comb".into()));
    }

    /// With `BLAM_TEST_H4EK` / `BLAM_TEST_H2AEK`: every `sound_combiner` in
    /// the kit reads through the layout by field name (`entries`, `sound`),
    /// one entry a block row.
    #[test]
    #[ignore = "needs the Halo 4 / H2AMP editing kits (BLAM_TEST_H4EK, BLAM_TEST_H2AEK)"]
    fn kit_combiners_read_by_field_name() {
        use crate::tag_files::test_kits::{definitions_root, kit_source, tags_under};
        use std::sync::Arc;
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let Some(source) = kit_source(game) else { continue };
            let tags = BackendTags::new(Arc::new(source), game, &definitions_root());
            let root = tags.tags().to_path_buf();
            let combiners = tags_under(&root, &root, "sound_combiner");
            eprintln!("{game:?}: {} sound_combiner tags", combiners.len());
            for path in &combiners {
                let tag = tags.read_tag_shared("sound_combiner", path).unwrap_or_else(|error| panic!("{path}: {error}"));
                let rows = elements_of(&tag.root(), "entries").len();
                let entries = read_sound_combiner(&tags, path).unwrap_or_else(|error| panic!("{path}: {error}"));
                assert_eq!(entries.entries.len(), rows, "{path}");
                if entries.first_ignores_node_transform {
                    eprintln!("{path}: entry 0's sound ignores the node transform");
                }
                assert!(rows <= 32, "{path}: {rows} entries (k_maximum_sound_combiner_defintion_entry_count is 32)");
            }
        }
    }
}
