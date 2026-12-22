//! Identities for the sound engine (unified sound engine spec §3.1).
//!
//! Every key carries a generation: a slot reused after its owner went away
//! is a different key, so a late completion for the old owner can never
//! touch the new one. Nothing here is compared by raw pointer, row number,
//! path or medium ID alone.

use std::fmt;

/// A playback instance: a scenario preview or a standalone object preview.
/// Session-local slot plus generation. Two panes of one playback instance
/// share a world; a standalone object and its scenario placement are two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct WorldId {
    pub slot: u32,
    pub generation: u32,
}

impl fmt::Display for WorldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "w{}.{}", self.slot, self.generation)
    }
}

/// Something that makes sound: a placed object, a child attached to one, an
/// effect instance, a contact pair, the listener's environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct OwnerId {
    pub world: WorldId,
    pub slot: u32,
    pub generation: u32,
}

impl fmt::Display for OwnerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/o{}.{}", self.world, self.slot, self.generation)
    }
}

/// What kind of producer a role belongs to (spec §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProducerKind {
    /// A `sound_scenery` placement's or any object's `lsnd` attachment.
    Attachment,
    /// The level's background sound for the listener's cluster.
    Background,
    /// The background sound's inside layer, or a transition cue.
    Environment,
    /// An animation cue.
    Animation,
    /// An effect's sound part or looping sound slot.
    Effect,
    /// A device's position or power transition.
    Device,
    /// A unit's or vehicle's function-driven sound.
    Unit,
    /// A footstep, impact or roll.
    Contact,
    /// Dialogue, AI, scripts, cinematics.
    Dialogue,
    /// Music or a response system.
    Music,
    /// An explicit audition the user asked for.
    Audition,
}

impl ProducerKind {
    pub fn label(self) -> &'static str {
        match self {
            ProducerKind::Attachment => "attachment",
            ProducerKind::Background => "background",
            ProducerKind::Environment => "environment",
            ProducerKind::Animation => "animation",
            ProducerKind::Effect => "effect",
            ProducerKind::Device => "device",
            ProducerKind::Unit => "unit",
            ProducerKind::Contact => "contact",
            ProducerKind::Dialogue => "dialogue",
            ProducerKind::Music => "music",
            ProducerKind::Audition => "audition",
        }
    }
}

/// One authored source of sound on an owner: an attachment slot and its
/// loop track, an effect event and part. `ordinal` is the authored row
/// (gaps in source arrays kept); `part` the track, component or part inside
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RoleId {
    pub owner: OwnerId,
    pub producer: ProducerKind,
    pub ordinal: u32,
    pub part: u32,
}

impl fmt::Display for RoleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}#{}.{}", self.owner, self.producer.label(), self.ordinal, self.part)
    }
}

/// One occurrence of a discrete event: an animation cue on one lap, an
/// effect event's one firing. Repeated rows at one frame stay distinct, and
/// so do the same row's crossings on two laps of a looping clip or two
/// cycles of a looping effect (animation-sync.md "Terminal and loop
/// behavior": the scheduler compares `(sample, generation, row)` targets; a
/// loop finishes its outgoing interval and begins a new generation at the
/// loop frame).
///
/// The [`RoleId`] stays the authored source (the owner's clip row, the
/// effect part); the occurrence adds which run of it this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OccurrenceId {
    pub role: RoleId,
    /// The clip or effect generation: an animation clip's, bumped when the
    /// owner's clip is replaced or the timeline seeks (host-owners.md #9: a
    /// delayed occurrence of the previous generation is rejected); an
    /// effect's run (`instance`).
    pub generation: u32,
    /// The lap or traversal within the generation: a looping clip's pass,
    /// a looping effect's cycle (0 the first).
    pub lap: u32,
    /// The row: an animation cue's ordinal, an effect's event.
    pub ordinal: u32,
}

impl OccurrenceId {
    /// The same row on the next lap of the same generation.
    pub fn next_lap(self) -> Self {
        OccurrenceId { lap: self.lap.wrapping_add(1), ..self }
    }
}

impl fmt::Display for OccurrenceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@g{}.l{}.r{}", self.role, self.generation, self.lap, self.ordinal)
    }
}

/// A logical request: one start the world made. World-unique and never
/// reused within a world generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct RequestId {
    pub world: WorldId,
    pub serial: u64,
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/r{}", self.world, self.serial)
    }
}

/// A generation of a request's choice queue (spec §2.3): bumped whenever
/// the world supersedes what it queued (a stop, an alternate switch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct QueueGeneration(pub u32);

impl QueueGeneration {
    pub fn next(self) -> Self {
        QueueGeneration(self.0.wrapping_add(1))
    }
}

/// A decodable recording, as the plan registered it with the session. The
/// value is a hash of where the recording is (kit, tag, language, edition,
/// place in the tag) and of what it holds (see
/// [`crate::sound::sound_media::MediaRef::id_of`]). No version of the tag is
/// in it: read again after a save, an undo or an edited gain, a recording
/// has the id it had, so a loop that plays it goes on; only other samples,
/// or another bank recording, are another id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct MediaId(pub u64);

impl fmt::Display for MediaId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "m{:016x}", self.0)
    }
}

/// Allocates owner slots with generations, reusing freed slots.
#[derive(Debug, Clone, Default)]
pub struct OwnerSlots {
    generations: Vec<u32>,
    free: Vec<u32>,
    live: Vec<bool>,
}

impl OwnerSlots {
    pub fn allocate(&mut self, world: WorldId) -> OwnerId {
        if let Some(slot) = self.free.pop() {
            let i = slot as usize;
            if let Some(generation) = self.generations.get_mut(i) {
                *generation = generation.wrapping_add(1);
            }
            if let Some(live) = self.live.get_mut(i) {
                *live = true;
            }
            return OwnerId { world, slot, generation: self.generations.get(i).copied().unwrap_or(0) };
        }
        let slot = self.generations.len() as u32;
        self.generations.push(0);
        self.live.push(true);
        OwnerId { world, slot, generation: 0 }
    }

    pub fn free(&mut self, owner: OwnerId) {
        let i = owner.slot as usize;
        if self.live.get(i).copied().unwrap_or(false) && self.generations.get(i).copied() == Some(owner.generation) {
            self.live[i] = false;
            self.free.push(owner.slot);
        }
    }

    pub fn is_live(&self, owner: OwnerId) -> bool {
        let i = owner.slot as usize;
        self.live.get(i).copied().unwrap_or(false) && self.generations.get(i).copied() == Some(owner.generation)
    }
}

/// A stable 64-bit FNV-1a hash, for ids that must agree across runs and
/// machines (never `std`'s randomized hasher).
#[derive(Debug, Clone, Copy)]
pub struct StableHasher(u64);

impl Default for StableHasher {
    fn default() -> Self {
        StableHasher(0xcbf2_9ce4_8422_2325)
    }
}

impl StableHasher {
    pub fn write(&mut self, bytes: &[u8]) -> &mut Self {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self
    }

    pub fn str(&mut self, s: &str) -> &mut Self {
        self.write(s.as_bytes()).write(&[0xff])
    }

    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.write(&v.to_le_bytes())
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laps_and_generations_keep_occurrences_apart() {
        let world = WorldId { slot: 0, generation: 0 };
        let owner = OwnerId { world, slot: 1, generation: 0 };
        let role = RoleId { owner, producer: ProducerKind::Animation, ordinal: 3, part: 0 };
        let first = OccurrenceId { role, generation: 0, lap: 0, ordinal: 0 };
        let second = first.next_lap();
        assert_ne!(first, second);
        assert_eq!(second.lap, 1);
        assert_eq!((second.role, second.generation, second.ordinal), (role, 0, 0));
        let replaced = OccurrenceId { generation: 1, ..first };
        assert_ne!(first, replaced);
        assert!(first < second && second < replaced, "ordered by generation, then lap");
        assert_eq!(second.to_string(), format!("{role}@g0.l1.r0"));
    }

    #[test]
    fn a_reused_slot_is_a_new_owner() {
        let world = WorldId { slot: 0, generation: 0 };
        let mut slots = OwnerSlots::default();
        let a = slots.allocate(world);
        slots.free(a);
        let b = slots.allocate(world);
        assert_eq!(a.slot, b.slot);
        assert_ne!(a, b);
        assert!(!slots.is_live(a));
        assert!(slots.is_live(b));
        // Freeing the stale id does nothing to the live one.
        slots.free(a);
        assert!(slots.is_live(b));
    }
}
