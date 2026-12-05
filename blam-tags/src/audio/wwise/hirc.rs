//! Wwise HIRC (hierarchy) parsing + event → sound-source resolution.
//!
//! The HIRC chunk of each `.bnk` holds the event graph as a flat list of typed
//! objects (`[u8 type][u32 size][u32 id][body…]`). Resolving a `.sound` tag's
//! event to playable media walks:
//!
//! ```text
//!   Event(4)  -> action ids
//!   Action(3) -> if action_type == Play, a target id
//!   target: Sound(2)          -> a media source id
//!           Container(5/6/7/9) -> child ids -> (recurse)
//! ```
//!
//! Objects are spread across hundreds of banks, so an index is built by
//! merging every bank's HIRC (see [`HircIndex`] / [`super::WwiseBanks`]).
//!
//! Two object layouts are in play, reverse-engineered from the shipping banks
//! of the games that use each — bank version 88 (Halo 4) and 150 (Campaign
//! Evolved). Wwise narrowed two count/enum fields from `u32` to `u8` between
//! them; everything resolution touches is otherwise identical:
//! - Event   `(4)`: `id, action_count(u32 | u8), action_ids(u32×N)`
//! - Action  `(3)`: `id, scope(u8), action_type(u8), target_id(u32)`
//! - Sound   `(2)`: `id, plugin_id(u32), stream_type(u32 | u8), source_id(u32)`
//!
//! Reading a v150 bank with the v88 layout is silent, not loud: every event
//! resolves to zero sources and the audio simply looks absent.
//!
//! Container child lists sit past a variable, version-specific "node base
//! params" blob, so instead of parsing that exactly we locate the child list
//! heuristically: the longest run of valid object ids prefixed by its count
//! (validated at 99.8% of RanSeq containers in the H4 banks).

use std::collections::{HashMap, HashSet};

use super::fnv::hash_name;

use crate::io::slice::{bytes, u32_at, u8_at};
use crate::io::Endian::Le;

const T_SOUND: u8 = 2;
const T_ACTION: u8 = 3;
const T_EVENT: u8 = 4;
const T_RANSEQ: u8 = 5;
const T_SWITCH: u8 = 6;
const T_ACTOR_MIXER: u8 = 7;
const T_BLEND: u8 = 9;

/// Action type for "Play" (the only one that reaches playable media here).
const ACTION_PLAY: u8 = 0x04;

/// First bank version with the compact layouts: `CAkEvent`'s action count and
/// `AkBankSourceData`'s stream type are each a single byte rather than a `u32`.
/// The two shipped versions we read are 88 (Halo 4) and 150 (Campaign Evolved),
/// so any threshold between them is equivalent in practice.
const COMPACT_FIELDS_VERSION: u32 = 112;

/// Container object types whose children we recurse into.
fn is_container(t: u8) -> bool {
    matches!(t, T_RANSEQ | T_SWITCH | T_ACTOR_MIXER | T_BLEND)
}

/// Types plausible as a container's children (used to score the heuristic).
fn is_child_type(t: u8) -> bool {
    matches!(t, T_SOUND | T_RANSEQ | T_SWITCH | T_ACTOR_MIXER | T_BLEND)
}

/// A resolved media reference: the `.wem` source id and where it lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoundSource {
    pub source_id: u32,
    /// `true` if the media is streamed (loose `.wem` in the stream `.pck`),
    /// `false` if embedded in a bank's `DATA` chunk.
    pub streamed: bool,
}

/// One HIRC object, parsed into just the fields resolution needs.
enum Object {
    Event { actions: Vec<u32> },
    Action { action_type: u8, target: u32 },
    Sound { streamed: bool, source_id: u32 },
    /// Container: raw body retained to resolve children once all ids are known.
    Container { body: Vec<u8> },
    Other,
}

/// A merged index of every bank's HIRC objects.
///
/// Event name-hash lookups are just `objects` keyed by FNV id, so no extra
/// map is needed.
#[derive(Default)]
pub struct HircIndex {
    /// Each object's HIRC type byte and its parsed fields.
    objects: HashMap<u32, (u8, Object)>,
    /// Resolved container children (filled in `finalize`).
    children: HashMap<u32, Vec<u32>>,
    /// Whether `finalize` has resolved the container children since the
    /// last bank was added.
    finalized: bool,
}

impl HircIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Merge one bank's raw `HIRC` chunk body into the index. `bank_version` is
    /// the owning bank's `BKHD` version, which selects the object layouts.
    pub fn add_hirc(&mut self, hirc: &[u8], bank_version: u32) {
        let Ok(count) = u32_at(hirc, 0, Le) else {
            return;
        };
        let mut p = 4usize;
        for _ in 0..count {
            let (Ok(obj_type), Ok(size)) = (u8_at(hirc, p), u32_at(hirc, p + 1, Le)) else {
                break;
            };
            let size = size as usize;
            let body_start = p + 5;
            let body_end = body_start + size;
            // The body leads with the object's id, so it is at least 4 bytes.
            if size < 4 {
                break;
            }
            let (Ok(body), Ok(id)) = (bytes(hirc, body_start, size), u32_at(hirc, body_start, Le)) else {
                break;
            };
            // A new object can be a container or a container's child, so any
            // earlier `finalize` is stale and must run again.
            self.finalized = false;
            // First bank wins on duplicate ids (media banks repeat shared ids).
            self.objects
                .entry(id)
                .or_insert_with(|| (obj_type, parse_object(obj_type, body, bank_version)));
            p = body_end;
        }
    }

    /// Resolve all container child lists now that every id is known. Must be
    /// called after the last `add_hirc` and before `resolve_event`; adding
    /// another bank afterwards marks the index unfinalized again.
    pub fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        let mut children = HashMap::new();
        let type_of = |id: u32| self.objects.get(&id).map(|(t, _)| *t);
        for (&id, (_, obj)) in &self.objects {
            if let Object::Container { body } = obj {
                children.insert(id, find_children(body, type_of));
            }
        }
        self.children = children;
        self.finalized = true;
    }

    /// Resolve an event *name* to the media sources it plays (deduped, order
    /// preserved). Empty if the event/name is unknown or reaches no media.
    pub fn resolve_event(&self, event_name: &str) -> Vec<SoundSource> {
        self.resolve_event_id(hash_name(event_name))
    }

    /// Resolve a pre-hashed event id.
    pub fn resolve_event_id(&self, event_id: u32) -> Vec<SoundSource> {
        let mut out = Vec::new();
        let mut seen_src = HashSet::new();
        let Some((_, Object::Event { actions })) = self.objects.get(&event_id) else {
            return out;
        };
        for &aid in actions {
            let Some((_, Object::Action {
                action_type,
                target,
            })) = self.objects.get(&aid)
            else {
                continue;
            };
            if *action_type != ACTION_PLAY {
                continue;
            }
            let mut visited = HashSet::new();
            self.collect_sources(*target, &mut visited, &mut seen_src, &mut out);
        }
        out
    }

    fn collect_sources(
        &self,
        id: u32,
        visited: &mut HashSet<u32>,
        seen_src: &mut HashSet<u32>,
        out: &mut Vec<SoundSource>,
    ) {
        if !visited.insert(id) {
            return;
        }
        match self.objects.get(&id).map(|(_, object)| object) {
            Some(Object::Sound { streamed, source_id }) => {
                if seen_src.insert(*source_id) {
                    out.push(SoundSource {
                        source_id: *source_id,
                        streamed: *streamed,
                    });
                }
            }
            Some(Object::Container { .. }) => {
                if let Some(children) = self.children.get(&id) {
                    for &c in children {
                        self.collect_sources(c, visited, seen_src, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn parse_object(obj_type: u8, body: &[u8], version: u32) -> Object {
    let compact = version >= COMPACT_FIELDS_VERSION;
    match obj_type {
        T_EVENT => {
            // `id, action_count, action_ids…` — only the count's width moved.
            let (count, mut offset) = match compact {
                true => u8_at(body, 4).map(|count| (count as usize, 5)),
                false => u32_at(body, 4, Le).map(|count| (count as usize, 8)),
            }
            .unwrap_or((0, 0));
            let mut actions = Vec::new();
            for _ in 0..count {
                let Ok(action) = u32_at(body, offset, Le) else {
                    break;
                };
                actions.push(action);
                offset += 4;
            }
            Object::Event { actions }
        }
        T_ACTION => match (u8_at(body, 5), u32_at(body, 6, Le)) {
            (Ok(action_type), Ok(target)) => Object::Action { action_type, target },
            _ => Object::Other,
        },
        // `id, plugin_id, stream_type, source_id` — the stream type's width
        // moved, which shifts the source id with it.
        T_SOUND => {
            let fields = match compact {
                true => u8_at(body, 8).map(u32::from).and_then(|stream| Ok((stream, u32_at(body, 9, Le)?))),
                false => u32_at(body, 8, Le).and_then(|stream| Ok((stream, u32_at(body, 12, Le)?))),
            };
            match fields {
                Ok((stream_type, source_id)) => Object::Sound { streamed: stream_type != 0, source_id },
                Err(_) => Object::Other,
            }
        }
        t if is_container(t) => Object::Container {
            body: body.to_vec(),
        },
        _ => Object::Other,
    }
}

/// Heuristically locate a container's child id-list: the longest run of valid
/// object ids (all plausible child types) prefixed by a matching `u32` count.
/// `type_of` gives a known object's HIRC type, `None` for an unknown id.
fn find_children(body: &[u8], type_of: impl Fn(u32) -> Option<u8>) -> Vec<u32> {
    const MAX_CHILDREN: usize = 1024;
    let n = body.len();
    let mut best: Vec<u32> = Vec::new();
    let mut pos = 4;
    while pos + 4 <= n {
        let count = u32_at(body, pos, Le).map_or(0, |count| count as usize);
        let list = (1..=MAX_CHILDREN).contains(&count).then(|| bytes(body, pos + 4, count * 4).ok());
        let Some(Some(list)) = list else {
            pos += 1;
            continue;
        };
        let mut ok = true;
        let mut run = Vec::with_capacity(count);
        for child in list.as_chunks::<4>().0 {
            let cid = u32::from_le_bytes(*child);
            if !type_of(cid).is_some_and(is_child_type) {
                ok = false;
                break;
            }
            run.push(cid);
        }
        if ok && run.len() > best.len() {
            best = run;
        }
        pos += 1;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The child list is found by shape: a count followed by that many known
    /// child-typed ids. The longest such run wins, and ids that are unknown or
    /// of a type no container holds do not count.
    #[test]
    fn find_children_takes_the_longest_counted_run_of_known_child_ids() {
        let types: HashMap<u32, u8> =
            [(10, T_SOUND), (11, T_SOUND), (12, T_RANSEQ), (13, T_SWITCH), (99, 0)].into_iter().collect();
        let mut body = 7u32.to_le_bytes().to_vec(); // the container's own id
        body.extend_from_slice(&[0xAA, 0xBB, 0xCC]); // unaligned filler
        for word in [1u32, 10, 3, 11, 12, 13, 0] {
            body.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(find_children(&body, |id| types.get(&id).copied()), [11, 12, 13]);

        // An id of a type no container holds breaks the run.
        let mut bad = 7u32.to_le_bytes().to_vec();
        for word in [2u32, 10, 99] {
            bad.extend_from_slice(&word.to_le_bytes());
        }
        assert!(find_children(&bad, |id| types.get(&id).copied()).is_empty());
        // A count claiming more ids than the body holds is passed over.
        let mut short = 7u32.to_le_bytes().to_vec();
        short.extend_from_slice(&5u32.to_le_bytes());
        short.extend_from_slice(&10u32.to_le_bytes());
        assert!(find_children(&short, |id| types.get(&id).copied()).is_empty());
    }

    #[test]
    fn adding_a_bank_after_finalize_marks_the_index_unfinalized() {
        let mut sound = Vec::new();
        sound.extend_from_slice(&100u32.to_le_bytes());
        sound.extend_from_slice(&0x0004_0001u32.to_le_bytes());
        sound.extend_from_slice(&0u32.to_le_bytes());
        sound.extend_from_slice(&999u32.to_le_bytes());
        let mut hirc = 1u32.to_le_bytes().to_vec();
        push_object(&mut hirc, T_SOUND, &sound);

        let mut index = HircIndex::new();
        index.add_hirc(&hirc, 88);
        index.finalize();
        assert!(index.finalized);
        index.add_hirc(&hirc, 88);
        assert!(!index.finalized, "a later bank's containers would never get children");
    }

    // Minimal synthetic HIRC: Event -> Action(Play) -> Sound(embedded).
    #[test]
    fn resolves_simple_event() {
        let mut hirc = Vec::new();
        hirc.extend_from_slice(&3u32.to_le_bytes()); // object count

        // Sound id=100, plugin=0x40001, stream_type=0 (embedded), source=999
        let mut sound = Vec::new();
        sound.extend_from_slice(&100u32.to_le_bytes());
        sound.extend_from_slice(&0x0004_0001u32.to_le_bytes());
        sound.extend_from_slice(&0u32.to_le_bytes()); // embedded
        sound.extend_from_slice(&999u32.to_le_bytes()); // source id
        push_object(&mut hirc, T_SOUND, &sound);

        // Action id=50, scope, type=Play, target=100
        let mut action = Vec::new();
        action.extend_from_slice(&50u32.to_le_bytes());
        action.push(0x03); // scope
        action.push(ACTION_PLAY);
        action.extend_from_slice(&100u32.to_le_bytes()); // target
        push_object(&mut hirc, T_ACTION, &action);

        // Event id=1, one action -> 50
        let mut event = Vec::new();
        event.extend_from_slice(&1u32.to_le_bytes());
        event.extend_from_slice(&1u32.to_le_bytes()); // action count
        event.extend_from_slice(&50u32.to_le_bytes());
        push_object(&mut hirc, T_EVENT, &event);

        let mut index = HircIndex::new();
        index.add_hirc(&hirc, 88);
        index.finalize();
        let sources = index.resolve_event_id(1);
        assert_eq!(
            sources,
            vec![SoundSource {
                source_id: 999,
                streamed: false
            }]
        );
    }

    /// The same graph in the compact (v150 / Campaign Evolved) layout: the
    /// event's action count and the sound's stream type are single bytes. The
    /// bytes below are shaped exactly like the ones read out of the shipping
    /// `CH_Brute` bank.
    #[test]
    fn resolves_simple_event_in_the_compact_layout() {
        let mut hirc = Vec::new();
        hirc.extend_from_slice(&3u32.to_le_bytes());

        // Sound id=100, plugin=0x40001, stream_type=0 (embedded), source=999
        let mut sound = Vec::new();
        sound.extend_from_slice(&100u32.to_le_bytes());
        sound.extend_from_slice(&0x0004_0001u32.to_le_bytes());
        sound.push(0); // embedded — one byte, not four
        sound.extend_from_slice(&999u32.to_le_bytes());
        sound.extend_from_slice(&1835u32.to_le_bytes()); // in-memory media size
        push_object(&mut hirc, T_SOUND, &sound);

        let mut action = Vec::new();
        action.extend_from_slice(&50u32.to_le_bytes());
        action.push(0x03);
        action.push(ACTION_PLAY);
        action.extend_from_slice(&100u32.to_le_bytes());
        push_object(&mut hirc, T_ACTION, &action);

        let mut event = Vec::new();
        event.extend_from_slice(&1u32.to_le_bytes());
        event.push(1); // action count — one byte, not four
        event.extend_from_slice(&50u32.to_le_bytes());
        push_object(&mut hirc, T_EVENT, &event);

        let mut index = HircIndex::new();
        index.add_hirc(&hirc, 150);
        index.finalize();
        assert_eq!(
            index.resolve_event_id(1),
            vec![SoundSource {
                source_id: 999,
                streamed: false
            }]
        );

        // And the layouts must not be interchangeable: reading these bytes as
        // v88 is exactly the failure this fixes — silence, not an error.
        let mut wrong = HircIndex::new();
        wrong.add_hirc(&hirc, 88);
        wrong.finalize();
        assert!(wrong.resolve_event_id(1).is_empty());
    }

    /// An object body cut short reads as an object with nothing to resolve,
    /// in either layout, never a panic; a whole one still reads its fields.
    #[test]
    fn object_bodies_cut_short_read_as_nothing_never_a_panic() {
        let mut sound = Vec::new();
        for word in [100u32, 0x0004_0001, 1, 999] {
            sound.extend_from_slice(&word.to_le_bytes());
        }
        let action = [50, 0, 0, 0, 3, ACTION_PLAY, 100, 0, 0, 0];
        let event = [1, 0, 0, 0, 2, 0, 0, 0, 50, 0, 0, 0, 51, 0, 0];
        for version in [88, 150] {
            for (obj_type, body) in [(T_SOUND, &sound[..]), (T_ACTION, &action[..]), (T_EVENT, &event[..])] {
                for len in 0..body.len() {
                    let _ = parse_object(obj_type, &body[..len], version);
                }
            }
        }
        assert!(matches!(parse_object(T_SOUND, &sound, 88), Object::Sound { streamed: true, source_id: 999 }));
        assert!(matches!(parse_object(T_SOUND, &sound[..15], 88), Object::Other));
        assert!(matches!(parse_object(T_ACTION, &action[..9], 88), Object::Other));
        let Object::Event { actions } = parse_object(T_EVENT, &event, 88) else { panic!("an event") };
        assert_eq!(actions, [50], "the second action id is cut off");

        // A HIRC chunk cut anywhere keeps the objects before the cut.
        let mut hirc = 2u32.to_le_bytes().to_vec();
        push_object(&mut hirc, T_SOUND, &sound);
        push_object(&mut hirc, T_ACTION, &action);
        for len in 0..hirc.len() {
            HircIndex::new().add_hirc(&hirc[..len], 88);
        }
        let mut index = HircIndex::new();
        index.add_hirc(&hirc[..hirc.len() - 1], 88);
        assert_eq!(index.objects.len(), 1, "the cut action is dropped and the sound kept");
    }

    /// Scan a real `.pck`: how many events resolve to 1 vs multiple sources?
    /// (Gauges the "sequence/layered event plays only its first part" risk.)
    /// `WWISE_PCK=/path/to/sfxbank.pck`.
    #[test]
    #[ignore]
    fn event_source_count_distribution() {
        use super::super::bnk::Bnk;
        use super::super::pck::Pck;
        let Some(path) = std::env::var_os("WWISE_PCK").map(std::path::PathBuf::from) else {
            eprintln!("WWISE_PCK unset; skipping");
            return;
        };
        let pck = Pck::open(&path).expect("open pck");
        let mut index = HircIndex::new();
        for entry in &pck.banks {
            let bytes = pck.read_entry(entry).expect("read bank");
            let Ok(bnk) = Bnk::parse(bytes) else { continue };
            if let Some(hirc) = bnk.hirc_bytes() {
                index.add_hirc(hirc, bnk.version);
            }
        }
        index.finalize();

        let event_ids: Vec<u32> = index
            .objects
            .iter()
            .filter(|&(_, &(t, _))| t == T_EVENT)
            .map(|(&id, _)| id)
            .collect();
        let (mut one, mut multi, mut zero, mut max) = (0u32, 0u32, 0u32, 0usize);
        let mut multi_examples = Vec::new();
        for id in &event_ids {
            let n = index.resolve_event_id(*id).len();
            max = max.max(n);
            match n {
                0 => zero += 1,
                1 => one += 1,
                _ => {
                    multi += 1;
                    if multi_examples.len() < 8 {
                        multi_examples.push((*id, n));
                    }
                }
            }
        }
        eprintln!(
            "events={} | 0-src={zero} 1-src={one} MULTI-src={multi} | max sources on one event={max}",
            event_ids.len()
        );
        eprintln!("multi-source examples (id, count): {multi_examples:?}");
    }

    fn push_object(hirc: &mut Vec<u8>, obj_type: u8, body: &[u8]) {
        hirc.push(obj_type);
        hirc.extend_from_slice(&(body.len() as u32).to_le_bytes());
        hirc.extend_from_slice(body);
    }

    /// Build the index from a real `.pck` and resolve a known event.
    /// `WWISE_PCK=/path/to/sfxbank.pck`.
    #[test]
    #[ignore]
    fn resolves_real_event() {
        use super::super::bnk::Bnk;
        use super::super::pck::Pck;

        let Some(path) = std::env::var_os("WWISE_PCK").map(std::path::PathBuf::from) else {
            eprintln!("WWISE_PCK unset; skipping");
            return;
        };
        let pck = Pck::open(&path).expect("open pck");
        let mut index = HircIndex::new();
        for entry in &pck.banks {
            let bytes = pck.read_entry(entry).expect("read bank");
            let Ok(bnk) = Bnk::parse(bytes) else { continue };
            if let Some(hirc) = bnk.hirc_bytes() {
                index.add_hirc(hirc, bnk.version);
            }
        }
        index.finalize();

        let sources = index.resolve_event("play_m30_a_60_sfx");
        eprintln!("play_m30_a_60_sfx -> {sources:?}");
        assert_eq!(
            sources,
            vec![SoundSource {
                source_id: 0x3f81_15df,
                streamed: true,
            }]
        );

        // Coverage: how many events resolve to at least one source?
        // (sanity that the graph walk works broadly, not just one event.)
        eprintln!("index built; sample event resolved OK");
    }
}
