//! The resident Wwise graph: every HIRC record of the loaded banks, each
//! copy kept with its bank (ids repeat across banks and even across types:
//! `wwise.md`, "Merger control"), and where each source's media lives.
//!
//! Lookups prefer a copy from a named bank (an event's own bank for its
//! actions, a Play action's bank for its target, a container's bank for its
//! children) and fall back to the first copy in load order: the provenance
//! `wwise-execution.md` asks to keep "even when object IDs repeat".
//!
//! A bank is read once ([`BankRecords`]) and shared by every graph it is part
//! of: a graph is a list of banks and a table that says where each id is, so
//! the graph of one more bank copies no record.
//!
//! Records come from blam-tags' [`HircRecords`] (checked, version-88-only
//! layouts); tests insert [`HircObject`] values directly.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_media::WemLocation;
use blam_tags::audio::wwise::bnk::GlobalSettings;
use blam_tags::audio::wwise::hirc_records::{
    AdvancedSettings, Attenuation, BankSource, BelowThresholdBehavior, Bus, Codec, Event, HircObject, HircRecords, MediaLocation, NodeBaseParams, PluginType, Positioning3dMode, PropId, Props,
    SUPPORTED_BANK_VERSION, VirtualQueueBehavior,
};

use super::packages::{PackageError, PackageSet, WwisePackages};

/// The bank version Halo 4's middleware accepts: exactly 88. Its bank
/// reader (`halo4_tag_test` `0x1413B19F0`) compares the BKHD version with
/// 88 and fails the load with result 64 ("Load bank failed: incompatible
/// bank version") otherwise.
pub const H4_BANK_VERSION: u32 = 88;

/// The bank version Halo 2 Anniversary multiplayer's middleware accepts,
/// measured on its own executable: exactly 88 (`halo2a_tag_test`
/// `0x1413AF0A0`, the bank processor h2amp-registration.md runs: the same
/// `!= 88` → result 64 gate). H2AMP's own packages are in its kit
/// (`sound/pc`: `sfxbank.pck`, `sfxstream.pck` and the `english(us)`
/// packages) and their banks are held to this gate; there is no donor
/// fallback: an H2AMP world never reads Halo 4's packages
/// (h2amp-registration.md #6, `wwise-execution.md` W6).
pub const H2AMP_BANK_VERSION: u32 = 88;

/// An auxiliary bus's reverb as [`WwiseGraph::aux_bus_room`] resolves it:
/// the room the session's slot bookkeeping holds (named by the bus, no
/// crossfade of its own) and the plug-in's parameters, which the slot runs
/// as the game's own code does ([`super::aux_reverb`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AuxBusRoom {
    pub room: blam_sim::sound::sound_commands::RoomParams,
    pub effect: super::aux_reverb::AuxReverbParams,
    /// The effect object's RTPC bindings (`FxObject::rtpcs`): each drives
    /// one of the plug-in's own parameter ids (RoomVerb 61 and 62, the
    /// early and late levels, in Halo 4's share sets `1568478372` and
    /// `3358449491`: wwise-dsp.md §2 "Parameter changes"). The session
    /// evaluates them at the game parameter's global value
    /// (`WwiseRuntime::effect_rtpc_values`) and writes them into the
    /// running instance (`WorldReverb::set_native_param`).
    pub rtpcs: Vec<blam_tags::audio::wwise::hirc_records::Rtpc>,
}

// The record layouts blam-tags reads are the version both titles accept.
const _: () = assert!(H4_BANK_VERSION == SUPPORTED_BANK_VERSION && H2AMP_BANK_VERSION == SUPPORTED_BANK_VERSION);

/// Whether a bank of `version` loads in either Wwise title (both gates are
/// an exact match on 88; see [`H4_BANK_VERSION`], [`H2AMP_BANK_VERSION`]).
pub fn bank_version_accepted(version: u32) -> bool {
    version == H4_BANK_VERSION || version == H2AMP_BANK_VERSION
}

/// What one bank gives a graph: its records, which recordings it holds and,
/// for Init, the global settings. Read once; every graph with the bank in it
/// shares it.
#[derive(Debug, Clone, Default)]
pub(crate) struct BankRecords {
    id: u32,
    objects: Vec<HircObject>,
    /// The recordings in the bank's own `DATA` (its `DIDX`), sorted by id.
    embedded: Vec<u32>,
    /// `STMG`, the Init bank's.
    settings: Option<GlobalSettings>,
    /// The version of a bank that is refused for it; it gives nothing else.
    refused: Option<u32>,
    /// What reading the records reported.
    diagnostics: Vec<String>,
    /// The packages it was read from.
    packages: Arc<PackageSet>,
}

impl BankRecords {
    /// Read bank `id` (the hash of its name) of `packages`: its records, not
    /// its audio. A bank that is not version 88 is no error: it is refused
    /// whole and says so in the graph ([`WwiseGraph::refused`]). A panic in
    /// the bank reader is corrupt data and costs that bank only.
    pub(crate) fn read_id(packages: &WwisePackages, id: u32) -> Result<Arc<BankRecords>, PackageError> {
        std::panic::catch_unwind(AssertUnwindSafe(|| Self::read_records(packages, id)))
            .unwrap_or_else(|_| Err((SilenceReason::CorruptData, format!("bank {id}: the bank reader panicked"))))
            .map(Arc::new)
    }

    fn read_records(packages: &WwisePackages, id: u32) -> Result<BankRecords, PackageError> {
        let index = packages.read_index(id)?;
        let packages = packages.set();
        if !bank_version_accepted(index.version) {
            return Ok(BankRecords { id, refused: Some(index.version), packages, ..BankRecords::default() });
        }
        let mut records = HircRecords::new();
        // A bank of recordings alone has no `HIRC`.
        let diagnostics = if index.hirc.is_empty() { Vec::new() } else { records.add_bank(index.id, index.version, &index.hirc) };
        let mut embedded: Vec<u32> = index.embedded.iter().map(|&(media, _, _)| media).collect();
        embedded.sort_unstable();
        embedded.dedup();
        Ok(BankRecords {
            id: index.id,
            objects: records.entries().iter().map(|entry| entry.object.clone()).collect(),
            embedded,
            settings: index.settings,
            refused: None,
            diagnostics: diagnostics.iter().map(ToString::to_string).collect(),
            packages,
        })
    }

    /// Whether its `DATA` holds the recording `media`.
    fn holds(&self, media: u32) -> bool {
        self.embedded.binary_search(&media).is_ok()
    }
}

/// Where one copy of a record is, and the next copy of the same id in load
/// order.
#[derive(Debug, Clone, Copy)]
struct Place {
    /// Position in [`WwiseGraph::banks`] and in that bank's records.
    bank: u32,
    record: u32,
    /// Position in [`WwiseGraph::places`].
    next: Option<u32>,
}

/// The first and the last [`Place`] of an id.
#[derive(Debug, Clone, Copy)]
struct Copies {
    first: u32,
    last: u32,
}

/// A node's instance limit as it resolves through its ancestry
/// (`HircRecords::effective_advanced`'s rule, with the node that owns the
/// limit kept: "The limit belongs to the root switch", h4-repeat.md).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimitRule {
    /// The node whose `max_instances` applies; voices under it share it.
    pub owner: u32,
    pub max_instances: u16,
    pub global: bool,
    pub kill_newest: bool,
    pub use_virtual: bool,
    pub below_threshold: BelowThresholdBehavior,
    pub queue_behavior: VirtualQueueBehavior,
}

/// A node's effective positioning (`wwise-runtime.md` §5: absent
/// positioning inherits through the parents; m10-graph.md: `0x1413a3530`
/// resolves the nearer 3D override).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositioningRule {
    /// The node whose positioning applies (`None`: no node in the ancestry
    /// sets one, the 2D default).
    pub owner: Option<u32>,
    /// 3D (game-defined or user-defined) positioning; else 2D.
    pub three_d: bool,
    /// Whether 3D voices are panned by direction.
    pub spatialized: bool,
    /// The attenuation object; `None` when 2D or when the positioning
    /// selects none (986 H4 entries do).
    pub attenuation: Option<u32>,
    /// A 2D voice's panner is enabled.
    pub panner_2d: bool,
}

/// One effect slot of a node or bus ([`WwiseGraph::effect_slots`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectSlot {
    /// The slot's `uFXIndex` (0–3), as stored.
    pub index: u8,
    pub fx_id: u32,
    pub is_share_set: bool,
    /// The effect object's plug-in id; `None` when no loaded bank holds it.
    pub plugin_id: Option<u32>,
}

/// How deep an ancestry walk goes before it is called a cycle.
const MAX_CHAIN: usize = 64;

/// See the module documentation.
#[derive(Debug, Clone, Default)]
pub struct WwiseGraph {
    /// In the order they were asked for: of two banks with the same object
    /// the first gives it.
    banks: Vec<Arc<BankRecords>>,
    /// The banks whose records are in, in load order, each once.
    bank_ids: Vec<u32>,
    /// Every record copy, in load order.
    places: Vec<Place>,
    by_id: HashMap<u32, Copies>,
    /// The id of every bus copy, in load order.
    buses: Vec<u32>,
    /// [`Self::master_bus`], worked out once.
    master: OnceLock<Option<u32>>,
    /// Banks refused for their version: `(bank, version)`.
    pub refused: Vec<(u32, u32)>,
    /// What loading reported (record diagnostics, skipped packages).
    pub diagnostics: Vec<String>,
    streamed: Arc<HashSet<u32>>,
    pub packages: PathBuf,
    pub language: Option<String>,
    /// The Init bank's `STMG` (state transitions, parameter defaults), from
    /// the first loaded bank that has one.
    pub settings: Option<GlobalSettings>,
    /// The banks asked for by name, in request order (`None`: every bank of
    /// the packages, the preview's fallback when no demand reached it).
    pub demanded: Option<Vec<String>>,
    /// Demanded banks no opened package holds, with where they were looked
    /// for (reported as `BankUnavailable`: h2amp-mount.md #4), and what a
    /// demand could not find out.
    pub missing: Vec<String>,
    /// A partial graph's demanded banks still loading, in request order
    /// (empty for a complete graph).
    pub pending: Vec<u32>,
}

impl WwiseGraph {
    pub(crate) fn new(packages: PathBuf, language: Option<String>) -> Self {
        WwiseGraph { packages, language, ..WwiseGraph::default() }
    }

    /// The graph of `banks`, which are in the order they were asked for. Only
    /// these banks are indexed, so an event in another bank is not visible
    /// (map-loading.md "Keep package lookup, event registration and game bank
    /// readiness separate"). Whoever loads them says what is
    /// [`missing`](Self::missing) and still [`pending`](Self::pending).
    pub(crate) fn of(banks: Vec<Arc<BankRecords>>) -> WwiseGraph {
        let packages = banks.first().map(|bank| Arc::clone(&bank.packages)).unwrap_or_default();
        let mut graph = WwiseGraph::new(packages.dir.clone(), packages.language.clone());
        graph.streamed = Arc::clone(&packages.streams);
        graph.diagnostics.clone_from(&packages.notes);
        let records = banks.iter().map(|bank| bank.objects.len()).sum();
        graph.places.reserve(records);
        graph.by_id.reserve(records);
        for bank in banks {
            graph.diagnostics.extend(bank.diagnostics.iter().cloned());
            if let Some(version) = bank.refused {
                graph.refused.push((bank.id, version));
                continue;
            }
            if graph.settings.is_none() {
                graph.settings.clone_from(&bank.settings);
            }
            graph.add_id(bank.id);
            graph.banks.push(Arc::clone(&bank));
            for (record, object) in bank.objects.iter().enumerate() {
                graph.add_place(graph.banks.len() - 1, record, object);
            }
        }
        // Here, on the thread that loads, not on the one that mixes.
        graph.master_bus();
        graph
    }

    fn add_id(&mut self, bank: u32) {
        if !self.bank_ids.contains(&bank) {
            self.bank_ids.push(bank);
        }
    }

    /// Put `object`, record `record` of the bank at `bank`, into the table.
    fn add_place(&mut self, bank: usize, record: usize, object: &HircObject) {
        // Neither count passes a bank's 32-bit size.
        let here = self.places.len() as u32;
        self.places.push(Place { bank: bank as u32, record: record as u32, next: None });
        match self.by_id.entry(object.id()) {
            Entry::Vacant(copies) => {
                copies.insert(Copies { first: here, last: here });
            }
            Entry::Occupied(mut copies) => {
                let last = std::mem::replace(&mut copies.get_mut().last, here);
                if let Some(last) = self.places.get_mut(last as usize) {
                    last.next = Some(here);
                }
            }
        }
        if let Some(bus) = object.as_bus() {
            self.buses.push(bus.id);
        }
    }

    /// The position of bank `id`, added when it is not there (tests and
    /// synthetic graphs).
    fn bank_at(&mut self, id: u32) -> usize {
        match self.banks.iter().position(|bank| bank.id == id) {
            Some(at) => at,
            None => {
                self.banks.push(Arc::new(BankRecords { id, ..BankRecords::default() }));
                self.banks.len() - 1
            }
        }
    }

    /// Why an event no loaded bank indexes may still exist: demanded banks
    /// that are missing (`None` when every demanded bank loaded, or when
    /// every bank of the packages was loaded).
    pub fn missing_banks(&self) -> Option<String> {
        (!self.missing.is_empty()).then(|| self.missing.join("; "))
    }

    /// What the loaded banks reference but none holds (startup.md #1: "Load
    /// Init before banks that reference its buses; report a missing Init
    /// dependency"): no `STMG` (the Init bank is absent, so parameter
    /// defaults, state transitions and the volume threshold are unknown),
    /// a bus whose parent bus is in no loaded bank, a node whose output bus
    /// is in no loaded bank. One line each, sorted for a stable report.
    pub fn missing_dependencies(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.settings.is_none() && !self.is_empty() {
            out.push("no loaded bank has the Init settings (STMG): parameter defaults, state transitions and the volume threshold are unknown".to_owned());
        }
        let mut lines: Vec<String> = Vec::new();
        for bank in &self.banks {
            for object in &bank.objects {
                if let Some(bus) = object.as_bus() {
                    if bus.parent_bus_id != 0 && self.bus(bus.parent_bus_id).is_none() {
                        lines.push(format!("bus {} (bank {}): its parent bus {} is in no loaded bank (Init not loaded?)", bus.id, bank.id, bus.parent_bus_id));
                    }
                } else if let Some(node) = object.node_base()
                    && node.override_bus_id != 0
                    && self.bus(node.override_bus_id).is_none()
                {
                    lines.push(format!("node {} (bank {}): its output bus {} is in no loaded bank (Init not loaded?)", object.id(), bank.id, node.override_bus_id));
                }
            }
        }
        lines.sort();
        lines.dedup();
        out.extend(lines);
        out
    }

    /// A node's or bus's effect slots as the bank stores them
    /// (effect-chains.md #2): each slot keeps its `uFXIndex` (no
    /// compaction: the bypass bits address slots by index, `0x01`–`0x08`,
    /// `0x10` all), and its effect object resolves by `(type 18 share set
    /// | type 19 custom, fxID)` as `bIsShareSet` says; `plugin_id` is `None`
    /// when no loaded bank holds that object. A bus is looked up first.
    pub fn effect_slots(&self, target: u32) -> Vec<EffectSlot> {
        let fx = match self.bus(target) {
            Some(b) => &b.fx,
            None => match self.node(target) {
                Some(n) => &n.fx,
                None => return Vec::new(),
            },
        };
        fx.effects
            .iter()
            .map(|slot| {
                let plugin_id = self
                    .find(slot.fx_id, None, |o| match o {
                        HircObject::FxShareSet(f) if slot.is_share_set => Some(f),
                        HircObject::FxCustom(f) if !slot.is_share_set => Some(f),
                        _ => None,
                    })
                    .map(|(_, f)| f.plugin_id);
                EffectSlot { index: slot.index, fx_id: slot.fx_id, is_share_set: slot.is_share_set, plugin_id }
            })
            .collect()
    }

    /// A node's or bus's bank bypass byte (bits `0x01`–`0x08` per slot,
    /// `0x10` all; 0 without effects or when the target is not loaded).
    pub fn default_bypass(&self, target: u32) -> u8 {
        self.bus(target).map(|b| b.fx.bypass_bits).or_else(|| self.node(target).map(|n| n.fx.bypass_bits)).unwrap_or(0)
    }

    /// The plug-in ids of a bus's effect slots, slot order (a slot whose
    /// object no loaded bank holds is skipped).
    pub fn bus_effect_plugins(&self, bus: u32) -> Vec<u32> {
        let Some(b) = self.bus(bus) else { return Vec::new() };
        b.fx.effects
            .iter()
            .filter_map(|slot| {
                self.find(slot.fx_id, None, |o| match o {
                    HircObject::FxShareSet(f) if slot.is_share_set => Some(f),
                    HircObject::FxCustom(f) if !slot.is_share_set => Some(f),
                    _ => None,
                })
                .map(|(_, f)| f.plugin_id)
            })
            .collect()
    }

    /// An auxiliary bus's reverb: the first effect slot holding a RoomVerb
    /// (`0x760003`) or a Matrix Reverb (`0x730003`), with its block parsed
    /// as the plug-in's loader reads it (`0x14145B8A0`, `0x14142D450`). The
    /// slot runs the plug-in's own algorithm in send mode
    /// ([`super::aux_reverb`]: the dry leg zeroed on the send path,
    /// `0x14142D9E6`, or at initialization, `0x14145C9F1`, wwise-dsp.md §2),
    /// so the bus returns only its reverb. The [`AuxBusRoom::room`] carries
    /// only the slot's bookkeeping (its environment name, no crossfade).
    ///
    /// `None` when the bus has neither: a Convolution Reverb (no tag-test
    /// build registers it, so the game returns the send unchanged:
    /// convolution.md), an empty bus, or a block too short to parse.
    pub fn aux_bus_room(&self, bus: u32) -> Option<AuxBusRoom> {
        use blam_tags::audio::wwise::hirc_records::fx_plugin;
        let b = self.bus(bus)?;
        let fx = b.fx.effects.iter().find_map(|slot| {
            let object = self.find(slot.fx_id, None, |o| match o {
                HircObject::FxShareSet(f) if slot.is_share_set => Some(f),
                HircObject::FxCustom(f) if !slot.is_share_set => Some(f),
                _ => None,
            });
            object.map(|(_, f)| f).filter(|f| f.plugin_id == fx_plugin::ROOMVERB || f.plugin_id == fx_plugin::MATRIX_REVERB)
        })?;
        let effect = super::aux_reverb::AuxReverbParams::from_block(fx.plugin_id, &fx.params)?;
        let decay_time_s = match &effect {
            super::aux_reverb::AuxReverbParams::Matrix(m) => m.decay_s,
            super::aux_reverb::AuxReverbParams::RoomVerb(r) => r.decay_s,
        };
        let room = blam_sim::sound::sound_commands::RoomParams {
            environment: format!("wwise aux bus {bus} ({})", effect.name()),
            room_db: 0.0,
            room_hf_db: 0.0,
            decay_time_s,
            decay_hf_ratio: 1.0,
            reflections_db: 0.0,
            reflections_delay_s: 0.0,
            reverb_db: 0.0,
            reverb_delay_s: 0.0,
            diffusion: 1.0,
            density: 1.0,
            hf_reference_hz: 5000.0,
            transition_ms: 0.0,
        };
        Some(AuxBusRoom { room, effect, rtpcs: fx.rtpcs.clone() })
    }

    /// An attenuation object (type 14).
    pub fn attenuation(&self, id: u32) -> Option<&Attenuation> {
        self.find(id, None, HircObject::as_attenuation).map(|(_, a)| a)
    }

    /// A node's effective positioning: the nearest node in its actor
    /// ancestry (itself first) that carries positioning; 2D, no attenuation
    /// when none does (`wwise-runtime.md` §5, Highrise steam container
    /// 154619788 inheriting attenuation 510331915 from parent 342841232).
    pub fn positioning(&self, id: u32) -> PositioningRule {
        let found = self.ancestry(id).into_iter().find_map(|n| self.node(n).and_then(|p| p.positioning.as_ref().map(|pos| (n, pos))));
        match found {
            None => PositioningRule { owner: None, three_d: false, spatialized: false, attenuation: None, panner_2d: false },
            Some((owner, pos)) => {
                let three_d = pos.three_d.as_ref();
                PositioningRule {
                    owner: Some(owner),
                    three_d: three_d.is_some(),
                    spatialized: three_d.is_some_and(|t| t.spatialized),
                    attenuation: three_d.map(|t| t.attenuation_id).filter(|&a| a != 0),
                    panner_2d: pos.panner_2d.unwrap_or(false),
                }
            }
        }
    }

    /// Whether a node's 3D positioning follows an authored path rather
    /// than its emitter (the path is not executed: the emitter's distance
    /// stands in, reported by the caller).
    pub fn user_defined_path(&self, id: u32) -> bool {
        self.positioning(id).owner.and_then(|o| self.node(o)).and_then(|n| n.positioning.as_ref()).and_then(|p| p.three_d.as_ref()).is_some_and(|t| matches!(t.mode, Positioning3dMode::UserDefined(_)))
    }

    /// Add one record copy (tests and synthetic graphs).
    pub fn insert(&mut self, bank_id: u32, object: HircObject) {
        self.add_id(bank_id);
        let bank = self.bank_at(bank_id);
        self.add_place(bank, self.banks[bank].objects.len(), &object);
        Arc::make_mut(&mut self.banks[bank]).objects.push(object);
        self.master = OnceLock::new();
    }

    /// A bank's `DIDX` holds `source_id` (tests and synthetic graphs).
    pub fn add_embedded(&mut self, source_id: u32, bank_id: u32) {
        let bank = self.bank_at(bank_id);
        let embedded = &mut Arc::make_mut(&mut self.banks[bank]).embedded;
        if let Err(at) = embedded.binary_search(&source_id) {
            embedded.insert(at, source_id);
        }
    }

    /// A stream package holds the stream with file id `source_id` (the
    /// AKPK stream table's id: a source's `file_id`, media88.md; tests and
    /// synthetic graphs).
    pub fn add_streamed(&mut self, source_id: u32) {
        Arc::make_mut(&mut self.streamed).insert(source_id);
    }

    pub fn banks(&self) -> &[u32] {
        &self.bank_ids
    }

    /// Whether no bank gave a record.
    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    /// Every copy of an id with its bank, in load order.
    pub(super) fn copies(&self, id: u32) -> impl Iterator<Item = (u32, &HircObject)> {
        let mut next = self.by_id.get(&id).map(|copies| copies.first);
        std::iter::from_fn(move || {
            let place = self.places.get(next? as usize)?;
            next = place.next;
            let bank = self.banks.get(place.bank as usize)?;
            Some((bank.id, bank.objects.get(place.record as usize)?))
        })
    }

    /// The first copy of `id` that `pick` accepts, from `prefer` if it has
    /// one, else in load order; with its bank.
    pub fn find<'a, T: ?Sized>(&'a self, id: u32, prefer: Option<u32>, pick: impl Fn(&'a HircObject) -> Option<&'a T>) -> Option<(u32, &'a T)> {
        let mut first = None;
        for (bank, object) in self.copies(id) {
            let Some(found) = pick(object) else { continue };
            if prefer.is_none_or(|prefer| prefer == bank) {
                return Some((bank, found));
            }
            first = first.or(Some((bank, found)));
        }
        first
    }

    /// The first copy of `id` of any playable or structural kind (not an
    /// action, event or unparsed record).
    pub fn node_object(&self, id: u32, prefer: Option<u32>) -> Option<(u32, &HircObject)> {
        self.find(id, prefer, |o| match o {
            HircObject::Action(_) | HircObject::Event(_) | HircObject::Unparsed(_) => None,
            o => Some(o),
        })
    }

    pub fn event(&self, id: u32) -> Option<(u32, &Event)> {
        self.find(id, None, HircObject::as_event)
    }

    /// The node parameters of the first actor or music node with this id.
    pub fn node(&self, id: u32) -> Option<&NodeBaseParams> {
        self.find(id, None, HircObject::node_base).map(|(_, n)| n)
    }

    pub fn bus(&self, id: u32) -> Option<&Bus> {
        self.find(id, None, HircObject::as_bus).map(|(_, b)| b)
    }

    /// Whether an unparsed copy of `id` exists (a record kept as bytes).
    pub fn has_unparsed(&self, id: u32) -> bool {
        self.copies(id).any(|(_, object)| matches!(object, HircObject::Unparsed(_)))
    }

    /// Actor ancestors of a node, nearest first (not the node). Stops at 0,
    /// at a repeat (a cycle) or after [`MAX_CHAIN`].
    pub fn parent_chain(&self, id: u32) -> Vec<u32> {
        let mut chain = Vec::new();
        let mut seen = HashSet::from([id]);
        let mut current = id;
        while let Some(parent) = self.node(current).map(|n| n.parent_id) {
            if parent == 0 || !seen.insert(parent) || chain.len() >= MAX_CHAIN {
                break;
            }
            chain.push(parent);
            current = parent;
        }
        chain
    }

    /// The node whose virtual-voice pair (below-threshold behavior, queue
    /// behavior) `id` inherits (virtual-banks.md "Disk fields and
    /// inheritance"): the nearest node, itself first, whose virtual-policy
    /// override is set, else the root (`DirectParentID == 0`), whose pair
    /// holds even with its override clear. Stops at an override even when
    /// its parent is missing. `None` (unresolved) when the walk reaches a
    /// node no bank has, a cycle, or [`MAX_CHAIN`] first: 58 rows of the H4
    /// census reach the absent parents `286917234` and `926902467`, and
    /// their raw pair does not establish the inherited policy.
    pub fn virtual_owner(&self, id: u32) -> Option<&NodeBaseParams> {
        let mut seen = HashSet::new();
        let mut current = id;
        loop {
            let node = self.node(current)?;
            if node.advanced.virtual_voice_override_parent || node.parent_id == 0 {
                return Some(node);
            }
            if !seen.insert(current) || seen.len() > MAX_CHAIN {
                return None;
            }
            current = node.parent_id;
        }
    }

    /// The node and its ancestors, nearest first.
    pub fn ancestry(&self, id: u32) -> Vec<u32> {
        let mut out = vec![id];
        out.extend(self.parent_chain(id));
        out
    }

    /// The output bus a node routes to: the nearest node (itself first)
    /// that sets one.
    pub fn output_bus(&self, id: u32) -> Option<u32> {
        self.ancestry(id).into_iter().filter_map(|n| self.node(n)).map(|n| n.override_bus_id).find(|&b| b != 0)
    }

    /// A bus and its parent buses, nearest first.
    pub fn bus_chain(&self, bus: u32) -> Vec<u32> {
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut current = bus;
        while current != 0 && seen.insert(current) && chain.len() < MAX_CHAIN {
            chain.push(current);
            current = self.bus(current).map_or(0, |b| b.parent_bus_id);
        }
        chain
    }

    /// The master bus: the root bus (no parent) with the most buses below
    /// it, ties to the lowest id; a root with no bus below it is not one (a
    /// lone test bus, or a secondary output such as a motion bus with no
    /// children). On Halo 4 this is the Master Audio Bus `3803692087`, the
    /// root of every measured chain (effect-chains.md "Real insert chains").
    /// Its volume, RTPCs, states, ducks and global overrides scale the
    /// world's output after the mix, not each voice (control-pcm.md: "apply
    /// the master parameter after the limiter"; the M10 master RTPC
    /// `2115185289` matched only with the master stage's measured ramp).
    pub fn master_bus(&self) -> Option<u32> {
        *self.master.get_or_init(|| self.find_master_bus())
    }

    fn find_master_bus(&self) -> Option<u32> {
        let mut below: HashMap<u32, usize> = HashMap::new();
        let mut seen = HashSet::new();
        for bus in self.buses.iter().copied().filter(|bus| seen.insert(*bus)) {
            let chain = self.bus_chain(bus);
            if let Some(&root) = chain.last()
                && chain.len() > 1
                && self.bus(root).is_some_and(|b| b.parent_bus_id == 0)
            {
                *below.entry(root).or_default() += 1;
            }
        }
        below.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))).map(|(id, _)| id)
    }

    /// A relative property summed over a node and its actor ancestors (dB,
    /// cents, LPF: `PropInheritance::Additive`).
    pub fn additive(&self, id: u32, prop: PropId) -> f32 {
        self.ancestry(id).into_iter().filter_map(|n| self.node(n)).filter_map(|n| n.props.float(prop)).sum()
    }

    /// A node's own property bundle.
    pub fn props(&self, id: u32) -> Option<&Props> {
        self.node(id).map(|n| &n.props)
    }

    /// The voice priority: from the nearest node overriding its parent's,
    /// else the topmost reached; 50 when none sets one (`0x1413B9FC0`).
    pub fn priority(&self, id: u32) -> f32 {
        let chain: Vec<&NodeBaseParams> = self.ancestry(id).into_iter().map_while(|n| self.node(n)).collect();
        let owner = chain.iter().find(|n| n.priority_override_parent).or(chain.last());
        owner.and_then(|n| n.props.float(PropId::PRIORITY)).unwrap_or(50.0)
    }

    /// The instance limit that applies to a node: the limit group of the
    /// nearest node overriding its parent's, else the topmost reached; the
    /// virtual voice group likewise (`0x1413A4BD0`). `None` when the
    /// resolved cap is 0 (unlimited).
    pub fn limit(&self, id: u32) -> Option<LimitRule> {
        let chain: Vec<(u32, &NodeBaseParams)> = self.ancestry(id).into_iter().map_while(|n| self.node(n).map(|p| (n, p))).collect();
        let pick = |f: fn(&AdvancedSettings) -> bool| chain.iter().find(|(_, n)| f(&n.advanced)).or(chain.last()).copied();
        let (owner, limit) = pick(|a| a.max_instances_override_parent)?;
        // The virtual pair resolves as [`Self::virtual_owner`] says: a walk
        // that reaches an absent parent before an override or the root is
        // unresolved (virtual-banks.md #1), and an unresolved voice keeps
        // playing (continue-to-play, from elapsed time) rather than taking
        // the last node the walk happened to reach.
        let (below_threshold, queue_behavior) = self
            .virtual_owner(id)
            .map_or((BelowThresholdBehavior::ContinueToPlay, VirtualQueueBehavior::FromElapsedTime), |n| (n.advanced.below_threshold_behavior, n.advanced.virtual_queue_behavior));
        (limit.advanced.max_instances > 0).then_some(LimitRule {
            owner,
            max_instances: limit.advanced.max_instances,
            global: limit.advanced.is_global_limit,
            kill_newest: limit.advanced.kill_newest,
            use_virtual: limit.advanced.use_virtual_behavior,
            below_threshold,
            queue_behavior,
        })
    }

    /// Where a Sound's media is, given the bank the Sound came from: an
    /// embedded source in that bank's `DATA` (else any loaded bank's), a
    /// streamed or prefetched one in a stream package. A source that is not
    /// a decodable codec (a source plug-in, an external source) or whose
    /// media no loaded package holds is an error with its reason.
    pub fn media_location(&self, sound_bank: u32, source: &BankSource) -> Result<(WemLocation, Option<u32>), (SilenceReason, String)> {
        match source.plugin_type() {
            PluginType::Codec => {}
            other => return Err((SilenceReason::UnsupportedCodec, format!("source {} is a {other:?} plug-in, not media", source.source_id))),
        }
        match source.codec() {
            Some(Codec::Vorbis | Codec::Pcm | Codec::Adpcm | Codec::PcmEx) => {}
            Some(Codec::ExternalSource) => return Err((SilenceReason::MissingExternalSource, format!("source {} is an external source; no binding is supplied (streaming.md #1: the game binds it at post time)", source.source_id))),
            other => return Err((SilenceReason::UnsupportedCodec, format!("source {} uses codec {other:?}", source.source_id))),
        }
        let id = source.source_id;
        match source.location() {
            MediaLocation::Embedded { .. } => {
                // media88.md #1: the source's `file_id` names the bank whose
                // DIDX holds it; then the Sound's own bank; then any.
                let holder = |named: Option<u32>| self.banks.iter().find(|bank| named.is_none_or(|named| bank.id == named) && bank.holds(id)).map(|bank| bank.id);
                match holder(Some(source.file_id)).or_else(|| holder(Some(sound_bank))).or_else(|| holder(None)) {
                    Some(bank) => Ok((WemLocation::Embedded, Some(bank))),
                    None => Err((SilenceReason::MissingMedia, format!("embedded WEM {id} is in no loaded bank's DIDX"))),
                }
            }
            MediaLocation::Streamed | MediaLocation::Prefetch { .. } => {
                // media88.md: a streamed or prefetched source resolves in
                // the AKPK stream table by its `uFileID` (and language), not
                // its `sourceID` (only the prefetch prefix is DIDX by
                // `sourceID`; the kit's values happen to agree).
                let file = source.file_id;
                let location = if matches!(source.location(), MediaLocation::Streamed) { WemLocation::Streamed } else { WemLocation::Prefetch };
                if self.streamed.contains(&file) {
                    Ok((location, None))
                } else {
                    // The packages are mounted but none has the entry
                    // (streaming.md #3: a missing package entry is its own
                    // diagnostic).
                    Err((SilenceReason::MissingPackageEntry, format!("streamed WEM {file} (source {id}) is in no opened stream package")))
                }
            }
            MediaLocation::Unknown(raw) => Err((SilenceReason::CorruptData, format!("source {id} has stream type {raw}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wwise::test_graph::*;

    #[test]
    fn lookups_prefer_the_named_bank() {
        let mut graph = WwiseGraph::new(PathBuf::new(), None);
        graph.insert(1, sound_object(10, 100, 0, &[]));
        graph.insert(2, sound_object(10, 200, 0, &[]));
        let (bank, sound) = graph.find(10, Some(2), HircObject::as_sound).expect("sound");
        assert_eq!((bank, sound.source.source_id), (2, 200));
        let (bank, sound) = graph.find(10, None, HircObject::as_sound).expect("sound");
        assert_eq!((bank, sound.source.source_id), (1, 100));
    }

    /// media88.md: a streamed source is found by its `uFileID` in the
    /// stream table, not by its `sourceID`.
    #[test]
    fn a_streamed_source_resolves_by_its_file_id() {
        let mut graph = WwiseGraph::new(PathBuf::new(), None);
        graph.add_streamed(700);
        let mut source = sound(10, 100, 0, &[]).source;
        source.file_id = 700;
        assert_eq!(graph.media_location(1, &source).map(|(l, _)| l), Ok(WemLocation::Streamed));
        source.file_id = 100;
        source.source_id = 700;
        assert!(matches!(graph.media_location(1, &source), Err((SilenceReason::MissingPackageEntry, _))));
    }

    /// wwise-dsp.md §2: a Matrix Reverb aux bus is a reverb-only return,
    /// so it becomes a reverb slot running the plug-in with its block's
    /// parameters instead of passing its send through; a Convolution bus
    /// has no slot (convolution.md: the game returns it unchanged).
    #[test]
    fn a_matrix_reverb_aux_bus_is_a_reverb_not_a_pass_through() {
        use blam_tags::audio::wwise::hirc_records::{FxObject, FxSlot, NodeFx, fx_plugin};
        let mut graph = WwiseGraph::new(PathBuf::new(), None);
        let chain = |fx_id: u32| NodeFx { override_parent: false, bypass_bits: 0, effects: vec![FxSlot { index: 0, fx_id, is_share_set: true, is_rendered: false }] };
        let mut matrix = bus(10, 0, 0.0);
        matrix.fx = chain(1_762_182_865);
        let mut convolution = bus(11, 0, 0.0);
        convolution.fx = chain(2_612_331_462);
        // `<ffIfffBI>`: 2.5 s, HF 0.6, 8 lines, dry 0 dB, wet −6 dB,
        // pre-delay 0.02 s, LFE 0, default delays.
        let mut params = Vec::new();
        for f in [2.5f32, 0.6] {
            params.extend_from_slice(&f.to_le_bytes());
        }
        params.extend_from_slice(&8u32.to_le_bytes());
        for f in [0.0f32, -6.0, 0.02] {
            params.extend_from_slice(&f.to_le_bytes());
        }
        params.push(0);
        params.extend_from_slice(&0u32.to_le_bytes());
        for o in [
            HircObject::Bus(matrix),
            HircObject::Bus(convolution),
            HircObject::FxShareSet(FxObject { id: 1_762_182_865, plugin_id: fx_plugin::MATRIX_REVERB, params, media: Vec::new(), rtpcs: Vec::new() }),
            HircObject::FxShareSet(FxObject { id: 2_612_331_462, plugin_id: fx_plugin::CONVOLUTION_REVERB, params: vec![0; 48], media: Vec::new(), rtpcs: Vec::new() }),
        ] {
            graph.insert(9, o);
        }
        let aux = graph.aux_bus_room(10).expect("a Matrix Reverb bus is a room");
        let crate::wwise::aux_reverb::AuxReverbParams::Matrix(m) = &aux.effect else { panic!("{:?}", aux.effect) };
        assert_eq!((m.decay_s, m.delay_count, m.wet_db, m.pre_delay_s, m.custom_delays_ms.is_none()), (2.5, 8, -6.0, 0.02, true));
        assert!((m.hf_ratio - 0.6).abs() < 1e-6);
        assert_eq!(aux.room.environment, "wwise aux bus 10 (Matrix Reverb)");
        assert_eq!(aux.room.transition_ms, 0.0);
        assert!(graph.aux_bus_room(11).is_none(), "Convolution returns its send unchanged");
    }

    /// wwise-dsp.md §2 "Parameter changes": the effect object's RTPC
    /// bindings come back with the bus's room, so the session can drive the
    /// plug-in's ids from their game parameter; an effect with none returns
    /// none.
    #[test]
    fn an_aux_bus_room_carries_its_effect_rtpcs() {
        use blam_tags::audio::wwise::hirc_records::{CurveScaling, CurveShape, FxObject, FxSlot, GraphPoint, NodeFx, Rtpc, RtpcParameter, fx_plugin};
        let mut params = Vec::new();
        for f in [2.5f32, 0.6] {
            params.extend_from_slice(&f.to_le_bytes());
        }
        params.extend_from_slice(&8u32.to_le_bytes());
        for f in [0.0f32, -6.0, 0.02] {
            params.extend_from_slice(&f.to_le_bytes());
        }
        params.push(0);
        params.extend_from_slice(&0u32.to_le_bytes());
        let binding = Rtpc {
            game_parameter_id: 1_528_623_533,
            parameter: RtpcParameter(61),
            curve_id: 1,
            scaling: CurveScaling::Db,
            points: vec![GraphPoint { from: 0.0, to: -0.5, interpolation: CurveShape::Linear }, GraphPoint { from: 100.0, to: 0.0, interpolation: CurveShape::Linear }],
        };
        let mut graph = WwiseGraph::new(PathBuf::new(), None);
        let chain = |fx_id: u32| NodeFx { override_parent: false, bypass_bits: 0, effects: vec![FxSlot { index: 0, fx_id, is_share_set: true, is_rendered: false }] };
        let mut driven = bus(10, 0, 0.0);
        driven.fx = chain(1);
        let mut plain = bus(11, 0, 0.0);
        plain.fx = chain(2);
        for o in [
            HircObject::Bus(driven),
            HircObject::Bus(plain),
            HircObject::FxShareSet(FxObject { id: 1, plugin_id: fx_plugin::MATRIX_REVERB, params: params.clone(), media: Vec::new(), rtpcs: vec![binding.clone()] }),
            HircObject::FxShareSet(FxObject { id: 2, plugin_id: fx_plugin::MATRIX_REVERB, params, media: Vec::new(), rtpcs: Vec::new() }),
        ] {
            graph.insert(9, o);
        }
        assert_eq!(graph.aux_bus_room(10).expect("a room").rtpcs, vec![binding]);
        assert!(graph.aux_bus_room(11).expect("a room").rtpcs.is_empty());
    }

    fn bank_of(id: u32, objects: Vec<HircObject>, embedded: &[u32]) -> Arc<BankRecords> {
        Arc::new(BankRecords { id, objects, embedded: embedded.to_vec(), ..BankRecords::default() })
    }

    /// Of two banks with one object the first asked for gives it, and so it is
    /// with a recording; the banks themselves are not copied.
    #[test]
    fn a_graph_shares_its_banks_in_the_order_asked_for() {
        let late = bank_of(1, vec![sound_object(10, 100, 0, &[]), sound_object(11, 101, 0, &[])], &[500]);
        let early = bank_of(2, vec![sound_object(10, 200, 0, &[])], &[500, 501]);
        let first = WwiseGraph::of(vec![Arc::clone(&early)]);
        let both = WwiseGraph::of(vec![Arc::clone(&early), Arc::clone(&late)]);
        assert!(Arc::ptr_eq(&first.banks[0], &both.banks[0]));
        assert_eq!(both.banks(), [2, 1]);
        assert_eq!(both.copies(10).map(|(bank, _)| bank).collect::<Vec<_>>(), [2, 1]);
        assert_eq!(both.find(10, None, HircObject::as_sound).map(|(bank, _)| bank), Some(2));
        assert_eq!(both.find(10, Some(1), HircObject::as_sound).map(|(bank, _)| bank), Some(1));
        assert!(first.find(11, None, HircObject::as_sound).is_none() && both.find(11, None, HircObject::as_sound).is_some());

        let mut source = sound(10, 500, 0, &[]).source;
        source.stream_type = blam_tags::audio::wwise::hirc_records::StreamType::Embedded;
        source.file_id = 0;
        assert_eq!(both.media_location(9, &source), Ok((WemLocation::Embedded, Some(2))), "neither names a bank: the first that holds it");
        assert_eq!(both.media_location(1, &source), Ok((WemLocation::Embedded, Some(1))), "the sound's own bank holds it");
        source.file_id = 2;
        assert_eq!(both.media_location(1, &source), Ok((WemLocation::Embedded, Some(2))), "the source names its bank");
    }

    /// A bank refused for its version is named and gives nothing.
    #[test]
    fn a_refused_bank_gives_no_records() {
        let refused = Arc::new(BankRecords { id: 3, refused: Some(65), ..BankRecords::default() });
        let graph = WwiseGraph::of(vec![refused, bank_of(4, vec![sound_object(10, 100, 0, &[])], &[])]);
        assert_eq!(graph.refused, [(3, 65)]);
        assert_eq!(graph.banks(), [4]);
        assert!(!graph.is_empty());
    }

    /// A record added to a graph after its master bus was asked for counts.
    #[test]
    fn the_master_bus_follows_an_added_bus() {
        let mut graph = WwiseGraph::new(PathBuf::new(), None);
        graph.insert(1, HircObject::Bus(bus(20, 0, 0.0)));
        assert_eq!(graph.master_bus(), None, "a root with no bus below it");
        graph.insert(1, HircObject::Bus(bus(21, 20, 0.0)));
        assert_eq!(graph.master_bus(), Some(20));
    }

    #[test]
    fn a_parent_cycle_ends_the_chain() {
        let mut graph = WwiseGraph::new(PathBuf::new(), None);
        graph.insert(1, mixer_object(5, 6, &[]));
        graph.insert(1, mixer_object(6, 5, &[]));
        assert_eq!(graph.parent_chain(5), vec![6]);
    }
}
