//! The resident Wwise graph: every HIRC record of the loaded banks, each
//! copy kept with its bank (ids repeat across banks and even across types:
//! `wwise.md`, "Merger control"), and where each source's media lives.
//!
//! Lookups prefer a copy from a named bank (an event's own bank for its
//! actions, a Play action's bank for its target, a container's bank for its
//! children) and fall back to the first copy in load order: the provenance
//! `wwise-execution.md` asks to keep "even when object IDs repeat".
//!
//! Records come from blam-tags' [`HircRecords`] (checked, version-88-only
//! layouts); tests insert [`HircObject`] values directly.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_media::WemLocation;
use blam_tags::audio::wwise::bnk::GlobalSettings;
use blam_tags::audio::wwise::hash_name;
use blam_tags::audio::wwise::hirc_records::{
    AdvancedSettings, Attenuation, BankSource, BelowThresholdBehavior, Bus, Codec, Event, HircObject, HircRecords, MediaLocation, NodeBaseParams, PluginType, Positioning3dMode, PropId, Props,
    SUPPORTED_BANK_VERSION, VirtualQueueBehavior,
};

use super::packages::{PackageError, WwisePackages};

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

/// One copy of a record and its bank.
#[derive(Debug, Clone)]
pub struct GraphEntry {
    pub bank_id: u32,
    pub object: HircObject,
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

/// The bank name Init is requested by (kind 1, h2amp-mount.md step 3).
pub const INIT_BANK: &str = "init";

/// How deep an ancestry walk goes before it is called a cycle.
const MAX_CHAIN: usize = 64;

/// See the module documentation.
#[derive(Debug, Clone, Default)]
pub struct WwiseGraph {
    objects: HashMap<u32, Vec<GraphEntry>>,
    banks: Vec<u32>,
    /// Banks refused for their version: `(bank, version)`.
    pub refused: Vec<(u32, u32)>,
    /// What loading reported (record diagnostics, skipped packages).
    pub diagnostics: Vec<String>,
    /// Source id → banks whose `DIDX` holds it.
    embedded: HashMap<u32, Vec<u32>>,
    streamed: HashSet<u32>,
    pub packages: PathBuf,
    pub language: Option<String>,
    /// The Init bank's `STMG` (state transitions, parameter defaults), from
    /// the first loaded bank that has one.
    pub settings: Option<GlobalSettings>,
    /// The banks asked for by name, in request order (`None`: every bank of
    /// the packages, the preview's fallback when no demand reached it).
    pub demanded: Option<Vec<String>>,
    /// Demanded banks no opened package holds, with where they were looked
    /// for (reported as `BankUnavailable`: h2amp-mount.md #4).
    pub missing: Vec<String>,
    /// A partial graph's demanded banks still loading, in request order
    /// (empty for a complete graph): [`Self::load_demand_progress`].
    pub pending: Vec<u32>,
}

impl WwiseGraph {
    pub fn new(packages: PathBuf, language: Option<String>) -> Self {
        WwiseGraph { packages, language, ..WwiseGraph::default() }
    }

    /// Load every bank of the packages in `dir` (and the `language` folder).
    /// Banks that are not version 88 are refused whole and listed in
    /// [`Self::refused`]; when none is accepted the load fails
    /// (`UnsupportedVersion` if some were refused, else `BankUnavailable`).
    pub fn load(dir: &Path, language: Option<&str>) -> Result<Self, PackageError> {
        Self::load_banks(dir, language, None)
    }

    /// Load the banks a level demands, by Wwise name (blam-tags
    /// `scenario_bank_demand` and each sound's own bank), with Init first
    /// whether or not it is named (map-loading.md: "Clearing the flag added
    /// `init` first"). Only these banks are indexed, so an event in another
    /// bank is not visible (map-loading.md "Keep package lookup, event
    /// registration and game bank readiness separate"). A demanded bank no
    /// package holds is listed in [`Self::missing`]; when none loads the
    /// load fails `BankUnavailable` naming them.
    pub fn load_demand(dir: &Path, language: Option<&str>, demand: &[String]) -> Result<Self, PackageError> {
        Self::load_demand_progress(dir, language, demand, &mut |_| {})
    }

    /// [`Self::load_demand`], handing `progress` the graph of the banks
    /// registered so far after each demanded bank with records, while more
    /// remain (readiness per bank: h2amp-ready.md #1, h2amp-registration.md
    /// #1; a post waits only for the banks its event needs). Each partial
    /// graph lists the banks still to come in [`Self::pending`]; the
    /// complete graph is the return value.
    ///
    /// When the package folder cannot be opened, the failure names every
    /// demanded bank (each is a failed load, h2amp-mount.md step 4: all
    /// eight rows reached `LoadFailed`) and the package files the title
    /// expects there ([`super::packages::expected_package_files`]).
    pub fn load_demand_progress(dir: &Path, language: Option<&str>, demand: &[String], progress: &mut dyn FnMut(WwiseGraph)) -> Result<Self, PackageError> {
        let mut names: Vec<String> = vec![INIT_BANK.to_owned()];
        for name in demand {
            if !names.iter().any(|n| n.eq_ignore_ascii_case(name)) {
                names.push(name.clone());
            }
        }
        let packages = WwisePackages::open(dir, language).map_err(|(reason, detail)| {
            let banks = names.iter().map(|n| format!("`{n}` ({})", hash_name(n))).collect::<Vec<_>>().join(", ");
            (reason, format!("{detail}; demanded banks not loaded: {banks}"))
        })?;
        let mut ids = Vec::new();
        let mut missing = Vec::new();
        for name in &names {
            let id = hash_name(name);
            if packages.has_bank(id) {
                ids.push(id);
            } else {
                missing.push(format!("bank `{name}` ({id}) is in none of {}{}", packages.describe_opened(), packages.describe_absent_expected()));
            }
        }
        let partial_names = names.clone();
        let partial_missing = missing.clone();
        let mut forward = |mut partial: WwiseGraph| {
            partial.demanded = Some(partial_names.clone());
            partial.missing.clone_from(&partial_missing);
            progress(partial);
        };
        let mut graph = Self::from_packages(&packages, dir, language, Some(&ids), Some(&mut forward as &mut dyn FnMut(WwiseGraph))).map_err(|(reason, detail)| (reason, if missing.is_empty() { detail } else { format!("{detail}; {}", missing.join("; ")) }))?;
        graph.demanded = Some(names);
        graph.diagnostics.extend(missing.iter().cloned());
        graph.missing = missing;
        Ok(graph)
    }

    /// [`Self::load`], limited to the banks `only` names (tests).
    pub fn load_banks(dir: &Path, language: Option<&str>, only: Option<&[u32]>) -> Result<Self, PackageError> {
        let packages = WwisePackages::open(dir, language)?;
        Self::from_packages(&packages, dir, language, only, None)
    }

    /// `progress`: called after each bank with records while banks remain,
    /// with the graph of the banks so far ([`Self::load_demand_progress`]).
    fn from_packages(packages: &WwisePackages, dir: &Path, language: Option<&str>, only: Option<&[u32]>, mut progress: Option<&mut dyn FnMut(WwiseGraph)>) -> Result<Self, PackageError> {
        let mut graph = WwiseGraph::new(dir.to_path_buf(), language.map(str::to_owned));
        graph.diagnostics.extend(packages.notes.iter().cloned());
        graph.diagnostics.extend(packages.skipped.iter().cloned());
        let mut records = HircRecords::new();
        // The first bank read that failed, with its own reason (a short
        // read, a failed seek, a rejected load: streaming.md #3).
        let mut first_failure: Option<SilenceReason> = None;
        // Demanded banks load in request order; the fallback in lookup
        // order.
        let order: Vec<u32> = match only {
            Some(only) => only.iter().copied().filter(|id| packages.has_bank(*id)).collect(),
            None => packages.bank_ids().to_vec(),
        };
        for (index, &bank) in order.iter().enumerate() {
            let bnk = match packages.read_bank(bank) {
                Ok(bnk) => bnk,
                Err((reason, detail)) => {
                    first_failure.get_or_insert(reason);
                    graph.diagnostics.push(detail);
                    continue;
                }
            };
            if !bank_version_accepted(bnk.version) {
                graph.refused.push((bank, bnk.version));
                continue;
            }
            if graph.settings.is_none() {
                match bnk.global_settings() {
                    Some(Ok(settings)) => graph.settings = Some(settings),
                    Some(Err(e)) => graph.diagnostics.push(format!("bank {bank}: STMG: {e}")),
                    None => {}
                }
            }
            for (id, _, _) in bnk.embedded_locations() {
                graph.add_embedded(id, bnk.soundbank_id);
            }
            if let Some(hirc) = bnk.hirc_bytes() {
                for d in records.add_bank(bnk.soundbank_id, bnk.version, hirc) {
                    graph.diagnostics.push(d.to_string());
                }
            } else if !graph.banks.contains(&bnk.soundbank_id) {
                graph.banks.push(bnk.soundbank_id);
            }
            // The banks so far, published while more remain: a bank enters
            // only once wholly registered (its records, media and STMG).
            let rest = order.get(index + 1..).unwrap_or_default();
            if let Some(progress) = progress.as_mut()
                && !rest.is_empty()
                && !records.entries().is_empty()
            {
                let mut partial = graph.clone();
                for id in packages.stream_ids() {
                    partial.streamed.insert(id);
                }
                partial.add_records(&records);
                partial.pending = rest.to_vec();
                progress(partial);
            }
        }
        for id in packages.stream_ids() {
            graph.streamed.insert(id);
        }
        graph.add_records(&records);
        graph.diagnostics.extend(graph.missing_dependencies());
        if graph.objects.is_empty() {
            return Err(match graph.refused.first() {
                Some((bank, version)) => (SilenceReason::UnsupportedVersion, format!("{}: bank {bank} is version {version}; Halo 4 and H2AMP accept only version {H4_BANK_VERSION} (`0x1413B19F0` / `0x1413AF0A0`, result 64); no bank was read", dir.display())),
                None => (first_failure.unwrap_or(SilenceReason::BankUnavailable), format!("{}: no bank with records ({})", dir.display(), packages.describe_opened())),
            });
        }
        Ok(graph)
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
        if self.settings.is_none() && !self.objects.is_empty() {
            out.push("no loaded bank has the Init settings (STMG): parameter defaults, state transitions and the volume threshold are unknown".to_owned());
        }
        let mut lines: Vec<String> = Vec::new();
        for entries in self.objects.values() {
            for entry in entries {
                if let Some(bus) = entry.object.as_bus() {
                    if bus.parent_bus_id != 0 && self.bus(bus.parent_bus_id).is_none() {
                        lines.push(format!("bus {} (bank {}): its parent bus {} is in no loaded bank (Init not loaded?)", bus.id, entry.bank_id, bus.parent_bus_id));
                    }
                } else if let Some(node) = entry.object.node_base()
                    && node.override_bus_id != 0
                    && self.bus(node.override_bus_id).is_none()
                {
                    lines.push(format!("node {} (bank {}): its output bus {} is in no loaded bank (Init not loaded?)", entry.object.id(), entry.bank_id, node.override_bus_id));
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

    /// Take every record copy of `records`, with its bank.
    pub fn add_records(&mut self, records: &HircRecords) {
        for &bank in records.banks() {
            if !self.banks.contains(&bank) {
                self.banks.push(bank);
            }
        }
        for entry in records.entries() {
            self.objects.entry(entry.object.id()).or_default().push(GraphEntry { bank_id: entry.bank_id, object: entry.object.clone() });
        }
    }

    /// Add one record copy (tests and synthetic graphs).
    pub fn insert(&mut self, bank_id: u32, object: HircObject) {
        if !self.banks.contains(&bank_id) {
            self.banks.push(bank_id);
        }
        self.objects.entry(object.id()).or_default().push(GraphEntry { bank_id, object });
    }

    /// A bank's `DIDX` holds `source_id`.
    pub fn add_embedded(&mut self, source_id: u32, bank_id: u32) {
        let banks = self.embedded.entry(source_id).or_default();
        if !banks.contains(&bank_id) {
            banks.push(bank_id);
        }
    }

    /// A stream package holds the stream with file id `source_id` (the
    /// AKPK stream table's id: a source's `file_id`, media88.md).
    pub fn add_streamed(&mut self, source_id: u32) {
        self.streamed.insert(source_id);
    }

    pub fn banks(&self) -> &[u32] {
        &self.banks
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Every copy of an id, in load order.
    pub fn copies(&self, id: u32) -> &[GraphEntry] {
        self.objects.get(&id).map_or(&[], Vec::as_slice)
    }

    /// The first copy of `id` that `pick` accepts, from `prefer` if it has
    /// one, else in load order; with its bank.
    pub fn find<'a, T: ?Sized>(&'a self, id: u32, prefer: Option<u32>, pick: impl Fn(&'a HircObject) -> Option<&'a T>) -> Option<(u32, &'a T)> {
        let copies = self.copies(id);
        let preferred = prefer.and_then(|bank| copies.iter().filter(|e| e.bank_id == bank).find_map(|e| pick(&e.object).map(|t| (e.bank_id, t))));
        preferred.or_else(|| copies.iter().find_map(|e| pick(&e.object).map(|t| (e.bank_id, t))))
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
        self.copies(id).iter().any(|e| matches!(e.object, HircObject::Unparsed(_)))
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
        let mut below: HashMap<u32, usize> = HashMap::new();
        for entries in self.objects.values() {
            let Some(bus) = entries.iter().find_map(|e| e.object.as_bus()) else { continue };
            let chain = self.bus_chain(bus.id);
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
                let banks = self.embedded.get(&id);
                let bank = banks.and_then(|b| b.iter().copied().find(|&b| b == source.file_id).or_else(|| b.iter().copied().find(|&b| b == sound_bank)).or_else(|| b.first().copied()));
                match bank {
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

    #[test]
    fn a_parent_cycle_ends_the_chain() {
        let mut graph = WwiseGraph::new(PathBuf::new(), None);
        graph.insert(1, mixer_object(5, 6, &[]));
        graph.insert(1, mixer_object(6, 5, &[]));
        assert_eq!(graph.parent_chain(5), vec![6]);
    }
}
