//! Graphs for unit tests: builders for synthetic HIRC records, a graph
//! without a kit, record by record; and a kit's own banks ([`kit_graph`]).

use std::path::Path;
use std::sync::Arc;

use blam_sim::sound::sound_banks::{BankRequest, BankScope};
use blam_tags::audio::wwise::hirc_records::{
    Action, ActionParams, ActorMixer, AdvancedSettings, AuxSends, BankSource, BelowThresholdBehavior, Bus, BusKind, CurveShape, Event, HircObject, LayerContainer, NodeBaseParams, NodeFx, PlayMode,
    PlaylistEntry, PropId, PropValue, Props, RandomMode, RandomSequenceContainer, Sound, StreamType, SwitchContainer, SwitchGroupType, SwitchPackage, TransitionMode, VirtualQueueBehavior,
};

use super::graph::{BankRecords, WwiseGraph};
use super::packages::WwisePackages;

/// The graph of the banks `scope` asks for out of the packages in `dir`, read
/// here. A bank that cannot be read is named and left out.
pub fn kit_graph(dir: &Path, language: Option<&str>, scope: BankScope) -> Arc<WwiseGraph> {
    let request = BankRequest { packages: Arc::from(dir), language: language.map(Arc::from), scope, packs: None };
    let packages = open_packages(&request);
    let (ids, missing) = packages.requested(&request.scope);
    for line in missing {
        eprintln!("{line}");
    }
    read_graph(&packages, &ids)
}

/// The same of one bank, known by its id alone, without Init.
pub fn kit_bank(dir: &Path, id: u32) -> Arc<WwiseGraph> {
    let request = BankRequest { packages: Arc::from(dir), language: None, scope: BankScope::All, packs: None };
    read_graph(&open_packages(&request), &[id])
}

fn open_packages(request: &BankRequest) -> WwisePackages {
    WwisePackages::open(request).unwrap_or_else(|(reason, detail)| panic!("{reason:?}: {detail}"))
}

fn read_graph(packages: &WwisePackages, ids: &[u32]) -> Arc<WwiseGraph> {
    let mut banks = Vec::new();
    for &id in ids {
        match BankRecords::read_id(packages, id) {
            Ok(bank) => banks.push(bank),
            Err((reason, detail)) => eprintln!("{reason:?}: {detail}"),
        }
    }
    let graph = WwiseGraph::of(banks);
    assert!(!graph.is_empty(), "no bank with records in {}", packages.describe_opened());
    Arc::new(graph)
}

/// Wwise Vorbis (`0x00040001`).
pub const VORBIS: u32 = 0x0004_0001;

pub fn advanced() -> AdvancedSettings {
    AdvancedSettings {
        virtual_queue_behavior: VirtualQueueBehavior::FromElapsedTime,
        kill_newest: false,
        use_virtual_behavior: false,
        max_instances: 0,
        is_global_limit: false,
        below_threshold_behavior: BelowThresholdBehavior::ContinueToPlay,
        max_instances_override_parent: false,
        virtual_voice_override_parent: false,
        override_hdr_envelope: false,
        override_analysis: false,
        normalize_loudness: false,
        enable_envelope: false,
    }
}

pub fn base(parent: u32, props: &[(PropId, PropValue)]) -> NodeBaseParams {
    NodeBaseParams {
        fx: NodeFx::default(),
        override_bus_id: 0,
        parent_id: parent,
        priority_override_parent: false,
        priority_apply_distance_factor: false,
        props: Props { values: props.to_vec(), ranges: Vec::new() },
        positioning_bits: 0,
        positioning: None,
        aux: AuxSends { override_game_aux_sends: false, use_game_aux_sends: false, override_user_aux_sends: false, user_aux_bus_ids: None },
        advanced: advanced(),
        state_groups: Vec::new(),
        rtpcs: Vec::new(),
        feedback_bus_id: 0,
    }
}

/// A Sound playing streamed Vorbis WEM `source`.
pub fn sound(id: u32, source: u32, parent: u32, props: &[(PropId, PropValue)]) -> Sound {
    Sound {
        id,
        source: BankSource { plugin_id: VORBIS, stream_type: StreamType::Streamed, source_id: source, file_id: source, file_offset: None, in_memory_size: None, source_bits: 0, plugin_params: None },
        base: base(parent, props),
    }
}

pub fn sound_object(id: u32, source: u32, parent: u32, props: &[(PropId, PropValue)]) -> HircObject {
    HircObject::Sound(sound(id, source, parent, props))
}

pub fn mixer_object(id: u32, parent: u32, children: &[u32]) -> HircObject {
    HircObject::ActorMixer(ActorMixer { id, base: base(parent, &[]), children: children.to_vec() })
}

pub fn event_object(id: u32, actions: &[u32]) -> HircObject {
    HircObject::Event(Event { id, action_ids: actions.to_vec() })
}

/// An action of `kind` (the high byte) and `scope` (the low byte).
pub fn action(id: u32, kind: u8, scope: u8, target: u32, props: &[(PropId, PropValue)], params: ActionParams) -> HircObject {
    HircObject::Action(Action { id, action_type: (u16::from(kind) << 8) | u16::from(scope), target_id: target, target_is_bus: false, props: Props { values: props.to_vec(), ranges: Vec::new() }, params })
}

pub fn play(id: u32, target: u32, fade_ms: i32, delay_ms: i32) -> HircObject {
    let mut props = Vec::new();
    if fade_ms != 0 {
        props.push((PropId::TRANSITION_TIME, PropValue::Int(fade_ms)));
    }
    if delay_ms != 0 {
        props.push((PropId::DELAY_TIME, PropValue::Int(delay_ms)));
    }
    action(id, 0x04, 0x03, target, &props, ActionParams::Play { fade_curve: CurveShape::Linear, bank_id: 0 })
}

/// A Stop in emitter scope (`0x0103`) or everywhere (`0x0102`).
pub fn stop(id: u32, target: u32, fade_ms: i32, emitter_scope: bool) -> HircObject {
    let props = if fade_ms != 0 { vec![(PropId::TRANSITION_TIME, PropValue::Int(fade_ms))] } else { Vec::new() };
    action(id, 0x01, if emitter_scope { 0x03 } else { 0x02 }, target, &props, ActionParams::Stop { fade_curve: CurveShape::Linear, exceptions: Vec::new() })
}

pub fn random_container(id: u32, parent: u32, playlist: &[u32]) -> RandomSequenceContainer {
    RandomSequenceContainer {
        id,
        base: base(parent, &[]),
        loop_count: 1,
        loop_mod_min: 0,
        loop_mod_max: 0,
        transition_time_ms: 0.0,
        transition_mod_min_ms: 0.0,
        transition_mod_max_ms: 0.0,
        avoid_repeat_count: 0,
        transition_mode: TransitionMode::Disabled,
        random_mode: RandomMode::Standard,
        mode: PlayMode::Random,
        is_using_weight: false,
        reset_playlist_at_each_play: false,
        restart_backward: false,
        continuous: false,
        global: true,
        children: playlist.to_vec(),
        playlist: playlist.iter().map(|&node_id| PlaylistEntry { node_id, weight: 50_000 }).collect(),
    }
}

pub fn switch_container(id: u32, parent: u32, group: u32, default: u32, packages: &[(u32, &[u32])]) -> SwitchContainer {
    SwitchContainer {
        id,
        base: base(parent, &[]),
        group_type: SwitchGroupType::Switch,
        group_id: group,
        default_switch: default,
        continuous_validation: false,
        children: packages.iter().flat_map(|(_, n)| n.iter().copied()).collect(),
        packages: packages.iter().map(|(switch_id, nodes)| SwitchPackage { switch_id: *switch_id, node_ids: nodes.to_vec() }).collect(),
        child_params: Vec::new(),
    }
}

pub fn layer_object(id: u32, parent: u32, children: &[u32]) -> HircObject {
    HircObject::Layer(LayerContainer { id, base: base(parent, &[]), children: children.to_vec(), layers: Vec::new() })
}

/// An audio bus under `parent` (0: a root) at `volume_db` BusVolume.
pub fn bus(id: u32, parent: u32, volume_db: f32) -> Bus {
    Bus {
        id,
        kind: BusKind::Audio,
        parent_bus_id: parent,
        props: Props { values: vec![(PropId::BUS_VOLUME, PropValue::Float(volume_db))], ranges: Vec::new() },
        positioning_enabled: false,
        panner_enabled: false,
        kill_newest: false,
        use_virtual_behavior: false,
        max_instances: 0,
        max_instances_override_parent: false,
        channel_config: 0,
        is_hdr_bus: false,
        hdr_release_mode_exponential: true,
        recovery_time_ms: 0,
        max_duck_volume_db: -96.0,
        ducks: Vec::new(),
        fx: NodeFx::default(),
        rtpcs: Vec::new(),
        state_groups: Vec::new(),
        feedback_bus_id: 0,
    }
}
