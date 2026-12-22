//! A versioned command / feedback trace for replay (spec §10.3 "For
//! replay, emit a versioned trace…"): the configuration, every batch the
//! world submitted (as stable, structured records: `blam-sim`'s types are
//! not serde, so each op is mirrored by its kind and key fields plus a
//! detail string), the feedback in the order the session reported it, and
//! measurements of the output (frames, peak, RMS and a hash of the PCM
//! quantized to 16 bits, which survives last-bit float differences between
//! machines). Stable ids and labels only: no pointers, no media bytes.
//!
//! [`compare`] lists where two traces differ.

use serde::{Deserialize, Serialize};

use blam_sim::sound::sound_banks::BankScope;
use blam_sim::sound::sound_commands::{BatchScope, PlaybackFeedback, SoundBatch, SoundOp};
use blam_sim::sound::sound_ids::StableHasher;

use crate::session::SessionConfig;
use crate::{BLOCK_FRAMES, MIX_RATE};

/// The trace format's version; bump on any incompatible change.
pub const TRACE_VERSION: u32 = 1;

/// The configuration the trace was made with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TraceConfig {
    pub mix_rate: u32,
    pub channels: usize,
    pub block_frames: usize,
    pub latency_frames: u64,
    pub max_voices: usize,
    pub max_requests_per_world: usize,
}

impl TraceConfig {
    pub fn of(config: &SessionConfig) -> Self {
        TraceConfig { mix_rate: MIX_RATE, channels: config.output_layout.channels(), block_frames: BLOCK_FRAMES, latency_frames: config.latency_frames, max_voices: config.max_voices, max_requests_per_world: config.max_requests_per_world }
    }
}

/// One op.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TraceOp {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// World time in ticks (fraction included).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seqs: Vec<u32>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

impl TraceOp {
    pub fn of(op: &SoundOp) -> Self {
        let mut t = TraceOp::default();
        match op {
            SoundOp::RegisterMedia(planned) => {
                t.kind = "RegisterMedia".into();
                t.media = vec![planned.media.id.to_string()];
                t.detail = planned.media.label(None);
            }
            SoundOp::Prefetch { media } => {
                t.kind = "Prefetch".into();
                t.media = vec![media.to_string()];
            }
            SoundOp::SetListener(l) => {
                t.kind = "SetListener".into();
                t.detail = format!("{l:?}");
            }
            SoundOp::Start { request, role, at, voice, generation, pieces } => {
                t.kind = "Start".into();
                t.request = Some(request.to_string());
                t.role = Some(role.to_string());
                t.at = Some(at.as_ticks());
                t.media = pieces.iter().map(|p| p.media.to_string()).collect();
                t.generation = Some(generation.0);
                t.seqs = pieces.iter().map(|p| p.seq).collect();
                t.detail = format!("{voice:?} kinds {:?}", pieces.iter().map(|p| p.kind.label()).collect::<Vec<_>>());
            }
            SoundOp::Queue { request, generation, mode, pieces } => {
                t.kind = "Queue".into();
                t.request = Some(request.to_string());
                t.media = pieces.iter().map(|p| p.media.to_string()).collect();
                t.generation = Some(generation.0);
                t.seqs = pieces.iter().map(|p| p.seq).collect();
                t.detail = format!("{mode:?} kinds {:?}", pieces.iter().map(|p| p.kind.label()).collect::<Vec<_>>());
            }
            SoundOp::SetSpatial { request, spatial } => {
                t.kind = "SetSpatial".into();
                t.request = Some(request.to_string());
                t.detail = format!("{spatial:?}");
            }
            SoundOp::SetGain { request, gain_db, ramp_ms, .. } => {
                t.kind = "SetGain".into();
                t.request = Some(request.to_string());
                t.detail = format!("{gain_db} dB over {ramp_ms} ms");
            }
            SoundOp::CrossfadeHaloCePitch { request, outgoing } => {
                t.kind = "CrossfadeHaloCePitch".into();
                t.request = Some(request.to_string());
                t.detail = format!("from {outgoing}");
            }
            SoundOp::RestartHalo2BodyFade { request, at, fade_ms } => {
                t.kind = "RestartHalo2BodyFade".into();
                t.request = Some(request.to_string());
                t.at = Some(at.as_ticks());
                t.detail = format!("fade {fade_ms} ms");
            }
            SoundOp::Release { request, at, fade_ms } => {
                t.kind = "Release".into();
                t.request = Some(request.to_string());
                t.at = Some(at.as_ticks());
                t.detail = format!("fade {fade_ms} ms");
            }
            SoundOp::Cancel { request, fade_ms } => {
                t.kind = "Cancel".into();
                t.request = Some(request.to_string());
                t.detail = format!("fade {fade_ms} ms");
            }
            SoundOp::CancelUnstarted { request } => {
                t.kind = "CancelUnstarted".into();
                t.request = Some(request.to_string());
            }
            SoundOp::StopOwner { owner, fade_ms } => {
                t.kind = "StopOwner".into();
                t.role = Some(owner.to_string());
                t.detail = format!("fade {fade_ms} ms");
            }
            SoundOp::SetEnvironment { room } => {
                t.kind = "SetEnvironment".into();
                t.detail = room.as_ref().map_or_else(|| "dry".to_owned(), |r| format!("{r:?}"));
            }
            SoundOp::SetRooms { slots } => {
                t.kind = "SetRooms".into();
                t.detail = format!("{slots:?}");
            }
            SoundOp::SetAuxSends { owner, sends } => {
                t.kind = "SetAuxSends".into();
                t.role = owner.as_ref().map(ToString::to_string);
                t.detail = format!("{sends:?}");
            }
            SoundOp::SetPlayerWetScalar { scalar } => {
                t.kind = "SetPlayerWetScalar".into();
                t.detail = format!("{scalar}");
            }
            SoundOp::SetRadioCombo { owner, on } => {
                t.kind = "SetRadioCombo".into();
                t.role = Some(owner.to_string());
                t.detail = format!("{on}");
            }
            SoundOp::SetTransmissionFilters { filters } => {
                t.kind = "SetTransmissionFilters".into();
                t.detail = format!(
                    "obstruction {} Hz / {} dB, occlusion {} Hz / {} dB",
                    filters.obstruction.cutoff_hz, filters.obstruction.gain_db, filters.occlusion.cutoff_hz, filters.occlusion.gain_db
                );
            }
            SoundOp::SetBusGain { bus, gain_db, ramp_ms } => {
                t.kind = "SetBusGain".into();
                t.detail = format!("{bus:?} {gain_db} dB over {ramp_ms} ms");
            }
            SoundOp::SetPaused { paused, fade_ms } => {
                t.kind = "SetPaused".into();
                t.detail = format!("{paused} fade {fade_ms} ms");
            }
            SoundOp::PostEvent { request, role, at, event_id, event_name, voice, external } => {
                t.kind = "PostEvent".into();
                t.request = Some(request.to_string());
                t.role = Some(role.to_string());
                t.at = Some(at.as_ticks());
                let external = external.as_ref().map_or_else(String::new, |e| format!(" external cookie {} codec {} file {} (variant {} `{}`)", e.cookie, e.codec, e.file_id, e.variant, e.voice_path));
                t.detail = format!("event {event_id} `{event_name}` {voice:?}{external}");
            }
            SoundOp::ExpireWwiseRetry { retry, fallback, at } => {
                t.kind = "ExpireWwiseRetry".into();
                t.request = Some(retry.to_string());
                t.at = Some(at.as_ticks());
                if let Some(fallback) = fallback {
                    t.detail = format!("conditional fallback {fallback}");
                }
            }
            SoundOp::SetSwitch { owner, group, value } => {
                t.kind = "SetSwitch".into();
                t.role = Some(owner.to_string());
                t.detail = format!("group {group} = {value}");
            }
            SoundOp::SetState { group, value } => {
                t.kind = "SetState".into();
                t.detail = format!("group {group} = {value}");
            }
            SoundOp::SetGameParameter { owner, parameter, value, ramp_ms } => {
                t.kind = "SetGameParameter".into();
                t.role = owner.as_ref().map(ToString::to_string);
                t.detail = format!("parameter {parameter} = {value} over {ramp_ms} ms");
            }
            SoundOp::LoadBanks(request) => {
                t.kind = "LoadBanks".into();
                let banks = match &request.scope {
                    BankScope::All => "every bank".to_owned(),
                    BankScope::Demand { banks, unresolved } => format!("{}; {} unresolved", banks.join(", "), unresolved.len()),
                };
                t.detail = format!("{} ({}; {banks})", request.packages.display(), request.language.as_deref().unwrap_or("default language"));
            }
        }
        t
    }
}

/// One batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TraceBatch {
    pub world: String,
    pub epoch: u32,
    pub sequence: u64,
    pub from: u64,
    pub to: u64,
    pub tick_rate: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discontinuity: Option<String>,
    pub full: bool,
    pub ops: Vec<TraceOp>,
}

impl TraceBatch {
    pub fn of(batch: &SoundBatch) -> Self {
        TraceBatch {
            world: batch.world.to_string(),
            epoch: batch.epoch,
            sequence: batch.sequence,
            from: batch.from.0,
            to: batch.to.0,
            tick_rate: batch.tick_rate,
            discontinuity: batch.discontinuity.map(|d| format!("{d:?}")),
            full: batch.scope == BatchScope::Full,
            ops: batch.ops.iter().map(TraceOp::of).collect(),
        }
    }
}

/// One feedback record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TraceFeedback {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seqs: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

impl TraceFeedback {
    pub fn of(f: &PlaybackFeedback) -> Self {
        let mut t = TraceFeedback { request: f.request().map(|r| r.to_string()), ..TraceFeedback::default() };
        match f {
            PlaybackFeedback::Admitted { frame, .. } => {
                t.kind = "Admitted".into();
                t.frame = Some(*frame);
            }
            PlaybackFeedback::WwisePosted { frame, .. } => {
                t.kind = "WwisePosted".into();
                t.frame = Some(*frame);
            }
            PlaybackFeedback::Pending { media, .. } => {
                t.kind = "Pending".into();
                t.media = Some(media.to_string());
            }
            PlaybackFeedback::PieceSubmitted { generation, seq, frame, .. } => {
                t.kind = "PieceSubmitted".into();
                t.generation = Some(generation.0);
                t.seqs = vec![*seq];
                t.frame = Some(*frame);
            }
            PlaybackFeedback::PieceStarted { generation, seq, frame, .. } => {
                t.kind = "PieceStarted".into();
                t.generation = Some(generation.0);
                t.seqs = vec![*seq];
                t.frame = Some(*frame);
            }
            PlaybackFeedback::PieceConsumed { generation, seq, frame, .. } => {
                t.kind = "PieceConsumed".into();
                t.generation = Some(generation.0);
                t.seqs = vec![*seq];
                t.frame = Some(*frame);
            }
            PlaybackFeedback::Unplayed { generation, seqs, .. } => {
                t.kind = "Unplayed".into();
                t.generation = Some(generation.0);
                t.seqs.clone_from(seqs);
            }
            PlaybackFeedback::Starved { frame, .. } => {
                t.kind = "Starved".into();
                t.frame = Some(*frame);
            }
            PlaybackFeedback::Ended { reason, frame, .. } => {
                t.kind = "Ended".into();
                t.reason = Some(reason.label().to_owned());
                t.frame = Some(*frame);
            }
            PlaybackFeedback::ChunkMarker { generation, seq, chunk, frame, .. } => {
                t.kind = "ChunkMarker".into();
                t.generation = Some(generation.0);
                t.seqs = vec![*seq];
                t.frame = Some(*frame);
                t.detail = format!("marker chunk {chunk}");
            }
            PlaybackFeedback::ReachChunkProgress { generation, seq, chunk, count, next_can_transition, following, resync, frame, .. } => {
                t.kind = "ReachChunkProgress".into();
                t.generation = Some(generation.0);
                t.seqs = vec![*seq];
                t.frame = Some(*frame);
                t.detail = format!("chunk {chunk}/{count}, next chunk can transition: {next_can_transition}, following: {following:?}, resync: {resync}");
            }
            PlaybackFeedback::MediaReady { media, frames, channels, sample_rate } => {
                t.kind = "MediaReady".into();
                t.media = Some(media.to_string());
                t.detail = format!("{frames} frames, {channels} ch, {sample_rate} Hz");
            }
            PlaybackFeedback::MediaFailed { media, reason, detail } => {
                t.kind = "MediaFailed".into();
                t.media = Some(media.to_string());
                t.reason = Some(reason.label().to_owned());
                t.detail.clone_from(detail);
            }
        }
        t
    }
}

/// Measurements of rendered output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct OutputMeasure {
    pub frames: u64,
    pub channels: usize,
    pub peak: f32,
    pub rms: f32,
    /// FNV-1a of the samples quantized to 16-bit PCM, hex.
    pub pcm16_hash: String,
}

impl OutputMeasure {
    pub fn of(samples: &[f32], channels: usize) -> Self {
        let channels = channels.max(1);
        let mut peak = 0.0f32;
        let mut sum = 0.0f64;
        let mut h = StableHasher::default();
        for &s in samples {
            let v = if s.is_finite() { s } else { 0.0 };
            peak = peak.max(v.abs());
            sum += f64::from(v) * f64::from(v);
            let q = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            h.write(&q.to_le_bytes());
        }
        let rms = if samples.is_empty() { 0.0 } else { (sum / samples.len() as f64).sqrt() as f32 };
        OutputMeasure { frames: (samples.len() / channels) as u64, channels, peak, rms, pcm16_hash: format!("{:016x}", h.finish()) }
    }
}

/// A whole trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Trace {
    pub version: u32,
    /// What produced it (a fixture name, the CLI).
    pub fixture: String,
    pub config: TraceConfig,
    pub batches: Vec<TraceBatch>,
    pub feedback: Vec<TraceFeedback>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<OutputMeasure>,
}

impl Trace {
    pub fn new(fixture: &str, config: &SessionConfig) -> Self {
        Trace { version: TRACE_VERSION, fixture: fixture.to_owned(), config: TraceConfig::of(config), ..Trace::default() }
    }

    /// Record a batch (before submitting it).
    pub fn record_batch(&mut self, batch: &SoundBatch) {
        self.batches.push(TraceBatch::of(batch));
    }

    /// Record feedback in the order it was drained.
    pub fn record_feedback(&mut self, feedback: &[PlaybackFeedback]) {
        self.feedback.extend(feedback.iter().map(TraceFeedback::of));
    }

    /// Record the rendered output.
    pub fn measure(&mut self, samples: &[f32], channels: usize) {
        self.output = Some(OutputMeasure::of(samples, channels));
    }

    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(text: &str) -> serde_json::Result<Self> {
        serde_json::from_str(text)
    }
}

/// One difference between two traces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Difference {
    /// Where: `batches[3]`, `feedback[12]`, `output.pcm16_hash`.
    pub path: String,
    pub left: String,
    pub right: String,
}

fn json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

fn compare_lists<T: Serialize + PartialEq>(name: &str, a: &[T], b: &[T], out: &mut Vec<Difference>) {
    for i in 0..a.len().max(b.len()) {
        match (a.get(i), b.get(i)) {
            (Some(x), Some(y)) if x == y => {}
            (x, y) => out.push(Difference { path: format!("{name}[{i}]"), left: x.map(json).unwrap_or_default(), right: y.map(json).unwrap_or_default() }),
        }
    }
}

/// Where `a` and `b` differ: version, configuration, each batch, each
/// feedback record in order, and the output measurements (peak and RMS to
/// within 1e-6).
pub fn compare(a: &Trace, b: &Trace) -> Vec<Difference> {
    let mut out = Vec::new();
    if a.version != b.version {
        out.push(Difference { path: "version".into(), left: a.version.to_string(), right: b.version.to_string() });
    }
    if a.config != b.config {
        out.push(Difference { path: "config".into(), left: json(&a.config), right: json(&b.config) });
    }
    compare_lists("batches", &a.batches, &b.batches, &mut out);
    compare_lists("feedback", &a.feedback, &b.feedback, &mut out);
    match (&a.output, &b.output) {
        (Some(x), Some(y)) => {
            if x.frames != y.frames {
                out.push(Difference { path: "output.frames".into(), left: x.frames.to_string(), right: y.frames.to_string() });
            }
            if x.pcm16_hash != y.pcm16_hash {
                out.push(Difference { path: "output.pcm16_hash".into(), left: x.pcm16_hash.clone(), right: y.pcm16_hash.clone() });
            }
            if (x.peak - y.peak).abs() > 1e-6 {
                out.push(Difference { path: "output.peak".into(), left: x.peak.to_string(), right: y.peak.to_string() });
            }
            if (x.rms - y.rms).abs() > 1e-6 {
                out.push(Difference { path: "output.rms".into(), left: x.rms.to_string(), right: y.rms.to_string() });
            }
        }
        (None, None) => {}
        (x, y) => out.push(Difference { path: "output".into(), left: x.as_ref().map(json).unwrap_or_default(), right: y.as_ref().map(json).unwrap_or_default() }),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::sound::sound_commands::SilenceReason;
    use blam_sim::sound::sound_ids::{RequestId, WorldId};

    #[test]
    fn a_trace_round_trips_and_compares() {
        let mut t = Trace::new("unit", &SessionConfig::default());
        let mut batch = SoundBatch::new(WorldId::default());
        batch.push(SoundOp::Cancel { request: RequestId::default(), fade_ms: 10.0 });
        batch.push(SoundOp::CancelUnstarted { request: RequestId::default() });
        t.record_batch(&batch);
        t.record_feedback(&[PlaybackFeedback::Ended { request: RequestId::default(), reason: SilenceReason::Cancelled, frame: 7 }]);
        t.measure(&[0.0, 0.5, -0.5, 0.25], 2);
        let text = t.to_json().unwrap_or_default();
        let back = Trace::from_json(&text).unwrap_or_default();
        assert_eq!(back, t);
        assert_eq!(back.batches[0].ops[1].kind, "CancelUnstarted");
        assert!(compare(&t, &back).is_empty());
        let mut other = back;
        if let Some(f) = other.feedback.get_mut(0) {
            f.frame = Some(8);
        }
        other.measure(&[0.0, 0.5, -0.5, 0.5], 2);
        let diff = compare(&t, &other);
        assert!(diff.iter().any(|d| d.path == "feedback[0]"));
        assert!(diff.iter().any(|d| d.path == "output.pcm16_hash"));
    }
}
