//! The ownership-test CLI (unified sound engine spec §11, "First pull
//! request" and phase 1): a headless run of the session with synthetic
//! media, no kit.
//!
//! World 1 has two placements of the same loop (requests A and B, each a
//! choice queue of three pieces: intro and two bodies); world 2 is a
//! standalone object playing the loop once more (request C). The CLI plays
//! the sound world's part with fixed choices (it draws nothing at random):
//! it tops each queue up on `PieceConsumed`, moves A, supersedes B's queue,
//! cancels B, sends stale records for B after it ended, releases A through
//! its outro, releases C and retires both worlds. It renders the mix to a
//! WAV, writes the replay trace beside it, prints the feedback and decision
//! logs, and checks that every request ended exactly once and that no clip
//! is still pinned.
//!
//! ```sh
//! cargo run -p blam-audio --example sound_cli -- /tmp/sound_cli.wav 5
//! ```
//!
//! A third argument picks the output layout (`stereo`, `quad`, `5.1`,
//! `7.1`; stereo by default); a surround WAV carries its speaker mask.

use std::collections::{BTreeMap, HashMap};
use std::process::ExitCode;
use std::sync::Arc;

use blam_audio::media::MediaService;
use blam_audio::offline::write_wav_layout;
use blam_audio::replay::Trace;
use blam_audio::session::{AudioSession, SessionConfig};
use blam_audio::{MIX_RATE, OutputLayout};
use blam_sim::game::world_clock::{Discontinuity, Tick, TickTime};
use blam_sim::sound::sound_commands::{Bus, Piece, PieceChoice, PieceKind, PlaybackFeedback, QueueMode, RoomParams, SoundBatch, SoundOp, VoiceParams, VoiceSpatial};
use blam_sim::sound::sound_ids::{MediaId, OwnerId, ProducerKind, QueueGeneration, RequestId, RoleId, WorldId};
use blam_sim::sound::sound_media::MediaRef;

const TICK_RATE: f32 = 60.0;
/// Mix frames a 60 Hz tick lasts.
const TICK_FRAMES: usize = (MIX_RATE / 60) as usize;

/// The CLI's stand-in for the sound world's controller of one request.
struct Track {
    request: RequestId,
    role: RoleId,
    generation: QueueGeneration,
    next_seq: u32,
    bodies: [MediaId; 2],
    next_body: usize,
    released: bool,
}

impl Track {
    fn piece(&mut self, media: MediaId, kind: PieceKind) -> Piece {
        let seq = self.next_seq;
        self.next_seq += 1;
        Piece { seq, media, kind, gain_db: -3.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: PieceChoice { pitch_range: 0, permutation: self.next_body as u16, note: "fixed alternation (CLI)".into() } }
    }

    fn body(&mut self) -> Piece {
        let media = self.bodies[self.next_body % 2];
        self.next_body += 1;
        self.piece(media, PieceKind::Loop)
    }

    fn start(&mut self, tick: u64, intro: MediaId, voice: VoiceParams) -> SoundOp {
        let pieces = vec![self.piece(intro, PieceKind::In), self.body(), self.body()];
        SoundOp::Start { request: self.request, role: self.role, at: TickTime::at(Tick(tick)), voice, generation: self.generation, pieces }
    }
}

fn role(world: WorldId, slot: u32) -> RoleId {
    RoleId { owner: OwnerId { world, slot, generation: 0 }, producer: ProducerKind::Attachment, ordinal: 0, part: 0 }
}

fn spatial(direction: [f32; 3], gain: f32) -> VoiceSpatial {
    VoiceSpatial { gain, direction, distance: 4.0, pitch_cents: 0.0, spatialized: true, wet: 0.25, occlusion: 0.0, obstruction: 0.0, facing: [0.0; 3], lfe: Default::default(), speakers: None }
}

fn room() -> RoomParams {
    RoomParams {
        environment: "synthetic\\small room".into(),
        room_db: -6.0,
        room_hf_db: -2.0,
        decay_time_s: 1.2,
        decay_hf_ratio: 0.7,
        reflections_db: -8.0,
        reflections_delay_s: 0.007,
        reverb_db: -3.0,
        reverb_delay_s: 0.011,
        diffusion: 100.0,
        density: 100.0,
        hf_reference_hz: 5000.0,
        transition_ms: 100.0,
    }
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "/tmp/sound_cli.wav".to_owned());
    let seconds: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(5).max(5);
    let layout = args.next().and_then(|s| OutputLayout::parse(&s)).unwrap_or_default();
    let channels = layout.channels();

    let w1 = WorldId { slot: 1, generation: 0 };
    let w2 = WorldId { slot: 2, generation: 0 };
    let config = SessionConfig { output_layout: layout, ..SessionConfig::default() };
    let mut trace = Trace::new("sound_cli", &config);
    let mut session = AudioSession::new(config, MediaService::deterministic());

    // Synthetic recordings: an intro at 44.1 kHz (resampled), two bodies,
    // an outro; a stereo set at 32 kHz for the standalone object.
    let intro = Arc::new(MediaRef::synthetic("loop\\in", 22_050, 1, 44_100, 220.0));
    let body_a = Arc::new(MediaRef::synthetic("loop\\body 0", 36_000, 1, 48_000, 330.0));
    let body_b = Arc::new(MediaRef::synthetic("loop\\body 1", 36_000, 1, 48_000, 440.0));
    let outro = Arc::new(MediaRef::synthetic("loop\\out", 24_000, 1, 48_000, 165.0));
    let s_intro = Arc::new(MediaRef::synthetic("standalone\\in", 16_000, 2, 32_000, 262.0));
    let s_body = Arc::new(MediaRef::synthetic("standalone\\body", 24_000, 2, 32_000, 392.0));

    let mut tracks: BTreeMap<RequestId, Track> = BTreeMap::new();
    let a = RequestId { world: w1, serial: 1 };
    let b = RequestId { world: w1, serial: 2 };
    let c = RequestId { world: w2, serial: 1 };
    tracks.insert(a, Track { request: a, role: role(w1, 1), generation: QueueGeneration(0), next_seq: 0, bodies: [body_a.id, body_b.id], next_body: 0, released: false });
    tracks.insert(b, Track { request: b, role: role(w1, 2), generation: QueueGeneration(0), next_seq: 0, bodies: [body_b.id, body_a.id], next_body: 0, released: false });
    tracks.insert(c, Track { request: c, role: role(w2, 1), generation: QueueGeneration(0), next_seq: 0, bodies: [s_body.id, s_body.id], next_body: 0, released: false });

    let total_ticks = seconds * 60;
    let mut sequence: HashMap<WorldId, u64> = HashMap::new();
    let mut retired_w2 = false;
    let mut feedback_log: Vec<PlaybackFeedback> = Vec::new();
    let mut pending_feedback: Vec<PlaybackFeedback> = Vec::new();
    let mut output: Vec<f32> = Vec::with_capacity(usize::try_from(total_ticks).unwrap_or(0) * TICK_FRAMES * channels);
    let mut block = vec![0.0f32; TICK_FRAMES * channels];

    for tick in 0..total_ticks {
        let mut ops: HashMap<WorldId, Vec<SoundOp>> = HashMap::new();
        let mut push = |w: WorldId, op: SoundOp| ops.entry(w).or_default().push(op);

        // The world reads last step's feedback: top up each live queue by
        // one body per consumed piece (and on a starve). Records for an old
        // generation or an ended request change nothing.
        for f in pending_feedback.drain(..) {
            let request = match &f {
                PlaybackFeedback::PieceConsumed { request, generation, .. } => tracks.get(request).filter(|t| t.generation == *generation).map(|t| t.request),
                PlaybackFeedback::Starved { request, .. } => Some(*request),
                _ => None,
            };
            if let Some(t) = request.and_then(|r| tracks.get_mut(&r))
                && !t.released
            {
                let piece = t.body();
                push(t.request.world, SoundOp::Queue { request: t.request, generation: t.generation, mode: QueueMode::Append, pieces: vec![piece] });
            }
        }

        match tick {
            0 => {
                for m in [&intro, &body_a, &body_b, &outro] {
                    push(w1, SoundOp::RegisterMedia(Arc::clone(m)));
                }
                for m in [&s_intro, &s_body] {
                    push(w2, SoundOp::RegisterMedia(Arc::clone(m)));
                }
                push(w1, SoundOp::SetEnvironment { room: Some(room()) });
                if let Some(t) = tracks.get_mut(&a) {
                    let op = t.start(0, intro.id, VoiceParams { persistent: true, spatial: spatial([1.0, 0.3, 0.0], 0.8), ..VoiceParams::default() });
                    push(w1, op);
                }
                if let Some(t) = tracks.get_mut(&c) {
                    let op = t.start(0, s_intro.id, VoiceParams { bus: Bus::Audition, persistent: true, spatial: VoiceSpatial { gain: 0.5, ..VoiceSpatial::default() }, ..VoiceParams::default() });
                    push(w2, op);
                }
            }
            3 => {
                // The second placement of the same loop starts 3 ticks later:
                // the same recordings, its own cursor.
                if let Some(t) = tracks.get_mut(&b) {
                    let op = t.start(3, intro.id, VoiceParams { persistent: true, spatial: spatial([1.0, -0.6, 0.0], 0.8), ..VoiceParams::default() });
                    push(w1, op);
                }
            }
            60 => {
                // Move A across to the left; B is untouched.
                push(w1, SoundOp::SetSpatial { request: a, spatial: spatial([0.0, 1.0, 0.0], 0.9) });
            }
            90 => {
                // Supersede B's queue: an interruption the world decided.
                if let Some(t) = tracks.get_mut(&b) {
                    t.generation = t.generation.next();
                    let piece = t.body();
                    push(w1, SoundOp::Queue { request: b, generation: t.generation, mode: QueueMode::Now { fade_ms: 50.0 }, pieces: vec![piece] });
                }
            }
            120 => {
                // Remove B (its owner deleted).
                if let Some(t) = tracks.get_mut(&b) {
                    t.released = true;
                }
                push(w1, SoundOp::Cancel { request: b, fade_ms: 100.0 });
            }
            150 => {
                // Release A through its outro: a new generation drops the
                // queued bodies.
                if let Some(t) = tracks.get_mut(&a) {
                    t.released = true;
                    t.generation = t.generation.next();
                    let out = t.piece(outro.id, PieceKind::Out);
                    push(w1, SoundOp::Queue { request: a, generation: t.generation, mode: QueueMode::AfterCurrent, pieces: vec![out] });
                    push(w1, SoundOp::Release { request: a, at: TickTime::at(Tick(150)), fade_ms: 0.0 });
                }
            }
            180 => {
                // Stale records: a queue for B (ended) and a repeated start
                // of A. Neither may resurrect anything.
                push(w1, SoundOp::Queue { request: b, generation: QueueGeneration(0), mode: QueueMode::Append, pieces: vec![Piece { seq: 99, media: body_a.id, kind: PieceKind::Loop, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: PieceChoice::default() }] });
                push(w1, SoundOp::Start { request: a, role: role(w1, 1), at: TickTime::at(Tick(180)), voice: VoiceParams::default(), generation: QueueGeneration(0), pieces: Vec::new() });
            }
            200 => {
                if let Some(t) = tracks.get_mut(&c) {
                    t.released = true;
                }
                push(w2, SoundOp::Release { request: c, at: TickTime::at(Tick(200)), fade_ms: 300.0 });
            }
            _ => {}
        }

        for (world, world_ops) in [(w1, ops.remove(&w1).unwrap_or_default()), (w2, ops.remove(&w2).unwrap_or_default())] {
            if world == w2 && retired_w2 {
                continue;
            }
            let seq = sequence.entry(world).or_insert(0);
            *seq += 1;
            let batch = SoundBatch { world, epoch: 0, sequence: *seq, from: Tick(tick), to: Tick(tick + 1), tick_rate: TICK_RATE, discontinuity: (tick == 0).then_some(Discontinuity::Start), scope: Default::default(), ops: world_ops };
            trace.record_batch(&batch);
            if let Err(refused) = session.submit(batch) {
                eprintln!("{refused}");
            }
        }
        if tick == 260 {
            session.retire_world(w2, 100.0);
            retired_w2 = true;
        }

        session.service(session.frame() * 1000 / u64::from(MIX_RATE));
        session.render_into(&mut block);
        output.extend_from_slice(&block);
        let mut fb = Vec::new();
        session.drain_feedback(&mut fb);
        trace.record_feedback(&fb);
        pending_feedback.extend(fb.iter().cloned());
        feedback_log.extend(fb);
    }

    // Close world 1 too and render its last span.
    session.retire_world(w1, 0.0);
    session.service(session.frame() * 1000 / u64::from(MIX_RATE));
    session.render_into(&mut block);
    output.extend_from_slice(&block);
    let mut fb = Vec::new();
    session.drain_feedback(&mut fb);
    trace.record_feedback(&fb);
    feedback_log.extend(fb);
    trace.measure(&output, channels);

    println!("feedback ({} records):", feedback_log.len());
    for f in &feedback_log {
        if !matches!(f, PlaybackFeedback::MediaReady { .. }) {
            println!("  {f:?}");
        }
    }
    println!("decisions:");
    for e in session.log().iter() {
        println!("  {}", e.describe());
    }

    let mut ok = true;
    for r in [a, b, c] {
        let ends: Vec<_> = feedback_log.iter().filter_map(|f| if let PlaybackFeedback::Ended { request, reason, .. } = f { (*request == r).then_some(reason.label()) } else { None }).collect();
        println!("{r}: ended {ends:?}");
        ok &= ends.len() == 1;
    }
    let stats = session.media().stats();
    println!("media: {stats:?}");
    println!("pins outstanding: {} ({})", stats.pinned, if stats.pinned == 0 { "ok" } else { "LEAK" });
    ok &= stats.pinned == 0;
    let extra = session.media().extra_unpins();
    println!("extra unpins: {extra} ({})", if extra == 0 { "ok" } else { "DOUBLE RELEASE" });
    ok &= extra == 0;

    match write_wav_layout(&path, &output, layout, MIX_RATE) {
        Ok(()) => println!("wrote {path} ({} frames, {})", output.len() / channels, layout.label()),
        Err(e) => {
            eprintln!("could not write {path}: {e}");
            ok = false;
        }
    }
    let trace_path = format!("{path}.trace.json");
    match trace.to_json().map_err(std::io::Error::other).and_then(|text| std::fs::write(&trace_path, text)) {
        Ok(()) => println!("wrote {trace_path}"),
        Err(e) => eprintln!("could not write {trace_path}: {e}"),
    }
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
