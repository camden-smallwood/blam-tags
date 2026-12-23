//! The device side (spec §9 "Thread arrangement"): one render worker owns
//! the [`AudioSession`], takes batches through a bounded ordered channel,
//! renders blocks ahead into a single-producer, single-consumer ring, sends
//! feedback back, and publishes snapshots of the worlds somebody looks at, at
//! a lower rate. The device callback only calls [`AudioOutput::read`]: no
//! locks, no allocation, no waiting; an underrun is zero-filled and counted.
//!
//! With no world to play and no device that reads, the worker sleeps until it
//! is woken: every call that gives it something to do does that. With a world
//! it looks again after [`TransportConfig::idle_wait_ms`], since recordings and
//! banks arrive and retirements run out without a call.
//!
//! The ring is a fixed array of `AtomicU32` (the `f32` bits) with
//! monotonically increasing read and write counters: the producer publishes
//! with a release store of its counter, the consumer acquires it, so every
//! sample it reads was written before. No `unsafe`, no new dependency.
//!
//! Device recovery (spec §9 "Device recovery"): [`AudioControl::device_changed`]
//! bumps the endpoint generation; the next [`AudioOutput::read`] discards
//! what the ring held for the old endpoint, counts it and records where the
//! discard ended. Before it renders again the worker moves every persistent
//! source back by the discarded frames
//! ([`AudioSession::rewind_sources`]), so the new endpoint resumes from the
//! last position the old one consumed (h2-reset.md: track submitted and
//! consumed positions separately and resume deliberately). If the worker
//! already rendered past the discard (it raced the callback), the rewind
//! would repeat audio the device is about to play: it is skipped and
//! counted instead (the traced fallback).
//!
//! **Device-consumed mix frame** (ce-natural-retirement.md rule 4: keep
//! source exhaustion, device consumption and retirement distinct). The
//! session stamps `PieceConsumed` and `Ended` in render frames: the session
//! mix frame where the source ran out, up to the ring's latency before the
//! device plays it. Each rendered frame enters the ring exactly once, in
//! order, and a flush only advances the ring's read counter (the session's
//! timeline keeps counting forward through a recovery rewind:
//! [`AudioSession::rewind_sources`] moves sources, not the mix frame). So
//! the ring's write counter and the session mix frame differ by one offset,
//! which the worker publishes before each block it pushes
//! (`Counters::mix_origin`), and the callback turns its read counter into
//! [`DeviceProgress::consumed_mix_frame`] with one atomic load and store.
//! A host times a retirement by comparing `Ended.frame` with it
//! ([`DeviceProgress::consumed_through`]).
//!
//! **Output layout** (research `device-output.md` #8: render in the
//! endpoint's layout). The ring carries the session's layout (stereo, quad,
//! 5.1 or 7.1), and is sized for the widest. A host that opens an endpoint
//! with another channel count asks for its layout
//! ([`AudioControl::set_output_layout`]); before its next block the worker
//! switches the session ([`AudioSession::set_output_layout`]), moves
//! persistent sources back by the old layout's frames the callback has not
//! read (they are never played), and publishes the switch: the ring write
//! counter where the new layout's samples begin and their channel count,
//! before it writes any of them. The callback loads the write counter
//! first and the switch second, so a sample it may read is never of a
//! layout it has not adopted; on adopting it drops the old layout's unread
//! samples. While a requested layout is not yet adopted the callback plays
//! silence rather than mislabel channels. Frames are counted on both sides
//! (`Counters::read_frames`, the worker's own written frames), not derived
//! from the sample counters, so the consumed mix frame stays exact across
//! a switch.
//!
//! **Order.** A batch the worker took off its channel is never handed back
//! as `QueueFull`: when the session's own queue is full, the worker
//! services the session (taking its queued batches in) and submits again,
//! so batches apply in the order they were sent.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use blam_sim::sound::sound_commands::{PlaybackFeedback, SoundBatch};
use blam_sim::sound::sound_ids::WorldId;
use blam_tags::game::GameId;

use crate::diagnostics::SoundSnapshot;
use crate::mix::layout::OutputLayout;
use crate::session::{AudioSession, UnacceptedBatch, UnacceptedReason};
use crate::{BLOCK_FRAMES, MAX_MIX_CHANNELS};

/// A lock-free single-producer, single-consumer ring of `f32` samples.
#[derive(Debug)]
pub struct Ring {
    buffer: Box<[AtomicU32]>,
    /// Samples written / read since creation (wrapping).
    write: AtomicUsize,
    read: AtomicUsize,
}

impl Ring {
    /// A ring holding `capacity` samples.
    pub fn new(capacity: usize) -> Self {
        let buffer: Vec<AtomicU32> = (0..capacity.max(1)).map(|_| AtomicU32::new(0)).collect();
        Ring { buffer: buffer.into_boxed_slice(), write: AtomicUsize::new(0), read: AtomicUsize::new(0) }
    }

    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }

    /// Samples ready to read.
    pub fn available(&self) -> usize {
        let w = self.write.load(Ordering::Acquire);
        let r = self.read.load(Ordering::Acquire);
        w.wrapping_sub(r).min(self.capacity())
    }

    /// Samples that can be written.
    pub fn free(&self) -> usize {
        self.capacity() - self.available()
    }

    /// Producer only: write as much of `data` as fits; returns how much.
    pub fn push(&self, data: &[f32]) -> usize {
        let cap = self.capacity();
        let w = self.write.load(Ordering::Relaxed);
        let r = self.read.load(Ordering::Acquire);
        let free = cap - w.wrapping_sub(r).min(cap);
        let n = data.len().min(free);
        for (i, &v) in data.iter().take(n).enumerate() {
            if let Some(slot) = self.buffer.get(w.wrapping_add(i) % cap) {
                slot.store(v.to_bits(), Ordering::Relaxed);
            }
        }
        self.write.store(w.wrapping_add(n), Ordering::Release);
        n
    }

    /// Consumer only: read up to `out.len()` samples, a whole number of
    /// `align`-sample frames; returns how many.
    pub fn pop(&self, out: &mut [f32], align: usize) -> usize {
        let w = self.write.load(Ordering::Acquire);
        self.pop_until(out, align, w)
    }

    /// Consumer only: [`Self::pop`], reading nothing at or past write
    /// counter `limit` (a value of [`Self::written`] loaded earlier).
    pub fn pop_until(&self, out: &mut [f32], align: usize, limit: usize) -> usize {
        let cap = self.capacity();
        let align = align.max(1);
        let r = self.read.load(Ordering::Relaxed);
        let available = self.until(r, limit);
        let n = out.len().min(available) / align * align;
        for (i, o) in out.iter_mut().take(n).enumerate() {
            *o = self.buffer.get(r.wrapping_add(i) % cap).map_or(0.0, |s| f32::from_bits(s.load(Ordering::Relaxed)));
        }
        self.read.store(r.wrapping_add(n), Ordering::Release);
        n
    }

    /// Samples from read counter `r` up to write counter `limit`: none
    /// when `limit` is behind `r`, at most what is readable.
    fn until(&self, r: usize, limit: usize) -> usize {
        let cap = self.capacity();
        let w = self.write.load(Ordering::Acquire);
        let available = w.wrapping_sub(r).min(cap);
        let n = limit.wrapping_sub(r);
        if n > cap { 0 } else { n.min(available) }
    }

    /// Consumer only: drop what was written before write counter `limit`
    /// and not read yet; returns how much.
    pub fn discard_until(&self, limit: usize) -> usize {
        let r = self.read.load(Ordering::Relaxed);
        let n = self.until(r, limit);
        self.read.store(r.wrapping_add(n), Ordering::Release);
        n
    }

    /// Consumer only: drop everything readable; returns how much.
    pub fn discard(&self) -> usize {
        self.discard_at().0
    }

    /// Consumer only: drop everything readable; returns how much and the
    /// write counter the discard ended at (samples written before it were
    /// dropped; a push after it was not).
    pub fn discard_at(&self) -> (usize, usize) {
        let r = self.read.load(Ordering::Relaxed);
        let w = self.write.load(Ordering::Acquire);
        let n = w.wrapping_sub(r).min(self.capacity());
        self.read.store(r.wrapping_add(n), Ordering::Release);
        (n, w)
    }

    /// Samples written since creation (wrapping): the producer's position.
    pub fn written(&self) -> usize {
        self.write.load(Ordering::Acquire)
    }

    /// Samples read or discarded since creation (wrapping): the consumer's
    /// position.
    pub fn read_position(&self) -> usize {
        self.read.load(Ordering::Acquire)
    }
}

/// The render worker's limits.
#[derive(Debug, Clone)]
pub struct TransportConfig {
    pub block_frames: usize,
    /// Blocks kept ready ahead of the device (spec §9: two).
    pub ready_blocks: usize,
    /// Ring capacity in blocks (spec §9: four).
    pub capacity_blocks: usize,
    /// Batches the command channel holds before `submit` refuses.
    pub command_capacity: usize,
    /// How often snapshots are published.
    pub snapshot_interval_ms: u64,
    /// How long the worker sleeps when it has a world and nothing to render.
    pub idle_wait_ms: u64,
}

impl Default for TransportConfig {
    fn default() -> Self {
        TransportConfig { block_frames: BLOCK_FRAMES, ready_blocks: 2, capacity_blocks: 4, command_capacity: 256, snapshot_interval_ms: 100, idle_wait_ms: 2 }
    }
}

/// Counters shared by the worker, the callback and the control side.
#[derive(Debug, Default)]
struct Counters {
    consumed_frames: AtomicU64,
    underrun_frames: AtomicU64,
    underruns: AtomicU64,
    rendered_frames: AtomicU64,
    flushed_samples: AtomicU64,
    endpoint: AtomicU64,
    /// The last flush, for the worker's rewind: its frames and the ring's
    /// write counter where it ended, published together (`flush_serial`
    /// counts flushes; the worker compares it with the last it handled).
    last_flush_frames: AtomicU64,
    last_flush_write: AtomicU64,
    flush_serial: AtomicU64,
    /// Rewinds done, and flushes whose rewind was skipped because the worker
    /// had already rendered past the discard.
    rewinds: AtomicU64,
    rewinds_skipped: AtomicU64,
    /// The session mix frame of the ring's first frame (frames, wrapping):
    /// the `c`-th frame the ring ever received is mix frame
    /// `mix_origin + c`. The worker stores it (release) before each block's
    /// push, so a callback that acquired the block's samples sees it.
    mix_origin: AtomicU64,
    /// The session mix frame the device has consumed up to (exclusive): the
    /// mix frame of the next ring frame the callback will read. Stored by
    /// the callback after every read.
    consumed_mix_frame: AtomicU64,
    /// Frames the callback has read or discarded (the callback alone
    /// writes it): the consumed mix frame is `mix_origin + read_frames`.
    read_frames: AtomicU64,
    /// The channel count of the layout the control side asked for (0:
    /// none asked; [`AudioControl::set_output_layout`]).
    pending_channels: AtomicUsize,
    /// The last layout switch the worker published: the ring write counter
    /// where the new layout's samples begin and their channel count,
    /// stored before `switch_serial` is bumped (release).
    switch_serial: AtomicU64,
    switch_write: AtomicU64,
    switch_channels: AtomicUsize,
}

/// Device progress, as counted (spec §4.1 "Device": submitted and consumed
/// frames tracked separately).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceProgress {
    /// Frames the render worker put into the ring.
    pub rendered_frames: u64,
    /// Frames the callback took out.
    pub consumed_frames: u64,
    /// Frames the callback zero-filled, and how many reads came up short.
    pub underrun_frames: u64,
    pub underruns: u64,
    /// Samples discarded on endpoint changes.
    pub flushed_samples: u64,
    pub endpoint: u64,
    /// Endpoint changes after which persistent sources resumed from the
    /// consumed position, and those where that was not possible (the
    /// worker had rendered past the discard: the gap stays, traced).
    pub rewinds: u64,
    pub rewinds_skipped: u64,
    /// The session mix frame the device has consumed up to, exclusive: every
    /// rendered frame before it has been taken by the callback, or dropped
    /// by an endpoint flush (dropped frames are never played; the worker
    /// rewinds persistent sources instead, and the mix frame keeps counting
    /// forward). Starts at the session's frame when the worker was spawned.
    ///
    /// `PlaybackFeedback::Ended.frame` and `PieceConsumed.frame` are
    /// render-side: when the session's source ran out, up to the ring's
    /// latency before the device plays it. Halo CE retires a voice only when
    /// the device cursor crosses the stored end marker (ce-natural-retirement.md:
    /// `0x40E1B0` polls status `0x511FA0`/`0x510D30`, then retirement
    /// `0x40B7D0`; 66,150-frame ring, endpoint lap 2 frame 59,482, released
    /// at 59,483), so a host that times retirement compares `Ended.frame`
    /// with this ([`Self::consumed_through`]).
    pub consumed_mix_frame: u64,
}

impl DeviceProgress {
    /// The device has consumed every mix frame before `end` (an exclusive
    /// end such as `Ended.frame`; for `PieceConsumed.frame`, the piece's last
    /// frame, pass `frame + 1`). Monotonic consumption reaching the exclusive
    /// end, so equality and ring wrap cannot add a silent lap
    /// (ce-natural-retirement.md rules 2 and 4: CE's own status check misses
    /// the crossing when the last refill cursor equals the endpoint and keeps
    /// the buffer one more lap; that quirk is not copied).
    pub fn consumed_through(&self, end: u64) -> bool {
        self.consumed_mix_frame >= end
    }
}

enum Command {
    Submit(SoundBatch),
    Retire { world: WorldId, fade_ms: f32 },
    /// Bank or package files changed on disk.
    BanksChanged { files: Vec<PathBuf> },
    /// A world's title ([`AudioSession::set_world_game`]).
    SetWorldGame { world: WorldId, game: GameId },
    Shutdown,
}

/// The device callback's handle. See [`AudioOutput::read`].
#[derive(Debug)]
pub struct AudioOutput {
    ring: Arc<Ring>,
    counters: Arc<Counters>,
    seen_endpoint: AtomicU64,
    worker: Thread,
    /// The channel count of the layout the ring's readable samples are in
    /// (adopted from the worker's switches).
    channels: AtomicUsize,
    /// The last layout switch adopted (`Counters::switch_serial`).
    seen_switch: AtomicU64,
}

impl AudioOutput {
    /// Fill `out` (interleaved in [`Self::channels`]) from the ring:
    /// callback-safe (no locks, no allocation, no waiting). Missing frames
    /// are zero-filled and counted as an underrun. Returns the samples taken
    /// from the ring. Give it a whole number of frames: a remainder is
    /// zero-filled.
    pub fn read(&self, out: &mut [f32]) -> usize {
        // The write counter first, the switch second: a switch published
        // before any of the samples up to `written` is seen here.
        let written = self.ring.written();
        let serial = self.counters.switch_serial.load(Ordering::Acquire);
        let mut ch = self.channels.load(Ordering::Relaxed).max(1);
        if serial != self.seen_switch.load(Ordering::Relaxed) {
            // The old layout's unread samples are never played (the worker
            // already moved persistent sources back by them).
            let at = usize::try_from(self.counters.switch_write.load(Ordering::Relaxed)).unwrap_or(usize::MAX);
            let skipped = self.ring.discard_until(at);
            self.counters.flushed_samples.fetch_add(skipped as u64, Ordering::Relaxed);
            self.counters.read_frames.fetch_add((skipped / ch) as u64, Ordering::Relaxed);
            ch = self.counters.switch_channels.load(Ordering::Relaxed).clamp(1, MAX_MIX_CHANNELS);
            self.channels.store(ch, Ordering::Relaxed);
            self.seen_switch.store(serial, Ordering::Relaxed);
        }
        let endpoint = self.counters.endpoint.load(Ordering::Acquire);
        if endpoint != self.seen_endpoint.load(Ordering::Relaxed) {
            // Old-endpoint blocks are not played on the new one; the worker
            // rewinds its persistent sources by what was dropped.
            let flushed = self.ring.discard_until(written);
            let frames = (flushed / ch) as u64;
            self.counters.flushed_samples.fetch_add(flushed as u64, Ordering::Relaxed);
            self.counters.read_frames.fetch_add(frames, Ordering::Relaxed);
            self.counters.last_flush_frames.store(frames, Ordering::Relaxed);
            self.counters.last_flush_write.store(written as u64, Ordering::Relaxed);
            self.counters.flush_serial.fetch_add(1, Ordering::Release);
            self.seen_endpoint.store(endpoint, Ordering::Relaxed);
        }
        // A layout asked for and not yet switched to: silence rather than
        // the old layout's samples under the new layout's channels.
        let pending = self.counters.pending_channels.load(Ordering::Acquire);
        let n = if pending != 0 && pending != ch { 0 } else { self.ring.pop_until(out, ch, written) };
        if let Some(rest) = out.get_mut(n..) {
            rest.fill(0.0);
        }
        let frames = (n / ch) as u64;
        self.counters.consumed_frames.fetch_add(frames, Ordering::Relaxed);
        let read_frames = self.counters.read_frames.fetch_add(frames, Ordering::Relaxed) + frames;
        // The device-consumed mix frame: the frames read or flushed mapped
        // through the worker's published origin.
        let origin = self.counters.mix_origin.load(Ordering::Acquire);
        self.counters.consumed_mix_frame.store(origin.wrapping_add(read_frames), Ordering::Release);
        if n < out.len() {
            self.counters.underruns.fetch_add(1, Ordering::Relaxed);
            self.counters.underrun_frames.fetch_add(((out.len() - n) / ch) as u64, Ordering::Relaxed);
        }
        // Wake the worker to refill (unpark only sets a flag).
        self.worker.unpark();
        n
    }

    /// Frames ready in the ring.
    pub fn ready_frames(&self) -> usize {
        self.ring.available() / self.channels()
    }

    /// Interleaved channels per frame [`Self::read`] fills now (the layout
    /// last adopted).
    pub fn channels(&self) -> usize {
        self.channels.load(Ordering::Relaxed).max(1)
    }

    /// The layout [`Self::read`] fills now.
    pub fn layout(&self) -> OutputLayout {
        OutputLayout::from_channels(self.channels()).unwrap_or_default()
    }
}

/// How long a world's snapshots are made after somebody last asked for one.
const SNAPSHOT_WANTED: Duration = Duration::from_secs(1);

/// A world somebody asked the snapshot of.
struct Watched {
    asked: Instant,
    /// The last one published; `None` before the first and once the session
    /// has no such world.
    snapshot: Option<SoundSnapshot>,
}

type Snapshots = Arc<Mutex<HashMap<WorldId, Watched>>>;

/// The control owner's handle to the render worker.
pub struct AudioControl {
    commands: SyncSender<Command>,
    /// Teardown and changed files: unbounded, so the control side never
    /// waits for room (spec §9 "guaranteed teardown capacity"; research
    /// `callback-races.md`: keep waits off the render and UI threads). The
    /// worker carries it out after the batch channel, so a retirement follows
    /// the batches sent before it.
    teardown: Sender<Command>,
    feedback: Receiver<PlaybackFeedback>,
    returned: Receiver<UnacceptedBatch>,
    snapshots: Snapshots,
    counters: Arc<Counters>,
    worker: Option<JoinHandle<AudioSession>>,
}

impl AudioControl {
    fn wake(&self) {
        if let Some(w) = &self.worker {
            w.thread().unpark();
        }
    }

    /// Send a batch to the worker. A full or closed channel hands it back.
    /// A batch the session itself refuses comes back through
    /// [`Self::take_returned`].
    pub fn submit(&self, batch: SoundBatch) -> Result<(), UnacceptedBatch> {
        let result = match self.commands.try_send(Command::Submit(batch)) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(Command::Submit(batch))) => Err(UnacceptedBatch { batch, reason: UnacceptedReason::QueueFull }),
            Err(TrySendError::Disconnected(Command::Submit(batch))) => Err(UnacceptedBatch { batch, reason: UnacceptedReason::Closed }),
            Err(_) => Ok(()),
        };
        self.wake();
        result
    }

    /// Retire a world. Teardown is never dropped and never waits: it goes
    /// through its own unbounded lane (spec §9 "guaranteed teardown
    /// capacity"). `false` only when the worker has stopped.
    pub fn retire_world(&self, world: WorldId, fade_ms: f32) -> bool {
        let sent = self.teardown.send(Command::Retire { world, fade_ms }).is_ok();
        self.wake();
        sent
    }

    /// These bank or package files changed on disk; empty: any may have
    /// ([`AudioSession::banks_changed`]). Tell the library first
    /// ([`MediaLibrary::files_changed`](crate::media::MediaLibrary::files_changed)),
    /// so that what the session asks for again comes from the new files. Goes
    /// through the teardown lane: never waits; `false` only when the worker has
    /// stopped.
    pub fn banks_changed(&self, files: Vec<PathBuf>) -> bool {
        let sent = self.teardown.send(Command::BanksChanged { files }).is_ok();
        self.wake();
        sent
    }

    /// Feedback the worker reported, in order.
    pub fn drain_feedback(&self, out: &mut Vec<PlaybackFeedback>) {
        out.extend(self.feedback.try_iter());
    }

    /// Batches the session refused after they were sent.
    pub fn take_returned(&self, out: &mut Vec<UnacceptedBatch>) {
        out.extend(self.returned.try_iter());
    }

    /// The latest published snapshot of `world`. They are made while somebody
    /// asks for them: the first call has none yet, and one that follows within
    /// a second gets one that is at most
    /// [`TransportConfig::snapshot_interval_ms`] old.
    pub fn snapshot(&self, world: WorldId) -> Option<SoundSnapshot> {
        let asked = Instant::now();
        let mut snapshots = self.snapshots.lock().ok()?;
        let watched = snapshots.entry(world).or_insert(Watched { asked, snapshot: None });
        watched.asked = asked;
        watched.snapshot.clone()
    }

    /// Name a world's title ([`AudioSession::set_world_game`]): Halo CE's
    /// start cadence, the per-title reverb mapping and master ramp. Goes
    /// through the batch lane, so it applies before the batches sent after
    /// it; `false` when the channel is full or the worker has stopped.
    pub fn set_world_game(&self, world: WorldId, game: GameId) -> bool {
        // Through the unbounded lane would reorder it after later batches;
        // the batch lane keeps it in order.
        let sent = self.commands.try_send(Command::SetWorldGame { world, game }).is_ok();
        self.wake();
        sent
    }

    /// Render in `layout` from the worker's next block (research
    /// `device-output.md` #8: the endpoint's layout, from its channel
    /// count: [`OutputLayout::for_endpoint_channels`]). The callback plays
    /// silence until the worker has switched, then reads the new layout
    /// (module documentation, "Output layout"). Call it when a stream with
    /// another channel count is opened, with [`Self::device_changed`] when
    /// it replaces another endpoint. Never waits.
    pub fn set_output_layout(&self, layout: OutputLayout) {
        self.counters.pending_channels.store(layout.channels(), Ordering::Release);
        self.wake();
    }

    /// The output device changed: bump the endpoint generation. Returns the
    /// new generation.
    pub fn device_changed(&self) -> u64 {
        let g = self.counters.endpoint.fetch_add(1, Ordering::AcqRel) + 1;
        self.wake();
        g
    }

    pub fn progress(&self) -> DeviceProgress {
        let c = &self.counters;
        DeviceProgress {
            rendered_frames: c.rendered_frames.load(Ordering::Relaxed),
            consumed_frames: c.consumed_frames.load(Ordering::Relaxed),
            underrun_frames: c.underrun_frames.load(Ordering::Relaxed),
            underruns: c.underruns.load(Ordering::Relaxed),
            flushed_samples: c.flushed_samples.load(Ordering::Relaxed),
            endpoint: c.endpoint.load(Ordering::Relaxed),
            rewinds: c.rewinds.load(Ordering::Relaxed),
            rewinds_skipped: c.rewinds_skipped.load(Ordering::Relaxed),
            consumed_mix_frame: c.consumed_mix_frame.load(Ordering::Acquire),
        }
    }

    /// Stop the worker and take the session back.
    pub fn shutdown(mut self) -> Option<AudioSession> {
        let _ = self.teardown.send(Command::Shutdown);
        self.wake();
        self.worker.take().and_then(|w| w.join().ok())
    }
}

impl Drop for AudioControl {
    fn drop(&mut self) {
        if let Some(w) = self.worker.take() {
            let _ = self.teardown.send(Command::Shutdown);
            w.thread().unpark();
            let _ = w.join();
        }
    }
}

struct Worker {
    session: AudioSession,
    config: TransportConfig,
    commands: Receiver<Command>,
    teardown: Receiver<Command>,
    feedback: Sender<PlaybackFeedback>,
    returned: Sender<UnacceptedBatch>,
    snapshots: Snapshots,
    ring: Arc<Ring>,
    counters: Arc<Counters>,
    started: Instant,
    /// The last flush the worker handled (`Counters::flush_serial`).
    flushes_seen: u64,
    /// The channel count it renders (the session's layout).
    channels: usize,
    /// Frames it pushed into the ring.
    frames_written: u64,
}

impl Worker {
    fn now_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Resume persistent sources from the consumed position after a flush:
    /// rewind by the flushed frames when nothing was rendered after the
    /// discard, else skip (the device is about to play what came after, a
    /// rewind would repeat it).
    fn recover(&mut self) {
        let serial = self.counters.flush_serial.load(Ordering::Acquire);
        if serial != self.flushes_seen {
            self.flushes_seen = serial;
            let frames = self.counters.last_flush_frames.load(Ordering::Relaxed);
            let at = self.counters.last_flush_write.load(Ordering::Relaxed);
            if frames > 0 {
                if self.ring.written() as u64 == at {
                    self.session.rewind_sources(frames);
                    self.counters.rewinds.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.counters.rewinds_skipped.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        self.switch_layout();
    }

    /// Switch to the layout the control side asked for, if it differs: the
    /// session mixes onto it from the next block, persistent sources move
    /// back by the old layout's frames still unread (the callback drops
    /// them on adopting the switch, so they are never played), and the
    /// switch is published before any new-layout sample is written.
    fn switch_layout(&mut self) {
        let want = self.counters.pending_channels.load(Ordering::Acquire);
        if want == 0 || want == self.channels {
            return;
        }
        let Some(layout) = OutputLayout::from_channels(want) else { return };
        let written = self.ring.written();
        let unread = written.wrapping_sub(self.ring.read_position()).min(self.ring.capacity()) / self.channels.max(1);
        self.session.set_output_layout(layout);
        if unread > 0 && self.session.rewind_sources(unread as u64) > 0 {
            self.counters.rewinds.fetch_add(1, Ordering::Relaxed);
        }
        self.channels = want;
        self.counters.switch_write.store(written as u64, Ordering::Relaxed);
        self.counters.switch_channels.store(want, Ordering::Relaxed);
        self.counters.switch_serial.fetch_add(1, Ordering::Release);
    }

    /// Render one block into the ring: recover from a flush and switch
    /// layout first, then publish the ring-to-mix-frame origin for this
    /// block (the block's first mix frame is the next frame the ring
    /// receives), then render and push. `scratch` is trimmed to whole frames
    /// of the layout; the caller checked the ring has room for it.
    fn render_block(&mut self, scratch: &mut [f32]) {
        self.recover();
        let ch = self.channels.max(1);
        let n = scratch.len() / ch * ch;
        let Some(scratch) = scratch.get_mut(..n) else { return };
        self.counters.mix_origin.store(self.session.frame().wrapping_sub(self.frames_written), Ordering::Release);
        self.session.render_into(scratch);
        let pushed = self.ring.push(scratch);
        let frames = (pushed / ch) as u64;
        self.frames_written = self.frames_written.wrapping_add(frames);
        self.counters.rendered_frames.fetch_add(frames, Ordering::Relaxed);
    }

    fn run(mut self) -> AudioSession {
        let block_frames = self.config.block_frames.max(1);
        let ready_blocks = self.config.ready_blocks.max(1);
        let mut scratch = vec![0.0f32; block_frames * MAX_MIX_CHANNELS];
        let mut feedback = Vec::new();
        let interval = Duration::from_millis(self.config.snapshot_interval_ms.max(1));
        let mut last_snapshot: Option<Instant> = None;
        loop {
            // Teardown is taken off first and carried out last: whatever was
            // sent before a retirement is in the other channel by then, so the
            // retirement follows it.
            let teardown: Vec<Command> = self.teardown.try_iter().collect();
            loop {
                match self.commands.try_recv() {
                    Ok(command) => {
                        if !self.carry_out(command) {
                            return self.session;
                        }
                    }
                    Err(TryRecvError::Disconnected) => return self.session,
                    Err(TryRecvError::Empty) => break,
                }
            }
            for command in teardown {
                if !self.carry_out(command) {
                    return self.session;
                }
            }
            let now_ms = self.now_ms();
            self.session.service(now_ms);
            let mut rendered = false;
            loop {
                self.recover();
                let block = block_frames * self.channels.max(1);
                if self.ring.available() >= ready_blocks * block || self.ring.free() < block {
                    break;
                }
                if let Some(s) = scratch.get_mut(..block) {
                    self.render_block(s);
                }
                rendered = true;
                self.session.service(now_ms);
            }
            self.session.drain_feedback(&mut feedback);
            for f in feedback.drain(..) {
                let _ = self.feedback.send(f);
            }
            if last_snapshot.is_none_or(|t| t.elapsed() >= interval) {
                self.publish();
                last_snapshot = Some(Instant::now());
            }
            if rendered {
                continue;
            }
            if self.session.worlds().is_empty() {
                // Nobody will come by later to say that the last one is gone.
                self.publish();
                thread::park();
            } else {
                thread::park_timeout(Duration::from_millis(self.config.idle_wait_ms.max(1)));
            }
        }
    }

    /// Carry out one command; `false` to stop.
    fn carry_out(&mut self, command: Command) -> bool {
        match command {
            Command::Submit(batch) => {
                // Taken off the channel: it is the worker's to deliver in
                // order. A full session queue is serviced (its batches taken
                // in) and the batch submitted again; only a refusal that is
                // the batch's own (stale, retired) goes back.
                let result = match self.session.submit(batch) {
                    Err(UnacceptedBatch { batch, reason: UnacceptedReason::QueueFull }) => {
                        let now_ms = self.now_ms();
                        self.session.service(now_ms);
                        self.session.submit(batch)
                    }
                    other => other,
                };
                if let Err(refused) = result {
                    let _ = self.returned.send(refused);
                }
            }
            Command::SetWorldGame { world, game } => self.session.set_world_game(world, game),
            Command::Retire { world, fade_ms } => self.session.retire_world(world, fade_ms),
            Command::BanksChanged { files } => self.session.banks_changed(&files),
            Command::Shutdown => return false,
        }
        true
    }

    /// Make the snapshots somebody asked for lately, outside the lock: whoever
    /// asks never waits for them.
    fn publish(&self) {
        let watched: Vec<WorldId> = match self.snapshots.lock() {
            Ok(mut snapshots) => {
                snapshots.retain(|_, watched| watched.asked.elapsed() < SNAPSHOT_WANTED);
                snapshots.keys().copied().collect()
            }
            Err(_) => return,
        };
        let mut fresh: Vec<(WorldId, Option<SoundSnapshot>)> = watched.into_iter().map(|world| (world, self.session.snapshot(world))).collect();
        if let Ok(mut snapshots) = self.snapshots.lock() {
            for (world, snapshot) in &mut fresh {
                if let Some(watched) = snapshots.get_mut(&*world) {
                    std::mem::swap(&mut watched.snapshot, snapshot);
                }
            }
        }
    }
}

/// Start the render worker with `session`. The control handle submits and
/// collects; the output handle is the device callback's.
///
/// The ring holds the configured blocks of the widest layout, so a layout
/// change never reallocates it; it starts in the session's layout.
pub fn spawn_render_thread(session: AudioSession, config: TransportConfig) -> (AudioControl, AudioOutput) {
    let block = config.block_frames.max(1) * MAX_MIX_CHANNELS;
    let ring = Arc::new(Ring::new(config.capacity_blocks.max(config.ready_blocks.max(1) + 1) * block));
    let channels = session.output_layout().channels();
    let counters = Arc::new(Counters::default());
    counters.pending_channels.store(channels, Ordering::Relaxed);
    // Nothing rendered yet: ring counter 0 is the session's current frame.
    counters.mix_origin.store(session.frame(), Ordering::Relaxed);
    counters.consumed_mix_frame.store(session.frame(), Ordering::Relaxed);
    let snapshots = Snapshots::default();
    let (command_tx, command_rx) = mpsc::sync_channel(config.command_capacity.max(1));
    let (teardown_tx, teardown_rx) = mpsc::channel();
    let (feedback_tx, feedback_rx) = mpsc::channel();
    let (returned_tx, returned_rx) = mpsc::channel();
    let worker = Worker { session, config, commands: command_rx, teardown: teardown_rx, feedback: feedback_tx, returned: returned_tx, snapshots: Arc::clone(&snapshots), ring: Arc::clone(&ring), counters: Arc::clone(&counters), started: Instant::now(), flushes_seen: 0, channels, frames_written: 0 };
    let handle = thread::spawn(move || worker.run());
    let output = AudioOutput { ring, counters: Arc::clone(&counters), seen_endpoint: AtomicU64::new(0), worker: handle.thread().clone(), channels: AtomicUsize::new(channels), seen_switch: AtomicU64::new(0) };
    let control = AudioControl { commands: command_tx, teardown: teardown_tx, feedback: feedback_rx, returned: returned_rx, snapshots, counters, worker: Some(handle) };
    (control, output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MIX_CHANNELS;

    #[test]
    fn the_ring_wraps_around_in_order() {
        let ring = Ring::new(8);
        assert_eq!(ring.push(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 6);
        let mut out = [0.0f32; 4];
        assert_eq!(ring.pop(&mut out, 1), 4);
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);
        // Six more: two fit after the end, four wrap to the start.
        assert_eq!(ring.push(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]), 6);
        assert_eq!(ring.available(), 8);
        assert_eq!(ring.free(), 0);
        let mut all = [0.0f32; 10];
        assert_eq!(ring.pop(&mut all, 2), 8);
        assert_eq!(&all[..8], &[5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        // Many laps keep the order.
        let mut next = 0.0f32;
        let mut expect = 0.0f32;
        for _ in 0..100 {
            let chunk: Vec<f32> = (0..5).map(|_| {
                next += 1.0;
                next
            }).collect();
            assert_eq!(ring.push(&chunk), 5);
            let mut got = [0.0f32; 5];
            assert_eq!(ring.pop(&mut got, 1), 5);
            for v in got {
                expect += 1.0;
                assert_eq!(v, expect);
            }
        }
    }

    #[test]
    fn a_short_read_is_zero_filled_and_counted() {
        let ring = Arc::new(Ring::new(16));
        ring.push(&[0.5; 4]);
        let counters = Arc::new(Counters::default());
        let output = AudioOutput { ring, counters: Arc::clone(&counters), seen_endpoint: AtomicU64::new(0), worker: thread::current(), channels: AtomicUsize::new(2), seen_switch: AtomicU64::new(0) };
        let mut out = [1.0f32; 8];
        assert_eq!(output.read(&mut out), 4);
        assert_eq!(out, [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(counters.consumed_frames.load(Ordering::Relaxed), 2);
        assert_eq!(counters.underrun_frames.load(Ordering::Relaxed), 2);
        assert_eq!(counters.underruns.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn an_endpoint_change_flushes_old_blocks() {
        let ring = Arc::new(Ring::new(16));
        ring.push(&[0.5; 8]);
        let counters = Arc::new(Counters::default());
        let output = AudioOutput { ring, counters: Arc::clone(&counters), seen_endpoint: AtomicU64::new(0), worker: thread::current(), channels: AtomicUsize::new(2), seen_switch: AtomicU64::new(0) };
        counters.endpoint.fetch_add(1, Ordering::AcqRel);
        let mut out = [1.0f32; 4];
        assert_eq!(output.read(&mut out), 0);
        assert_eq!(out, [0.0; 4]);
        assert_eq!(counters.flushed_samples.load(Ordering::Relaxed), 8);
    }

    /// A flush records where it ended, so the worker can tell whether it
    /// rendered past it.
    #[test]
    fn a_flush_records_its_end() {
        let ring = Arc::new(Ring::new(16));
        ring.push(&[0.5; 6]);
        let counters = Arc::new(Counters::default());
        let output = AudioOutput { ring: Arc::clone(&ring), counters: Arc::clone(&counters), seen_endpoint: AtomicU64::new(0), worker: thread::current(), channels: AtomicUsize::new(2), seen_switch: AtomicU64::new(0) };
        counters.endpoint.fetch_add(1, Ordering::AcqRel);
        let mut out = [0.0f32; 2];
        output.read(&mut out);
        assert_eq!(counters.last_flush_frames.load(Ordering::Relaxed), 3);
        assert_eq!(counters.last_flush_write.load(Ordering::Relaxed), 6);
        assert_eq!(counters.flush_serial.load(Ordering::Relaxed), 1);
        assert_eq!(ring.written(), 6);
    }

    /// The worker rewinds persistent sources by a flush it has not rendered
    /// past, and skips (counting) one it has.
    #[test]
    fn the_worker_rewinds_only_an_unrendered_flush() {
        let session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let ring = Arc::new(Ring::new(64));
        let counters = Arc::new(Counters::default());
        let (_ctx, crx) = mpsc::sync_channel(1);
        let (_ttx, trx) = mpsc::channel();
        let (ftx, _frx) = mpsc::channel();
        let (rtx, _rrx) = mpsc::channel();
        let mut worker = Worker { session, config: TransportConfig::default(), commands: crx, teardown: trx, feedback: ftx, returned: rtx, snapshots: Snapshots::default(), ring: Arc::clone(&ring), counters: Arc::clone(&counters), started: Instant::now(), flushes_seen: 0, channels: 2, frames_written: 0 };
        ring.push(&[0.0; 8]);
        let (n, at) = ring.discard_at();
        counters.last_flush_frames.store((n / 2) as u64, Ordering::Relaxed);
        counters.last_flush_write.store(at as u64, Ordering::Relaxed);
        counters.flush_serial.fetch_add(1, Ordering::Release);
        worker.recover();
        assert_eq!(counters.rewinds.load(Ordering::Relaxed), 1);
        // Handled once.
        worker.recover();
        assert_eq!(counters.rewinds.load(Ordering::Relaxed), 1);
        // A second flush, then a block rendered before the worker noticed.
        ring.push(&[0.0; 8]);
        let (n, at) = ring.discard_at();
        counters.last_flush_frames.store((n / 2) as u64, Ordering::Relaxed);
        counters.last_flush_write.store(at as u64, Ordering::Relaxed);
        counters.flush_serial.fetch_add(1, Ordering::Release);
        ring.push(&[0.0; 4]);
        worker.recover();
        assert_eq!(counters.rewinds.load(Ordering::Relaxed), 1);
        assert_eq!(counters.rewinds_skipped.load(Ordering::Relaxed), 1);
    }

    /// A batch the worker took is never handed back as `QueueFull`: with a
    /// session queue of one, every one of many batches is taken in, in
    /// order, and none comes back.
    #[test]
    fn the_worker_never_returns_queue_full() {
        let config = crate::session::SessionConfig { max_pending_batches: 1, ..crate::session::SessionConfig::default() };
        let session = AudioSession::new(config, crate::media::MediaService::deterministic());
        let (_ctx, crx) = mpsc::sync_channel(1);
        let (_ttx, trx) = mpsc::channel();
        let (ftx, _frx) = mpsc::channel();
        let (rtx, rrx) = mpsc::channel();
        let ring = Arc::new(Ring::new(64));
        let mut worker = Worker { session, config: TransportConfig::default(), commands: crx, teardown: trx, feedback: ftx, returned: rtx, snapshots: Snapshots::default(), ring, counters: Arc::new(Counters::default()), started: Instant::now(), flushes_seen: 0, channels: 2, frames_written: 0 };
        let world = WorldId { slot: 1, generation: 0 };
        for sequence in 1..=32u64 {
            let mut batch = SoundBatch::new(world);
            batch.sequence = sequence;
            batch.from = blam_sim::game::world_clock::Tick(sequence);
            batch.to = blam_sim::game::world_clock::Tick(sequence + 1);
            assert!(worker.carry_out(Command::Submit(batch)));
        }
        assert_eq!(rrx.try_iter().count(), 0);
        assert!(worker.session.pending_batches() <= 1);
        // A stale batch is still the caller's.
        let mut stale = SoundBatch::new(world);
        stale.sequence = 3;
        assert!(worker.carry_out(Command::Submit(stale)));
        assert!(rrx.try_iter().any(|r| r.reason == UnacceptedReason::Stale));
    }

    /// Retiring and naming changed files never wait, even with the batch
    /// channel full.
    #[test]
    fn teardown_does_not_wait_for_a_full_channel() {
        let session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let config = TransportConfig { command_capacity: 1, ..TransportConfig::default() };
        let (control, _output) = spawn_render_thread(session, config);
        let world = WorldId { slot: 1, generation: 0 };
        // More teardown than the batch channel holds: none blocks.
        for _ in 0..64 {
            assert!(control.retire_world(world, 0.0));
            assert!(control.banks_changed(vec![PathBuf::from("fmod/pc/sfx.fsb")]));
        }
        assert!(control.shutdown().is_some());
    }

    /// A worker with nothing to play sleeps without a timeout; whatever gives
    /// it something to do wakes it.
    #[test]
    fn a_sleeping_worker_is_woken_by_every_command() {
        let session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let (control, output) = spawn_render_thread(session, TransportConfig { idle_wait_ms: 3_600_000, ..TransportConfig::default() });
        let world = WorldId { slot: 1, generation: 0 };
        let mut out = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
        // It has filled the ring and sleeps, or is about to.
        for _ in 0..8 {
            while output.ready_frames() < 2 * BLOCK_FRAMES {
                thread::yield_now();
            }
            assert_eq!(output.read(&mut out), out.len());
        }
        assert!(control.banks_changed(Vec::new()));
        assert!(control.set_world_game(world, GameId::HaloCe));
        assert!(control.retire_world(world, 0.0));
        let session = control.shutdown().expect("the worker ran to its end");
        assert!(session.worlds().is_empty());
    }

    /// Only a world somebody asks for has its snapshot made.
    #[test]
    fn snapshots_are_made_for_who_asks() {
        let session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let (_ctx, crx) = mpsc::sync_channel(1);
        let (_ttx, trx) = mpsc::channel();
        let (ftx, _frx) = mpsc::channel();
        let (rtx, _rrx) = mpsc::channel();
        let mut worker = Worker { session, config: TransportConfig::default(), commands: crx, teardown: trx, feedback: ftx, returned: rtx, snapshots: Snapshots::default(), ring: Arc::new(Ring::new(64)), counters: Arc::new(Counters::default()), started: Instant::now(), flushes_seen: 0, channels: 2, frames_written: 0 };
        let (seen, unseen) = (WorldId { slot: 1, generation: 0 }, WorldId { slot: 2, generation: 0 });
        worker.session.set_world_game(seen, GameId::HaloCe);
        worker.session.set_world_game(unseen, GameId::HaloCe);
        worker.publish();
        assert!(worker.snapshots.lock().unwrap().is_empty());
        worker.snapshots.lock().unwrap().insert(seen, Watched { asked: Instant::now(), snapshot: None });
        worker.publish();
        let published = |worker: &Worker, world: WorldId| worker.snapshots.lock().unwrap().get(&world).is_some_and(|watched| watched.snapshot.is_some());
        assert!(published(&worker, seen));
        assert!(!published(&worker, unseen));
        // Nor is it there any longer when the world is gone.
        worker.session.retire_world(seen, 0.0);
        worker.publish();
        assert!(!published(&worker, seen));
    }

    /// The callback maps its read counter to the session mix frame through
    /// the origin the worker publishes per block, from a nonzero session
    /// frame, across a flush (which only advances the read counter) and a
    /// short push (the next block's origin shifts by the frames that never
    /// entered the ring).
    #[test]
    fn the_callback_reports_the_consumed_mix_frame() {
        let ring = Arc::new(Ring::new(32));
        let counters = Arc::new(Counters::default());
        let output = AudioOutput { ring: Arc::clone(&ring), counters: Arc::clone(&counters), seen_endpoint: AtomicU64::new(0), worker: thread::current(), channels: AtomicUsize::new(2), seen_switch: AtomicU64::new(0) };
        let consumed = || counters.consumed_mix_frame.load(Ordering::Relaxed);
        // A block of 4 frames whose first mix frame is 1000.
        counters.mix_origin.store(1000u64.wrapping_sub((ring.written() / MIX_CHANNELS) as u64), Ordering::Release);
        ring.push(&[0.0; 8]);
        let mut out = [0.0f32; 4];
        output.read(&mut out);
        assert_eq!(consumed(), 1002);
        // An endpoint flush drops frames 1002..1004: the device is past
        // them (never played).
        counters.endpoint.fetch_add(1, Ordering::AcqRel);
        output.read(&mut out);
        assert_eq!(consumed(), 1004);
        // The next block starts at mix frame 1004 at ring frame 4.
        counters.mix_origin.store(1004u64.wrapping_sub((ring.written() / MIX_CHANNELS) as u64), Ordering::Release);
        ring.push(&[0.0; 8]);
        output.read(&mut out);
        assert_eq!(consumed(), 1006);
        // An underrun consumes nothing more.
        let mut long = [0.0f32; 16];
        output.read(&mut long);
        assert_eq!(consumed(), 1008);
        output.read(&mut long);
        assert_eq!(consumed(), 1008);
        // Frames 1008..1010 never entered the ring; the next block's origin
        // says where mix frame 1010 landed.
        counters.mix_origin.store(1010u64.wrapping_sub((ring.written() / MIX_CHANNELS) as u64), Ordering::Release);
        ring.push(&[0.0; 4]);
        output.read(&mut out);
        assert_eq!(consumed(), 1012);
        let progress = DeviceProgress { consumed_mix_frame: consumed(), ..DeviceProgress::default() };
        assert!(progress.consumed_through(1012));
        assert!(!progress.consumed_through(1013));
    }

    /// Through the worker: blocks rendered from the session map to their
    /// mix frames, a recovery rewind moves sources but not the mix frame,
    /// so after a flush the next block still maps exactly.
    #[test]
    fn the_worker_publishes_the_mix_frame_across_a_rewind() {
        let session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let ring = Arc::new(Ring::new(64));
        let counters = Arc::new(Counters::default());
        let (_ctx, crx) = mpsc::sync_channel(1);
        let (_ttx, trx) = mpsc::channel();
        let (ftx, _frx) = mpsc::channel();
        let (rtx, _rrx) = mpsc::channel();
        let mut worker = Worker { session, config: TransportConfig::default(), commands: crx, teardown: trx, feedback: ftx, returned: rtx, snapshots: Snapshots::default(), ring: Arc::clone(&ring), counters: Arc::clone(&counters), started: Instant::now(), flushes_seen: 0, channels: 2, frames_written: 0 };
        let output = AudioOutput { ring: Arc::clone(&ring), counters: Arc::clone(&counters), seen_endpoint: AtomicU64::new(0), worker: thread::current(), channels: AtomicUsize::new(2), seen_switch: AtomicU64::new(0) };
        let mut scratch = [0.0f32; 4 * MIX_CHANNELS];
        worker.render_block(&mut scratch);
        worker.render_block(&mut scratch);
        assert_eq!(worker.session.frame(), 8);
        let mut out = [0.0f32; 2 * MIX_CHANNELS];
        output.read(&mut out);
        assert_eq!(counters.consumed_mix_frame.load(Ordering::Relaxed), 2);
        // Endpoint change: frames 2..8 are flushed; the worker rewinds.
        counters.endpoint.fetch_add(1, Ordering::AcqRel);
        output.read(&mut out);
        assert_eq!(counters.consumed_mix_frame.load(Ordering::Relaxed), 8);
        worker.render_block(&mut scratch);
        assert_eq!(counters.rewinds.load(Ordering::Relaxed), 1);
        assert_eq!(worker.session.frame(), 12);
        let mut block = [0.0f32; 4 * MIX_CHANNELS];
        output.read(&mut block);
        assert_eq!(counters.consumed_mix_frame.load(Ordering::Relaxed), 12);
        assert_eq!(counters.rendered_frames.load(Ordering::Relaxed), 12);
    }

    /// device-output.md #8: a layout asked for mid-run. The callback plays
    /// silence until the worker switches; the worker switches the session
    /// and publishes where the new layout begins; the callback drops the
    /// old layout's unread frames, adopts the new channel count, and the
    /// consumed mix frame stays exact.
    #[test]
    fn a_layout_switch_reaches_the_callback_in_order() {
        let session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let ring = Arc::new(Ring::new(256));
        let counters = Arc::new(Counters::default());
        counters.pending_channels.store(2, Ordering::Relaxed);
        let (_ctx, crx) = mpsc::sync_channel(1);
        let (_ttx, trx) = mpsc::channel();
        let (ftx, _frx) = mpsc::channel();
        let (rtx, _rrx) = mpsc::channel();
        let mut worker = Worker { session, config: TransportConfig::default(), commands: crx, teardown: trx, feedback: ftx, returned: rtx, snapshots: Snapshots::default(), ring: Arc::clone(&ring), counters: Arc::clone(&counters), started: Instant::now(), flushes_seen: 0, channels: 2, frames_written: 0 };
        let output = AudioOutput { ring: Arc::clone(&ring), counters: Arc::clone(&counters), seen_endpoint: AtomicU64::new(0), worker: thread::current(), channels: AtomicUsize::new(2), seen_switch: AtomicU64::new(0) };
        let consumed = || counters.consumed_mix_frame.load(Ordering::Relaxed);
        let mut scratch = [0.0f32; 4 * MAX_MIX_CHANNELS];
        // Four stereo frames (mix 0..4); the device takes two.
        worker.render_block(&mut scratch[..8]);
        let mut stereo = [0.0f32; 4];
        assert_eq!(output.read(&mut stereo), 4);
        assert_eq!(consumed(), 2);
        // A quad endpoint: silence until the worker has switched.
        let control_layout = OutputLayout::Quad;
        counters.pending_channels.store(control_layout.channels(), Ordering::Release);
        let mut quad = [1.0f32; 8];
        assert_eq!(output.read(&mut quad), 0);
        assert!(quad.iter().all(|&v| v == 0.0));
        assert_eq!(consumed(), 2);
        // The worker switches, then renders four quad frames (mix 4..8).
        worker.render_block(&mut scratch[..16]);
        assert_eq!(worker.session.output_layout(), OutputLayout::Quad);
        assert_eq!(counters.switch_serial.load(Ordering::Relaxed), 1);
        assert_eq!(worker.session.frame(), 8);
        // The two unread stereo frames are dropped, the quad ones read.
        assert_eq!(output.read(&mut quad), 8);
        assert_eq!(output.channels(), 4);
        assert_eq!(output.layout(), OutputLayout::Quad);
        assert_eq!(counters.flushed_samples.load(Ordering::Relaxed), 4);
        assert_eq!(consumed(), 6);
        assert_eq!(output.read(&mut quad), 8);
        assert_eq!(consumed(), 8);
    }

    /// The ring's bounded reads and discards stop at the given write
    /// counter.
    #[test]
    fn bounded_reads_stop_at_the_limit() {
        let ring = Ring::new(16);
        ring.push(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let limit = ring.written();
        ring.push(&[7.0, 8.0]);
        assert_eq!(ring.discard_until(2), 2);
        let mut out = [0.0f32; 8];
        assert_eq!(ring.pop_until(&mut out, 2, limit), 4);
        assert_eq!(&out[..4], &[3.0, 4.0, 5.0, 6.0]);
        // A limit behind the read counter reads nothing.
        assert_eq!(ring.pop_until(&mut out, 1, 2), 0);
        assert_eq!(ring.discard_until(0), 0);
        assert_eq!(ring.pop(&mut out, 1), 2);
    }

    #[test]
    fn the_worker_renders_ahead_and_returns_the_session() {
        let session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let (control, output) = spawn_render_thread(session, TransportConfig::default());
        // Behavior, not timing: wait (bounded) until the worker filled the
        // two ready blocks.
        let deadline = Instant::now() + Duration::from_secs(10);
        while output.ready_frames() < 2 * BLOCK_FRAMES && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(output.ready_frames() >= 2 * BLOCK_FRAMES);
        let mut out = vec![1.0f32; BLOCK_FRAMES * MIX_CHANNELS];
        assert_eq!(output.read(&mut out), BLOCK_FRAMES * MIX_CHANNELS);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(control.progress().consumed_mix_frame, BLOCK_FRAMES as u64);
        let session = control.shutdown();
        assert!(session.is_some_and(|s| s.frame() >= 2 * BLOCK_FRAMES as u64));
    }

    /// Run with `cargo test --release -p blam-audio bench_primed_render_transport -- --ignored --nocapture`.
    /// Measures primed render/consume throughput, including the test driver's waits and checks.
    /// The synthetic clip is decoded in memory; this does not measure disk streaming or
    /// real-time underruns on a sound device.
    #[test]
    #[ignore = "opt-in render transport benchmark"]
    fn bench_primed_render_transport() {
        use blam_sim::game::world_clock::{Discontinuity, Tick, TickTime};
        use blam_sim::sound::sound_commands::{Piece, PieceKind, SoundOp, VoiceParams};
        use blam_sim::sound::sound_ids::{OwnerId, ProducerKind, QueueGeneration, RequestId, RoleId};
        use blam_sim::sound::sound_media::{MediaRef, PlannedMedia};

        use crate::MIX_RATE;

        const CLIP_SECONDS: u64 = 60;
        const BLOCKS_PER_PHASE: u64 = 512;

        let world = WorldId { slot: 1, generation: 0 };
        let tone = Arc::new(MediaRef::synthetic("transport bench tone", CLIP_SECONDS * u64::from(MIX_RATE), 1, MIX_RATE, 440.0));
        let piece = Piece {
            seq: 0,
            media: tone.id,
            kind: PieceKind::Loop,
            gain_db: 0.0,
            pitch_cents: 0.0,
            fade_in_ms: 0.0,
            overlap_ms: 0.0,
            start_frame: 0,
            choice: Default::default(),
        };
        let mut initial = SoundBatch::new(world);
        initial.sequence = 1;
        initial.from = Tick(60);
        initial.to = Tick(61);
        initial.push(SoundOp::RegisterMedia(PlannedMedia { media: tone, localized: None }));
        initial.push(SoundOp::Start {
            request: RequestId { world, serial: 1 },
            role: RoleId { owner: OwnerId { world, slot: 1, generation: 0 }, producer: ProducerKind::Attachment, ordinal: 0, part: 0 },
            at: TickTime::at(initial.from),
            voice: VoiceParams { persistent: true, ..VoiceParams::default() },
            generation: QueueGeneration(0),
            pieces: vec![piece],
        });
        let mut session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        assert!(session.submit(initial).is_ok());

        let config = TransportConfig::default();
        let block_frames = config.block_frames;
        let ready_samples = config.ready_blocks * block_frames * MIX_CHANNELS;
        let capacity_samples = config.capacity_blocks * block_frames * MAX_MIX_CHANNELS;
        let (control, output) = spawn_render_thread(session, config);
        assert_eq!(output.channels(), MIX_CHANNELS);
        assert_eq!(output.ring.capacity(), capacity_samples);
        let worker = control.worker.as_ref().expect("render worker");
        let prime = || {
            let started = Instant::now();
            loop {
                // This thread is the sole consumer, so the read position stays
                // fixed here. Check raw occupancy: available() clamps to capacity.
                let queued = output.ring.written().wrapping_sub(output.ring.read_position());
                assert!(queued <= capacity_samples);
                assert!(queued <= ready_samples);
                if queued == ready_samples {
                    break;
                }
                assert!(!worker.is_finished(), "render worker stopped before priming the ring");
                assert!(started.elapsed() < Duration::from_secs(10), "ring stalled at {queued}/{ready_samples} samples");
                thread::yield_now();
            }
        };
        let mut out = vec![0.0; block_frames * MIX_CHANNELS];
        // Keep startup, scheduled latency and the synthetic decode out of the timings.
        for _ in 0..8 {
            prime();
            assert_eq!(output.read(&mut out), out.len());
        }

        let measure = |label: &str, out: &mut [f32]| {
            let before = control.progress();
            let started = Instant::now();
            for _ in 0..BLOCKS_PER_PHASE {
                prime();
                assert_eq!(output.read(out), out.len());
                assert!(out.iter().all(|sample| sample.is_finite()));
                assert!(out.iter().any(|&sample| sample != 0.0), "{label}: expected sustained audio");
            }
            let elapsed = started.elapsed();
            let after = control.progress();
            let frames = after.consumed_frames - before.consumed_frames;
            let underruns = after.underruns - before.underruns;
            let underrun_frames = after.underrun_frames - before.underrun_frames;
            assert_eq!(frames, BLOCKS_PER_PHASE * block_frames as u64);
            assert_eq!((underruns, underrun_frames), (0, 0), "{label}");
            eprintln!("{label}: {frames} frames ({:.2} s of audio) in {elapsed:?}; {underruns} underruns, {underrun_frames} missing frames", frames as f64 / f64::from(MIX_RATE));
        };
        eprintln!("synthetic {CLIP_SECONDS} s mono clip; stereo ring primes to {ready_samples} samples (capacity {capacity_samples} sample slots at widest layout)");

        measure("steady", &mut out);
        let mut seek = SoundBatch::new(world);
        seek.sequence = 2;
        seek.to = Tick(1);
        seek.discontinuity = Some(Discontinuity::Seek);
        assert!(control.submit(seek).is_ok());
        measure("after seek submission", &mut out);

        prime();
        let before = control.progress();
        assert_eq!(control.device_changed(), before.endpoint + 1);
        // The callback discards through its sampled write position and cannot
        // read newer samples on this call, even if the worker refills immediately.
        assert_eq!(output.read(&mut out), 0);
        assert!(out.iter().all(|&sample| sample == 0.0));
        let reset = control.progress();
        assert_eq!(reset.flushed_samples - before.flushed_samples, ready_samples as u64);
        assert_eq!(reset.consumed_frames, before.consumed_frames);
        let underruns = reset.underruns - before.underruns;
        let underrun_frames = reset.underrun_frames - before.underrun_frames;
        assert_eq!((underruns, underrun_frames), (1, block_frames as u64));
        eprintln!("endpoint reset: flushed {} samples; {underruns} expected underrun, {underrun_frames} missing frames", reset.flushed_samples - before.flushed_samples);
        measure("after reset", &mut out);
        let recovered = control.progress();
        let rewinds = recovered.rewinds - before.rewinds;
        let skipped = recovered.rewinds_skipped - before.rewinds_skipped;
        assert_eq!(rewinds + skipped, 1);
        eprintln!("endpoint recovery: {rewinds} rewinds, {skipped} skipped rewinds");

        assert!(control.retire_world(world, 0.0));
        let session = control.shutdown().expect("the worker returned its session");
        assert!(session.worlds().is_empty());
        assert!(session.log().iter().any(|event| event.world == world && event.decision == "discontinuity: seek"));
    }
}
