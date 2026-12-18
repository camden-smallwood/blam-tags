//! The mixer (spec §8.2): each world mixes its voices into its own buses
//! and room, then through its master (pause and retirement fades) into the
//! session's output, in the session's [`layout::OutputLayout`] (stereo,
//! quad, 5.1 or 7.1).
//!
//! The buses, the bus mixers and the master carry the layout's channels;
//! the room sends stay stereo (each voice's send is the reference's stereo
//! mix, `pan::Route::send`), and the rooms return onto the layout's
//! speakers with their directional gains (`reverb::WorldReverb`).
//!
//! ```text
//! voice → direct ──────────────► bus (Scene, Ambience, Dialogue, Music, Audition)
//!       → wet send ─► bus gain ─► the world's room (reverb) ─┐
//!   Σ buses + room return ─► world master (pause × retire × master gain) ─► output
//! ```
//!
//! A Wwise world adds its bus mixers ([`inserts`]): a voice whose output
//! bus chain reaches a bus with effect slots renders into that bus's
//! submix (at its classic bus gain), the slots run, and the result joins
//! the next mixer up at the bus's output gain; the room returns join the
//! first mixer on the auxiliary return chain. The master bus's chain (H4:
//! ML1) runs on the pre-master mix, before the master gain.
//!
//! The master gain ([`WorldMix::set_master_gain`]) moves once per
//! 1,024-frame block; on Halo 4 along the measured submission shape
//! ([`master_ramp_fraction`]).
//!
//! Buses and rooms belong to a world: closing one world never touches
//! another's buses, room or master (spec §3.2 rule 5). A paused world ramps
//! to silence and then freezes: its voices and its room stop advancing and
//! keep their phase (spec §4.3 "Explicit scene pause").

pub mod bus;
pub mod inserts;
pub mod layout;
pub mod pan;
pub mod reverb;

use blam_sim::sound::sound_commands::Bus;
use blam_tags::game::GameId;

use bus::{BusGains, Ramp, bus_index};
use inserts::InsertGraph;
use layout::OutputLayout;
use reverb::WorldReverb;

/// Channels of a room send buffer: always stereo, whatever the layout.
pub const SEND_CHANNELS: usize = 2;

/// Frames one master gain change moves over (the Wwise output block).
pub const MASTER_RAMP_FRAMES: u64 = 1024;

/// How far a master gain change has moved `i` frames into its block.
/// Halo 4 (`control-pcm.md`, `verify_control_pcm.py`: the M10 master RTPC
/// fade matched the submitted float samples within 3.4e-6, where a straight
/// `i / 1024` missed by 0.01625): `(2·⌊i/4⌋ + i mod 4) / 1024`. The block
/// ends about halfway; the next block starts from the new value. Other
/// titles: a straight line, `i / 1024`.
pub fn master_ramp_fraction(game: Option<GameId>, i: u64) -> f32 {
    if i >= MASTER_RAMP_FRAMES {
        return 1.0;
    }
    match game {
        Some(GameId::Halo4) => (2 * (i / 4) + i % 4) as f32 / MASTER_RAMP_FRAMES as f32,
        _ => i as f32 / MASTER_RAMP_FRAMES as f32,
    }
}

/// The world's master gain: a change moves from the value it had over one
/// 1,024-frame block in the title's shape ([`master_ramp_fraction`]), then
/// holds the target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MasterGain {
    from: f32,
    to: f32,
    /// Frames since the change.
    elapsed: u64,
    game: Option<GameId>,
}

impl MasterGain {
    pub fn new(value: f32) -> Self {
        MasterGain { from: value, to: value, elapsed: MASTER_RAMP_FRAMES, game: None }
    }

    /// Move to `target` over the next block, from the value now.
    pub fn set(&mut self, target: f32) {
        let target = if target.is_finite() { target.max(0.0) } else { 0.0 };
        self.from = self.value();
        self.to = target;
        self.elapsed = 0;
    }

    pub fn target(&self) -> f32 {
        self.to
    }

    pub fn value(&self) -> f32 {
        self.value_after(0)
    }

    /// The value `n` frames from now.
    pub fn value_after(&self, n: u64) -> f32 {
        let f = master_ramp_fraction(self.game, self.elapsed.saturating_add(n));
        self.from + (self.to - self.from) * f
    }

    pub fn advance(&mut self, n: u64) {
        self.elapsed = self.elapsed.saturating_add(n).min(MASTER_RAMP_FRAMES);
        if self.elapsed >= MASTER_RAMP_FRAMES {
            self.from = self.to;
        }
    }
}

/// One world's mix state and scratch.
#[derive(Debug, Clone)]
pub struct WorldMix {
    pub buses: BusGains,
    /// `1` playing, `0` paused (ramped by `SetPaused`).
    pub pause: Ramp,
    /// `1` live, `0` retired (ramped by a retirement).
    pub retire: Ramp,
    pub reverb: WorldReverb,
    /// The master gain after the buses and the room (Wwise's master bus
    /// level; `1` for the classic titles).
    pub master_gain: MasterGain,
    /// The Wwise bus mixers with inserts and the master chain (empty for
    /// the classic titles): see [`inserts`].
    pub inserts: InsertGraph,
    /// The world's title (`None` until [`Self::set_game`]).
    game: Option<GameId>,
    /// The output layout the buses, mixers and master carry.
    layout: OutputLayout,
    /// Per bus, the direct buffer (the layout's channels) and the room
    /// send ([`SEND_CHANNELS`]).
    bus_buffers: [Vec<f32>; 5],
    send_buffers: [Vec<f32>; 5],
    send_sum: Vec<f32>,
    returned: Vec<f32>,
    /// The mix before the master stage (the master chain runs on it).
    premaster: Vec<f32>,
    /// The peak this world contributed in its last span (for meters).
    pub last_peak: f32,
}

impl WorldMix {
    /// Scratch for `frames`-frame spans (grown on demand by [`Self::ensure`]),
    /// on the stereo reference layout ([`Self::set_layout`] changes it).
    pub fn new(frames: usize) -> Self {
        let n = frames * crate::MIX_CHANNELS;
        WorldMix {
            layout: OutputLayout::Stereo,
            buses: BusGains::default(),
            pause: Ramp::new(1.0),
            retire: Ramp::new(1.0),
            reverb: WorldReverb::new(),
            master_gain: MasterGain::new(1.0),
            inserts: InsertGraph::default(),
            game: None,
            bus_buffers: std::array::from_fn(|_| vec![0.0; n]),
            send_buffers: std::array::from_fn(|_| vec![0.0; n]),
            send_sum: vec![0.0; n],
            returned: vec![0.0; n],
            premaster: vec![0.0; n],
            last_peak: 0.0,
        }
    }

    /// The world's title: its reverb parameter conversion and its master
    /// ramp shape follow it. Without a call the crate's own mapping and a
    /// straight master ramp apply.
    pub fn set_game(&mut self, game: GameId) {
        self.game = Some(game);
        self.reverb.set_game(game);
        self.master_gain.game = Some(game);
    }

    /// The world's title, once set.
    pub fn game(&self) -> Option<GameId> {
        self.game
    }

    /// Mix onto `layout` from the next span: the buses, the mixers and the
    /// master carry its channels, the rooms return onto its speakers. Call
    /// between spans (a device change); what the buffers held is dropped.
    pub fn set_layout(&mut self, layout: OutputLayout) {
        if layout == self.layout {
            return;
        }
        self.layout = layout;
        self.reverb.set_layout(layout);
        self.inserts.set_layout(layout);
        let frames = self.send_sum.len() / SEND_CHANNELS;
        let n = frames * layout.channels();
        for b in self.bus_buffers.iter_mut().chain([&mut self.returned, &mut self.premaster]) {
            b.clear();
            b.resize(n, 0.0);
        }
        self.inserts.ensure(frames);
    }

    /// The layout the world mixes onto.
    pub fn layout(&self) -> OutputLayout {
        self.layout
    }

    /// Interleaved channels of the direct buffers and the output.
    pub fn channels(&self) -> usize {
        self.layout.channels()
    }

    /// Change the master gain (linear) from its value now over the next
    /// 1,024 frames in the title's shape. Call it at the control tick, so
    /// the block lines up with the Wwise output block.
    pub fn set_master_gain(&mut self, gain: f32) {
        self.master_gain.set(gain);
    }

    /// Make room for spans of `frames` frames. Allocates only when a larger
    /// output block than any before arrives.
    pub fn ensure(&mut self, frames: usize) {
        let n = frames * self.channels();
        let ns = frames * SEND_CHANNELS;
        for b in self.bus_buffers.iter_mut().chain([&mut self.returned, &mut self.premaster]) {
            if b.len() < n {
                b.resize(n, 0.0);
            }
        }
        for b in self.send_buffers.iter_mut().chain(std::iter::once(&mut self.send_sum)) {
            if b.len() < ns {
                b.resize(ns, 0.0);
            }
        }
        self.inserts.ensure(frames);
    }

    /// Whether the world is paused and has finished fading: its voices and
    /// room do not advance.
    pub fn is_frozen(&self) -> bool {
        self.pause.target() == 0.0 && !self.pause.is_ramping()
    }

    /// Whether a retirement fade has finished.
    pub fn is_retired(&self) -> bool {
        self.retire.target() == 0.0 && !self.retire.is_ramping()
    }

    /// The master gain now.
    pub fn master(&self) -> f32 {
        self.pause.value() * self.retire.value() * self.master_gain.value()
    }

    /// Clear the scratch for a span of `frames` frames.
    pub fn begin_span(&mut self, frames: usize) {
        let n = frames * self.channels();
        let ns = frames * SEND_CHANNELS;
        for b in &mut self.bus_buffers {
            if let Some(s) = b.get_mut(..n) {
                s.fill(0.0);
            }
        }
        for b in &mut self.send_buffers {
            if let Some(s) = b.get_mut(..ns) {
                s.fill(0.0);
            }
        }
        self.inserts.begin_span(frames);
    }

    /// The scratch a Wwise voice routed to a mixer renders its direct path
    /// into, and the send buffer of `bus` (the room send keeps its classic
    /// bus); then [`Self::add_insert_input`].
    pub fn insert_scratch_and_send(&mut self, bus: Bus) -> (&mut [f32], &mut [f32]) {
        let i = bus_index(bus).min(4);
        let send = self.send_buffers.get_mut(i).map(Vec::as_mut_slice).unwrap_or_default();
        (self.inserts.scratch_mut(), send)
    }

    /// Move the scratch's `[offset, offset + len)` frames into mixer
    /// `node` at `bus`'s gain ramp (the classic bus gain applies before the
    /// bus's inserts, as it does to every voice on that bus).
    pub fn add_insert_input(&mut self, node: usize, bus: Bus, offset: usize, len: usize) {
        self.inserts.add_from_scratch(node, &self.buses, bus, offset, len);
    }

    /// The direct (the layout's channels) and send (stereo) buffers a voice
    /// on `bus` writes into for the current span.
    pub fn bus_and_send(&mut self, bus: Bus) -> (&mut [f32], &mut [f32]) {
        let i = bus_index(bus).min(4);
        let [b0, b1, b2, b3, b4] = &mut self.bus_buffers;
        let [s0, s1, s2, s3, s4] = &mut self.send_buffers;
        match i {
            0 => (b0.as_mut_slice(), s0.as_mut_slice()),
            1 => (b1.as_mut_slice(), s1.as_mut_slice()),
            2 => (b2.as_mut_slice(), s2.as_mut_slice()),
            3 => (b3.as_mut_slice(), s3.as_mut_slice()),
            _ => (b4.as_mut_slice(), s4.as_mut_slice()),
        }
    }

    /// Sum the span's buses and room return through the master into `out`
    /// (the span's slice of the output, interleaved in the layout), and move the
    /// ramps forward. A frozen world adds nothing and moves nothing. Returns
    /// the runaway resets of the room in this span.
    pub fn finish_span(&mut self, out: &mut [f32], frames: usize) -> u32 {
        if self.is_frozen() {
            self.last_peak = 0.0;
            return 0;
        }
        let ch = self.channels();
        let n = frames * ch;
        let ns = frames * SEND_CHANNELS;
        // Bus gains apply to the direct path and to the sends.
        if let Some(s) = self.send_sum.get_mut(..ns) {
            s.fill(0.0);
        }
        if let Some(p) = self.premaster.get_mut(..n) {
            p.fill(0.0);
        }
        for (b, ramp) in self.buses.ramps.iter().enumerate() {
            let (Some(direct), Some(send)) = (self.bus_buffers.get(b), self.send_buffers.get(b)) else { continue };
            for i in 0..frames {
                let g = ramp.value_after(i as u64);
                for c in 0..ch {
                    let k = i * ch + c;
                    if let Some(p) = self.premaster.get_mut(k) {
                        *p += direct.get(k).copied().unwrap_or(0.0) * g;
                    }
                }
                for c in 0..SEND_CHANNELS {
                    let k = i * SEND_CHANNELS + c;
                    if let Some(s) = self.send_sum.get_mut(k) {
                        *s += send.get(k).copied().unwrap_or(0.0) * g;
                    }
                }
            }
        }
        if let Some(r) = self.returned.get_mut(..n) {
            r.fill(0.0);
        }
        let resets = self.reverb.process(&self.send_sum, &mut self.returned, frames);
        // The room returns join the first mixer on the auxiliary return
        // chain (H4: bus `4220180592`'s EQ, effect-chains.md: dry and aux
        // inputs meet at the shared ancestor before its processing), else
        // the pre-master mix.
        match self.inserts.return_into() {
            Some(node) => self.inserts.add_input(node, &self.returned, frames),
            None => {
                for (p, r) in self.premaster.iter_mut().zip(&self.returned).take(n) {
                    *p += *r;
                }
            }
        }
        // Mixers, children first, then the master chain (ML1 before the
        // master gain: control-pcm.md, master-effects.md).
        if !self.inserts.is_empty()
            && let Some(p) = self.premaster.get_mut(..n)
        {
            self.inserts.process(p, frames);
        }
        let mut peak = 0.0f32;
        for i in 0..frames {
            let m = self.pause.value_after(i as u64) * self.retire.value_after(i as u64) * self.master_gain.value_after(i as u64);
            for c in 0..ch {
                let k = i * ch + c;
                if let Some(o) = out.get_mut(k) {
                    *o += self.premaster.get(k).copied().unwrap_or(0.0) * m;
                    peak = peak.max(o.abs());
                }
            }
        }
        for r in &mut self.buses.ramps {
            r.advance(frames as u64);
        }
        self.pause.advance(frames as u64);
        self.retire.advance(frames as u64);
        self.master_gain.advance(frames as u64);
        self.last_peak = peak;
        resets
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_paused_world_fades_then_freezes() {
        let mut mix = WorldMix::new(64);
        mix.pause.set(0.0, 32);
        assert!(!mix.is_frozen());
        mix.begin_span(64);
        {
            let (direct, _) = mix.bus_and_send(Bus::Scene);
            direct.fill(1.0);
        }
        let mut out = vec![0.0f32; 128];
        mix.finish_span(&mut out, 64);
        assert!(out[0] > 0.9);
        assert_eq!(out[127], 0.0);
        assert!(mix.is_frozen());
    }

    /// Halo 4's master shape (`control-pcm.md`): frames 0..8 take
    /// 0, 1, 2, 3, 2, 3, 4, 5 /1024; the block ends at 513/1024 and the
    /// next starts at the target. Other titles: a straight line.
    #[test]
    fn halo4_master_ramp_follows_the_measured_shape() {
        let f: Vec<f32> = (0..8).map(|i| master_ramp_fraction(Some(GameId::Halo4), i) * 1024.0).collect();
        assert_eq!(f, vec![0.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(master_ramp_fraction(Some(GameId::Halo4), 1023), 513.0 / 1024.0);
        assert_eq!(master_ramp_fraction(None, 512), 0.5);
        let mut mix = WorldMix::new(1024);
        mix.set_game(GameId::Halo4);
        mix.set_master_gain(0.5);
        mix.begin_span(1024);
        mix.bus_and_send(Bus::Scene).0.fill(1.0);
        let mut out = vec![0.0f32; 2048];
        mix.finish_span(&mut out, 1024);
        let want = |i: u64| 1.0 - 0.5 * master_ramp_fraction(Some(GameId::Halo4), i);
        for i in [0usize, 5, 6, 700, 1023] {
            assert!((out[i * 2] - want(i as u64)).abs() < 1e-6);
        }
        // The next block holds the target.
        assert_eq!(mix.master_gain.value(), 0.5);
        assert_eq!(mix.master(), 0.5);
    }

    /// A Wwise voice routed to a mixer: its scratch joins the mixer at the
    /// classic bus gain, the mixer at its output gain, then the master.
    #[test]
    fn a_mixer_input_takes_bus_mixer_and_master_gains() {
        let mut mix = WorldMix::new(8);
        let node = mix.inserts.add(7, inserts::InsertChain::default(), None);
        mix.ensure(8);
        mix.inserts.set_output_gain(node, 0.5);
        mix.buses.set(Bus::Dialogue, -6.0206, 0.0);
        mix.set_master_gain(1.0);
        mix.begin_span(8);
        {
            let (direct, send) = mix.insert_scratch_and_send(Bus::Dialogue);
            direct[..16].fill(1.0);
            assert_eq!(send.len(), 16);
        }
        mix.add_insert_input(node, Bus::Dialogue, 0, 8);
        let mut out = vec![0.0f32; 16];
        mix.finish_span(&mut out, 8);
        assert!(out.iter().all(|v| (v - 0.25).abs() < 1e-4), "{out:?}");
    }

    /// A 5.1 world's buses carry six channels to the output; its sends
    /// stay stereo.
    #[test]
    fn a_surround_world_mixes_its_layout_channels() {
        let mut mix = WorldMix::new(16);
        mix.set_layout(OutputLayout::Surround51);
        assert_eq!(mix.layout(), OutputLayout::Surround51);
        mix.ensure(16);
        mix.begin_span(16);
        {
            let (direct, send) = mix.bus_and_send(Bus::Scene);
            assert_eq!(direct.len(), 16 * 6);
            assert_eq!(send.len(), 16 * SEND_CHANNELS);
            for (k, v) in direct.iter_mut().enumerate() {
                *v = (k % 6) as f32;
            }
        }
        let mut out = vec![0.0f32; 16 * 6];
        mix.finish_span(&mut out, 16);
        for f in out.chunks(6) {
            assert_eq!(f, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        }
    }

    #[test]
    fn a_muted_bus_is_silent() {
        let mut mix = WorldMix::new(16);
        mix.buses.set(Bus::Music, -120.0, 0.0);
        mix.begin_span(16);
        mix.bus_and_send(Bus::Music).0.fill(1.0);
        let mut out = vec![0.0f32; 32];
        mix.finish_span(&mut out, 16);
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
