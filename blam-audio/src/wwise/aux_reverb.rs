//! The reverb an auxiliary bus runs: its RoomVerb or Matrix Reverb, as the
//! game's own code renders it ([`super::roomverb`], [`super::matrix_reverb`]),
//! in send mode (the plug-in's dry leg zeroed: wwise-dsp.md §2), on the
//! channel layout the game gives the bus: the output device's (stereo,
//! 5.1 or 7.1: [`ReturnLayout`]; mono for the research vectors). One
//! instance per auxiliary bus: the bus and its effect are shared by every
//! emitter sending into it.
//!
//! **Framing.** The game renders an auxiliary bus in the same buffers as its
//! voices; the session's spans are cut at its control and op times instead.
//! Matrix Reverb is computed one frame at a time (its kernels have no
//! chunk-dependent path), so it runs on any span with no delay. RoomVerb's
//! unit kernel, tone filters and early reflections work in four-sample
//! groups and 256-frame chunks whose boundaries change the rounding, so a
//! RoomVerb instance takes its input in whole 256-frame chunks
//! ([`roomverb::CHUNK`]) and returns each chunk once it is complete: its
//! return is [`AuxReverb::latency`] frames (5.3 ms at 48 kHz) later than the
//! game's. Within that delay the samples are the native's.
//!
//! **Parameter changes.** A running instance takes a new block
//! ([`AuxReverb::set_params`]) or one parameter by id
//! ([`AuxReverb::set_param`], the effect-RTPC path) and keeps its tail, as
//! the plug-in does: only what the change touches is rebuilt or
//! recomputed, at the next process call, and levels ramp (verified against
//! the native with changes between process calls, `reverb_tests.rs`).

use blam_tags::audio::wwise::hirc_records::fx_plugin;

use super::matrix_reverb::{MatrixReverb, MatrixReverbParams, ReturnLayout};
use super::roomverb::{self, RoomVerb, RoomVerbParams};

/// An auxiliary bus's reverb parameters, as its effect slot's block holds them.
#[derive(Debug, Clone, PartialEq)]
pub enum AuxReverbParams {
    Matrix(MatrixReverbParams),
    RoomVerb(RoomVerbParams),
}

impl AuxReverbParams {
    /// The parameters of a RoomVerb (`0x760003`) or Matrix Reverb
    /// (`0x730003`) block; `None` for any other plug-in or a short block.
    pub fn from_block(plugin_id: u32, block: &[u8]) -> Option<Self> {
        match plugin_id {
            fx_plugin::ROOMVERB => RoomVerbParams::parse(block).map(AuxReverbParams::RoomVerb),
            fx_plugin::MATRIX_REVERB => MatrixReverbParams::parse(block).map(AuxReverbParams::Matrix),
            _ => None,
        }
    }

    /// The plug-in's name.
    pub fn name(&self) -> &'static str {
        match self {
            AuxReverbParams::Matrix(_) => "Matrix Reverb",
            AuxReverbParams::RoomVerb(_) => "RoomVerb",
        }
    }
}

#[derive(Debug, Clone)]
enum Kernel {
    Matrix(Box<MatrixReverb>),
    Room {
        verb: Box<RoomVerb>,
        /// The chunk being filled (planar) and the last processed chunk.
        pending: Vec<f32>,
        ready: Vec<f32>,
        fill: usize,
    },
}

/// One auxiliary bus's running reverb.
#[derive(Debug, Clone)]
pub struct AuxReverb {
    params: AuxReverbParams,
    layout: ReturnLayout,
    kernel: Kernel,
    /// Planar scratch for a span (Matrix Reverb).
    planes: Vec<f32>,
}

impl AuxReverb {
    /// An instance in send mode on `layout` at `rate`. `None` when the
    /// native initialization would not produce one (a Matrix delay count
    /// other than 4, 8, 12 or 16; a RoomVerb with no unit or an
    /// out-of-range early-reflection pattern).
    pub fn new(params: &AuxReverbParams, rate: u32, layout: ReturnLayout) -> Option<Self> {
        let kernel = match params {
            AuxReverbParams::Matrix(p) => Kernel::Matrix(Box::new(MatrixReverb::new(p, rate, layout, true)?)),
            AuxReverbParams::RoomVerb(p) => {
                let n = roomverb::CHUNK * layout.channels();
                Kernel::Room { verb: Box::new(RoomVerb::new(p, rate, layout, true)?), pending: vec![0.0; n], ready: vec![0.0; n], fill: 0 }
            }
        };
        Some(AuxReverb { params: params.clone(), layout, kernel, planes: Vec::new() })
    }

    /// The block last loaded ([`Self::new`] or [`Self::set_params`]);
    /// single-parameter writes ([`Self::set_param`]) are on top of it.
    pub fn params(&self) -> &AuxReverbParams {
        &self.params
    }

    /// Load a new block into the running instance, as the plug-in's
    /// parameter object takes one (`0x14145B8A0`, `0x14142D450`). RoomVerb:
    /// the next process call rebuilds or recomputes only what differs and
    /// keeps the rest of the tail. Matrix Reverb: the block load sets the
    /// structural flag, so the next call rebuilds and resets the whole
    /// network (`0x14142D700` → `0x14142DC10`, `0x141438950`), as the
    /// plug-in does. `false` when `params` is the other plug-in: the caller
    /// needs a new instance.
    pub fn set_params(&mut self, params: &AuxReverbParams) -> bool {
        match (&mut self.kernel, params) {
            (Kernel::Matrix(m), AuxReverbParams::Matrix(p)) => m.set_params(p),
            (Kernel::Room { verb, .. }, AuxReverbParams::RoomVerb(p)) => verb.set_params(p),
            _ => return false,
        }
        self.params = params.clone();
        true
    }

    /// Write one plug-in parameter by id: the path an effect RTPC takes
    /// (`0x14145B200`, `0x14142D320`; [`RoomVerbParams::set_param`] and
    /// [`MatrixReverb::set_param`] list the ids). `value` is the four bytes
    /// handed to the plug-in (an RTPC's value is a float: its
    /// `f32::to_le_bytes`). A RoomVerb write applies from the next chunk
    /// the instance processes (see the module doc's framing).
    pub fn set_param(&mut self, id: u16, value: [u8; 4]) {
        match &mut self.kernel {
            Kernel::Matrix(m) => {
                m.set_param(id, value);
            }
            Kernel::Room { verb, .. } => {
                verb.set_param(id, value);
            }
        }
    }

    pub fn layout(&self) -> ReturnLayout {
        self.layout
    }

    /// Frames between an input frame and its return.
    pub fn latency(&self) -> usize {
        match self.kernel {
            Kernel::Matrix(_) => 0,
            Kernel::Room { .. } => roomverb::CHUNK,
        }
    }

    /// Clear the histories (the plug-in's reset).
    pub fn reset(&mut self) {
        match &mut self.kernel {
            Kernel::Matrix(m) => m.reset(),
            Kernel::Room { verb, pending, ready, fill } => {
                verb.reset();
                pending.fill(0.0);
                ready.fill(0.0);
                *fill = 0;
            }
        }
    }

    /// Run `frames` frames: `input(i, frame)` fills frame `i`'s planes (the
    /// layout's channels in pipeline order: [`ReturnLayout`]), and each
    /// returned frame is handed to `output(i, frame)`, the same planes.
    pub fn process(&mut self, frames: usize, mut input: impl FnMut(usize, &mut [f32]), mut output: impl FnMut(usize, &[f32])) {
        let channels = self.layout.channels();
        let mut frame = [0.0f32; 8];
        match &mut self.kernel {
            Kernel::Matrix(m) => {
                let need = frames * channels;
                if self.planes.len() < need {
                    self.planes.resize(need, 0.0);
                }
                let planes = &mut self.planes[..need];
                for i in 0..frames {
                    frame.fill(0.0);
                    input(i, &mut frame[..channels]);
                    for (c, &v) in frame.iter().enumerate().take(channels) {
                        planes[c * frames + i] = v;
                    }
                }
                m.process(planes, frames);
                for i in 0..frames {
                    for (c, v) in frame.iter_mut().enumerate().take(channels) {
                        *v = planes[c * frames + i];
                    }
                    output(i, &frame[..channels]);
                }
            }
            Kernel::Room { verb, pending, ready, fill } => {
                let chunk = roomverb::CHUNK;
                for i in 0..frames {
                    frame.fill(0.0);
                    input(i, &mut frame[..channels]);
                    for (c, &v) in frame.iter().enumerate().take(channels) {
                        pending[c * chunk + *fill] = v;
                    }
                    for (c, v) in frame.iter_mut().enumerate().take(channels) {
                        *v = ready[c * chunk + *fill];
                    }
                    output(i, &frame[..channels]);
                    *fill += 1;
                    if *fill == chunk {
                        verb.process(pending, chunk);
                        std::mem::swap(pending, ready);
                        *fill = 0;
                    }
                }
            }
        }
    }
}
