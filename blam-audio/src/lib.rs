//! The playback runtime of the unified sound engine (Baboon
//! `docs/unified-sound-engine.md`).
//!
//! `blam-sim`'s sound world decides what plays; this crate plays it. An
//! [`session::AudioSession`] takes [`blam_sim::sound::sound_commands::SoundBatch`]es,
//! maps their world times onto a monotonic mix-frame timeline, fetches and
//! decodes recordings through the [`media::MediaService`], plays each
//! request's queue of pieces gaplessly through [`voice`]s, mixes them
//! ([`mix`]) and reports [`blam_sim::sound::sound_commands::PlaybackFeedback`]
//! in order. It never draws a random number or chooses what plays next.
//!
//! The same session renders offline ([`offline`]) and for a device
//! ([`transport`]: a render thread fills a bounded single-producer,
//! single-consumer ring that a device callback reads). [`replay`] records
//! and replays the command/feedback trace; [`diagnostics`] explains every
//! voice decision, and [`audio_rules`] holds what differs between the
//! games' mixers.
//!
//! Recordings, open banks and decode threads belong to the process, not to a
//! session: a [`media::MediaLibrary`] that sessions and a clip player share.
//!
//! [`wwise`] interprets Halo 4 / H2AMP Wwise banks: posted events, their
//! actions, containers, controls, limits and music, as middleware the
//! session executes (Baboon `docs/wwise-execution.md`).
//!
//! The mix renders in the session's [`OutputLayout`] (stereo, quad, 5.1 or
//! 7.1; stereo by default), which a host picks from the endpoint's channel
//! count.
//!
//! No UI, no device enumeration, and no say in what plays: that is
//! `blam-sim`'s.

pub mod audio_rules;
pub mod diagnostics;
pub mod media;
pub mod mix;
pub mod offline;
pub mod replay;
pub mod resample;
pub mod scheduler;
pub mod session;
pub mod transport;
pub mod voice;
pub mod wwise;

pub use mix::layout::OutputLayout;

/// The reference mix format: 48 kHz `f32`, stereo unless the session's
/// [`OutputLayout`] says otherwise.
pub const MIX_RATE: u32 = 48_000;
/// Output channels of the reference (stereo) mix: the default
/// [`OutputLayout`]'s. A session's own count is
/// `SessionConfig::output_layout.channels()`.
pub const MIX_CHANNELS: usize = 2;
/// The most output channels any layout has (7.1).
pub const MAX_MIX_CHANNELS: usize = 8;
/// The reference block (frames).
pub const BLOCK_FRAMES: usize = 1024;
