//! Wwise execution for Halo 4 and Halo 2 Anniversary multiplayer (Baboon
//! `docs/wwise-execution.md`): the resident bank graph and the middleware
//! interpreter that runs posted events on it. The graph interpreter is
//! middleware, not game rules, so it lives here; which event is posted on
//! which owner, with which switches and parameters, is decided by
//! `blam_sim::sound::sound_world`.
//!
//! | Module | What |
//! |---|---|
//! | [`packages`] | the `.pck` packages of a title and language; a bank's index and single recordings out of them |
//! | [`graph`] | the records of each bank, read once, and the look-ups over a list of banks: media locations, ancestry, limits |
//! | [`containers`] | random and sequence selection |
//! | [`curves`] | curve shapes, RTPC graphs, control-tick transitions |
//! | [`runtime`] | posts, actions, voices, controls, limits, continuous containers, music |
//! | [`dsp`] | positioning and attenuation, the LPF control's cutoff and biquad, dB conversion |
//! | [`aux_reverb`], [`roomverb`], [`matrix_reverb`] | an auxiliary bus's RoomVerb or Matrix Reverb, ported from the game's code |
//!
//! The session (`crate::session`) owns the voices the runtime starts and
//! feeds back their ends; one runtime per world (switches, states, game
//! parameters and histories are the world's). The media library
//! (`crate::media::library`) opens the packages and reads the banks on its
//! own threads and gives every world with the same request the same graph.
//!
//! **Halo 2 Anniversary**: the layouts are read only from version-88 banks
//! (`hirc_records`'s version check); a kit without packages reports
//! `BankUnavailable` for every post (h2amp-kit-media.md); an H2AMP world is
//! never pointed at Halo 4's packages (the world names its own kit's).

pub mod aux_reverb;
pub mod containers;
pub mod curves;
pub mod dsp;
pub mod graph;
pub mod matrix_reverb;
pub mod packages;
pub mod roomverb;
mod roomverb_patterns;
#[cfg(test)]
mod reverb_tests;
pub mod runtime;

#[cfg(test)]
pub(crate) mod test_graph;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_controls;

pub use graph::WwiseGraph;
pub use packages::{PackageError, WwisePackages};
pub use runtime::{ActionOutcome, ActionReport, PostReport, SeekTo, VirtualReturn, VoiceKey, VoiceMix, VoiceSpatialMix, VoiceStart, WwiseConfig, WwiseOutput, WwiseRuntime, wem_media};
