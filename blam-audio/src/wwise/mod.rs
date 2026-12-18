//! Wwise execution for Halo 4 and Halo 2 Anniversary multiplayer (Baboon
//! `docs/wwise-execution.md`): the resident bank graph and the middleware
//! interpreter that runs posted events on it. The graph interpreter is
//! middleware, not game rules, so it lives here; which event is posted on
//! which owner, with which switches and parameters, is decided by
//! `blam_sim::sound::sound_world`.
//!
//! | Module | What |
//! |---|---|
//! | [`packages`] | the `.pck` packages of a title and language |
//! | [`graph`] | every HIRC record with its bank, media locations, ancestry, limits |
//! | [`containers`] | random and sequence selection |
//! | [`curves`] | curve shapes, RTPC graphs, control-tick transitions |
//! | [`runtime`] | posts, actions, voices, controls, limits, continuous containers, music |
//! | [`dsp`] | positioning and attenuation, the LPF control's cutoff and biquad, dB conversion |
//! | [`aux_reverb`], [`roomverb`], [`matrix_reverb`] | an auxiliary bus's RoomVerb or Matrix Reverb, ported from the game's code |
//!
//! The session (`crate::session`) owns the voices the runtime starts and
//! feeds back their ends; one runtime per world (switches, states, game
//! parameters and histories are the world's), one loaded graph per
//! `(packages, language)` shared by every world.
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

use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};

pub use graph::WwiseGraph;
pub use packages::{PackageError, WwisePackages};
pub use runtime::{ActionOutcome, ActionReport, PostReport, SeekTo, VirtualReturn, VoiceKey, VoiceMix, VoiceSpatialMix, VoiceStart, WwiseConfig, WwiseOutput, WwiseRuntime, wem_media};

/// The result of loading a graph.
pub type GraphLoad = Result<Arc<WwiseGraph>, PackageError>;

/// Load `(packages, language)` on its own thread (off the render path); the
/// result arrives on the returned channel. If no thread can be started the
/// load runs here. `demand`: the bank names the level asks for
/// ([`WwiseGraph::load_demand`]); `None` loads every bank of the packages.
pub fn spawn_load(packages: &Path, language: Option<&str>, demand: Option<&[String]>) -> Receiver<GraphLoad> {
    let (tx, rx) = mpsc::channel();
    let job = {
        let (packages, language, demand) = (packages.to_path_buf(), language.map(str::to_owned), demand.map(<[String]>::to_vec));
        let tx = tx.clone();
        move || {
            let _ = tx.send(load_now(&packages, language.as_deref(), demand.as_deref()));
        }
    };
    if std::thread::Builder::new().name("blam-audio wwise banks".to_owned()).spawn(job).is_err() {
        let _ = tx.send(load_now(packages, language, demand));
    }
    rx
}

/// Load `(packages, language)` here, the demanded banks or every bank; a
/// panic in a reader is reported as corrupt data.
pub fn load_now(packages: &Path, language: Option<&str>, demand: Option<&[String]>) -> GraphLoad {
    std::panic::catch_unwind(|| match demand {
        Some(names) => WwiseGraph::load_demand(packages, language, names),
        None => WwiseGraph::load(packages, language),
    })
    .unwrap_or_else(|_| Err((blam_sim::sound::sound_commands::SilenceReason::CorruptData, format!("{}: the bank reader panicked", packages.display()))))
    .map(Arc::new)
}
