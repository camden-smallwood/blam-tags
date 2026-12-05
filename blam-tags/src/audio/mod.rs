//! FMOD FSB5 sound-bank parsing + FMOD-Vorbis decode for Halo 3+ audio.
//!
//! Halo 3 and later store their runtime audio as FMOD-Vorbis subsounds in
//! `<game>/fmod/pc/*.fsb` — the compiled `.sound` tags themselves carry only
//! zeroed placeholder sample buffers (the real data is paged out to these
//! banks). This module:
//!
//! - parses the FSB5 container ([`fsb5`]),
//! - decodes FMOD-Vorbis subsounds to interleaved PCM ([`vorbis`]) using a
//!   codebook table compiled into the binary (`vorbis_books.bin`), and
//! - resolves `.sound` tag paths / permutation names to subsounds ([`banks`]).
//!
//! Audio *output* is intentionally not handled here — this module only turns
//! bank bytes into [`DecodedPcm`]; the caller drives playback. Everything is
//! pure Rust (only `lewton`), gated behind the `audio` cargo feature.

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

pub mod banks;
pub mod classic;
pub mod fsb5;
pub mod vorbis;
pub mod wwise;

pub use banks::SoundBanks;
pub use wwise::WwiseBanks;
pub use classic::{
    decode_opus, decode_pcm, decode_xbox_adpcm, encode_opus, encode_opus_chunks, encode_pcm,
    encode_xbox_adpcm, H2_OPUS_CHUNK_PCM_BYTES, H2_OPUS_FRAME_SAMPLES,
};
pub use fsb5::{
    fmod_bank_subsound_id_hash, fmod_pitch_range_folder, sound_leaf_name, Fsb5, SubSound,
};
pub use vorbis::{
    decode_ogg_vorbis, decode_subsound, downmix_to_stereo, encode_ogg_vorbis, vorbis_to_wave_order,
    DecodedPcm,
};

use std::path::{Path, PathBuf};

/// Resolve the primary FMOD SFX bank path from a tags root: the banks live
/// beside the `tags/` tree at `<game>/fmod/pc/sfx.fsb`. Prefer
/// [`SoundBanks::open_pc`] to open every bank (SFX + per-language dialogue).
pub fn bank_path_from_tags_root(tags_root: &Path) -> PathBuf {
    tags_root
        .parent()
        .unwrap_or(tags_root)
        .join("fmod")
        .join("pc")
        .join("sfx.fsb")
}

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics("audio", 10);
    }
}
