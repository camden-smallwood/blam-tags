//! Sound decoding (and encoding) for every game's audio.
//!
//! - **FMOD (Halo 3, ODST, Reach):** the compiled `.sound` tags carry only
//!   zeroed placeholder sample buffers; the audio is FMOD-Vorbis subsounds in
//!   `<game>/fmod/pc/*.fsb`. [`fsb5`] parses the container, [`vorbis`] decodes
//!   subsounds to interleaved PCM using a codebook table compiled into the
//!   binary (`vorbis_books.bin`), and [`banks`] resolves `.sound` tag paths /
//!   permutation names to subsounds.
//! - **Classic inline audio:** Halo 2's Opus, Xbox ADPCM and raw PCM
//!   ([`classic`]), and Halo CE's inline Ogg Vorbis
//!   ([`vorbis::decode_ogg_vorbis`]), with the encoders for each.
//! - **Wwise (Halo 4, Campaign Evolved):** sound banks, packages and `.wem`
//!   media ([`wwise`]).
//!
//! Audio *output* is intentionally not handled here — this module only turns
//! bytes into [`DecodedPcm`]; the caller drives playback. Gated behind the
//! `audio` cargo feature. Not pure Rust: besides `lewton` it links libopus
//! (`opus`) and libvorbis/aoTuV (`vorbis_rs`), both C.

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

#[cfg(test)]
mod test_support;

pub use banks::SoundBanks;
pub use wwise::wwise_languages;
pub use classic::{
    decode_opus, decode_opus_into, decode_pcm, decode_xbox_adpcm, encode_opus, encode_opus_chunks, encode_pcm,
    encode_xbox_adpcm, H2_OPUS_CHUNK_PCM_BYTES, H2_OPUS_FRAME_SAMPLES,
};
pub use fsb5::{
    fmod_bank_subsound_id_hash, fmod_pitch_range_folder, sound_leaf_name, Fsb5, FsbInfoRow, SubSound,
};
pub use vorbis::{
    decode_ogg_vorbis, decode_subsound, downmix_to_stereo, encode_ogg_vorbis, vorbis_to_wave_order,
    DecodedPcm,
};

use std::path::{Path, PathBuf};

/// Provisional interleaved PCM, in playback channel order. A late codec
/// failure can invalidate earlier blocks: publish only after success. A
/// fallback decoder must reset the entire recording before replacing it.
pub trait PcmSink {
    /// Optional hint for sinks retaining the recording. Streaming consumers
    /// can ignore it. Never treat the hint as a count of valid samples.
    fn reserve_samples(&mut self, _count: usize) -> Result<(), String> {
        Ok(())
    }
    fn write(&mut self, samples: &[i16]) -> Result<(), String>;
    fn reset(&mut self) -> Result<(), String>;
    fn cancelled(&self) -> bool {
        false
    }
}

impl PcmSink for Vec<i16> {
    fn write(&mut self, samples: &[i16]) -> Result<(), String> {
        self.try_reserve(samples.len()).map_err(|e| e.to_string())?;
        self.extend_from_slice(samples);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), String> {
        self.clear();
        Ok(())
    }
}

/// Resolve the primary FMOD SFX bank path from a tags root: the banks live
/// beside the `tags/` tree at `<game>/fmod/pc/sfx.fsb`. Prefer
/// [`SoundBanks::open_pc`] to open every bank (SFX + per-language dialogue).
pub fn bank_path_from_tags_root(tags_root: &Path) -> PathBuf {
    fmod_bank_dir(tags_root).join("sfx.fsb")
}

/// The FMOD bank folder beside a tags tree: `<game>/fmod/pc/` (Halo 3, ODST,
/// Reach).
pub fn fmod_bank_dir(tags_root: &Path) -> PathBuf {
    tags_root.parent().unwrap_or(tags_root).join("fmod").join("pc")
}

/// The Wwise package folder beside a tags tree: `<game>/sound/pc/` (Halo 4).
pub fn wwise_package_dir(tags_root: &Path) -> PathBuf {
    tags_root.parent().unwrap_or(tags_root).join("sound").join("pc")
}

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "audio", 10);
    }
}
