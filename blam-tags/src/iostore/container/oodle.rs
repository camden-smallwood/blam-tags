//! Oodle codec abstraction for IoStore compression blocks.
//!
//! Reading a UE5 IoStore container only needs *decode*. Writing/repacking
//! (a later phase) needs *encode*, which no pure-Rust library provides — that
//! path will add a second backend (the proprietary `oo2core` via
//! `oodle_loader`) behind this same trait. Keeping the codec behind a trait
//! means the reader never hard-codes a backend and the encode path can drop in
//! without touching call sites.
//!
//! The default backend here is [`OozextractCodec`]: pure-Rust, decode-only,
//! covering the Kraken/Mermaid/Selkie/Leviathan family UE ships.

use std::error::Error;
use std::fmt;

/// Error from an Oodle codec operation.
#[derive(Debug)]
pub enum OodleError {
    /// Decompression failed (corrupt block, wrong size, unsupported codec).
    Decode(String),
    /// The active backend cannot encode (e.g. the pure-Rust decode-only one).
    /// The write path must select an encode-capable backend.
    EncodeUnsupported,
}

impl fmt::Display for OodleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OodleError::Decode(m) => write!(f, "oodle decode failed: {m}"),
            OodleError::EncodeUnsupported => {
                write!(f, "oodle encode is not supported by the active backend")
            }
        }
    }
}

impl Error for OodleError {}

/// A pluggable Oodle backend. `decompress` is mandatory (read path);
/// `compress` defaults to unsupported so decode-only backends need not
/// implement it.
pub trait OodleCodec: Send + Sync {
    /// Decompress `src` into `dst`, which is pre-sized to the block's known
    /// uncompressed length. Implementations must fill all of `dst`.
    fn decompress(&self, src: &[u8], dst: &mut [u8]) -> Result<(), OodleError>;

    /// Compress `src` (for the future write/repack path). Decode-only
    /// backends return [`OodleError::EncodeUnsupported`].
    fn compress(&self, _src: &[u8]) -> Result<Vec<u8>, OodleError> {
        Err(OodleError::EncodeUnsupported)
    }
}

/// Pure-Rust, decode-only backend built on the `oozextract` crate.
///
/// Zero external/native dependencies, so it always works (CI, cross-platform,
/// no proprietary blob). It cannot encode.
pub struct OozextractCodec;

thread_local! {
    /// One extractor per thread, reused across blocks.
    ///
    /// A fresh `Extractor` allocates and zeroes about 768 KiB of scratch, which
    /// dwarfed the 64 KiB blocks a container read decodes one after another.
    /// Reuse is safe: a read at offset 0 resets the extractor's output base,
    /// and the Bitknit and LZNA states are rebuilt by the restart flag every
    /// well-formed stream opens with; the position it carries only labels
    /// error messages.
    static EXTRACTOR: std::cell::RefCell<oozextract::Extractor> = std::cell::RefCell::new(oozextract::Extractor::new());
}

impl OodleCodec for OozextractCodec {
    fn decompress(&self, src: &[u8], dst: &mut [u8]) -> Result<(), OodleError> {
        let mut decode = |extractor: &mut oozextract::Extractor| -> Result<(), OodleError> {
            let expected = dst.len();
            let written = extractor
                .read_from_slice(src, dst)
                .map_err(|e| OodleError::Decode(e.to_string()))?;
            // The extractor stops at a block that yields nothing and reports
            // what it managed, so a short count is the only sign the tail of
            // `dst` was never written.
            if written != expected {
                return Err(OodleError::Decode(format!(
                    "short block: decoded {written} of {expected} bytes"
                )));
            }
            Ok(())
        };
        EXTRACTOR.with(|cell| match cell.try_borrow_mut() {
            Ok(mut extractor) => decode(&mut extractor),
            // Only reachable if a decode re-entered this one on the same
            // thread; a private extractor keeps that correct.
            Err(_) => decode(&mut oozextract::Extractor::new()),
        })
    }
}

/// The default codec used when a caller doesn't supply its own.
pub fn default_codec() -> Box<dyn OodleCodec> {
    Box::new(OozextractCodec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_that_decodes_short_is_an_error_not_zero_padding() {
        let mut dst = [0u8; 16];
        assert!(OozextractCodec.decompress(&[], &mut dst).is_err());
    }
}
