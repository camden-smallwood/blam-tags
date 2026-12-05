//! Shared helpers for the audio tests: where the real data lives (the Halo 4
//! kit's Wwise packages, single files extracted by hand), a WAV writer for
//! listening to a decode, and an Ogg packet splitter.
//!
//! Every path comes from a `BLAM_TEST_*` variable, the engine's convention:
//! kits from their root ([`H4_KIT`]), extracted files from the variable that
//! names them. Unset, a test says which variable to set and returns.

use std::path::PathBuf;

use super::wwise::bnk::Bnk;
use super::wwise::hirc::HircIndex;
use super::wwise::pck::Pck;
use super::DecodedPcm;

/// The Halo 4 kit's variable, naming the kit root (its `sound/pc` holds the
/// Wwise packages).
pub const H4_KIT: &str = "BLAM_TEST_H4EK";

/// The Halo 4 kit's tags folder, or `None` with a note naming [`H4_KIT`].
pub fn h4_tags() -> Option<PathBuf> {
    crate::test_kits::kit_tags(H4_KIT)
}

/// The Halo 4 kit's sound-effect package, `<kit>/sound/pc/sfxbank.pck`, or
/// `None` with a note saying what is missing.
pub fn h4_sfx_pck() -> Option<PathBuf> {
    let pck = super::wwise_package_dir(&h4_tags()?).join("sfxbank.pck");
    if pck.is_file() {
        Some(pck)
    } else {
        eprintln!("skipping: no {}", pck.display());
        None
    }
}

/// A file extracted by hand (a sound blob, a `.wem`, a reference WAV), named
/// by the `BLAM_TEST_*` variable `var`, or `None` with a note when it is
/// unset or names nothing.
pub fn extracted_file(var: &str) -> Option<PathBuf> {
    let Some(path) = std::env::var_os(var).map(PathBuf::from) else {
        eprintln!("skipping: set {var}");
        return None;
    };
    if path.is_file() {
        Some(path)
    } else {
        eprintln!("skipping: {var} names no file ({})", path.display());
        None
    }
}

/// The HIRC object graph of every bank in a package, finalized, as the
/// runtime builds it.
pub fn hirc_index(pck: &Pck) -> HircIndex {
    let mut index = HircIndex::new();
    for entry in &pck.banks {
        let bytes = pck.read_entry(entry).expect("read bank");
        let Ok(bnk) = Bnk::parse(bytes) else { continue };
        if let Some(hirc) = bnk.hirc_bytes() {
            index.add_hirc(hirc, bnk.version);
        }
    }
    index.finalize();
    index
}

/// Write `pcm` as a 16-bit PCM WAV file, for listening to a decode.
pub fn write_wav(path: &str, pcm: &DecodedPcm) {
    use std::io::Write;
    let data_len = (pcm.samples.len() * 2) as u32;
    let block_align = u32::from(pcm.channels) * 2;
    let mut bytes = Vec::with_capacity(44 + pcm.samples.len() * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&pcm.channels.to_le_bytes());
    bytes.extend_from_slice(&pcm.sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(pcm.sample_rate * block_align).to_le_bytes());
    bytes.extend_from_slice(&(block_align as u16).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for s in &pcm.samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::File::create(path).and_then(|mut f| f.write_all(&bytes)).unwrap_or_else(|e| panic!("write {path}: {e}"));
}

/// Split an Ogg bitstream into its packets (segment lacing). Stops at the
/// first page that is not whole.
pub fn ogg_packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    let mut cur = Vec::new();
    let mut pos = 0usize;
    while pos + 27 <= data.len() && &data[pos..pos + 4] == b"OggS" {
        let nsegs = data[pos + 26] as usize;
        if pos + 27 + nsegs > data.len() {
            break;
        }
        let table = &data[pos + 27..pos + 27 + nsegs];
        let mut body = pos + 27 + nsegs;
        for &lace in table {
            let l = lace as usize;
            if body + l > data.len() {
                return packets;
            }
            cur.extend_from_slice(&data[body..body + l]);
            body += l;
            if lace < 255 {
                packets.push(std::mem::take(&mut cur));
            }
        }
        pos = body;
    }
    packets
}
