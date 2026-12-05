//! Wwise SoundBank (`.bnk`) chunk parser.
//!
//! A `.bnk` is a flat sequence of `[4-byte tag][u32 size][body]` chunks. The
//! ones we care about for Halo 4 (bank version 88):
//!
//! ```text
//!   BKHD  bank header: version(u32), soundbank id(u32), ...
//!   DIDX  data index: N × (id(u32), offset(u32), size(u32)) into DATA
//!   DATA  concatenated embedded .wem media (indexed by DIDX)
//!   HIRC  the event graph (Events, Actions, Sounds, containers) — parsed
//!         separately in `hirc.rs`
//!   STID/STMG/ENVS/... metadata we skip
//! ```
//!
//! Media-only banks carry `BKHD`+`DIDX`+`DATA` and no `HIRC`; the event graph
//! lives in other banks. Streamed sounds have no DIDX entry — their bytes are
//! loose `.wem` in `sfxstream.pck` instead. Resolution therefore spans every
//! bank (see the parent module's `WwiseBanks`).

use crate::io::slice::{bytes as bytes_at, u32_at};
use crate::io::Endian::Le;

/// One embedded-media entry from a `DIDX` chunk: `size` bytes at `offset`
/// within the bank's `DATA` chunk body.
#[derive(Debug, Clone, Copy)]
pub struct DidxEntry {
    pub id: u32,
    pub offset: u32,
    pub size: u32,
}

/// A parsed SoundBank. Owns the bank's bytes so embedded media and the raw
/// HIRC region can be sliced out without re-reading.
#[derive(Debug)]
pub struct Bnk {
    /// Bank format version from `BKHD` (88 for Halo 4).
    pub version: u32,
    /// Soundbank id from `BKHD` (matches the `.pck` bank entry id).
    pub soundbank_id: u32,
    /// Embedded-media index (empty for HIRC-only / streamed banks).
    pub didx: Vec<DidxEntry>,
    bytes: Vec<u8>,
    data_range: Option<(usize, usize)>,
    hirc_range: Option<(usize, usize)>,
}

impl Bnk {
    /// Parse a bank blob into its chunk directory. The blob is retained so
    /// embedded media / HIRC bytes can be borrowed from it.
    pub fn parse(bytes: Vec<u8>) -> Result<Self, String> {
        let mut version = 0;
        let mut soundbank_id = 0;
        let mut didx = Vec::new();
        let mut data_range = None;
        let mut hirc_range = None;

        let mut p = 0usize;
        while p + 8 <= bytes.len() {
            let tag = bytes_at(&bytes, p, 4)?;
            let size = u32_at(&bytes, p + 4, Le)? as usize;
            let body = p + 8;
            let end = body.checked_add(size).filter(|&e| e <= bytes.len());
            let Some(end) = end else {
                return Err(format!(
                    "bnk chunk {:?} at {p} overruns ({size} bytes)",
                    String::from_utf8_lossy(tag)
                ));
            };
            match tag {
                b"BKHD" if size >= 8 => {
                    version = u32_at(&bytes, body, Le)?;
                    soundbank_id = u32_at(&bytes, body + 4, Le)?;
                }
                b"DIDX" => {
                    for e in bytes_at(&bytes, body, size)?.as_chunks::<12>().0.iter() {
                        didx.push(DidxEntry {
                            id: u32_at(e, 0, Le)?,
                            offset: u32_at(e, 4, Le)?,
                            size: u32_at(e, 8, Le)?,
                        });
                    }
                }
                b"DATA" => data_range = Some((body, end)),
                b"HIRC" => hirc_range = Some((body, end)),
                _ => {}
            }
            p = end;
        }

        if version == 0 {
            return Err("bnk has no BKHD chunk".into());
        }
        Ok(Self {
            version,
            soundbank_id,
            didx,
            bytes,
            data_range,
            hirc_range,
        })
    }

    /// True if this bank carries an event graph.
    pub fn has_hirc(&self) -> bool {
        self.hirc_range.is_some()
    }

    /// The raw `HIRC` chunk body, if present (parsed by `hirc.rs`).
    pub fn hirc_bytes(&self) -> Option<&[u8]> {
        self.hirc_range.and_then(|(a, b)| self.bytes.get(a..b))
    }

    /// The absolute byte range of one DIDX entry inside this bank, or `None`
    /// when the bank has no DATA chunk or the entry runs past its end. Every
    /// accessor goes through this so a corrupt entry can never point into the
    /// bytes after DATA (the next bank, once offsets are made `.pck`-absolute).
    fn didx_range(&self, e: &DidxEntry) -> Option<std::ops::Range<usize>> {
        let (data_start, data_end) = self.data_range?;
        let a = data_start.checked_add(e.offset as usize)?;
        let b = a.checked_add(e.size as usize)?;
        (b <= data_end).then_some(a..b)
    }

    /// Borrow an embedded `.wem` by its source id (via the DIDX → DATA map).
    pub fn embedded_wem(&self, id: u32) -> Option<&[u8]> {
        let e = self.didx.iter().find(|e| e.id == id)?;
        self.didx_range(e).and_then(|r| self.bytes.get(r))
    }

    /// Embedded media as `(source_id, offset_within_bank, size)` — lets the
    /// index record each `.wem`'s absolute `.pck` location for lazy reads
    /// without holding bank bytes. Entries that run past DATA are dropped.
    pub fn embedded_locations(&self) -> impl Iterator<Item = (u32, usize, usize)> + '_ {
        self.didx
            .iter()
            .filter_map(move |e| self.didx_range(e).map(|r| (e.id, r.start, r.len())))
    }

    /// All embedded `.wem` as `(id, bytes)` — used by the sweep/index build.
    pub fn embedded_wems(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.didx
            .iter()
            .filter_map(move |e| Some((e.id, self.bytes.get(self.didx_range(e)?)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::pck::Pck;
    use super::*;
    use std::path::PathBuf;

    /// A minimal bank: BKHD, a DIDX with the given entries, and a DATA chunk
    /// of `data_len` bytes followed by a trailing chunk standing in for the
    /// next bank's bytes.
    fn synthetic_bank(entries: &[(u32, u32, u32)], data_len: usize) -> Bnk {
        Bnk::parse(synthetic_bank_bytes(entries, data_len)).expect("synthetic bank parses")
    }

    fn synthetic_bank_bytes(entries: &[(u32, u32, u32)], data_len: usize) -> Vec<u8> {
        let mut b = Vec::new();
        let chunk = |b: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]| {
            b.extend_from_slice(tag);
            b.extend_from_slice(&(body.len() as u32).to_le_bytes());
            b.extend_from_slice(body);
        };
        let mut bkhd = Vec::new();
        bkhd.extend_from_slice(&88u32.to_le_bytes());
        bkhd.extend_from_slice(&1u32.to_le_bytes());
        chunk(&mut b, b"BKHD", &bkhd);
        let mut didx = Vec::new();
        for &(id, offset, size) in entries {
            for v in [id, offset, size] {
                didx.extend_from_slice(&v.to_le_bytes());
            }
        }
        chunk(&mut b, b"DIDX", &didx);
        chunk(&mut b, b"DATA", &vec![0xAA; data_len]);
        chunk(&mut b, b"STID", &[0u8; 32]);
        b
    }

    /// A bank cut off anywhere is an error or the chunks before the cut,
    /// never a panic: a cut inside a chunk's body overruns, and the whole
    /// bank still reads its index.
    #[test]
    fn a_bank_cut_off_anywhere_is_refused_or_read_short_never_a_panic() {
        let bytes = synthetic_bank_bytes(&[(1, 0, 8), (2, 8, 8)], 16);
        for len in 0..bytes.len() {
            let parsed = Bnk::parse(bytes[..len].to_vec());
            if len > 8 && len < 16 {
                assert!(parsed.is_err(), "a bank cut inside BKHD at {len} must be refused");
            }
        }
        let cut_in_didx = Bnk::parse(bytes[..16 + 8 + 4].to_vec()).expect_err("DIDX overruns");
        assert!(cut_in_didx.contains("overruns"), "{cut_in_didx}");
        assert_eq!(Bnk::parse(bytes).expect("whole bank").didx.len(), 2);
    }

    #[test]
    fn an_entry_running_past_data_has_no_location() {
        let bnk = synthetic_bank(&[(1, 0, 8), (2, 8, 64)], 16);
        let ids: Vec<u32> = bnk.embedded_locations().map(|(id, _, _)| id).collect();
        assert_eq!(ids, vec![1], "the overrunning entry must be dropped, as embedded_wems does");
        assert_eq!(bnk.embedded_wems().count(), 1);
        assert!(bnk.embedded_wem(2).is_none());
    }

    fn pck_path() -> Option<PathBuf> {
        std::env::var_os("WWISE_PCK").map(PathBuf::from)
    }

    #[test]
    fn parses_bank_and_extracts_wem() {
        let Some(path) = pck_path() else {
            eprintln!("WWISE_PCK unset; skipping");
            return;
        };
        let pck = Pck::open(&path).expect("open pck");

        let mut media_banks = 0;
        let mut hirc_banks = 0;
        let mut total_wems = 0;
        let mut checked_riff = false;

        for entry in &pck.banks {
            let bytes = pck.read_entry(entry).expect("read bank");
            let bnk = Bnk::parse(bytes).expect("parse bank");
            assert_eq!(bnk.version, 88, "expected Halo 4 bank version");
            if !bnk.didx.is_empty() {
                media_banks += 1;
                total_wems += bnk.didx.len();
                // Every embedded entry should be a RIFF/WAVE .wem.
                if !checked_riff {
                    let (id, wem) = bnk.embedded_wems().next().unwrap();
                    assert_eq!(&wem[0..4], b"RIFF", "wem {id} should be RIFF");
                    assert_eq!(&wem[8..12], b"WAVE", "wem {id} should be WAVE");
                    checked_riff = true;
                }
            }
            if bnk.has_hirc() {
                hirc_banks += 1;
            }
        }
        eprintln!(
            "{} banks: {media_banks} with embedded media ({total_wems} wem), {hirc_banks} with HIRC",
            pck.banks.len()
        );
        assert!(total_wems > 0 && checked_riff);
    }
}
