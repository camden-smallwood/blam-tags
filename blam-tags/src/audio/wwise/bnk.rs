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
//!   STMG  the Init bank's global settings: state-group transition times
//!         and game-parameter defaults ([`GlobalSettings`])
//!   STID/ENVS/... metadata we skip
//! ```
//!
//! Media-only banks carry `BKHD`+`DIDX`+`DATA` and no `HIRC`; the event graph
//! lives in other banks. Streamed sounds have no DIDX entry — their bytes are
//! loose `.wem` in `sfxstream.pck` instead. Resolution therefore spans every
//! bank.
//!
//! Nearly all of a bank is its `DATA`. [`Bnk`] holds a whole one;
//! [`BankIndex`] reads the rest and says where each embedded file lies.

use std::io::{Read, Seek, SeekFrom};

use crate::io::slice::{bytes as bytes_at, f32_at, u16_at, u32_at};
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
    stmg_range: Option<(usize, usize)>,
}

/// One state group's transition times from `STMG` (controls.md "State
/// transitions": 82 groups, 20 directed overrides on H4's Init).
#[derive(Debug, Clone, PartialEq)]
pub struct StateGroupSettings {
    pub group_id: u32,
    /// The group's default transition, milliseconds (500 on most H4
    /// groups).
    pub default_transition_ms: u32,
    /// Directed overrides `(from state, to state, milliseconds)`, looked up
    /// before the default (integration.md #13).
    pub transitions: Vec<(u32, u32, u32)>,
}

impl StateGroupSettings {
    /// The transition time from `from` to `to`: a directed override first,
    /// else the group default.
    pub fn transition_ms(&self, from: u32, to: u32) -> u32 {
        self.transitions.iter().find(|&&(f, t, _)| f == from && t == to).map_or(self.default_transition_ms, |&(_, _, ms)| ms)
    }
}

/// The Init bank's `STMG` chunk (native reader `0x1413B36D0`; layout as
/// `effect_chains.py` `read_global_settings` reads it, checked to the chunk
/// end on H4's Init): the volume threshold and voice limit, the state
/// groups with their transition times, the switch-group-to-parameter
/// bindings (skipped) and every game parameter's default (581 on H4).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GlobalSettings {
    /// Voices below this level (dB) take their below-threshold behavior
    /// (−55 on H4: effect-chains.md).
    pub volume_threshold_db: f32,
    pub max_voices: u16,
    pub state_groups: Vec<StateGroupSettings>,
    /// `(game parameter id, default value)`.
    pub parameter_defaults: Vec<(u32, f32)>,
}

impl GlobalSettings {
    /// Parse an `STMG` body.
    pub fn parse(data: &[u8]) -> Result<Self, String> {
        let mut p = 0usize;
        let u32_next = |p: &mut usize| -> Result<u32, String> {
            let v = u32_at(data, *p, Le)?;
            *p += 4;
            Ok(v)
        };
        let volume_threshold_db = f32_at(data, p, Le)?;
        p += 4;
        let max_voices = u16_at(data, p, Le)?;
        p += 2;
        let groups = u32_next(&mut p)?;
        let mut state_groups = Vec::new();
        for _ in 0..groups {
            let group_id = u32_next(&mut p)?;
            let default_transition_ms = u32_next(&mut p)?;
            let count = u32_next(&mut p)?;
            let mut transitions = Vec::new();
            for _ in 0..count {
                let from = u32_next(&mut p)?;
                let to = u32_next(&mut p)?;
                let ms = u32_next(&mut p)?;
                transitions.push((from, to, ms));
            }
            state_groups.push(StateGroupSettings { group_id, default_transition_ms, transitions });
        }
        // Switch groups driven by a game parameter: group, parameter and a
        // graph of `(x, y, shape)` points, 12 bytes each.
        let bindings = u32_next(&mut p)?;
        for _ in 0..bindings {
            p = p.checked_add(8).ok_or("STMG overflows")?;
            let points = u32_next(&mut p)? as usize;
            p = points.checked_mul(12).and_then(|n| p.checked_add(n)).filter(|&e| e <= data.len()).ok_or("STMG switch graph runs past the chunk")?;
        }
        let parameters = u32_next(&mut p)?;
        let mut parameter_defaults = Vec::new();
        for _ in 0..parameters {
            let id = u32_next(&mut p)?;
            let value = f32_at(data, p, Le)?;
            p += 4;
            parameter_defaults.push((id, value));
        }
        if p != data.len() {
            return Err(format!("STMG ends at {p}, not at its size {}", data.len()));
        }
        Ok(GlobalSettings { volume_threshold_db, max_voices, state_groups, parameter_defaults })
    }

    /// A parameter's default, if `STMG` names it.
    pub fn parameter_default(&self, id: u32) -> Option<f32> {
        self.parameter_defaults.iter().find(|(p, _)| *p == id).map(|&(_, v)| v)
    }

    /// A state group's transition settings.
    pub fn state_group(&self, id: u32) -> Option<&StateGroupSettings> {
        self.state_groups.iter().find(|g| g.group_id == id)
    }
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
        let mut stmg_range = None;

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
                b"STMG" => stmg_range = Some((body, end)),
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
            stmg_range,
        })
    }

    /// The bank's global settings (`STMG`, the Init bank's): `None` when the
    /// bank has none, an error when it does not read to its end.
    pub fn global_settings(&self) -> Option<Result<GlobalSettings, String>> {
        let (a, b) = self.stmg_range?;
        Some(self.bytes.get(a..b).ok_or_else(|| "STMG out of range".to_owned()).and_then(GlobalSettings::parse))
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

    /// All embedded `.wem` as `(id, bytes)`.
    pub fn embedded_wems(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.didx
            .iter()
            .filter_map(move |e| Some((e.id, self.bytes.get(self.didx_range(e)?)?)))
    }
}

/// A bank without its `DATA`: header, `HIRC`, `STMG` and where each embedded
/// file lies. Reading it costs seeks, not the bank.
#[derive(Debug, Clone)]
pub struct BankIndex {
    /// Soundbank id from `BKHD` (matches the `.pck` bank entry id).
    pub id: u32,
    /// Bank format version from `BKHD`.
    pub version: u32,
    /// The `HIRC` chunk's body; empty for a bank of recordings alone.
    pub hirc: Vec<u8>,
    /// `STMG`, the Init bank's. `None` too when it does not read to its end.
    pub settings: Option<GlobalSettings>,
    /// `(id, offset in the bank, size)`. Entries that run past `DATA` are left
    /// out.
    pub embedded: Vec<(u32, u64, u32)>,
}

impl BankIndex {
    /// Read the bank of `size` bytes that begins at `start` of `input`, by the
    /// rules of [`Bnk::parse`].
    pub fn read(input: &mut (impl Read + Seek), start: u64, size: u64) -> Result<Self, String> {
        // Every size in a bank is the file's word: with the bank inside the
        // input and each chunk inside the bank, none asks for more memory than
        // the file has bytes.
        let input_len = input.seek(SeekFrom::End(0)).map_err(|e| format!("seek: {e}"))?;
        let bank_end = start
            .checked_add(size)
            .filter(|&end| end <= input_len)
            .ok_or_else(|| format!("a bank of {size} bytes at {start} runs past the {input_len} bytes there are"))?;

        let mut index = BankIndex { id: 0, version: 0, hirc: Vec::new(), settings: None, embedded: Vec::new() };
        let mut didx = Vec::new();
        let mut data = None;
        let mut at = start;
        while bank_end - at >= 8 {
            input.seek(SeekFrom::Start(at)).map_err(|e| format!("seek: {e}"))?;
            let header = read_body(input, 8)?;
            let tag = bytes_at(&header, 0, 4)?;
            let size = u32_at(&header, 4, Le)?;
            let body = at + 8;
            let Some(end) = body.checked_add(u64::from(size)).filter(|&end| end <= bank_end) else {
                return Err(format!("bnk chunk {:?} at {} overruns ({size} bytes)", String::from_utf8_lossy(tag), at - start));
            };
            match tag {
                b"BKHD" if size >= 8 => {
                    let head = read_body(input, 8)?;
                    index.version = u32_at(&head, 0, Le)?;
                    index.id = u32_at(&head, 4, Le)?;
                }
                b"DIDX" => {
                    for e in read_body(input, size)?.as_chunks::<12>().0 {
                        didx.push(DidxEntry { id: u32_at(e, 0, Le)?, offset: u32_at(e, 4, Le)?, size: u32_at(e, 8, Le)? });
                    }
                }
                b"DATA" => data = Some((body - start, end - start)),
                b"HIRC" => index.hirc = read_body(input, size)?,
                b"STMG" => {
                    index.settings = GlobalSettings::parse(&read_body(input, size)?)
                        .inspect_err(|error| log::warn!("[audio] bank {}: its global settings do not read: {error}", index.id))
                        .ok();
                }
                _ => {}
            }
            at = end;
        }

        if index.version == 0 {
            return Err("bnk has no BKHD chunk".into());
        }
        if let Some((from, to)) = data {
            index.embedded = didx
                .iter()
                .filter_map(|e| {
                    let offset = from.checked_add(u64::from(e.offset))?;
                    let end = offset.checked_add(u64::from(e.size))?;
                    (end <= to).then_some((e.id, offset, e.size))
                })
                .collect();
        }
        Ok(index)
    }
}

/// The next `size` bytes of `input`.
fn read_body(input: &mut impl Read, size: u32) -> Result<Vec<u8>, String> {
    let size = size as usize;
    let mut body = Vec::new();
    body.try_reserve_exact(size).map_err(|error| format!("cannot allocate {size} bank bytes: {error}"))?;
    body.resize(size, 0);
    input.read_exact(&mut body).map_err(|e| format!("read: {e}"))?;
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::super::pck::Pck;
    use super::*;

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

    /// The index is what the whole bank says, wherever the bank lies.
    #[test]
    fn a_bank_index_is_the_bank_without_its_data() {
        let mut settings = (-55.0f32).to_le_bytes().to_vec();
        settings.extend_from_slice(&512u16.to_le_bytes());
        for count in [0u32, 0, 1, 7] {
            settings.extend_from_slice(&count.to_le_bytes());
        }
        settings.extend_from_slice(&1.5f32.to_le_bytes());
        // The third entry runs past `DATA`.
        let mut bank = synthetic_bank_bytes(&[(1, 0, 8), (2, 8, 8), (3, 12, 8)], 16);
        for (tag, body) in [(b"HIRC", vec![0u8, 0, 0, 0, 9]), (b"STMG", settings)] {
            bank.extend_from_slice(tag);
            bank.extend_from_slice(&(body.len() as u32).to_le_bytes());
            bank.extend_from_slice(&body);
        }
        let whole = Bnk::parse(bank.clone()).expect("the whole bank");
        for start in [0usize, 5] {
            let mut package = vec![0xEE; start];
            package.extend_from_slice(&bank);
            package.extend_from_slice(b"HIRC\x01\0\0\0\0");
            let index = BankIndex::read(&mut std::io::Cursor::new(&package), start as u64, bank.len() as u64).expect("the index");
            assert_eq!((index.id, index.version), (whole.soundbank_id, whole.version));
            assert_eq!(Some(&*index.hirc), whole.hirc_bytes());
            assert_eq!(index.settings, whole.global_settings().map(|settings| settings.expect("reads")));
            assert_eq!(index.settings.as_ref().and_then(|settings| settings.parameter_default(7)), Some(1.5));
            let embedded: Vec<(u32, u64, u32)> = whole.embedded_locations().map(|(id, at, size)| (id, at as u64, size as u32)).collect();
            assert_eq!(index.embedded, embedded);
            assert_eq!(embedded.len(), 2);
        }
        let mut short = std::io::Cursor::new(&bank);
        assert!(BankIndex::read(&mut short, 1, bank.len() as u64).is_err(), "a bank past the end of its package");
    }

    /// effect_chains.py's layout: threshold, voice limit, one group with a
    /// directed override, one switch binding with two points, two
    /// parameter defaults; read to the end.
    #[test]
    fn global_settings_read_to_their_end() {
        let mut b = Vec::new();
        b.extend_from_slice(&(-55.0f32).to_le_bytes());
        b.extend_from_slice(&512u16.to_le_bytes());
        for v in [1u32, 1_907_436_739, 500, 1, 2_768_609_814, 2_317_135_833, 4000] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1u32, 7, 8, 2] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..2 {
            b.extend_from_slice(&[0u8; 12]);
        }
        b.extend_from_slice(&2u32.to_le_bytes());
        for (id, v) in [(3_900_692_991u32, -48.0f32), (2_115_185_289, 1.0)] {
            b.extend_from_slice(&id.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        let g = GlobalSettings::parse(&b).expect("parses");
        assert_eq!((g.volume_threshold_db, g.max_voices), (-55.0, 512));
        let group = g.state_group(1_907_436_739).expect("group");
        assert_eq!(group.transition_ms(2_768_609_814, 2_317_135_833), 4000);
        assert_eq!(group.transition_ms(0, 2_768_609_814), 500);
        assert_eq!(g.parameter_default(3_900_692_991), Some(-48.0));
        assert!(GlobalSettings::parse(&b[..b.len() - 1]).is_err());
        let mut long = b.clone();
        long.push(0);
        assert!(GlobalSettings::parse(&long).is_err(), "trailing bytes are refused");
    }

    #[test]
    fn an_entry_running_past_data_has_no_location() {
        let bnk = synthetic_bank(&[(1, 0, 8), (2, 8, 64)], 16);
        let ids: Vec<u32> = bnk.embedded_locations().map(|(id, _, _)| id).collect();
        assert_eq!(ids, vec![1], "the overrunning entry must be dropped, as embedded_wems does");
        assert_eq!(bnk.embedded_wems().count(), 1);
        assert!(bnk.embedded_wem(2).is_none());
    }

    /// bank-worker.md (readiness #8): the Halo 4 kit's English US
    /// `m10_cinematic_dialogue` bank, `3816916612`, at offset 31,013,455
    /// (1,840,870 bytes) of `english(us)/soundbank.pck` (map-loading.md).
    /// Its HIRC holds 13 records (four Sounds, one Actor-Mixer, four
    /// Action/Event pairs); each Sound's embedded media lies at the bank
    /// offset it authors, with the authored length, and starts `RIFF`. In
    /// ascending Sound-ID order the lengths are 36,646, 726,613, 40,228 and
    /// 1,036,695 bytes.
    #[test]
    #[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
    fn m10_cinematic_dialogue_bank_holds_four_embedded_riff_sounds() {
        use super::super::hirc_records::{HircObject, HircRecords, HircType};
        const BANK: u32 = 3_816_916_612;
        let Some(tags) = crate::audio::test_support::h4_tags() else { return };
        let path = crate::audio::wwise_package_dir(&tags).join("english(us)").join("soundbank.pck");
        if !path.is_file() {
            crate::test_kits::skip_missing(crate::audio::test_support::H4_KIT, &path);
            return;
        }
        let pck = Pck::open(&path).expect("open the English US package");
        let entry = pck.banks.iter().find(|e| e.id == BANK).expect("m10_cinematic_dialogue is in the package");
        assert_eq!((entry.offset, entry.size), (31_013_455, 1_840_870));
        let bnk = Bnk::parse(pck.read_entry(entry).expect("read bank")).expect("parse bank");
        assert_eq!((bnk.version, bnk.soundbank_id), (88, BANK));

        let mut records = HircRecords::new();
        let hirc = bnk.hirc_bytes().expect("the bank has a HIRC");
        let diagnostics = records.add_bank(bnk.soundbank_id, bnk.version, hirc);
        assert!(diagnostics.is_empty(), "{diagnostics:#?}");
        let ids: Vec<(HircType, u32)> = records.entries().iter().map(|e| (e.object.hirc_type(), e.object.id())).collect();
        assert_eq!(
            ids,
            vec![
                (HircType::Sound, 303_102_015),
                (HircType::Sound, 687_721_662),
                (HircType::Sound, 844_933_746),
                (HircType::Sound, 972_792_252),
                (HircType::ActorMixer, 172_167_676),
                (HircType::Action, 732_428_319),
                (HircType::Event, 561_135_408),
                (HircType::Action, 986_318_068),
                (HircType::Event, 2_809_483_449),
                (HircType::Action, 420_396_674),
                (HircType::Event, 2_910_296_227),
                (HircType::Action, 359_948_066),
                (HircType::Event, 3_061_294_724),
            ]
        );

        let mut sounds: Vec<_> = records
            .entries()
            .iter()
            .filter_map(|e| match &e.object {
                HircObject::Sound(sound) => Some(sound),
                _ => None,
            })
            .collect();
        sounds.sort_by_key(|s| s.id);
        let mut lengths = Vec::new();
        for sound in sounds {
            let source = &sound.source;
            assert_eq!(source.file_id, BANK, "sound {} is embedded in this bank", sound.id);
            let offset = source.file_offset.expect("an embedded sound has an offset") as usize;
            let size = source.in_memory_size.expect("an embedded sound has a size") as usize;
            let (_, at, len) = bnk
                .embedded_locations()
                .find(|&(id, _, _)| id == source.source_id)
                .unwrap_or_else(|| panic!("media {} is in the DIDX", source.source_id));
            assert_eq!((at, len), (offset, size), "sound {}: the DIDX agrees with the authored span", sound.id);
            let wem = bnk.embedded_wem(source.source_id).expect("embedded media");
            assert_eq!(&wem[..4], b"RIFF", "media {}", source.source_id);
            lengths.push(wem.len());
        }
        assert_eq!(lengths, vec![36_646, 726_613, 40_228, 1_036_695]);
    }

    #[test]
    fn parses_bank_and_extracts_wem() {
        let Some(path) = crate::audio::test_support::h4_sfx_pck() else { return };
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
