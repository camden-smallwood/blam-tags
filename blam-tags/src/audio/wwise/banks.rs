//! Open the PC Wwise packages beside the tags tree (`<game>/sound/pc/`) and
//! resolve `.sound` tag event names to decoded PCM.
//!
//! This is the Wwise counterpart to the FMOD [`super::super::SoundBanks`]. It
//! opens every `.pck`, builds a global HIRC index plus a `source id → .wem
//! location` map (embedded in a bank's `DATA`, or streamed), and turns an event
//! name into a [`DecodedPcm`]. Bank/media bytes are read lazily — the stream
//! package is ~1.7 GB — so only the directories are held in memory.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::super::vorbis::DecodedPcm;
use super::bnk::Bnk;
use super::hirc::HircIndex;
use super::pck::Pck;
use super::wem::decode_wem;

/// Where a `.wem`'s bytes live: which opened `.pck` and the byte range.
#[derive(Clone, Copy)]
struct MediaLoc {
    pck: usize,
    offset: u64,
    size: u64,
}

pub struct WwiseBanks {
    pcks: Vec<Pck>,
    hirc: HircIndex,
    /// source id → embedded media (in a bank `DATA` chunk).
    embedded: HashMap<u32, MediaLoc>,
    /// source id → streamed media (loose `.wem` in the stream package).
    streamed: HashMap<u32, MediaLoc>,
}

impl WwiseBanks {
    /// Localized languages available beside the tags tree: every subfolder of
    /// `<game>/sound/pc/` that contains a `.pck`, sorted. Cheap (directory scan).
    pub fn available_languages(tags_root: &Path) -> Vec<String> {
        let base = crate::audio::wwise_package_dir(tags_root);
        let mut langs = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&base) {
            for entry in entries.flatten() {
                let p = entry.path();
                if dir_has_pck(&p)
                    && let Some(name) = p.file_name() {
                        langs.push(name.to_string_lossy().into_owned());
                    }
            }
        }
        langs.sort();
        langs
    }

    /// Open every `.pck` under `<game>/sound/pc/` and build the resolution index
    /// (default dialogue language). Errs if the directory has no readable packages.
    pub fn open_pc(tags_root: &Path) -> Result<Self, String> {
        Self::open_pc_language(tags_root, None)
    }

    /// Like [`Self::open_pc`] but opens the given dialogue-language subfolder's
    /// packages (plus the shared top-level SFX packages). `language = None` uses
    /// `PREFERRED_LANGUAGE`.
    pub fn open_pc_language(tags_root: &Path, language: Option<&str>) -> Result<Self, String> {
        let base = crate::audio::wwise_package_dir(tags_root);
        // Shared SFX packages live at the top level (`sfxbank.pck` = event graph
        // + embedded media; `sfxstream.pck` = streamed media). Dialogue/campaign
        // events live in the per-language subfolders — but all six languages
        // carry an *identical* event graph referencing language-specific media,
        // so opening more than one adds no events, only redundant reads. Pick
        // one language (English by default) for the dialogue banks.
        let mut paths: Vec<PathBuf> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&base) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "pck") {
                    paths.push(p); // sfxbank.pck / sfxstream.pck (+ DLC stubs, skipped)
                }
            }
        }
        if let Some(lang) = pick_language_dir(&base, language)
            && let Ok(rd) = std::fs::read_dir(&lang) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e == "pck") {
                        paths.push(p); // <lang>/soundbank.pck + soundstream.pck
                    }
                }
            }
        paths.sort(); // deterministic order across platforms

        let mut banks = WwiseBanks {
            pcks: Vec::new(),
            hirc: HircIndex::new(),
            embedded: HashMap::new(),
            streamed: HashMap::new(),
        };
        for path in paths {
            // A bank that cannot be opened or parsed is skipped, but said so:
            // otherwise the only trace is a later "event not found".
            let pck = match Pck::open(&path) {
                Ok(pck) => pck,
                Err(error) => {
                    log::warn!("[audio] {}: skipped, {error}", path.display());
                    continue;
                }
            };
            let pck_index = banks.pcks.len();
            // Streamed media: record locations from the stream table.
            for entry in &pck.streams {
                banks.streamed.entry(entry.id).or_insert(MediaLoc {
                    pck: pck_index,
                    offset: entry.offset,
                    size: entry.size,
                });
            }
            // Bank media + event graph: read each bank once, extract HIRC and
            // embedded-media locations, then drop the bytes.
            for entry in &pck.banks {
                let bnk = match pck.read_entry(entry).and_then(Bnk::parse) {
                    Ok(bnk) => bnk,
                    Err(error) => {
                        log::warn!("[audio] {}: bank {} skipped, {error}", path.display(), entry.id);
                        continue;
                    }
                };
                for (id, off_in_bank, size) in bnk.embedded_locations() {
                    banks.embedded.entry(id).or_insert(MediaLoc {
                        pck: pck_index,
                        offset: entry.offset + off_in_bank as u64,
                        size: size as u64,
                    });
                }
                if let Some(hirc) = bnk.hirc_bytes() {
                    banks.hirc.add_hirc(hirc, bnk.version);
                }
            }
            banks.pcks.push(pck);
        }

        if banks.pcks.is_empty() {
            return Err(format!("no Wwise .pck under {}", base.display()));
        }
        banks.hirc.finalize();
        Ok(banks)
    }

    /// Read the raw `.wem` bytes for a resolved source id: an error naming
    /// what failed, an unknown id or the read itself, so `resolve` can report
    /// the real cause.
    fn read_source(&self, source_id: u32, streamed: bool) -> Result<Vec<u8>, String> {
        let loc = if streamed {
            self.streamed
                .get(&source_id)
                .or_else(|| self.embedded.get(&source_id))
        } else {
            self.embedded
                .get(&source_id)
                .or_else(|| self.streamed.get(&source_id))
        }
        .ok_or_else(|| format!("source {source_id} bytes not found"))?;
        self.pcks
            .get(loc.pck)
            .ok_or_else(|| format!("source {source_id} names package {}, past the {} opened", loc.pck, self.pcks.len()))?
            .read_range(loc.offset, loc.size)
            .map_err(|error| format!("source {source_id}: {error}"))
    }

    /// True if an event name resolves to at least one known media source.
    pub fn has_event(&self, event_name: &str) -> bool {
        self.hirc
            .resolve_event(event_name)
            .iter()
            .any(|s| self.embedded.contains_key(&s.source_id) || self.streamed.contains_key(&s.source_id))
    }

    /// Resolve an event name and decode the first playable source to PCM.
    /// (An event may map to several sources — e.g. a random container; the
    /// first that decodes to audio is returned.)
    pub fn resolve(&self, event_name: &str) -> Result<DecodedPcm, String> {
        let sources = self.hirc.resolve_event(event_name);
        if sources.is_empty() {
            return Err(format!("event '{event_name}' not found in Wwise banks"));
        }
        let mut last_err = None;
        let mut empty: Option<DecodedPcm> = None;
        for src in sources {
            let bytes = match self.read_source(src.source_id, src.streamed) {
                Ok(bytes) => bytes,
                Err(error) => {
                    last_err = Some(error);
                    continue;
                }
            };
            match decode_wem(&bytes) {
                Ok(pcm) if pcm.frame_count() > 0 => return Ok(pcm),
                Ok(pcm) => empty = empty.or(Some(pcm)),
                Err(e) => last_err = Some(e),
            }
        }
        // All sources were ultra-short/empty: return the (silent) first, else err.
        empty.ok_or_else(|| last_err.unwrap_or_else(|| "no decodable source".into()))
    }
}

/// Preferred dialogue language (all languages share one event graph, so this
/// only selects which localized audio plays).
const PREFERRED_LANGUAGE: &str = "english(us)";

/// Choose the language subfolder under `sound/pc/` whose dialogue banks to open:
/// the explicit `language` if given and present, else [`PREFERRED_LANGUAGE`],
/// else the first subfolder that contains a `.pck`. `None` if there are no
/// language subfolders (e.g. SFX-only installs).
fn pick_language_dir(base: &Path, language: Option<&str>) -> Option<PathBuf> {
    if let Some(lang) = language {
        let explicit = base.join(lang);
        if explicit.is_dir() {
            return Some(explicit);
        }
    }
    let preferred = base.join(PREFERRED_LANGUAGE);
    if preferred.is_dir() {
        return Some(preferred);
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(base)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| dir_has_pck(p))
        .collect();
    dirs.sort();
    dirs.into_iter().next()
}

/// Whether `p` is a folder holding at least one `.pck` (a language folder).
fn dir_has_pck(p: &Path) -> bool {
    p.is_dir()
        && std::fs::read_dir(p)
            .map(|rd| rd.flatten().any(|e| e.path().extension().is_some_and(|x| x == "pck")))
            .unwrap_or(false)
}

// ---- Bank demand (which banks a level asks for) ----

/// How a bank was asked for: the bank manager's request kinds
/// (mission-recovery.md "From the scenario to the bank manager"; H2AMP's
/// kinds in h2amp-mount.md step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BankRequestKind {
    /// The cinematic zone's bank (kind 0).
    Cinematic,
    /// The Init bank (kind 1).
    Init,
    /// A scenario slot (kind 3).
    Scenario,
    /// A global or extra bank from `sound globals` (kind 4).
    Global,
    /// A sound tag's own bank (`sound bank`: "the sound bank tag this event
    /// is in").
    Sound,
}

/// One demanded bank: its Wwise name (the bank id is its lowercase FNV-1
/// hash, [`super::fnv::hash_name`]), how it was asked for and the
/// `.soundbank` tag it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DemandedBank {
    pub name: String,
    pub kind: BankRequestKind,
    pub tag: String,
}

impl DemandedBank {
    /// The bank id the packages index it by.
    pub fn id(&self) -> u32 {
        super::fnv::hash_name(&self.name)
    }
}

/// The banks a level demands, in request order, and the references that
/// could not be read (reported, never guessed: mission-recovery.md
/// `m30_music.soundbank`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BankDemand {
    pub banks: Vec<DemandedBank>,
    pub unresolved: Vec<String>,
}

impl BankDemand {
    /// Add one bank unless it is already demanded (a repeated request keeps
    /// its first row: mission-recovery.md "did not allocate a second row").
    pub fn push(&mut self, bank: DemandedBank) {
        if !self.banks.iter().any(|b| b.name.eq_ignore_ascii_case(&bank.name)) {
            self.banks.push(bank);
        }
    }

    /// The demanded names, in order.
    pub fn names(&self) -> Vec<String> {
        self.banks.iter().map(|b| b.name.clone()).collect()
    }
}

/// The bank loader's generator step (`0x1406F9AE0`, mission-recovery.md):
/// `seed = 1664525·seed + 1013904223 (mod 2³²)`, then the entry
/// `(seed >> 16) mod count`. `None` for an empty list.
pub fn select_soundbank<'a>(names: &'a [String], seed: &mut u32) -> Option<&'a String> {
    if names.is_empty() {
        return None;
    }
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    names.get(((*seed >> 16) as usize) % names.len())
}

/// A `.soundbank` tag's `Sound bank list` names, in order (empty ids
/// dropped).
pub fn soundbank_names(tag: &crate::TagFile) -> Vec<String> {
    let root = tag.root();
    let Some(list) = root.field_ci("Sound bank list").and_then(|f| f.as_block()) else { return Vec::new() };
    (0..list.len())
        .filter_map(|i| list.element(i))
        .filter_map(|e| e.field_ci("Sound bank name").and_then(|f| f.value()))
        .filter_map(|v| match v {
            crate::TagFieldData::StringId(sid) | crate::TagFieldData::OldStringId(sid) => Some(sid.string).filter(|s| !s.is_empty()),
            _ => None,
        })
        .collect()
}

/// A `tag_reference` field's path (no extension), `None` when empty.
fn reference_path(s: &crate::TagStruct<'_>, name: &str) -> Option<String> {
    match s.field_ci(name)?.value()? {
        crate::TagFieldData::TagReference(r) => r.group_tag_and_name.map(|(_, p)| p).filter(|p| !p.is_empty()),
        _ => None,
    }
}

/// Read `<tags_root>/<path>.soundbank` and select one of its names with the
/// loader's generator; an unreadable tag or an empty list goes to
/// `unresolved`.
fn demand_soundbank(tags_root: &Path, path: &str, kind: BankRequestKind, seed: &mut u32, demand: &mut BankDemand) {
    let file = tags_root.join(format!("{}.soundbank", path.replace('\\', "/")));
    let Ok(tag) = crate::TagFile::read(&file) else {
        demand.unresolved.push(format!("{path}.soundbank: not readable"));
        return;
    };
    let names = soundbank_names(&tag);
    match select_soundbank(&names, seed) {
        Some(name) => demand.push(DemandedBank { name: name.clone(), kind, tag: path.to_owned() }),
        None => demand.unresolved.push(format!("{path}.soundbank: no bank names")),
    }
}

/// The banks a Halo 4 / H2AMP level demands (mission-recovery.md,
/// h2amp-mount.md, map-loading.md): `globals` → `sound globals[0]`'s Init
/// bank (kind 1), its global and extra banks and the campaign or
/// multiplayer bank (kind 4); the scenario's four `Scenario sound bank`
/// slots in order (kind 3); and the zone set's `cinematic soundbank` when
/// its `cinematic zones` mask is nonzero (kind 0). `seed` is the loader's
/// generator state (its native seed is not measured: a preview choice).
pub fn scenario_bank_demand(tags_root: &Path, scenario: &crate::TagFile, zone_set: Option<usize>, multiplayer: bool, mut seed: u32) -> BankDemand {
    let mut demand = BankDemand::default();
    match crate::TagFile::read(tags_root.join("globals/globals.globals")) {
        Ok(globals) => {
            let root = globals.root();
            let sound = root.field_ci("sound globals").and_then(|f| f.as_block()).and_then(|b| b.element(0));
            if let Some(sound) = sound {
                let mode = if multiplayer { "Multiplayer sound bank" } else { "Campaign sound bank" };
                for (name, kind) in [("Init sound bank", BankRequestKind::Init), ("Global sound bank", BankRequestKind::Global), ("Extra sound bank", BankRequestKind::Global), (mode, BankRequestKind::Global)] {
                    if let Some(path) = reference_path(&sound, name) {
                        demand_soundbank(tags_root, &path, kind, &mut seed, &mut demand);
                    }
                }
            } else {
                demand.unresolved.push("globals: no sound globals".to_owned());
            }
        }
        Err(e) => demand.unresolved.push(format!("globals/globals.globals: {e}")),
    }
    let root = scenario.root();
    for slot in ["Scenario sound bank", "Scenario sound bank Number 2", "Scenario sound bank Number 3", "Scenario sound bank Number 4"] {
        if let Some(path) = reference_path(&root, slot) {
            demand_soundbank(tags_root, &path, BankRequestKind::Scenario, &mut seed, &mut demand);
        }
    }
    let zone = zone_set.and_then(|i| root.field_ci("zone sets").and_then(|f| f.as_block()).and_then(|b| b.element(i)));
    if let Some(zone) = zone {
        let mask = zone.field_ci("cinematic zones").and_then(|f| f.value()).and_then(|v| v.int_any()).unwrap_or(0);
        if mask != 0
            && let Some(path) = reference_path(&zone, "cinematic soundbank")
        {
            demand_soundbank(tags_root, &path, BankRequestKind::Cinematic, &mut seed, &mut demand);
        }
    }
    demand
}

/// A sound tag's own bank (`sound bank`), selected like any other
/// soundbank reference; `None` when the sound names none.
pub fn sound_bank_demand(tags_root: &Path, sound: &crate::TagFile, seed: &mut u32) -> Option<DemandedBank> {
    let path = reference_path(&sound.root(), "Sound bank")?;
    let mut demand = BankDemand::default();
    demand_soundbank(tags_root, &path, BankRequestKind::Sound, seed, &mut demand);
    demand.banks.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// mission-recovery.md: the generator is `1664525·seed + 1013904223`
    /// and picks `(seed >> 16) mod count`; an empty list selects nothing.
    #[test]
    fn soundbank_selection_follows_the_loader_generator() {
        let names: Vec<String> = (0..5).map(|i| format!("vfx_explo_fore_large_{i}")).collect();
        let mut seed = 0u32;
        let pick = select_soundbank(&names, &mut seed).cloned();
        assert_eq!(seed, 1_013_904_223);
        assert_eq!(pick, names.get((1_013_904_223u32 >> 16) as usize % 5).cloned());
        let mut seen = std::collections::HashSet::new();
        for s in 0..20u32 {
            let mut seed = s;
            seen.insert(select_soundbank(&names, &mut seed).cloned());
        }
        assert_eq!(seen.len(), 5, "twenty seeds reach every entry (mission-recovery.md)");
        assert!(select_soundbank(&[], &mut seed).is_none());
        let mut demand = BankDemand::default();
        demand.push(DemandedBank { name: "Init".into(), kind: BankRequestKind::Init, tag: "a".into() });
        demand.push(DemandedBank { name: "init".into(), kind: BankRequestKind::Global, tag: "b".into() });
        assert_eq!(demand.names(), vec!["Init".to_owned()]);
        assert_eq!(demand.banks[0].id(), crate::audio::wwise::fnv::hash_name("init"));
    }

    /// A source that cannot be read says which, and why, rather than `None`.
    #[test]
    fn an_unknown_source_is_reported_by_id() {
        let banks = WwiseBanks { pcks: Vec::new(), hirc: HircIndex::new(), embedded: HashMap::new(), streamed: HashMap::new() };
        let error = banks.read_source(1234, true).unwrap_err();
        assert!(error.contains("1234"), "{error}");
    }

    /// End-to-end resolve against the Halo 4 kit (`BLAM_TEST_H4EK`; its
    /// `sound/pc/*.pck` are opened). `BLAM_TEST_WWISE_EVENT` picks another
    /// event.
    #[test]
    #[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
    fn resolves_event_to_pcm() {
        let Some(root) = crate::audio::test_support::h4_tags() else { return };
        let banks = WwiseBanks::open_pc(&root).expect("open wwise banks");
        let event =
            std::env::var("BLAM_TEST_WWISE_EVENT").unwrap_or_else(|_| "play_m30_a_60_sfx".to_owned());
        let pcm = banks.resolve(&event).expect("resolve event");
        eprintln!(
            "{event} -> {} ch, {} Hz, {} frames ({:.2}s)",
            pcm.channels,
            pcm.sample_rate,
            pcm.frame_count(),
            pcm.duration_secs()
        );
        assert!(pcm.frame_count() > 0);
    }

    /// In-engine coverage report (skip-if-absent): walk every `.sound` tag,
    /// read its `Event Name`, and count how many resolve against the banks.
    /// Absences are expected — campaign/DLC events live in on-demand banks not
    /// present in the flat `sound/pc` install. Reads the Halo 4 kit
    /// (`BLAM_TEST_H4EK`).
    #[test]
    #[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
    fn event_coverage_report() {
        let Some(root) = crate::audio::test_support::h4_tags() else { return };
        let banks = WwiseBanks::open_pc(&root).expect("open wwise banks");

        // Recursively collect .sound tags under <root>/sound.
        let mut tags = Vec::new();
        collect_sounds(&root.join("sound"), &mut tags);

        let (mut with_event, mut resolved) = (0usize, 0usize);
        for path in &tags {
            let Ok(tag) = crate::TagFile::read(path) else {
                continue;
            };
            let tag_root = tag.root();
            let Some(field) = tag_root
                .fields()
                .map(|f| f.name().to_owned())
                .find(|n| n.eq_ignore_ascii_case("event name"))
            else {
                continue;
            };
            let Some(event) = tag_root.read_string_id(&field) else {
                continue;
            };
            with_event += 1;
            if banks.has_event(&event) {
                resolved += 1;
            }
        }
        eprintln!(
            "H4 event coverage: {resolved}/{with_event} tags resolve ({} total .sound tags)",
            tags.len()
        );
        assert!(resolved > 0);
    }

    fn collect_sounds(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_sounds(&p, out);
            } else if p.extension().is_some_and(|e| e == "sound") {
                out.push(p);
            }
        }
    }
}
