//! Open the PC FMOD banks beside the tags tree (`<game>/fmod/pc/`).
//!
//! Campaign dialogue is usually in `english.fsb` (copy from MCC per
//! `fmod/pc/README_LANGUAGES.txt`); music/foley/SFX live in `sfx.fsb`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::fsb5::Fsb5;

pub struct SoundBanks {
    banks: Vec<Arc<Fsb5>>,
    paths: Vec<PathBuf>,
    roles: Vec<BankRole>,
}

/// Non-localized bank name (shared across languages).
const SFX_BANK: &str = "sfx.fsb";

/// Which manifest tree a bank is (classic-language.md: Halo 3, ODST and
/// Reach keep a lookup in the bank its class selects: a multilingual class
/// reads the language bank, a nonlocalized one the SFX bank, and a miss in
/// one is never retried in the other).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BankRole {
    /// A language's bank (`<language>.fsb`; `english.fsb` and
    /// `dialogue.fsb` for the default set).
    Localized,
    /// The shared, nonlocalized `sfx.fsb`.
    Shared,
}

impl BankRole {
    /// The role a sound class's multilingual flag selects.
    pub fn of_class(multilingual: bool) -> Self {
        if multilingual { BankRole::Localized } else { BankRole::Shared }
    }
}

/// The banks a language opens, in resolve order, with their roles: the
/// language bank first so it wins a name clash, then `sfx.fsb`. `None`:
/// the default set (`english.fsb`, `dialogue.fsb`, `sfx.fsb`).
pub fn bank_files(language: Option<&str>) -> Vec<(String, BankRole)> {
    match language {
        Some(lang) => vec![(format!("{lang}.fsb"), BankRole::Localized), (SFX_BANK.to_owned(), BankRole::Shared)],
        None => vec![
            ("english.fsb".to_owned(), BankRole::Localized),
            ("dialogue.fsb".to_owned(), BankRole::Localized),
            (SFX_BANK.to_owned(), BankRole::Shared),
        ],
    }
}

impl SoundBanks {
    /// Localized languages available beside the tags tree: every `<lang>.fsb`
    /// under `<game>/fmod/pc/` except the shared `sfx.fsb`, sorted. Cheap (a
    /// directory scan; no bank is opened).
    pub fn available_languages(tags_root: &Path) -> Vec<String> {
        let base = super::fmod_bank_dir(tags_root);
        let mut langs = Vec::new();
        let Ok(entries) = std::fs::read_dir(&base) else {
            return langs;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Some(stem) = name.strip_suffix(".fsb")
                && !name.eq_ignore_ascii_case(SFX_BANK) {
                    langs.push(stem.to_owned());
                }
        }
        langs.sort();
        langs
    }

    /// Open the default banks (`english.fsb` + `dialogue.fsb` + `sfx.fsb`).
    pub fn open_pc(tags_root: &Path) -> Result<Self, String> {
        Self::open_pc_language(tags_root, None)
    }

    /// Open the banks for a specific language: `<language>.fsb` (localized
    /// dialogue/music) plus the shared `sfx.fsb`, the language bank taking
    /// resolve priority. `language = None` opens the default set
    /// (`english.fsb` + `dialogue.fsb` + `sfx.fsb`).
    pub fn open_pc_language(tags_root: &Path, language: Option<&str>) -> Result<Self, String> {
        Self::open_pc_language_reusing(tags_root, language, &mut |_| None)
    }

    /// [`Self::open_pc_language`], taking each bank file from `cached` when
    /// it has it (an `Arc` another set opened) and opening the rest: a cache
    /// that dropped one language's bank reopens only that file, never the
    /// shared `sfx.fsb` (odst-chunk-cache.md: invalidate what the replaced
    /// bank's generation derived, and nothing else).
    pub fn open_pc_language_reusing(
        tags_root: &Path,
        language: Option<&str>,
        cached: &mut dyn FnMut(&Path) -> Option<Arc<Fsb5>>,
    ) -> Result<Self, String> {
        let base = super::fmod_bank_dir(tags_root);
        let candidates = bank_files(language);
        let mut banks = Vec::new();
        let mut paths = Vec::new();
        let mut roles = Vec::new();
        // One unreadable bank (often a hand-copied language bank) must not
        // hide the others; the first failure is kept to explain an empty set.
        let mut first_error = None;
        for (name, role) in &candidates {
            let p = base.join(name);
            if let Some(bank) = cached(&p) {
                paths.push(p);
                banks.push(bank);
                roles.push(*role);
                continue;
            }
            if !p.exists() {
                continue;
            }
            let bank = match Fsb5::open(&p) {
                Ok(bank) => Arc::new(bank),
                Err(error) => {
                    log::warn!("[audio] {}: skipped, {error}", p.display());
                    if first_error.is_none() {
                        first_error = Some(format!("{}: {error}", p.display()));
                    }
                    continue;
                }
            };
            if !bank.is_vorbis() {
                log::warn!("[audio] {} is not FMOD-Vorbis; skipped", p.display());
                continue;
            }
            paths.push(p);
            banks.push(bank);
            roles.push(*role);
        }
        if banks.is_empty() {
            return Err(first_error.unwrap_or_else(|| format!("no FMOD banks under {}", base.display())));
        }
        log::info!(
            "[audio] opened {} bank(s): {}",
            banks.len(),
            paths
                .iter()
                .map(|p| p.file_name().unwrap_or(p.as_os_str()).to_string_lossy())
                .collect::<Vec<_>>()
                .join(", ")
        );
        Ok(Self { banks, paths, roles })
    }

    pub fn bank_paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// Every opened bank: its path, the shared bank file and its role.
    pub fn opened(&self) -> impl Iterator<Item = (&Path, &Arc<Fsb5>, BankRole)> {
        self.paths.iter().zip(&self.banks).zip(&self.roles).map(|((path, bank), role)| (path.as_path(), bank, *role))
    }

    /// The role of bank `index`.
    pub fn role(&self, index: usize) -> Option<BankRole> {
        self.roles.get(index).copied()
    }

    /// Whether a bank of `role` opened.
    pub fn has_role(&self, role: BankRole) -> bool {
        self.roles.contains(&role)
    }

    /// [`Self::resolve_by_id`] in the banks of `role` only (`None`: every
    /// bank, language first). The class-selected tree is authoritative: an id
    /// missing from it is not looked for in the other (classic-language.md;
    /// Reach routes by the class flag, language-route.md).
    pub fn resolve_by_id_in(&self, id: u32, role: Option<BankRole>) -> Option<(usize, usize)> {
        for (bi, bank) in self.banks.iter().enumerate() {
            if role.is_some_and(|r| self.roles.get(bi) != Some(&r)) {
                continue;
            }
            if let Some(si) = bank.index_of_id(id) {
                return Some((bi, si));
            }
        }
        None
    }

    /// Find a subsound for `sound_rel` (tag path) in the first bank that
    /// contains it. Returns `(bank_index, subsound_index)`.
    pub fn resolve(&self, sound_rel: &str) -> Option<(usize, usize)> {
        for (bi, bank) in self.banks.iter().enumerate() {
            if let Some(si) = bank.resolve_sound(sound_rel) {
                return Some((bi, si));
            }
        }
        None
    }

    /// Resolve a permutation by its `fmod bank subsound id hash` — the engine's
    /// collision-free key (see [`super::fmod_bank_subsound_id_hash`]). Returns
    /// `(bank_index, subsound_index)` from the first bank carrying that id.
    pub fn resolve_by_id(&self, id: u32) -> Option<(usize, usize)> {
        for (bi, bank) in self.banks.iter().enumerate() {
            if let Some(si) = bank.index_of_id(id) {
                return Some((bi, si));
            }
        }
        None
    }

    #[allow(clippy::indexing_slicing, reason = "the index is a bank index resolve or resolve_by_id returned; a stray one is a caller's bug, as with slice indexing")]
    pub fn bank(&self, index: usize) -> &Fsb5 {
        &self.banks[index]
    }

    /// Decode subsound `sub` of bank `bank` to PCM: its bytes read out of the
    /// bank and run through [`super::decode_subsound`] with the subsound's
    /// own channels, rate, Vorbis setup and length. An index pair from
    /// [`resolve`](Self::resolve) or [`resolve_by_id`](Self::resolve_by_id);
    /// one past either list is an error, not a panic.
    pub fn decode(&self, bank: usize, sub: usize) -> Result<super::DecodedPcm, String> {
        let fsb = self.banks.get(bank).ok_or_else(|| format!("no bank {bank}"))?;
        let subsound = fsb.subsounds.get(sub).ok_or_else(|| format!("bank {bank} has no subsound {sub}"))?;
        let data = fsb.read_subsound_data(sub)?;
        super::decode_subsound(&data, subsound.channels, subsound.frequency, subsound.setup_hash, subsound.num_samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bank or subsound past the list is an error from `decode`, not a
    /// panic.
    #[test]
    fn decoding_past_the_list_is_an_error() {
        let banks = SoundBanks {
            banks: Vec::new(),
            paths: vec![PathBuf::from("fmod/pc/english.fsb"), PathBuf::from("fmod/pc/SFX.FSB")],
            roles: vec![BankRole::Localized, BankRole::Shared],
        };
        assert!(banks.decode(0, 0).is_err());
        assert_eq!(banks.resolve_by_id_in(7, Some(BankRole::Shared)), None);
        assert!(banks.has_role(BankRole::Shared));
        assert_eq!(banks.role(1), Some(BankRole::Shared));
    }

    /// The language bank resolves first; the default set has two localized
    /// banks; a class picks its tree.
    #[test]
    fn bank_files_name_each_tree() {
        assert_eq!(bank_files(Some("german")), vec![("german.fsb".to_owned(), BankRole::Localized), ("sfx.fsb".to_owned(), BankRole::Shared)]);
        let default: Vec<BankRole> = bank_files(None).into_iter().map(|(_, role)| role).collect();
        assert_eq!(default, vec![BankRole::Localized, BankRole::Localized, BankRole::Shared]);
        assert_eq!(BankRole::of_class(true), BankRole::Localized);
        assert_eq!(BankRole::of_class(false), BankRole::Shared);
    }

    /// A cached bank file is used as is; a missing folder with nothing
    /// cached is an error.
    #[test]
    fn reusing_takes_cached_files_first() {
        let root = Path::new("/nonexistent/blam-tags-banks-test/tags");
        assert!(SoundBanks::open_pc_language(root, Some("german")).is_err());
        let mut asked = Vec::new();
        let result = SoundBanks::open_pc_language_reusing(root, Some("german"), &mut |path| {
            asked.push(path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
            None
        });
        assert!(result.is_err());
        assert_eq!(asked, vec!["german.fsb".to_owned(), "sfx.fsb".to_owned()]);
    }
}
