//! The host's copies of tags one load reads in place of their files (its open
//! documents, unsaved edits and all), shared by every reader the load makes:
//! its [`BackendTags`] and its [`TagLoader`]s. A reader that opened the store
//! for itself would pair an edited scenario with the saved one's lighting.
//!
//! The copies are held for the load alone ([`LoadDocuments::finish`]): what
//! the loaded level keeps of its readers goes back to the store, so a later
//! read never answers with a copy the editor has moved past.
//!
//! [`BackendTags`]: crate::tag_files::BackendTags
//! [`TagLoader`]: crate::tag_files::tag_loader::TagLoader

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use crate::tag_files::{TagRead, normalize_tag_path};

/// Copies of tags, and pinned read failures, by group name and normalized
/// path ([`normalize_tag_path`]).
pub(crate) type TagCopies = HashMap<String, HashMap<String, TagRead>>;

/// One load's copies and the reads made beside them (module doc).
#[derive(Clone)]
pub struct LoadDocuments(Arc<Mutex<Option<Held>>>);

struct Held {
    copies: TagCopies,
    /// Every tag asked for, as `group:path`.
    reads: BTreeSet<String>,
}

impl LoadDocuments {
    pub(crate) fn new(copies: TagCopies) -> Self {
        Self(Arc::new(Mutex::new(Some(Held { copies, reads: BTreeSet::new() }))))
    }

    /// The load's copy of `group:path`, if it has one; the read is noted
    /// either way. Nothing once the load has finished.
    pub fn read(&self, group: &str, path: &str) -> Option<TagRead> {
        let mut held = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let held = held.as_mut()?;
        held.reads.insert(format!("{group}:{path}"));
        held.copies.get(group)?.get(&normalize_tag_path(path)).cloned()
    }

    /// The load has ended: let the copies go, and hand on every tag its
    /// readers asked for (`group:path`, sorted). Reads after this go to the
    /// store.
    pub fn finish(&self) -> Vec<String> {
        let held = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        held.map(|held| held.reads.into_iter().collect()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::game_rules::SimRules;
    use crate::tag_files::tag_loader::TagLoader;
    use crate::tag_files::{BackendTags, TagLoadError, test_kits};
    use blam_tags::TagFile;
    use blam_tags::game::GameId;

    /// Both kinds of reader answer from the load's copies, whatever case or
    /// separator names the tag, note what they read, and go back to the store
    /// once the load ends.
    #[test]
    fn a_loads_readers_share_its_copies_until_it_ends() {
        let scenario = Arc::new(TagFile::new(test_kits::definitions_root().join("haloreach_mcc/scenario.json")).unwrap());
        let broken = TagLoadError::NotFound("levels/broken.scenario".into());
        let provider = BackendTags::documents_only(GameId::HaloReach)
            .with_shared_document("scenario", r"levels\open", Arc::clone(&scenario))
            .with_read_failure("scenario", r"levels\broken", broken.clone());
        let documents = provider.share_documents();
        let other = BackendTags::documents_only(GameId::HaloReach).with_load_documents(documents.clone());
        let loader = || TagLoader::new(Arc::clone(provider.backend()), "", SimRules::of_game(Some(GameId::HaloReach)), true).with_load_documents(documents.clone());
        let reader = loader();

        assert!(Arc::ptr_eq(&other.read_tag_shared("scenario", "Levels/Open").unwrap(), &scenario));
        assert!(Arc::ptr_eq(&reader.load("Levels/Open", "scenario", *b"scnr").unwrap(), &scenario));
        assert_eq!(other.read_tag_shared("scenario", r"levels\broken").unwrap_err(), broken);
        assert_eq!(reader.load(r"levels\broken", "scenario", *b"scnr").unwrap_err().to_string(), broken.to_string());
        assert!(reader.load(r"levels\open", "bitmap", *b"bitm").is_err(), "another group's tag of the same path");

        assert_eq!(documents.finish(), [r"bitmap:levels\open", "scenario:Levels/Open", r"scenario:levels\broken"]);
        assert!(other.read_tag_shared("scenario", r"levels\open").is_err());
        assert!(loader().load(r"levels\open", "scenario", *b"scnr").is_err());
        assert_eq!(documents.finish(), Vec::<String>::new(), "a finished load notes nothing more");
    }
}
