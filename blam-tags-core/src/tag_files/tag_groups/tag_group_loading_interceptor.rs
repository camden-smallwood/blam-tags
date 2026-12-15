//! Who gets to answer a tag load first: the tools' instance loader
//! redirectors (reach-tool_faux `tag_groups_internal.h:140-159`,
//! `c_tag_instance_loader` / `c_tag_instance_loader_redirector`).
//! `tag_load_into_instance` asks the redirectors registered with
//! `tag_groups_register_instance_loader` (`0x140A091B0`) from the highest
//! priority down, and the first that returns a loader loads the tag
//! (`tag_groups.cpp:2668-2690`). The lowest is the default
//! (`tag_group_loading_interceptor_default.cpp`), whose loader reads the tag
//! through the tag files; here that is the instance table itself
//! ([`TagInstances`](super::tag_instances::TagInstances)), reading through
//! the store's [`TagFilesBackend`].
//!
//! The tools split each into a redirector and the loader it hands out, which
//! only manages the loader's allocation; here they are one trait.

use std::path::Path;
use std::sync::Arc;

use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_files_sync::TagFileStamp;
use crate::tag_files::{TagFileName, TagFilesBackend, TagFilesError};

/// How a tag is loaded (`e_load_tag_flag`, `tag_groups_internal.h:47`; the
/// tools' names, which are provisional there too).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoadTagFlags(u16);

impl LoadTagFlags {
    /// None set.
    pub const NONE: Self = Self(0);
    /// `_load_tag_for_editor_bit`: loaded for editing. The caller takes its
    /// own copy of the tag, so a fresh read is not kept.
    pub const FOR_EDITOR: Self = Self(1 << 0);
    /// `_load_tag_dont_report_missing_bit`: a missing file isn't reported.
    pub const DONT_REPORT_MISSING: Self = Self(1 << 1);
    /// `_load_tag_dont_resolve_references_bit`: its references aren't loaded.
    pub const DONT_RESOLVE_REFERENCES: Self = Self(1 << 2);
    /// `_load_tag_unique_bit`: a new instance even if one of that name is
    /// loaded.
    pub const UNIQUE: Self = Self(1 << 3);
    /// `_load_tag_dont_postprocess_bit`: its postprocess procs aren't run
    /// (every raw load is this).
    pub const DONT_POSTPROCESS: Self = Self(1 << 6);
    /// `_load_tag_dont_replace_missing_bit`: a missing tag isn't replaced by
    /// its group's missing-tag proc.
    pub const DONT_REPLACE_MISSING: Self = Self(1 << 7);

    /// Whether every flag in `other` is set.
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for LoadTagFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// A loader's answer (`load_tag_instance`'s out parameters): the tag, whether
/// it may be written back, and what its file looked like, where known.
#[derive(Clone)]
pub struct LoadedInstance {
    pub tag: Arc<TagFile>,
    pub read_only: bool,
    pub stamp: Option<TagFileStamp>,
}

/// One registered loader (`c_tag_instance_loader_redirector` with its
/// `c_tag_instance_loader`).
pub trait TagInstanceLoader: Send + Sync {
    /// Its name (`get_name`), as observers are told who answered.
    fn name(&self) -> &'static str;

    /// The tag `tag` of `backend`, if this loader answers for it; `None`: not
    /// this loader's, and the next priority (finally the instance table)
    /// answers. `path` is the file the store keeps it in, where it is a file.
    fn load_tag_instance(
        &self,
        backend: &dyn TagFilesBackend,
        tag: &TagFileName,
        path: Option<&Path>,
        flags: LoadTagFlags,
    ) -> Option<Result<LoadedInstance, TagFilesError>>;
}
