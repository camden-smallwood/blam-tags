//! What is told about tag loads: the tools' `c_tag_groups_observer`
//! (reach-tool_faux `tag_groups_internal.h:161`), whose `on_tag_loaded` and
//! `on_tag_get` slots are the two kept here. A host records which tags a
//! piece of work read through them, as the tools' dependency tracking does
//! (`tag_group_dependencies_register_tag_get`).

use std::path::Path;
use std::sync::Arc;

use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::{TagFileName, TagFilesBackend};

/// An observer of tag loads, registered with
/// [`TagInstances::register_observer`](super::tag_instances::TagInstances::register_observer).
pub trait TagGroupsObserver: Send + Sync {
    /// `tag` of `backend` was read and parsed into a new instance
    /// (`on_tag_loaded`).
    fn on_tag_loaded(&self, backend: &dyn TagFilesBackend, tag: &TagFileName, loaded: &Arc<TagFile>) {
        let _ = (backend, tag, loaded);
    }

    /// `tag` of `backend` was asked for (`on_tag_get`), whatever the answer:
    /// `answered_by` names the registered loader that answered, `None` for
    /// the instance table. `path` is its file, where it is a file.
    fn on_tag_get(&self, backend: &dyn TagFilesBackend, tag: &TagFileName, path: Option<&Path>, answered_by: Option<&str>) {
        let _ = (backend, tag, path, answered_by);
    }
}
