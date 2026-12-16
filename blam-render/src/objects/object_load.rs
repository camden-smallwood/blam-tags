//! An object, `.model` or geometry tag loaded for the level and object
//! views: the simulation's load
//! ([`blam_sim::tag_files::object_load::load_object`]) through a loader the
//! renderer made ([`crate::host::loader_for`], the kit's root named), held
//! with a fresh load identity from the host's counter.
//!
//! The host's default ([`crate::host::RenderHost::load_object`]); a host
//! with its own documents and settings loads them its own way through the
//! same load.

use std::any::Any;
use std::sync::Arc;

use blam_sim::models::models::LoadedObject;
use blam_sim::tag_files::object_load::ObjectLoadSettings;
use blam_tags::TagFile;
use blam_tags::tag_file_backends::{TagEntry, TagSource};
use blam_tags::text::TagNameIndex;

use blam_sim::tag_files::object_load::HostObject;

/// An object [`load_object`] loaded, as the renderer holds it.
pub struct EngineObject {
    object: LoadedObject,
    geometry_id: u64,
}

impl HostObject for EngineObject {
    fn object(&self) -> &LoadedObject {
        &self.object
    }

    fn geometry_id(&self) -> u64 {
        self.geometry_id
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `tag` (listed as `entry`) loaded from `source` as `settings` say, with a
/// fresh load identity from `host`'s counter.
pub fn load_host_object(
    host: &crate::host::Host,
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    settings: &ObjectLoadSettings,
) -> Result<Arc<dyn HostObject>, String> {
    let object = load_object(host, tag, entry, names, source, settings)?;
    Ok(Arc::new(EngineObject { object, geometry_id: host.next_geometry_id() }))
}

/// `tag` (listed as `entry`) loaded from `source` as `settings` say, through
/// a loader the renderer made, reading what it names through the host.
pub fn load_object(
    host: &crate::host::Host,
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    settings: &ObjectLoadSettings,
) -> Result<LoadedObject, String> {
    let mut loader = crate::host::loader_for(host, source, settings.game_shaders);
    crate::host::set_kit_root(&mut loader, settings.kit_root.clone());
    blam_sim::tag_files::object_load::load_object(&**host, loader, tag, entry, names, source, settings)
}
