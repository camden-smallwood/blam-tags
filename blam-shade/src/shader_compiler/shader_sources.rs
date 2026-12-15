//! Where a kit's shader source comes from. blam-shade loads no tags: the
//! host reads them and hands over the text (Baboon's tag reader today, the
//! renderer's later).

use blam_tags::render_method::RenderMethodDefinition;
use std::path::PathBuf;

/// A kit's shader source, read by the host.
pub trait ShaderSources {
    /// The `include file` data of the `hlsl_include` tag at `path` (a tag
    /// path without its extension, `shaders\common_fx`), as stored (its
    /// trailing NULs too); `None` when there is no such tag or field.
    fn hlsl_include(&self, path: &str) -> Option<Vec<u8>>;

    /// The files the `material_shader` tag at `path` embeds (`source shader
    /// files`): each `shader path` and its `shader data` (empty when the
    /// data is missing), in the tag's order, skipping any with no path; the
    /// read's error when the tag cannot be read.
    /// The Halo 3 or Reach `render_method_definition` at `path` (a tag path
    /// without its extension), read with
    /// [`RenderMethodDefinition::read`]; `None` when there is no such tag.
    fn render_method_definition(&self, path: &str) -> Option<RenderMethodDefinition>;

    fn material_shader_files(&self, path: &str) -> Result<Vec<(String, Vec<u8>)>, String>;

    /// The loose kit's tags folder, which keys the load's program memo and
    /// the disk cache; `None` for a source that is not a loose kit, whose
    /// translations are then made every time.
    fn loose_root(&self) -> Option<PathBuf>;
}
