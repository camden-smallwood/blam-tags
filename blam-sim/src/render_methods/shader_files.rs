//! The shader source of a kit, as one job's [`Tags`] give it: what a
//! [`ShaderSession`](blam_shade::shader_library::ShaderSession) translates
//! from. Every read, of a file that is not there too, is in the job's
//! [`TagReadList`](blam_tags::TagReadList), so whoever shows a picture hears
//! of a change to the source it was drawn with.

#[cfg(test)]
#[path = "shader_sweep_tests.rs"]
mod shader_sweep_tests;

use std::sync::Arc;

use blam_shade::shader_compiler::shader_define_gen3::definition_text;
use blam_shade::shader_library::{DEFINITION_FIELD, ShaderFile, ShaderSources, SourceError, SourceText};
use blam_tags::{TagFieldData, TagLoadError};
use blam_tags::render_method::RenderMethodDefinition;

use crate::render_methods::render_method_forms::ShaderText;
use crate::tag_files::Tags;

/// [`ShaderSources`] over a job's tags. An open document counts as the tag it
/// is of, saved or not.
pub struct TagShaderFiles {
    tags: Tags,
}

impl TagShaderFiles {
    pub fn new(tags: &Tags) -> Arc<Self> {
        Arc::new(Self { tags: tags.clone() })
    }

    /// The source the tag `name` of `group` carries.
    fn source(&self, group: &str, name: &str) -> Result<Arc<ShaderText>, SourceError> {
        self.tags.runtime::<ShaderText>((group, name), &()).map_err(|error| source_error(&error))
    }

    /// What `field` of a tag holds.
    fn field(&self, group: [u8; 4], name: &str, field: &str) -> Result<SourceText, SourceError> {
        if group == *b"rmdf" && field == DEFINITION_FIELD {
            let definition = self.tags.runtime::<RenderMethodDefinition>((&group, name), &()).map_err(|error| source_error(&error))?;
            let text = definition_text(&definition).map_err(|why| SourceError::Unreadable(why.into()))?;
            return Ok(SourceText::of(&text));
        }
        let tag = self.tags.tag((&group, name)).map_err(|error| source_error(&error))?;
        let found = tag.root().field_path(field).ok_or(SourceError::Missing)?;
        if let Some(data) = found.as_data() {
            return Ok(SourceText::from_bytes(data));
        }
        // A reference is the path it names: `rasterizer_globals`' explicit
        // shaders name Halo 4's engine shaders.
        match found.value() {
            Some(TagFieldData::TagReference(reference)) => {
                reference.group_tag_and_name.map(|(_, path)| SourceText::of(&path)).ok_or(SourceError::Missing)
            }
            _ => Err(SourceError::Missing),
        }
    }
}

impl ShaderSources for TagShaderFiles {
    fn may_persist(&self, file: &ShaderFile) -> bool {
        match file {
            ShaderFile::Kit(_) => true,
            ShaderFile::Include(name) => self.tags.may_persist(("hlsl_include", name.as_str())),
            ShaderFile::Embedded { shader, .. } => self.tags.may_persist(("material_shader", shader.as_str())),
            ShaderFile::Tag { group, name, .. } => self.tags.may_persist((group, name.as_str())),
        }
    }

    fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
        let text = self.text(file);
        if let (Err(SourceError::Missing), ShaderFile::Include(name) | ShaderFile::Kit(name)) = (&text, file) {
            self.tags.is_missing(name);
        }
        text.map(Arc::new)
    }
}

impl TagShaderFiles {
    fn text(&self, file: &ShaderFile) -> Result<SourceText, SourceError> {
        Ok(match file {
            ShaderFile::Include(name) => {
                let include = self.source("hlsl_include", name)?;
                include.files.first().map(|(_, text)| text.clone()).ok_or(SourceError::Missing)?
            }
            ShaderFile::Embedded { shader, file } => {
                let effect = self.source("material_shader", shader)?;
                if file.is_empty() {
                    let names: Vec<&str> = effect.files.iter().map(|(name, _)| &**name).collect();
                    SourceText::of(&names.join("\n"))
                } else {
                    effect.file(file).cloned().ok_or(SourceError::Missing)?
                }
            }
            ShaderFile::Kit(path) => {
                let file = self.tags.kit_file(path).map_err(|error| source_error(&error))?;
                SourceText::from_bytes(&file.bytes)
            }
            ShaderFile::Tag { group, name, field } => self.field(*group, name, field)?,
        })
    }
}

/// A file that is not there is one thing, one that is there and cannot be read
/// another: the second says why.
fn source_error(error: &TagLoadError) -> SourceError {
    match error {
        TagLoadError::NoReference | TagLoadError::NotFound { .. } => SourceError::Missing,
        TagLoadError::UnknownGroup(_)
        | TagLoadError::Unreadable { .. }
        | TagLoadError::NotUsable { .. }
        | TagLoadError::Changed { .. }
        | TagLoadError::Cyclic { .. }
        | TagLoadError::Cancelled => SourceError::Unreadable(error.to_string().into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::TagKit;
    use crate::tag_files::test_kits::{definitions_root, documents, kit_source_at};
    use blam_tags::game::GameId;
    use blam_tags::test_kits::{TempDir, definition};
    use blam_tags::{TagFieldData, TagFile};

    fn include(text: &str) -> TagFile {
        let mut tag = TagFile::new(definition("halo3_mcc/hlsl_include.json")).unwrap();
        tag.root_mut().field_mut("include file").unwrap().set(TagFieldData::Data(text.as_bytes().to_vec())).unwrap();
        tag
    }

    fn effect(files: &[(&str, &str)]) -> TagFile {
        let mut tag = TagFile::new(definition("halo4_mcc/material_shader.json")).unwrap();
        for (at, (name, text)) in files.iter().enumerate() {
            tag.root_mut().field_mut("source shader files").unwrap().as_block_mut().unwrap().add_element();
            let mut root = tag.root_mut();
            let mut set = |field: &str, value: TagFieldData| {
                root.field_path_mut(&format!("source shader files[{at}]/{field}")).unwrap().set(value).unwrap();
            };
            set("shader path", TagFieldData::LongString((*name).to_owned()));
            set("shader data", TagFieldData::Data(text.as_bytes().to_vec()));
        }
        tag
    }

    fn embedded(shader: &str, file: &str) -> ShaderFile {
        ShaderFile::Embedded { shader: shader.to_owned(), file: file.to_owned() }
    }

    fn text(files: &TagShaderFiles, file: &ShaderFile) -> Result<String, SourceError> {
        files.file(file).map(|source| source.text.to_string())
    }

    #[test]
    fn an_include_is_its_tags_text_and_a_missing_one_is_on_the_list_too() {
        let kit = documents(GameId::Halo3, vec![(b"hlsl", "hlsl\\global", include("float a;\r\nfloat b;\r\n\0"))]);
        let tags = kit.tags();
        let files = TagShaderFiles::new(&tags);
        assert_eq!(text(&files, &ShaderFile::Include("hlsl\\global".to_owned())).as_deref(), Ok("float a;\nfloat b;\n"));
        assert_eq!(text(&files, &ShaderFile::Include("hlsl\\none".to_owned())), Err(SourceError::Missing));
        assert!(!files.may_persist(&ShaderFile::Include("hlsl\\global".to_owned())));
        assert!(files.may_persist(&ShaderFile::Include("hlsl\\none".to_owned())));
        let list = tags.finish();
        for name in ["hlsl\\global", "hlsl\\none"] {
            assert!(list.get(&tags.key((b"hlsl", name)).unwrap()).is_some(), "{name}");
        }
    }

    #[test]
    fn an_effect_lists_its_files_the_main_one_first() {
        const MAIN: &str = "data\\shaders\\a.fx";
        const COMMON: &str = "data\\shaders\\Common.fxh";
        let kit = documents(GameId::Halo4, vec![(b"mats", "shaders\\a", effect(&[(MAIN, "main"), (COMMON, "common")]))]);
        let files = TagShaderFiles::new(&kit.tags());
        assert_eq!(text(&files, &embedded("shaders\\a", "")), Ok(format!("{MAIN}\n{COMMON}")));
        assert!(!files.may_persist(&embedded("shaders\\a", MAIN)));
        assert_eq!(text(&files, &embedded("shaders\\a", "data\\shaders\\common.fxh")).as_deref(), Ok("common"));
        assert_eq!(text(&files, &embedded("shaders\\a", "data\\shaders\\none.fxh")), Err(SourceError::Missing));
        assert_eq!(text(&files, &embedded("shaders\\none", "")), Err(SourceError::Missing));
    }

    #[test]
    fn a_field_of_a_tag_is_there_or_missing() {
        let kit = documents(GameId::Halo3, vec![(b"hlsl", "hlsl\\global", include("a"))]);
        let files = TagShaderFiles::new(&kit.tags());
        let field = |group: &[u8; 4], name: &str, field| ShaderFile::Tag { group: *group, name: name.to_owned(), field };
        assert_eq!(text(&files, &field(b"hlsl", "hlsl\\global", "include file")).as_deref(), Ok("a"));
        assert!(!files.may_persist(&field(b"hlsl", "hlsl\\global", "include file")));
        assert_eq!(text(&files, &field(b"hlsl", "hlsl\\global", "code")), Err(SourceError::Missing));
        assert_eq!(text(&files, &field(b"rmdf", "shaders\\shader", DEFINITION_FIELD)), Err(SourceError::Missing));
    }

    /// A reference field reads as the path it names: Halo 4's engine shaders
    /// are found where `rasterizer_globals`' explicit shaders point.
    #[test]
    fn a_reference_field_is_the_path_it_names() {
        let mut globals = TagFile::new(definition("halo4_mcc/rasterizer_globals.json")).unwrap();
        globals.root_mut().field_mut("explicit shaders").unwrap().as_block_mut().unwrap().add_element();
        let named = blam_tags::TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"mats"), "shaders\\modded\\light".to_owned())) };
        globals.root_mut().field_path_mut("explicit shaders[0]/explicit pixel shader").unwrap().set(TagFieldData::TagReference(named)).unwrap();
        let kit = documents(GameId::Halo4, vec![(b"rasg", "globals\\rasterizer_globals", globals)]);
        let files = TagShaderFiles::new(&kit.tags());
        let field = |field| ShaderFile::Tag { group: *b"rasg", name: "globals\\rasterizer_globals".to_owned(), field };
        assert_eq!(text(&files, &field("explicit shaders[0]/explicit pixel shader")).as_deref(), Ok("shaders\\modded\\light"));
        assert_eq!(text(&files, &field("explicit shaders[0]/explicit vertex shader")), Err(SourceError::Missing), "names nothing");
        assert_eq!(text(&files, &field("explicit shaders[1]/explicit pixel shader")), Err(SourceError::Missing));
    }

    #[test]
    fn a_file_beside_the_tags_is_read_whatever_its_letter_case() {
        let root = TempDir::new("tag-shader-files");
        std::fs::create_dir_all(root.join("tags")).unwrap();
        std::fs::create_dir_all(root.join("Shaders").join("fx")).unwrap();
        std::fs::write(root.join("Shaders").join("fx").join("Common.fx"), b"half4 a;\r\n").unwrap();
        let kit = TagKit::of_source(&kit_source_at(root.join("tags"), GameId::HaloCe), &definitions_root());
        let tags = kit.tags();
        let files = TagShaderFiles::new(&tags);
        assert_eq!(text(&files, &ShaderFile::Kit("shaders\\fx\\common.fx".to_owned())).as_deref(), Ok("half4 a;\n"));
        assert_eq!(text(&files, &ShaderFile::Kit("shaders\\fx\\none.fx".to_owned())), Err(SourceError::Missing));
        assert_eq!(tags.finish().len(), 2);
    }

    /// A job that was called off has not learned that the file is missing.
    #[test]
    fn why_a_file_cannot_be_read_is_kept() {
        assert_eq!(source_error(&TagLoadError::NotFound { file: "a".to_owned() }), SourceError::Missing);
        assert!(matches!(source_error(&TagLoadError::Cancelled), SourceError::Unreadable(_)));
        let unreadable = TagLoadError::Unreadable { file: "a.hlsl_include".to_owned(), why: "cut off".into() };
        assert_eq!(source_error(&unreadable), SourceError::Unreadable("failed to load a.hlsl_include: cut off".into()));
    }
}
