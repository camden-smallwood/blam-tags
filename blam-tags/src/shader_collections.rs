//! How H3 tool finds the shader an ASS material names: the kit's
//! `tags\levels\shader_collections.txt` and a search by tag name.
//!
//! H3 MCC tool reads the collections file in `sub_140119790`: each line,
//! after anything from `;` on, is a collection name and a tag directory
//! separated by tabs or spaces. A collection named `*` is the default one
//! that every name is searched in; any other collection is searched only
//! for a material written `<collection> <shader>`. The lookup
//! (`sub_140119F60`) tries that collection first, then each default
//! collection with the whole name, then with the text after the name's
//! first space. A search (`sub_140119540`) walks the collection's
//! directory for an `rm  `-family tag with that name; on several matches
//! the shortest path wins. A name found nowhere is "unable to find shader
//! '%s' anywhere", and the material falls back to `rmsh shaders\invalid`
//! (`sub_140119360`).

use std::path::{Path, PathBuf};

/// A shader tag: its group (an `rm  ` child, such as `rmsh`) and its path
/// relative to the tags folder, without extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderTag {
    pub group_tag: u32,
    pub path: String,
}

impl ShaderTag {
    /// The fallback tool writes for a material whose shader it cannot
    /// find: `rmsh shaders\invalid`.
    pub fn invalid() -> Self {
        Self { group_tag: u32::from_be_bytes(*b"rmsh"), path: r"shaders\invalid".to_owned() }
    }
}

/// Resolves an ASS material's shader name to the tag tool would use.
pub trait ShaderResolver {
    /// The shader `name` resolves to, or `None` when tool would find none.
    fn resolve(&self, name: &str) -> Option<ShaderTag>;

    /// The name an ASS material should carry so that it resolves back to
    /// `shader` (its group and path): by default the tag's own name, which
    /// is what a resolver that knows no collections can offer.
    fn ass_name(&self, shader: &ShaderTag) -> String {
        crate::geometry::shader_basename(&shader.path)
    }
}

/// A resolver that finds nothing, so every material falls back to
/// [`ShaderTag::invalid`] and is reported.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoShaders;

impl ShaderResolver for NoShaders {
    fn resolve(&self, _name: &str) -> Option<ShaderTag> {
        None
    }
}

/// One line of `shader_collections.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderCollection {
    pub name: String,
    /// The tag directory, relative to the tags folder.
    pub directory: String,
}

impl ShaderCollection {
    /// Whether this is a default collection (`*`), searched for every name;
    /// any other is searched only for a name it prefixes.
    pub fn is_default(&self) -> bool {
        self.name == "*"
    }
}

/// Parse `shader_collections.txt`: a collection per line, `;` starting a
/// comment. A line with a name and no directory, or more than two words,
/// is skipped, as tool warns and does not search it.
pub fn parse_shader_collections(text: &str) -> Vec<ShaderCollection> {
    text.lines()
        .filter_map(|line| {
            let line = line.split(';').next().unwrap_or("");
            let mut words = line.split([' ', '\t']).filter(|w| !w.is_empty());
            let (name, directory) = (words.next()?, words.next()?);
            words.next().is_none().then(|| ShaderCollection {
                name: name.to_owned(),
                directory: directory.to_owned(),
            })
        })
        .collect()
}

/// Every group descended from `rm  ` (`shader`, `shader_terrain`, ...) in
/// one game's definitions folder (`definitions/halo3_mcc`), as its name —
/// the extension its tags carry — and its tag, sorted by name. `rm  `
/// itself is not one: tool searches a collection for shaders, and no tag is
/// a bare render method. A folder that cannot be read gives none.
pub fn render_method_groups(game_definitions: &Path) -> Vec<(String, u32)> {
    #[derive(serde::Deserialize)]
    struct Group {
        name: String,
        tag: String,
        #[serde(default)]
        parent_tag: Option<String>,
    }
    let mut parent_of: std::collections::HashMap<u32, (String, Option<u32>)> = Default::default();
    let Ok(entries) = std::fs::read_dir(game_definitions) else { return Vec::new() };
    for entry in entries.flatten() {
        let path = entry.path();
        let is_group = path.extension().is_some_and(|ext| ext == "json")
            && !path.file_name().is_some_and(|name| name.to_string_lossy().starts_with('_'));
        if !is_group {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(group) = serde_json::from_slice::<Group>(&bytes) else { continue };
        let Some(tag) = crate::parse_group_tag(&group.tag) else { continue };
        parent_of.insert(tag, (group.name, group.parent_tag.as_deref().and_then(crate::parse_group_tag)));
    }
    let render_method = u32::from_be_bytes(*b"rm  ");
    let mut out: Vec<(String, u32)> = parent_of
        .iter()
        .filter(|(tag, _)| **tag != render_method)
        .filter(|(tag, _)| {
            // A parent chain is a few groups deep; the bound keeps a cycle in
            // hand-edited definitions from hanging.
            let mut at = parent_of.get(tag).and_then(|(_, parent)| *parent);
            for _ in 0..16 {
                match at {
                    Some(parent) if parent == render_method => return true,
                    Some(parent) => at = parent_of.get(&parent).and_then(|(_, p)| *p),
                    None => return false,
                }
            }
            false
        })
        .map(|(tag, (name, _))| (name.clone(), *tag))
        .collect();
    out.sort();
    out
}

/// A kit's shader collections and the `rm  `-family tags under them.
#[derive(Debug, Clone)]
pub struct ShaderCollections {
    collections: Vec<ShaderCollection>,
    /// Every collection's tags: (collection index, path without extension,
    /// lowercased name, group).
    tags: Vec<(usize, String, String, u32)>,
}

impl ShaderCollections {
    /// Read `<tags>/levels/shader_collections.txt` and index every tag under
    /// each collection's directory whose extension is one of
    /// `render_method_groups` (each `rm  ` child group's extension and tag,
    /// such as `("shader", rmsh)`). A missing file gives no collections.
    pub fn read(tags: &Path, render_method_groups: &[(&str, u32)]) -> Self {
        let text = std::fs::read_to_string(tags.join("levels").join("shader_collections.txt")).unwrap_or_default();
        Self::from_collections(tags, parse_shader_collections(&text), render_method_groups)
    }

    /// Index the tags under `collections` in the `tags` folder.
    pub fn from_collections(
        tags: &Path,
        collections: Vec<ShaderCollection>,
        render_method_groups: &[(&str, u32)],
    ) -> Self {
        let mut found = Vec::new();
        for (index, collection) in collections.iter().enumerate() {
            let directory = tags.join(collection.directory.replace('\\', std::path::MAIN_SEPARATOR_STR));
            let mut stack: Vec<PathBuf> = vec![directory];
            while let Some(dir) = stack.pop() {
                let Ok(entries) = std::fs::read_dir(&dir) else { continue };
                for entry in entries.flatten() {
                    let path = entry.path();
                    if entry.file_type().is_ok_and(|t| t.is_dir()) {
                        stack.push(path);
                        continue;
                    }
                    let Some(extension) = path.extension().and_then(|e| e.to_str()) else { continue };
                    let Some(&(_, group)) =
                        render_method_groups.iter().find(|(e, _)| e.eq_ignore_ascii_case(extension))
                    else {
                        continue;
                    };
                    let Ok(relative) = path.with_extension("").strip_prefix(tags).map(Path::to_path_buf) else {
                        continue;
                    };
                    let relative: Vec<String> =
                        relative.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                    let name = relative.last().cloned().unwrap_or_default().to_ascii_lowercase();
                    found.push((index, relative.join("\\"), name, group));
                }
            }
        }
        // A stable order, so "first of the shortest" does not depend on
        // the order the file system lists a directory in.
        found.sort();
        Self { collections, tags: found }
    }

    /// The collections, in file order.
    pub fn collections(&self) -> &[ShaderCollection] {
        &self.collections
    }

    /// The tag in collection `index` named `name` (case folded, as the
    /// Windows file system tool runs on folds it); on several matches the
    /// shortest path, the first of those in path order.
    fn search(&self, index: usize, name: &str) -> Option<ShaderTag> {
        let name = name.to_ascii_lowercase();
        self.tags
            .iter()
            .filter(|(c, _, n, _)| *c == index && *n == name)
            .min_by_key(|(_, path, _, _)| path.len())
            .map(|(_, path, _, group)| ShaderTag { group_tag: *group, path: path.clone() })
    }
}

impl ShaderResolver for ShaderCollections {
    /// The tag's own name when that resolves to `shader`; otherwise
    /// `<collection> <name>` for the first collection, in file order, under
    /// which tool's lookup finds exactly `shader` (as H3 tool reads such a
    /// name, see the module docs). A shader no name reaches keeps its own
    /// name, which tool then reports and replaces with `shaders\invalid`.
    fn ass_name(&self, shader: &ShaderTag) -> String {
        let name = crate::geometry::shader_basename(&shader.path);
        let reaches = |candidate: &str| {
            self.resolve(candidate).is_some_and(|found| {
                found.group_tag == shader.group_tag && found.path.eq_ignore_ascii_case(&shader.path)
            })
        };
        if reaches(&name) {
            return name;
        }
        self.collections
            .iter()
            .filter(|collection| !collection.is_default())
            .map(|collection| format!("{} {name}", collection.name))
            .find(|candidate| reaches(candidate))
            .unwrap_or(name)
    }

    fn resolve(&self, name: &str) -> Option<ShaderTag> {
        if name.is_empty() || name == "none" {
            return None;
        }
        // `<collection> <shader>`: that collection first.
        let mut after_space = None;
        for (index, collection) in self.collections.iter().enumerate() {
            if collection.is_default() {
                continue;
            }
            let Some(rest) = name.strip_prefix(collection.name.as_str()).and_then(|r| r.strip_prefix(' ')) else {
                continue;
            };
            if let Some(tag) = self.search(index, rest) {
                return Some(tag);
            }
            after_space = Some(rest);
            break;
        }
        let after_space = after_space.or_else(|| name.split_once(' ').map(|(_, r)| r).filter(|r| !r.is_empty()));
        self.collections.iter().enumerate().filter(|(_, c)| c.is_default()).find_map(|(index, _)| {
            self.search(index, name)
                .or_else(|| after_space.and_then(|rest| self.search(index, rest)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader types are found by their parent, `rm  ` itself is not one,
    /// and a group outside the family is not either.
    #[test]
    fn render_method_groups_are_the_shader_types_not_render_method_itself() {
        let groups = render_method_groups(&crate::test_kits::definitions_root().join("halo3_mcc"));
        let tag = |t: &[u8; 4]| u32::from_be_bytes(*t);
        assert!(groups.contains(&("shader".to_owned(), tag(b"rmsh"))), "{groups:?}");
        assert!(groups.contains(&("shader_terrain".to_owned(), tag(b"rmtr"))), "{groups:?}");
        assert!(!groups.iter().any(|(_, group)| *group == tag(b"rm  ")));
        assert!(!groups.iter().any(|(_, group)| *group == tag(b"bitm")));
        assert!(render_method_groups(Path::new("no such definitions folder")).is_empty());
    }

    #[test]
    fn collections_parse_with_comments_and_skip_bad_lines() {
        let parsed = parse_shader_collections(
            "; a comment\n*\t\tlevels\\shared\\shaders\n\ng\t scenarios\\shaders\\generic ; trailing\nlonely\nthree words here\n",
        );
        assert_eq!(
            parsed,
            vec![
                ShaderCollection { name: "*".into(), directory: r"levels\shared\shaders".into() },
                ShaderCollection { name: "g".into(), directory: r"scenarios\shaders\generic".into() },
            ]
        );
        assert!(parsed[0].is_default() && !parsed[1].is_default());
    }

    /// A prefixed name searches its collection; a plain name only the
    /// default ones, then the text after its first space; the shortest
    /// path wins; and nothing is found outside a collection's directory.
    #[test]
    fn a_name_resolves_as_tool_searches_it() {
        let tags = std::env::temp_dir().join(format!("blam-tags-shader-collections-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tags);
        for file in [
            "levels/shared/shaders/deep/rock.shader",
            "levels/shared/shaders/rock.shader",
            "levels/shared/shaders/metal.shader_terrain",
            "scenarios/shaders/generic/glass.shader",
            "elsewhere/lonely.shader",
        ] {
            let path = tags.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"").unwrap();
        }
        let groups = [("shader", u32::from_be_bytes(*b"rmsh")), ("shader_terrain", u32::from_be_bytes(*b"rmtr"))];
        let collections = parse_shader_collections("*\tlevels\\shared\\shaders\ng\tscenarios\\shaders\\generic\n");
        let kit = ShaderCollections::from_collections(&tags, collections, &groups);
        let found = |name: &str| kit.resolve(name).map(|tag| tag.path);
        assert_eq!(found("rock").as_deref(), Some(r"levels\shared\shaders\rock"));
        assert_eq!(found("ROCK").as_deref(), Some(r"levels\shared\shaders\rock"));
        assert_eq!(kit.resolve("metal").map(|t| t.group_tag), Some(u32::from_be_bytes(*b"rmtr")));
        assert_eq!(found("g glass").as_deref(), Some(r"scenarios\shaders\generic\glass"));
        assert_eq!(found("glass"), None, "a prefix-only collection is not searched for a plain name");
        assert_eq!(found("g rock").as_deref(), Some(r"levels\shared\shaders\rock"));
        assert_eq!(found("anything rock").as_deref(), Some(r"levels\shared\shaders\rock"));
        assert_eq!(found("lonely"), None);
        assert_eq!(found("none"), None);
        let _ = std::fs::remove_dir_all(&tags);
    }

    /// An exported material name resolves back to the shader it came from:
    /// bare when the default collection finds it, collection-qualified when
    /// only a prefixed collection does, and the first such collection whose
    /// lookup lands on that very tag (an earlier collection of the same name
    /// that holds a different tag would steal it).
    #[test]
    fn an_exported_name_resolves_back_to_its_shader() {
        let tags = std::env::temp_dir().join(format!("blam-tags-shader-ass-names-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tags);
        for file in [
            "levels/shared/shaders/rock.shader",
            "levels/solo/jungle/shaders/moss.shader",
            "levels/solo/jungle/shaders/rock.shader",
            "scenarios/shaders/shared/shaders/moss.shader",
            "levels/elsewhere/lonely.shader",
        ] {
            let path = tags.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"").unwrap();
        }
        let rmsh = u32::from_be_bytes(*b"rmsh");
        let collections = parse_shader_collections(
            "*\tlevels\\shared\\shaders\nshared\tscenarios\\shaders\\shared\\shaders\njun\tlevels\\solo\\jungle\n",
        );
        let kit = ShaderCollections::from_collections(&tags, collections, &[("shader", rmsh)]);
        let name = |path: &str| kit.ass_name(&ShaderTag { group_tag: rmsh, path: path.to_owned() });
        assert_eq!(name(r"levels\shared\shaders\rock"), "rock");
        assert_eq!(name(r"levels\solo\jungle\shaders\rock"), "jun rock");
        assert_eq!(name(r"levels\solo\jungle\shaders\moss"), "jun moss");
        assert_eq!(name(r"scenarios\shaders\shared\shaders\moss"), "shared moss");
        assert_eq!(name(r"levels\elsewhere\lonely"), "lonely", "no collection reaches it");
        for path in [r"levels\solo\jungle\shaders\rock", r"scenarios\shaders\shared\shaders\moss"] {
            assert_eq!(kit.resolve(&name(path)).map(|tag| tag.path).as_deref(), Some(path));
        }
        assert_eq!(NoShaders.ass_name(&ShaderTag { group_tag: rmsh, path: r"a\b\c".into() }), "c");
        let _ = std::fs::remove_dir_all(&tags);
    }
}
