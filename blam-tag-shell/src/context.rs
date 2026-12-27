//! CLI-level session state.
//!
//! [`CliContext`] is threaded through every command's `run`. For
//! tag-bound commands the driver loads the target tag into
//! [`CliContext::loaded`] before dispatching; commands mutate through
//! the facade and set [`LoadedTag::dirty`]; the driver or the command
//! decides when to persist.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use blam_tags::tag_files::tag_files_dx9::{read_classic_tag_file_vec, ClassicHeader};
use blam_tags::tag_files::tag_group_layout::TagLayout;
use blam_tags::monolithic::MonolithicCache;
use blam_tags::paths::{derive_tags_root, resolve_tag_path};
use blam_tags::text::{self, FormatOptions};
use blam_tags::{TagFieldData, TagFile, TagReferenceData};

use blam_tags::text::TagNameIndex;

/// Per-invocation session state — the loaded tag (if any), the
/// REPL navigation prefix, and the loaded `_meta.json` tag index.
/// Threaded through every command's `run`.
pub struct CliContext {
    /// The tag the next command will operate on. `None` when no tag
    /// is loaded (one-shot mode pre-load, or REPL `close` state).
    pub loaded: Option<LoadedTag>,
    /// REPL navigation prefix — each segment is a path fragment the
    /// user entered via `edit-block`. Empty in one-shot mode and at
    /// the Tag context in the REPL. Commands concatenate this with
    /// the user-supplied path to produce the actual field-path.
    pub nav: Vec<String>,
    /// Game identifier (e.g. `"haloreach_mcc"`). Set once at startup
    /// from the global `--game` flag and used to scope schema lookups
    /// and the [`TagNameIndex`]. `None` when invoked without `--game` —
    /// in that mode read commands work using each tag's embedded
    /// `blay` schema and tag-reference rendering falls back to raw
    /// 4-byte group tags; write/create commands that need an external
    /// JSON schema (`new`, `import`, `jms-to-*`, the stream commands)
    /// error out asking for `--game`.
    pub game: Option<String>,
    /// group_tag ↔ group-name index loaded from
    /// `definitions/<game>/_meta.json`. Empty default when no
    /// `--game` is provided — render paths show the raw group tag in
    /// place of the friendly group name.
    pub tag_index: TagNameIndex,
    /// Opened monolithic tag cache, when the global `--cache` flag
    /// is set. Reads of tag-file arguments resolve through this
    /// instead of opening files on disk.
    pub cache: Option<MonolithicCache>,
    /// Leave a mutation pending until an explicit `save`, rather than writing
    /// the tag after every command. The REPL sets it: one load, N edits, one
    /// save, and `revert` can discard. One-shot mode leaves it off, and each
    /// mutating invocation saves.
    pub defer_saves: bool,
}

/// A parsed tag plus the path it came from, with a dirty flag for
/// REPL save-prompt logic.
pub struct LoadedTag {
    /// Path the tag was read from. Used as the default save target.
    pub path: PathBuf,
    /// Parsed tag tree.
    pub tag: TagFile,
    /// `true` once a command has mutated the tag without persisting.
    pub dirty: bool,
    /// [`CliContext::defer_saves`] when the tag was loaded.
    pub defer: bool,
}

/// The folder the shell reads definitions from, relative to where it runs.
pub const DEFINITIONS_DIR: &str = "definitions";

impl CliContext {
    /// `definitions/<game>/<file>`: one definition file for `game`.
    pub fn definitions_path(game: &str, file: &str) -> PathBuf {
        Path::new(DEFINITIONS_DIR).join(game).join(file)
    }

    /// Build a context for the given game. When `game` is `Some`,
    /// eagerly loads `definitions/<game>/_meta.json` — errors if that
    /// file is missing or malformed. When `game` is `None`,
    /// initializes with an empty [`TagNameIndex`]; read commands keep
    /// working (using each tag's embedded `blay`) while write
    /// commands that need external schemas surface a typed error at
    /// dispatch time.
    pub fn new(game: Option<&str>, cache: Option<&str>) -> Result<Self> {
        let (game, tag_index) = match game {
            Some(g) => (Some(g.to_owned()), TagNameIndex::load_game_folder(Path::new(DEFINITIONS_DIR), g)?),
            None => (None, TagNameIndex::default()),
        };
        let cache = match cache {
            Some(p) => Some(
                MonolithicCache::open(p)
                    .map_err(|e| anyhow::anyhow!("failed to open cache {p}: {e}"))?,
            ),
            None => None,
        };
        Ok(Self { loaded: None, nav: Vec::new(), game, tag_index, cache, defer_saves: false })
    }

    /// One value as one line, as the shell prints it: decimal integers
    /// unless `hex`, angles in radians, `NONE` for an unset reference, and
    /// references named by the [`TagNameIndex`].
    pub fn format_value(&self, value: &TagFieldData, hex: bool) -> String {
        text::format_value(&self.tag_index, value, FormatOptions { hex, ..FormatOptions::default() })
    }

    /// One value as JSON, references spelled as [`Self::format_value`]
    /// spells them and an unset one as `null`.
    pub fn value_to_json(&self, value: &TagFieldData) -> serde_json::Value {
        text::value_to_json(&self.tag_index, value)
    }

    /// A tag reference as `<path>.<group name>` (or `<group tag>:<path>`
    /// when the index lacks the group), `NONE` when unset.
    pub fn format_reference(&self, reference: &TagReferenceData) -> String {
        let mut out = String::new();
        // Writing into a `String` cannot fail.
        let _ = text::write_tag_reference(&mut out, &self.tag_index, reference, "NONE");
        out
    }

    /// Return the game identifier, or an error referencing the
    /// requested command. Used by write/create commands that need an
    /// external JSON schema and can't fall back to embedded layouts.
    pub fn require_game(&self, cmd: &str) -> Result<&str> {
        self.game.as_deref().with_context(|| {
            format!("`{cmd}` needs a `--game` (e.g. `--game halo3_mcc`) to locate its schema")
        })
    }

    /// The `<stem>.json` definition file for the `--game`, which a schema-driven
    /// command `cmd` writes against: an error if no game was given or the file
    /// is missing (the CLI reads `definitions/` from the working directory).
    pub fn require_schema(&self, cmd: &str, stem: &str) -> Result<PathBuf> {
        let game = self.require_game(cmd)?;
        let schema = Self::definitions_path(game, &format!("{stem}.json"));
        if !schema.exists() {
            anyhow::bail!(
                "schema not found: {} (run from the workspace root, or check `definitions/{}/`)",
                schema.display(),
                game,
            );
        }
        Ok(schema)
    }

    /// Load `path` into [`Self::loaded`] and reset [`Self::nav`] to
    /// the root. Replaces any currently-loaded tag without prompting
    /// — dirty-state handling is the caller's job.
    ///
    /// When [`Self::cache`] is set, the path is interpreted as a
    /// cache-relative tag path with extension (e.g.
    /// `objects/elite/elite.biped`). Otherwise it's a filesystem
    /// path.
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let (tag, source_path) = if let Some(cache) = &self.cache {
            let (group_tag, name) = self.split_cache_tag_path(path)?;
            let tag = cache
                .read_tag_by_name(group_tag, &name)
                .map_err(|e| anyhow::anyhow!("failed to load `{}` from cache: {e}", path.display()))?;
            (tag, path.to_path_buf())
        } else {
            let tag = self.read_tag_file(path)?;
            (tag, path.to_path_buf())
        };
        self.loaded = Some(LoadedTag { path: source_path, tag, dirty: false, defer: self.defer_saves });
        self.nav.clear();
        Ok(())
    }

    /// Read a tag from the filesystem, routing classic (Halo CE / H2)
    /// tags through the JSON-def synthesized layout and everything else
    /// through the MCC reader.
    ///
    /// Classic tags have no embedded `blay`; they're recognized by the
    /// engine word at offset 60 ([`ClassicHeader::parse`]). The group is
    /// taken from the **header's group tag** (offset 36), resolved to a
    /// group name via the `--game` [`TagNameIndex`], and its
    /// `definitions/<game>/<name>.json` def is synthesized into a layout.
    pub fn read_tag_file(&self, path: &Path) -> Result<TagFile> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read {}", path.display()))?;

        if let Some((header, _engine)) = ClassicHeader::parse(&bytes) {
            let group_tag = u32::from_be_bytes(header.group_tag);
            let game = self.game.as_deref().context(
                "classic Halo CE / Halo 2 tags carry no embedded layout — pass a `--game` \
                 (e.g. `--game haloce_mcc`) so the JSON definition can be located",
            )?;
            let name = self.tag_index.name_for(group_tag).with_context(|| {
                format!(
                    "no group definition for group tag {:?} in definitions/{game}/",
                    String::from_utf8_lossy(&header.group_tag).trim_end()
                )
            })?;
            let def_path = Self::definitions_path(game, &format!("{name}.json"));
            let layout = TagLayout::from_json(&def_path).map_err(|e| {
                anyhow::anyhow!("failed to load classic layout {}: {e}", def_path.display())
            })?;
            return read_classic_tag_file_vec(bytes, layout).map_err(|e| {
                anyhow::anyhow!("failed to decode classic tag {}: {e}", path.display())
            });
        }

        // The bytes are already read; reading the file again costs a second
        // pass over a large tag and could see a different file.
        TagFile::read_from_vec(bytes).map_err(|e| anyhow::anyhow!("failed to load tag file: {e}"))
    }

    /// Split a `--cache`-mode tag path like
    /// `objects/elite/elite.biped` into `(group_tag, cache_relative_name)`.
    /// Tries the [`TagNameIndex`] first (matching `biped` → `bipd`) so
    /// users can write the friendly extension when `--game` is set;
    /// falls back to a literal 4-char ASCII group tag otherwise.
    fn split_cache_tag_path(&self, path: &Path) -> Result<(u32, String)> {
        let s = path
            .to_str()
            .with_context(|| format!("non-UTF-8 cache path {}", path.display()))?;
        let (name, ext) = s
            .rsplit_once('.')
            .with_context(|| format!("cache path `{s}` missing group extension"))?;
        let group_tag = self.tag_index.group_tag_for(ext).or_else(|| blam_tags::parse_group_tag(ext))
            .with_context(|| {
                format!(
                    "cache path `{s}` has unrecognized group extension `.{ext}` \
                     (pass `--game` to use the friendly name, or use the 4-char tag like `.bipd`)",
                )
            })?;
        let name = name.replace('/', "\\");
        Ok((group_tag, name))
    }

    /// Resolve a tag reference (a relative tag-path like
    /// `objects\elite\elite` plus a group extension like
    /// `"render_model"`) to a parsed [`TagFile`]. Dispatches on
    /// cache-vs-filesystem mode:
    ///
    /// - **`--cache` set:** looks the tag up by `(group_tag, name)`
    ///   in the monolithic cache. The group tag is resolved from
    ///   `group_ext` via [`TagNameIndex`] (friendly name) first, then
    ///   [`blam_tags::parse_group_tag`] (4-char ASCII) as a fallback.
    /// - **filesystem mode:** derives a `tags/` root from the
    ///   currently-loaded tag's path and reads
    ///   `<tags_root>/<rel>.<ext>`.
    ///
    /// Used by `extract-geometry` / `extract-animation` / etc. to
    /// resolve child references (`hlmt` → `mode`/`coll`/`phmo`,
    /// `mode` → `jmad`/`bitm`, etc.).
    pub fn load_referenced_tag(&self, rel_path: &str, group_ext: &str) -> Result<TagFile> {
        if let Some(cache) = &self.cache {
            let group_tag = self
                .tag_index
                .group_tag_for(group_ext)
                .or_else(|| blam_tags::parse_group_tag(group_ext))
                .with_context(|| {
                    format!(
                        "unknown group `{group_ext}` (pass `--game` to use the friendly name)",
                    )
                })?;
            return cache.read_tag_by_name(group_tag, rel_path).map_err(|e| {
                anyhow::anyhow!("failed to load {group_ext}:{rel_path} from cache: {e}")
            });
        }

        let loaded = self.loaded("load_referenced_tag")?;
        // A Speartest reference is a bare name: the tag is in its group's
        // folder, `<kit>/<group>/<name>`, beside the folder of the tag loaded.
        if loaded.tag.speartest_name().is_some() {
            let kit = loaded.path.parent().and_then(Path::parent).context(
                "a Speartest tag must be in its group's folder for its references to be found",
            )?;
            return self.read_tag_file(&kit.join(group_ext).join(rel_path));
        }
        let tags_root = derive_tags_root(&loaded.path).context(
            "failed to derive tags root from input path — input must live under a `tags/` directory \
             (or pass `--cache` to read from a monolithic cache)",
        )?;
        let path = resolve_tag_path(&tags_root, rel_path, group_ext);
        // Route through `read_tag_file` (not the MCC-only `TagFile::read`)
        // so referenced classic CE/H2 tags decode via the classic path.
        self.read_tag_file(&path)
    }

    /// Immutable borrow of the loaded tag. Context is the command
    /// name for the error message when nothing is loaded.
    pub fn loaded(&self, cmd: &str) -> Result<&LoadedTag> {
        self.loaded
            .as_ref()
            .with_context(|| format!("`{cmd}` needs a loaded tag"))
    }

    /// Mutable borrow of the loaded tag.
    pub fn loaded_mut(&mut self, cmd: &str) -> Result<&mut LoadedTag> {
        self.loaded
            .as_mut()
            .with_context(|| format!("`{cmd}` needs a loaded tag"))
    }

    /// Resolve a user-supplied path against the current navigation
    /// prefix. Paths starting with `/` are absolute (nav stripped);
    /// everything else is concatenated onto the nav prefix.
    pub fn resolve_path(&self, user_path: &str) -> String {
        if let Some(rest) = user_path.strip_prefix('/') {
            rest.to_string()
        } else if self.nav.is_empty() {
            user_path.to_string()
        } else if user_path.is_empty() {
            self.nav.join("/")
        } else {
            format!("{}/{}", self.nav.join("/"), user_path)
        }
    }
}

impl LoadedTag {
    /// Write the tag to `dest` (or back to [`Self::path`] if `dest` is
    /// `None`). Clears the dirty flag on success.
    pub fn save(&mut self, dest: Option<&Path>) -> Result<PathBuf> {
        // A tag out of a monolithic build (`--cache`) carries a cache-relative
        // path, so a plain save would write a stray file under the working
        // directory; a big-endian MCC tag has no little-endian round-trip. The
        // engine owns the list, so the shell refuses exactly what the editor
        // refuses.
        if let Some(reason) = self.tag.unsaveable_reason() {
            anyhow::bail!("cannot save this tag: {reason}");
        }
        let target = dest.map(Path::to_path_buf).unwrap_or_else(|| self.path.clone());
        // Unlike `TagFile::write`, this reads the temp file back before it
        // replaces the tag, and stamps the checksum the running game compares.
        self.tag
            .write_atomic(&target)
            .map_err(|e| anyhow::anyhow!("failed to save tag file: {e}"))?;
        self.dirty = false;
        Ok(target)
    }

    /// What every mutating command calls once it has changed the tag. The tag
    /// is dirty; in one-shot mode, or when `dest` names an explicit output, it is
    /// saved now, and the [`Commit`] says where. In the REPL the edit stays
    /// pending (`None`) until `save`, so the dirty marker, the discard prompts
    /// and `revert` mean what they say -- before, every command saved at once and
    /// none of them could.
    pub fn persist(&mut self, dest: Option<&Path>) -> Result<Option<Commit>> {
        self.dirty = true;
        if self.defer && dest.is_none() {
            return Ok(None);
        }
        self.commit(dest).map(Some)
    }

    /// Save and report where it went: the target, and whether it differs
    /// from the source, so callers print a `saved to <path>` line only when
    /// output went elsewhere.
    ///
    /// In the REPL a redirected commit is a Save As: the output becomes the
    /// tag's path. The edit lives on in memory, so with the path left on the
    /// source the next plain save wrote it there too, an edit the user had
    /// sent elsewhere.
    pub fn commit(&mut self, dest: Option<&Path>) -> Result<Commit> {
        let source = self.path.clone();
        let target = self.save(dest)?;
        let redirected = target != source;
        if redirected && self.defer {
            self.path.clone_from(&target);
        }
        Ok(Commit { target, redirected })
    }
}

/// Result of [`LoadedTag::commit`] — the path written to and a flag
/// indicating whether it differs from the source path. Lets mutating
/// commands print a "saved to …" line only when the user redirected
/// output via `--output`.
pub struct Commit {
    /// Path the tag was written to.
    pub target: PathBuf,
    /// `true` if `target` differs from the source path (i.e. the
    /// user passed `--output`).
    pub redirected: bool,
}

/// Print the "saved to …" line a mutating command ends with, when the tag
/// was written somewhere other than its source (`--output`). `commit` is what
/// [`LoadedTag::persist`] returned: `None` when nothing was written yet.
pub fn report_saved_to(commit: Option<Commit>) {
    if let Some(commit) = commit.filter(|commit| commit.redirected) {
        println!("saved to {}", commit.target.display());
    }
}


/// Adapts a [`CliContext`] into a [`blam_tags::extract::TagResolver`] so
/// the shared extraction orchestration (`blam_tags::extract`) can resolve
/// child tag references through the CLI's filesystem-or-cache loader —
/// which, unlike a bare `TagFile::read`, also handles classic (Halo CE /
/// Halo 2) tags and monolithic-cache mode.
pub struct CtxResolver<'a> {
    /// The context whose loader resolves references.
    pub ctx: &'a CliContext,
    /// The kit's shader collections, when an export writes structure BSPs
    /// ([`CtxResolver::with_kit_shaders`]).
    pub shaders: Option<blam_tags::shader_collections::ShaderCollections>,
}

impl<'a> CtxResolver<'a> {
    /// Resolve references through `ctx`; materials keep their shaders' own
    /// names.
    pub fn new(ctx: &'a CliContext) -> Self {
        Self { ctx, shaders: None }
    }

    /// Resolve references through `ctx`, and name each exported structure
    /// material as the kit's shader collections reach it
    /// ([`CliContext::kit_shader_collections`]), as Baboon's export does.
    pub fn with_kit_shaders(ctx: &'a CliContext) -> Self {
        Self { ctx, shaders: ctx.kit_shader_collections() }
    }
}

impl blam_tags::extract::TagResolver for CtxResolver<'_> {
    fn resolve(
        &self,
        reference: &str,
        group_ext: &str,
        _group_tag: u32,
    ) -> std::result::Result<TagFile, blam_tags::extract::ExtractError> {
        self.ctx
            .load_referenced_tag(reference, group_ext)
            .map_err(|e| blam_tags::extract::ExtractError::resolve(e.to_string()))
    }

    fn shaders(&self) -> &dyn blam_tags::shader_collections::ShaderResolver {
        match &self.shaders {
            Some(shaders) => shaders,
            None => &blam_tags::shader_collections::NoShaders,
        }
    }
}

impl CliContext {
    /// The loaded tag's kit's shader collections
    /// (`tags\levels\shader_collections.txt` and the shader tags under each),
    /// so an exported structure BSP names each material as tool will resolve
    /// it on re-import: `<collection> <name>` for a shader only a named
    /// collection reaches. `None` with no `--game` (no definitions to find the
    /// shader groups in), with `--cache`, or for a tag outside a `tags`
    /// folder.
    pub fn kit_shader_collections(&self) -> Option<blam_tags::shader_collections::ShaderCollections> {
        self.kit_shader_collections_from(Path::new(DEFINITIONS_DIR))
    }

    /// [`Self::kit_shader_collections`], finding the shader groups in the
    /// definitions folder `definitions` rather than [`DEFINITIONS_DIR`].
    fn kit_shader_collections_from(
        &self,
        definitions: &Path,
    ) -> Option<blam_tags::shader_collections::ShaderCollections> {
        if self.cache.is_some() {
            return None;
        }
        let game = self.game.as_deref()?;
        let tags = derive_tags_root(&self.loaded.as_ref()?.path)?;
        let groups = blam_tags::shader_collections::render_method_groups(&definitions.join(game));
        let groups: Vec<(&str, u32)> = groups.iter().map(|(name, group)| (name.as_str(), *group)).collect();
        Some(blam_tags::shader_collections::ShaderCollections::read(&tags, &groups))
    }
}

#[cfg(test)]
mod persist_tests {
    use super::*;

    /// A tag under a kit's `tags` folder exports its structure materials
    /// named through the kit's shader collections — `<collection> <name>`
    /// for a shader only a named collection reaches — as Baboon's export
    /// names them; with no `--game` there are no shader groups to find, so
    /// each keeps its own name.
    #[test]
    fn a_kit_tags_bsp_export_names_shaders_through_its_collections() {
        use blam_tags::extract::TagResolver as _;
        use blam_tags::shader_collections::ShaderTag;
        let root = std::env::temp_dir().join(format!("blam-tag-shell-collections-{}", std::process::id()));
        let tags = root.join("tags");
        let _ = std::fs::remove_dir_all(&root);
        for file in ["levels/shared/shaders/rock.shader", "levels/solo/jungle/shaders/moss.shader", "levels/solo/jungle/jungle.scenario_structure_bsp"] {
            let path = tags.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"").unwrap();
        }
        std::fs::write(tags.join("levels/shader_collections.txt"), "*\tlevels\\shared\\shaders\njun\tlevels\\solo\\jungle\n").unwrap();
        let mut ctx = CliContext::new(None, None).expect("a context without a game");
        ctx.loaded = Some(LoadedTag {
            path: tags.join("levels/solo/jungle/jungle.scenario_structure_bsp"),
            tag: TagFile::new("../definitions/halo3_mcc/scenario_structure_bsp.json").expect("a new tag"),
            dirty: false,
            defer: false,
        });
        let moss = ShaderTag { group_tag: u32::from_be_bytes(*b"rmsh"), path: r"levels\solo\jungle\shaders\moss".into() };
        assert!(ctx.kit_shader_collections_from(Path::new("../definitions")).is_none(), "no --game, no shader groups");
        ctx.game = Some("halo3_mcc".into());
        let resolver = CtxResolver { ctx: &ctx, shaders: ctx.kit_shader_collections_from(Path::new("../definitions")) };
        assert_eq!(resolver.shaders().ass_name(&moss), "jun moss");
        assert_eq!(CtxResolver::new(&ctx).shaders().ass_name(&moss), "moss");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The REPL defers: a mutation leaves the tag dirty and the file as it was,
    /// until `save` (or an explicit `--output`). One-shot mode saves at once.
    /// Before, every command saved immediately and `revert` had nothing to
    /// discard.
    #[test]
    fn a_deferred_session_saves_only_when_asked() {
        let dir = std::env::temp_dir().join(format!("blam-tag-shell-persist-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tag.collision_model");
        let tag = || TagFile::new("../definitions/halo3_mcc/collision_model.json").expect("a new tag");
        tag().write_atomic(&path).unwrap();
        let on_disk = std::fs::read(&path).unwrap();
        // A visible change, so a write would show.
        let mut changed = tag();
        changed
            .root_mut()
            .field_path_mut("materials")
            .and_then(|mut field| field.as_block_mut().map(|mut block| block.add_element()))
            .expect("a materials block to add to");
        let before = changed.write_to_bytes().unwrap();
        assert!(before != on_disk, "the change does not change the bytes, so this tests nothing");

        let mut deferred = LoadedTag { path: path.clone(), tag: changed, dirty: false, defer: true };
        assert!(deferred.persist(None).unwrap().is_none(), "a deferred edit was saved");
        assert!(deferred.dirty, "the deferred edit is not marked pending");
        assert!(std::fs::read(&path).unwrap() == on_disk, "the file changed before save");

        let elsewhere = dir.join("out.collision_model");
        let commit = deferred.persist(Some(&elsewhere)).unwrap().expect("an explicit output saves");
        assert!(commit.redirected && elsewhere.exists());

        let mut immediate = LoadedTag { path: path.clone(), tag: deferred.tag, dirty: false, defer: false };
        assert!(immediate.persist(None).unwrap().is_some(), "one-shot mode did not save");
        assert!(!immediate.dirty);
        // The saved file carries the live-reload checksum `write_to_bytes` leaves
        // out, so it is compared with what was there before, not with `before`.
        assert!(std::fs::read(&path).unwrap() != on_disk, "one-shot mode did not write the change");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod save_refusal_tests {
    use super::*;

    /// A tag the engine calls unsaveable is refused by `save` and nothing is
    /// written, rather than written with little-endian chunks around
    /// big-endian field bytes (or, for a `--cache` tag, to a stray path
    /// relative to the working directory).
    #[test]
    fn an_unsaveable_tag_is_refused_and_nothing_is_written() {
        let dir = std::env::temp_dir().join(format!("blam-shell-refuse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tag.collision_model");
        let mut tag = TagFile::new("../definitions/halo3_mcc/collision_model.json").expect("a new tag");
        tag.endian = blam_tags::Endian::Be;
        let mut loaded = LoadedTag { path: path.clone(), tag, dirty: true, defer: false };
        let error = loaded.save(None).expect_err("a big-endian MCC tag must be refused");
        let written = path.exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(error.to_string().contains("big-endian"), "{error}");
        assert!(!written, "a refused save still wrote the file");
        assert!(loaded.dirty, "a refused save cleared the dirty flag");
    }

    /// A read-only tag is refused with the edit still pending, and a save
    /// through a link writes the tag it points to and keeps the link.
    #[test]
    fn a_save_refuses_a_read_only_tag_and_follows_a_link() {
        let dir = std::env::temp_dir().join(format!("blam-shell-guard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let real = dir.join("real.collision_model");
        std::fs::write(&real, b"original").unwrap();
        #[cfg(unix)]
        let path = {
            let link = dir.join("link.collision_model");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&real, &link).unwrap();
            link
        };
        #[cfg(not(unix))]
        let path = real.clone();
        let tag = TagFile::new("../definitions/halo3_mcc/collision_model.json").expect("a new tag");
        let mut loaded = LoadedTag { path: path.clone(), tag, dirty: true, defer: false };

        let writable = std::fs::metadata(&real).unwrap().permissions();
        let mut locked = writable.clone();
        locked.set_readonly(true);
        std::fs::set_permissions(&real, locked).unwrap();
        let refused = loaded.save(None);
        std::fs::set_permissions(&real, writable).unwrap();
        let error = refused.expect_err("a read-only tag must be refused");
        assert!(error.to_string().contains("read-only"), "{error}");
        assert_eq!(std::fs::read(&real).unwrap(), b"original");
        assert!(loaded.dirty, "a refused save cleared the dirty flag");

        loaded.save(None).expect("the tag is writable again");
        let is_link = std::fs::symlink_metadata(&path).unwrap().is_symlink();
        let saved = TagFile::read(&real);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(is_link, cfg!(unix), "the link was replaced by a file");
        assert!(saved.is_ok(), "the tag the link points to was not written");
        assert!(!loaded.dirty);
    }
}

#[cfg(test)]
mod commit_tests {
    use super::*;

    /// A REPL edit sent elsewhere with `--output` makes that file the tag's,
    /// so a later plain save cannot write the edit back over the source.
    #[test]
    fn a_redirected_repl_commit_becomes_the_tags_path() {
        let schema = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../definitions/halo3_mcc/model.json");
        if !schema.exists() {
            eprintln!("skipping: {} not present", schema.display());
            return;
        }
        let dir = std::env::temp_dir().join(format!("blam-shell-commit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("source.model");
        let copy = dir.join("copy.model");
        let mut loaded = LoadedTag {
            path: source.clone(),
            tag: TagFile::new(&schema).unwrap(),
            dirty: false,
            defer: true,
        };
        let commit = loaded.persist(Some(&copy)).unwrap().unwrap();
        let source_written = source.exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(commit.redirected);
        assert_eq!(loaded.path, copy);
        assert!(!source_written, "the source is left alone");
    }
}

#[cfg(test)]
mod format_tests {
    use super::*;

    /// The shell prints integers in decimal, or fixed-width hex of the stored
    /// bits with `--hex`; angles in radians with degrees beside them; strings
    /// quoted.
    #[test]
    fn values_print_as_the_shell_spells_them() {
        let ctx = CliContext::new(None, None).expect("a context without a game");
        let shown = |value: TagFieldData, hex: bool| ctx.format_value(&value, hex);
        assert_eq!(shown(TagFieldData::ShortInteger(-2), false), "-2");
        assert_eq!(shown(TagFieldData::ShortInteger(-2), true), "0xFFFE");
        assert_eq!(shown(TagFieldData::ByteInteger(10), true), "0x0A");
        assert_eq!(shown(TagFieldData::LongInteger(7), true), "0x00000007");
        assert_eq!(shown(TagFieldData::Angle(std::f32::consts::PI), false), "3.1416 rad (180.00 deg)");
        assert_eq!(shown(TagFieldData::String("abc".into()), false), "\"abc\"");
    }
}
