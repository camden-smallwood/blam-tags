//! Cross-game tag conversion: what a tag becomes when it moves to another engine.
//!
//! Owns group routing, struct pairing, field matching, value translation,
//! companion-tag synthesis and the conversion report. Presentation, kit mounting,
//! dialog state and the bulk-conversion worker belong to the editor, not here.

use crate::classic::{ClassicHeader, read_classic_tag_file};
use crate::file::TagFileHeader;
use crate::game::GameId;
use crate::{
    ApiInteropData, Endian, FunctionFlags, FunctionType, StringIdData, TagBlock, TagField,
    TagFieldData, TagFieldMut, TagFieldType, TagFile, TagLayout, TagOptions,
    TagReferenceData, TagResourceKind, TagStruct, TagStructMut, format_group_tag, parse_group_tag,
};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

mod companions;
pub use companions::*;
mod pipeline;
use pipeline::*;
mod resources;
use resources::*;
mod routing;
pub use routing::*;
mod analyze;
pub use analyze::*;
mod materials;
use materials::*;
mod material_parameters;
use material_parameters::*;
mod safety;
use safety::*;
mod templates;
use templates::*;
mod references;
pub use references::*;
mod walk;
use walk::*;
mod reshape;
use reshape::*;
mod fields;
use fields::*;
mod values;
pub use values::*;
mod groups;
pub use groups::*;
mod aliases;
use aliases::*;
mod catalog;
pub use catalog::*;
mod io;
pub use io::*;
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_support;

pub use crate::field_name::field_key as clean_field_key;
use crate::field_name::{
    NameTier, field_key_round_trip as clean_field_key_round_trip, find_option, names_match,
    option_names_match,
};

/// The `definitions/` tree the conversion tests read their schemas from.
///
/// The editor ships its copy beside the executable so schemas stay editable without
/// a rebuild; the engine only ever needs the submodule checkout in its own repo, and
/// both repos pin the same revision.
#[cfg(test)]
fn locate_definitions_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("definitions")
}

/// Whether this target needs a tag from its editing kit to start from.
///
/// Derived rather than listed, by asking the same question
/// [`build_target_from_definitions`] answers, so the two cannot drift apart. The
/// old hardcoded trio - particle, model, biped - was a per-group approximation of
/// a per-*target* fact: Halo 4's `decal_system` keeps a material in a named struct
/// and builds from its schema, while Halo 3's expands a render method inline and
/// cannot. Measured over the definitions, `model` and `biped` declare no template
/// hole at all.
#[cfg(test)]
fn target_needs_kit_template(definitions_root: &Path, target_game: &str, group_name: &str) -> bool {
    if CLASSIC_CONVERSION_GAMES.contains(&target_game) {
        return true;
    }
    let schema = definitions_root
        .join(target_game)
        .join(format!("{group_name}.json"));
    schema.is_file() && build_target_from_definitions(&schema, false).is_none()
}

/// Stamp a freshly-created MCC tag with the file-header generation expected by
/// the corresponding editing kit. `TagFile::new` deliberately initializes
/// these fields to zero, which is sufficient for the library's own parser but
/// is rejected (and can crash) in the native editing-kit tools.
///
/// Campaign Evolved rides along despite having no editing kit: it is the same
/// question — which generation does a freshly created tag claim — and answering
/// it in two places is how the CE case came to be missing in the first place.
pub fn apply_editing_kit_mcc_header(tag: &mut TagFile, game: &str) -> Result<(), String> {
    // A classic tag has no MCC generation to stamp: `write_classic_tag` copies
    // the original 64-byte header through verbatim and patches only the
    // checksum, so the three fields below are not part of its format. Writing
    // them would corrupt the header bytes the kit reads.
    if CLASSIC_CONVERSION_GAMES.contains(&game) {
        return Ok(());
    }
    if game == CAMPAIGN_EVOLVED_GAME {
        // Campaign Evolved carries Reach's generation exactly, because its
        // `.ubulk` blobs *are* Reach-format tags (see the constant).
        let (build_version, build_number, version) = CAMPAIGN_EVOLVED_GENERATION;
        tag.header.build_version = build_version;
        tag.header.build_number = build_number;
        tag.header.version = version;
        return Ok(());
    }
    let build_number = match game {
        "halo3_mcc" | "halo3odst_mcc" => 1,
        "haloreach_mcc" | "halo4_mcc" | "halo2amp_mcc" => 2,
        _ => return Err(format!("No MCC tag-header defaults are known for {game}")),
    };
    tag.header.build_version = 1;
    tag.header.build_number = build_number;
    // Stock/tool-created tags use -1 when no per-file source revision is known.
    tag.header.version = u32::MAX;
    Ok(())
}

/// The definitions-directory name for Campaign Evolved: the on-disk folder
/// name, not a value anything derives.
pub const CAMPAIGN_EVOLVED_GAME: &str = "haloce_evolved";

/// The generation every shipped Campaign Evolved tag blob carries:
/// `(build_version, build_number, version)`.
///
/// Identical to Halo Reach's, which is the point — a CE `.ubulk` is a
/// Reach-format tag. `TagFile::new` leaves all three at zero, which is the one
/// value nothing shipped has, so an unstamped tag is one the simulation has
/// never seen the like of.
///
/// Measured, not assumed: all 12,289 shipped tag blobs across all 101 groups
/// read `1 / 2 / 0xffffffff`, with no per-group variation. The gate is
/// `the_shipped_tag_header_generation`.
pub const CAMPAIGN_EVOLVED_GENERATION: (i32, i32, u32) = (1, 2, u32::MAX);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConversionIssueKind {
    /// A source value the target could not hold. Counted by
    /// [`TagConversionReport::unsupported_source`].
    Unsupported,
    /// A block or array the target holds fewer elements of.
    Truncated,
    Warning,
    /// A reference left empty, for the user to reconnect by hand. Counted by
    /// [`TagConversionReport::dropped_references`].
    DroppedReference,
}

#[derive(Clone, Debug)]
pub struct ConversionIssue {
    pub kind: ConversionIssueKind,
    pub path: String,
    pub message: String,
}

/// Whether a conversion may write a tag that loses audited data.
///
/// Some groups were audited field by field for one engine step, and for those a
/// dropped field is a defect rather than a fact of life. The default refuses
/// them, because an unattended run has nobody to ask.
///
/// It is still the user's call. Somebody who has been shown exactly which fields
/// go missing and wants the tag anyway is not making a mistake — a Halo 3 light
/// without Reach's `percent spherical` is still most of a light. What must not
/// happen is the loss going unmentioned, which is why [`Accept`] records it on
/// the report rather than simply allowing it through.
///
/// [`Accept`]: LossPolicy::Accept
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LossPolicy {
    /// Refuse to write a tag that would lose audited data.
    #[default]
    FailClosed,
    /// Write it, and record what was lost on the report.
    Accept,
}

/// What a conversion did, and what it could not do.
///
/// `issues` is the record. The loss counts a reader sees beside it are read off
/// that list ([`Self::unsupported_source`], [`Self::dropped_references`]), so
/// they cannot disagree with it: a pass that withdraws or forgives an issue
/// changes the count by doing so. The tallies of what arrived (fields copied,
/// converted, aliased or left at their defaults, resources carried, elements
/// truncated) have no issue per unit and are only changed through the
/// converter's tally and truncation helpers.
#[derive(Default)]
pub struct TagConversionReport {
    copied_exact: usize,
    converted_semantic: usize,
    mapped_aliases: usize,
    defaulted_target: usize,
    truncated: usize,
    transferred_resources: usize,
    /// Field paths that would have refused this conversion under
    /// [`LossPolicy::FailClosed`], populated only under [`LossPolicy::Accept`].
    ///
    /// Machine-readable on purpose. A caller offering the user the choice has to
    /// tell "held back for audited loss" apart from "failed" without matching on
    /// the text of an error message, and has to be able to list what goes.
    pub fail_closed_losses: Vec<String>,
    pub issues: Vec<ConversionIssue>,
}

/// A count on [`TagConversionReport`] that no issue stands behind.
#[derive(Clone, Copy)]
enum Tally {
    CopiedExact,
    ConvertedSemantic,
    MappedAlias,
    DefaultedTarget,
    TransferredResource,
}

impl TagConversionReport {
    /// Source values copied to the target unchanged.
    pub fn copied_exact(&self) -> usize {
        self.copied_exact
    }

    /// Source values converted to the target's representation.
    pub fn converted_semantic(&self) -> usize {
        self.converted_semantic
    }

    /// Fields matched under a different name: an alias, not the same name.
    pub fn mapped_aliases(&self) -> usize {
        self.mapped_aliases
    }

    /// Target fields nothing in the source filled, left at their defaults.
    pub fn defaulted_target(&self) -> usize {
        self.defaulted_target
    }

    /// Source values the target could not hold: the
    /// [`ConversionIssueKind::Unsupported`] issues.
    pub fn unsupported_source(&self) -> usize {
        self.issue_count(ConversionIssueKind::Unsupported)
    }

    /// Block and array elements the target had no room for, summed over the
    /// [`ConversionIssueKind::Truncated`] issues (one issue can omit several).
    pub fn truncated(&self) -> usize {
        self.truncated
    }

    /// Pageable resources carried across whole. Worth counting separately from
    /// ordinary fields: one of these can be the bulk of the tag, and a reader
    /// comparing an animation graph's before and after wants to see that its
    /// payload went with it.
    pub fn transferred_resources(&self) -> usize {
        self.transferred_resources
    }

    /// References left empty, the [`ConversionIssueKind::DroppedReference`]
    /// issues.
    ///
    /// Counted apart from [`Self::unsupported_source`] because it is a different
    /// kind of fact: not a field the conversion failed to carry, but one the
    /// destination has no home for. It is also the count a user acts on — each
    /// one is something to reconnect by hand.
    pub fn dropped_references(&self) -> usize {
        self.issue_count(ConversionIssueKind::DroppedReference)
    }

    fn issue_count(&self, kind: ConversionIssueKind) -> usize {
        self.issues.iter().filter(|issue| issue.kind == kind).count()
    }

    /// Count one thing that arrived.
    fn tally(&mut self, tally: Tally) {
        self.tally_n(tally, 1);
    }

    fn tally_n(&mut self, tally: Tally, count: usize) {
        let counter = match tally {
            Tally::CopiedExact => &mut self.copied_exact,
            Tally::ConvertedSemantic => &mut self.converted_semantic,
            Tally::MappedAlias => &mut self.mapped_aliases,
            Tally::DefaultedTarget => &mut self.defaulted_target,
            Tally::TransferredResource => &mut self.transferred_resources,
        };
        *counter += count;
    }

    /// Record that `omitted` elements at `path` had no room in the target.
    fn record_truncated(&mut self, path: String, message: String, omitted: usize) {
        self.truncated += omitted;
        self.issues.push(ConversionIssue { kind: ConversionIssueKind::Truncated, path, message });
    }

    /// Add an earlier hop's loss tallies to this report.
    ///
    /// A routed conversion carries every hop's issues into the final report,
    /// so the counts read off them already cover every hop. The tallies with no
    /// issue per unit that are losses (fields left at defaults, elements
    /// truncated) are added here. The tallies of what arrived (`copied_exact`,
    /// `converted_semantic`, `mapped_aliases`, `transferred_resources`) describe
    /// the final tag and are left to the last hop: summing them would count the
    /// same field once per hop.
    fn absorb_losses(&mut self, earlier: &TagConversionReport) {
        self.defaulted_target += earlier.defaulted_target;
        self.truncated += earlier.truncated;
    }
}

pub struct TagConversionDraft {
    pub tag: TagFile,
    pub companion_tags: Vec<CompanionTagDraft>,
    pub report: TagConversionReport,
    pub target_group_name: String,
    pub target_extension: String,
    pub native_layout_template: Option<PathBuf>,
    /// Every profile the tag passed through, source first and destination last,
    /// when the direct pair could not carry it. Empty for a direct conversion.
    ///
    /// Worth carrying rather than reporting and forgetting: a routed conversion
    /// has been through two or more engines' worth of loss, and a reader deciding
    /// whether to trust the result needs to know that before they look at the
    /// numbers.
    pub route: Vec<String>,
}

pub struct CompanionTagDraft {
    pub key: String,
    pub file_suffix: String,
    pub group_name: String,
    pub extension: String,
    pub tag: TagFile,
    pub native_layout_template: Option<PathBuf>,
}

#[derive(Default)]
pub struct GameTagIndex {
    pub by_tag: HashMap<u32, String>,
    pub by_name: HashMap<String, u32>,
}

/// A template tag's bytes, and where it was read from.
type TemplateBytes = (Vec<u8>, PathBuf);

#[derive(Default)]
pub struct NativeTemplateIndex {
    /// The kit `tags` folder the index was built from; tag paths resolve
    /// against it.
    tags_root: PathBuf,
    by_group: HashMap<u32, Vec<PathBuf>>,
    cached: RefCell<HashMap<u32, Option<TemplateBytes>>>,
    /// What each `.material_shader` in the kit declares its inputs to be, keyed
    /// by the tag path a material names. A folder run converts hundreds of
    /// particles that between them name a handful of shaders.
    material_parameters: RefCell<HashMap<String, Vec<DeclaredParameter>>>,
}

impl NativeTemplateIndex {
    pub fn build(tags_root: &Path, groups: &GameTagIndex) -> Self {
        // A game's group name is its file extension; the cross-game table
        // would index Halo CE's `.model_collision_geometry` tags as nothing.
        let mut by_extension = HashMap::new();
        for (group_tag, group_name) in &groups.by_tag {
            by_extension.insert(group_name.to_ascii_lowercase(), *group_tag);
        }
        let mut result = Self { tags_root: tags_root.to_path_buf(), ..Self::default() };
        for item in walk_files(tags_root) {
            let Some(extension) = item.extension().and_then(|value| value.to_str()) else {
                continue;
            };
            let Some(group_tag) = by_extension.get(&extension.to_ascii_lowercase()).copied() else {
                continue;
            };
            result
                .by_group
                .entry(group_tag)
                .or_default()
                .push(item);
        }
        for paths in result.by_group.values_mut() {
            paths.sort();
        }
        result
    }
}

/// A loaded [`GameTagIndex`], with the size and modification time of the
/// `_meta.json` it was read from.
type CachedGameTagIndex = (Option<(u64, std::time::SystemTime)>, std::sync::Arc<GameTagIndex>);

static GAME_TAG_INDEXES: std::sync::LazyLock<std::sync::Mutex<HashMap<PathBuf, CachedGameTagIndex>>> =
    std::sync::LazyLock::new(Default::default);

impl GameTagIndex {
    /// [`Self::load`], once per `_meta.json` for the life of the process,
    /// checked against its size and modification time. A conversion asks for
    /// both games' indexes, every hop of a route asks again, and each file is
    /// tens of kilobytes of JSON.
    pub fn load_cached(definitions_root: &Path, game: &str) -> Result<std::sync::Arc<Self>, String> {
        let path = definitions_root.join(game).join("_meta.json");
        let key = fs::canonicalize(&path)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        let lock = || GAME_TAG_INDEXES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let stamp = crate::schema::file_stamp(&key);
        if let Some((cached_stamp, index)) = lock().get(&key)
            && *cached_stamp == stamp
        {
            return Ok(index.clone());
        }
        let index = std::sync::Arc::new(Self::load(definitions_root, game)?);
        // Another thread may have loaded the same file meanwhile; keep the
        // first, so every caller shares one copy.
        let mut cache = lock();
        if let Some((cached_stamp, existing)) = cache.get(&key)
            && *cached_stamp == stamp
        {
            return Ok(existing.clone());
        }
        cache.insert(key, (stamp, index.clone()));
        Ok(index)
    }

    pub fn load(definitions_root: &Path, game: &str) -> Result<Self, String> {
        let path = definitions_root.join(game).join("_meta.json");
        let bytes = fs::read(&path)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|error| format!("Could not parse {}: {error}", path.display()))?;
        let entries = value
            .get("tag_index")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{} is missing tag_index", path.display()))?;
        let mut index = Self::default();
        for (fourcc, name) in entries {
            let (Some(tag), Some(name)) = (parse_group_tag(fourcc), name.as_str()) else {
                continue;
            };
            index.by_tag.insert(tag, name.to_owned());
            index.by_name.insert(name.to_ascii_lowercase(), tag);
        }
        Ok(index)
    }
}

struct ConversionContext<'a> {
    source_groups: &'a GameTagIndex,
    target_groups: &'a GameTagIndex,
    source_field_aliases: &'a SchemaFieldAliases,
    target_field_aliases: &'a SchemaFieldAliases,
    mapping_catalog: &'a ConversionMappingCatalog,
    definitions_root: &'a Path,
    native_templates: Option<&'a NativeTemplateIndex>,
    /// The games converted between, parsed once from the ids the entry
    /// points take (every definitions folder is a [`GameId`]).
    source_game: GameId,
    target_game: GameId,
    group_name: &'a str,
    report: TagConversionReport,
    companion_tags: Vec<CompanionTagDraft>,
    fatal_error: Option<String>,
    root_matches: usize,
    /// Paths of non-empty `data` blobs the conversion could not carry.
    ///
    /// Separate from `resources_left_behind` because the two fail differently: a
    /// pageable resource is a whole payload chunk, a `data` field is an inline
    /// blob. Both are the substance of the tag rather than a property of it.
    payloads_left_behind: Vec<String>,
    /// Render-method parameters seeding could not give the material, as
    /// `(source element path, parameter name)`, when the target had nowhere
    /// else to keep them either.
    ///
    /// A parameter the material shader does not declare has no home in a
    /// target that keeps only the material (Halo 4's `decal_system`). Its
    /// animated functions already refuse through `payloads_left_behind`; its
    /// static values are the same loss and refuse the same way, unless a
    /// reviewed drop covers the path.
    parameters_left_behind: Vec<(String, String)>,
    /// Paths of non-null pageable resources the conversion could not carry.
    ///
    /// A resource holds the bulk of what some tags are — an animation graph's
    /// entire compressed payload is one — so leaving one behind silently would
    /// produce a tag that looks converted and plays nothing. The safety check
    /// reads this rather than asking whether the source had any resources at
    /// all, which is what it used to do and what made every animation graph
    /// unconvertible.
    resources_left_behind: Vec<String>,
    /// Source reference field paths a reshape folded into another field naming
    /// the same tag, so the target names that tag once for both: a Halo 3
    /// weapon's 2nd melee hit repeating the 1st, which Reach's melee block
    /// keeps once. The reference check leaves them out of its count.
    references_merged: Vec<String>,
    /// Memo of `(shape key, source struct index, target struct index) ->
    /// wire-identical`.
    ///
    /// `struct_trees_are_wire_identical` walks a whole struct tree, and
    /// `convert_struct` runs once per struct *instance* — including once per block
    /// element — so an uncached call would rewalk the same pair thousands of times
    /// for one tag. The indices alone are layout-local, and one conversion also
    /// fills companion tags with layouts of their own, so the pair's
    /// [`struct_pair_shape_key`] goes in the key too.
    wire_identical: HashMap<(u64, u32, u32), bool>,
    /// [`MatchPlan`]s by [`struct_pair_shape_key`].
    match_plans: HashMap<u64, std::rc::Rc<MatchPlan>>,
    /// [`ConversionOptions::trace_field`].
    trace_field: Option<&'a str>,
}

/// Where each hop of a route gets its kit-authored layout templates.
///
/// A route's intermediate profiles need templates too — the hop into Halo 3 is a
/// conversion into Halo 3 like any other, and starting it from a kit tag is what
/// makes its output the shape Halo 3 actually ships. A profile with no entry
/// still converts, from a schema-built tag, so a missing intermediate kit costs
/// fidelity rather than the whole route. Classic profiles are the exception and
/// say so: one cannot be built from a schema at all.
pub trait TemplateSource {
    fn templates_for(&self, game: &str) -> Option<&NativeTemplateIndex>;
}

impl TemplateSource for () {
    fn templates_for(&self, _game: &str) -> Option<&NativeTemplateIndex> {
        None
    }
}

impl TemplateSource for HashMap<String, NativeTemplateIndex> {
    fn templates_for(&self, game: &str) -> Option<&NativeTemplateIndex> {
        self.get(game)
    }
}

#[cfg(test)]
mod tests;
