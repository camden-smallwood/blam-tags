//! Cross-game tag conversion: what a tag becomes when it moves to another engine.
//!
//! Owns group routing, struct pairing, field matching, value translation,
//! companion-tag synthesis and the conversion report. Presentation, kit mounting,
//! dialog state and the bulk-conversion worker belong to the editor, not here.

use crate::classic::{ClassicHeader, read_classic_tag_file};
use crate::file::TagFileHeader;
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
mod materials;
use materials::*;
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

pub use crate::field_name::field_key as clean_field_key;
use crate::field_name::{
    NameTier, field_key_round_trip as clean_field_key_round_trip, find_option, names_match,
    option_names_match,
};

/// Whether the blobs a conversion carries verbatim (curves, PRT data) are in
/// the opposite byte order to the target's, so the byte-swap passes must run.
///
/// Decided by the source alone, not by whether the pair is the same profile: a
/// big-endian MCC tag may also cross to another engine, and its blobs arrive in
/// its own order either way, while the target is always little-endian. Classic
/// containers convert through their own readers and are left out.
fn source_blobs_need_swapping(source: &TagFile) -> bool {
    source.classic_engine().is_none() && source.endian != Endian::Le
}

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

pub const CONVERSION_GAMES: &[&str] = &[
    "halo3_mcc",
    "halo3odst_mcc",
    "haloreach_mcc",
    "halo4_mcc",
    "halo2amp_mcc",
];

/// Every profile a tag may be recognized as, or converted to or from.
///
/// Campaign Evolved is here and deliberately not in [`CONVERSION_GAMES`].
/// That list is the reviewed *common base*, and the catalog's coverage
/// denominator is the intersection of its members: the five share 125 groups,
/// but adding Campaign Evolved drops the intersection to 68. Folding it in
/// would not add a profile — it would delete 57 reviewed groups from
/// `conversion_mappings.json`.
pub const CONVERSION_PROFILES: &[&str] = &[
    "haloce_mcc",
    "halo2_mcc",
    "halo3_mcc",
    "halo3odst_mcc",
    "haloreach_mcc",
    "halo4_mcc",
    "halo2amp_mcc",
    CAMPAIGN_EVOLVED_GAME,
];

/// The classic-container profiles: Halo CE and Halo 2.
///
/// Kept apart from [`CONVERSION_GAMES`] because that list is the *reviewed*
/// common base and its intersection is the catalog's coverage denominator —
/// folding these in would drop it from 125 groups to 51. These convert on the
/// strength of schema-derived matching plus whatever reviewed rules name them,
/// and their coverage is reported per pair rather than counted against the base.
///
/// They differ from the MCC profiles in ways the converter has to respect: Halo
/// CE bodies are big-endian, every struct GUID is all-zero (see
/// `schema_struct_key`), Halo 2 carries versioned structs, and neither has an
/// MCC generation header (see [`apply_editing_kit_mcc_header`]). A classic
/// *target* also cannot be built by `TagFile::new`, so it needs a kit-authored
/// template to start from.
pub const CLASSIC_CONVERSION_GAMES: &[&str] = &["haloce_mcc", "halo2_mcc"];

/// The profile Campaign Evolved's schemas descend from, and the only one it
/// converts with.
pub const CAMPAIGN_EVOLVED_PARENT: &str = "haloreach_mcc";

/// Whether the converter will attempt this ordered pair.
///
/// The five MCC profiles convert to each other in any direction: their mutual
/// surface is the reviewed common base the catalog covers. Campaign Evolved
/// pairs only with Halo Reach, both ways — a Campaign Evolved tag *is* a
/// Reach-format tag at a different schema revision, and no other profile has
/// that relationship. Refusing the rest by name beats converting a Halo 3 tag
/// into Campaign Evolved through a Reach-shaped hole nobody reviewed.
pub fn conversion_pair_supported(source_game: &str, target_game: &str) -> bool {
    if source_game == target_game {
        return false;
    }
    let mcc = |game: &str| CONVERSION_GAMES.contains(&game);
    let classic = |game: &str| CLASSIC_CONVERSION_GAMES.contains(&game);
    match (source_game, target_game) {
        (CAMPAIGN_EVOLVED_GAME, other) | (other, CAMPAIGN_EVOLVED_GAME) => {
            other == CAMPAIGN_EVOLVED_PARENT
        }
        // Halo CE and Halo 2 convert with each other and with the MCC base, in
        // both directions. They are deliberately not paired with Campaign
        // Evolved: it shares 28 groups with Halo CE and 62 with Halo 2, and its
        // schemas descend from Reach's, so there is nothing reviewed to lean on.
        (source, target) => {
            (classic(source) || mcc(source)) && (classic(target) || mcc(target))
        }
    }
}

/// The profiles a conversion from `source_game` may target, in menu order.
pub fn conversion_targets_for(source_game: &str) -> Vec<&'static str> {
    CONVERSION_PROFILES
        .iter()
        .copied()
        .filter(|target| conversion_pair_supported(source_game, target))
        .collect()
}

/// The engine generations in order, as the tag formats actually descend.
///
/// This is the order the reviewed rules were authored along: every mapping in the
/// catalog names an adjacent pair or a set of them, because that is where one
/// engine's designers were looking at the previous one's tags. A route between
/// distant profiles therefore walks this list rather than jumping, which is what
/// makes each hop a conversion somebody has checked.
///
/// Campaign Evolved is deliberately absent. It is not a generation — it is a UE5
/// remake whose schemas descend from Reach's, so it hangs off Reach and pairs
/// with nothing else (see [`conversion_pair_supported`]). Routing *through* it
/// would mean passing a tag through a game that has no such tag class.
pub const CONVERSION_CHAIN: &[&str] = &[
    "haloce_mcc",
    "halo2_mcc",
    "halo3_mcc",
    "halo3odst_mcc",
    "haloreach_mcc",
    "halo4_mcc",
    "halo2amp_mcc",
];

/// Routes from `source_game` to `target_game`, shortest first.
///
/// The first entry is always the direct pair, when it is allowed at all — a
/// caller tries these in order and stops at the first that carries the tag, so
/// routing never happens to a conversion that worked. Later entries add one
/// intermediate at a time, taken from [`CONVERSION_CHAIN`] *between* the two
/// endpoints: converting Halo 2 to Reach may pass through Halo 3 and ODST, but
/// never out to Halo 4 and back.
///
/// Campaign Evolved has exactly one partner, so it never routes: a Halo 3 tag
/// cannot reach it via Reach, because the reviewed relationship is between
/// Reach's schemas and its own, not between anything else's.
pub fn conversion_routes(source_game: &str, target_game: &str) -> Vec<Vec<String>> {
    let mut routes = Vec::new();
    if conversion_pair_supported(source_game, target_game) {
        routes.push(vec![source_game.to_owned(), target_game.to_owned()]);
    }
    if source_game == CAMPAIGN_EVOLVED_GAME || target_game == CAMPAIGN_EVOLVED_GAME {
        return routes;
    }
    // A profile has nothing between it and itself. Asked anyway by the
    // byte-order upgrade, which is a real conversion at a pair that is otherwise
    // meaningless — and by anything that enumerates pairs. Answering before the
    // slice below is what stops `CONVERSION_CHAIN[to + 1..from]` being asked for
    // a range that runs backwards.
    if source_game == target_game {
        return routes;
    }
    let position = |game: &str| CONVERSION_CHAIN.iter().position(|entry| *entry == game);
    let (Some(from), Some(to)) = (position(source_game), position(target_game)) else {
        return routes;
    };
    // Only the profiles strictly between the endpoints, in travel order. A route
    // that doubled back would be transcoding through a generation the tag has no
    // business visiting.
    let between: Vec<&str> = if from < to {
        CONVERSION_CHAIN[from + 1..to].to_vec()
    } else {
        CONVERSION_CHAIN[to + 1..from].iter().rev().copied().collect()
    };
    // Shortest first: one intermediate, then two, and so on. Subsets keep their
    // travel order, so a route is always a walk along the chain.
    for count in 1..=between.len() {
        for stops in subsequences(&between, count) {
            let mut route = vec![source_game.to_owned()];
            route.extend(stops.iter().map(|game| (*game).to_string()));
            route.push(target_game.to_owned());
            // Every hop still has to be a pair the converter will attempt.
            if route
                .windows(2)
                .all(|hop| conversion_pair_supported(&hop[0], &hop[1]))
            {
                routes.push(route);
            }
        }
    }
    routes
}

/// Order-preserving subsequences of `items` of exactly `count` elements.
fn subsequences<'a>(items: &[&'a str], count: usize) -> Vec<Vec<&'a str>> {
    if count == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for (index, item) in items.iter().enumerate() {
        if items.len() - index < count {
            break;
        }
        for mut rest in subsequences(&items[index + 1..], count - 1) {
            let mut one = vec![*item];
            one.append(&mut rest);
            out.push(one);
        }
    }
    out
}

/// Why a pair is refused, in a sentence that says what to do instead.
fn unsupported_pair_message(source_game: &str, target_game: &str) -> String {
    if source_game == target_game {
        return "Choose a different target game profile".to_owned();
    }
    if source_game == CAMPAIGN_EVOLVED_GAME || target_game == CAMPAIGN_EVOLVED_GAME {
        // The second hop ends at the target either way: Campaign Evolved
        // itself when it is the target, or the profile asked for when it is
        // the source.
        let other = if target_game == CAMPAIGN_EVOLVED_GAME { "Campaign Evolved" } else { target_game };
        return format!(
            "Campaign Evolved converts only to and from {CAMPAIGN_EVOLVED_PARENT}, because its \
             schemas descend from Reach's and no other profile's do. Convert to \
             {CAMPAIGN_EVOLVED_PARENT} first, then to {other}."
        );
    }
    "The selected source or target profile is not supported by this converter".to_owned()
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
    source_game: &'a str,
    target_game: &'a str,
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
    /// Paths of non-null pageable resources the conversion could not carry.
    ///
    /// A resource holds the bulk of what some tags are — an animation graph's
    /// entire compressed payload is one — so leaving one behind silently would
    /// produce a tag that looks converted and plays nothing. The safety check
    /// reads this rather than asking whether the source had any resources at
    /// all, which is what it used to do and what made every animation graph
    /// unconvertible.
    resources_left_behind: Vec<String>,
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

/// Convert `source` into `target_game`, routing through intermediate engines when
/// the direct pair cannot carry it.
///
/// Tries the direct conversion first and returns it untouched when it works, so
/// nothing that converts today starts taking a detour. Only on refusal does it
/// walk [`conversion_routes`], shortest first, hop by hop.
///
/// A hop hands the next one *serialized bytes*, not the draft's in-memory tag.
/// That is deliberate and it is the difference between this and a shortcut: the
/// intermediate is exactly the file the user would have got by saving into that
/// game and importing from it, so a draft that would not survive a save fails
/// here instead of two hops later. Nothing is written to disk, so there is no
/// intermediate file to clean up and no half-finished tag left in a kit if a
/// later hop fails.
///
/// Every hop's issues are kept, tagged with the hop that raised them. A routed
/// conversion loses more than a direct one and the report has to show where.
///
/// The options apply to every hop. A route exists to get a tag somewhere the
/// direct pair could not take it, and accepting a loss on the last hop while
/// refusing one on the first would mean the answer depended on which engine the
/// field happened to go missing in.
pub fn analyze_routed(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    let mut routes = conversion_routes(source_game, target_game);
    if routes.is_empty() && source_game == target_game && source.endian != Endian::Le {
        // A big-endian tag into its own profile is the byte-order upgrade the
        // direct conversion accepts; it has no route only because a profile
        // paired with itself normally has no work to do. Take it as a one-hop
        // identity route, as `converted_group` does.
        routes.push(vec![source_game.to_owned(), target_game.to_owned()]);
    }
    if routes.is_empty() {
        return Err(unsupported_pair_message(source_game, target_game));
    }
    let mut refusals = Vec::new();
    for route in &routes {
        match run_conversion_route(source, route, definitions_root, templates, options) {
            Ok(draft) => return Ok(draft),
            Err(error) => refusals.push(format!("{}: {error}", route.join(" \u{2192} "))),
        }
    }
    // Every route refused. The direct one's reason is the one that answers the
    // user's question, so it leads; the rest say what else was tried, because
    // "no route works" and "we did not look" are different answers.
    Err(format!(
        "Could not convert {source_game} to {target_game}. Tried {} route(s):\n  {}",
        refusals.len(),
        refusals.join("\n  ")
    ))
}

/// [`analyze_routed`] with the default options.
#[deprecated(note = "use `analyze_routed` with `ConversionOptions::default()`")]
pub fn analyze_conversion_routed(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
) -> Result<TagConversionDraft, String> {
    analyze_routed(
        source,
        source_game,
        target_game,
        definitions_root,
        templates,
        &ConversionOptions::default(),
    )
}

/// [`analyze_routed`] under an explicit loss policy.
#[deprecated(note = "use `analyze_routed` with `ConversionOptions { loss, .. }`")]
pub fn analyze_conversion_routed_with_policy(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    policy: LossPolicy,
) -> Result<TagConversionDraft, String> {
    analyze_routed(
        source,
        source_game,
        target_game,
        definitions_root,
        templates,
        &ConversionOptions { loss: policy, ..ConversionOptions::default() },
    )
}

/// Run one route end to end, or fail saying which hop broke.
fn run_conversion_route(
    source: &TagFile,
    route: &[String],
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    let mut carried: Option<TagFile> = None;
    let mut earlier_issues: Vec<ConversionIssue> = Vec::new();
    // A loss on an intermediate hop is still a loss from the tag, so the final
    // draft has to name it. Without this, routing would hide exactly what the
    // direct conversion refuses over.
    let mut earlier_losses: Vec<String> = Vec::new();
    let mut earlier_counts = TagConversionReport::default();
    for (index, hop) in route.windows(2).enumerate() {
        let (from, to) = (hop[0].as_str(), hop[1].as_str());
        let input = carried.as_ref().unwrap_or(source);
        let mut draft = analyze(input, from, to, definitions_root, templates.templates_for(to), options)
        .map_err(|error| format!("{from} \u{2192} {to} failed: {error}"))?;

        let final_hop = index + 2 == route.len();
        if final_hop {
            // The route's loss, oldest first, ahead of this hop's own.
            earlier_issues.append(&mut draft.report.issues);
            draft.report.issues = earlier_issues;
            earlier_losses.append(&mut draft.report.fail_closed_losses);
            draft.report.fail_closed_losses = earlier_losses;
            draft.report.absorb_losses(&earlier_counts);
            draft.route = if route.len() > 2 {
                route.to_vec()
            } else {
                Vec::new()
            };
            return Ok(draft);
        }

        // A companion tag synthesized mid-route has nowhere reviewed to go: the
        // rules that would carry it onward are written for the group it was
        // extracted from, not for a tag that only exists because of an earlier
        // hop. Refusing the route beats inventing a path for it, and the next
        // route may not need one.
        if !draft.companion_tags.is_empty() {
            return Err(format!(
                "{from} \u{2192} {to} produced {} companion tag(s), which cannot be carried \
                 through a further conversion",
                draft.companion_tags.len()
            ));
        }
        earlier_counts.absorb_losses(&draft.report);
        for hop_loss in draft.report.fail_closed_losses.drain(..) {
            earlier_losses.push(format!("[{from} \u{2192} {to}] {hop_loss}"));
        }
        for issue in draft.report.issues.drain(..) {
            earlier_issues.push(ConversionIssue {
                kind: issue.kind,
                path: issue.path,
                message: format!("[{from} \u{2192} {to}] {}", issue.message),
            });
        }
        // Serialize and reparse, so the next hop reads what a saved tag would be.
        let bytes = draft
            .tag
            .write_to_bytes()
            .map_err(|error| format!("{from} \u{2192} {to} produced an unwritable tag: {error}"))?;
        carried = Some(reparse_intermediate(&bytes, to, definitions_root).map_err(|error| {
            format!("{from} \u{2192} {to} produced a tag that will not reopen: {error}")
        })?);
    }
    Err("A conversion route needs at least two profiles".to_owned())
}

/// Reparse a hop's output from its own bytes.
///
/// Classic containers take the JSON-layout path for the same reason
/// [`read_tag_for_conversion`] does: they carry no embedded layout, so
/// `read_from_bytes` cannot parse them and fails in a way that points anywhere
/// but at the reader.
fn reparse_intermediate(
    bytes: &[u8],
    game: &str,
    definitions_root: &Path,
) -> Result<TagFile, String> {
    if ClassicHeader::parse(bytes).is_some() {
        let (header, _) = ClassicHeader::parse(bytes).expect("checked above");
        let group_tag = u32::from_be_bytes(header.group_tag);
        let group_name = game_group_name(definitions_root, game, group_tag)?;
        let definition = definitions_root.join(game).join(format!("{group_name}.json"));
        let layout = TagLayout::from_json(&definition)
            .map_err(|error| format!("failed to load {}: {error}", definition.display()))?;
        return read_classic_tag_file(bytes, layout).map_err(|error| error.to_string());
    }
    TagFile::read_from_bytes(bytes).map_err(|error| error.to_string())
}

/// How a conversion runs.
///
/// Everything that changes a conversion's output is here, passed in, rather
/// than read from the environment: the same input and options give the same
/// tag. The default fails closed, starts from a kit template when there is one,
/// and traces nothing.
#[derive(Clone, Debug, Default)]
pub struct ConversionOptions {
    /// Whether a tag that loses audited data may be written.
    pub loss: LossPolicy,
    /// Build the target from the target game's own definitions even when the
    /// kit has a template to start from.
    ///
    /// This is the better design and the one the converter is heading for:
    /// nothing reaches the tag except what the source gave it, and the result
    /// does not depend on what a user has installed. It is not the default yet,
    /// because effects and particles built this way were reported failing to
    /// open, and crashing, in Halo 4's own tools, where kit-seeded ones opened.
    /// Never applied to a byte-order upgrade, which refuses a schema-built
    /// start whatever this says.
    pub prefer_definitions: bool,
    /// One cleaned source field name to trace through the matcher. Every target
    /// candidate considered for it is written to the report as a
    /// [`ConversionIssueKind::Warning`] at path `trace`, with each half of the
    /// match condition evaluated separately.
    pub trace_field: Option<String>,
}

/// Convert `source` from `source_game` into `target_game`.
///
/// `native_templates` is the target kit's tags, which a conversion starts from
/// when it holds a tag of the right group; without one, the target is built
/// from the target game's definitions where that is possible.
pub fn analyze(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    analyze_conversion_inner(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        options,
    )
}

/// [`analyze`] with the default options, indexing the target kit's tags
/// folder for templates on every call.
pub fn analyze_conversion(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    target_tags_root: Option<&Path>,
) -> Result<TagConversionDraft, String> {
    let target_groups = GameTagIndex::load_cached(definitions_root, target_game)?;
    let native_templates =
        target_tags_root.map(|root| NativeTemplateIndex::build(root, &target_groups));
    analyze(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates.as_ref(),
        &ConversionOptions::default(),
    )
}

/// [`analyze`] under an explicit loss policy.
#[deprecated(note = "use `analyze` with `ConversionOptions { loss, .. }`")]
pub fn analyze_conversion_with_policy(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    policy: LossPolicy,
) -> Result<TagConversionDraft, String> {
    analyze(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        &ConversionOptions { loss: policy, ..ConversionOptions::default() },
    )
}

/// [`analyze`] with the default options.
#[deprecated(note = "use `analyze` with `ConversionOptions::default()`")]
pub fn analyze_conversion_with_templates(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
) -> Result<TagConversionDraft, String> {
    analyze(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        &ConversionOptions::default(),
    )
}

fn analyze_conversion_inner(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    // Byte order is not a barrier in either container. Reading dispatches on
    // `TagFile::endian` all the way down (see `crate::fields`), and the target is
    // little-endian from birth — it is either built by `TagFile::new`, which
    // hard-codes `Endian::Le`, or borrowed from a kit tag, and
    // `find_native_target_template` only accepts a little-endian one. So the field
    // walk below *is* the byte-order conversion: every value is read big-endian out
    // of the source and written little-endian into the target.
    //
    // What does not cross for free is a pageable resource payload, an opaque codec
    // stream in source byte order. `transfer_resource` decides that per resource
    // and records whatever it cannot carry, so a 360 tag whose data cannot come
    // with it is held back rather than landing half-converted.
    if let Some(engine) = source.classic_engine()
        && !CLASSIC_CONVERSION_GAMES.contains(&source_game)
    {
        let classic_game = if engine.is_halo2() { "Halo 2" } else { "Halo CE" };
        return Err(format!(
            "{source_game} is not a classic profile, but this tag is a classic \
             {classic_game} container"
        ));
    }
    // Converting a profile to itself is normally meaningless, and
    // `conversion_pair_supported` refuses it. A big-endian source is the one case
    // where it is not: an Xbox 360 tag and its MCC counterpart are the same profile
    // at a different byte order, usually also at a different schema revision, so
    // "Reach to Reach" is the honest description of the work. Routing is still
    // never attempted for such a pair — there is nowhere to route through.
    let byte_order_upgrade = source_game == target_game
        && source.classic_engine().is_none()
        && source.endian != Endian::Le;
    let big_endian_source = source_blobs_need_swapping(source);
    if !byte_order_upgrade && !conversion_pair_supported(source_game, target_game) {
        return Err(unsupported_pair_message(source_game, target_game));
    }

    let source_groups = GameTagIndex::load_cached(definitions_root, source_game)?;
    let target_groups = GameTagIndex::load_cached(definitions_root, target_game)?;
    let source_group_name = source_groups
        .by_tag
        .get(&source.group().tag)
        .ok_or_else(|| {
            format!(
                "{} does not identify group {}",
                source_game,
                format_group_tag(source.group().tag)
            )
        })?;
    let mapping_catalog = ConversionMappingCatalog::load()?;
    let (target_group_tag, target_group_name) = resolve_target_group(
        source_group_name,
        &target_groups,
        mapping_catalog,
        source_game,
        target_game,
    )
    .ok_or_else(|| format!("{target_game} has no {source_group_name} tag group"))?;
    let source_schema_path = definitions_root
        .join(source_game)
        .join(format!("{source_group_name}.json"));
    let schema_path = definitions_root
        .join(target_game)
        .join(format!("{target_group_name}.json"));
    let source_field_aliases = SchemaFieldAliases::load_cached(&source_schema_path)?;
    let target_field_aliases = SchemaFieldAliases::load_cached(&schema_path)?;
    let native_target = native_templates
        .map(|templates| {
            find_native_target_template(
                templates,
                target_group_tag,
                target_game,
                Some(&target_field_aliases),
                definitions_root,
                &schema_path,
            )
        })
        .transpose()?
        .flatten();
    // An unusable schema is one this conversion would have to build, which is
    // the target's, so the rule is looked up under the target game and the
    // target's group name: a renamed class (`contrail` -> `contrail_system`)
    // otherwise never met its reviewed rule and fell through to the schema
    // build. The source schema is not built here; the source tag is already
    // read.
    if let Some(reason) = mapping_catalog.unusable_schema_reason(&target_group_name, target_game) {
        let native_layout_avoids_schema_construction =
            native_target.is_some() && target_group_name.eq_ignore_ascii_case("contrail_system");
        if !native_layout_avoids_schema_construction {
            return Err(format!(
                "{target_game} {target_group_name} schema cannot be converted safely: {reason}"
            ));
        }
    }
    // Every rule in the catalog answers "what changes between these engines?".
    // A byte-order upgrade changes no engine, so none of them is about it. The
    // sound rule is the one that matters in practice: it refuses a conversion
    // because the audio sits in a bank the *target game* does not have, which
    // cannot be true when the target game is the source game.
    if let Some(reason) = mapping_catalog
        .incompatibility_reason(source_group_name, source_game, target_game)
        .filter(|_| !byte_order_upgrade)
    {
        let native_contrail_layout =
            native_target.is_some() && source_group_name.eq_ignore_ascii_case("contrail_system");
        if !native_contrail_layout {
            return Err(format!(
                "{source_game} and {target_game} {source_group_name} layouts are explicitly incompatible: {reason}"
            ));
        }
    }
    // A tag built from the target game's own definitions, which is where a
    // conversion should start: the fields are then filled from the source and
    // nothing else is carried. `None` when the definitions cannot produce one —
    // a classic container, or a schema that does not survive construction.
    // Which starting point wins when both are available.
    //
    // Building from the target's own definitions is the better design and the
    // one this is heading for: nothing reaches the tag except what the source
    // gave it, and the result does not depend on what a user has installed. It
    // is not the default yet, because it is not yet proven where it counts —
    // effects and particles built this way were reported failing to open, and
    // crashing, in Halo 4's own tools, where kit-seeded ones opened. Until that
    // is understood, a user with a populated kit keeps the path that works.
    //
    // A user with an *empty* kit gets the definitions either way, which is the
    // case that started this: it is a fallback, not a preference.
    let prefer_definitions = options.prefer_definitions;
    // Built only when it can win: with a kit template and no preference for
    // the definitions, the template is used and a schema build (a layout parse,
    // a fresh tag and every default element, once per tag in a folder run)
    // would be thrown away.
    let from_definitions = if CLASSIC_CONVERSION_GAMES.contains(&target_game) {
        // `TagFile::new` can only build an MCC container: it hard-codes
        // `TagContainer::Mcc` and `Endian::Le`, there is no `ClassicHeader`
        // writer, and Halo 2's root block header is never synthesized. So a
        // classic target has to start from a tag the kit authored.
        None
    } else if native_target.is_none() || prefer_definitions {
        build_target_from_definitions(&schema_path, false)
    } else {
        None
    };
    let mut built_without_a_template_body = false;
    // A byte-order upgrade will not fall back to the schema.
    //
    // Everywhere else the schema is a legitimate fallback: somebody converting
    // into an empty kit has nothing to start from, and a partial tag beats no
    // tag. Here the destination is the *same engine* as the source, so a class
    // it ships none of is a class its own tools have never written — and,
    // measured against Halo Reach's ManagedBlam, a schema-built tag of such a
    // class is one the loader takes down the process over rather than reports.
    //
    // It costs almost nothing to refuse. Of the 103,182 tags in the July 2011
    // Reach build, 14 are in a class HREK ships no example of.
    if byte_order_upgrade && native_target.is_none() {
        return Err(format!(
            "{target_game} ships no {target_group_name} to start from, and one built from the \
             schema is a tag its own tools refuse to load. Nothing was written."
        ));
    }
    // A compiled shader does not change byte order, it changes instruction set.
    //
    // The build's tags carry Xenon microcode -- the Xbox 360 GPU's own -- and
    // the kit's carry DX9 bytecode: a `pixel_shader` here begins `FF FF 03 00`,
    // which is `ps_3_0`, where the build's begins `10 2A 11 00`. No byte order
    // relates the two, and turning one into the other is a shader compiler.
    //
    // Worse than useless to try: these are the rasterizer's own shared tables,
    // and the build's are *shorter* than the kit's -- 24 entry points against
    // 27, 31 vertex types against 32. Written over the kit's, every lookup past
    // the end of the shorter list finds the wrong shader, which is an artifact
    // on a model whose own tags converted perfectly.
    //
    // The kit already ships its DX9 build of the same shaders, so refusing
    // leaves the right thing in place rather than losing anything.
    if byte_order_upgrade && is_compiled_shader_group(&target_group_name) {
        return Err(format!(
            "a {target_group_name} holds compiled Xbox 360 shader microcode, and this engine \
             runs DX9 bytecode -- no byte order relates them, and {target_game} already ships \
             its own build of these shaders. Nothing was written."
        ));
    }
    let (mut target, target_template) = match (from_definitions, native_target) {
        (Some(target), None) => (target, None),
        // Never for a byte-order upgrade: the schema-built start is the tag the
        // refusal above exists to prevent, whatever the options ask for.
        (Some(target), Some(_)) if prefer_definitions && !byte_order_upgrade => (target, None),
        (Some(target), Some((template, template_path))) => {
            let _ = target;
            (template, Some(template_path))
        }
        (None, Some((template, template_path))) => (template, Some(template_path)),
        (None, None) if CLASSIC_CONVERSION_GAMES.contains(&target_game) => {
            return Err(format!(
                "Converting to {target_game} needs a {target_group_name} tag from its \
                 editing kit to start from, because a classic tag cannot be built \
                 from a schema alone. Configure the {target_game} kit and make sure \
                 it ships at least one {target_group_name}."
            ));
        }
        // A `tmpl` group with no kit tag to borrow a template body from. Build it
        // from the schema anyway rather than refusing outright: the tag converts,
        // and what cannot be carried is exactly what the loss guard already
        // measures and reports. Refusing here turned an answerable question —
        // "this loses the render method, do you still want it?" — into 375 dead
        // rows in a folder report, which is worse for a user with an empty kit
        // than the honest partial result they asked for.
        (None, None) => match build_target_from_definitions(&schema_path, true) {
            Some(target) => {
                built_without_a_template_body = true;
                (target, None)
            }
            None => {
                return Err(format!(
                    "Could not build a {target_group_name} for {target_game} from \
                     {}, and the kit has none to start from either.",
                    schema_path.display()
                ));
            }
        },
    };
    apply_editing_kit_mcc_header(&mut target, target_game)?;
    // From the template as the kit wrote it, not from `target`: the reset clears
    // every block on the way to a blank starting point, so by now the count is
    // gone. One extra read of a tag already on disk, and only when a native
    // template was used at all.
    let template_option_counts = target_template
        .as_ref()
        .and_then(|path| {
            read_tag_for_conversion(
                path,
                Some(target_game),
                Some(definitions_root),
                target_group_tag,
            )
            .ok()
        })
        .map(|template| render_method_option_counts(&template))
        .unwrap_or_default();

    let mut context = ConversionContext {
        source_groups: &source_groups,
        target_groups: &target_groups,
        source_field_aliases: &source_field_aliases,
        target_field_aliases: &target_field_aliases,
        mapping_catalog,
        definitions_root,
        native_templates,
        source_game,
        target_game,
        group_name: source_group_name,
        report: TagConversionReport::default(),
        companion_tags: Vec::new(),
        fatal_error: None,
        root_matches: 0,
        wire_identical: HashMap::new(),
        match_plans: HashMap::new(),
        payloads_left_behind: Vec::new(),
        resources_left_behind: Vec::new(),
        trace_field: options.trace_field.as_deref(),
    };
    // Groups whose substance is compiled geometry, not authored fields.
    //
    // A converted one is structurally valid and the numbers all carry, but the
    // meshes, collision hulls and rigid bodies were built by the *source* game's
    // tool from source art, and each generation's importer produces different
    // vertex formats, compression and node layouts. So the honest advice is to
    // reimport from the original assets rather than trust the upgrade. Stated as a
    // warning rather than a refusal because the conversion is still useful for
    // reading the settings across, which is what the user asked for: "cool and
    // somewhat useful", but reimport is what they should actually do.
    //
    // `bitmap` is deliberately absent — pixel data carried forward avoids a
    // recompression pass, which is the one case where the upgrade beats reimporting.
    //
    // A byte-order upgrade is the same engine's own build tag turned round: the
    // geometry is that engine's, there is no source art behind it, and the
    // resource passes exist to carry it, so the advice does not apply.
    const REIMPORT_INSTEAD: &[&str] = &["render_model", "physics_model", "collision_model"];
    if !byte_order_upgrade
        && REIMPORT_INSTEAD
            .iter()
            .any(|group| group.eq_ignore_ascii_case(&target_group_name))
    {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: target_group_name.clone(),
            message: format!(
                "{target_group_name} holds geometry compiled by {source_game}'s own importer. \
                 The settings convert, but the meshes, collision and rigid-body data were \
                 built for a different engine's vertex formats and compression — reimport \
                 from the source art with {target_game}'s tool rather than relying on this."
            ),
        });
    }
    if built_without_a_template_body {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "target layout".to_owned(),
            message: format!(
                "Built {target_group_name} from {target_game}'s own definitions with no kit tag \
                 to start from. The definitions describe this group's render method as a \
                 fixed-size hole rather than as fields, so its options, parameters and \
                 postprocess have nowhere to be written — a {target_group_name} anywhere in the \
                 {target_game} kit would supply them. Everything else converts."
            ),
        });
    }
    if let Some(template_path) = target_template.as_ref() {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "target layout".to_owned(),
            message: format!(
                "Used native {target_group_name} layout template {} and cleared its values before conversion",
                template_path.display()
            ),
        });
    } else {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "target layout".to_owned(),
            message: format!(
                "Used generated {target_group_name} layout; round-trip verification cannot prove native editing-kit stream compatibility"
            ),
        });
    }
    if let Some((source_path, target_path)) =
        mapping_catalog.struct_mapping(source_group_name, source_game, target_game)
    {
        let source_struct = struct_at_path(source.root(), source_path).ok_or_else(|| {
            format!(
                "Configured source struct path '{source_path}' was not found in {source_game} {source_group_name}"
            )
        })?;
        // A kit-authored template carries its *own* layout, which does not always
        // agree with the dumped JSON the rule was reviewed against — the same
        // divergence the particle work turned up. Fall back to root-to-root
        // rather than refusing a tag that converts fine without the reparent.
        if !convert_to_struct_path(
            source_struct,
            target.root_mut(),
            target_path,
            source_path,
            &mut context,
        ) {
            context.report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: target_path.to_owned(),
                message: format!(
                    "Reviewed reparent target '{target_path}' is absent from this {target_game} {target_group_name} layout; converted root to root instead"
                ),
            });
            convert_struct(source.root(), target.root_mut(), "", true, &mut context);
        } else {
            // Only the struct at `source_path` went across. Every other field of
            // the source root was never visited, so without this its values
            // would vanish with no issue raised and nothing for a fail-closed
            // import to refuse over (a Reach shader's `material name`, a
            // sound environment's `lowpass settings`).
            let reparented =
                clean_field_key(source_path.split('/').next().unwrap_or(source_path));
            for field in source.root().fields() {
                let key = clean_field_key(field.name());
                if key == reparented {
                    continue;
                }
                let path = if key.is_empty() { field.type_name().to_owned() } else { key };
                record_unmatched_field_values(field, &path, &mut context);
            }
        }
    } else {
        convert_struct(source.root(), target.root_mut(), "", true, &mut context);
    }
    if let Some(error) = context.fatal_error.take() {
        return Err(error);
    }
    // Nothing matched at the root. Usually that means the two profiles disagree
    // about what this group even is, and writing the template out under the
    // source's name would be worse than refusing.
    //
    // Not always, though: a few groups carry nothing at the root at all.
    // `scenario_structure_lighting_resource` is one -- both sides declare a
    // single byte of padding and put the substance in the resource -- so there
    // is no field for a match to happen on and zero matches is the whole
    // conversion rather than the absence of one. Only when the two roots are
    // the same struct: the GUID says so outright, and a shared name says so for
    // the profiles that carry no GUIDs.
    if context.root_matches == 0 {
        let source_root = source.root();
        let target_root = target.root();
        let (source_definition, target_definition) =
            (source_root.definition(), target_root.definition());
        let same_struct = (source_definition.guid() == target_definition.guid()
            && source_definition.guid() != [0u8; 16])
            || source_definition.name() == target_definition.name();
        let nothing_to_match =
            source_root.fields().count() == 0 && target_root.fields().count() == 0;
        if !(same_struct && nothing_to_match) {
            return Err(format!(
                "{} and {} do not share a compatible root structure for {}",
                source_game, target_game, source_group_name
            ));
        }
    }

    let gate = PassGate { byte_order_upgrade, big_endian_source };
    run_passes(
        gate,
        &mut PassCx {
            source,
            target: &mut target,
            context: &mut context,
            template_option_counts: &template_option_counts,
            policy: options.loss,
        },
    )?;

    let target_extension = target_group_name.clone();
    Ok(TagConversionDraft {
        tag: target,
        companion_tags: context.companion_tags,
        report: context.report,
        target_group_name,
        target_extension,
        native_layout_template: target_template,
        route: Vec::new(),
    })
}

#[cfg(test)]
mod tests;
