//! Cross-game tag conversion: what a tag becomes when it moves to another engine.
//!
//! Owns group routing, struct pairing, field matching, value translation,
//! companion-tag synthesis and the conversion report. Presentation, kit mounting,
//! dialog state and the bulk-conversion worker belong to the editor, not here.

use crate::classic::{ClassicHeader, read_classic_tag_file};
use crate::file::TagFileHeader;
use crate::{
    ApiInteropData, Endian, FunctionFlags, FunctionType, StringIdData, TagBlock, TagField,
    TagFieldData, TagFieldMut, TagFieldPath, TagFieldType, TagFile, TagLayout, TagOptions,
    TagReferenceData, TagResourceKind, TagStruct, TagStructMut, format_group_tag, parse_group_tag,
};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

mod companions;
pub use companions::*;
mod resources;
use resources::*;

/// A schema field name and its `{former name}` aliases, each as the key
/// [`clean_field_key`] gives it, so they meet the lookups made with it.
fn field_name_aliases(name: &str) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    for part in name.split(['{', '}', '|']) {
        let key = clean_field_key(part.trim());
        if !key.is_empty() && !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

/// A field name reduced to the key the matcher compares on.
///
/// Element indices and field ordinals come off, the markup grammar's annotations
/// are already gone by the time a tag carries the name, and the result is
/// lowercased so two schemas that disagree only on capitalisation still pair. The
/// editor has its own copy for display purposes; this one is the converter's, and
/// every alias table in here is keyed with it — keying with anything else silently
/// loses every rename whose name carries a capital, an underscore or a hyphen.
pub fn clean_field_key(name: &str) -> String {
    // A plain field name — no path syntax, no markup — comes back from the
    // parse/strip/render round trip trimmed at the end and nothing else. Nearly
    // every name the converter keys is one, and it keys them per field per
    // element, so skip the half-dozen allocations the round trip costs.
    // `clean_field_key_is_the_round_trip_for_every_schema_name` holds the two
    // together.
    if !name.bytes().any(|b| {
        matches!(b, b'/' | b':' | b'#' | b'[' | b']' | b'&' | b'{' | b'*' | b'!' | b'^' | b'|')
    }) {
        return name.trim_end().to_ascii_lowercase();
    }
    clean_field_key_round_trip(name)
}

fn clean_field_key_round_trip(name: &str) -> String {
    TagFieldPath::parse(name)
        .strip_node_indices()
        .to_string()
        .to_ascii_lowercase()
}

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

/// Every file beneath `root`, symlinks not followed.
///
/// Stands in for the editor's `walkdir` dependency, which the engine has no other
/// use for. An unreadable directory is skipped rather than fatal: a kit walk is a
/// best-effort survey of someone else's install, and one locked folder should not
/// fail a conversion.
pub fn walk_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            // `DirEntry::file_type` does not follow the link, which is what
            // `follow_links(false)` bought.
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                out.push(entry.path());
            }
        }
    }
    out
}

/// Read a tag from disk, honoring the classic (Halo CE / Halo 2) formats.
///
/// Classic containers carry no embedded `blay` layout, so **`TagFile::read` cannot
/// parse them** — the per-game JSON schema has to be supplied out of band. Reaching
/// for `TagFile::read` here fails silently and in a way that never points at the
/// reader: it has variously looked like a missing kit template, a tag that would not
/// reopen after writing, and a dropped byte cache. Anything in the converter that
/// opens a tag from a kit goes through this.
pub fn read_tag_for_conversion(
    path: &Path,
    game: Option<&str>,
    definitions_root: Option<&Path>,
    group_tag: u32,
) -> Result<TagFile, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("Could not read {}: {error}", path.display()))?;
    if ClassicHeader::parse(&bytes).is_some() {
        let game = game.ok_or("classic tag requires a detected game profile")?;
        let definitions_root = definitions_root.ok_or("classic tag requires a definitions root")?;
        let group_name = game_group_name(definitions_root, game, group_tag)?;
        let definition = definitions_root.join(game).join(format!("{group_name}.json"));
        let layout = TagLayout::from_json(&definition).map_err(|error| {
            format!("failed to load classic layout {}: {error}", definition.display())
        })?;
        return read_classic_tag_file(&bytes, layout)
            .map_err(|error| format!("failed to decode classic tag: {error}"));
    }
    TagFile::read(path).map_err(|error| format!("Could not read {}: {error}", path.display()))
}

/// The name `game` gives `group_tag`, from its own `_meta.json` tag index.
///
/// Not [`crate::paths::group_tag_to_extension`]: that table merges every game
/// and lets Halo 3 win a collision, so for Halo CE it turns `coll` into
/// `collision_model` where CE's group is `model_collision_geometry` (likewise
/// `mode`, `fog `, `rain`, `smet`, and Halo 2's `gldf`). The name is both the
/// definition file's stem and the tag's file extension.
fn game_group_name(definitions_root: &Path, game: &str, group_tag: u32) -> Result<String, String> {
    GameTagIndex::load_cached(definitions_root, game)?
        .by_tag
        .get(&group_tag)
        .cloned()
        .ok_or_else(|| format!("{game} has no tag group '{}'", format_group_tag(group_tag)))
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

const CONVERSION_MAPPING_CATALOG: &str = include_str!("conversion_mappings.json");

/// The conversion mapping catalog compiled into the converter, as the JSON
/// text it parses: reviewed group aliases, struct and field mappings, and
/// accepted field drops, keyed by game profile.
///
/// For tools that report on the same judgement the converter applies (such
/// as a tag-compatibility database) and must not read a copy that can drift
/// from it.
pub fn conversion_mapping_catalog() -> &'static str {
    CONVERSION_MAPPING_CATALOG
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
    Unsupported,
    Truncated,
    Warning,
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

#[derive(Default)]
pub struct TagConversionReport {
    pub copied_exact: usize,
    pub converted_semantic: usize,
    pub mapped_aliases: usize,
    pub defaulted_target: usize,
    pub unsupported_source: usize,
    pub truncated: usize,
    /// Pageable resources carried across whole. Worth counting separately from
    /// ordinary fields: one of these can be the bulk of the tag, and a reader
    /// comparing an animation graph's before and after wants to see that its
    /// payload went with it.
    pub transferred_resources: usize,
    /// References left empty because the target game has no such tag class.
    ///
    /// Counted apart from `unsupported_source` because it is a different kind
    /// of fact: not a field the conversion failed to carry, but one the
    /// destination has no home for by design. It is also the count a user acts
    /// on — each one is something to reconnect by hand.
    pub dropped_references: usize,
    /// Field paths that would have refused this conversion under
    /// [`LossPolicy::FailClosed`], populated only under [`LossPolicy::Accept`].
    ///
    /// Machine-readable on purpose. A caller offering the user the choice has to
    /// tell "held back for audited loss" apart from "failed" without matching on
    /// the text of an error message, and has to be able to list what goes.
    pub fail_closed_losses: Vec<String>,
    pub issues: Vec<ConversionIssue>,
}

impl TagConversionReport {
    /// Add an earlier hop's loss counters to this report.
    ///
    /// A routed conversion carries every hop's issues into the final report,
    /// so the counters a user reads beside them (the references to reconnect,
    /// the fields that did not carry) have to cover the same hops. The tallies
    /// of what arrived (`copied_exact`, `converted_semantic`, `mapped_aliases`,
    /// `transferred_resources`) describe the final tag and are left to the last
    /// hop: summing them would count the same field once per hop.
    fn absorb_losses(&mut self, earlier: &TagConversionReport) {
        self.defaulted_target += earlier.defaulted_target;
        self.unsupported_source += earlier.unsupported_source;
        self.truncated += earlier.truncated;
        self.dropped_references += earlier.dropped_references;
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
}

#[derive(serde::Deserialize)]
struct ConversionMappingCatalog {
    version: u32,
    coverage: String,
    /// Canonical groups whose five-game mapping surface has been reviewed.
    /// Most fields in these groups deliberately remain schema-derived; this
    /// list makes that coverage explicit and machine-checkable without
    /// duplicating thousands of identical field names in the JSON catalog.
    #[serde(default)]
    covered_groups: Vec<String>,
    #[serde(default)]
    struct_mappings: Vec<StructMappingRule>,
    #[serde(default)]
    incompatible_pairs: Vec<IncompatiblePairRule>,
    #[serde(default)]
    unusable_schemas: Vec<UnusableSchemaRule>,
    #[serde(default)]
    reference_drops: Vec<ReferenceDropRule>,
    /// Source fields the target profile does not define at all, reviewed and
    /// accepted as dropped.
    ///
    /// `reference_drops` answers the same question for tag references only.
    /// This covers everything else, and exists because the fail-closed groups
    /// cannot otherwise distinguish "the destination has no such field, and we
    /// have checked that is fine" from "something went wrong". Without it every
    /// Halo Reach animation graph refuses on the two node-flag bytes Campaign
    /// Evolved does not carry.
    #[serde(default)]
    accepted_field_drops: Vec<ReferenceDropRule>,
    /// Inline `data` blobs both profiles declare but neither can hand to the
    /// other, reviewed and accepted as lost.
    ///
    /// Distinct from `accepted_field_drops`, which is for fields the target does
    /// not declare *at all*. Here both sides have the field and the blob still
    /// cannot cross, because the opaque copy path pairs on the data definition's
    /// name and the two disagree. Keeping the two apart is what lets each be
    /// checked for the invariant that actually applies to it — an accepted field
    /// drop must be absent on the far side, and one of these must be present.
    #[serde(default)]
    accepted_payload_drops: Vec<ReferenceDropRule>,
    #[serde(default)]
    field_aliases: Vec<FieldAliasRule>,
    #[serde(default)]
    option_aliases: Vec<OptionAliasRule>,
    /// Groups the same tag class is called by in different profiles.
    ///
    /// Every other rule kind maps *within* a group; this one decides which group
    /// a conversion even lands in. Without it a renamed class is simply absent:
    /// an H2 projectile's attachment points at a `contrail`, Halo 3 calls that
    /// class `contrail_system`, so the canonical-name lookup finds nothing and
    /// the reference is dropped. Measured on
    /// `battle_rifle_bullet.projectile` — one lost reference, reported as
    /// `dropped_refs=1`.
    #[serde(default)]
    group_aliases: Vec<GroupAliasRule>,
    #[serde(default)]
    payload_aliases: Vec<PayloadAliasRule>,
    /// Source structs whose fields the target keeps one level up, reviewed and
    /// declared. See [`lift_unmatched_source_structs`].
    #[serde(default)]
    flattened_structs: Vec<FlattenedStructRule>,
}

/// A source struct the target flattened into its parent, keeping the
/// struct's fields one level up under the same names. No pair needs one at
/// present: the Halo 1 bitmap sub-structs that did (`processing`, `color
/// plate`, `more processing`) were an artifact of the HABT-derived Halo 1
/// definitions, and the tool.exe-derived ones keep those fields on the root
/// exactly as Halo 2 does.
///
/// Declared rather than derived. Lifting *every* unmatched struct's children by
/// name was tried and measured: across a Halo 1 -> Halo 2 sweep it placed 108
/// fields in six groups, and some of those were guesses — three `hud_globals`
/// colour structs competing for one root `default color`, a damage effect's
/// `screen flash/duration` and `low frequency vibrate/duration` for one root
/// `duration`. A wrong value in the right-typed field is invisible in any
/// report, so each flattening is reviewed and listed here.
#[derive(serde::Deserialize)]
struct FlattenedStructRule {
    group: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    /// The source struct's path from the root, as the converter reports it.
    source_path: String,
    reason: String,
}

#[derive(serde::Deserialize)]
struct GroupAliasRule {
    source: String,
    target: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    reason: String,
}

#[derive(serde::Deserialize)]
struct FieldAliasRule {
    group: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    /// Parsed when the catalog loads, so matching compares bytes rather than
    /// re-reading hex for every candidate pair; a malformed one fails the load.
    #[serde(default, deserialize_with = "deserialize_struct_guid")]
    source_struct_guid: Option<[u8; 16]>,
    #[serde(default, deserialize_with = "deserialize_struct_guid")]
    target_struct_guid: Option<[u8; 16]>,
    source: String,
    target: String,
}

fn deserialize_struct_guid<'de, D>(deserializer: D) -> Result<Option<[u8; 16]>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let Some(text) = <Option<String> as serde::Deserialize>::deserialize(deserializer)? else {
        return Ok(None);
    };
    parse_schema_guid(&text)
        .map(Some)
        .ok_or_else(|| serde::de::Error::custom(format!("invalid struct GUID {text:?}")))
}

/// A reviewed pair of `data` definition names that hold the same kind of payload.
///
/// The derived rule — carry a blob when both sides declare the *same* data
/// definition name — covers pairs whose schemas agree on the name. It cannot cover
/// a rename: Halo 3 calls the bitmap pixels `bitmap_group_pixel_data_def`, and
/// Halo 2's definitions, recovered from tool.exe, call them `bitmap_pixel_data`
/// where Halo 1 says `processed_pixel_data_data` — the same field name and the
/// same bytes in all three. Renames are judgement, so they are declared here.
#[derive(serde::Deserialize)]
struct PayloadAliasRule {
    group: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    source_definition: String,
    target_definition: String,
    /// Why the two definitions carry the same payload. Required, like every
    /// other reviewed rule's.
    #[serde(default)]
    reason: String,
}

#[derive(serde::Deserialize)]
struct StructMappingRule {
    group: String,
    source_games: Vec<String>,
    target_games: Vec<String>,
    source_path: String,
    target_path: String,
    /// Whether swapping the two paths is also a valid reparent.
    ///
    /// True for a pair that merely nests the same body at different depths, which
    /// is every rule here except one. It is *false* for `shader` -> `material`,
    /// because the reparent is only correct when the target group is `material`:
    /// going the other way the source is Halo 4's vestigial `shader`, whose root
    /// has the same shape as Reach's, so reparenting it into Reach's
    /// `render_method` finds nothing while plain root-to-root matches both
    /// `render_method` and `material name`.
    #[serde(default = "yes")]
    bidirectional: bool,
}

fn yes() -> bool {
    true
}

#[derive(serde::Deserialize)]
struct IncompatiblePairRule {
    group: String,
    source_games: Vec<String>,
    target_games: Vec<String>,
    reason: String,
}

#[derive(serde::Deserialize)]
struct UnusableSchemaRule {
    group: String,
    games: Vec<String>,
    reason: String,
}

#[derive(serde::Deserialize)]
struct ReferenceDropRule {
    group: String,
    source_games: Vec<String>,
    target_games: Vec<String>,
    source_path: String,
    reason: String,
}

#[derive(serde::Deserialize)]
struct OptionAliasRule {
    group: String,
    field: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    source: String,
    target: String,
}

impl ConversionMappingCatalog {
    /// The embedded catalog, parsed and validated once per process — every
    /// conversion consults it, and parsing it is not free.
    fn load() -> Result<&'static Self, String> {
        static CATALOG: std::sync::LazyLock<Result<ConversionMappingCatalog, String>> =
            std::sync::LazyLock::new(ConversionMappingCatalog::parse);
        CATALOG.as_ref().map_err(Clone::clone)
    }

    fn parse() -> Result<Self, String> {
        let catalog: Self = serde_json::from_str(CONVERSION_MAPPING_CATALOG)
            .map_err(|error| format!("Could not parse conversion_mappings.json: {error}"))?;
        if catalog.version != 1 {
            return Err(format!(
                "Unsupported conversion mapping catalog version {}",
                catalog.version
            ));
        }
        if catalog.coverage != "all_supported_groups" {
            return Err(format!(
                "Unsupported conversion mapping coverage policy {}",
                catalog.coverage
            ));
        }
        let mut covered_groups = HashSet::new();
        for (index, group) in catalog.covered_groups.iter().enumerate() {
            let normalized = group.trim().to_ascii_lowercase();
            if normalized.is_empty() {
                return Err(format!(
                    "conversion_mappings.json covered_groups[{index}] is empty"
                ));
            }
            if !covered_groups.insert(normalized) {
                return Err(format!(
                    "conversion_mappings.json covered_groups[{index}] duplicates {group}"
                ));
            }
        }
        for (index, rule) in catalog.field_aliases.iter().enumerate() {
            validate_mapping_rule_scope(
                "field_aliases",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
                &rule.source,
                &rule.target,
            )?;
        }
        for (index, rule) in catalog.group_aliases.iter().enumerate() {
            validate_mapping_rule_scope(
                "group_aliases",
                index,
                &rule.source,
                &rule.source_games,
                &rule.target_games,
                &rule.source,
                &rule.target,
            )?;
            // A group alias decides which tag class a conversion lands in, so an
            // unscoped one would rename a class in every direction at once.
            if rule.source_games.is_empty() || rule.target_games.is_empty() {
                return Err(format!(
                    "conversion_mappings.json group_aliases[{index}] must name both \
                     source_games and target_games"
                ));
            }
            if normalized_names_equal(&rule.source, &rule.target) {
                return Err(format!(
                    "conversion_mappings.json group_aliases[{index}] renames a group to itself"
                ));
            }
            if rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json group_aliases[{index}] needs a reason"
                ));
            }
        }
        for (index, rule) in catalog.struct_mappings.iter().enumerate() {
            validate_game_scopes(
                "struct_mappings",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if rule.source_path.split('/').any(str::is_empty) && !rule.source_path.is_empty()
                || rule.target_path.split('/').any(str::is_empty) && !rule.target_path.is_empty()
            {
                return Err(format!(
                    "conversion_mappings.json struct_mappings[{index}] has an invalid path"
                ));
            }
        }
        for (index, rule) in catalog.incompatible_pairs.iter().enumerate() {
            validate_game_scopes(
                "incompatible_pairs",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json incompatible_pairs[{index}] has no reason"
                ));
            }
        }
        for (index, rule) in catalog.unusable_schemas.iter().enumerate() {
            validate_game_scopes(
                "unusable_schemas",
                index,
                &rule.group,
                &rule.games,
                &rule.games,
            )?;
            if rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json unusable_schemas[{index}] has no reason"
                ));
            }
        }
        for (index, rule) in catalog.reference_drops.iter().enumerate() {
            validate_game_scopes(
                "reference_drops",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if clean_field_key(&rule.source_path).is_empty() || rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json reference_drops[{index}] has an empty path or reason"
                ));
            }
        }
        for (index, rule) in catalog.accepted_field_drops.iter().enumerate() {
            validate_game_scopes(
                "accepted_field_drops",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if clean_field_key(&rule.source_path).is_empty() || rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json accepted_field_drops[{index}] has an empty path or reason"
                ));
            }
        }
        for (index, rule) in catalog.flattened_structs.iter().enumerate() {
            validate_game_scopes(
                "flattened_structs",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if clean_field_key(&rule.source_path).is_empty() || rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json flattened_structs[{index}] has an empty path or reason"
                ));
            }
        }
        for (index, rule) in catalog.accepted_payload_drops.iter().enumerate() {
            validate_game_scopes(
                "accepted_payload_drops",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if clean_field_key(&rule.source_path).is_empty() || rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json accepted_payload_drops[{index}] has an empty path or reason"
                ));
            }
        }
        for (index, rule) in catalog.payload_aliases.iter().enumerate() {
            validate_game_scopes(
                "payload_aliases",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if rule.source_definition.trim().is_empty()
                || rule.target_definition.trim().is_empty()
                || rule.reason.trim().is_empty()
            {
                return Err(format!(
                    "conversion_mappings.json payload_aliases[{index}] has an empty definition or reason"
                ));
            }
        }
        for (index, rule) in catalog.option_aliases.iter().enumerate() {
            validate_mapping_rule_scope(
                "option_aliases",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
                &rule.source,
                &rule.target,
            )?;
            if normalize_option_name(&rule.field).is_empty() {
                return Err(format!(
                    "conversion_mappings.json option_aliases[{index}] has an empty field"
                ));
            }
        }
        Ok(catalog)
    }

    /// The field alias rules filed under `group`, or under the name
    /// [`Self::group_alias`] gives it on the other side of the pair.
    fn field_rules_for<'s>(
        &'s self,
        group: &str,
        source_game: &str,
        target_game: &str,
    ) -> impl Iterator<Item = &'s FieldAliasRule> {
        let other_name = self.group_alias(group, source_game, target_game).map(str::to_owned);
        let group = group.to_owned();
        self.field_aliases.iter().filter(move |rule| {
            rule.group.eq_ignore_ascii_case(&group)
                || other_name.as_deref().is_some_and(|name| rule.group.eq_ignore_ascii_case(name))
        })
    }

    /// What a field the source calls `source_name` is called on the target,
    /// by a reviewed rule that names no struct GUIDs, read in whichever
    /// direction the pair runs. `None` when no rule renames it.
    fn renamed_field(&self, group: &str, source_game: &str, target_game: &str, source_name: &str) -> Option<&str> {
        self.field_rules_for(group, source_game, target_game)
            .filter(|rule| rule.source_struct_guid.is_none() && rule.target_struct_guid.is_none())
            .find_map(|rule| {
                let games = RuleGames {
                    source_games: &rule.source_games,
                    target_games: &rule.target_games,
                    source_game,
                    target_game,
                };
                if games.forward() && normalized_names_equal(&rule.source, source_name) {
                    Some(rule.target.as_str())
                } else if games.reverse() && normalized_names_equal(&rule.target, source_name) {
                    Some(rule.source.as_str())
                } else {
                    None
                }
            })
    }

    fn field_names_match(&self, request: &FieldMappingRequest<'_>) -> bool {
        // A field rule is filed under one spelling of a renamed group. Read in
        // reverse (Halo 4's `tracer_system` back to `contrail_system`) the
        // request names the source group, so the rule is found under the name
        // the group takes on the other side too.
        self.field_rules_for(request.group, request.source_game, request.target_game).any(|rule| {
            let games = RuleGames {
                source_games: &rule.source_games,
                target_games: &rule.target_games,
                source_game: request.source_game,
                target_game: request.target_game,
            };
            mapping_rule_direction_matches(games, &rule.source, &rule.target, request.source_name, request.target_name)
                && guid_rule_matches(
                    games,
                    rule.source_struct_guid,
                    rule.target_struct_guid,
                    request.source_guid,
                    request.target_guid,
                )
        })
    }

    fn option_names_match(
        &self,
        group: &str,
        field_path: &str,
        source_game: &str,
        target_game: &str,
        source_name: &str,
        target_name: &str,
    ) -> bool {
        let field = field_path
            .rsplit('/')
            .next()
            .unwrap_or(field_path)
            .split('[')
            .next()
            .unwrap_or(field_path);
        self.option_aliases.iter().any(|rule| {
            rule.group.eq_ignore_ascii_case(group)
                && normalize_option_name(&rule.field) == normalize_option_name(field)
                && mapping_rule_direction_matches(
                    RuleGames {
                        source_games: &rule.source_games,
                        target_games: &rule.target_games,
                        source_game,
                        target_game,
                    },
                    &rule.source,
                    &rule.target,
                    source_name,
                    target_name,
                )
        })
    }

    /// Whether a reviewed rule says these two `data` definitions hold the same kind
    /// of payload, so the bytes may be carried verbatim. Bidirectional, like every
    /// other section.
    fn payload_alias_allows(
        &self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_definition: &str,
        target_definition: &str,
    ) -> bool {
        self.payload_aliases.iter().any(|rule| {
            if !rule.group.eq_ignore_ascii_case(group) {
                return false;
            }
            let forward = game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && rule.source_definition == source_definition
                && rule.target_definition == target_definition;
            let reverse = game_scope_matches(&rule.source_games, target_game)
                && game_scope_matches(&rule.target_games, source_game)
                && rule.source_definition == target_definition
                && rule.target_definition == source_definition;
            forward || reverse
        })
    }

    /// Whether the struct at `source_path` is declared flattened for this pair.
    fn flattens_struct(
        &self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> bool {
        let path = clean_field_key_round_trip(source_path);
        self.flattened_structs.iter().any(|rule| {
            rule.group.eq_ignore_ascii_case(group)
                && game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && clean_field_key_round_trip(&rule.source_path) == path
        })
    }

    fn struct_mapping<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
    ) -> Option<(&'a str, &'a str)> {
        self.struct_mappings.iter().find_map(|rule| {
            if !rule.group.eq_ignore_ascii_case(group) {
                return None;
            }
            if game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
            {
                Some((rule.source_path.as_str(), rule.target_path.as_str()))
            } else if rule.bidirectional
                && game_scope_matches(&rule.source_games, target_game)
                && game_scope_matches(&rule.target_games, source_game)
            {
                Some((rule.target_path.as_str(), rule.source_path.as_str()))
            } else {
                None
            }
        })
    }

    fn incompatibility_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
    ) -> Option<&'a str> {
        self.incompatible_pairs.iter().find_map(|rule| {
            (rule.group.eq_ignore_ascii_case(group)
                && ((game_scope_matches(&rule.source_games, source_game)
                    && game_scope_matches(&rule.target_games, target_game))
                    || (game_scope_matches(&rule.source_games, target_game)
                        && game_scope_matches(&rule.target_games, source_game))))
            .then_some(rule.reason.as_str())
        })
    }

    fn unusable_schema_reason<'a>(&'a self, group: &str, game: &str) -> Option<&'a str> {
        self.unusable_schemas.iter().find_map(|rule| {
            (rule.group.eq_ignore_ascii_case(group) && game_scope_matches(&rule.games, game))
                .then_some(rule.reason.as_str())
        })
    }

    fn reference_drop_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> Option<&'a str> {
        self.reference_drops.iter().find_map(|rule| {
            (rule.group.eq_ignore_ascii_case(group)
                && game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && clean_field_key(&rule.source_path) == clean_field_key(source_path))
            .then_some(rule.reason.as_str())
        })
    }

    /// Why a source field with no target counterpart is an accepted loss.
    ///
    /// Checks both sections: a reference and an ordinary field are the same
    /// question to a caller asking "was this drop reviewed?", and splitting the
    /// lookup would let a rule filed in the wrong one silently stop working.
    fn accepted_drop_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> Option<&'a str> {
        // A rule covers its own path *and* everything beneath it. When the
        // target has no `facial wrinkle events` block at all, it has none of
        // the fields inside one either, and the converter reports those
        // children individually — 85 of HREK's cinematic head graphs refused on
        // `.../facial wrinkle events[0]/wrinkle name` while the rule named the
        // block. Matching by ancestry is what a dropped container means.
        //
        // `is_ancestor_of` compares segment by segment and ignores element
        // indices, so this cannot match a differently-named sibling and one
        // rule covers every element of a repeated block.
        let matches = |rule: &'a ReferenceDropRule| {
            if !rule.group.eq_ignore_ascii_case(group)
                || !game_scope_matches(&rule.source_games, source_game)
                || !game_scope_matches(&rule.target_games, target_game)
            {
                return None;
            }
            let covered = crate::TagFieldPath::parse(&clean_field_key(&rule.source_path));
            let reported = crate::TagFieldPath::parse(&clean_field_key(source_path));
            covered.is_ancestor_of(&reported).then_some(rule.reason.as_str())
        };
        self.accepted_field_drops
            .iter()
            .find_map(matches)
            .or_else(|| self.reference_drops.iter().find_map(matches))
    }

    /// Why an inline `data` blob is reviewed as safe to lose.
    ///
    /// Only consulted by the payload check. A blob the target declares but
    /// cannot be handed is a different situation from a field it does not have,
    /// and answering both from one list would mean neither could be validated.
    fn accepted_payload_drop_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> Option<&'a str> {
        self.accepted_payload_drops.iter().find_map(|rule| {
            if !rule.group.eq_ignore_ascii_case(group)
                || !game_scope_matches(&rule.source_games, source_game)
                || !game_scope_matches(&rule.target_games, target_game)
            {
                return None;
            }
            let covered = crate::TagFieldPath::parse(&clean_field_key(&rule.source_path));
            let reported = crate::TagFieldPath::parse(&clean_field_key(source_path));
            covered.is_ancestor_of(&reported).then_some(rule.reason.as_str())
        })
    }
}

fn validate_game_scopes(
    section: &str,
    index: usize,
    group: &str,
    source_games: &[String],
    target_games: &[String],
) -> Result<(), String> {
    if group.trim().is_empty() || source_games.is_empty() || target_games.is_empty() {
        return Err(format!(
            "conversion_mappings.json {section}[{index}] has an empty group or game scope"
        ));
    }
    for game in source_games.iter().chain(target_games) {
        if !CONVERSION_PROFILES.contains(&game.as_str()) {
            return Err(format!(
                "conversion_mappings.json {section}[{index}] uses unsupported game {game}"
            ));
        }
    }
    Ok(())
}

fn validate_mapping_rule_scope(
    section: &str,
    index: usize,
    group: &str,
    source_games: &[String],
    target_games: &[String],
    source: &str,
    target: &str,
) -> Result<(), String> {
    if group.trim().is_empty()
        || normalize_option_name(source).is_empty()
        || normalize_option_name(target).is_empty()
    {
        return Err(format!(
            "conversion_mappings.json {section}[{index}] has an empty group or name"
        ));
    }
    for game in source_games.iter().chain(target_games) {
        if !CONVERSION_PROFILES.contains(&game.as_str()) {
            return Err(format!(
                "conversion_mappings.json {section}[{index}] uses unsupported game {game}"
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct FieldMappingRequest<'a> {
    group: &'a str,
    source_game: &'a str,
    target_game: &'a str,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
    source_name: &'a str,
    target_name: &'a str,
}

/// A rule's game scopes beside the conversion's games. Every mapping rule reads both
/// ways: forward when its source and target scopes hold the conversion's source and
/// target games, in reverse when they hold them the other way round.
#[derive(Clone, Copy)]
struct RuleGames<'a> {
    source_games: &'a [String],
    target_games: &'a [String],
    source_game: &'a str,
    target_game: &'a str,
}

impl RuleGames<'_> {
    fn forward(self) -> bool {
        game_scope_matches(self.source_games, self.source_game)
            && game_scope_matches(self.target_games, self.target_game)
    }

    fn reverse(self) -> bool {
        game_scope_matches(self.source_games, self.target_game)
            && game_scope_matches(self.target_games, self.source_game)
    }
}

fn mapping_rule_direction_matches(
    games: RuleGames<'_>,
    rule_source: &str,
    rule_target: &str,
    source_name: &str,
    target_name: &str,
) -> bool {
    let forward = games.forward()
        && normalized_names_equal(rule_source, source_name)
        && normalized_names_equal(rule_target, target_name);
    let reverse = games.reverse()
        && normalized_names_equal(rule_source, target_name)
        && normalized_names_equal(rule_target, source_name);
    forward || reverse
}

fn game_scope_matches(games: &[String], game: &str) -> bool {
    games.is_empty() || games.iter().any(|candidate| candidate == game)
}

fn normalized_names_equal(left: &str, right: &str) -> bool {
    normalize_option_name(left) == normalize_option_name(right)
}

fn guid_rule_matches(
    games: RuleGames<'_>,
    source_rule: Option<[u8; 16]>,
    target_rule: Option<[u8; 16]>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
) -> bool {
    let forward = games.forward()
        && source_rule.is_none_or(|guid| guid == source_guid)
        && target_rule.is_none_or(|guid| guid == target_guid);
    let reverse = games.reverse()
        && source_rule.is_none_or(|guid| guid == target_guid)
        && target_rule.is_none_or(|guid| guid == source_guid);
    forward || reverse
}

/// How a struct is addressed in an alias table.
///
/// A GUID is the right key where there is one: it survives a struct rename, so
/// `weapon_group` and `weapon_block_struct` share an entry. But **every struct in
/// `haloce_mcc` (752) and `halo2_mcc` (2,323) has an all-zero GUID** — they were
/// dumped from HABT classic XML layouts — so keying on it alone collapses a whole
/// classic game onto one bucket and leaks aliases between unrelated structs. Fall
/// back to the struct's own name there, which is a JSON object key and therefore
/// unique within the group.
fn schema_struct_key(guid: [u8; 16], struct_name: &str) -> String {
    if guid == [0u8; 16] {
        format!("name:{}", struct_name.to_ascii_lowercase())
    } else {
        // One allocation, not one per byte: this runs for every candidate
        // pair the field matcher tries.
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut key = String::with_capacity(32);
        for byte in guid {
            key.push(char::from(HEX[usize::from(byte >> 4)]));
            key.push(char::from(HEX[usize::from(byte & 0x0F)]));
        }
        key
    }
}

#[derive(Default)]
struct SchemaFieldAliases {
    by_struct: HashMap<String, HashMap<String, HashSet<String>>>,
    /// Cleaned field key -> the `:units` annotation the *schema* gives it.
    ///
    /// A tag's own layout stores the display name only — `clean_blay_field_name`
    /// cuts at `:` and `#` — so by the time the converter sees a field, its unit
    /// is gone. The schema is the only place left that says whether `grenade
    /// angle` is degrees, and that is what decides an `angle`/`real` rescale.
    /// Keyed group-wide rather than per struct because the answer is a property
    /// of the field's name, and a struct GUID is unavailable for the classic
    /// profiles anyway.
    units: HashMap<String, String>,
    /// Cleaned keys whose *schema* name carries `*` — the editor-owned marker —
    /// by [`schema_struct_key`] of the struct declaring them.
    ///
    /// Stripped from a tag's own layout just like `:units`, so it has to be read
    /// off the definition. Used to tell an opaque blob the author wrote from one
    /// the toolchain wrote and will overwrite.
    ///
    /// Per struct, unlike `units`: the marker belongs to one struct's field, and
    /// a group reuses plain names for unrelated fields. Keyed group-wide, a
    /// scenario's split-resource `effect scenery*` reference marked the root's
    /// `effect scenery` placement block as well.
    editor_owned: HashMap<String, HashSet<String>>,
    /// Cleaned keys whose *schema* name carries `!` — engine-managed / not in
    /// cache — by struct, as `editor_owned` is. Stripped from a tag's own
    /// layout, so it too must come from here.
    engine_managed: HashMap<String, HashSet<String>>,
    /// Each tag reference's `allowed` groups, by struct and then cleaned field
    /// key. A layout drops the list from its field records, so the schema is
    /// the only place that says which classes a reference field may hold.
    reference_groups: HashMap<String, HashMap<String, Vec<u32>>>,
}

/// [`schema_struct_key`] for a struct definition, as the per-struct tables
/// are looked up with.
fn struct_definition_key(definition: crate::TagStructDefinition<'_>) -> String {
    schema_struct_key(definition.guid(), definition.name())
}

type CachedAliases = (crate::schema::DefinitionStamp, std::sync::Arc<SchemaFieldAliases>);

/// Alias tables already built, by canonical definition path — see
/// [`SchemaFieldAliases::load_cached`].
static SCHEMA_FIELD_ALIASES: std::sync::LazyLock<std::sync::Mutex<HashMap<PathBuf, CachedAliases>>> =
    std::sync::LazyLock::new(Default::default);

impl SchemaFieldAliases {
    /// [`Self::load`], once per definition for the life of the process —
    /// checked against the size and modification time of the definition,
    /// `_meta.json` and every ancestor definition `load` absorbs, as
    /// `TagLayout::from_json` checks its cache. Every
    /// conversion loads the tables for both its groups, and building them
    /// re-parses the group and every ancestor schema.
    fn load_cached(path: &Path) -> Result<std::sync::Arc<Self>, String> {
        let key = fs::canonicalize(path)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        let lock = || SCHEMA_FIELD_ALIASES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((cached_stamp, aliases)) = lock().get(&key)
            && cached_stamp.is_current()
        {
            return Ok(aliases.clone());
        }
        let stamp = crate::schema::definition_stamp(&key);
        let aliases = std::sync::Arc::new(Self::load(path)?);
        lock().insert(key, (stamp, aliases.clone()));
        Ok(aliases)
    }

    fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|error| format!("Could not parse {}: {error}", path.display()))?;
        let mut result = Self::default();
        // A group's JSON carries only its *own* registry. Anything it inherits
        // — `biped` -> `unit` -> `object`, which is where `grenade angle:degrees`
        // actually lives — sits in the ancestor files, so a lookup that reads one
        // file sees neither their aliases nor their units. Walk the chain the way
        // the engine's `merge_parent_schemas` does, tolerating a missing
        // `_meta.json` or parent file as "no parent".
        for value in std::iter::once(value)
            .chain(ancestor_schemas(path))
            .collect::<Vec<_>>()
        {
            result.absorb(&value);
        }
        Ok(result)
    }

    fn absorb(&mut self, value: &Value) {
        let result = self;
        let Some(structs) = value.get("structs").and_then(Value::as_object) else {
            return;
        };
        for (struct_name, structure) in structs {
            let (Some(guid), Some(fields)) = (
                structure
                    .get("guid")
                    .and_then(Value::as_str)
                    .and_then(parse_schema_guid),
                structure.get("fields").and_then(Value::as_array),
            ) else {
                continue;
            };
            let struct_key = schema_struct_key(guid, struct_name);
            let aliases = result.by_struct.entry(struct_key.clone()).or_default();
            for field in fields {
                let Some(name) = field.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let base = name.split(['#', ':']).next().unwrap_or(name);
                // The markers are presence-tested over the whole name, as the
                // engine's own parse does: a `*` or `!` after a `:units`
                // annotation (`mass:kg*!`) marks the field just the same.
                let markup = crate::field_name::parse_field_name(name);
                if markup.read_only {
                    result
                        .editor_owned
                        .entry(struct_key.clone())
                        .or_default()
                        .insert(clean_field_key(base));
                }
                if markup.hidden || base.trim_start().starts_with("runtime ") {
                    result
                        .engine_managed
                        .entry(struct_key.clone())
                        .or_default()
                        .insert(clean_field_key(base));
                }
                if field.get("type").and_then(Value::as_str) == Some("tag_reference")
                    && let Some(allowed) = field
                        .get("definition")
                        .and_then(|definition| definition.get("allowed"))
                        .and_then(Value::as_array)
                {
                    let groups: Vec<u32> = allowed
                        .iter()
                        .filter_map(Value::as_str)
                        .filter_map(parse_group_tag)
                        .collect();
                    result
                        .reference_groups
                        .entry(struct_key.clone())
                        .or_default()
                        .insert(clean_field_key(base), groups);
                }
                if let Some(unit) = field_unit_annotation(name) {
                    // Keyed by the base name, because that is all a tag's own
                    // layout keeps and so all the converter can look up with.
                    result.units.insert(clean_field_key(base), unit);
                }
                // Keyed with `clean_field_key`, the same function every lookup uses.
                //
                // Not through `option_name_aliases`, which normalizes for *enum
                // option* comparison: it turns `_`/`-` into spaces, while `matches`
                // is called with `clean_field_key`, which keeps them. Keying with
                // one and looking up with the other silently lost every `{former
                // name}` alias whose name carries an underscore or a hyphen, as
                // Reach's `bloom_highlight{bloom_point}` against Halo 3's
                // `bloom_point`.
                let names = field_name_aliases(base);
                for name in &names {
                    aliases
                        .entry(name.clone())
                        .or_default()
                        .extend(names.iter().filter(|alias| *alias != name).cloned());
                }
            }
        }
    }

    fn matches(&self, guid: [u8; 16], struct_name: &str, left: &str, right: &str) -> bool {
        self.by_struct
            .get(&schema_struct_key(guid, struct_name))
            .and_then(|fields| fields.get(left))
            .is_some_and(|aliases| aliases.contains(right))
    }

    fn unit_of(&self, key: &str) -> Option<&str> {
        self.units.get(key).map(String::as_str)
    }

    /// Whether the struct `struct_key` names marks its field `key` with `*`.
    fn is_editor_owned(&self, struct_key: &str, key: &str) -> bool {
        self.marked(&self.editor_owned, struct_key, key)
    }

    /// Whether the struct `struct_key` names marks its field `key` with `!`
    /// or `runtime `.
    fn is_engine_managed(&self, struct_key: &str, key: &str) -> bool {
        self.marked(&self.engine_managed, struct_key, key)
    }

    /// The groups the reference field `key` of the struct `struct_key` names
    /// may hold, or `None` when the schema does not say.
    fn allowed_reference_groups(&self, struct_key: &str, key: &str) -> Option<&[u32]> {
        self.reference_groups.get(struct_key)?.get(key).map(Vec::as_slice)
    }

    /// Look `key` up in the marks of the struct `struct_key` names. A struct
    /// these schemas do not declare at all (a template saved under an older
    /// layout, whose struct GUID has since changed) has nothing per struct to
    /// go on, so for it a mark on that name anywhere in the group still counts.
    fn marked(&self, table: &HashMap<String, HashSet<String>>, struct_key: &str, key: &str) -> bool {
        match table.get(struct_key) {
            Some(keys) => keys.contains(key),
            None if self.by_struct.contains_key(struct_key) => false,
            None => table.values().any(|keys| keys.contains(key)),
        }
    }
}

/// `group` and every group it inherits from in `game`, nearest first.
///
/// Read off the schemas' `parent_tag` chain, once per group per process: a
/// conversion asks this for every reference it carries.
fn group_lineage(definitions_root: &Path, game: &str, groups: &GameTagIndex, group: u32) -> Vec<u32> {
    static LINEAGES: std::sync::LazyLock<std::sync::Mutex<HashMap<PathBuf, Vec<u32>>>> =
        std::sync::LazyLock::new(Default::default);
    let Some(name) = groups.by_tag.get(&group) else {
        return vec![group];
    };
    let path = definitions_root.join(game).join(format!("{name}.json"));
    let lock = || LINEAGES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(lineage) = lock().get(&path) {
        return lineage.clone();
    }
    let mut lineage = vec![group];
    lineage.extend(
        ancestor_schemas(&path)
            .iter()
            .filter_map(|value| value.get("tag").and_then(Value::as_str))
            .filter_map(parse_group_tag),
    );
    lock().insert(path, lineage.clone());
    lineage
}

/// Every ancestor group's schema JSON for `path`, nearest parent first.
///
/// `parent_tag` names a four-CC that `_meta.json`'s `tag_index` maps to the
/// sibling file name. Anything unresolvable is treated as "no parent", matching
/// the engine's `merge_parent_schemas`.
fn ancestor_schemas(path: &Path) -> Vec<Value> {
    crate::schema::ancestor_definitions(path)
        .into_iter()
        .map(|(_, value)| value)
        .collect()
}

impl ConversionMappingCatalog {
    /// What `group` is called in `target_game`, if a reviewed rule renames it.
    ///
    /// Reversible like every other rule: a rule written `contrail` ->
    /// `contrail_system` also answers `contrail_system` -> `contrail` when the
    /// direction is reversed.
    ///
    /// Except where several rules fold into one target: every Reach `shader*`
    /// group becomes Halo 4's `material`, so a `material` going back could be
    /// any of them, and picking the first rule's would send every material to
    /// `shader` whatever its family. An ambiguous reversal answers nothing.
    fn group_alias(&self, group: &str, source_game: &str, target_game: &str) -> Option<&str> {
        let forward = self.group_aliases.iter().find(|rule| {
            game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && normalized_names_equal(&rule.source, group)
        });
        if let Some(rule) = forward {
            return Some(rule.target.as_str());
        }
        let mut reversed = self.group_aliases.iter().filter(|rule| {
            game_scope_matches(&rule.source_games, target_game)
                && game_scope_matches(&rule.target_games, source_game)
                && normalized_names_equal(&rule.target, group)
        });
        let rule = reversed.next()?;
        if reversed.any(|other| !normalized_names_equal(&other.source, &rule.source)) {
            return None;
        }
        Some(rule.source.as_str())
    }
}

/// The group tag `group_name` lands on in `target_groups`, by canonical name and
/// then by reviewed alias.
///
/// The one place group identity is decided. Three call sites used to do this
/// lookup independently — the conversion root, reference-fidelity validation, and
/// the per-field reference remap — which is how a renamed class could be resolved
/// in one and dropped in another.
fn resolve_target_group(
    group_name: &str,
    target_groups: &GameTagIndex,
    catalog: &ConversionMappingCatalog,
    source_game: &str,
    target_game: &str,
) -> Option<(u32, String)> {
    // A reviewed alias outranks a same-name group, because the case that needs an
    // alias most is the one where the target *has* the name and never uses it.
    // Halo 4 and H2A still declare `shader` — and ship zero `.shader` tags, against
    // 7,140 and 1,917 `.material` — so resolving `shader` to `shader` produced a
    // class the game does not load, and the alias saying "use `material` here" was
    // dead code behind the direct lookup.
    //
    // Safe for the renames already in the catalog: measured across every profile,
    // no game declares both halves of a pair (`contrail` exists only in H1/H2,
    // `contrail_system` only in H3 onward, and likewise for `decal`/`decal_system`,
    // `light_volume`/`light_volume_system`, `model_animations`/
    // `model_animation_graph`). `shader`/`material` is the sole overlap, which is
    // exactly what this ordering exists to resolve.
    if let Some(aliased) = catalog.group_alias(group_name, source_game, target_game)
        && let Some(tag) = target_groups
            .by_name
            .get(&aliased.to_ascii_lowercase())
            .copied()
    {
        let name = target_groups
            .by_tag
            .get(&tag)
            .cloned()
            .unwrap_or_else(|| aliased.to_owned());
        return Some((tag, name));
    }
    let tag = target_groups
        .by_name
        .get(&group_name.to_ascii_lowercase())
        .copied()?;
    let name = target_groups.by_tag.get(&tag).cloned();
    Some((tag, name.unwrap_or_else(|| group_name.to_owned())))
}

/// A game's group table, loaded once per game and kept for the rest of a walk.
fn game_groups<'a>(
    game: &str,
    definitions_root: &Path,
    cache: &'a mut HashMap<String, GameTagIndex>,
) -> Result<&'a GameTagIndex, String> {
    if !cache.contains_key(game) {
        let groups = GameTagIndex::load(definitions_root, game)?;
        cache.insert(game.to_owned(), groups);
    }
    Ok(&cache[game])
}

/// The group a `group_name` tag ends up as in `target_game`, following the same
/// reviewed renames and the same routing a conversion would.
///
/// Public because naming a converted file is not the converter's job, but has to
/// agree with it exactly. Deciding by canonical name alone gets it wrong in two
/// opposite ways, and both are live: a renamed class the target does not declare
/// looks unconvertible — `contrail_system` into Halo 4 — while one it *does*
/// still declare gets a name that contradicts its contents, because Halo 4 keeps
/// a vestigial `shader` group it ships no tags of and every Reach shader converts
/// to `material`.
///
/// Routes are followed because a rename can take two hops. Halo 4 has no
/// `contrail` at all, so a Halo 2 one reaches it only through Halo 3, arriving as
/// `contrail` -> `contrail_system` -> `tracer_system`.
///
/// This is a prediction, and the honest limit is worth stating: the converter
/// tries the direct pair first and routes only if that is refused, so a group
/// that resolves directly is answered directly even where a route would have
/// renamed it further. A caller holding a finished draft should prefer its
/// `target_extension`, which is what actually happened rather than what was
/// expected to.
pub fn converted_group(
    group_name: &str,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
) -> Result<Option<(u32, String)>, String> {
    let catalog = ConversionMappingCatalog::load()?;
    let mut cache = HashMap::new();
    let mut routes = conversion_routes(source_game, target_game);
    if routes.is_empty() && source_game == target_game {
        // A profile-to-itself pair has no route, because normally it has no work
        // to do. A big-endian source is the exception (see
        // `analyze_conversion_inner`), and the class it lands in is still a real
        // question: an alias rule can rename a group inside one profile. Ask it
        // the way every other hop is asked, over a one-hop identity route.
        routes.push(vec![source_game.to_owned(), target_game.to_owned()]);
    }
    for route in routes {
        let mut name = group_name.to_owned();
        let mut landed = None;
        for hop in route.windows(2) {
            let groups = game_groups(&hop[1], definitions_root, &mut cache)?;
            let Some((group_tag, hop_name)) =
                resolve_target_group(&name, groups, catalog, &hop[0], &hop[1])
            else {
                // This route has no answer for the class, so it is not the route
                // the tag would take either. Try the next.
                landed = None;
                break;
            };
            name.clone_from(&hop_name);
            landed = Some((group_tag, hop_name));
        }
        if let Some(found) = landed {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

fn parse_schema_guid(value: &str) -> Option<[u8; 16]> {
    crate::io::parse_guid_hex(value)
}

#[derive(Clone)]
struct TargetFieldInfo {
    ordinal: usize,
    name: String,
    key: String,
    field_type: TagFieldType,
}

/// The two structs a field match is decided between.
struct StructPair<'a> {
    source_guid: [u8; 16],
    target_guid: [u8; 16],
    source_name: &'a str,
    target_name: &'a str,
    /// Whether the two are provably one struct: equal GUIDs that are not the
    /// all-zero GUID every classic struct carries.
    same_guid: bool,
}

/// Whether `source_field` (cleaned to `key`) and `candidate` are the same
/// field: their names agree, directly or through a schema alias or a catalog
/// rule, their shapes can carry the value, and an unnamed field pairs only
/// within one struct. The single predicate for every place fields are paired,
/// so a structural move cannot match by looser rules than the main walk.
fn fields_pair(
    context: &ConversionContext<'_>,
    pair: &StructPair<'_>,
    source_field: TagField<'_>,
    key: &str,
    candidate: &TargetFieldInfo,
) -> bool {
    (field_names_match(source_field.name(), &candidate.name)
        || context
            .target_field_aliases
            .matches(pair.target_guid, pair.target_name, &candidate.key, key)
        || context
            .source_field_aliases
            .matches(pair.source_guid, pair.source_name, key, &candidate.key)
        || context.mapping_catalog.field_names_match(&FieldMappingRequest {
            group: context.group_name,
            source_game: context.source_game,
            target_game: context.target_game,
            source_guid: pair.source_guid,
            target_guid: pair.target_guid,
            source_name: key,
            target_name: &candidate.key,
        }))
        && (compatible_field_shapes(source_field.field_type(), candidate.field_type)
            || compatible_semantic_field(
                context.group_name,
                key,
                source_field.field_type(),
                candidate.field_type,
            )
            || compatible_function_curve_field(
                key,
                &candidate.key,
                source_field.field_type(),
                candidate.field_type,
            ))
        && (!key.is_empty() || pair.same_guid)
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
pub fn analyze_conversion_routed(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
) -> Result<TagConversionDraft, String> {
    analyze_conversion_routed_with_policy(
        source,
        source_game,
        target_game,
        definitions_root,
        templates,
        LossPolicy::default(),
    )
}

/// [`analyze_conversion_routed`] under an explicit loss policy.
///
/// The policy applies to every hop. A route exists to get a tag somewhere the
/// direct pair could not take it, and accepting a loss on the last hop while
/// refusing one on the first would mean the answer depended on which engine the
/// field happened to go missing in.
pub fn analyze_conversion_routed_with_policy(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    policy: LossPolicy,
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
        match run_conversion_route(source, route, definitions_root, templates, policy) {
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

/// Run one route end to end, or fail saying which hop broke.
fn run_conversion_route(
    source: &TagFile,
    route: &[String],
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    policy: LossPolicy,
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
        let mut draft = analyze_conversion_with_policy(
            input,
            from,
            to,
            definitions_root,
            templates.templates_for(to),
            policy,
        )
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
    analyze_conversion_with_templates(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates.as_ref(),
    )
}

/// [`analyze_conversion_with_templates`] under an explicit loss policy.
///
/// The plain form fails closed, which is right for anything unattended. This one
/// exists for a caller that has shown the user what would be lost and been told
/// to go ahead.
pub fn analyze_conversion_with_policy(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    policy: LossPolicy,
) -> Result<TagConversionDraft, String> {
    analyze_conversion_inner(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        policy,
    )
}

pub fn analyze_conversion_with_templates(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
) -> Result<TagConversionDraft, String> {
    analyze_conversion_inner(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        LossPolicy::default(),
    )
}

fn analyze_conversion_inner(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    policy: LossPolicy,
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
    let prefer_definitions = std::env::var_os("BLAM_BUILD_FROM_DEFINITIONS").is_some();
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
        // refusal above exists to prevent, whatever the variable asks for.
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

    validate_reference_fidelity(
        ReferenceSide { tag: source, game: source_game, groups: &source_groups },
        ReferenceSide { tag: &target, game: target_game, groups: &target_groups },
        source_group_name,
        mapping_catalog,
        &mut context.report,
    )?;
    strip_cross_engine_scripts(&mut target, &mut context);
    restore_render_method_option_slots(&mut target, &template_option_counts, &mut context);
    apply_default_material(&mut target, &mut context);
    // After the default, because the material it names is what decides which
    // inputs there are to seed.
    seed_material_parameters(&mut target, source, &mut context);
    report_materials_without_a_shader(&target, &mut context);
    // Before the safety check, and only ever after the walk: it reads what the
    // target ended up with, and its whole job is to take a resource back off the
    // lost list.
    forgive_hydrated_geometry(&target, &mut context);
    settle_uncompiled_geometry(big_endian_source, &mut target, &mut context);
    // Before the passes below, which write fresh little-endian data: a curve
    // swap after them would offer their bytes (a bitmap's pixels, an animation
    // graph's streams) to the curve validator too.
    swap_function_curves(big_endian_source, &mut target, &mut context);
    carry_animation_resources(byte_order_upgrade, source, &mut target, &mut context);
    carry_structure_resources(byte_order_upgrade, source, &mut target, &mut context);
    convert_x360_bitmap_pixels(source, &mut target, &mut context);
    forgive_externally_stored_payload(byte_order_upgrade, &mut target, &mut context);
    swap_geometry_user_data(big_endian_source, &mut target, &mut context);
    // Last of the passes that write the tag, because the list is rebuilt from
    // the references the tag holds at that moment: the default material and
    // the seeded material parameters above both add references, and a list
    // built before them leaves those out of the tag that gets written.
    let dependency_schema = definitions_root
        .join(target_game)
        .join("tag_dependency_list.json");
    if dependency_schema.is_file() {
        target
            .rebuild_dependency_list(&dependency_schema)
            .map_err(|error| format!("Could not rebuild target dependencies: {error}"))?;
    } else {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "dependency list".to_owned(),
            message: format!(
                "Target dependency schema is missing: {}",
                dependency_schema.display()
            ),
        });
    }
    let fail_closed_losses = validate_critical_runtime_safety(&context, policy)?;
    if !fail_closed_losses.is_empty() {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: fail_closed_losses.join(", "),
            message: format!(
                "Imported with {} audited field(s) lost, because that was asked for. {} has no counterpart for them.",
                fail_closed_losses.len(),
                context.target_game
            ),
        });
    }
    context.report.fail_closed_losses = fail_closed_losses;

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

/// How many `options` a kit-authored template's render methods started with,
/// keyed by the struct's field path.
///
/// Captured before conversion because conversion is what loses them: the block
/// is resized to match the source, and a source with fewer options than the
/// destination's rmdf declares leaves the target short.
fn render_method_option_counts(tag: &TagFile) -> HashMap<String, usize> {
    fn walk(value: TagStruct<'_>, prefix: &str, out: &mut HashMap<String, usize>) {
        if is_render_method_struct(value)
            && let Some(options) = value
                .fields()
                .find(|field| clean_field_key(field.name()) == "options")
                .and_then(|field| field.as_block())
            {
                out.insert(prefix.to_owned(), options.len());
            }
        for field in value.fields() {
            if let Some(nested) = field.as_struct() {
                let path = if prefix.is_empty() {
                    field.name().to_owned()
                } else {
                    format!("{prefix}/{}", field.name())
                };
                walk(nested, &path, out);
            }
        }
    }
    let mut out = HashMap::new();
    walk(tag.root(), "", &mut out);
    out
}

/// The value a render-method option slot carries when nothing selected it.
///
/// Halo's universal "no index" sentinel, and what most shipped tags use: across
/// 400 Halo 4 particles the tenth slot holds `-1` in 240, an explicit option in
/// the other 160. A slot the source never had an opinion about is unset, not set
/// to the first option.
const UNSET_RENDER_METHOD_OPTION: i16 = -1;

/// Give a converted render method back the option slots its rmdf requires.
///
/// A render method's `options` block is one element per category of the
/// `render_method_definition` it points at, in order — the count is fixed by the
/// rmdf, not by the tag. Conversion resizes the block to match the source, which
/// is wrong whenever the source is shorter than the destination needs.
///
/// Reach tolerates a short block and Halo 4 does not: 30 of 400 shipped Reach
/// particles carry 9 options where their rmdf declares 10, while **all 900**
/// shipped Halo 4 particles carry exactly 10. So a faithful conversion of one of
/// those 30 produces a Halo 4 particle its mod tools will not open — reported as
/// `smoke_fiery_large.particle`.
///
/// The template is the reference for the count rather than the rmdf tag itself:
/// it is a real destination-game tag of the same group, so its block is already
/// the length that game's tools expect, and reading it costs nothing where
/// resolving and parsing an rmdf would need the target kit threaded in. The
/// count is matched by field path only: the converted struct's `definition`
/// is not compared with the template's, so a tag pointing at a different
/// render method is still padded to the template's count.
fn restore_render_method_option_slots(
    target: &mut TagFile,
    template_counts: &HashMap<String, usize>,
    context: &mut ConversionContext<'_>,
) {
    if template_counts.is_empty() {
        return;
    }
    // Each padded block: its path, the count it had, the count it has now,
    // and how many of the added slots would not take the unset value (and so
    // select the first option instead).
    let mut padded: Vec<(String, usize, usize, usize)> = Vec::new();
    fn walk(
        mut value: TagStructMut<'_>,
        prefix: &str,
        counts: &HashMap<String, usize>,
        padded: &mut Vec<(String, usize, usize, usize)>,
    ) {
        if is_render_method_struct(value.as_ref())
            && let Some(&wanted) = counts.get(prefix) {
                let ordinal = value
                    .as_ref()
                    .fields()
                    .position(|field| clean_field_key(field.name()) == "options");
                if let Some(ordinal) = ordinal
                    && let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(mut options) = field.as_block_mut() {
                            let had = options.len();
                            let mut not_unset = 0;
                            while options.len() < wanted {
                                let index = options.add_element();
                                let unset = options.element_mut(index).is_some_and(|mut element| {
                                    element.field_at_mut(0).is_some_and(|mut slot| {
                                        slot.set(TagFieldData::ShortInteger(UNSET_RENDER_METHOD_OPTION))
                                            .is_ok()
                                    })
                                });
                                if !unset {
                                    not_unset += 1;
                                }
                            }
                            if options.len() != had {
                                padded.push((prefix.to_owned(), had, options.len(), not_unset));
                            }
                        }
            }
        let field_count = value.as_ref().fields().count();
        for ordinal in 0..field_count {
            let name = match value.as_ref().fields().nth(ordinal) {
                Some(field) if field.as_struct().is_some() => field.name().to_owned(),
                _ => continue,
            };
            let path = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if let Some(mut field) = value.field_at_mut(ordinal)
                && let Some(nested) = field.as_struct_mut() {
                    walk(nested, &path, counts, padded);
                }
        }
    }
    walk(target.root_mut(), "", template_counts, &mut padded);
    for (path, had, now, not_unset) in padded {
        if not_unset > 0 {
            context.report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: format!("{path}/options"),
                message: format!(
                    "{not_unset} added render-method option slot(s) would not take the unset \
                     value {UNSET_RENDER_METHOD_OPTION}, so they select the first option instead"
                ),
            });
        }
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: format!("{path}/options"),
            message: format!(
                "{} declares fewer render-method options than {} requires ({had} against \
                 {now}); the missing slots were added unset. The option block has one entry \
                 per category of the render method definition, so a short one is a tag the \
                 destination's tools cannot open.",
                context.source_game, context.target_game
            ),
        });
    }
}

/// The material a converted fx tag starts with, by target game and *source*
/// group.
///
/// Halo 4 puts a `material` where the older engines put a render method, so a tag
/// converted forward has nothing to fill it with and arrives holding a null
/// `mats` reference. For a particle that is survivable — 7 of 900 shipped Halo 4
/// particles are the same, all with a working render method — but a tracer has no
/// render method at all, and **none** of the 316 shipped tracer entries has a null
/// material. There the tag has simply nothing to draw with.
///
/// Each default is the plain member of its family: `particle_base` leads Halo 4's
/// own particles at 344 of 900, and `tracer_base` is the unadorned tracer (124
/// entries, behind `tracer_palettized` at 146 only because palettized is a look
/// rather than a baseline). A starting point, not a guess at the original — which
/// material a Reach effect *should* become is an art decision the tag does not
/// carry, and the report says so. Both verified present in both kits.
///
/// A decal and a light volume need one for a harder reason than a particle: a
/// converted Reach `decal_system` **crashed Halo 4** the moment the decal was
/// triggered, with `#0 is not a valid material_postprocess_block index in
/// [#0, #0)`. Nothing indexes that block in the schema — it is the renderer,
/// building a material's postprocess from the material shader and finding no
/// material shader to build one from. Shipped Halo 4 content ships that block
/// empty too, in all 466 decal slots and all 400 particle slots sampled, so an
/// empty postprocess is normal and a *null shader* is what is not.
///
/// `decals\base` is the plain member again rather than the most common:
/// `decals\normal` leads at 221 of 504 against `base`'s 119, but a normal-mapped
/// decal wants a normal map a Reach decal has no way to supply, and `base` is the
/// one whose name says baseline. `light_volume_smooth` needs no such judgement —
/// it is 232 of 236.
const DEFAULT_MATERIALS: &[(&str, &str, &str)] = &[
    ("halo4_mcc", "particle", r"shaders\material_shaders\fx\particle_base"),
    ("halo2amp_mcc", "particle", r"shaders\material_shaders\fx\particle_base"),
    ("halo4_mcc", "contrail_system", r"shaders\material_shaders\fx\tracer_base"),
    ("halo2amp_mcc", "contrail_system", r"shaders\material_shaders\fx\tracer_base"),
    ("halo4_mcc", "decal_system", r"shaders\material_shaders\decals\base"),
    ("halo2amp_mcc", "decal_system", r"shaders\material_shaders\decals\base"),
    (
        "halo4_mcc",
        "light_volume_system",
        r"shaders\material_shaders\fx\light_volume_smooth",
    ),
    (
        "halo2amp_mcc",
        "light_volume_system",
        r"shaders\material_shaders\fx\light_volume_smooth",
    ),
];

/// Whether a struct is a material: the shader reference, its parameters, and the
/// physics material names together.
///
/// Shape rather than name, for the same reason the render method is: `material
/// shader` alone is not distinctive enough to blanket-match on, and the group is
/// not the right key when the same struct appears in several.
fn is_material_struct(value: TagStruct<'_>) -> bool {
    let has = |name: &str| {
        value
            .fields()
            .any(|field| clean_field_key(field.name()) == name)
    };
    has("material shader") && has("material parameters") && has("physics material name")
}

/// Give a converted fx tag a material to draw with.
///
/// Only where the conversion left the reference empty: a source that supplied one
/// keeps it, and a target game or group with no entry in the table is untouched.
///
/// Descends into block elements as well as nested structs, because that is where
/// the material usually is — a particle keeps one at the root, but a tracer keeps
/// one per entry in the `tracers` block, and only handling the root would have
/// fixed the case that was already survivable while leaving the one that is not.
/// Whether the source game's own version of the group being converted keeps
/// materials, so its empty material blocks and null material shaders are the
/// author's choice rather than something an older engine could not express.
fn source_has_materials(context: &ConversionContext<'_>) -> bool {
    DEFAULT_MATERIALS.iter().any(|(game, group, _)| {
        *game == context.source_game && context.group_name.eq_ignore_ascii_case(group)
    })
}

fn apply_default_material(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    let Some((_, _, default_path)) = DEFAULT_MATERIALS.iter().find(|(game, group, _)| {
        *game == context.target_game && context.group_name.eq_ignore_ascii_case(group)
    }) else {
        return;
    };
    // A source game with materials of its own for this group (Halo 2
    // Anniversary into Halo 4, or a byte-order upgrade) left an empty one
    // empty on purpose: null is a shipped configuration there, not a gap the
    // conversion has to fill.
    if source_has_materials(context) {
        return;
    }
    let default_path = (*default_path).to_owned();
    let group = parse_group_tag("mats").unwrap_or(u32::from_be_bytes(*b"mats"));

    fn walk(
        mut value: TagStructMut<'_>,
        default_path: &str,
        group: u32,
        applied: &mut usize,
    ) {
        if is_material_struct(value.as_ref()) {
            let shader_ordinal = value
                .as_ref()
                .fields()
                .position(|field| clean_field_key(field.name()) == "material shader");
            if let Some(ordinal) = shader_ordinal
                && let Some(mut shader) = value.field_at_mut(ordinal) {
                    let empty = match shader.as_ref().value() {
                        Some(TagFieldData::TagReference(reference)) => reference
                            .group_tag_and_name
                            .as_ref()
                            .is_none_or(|(_, path)| path.is_empty()),
                        _ => false,
                    };
                    if empty
                        && shader
                            .set(TagFieldData::TagReference(TagReferenceData {
                                group_tag_and_name: Some((group, default_path.to_owned())),
                            }))
                            .is_ok()
                    {
                        *applied += 1;
                    }
                }
        }
        let field_count = value.as_ref().fields().count();
        for ordinal in 0..field_count {
            let kind = match value.as_ref().fields().nth(ordinal) {
                Some(field) => field.field_type(),
                None => continue,
            };
            match kind {
                TagFieldType::Struct => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(nested) = field.as_struct_mut() {
                            walk(nested, default_path, group, applied);
                        }
                }
                TagFieldType::Block => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(mut block) = field.as_block_mut() {
                            for index in 0..block.len() {
                                if let Some(element) = block.element_mut(index) {
                                    walk(element, default_path, group, applied);
                                }
                            }
                        }
                }
                _ => {}
            }
        }
    }

    let mut applied = 0usize;
    walk(target.root_mut(), &default_path, group, &mut applied);
    if applied == 0 {
        return;
    }
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: context.group_name.to_owned(),
        message: format!(
            "{} has no material for {} to carry across, so {applied} started on \
             `{default_path}` — the plain member of {}'s family for this group. Point them \
             somewhere else if the original wanted a palettized, scrolling or plasma look.",
            context.source_game, context.group_name, context.target_game
        ),
    });
}

/// Report any material the conversion leaves with nothing to draw with.
///
/// A null `material shader` is not a cosmetic gap: Halo 4's renderer builds a
/// material's postprocess from its material shader, so a material without one
/// crashes the moment the effect plays — `#0 is not a valid
/// material_postprocess_block index in [#0, #0)` on a converted Reach
/// `decal_system`. [`DEFAULT_MATERIALS`] exists to stop that happening, and this
/// exists so the next group nobody has put in that table says so in the report
/// rather than in the game.
///
/// A finding, not a refusal. Halo 4 does ship a handful of particles with a null
/// material and a working render method behind it, so this is survivable for some
/// groups and fatal for others, and the difference is not something the tag
/// carries.
fn report_materials_without_a_shader(target: &TagFile, context: &mut ConversionContext<'_>) {
    fn walk(value: TagStruct<'_>, prefix: &str, empty: &mut Vec<String>) {
        if is_material_struct(value) {
            let shader = value
                .fields()
                .find(|field| clean_field_key(field.name()) == "material shader")
                .and_then(|field| match field.value() {
                    Some(TagFieldData::TagReference(reference)) => reference
                        .group_tag_and_name
                        .map(|(_, path)| path),
                    _ => None,
                })
                .unwrap_or_default();
            if shader.is_empty() {
                // At the root the tag *is* the material (a Reach shader
                // reparented onto a Halo 4 `.material`); there is no field
                // path to name.
                empty.push(if prefix.is_empty() {
                    "(root)".to_owned()
                } else {
                    prefix.to_owned()
                });
            }
        }
        for field in value.fields() {
            let key = clean_field_key(field.name());
            let name = if key.is_empty() {
                field.type_name().to_owned()
            } else {
                key
            };
            let path = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if let Some(child) = field.as_struct() {
                walk(child, &path, empty);
            }
            if let Some(block) = field.as_block() {
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        walk(element, &format!("{path}[{index}]"), empty);
                    }
                }
            }
        }
    }

    let mut empty = Vec::new();
    walk(target.root(), "", &mut empty);
    if empty.is_empty() {
        return;
    }
    let shown = empty.len().min(6);
    // Through `record_unsupported`, so the report's count agrees with its
    // issue list.
    let message = format!(
        "{} material(s) arrived with no material shader, because {} has nothing to fill one \
         from and this group has no reviewed default. {} builds a material's postprocess from \
         its material shader, so an effect like this can crash when it plays rather than \
         merely look wrong — point them at a material shader before using the tag.",
        empty.len(),
        context.source_game,
        context.target_game
    );
    record_unsupported(context, empty[..shown].join(", "), message);
}

/// Build an empty target tag from the game's own definitions.
///
/// This is where a conversion starts. Reading the source and filling a tag built
/// from the target's schema is both what a user expects an importer to do and
/// what makes the result clean: nothing arrives in the tag except what came from
/// the source or what the schema says the field defaults to. Starting from a tag
/// the kit happened to ship means inheriting whichever revision and whichever
/// leftover values that tag had, and it means a user with an empty editing kit
/// gets nothing at all — which is the case that made this the default.
///
/// `None` rather than an error when the definitions cannot produce a usable tag,
/// because the caller has a second option. Three cases, and each is decided by
/// asking rather than by consulting a list:
///
/// - **A classic container**, which has no writer at all. The caller checks that.
/// - **A schema that will not build.** Reach's `contrail_system` *panics* in
///   `layout.rs` with an out-of-range layout index, so the panic is caught rather
///   than predicted and a schema that starts or stops building needs no list
///   maintained anywhere.
/// - **A schema with a `tmpl` hole of non-zero width.** This is the one that
///   cannot be worked around, and it is why the kit-template path is kept rather
///   than deleted. A `tmpl` custom field stands in for another group's inlined
///   render method: the definitions know how many bytes it occupies and nothing
///   about what is in it, so the `options`, `parameters` and `postprocess` blocks
///   inside it have no field list and no field index, and a tag built from the
///   schema cannot hold them. Converting an H3 particle into Reach from a
///   schema-built tag loses 18 authored `options` entries and is refused — which
///   is the guard working, since a Reach particle with no render-method
///   definition is what crashed the mod tools in the first place.
///
/// A zero-width hole is not a reason to fall back: the template it names resolves
/// to nothing, so there is nothing the schema is failing to describe.
///
/// **As of the template fold in `schema.rs`, no hole has width any more** —
/// `fold_template_bases` puts the inherited render method's fields in the struct
/// that carries them, so `options`, `parameters` and `postprocess` have a field
/// list and a schema-built particle can hold them. This check is left standing
/// rather than deleted: it costs a scan of an already-built layout, and it is
/// how a template that stops folding — a new group, a renamed ancestor, a
/// `_meta.json` that loses an entry — announces itself instead of quietly
/// converting into padding again.
fn build_target_from_definitions(schema_path: &Path, allow_template_hole: bool) -> Option<TagFile> {
    std::panic::catch_unwind(|| {
        let layout = crate::layout::TagLayout::from_json(schema_path).ok()?;
        if !allow_template_hole && layout.tmpl_holes.iter().any(|hole| hole.size > 0) {
            return None;
        }
        let mut target = TagFile::new(schema_path).ok()?;
        crate::api::default_new_element_fields(target.root_mut());
        Some(target)
    })
    .ok()
    .flatten()
}

/// A parameter, as the name it answers to plus every value it carries.
type ParameterFields = (String, Vec<(String, TagFieldData)>);

/// What a material shader calls one of its inputs, and what kind it is.
///
/// Only the identity, not the values: a `TagFieldData` cannot be cloned, and the
/// values a seeded parameter should carry come from the source anyway.
#[derive(Clone)]
struct DeclaredParameter {
    name: String,
    /// The `parameter type` option's name, resolved against the target
    /// field's own option list when it is written.
    parameter_type: Option<String>,
}

/// What each material in [`DEFAULT_MATERIALS`] declares its inputs to be.
///
/// So that seeding works with **no editing kit at all**. Reading the kit's own
/// `.material_shader` is more accurate and still preferred when one is there — it
/// covers materials outside this table, and it carries each parameter's declared
/// type — but a user whose target kit is empty was getting a material with no
/// inputs, which is the case this exists for.
///
/// Measured from both kits that declare the field, which agree parameter for
/// parameter on all four. Names only: the type is inferred from whichever value
/// the source actually carried, since `material_shader_parameter_type_enum` is
/// `bitmap, real, int, bool, color` and the value says which it is.
const DEFAULT_MATERIAL_PARAMETERS: &[(&str, &[&str])] = &[
    (
        r"shaders\material_shaders\fx\particle_base",
        &[
            "newschoolframeindex",
            "constantscreensize",
            "lightingperparticle",
            "lighting_per_particle_strength",
            "lighting_bright_intensity_decrease",
            "lighting_dim_alpha_increase",
            "lighting_bright_alpha_decrease",
            "lightingsmooth",
            "lightingcontrastscale",
            "lightingcontrastoffset",
            "lightingstrength",
            "spherewarpstrength",
            "depthfadeasvcoord",
            "basemap",
            "depthfaderange",
            "depthfadeinvert",
        ],
    ),
    (r"shaders\material_shaders\fx\tracer_base", &["basemap"]),
    (r"shaders\material_shaders\decals\base", &["color_map"]),
    (
        r"shaders\material_shaders\fx\light_volume_smooth",
        &["centeroffset", "falloff", "depthfaderange", "depthfadeinvert"],
    ),
];

/// The `material_shader_parameter_type_enum` option name for a parameter, when
/// no kit says what it should be.
///
/// The source's own `parameter type` decides when it has one: a render-method
/// parameter's enum (`bitmap, color, real, int, bool, argb color`) names the
/// same kinds as the material's (`bitmap, real, int, bool, color`), so the name
/// carries, and `argb color` is a colour. Only without one is the kind inferred
/// from the values: a parameter carrying a bitmap reference is a bitmap, then
/// whichever value field it has. Every element of a block has the same fields,
/// so that last step can only tell a colour block from one without colour,
/// which is why the source's own answer comes first.
fn inferred_parameter_type(fields: &[(String, TagFieldData)]) -> Option<String> {
    let declared = fields.iter().find_map(|(key, data)| match (key.as_str(), data) {
        (
            "parameter type",
            TagFieldData::CharEnum { name: Some(name), .. }
            | TagFieldData::ShortEnum { name: Some(name), .. }
            | TagFieldData::LongEnum { name: Some(name), .. },
        ) => Some(name.as_str()),
        _ => None,
    });
    if let Some(name) = declared {
        return Some(if name.eq_ignore_ascii_case("argb color") { "color" } else { name }.to_owned());
    }
    for (key, data) in fields {
        match (key.as_str(), data) {
            ("bitmap", TagFieldData::TagReference(reference))
                if reference
                    .group_tag_and_name
                    .as_ref()
                    .is_some_and(|(_, path)| !path.is_empty()) =>
            {
                return Some("bitmap".to_owned());
            }
            _ => {}
        }
    }
    for (key, _) in fields {
        match key.as_str() {
            "color" => return Some("color".to_owned()),
            "real" => return Some("real".to_owned()),
            "int/bool" => return Some("int".to_owned()),
            _ => {}
        }
    }
    None
}

/// Point the enum field `key` at the option named `option`, found in the
/// field's own option list, never by a remembered index. Leaves the field as
/// it is when it has no such option.
fn set_named_enum_option(element: &mut TagStructMut<'_>, key: &str, option: &str) {
    let Some(ordinal) = element
        .as_ref()
        .fields()
        .position(|field| clean_field_key(field.name()) == key)
    else {
        return;
    };
    let Some(mut field) = element.field_at_mut(ordinal) else {
        return;
    };
    let view = field.as_ref();
    let Some(TagOptions::Enum { names, .. }) = view.options() else {
        return;
    };
    let Some((index, _)) = enum_option_index(&names, option, |_| false) else {
        return;
    };
    let name = Some(names[index].to_owned());
    let data = match view.field_type() {
        TagFieldType::CharEnum => i8::try_from(index).ok().map(|value| TagFieldData::CharEnum { value, name }),
        TagFieldType::ShortEnum => i16::try_from(index).ok().map(|value| TagFieldData::ShortEnum { value, name }),
        TagFieldType::LongEnum => i32::try_from(index).ok().map(|value| TagFieldData::LongEnum { value, name }),
        _ => None,
    };
    if let Some(data) = data {
        let _ = field.set(data);
    }
}

/// Reviewed parameter renames, where squashing the punctuation is not enough.
///
/// By *source* group, as `(group, render method name, material name)`. Mined from
/// Halo 4's own ports rather than guessed: taking every pair of parameters in a
/// shipped tag that name the same bitmap and disagree on their name, decals give
/// `base_map` -> `color_map` consistently across all three material families it
/// uses (44 on `normal`, 38 on `base`, 24 on `palette_alpha`), plus `bump_map` ->
/// `normal_map` and `palette` -> `palette_map`. Halo 4's `impact.decal_system` is
/// literally the ported Reach decal of the same name, and that is the rename it
/// carries.
///
/// Deliberately decals only. The same mining over particles returns contradictory
/// pairs — `alpha_map` -> `basemap` 534 times *and* `base_map` -> `alpha_map` 99
/// times — because a particle that uses one bitmap for both slots makes every
/// combination look like a rename. Squashing already handles the particle cases
/// that are real, so nothing is added on the strength of evidence that cannot
/// tell a rename from a coincidence.
const MATERIAL_PARAMETER_ALIASES: &[(&str, &str, &str)] = &[
    ("decal_system", "base_map", "color_map"),
    ("decal_system", "bump_map", "normal_map"),
    ("decal_system", "palette", "palette_map"),
];

/// A parameter name with the punctuation taken out.
///
/// The two blocks name the same input differently — `base_map` against
/// `basemap`, `depth_fade_range` against `depthfaderange`, `alpha_map` against
/// `alphamap`. Measured across the 1,986 H4EK particles that fill both blocks,
/// squashing is what lines them up; nothing subtler was needed.
fn squashed_parameter_name(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Every element of `block_name`, as its parameter name plus its field values.
fn parameter_elements(value: TagStruct<'_>, block_name: &str) -> Vec<ParameterFields> {
    let Some(block) = value
        .fields()
        .find(|field| clean_field_key(field.name()) == block_name)
        .and_then(|field| field.as_block())
    else {
        return Vec::new();
    };
    (0..block.len())
        .filter_map(|index| block.element(index))
        .filter_map(|element| {
            let mut fields = Vec::new();
            let mut name = None;
            for field in element.fields() {
                let Some(data) = field.value() else { continue };
                let key = clean_field_key(field.name());
                if key == "parameter name"
                    && let TagFieldData::StringId(value) | TagFieldData::OldStringId(value) = &data
                {
                    name = Some(value.string.clone());
                }
                fields.push((key, data));
            }
            name.map(|name| (name, fields))
        })
        .collect()
}

/// What the kit's own `.material_shader` says its inputs are called.
///
/// Read from the target kit rather than derived, because the answer is per
/// material shader: `particle_base` declares 16 parameters and `tracer_base`
/// exactly one. Cached, since a folder run converts hundreds of particles that
/// all name the same handful of shaders.
fn material_shader_parameters(
    templates: Option<&NativeTemplateIndex>,
    tag_path: &str,
    target_game: &str,
    definitions_root: &Path,
) -> Vec<DeclaredParameter> {
    // The reviewed table, for when there is no kit to ask. Not a fallback of last
    // resort so much as the answer for the materials this converter chose itself.
    let from_table = || -> Vec<DeclaredParameter> {
        DEFAULT_MATERIAL_PARAMETERS
            .iter()
            .find(|(material, _)| material.eq_ignore_ascii_case(tag_path))
            .map(|(_, names)| {
                names
                    .iter()
                    .map(|name| DeclaredParameter {
                        name: (*name).to_owned(),
                        parameter_type: None,
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let Some(templates) = templates else {
        return from_table();
    };
    if let Some(cached) = templates.material_parameters.borrow().get(tag_path) {
        return cached.clone();
    }
    let group = parse_group_tag("mats").unwrap_or(u32::from_be_bytes(*b"mats"));
    let wanted = crate::paths::resolve_tag_path(&templates.tags_root, tag_path, "material_shader");
    let found: Vec<DeclaredParameter> = templates
        .by_group
        .get(&group)
        .into_iter()
        .flatten()
        .find(|path| path.as_os_str().eq_ignore_ascii_case(wanted.as_os_str()))
        .and_then(|path| {
            read_tag_for_conversion(path, Some(target_game), Some(definitions_root), group).ok()
        })
        .map(|tag| {
            parameter_elements(tag.root(), "material parameters")
                .into_iter()
                .map(|(name, fields)| DeclaredParameter {
                    name,
                    parameter_type: fields.into_iter().find_map(|(key, data)| match data {
                        TagFieldData::CharEnum { name, .. }
                        | TagFieldData::ShortEnum { name, .. }
                        | TagFieldData::LongEnum { name, .. }
                            if key == "parameter type" =>
                        {
                            name
                        }
                        _ => None,
                    }),
                })
                .collect()
        })
        .unwrap_or_else(from_table);
    templates
        .material_parameters
        .borrow_mut()
        .insert(tag_path.to_owned(), found.clone());
    found
}

/// Give a converted fx tag's material the inputs its own render method carries.
///
/// Halo 4 keeps two parameter blocks side by side: the legacy render method's,
/// under `actual shader?`, and the material's, under `actual material?`. Both are
/// populated in shipped content — 3,429 of H4EK's 3,916 particles fill the
/// material block — and only the material one feeds the material shader the tag
/// actually draws with. A conversion carries the render method faithfully and, up
/// to now, left the material block empty, so a ported particle named a material
/// shader and gave it nothing: the texture sat in the deprecated half and the
/// visible half fell back to the shader's own defaults.
///
/// Only parameters the material shader *declares* are seeded, and the element is
/// built from that declaration so its type and sampler settings are the shader's
/// own — with just the values overlaid from the render method. For a Reach
/// particle on `particle_base` that is `base_map` -> `basemap`, the particle's
/// texture, and `depth_fade_range` -> `depthfaderange`.
///
/// Seeding, not translating, and the report says so. Halo 4's artists re-authored
/// these when they ported content: of the shipped pairs that share a squashed
/// name and carry a bitmap, 2,491 agree and 796 deliberately do not. An automatic
/// port cannot know which it is looking at, and the source's own texture is a far
/// better starting point than none.
fn seed_material_parameters(
    target: &mut TagFile,
    source: &TagFile,
    context: &mut ConversionContext<'_>,
) {
    // Seeding fills a material an older engine had no way to describe. A source
    // that has materials itself left an empty block empty on purpose.
    if source_has_materials(context) {
        return;
    }
    // A kit is welcome but not required: without one the reviewed table answers
    // for the materials this converter assigns itself, which is the whole of what
    // a from-scratch conversion needs.
    let templates = context.native_templates;

    // Keyed by block path as the *target* spells it — `/decals[0]`,
    // `/tracers[1]`, or the empty string for a particle's root. Struct names are
    // left out deliberately: the two engines disagree about them and about how
    // many struct layers there are, while a block and its index mean the same
    // thing on both sides once a reviewed rename (a Reach `contrails` block is
    // Halo 4's `tracers`) is applied to the source's block names.
    let mut by_path: HashMap<String, Vec<ParameterFields>> = HashMap::new();
    let catalog = context.mapping_catalog;
    let (group, source_game, target_game) = (context.group_name, context.source_game, context.target_game);
    let target_block_name = |name: &str| {
        catalog
            .renamed_field(group, source_game, target_game, name)
            .map_or_else(|| name.to_owned(), clean_field_key)
    };
    collect_render_parameters(source.root(), "", &target_block_name, &mut by_path);

    /// What every material in the walk is seeded against.
    #[derive(Clone, Copy)]
    struct Seeding<'a> {
        templates: Option<&'a NativeTemplateIndex>,
        target_game: &'a str,
        definitions_root: &'a Path,
        group: &'a str,
    }

    fn walk(
        mut value: TagStructMut<'_>,
        path: &str,
        by_path: &mut HashMap<String, Vec<ParameterFields>>,
        seeding: Seeding<'_>,
        seeded: &mut Vec<String>,
    ) {
        let Seeding { templates, target_game, definitions_root, group } = seeding;
        // Found by shape rather than by field name, because the slot is at the
        // root of a particle and inside a block element of a tracer, and named
        // for its own group either way.
        let material_ordinal = value
            .as_ref()
            .fields()
            .position(|field| field.as_struct().is_some_and(is_material_struct));
        if let Some(material_ordinal) = material_ordinal {
            let carried: Vec<ParameterFields> = by_path.remove(path).unwrap_or_default();
            let existing = value
                .as_ref()
                .fields()
                .nth(material_ordinal)
                .and_then(|field| field.as_struct())
                .map(|material| parameter_elements(material, "material parameters"))
                .unwrap_or_default();
            let shader_path = value
                .as_ref()
                .fields()
                .nth(material_ordinal)
                .and_then(|field| field.as_struct())
                .and_then(|material| {
                    material
                        .fields()
                        .find(|field| clean_field_key(field.name()) == "material shader")
                })
                .and_then(|field| match field.value() {
                    Some(TagFieldData::TagReference(reference)) => {
                        reference.group_tag_and_name.map(|(_, path)| path)
                    }
                    _ => None,
                })
                .unwrap_or_default();

            // A material the author already parameterised is left exactly as it
            // is: this fills a blank, it does not second-guess a filled one.
            if !carried.is_empty() && existing.is_empty() && !shader_path.is_empty() {
                let declared =
                    material_shader_parameters(templates, &shader_path, target_game, definitions_root);
                let mut carried = carried;
                let wanted: Vec<(DeclaredParameter, Vec<(String, TagFieldData)>)> = declared
                    .into_iter()
                    .filter_map(|declaration| {
                        let squashed = squashed_parameter_name(&declaration.name);
                        let position = carried.iter().position(|(name, _)| {
                            squashed_parameter_name(name) == squashed
                                || MATERIAL_PARAMETER_ALIASES.iter().any(|(scope, from, to)| {
                                    scope.eq_ignore_ascii_case(group)
                                        && squashed_parameter_name(from)
                                            == squashed_parameter_name(name)
                                        && squashed_parameter_name(to) == squashed
                                })
                        })?;
                        // Taken, not borrowed: the values move into the new
                        // element, and no parameter should be seeded twice.
                        let (_, fields) = carried.remove(position);
                        Some((declaration, fields))
                    })
                    .collect();
                if !wanted.is_empty()
                    && let Some(mut field) = value.field_at_mut(material_ordinal)
                    && let Some(mut material) = field.as_struct_mut()
                {
                    let block_ordinal = material
                        .as_ref()
                        .fields()
                        .position(|field| clean_field_key(field.name()) == "material parameters");
                    if let Some(block_ordinal) = block_ordinal
                        && let Some(mut block_field) = material.field_at_mut(block_ordinal)
                        && let Some(mut block) = block_field.as_block_mut()
                    {
                        for (declaration, fields) in wanted {
                            let index = block.add_element();
                            let Some(mut element) = block.element_mut(index) else {
                                continue;
                            };
                            let mut source_name = String::new();
                            // Worked out before the values are moved out, so the
                            // type can be inferred from what the source carried
                            // when no kit told us what it should be.
                            let inferred = inferred_parameter_type(&fields);
                            for (key, data) in fields {
                                if key == "parameter name" {
                                    if let TagFieldData::StringId(value)
                                    | TagFieldData::OldStringId(value) = &data
                                    {
                                        source_name.clone_from(&value.string);
                                    }
                                    // The material shader's own spelling wins.
                                    continue;
                                }
                                if key == "parameter type" {
                                    continue;
                                }
                                set_named_field(&mut element, &key, data);
                            }
                            // Identity from the declaration, so the element
                            // names an input the shader actually has and types
                            // it the way the shader does.
                            set_named_field(
                                &mut element,
                                "parameter name",
                                TagFieldData::StringId(StringIdData {
                                    string: declaration.name.clone(),
                                }),
                            );
                            if let Some(option) = declaration.parameter_type.as_deref().or(inferred.as_deref()) {
                                set_named_enum_option(&mut element, "parameter type", option);
                            }
                            seeded.push(format!("{} <- {source_name}", declaration.name));
                        }
                    }
                }
            }
        }

        let field_count = value.as_ref().fields().count();
        for ordinal in 0..field_count {
            let (kind, name) = match value.as_ref().fields().nth(ordinal) {
                Some(field) => (field.field_type(), clean_field_key(field.name())),
                None => continue,
            };
            match kind {
                TagFieldType::Struct => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(nested) = field.as_struct_mut()
                    {
                        // A struct does not move the path; only a block does.
                        walk(nested, path, by_path, seeding, seeded);
                    }
                }
                TagFieldType::Block => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(mut block) = field.as_block_mut()
                    {
                        for index in 0..block.len() {
                            if let Some(element) = block.element_mut(index) {
                                let child = format!("{path}/{name}[{index}]");
                                walk(element, &child, by_path, seeding, seeded);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut seeded = Vec::new();
    let seeding = Seeding {
        templates,
        target_game: context.target_game,
        definitions_root: context.definitions_root,
        group: context.group_name,
    };
    walk(target.root_mut(), "", &mut by_path, seeding, &mut seeded);
    if seeded.is_empty() {
        return;
    }
    seeded.sort();
    seeded.dedup();
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: context.group_name.to_owned(),
        message: format!(
            "Seeded the material with {} input(s) from the render method it came with ({}). \
             Only inputs the material shader declares were filled, from the values the source \
             already had — Halo 4's own ports often re-authored these, so check them against \
             the look you want.",
            seeded.len(),
            seeded.join(", ")
        ),
    });
}

/// Every render-method `parameters` block in a tag, keyed by block path.
///
/// Read from the *source*, because the target need not have anywhere to keep a
/// render method at all. Halo 4's declared `decal_system` revision holds only the
/// material in a decal entry — no `actual shader?` beside it — so a Reach decal's
/// `base_map` has no slot to land in, and looking for it next to the material in
/// the converted tag finds nothing. The source always has it.
///
/// `block_name` turns a source block's cleaned name into the target's, so the
/// keys match the paths the target walk builds.
fn collect_render_parameters(
    value: TagStruct<'_>,
    path: &str,
    block_name: &dyn Fn(&str) -> String,
    out: &mut HashMap<String, Vec<ParameterFields>>,
) {
    for field in value.fields() {
        if let Some(child) = field.as_struct() {
            let parameters = parameter_elements(child, "parameters");
            if !parameters.is_empty() {
                out.entry(path.to_owned()).or_insert(parameters);
            }
            collect_render_parameters(child, path, block_name, out);
        }
    }
    for field in value.fields() {
        if field.field_type() != TagFieldType::Block {
            continue;
        }
        let Some(block) = field.as_block() else {
            continue;
        };
        let name = block_name(&clean_field_key(field.name()));
        for index in 0..block.len() {
            if let Some(element) = block.element(index) {
                collect_render_parameters(element, &format!("{path}/{name}[{index}]"), block_name, out);
            }
        }
    }
}

/// Set the field called `key`, if the element has one that will take the value.
///
/// A mismatch is not an error worth reporting: the two parameter blocks share
/// most of their fields but not all, and a field the material's element does not
/// have is one the material shader has no use for.
fn set_named_field(element: &mut TagStructMut<'_>, key: &str, data: TagFieldData) {
    let Some(ordinal) = element
        .as_ref()
        .fields()
        .position(|field| clean_field_key(field.name()) == key)
    else {
        return;
    };
    if let Some(mut field) = element.field_at_mut(ordinal) {
        let _ = field.set(data);
    }
}

/// A scenario's compiled HaloScript, which never survives an engine change.
///
/// The string table, the syntax datums that index into it, and the script and
/// global declarations that index those. All or nothing: they are one artefact
/// spread across five fields.
const COMPILED_SCRIPT_FIELDS: &[&str] = &[
    "script string data",
    "script syntax data",
    "hs syntax datums",
    "scripts",
    "globals",
];

/// Empty a converted scenario's compiled scripts, and say why.
///
/// A compiled script node stores an *index* into its own game's function table,
/// and those tables are renumbered at every engine boundary. Measured against
/// Baboon's own per-game script documentation: Halo 2 declares 887 functions and
/// Halo 3 1,377; the two agree position-for-position for the first 20 entries and
/// then diverge, and of the 628 names both games have, **608 sit at a different
/// index**. Even the closest pair, Halo 3 and ODST, moves 1,113 of 1,293.
///
/// So carrying the bytecode across is not a lossy copy, it is a wrong one: the
/// scenario would load and then call whatever function now occupies each slot.
/// That is worse than arriving with no scripts, because it looks like it worked.
///
/// The `.hsc` **source** is a different matter and is deliberately left alone —
/// it is text, it carries fine, and 47 of the 68 scenarios Halo 2's kit ships
/// bring it along. Recompiling from it in the destination game's tools is the
/// route that produces correct bytecode, and the warning says so.
fn strip_cross_engine_scripts(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    if !context.group_name.eq_ignore_ascii_case("scenario")
        || context.source_game == context.target_game
    {
        return;
    }
    let mut emptied = Vec::new();
    {
        let mut root = target.root_mut();
        let ordinals: Vec<(usize, String)> = root
            .as_ref()
            .fields()
            .enumerate()
            .filter(|(_, field)| {
                let key = clean_field_key(field.name());
                COMPILED_SCRIPT_FIELDS.iter().any(|name| key == *name)
            })
            .map(|(ordinal, field)| (ordinal, field.name().to_owned()))
            .collect();
        for (ordinal, name) in ordinals {
            let Some(mut field) = root.field_at_mut(ordinal) else {
                continue;
            };
            if let Some(mut block) = field.as_block_mut() {
                if !block.is_empty() {
                    block.clear();
                    emptied.push(name);
                }
                continue;
            }
            let filled = matches!(field.as_ref().value(), Some(TagFieldData::Data(bytes)) if !bytes.is_empty());
            if filled && field.set(TagFieldData::Data(Vec::new())).is_ok() {
                emptied.push(name);
            }
        }
    }
    // The payload check must stop treating the string table as lost data: it was
    // not dropped for want of a home, it was removed on purpose.
    context
        .payloads_left_behind
        .retain(|path| !COMPILED_SCRIPT_FIELDS.iter().any(|name| path == name));
    // Nor is a script blob the field copy could not carry (a different syntax
    // struct on each side) unsupported: it is cleared on purpose, and the
    // warning below covers it.
    let mut withdrawn = Vec::new();
    context.report.issues.retain(|issue| {
        let script = matches!(issue.kind, ConversionIssueKind::Unsupported)
            && COMPILED_SCRIPT_FIELDS.contains(&clean_field_key(&issue.path).as_str());
        if script {
            withdrawn.push(issue.path.clone());
        }
        !script
    });
    context.report.unsupported_source = context.report.unsupported_source.saturating_sub(withdrawn.len());
    for path in withdrawn {
        if !emptied.contains(&path) {
            emptied.push(path);
        }
    }
    if emptied.is_empty() {
        return;
    }
    let sources = target
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "source files")
        .and_then(|field| field.as_block())
        .map(|block| block.len())
        .unwrap_or(0);
    let advice = if sources > 0 {
        format!(
            "The {sources} .hsc source file(s) came across with the tag \u{2014} recompile them \
             with {}'s tools to get working scripts.",
            context.target_game
        )
    } else {
        "This scenario carried no .hsc source, so the scripts have to be reauthored.".to_owned()
    };
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: emptied.join(", "),
        message: format!(
            "Compiled scripts were cleared rather than carried. A script node indexes its own \
             game's function table, and {} renumbers {}'s \u{2014} the two tables diverge within \
             the first two dozen entries, so carried bytecode would call the wrong functions. {advice}",
            context.target_game, context.source_game
        ),
    });
}


/// Groups whose payload is compiled GPU code rather than data.
///
/// Named rather than detected, because the thing that makes them different
/// is not visible in the schema: the field is a `data` blob either way, and
/// both sides call it a shader. What differs is the instruction set inside.
fn is_compiled_shader_group(group_name: &str) -> bool {
    matches!(
        group_name,
        "pixel_shader"
            | "vertex_shader"
            | "global_pixel_shader"
            | "global_vertex_shader"
            // The same compiled-shader struct, `xenon compiled shader`
            // included, under three more names.
            | "compute_shader"
            | "global_cache_file_pixel_shaders"
            | "material_shader_bank"
            // Not code itself, but the thing that names it: a
            // template points at the pixel and vertex shaders and
            // declares which entry points they were built with. The
            // kit ships its own set, paired with its own DX9
            // shaders, and the build's declares different entry
            // points -- 1 where the kit has 0 -- so importing one
            // pairs the kit's shaders with the build's idea of them.
            | "render_method_template"
    )
}

/// Refuse, or record, a conversion that loses audited data.
///
/// Returns the lost field paths when `policy` lets them through, so the caller
/// can put them on the report; an empty list means nothing was at stake.
fn validate_critical_runtime_safety(
    context: &ConversionContext<'_>,
    policy: LossPolicy,
) -> Result<Vec<String>, String> {
    // Not "does the source have resources?" but "did any resource fail to
    // cross?". The old question refused every animation graph, because an
    // animation graph's payload *is* a pageable resource — it is why a loose
    // HREK jmad runs to a hundred megabytes and more.
    if !context.resources_left_behind.is_empty() {
        // A pass that gave up will usually have said why on its way past. That
        // reason is the whole answer and it was being dropped here, leaving a
        // refusal that names the resource and not one thing a reader could do
        // about it.
        // The reasons recorded at the resources' own paths, when there are
        // any: every unsupported issue in a large tag is mostly unrelated
        // field messages, which do not explain the resource.
        let unsupported = || {
            context.report.issues.iter().filter(|issue| issue.kind == ConversionIssueKind::Unsupported)
        };
        let mut reasons: Vec<&str> = unsupported()
            .filter(|issue| context.resources_left_behind.contains(&issue.path))
            .map(|issue| issue.message.as_str())
            .collect();
        if reasons.is_empty() {
            reasons = unsupported().map(|issue| issue.message.as_str()).collect();
        }
        // Every repeat, not only neighbours: two passes can give the same
        // reason with other issues between them. First occurrence keeps its
        // place.
        let mut seen = HashSet::new();
        reasons.retain(|reason| seen.insert(*reason));
        const SHOWN_REASONS: usize = 3;
        let because = match reasons.len() {
            0 => String::new(),
            count if count > SHOWN_REASONS => format!(
                " — {}; and {} more",
                reasons[..SHOWN_REASONS].join("; "),
                count - SHOWN_REASONS
            ),
            _ => format!(" — {}", reasons.join("; ")),
        };
        return Err(format!(
            "{} carries {} pageable resource(s) that could not be translated from {} to {} ({}); \
             the tag was not written{because}",
            context.group_name,
            context.resources_left_behind.len(),
            context.source_game,
            context.target_game,
            context
                .resources_left_behind
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    // Same question as the resource check, for inline `data` blobs. A reviewed
    // `accepted_field_drops` rule can still say a particular blob is fine to
    // lose; anything else refuses, because the alternative is a tag that opens
    // to nothing or takes the kit down with it.
    let unreviewed_payloads: Vec<&String> = context
        .payloads_left_behind
        .iter()
        .filter(|path| {
            context
                .mapping_catalog
                .accepted_drop_reason(
                    context.group_name,
                    context.source_game,
                    context.target_game,
                    path,
                )
                .is_none()
                && context
                    .mapping_catalog
                    .accepted_payload_drop_reason(
                        context.group_name,
                        context.source_game,
                        context.target_game,
                        path,
                    )
                    .is_none()
        })
        .collect();
    if !unreviewed_payloads.is_empty() {
        return Err(format!(
            "{} carries {} data blob(s) that {} stores differently from {} ({}); the bytes are \
             the substance of the tag, so it was not written rather than written empty",
            context.group_name,
            unreviewed_payloads.len(),
            context.source_game,
            context.target_game,
            unreviewed_payloads
                .iter()
                .take(3)
                .map(|path| path.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    const FAIL_CLOSED_GROUPS: &[&str] = &[
        "model_animation_graph",
        "damage_effect",
        "effect",
        "lens_flare",
        "light",
        "particle",
    ];
    let critical_issues = context
        .report
        .issues
        .iter()
        .filter(|issue| issue.kind == ConversionIssueKind::Unsupported)
        .filter(|issue| {
            context
                .mapping_catalog
                .accepted_drop_reason(
                    context.group_name,
                    context.source_game,
                    context.target_game,
                    &issue.path,
                )
                .is_none()
        })
        .filter(|issue| {
            !(context
                .group_name
                .eq_ignore_ascii_case("model_animation_graph")
                && ["desired compression", "current compression"]
                    .iter()
                    .any(|field| clean_field_key(&issue.path).ends_with(field)))
        })
        .collect::<Vec<_>>();
    let animation_graph = context
        .group_name
        .eq_ignore_ascii_case("model_animation_graph");
    let audited_h3_to_reach = ["halo3_mcc", "halo3odst_mcc"].contains(&context.source_game)
        && context.target_game == "haloreach_mcc";
    if (animation_graph
        || (audited_h3_to_reach
            && FAIL_CLOSED_GROUPS
                .iter()
                .any(|group| context.group_name.eq_ignore_ascii_case(group))))
        && !critical_issues.is_empty()
    {
        let lost: Vec<String> = critical_issues
            .iter()
            .map(|issue| issue.path.clone())
            .collect();
        let examples = lost.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
        if policy == LossPolicy::FailClosed {
            return Err(format!(
                "{} conversion would lose {} meaningful runtime or authored field(s) ({examples}); the tag was not written",
                context.group_name,
                lost.len()
            ));
        }
        // Allowed through, but never quietly. The caller asked for this tag
        // knowing the cost, and the report is where that cost stays on record —
        // both as prose for a reader and as a list for whatever writes it.
        return Ok(lost);
    }
    Ok(Vec::new())
}


fn struct_at_path<'a>(mut structure: TagStruct<'a>, path: &str) -> Option<TagStruct<'a>> {
    for component in path.split('/').filter(|component| !component.is_empty()) {
        structure = structure
            .fields()
            .find(|field| clean_field_key(field.name()) == clean_field_key(component))?
            .as_struct()?;
    }
    Some(structure)
}

/// Convert `source` into the struct at `path` inside `target`.
///
/// `source_prefix` is where `source` sits in the *source* tag, and it becomes the
/// path every issue inside is reported at. That matters because the
/// reference-fidelity check explains a dropped reference by looking for an issue at
/// (or above) the field's absolute source path: with a reparent whose source is
/// nested — `shader`'s `render_method` is the first — reporting `definition`
/// instead of `render_method/definition` left every dropped reference looking
/// "unexplained", i.e. like a field-matching bug, and turned a reviewed loss into a
/// fatal error.
fn convert_to_struct_path(
    source: TagStruct<'_>,
    mut target: TagStructMut<'_>,
    path: &str,
    source_prefix: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    let mut components = path.split('/').filter(|component| !component.is_empty());
    let Some(component) = components.next() else {
        convert_struct(source, target, source_prefix, true, context);
        return true;
    };
    let remainder = components.collect::<Vec<_>>().join("/");
    let ordinal = target
        .as_ref()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == clean_field_key(component))
        .map(|(ordinal, _)| ordinal);
    let Some(ordinal) = ordinal else {
        return false;
    };
    let Some(mut field) = target.field_at_mut(ordinal) else {
        return false;
    };
    let Some(nested) = field.as_struct_mut() else {
        return false;
    };
    convert_to_struct_path(source, nested, &remainder, source_prefix, context)
}

/// How many of a group's shipped tags to consider before concluding the kit has
/// no usable template for it.
///
/// A bound is needed because *proving there is none* is the expensive case, and
/// it is a real case: Halo Reach ships 10,675 bitmaps and not one carries a
/// source revision, so the search rejects every last one. Opening a file costs
/// far more than reading its header — 10,675 opens is ~15 seconds here even at
/// 64 bytes each — so the count, not the bytes, is what has to be capped.
///
/// 256 is chosen against measurement rather than taste. In every Halo Reach
/// group that has an acceptable tag at all, the first one sits at index 1 or 2,
/// and between 15% and 90% of the group qualifies. The cap is two orders of
/// magnitude past where the answer has ever been found.
///
/// The cost of being wrong is bounded and visible: the conversion falls back to
/// a generated layout and the report says so, which is exactly what a group with
/// no acceptable tag already gets.
const NATIVE_TEMPLATE_SCAN_LIMIT: usize = 256;

/// Whether a candidate's header marks it as a kit-authored tag worth starting
/// from: an acceptable native layout template for `target_game`.
///
/// The rule everywhere else is "not one of our own conversion drafts", and a
/// draft is recognized by `version == -1` where an editing-kit tag carries a
/// real one. That rule *inverts* for Campaign Evolved, whose shipped generation
/// is exactly `1 / 2 / 0xffffffff` — all 12,289 of its tag blobs read it. Left
/// unqualified the check rejects the entire game, and silently: the converter
/// would simply fall back to a generated layout every time with nothing saying
/// why.
///
/// Takes the header rather than the tag so the test can be applied to a
/// candidate that has not been parsed — which is the whole point, since a group
/// may ship thousands of candidates and the answer is 64 bytes in. See
/// [`TagFileHeader::peek`].
fn accepts_native_header(header: &TagFileHeader, target_game: &str) -> bool {
    if target_game == CAMPAIGN_EVOLVED_GAME {
        let (build_version, build_number, version) = CAMPAIGN_EVOLVED_GENERATION;
        return header.build_version == build_version
            && header.build_number == build_number
            && header.version == version;
    }
    // Nothing to test for an MCC target. The header carries a generation and a
    // `version` that is a per-file *source revision*, and a source revision says
    // nothing about whether a tag is a good template — most shipped content has
    // none. What actually decides a candidate is its group, its byte order,
    // whether it parses and resets, and whether its root size matches the
    // schema; all four are checked by the search itself.
    //
    // This used to reject `version == u32::MAX`, which is the value
    // `apply_editing_kit_mcc_header` stamps on everything and the value a tag
    // with no recorded revision carries. Whole groups carry it and nothing
    // else: of Halo Reach's 9,286 shipped bitmaps and 10,624 shipped sounds not
    // one has a revision, so not one could ever be a template, and every
    // converted bitmap, sound, shader and render-method template was built from
    // a schema instead of from the kit's own tag.
    let _ = header;
    true
}

/// The root size `target_schema` declares, or `None` if it will not build.
///
/// This is what makes a template *fit* rather than merely exist. A kit ships one
/// group at many layout revisions — every tag embeds the `blay` it was authored
/// against — and H4EK's effects come in three: 96 bytes (480 tags), 104 (2,740)
/// and 108 (4). Taking whichever sorts first means taking one by accident.
///
/// Matching the definition is the principled tie-break rather than "the most
/// common one", because the definition is the schema the conversion maps fields
/// *with*. A template narrower than the definition has nowhere to put fields the
/// converter knows how to fill: measured on one Reach effect into Halo 4, the
/// 96-byte revision carried 1,758 values and the 104-byte one 2,084.
///
/// Read out of the JSON rather than taken from a built `TagFile`, because
/// *building* is the thing some groups cannot survive: Reach's
/// `contrail_system` panics in `layout.rs`, which is the whole reason a native
/// template is preferred there in the first place. The declared number is the
/// same either way — it already accounts for `tmpl` expansion, so Reach's
/// particle reads 496 from both.
fn declared_root_size(target_schema: &Path) -> Option<usize> {
    let bytes = fs::read(target_schema).ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    let block = value.get("block")?.as_str()?;
    let root = value.get("blocks")?.get(block)?.get("struct")?.as_str()?;
    let size = value.get("structs")?.get(root)?.get("size")?.as_u64()?;
    usize::try_from(size).ok()
}

/// Every struct a schema declares, by name and packed size.
///
/// The root size alone does not tell the revisions apart. A kit can ship the
/// same group at two revisions that agree about the root and differ several
/// blocks down -- HREK's animation graphs do, 259 of them without
/// `override blend out time` on an animation and 136 with -- and a conversion
/// against the shorter one drops whatever the source had in the missing field
/// while reporting a perfectly matched root.
fn declared_struct_sizes(target_schema: &Path) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let Ok(bytes) = fs::read(target_schema) else { return out };
    let Ok(value) = serde_json::from_slice::<Value>(&bytes) else { return out };
    let Some(structs) = value.get("structs").and_then(Value::as_object) else { return out };
    for (name, definition) in structs {
        if let Some(size) = definition.get("size").and_then(Value::as_u64) {
            out.insert(name.clone(), size as usize);
        }
    }
    out
}

/// Every struct a template's own layout declares, by name and packed size.
///
/// Walked from the root declaration rather than from data, so a block with no
/// elements still contributes the shape of the elements it would hold.
fn template_struct_sizes(tag: &TagFile) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let mut pending = vec![tag.definitions().root_struct()];
    while let Some(structure) = pending.pop() {
        if out.insert(structure.name().to_owned(), structure.size()).is_some() {
            // Seen it: the declaration tree is a graph and a struct can name
            // itself, directly or round a loop.
            continue;
        }
        for field in structure.fields() {
            if let Some(nested) = field.as_struct() {
                pending.push(nested);
            } else if let Some(block) = field.as_block() {
                pending.push(block.struct_definition());
            } else if let Some(array) = field.as_array() {
                pending.push(array.struct_definition());
            } else if let Some(resource) = field.as_resource() {
                pending.push(resource.struct_definition());
            }
        }
    }
    out
}

/// How many structs a template disagrees with the schema about.
///
/// Only names the two share count. A template declaring structs the schema
/// does not is the normal case and the reason a kit tag is preferred over a
/// generated layout in the first place.
fn template_disagreements(
    template: &HashMap<String, usize>,
    schema: &HashMap<String, usize>,
) -> usize {
    template
        .iter()
        .filter(|(name, size)| schema.get(*name).is_some_and(|declared| declared != *size))
        .count()
}

fn find_native_target_template(
    templates: &NativeTemplateIndex,
    target_group_tag: u32,
    target_game: &str,
    engine_managed: Option<&SchemaFieldAliases>,
    definitions_root: &Path,
    target_schema: &Path,
) -> Result<Option<(TagFile, PathBuf)>, String> {
    // A classic target needs a kit-authored tag to start from — `TagFile::new`
    // only builds MCC containers — but a classic tag cannot be read by
    // `TagFile::read` (no embedded layout) nor cached as bytes and re-read
    // (`read_from_bytes` would not parse it either). So it takes its own pass:
    // read through the JSON layout, and skip the byte cache.
    if CLASSIC_CONVERSION_GAMES.contains(&target_game) {
        let Some(paths) = templates.by_group.get(&target_group_tag) else {
            return Ok(None);
        };
        for path in paths.iter().take(NATIVE_TEMPLATE_SCAN_LIMIT) {
            let Ok(mut tag) = read_tag_for_conversion(
                path,
                Some(target_game),
                Some(definitions_root),
                target_group_tag,
            ) else {
                continue;
            };
            if tag.group().tag == target_group_tag
                && tag.classic_engine().is_some()
                && reset_tag_to_defaults(&mut tag, engine_managed).is_ok()
            {
                return Ok(Some((tag, path.to_path_buf())));
            }
        }
        return Ok(None);
    }
    {
        let cached = templates.cached.borrow();
        if let Some(value) = cached.get(&target_group_tag) {
            return match value {
                Some((bytes, path)) => TagFile::read_from_bytes(bytes)
                    .map(|tag| Some((tag, path.clone())))
                    .map_err(|error| format!("Could not restore cached native template: {error}")),
                None => Ok(None),
            };
        }
    }
    let Some(paths) = templates.by_group.get(&target_group_tag) else {
        templates.cached.borrow_mut().insert(target_group_tag, None);
        return Ok(None);
    };
    // Which revision to hold out for. `by_group` is sorted by path, so without
    // this the choice is whichever tag sorts first — on one H4EK that is
    // everything under `2011\`, and a kit missing that folder (or holding a tag
    // sorting before it, including one a previous import wrote) silently
    // converts against a different layout. Same editor, same tag, different
    // machine, different output: that is the bug this exists to remove.
    let wanted_root_size = declared_root_size(target_schema);
    // And which revision of everything below it. The root size settles the
    // outermost shape; a kit that ships two revisions of the same group can
    // agree there and differ several blocks down, so the nested structs decide
    // between the survivors.
    let wanted_struct_sizes = declared_struct_sizes(target_schema);
    // The best of the wrong ones, kept in case the kit ships no matching
    // revision at all. A template of the wrong revision still beats none: the
    // fallback from here is a layout built from the schema, which no kit ever
    // authored. Ranked by how far its root is from the declared size, then by
    // how many structs below disagree, so the choice does not depend on which
    // tag sorts first.
    let mut fallback: Option<((usize, usize), TagFile, PathBuf)> = None;
    // The best of the right ones. A candidate that agrees about the root but
    // not about everything under it is worth keeping while the scan looks for
    // one that agrees about both.
    let mut best: Option<(usize, TagFile, PathBuf)> = None;
    for path in paths.iter().take(NATIVE_TEMPLATE_SCAN_LIMIT) {
        // Sift on the 64-byte header first. Every candidate has to be *ruled
        // out* somehow, and for a group the kit ships in bulk the ruled-out ones
        // are nearly all of them: Halo Reach ships 10,675 bitmaps, 6.4 GB, and
        // not one carries a source revision — so a scan that parsed each to read
        // its header spent half a minute proving there was nothing to find. The
        // full checks below still run on whatever survives; this only decides
        // what is worth opening.
        let Ok((header, endian)) = TagFileHeader::peek(path) else {
            continue;
        };
        if endian != Endian::Le
            || header.group_tag != target_group_tag
            || !accepts_native_header(&header, target_game)
        {
            continue;
        }
        let Ok(mut tag) = TagFile::read(path) else {
            continue;
        };
        // Prefer a game-authored tag so its embedded layout carries the
        // expansions a dumped JSON schema need not describe.
        if tag.group().tag == target_group_tag
            && tag.classic_engine().is_none()
            && tag.endian == Endian::Le
            && accepts_native_header(&tag.header, target_game)
            && reset_tag_to_defaults(&mut tag, engine_managed).is_ok()
        {
            // Read after the reset, because that is the shape the conversion
            // will actually fill.
            let root_size = tag.root().definition().size();
            let disagreements =
                template_disagreements(&template_struct_sizes(&tag), &wanted_struct_sizes);
            if let Some(wanted) = wanted_root_size.filter(|&wanted| wanted != root_size) {
                let rank = (wanted.abs_diff(root_size), disagreements);
                if fallback.as_ref().is_none_or(|(kept, _, _)| rank < *kept) {
                    fallback = Some((rank, tag, path.to_path_buf()));
                }
                continue;
            }
            if disagreements == 0 {
                return cache_native_template(templates, target_group_tag, tag, path.clone());
            }
            if best.as_ref().is_none_or(|(worst, _, _)| disagreements < *worst) {
                best = Some((disagreements, tag, path.to_path_buf()));
            }
            continue;
        }
    }
    if let Some((_, tag, path)) = best {
        return cache_native_template(templates, target_group_tag, tag, path);
    }
    if let Some((_, tag, path)) = fallback {
        return cache_native_template(templates, target_group_tag, tag, path);
    }
    templates.cached.borrow_mut().insert(target_group_tag, None);
    Ok(None)
}

/// Remember a chosen template as bytes, so the next tag of the group reuses it.
fn cache_native_template(
    templates: &NativeTemplateIndex,
    target_group_tag: u32,
    tag: TagFile,
    path: PathBuf,
) -> Result<Option<(TagFile, PathBuf)>, String> {
    let bytes = tag
        .write_to_bytes()
        .map_err(|error| format!("Could not cache native template {}: {error}", path.display()))?;
    templates
        .cached
        .borrow_mut()
        .insert(target_group_tag, Some((bytes, path.clone())));
    Ok(Some((tag, path)))
}

fn create_companion_tag(
    key: &str,
    file_suffix: &str,
    group_name: &str,
    context: &ConversionContext<'_>,
) -> Result<CompanionTagDraft, String> {
    let group_tag = context
        .target_groups
        .by_name
        .get(&group_name.to_ascii_lowercase())
        .copied()
        .ok_or_else(|| format!("{} has no {group_name} tag group", context.target_game))?;
    let schema = context
        .definitions_root
        .join(context.target_game)
        .join(format!("{group_name}.json"));
    // The companion group's own table of engine-managed and editor-owned
    // fields: the main group's would keep the wrong fields of the template
    // and zero the companion's own `version!`-style ones.
    let companion_aliases = match context.native_templates {
        Some(_) => Some(SchemaFieldAliases::load_cached(&schema)?),
        None => None,
    };
    let native_target = context
        .native_templates
        .map(|templates| {
            find_native_target_template(
                templates,
                group_tag,
                context.target_game,
                companion_aliases.as_deref(),
                context.definitions_root,
                &schema,
            )
        })
        .transpose()?
        .flatten();
    let (mut tag, native_layout_template) = if let Some((template, template_path)) = native_target {
        (template, Some(template_path))
    } else {
        let mut tag = TagFile::new(&schema).map_err(|error| {
            format!(
                "Could not create companion {group_name} tag from {}: {error}",
                schema.display()
            )
        })?;
        crate::api::default_new_element_fields(tag.root_mut());
        (tag, None)
    };
    apply_editing_kit_mcc_header(&mut tag, context.target_game)?;
    let extension = group_name.to_owned();
    Ok(CompanionTagDraft {
        key: key.to_owned(),
        file_suffix: file_suffix.to_owned(),
        group_name: group_name.to_owned(),
        extension,
        tag,
        native_layout_template,
    })
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ReferenceValue {
    pub field_path: String,
    pub group_tag: u32,
    pub tag_path: String,
}

pub fn collect_reference_values(
    structure: TagStruct<'_>,
    parent_path: &str,
    values: &mut Vec<ReferenceValue>,
) {
    for field in structure.fields() {
        // Only a reference or a container can hold one. Checking first skips
        // building a key and a path for every other field — and decoding it,
        // which copies a data field's whole payload.
        if !matches!(
            field.field_type(),
            TagFieldType::TagReference | TagFieldType::Struct | TagFieldType::Block | TagFieldType::Array
        ) {
            continue;
        }
        let key = clean_field_key(field.name());
        let field_path = join_path(
            parent_path,
            if key.is_empty() {
                field.type_name()
            } else {
                &key
            },
        );
        if let Some(TagFieldData::TagReference(reference)) = field.value()
            && let Some((group_tag, path)) = reference.group_tag_and_name
            && !path.is_empty()
            && !path.eq_ignore_ascii_case("none")
        {
            values.push(ReferenceValue {
                field_path,
                group_tag,
                tag_path: path,
            });
            continue;
        }
        if let Some(nested) = field.as_struct() {
            collect_reference_values(nested, &field_path, values);
        } else if let Some(block) = field.as_block() {
            for (index, element) in block.iter().enumerate() {
                collect_reference_values(element, &format!("{field_path}[{index}]"), values);
            }
        } else if let Some(array) = field.as_array() {
            for (index, element) in array.iter().enumerate() {
                collect_reference_values(element, &format!("{field_path}[{index}]"), values);
            }
        }
    }
}

/// One side of a conversion as the reference check reads it: the tag, its game, and
/// that game's tag groups.
#[derive(Clone, Copy)]
struct ReferenceSide<'a> {
    tag: &'a TagFile,
    game: &'a str,
    groups: &'a GameTagIndex,
}

fn validate_reference_fidelity(
    source: ReferenceSide<'_>,
    target: ReferenceSide<'_>,
    group_name: &str,
    mapping_catalog: &ConversionMappingCatalog,
    report: &mut TagConversionReport,
) -> Result<(), String> {
    let ReferenceSide { tag: source, game: source_game, groups: source_groups } = source;
    let ReferenceSide { tag: target, game: target_game, groups: target_groups } = target;
    let mut source_values = Vec::new();
    collect_reference_values(source.root(), "", &mut source_values);
    // In the order the source walk found them, deduplicated: iterating a hash
    // set here put the warnings below in a different order on every run.
    let mut expected = Vec::<(u32, String, String)>::new();
    let mut seen = HashSet::<(u32, String, String)>::new();
    for reference in source_values {
        if let Some(reason) = mapping_catalog.reference_drop_reason(
            group_name,
            source_game,
            target_game,
            &reference.field_path,
        ) {
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: reference.field_path,
                message: format!(
                    "Target schema has no safe slot for reference {}: {reason}",
                    reference.tag_path
                ),
            });
            continue;
        }
        // The source profile's `_meta.json` does not name this group, so there is
        // nothing to look the target up by. Nothing correct can be done with it,
        // and refusing the whole tag over one unnameable reference is worse than
        // reporting it — the same reasoning as a target that has no such class.
        let Some(source_group_name) = source_groups.by_tag.get(&reference.group_tag) else {
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: reference.field_path.clone(),
                message: format!(
                    "{source_game} does not name group {}, so the reference to {} was left empty — reconnect it by hand",
                    format_group_tag(reference.group_tag),
                    reference.tag_path,
                ),
            });
            report.dropped_references += 1;
            continue;
        };
        let Some((target_group, _)) = resolve_target_group(
            source_group_name,
            target_groups,
            mapping_catalog,
            source_game,
            target_game,
        ) else {
            // The target game has no such tag class at all. No correct
            // implementation could preserve this reference, so refusing the
            // whole tag over it says nothing about the conversion's quality —
            // it just makes the tag unconvertible.
            //
            // Halo Reach's `model` points at a `render_model`; Campaign Evolved
            // replaced Halo's render geometry with Unreal skeletal meshes and
            // defines no such group. Every Reach model refuses on that, and
            // will keep refusing however good the field matching gets.
            //
            // So report it, precisely enough to act on: the field to fill in
            // and the tag path that used to be there.
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: reference.field_path,
                message: format!(
                    "{target_game} has no {source_group_name} group, so this reference to {} \
                     was left empty — reconnect it by hand if the target needs one",
                    reference.tag_path,
                ),
            });
            report.dropped_references += 1;
            continue;
        };
        let entry = (target_group, reference.tag_path, reference.field_path);
        if seen.insert(entry.clone()) {
            expected.push(entry);
        }
    }

    let mut actual_values = Vec::new();
    collect_reference_values(target.root(), "", &mut actual_values);
    let actual = actual_values
        .into_iter()
        .map(|value| (value.group_tag, value.tag_path))
        .collect::<HashSet<_>>();

    // A reference that did not arrive is one of two very different things, and
    // this check is only worth having if it can tell them apart.
    //
    // If the conversion already reported a problem at that field, the target
    // simply has no home for it -- Campaign Evolved's biped declares no
    // fireteam name, Reach's does. That is a fact about the games, and the
    // author reconnects what they need.
    //
    // If nothing was reported, the field matched and the value vanished
    // anyway. That is a bug in field matching, and it is what this check
    // exists to catch, so it stays fatal.
    //
    // Every issue's path is parsed once, not once per missing reference: a
    // scenario carries thousands of both. The list grows with each warning
    // pushed below, as `report.issues` does, so it answers what a scan of the
    // issues would.
    //
    // Element indices are kept: an issue at `attachments[0]/type` says nothing
    // about a loss at `attachments[5]/type`.
    let mut issue_paths: Vec<crate::TagFieldPath> = report
        .issues
        .iter()
        .map(|issue| reference_issue_path(&issue.path))
        .collect();
    let mut unexplained = Vec::new();
    for (group, tag_path, field_path) in expected {
        if actual.contains(&(group, tag_path.clone())) {
            continue;
        }
        let reference_path = reference_issue_path(&field_path);
        let explained = issue_paths.iter().any(|issue_path| issue_explains(issue_path, &reference_path));
        if explained {
            report.dropped_references += 1;
            issue_paths.push(reference_path);
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: field_path,
                message: format!(
                    "Reference to {}:{tag_path} was left empty — reconnect it by hand if the target needs one",
                    format_group_tag(group),
                ),
            });
            continue;
        }
        unexplained.push(format!("{}:{tag_path} (at {field_path})", format_group_tag(group)));
    }

    if unexplained.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Conversion would lose {} tag reference(s) the target does have a field for, which means field matching went wrong rather than the games differing: {}",
            unexplained.len(),
            unexplained.join(", ")
        ))
    }
}

/// A report path parsed for the reference check, lowercased as
/// [`clean_field_key`] would but with its element indices kept.
fn reference_issue_path(path: &str) -> crate::TagFieldPath {
    crate::TagFieldPath::parse(&path.to_ascii_lowercase())
}

/// Whether an issue at `issue` covers a lost reference at `reference`: an
/// ancestor (or the same field) in the same elements. A segment with no index
/// on either side stands for every element.
fn issue_explains(issue: &crate::TagFieldPath, reference: &crate::TagFieldPath) -> bool {
    issue.is_ancestor_of(reference)
        && issue
            .segments
            .iter()
            .zip(&reference.segments)
            .all(|(a, b)| a.index.is_none() || b.index.is_none() || a.index == b.index)
}

fn reset_tag_to_defaults(
    tag: &mut TagFile,
    engine_managed: Option<&SchemaFieldAliases>,
) -> Result<(), String> {
    reset_struct_to_defaults(tag.root_mut(), "", engine_managed)?;
    tag.remove_dependency_list();
    tag.remove_import_info();
    tag.remove_asset_depot_storage();
    Ok(())
}

/// Is this struct an inlined render method?
///
/// `options`, `parameters` and `postprocess` appear together in the render
/// method and nowhere else, which makes the trio a reliable signature where the
/// struct's own name is not: Reach hides the whole body in an unnamed `tmpl`
/// hole, and a shipped tag's expanded layout gives the fields no distinguishing
/// parent to test against.
fn is_render_method_struct(value: TagStruct<'_>) -> bool {
    let mut options = false;
    let mut parameters = false;
    let mut postprocess = false;
    for field in value.fields() {
        match clean_field_key(field.name()).as_str() {
            "options" => options = true,
            "parameters" => parameters = true,
            "postprocess" | "postprocess definition" => postprocess = true,
            _ => {}
        }
    }
    options && parameters && postprocess
}

fn reset_struct_to_defaults(
    mut value: TagStructMut<'_>,
    path: &str,
    engine_managed: Option<&SchemaFieldAliases>,
) -> Result<(), String> {
    let field_count = value.as_ref().fields().count();
    // A render method's own `definition` reference survives the reset.
    //
    // The fx groups inline a render method into the tag, and which one it is
    // rides on a single `rmdf` reference. A Reach particle with that reference
    // empty crashes the mod tools, and the schema cannot protect it: Reach keeps
    // the whole render method inside a `tmpl` hole, so no fx schema declares a
    // `definition` field at all and neither the `*` nor the `!` annotation is
    // available. A kit-authored template names it only because its *shipped*
    // layout expands the hole.
    //
    // Recognised by shape, not by group or by name alone — `definition` is far
    // too common to blanket-preserve, but a struct carrying `options`,
    // `parameters` and `postprocess` together is a render method and nothing
    // else. A source with its own `definition` still overwrites this during
    // conversion, so it only decides what happens when none can be supplied.
    let render_method = is_render_method_struct(value.as_ref());
    let struct_key = struct_definition_key(value.as_ref().definition());
    for ordinal in 0..field_count {
        let Some(mut field) = value.field_at_mut(ordinal) else {
            continue;
        };
        if render_method
            && field.as_ref().field_type() == TagFieldType::TagReference
            && clean_field_key(field.as_ref().name()) == "definition"
        {
            continue;
        }
        // Engine-managed fields keep whatever the kit-authored template put
        // there. Zeroing them writes a value nothing shipped: every Halo Reach
        // particle carries `version!` 2 (one carries 1, none carries 0), and a
        // converted particle with 0 crashed the Reach mod tools. The template is
        // a real tag the kit wrote, so its own answer is the best one available —
        // and a source field of the same name still overwrites it during
        // conversion, so this only affects fields the source does not have.
        //
        // The same reasoning `apply_editing_kit_mcc_header` already records for
        // the file header: `TagFile::new` zeroes it, which the library parses
        // happily and the native tools reject.
        let key = clean_field_key(field.as_ref().name());
        // Also skipped: `*` editor-owned fields. A shipped Reach particle's
        // `actual shader?` carries `definition*` -> `shaders\particle
        // .render_method_definition`, and a particle with no render-method
        // definition crashes the mod tools. Halo 3 cannot supply that value —
        // its own render method is inlined under different field names — so the
        // kit template's is the only correct one available. `*` means the editor
        // derives this, not the author, which is precisely when the template
        // beats a zero.
        //
        // Only for leaf values. A block, struct, array, data blob or resource
        // kept from the template is another tag's contents -- its PVS, editor
        // folders, GPU buffers -- and the resource refusal below would never
        // see what was nested inside, so those are reset like any other.
        let leaf = !matches!(
            field.as_ref().field_type(),
            TagFieldType::Struct
                | TagFieldType::Block
                | TagFieldType::Array
                | TagFieldType::Data
                | TagFieldType::PageableResource
        );
        if leaf
            && engine_managed.is_some_and(|table| {
                table.is_engine_managed(&struct_key, &key) || table.is_editor_owned(&struct_key, &key)
            })
        {
            continue;
        }
        let field_path = join_path(
            path,
            if key.is_empty() {
                field.as_ref().type_name()
            } else {
                &key
            },
        );
        match field.as_ref().field_type() {
            TagFieldType::Struct => {
                if let Some(nested) = field.as_struct_mut() {
                    reset_struct_to_defaults(nested, &field_path, engine_managed)?;
                }
            }
            TagFieldType::Block => {
                if let Some(mut block) = field.as_block_mut() {
                    block.clear();
                }
            }
            TagFieldType::Array => {
                if let Some(mut array) = field.as_array_mut() {
                    for index in 0..array.len() {
                        if let Some(element) = array.element_mut(index) {
                            reset_struct_to_defaults(element, &format!("{field_path}[{index}]"), engine_managed)?;
                        }
                    }
                }
            }
            TagFieldType::PageableResource => {
                if field
                    .as_ref()
                    .as_resource()
                    .is_some_and(|resource| !matches!(resource.kind(), TagResourceKind::Null))
                {
                    return Err(format!(
                        "Native template has a non-null pageable resource at {field_path}"
                    ));
                }
            }
            TagFieldType::ApiInterop => {
                field
                    .set(TagFieldData::ApiInterop(ApiInteropData::reset()))
                    .map_err(|error| format!("Could not reset {field_path}: {error:?}"))?;
            }
            _ => {
                let Some(current) = field.as_ref().value() else {
                    continue;
                };
                if let Some(default) = default_field_value(current) {
                    field
                        .set(default)
                        .map_err(|error| format!("Could not reset {field_path}: {error:?}"))?;
                }
            }
        }
    }
    Ok(())
}

/// A newly allocated schema struct is byte-zeroed, but a block index uses -1
/// as its null value. Native post-processing treats zero as a real index, so
/// leaving a target-only index at the allocator default can make an otherwise
/// valid converted tag assert while loading.
fn default_field_value(value: TagFieldData) -> Option<TagFieldData> {
    Some(match value {
        TagFieldData::String(_) => TagFieldData::String(String::new()),
        TagFieldData::LongString(_) => TagFieldData::LongString(String::new()),
        TagFieldData::StringId(_) => TagFieldData::StringId(StringIdData {
            string: String::new(),
        }),
        TagFieldData::OldStringId(_) => TagFieldData::OldStringId(StringIdData {
            string: String::new(),
        }),
        TagFieldData::TagReference(_) => TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: None,
        }),
        TagFieldData::Data(_) => TagFieldData::Data(Vec::new()),
        TagFieldData::ApiInterop(_) => TagFieldData::ApiInterop(ApiInteropData::reset()),
        TagFieldData::CharInteger(_) => TagFieldData::CharInteger(0),
        TagFieldData::ShortInteger(_) => TagFieldData::ShortInteger(0),
        TagFieldData::LongInteger(_) => TagFieldData::LongInteger(0),
        TagFieldData::Int64Integer(_) => TagFieldData::Int64Integer(0),
        TagFieldData::ByteInteger(_) => TagFieldData::ByteInteger(0),
        TagFieldData::WordInteger(_) => TagFieldData::WordInteger(0),
        TagFieldData::DwordInteger(_) => TagFieldData::DwordInteger(0),
        TagFieldData::QwordInteger(_) => TagFieldData::QwordInteger(0),
        TagFieldData::Tag(_) => TagFieldData::Tag(0),
        TagFieldData::CharEnum { .. } => TagFieldData::CharEnum {
            value: 0,
            name: None,
        },
        TagFieldData::ShortEnum { .. } => TagFieldData::ShortEnum {
            value: 0,
            name: None,
        },
        TagFieldData::LongEnum { .. } => TagFieldData::LongEnum {
            value: 0,
            name: None,
        },
        TagFieldData::ByteFlags { .. } => TagFieldData::ByteFlags {
            value: 0,
            names: Vec::new(),
        },
        TagFieldData::WordFlags { .. } => TagFieldData::WordFlags {
            value: 0,
            names: Vec::new(),
        },
        TagFieldData::LongFlags { .. } => TagFieldData::LongFlags {
            value: 0,
            names: Vec::new(),
        },
        TagFieldData::ByteBlockFlags(_) => TagFieldData::ByteBlockFlags(0),
        TagFieldData::WordBlockFlags(_) => TagFieldData::WordBlockFlags(0),
        TagFieldData::LongBlockFlags(_) => TagFieldData::LongBlockFlags(0),
        TagFieldData::CharBlockIndex(_) => TagFieldData::CharBlockIndex(-1),
        TagFieldData::CustomCharBlockIndex(_) => TagFieldData::CustomCharBlockIndex(-1),
        TagFieldData::ShortBlockIndex(_) => TagFieldData::ShortBlockIndex(-1),
        TagFieldData::CustomShortBlockIndex(_) => TagFieldData::CustomShortBlockIndex(-1),
        TagFieldData::LongBlockIndex(_) => TagFieldData::LongBlockIndex(-1),
        TagFieldData::CustomLongBlockIndex(_) => TagFieldData::CustomLongBlockIndex(-1),
        TagFieldData::Angle(_) => TagFieldData::Angle(0.0),
        TagFieldData::Real(_) => TagFieldData::Real(0.0),
        TagFieldData::RealSlider(_) => TagFieldData::RealSlider(0.0),
        TagFieldData::RealFraction(_) => TagFieldData::RealFraction(0.0),
        TagFieldData::Point2d(_) => TagFieldData::Point2d(Default::default()),
        TagFieldData::Rectangle2d(_) => TagFieldData::Rectangle2d(Default::default()),
        TagFieldData::RealPoint2d(_) => TagFieldData::RealPoint2d(Default::default()),
        TagFieldData::RealPoint3d(_) => TagFieldData::RealPoint3d(Default::default()),
        TagFieldData::RealVector2d(_) => TagFieldData::RealVector2d(Default::default()),
        TagFieldData::RealVector3d(_) => TagFieldData::RealVector3d(Default::default()),
        TagFieldData::RealQuaternion(_) => TagFieldData::RealQuaternion(Default::default()),
        TagFieldData::RealEulerAngles2d(_) => TagFieldData::RealEulerAngles2d(Default::default()),
        TagFieldData::RealEulerAngles3d(_) => TagFieldData::RealEulerAngles3d(Default::default()),
        TagFieldData::RealPlane2d(_) => TagFieldData::RealPlane2d(Default::default()),
        TagFieldData::RealPlane3d(_) => TagFieldData::RealPlane3d(Default::default()),
        TagFieldData::RgbColor(_) => TagFieldData::RgbColor(Default::default()),
        TagFieldData::ArgbColor(_) => TagFieldData::ArgbColor(Default::default()),
        TagFieldData::RealRgbColor(_) => TagFieldData::RealRgbColor(Default::default()),
        TagFieldData::RealArgbColor(_) => TagFieldData::RealArgbColor(Default::default()),
        TagFieldData::RealHsvColor(_) => TagFieldData::RealHsvColor(Default::default()),
        TagFieldData::RealAhsvColor(_) => TagFieldData::RealAhsvColor(Default::default()),
        TagFieldData::ShortIntegerBounds(_) => TagFieldData::ShortIntegerBounds(Default::default()),
        TagFieldData::AngleBounds(_) => TagFieldData::AngleBounds(Default::default()),
        TagFieldData::RealBounds(_) => TagFieldData::RealBounds(Default::default()),
        TagFieldData::FractionBounds(_) => TagFieldData::FractionBounds(Default::default()),
        TagFieldData::Custom(bytes) => TagFieldData::Custom(vec![0; bytes.len()]),
    })
}

/// One cleaned field name to trace through the matcher, from `BLAM_DEBUG_FIELD`.
///
/// A field that fails to map is the converter's characteristic failure, and its
/// four match clauses can each look satisfied in isolation while the whole
/// condition does not hold. This prints what the matcher sees instead.
static DEBUG_FIELD: std::sync::LazyLock<Option<String>> =
    std::sync::LazyLock::new(|| std::env::var("BLAM_DEBUG_FIELD").ok());

fn convert_struct(
    source: TagStruct<'_>,
    mut target: TagStructMut<'_>,
    path: &str,
    root: bool,
    context: &mut ConversionContext<'_>,
) {
    let source_guid = source.definition().guid();
    let target_guid = target.as_ref().definition().guid();
    // Two all-zero GUIDs are not evidence of anything: every classic struct has
    // one. Require a real GUID before treating the pair as the same type, which
    // is what unlocks empty-name matching and verbatim `Data`/`Custom` copies.
    let same_guid = source_guid == target_guid && source_guid != [0u8; 16];
    // A second identity key, for the profiles that have no GUIDs at all.
    //
    // Every Halo 1 and Halo 2 struct carries an all-zero GUID, so `same_guid` is
    // permanently false for a classic pair and the verbatim `Data`/`Custom` copy
    // path is unreachable — which is why a Halo 1 bitmap's `processed pixel data`
    // was refused on the way to Halo 2 even though both games store the same
    // bytes in the same field. Wire-identical struct trees prove the pair
    // describes the same thing without needing a GUID to say so.
    //
    // Used *only* to unlock the opaque-copy path. Empty-name matching still
    // requires a real GUID, because congruence is a weaker claim: it says the
    // shapes agree, not that the structs share a lineage.
    let structurally_identical = !same_guid && {
        let key = (
            struct_pair_shape_key(source, target.as_ref(), source_guid, target_guid),
            source.definition().index() as u32,
            target.as_ref().definition().index() as u32,
        );
        match context.wire_identical.get(&key) {
            Some(known) => *known,
            None => {
                let identical = crate::struct_trees_are_wire_identical(
                    source.definition(),
                    target.as_ref().definition(),
                )
                .is_ok();
                context.wire_identical.insert(key, identical);
                identical
            }
        }
    };
    let mut reparented_fields = if context.group_name == "model_animation_graph"
        && path.contains("animations")
        && source
            .fields()
            .all(|field| !clean_field_key(field.name()).starts_with("shared animation data"))
    {
        convert_local_animation_payload(source, &mut target, path, context)
    } else {
        HashSet::new()
    };
    if root && context.group_name.eq_ignore_ascii_case("weapon") {
        reparented_fields.extend(convert_weapon_melee_layout(source, &mut target, context));
    }
    if root && context.group_name.eq_ignore_ascii_case("effect") {
        reparented_fields.extend(convert_effect_looping_sound_layout(
            source,
            &mut target,
            context,
        ));
    }
    reparented_fields.extend(report_legacy_explicit_function(source, &target, path, context));
    if root && context.group_name.eq_ignore_ascii_case("vehicle") {
        reparented_fields.extend(convert_vehicle_physics_types(source, &mut target, context));
    }
    if root && context.group_name.eq_ignore_ascii_case("damage_effect") {
        match convert_h3_player_responses_to_reach_companions(source, &mut target, context) {
            Ok(fields) => reparented_fields.extend(fields),
            Err(error) => context.fatal_error = Some(error),
        }
    }
    let plan = match_plan(source, target.as_ref(), source_guid, target_guid, same_guid, context);
    let lifted = lift_unmatched_source_structs(source, &mut target, &plan, path, context);
    reparented_fields.extend(lifted.consumed);
    let families = flag_families(source, target.as_ref(), &plan);
    let in_family: HashSet<usize> = families
        .iter()
        .flat_map(|family| family.sources.iter().map(|member| member.source))
        .collect();

    for (index, (source_field, planned)) in source.fields().zip(plan.fields.iter()).enumerate() {
        let key = &planned.key;
        let field_path = join_path(
            path,
            if key.is_empty() {
                source_field.type_name()
            } else {
                key
            },
        );
        let Some(matched) = planned.target else {
            // An unpaired member of a numbered family still finds its bits
            // in the family's other fields, below.
            if !reparented_fields.contains(key) && !in_family.contains(&index) {
                record_unmatched_field_values(source_field, &field_path, context);
            }
            continue;
        };
        if matched.aliased {
            context.report.mapped_aliases += 1;
        }
        if root {
            context.root_matches += 1;
        }
        // Converted with the rest of its numbered family, below.
        if in_family.contains(&index) {
            continue;
        }
        let Some(target_field) = target.field_at_mut(matched.ordinal) else {
            continue;
        };
        convert_field(
            source_field,
            target_field,
            &field_path,
            same_guid || structurally_identical,
            context,
        );
    }
    // A family can fill a target field the plan left unpaired (Halo 3's
    // `Behaviors7` for ODST's six), which the plan counted as defaulted.
    let mut family_filled = 0;
    for family in &families {
        family_filled += convert_flag_family(source, &mut target, family, path, context);
    }

    context.report.defaulted_target +=
        plan.defaulted.saturating_sub(lifted.filled + family_filled);
}

/// What [`lift_unmatched_source_structs`] did.
struct LiftedFields {
    /// Source struct keys whose children were placed or reported one by one, so
    /// the main loop must not also report the struct whole.
    consumed: HashSet<String>,
    /// Target fields filled, which the plan had counted as defaulted.
    filled: usize,
}

/// Place the children of a source struct the target has no struct for into the
/// same-named fields at the target's own level: the mirror of
/// [`fill_nested_target_from_flat_source`]. Only for a struct a
/// `flattened_structs` rule declares.
///
/// The ordinary matcher pairs fields within one struct level, so a source
/// sub-struct the target has flattened goes unmatched as a whole and every
/// value in it is dropped, leaving each target field holding whatever the
/// native layout template held.
///
/// Conservative on purpose. Only a declared source struct the plan left
/// unmatched is opened, only a target field the plan left unmatched is filled,
/// each at most once, and only by cleaned name and compatible shape; nothing is
/// placed positionally, and a child with no home is reported on its own. One
/// level deep.
fn lift_unmatched_source_structs(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    plan: &MatchPlan,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> LiftedFields {
    let mut lifted = LiftedFields {
        consumed: HashSet::new(),
        filled: 0,
    };
    let mut taken: HashSet<usize> = plan
        .fields
        .iter()
        .filter_map(|planned| planned.target.map(|target| target.ordinal))
        .collect();
    // Target fields by cleaned name, gathered only if some struct is unmatched.
    let mut target_fields: Option<Vec<(usize, String, TagFieldType)>> = None;
    for (source_field, planned) in source.fields().zip(plan.fields.iter()) {
        if planned.target.is_some()
            || planned.key.is_empty()
            || source_field.field_type() != TagFieldType::Struct
        {
            continue;
        }
        let struct_path = join_path(path, &planned.key);
        if !context.mapping_catalog.flattens_struct(
            context.group_name,
            context.source_game,
            context.target_game,
            &struct_path,
        ) {
            continue;
        }
        let Some(nested) = source_field.as_struct() else {
            continue;
        };
        let target_fields = target_fields.get_or_insert_with(|| {
            target
                .as_ref()
                .fields()
                .enumerate()
                .map(|(ordinal, field)| (ordinal, clean_field_key(field.name()), field.field_type()))
                .collect()
        });
        for child in nested.fields() {
            let key = clean_field_key(child.name());
            if key.is_empty() {
                continue;
            }
            let home = target_fields
                .iter()
                .find(|(ordinal, target_key, target_type)| {
                    !taken.contains(ordinal)
                        && *target_key == key
                        && compatible_field_shapes(child.field_type(), *target_type)
                })
                .map(|(ordinal, _, _)| *ordinal);
            match home.and_then(|ordinal| target.field_at_mut(ordinal).map(|field| (ordinal, field))) {
                Some((ordinal, target_field)) => {
                    // Issues are reported at the source's path, which is the
                    // one the reviewed-drop and fidelity checks look up.
                    convert_field(child, target_field, &join_path(&struct_path, &key), false, context);
                    taken.insert(ordinal);
                    lifted.filled += 1;
                }
                None => record_unmatched_field_values(child, &join_path(&struct_path, &key), context),
            }
        }
        lifted.consumed.insert(planned.key.clone());
    }
    lifted
}

/// How one struct's fields map onto another's, for [`convert_struct`].
///
/// Everything the matcher reads is schema: the two structs' GUIDs and names,
/// each field's name and type, and the conversion's group and games. So the
/// answer is the same for every element of a block, and for every struct of
/// the same pair of shapes anywhere in the tag — and working it out again for
/// each one (every source field tried against every target field, cleaning and
/// aliasing names as it goes) was most of what converting a big tag cost.
struct MatchPlan {
    /// One per source field, in `TagStruct::fields` order.
    fields: Vec<PlannedField>,
    /// Target fields left unmatched that count as defaulted.
    defaulted: usize,
}

struct PlannedField {
    /// The source field's [`clean_field_key`].
    key: String,
    target: Option<PlannedTarget>,
}

#[derive(Clone, Copy)]
struct PlannedTarget {
    /// Ordinal of the target field, as `TagStructMut::field_at_mut` takes it.
    ordinal: usize,
    /// Matched under a different key — an alias, not the same name.
    aliased: bool,
}

/// The [`MatchPlan`] for a source/target struct pair, built once per pair of
/// struct *shapes* and then reused. Keyed by content rather than by layout and
/// index: one conversion also writes companion tags, each with its own layout,
/// and a companion built on the stack and then moved away can leave a later
/// one at the same address.
fn match_plan(
    source: TagStruct<'_>,
    target: TagStruct<'_>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
    same_guid: bool,
    context: &mut ConversionContext<'_>,
) -> std::rc::Rc<MatchPlan> {
    // `BLAM_DEBUG_FIELD` prints from inside the matcher, so it has to run.
    if DEBUG_FIELD.is_some() {
        return std::rc::Rc::new(build_match_plan(source, target, source_guid, target_guid, same_guid, context));
    }
    let key = struct_pair_shape_key(source, target, source_guid, target_guid);
    if let Some(plan) = context.match_plans.get(&key) {
        return plan.clone();
    }
    let plan = std::rc::Rc::new(build_match_plan(source, target, source_guid, target_guid, same_guid, context));
    context.match_plans.insert(key, plan.clone());
    plan
}

/// A hash of everything [`build_match_plan`] reads from the two structs.
fn struct_pair_shape_key(
    source: TagStruct<'_>,
    target: TagStruct<'_>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (guid, structure) in [(source_guid, source), (target_guid, target)] {
        guid.hash(&mut hasher);
        structure.definition().name().hash(&mut hasher);
        for field in structure.fields() {
            field.name().hash(&mut hasher);
            std::mem::discriminant(&field.field_type()).hash(&mut hasher);
        }
        // Separates the two field lists, so fields can't slide between them.
        u8::MAX.hash(&mut hasher);
    }
    hasher.finish()
}

fn build_match_plan(
    source: TagStruct<'_>,
    target: TagStruct<'_>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
    same_guid: bool,
    context: &ConversionContext<'_>,
) -> MatchPlan {
    let source_struct_name = source.definition().name().to_owned();
    let target_struct_name = target.definition().name().to_owned();
    let target_fields = target
        .fields()
        .enumerate()
        .map(|(ordinal, field)| TargetFieldInfo {
            ordinal,
            name: field.name().to_owned(),
            key: clean_field_key(field.name()),
            field_type: field.field_type(),
        })
        .collect::<Vec<_>>();
    let mut used = vec![false; target_fields.len()];
    let mut fields = Vec::new();

    for source_field in source.fields() {
        let key = clean_field_key(source_field.name());
        // `BLAM_DEBUG_FIELD=<cleaned source name>` dumps every target candidate for
        // that one field with each half of the match condition evaluated separately.
        // Reasoning about the clauses in isolation proved every precondition true
        // while the match still did not fire, so print what the matcher itself sees
        // rather than what the schemas say it should. Read once — this is the
        // matcher's inner loop, once per source field per struct element.
        if DEBUG_FIELD.as_deref() == Some(key.as_str()) {
            eprintln!(
                "DEBUG {key:?}: source struct {source_struct_name:?} -> target struct \
                 {target_struct_name:?} (target guid {}), {} candidate(s)",
                target_guid
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>(),
                target_fields.len(),
            );
            for (index, candidate) in target_fields.iter().enumerate() {
                eprintln!(
                    "   cand[{index}] used={} name={:?} key={:?} name_match={} alias_target={} \
                     alias_source={} shape={}",
                    used[index],
                    candidate.name,
                    candidate.key,
                    field_names_match(source_field.name(), &candidate.name),
                    context.target_field_aliases.matches(
                        target_guid,
                        &target_struct_name,
                        &candidate.key,
                        &key,
                    ),
                    context.source_field_aliases.matches(
                        source_guid,
                        &source_struct_name,
                        &key,
                        &candidate.key,
                    ),
                    compatible_field_shapes(source_field.field_type(), candidate.field_type),
                );
            }
        }
        let pair = StructPair {
            source_guid,
            target_guid,
            source_name: &source_struct_name,
            target_name: &target_struct_name,
            same_guid,
        };
        let matched = target_fields.iter().enumerate().find(|(index, candidate)| {
            !used[*index] && fields_pair(context, &pair, source_field, &key, candidate)
        });
        let planned_target = matched.map(|(target_index, target_info)| {
            used[target_index] = true;
            PlannedTarget { ordinal: target_info.ordinal, aliased: key != target_info.key }
        });
        fields.push(PlannedField { key, target: planned_target });
    }

    let defaulted = used
        .iter()
        .zip(&target_fields)
        .filter(|(used, field)| !**used && is_reportable_target_default(field.field_type))
        .count();
    MatchPlan { fields, defaulted }
}

fn convert_weapon_melee_layout(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    const LEGACY_GAMES: &[&str] = &["halo3_mcc", "halo3odst_mcc"];
    const BLOCK_GAMES: &[&str] = &["haloreach_mcc", "halo4_mcc", "halo2amp_mcc"];
    let legacy_to_block =
        LEGACY_GAMES.contains(&context.source_game) && BLOCK_GAMES.contains(&context.target_game);
    let block_to_legacy =
        BLOCK_GAMES.contains(&context.source_game) && LEGACY_GAMES.contains(&context.target_game);
    if !legacy_to_block && !block_to_legacy {
        return HashSet::new();
    }

    if legacy_to_block {
        convert_legacy_melee_to_block(source, target, context)
    } else {
        convert_block_melee_to_legacy(source, target, context)
    }
}

type ReferencePair = (Option<(u32, String)>, Option<(u32, String)>);

fn field_ordinal_by_key(structure: TagStruct<'_>, key: &str) -> Option<usize> {
    structure
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == clean_field_key(key))
        .map(|(ordinal, _)| ordinal)
}

fn struct_field_by_key<'a>(structure: TagStruct<'a>, key: &str) -> Option<TagStruct<'a>> {
    structure
        .fields()
        .find(|field| clean_field_key(field.name()) == clean_field_key(key))?
        .as_struct()
}

fn reference_by_key(structure: TagStruct<'_>, key: &str) -> Option<(u32, String)> {
    let field = structure
        .fields()
        .find(|field| clean_field_key(field.name()) == clean_field_key(key))?;
    let TagFieldData::TagReference(reference) = field.value()? else {
        return None;
    };
    reference
        .group_tag_and_name
        .filter(|(_, path)| !path.is_empty() && !path.eq_ignore_ascii_case("none"))
}

fn push_unique_reference_pair(pairs: &mut Vec<ReferencePair>, pair: ReferencePair) {
    if (pair.0.is_some() || pair.1.is_some()) && !pairs.contains(&pair) {
        pairs.push(pair);
    }
}

fn set_mapped_reference(
    target: &mut TagStructMut<'_>,
    target_key: &str,
    value: Option<(u32, String)>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let Some((source_group, name)) = value else {
        return;
    };
    let Some(group_name) = context.source_groups.by_tag.get(&source_group) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!(
                "Source reference group {} is unknown",
                format_group_tag(source_group)
            ),
        );
        return;
    };
    let Some((target_group, _)) = resolve_target_group(
        group_name,
        context.target_groups,
        context.mapping_catalog,
        context.source_game,
        context.target_game,
    ) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Target profile has no {group_name} reference group"),
        );
        return;
    };
    let Some(ordinal) = field_ordinal_by_key(target.as_ref(), target_key) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Target melee layout has no {target_key} field"),
        );
        return;
    };
    let Some(mut field) = target.field_at_mut(ordinal) else {
        return;
    };
    set_converted(
        &mut field,
        TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((target_group, name)),
        }),
        path,
        source_group == target_group,
        context,
    );
}

fn convert_legacy_melee_to_block(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_melee) = struct_field_by_key(source, "melee damage parameters") else {
        return HashSet::new();
    };
    let Some(target_ordinal) = field_ordinal_by_key(target.as_ref(), "melee damage parameters")
    else {
        return HashSet::new();
    };
    let mut pairs = Vec::new();
    push_unique_reference_pair(
        &mut pairs,
        (
            reference_by_key(source, "player melee damage"),
            reference_by_key(source, "player melee response"),
        ),
    );
    for prefix in ["1st hit", "2nd hit", "3rd hit"] {
        push_unique_reference_pair(
            &mut pairs,
            (
                reference_by_key(source_melee, &format!("{prefix} melee damage")),
                reference_by_key(source_melee, &format!("{prefix} melee response")),
            ),
        );
    }
    let unique_pair_count = pairs.len();
    if pairs.is_empty() && struct_has_meaningful_value(source_melee) {
        pairs.push((None, None));
    }

    let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
        return HashSet::new();
    };
    let Some(mut target_block) = target_field.as_block_mut() else {
        return HashSet::new();
    };
    target_block.clear();
    let maximum = target_block.definition().max_count() as usize;
    let count = pairs.len().min(maximum);
    for (index, pair) in pairs.iter().take(count).cloned().enumerate() {
        let target_index = target_block.add_element();
        if let Some(element) = target_block.element_mut(target_index) {
            convert_struct(
                source_melee,
                element,
                &format!("melee damage parameters[{index}]"),
                false,
                context,
            );
        }
        let mut removed_unsupported = 0;
        // With the separator, so element 1 does not also claim element 10.
        let element_prefix = format!("melee damage parameters[{index}]/");
        context.report.issues.retain(|issue| {
            let transferred_hit = issue.path.starts_with(&element_prefix)
                && ["1st hit melee", "2nd hit melee", "3rd hit melee"]
                    .iter()
                    .any(|name| issue.path.contains(name));
            if transferred_hit && issue.kind == ConversionIssueKind::Unsupported {
                removed_unsupported += 1;
            }
            !transferred_hit
        });
        context.report.unsupported_source = context
            .report
            .unsupported_source
            .saturating_sub(removed_unsupported);
        let Some(mut element) = target_block.element_mut(target_index) else {
            continue;
        };
        set_mapped_reference(
            &mut element,
            "melee damage",
            pair.0,
            &format!("melee damage parameters[{index}]/melee damage"),
            context,
        );
        set_mapped_reference(
            &mut element,
            "melee response",
            pair.1,
            &format!("melee damage parameters[{index}]/melee response"),
            context,
        );
    }
    if unique_pair_count > maximum {
        let omitted = unique_pair_count - maximum;
        context.report.truncated += omitted;
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Truncated,
            path: "melee damage parameters".to_owned(),
            message: format!("Target melee block limit omitted {omitted} unique damage pair(s)"),
        });
    }
    HashSet::from([
        "player melee damage".to_owned(),
        "player melee response".to_owned(),
        "melee damage parameters".to_owned(),
    ])
}

fn convert_block_melee_to_legacy(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_field) = source
        .fields()
        .find(|field| clean_field_key(field.name()) == "melee damage parameters")
    else {
        return HashSet::new();
    };
    let Some(source_block) = source_field.as_block() else {
        return HashSet::new();
    };
    let pairs = source_block
        .iter()
        .map(|element| {
            (
                reference_by_key(element, "melee damage"),
                reference_by_key(element, "melee response"),
            )
        })
        .collect::<Vec<_>>();
    let Some(target_ordinal) = field_ordinal_by_key(target.as_ref(), "melee damage parameters")
    else {
        return HashSet::new();
    };
    // The legacy struct has three hit slots; pairs past them have nowhere to
    // go, and the block is claimed as consumed below, so say so here.
    const LEGACY_HITS: usize = 3;
    if pairs.len() > LEGACY_HITS {
        let omitted = pairs.len() - LEGACY_HITS;
        context.report.truncated += omitted;
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Truncated,
            path: "melee damage parameters".to_owned(),
            message: format!(
                "The target keeps {LEGACY_HITS} melee hits; omitted {omitted} damage/response pair(s)"
            ),
        });
    }
    if let Some(first) = source_block.element(0) {
        let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
            return HashSet::new();
        };
        let Some(target_melee) = target_field.as_struct_mut() else {
            return HashSet::new();
        };
        convert_struct(
            first,
            target_melee,
            "melee damage parameters",
            false,
            context,
        );
        // The first element's two references have no same-named home in the
        // legacy struct, so the walk reported them lost; the loop below carries
        // them into `1st hit …`, so the report must not claim the loss.
        let carried = ["melee damage parameters/melee damage", "melee damage parameters/melee response"];
        let mut removed_unsupported = 0;
        context.report.issues.retain(|issue| {
            let transferred = issue.kind == ConversionIssueKind::Unsupported
                && carried.contains(&issue.path.as_str());
            if transferred {
                removed_unsupported += 1;
            }
            !transferred
        });
        context.report.unsupported_source =
            context.report.unsupported_source.saturating_sub(removed_unsupported);
    }
    for (index, pair) in pairs.into_iter().take(LEGACY_HITS).enumerate() {
        let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
            continue;
        };
        let Some(mut target_melee) = target_field.as_struct_mut() else {
            continue;
        };
        let prefix = ["1st hit", "2nd hit", "3rd hit"][index];
        set_mapped_reference(
            &mut target_melee,
            &format!("{prefix} melee damage"),
            pair.0,
            &format!("melee damage parameters/{prefix} melee damage"),
            context,
        );
        set_mapped_reference(
            &mut target_melee,
            &format!("{prefix} melee response"),
            pair.1,
            &format!("melee damage parameters/{prefix} melee response"),
            context,
        );
    }
    HashSet::from(["melee damage parameters".to_owned()])
}

fn field_by_key<'a>(structure: TagStruct<'a>, key: &str) -> Option<TagField<'a>> {
    structure
        .fields()
        .find(|field| clean_field_key(field.name()) == clean_field_key(key))
}

/// Copy every value `target` can hold from a *flat* `source` struct, descending
/// into the target's nested structs.
///
/// The ordinary matcher pairs fields within one struct level. This is for the case
/// where the target has grouped into sub-structs what the source keeps flat — Halo
/// 3 files `overdampen cusp angle` under `steering control` and `turn rate` under
/// `turning control`, both of which sit bare on a Halo 2 vehicle root. Matching is
/// still strictly by cleaned field name, so nothing is paired positionally.
///
/// Every key it consumes is recorded, so the caller can tell the main matcher not
/// to report those source fields as unmatched.
/// Fill `target`, nested in a block the flat source has no counterpart for,
/// from the source root's same-named fields, except those in `at_root`, which
/// the target root already takes.
fn fill_nested_target_from_flat_source(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    path: &str,
    at_root: &HashSet<String>,
    consumed: &mut HashSet<String>,
    context: &mut ConversionContext<'_>,
) {
    let targets = target
        .as_ref()
        .fields()
        .enumerate()
        .map(|(ordinal, field)| (ordinal, clean_field_key(field.name()), field.field_type()))
        .collect::<Vec<_>>();
    for (ordinal, key, field_type) in targets {
        if field_type == TagFieldType::Struct {
            let child_path = join_path(path, &key);
            let Some(mut field) = target.field_at_mut(ordinal) else {
                continue;
            };
            let Some(mut child) = field.as_struct_mut() else {
                continue;
            };
            fill_nested_target_from_flat_source(source, &mut child, &child_path, at_root, consumed, context);
            continue;
        }
        if key.is_empty() || at_root.contains(&key) {
            continue;
        }
        let Some(source_field) = field_by_key(source, &key) else {
            continue;
        };
        if !compatible_field_shapes(source_field.field_type(), field_type) {
            continue;
        }
        let field_path = join_path(path, &key);
        if let Some(target_field) = target.field_at_mut(ordinal) {
            convert_field(source_field, target_field, &field_path, false, context);
            consumed.insert(key);
        }
    }
}

/// Report a Halo 2 version-0 `mapping_function` that the target can only hold as a
/// serialized blob, and say so instead of guessing at one.
///
/// H2's `mapping_function` is a versioned struct: v1 holds the serialized
/// `c_function_definition` (which [`convert_function_mapping`] carries across, and
/// which is 9,193 of the 10,027 mappings in the H2EK corpus), while **v0 spells the
/// curve out as explicit fields** — `function type`, `flags`, four colours and a
/// `values` block of reals. Halo 3 onward have only the blob form, so a v0 curve
/// would have to be synthesized.
///
/// Deliberately not synthesized. Surveying the 834 v0 mappings the kit ships, the
/// `function type` byte takes values of **40 and 24**, which are not valid
/// `FunctionType` discriminants at all (the enum runs 0..=10) — so v0's type byte
/// cannot be assumed to be the modern enum, and the flat `values` list does not
/// have a derivable mapping onto the per-type compact structures either (a
/// `Constant` appears with 0, 2 and 12 values). Anything built from that would be a
/// guess, and a curve that parses but describes the wrong shape silently changes
/// how a particle looks — worse than one the user is told to reauthor.
///
/// Returns the source keys it consumed so the ordinary matcher does not also report
/// each field individually; one issue per curve is the useful granularity.
fn report_legacy_explicit_function(
    source: TagStruct<'_>,
    target: &TagStructMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let mut consumed = HashSet::new();
    let Some(function_type) = field_by_key(source, "function type") else {
        return consumed;
    };
    let Some(values) = field_by_key(source, "values").and_then(|field| field.as_block()) else {
        return consumed;
    };
    // The target must be the blob form, i.e. hold function data and nothing the
    // explicit fields could match.
    let wants_blob = target
        .as_ref()
        .fields()
        .any(|field| field.is_function_data() || clean_field_key(field.name()) == "data");
    if !wants_blob || field_ordinal_by_key(target.as_ref(), "function type").is_some() {
        return consumed;
    }
    let kind = function_type.value().and_then(|v| v.integer()).unwrap_or(-1);
    record_unsupported(
        context,
        path.to_owned(),
        format!(
            "This curve is stored in {}'s older explicit form (function type {kind}, \
             {} value(s)); {} stores curves only as a serialized function definition, \
             and the older form's type byte does not map onto the modern function \
             types, so the curve was left unset rather than guessed at. Reauthor it \
             in the target editor.",
            context.source_game,
            values.len(),
            context.target_game,
        ),
    );
    for field in source.fields() {
        let key = clean_field_key(field.name());
        if matches!(
            key.as_str(),
            "function type" | "flags" | "function 1" | "function 2" | "values"
        ) || key.starts_with("color ")
        {
            consumed.insert(key);
        }
    }
    consumed
}

/// Route a legacy vehicle's flat physics fields into the per-type block the modern
/// layout expects.
///
/// Halo 2 keeps one flat set of physics values on the vehicle root and a `type`
/// enum saying which of them the engine reads. Halo 3 replaced that with
/// `physics types`, a struct of ten blocks — `type-human_tank`, `type-human_jeep`,
/// `type-human_plane`, … — whose own schema comment says "define one of the
/// following blocks for the type of physics you wish this vehicle to have". So the
/// values did not change name or meaning; they moved into a block chosen by the
/// enum. Until this ran, every one of them was dropped: a Halo 2 warthog arrived
/// in Halo 3 with its speeds, slides, turn rates and thrust all at zero.
///
/// Driven by the shapes present rather than by a game list, so it applies to any
/// pair where the source is flat and the target has `physics types`.
///
/// `human boat` is deliberately unhandled — Halo 3 ships no boat block, and there
/// is no honest destination for those values, so it is reported.
fn convert_vehicle_physics_types(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let mut consumed = HashSet::new();
    let Some(types_ordinal) = field_ordinal_by_key(target.as_ref(), "physics types") else {
        return consumed;
    };
    // A source that already has `physics types` is the modern layout; the ordinary
    // struct match handles it.
    if field_by_key(source, "physics types").is_some() {
        return consumed;
    }
    let Some(type_field) = field_by_key(source, "type") else {
        return consumed;
    };
    let type_name = match type_field.value() {
        Some(TagFieldData::CharEnum { name, .. })
        | Some(TagFieldData::ShortEnum { name, .. })
        | Some(TagFieldData::LongEnum { name, .. }) => name,
        _ => None,
    };
    let Some(type_name) = type_name else {
        record_unsupported(
            context,
            "physics types".to_owned(),
            "Source vehicle type has no name, so its physics block could not be chosen".to_owned(),
        );
        return consumed;
    };
    // `human plane` -> `type-human_plane`. The enum option names and the block
    // names are the same words, so no lookup table is needed — and a type the
    // target dropped simply finds no block.
    let block_key = format!("type-{}", type_name.trim().to_ascii_lowercase().replace(' ', "_"));
    // Fields the target root has under the same name already take the
    // source's value through the main match. Filling a physics block's
    // namesake too converts the wrong field: H2's vehicle `flags` would land in
    // the ghost's one-bit `flags` and report every vehicle bit as lost.
    let at_root: HashSet<String> = target
        .as_ref()
        .fields()
        .map(|field| clean_field_key(field.name()))
        .filter(|key| key != "physics types")
        .collect();

    let Some(mut types_field) = target.field_at_mut(types_ordinal) else {
        return consumed;
    };
    let Some(mut types_struct) = types_field.as_struct_mut() else {
        return consumed;
    };
    let Some(block_ordinal) = field_ordinal_by_key(types_struct.as_ref(), &block_key) else {
        record_unsupported(
            context,
            format!("physics types/{block_key}"),
            format!(
                "{} has no {block_key} physics block, so this vehicle's physics \
                 values have no destination and need reauthoring",
                context.target_game
            ),
        );
        return consumed;
    };
    let Some(mut block_field) = types_struct.field_at_mut(block_ordinal) else {
        return consumed;
    };
    let Some(mut block) = block_field.as_block_mut() else {
        return consumed;
    };
    // Exactly one element: the schema's instruction is to define one block.
    if block.is_empty() {
        block.add_element();
    }
    let Some(mut element) = block.element_mut(0) else {
        return consumed;
    };
    let path = format!("physics types/{block_key}[0]");
    fill_nested_target_from_flat_source(source, &mut element, &path, &at_root, &mut consumed, context);
    // `type` itself is spent selecting the block, not copied.
    consumed.insert("type".to_owned());
    consumed
}

fn convert_effect_looping_sound_layout(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    const LEGACY_GAMES: &[&str] = &["halo3_mcc", "halo3odst_mcc"];
    const BLOCK_GAMES: &[&str] = &["haloreach_mcc", "halo4_mcc", "halo2amp_mcc"];
    if LEGACY_GAMES.contains(&context.source_game) && BLOCK_GAMES.contains(&context.target_game) {
        convert_legacy_effect_looping_sound_to_block(source, target, context)
    } else if BLOCK_GAMES.contains(&context.source_game)
        && LEGACY_GAMES.contains(&context.target_game)
    {
        convert_effect_looping_sound_block_to_legacy(source, target, context)
    } else {
        HashSet::new()
    }
}

fn convert_legacy_effect_looping_sound_to_block(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_sound) = field_by_key(source, "looping sound") else {
        return HashSet::new();
    };
    let Some(target_ordinal) = field_ordinal_by_key(target.as_ref(), "looping sounds") else {
        return HashSet::new();
    };
    let has_sound = matches!(
        source_sound.value(),
        Some(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((_, ref path)),
        })) if !path.is_empty() && !path.eq_ignore_ascii_case("none")
    );
    let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
        return HashSet::new();
    };
    let Some(mut target_block) = target_field.as_block_mut() else {
        return HashSet::new();
    };
    target_block.clear();
    if has_sound {
        let index = target_block.add_element();
        if let Some(mut element) = target_block.element_mut(index) {
            for key in ["looping sound", "location", "bind scale to event"] {
                let (Some(source_field), Some(target_ordinal)) = (
                    field_by_key(source, key),
                    field_ordinal_by_key(element.as_ref(), key),
                ) else {
                    continue;
                };
                if let Some(target_field) = element.field_at_mut(target_ordinal) {
                    // The flat source's own path: issue paths are source paths.
                    convert_field(source_field, target_field, key, false, context);
                }
            }
        }
    }
    HashSet::from([
        "looping sound".to_owned(),
        "location".to_owned(),
        "bind scale to event".to_owned(),
    ])
}

fn convert_effect_looping_sound_block_to_legacy(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_block) =
        field_by_key(source, "looping sounds").and_then(|field| field.as_block())
    else {
        return HashSet::new();
    };
    if let Some(element) = source_block.element(0) {
        for key in ["looping sound", "location", "bind scale to event"] {
            let (Some(source_field), Some(target_ordinal)) = (
                field_by_key(element, key),
                field_ordinal_by_key(target.as_ref(), key),
            ) else {
                continue;
            };
            if let Some(target_field) = target.field_at_mut(target_ordinal) {
                // Where the value sat in the source's block: issue paths are
                // source paths.
                convert_field(
                    source_field,
                    target_field,
                    &format!("looping sounds[0]/{key}"),
                    false,
                    context,
                );
            }
        }
    }
    if source_block.len() > 1 {
        record_unsupported(
            context,
            "looping sounds".to_owned(),
            format!(
                "Legacy target supports one looping sound but source has {}",
                source_block.len()
            ),
        );
    }
    HashSet::from(["looping sounds".to_owned()])
}

/// Reach-family animation entries moved the H3 inline payload into a
/// single-element `shared animation data` block. This is a structural move,
/// not a rename, so map the compatible source fields into that nested element
/// without reporting the already-copied entry metadata as unmatched.
fn convert_local_animation_payload(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let mut transferred = HashSet::new();
    let payload_ordinal = target
        .as_ref()
        .fields()
        .enumerate()
        .find(|(_, field)| {
            field.field_type() == TagFieldType::Block
                && clean_field_key(field.name()).starts_with("shared animation data")
        })
        .map(|(ordinal, _)| ordinal);
    let Some(payload_ordinal) = payload_ordinal else {
        return transferred;
    };
    let Some(mut payload_field) = target.field_at_mut(payload_ordinal) else {
        return transferred;
    };
    let Some(mut payload_block) = payload_field.as_block_mut() else {
        return transferred;
    };
    payload_block.clear();
    let payload_index = payload_block.add_element();
    let Some(mut payload) = payload_block.element_mut(payload_index) else {
        return transferred;
    };
    let target_guid = payload.as_ref().definition().guid();
    let target_struct_name = payload.as_ref().definition().name().to_owned();
    let target_fields = payload
        .as_ref()
        .fields()
        .enumerate()
        .map(|(ordinal, field)| TargetFieldInfo {
            ordinal,
            name: field.name().to_owned(),
            key: clean_field_key(field.name()),
            field_type: field.field_type(),
        })
        .collect::<Vec<_>>();
    let mut used = vec![false; target_fields.len()];
    let source_guid = source.definition().guid();
    let source_struct_name = source.definition().name().to_owned();
    let pair = StructPair {
        source_guid,
        target_guid,
        source_name: &source_struct_name,
        target_name: &target_struct_name,
        same_guid: source_guid == target_guid && source_guid != [0u8; 16],
    };
    for source_field in source.fields() {
        let key = clean_field_key(source_field.name());
        let matched = target_fields.iter().enumerate().find(|(index, candidate)| {
            !used[*index] && fields_pair(context, &pair, source_field, &key, candidate)
        });
        let Some((target_index, target_info)) = matched else {
            continue;
        };
        used[target_index] = true;
        transferred.insert(key.clone());
        if key != target_info.key {
            context.report.mapped_aliases += 1;
        }
        if let Some(target_field) = payload.field_at_mut(target_info.ordinal) {
            // Reported at the source's own path (issue paths are source
            // paths), and two all-zero classic GUIDs are no proof of one
            // struct, as `convert_struct` holds too.
            convert_field(source_field, target_field, &join_path(path, &key), pair.same_guid, context);
        }
    }
    transferred
}

fn is_reportable_target_default(field_type: TagFieldType) -> bool {
    !matches!(
        field_type,
        TagFieldType::Terminator
            | TagFieldType::Explanation
            | TagFieldType::Pad
            | TagFieldType::UselessPad
            | TagFieldType::Skip
            | TagFieldType::Custom
            | TagFieldType::ApiInterop
            | TagFieldType::PageableResource
    )
}

fn record_unmatched_field_values(
    field: TagField<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    if !field_has_meaningful_value(field) {
        return;
    }
    // A built or classic layout has its `!` markers stripped from the names,
    // so the schema's own table is asked as well; the name test still covers
    // a kit-authored layout that kept them.
    let key = clean_field_key(field.name());
    let engine_managed = field.name().contains('!')
        || key.starts_with("runtime ")
        || context
            .source_field_aliases
            .is_engine_managed(&struct_definition_key(field.parent_definition()), &key);
    if engine_managed {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: path.to_owned(),
            message: "Engine-managed source value was reset for the target engine".to_owned(),
        });
        return;
    }
    match field.field_type() {
        TagFieldType::Struct => {
            if let Some(structure) = field.as_struct() {
                for child in structure.fields() {
                    let key = clean_field_key(child.name());
                    let child_path = join_path(
                        path,
                        if key.is_empty() {
                            child.type_name()
                        } else {
                            &key
                        },
                    );
                    record_unmatched_field_values(child, &child_path, context);
                }
            }
        }
        TagFieldType::Block => {
            if let Some(block) = field.as_block() {
                for (index, element) in block.iter().enumerate() {
                    for child in element.fields() {
                        let key = clean_field_key(child.name());
                        let child_path = join_path(
                            &format!("{path}[{index}]"),
                            if key.is_empty() {
                                child.type_name()
                            } else {
                                &key
                            },
                        );
                        record_unmatched_field_values(child, &child_path, context);
                    }
                }
            }
        }
        TagFieldType::Array => {
            if let Some(array) = field.as_array() {
                for (index, element) in array.iter().enumerate() {
                    for child in element.fields() {
                        let key = clean_field_key(child.name());
                        let child_path = join_path(
                            &format!("{path}[{index}]"),
                            if key.is_empty() {
                                child.type_name()
                            } else {
                                &key
                            },
                        );
                        record_unmatched_field_values(child, &child_path, context);
                    }
                }
            }
        }
        _ => {
            // A non-null resource with nowhere to go is left behind as surely as
            // one whose copy failed, and the safety check reads only this list.
            if field.field_type() == TagFieldType::PageableResource {
                context.resources_left_behind.push(path.to_owned());
            }
            record_unsupported(
                context,
                path.to_owned(),
                format!("No compatible target field for {}", field.type_name()),
            );
        }
    }
}

fn field_names_match(left: &str, right: &str) -> bool {
    let left_key = clean_field_key(left);
    let right_key = clean_field_key(right);
    if left_key == right_key {
        return true;
    }
    if left_key.is_empty() || right_key.is_empty() {
        return false;
    }
    // `|ABCDCC` and similar suffixes are editor presentation/order metadata,
    // not alternate field names. Including them made unrelated blocks with
    // the same suffix appear compatible.
    let aliases =
        |name: &str| option_name_aliases(name.split(['#', ':', '|']).next().unwrap_or(name));
    let left = aliases(left);
    let right = aliases(right);
    left.iter()
        .any(|left| right.iter().any(|right| left == right))
}

fn compatible_field_shapes(source: TagFieldType, target: TagFieldType) -> bool {
    source == target
        || (is_integer_type(source) && is_integer_type(target))
        || (is_real_scalar(source) && is_real_scalar(target))
        || (is_enum_type(source) && is_enum_type(target))
        || (is_flags_type(source) && is_flags_type(target))
        || (is_string_type(source) && is_string_type(target))
        || (is_string_id_type(source) && is_string_id_type(target))
}

/// Whether a `mapping_function` curve is being matched across its two spellings.
///
/// Halo 2 and earlier hold the serialized curve in `block 'data' byte_block`;
/// Halo 3 onward hold it in `data 'data' function_definition_data`. The field name
/// is `data` on both sides, so the pair is unambiguous — but the *shapes* are a
/// block and a blob, which every ordinary shape rule rejects. Without this the
/// matcher never proposes the pair and [`convert_function_mapping`] never gets a
/// chance to look at it.
///
/// Deliberately permissive about what the block contains: this only decides
/// whether the pair is worth *offering*. `convert_function_mapping` still checks
/// that the target really is function data, that the block really is one byte
/// wide, and that the bytes parse as a function before writing anything.
fn compatible_function_curve_field(
    source_key: &str,
    target_key: &str,
    source: TagFieldType,
    target: TagFieldType,
) -> bool {
    source_key == "data"
        && target_key == "data"
        && matches!(
            (source, target),
            (TagFieldType::Block, TagFieldType::Data) | (TagFieldType::Data, TagFieldType::Block)
        )
}

fn compatible_semantic_field(
    group: &str,
    field: &str,
    source: TagFieldType,
    target: TagFieldType,
) -> bool {
    group.eq_ignore_ascii_case("lens_flare")
        && clean_field_key(field) == "occlusion inner radius scale"
        && ((is_enum_type(source) && target == TagFieldType::Real)
            || (source == TagFieldType::Real && is_enum_type(target)))
}

fn convert_lens_flare_occlusion_scale(
    source: TagField<'_>,
    target: &mut TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    if !context.group_name.eq_ignore_ascii_case("lens_flare")
        || clean_field_key(path.split('/').next_back().unwrap_or(path))
            != "occlusion inner radius scale"
    {
        return false;
    }

    const SCALES: [(&str, f32); 7] = [
        ("none", 0.0),
        ("1/2", 0.5),
        ("1/4", 0.25),
        ("1/8", 0.125),
        ("1/16", 0.0625),
        ("1/32", 0.03125),
        ("1/64", 0.015625),
    ];
    if is_enum_type(source.field_type()) && target.as_ref().field_type() == TagFieldType::Real {
        let name = match source.value() {
            Some(TagFieldData::CharEnum { name, .. })
            | Some(TagFieldData::ShortEnum { name, .. })
            | Some(TagFieldData::LongEnum { name, .. }) => name,
            _ => None,
        };
        let Some((_, scale)) = name.as_deref().and_then(|name| {
            SCALES
                .iter()
                .find(|(candidate, _)| option_names_match(candidate, name))
        }) else {
            if field_has_meaningful_value(source) {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Unresolved lens-flare occlusion scale enum".to_owned(),
                );
            }
            return true;
        };
        set_converted(target, TagFieldData::Real(*scale), path, false, context);
        return true;
    }

    if source.field_type() == TagFieldType::Real && is_enum_type(target.as_ref().field_type()) {
        let Some(TagFieldData::Real(scale)) = source.value() else {
            return true;
        };
        let Some((name, _)) = SCALES
            .iter()
            .find(|(_, candidate)| (scale - *candidate).abs() <= f32::EPSILON)
        else {
            if scale != 0.0 {
                record_unsupported(
                    context,
                    path.to_owned(),
                    format!("Legacy lens-flare schema cannot represent occlusion scale {scale}"),
                );
            }
            return true;
        };
        // The option is found by name in the target's own list: the position
        // in the table above is only this function's ordering, not the
        // schema's.
        let Some(TagOptions::Enum { names, .. }) = target.as_ref().options() else {
            return true;
        };
        let Some((index, _)) = enum_option_index(&names, name, |_| false) else {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target enum has no {name:?} occlusion scale option"),
            );
            return true;
        };
        let target_name = names.get(index).map(|option| (*option).to_owned());
        let value = match target.as_ref().field_type() {
            TagFieldType::CharEnum => TagFieldData::CharEnum {
                value: index as i8,
                name: target_name,
            },
            TagFieldType::ShortEnum => TagFieldData::ShortEnum {
                value: index as i16,
                name: target_name,
            },
            TagFieldType::LongEnum => TagFieldData::LongEnum {
                value: index as i32,
                name: target_name,
            },
            _ => return false,
        };
        set_converted(target, value, path, false, context);
        return true;
    }
    false
}

fn convert_field(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    same_struct_guid: bool,
    context: &mut ConversionContext<'_>,
) {
    let source_type = source.field_type();
    let target_type = target.as_ref().field_type();
    if convert_lens_flare_occlusion_scale(source, &mut target, path, context) {
        return;
    }
    if convert_function_mapping(source, &mut target, path, context) {
        return;
    }
    match source_type {
        TagFieldType::Struct => {
            let (Some(source_struct), Some(target_struct)) =
                (source.as_struct(), target.as_struct_mut())
            else {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Missing nested struct data".to_owned(),
                );
                return;
            };
            convert_struct(source_struct, target_struct, path, false, context);
        }
        TagFieldType::Block => {
            let (Some(source_block), Some(mut target_block)) =
                (source.as_block(), target.as_block_mut())
            else {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Missing tag block data".to_owned(),
                );
                return;
            };
            target_block.clear();
            let maximum = target_block.definition().max_count() as usize;
            let count = source_block.len().min(maximum);
            for index in 0..count {
                let target_index = target_block.add_element();
                if let (Some(source_element), Some(target_element)) = (
                    source_block.element(index),
                    target_block.element_mut(target_index),
                ) {
                    convert_struct(
                        source_element,
                        target_element,
                        &format!("{path}[{index}]"),
                        false,
                        context,
                    );
                }
            }
            if source_block.len() > count {
                let omitted = source_block.len() - count;
                context.report.truncated += omitted;
                context.report.issues.push(ConversionIssue {
                    kind: ConversionIssueKind::Truncated,
                    path: path.to_owned(),
                    message: format!("Target block limit omitted {omitted} element(s)"),
                });
            }
        }
        TagFieldType::Array => {
            let (Some(source_array), Some(mut target_array)) =
                (source.as_array(), target.as_array_mut())
            else {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Missing fixed-array data".to_owned(),
                );
                return;
            };
            let count = source_array.len().min(target_array.len());
            for index in 0..count {
                if let (Some(source_element), Some(target_element)) =
                    (source_array.element(index), target_array.element_mut(index))
                {
                    convert_struct(
                        source_element,
                        target_element,
                        &format!("{path}[{index}]"),
                        false,
                        context,
                    );
                }
            }
            if source_array.len() > count {
                let omitted = source_array.len() - count;
                context.report.truncated += omitted;
                context.report.issues.push(ConversionIssue {
                    kind: ConversionIssueKind::Truncated,
                    path: path.to_owned(),
                    message: format!("Target array omitted {omitted} element(s)"),
                });
            }
        }
        TagFieldType::PageableResource => {
            transfer_resource(source, &mut target, path, context);
        }
        TagFieldType::ApiInterop => {
            if field_has_meaningful_value(source) {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "API interop runtime data is not transferred".to_owned(),
                );
            }
        }
        TagFieldType::TagReference => convert_reference(source, target, path, context),
        TagFieldType::CharEnum | TagFieldType::ShortEnum | TagFieldType::LongEnum => {
            convert_enum(source, target, path, context)
        }
        TagFieldType::ByteFlags | TagFieldType::WordFlags | TagFieldType::LongFlags => {
            convert_flags(source, target, path, context)
        }
        TagFieldType::StringId | TagFieldType::OldStringId => {
            let Some(value) = source.value() else { return };
            let string = match value {
                TagFieldData::StringId(value) | TagFieldData::OldStringId(value) => value.string,
                _ => return,
            };
            let value = if target_type == TagFieldType::StringId {
                TagFieldData::StringId(StringIdData { string })
            } else {
                TagFieldData::OldStringId(StringIdData { string })
            };
            set_converted(
                &mut target,
                value,
                path,
                source_type == target_type,
                context,
            );
        }
        TagFieldType::String | TagFieldType::LongString => {
            let Some(value) = source.value() else { return };
            let string = match value {
                TagFieldData::String(value) | TagFieldData::LongString(value) => value,
                _ => return,
            };
            let limit = if target_type == TagFieldType::String {
                31
            } else {
                255
            };
            if string.len() > limit {
                record_unsupported(
                    context,
                    path.to_owned(),
                    format!(
                        "String is {} bytes but target limit is {limit}",
                        string.len()
                    ),
                );
                return;
            }
            let value = if target_type == TagFieldType::String {
                TagFieldData::String(string)
            } else {
                TagFieldData::LongString(string)
            };
            set_converted(
                &mut target,
                value,
                path,
                source_type == target_type,
                context,
            );
        }
        TagFieldType::Data | TagFieldType::Custom => {
            // A third identity key, for the blob that *is* the tag.
            //
            // The struct GUID and wire congruence both describe the enclosing
            // struct, and neither holds for a Halo 1 bitmap against a Halo 2 one:
            // Halo 1 groups its root into `processing`/`color plate` sub-structs
            // where Halo 2 flattens them, so the roots differ in size and field
            // count. But the schema's own name for what a blob holds is exactly
            // the claim needed here: these two fields hold the same kind of
            // payload. Where the two games name it the same that is enough; where
            // they differ (Halo 1's `processed_pixel_data_data` is Halo 2's
            // `bitmap_pixel_data`) a reviewed `payload_aliases` entry says so.
            //
            // Measured before relying on it: Halo 1's per-bitmap `format_enum` and
            // Halo 2's `format_enum_2` agree entry-for-entry for indices 0..=16
            // (A8 through DXT5), and the enum is carried by *name*, so Halo 1's
            // `P8` at 17 lands on Halo 2's `p8` at 18 rather than on `p8-bump`.
            // The bytes therefore mean the same thing on both sides. Halo 1's
            // `BC7` has no Halo 2 option and is reported by the enum conversion.
            let same_payload_kind = source_type == target_type
                && source
                    .data_definition_name()
                    .zip(target.as_ref().data_definition_name())
                    .is_some_and(|(source_name, target_name)| {
                        source_name == target_name
                            || context.mapping_catalog.payload_alias_allows(
                                context.group_name,
                                context.source_game,
                                context.target_game,
                                source_name,
                                target_name,
                            )
                    });
            if (!same_struct_guid && !same_payload_kind) || source_type != target_type {
                if field_has_meaningful_value(source) {
                    record_unsupported(
                        context,
                        path.to_owned(),
                        "Opaque bytes require an identical struct GUID and field type".to_owned(),
                    );
                    // A `data` blob is usually not one field among many — it is
                    // what the tag *is*. A bitmap's `processed pixel data`, a
                    // sound's samples, a mesh's `vertices`. Leaving one behind
                    // produces a tag whose metadata promises bytes that are not
                    // there, which reads past the end and crashes the editing kit
                    // rather than merely failing to open. Record it so the write
                    // refuses.
                    //
                    // Unless the target marks the field `*`. That is the schema's
                    // own "the editor owns this, not the author" marker, and the
                    // one blob in the corpus that carries it — an animation
                    // graph's `last import results*`, the log `tool` writes and
                    // overwrites on the next import — is exactly the kind of
                    // bookkeeping a conversion has no business refusing over.
                    let editor_owned = context.target_field_aliases.is_editor_owned(
                        &struct_definition_key(target.as_ref().parent_definition()),
                        &clean_field_key(target.as_ref().name()),
                    ) || context.source_field_aliases.is_editor_owned(
                        &struct_definition_key(source.parent_definition()),
                        &clean_field_key(source.name()),
                    );
                    if source_type == TagFieldType::Data && !editor_owned {
                        context.payloads_left_behind.push(path.to_owned());
                    }
                }
                return;
            }
            if let Some(value) = source.value() {
                set_converted(&mut target, value, path, true, context);
            }
        }
        _ if is_integer_type(source_type) && is_integer_type(target_type) => {
            convert_integer(source, target, path, context)
        }
        _ if is_real_scalar(source_type) && is_real_scalar(target_type) => {
            let Some(value) = source.value().as_ref().and_then(real_value) else {
                return;
            };
            // A NaN or an infinity is not a number an author typed, and writing one
            // into the target is worse than keeping the template's default — the
            // destination game's own tools have to read it, and a non-finite float
            // is how a tag becomes one that will not open. Halo 2 stamps junk into
            // the unused `object` collision-damage slots, and a shipped H2
            // projectile carries a NaN `material responses[0]/angular noise` that
            // this converter copied straight through into Halo 3.
            //
            // Scoped to real scalars because that is what was measured; bounds and
            // vectors travel through the same-type copy below and are not guarded.
            if !value.is_finite() {
                context.report.issues.push(ConversionIssue {
                    kind: ConversionIssueKind::Warning,
                    path: path.to_owned(),
                    message: format!(
                        "Source value is not a finite number ({value}), so the target \
                         keeps its default"
                    ),
                });
                return;
            }
            let target_key = clean_field_key(target.as_ref().name());
            let value = match real_scalar_unit_change(
                source_type,
                context.source_field_aliases.unit_of(&clean_field_key(source.name())),
                target_type,
                context.target_field_aliases.unit_of(&target_key),
            ) {
                RealUnitChange::Copy => value,
                RealUnitChange::RadiansToDegrees => value.to_degrees(),
                RealUnitChange::DegreesToRadians => value.to_radians(),
            };
            let converted = real_field_value(target_type, value);
            set_converted(
                &mut target,
                converted,
                path,
                source_type == target_type,
                context,
            );
        }
        _ if source_type == target_type => {
            if let Some(value) = source.value() {
                set_converted(&mut target, value, path, true, context);
            }
        }
        _ => {
            if field_has_meaningful_value(source) {
                record_unsupported(
                    context,
                    path.to_owned(),
                    format!("Cannot convert {source_type:?} to {target_type:?}"),
                );
            }
        }
    }
}

fn convert_reference(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let Some(TagFieldData::TagReference(reference)) = source.value() else {
        return;
    };
    let Some((source_group, name)) = reference.group_tag_and_name else {
        return;
    };
    // A null reference (no path) loses nothing when its group has no home: a
    // classic tag's nulls carry group -1, and a Halo 2 null keeps a group the
    // target may not have.
    let Some(group_name) = context.source_groups.by_tag.get(&source_group) else {
        if !name.is_empty() {
            record_unsupported(
                context,
                path.to_owned(),
                format!(
                    "Source reference group {} is unknown",
                    format_group_tag(source_group)
                ),
            );
        }
        return;
    };
    let Some((target_group, _)) = resolve_target_group(
        group_name,
        context.target_groups,
        context.mapping_catalog,
        context.source_game,
        context.target_game,
    ) else {
        if !name.is_empty() {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target profile has no {group_name} reference group"),
            );
        }
        return;
    };
    // The target field may not accept that class at all: a Halo 2 attachment
    // can point at a contrail, a Halo 3 one cannot. Written anyway, the tag
    // holds a reference its own tools reject, and the conversion counted it
    // clean. A group accepted through its parent (an `obje` field holding a
    // `bipd`) is still accepted.
    let struct_key = struct_definition_key(target.as_ref().parent_definition());
    let field_key = clean_field_key(target.as_ref().name());
    let target_aliases = context.target_field_aliases;
    if let Some(allowed) = target_aliases
        .allowed_reference_groups(&struct_key, &field_key)
        .filter(|allowed| !allowed.is_empty())
    {
        let lineage = group_lineage(
            context.definitions_root,
            context.target_game,
            context.target_groups,
            target_group,
        );
        if !lineage.iter().any(|group| allowed.contains(group)) {
            let accepted =
                allowed.iter().map(|group| format_group_tag(*group)).collect::<Vec<_>>().join(", ");
            record_unsupported(
                context,
                path.to_owned(),
                format!(
                    "The {} reference to {name} was dropped: this field in {} accepts only {accepted}",
                    format_group_tag(target_group),
                    context.target_game
                ),
            );
            return;
        }
    }
    set_converted(
        &mut target,
        TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((target_group, name)),
        }),
        path,
        source_group == target_group,
        context,
    );
}

/// The bytes of a `mapping_function` held as a block of one-byte elements.
///
/// Halo 2 and earlier spell a function curve out as `block 'data' byte_block`,
/// one element per byte; Halo 3 onward store the same serialized
/// `c_function_definition` in a single `data 'data' function_definition_data`
/// field. Same name, same content, different container — so an ordinary
/// field-shape match rejects the pair and the whole curve is lost. One real Halo 2
/// `effect` carries 1,180 bytes of curve this way, which is why an effect arrived
/// in Halo 3 with 544 of its numbers sitting at zero.
fn function_bytes_from_block(block: TagBlock<'_>) -> Option<Vec<u8>> {
    // One byte per element, as the data side's check requires of a target
    // block: a wider integer block is not a byte stream, and taking each
    // value's low byte would truncate it before the parse check.
    if block.definition().struct_definition().size() != 1 {
        return None;
    }
    let mut bytes = Vec::with_capacity(block.len());
    for element in block.iter() {
        let mut fields = element.fields().filter(|field| field.value().is_some());
        let only = fields.next()?;
        if fields.next().is_some() {
            // More than one value per element means this is not a byte block.
            return None;
        }
        // The low byte: a signed `char` element holding -1 is the byte 0xFF,
        // and the width check above makes that lossless.
        bytes.push(u8::try_from(only.value()?.integer()? & 0xff).ok()?);
    }
    Some(bytes)
}

/// The byte offset at which Halo 3 inserted `compact_size` into the
/// `c_function_definition` header.
///
/// A Halo 3 header is 32 bytes: `function_type | flags | color_graph_type | pad`,
/// then 16 bytes of clamp range (or four packed colors), then
/// `exclusion_min`/`exclusion_max`, then a 4-byte `compact_size` giving the length
/// of the per-type compact block that follows. Halo 2 stores the same fields in
/// the same order but stops at 28 bytes — it has no `compact_size`, because the
/// enclosing byte block's own element count already gives the total length.
const FUNCTION_COMPACT_SIZE_OFFSET: usize = 28;

/// Move a serialized `c_function_definition` between the Halo 2 and Halo 3 header
/// layouts.
///
/// Halo 3 gained a 4-byte `compact_size` at [`FUNCTION_COMPACT_SIZE_OFFSET`]; the
/// bytes on either side of it are unchanged. So promoting is "splice the length
/// in" and demoting is "cut it out" — no reinterpretation of any field.
///
/// This is what a real Halo 2 effect needs: all 30 of one effect's emitter curves
/// are 28-byte headers describing constant functions, and without the splice every
/// one is rejected as too short and the emitter loses its authored value.
/// Which header layout a curve is written in cannot be told from its length — a
/// 36-byte legacy curve (28-byte header plus 8 bytes of compact data) is the same
/// size as a 36-byte modern one. The *container* settles it: a block of bytes is
/// always the legacy spelling and a `data` blob always the modern one, because no
/// game uses both.
fn retarget_function_bytes(
    bytes: &[u8],
    source_is_modern: bool,
    target_is_modern: bool,
) -> Option<Vec<u8>> {
    if source_is_modern == target_is_modern {
        return Some(bytes.to_vec());
    }
    if target_is_modern {
        if bytes.len() < FUNCTION_COMPACT_SIZE_OFFSET {
            return None;
        }
        let compact = bytes.len() - FUNCTION_COMPACT_SIZE_OFFSET;
        let mut out = Vec::with_capacity(bytes.len() + 4);
        out.extend_from_slice(&bytes[..FUNCTION_COMPACT_SIZE_OFFSET]);
        out.extend_from_slice(&u32::try_from(compact).ok()?.to_le_bytes());
        out.extend_from_slice(&bytes[FUNCTION_COMPACT_SIZE_OFFSET..]);
        Some(out)
    } else {
        if bytes.len() < FUNCTION_COMPACT_SIZE_OFFSET + 4 {
            return None;
        }
        let mut out = Vec::with_capacity(bytes.len() - 4);
        out.extend_from_slice(&bytes[..FUNCTION_COMPACT_SIZE_OFFSET]);
        out.extend_from_slice(&bytes[FUNCTION_COMPACT_SIZE_OFFSET + 4..]);
        Some(out)
    }
}

/// Whether a curve crossing between the two spellings decodes, asked of its
/// modern (data blob) side: `retargeted` when the target is the blob, the
/// `source` bytes when the target is the legacy byte block.
fn function_curve_parses(source: &[u8], retargeted: &[u8], target_is_data: bool) -> bool {
    let modern = if target_is_data { retargeted } else { source };
    crate::TagFunction::parse(modern).is_ok()
}

/// Carry a function curve between the block-of-bytes and data-blob spellings.
///
/// Returns `true` when the pair was recognised and handled, so the caller stops.
/// The bytes are only moved when they parse as a `c_function_definition` on the
/// way out — [`TagFunction::parse`] is the engine's own decoder, so a format the
/// target generation could not read is reported rather than written. That check
/// is the whole safety argument for copying these bytes verbatim.
fn convert_function_mapping(
    source: TagField<'_>,
    target: &mut TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    let source_type = source.field_type();
    let target_type = target.as_ref().field_type();
    let bytes = match (source_type, target_type) {
        (TagFieldType::Block, TagFieldType::Data) => {
            if !target.as_ref().is_function_data() {
                return false;
            }
            let Some(block) = source.as_block() else {
                return false;
            };
            match function_bytes_from_block(block) {
                Some(bytes) => bytes,
                None => return false,
            }
        }
        (TagFieldType::Data, TagFieldType::Block) => {
            if !source.is_function_data() {
                return false;
            }
            // Only claim the pair if the target really is a byte block. An empty
            // block cannot prove it, so require a definition of width one.
            let Some(target_block) = target.as_block_mut() else {
                return false;
            };
            if target_block.definition().struct_definition().size() != 1 {
                return false;
            }
            source.as_data().unwrap_or_default().to_vec()
        }
        _ => return false,
    };

    if bytes.is_empty() {
        // Nothing authored. Leaving the target's default alone is correct.
        return true;
    }
    // A data blob is the modern spelling and a byte block the legacy one, so the
    // target's own shape says which header layout it wants.
    let source_len = bytes.len();
    let source_bytes = bytes;
    let Some(bytes) = retarget_function_bytes(
        &source_bytes,
        source_type == TagFieldType::Data,
        target_type == TagFieldType::Data,
    ) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("{source_len} bytes is too short to be a function definition"),
        );
        return true;
    };
    // The engine's own decoder is the arbiter. A curve that will not parse is
    // reported rather than written, because a malformed function is worse for the
    // target game's tools than an unset one.
    //
    // It decodes the modern spelling, so it is handed whichever side of the
    // pair is the data blob: the bytes just built when the target is one, the
    // source's own when the target is a byte block. The demoted bytes have the
    // legacy header, which the blob decoder misreads -- a constant or identity
    // curve is 28 bytes there and was refused as too short.
    if !function_curve_parses(&source_bytes, &bytes, target_type == TagFieldType::Data) {
        record_unsupported(
            context,
            path.to_owned(),
            format!(
                "{source_len} bytes of function curve did not parse as a function \
                 definition, so they were not carried across"
            ),
        );
        return true;
    }

    if target_type == TagFieldType::Data {
        set_converted(target, TagFieldData::Data(bytes), path, false, context);
        return true;
    }

    let Some(mut block) = target.as_block_mut() else {
        return true;
    };
    block.clear();
    // Adding elements does not enforce the schema's cap, so a curve longer
    // than the legacy byte block may hold is refused here; cut short it would
    // be a malformed function.
    let maximum = block.definition().max_count() as usize;
    if bytes.len() > maximum {
        record_unsupported(
            context,
            path.to_owned(),
            format!(
                "{} bytes of function curve exceed the target block's limit of {maximum}, so \
                 they were not carried across",
                bytes.len()
            ),
        );
        return true;
    }
    for (index, byte) in bytes.iter().enumerate() {
        let element_index = block.add_element();
        // A byte that cannot be written leaves the curve corrupt, so it is a
        // failure and the block is cleared, never a skipped element left at 0
        // or a block left half filled.
        let written = match block.element_mut(element_index) {
            None => Err("Could not grow the target function block".to_owned()),
            Some(mut element) => match element.field_at_mut(0) {
                Some(mut field) => {
                    let field_type = field.as_ref().field_type();
                    if function_byte_value(field_type, *byte).is_none_or(|value| field.set(value).is_err()) {
                        Err(format!("Could not write function byte {index}"))
                    } else {
                        Ok(())
                    }
                }
                None => Err(format!("Could not write function byte {index}")),
            },
        };
        if let Err(message) = written {
            block.clear();
            record_unsupported(context, path.to_owned(), message);
            return true;
        }
    }
    context.report.copied_exact += 1;
    true
}

/// One byte of a serialized function curve as the value of a byte-block
/// element of `field_type`: the same eight bits, whatever the element's
/// signedness. Halo 2's byte block is a *signed* `char_integer`, so a value
/// conversion (`i8::try_from(200)`) fails for every byte from 128 up -- the
/// float `1.0` alone is `00 00 80 3F` -- and those elements were left at 0.
fn function_byte_value(field_type: TagFieldType, byte: u8) -> Option<TagFieldData> {
    Some(match field_type {
        TagFieldType::CharInteger => TagFieldData::CharInteger(byte as i8),
        TagFieldType::ByteInteger => TagFieldData::ByteInteger(byte),
        other => integer_field_value(other, i128::from(byte))?,
    })
}

fn convert_enum(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let source_name = match source.value() {
        Some(TagFieldData::CharEnum { name, .. })
        | Some(TagFieldData::ShortEnum { name, .. })
        | Some(TagFieldData::LongEnum { name, .. }) => name,
        _ => None,
    };
    let Some(source_name) = source_name else {
        if field_has_meaningful_value(source) {
            record_unsupported(
                context,
                path.to_owned(),
                "Unresolved source enum value".to_owned(),
            );
        }
        return;
    };
    let Some(TagOptions::Enum { names, .. }) = target.as_ref().options() else {
        return;
    };
    let found = enum_option_index(&names, &source_name, |name| {
        context.mapping_catalog.option_names_match(
            context.group_name,
            path,
            context.source_game,
            context.target_game,
            &source_name,
            name,
        )
    });
    let Some((index, mapped_by_catalog)) = found else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Target enum has no {source_name:?} option"),
        );
        return;
    };
    if mapped_by_catalog {
        context.report.mapped_aliases += 1;
    }
    // The target's own spelling of the option, as reading the saved tag back
    // would give it: a loose or catalog match spells it differently from the
    // source, and a draft is shown before it is saved.
    let target_name = names.get(index).map(|name| (*name).to_owned());
    let value = match target.as_ref().field_type() {
        TagFieldType::CharEnum => TagFieldData::CharEnum {
            value: index as i8,
            name: target_name,
        },
        TagFieldType::ShortEnum => TagFieldData::ShortEnum {
            value: index as i16,
            name: target_name,
        },
        TagFieldType::LongEnum => TagFieldData::LongEnum {
            value: index as i32,
            name: target_name,
        },
        _ => return,
    };
    set_converted(&mut target, value, path, false, context);
}

/// The target enum option a source option goes to, and whether the catalog
/// said so: the exact name first, then the catalog, then the loose match.
/// The loose match drops dashes, so on its own a model region's sort order
/// `1` took the first of `-1` and `1`, which is `-1`. The catalog comes
/// before it because a reviewed rule must not lose to a loose hit on an
/// earlier option's `{alias}`: Halo 3's `xRGB (gamma about 2.0){SRGB (gamma
/// 2.2)}` would otherwise take Reach's `sRGB (gamma 2.2)` ahead of the rule
/// that sends it to `sRGB`.
fn enum_option_index(
    names: &[&str],
    source_name: &str,
    catalog_matches: impl Fn(&str) -> bool,
) -> Option<(usize, bool)> {
    let exact = exact_option_name(source_name);
    names
        .iter()
        .position(|name| exact_option_name(name) == exact)
        .map(|index| (index, false))
        .or_else(|| names.iter().position(|name| catalog_matches(name)).map(|index| (index, true)))
        .or_else(|| {
            names
                .iter()
                .position(|name| option_names_match(name, source_name))
                .map(|index| (index, false))
        })
}

fn convert_flags(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let names = match source.value() {
        Some(TagFieldData::ByteFlags { value, names }) => (value as u64, names),
        Some(TagFieldData::WordFlags { value, names }) => (value as u64, names),
        Some(TagFieldData::LongFlags { value, names }) => (value as u32 as u64, names),
        _ => return,
    };
    record_unnamed_flag_bits(names.0, &names.1, path, context);
    if names.1.is_empty() && names.0 != 0 {
        return;
    }
    let Some(TagOptions::Flags(target_options)) = target.as_ref().options() else {
        return;
    };
    let mut raw = 0u64;
    for (_, source_name) in names.1 {
        // An exact name first, so a heading bit can't take a real one's
        // place (see `exact_option_name`).
        let exact = exact_option_name(&source_name);
        // Then a reviewed catalog rule, then the loose match, in that order
        // for the reason `enum_option_index` gives.
        let found = target_options
            .iter()
            .find(|option| exact_option_name(option.name) == exact)
            .map(|option| (option, false))
            .or_else(|| {
                target_options
                    .iter()
                    .find(|option| {
                        context.mapping_catalog.option_names_match(
                            context.group_name,
                            path,
                            context.source_game,
                            context.target_game,
                            &source_name,
                            option.name,
                        )
                    })
                    .map(|option| (option, true))
            })
            .or_else(|| {
                target_options
                    .iter()
                    .find(|option| option_names_match(option.name, &source_name))
                    .map(|option| (option, false))
            });
        let Some((option, mapped_by_catalog)) = found else {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target flags have no {source_name:?} bit"),
            );
            continue;
        };
        if mapped_by_catalog {
            context.report.mapped_aliases += 1;
        }
        let Some(mask) = flag_mask(option.bit) else {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target flags bit {} for {source_name:?} is past 64 bits", option.bit),
            );
            continue;
        };
        raw |= mask;
    }
    let Some(value) = flags_value(target.as_ref().field_type(), raw, path, context) else {
        return;
    };
    set_converted(&mut target, value, path, false, context);
}

/// The set bits of `value` that no source option names: the reader lists
/// only the bits its string list covers, so these would otherwise vanish
/// from the conversion without a word.
fn unnamed_flag_bits(value: u64, names: &[(u32, String)]) -> Vec<u32> {
    let named = names
        .iter()
        .filter_map(|(bit, _)| flag_mask(*bit))
        .fold(0u64, |mask, bit| mask | bit);
    let unnamed = value & !named;
    (0..64).filter(|bit| unnamed & (1u64 << bit) != 0).collect()
}

/// Record the set source bits with no option name as unsupported at `path`.
fn record_unnamed_flag_bits(
    value: u64,
    names: &[(u32, String)],
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let unnamed = unnamed_flag_bits(value, names);
    if !unnamed.is_empty() {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Set source flag bits {unnamed:?} have no names"),
        );
    }
}

/// The mask for flag bit `bit`, or `None` past 64 bits: a schema is
/// user-editable, and a plain shift there panics in debug and wraps in release.
fn flag_mask(bit: u32) -> Option<u64> {
    1u64.checked_shl(bit)
}

/// A flags field's value with exactly the `raw` bits set. Bits wider than
/// the field are recorded as unsupported at `path` rather than cut off
/// without a word.
fn flags_value(
    field_type: TagFieldType,
    raw: u64,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> Option<TagFieldData> {
    let width = match field_type {
        TagFieldType::ByteFlags => 8,
        TagFieldType::WordFlags => 16,
        TagFieldType::LongFlags => 32,
        _ => return None,
    };
    let dropped = raw >> width;
    if dropped != 0 {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Target flags are {width} bits wide; bits {dropped:#x} above that were dropped"),
        );
    }
    Some(match field_type {
        TagFieldType::ByteFlags => TagFieldData::ByteFlags {
            value: raw as u8,
            names: Vec::new(),
        },
        TagFieldType::WordFlags => TagFieldData::WordFlags {
            value: raw as u16,
            names: Vec::new(),
        },
        TagFieldType::LongFlags => TagFieldData::LongFlags {
            value: raw as u32 as i32,
            names: Vec::new(),
        },
        _ => return None,
    })
}

/// An option name as written, without its markup or comment, for the exact
/// match tried before [`option_names_match`]. The loose match drops dashes and
/// underscores, so a heading bit such as `------ENGAGE------` and the real
/// `engage` bit read the same to it, and whichever came first won: a style's
/// `engage`, `search`, `retreat`, `alert` and `idle` landed on their headings.
fn exact_option_name(name: &str) -> String {
    name.split('#')
        .next()
        .unwrap_or(name)
        .chars()
        .filter(|character| !matches!(character, '*' | '!' | '^'))
        .collect::<String>()
        .trim()
        .to_ascii_lowercase()
}

/// A numbered flags list split across fields, such as a style's
/// `Behaviors1` to `Behaviors7`, on both sides of a conversion.
struct FlagFamily {
    sources: Vec<FlagFamilySource>,
    /// Every target flags field of the stem: its ordinal and key.
    targets: Vec<(usize, String)>,
}

/// One source field of a numbered flags family.
struct FlagFamilySource {
    source: usize,
    /// The target field the plan paired it with, if any, whose bits it tries
    /// first.
    own: Option<usize>,
    key: String,
}

/// A field name's stem when it ends in a number: `behaviors` for `Behaviors7`.
fn numbered_stem(key: &str) -> Option<&str> {
    let stem = key.trim_end_matches(|character: char| character.is_ascii_digit());
    let stem = stem.trim_end();
    (stem.len() < key.len() && !stem.is_empty()).then_some(stem)
}

/// The struct's numbered flags fields that hold one list between them, such
/// as a style's `Behaviors1` to `Behaviors7`: flags fields sharing a stem,
/// with three or more between the source and the target. A game that adds a
/// bit to such a list pushes the rest along, some into the next field, so a
/// bit is looked for across the whole family, not only in the field with its
/// own number.
///
/// Each side holds every flags field of the stem, paired or not. A shipped
/// tag can carry an older layout with fewer fields than the target (ODST's
/// styles on disk stop at `Behaviors6`, Halo 3's go to `Behaviors7`), and the
/// target's extra field still takes the bits that belong in it. Pairing only
/// says which target field a source field tries first.
fn flag_families(source: TagStruct<'_>, target: TagStruct<'_>, plan: &MatchPlan) -> Vec<FlagFamily> {
    let mut families: Vec<(String, FlagFamily)> = Vec::new();
    let family = |families: &mut Vec<(String, FlagFamily)>, stem: &str| -> usize {
        match families.iter().position(|(known, _)| known == stem) {
            Some(found) => found,
            None => {
                families.push((
                    stem.to_owned(),
                    FlagFamily {
                        sources: Vec::new(),
                        targets: Vec::new(),
                    },
                ));
                families.len() - 1
            }
        }
    };
    // Target fields the plan pairs with a source field outside the family
    // are that field's to write.
    let mut paired_elsewhere: HashSet<usize> = HashSet::new();
    for (index, (field, planned)) in source.fields().zip(plan.fields.iter()).enumerate() {
        let Some(stem) = numbered_stem(&planned.key).filter(|_| is_flags_type(field.field_type())) else {
            if let Some(matched) = planned.target {
                paired_elsewhere.insert(matched.ordinal);
            }
            continue;
        };
        let at = family(&mut families, stem);
        families[at].1.sources.push(FlagFamilySource {
            source: index,
            own: planned.target.map(|matched| matched.ordinal),
            key: planned.key.clone(),
        });
    }
    for (ordinal, field) in target.fields().enumerate() {
        if !is_flags_type(field.field_type()) || paired_elsewhere.contains(&ordinal) {
            continue;
        }
        let key = clean_field_key(field.name());
        let Some(stem) = numbered_stem(&key) else { continue };
        if let Some(at) = families.iter().position(|(known, _)| known == stem) {
            families[at].1.targets.push((ordinal, key));
        }
    }
    families
        .into_iter()
        .map(|(_, family)| family)
        .filter(|family| {
            // A source field paired outside the stem's target fields keeps
            // its own conversion.
            let ours = |own: &Option<usize>| own.is_none_or(|own| family.targets.iter().any(|(target, _)| *target == own));
            !family.sources.is_empty()
                && !family.targets.is_empty()
                && family.sources.iter().all(|member| ours(&member.own))
                && family.sources.len() + family.targets.len() > 2
        })
        .collect()
}

/// Convert a numbered flags family together. Each set source bit goes to the
/// target bit of the same name, looked for in this order: an exact name in
/// its own field, an exact name in any field of the family, then a loose name
/// or a rename the catalog knows in its own field (as a lone flags field
/// would look), then a loose name in any field. So a bit the target keeps in
/// the next field along still comes across.
/// Returns how many target fields the plan left unpaired it wrote bits into.
fn convert_flag_family(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    family: &FlagFamily,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> usize {
    // Every target bit of the family: its field, bit and name.
    let mut options: Vec<(usize, u32, String)> = Vec::new();
    let mut raw: Vec<(usize, u64, String)> = Vec::new();
    for (ordinal, key) in &family.targets {
        let Some(field) = target.as_ref().fields().nth(*ordinal) else {
            continue;
        };
        if let Some(TagOptions::Flags(found)) = field.options() {
            options.extend(found.iter().map(|option| (*ordinal, option.bit, option.name.to_owned())));
        }
        raw.push((*ordinal, 0, join_path(path, key)));
    }
    for member in &family.sources {
        let Some(field) = source.fields().nth(member.source) else {
            continue;
        };
        let field_path = join_path(path, &member.key);
        let (value, names) = match field.value() {
            Some(TagFieldData::ByteFlags { value, names }) => (value as u64, names),
            Some(TagFieldData::WordFlags { value, names }) => (value as u64, names),
            Some(TagFieldData::LongFlags { value, names }) => (value as u32 as u64, names),
            _ => continue,
        };
        record_unnamed_flag_bits(value, &names, &field_path, context);
        if names.is_empty() {
            continue;
        }
        for (_, source_name) in names {
            let exact = exact_option_name(&source_name);
            let own = |target: usize| member.own == Some(target);
            let found = options
                .iter()
                .find(|(target, _, name)| own(*target) && exact_option_name(name) == exact)
                .or_else(|| options.iter().find(|(_, _, name)| exact_option_name(name) == exact))
                .map(|found| (found, false))
                // A reviewed catalog rule before the loose match, for the
                // reason `enum_option_index` gives.
                .or_else(|| {
                    options
                        .iter()
                        .filter(|(target, _, _)| own(*target))
                        .find(|(_, _, name)| {
                            context.mapping_catalog.option_names_match(
                                context.group_name,
                                &field_path,
                                context.source_game,
                                context.target_game,
                                &source_name,
                                name,
                            )
                        })
                        .map(|found| (found, true))
                })
                .or_else(|| {
                    options
                        .iter()
                        .filter(|(target, _, _)| own(*target))
                        .find(|(_, _, name)| option_names_match(name, &source_name))
                        .map(|found| (found, false))
                })
                .or_else(|| {
                    options
                        .iter()
                        .find(|(_, _, name)| option_names_match(name, &source_name))
                        .map(|found| (found, false))
                });
            let Some(((target, bit, _), mapped_by_catalog)) = found else {
                record_unsupported(
                    context,
                    field_path.clone(),
                    format!("Target flags have no {source_name:?} bit"),
                );
                continue;
            };
            if mapped_by_catalog {
                context.report.mapped_aliases += 1;
            }
            let Some(mask) = flag_mask(*bit) else {
                record_unsupported(
                    context,
                    field_path.clone(),
                    format!("Target flags bit {bit} for {source_name:?} is past 64 bits"),
                );
                continue;
            };
            if let Some(slot) = raw.iter_mut().find(|(known, _, _)| known == target) {
                slot.1 |= mask;
            }
        }
    }
    let mut unpaired_filled = 0;
    for (ordinal, bits, field_path) in raw {
        // A target field no source field was paired with, and that took no
        // bits, stays at its default.
        let unpaired = !family.sources.iter().any(|member| member.own == Some(ordinal));
        if bits == 0 && unpaired {
            continue;
        }
        let Some(mut field) = target.field_at_mut(ordinal) else {
            continue;
        };
        let Some(value) = flags_value(field.as_ref().field_type(), bits, &field_path, context) else {
            continue;
        };
        if set_converted(&mut field, value, &field_path, false, context) && unpaired {
            unpaired_filled += 1;
        }
    }
    unpaired_filled
}

/// Whether two raw option names name the same option once their markup is
/// set aside. The schema comparison uses it too, so the two agree on what a
/// lost option is.
pub(crate) fn option_names_match(left: &str, right: &str) -> bool {
    if left.trim().is_empty() || right.trim().is_empty() {
        return left.trim().is_empty() && right.trim().is_empty();
    }
    let left = option_name_aliases(left);
    let right = option_name_aliases(right);
    left.iter()
        .any(|left| right.iter().any(|right| left == right))
}

fn option_name_aliases(name: &str) -> Vec<String> {
    let mut aliases = Vec::new();
    let mut current = String::new();
    for character in name.chars() {
        match character {
            '{' | '}' | '|' => {
                let normalized = normalize_option_name(&current);
                if !normalized.is_empty() && !aliases.contains(&normalized) {
                    aliases.push(normalized);
                }
                current.clear();
            }
            _ => current.push(character),
        }
    }
    let normalized = normalize_option_name(&current);
    if !normalized.is_empty() && !aliases.contains(&normalized) {
        aliases.push(normalized);
    }
    aliases
}

/// An option name reduced to what two schemas can agree on: up to any `#`,
/// without the `*`/`!`/`^` flags, `_` and `-` read as spaces, whitespace runs
/// collapsed to one space and trimmed, ASCII-lowercased.
///
/// One pass into one string. Enum and flag values are matched option by
/// option, so this runs for every option of every value converted; the chain
/// of `replace`/`split`/`join`/`to_lowercase` it replaces allocated six times.
fn normalize_option_name(name: &str) -> String {
    let head = name.split('#').next().unwrap_or(name);
    let mut out = String::with_capacity(head.len());
    let mut pending_space = false;
    for character in head.chars() {
        let character = match character {
            '*' | '!' | '^' => continue,
            '_' | '-' => ' ',
            other => other,
        };
        if character.is_whitespace() {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(character.to_ascii_lowercase());
        }
    }
    out
}

/// Byte width of an integer field type, or `None` if it is not one.
fn integer_width(field_type: TagFieldType) -> Option<u32> {
    Some(match field_type {
        TagFieldType::CharInteger | TagFieldType::ByteInteger => 1,
        TagFieldType::ShortInteger | TagFieldType::WordInteger => 2,
        TagFieldType::LongInteger | TagFieldType::DwordInteger => 4,
        TagFieldType::Int64Integer | TagFieldType::QwordInteger => 8,
        _ => return None,
    })
}

fn is_signed_integer(field_type: TagFieldType) -> bool {
    matches!(
        field_type,
        TagFieldType::CharInteger
            | TagFieldType::ShortInteger
            | TagFieldType::LongInteger
            | TagFieldType::Int64Integer
    )
}

/// Reinterpret `value` between two same-width integer types of different
/// signedness, leaving every other pair alone.
///
/// The two declare the same bytes; only how an editor prints them differs. A
/// signed -1 and an unsigned 255 in a one-byte field are the same 0xFF, and the
/// engine reads the byte. Passing the mathematical value through a range check
/// instead would reject the most common sentinel in the format.
///
/// Widening and narrowing are deliberately untouched: those really can lose a
/// value, and the range check is what catches it.
fn reinterpret_same_width_integer(
    source_type: TagFieldType,
    target_type: TagFieldType,
    value: i128,
) -> i128 {
    let (Some(source_width), Some(target_width)) =
        (integer_width(source_type), integer_width(target_type))
    else {
        return value;
    };
    if source_width != target_width || is_signed_integer(source_type) == is_signed_integer(target_type)
    {
        return value;
    }
    let bits = source_width * 8;
    let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let stored = value as u128 & mask;
    if is_signed_integer(target_type) {
        // Unsigned to signed: sign-extend from the top bit of the stored width.
        let shift = 128 - bits;
        ((stored << shift) as i128) >> shift
    } else {
        // Signed to unsigned: the masked bits are already the value.
        stored as i128
    }
}

fn convert_integer(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let Some(value) = source.value().and_then(|v| v.integer()) else {
        return;
    };
    let target_type = target.as_ref().field_type();
    // Two integers of the same width under different signedness are the same
    // bytes, so carry the bits rather than the mathematical value. Halo Reach
    // declares an animation graph's IK `chain index` as `char_integer` and
    // Campaign Evolved as `byte_integer`; both write 0xFF for "none", but a
    // range check sees -1 arriving at a u8 and calls it a loss. It reported
    // 2,124 of them on one character graph, none of them real.
    let value = reinterpret_same_width_integer(source.field_type(), target_type, value);
    let Some(converted) = integer_field_value(target_type, value) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Value {value} does not fit target {target_type:?}"),
        );
        return;
    };
    set_converted(
        &mut target,
        converted,
        path,
        source.field_type() == target_type,
        context,
    );
}

/// Write a converted value and count it; `false` (with the failure recorded)
/// when the target refused it.
fn set_converted(
    target: &mut TagFieldMut<'_>,
    value: TagFieldData,
    path: &str,
    exact: bool,
    context: &mut ConversionContext<'_>,
) -> bool {
    if let Err(error) = target.set(value) {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Could not assign target value: {error:?}"),
        );
        return false;
    }
    if exact {
        context.report.copied_exact += 1;
    } else {
        context.report.converted_semantic += 1;
    }
    true
}

fn record_unsupported(context: &mut ConversionContext<'_>, path: String, message: String) {
    context.report.unsupported_source += 1;
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Unsupported,
        path,
        message,
    });
}

fn join_path(parent: &str, child: &str) -> String {
    if parent.is_empty() {
        child.to_owned()
    } else {
        format!("{parent}/{child}")
    }
}

fn field_has_meaningful_value(field: TagField<'_>) -> bool {
    match field.field_type() {
        TagFieldType::Struct => field.as_struct().is_some_and(struct_has_meaningful_value),
        TagFieldType::Array => field
            .as_array()
            .is_some_and(|array| array.iter().any(struct_has_meaningful_value)),
        TagFieldType::Block => field.as_block().is_some_and(|block| !block.is_empty()),
        TagFieldType::PageableResource => field
            .as_resource()
            .is_some_and(|resource| !matches!(resource.kind(), TagResourceKind::Null)),
        _ => field.value().is_some_and(value_is_meaningful),
    }
}

fn struct_has_meaningful_value(value: TagStruct<'_>) -> bool {
    value.fields().any(field_has_meaningful_value)
}

fn value_is_meaningful(value: TagFieldData) -> bool {
    match value {
        TagFieldData::String(value) | TagFieldData::LongString(value) => !value.is_empty(),
        TagFieldData::StringId(value) | TagFieldData::OldStringId(value) => {
            !value.string.is_empty()
        }
        // A reference with no path names no tag, whatever group it carries: a
        // classic reader builds `Some((group, ""))` for every null (CE's group
        // is -1), and an MCC null may keep its field's group.
        TagFieldData::TagReference(value) => {
            value.group_tag_and_name.is_some_and(|(_, path)| !path.is_empty())
        }
        TagFieldData::Data(value) | TagFieldData::Custom(value) => {
            value.iter().any(|byte| *byte != 0)
        }
        TagFieldData::CharInteger(value) => value != 0,
        TagFieldData::ShortInteger(value) => value != 0,
        TagFieldData::LongInteger(value) => value != 0,
        TagFieldData::Int64Integer(value) => value != 0,
        TagFieldData::ByteInteger(value) => value != 0,
        TagFieldData::WordInteger(value) => value != 0,
        TagFieldData::DwordInteger(value) | TagFieldData::Tag(value) => value != 0,
        TagFieldData::QwordInteger(value) => value != 0,
        TagFieldData::CharEnum { value, .. } => value != 0,
        TagFieldData::ShortEnum { value, .. } => value != 0,
        TagFieldData::LongEnum { value, .. } => value != 0,
        TagFieldData::ByteFlags { value, .. } | TagFieldData::ByteBlockFlags(value) => value != 0,
        TagFieldData::WordFlags { value, .. } | TagFieldData::WordBlockFlags(value) => value != 0,
        TagFieldData::LongFlags { value, .. } | TagFieldData::LongBlockFlags(value) => value != 0,
        // An index's unset value is NONE, which is what a new element holds;
        // 0 names the target's first element, so it is as authored as any.
        TagFieldData::CharBlockIndex(value) | TagFieldData::CustomCharBlockIndex(value) => {
            value != -1
        }
        TagFieldData::ShortBlockIndex(value) | TagFieldData::CustomShortBlockIndex(value) => {
            value != -1
        }
        TagFieldData::LongBlockIndex(value) | TagFieldData::CustomLongBlockIndex(value) => {
            value != -1
        }
        TagFieldData::Angle(value)
        | TagFieldData::Real(value)
        | TagFieldData::RealSlider(value)
        | TagFieldData::RealFraction(value) => value != 0.0,
        TagFieldData::Point2d(value) => value != Default::default(),
        TagFieldData::Rectangle2d(value) => value != Default::default(),
        TagFieldData::RealPoint2d(value) => value != Default::default(),
        TagFieldData::RealPoint3d(value) => value != Default::default(),
        TagFieldData::RealVector2d(value) => value != Default::default(),
        TagFieldData::RealVector3d(value) => value != Default::default(),
        TagFieldData::RealQuaternion(value) => value != Default::default(),
        TagFieldData::RealEulerAngles2d(value) => value != Default::default(),
        TagFieldData::RealEulerAngles3d(value) => value != Default::default(),
        TagFieldData::RealPlane2d(value) => value != Default::default(),
        TagFieldData::RealPlane3d(value) => value != Default::default(),
        TagFieldData::RgbColor(value) => value != Default::default(),
        TagFieldData::ArgbColor(value) => value != Default::default(),
        TagFieldData::RealRgbColor(value) => value != Default::default(),
        TagFieldData::RealArgbColor(value) => value != Default::default(),
        TagFieldData::RealHsvColor(value) => value != Default::default(),
        TagFieldData::RealAhsvColor(value) => value != Default::default(),
        TagFieldData::ShortIntegerBounds(value) => value != Default::default(),
        TagFieldData::AngleBounds(value) => value != Default::default(),
        TagFieldData::RealBounds(value) => value != Default::default(),
        TagFieldData::FractionBounds(value) => value != Default::default(),
        TagFieldData::ApiInterop(value) => value.raw.iter().any(|byte| *byte != 0),
    }
}

fn is_integer_type(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::CharInteger
            | TagFieldType::ShortInteger
            | TagFieldType::LongInteger
            | TagFieldType::Int64Integer
            | TagFieldType::ByteInteger
            | TagFieldType::WordInteger
            | TagFieldType::DwordInteger
            | TagFieldType::QwordInteger
            | TagFieldType::CharBlockIndex
            | TagFieldType::CustomCharBlockIndex
            | TagFieldType::ShortBlockIndex
            | TagFieldType::CustomShortBlockIndex
            | TagFieldType::LongBlockIndex
            | TagFieldType::CustomLongBlockIndex
    )
}

pub fn is_real_scalar(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::Angle
            | TagFieldType::Real
            | TagFieldType::RealSlider
            | TagFieldType::RealFraction
    )
}

/// What must happen to a real scalar's *number* when it crosses an
/// `angle`/`real` boundary.
///
/// An `angle` field stores radians and is authored in degrees — that contract is
/// pinned by `angle_fields_are_edited_in_degrees_and_stored_in_radians`, which
/// exists because Baboon once wrote 0.15 radians where Guerilla read 8.59437
/// degrees. A plain `real` stores whatever its name says. So the same quantity
/// can be typed `angle` in one game and `real` in the next, and copying the bits
/// across is wrong by 180/pi.
///
/// Six fields do exactly this across the shipped definitions: `unit`'s three
/// `grenade angle …:degrees` (ODST `angle` -> Reach/H4/H2A/CE `real`),
/// `vehicle`'s `fixed gun pitch`/`fixed gun yaw` (H3/ODST `real` -> Reach+
/// `angle`), and `scenario`'s `local north` (H1 `real` -> H2/CE `angle`).
/// Only a matching `:units` annotation on both sides justifies rescaling. Where
/// the schemas say nothing, the bits move — which is what the shipped tags show
/// is right: `vehicle`'s `fixed gun pitch` is `real` 0.25 in H3EK/H3ODSTEK and
/// `angle` 0.24993114 in HREK/H4EK. That is the same number, not one 180/pi from
/// the other, so the type changed and the stored quantity did not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RealUnitChange {
    /// Both sides agree, or nothing proves otherwise: move the bits.
    Copy,
    /// Source stores radians, target stores degrees.
    RadiansToDegrees,
    /// Source stores degrees, target stores radians.
    DegreesToRadians,
}

/// The `:units` annotation a field name carries, if any — the `secs` in
/// `strike delay bounds:secs`. Cut the `#help` tail first so a colon inside the
/// help text cannot be mistaken for a unit.
fn field_unit_annotation(name: &str) -> Option<String> {
    let name = name.split('#').next().unwrap_or(name);
    // The read-only and hidden markers may trail the unit (`mass:kg*!`); they
    // are not part of it, and two sides differing only in markers must not
    // read as a unit change.
    let unit = name.split_once(':')?.1.trim_end_matches(['*', '!', '^']).trim();
    (!unit.is_empty()).then(|| unit.to_ascii_lowercase())
}

/// `source_unit`/`target_unit` come from each side's *schema*, via
/// [`SchemaFieldAliases::unit_of`] — a tag's layout has already discarded them.
fn real_scalar_unit_change(
    source_type: TagFieldType,
    source_unit: Option<&str>,
    target_type: TagFieldType,
    target_unit: Option<&str>,
) -> RealUnitChange {
    let source_angle = source_type == TagFieldType::Angle;
    let target_angle = target_type == TagFieldType::Angle;
    if source_angle == target_angle {
        return RealUnitChange::Copy;
    }
    // Only the annotation proves the authored quantity is the same on both
    // sides. `grenade angle:degrees` says `degrees` in every game that declares
    // it, so only the storage differs and the factor is provable. An
    // unannotated pair like `fixed gun pitch` says nothing, and guessing there
    // would be the same silent corruption in the other direction.
    if source_unit.is_none() || source_unit != target_unit {
        return RealUnitChange::Copy;
    }
    if source_angle {
        RealUnitChange::RadiansToDegrees
    } else {
        RealUnitChange::DegreesToRadians
    }
}

pub fn is_enum_type(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::CharEnum | TagFieldType::ShortEnum | TagFieldType::LongEnum
    )
}

pub fn is_flags_type(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::ByteFlags | TagFieldType::WordFlags | TagFieldType::LongFlags
    )
}

fn is_string_type(value: TagFieldType) -> bool {
    matches!(value, TagFieldType::String | TagFieldType::LongString)
}

pub fn is_string_id_type(value: TagFieldType) -> bool {
    matches!(value, TagFieldType::StringId | TagFieldType::OldStringId)
}

fn integer_field_value(field_type: TagFieldType, value: i128) -> Option<TagFieldData> {
    Some(match field_type {
        TagFieldType::CharInteger => TagFieldData::CharInteger(i8::try_from(value).ok()?),
        TagFieldType::ShortInteger => TagFieldData::ShortInteger(i16::try_from(value).ok()?),
        TagFieldType::LongInteger => TagFieldData::LongInteger(i32::try_from(value).ok()?),
        TagFieldType::Int64Integer => TagFieldData::Int64Integer(i64::try_from(value).ok()?),
        TagFieldType::ByteInteger => TagFieldData::ByteInteger(u8::try_from(value).ok()?),
        TagFieldType::WordInteger => TagFieldData::WordInteger(u16::try_from(value).ok()?),
        TagFieldType::DwordInteger => TagFieldData::DwordInteger(u32::try_from(value).ok()?),
        TagFieldType::QwordInteger => TagFieldData::QwordInteger(u64::try_from(value).ok()?),
        TagFieldType::CharBlockIndex => TagFieldData::CharBlockIndex(i8::try_from(value).ok()?),
        TagFieldType::CustomCharBlockIndex => {
            TagFieldData::CustomCharBlockIndex(i8::try_from(value).ok()?)
        }
        TagFieldType::ShortBlockIndex => TagFieldData::ShortBlockIndex(i16::try_from(value).ok()?),
        TagFieldType::CustomShortBlockIndex => {
            TagFieldData::CustomShortBlockIndex(i16::try_from(value).ok()?)
        }
        TagFieldType::LongBlockIndex => TagFieldData::LongBlockIndex(i32::try_from(value).ok()?),
        TagFieldType::CustomLongBlockIndex => {
            TagFieldData::CustomLongBlockIndex(i32::try_from(value).ok()?)
        }
        _ => return None,
    })
}

fn real_value(value: &TagFieldData) -> Option<f32> {
    match *value {
        TagFieldData::Angle(value)
        | TagFieldData::Real(value)
        | TagFieldData::RealSlider(value)
        | TagFieldData::RealFraction(value) => Some(value),
        _ => None,
    }
}

pub fn real_field_value(field_type: TagFieldType, value: f32) -> TagFieldData {
    match field_type {
        TagFieldType::Angle => TagFieldData::Angle(value),
        TagFieldType::RealSlider => TagFieldData::RealSlider(value),
        TagFieldType::RealFraction => TagFieldData::RealFraction(value),
        _ => TagFieldData::Real(value),
    }
}

pub fn normalize_conversion_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            _ => normalized.push(component.as_os_str()),
        }
    }
    normalized
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod per_game_group_names {
    use super::{GameTagIndex, NativeTemplateIndex, read_tag_for_conversion, reparse_intermediate};
    use crate::TagLayout;
    use std::path::{Path, PathBuf};

    const COLL: u32 = u32::from_be_bytes(*b"coll");

    /// The crate's definitions, found from the manifest rather than the
    /// working directory.
    fn definitions_root() -> &'static Path {
        static ROOT: std::sync::LazyLock<PathBuf> = std::sync::LazyLock::new(super::locate_definitions_root);
        &ROOT
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("blam-tags-per-game-group-names-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A Halo CE `coll` tag with nothing in it: the 64-byte classic header
    /// (big-endian `blam` engine word) and a zeroed root element, which reads
    /// as every block empty and every reference null.
    fn empty_ce_collision() -> Vec<u8> {
        let definition = definitions_root().join("haloce_mcc/model_collision_geometry.json");
        let layout = TagLayout::from_json(&definition).expect("CE collision layout");
        let root_block = layout.header.tag_group_block_index as usize;
        let root_struct = layout.block_layouts[root_block].struct_index as usize;
        let size = layout.struct_layouts[root_struct].size;
        let mut bytes = vec![0u8; 64 + size];
        bytes[36..40].copy_from_slice(b"coll");
        bytes[56..58].copy_from_slice(&1u16.to_be_bytes());
        bytes[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
        bytes[60..64].copy_from_slice(b"blam");
        bytes
    }

    /// The Halo 3 name for `coll` has no Halo CE definition; CE's own does.
    #[test]
    fn the_cross_game_name_is_not_a_halo_ce_definition() {
        assert_eq!(crate::paths::group_tag_to_extension(COLL), Some("collision_model"));
        assert!(!definitions_root().join("haloce_mcc/collision_model.json").exists());
        let index = GameTagIndex::load(definitions_root(), "haloce_mcc").unwrap();
        assert_eq!(index.by_tag.get(&COLL).map(String::as_str), Some("model_collision_geometry"));
    }

    #[test]
    fn a_halo_ce_collision_tag_reads_through_its_own_definition() {
        let dir = scratch("read");
        let path = dir.join("empty.model_collision_geometry");
        std::fs::write(&path, empty_ce_collision()).unwrap();
        let read = read_tag_for_conversion(&path, Some("haloce_mcc"), Some(definitions_root()), COLL);
        let _ = std::fs::remove_dir_all(&dir);
        let tag = read.expect("CE coll reads");
        assert_eq!(tag.group().tag, COLL);
        assert!(tag.root().field("materials").is_some());
    }

    #[test]
    fn a_halo_ce_collision_intermediate_reparses_through_its_own_definition() {
        let tag = reparse_intermediate(&empty_ce_collision(), "haloce_mcc", definitions_root())
            .expect("CE coll reparses");
        assert_eq!(tag.group().tag, COLL);
    }

    /// A group the game does not have is an error naming it, not a guess.
    #[test]
    fn a_group_the_game_lacks_is_refused() {
        let mut bytes = empty_ce_collision();
        bytes[36..40].copy_from_slice(b"zzzz");
        let error = reparse_intermediate(&bytes, "haloce_mcc", definitions_root()).unwrap_err();
        assert!(error.contains("zzzz"), "{error}");
    }

    #[test]
    fn halo_ce_kit_templates_are_indexed_by_their_own_extension() {
        let dir = scratch("templates");
        std::fs::write(dir.join("a.model_collision_geometry"), []).unwrap();
        std::fs::write(dir.join("b.collision_model"), []).unwrap();
        let groups = GameTagIndex::load(definitions_root(), "haloce_mcc").unwrap();
        let index = NativeTemplateIndex::build(&dir, &groups);
        let _ = std::fs::remove_dir_all(&dir);
        let found: Vec<String> = index
            .by_group
            .get(&COLL)
            .map(|paths| {
                paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
            })
            .unwrap_or_default();
        assert_eq!(found, ["a.model_collision_geometry"]);
    }
}

#[cfg(test)]
mod embedded_catalog {
    /// The public catalog is the one the converter loads: it parses as the
    /// converter's own type, and carries the reviewed groups a caller would
    /// otherwise have to find in a file.
    #[test]
    fn the_public_catalog_is_the_converters() {
        let text = super::conversion_mapping_catalog();
        let catalog = super::ConversionMappingCatalog::load().expect("the embedded catalog loads");
        let value: serde_json::Value = serde_json::from_str(text).expect("JSON");
        assert_eq!(value["version"], 1);
        let covered = value["covered_groups"].as_array().expect("covered_groups");
        assert!(!covered.is_empty());
        assert_eq!(covered.len(), catalog.covered_groups.len());
    }
}

#[cfg(test)]
mod compiled_shader_groups {
    /// A group that carries `xenon compiled shader` holds microcode no byte
    /// order turns into DX9 bytecode, so every one must be refused, whichever
    /// MCC game declares it.
    #[test]
    fn every_group_holding_xenon_shader_microcode_is_a_compiled_shader_group() {
        let root = super::locate_definitions_root();
        let mut checked = 0;
        for game in ["haloreach_mcc", "halo4_mcc", "halo3_mcc", "halo2amp_mcc"] {
            let Ok(entries) = std::fs::read_dir(root.join(game)) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
                if stem.starts_with('_') || path.extension().is_none_or(|e| e != "json") {
                    continue;
                }
                let Ok(text) = std::fs::read_to_string(&path) else { continue };
                if text.contains("xenon compiled shader") {
                    assert!(super::is_compiled_shader_group(stem), "{game}/{stem} is not refused");
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "no definitions were found to check");
        assert!(!super::is_compiled_shader_group("bitmap"));
    }
}

#[cfg(test)]
mod schema_markup_scope {
    use super::*;

    fn reach_scenario() -> (PathBuf, SchemaFieldAliases, TagFile) {
        let path = locate_definitions_root().join("haloreach_mcc").join("scenario.json");
        let aliases = SchemaFieldAliases::load(&path).expect("aliases load");
        let tag = TagFile::new(&path).expect("scenario builds");
        (path, aliases, tag)
    }

    /// Reach's root `effect scenery` placement block is plain; an unrelated
    /// split-resource struct marks a reference of the same name `*`. The mark
    /// belongs to that struct's field only.
    #[test]
    fn a_mark_on_one_structs_field_does_not_mark_a_same_named_field_elsewhere() {
        let (path, aliases, tag) = reach_scenario();
        let root = struct_definition_key(tag.root().definition());
        assert!(!aliases.is_editor_owned(&root, "effect scenery"));

        let value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let (name, structure) = value["structs"]
            .as_object()
            .unwrap()
            .iter()
            .find(|(_, structure)| {
                structure["fields"].as_array().is_some_and(|fields| {
                    fields.iter().any(|field| {
                        field["name"].as_str().is_some_and(|n| n.starts_with("effect scenery*"))
                    })
                })
            })
            .expect("a struct marks `effect scenery*`");
        let guid = parse_schema_guid(structure["guid"].as_str().unwrap()).unwrap();
        assert!(aliases.is_editor_owned(&schema_struct_key(guid, name), "effect scenery"));
        // A struct the schemas do not declare falls back to the group's marks.
        assert!(aliases.is_editor_owned("not a declared struct", "effect scenery"));
    }

    /// A template's managed *block* is another tag's contents, so the reset
    /// clears it even though the name is marked; only leaf values survive.
    #[test]
    fn a_managed_block_in_the_template_is_cleared_by_the_reset() {
        let (_, aliases, mut tag) = reach_scenario();
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("zone set pvs").expect("zone set pvs");
            field.as_block_mut().expect("a block").add_element();
        }
        reset_tag_to_defaults(&mut tag, Some(&aliases)).expect("resets");
        let pvs = tag.root().field("zone set pvs").and_then(|f| f.as_block()).expect("block");
        assert_eq!(pvs.len(), 0, "the template's PVS survived the reset");
    }
}
