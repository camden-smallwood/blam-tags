//! Tags for everything in this crate and above it that reads them.
//!
//! - [`TagKit`]: one open kit. Whoever shows something for long (a page, the
//!   level) keeps it.
//! - [`Tags`]: one job's reader. Everything a job asks for it sees at one
//!   version, open documents included, and it keeps the list of what it asked
//!   for ([`Tags::finish`]).
//!
//! A tag exists in three states here:
//!
//! - **raw** ([`Tags::raw`]): as stored, shared by all who hold it, from the
//!   core's table (`blam_tags`' `TagInstances`). For whoever wants to know what
//!   is written there.
//! - **finished** ([`Tags::tag`]): after the steps the game runs over a tag when
//!   it loads one ([`load_steps`]). For whoever draws, plays or poses.
//! - **runtime form** ([`Tags::runtime`], [`runtime_tag`]): what our code keeps
//!   of a tag after reading it, made once and shared.
//!
//! The games' tools load in the same two halves: `tag_load_into_instance`
//! reads the raw instance, and the group's postprocess procs run over it unless
//! the load asked for `_load_tag_dont_postprocess_bit` (reach-tool_faux
//! `tag_groups.cpp`).
//!
//! Nothing here changes a tag that somebody else may hold: to edit one, clone
//! the [`TagFile`].
//!
//! Halo CE and Halo 2 tags carry no layout of their own, so theirs are read
//! with their group's definitions; later games' tags read their own. A big tag
//! is many times its file size once it is parsed: a reader that needs a few
//! blocks of one decodes only those ([`decode_block`], [`decode_struct_at`]) or
//! asks for the tag without its payloads ([`Tags::skim`]).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use blam_tags::game::GameId;
use blam_tags::tag_file_backends::{KitLayout, TagSource, intern_group_name};
use blam_tags::tag_files::TagFileName;
use blam_tags::tag_files::tag_fields::format_group_tag;
use blam_tags::tag_files::tag_group_table::TagGroupTable;
use blam_tags::{
    OpenTags, StoreId, TagBytes, TagDataAt, TagFile, TagHandle, TagInstances, TagInstancesPolicy, TagKey, TagReadList,
    TagReferenceAt, TagReferenceData, TagSkim, TagStore, TagStruct, TagVersion, TagView,
};
use blam_tags_definitions::runtime::{DecodeContext, DecodeReport, Path as FieldPath, TagReference, TagStructDecode};

use crate::game::game_rules::GameRules;
use kit_files::KitFiles;
use load_steps::{LoadStepContext, Verdict};
use runtime_tag::{Build, BuildContext, RuntimeTag, RuntimeTags, concerns_job};

pub use blam_tags::TagLoadError;
pub use kit_files::KitFile;
pub use load_stats::TagLoadStats;

mod load_stats;
pub mod runtime_tag;
pub mod load_steps;
pub mod kit_files;
pub mod tag_fields;
pub mod tag_options_halo1;
pub mod object_load;
#[cfg(any(test, feature = "test-support"))]
pub mod test_kits;

/// What tools and tests keep of raw tags and of forms, each: a quarter of a
/// gigabyte.
const TOOL_KEPT_BYTES: usize = 256 << 20;

/// One open kit for everything that reads tags: cheap to clone, any thread,
/// holds no raw tag. A page keeps this.
#[derive(Clone)]
pub struct TagKit(Arc<Kit>);

#[derive(Clone)]
struct Kit {
    store: TagStore,
    definitions_root: Arc<Path>,
    forms: RuntimeTags,
    folder: Option<Arc<Path>>,
    rules: &'static GameRules,
    /// The game's groups; empty when the game is not known.
    groups: Arc<TagGroupTable>,
    /// The groups a load step changes, their own or a parent's, sorted.
    changed_groups: Arc<[u32]>,
    /// Files and folders that a test takes away, in lower case.
    #[cfg(any(test, feature = "test-support"))]
    hidden: Arc<[String]>,
}

impl TagKit {
    /// `forms`: the process's one table (share it between kits; keys hold the
    /// store).
    pub fn new(store: TagStore, definitions_root: Arc<Path>, forms: RuntimeTags) -> Self {
        let game = store.game();
        let rules = GameRules::of(game);
        let groups = game.map_or_else(Arc::default, |game| TagGroupTable::for_definitions(&definitions_root, game));
        let with_steps: Vec<u32> = rules
            .steps
            .rows
            .iter()
            .filter(|step| matches!(step.verdict, Verdict::Tag(_)))
            .map(|step| u32::from_be_bytes(step.group))
            .collect();
        let mut changed_groups = groups.expand(&with_steps);
        changed_groups.sort_unstable();
        let folder = kit_folder_of(&store);
        Self(Arc::new(Kit {
            store, definitions_root, forms, folder, rules, groups, changed_groups: changed_groups.into(),
            #[cfg(any(test, feature = "test-support"))]
            hidden: Arc::default(),
        }))
    }

    /// For tools and tests: its own tables, no open documents.
    pub fn of_source(source: &TagSource, definitions_root: &Path) -> Self {
        let instances = TagInstances::new(TagInstancesPolicy { kept_bytes: TOOL_KEPT_BYTES });
        let store = TagStore::new(Arc::new(source.clone()), instances, OpenTags::default());
        Self::new(store, definitions_root.into(), RuntimeTags::new(TOOL_KEPT_BYTES))
    }

    /// "Show Unsaved Edits" off.
    pub fn saved_only(&self) -> Self {
        Self(Arc::new(Kit { store: self.0.store.saved_only(), ..Kit::clone(&self.0) }))
    }

    /// A new job: it sees the documents as they are open now.
    pub fn tags(&self) -> Tags {
        self.start_job(None)
    }

    /// A new job with opt-in activity counters, available through
    /// [`Tags::load_stats`].
    pub fn tags_with_load_stats(&self) -> Tags {
        self.start_job(Some(Box::default()))
    }

    fn start_job(&self, counters: Option<Box<load_stats::Counters>>) -> Tags {
        let job = Job {
            kit: self.clone(),
            view: self.0.store.view(),
            kit_files: KitFiles::default(),
            missing: Mutex::default(),
            checked: Mutex::default(),
            finished: AtomicBool::new(false),
            counters,
        };
        Tags { job: Arc::new(job), report: LoadReport::default(), build: None, shared_skim: None }
    }

    pub fn store(&self) -> &TagStore {
        &self.0.store
    }

    pub fn forms(&self) -> &RuntimeTags {
        &self.0.forms
    }

    pub fn game(&self) -> Option<GameId> {
        self.0.store.game()
    }

    pub fn rules(&self) -> &'static GameRules {
        self.0.rules
    }

    /// The folder with one folder per game.
    pub fn definitions_root(&self) -> &Path {
        &self.0.definitions_root
    }

    /// The kit folder (the parent of `tags`), for files that are not tags
    /// (shader source, fonts). `None` for a single file or a package.
    pub fn kit_folder(&self) -> Option<&Path> {
        self.0.folder.as_deref()
    }

    /// [`Self::new`] finds it from the store; a host overrides it when the user
    /// configured another.
    pub fn with_kit_folder(self, folder: Option<Arc<Path>>) -> Self {
        let store = self.0.store.clone().with_kit_folder(folder.clone());
        Self(Arc::new(Kit { store, folder, ..Kit::clone(&self.0) }))
    }

    /// The kit without the files and folders `hidden`, by their paths under the
    /// kit folder. The disk stays as it is.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn hiding(self, hidden: &[&str]) -> Self {
        let hidden = hidden.iter().map(|path| path.to_ascii_lowercase()).collect();
        Self(Arc::new(Kit { hidden, ..Kit::clone(&self.0) }))
    }

    /// Whether a test took `path` away, or a folder it is in.
    #[cfg(any(test, feature = "test-support"))]
    fn hides(&self, path: &str) -> bool {
        let path = path.to_ascii_lowercase();
        self.0.hidden.iter().any(|hidden| path.strip_prefix(hidden.as_str()).is_some_and(|rest| rest.is_empty() || rest.starts_with('\\')))
    }

    /// The bytes at `at`, if the tag is still the version they were found in,
    /// also long after the job that found the place ([`TagStore::read_data`]).
    pub fn read_data(&self, at: &TagDataAt) -> Result<TagBytes, TagLoadError> {
        self.0.store.read_data(at)
    }
}

/// The folder a kit's `tags` folder is in, for a store that keeps each tag in
/// a file of its own below that folder.
fn kit_folder_of(store: &TagStore) -> Option<Arc<Path>> {
    let backend = store.backend();
    let tags = backend.root_directory_path();
    let file = backend.tag_file_path(&TagFileName::new(0, "tag", "tag"))?;
    if !file.starts_with(tags) {
        return None;
    }
    KitLayout::from_tags_folder(tags).map(|layout| layout.root.into())
}

/// One job's reader. `Clone + Send + Sync`; all clones share the view, the
/// report and the read list.
#[derive(Clone)]
pub struct Tags {
    job: Arc<Job>,
    report: LoadReport,
    /// The runtime form whose `build` asks through this.
    build: Option<Arc<Build>>,
    shared_skim: Option<Weak<SharedSkim>>,
}

/// One file shared by successive readers inside a single assembly step.
struct SharedSkim {
    key: TagKey,
    skim: Mutex<Option<TagSkim>>,
}

/// Lets a retained value participate in its originating job while that job
/// runs, without holding the job's view or extending a runtime build.
#[derive(Clone)]
pub(crate) struct WeakTags {
    job: Weak<Job>,
    report: Weak<Mutex<BTreeSet<Arc<str>>>>,
    build: Option<Weak<Build>>,
}

impl WeakTags {
    pub(crate) fn active(&self) -> Option<Tags> {
        let job = self.job.upgrade()?;
        if job.finished.load(Ordering::Acquire) {
            return None;
        }
        let report = LoadReport(self.report.upgrade()?);
        let build = match &self.build {
            Some(build) => Some(build.upgrade()?),
            None => None,
        };
        Some(Tags { job, report, build, shared_skim: None })
    }
}

/// What all clones of a [`Tags`] share, those inside a `build` too.
struct Job {
    kit: TagKit,
    view: TagView,
    kit_files: KitFiles,
    /// Shader source that somebody asked for and the kit does not have.
    missing: Mutex<BTreeSet<Box<str>>>,
    /// Which traces of runtime forms hold for this job, by their number.
    checked: Mutex<HashMap<u64, bool>>,
    finished: AtomicBool,
    counters: Option<Box<load_stats::Counters>>,
}

impl Tags {
    pub(crate) fn downgrade(&self) -> WeakTags {
        WeakTags {
            job: Arc::downgrade(&self.job),
            report: Arc::downgrade(&self.report.0),
            build: self.build.as_ref().map(Arc::downgrade),
        }
    }

    pub fn kit(&self) -> &TagKit {
        &self.job.kit
    }

    pub fn view(&self) -> &TagView {
        &self.job.view
    }

    /// Counters shared by the job's reader clones. Sample after its workers
    /// have joined for a final total.
    pub fn load_stats(&self) -> Option<TagLoadStats> {
        self.job.counters.as_deref().map(load_stats::Counters::snapshot)
    }

    pub(crate) fn note_reach_bsp_lighting(&self, built: bool, payload_bytes: impl FnOnce() -> usize) {
        if let Some(counters) = &self.job.counters {
            if built {
                counters.reach_bsp_lighting_builds.fetch_add(1, Ordering::Relaxed);
            } else {
                counters.reach_bsp_lighting_reuses.fetch_add(1, Ordering::Relaxed);
                counters.reach_bsp_lighting_bytes_avoided.fetch_add(payload_bytes() as u64, Ordering::Relaxed);
            }
        }
    }

    pub fn game(&self) -> Option<GameId> {
        self.kit().game()
    }

    pub fn rules(&self) -> &'static GameRules {
        self.kit().rules()
    }

    /// The tag after the `Verdict::Tag` steps of its group and parents; the
    /// default for every reader that draws or plays. What a `Verdict::Form` step
    /// works out is **not** in it: that is in the form named by the table. The
    /// document and the raw table are never written to; a group without `Tag`
    /// steps costs nothing extra (same `Arc` as [`Self::raw`]).
    pub fn tag<'a>(&self, tag: impl Into<TagAddress<'a>>) -> Result<LoadedTag, TagLoadError> {
        self.finished(&self.name(tag.into())?)
    }

    /// The tag as stored.
    pub fn raw<'a>(&self, tag: impl Into<TagAddress<'a>>) -> Result<TagHandle, TagLoadError> {
        self.raw_named(&self.name(tag.into())?)
    }

    /// The runtime form, from the table or built now by this thread.
    pub fn runtime<'a, T: RuntimeTag>(&self, tag: impl Into<TagAddress<'a>>, params: &T::Params) -> Result<Arc<T>, TagLoadError> {
        self.kit().forms().ask(self, &self.name(tag.into())?, params)
    }

    /// Whether it is there, without parsing. Recorded: whoever asks depends on
    /// the answer.
    pub fn exists<'a>(&self, tag: impl Into<TagAddress<'a>>) -> bool {
        let Ok(name) = self.name(tag.into()) else {
            return false;
        };
        let version = self.view().version(&name);
        let there = !matches!(version, TagVersion::Missing);
        if let Some(build) = &self.build {
            build.read_tag(&name, version);
        }
        there
    }

    /// The tag without its big payloads, each of which tells where it is
    /// ([`Self::read_data`]). As stored: not for a group a load step changes.
    pub fn skim<'a>(&self, tag: impl Into<TagAddress<'a>>) -> Result<TagSkim, TagLoadError> {
        self.skim_named(&self.name(tag.into())?)
    }

    /// Let independent forms read the same file without building its skim
    /// tree twice. Only this call owns the slot, even if a reader escapes.
    pub(crate) fn with_shared_skim<R>(&self, tag: &TagReference, work: impl FnOnce(&Self) -> R) -> R {
        let Ok(key) = self.key(tag) else { return work(self) };
        let shared = Arc::new(SharedSkim { key, skim: Mutex::default() });
        let scoped = Self { shared_skim: Some(Arc::downgrade(&shared)), ..self.clone() };
        work(&scoped)
    }

    /// The bytes at `at`, if the tag is still the version they were found in.
    pub fn read_data(&self, at: &TagDataAt) -> Result<TagBytes, TagLoadError> {
        let read = if self.is_cancelled() { Err(TagLoadError::Cancelled) } else { self.kit().read_data(at) };
        if let Some(counters) = &self.job.counters {
            counters.payload_requests.fetch_add(1, Ordering::Relaxed);
            if let Ok(bytes) = &read {
                counters.payload_bytes_returned.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            }
        }
        if let (Err(error), Some(build)) = (&read, &self.build)
            && concerns_job(error)
        {
            build.spoil();
        }
        read
    }

    /// Asked between steps of a long job; the same flag as `view().cancel()`.
    pub fn is_cancelled(&self) -> bool {
        self.view().is_cancelled()
    }

    pub fn key<'a>(&self, tag: impl Into<TagAddress<'a>>) -> Result<TagKey, TagLoadError> {
        Ok(TagKey::of(self.kit().store().id(), &self.name(tag.into())?))
    }

    /// Whether a source used by this job can contribute to a shared disk
    /// cache. Consult the same pinned version even if the editor has saved
    /// the document in the meantime.
    pub(crate) fn may_persist<'a>(&self, tag: impl Into<TagAddress<'a>>) -> bool {
        self.name(tag.into()).is_ok_and(|name| {
            !matches!(self.view().version(&name), TagVersion::Document { .. })
        })
    }

    /// The game's own name of a group ("fog " is `fog` in Halo CE); also the
    /// file extension.
    pub fn group_name(&self, group: u32) -> Option<Arc<str>> {
        group_name(&self.kit().0.groups, group).map(intern_group_name)
    }

    /// `group` or one of its parents is `ancestor` in this game's group table.
    pub fn group_is_a(&self, group: u32, ancestor: &[u8; 4]) -> bool {
        self.kit().0.groups.is_a(group, u32::from_be_bytes(*ancestor))
    }

    pub fn note(&self, note: impl Into<Arc<str>>) {
        self.report.note(note);
    }

    /// `Ok(x)` gives `Some(x)`; an error becomes a note, but for `NoReference`
    /// and `Cancelled`.
    pub fn noted<T>(&self, result: Result<T, TagLoadError>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(TagLoadError::NoReference | TagLoadError::Cancelled) => None,
            Err(error) => {
                self.note(error.to_string());
                None
            }
        }
    }

    pub fn report(&self) -> &LoadReport {
        &self.report
    }

    /// Collect notes for a tentative read without reporting them to the job.
    pub(crate) fn with_local_report(&self) -> Self {
        Self { report: LoadReport::default(), ..self.clone() }
    }

    /// Everything the job asked for, with the versions it saw, and lets go of
    /// the open documents. The job stays usable.
    pub fn finish(&self) -> TagReadList {
        // A `build` is one step of a job that goes on after it.
        let mut read = if self.build.is_some() {
            self.view().read_list()
        } else {
            self.job.finished.store(true, Ordering::Release);
            self.view().finish()
        };
        self.job.kit_files.add_to(&mut read);
        read
    }

    /// The tag's name as the store wants it.
    fn name(&self, tag: TagAddress<'_>) -> Result<TagFileName, TagLoadError> {
        debug_assert!(tag.store.is_none_or(|store| store == self.kit().store().id()), "a key of another kit: {}", tag.name);
        tag.file_name(&self.kit().0.groups)
    }

    fn finished(&self, name: &TagFileName) -> Result<LoadedTag, TagLoadError> {
        if self.kit().0.changed_groups.binary_search(&name.group_tag).is_ok() {
            let form = self.kit().forms().ask::<FinishedTag>(self, name, &())?;
            let key = TagKey::of(self.kit().store().id(), name);
            return Ok(LoadedTag(TagHandle { tag: Arc::clone(&form.0), key, version: self.view().version(name) }));
        }
        let raw = self.raw_named(name)?;
        if cfg!(debug_assertions) {
            // Changes nothing here; it names the steps nobody does yet.
            drop(self.run_steps(&raw));
        }
        Ok(LoadedTag(raw))
    }

    fn raw_named(&self, name: &TagFileName) -> Result<TagHandle, TagLoadError> {
        if let Some(counters) = &self.job.counters {
            counters.raw_requests.fetch_add(1, Ordering::Relaxed);
        }
        let raw = self.view().load(name);
        self.record(name, raw.as_ref().map(|raw| &raw.version));
        raw
    }

    fn skim_named(&self, name: &TagFileName) -> Result<TagSkim, TagLoadError> {
        debug_assert!(
            self.kit().0.changed_groups.binary_search(&name.group_tag).is_err(),
            "{}: its group has load steps, which a skim has not been through",
            file_text(name),
        );
        if let Some(counters) = &self.job.counters {
            counters.skim_requests.fetch_add(1, Ordering::Relaxed);
        }
        let skim = match self.shared_skim.as_ref().and_then(Weak::upgrade) {
            Some(shared) if shared.key.group == name.group_tag && shared.key == TagKey::of(self.kit().store().id(), name) => shared.read(self, name),
            _ => self.view().skim(name),
        };
        self.record(name, skim.as_ref().map(TagSkim::version));
        skim
    }

    /// Makes what was read an input of the form under construction, if there is
    /// one. A tag that could not be read is one too: at the version it failed.
    fn record(&self, name: &TagFileName, read: Result<&TagVersion, &TagLoadError>) {
        let Some(build) = &self.build else {
            return;
        };
        match read {
            Ok(version) => build.read_tag(name, version.clone()),
            Err(error) => {
                if concerns_job(error) {
                    build.spoil();
                }
                build.read_tag(name, self.view().version(name));
            }
        }
    }

    /// `raw` after its game's load steps.
    fn run_steps(&self, raw: &TagHandle) -> Arc<TagFile> {
        match self.game() {
            Some(game) => {
                let cx = LoadStepContext::new(game, self);
                load_steps::run(self.rules().steps, &self.kit().0.groups, raw, &cx)
            }
            None => Arc::clone(&raw.tag),
        }
    }
}

impl SharedSkim {
    fn read(&self, tags: &Tags, name: &TagFileName) -> Result<TagSkim, TagLoadError> {
        let mut slot = lock(&self.skim);
        if tags.is_cancelled() {
            return Err(TagLoadError::Cancelled);
        }
        if let Some(skim) = &*slot
            && tags.view().version(name).same(skim.version())
            && tags.kit().store().backend().tag_version(name).same(skim.version())
        {
            return if tags.is_cancelled() { Err(TagLoadError::Cancelled) } else { Ok(skim.clone()) };
        }
        let skim = tags.view().skim(name)?;
        // Documents already share their whole tag. Packed or unversioned
        // sources keep their usual reader and version checks.
        if matches!(skim.version(), TagVersion::File(_)) && skim.version().is_known() {
            *slot = Some(skim.clone());
        }
        Ok(skim)
    }
}

/// A tag its game's load steps have changed. The one runtime form that is a
/// whole tag: only small ones have such steps, and every reader of the group
/// wants the same finished one.
struct FinishedTag(Arc<TagFile>);

impl RuntimeTag for FinishedTag {
    type Params = ();
    /// Below all others: every `build` may ask for a finished tag.
    const LAYER: u8 = 0;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let raw = cx.own_raw()?;
        Ok(Self(cx.run_steps(&raw)))
    }

    fn heap_bytes(&self) -> usize {
        self.0.heap_size().data
    }
}

/// Which tag: made with `into()` from a reference, a key, a file name or a pair
/// of group and name. A name that ends in its own group's extension (some old
/// tags write it) loses it here, once for all.
pub struct TagAddress<'a> {
    group: Group<'a>,
    name: &'a str,
    /// The store a [`TagKey`] names.
    store: Option<StoreId>,
}

/// How an address names its group.
enum Group<'a> {
    /// The reference has none.
    None,
    Code(u32),
    Name(&'a str),
    /// Both; the game's own name for the code counts, if it has one.
    CodeAndName(u32, &'a str),
}

impl<'a> TagAddress<'a> {
    fn new(group: Group<'a>, name: &'a str) -> Self {
        Self { group, name, store: None }
    }

    /// The tag's name as a store wants it: the group's code and its name in the
    /// game of `groups`, the tag's name in the letter case it was given.
    fn file_name(self, groups: &TagGroupTable) -> Result<TagFileName, TagLoadError> {
        if self.name.is_empty() {
            return Err(TagLoadError::NoReference);
        }
        let (code, group) = match self.group {
            Group::None | Group::Code(u32::MAX) => return Err(TagLoadError::NoReference),
            // Zero is no group: `TagKey::KIT_FILE`.
            Group::Code(code) => match group_name(groups, code) {
                Some(name) if code != TagKey::KIT_FILE => (code, name),
                Some(_) | None => return Err(TagLoadError::UnknownGroup(format_group_tag(code))),
            },
            Group::Name(name) => match groups.group_named(name) {
                Some(code) => (code, groups.name(code).unwrap_or(name)),
                None => return Err(TagLoadError::UnknownGroup(name.to_owned())),
            },
            Group::CodeAndName(code, name) => (code, group_name(groups, code).unwrap_or(name)),
        };
        let name = blam_tags::paths::strip_extension_ignore_ascii_case(self.name, group);
        Ok(TagFileName::new(code, group, name.replace('/', "\\")))
    }
}

/// `group`'s name in the game of `groups`. Without a game there is no table; the
/// name most games give it then, which is what the file of a tag opened by
/// itself is called.
fn group_name(groups: &TagGroupTable, group: u32) -> Option<&str> {
    groups.name(group).or_else(|| {
        let no_game = groups.groups().next().is_none();
        if no_game { blam_tags::paths::group_tag_to_extension(group) } else { None }
    })
}

/// Empty: [`TagLoadError::NoReference`] when it is used.
impl<'a> From<&'a TagReference> for TagAddress<'a> {
    fn from(tag: &'a TagReference) -> Self {
        Self::new(tag.group.map_or(Group::None, Group::Code), &tag.path)
    }
}

impl<'a> From<TagReferenceAt<'a>> for TagAddress<'a> {
    fn from(tag: TagReferenceAt<'a>) -> Self {
        Self::new(Group::Code(tag.group), tag.name)
    }
}

impl<'a> From<&'a TagReferenceData> for TagAddress<'a> {
    fn from(tag: &'a TagReferenceData) -> Self {
        match &tag.group_tag_and_name {
            Some((group, name)) => Self::new(Group::Code(*group), name),
            None => Self::new(Group::None, ""),
        }
    }
}

/// `(b"hlmt", r"objects\x\y")`.
impl<'a> From<(&'a [u8; 4], &'a str)> for TagAddress<'a> {
    fn from((group, name): (&'a [u8; 4], &'a str)) -> Self {
        Self::new(Group::Code(u32::from_be_bytes(*group)), name)
    }
}

impl<'a> From<(u32, &'a str)> for TagAddress<'a> {
    fn from((group, name): (u32, &'a str)) -> Self {
        Self::new(Group::Code(group), name)
    }
}

/// The group's name in the kit's game, which is the file extension, and the
/// tag's.
impl<'a> From<(&'a str, &'a str)> for TagAddress<'a> {
    fn from((group, name): (&'a str, &'a str)) -> Self {
        Self::new(Group::Name(group), name)
    }
}

impl<'a> From<&'a TagKey> for TagAddress<'a> {
    fn from(tag: &'a TagKey) -> Self {
        Self { group: Group::Code(tag.group), name: tag.name.as_str(), store: Some(tag.store) }
    }
}

impl<'a> From<&'a TagFileName> for TagAddress<'a> {
    fn from(tag: &'a TagFileName) -> Self {
        let group = match tag.group_tag {
            0 => Group::Name(&tag.group_name),
            code => Group::CodeAndName(code, &tag.group_name),
        };
        Self::new(group, &tag.name)
    }
}

/// A finished tag. Only the load-step runner makes one, so a function that takes
/// `&LoadedTag` cannot be given a raw tag.
#[derive(Clone, Debug)]
pub struct LoadedTag(TagHandle);

impl LoadedTag {
    pub fn key(&self) -> &TagKey {
        &self.0.key
    }

    /// The raw tag's version.
    pub fn version(&self) -> &TagVersion {
        &self.0.version
    }

    pub fn arc(&self) -> &Arc<TagFile> {
        &self.0.tag
    }
}

impl std::ops::Deref for LoadedTag {
    type Target = TagFile;

    fn deref(&self) -> &TagFile {
        &self.0.tag
    }
}

/// What one job wants to tell the user. Distinct texts, given back sorted, so
/// ten workers give the same list as one.
#[derive(Clone, Default)]
pub struct LoadReport(Arc<Mutex<BTreeSet<Arc<str>>>>);

impl LoadReport {
    pub fn note(&self, note: impl Into<Arc<str>>) {
        lock(&self.0).insert(note.into());
    }

    pub fn notes(&self) -> Vec<Arc<str>> {
        lock(&self.0).iter().cloned().collect()
    }
}

/// What `mutex` holds, even after a panic. Entries are published only after
/// they have been built.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `name.extension`, as [`TagLoadError`] names a tag.
fn file_text(tag: &TagFileName) -> String {
    format!("{}.{}", tag.name, tag.group_name)
}

/// The struct at `path` under `root` (`structure/collision bsp[0]`, in
/// [`TagStruct::descend`]'s grammar) decoded as `T`, or `None` when the tag has
/// no such struct. Reports name fields under `path`.
pub fn decode_struct_at<T: TagStructDecode>(root: TagStruct<'_>, path: &str, game: GameId) -> Option<(T, DecodeReport)> {
    let at = root.descend(path)?;
    let mut cx = DecodeContext::new(game);
    let value = T::decode_struct(at, &FieldPath::ROOT.child(path), &mut cx);
    Some((value, cx.finish()))
}

/// Every element of the block at `block` under `root` (`clusters`,
/// `zone sets`, or a deeper path in [`TagStruct::field_path`]'s grammar)
/// decoded as `T`, in order, without decoding the rest of the tag. A tag with
/// no such block gives no elements and reports the block missing.
pub fn decode_block<T: TagStructDecode>(root: TagStruct<'_>, block: &str, game: GameId) -> (Vec<T>, DecodeReport) {
    let mut cx = DecodeContext::new(game);
    let Some(elements) = root.field_path(block).and_then(|f| f.as_block()) else {
        cx.report.missing.insert(block.to_owned(), 1);
        return (Vec::new(), cx.finish());
    };
    // Block elements add no segment: every element reports under the block.
    let path = FieldPath::ROOT.child(block);
    let values = elements.iter().map(|e| T::decode_struct(e, &path, &mut cx)).collect();
    (values, cx.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    use blam_tags::render_geometry::{GeometryParams, RenderGeometry};
    use blam_tags::tag_files::tag_files_sync::TagFileStamp;
    use blam_tags::tag_files::{TagFilesBackend, TagFilesError};
    use blam_tags::SkimmedFile;
    use blam_tags_definitions::scenario::scenario_definitions::{ScenarioStructureBspReference, ScenarioZoneSet};

    use crate::scenario::scenario_lightmap::LightmapBsp;

    const BITMAP: u32 = u32::from_be_bytes(*b"bitm");

    fn groups(game: GameId) -> Arc<TagGroupTable> {
        TagGroupTable::for_definitions(&test_kits::definitions_root(), game)
    }

    fn bitmap() -> TagFile {
        TagFile::new(test_kits::definitions_root().join("halo3_mcc").join("bitmap.json")).expect("the bitmap definition loads")
    }

    struct LightmapFile {
        game: GameId,
        tag: Arc<TagFile>,
        stamp: TagFileStamp,
        absent: AtomicBool,
        skims: AtomicUsize,
    }

    impl TagFilesBackend for LightmapFile {
        fn store_id(&self) -> StoreId {
            StoreId::of(self.root_directory_path(), Some(self.game), None)
        }

        fn game(&self) -> Option<GameId> {
            Some(self.game)
        }

        fn root_directory_path(&self) -> &Path {
            Path::new("test lightmap store")
        }

        fn load_from_backend(&self, _: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
            panic!("lightmap inputs should use the skim reader")
        }

        fn tag_version(&self, tag: &TagFileName) -> TagVersion {
            if tag.group_tag == u32::from_be_bytes(*b"Lbsp") && tag.name == "lightmap" && !self.absent.load(Ordering::Relaxed) {
                TagVersion::File(self.stamp)
            } else {
                TagVersion::Missing
            }
        }

        fn tag_file_read_only(&self, _: &TagFileName) -> bool {
            true
        }

        fn tag_file_path(&self, _: &TagFileName) -> Option<PathBuf> {
            None
        }

        fn tag_file_name_from_path(&self, _: &Path) -> Option<TagFileName> {
            None
        }

        fn skim_from_backend(&self, _: &TagFileName) -> Result<SkimmedFile, TagFilesError> {
            self.skims.fetch_add(1, Ordering::Relaxed);
            Ok(SkimmedFile::whole(Arc::clone(&self.tag)))
        }
    }

    fn lightmap_file(game: GameId, folder: &str, open: OpenTags) -> (TagKit, Arc<LightmapFile>, TagReference) {
        let definitions = test_kits::definitions_root();
        let layout = definitions.join(folder).join("scenario_lightmap_bsp_data.json");
        let backend = Arc::new(LightmapFile {
            game,
            tag: Arc::new(TagFile::new(&layout).unwrap()),
            stamp: TagFileStamp::of(&std::fs::metadata(&layout).unwrap(), b"lightmap fixture"),
            absent: AtomicBool::new(false),
            skims: AtomicUsize::new(0),
        });
        let instances = TagInstances::new(TagInstancesPolicy { kept_bytes: 0 });
        let store = TagStore::new(backend.clone(), instances, open);
        let kit = TagKit::new(store, definitions.into(), RuntimeTags::new(0));
        let reference = TagReference { group: Some(u32::from_be_bytes(*b"Lbsp")), path: "lightmap".to_owned() };
        (kit, backend, reference)
    }

    #[test]
    fn lightmap_and_mesh_forms_share_a_single_backend_skim_until_assembly_returns() {
        for (game, folder) in [(GameId::HaloReach, "haloreach_mcc"), (GameId::Halo4, "halo4_mcc")] {
            let (kit, backend, reference) = lightmap_file(game, folder, OpenTags::default());
            let tags = kit.tags_with_load_stats();
            let key = tags.key(&reference).unwrap();
            let escaped = tags.with_shared_skim(&reference, |scoped| {
                let lightmap = scoped.runtime::<LightmapBsp>(&reference, &()).unwrap();
                assert_eq!(lightmap.mesh_count, 0);
                // The empty geometry still opens its source before reporting
                // that there are no meshes. Ask by key, as the level does.
                let geometry = scoped.runtime::<RenderGeometry>(&key, &GeometryParams::level());
                assert!(matches!(geometry, Err(TagLoadError::NotUsable { .. })));
                assert_eq!(scoped.load_stats().unwrap().skim_requests, 2);
                assert_eq!(backend.skims.load(Ordering::Relaxed), 1);
                assert!(matches!(scoped.skim((b"Lbsp", "another")), Err(TagLoadError::NotFound { .. })));
                scoped.clone()
            });
            escaped.skim(&reference).unwrap();
            assert_eq!(backend.skims.load(Ordering::Relaxed), 2, "the slot did not outlive assembly");
            assert!(tags.finish().get(&key).is_some_and(|version| version.same(&TagVersion::File(backend.stamp))));
        }
    }

    #[test]
    fn a_shared_skim_respects_file_changes_cancellation_and_open_documents() {
        let open = OpenTags::default();
        let (kit, backend, reference) = lightmap_file(GameId::HaloReach, "haloreach_mcc", open.clone());
        let tags = kit.tags();
        tags.with_shared_skim(&reference, |scoped| {
            scoped.skim(&reference).unwrap();
            backend.absent.store(true, Ordering::Relaxed);
            assert!(matches!(scoped.skim(&reference), Err(TagLoadError::Changed { .. })));
            scoped.view().cancel();
            assert!(matches!(scoped.skim(&reference), Err(TagLoadError::Cancelled)));
        });
        backend.absent.store(false, Ordering::Relaxed);
        let before = backend.skims.load(Ordering::Relaxed);
        test_kits::open_document(&kit, &open, *b"Lbsp", &reference.path, TagFile::clone(&backend.tag));
        let draft = kit.tags();
        draft.with_shared_skim(&reference, |scoped| {
            assert!(matches!(scoped.skim(&reference).unwrap().version(), TagVersion::Document { .. }));
            assert!(matches!(scoped.skim(&reference).unwrap().version(), TagVersion::Document { .. }));
        });
        assert_eq!(backend.skims.load(Ordering::Relaxed), before);
    }

    #[test]
    fn an_address_is_a_group_of_the_game_and_a_name_without_its_extension() {
        let halo3 = groups(GameId::Halo3);
        let expected = TagFileName::new(BITMAP, "bitmap", r"Objects\a");
        let reference = TagReference { group: Some(BITMAP), path: r"Objects\a.bitmap".to_owned() };
        assert_eq!(TagAddress::from(&reference).file_name(&halo3).unwrap(), expected);
        assert_eq!(TagAddress::from((b"bitm", "Objects/a")).file_name(&halo3).unwrap(), expected);
        assert_eq!(TagAddress::from(("bitmap", "Objects/a.BITMAP")).file_name(&halo3).unwrap(), expected);
        assert_eq!(TagAddress::from(&expected).file_name(&halo3).unwrap(), expected);
        // Only the group's own extension is one: names have dots.
        assert_eq!(TagAddress::from((BITMAP, "a.model")).file_name(&halo3).unwrap().name, "a.model");
        // The group's name is the game's own: most call this one `planar_fog`.
        let fog = TagAddress::from((b"fog ", "a")).file_name(&groups(GameId::HaloCe)).unwrap();
        assert_eq!(fog.group_name, "fog");
    }

    #[test]
    fn an_empty_reference_and_an_unknown_group_are_two_errors() {
        let halo3 = groups(GameId::Halo3);
        let error = |address: TagAddress<'_>| address.file_name(&halo3).unwrap_err();
        assert_eq!(error((&TagReference { group: None, path: String::new() }).into()), TagLoadError::NoReference);
        assert_eq!(error((b"bitm", "").into()), TagLoadError::NoReference);
        assert_eq!(error((u32::MAX, "a").into()), TagLoadError::NoReference);
        assert_eq!(error(("no such group", "a").into()), TagLoadError::UnknownGroup("no such group".to_owned()));
        assert!(matches!(error((TagKey::KIT_FILE, "a").into()), TagLoadError::UnknownGroup(_)));
    }

    /// One tag, however it is spelled, and missing ones are on the list too.
    #[test]
    fn a_job_lists_each_tag_it_asked_for_once() {
        let kit = test_kits::documents(GameId::Halo3, vec![(b"bitm", r"a\b", bitmap())]);
        let tags = kit.tags();
        let raw = tags.raw((b"bitm", "A/B")).unwrap();
        assert!(Arc::ptr_eq(&raw.tag, &tags.raw(("bitmap", r"a\b.bitmap")).unwrap().tag));
        assert!(Arc::ptr_eq(&raw.tag, tags.tag(&raw.key).unwrap().arc()), "no step changes a bitmap");
        assert!(!tags.exists((b"bitm", "missing")));
        assert!(tags.noted(tags.raw((b"bitm", ""))).is_none());
        assert!(tags.report().notes().is_empty(), "an empty reference is no problem");
        assert!(tags.noted(tags.raw((b"bitm", "missing"))).is_none());
        assert_eq!(tags.report().notes().len(), 1);
        let read = tags.finish();
        assert_eq!(read.len(), 2);
        assert!(read.get(&raw.key).is_some_and(|version| version.same(&raw.version)));
        assert!(read.get(&tags.key((b"bitm", "missing")).unwrap()).is_some_and(|version| matches!(version, TagVersion::Missing)));
    }

    #[test]
    fn payload_stats_count_logical_bytes_only_when_returned() {
        let mut bitmap = bitmap();
        let field = "processed pixel data";
        bitmap.root_mut().field_path_mut(field).unwrap().set(blam_tags::TagFieldData::Data(vec![10, 20, 30, 40])).unwrap();
        let kit = test_kits::documents(GameId::Halo3, vec![(b"bitm", "measured", bitmap)]);
        let tags = kit.tags_with_load_stats();
        let skim = tags.skim((b"bitm", "measured")).unwrap();
        let at = skim.root().field_path(field).unwrap().data_at().unwrap().part(1..3);
        assert_eq!(&*tags.read_data(&at).unwrap(), &[20, 30]);
        tags.view().cancel();
        assert!(matches!(tags.read_data(&at), Err(TagLoadError::Cancelled)));

        let stats = tags.load_stats().unwrap();
        assert_eq!(stats.skim_requests, 1);
        assert_eq!(stats.raw_requests, 0);
        assert_eq!(stats.payload_requests, 2);
        assert_eq!(stats.payload_bytes_returned, 2);
    }

    #[test]
    fn detached_readers_track_an_active_job_without_keeping_its_view_alive() {
        let kit = test_kits::documents(GameId::Halo3, vec![(b"bitm", "held", bitmap())]);
        let tags = kit.tags();
        let weak = tags.downgrade();
        let active = weak.active().expect("the load is active");
        let loaded = active.raw((b"bitm", "held")).expect("the available document");
        drop(active);
        assert!(tags.finish().get(&loaded.key).is_some());
        assert!(weak.active().is_none(), "a finished job cannot be resumed through its weak reader");

        let tags = kit.tags();
        let weak = tags.downgrade();
        drop(tags);
        assert!(weak.active().is_none(), "the weak reader does not own the job");
    }

    #[test]
    fn a_block_decodes_alone_and_matches_the_raw_block() {
        let Some(kit) = test_kits::kit(GameId::Halo3) else {
            return;
        };
        let tag = kit.tags().raw((b"scnr", r"levels\multi\guardian\guardian")).unwrap();
        let root = tag.root();

        let (zone_sets, _) = decode_block::<ScenarioZoneSet>(root, "zone sets", GameId::Halo3);
        let (bsps, _) = decode_block::<ScenarioStructureBspReference>(root, "structure bsps", GameId::Halo3);
        let raw = |block: &str| root.field_path(block).and_then(|field| field.as_block()).map_or(0, |block| block.len());
        assert!(!zone_sets.is_empty() && !bsps.is_empty());
        assert_eq!(zone_sets.len(), raw("zone sets"));
        assert_eq!(bsps.len(), raw("structure bsps"));

        // One element by path; past the block's end there is none.
        assert!(decode_struct_at::<ScenarioZoneSet>(root, "zone sets[0]", GameId::Halo3).is_some());
        let past = format!("zone sets[{}]", zone_sets.len());
        assert!(decode_struct_at::<ScenarioZoneSet>(root, &past, GameId::Halo3).is_none());

        // A block the tag lacks decodes to nothing and is reported missing.
        let (none, report) = decode_block::<ScenarioZoneSet>(root, "no such block", GameId::Halo3);
        assert!(none.is_empty());
        assert_eq!(report.missing.get("no such block"), Some(&1));
    }
}
