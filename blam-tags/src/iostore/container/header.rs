// Ported from trumank/retoc (MIT)
use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::io::Seek;
use std::{
    collections::BTreeMap,
    io::{Cursor, Read, SeekFrom, Write},
    marker::PhantomData,
};
use strum::FromRepr;

use crate::iostore::package::name_map::{EMappedNameType, FMappedName, FNameMap, read_name_batch_parts, write_name_batch_parts};
use crate::iostore::package::ser::*;
use crate::iostore::package::ue_types::{FIoContainerId, FPackageId, FSHAHash};

/// Why a package-store change was refused. Each is a container the game
/// could not resolve, so the change is refused rather than made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreError {
    /// The package already has a store entry.
    AlreadyPresent(FPackageId),
    /// The package has no store entry.
    Missing(FPackageId),
    /// A redirect's source is this id. The loader asks for a redirect before
    /// it asks the store, so a package stored under it would be unreachable.
    RedirectSource(FPackageId),
    /// The redirect's source is a package in the store, which the redirect
    /// would shadow.
    LiveRedirectSource(FPackageId),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::AlreadyPresent(id) => write!(f, "package {id} is already in the package store"),
            StoreError::Missing(id) => write!(f, "package {id} is not in the package store"),
            StoreError::RedirectSource(id) => {
                write!(f, "package {id} is the source of a redirect, which would shadow it")
            }
            StoreError::LiveRedirectSource(id) => {
                write!(f, "package {id} is in the package store, so a redirect from it would shadow it")
            }
        }
    }
}

impl std::error::Error for StoreError {}

#[derive(Debug, PartialEq)]
pub struct FIoContainerHeader {
    pub version: EIoContainerHeaderVersion,
    pub container_id: FIoContainerId,
    packages: StoreEntries,
    optional_segment_package_ids: Vec<FPackageId>,
    optional_segment_store_entries: Vec<u8>,
    redirect_name_map: FNameMap,
    localized_packages: Vec<FIoContainerHeaderLocalizedPackage>,
    package_redirects: Vec<FIoContainerHeaderPackageRedirect>,
    soft_package_references: Option<FIoContainerHeaderSoftPackageReferences>,
    // Legacy UE4 culture map (also known as localized package map) and package redirects (without source package name information)
    legacy_culture_package_map: FCulturePackageMap,
    legacy_package_redirects: Vec<LegacyContainerHeaderPackageRedirect>,
    // HashSet for IDs of the localized packages, since they only need to be added once
    localized_source_package_ids: HashSet<FPackageId>,
    // Package redirect lookup table, from source package ID to the redirected package ID
    package_redirect_lookup: HashMap<FPackageId, FPackageId>,
}
impl Readable for FIoContainerHeader {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Self::deserialize(s, None)
    }
}
impl FIoContainerHeader {
    pub fn deserialize<S: Read>(s: &mut S, version_override: Option<EIoContainerHeaderVersion>) -> Result<Self> {
        let signature: u32 = s.de()?;
        let version: EIoContainerHeaderVersion;
        
        // if first 4 bytes are not MAGIC then header version must be Initial or earlier
        // if version override > Initial, then first 4 bytes must be MAGIC, and version must be known
        let override_is_legacy = version_override.is_some_and(|v| v <= EIoContainerHeaderVersion::Initial);
        if !override_is_legacy && version_override.is_some() && signature != Self::MAGIC {
            anyhow::bail!(
                "container header has no magic, but version {:?} was asked for",
                version_override
            );
        }
        let container_id = if override_is_legacy || signature != Self::MAGIC {
            version = version_override.unwrap_or(EIoContainerHeaderVersion::Initial);
            let mut id = [0; 8];
            id[0..4].copy_from_slice(&signature.to_le_bytes());
            id[4..8].copy_from_slice(&s.de::<[u8; 4]>()?);
            FIoContainerId(u64::from_le_bytes(id))
        } else {
            version = s.de()?;
            // The header is file data, so a mismatch is an error to report,
            // not an invariant to panic on.
            if let Some(expected) = version_override
                && expected != version
            {
                anyhow::bail!("container header is version {version:?}, but {expected:?} was asked for");
            }
            s.de()?
        };

        if version < EIoContainerHeaderVersion::OptionalSegmentPackages {
            let _package_count: u32 = s.de()?;
        }

        let mut new = Self::new(version, container_id);

        if version <= EIoContainerHeaderVersion::Initial {
            let names_buffer: Vec<u8> = s.de()?;
            let _name_hashes_buffer: Vec<u8> = s.de()?;
            let names = read_name_batch_parts(&names_buffer)?;

            // Create local name map for this container. This map should always be empty in legacy UE4 containers
            new.redirect_name_map = FNameMap::create_from_names(EMappedNameType::Container, names);
        }

        new.packages = StoreEntries::deserialize(s, version)?;

        if version > EIoContainerHeaderVersion::Initial {
            if version >= EIoContainerHeaderVersion::OptionalSegmentPackages {
                new.optional_segment_package_ids = s.de()?;
                new.optional_segment_store_entries = s.de()?;
            }

            new.redirect_name_map = FNameMap::deserialize(s, EMappedNameType::Container)?;
            new.localized_packages = s.de()?;
            new.package_redirects = s.de()?;

            // Populate Source Package IDs of localized packages from the list we just read.
            // From `localized_packages`, not `package_redirects`: the two are different lists
            // that happen to share a field name, so reading the wrong one compiles and then
            // reports every redirect's source as a localized package. Renaming installs
            // redirects, and both rename and delete refuse a localized source -- so a package
            // that was renamed once became one this crate would not move or retire again.
            new.localized_source_package_ids = new.localized_packages.iter().map(|x| x.source_package_id).collect();

            // Populate package redirects lookup from the package redirect list
            new.package_redirect_lookup.reserve(new.package_redirects.len());
            for redirect_entry in &new.package_redirects {
                new.package_redirect_lookup.insert(redirect_entry.source_package_id, redirect_entry.target_package_id);
            }
        } else {
            new.legacy_culture_package_map = s.de()?;
            new.legacy_package_redirects = s.de()?;

            // Populate package redirects lookup from the legacy package redirect list
            new.package_redirect_lookup.reserve(new.legacy_package_redirects.len());
            for redirect_entry in &new.legacy_package_redirects {
                new.package_redirect_lookup.insert(redirect_entry.source_package_id, redirect_entry.target_package_id);
            }
        }

        if version >= EIoContainerHeaderVersion::SoftPackageReferences {
            if version >= EIoContainerHeaderVersion::SoftPackageReferencesOffset {
                let soft_package_references_serial_info: FIoContainerHeaderSerialInfo = s.de()?;
                if soft_package_references_serial_info.size > 0 {
                    let has_soft_package_references: bool = s.de()?;
                    if has_soft_package_references {
                        new.soft_package_references = Some(s.de()?);
                    }
                }
            } else {
                let has_soft_package_references: bool = s.de()?;
                if has_soft_package_references {
                    new.soft_package_references = Some(s.de()?);
                }
            }
        }

        Ok(new)
    }
    pub fn serialize<S: Write + Seek>(&self, s: &mut S) -> Result<()> {
        if self.version > EIoContainerHeaderVersion::Initial {
            s.ser(&Self::MAGIC)?;
            s.ser(&self.version)?;
        }
        s.ser(&self.container_id)?;

        if self.version < EIoContainerHeaderVersion::OptionalSegmentPackages {
            s.ser(&(self.packages.0.len() as u32))?;
        }

        if self.version <= EIoContainerHeaderVersion::Initial {
            // Serialize container local name map. This map is generally empty in legacy UE4 containers because there are no fields that write to it
            let (names_buffer, name_hashes_buffer) = write_name_batch_parts(&self.redirect_name_map.copy_raw_names())?;
            s.ser(&names_buffer)?;
            s.ser(&name_hashes_buffer)?;
        }

        self.packages.serialize(s, self.version)?;

        if self.version > EIoContainerHeaderVersion::Initial {
            if self.version >= EIoContainerHeaderVersion::OptionalSegmentPackages {
                s.ser(&self.optional_segment_package_ids)?;
                s.ser(&self.optional_segment_store_entries)?;
            }

            self.redirect_name_map.serialize(s)?;
            s.ser(&self.localized_packages)?;
            s.ser(&self.package_redirects)?;
        } else {
            s.ser(&self.legacy_culture_package_map)?;
            s.ser(&self.legacy_package_redirects)?;
        }

        if self.version >= EIoContainerHeaderVersion::SoftPackageReferences {
            if self.version >= EIoContainerHeaderVersion::SoftPackageReferencesOffset {
                let serial_info_offset = s.stream_position()?;
                let mut soft_package_references_serial_info = FIoContainerHeaderSerialInfo::default();
                s.ser(&soft_package_references_serial_info)?;

                soft_package_references_serial_info.offset = s.stream_position()? as i64;
                s.ser(&self.soft_package_references.is_some())?;
                if let Some(soft_package_references) = &self.soft_package_references {
                    s.ser(soft_package_references)?;
                }
                soft_package_references_serial_info.size = s.stream_position()? as i64 - soft_package_references_serial_info.offset;

                let soft_package_references_end_offset = s.stream_position()?;
                s.seek(SeekFrom::Start(serial_info_offset))?;
                s.ser(&soft_package_references_serial_info)?;
                s.seek(SeekFrom::Start(soft_package_references_end_offset))?;
            } else {
                s.ser(&self.soft_package_references.is_some())?;
                if let Some(soft_package_references) = &self.soft_package_references {
                    s.ser(soft_package_references)?;
                }
            }
        }

        Ok(())
    }
}
impl FIoContainerHeader {
    const MAGIC: u32 = 0x496f436e;

    pub fn new(version: EIoContainerHeaderVersion, container_id: FIoContainerId) -> Self {
        Self {
            version,
            container_id,
            packages: StoreEntries::default(),
            optional_segment_package_ids: vec![],
            optional_segment_store_entries: vec![],
            redirect_name_map: FNameMap::default(),
            localized_packages: vec![],
            package_redirects: vec![],
            soft_package_references: None,
            legacy_culture_package_map: FCulturePackageMap::default(),
            legacy_package_redirects: vec![],
            localized_source_package_ids: HashSet::new(),
            package_redirect_lookup: HashMap::new(),
        }
    }

    /// Add a package that is not yet in the store.
    ///
    /// Refuses an id that already has an entry (replacing one is
    /// [`replace_store_entry`](Self::replace_store_entry)) and an id that is a
    /// redirect's source: the loader asks for a redirect before it asks the
    /// store, so the new package would be unreachable. Moving a package back
    /// to a name it was renamed away from is [`rename_package`](Self::rename_package),
    /// which drops that redirect itself.
    pub fn insert_package(&mut self, package_id: FPackageId, store_entry: StoreEntry) -> std::result::Result<(), StoreError> {
        if self.contains_package(package_id) {
            return Err(StoreError::AlreadyPresent(package_id));
        }
        if self.package_redirect_lookup.contains_key(&package_id) {
            return Err(StoreError::RedirectSource(package_id));
        }
        self.packages.0.insert(package_id, store_entry);
        Ok(())
    }

    /// Replace the entry of a package already in the store, returning the old
    /// one. A package that is not there is refused: this edits, it never adds.
    pub fn replace_store_entry(&mut self, package_id: FPackageId, store_entry: StoreEntry) -> std::result::Result<StoreEntry, StoreError> {
        match self.packages.0.get_mut(&package_id) {
            Some(entry) => Ok(std::mem::replace(entry, store_entry)),
            None => Err(StoreError::Missing(package_id)),
        }
    }

    /// Move the package stored under `old_package_name` to `new_package_id`,
    /// carrying its entry across, and return that entry.
    ///
    /// Every redirect that pointed at the old id follows it (so a package can
    /// be renamed more than once), a redirect whose source is the new id is
    /// dropped (so a move back, `A -> B` then `B -> A`, leaves no self-loop),
    /// and with `keep_redirect` the old name is redirected to the new id so
    /// references to it still resolve. Refuses a destination already in the
    /// store and a source that is not.
    pub fn rename_package(&mut self, old_package_name: &str, new_package_id: FPackageId, keep_redirect: bool) -> std::result::Result<StoreEntry, StoreError> {
        let old_package_id = FPackageId::from_name(old_package_name);
        if self.contains_package(new_package_id) {
            return Err(StoreError::AlreadyPresent(new_package_id));
        }
        let entry = self.packages.0.remove(&old_package_id).ok_or(StoreError::Missing(old_package_id))?;
        self.retarget_package_redirect(old_package_id, new_package_id);
        self.packages.0.insert(new_package_id, entry.clone());
        if keep_redirect {
            self.add_package_redirect(old_package_name, new_package_id)?;
        }
        Ok(entry)
    }

    pub fn add_localized_package(&mut self, package_culture: &str, source_package_name: &str, localized_package_id: FPackageId) {
        let source_package_id = FPackageId::from_name(source_package_name);

        // New style localized packages do not track the localized package IDs, they only track the list of packages that are localized. Actual Package IDs for localized packages
        // are derived in runtime from package names. So we only need to create a single entry in the localized packages for each package
        if self.version > EIoContainerHeaderVersion::Initial {
            if !self.localized_source_package_ids.contains(&source_package_id) {
                let source_package_mapped_name = self.redirect_name_map.store(source_package_name);

                self.localized_source_package_ids.insert(source_package_id);
                self.localized_packages.push(FIoContainerHeaderLocalizedPackage {
                    source_package_id,
                    source_package_name: source_package_mapped_name,
                });
            }
        } else {
            // Old style localized packages. They track individual packages and their localized variants for each culture
            // Key in the culture package map is the culture name, values are mappings of source package ID to localized package ID
            let culture_localized_packages = self.legacy_culture_package_map.0.entry(package_culture.to_string()).or_default();
            culture_localized_packages.push((source_package_id, localized_package_id));
        }
    }

    /// Redirect `source_package_name` to `redirect_package_id`, replacing any
    /// redirect that source already had: one source resolves to one target,
    /// and a second entry would only pile up beside the first.
    ///
    /// Refuses a source that is itself in the store: the loader would follow
    /// the redirect and never reach the package.
    pub fn add_package_redirect(&mut self, source_package_name: &str, redirect_package_id: FPackageId) -> std::result::Result<(), StoreError> {
        let source_package_id = FPackageId::from_name(source_package_name);
        if self.contains_package(source_package_id) {
            return Err(StoreError::LiveRedirectSource(source_package_id));
        }
        self.remove_package_redirect(source_package_id);

        // New style redirects track the package name as well as it's package ID
        if self.version > EIoContainerHeaderVersion::Initial {
            let source_package_name = self.redirect_name_map.store(source_package_name);

            self.package_redirects.push(FIoContainerHeaderPackageRedirect {
                source_package_id,
                source_package_name,
                target_package_id: redirect_package_id,
            });
            self.package_redirect_lookup.insert(source_package_id, redirect_package_id);
        } else {
            // Old style redirects only track bare source package ID and redirect package ID
            self.legacy_package_redirects.push(LegacyContainerHeaderPackageRedirect {
                source_package_id,
                target_package_id: redirect_package_id,
            });
            self.package_redirect_lookup.insert(source_package_id, redirect_package_id);
        }
        Ok(())
    }

    pub fn lookup_package_redirect(&self, source_package_id: FPackageId) -> Option<FPackageId> {
        self.package_redirect_lookup.get(&source_package_id).copied()
    }

    /// The store entry for `package_id`, borrowed.
    pub fn store_entry(&self, package_id: FPackageId) -> Option<&StoreEntry> {
        self.packages.0.get(&package_id)
    }

    /// Whether the package store holds `package_id`.
    pub fn contains_package(&self, package_id: FPackageId) -> bool {
        self.packages.0.contains_key(&package_id)
    }

    /// Every other package in this container whose store entry lists
    /// `package_id` among its `imported_packages` — the header's own record of
    /// who imports whom. Removing or renaming `package_id` without a redirect
    /// would leave each of these with an import that resolves to nothing.
    pub fn importers_of(&self, package_id: FPackageId) -> impl Iterator<Item = FPackageId> + '_ {
        self.packages.0.iter().filter_map(move |(&other, entry)| {
            (other != package_id && entry.imported_packages.contains(&package_id)).then_some(other)
        })
    }

    /// Drop a package's store entry, reporting whether one was there.
    ///
    /// Serialization rebuilds the count, the key list and every
    /// `offset_to_data_from_this` from the map, so removing a key is complete on
    /// its own — but only for the store. The members below are keyed by
    /// store-entry *ordinal* or by package id, and callers that remove a package
    /// have to check them separately.
    pub fn remove_package(&mut self, package_id: FPackageId) -> bool {
        self.packages.0.remove(&package_id).is_some()
    }

    /// Point every redirect that currently targets `from` at `to` instead.
    ///
    /// Returns how many moved. Without this a package could be renamed once and
    /// never again: renaming A to B installs a redirect targeting B, and the
    /// next rename would find B redirected-to and refuse rather than leave the
    /// first redirect dangling. Collapsing `A → B → C` to `A → C, B → C` keeps
    /// every name that ever pointed here resolving.
    ///
    /// A redirect whose *source* is `to` is dropped first: `to` is where the
    /// package now lives, and a redirect away from it would shadow it (and a
    /// move back, `A -> B` then `B -> A`, would otherwise leave the self-loop
    /// `A -> A`).
    pub fn retarget_package_redirect(&mut self, from: FPackageId, to: FPackageId) -> usize {
        self.remove_package_redirect(to);
        let mut moved = 0;
        for redirect in &mut self.package_redirects {
            if redirect.target_package_id == from {
                redirect.target_package_id = to;
                moved += 1;
            }
        }
        for redirect in &mut self.legacy_package_redirects {
            if redirect.target_package_id == from {
                redirect.target_package_id = to;
                moved += 1;
            }
        }
        for target in self.package_redirect_lookup.values_mut() {
            if *target == from {
                *target = to;
            }
        }
        moved
    }

    /// Drop the redirect whose *source* is `source_package_id`, if any.
    ///
    /// Safe with respect to `redirect_name_map`: names are addressed by
    /// `FMappedName` index and the map is serialized whole, so an orphaned name
    /// costs bytes and nothing else. Removing it would renumber every index
    /// after it, which is the opposite of safe.
    pub fn remove_package_redirect(&mut self, source_package_id: FPackageId) -> bool {
        let before = self.package_redirects.len() + self.legacy_package_redirects.len();
        self.package_redirects
            .retain(|redirect| redirect.source_package_id != source_package_id);
        self.legacy_package_redirects
            .retain(|redirect| redirect.source_package_id != source_package_id);
        self.package_redirect_lookup.remove(&source_package_id);
        before != self.package_redirects.len() + self.legacy_package_redirects.len()
    }

    /// How many packages the soft-package-reference block declares.
    ///
    /// Separate from [`has_soft_package_references`](Self::has_soft_package_references),
    /// which is what the in-place writers refuse on: that refuses any block,
    /// empty or not. An empty block has no ordinals to desync, so this count is
    /// what a narrower refusal would consult; today only the corpus census
    /// reads it.
    pub fn soft_package_reference_count(&self) -> usize {
        self.soft_package_references
            .as_ref()
            .map(|refs| refs.package_indices.len())
            .unwrap_or_default()
    }

    /// Whether a soft-package-reference block is present.
    ///
    /// Its `package_indices` buffer is keyed by store-entry ordinal, and the
    /// store is a `BTreeMap` over `FPackageId` — so adding or removing any
    /// package renumbers ordinals that this block, round-tripped verbatim, does
    /// not follow. Mutating the store of such a container is refused rather than
    /// reasoned about.
    pub fn has_soft_package_references(&self) -> bool {
        self.soft_package_references.is_some()
    }

    /// Whether the optional segment declares any package. Its two parallel
    /// arrays have the same ordinal coupling as the soft references.
    pub fn has_optional_segment(&self) -> bool {
        !self.optional_segment_package_ids.is_empty()
    }

    /// Why adding or removing a store entry would corrupt this header, if it
    /// would.
    ///
    /// The soft-package-reference block and the optional segment are keyed by
    /// store-entry ordinal, and the store is ordered by package id, so adding a
    /// package renumbers them exactly as removing one does. Every path that
    /// changes the set of packages refuses such a header the same way.
    pub fn store_mutation_hazard(&self) -> Option<&'static str> {
        if self.has_soft_package_references() {
            return Some("container header carries soft package references");
        }
        if self.has_optional_segment() {
            return Some("container header carries an optional segment");
        }
        None
    }

    /// Whether any redirect, new-style or legacy, points at `package_id`.
    /// Removing its target would leave the redirect resolving to nothing.
    pub fn redirects_to(&self, package_id: FPackageId) -> bool {
        self.package_redirects
            .iter()
            .any(|redirect| redirect.target_package_id == package_id)
            || self
                .legacy_package_redirects
                .iter()
                .any(|redirect| redirect.target_package_id == package_id)
            || self
                .package_redirect_lookup
                .values()
                .any(|target| *target == package_id)
    }

    /// Whether `package_id` is registered as a localized source package, in
    /// either the new list or the legacy culture map.
    pub fn is_localized_source(&self, package_id: FPackageId) -> bool {
        self.localized_source_package_ids.contains(&package_id)
            || self.legacy_culture_package_map.0.values().any(|packages| {
                packages
                    .iter()
                    .any(|(source, localized)| *source == package_id || *localized == package_id)
            })
    }
    /// Every package id in the package store, in id order.
    pub fn package_ids(&self) -> impl ExactSizeIterator<Item = FPackageId> + '_ {
        self.packages.0.keys().copied()
    }
}

#[derive(Default, Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, FromRepr)]
#[repr(i32)]
pub enum EIoContainerHeaderVersion {
    PreInitial = -1,
    Initial = 0,
    LocalizedPackages = 1,
    OptionalSegmentPackages = 2,
    NoExportInfo = 3,
    SoftPackageReferences = 4,
    #[default]
    SoftPackageReferencesOffset = 5,
}
impl Readable for EIoContainerHeaderVersion {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        let value = s.de()?;
        Self::from_repr(value).with_context(|| format!("invalid EIoContainerHeaderVersion value: {value}"))
    }
}
impl Writeable for EIoContainerHeaderVersion {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&(*self as u32))
    }
}

#[derive(Debug, PartialEq)]
struct FIoContainerHeaderLocalizedPackage {
    source_package_id: FPackageId,
    source_package_name: FMappedName,
}
impl Readable for FIoContainerHeaderLocalizedPackage {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            source_package_id: s.de()?,
            source_package_name: s.de()?,
        })
    }
}
impl Writeable for FIoContainerHeaderLocalizedPackage {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.source_package_id)?;
        s.ser(&self.source_package_name)?;
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
struct FIoContainerHeaderPackageRedirect {
    source_package_id: FPackageId,
    target_package_id: FPackageId,
    source_package_name: FMappedName,
}
impl Readable for FIoContainerHeaderPackageRedirect {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            source_package_id: s.de()?,
            target_package_id: s.de()?,
            source_package_name: s.de()?,
        })
    }
}
impl Writeable for FIoContainerHeaderPackageRedirect {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.source_package_id)?;
        s.ser(&self.target_package_id)?;
        s.ser(&self.source_package_name)?;
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
struct FIoContainerHeaderSoftPackageReferences {
    package_ids: Vec<FPackageId>,
    package_indices: Vec<u8>,
}
impl Readable for FIoContainerHeaderSoftPackageReferences {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self { package_ids: s.de()?, package_indices: s.de()? })
    }
}
impl Writeable for FIoContainerHeaderSoftPackageReferences {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.package_ids)?;
        s.ser(&self.package_indices)?;
        Ok(())
    }
}

#[derive(Debug, PartialEq, Default)]
struct FIoContainerHeaderSerialInfo {
    offset: i64,
    size: i64,
}
impl Readable for FIoContainerHeaderSerialInfo {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self { offset: s.de()?, size: s.de()? })
    }
}
impl Writeable for FIoContainerHeaderSerialInfo {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.offset)?;
        s.ser(&self.size)?;
        Ok(())
    }
}

// Used for UE4.27 package redirects that do not provide a source package name
#[derive(Debug, PartialEq)]
struct LegacyContainerHeaderPackageRedirect {
    source_package_id: FPackageId,
    target_package_id: FPackageId,
}
impl Readable for LegacyContainerHeaderPackageRedirect {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self { source_package_id: s.de()?, target_package_id: s.de()? })
    }
}
impl Writeable for LegacyContainerHeaderPackageRedirect {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.source_package_id)?;
        s.ser(&self.target_package_id)?;
        Ok(())
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct StoreEntry {
    // version == EIoContainerHeaderVersion::NoExportInfo
    pub export_bundles_size: u64,
    pub load_order: u32,

    // version < EIoContainerHeaderVersion::NoExportInfo
    pub export_count: i32,
    pub export_bundle_count: i32,

    pub imported_packages: Vec<FPackageId>,
    pub shader_map_hashes: Vec<FSHAHash>,
}

impl StoreEntry {
    /// The entry a rebuilt package needs, given the one it is replacing.
    ///
    /// The imports are the rebuilt package's own: an edit that adds an import
    /// must declare it here, or the game cannot resolve it. Shader map hashes
    /// are not in a UE 5.5 package at all — they live only in the store — so
    /// the previous entry's are carried unless the rebuilt header has its own.
    /// Everything else is carried from `previous`; at the container header
    /// version Campaign Evolved ships, nothing else is stored.
    pub fn rebuilt_from(header: &crate::iostore::package::zen::FZenPackageHeader, previous: &StoreEntry) -> StoreEntry {
        StoreEntry {
            imported_packages: header.imported_packages.clone(),
            shader_map_hashes: if header.shader_map_hashes.is_empty() {
                previous.shader_map_hashes.clone()
            } else {
                header.shader_map_hashes.clone()
            },
            ..previous.clone()
        }
    }

    /// This entry as a container header of `version` reads it back: the
    /// fields that version does not write come back as zero or empty, as
    /// `FFilePackageStoreEntry::serialize` and `deserialize` decide.
    ///
    /// `export_bundles_size` and `load_order` are only written at
    /// [`EIoContainerHeaderVersion::Initial`], the export counts only below
    /// [`EIoContainerHeaderVersion::NoExportInfo`], and shader map hashes only
    /// above `Initial`. A check that a saved entry is the one installed has to
    /// compare against this, not the in-memory entry.
    pub fn as_stored(&self, version: EIoContainerHeaderVersion) -> StoreEntry {
        let initial = version == EIoContainerHeaderVersion::Initial;
        let export_info = version < EIoContainerHeaderVersion::NoExportInfo;
        StoreEntry {
            export_bundles_size: if initial { self.export_bundles_size } else { 0 },
            load_order: if initial { self.load_order } else { 0 },
            export_count: if export_info { self.export_count } else { 0 },
            export_bundle_count: if export_info { self.export_bundle_count } else { 0 },
            imported_packages: self.imported_packages.clone(),
            shader_map_hashes: if version > EIoContainerHeaderVersion::Initial {
                self.shader_map_hashes.clone()
            } else {
                Vec::new()
            },
        }
    }
}

#[derive(Debug, Default, PartialEq)]
struct StoreEntries(BTreeMap<FPackageId, StoreEntry>);
/// `(offset_of(FFilePackageStoreEntry::imported_packages), sizeof(FFilePackageStoreEntry))`
/// for a container header version: where an entry's array views sit, and how
/// far apart entries are. Read and write must agree on it, so it is one table.
fn store_entry_layout(version: EIoContainerHeaderVersion) -> (usize, usize) {
    match version {
        EIoContainerHeaderVersion::PreInitial => (8, 16),
        EIoContainerHeaderVersion::Initial => (24, 32),
        EIoContainerHeaderVersion::LocalizedPackages => (8, 24),
        EIoContainerHeaderVersion::OptionalSegmentPackages => (8, 24),
        EIoContainerHeaderVersion::NoExportInfo => (0, 16),
        EIoContainerHeaderVersion::SoftPackageReferences => (0, 16),
        EIoContainerHeaderVersion::SoftPackageReferencesOffset => (0, 16),
    }
}

impl StoreEntries {
    fn deserialize<S: Read>(s: &mut S, version: EIoContainerHeaderVersion) -> Result<Self> {
        let package_ids: Vec<FPackageId> = s.de()?;

        let buffer: Vec<u8> = s.de()?;
        let mut cur = Cursor::new(buffer);

        let (member_offset, entry_size) = store_entry_layout(version);

        let entries = read_array(package_ids.len(), &mut cur, |s| FFilePackageStoreEntry::deserialize(s, version))?;

        let entries = entries
            .into_iter()
            .enumerate()
            .map(|(i, entry)| -> Result<StoreEntry> {
                let offset = i * entry_size; // sizeof(FFilePackageStoreEntry)

                let mut new = StoreEntry {
                    export_bundles_size: entry.export_bundles_size,
                    load_order: entry.load_order,

                    export_count: entry.export_count,
                    export_bundle_count: entry.export_bundle_count,

                    ..Default::default()
                };

                let num = entry.imported_packages.array_num as usize;
                new.imported_packages = if num != 0 {
                    let offset = offset + member_offset + entry.imported_packages.offset_to_data_from_this as usize; // offset_of(FFilePackageStoreEntry::imported_packages)
                    cur.seek(SeekFrom::Start(offset as u64))?;
                    cur.de_ctx(num)?
                } else {
                    vec![]
                };

                if version > EIoContainerHeaderVersion::Initial {
                    let num = entry.shader_map_hashes.array_num as usize;
                    new.shader_map_hashes = if num != 0 {
                        let offset = offset + member_offset + entry.shader_map_hashes.offset_to_data_from_this as usize + 8; // offset_of(FFilePackageStoreEntry::shader_map_hashes)
                        cur.seek(SeekFrom::Start(offset as u64))?;
                        cur.de_ctx(num)?
                    } else {
                        vec![]
                    };
                }

                Ok(new)
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self(BTreeMap::from_iter(package_ids.into_iter().zip(entries))))
    }
    fn serialize<S: Write>(&self, s: &mut S, version: EIoContainerHeaderVersion) -> Result<()> {
        s.ser(&(self.0.len() as u32))?;
        for package_id in self.0.keys() {
            s.ser(package_id)?;
        }

        let mut buffer: Vec<u8> = vec![];
        let mut cur = Cursor::new(&mut buffer);

        let (member_offset, entry_size) = store_entry_layout(version);

        // calculate end of entries to start writing arrays
        let mut array_offset = self.0.len() * entry_size;

        for entry in self.0.values() {
            let mut ser_entry = FFilePackageStoreEntry {
                export_bundles_size: entry.export_bundles_size,
                load_order: entry.load_order,

                export_count: entry.export_count,
                export_bundle_count: entry.export_bundle_count,

                ..Default::default()
            };

            // save entry to calculate offsets and restore later
            let entry_offset = cur.position() as usize;

            // start writing arrays
            cur.set_position(array_offset as u64);

            if !entry.imported_packages.is_empty() {
                let offset = cur.position() as usize - entry_offset - member_offset;
                ser_entry.imported_packages.offset_to_data_from_this = offset as u32;
                ser_entry.imported_packages.array_num = entry.imported_packages.len() as u32;
                cur.ser_no_length(&entry.imported_packages)?;
            }
            if version > EIoContainerHeaderVersion::Initial && !entry.shader_map_hashes.is_empty() {
                let offset = cur.position() as usize - entry_offset - member_offset - 8;
                ser_entry.shader_map_hashes.offset_to_data_from_this = offset as u32;
                ser_entry.shader_map_hashes.array_num = entry.shader_map_hashes.len() as u32;
                cur.ser_no_length(&entry.shader_map_hashes)?;
            }

            // advance array_offset
            array_offset = cur.position() as usize;

            // reset cursor and write entry
            cur.set_position(entry_offset as u64);
            ser_entry.serialize(&mut cur, version)?;
        }

        s.ser::<Vec<u8>>(&buffer)?;
        Ok(())
    }
}

#[derive(Debug, Default)]
#[repr(C)]
struct TFilePackageStoreEntryCArrayView<T> {
    array_num: u32,
    offset_to_data_from_this: u32,
    _phantom: PhantomData<T>,
}
impl<T> Readable for TFilePackageStoreEntryCArrayView<T> {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            array_num: s.de()?,
            offset_to_data_from_this: s.de()?,
            _phantom: Default::default(),
        })
    }
}
impl<T> Writeable for TFilePackageStoreEntryCArrayView<T> {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.array_num)?;
        s.ser(&self.offset_to_data_from_this)?;
        Ok(())
    }
}

#[derive(Debug, Default)]
struct FFilePackageStoreEntry {
    // version == EIoContainerHeaderVersion::NoExportInfo
    export_bundles_size: u64,
    load_order: u32,

    // version < EIoContainerHeaderVersion::NoExportInfo
    export_count: i32,
    export_bundle_count: i32,

    imported_packages: TFilePackageStoreEntryCArrayView<FPackageId>,
    shader_map_hashes: TFilePackageStoreEntryCArrayView<FSHAHash>,
}
impl FFilePackageStoreEntry {
    fn deserialize<S: Read>(s: &mut S, version: EIoContainerHeaderVersion) -> Result<Self> {
        let mut entry = Self::default();

        if version == EIoContainerHeaderVersion::Initial {
            entry.export_bundles_size = s.de()?;
        }
        if version < EIoContainerHeaderVersion::NoExportInfo {
            entry.export_count = s.de()?;
            entry.export_bundle_count = s.de()?;
        }
        if version == EIoContainerHeaderVersion::Initial {
            entry.load_order = s.de()?;
            let _pad: u32 = s.de()?;
        }
        entry.imported_packages = s.de()?;
        if version > EIoContainerHeaderVersion::Initial {
            entry.shader_map_hashes = s.de()?;
        };
        Ok(entry)
    }
    fn serialize<S: Write>(&self, s: &mut S, version: EIoContainerHeaderVersion) -> Result<()> {
        if version == EIoContainerHeaderVersion::Initial {
            s.ser(&self.export_bundles_size)?;
        }
        if version < EIoContainerHeaderVersion::NoExportInfo {
            s.ser(&self.export_count)?;
            s.ser(&self.export_bundle_count)?;
        }
        if version == EIoContainerHeaderVersion::Initial {
            s.ser(&self.load_order)?;
            s.ser(&0u32)?;
        }
        s.ser(&self.imported_packages)?;
        if version > EIoContainerHeaderVersion::Initial {
            s.ser(&self.shader_map_hashes)?;
        }
        Ok(())
    }
}

#[derive(Debug, Default, PartialEq)]
struct FCulturePackageMap(BTreeMap<String, Vec<(FPackageId, FPackageId)>>);
impl Readable for FCulturePackageMap {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        let culture_package_map_len: u32 = s.de()?;
        let mut culture_package_map = BTreeMap::new();
        for _ in 0..culture_package_map_len {
            let key: String = s.de()?;
            let value: Vec<(FPackageId, FPackageId)> = read_array(s.de::<u32>()? as usize, s, |s| Ok((s.de()?, s.de()?)))?;
            culture_package_map.insert(key, value);
        }
        Ok(Self(culture_package_map))
    }
}
impl Writeable for FCulturePackageMap {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&(self.0.len() as u32))?;
        for (key, value) in &self.0 {
            s.ser(key)?;
            s.ser(&(value.len() as u32))?;
            for (a, b) in value {
                s.ser(a)?;
                s.ser(b)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> FIoContainerHeader {
        FIoContainerHeader::new(EIoContainerHeaderVersion::default(), FIoContainerId(1))
    }

    #[test]
    fn a_package_added_under_a_redirected_name_drops_the_redirect_that_would_shadow_it() {
        let mut header = header();
        let (a, b) = ("/Game/Tags/a", "/Game/Tags/b");
        let (id_a, id_b) = (FPackageId::from_name(a), FPackageId::from_name(b));
        header.insert_package(id_b, StoreEntry::default()).unwrap();
        header.add_package_redirect(a, id_b).unwrap();
        // Adding a new package under the redirected name would be shadowed by
        // the redirect, so it is refused; moving B back to A drops it.
        assert_eq!(header.insert_package(id_a, StoreEntry::default()), Err(StoreError::RedirectSource(id_a)));
        header.rename_package(b, id_a, false).unwrap();
        assert_eq!(header.lookup_package_redirect(id_a), None);
        assert!(!header.redirects_to(id_b));
        assert!(header.contains_package(id_a) && !header.contains_package(id_b));
    }

    #[test]
    fn a_move_there_and_back_leaves_no_self_loop_and_no_repeated_redirects() {
        let mut header = header();
        let (a, b) = ("/Game/Tags/a", "/Game/Tags/b");
        let (id_a, id_b) = (FPackageId::from_name(a), FPackageId::from_name(b));
        // A -> B, the way a rename records it.
        header.retarget_package_redirect(id_a, id_b);
        header.add_package_redirect(a, id_b).unwrap();
        // B -> A.
        header.retarget_package_redirect(id_b, id_a);
        header.add_package_redirect(b, id_a).unwrap();
        assert_eq!(header.lookup_package_redirect(id_a), None, "A lives at A again");
        assert_eq!(header.lookup_package_redirect(id_b), Some(id_a));
        // And A -> B once more: one redirect per source, never a self-loop.
        header.retarget_package_redirect(id_a, id_b);
        header.add_package_redirect(a, id_b).unwrap();
        assert_eq!(header.lookup_package_redirect(id_a), Some(id_b));
        assert_eq!(header.lookup_package_redirect(id_b), None);
        assert_eq!(header.package_redirects.len(), 1);
        assert!(header.package_redirects.iter().all(|r| r.source_package_id != r.target_package_id));
    }

    /// The rename round trip through the header's own API: A -> B -> A
    /// leaves no redirect at all, and A -> B -> A -> B leaves exactly one.
    #[test]
    fn renaming_there_and_back_through_rename_package_leaves_no_redirect() {
        let mut header = header();
        let (a, b) = ("/Game/Tags/a", "/Game/Tags/b");
        let (id_a, id_b) = (FPackageId::from_name(a), FPackageId::from_name(b));
        let entry = StoreEntry { imported_packages: vec![FPackageId(7)], ..Default::default() };
        header.insert_package(id_a, entry.clone()).unwrap();
        assert_eq!(header.rename_package(a, id_b, true), Ok(entry.clone()));
        assert_eq!(header.lookup_package_redirect(id_a), Some(id_b));
        assert_eq!(header.rename_package(b, id_a, true), Ok(entry.clone()));
        assert_eq!(header.lookup_package_redirect(id_a), None, "A lives at A again");
        assert_eq!(header.lookup_package_redirect(id_b), Some(id_a));
        header.rename_package(a, id_b, false).unwrap();
        assert_eq!(header.lookup_package_redirect(id_b), None);
        assert_eq!(header.lookup_package_redirect(id_a), None);
        assert_eq!(header.store_entry(id_b), Some(&entry));
        assert!(header.package_redirects.is_empty(), "{:?}", header.package_redirects);
    }

    #[test]
    fn store_changes_refuse_what_would_shadow_or_lose_a_package() {
        let mut header = header();
        let (a, b) = ("/Game/Tags/a", "/Game/Tags/b");
        let (id_a, id_b) = (FPackageId::from_name(a), FPackageId::from_name(b));
        header.insert_package(id_a, StoreEntry::default()).unwrap();
        assert_eq!(header.insert_package(id_a, StoreEntry::default()), Err(StoreError::AlreadyPresent(id_a)));
        assert_eq!(header.add_package_redirect(a, id_b), Err(StoreError::LiveRedirectSource(id_a)));
        assert_eq!(header.replace_store_entry(id_b, StoreEntry::default()), Err(StoreError::Missing(id_b)));
        assert_eq!(header.rename_package(b, id_a, false), Err(StoreError::AlreadyPresent(id_a)));
        assert_eq!(header.rename_package("/Game/Tags/c", id_b, false), Err(StoreError::Missing(FPackageId::from_name("/Game/Tags/c"))));
        let replaced = StoreEntry { load_order: 3, ..Default::default() };
        assert_eq!(header.replace_store_entry(id_a, replaced.clone()), Ok(StoreEntry::default()));
        assert_eq!(header.store_entry(id_a), Some(&replaced));
    }

    #[test]
    fn a_header_with_ordinal_keyed_blocks_refuses_store_changes() {
        let mut header = header();
        assert_eq!(header.store_mutation_hazard(), None);
        header.soft_package_references = Some(FIoContainerHeaderSoftPackageReferences { package_ids: vec![], package_indices: vec![] });
        assert!(header.store_mutation_hazard().is_some_and(|why| why.contains("soft package references")));
        header.soft_package_references = None;
        header.optional_segment_package_ids.push(FPackageId::from_name("/Game/Tags/optional"));
        assert!(header.store_mutation_hazard().is_some_and(|why| why.contains("optional segment")));
    }
}

#[cfg(test)]
mod corpus {
    use super::*;
    use crate::iostore::IoStoreArchive;
    use std::io::Cursor;
    use std::path::PathBuf;

    /// `EIoChunkType::ContainerHeader`.
    const CHUNK_TYPE_CONTAINER_HEADER: u8 = crate::iostore::EIoChunkType::ContainerHeader as u8;

    /// Report whether shipped containers carry the ordinal-keyed blocks that
    /// make adding or removing a package unsafe.
    ///
    /// A measurement, not an assertion about the game. It decides whether
    /// renaming a tag in place is possible on a shipped pak at all:
    /// `soft_package_references` and the optional segment are keyed by
    /// store-entry ordinal, and the store is a `BTreeMap` over `FPackageId`, so
    /// *adding* a package renumbers them exactly as removing one does.
    ///
    /// It matters twice over. `resolve_tag_deletion` refuses a container that
    /// carries them, but `duplicate_tag_in_place_impl` calls `add_package` with
    /// no such check -- so if shipped packs do carry a non-empty block, the
    /// duplicate path that already ships is unsound against them.
    ///
    ///   BLAM_TEST_CE_PAKS=/path/to/Meteorite/Content/Paks \
    ///     cargo test --features iostore container::header::corpus -- --ignored --nocapture
    #[test]
    #[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
    fn report_ordinal_keyed_blocks_in_shipped_containers() {
        let Ok(root) = std::env::var("BLAM_TEST_CE_PAKS") else {
            panic!("set BLAM_TEST_CE_PAKS to the game's Content/Paks");
        };
        let mut utocs: Vec<PathBuf> = std::fs::read_dir(&root)
            .expect("read paks dir")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|x| x.eq_ignore_ascii_case("utoc")))
            .filter(|path| !path.file_name().is_some_and(|n| n.eq_ignore_ascii_case("global.utoc")))
            .collect();
        utocs.sort();

        let (mut headers, mut soft, mut optional, mut locked) = (0usize, 0usize, 0usize, 0usize);
        for utoc in &utocs {
            let name = utoc.file_name().and_then(|n| n.to_str()).unwrap_or("?");
            let Ok(archive) = IoStoreArchive::open(utoc) else {
                println!("{name:<44} could not be opened");
                continue;
            };
            let mut found = false;
            for index in 0..archive.chunk_count() {
                let Ok(id) = archive.chunk_id(index) else { continue };
                if id.chunk_type() != CHUNK_TYPE_CONTAINER_HEADER {
                    continue;
                }
                found = true;
                headers += 1;
                let Ok(bytes) = archive.read_chunk(index) else {
                    println!("{name:<44} header chunk unreadable");
                    continue;
                };
                match FIoContainerHeader::deserialize(&mut Cursor::new(&bytes[..]), None) {
                    Ok(header) => {
                        let refs = header.soft_package_reference_count();
                        let segment = header.optional_segment_package_ids.len();
                        soft += usize::from(refs > 0);
                        optional += usize::from(segment > 0);
                        locked += usize::from(refs > 0 || segment > 0);
                        println!(
                            "{name:<44} version {:?}  packages {}  soft refs {refs}  optional {segment}",
                            header.version,
                            header.package_ids().len(),
                        );
                    }
                    Err(error) => println!("{name:<44} header did not parse: {error}"),
                }
            }
            if !found {
                println!("{name:<44} carries no container header");
            }
        }

        println!("\ncontainer headers read      {headers}");
        println!("with soft package refs      {soft}");
        println!("with an optional segment    {optional}");
        println!("ordinal-locked              {locked}");
        if locked > 0 {
            println!(
                "\nIn-place rename is refused on those containers -- and the in-place duplicate\n\
                 path that already ships does NOT check for this before calling add_package."
            );
        } else {
            println!("\nNo container is ordinal-locked; in-place add and remove are both open.");
        }
        assert!(headers > 0, "no container header was found under BLAM_TEST_CE_PAKS");
    }

    #[test]
    fn a_version_override_that_disagrees_with_the_file_is_an_error_not_a_panic() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&FIoContainerHeader::MAGIC.to_le_bytes());
        bytes.extend_from_slice(&(EIoContainerHeaderVersion::NoExportInfo as i32).to_le_bytes());
        bytes.extend_from_slice(&[0; 64]);
        let result = FIoContainerHeader::deserialize(
            &mut Cursor::new(&bytes[..]),
            Some(EIoContainerHeaderVersion::LocalizedPackages),
        );
        assert!(result.is_err());
    }

    #[test]
    fn a_modern_version_override_without_the_magic_is_refused_rather_than_read_as_legacy() {
        let bytes = [0u8; 64];
        let result = FIoContainerHeader::deserialize(
            &mut Cursor::new(&bytes[..]),
            Some(EIoContainerHeaderVersion::LocalizedPackages),
        );
        assert!(result.is_err());
    }
}
