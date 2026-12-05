// Ported from trumank/retoc (MIT)
use anyhow::{Result, anyhow, bail};
use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::str::FromStr;
use strum::FromRepr;

use crate::iostore::container::header::{EIoContainerHeaderVersion, StoreEntry};
use super::name_map::{EMappedNameType, break_down_name_string, read_name_batch, read_name_batch_parts, write_name_batch, write_name_batch_parts};
use super::ser::{read_array, ReadExt, Readable, WriteExt, Writeable};
use super::ue_types::{EIoStoreTocVersion, FGuid, FPackageId, FPackageObjectIndex, FSHAHash, align_u64, align_usize};
use super::name_map::{FMappedName, FNameMap};

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct FZenPackageSummary {
    pub has_versioning_info: u32,
    pub header_size: u32,
    pub name: FMappedName,
    pub source_name: FMappedName, // version == Initial
    pub package_flags: u32,
    pub cooked_header_size: u32,
    pub imported_public_export_hashes_offset: i32,
    import_map_offset: i32,
    export_map_offset: i32,
    export_bundle_entries_offset: i32,
    graph_data_offset: i32,
    dependency_bundle_headers_offset: i32,
    dependency_bundle_entries_offset: i32,
    imported_package_names_offset: i32,

    // if EIoContainerHeaderVersion == Initial
    name_map_names_offset: i32,
    name_map_names_size: i32,
    name_map_hashes_offset: i32,
    name_map_hashes_size: i32,
    graph_data_size: i32,
}
impl FZenPackageSummary {
    /// The header's sections and the offset each starts at, in file order.
    ///
    /// Read-only on purpose: every one of these is *derived* by
    /// [`FZenPackageHeader::serialize`], which seeks back and patches them once
    /// the real positions are known, so a caller that set one would only be
    /// overwritten — or, worse, believed. Exposing them as a view gives
    /// diagnostics (which section did a byte difference land in?) what it needs
    /// without implying they are inputs.
    ///
    /// The 5.6 cell import and export maps are not listed: their offsets are
    /// not in the summary.
    pub fn section_offsets(&self) -> [(&'static str, i32); 10] {
        [
            ("name-map-names", self.name_map_names_offset),
            ("name-map-hashes", self.name_map_hashes_offset),
            ("imported-public-export-hashes", self.imported_public_export_hashes_offset),
            ("import-map", self.import_map_offset),
            ("export-map", self.export_map_offset),
            ("export-bundle-entries", self.export_bundle_entries_offset),
            ("graph-data", self.graph_data_offset),
            ("dependency-bundle-headers", self.dependency_bundle_headers_offset),
            ("dependency-bundle-entries", self.dependency_bundle_entries_offset),
            ("imported-package-names", self.imported_package_names_offset),
        ]
    }

    /// Which header section a byte offset falls in — the last section that
    /// starts at or before it. `None` once past the header entirely.
    pub fn section_at(&self, at: usize) -> Option<&'static str> {
        if at >= self.header_size as usize {
            return None;
        }
        let mut best: Option<(&'static str, i32)> = None;
        for (name, off) in self.section_offsets() {
            if off > 0 && (off as usize) <= at && best.is_none_or(|(_, b)| off >= b) {
                best = Some((name, off));
            }
        }
        Some(best.map_or("summary", |(n, _)| n))
    }

    fn deserialize<S: Read>(s: &mut S, container_header_version: EIoContainerHeaderVersion) -> Result<Self> {
        let mut has_versioning_info: u32 = 0;
        let mut header_size: u32 = 0;
        if container_header_version > EIoContainerHeaderVersion::Initial {
            has_versioning_info = s.de()?;
            header_size = s.de()?;
        }
        let name: FMappedName = s.de()?;
        let mut source_name: FMappedName = Default::default();
        if container_header_version <= EIoContainerHeaderVersion::Initial {
            source_name = s.de()?;
        }
        let package_flags: u32 = s.de()?;
        let cooked_header_size: u32 = s.de()?;

        let mut imported_public_export_hashes_offset = -1;

        let mut name_map_names_offset: i32 = -1;
        let mut name_map_names_size: i32 = -1;
        let mut name_map_hashes_offset: i32 = -1;
        let mut name_map_hashes_size: i32 = -1;
        if container_header_version <= EIoContainerHeaderVersion::Initial {
            name_map_names_offset = s.de()?;
            name_map_names_size = s.de()?;
            name_map_hashes_offset = s.de()?;
            name_map_hashes_size = s.de()?;
        } else {
            imported_public_export_hashes_offset = s.de()?;
        }

        let import_map_offset: i32 = s.de()?;
        let export_map_offset: i32 = s.de()?;
        let export_bundle_entries_offset: i32 = s.de()?;

        let mut graph_data_offset: i32 = -1;
        let mut dependency_bundle_headers_offset: i32 = -1;
        let mut dependency_bundle_entries_offset: i32 = -1;
        let mut imported_package_names_offset: i32 = -1;

        // Dependency bundles are written in EIoContainerHeaderVersion::NoExportInfo and beyond, before that graph data is written
        if container_header_version >= EIoContainerHeaderVersion::NoExportInfo {
            dependency_bundle_headers_offset = s.de()?;
            dependency_bundle_entries_offset = s.de()?;
            imported_package_names_offset = s.de()?;
        } else {
            graph_data_offset = s.de()?;
        }

        let mut graph_data_size: i32 = -1;
        if container_header_version <= EIoContainerHeaderVersion::Initial {
            graph_data_size = s.de()?;
            let _pad: i32 = s.de()?;
            // Header size is GraphDataOffset + GraphDataSize
            // Both are file values, so the sum is checked rather than left to
            // overflow (debug) or sign-flip into a huge size (release).
            header_size = graph_data_offset
                .checked_add(graph_data_size)
                .and_then(|size| u32::try_from(size).ok())
                .ok_or_else(|| {
                    anyhow!("graph data offset {graph_data_offset} + size {graph_data_size} is not a header size")
                })?;
        }

        Ok(Self {
            has_versioning_info,
            header_size,
            name,
            source_name,
            package_flags,
            cooked_header_size,
            imported_public_export_hashes_offset,
            import_map_offset,
            export_map_offset,
            export_bundle_entries_offset,
            graph_data_offset,
            dependency_bundle_headers_offset,
            dependency_bundle_entries_offset,
            imported_package_names_offset,

            name_map_names_offset,
            name_map_names_size,
            name_map_hashes_offset,
            name_map_hashes_size,
            graph_data_size,
        })
    }

    fn serialize<S: Write>(&self, s: &mut S, container_header_version: EIoContainerHeaderVersion) -> Result<()> {
        if container_header_version > EIoContainerHeaderVersion::Initial {
            s.ser(&self.has_versioning_info)?;
            s.ser(&self.header_size)?;
        }

        s.ser(&self.name)?;
        if container_header_version <= EIoContainerHeaderVersion::Initial {
            s.ser(&self.source_name)?;
        }

        s.ser(&self.package_flags)?;
        s.ser(&self.cooked_header_size)?;

        if container_header_version <= EIoContainerHeaderVersion::Initial {
            s.ser(&self.name_map_names_offset)?;
            s.ser(&self.name_map_names_size)?;
            s.ser(&self.name_map_hashes_offset)?;
            s.ser(&self.name_map_hashes_size)?;
        } else {
            s.ser(&self.imported_public_export_hashes_offset)?;
        }

        s.ser(&self.import_map_offset)?;
        s.ser(&self.export_map_offset)?;
        s.ser(&self.export_bundle_entries_offset)?;

        if container_header_version >= EIoContainerHeaderVersion::NoExportInfo {
            s.ser(&self.dependency_bundle_headers_offset)?;
            s.ser(&self.dependency_bundle_entries_offset)?;
            s.ser(&self.imported_package_names_offset)?;
        } else {
            s.ser(&self.graph_data_offset)?;
        }

        if container_header_version <= EIoContainerHeaderVersion::Initial {
            s.ser(&self.graph_data_size)?;
            s.ser(&0i32)?; // pad
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, FromRepr)]
#[repr(u32)]
pub enum EZenPackageVersion {
    Initial,
    DataResourceTable,
    ImportedPackageNames,
    #[default]
    ExportDependencies,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FPackageFileVersion {
    pub file_version_ue4: i32,
    pub file_version_ue5: i32,
}
impl FPackageFileVersion {
    pub fn create_ue4(version: EUnrealEngineObjectUE4Version) -> Self {
        FPackageFileVersion { file_version_ue4: version as i32, file_version_ue5: 0 }
    }
    pub fn create_ue5(version: EUnrealEngineObjectUE5Version) -> Self {
        FPackageFileVersion {
            file_version_ue4: EUnrealEngineObjectUE4Version::CorrectLicenseeFlag as i32,
            file_version_ue5: version as i32,
        }
    }
    pub fn is_ue5(self) -> bool {
        self.file_version_ue5 != 0
    }
}
impl Readable for FPackageFileVersion {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self { file_version_ue4: s.de()?, file_version_ue5: s.de()? })
    }
}
impl Writeable for FPackageFileVersion {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.file_version_ue4)?;
        s.ser(&self.file_version_ue5)?;
        Ok(())
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct FCustomVersion {
    pub key: FGuid,
    pub version: i32,
}
impl Readable for FCustomVersion {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self { key: s.de()?, version: s.de()? })
    }
}
impl Writeable for FCustomVersion {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.key)?;
        s.ser(&self.version)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FZenPackageVersioningInfo {
    pub zen_version: EZenPackageVersion,
    pub package_file_version: FPackageFileVersion,
    pub licensee_version: i32,
    pub custom_versions: Vec<FCustomVersion>,
}
impl Readable for FZenPackageVersioningInfo {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        let zen_version_raw: u32 = s.de()?;
        Ok(Self {
            // An unknown version is corrupt input, not a reason to unwind out
            // of a parser reading third-party containers.
            zen_version: EZenPackageVersion::from_repr(zen_version_raw)
                .ok_or_else(|| anyhow!("unknown EZenPackageVersion {zen_version_raw}"))?,
            package_file_version: s.de()?,
            licensee_version: s.de()?,
            custom_versions: s.de()?,
        })
    }
}
impl Writeable for FZenPackageVersioningInfo {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        let zen_version_raw: u32 = self.zen_version as u32;
        s.ser(&zen_version_raw)?;
        s.ser(&self.package_file_version)?;
        s.ser(&self.licensee_version)?;
        s.ser(&self.custom_versions)?;
        Ok(())
    }
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
#[repr(C)] // Needed to determine the number of bulk data entries
pub struct FBulkDataMapEntry {
    pub serial_offset: i64,
    pub duplicate_serial_offset: i64,
    pub serial_size: i64,
    pub flags: u32,
    pub cooked_index: u8,
    pub pad: [u8; 3],
}
impl Readable for FBulkDataMapEntry {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            serial_offset: s.de()?,
            duplicate_serial_offset: s.de()?,
            serial_size: s.de()?,
            flags: s.de()?,
            cooked_index: s.de()?,
            pad: s.de()?,
        })
    }
}
impl Writeable for FBulkDataMapEntry {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.serial_offset)?;
        s.ser(&self.duplicate_serial_offset)?;
        s.ser(&self.serial_size)?;
        s.ser(&self.flags)?;
        s.ser(&self.cooked_index)?;
        s.ser(&self.pad)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, FromRepr)]
#[repr(u8)]
pub enum EExportFilterFlags {
    None = 0,
    NotForClient = 1,
    NotForServer = 2,
}

/// An export's `EObjectFlags` (ObjectMacros.h), as the raw bits it stores.
///
/// Only the flags this crate interprets are named; any other bit is kept and
/// written back as it was read. [`EObjectFlags::NAMED`] lists the named ones
/// with their Unreal labels, for anything that displays or edits them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EObjectFlags(pub u32);

impl EObjectFlags {
    pub const PUBLIC: Self = Self(0x0000_0001);
    pub const STANDALONE: Self = Self(0x0000_0002);
    pub const TRANSACTIONAL: Self = Self(0x0000_0008);
    pub const CLASS_DEFAULT_OBJECT: Self = Self(0x0000_0010);
    pub const ARCHETYPE_OBJECT: Self = Self(0x0000_0020);

    /// The named flags with their Unreal names (`RF_` dropped), in bit order.
    pub const NAMED: [(Self, &'static str); 5] = [
        (Self::PUBLIC, "Public"),
        (Self::STANDALONE, "Standalone"),
        (Self::TRANSACTIONAL, "Transactional"),
        (Self::CLASS_DEFAULT_OBJECT, "ClassDefaultObject"),
        (Self::ARCHETYPE_OBJECT, "ArchetypeObject"),
    ];

    /// The raw bits.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Whether every bit of `other` is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether any bit of `other` is set.
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// `UObject::IsTemplate()`: a class default object or an archetype.
    pub const fn is_template(self) -> bool {
        self.intersects(Self(Self::CLASS_DEFAULT_OBJECT.0 | Self::ARCHETYPE_OBJECT.0))
    }
}

impl std::ops::BitOr for EObjectFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(C)] // Needed to determine the number of export entries
pub struct FExportMapEntry {
    pub cooked_serial_offset: u64,
    pub cooked_serial_size: u64,
    pub object_name: FMappedName,
    pub outer_index: FPackageObjectIndex,
    pub class_index: FPackageObjectIndex,
    pub super_index: FPackageObjectIndex,
    pub template_index: FPackageObjectIndex,
    pub public_export_hash: u64,
    pub object_flags: u32,
    // Contrary to the popular belief and the name of this field, this is not in fact bitflags - this is just a single enum value
    pub filter_flags: EExportFilterFlags,
    pub padding: [u8; 3],
}
impl Readable for FExportMapEntry {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            cooked_serial_offset: s.de()?,
            cooked_serial_size: s.de()?,
            object_name: s.de()?,
            outer_index: s.de()?,
            class_index: s.de()?,
            super_index: s.de()?,
            template_index: s.de()?,
            public_export_hash: s.de()?,
            object_flags: s.de()?,
            filter_flags: EExportFilterFlags::from_repr(s.de()?).ok_or_else(|| anyhow!("Failed to decode filter flags"))?,
            padding: s.de()?,
        })
    }
}
impl Writeable for FExportMapEntry {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.cooked_serial_offset)?;
        s.ser(&self.cooked_serial_size)?;
        s.ser(&self.object_name)?;
        s.ser(&self.outer_index)?;
        s.ser(&self.class_index)?;
        s.ser(&self.super_index)?;
        s.ser(&self.template_index)?;
        s.ser(&self.public_export_hash)?;
        s.ser(&self.object_flags)?;
        let raw_filter_flags: u8 = self.filter_flags as u8;
        s.ser(&raw_filter_flags)?;
        s.ser(&self.padding)?;
        Ok(())
    }
}

impl FExportMapEntry {
    // Reinterprets public export hash as global import index. Only valid for legacy zen packages before UE5.0
    pub fn legacy_global_import_index(&self) -> FPackageObjectIndex {
        FPackageObjectIndex::create_from_raw(self.public_export_hash)
    }
    // Returns true if this is a public export
    pub fn is_public_export(&self) -> bool {
        // Even if this is a new style export, the risk of collision here is so low that we can check both the new style hash and the old style global import index
        // FPackageObjectIndex::create_null() returns u64 that has all bits set, and the chances of the export hash having ALL of its bits set are the same as the chances of it having none of its bits set(e.g. being 0)
        self.public_export_hash != 0 && self.legacy_global_import_index() != FPackageObjectIndex::create_null()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(C)] // Needed to determine the number of cell export entries
pub struct FCellExportMapEntry {
    pub cooked_serial_offset: u64,
    pub cooked_serial_layout_size: u64,
    pub cooked_serial_size: u64,
    pub cpp_class_info: FMappedName,
    pub public_export_hash: u64,
}
impl Readable for FCellExportMapEntry {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            cooked_serial_offset: s.de()?,
            cooked_serial_layout_size: s.de()?,
            cooked_serial_size: s.de()?,
            cpp_class_info: s.de()?,
            public_export_hash: s.de()?,
        })
    }
}
impl Writeable for FCellExportMapEntry {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.cooked_serial_offset)?;
        s.ser(&self.cooked_serial_layout_size)?;
        s.ser(&self.cooked_serial_size)?;
        s.ser(&self.cpp_class_info)?;
        s.ser(&self.public_export_hash)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, FromRepr)]
#[repr(u32)]
pub enum EExportCommandType {
    #[default]
    Create,
    Serialize,
    Count,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(C)] // Needed to determine the number of export bundle entries
pub struct FExportBundleEntry {
    pub local_export_index: u32,
    pub command_type: EExportCommandType,
}
impl Readable for FExportBundleEntry {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            local_export_index: s.de()?,
            command_type: {
                let raw: u32 = s.de()?;
                EExportCommandType::from_repr(raw)
                    .ok_or_else(|| anyhow!("unknown EExportCommandType {raw}"))?
            },
        })
    }
}
impl Writeable for FExportBundleEntry {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.local_export_index)?;
        let raw_command_type: u32 = self.command_type as u32;
        s.ser(&raw_command_type)?;
        Ok(())
    }
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
#[repr(C)] // Needed to determine the number of bundle headers
pub struct FDependencyBundleHeader {
    pub first_entry_index: i32,
    // Note that this is defined as uint32 EntryCount[ExportCommandType_Count][ExportCommandType_Count], but this is a really awkward definition to work with,
    // so here it is defined as 4 individual properties: [Create][Create], [Create][Serialize], [Serialize][Create] and [Serialize][Serialize]
    pub create_before_create_dependencies: u32,
    pub serialize_before_create_dependencies: u32,
    pub create_before_serialize_dependencies: u32,
    pub serialize_before_serialize_dependencies: u32,
}
impl Readable for FDependencyBundleHeader {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            first_entry_index: s.de()?,
            create_before_create_dependencies: s.de()?,
            serialize_before_create_dependencies: s.de()?,
            create_before_serialize_dependencies: s.de()?,
            serialize_before_serialize_dependencies: s.de()?,
        })
    }
}
impl Writeable for FDependencyBundleHeader {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.first_entry_index)?;
        s.ser(&self.create_before_create_dependencies)?;
        s.ser(&self.serialize_before_create_dependencies)?;
        s.ser(&self.create_before_serialize_dependencies)?;
        s.ser(&self.serialize_before_serialize_dependencies)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VerseScriptCell {
    /// Name of the UPackage associated with this script cell. For intrinsics this is /Script/CoreUObject
    pub associated_package_name: String,
    /// Verse path to the script cell. This is a verse format path and not an object path
    pub verse_path: String,
}
impl Display for VerseScriptCell {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}!{}", self.associated_package_name, self.verse_path)
    }
}
impl FromStr for VerseScriptCell {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (package_name, verse_path) = s.split_once('!').ok_or_else(|| anyhow!("Verse cell format must be '<package_name>!<verse_path>'"))?;
        Ok(VerseScriptCell {
            associated_package_name: package_name.to_string(),
            verse_path: verse_path.to_string(),
        })
    }
}

/// This is similar to FGlobalImportStore in UE, except that it only handles Verse ScriptCells.
/// ScriptObjects are handled by scriptobjects.bin which is more accurate and contains game specific extensions
/// Verse script cells are only used for VM Intrinsics currently, and as such, there are very few definitions and no game-specific ones
/// So we can just store them here, and allow adding additional intrinsics on demand if necessary
#[derive(Debug, Clone, Default)]
pub struct ZenScriptCellsStore {
    script_cells: HashMap<FPackageObjectIndex, VerseScriptCell>,
}
impl ZenScriptCellsStore {
    /// Creates an empty verse script cells store
    pub fn create_empty() -> Self {
        Self::default()
    }
    /// Adds Verse VM Intrinsics to the script cells store
    pub fn add_vm_intrinsics(&mut self) {
        self.add_script_cell(VerseScriptCell {
            associated_package_name: "/Script/CoreUObject".into(),
            verse_path: "(/Verse.org/Verse/(/Verse.org/Verse:)Abs:)Native".into(),
        });
        self.add_script_cell(VerseScriptCell {
            associated_package_name: "/Script/CoreUObject".into(),
            verse_path: "(/Verse.org/Verse/(/Verse.org/Verse:)Ceil:)Native".into(),
        });
        self.add_script_cell(VerseScriptCell {
            associated_package_name: "/Script/CoreUObject".into(),
            verse_path: "(/Verse.org/Verse/(/Verse.org/Verse:)Floor:)Native".into(),
        });
        self.add_script_cell(VerseScriptCell {
            associated_package_name: "/Script/CoreUObject".into(),
            verse_path: "(/Verse.org/Verse/(/Verse.org/Verse:)ConcatenateMaps:)Native".into(),
        });
    }
    /// Adds a script cell to the store. Package object index will be automatically derived from the verse path
    pub fn add_script_cell(&mut self, script_cell: VerseScriptCell) {
        let script_object_index = FPackageObjectIndex::create_script_import_from_verse_path(&script_cell.verse_path);
        self.script_cells.insert(script_object_index, script_cell);
    }
    /// Retrieves script cell by the package object index
    pub fn find_script_cell(&self, script_object_index: &FPackageObjectIndex) -> Option<VerseScriptCell> {
        self.script_cells.get(script_object_index).cloned()
    }
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Hash)]
pub struct FPackageIndex {
    pub index: i32, // positive is index into the export map, negative is index into import map, zero is none
}
impl FPackageIndex {
    pub fn create_null() -> FPackageIndex {
        FPackageIndex { index: 0 }
    }
    pub fn create_import(import_index: u32) -> FPackageIndex {
        FPackageIndex { index: -(import_index as i32) - 1 }
    }
    pub fn create_export(export_index: u32) -> FPackageIndex {
        FPackageIndex { index: (export_index as i32) + 1 }
    }

    pub fn is_import(&self) -> bool {
        self.index < 0
    }
    pub fn is_export(&self) -> bool {
        self.index > 0
    }
    pub fn is_null(&self) -> bool {
        self.index == 0
    }

    pub fn to_import_index(self) -> u32 {
        assert!(self.index < 0);
        (-self.index - 1) as u32
    }
    pub fn to_export_index(self) -> u32 {
        assert!(self.index > 0);
        (self.index - 1) as u32
    }
}
impl Readable for FPackageIndex {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self { index: s.de()? })
    }
}
impl Writeable for FPackageIndex {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.index)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(C)] // Needed to determine the number of bundle entries
pub struct FDependencyBundleEntry {
    pub local_import_or_export_index: FPackageIndex,
}
impl Readable for FDependencyBundleEntry {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self { local_import_or_export_index: s.de()? })
    }
}
impl Writeable for FDependencyBundleEntry {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.local_import_or_export_index)?;
        Ok(())
    }
}

// Actual UE type name not known, type layout from AsyncLoading2.cpp SetupSerializedArcs on 5.2.2
#[derive(Debug, Copy, Clone, Default, Hash, PartialEq, Eq)]
pub struct FInternalDependencyArc {
    pub from_export_bundle_index: i32,
    pub to_export_bundle_index: i32,
}
impl Readable for FInternalDependencyArc {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self {
            from_export_bundle_index: s.de()?,
            to_export_bundle_index: s.de()?,
        })
    }
}
impl Writeable for FInternalDependencyArc {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.from_export_bundle_index)?;
        s.ser(&self.to_export_bundle_index)?;
        Ok(())
    }
}

// Actual UE type name not known, type layout from AsyncLoading2.cpp SetupSerializedArcs on 5.2.2
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub struct FExternalDependencyArc {
    pub from_import_index: i32,
    pub from_command_type: EExportCommandType,
    pub to_export_bundle_index: i32,
}
impl Readable for FExternalDependencyArc {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        let from_import_index: i32 = s.de()?;
        let from_command_type: u8 = s.de()?;
        let to_export_bundle_index: i32 = s.de()?;

        Ok(Self {
            from_import_index,
            // EExportCommandType serialization is inconsistent: it is serialized as uint8 in external arcs, but as uint32 in export bundle entries
            from_command_type: EExportCommandType::from_repr(from_command_type as u32)
                .ok_or_else(|| anyhow!("unknown EExportCommandType {from_command_type}"))?,
            to_export_bundle_index,
        })
    }
}
impl Writeable for FExternalDependencyArc {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.from_import_index)?;
        // EExportCommandType serialization is inconsistent: it is serialized as uint8 in external arcs, but as uint32 in export bundle entries
        let raw_from_command_type: u8 = self.from_command_type as u8;
        s.ser(&raw_from_command_type)?;
        s.ser(&self.to_export_bundle_index)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExternalPackageDependency {
    pub from_package_id: FPackageId,
    // External dependency arcs link an import from this package to an export bundle in this package
    pub external_dependency_arcs: Vec<FExternalDependencyArc>,
    // Legacy dependency arcs link export bundle in imported package to an export bundle in current package
    pub legacy_dependency_arcs: Vec<FInternalDependencyArc>,
}

// Legacy, UE 5.2 and below, when there were multiple export bundles instead of just one
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
#[repr(C)] // needed to determine the offset of the arc data
pub struct FExportBundleHeader {
    // Serial offset to the first serialized export in this bundle. Each bundle begins with an export, and all serialized exports in the bundle are laid out in sequence,
    // one after another. cooked serial offset on the exports is not actually used for locating export blobs by the async loader
    // This is relative to the zen header size
    pub serial_offset: u64,
    // Index into ExportBundleEntries to the first entry belonging to this export bundle
    pub first_entry_index: u32,
    // Number of entries in this export bundle
    pub entry_count: u32,
}
impl FExportBundleHeader {
    pub fn deserialize<S: Read>(s: &mut S, container_header_version: EIoContainerHeaderVersion) -> Result<Self> {
        // For legacy UE4 packages, serial offset of the bundle is not written, it is implied because bundles are always laid out sequentially
        let serial_offset = if container_header_version > EIoContainerHeaderVersion::Initial { s.de()? } else { u64::MAX };

        Ok(Self {
            serial_offset,
            first_entry_index: s.de()?,
            entry_count: s.de()?,
        })
    }

    pub fn serialize<S: Write>(&self, s: &mut S, container_header_version: EIoContainerHeaderVersion) -> Result<()> {
        if container_header_version > EIoContainerHeaderVersion::Initial {
            s.ser(&self.serial_offset)?;
        }
        s.ser(&self.first_entry_index)?;
        s.ser(&self.entry_count)?;
        Ok(())
    }
}
impl Writeable for FExportBundleHeader {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        s.ser(&self.serial_offset)?;
        s.ser(&self.first_entry_index)?;
        s.ser(&self.entry_count)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, FromRepr)]
#[repr(i32)]
#[allow(unused)]
pub enum EUnrealEngineObjectUE5Version {
    InitialVersion = 1000,
    NamesReferencedFromExportData = 1001,
    PayloadTOC = 1002,
    OptionalResources = 1003,
    LargeWorldCoordinates = 1004,
    RemoveObjectExportPackageGUID = 1005,
    TrackObjectExportIsInherited = 1006,
    FSoftObjectPathRemoveAssetPathNames = 1007,
    AddSoftObjectPathList = 1008,
    DataResources = 1009,
    ScriptSerializationOffset = 1010,
    PropertyTagExtensionAndOverridableSerialization = 1011,
    PropertyTagCompleteTypeName = 1012,
    AssetRegistryPackageBuildDependencies = 1013,
    MetadataSerializationOffset = 1014,
    VerseCells = 1015,
    PackageSavedHash = 1016,
    OsSubObjectShadowSerialization = 1017,
    ImportTypeHierarchies = 1018,
}
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, FromRepr)]
#[repr(i32)]
#[allow(unused)]
pub enum EUnrealEngineObjectUE4Version {
    AddedPackageOwner = 518,
    SkinweightProfileDataLayoutChanges = 519,
    NonOuterPackageImport = 520,
    AssetRegistryDependencyFlags = 521,
    CorrectLicenseeFlag = 522,
}

#[derive(Debug, Clone, Default)]
struct FZenPackageImportedPackageNamesContainer {
    imported_package_names: Vec<String>,
}
impl Readable for FZenPackageImportedPackageNamesContainer {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        let mut imported_package_names: Vec<String> = read_name_batch(s)?;

        let imported_package_name_numbers: Vec<i32> = s.de_ctx(imported_package_names.len())?;
        for (name, number) in imported_package_names.iter_mut().zip(imported_package_name_numbers) {
            if number != 0 {
                // Widened: the stored number is one more than the suffix, and
                // `i32::MIN` has no predecessor.
                *name = format!("{name}_{}", i64::from(number) - 1)
            }
        }
        Ok(Self { imported_package_names })
    }
}
impl Writeable for FZenPackageImportedPackageNamesContainer {
    fn ser<S: Write>(&self, s: &mut S) -> Result<()> {
        let mut imported_package_names: Vec<String> = Vec::with_capacity(self.imported_package_names.len());
        let mut imported_package_name_numbers: Vec<i32> = Vec::with_capacity(self.imported_package_names.len());

        for imported_package_name in &self.imported_package_names {
            let (name_without_number, name_number) = break_down_name_string(imported_package_name);

            imported_package_names.push(name_without_number.to_string());
            imported_package_name_numbers.push(name_number);
        }

        write_name_batch(s, &imported_package_names)?;
        s.ser_no_length(&imported_package_name_numbers)?;
        Ok(())
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FZenPackageHeader {
    pub summary: FZenPackageSummary,
    pub versioning_info: FZenPackageVersioningInfo,
    pub name_map: FNameMap,
    pub bulk_data: Vec<FBulkDataMapEntry>,
    pub imported_public_export_hashes: Vec<u64>,
    pub import_map: Vec<FPackageObjectIndex>,
    pub export_map: Vec<FExportMapEntry>,
    // Only available before 5.3, where zen packages could have multiple export bundles and not just one
    pub export_bundle_headers: Vec<FExportBundleHeader>,
    // Meaning depending on the version. In 5.2 and below, this array is the data storage for export bundles, their contents are specified by export bundle headers
    // In 5.3 and later, there is only a single export bundle, and it's contents are represented by export bundle entries
    pub export_bundle_entries: Vec<FExportBundleEntry>,
    pub dependency_bundle_headers: Vec<FDependencyBundleHeader>,
    pub dependency_bundle_entries: Vec<FDependencyBundleEntry>,
    pub imported_package_names: Vec<String>,
    pub imported_packages: Vec<FPackageId>,
    pub shader_map_hashes: Vec<FSHAHash>,
    pub is_unversioned: bool,
    pub internal_dependency_arcs: Vec<FInternalDependencyArc>,
    pub external_package_dependencies: Vec<ExternalPackageDependency>,
    pub container_header_version: EIoContainerHeaderVersion,
    pub cell_import_map: Vec<FPackageObjectIndex>,
    pub cell_export_map: Vec<FCellExportMapEntry>,
}
impl FZenPackageHeader {
    /// A Campaign Evolved package's header from its bytes (the whole package
    /// or a prefix that holds the header): [`Self::deserialize`] with CE's
    /// TOC and container-header versions, so callers need not name them.
    pub fn from_ce_bytes(bytes: &[u8]) -> Result<Self> {
        use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
        Self::deserialize(&mut Cursor::new(bytes), None, CE_TOC_VERSION, CE_CONTAINER_HEADER_VERSION, None)
    }

    /// `export`'s serialized bytes within `bytes`, the whole package: `None`
    /// when its offset and size, which come from package data, run past
    /// `bytes` or overflow.
    pub fn export_bytes<'a>(&self, bytes: &'a [u8], export: &FExportMapEntry) -> Option<&'a [u8]> {
        let start = usize::try_from(self.summary.header_size)
            .ok()?
            .checked_add(usize::try_from(export.cooked_serial_offset).ok()?)?;
        let end = start.checked_add(usize::try_from(export.cooked_serial_size).ok()?)?;
        bytes.get(start..end)
    }

    pub fn package_name(&self) -> String {
        self.name_map.get(self.summary.name).to_string()
    }
    // Returns source package name for this package if it is present, or it's normal package name otherwise
    pub fn source_package_name(&self) -> String {
        if self.container_header_version <= EIoContainerHeaderVersion::Initial {
            let source_package_name = self.name_map.get(self.summary.source_name).to_string();
            if source_package_name != "None" {
                return source_package_name;
            }
        }
        self.package_name()
    }

    /// True if any export in this package is an instance of `class`, the
    /// already-hashed index of a native UClass: build it with
    /// [`FPackageObjectIndex::create_script_import`] from the class's object path
    /// (e.g. `/Script/BlamSynchronization.BlamMeshSynchronizationDataAsset`).
    /// A native class appears in `class_index` as a `ScriptImport` whose value is
    /// the CityHash64 of the lowercased object path — so this is an O(exports)
    /// comparison against a precomputed hash, robust to filename conventions.
    pub fn exports_class(&self, class: FPackageObjectIndex) -> bool {
        self.export_map.iter().any(|ex| ex.class_index == class)
    }

    /// The first export whose class is the native UClass `class` (see
    /// [`Self::exports_class`]), if any.
    pub fn find_export_of_class(&self, class: FPackageObjectIndex) -> Option<&FExportMapEntry> {
        self.export_map.iter().find(|ex| ex.class_index == class)
    }

    pub fn deserialize<S: Read + Seek>(s: &mut S, optional_store_entry: Option<StoreEntry>, container_version: EIoStoreTocVersion, header_version: EIoContainerHeaderVersion, package_version_override: Option<FPackageFileVersion>) -> Result<Self> {
        let package_start_offset = s.stream_position()?;
        let summary: FZenPackageSummary = FZenPackageSummary::deserialize(s, header_version)?;
        let optional_versioning_info: Option<FZenPackageVersioningInfo> = if summary.has_versioning_info != 0 { Some(s.de()?) } else { None };

        // For UE PackageVersion >= EUnrealEngineObjectUE5Version::VERSE_CELLS is checked here, however at this point we do not know the package file version for the package
        // We do know the container header version though, and VERSE_CELLS is introduced as a part of UE 5.6, which ships with header_version == EIoContainerHeaderVersion::SoftPackageReferencesOffset
        // so we can check for that instead and get the correct result without having to know the engine version at this point
        let cell_import_map_offset: i32;
        let cell_export_map_offset: i32;
        if header_version >= EIoContainerHeaderVersion::SoftPackageReferencesOffset {
            cell_import_map_offset = s.de()?;
            cell_export_map_offset = s.de()?;
        } else {
            cell_import_map_offset = summary.export_bundle_entries_offset;
            cell_export_map_offset = summary.export_bundle_entries_offset;
        }

        let name_map = if header_version > EIoContainerHeaderVersion::Initial {
            FNameMap::deserialize(s, EMappedNameType::Package)?
        } else {
            // Relative to the summary, like every other section offset.
            s.seek(SeekFrom::Start(section_start(package_start_offset, summary.name_map_names_offset, "name map")?))?;
            let names_buffer: Vec<u8> = s.de_ctx(summary.name_map_names_size as usize)?;
            FNameMap::create_from_names(EMappedNameType::Package, read_name_batch_parts(&names_buffer)?)
        };

        let optional_package_version = optional_versioning_info.as_ref().map(|x| x.package_file_version).or(package_version_override);

        let has_bulk_data: bool = if let Some(package_version) = optional_package_version.as_ref() {
            package_version.file_version_ue5 >= EUnrealEngineObjectUE5Version::DataResources as i32
        } else if header_version >= EIoContainerHeaderVersion::OptionalSegmentPackages {
            // Use the heuristic if we do not have the version data
            let current_start_relative_offset = (s.stream_position()? - package_start_offset) as i32;
            heuristic_zen_has_bulk_data(&summary, header_version, current_start_relative_offset)
        } else {
            // Bulk data did not exist before OptionalSegmentPackages
            false
        };

        // This is enough information to determine the package file version for unversioned zen packages
        let is_unversioned: bool = optional_versioning_info.is_none();
        let versioning_info: FZenPackageVersioningInfo = match optional_versioning_info {
            Some(info) => info,
            None => heuristic_zen_package_version(optional_package_version, container_version, header_version, has_bulk_data)?,
        };

        let bulk_data: Vec<FBulkDataMapEntry> = if has_bulk_data {
            // In 5.4+, there is padding before the bulk data map size
            if versioning_info.package_file_version.file_version_ue5 >= EUnrealEngineObjectUE5Version::PropertyTagCompleteTypeName as i32 {
                let bulk_data_padding: u64 = s.de()?;
                for _ in 0..bulk_data_padding {
                    let _padding: u8 = s.de()?;
                }
            }
            let bulk_data_map_size: i64 = s.de()?;
            let bulk_data_count = bulk_data_map_size as usize / size_of::<FBulkDataMapEntry>();
            s.de_ctx(bulk_data_count)?
        } else {
            vec![]
        };

        let imported_public_export_hashes: Vec<u64> = if header_version > EIoContainerHeaderVersion::Initial {
            let imported_public_export_hashes_count = section_count::<u64>(
                summary.imported_public_export_hashes_offset,
                summary.import_map_offset,
                "imported public export hashes",
            )?;
            let imported_public_export_hashes_start_offset = section_start(package_start_offset, summary.imported_public_export_hashes_offset, "imported public export hashes")?;

            s.seek(SeekFrom::Start(imported_public_export_hashes_start_offset))?;
            s.de_ctx(imported_public_export_hashes_count)?
        } else {
            vec![]
        };

        let import_map_count = section_count::<FPackageObjectIndex>(summary.import_map_offset, summary.export_map_offset, "import map")?;
        let import_map_start_offset = section_start(package_start_offset, summary.import_map_offset, "import map")?;
        s.seek(SeekFrom::Start(import_map_start_offset))?;
        let import_map: Vec<FPackageObjectIndex> = s.de_ctx(import_map_count)?;

        let export_map_count = section_count::<FExportMapEntry>(summary.export_map_offset, cell_import_map_offset, "export map")?;
        let export_map_start_offset = section_start(package_start_offset, summary.export_map_offset, "export map")?;
        s.seek(SeekFrom::Start(export_map_start_offset))?;
        let export_map: Vec<FExportMapEntry> = s.de_ctx(export_map_count)?;

        let cell_import_map_count = section_count::<FPackageObjectIndex>(cell_import_map_offset, cell_export_map_offset, "cell import map")?;
        let cell_import_map_start_offset = section_start(package_start_offset, cell_import_map_offset, "cell import map")?;
        s.seek(SeekFrom::Start(cell_import_map_start_offset))?;
        let cell_import_map: Vec<FPackageObjectIndex> = s.de_ctx(cell_import_map_count)?;

        let cell_export_map_count = section_count::<FCellExportMapEntry>(cell_export_map_offset, summary.export_bundle_entries_offset, "cell export map")?;
        let cell_export_map_start_offset = section_start(package_start_offset, cell_export_map_offset, "cell export map")?;
        s.seek(SeekFrom::Start(cell_export_map_start_offset))?;
        let cell_export_map: Vec<FCellExportMapEntry> = s.de_ctx(cell_export_map_count)?;

        let mut export_bundle_headers: Vec<FExportBundleHeader> = Vec::new();

        let export_bundle_entries_start_offset = section_start(package_start_offset, summary.export_bundle_entries_offset, "export bundle entries")?;
        s.seek(SeekFrom::Start(export_bundle_entries_start_offset))?;
        let expected_export_bundle_entries_count = export_map_count * 2; // Each export must have Create and Serialize

        // New style export bundles entries, UE5.0+. Export bundle entries count is derived from the graph data offset
        let export_bundle_entries_count = if header_version >= EIoContainerHeaderVersion::LocalizedPackages {
            let export_bundle_entries_end_offset = if summary.dependency_bundle_headers_offset > 0 { summary.dependency_bundle_headers_offset } else { summary.graph_data_offset };
            section_count::<FExportBundleEntry>(summary.export_bundle_entries_offset, export_bundle_entries_end_offset, "export bundle entries")?
        } else {
            // Legacy export bundles, bundle headers followed by bundle entries. UE 4.27 and below. Export bundle entries count is derived from the total entry count of all export bundles
            let store_entry = optional_store_entry.as_ref().ok_or_else(|| anyhow!("Zen package versions before ImportedPackageNames cannot be parsed without their associated package store entry"))?;

            // In 4.27 there is no cooked serial offset, and export bundle headers are serialized before export bundle data
            // A count from the container header: negative is corrupt, and a
            // huge one is only reserved as far as entries actually arrive.
            let count = usize::try_from(store_entry.export_bundle_count)
                .map_err(|_| anyhow!("negative export bundle count {}", store_entry.export_bundle_count))?;
            export_bundle_headers = read_array(count, s, |s| FExportBundleHeader::deserialize(s, header_version))?;
            export_bundle_headers.iter().map(|x| x.entry_count as usize).sum()
        };

        let export_bundle_entries: Vec<FExportBundleEntry> = s.de_ctx(export_bundle_entries_count)?;
        if export_bundle_entries_count != expected_export_bundle_entries_count {
            bail!(
                "Expected to have Create and Serialize commands in export bundle for each export in the package. Got only {} export bundle entries with {} exports",
                export_bundle_entries_count,
                export_map_count
            );
        }

        let mut dependency_bundle_headers: Vec<FDependencyBundleHeader> = Vec::new();
        let mut dependency_bundle_entries: Vec<FDependencyBundleEntry> = Vec::new();
        let mut internal_dependency_arcs: Vec<FInternalDependencyArc> = Vec::new();
        let mut external_package_dependencies: Vec<ExternalPackageDependency> = Vec::new();

        if summary.dependency_bundle_headers_offset > 0 && summary.dependency_bundle_entries_offset > 0 {
            let dependency_bundle_headers_count = section_count::<FDependencyBundleHeader>(summary.dependency_bundle_headers_offset, summary.dependency_bundle_entries_offset, "dependency bundle headers")?;
            let dependency_bundle_headers_start_offset = section_start(package_start_offset, summary.dependency_bundle_headers_offset, "dependency bundle headers")?;
            if dependency_bundle_headers_count != export_map_count {
                bail!("Expected to have as many dependency bundle headers as the number of exports. Got {} dependency bundle headers for {} exports", dependency_bundle_headers_count, export_map_count);
            }

            s.seek(SeekFrom::Start(dependency_bundle_headers_start_offset))?;
            dependency_bundle_headers = s.de_ctx(dependency_bundle_headers_count)?;

            let dependency_bundle_entries_count = section_count::<FDependencyBundleEntry>(summary.dependency_bundle_entries_offset, summary.imported_package_names_offset, "dependency bundle entries")?;
            let dependency_bundle_entries_start_offset = section_start(package_start_offset, summary.dependency_bundle_entries_offset, "dependency bundle entries")?;

            s.seek(SeekFrom::Start(dependency_bundle_entries_start_offset))?;
            dependency_bundle_entries = s.de_ctx(dependency_bundle_entries_count)?;
        } else if summary.graph_data_offset > 0 {
            let store_entry = optional_store_entry.as_ref().ok_or_else(|| anyhow!("Zen package versions before ImportedPackageNames cannot be parsed without their associated package store entry"))?;

            let graph_data_start_offset = section_start(package_start_offset, summary.graph_data_offset, "graph data")?;
            s.seek(SeekFrom::Start(graph_data_start_offset))?;

            // New style graph data, UE5.0+
            if header_version >= EIoContainerHeaderVersion::LocalizedPackages {
                let export_bundles_count = usize::try_from(store_entry.export_bundle_count)
                    .map_err(|_| anyhow!("negative export bundle count {}", store_entry.export_bundle_count))?;
                export_bundle_headers =
                    read_array(export_bundles_count, s, |s| FExportBundleHeader::deserialize(s, header_version))?;

                internal_dependency_arcs = s.de()?;

                for imported_package_id in &store_entry.imported_packages {
                    let external_arcs: Vec<FExternalDependencyArc> = s.de()?;

                    external_package_dependencies.push(ExternalPackageDependency {
                        from_package_id: *imported_package_id,
                        external_dependency_arcs: external_arcs,
                        legacy_dependency_arcs: Vec::new(),
                    })
                }
            } else {
                // Old style graph data, UE 4.27 and below
                let referenced_package_count: i32 = s.de()?;

                for _ in 0..referenced_package_count {
                    let imported_package_id: FPackageId = s.de()?;
                    let legacy_arcs: Vec<FInternalDependencyArc> = s.de()?;

                    external_package_dependencies.push(ExternalPackageDependency {
                        from_package_id: imported_package_id,
                        external_dependency_arcs: Vec::new(),
                        legacy_dependency_arcs: legacy_arcs,
                    })
                }
            }
        }

        // This is technically not necessary to read, but that data can be used for verification and debugging
        let mut imported_package_names: FZenPackageImportedPackageNamesContainer = FZenPackageImportedPackageNamesContainer::default();
        if summary.imported_package_names_offset > 0 {
            let imported_package_names_start_offset = section_start(package_start_offset, summary.imported_package_names_offset, "imported package names")?;
            s.seek(SeekFrom::Start(imported_package_names_start_offset))?;
            imported_package_names = s.de()?;
        }

        let imported_packages: Vec<FPackageId>;
        let mut shader_map_hashes: Vec<FSHAHash> = Vec::new();

        // Derive information from the store entry directly if it is available
        if let Some(store_entry) = optional_store_entry {
            imported_packages = store_entry.imported_packages;
            shader_map_hashes = store_entry.shader_map_hashes;
        }
        // If we have imported package names, we can derive imported_packages from it. Shader map hashes are empty in that case
        else if summary.imported_package_names_offset > 0 {
            imported_packages = imported_package_names.imported_package_names.iter().map(|x| FPackageId::from_name(x)).collect();
        // Package store entry is required to parse this package otherwise
        } else {
            bail!("Zen package versions before ImportedPackageNames cannot be parsed without their associated package store entry");
        }

        // Every name the header itself exposes is resolved out of this table by
        // `FNameMap::get`, which used to assert the kind and index the vector
        // straight — so a summary pointing past its own package's names aborted
        // the process reading it, on the path from `World::open` where a mod is
        // not a file the user chose to trust. Report it here instead, where
        // there is still an error to return. Only the names this version of the
        // format actually reads are checked: `source_name` is absent from later
        // headers, and export object names belong to the object table, not this
        // one.
        if name_map.try_get(summary.name).is_none() {
            bail!(
                "package name {:?} does not resolve in this package's {}-entry name map",
                summary.name,
                name_map.len(),
            );
        }
        if header_version <= EIoContainerHeaderVersion::Initial
            && name_map.try_get(summary.source_name).is_none()
        {
            bail!(
                "source package name {:?} does not resolve in this package's {}-entry name map",
                summary.source_name,
                name_map.len(),
            );
        }

        Ok(Self {
            summary,
            versioning_info,
            name_map,
            bulk_data,
            imported_public_export_hashes,
            import_map,
            export_map,
            export_bundle_headers,
            export_bundle_entries,
            dependency_bundle_headers,
            dependency_bundle_entries,
            imported_package_names: imported_package_names.imported_package_names,
            imported_packages,
            shader_map_hashes,
            is_unversioned,
            internal_dependency_arcs,
            external_package_dependencies,
            container_header_version: header_version,
            cell_import_map,
            cell_export_map,
        })
    }

    pub fn serialize<S: Write + Seek>(&self, s: &mut S, store_entry: &mut StoreEntry, container_header_version: EIoContainerHeaderVersion) -> Result<Vec<u64>> {
        self.serialize_with_export_map(s, store_entry, container_header_version, &self.export_map)
    }

    /// As [`serialize`](Self::serialize), writing `export_map` in place of
    /// the header's own. A rebuild only moves each export's serial offset and
    /// size, so it patches a copy of the export map rather than cloning the
    /// whole header (name map, lookup and every other array) to change them.
    pub(crate) fn serialize_with_export_map<S: Write + Seek>(
        &self,
        s: &mut S,
        store_entry: &mut StoreEntry,
        container_header_version: EIoContainerHeaderVersion,
        export_map: &[FExportMapEntry],
    ) -> Result<Vec<u64>> {
        if export_map.len() != self.export_map.len() {
            bail!(
                "{} export map entries given for a header with {}",
                export_map.len(),
                self.export_map.len()
            );
        }
        let mut package_summary = self.summary;
        package_summary.has_versioning_info = if self.is_unversioned { 0 } else { 1 };

        // Write dummy package summary. We will seek back to it once we have all the data necessary to populate it
        let package_summary_offset = s.stream_position()?;
        FZenPackageSummary::serialize(&package_summary, s, container_header_version)?;

        // Position of the cell import and export map offsets to seek to write the correct values later
        let mut cell_import_export_map_data_offset: u64 = 0;
        let mut cell_import_map_offset: i32 = 0;
        let mut cell_export_map_offset: i32 = 0;

        if container_header_version > EIoContainerHeaderVersion::Initial {
            // Write versioning info if this package is not unversioned
            if package_summary.has_versioning_info != 0 {
                s.ser(&self.versioning_info)?;
            }

            // Write placeholder cell import and export map offsets for UE5.6+
            if self.versioning_info.package_file_version.file_version_ue5 >= EUnrealEngineObjectUE5Version::VerseCells as i32 {
                cell_import_export_map_data_offset = s.stream_position()?;
                s.ser(&cell_import_map_offset)?;
                s.ser(&cell_export_map_offset)?;
            }

            // Serialize name map directly after the package
            self.name_map.serialize(s)?;
        } else {
            // Serialize name map parts separately for legacy packages
            let (names_buffer, hashes_buffer) = write_name_batch_parts(self.name_map.names())?;

            // Serialize name map names
            package_summary.name_map_names_offset = (s.stream_position()? - package_summary_offset) as i32;
            package_summary.name_map_names_size = names_buffer.len() as i32;
            s.write_all(&names_buffer)?;

            // Write padding so hashes are aligned
            s.write_all(&vec![0; align_usize(names_buffer.len(), 8) - names_buffer.len()])?;

            // Serialize name map hashes
            package_summary.name_map_hashes_offset = (s.stream_position()? - package_summary_offset) as i32;
            package_summary.name_map_hashes_size = hashes_buffer.len() as i32;
            s.write_all(&hashes_buffer)?;
        }

        // Bulk data is only serialized in UE5.2+ packages
        if self.versioning_info.package_file_version.file_version_ue5 >= EUnrealEngineObjectUE5Version::DataResources as i32 {
            // In UE5.4+, there is padding before the bulk data map size
            // Padding must ensure that bulk data size starts at 8-byte aligned reader position
            if self.versioning_info.package_file_version.file_version_ue5 >= EUnrealEngineObjectUE5Version::PropertyTagCompleteTypeName as i32 {
                let current_writer_position = s.stream_position()? - package_summary_offset;
                let bulk_data_padding: u64 = align_u64(current_writer_position, 8) - current_writer_position;
                s.ser(&bulk_data_padding)?;
                for _ in 0..bulk_data_padding {
                    let padding: u8 = 0;
                    s.ser(&padding)?;
                }
            }

            // Remember the offset of the bulk map data size. We will need to patch it up once we have written the bulk data
            let bulk_data_map_size_offset = s.stream_position()?;
            let mut bulk_data_map_size: i64 = -1;
            s.ser(&bulk_data_map_size)?;
            let pre_bulk_data_map_position = s.stream_position()?;

            // Serialize bulk data map
            for bulk_data_map_entry in &self.bulk_data {
                s.ser(bulk_data_map_entry)?;
            }

            // We know the bulk data map size now, so seek back to its position and write it
            let post_bulk_data_map_position = s.stream_position()?;
            bulk_data_map_size = (post_bulk_data_map_position - pre_bulk_data_map_position) as i64;
            s.seek(SeekFrom::Start(bulk_data_map_size_offset))?;
            s.ser(&bulk_data_map_size)?;

            // Seek back to the end of the writer to continue writing zen asset data
            s.seek(SeekFrom::Start(post_bulk_data_map_position))?;
        }

        if container_header_version > EIoContainerHeaderVersion::Initial {
            // Imported public export hashes start directly after bulk data
            package_summary.imported_public_export_hashes_offset = (s.stream_position()? - package_summary_offset) as i32;
            for public_export_hash in &self.imported_public_export_hashes {
                s.ser(public_export_hash)?;
            }
        }

        // Import map starts directly after imported public hashes
        package_summary.import_map_offset = (s.stream_position()? - package_summary_offset) as i32;
        for import_map_package_index in &self.import_map {
            s.ser(import_map_package_index)?;
        }

        // Export map starts directly after import map
        package_summary.export_map_offset = (s.stream_position()? - package_summary_offset) as i32;
        for export_map_entry in export_map {
            s.ser(export_map_entry)?;
        }

        // Write cell import map and then cell export map after export map for UE 5.6+
        if self.versioning_info.package_file_version.file_version_ue5 >= EUnrealEngineObjectUE5Version::VerseCells as i32 {
            cell_import_map_offset = (s.stream_position()? - package_summary_offset) as i32;
            for cell_import_map_package_index in &self.cell_import_map {
                s.ser(cell_import_map_package_index)?;
            }
            cell_export_map_offset = (s.stream_position()? - package_summary_offset) as i32;
            for cell_export_map_entry in &self.cell_export_map {
                s.ser(cell_export_map_entry)?;
            }

            // We also have to go back and patch up the placeholder offsets now that we know their actual values
            let cell_import_export_map_end_offset = s.stream_position()?;
            s.seek(SeekFrom::Start(cell_import_export_map_data_offset))?;
            s.ser(&cell_import_map_offset)?;
            s.ser(&cell_export_map_offset)?;
            s.seek(SeekFrom::Start(cell_import_export_map_end_offset))?;
        }

        // Export bundle entries start directly after export map
        package_summary.export_bundle_entries_offset = (s.stream_position()? - package_summary_offset) as i32;

        // For legacy UE4 packages, export bundle headers are written as a part of export bundle entries
        if container_header_version <= EIoContainerHeaderVersion::Initial {
            store_entry.export_bundle_count = self.export_bundle_headers.len() as i32;
            for export_bundle_header in &self.export_bundle_headers {
                // The version being written decides the layout, as it does for
                // every other part of this method.
                FExportBundleHeader::serialize(export_bundle_header, s, container_header_version)?;
            }
        }
        // Serialize actual export bundle entries
        for export_bundle_entry in &self.export_bundle_entries {
            s.ser(export_bundle_entry)?;
        }

        // Write imported package IDs and shader map IDs into the store entry
        store_entry.imported_packages.clone_from(&self.imported_packages);
        store_entry.shader_map_hashes.clone_from(&self.shader_map_hashes);

        let mut legacy_external_arcs_serialized_offsets: Vec<u64> = Vec::new();

        // Write dependency bundles and imported package names in UE5.3+ zen packages
        if container_header_version >= EIoContainerHeaderVersion::NoExportInfo {
            // Dependency bundle headers start directly after export bundle entries
            package_summary.dependency_bundle_headers_offset = (s.stream_position()? - package_summary_offset) as i32;
            for dependency_bundle_header in &self.dependency_bundle_headers {
                s.ser(dependency_bundle_header)?;
            }

            // Dependency bundle entries start directly after dependency bundle headers
            package_summary.dependency_bundle_entries_offset = (s.stream_position()? - package_summary_offset) as i32;
            for dependency_bundle_entry in &self.dependency_bundle_entries {
                s.ser(dependency_bundle_entry)?;
            }

            // Serialize imported package names. They are not actually read by the game in runtime, but should be preserved
            package_summary.imported_package_names_offset = (s.stream_position()? - package_summary_offset) as i32;
            let imported_package_names = FZenPackageImportedPackageNamesContainer {
                imported_package_names: self.imported_package_names.clone(),
            };
            s.ser(&imported_package_names)?;
        // Write graph data, which includes dependency bundle headers and arcs
        } else {
            // Write export count for packages with graph data
            store_entry.export_count = self.export_map.len() as i32;

            // Graph data starts directly after export bundle entries
            package_summary.graph_data_offset = (s.stream_position()? - package_summary_offset) as i32;

            // Write dependency arcs in the new style, starting from UE5.0
            if container_header_version > EIoContainerHeaderVersion::Initial {
                // Write export bundle count into the package store entry, and then write export bundle header for each of them
                store_entry.export_bundle_count = self.export_bundle_headers.len() as i32;
                for export_bundle_header in &self.export_bundle_headers {
                    s.ser(export_bundle_header)?;
                }

                // Write internal dependency arcs after export bundle headers
                s.ser(&self.internal_dependency_arcs)?;

                for imported_package_id in &self.imported_packages {
                    // Find all arcs that map to this specific package, and write them
                    let imported_package_arcs: Vec<FExternalDependencyArc> = self.external_package_dependencies.iter().filter(|x| &x.from_package_id == imported_package_id).flat_map(|x| x.external_dependency_arcs.iter().cloned()).collect();
                    s.ser(&imported_package_arcs)?;
                }
            } else {
                // Serialize old style package references
                let non_empty_dependencies: Vec<&ExternalPackageDependency> = self.external_package_dependencies.iter().filter(|x| !x.legacy_dependency_arcs.is_empty()).collect();
                let referenced_package_count: i32 = non_empty_dependencies.len() as i32;
                s.ser(&referenced_package_count)?;

                for package_dependency in non_empty_dependencies {
                    s.ser(&package_dependency.from_package_id)?;

                    // Serialize number of dependency arcs to this package
                    let num_legacy_dependency_arcs: i32 = package_dependency.legacy_dependency_arcs.len() as i32;
                    s.ser(&num_legacy_dependency_arcs)?;

                    // Serialize each individual dependency arc. Track it's serialized position so we can patch it up later
                    for dependency_arc in &package_dependency.legacy_dependency_arcs {
                        let dependency_arc_offset = s.stream_position()? - package_summary_offset;
                        legacy_external_arcs_serialized_offsets.push(dependency_arc_offset);

                        s.ser(&dependency_arc.from_export_bundle_index)?;
                        s.ser(&dependency_arc.to_export_bundle_index)?;
                    }
                }
            }

            // Track the end of the graph data for this package. This is only used and written for legacy UE4 zen packages
            let graph_data_end_offset = (s.stream_position()? - package_summary_offset) as i32;
            package_summary.graph_data_size = graph_data_end_offset - package_summary.graph_data_offset;
        }

        // We know the total size of the zen package header now
        let package_header_end_offset = s.stream_position()?;
        package_summary.header_size = (package_header_end_offset - package_summary_offset) as u32;

        // Go back to the package summary and patch it up with the offsets that we know now, and then seek back
        s.seek(SeekFrom::Start(package_summary_offset))?;
        FZenPackageSummary::serialize(&package_summary, s, container_header_version)?;
        s.seek(SeekFrom::Start(package_header_end_offset))?;

        Ok(legacy_external_arcs_serialized_offsets)
    }
}

// --- Version heuristics (ported from retoc's version_heuristics.rs) ---
// Only the two functions the Zen package deserializer needs are ported here;
// the legacy-package heuristic (which depends on retoc's legacy_asset module)
// is intentionally omitted.

// Returns true if given zen package should deserialize bulk data
fn heuristic_zen_has_bulk_data(summary: &FZenPackageSummary, container_header_version: EIoContainerHeaderVersion, current_reader_pos: i32) -> bool {
    // Otherwise, we can check if we have bulk data by the following intrinsics
    // Bulk data is always present if container header version is EIoContainerHeaderVersion::NoExportInfo or above (UE 5.3+)
    // Bulk data is never present if container header version is below EIoContainerHeaderVersion::OptionalSegmentPackages (UE 5.1)
    // So the only versions we need to be able to tell apart are 5.1 and 5.2, in 5.2 case data is present and in 5.1 case it is not
    if container_header_version < EIoContainerHeaderVersion::OptionalSegmentPackages {
        return false;
    }
    if container_header_version >= EIoContainerHeaderVersion::NoExportInfo {
        return true;
    }

    // If we have no bulk data, imported public export hashes will start immediately at the current offset. Otherwise, we will have uint64 there telling us the size of the bulk data
    summary.imported_public_export_hashes_offset > current_reader_pos
}

// Derives zen package file version from package file version and container header version
fn heuristic_zen_version_from_package_file_version(package_file_version: FPackageFileVersion, container_header_version: EIoContainerHeaderVersion) -> EZenPackageVersion {
    // UE 4.27, 5.0 and 5.1: initial
    if package_file_version.file_version_ue5 <= EUnrealEngineObjectUE5Version::AddSoftObjectPathList as i32 {
        EZenPackageVersion::Initial
    // Can be either 5.2 or 5.3, cannot tell apart from just package file version. Need to look at container header as well
    } else if package_file_version.file_version_ue5 <= EUnrealEngineObjectUE5Version::DataResources as i32 {
        // UE 5.2: data resource table
        if container_header_version < EIoContainerHeaderVersion::NoExportInfo {
            EZenPackageVersion::DataResourceTable
        // UE 5.3: extra dependencies
        } else {
            EZenPackageVersion::ExportDependencies
        }
    // UE 5.4+: extra dependencies
    } else {
        EZenPackageVersion::ExportDependencies
    }
}

// Establishes a zen package version from the provided package version hint and information from the container
fn heuristic_zen_package_version(optional_package_version: Option<FPackageFileVersion>, container_version: EIoStoreTocVersion, container_header_version: EIoContainerHeaderVersion, has_bulk_data: bool) -> Result<FZenPackageVersioningInfo> {
    // Establish a package file version from the hint or from the provided metadata
    let package_file_version: FPackageFileVersion = optional_package_version
        .or_else(|| {
            if container_header_version <= EIoContainerHeaderVersion::Initial {
                // 4.26, 4.27 are Initial. their zen and package file versions are identical
                Some(FPackageFileVersion::create_ue4(EUnrealEngineObjectUE4Version::CorrectLicenseeFlag))
            } else if container_header_version == EIoContainerHeaderVersion::LocalizedPackages {
                Some(FPackageFileVersion::create_ue5(EUnrealEngineObjectUE5Version::LargeWorldCoordinates))
            } else if container_header_version == EIoContainerHeaderVersion::OptionalSegmentPackages {
                // 5.1 does not have bulk data, 5.2 does
                if !has_bulk_data {
                    Some(FPackageFileVersion::create_ue5(EUnrealEngineObjectUE5Version::AddSoftObjectPathList))
                } else {
                    Some(FPackageFileVersion::create_ue5(EUnrealEngineObjectUE5Version::DataResources))
                }
            } else if container_header_version == EIoContainerHeaderVersion::NoExportInfo {
                // 5.4 has EIoStoreTocVersion::OnDemandMetaData, 5.3 does not
                if container_version < EIoStoreTocVersion::OnDemandMetaData {
                    Some(FPackageFileVersion::create_ue5(EUnrealEngineObjectUE5Version::DataResources))
                } else {
                    Some(FPackageFileVersion::create_ue5(EUnrealEngineObjectUE5Version::PropertyTagCompleteTypeName))
                }
            } else if container_header_version == EIoContainerHeaderVersion::SoftPackageReferences {
                // 5.5 has EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash, if it's a different UE version assume we cannot use the heuristic
                if container_version == EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash {
                    Some(FPackageFileVersion::create_ue5(EUnrealEngineObjectUE5Version::AssetRegistryPackageBuildDependencies))
                } else {
                    None
                }
            } else if container_header_version == EIoContainerHeaderVersion::SoftPackageReferencesOffset {
                // 5.6 is OsSubObjectShadowSerialization
                Some(FPackageFileVersion::create_ue5(EUnrealEngineObjectUE5Version::OsSubObjectShadowSerialization))
            } else {
                None
            }
        })
        .ok_or_else(|| anyhow!("Failed to derive the UE package version from container version and header version. Please provide the engine version manually"))?;

    // Derive zen package version from engine version
    let zen_version: EZenPackageVersion = heuristic_zen_version_from_package_file_version(package_file_version, container_header_version);

    // Assume 0 for licensee version and no custom versions, they are not relevant for the package header serialization
    Ok(FZenPackageVersioningInfo {
        zen_version,
        package_file_version,
        licensee_version: 0,
        custom_versions: Vec::new(),
    })
}

/// How many `T` fit between two offsets read from a package header.
///
/// Both offsets are the file's, so a malformed or hostile package can put them
/// in the wrong order: subtracted unchecked, that overflowed (a panic in debug,
/// a nonsense count in release).
/// Where a section starts in the stream: `package_start` plus the file's offset
/// for it. A negative offset would sign-extend to nearly 2^64 and overflow the
/// add, so it is refused, as is a sum past `u64`.
fn section_start(package_start: u64, offset: i32, what: &str) -> Result<u64> {
    u64::try_from(offset)
        .ok()
        .and_then(|offset| package_start.checked_add(offset))
        .ok_or_else(|| anyhow!("the {what} section starts at a negative offset ({offset})"))
}

fn section_count<T>(start: i32, end: i32, what: &str) -> Result<usize> {
    match end.checked_sub(start) {
        Some(len) if len >= 0 => Ok(len as usize / size_of::<T>()),
        _ => bail!("the {what} section ends before it starts ({start}..{end})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The named flags are ObjectMacros.h's bits, each named once, and only a
    /// class default object or an archetype is a template.
    #[test]
    fn object_flags_name_their_unreal_bits_and_only_cdos_and_archetypes_are_templates() {
        let named: Vec<u32> = EObjectFlags::NAMED.iter().map(|(flag, _)| flag.bits()).collect();
        assert_eq!(named, [0x1, 0x2, 0x8, 0x10, 0x20]);
        assert_eq!(named.iter().fold(0, |all, bit| all | bit), named.iter().sum::<u32>());
        let wrapper = EObjectFlags::PUBLIC | EObjectFlags::STANDALONE | EObjectFlags::TRANSACTIONAL;
        assert_eq!(wrapper.bits(), 0xb);
        assert!(wrapper.contains(EObjectFlags::STANDALONE));
        assert!(!wrapper.contains(EObjectFlags::PUBLIC | EObjectFlags::CLASS_DEFAULT_OBJECT));
        assert!(!wrapper.is_template());
        assert!(EObjectFlags(0x10).is_template());
        assert!(EObjectFlags(0x20 | 0x1).is_template());
    }

    #[test]
    fn bytes_in_the_imported_package_names_are_attributed_to_that_section() {
        let summary = FZenPackageSummary {
            header_size: 100,
            dependency_bundle_entries_offset: 40,
            imported_package_names_offset: 60,
            ..FZenPackageSummary::default()
        };
        assert_eq!(summary.section_at(50), Some("dependency-bundle-entries"));
        assert_eq!(summary.section_at(70), Some("imported-package-names"));
    }

    #[test]
    fn a_negative_section_offset_is_refused_rather_than_sign_extended() {
        assert!(section_start(16, -4, "import map").is_err());
        assert!(section_start(u64::MAX, 1, "import map").is_err());
        assert_eq!(section_start(16, 4, "import map").unwrap(), 20);
    }

    fn export(cooked_serial_offset: u64, cooked_serial_size: u64) -> FExportMapEntry {
        FExportMapEntry {
            cooked_serial_offset,
            cooked_serial_size,
            object_name: Default::default(),
            outer_index: FPackageObjectIndex::create_null(),
            class_index: FPackageObjectIndex::create_null(),
            super_index: FPackageObjectIndex::create_null(),
            template_index: FPackageObjectIndex::create_null(),
            public_export_hash: 0,
            object_flags: 0,
            filter_flags: EExportFilterFlags::None,
            padding: [0; 3],
        }
    }

    #[test]
    fn an_export_whose_offset_overflows_has_no_bytes_rather_than_panicking() {
        let mut header = FZenPackageHeader::default();
        header.summary.header_size = 4;
        header.export_map = vec![export(2, 3), export(u64::MAX - 1, 8), export(6, 8)];
        let bytes = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let at = |index: usize| header.export_bytes(&bytes, &header.export_map[index]);
        assert_eq!(at(0), Some(&bytes[6..9]));
        assert_eq!(at(1), None, "the offset overflows");
        assert_eq!(at(2), None, "it runs past the package");
    }


    #[test]
    fn bundle_headers_follow_the_version_being_written_not_the_one_read() {
        // Two headers that differ only in the version they were read at must
        // serialize identically when written at the same version.
        let write = |read_at: EIoContainerHeaderVersion| {
            let header = FZenPackageHeader {
                is_unversioned: true,
                container_header_version: read_at,
                export_bundle_headers: vec![FExportBundleHeader::default()],
                ..Default::default()
            };
            let mut out = std::io::Cursor::new(Vec::new());
            header
                .serialize(&mut out, &mut StoreEntry::default(), EIoContainerHeaderVersion::Initial)
                .expect("serializes");
            out.into_inner()
        };
        assert_eq!(
            write(EIoContainerHeaderVersion::Initial),
            write(EIoContainerHeaderVersion::SoftPackageReferences)
        );
    }


    #[test]
    fn a_legacy_graph_data_span_that_overflows_is_refused() {
        // Initial layout: name, source name, flags, cooked header size, the
        // four name-map words and three map offsets, then graph offset/size.
        let mut bytes = vec![0u8; 52];
        bytes.extend_from_slice(&i32::MAX.to_le_bytes());
        bytes.extend_from_slice(&1i32.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        let result = FZenPackageSummary::deserialize(
            &mut std::io::Cursor::new(&bytes[..]),
            EIoContainerHeaderVersion::Initial,
        );
        assert!(result.is_err());
    }
}
