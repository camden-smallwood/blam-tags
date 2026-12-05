//! `.usmap` reader — the UE5 reflection schema (class/struct property
//! layouts) needed to walk cooked objects' *unversioned* property blocks.
//!
//! Cooked UE5 IoStore packages serialize `UObject` properties without tags
//! (no per-property name/type/size): just a fragment bitstream over the
//! class's property *schema*, then bare values. To skip or read that block
//! you need the schema, which lives in a `.usmap` mappings file (dumped
//! from the engine's reflection data). This module parses that file.
//!
//! Format = Epic's `.usmap`, version 4 (`ExplicitEnumValues`), validated
//! byte-exact against the Halo: Campaign Evolved (UE 5.5.4) mappings:
//! header (`u16` magic `0x30C4`, `u8` version, optional package-versioning
//! block, `u8` compression, `u32` comp/decomp sizes) + a Zstd/Oodle/None
//! payload holding: a name table, an enum table, and a struct/schema table.
//! See [`Usmap::parse`].

use crate::io::limits::Depth;
use std::collections::HashMap;
use std::sync::Arc;
use std::io::{Cursor, Read};

use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};

use super::limits::TOP;

/// The Campaign Evolved (UE 5.5.4) mappings, bundled so CE mesh extraction
/// needs no external `.usmap`. Build-specific — the emitter regenerates it
/// from the user's own exe for other/patched builds.
pub const METEORITE_USMAP: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/meteorite-5.5.4.usmap"));

/// `EPropertyType` — the on-disk property-kind byte, in engine order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PropertyType {
    Byte { enum_name: Option<String> },
    Bool,
    Int,
    Float,
    Object,
    Name,
    Delegate,
    Double,
    Array(Box<PropertyType>),
    Struct(String),
    Str,
    Text,
    Interface,
    MulticastDelegate,
    WeakObject,
    LazyObject,
    AssetObject,
    SoftObject,
    UInt64,
    UInt32,
    UInt16,
    Int64,
    Int16,
    Int8,
    Map(Box<PropertyType>, Box<PropertyType>),
    Set(Box<PropertyType>),
    Enum { inner: Box<PropertyType>, enum_name: String },
    FieldPath,
    Optional(Box<PropertyType>),
    Utf8Str,
    AnsiStr,
    /// A kind byte this reader doesn't model (forward-compat).
    Unknown(u8),
}

/// One serializable property in a struct/class schema.
#[derive(Debug, Clone)]
pub struct UsmapProperty {
    /// Index of this property within the flattened class schema (the value
    /// the unversioned-property fragment stream indexes by).
    pub schema_index: u16,
    /// Static array dimension (`1` for a plain property).
    pub array_dim: u8,
    /// Shared, so a decoded block's entries take a reference rather than a
    /// copy of the name per property.
    pub name: Arc<str>,
    pub ty: PropertyType,
}

/// A struct or class schema: its own serializable properties plus a link
/// to its super (base) so callers can flatten the inheritance chain.
#[derive(Debug, Clone)]
pub struct UsmapStruct {
    pub name: String,
    /// Base struct/class name, or `None` at the root of the chain.
    pub super_name: Option<String>,
    /// This struct's *own* schema slots as the dumper recorded them
    /// (`PropertyCount`): its properties expanded by `array_dim`, supers not
    /// included. Every struct in the bundled mappings agrees with that sum, and
    /// [`Usmap::register_struct`] computes it the same way.
    pub prop_count: u16,
    /// This struct's *own* serializable properties (not inherited).
    pub properties: Vec<UsmapProperty>,
}

/// A parsed enum: name + `(value, name)` pairs (`ExplicitEnumValues`).
#[derive(Debug, Clone)]
pub struct UsmapEnum {
    pub name: String,
    pub values: Vec<(u64, String)>,
}

/// A parsed `.usmap`: the engine's reflection schema.
#[derive(Debug)]
pub struct Usmap {
    pub names: Vec<String>,
    pub enums: Vec<UsmapEnum>,
    pub structs: Vec<UsmapStruct>,
    by_name: HashMap<String, usize>,
    /// Each flattened schema asked for so far, as `(struct, property,
    /// array index)` positions, so a struct-typed value or an array of N
    /// structs does not walk the super chain and sort every struct's
    /// properties again on every read. Cleared by [`Self::register_struct`],
    /// the one way a schema changes.
    flattened: std::sync::RwLock<HashMap<String, Option<FlatPlan>>>,
}

/// A flattened schema as positions into [`Usmap::structs`]: the struct, the
/// property within it, and the slot within a static array.
type FlatPlan = std::sync::Arc<[(u32, u32, u8)]>;

// EUsmapVersion
const V_PACKAGE_VERSIONING: u8 = 1;
/// Name lengths widen from `u8` to `u16`.
const V_LONG_FNAME: u8 = 2;
/// Enum value counts widen from `u8` to `u16`.
const V_LARGE_ENUMS: u8 = 3;
const V_EXPLICIT_ENUM_VALUES: u8 = 4;

// EUsmapCompressionMethod
const COMP_NONE: u8 = 0;
const COMP_OODLE: u8 = 1;
const COMP_BROTLI: u8 = 2;
const COMP_ZSTD: u8 = 3;

impl Usmap {
    /// Parse the bundled Campaign Evolved (UE 5.5.4) mappings, with the
    /// editor-plugin classes no dumped `.usmap` can hold registered on top
    /// ([`register_editor_plugin_classes`]). Without them every real session
    /// read the HLOD builder-settings exports as untyped blocks, while only the
    /// tests, which registered them by hand, decoded them fully.
    pub fn meteorite() -> Result<Self> {
        let mut usmap = Self::parse(METEORITE_USMAP)?;
        register_editor_plugin_classes(&mut usmap);
        Ok(usmap)
    }

    /// The bundled mappings, parsed once per process and shared.
    ///
    /// Parsing the 2.4 MB file is the expensive part of reading a package, so
    /// a caller that only reads the schema (rather than registering
    /// Blueprint structs into its own copy) should borrow this one. `None`
    /// when the bundled file does not parse, which every caller already
    /// treats as "no schema".
    pub fn meteorite_shared() -> Option<&'static Usmap> {
        static SHARED: std::sync::OnceLock<Option<Usmap>> = std::sync::OnceLock::new();
        SHARED.get_or_init(|| Self::meteorite().ok()).as_ref()
    }

    /// Look up a struct/class schema by name.
    pub fn get(&self, name: &str) -> Option<&UsmapStruct> {
        self.by_name.get(name).map(|&i| &self.structs[i])
    }

    /// Register (or replace) a schema at runtime. Blueprint-generated structs
    /// (e.g. a DataTable's `S_MetaHumanHeads` row struct) are absent from the
    /// native-reflection `.usmap`, so their layout must be recovered from the
    /// `UUserDefinedStruct` export and injected here before `read_struct` can
    /// decode instances of them. `properties` must already carry their
    /// serialization-order `schema_index` (0-based, derived-first).
    pub fn register_struct(
        &mut self,
        name: &str,
        super_name: Option<String>,
        properties: Vec<UsmapProperty>,
    ) {
        let prop_count = properties.iter().map(|p| u16::from(p.array_dim.max(1))).sum();
        let st = UsmapStruct { name: name.to_string(), super_name, prop_count, properties };
        if let Some(&i) = self.by_name.get(name) {
            self.structs[i] = st;
        } else {
            self.by_name.insert(name.to_string(), self.structs.len());
            self.structs.push(st);
        }
        // Any cached flattening may run through this struct.
        self.flattened.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner()).clear();
    }

    /// Flatten a class's full property schema across the super chain, in
    /// unversioned-serialization order. This mirrors the engine's
    /// `UStruct::PropertyLink` iteration, which visits the *most-derived*
    /// class's own properties first and then chains up to the base — so the
    /// flattened list is derived→base, and that is the order the fragment
    /// stream's schema index refers to.
    ///
    /// (Validated byte-perfect against a cooked `BlamMeshSynchronizationComponent`
    /// export: present fragments `{2,5,7}` land on `MeshSynchronizationDataAsset`,
    /// `AnimationClass`, `RuntimeRegions` only under derived-first ordering.)
    /// A **static array** property (`T Foo[N]`, `array_dim = N`) occupies `N`
    /// consecutive schema slots, one per element, each independently present or
    /// absent in the fragment stream. So it is emitted `array_dim` times.
    /// Ignoring this mis-indexes every property after the array and desyncs the
    /// reader — `MaterialInstance::PhysicalMaterialMap` is `array_dim = 8`,
    /// which is why `Parent` sits at schema index 9 and why every
    /// `MaterialInstanceConstant` failed to decode. Expanding by `array_dim`
    /// makes position == `schema_index` (rebased per struct) for all 10,647
    /// classes in the shipped `.usmap`. Tag classes are all `array_dim = 1`,
    /// which is why they decoded correctly regardless.
    pub fn flattened_properties(&self, name: &str) -> Option<Vec<&UsmapProperty>> {
        Some(self.flattened_slots(name)?.into_iter().map(|(p, _)| p).collect())
    }

    /// As [`Self::flattened_properties`], but pairing each slot with its index
    /// *within* a static array (`0` for a plain property).
    ///
    /// A `UPROPERTY` declared `Thing[8]` occupies eight consecutive schema
    /// slots, each independently present or absent in the fragment stream. The
    /// index is what distinguishes them; without it, a reader keyed on property
    /// name collapses all eight into whichever came last — which is exactly what
    /// happened to `MaterialInstance::PhysicalMaterialMap[8]` and the 90 other
    /// static-array properties the mappings declare.
    pub fn flattened_slots(&self, name: &str) -> Option<Vec<(&UsmapProperty, u8)>> {
        Some(self.flattened_owned_slots(name)?.into_iter().map(|(p, i, _)| (p, i)).collect())
    }

    /// As [`Self::flattened_slots`], but also naming the struct that *declares*
    /// each slot.
    ///
    /// Flattening deliberately loses this, and for reading it does not matter.
    /// It matters for any fact that is a property of the declaration rather than
    /// of the value — `bool` versus bitfield `uint8 b:1` being the one that
    /// forced this, since a flattened name alone is ambiguous: 133 bool property
    /// names in the engine headers are declared both ways by different structs.
    pub fn flattened_owned_slots(&self, name: &str) -> Option<Vec<(&UsmapProperty, u8, &str)>> {
        let plan = self.flattened_plan(name)?;
        Some(
            plan.iter()
                .map(|&(structure, property, slot)| {
                    let owner = &self.structs[structure as usize];
                    (&owner.properties[property as usize], slot, owner.name.as_str())
                })
                .collect(),
        )
    }

    /// [`Self::flattened_owned_slots`]' positions for `name`, from the cache
    /// or walked and cached now.
    fn flattened_plan(&self, name: &str) -> Option<FlatPlan> {
        if let Ok(cache) = self.flattened.read()
            && let Some(plan) = cache.get(name)
        {
            return plan.clone();
        }
        let plan = self.walk_flattened(name);
        if let Ok(mut cache) = self.flattened.write() {
            cache.insert(name.to_owned(), plan.clone());
        }
        plan
    }

    fn walk_flattened(&self, name: &str) -> Option<FlatPlan> {
        // Walk from the most-derived class up to the root, emitting each
        // struct's own properties as we go (derived→base).
        let mut out: Vec<(u32, u32, u8)> = Vec::new();
        let mut cur = *self.by_name.get(name)?;
        // An acyclic chain visits each struct at most once, so a longer walk
        // means a struct is (through its supers) its own ancestor.
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > self.structs.len() {
                return None;
            }
            let structure = &self.structs[cur];
            // Each struct's own properties, in schema-index order, each
            // occupying `array_dim` slots.
            let mut own: Vec<usize> = (0..structure.properties.len()).collect();
            own.sort_by_key(|&p| structure.properties[p].schema_index);
            for p in own {
                for i in 0..structure.properties[p].array_dim.max(1) {
                    out.push((cur as u32, p as u32, i));
                }
            }
            // A named-but-absent super is NOT the end of the chain. Treating
            // the two alike silently truncates the schema, and a truncated
            // schema is worse than none: the header's indices then land on the
            // wrong properties, or past the end. Campaign Evolved has 13 such
            // exports — Blueprint classes deriving from the unreflected
            // `XGTGPerformanceOverlayTool` natives — and each read as
            // "present schema index 28 beyond 4 props".
            match structure.super_name.as_deref() {
                Some(name) => cur = *self.by_name.get(name)?,
                None => break,
            }
        }
        Some(out.into())
    }

    /// Parse a `.usmap` from its raw (still-compressed) file bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(bytes);
        let magic = c.read_u16::<LittleEndian>()?;
        if magic != 0x30C4 {
            bail!("bad .usmap magic {magic:#06x} (expected 0x30C4)");
        }
        let version = c.read_u8()?;
        // A later layout would be parsed as this one without complaint.
        if version > V_EXPLICIT_ENUM_VALUES {
            bail!("unsupported .usmap version {version} (newest understood is {V_EXPLICIT_ENUM_VALUES})");
        }
        if version >= V_PACKAGE_VERSIONING {
            let has_versioning = c.read_i32::<LittleEndian>()?;
            if has_versioning != 0 {
                let _ue4 = c.read_i32::<LittleEndian>()?;
                let _ue5 = c.read_i32::<LittleEndian>()?;
                // FCustomVersionContainer: i32 count + count*(FGuid(16) + i32)
                let cv = c.read_i32::<LittleEndian>()?;
                for _ in 0..cv.max(0) {
                    let mut guid = [0u8; 16];
                    c.read_exact(&mut guid)?;
                    let _ver = c.read_i32::<LittleEndian>()?;
                }
                let _netcl = c.read_u32::<LittleEndian>()?;
            }
        }
        let method = c.read_u8()?;
        let comp_size = c.read_u32::<LittleEndian>()? as usize;
        let decomp_size = c.read_u32::<LittleEndian>()? as usize;
        let start = c.position() as usize;
        let payload = bytes
            .get(start..start + comp_size)
            .context("truncated .usmap: compressed payload shorter than header claims")?;

        let body = decompress(method, payload, decomp_size)?;
        if body.len() != decomp_size {
            bail!(
                "usmap decompressed size mismatch: got {}, header says {decomp_size}",
                body.len()
            );
        }
        Self::parse_body(&body, version)
    }

    fn parse_body(body: &[u8], version: u8) -> Result<Self> {
        let mut c = Cursor::new(body);

        // Names
        let n = c.read_u32::<LittleEndian>()? as usize;
        let mut names = Vec::with_capacity(crate::io::limits::prealloc(n));
        for _ in 0..n {
            let len = if version >= V_LONG_FNAME {
                c.read_u16::<LittleEndian>()? as usize
            } else {
                c.read_u8()? as usize
            };
            let mut buf = vec![0u8; len];
            c.read_exact(&mut buf)?;
            names.push(String::from_utf8_lossy(&buf).into_owned());
        }

        // Enums
        let ec = c.read_u32::<LittleEndian>()? as usize;
        let mut enums = Vec::with_capacity(crate::io::limits::prealloc(ec));
        for _ in 0..ec {
            let name = usmap_name(c.read_i32::<LittleEndian>()?, &names)?.unwrap_or_default();
            let vc = if version >= V_LARGE_ENUMS {
                c.read_u16::<LittleEndian>()? as usize
            } else {
                c.read_u8()? as usize
            };
            let mut values = Vec::with_capacity(vc);
            for _ in 0..vc {
                let value = if version >= V_EXPLICIT_ENUM_VALUES {
                    c.read_u64::<LittleEndian>()?
                } else {
                    values.len() as u64
                };
                let vn = usmap_name(c.read_i32::<LittleEndian>()?, &names)?.unwrap_or_default();
                values.push((value, vn));
            }
            enums.push(UsmapEnum { name, values });
        }

        // Structs
        let sc = c.read_u32::<LittleEndian>()? as usize;
        let mut structs = Vec::with_capacity(crate::io::limits::prealloc(sc));
        let mut by_name = HashMap::with_capacity(crate::io::limits::prealloc(sc));
        for _ in 0..sc {
            let name = usmap_name(c.read_i32::<LittleEndian>()?, &names)?.unwrap_or_default();
            let super_name = usmap_name(c.read_i32::<LittleEndian>()?, &names)?;
            let prop_count = c.read_u16::<LittleEndian>()?;
            let ser_count = c.read_u16::<LittleEndian>()? as usize;
            let mut properties = Vec::with_capacity(ser_count);
            for _ in 0..ser_count {
                let schema_index = c.read_u16::<LittleEndian>()?;
                let array_dim = c.read_u8()?;
                let pname = usmap_name(c.read_i32::<LittleEndian>()?, &names)?.unwrap_or_default();
                let ty = read_property_type(&mut c, &names, TOP)?;
                properties.push(UsmapProperty { schema_index, array_dim, name: pname.into(), ty });
            }
            by_name.insert(name.clone(), structs.len());
            structs.push(UsmapStruct { name, super_name, prop_count, properties });
        }

        if c.position() as usize != body.len() {
            skip_extensions(&mut c)?;
        }
        let consumed = c.position() as usize;
        if consumed != body.len() {
            bail!("usmap body under/over-read: consumed {consumed} of {}", body.len());
        }
        Ok(Self { names, enums, structs, by_name, flattened: Default::default() })
    }
}

/// Skip the optional UE4SS custom-extension container appended after the core
/// mappings. PPTH carries object paths and EATR carries reflected attributes;
/// neither changes the property schemas consumed by this reader, but current
/// FModel-compatible dumps include both and must still be accepted.
fn skip_extensions(c: &mut Cursor<&[u8]>) -> Result<()> {
    const CEXT_MAGIC: u32 = u32::from_le_bytes(*b"CEXT");
    let magic = c.read_u32::<LittleEndian>()?;
    if magic != CEXT_MAGIC {
        bail!("unexpected trailing usmap data (magic {magic:#010x})");
    }
    let version = c.read_u8()?;
    if version != 0 {
        bail!("unsupported usmap extension container version {version}");
    }
    let extension_count = c.read_u32::<LittleEndian>()? as usize;
    for _ in 0..extension_count {
        let _id = c.read_u32::<LittleEndian>()?;
        let size = c.read_u32::<LittleEndian>()? as u64;
        let end = c
            .position()
            .checked_add(size)
            .ok_or_else(|| anyhow::anyhow!("usmap extension size overflow"))?;
        if end > c.get_ref().len() as u64 {
            bail!("truncated usmap extension payload");
        }
        c.set_position(end);
    }
    Ok(())
}

fn decompress(method: u8, payload: &[u8], decomp_size: usize) -> Result<Vec<u8>> {
    match method {
        COMP_NONE => Ok(payload.to_vec()),
        COMP_ZSTD => {
            let mut dec = ruzstd::StreamingDecoder::new(payload)
                .map_err(|e| anyhow::anyhow!("zstd init: {e}"))?;
            let mut out = Vec::with_capacity(crate::io::limits::prealloc(decomp_size));
            // Bounded one byte past the declared size: that is enough for the
            // caller's size check to fire, without inflating a crafted stream
            // without limit first.
            (&mut dec)
                .take(decomp_size as u64 + 1)
                .read_to_end(&mut out)
                .map_err(|e| anyhow::anyhow!("zstd decode: {e}"))?;
            Ok(out)
        }
        COMP_OODLE => bail!("Oodle-compressed .usmap not yet supported"),
        COMP_BROTLI => bail!("Brotli-compressed .usmap not yet supported"),
        other => bail!("unknown .usmap compression method {other}"),
    }
}

/// A `.usmap` name reference: `-1` names nothing, and any other index must be
/// inside the name table. Reading a bad one as empty, or a bad super as none,
/// would truncate a schema silently and fail far away instead.
fn usmap_name(idx: i32, names: &[String]) -> Result<Option<String>> {
    if idx == -1 {
        return Ok(None);
    }
    usize::try_from(idx)
        .ok()
        .and_then(|i| names.get(i).cloned())
        .map(Some)
        .with_context(|| format!("usmap name index {idx} out of range ({} names)", names.len()))
}

/// One property type, recursing into its inner types while `depth` allows. A
/// crafted file could nest them until the stack overflows, and UE nests only a
/// few levels, so anything past [`super::limits::MAX_DEPTH`] is refused.
fn read_property_type(c: &mut Cursor<&[u8]>, names: &[String], depth: Depth) -> Result<PropertyType> {
    let t = c.read_u8()?;
    Ok(match t {
        // ByteProperty carries no trailing data in this format; an
        // enum-typed byte is encoded as `EnumProperty<ByteProperty>`.
        0 => PropertyType::Byte { enum_name: None },
        1 => PropertyType::Bool,
        2 => PropertyType::Int,
        3 => PropertyType::Float,
        4 => PropertyType::Object,
        5 => PropertyType::Name,
        6 => PropertyType::Delegate,
        7 => PropertyType::Double,
        8 => PropertyType::Array(Box::new(read_property_type(c, names, depth.enter("usmap property type")?)?)),
        9 => PropertyType::Struct(usmap_name(c.read_i32::<LittleEndian>()?, names)?.unwrap_or_default()),
        10 => PropertyType::Str,
        11 => PropertyType::Text,
        12 => PropertyType::Interface,
        13 => PropertyType::MulticastDelegate,
        14 => PropertyType::WeakObject,
        15 => PropertyType::LazyObject,
        16 => PropertyType::AssetObject,
        17 => PropertyType::SoftObject,
        18 => PropertyType::UInt64,
        19 => PropertyType::UInt32,
        20 => PropertyType::UInt16,
        21 => PropertyType::Int64,
        22 => PropertyType::Int16,
        23 => PropertyType::Int8,
        24 => {
            let k = read_property_type(c, names, depth.enter("usmap property type")?)?;
            let v = read_property_type(c, names, depth.enter("usmap property type")?)?;
            PropertyType::Map(Box::new(k), Box::new(v))
        }
        25 => PropertyType::Set(Box::new(read_property_type(c, names, depth.enter("usmap property type")?)?)),
        26 => {
            let inner = read_property_type(c, names, depth.enter("usmap property type")?)?;
            let enum_name = usmap_name(c.read_i32::<LittleEndian>()?, names)?.unwrap_or_default();
            PropertyType::Enum { inner: Box::new(inner), enum_name }
        }
        27 => PropertyType::FieldPath,
        28 => PropertyType::Optional(Box::new(read_property_type(c, names, depth.enter("usmap property type")?)?)),
        29 => PropertyType::Utf8Str,
        30 => PropertyType::AnsiStr,
        other => PropertyType::Unknown(other),
    })
}

/// Schemas for classes the shipped game references but that no `.usmap` dumped
/// from it can contain.
///
/// A `.usmap` is a snapshot of a *running* process's reflection data. Campaign
/// Evolved's cooked packages carry exports of editor-plugin classes
/// (`WorldPartitionHLODUtilities`, `PerformanceOverlayTool`) because the cooker
/// ran in the editor with those plugins loaded — their names are even in the
/// shipped `global.utoc` script-object table. But the shipped executable does
/// not contain those modules at all (their class names do not appear in it), so
/// the reflection data is not there to dump and the runtime could not construct
/// them either.
///
/// The HLOD builder settings (`HLODBuilderMeshMergeSettings`,
/// `HLODBuilderInstancingSettings`) are stock Unreal, so their layouts are
/// recovered from the engine's own definitions and registered here, each
/// corpus-checked: the export must decode *and* account for every byte. The
/// performance-overlay classes are not recoverable from anything shipped and
/// are not registered; their exports read as
/// [`UnreflectedBlock`](super::export::UnreflectedBlock)s.
pub fn register_editor_plugin_classes(usmap: &mut Usmap) {
    let obj = |index: u16, name: &str, ty: PropertyType| UsmapProperty {
        schema_index: index,
        array_dim: 1,
        name: name.into(),
        ty,
    };

    // `UHLODBuilderMeshMergeSettings : UHLODBuilderSettings` — the merge
    // settings struct then an optional override material. Confirmed against
    // `HLODLayer_Merged`, whose 45-byte export is a 2-byte header (properties 0
    // and 1 present), a 35-byte `FMeshMergingSettings` block, the material as
    // `fa ff ff ff` (import -6), and the four-byte object trailer.
    usmap.register_struct(
        "HLODBuilderMeshMergeSettings",
        Some("HLODBuilderSettings".to_string()),
        vec![
            obj(0, "MeshMergeSettings", PropertyType::Struct("MeshMergingSettings".to_string())),
            obj(1, "HLODMaterial", PropertyType::Object),
        ],
    );

    // `UHLODBuilderInstancingSettings : UHLODBuilderSettings`.
    usmap.register_struct(
        "HLODBuilderInstancingSettings",
        Some("HLODBuilderSettings".to_string()),
        vec![obj(0, "bDisallowNanite", PropertyType::Bool)],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundled_mappings_carry_the_editor_plugin_classes() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        assert!(usmap.get("HLODBuilderMeshMergeSettings").is_some());
        assert!(usmap.get("HLODBuilderInstancingSettings").is_some());
        let shared = Usmap::meteorite_shared().expect("bundled usmap");
        assert!(shared.get("HLODBuilderMeshMergeSettings").is_some());
    }

    /// A flattened schema is cached, and re-registering a struct the chain
    /// runs through is seen by the next flattening rather than served stale.
    #[test]
    fn a_reregistered_struct_is_seen_by_the_next_flattening() {
        let mut usmap = Usmap::meteorite().expect("bundled usmap");
        let prop = |index: u16, name: &str| UsmapProperty {
            schema_index: index,
            array_dim: 1,
            name: name.into(),
            ty: PropertyType::Int,
        };
        usmap.register_struct("CacheProbeBase", None, vec![prop(0, "Base")]);
        usmap.register_struct("CacheProbe", Some("CacheProbeBase".into()), vec![prop(1, "B"), prop(0, "A")]);
        let names = |usmap: &Usmap| -> Vec<String> {
            usmap
                .flattened_owned_slots("CacheProbe")
                .unwrap()
                .into_iter()
                .map(|(p, _, owner)| format!("{owner}.{}", p.name))
                .collect()
        };
        let first = names(&usmap);
        assert_eq!(first, ["CacheProbe.A", "CacheProbe.B", "CacheProbeBase.Base"]);
        assert_eq!(names(&usmap), first, "served from the cache unchanged");
        usmap.register_struct("CacheProbeBase", None, vec![prop(0, "Other")]);
        assert_eq!(names(&usmap), ["CacheProbe.A", "CacheProbe.B", "CacheProbeBase.Other"]);
    }

    #[test]
    fn a_property_type_nested_past_the_depth_limit_is_refused_not_a_stack_overflow() {
        // 100,000 `ArrayProperty` tags, each naming another as its inner type.
        let bytes = vec![8u8; 100_000];
        let mut c = Cursor::new(&bytes[..]);
        let error = read_property_type(&mut c, &[], TOP).unwrap_err();
        assert!(format!("{error:#}").contains("nested"), "{error:#}");
    }

    #[test]
    fn a_usmap_newer_than_the_layout_understood_is_refused() {
        let mut bytes = 0x30C4u16.to_le_bytes().to_vec();
        bytes.push(V_EXPLICIT_ENUM_VALUES + 1);
        bytes.extend_from_slice(&[0; 16]);
        let error = Usmap::parse(&bytes).unwrap_err();
        assert!(format!("{error:#}").contains("version"), "{error:#}");
    }

    #[test]
    fn a_version_one_usmap_reads_byte_wide_name_lengths() {
        // One name, "Ab", with a u8 length; no enums, no structs.
        let mut body = 1u32.to_le_bytes().to_vec();
        body.push(2);
        body.extend_from_slice(b"Ab");
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        let usmap = Usmap::parse_body(&body, V_PACKAGE_VERSIONING).expect("parses");
        assert_eq!(usmap.names, ["Ab"]);
    }

    #[test]
    fn a_usmap_name_index_past_the_table_is_an_error_and_minus_one_is_none() {
        let names = vec!["A".to_owned()];
        assert_eq!(usmap_name(-1, &names).unwrap(), None);
        assert_eq!(usmap_name(0, &names).unwrap().as_deref(), Some("A"));
        assert!(usmap_name(1, &names).is_err());
        assert!(usmap_name(-2, &names).is_err());
    }

    #[test]
    fn a_huge_declared_name_count_does_not_reserve_before_reading() {
        // u32::MAX names declared, none present: a read error, not an abort.
        let bytes = u32::MAX.to_le_bytes();
        assert!(Usmap::parse_body(&bytes, 0).is_err());
    }

    #[test]
    fn a_tag_data_asset_with_a_missing_super_has_a_schema_as_flattening_does() {
        let mut usmap = Usmap::meteorite().expect("bundled usmap");
        usmap.register_struct("BlamProbeTagDataAsset", Some("NoSuchProbeBase".into()), Vec::new());
        assert!(crate::iostore::object::block::flattened_schema("BlamProbeTagDataAsset", &usmap).is_ok());
        assert!(crate::iostore::object::block::has_schema("BlamProbeTagDataAsset", &usmap));
        usmap.register_struct("OtherProbe", Some("NoSuchProbeBase".into()), Vec::new());
        assert!(!crate::iostore::object::block::has_schema("OtherProbe", &usmap));
    }

    #[test]
    fn a_registered_struct_counts_its_own_slots_as_a_parsed_one_does() {
        let mut usmap = Usmap::meteorite().expect("bundled usmap");
        let prop = |index: u16, array_dim: u8| UsmapProperty {
            schema_index: index,
            array_dim,
            name: format!("P{index}").into(),
            ty: PropertyType::Int,
        };
        usmap.register_struct("SlotCountProbe", Some("Object".into()), vec![prop(0, 3), prop(3, 1)]);
        assert_eq!(usmap.get("SlotCountProbe").unwrap().prop_count, 4);
        // The parsed structs follow the same rule.
        for st in usmap.structs.iter().take(200) {
            let own: u16 = st.properties.iter().map(|p| u16::from(p.array_dim.max(1))).sum();
            assert_eq!(st.prop_count, own, "{}", st.name);
        }
    }

    #[test]
    fn a_super_chain_that_loops_has_no_schema_instead_of_hanging() {
        let mut usmap = Usmap::meteorite().expect("bundled usmap");
        usmap.register_struct("LoopProbeA", Some("LoopProbeB".into()), Vec::new());
        usmap.register_struct("LoopProbeB", Some("LoopProbeA".into()), Vec::new());
        usmap.register_struct("LoopProbeSelf", Some("LoopProbeSelf".into()), Vec::new());
        assert!(usmap.flattened_owned_slots("LoopProbeA").is_none());
        assert!(usmap.flattened_owned_slots("LoopProbeSelf").is_none());
        assert!(!crate::iostore::object::block::has_schema("LoopProbeA", &usmap));
        assert!(!crate::iostore::object::block::has_schema("LoopProbeSelf", &usmap));
    }

    #[test]
    fn the_shared_meteorite_mappings_are_parsed_once_and_reused() {
        let first = Usmap::meteorite_shared().expect("bundled usmap parses");
        let second = Usmap::meteorite_shared().expect("bundled usmap parses");
        assert!(std::ptr::eq(first, second));
        assert_eq!(first.structs.len(), Usmap::meteorite().unwrap().structs.len());
    }

    #[test]
    fn parses_bundled_meteorite_usmap() {
        // The dump itself, before `meteorite` adds the editor-plugin classes
        // the native reflection leaves out: these counts fingerprint the file.
        let m = Usmap::parse(METEORITE_USMAP).expect("parse bundled usmap");
        // Fingerprint of the bundled asset, so replacing it is a deliberate act
        // rather than a silent one. These move whenever the mappings are
        // re-dumped for a game update — they are not an invariant, and
        // `bundled_mappings_still_cover_the_tag_classes` below is what actually
        // guards against a bad dump.
        //
        // Last updated for CU3 (asset commit "Update bundled Meteorite mappings
        // for CU3"). That dump is native-reflection only: it dropped the 315
        // Blueprint-generated `*_C` classes the previous one carried, which
        // costs nothing because a Blueprint class is never looked up by name —
        // see `World::class_key`, which resolves it as a PackageImport/Export
        // through a synthetic `pkg#hash` key instead.
        assert_eq!(m.names.len(), 54443, "name count");
        assert_eq!(m.enums.len(), 2394, "enum count");
        assert_eq!(m.structs.len(), 12462, "struct count");

        let sk = m.get("SkeletalMesh").expect("SkeletalMesh schema");
        assert_eq!(sk.super_name.as_deref(), Some("SkinnedAsset"));
        assert_eq!(sk.properties.len(), 33);
        assert_eq!(&*sk.properties[0].name, "Skeleton");
        assert!(matches!(sk.properties[0].ty, PropertyType::Object));
        // Materials: ArrayProperty<StructProperty<SkeletalMaterial>>
        let mats = sk.properties.iter().find(|p| &*p.name == "Materials").unwrap();
        match &mats.ty {
            PropertyType::Array(inner) => {
                assert!(matches!(inner.as_ref(), PropertyType::Struct(n) if n == "SkeletalMaterial"));
            }
            other => panic!("Materials type = {other:?}"),
        }

        // Flattened schema walks the super chain past SkinnedAsset.
        let flat = m.flattened_properties("SkeletalMesh").expect("flatten");
        assert!(flat.len() > sk.properties.len(), "flattened includes ancestors");
    }

    /// What a re-dump must not lose.
    ///
    /// The three counts above are a fingerprint, not a check: they go stale on
    /// every game update, and the failure they produce ("name count") says
    /// nothing about whether the new mappings are any good. This is the part
    /// worth failing on — the tag bridge reads Halo's own classes out of the
    /// `.usmap`, so a dump that dropped them would break decoding while the
    /// counts merely looked different.
    ///
    /// 462 `Blam*` classes, measured across both the pre-CU3 and CU3 dumps —
    /// unchanged by that update, which only shed Blueprint-generated ones.
    #[test]
    fn bundled_mappings_still_cover_the_tag_classes() {
        let m = Usmap::meteorite().expect("parse bundled usmap");
        let blam = m.structs.iter().filter(|s| s.name.starts_with("Blam")).count();
        assert_eq!(blam, 462, "Blam* class count");

        // The root every tag wrapper derives from, and the classes the asset
        // readers key on. A dump missing any of these is unusable regardless of
        // how many names it has.
        for class in [
            "BlamTagDataAssetBase",
            "StaticMesh",
            "SkeletalMesh",
            "Texture2D",
            "MaterialInstanceConstant",
            "DataTable",
        ] {
            assert!(m.get(class).is_some(), "{class} missing from the mappings");
        }
    }

    #[test]
    fn skips_current_ue4ss_extension_container() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"CEXT");
        bytes.push(0);
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(b"PPTH");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(b"abc");
        bytes.extend_from_slice(b"EATR");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(b"defg");

        let mut cursor = Cursor::new(bytes.as_slice());
        skip_extensions(&mut cursor).expect("extension container");
        assert_eq!(cursor.position() as usize, bytes.len());
    }


    /// One extension container: `CEXT`, the version byte, a count of one, then
    /// an extension whose declared size is `size` with `payload` behind it.
    fn extension_container(magic: [u8; 4], version: u8, size: u32, payload: &[u8]) -> Vec<u8> {
        let mut bytes = magic.to_vec();
        bytes.push(version);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(b"PPTH");
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn an_extension_container_with_bad_magic_version_or_size_is_refused() {
        let bad_magic = extension_container(*b"XEXT", 0, 3, b"abc");
        assert!(skip_extensions(&mut Cursor::new(bad_magic.as_slice())).is_err());
        let bad_version = extension_container(*b"CEXT", 1, 3, b"abc");
        assert!(skip_extensions(&mut Cursor::new(bad_version.as_slice())).is_err());
        let overrun = extension_container(*b"CEXT", 0, 99, b"abc");
        assert!(skip_extensions(&mut Cursor::new(overrun.as_slice())).is_err());
    }

    #[test]
    fn an_extension_stops_at_its_declared_size_not_at_the_end_of_the_buffer() {
        let bytes = extension_container(*b"CEXT", 0, 2, b"abcd");
        let mut cursor = Cursor::new(bytes.as_slice());
        skip_extensions(&mut cursor).unwrap();
        assert_eq!(cursor.position() as usize, bytes.len() - 2);
    }

    #[test]
    fn a_usmap_body_with_trailing_garbage_is_refused() {
        // Empty name, enum and struct tables, then bytes that are not CEXT.
        let mut body = vec![0u8; 12];
        body.extend_from_slice(b"junk");
        assert!(Usmap::parse_body(&body, V_EXPLICIT_ENUM_VALUES).is_err());
        let mut with_extension = vec![0u8; 12];
        with_extension.extend_from_slice(&extension_container(*b"CEXT", 0, 3, b"abc"));
        assert!(Usmap::parse_body(&with_extension, V_EXPLICIT_ENUM_VALUES).is_ok());
    }
}
