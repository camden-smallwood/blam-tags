//! Reflection tails: struct, function, class and Blueprint-generated class.

use super::*;

/// `UStruct::Serialize` — the layer under every function, class and script
/// struct: 11,250 exports across seven classes.
///
/// The `FField` chain and the Kismet bytecode are both their own sub-formats with
/// no writer in this crate, so they stay spans. What the model owns is the
/// framing: the super-struct reference, the child list, and the two sizes.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UStruct::Serialize` (Class.cpp).
pub struct StructTail {
    pub super_struct: i32,
    /// `ChildArray` — an `FPackageIndex` per entry.
    pub children: Vec<i32>,
    /// The `FField` chain, exactly as `read_field_chain` consumed it.
    pub field_chain: Vec<u8>,
    /// Written ahead of the script and *not* equal to its length — the engine
    /// writes a bytecode size and a separate storage size.
    pub bytecode_size: i32,
    pub script: Vec<u8>,
}

impl StructTail {
    pub(in crate::iostore::object) fn read(r: &mut Reader) -> Result<Self> {
        let super_struct = r.i32()?;
        let children = read_i32_array(r, "ChildArray")?;
        let at = r.o;
        r.struct_fields = Some(super::super::reflect::read_field_chain(r)?);
        let field_chain = r.b[at..r.o].to_vec();
        let bytecode_size = r.i32()?;
        let storage = r.i32()?;
        if !(0..=16_000_000).contains(&storage) {
            bail!("implausible ScriptStorageSize {storage}");
        }
        Ok(StructTail {
            super_struct,
            children,
            field_chain,
            bytecode_size,
            script: r.take(storage as usize)?.to_vec(),
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut self.super_struct.to_owned())?;
        write_i32_array(ar, &self.children)?;
        let n = self.field_chain.len();
        ar.put_bytes(&self.field_chain, n)?;
        ar.i32(&mut self.bytecode_size.to_owned())?;
        ar.i32(&mut (self.script.len() as i32))?;
        let n = self.script.len();
        ar.put_bytes(&self.script, n)
    }
}

/// `UFunction::Serialize`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UFunction::Serialize` (Class.cpp).
pub struct FunctionTail {
    pub function_flags: u32,
    /// `RepOffset`, written only for `FUNC_Net`.
    pub rep_offset: Option<u16>,
    pub event_graph_function: i32,
    pub event_graph_call_offset: i32,
}

impl FunctionTail {
    const FUNC_NET: u32 = 0x0040;

    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        let function_flags = r.u32()?;
        Ok(FunctionTail {
            function_flags,
            rep_offset: (function_flags & Self::FUNC_NET != 0)
                .then(|| r.u16())
                .transpose()?,
            event_graph_function: r.i32()?,
            event_graph_call_offset: r.i32()?,
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.u32(&mut self.function_flags.to_owned())?;
        match (self.rep_offset, self.function_flags & Self::FUNC_NET != 0) {
            (Some(v), true) => ar.u16(&mut v.to_owned())?,
            (None, false) => {}
            _ => bail!("RepOffset presence disagrees with FUNC_Net"),
        }
        ar.i32(&mut self.event_graph_function.to_owned())?;
        ar.i32(&mut self.event_graph_call_offset.to_owned())
    }
}

/// `UClass::Serialize`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UClass::Serialize` (Class.cpp).
pub struct ClassTail {
    pub func_map: Vec<FuncMapEntry>,
    pub class_flags: u32,
    pub class_within: i32,
    pub class_config_name: FName,
    pub class_generated_by: i32,
    pub interfaces: Vec<ImplementedInterface>,
    pub deprecated_flag: u32,
    pub deprecated_name: FName,
    pub cooked: u32,
    pub class_default_object: i32,
}

impl ClassTail {
    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        Ok(ClassTail {
            func_map: {
                let n = bounded_count(r.i32()?, "FuncMap", r.o - 4)?;
                read_vec(r, "FuncMap", n)?
            },
            class_flags: r.u32()?,
            class_within: r.i32()?,
            class_config_name: r.fname()?,
            class_generated_by: r.i32()?,
            interfaces: {
                let n = bounded_count(r.i32()?, "Interfaces", r.o - 4)?;
                read_vec(r, "Interfaces", n)?
            },
            deprecated_flag: r.u32()?,
            deprecated_name: r.fname()?,
            cooked: r.u32()?,
            class_default_object: r.i32()?,
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        write_vec(ar, &self.func_map)?;
        ar.u32(&mut self.class_flags.to_owned())?;
        ar.i32(&mut self.class_within.to_owned())?;
        ar.fname(&mut self.class_config_name.clone())?;
        ar.i32(&mut self.class_generated_by.to_owned())?;
        write_vec(ar, &self.interfaces)?;
        ar.u32(&mut self.deprecated_flag.to_owned())?;
        ar.fname(&mut self.deprecated_name.clone())?;
        ar.u32(&mut self.cooked.to_owned())?;
        ar.i32(&mut self.class_default_object.to_owned())
    }
}

/// `UBlueprintGeneratedClass::Serialize`'s cooked editor tags.
///
/// Mirrors UE 5.5.4 BlueprintGeneratedClass.cpp:2537-2550: when
/// `FFortniteMainBranchObjectVersion >= BPGCCookedEditorTags` and the archive
/// filters editor-only data, both always true for Campaign Evolved's
/// unversioned cook, `Ar << CookedEditorTags` writes the map's count and pairs
/// unconditionally, so an empty map is still its four-byte zero count. There is
/// no bytes-left guard in the engine; skipping the count when four or fewer
/// bytes remained left exactly that empty map unread.
#[derive(Debug, Clone, PartialEq)]
pub struct BlueprintGeneratedClassTail {
    pub editor_tags: Vec<(FName, FStr)>,
}

impl BlueprintGeneratedClassTail {
    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "EditorTags", r.o - 4)?
        };
        let mut editor_tags = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            editor_tags.push((r.fname()?, r.fstring()?));
        }
        Ok(BlueprintGeneratedClassTail { editor_tags })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        let mut n = i32::try_from(self.editor_tags.len())?;
        ar.i32(&mut n)?;
        for (name, value) in &self.editor_tags {
            ar.fname(&mut name.clone())?;
            ar.fstring(&mut value.clone())?;
        }
        Ok(())
    }
}
