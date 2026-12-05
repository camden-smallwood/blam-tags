//! Shader maps, Niagara scripts and the material chain.

use super::*;

/// One vtable patch table inside a shader map's pointer table.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FPointerTableBase` vtable patches (MemoryImage.cpp).
pub struct VTablePatchTable {
    pub type_name_hash: HashedName,
    /// `VTableOffset` and `Offset` per patch.
    pub patches: Vec<VTablePatch>,
}

/// One name patch table — script names and memory-image names share the shape.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FPointerTableBase` name patches (MemoryImage.cpp).
pub struct NamePatchTable {
    pub name: FName,
    pub offsets: Vec<u32>,
}

/// Where a shader map's bytecode lives.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FShaderMapResourceCode::Serialize` (Shader.cpp).
pub enum ShaderCode {
    /// In a shared shader library; only the hash is in the package.
    Shared { hash: [u8; 20] },
    /// Inlined — `FShaderMapResourceCode::Serialize`.
    Inline {
        resource_hash: [u8; 20],
        /// One `FSHAHash` per shader.
        shader_hashes: Vec<ShaHash>,
        /// Each entry is two `FSharedBuffer`s, each a `uint64` length then that
        /// many bytes. The bytecode itself is leaf data.
        resources: Vec<(Vec<u8>, Vec<u8>)>,
    },
}

/// `FMemoryImageResult::LoadFromArchive` plus the pointer and patch tables — a
/// compiled shader map as it sits in a package.
///
/// The frozen memory image and the compiled bytecode stay byte strings; the
/// tables that address and relocate them are values.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FMemoryImageResult::LoadFromArchive` (MemoryImage.cpp).
pub struct ShaderMap {
    pub layout_params: PlatformTypeLayoutParameters,
    pub frozen_image: Vec<u8>,
    /// An `FName`, a layout size and an `FSHAHash` per dependency.
    pub type_dependencies: Vec<MemoryImageTypeDependency>,
    /// `FHashedName` per entry. The two *counts* are written adjacently and only
    /// then the combined run of hashes, so these cannot be read as two
    /// independent count-then-payload arrays — doing so put a vertex-factory
    /// count of 466,651,457 in the middle of the hash data.
    pub shader_types: Vec<HashedName>,
    pub vertex_factory_types: Vec<HashedName>,
    /// Niagara's pointer table adds the data-interface type names.
    pub data_interface_types: Option<Vec<FStr>>,
    pub vtable_patches: Vec<VTablePatchTable>,
    pub script_name_patches: Vec<NamePatchTable>,
    pub image_name_patches: Vec<NamePatchTable>,
    /// `FShaderMapBase::Serialize`'s `ShaderPlatformName` (ShaderMap.cpp:307-311),
    /// a real name-map entry rather than a hash.
    pub shader_platform_name: FName,
    pub code: ShaderCode,
}

impl ShaderMap {
    pub(super) fn read(r: &mut Reader, niagara_pointer_table: bool) -> Result<Self> {
        let layout_params = {
            let mut p = PlatformTypeLayoutParameters::default();
            p.serialize(r)?;
            p
        };
        // Bounded by the bytes actually left: `take` slices before anything
        // is copied, so a flat ceiling only refused images that are real.
        let n = {
            let n = r.i32()?;
            usize::try_from(n)
                .with_context(|| format!("negative frozen memory image size {n} @ {}", r.o - 4))?
        };
        let frozen_image = r.take(n)?.to_vec();
        let n = bounded_count(r.i32()?, "memory image type dependencies", r.o - 4)?;
        let type_dependencies: Vec<MemoryImageTypeDependency> =
            read_vec(r, "memory image type dependencies", n)?;
        let n_types = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "shader types", r.o - 4)?
        };
        let n_vf = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "vertex factory types", r.o - 4)?
        };
        let hashed = |r: &mut Reader, n: usize| -> Result<Vec<HashedName>> {
            (0..n)
                .map(|_| {
                    let mut h = HashedName::default();
                    h.serialize(r)?;
                    Ok(h)
                })
                .collect()
        };
        let shader_types = hashed(r, n_types)?;
        let vertex_factory_types = hashed(r, n_vf)?;
        let data_interface_types = niagara_pointer_table
            .then(|| -> Result<Vec<FStr>> {
                let n = {
                    let n = r.i32()?;
                    super::super::limits::bounded(n, MAX_NATIVE_COUNT, "data interface types", r.o - 4)?
                };
                (0..n).map(|_| r.fstring()).collect()
            })
            .transpose()?;
        // The three patch-table counts are written up front, then the tables
        // follow in order — so all three counts must be read before any table.
        let count = |r: &mut Reader, what: &str| -> Result<usize> {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, what, r.o - 4)
        };
        let n_vtable = count(r, "vtable patch tables")?;
        let n_script = count(r, "script name patch tables")?;
        let n_image = count(r, "memory image name patch tables")?;
        let mut vtable_patches = Vec::with_capacity(n_vtable.min(64));
        for _ in 0..n_vtable {
            vtable_patches.push(VTablePatchTable {
                type_name_hash: {
                    let mut h = HashedName::default();
                    h.serialize(r)?;
                    h
                },
                patches: {
                    let n = bounded_count(r.i32()?, "vtable patches", r.o - 4)?;
                    read_vec(r, "vtable patches", n)?
                },
            });
        }
        let name_table = |r: &mut Reader, n: usize| -> Result<Vec<NamePatchTable>> {
            let mut out = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                out.push(NamePatchTable {
                    name: r.fname()?,
                    offsets: {
                        let n = bounded_count(r.i32()?, "name patches", r.o - 4)?;
                        (0..n).map(|_| r.u32()).collect::<Result<_>>()?
                    },
                });
            }
            Ok(out)
        };
        let script_name_patches = name_table(r, n_script)?;
        let image_name_patches = name_table(r, n_image)?;
        let share_code = r.u32()? != 0;
        let shader_platform_name = r.fname()?;
        let code = if share_code {
            ShaderCode::Shared {
                hash: r.take(20)?.try_into().expect("20 bytes"),
            }
        } else {
            let resource_hash = r.take(20)?.try_into().expect("20 bytes");
            let n = bounded_count(r.i32()?, "shader hashes", r.o - 4)?;
            let shader_hashes: Vec<ShaHash> = read_vec(r, "shader hashes", n)?;
            let n = {
                let n = r.i32()?;
                super::super::limits::bounded(n, MAX_NATIVE_COUNT, "shader code resources", r.o - 4)?
            };
            let mut resources = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                let mut buf = || -> Result<Vec<u8>> {
                    let len = usize::try_from(r.u64()?).context("implausible shader buffer")?;
                    Ok(r.take(len)?.to_vec())
                };
                let a = buf()?;
                let b = buf()?;
                resources.push((a, b));
            }
            ShaderCode::Inline {
                resource_hash,
                shader_hashes,
                resources,
            }
        };
        Ok(ShaderMap {
            layout_params,
            frozen_image,
            type_dependencies,
            shader_types,
            vertex_factory_types,
            data_interface_types,
            vtable_patches,
            script_name_patches,
            image_name_patches,
            shader_platform_name,
            code,
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        self.layout_params.clone().serialize(ar)?;
        ar.i32(&mut (self.frozen_image.len() as i32))?;
        let n = self.frozen_image.len();
        ar.put_bytes(&self.frozen_image, n)?;
        write_vec(ar, &self.type_dependencies)?;
        ar.i32(&mut (self.shader_types.len() as i32))?;
        ar.i32(&mut (self.vertex_factory_types.len() as i32))?;
        for h in self.shader_types.iter().chain(&self.vertex_factory_types) {
            h.clone().serialize(ar)?;
        }
        if let Some(v) = &self.data_interface_types {
            ar.i32(&mut (v.len() as i32))?;
            for s in v {
                ar.fstring(&mut s.clone())?;
            }
        }
        ar.i32(&mut (self.vtable_patches.len() as i32))?;
        ar.i32(&mut (self.script_name_patches.len() as i32))?;
        ar.i32(&mut (self.image_name_patches.len() as i32))?;
        for t in &self.vtable_patches {
            t.type_name_hash.clone().serialize(ar)?;
            write_vec(ar, &t.patches)?;
        }
        for t in self
            .script_name_patches
            .iter()
            .chain(&self.image_name_patches)
        {
            ar.fname(&mut t.name.clone())?;
            write_u32_array(ar, &t.offsets)?;
        }
        match &self.code {
            ShaderCode::Shared { hash } => {
                ar.u32(&mut 1)?;
                ar.fname(&mut self.shader_platform_name.clone())?;
                ar.raw(&mut hash.to_vec(), 20)?;
            }
            ShaderCode::Inline {
                resource_hash,
                shader_hashes,
                resources,
            } => {
                ar.u32(&mut 0)?;
                ar.fname(&mut self.shader_platform_name.clone())?;
                ar.raw(&mut resource_hash.to_vec(), 20)?;
                write_vec(ar, shader_hashes)?;
                ar.i32(&mut (resources.len() as i32))?;
                for (a, b) in resources {
                    for buf in [a, b] {
                        ar.u64(&mut (buf.len() as u64))?;
                        let n = buf.len();
                        ar.put_bytes(buf, n)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// One of a `UNiagaraScript`'s compiled shader resources.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FNiagaraShaderScript::SerializeShaderMap` (NiagaraShared.cpp).
pub struct NiagaraShaderResource {
    pub cooked: bool,
    pub num_permutations: i32,
    pub base_compile_hash: Vec<u8>,
    /// An uncooked resource writes nothing more; a cooked one says whether a map
    /// compiled, and only then is there a map.
    pub shader_map: Option<Option<Box<ShaderMap>>>,
}

/// `UNiagaraScript`'s tail: its compiled shader maps, or nothing at all.
///
/// A script with no shader maps ends at the property block, so the tail is empty
/// — which is not the same as a script whose resource count is zero.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UNiagaraScript::Serialize` (NiagaraScript.cpp).
pub struct NiagaraScriptTail {
    pub resources: Vec<NiagaraShaderResource>,
}

impl NiagaraScriptTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "Niagara shader resources", r.o - 4)?
        };
        let mut resources = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            let cooked = r.u32()? != 0;
            let num_permutations = r.i32()?;
            let h = {
                let h = r.i32()?;
                super::super::limits::bounded(h, MAX_NATIVE_COUNT, "BaseCompileHash", r.o - 4)?
            };
            let base_compile_hash = r.take(h)?.to_vec();
            let shader_map = cooked
                .then(|| -> Result<Option<Box<ShaderMap>>> {
                    (r.u32()? != 0)
                        .then(|| ShaderMap::read(r, true).map(Box::new))
                        .transpose()
                })
                .transpose()?;
            resources.push(NiagaraShaderResource {
                cooked,
                num_permutations,
                base_compile_hash,
                shader_map,
            });
        }
        Ok(NiagaraScriptTail { resources })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut (self.resources.len() as i32))?;
        for res in &self.resources {
            ar.u32(&mut u32::from(res.cooked))?;
            ar.i32(&mut res.num_permutations.to_owned())?;
            ar.i32(&mut (res.base_compile_hash.len() as i32))?;
            let n = res.base_compile_hash.len();
            ar.put_bytes(&res.base_compile_hash, n)?;
            match (&res.shader_map, res.cooked) {
                (Some(m), true) => match m {
                    Some(map) => {
                        ar.u32(&mut 1)?;
                        map.write(ar)?;
                    }
                    None => ar.u32(&mut 0)?,
                },
                (None, false) => {}
                _ => bail!("shader map presence disagrees with the cooked flag"),
            }
        }
        Ok(())
    }
}

/// One `FMaterialResourceLocOnDisk`: where a resource starts and which
/// feature/quality level it was compiled for.
#[derive(Debug, Clone, Copy, PartialEq)]
/// Mirrors `FMaterialResourceLocOnDisk` (MaterialShared.h).
pub struct MaterialResourceLoc {
    pub offset: u32,
    pub feature_level: u8,
    pub quality_level: u8,
}

/// The inline shader maps a material writes after its cached data
/// (`FMaterialResourceProxyReader`).
///
/// `data` is the compiled shader-map payload. It stays a byte string for the
/// same reason a texture mip does: compiled shader bytecode is the leaf datum,
/// not an encoding of some richer value this codec could recover and re-emit.
/// What *is* modeled is everything that addresses it — the name table and the
/// per-resource locations, which is what a tool needs to find a resource.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FMaterialResourceProxyReader` (MaterialShared.cpp).
pub struct InlineShaderMaps {
    /// The resource count that leads the block. Zero or negative ends it
    /// immediately, and nothing below is written at all.
    pub resources: i32,
    /// Per shader map: its name, then the non-case-preserving and
    /// case-preserving hashes of it.
    pub names: Vec<(FStr, u16, u16)>,
    pub locs: Vec<MaterialResourceLoc>,
    pub data: Vec<u8>,
}

impl InlineShaderMaps {
    fn read(r: &mut Reader) -> Result<Self> {
        let resources = r.i32()?;
        if resources <= 0 {
            return Ok(InlineShaderMaps {
                resources,
                names: Vec::new(),
                locs: Vec::new(),
                data: Vec::new(),
            });
        }
        if resources > 1024 {
            bail!("implausible inline shader map resource count {resources}");
        }
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "shader map names", r.o - 4)?
        };
        let mut names = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            names.push((r.fstring()?, r.u16()?, r.u16()?));
        }
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "material resource locs", r.o - 4)?
        };
        let mut locs = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            locs.push(MaterialResourceLoc {
                offset: r.u32()?,
                feature_level: r.u8()?,
                quality_level: r.u8()?,
            });
        }
        let num_bytes = r.u32()? as usize;
        Ok(InlineShaderMaps {
            resources,
            names,
            locs,
            data: r.take(num_bytes)?.to_vec(),
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut self.resources.to_owned())?;
        if self.resources <= 0 {
            // Nothing follows a zero count, so anything the model still holds
            // would be dropped rather than written.
            if !self.names.is_empty() || !self.locs.is_empty() || !self.data.is_empty() {
                bail!("inline shader maps hold data under a resource count of {}", self.resources);
            }
            return Ok(());
        }
        ar.i32(&mut (self.names.len() as i32))?;
        for (s, a, b) in &self.names {
            ar.fstring(&mut s.clone())?;
            ar.u16(&mut a.to_owned())?;
            ar.u16(&mut b.to_owned())?;
        }
        ar.i32(&mut (self.locs.len() as i32))?;
        for l in &self.locs {
            ar.u32(&mut l.offset.to_owned())?;
            ar.u8(&mut l.feature_level.to_owned())?;
            ar.u8(&mut l.quality_level.to_owned())?;
        }
        ar.u32(&mut (self.data.len() as u32))?;
        let n = self.data.len();
        ar.put_bytes(&self.data, n)
    }
}

/// Read a reflected struct that a class appends to its tail, behind the
/// four-byte "was it saved" flag that precedes it.
fn read_flagged_struct(r: &mut Reader, name: &str, usmap: &Usmap) -> Result<Option<PropertyBlock>> {
    (r.u32()? != 0)
        .then(|| read_struct(r, name, usmap, super::super::limits::TOP))
        .transpose()
}

fn write_flagged_struct(
    ar: &mut impl Ar,
    block: &Option<PropertyBlock>,
    name: &str,
    usmap: &Usmap,
) -> Result<()> {
    match block {
        Some(b) => {
            ar.u32(&mut 1)?;
            let flat = flattened_schema(name, usmap)?;
            write_block(ar, b, &flat, usmap)
        }
        None => ar.u32(&mut 0),
    }
}

/// The whole tail of a material export.
///
/// `UMaterialInterface` writes its cached expression data, then the concrete
/// class adds its own: `UMaterial` always writes inline shader maps, while a
/// `UMaterialInstance` writes its own cache and only writes shader maps when it
/// has a static permutation resource — a condition that lives in the *property
/// block*, not in the tail.
// No `PartialEq`: a `PropertyBlock` is compared with `semantic_eq`, not `==`.
#[derive(Debug, Clone)]
/// Mirrors `UMaterialInterface::Serialize` (MaterialInterface.cpp:184) and `SerializeInlineShaderMaps` (Material.cpp:780).
pub struct MaterialChainTail {
    pub cached_expression_data: Option<PropertyBlock>,
    /// Present for a `UMaterialInstance`, absent for a `UMaterial`.
    pub instance_cached_data: Option<Option<PropertyBlock>>,
    pub shader_maps: Option<InlineShaderMaps>,
    /// `UMaterial::Serialize`'s `bForceNaniteUsage` (Material.cpp:2965), the
    /// word after its inline shader maps; a `UMaterialInstance` writes none.
    ///
    /// It is not a second `NumResourcesToSave`: `SerializeInlineShaderMaps`
    /// writes that count once, at the start, where [`InlineShaderMaps`] reads
    /// it. Kept as the raw word so a value other than 0 or 1 still round-trips.
    pub force_nanite_usage: Option<i32>,
}

/// Whether an instance writes inline shader maps, which only the property block
/// knows.
fn has_static_permutation(block: &PropertyBlock) -> bool {
    matches!(
        block.get("bHasStaticPermutationResource"),
        Some(PropValue::Bool(true))
    )
}

impl MaterialChainTail {
    pub fn read(
        r: &mut Reader,
        block: &PropertyBlock,
        ctx: TailContext,
        is_instance: bool,
    ) -> Result<Self> {
        let cached_expression_data =
            read_flagged_struct(r, "MaterialCachedExpressionData", ctx.usmap)?;
        if !is_instance {
            let shader_maps = Some(InlineShaderMaps::read(r)?);
            return Ok(MaterialChainTail {
                cached_expression_data,
                instance_cached_data: None,
                shader_maps,
                force_nanite_usage: Some(r.i32()?),
            });
        }
        let instance_cached_data = Some(read_flagged_struct(
            r,
            "MaterialInstanceCachedData",
            ctx.usmap,
        )?);
        let shader_maps = has_static_permutation(block)
            .then(|| InlineShaderMaps::read(r))
            .transpose()?;
        Ok(MaterialChainTail {
            cached_expression_data,
            instance_cached_data,
            shader_maps,
            force_nanite_usage: None,
        })
    }

    pub fn write(&self, ar: &mut impl Ar, block: &PropertyBlock, ctx: TailContext) -> Result<()> {
        write_flagged_struct(
            ar,
            &self.cached_expression_data,
            "MaterialCachedExpressionData",
            ctx.usmap,
        )?;
        match &self.instance_cached_data {
            Some(b) => {
                // Only a `UMaterial` writes bForceNaniteUsage.
                if self.force_nanite_usage.is_some() {
                    bail!("a UMaterialInstance writes no bForceNaniteUsage flag");
                }
                write_flagged_struct(ar, b, "MaterialInstanceCachedData", ctx.usmap)?;
                // The property block decides whether shader maps exist at all.
                match (&self.shader_maps, has_static_permutation(block)) {
                    (Some(m), true) => m.write(ar)?,
                    (None, false) => {}
                    _ => bail!("shader map presence disagrees with the property block"),
                }
            }
            None => match (&self.shader_maps, self.force_nanite_usage) {
                (Some(m), Some(n)) => {
                    m.write(ar)?;
                    ar.i32(&mut n.to_owned())?;
                }
                _ => bail!("a UMaterial always writes inline shader maps and its bForceNaniteUsage flag"),
            },
        }
        Ok(())
    }
}
