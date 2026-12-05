//! Dispatch rows that are functions rather than a `TailModel`.

use super::*;

/// The texture chain. `UTexture2D` alone writes a `bSerializeMipData` flag;
/// the other cooked texture shapes call the shared serializer directly.
/// `UTextureLightProfile` *derives* from `UTexture2D`, so it writes the flag
/// too — treating it as a sibling of `UTextureCube` desynced all 7 of them.
pub(super) fn texture_chain_tail<const DERIVES_FROM_TEXTURE_2D: bool>(
    tail: &[u8],
    names: &[String],
    input: &TailInput,
) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    roundtrip_with(
        tail,
        names,
        ctx,
        |r| TextureChainTail::read(r, ctx, DERIVES_FROM_TEXTURE_2D),
        |m, w| m.write(w),
    )
}

/// `UAnimInstance`'s CDO tail. See `UnknownSchemaTail` for what this is
/// and, more usefully, what it is not.
pub(super) fn anim_instance_tail(tail: &[u8], _names: &[String], _input: &TailInput) -> Result<Vec<u8>> {
    let modeled = UnknownSchemaTail::read(tail)?;
    let out = modeled.write();
    if out.len() != tail.len() {
        bail!("model produced {} of {} tail bytes", out.len(), tail.len());
    }
    Ok(out)
}

/// `URigVM` and `URigHierarchy` override `Serialize` and deliberately do
/// *not* call up, so their export is entirely their own format with no
/// property block ahead of it. Both have a reader and neither has a
/// writer, so the run stays whole — but it is now *checked*: the reader
/// must land exactly on the end.
pub(super) fn rigvm_span(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    super::super::tails::read_rigvm(&mut r, ctx.usmap)?;
    consumed_all(&r, tail)?;
    Ok(tail.to_vec())
}

/// `URigHierarchy`: like [`rigvm_span`], read to its end and kept whole.
pub(super) fn rig_hierarchy_span(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    super::super::tails::read_rig_hierarchy(&mut r)?;
    consumed_all(&r, tail)?;
    Ok(tail.to_vec())
}

/// A landscape component's own data sits after the scene-component
/// layers, so the chain has to be read whole.
pub(super) fn landscape_component_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let block = input.block;
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let base = SceneComponentChainTail::read(&mut r, block)?;
    let num_elements = r.i32()?;
    let n = native_count(&mut r, "grass weight offsets")?;
    let grass_weight_offsets: Vec<GrassWeightOffset> =
        read_vec(&mut r, "grass weight offsets", n)?;
    let n = native_count(&mut r, "HeightWeightData")?;
    let own = LandscapeComponentTail {
        num_elements,
        grass_weight_offsets,
        height_weight_data: r.take(n)?.to_vec(),
        cooked: r.u32()?,
    };
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    base.write(&mut w, block)?;
    w.put_i32(own.num_elements)?;
    write_vec(&mut w, &own.grass_weight_offsets)?;
    w.put_i32(own.height_weight_data.len() as i32)?;
    let n = own.height_weight_data.len();
    w.put_bytes(&own.height_weight_data, n)?;
    w.put_u32(own.cooked)?;
    Ok(w.into_bytes())
}

/// `ULandscapeHeightfieldCollisionComponent`: the scene-component chain, then
/// its optional cooked collision data as a bulk array.
pub(super) fn landscape_collision_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let block = input.block;
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let base = SceneComponentChainTail::read(&mut r, block)?;
    let own = LandscapeCollisionTail {
        cooked_collision_data: (r.u32()? != 0)
            .then(|| BulkArray::read(&mut r, "CookedCollisionData"))
            .transpose()?,
    };
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    base.write(&mut w, block)?;
    match &own.cooked_collision_data {
        Some(d) => {
            w.put_u32(1)?;
            d.write(&mut w)?;
        }
        None => w.put_u32(0)?,
    }
    Ok(w.into_bytes())
}

/// One `FPCGMetadataAttributeBase` of a `UPCGMetadata`, as
/// [`pcg_metadata_tail`] reads it.
struct PcgAttribute {
    name: FName,
    type_id: i32,
    entries: Vec<EntryToValueKey>,
    parent: i32,
    attribute_name: FName,
    attribute_id: i32,
    /// The number of entries in `Values`.
    count: usize,
    /// `Values` then the single `DefaultValue`, exactly as written: `count`
    /// elements at the type's array width (or self-sized, for the
    /// variable-length types), then one value at its own width.
    values: Vec<u8>,
}

/// `UPCGMetadata`: attributes whose value width is decided by an
/// `EPCGMetadataTypes` id, with strings and soft paths carrying their
/// own lengths. Note a soft path here goes through
/// `FSoftObjectPath::Serialize` — two `FName`s and an `FString` — not
/// the three-`FName` form the unversioned property reader uses.
pub(super) fn pcg_metadata_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    use super::super::tails::PcgMetadataType;
    let mut r = reader(tail, names, ctx);
    let n = native_count(&mut r, "PCG attributes")?;
    let mut attrs = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let name = r.fname()?;
        let type_id = r.i32()?;
        let n = native_count(&mut r, "EntryToValueKeyMap")?;
        let entries: Vec<EntryToValueKey> = read_vec(&mut r, "EntryToValueKeyMap", n)?;
        let parent = r.i32()?;
        let attribute_name = r.fname()?;
        let attribute_id = r.i32()?;
        let count = native_count(&mut r, "PCG values")?;
        // `Values` then a single `DefaultValue`, both of that type.
        let kind = PcgMetadataType::from_id(type_id);
        let at = r.o;
        match kind.and_then(PcgMetadataType::value_size) {
            Some(size) => {
                let elem = kind.and_then(PcgMetadataType::array_element_size).unwrap_or(size);
                for _ in 0..count {
                    r.take(elem)?;
                }
                r.take(size)?;
            }
            None if kind == Some(PcgMetadataType::String) => {
                for _ in 0..=count {
                    r.fstring()?;
                }
            }
            None if matches!(
                kind,
                Some(PcgMetadataType::SoftObjectPath | PcgMetadataType::SoftClassPath)
            ) =>
            {
                for _ in 0..=count {
                    r.take(16)?;
                    r.fstring()?;
                }
            }
            None => bail!("unmodeled EPCGMetadataTypes id {type_id} @ {}", r.o),
        }
        attrs.push(PcgAttribute {
            name,
            type_id,
            entries,
            parent,
            attribute_name,
            attribute_id,
            count,
            values: r.b[at..r.o].to_vec(),
        });
    }
    // `ParentKeys` closes the metadata — an `int64` per entry.
    // `FPCGMetadataEntryKey` is an `int64`.
    let n = native_count(&mut r, "ParentKeys")?;
    let parent_keys: Vec<i64> = (0..n)
        .map(|_| r.u64().map(|v| v as i64))
        .collect::<Result<_>>()?;
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.put_i32(attrs.len() as i32)?;
    for a in &attrs {
        w.put_fname(&a.name)?;
        w.put_i32(a.type_id)?;
        write_vec(&mut w, &a.entries)?;
        w.put_i32(a.parent)?;
        w.put_fname(&a.attribute_name)?;
        w.put_i32(a.attribute_id)?;
        w.put_i32(a.count as i32)?;
        w.put_bytes(&a.values, a.values.len())?;
    }
    w.put_i32(parent_keys.len() as i32)?;
    for k in &parent_keys {
        w.put_u64(*k as u64)?;
    }
    Ok(w.into_bytes())
}

/// A `UDataTable`'s rows are instances of a row struct named by a
/// *property*, and that struct usually lives in another package —
/// hence the resolver. Both directions need it.
pub(super) fn data_table_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let block = input.block;
    let ctx = input.ctx;
    let Some(resolver) = ctx.resolver else {
        bail!("a data table's row struct needs a package resolver")
    };
    let Some(PropValue::Object(row_ref)) = block.get("RowStruct") else {
        bail!("data table has no RowStruct property")
    };
    let row_struct = resolver
        .struct_name(*row_ref)
        .with_context(|| format!("cannot resolve RowStruct {row_ref}"))?;
    let mut r = Reader::with_ctx(
        tail,
        names,
        &super::super::archive::ExportContext {
            bulk_data: &[],
            resolver: Some(resolver),
        },
    );
    let n = native_count(&mut r, "DataTable rows")?;
    let mut rows = Vec::with_capacity(crate::io::limits::prealloc(n));
    for i in 0..n {
        let key = r.fname()?;
        let row = read_struct(&mut r, &row_struct, ctx.usmap, super::super::limits::TOP)
            .with_context(|| format!("row {i}"))?;
        rows.push((key, row));
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.put_i32(rows.len() as i32)?;
    // The rows were read here and are not needed afterwards, so
    // they are moved into the writer rather than cloned per row.
    let row_type = super::super::usmap::PropertyType::Struct(row_struct);
    for (mut key, row) in rows {
        w.fname(&mut key)?;
        super::super::property::write_value(
            &mut w,
            &row_type,
            &PropValue::Struct(row),
            false,
            ctx.usmap,
        )?;
    }
    Ok(w.into_bytes())
}

/// `UStringTable`: the namespace, the key/string entries, then per-key
/// meta-data.
/// One key's meta-data in a `UStringTable`: the key, then its meta-data id and
/// value pairs.
struct StringTableMetaData {
    key: FStr,
    values: Vec<(FName, FStr)>,
}

pub(super) fn string_table_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let mut namespace = r.fstring()?;
    let n = native_count(&mut r, "StringTable entries")?;
    let mut entries = Vec::with_capacity(crate::io::limits::prealloc(n));
    for _ in 0..n {
        entries.push((r.fstring()?, r.fstring()?));
    }
    let n = native_count(&mut r, "meta-data keys")?;
    let mut meta = Vec::with_capacity(crate::io::limits::prealloc(n));
    for _ in 0..n {
        let key = r.fstring()?;
        let m = native_count(&mut r, "meta-data entries")?;
        let mut values = Vec::with_capacity(m.min(64));
        for _ in 0..m {
            values.push((r.fname()?, r.fstring()?));
        }
        meta.push(StringTableMetaData { key, values });
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.fstring(&mut namespace)?;
    w.put_i32(entries.len() as i32)?;
    for (k, v) in &entries {
        w.put_fstring(k)?;
        w.put_fstring(v)?;
    }
    w.put_i32(meta.len() as i32)?;
    for m in &meta {
        w.put_fstring(&m.key)?;
        w.put_i32(m.values.len() as i32)?;
        for (id, v) in &m.values {
            w.put_fname(id)?;
            w.put_fstring(v)?;
        }
    }
    Ok(w.into_bytes())
}

/// A `UUserDefinedStruct` writes its default values against the very
/// field chain `UStruct` just read, so the two cannot be separated.
/// A class-default object writes none at all, which shows up as the
/// tail simply ending.
pub(super) fn user_defined_struct_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let base = StructTail::read(&mut r)?;
    let script_struct_flag = r.u32()?;
    // The field chain is kept as read, and the borrowed schema the
    // block reader and writer take is rebuilt from it each way,
    // rather than cloning every property into an owned copy.
    fn schema_of(
        fields: &[super::super::usmap::UsmapProperty],
    ) -> Vec<(&super::super::usmap::UsmapProperty, u8, &'static str)> {
        fields
            .iter()
            .flat_map(|f| {
                (0..f.array_dim.max(1)).map(move |i| (f, i, "UserDefinedStruct"))
            })
            .collect()
    }
    let fields = r.struct_fields.take();
    let defaults = if r.o == tail.len() {
        None
    } else {
        let Some(fields) = fields else {
            bail!("no field chain for a user-defined struct's defaults")
        };
        let block = super::super::block::read_struct_with_schema(
            &mut r,
            "UserDefinedStruct default",
            &schema_of(&fields),
            ctx.usmap,
            super::super::limits::TOP,
        )?;
        Some((block, fields))
    };
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    base.write(&mut w)?;
    w.put_u32(script_struct_flag)?;
    if let Some((blk, fields)) = &defaults {
        write_block(&mut w, blk, &schema_of(fields), ctx.usmap)?;
    }
    Ok(w.into_bytes())
}

/// `ARecastNavMesh` writes a version then a self-sized blob whose
/// interior is Recast's own tile format.
pub(super) fn recast_nav_mesh_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let actor = ActorTail::read(&mut r)?;
    let version = r.u32()?;
    // The size is measured from its *own* offset, so it includes the
    // four bytes it occupies — the payload is `size - 4`.
    let size = r.u32()? as usize;
    let data = r
        .take(size.checked_sub(4).context("Recast blob size under 4")?)?
        .to_vec();
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    actor.write(&mut w)?;
    w.put_u32(version)?;
    w.put_u32((data.len() + 4) as u32)?;
    let n = data.len();
    w.put_bytes(&data, n)?;
    Ok(w.into_bytes())
}

/// `UPCGLandscapeCache`: its cache entries, each ending in an inline bulk
/// payload.
/// One entry of a `UPCGLandscapeCache`, as [`pcg_landscape_cache_tail`]
/// reads it.
struct PcgLandscapeCacheEntry {
    /// The landscape's `FGuid` and the component's `FIntPoint` coordinate.
    key: (Guid, [i32; 2]),
    /// An `FVector`.
    half_size: Vector3d,
    stride: i32,
    layer_names: Vec<FName>,
    bulk: InlineBulkPayload,
}

pub(super) fn pcg_landscape_cache_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let n = native_count(&mut r, "PCG cache entries")?;
    let mut entries = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let key = (read_one::<Guid>(&mut r)?, [r.i32()?, r.i32()?]);
        let half_size = read_one::<Vector3d>(&mut r)?;
        let stride = r.i32()?;
        let n = native_count(&mut r, "LayerDataNames")?;
        let layer_names: Vec<FName> =
            (0..n).map(|_| r.fname()).collect::<Result<_>>()?;
        let bulk = InlineBulkPayload::read(&mut r, ctx, "landscape cache entry")?;
        entries.push(PcgLandscapeCacheEntry {
            key,
            half_size,
            stride,
            layer_names,
            bulk,
        });
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.put_i32(entries.len() as i32)?;
    for e in &entries {
        e.key.0.clone().serialize(&mut w)?;
        w.put_i32(e.key.1[0])?;
        w.put_i32(e.key.1[1])?;
        e.half_size.clone().serialize(&mut w)?;
        w.put_i32(e.stride)?;
        w.put_i32(e.layer_names.len() as i32)?;
        for n in &e.layer_names {
            w.put_fname(n)?;
        }
        e.bulk.write(&mut w)?;
    }
    Ok(w.into_bytes())
}

/// One `FFoliageInfo` of an `AInstancedFoliageActor`.
struct FoliageInfo {
    foliage_type: i32,
    /// `EFoliageImplType`: 0 writes nothing more, 1 a component reference.
    impl_type: u8,
    component: Option<i32>,
}

/// `AInstancedFoliageActor`: the actor tail, then one foliage info per type.
pub(super) fn instanced_foliage_actor_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let actor = ActorTail::read(&mut r)?;
    let n = native_count(&mut r, "FoliageInfos")?;
    let mut infos = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let foliage_type = r.i32()?;
        let impl_type = r.u8()?;
        let component = match impl_type {
            0 => None,
            1 => Some(r.i32()?),
            other => bail!("unmodeled EFoliageImplType {other}"),
        };
        infos.push(FoliageInfo {
            foliage_type,
            impl_type,
            component,
        });
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    actor.write(&mut w)?;
    w.put_i32(infos.len() as i32)?;
    for info in &infos {
        w.put_i32(info.foliage_type)?;
        w.put_u8(info.impl_type)?;
        if let Some(c) = info.component {
            w.put_i32(c)?;
        }
    }
    Ok(w.into_bytes())
}

/// `UComputeGraph`: per kernel, per resource, a cooked flag and the optional
/// shader map it gates.
pub(super) fn compute_graph_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let n = native_count(&mut r, "compute kernels")?;
    let mut kernels = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let m = native_count(&mut r, "kernel resources")?;
        let mut res = Vec::with_capacity(m.min(64));
        for _ in 0..m {
            let cooked = r.u32()? != 0;
            let map = cooked
                .then(|| -> Result<Option<Box<ShaderMap>>> {
                    (r.u32()? != 0)
                        .then(|| ShaderMap::read(&mut r, false).map(Box::new))
                        .transpose()
                })
                .transpose()?;
            res.push((cooked, map));
        }
        kernels.push(res);
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.put_i32(kernels.len() as i32)?;
    for res in &kernels {
        w.put_i32(res.len() as i32)?;
        for (cooked, map) in res {
            w.put_u32(u32::from(*cooked))?;
            // The cooked flag decides whether a map slot follows,
            // so a model that disagrees with it is refused.
            match (*cooked, map) {
                (true, Some(Some(m))) => {
                    w.put_u32(1)?;
                    m.write(&mut w)?;
                }
                (true, Some(None)) => w.put_u32(0)?,
                (false, None) => {}
                _ => bail!("a compute kernel resource's shader map disagrees with its cooked flag"),
            }
        }
    }
    Ok(w.into_bytes())
}

/// `UDynamicMesh`'s interior is its own recursive attribute-set
/// format with no writer here, so the whole run stays a span.
pub(super) fn dynamic_mesh_span(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    super::super::tails::read_dynamic_mesh(&mut r)?;
    consumed_all(&r, tail)?;
    Ok(tail.to_vec())
}

/// `UScriptStruct`: the `UStruct` tail, then its struct flag word.
pub(super) fn script_struct_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let base = StructTail::read(&mut r)?;
    let flag = r.u32()?;
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    base.write(&mut w)?;
    w.put_u32(flag)?;
    Ok(w.into_bytes())
}

/// `UControlRigBlueprintGeneratedClass` appends a whole `URigVM`.
/// That has its own reader and no writer, so it stays a span; the
/// `PublicFunctions` count after it is a value.
pub(super) fn control_rig_class_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let base = StructTail::read(&mut r)?;
    let cls = ClassTail::read(&mut r)?;
    let bp = BlueprintGeneratedClassTail::read(&mut r)?;
    let at = r.o;
    super::super::tails::read_rigvm(&mut r, ctx.usmap)?;
    let rigvm = r.b[at..r.o].to_vec();
    let public_functions = r.i32()?;
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    base.write(&mut w)?;
    cls.write(&mut w)?;
    bp.write(&mut w)?;
    let n = rigvm.len();
    w.put_bytes(&rigvm, n)?;
    w.put_i32(public_functions)?;
    Ok(w.into_bytes())
}

/// `URigVMMemoryStorageGeneratorClass` adds its property-path
/// descriptions and the memory type.
pub(super) fn rigvm_memory_storage_class_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let base = StructTail::read(&mut r)?;
    let cls = ClassTail::read(&mut r)?;
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(
            n,
            MAX_NATIVE_COUNT,
            "PropertyPathDescriptions",
            r.o - 4,
        )?
    };
    let mut paths = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        paths.push((r.i32()?, r.fstring()?, r.fstring()?));
    }
    let memory_type = r.u8()?;
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    base.write(&mut w)?;
    cls.write(&mut w)?;
    w.put_i32(paths.len() as i32)?;
    for (idx, head, seg) in &paths {
        w.put_i32(*idx)?;
        w.put_fstring(head)?;
        w.put_fstring(seg)?;
    }
    w.put_u8(memory_type)?;
    Ok(w.into_bytes())
}

/// `UNiagaraScript`: its shader maps.
pub(super) fn niagara_script_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    // An empty tail is a script with no shader maps at all, not a
    // resource count of zero.
    if tail.is_empty() {
        return Ok(Vec::new());
    }
    roundtrip_with(tail, names, input.ctx, NiagaraScriptTail::read, |m, w| m.write(w))
}

/// `UNiagaraSystem`: its emitters' compiled data, each a reflected block.
pub(super) fn niagara_system_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(
            n,
            MAX_NATIVE_COUNT,
            "NiagaraEmitterCompiledData",
            r.o - 4,
        )?
    };
    let mut compiled = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        compiled.push(read_struct(
            &mut r,
            "NiagaraEmitterCompiledData",
            ctx.usmap,
            super::super::limits::TOP,
        )?);
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.put_i32(compiled.len() as i32)?;
    let flat = flattened_schema("NiagaraEmitterCompiledData", ctx.usmap)?;
    for b in &compiled {
        write_block(&mut w, b, &flat, ctx.usmap)?;
    }
    Ok(w.into_bytes())
}

/// `UVectorFieldStatic`: its source data as an inline bulk payload.
pub(super) fn vector_field_static_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    roundtrip_with(
        tail,
        names,
        ctx,
        |r| InlineBulkPayload::read(r, ctx, "VectorFieldStatic SourceData"),
        |m, w| m.write(w),
    )
}

/// `UWorldPartitionRuntimeCellData` writes its debug name.
pub(super) fn world_partition_cell_data_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let mut name = r.fstring()?;
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.fstring(&mut name)?;
    Ok(w.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(out: &mut Vec<u8>, index: i32) {
        out.extend_from_slice(&index.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
    }

    fn fstring(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&((s.len() + 1) as i32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
        out.push(0);
    }

    /// One attribute header up to and including the value count.
    fn attribute(out: &mut Vec<u8>, type_id: i32, count: i32) {
        name(out, 1);
        out.extend_from_slice(&type_id.to_le_bytes());
        out.extend_from_slice(&1i32.to_le_bytes()); // one EntryToValueKey
        out.extend_from_slice(&5i64.to_le_bytes());
        out.extend_from_slice(&6i32.to_le_bytes());
        out.extend_from_slice(&(-1i32).to_le_bytes()); // parent
        name(out, 1);
        out.extend_from_slice(&3i32.to_le_bytes()); // attribute id
        out.extend_from_slice(&count.to_le_bytes());
    }

    /// A boolean attribute's `Values` are a byte each and its default four
    /// bytes; a string attribute's are self-sized. Both come back byte for
    /// byte.
    #[test]
    fn pcg_metadata_values_round_trip_at_their_type_widths() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let ctx = TailContext { bulk_data: &[], origin: 0, usmap, resolver: None, object_flags: 0 };
        let block = PropertyBlock::default();
        let names: Vec<String> = vec!["None".into(), "Attr".into()];
        let mut bytes = 2i32.to_le_bytes().to_vec();
        attribute(&mut bytes, 10, 2);
        bytes.extend_from_slice(&[1, 0]);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        attribute(&mut bytes, 9, 1);
        fstring(&mut bytes, "value");
        fstring(&mut bytes, "default");
        bytes.extend_from_slice(&1i32.to_le_bytes()); // one parent key
        bytes.extend_from_slice(&7i64.to_le_bytes());
        let input = TailInput { class: "PCGMetadata", block: &block, ctx };
        assert_eq!(pcg_metadata_tail(&bytes, &names, &input).unwrap(), bytes);
    }
}
