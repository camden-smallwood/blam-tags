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
    let n = bounded_count(r.i32()?, "grass weight offsets", r.o - 4)?;
    let grass_weight_offsets: Vec<GrassWeightOffset> =
        read_vec(&mut r, "grass weight offsets", n)?;
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "HeightWeightData", r.o - 4)?
    };
    let own = LandscapeComponentTail {
        num_elements,
        grass_weight_offsets,
        height_weight_data: r.take(n)?.to_vec(),
        cooked: r.u32()?,
    };
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    base.write(&mut w, block)?;
    w.i32(&mut own.num_elements.to_owned())?;
    write_vec(&mut w, &own.grass_weight_offsets)?;
    w.i32(&mut (own.height_weight_data.len() as i32))?;
    let n = own.height_weight_data.len();
    w.put_bytes(&own.height_weight_data, n)?;
    w.u32(&mut own.cooked.to_owned())?;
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
            w.u32(&mut 1)?;
            d.write(&mut w)?;
        }
        None => w.u32(&mut 0)?,
    }
    Ok(w.into_bytes())
}

/// `UPCGMetadata`: attributes whose value width is decided by an
/// `EPCGMetadataTypes` id, with strings and soft paths carrying their
/// own lengths. Note a soft path here goes through
/// `FSoftObjectPath::Serialize` — two `FName`s and an `FString` — not
/// the three-`FName` form the unversioned property reader uses.
pub(super) fn pcg_metadata_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    use super::super::tails::{pcg_array_element_size, pcg_value_size};
    let mut r = reader(tail, names, ctx);
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "PCG attributes", r.o - 4)?
    };
    let mut attrs = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let name = r.fname()?;
        let type_id = r.i32()?;
        let n = bounded_count(r.i32()?, "EntryToValueKeyMap", r.o - 4)?;
        let entries: Vec<EntryToValueKey> = read_vec(&mut r, "EntryToValueKeyMap", n)?;
        let parent = r.i32()?;
        let name2 = r.fname()?;
        let attribute_id = r.i32()?;
        let count = {
            let c = r.i32()?;
            super::super::limits::bounded(c, MAX_NATIVE_COUNT, "PCG values", r.o - 4)?
        };
        // `Values` then a single `DefaultValue`, both of that type.
        let values: Vec<Vec<u8>> = match pcg_value_size(type_id) {
            Some(size) => {
                let elem = pcg_array_element_size(type_id).unwrap_or(size);
                let mut v = Vec::with_capacity(crate::io::limits::prealloc(count) + 1);
                for _ in 0..count {
                    v.push(r.take(elem)?.to_vec());
                }
                v.push(r.take(size)?.to_vec());
                v
            }
            None if type_id == 9 => {
                let mut v = Vec::with_capacity(crate::io::limits::prealloc(count) + 1);
                for _ in 0..=count {
                    let at = r.o;
                    r.fstring()?;
                    v.push(r.b[at..r.o].to_vec());
                }
                v
            }
            None if type_id == 13 || type_id == 14 => {
                let mut v = Vec::with_capacity(crate::io::limits::prealloc(count) + 1);
                for _ in 0..=count {
                    let at = r.o;
                    r.take(16)?;
                    r.fstring()?;
                    v.push(r.b[at..r.o].to_vec());
                }
                v
            }
            None => bail!("unmodeled EPCGMetadataTypes id {type_id} @ {}", r.o),
        };
        attrs.push((
            name,
            type_id,
            entries,
            parent,
            name2,
            attribute_id,
            count,
            values,
        ));
    }
    // `ParentKeys` closes the metadata — an `int64` per entry.
    // `FPCGMetadataEntryKey` is an `int64`.
    let n = bounded_count(r.i32()?, "ParentKeys", r.o - 4)?;
    let parent_keys: Vec<i64> = (0..n)
        .map(|_| r.u64().map(|v| v as i64))
        .collect::<Result<_>>()?;
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.i32(&mut (attrs.len() as i32))?;
    for (name, type_id, entries, parent, name2, attribute_id, count, values) in &attrs {
        w.fname(&mut name.clone())?;
        w.i32(&mut type_id.to_owned())?;
        write_vec(&mut w, entries)?;
        w.i32(&mut parent.to_owned())?;
        w.fname(&mut name2.clone())?;
        w.i32(&mut attribute_id.to_owned())?;
        w.i32(&mut (*count as i32))?;
        for v in values {
            let n = v.len();
            w.put_bytes(v, n)?;
        }
    }
    w.i32(&mut (parent_keys.len() as i32))?;
    for k in &parent_keys {
        w.u64(&mut (*k as u64))?;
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
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "DataTable rows", r.o - 4)?
    };
    let mut rows = Vec::with_capacity(crate::io::limits::prealloc(n));
    for i in 0..n {
        let key = r.fname()?;
        let row = read_struct(&mut r, &row_struct, ctx.usmap, super::super::limits::TOP)
            .with_context(|| format!("row {i}"))?;
        rows.push((key, row));
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.i32(&mut (rows.len() as i32))?;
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
pub(super) fn string_table_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let mut namespace = r.fstring()?;
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "StringTable entries", r.o - 4)?
    };
    let mut entries = Vec::with_capacity(crate::io::limits::prealloc(n));
    for _ in 0..n {
        entries.push((r.fstring()?, r.fstring()?));
    }
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "meta-data keys", r.o - 4)?
    };
    let mut meta = Vec::with_capacity(crate::io::limits::prealloc(n));
    for _ in 0..n {
        let key = r.fstring()?;
        let m = {
            let m = r.i32()?;
            super::super::limits::bounded(m, MAX_NATIVE_COUNT, "meta-data entries", r.o - 4)?
        };
        let mut vals = Vec::with_capacity(m.min(64));
        for _ in 0..m {
            vals.push((r.fname()?, r.fstring()?));
        }
        meta.push((key, vals));
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.fstring(&mut namespace)?;
    w.i32(&mut (entries.len() as i32))?;
    for (k, v) in &entries {
        w.fstring(&mut k.clone())?;
        w.fstring(&mut v.clone())?;
    }
    w.i32(&mut (meta.len() as i32))?;
    for (k, vals) in &meta {
        w.fstring(&mut k.clone())?;
        w.i32(&mut (vals.len() as i32))?;
        for (id, v) in vals {
            w.fname(&mut id.clone())?;
            w.fstring(&mut v.clone())?;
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
    w.u32(&mut script_struct_flag.to_owned())?;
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
    w.u32(&mut version.to_owned())?;
    w.u32(&mut ((data.len() + 4) as u32))?;
    let n = data.len();
    w.put_bytes(&data, n)?;
    Ok(w.into_bytes())
}

/// `UPCGLandscapeCache`: its cache entries, each ending in an inline bulk
/// payload.
pub(super) fn pcg_landscape_cache_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "PCG cache entries", r.o - 4)?
    };
    let mut entries = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let key: Vec<u8> = r.take(24)?.to_vec(); // FGuid + FIntPoint
        let half_size: Vec<u8> = r.take(24)?.to_vec(); // FVector
        let stride = r.i32()?;
        let n = bounded_count(r.i32()?, "LayerDataNames", r.o - 4)?;
        let layer_names: Vec<FName> =
            (0..n).map(|_| r.fname()).collect::<Result<_>>()?;
        let bulk = InlineBulkPayload::read(&mut r, ctx, "landscape cache entry")?;
        entries.push((key, half_size, stride, layer_names, bulk));
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    w.i32(&mut (entries.len() as i32))?;
    for (key, half, stride, layers, bulk) in &entries {
        w.put_bytes(key, 24)?;
        w.put_bytes(half, 24)?;
        w.i32(&mut stride.to_owned())?;
        w.i32(&mut (layers.len() as i32))?;
        for n in layers {
            w.fname(&mut n.clone())?;
        }
        bulk.write(&mut w)?;
    }
    Ok(w.into_bytes())
}

/// `AInstancedFoliageActor`: the actor tail, then one foliage info per type.
pub(super) fn instanced_foliage_actor_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let actor = ActorTail::read(&mut r)?;
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "FoliageInfos", r.o - 4)?
    };
    let mut infos = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let ty = r.i32()?;
        let impl_type = r.u8()?;
        let component = match impl_type {
            0 => None,
            1 => Some(r.i32()?),
            other => bail!("unmodeled EFoliageImplType {other}"),
        };
        infos.push((ty, impl_type, component));
    }
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    actor.write(&mut w)?;
    w.i32(&mut (infos.len() as i32))?;
    for (ty, impl_type, component) in &infos {
        w.i32(&mut ty.to_owned())?;
        w.u8(&mut impl_type.to_owned())?;
        if let Some(c) = component {
            w.i32(&mut c.to_owned())?;
        }
    }
    Ok(w.into_bytes())
}

/// `UComputeGraph`: per kernel, per resource, a cooked flag and the optional
/// shader map it gates.
pub(super) fn compute_graph_tail(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    let ctx = input.ctx;
    let mut r = reader(tail, names, ctx);
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, "compute kernels", r.o - 4)?
    };
    let mut kernels = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let m = {
            let m = r.i32()?;
            super::super::limits::bounded(m, MAX_NATIVE_COUNT, "kernel resources", r.o - 4)?
        };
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
    w.i32(&mut (kernels.len() as i32))?;
    for res in &kernels {
        w.i32(&mut (res.len() as i32))?;
        for (cooked, map) in res {
            w.u32(&mut u32::from(*cooked))?;
            // The cooked flag decides whether a map slot follows,
            // so a model that disagrees with it is refused.
            match (*cooked, map) {
                (true, Some(Some(m))) => {
                    w.u32(&mut 1)?;
                    m.write(&mut w)?;
                }
                (true, Some(None)) => w.u32(&mut 0)?,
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
    w.u32(&mut flag.to_owned())?;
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
    w.i32(&mut public_functions.to_owned())?;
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
    w.i32(&mut (paths.len() as i32))?;
    for (idx, head, seg) in &paths {
        w.i32(&mut idx.to_owned())?;
        w.fstring(&mut head.clone())?;
        w.fstring(&mut seg.clone())?;
    }
    w.u8(&mut memory_type.to_owned())?;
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
    w.i32(&mut (compiled.len() as i32))?;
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
