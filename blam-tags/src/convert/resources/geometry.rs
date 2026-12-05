//! Settling a converted tag's compiled geometry: forgiving hydrated resources, clearing what a 360 build compiled, and byte-swapping geometry user data.

use super::*;

/// Stop counting a render-geometry resource as lost when the tag already has the
/// geometry inline.
///
/// An Xbox 360 build keeps its per-mesh vertex and index buffers in the pageable
/// cache; `MonolithicCache::read_tag` hydrates them into the author-format
/// `per mesh temporary[i]/{raw vertices, raw indices}` blocks on the way out,
/// which is where an MCC PC tag keeps them natively. Those blocks are ordinary
/// fields, so the walk has already carried them to the target. What
/// `transfer_resource` could not copy is the GPU resource that wrapped them, and
/// by this point that is a note about where the 360 stored its copy rather than
/// the data itself.
///
/// Only forgives what the target can show for itself
/// ([`crate::render_geometry::author_geometry_populated`] is all-or-nothing per
/// group), and only the api-resource field — a bitmap's texture resource or an
/// animation graph's payload sitting in the same list is still a real loss.
pub(in crate::convert) fn forgive_hydrated_geometry(target: &TagFile, context: &mut ConversionContext<'_>) {
    if context.resources_left_behind.is_empty() {
        return;
    }
    let Some(verified) = verified_geometry_resources(target) else {
        return;
    };
    forgive_resources(
        context,
        |path| verified.iter().any(|resource| *resource == clean_path_key(path)),
        |_| {
            "The GPU geometry resource was dropped; the mesh data came across in the \
             author-format raw vertex and index blocks instead"
                .to_owned()
        },
    );
}

/// The api-resource paths, as clean keys, of the geometry structs whose
/// author-format mesh data
/// [`crate::render_geometry::author_geometry_populated`] verified, or `None`
/// when it did not vouch for the tag.
///
/// Only those resources were replaced by the inline blocks. A tag can carry
/// other geometry structs the hydrate pass never rebuilds (a Reach BSP's
/// decorator instance buffer and preplaced decal geometry beside its render
/// geometry), and forgiving their resources because a *different* struct
/// hydrated is a silent loss with a message saying the opposite.
pub(super) fn verified_geometry_resources(target: &TagFile) -> Option<Vec<String>> {
    if crate::render_geometry::author_geometry_populated(target) != Some(true) {
        return None;
    }
    let root = target.root();
    let resource = clean_field_key(crate::render_geometry::API_RESOURCE_FIELD);
    Some(
        crate::render_geometry::hydrate::geometry_struct_paths(target.header.group_tag)
            .iter()
            .filter(|path| root.field_path(path).and_then(|f| f.as_struct()).is_some())
            .map(|path| format!("{}/{resource}", clean_path_key(path)))
            .collect(),
    )
}

/// Put a hydrated tag's compiled-geometry bookkeeping back to the shape an
/// uncompiled kit tag carries.
///
/// [`forgive_hydrated_geometry`] drops the GPU resource once the mesh data has
/// landed in the author-format blocks, which is right -- the buffers inside it
/// are Xenos-shaped and mean nothing to this engine. What it leaves behind is a
/// tag that still describes those buffers: every mesh points at a buffer slot,
/// the geometry claims it has been `processed`, and the meshes name vertex
/// formats only the 360 build compiles. The engine believes all of it, looks
/// for buffers that are not there, and draws the result.
///
/// The three things a kit's own tags say instead, measured across untouched
/// Reach BSPs and render models rather than assumed:
///
/// - `runtime flags` never has `processed` set. That is the bit that claims the
///   compiled buffers exist.
/// - `index buffer index` is always `-1`, and every slot of
///   `vertex buffer indices` is always `0`. Not the same sentinel, which is why
///   these are set separately rather than cleared to one value.
/// - `vertex type` is only ever `world`, `rigid` or `skinned`. The 360's
///   `rigid compressed` and `skinned compressed` describe the same vertex in a
///   packed buffer, and the packing is a property of the buffer this tag no
///   longer has.
///
/// Left alone deliberately: `analytical light index`, which holds the same
/// uninitialised value in tags the kit ships itself, and the budget flags, which
/// describe the geometry rather than the resource.
pub(in crate::convert) fn settle_uncompiled_geometry(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    if crate::render_geometry::author_geometry_populated(target) != Some(true) {
        return;
    }
    let mut settled = 0usize;
    settle_geometry_in(&mut target.root_mut(), &mut settled);
    if settled > 0 {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: String::new(),
            message: format!(
                "{settled} mesh(es) were re-described as uncompiled, because the compiled \
                 geometry buffers they named did not come across"
            ),
        });
    }
}

/// Walk for `render_geometry` structs. Identified by shape rather than by a
/// path table: the same struct appears under half a dozen field names across
/// the groups that carry geometry, and a tag that grows another one should not
/// need a list edited.
pub(super) fn settle_geometry_in(value: &mut TagStructMut<'_>, settled: &mut usize) {
    for_each_struct_mut(value, false, &mut |value| {
        let is_geometry = {
            let view = value.as_ref();
            view.field("meshes").and_then(|f| f.as_block()).is_some()
                && view.field("runtime flags").is_some()
        };
        if is_geometry {
            clear_processed_flag(value);
            if let Some(mut field) = value.field_mut("meshes")
                && let Some(mut meshes) = field.as_block_mut()
            {
                for index in 0..meshes.len() {
                    if let Some(mut mesh) = meshes.element_mut(index) {
                        settle_mesh(&mut mesh);
                        *settled += 1;
                    }
                }
            }
        }
        clear_compiled_buffer_blocks(value);
    });
}

/// Blocks whose whole substance is a pointer into the compiled geometry
/// buffers, and which therefore cannot survive an import that carries none.
///
/// Both were found the same way and neither sits where the first was looked
/// for: `per_instance_lightmap_texcoords_vertex_buffer` hangs off a geometry
/// struct, `bsp per-vertex run-time data` off the lightmap's own block, so a
/// walk that only visits geometry sees one of them. Hence a table consulted at
/// every node rather than a line inside the geometry case.
///
/// A shipped `scenario_lightmap_bsp_data` has both of these empty -- measured
/// on 20_sword_slayer, which carries 4,456 mesh buffer indices all zero and not
/// one entry in either block. A 360 build fills them, and the engine then reads
/// past the end of the buffers it built and asserts inside `tag_groups.cpp`:
/// *#3885 is not a valid vertex_buffers_block index in [#0, #815)*, naming no
/// tag, which is a long way from anything a reader could act on.
pub(super) const COMPILED_BUFFER_BLOCKS: [&str; 2] = [
    "per_instance_lightmap_texcoords_vertex_buffer",
    "bsp per-vertex run-time data",
];

/// Empty every block that only names compiled buffers.
pub(super) fn clear_compiled_buffer_blocks(value: &mut TagStructMut<'_>) {
    for name in COMPILED_BUFFER_BLOCKS {
        let Some(mut field) = value.field_mut(name) else {
            continue;
        };
        if let Some(mut block) = field.as_block_mut() {
            block.clear();
        }
    }
}

/// Clear the `processed` bit and leave the rest of `runtime flags` alone.
///
/// By name: the bit's position is the schema's business. The name is matched
/// as [`TagStructMut::set_flags`] matches it, so Reach's `processed*!` answers
/// whether or not its markup survived into the layout.
pub(super) fn clear_processed_flag(geometry: &mut TagStructMut<'_>) {
    geometry.set_flags("runtime flags", &["processed"], false);
}

/// Un-describe one mesh's compiled buffers.
pub(super) fn settle_mesh(mesh: &mut TagStructMut<'_>) {
    set_int_field(mesh, "index buffer index", -1);
    // The tessellated sibling of the same index, and the same -1 when there is
    // no buffer to name.
    set_int_field(mesh, "index buffer tessellation", -1);
    if let Some(mut field) = mesh.field_mut("vertex buffer indices")
        && let Some(mut slots) = field.as_array_mut()
    {
        for index in 0..slots.len() {
            if let Some(mut slot) = slots.element_mut(index) {
                set_int_field(&mut slot, "vertex buffer index", 0);
            }
        }
    }
    // Named rather than numbered: the pair differs by how a buffer packs the
    // vertex, and the buffer is gone, so what is left is the plain format.
    // Compared and written by clean option name, at whatever enum width the
    // profile declares.
    let plain = {
        let view = mesh.as_ref();
        let Some(field) = view.field("vertex type") else {
            return;
        };
        if field.enum_is("rigid compressed") {
            "rigid"
        } else if field.enum_is("skinned compressed") {
            "skinned"
        } else {
            return;
        }
    };
    set_named_enum_option(mesh, "vertex type", plain);
}

/// Put a geometry `user data` blob into the destination's byte order.
///
/// `render geometry/user data` pairs a header naming the payload's type, count
/// and size with an opaque `data` blob, so the field walk carries the blob
/// verbatim and every word inside it stays big-endian. The one type Reach
/// declares is `PRT Info`, whose 20 bytes are five longs; read the wrong way
/// round the first of them is 50331648 rather than 3.
///
/// Gated on the type name rather than on the blob looking word-shaped, so a
/// payload type added later is left alone instead of quietly mangled.
pub(in crate::convert) fn swap_geometry_user_data(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    let mut counts = UserDataSwaps::default();
    swap_user_data_in(&mut target.root_mut(), &mut counts);
    if counts.swapped > 0 {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: String::new(),
            message: format!("{} geometry user-data blob(s) were byte-swapped for the target", counts.swapped),
        });
    }
    if counts.left_big_endian > 0 {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: String::new(),
            message: format!(
                "{} PRT blob(s) (PRT Info user data or mesh PCA data) are not whole 32-bit words, so they were left in the source's byte order",
                counts.left_big_endian
            ),
        });
    }
}

/// What [`swap_user_data_in`] did: blobs turned round, and `PRT Info` blobs
/// it could not turn round because they are not whole words (or would not
/// take the swapped bytes back), which stay big-endian and are reported.
#[derive(Default)]
pub(super) struct UserDataSwaps {
    pub(super) swapped: usize,
    pub(super) left_big_endian: usize,
}

pub(super) fn swap_user_data_in(value: &mut TagStructMut<'_>, counts: &mut UserDataSwaps) {
    for_each_struct_mut(value, false, &mut |value| {
        let is_word_payload = {
            let view = value.as_ref();
            view.field_path("user data header")
                .and_then(|f| f.as_struct())
                .and_then(|header| header.field("data type"))
                .is_some_and(|kind| kind.enum_is("PRT Info"))
        };
        if is_word_payload
            && let Some(mut field) = value.field_mut("user data")
        {
            swap_word_blob(&mut field, counts);
        }
        // A mesh's PRT coefficients (`per_mesh_prt_data[i]/mesh pca data`,
        // `per instance prt data[j]/mesh pca data`) are nothing but 32-bit
        // floats, three, twelve or 27 per vertex (see `crate::prt`), and the
        // walk carries the opaque blob verbatim. Found by its data definition,
        // so every struct that holds one is covered, whatever its shape.
        // An empty one (a mesh with no PRT) has nothing to turn round and is
        // not counted.
        let pca_fields: Vec<usize> = value
            .as_ref()
            .fields()
            .enumerate()
            .filter(|(_, field)| {
                field.data_definition_name() == Some(MESH_PCA_DATA_DEFINITION)
                    && field.as_data().is_some_and(|bytes| !bytes.is_empty())
            })
            .map(|(ordinal, _)| ordinal)
            .collect();
        for ordinal in pca_fields {
            if let Some(mut field) = value.field_at_mut(ordinal) {
                swap_word_blob(&mut field, counts);
            }
        }
    });
}

/// The data definition of a mesh's PRT coefficient blob.
pub(super) const MESH_PCA_DATA_DEFINITION: &str = "mesh_pca_data_definition";

/// Reverse every 32-bit word of a `data` field in place, counting it as
/// swapped, or as left big-endian when it is not whole words or the field will
/// not take the bytes back.
pub(super) fn swap_word_blob(field: &mut TagFieldMut<'_>, counts: &mut UserDataSwaps) {
    let Some(mut bytes) = field.as_ref().as_data().map(<[u8]>::to_vec) else {
        return;
    };
    if bytes.len() % 4 != 0 {
        counts.left_big_endian += 1;
        return;
    }
    for word in bytes.as_chunks_mut::<4>().0.iter_mut() {
        word.reverse();
    }
    if field.set(TagFieldData::Data(bytes)).is_ok() {
        counts.swapped += 1;
    } else {
        counts.left_big_endian += 1;
    }
}
