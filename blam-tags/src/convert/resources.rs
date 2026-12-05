//! Carrying a pageable `tag_resource` across a profile pair.
//! It owns deciding whether a resource can cross and reporting when it cannot;
//! field matching and the conversion walk belong to the parent module.

use super::*;
use crate::monolithic::{ControlReadTally, FixupAddress, FixupTier};

/// Move `source`'s pageable resource onto `target`, returning whether anything
/// was carried.
///
/// A null resource is nothing to carry and is not a loss. A non-null one either
/// crosses whole or is recorded in [`ConversionContext::resources_left_behind`],
/// which is what makes the tag refuse to be written rather than land looking
/// converted and playing nothing.
///
/// The decision is the engine's: `copy_resource_from` proves the two resource
/// definitions describe the same shape before it moves a byte. Past the header
/// struct a resource payload is an opaque codec stream — for an animation graph
/// it is the compressed animation data itself — so there is no partial or
/// best-effort translation to attempt. It fits or it does not.
pub(super) fn transfer_resource(
    source: TagField<'_>,
    target: &mut TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    let Some(resource) = source.as_resource() else {
        return false;
    };
    if matches!(resource.kind(), TagResourceKind::Null) {
        // Nothing to carry. Clear the destination so a template's own resource
        // cannot survive underneath a source that had none.
        let _ = target.clear_resource();
        return false;
    }

    match target.copy_resource_from(&resource) {
        Ok(()) => {
            context.report.transferred_resources += 1;
            true
        }
        Err(error) => {
            context.resources_left_behind.push(path.to_owned());
            record_unsupported(
                context,
                path.to_owned(),
                format!("The pageable resource could not be carried across: {error}"),
            );
            false
        }
    }
}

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
pub(super) fn forgive_hydrated_geometry(target: &TagFile, context: &mut ConversionContext<'_>) {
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
fn verified_geometry_resources(target: &TagFile) -> Option<Vec<String>> {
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

/// A walk path with every segment reduced to its clean key (element
/// subscripts and ordinals dropped), so a recorded path and a hand-written
/// one compare equal.
fn clean_path_key(path: &str) -> String {
    path.split('/').map(clean_field_key).collect::<Vec<_>>().join("/")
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
pub(super) fn settle_uncompiled_geometry(
    big_endian_source: bool,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if !big_endian_source
        || crate::render_geometry::author_geometry_populated(target) != Some(true)
    {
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
fn settle_geometry_in(value: &mut TagStructMut<'_>, settled: &mut usize) {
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
const COMPILED_BUFFER_BLOCKS: [&str; 2] = [
    "per_instance_lightmap_texcoords_vertex_buffer",
    "bsp per-vertex run-time data",
];

/// Empty every block that only names compiled buffers.
fn clear_compiled_buffer_blocks(value: &mut TagStructMut<'_>) {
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
fn clear_processed_flag(geometry: &mut TagStructMut<'_>) {
    let Some(mut field) = geometry.field_mut("runtime flags") else {
        return;
    };
    // By name: the bit's position is the schema's business, and `names` lists
    // only the bits actually set, so an absent entry means nothing to clear.
    let cleared = match field.as_ref().value() {
        Some(TagFieldData::LongFlags { value, names }) => {
            let Some((bit, _)) = names.iter().find(|(_, name)| name == "processed") else {
                return;
            };
            TagFieldData::LongFlags { value: value & !(1i32 << bit), names: names.clone() }
        }
        _ => return,
    };
    let _ = field.set(cleared);
}

/// Un-describe one mesh's compiled buffers.
fn settle_mesh(mesh: &mut TagStructMut<'_>) {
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
pub(super) fn swap_geometry_user_data(
    big_endian_source: bool,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if !big_endian_source {
        return;
    }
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
struct UserDataSwaps {
    swapped: usize,
    left_big_endian: usize,
}

fn swap_user_data_in(value: &mut TagStructMut<'_>, counts: &mut UserDataSwaps) {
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
const MESH_PCA_DATA_DEFINITION: &str = "mesh_pca_data_definition";

/// Reverse every 32-bit word of a `data` field in place, counting it as
/// swapped, or as left big-endian when it is not whole words or the field will
/// not take the bytes back.
fn swap_word_blob(field: &mut TagFieldMut<'_>, counts: &mut UserDataSwaps) {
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

/// The primary region of a hydrated 360 resource's payload.
///
/// Hydration lays the payload out as `secondary ‖ primary` (the high-res
/// region first, for consumers that read a bitmap base level first), while a
/// primary-tier fixup offset counts from the start of the primary region. A
/// resource with a secondary region would otherwise have every primary-tier
/// read land `optional_location_size` bytes early.
fn xsync_primary(payload: &[u8], optional_location_size: u32) -> &[u8] {
    payload.get(optional_location_size as usize..).unwrap_or(&[])
}

/// Bring a structure BSP's resource interface inline.
///
/// A BSP keeps its collision hierarchy and its instanced geometry definitions --
/// which mesh each instance draws, which compression box it is quantized in,
/// and the collision to go with it -- in a structure the two builds put in
/// different places. A loose MCC tag holds it in `raw_resources[0]/raw_items`
/// and sets `use resource items` to 0. A 360 build holds it in the pageable
/// `tag_resources` and sets that field to 1, meaning "it is in the resource".
///
/// Carried across unchanged, the tag still says the definitions are in a
/// resource, and the resource is gone: 1,795 instances with nothing to point at
/// on one level alone. So the structure is read out of the build's control data
/// and written where a loose tag keeps it, and the flag is set to say so.
pub(super) fn carry_structure_resources(
    byte_order_upgrade: bool,
    source: &TagFile,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if !byte_order_upgrade || source.header.group_tag != u32::from_be_bytes(*b"sbsp") {
        return;
    }
    let root = source.root();
    let Some(resource) = root
        .field_path("resource interface/tag_resources")
        .and_then(|field| field.as_resource())
    else {
        return;
    };
    // A resource the build never paged in is still its `tgxc` stub, which has
    // no state either but is not "already in shape": the BSP would be written
    // still saying its definitions are in a resource that is not there.
    if matches!(resource.kind(), TagResourceKind::Xsync) {
        record_unsupported(
            context,
            "resource interface/tag_resources".to_owned(),
            "The Xbox 360 build has no resident structure data for this BSP: its tag resource was \
             never paged into the cache, so its instanced geometry has nothing to point at"
                .to_owned(),
        );
        return;
    }
    let Some(state) = resource.xsync_state() else {
        // Already in the destination's shape (an exploded resource that was
        // never a 360 one), or empty.
        return;
    };
    let control = state.apply_control_fixups();
    let primary = xsync_primary(resource.exploded_payload().unwrap_or(&[]), state.header.optional_location_size);
    let address = FixupAddress(state.header.root_address);
    if address.tier() != FixupTier::Control {
        record_unsupported(
            context,
            "resource interface/tag_resources".to_owned(),
            "The Xbox 360 structure resource's root does not point into its control data"
                .to_owned(),
        );
        return;
    }

    let mut tally = ControlReadTally::default();
    let outcome = {
        let mut target_root = target.root_mut();
        let Some(mut interface_field) = target_root.field_mut("resource interface") else {
            return;
        };
        let Some(mut interface) = interface_field.as_struct_mut() else {
            return;
        };
        let Some(mut raw_field) = interface.field_mut("raw_resources") else {
            return;
        };
        let Some(mut raw) = raw_field.as_block_mut() else {
            return;
        };
        // One element, whatever the source left here: the destination keeps
        // exactly one and reads `raw_items` out of it.
        raw.clear();
        let index = raw.add_element();
        let Some(mut element) = raw.element_mut(index) else {
            return;
        };
        let Some(mut items_field) = element.field_mut("raw_items") else {
            return;
        };
        let Some(mut items) = items_field.as_struct_mut() else {
            return;
        };
        // The resource's own root struct is `resource_items`, which is the same
        // struct `raw_items` is, so its offset is the root's.
        crate::monolithic::read_struct_into(
            &control,
            primary,
            address.offset() as usize,
            &mut items,
            &mut tally,
        )
    };

    if let Err(why) = outcome {
        record_unsupported(
            context,
            "resource interface/tag_resources".to_owned(),
            format!("The Xbox 360 structure resource could not be read: {why}"),
        );
        return;
    }
    // And say the definitions are here now rather than in a resource.
    if let Some(mut interface_field) = target.root_mut().field_mut("resource interface")
        && let Some(mut interface) = interface_field.as_struct_mut()
    {
        set_int_field(&mut interface, "use resource items", 0);
        if let Some(mut field) = interface.field_mut("tag_resources") {
            let _ = field.clear_resource();
        }
        if let Some(mut field) = interface.field_mut("cache_file_resources") {
            let _ = field.clear_resource();
        }
    }

    let counted = tally;
    // What the walk could not place: fields with no reading, and values the
    // target refused. Zero in the corpus so far; said aloud if a build has any.
    if counted.skipped > 0 || counted.set_failed > 0 {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "resource interface/tag_resources".to_owned(),
            message: format!(
                "Reading the Xbox 360 structure resource left {} field(s) of an unread shape and \
                 {} value(s) the target refused at their defaults",
                counted.skipped, counted.set_failed
            ),
        });
    }
    // Read across and written inline, so it counts as carried like any
    // resource the ordinary transfer copies.
    context.report.transferred_resources += forgive_resources(
        context,
        |path| clean_path_key(path) == clean_path_key("resource interface/tag_resources"),
        move |_| {
            format!(
                "The Xbox 360 structure resource was read out of the build's control data and \
                 written where a loose tag keeps it ({} struct(s), {} block element(s), {} byte(s) \
                 of payload)",
                counted.structs, counted.block_elements, counted.data_bytes
            )
        },
    );
    // The cache-file resource is a different struct (surfaces, surface to
    // triangle mapping, pathfinding data, instance mopps, kd hierarchy) and
    // nothing above reads it. It was cleared with the other, so say plainly
    // that it was dropped rather than letting it pass as carried.
    forgive_resources(
        context,
        |path| clean_path_key(path) == clean_path_key("resource interface/cache_file_resources"),
        |_| {
            "The Xbox 360 cache-file structure resource was dropped unread; whatever it \
             held that the BSP's own blocks do not (pathfinding data, surface mappings, \
             instance mopps) did not come across"
                .to_owned()
        },
    );
}

/// Carry an Xbox 360 animation graph's payload across.
///
/// An animation graph keeps its substance in pageable resources: one per
/// `tag resource groups[i]`, each a list of members with a header and a codec
/// stream. A loose MCC tag stores that list inline; a monolithic 360 build
/// stores it as the engine had it in memory, a flat control-data buffer with
/// the pointers stubbed out. So there is nothing to copy -- the members have to
/// be read out of the one shape and written into the other, and the streams
/// turned round on the way.
///
/// All or nothing per tag. A graph with half its animations is worse than one
/// that says why it did not convert, and the streams that refuse are the four
/// in a 2011 build whose sections claim bytes the blob does not have.
pub(super) fn carry_animation_resources(
    byte_order_upgrade: bool,
    source: &TagFile,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if !byte_order_upgrade || source.header.group_tag != u32::from_be_bytes(*b"jmad") {
        return;
    }
    if context.resources_left_behind.is_empty() {
        return;
    }
    // Read every group first, so a stream that will not turn round is found
    // before anything has been written.
    let root = source.root();
    let Some(groups) = root.field_path("tag resource groups").and_then(|f| f.as_block()) else {
        return;
    };
    let mut carried: Vec<Vec<crate::animation::resource::AnimationResourceMember>> =
        Vec::with_capacity(groups.len());
    let mut animations_without_data: Vec<usize> = Vec::new();
    for index in 0..groups.len() {
        let Some(resource) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
        else {
            carried.push(Vec::new());
            continue;
        };
        let Some(state) = resource.xsync_state() else {
            // Already in the destination's shape; the ordinary transfer has it.
            carried.push(Vec::new());
            continue;
        };
        let primary = xsync_primary(resource.exploded_payload().unwrap_or(&[]), state.header.optional_location_size);
        let Some(mut members) = crate::animation::resource::read_members(state, primary) else {
            record_unsupported(
                context,
                format!("tag resource groups[{index}]/tag_resource"),
                "The Xbox 360 animation resource's control data could not be walked".to_owned(),
            );
            return;
        };
        // An animation the build described and kept no bytes for. The cache is
        // an LRU of what was resident when it was captured, not an archive, so
        // a member can arrive with its sizes filled in and a null pointer where
        // its stream should be -- one vehicle has two of twenty-three like that,
        // and the whole graph was being refused over them.
        //
        // Emptied where it stands, never dropped. A member is found by its
        // position in the group -- the `animation_index` it also carries is not
        // what indexes it -- so removing one moves every member after it and
        // the engine reads off the end of the block: `#5 is not a valid
        // model_animation_tag_resource_member index in [#0, #4)`.
        //
        // Emptied means its sizes agree with the nothing it carries, rather
        // than promising five kilobytes of stream that are not there. The frame
        // count goes with them, so the member says it has no frames rather than
        // claiming frames it cannot produce.
        //
        // This is the one shape here that no shipped kit graph vouches for --
        // none of the 1,429 members in one is empty. It is written because the
        // alternatives are worse: dropping it halts the engine outright, and
        // refusing the graph loses a vehicle over two of its twenty-three
        // animations.
        for member in members.iter_mut() {
            let declared: i64 = member.data_sizes.iter().map(|size| *size as i64).sum();
            if member.animation_data.is_empty() && declared > 0 {
                animations_without_data.push(index);
                member.data_sizes = [0; 17];
                member.frame_count = 0;
            }
        }
        for (member_index, member) in members.iter_mut().enumerate() {
            let frames = member.frame_count.max(1) as u16;
            if let Err(why) = crate::animation::byte_order::swap_animation_blob(
                &mut member.animation_data,
                &member.data_sizes,
                frames,
            ) {
                record_unsupported(
                    context,
                    format!("tag resource groups[{index}]/tag_resource"),
                    format!(
                        "Animation {member_index} could not be put into this side's byte \
                         order: {why}"
                    ),
                );
                return;
            }
        }
        carried.push(members);
    }

    let mut written = 0usize;
    // The groups whose members were actually written. Only their left-behind
    // resources are forgiven: a group skipped here, or one the ordinary transfer
    // handled and failed on, stays a loss.
    let mut written_groups: Vec<usize> = Vec::new();
    let mut refused: Option<(String, String)> = None;
    {
        let mut target_root = target.root_mut();
        let Some(mut groups_field) = target_root.field_mut("tag resource groups") else {
            return;
        };
        let Some(mut target_groups) = groups_field.as_block_mut() else {
            return;
        };
        let mismatch = (target_groups.len() != carried.len())
            .then(|| (target_groups.len(), carried.len()));
        if let Some((theirs, ours)) = mismatch {
            record_unsupported(
                context,
                "tag resource groups".to_owned(),
                format!("The target carries {theirs} resource group(s) but the source has {ours}"),
            );
            return;
        }
        // `carried` is consumed so each codec stream moves into the target
        // rather than being copied: a graph's streams run to a hundred
        // megabytes, and a copy here doubled them at the peak.
        'groups: for (index, members) in carried.into_iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let path = format!("tag resource groups[{index}]/tag_resource");
            // All or nothing, as the read above is: a group that cannot be
            // written is a refusal, not a skip that later reads as carried.
            let missing = |what: &str| Some((path.clone(), format!("The target's {what} is missing")));
            let Some(mut group) = target_groups.element_mut(index) else {
                refused = missing("resource group element");
                break 'groups;
            };
            let Some(mut field) = group.field_mut("tag_resource") else {
                refused = missing("tag_resource field");
                break 'groups;
            };
            if let Err(why) = field.init_resource() {
                refused = Some((path.clone(), format!("The target's resource could not be created: {why:?}")));
                break 'groups;
            }
            let Some(mut payload) = field.as_resource_struct_mut() else {
                refused = missing("resource struct");
                break 'groups;
            };
            let Some(mut members_field) = payload.field_mut("group_members") else {
                refused = missing("group_members field");
                break 'groups;
            };
            let Some(mut list) = members_field.as_block_mut() else {
                refused = missing("group_members block");
                break 'groups;
            };
            let mut size_names: Option<Vec<String>> = None;
            for member in members {
                let at = list.add_element();
                let Some(mut element) = list.element_mut(at) else {
                    refused = missing("new member element");
                    break 'groups;
                };
                set_int_field(&mut element, "animation_index", member.animation_index as i64);
                set_int_field(&mut element, "animation_checksum", member.animation_checksum as i64);
                set_int_field(&mut element, "frame count", member.frame_count as i64);
                set_int_field(&mut element, "node count", member.node_count as i64);
                set_int_field(
                    &mut element,
                    "movement_data_type",
                    member.movement_data_type as i64,
                );
                if let Some(mut sizes_field) = element.field_mut("data sizes")
                    && let Some(mut sizes) = sizes_field.as_struct_mut()
                {
                    // Every member of a group has the same struct, so its
                    // field names are read once.
                    let names = size_names.get_or_insert_with(|| {
                        sizes.as_ref().field_names().map(str::to_owned).collect()
                    });
                    for (name, value) in names.iter().zip(member.data_sizes.iter()) {
                        set_int_field(&mut sizes, name, *value as i64);
                    }
                }
                if let Some(mut data) = element.field_mut("animation_data") {
                    let _ = data.set(TagFieldData::Data(member.animation_data));
                }
                written += 1;
            }
            written_groups.push(index);
        }
    }
    if let Some((path, why)) = refused {
        record_unsupported(context, path, why);
        return;
    }

    if !animations_without_data.is_empty() {
        // Named by the group they sit in, not by their own
        // `animation_index`: that field reads 0 on exactly the members the
        // build did not load, so it identifies nothing here.
        let mut per_group: std::collections::BTreeMap<usize, usize> = Default::default();
        for group in &animations_without_data {
            *per_group.entry(*group).or_default() += 1;
        }
        let named = per_group
            .iter()
            .map(|(group, count)| format!("{count} in group {group}"))
            .collect::<Vec<_>>()
            .join(", ");
        // Every other Truncated issue is counted beside its push, and the
        // report's totals are read from the count.
        context.report.truncated += animations_without_data.len();
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Truncated,
            path: "tag resource groups".to_owned(),
            message: format!(
                "{} animation(s) are present but empty, because the build kept no data \
                 for them, only their description ({named}). They keep their places so the \
                 rest are still found by theirs; nothing recovers what they held -- the \
                 tag cache holds what was resident when it was captured",
                animations_without_data.len(),
            ),
        });
    }

    let written_prefixes: Vec<String> = written_groups
        .iter()
        .map(|index| format!("tag resource groups[{index}]/"))
        .collect();
    context.report.transferred_resources += forgive_resources(
        context,
        |path| written_prefixes.iter().any(|prefix| path.starts_with(prefix.as_str())),
        move |_| {
            format!(
                "The Xbox 360 animation resource was read out of the build's control data and \
                 written back as the inline members a loose tag carries ({written} animation(s), \
                 codec streams turned round)"
            )
        },
    );
}


/// Formats the destination engine ships none of, and what to write instead.
///
/// A 360 tag carries a PC mirror saying what a PC blob should hold, and for
/// the single-channel formats it asks for `y8`, `ay8` or `a8y8`. MCC's own
/// importer did not agree: across 2,500 shipped kit bitmaps there is not one
/// image in any of these, and the kit's copy of a build bitmap that asks for
/// `y8` is `a8r8g8b8` -- four times the bytes, same size, same mip count.
///
/// So the mirror is believed about everything except this. A format the
/// engine has never been handed is one it renders wrong rather than refusing,
/// which is what an artifact is.
///
/// `v8u8` is deliberately not here: the kit ships one, so it is supported,
/// and promoting a supported format would quadruple a texture for nothing.
fn promote_unshipped_format(
    target: crate::bitmap::BitmapFormat,
) -> crate::bitmap::BitmapFormat {
    use crate::bitmap::BitmapFormat::*;
    match target {
        Y8 | Ay8 | A8y8 | L16 | Dxt5a | Dxt3a1111 => A8r8g8b8,
        other => other,
    }
}

/// Move an Xbox 360 bitmap's pixels into the shape a PC tag keeps them in.
///
/// The two builds disagree about where a bitmap's pixels live. A PC tag puts
/// every image in one top-level `processed pixel data` blob and has each
/// `bitmaps[i]` index into it. A 360 build leaves that blob empty and gives each
/// image its own pageable `hardware textures[i]/texture resource`, tiled into
/// Xenos 32x32 blocks with the bytes swapped inside each block. So the field
/// walk carries the metadata across correctly and the target lands with no
/// pixels at all.
///
/// [`crate::bitmap::Bitmap`] already reads either shape and hands back linear PC
/// bytes, so this is a re-lay-out rather than a decode: concatenate the images,
/// write the blob, and point each `bitmaps[i]` at its slice.
///
/// **The whole chain.** Every level and every layer comes across: the smaller
/// levels out of their packed layout (each 4KB-aligned, sub-16-pixel levels
/// sharing a tile), a cube map's six faces put back in D3D order from the one
/// Xenos stores them in, and an array's layers in the level-major order a kit
/// tag holds them. Each image is written with the mip count it actually
/// carries.
///
/// All or nothing: an image that will not decode leaves the whole tag untouched
/// and its resources on the lost list, so the tag is held back rather than
/// written with some images blank.
pub(super) fn convert_x360_bitmap_pixels(
    source: &TagFile,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if source.header.group_tag != u32::from_be_bytes(*b"bitm") {
        return;
    }
    // The 360 shape, asked of the data rather than of the byte order: a PC tag
    // that happened to be big-endian would have nothing to move.
    let root = source.root();
    let has_pc_pixels = root
        .field_path("processed pixel data")
        .and_then(|f| f.as_data())
        .is_some_and(|data| !data.is_empty());
    let has_hardware_textures = root
        .field_path("hardware textures")
        .and_then(|f| f.as_block())
        .is_some_and(|block| !block.is_empty());
    // The second 360 shape: no per-image resources, the tiled pixels inline in
    // `xenon processed pixel data`. `Bitmap::new` reads that shape too, and a
    // tag in it has no resource to land on the lost list, so passing it by
    // would write the bitmap with no PC pixels and no word said.
    let has_xenon_pixels = root
        .field_path("xenon processed pixel data")
        .and_then(|f| f.as_data())
        .is_some_and(|data| !data.is_empty());
    if has_pc_pixels || !(has_hardware_textures || has_xenon_pixels) {
        return;
    }

    // A `tag_cache` keeps its resource payloads in an LRU of resident blocks,
    // not a complete store, so a build can hold a bitmap whose pixels were never
    // paged in. The resource is then still an unhydrated `tgxc` and there is
    // genuinely nothing in this build to carry. Worth saying in those words,
    // because it is the one failure here that no amount of work on this end
    // fixes.
    if x360_payloads_are_unhydrated(&root) {
        record_unsupported(
            context,
            "hardware textures".to_owned(),
            "The Xbox 360 build has no resident pixel data for this bitmap: its texture resources were never paged into the cache, so there is nothing to carry"
                .to_owned(),
        );
        return;
    }
    let bitmap = match crate::bitmap::Bitmap::new(source) {
        Ok(bitmap) => bitmap,
        Err(error) => {
            record_unsupported(
                context,
                "processed pixel data".to_owned(),
                format!("The Xbox 360 pixel data could not be read: {error}"),
            );
            return;
        }
    };

    // The whole blob is built before anything is written, so a failure part way
    // through cannot leave the tag describing pixels it does not have.
    // What the destination says each image is, read before anything is built:
    // a 360 tag carries both mirrors, and the PC one is the statement of what
    // a PC pixel blob should hold. A tag with the 360 mirror alone is given
    // that block from the mirror further down, so its formats are read as that
    // block will hold them; read from the still-empty block, every image would
    // skip the promotion below and land in whatever the 360 stored.
    let target_formats = image_formats_after_describing(source, target);

    let mut blob: Vec<u8> = Vec::new();
    let mut slices: Vec<(i32, i32)> = Vec::with_capacity(bitmap.len());
    let mut mip_counts: Vec<i64> = Vec::with_capacity(bitmap.len());
    // The format each image was actually packed as, where that is not the
    // one its own block asked for.
    let mut written_formats: Vec<Option<crate::bitmap::BitmapFormat>> =
        Vec::with_capacity(bitmap.len());
    for index in 0..bitmap.len() {
        let Some(image) = bitmap.image(index) else {
            record_unsupported(
                context,
                format!("bitmaps[{index}]"),
                "The Xbox 360 image is missing from the tag".to_owned(),
            );
            return;
        };
        let pixels = match image.pixel_bytes() {
            Ok(pixels) => pixels,
            Err(error) => {
                // Say how many surfaces were being assembled: a multi-layer
                // image has six or more of them and which one ran short is the
                // first thing anybody reading this will want.
                let detail = if image.layer_count() > 1 {
                    format!(
                        "The {}-layer Xbox 360 {} could not be detiled: {error}",
                        image.layer_count(),
                        image.type_name().unwrap_or_else(|| "image".to_owned())
                    )
                } else {
                    format!("The Xbox 360 image could not be detiled: {error}")
                };
                record_unsupported(context, format!("bitmaps[{index}]"), detail);
                return;
            }
        };
        // What the 360 actually stored, which is what has to be decoded.
        let source_format = image.format().ok();
        // The two mirrors can disagree about the format. Halo's `ctx1`,
        // `dxn_mono_alpha` and the `dxt3a`/`dxt5a` family are Xbox 360 block
        // formats that the PC build ships decoded, so the tag's own PC image
        // block asks for `v8u8`, `a8y8` or `y8` where the 360 stored blocks.
        // Believe it: it is the destination's own statement of what it holds,
        // and its `pixels size` is computed from it.
        // Through the format the mirror asked for, then on to whatever the
        // engine can actually sample.
        //
        // The middle step is not a detour. The mirror asking for `y8` says the
        // one channel is *luminance*; asking for `a8` would say it is alpha.
        // Going straight from a 360 block format to `a8r8g8b8` throws that away
        // and packs the channel wherever the source happened to keep it -- a
        // `dxt5a_alpha` block became `(0, 0, 0, alpha)` where the kit's own copy
        // of the same image is `(y, y, y, 255)`, which is a texture that renders
        // fully transparent.
        let asked = target_formats.get(index).copied().flatten();
        let mut chain: Vec<crate::bitmap::BitmapFormat> = Vec::new();
        if let Some(asked) = asked {
            if Some(asked) != source_format {
                chain.push(asked);
            }
            let promoted = promote_unshipped_format(asked);
            if promoted != asked {
                chain.push(promoted);
            }
        }
        // Borrowed until a step transcodes it, so an image that needs no
        // conversion is copied once, into the blob, rather than twice.
        let mut carried: std::borrow::Cow<'_, [u8]> = std::borrow::Cow::Borrowed(pixels);
        let mut carried_format = source_format;
        for step in &chain {
            let Some(from) = carried_format else {
                record_unsupported(
                    context,
                    format!("bitmaps[{index}]"),
                    "The Xbox 360 image's format could not be resolved".to_owned(),
                );
                return;
            };
            match crate::bitmap::encode::transcode_levels(
                from,
                *step,
                image.width(),
                image.height(),
                image.mipmap_levels(),
                image.layer_count(),
                image.subresource_order(),
                &carried,
                crate::bitmap::P8Palette::Halo2,
            ) {
                Ok(packed) => {
                    carried = std::borrow::Cow::Owned(packed);
                    carried_format = Some(*step);
                }
                Err(error) => {
                    record_unsupported(
                        context,
                        format!("bitmaps[{index}]"),
                        format!(
                            "The Xbox 360 image is {from:?} and the target asks for {step:?}, \
                             which could not be produced: {error}"
                        ),
                    );
                    return;
                }
            }
        }
        let pixels = carried;
        let target_format = chain.last().copied();

        // Levels beyond the base, which is what the field counts. Taken from
        // the image the detiler actually produced rather than from the source,
        // so the number and the bytes can never disagree.
        mip_counts.push(image.mipmap_levels().saturating_sub(1) as i64);
        written_formats.push(target_format.filter(|packed| {
            target_formats.get(index).copied().flatten() != Some(*packed)
        }));
        slices.push((blob.len() as i32, pixels.len() as i32));
        blob.extend_from_slice(&pixels);
    }
    if blob.is_empty() {
        return;
    }

    let images = slices.len();
    let mut target_root = target.root_mut();
    // A tag that described its images only in the 360 mirror has nowhere to
    // record what was just detiled, so give it the block a kit tag would have.
    let described = describe_images_from_mirror(source, &mut target_root);
    let Some(mut bitmaps_field) = target_root.field_mut("bitmaps") else {
        record_unsupported(
            context,
            "bitmaps".to_owned(),
            "The target has no bitmaps block to put the pixels behind".to_owned(),
        );
        return;
    };
    let Some(mut bitmaps) = bitmaps_field.as_block_mut() else {
        return;
    };
    if bitmaps.is_empty() && described == 0 {
        // Not a count disagreement: neither block describes any image.
        record_unsupported(
            context,
            "bitmaps".to_owned(),
            format!(
                "The target has no PC image description for the source's {images} image(s), and \
                 the source has no 360 mirror to build one from; the pixels were not written"
            ),
        );
        return;
    }
    if bitmaps.len() != images {
        let carried = bitmaps.len();
        record_unsupported(
            context,
            "bitmaps".to_owned(),
            format!(
                "The target carries {carried} image(s) but the source has {images}; the pixels \
                 were not written"
            ),
        );
        return;
    }
    for (index, (offset, size)) in slices.iter().enumerate() {
        let Some(mut elem) = bitmaps.element_mut(index) else {
            continue;
        };
        set_int_field(&mut elem, "pixels offset", i64::from(*offset));
        set_int_field(&mut elem, "pixels size", i64::from(*size));
        set_int_field(&mut elem, "mipmap count", mip_counts[index]);
        // The bytes were packed as whatever the format was promoted to, so the
        // image has to say that rather than what the 360's own PC mirror asked
        // for. Left disagreeing, the tag reads as a quarter of its own pixels.
        if let Some(promoted) = written_formats[index] {
            set_enum_option(&mut elem, "format", promoted);
        }
        set_int_field(&mut elem, "high res pixels offset offset", 0);
        set_int_field(&mut elem, "high res pixels size", 0);
        // Two handles the 360 build filled in at run time and a kit tag ships
        // zero: the D3D format the texture was created with, and where the tag
        // happened to be loaded. Carried across they describe a machine that is
        // not this one.
        set_int_field(&mut elem, "hardware format", 0);
        set_int_field(&mut elem, "runtime tag base address", 0);
    }

    if let Some(mut field) = target_root.field_mut("processed pixel data") {
        let _ = field.set(TagFieldData::Data(blob));
    }
    // The 360 mirrors describe storage that no longer exists. Left in place they
    // send a reader back to a resource this has just emptied.
    for name in [
        "hardware textures",
        "xenon bitmaps",
        "interleaved hardware textures",
    ] {
        if let Some(mut field) = target_root.field_mut(name)
            && let Some(mut block) = field.as_block_mut()
        {
            block.clear();
        }
    }
    if let Some(mut field) = target_root.field_mut("xenon processed pixel data") {
        let _ = field.set(TagFieldData::Data(Vec::new()));
    }
    // And the tag no longer reaches its pixels through an interop handle, which
    // is what this bit claims. A kit tag for the same texture has it clear.
    clear_flags_by_name(&mut target_root, "Flags", &["using tag_interop and tag_resource"]);

    // The pixels came across, detiled into the tag body, so each texture
    // resource counts as carried.
    context.report.transferred_resources += forgive_resources(
        context,
        |path| path.starts_with("hardware textures"),
        |path| {
            format!(
                "The Xbox 360 texture resource was dropped; its pixels were detiled into \
                 processed pixel data instead ({path})"
            )
        },
    );
}

/// Whether every one of this bitmap's texture resources is still an unhydrated
/// xsync stub.
///
/// A monolithic build's `cache_N` partitions are an LRU of resident resource
/// blocks, not a complete archive, so a tag can name a resource the build never
/// paged in. `MonolithicCache::read_tag` leaves those as `tgxc` rather than
/// inventing bytes for them, and this is how that shows up downstream.
fn x360_payloads_are_unhydrated(root: &TagStruct<'_>) -> bool {
    let Some(block) = root.field_path("hardware textures").and_then(|f| f.as_block()) else {
        return false;
    };
    if block.is_empty() {
        return false;
    }
    (0..block.len())
        .filter_map(|index| block.element(index))
        .filter_map(|elem| elem.field("texture resource"))
        .filter_map(|field| field.as_resource())
        .all(|resource| matches!(resource.kind(), TagResourceKind::Xsync))
}

/// Groups whose substance the PC build keeps outside the tag.
///
/// A `sound` is the case: MCC Reach's own sound tags carry
/// `sound data resource` null and name an FMOD bank instead, so the samples
/// were never in the tag to begin with. An Xbox 360 build put them there as an
/// XMA stream, and that stream is the one thing about the tag that genuinely
/// cannot move — but it also is not wanted, because the destination does not
/// read it.
struct ExternalPayload {
    group: &'static str,
    /// Whether the group also carries geometry that has to have arrived
    /// first. A BSP's meshes come across as author-format blocks like a
    /// render model's, and forgiving its resources before checking that would
    /// write a level with no geometry and no complaint.
    needs_geometry: bool,
    /// Which left-behind resources (by walk path) this covers.
    forgives: fn(&str) -> bool,
}

const PAYLOAD_LIVES_OUTSIDE_THE_TAG: &[ExternalPayload] = &[
    ExternalPayload { group: "sound", needs_geometry: false, forgives: every_payload },
    ExternalPayload {
        group: "scenario_structure_bsp",
        needs_geometry: true,
        forgives: bsp_payload_lives_outside_the_tag,
    },
];

/// Every left-behind resource: a sound's one payload is its samples.
fn every_payload(_path: &str) -> bool {
    true
}

/// A BSP's left-behind resources other than its structure resource and its
/// geometry's GPU resources.
///
/// Both of those have their own passes, which forgive exactly what they
/// carried. One still on the list here is one those passes could not carry --
/// the structure resource failed to read, or a geometry struct was never
/// rebuilt -- and forgiving it would write a BSP that still says its
/// definitions live in a resource that is now null.
fn bsp_payload_lives_outside_the_tag(path: &str) -> bool {
    let key = clean_path_key(path);
    let interface = clean_field_key("resource interface");
    let api_resource = clean_field_key(crate::render_geometry::API_RESOURCE_FIELD);
    key.split('/').next() != Some(interface.as_str())
        && key.rsplit('/').next() != Some(api_resource.as_str())
}

/// Stop counting a resource as lost when the destination would not carry it.
///
/// Only for a byte-order upgrade, and only for a group on the list above. Both
/// halves matter. Across engines the audio really is stranded, which is what the
/// conversion catalog's `sound` rule is about; within one engine the tag is
/// simply moving to the side of that engine that keeps its samples in banks,
/// and arriving with a null resource is arriving in the right shape.
///
/// What this cannot do is bring the audio with it. The tag lands complete in
/// every other respect and finds its samples by name in the destination kit's
/// banks, exactly as a stock tag there does. Whether the kit's banks hold
/// them is not checked here (that needs the kit's bank index), so the report
/// says the samples are found outside the tag, not that they were found.
pub(super) fn forgive_externally_stored_payload(
    byte_order_upgrade: bool,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if !byte_order_upgrade || context.resources_left_behind.is_empty() {
        return;
    }
    let Some(payload) = PAYLOAD_LIVES_OUTSIDE_THE_TAG
        .iter()
        .find(|payload| context.group_name.eq_ignore_ascii_case(payload.group))
    else {
        return;
    };
    if payload.needs_geometry
        && crate::render_geometry::author_geometry_populated(target) != Some(true)
    {
        return;
    }
    // Cleared rather than left as the template found it: a resource copied from
    // a kit tag underneath a source that had its own would be somebody else's
    // audio.
    clear_all_resources(&mut target.root_mut());
    let group = context.group_name.to_owned();
    let forgives = payload.forgives;
    forgive_resources(
        context,
        forgives,
        move |_| {
            format!(
                "The Xbox 360 payload was dropped; a {group} on this side of the engine carries \
                 this resource null and finds what it needs outside the tag"
            )
        },
    );
}

/// Null every pageable resource in a tag.
fn clear_all_resources(value: &mut TagStructMut<'_>) {
    for_each_struct_mut(value, false, &mut |value| {
        value.for_each_field_mut(|mut field| {
            if field.as_ref().field_type() == TagFieldType::PageableResource {
                let _ = field.clear_resource();
            }
        });
    });
}

/// Put every curve in a converted tag into the destination's byte order.
///
/// A `mapping_function` is a byte blob, so the field walk carries it across
/// verbatim and every value inside it stays in the source's order: the clamp
/// range, the control points, and the compact size the engine uses to find the
/// end of it. That last one is why this is not a cosmetic problem. The engine
/// reads a nonsense length and walks off the end of the tag, and what the mod
/// tools report is an access violation inside `tag_load` with nothing to say
/// about which field caused it.
///
/// Curves are everywhere -- animated shader parameters, particle properties,
/// light fades, weapon rates -- so this walks the whole tag rather than a list
/// of known fields. What makes that safe is that
/// [`swap_function_definition`] identifies a curve by walking its structure and
/// refuses anything that does not add up exactly.
///
/// Only for a big-endian source, whether it stays in its own profile or crosses
/// to another: the target is always little-endian, and the field walk never
/// turns a blob round. Between two little-endian profiles a curve is already in
/// the right order and swapping it would be the bug.
pub(super) fn swap_function_curves(
    big_endian_source: bool,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if !big_endian_source {
        return;
    }
    let mut swapped = 0usize;
    swap_curves_in(&mut target.root_mut(), &mut swapped);
    if swapped > 0 {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: String::new(),
            message: format!("{swapped} function curve(s) were byte-swapped for the target"),
        });
    }
}

/// Byte-swap every curve under `value`. Only fields declared to hold a
/// mapping function are offered: the curve validator checks a few bounds and a
/// type byte, which ordinary blobs (a small bitmap's pixels) can satisfy by
/// chance, and a match truncates and scrambles them.
fn swap_curves_in(value: &mut TagStructMut<'_>, swapped: &mut usize) {
    for_each_struct_mut(value, true, &mut |value| {
        value.for_each_field_mut(|mut field| {
            if !field.as_ref().is_function_data() {
                return;
            }
            if let Some(bytes) = field.as_ref().as_data()
                && let Some(fixed) = crate::tag_function::swap_function_definition(bytes)
            {
                let _ = field.set(TagFieldData::Data(fixed));
                *swapped += 1;
            }
        });
    });
}

/// Run `visit` on `value` and then on every struct under it, depth first:
/// inline structs and block elements, and array elements too when `arrays`.
/// The resource passes each act on a struct's own fields and recurse the same
/// way, so the walk lives here once.
fn for_each_struct_mut(
    value: &mut TagStructMut<'_>,
    arrays: bool,
    visit: &mut dyn FnMut(&mut TagStructMut<'_>),
) {
    visit(value);
    value.for_each_field_mut(|mut field| {
        if let Some(mut nested) = field.as_struct_mut() {
            for_each_struct_mut(&mut nested, arrays, visit);
        } else if let Some(mut block) = field.as_block_mut() {
            block.for_each_element_mut(|mut element| for_each_struct_mut(&mut element, arrays, visit));
        } else if arrays && let Some(mut array) = field.as_array_mut() {
            array.for_each_element_mut(|mut element| for_each_struct_mut(&mut element, arrays, visit));
        }
    });
}

/// What the target's `bitmaps` block says each image is, once
/// [`describe_images_from_mirror`] has run: the block's own formats, or, where
/// it is empty, the 360 mirror's format values as the target's own enum names
/// them. That is what the copy by value writes, read without writing it, so a
/// conversion that fails later leaves the target untouched.
fn image_formats_after_describing(
    source: &TagFile,
    target: &TagFile,
) -> Vec<Option<crate::bitmap::BitmapFormat>> {
    let root = target.root();
    let Some(images) = root.field_path("bitmaps").and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    if !images.is_empty() {
        return images
            .iter()
            .map(|elem| {
                elem.read_enum_name("format")
                    .and_then(|name| crate::bitmap::BitmapFormat::from_schema_name(&name))
            })
            .collect();
    }
    let source_root = source.root();
    let Some(mirror) = source_root.field_path("xenon bitmaps").and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    let format_field = images
        .definition()
        .struct_definition()
        .fields()
        .find(|field| crate::clean_field_name(field.name()) == "format");
    mirror
        .iter()
        .map(|elem| {
            let ordinal = usize::try_from(elem.read_int_any("format")?).ok()?;
            let name = format_field.as_ref()?.option_names().nth(ordinal)?;
            crate::bitmap::BitmapFormat::from_schema_name(name)
        })
        .collect()
}

/// Give a mirror-only bitmap the PC image block it never had.
///
/// A Reach tag describes each image twice: `bitmaps` for the PC build and
/// `xenon bitmaps` for the 360 one. Most of the 2011 build's bitmaps carry
/// both, and the pixel pass only has to fill in offsets. Around one in eight --
/// every lightmap among them -- carries the 360 mirror alone, and there is
/// nowhere to record the pixels it just detiled.
///
/// The two blocks share one struct definition, and a kit tag for the same
/// texture holds the mirror's own values almost verbatim: the same size, type,
/// format, curve and flags. What it does not keep is the three fields that
/// describe how the 360 stored the picture rather than what the picture is --
/// the tiled and pitch bits, the tile-size shorthand, and the hardware format
/// handle. Those are cleared, because after detiling they would be a lie.
///
/// Returns how many elements were written, so the caller can tell "the mirror
/// was missing too" apart from "nothing needed doing".
fn describe_images_from_mirror(source: &TagFile, target: &mut TagStructMut<'_>) -> usize {
    let root = source.root();
    let Some(mirror) = root.field_path("xenon bitmaps").and_then(|f| f.as_block()) else {
        return 0;
    };
    if mirror.is_empty() {
        return 0;
    }
    let Some(mut field) = target.field_mut("bitmaps") else {
        return 0;
    };
    let Some(mut images) = field.as_block_mut() else {
        return 0;
    };
    if !images.is_empty() {
        return 0;
    }
    let mut written = 0usize;
    for index in 0..mirror.len() {
        let Some(source_image) = mirror.element(index) else {
            continue;
        };
        let at = images.add_element();
        let Some(mut target_image) = images.element_mut(at) else {
            continue;
        };
        copy_fields_by_name(&source_image, &mut target_image);
        clear_flags_by_name(
            &mut target_image,
            "more flags",
            &["xbox360 tiled texture", "xbox360 pitch (memory spacing)"],
        );
        set_int_field(&mut target_image, "four times log2 size", 0);
        set_int_field(&mut target_image, "hardware format", 0);
        written += 1;
    }
    written
}

/// Copy every field the two structs share, by name.
///
/// Not [`crate::api::TagBlockMut::paste_element`]: the two blocks share a
/// definition in the kit's schema but not necessarily in the tag's own, and a
/// 2011 tag widens `hardware format` differently. Name and value, coerced to
/// whatever width the destination declares, is the part that always holds.
fn copy_fields_by_name(source: &TagStruct<'_>, target: &mut TagStructMut<'_>) {
    for name in source.field_names() {
        let Some(value) = source.field(name).and_then(|f| f.value()) else {
            continue;
        };
        if let Some(number) = source.read_int_any(name) {
            set_int_field(target, name, number as i64);
            continue;
        }
        // Same kind of value on both sides, or a target with no value to
        // compare against (its bytes absent, which `set` then refuses). A
        // refused set leaves the target's own value, as a type mismatch does.
        if let Some(mut field) = target.field_mut(name)
            && field
                .as_ref()
                .value()
                .is_none_or(|current| std::mem::discriminant(&current) == std::mem::discriminant(&value))
        {
            let _ = field.set(value);
        }
    }
}

/// Clear named bits of a flags field, leaving every other bit as it was.
fn clear_flags_by_name(elem: &mut TagStructMut<'_>, field_name: &str, bits: &[&str]) {
    let Some(mut field) = elem.field_mut(field_name) else {
        return;
    };
    let Some(mut cleared) = field.as_ref().value() else {
        return;
    };
    let wanted: Vec<u32> = match &cleared {
        TagFieldData::ByteFlags { names, .. }
        | TagFieldData::WordFlags { names, .. }
        | TagFieldData::LongFlags { names, .. } => names
            .iter()
            .filter(|(_, name)| bits.contains(&name.as_str()))
            .map(|(bit, _)| *bit)
            .collect(),
        _ => return,
    };
    for bit in wanted {
        cleared.set_flag_bit(bit, false);
    }
    let _ = field.set(cleared);
}

/// Point an enum field at the option with this format's name.
///
/// By name rather than by number: the option list is the schema's business
/// and its order is not something this should be repeating.
fn set_enum_option(
    elem: &mut TagStructMut<'_>,
    field: &str,
    format: crate::bitmap::BitmapFormat,
) {
    let Some(wanted) = elem
        .as_ref()
        .field(field)
        .and_then(|found| found.options())
        .and_then(|options| match options {
            TagOptions::Enum { names, .. } => names
                .iter()
                .position(|name| {
                    crate::bitmap::BitmapFormat::from_schema_name(name) == Some(format)
                })
                .map(|at| at as i64),
            TagOptions::Flags(_) => None,
        })
    else {
        return;
    };
    set_int_field(elem, field, wanted);
}

/// Set an integer-shaped field at whatever width and shape the schema declares.
///
/// The same field is a `char_integer` in one profile and a `short_integer` in
/// the next, and `TagFieldMut::set` takes the variant rather than a number, so
/// guessing the wrong one writes nothing at all. Enums, flags and block indices
/// are integer-shaped too -- [`TagStruct::read_int_any`] reads all of them --
/// and a setter that handled only the plain widths would silently drop half of
/// what a caller copying a struct by name hands it.
fn set_int_field(elem: &mut TagStructMut<'_>, name: &str, value: i64) {
    let Some(mut field) = elem.field_mut(name) else {
        return;
    };
    let Some(replacement) = field.as_ref().value().and_then(|v| v.with_int(value)) else {
        return;
    };
    let _ = field.set(replacement);
}

/// Take every left-behind resource `matches` accepts off the lost list, leaving a
/// warning on the report in place of the refusal.
///
/// Shared by every post-walk pass that either carried a resource some other
/// way (the structure, animation and bitmap passes) or showed it is not
/// needed. Callers must forgive only paths they actually handled. None deletes
/// the issue: somebody comparing this tag against a kit-authored one should
/// still be told what happened to the resource, and why.
///
/// Returns how many resources were forgiven, so a pass that carried them can
/// count them as transferred; a pass that only showed them unneeded does not.
fn forgive_resources(
    context: &mut ConversionContext<'_>,
    matches: impl Fn(&str) -> bool,
    message: impl Fn(&str) -> String,
) -> usize {
    let forgiven: Vec<String> = context
        .resources_left_behind
        .iter()
        .filter(|path| matches(path))
        .cloned()
        .collect();
    if forgiven.is_empty() {
        return 0;
    }
    let count = forgiven.len();
    context
        .resources_left_behind
        .retain(|path| !forgiven.contains(path));
    // Each rewritten issue was counted in `unsupported_source` when it was
    // recorded; it is a warning now, so it comes out of that count too.
    let mut rewritten = 0usize;
    for path in forgiven {
        for issue in &mut context.report.issues {
            if issue.path == path && issue.kind == ConversionIssueKind::Unsupported {
                issue.kind = ConversionIssueKind::Warning;
                issue.message = message(&path);
                rewritten += 1;
            }
        }
    }
    context.report.unsupported_source = context.report.unsupported_source.saturating_sub(rewritten);
    count
}

#[cfg(test)]
mod processed_flag {
    use super::*;

    /// The option strings a layout reports are clean, and `clear_processed_flag`
    /// matches them.
    ///
    /// The audit listed this as a possible false positive (§8.2) on the theory that
    /// a name read back from a tag would still carry its Guerilla markup —
    /// `"processed*!"` — and so never equal the literal `"processed"` the clear
    /// looks for. Measured here, on a layout built from the very definitions that
    /// spell the option `"processed*!"`: the reported name is `"processed"`, and
    /// the bit does get cleared (`-1` becomes `-2`). Markup is stripped when the
    /// option list is built, not at each comparison, so the by-name read is right
    /// and the geometry is not left claiming compiled buffers it does not have.
    ///
    /// What markup *does* survive on is the field name — `runtime flags` is
    /// `"runtime flags*!"` in the definitions, and `field_mut` has to clean it — so
    /// the audit's T1 class is real for field paths (the shell walker, E12-S1-01)
    /// and a non-issue for option and flag names.
    #[test]
    fn option_names_are_clean_so_the_processed_bit_is_cleared_by_name() {
        let mut tag = TagFile::new(crate::test_kits::definition("haloreach_mcc/render_model.json"))
            .expect("a Reach render_model");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("render geometry").expect("render geometry");
            let mut geom = field.as_struct_mut().expect("a struct");
            let mut flags = geom.field_mut("runtime flags").expect("runtime flags");
            flags
                .set(TagFieldData::LongFlags { value: -1, names: Vec::new() })
                .expect("set every bit");
        }

        {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("render geometry").expect("render geometry");
            let mut geom = field.as_struct_mut().expect("a struct");
            let Some(TagFieldData::LongFlags { names, .. }) =
                geom.field_mut("runtime flags").unwrap().as_ref().value()
            else {
                panic!("runtime flags is not a long flags field");
            };
            assert!(
                names.iter().any(|(_, name)| name == "processed"),
                "the reported option names still carry markup: {names:?}"
            );
            assert!(
                !names.iter().any(|(_, name)| name.contains(['*', '!'])),
                "an option name came back with markup: {names:?}"
            );
        }

        {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("render geometry").expect("render geometry");
            let mut geom = field.as_struct_mut().expect("a struct");
            clear_processed_flag(&mut geom);
            let Some(TagFieldData::LongFlags { value, names }) =
                geom.field_mut("runtime flags").unwrap().as_ref().value()
            else {
                panic!("runtime flags is not a long flags field");
            };
            assert_eq!(value & 1, 0, "the processed bit survived the clear");
            assert_eq!(
                value,
                -2,
                "only the processed bit should have gone, and the names with it"
            );
            assert!(
                names.iter().all(|(_, name)| name != "processed"),
                "the cleared bit is still listed: {names:?}"
            );
        }
    }

    /// The same measurement, as a standing guard: a layout built from the bundled
    /// definitions hands back clean names for both fields and options, which is the
    /// premise every by-name read in this module relies on.
    ///
    /// If a future change makes `field.name()` carry Guerilla markup again — the
    /// audit's T1 — this fails and every `name == "processed"` comparison in the
    /// converter has to go through the engine's own cleaner. What is *not* settled
    /// here is a layout read from a shipped `.blay`, which needs a kit install to
    /// measure; the audit's E12-S1-01 (the shell walker building paths from raw
    /// `field.name()`) is where that difference would show up.
    #[test]
    fn a_definitions_built_layout_reports_clean_names() {
        let tag = TagFile::new(crate::test_kits::definition("haloreach_mcc/render_model.json"))
            .expect("a Reach render_model");
        let geom = tag
            .root()
            .field_path("render geometry")
            .and_then(|field| field.as_struct())
            .expect("render geometry is a struct");
        let names = geom
            .fields()
            .filter(|field| field.name().starts_with("runtime flags"))
            .map(|field| field.name().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(names, vec!["runtime flags".to_owned()], "the stored name is {names:?}");
        // The spelling the definitions use is the marked-up one; the layout is not.
        assert!(
            geom.field("runtime flags").is_some(),
            "the clean spelling does not resolve",
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A forgiven resource leaves the lost list and the unsupported count, and
    /// the count it returns is what a carrying pass adds to the transferred
    /// total; a resource it did not match stays lost.
    #[test]
    fn forgiving_a_resource_returns_how_many_it_took_off_the_lost_list() {
        crate::convert::tests::with_bare_context("bitmap", "halo3_mcc", "halo3_mcc", |context| {
            for path in ["hardware textures[0]/texture", "sound/resource"] {
                context.resources_left_behind.push(path.to_owned());
                record_unsupported(context, path.to_owned(), "left behind".to_owned());
            }
            let forgiven = forgive_resources(
                context,
                |path| path.starts_with("hardware textures"),
                |_| "carried another way".to_owned(),
            );
            assert_eq!(forgiven, 1);
            assert_eq!(context.report.unsupported_source, 1);
            assert_eq!(context.resources_left_behind, ["sound/resource"]);
            assert_eq!(forgive_resources(context, |_| false, |_| String::new()), 0);
        });
    }

    /// A primary-tier offset counts from the primary region, which hydration
    /// places after the secondary one.
    #[test]
    fn the_primary_region_starts_after_the_secondary_one() {
        let payload = [1u8, 1, 1, 2, 2];
        assert_eq!(xsync_primary(&payload, 3), &[2, 2]);
        assert_eq!(xsync_primary(&payload, 0), &payload);
        assert!(xsync_primary(&payload, 9).is_empty());
    }

    /// A `PRT Info` blob that is not whole words cannot be swapped; it is
    /// counted so the conversion says so, rather than left big-endian quietly.
    #[test]
    fn a_prt_info_blob_that_is_not_whole_words_is_counted_as_left_unswapped() {
        let schema = locate_definitions_root().join("haloreach_mcc").join("render_model.json");
        let mut tag = TagFile::new(&schema).expect("Reach render_model schema");
        let mut root = tag.root_mut();
        {
            let mut field = root.field_path_mut("render geometry/user data").expect("user data block");
            let mut block = field.as_block_mut().expect("a block");
            block.add_element();
            let mut element = block.element_mut(0).expect("the new element");
            {
                let mut header = element.field_mut("user data header").expect("header");
                let mut header = header.as_struct_mut().expect("header struct");
                header
                    .field_mut("data type")
                    .expect("data type")
                    .set(TagFieldData::CharEnum { value: 0, name: None })
                    .expect("PRT Info is option 0");
            }
            element
                .field_mut("user data")
                .expect("user data")
                .set(TagFieldData::Data(vec![1, 2, 3, 4, 5, 6]))
                .expect("a blob");
        }
        let mut counts = UserDataSwaps::default();
        swap_user_data_in(&mut root, &mut counts);
        assert_eq!((counts.swapped, counts.left_big_endian), (0, 1));
    }

    /// A compressed vertex type settles to its plain format by option name:
    /// `rigid compressed` becomes `rigid`, wherever the profile puts either.
    #[test]
    fn a_compressed_vertex_type_settles_to_its_plain_format() {
        let schema = locate_definitions_root().join("haloreach_mcc").join("render_model.json");
        let mut tag = TagFile::new(&schema).expect("Reach render_model schema");
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut("render geometry/meshes").expect("meshes");
        let mut meshes = field.as_block_mut().expect("a block");
        meshes.add_element();
        let mut mesh = meshes.element_mut(0).expect("the new mesh");
        let compressed = {
            let view = mesh.as_ref();
            let Some(TagOptions::Enum { names, .. }) = view.field("vertex type").and_then(|f| f.options()) else {
                panic!("vertex type is an enum");
            };
            names.iter().position(|name| *name == "rigid compressed").expect("a rigid compressed option")
        };
        mesh.field_mut("vertex type")
            .expect("vertex type")
            .set(TagFieldData::CharEnum { value: i8::try_from(compressed).unwrap(), name: None })
            .expect("set vertex type");
        settle_mesh(&mut mesh);
        assert!(mesh.as_ref().field("vertex type").is_some_and(|field| field.enum_is("rigid")));
    }

    /// A mesh's PRT coefficients are 32-bit floats carried as an opaque blob,
    /// so a byte-order upgrade turns each word round, as it does `PRT Info`
    /// user data; an empty blob (a mesh with no PRT) is left alone.
    #[test]
    fn mesh_pca_data_is_turned_round_word_by_word() {
        let schema = locate_definitions_root().join("haloreach_mcc").join("render_model.json");
        let mut tag = TagFile::new(&schema).expect("Reach render_model schema");
        let mut root = tag.root_mut();
        {
            let mut field = root
                .field_path_mut("render geometry/per_mesh_prt_data")
                .expect("per-mesh PRT block");
            let mut block = field.as_block_mut().expect("a block");
            block.add_element();
            block.add_element();
            let mut element = block.element_mut(0).expect("the new element");
            // 1.0 and 2.0, big-endian.
            element
                .field_mut("mesh pca data")
                .expect("mesh pca data")
                .set(TagFieldData::Data(vec![0x3F, 0x80, 0, 0, 0x40, 0, 0, 0]))
                .expect("a blob");
        }
        let mut counts = UserDataSwaps::default();
        swap_user_data_in(&mut root, &mut counts);
        assert_eq!((counts.swapped, counts.left_big_endian), (1, 0));
        let view = root.as_ref();
        let block = view
            .field_path("render geometry/per_mesh_prt_data")
            .and_then(|field| field.as_block())
            .expect("per-mesh PRT block");
        let bytes = block
            .element(0)
            .and_then(|element| element.field("mesh pca data"))
            .and_then(|field| field.as_data().map(<[u8]>::to_vec))
            .expect("the blob");
        assert_eq!(bytes, [0, 0, 0x80, 0x3F, 0, 0, 0, 0x40]);
    }

    #[test]
    fn a_bsp_forgives_neither_its_structure_resource_nor_a_geometry_resource_here() {
        for kept in [
            "resource interface/tag_resources",
            "resource interface/cache_file_resources",
            "render geometry/api resource",
            "decorator instance buffer/api resource",
            "preplaced decal geometry/api resource",
        ] {
            assert!(!bsp_payload_lives_outside_the_tag(kept), "{kept} was forgiven");
        }
        assert!(bsp_payload_lives_outside_the_tag("some other payload/resource"));
    }

    #[test]
    fn a_walk_path_and_a_written_one_compare_by_clean_key() {
        assert_eq!(clean_path_key("Render Geometry/API Resource"), "render geometry/api resource");
        assert_eq!(
            clean_path_key("tag resource groups[3]/tag_resource"),
            clean_path_key("tag resource groups/tag_resource")
        );
    }

    /// A Reach bitmap schema tag with one image described in `block`.
    fn bitmap_with_image(block: &str, format: crate::bitmap::BitmapFormat) -> TagFile {
        let schema = locate_definitions_root().join("haloreach_mcc").join("bitmap.json");
        let mut tag = TagFile::new(&schema).expect("Reach bitmap schema");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut(block).expect("image block");
            let mut images = field.as_block_mut().expect("a block");
            let at = images.add_element();
            let mut image = images.element_mut(at).expect("the new image");
            set_int_field(&mut image, "width", 4);
            set_int_field(&mut image, "height", 4);
            set_enum_option(&mut image, "format", format);
        }
        tag
    }

    /// A tag that carries only the 360 mirror is given its PC block from that
    /// mirror, so the formats the pixel pass promotes from are the mirror's,
    /// not the nothing an empty PC block holds. `dxt5a` is one the pass has to
    /// promote, and with no format it would have been packed as the 360 stored it.
    #[test]
    fn a_mirror_only_bitmap_is_promoted_from_the_formats_its_mirror_describes() {
        use crate::bitmap::BitmapFormat;
        let source = bitmap_with_image("xenon bitmaps", BitmapFormat::Dxt5a);
        let schema = locate_definitions_root().join("haloreach_mcc").join("bitmap.json");
        let target = TagFile::new(&schema).expect("Reach bitmap schema");
        let formats = image_formats_after_describing(&source, &target);
        assert_eq!(formats, [Some(BitmapFormat::Dxt5a)]);
        assert_eq!(promote_unshipped_format(BitmapFormat::Dxt5a), BitmapFormat::A8r8g8b8);

        // Where the target has its own PC block, that block is believed.
        let target = bitmap_with_image("bitmaps", BitmapFormat::A8y8);
        assert_eq!(image_formats_after_describing(&source, &target), [Some(BitmapFormat::A8y8)]);
    }

    /// A blob that happens to look like a curve -- a transition type byte,
    /// a zero compact size and enough trailing bytes -- in a field that does
    /// not hold one must come through the curve swap untouched.
    #[test]
    fn a_pixel_blob_that_looks_like_a_curve_survives_the_curve_swap() {
        let schema = locate_definitions_root().join("haloreach_mcc").join("bitmap.json");
        let mut tag = TagFile::new(&schema).expect("Reach bitmap schema");
        let mut blob = vec![0x5Au8; 64];
        blob[0] = 2;
        blob[28..32].fill(0);
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("processed pixel data").expect("pixel data field");
            field.set(TagFieldData::Data(blob.clone())).expect("set pixels");
        }
        let mut swapped = 0;
        swap_curves_in(&mut tag.root_mut(), &mut swapped);
        assert_eq!(swapped, 0);
        assert_eq!(
            tag.root().field("processed pixel data").and_then(|f| f.as_data()),
            Some(blob.as_slice())
        );
    }
}
