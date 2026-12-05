//! Carrying an Xbox 360 build's structure and animation resources into the fields a loose tag keeps them in.

use super::*;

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
pub(in crate::convert) fn carry_structure_resources(
    source: &TagFile,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if source.header.group_tag != u32::from_be_bytes(*b"sbsp") {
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
    let forgiven = forgive_resources(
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
    context.report.tally_n(Tally::TransferredResource, forgiven);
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
/// All or nothing per tag for streams that will not turn round: one that
/// refuses (the four in a 2011 build whose sections claim bytes the blob does
/// not have) leaves the whole graph unconverted, with the reason. A member the
/// build kept no bytes for is not a refusal: it is emptied in place and
/// reported, so a graph missing some of its animations still converts.
pub(in crate::convert) fn carry_animation_resources(
    source: &TagFile,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if source.header.group_tag != u32::from_be_bytes(*b"jmad") {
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
        // One issue for every animation, counted per animation.
        context.report.record_truncated(
            "tag resource groups".to_owned(),
            format!(
                "{} animation(s) are present but empty, because the build kept no data \
                 for them, only their description ({named}). They keep their places so the \
                 rest are still found by theirs; nothing recovers what they held -- the \
                 tag cache holds what was resident when it was captured",
                animations_without_data.len(),
            ),
            animations_without_data.len(),
        );
    }

    let written_prefixes: Vec<String> = written_groups
        .iter()
        .map(|index| format!("tag resource groups[{index}]/"))
        .collect();
    let forgiven = forgive_resources(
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
    context.report.tally_n(Tally::TransferredResource, forgiven);
}
