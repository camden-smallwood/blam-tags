//! Assembling new and overriding tag packages for an override container from a donor wrapper.

use crate::iostore::{CHUNK_TYPE_BULK_DATA, IoStoreArchive, IoStoreError, Result};
use crate::iostore::container::header::{StoreEntry};
use crate::iostore::package::imports::ImportTarget;
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::package::ue_types::FPackageObjectIndex;
use crate::iostore::package::zen::FZenPackageHeader;
use super::{CHUNK_TYPE_EXPORT_BUNDLE_DATA, make_chunk_id};
use super::in_place::duplicate::valid_package_path;
use super::in_place::rename::set_sole_bulk_serial_size;
use super::override_writer::{OverrideContainerWriter, patch_uasset_serial_size};

/// A brand-new tag package to add to an override container: a donor `.uasset`
/// to take the package structure from, the new tag `.ubulk` bytes, the target UE
/// package path (`/Game/Tags/<rel>-<group>`), and an optional old→new package
/// redirect for renames.
pub struct NewPackage<'a> {
    /// Any shipped tag's `.uasset`, for its package *structure* only.
    ///
    /// It does not have to be of the destination group. Everything group-shaped
    /// -- the wrapper class, its CDO, the script imports naming them, and the
    /// flag pair -- is derived from `new_package_path`, because the game ships
    /// no tag at all for 38 of the 139 defined groups and those could otherwise
    /// never be created.
    ///
    /// A donor of another group must carry no properties of its own: they are
    /// positional against the donor class's schema and would name different
    /// properties under the destination's. The 47 bare groups all qualify.
    pub template_uasset: &'a [u8],
    pub tag_bytes: &'a [u8],
    pub new_package_path: &'a str,
    pub redirect_from: Option<&'a str>,
    /// What the new tag's `AssetReference` should point at.
    ///
    /// `None` leaves it unset, which is the right default and a change from
    /// what cloning did. The template is a *donor* -- some other tag of the same
    /// group -- and copying its export payload verbatim made a new biped
    /// silently present as whichever biped supplied the template, with that
    /// tag's dependency list attached. Nothing said so.
    ///
    /// Applies to [`WrapperOrigin::Template`] only: a copy keeps its original's
    /// binding, and asking for another is refused.
    pub asset_reference: Option<ImportTarget>,
    /// What the donor is *to* this tag, which decides whether its bindings are
    /// the new tag's bindings. See [`WrapperOrigin`].
    pub origin: WrapperOrigin,
}

/// What a donor `.uasset` is to the new tag being written.
///
/// The two differ in one thing that matters: whether the donor's own bindings
/// -- `AssetReference`, `CookedAssetsReferencedByTag`, and anything else naming
/// another package -- say something true about the tag being created.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum WrapperOrigin {
    /// An unrelated tag, supplying package structure only. Its bindings belong
    /// to it, not to the group, so a clone that kept them would present as the
    /// donor and declare the donor's dependencies. They are stripped.
    #[default]
    Template,
    /// The tag being copied. Its bindings *are* the copy's bindings: a
    /// duplicate of a biped presents as the same Blueprint and depends on the
    /// same assets, so the wrapper carries over whole and only identity
    /// changes.
    ///
    /// This is also the only way a copy of a `model` can work. Stripping
    /// rebuilds the import map from the script slots alone, which orphans
    /// `ModelRegionStringTable` -- a third property, on 364 shipped models,
    /// that names a package the two stripped ones never did.
    Copy,
}

/// Add one same-name override (edited tag, plus the paired `.uasset` with its
/// bulk `SerialSize` patched to the new length) to an in-progress override
/// container writer.
///
/// The `.uasset` rides along even when the edit did not change the tag's length
/// and the patch is a no-op. It costs one small chunk, and it makes the mod
/// self-contained: in-place surgery on a container can only repoint chunks it
/// already has, so a mod that shipped the `.ubulk` alone could never be edited
/// again into a different length.
pub(super) fn add_override_to_writer(
    w: &mut OverrideContainerWriter,
    archive: &IoStoreArchive,
    ubulk_path: &str,
    new_bytes: &[u8],
    new_uasset: Option<&[u8]>,
) -> Result<()> {
    let ub_id = archive.chunk_id_for(ubulk_path)?;
    let old_len = archive.uncompressed_len(ubulk_path)?;
    let size_changed = new_bytes.len() as u64 != old_len;
    let ua_path = ubulk_path
        .strip_suffix(".ubulk")
        .map(|s| format!("{s}.uasset"))
        .ok_or(IoStoreError::Package("path is not a .ubulk"))?;
    if !archive.contains(&ua_path) {
        // Only fatal when something actually has to be written into it.
        if size_changed || new_uasset.is_some() {
            return Err(IoStoreError::Package(
                "size-changing edit but no paired .uasset to patch",
            ));
        }
    } else {
        let ua_id = archive.chunk_id_for(&ua_path)?;
        // A rebuilt wrapper replaces the shipped one outright. Its bulk-data
        // entry still declares the *original* tag length -- rebuilding changed
        // properties, not the payload it points at -- so the same patch applies
        // to either source.
        let mut ua = match new_uasset {
            Some(bytes) => bytes.to_vec(),
            None => archive.read(&ua_path)?,
        };
        match patch_uasset_serial_size(&mut ua, old_len, new_bytes.len() as u64) {
            Ok(()) => w.add_chunk(ua_id, ua),
            // A same-length edit needs nothing patched into the `.uasset`, so an
            // unrecognised one is not worth failing the export over -- but a
            // rebuilt wrapper still has to ship, or the edit is silently lost.
            Err(e) if size_changed => return Err(e),
            Err(_) => {
                if new_uasset.is_some() {
                    w.add_chunk(ua_id, ua);
                }
            }
        }
    }
    w.add_chunk(ub_id, new_bytes.to_vec());
    Ok(())
}

/// The export data after a parsed package's header.
///
/// `header_size` is the package's own word, read from container bytes, so a
/// header that claims more than the package holds is refused with `what`
/// rather than sliced into a panic.
pub(super) fn package_tail<'a>(header: &FZenPackageHeader, bytes: &'a [u8], what: &'static str) -> Result<&'a [u8]> {
    bytes
        .get(header.summary.header_size as usize..)
        .ok_or(IoStoreError::Package(what))
}

/// Add one brand-new tag package (retargeting the donor `.uasset` to
/// `new_package_path`'s identity and group, setting the `.ubulk` content, plus
/// an optional redirect) to an in-progress override container writer.
pub(super) fn add_new_package_to_writer(w: &mut OverrideContainerWriter, pkg: &NewPackage) -> Result<()> {
    use crate::iostore::package::imports::split_tag_package;
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION as HV, CE_TOC_VERSION};
    use crate::iostore::package::zen::FZenPackageHeader;
    let cv = CE_TOC_VERSION;

    // The new name is hashed into the package id and registered in the
    // container header, so it takes the same forms the duplicate path accepts,
    // and so does a redirect's source.
    if !valid_package_path(pkg.new_package_path) {
        return Err(IoStoreError::Package("a new tag package path is not a valid /Game/ package path"));
    }
    if pkg.redirect_from.is_some_and(|old| !valid_package_path(old)) {
        return Err(IoStoreError::Package("a new tag's redirect source is not a valid /Game/ package path"));
    }

    // Parse the template package and mutate its identity.
    let mut cur = std::io::Cursor::new(pkg.template_uasset);
    let mut hdr = FZenPackageHeader::deserialize(&mut cur, None, cv, HV, None)
        .map_err(|e| IoStoreError::package_because("failed to parse template .uasset", e))?;
    if hdr.export_map.is_empty() {
        return Err(IoStoreError::Package("template .uasset has no export"));
    }
    let export_data = package_tail(&hdr, pkg.template_uasset, "template .uasset header exceeds its bytes")?.to_vec();

    // A donor only supplies structure. Everything that makes the wrapper belong
    // to a *group* is derived from the destination path, so a tag can be created
    // in a group the game ships no instance of -- there are 38 such groups, and
    // before this they could not be created at all.
    let Some((_, group)) = split_tag_package(pkg.new_package_path) else {
        return Err(IoStoreError::Package(
            "a new tag package path must be /Game/Tags/<path>-<group>",
        ));
    };

    // A copy keeps its donor's wrapper whole. Sanitizing exists to stop a new
    // tag inheriting an unrelated donor's bindings; for a copy the donor *is*
    // the original, so the bindings are the copy's own and stripping them is
    // the bug, not the fix.
    if pkg.origin == WrapperOrigin::Copy {
        // A copy ships its donor's binding untouched, so a requested one would
        // be dropped without a word; failing beats that, as the cross-group
        // path decides too.
        if pkg.asset_reference.is_some() {
            return Err(IoStoreError::Package(
                "a copied tag keeps its original's AssetReference; asset_reference applies to templates only",
            ));
        }
        // Structural for a copy, but checked rather than assumed: a donor of
        // another group would leave a property block indexed against another
        // class, which decodes to plausible values instead of failing.
        let class_path = crate::iostore::package::imports::tag_wrapper_class_path(group);
        if hdr.export_map.first().map(|export| export.class_index)
            != Some(FPackageObjectIndex::create_script_import(&class_path))
        {
            return Err(IoStoreError::Package(
                "a copied wrapper must be of the tag's own group",
            ));
        }
        return finish_new_package(w, pkg, hdr, &export_data, group);
    }

    // Strip what belongs to the donor rather than to the new tag, and set the
    // caller's binding if they gave one. Falls back to the verbatim copy only
    // when the wrapper carries nothing to strip.
    // On a scratch copy: the sanitizer rewrites import slots before it touches
    // the payload, so a mid-way bail that fell back to the verbatim export would
    // ship a header describing imports the payload no longer matches.
    let mut sanitized_hdr = hdr.clone();
    let sanitized = sanitize_donated_export(&mut sanitized_hdr, &export_data, pkg);
    // Decided by the class check itself: a same-group donor with nothing to
    // strip is still a same-group donor.
    let donor_was_same_group = !matches!(sanitized, Err(SanitizeSkip::OtherGroup));
    let export_data = match sanitized {
        Ok(bytes) => {
            hdr = sanitized_hdr;
            bytes
        }
        Err(SanitizeSkip::NothingToStrip | SanitizeSkip::OtherGroup) => export_data,
        Err(SanitizeSkip::Failed(e)) => return Err(e),
    };

    if !donor_was_same_group {
        // `sanitize_donated_export` decodes against the donor's own class, and
        // declines when that is not the destination group's. So a cross-group
        // donor arrives here unsanitized, and only an *empty* property block is
        // transferable: a present property is indexed against the donor class's
        // schema and would name a different property under the new class.
        //
        // Nothing shipped needs the general case -- every caller creating a tag
        // donates from one of the 47 bare groups -- so this is a guard, not a
        // limitation to work around.
        if !crate::iostore::object::export::export_block_is_empty(&export_data)
            .map_err(|e| IoStoreError::package_because("could not read a donated wrapper's property block", e))?
        {
            return Err(IoStoreError::Package(
                "a new tag needs a donor of its own group, or one whose wrapper carries no properties",
            ));
        }
        if pkg.asset_reference.is_some() {
            // Applying it would mean encoding against the destination class with
            // a block laid out for the donor's. Failing beats silently dropping
            // the binding the caller asked for.
            return Err(IoStoreError::Package(
                "a new tag's AssetReference needs a donor of its own group",
            ));
        }
    }
    finish_new_package(w, pkg, hdr, &export_data, group)
}

/// Retarget a prepared wrapper to the new tag's identity and group, and add it
/// to the writer.
///
/// Shared by both [`WrapperOrigin`] paths so identity is stamped by one piece of
/// code: a copy and a new tag differ only in what reaches here.
fn finish_new_package(
    w: &mut OverrideContainerWriter,
    pkg: &NewPackage,
    mut hdr: crate::iostore::package::zen::FZenPackageHeader,
    export_data: &[u8],
    group: &str,
) -> Result<()> {
    use crate::iostore::compat::CE_CONTAINER_HEADER_VERSION as HV;
    retarget_wrapper_to_group(&mut hdr, group)?;

    let new_obj = pkg
        .new_package_path
        .rsplit('/')
        .next()
        .unwrap_or(pkg.new_package_path);
    hdr.summary.name = hdr.name_map.store(pkg.new_package_path);
    let object_name = hdr.name_map.store(new_obj);
    let first_export = hdr
        .export_map
        .first_mut()
        .ok_or(IoStoreError::Package("the wrapper package has no export"))?;
    first_export.object_name = object_name;
    first_export.public_export_hash = crate::iostore::package::imports::public_export_hash(new_obj);
    // The tag body ships as the package's bulk chunk, so the wrapper has to
    // describe it, through the same check the duplicate and rename paths use.
    set_sole_bulk_serial_size(&mut hdr, pkg.tag_bytes.len() as i64)?;

    let mut store = StoreEntry::default();
    let mut buf = std::io::Cursor::new(Vec::new());
    hdr.serialize(&mut buf, &mut store, HV)
        .map_err(|e| IoStoreError::package_because("failed to serialize .uasset", e))?;
    let mut new_uasset = buf.into_inner();
    new_uasset.extend_from_slice(export_data);

    // Compute new chunk ids from the new package path.
    // A package id, which `FPackageId::from_name` computes; lookups by name
    // find the new package only if both sides hash it the same way.
    let new_pid = FPackageId::from_name(pkg.new_package_path).0;
    let uasset_id = make_chunk_id(new_pid, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA);
    let ubulk_id = make_chunk_id(new_pid, 0, CHUNK_TYPE_BULK_DATA);

    w.add_package(uasset_id, new_uasset, FPackageId(new_pid), store);
    w.add_chunk(ubulk_id, pkg.tag_bytes.to_vec());
    if let Some(old) = pkg.redirect_from {
        w.add_redirect(old, FPackageId(new_pid));
    }
    Ok(())
}

/// Point a wrapper at `group`'s tag-data-asset class.
///
/// Four things in a tag `.uasset` say which group it is -- the export's class
/// and its CDO, the script imports naming those two, and the flag pair -- and
/// all four are mechanically derivable from the group long name. Deriving them
/// is what lets any tag donate its structure to any other group; without it a
/// donor had to already be of the destination group, and the game ships no tag
/// at all for 38 of the 139 defined groups.
///
/// Identity (package name, object name, `public_export_hash`, bulk size) is the
/// caller's; this only handles what is group-shaped.
fn retarget_wrapper_to_group(hdr: &mut FZenPackageHeader, group: &str) -> Result<()> {
    use crate::iostore::package::imports::{
        read_import_slots, tag_package_flags, tag_wrapper_cdo_path, tag_wrapper_class_path,
        write_import_slots, ImportSlot, TAG_WRAPPER_MODULE_PATH,
    };

    let class = FPackageObjectIndex::create_script_import(&tag_wrapper_class_path(group));
    let cdo = FPackageObjectIndex::create_script_import(&tag_wrapper_cdo_path(group));
    let module = FPackageObjectIndex::create_script_import(TAG_WRAPPER_MODULE_PATH);
    let (object_flags, package_flags) = tag_package_flags(group);

    let export = hdr
        .export_map
        .first_mut()
        .ok_or(IoStoreError::Package("a tag wrapper has no export"))?;
    export.class_index = class;
    export.template_index = cdo;
    export.object_flags = object_flags;
    hdr.summary.package_flags = package_flags;

    // Rewritten in place rather than rebuilt: an export property names an import
    // by slot index, so reordering the map would silently re-point it. Every
    // shipped tag has exactly these three script imports, in this order.
    let mut slots = read_import_slots(hdr)
        .map_err(|e| IoStoreError::package_because("could not read a donated wrapper's import map", e))?;
    let mut retargeted = [class, cdo, module].into_iter();
    for slot in slots.iter_mut() {
        if let ImportSlot::Script(index) = slot {
            *index = retargeted.next().ok_or(IoStoreError::Package(
                "a donated wrapper has more than the three script imports a tag carries",
            ))?;
        }
    }
    if retargeted.next().is_some() {
        return Err(IoStoreError::Package(
            "a donated wrapper has fewer than the three script imports a tag carries",
        ));
    }
    write_import_slots(hdr, &slots)
        .map_err(|e| IoStoreError::package_because("could not rewrite a donated wrapper's import map", e))?;
    Ok(())
}

/// Why a donated export was left as-is.
enum SanitizeSkip {
    /// The wrapper declares nothing that could belong to the donor -- true for
    /// the 47 bare groups, where cloning was always correct.
    NothingToStrip,
    /// The donor's wrapper class is not the destination group's, so its block
    /// cannot be decoded against the new class at all.
    OtherGroup,
    Failed(IoStoreError),
}

/// Remove the donor tag's own bindings from a cloned wrapper, and apply the
/// caller's `AssetReference` if they supplied one.
///
/// `AssetReference` names the Blueprint the tag presents as, and
/// `CookedAssetsReferencedByTag` is the donor's dependency list. Both are
/// properties of the donor, not of the group, so a clone carries them into a
/// tag they say nothing true about.
///
/// `CookedAssetsReferencedByTag` is cleared rather than rebuilt. Deriving the
/// real set means walking the new tag's body for its references, which is a
/// larger job; an empty list is a shape 9,118 shipped tags already have, and
/// resolution is ultimately by name with a group-default fallback, so an absent
/// entry degrades rather than breaks. Rebuilding it properly is the follow-up.
fn sanitize_donated_export(
    hdr: &mut FZenPackageHeader,
    export_data: &[u8],
    pkg: &NewPackage<'_>,
) -> std::result::Result<Vec<u8>, SanitizeSkip> {
    use crate::iostore::object::export::{read_export, write_export};
    use crate::iostore::package::imports::{
        ImportSlot, read_import_slots, split_tag_package, tag_wrapper_class_path,
        write_import_slots,
    };
    use crate::iostore::object::usmap::Usmap;

    // Without a group the donor cannot be shown to match, so it takes the
    // cross-group path and its stricter checks.
    let Some((_, group)) = split_tag_package(pkg.new_package_path) else {
        return Err(SanitizeSkip::OtherGroup);
    };
    let class_path = tag_wrapper_class_path(group);
    // Verify against the template rather than trusting the name: a donor of a
    // different group would otherwise be decoded against the wrong schema, which
    // does not error -- it produces plausible values.
    let Some(export_entry) = hdr.export_map.first() else {
        return Err(SanitizeSkip::NothingToStrip);
    };
    if export_entry.class_index != FPackageObjectIndex::create_script_import(&class_path) {
        return Err(SanitizeSkip::OtherGroup);
    }
    // Re-encoding changes export 0's length and only its size is patched, so a
    // second export's offset would go stale, and an export 0 that does not
    // start the payload would be decoded from the wrong bytes.
    if hdr.export_map.len() != 1 || export_entry.cooked_serial_offset != 0 {
        return Err(SanitizeSkip::NothingToStrip);
    }
    let class = class_path
        .rsplit('.')
        .next()
        .unwrap_or(&class_path)
        .to_owned();

    let Some(usmap) = Usmap::meteorite_shared() else {
        return Err(SanitizeSkip::Failed(IoStoreError::Package(
            "the bundled .usmap could not be loaded to read the donated wrapper",
        )));
    };
    if usmap.get(&class).is_none() {
        return Err(SanitizeSkip::NothingToStrip);
    }

    let payload_len = export_entry.cooked_serial_size as usize;
    let Some(payload) = export_data.get(..payload_len) else {
        return Err(SanitizeSkip::NothingToStrip);
    };
    let trailing = export_data.get(payload_len..).unwrap_or_default().to_vec();

    let names = hdr.name_map.copy_raw_names();
    let mut export = read_export(payload, &names, usmap, &class, export_entry.object_flags)
        .map_err(|e| {
            SanitizeSkip::Failed(IoStoreError::package_because("could not read the donated wrapper", e))
        })?;
    let Some(block) = export.properties_mut() else {
        return Err(SanitizeSkip::NothingToStrip);
    };
    let had_donor_data =
        block.get("AssetReference").is_some() || block.get("CookedAssetsReferencedByTag").is_some();
    if !had_donor_data && pkg.asset_reference.is_none() {
        return Err(SanitizeSkip::NothingToStrip);
    }

    block
        .entries
        .retain(|e| &*e.name != "AssetReference" && &*e.name != "CookedAssetsReferencedByTag");

    // Every package import existed to serve one of those two properties, so with
    // both gone only the script imports (class, CDO, module) are still named.
    // Rebuilding from the surviving slots is what drops the donor's packages
    // from `imported_packages` too, rather than leaving them declared.
    let slots: Vec<ImportSlot> = read_import_slots(hdr)
        .map_err(|_| SanitizeSkip::NothingToStrip)?
        .into_iter()
        .filter(|slot| matches!(slot, ImportSlot::Script(_)))
        .collect();
    write_import_slots(hdr, &slots).map_err(|_| SanitizeSkip::NothingToStrip)?;

    if let Some(target) = pkg.asset_reference.clone() {
        // The export was checked to carry properties above.
        let Some(block) = export.properties_mut() else {
            return Err(SanitizeSkip::NothingToStrip);
        };
        // Re-inserted through the same path an edit uses, so the import slot and
        // the property index are produced by one piece of code.
        crate::iostore::object::edit::set_object_property(
            hdr,
            block,
            "AssetReference",
            target,
            &class,
            usmap,
        )
        .map_err(|e| {
            // A requested binding that cannot be applied must fail loudly. The
            // fallback path ships the donor's wrapper, which is the exact
            // outcome the caller asked to avoid.
            SanitizeSkip::Failed(IoStoreError::package_because(
                "could not set the requested AssetReference on a new tag",
                e,
            ))
        })?;
    }

    let mut out = write_export(&class, &export, usmap)
        .map_err(|e| SanitizeSkip::Failed(IoStoreError::package_because("re-encode donated wrapper", e)))?;
    hdr.export_map
        .first_mut()
        .ok_or(SanitizeSkip::NothingToStrip)?
        .cooked_serial_size = out.len() as u64;
    out.extend_from_slice(&trailing);
    // Any object reference still pointing into the import map is dangling,
    // since every package slot was dropped: it would name past the end of the
    // map or, worse, the slot the new AssetReference just took. Checked at any
    // depth and whether or not a reference was set; only that one is exempt.
    if let Some(block) = export.properties() {
        let mut dangling = false;
        for entry in &block.entries {
            if pkg.asset_reference.is_some() && &*entry.name == "AssetReference" {
                continue;
            }
            entry.value.visit_object_refs(&mut |index| dangling |= index < 0);
        }
        if dangling {
            return Err(SanitizeSkip::Failed(IoStoreError::Package(
                "a donated wrapper kept an import reference after sanitizing",
            )));
        }
    }
    Ok(out)
}
