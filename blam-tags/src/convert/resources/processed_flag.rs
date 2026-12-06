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
            .set(TagFieldData::LongFlags { value: u32::MAX, names: Vec::new() })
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
            !1,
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
