//! Tests of conversion routing: pair support, routes and the routed entry points.

use super::*;

/// Routes are shortest first, walk the chain, and never double back.
#[test]
fn routes_walk_the_generation_chain_shortest_first() {
    let routes = conversion_routes("halo2_mcc", "haloreach_mcc");
    assert_eq!(
        routes[0],
        vec!["halo2_mcc", "haloreach_mcc"],
        "the direct pair is always tried first, so a working conversion never detours"
    );
    assert_eq!(
        routes[1],
        vec!["halo2_mcc", "halo3_mcc", "haloreach_mcc"],
        "one intermediate before two"
    );
    // Every route is a walk along the chain in travel order, and stays
    // between the endpoints.
    let index = |game: &str| CONVERSION_CHAIN.iter().position(|e| *e == game).unwrap();
    for route in &routes {
        let positions: Vec<usize> = route.iter().map(|game| index(game)).collect();
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "{route:?} doubles back"
        );
        assert!(
            positions.iter().all(|p| *p >= index("halo2_mcc") && *p <= index("haloreach_mcc")),
            "{route:?} leaves the span between its endpoints"
        );
    }

    // Backwards routes travel backwards.
    let down = conversion_routes("halo4_mcc", "halo2_mcc");
    assert_eq!(down[0], vec!["halo4_mcc", "halo2_mcc"]);
    assert!(
        down.iter().any(|route| route
            == &vec![
                "halo4_mcc".to_owned(),
                "haloreach_mcc".to_owned(),
                "halo3_mcc".to_owned(),
                "halo2_mcc".to_owned()
            ]),
        "{down:?}"
    );

    // Adjacent profiles have nothing to route through.
    assert_eq!(
        conversion_routes("halo3_mcc", "halo3odst_mcc"),
        vec![vec!["halo3_mcc", "halo3odst_mcc"]]
    );

    // Campaign Evolved has exactly one partner and is never a waypoint.
    assert_eq!(
        conversion_routes(CAMPAIGN_EVOLVED_GAME, CAMPAIGN_EVOLVED_PARENT),
        vec![vec![CAMPAIGN_EVOLVED_GAME, CAMPAIGN_EVOLVED_PARENT]]
    );
    assert!(
        conversion_routes("halo3_mcc", CAMPAIGN_EVOLVED_GAME).is_empty(),
        "Halo 3 must not reach Campaign Evolved by way of Reach"
    );
    assert!(
        conversion_routes("haloce_mcc", "halo2amp_mcc")
            .iter()
            .all(|route| !route.iter().any(|game| game == CAMPAIGN_EVOLVED_GAME))
    );
}

/// A bitmap Halo 2 cannot hand to Reach directly arrives by way of Halo 3.
///
/// This is the case the routing exists for, and it is a real refusal rather
/// than a contrived one: pixel data carried straight from Halo 2 crashed the
/// Reach mod tools, so the catalog refuses the pair by name. (Reach still
/// declares `pixels offset`, as Halo 3 does; the refusal rests on that crash,
/// not on a missing field.) Halo 3 to Reach works, so the tag gets there in
/// two hops.
#[test]
fn a_halo_2_bitmap_reaches_reach_through_halo_3() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo2_mcc/bitmap.json")).unwrap();

    let direct = analyze(
        &source,
        "halo2_mcc",
        "haloreach_mcc",
        &definitions,
        None,
        &ConversionOptions::default(),
    );
    let Err(refusal) = direct else {
        panic!("the direct pair should be refused by the catalog");
    };
    assert!(
        refusal.to_ascii_lowercase().contains("halo 3")
            || refusal.to_ascii_lowercase().contains("halo3"),
        "the refusal should already name the way round: {refusal}"
    );

    let routed = analyze_routed(
        &source,
        "halo2_mcc",
        "haloreach_mcc",
        &definitions,
        &(),
        &ConversionOptions::default(),
    )
    .expect("routing through Halo 3 carries it");
    assert_eq!(
        routed.route,
        vec!["halo2_mcc", "halo3_mcc", "haloreach_mcc"],
        "and it records how it got there"
    );
    assert_eq!(routed.target_extension, "bitmap");
    // The tag that comes out is a real Reach tag: it writes, and it reopens.
    let bytes = routed.tag.write_to_bytes().unwrap();
    let reopened = TagFile::read_from_bytes(&bytes).unwrap();
    assert_eq!(reopened.header.group_tag, u32::from_be_bytes(*b"bitm"));
}

/// A direct conversion is left exactly as it was — no route, no detour.
#[test]
fn a_direct_conversion_is_not_routed() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    let draft = analyze_routed(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        &(),
        &ConversionOptions::default(),
    )
    .unwrap();
    assert!(
        draft.route.is_empty(),
        "a pair that works directly must not report a route: {:?}",
        draft.route
    );
}

#[test]
fn a_byte_order_upgrade_is_not_refused_by_the_routed_entry_point() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    source.endian = Endian::Be;
    let direct = analyze_conversion(&source, "halo3_mcc", "halo3_mcc", &definitions, None);
    let routed = analyze_routed(&source, "halo3_mcc", "halo3_mcc", &definitions, &(), &ConversionOptions::default());
    if let Err(error) = &routed {
        assert_ne!(error, &unsupported_pair_message("halo3_mcc", "halo3_mcc"));
    }
    assert_eq!(direct.is_ok(), routed.is_ok(), "{:?}", routed.err());
}

/// A pair with no route at all is refused with what to do instead,
/// before any route is tried.
#[test]
fn a_pair_with_no_route_says_what_to_do_instead() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    // Campaign Evolved pairs only with Reach, so this has no route at all.
    let Err(error) = analyze_routed(
        &source,
        "halo3_mcc",
        CAMPAIGN_EVOLVED_GAME,
        &definitions,
        &(),
        &ConversionOptions::default(),
    ) else {
        panic!("Halo 3 cannot reach Campaign Evolved");
    };
    // The whole sentence, not just the parent's name: every Campaign
    // Evolved refusal names Reach in its preamble, so only the tail tells
    // whether the second hop points at the target.
    assert_eq!(error, unsupported_pair_message("halo3_mcc", CAMPAIGN_EVOLVED_GAME));
    assert!(error.ends_with("then to Campaign Evolved."), "{error}");
}

/// Campaign Evolved pairs only with Halo Reach, and says so rather than
/// quietly offering a conversion nobody reviewed.
#[test]
fn campaign_evolved_converts_only_with_reach() {
    assert!(conversion_pair_supported("haloreach_mcc", CAMPAIGN_EVOLVED_GAME));
    assert!(conversion_pair_supported(CAMPAIGN_EVOLVED_GAME, "haloreach_mcc"));
    for other in ["halo3_mcc", "halo3odst_mcc", "halo4_mcc", "halo2amp_mcc"] {
        assert!(
            !conversion_pair_supported(other, CAMPAIGN_EVOLVED_GAME),
            "{other} must not convert straight into Campaign Evolved",
        );
        assert!(!conversion_pair_supported(CAMPAIGN_EVOLVED_GAME, other));
    }
    assert!(!conversion_pair_supported(CAMPAIGN_EVOLVED_GAME, CAMPAIGN_EVOLVED_GAME));

    // The refusal has to say what to do instead, or it is a dead end.
    let message = unsupported_pair_message("halo3_mcc", CAMPAIGN_EVOLVED_GAME);
    assert!(message.contains("haloreach_mcc"), "{message}");
    // The second hop ends at the target, not back at the source.
    assert!(message.ends_with("then to Campaign Evolved."), "{message}");
    let message = unsupported_pair_message(CAMPAIGN_EVOLVED_GAME, "halo3_mcc");
    assert!(message.ends_with("then to halo3_mcc."), "{message}");

    // The five MCC profiles are untouched.
    assert!(conversion_pair_supported("halo3_mcc", "haloreach_mcc"));
    assert!(conversion_pair_supported("halo4_mcc", "halo2amp_mcc"));
}
