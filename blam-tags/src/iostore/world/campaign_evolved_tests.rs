//! Campaign Evolved's whole-mount readers: the pure tests (moved from
//! Baboon's model_preview/campaign_evolved/tests; the tests over a real
//! install stay in Baboon, which mounts it).

use super::mesh_sync_index::files_key;
use super::packages::{CevMount, cev_package_location};
use crate::tag_file_backends::tag_files_iostore::{ContainerPackageIndex, container_package_name};

/// A package resolves by its exact name to the last-mounted copy: a mod's
/// mesh over the game's, never a plugin's same-named file, and packages
/// outside `/Game/` resolve too. Names come from the same derivation the
/// mount uses, so this is the lookup the preview and the export make.
#[test]
fn a_package_resolves_to_the_mod_copy_and_never_to_a_plugins_namesake() {
    let mut packages = ContainerPackageIndex::default();
    let mounted = [
        (0, "Meteorite/Content/A/SK_Foo.uasset"),
        (1, "Meteorite/Plugins/P/Content/A/SK_Foo.uasset"),
        (2, "Meteorite/Content/A/SK_Foo.uasset"),
        (2, "Meteorite/Plugins/MetaHuman/Content/Heads/SK_Head.uasset"),
    ];
    for (container, path) in mounted {
        let name = container_package_name(path).expect("a package path");
        packages.insert(name, container, path.to_owned());
    }
    let (container, _) =
        cev_package_location(&packages, "/Game/A/SK_Foo").expect("the game's mesh resolves");
    assert_eq!(container, 2, "the mod mounted last and wins");
    let plugin = container_package_name("Meteorite/Plugins/P/Content/A/SK_Foo.uasset")
        .expect("a plugin package path");
    assert_eq!(
        cev_package_location(&packages, &plugin).map(|(c, _)| c),
        Ok(1),
        "the plugin's copy is its own package"
    );
    let head = container_package_name(
        "Meteorite/Plugins/MetaHuman/Content/Heads/SK_Head.uasset",
    )
    .expect("a plugin package path");
    assert!(
        cev_package_location(&packages, &head).is_ok(),
        "a package outside /Game/ resolves"
    );
    assert!(cev_package_location(&packages, "/Game/Nope").is_err());
}

/// A container set whose files changed replaces its cached index rather
/// than keeping the old one beside it, and a build that fails caches nothing.
#[test]
fn a_changed_container_set_replaces_its_cached_index() {
    let mut cache: super::mesh_sync_index::CevSetCache<u32> = Default::default();
    cache.put("a.utoc".into(), "a.utoc@1@1".into(), std::sync::Arc::new(1));
    assert_eq!(cache.get("a.utoc", "a.utoc@1@1").as_deref(), Some(&1));
    assert_eq!(cache.get("a.utoc", "a.utoc@2@2"), None, "a new stamp is a miss");
    cache.put("a.utoc".into(), "a.utoc@2@2".into(), std::sync::Arc::new(2));
    assert_eq!(cache.len(), 1, "the old index is let go");
    assert_eq!(cache.get("a.utoc", "a.utoc@2@2").as_deref(), Some(&2));

    let cache = std::sync::Mutex::new(super::mesh_sync_index::CevSetCache::<u32>::default());
    let failed = super::mesh_sync_index::cev_cached_for_set(&cache, &[], || Err::<u32, _>("no table"));
    assert_eq!(failed, Err("no table"));
    let built = super::mesh_sync_index::cev_cached_for_set(&cache, &[], || Ok::<_, &str>(7));
    assert_eq!(built.as_deref(), Ok(&7), "the failure was not cached");
}

/// A rewritten container (a game update) keys a new set, so its indices
/// are built afresh rather than reused.
#[test]
fn a_rewritten_container_keys_a_new_set() {
    let path = std::env::temp_dir().join(format!("baboon-utoc-key-{}", std::process::id()));
    std::fs::write(&path, b"before").unwrap();
    let before = files_key(std::iter::once(path.as_path()));
    assert_eq!(
        before,
        files_key(std::iter::once(path.as_path())),
        "an unchanged file keys the same"
    );
    std::fs::write(&path, b"after the update").unwrap();
    let after = files_key(std::iter::once(path.as_path()));
    std::fs::remove_file(&path).ok();
    assert_ne!(before, after);
}

/// A region with two permutations loads both, though a variant names only
/// the likelier: the variants pick what shows, not what is loaded.
#[test]
fn every_meshsync_permutation_is_loaded_not_only_the_likeliest() {
    use crate::iostore::object::unversioned::{MeshSyncRegions, Permutation, Region};
    let permutation = |name: &str| Permutation {
        name: name.to_owned(),
        skeletal_meshes: Vec::new(),
        static_meshes: Vec::new(),
    };
    let regions = MeshSyncRegions {
        regions: vec![Region {
            name: "Head".to_owned(),
            permutations: vec![permutation("Base"), permutation("Damaged")],
        }],
        ..Default::default()
    };
    let loaded = super::model_meshes::meshsync_permutations(&regions);
    assert!(loaded.contains(&("head".to_owned(), "base".to_owned())));
    assert!(loaded.contains(&("head".to_owned(), "damaged".to_owned())));
}

/// Every path names a material the way the mesh-sync path does: without its
/// `MI_`/`M_` prefix, overrides applied by slot name.
#[test]
fn material_names_are_prefix_stripped_on_every_path() {
    let defaults = ["MI_Elite_Body".to_owned(), "M_Glass".to_owned(), "Plain".to_owned()];
    assert_eq!(
        super::model_meshes::cev_effective_materials(&defaults, &[]),
        ["Elite_Body", "Glass", "Plain"]
    );
    assert_eq!(
        super::model_meshes::cev_effective_materials(&defaults, &[("MI_Elite_Body".to_owned(), "MIP_Elite_Gold".to_owned())]),
        ["Elite_Gold", "Glass", "Plain"]
    );
}

/// A mesh that cannot be read says which package and why (blam-sim's
/// `models_campaign_evolved` turns it into the note the preview and the export show).
#[test]
fn an_unreadable_mesh_is_named_with_its_reason() {
    let mut packages = ContainerPackageIndex::default();
    packages.insert("/game/a/sk_gone".to_owned(), 3, "Meteorite/Content/A/SK_Gone.uasset".to_owned());
    let mount = CevMount {
        containers: &[],
        packages: &packages,
    };
    let unmounted = super::packages::cev_read_uasset_by_package(mount, "/Game/A/SK_Gone")
        .expect_err("its container is not mounted");
    assert!(unmounted.contains("/Game/A/SK_Gone"), "{unmounted}");
    let missing = super::packages::cev_read_bulk_by_package(mount, "/Game/A/SK_Missing")
        .expect_err("no container provides it");
    assert!(missing.contains("/Game/A/SK_Missing"), "{missing}");
}

#[test]
fn a_model_key_cuts_at_the_tags_folder_not_a_folder_ending_in_tags() {
    use super::model_meshes::cev_model_key;
    assert_eq!(
        cev_model_key("game/content/tags/objects/props/dogtags/dogtag-model"),
        "objects/props/dogtags/dogtag-model"
    );
    assert_eq!(cev_model_key("tags/objects/a/a-model"), "objects/a/a-model");
    assert_eq!(cev_model_key("objects/a/a-model"), "objects/a/a-model");
}

#[test]
fn the_actors_for_a_model_come_sorted_and_once_whatever_the_index_order() {
    use super::mesh_sync_index::{ActorRef, CevMeshSyncIndex};
    let actor = |container, path: &str| ActorRef { container, path: path.to_owned() };
    let index = CevMeshSyncIndex {
        by_model: vec![
            ("mod/objects/a/a-model".to_owned(), vec![actor(1, "bp_b"), actor(0, "bp_z")]),
            ("objects/a/a-model".to_owned(), vec![actor(0, "bp_a"), actor(1, "bp_b")]),
            ("objects/other-model".to_owned(), vec![actor(0, "bp_other")]),
        ],
    };
    let found: Vec<_> = index
        .actors_for("objects/a/a-model")
        .into_iter()
        .map(|actor| (actor.container, actor.path.as_str()))
        .collect();
    assert_eq!(found, [(0, "bp_a"), (0, "bp_z"), (1, "bp_b")]);
}

#[test]
fn overrides_name_slots_by_their_default_material_even_when_they_swap() {
    let defaults = ["MI_A".to_owned(), "MI_B".to_owned()];
    let overrides = [
        ("MI_A".to_owned(), "MI_B".to_owned()),
        ("MI_B".to_owned(), "MI_C".to_owned()),
    ];
    assert_eq!(
        super::model_meshes::cev_effective_materials(&defaults, &overrides),
        ["B", "C"]
    );
}

#[test]
fn a_head_bone_is_named_by_a_whole_word_not_a_forehead() {
    use super::metahuman::names_the_head;
    assert!(names_the_head("Head"));
    assert!(names_the_head("helmet_head_socket"));
    assert!(!names_the_head("FACIAL_C_Forehead"));
    assert!(!names_the_head("FACIAL_L_HeadBack"));
}

#[test]
fn first_person_models_are_told_by_their_folders() {
    use super::mesh_sync_index::is_first_person_model;
    assert!(is_first_person_model("objects/characters/spartans_fp/spartans_fp-model"));
    assert!(is_first_person_model("objects/characters/fp_body/fp_body-model"));
    assert!(!is_first_person_model("objects/characters/spartans/spartans-model"));
}

/// A male character's folder leaves its female variants out, and a female
/// character's folder keeps its own meshes, which all carry the token.
#[test]
fn a_female_characters_own_meshes_are_not_dropped_as_variants() {
    use super::packages::cev_is_other_sex;
    assert!(cev_is_other_sex("sk_marine_female_torso_01.uasset", "marine"));
    assert!(!cev_is_other_sex("sk_marine_torso_01.uasset", "marine"));
    assert!(!cev_is_other_sex("sk_marine_female_torso_01.uasset", "marine_female"));
    assert!(!cev_is_other_sex("sk_crewman_female_anatomy.uasset", "crewman_female"));
}

/// A material's name loses its one `MIP_`, `MI_` or `M_` prefix, as the
/// game's own material names have none; a head part keeps none either.
#[test]
fn a_material_name_loses_its_instance_prefix() {
    use super::model_meshes::strip_material_prefix;
    for (name, stripped) in [
        ("MIP_Elite_Gold", "Elite_Gold"),
        ("MI_Head_Skin", "Head_Skin"),
        ("M_Glass", "Glass"),
        ("Visor", "Visor"),
        // Only the first prefix goes: a name that carries another after it
        // keeps that.
        ("MI_M_Odd", "M_Odd"),
    ] {
        assert_eq!(strip_material_prefix(name), stripped, "{name}");
    }
}

/// The folder scan leaves out what is not a renderable piece: the skeleton's
/// bind mesh, proxies, cloth and damage states, collision and imposters.
#[test]
fn the_folder_scan_leaves_out_meshes_that_are_not_pieces() {
    use super::packages::cev_is_excluded;
    let excluded = |path: &str| {
        let base = path.rsplit('/').next().unwrap_or(path);
        cev_is_excluded(path, base)
    };
    for path in [
        "characters/marine/skeleton/sk_marine.uasset",
        "characters/marine/sk_marine_shield.uasset",
        "characters/marine/sk_marine_shadow.uasset",
        "characters/marine/sk_marine_animdynamics.uasset",
        "characters/marine/sk_marine_helmet_dmg.uasset",
        "characters/marine/sk_marine_collision.uasset",
        "characters/marine/sk_marine_imposter.uasset",
    ] {
        assert!(excluded(path), "{path}");
    }
    assert!(!excluded("characters/marine/sk_marine_torso_01.uasset"));
}

/// A variant's (region, perm) finds its mesh as the game names them: the
/// head's default is the anatomy mesh, a perm matches `sk_<character>_<perm>`
/// exactly, a multi-token perm the shortest stem ending in it, and a generic
/// single-token perm nothing else.
#[test]
fn a_variant_permutation_resolves_to_the_mesh_the_game_names() {
    use super::packages::cev_resolve_variant_stem;
    let stems: std::collections::BTreeMap<String, ()> = [
        "sk_marine_anatomy",
        "sk_marine_pilot",
        "sk_marine_torso_01",
        "sk_marine_heavy_torso_01",
        "sk_marine_helmet_default",
    ]
    .into_iter()
    .map(|stem| (stem.to_owned(), ()))
    .collect();
    let resolve = |region: &str, perm: &str| {
        cev_resolve_variant_stem(&stems, Some("sk_marine_anatomy"), "marine", region, perm)
    };
    assert_eq!(resolve("head", "default").as_deref(), Some("sk_marine_anatomy"));
    assert_eq!(resolve("body", "pilot").as_deref(), Some("sk_marine_pilot"));
    assert_eq!(resolve("body", "torso_01").as_deref(), Some("sk_marine_torso_01"));
    assert_eq!(resolve("helmet", "default"), None, "a generic perm matches only exactly");
    assert_eq!(resolve("body", "legs_02"), None);
    assert_eq!(
        cev_resolve_variant_stem(&stems, None, "marine", "head", "default"),
        None,
        "no anatomy mesh, no head"
    );
}

/// The head node is `head_m` or `head` when the rig has one, else the first
/// node naming a head, else `head_m`.
#[test]
fn the_head_node_is_found_by_name_with_head_m_as_the_fallback() {
    use super::metahuman::cev_head_node_name_in;
    let names = |list: &[&str]| list.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    for (nodes, head) in [
        (names(&["pelvis", "neck_01", "Head_M"]), "Head_M"),
        (names(&["pelvis", "head_end", "head"]), "head"),
        (names(&["pelvis", "b_Head01"]), "b_Head01"),
        (names(&["pelvis", "spine"]), "head_m"),
        (Vec::new(), "head_m"),
    ] {
        assert_eq!(cev_head_node_name_in(&nodes), head, "{nodes:?}");
    }
}

/// Merging actors' regions folds same-named regions and permutations
/// together (letter case aside) and keeps one copy of a mesh per package and
/// parent bone.
#[test]
fn merged_regions_fold_by_name_and_drop_repeated_meshes() {
    use crate::iostore::object::unversioned::{MeshRef, MeshSyncRegions, Permutation, Region};
    let mesh = |package: &str, bone: &str| MeshRef {
        package: package.to_owned(),
        asset: String::new(),
        class: String::new(),
        parent_bone: bone.to_owned(),
        rel_transform: Default::default(),
        material_overrides: Vec::new(),
    };
    let regions = |region: &str, permutation: &str, meshes: Vec<MeshRef>| MeshSyncRegions {
        regions: vec![Region {
            name: region.to_owned(),
            permutations: vec![Permutation {
                name: permutation.to_owned(),
                skeletal_meshes: meshes,
                static_meshes: Vec::new(),
            }],
        }],
        ..Default::default()
    };
    let mut merged = MeshSyncRegions::default();
    super::model_meshes::cev_merge_regions(
        &mut merged,
        regions("Body", "Base", vec![mesh("/Game/SK_Body", "pelvis")]),
    );
    super::model_meshes::cev_merge_regions(
        &mut merged,
        regions(
            "body",
            "base",
            vec![mesh("/game/sk_body", "Pelvis"), mesh("/Game/SK_Body", "spine")],
        ),
    );
    super::model_meshes::cev_merge_regions(&mut merged, regions("Wings", "Base", Vec::new()));
    assert_eq!(merged.regions.len(), 2);
    assert_eq!(merged.regions[0].permutations.len(), 1);
    let bones: Vec<&str> = merged.regions[0].permutations[0]
        .skeletal_meshes
        .iter()
        .map(|m| m.parent_bone.as_str())
        .collect();
    assert_eq!(bones, ["pelvis", "spine"]);
}
