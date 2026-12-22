//! An object's own features when it is opened (Ares `objects/objects.cpp`,
//! `object_new`'s attachments and widgets): what hangs on it, read as an
//! attached object's are, and what only the opened object brings.

use crate::models::models::{LoadedObject, LoadedRenderModel};
use crate::tag_files::object_load::load_guard::{feature, feature_into};
use blam_tags::game::GameId;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::models::render_models::expand_preview_bounds_local;
use crate::objects::object_markers::{MarkerFrame, own_marker_frame_on};
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::game::game_rules::LoadRules;
use crate::models::render_models_merge::{AttachedVariant, merge_attached};
use crate::objects::object_functions::{change_colors_for, read_change_colors};
use crate::animations::animation_ik::weapon::attached_marker_frame;
use crate::tag_files::tag_fields::{elements, has_flag};
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use blam_tags::math::real_math::{BoundingSphere, length, minus};
use std::borrow::Borrow;
use std::sync::Arc;

/// What an object's load reads through: the load's [`TagLoader`], the kit's
/// game's load rules, and the per-game readers of what an attached object
/// brings, which the host dispatches by game while some games' readers are
/// still its own (Halo 3's and ODST's are [`read_h3_attached_features`](crate::objects::object_attachments::read_h3_attached_features),
/// Reach's [`read_reach_attached_features`](crate::objects::object_attachments_reach::read_reach_attached_features)).
pub trait ObjectReader: Borrow<TagLoader> {
    /// The kit's game's load rules.
    fn load_rules(&self) -> &LoadRules;

    /// An attached object's own features (`cx.object`, merged as
    /// `attached`), by its game's readers.
    fn read_attached_features<F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize)>(
        cx: &LoadCx<'_, F, Self>,
        attached: &LoadedRenderModel,
        preview: &mut LoadedRenderModel,
    );

    /// What a unit's `extension of parent` weapon, `cx`'s object, plays at the
    /// unit's markers, by the weapon's own generation.
    fn read_extension_weapon_features<F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize)>(
        cx: &LoadCx<'_, F, Self>,
        preview: &mut LoadedRenderModel,
    );
}

/// Where an opened object's own markers are placed: on their nodes' binds.
pub type OwnMarkerFrame<'a> = &'a dyn Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize);

/// What Halo 4's and Reach's own-object loads start from: the unit's markers
/// its IK sets and chains place (set on `preview`), then a copy of its
/// markers and `object_get_bounding_sphere`'s middle, as the leaves take it.
pub fn own_load_start(preview: &mut LoadedRenderModel) -> (Vec<RenderModelPreviewMarker>, [f32; 3]) {
    let own = |frame: &MarkerFrame| (frame.axes, frame.position);
    preview.gen3.ik_markers = crate::animations::animation_ik::solve::ik_markers(
        &preview.markers,
        crate::animations::animation_ik::solve::IkHolder::Unit,
        own,
        None,
    );
    (preview.markers.clone(), crate::camera::orbiting_camera::model_center(preview))
}

/// A Halo 3 or ODST object's own shield, lights, flares, light volumes,
/// particles, strips, screen effects, antennas, cloth, extension weapons and
/// leaves; `model` is its `.model`. Without Game Shaders, its cloth alone
/// ([`TagLoader::game_shaders`]). `extension_weapons` reads the unit's
/// `extension of parent` weapons at its markers, by each weapon's own game
/// (the host's object loader, which knows every game's readers).
pub fn read_h3_object_features<R>(
    reader: &R,
    model_tag: &TagFile,
    model: &TagFile,
    preview: &mut LoadedRenderModel,
    extension_weapons: impl FnOnce(&LoadCx<'_, OwnMarkerFrame<'_>, R>, &mut LoadedRenderModel),
) where
    R: Borrow<TagLoader> + ?Sized,
{
    let loader: &TagLoader = reader.borrow();
    // Its own markers carry their nodes' binds, which a `use parent position
    // but world orientation` effect part is laid out by: Halo 3's
    // `effect_get_node_matrix` (Ares `effects.cpp:6588`) puts the location's
    // node-local frame on the node's origin with no turn and scale 1.
    let nodes = preview.nodes.clone();
    let frame = |marker: &RenderModelPreviewMarker| own_marker_frame_on(marker, &nodes);
    let frame: OwnMarkerFrame<'_> = &frame;
    let markers = preview.markers.clone();
    let cx = LoadCx::own(reader, model_tag, &markers, &frame);
    // Kept first: the shared reader turns VISR on with it, as do the
    // extension weapons and any later attachment, whose screen effects read
    // VISR with the object's class.
    if loader.game_shaders() {
        preview.h3.vision_class = Some(crate::render::render_hud_camera_view_odst::vision_class(model_tag));
    }
    // What hangs on any Halo 3 object, read as an attached one is, under no
    // name and on owner 0 (WP16b-06). The game has no fixed order between an
    // object's own contrails and those its particles carry -- the transparency
    // renderer sorts by layer and depth (Ares `render_transparents.cpp`
    // 582-680) -- so the shared reader keeps creation order: own strips first.
    crate::objects::object_attachments::read_h3_attached_features(&cx, preview);
    // Without Game Shaders, its cloth alone, which the shared reader read.
    if !loader.game_shaders() {
        return;
    }
    // Its shield by the `.model` it opened with, which the shared reader
    // finds only through an object's `model` reference.
    preview.h3.shield = model
        .root()
        .read_tag_ref_path("shield impact parameter override")
        .filter(|path| !path.is_empty())
        .and_then(|path| crate::render::render_shield_reach::read_shield_settings(loader, &path));
    preview.h3.object_shields = vec![crate::render_methods::render_method_types::Gen3ObjectShield::read(
        0,
        model_tag.header.group_tag.to_be_bytes(),
        Some(model.root()),
        preview.h3.shield.clone(),
        crate::render_methods::render_method_types::Gen3BoundSphere::read(model_tag, &frame),
    )];
    extension_weapons(&cx, preview);
    // After the extension weapons, whose screen effects join the object's:
    // `screen_effect_sample` (ODST tag_test 0x14059A6D0) sums every live
    // screen effect at the camera whatever made it, and VISR and the suck
    // draw from that sum with settings from the globals. VISR is read for
    // every object whose globals have a vision mode (ODST's; Halo 3's have
    // none), as the View menu's VISR toggle turns it on without an effect.
    if preview.h3.vision.is_none() {
        preview.h3.vision =
            crate::render::render_hud_camera_view_odst::read_h3_vision(loader, model_tag).map(Arc::new);
    }
    if preview.gen3.screen_effects.iter().any(|effect| effect.sucks()) {
        preview.h3.motion_blur = crate::render::render_hud_camera_view_odst::read_h3_motion_blur(loader);
    }
    let middle = crate::camera::orbiting_camera::model_center(preview);
    let leaves = crate::effects::leaves_halo3::read_h3_leaves(loader, model_tag, &markers, middle);
    // Framed by a null model alone, the eye sits among the leaves and
    // one passing the lens fills the view.
    for corner in leaves.iter().flat_map(|system| system.emission_corners()) {
        expand_preview_bounds_local(&mut preview.bounds_min, &mut preview.bounds_max, corner);
    }
    preview.h3.leaves = leaves.into_iter().map(Arc::new).collect();
}

/// The tags of an object attached to another: the object's own, its
/// model's (built into the attached preview), the variant it is made as, and
/// the name its features take.
#[derive(Clone, Copy)]
pub struct AttachedTags<'a> {
    pub object: &'a TagFile,
    pub model: &'a TagFile,
    pub variant: &'a str,
    pub name: &'a str,
}

/// An attached object's lights and flares, then its geometry, into `preview`.
/// `tags.model` is the object's, built into `attached`, made as
/// `tags.variant`.
pub fn fold_attached<R: ObjectReader + ?Sized>(
    reader: &R,
    tags: AttachedTags<'_>,
    attached: LoadedRenderModel,
    parent: MarkerFrame,
    child: MarkerFrame,
    owner: u8,
    preview: &mut LoadedRenderModel,
) -> Option<AttachedObject> {
    let AttachedTags {
        object,
        model,
        variant,
        name,
    } = tags;
    let frame = |marker: &RenderModelPreviewMarker| {
        (
            attached_marker_frame(marker, &parent, &child),
            parent.node.max(0) as usize,
        )
    };
    let cx = LoadCx {
        reader,
        object,
        owner,
        markers: &attached.markers,
        frame: &frame,
        name: Some(name),
    };
    R::read_attached_features(&cx, &attached, preview);
    let takes_all = reader.load_rules().none_instance_takes_all;
    let chosen = AttachedVariant::read(model, variant, &attached.instances.names, takes_all);
    merge_attached(preview, attached, parent, child, owner, name, Some(&chosen));
    // Its functions and change colors are Game Shaders' alone
    // ([`TagLoader::game_shaders`]): without, it has none, as the opened
    // object has none.
    if !Borrow::<TagLoader>::borrow(reader).game_shaders() {
        return Some(AttachedObject {
            owner,
            functions: Default::default(),
            change_colors: change_colors_for(&Default::default(), variant),
        });
    }
    // Its geometry is already merged and drawn, so functions that do not
    // read leave it with none rather than calling it unattached.
    let functions =
        crate::objects::object_functions::read_object_functions(object, Some(model)).unwrap_or_default();
    // `object_set_initial_change_colors`: each object its own, from its own tag.
    let change_colors = change_colors_for(&read_change_colors(object), variant);
    Some(AttachedObject {
        owner,
        functions,
        change_colors,
    })
}

/// A unit's own `weapons` that are an `extension of parent` (vehicle and
/// turret guns): they have no model, and the marker lookup (H2 `sub_86F5B0`,
/// H3 `sub_180343CCC`, ODST `sub_140ABC7F0`) hands theirs to the unit, so
/// their effects play at the unit's markers. On a child object they take its
/// name, as its own effects do.
pub fn read_extension_weapons<
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: ObjectReader + ?Sized,
>(
    cx: &LoadCx<'_, F, R>,
    preview: &mut LoadedRenderModel,
) {
    let LoadCx { reader, object, .. } = *cx;
    let reader: &TagLoader = reader.borrow();
    let Some(holder) = crate::tag_files::tag_fields::object_block(object, "weapons") else {
        return;
    };
    for entry in elements(holder, "weapons") {
        let Some(path) = entry
            .read_tag_ref_path("weapon")
            .filter(|path| !path.is_empty())
        else {
            continue;
        };
        let Ok(weapon) = reader.load(&path, "weapon", *b"weap") else {
            continue;
        };
        let object = crate::tag_files::tag_fields::object_block(&weapon, "bounding radius");
        if !object.is_some_and(|object| has_flag(object, "flags", "extension of parent")) {
            continue;
        }
        let weapon_cx = LoadCx {
            object: &weapon,
            ..*cx
        };
        R::read_extension_weapon_features(&weapon_cx, preview);
    }
}

/// An object attached to the opened one, in any game from Halo 2 on: a held
/// weapon, or what one of its variants attaches.
#[derive(Debug, Clone)]
pub struct AttachedObject {
    /// What its materials carry as `object`.
    pub owner: u8,
    pub functions: crate::objects::object_functions::ObjectFunctions,
    pub change_colors: [[f32; 3]; 4],
}

/// A later object being loaded: the reader, the object's own tag, and the
/// `.model` it names (whose model the load has already read).
pub struct ObjectLoad<'a, R: ?Sized> {
    pub reader: &'a R,
    pub object: &'a TagFile,
    pub model: &'a TagFile,
}

/// What a loaded unit holds: the primary in its right hand, the secondary in
/// its left, and an earlier load's list of what it can hold, if any.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeldWeapons<'a> {
    pub primary: Option<&'a str>,
    pub secondary: Option<&'a str>,
    pub equippable: Option<&'a [crate::units::unit_animation::Equippable]>,
}

impl<R: ObjectReader + ?Sized> ObjectLoad<'_, R> {
    fn loader(&self) -> &TagLoader {
        self.reader.borrow()
    }

    /// The object's change colors, then its functions and its shield, each
    /// noted if its reader crashes. A simulated jeep also needs its function
    /// graph for engine sound when Game Shaders is off.
    pub fn read_colors_and_functions(&self, loaded: &mut LoadedObject, notes: &mut Vec<String>) {
        let Self { object, model, .. } = *self;
        let reader = self.loader();
        if reader.game_shaders() {
            loaded.change_colors = feature(notes, "its change colors", || read_change_colors(object));
        }
        if reader.game_shaders() || reader.game().is_some_and(|game| {
            (game == GameId::Halo2 && crate::objects::function_exports_halo2::Halo2JeepEngine::read(object).is_some())
                || crate::units::vehicle_type_human_jeep::JeepEngine::read(game, object).is_some()
        })
        {
            let functions =
                || crate::objects::object_functions::read_object_functions_for(reader.game(), object, Some(model));
            loaded.object_functions = feature(notes, "its functions", functions);
        }
        if !reader.game_shaders() {
            return;
        }
        // The shield, which a play of its shield effects runs
        // (`functions::shield`, confirmed per game in its MCC binaries).
        loaded.shield = match reader.game() {
            Some(GameId::Halo3 | GameId::Halo3Odst) => crate::objects::object_functions::read_halo3_shield_rules(model),
            Some(GameId::HaloReach | GameId::Halo4) => crate::objects::object_functions::read_reach_shield_rules(model),
            Some(GameId::Halo2) => crate::objects::object_functions::read_halo2_shield_rules(model),
            _ => None,
        };
        // Under the names the Effects card lists them by.
        if let Some(rules) = loaded.shield.as_mut() {
            let effects = crate::effects::effects::object_effects(reader, object);
            let listed: Vec<String> = effects.iter().map(|effect| effect.scale_by.clone()).collect();
            rules.adopt_names(&listed, |path| {
                effects.iter().find(|effect| effect.path.eq_ignore_ascii_case(path)).map(|effect| effect.scale_by.clone())
            });
        }
    }

    /// A Halo 3 or ODST object's change colors and functions, then its own
    /// features ([`read_h3_object_features`]), each noted if its reader
    /// crashes.
    pub fn read_h3_features(&self, loaded: &mut LoadedObject, notes: &mut Vec<String>) {
        self.read_colors_and_functions(loaded, notes);
        let preview = Arc::make_mut(&mut loaded.model);
        feature_into(notes, "its lights and effects", preview, |preview| {
            read_h3_object_features(self.reader, self.object, self.model, preview, |cx, preview| {
                read_extension_weapons(cx, preview)
            });
        });
    }

    /// What a biped holds: `held`'s primary in its right hand and secondary
    /// in its left, each noted if it will not attach. `variant` is the model
    /// variant the unit is made as, by name (the placement's or the
    /// preview's selection; `""`: its `default model variant`): its hand
    /// marker is found among the markers that variant shows
    /// (`units::unit_hand_markers`, the variant chosen by
    /// [`crate::models::models::choose_variant_index`]), the same variant
    /// and rule the sound plan finds a held weapon's hand by
    /// (`sound_scene::held_weapon_hand_markers`).
    pub fn attach_unit_weapons(&self, loaded: &mut LoadedObject, notes: &mut Vec<String>, held: &HeldWeapons<'_>, variant: &str) {
        let Self { reader, object, .. } = *self;
        let legacy_weapon_ik = reader.load_rules().legacy_weapon_ik;
        let is_biped = object.header.group_tag == u32::from_be_bytes(*b"bipd");
        let weapons = feature(notes, "the unit's weapons", || {
            is_biped.then(|| crate::units::units::unit_weapons(self.loader(), object, held.equippable))
        });
        if let Some(weapons) = weapons {
            let preview = Arc::make_mut(&mut loaded.model);
            let secondary = held.secondary;
            for (path, left, owner) in [(held.primary, false, 1), (secondary, true, 2)] {
                let Some(path) = path else {
                    continue;
                };
                // `unit_apply_ik` leaves two weapons in their own hands.
                let ik = (secondary.is_none() && legacy_weapon_ik).then_some(&weapons);
                let attach = |preview: &mut LoadedRenderModel| {
                    crate::units::units::attach_weapon(reader, object, variant, path, left, owner, ik, preview)
                };
                // Outer `None` is a crash, which `feature_into` has already
                // noted under the weapon's name: one note per failure.
                let what = format!("the weapon {path}");
                let attached = feature_into(notes, &what, preview, |preview| Some(attach(preview)));
                if let Some(attached) = attached {
                    if attached.is_none() {
                        notes.push(format!("the weapon {path} could not be attached"));
                    }
                    loaded.attached.extend(attached);
                }
            }
            loaded.weapons = Some(weapons);
        }
    }

    /// What the object's variants attach. A placed object (`variant_children`
    /// its placement's variant name) takes its variant's children alone, as
    /// the game makes them (`object_create_children`, H2 MCC Sapien
    /// 0x9CB360); with none, every variant's.
    pub fn attach_variant_children(
        &self,
        loaded: &mut LoadedObject,
        notes: &mut Vec<String>,
        variant_children: Option<&str>,
    ) {
        let only = variant_children.map(|wanted| {
            crate::models::models::placed_variant_index(&loaded.variants, wanted, loaded.default_variant.as_deref())
        });
        let preview = Arc::make_mut(&mut loaded.model);
        let variants = &mut loaded.variants;
        let attach = |preview: &mut LoadedRenderModel| {
            crate::models::models::attach_variant_objects(self.reader, self.model, variants, preview, only)
        };
        loaded.attached.extend(feature_into(notes, "the variants' children", preview, attach));
    }
}

/// How much wider an object's attached sphere is than its bounding sphere
/// (`k_object_bounding_sphere_motion_distance`, Ares `objects.cpp:643`).
pub const OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE: f32 = 0.1;

/// The sphere the game lists and locates an object by
/// (`object_compute_bounding_sphere`, Ares `objects.cpp:9586`, and
/// `object_compute_bounding_sphere_recursive` `:9663`): its bounding sphere
/// grown to hold each of its `descendants`' about the same centre, then
/// wider by [`OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE`].
pub fn object_attached_sphere(root: &BoundingSphere, descendants: impl IntoIterator<Item = BoundingSphere>) -> BoundingSphere {
    let radius = descendants
        .into_iter()
        .fold(root.radius, |radius, child| radius.max(length(minus(child.center, root.center)) + child.radius));
    BoundingSphere { center: root.center, radius: radius + OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE }
}

/// How far off a surface's plane [`sphere_contact_cluster`] looks for the
/// leaf beside it.
pub const SURFACE_LEAF_OFFSET: f32 = 1.0e-3;

/// `object_placement_find_initial_location` (H3 MCC Sapien `0x14095ECE0`):
/// in each active BSP in index order, the first structure surface a sphere
/// about `centre` of `radius` touches (`collision_bsp_test_sphere` with flags
/// 5, early out and test geometry: `surfaces_in_sphere`'s first, the
/// same walk), and the cluster of the leaf the walk found it in
/// (`surface_leaf_indices[0]`, `scenario_location_from_leaf`). The first BSP
/// with a surface decides.
///
/// Where a placed object is first found (CANNON, fix round 16): Avalanche's
/// man cannon cores (`machines[0]` to `[3]`, `avalanche_man_cannon_01`)
/// have their bounding sphere's centre under the ground, in no cluster, and
/// so does the centre raised by the reconnect's soft-surface retry; this
/// sphere test finds the ground the cannon stands in.
///
/// The leaf is taken as the one holding the surface's centre just off its
/// plane, the back side first (the walk descends a straddled plane's back
/// child first), since a leaf lists the surfaces on its own boundary.
pub fn sphere_contact_cluster(
    collision: &crate::physics::collisions::LevelCollision,
    active: crate::scenario::scenario_constants::BspMask,
    centre: [f32; 3],
    radius: f32,
) -> Option<crate::structures::structure_bsp_constants::ClusterReference> {
    let structures = collision.bsps.iter().filter(|bsp| active.contains(bsp.index)).map(|bsp| (bsp.index, &bsp.structure, bsp.leaf_clusters.as_slice()));
    structure_contact_cluster(structures, centre, radius)
}

/// [`sphere_contact_cluster`] over `structures`: each active BSP's index,
/// collision and per-leaf clusters, in index order.
pub fn structure_contact_cluster<'a>(
    mut structures: impl Iterator<Item = (crate::scenario::scenario_constants::BspIndex, &'a crate::physics::collision_bsp::CollisionBspModel, &'a [u16])>,
    centre: [f32; 3],
    radius: f32,
) -> Option<crate::structures::structure_bsp_constants::ClusterReference> {
    use crate::structures::cluster_partitions::engine_point;
    let c = engine_point(centre);
    let (bsp, model, leaf_clusters, surface) =
        structures.find_map(|(bsp, model, leaf_clusters)| Some((bsp, model, leaf_clusters, *model.surfaces_in_sphere(c, radius).first()?)))?;
    let polygon = model.surface_polygon(surface);
    let plane = model.planes.get(model.surfaces.get(surface as usize)?.plane_index() as usize)?;
    if polygon.is_empty() {
        return None;
    }
    let n = polygon.len() as f32;
    let middle = polygon.iter().fold([0.0f32; 3], |m, p| [m[0] + p.x / n, m[1] + p.y / n, m[2] + p.z / n]);
    let leaf = [-SURFACE_LEAF_OFFSET, SURFACE_LEAF_OFFSET].into_iter().find_map(|t| {
        model.bsp3d_test_point(engine_point([middle[0] + plane.i * t, middle[1] + plane.j * t, middle[2] + plane.k * t]))
    })?;
    let cluster = leaf_clusters.get(leaf as usize).copied().filter(|&c| c != crate::physics::collisions::NO_CLUSTER)?;
    Some(crate::structures::structure_bsp_constants::ClusterReference { bsp, cluster })
}
