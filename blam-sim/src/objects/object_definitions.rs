//! An object definition and its model as the level's objects use them:
//! the variants and their children, change colours, attachments, fade
//! distances, the lightmap shadow mode, a crate's physics, and the render
//! model's regions, markers and skeleton (Ares `objects/object_definitions`,
//! `models/models.cpp`; read once per tag by [`ObjectTables`]). Halo 3's
//! shape, which Reach and Halo 4 share (their differences are flags on the
//! definition: [`Halo3ObjectDefinition::unknown_variant_takes_default`],
//! [`Halo3ObjectModel::missing_marker_gives_none`],
//! [`Halo3ObjectDefinition::reach_fade`]).

use std::collections::HashMap;

use blam_tags::math::RealPoint3d;
use blam_tags::{RenderModel, TagStruct};

use crate::geometry::geometry_sampling::object_struct;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, compose, frame};
use crate::models::models::{ModelVariant, read_model_variants};
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::models::render_models::{node_world_transforms, skeleton_nodes};
use crate::objects::object_functions::ObjectFunctions;
use crate::render::render_objects_static_lighting::LightmapShadowMode;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
#[allow(unused_imports, reason = "doc links")]
use crate::objects::object_placement::LevelObjects;

/// One `object_change_color_initial_permutation` (32 bytes in a Halo 2
/// tag): what [`initial_change_color`](crate::objects::object_change_colors::initial_change_color) picks among.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InitialPermutation {
    pub weight: f32,
    pub lower: [f32; 3],
    pub upper: [f32; 3],
    /// Empty: any variant may use it.
    pub variant: String,
}

/// One `attachments` element.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectAttachment {
    pub kind: TagReference,
    pub marker: String,
    /// `change color`: `None` for `none`, else the change colour's index.
    pub change_color: Option<usize>,
    /// `primary scale`: the object function that scales it (empty: none,
    /// which reads 1). [`LevelObjects::function_at_rest`] reads it: an
    /// effect starts while it is on (`attachments_update`, Ares
    /// `objects.cpp:10586`), a light's intensity is scaled by its value
    /// (`light_update`, `lights.cpp:2170`).
    pub primary_scale: String,
}


/// One `model_variant_object`: a child object the variant creates with its
/// object, attached at `parent marker` by its `child marker`.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantObject {
    pub parent_marker: String,
    pub child_marker: String,
    /// Empty: the child's `default model variant`.
    pub child_variant: String,
    pub child: TagReference,
}

/// A child object a model variant created (`object_create_children`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariantChild {
    /// Its index in [`LevelObjects::objects`].
    pub object: u32,
    pub parent: u32,
    /// Its element of the parent's variant's `objects` (the game's
    /// `child_variant_index`).
    pub variant_object: u16,
}

/// What a definition gives its objects.
#[derive(Clone, Default)]
pub struct Halo3ObjectDefinition {
    pub tag: TagReference,
    /// An index into [`LevelObjects::models`].
    pub model: Option<u32>,
    pub bounding_radius: f32,
    pub bounding_offset: [f32; 3],
    pub default_variant: String,
    pub variants: Vec<ModelVariant>,
    /// The model's `begin fade distance` and `disappear distance` (Reach's
    /// after `model_postprocess_lod`: [`reach_model_lod_postprocess`](crate::render::render_objects_reach::reach_model_lod_postprocess)).
    pub fade: (f32, f32),
    /// `fade` follows Reach's object fade ([`reach_object_fade`](crate::render::render_objects_reach::reach_object_fade)), not Halo
    /// 3's.
    pub reach_fade: bool,
    /// Reach's model distances and imposter policy, which
    /// [`reach_compute_lod_and_alpha`](crate::render::render_objects_reach::reach_compute_lod_and_alpha)
    /// turns into the object's alphas; none for the other games.
    pub reach_lod: Option<crate::render::render_objects_reach::ReachModelLod>,
    /// Reach: the model's `imposter model` path (`hlmt +0x40`), where set.
    pub imposter_model: Option<String>,
    /// Per model variant (tag order, [`Self::variant_index`]'s), the render
    /// model's instance placements its instance group chooses
    /// ([`read_variant_instances`](crate::models::models::read_variant_instances),
    /// by [`Halo3ObjectModel::instance_names`]).
    pub variant_instances: Vec<u128>,
    /// A name the model lacks retries with the `default model variant`
    /// (Reach and Halo 4); Halo 3 leaves it none.
    pub unknown_variant_takes_default: bool,
    /// The model's `reduce to L1`: the shadow fade distance.
    pub reduce_to_l1: f32,
    pub lightmap_shadow_mode: LightmapShadowMode,
    pub does_not_cast_shadow: bool,
    /// Per change colour, its initial permutations.
    pub change_colors: Vec<Vec<InitialPermutation>>,
    /// Whether a placement picks among [`Self::change_colors`] by its
    /// position, as Halo 3's `object_set_initial_change_colors` does
    /// ([`initial_change_color`](crate::objects::object_change_colors::initial_change_color); Halo 3 and ODST). Else each colour's first
    /// fitting permutation's lower bound.
    pub seeded_change_colors: bool,
    pub attachments: Vec<ObjectAttachment>,
    /// The model's `variants`, in tag order: each name and its `objects`.
    pub variant_objects: Vec<(String, Vec<VariantObject>)>,
    /// Its `functions` with its game's exporters (the gen3 games; none for
    /// another game, and for a tag with no such block), which
    /// [`LevelObjects::function_at_rest`] evaluates.
    pub functions: Option<std::sync::Arc<ObjectFunctions>>,
    /// The loose gen3 equipment definition for the level clock.
    pub placed_equipment: Option<crate::items::equipment::PlacedEquipment>,
    /// Whether a `cloth` hangs from it (a widget or an attachment of that
    /// type): its placements get the cloth's mesh of their own
    /// (the renderer meshes it per placement).
    pub cloth: bool,
    /// A Halo 3 / ODST crate storing no bounding radius: its model's physics
    /// model, for the physics bounding sphere (`object_placement::crate_physics_spheres`).
    pub crate_physics: Option<std::sync::Arc<CratePhysics>>,
}

/// A crate's physics model and its model's first variant's regions (the
/// permutation sort's records, `0x140A7AE40`), by region name.
#[derive(Debug, Clone, Default)]
pub struct CratePhysics {
    pub model: crate::physics::havok_broadphase_halo3::PhysicsModel,
    pub first_variant: Vec<(String, Option<Vec<crate::physics::havok_broadphase_halo3::VariantPermutation>>)>,
}

impl Halo3ObjectDefinition {
    /// The model variant `name` picks (`object_lookup_variant_index_from_name`,
    /// Ares `objects.cpp:3804` → `model_find_variant_by_name`,
    /// `models.cpp:141`): an empty name takes the `default model variant`;
    /// still empty, the first variant if there is one; else the variant of
    /// that name. When the model lacks it: none in Halo 3; Reach and Halo 4
    /// try the `default model variant` again
    /// ([`Self::unknown_variant_takes_default`]: H4 X
    /// `object_definition_lookup_variant_index_from_name`, Reach M
    /// `reach_tag_test` 0x140D44CD0 / `object_choose_variant` 0x140D3F070, a
    /// NONE for a non-empty name repeats `model_find_variant_by_name`
    /// (0x140460280) with the default).
    ///
    /// The rule is [`crate::models::models::choose_variant_index`], the one
    /// the drawing's [`crate::models::models::object_variant`] takes too,
    /// over the model's variant names in tag order (`variant_objects`, else
    /// `variants` when only those were read: both are the model's
    /// `variants` block).
    pub fn variant_index(&self, name: &str) -> Option<usize> {
        let names: Vec<&str> = if self.variant_objects.is_empty() {
            self.variants.iter().map(|v| v.name.as_str()).collect()
        } else {
            self.variant_objects.iter().map(|(n, _)| n.as_str()).collect()
        };
        crate::models::models::choose_variant_index(names, name, &self.default_variant, self.unknown_variant_takes_default)
    }

    /// The variant `name` picks ([`Self::variant_index`]): the one whose
    /// regions `model_select_initial_permutation` reads. An empty name with
    /// an empty `default model variant` is the model's first variant, not
    /// none (Halo 4 X `object_definition_lookup_variant_index_from_name` →
    /// `model_find_variant_by_name` 0x8325BB30: `variants.count > 0` → 0).
    pub fn variant(&self, name: &str) -> Option<&ModelVariant> {
        self.variant_index(name).and_then(|index| self.variants.get(index))
    }

    /// The name of the variant `name` picks, empty for none: what a change
    /// colour's initial permutations match (Ares `objects.cpp:6042`, the
    /// object's `variant_index` → its model variant's name).
    pub fn variant_name(&self, name: &str) -> String {
        self.variant(name).map(|v| v.name.clone()).unwrap_or_default()
    }

    /// The child objects variant `name` creates.
    pub fn variant_children(&self, name: &str) -> &[VariantObject] {
        self.variant_index(name).and_then(|v| self.variant_objects.get(v)).map_or(&[], |(_, objects)| objects.as_slice())
    }
}

/// A render model's regions and markers, as the level's objects use them.
#[derive(Debug, Clone, Default)]
pub struct Halo3ObjectModel {
    /// The render model's path.
    pub render_model: String,
    /// The model's `lod_render_model`.
    pub lod_render_model: Option<String>,
    /// Each region's name and its permutations' names, in render-model order.
    pub regions: Vec<(String, Vec<String>)>,
    pub markers: Vec<ModelMarker>,
    /// Reach and Halo 4: `internal_object_get_markers_by_string_id` (Reach X
    /// 0x82B45B00) returns no marker for a missing name; Halo 3's returns the
    /// root node.
    pub missing_marker_gives_none: bool,
    /// The render model's `instance placements` names, in tag order: what
    /// an instance group's members match (`read_variant_instances`).
    pub instance_names: Vec<String>,
    /// The render model's skeleton (parent-local defaults and inverse
    /// binds), for a stored pose ([`stored_pose_rows`](crate::objects::object_rest_pose::stored_pose_rows)).
    pub nodes: Vec<RenderModelPreviewNode>,
}

/// A marker in the default pose.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMarker {
    pub group: String,
    /// The region and permutation it belongs to; `None` for any.
    pub region: Option<u16>,
    pub permutation: Option<u16>,
    /// Object space.
    pub frame: [f32; 12],
}

impl Halo3ObjectModel {
    /// The frame of the marker `name` under `regions` (object space): the
    /// first of its group that belongs to no region, or to a region that
    /// draws its permutation (`render_model_get_markers_by_group_index`).
    /// An empty name is the object's origin, and so is a name that finds no
    /// marker (Halo 3's root-node fallback; none for Reach and Halo 4,
    /// [`Self::missing_marker_gives_none`]).
    pub fn marker(&self, name: &str, permutations: &[Option<u16>]) -> Option<[f32; 12]> {
        if name.is_empty() {
            return Some(IDENTITY_TRANSFORM);
        }
        self.drawn_markers(name, permutations)
            .next()
            .map(|m| m.frame)
            // No marker of that name: Halo 3's root node, one marker
            // (`internal_object_get_markers_by_string_id`, Ares
            // `objects.cpp:2911`, `marker_count == 0`); none for Reach and Halo 4.
            .or((!self.missing_marker_gives_none).then_some(IDENTITY_TRANSFORM))
    }

    /// Every marker called `name` the object draws under `permutations`, in
    /// tag order: those of no region, and those of a region that draws their
    /// permutation. The engine's lookup gives this count to its caller beside
    /// the root node it fills in for a missing name (H3 Sapien 0x140944640),
    /// so lights and lens flares, which ask for the count, take none there.
    pub fn drawn_markers<'a>(&'a self, name: &'a str, permutations: &'a [Option<u16>]) -> impl Iterator<Item = &'a ModelMarker> {
        self.markers
            .iter()
            .filter(move |m| !name.is_empty() && m.group.eq_ignore_ascii_case(name))
            .filter(move |m| match m.region {
                Some(region) => {
                    let drawn = permutations.get(usize::from(region)).copied().flatten();
                    drawn.is_some() && (m.permutation.is_none() || drawn == m.permutation)
                }
                None => true,
            })
    }

    /// Which permutation each region draws under `variant` (by render-model
    /// region; `None`: nothing), as the object viewer chooses: the variant's own if the render
    /// model has it, nothing if it names one the model lacks or hides the
    /// region, else the first permutation not starting with `~`.
    pub fn region_permutations(&self, variant: Option<&ModelVariant>) -> Vec<Option<u16>> {
        self
            .regions
            .iter()
            .map(|(region, names)| {
                let index = |name: &str| names.iter().position(|n| n == name).map(|i| i as u16);
                match variant.and_then(|v| v.regions.get(region)) {
                    Some(name) => index(name),
                    None if variant.is_some_and(|v| v.hidden_regions.contains(region)) => None,
                    None => names
                        .iter()
                        .position(|n| !n.starts_with('~'))
                        .or_else(|| (!names.is_empty()).then_some(0))
                        .map(|i| i as u16),
                }
            })
            .collect()
    }
}

/// A `tag_reference` field as a [`TagReference`] (group name, path without
/// extension); `None` when empty.
pub fn tag_ref(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    let (group, path) = s.read_tag_ref_with_group(name)?;
    if path.is_empty() {
        return None;
    }
    let name = blam_tags::paths::group_tag_to_extension(group)?;
    let path = match path.rsplit_once('.') {
        Some((stem, extension)) if extension.eq_ignore_ascii_case(name) => stem.to_owned(),
        _ => path,
    };
    Some(TagReference { group: Some(group), path })
}

/// Whether flags field `field` has the option `name` set (comments after
/// `#` ignored).
pub fn has_flag(s: &TagStruct<'_>, field: &str, name: &str) -> bool {
    s.read_flag_names(field)
        .unwrap_or_default()
        .iter()
        .any(|(_, n)| n.split('#').next().is_some_and(|n| n.trim() == name))
}

/// Every element of block `name`.
pub fn elements<'a>(s: &TagStruct<'a>, name: &str) -> Vec<TagStruct<'a>> {
    s.field(name)
        .and_then(|f| f.as_block())
        .map(|b| (0..b.len()).filter_map(|i| b.element(i)).collect())
        .unwrap_or_default()
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

/// Definitions and models read once each, by path.
#[derive(Default)]
pub struct ObjectTables {
    pub definitions: Vec<Halo3ObjectDefinition>,
    pub(crate) by_definition: HashMap<TagReference, Option<u32>>,
    pub models: Vec<Halo3ObjectModel>,
    pub(crate) by_render_model: HashMap<String, Option<u32>>,
    pub warnings: Vec<String>,
}

impl ObjectTables {
    /// The tables of a level already built: its definitions and models
    /// keep their indices (the first of a tag listed twice answers, as the
    /// first read did), and only a tag it lacks is read.
    pub fn seeded(seed: &LevelObjects) -> Self {
        let mut by_definition = HashMap::new();
        for (index, definition) in seed.definitions.iter().enumerate() {
            by_definition.entry(definition.tag.clone()).or_insert(Some(index as u32));
        }
        let mut by_render_model = HashMap::new();
        for (index, model) in seed.models.iter().enumerate() {
            by_render_model.entry(model.render_model.clone()).or_insert(Some(index as u32));
        }
        Self { definitions: seed.definitions.clone(), by_definition, models: seed.models.clone(), by_render_model, warnings: Vec::new() }
    }

    pub fn read(&mut self, p: &BackendTags, r: &TagReference) -> Option<blam_tags::TagFile> {
        match p.read_reference(r) {
            Ok(tag) => Some(tag),
            Err(error) => {
                self.warnings.push(format!("{} {}: {error}", crate::tag_files::reference_group_name(r), r.path));
                None
            }
        }
    }

    /// The definition at `r`, read on first use.
    pub fn definition(&mut self, p: &BackendTags, r: &TagReference) -> Option<u32> {
        if let Some(&known) = self.by_definition.get(r) {
            return known;
        }
        let read = self.read_definition(p, r);
        let index = read.map(|d| {
            self.definitions.push(d);
            (self.definitions.len() - 1) as u32
        });
        self.by_definition.insert(r.clone(), index);
        index
    }

    fn read_definition(&mut self, p: &BackendTags, r: &TagReference) -> Option<Halo3ObjectDefinition> {
        let tag = self.read(p, r)?;
        let root = tag.root();
        let Some(object) = object_struct(root, 0) else {
            self.warnings.push(format!("{} {}: no object struct", crate::tag_files::reference_group_name(r), r.path));
            return None;
        };
        // Reach's and Halo 4's loaders fill a radius <= 0 (and the offset) from
        // the model's runtime sphere (`object_postprocess`, Reach X 0x82CADB08,
        // M 0x140D88C20).
        let stored_radius = object.read_real("bounding radius").unwrap_or(0.0);
        let (offset, bounding_radius) = if matches!(p.game(), blam_tags::game::GameId::HaloReach | blam_tags::game::GameId::Halo4 | blam_tags::game::GameId::Halo2Amp) {
            crate::objects::object_definitions_reach::object_postprocess_bounding_sphere(p, &object)
        } else {
            // Halo 3's object postprocess (H3 MCC Sapien `0x1409AB180`): a
            // radius <= 0 takes the model's `model object data[0]` (radius,
            // and the offset through the render model's node-0 inverse);
            // kit crates such as riverworld's antennae mast store 0, which
            // left them a zero sphere and so no lightmap shadow (H3-TOWERSHADOW).
            let stored = (object.read_point3d("bounding offset"), object.read_real("bounding radius").unwrap_or(0.0));
            let filled = if stored.1 <= 0.0 && matches!(p.game(), blam_tags::game::GameId::Halo3 | blam_tags::game::GameId::Halo3Odst) {
                crate::scenario::scenario_zone_state::halo3_model_object_bounds(p, &object).unwrap_or(stored)
            } else {
                stored
            };
            (filled.0, filled.1.max(0.0))
        };
        let mut out = Halo3ObjectDefinition {
            tag: r.clone(),
            bounding_radius,
            bounding_offset: offset.to_array(),
            default_variant: object.read_string_id("default model variant").unwrap_or_default(),
            unknown_variant_takes_default: matches!(p.game(), blam_tags::game::GameId::HaloReach | blam_tags::game::GameId::Halo4 | blam_tags::game::GameId::Halo2Amp),
            seeded_change_colors: matches!(p.game(), blam_tags::game::GameId::Halo3 | blam_tags::game::GameId::Halo3Odst),
            lightmap_shadow_mode: LightmapShadowMode::read(&object),
            does_not_cast_shadow: has_flag(&object, "flags", "does not cast shadow"),
            ..Halo3ObjectDefinition::default()
        };
        out.change_colors = elements(&object, "change colors")
            .iter()
            .map(|color| {
                elements(color, "initial permutations")
                    .iter()
                    .map(|e| InitialPermutation {
                        weight: e.read_real("weight").unwrap_or(0.0),
                        lower: rgb(e, "color lower bound"),
                        upper: rgb(e, "color upper bound"),
                        variant: e.read_string_id("variant name").unwrap_or_default(),
                    })
                    .collect()
            })
            .collect();
        out.attachments = elements(&object, "attachments")
            .iter()
            .filter_map(|e| {
                Some(ObjectAttachment {
                    kind: tag_ref(e, "type")?,
                    marker: e.read_string_id("marker").unwrap_or_default(),
                    change_color: match e.read_enum_option("change color").as_deref() {
                        Some("primary") => Some(0),
                        Some("secondary") => Some(1),
                        Some("tertiary") => Some(2),
                        Some("quaternary") => Some(3),
                        _ => None,
                    },
                    primary_scale: e.read_string_id("primary scale").or_else(|| e.read_enum_option("primary scale")).unwrap_or_default(),
                })
            })
            .collect();
        out.cloth = elements(&object, "widgets")
            .iter()
            .chain(&elements(&object, "attachments"))
            .any(|e| tag_ref(e, "type").is_some_and(|kind| kind.group == Some(u32::from_be_bytes(*b"clwd"))));
        let model = tag_ref(&object, "model");
        let model_tag = model.as_ref().and_then(|model| self.read(p, model));
        // Each gen3 family's exporters at rest (`Halo3TypeExports::game`):
        // Reach and Halo 4 ask `object_get_function_value` in Halo 3's order.
        if let Some(game) = p.game().family().filter(|family| !family.is_dx9()) {
            out.functions = crate::objects::object_functions::read_gen3_object_functions(game, &tag, model_tag.as_ref()).map(std::sync::Arc::new);
            out.placed_equipment = crate::items::equipment::PlacedEquipment::read(game, &tag, model_tag.as_ref());
        }
        drop(tag);
        if let Some(model_tag) = model_tag {
            let m = model_tag.root();
            out.fade = (m.read_real("begin fade distance").unwrap_or(0.0), m.read_real("disappear distance").unwrap_or(0.0));
            if p.game() == blam_tags::game::GameId::HaloReach {
                let radius = model.as_ref().map_or(0.0, |model| crate::objects::object_definitions_reach::model_runtime_bounding_sphere(p, &model.path).1);
                // A render model is taken to have meshes once it is named
                // (`sub_18024A9F0` also asks for its mesh count) [inferred].
                let render_model = m.read_tag_ref_path("render model").is_some_and(|path| !path.trim().is_empty());
                let lod = crate::render::render_objects_reach::ReachModelLod::read(m, radius, render_model);
                out.fade = (lod.begin, lod.disappear);
                out.reach_lod = Some(lod);
                out.reach_fade = true;
            }
            out.reduce_to_l1 = m.read_real("reduce to L1").unwrap_or(0.0);
            out.variants = read_model_variants(&model_tag);
            out.variant_objects = elements(&m, "variants")
                .iter()
                .map(|v| {
                    let objects = elements(v, "objects")
                        .iter()
                        .filter_map(|o| {
                            Some(VariantObject {
                                parent_marker: o.read_string_id("parent marker").unwrap_or_default(),
                                child_marker: o.read_string_id("child marker").unwrap_or_default(),
                                child_variant: o.read_string_id("child variant name").unwrap_or_default(),
                                child: tag_ref(o, "child object")?,
                            })
                        })
                        .collect();
                    (v.read_string_id("name").unwrap_or_default(), objects)
                })
                .collect();
            // `calculate_physics_bounding_sphere` (S `0x1404E6AF0`) applies to
            // a crate whose definition stores no radius.
            if r.group == Some(u32::from_be_bytes(*b"bloc")) && stored_radius <= 0.0 && matches!(p.game(), blam_tags::game::GameId::Halo3 | blam_tags::game::GameId::Halo3Odst)
                && let Some(physics) = tag_ref(&m, "physics_model").and_then(|r| self.read(p, &r))
            {
                let model = crate::physics::havok_broadphase_halo3::read_physics_model(&physics.root());
                let first_variant = model.regions.iter().map(|(name, _)| (name.clone(), crate::physics::havok_broadphase_halo3::read_first_variant_region(&m, name))).collect();
                out.crate_physics = Some(std::sync::Arc::new(CratePhysics { model, first_variant }));
            }
            let render = tag_ref(&m, "render model");
            let lod = tag_ref(&m, "lod_render_model").map(|r| r.path);
            if p.game() == blam_tags::game::GameId::HaloReach {
                out.imposter_model = m.read_tag_ref_path("imposter model").map(|path| path.trim().to_owned()).filter(|path| !path.is_empty());
            }
            if let Some(render) = render {
                out.model = self.model(p, &render, lod);
            }
            let names = out.model.and_then(|index| self.models.get(index as usize)).map(|model| model.instance_names.as_slice()).unwrap_or_default();
            if !names.is_empty() {
                out.variant_instances = crate::models::models::read_variant_instances(&model_tag, names, crate::game::game_rules::LoadRules::of_game(Some(p.game())).none_instance_takes_all);
            }
            drop(model_tag);
        }
        Some(out)
    }

    /// The render model at `r`, read on first use.
    fn model(&mut self, p: &BackendTags, r: &TagReference, lod: Option<String>) -> Option<u32> {
        if let Some(&known) = self.by_render_model.get(&r.path) {
            return known;
        }
        // Halo 3 and ODST's mesh builder reads this same render model after
        // placement. Keep the read-only parse in the level's load scope.
        let decoded = if matches!(p.game(), blam_tags::game::GameId::Halo3 | blam_tags::game::GameId::Halo3Odst) {
            match p.read_reference_shared(r) {
                Ok(tag) => Some(RenderModel::from_tag(&tag)),
                Err(error) => {
                    self.warnings.push(format!("{} {}: {error}", crate::tag_files::reference_group_name(r), r.path));
                    None
                }
            }
        } else {
            self.read(p, r).map(|tag| RenderModel::from_tag(&tag))
        };
        let index = decoded.and_then(|model| match model {
            Ok(model) => {
                self.models.push(object_model(&model, &r.path, lod));
                self.models.last_mut().expect("pushed").missing_marker_gives_none = matches!(p.game(), blam_tags::game::GameId::HaloReach | blam_tags::game::GameId::Halo4 | blam_tags::game::GameId::Halo2Amp);
                Some((self.models.len() - 1) as u32)
            }
            Err(error) => {
                self.warnings.push(format!("render_model {}: {error:?}", r.path));
                None
            }
        });
        self.by_render_model.insert(r.path.clone(), index);
        index
    }
}

/// One object definition and its render model, read alone (a sky's scenery,
/// for its attachments and markers); the definition's `model` index is
/// cleared, as the model comes beside it. Read failures land in `warnings`.
pub fn halo3_object_definition(p: &BackendTags, r: &TagReference, warnings: &mut Vec<String>) -> Option<(Halo3ObjectDefinition, Option<Halo3ObjectModel>)> {
    let mut tables = ObjectTables::default();
    let index = tables.definition(p, r);
    warnings.append(&mut tables.warnings);
    let mut definition = tables.definitions.into_iter().nth(index? as usize)?;
    let model = definition.model.take().and_then(|m| tables.models.into_iter().nth(m as usize));
    Some((definition, model))
}

/// A render model's regions and default-pose markers.
fn object_model(model: &RenderModel, path: &str, lod: Option<String>) -> Halo3ObjectModel {
    let nodes = node_world_transforms(&model.nodes);
    let node_frame = |node: i16| -> [f32; 12] {
        usize::try_from(node)
            .ok()
            .and_then(|n| nodes.get(n))
            .map_or(IDENTITY_TRANSFORM, |(q, t)| quaternion_frame(*q, *t))
    };
    let markers = model
        .marker_groups
        .iter()
        .flat_map(|group| {
            group.markers.iter().map(|m| ModelMarker {
                group: group.name.clone(),
                region: u16::try_from(m.region_index).ok(),
                permutation: u16::try_from(m.permutation_index).ok(),
                frame: compose(&node_frame(m.node_index), &quaternion_frame(m.rotation, m.translation)),
            })
        })
        .collect();
    Halo3ObjectModel {
        render_model: path.to_owned(),
        lod_render_model: lod,
        regions: model
            .regions
            .iter()
            .map(|r| (r.name.clone(), r.permutations.iter().map(|p| p.name.clone()).collect()))
            .collect(),
        markers,
        missing_marker_gives_none: false,
        instance_names: model.instance_placements.iter().map(|placement| placement.name.clone()).collect(),
        nodes: skeleton_nodes(&model.nodes),
    }
}

/// A quaternion and translation as a frame, turning the unit axes as the
/// object viewer does (`transform_preview_marker_axes`: `q · axis`).
fn quaternion_frame(q: blam_tags::math::RealQuaternion, t: RealPoint3d) -> [f32; 12] {
    use blam_tags::math::RealVector3d;
    let q = q.normalized();
    let axis = |i: f32, j: f32, k: f32| (q * RealVector3d { i, j, k }).to_array();
    frame([axis(1.0, 0.0, 0.0), axis(0.0, 1.0, 0.0), axis(0.0, 0.0, 1.0)], t.to_array(), 1.0)
}

/// An object of `game` that attaches `effect` and nothing else: the object
/// definition from the game's schema under `definitions`, one `attachments`
/// element whose type is the effect, at no marker, under no function.
pub fn stand_in_object(definitions: &std::path::Path, game: blam_tags::game::GameId, effect: &str) -> Result<blam_tags::TagFile, String> {
    use blam_tags::{TagFieldData, TagFile, TagReferenceData};
    let schema = definitions.join(game.as_str()).join("object.json");
    let mut tag = TagFile::new(&schema).map_err(|error| format!("{}: {error}", schema.display()))?;
    {
        let mut root = tag.root_mut();
        let mut field = root.field_mut("attachments").ok_or("the object definition has no attachments")?;
        let mut block = field.as_block_mut().ok_or("the object's attachments are not a block")?;
        block.add_element();
    }
    tag.root_mut()
        .field_path_mut("attachments[0]/type")
        .ok_or("an attachment has no type")?
        .set(TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"effe"), effect.to_owned())) }))
        .map_err(|_| "the attachment's type would not take the effect".to_owned())?;
    Ok(tag)
}
