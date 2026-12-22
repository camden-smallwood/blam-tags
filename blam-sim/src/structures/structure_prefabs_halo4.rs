//! Halo 4's prefab merge: a level BSP's `external references` (prefab
//! bodies) appended to its instances, meshes, compression infos, instance
//! definitions and materials, as the engine does when it loads a level BSP
//! from loose tags. No Ares counterpart (Halo 3 has no prefabs); the rules
//! are Halo 4's own `structure_bsp_definitions.cpp`. Package H4-E.
//!
//! `c_structure_bsp_group_vtable::preprocess_tag` (M `0x140150000`) →
//! `structure_bsp_handle_external_references` (X `0x82DE9C50`, M
//! `0x14015AD40`, read in assembly):
//!
//! 1. only when the sbsp `flags` have `has instance groups` and not
//!    `external references converted to io` (the done marker);
//! 2. `base material count` (+1488) = the material count before the merge;
//! 3. when `external references` is not empty,
//!    `PrefabBuilder::AddExternalReferencesToBSP` (X `0x82DE7B20`, M
//!    `0x140151AB0`) walks the references ([`structure_bsp_prefab_merge_halo4`]);
//! 4. the instance groups are rebuilt over every instance
//!    (`structure_bsp_build_instance_groups` M `0x1402FE700`, forced:
//!    `structure::structure_instance_groups_halo4`);
//! 5. `flags` gain `external references converted to io`, and
//!    `Instance Geometry Tag Instance Count` (+680) = the instance count.
//!
//! The lightmap tag (`Lbsp`) is stored merged in the kit: its instances and
//! `imported geometry` follow this merge's order (1-h4 §10.3: the research's
//! simulation matched 186,198 of 186,198 lightmap instance records over 217
//! BSPs), so its validity checks 3–6 hold only after it.

use std::collections::HashMap;
use std::rc::Rc;

use blam_tags::game::GameId;
use blam_tags::math::{RealBounds, RealMatrix4x3, RealPoint3d, RealVector3d};
use blam_tags::{TagFile, TagStruct};

use crate::geometry::geometry_definitions::{GeometrySource, LevelGeometry, MeshOwner, level_geometry_read_with};
use crate::physics::collision_bsp::CollisionBspModel;
use crate::structures::structures::{
    InstanceBucket, InstanceDefinitionInfo, InstanceFlagsByName, InstanceInfo, LightmappingPolicy, MeshInfo, NO_CLUSTER,
    StructureBspModel, structure_bsp_read, tag_ref_field,
};
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::basis_apply;

/// A merge stops appending a prefab's meshes once the level would hold this
/// many (`Prefab: Skipping %s's %d meshes, we already have %d/%d.`).
pub const MAXIMUM_STRUCTURE_MESHES: usize = 2048;

/// References nested deeper than this are not followed (`Recursion depth at
/// %s is exceeds max prefab recursion depth of %i!`).
pub const MAXIMUM_PREFAB_DEPTH: u32 = 6;

/// The values of an instance the merge and the instance-group build read
/// that [`InstanceInfo`] does not carry, for every instance after the merge.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InstanceExtra {
    /// `bounds x0…z1` (+80): the level's own as stored; a prefab instance's
    /// is the box of its stored bounds' eight corners through the
    /// reference's matrix.
    pub bounds: [RealBounds; 3],
    /// `flags` (+54) as bits (`instanced_geometry_flags`).
    pub raw_flags: u16,
    /// `pathfinding policy` (+132).
    pub pathfinding_policy: i8,
    /// `imposter policy` (+134): 1 the instance-group budget scales by
    /// 0.4, 2 and 3 budget 24, 4 and 5 budget 0, 5 also fixes the imposter
    /// distance (`structure_instance_groups_halo4`).
    pub imposter_policy: i8,
    /// Authored transition distance after prefab overrides, before the
    /// group builder fills in its runtime default on `InstanceInfo`.
    pub authored_imposter_transition_distance: f32,
    /// `Light Channels` (+56).
    pub light_channels: u32,
    /// `lightmap resolution scale` (+140).
    pub lightmap_resolution_scale: f32,
    /// `imposter brightness` (+124).
    pub imposter_brightness: f32,
}

/// What the instance-group build reads of a mesh: the sums over its parts of
/// `index count` (+8) and `budget vertex count` (+20).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshBudget {
    pub index_count: u32,
    pub budget_vertex_count: u32,
}

/// What became of one `external references` element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefabReferenceOutcome {
    /// Appended: [`StructurePrefabMerge::prefab_bsps`] index, and the merged
    /// instances `first_instance..first_instance + instance_count`.
    Merged { prefab_bsp: u16, first_instance: u32, instance_count: u32 },
    /// The `.prefab` tag did not read (`Cannot load prefab ref '%s'`).
    NoPrefab,
    /// The prefab's `bsp reference` is NONE or did not read.
    NoBsp,
    /// The level's meshes plus the prefab's would reach
    /// [`MAXIMUM_STRUCTURE_MESHES`].
    MeshLimit,
}

/// One `external references` element, at any depth.
#[derive(Debug, Clone)]
pub struct PrefabReference {
    /// Its index in the top-level `external references` block (the
    /// definition's `external_index`).
    pub top_index: u16,
    pub depth: u32,
    pub name: String,
    pub prefab: Option<TagReference>,
    /// The reference's matrix composed with its parents'.
    pub transform: RealMatrix4x3,
    pub outcome: PrefabReferenceOutcome,
    /// Its `override flags` and `instance flags Mask` (the Havok merge skips
    /// a reference whose both have `render only`, bit 1).
    pub override_flags: u16,
    pub flags_mask: u16,
}

/// One distinct prefab BSP, in first-reference order: where its meshes,
/// compression infos and definitions went, and how its materials map.
#[derive(Debug, Clone, Default)]
pub struct PrefabBsp {
    pub bsp: TagReference,
    /// Its mesh `m` is merged mesh `first_mesh + m`, compression info
    /// `first_compression + m` and instance definition `first_definition +
    /// m`.
    pub first_mesh: u16,
    pub first_compression: u16,
    pub first_definition: u16,
    pub mesh_count: u16,
    /// Prefab material → merged material.
    pub material_remap: Vec<u16>,
    pub emissive_material_count: u32,
}

/// The counts before the merge.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OwnCounts {
    pub instances: usize,
    pub meshes: usize,
    pub compression_infos: u32,
    pub materials: usize,
    pub definitions: usize,
    pub external_references: usize,
}

/// The merge's result. The merged data itself is written into the
/// [`StructureBspModel`].
#[derive(Debug, Clone, Default)]
pub struct StructurePrefabMerge {
    /// The flags test passed (`has instance groups`, not `external
    /// references converted to io`); when false nothing was changed and the
    /// stored instance groups stand.
    pub ran: bool,
    pub own: OwnCounts,
    pub references: Vec<PrefabReference>,
    pub prefab_bsps: Vec<PrefabBsp>,
    /// One per instance after the merge.
    pub instance_extras: Vec<InstanceExtra>,
    /// One per mesh after the merge.
    pub mesh_budgets: Vec<MeshBudget>,
    /// The (`render method`, `imported material index`) of every material
    /// after the merge: the key the material merge compares.
    pub material_keys: Vec<(Option<TagReference>, i32)>,
    pub emissive_material_count: u32,
    /// Prefab instances the merge put in clusters' instance buckets
    /// (`add_instance_to_clusters`), and those it could not place because no
    /// collision was given.
    pub instances_bucketed: usize,
    pub instances_unbucketed: usize,
    /// Prefab environment objects (or a prefab `structure_meta`'s objects)
    /// the engine appends to the level (`PrefabBuilder::
    /// AddEnvironmentObjectsToBSP` M `0x140151730`). Counted, not merged: 0
    /// in the kit (no prefab BSP has either; 2-h4 §1.5).
    pub prefab_objects_not_merged: usize,
    pub warnings: Vec<String>,
}

/// Whether the flags field `field` of `s` has the option `name` set.
fn flag_set(s: &TagStruct<'_>, field: &str, name: &str) -> bool {
    s.field(field).is_some_and(|f| match (f.flag_bits(), f.option_index(name)) {
        (Some(bits), Some(i)) => (bits >> i) & 1 == 1,
        _ => false,
    })
}

fn block_len(s: &TagStruct<'_>, path: &str) -> usize {
    s.field_path(path).and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

fn int(s: &TagStruct<'_>, name: &str) -> i64 {
    s.read_int_any(name).unwrap_or(0) as i64
}

/// An element's 4×3 matrix (`scale`, `forward`, `left`, `up`, `position`).
fn matrix_of(s: &TagStruct<'_>) -> RealMatrix4x3 {
    RealMatrix4x3 {
        scale: s.read_real("scale").unwrap_or(1.0),
        forward: s.read_vec3("forward"),
        left: s.read_vec3("left"),
        up: s.read_vec3("up"),
        position: s.read_point3d("position"),
    }
}

/// The identity matrix.
pub fn matrix_identity() -> RealMatrix4x3 {
    RealMatrix4x3 {
        scale: 1.0,
        forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
        left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
        up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        position: RealPoint3d::default(),
    }
}

/// `matrix4x3_transform_point`: scale · (rotation · p) + position.
pub fn matrix_transform_point(m: &RealMatrix4x3, p: RealPoint3d) -> RealPoint3d {
    let r = basis_apply(&[m.forward.to_array(), m.left.to_array(), m.up.to_array()], [p.x, p.y, p.z]);
    RealPoint3d { x: m.scale * r[0] + m.position.x, y: m.scale * r[1] + m.position.y, z: m.scale * r[2] + m.position.z }
}

/// `matrix4x3_multiply(a, b)` (M `0x1401EAFA0`): `a ∘ b`.
pub fn matrix_multiply(a: &RealMatrix4x3, b: &RealMatrix4x3) -> RealMatrix4x3 {
    let v = |r: [f32; 3]| RealVector3d { i: r[0], j: r[1], k: r[2] };
    RealMatrix4x3 {
        scale: a.scale * b.scale,
        forward: v(basis_apply(&[a.forward.to_array(), a.left.to_array(), a.up.to_array()], [b.forward.i, b.forward.j, b.forward.k])),
        left: v(basis_apply(&[a.forward.to_array(), a.left.to_array(), a.up.to_array()], [b.left.i, b.left.j, b.left.k])),
        up: v(basis_apply(&[a.forward.to_array(), a.left.to_array(), a.up.to_array()], [b.up.i, b.up.j, b.up.k])),
        position: matrix_transform_point(a, b.position),
    }
}

/// An instance element's stored bounds.
fn bounds_of(s: &TagStruct<'_>) -> [RealBounds; 3] {
    let r = |n: &str| s.read_real(n).unwrap_or(0.0);
    [
        RealBounds { lower: r("bounds x0"), upper: r("bounds x1") },
        RealBounds { lower: r("bounds y0"), upper: r("bounds y1") },
        RealBounds { lower: r("bounds z0"), upper: r("bounds z1") },
    ]
}

/// The box of `b`'s eight corners through `m` (the merge's bounds rule).
fn transform_bounds(m: &RealMatrix4x3, b: &[RealBounds; 3]) -> [RealBounds; 3] {
    let mut out = [RealBounds { lower: f32::MAX, upper: -f32::MAX }; 3];
    for corner in 0..8 {
        let pick = |axis: usize, bit: usize| if (corner >> bit) & 1 == 0 { b[axis].lower } else { b[axis].upper };
        let p = matrix_transform_point(m, RealPoint3d { x: pick(0, 0), y: pick(1, 1), z: pick(2, 2) });
        for (o, v) in out.iter_mut().zip([p.x, p.y, p.z]) {
            o.lower = o.lower.min(v);
            o.upper = o.upper.max(v);
        }
    }
    out
}

/// An instance element's extras.
fn extra_of(s: &TagStruct<'_>) -> InstanceExtra {
    InstanceExtra {
        bounds: bounds_of(s),
        raw_flags: int(s, "flags") as u16,
        pathfinding_policy: int(s, "pathfinding policy") as i8,
        imposter_policy: int(s, "imposter policy") as i8,
        authored_imposter_transition_distance: s.read_real("imposter transition complete distance").unwrap_or(0.0),
        light_channels: int(s, "Light Channels") as u32,
        lightmap_resolution_scale: s.read_real("lightmap resolution scale").unwrap_or(1.0),
        imposter_brightness: s.read_real("imposter brightness").unwrap_or(0.0),
    }
}

/// Each mesh's part sums.
fn mesh_budgets_of(root: &TagStruct<'_>) -> Vec<MeshBudget> {
    let Some(meshes) = root.field_path("render geometry/meshes").and_then(|f| f.as_block()) else { return Vec::new() };
    meshes
        .iter()
        .map(|m| {
            let mut b = MeshBudget::default();
            if let Some(parts) = m.field("parts").and_then(|f| f.as_block()) {
                for p in parts.iter() {
                    b.index_count = b.index_count.wrapping_add(int(&p, "index count") as u32);
                    b.budget_vertex_count = b.budget_vertex_count.wrapping_add(int(&p, "budget vertex count") as u16 as u32);
                }
            }
            b
        })
        .collect()
}

/// Each material's merge key.
fn material_keys_of(root: &TagStruct<'_>) -> Vec<(Option<TagReference>, i32)> {
    let Some(block) = root.field_path("materials").and_then(|f| f.as_block()) else { return Vec::new() };
    block.iter().map(|m| (tag_ref_field(&m, "render method"), m.read_int_any("imported material index").unwrap_or(-1) as i32)).collect()
}

/// Two material references name the same tag (group and path, the path
/// without regard to case).
fn same_tag(a: &Option<TagReference>, b: &Option<TagReference>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.group == b.group && a.path.eq_ignore_ascii_case(&b.path),
        (None, None) => true,
        _ => false,
    }
}

/// The flag options [`InstanceFlagsByName`] names, in its order.
const INSTANCE_FLAG_NAMES: [&str; 4] = ["not for render", "render only", "collidable", "not in lightprobes"];

/// Each of [`INSTANCE_FLAG_NAMES`]'s bit in an instance `flags` field's
/// option list.
fn instance_flag_bits(field: Option<blam_tags::TagField<'_>>) -> [Option<u32>; 4] {
    INSTANCE_FLAG_NAMES.map(|name| field.as_ref().and_then(|f| f.option_index(name)))
}

/// An instance's flags by option name, from bits.
fn flags_by_name(options: &[Option<u32>; 4], bits: u16) -> InstanceFlagsByName {
    let set = |k: usize| options[k].is_some_and(|i| (bits >> i) & 1 == 1);
    InstanceFlagsByName { not_for_render: set(0), render_only: set(1), collidable: set(2), not_in_lightprobes: set(3), ..InstanceFlagsByName::default() }
}

/// A prefab BSP read once: its model, its instance elements' extras, mesh
/// budgets and material keys.
struct PrefabBody {
    /// The parsed tag, kept only when it has `external references` of its
    /// own to recurse into (none in the kit).
    tag: Option<Rc<TagFile>>,
    /// [`INSTANCE_FLAG_NAMES`]' bits in its instance flags.
    flag_options: [Option<u32>; 4],
    /// Its environment objects (or `structure_meta` objects): counted only.
    objects: usize,
    model: StructureBspModel,
    extras: Vec<InstanceExtra>,
    budgets: Vec<MeshBudget>,
    materials: Vec<(Option<TagReference>, i32)>,
    emissive: u32,
    /// Raw `mesh_index` (+60) of each instance: the merge maps it, not the
    /// instance's definition.
    instance_meshes: Vec<i64>,
}

/// The merge's working state.
struct Builder<'a> {
    p: &'a BackendTags,
    game: GameId,
    model: &'a mut StructureBspModel,
    collision: Option<&'a CollisionBspModel>,
    out: StructurePrefabMerge,
    /// Distinct prefab BSPs by lower-case path: their [`PrefabBsp`] index.
    palette: HashMap<String, u16>,
    bodies: Vec<PrefabBody>,
}

/// Halo 4's prefab merge of `sbsp` into `model` (its [`structure_bsp_read`]),
/// as the engine runs it on a loose level BSP. `collision` is the level's
/// collision BSP, which places each prefab instance in clusters
/// (`add_instance_to_clusters`); without it the clusters' instance buckets
/// keep only the level's own instances.
///
/// After it, `model` holds the merged instances, definitions, meshes and
/// materials, `compression_info_count` and
/// `instance_geometry_tag_instance_count` are the merged counts, and
/// `external_reference_count` is 0 (the engine's `external references
/// converted to io`: the merge has run). Rebuild the instance groups next
/// (`structure_instance_groups_build_halo4`).
pub fn structure_bsp_prefab_merge_halo4(
    p: &BackendTags,
    sbsp: &TagFile,
    model: &mut StructureBspModel,
    collision: Option<&CollisionBspModel>,
) -> StructurePrefabMerge {
    let root = sbsp.root();
    let game = model.game;
    let mut out = StructurePrefabMerge {
        own: OwnCounts {
            instances: model.instances.len(),
            meshes: model.meshes.len(),
            compression_infos: model.compression_info_count,
            materials: model.materials.len(),
            definitions: model.definitions.len(),
            external_references: block_len(&root, "external references"),
        },
        instance_extras: root
            .field_path("instanced geometry instances")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|e| extra_of(&e)).collect())
            .unwrap_or_default(),
        mesh_budgets: mesh_budgets_of(&root),
        material_keys: material_keys_of(&root),
        emissive_material_count: block_len(&root, "emissive materials") as u32,
        ..Default::default()
    };
    out.instance_extras.resize(model.instances.len(), InstanceExtra::default());
    out.mesh_budgets.resize(model.meshes.len(), MeshBudget::default());
    out.ran = flag_set(&root, "flags", "has instance groups") && !flag_set(&root, "flags", "external references converted to io");
    if !out.ran {
        return out;
    }
    let mut b = Builder { p, game, model, collision, out, palette: HashMap::new(), bodies: Vec::new() };
    if b.out.own.external_references > 0 {
        b.add_references(&root, &matrix_identity(), 0, None);
    }
    let Builder { model, mut out, .. } = b;
    model.instance_geometry_tag_instance_count = Some(model.instances.len() as i32);
    model.external_reference_count = 0;
    if out.instance_extras.len() != model.instances.len() {
        out.warnings.push(format!("{} instance extras for {} instances", out.instance_extras.len(), model.instances.len()));
    }
    out
}

impl Builder<'_> {
    /// `PrefabBuilder::AddExternalReferencesToBSP` over `source`'s
    /// `external references`, composed with `parent`.
    fn add_references(&mut self, source: &TagStruct<'_>, parent: &RealMatrix4x3, depth: u32, top: Option<u16>) {
        let Some(refs) = source.field_path("external references").and_then(|f| f.as_block()) else { return };
        for (n, r) in refs.iter().enumerate() {
            if depth > MAXIMUM_PREFAB_DEPTH {
                self.out.warnings.push(format!("prefab recursion deeper than {MAXIMUM_PREFAB_DEPTH}: skipped"));
                return;
            }
            let top_index = top.unwrap_or(n as u16);
            let reference_matrix = matrix_of(&r);
            let transform = matrix_multiply(parent, &reference_matrix);
            let prefab = tag_ref_field(&r, "prefab reference");
            let name = r.read_string_id("name").unwrap_or_default();
            let mut record = PrefabReference {
                top_index,
                depth,
                name,
                prefab: prefab.clone(),
                transform,
                outcome: PrefabReferenceOutcome::NoPrefab,
                override_flags: int(&r, "override flags") as u16,
                flags_mask: int(&r, "instance flags Mask") as u16,
            };

            // The prefab, then its BSP.
            let Some(prefab_tag) = prefab.as_ref().and_then(|pr| self.p.read_tag_shared("prefab", &pr.path).ok()) else {
                self.out.references.push(record);
                continue;
            };
            let Some(bsp_ref) = tag_ref_field(&prefab_tag.root(), "bsp reference") else {
                record.outcome = PrefabReferenceOutcome::NoBsp;
                self.out.references.push(record);
                continue;
            };
            let key = bsp_ref.path.to_ascii_lowercase();
            let first = !self.palette.contains_key(&key);
            if first {
                let Some(body) = self.read_body(&bsp_ref) else {
                    record.outcome = PrefabReferenceOutcome::NoBsp;
                    self.out.references.push(record);
                    continue;
                };
                self.palette.insert(key.clone(), self.out.prefab_bsps.len() as u16);
                self.out.prefab_bsps.push(PrefabBsp { bsp: bsp_ref.clone(), ..Default::default() });
                self.bodies.push(body);
            }
            let pi = self.palette[&key];
            let prefab_meshes = self.bodies[pi as usize].model.meshes.len();
            if self.model.meshes.len() + prefab_meshes >= MAXIMUM_STRUCTURE_MESHES {
                record.outcome = PrefabReferenceOutcome::MeshLimit;
                self.out.references.push(record);
                continue;
            }
            if first {
                self.append_body(pi);
            }
            let (first_instance, instance_count) = self.append_instances(pi, &r, &reference_matrix, &transform);
            record.outcome = PrefabReferenceOutcome::Merged { prefab_bsp: pi, first_instance, instance_count };
            self.out.references.push(record);

            // Environment objects (or the prefab's own `structure_meta`
            // objects) the engine appends to the level: counted only.
            let objects = self.bodies[pi as usize].objects;
            if objects > 0 {
                self.out.prefab_objects_not_merged += objects;
                self.out.warnings.push(format!("{}: {objects} prefab environment objects not merged", bsp_ref.path));
            }

            // The prefab BSP's own references, pre-order.
            if let Some(tag) = self.bodies[pi as usize].tag.clone() {
                self.add_references(&tag.root(), &transform, depth + 1, Some(top_index));
            }
        }
    }

    /// Read a prefab BSP and what the merge needs of it.
    fn read_body(&mut self, bsp: &TagReference) -> Option<PrefabBody> {
        let tag = self.p.read_tag("scenario_structure_bsp", &bsp.path).ok()?;
        let model = match structure_bsp_read(&tag, self.game) {
            Ok(m) => m,
            Err(e) => {
                self.out.warnings.push(format!("{}: {e}", bsp.path));
                return None;
            }
        };
        let root = tag.root();
        let instances = root.field_path("instanced geometry instances").and_then(|f| f.as_block());
        let extras = instances.as_ref().map(|b| b.iter().map(|e| extra_of(&e)).collect()).unwrap_or_default();
        let instance_meshes = instances.as_ref().map(|b| b.iter().map(|e| int(&e, "mesh_index")).collect()).unwrap_or_default();
        let budgets = mesh_budgets_of(&root);
        let materials = material_keys_of(&root);
        let emissive = block_len(&root, "emissive materials") as u32;
        let flag_options = instance_flag_bits(instances.as_ref().and_then(|b| b.element(0)).and_then(|e| e.field("flags")));
        let objects = model.environment_objects.len().max(block_len(&root, "(DEPRECATED) environment objects"));
        let nested = block_len(&root, "external references") > 0;
        Some(PrefabBody { tag: nested.then(|| Rc::new(tag)), flag_options, objects, model, extras, budgets, materials, emissive, instance_meshes })
    }

    /// The first reference to a prefab BSP: pad the compression infos,
    /// append its emissive materials, merge its materials, and append each
    /// of its meshes with its compression info and instance definition
    /// (`append_render_geo_to_render_geo` M `0x1401553B0`).
    fn append_body(&mut self, pi: u16) {
        let body = &self.bodies[pi as usize];
        let model = &mut *self.model;
        // 4.1: compression infos padded to the mesh count.
        if (model.compression_info_count as usize) < model.meshes.len() {
            model.compression_info_count = model.meshes.len() as u32;
        }
        // 4.2: emissive materials appended.
        self.out.emissive_material_count += body.emissive;
        // 4.3: each material reuses the first level material naming the same
        // tag when both `imported material index` are NONE; else appended.
        let mut remap = Vec::with_capacity(body.materials.len());
        for (mi, key) in body.materials.iter().enumerate() {
            let found = (key.1 == -1)
                .then(|| self.out.material_keys.iter().position(|q| q.1 == -1 && same_tag(&q.0, &key.0)))
                .flatten();
            let index = found.unwrap_or_else(|| {
                self.out.material_keys.push(key.clone());
                model.materials.push(body.model.materials.get(mi).cloned().unwrap_or_default());
                self.out.material_keys.len() - 1
            });
            remap.push(index as u16);
        }
        // 4.4: each mesh, its compression info and definition.
        let entry = &mut self.out.prefab_bsps[pi as usize];
        entry.first_mesh = model.meshes.len() as u16;
        entry.first_compression = model.compression_info_count as u16;
        entry.first_definition = model.definitions.len() as u16;
        entry.mesh_count = body.model.meshes.len() as u16;
        entry.material_remap = remap;
        entry.emissive_material_count = body.emissive;
        for (m, mesh) in body.model.meshes.iter().enumerate() {
            let mesh_index = model.meshes.len() as u16;
            let compression_index = model.compression_info_count as u16;
            // `mesh flags` = `per-instance lighting` | the source's bits 8,
            // 9, 12, 13 (positions and texcoords); vertex colour and `no
            // lightmap` are cleared. Vertex type, PRT type, lighting policy
            // and index type are copied.
            model.meshes.push(MeshInfo { has_vertex_color: false, has_per_instance_lighting: true, has_no_lightmap: false, ..*mesh });
            self.out.mesh_budgets.push(body.budgets.get(m).copied().unwrap_or_default());
            model.compression_info_count += 1;
            let mut definition: InstanceDefinitionInfo = body.model.definitions.get(m).cloned().unwrap_or_default();
            definition.mesh = Some(mesh_index);
            definition.compression_index = Some(compression_index);
            model.definitions.push(definition);
        }
    }

    /// Every reference: each prefab instance appended (`n + Σ C_k + j`) and
    /// put in the clusters it touches. Returns the first merged index and
    /// the count.
    fn append_instances(&mut self, pi: u16, r: &TagStruct<'_>, reference_matrix: &RealMatrix4x3, transform: &RealMatrix4x3) -> (u32, u32) {
        let first_instance = self.model.instances.len() as u32;
        let entry = self.out.prefab_bsps[pi as usize].clone();
        let override_flags = int(r, "override flags") as u16;
        let flags_mask = int(r, "instance flags Mask") as u16;
        let policy_mask = int(r, "instance policy mask") as u16;
        let reference_name = r.read_string_id("name").unwrap_or_default();
        let lightmapping = r.read_enum_option("override lightmapping policy").map(|n| LightmappingPolicy::from_name(&n));
        let body_index = pi as usize;
        let mut count = 0u32;
        for j in 0..self.bodies[body_index].model.instances.len() {
            let body = &self.bodies[body_index];
            // The instance's own `mesh_index` names the prefab mesh; one past
            // the prefab's meshes ends the reference.
            let Some(m) = body.instance_meshes.get(j).and_then(|&m| u16::try_from(m & 0xFFFF).ok()).filter(|&m| m < entry.mesh_count) else {
                self.out.warnings.push(format!("{}: instance {j} names mesh past the prefab's: stopped", entry.bsp.path));
                break;
            };
            let src = &body.model.instances[j];
            let mut extra = body.extras.get(j).copied().unwrap_or_default();
            // flags = (inst & (override | !mask)) | (override & mask)
            let bits = (override_flags & flags_mask) | ((override_flags | !flags_mask) & extra.raw_flags);
            extra.raw_flags = bits;
            let mut info = InstanceInfo {
                definition: Some(entry.first_definition + m),
                transform: matrix_multiply(transform, &src.transform),
                flags: flags_by_name(&body.flag_options, bits),
                world_sphere_center: matrix_transform_point(transform, src.world_sphere_center),
                world_sphere_radius: src.world_sphere_radius * reference_matrix.scale,
                mesh: Some(entry.first_mesh + m),
                compression_index: Some(entry.first_compression + m),
                name: format!("{reference_name}||{}", src.name),
                ..src.clone()
            };
            // Policies, by `instance policy mask` bit.
            if policy_mask & 1 != 0 {
                extra.pathfinding_policy = int(r, "override pathfinding policy") as i8;
            }
            if policy_mask & 2 != 0
                && let Some(l) = lightmapping
            {
                info.lightmapping_policy = l;
            }
            if policy_mask & 4 != 0 {
                extra.imposter_policy = int(r, "override imposter policy") as i8;
            }
            if policy_mask & 8 != 0 {
                extra.lightmap_resolution_scale = r.read_real("override lightmap resolution scale").unwrap_or(0.0);
            }
            if policy_mask & 0x10 != 0 {
                let distance = r.read_real("override imposter transition distance").unwrap_or(0.0);
                info.imposter_transition_distance = distance;
                extra.authored_imposter_transition_distance = distance;
            }
            if policy_mask & 0x40 != 0 {
                extra.imposter_brightness = r.read_real("override imposter brightness").unwrap_or(0.0);
            }
            if policy_mask & 0x20 != 0 {
                // A real field converted to the integer channel mask.
                extra.light_channels = r.read_real("override light channel flags").unwrap_or(0.0) as i32 as u32;
            }
            // Bounds: the stored box's corners through the reference's own
            // matrix.
            extra.bounds = transform_bounds(reference_matrix, &extra.bounds);
            let index = self.model.instances.len();
            self.model.instances.push(info);
            self.out.instance_extras.push(extra);
            if self.add_instance_to_clusters(index) {
                self.out.instances_bucketed += 1;
            } else {
                self.out.instances_unbucketed += 1;
            }
            count += 1;
        }
        (first_instance, count)
    }

    /// `add_instance_to_clusters` (M `0x140154F40`): 5×5×5 points over the
    /// instance's bounds, each located in the level's collision BSP; every
    /// cluster reached gets the instance in its mesh's bucket for the
    /// instance's definition (a new bucket when none). False without a
    /// collision.
    fn add_instance_to_clusters(&mut self, index: usize) -> bool {
        let Some(collision) = self.collision else { return false };
        let b = self.out.instance_extras[index].bounds;
        let mut hit = vec![false; self.model.clusters.len()];
        for x in 0..5 {
            for y in 0..5 {
                for z in 0..5 {
                    let at = |axis: usize, k: i32| (b[axis].upper - b[axis].lower) * (k as f32 * 0.25) + b[axis].lower;
                    let p = RealPoint3d { x: at(0, x), y: at(1, y), z: at(2, z) };
                    let Some(leaf) = collision.bsp3d_test_point(p) else { continue };
                    let Some(&cluster) = self.model.leaves.get(leaf as usize) else { continue };
                    if cluster != NO_CLUSTER
                        && let Some(h) = hit.get_mut(cluster as usize)
                    {
                        *h = true;
                    }
                }
            }
        }
        let definition = self.model.instances[index].definition;
        let definition_mesh = definition.and_then(|d| self.model.definitions.get(d as usize)).and_then(|d| d.mesh);
        for c in (0..hit.len()).filter(|&c| hit[c]) {
            let Some(mesh) = self.model.clusters[c].mesh else { continue };
            // The bucket lives on the cluster's mesh: every cluster drawing
            // that mesh sees it.
            for cluster in self.model.clusters.iter_mut().filter(|k| k.mesh == Some(mesh)) {
                let bucket = match cluster.instance_buckets.iter().position(|bk| bk.definition == definition) {
                    Some(i) => &mut cluster.instance_buckets[i],
                    None => {
                        cluster.instance_buckets.push(InstanceBucket { mesh: definition_mesh, definition, instances: Vec::new() });
                        cluster.instance_buckets.last_mut().expect("just pushed")
                    }
                };
                bucket.instances.push(index as u16);
            }
        }
        true
    }
}

/// The prefab meshes' geometry, for a BSP drawn from its structure's own
/// `render geometry` (no valid lightmap): that block holds only the level's
/// meshes, so each prefab BSP's meshes are read from it and appended at
/// their merged indices, owned by their merged definitions, their parts'
/// materials re-pointed through the merge. A lightmap copy already holds
/// them (`Lbsp.imported geometry`), so nothing is done for one. Returns what
/// could not be read.
pub fn prefab_geometry_append_halo4(p: &BackendTags, merge: &StructurePrefabMerge, geometry: &mut LevelGeometry) -> Vec<String> {
    let mut warnings = Vec::new();
    if geometry.source != GeometrySource::Structure {
        return warnings;
    }
    let game = p.game();
    for entry in &merge.prefab_bsps {
        let tag = match p.read_tag_shared("scenario_structure_bsp", &entry.bsp.path) {
            Ok(t) => t,
            Err(e) => {
                warnings.push(format!("{}: {e}", entry.bsp.path));
                continue;
            }
        };
        let prefab = match structure_bsp_read(&tag, game).and_then(|m| level_geometry_read_with(&tag, &m, None)) {
            Ok(g) => g,
            Err(e) => {
                warnings.push(format!("{}: {e}", entry.bsp.path));
                continue;
            }
        };
        for (m, mut mesh) in prefab.meshes.into_iter().enumerate().take(entry.mesh_count as usize) {
            mesh.owner = MeshOwner::InstanceDefinition(entry.first_definition + m as u16);
            for part in &mut mesh.parts {
                part.material_index = entry.material_remap.get(part.material_index as usize).copied().unwrap_or(part.material_index);
            }
            let at = entry.first_mesh as usize + m;
            if geometry.meshes.len() <= at {
                geometry.meshes.resize_with(at + 1, Default::default);
            }
            geometry.meshes[at] = mesh;
        }
    }
    warnings
}
