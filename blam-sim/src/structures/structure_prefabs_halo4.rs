//! Halo 4's prefab merge: a level BSP's `external references` (prefab
//! bodies) appended to its instances, meshes, compression infos, instance
//! definitions and materials, as the engine does when it loads a level BSP
//! from loose tags. No Ares counterpart (Halo 3 has no prefabs); the rules
//! are Halo 4's own `structure_bsp_definitions.cpp`, and Halo 2
//! Anniversary's are the same.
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
//!    `0x140151AB0`) walks the references ([`structure_prefab_merge_halo4`]);
//! 4. the instance groups are rebuilt over every instance
//!    (`structure_bsp_build_instance_groups` M `0x1402FE700`, forced:
//!    `structures::structure_instance_groups_halo4`);
//! 5. `flags` gain `external references converted to io`, and
//!    `Instance Geometry Tag Instance Count` (+680) = the instance count.
//!
//! The lightmap tag (`Lbsp`) is stored merged in the kit: its instances and
//! `imported geometry` follow this merge's order (1-h4 §10.3: the research's
//! simulation matched 186,198 of 186,198 lightmap instance records over 217
//! BSPs), so its validity checks 3–6 hold only after it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::real_math::basis_apply;
use blam_tags::math::{RealBounds, RealMatrix4x3, RealPoint3d, RealVector3d};
use blam_tags_definitions::runtime::TagReference;

use crate::physics::collisions::BspCollision;
use crate::structures::structures::{
    CompressionBounds, ImposterPolicy, InstanceBucket, InstanceFlagBits, InstanceInfo, LightmappingPolicy, MeshInfo, StructureBspModel,
    block_len, owned,
};
use crate::tag_files::{TagLoadError, Tags};

/// A merge stops appending a prefab's meshes once the level would hold this
/// many (`Prefab: Skipping %s's %d meshes, we already have %d/%d.`).
pub const MAXIMUM_STRUCTURE_MESHES: usize = 2048;

/// References nested deeper than this are not followed (`Recursion depth at
/// %s is exceeds max prefab recursion depth of %i!`).
pub const MAXIMUM_PREFAB_DEPTH: u32 = 6;

/// The values of an instance that [`InstanceInfo`] does not carry as they
/// were authored, for every instance after the merge.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InstanceExtra {
    /// `bounds x0…z1` (+80): the level's own as stored; a prefab instance's
    /// is the box of its stored bounds' eight corners through the
    /// reference's matrix.
    pub bounds: [RealBounds; 3],
    /// `flags` (+54) as bits (`instanced_geometry_flags`).
    pub raw_flags: u16,
    /// `imposter policy` (+134) as stored; [`InstanceInfo::imposter_policy`]
    /// is the same by its meaning.
    pub imposter_policy: i8,
    /// Authored transition distance after prefab overrides, before the
    /// group builder fills in its runtime default on `InstanceInfo`.
    pub authored_imposter_transition_distance: f32,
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
    /// Its index in the level's own `external references`; a nested one has
    /// that of the reference it came with.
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
#[derive(Debug, Clone)]
pub struct PrefabBsp {
    pub bsp: TagReference,
    /// The prefab's own structure, held through the merge and Havok assembly.
    pub form: Arc<StructureBspModel>,
    /// Its mesh `m` is merged mesh `first_mesh + m`, compression info
    /// `first_compression + m` and instance definition `first_definition +
    /// m`.
    pub first_mesh: u16,
    pub first_compression: u16,
    pub first_definition: u16,
    pub mesh_count: u16,
    /// Prefab material → merged material.
    pub material_remap: Vec<u16>,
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

/// What the merge did. The merged data itself is in the
/// [`StructureBspModel`] beside it.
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
    /// What was left out, and why.
    pub warnings: Vec<String>,
}

/// Where a prefab's data went in the loaded BSP. The source structure is
/// needed only while assembling the BSP.
#[derive(Debug, Clone)]
pub struct MergedPrefabBsp {
    pub bsp: TagReference,
    pub first_mesh: u16,
    pub first_compression: u16,
    pub first_definition: u16,
    pub mesh_count: u16,
    pub material_remap: Vec<u16>,
}

/// The prefab merge report kept by a loaded BSP.
#[derive(Debug, Clone, Default)]
pub struct StructurePrefabReport {
    pub ran: bool,
    pub own: OwnCounts,
    /// In traversal order, including references that were skipped.
    pub references: Vec<PrefabReference>,
    /// In first-reference order; indexed by [`PrefabReferenceOutcome::Merged`].
    pub prefab_bsps: Vec<MergedPrefabBsp>,
    pub warnings: Vec<String>,
    /// Only the authored fields needed if the BSP's imposters are read again.
    pub(crate) imposter_inputs: Box<[PrefabImposterInput]>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefabImposterInput {
    pub policy: i8,
    pub transition_distance: f32,
    pub brightness: f32,
}

impl StructurePrefabMerge {
    /// The source forms are kept separately until all BSP jobs have finished:
    /// another BSP may still use the same prefab.
    pub(crate) fn into_report(self) -> (StructurePrefabReport, Vec<Arc<StructureBspModel>>) {
        let (prefab_bsps, forms) = self.prefab_bsps.into_iter().map(|prefab| {
            (MergedPrefabBsp {
                bsp: prefab.bsp,
                first_mesh: prefab.first_mesh,
                first_compression: prefab.first_compression,
                first_definition: prefab.first_definition,
                mesh_count: prefab.mesh_count,
                material_remap: prefab.material_remap,
            }, prefab.form)
        }).unzip();
        let imposter_inputs = self.instance_extras.into_iter().map(|extra| PrefabImposterInput {
            policy: extra.imposter_policy,
            transition_distance: extra.authored_imposter_transition_distance,
            brightness: extra.imposter_brightness,
        }).collect();
        let report = StructurePrefabReport {
            ran: self.ran,
            own: self.own,
            references: self.references,
            prefab_bsps,
            warnings: self.warnings,
            imposter_inputs,
        };
        (report, forms)
    }
}

/// What a merge reads of a structure tag beyond its [`StructureBspModel`]: as
/// the level's own or as a prefab's.
#[derive(Debug, Default)]
pub(crate) struct PrefabMergeInputs {
    /// The flags test of the merge.
    merges: bool,
    /// The options' bits in this tag's instance `flags`.
    flag_bits: InstanceFlagBits,
    /// By instance.
    extras: Vec<InstanceExtra>,
    /// By instance, its `mesh_index` (+60) as stored: the merge maps that and
    /// not the mesh of the instance's definition.
    instance_meshes: Vec<u16>,
    /// By mesh.
    budgets: Vec<MeshBudget>,
    /// By material, its `imported material index`.
    imported_materials: Vec<i32>,
    references: Vec<ExternalReference>,
    /// `(DEPRECATED) environment objects`: counted only.
    deprecated_objects: usize,
}

/// An `external references` element as stored.
#[derive(Debug)]
struct ExternalReference {
    prefab: Option<TagReference>,
    name: String,
    matrix: RealMatrix4x3,
    override_flags: u16,
    flags_mask: u16,
    overrides: Overrides,
}

/// The values a reference gives every instance of its prefab, those whose bit
/// `instance policy mask` has set. Its pathfinding policy (bit 0) and lightmap
/// resolution (bit 3) are for the tools that bake a level.
#[derive(Debug)]
struct Overrides {
    lightmapping_policy: Option<LightmappingPolicy>,
    imposter_policy: Option<i8>,
    imposter_transition_distance: Option<f32>,
    light_channels: Option<u32>,
    imposter_brightness: Option<f32>,
}

impl PrefabMergeInputs {
    /// `budgets`: of the tag's meshes, in their order.
    pub(super) fn read(root: &TagStruct<'_>, flag_bits: InstanceFlagBits, budgets: Vec<MeshBudget>) -> Self {
        let instances = root.elements("instanced geometry instances");
        Self {
            merges: root.has_flag("flags", "has instance groups") && !root.has_flag("flags", "external references converted to io"),
            flag_bits,
            extras: instances.iter().map(InstanceExtra::read).collect(),
            instance_meshes: instances.iter().map(|instance| instance.int("mesh_index") as u16).collect(),
            budgets,
            imported_materials: root.elements("materials").iter().map(|m| m.int_or("imported material index", -1) as i32).collect(),
            references: root.elements("external references").iter().map(ExternalReference::read).collect(),
            deprecated_objects: block_len(root, "(DEPRECATED) environment objects"),
        }
    }

    pub(super) fn heap_bytes(&self) -> usize {
        size_of_val(&*self.extras)
            + size_of_val(&*self.instance_meshes)
            + size_of_val(&*self.budgets)
            + size_of_val(&*self.imported_materials)
            + size_of_val(&*self.references)
    }
}

impl InstanceExtra {
    fn read(instance: &TagStruct<'_>) -> Self {
        let axis = |lower: &str, upper: &str| RealBounds { lower: instance.real(lower), upper: instance.real(upper) };
        Self {
            bounds: [axis("bounds x0", "bounds x1"), axis("bounds y0", "bounds y1"), axis("bounds z0", "bounds z1")],
            raw_flags: instance.int("flags") as u16,
            imposter_policy: instance.int("imposter policy") as i8,
            authored_imposter_transition_distance: instance.real("imposter transition complete distance"),
            imposter_brightness: instance.real("imposter brightness"),
        }
    }
}

impl ExternalReference {
    fn read(reference: &TagStruct<'_>) -> Self {
        Self {
            prefab: reference.reference("prefab reference").map(owned),
            name: reference.string_id("name").to_owned(),
            matrix: RealMatrix4x3 {
                scale: reference.real_or("scale", 1.0),
                forward: reference.read_vec3("forward"),
                left: reference.read_vec3("left"),
                up: reference.read_vec3("up"),
                position: reference.read_point3d("position"),
            },
            override_flags: reference.int("override flags") as u16,
            flags_mask: reference.int("instance flags Mask") as u16,
            overrides: Overrides::read(reference),
        }
    }
}

impl Overrides {
    fn read(reference: &TagStruct<'_>) -> Self {
        let mask = reference.int("instance policy mask");
        let given = |bit: u32| mask >> bit & 1 == 1;
        Self {
            lightmapping_policy: given(1)
                .then(|| reference.read_enum_option("override lightmapping policy").map(|name| LightmappingPolicy::from_name(&name)))
                .flatten(),
            imposter_policy: given(2).then(|| reference.int("override imposter policy") as i8),
            imposter_transition_distance: given(4).then(|| reference.real("override imposter transition distance")),
            // A real field, converted to the integer mask of channels.
            light_channels: given(5).then(|| reference.real("override light channel flags") as i32 as u32),
            imposter_brightness: given(6).then(|| reference.real("override imposter brightness")),
        }
    }
}

const IDENTITY: RealMatrix4x3 = RealMatrix4x3 {
    scale: 1.0,
    forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
    left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
    up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
    position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
};

fn rotate(m: &RealMatrix4x3, v: [f32; 3]) -> [f32; 3] {
    basis_apply(&[m.forward.to_array(), m.left.to_array(), m.up.to_array()], v)
}

/// `matrix4x3_transform_point`: scale · (rotation · p) + position.
fn transform_point(m: &RealMatrix4x3, p: RealPoint3d) -> RealPoint3d {
    let [x, y, z] = rotate(m, [p.x, p.y, p.z]);
    RealPoint3d { x: m.scale * x + m.position.x, y: m.scale * y + m.position.y, z: m.scale * z + m.position.z }
}

/// `matrix4x3_multiply(a, b)` (M `0x1401EAFA0`): `a ∘ b`.
fn multiply(a: &RealMatrix4x3, b: &RealMatrix4x3) -> RealMatrix4x3 {
    let axis = |v: RealVector3d| {
        let [i, j, k] = rotate(a, v.to_array());
        RealVector3d { i, j, k }
    };
    RealMatrix4x3 {
        scale: a.scale * b.scale,
        forward: axis(b.forward),
        left: axis(b.left),
        up: axis(b.up),
        position: transform_point(a, b.position),
    }
}

/// The box of `b`'s eight corners through `m` (the merge's bounds rule).
fn transform_bounds(m: &RealMatrix4x3, b: &[RealBounds; 3]) -> [RealBounds; 3] {
    let mut out = [RealBounds { lower: f32::MAX, upper: -f32::MAX }; 3];
    for corner in 0..8 {
        let pick = |axis: usize| if (corner >> axis) & 1 == 0 { b[axis].lower } else { b[axis].upper };
        let p = transform_point(m, RealPoint3d { x: pick(0), y: pick(1), z: pick(2) });
        for (o, v) in out.iter_mut().zip([p.x, p.y, p.z]) {
            o.lower = o.lower.min(v);
            o.upper = o.upper.max(v);
        }
    }
    out
}

/// Two material references name the same tag (group and path, the path
/// without regard to case).
fn same_tag(a: &TagReference, b: &TagReference) -> bool {
    a.group == b.group && a.path.eq_ignore_ascii_case(&b.path)
}

/// A mesh without a compression info of its own.
const NO_BOUNDS: CompressionBounds = CompressionBounds { position: [[0.0; 2]; 3], texcoord: [[0.0; 2]; 2] };

/// `model` with its prefabs, as the engine merges them when it loads a level
/// BSP from loose tags, and what the merge did. `None` in the games without
/// prefabs. `collision` is the BSP's own: it says which clusters a prefab's
/// instance lies in (`add_instance_to_clusters`).
///
/// The merged model holds every instance, definition, mesh and material;
/// `compression_info_count` and `instance_geometry_tag_instance_count` are the
/// merged counts, and `external_reference_count` is 0 (the engine's `external
/// references converted to io`: the merge has run). Its instance groups are
/// still the stored ones: rebuild them next
/// (`structure_instance_groups_build_halo4`). The lightmap is checked after
/// the merge, against the merged counts.
pub fn structure_prefab_merge_halo4(
    tags: &Tags,
    model: &StructureBspModel,
    collision: &BspCollision,
) -> Option<(StructureBspModel, StructurePrefabMerge)> {
    structure_prefab_merge_halo4_with_dependencies(tags, model, collision, None)
}

/// Also collects the tags consulted, including named tags that did not load.
pub(crate) fn structure_prefab_merge_halo4_with_dependencies(
    tags: &Tags,
    model: &StructureBspModel,
    collision: &BspCollision,
    dependencies: Option<&mut Vec<TagReference>>,
) -> Option<(StructureBspModel, StructurePrefabMerge)> {
    match model.game {
        GameId::Halo4 | GameId::Halo2Amp => {}
        GameId::HaloCe
        | GameId::Halo2
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => return None,
    }
    let inputs = &model.merge_inputs;
    let mut merge = StructurePrefabMerge {
        ran: inputs.merges,
        own: OwnCounts {
            instances: model.instances.len(),
            meshes: model.meshes.len(),
            compression_infos: model.compression_info_count,
            materials: model.materials.len(),
            definitions: model.definitions.len(),
            external_references: inputs.references.len(),
        },
        instance_extras: inputs.extras.clone(),
        mesh_budgets: inputs.budgets.clone(),
        ..Default::default()
    };
    merge.instance_extras.resize(model.instances.len(), InstanceExtra::default());
    merge.mesh_budgets.resize(model.meshes.len(), MeshBudget::default());
    let mut merged = model.clone();
    if !merge.ran {
        return Some((merged, merge));
    }
    // The references are appended once: the merged model has none left.
    merged.merge_inputs = Arc::default();
    let mut imported_materials = inputs.imported_materials.clone();
    imported_materials.resize(merged.materials.len(), -1);
    let mut builder = Builder {
        tags,
        model: merged,
        collision,
        merge,
        imported_materials,
        palette: HashMap::new(),
        dependencies,
        seen_dependencies: HashSet::new(),
    };
    builder.add_references(&inputs.references, &IDENTITY, 0, None);
    let Builder { model: mut merged, merge, .. } = builder;
    merged.instance_geometry_tag_instance_count = Some(merged.instances.len() as i32);
    merged.external_reference_count = 0;
    Some((merged, merge))
}

/// The merge's working state.
struct Builder<'a> {
    tags: &'a Tags,
    model: StructureBspModel,
    collision: &'a BspCollision,
    merge: StructurePrefabMerge,
    /// The `imported material index` of every material of `model`: with its
    /// tag the key that the material merge compares.
    imported_materials: Vec<i32>,
    /// Distinct prefab BSPs by lower-case path: their [`PrefabBsp`] index.
    palette: HashMap<String, u16>,
    dependencies: Option<&'a mut Vec<TagReference>>,
    seen_dependencies: HashSet<TagReference>,
}

impl Builder<'_> {
    /// `PrefabBuilder::AddExternalReferencesToBSP` over the `external
    /// references` of one tag, composed with `parent`. `top`: the level's own
    /// reference these came with.
    fn add_references(&mut self, references: &[ExternalReference], parent: &RealMatrix4x3, depth: u32, top: Option<u16>) {
        if depth > MAXIMUM_PREFAB_DEPTH && !references.is_empty() {
            self.merge.warnings.push(format!("prefab recursion deeper than {MAXIMUM_PREFAB_DEPTH}: skipped"));
            return;
        }
        for (n, reference) in references.iter().enumerate() {
            // Whoever gave up on this level does not wait for its prefabs.
            if self.tags.is_cancelled() {
                return;
            }
            let transform = multiply(parent, &reference.matrix);
            let top_index = top.unwrap_or(n as u16);
            let (Ok(outcome) | Err(outcome)) = self.add_reference(reference, &transform);
            self.merge.references.push(PrefabReference {
                top_index,
                depth,
                name: reference.name.clone(),
                prefab: reference.prefab.clone(),
                transform,
                outcome,
                override_flags: reference.override_flags,
                flags_mask: reference.flags_mask,
            });

            // The prefab BSP's own references, pre-order.
            if let PrefabReferenceOutcome::Merged { prefab_bsp, .. } = outcome {
                let nested = Arc::clone(&self.merge.prefab_bsps[usize::from(prefab_bsp)].form.merge_inputs);
                self.add_references(&nested.references, &transform, depth + 1, Some(top_index));
            }
        }
    }

    /// One reference: its prefab, that one's BSP, and the instances of it.
    /// `Err`: why it was left out.
    fn add_reference(
        &mut self,
        reference: &ExternalReference,
        transform: &RealMatrix4x3,
    ) -> Result<PrefabReferenceOutcome, PrefabReferenceOutcome> {
        let bsp = self.bsp_of(reference)?;
        let known = self.palette.get(&bsp.path.to_ascii_lowercase()).copied();
        let form = match known {
            Some(prefab_bsp) => Arc::clone(&self.merge.prefab_bsps[usize::from(prefab_bsp)].form),
            None => {
                self.depend_on(&bsp);
                match self.tags.runtime::<StructureBspModel>(&bsp, &()) {
                    Ok(form) => form,
                    Err(error) => {
                        self.warn(reference, &error);
                        return Err(PrefabReferenceOutcome::NoBsp);
                    }
                }
            }
        };
        if self.model.meshes.len() + form.meshes.len() >= MAXIMUM_STRUCTURE_MESHES {
            let (more, held) = (form.meshes.len(), self.model.meshes.len());
            self.merge.warnings.push(format!("{}: skipped its {more} meshes, the level has {held} of {MAXIMUM_STRUCTURE_MESHES}", bsp.path));
            return Err(PrefabReferenceOutcome::MeshLimit);
        }
        let prefab_bsp = known.unwrap_or_else(|| self.append_body(bsp, &form));
        let (first_instance, instance_count) = self.append_instances(prefab_bsp, &form, reference, transform);

        // The engine appends the prefab's environment objects to the level
        // (`PrefabBuilder::AddEnvironmentObjectsToBSP` M `0x140151730`). No
        // prefab BSP of the kit has any (2-h4 §1.5).
        let objects = form.environment_objects.len().max(form.merge_inputs.deprecated_objects);
        if objects > 0 {
            let path = &self.merge.prefab_bsps[usize::from(prefab_bsp)].bsp.path;
            self.merge.warnings.push(format!("{path}: {objects} prefab environment objects not merged"));
        }
        Ok(PrefabReferenceOutcome::Merged { prefab_bsp, first_instance, instance_count })
    }

    /// The BSP of the prefab that `reference` names.
    fn bsp_of(&mut self, reference: &ExternalReference) -> Result<TagReference, PrefabReferenceOutcome> {
        let prefab = reference.prefab.as_ref().ok_or(PrefabReferenceOutcome::NoPrefab)?;
        self.depend_on(prefab);
        let tag = match self.tags.tag(prefab) {
            Ok(tag) => tag,
            Err(error) => {
                self.warn(reference, &error);
                return Err(PrefabReferenceOutcome::NoPrefab);
            }
        };
        tag.root().reference("bsp reference").map(owned).ok_or(PrefabReferenceOutcome::NoBsp)
    }

    fn depend_on(&mut self, tag: &TagReference) {
        if let Some(dependencies) = &mut self.dependencies
            && self.seen_dependencies.insert(tag.clone())
        {
            dependencies.push(tag.clone());
        }
    }

    fn warn(&mut self, reference: &ExternalReference, error: &TagLoadError) {
        self.merge.warnings.push(format!("prefab `{}`: {error}", reference.name));
    }

    /// The first reference to a prefab BSP: pad the compression infos, merge
    /// its materials, and append each of its meshes with its compression info
    /// and instance definition (`append_render_geo_to_render_geo` M
    /// `0x1401553B0`). Gives its index in the merge's prefab BSPs.
    fn append_body(&mut self, bsp: TagReference, form: &Arc<StructureBspModel>) -> u16 {
        let model = &mut self.model;
        // 4.1: compression infos padded to the mesh count.
        if model.compression.len() < model.meshes.len() {
            model.compression.resize(model.meshes.len(), NO_BOUNDS);
        }
        // 4.3: each material reuses the first level material naming the same
        // tag when both `imported material index` are NONE; else appended.
        let mut material_remap = Vec::with_capacity(form.materials.len());
        for (m, material) in form.materials.iter().enumerate() {
            let imported = form.merge_inputs.imported_materials.get(m).copied().unwrap_or(-1);
            let found = (imported == -1)
                .then(|| model.materials.iter().zip(&self.imported_materials).position(|(own, &at)| at == -1 && same_tag(own, material)))
                .flatten();
            let index = found.unwrap_or_else(|| {
                model.materials.push(material.clone());
                self.imported_materials.push(imported);
                model.materials.len() - 1
            });
            material_remap.push(index as u16);
        }
        // 4.4: each mesh, its compression info and definition.
        let (first_mesh, first_compression) = (model.meshes.len() as u16, model.compression.len() as u16);
        let first_definition = model.definitions.len() as u16;
        for (m, mesh) in form.meshes.iter().enumerate() {
            // `mesh flags` = `per-instance lighting` | the source's bits 8,
            // 9, 12, 13 (positions and texcoords); vertex color and `no
            // lightmap` are cleared. Vertex type, PRT type, lighting policy
            // and index type are copied.
            model.meshes.push(MeshInfo { has_vertex_color: false, has_per_instance_lighting: true, has_no_lightmap: false, ..*mesh });
            self.merge.mesh_budgets.push(form.merge_inputs.budgets.get(m).copied().unwrap_or_default());
            model.compression.push(form.compression.get(m).copied().unwrap_or(NO_BOUNDS));
            let mut definition = form.definitions.get(m).cloned().unwrap_or_default();
            definition.mesh = Some(first_mesh + m as u16);
            definition.compression_index = Some(first_compression + m as u16);
            // Its collision surfaces name the prefab's meshes.
            for (mesh, _) in definition.surfaces.triangles.iter_mut() {
                *mesh = mesh.saturating_add(first_mesh);
            }
            model.definitions.push(definition);
        }
        model.compression_info_count = model.compression.len() as u32;

        let index = self.merge.prefab_bsps.len() as u16;
        self.palette.insert(bsp.path.to_ascii_lowercase(), index);
        self.merge.prefab_bsps.push(PrefabBsp {
            bsp,
            form: Arc::clone(form),
            first_mesh,
            first_compression,
            first_definition,
            mesh_count: form.meshes.len() as u16,
            material_remap,
        });
        index
    }

    /// Every reference: each prefab instance appended (`n + Σ C_k + j`) and
    /// put in the clusters it touches. Returns the first merged index and
    /// the count.
    fn append_instances(
        &mut self,
        prefab_bsp: u16,
        form: &StructureBspModel,
        reference: &ExternalReference,
        transform: &RealMatrix4x3,
    ) -> (u32, u32) {
        let first_instance = self.model.instances.len();
        let prefab = &self.merge.prefab_bsps[usize::from(prefab_bsp)];
        let (first_mesh, first_compression, first_definition) = (prefab.first_mesh, prefab.first_compression, prefab.first_definition);
        let (override_flags, flags_mask, overrides) = (reference.override_flags, reference.flags_mask, &reference.overrides);
        let inputs = &form.merge_inputs;
        for (j, src) in form.instances.iter().enumerate() {
            // The instance's own `mesh_index` names the prefab mesh; one past
            // the prefab's meshes ends the reference.
            let Some(m) = inputs.instance_meshes.get(j).copied().filter(|&m| usize::from(m) < form.meshes.len()) else {
                let path = &self.merge.prefab_bsps[usize::from(prefab_bsp)].bsp.path;
                self.merge.warnings.push(format!("{path}: instance {j} names mesh past the prefab's: stopped"));
                break;
            };
            let mut extra = inputs.extras.get(j).copied().unwrap_or_default();
            extra.raw_flags = (override_flags & flags_mask) | ((override_flags | !flags_mask) & extra.raw_flags);
            // Bounds: the stored box's corners through the reference's own
            // matrix, not its parents'.
            extra.bounds = transform_bounds(&reference.matrix, &extra.bounds);
            let mut info = InstanceInfo {
                definition: Some(first_definition + m),
                transform: multiply(transform, &src.transform),
                flags: inputs.flag_bits.named(u64::from(extra.raw_flags)),
                world_sphere_center: transform_point(transform, src.world_sphere_center),
                world_sphere_radius: src.world_sphere_radius * reference.matrix.scale,
                mesh: Some(first_mesh + m),
                compression_index: Some(first_compression + m),
                name: format!("{}||{}", reference.name, src.name),
                ..src.clone()
            };
            if let Some(policy) = overrides.lightmapping_policy {
                info.lightmapping_policy = policy;
            }
            if let Some(policy) = overrides.imposter_policy {
                info.imposter_policy = ImposterPolicy::from_stored(i64::from(policy));
                extra.imposter_policy = policy;
            }
            if let Some(distance) = overrides.imposter_transition_distance {
                info.imposter_transition_distance = distance;
                extra.authored_imposter_transition_distance = distance;
            }
            if let Some(channels) = overrides.light_channels {
                info.light_channels = channels;
            }
            if let Some(brightness) = overrides.imposter_brightness {
                info.imposter_brightness = brightness;
                extra.imposter_brightness = brightness;
            }
            let index = self.model.instances.len();
            self.model.instances.push(info);
            self.merge.instance_extras.push(extra);
            self.add_instance_to_clusters(index, &extra.bounds);
        }
        (first_instance as u32, (self.model.instances.len() - first_instance) as u32)
    }

    /// `add_instance_to_clusters` (M `0x140154F40`): 5×5×5 points over the
    /// instance's bounds, each located in the level's collision BSP; every
    /// cluster reached gets the instance in its mesh's bucket for the
    /// instance's definition (a bucket of its own when none).
    fn add_instance_to_clusters(&mut self, index: usize, bounds: &[RealBounds; 3]) {
        let mut hit = vec![false; self.model.clusters.len()];
        let at = |axis: usize, step: u8| (bounds[axis].upper - bounds[axis].lower) * (f32::from(step) * 0.25) + bounds[axis].lower;
        for x in 0..5 {
            for y in 0..5 {
                for z in 0..5 {
                    let point = RealPoint3d { x: at(0, x), y: at(1, y), z: at(2, z) };
                    let leaf = self.collision.structure.bsp3d_test_point(point);
                    let cluster = leaf.and_then(|leaf| self.collision.cluster_of_leaf(leaf));
                    if let Some(hit) = cluster.and_then(|cluster| hit.get_mut(usize::from(cluster))) {
                        *hit = true;
                    }
                }
            }
        }
        let definition = self.model.instances[index].definition;
        let definition_mesh = definition.and_then(|d| self.model.definitions.get(usize::from(d))?.mesh);
        for c in (0..hit.len()).filter(|&c| hit[c]) {
            let Some(mesh) = self.model.clusters[c].mesh else { continue };
            // The bucket lives on the cluster's mesh: every cluster drawing
            // that mesh sees it.
            for cluster in self.model.clusters.iter_mut().filter(|cluster| cluster.mesh == Some(mesh)) {
                let buckets = &mut cluster.instance_buckets;
                match buckets.iter_mut().find(|bucket| bucket.definition == definition) {
                    Some(bucket) => bucket.instances.push(index as u16),
                    None => buckets.push(InstanceBucket { mesh: definition_mesh, definition, instances: vec![index as u16] }),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turned(scale: f32, position: [f32; 3]) -> RealMatrix4x3 {
        let [x, y, z] = position;
        RealMatrix4x3 {
            scale,
            forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            left: RealVector3d { i: -1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d { x, y, z },
        }
    }

    /// A reference in a prefab is placed by both matrices, the outer one
    /// last.
    #[test]
    fn nested_references_compose() {
        let (outer, inner) = (turned(2.0, [10.0, 0.0, 0.0]), turned(3.0, [1.0, 0.0, 0.0]));
        let both = multiply(&outer, &inner);
        assert_eq!(both.scale, 6.0);
        let p = RealPoint3d { x: 1.0, y: 2.0, z: 3.0 };
        assert_eq!(transform_point(&both, p), transform_point(&outer, transform_point(&inner, p)));
        assert_eq!(multiply(&IDENTITY, &inner), inner);
    }

    /// A turned box is as wide along x as it was along y.
    #[test]
    fn bounds_go_through_their_corners() {
        let side = |lower, upper| RealBounds { lower, upper };
        let out = transform_bounds(&turned(2.0, [1.0, 0.0, 0.0]), &[side(0.0, 1.0), side(0.0, 4.0), side(-1.0, 1.0)]);
        assert_eq!(out, [side(-7.0, 1.0), side(0.0, 2.0), side(-2.0, 2.0)]);
    }

    #[test]
    fn the_report_does_not_pin_a_prefabs_source_form() {
        let form = Arc::new(StructureBspModel::empty(GameId::Halo4, 0));
        let source = Arc::downgrade(&form);
        let merge = StructurePrefabMerge {
            ran: true,
            own: OwnCounts { external_references: 1, ..Default::default() },
            prefab_bsps: vec![PrefabBsp {
                bsp: TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: "prefab body".into() },
                form,
                first_mesh: 4,
                first_compression: 5,
                first_definition: 6,
                mesh_count: 1,
                material_remap: vec![2],
            }],
            ..Default::default()
        };

        let (report, forms) = merge.into_report();
        assert!(source.upgrade().is_some(), "other BSP jobs can reuse the source form");
        drop(forms);
        assert!(source.upgrade().is_none(), "the loaded BSP's report does not hold it");
        assert!(report.ran);
        assert_eq!(report.own.external_references, 1);
        let prefab = &report.prefab_bsps[0];
        assert_eq!(prefab.bsp.path, "prefab body");
        assert_eq!((prefab.first_mesh, prefab.first_compression, prefab.first_definition, prefab.mesh_count), (4, 5, 6, 1));
        assert_eq!(prefab.material_remap, [2]);
    }
}
