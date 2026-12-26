//! The decals Halo: Reach's effects leave on a level, drawn as the placed ones
//! are ([`decals`](crate::effects::decals)): the same materials, vertices and
//! stages, right after them in every pass (Reach MCC Sapien 0x1404FDE90). Which
//! ones stand is the pool's to say
//! ([`effect_decals_reach`](blam_sim::structures::effect_decals_reach)).
//!
//! - **Buffers.** The load makes the material of every decal the level's effects
//!   can leave, and for each one mesh without triangles of its own and
//!   16 instances of it. The decals of one material share that mesh; a
//!   draw takes its decal's range of the indices. Only what came is packed, and
//!   only a mesh whose decals changed is uploaded again.
//! - **Order.** The pool's (0x1404FE760). Decals of all materials go into one
//!   stage until a material has no instance left; the next stage begins there.
//! - **Shown** (0x1404FE370). A system draws in a view that sees one of its
//!   clusters, whole until it decays and by its `distance fade range`; what is
//!   faded out isn't drawn (0x1408AF5F0).

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::effect_decals_reach::{EffectDecalDefinitions, EffectDecalSystem, EffectDecals};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{Aabb, BoundingSphere};
use blam_tags::render_geometry::{GeometryParams, IndexRange, VertexRange, build_render_geometry};

use crate::effects::decals::{
    DecalKey, DecalMeshes, DecalRules, PlacedMesh, ReachDecalRules, decal_key, decal_materials, decal_tags, distance_fade, mesh_desc, piece_transform,
    push_decals, reach_slot, sprite_constant, sprite_image,
};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lights_reach::carrier_shown;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, OverrideValue};
use crate::render::render_world::{DynamicMeshes, SimWorld};
use crate::render::views::game_views::ReachGame;
use crate::render_methods::render_method_submit::MaterialId;

/// How many decals of one material a stage draws.
const SLOTS: u32 = 16;

pub struct EffectDecalLayer {
    level: LoadedLevel,
    definitions: EffectDecalDefinitions,
    materials: HashMap<DecalKey, DecalBatchMesh>,
    /// The decals that stand, as their mesh takes them.
    packed: HashMap<DecalId, PackedDecal>,
    batches: Vec<Batch>,
    /// Of the pool, that the rest was made from.
    revision: u64,
}

/// The mesh of one material.
struct DecalBatchMesh {
    mesh: MeshId,
    /// Of its [`SLOTS`] instances.
    first_slot: u32,
    material: MaterialId,
    tags: DrawableTags,
    /// What it holds, in this order.
    held: Vec<DecalId>,
}

/// A decal system's serial, and the decal's index in its definition.
type DecalId = (u64, u16);

struct PackedDecal {
    key: DecalKey,
    vertices: Vec<u8>,
    vertex_count: u32,
    indices: Vec<u32>,
    sprite: Option<[f32; 4]>,
}

/// What one stage can draw.
#[derive(Default)]
struct Batch {
    overrides: Arc<DrawOverrides>,
    decals: Vec<BatchedDecal>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct BatchedDecal {
    slot: u32,
    tags: DrawableTags,
    /// Its system among those that stand, and itself in that.
    at: (usize, usize),
}

impl EffectDecalLayer {
    /// `None`: no effect of the level leaves a decal.
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let definitions = EffectDecalDefinitions::load(cx.tags, cx.effects.runnable().decals.iter().cloned());
        let mut asked = HashSet::new();
        let mut wanted = Vec::new();
        for (system, definition) in (0u16..).zip(definitions.list()) {
            for (decal, laid) in (0u16..).zip(&definition.system.decals) {
                let keys = laid.sprites().into_iter().map(|sprite| (system, decal, sprite_image(&sprite)));
                wanted.extend(keys.filter(|key| asked.insert(*key)));
            }
        }
        let system_of = |system: u16| definitions.list().get(usize::from(system)).map(|definition| (&definition.tag, &*definition.system));
        let made = decal_materials(cx, sink, &ReachDecalRules, &wanted, system_of)?;

        let layout = VertexLayout::of(ReachDecalRules.layout());
        let vertices = VertexRange::from(vec![0u8; 3 * layout.stride as usize]);
        let indices = IndexRange::from(vec![0u32, 1, 2]);
        let bounds = level.bsps.iter().fold(Aabb::EMPTY, |bounds, bsp| {
            let [min, max] = bsp.structure.world_bounds;
            bounds.union(Aabb { min, max })
        });
        let mut materials = HashMap::new();
        for key in wanted {
            let (Some(material), Some((_, system))) = (made.get(&key), system_of(key.0)) else { continue };
            let Some(tags) = system.decals.get(usize::from(key.1)).and_then(|decal| decal_tags(decal.pass, material.stages)) else { continue };
            let part = MeshPart::new(0, 3, material.id);
            let mesh = sink.mesh(MeshDesc::new(layout.clone(), vertices.clone(), indices.clone(), vec![part], bounds));
            let row = || Instance {
                mesh,
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags,
                pick: PickId::NONE,
                object: None,
                parts: PartChoice::All,
                layer: Layer::Decals,
            };
            let first_slot = sink.instance(row());
            for _ in 1..SLOTS {
                sink.instance(row());
            }
            materials.insert(key, DecalBatchMesh { mesh, first_slot, material: material.id, tags, held: Vec::new() });
        }
        Ok((!materials.is_empty()).then(|| Self {
            level: level.clone(),
            definitions,
            materials,
            packed: HashMap::new(),
            batches: Vec::new(),
            revision: 0,
        }))
    }

    /// Everything that names a decal, after some came or went.
    fn follow(&mut self, pool: &EffectDecals, dynamic: &mut DynamicMeshes) {
        self.revision = pool.revision();
        self.pack(pool);
        let mut batches = BatchBuilder::default();
        let mut held: HashMap<DecalKey, (Vec<DecalId>, u32)> = HashMap::new();
        for (system_at, system) in pool.systems().enumerate() {
            for (decal_at, decal) in system.decals.iter().enumerate() {
                let Some(id) = decal.pieces.first().map(|piece| (system.serial, piece.decal)) else { continue };
                let Some(packed) = self.packed.get(&id) else { continue };
                let Some(mesh) = self.materials.get(&packed.key) else { continue };
                let (ids, end) = held.entry(packed.key).or_default();
                ids.push(id);
                let start = *end;
                *end += packed.indices.len() as u32;
                batches.add(mesh, start..*end, packed.sprite, (system_at, decal_at));
            }
        }
        self.batches = batches.finish();
        for (key, (ids, _)) in held {
            let Some(mesh) = self.materials.get_mut(&key).filter(|mesh| mesh.held != ids) else { continue };
            let (mut vertices, mut indices, mut base) = (Vec::new(), Vec::new(), 0u32);
            for packed in ids.iter().filter_map(|id| self.packed.get(id)) {
                vertices.extend_from_slice(&packed.vertices);
                indices.extend(packed.indices.iter().map(|index| base + index));
                base += packed.vertex_count;
            }
            mesh.held = ids;
            dynamic.set(mesh.mesh, vertices.into(), Some(indices.into()));
        }
    }

    /// Packs the decals that came and forgets those that went.
    fn pack(&mut self, pool: &EffectDecals) {
        let mut standing = HashSet::new();
        let mut pieces = Vec::new();
        for system in pool.systems() {
            for piece in system.decals.iter().flat_map(|decal| &decal.pieces) {
                let id = (system.serial, piece.decal);
                standing.insert(id);
                if let Some(mesh) = self.materials.get(&decal_key(piece)).filter(|_| !self.packed.contains_key(&id)) {
                    pieces.push((id, piece, mesh));
                }
            }
        }
        self.packed.retain(|id, _| standing.contains(id));
        if pieces.is_empty() {
            return;
        }
        let meshes: Vec<PlacedMesh<'_>> = pieces
            .iter()
            .enumerate()
            .map(|(number, (_, piece, mesh))| PlacedMesh {
                number,
                vertices: &piece.vertices,
                indices: &piece.indices,
                transform: piece_transform(&self.level, piece).unwrap_or(IDENTITY_TRANSFORM),
                tags: mesh.tags,
                material: mesh.material,
            })
            .collect();
        let reader = DecalMeshes { meshes: &meshes, layout: ReachDecalRules.layout(), triangles: &|indices| ReachDecalRules.triangles(indices) };
        // The level's own decals went through it: what it could say of a mesh
        // that isn't from a tag, no one could act on.
        let Ok(geometry) = build_render_geometry(&reader, &GeometryParams::level(), 1, &|_| {}) else { return };
        for (at, (id, piece, mesh)) in pieces.iter().enumerate() {
            let Some(desc) = mesh_desc(&geometry, at, mesh.material) else { continue };
            let sprite = &piece.sprite;
            let packed = self.packed.entry(*id).or_insert_with(|| PackedDecal {
                key: decal_key(piece),
                vertices: Vec::new(),
                vertex_count: 0,
                indices: Vec::new(),
                sprite: sprite_constant([sprite.left, sprite.top, sprite.right, sprite.bottom]),
            });
            let base = packed.vertex_count;
            packed.indices.extend(desc.indices.iter().map(|index| base + index));
            packed.vertices.extend_from_slice(desc.vertices.bytes());
            packed.vertex_count += (desc.vertices.bytes().len() / desc.layout.stride as usize) as u32;
        }
    }

    /// How much a view sees of a system before its own fade, 0 for nothing.
    fn seen(&self, cx: &FrameContext<'_>, system: &EffectDecalSystem) -> f32 {
        let shown = system.clusters.iter().any(|cluster| cx.visible.clusters.contains(cluster))
            && system.owner.is_none_or(|owner| carrier_shown(cx.input, cx.world.objects.objects(), owner));
        let definition = self.definitions.list().get(usize::from(system.definition)).filter(|_| shown);
        definition.map_or(0.0, |definition| {
            let sphere = BoundingSphere { center: system.center, radius: definition.system.runtime_max_radius };
            distance_fade(&definition.system, system.center).drawn(&cx.input.view, &sphere)
        })
    }
}

/// Lays decals into stages, in drawing order.
#[derive(Default)]
struct BatchBuilder {
    done: Vec<Batch>,
    open: Batch,
    values: DrawOverrides,
    /// Instances of each material in the open stage, by its first slot.
    used: HashMap<u32, u32>,
}

impl BatchBuilder {
    fn add(&mut self, mesh: &DecalBatchMesh, indices: Range<u32>, sprite: Option<[f32; 4]>, at: (usize, usize)) {
        if self.used.get(&mesh.first_slot).is_some_and(|used| *used == SLOTS) {
            self.close();
        }
        let used = self.used.entry(mesh.first_slot).or_default();
        let slot = mesh.first_slot + *used;
        *used += 1;
        self.values.indices.push((slot, 0, indices));
        self.values.values.extend(sprite.map(|sprite| (Some(slot), "sprite", OverrideValue::Vec4(sprite))));
        self.open.decals.push(BatchedDecal { slot, tags: mesh.tags, at });
    }

    fn close(&mut self) {
        let mut values = std::mem::take(&mut self.values);
        values.indices.sort_unstable_by_key(|(slot, part, _)| (*slot, *part));
        self.used.clear();
        let batch = std::mem::take(&mut self.open);
        if !batch.decals.is_empty() {
            self.done.push(Batch { overrides: Arc::new(values), ..batch });
        }
    }

    fn finish(mut self) -> Vec<Batch> {
        self.close();
        self.done
    }
}

impl LayerOutput for EffectDecalLayer {
    fn rebase(&mut self, at: SceneBase) {
        for mesh in self.materials.values_mut() {
            mesh.mesh.0 += at.mesh;
            mesh.first_slot += at.instance;
            mesh.material.0 += at.material;
        }
    }
}

impl FrameFeature<ReachGame> for EffectDecalLayer {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        let SimWorld { effects, decals, dynamic, .. } = sim;
        decals.advance(&self.definitions, &self.level.level, effects.take_decals(), cx.moment.time);
        if decals.revision() != self.revision {
            self.follow(decals, dynamic);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        if self.batches.is_empty() {
            return;
        }
        let systems: Vec<_> = cx.sim.decals.systems().map(|system| (system, self.seen(cx, system))).collect();
        for batch in &self.batches {
            let drawn: Vec<_> = batch
                .decals
                .iter()
                .filter_map(|decal| {
                    let (system, seen) = systems.get(decal.at.0)?;
                    let fade = seen * system.decals.get(decal.at.1)?.fade;
                    (fade > 0.0).then_some((decal.slot, fade, decal.tags))
                })
                .collect();
            if !drawn.is_empty() {
                push_decals(&ReachDecalRules, cx, &drawn, Some(&batch.overrides), out, reach_slot);
            }
        }
    }

    /// One of every material: an effect may leave any of them at any time.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let mut drawn: Vec<_> = self.materials.values().map(|mesh| (mesh.first_slot, 1.0, mesh.tags)).collect();
        drawn.sort_unstable_by_key(|(slot, _, _)| *slot);
        push_decals(&ReachDecalRules, cx, &drawn, None, out, reach_slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(first_slot: u32) -> DecalBatchMesh {
        DecalBatchMesh { mesh: MeshId(0), first_slot, material: MaterialId(0), tags: DrawableTags::DECAL, held: Vec::new() }
    }

    /// Decals of two materials that lie over each other keep their order in one
    /// stage, each with its own triangles and sprite; no slot is in it twice.
    #[test]
    fn a_stage_takes_decals_until_a_material_has_no_slot_left() {
        let (later, sooner) = (mesh(100), mesh(20));
        let mut builder = BatchBuilder::default();
        builder.add(&later, 0..6, Some([0.5, 0.0, 0.5, 0.5]), (0, 0));
        for at in 0..SLOTS {
            builder.add(&sooner, at * 3..at * 3 + 3, None, (1 + at as usize, 0));
        }
        builder.add(&later, 6..9, None, (30, 1));
        builder.add(&sooner, 48..51, None, (31, 0));
        builder.add(&later, 9..12, None, (32, 0));
        let batches = builder.finish();
        assert_eq!(batches.len(), 2);
        let [first, second] = [&batches[0], &batches[1]];
        let slots: Vec<u32> = first.decals.iter().map(|decal| decal.slot).collect();
        assert_eq!((slots[0], slots[1], slots[17]), (100, 20, 101), "in the pool's order");
        assert_eq!(slots.iter().collect::<HashSet<_>>().len(), slots.len());
        assert!(first.overrides.indices.is_sorted_by_key(|(slot, part, _)| (*slot, *part)));
        assert_eq!(first.overrides.indices.last(), Some(&(101, 0, 6..9)));
        assert_eq!(first.overrides.values, [(Some(100), "sprite", OverrideValue::Vec4([0.5, 0.0, 0.5, 0.5]))]);
        assert_eq!(second.decals.iter().map(|decal| (decal.slot, decal.at)).collect::<Vec<_>>(), [(20, (31, 0)), (100, (32, 0))]);
        assert_eq!(second.overrides.indices, [(20, 0, 48..51), (100, 0, 9..12)]);
    }

    #[test]
    fn without_decals_there_is_no_stage() {
        assert!(BatchBuilder::default().finish().is_empty());
    }
}
