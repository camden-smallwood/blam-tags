//! Draws the Halo CE effect world's particles, particle systems, contrails,
//! and widgets in the same transparent queue as the level and its objects.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::bitmaps::bitmap_group_halo1::Anchor;
use blam_sim::effects::classic_effects::{CeSprite, CeSpriteLook};
use blam_sim::effects::contrails_common::ContrailBlend;
use blam_sim::effects::trail_world::TrailDefinition;
use blam_sim::render::render_fog_halo1::{FogVertexConstants, vertex_fog_survival};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectStage, EffectStageDraw};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::{Filter, SamplerState};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_quad_batches::{QuadKey, QuadLook, QuadProgram, QuadSource, QuadsNow, quad_indices, quad_mesh};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_transparents_halo1::ce_effect_stage;
use crate::render::views::game_views::Halo1Game;
use crate::render_methods::render_method_submit::{MaterialSort, MaterialTexture, StorageData};

pub struct CeEffects {
    sprites: HashMap<DefinitionId, Vec<Option<u32>>>,
    trails: HashMap<DefinitionId, Vec<Option<u32>>>,
    warm_slots: Vec<u32>,
}

struct Pictures<'a, 'load> {
    cx: &'a LoadCx<'load>,
    quads: QuadProgram,
    slots: Vec<(QuadKey, u32)>,
}

impl Pictures<'_, '_> {
    fn images(&self, bitmap: &TagReference, sampler: SamplerState) -> Option<Vec<Option<MaterialTexture>>> {
        let tags = self.cx.tags;
        let header = tags.noted(tags.runtime::<BitmapHeader>(bitmap, &()))?;
        let bitmap = BitmapUse::Tag(tags.noted(tags.key(bitmap))?);
        let table = self.cx.materials().ok()?.textures;
        Some((0..header.images.len()).map(|page| table.get(tags, &bitmap, page as u32, TextureKind::D2, sampler)).collect())
    }

    fn sprite(&mut self, sink: &mut SceneSink, look: &CeSpriteLook) -> Vec<Option<u32>> {
        let mut sampler = SamplerState::wrap();
        if look.clamp {
            sampler.address = [wgpu::AddressMode::ClampToEdge; 3];
        }
        if look.point_sampled {
            sampler.filter = Filter::Point;
        }
        let Some(images) = self.images(&look.bitmap, sampler) else { return Vec::new() };
        let map = look.secondary.as_ref().and_then(|map| {
            let tags = self.cx.tags;
            let tables = self.cx.materials().ok()?;
            let key = tags.noted(tags.key(&map.image.bitmap))?;
            let mut sampler = SamplerState::wrap();
            if map.point_sampled {
                sampler.filter = Filter::Point;
            }
            let image = tables.textures.get(tags, &BitmapUse::Tag(key), map.image.image, TextureKind::D2, sampler)?;
            Some((Arc::new(map.clone()), image))
        });
        let second = map.as_ref().map(|(map, _)| map.anchor);
        let state = QuadLook::Halo1 {
            blend: look.blend, nonlinear_tint: look.nonlinear_tint, second,
            fades: look.fades, writes_depth: second == Some(Anchor::Zsprite),
        };
        images.into_iter().map(|image| {
            let source = QuadSource { look: state, image: image?, second: map.as_ref().map(|(_, image)| image.clone()) };
            let key = match &map {
                Some((map, _)) => self.quads.key_with_second_map(sink, &source, map),
                None => self.quads.key(sink, &source),
            };
            self.instance(sink, key)
        }).collect()
    }

    fn trail(&mut self, sink: &mut SceneSink, trail: &TrailDefinition) -> Vec<Option<u32>> {
        let TrailDefinition::Classic(trail) = trail else { return Vec::new() };
        let ContrailBlend::Halo1 { blend, nonlinear_tint } = trail.blend else { return Vec::new() };
        let Some(images) = trail.bitmap.as_ref().and_then(|bitmap| self.images(bitmap, SamplerState::wrap())) else { return Vec::new() };
        let look = QuadLook::Halo1 { blend, nonlinear_tint, second: None, fades: trail.fade_mode, writes_depth: false };
        images.into_iter().map(|image| {
            let key = self.quads.key(sink, &QuadSource { look, image: image?, second: None });
            self.instance(sink, key)
        }).collect()
    }

    fn instance(&mut self, sink: &mut SceneSink, key: QuadKey) -> Option<u32> {
        if let Some((_, slot)) = self.slots.iter().find(|(known, _)| *known == key) {
            return Some(*slot);
        }
        let mesh = sink.mesh(quad_mesh(self.quads.material(key)?));
        let slot = sink.instance(Instance {
            mesh, transform: IDENTITY_TRANSFORM, lighting: Default::default(), cubemap: None, fade: Default::default(),
            cluster: None, tags: DrawableTags::PARTICLES, pick: PickId::new(0, 0), object: None,
            parts: PartChoice::None, layer: Layer::Particles,
        });
        self.slots.push((key, slot));
        Some(slot)
    }
}

impl CeEffects {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let runnable = cx.effects.runnable();
        let mut pictures = Pictures {
            cx, slots: Vec::new(),
            quads: QuadProgram::reading_corners(Arc::new(|draw, _| {
                draw.effect.map(|effect| QuadsNow { quads: effect.storage.clone(), weight: 1.0 })
            })),
        };
        let sprites = runnable.ce_looks.iter().map(|look| (DefinitionId::of(look), pictures.sprite(sink, look))).collect();
        let trails = runnable.trails.iter().map(|trail| (DefinitionId::of(trail), pictures.trail(sink, trail))).collect();
        Ok((!pictures.slots.is_empty()).then(|| Self { sprites, trails, warm_slots: pictures.slots.into_iter().map(|(_, slot)| slot).collect() }))
    }
}

impl LayerOutput for CeEffects {
    fn rebase(&mut self, at: SceneBase) {
        for slots in self.sprites.values_mut().chain(self.trails.values_mut()) {
            for slot in slots.iter_mut().flatten() {
                *slot += at.instance;
            }
        }
        for slot in &mut self.warm_slots {
            *slot += at.instance;
        }
    }
}

#[derive(Default)]
struct Batches {
    vertices: Vec<CornerRecord>,
    indices: Vec<u32>,
    draws: Vec<EffectStageDraw>,
}

impl Batches {
    fn push(&mut self, instance: u32, sort: SortKey, corners: [[f32; 5]; 4], colors: [[f32; 4]; 4], fog: &FogVertexConstants, continues: bool) {
        let first = self.vertices.len() as u32 / 4;
        let start = self.indices.len() as u32;
        for ([x, y, z, u, v], mut color) in corners.into_iter().zip(colors) {
            let position = [x, y, z];
            color[3] *= vertex_fog_survival(fog, position);
            self.vertices.push(CornerRecord { position, uv: [u, v], color, fade: 1.0, ..CornerRecord::default() });
        }
        self.indices.extend(quad_indices(first..first + 1));
        let end = self.indices.len() as u32;
        if let Some(last) = self.draws.last_mut().filter(|last| continues && last.instance == instance && last.sort == Some(sort)) {
            last.indices.end = end;
        } else {
            self.draws.push(EffectStageDraw::new(instance, start..end, Some(sort)));
        }
    }

    fn finish(self, view: &View) -> EffectStage {
        let storage = StorageData::new(Arc::from(bytemuck::cast_slice(&self.vertices)));
        EffectStage::new(self.draws, self.indices, storage, Default::default(), view)
    }
}

impl FrameFeature<Halo1Game> for CeEffects {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(frame) = cx.game.halo1() else { return };
        let view = &cx.input.view;
        let fog = frame.fog.vertex_constants();
        let seen = |cluster: Option<blam_sim::structures::structure_bsp_constants::ClusterReference>| {
            cx.visible.walk.is_none() || cluster.is_none_or(|cluster| cx.visible.clusters.contains(&cluster))
        };
        let mut sprites = Vec::<CeSprite>::new();
        cx.sim.effects.classic.quads(view, &mut sprites);
        cx.sim.effects.classic.widget_quads(view, &mut sprites);
        let mut batches = Batches::default();
        let mut previous = None;
        for sprite in sprites.iter().filter(|sprite| !sprite.first_person && seen(sprite.cluster)) {
            let Some(instance) = self.sprites.get(&DefinitionId::of(&sprite.look)).and_then(|pages| pages.get(usize::from(sprite.image))).copied().flatten() else { continue };
            let sort = MaterialSort { offset: sprite.look.sort.offset(), ..MaterialSort::default() };
            let sort = SortKey::new(view, &sort, 0, sprite.center);
            batches.push(instance, sort, sprite.corners, [sprite.color; 4], &fog, previous == Some(sprite.key));
            previous = Some(sprite.key);
        }
        let mut ribbons = Vec::new();
        for part in cx.sim.effects.trails.parts().filter(|part| seen(part.cluster)) {
            let TrailDefinition::Classic(definition) = &**part.definition else { continue };
            let Some(pages) = self.trails.get(&DefinitionId::of(part.definition)) else { continue };
            ribbons.clear();
            cx.sim.effects.trails.quads(part.key, view, &mut ribbons);
            if ribbons.is_empty() {
                continue;
            }
            let mut center = [0.0; 3];
            for corner in ribbons.iter().flat_map(|quad| &quad.corners) {
                for axis in 0..3 {
                    center[axis] += corner[axis];
                }
            }
            let center = center.map(|axis| axis / (4 * ribbons.len()) as f32);
            let sort = MaterialSort { offset: definition.sort.offset(), ..MaterialSort::default() };
            let sort = SortKey::new(view, &sort, 0, center);
            for (at, ribbon) in ribbons.iter().enumerate() {
                if let Some(instance) = pages.get(usize::from(ribbon.image[0])).copied().flatten() {
                    batches.push(instance, sort, ribbon.corners, ribbon.colors, &fog, at > 0);
                }
            }
        }
        if !batches.draws.is_empty() {
            out.push(Halo1Slot::Transparents, ce_effect_stage(Arc::new(batches.finish(view))));
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let mut batches = Batches::default();
        let sort = SortKey::new(&cx.input.view, &MaterialSort::default(), 0, cx.input.view.position);
        let fog = cx.game.halo1().map(|view| view.fog.vertex_constants()).unwrap_or_else(|| blam_sim::render::render_fog_halo1::Halo1ViewFog::default().vertex_constants());
        for &slot in &self.warm_slots {
            batches.push(slot, sort, [[0.0; 5]; 4], [[0.0; 4]; 4], &fog, false);
        }
        out.push(Halo1Slot::Transparents, ce_effect_stage(Arc::new(batches.finish(&cx.input.view))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_fog_halo1::Halo1ViewFog;

    #[test]
    fn different_effect_groups_keep_separate_draw_ranges() {
        let mut batches = Batches::default();
        let sort = SortKey::new(&View::default(), &MaterialSort::default(), 0, [0.0; 3]);
        let fog = Halo1ViewFog::default().vertex_constants();
        for continues in [false, true, false] {
            batches.push(1, sort, [[0.0; 5]; 4], [[1.0; 4]; 4], &fog, continues);
        }
        assert_eq!(batches.draws[0].indices, 0..12);
        assert_eq!(batches.draws[1].indices, 12..18);
        assert_eq!(batches.indices[12..], [8, 9, 10, 10, 9, 11]);
    }
}
