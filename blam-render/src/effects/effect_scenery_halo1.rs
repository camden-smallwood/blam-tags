//! Draws the Halo CE effect world's particles, particle systems and contrails
//! in the same transparent queue as the level and its objects. What objects
//! wear is the
//! [`WidgetFeed`](crate::objects::antennas::WidgetFeed)'s.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::classic_effects::{BigSprites, CeSprite, CeSpriteLook, settle_groups};
use blam_sim::effects::contrails_common::ContrailBlend;
use blam_sim::effects::trail_world::{TrailDefinition, TrailQuad};
use blam_sim::render::render_fog_halo1::{FogVertexConstants, vertex_fog_survival};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectStage, EffectStageDraw, carried_shown};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::{Filter, SamplerState};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_quad_batches::{QuadKey, QuadLook, QuadProgram, QuadShaders, quad_indices, quad_mesh};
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
    shaders: QuadShaders<'a>,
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
            blend: look.blend, nonlinear_tint: look.nonlinear_tint, second, fades: look.fades,
        };
        images.into_iter().map(|image| {
            let source = self.shaders.source(state, image?, map.as_ref().map(|(_, image)| image.clone()))?;
            let key = match &map {
                Some((map, _)) => self.quads.key_with_second_map(sink, &source, map),
                None => self.quads.key(sink, &source),
            };
            self.instance(sink, key)
        }).collect()
    }

    /// A contrail's shader is a sprite's: `rasterizer_transparent_geometry_group_draw`
    /// (CE Sapien `0x753E10`) picks both stages by its blend, tint and second map.
    fn trail(&mut self, sink: &mut SceneSink, trail: &TrailDefinition) -> Vec<Option<u32>> {
        let TrailDefinition::Classic(trail) = trail else { return Vec::new() };
        match &trail.blend {
            ContrailBlend::Halo1(look) if !look.bitmap.is_none() => self.sprite(sink, look),
            ContrailBlend::Halo1(_) | ContrailBlend::Halo2 { .. } => Vec::new(),
        }
    }

    fn instance(&mut self, sink: &mut SceneSink, key: QuadKey) -> Option<u32> {
        if let Some((_, slot)) = self.slots.iter().find(|(known, _)| *known == key) {
            return Some(*slot);
        }
        let slot = quad_instance(sink, &self.quads, key)?;
        self.slots.push((key, slot));
        Some(slot)
    }
}

fn quad_instance(sink: &mut SceneSink, quads: &QuadProgram, key: QuadKey) -> Option<u32> {
    let mesh = sink.mesh(quad_mesh(quads.material(key)?));
    Some(sink.instance(Instance {
        mesh, transform: IDENTITY_TRANSFORM, lighting: Default::default(), cubemap: None, fade: Default::default(),
        cluster: None, tags: DrawableTags::PARTICLES, pick: PickId::new(0, 0), object: None,
        parts: PartChoice::None, layer: Layer::Particles,
    }))
}

impl CeEffects {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let runnable = cx.effects.runnable();
        let mut pictures = Pictures {
            cx, slots: Vec::new(),
            shaders: QuadShaders::new(cx.materials()?),
            quads: QuadProgram::reading_corners(),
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

/// One quad of a batch.
#[derive(Default)]
struct BatchQuad {
    /// Place, u and v.
    corners: [[f32; 5]; 4],
    colors: [[f32; 4]; 4],
    /// How far a `zsprite` map may move it toward the eye.
    radius: f32,
}

/// Where a line sorts from: the middle of its points, each counted once (CE
/// Sapien `0x6746C0`), and not of its quads, which share the inner points.
fn points_center(line: &[TrailQuad]) -> [f32; 3] {
    let near = line.iter().flat_map(|quad| [quad.corners[0], quad.corners[2]]);
    let tail = line.last().into_iter().flat_map(|quad| [quad.corners[1], quad.corners[3]]);
    let mut sum = [0.0; 3];
    for corner in near.chain(tail) {
        for axis in 0..3 {
            sum[axis] += corner[axis];
        }
    }
    sum.map(|axis| axis / (2 * (line.len() + 1)) as f32)
}

impl Batches {
    fn push(&mut self, instance: u32, sort: SortKey, quad: &BatchQuad, fog: &FogVertexConstants, continues: bool) {
        let &BatchQuad { corners, colors, radius } = quad;
        let first = self.vertices.len() as u32 / 4;
        let start = self.indices.len() as u32;
        for ([x, y, z, u, v], mut color) in corners.into_iter().zip(colors) {
            let position = [x, y, z];
            color[3] *= vertex_fog_survival(fog, position);
            // A zsprite's radius stands where particles of later games have
            // their black point.
            self.vertices.push(CornerRecord { position, uv: [u, v], color, black_point: radius, fade: 1.0, ..CornerRecord::default() });
        }
        self.indices.extend(quad_indices(first..first + 1));
        let end = self.indices.len() as u32;
        if let Some(last) = self.draws.last_mut().filter(|last| continues && last.instance == instance && last.sort == Some(sort)) {
            last.indices.end = end;
        } else {
            self.draws.push(EffectStageDraw::new(instance, start..end, Some(sort)));
        }
    }

    fn finish(self) -> EffectStage {
        let storage = StorageData::new(Arc::from(bytemuck::cast_slice(&self.vertices)));
        EffectStage::new(self.draws, self.indices, storage, Default::default())
    }
}

impl FrameFeature<Halo1Game> for CeEffects {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(frame) = cx.game.halo1() else { return };
        let view = &cx.input.view;
        let fog = frame.fog.vertex_constants();
        let seen = |cluster: Option<blam_sim::structures::structure_bsp_constants::ClusterReference>, object| {
            carried_shown(cx.input, cx.world.objects, object)
                && (cx.visible.walk.is_none() || cluster.is_none_or(|cluster| cx.visible.clusters.contains(&cluster)))
        };
        let mut sprites = Vec::<CeSprite>::new();
        cx.sim.effects.classic.quads(view, &mut sprites);
        let mut batches = Batches::default();
        let mut previous: Option<&CeSprite> = None;
        sprites.retain(|sprite| !sprite.first_person && seen(sprite.cluster, sprite.object));
        let classic = &cx.sim.effects.classic;
        let mut widgets = Vec::<CeSprite>::new();
        classic.widget_quads(view, &mut widgets);
        let worn = |object| carried_shown(cx.input, cx.world.objects, object) && cx.visible.collected_carrier(cx.world.objects, object);
        // The game builds the objects' glows before the particles: they count
        // here, and the widget feed draws them.
        let mut big = BigSprites::default();
        for glow in widgets.iter().filter(|sprite| classic.is_glow(sprite) && worn(sprite.object)) {
            big.draws(view, glow);
        }
        settle_groups(view, &mut sprites, &mut big);
        for sprite in &sprites {
            let Some(instance) = self.sprites.get(&DefinitionId::of(&sprite.look)).and_then(|pages| pages.get(usize::from(sprite.image))).copied().flatten() else { continue };
            #[cfg(test)]
            crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Sprite, sprite.key);
            let sort = MaterialSort { offset: sprite.look.sort.offset(), ..MaterialSort::default() };
            let sort = SortKey::new(view, &sort, 0, sprite.center);
            let radius = sprite.shader.map_or(0.0, |shader| shader.radius);
            let quad = BatchQuad { corners: sprite.corners, colors: [sprite.color; 4], radius };
            batches.push(instance, sort, &quad, &fog, previous.is_some_and(|previous| previous.same_group(sprite)));
            previous = Some(sprite);
        }
        let mut ribbons = Vec::new();
        // Every contrail draws, wherever its points are: the game's loop
        // (0x6745E0) asks for no cluster and no frustum.
        for part in cx.sim.effects.trails.parts().filter(|part| carried_shown(cx.input, cx.world.objects, part.now.object)) {
            let TrailDefinition::Classic(definition) = &**part.definition else { continue };
            let Some(pages) = self.trails.get(&DefinitionId::of(part.definition)) else { continue };
            ribbons.clear();
            cx.sim.effects.trails.quads(part.key, view, &mut ribbons);
            if ribbons.is_empty() {
                continue;
            }
            let sort = MaterialSort { offset: definition.sort.offset(), ..MaterialSort::default() };
            for line in TrailQuad::lines(&ribbons) {
                let sort = SortKey::new(view, &sort, 0, points_center(line));
                for (at, ribbon) in line.iter().enumerate() {
                    if let Some(instance) = pages.get(usize::from(ribbon.image[0])).copied().flatten() {
                        #[cfg(test)]
                        crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Trail, part.key);
                        let quad = BatchQuad { corners: ribbon.corners, colors: ribbon.colors, radius: 0.0 };
                        batches.push(instance, sort, &quad, &fog, at > 0);
                    }
                }
            }
        }
        if !batches.draws.is_empty() {
            out.push(Halo1Slot::Transparents, ce_effect_stage(Arc::new(batches.finish())));
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let mut batches = Batches::default();
        let sort = SortKey::new(&cx.input.view, &MaterialSort::default(), 0, cx.input.view.position);
        let fog = cx.game.halo1().map(|view| view.fog.vertex_constants()).unwrap_or_else(|| blam_sim::render::render_fog_halo1::Halo1ViewFog::default().vertex_constants());
        for &slot in &self.warm_slots {
            batches.push(slot, sort, &BatchQuad::default(), &fog, false);
        }
        out.push(Halo1Slot::Transparents, ce_effect_stage(Arc::new(batches.finish())));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::bitmaps::bitmap_group_halo1::Anchor;
    use blam_sim::render::render_fog_halo1::Halo1ViewFog;
    use blam_sim::render::render_view::View;

    #[test]
    fn different_effect_groups_keep_separate_draw_ranges() {
        let mut batches = Batches::default();
        let sort = SortKey::new(&View::default(), &MaterialSort::default(), 0, [0.0; 3]);
        let fog = Halo1ViewFog::default().vertex_constants();
        for continues in [false, true, false] {
            batches.push(1, sort, &BatchQuad::default(), &fog, continues);
        }
        assert_eq!(batches.draws[0].indices, 0..12);
        assert_eq!(batches.draws[1].indices, 12..18);
        assert_eq!(batches.indices[12..], [8, 9, 10, 10, 9, 11]);
    }

    /// Two markers' lines of 3 points and of 2 are two groups, and the first
    /// sorts from the middle of its points, not of its quads.
    #[test]
    fn a_contrail_sorts_line_by_line_from_its_points() {
        let quad = |from: f32, to: f32| TrailQuad {
            corners: [[from, 0.0, 1.0, 0.0, 0.0], [to, 0.0, 1.0, 0.0, 0.0], [from, 0.0, -1.0, 0.0, 1.0], [to, 0.0, -1.0, 0.0, 1.0]],
            colors: [[1.0; 4]; 4],
            image: [0; 2],
        };
        let ribbons = [quad(0.0, 1.0), quad(1.0, 5.0), quad(9.0, 11.0)];
        let lines: Vec<_> = TrailQuad::lines(&ribbons).collect();
        assert_eq!(lines.iter().map(|line| line.len()).collect::<Vec<_>>(), [2, 1]);
        assert_eq!(points_center(lines[0]), [2.0, 0.0, 0.0], "0, 1 and 5; the quads' middle is 1.75");
        assert_eq!(points_center(lines[1]), [10.0, 0.0, 0.0]);
    }

    /// With `BLAM_TEST_HCEEK`: the needler's contrail (`add`) and the sniper
    /// rifle's (`alpha blend`) draw with the kit's `effect` shaders.
    #[test]
    fn kit_contrails_draw_through_the_kits_effect_shader() {
        use crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench;
        use crate::cache::texture_table::TextureTable;
        use blam_sim::render::render_blend_halo1::FramebufferBlend;
        use blam_tags::game::GameId;
        let Some(bench) = Bench::of(GameId::HaloCe) else { return };
        for (path, blend) in [(r"weapons\needler\needler", FramebufferBlend::Add), (r"weapons\sniper rifle\sniper", FramebufferBlend::AlphaBlend)] {
            let trail = bench.tags.runtime::<TrailDefinition>((b"cont", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            let TrailDefinition::Classic(trail) = &*trail else { panic!("{path}: a classic contrail") };
            let ContrailBlend::Halo1(look) = &trail.blend else { panic!("{path}: Halo CE's shader") };
            assert_eq!((look.blend, look.nonlinear_tint, look.secondary.is_none()), (blend, false, true), "{path}");
            let state = QuadLook::Halo1 { blend, nonlinear_tint: false, second: None, fades: look.fades };
            let image = TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::wrap());
            let drawn = bench.with(|build| QuadShaders::new(build).source(state, image, None).is_some());
            assert!(drawn, "{path}: the kit's effect shader");
        }
    }

    /// A white sprite half a unit behind a wall, whose second map is a green
    /// `zsprite` with a radius of 3, draws in front of the wall
    /// (`eff_common.h`: the pixel stands radius times green nearer; the radius
    /// is set at CE Sapien 0x754CE3). Without the map, the green or the
    /// radius the wall hides it. The shaders are the kit's.
    #[test]
    fn a_fed_zsprite_stands_nearer_by_its_radius() {
        use crate::cache::texture_table::TextureTable;
        use crate::harness::device::gpu_for;
        use crate::harness::shot::shoot;
        use crate::render::render_frame_ids::StageId;
        use crate::render::render_stages::{ClearValues, FrameDesc, StageDesc, TargetRef, TargetSet};
        use crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench;
        use crate::render::render_world::RenderWorld;
        use blam_sim::camera::camera_rules::CameraRules;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::render_blend_halo1::FramebufferBlend;
        use blam_sim::render::render_view::view_frame_of;
        use blam_sim::tag_files::tag_options_halo1::FadeMode;
        use blam_tags::game::GameId;
        use blam_tags::math::RealPoint3d;

        const SIZE: [u32; 2] = [160, 120];
        const WALL: f32 = 10.0;
        if gpu_for("a_fed_zsprite_stands_nearer_by_its_radius").is_none() {
            return;
        }
        let Some(bench) = Bench::of(GameId::HaloCe) else { return };
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, ..FlyingCamera::default() };
        let view = camera.view(&CameraRules::HALO1, SIZE);
        let axes = view_frame_of(&view);
        let clip = view.clip(view.forward.map(|axis| axis * WALL));
        let wall = clip[2] / clip[3];
        let corner = |right: f32, up: f32| {
            let [x, y, z] = std::array::from_fn(|axis| view.forward[axis] * (WALL + 0.5) + (axes.right[axis] * right + axes.up[axis] * up) * 2.0);
            [x, y, z, 0.5, 0.5]
        };
        let drawn = |second: Option<Anchor>, green: u8, radius: f32| {
            let flat = |rgba| TextureTable::constant(TextureKind::D2, rgba, SamplerState::LINEAR_CLAMP);
            let look = QuadLook::Halo1 {
                blend: FramebufferBlend::AlphaBlend, nonlinear_tint: false, second, fades: FadeMode::None,
            };
            let source = bench.with(|build| QuadShaders::new(build).source(look, flat([255; 4]), second.map(|_| flat([255, green, 255, 255]))));
            let source = source.unwrap_or_else(|| panic!("the kit has the shader: {:?}", bench.tags.report().notes()));
            let (mut sink, mut quads) = (SceneSink::default(), QuadProgram::reading_corners());
            let key = quads.key(&mut sink, &source);
            let slot = quad_instance(&mut sink, &quads, key).expect("the key was just made");
            let world = RenderWorld::of_scene(GameId::HaloCe, sink.scene);

            let mut batches = Batches::default();
            let sort = SortKey::new(&view, &MaterialSort::default(), 0, [WALL, 0.0, 0.0]);
            let corners = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0)];
            let quad = BatchQuad { corners, colors: [[1.0; 4]; 4], radius };
            batches.push(slot, sort, &quad, &Halo1ViewFog::default().vertex_constants(), false);
            let clear = StageDesc {
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: Some(wall), stencil: Some(0) }),
                ..StageDesc::clear(StageId::Clear)
            };
            let frame = FrameDesc { stages: vec![clear, ce_effect_stage(Arc::new(batches.finish()))], ..FrameDesc::default() };
            let shot = shoot(&world, &frame, &view, SIZE);
            assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
            shot.ldr.as_chunks::<4>().0.iter().filter(|pixel| pixel[0] > 128).count()
        };
        let shown = drawn(Some(Anchor::Zsprite), 255, 3.0);
        assert!(shown > 1000, "the zsprite stands in front of the wall ({shown} pixels)");
        assert_eq!(drawn(None, 255, 3.0), 0, "control: without the map the wall hides it");
        assert_eq!(drawn(Some(Anchor::Zsprite), 0, 3.0), 0, "control: a green of 0 moves nothing");
        assert_eq!(drawn(Some(Anchor::Zsprite), 255, 0.0), 0, "control: a radius of 0 moves nothing");
    }

    /// A Halo CE effect part sorts from the point its sprites share, and its
    /// shader's `sort bias` (`nearer`) puts that point a quarter unit nearer
    /// the eye: the key [`CeEffects`] gives each sprite.
    #[test]
    fn a_fed_part_sorts_from_its_sprites_centroid() {
        use blam_sim::effects::sort_bias::SortBias;
        let view = View { position: [-5.0, 0.0, 1.0], forward: [1.0, 0.0, 0.0], ..View::default() };
        let key = |bias: SortBias, center: [f32; 3]| SortKey::new(&view, &MaterialSort { offset: bias.offset(), ..MaterialSort::default() }, 0, center);
        let plain = key(SortBias::default(), [4.0, 0.0, 1.0]);
        let nearer = key(SortBias::CE_NEARER, [4.0, 0.0, 1.0]);
        assert_eq!(plain.z_sort, -9.0, "nine units along the view, smaller is farther");
        assert_eq!(nearer.z_sort - plain.z_sort, 0.25, "a quarter unit nearer");
        assert!(key(SortBias::default(), [6.0, 0.0, 1.0]).z_sort < plain.z_sort, "control: a part farther along sorts farther");
    }
}
