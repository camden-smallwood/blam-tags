use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::render::render_view::View;
use blam_tags::game::GameId;

use crate::decorators::decorators_halo4::{DECORATOR, decorator_preload_stages};
use crate::effects::decals_halo4::{H4_DECAL_ALBEDO, H4_DECAL_LIT};
use crate::render::render_lens_flares_halo4::FLARE_ENTRY;
use crate::render::render_lightmap_shadows::SHADOW_GENERATE;
use crate::render::render_lightmap_shadows_halo4::{H4ObjectShadows, H4_SHADOW_APPLY, MIRROR_SELECT, VOLUME_SELECT};
use crate::render::render_lights_halo4::{screen::LIGHT, shadows::LIGHT_SHADOW_GENERATE};
use crate::render::render_objects_halo4::imposters::H4_OBJECT_IMPOSTER;
use crate::render::render_patchy_fog_halo4::patchy_stages;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{DrawOrder, FrameDesc, PassFilter, Select, StageDesc, StageKind, StageView, TargetSet};
use crate::render::render_transparents::sorted_preload_stage;
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess_halo4::H4BloomLayer;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit_halo4::SPOTLIGHT;
use crate::sky_atm::atmosphere_fog_halo4::fog_preload_stages;
use crate::sky_atm::light_shafts_halo4::{SMALL_ADD, shaft_result, shaft_stages, shafted_small_add};
use crate::structures::structure_instance_imposters_halo4::{H4_IMPOSTER, h4_imposter_stage};

use super::level_compose::{h4_instance_stipple_enabled, takes_instance_byte};
use super::{Halo4Part, SHADOW_MASK_TARGET, STATIC_LIGHTING, lights_stage};

impl Halo4Part {
    /// Pass the game frame to this helper once per level from
    /// `render_view_present::warm_frame`. Submit the returned plan through
    /// the request-only path, together with the broad main visibility set.
    /// Its own stage lists cover resources that main visibility cannot warm.
    /// It does not update the live view, material switches or LOD state.
    pub(crate) fn preload_frame(&self, frame: &FrameDesc, scene: &Scene, view: &View) -> Option<FrameDesc> {
        if !frame.stages.iter().any(|stage| stage.entry == STATIC_LIGHTING) {
            return None;
        }
        let mut copy = frame.clone();
        if let Some(underwater) = &self.underwater {
            // First: an opening under water has no transparents of its own.
            let other_side = underwater.preload_stages(&copy, &self.frame, view);
            copy.stages.extend(other_side);
        }
        copy.stages.retain(|stage| {
            !matches!(stage.entry, H4_IMPOSTER | H4_OBJECT_IMPOSTER | SPOTLIGHT | LIGHT | LIGHT_SHADOW_GENERATE | SHADOW_GENERATE | H4_SHADOW_APPLY | FLARE_ENTRY)
                && !matches!(stage.name, "halo4 shadow variance across" | "halo4 shadow variance down")
        });
        for stage in &mut copy.stages {
            expand_scene_stage(stage, scene, view);
        }
        let cards = self.imposters.as_ref().map(|imposters| imposters.selection.warm_materials(scene)).unwrap_or_default();
        preload_instance_imposters(&mut copy, view, cards, self.stipple_meshes(), self.game);
        if let Some(imposters) = &self.object_imposters {
            copy.stages.extend(imposters.preload_stage(view));
        }
        if let Some(quad) = self.lights_quad {
            copy.stages.push(lights_stage(quad, *view));
        }
        if let Some(forward) = &self.forward {
            copy.stages.extend(forward.preload_stage(*view));
        }
        if let Some(shadowed) = &self.light_shadows {
            copy.stages.extend(shadowed.preload_stages(view));
        }
        if let Some(shadows) = &self.object_shadows {
            object_shadow_stages(&mut copy, shadows, view);
        }
        if let Some(flares) = &self.flares {
            // The live projector bakes and culls individual reflections
            // before planning. Preload their existing materials untouched.
            let mut stage = flares.stage(*view, None, &self.lighting.exposure);
            stage.kind = StageKind::Draw;
            copy.stages.push(stage);
        }
        if let (Some(shafts), Some(bloom)) = (&self.light_shafts, &self.bloom) {
            preload_light_shafts(&mut copy, *view, shafts.quad, shafts.base, bloom);
        }
        // The live decorator draw answers only the blocks its camera is near.
        if let Some(live) = copy.stages.iter().find(|stage| stage.entry == DECORATOR).cloned() {
            copy.stages.extend(decorator_preload_stages(&live, view, &self.decorator_preload));
        }
        self.preload_fog(&mut copy, view);
        self.preload_post(&mut copy);
        Some(copy)
    }

    /// The images a view of another cluster binds and no warmed draw does:
    /// each BSP's gust noise, and each volume the composite can grade with.
    pub(crate) fn preload_images(&self, frame: &FrameDesc, request: &mut impl FnMut(MaterialTexture, TextureKind)) {
        if !frame.stages.iter().any(|stage| stage.entry == STATIC_LIGHTING) {
            return;
        }
        if let Some(wind) = self.decorator_wind.as_ref().filter(|_| !self.decorator_preload.is_empty()) {
            for texture in wind.images() {
                request(texture.clone(), TextureKind::D2);
            }
        }
        for lookup in self.grading.lookups() {
            request(lookup.texture.clone(), TextureKind::D3);
        }
    }

    /// Every fog a view can draw: the opening one may stand in a cluster
    /// without any, or see none.
    fn preload_fog(&self, frame: &mut FrameDesc, view: &View) {
        if let Some(fog) = &self.fog {
            let foggy = fog.atmosphere.settings.iter().any(|(_, fog)| fog.sky.thickness > 0.0 || fog.ground.thickness > 0.0);
            let biases = fog.atmosphere.settings.iter().filter(|_| foggy).map(|(_, fog)| fog.distance_bias);
            frame.stages.extend(fog_preload_stages(*view, fog.quad, biases));
        }
        let mut sorted = Vec::new();
        if let Some(fog) = &self.volume_fog {
            frame.stages.extend(fog.preload_stages(view));
            sorted.extend(fog.sorted.iter().flat_map(|quads| [quads.tested_quad, quads.untested_quad]));
        }
        if let Some(patchy) = &self.patchy_fog {
            // The sheets alone: the apply is the sorted list's.
            frame.stages.extend(patchy_stages(*view, patchy.quad, patchy.buffers).into_iter().take(1));
            sorted.push(patchy.sorted);
        }
        let queued = sorted_preload_stage(frame, view, sorted);
        frame.stages.extend(queued);
    }

    /// The full-screen passes whose shaders follow the camera fx palette
    /// or a screen effect: the bloom, its graded curve, the exposure.
    fn preload_post(&self, frame: &mut FrameDesc) {
        let bloom = self.bloom.iter().flat_map(|bloom| bloom.preload_stages(self.grading.lookups()));
        let exposure = self.exposure_stages.iter().flat_map(|exposure| &exposure.stages).map(|(_, stage)| stage.clone());
        for stage in bloom.chain(exposure) {
            frame.add_full_screen_variant(stage);
        }
    }
}

/// The imposters, and the instances that can fade under their bytes: those
/// also where there are no `cards`.
fn preload_instance_imposters(frame: &mut FrameDesc, view: &View, cards: Vec<(u32, f32)>, meshes: impl Iterator<Item = u32>, game: GameId) {
    let whole = (!cards.is_empty()).then(|| h4_imposter_stage(view, cards));
    frame.stages.extend(whole.clone());
    if !h4_instance_stipple_enabled(frame, whole.is_some()) {
        return;
    }
    let mesh_bytes: std::collections::HashMap<_, _> = meshes.map(|id| (id, 128)).collect();
    if mesh_bytes.is_empty() {
        return;
    }
    // One representative reference warms each stencil *state*. References
    // are dynamic, so crossing any of the sixteen levels uses that pipeline.
    let mesh_view = stage_view(view, mesh_bytes.keys().copied());
    let mesh_kind = StageKind::H4InstanceStipple { bytes: Arc::new(mesh_bytes), inverted: false };
    let mesh_stages: Vec<_> = frame.stages.iter().filter(|stage| takes_instance_byte(stage.entry, game))
        .map(|stage| StageDesc { kind: mesh_kind.clone(), view: Some(mesh_view.clone()), clear: None, ..stage.clone() })
        .collect();
    frame.stages.extend(mesh_stages);

    let Some(mut whole) = whole else { return };
    let visible = whole.view.as_ref().unwrap().visible.as_ref().unwrap();
    let bytes = visible.instances.iter().map(|&(id, _)| (id, 128)).collect();
    whole.kind = StageKind::H4InstanceStipple { bytes: Arc::new(bytes), inverted: true };
    frame.stages.push(whole);
}

fn preload_light_shafts(frame: &mut FrameDesc, view: View, quad: u32, base: u32, bloom: &H4BloomLayer) {
    // The normal stages add only per-view uniform overrides, so the
    // canonical draws request the same materials, textures and layouts
    // without sampling the atmosphere or projecting a fake sun.
    for stage in shaft_stages(view, quad, base) {
        if !frame.stages.iter().any(|known| known.entry == stage.entry && known.select.tags == stage.select.tags) {
            frame.stages.push(stage);
        }
    }
    for (settings, chain) in &bloom.chains {
        let Some(unshafted) = chain.stages.iter().find(|stage| stage.name == SMALL_ADD) else { continue };
        let mut shafted = unshafted.clone();
        shafted_small_add(std::slice::from_mut(&mut shafted), settings, shaft_result(base));
        for stage in [unshafted.clone(), shafted] {
            // The level already registered both shaders for each chain.
            // Preserve the actual input count, including HDR as the last
            // input; the request path resolves formats on the active device.
            frame.add_full_screen_variant(stage);
        }
    }
}

fn expand_scene_stage(stage: &mut StageDesc, scene: &Scene, view: &View) {
    if matches!(stage.kind, StageKind::H4InstanceStipple { .. }) {
        stage.kind = StageKind::Draw;
    }
    if let DrawOrder::ShadowedTransparents { capacity } = &mut stage.order {
        // Every frame has a native cap, but the union includes mutually
        // exclusive cameras. A part beyond this view's cap can draw later.
        *capacity = usize::MAX;
    }
    if matches!(stage.entry, H4_DECAL_ALBEDO | H4_DECAL_LIT) {
        let instances = scene.instances.iter().enumerate()
            .filter(|(_, instance)| instance.tags.intersects(stage.select.tags))
            .map(|(id, _)| id as u32);
        stage.view = Some(stage_view(view, instances));
    }
}

fn stage_view(view: &View, instances: impl Iterator<Item = u32>) -> Arc<StageView> {
    Arc::new(StageView {
        view: *view,
        visible: Some(VisibleSet { instances: instances.map(|id| (id, 1.0)).collect(), objects: Vec::new() }),
        viewport: None,
    })
}

fn object_shadow_stages(frame: &mut FrameDesc, shadows: &H4ObjectShadows, view: &View) {
    let mut casters = shadows.casters.iter().filter(|caster| !caster.mirrors.is_empty()).peekable();
    let Some(first) = casters.peek().copied() else { return };
    let shaders = shadows.shaders();
    let [across, down, ..] = shaders.as_slice() else { return };
    // These passes share the same three targets. The actual per-caster
    // projection, viewport and clear values affect recording, not requests.
    frame.stages.push(StageDesc {
        name: "halo4 shadow generate",
        kind: StageKind::Draw,
        targets: TargetSet { color: Vec::new(), depth: Some(shadows.target(0)), inputs: Vec::new() },
        select: Select { tags: MIRROR_SELECT, pass: PassFilter::Opaque },
        entry: SHADOW_GENERATE,
        view: Some(stage_view(&first.view, casters.clone().flat_map(|caster| caster.mirrors.iter().copied()))),
        ..StageDesc::default()
    });
    for (name, shader, from, to) in [("halo4 shadow variance across", across, 0, 1), ("halo4 shadow variance down", down, 1, 2)] {
        frame.stages.push(StageDesc {
            name,
            kind: StageKind::FullScreen(shader.id()),
            targets: TargetSet { color: vec![shadows.target(to)], depth: None, inputs: vec![shadows.target(from)] },
            ..StageDesc::default()
        });
    }
    frame.stages.push(StageDesc {
        name: "halo4 shadow apply",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![SHADOW_MASK_TARGET], depth: None, inputs: Vec::new() },
        select: Select { tags: VOLUME_SELECT, pass: PassFilter::All },
        entry: H4_SHADOW_APPLY,
        view: Some(stage_view(view, casters.map(|caster| caster.volume))),
        ..StageDesc::default()
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::decals_halo4::h4_decal_stage;
    use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PickId};
    use crate::render::render_mesh::MeshId;

    #[test]
    fn preload_requests_both_imposter_states_and_both_mesh_passes() {
        use super::super::{ALBEDO, SHADOWED_TRANSPARENT, TRANSPARENT};
        use crate::decorators::decorators_halo4::{SINGLE_PASS_COMPOSITE, composite_stage, stipple_stage};

        let mesh_stage = |entry, depth_read_only| StageDesc { entry, depth_read_only, ..Default::default() };
        let view = View::default();
        // The parts queued on a transparency list, shadowed or sorted, take
        // their instance's byte in H2AMP only.
        for (game, expected) in [
            (GameId::Halo4, vec![ALBEDO, STATIC_LIGHTING]),
            (GameId::Halo2Amp, vec![ALBEDO, SHADOWED_TRANSPARENT, STATIC_LIGHTING, TRANSPARENT]),
        ] {
            let mut frame = FrameDesc {
                stages: vec![
                    mesh_stage(ALBEDO, false),
                    mesh_stage(SHADOWED_TRANSPARENT, false),
                    mesh_stage(STATIC_LIGHTING, true),
                    composite_stage(5),
                    mesh_stage(TRANSPARENT, true),
                ],
                ..Default::default()
            };
            let mut fallback = frame.clone();
            preload_instance_imposters(&mut fallback, &view, vec![(10, 1.0)], [7].into_iter(), game);
            assert_eq!(fallback.stages.iter().filter(|s| s.entry == H4_IMPOSTER).count(), 1, "no pattern: warm only the whole fallback");
            assert!(!fallback.stages.iter().any(|s| matches!(s.kind, StageKind::H4InstanceStipple { .. })));

            frame.stages.insert(0, stipple_stage(4));
            let mut meshes_only = frame.clone();
            meshes_only.stages.retain(|stage| stage.entry != SINGLE_PASS_COMPOSITE);
            let paired_entries = |frame: &FrameDesc| {
                frame.stages.iter().filter(|s| matches!(s.kind, StageKind::H4InstanceStipple { .. })).map(|s| s.entry).collect::<Vec<_>>()
            };
            preload_instance_imposters(&mut meshes_only, &view, Vec::new(), [7].into_iter(), game);
            assert_eq!(paired_entries(&meshes_only), expected, "{game:?}: a mesh fades without an imposter");

            preload_instance_imposters(&mut frame, &view, vec![(10, 1.0)], [7].into_iter(), game);
            assert_eq!(paired_entries(&frame), [expected, vec![H4_IMPOSTER]].concat(), "{game:?}");
            let whole = frame.stages.iter().find(|s| s.entry == H4_IMPOSTER && matches!(s.kind, StageKind::Draw)).unwrap();
            let paired: Vec<_> = frame.stages.iter().filter(|s| matches!(s.kind, StageKind::H4InstanceStipple { .. })).collect();
            assert_eq!(paired[0].h4_stipple_reference(7, None), Some(8));
            assert!(paired.iter().find(|s| s.entry == STATIC_LIGHTING).unwrap().depth_read_only);
            assert_eq!(paired.last().unwrap().h4_stipple_reference(10, None), Some(0xA8));
            assert_eq!(paired.last().unwrap().targets, whole.targets);
        }
    }

    #[test]
    fn preload_keeps_both_small_add_layouts_regardless_of_sun_admission() {
        use blam_sim::render_methods::render_method_types::Gen3Value;
        use blam_tags::game::GameId;
        use crate::render::render_stages::{TargetFormats, TargetRef};
        use crate::render::screen_postprocess_halo4::{BloomIntensity, H4BloomSettings, bloom_targets};
        use crate::render_methods::render_method_submit::MemberValue;
        use crate::sky_atm::light_shafts_halo4::{SHAFT_EXTRACT, shaft_targets, shafted_add_shaders};
        use wgpu::TextureFormat::{Rg11b10Ufloat, Rgba16Float, Rgba16Unorm, Rgba8Unorm};

        let settings = H4BloomSettings { intensity: 1.0, colors: [[1.0; 3]; 3], ..H4BloomSettings::NONE };
        let palette = H4BloomSettings { intensity: 2.0, ..settings };
        let bloom = H4BloomLayer::for_level(0, settings, &[palette], &BloomIntensity::Alpha);
        let view = View::default();
        for (game, unorm16, expected_temp) in [(GameId::Halo4, true, Rgba16Unorm), (GameId::Halo4, false, Rgba8Unorm), (GameId::Halo2Amp, true, Rgba8Unorm)] {
            for sun_admitted in [false, true] {
                let mut targets = bloom_targets();
                let base = targets.len() as u32;
                targets.extend(shaft_targets(game));
                let mut live = FrameDesc { targets, stages: bloom.chain(None).stages.clone(), shaders: bloom.shaders() };
                live.shaders.extend(shafted_add_shaders(&bloom));
                let marker = ("ps_scale", MemberValue::Value(Gen3Value::Floats([0.125; 4])));
                if sun_admitted {
                    let mut shafts = shaft_stages(view, 29, base);
                    shafts[0].kind = StageKind::DrawWith { constants: Arc::from([marker.clone()]), textures: Arc::default() };
                    live.stages.extend(shafts);
                    assert!(shafted_small_add(&mut live.stages, &settings, shaft_result(base)));
                }

                let mut preload = live.clone();
                preload_light_shafts(&mut preload, view, 29, base, &bloom);
                let shaft_draws: Vec<_> = preload.stages.iter().filter(|stage| {
                    stage.view.as_ref().is_some_and(|own| own.visible.as_ref().is_some_and(|v| v.instances == [(29, 1.0)]))
                }).collect();
                assert_eq!(shaft_draws.len(), 3);
                let extract = shaft_draws.iter().find(|stage| stage.entry == SHAFT_EXTRACT).unwrap();
                assert_eq!(extract.kind.draw_constants(), if sun_admitted { std::slice::from_ref(&marker) } else { &[] });
                assert_eq!(extract.view.as_ref().unwrap().view, view);
                assert_eq!(live.stages.iter().filter(|stage| stage.entry == SHAFT_EXTRACT).count(), usize::from(sun_admitted));
                assert_eq!(live.stages.iter().filter(|stage| stage.name == SMALL_ADD).count(), 1);

                let adds: Vec<_> = preload.stages.iter().filter(|stage| stage.name == SMALL_ADD).collect();
                assert_eq!(adds.len(), 4, "two layouts for each camera palette setting");
                let frame_formats: Vec<_> = preload.target_layout([640, 360], unorm16).into_iter().map(|(format, _, _)| format).collect();
                for hdr in [Rg11b10Ufloat, Rgba16Float] {
                    let formats = TargetFormats { hdr, ldr: Rgba8Unorm, depth: wgpu::TextureFormat::Depth32Float, frame: frame_formats.clone() };
                    for stage in &adds {
                        let (fragment, constants) = stage.kind.full_screen_program(hdr, 65_536).unwrap();
                        assert!(preload.shaders.iter().any(|shader| shader.id() == fragment));
                        assert!(constants.is_none());
                        assert_eq!(stage.targets.inputs.last(), Some(&TargetRef::Hdr));
                        assert_eq!(formats.of(TargetRef::Hdr), Some(hdr));
                        assert_eq!(stage.targets.formats(&formats), (vec![Some(Rgba16Float)], None));
                    }
                    assert_eq!(adds.iter().filter(|stage| stage.targets.inputs.len() == 3).count(), 2);
                    assert_eq!(adds.iter().filter(|stage| {
                        stage.targets.inputs.len() == 4 && stage.targets.inputs[2] == shaft_result(base)
                    }).count(), 2);
                    assert_eq!(shaft_draws.iter().map(|stage| stage.targets.formats(&formats).0[0]).collect::<Vec<_>>(),
                        [Some(expected_temp), Some(expected_temp), Some(Rgba8Unorm)]);
                }
            }
        }
    }

    #[test]
    fn preload_includes_off_view_decals_and_uncaps_the_shadowed_queue() {
        let mut scene = Scene::default();
        for tags in [DrawableTags::DECAL, DrawableTags::OBJECT, DrawableTags::DECAL_LIT, DrawableTags::DECAL] {
            scene.instances.push(Instance {
                mesh: MeshId(0),
                transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: Default::default(),
                cluster: Some((0, 9)),
                tags,
                pick: PickId::NONE,
            });
        }
        let view = View::default();
        for (lit, expected) in [(false, vec![(0, 1.0), (3, 1.0)]), (true, vec![(2, 1.0)])] {
            let mut live = h4_decal_stage(lit);
            live.view = Some(stage_view(&view, std::iter::empty()));
            let mut preload = live.clone();
            expand_scene_stage(&mut preload, &scene, &view);
            assert_eq!(preload.targets, live.targets);
            assert_eq!(preload.view.unwrap().visible.as_ref().unwrap().instances, expected);
            assert!(live.view.unwrap().visible.as_ref().unwrap().instances.is_empty());
        }
        let mut shadowed = StageDesc { order: DrawOrder::ShadowedTransparents { capacity: 1 }, ..StageDesc::default() };
        expand_scene_stage(&mut shadowed, &scene, &view);
        assert_eq!(shadowed.order, DrawOrder::ShadowedTransparents { capacity: usize::MAX });
    }
}
