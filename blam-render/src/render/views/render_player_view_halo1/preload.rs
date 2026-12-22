//! CE's request-only frame for resources that the activation camera may not see.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use blam_sim::objects::lights_halo1::sun_glow::sun_glow_square;
use blam_sim::render::render_view::{View, look_along};
use blam_tags::math::real_math::dot;

use crate::cache::geometry_cache::MeshKey;
use crate::effects::effects::particle_stage;
use crate::rasterizer::rasterizer_states::TargetSetId;
use crate::render::render::{pipeline_key, vertex_kind};
use crate::render::render_fog_halo1::{FOG_SCREEN, ce_fog_screen_stage};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lens_flares_halo1::{LENS_FLARE, ce_flare_stage};
use crate::render::render_lightmap_shadows_halo1::{SHADOW_MAP_ENTRY, SHADOW_RECEIVE, ce_shadow_stages};
use crate::render::render_lights_halo1::{LIGHT_DIFFUSE, LIGHT_SPECULAR};
use crate::render::render_scene::Scene;
use crate::render::render_stages::{FrameDesc, StageDesc, StageKind, StageView, TargetRef};
use crate::render::render_structure_halo1::{
    LIGHTMAP, MIRROR, MIRROR_GLASS, ce_mirror_glass_stage, ce_mirror_reflection_stage, ce_sky_stage,
    mirror_targets, surfaces::{ReceiverView, SurfaceView},
};
use crate::render::render_sun_glow_halo1::{
    CeSunGlow, SUN_GLOW_BLUR, SUN_GLOW_COPY, SUN_GLOW_DRAW, SUN_GLOW_MASK_ENTRY, ce_sun_glow_stages,
};
use crate::render::render_visibility::VisibleSet;
use crate::structures::structure_detail_objects_halo1::level::{DETAIL_OBJECTS, ce_detail_stage};

use super::{CePart, light_stage};

const WORLD: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::OBJECT).union(DrawableTags::DECAL);

impl CePart {
    /// Build a private plan for `render_view_present::warm_frame`. `warm`
    /// includes the visible instances and the all-headings set. Submit the
    /// result only through the request-only path with the same `warm` set.
    /// No visibility, light, fog, animation or mirror state is updated.
    pub(crate) fn preload_frame(&self, frame: &FrameDesc, scene: &Scene, warm: &VisibleSet, view: &View) -> Option<FrameDesc> {
        if !frame.stages.iter().any(|stage| stage.entry == LIGHTMAP) {
            return None;
        }
        let mut copy = frame.clone();
        copy.stages.retain(|stage| {
            !matches!(stage.name, "mirror view" | "shadow blur" | "sky" | "weather")
                && !matches!(stage.entry, SHADOW_MAP_ENTRY | SHADOW_RECEIVE | LENS_FLARE
                    | SUN_GLOW_MASK_ENTRY | SUN_GLOW_COPY | SUN_GLOW_DRAW | MIRROR | MIRROR_GLASS
                    | DETAIL_OBJECTS | FOG_SCREEN | LIGHT_DIFFUSE | LIGHT_SPECULAR)
                && !SUN_GLOW_BLUR.contains(&stage.entry)
        });
        copy.stages.extend(CameraChoices {
            skies: self.objects.skies.iter().flat_map(|(_, instances)| instances.iter().copied()).collect(),
            // The cells of one collection share its material.
            details: scene.one_per_material(self.details.instances.clone(), |_| ()),
            weather: self.weather.iter().flat_map(|layer| layer.instances()).map(|(instance, _)| instance).collect(),
            fog_screen: self.fog_screen.as_ref().map(|screen| screen.instance),
        }.stages(*view));
        // The frame has no light stage while no light reaches a surface in
        // view.
        for (name, entry, instances) in [
            ("dynamic lights", LIGHT_DIFFUSE, &self.lights.instances),
            ("specular lights", LIGHT_SPECULAR, &self.specular.instances),
        ] {
            copy.stages.extend(light_requests(scene, *view, light_stage(name, entry), instances));
        }

        let all_surfaces = self.surfaces.as_ref().map(|geometry| Arc::new(SurfaceView {
            geometry: Arc::clone(geometry), flags: None,
        }));
        let mirror_receivers = self.mirror_structure.receivers();
        // A reflected eye can see placements and BSP ranges absent even
        // from the real eye's all-headings union. Ordinary reflected
        // stages share the main window's formats and resource keys.
        let reflected = (!mirror_receivers.is_empty()).then(|| {
            let mut visible = warm.clone();
            let mut listed: HashSet<_> = visible.instances.iter().map(|&(index, _)| index).collect();
            visible.instances.extend(scene.instances.iter().enumerate()
                .filter(|(_, instance)| instance.tags.intersects(WORLD))
                .map(|(index, _)| index as u32)
                .filter(|&index| listed.insert(index))
                .map(|index| (index, 1.0)));
            Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })
        });
        for stage in &mut copy.stages {
            if matches!(stage.kind, StageKind::CeStructure(_)) && let Some(surfaces) = &all_surfaces {
                stage.kind = StageKind::CeStructure(Arc::clone(surfaces));
            }
            if stage.view.is_none() && stage.select.tags.intersects(WORLD) {
                stage.view.clone_from(&reflected);
            }
        }
        append_mirror_stages(&mut copy, view, mirror_receivers, all_surfaces.as_ref());

        if let Some(blur) = &self.shadows.blur && let Some(first) = self.shadows.casters.first() {
            let casters = shadow_families(scene, self.shadows.casters.iter().map(|caster| caster.mirror));
            if !casters.is_empty() {
                let [mut map, filter, _] = ce_shadow_stages(first, view, blur);
                let map_view = map.view.as_ref().map_or(*view, |own| own.view);
                map.view = Some(stage_view(map_view, casters));
                if !copy.shaders.iter().any(|shader| shader.id() == blur.id()) {
                    copy.shaders.push(blur.clone());
                }
                copy.stages.extend([map, filter]);
                // All casters share the receive shader and corner-fade map.
                // The representative supplies real receiver indices.
                if let Some([_, _, receive]) = self.warm_shadow(view) {
                    copy.stages.push(receive);
                }
            }
        }

        let mut meshes = HashSet::new();
        let flares: Vec<_> = self.flares.instances.clone().filter(|&index| {
            scene.instances.get(index as usize).is_some_and(|instance| meshes.insert(instance.mesh))
        }).collect();
        if !flares.is_empty() {
            copy.stages.push(ce_flare_stage(*view, flares));
        }
        copy.stages.extend(sun_stages(&self.sun_glow, view));
        Some(copy)
    }
}

fn stage_view(view: View, instances: impl IntoIterator<Item = u32>) -> Arc<StageView> {
    Arc::new(StageView {
        view,
        visible: Some(VisibleSet { instances: instances.into_iter().map(|index| (index, 1.0)).collect(), objects: Vec::new() }),
        viewport: None,
    })
}

/// What the frame picks by the camera's cluster, detail cell or fog, all of
/// it: every scenario sky, every detail collection, every weather palette
/// entry and the fog screen.
struct CameraChoices {
    skies: Vec<u32>,
    details: Vec<u32>,
    weather: Vec<u32>,
    fog_screen: Option<u32>,
}

impl CameraChoices {
    fn stages(&self, view: View) -> Vec<StageDesc> {
        let mut stages = Vec::new();
        if !self.skies.is_empty() {
            stages.push(ce_sky_stage(view, &self.skies));
        }
        if !self.details.is_empty() {
            stages.push(ce_detail_stage(view, self.details.iter().map(|&index| (index, 1.0)).collect()));
        }
        if !self.weather.is_empty() {
            stages.push(StageDesc {
                name: "weather",
                view: Some(stage_view(view, self.weather.iter().copied())),
                ..particle_stage(TargetRef::Ldr, TargetRef::Depth)
            });
        }
        stages.extend(self.fog_screen.map(|instance| ce_fog_screen_stage(view, instance)));
        stages
    }
}

/// `stage` over the parts of the light receivers `instances` that bring a
/// new pipeline or image. A receiver is one light's copy of the structure,
/// so most parts repeat another light's.
fn light_requests(scene: &Scene, view: View, stage: StageDesc, instances: &[u32]) -> Option<StageDesc> {
    let (mut pipelines, mut images) = (HashSet::new(), HashSet::new());
    let mut parts = Vec::new();
    for &index in instances {
        let Some(instance) = scene.instances.get(index as usize) else { continue };
        let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
        for (part, range) in mesh.desc.parts.iter().enumerate() {
            let Some(material) = scene.materials.get(range.material.0 as usize) else { continue };
            let Some(pass) = material.passes.pass(stage.entry, vertex_kind(instance.tags)) else { continue };
            let mut added = pipelines.insert(pipeline_key(&pass, TargetSetId(0), None));
            for texture in material.passes.textures(stage.entry) {
                added |= images.insert(texture.key);
            }
            if added {
                parts.push((index, part as u32));
            }
        }
    }
    let drawn: BTreeSet<u32> = parts.iter().map(|&(index, _)| index).collect();
    (!drawn.is_empty()).then(|| StageDesc {
        kind: StageKind::CeReceivers(Arc::new(ReceiverView::requests(parts))),
        view: Some(stage_view(view, drawn)),
        ..stage
    })
}

fn shadow_families(scene: &Scene, casters: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut meshes = HashSet::new();
    let mut families = HashMap::<_, HashSet<_>>::new();
    casters.into_iter().filter(|&index| {
        let Some(instance) = scene.instances.get(index as usize) else { return false };
        if !meshes.insert(instance.mesh) {
            return false;
        }
        let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize).map(|mesh| &mesh.desc) else { return false };
        let layout = mesh.layout_id();
        // A posed clone changes uniforms and material handles, but often
        // shares both the uploaded geometry and all the map's bindings.
        // The real parts still supply their passes and texture sources.
        let parts = mesh.parts.iter().filter_map(|part| {
            let material = &scene.materials.get(part.material.0 as usize)?.passes;
            let pass = material.pass(SHADOW_MAP_ENTRY, vertex_kind(instance.tags))?;
            (pass.layout == layout).then(|| (
                pipeline_key(&pass, TargetSetId(0), None),
                material.textures(SHADOW_MAP_ENTRY).into_iter().map(|texture| texture.key).collect::<Vec<_>>(),
            ))
        });
        let requested = families.entry(MeshKey::of(mesh)).or_default();
        // Inspect every part, even after finding the first new binding.
        let mut added = false;
        for part in parts {
            added |= requested.insert(part);
        }
        added
    }).collect()
}

fn append_mirror_stages(frame: &mut FrameDesc, view: &View, receivers: &[u32], surfaces: Option<&Arc<SurfaceView>>) {
    if receivers.is_empty() {
        return;
    }
    if frame.target_named("mirror").is_none() {
        frame.targets.extend(mirror_targets());
    }
    let own = stage_view(*view, receivers.iter().copied());
    for mut stage in [ce_mirror_reflection_stage(), ce_mirror_glass_stage()] {
        if let Some(surfaces) = surfaces {
            stage.kind = StageKind::CeStructure(Arc::clone(surfaces));
        }
        stage.view = Some(Arc::clone(&own));
        frame.stages.push(stage);
    }
}

fn sun_stages(sun: &CeSunGlow, view: &View) -> Vec<StageDesc> {
    let Some(table) = &sun.table else { return Vec::new() };
    let Some((entry, aimed)) = table.entries.iter().find_map(|entry| {
        let source = table.flares.sources.get(entry.source)?;
        let tag = table.flares.tags.get(source.tag)?;
        if tag.first_person_only {
            return None;
        }
        // The activation view can be indoors or facing away. Aim a local
        // view at a placed sun and use the same square/fade as the live
        // path, without changing its sky, flare list or occlusion state.
        let (position, _) = source.at(view.position);
        let forward: [f32; 3] = std::array::from_fn(|k| position[k] - view.position[k]);
        let distance = dot(forward, forward).sqrt();
        if !distance.is_finite() || distance <= 0.0 {
            return None;
        }
        let forward = forward.map(|v| v / distance);
        let up = if forward[2].abs() > 0.99 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        let aimed = View { forward, view: look_along(view.position, forward, up), ..*view };
        sun_glow_square(tag, source, &aimed).is_some_and(|square| square.fade > 0.0).then_some((entry, aimed))
    }) else { return Vec::new() };
    // Every sun uses the same two meshes and one material. One copy and
    // one blur request suffice: the ping-pong targets have identical formats.
    let mut entries = HashSet::new();
    ce_sun_glow_stages(entry, &aimed).into_iter()
        .filter(|stage| (!SUN_GLOW_BLUR.contains(&stage.entry) || stage.entry == SUN_GLOW_BLUR[0]) && entries.insert(stage.entry))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::bitmaps::bitmap_images::Image;
    use blam_sim::bitmaps::bitmap_texels::{Texels, TextureImage};
    use blam_sim::objects::lights_halo1::level_flare::{CeCoronaRotation, CeFlareTag, CeOcclusionOffset, FlarePlace, FlareSource, FlareTable};
    use blam_sim::render::render_view::reversed_infinite_projection;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_tags::math::real_math::Aabb;

    use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
    use crate::render::render_instance::{Instance, InstanceLighting, PickId};
    use crate::render::render_lightmap_shadows_halo1::{CeShadowMapMaterial, SHADOW_MIRROR, shadow_map_source};
    use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart, PartKind};
    use crate::render::render_structure_halo1::{MIRROR_COLOR, MIRROR_DEPTH, ce_level_frame};
    use crate::render::render_sun_glow_halo1::{SunGlowEntry, SunGlowTable};
    use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

    /// Five placements of four meshes on one set of buffers. Material 1
    /// differs from 0 in its uniforms alone, 2 in its image and 3 in its
    /// cull mode; the meshes draw `[0]`, `[1]`, `[0, 2]` and `[3]`, the
    /// first one twice.
    fn shadow_map_scene() -> Scene {
        let image = |alpha| Arc::new(Image::Flat(TextureImage {
            rgba: Texels::shared(vec![255, 255, 255, alpha]),
            width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0; 2],
        }));
        let base = image(255);
        let cutout = image(0);
        let source: Arc<str> = Arc::from(shadow_map_source());
        let mut scene = Scene::default();
        for (image, uv_scale, two_sided) in [
            (Arc::clone(&base), [1.0; 2], false),
            (Arc::clone(&base), [2.0; 2], false),
            (cutout, [1.0; 2], false),
            (base, [1.0; 2], true),
        ] {
            scene.materials.push(MaterialEntry {
                passes: Arc::new(CeShadowMapMaterial::new(&source, Some(image), uv_scale, true, two_sided)),
            });
        }
        let vertices: Arc<[u8]> = Arc::from(vec![0; 3 * skinned_layout().stride as usize]);
        let indices: Arc<[u32]> = Arc::from([0, 1, 2]);
        for materials in [&[0][..], &[1], &[0, 2], &[3]] {
            scene.meshes.push(MeshEntry { desc: MeshDesc {
                layout: skinned_layout(), bounds: Aabb::EMPTY, vertices: Arc::clone(&vertices), indices: Arc::clone(&indices),
                parts: materials.iter().map(|&id| MeshPart {
                    index_start: 0, index_count: 3, material: MaterialId(id), kind: PartKind::Opaque, sort: None,
                }).collect(),
                streams: Vec::new(),
            } });
        }
        for mesh in [0, 0, 1, 2, 3] {
            scene.instances.push(Instance {
                mesh: MeshId(mesh), transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None,
                fade: Default::default(), cluster: None, tags: SHADOW_MIRROR, pick: PickId::NONE,
            });
        }
        scene
    }

    #[test]
    fn ce_preload_keeps_different_shadow_maps_on_shared_geometry() {
        // Duplicate placement and a material clone that changes only
        // uniforms are covered by instance 0. A later map and cull mode
        // remain distinct, even on the exact same vertex and index buffers.
        assert_eq!(shadow_families(&shadow_map_scene(), 0..5), [0, 3, 4]);
    }

    /// A light's receivers repeat every environment of the level, so only
    /// the parts with a new image or state are asked for.
    #[test]
    fn ce_preload_asks_once_for_each_light_receiver_binding() {
        let scene = shadow_map_scene();
        let stage = light_stage("dynamic lights", SHADOW_MAP_ENTRY);
        let stage = light_requests(&scene, View::default(), stage, &[0, 1, 2, 3, 4]).unwrap();
        assert_eq!(stage.view.as_ref().unwrap().visible.as_ref().unwrap().instances, [(0, 1.0), (3, 1.0), (4, 1.0)]);
        let StageKind::CeReceivers(receivers) = &stage.kind else { panic!("{:?}", stage.kind) };
        let parts = |instance| receivers.parts(instance).collect::<Vec<_>>();
        assert_eq!([parts(0), parts(3), parts(4)], [vec![0], vec![1], vec![0]]);
        // The plan drops a receiver part without indices.
        let mut indices = Vec::new();
        assert_eq!(receivers.collect(3, 1, &scene, &mut indices), Some(0..3));
        // No light answers the entry, or there is none: no stage.
        assert!(light_requests(&scene, View::default(), light_stage("dynamic lights", LIGHT_DIFFUSE), &[0]).is_none());
        assert!(light_requests(&scene, View::default(), light_stage("dynamic lights", SHADOW_MAP_ENTRY), &[]).is_none());
    }

    /// The live frame draws the camera's own sky, cells, weather and fog
    /// screen; the private one asks for all of them, and one placement of
    /// a material stands for the others.
    #[test]
    fn ce_preload_lists_what_the_camera_chooses_from() {
        let none = CameraChoices { skies: Vec::new(), details: Vec::new(), weather: Vec::new(), fog_screen: None };
        assert!(none.stages(View::default()).is_empty());
        let all = CameraChoices { skies: vec![1, 2], details: vec![3], weather: vec![4, 5], fog_screen: Some(6) };
        let stages: Vec<_> = all.stages(View::default()).into_iter().map(|stage| {
            assert_eq!(stage.targets.color, [TargetRef::Ldr]);
            let drawn = stage.view.unwrap().visible.as_ref().unwrap().instances.iter().map(|&(index, _)| index).collect::<Vec<_>>();
            (stage.name, stage.depth_read_only, drawn)
        }).collect();
        assert_eq!(stages, [
            ("sky", false, vec![1, 2]),
            ("detail objects", false, vec![3]),
            ("weather", true, vec![4, 5]),
            ("fog screen", true, vec![6]),
        ]);
        let scene = shadow_map_scene();
        assert_eq!(scene.one_per_material(0..5, |_| ()), [0, 2, 3, 4]);
        // Two placements that bind different images of their own are two.
        assert_eq!(scene.one_per_material(0..5, |index| index), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn ce_preload_requests_one_sun_family_from_behind_at_both_aspects() {
        let sources = vec![FlareSource {
            place: FlarePlace::Sky { direction: [1.0, 0.0, 0.0] },
            tag: 0, color: [1.0; 4], value: 1.0, scale: 1.0, sky: Some(0),
        }];
        let tags = vec![CeFlareTag {
            path: "sun".to_owned(), cos_falloff: 1.0, cos_cutoff: 0.0, occlusion_radius: 50.0,
            occlusion_offset: CeOcclusionOffset::TowardViewer,
            near_fade: 0.0, far_fade: 0.0, no_occlusion_test: false, first_person_only: false,
            sun: true, scale_by_marker: false, rotation_function: CeCoronaRotation::None,
            rotation_scale: std::f32::consts::TAU, corona_scale: [1.0; 2], reflections: Vec::new(), images: Vec::new(),
        }];
        let table = Arc::new(SunGlowTable {
            flares: Arc::new(FlareTable { tags, sources, first_instance: 10, lights: Vec::new(), sky_markers: Vec::new() }),
            entries: vec![SunGlowEntry { source: 0, square: 20, draw: 21 }],
        });
        let sun = CeSunGlow { table: Some(Arc::clone(&table)), ..CeSunGlow::default() };
        for size in [[640, 480], [1280, 480]] {
            let forward = [-1.0, 0.0, 0.0];
            let view = View {
                forward, size,
                view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
                projection: reversed_infinite_projection(1.2, size[0] as f32 / size[1] as f32, 0.05),
                ..View::default()
            };
            assert!(sun.visible(&view, &[10], 0.0).is_empty());
            let stages = sun_stages(&sun, &view);
            assert_eq!(stages.iter().map(|s| s.entry).collect::<Vec<_>>(),
                [SUN_GLOW_MASK_ENTRY, SUN_GLOW_COPY, SUN_GLOW_BLUR[0], SUN_GLOW_DRAW]);
            let aimed = stages[0].view.as_ref().unwrap().view;
            assert_eq!(aimed.size, view.size);
            assert_eq!(aimed.projection, view.projection);
            assert_eq!(sun.visible(&aimed, &[10], 0.0), table.entries);
            assert_eq!(view.forward, forward);
        }
    }

    #[test]
    fn ce_preload_includes_mirror_readers_without_a_live_reflected_window() {
        let mut frame = ce_level_frame([0.0; 3]);
        assert_eq!(frame.target_named("mirror"), None);
        let count = frame.stages.len();
        append_mirror_stages(&mut frame, &View::default(), &[42], None);
        assert_eq!(frame.target_named("mirror"), Some(MIRROR_COLOR));
        assert_eq!(frame.target_named("mirror depth"), Some(MIRROR_DEPTH));
        for (stage, entry) in frame.stages[count..].iter().zip([MIRROR, MIRROR_GLASS]) {
            assert_eq!(stage.entry, entry);
            assert_eq!(stage.targets.depth, Some(TargetRef::Depth));
            assert_eq!(stage.view.as_ref().unwrap().visible.as_ref().unwrap().instances, [(42, 1.0)]);
        }
        assert_eq!(frame.stages.len(), count + 2);
    }
}
