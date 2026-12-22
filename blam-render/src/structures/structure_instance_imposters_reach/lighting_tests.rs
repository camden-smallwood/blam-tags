//! Same camera, same authored placement, both endpoints of Sapien's instance
//! imposter switch (`0x140A565F0`), plus the background with neither endpoint.

use super::{IMPOSTER, ImposterEntry, imposter_stage};
use crate::cache::{ResourceCaches, cache_budget::Budget};
use crate::rasterizer::{Gpu, SceneTargets, read_back_rgba8, read_back_rgba16f};
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::render::render::{PlannedBatch, draw_until_ready, plan_frame};
use crate::render::render_mesh::PartKind;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{ClearValues, FrameDesc, StageDesc, StageKind, TargetFormats, TargetRef, TargetSet};
use crate::render::render_structure::LevelScene;
use crate::render::render_structure_reach::ReachBitmap;
use crate::render::render_visibility::{VisibleSet, visible_level};
use crate::render::views::render_player_view::{BitmapSource, LevelSource};
use crate::render::views::render_player_view_reach::{ALBEDO_TARGET, build_reach_level_scene};
use crate::render_methods::render_method_submit::{DrawContext, MaterialTexture};
use blam_shade::interface::{TextureKind, ValueType, texture_binding_name};
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_objects_static_lighting_reach::{ReachObjectLighting, reach_default_object_lighting, reach_pass_light};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_level_assembly_reach::reach_level_assembly;
use blam_sim::scenario::scenario_lightmap::LightmapKind;
use blam_sim::scenario::scenario_lightmap_reach::{ReachInstanceLighting, reach_probe};
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::structures::structure_instance_imposters_reach::{InstanceImposter, InstanceImposterKind, instance_imposters_load};
use blam_sim::structures::structure_lighting_info_reach::{AnalyticalLightIndex, reach_lighting_info_load, uber_light};
use blam_sim::tag_files::BackendTags;
use blam_sim::tag_files::tag_reads::source_read_tag;
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_tags::bitmap::Bitmap;
use blam_tags::bitmap::level::{DecodedBitmapLevel, decoded_bitmap_level};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::floating_point_tools::half_to_f32;
use std::sync::Arc;

mod diffuse;
#[path = "hdr_tests.rs"]
mod hdr_tests;

const SCENARIO: &str = "levels\\multi\\20_sword_slayer\\20_sword_slayer";
const SIZE: [u32; 2] = [384, 216];
const WIDTH: usize = SIZE[0] as usize;
const HEIGHT: usize = SIZE[1] as usize;
const FOV: f32 = 0.9;
const MIN_INTERIOR: usize = 16_384;

#[test]
#[ignore = "Reach kit and GPU; compares the authored polygon against its held original"]
fn sword_slayer_polygon_imposter_lighting_pair() {
    // Keep the recorded pitch just below the pole: the next f32
    // (FRAC_PI_2) reverses the sign of cos(pitch) and the view basis.
    compare(InstanceImposterKind::Polygon, 1631, camera([-128.52466, 45.030823, 23.738752], 0.0, std::f32::consts::FRAC_PI_2.next_down()));
}

#[test]
#[ignore = "Reach kit and GPU; compares the authored atlas card against its held original"]
fn sword_slayer_card_imposter_lighting_pair() {
    compare(InstanceImposterKind::Card, 266, camera([-123.59895, 47.514202, 26.433512], -1.5708796, -6.843_239_3e-9));
}

fn camera([x, y, z]: [f32; 3], yaw: f32, pitch: f32) -> FlyingCamera {
    FlyingCamera { position: RealPoint3d { x, y, z }, yaw, pitch, fov_y: FOV, speed: 1.0 }
}

fn compare(kind: InstanceImposterKind, placement: u16, camera: FlyingCamera) {
    let Some(tags) = blam_tags::test_kits::game_kit_tags(GameId::HaloReach) else { return };
    let Some(gpu) = crate::harness::device::gpu_for("sword_slayer_imposter_lighting_pair") else { return };
    let source = LevelSource { host: crate::host::test_host(), tags_root: tags, game: GameId::HaloReach, definitions_root: blam_tags::test_kits::definitions_root(), kit_root: None };
    let provider = BackendTags::kit_folder(source.game, &source.tags_root, &source.definitions_root);
    let level = level_load(&provider, SCENARIO, Some(BspSelection::ZoneSet(0)), &CreationOptions::default()).expect("Sword Slayer zone set 0");
    let assembly = reach_level_assembly(&level, &provider);
    let scene = build_reach_level_scene(&level, &source, &assembly);
    let part = scene.reach.as_ref().expect("Reach part");
    let placed = part.imposters.as_ref().expect("composed imposters");
    let baked = instance_imposters_load(&provider, &level);
    let bsp = baked.bsps.iter().find(|bsp| bsp.bsp == 0).expect("Sword Slayer main BSP bake");
    let mesh = bsp.build.imposters.iter().find(|mesh| mesh.instance == placement).expect("authored stand-in");
    assert_eq!(mesh.kind, kind);
    let entry = placed.selection.entries.iter().find(|entry| entry.bsp == bsp.bsp && entry.imposter.instance == placement && entry.instance.is_some()).expect("linked stand-in");
    let original = super::placed_instances(&scene.origins)[&(entry.bsp, placement)];
    // The original shaders' diagnostic taps read signed values and alpha.
    let targets = SceneTargets::new_with_hdr(gpu, SIZE, wgpu::TextureFormat::Rgba16Float);
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let walked = visible_level(&level, &scene, &camera, SIZE, false, &mut CameraClusterState::default());
    assert!(walked.start.is_some() && walked.visible.instances.iter().any(|&(id, _)| id == original), "fixture is not reached by the camera's walk");
    let view = camera.view(SIZE);
    part.set_frame_view(view);
    part.set_frame_cluster(walked.start);
    part.set_frame_clusters(Some(walked.clusters.iter().map(|cluster| (cluster.bsp, cluster.cluster)).collect()));
    part.view_camera_fx();
    let stops = part.applied_stops.lock().expect("exposure").expect("applied exposure");
    assert_eq!(stops, 0.0, "the recorded camera's fixed exposure");
    let frames = [Endpoint::Neither, Endpoint::Original, Endpoint::Imposter].map(|mode| {
        endpoint(&scene, &walked.visible, &view, entry, original, mode)
    });
    let draw = |caches: &mut ResourceCaches, frame: &FrameDesc, visible: &VisibleSet| {
        let stats = draw_until_ready(gpu, frame, &scene.scene, visible, caches, &view, &targets);
        assert_eq!(stats.draws_waiting, 0, "the shot did not settle");
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
    };
    let lit = frames.each_ref().map(|(frame, visible)| {
        draw(&mut caches, &through_static(frame), visible);
        Sample::read(gpu, &targets)
    });
    let pixels = shared_interior(&lit);
    assert!(pixels.len() >= MIN_INTERIOR, "only {} shared interior pixels", pixels.len());

    let loaded_bsp = level.bsps.iter().find(|loaded| loaded.index == entry.bsp).expect("selected BSP");
    let authored = &loaded_bsp.structure.instances[usize::from(placement)];
    let maps = &assembly.bsp(entry.bsp).expect("Reach BSP assembly").lighting;
    let (record, analytical) = maps.instances[usize::from(placement)];
    let instance = &scene.scene.instances[original as usize];
    let mesh_desc = &scene.scene.meshes[instance.mesh.0 as usize].desc;
    assert!(mesh_desc.parts.iter().all(|part| part.kind == PartKind::Opaque));
    match kind {
        InstanceImposterKind::Polygon => {
            assert!(matches!(record, ReachInstanceLighting::Probe { probe: 301, .. }));
            assert!(matches!(instance.lighting, crate::render::render_instance::InstanceLighting::Probe(_)));
            assert!(assembly.analytical_light(analytical).is_some_and(|light| !light.directional), "the probe must exercise a positional analytical light");
        }
        InstanceImposterKind::Card => {
            assert_eq!(record, ReachInstanceLighting::PerPixel);
            assert_eq!(instance.lighting, crate::render::render_instance::InstanceLighting::PerPixel { bsp: entry.bsp });
        }
        InstanceImposterKind::RainbowBox => unreachable!("only authored stand-ins"),
    }
    let uv_count = loaded_bsp.lightmap.as_ref().and_then(|l| l.per_instance_uvs.get(usize::from(placement))).map_or(0, |uvs| uvs.uvs.len());
    eprintln!(
        "{kind:?}: BSP {} ({}) placement {placement} {:?}, definition {:?}, cluster {:?}; transform {:?}, {:?}",
        entry.bsp, bsp.tag.path, authored.name, authored.definition, entry.cluster, instance.transform, authored.lightmapping_policy
    );
    eprintln!(
        "lightmap {record:?}, effective {:?}, UVs {uv_count}, maps {:?}, analytical {analytical} {:?}, cubemap {:?}; bake group {} policy {} atlas {:?} tile scale {:?}",
        instance.lighting, maps.per_pixel.as_ref().map(|(a, b, scale)| (&a.path, &b.path, scale)),
        assembly.analytical_light(analytical), instance.cubemap, mesh.group, mesh.policy, bsp.atlas.as_ref().map(|a| &a.path), bsp.atlas_tile_scale
    );
    // Derive the expectations from the loaded tag records, before the
    // assembly chooses a draw path or changes the probe's terms.
    let lightmap = loaded_bsp.lightmap.as_ref().expect("the original is lightmapped");
    let raw = &lightmap.instances[usize::from(placement)];
    let (expected, legacy_probe) = match kind {
        InstanceImposterKind::Polygon => {
            let probe = raw.probe_block.expect("the placement names a single probe");
            assert_eq!(probe, 301);
            let (mut terms, probe_light) = reach_probe(&lightmap.stored_probes[usize::from(probe)]).expect("Reach probe");
            let AnalyticalLightIndex::Uber { bsp, instance } = AnalyticalLightIndex::from_raw(probe_light) else {
                panic!("the authored probe must name an uber light");
            };
            let info = reach_lighting_info_load(&provider, &level, &mut Vec::new());
            let (_, info) = info.iter().find(|(index, _)| *index == bsp).expect("the probe's lighting-info tag");
            let (direction, intensity, directional) = uber_light(info, instance).expect("the probe's authored uber light");
            assert!(!directional, "the probe must exercise a positional analytical light");
            // These records name the same light; the replay isolates the
            // old object-lighting treatment of the original mesh.
            assert_eq!(raw.analytical_light_index, probe_light);
            let legacy = reach_pass_light(&terms, Some((direction, intensity)));
            eprintln!("authored probe {probe}: analytical ID {probe_light}, authored mask {}; legacy object-mixed constants {legacy:?}", terms[0][3]);
            terms[2][3] = 1.0; // The probe names an analytical light; keep its authored mask in terms[0][3].
            let start = crate::render::render_structure::starting_camera(&scene.scene).view(SIZE).position;
            let weather = blam_sim::effects::rain_reach::reach_weather_load(&provider, &level, &mut Vec::new()).sample(start);
            let light = ReachObjectLighting {
                dual_vmf: terms, direction, intensity: intensity.map(|c| c * weather.dim_point_light),
                mountain: None, bounce: None, gel_sky: None,
            };
            (OriginalLighting { light, directional, per_pixel: None }, Some(legacy))
        }
        InstanceImposterKind::Card => {
            assert_eq!(raw.analytical_light_index, 0, "the card's original names no analytical light");
            let LightmapKind::ReachDualVmf { a, b, scale } = &lightmap.kind else {
                panic!("the card's original uses the authored per-pixel maps");
            };
            let bitmap = |path: &str, kind| BitmapSource { source: source.tag_source(), path: path.to_owned(), image: 0, kind };
            let clamp = crate::rasterizer::rasterizer_sampler_state_cache::SamplerState::bilinear_clamp();
            let direction = ReachBitmap(bitmap(&a.path, TextureKind::D2)).texture(clamp);
            let intensity = bitmap(&b.path, TextureKind::D2Array).texture(clamp);
            let sky = &assembly.skies[0];
            let base = sky.dual_vmf.map_or_else(|| reach_default_object_lighting(0.0), |terms| reach_pass_light(&terms, sky.sun));
            let light = ReachObjectLighting { intensity: [0.0; 3], ..base };
            (OriginalLighting { light, directional: true, per_pixel: Some(([direction, intensity], *scale)) }, None)
        }
        InstanceImposterKind::RainbowBox => unreachable!("only authored stand-ins"),
    };
    eprintln!(
        "camera [{},{},{},{},{}]; size {SIZE:?}, vertical FOV {FOV}, zone 0, view cluster {:?}, exposure {stops} stops; {} shared interior pixels",
        camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.pitch, walked.start, pixels.len()
    );
    for (i, (frame, visible)) in frames.iter().enumerate() {
        let plan = plan_frame(frame, &scene.scene, visible, &view, &TargetFormats::scene(frame));
        let draws = |id| {
            frame.stages.iter().zip(&plan.stages).flat_map(|(stage, planned)| {
                planned.batches.iter().filter_map(|batch| {
                    let records = &plan.record_instances[batch.first as usize..(batch.first + batch.count) as usize];
                    records.contains(&id).then_some((stage.name, batch.material.0, batch.part))
                })
            }).collect::<Vec<_>>()
        };
        let real_draws = draws(original);
        let imposter_draws = draws(entry.scene);
        eprintln!("endpoint {i}: original mesh {} ({} parts) {real_draws:?}, imposter {imposter_draws:?}", instance.mesh.0, mesh_desc.parts.len());
        assert_eq!(!real_draws.is_empty(), i == 1, "original draw ownership");
        assert_eq!(imposter_draws.len(), usize::from(i == 2), "imposter draw ownership");
        assert_eq!(real_draws.iter().any(|(stage, _, _)| *stage == "static lighting"), i == 1, "fixture's original must exercise its static lighting shader");
        for (stage, planned) in frame.stages.iter().zip(&plan.stages).filter(|(stage, _)| stage.name == "static lighting" || stage.entry == IMPOSTER) {
            for batch in &planned.batches {
                let records = &plan.record_instances[batch.first as usize..(batch.first + batch.count) as usize];
                if (i == 1 && records.contains(&original)) || (i == 2 && records.contains(&entry.scene)) {
                    report_bindings(&scene.scene, &view, stage, batch, records, (i == 1).then_some(&expected));
                }
            }
        }
    }

    // Replay 117 into half-float to preserve the independent bake math and
    // its original tolerance, without introducing surface 16's quantization.
    let (frame, visible) = &frames[2];
    let bake_frame = direct_bake_frame(frame, imposter_draw_at(frame, entry.scene));
    draw(&mut caches, &bake_frame, visible);
    let bake = Sample::read(gpu, &targets);
    let atlas = (kind == InstanceImposterKind::Card).then(|| {
        let reference = bsp.atlas.as_ref().expect("the selected card has an atlas");
        let tag = source_read_tag(&source.tag_source(), &reference.path, "bitmap", *b"bitm").expect("card atlas tag");
        let bitmap = Bitmap::new(&tag).expect("card atlas bitmap");
        let image = bitmap.image(0).expect("card atlas image 0");
        let srgb = crate::render::views::render_player_view::curve_reads_srgb(image.curve(), image.format().expect("card atlas format"));
        let mip0 = decoded_bitmap_level(&tag, 0, 0).expect("card atlas mip 0");
        (mip0, bsp.atlas_tile_scale, srgb)
    });
    let (frame, visible) = &frames[1];
    let albedo_frame = through_static(frame);
    draw(&mut caches, &albedo_frame, visible);
    let albedo_target = frame_texture(gpu, &mut caches, &albedo_frame, &targets, ALBEDO_TARGET, wgpu::TextureFormat::Rgba8UnormSrgb);
    let albedo = read_back_rgba8(gpu, &albedo_target);
    let final_rgb = frames.each_ref().map(|(frame, visible)| {
        draw(&mut caches, frame, visible);
        (read_back_rgba8(gpu, &targets.ldr), read_back_rgba16f(gpu, &targets.hdr))
    });
    draw(&mut caches, frame, visible);
    let repeat = read_back_rgba8(gpu, &targets.ldr);
    let repeat_hdr = read_back_rgba16f(gpu, &targets.hdr);
    let repeat_changes = pixels.iter().filter(|&&p| {
        let rgb = 4*p..4*p+3;
        repeat[rgb.clone()] != final_rgb[1].0[rgb.clone()] || repeat_hdr[rgb.clone()] != final_rgb[1].1[rgb]
    }).count();
    eprintln!("unchanged original repeat: {repeat_changes}/{} shared pixels changed in final HDR or sRGB", pixels.len());
    assert_eq!(repeat_changes, 0, "the fixed original's shared interior changed on repeat");
    report_pair(&pixels, &lit, &final_rgb, &albedo);
    if let Some(legacy) = legacy_probe {
        use crate::render_methods::render_method_submit_reach::LEGACY_STRUCTURE_PROBE;
        let prefix = through_static(frame);
        let previous = LEGACY_STRUCTURE_PROBE.replace(Some((original, legacy)));
        draw(&mut caches, &prefix, visible);
        LEGACY_STRUCTURE_PROBE.set(previous);
        let legacy = Sample::read(gpu, &targets);
        draw(&mut caches, &prefix, visible);
        assert_legacy_change(&pixels, &lit[1], &legacy, &Sample::read(gpu, &targets));
    }
    report_bake(mesh, &view, &bake, &pixels, stops, atlas.as_ref());
    diffuse::check(gpu, &targets, &mut caches, &source, &scene.scene, &through_static(frame), visible, &view, original, &lit[1], &pixels, &expected, &lightmap.kind);
}

struct OriginalLighting {
    light: ReachObjectLighting,
    directional: bool,
    per_pixel: Option<([MaterialTexture; 2], f32)>,
}

impl OriginalLighting {
    fn float_row(&self, name: &str) -> Option<[f32; 4]> {
        match name {
            "k_ps_analytical_light_direction" | "v_analytical_light_direction" => {
                let [x, y, z] = self.light.direction;
                Some([x, y, z, 0.0])
            }
            "k_ps_analytical_light_intensity" | "v_analytical_light_intensity" => {
                let [r, g, b] = self.light.intensity;
                Some([r, g, b, 0.0])
            }
            "p_lightmap_compress_constant_0" => Some([self.per_pixel.as_ref().map_or(0.0, |(_, scale)| *scale), 0.0, 0.0, 0.0]),
            _ => name.strip_prefix("p_lighting_constant_").or_else(|| name.strip_prefix("v_lighting_constant_"))
                .and_then(|lane| lane.parse::<usize>().ok()).and_then(|lane| self.light.dual_vmf.get(lane).copied()),
        }
    }
}

fn report_bindings(scene: &Scene, view: &View, stage: &StageDesc, batch: &PlannedBatch, records: &[u32], expected: Option<&OriginalLighting>) {
    let draw = DrawContext {
        stage: stage.name, view: stage.view.as_ref().map_or(view, |own| &own.view), scene,
        instance: batch.instance, instances: records, mesh: batch.mesh, part: batch.part, pass: &batch.pass,
    };
    let material = scene.materials[batch.material.0 as usize].passes.as_ref();
    let interface = batch.pass.interface.as_ref().expect("authored shader interface");
    let textures = material.draw_textures(stage.entry, &draw);
    let mut bindings: Vec<_> = interface.textures.iter().collect();
    bindings.sort_by_key(|binding| binding.binding);
    assert_eq!(bindings.len(), textures.len());
    let mut checked = 0;
    let mut map_bindings = [false; 2];
    let mut compression = false;
    for (binding, texture) in bindings.into_iter().zip(&textures) {
        if binding.name.contains("lightprobe") || binding.name.contains("imposter_atlas") {
            eprintln!("{} part {}: {} → {texture:?}", stage.name, batch.part, binding.name);
        }
        if let Some(expected) = expected {
            let map = match texture_binding_name(&binding.name).1 {
                "lightprobe_dir_and_bandwidth_ps" => Some((0, TextureKind::D2)),
                "lightprobe_hdr_color_ps" => Some((1, TextureKind::D2Array)),
                _ => None,
            };
            if let Some((index, kind)) = map {
                let (maps, _) = expected.per_pixel.as_ref().expect("only the per-pixel original reads these BSP lightmaps");
                assert_eq!(binding.kind, kind, "{}", binding.name);
                assert_eq!((&texture.key, texture.sampler), (&maps[index].key, maps[index].sampler), "{}", binding.name);
                map_bindings[index] = true;
                checked += 1;
            }
        }
        if binding.name.contains("imposter_atlas") {
            assert_eq!(texture.sampler, crate::rasterizer::rasterizer_sampler_state_cache::SamplerState::bilinear_clamp());
        }
    }
    let bytes = stage.draw_block(material, &draw, &[]);
    for member in interface.block.iter().flat_map(|block| &block.members) {
        let name = member.name.as_str();
        let at = member.offset as usize;
        let word = |lane: usize| {
            let start = at + lane * 4;
            u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
        };
        if name == "k_ps_bool_is_uber_light_directional" {
            let submitted = word(0);
            eprintln!("{} part {}: {name} {submitted}", stage.name, batch.part);
            if let Some(expected) = expected {
                assert!(matches!(member.ty, ValueType::Int | ValueType::UInt));
                assert_eq!(submitted, u32::from(expected.directional), "{} part {}: {name}", stage.name, batch.part);
                checked += 1;
            }
            continue;
        }
        let row = expected.and_then(|expected| expected.float_row(name));
        if row.is_some() || matches!(name, "g_exposure" | "k_ps_wetness_coefficients") {
            let lanes = match member.ty {
                ValueType::Float => 1,
                ValueType::Vec2 => 2,
                ValueType::Vec3 => 3,
                ValueType::Vec4 => 4,
                ty => panic!("unexpected {name} type {ty:?}"),
            };
            let submitted: Vec<_> = (0..lanes).map(|lane| f32::from_bits(word(lane))).collect();
            eprintln!("{} part {}: {name} {submitted:?}", stage.name, batch.part);
            if let Some(row) = row {
                assert_eq!(submitted.as_slice(), &row[..lanes], "{} part {}: {name}", stage.name, batch.part);
                compression |= name == "p_lightmap_compress_constant_0";
                checked += 1;
            }
        }
    }
    if expected.is_some() {
        assert!(checked > 0, "original part {} reflects no lighting inputs", batch.part);
    }
    if expected.is_some_and(|expected| expected.per_pixel.is_some()) {
        assert!(map_bindings.into_iter().all(|bound| bound) && compression, "original part {} must read both lightmaps and the BSP scalar", batch.part);
    }
}

#[derive(Clone, Copy)]
enum Endpoint {
    Neither,
    Original,
    Imposter,
}

fn endpoint(scene: &LevelScene, common: &VisibleSet, view: &View, selected: &ImposterEntry, original: u32, mode: Endpoint) -> (FrameDesc, VisibleSet) {
    let part = scene.reach.as_ref().expect("Reach part");
    let mut visible = common.clone();
    visible.instances.retain(|&(id, _)| id != original);
    if matches!(mode, Endpoint::Original) {
        visible.instances.push((original, 1.0));
    }
    part.set_frame_visible(&visible);
    let mut frame = part.frame();
    for stage in frame.stages.iter_mut().filter(|stage| stage.entry == IMPOSTER) {
        let own = Arc::make_mut(stage.view.as_mut().expect("imposter stage view"));
        own.visible.as_mut().expect("imposter stage visible set").instances.retain(|&(id, _)| id != selected.scene);
    }
    if matches!(mode, Endpoint::Imposter) {
        use crate::render::render_objects_reach::imposters::OBJECT_IMPOSTER;
        let at = frame.stages.iter().position(|stage| stage.entry == OBJECT_IMPOSTER).unwrap_or_else(|| stage_at(&frame, "single pass objects"));
        frame.stages.insert(at, imposter_stage(view, vec![(selected.scene, 1.0)]));
    }
    (frame, visible)
}

fn stage_at(frame: &FrameDesc, name: &str) -> usize {
    frame.stages.iter().position(|stage| stage.name == name).unwrap_or_else(|| panic!("no Reach stage {name}"))
}

fn imposter_draw_at(frame: &FrameDesc, instance: u32) -> usize {
    frame.stages.iter().position(|stage| {
        stage.entry == IMPOSTER && stage.view.as_ref().and_then(|view| view.visible.as_ref())
            .is_some_and(|visible| visible.instances.iter().any(|&(id, _)| id == instance))
    }).expect("forced explicit 117 draw")
}

fn prefix(frame: &FrameDesc, count: usize) -> FrameDesc {
    let mut out = frame.clone();
    out.stages.truncate(count);
    out
}

fn direct_bake_frame(frame: &FrameDesc, draw: usize) -> FrameDesc {
    let mut out = prefix(frame, draw + 1);
    out.stages[draw].targets.color[0] = TargetRef::Hdr;
    out.stages.insert(draw, clear_target(TargetRef::Hdr, [0.0; 4]));
    out
}

fn clear_target(target: TargetRef, color: [f64; 4]) -> StageDesc {
    StageDesc {
        name: "test clear",
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![target], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some(color), depth: None, stencil: None }),
        ..StageDesc::default()
    }
}

fn frame_texture(
    gpu: &Gpu, caches: &mut ResourceCaches, frame: &FrameDesc, targets: &SceneTargets, target: TargetRef, expected: wgpu::TextureFormat,
) -> Arc<crate::rasterizer::GpuTexture> {
    let TargetRef::Frame(index) = target else { unreachable!("expected a frame target") };
    let (format, size, ordinal) = frame.targets_for_output(gpu, targets)[index as usize];
    assert_eq!((format, size), (expected, SIZE));
    caches.meshes.frame.target_nth(gpu, format, size, ordinal)
}

fn through_static(frame: &FrameDesc) -> FrameDesc {
    let static_at = frame.stages.iter().rposition(|stage| {
        crate::rasterizer::rasterizer_stipple_reach::unfade(stage.entry).0 == crate::render::views::render_player_view_reach::STATIC_LIGHTING
    }).expect("static lighting stage");
    prefix(frame, static_at + 1)
}

struct Sample {
    hdr: Vec<u16>,
    depth: Vec<f32>,
}

impl Sample {
    fn read(gpu: &Gpu, targets: &SceneTargets) -> Self {
        Self { hdr: read_back_rgba16f(gpu, &targets.hdr), depth: read_back_depth(gpu, &targets.depth) }
    }
}

fn shared_interior([neither, real, imposter]: &[Sample; 3]) -> Vec<usize> {
    // Reversed depth must move toward the camera with either endpoint. A
    // colour-only change can be a shadow cast onto another surface; a
    // depth-only change can be a z prepass with no surviving colour draw.
    let covered: Vec<bool> = (0..WIDTH * HEIGHT).map(|p| {
        let rgb = 4*p..4*p+3;
        [real, imposter].iter().all(|shot| shot.depth[p] > neither.depth[p] && shot.hdr[rgb.clone()] != neither.hdr[rgb.clone()])
    }).collect();
    (2..HEIGHT - 2).flat_map(|y| (2..WIDTH - 2).map(move |x| (x, y))).filter_map(|(x, y)| {
        ((y - 2..=y + 2).all(|row| covered[row * WIDTH + x - 2..=row * WIDTH + x + 2].iter().all(|&same| same))).then_some(y * WIDTH + x)
    }).collect()
}

fn assert_legacy_change(pixels: &[usize], corrected: &Sample, legacy: &Sample, repeat: &Sample) {
    let delta = rgb_quantiles(pixels, |p| sub(hdr_rgb(&corrected.hdr, p), hdr_rgb(&legacy.hdr, p)));
    let mut changed = 0;
    for &p in pixels {
        assert_eq!(corrected.depth[p], legacy.depth[p], "legacy replay changed depth at ({}, {})", p % WIDTH, p / WIDTH);
        assert_eq!(corrected.depth[p], repeat.depth[p], "unchanged replay changed depth at ({}, {})", p % WIDTH, p / WIDTH);
        let corrected = hdr_rgb(&corrected.hdr, p);
        assert_eq!(corrected, hdr_rgb(&repeat.hdr, p), "unchanged replay changed static HDR at ({}, {})", p % WIDTH, p / WIDTH);
        changed += usize::from(corrected != hdr_rgb(&legacy.hdr, p));
    }
    eprintln!(
        "corrected − legacy original after static lighting: per-channel p10/p50/p90 {delta:?}; {changed}/{} shared pixels changed",
        pixels.len()
    );
    // The captured polygon changes across its interior. Count differences
    // in stored half-floats on this GPU, including single steps; the exact
    // unchanged replay distinguishes them from frame-to-frame variation.
    assert!(changed > pixels.len() / 2, "legacy replay must change the majority of the polygon's shared interior");
}

fn report_pair(pixels: &[usize], lit: &[Sample; 3], final_rgb: &[(Vec<u8>, Vec<u16>); 3], albedo: &[u8]) {
    let stats = |label, sample: &dyn Fn(usize, usize) -> [f32; 3]| {
        let quantiles = rgb_quantiles(pixels, |p| sub(sample(2, p), sample(1, p)));
        eprintln!("{label}: signed imposter − original, per-channel p10/p50/p90 {quantiles:?}");
    };
    stats("HDR after static lighting", &|mode, p| hdr_rgb(&lit[mode].hdr, p));
    stats("HDR at composite input", &|mode, p| hdr_rgb(&final_rgb[mode].1, p));
    stats("final sRGB bytes", &|mode, p| std::array::from_fn(|c| f32::from(final_rgb[mode].0[4*p+c])));
    stats("final sRGB decoded to linear", &|mode, p| std::array::from_fn(|c| {
        let v = f32::from(final_rgb[mode].0[4*p+c]) / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    }));
    for &p in pixels.iter().skip(pixels.len() / 12).step_by((pixels.len() / 6).max(1)).take(6) {
        eprintln!(
            "({}, {}): albedo {:?}, depth {:?}, static HDR {:?}, final RGB {:?}",
            p % WIDTH, p / WIDTH, &albedo[4*p..4*p+4], lit.each_ref().map(|shot| shot.depth[p]),
            lit.each_ref().map(|shot| hdr_rgb(&shot.hdr, p)), final_rgb.each_ref().map(|(rgb, _)| &rgb[4*p..4*p+3])
        );
    }
}

fn rgb_quantiles(pixels: &[usize], delta: impl Fn(usize) -> [f32; 3]) -> [[f32; 3]; 3] {
    let mut deltas: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(pixels.len()));
    for &p in pixels {
        let rgb = delta(p);
        assert!(rgb.iter().all(|v| v.is_finite()), "nonfinite HDR or RGB delta {rgb:?} at ({}, {})", p % WIDTH, p / WIDTH);
        for c in 0..3 {
            deltas[c].push(rgb[c]);
        }
    }
    deltas.map(|mut values| {
        values.sort_by(f32::total_cmp);
        [values[values.len() / 10], values[values.len() / 2], values[9 * values.len() / 10]]
    })
}

fn hdr_rgb(hdr: &[u16], pixel: usize) -> [f32; 3] {
    std::array::from_fn(|c| half_to_f32(hdr[4*pixel+c]))
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

struct ProjectedTriangle {
    storage_xy: [[f32; 2]; 3],
    depth: [f32; 3],
    inv_w: [f32; 3],
    colour: [[u8; 4]; 3],
}

impl ProjectedTriangle {
    fn barycentric(&self, [x, y]: [f32; 2]) -> [f32; 3] {
        let [[ax, ay], [bx, by], [cx, cy]] = self.storage_xy;
        let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        let b = ((x - ax) * (cy - ay) - (y - ay) * (cx - ax)) / area;
        let c = ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / area;
        [1.0 - b - c, b, c]
    }

    fn perspective_weights(&self, screen: [f32; 3]) -> [f32; 3] {
        let over_w: [f32; 3] = std::array::from_fn(|i| screen[i] * self.inv_w[i]);
        let sum = over_w.iter().sum::<f32>();
        over_w.map(|w| w / sum)
    }

    fn card_uv(&self, weights: [f32; 3], tile_scale: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|c| {
            tile_scale[c] * (0..3).map(|i| {
                let bytes = self.colour[i];
                let tile = if c == 0 { bytes[2] % 16 } else { bytes[2] / 16 };
                weights[i] * (f32::from(tile) + f32::from(bytes[c]) / 255.0)
            }).sum::<f32>()
        })
    }

    /// Implicit derivatives come from the fragment's 2×2 quad. Require
    /// magnification along both axes for every lane; mip 0 is unambiguous
    /// even at a lane/helper boundary and for any rounding of nearest mip.
    fn mip0_footprint(&self, [x, y]: [usize; 2], tile_scale: [f32; 2], size: [u32; 2]) -> f32 {
        let [x, y] = [(x & !1) as f32 + 0.5, (y & !1) as f32 + 0.5];
        let [a, b, c, d] = [[x, y], [x + 1.0, y], [x, y + 1.0], [x + 1.0, y + 1.0]].map(|pixel| {
            self.card_uv(self.perspective_weights(self.barycentric(pixel)), tile_scale)
        });
        let length = |p: [f32; 2], q: [f32; 2]| ((p[0] - q[0]) * size[0] as f32).hypot((p[1] - q[1]) * size[1] as f32);
        length(a, b).max(length(c, d)).max(length(a, c)).max(length(b, d))
    }
}

fn report_bake(mesh: &InstanceImposter, view: &View, bake: &Sample, pixels: &[usize], stops: f32, atlas: Option<&(DecodedBitmapLevel, [f32; 2], bool)>) {
    let triangles: Vec<_> = mesh.triangles.iter().filter_map(|ids| {
        let vertices = ids.map(|id| &mesh.vertices[id as usize]);
        let clip = vertices.map(|v| view.clip(v.position));
        if clip.iter().any(|p| p[3] <= 0.0) {
            return None;
        }
        let inv_w = clip.map(|p| p[3].recip());
        // Entry 117 flips clip Y in patch_stage. Then wgpu's viewport
        // maps the top clip edge to row zero. The two flips cancel: a
        // pre-patch clip Y of -w is the bottom, stored at row zero.
        let storage_xy = clip.map(|[x, y, _, w]| [(x / w + 1.0) * SIZE[0] as f32 * 0.5, (y / w + 1.0) * SIZE[1] as f32 * 0.5]);
        // Entry 117 culls back faces. In viewport coordinates +Y is down,
        // so a clockwise face has positive signed area. A reversed copy of
        // a card triangle cannot compete for depth on this side.
        let [[ax, ay], [bx, by], [cx, cy]] = storage_xy;
        if (bx - ax) * (cy - ay) <= (by - ay) * (cx - ax) {
            return None;
        }
        Some(ProjectedTriangle {
            storage_xy,
            inv_w,
            depth: std::array::from_fn(|i| clip[i][2] * inv_w[i]),
            colour: vertices.map(|v| v.color.to_le_bytes()),
        })
    }).collect();
    let wetness_y = 1.3 * 2.0_f32.powf(stops - 3.0);
    let mut compared = 0;
    let (mut unique, mut magnified) = (0, 0);
    let mut largest_card_footprint = 0.0f32;
    for &p in pixels.iter().skip(pixels.len() / 64).step_by((pixels.len() / 32).max(1)).take(32) {
        let [x, y] = [p % WIDTH, p / WIDTH];
        let mut hits = triangles.iter().filter_map(|triangle| {
            let screen = triangle.barycentric([x as f32 + 0.5, y as f32 + 0.5]);
            // No shared triangle edges, clipped fragments or coplanar
            // alternatives: the CPU must identify a single depth owner.
            if !screen.iter().all(|&w| w > 0.0) {
                return None;
            }
            let depth = (0..3).map(|i| screen[i] * triangle.depth[i]).sum::<f32>();
            ((depth - bake.depth[p]).abs() <= 0.0005 * bake.depth[p]).then_some((triangle, screen))
        });
        let Some((triangle, screen)) = hits.next() else { continue };
        if hits.next().is_some() {
            continue;
        }
        unique += 1;
        let words = triangle.colour;
        let weights = triangle.perspective_weights(screen);
        let got = hdr_rgb(&bake.hdr, p);
        if let Some((atlas, tile_scale, srgb)) = atlas {
            let footprint = triangle.mip0_footprint([x, y], *tile_scale, [atlas.width, atlas.height]);
            if !footprint.is_finite() || footprint > 1.0 {
                if unique == 1 {
                    eprintln!("card at {x},{y}: atlas {}×{}, footprint {footprint}", atlas.width, atlas.height);
                }
                continue;
            }
            magnified += 1;
            let uv = triangle.card_uv(weights, *tile_scale);
            let scale = (0..3).map(|i| weights[i] * 128.0 * (f32::from(words[i][3]) / 255.0).powi(2)).sum::<f32>();
            let texel = sample_atlas(atlas, uv, *srgb);
            // Card alpha is clipped at 0.95. Use only interiors where one
            // encoded alpha step could not switch coverage.
            if texel[3] < 0.95 + 1.0 / 255.0 {
                continue;
            }
            let expected = [texel[0], texel[1], texel[2]].map(|value| value * scale * wetness_y);
            // Native BC and the CPU's RGBA8 decode can round a code
            // differently. Bound that by one encoded step through the
            // colour view and allow one half-float storage step.
            let decode_step = if *srgb { 1.0 - srgb_linear(254.0 / 255.0) } else { 1.0 / 255.0 };
            for c in 0..3 {
                let tolerance = decode_step * scale * wetness_y + expected[c].abs() / 1024.0 + f32::EPSILON;
                assert!((got[c] - expected[c]).abs() <= tolerance, "card mip 0 at storage ({x}, {y}), UV {uv:?}, footprint {footprint}: CPU {expected:?}, GPU {got:?}");
            }
            largest_card_footprint = largest_card_footprint.max(footprint);
            if compared < 6 {
                eprintln!("card ({x}, {y}) mip 0, footprint {footprint}, UV {uv:?}, CPU {expected:?}, GPU {got:?}");
            }
        } else {
            // Tool 0x140BDDE90 copies the packed dword unchanged. Entry
            // 117 decodes each exponent before interpolating the RGB.
            let expected: [f32; 3] = std::array::from_fn(|c| {
                wetness_y * (0..3).map(|i| weights[i] * f32::from(words[i][c])/255.0 * 2.0_f32.powf(f32::from(words[i][3])/4.0 - 31.75)).sum::<f32>()
            });
            // Budget for half-float storage plus raster interpolation.
            for c in 0..3 {
                assert!((got[c] - expected[c]).abs() <= 0.01 * expected[c].abs() + 0.00002,
                    "entry 117 at ({x}, {y}): expected {expected:?}, got {got:?}, packed {words:?}, weights {weights:?}");
            }
            if compared < 6 {
                eprintln!("bake ({x}, {y}) RGB after wetness: CPU {expected:?}, GPU {got:?}, packed {words:?}");
            }
        }
        compared += 1;
    }
    assert!(compared >= 8, "only {compared} depth-owned bake checks ({} front-facing triangles, {unique} unambiguous, {magnified} magnified)", triangles.len());
    eprintln!("{compared} stand-in samples matched the authored bake; largest tested card footprint {largest_card_footprint} texels/pixel");
}

fn srgb_linear(value: f32) -> f32 {
    if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
}

fn sample_atlas(atlas: &DecodedBitmapLevel, uv: [f32; 2], srgb: bool) -> [f32; 4] {
    sample_rgba8(&atlas.rgba, [atlas.width, atlas.height], uv, srgb)
}

fn sample_rgba8(rgba: &[u8], [width, height]: [u32; 2], uv: [f32; 2], srgb: bool) -> [f32; 4] {
    let x = uv[0] * width as f32 - 0.5;
    let y = uv[1] * height as f32 - 0.5;
    let u = x - x.floor();
    let v = y - y.floor();
    let texel = |dx: i32, dy: i32, channel: usize| {
        let x = (x.floor() as i32 + dx).clamp(0, width as i32 - 1) as usize;
        let y = (y.floor() as i32 + dy).clamp(0, height as i32 - 1) as usize;
        let value = f32::from(rgba[(y * width as usize + x) * 4 + channel]) / 255.0;
        if srgb && channel < 3 {
            srgb_linear(value)
        } else {
            value
        }
    };
    std::array::from_fn(|c| {
        (1.0 - v) * ((1.0 - u) * texel(0, 0, c) + u * texel(1, 0, c))
            + v * ((1.0 - u) * texel(0, 1, c) + u * texel(1, 1, c))
    })
}
