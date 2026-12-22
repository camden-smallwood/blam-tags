//! Ascension camera A: isolate the analytic map's second lane and the
//! authored shadow minimum in the terrain's actual static-lighting draw,
//! and trace the sky through the level's postprocessing.

mod ascension_atmosphere;
mod ascension_equipment;
mod ascension_lobes;
mod ascension_patchy;
mod exposure;
mod matched_sky;
mod packed;
mod rock;
mod shoreline;
mod sky;

use std::cell::Cell;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::animations::blend_screens_reach::barycentric3;
use blam_sim::geometry::geometry_sampling::StoredTexels;
use blam_sim::render::render_cameras::{default_horizontal_fov_degrees, game_vertical_fov};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::tag_files::tag_fields::elements;
use blam_sim::tag_files::test_kits::kit_tags;
use blam_tags::bitmap::BitmapFormat;
use blam_tags::game::GameId;
use blam_tags::math::color_math::srgb_to_linear;
use blam_tags::math::floating_point_tools::half_to_f32;
use blam_tags::math::matrix_math::transform_point;

use crate::cache::{Budget, ResourceCaches};
use crate::main::main_game::{LevelRequest, LoadedLevel, load_level};
use crate::rasterizer::{Gpu, GpuTexture, SceneTargets, read_back_rgba8, read_back_rgba16f};
use crate::rasterizer::rasterizer_readback::read_back;
use crate::render::render::{LevelMoment, advance_level, draw_until_ready, plan_frame, scene_at};
use crate::render::render_debug_structure::DebugColour;
use crate::render::render_layer_filter::{Layer, LevelLayers, layered_frame, visible_level_layered};
use crate::render::render_mesh::{MeshId, PartKind};
use crate::render::render_picking::{PickHit, pick_in, ray_triangle};
use crate::render::render_scene::Scene;
use crate::render::render_stages::{ClearValues, FrameDesc, StageDesc, StageKind, TargetDesc, TargetFormats, TargetRef, TargetSet};
use crate::render::render_structure::{InstanceOrigin, mesh_vertex_position};
use crate::render::render_visibility::camera_ray;
use crate::render_methods::render_method_submit::{DrawContext, MaterialTexture};

use super::{ALBEDO_TARGET, BILINEAR_CLAMP, BitmapSource, H4Bitmap, NORMAL_TARGET, SHADOW_MASK_TARGET, STATIC_LIGHTING};

const SIZE: [u32; 2] = [1280, 720];
const TERRAIN: [u32; 2] = [480, 349];
const COVERED_TERRAIN: [u32; 2] = [480, 342];
const SKY: [u32; 2] = [128, 36];
const ORIGIN: InstanceOrigin = InstanceOrigin::Instance { bsp: 0, index: 179 };
const FOREGROUND: InstanceOrigin = InstanceOrigin::Instance { bsp: 0, index: 786 };
const SCENARIO: &str = r"levels\sway\ca_ascension\ca_ascension";
const ANALYTIC: &str = r"levels\sway\ca_ascension\ca_ascension_ca_ascension_bsp01_dualvmf_hybrid_pixel_analytic_dxt5a";
const ANALYTIC_BINDING: &str = "ps_bsp_lightprobe_analytic";
const STATIC: &str = "static lighting";
const SCALE: &str = "ps_bsp_lightmap_scale_constants";
const LEGACY_MINIMUM: f32 = 0.3;

/// Use a reference absent from disk so neither a fresh scenario read nor a
/// fresh throttle read can accidentally pass the disabled control.
#[test]
fn h2amp_atmosphere_uses_the_open_scenario_and_throttle_together() {
    use blam_sim::objects::object_placement::CreationOptions;
    use blam_sim::tag_files::BackendTags;
    use blam_tags::{TagFieldData, TagReferenceData};
    use crate::main::main_game::load_level_through;
    let game = GameId::Halo2Amp;
    let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { return };
    let definitions = blam_tags::test_kits::definitions_root();
    let provider = || BackendTags::kit_folder(game, &tags, &definitions);
    let edited = r"levels\sway\preview_only\open_throttles";
    for (scenario, flag) in [(SCENARIO, "disable patchy fog"), (r"levels\sway\ca_zanzibar\ca_zanzibar", "disable light shafts")] {
        let mut document = provider().read_tag("scenario", scenario).unwrap();
        let path = document.root().read_tag_ref_path("performance throttles").unwrap();
        let mut throttles = provider().read_tag("performance_throttles", &path).unwrap();
        document.root_mut().field_mut("performance throttles").unwrap().set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((u32::from_be_bytes(*b"perf"), edited.into())),
        })).unwrap();
        for disabled in [true, false] {
            throttles.root_mut().field_path_mut("Performance Throttles[0]/flags").unwrap().flag_mut(flag).unwrap().set(disabled).unwrap();
            let loaded = load_level_through(LevelRequest {
                host: crate::host::test_host(), tags_root: tags.clone(), kit_root: None, game,
                definitions_root: definitions.clone(), scenario: scenario.into(), document: Some(document.clone()),
                selection: Some(BspSelection::ZoneSet(0)),
            }, &CreationOptions::default(), &Default::default(),
            provider().with_document("performance_throttles", edited, throttles.clone()), true).unwrap();
            let model = &loaded.level.scenario;
            assert_eq!(model.performance_throttles.as_ref().unwrap().path, edited);
            assert!(model.atmosphere_globals.is_some());
            let mut changed = model.clone();
            changed.performance_throttles = None;
            let difference = blam_sim::scenario::scenario_edit_sync::level_data_change;
            assert_eq!(difference(model, &changed), Some("performance throttles"));
            changed.performance_throttles.clone_from(&model.performance_throttles);
            changed.atmosphere_globals = None;
            assert_eq!(difference(model, &changed), Some("atmosphere globals"));
            let part = loaded.scene.halo4.as_ref().unwrap();
            let present = if scenario == SCENARIO { part.patchy_fog.is_some() } else { part.light_shafts.is_some() };
            assert_eq!(present, !disabled, "{scenario} {flag}");
        }
    }
}

/// H2AMP Sapien 0x140C71050 → 0x140BFE430 and 0x140C39140 → 0x140C4EB60.
/// Read the submitted bytes, including the lanes this terrain permutation
/// leaves unused. Those lanes are shared by other materials.
#[test]
fn ascension_static_draw_submits_both_mcc_exposure_and_compression_vectors() {
    use crate::render_methods::render_method_submit::VertexKind;
    use crate::rasterizer::rasterizer_shader_definitions::StageSource;
    let game = GameId::Halo2Amp;
    let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { return };
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(), scenario: SCENARIO.into(), document: None,
        selection: Some(BspSelection::ZoneSet(0)),
    }).expect("Ascension");
    let mut camera = loaded.start_camera();
    camera.position = blam_sim::structures::cluster_partitions::engine_point([-23.54, 9.83, 7.25]);
    (camera.yaw, camera.pitch) = (-0.4, -0.3);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), SIZE[0] as f32 / SIZE[1] as f32);
    let view = camera.view(SIZE);
    advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let id = loaded.scene.origins.iter().position(|o| *o == ORIGIN).unwrap() as u32;
    let mesh = scene.instances[id as usize].mesh;
    let material = scene.meshes[mesh.0 as usize].desc.parts[0].material;
    let passes = &scene.materials[material.0 as usize].passes;
    let pass = passes.pass(STATIC_LIGHTING, VertexKind::Rigid).expect("terrain static pass");
    let draw = DrawContext { stage: STATIC, view: &view, scene: &scene, instance: id, instances: &[id], mesh, part: 0, pass: &pass };
    let bytes = passes.draw_uniforms(STATIC_LIGHTING, &draw);
    let vector = |name: &str| {
        let block = pass.interface.as_ref().unwrap().block.as_ref().unwrap();
        let i = block.members.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("{name}")).offset as usize;
        std::array::from_fn::<_, 4, _>(|j| f32::from_le_bytes(bytes[i + 4*j..i + 4*j + 4].try_into().unwrap()))
    };
    let exposure = vector("ps_view_exposure");
    let illum = vector("ps_view_self_illum_exposure");
    let compression = vector("ps_bsp_lightmap_compress_constant_1");
    let geometry = vector("ps_bsp_lightmap_compress_constant_2");
    eprintln!("Ascension A: exposure {exposure:?}, self illumination {illum:?}, lightmap {compression:?} {geometry:?}");
    let lightmap = loaded.level.bsps[0].lightmap.as_ref().unwrap();
    let (d, i) = (lightmap.compression_scalars[0], lightmap.compression_scalars[1]);
    assert_eq!(compression, [d * 512.0 / 511.0, i * 512.0 / 511.0, -d / 511.0, -i / 511.0]);
    assert_eq!(geometry, [0.65, 1.0, 1792.0, 0.5 / 1792.0]);
    assert_eq!(exposure, [exposure[2] / 8.0, 8.0, exposure[2], 1.0]);
    let full = exposure[2] * illum[0];
    assert!(full > 0.0);
    assert_eq!(illum, [illum[0], full / 8.0, full, 1.0]);
    let StageSource::Glsl { source, .. } = passes.stage(pass.fragment.unwrap()).unwrap().source else { panic!("terrain fragment") };
    assert!(source.contains("static_per_pixel_floating_shadow_default_ps"));
    assert!(source.contains("ps_view_self_illum_exposure.yyyw"));
    assert!(!source.contains("ps_view_self_illum_exposure.z"));
    assert!(!source.contains("ps_bsp_lightmap_compress_constant_2.x"));
}

thread_local! {
    static SHADOW_MINIMUM: Cell<Option<(u8, f32)>> = const { Cell::new(None) };
}

pub(super) fn shadow_minimum_override(bsp: u8) -> Option<f32> {
    SHADOW_MINIMUM.with(Cell::get).filter(|&(index, _)| index == bsp).map(|(_, minimum)| minimum)
}

fn with_minimum<T>(minimum: Option<f32>, draw: impl FnOnce() -> T) -> T {
    struct Restore(Option<(u8, f32)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SHADOW_MINIMUM.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(SHADOW_MINIMUM.with(|cell| cell.replace(minimum.map(|m| (0, m)))));
    draw()
}

/// Resolve the authored value independently of the assembled render state.
fn authored_minimum(loaded: &LoadedLevel) -> f32 {
    let tags = loaded.source.tags();
    let scenario = tags.read_tag("scenario", SCENARIO).expect("Ascension scenario");
    let path = elements(scenario.root(), "structure bsps")[0].read_tag_ref_path("authored light probe").expect("BSP 0 probe reference");
    let probe = tags.read_tag("authored_light_probe", &path).expect("BSP 0 authored light probe");
    let root = probe.root();
    assert_eq!(root.read_real("IO Direct Lighting Minimum Percentage"), None, "the old lookup has no value");
    let minimum = root.read_real("IO Direct Lighting Minimum Percentage (When in Shadow)").expect("authored shadow minimum");
    assert_eq!((minimum * 100.0).round(), 53.0, "Ascension's authored percentage");
    eprintln!("Ascension BSP 0 authored probe {path}: minimum {minimum}");
    minimum
}

/// Perspective-correct lightmap UV at the hit (world-space barycentrics
/// in the actual submitted triangle, whose lightmap stream is TEXCOORD1).
fn lightmap_uv(scene: &Scene, hit: PickHit, ray: ([f32; 3], [f32; 3])) -> [f32; 2] {
    let mesh = &scene.meshes[scene.instances[hit.instance as usize].mesh.0 as usize].desc;
    let part = &mesh.parts[hit.part as usize];
    let placed = scene.placed(hit.instance).expect("the terrain is placed");
    let start = part.index_start as usize;
    let end = start + part.index_count as usize;
    let (triangle, corners) = mesh.indices[start..end].as_chunks::<3>().0.iter().filter_map(|tri| {
        let corners = tri.map(|v| transform_point(&placed, mesh_vertex_position(mesh, v as usize)));
        ray_triangle(ray.0, ray.1, corners).map(|distance| (distance, *tri, corners))
    }).min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, tri, corners)| (tri, corners)).expect("the terrain triangle");
    let (a, b, c) = barycentric3(hit.point, corners[0], corners[1], corners[2]);
    let location = blam_shade::hlsl::wgpu_layout::attribute_location("TEXCOORD1").unwrap();
    let uv_offset = mesh.layout.attributes.iter().find(|attr| attr.location == location).expect("lightmap UV stream").offset as usize;
    let component = |vertex: u32, lane: usize| {
        let at = vertex as usize * mesh.layout.stride as usize + uv_offset + lane * 4;
        f32::from_le_bytes(mesh.vertices[at..at + 4].try_into().unwrap())
    };
    std::array::from_fn(|lane| a * component(triangle[0], lane) + b * component(triangle[1], lane) + c * component(triangle[2], lane))
}

/// Approximate the kit's bilinear sample independently of the stand-in or
/// GPU format chosen. The stored mono/alpha decoder exposes AO in alpha.
fn analytic_at(texture: &StoredTexels, uv: [f32; 2]) -> [f32; 2] {
    let at = [uv[0] * texture.width as f32 - 0.5, uv[1] * texture.height as f32 - 0.5];
    let fraction = at.map(|v| v - v.floor());
    let mut rg = [0.0; 2];
    for (dy, wy) in [1.0 - fraction[1], fraction[1]].into_iter().enumerate() {
        for (dx, wx) in [1.0 - fraction[0], fraction[0]].into_iter().enumerate() {
            let x = (at[0].floor() as i32 + dx as i32).clamp(0, texture.width as i32 - 1);
            let y = (at[1].floor() as i32 + dy as i32).clamp(0, texture.height as i32 - 1);
            let [sun, _, _, ao] = texture.texel(0, x as u32, y as u32).expect("analytic texel");
            rg[0] += wx * wy * sun;
            rg[1] += wx * wy * ao;
        }
    }
    rg
}

fn pixel([x, y]: [u32; 2]) -> usize {
    // Every target, including the composite, stores the bottom row first.
    // The host flips rows when presenting or saving the final image.
    let row = SIZE[1] - 1 - y;
    (row * SIZE[0] + x) as usize
}

#[derive(Debug, PartialEq)]
struct Samples {
    static_hdr: [[f32; 3]; 2],
    final_rgb: [[u8; 3]; 2],
    albedo: [f32; 3],
    packed_normal: [f32; 4],
    shadow_mask: [f32; 4],
}

struct Capture {
    sampled: Samples,
    hdr: Vec<u16>,
    ldr: Vec<u8>,
    mask: Vec<u8>,
}

fn hdr_rgb(hdr: &[u16], at: [u32; 2]) -> [f32; 3] {
    let offset = 4 * pixel(at);
    std::array::from_fn(|c| half_to_f32(hdr[offset + c]))
}

fn final_rgb(ldr: &[u8], at: [u32; 2]) -> [u8; 3] {
    let offset = 4 * pixel(at);
    std::array::from_fn(|c| ldr[offset + c])
}

fn packed_rgb10a2(bytes: &[u8], at: [u32; 2]) -> [f32; 4] {
    let p = u32::from_le_bytes(bytes.as_chunks::<4>().0[pixel(at)]);
    [(p & 1023) as f32 / 1023.0, ((p >> 10) & 1023) as f32 / 1023.0, ((p >> 20) & 1023) as f32 / 1023.0, (p >> 30) as f32 / 3.0]
}

fn capture(gpu: &Gpu, caches: &mut ResourceCaches, frame: &FrameDesc, targets: &SceneTargets, static_copy: TargetRef) -> Capture {
    let specs = frame.targets_for_output(gpu, targets);
    let mut target = |reference: TargetRef| -> Arc<GpuTexture> {
        let TargetRef::Frame(index) = reference else { unreachable!() };
        let (format, extent, ordinal) = specs[index as usize];
        assert_eq!(extent, SIZE);
        caches.meshes.frame.target_nth(gpu, format, extent, ordinal)
    };
    let terrain = pixel(TERRAIN);
    let read = |texture: Arc<GpuTexture>| {
        read_back(gpu, &texture.texture, wgpu::TextureAspect::All, 0, 0).expect("deferred target readback")
    };
    let albedo = read_back_rgba8(gpu, &target(ALBEDO_TARGET));
    let hdr = read_back_rgba16f(gpu, &target(static_copy));
    let ldr = read_back_rgba8(gpu, &targets.ldr);
    let mask = read(target(SHADOW_MASK_TARGET));
    let sampled = Samples {
        static_hdr: [TERRAIN, SKY].map(|p| hdr_rgb(&hdr, p)),
        final_rgb: [TERRAIN, SKY].map(|p| final_rgb(&ldr, p)),
        albedo: std::array::from_fn(|c| srgb_to_linear(f32::from(albedo[4 * terrain + c]) / 255.0)),
        packed_normal: packed_rgb10a2(&read(target(NORMAL_TARGET)), TERRAIN),
        shadow_mask: packed_rgb10a2(&mask, TERRAIN),
    };
    Capture { sampled, hdr, ldr, mask }
}

fn pixels() -> impl Iterator<Item = [u32; 2]> {
    (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| [x, y]))
}

#[derive(Default)]
struct Difference {
    changed: usize,
    mean: [f64; 3],
    mean_abs: [f64; 3],
    max_abs: [f32; 3],
}

fn difference(rgb: impl Fn([u32; 2]) -> [f32; 3]) -> Difference {
    let mut result = Difference::default();
    for p in pixels() {
        let delta = rgb(p);
        assert!(delta.iter().all(|d| d.is_finite()), "non-finite RGB delta at {p:?}: {delta:?}");
        result.changed += usize::from(delta != [0.0; 3]);
        for (c, d) in delta.into_iter().enumerate() {
            result.mean[c] += f64::from(d);
            result.mean_abs[c] += f64::from(d.abs());
            result.max_abs[c] = result.max_abs[c].max(d.abs());
        }
    }
    let count = f64::from(SIZE[0] * SIZE[1]);
    result.mean = result.mean.map(|s| s / count);
    result.mean_abs = result.mean_abs.map(|s| s / count);
    result
}

fn report_difference(name: &str, a: &Capture, b: &Capture) -> (usize, usize) {
    let hdr = difference(|p| {
        let (a, b) = (hdr_rgb(&a.hdr, p), hdr_rgb(&b.hdr, p));
        std::array::from_fn(|c| b[c] - a[c])
    });
    let ldr = difference(|p| {
        let (a, b) = (final_rgb(&a.ldr, p), final_rgb(&b.ldr, p));
        std::array::from_fn(|c| f32::from(b[c]) - f32::from(a[c]))
    });
    let count = SIZE[0] * SIZE[1];
    eprintln!("  {name}:");
    for (target, d) in [("static HDR", &hdr), ("final RGB (byte steps)", &ldr)] {
        eprintln!("    {target}: {}/{count} changed; mean {:?}, mean abs {:?}, max abs {:?}", d.changed, d.mean, d.mean_abs, d.max_abs);
    }
    (hdr.changed, ldr.changed)
}

/// Largest positive minimum-only response on a pixel with an unsaturated
/// character-shadow term. Equal gains choose the first top-down pixel.
fn shadow_witness(
    old: &Capture,
    new: &Capture,
    repeat: &Capture,
    opaque_hit: impl Fn([u32; 2]) -> Option<PickHit>,
) -> Option<([u32; 2], f32, PickHit)> {
    let mut witness = None;
    let mut best = 0.0;
    for p in pixels() {
        let g = packed_rgb10a2(&new.mask, p)[1];
        if g + LEGACY_MINIMUM >= 1.0 || packed_rgb10a2(&old.mask, p)[1] != g {
            continue;
        }
        let before = hdr_rgb(&old.hdr, p);
        let after = hdr_rgb(&new.hdr, p);
        if after != hdr_rgb(&repeat.hdr, p) || !after.iter().zip(before).all(|(&a, b)| a >= b) {
            continue;
        }
        let gain = after.into_iter().zip(before).map(|(a, b)| a - b).fold(0.0, f32::max);
        if gain > best && let Some(hit) = opaque_hit(p) {
            best = gain;
            witness = Some((p, g, hit));
        }
    }
    witness
}

fn omit_part(scene: &Scene, hit: PickHit) -> Scene {
    let mut omitted = scene_at(scene, 0.0);
    let instance = &mut omitted.instances[hit.instance as usize];
    let mut mesh = omitted.meshes[instance.mesh.0 as usize].clone();
    mesh.desc.parts[usize::from(hit.part)].index_count = 0;
    instance.mesh = MeshId(omitted.meshes.len() as u32);
    omitted.meshes.push(mesh);
    omitted
}

#[test]
fn ascension_terrain_separates_analytic_channels_from_shadow_minimum() {
    let game = GameId::Halo2Amp;
    let tags = kit_tags(game);
    let file = tags.join("levels/sway/ca_ascension/ca_ascension.scenario");
    if !file.exists() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &file);
        return;
    }
    let Some(gpu) = crate::harness::device::gpu_for("ascension_terrain_separates_analytic_channels_from_shadow_minimum") else { return };
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(),
        tags_root: tags,
        kit_root: None,
        game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: SCENARIO.to_owned(),
        document: None,
        selection: Some(BspSelection::ZoneSet(0)),
    }).expect("load Ascension in zone set 0");
    let halo4 = loaded.scene.halo4.as_ref().expect("the H2AMP frame");
    let authored = authored_minimum(&loaded);
    let scale = halo4.lighting.bsps[&0].lighting.scale_constants;
    assert_eq!(scale[1], authored);

    let mut camera = loaded.start_camera();
    camera.position = blam_sim::structures::cluster_partitions::engine_point([-23.54, 9.83, 7.25]);
    (camera.yaw, camera.pitch) = (-0.40, -0.30);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), SIZE[0] as f32 / SIZE[1] as f32);
    let layers = LevelLayers::ALL_ON.without(Layer::Fog).without(Layer::Transparents);
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
    assert_eq!(halo4.lighting.exposure.stops(), 1.5, "Ascension's clamped fixed exposure");
    eprintln!("Ascension A: {SIZE:?}, zone set 0, time 0, game FOV {}, exposure {} stops", camera.fov_y, halo4.lighting.exposure.stops());
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let view = camera.view(SIZE);
    let capture_frame = |layers| {
        let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let stage = frame.stages.iter().position(|s| s.entry == STATIC_LIGHTING).expect("static lighting stage");
        let target = TargetRef::Frame(frame.targets.len() as u32);
        frame.targets.push(TargetDesc { name: "Ascension static HDR", ..TargetDesc::default() });
        frame.stages.insert(stage + 1, StageDesc {
            name: "capture Ascension static HDR",
            kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: target.index() },
            ..StageDesc::default()
        });
        (frame, stage, target)
    };
    let (frame, static_stage, static_copy) = capture_frame(layers);
    let ray_at = |[x, y]: [u32; 2]| {
        let ndc = [(x as f32 + 0.5) * 2.0 / SIZE[0] as f32 - 1.0, 1.0 - (y as f32 + 0.5) * 2.0 / SIZE[1] as f32];
        camera_ray(&camera, SIZE, ndc)
    };
    let ray = ray_at(TERRAIN);
    let visible_indices = visible.instance_indices();
    let hit = pick_in(&loaded.scene, &scene, &visible_indices, ray.0, ray.1).expect("camera A hits terrain");
    assert_eq!((hit.origin, hit.part), (ORIGIN, 0), "{hit:?}");
    let plan = plan_frame(&frame, &scene, &visible.visible, &view, &TargetFormats::scene(&frame));
    let batch = plan.stages[static_stage].batches.iter().find(|b| b.instance == hit.instance && b.part == u32::from(hit.part)).expect("BSP 0:179:0 draws in static lighting");
    assert_eq!(batch.material, hit.material);
    let mesh = &scene.meshes[batch.mesh.0 as usize].desc;
    let part = &mesh.parts[batch.part as usize];
    assert_eq!(part.kind, PartKind::Opaque);
    let bsp = loaded.level.bsps.iter().find(|b| b.index == hit.mesh.bsp).unwrap();
    let original_part = bsp.geometry.meshes[usize::from(hit.mesh.mesh)].parts.iter()
        .find(|part_in_tag| (part_in_tag.index_start, part_in_tag.index_count) == (part.index_start, part.index_count))
        .expect("terrain source part");
    let material_path = &bsp.structure.materials[usize::from(original_part.material_index)].path;
    let uv = lightmap_uv(&scene, hit, ray);
    let analytic = loaded.source.tags().read_tag("bitmap", ANALYTIC).expect("Ascension analytic map");
    let stored = StoredTexels::from_tag(&analytic, 0).expect("the analytic mip");
    assert_eq!((stored.format, stored.width, stored.height), (BitmapFormat::DxnMonoAlpha, 1792, 1792));
    let [sun, ao] = analytic_at(&stored, uv);
    eprintln!("Ascension A {TERRAIN:?}: {hit:?}; material {material_path}, lightmap UV {uv:?}, CPU analytic/AO {:?}", [sun, ao]);

    let passes = &scene.materials[batch.material.0 as usize].passes;
    let draw = DrawContext { stage: STATIC, view: &view, scene: &scene, instance: batch.instance, instances: &[batch.instance], mesh: batch.mesh, part: batch.part, pass: &batch.pass };
    let interface = batch.pass.interface.as_ref().expect("reflected static-lighting pass");
    let mut bindings: Vec<_> = interface.textures.iter().collect();
    bindings.sort_by_key(|b| b.binding);
    let at = bindings.iter().position(|b| b.name.strip_suffix("_texture").unwrap_or(&b.name) == ANALYTIC_BINDING).expect("the terrain samples the analytic map");
    assert_eq!((bindings[at].kind, bindings[at].sampler_slot), (TextureKind::D2, 5));
    let bound = passes.draw_textures(STATIC_LIGHTING, &draw);
    let live_map = &bound[at];
    let source = || BitmapSource { source: loaded.source.tag_source(), path: ANALYTIC.to_owned(), image: 0, kind: TextureKind::D2 };
    assert_eq!(live_map.key, H4Bitmap(source()).texture(BILINEAR_CLAMP).key);
    assert_eq!(live_map.sampler, BILINEAR_CLAMP);
    eprintln!("  analytic binding: {live_map:?}");
    let legacy_map = MaterialTexture {
        source: Arc::new(source()),
        ..live_map.clone()
    };
    let member = interface.block.as_ref().unwrap().members.iter().find(|m| m.name == SCALE).expect("the terrain reads BSP scale constants");

    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let targets = SceneTargets::new(gpu, SIZE);
    let render = |frame: &FrameDesc, scene: &Scene, caches: &mut ResourceCaches| {
        let stats = draw_until_ready(gpu, frame, scene, &visible.visible, caches, &view, &targets);
        assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
        capture(gpu, caches, frame, &targets, static_copy)
    };
    let mut case = |name, correct_channels: bool, correct_minimum: bool| {
        // Fresh texture cache so the actual shader key cannot see the
        // previous case's upload. Everything besides this bitmap uses its
        // normal source, including the signed direction map.
        caches.textures = Default::default();
        let (image, filterable) = caches.textures.get_or_upload_as(gpu, if correct_channels { live_map } else { &legacy_map }, TextureKind::D2).expect("analytic texture uploaded");
        assert!(filterable && image.size == [1792, 1792, 1] && image.mips == 1);
        let expected = match (correct_channels, gpu.has(wgpu::Features::TEXTURE_COMPRESSION_BC)) {
            (true, true) => wgpu::TextureFormat::Bc5RgUnorm,
            (true, false) => wgpu::TextureFormat::Rg8Unorm,
            (false, _) => wgpu::TextureFormat::Rgba8Unorm,
        };
        assert_eq!(image.format, expected);
        with_minimum((!correct_minimum).then_some(LEGACY_MINIMUM), || {
            let bytes = passes.draw_uniforms(STATIC_LIGHTING, &draw);
            let at = member.offset as usize;
            let submitted: [f32; 4] = std::array::from_fn(|c| f32::from_le_bytes(bytes[at + c * 4..at + c * 4 + 4].try_into().unwrap()));
            let minimum = if correct_minimum { authored } else { LEGACY_MINIMUM };
            assert_eq!(submitted, [scale[0], minimum, scale[2], scale[3]]);
            let pixels = render(&frame, &scene, &mut caches);
            let rg = [sun, if correct_channels { ao } else { sun }];
            let character_shadow = (pixels.sampled.shadow_mask[1] + minimum).clamp(0.0, 1.0);
            eprintln!("  {name}: {:?} analytic/AO {rg:?}, submitted {submitted:?}, saturate(mask.g + minimum) {character_shadow}; {:?}", image.format, pixels.sampled);
            pixels
        })
    };
    let legacy = case("legacy", false, false);
    let channels = case("channels only", true, false);
    let minimum = case("minimum only", false, true);
    let both = case("both", true, true);
    let repeat = render(&frame, &scene, &mut caches);
    eprintln!("  unchanged repeat: {:?}", repeat.sampled);
    assert_eq!(both.sampled, repeat.sampled, "unchanged repeat at the sampled pixels");
    assert_eq!(hdr_rgb(&both.hdr, COVERED_TERRAIN), hdr_rgb(&repeat.hdr, COVERED_TERRAIN), "repeat at the second terrain sample");
    let noise = report_difference("unchanged repeat", &both, &repeat);
    let channel_signal = report_difference("channels, minimum 0.30", &legacy, &channels);
    let channel_signal_authored = report_difference("channels, authored minimum", &minimum, &both);
    report_difference("minimum, legacy channels", &legacy, &minimum);
    report_difference("minimum, correct RG", &channels, &both);
    report_difference("both vs legacy", &legacy, &both);
    // Count exact RGB changes on every backend. If a backend moves edge
    // pixels on an unchanged draw, the channel signal must still exceed
    // that repeat's measured count in both targets.
    for (hdr, ldr) in [channel_signal, channel_signal_authored] {
        assert!(hdr > noise.0 && ldr > noise.1, "channel correction must exceed unchanged-frame noise: {:?} vs {noise:?}", (hdr, ldr));
    }

    // Depth/coverage control: omit only the picked part. Even a geometric
    // hit plus a planned batch could have been hidden in the GPU draw.
    let without_terrain = render(&frame, &omit_part(&scene, hit), &mut caches);
    eprintln!("  no BSP 0:179:0: {:?}", without_terrain.sampled);
    let hidden_ray = ray_at(COVERED_TERRAIN);
    let foreground = pick_in(&loaded.scene, &scene, &visible_indices, hidden_ray.0, hidden_ray.1).expect("foreground triangle");
    let underlying = pick_in(&loaded.scene, &scene, &[hit.instance], hidden_ray.0, hidden_ray.1).expect("underlying terrain triangle");
    assert_eq!((foreground.origin, foreground.part), (FOREGROUND, 0), "{foreground:?}");
    assert_eq!((underlying.origin, underlying.part, underlying.material), (ORIGIN, 0, hit.material));
    assert!(foreground.distance < underlying.distance);
    let (opaque, omitted) = (hdr_rgb(&both.hdr, COVERED_TERRAIN), hdr_rgb(&without_terrain.hdr, COVERED_TERRAIN));
    assert_ne!(opaque, omitted, "BSP 0:179:0 also owns the opaque HDR at {COVERED_TERRAIN:?}");
    let covered_uv = lightmap_uv(&scene, underlying, hidden_ray);
    eprintln!("  {COVERED_TERRAIN:?}: {foreground:?} in front of {underlying:?}; UV {covered_uv:?}, analytic/AO {:?}; static HDR terrain {opaque:?}, terrain omitted {omitted:?}",
        analytic_at(&stored, covered_uv));
    for (name, shot) in [("legacy", &legacy), ("channels only", &channels), ("minimum only", &minimum), ("both", &both)] {
        eprintln!("    {name}: underlying static HDR {:?}, mask {:?}, final RGB with transparents off {:?}",
            hdr_rgb(&shot.hdr, COVERED_TERRAIN), packed_rgb10a2(&shot.mask, COVERED_TERRAIN), final_rgb(&shot.ldr, COVERED_TERRAIN));
    }
    let (transparent, _, target) = capture_frame(LevelLayers::ALL_ON.without(Layer::Fog));
    assert_eq!(target, static_copy);
    let plan_on = plan_frame(&transparent, &scene, &visible.visible, &view, &TargetFormats::scene(&transparent));
    assert!(transparent.stages.iter().zip(&plan_on.stages).any(|(stage, plan)| stage.name == "transparents"
        && plan.batches.iter().any(|b| b.instance == foreground.instance && b.part == u32::from(foreground.part))),
        "the geometric foreground is also submitted when transparents are on");
    let on = render(&transparent, &scene, &mut caches);
    let hdr_on = hdr_rgb(&read_back_rgba16f(gpu, &targets.hdr), COVERED_TERRAIN);
    let off = render(&transparent, &omit_part(&scene, foreground), &mut caches);
    let hdr_off = hdr_rgb(&read_back_rgba16f(gpu, &targets.hdr), COVERED_TERRAIN);
    assert_eq!(hdr_rgb(&on.hdr, COVERED_TERRAIN), opaque, "the foreground does not change the opaque pass");
    assert_eq!(hdr_rgb(&off.hdr, COVERED_TERRAIN), opaque, "omitting the foreground leaves the underlying terrain");
    eprintln!("    transparents on at {COVERED_TERRAIN:?}: scene HDR {hdr_on:?}, RGB {:?}; omit only BSP 0:786:0: scene HDR {hdr_off:?}, RGB {:?}",
        final_rgb(&on.ldr, COVERED_TERRAIN), final_rgb(&off.ldr, COVERED_TERRAIN));
    eprintln!("    foreground changes scene HDR at {COVERED_TERRAIN:?}: {}", hdr_on != hdr_off);

    // Prefer a shadow actually written by the level. When this still has
    // no responding fragment, exercise the same shader with a reproducible
    // character-shadow clear just before static lighting. Keep R, B and A
    // at the H2AMP clear, so only the G consumer is exercised.
    let unsaturated = pixels().filter(|&p| packed_rgb10a2(&both.mask, p)[1] + LEGACY_MINIMUM < 1.0).count();
    eprintln!("  native mask: {unsaturated} pixels with mask.g + 0.30 < 1");
    let mut opaque_scene = scene_at(&scene, 0.0);
    for mesh in &mut opaque_scene.meshes {
        for part in &mut mesh.desc.parts {
            if part.kind != PartKind::Opaque {
                part.index_count = 0;
            }
        }
    }
    let opaque_hit = |at| {
        let ray = ray_at(at);
        let hit = pick_in(&loaded.scene, &opaque_scene, &visible_indices, ray.0, ray.1)?;
        let in_bsp = matches!(hit.origin, InstanceOrigin::Instance { bsp: 0, .. } | InstanceOrigin::Cluster { bsp: 0, .. });
        let submitted = plan.stages[static_stage].batches.iter().any(|b| b.instance == hit.instance && b.part == u32::from(hit.part));
        (in_bsp && submitted).then_some(hit)
    };
    let forced;
    let (shadow_name, witness, low_min, high_min) = if let Some(witness) = shadow_witness(&channels, &both, &repeat, opaque_hit) {
        ("native shadow mask", witness, &channels, &both)
    } else {
        let mut shadowed = frame.clone();
        shadowed.stages.insert(static_stage, StageDesc {
            name: "Ascension character-shadow control",
            kind: StageKind::Clear,
            targets: TargetSet { color: vec![SHADOW_MASK_TARGET], ..TargetSet::default() },
            clear: Some(ClearValues { color: Some([1.0, 0.0, 1.0, 1.0]), ..ClearValues::default() }),
            ..StageDesc::default()
        });
        forced = (
            with_minimum(Some(LEGACY_MINIMUM), || render(&shadowed, &scene, &mut caches)),
            render(&shadowed, &scene, &mut caches),
        );
        let forced_repeat = render(&shadowed, &scene, &mut caches);
        let witness = shadow_witness(&forced.0, &forced.1, &forced_repeat, opaque_hit).expect("injected character shadow exposes a positive minimum-only response");
        assert_eq!(witness.1, 0.0);
        report_difference("minimum, injected character shadow", &forced.0, &forced.1);
        ("injected character shadow", witness, &forced.0, &forced.1)
    };
    let (witness_at, g, opaque_hit) = witness;
    eprintln!("  {shadow_name} positive control at {witness_at:?}: nearest opaque hit {opaque_hit:?}, mask.g {g}, static HDR {:?} -> {:?}, final RGB {:?} -> {:?}",
        hdr_rgb(&low_min.hdr, witness_at), hdr_rgb(&high_min.hdr, witness_at), final_rgb(&low_min.ldr, witness_at), final_rgb(&high_min.ldr, witness_at));

    let (legacy, channels, minimum, both, without_terrain) = (&legacy.sampled, &channels.sampled, &minimum.sampled, &both.sampled, &without_terrain.sampled);
    assert_ne!(both.static_hdr[0], without_terrain.static_hdr[0], "the selected part must own the terrain sample");
    assert!(both.static_hdr[1].iter().any(|&c| c > 0.0), "the sky sample contains scene light");

    for sample in [legacy, channels, minimum, both, without_terrain] {
        assert_eq!(sample.static_hdr[1], both.static_hdr[1], "sky HDR at {SKY:?} is independent of terrain lighting");
        assert!(sample.static_hdr[0].iter().all(|&c| c.is_finite() && c >= 0.0));
    }
    for sample in [legacy, channels, minimum] {
        assert_eq!(sample.albedo, both.albedo, "lighting does not change the albedo pass");
        assert_eq!(sample.packed_normal, both.packed_normal, "lighting does not change the normal pass");
        assert_eq!(sample.shadow_mask, both.shadow_mask, "lighting does not change the shadow mask producers");
    }

    let delta = |from: &Samples, to: &Samples| -> [f32; 3] {
        std::array::from_fn(|c| to.static_hdr[0][c] - from.static_hdr[0][c])
    };
    let channel_delta = delta(legacy, channels);
    let min_delta = delta(legacy, minimum);
    let channel_delta_authored = delta(minimum, both);
    let min_delta_correct_rg = delta(channels, both);
    eprintln!("  static HDR deltas: channels {channel_delta:?} / {channel_delta_authored:?}; minimum {min_delta:?} / {min_delta_correct_rg:?}");
    // The minimum lifts only the shadowed direct lobe. With a saturated
    // character shadow term at A, raising it cannot change this draw's HDR.
    if both.shadow_mask[1] + LEGACY_MINIMUM >= 1.0 {
        assert_eq!((min_delta, min_delta_correct_rg), ([0.0; 3], [0.0; 3]));
    } else {
        assert!(min_delta.into_iter().chain(min_delta_correct_rg).all(|v| v >= 0.0), "raising the minimum cannot remove light");
    }
    // AO only weights the analytic light here. Allow for BC hardware's
    // endpoint interpolation and distinguish a darker AO from a lighter one.
    if (ao - sun).abs() > 3.0 / 255.0 {
        assert!(channel_delta.into_iter().chain(channel_delta_authored).all(|v| v * (ao - sun) >= 0.0), "analytic light must follow the direction of the AO change");
    }
}

/// Exercise the merged child tag, object creation and the actual skinned
/// draw at A. Both of this gear's authored transition times are 120 seconds:
/// changing its initial power does not stop the gear.
#[test]
fn ascension_child_device_edits_reach_the_tower_draw() {
    use blam_sim::devices::devices::gear_rates;
    use blam_sim::objects::object_placement::{CreationOptions, ObjectType};
    use blam_sim::scenario::scenario::PlacementSource;
    use blam_sim::tag_files::BackendTags;
    use blam_tags::TagFieldData;
    use crate::main::main_game::load_level_through;
    use crate::render::render_instance::PickId;
    use crate::render::render_visibility::visible_level;

    const CHILD: &str = r"levels\sway\ca_ascension\ca_ascension_game_objects";
    let game = GameId::Halo2Amp;
    let tags = kit_tags(game);
    let file = tags.join("levels/sway/ca_ascension/ca_ascension.scenario");
    if !file.exists() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &file);
        return;
    }
    let definitions = blam_tags::test_kits::definitions_root();
    let provider = || BackendTags::kit_folder(game, &tags, &definitions);
    let mut child = provider().read_tag("scenario", CHILD).expect("Ascension's game objects child");
    let group_names = ["test tower power", "test tower position"];
    let group_values = [0.0, 0.75];
    let indices = {
        let mut root = child.root_mut();
        let mut field = root.field_mut("device groups").expect("device groups");
        let mut groups = field.as_block_mut().unwrap();
        std::array::from_fn::<_, 2, _>(|i| {
            let index = groups.add_element();
            let mut group = groups.element_mut(index).unwrap();
            group.field_mut("name").unwrap().set(TagFieldData::String(group_names[i].to_owned())).unwrap();
            group.field_mut("initial value").unwrap().set(TagFieldData::Real(group_values[i])).unwrap();
            i16::try_from(index).unwrap()
        })
    };
    for (field, index) in ["power group (Single Player)", "position group (Single Player)"].into_iter().zip(indices) {
        child.root_mut().field_path_mut(&format!("machines[3]/device data/{field}")).unwrap().set(TagFieldData::ShortBlockIndex(index)).unwrap();
    }
    let mut flagged_child = child.clone();
    let mut root = flagged_child.root_mut();
    let mut field = root.field_path_mut("machines[3]/device data").unwrap();
    let flags = ["initially open (1.0)", "initially off (0.0)"];
    assert_eq!(field.as_struct_mut().unwrap().set_flags("flags", &flags, true), flags.len());

    let sample = |provider: BackendTags, grouped: bool, open_and_off: bool| {
        let loaded = load_level_through(
            LevelRequest {
                host: crate::host::test_host(),
                tags_root: tags.clone(),
                kit_root: None,
                game,
                definitions_root: definitions.clone(),
                scenario: SCENARIO.to_owned(),
                document: None,
                selection: Some(BspSelection::ZoneSet(0)),
            },
            &CreationOptions::default(),
            &Default::default(),
            provider,
            true,
        ).expect("load and compose Ascension");
        let scenario = &loaded.level.scenario;
        let from_child = |kind, index, suffix: &str| {
            let (placement, placed) = scenario.placements.iter().enumerate().find(|(_, p)| {
                p.kind == kind && p.block_index == index && matches!(p.source, PlacementSource::Merged(i)
                    if scenario.merges.sources[usize::from(i)].path.eq_ignore_ascii_case(CHILD))
            }).expect("placement from the game objects child");
            assert!(placed.definition.as_ref().unwrap().path.ends_with(suffix));
            (placement as u32, placed)
        };
        let (tower, tower_placement) = from_child(ObjectType::Machine, 3, "mp_ca_sway_center_tower_device");
        let (shield, shield_placement) = from_child(ObjectType::Equipment, 0, "mp_ca_ascension_dome_shield");
        assert!(shield_placement.multiplayer.as_ref().unwrap().not_initially_placed);
        let device = tower_placement.device.as_ref().unwrap();
        assert_eq!((device.initially_open, device.initially_off), (open_and_off, open_and_off));
        for (i, index) in [device.power_group, device.position_group].into_iter().enumerate() {
            if grouped {
                let group = &scenario.device_groups[usize::from(index.expect("edited group merged"))];
                assert_eq!((group.name.as_str(), group.initial_value), (group_names[i], group_values[i]));
            } else {
                assert_eq!(index, None, "the stock placement has no single-player group");
            }
        }
        let expected = if open_and_off { (0.0, 1.0) } else { (1.0, 0.0) };
        let created = loaded.level.objects.iter().find(|o| o.placement == tower).expect("tower created");
        assert_eq!(created.device_position, Some(expected.1));
        let halo4 = loaded.scene.halo4.as_ref().unwrap();
        let object = |placement| halo4.objects.objects.iter().position(|o| o.placement == placement).expect("composed placement");
        let (tower_object, shield_object) = (object(tower), object(shield));
        let rest = halo4.objects.objects[tower_object].device.unwrap();
        assert_eq!((rest.power, rest.position), expected, "the composed tower takes its private groups from the flags");
        assert!(halo4.objects.objects[shield_object].device.is_none(), "the dome is equipment");
        let (powered, depowered, _) = gear_rates(&loaded.source.tags(), tower_placement.definition.as_ref().unwrap()).expect("the tower is a gear");
        assert_eq!((powered, depowered), (1.0 / 120.0, 1.0 / 120.0));
        let (tower_pick, shield_pick) = (PickId::object(tower_object as u32), PickId::object(shield_object as u32));

        let mut camera = loaded.start_camera();
        camera.position = blam_sim::structures::cluster_partitions::engine_point([-23.54, 9.83, 7.25]);
        (camera.yaw, camera.pitch) = (-0.40, -0.30);
        camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), SIZE[0] as f32 / SIZE[1] as f32);
        let view = camera.view(SIZE);
        let rows = [0.0, 30.0].map(|time| {
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut Default::default());
            advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(time));
            let scene = scene_at(&loaded.scene.scene, time);
            let frame = loaded.scene.frame(DebugColour::Game);
            let at = frame.stages.iter().position(|s| s.entry == STATIC_LIGHTING).unwrap();
            let pick_of = |instance: u32| scene.instances[instance as usize].pick;
            let plan = plan_frame(&frame, &scene, &visible.visible, &view, &TargetFormats::scene(&frame));
            let (batch, member) = plan.stages[at].batches.iter().filter(|b| pick_of(b.instance) == tower_pick).find_map(|batch| {
                let block = batch.pass.interface.as_ref()?.block.as_ref()?;
                let member = block.members.iter().find(|m| m.name == "vs_model_skinning_matrices")?;
                Some((batch, member))
            }).expect("the opaque tower submits skinning rows at A");
            let passes = &scene.materials[batch.material.0 as usize].passes;
            let draw = DrawContext { stage: STATIC, view: &view, scene: &scene, instance: batch.instance, instances: &[batch.instance], mesh: batch.mesh, part: batch.part, pass: &batch.pass };
            let bytes = passes.draw_uniforms(STATIC_LIGHTING, &draw);
            let start = member.offset as usize;
            let pose = bytes[start..start + 16 * member.count as usize].to_vec();

            // Isolate only the equipment's batches; the tower's solid
            // geometry and its animation remain a separate submitted draw.
            if time == 0.0 && !grouped {
                let mut dome = visible.visible;
                dome.instances.retain(|&(i, _)| pick_of(i) == shield_pick);
                let dome = plan_frame(&frame, &scene, &dome, &view, &TargetFormats::scene(&frame));
                let transparent = frame.stages.iter().position(|s| s.name == "transparents").unwrap();
                let dome_batches = &dome.stages[transparent].batches;
                assert!(!dome_batches.is_empty() && dome_batches.iter().all(|b| pick_of(b.instance) == shield_pick));
                assert!(dome.stages[at].batches.is_empty(), "the isolated dome contributes no opaque tower geometry");
                eprintln!("Ascension A: equipment[0] drew {} isolated transparent batches", dome_batches.len());
            }
            pose
        });
        assert!(rows[0] != rows[1], "tower rows did not move: grouped {grouped}, open/off {open_and_off}, device notes {:?}",
            halo4.notes.iter().filter(|note| note.contains("center_tower")).collect::<Vec<_>>());
        eprintln!("Ascension A machines[3]: single-player groups present {grouped}, power {}, position {}; skinning rows move from 0 s to 30 s", rest.power, rest.position);
        rows
    };
    let stock = sample(provider(), false, false);
    let grouped = sample(provider().with_document("scenario", CHILD, child), true, false);
    assert_eq!(stock, grouped, "single-player indices cannot alter the submitted powered pose at either time");
    sample(provider().with_document("scenario", CHILD, flagged_child), true, true);
}

/// The other branch of the same placement rule, on an unedited Halo 4
/// device whose authored group disagrees with its flag default.
#[test]
fn a_stock_halo4_device_uses_its_authored_group() {
    use blam_sim::objects::object_placement::CreationOptions;
    use blam_sim::scenario::scenario_zone_state::level_load;
    use blam_sim::tag_files::BackendTags;
    use crate::render::render_objects::halo3_level_objects;

    let game = GameId::Halo4;
    let tags = kit_tags(game);
    let definitions = blam_tags::test_kits::definitions_root();
    let provider = BackendTags::kit_folder(game, &tags, &definitions);
    let options = CreationOptions { not_automatically: true, ..Default::default() };
    let fixtures = [
        r"levels\firefight\ff86_sniperalley\ff86_sniperalley",
        r"levels\firefight\ff92_valhalla\ff92_valhalla",
    ];
    let mut found_kit = false;
    for path in fixtures {
        let file = tags.join(format!("{}.scenario", path.replace('\\', "/")));
        if !file.exists() {
            continue;
        }
        found_kit = true;
        let level = level_load(&provider, path, None, &options).expect("Halo 4 stock level loads");
        let group_value = |index: Option<u16>| index.and_then(|i| level.scenario.device_groups.get(usize::from(i))).map(|g| g.initial_value);
        let candidate = level.objects.iter().find_map(|created| {
            let placed = &level.scenario.placements[created.placement as usize];
            let device = placed.device.as_ref()?;
            if !placed.kind.is_device() || placed.definition.is_none() {
                return None;
            }
            let flag_power = if device.initially_off { 0.0 } else { 1.0 };
            let flag_position = if device.initially_open { 1.0 } else { 0.0 };
            let power = group_value(device.power_group).unwrap_or(flag_power);
            let position = group_value(device.position_group).unwrap_or(flag_position);
            ((power, position) != (flag_power, flag_position)).then_some((created, placed, power, position))
        });
        if let Some((created, placed, power, position)) = candidate {
            assert_eq!(created.device_position, Some(position));
            let objects = halo3_level_objects(&level, &Default::default(), &provider);
            let object = objects.objects.iter().find(|o| o.placement == created.placement).expect("the grouped placement is composed");
            let rest = object.device.expect("the composed device has rest values");
            assert_eq!((rest.power, rest.position), (power, position));
            eprintln!("{path}: {:?}[{}] {} -> grouped power {power}, position {position}",
                placed.kind, placed.block_index, placed.definition.as_ref().unwrap().path);
            return;
        }
    }
    assert!(!found_kit, "the initially open Spartan Ops machines with closed position groups must be exercised");
    blam_tags::test_kits::skip_missing("BLAM_TEST_H4EK", &tags.join("levels/firefight/ff86_sniperalley/ff86_sniperalley.scenario"));
}
