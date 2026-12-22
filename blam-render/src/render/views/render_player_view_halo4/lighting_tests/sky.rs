use super::*;
use blam_sim::models::render_models::render_model_geometry;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_tags::material::Material;
use blam_tags::math::color_math::linear_to_srgb;

use crate::render::render_instance::DrawableTags;
use crate::render::render::PlannedBatch;
use crate::render::render_picking::skinned_vertex_position;
use crate::render::render_picking_placements::PlacementIndex;
use crate::render::render_visibility::VisibleSet;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::render::views::render_player_view_halo4::{ALBEDO, REACH_SKY_TRANSPARENTS_STAGE};

const SKY_MODEL: &str = r"levels\sway\ca_ascension\ca_sway_acension_sky\ca_sway_acension_sky\ca_sway_acension_sky";
const BACKDROP: &str = r"levels\sway\ca_ascension\materials\skybox\ca_ascension_skybox_backdrop";
const CAMERA_FX: &str = r"levels\sway\ca_ascension\post_fx\ca_ascension_camera";

pub(super) fn backdrop_albedo<T>(
    loaded: &LoadedLevel, scene: &Scene, opaque_sky: &[&PlannedBatch], albedo_draws: &[PlannedBatch],
    view: &View, ray: ([f32; 3], [f32; 3]),
    hit: impl FnOnce(&PlannedBatch, [f32; 3]) -> T,
) -> (f32, [f32; 3], f32, T) {
    let tags = loaded.source.tags();
    let model = tags.read_tag("render_model", SKY_MODEL).expect("scenario sky render model");
    let source = render_model_geometry(&model, Some(GameId::Halo2Amp)).expect("kit sky geometry");
    let (draw, mesh, part, batch) = opaque_sky.iter().find_map(|draw| {
        let mesh = &scene.meshes[draw.mesh.0 as usize].desc;
        let part = &mesh.parts[draw.part as usize];
        let batch = source.batches.iter().find(|b| {
            b.index_start == part.index_start && b.index_count == part.index_count
                && source.materials[usize::from(b.material_index)].shader_path.eq_ignore_ascii_case(BACKDROP)
        })?;
        Some((draw, mesh, part, batch))
    }).expect("the kit backdrop's index range is submitted in static lighting");
    let start = batch.index_start as usize;
    let end = start + batch.index_count as usize;
    assert_eq!(mesh.indices[start..end], source.indices[start..end], "backdrop indices survive submission");

    let albedo_draw = albedo_draws.iter().find(|b| (b.instance, b.part) == (draw.instance, draw.part))
        .expect("the backdrop also submits its deferred albedo pass");
    let passes = &scene.materials[part.material.0 as usize].passes;
    let fragment = |draw: &PlannedBatch| {
        let stage = draw.pass.fragment.and_then(|id| passes.stage(id)).expect("submitted fragment stage");
        let StageSource::Glsl { source, .. } = stage.source else { panic!("expected translated H2AMP GLSL") };
        source
    };
    let albedo_shader = fragment(albedo_draw);
    let lit_shader = fragment(draw);
    assert!(albedo_shader.contains("albedo_default_ps") && albedo_shader.contains("g_ramp_falloff"));
    assert!(lit_shader.contains("static_probe_default_ps") && lit_shader.contains("texelFetch(ps_view_albedo,"));
    assert!(lit_shader.contains("l_litPixel.a = l_shader_data.common_.selfIllumIntensity"));
    let mut bindings: Vec<_> = draw.pass.interface.as_ref().expect("static probe interface").textures.iter().collect();
    bindings.sort_by_key(|binding| binding.binding);
    let albedo_slot = bindings.iter().position(|binding| binding.name == "ps_view_albedo").expect("deferred albedo binding");
    let instances = [draw.instance];
    let context = DrawContext { stage: STATIC, view, scene, instance: draw.instance, instances: &instances, mesh: draw.mesh, part: draw.part, pass: &draw.pass };
    let bound = passes.draw_textures(STATIC_LIGHTING, &context);
    assert_eq!(bound[albedo_slot].frame_target(), Some(ALBEDO_TARGET));
    eprintln!("  backdrop uses deferred albedo → static_probe RGB; the separate HDR alpha carries the self-illumination mask");

    let transform = scene.placed(draw.instance).expect("placed sky");
    let bones = passes.pose(scene, draw.instance);
    let (distance, triangle, corners) = source.indices[start..end].as_chunks::<3>().0.iter().filter_map(|tri| {
        let corners = tri.map(|v| {
            let v = v as usize;
            let point = bones.as_deref().map_or_else(|| mesh_vertex_position(mesh, v), |b| skinned_vertex_position(mesh, v, b));
            transform_point(&transform, point)
        });
        ray_triangle(ray.0, ray.1, corners).map(|distance| (distance, *tri, corners))
    }).min_by(|a, b| a.0.total_cmp(&b.0)).expect("sky sample intersects the backdrop");
    let point = std::array::from_fn(|i| ray.0[i] + distance * ray.1[i]);
    let (a, b, c) = barycentric3(point, corners[0], corners[1], corners[2]);
    let uv_location = blam_shade::hlsl::wgpu_layout::attribute_location("TEXCOORD0").unwrap();
    let uv = mesh.layout.attributes.iter().find(|a| a.location == uv_location).expect("backdrop UV attribute");
    assert_eq!(uv.format.wgpu(), wgpu::VertexFormat::Float32x2);
    for i in triangle {
        let at = i as usize * mesh.layout.stride as usize + uv.offset as usize;
        let submitted = std::array::from_fn(|lane| f32::from_le_bytes(mesh.vertices[at + 4 * lane..at + 4 * (lane + 1)].try_into().unwrap()));
        assert_eq!(source.vertices[i as usize].texcoord, submitted, "kit backdrop UV at vertex {i}");
    }
    let v = triangle.map(|i| source.vertices[i as usize].texcoord[1]);
    let v = a * v[0] + b * v[1] + c * v[2];
    assert!((0.0..1.0).contains(&v), "interior ramp sample: V={v}");
    eprintln!("  backdrop draw {}:{}, triangle {triangle:?}, V={v:.6}", draw.instance, draw.part);

    let tag = tags.read_tag("material", BACKDROP).expect("authored backdrop material");
    let material = Material::from_tag(&tag);
    assert!(material.shader.ends_with("srf_ca_skybox_gradient"));
    let function = |name| {
        let f = material.parameter(name)?.functions.first()?.function.as_ref()?;
        assert!(f.is_constant(), "the backdrop fixture's {name} is constant");
        Some(f)
    };
    let color = |name| {
        let c = function(name).expect("authored color").evaluate_color(0.0, 0.0);
        [c.red, c.green, c.blue].map(|c| c.powf(2.2))
    };
    let falloff = function("ramp_falloff").expect("authored falloff").evaluate(0.0, 0.0);
    let offset = function("ramp_offset").map_or(0.0, |f| f.evaluate(0.0, 0.0));
    let intensity = function("si_intensity").expect("authored intensity").evaluate(0.0, 0.0);
    // Kit srf_ca_skybox_gradient.fx: pre-lighting ramp, then multiply by SI.
    let factor = (v.powf(falloff) + offset).clamp(0.0, 1.0);
    let (top, bottom) = (color("top_color"), color("bottom_color"));
    (v, std::array::from_fn(|i| top[i] + (bottom[i] - top[i]) * factor), intensity, hit(draw, point))
}

/// DX11 normalized, clamp-to-edge sampling: coordinates are measured from
/// texel centers, including H2AMP's LUT scale without a half-texel offset.
fn filtered<const N: usize>(size: [u32; N], uv: [f32; N], texel: impl Fn([u32; N]) -> [f32; 3]) -> [f32; 3] {
    let p = std::array::from_fn::<_, N, _>(|axis| uv[axis] * size[axis] as f32 - 0.5);
    let mut result = [0.0; 3];
    for corner in 0..1 << N {
        let mut weight = 1.0;
        let at = std::array::from_fn(|axis| {
            let fraction = p[axis] - p[axis].floor();
            let high = (corner >> axis) & 1 != 0;
            weight *= if high { fraction } else { 1.0 - fraction };
            (p[axis].floor() as i32 + i32::from(high)).clamp(0, size[axis] as i32 - 1) as u32
        });
        for (value, sample) in result.iter_mut().zip(texel(at)) {
            *value += weight * sample;
        }
    }
    result
}

#[test]
#[ignore = "read-only Ascension kit diagnostic; renders four full-size frames and reads back HDR stages"]
fn ascension_sky_stack_read_only_diagnostic() {
    let game = GameId::Halo2Amp;
    let tags = kit_tags(game);
    assert!(tags.join("levels/sway/ca_ascension/ca_ascension.scenario").is_file(), "set BLAM_TEST_H2AEK to the H2AMP kit");
    let gpu = crate::harness::device::gpu_for("ascension_sky_stack_read_only_diagnostic").expect("windowless GPU");
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(),
        tags_root: tags,
        kit_root: None,
        game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: SCENARIO.to_owned(),
        document: None,
        selection: Some(BspSelection::ZoneSet(0)),
    }).expect("load Ascension");
    let mut camera = loaded.start_camera();
    camera.position = blam_sim::structures::cluster_partitions::engine_point([-23.54, 9.83, 7.25]);
    (camera.yaw, camera.pitch) = (-0.40, -0.30);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), SIZE[0] as f32 / SIZE[1] as f32);
    let layers = LevelLayers::ALL_ON;
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let view = camera.view(SIZE);
    let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let plan = plan_frame(&frame, &scene, &visible.visible, &view, &TargetFormats::scene(&frame));
    let ring_subject = SubjectRef::parse("machine[0]").expect("ring placement subject");
    let placements = PlacementIndex::build(&loaded.level, &loaded.scene);
    let ring = placements.instances_of(&ring_subject);
    let definition = placements.placement_of(&ring_subject).and_then(|p| loaded.level.scenario.placements.get(p as usize)).and_then(|p| p.definition.as_ref());
    assert!(definition.is_some_and(|d| d.path.ends_with("ca_ascension_halosections")));
    assert!(!ring.is_empty());
    let sky = |i: u32| scene.instances[i as usize].tags.intersects(DrawableTags::SKY);
    assert!(!ring.iter().copied().any(sky), "the ring is a placed machine, separate from the scenario sky");
    assert!(plan.record_instances.iter().any(|i| ring.contains(i)), "visible ring has planned draws");
    let batches = |name| {
        let i = frame.stages.iter().position(|s| s.name == name).expect("stage in Ascension A");
        &plan.stages[i].batches
    };
    let opaque_sky: Vec<_> = batches(STATIC).iter().filter(|b| sky(b.instance)).collect();
    let sky_transparents = batches(REACH_SKY_TRANSPARENTS_STAGE);
    assert!(!sky_transparents.is_empty() && sky_transparents.iter().all(|b| sky(b.instance)));
    eprintln!("Ascension A: sorted sky parts {:?}, ring instances {ring:?}",
        sky_transparents.iter().map(|b| (b.instance, b.part)).collect::<Vec<_>>());
    let ndc = [(SKY[0] as f32 + 0.5) * 2.0 / SIZE[0] as f32 - 1.0, 1.0 - (SKY[1] as f32 + 0.5) * 2.0 / SIZE[1] as f32];
    let (sky_v, albedo, intensity, ()) = backdrop_albedo(
        &loaded, &scene, &opaque_sky, batches(ALBEDO.0), &view, camera_ray(&camera, SIZE, ndc), |_, _| (),
    );

    let tags = loaded.source.tags();
    let camera_fx = tags.read_tag("camera_fx_settings", CAMERA_FX).expect("Ascension camera FX");
    let root = camera_fx.root();
    let exposure = root.descend("exposure").expect("authored exposure");
    let real = |name| exposure.read_real(name).expect("exposure field");
    let stops = real("exposure").clamp(real("minimum"), real("maximum"));
    assert_eq!(loaded.scene.halo4.as_ref().unwrap().lighting.exposure.stops(), stops);
    let post = blam_sim::render::camera_fx_settings_halo4::post_choice_of(&[root]);
    let [a, b, c, d, e, f, white] = post.filmic.expect("the tag enables a filmic curve");
    let filmic = |x: f32| (x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f) - e / f;
    let grading = tags.read_tag("bitmap", &post.grading.expect("the tag names a grading LUT")).expect("grading tag");
    let lut = StoredTexels::from_tag(&grading, 0).expect("grading volume");
    assert_eq!([lut.width, lut.height, lut.layers], [16; 3]);

    // Keep the same allocations across the independent producer and
    // consumer checks, and repeat the screen-fog output as a common control.
    let frame_with_copies = |albedo_at: (&str, bool), hdr_at: [(&str, bool); 3]| {
        let mut frame = frame.clone();
        // The level's own target count varies with the available passes.
        // Keep enough simultaneous fog snapshots to cross the retention
        // limit even on a frame with no light-shaft intermediates.
        let budget = crate::cache::geometry_cache::FrameBuffers::KEPT_TARGETS;
        let extra = (budget + 1).saturating_sub(frame.targets.len() + 4);
        let mut copy = |(name, after): (&str, bool), from: TargetRef, format| {
            let stage = frame.stages.iter().position(|s| s.name == name).expect("checkpoint stage");
            let target = TargetRef::Frame(frame.targets.len() as u32);
            frame.targets.push(TargetDesc { format, ..TargetDesc::default() });
            frame.stages.insert(stage + usize::from(after), StageDesc {
                name: "Ascension sky checkpoint",
                kind: StageKind::Copy { from: from.index(), to: target.index() },
                ..StageDesc::default()
            });
            target
        };
        let albedo = copy(albedo_at, ALBEDO_TARGET, wgpu::TextureFormat::Rgba8UnormSrgb);
        let hdr = hdr_at.map(|at| copy(at, TargetRef::Hdr, wgpu::TextureFormat::Rgba16Float));
        let snapshots: Vec<_> = (0..extra).map(|_| copy(("screen fog", true), TargetRef::Hdr, wgpu::TextureFormat::Rgba16Float)).collect();
        (frame, albedo, hdr, snapshots)
    };
    let (early, albedo_input, [static_copy, pre_fog, post_fog], snapshots) =
        frame_with_copies((STATIC, false), [(STATIC, true), ("screen fog", false), ("screen fog", true)]);
    let (late, albedo_output, [fog_repeat, post_sky, post_world], repeated) =
        frame_with_copies(("albedo", true), [("screen fog", true), (REACH_SKY_TRANSPARENTS_STAGE, true), ("transparents", true)]);
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let targets = SceneTargets::new(gpu, SIZE);
    let draw = |frame: &FrameDesc, visible: &VisibleSet, caches: &mut ResourceCaches| {
        let stats = draw_until_ready(gpu, frame, &scene, visible, caches, &view, &targets);
        assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
        // FXAA plus the checkpoint targets exceed the between-frame
        // cache budget. Check every live attachment before any readback
        // can allocate a missing entry and conceal an eviction.
        let layout = frame.targets_for_output(gpu, &targets);
        let cached = &caches.meshes.frame.targets;
        let budget = crate::cache::geometry_cache::FrameBuffers::KEPT_TARGETS;
        assert!(layout.len() > budget, "the diagnostic should exercise more than {budget} targets");
        assert_eq!(cached.len(), layout.len());
        for (index, key) in layout.iter().enumerate() {
            let (format, size, nth, _) = &cached[index];
            assert_eq!(&(*format, *size, *nth), key, "missing active target {}", frame.targets[index].name);
        }
    };
    let specs = early.targets_for_output(gpu, &targets);
    assert_eq!(specs, late.targets_for_output(gpu, &targets));
    let target = |caches: &mut ResourceCaches, reference| {
        let TargetRef::Frame(i) = reference else { panic!("expected a frame target") };
        let (format, size, ordinal) = specs[i as usize];
        caches.meshes.frame.target_nth(gpu, format, size, ordinal)
    };

    let hdr_at = |caches: &mut ResourceCaches, reference| read_back_rgba16f(gpu, &target(caches, reference));
    let albedo_at = |caches: &mut ResourceCaches, reference| final_rgb(&read_back_rgba8(gpu, &target(caches, reference)), SKY);
    draw(&early, &visible.visible, &mut caches);
    let measured_albedo = albedo_at(&mut caches, albedo_input);
    let expected_albedo = albedo.map(|c| (255.0 * linear_to_srgb(c)).round() as u8);
    let static_pixels = hdr_at(&mut caches, static_copy);
    let static_rgb = hdr_rgb(&static_pixels, SKY);
    let static_alpha = half_to_f32(static_pixels[4 * pixel(SKY) + 3]);
    let expected_hdr = measured_albedo.map(|c| srgb_to_linear(f32::from(c) / 255.0) * intensity * stops.exp2() / (1.4938016 * 8.0));
    let before_fog = hdr_rgb(&hdr_at(&mut caches, pre_fog), SKY);
    let fog_pixels = hdr_at(&mut caches, post_fog);
    let after_fog = hdr_rgb(&fog_pixels, SKY);
    for snapshot in snapshots {
        assert!(hdr_at(&mut caches, snapshot) == fog_pixels, "evicted or overwritten screen fog snapshot");
    }
    let hdr = read_back_rgba16f(gpu, &targets.hdr);
    let ldr = read_back_rgba8(gpu, &targets.ldr);
    use crate::render::screen_postprocess_halo4::fxaa;
    let input = frame.target_named(fxaa::INPUT).expect("the editor resolves the graded image through FXAA");
    let composite = read_back_rgba8(gpu, &target(&mut caches, input));
    let mut changed = 0;
    let mut largest = (0, SKY);
    for at in pixels() {
        let before = final_rgb(&composite, at);
        let after = final_rgb(&ldr, at);
        let delta = (0..3).map(|i| before[i].abs_diff(after[i])).max().unwrap();
        if delta > 0 {
            changed += 1;
            if delta > largest.0 {
                largest = (delta, at);
            }
        }
    }
    eprintln!("  Ascension FXAA changed {changed} RGB pixels, largest channel delta {} at {:?}", largest.0, largest.1);
    assert!(changed > 0 && changed < (SIZE[0] * SIZE[1]) as usize);
    let bloom = target(&mut caches, frame.target_named("aux_small2").expect("final bloom surface"));
    let bloom_size = [bloom.texture.width(), bloom.texture.height()];
    let bloom_pixels = read_back_rgba16f(gpu, &bloom);

    draw(&late, &visible.visible, &mut caches);
    for snapshot in repeated {
        assert!(hdr_at(&mut caches, snapshot) == fog_pixels, "screen fog snapshot changed on repeat");
    }
    let produced_albedo = albedo_at(&mut caches, albedo_output);
    eprintln!("  {SKY:?} kit V={sky_v:.6}: albedo expected {expected_albedo:?}, produced {produced_albedo:?}, consumed {measured_albedo:?}");
    eprintln!("  {SKY:?} after static: expected {expected_hdr:?}, actual {static_rgb:?}, self-illumination alpha {static_alpha}");
    assert!(produced_albedo.into_iter().zip(expected_albedo).all(|(a, b)| a.abs_diff(b) <= 2), "backdrop albedo producer");
    assert_eq!(produced_albedo, measured_albedo, "the static probe reads the backdrop's albedo");
    assert!(static_rgb.into_iter().zip(expected_hdr).all(|(a, b)| (a - b).abs() < 1e-4), "backdrop static lighting");
    assert_eq!(static_alpha, 0.0, "the gradient multiplies RGB by si_intensity without setting the self-illumination mask");
    assert_eq!(after_fog, hdr_rgb(&hdr_at(&mut caches, fog_repeat), SKY), "unchanged fog repeat");
    eprintln!("  {SKY:?} before/after screen fog: {before_fog:?} / {after_fog:?}; after sky/world transparents: {:?} / {:?}",
        hdr_rgb(&hdr_at(&mut caches, post_sky), SKY), hdr_rgb(&hdr_at(&mut caches, post_world), SKY));
    assert!(hdr == read_back_rgba16f(gpu, &targets.hdr) && ldr == read_back_rgba8(gpu, &targets.ldr), "unchanged repeat");
    assert!(composite == read_back_rgba8(gpu, &target(&mut caches, input)), "unchanged pre-FXAA RGBA");

    let mut no_sky_blend = late;
    no_sky_blend.stages.iter_mut().find(|s| s.name == REACH_SKY_TRANSPARENTS_STAGE).unwrap().select.tags = DrawableTags(0);
    draw(&no_sky_blend, &visible.visible, &mut caches);
    let before = hdr_rgb(&hdr_at(&mut caches, fog_repeat), SKY);
    let after = hdr_rgb(&hdr_at(&mut caches, post_sky), SKY);
    assert_eq!(before, after_fog, "only the selected sky stage was changed");
    assert_eq!(after, before, "empty sky stage leaves its HDR destination alone");
    let no_sky_hdr = hdr_rgb(&read_back_rgba16f(gpu, &targets.hdr), SKY);
    eprintln!("  {SKY:?} pre-composite HDR with/without sky transparents: {:?} / {no_sky_hdr:?}", hdr_rgb(&hdr, SKY));

    let remove_ring = |visible: &mut VisibleSet| visible.instances.retain(|(i, _)| !ring.contains(i));
    // Keep the same checkpoints on the omission control, too.
    let mut no_ring = early;
    for stage in &mut no_ring.stages {
        if let Some(own) = stage.view.as_mut().and_then(|v| Arc::make_mut(v).visible.as_mut()) {
            remove_ring(own);
        }
    }
    let mut ringless = visible.visible;
    remove_ring(&mut ringless);
    let ringless_plan = plan_frame(&no_ring, &scene, &ringless, &view, &TargetFormats::scene(&no_ring));
    assert!(!ringless_plan.record_instances.iter().any(|i| ring.contains(i)), "no ring draws in the omission control");
    draw(&no_ring, &ringless, &mut caches);
    let ringless_hdr = read_back_rgba16f(gpu, &targets.hdr);
    let delta = |p| hdr_rgb(&hdr, p).into_iter().zip(hdr_rgb(&ringless_hdr, p)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let witness = pixels().max_by(|&a, &b| delta(a).total_cmp(&delta(b))).expect("a frame");
    assert!(delta(witness) > 0.0, "omitting only the ring placement changes pre-composite HDR");
    eprintln!("  ring omitted: {SKY:?} {:?}, strongest HDR change at {witness:?} (delta {}), {:?} → {:?}",
        hdr_rgb(&ringless_hdr, SKY), delta(witness), hdr_rgb(&hdr, witness), hdr_rgb(&ringless_hdr, witness));

    for at in [SKY, witness, TERRAIN, largest.1] {
        let uv = [(at[0] as f32 + 0.5) / SIZE[0] as f32, (SIZE[1] as f32 - at[1] as f32 - 0.5) / SIZE[1] as f32];
        let bloom = filtered(bloom_size, uv, |[x, y]| {
            let offset = 4 * (y * bloom_size[0] + x) as usize;
            std::array::from_fn(|c| half_to_f32(bloom_pixels[offset + c]))
        });
        let hdr = hdr_rgb(&hdr, at);
        let encoded = std::array::from_fn(|i| (filmic(hdr[i].max(0.0) * 8.0 + bloom[i]) / filmic(white)).max(0.0).sqrt());
        let expected = filtered([16; 3], encoded.map(|c| c * 15.0 / 16.0), |[x, y, z]| {
            let [r, g, b, _] = lut.texel(z, x, y).expect("kit LUT texel");
            [r, g, b]
        }).map(|c| (c * 255.0).round() as u8);
        let actual = final_rgb(&composite, at);
        let resolved = fxaa::tests::resolve_composite(SIZE, &composite, at);
        let shown = final_rgb(&ldr, at);
        eprintln!("  composite {at:?}: HDR {hdr:?}, bloom {bloom:?}, filmic/pseudo-gamma {encoded:?}, kit LUT {expected:?}, graded {actual:?}, FXAA {resolved:?}, final {shown:?}");
        assert!(expected.into_iter().zip(actual).all(|(a, b)| a.abs_diff(b) <= 2), "composite at {at:?}");
        assert!(shown.into_iter().zip(resolved).all(|(a, b)| a.abs_diff(b) <= 1), "FXAA resolve at {at:?}");
    }
}
