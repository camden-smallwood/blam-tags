//! Matched Ascension: reconstruct the rigid cliff's five vertex-map loads,
//! perspective interpolation, two SH lobes and rock material at the depth winner.
use super::*;
use crate::render::render_instance::InstanceLighting;
use blam_tags::math::floating_point_tools::f32_to_half;

const EXTENT: [u32; 2] = [1594, 1022];
const AT: [u32; 2] = [1460, 760];
const PIXEL: usize = ((EXTENT[1] - 1 - AT[1]) * EXTENT[0] + AT[0]) as usize;
const MAP: &str = r"levels\sway\ca_ascension\ca_ascension_ca_ascension_bsp01_dualvmf_hybrid_vertex_565";
const WEIGHTS: EntryName = EntryName("cliff barycentrics");

fn norm(v: [f32; 3]) -> [f32; 3] {
    let length = dot(v, v).sqrt();
    v.map(|c| c / length)
}

#[derive(Clone, Copy)]
enum Upload {
    Expanded,
    Packed,
}

fn probe(map: &[u8], index: u32, gain: [f32; 2], upload: Upload) -> [[f32; 4]; 4] {
    // Sapien 0x140C993A0: format 85 if supported, otherwise 0x140C99330
    // expands to RGBA8. Read the stored words without the renderer's decoder.
    let [a, b, x, y, z] = [0, 1, 2, 3, 4].map(|layer| {
        let word = u16::from_le_bytes(map.as_chunks::<2>().0[layer * 1024 * 208 + index as usize]);
        let (r, g, b) = (word >> 11, (word >> 5) & 63, word & 31);
        match upload {
            Upload::Expanded => [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)].map(|v| f32::from(v) / 255.0),
            Upload::Packed => [f32::from(r) / 31.0, f32::from(g) / 63.0, f32::from(b) / 31.0],
        }
    });
    let axis = |channel: usize| {
        let v = [x[channel], y[channel], z[channel]].map(|c| c * 2.0 - 1.0);
        [v[0], v[1], v[2], (1.0 - dot(v, v)).max(0.0).sqrt()]
    };
    let intensity = (-9.0 * z[1]).exp2();
    let colour = |rgb: [f32; 3], scale: f32, visibility| {
        let [r, g, b] = rgb.map(|v| v * scale * intensity);
        [r, g, b, visibility]
    };
    [axis(0), colour(a, gain[0], y[1]), axis(2), colour(b, gain[1], x[1])]
}

#[test]
#[ignore = "requires H2AMP kit and GPU; checks the matched cliff before fog"]
fn ascension_cliff_per_vertex_lighting_matches_kit() {
    let game = GameId::Halo2Amp;
    let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { return };
    let Some(gpu) = crate::harness::device::gpu_for("ascension_cliff_per_vertex_lighting_matches_kit") else { return };
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(),
        tags_root: tags,
        kit_root: None,
        game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: SCENARIO.into(),
        document: None,
        selection: Some(BspSelection::ZoneSet(0)),
    })
    .unwrap();
    let mut camera = loaded.start_camera();
    camera.position = blam_sim::structures::cluster_partitions::engine_point([-32.08, 8.86, 8.47]);
    (camera.yaw, camera.pitch) = (-0.28889, -0.23575);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), EXTENT[0] as f32 / EXTENT[1] as f32);
    let view = camera.view(EXTENT);
    let layers = LevelLayers::ALL_ON;
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, EXTENT, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, EXTENT, LevelMoment::still(0.0));
    let mut scene = scene_at(&loaded.scene.scene, 0.0);
    let ndc = [0, 1].map(|i| (AT[i] as f32 + 0.5) * 2.0 / EXTENT[i] as f32 - 1.0);
    let (eye, dir) = camera_ray(&camera, EXTENT, [ndc[0], -ndc[1]]);
    let hit = pick_in(&loaded.scene, &scene, &visible.instance_indices(), eye, dir).expect("cliff");
    assert_eq!((hit.instance, hit.part, hit.mesh.bsp), (412, 0, 0));
    let instance = &scene.instances[hit.instance as usize];
    let InstanceLighting::PerVertex { bsp: 0, offset } = instance.lighting else { panic!("cliff lighting") };
    assert_eq!(offset, 89952);
    let mesh = &scene.meshes[instance.mesh.0 as usize].desc;
    let part = &mesh.parts[0];
    let placed = scene.placed(hit.instance).unwrap();
    let indices = &mesh.indices[part.index_start as usize..][..part.index_count as usize];
    let (_, tri, points) = indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter_map(|tri| {
            let points = tri.map(|i| transform_point(&placed, mesh_vertex_position(mesh, i as usize)));
            ray_triangle(eye, dir, points).map(|d| (d, *tri, points))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    let targets = SceneTargets::new(gpu, EXTENT);
    let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let index = frame.stages.iter().position(|s| s.entry == STATIC_LIGHTING).unwrap();
    frame.stages.truncate(index + 1);
    let plan = plan_frame(&frame, &scene, &visible.visible, &view, &TargetFormats::for_output(gpu, &frame, &targets));
    let batch = plan.stages[index].batches.iter().find(|b| b.instance == hit.instance && b.part == 0).unwrap();
    let inner = scene.materials[batch.material.0 as usize].passes.clone();
    let draw = DrawContext {
        stage: STATIC,
        view: &view,
        scene: &scene,
        instance: hit.instance,
        instances: &[hit.instance],
        mesh: batch.mesh,
        part: batch.part,
        pass: &batch.pass,
    };
    let uniforms = inner.draw_uniforms(STATIC_LIGHTING, &draw);
    let interface = batch.pass.interface.as_ref().unwrap();
    let uniform = |name: &str| {
        let member = interface.block.as_ref().unwrap().members.iter().find(|m| m.name == name).unwrap();
        read_vec4(&uniforms, member.offset as usize)
    };
    let mut bindings: Vec<_> = interface.textures.iter().collect();
    bindings.sort_by_key(|b| b.binding);
    let slot = bindings.iter().position(|b| b.name.starts_with("vs_bsp_lightprobe_data")).unwrap();
    let expected = H4Bitmap(BitmapSource { source: loaded.source.tag_source(), path: MAP.into(), image: 0, kind: TextureKind::D2Array })
        .texture(BILINEAR_CLAMP);
    assert_eq!(inner.draw_textures(STATIC_LIGHTING, &draw)[slot].key, expected.key);
    let tag = loaded.source.tags().read_tag("bitmap", MAP).unwrap();
    let bitmap = Bitmap::new(&tag).unwrap();
    let image = bitmap.image(0).unwrap();
    assert_eq!((image.width(), image.height(), image.layer_count(), image.mipmap_levels()), (1024, 208, 5, 1));
    assert_eq!((image.format().unwrap(), image.curve()), (BitmapFormat::R5g6b5, BitmapCurve::Linear));
    let map = image.pixel_bytes().unwrap();
    assert_eq!(map.len(), 1024 * 208 * 5 * 2);
    eprintln!("cliff {:?} triangle {tri:?}, layer coordinates {:?}", hit.origin, tri.map(|v| ((offset + v) % 1024, (offset + v) / 1024)));
    let lm = loaded.level.bsps[0].lightmap.as_ref().unwrap();
    let gain = [lm.compression_scalars[2], lm.compression_scalars[3]];
    assert_eq!(uniform("vs_mesh_lightmap_compress_constant")[2], offset as f32);
    assert_eq!(uniform("vs_bsp_lightmap_compress_constant")[..2], gain);
    let vs = inner.stage(batch.pass.vertex).unwrap();
    let ps = inner.stage(batch.pass.fragment.unwrap()).unwrap();
    let StageSource::Glsl { source, fragment: false } = &vs.source else { panic!("vertex shader") };
    assert!(source.contains("_static_per_vertex_rigid_vs("));
    // Recover the rasterizer's own perspective weights for the three
    // independently picked corners. A different triangle cannot sum to 1.
    let [a, b, c] = tri;
    let mark = "v_TEXCOORD6 = hlsl_p4.coefficients[0];";
    assert!(source.contains(mark));
    let replacement =
        format!("v_TEXCOORD6 = vec4(float(gl_VertexIndex == {a}), float(gl_VertexIndex == {b}), float(gl_VertexIndex == {c}), 1.0);");
    let vs = ShaderStage { source: StageSource::Glsl { source: source.replace(mark, &replacement).into(), fragment: false }, ..vs };
    let StageSource::Glsl { source, fragment: true } = &ps.source else { panic!("fragment shader") };
    assert!(source.contains("_static_per_vertex_default_ps("));
    let raw = |value: &str| ShaderStage {
        source: StageSource::Glsl {
            source: source.replace("o_target0 = hlsl_p3;", &format!("o_target0 = {value};")).into(),
            fragment: true,
        },
        ..ps.clone()
    };
    let mut stages = vec![
        (WEIGHTS, raw("vec4(v_TEXCOORD6.xyz, gl_FragCoord.z)")),
        (EntryName("cliff direct axis"), raw("v_TEXCOORD6")),
        (EntryName("cliff direct rgb"), raw("v_TEXCOORD7")),
        (EntryName("cliff indirect axis"), raw("v_TEXCOORD8")),
        (EntryName("cliff indirect rgb"), raw("v_TEXCOORD9")),
    ];
    for (entry, value) in [
        ("cliff normal", "vec4(l_normal,l_detail_cavity)"),
        ("cliff shadow", "l_shader_data.common_.lighting_data.shadow_mask"),
        ("cliff diffuse", "vec4(l_diffuse,l_cavity)"),
        ("cliff specular", "vec4(l_specular,l_rough)"),
        ("cliff albedo", "vec4(l_albedo.rgb,l_up_mask)"),
        ("cliff combo", "l_combo"),
        ("cliff view", "vec4(l_view,l_metallic)"),
        ("cliff reflected", "l_reflectionMap"),
        ("cliff reflection", "vec4(l_reflection,l_mip_index)"),
        ("cliff final", "vec4(l_out_color.rgb,0.0)"),
    ] {
        let tap = Tap { entry: EntryName(entry), function: "pixel_lighting", before: "return l_out_color;", value };
        stages.push((tap.entry, instrument(&ps, &tap)));
    }
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let render = |frame: &FrameDesc, scene: &Scene, caches: &mut ResourceCaches| {
        let stats = draw_until_ready(gpu, frame, scene, &visible.visible, caches, &view, &targets);
        assert!(
            stats.draws > 0
                && stats.draws_waiting == 0
                && stats.pipelines_failed == 0
                && stats.missing_textures == 0
                && stats.errors.is_empty(),
            "{stats:?}"
        );
    };
    render(&frame, &scene, &mut caches);
    let depth = read_back_depth(gpu, &targets.depth)[PIXEL];
    let hdr = read_back_rgba16f(gpu, &targets.hdr).as_chunks::<4>().0[PIXEL];
    let mut stage = frame.stages[index].clone();
    stage.view = Some(Arc::new(StageView {
        view,
        viewport: None,
        visible: Some(VisibleSet { instances: vec![(hit.instance, 1.0)], objects: vec![] }),
    }));
    stage.clear = Some(ClearValues { color: Some([-2.0; 4]), ..Default::default() });
    let first = frame.targets.len();
    for (entry, _) in &stages {
        stage.entry = *entry;
        stage.targets.color = vec![TargetRef::Frame(frame.targets.len() as u32)];
        frame.targets.push(TargetDesc { name: entry.0, format: FORMAT, size: None });
        frame.stages.push(stage.clone());
    }
    scene.materials[batch.material.0 as usize].passes = Arc::new(TerrainTaps { inner, stages, vertex: Some((WEIGHTS, vs)) });
    render(&frame, &scene, &mut caches);
    let specs = frame.targets_for_output(gpu, &targets);
    let [weights, sh0, rgb0, sh1, rgb1, normal, mask, diffuse, specular, albedo, combo, view_dir, cube, reflection, final_rgb] =
        std::array::from_fn(|i| {
            let (format, size, nth) = specs[first + i];
            let target = caches.meshes.frame.target_nth(gpu, format, size, nth);
            let bytes = read_back(gpu, &target.texture, wgpu::TextureAspect::All, 0, 0).unwrap();
            let v = read_vec4(&bytes, PIXEL * 16);
            eprintln!("{} {v:?}", frame.targets[first + i].name);
            v
        });
    assert_eq!(depth.to_bits(), weights[3].to_bits());
    assert_eq!(read_back_rgba16f(gpu, &targets.hdr).as_chunks::<4>().0[PIXEL], hdr);
    assert!(weights[..3].iter().all(|&w| w > 0.0) && (weights[..3].iter().sum::<f32>() - 1.0).abs() < 8.0 * f32::EPSILON);
    let position = std::array::from_fn(|c| dot(xyz(weights), points.map(|p| p[c])));
    let clip = view.clip(position);
    for i in 0..2 {
        let error = (clip[i] / clip[3] - [ndc[0], -ndc[1]][i]).abs() * EXTENT[i] as f32 * 0.5;
        assert!(error <= SUBTEXEL_STEP, "reprojected axis {i} off by {error} px");
    }
    let reconstruct = |base, upload| {
        let corners = tri.map(|v| probe(map, base + v, gain, upload));
        std::array::from_fn::<_, 4, _>(|i| std::array::from_fn(|c| dot(xyz(weights), corners.map(|v| v[i][c]))))
    };
    let actual = [sh0, rgb0, sh1, rgb1];
    let expected = reconstruct(offset, Upload::Expanded);
    eprintln!("kit probes {expected:?}, unmodified HDR {:?}", hdr.map(half_to_f32));
    for (gpu, cpu) in actual.into_iter().zip(expected) {
        close(gpu, cpu, AT, "interpolated 565");
    }
    assert!(actual.into_iter().zip(reconstruct(0, Upload::Expanded)).any(|(a, b)| !near(a, b)), "missing offset must fail");
    let [sh0, rgb0, sh1, rgb1] = expected;
    let (sun, energy) = lm.floating_shadow.unwrap();
    let light = [-sun.i, -sun.j, -sun.k];
    let radiance = [energy.i, energy.j, energy.k].map(|x| x * rgb0[3] * mask[2] * rgb1[3]);
    let n = xyz(normal);
    let pi = std::f32::consts::PI;
    let lobe = |sh| (dot(xyz(sh), n) / (3.0 * pi).sqrt() + sh[3] / (2.0 * pi.sqrt())).clamp(0.0, 1.0);
    let factor = mix((mask[1] + authored_minimum(&loaded)).clamp(0.0, 1.0), 1.0, rgb0[3]);
    let diffuse_cpu = std::array::from_fn::<_, 3, _>(|c| {
        rgb0[c] * lobe(sh0) * factor + rgb1[c] * lobe(sh1) + radiance[c] * dot(n, light).clamp(0.0, 1.0) / pi
    });
    let [metal, cavity, reflect, _] = uniform("user_parameter_162");
    let rough = mix(uniform("user_parameter_161")[3] * combo[3], uniform("user_parameter_163")[0] * albedo[0], albedo[3]);
    let cavity = mix(1.0, combo[1], cavity) * normal[3];
    close(diffuse, [diffuse_cpu[0], diffuse_cpu[1], diffuse_cpu[2], cavity], AT, "Lambert and cavity");
    assert_eq!(metal, 0.0);
    let v = norm(xyz(view_dir));
    let fresnel = |cos: f32| {
        let f = 0.04f32.powf(2.2);
        f + (rough.max(f) - f) * (1.0 - cos.clamp(0.0, 1.0)).powi(5)
    };
    let gloss = |l: [f32; 3]| {
        let h = norm(std::array::from_fn(|c| l[c] - v[c]));
        let alpha = rough / 2.0 + 0.0001;
        let visibility = |x: f32| {
            let t = x.clamp(0.0, 1.0);
            t / (t * (1.0 - alpha) + alpha)
        };
        let power = 2048.0f32.powf(rough);
        (2.0 + power) / 8.0 * visibility(dot(n, l)) * visibility(-dot(v, n)) * fresnel(dot(l, h)) * dot(n, h).clamp(0.0, 1.0).powf(power)
    };
    // specular_models.fxh:168 terminates the expression before the second lobe.
    let spec = std::array::from_fn::<_, 3, _>(|c| rgb0[c] * gloss(norm(xyz(sh0))) + radiance[c] * gloss(light));
    close(specular, [spec[0], spec[1], spec[2], rough], AT, "Blinn-Phong");
    let reflected = xyz(cube).map(|x| (x + cube[3] * x * reflect) * reflect.clamp(0.0, 1.0) * fresnel(-dot(xyz(view_dir), n)));
    close(reflection, [reflected[0], reflected[1], reflected[2], (1.0 - rough) * 7.0], AT, "reflection");
    let exposure = uniform("ps_view_exposure")[0];
    let shaded = std::array::from_fn::<_, 3, _>(|c| ((albedo[c] + reflected[c]) * diffuse_cpu[c] + spec[c]) * cavity);
    close(final_rgb, [shaded[0], shaded[1], shaded[2], 0.0], AT, "rock material");
    eprintln!("static prediction {:?}, stored {:?}", shaded.map(|x| x * exposure), hdr.map(half_to_f32));
    for (value, code) in shaded.into_iter().zip(hdr) {
        let target = value * exposure;
        let nearest = f32_to_half(target);
        let stored = half_to_f32(nearest);
        assert!((nearest - u16::from(stored > target)..=nearest + u16::from(stored < target)).contains(&code));
    }
    // Hold material samples fixed and change just the 565 normalization.
    // This witness has no baked sun and a white shadow mask.
    let [axis0, col0, axis1, col1] = reconstruct(offset, Upload::Packed);
    assert_eq!((col0[3], rgb0[3], factor), (0.0, 0.0, 1.0));
    let packed = std::array::from_fn::<_, 3, _>(|c| {
        let d = col0[c] * lobe(axis0) + col1[c] * lobe(axis1);
        let s = col0[c] * gloss(norm(xyz(axis0)));
        ((albedo[c] + reflected[c]) * d + s) * cavity * exposure
    });
    eprintln!("packed B5G6R5 prediction {packed:?}, expanded RGBA8 prediction {:?}", shaded.map(|v| v * exposure));
    assert_ne!(packed.map(f32_to_half), shaded.map(|v| f32_to_half(v * exposure)));
}
