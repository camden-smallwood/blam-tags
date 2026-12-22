//! Ascension A's real floating-shadow terrain draw, from the stored lightmap
//! blocks through the kit's linear-SH and Lambert diffuse (before the BSDF).

use super::*;
mod cliff;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_lightmap::LightmapKind;
use blam_tags::bitmap::{Bitmap, BitmapCurve};
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render::render_stages::StageView;
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::{
    EntryName, MaterialEntry, MaterialId, MaterialPasses, PassRef, StorageData, VertexKind,
};

const TEST: &str = "ascension_a_terrain_lobes_and_diffuse_match_kit";
const DIFFUSE: EntryName = EntryName("ascension tap diffuse");
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const SUBTEXEL_STEP: f32 = 1.0 / 256.0;

struct Tap {
    entry: EntryName,
    function: &'static str,
    before: &'static str,
    value: &'static str,
}

const fn sample_tap(name: &'static str, value: &'static str) -> Tap {
    Tap { entry: EntryName(name), function: "sample_lightprobe_texture", before: "vec2 l_v = ", value }
}

const fn diffuse_tap(entry: EntryName, value: &'static str) -> Tap {
    Tap { entry, function: "pixel_lighting", before: "vec3 l_reflection = ", value }
}

const TAPS: [Tap; 12] = [
    sample_tap("ascension tap pixel", "vec4(l_lightmap_texcoord, gl_FragCoord.z, 1.0)"),
    sample_tap("ascension tap direct BC3", "l_tex[3]"),
    sample_tap("ascension tap indirect BC3", "l_tex[4]"),
    sample_tap("ascension tap direction BC5", "vec4(l_tex[0].xy, l_tex[1].xy)"),
    sample_tap("ascension tap axial BC5 and visibility", "vec4(l_tex[2].xy, l_tex[5].xy)"),
    diffuse_tap(EntryName("ascension tap direct SH"), "l_shader_data.common_.lighting_data.vmf_data.coefficients[0]"),
    diffuse_tap(EntryName("ascension tap indirect SH"), "l_shader_data.common_.lighting_data.vmf_data.coefficients[2]"),
    diffuse_tap(EntryName("ascension tap direct lobe"), "l_shader_data.common_.lighting_data.vmf_data.coefficients[1]"),
    diffuse_tap(EntryName("ascension tap indirect lobe"), "l_shader_data.common_.lighting_data.vmf_data.coefficients[3]"),
    diffuse_tap(EntryName("ascension tap normal and saved sun"), "vec4(l_normal, l_shader_data.common_.lighting_data.savedAnalyticScalar)"),
    Tap {
        entry: EntryName("ascension tap analytic light"),
        function: "calc_diffuse_lambert_inner_loop",
        before: "(l_diffuse = ",
        value: "vec4(l_intensity_diffuse_scalar.rgb, l_diffuse_ndotl)",
    },
    diffuse_tap(DIFFUSE, "vec4(l_diffuse, float(l_shader_data.common_.lighting_data.light_component_count))"),
];

#[test]
#[ignore = "requires the H2AMP kit and a GPU; reads the real terrain draw at 1280x720"]
fn ascension_a_terrain_lobes_and_diffuse_match_kit() {
    let game = GameId::Halo2Amp;
    let tags = kit_tags(game);
    let scenario = tags.join("levels/sway/ca_ascension/ca_ascension.scenario");
    if !scenario.exists() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &scenario);
        return;
    }
    let Some(gpu) = crate::harness::device::gpu_for(TEST) else { return };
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
    let mut camera = loaded.start_camera();
    camera.position = blam_sim::structures::cluster_partitions::engine_point([-23.54, 9.83, 7.25]);
    (camera.yaw, camera.pitch) = (-0.40, -0.30);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), SIZE[0] as f32 / SIZE[1] as f32);
    let layers = LevelLayers::ALL_ON.without(Layer::Fog).without(Layer::Transparents);
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
    let view = camera.view(SIZE);
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let ray_at = |[x, y]: [u32; 2]| {
        let ndc = [(x as f32 + 0.5) * 2.0 / SIZE[0] as f32 - 1.0, 1.0 - (y as f32 + 0.5) * 2.0 / SIZE[1] as f32];
        camera_ray(&camera, SIZE, ndc)
    };
    let ray = ray_at(TERRAIN);
    let hit = pick_in(&loaded.scene, &scene, &visible.instance_indices(), ray.0, ray.1).expect("camera A terrain");
    assert_eq!((hit.origin, hit.part), (ORIGIN, 0));
    let targets = SceneTargets::new(gpu, SIZE);
    let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let static_at = frame.stages.iter().position(|stage| stage.entry == STATIC_LIGHTING).unwrap();
    frame.stages.truncate(static_at + 1);
    let formats = TargetFormats::for_output(gpu, &frame, &targets);
    let plan = plan_frame(&frame, &scene, &visible.visible, &view, &formats);
    let batch = plan.stages[static_at].batches.iter()
        .find(|batch| batch.instance == hit.instance && batch.part == u32::from(hit.part))
        .expect("the selected terrain draws in static lighting");
    let mesh = &scene.meshes[batch.mesh.0 as usize].desc;
    let part = &mesh.parts[batch.part as usize];
    let bsp = loaded.level.bsps.iter().find(|bsp| bsp.index == hit.mesh.bsp).unwrap();
    let source_part = bsp.geometry.meshes[usize::from(hit.mesh.mesh)].parts.iter()
        .find(|source| (source.index_start, source.index_count) == (part.index_start, part.index_count)).unwrap();
    assert!(bsp.structure.materials[usize::from(source_part.material_index)].path.ends_with(r"\ca_ascension_terrain_01"));
    let lm = bsp.lightmap.as_ref().expect("BSP 0 lightmap");
    let LightmapKind::Halo4Vmf { textures } = &lm.kind else { panic!("Ascension's dual lightmap") };
    assert_eq!(textures[2].path, ANALYTIC);
    let tags = loaded.source.tags();
    let maps = [BitmapFormat::Dxt5, BitmapFormat::DxnSnorm, BitmapFormat::DxnMonoAlpha].map(|format| {
        let (slot, layers) = match format {
            BitmapFormat::Dxt5 => (0, 2),
            BitmapFormat::DxnSnorm => (1, 3),
            BitmapFormat::DxnMonoAlpha => (2, 1),
            _ => unreachable!(),
        };
        let tag = tags.read_tag("bitmap", &textures[slot].path).unwrap();
        Blocks::read(&tag, format, layers)
    });
    let gains = [lm.compression_scalars[0], lm.compression_scalars[1]];
    let (direction, intensity) = lm.floating_shadow.expect("lightmap sun");
    let sun = [-direction.i, -direction.j, -direction.k];
    let intensity = [intensity.i, intensity.j, intensity.k];
    let scenario = tags.read_tag("scenario", SCENARIO).unwrap();
    let sharpening = elements(scenario.root(), "structure bsps")[0]
        .descend("floating shadow settings").unwrap().read_real("static shadow sharpening").unwrap();
    let minimum = authored_minimum(&loaded);

    let inner = scene.materials[batch.material.0 as usize].passes.clone();
    let draw = DrawContext { stage: STATIC, view: &view, scene: &scene, instance: hit.instance, instances: &[hit.instance], mesh: batch.mesh, part: batch.part, pass: &batch.pass };
    let interface = batch.pass.interface.as_ref().unwrap();
    let mut bindings: Vec<_> = interface.textures.iter().collect();
    bindings.sort_by_key(|binding| binding.binding);
    let bound = inner.draw_textures(STATIC_LIGHTING, &draw);
    for (slot, (name, kind)) in [
        ("ps_bsp_lightprobe_hdr_color", TextureKind::D2Array),
        ("ps_bsp_lightprobe_dir_and_bandwidth", TextureKind::D2Array),
        (ANALYTIC_BINDING, TextureKind::D2),
    ].into_iter().enumerate() {
        let i = bindings.iter().position(|binding| binding.name.strip_suffix("_texture").unwrap_or(&binding.name) == name).unwrap();
        assert_eq!(bindings[i].kind, kind);
        let expected = H4Bitmap(BitmapSource { source: loaded.source.tag_source(), path: textures[slot].path.clone(), image: 0, kind }).texture(BILINEAR_CLAMP);
        assert_eq!(bound[i].key, expected.key);
        assert_eq!(bound[i].sampler, BILINEAR_CLAMP);
    }
    let uniforms = inner.draw_uniforms(STATIC_LIGHTING, &draw);
    let uniform = |name: &str| {
        let member = interface.block.as_ref().unwrap().members.iter().find(|member| member.name == name).unwrap();
        read_vec4(&uniforms, member.offset as usize)
    };
    let [direct, indirect] = gains;
    assert_eq!(uniform("ps_bsp_lightmap_compress_constant_1"), [direct * 512.0 / 511.0, indirect * 512.0 / 511.0, -direct / 511.0, -indirect / 511.0]);
    assert_eq!(uniform(SCALE)[..2], [1.0, minimum]);
    assert_eq!(uniform("ps_static_floating_shadow_sharpening")[..2], [1.0 + sharpening, sharpening * 0.5]);
    // The kit's cascade lerp is saturate(1 + max(abs(projection) - extent)).
    // Zero extents force the baked visibility, regardless of projection.
    assert_eq!(uniform("ps_floating_shadow_light_direction"), [-sun[0], -sun[1], -sun[2], 0.0]);
    assert_eq!(uniform("ps_floating_shadow_light_intensity"), [intensity[0], intensity[1], intensity[2], 0.0]);

    let original = inner.stage(batch.pass.fragment.unwrap()).expect("static lighting fragment");
    assert!(matches!(&original.source, StageSource::Glsl { source, .. } if source.contains("_static_per_pixel_floating_shadow_default_ps(")));
    let mut instrumented = scene_at(&scene, 0.0);
    assert_eq!(scene.instances.iter().filter(|instance| instance.mesh == batch.mesh).count(), 1, "unique terrain mesh");
    let material = MaterialId(instrumented.materials.len() as u32);
    instrumented.meshes[batch.mesh.0 as usize].desc.parts[batch.part as usize].material = material;
    instrumented.materials.push(MaterialEntry {
        passes: Arc::new(TerrainTaps { inner, stages: TAPS.iter().map(|tap| (tap.entry, instrument(&original, tap))).collect(), vertex: None }),
    });

    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let render = |frame: &FrameDesc, scene: &Scene, caches: &mut ResourceCaches| {
        let stats = draw_until_ready(gpu, frame, scene, &visible.visible, caches, &view, &targets);
        assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
    };
    let read_target = |caches: &mut ResourceCaches, frame: &FrameDesc, target| {
        let TargetRef::Frame(index) = target else { unreachable!() };
        let (format, size, ordinal) = frame.targets_for_output(gpu, &targets)[index as usize];
        let texture = caches.meshes.frame.target_nth(gpu, format, size, ordinal);
        read_back(gpu, &texture.texture, wgpu::TextureAspect::All, 0, 0).expect("checkpoint readback")
    };
    render(&frame, &scene, &mut caches);
    let depth = read_back_depth(gpu, &targets.depth);
    let gbuffer = read_target(&mut caches, &frame, NORMAL_TARGET);
    let shadow = read_target(&mut caches, &frame, SHADOW_MASK_TARGET);

    let static_stage = frame.stages[static_at].clone();
    let stage_view = Arc::new(StageView {
        view,
        visible: Some(VisibleSet {
            instances: visible.visible.instances.iter().copied().filter(|&(instance, _)| instance == hit.instance).collect(),
            objects: Vec::new(),
        }),
        viewport: None,
    });
    let add_tap = |frame: &mut FrameDesc, entry: EntryName| {
        let target = TargetRef::Frame(frame.targets.len() as u32);
        frame.targets.push(TargetDesc { name: entry.0, format: FORMAT, size: None });
        let mut stage = static_stage.clone();
        stage.entry = entry;
        stage.targets.color = vec![target];
        stage.view = Some(stage_view.clone());
        stage.clear = Some(ClearValues { color: Some([-2.0; 4]), ..ClearValues::default() });
        assert!(stage.depth_read_only);
        frame.stages.push(stage);
        target
    };
    let taps = TAPS.each_ref().map(|tap| add_tap(&mut frame, tap.entry));
    frame.stages.push(StageDesc {
        name: "Ascension character and analytic shadow control",
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![SHADOW_MASK_TARGET], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some([1.0, 0.0, 0.0, 1.0]), ..ClearValues::default() }),
        ..StageDesc::default()
    });
    let forced = add_tap(&mut frame, DIFFUSE);
    let tap_plan = plan_frame(&frame, &instrumented, &visible.visible, &view, &TargetFormats::for_output(gpu, &frame, &targets));
    for (stage, planned) in frame.stages.iter().zip(&tap_plan.stages).skip(static_at + 1) {
        if matches!(stage.kind, StageKind::Clear) {
            continue;
        }
        let [record] = planned.batches.as_slice() else { panic!("expected one draw for {:?}", stage.entry) };
        assert_eq!((record.instance, record.part, record.pass.vertex), (hit.instance, batch.part, batch.pass.vertex));
    }
    render(&frame, &instrumented, &mut caches);
    let tap_depth = read_back_depth(gpu, &targets.depth);
    let position = read_target(&mut caches, &frame, taps[0]);
    let candidates = [TERRAIN, COVERED_TERRAIN].into_iter()
        .chain((339..=357).step_by(3).flat_map(|y| (472..=488).step_by(4).map(move |x| [x, y])));
    let covered: Vec<_> = candidates.filter(|&at| {
        let [_, _, z, covered] = read_vec4(&position, pixel(at) * 16);
        covered == 1.0 && z.to_bits() == depth[pixel(at)].to_bits()
    }).collect();
    assert!(covered.contains(&TERRAIN) && covered.contains(&COVERED_TERRAIN), "both terrain witnesses must match the original opaque depth");
    assert!(covered.len() > 2, "expected an interior terrain patch");
    let read_samples = |caches: &mut ResourceCaches, target| {
        let bytes = read_target(caches, &frame, target);
        covered.iter().map(|&at| read_vec4(&bytes, pixel(at) * 16)).collect::<Vec<_>>()
    };
    let [uvs, colors0, colors1, directions, visibility, sh0, sh1, lobe0, lobe1, normals, analytic, diffuse] =
        taps.map(|target| read_samples(&mut caches, target));
    let forced_diffuse = read_samples(&mut caches, forced);
    let forced_mask = read_target(&mut caches, &frame, SHADOW_MASK_TARGET);
    let mut controls = [0; 7];
    for (i, &at) in covered.iter().enumerate() {
        assert_eq!(tap_depth[pixel(at)].to_bits(), depth[pixel(at)].to_bits(), "unchanged depth at {at:?}");
        let [u, v, _, _] = uvs[i];
        if [TERRAIN, COVERED_TERRAIN].contains(&at) {
            let ray = ray_at(at);
            let picked = pick_in(&loaded.scene, &scene, &[hit.instance], ray.0, ray.1).expect("terrain triangle at the depth witness");
            assert_eq!((picked.origin, picked.part), (ORIGIN, hit.part));
            let cpu_uv = lightmap_uv(&scene, picked, ray);
            for (axis, (gpu_uv, cpu_uv)) in [u, v].into_iter().zip(cpu_uv).enumerate() {
                let texel_delta = (gpu_uv - cpu_uv).abs() * maps[0].size[axis] as f32;
                assert!(texel_delta <= SUBTEXEL_STEP, "{at:?} lightmap UV axis {axis}: {texel_delta} texels apart");
            }
        }
        let [color, direction, mask] = &maps;
        let rgb = [colors0[i], colors1[i]];
        let [x0, y0, x1, y1] = directions[i];
        let [z0, z1, baked, ao] = visibility[i];
        let dirs = [[x0, y0], [x1, y1], [z0, z1]];
        let footprint = [u, v];
        let intensity_samples = [0, 1].map(|layer| color.sample(footprint, layer, 1.0, bc3));
        let direction_samples = [0, 1, 2].map(|layer| direction.sample(footprint, layer, 2.0, |b, t| bc5(b, t, true)));
        let mask_sample = mask.sample(footprint, 0, 1.0, |b, t| bc5(b, t, false));
        for lobe in 0..2 {
            intensity_samples[lobe].check(rgb[lobe], at, "linear BC3 RGB and exponent");
        }
        for layer in 0..3 {
            direction_samples[layer].check(dirs[layer], at, "BC5_SNORM direction");
        }
        mask_sample.check([baked, ao], at, "BC5_UNORM analytic and AO");
        controls[0] += usize::from(!intensity_samples[1].matches(rgb[0]) || !intensity_samples[0].matches(rgb[1]));
        controls[1] += usize::from(direction_samples.iter().zip(dirs).any(|(sample, [x, y])| !sample.matches([y, x])));
        controls[2] += usize::from(dirs.into_iter().enumerate().any(|(layer, actual)| {
            !direction.sample(footprint, layer, 1.0, |b, t| bc5(b, t, false)).matches(actual)
        }));
        controls[3] += usize::from(!mask_sample.matches([ao, baked]));

        // Reuse the verified GPU taps here so BC interpolation error is not
        // multiplied by the HDR exponent or the SH reconstruction.
        let axes = [[z0, x0, y0], [z1, x1, y1]].map(|axis| {
            let [x, y, z] = axis;
            [x, y, z, (1.0 - dot(axis, axis)).sqrt()]
        });
        close(sh0[i], axes[0], at, "direct linear SH");
        close(sh1[i], axes[1], at, "indirect linear SH");
        let colors: [[f32; 3]; 2] = std::array::from_fn(|layer| {
            let scale = gains[layer] * (512.0 * 512.0_f32.powf(-rgb[layer][3]) - 1.0) / 511.0;
            xyz(rgb[layer]).map(|c| c * scale)
        });
        let normal = world_normal(&view, packed_rgb10a2(&gbuffer, at));
        let saved = (baked * (1.0 + sharpening) - sharpening * 0.5).clamp(0.0, 1.0);
        close(normals[i], [normal[0], normal[1], normal[2], saved], at, "deferred normal and sharpened baked sun");
        let [_, green, blue, _] = packed_rgb10a2(&shadow, at);
        let sun_scalar = saved * blue;
        let [[r0, g0, b0], [r1, g1, b1]] = colors;
        close(lobe0[i], [r0, g0, b0, sun_scalar], at, "direct color and masked sun");
        close(lobe1[i], [r1, g1, b1, ao], at, "indirect color and AO");

        let ndotl = dot(normal, sun).clamp(0.0, 1.0);
        let [r, g, b] = intensity.map(|c| c * sun_scalar * ao);
        close(analytic[i], [r, g, b, ndotl], at, "analytic radiance and actual Lambert N dot L");
        let pi = std::f32::consts::PI;
        let factor = |[x, y, z, dc]: [f32; 4]| {
            (dot([x, y, z], normal) / (3.0 * pi).sqrt() + dc / (2.0 * pi.sqrt())).clamp(0.0, 1.0)
        };
        let [direct, indirect] = axes.map(factor);
        let expected = |character: f32, masked: f32, lambert: f32| {
            let character = character.clamp(0.0, 1.0);
            let direct_weight = character + (1.0 - character) * saved;
            let rgb: [f32; 3] = std::array::from_fn(|c| {
                colors[0][c] * direct * direct_weight + colors[1][c] * indirect + intensity[c] * masked * ao * lambert / pi
            });
            [rgb[0], rgb[1], rgb[2], 1.0]
        };
        close(diffuse[i], expected(green + minimum, sun_scalar, ndotl), at, "native final diffuse");
        assert_eq!(packed_rgb10a2(&forced_mask, at), [1.0, 0.0, 0.0, 1.0]);
        close(forced_diffuse[i], expected(minimum, 0.0, ndotl), at, "character shadow floor and independent analytic suppression");
        controls[4] += usize::from(!near(diffuse[i], expected(green + minimum, sun_scalar, 1.0)));
        controls[5] += usize::from(!near(forced_diffuse[i], expected(0.0, 0.0, ndotl)));
        controls[6] += usize::from(!near(forced_diffuse[i], expected(minimum, saved, ndotl)));
    }
    for (name, count) in ["reversed BC3 slices", "swapped BC5 channels", "UNORM interpretation of signed direction",
        "swapped analytic and AO", "constant N dot L", "missing character shadow floor", "ignored analytic shadow mask"].into_iter().zip(controls)
    {
        assert!(count > 0, "the depth-matched samples must reject {name}");
        eprintln!("Ascension A: rejected {name} at {count}/{} terrain pixels", covered.len());
    }
}

fn xyz([x, y, z, _]: [f32; 4]) -> [f32; 3] { [x, y, z] }

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a.into_iter().zip(b).map(|(a, b)| a * b).sum() }

fn read_vec4(bytes: &[u8], offset: usize) -> [f32; 4] {
    std::array::from_fn(|c| f32::from_le_bytes(bytes[offset + 4 * c..offset + 4 * c + 4].try_into().unwrap()))
}

/// DX11 `DecodeWorldspaceNormal` in core/core_functions.fxh. Use the stored
/// G-buffer codes and the view's orthonormal basis, not the fragment's normal.
fn world_normal(view: &View, packed: [f32; 4]) -> [f32; 3] {
    let [x, y, _, _] = packed.map(|c| c - 512.0 / 1023.0);
    let length_sq = x * x + y * y;
    let scale = (16.0 - 64.0 * length_sq).max(0.0).sqrt();
    let local = [x * scale, y * scale, 1.0 - 8.0 * length_sq];
    std::array::from_fn(|c| dot(local, [view.view[c][0], view.view[c][1], view.view[c][2]]))
}

fn near(actual: [f32; 4], expected: [f32; 4]) -> bool {
    // The taps store f32. Allow the rounding budget of the short f32 chains
    // (dot, sqrt/pow, multiply/add, and differently contracted FMAs), scaled
    // by the result with a unit floor for cancellation near zero.
    actual.into_iter().zip(expected).all(|(a, b)| (a - b).abs() <= 32.0 * f32::EPSILON * b.abs().max(1.0))
}

fn close(actual: [f32; 4], expected: [f32; 4], at: [u32; 2], what: &str) {
    assert!(near(actual, expected), "{at:?} {what}: GPU {actual:?}, kit math {expected:?}");
}

/// Raw loose-kit levels. All three maps have one mip and 16 bytes per 4x4
/// block; no production texture decode or upload participates in this oracle.
struct Blocks {
    size: [u32; 2],
    bytes: Vec<u8>,
}

impl Blocks {
    fn read(tag: &blam_tags::TagFile, format: BitmapFormat, layers: u32) -> Self {
        let bitmap = Bitmap::new(tag).unwrap();
        let image = bitmap.image(0).unwrap();
        assert_eq!(image.format().unwrap(), format);
        assert_eq!(image.curve(), BitmapCurve::Linear);
        assert_eq!(image.mipmap_levels(), 1);
        assert_eq!(image.layer_count(), layers);
        let size = [image.width(), image.height()];
        assert_eq!(size, [1792; 2]);
        let bytes = image.pixel_bytes().unwrap().to_vec();
        assert_eq!(bytes.len(), (size[0] * size[1] * layers) as usize);
        Self { size, bytes }
    }

    fn sample<const N: usize>(
        &self, uv: [f32; 2], layer: usize, span: f32, decode: impl Fn(&[u8], usize) -> [f32; N],
    ) -> Sample<N> {
        let [width, height] = self.size.map(|n| n as usize);
        let texel = std::array::from_fn::<_, 2, _>(|axis| f64::from(uv[axis]) * f64::from(self.size[axis]) - 0.5);
        let [x, y] = texel.map(|p| p.floor() as i32);
        let [s, t] = texel.map(|p| (p - p.floor()) as f32);
        let fetch = |x: i32, y: i32| {
            let x = x.clamp(0, width as i32 - 1) as usize;
            let y = y.clamp(0, height as i32 - 1) as usize;
            let start = layer * width * height + ((y / 4) * (width / 4) + x / 4) * 16;
            decode(&self.bytes[start..start + 16], y % 4 * 4 + x % 4)
        };
        let [a, b, c, d] = [fetch(x, y), fetch(x + 1, y), fetch(x, y + 1), fetch(x + 1, y + 1)];
        let value = std::array::from_fn(|i| mix(mix(a[i], b[i], s), mix(c[i], d[i], s), t));
        // One code for expanding a BC endpoint to eight bits and one for
        // palette interpolation. Bound subtexel quantization independently:
        // bilinear changes by at most the channel span per texel along each
        // axis, with an 8-bit fraction (D3D11 minimum).
        let code_range = if span == 2.0 { 127.0 } else { 255.0 };
        let error = 2.0 / code_range + 2.0 * span * SUBTEXEL_STEP;
        Sample { value, error }
    }
}

struct Sample<const N: usize> {
    value: [f32; N],
    error: f32,
}

impl<const N: usize> Sample<N> {
    fn matches(&self, actual: [f32; N]) -> bool {
        self.value.into_iter().zip(actual).all(|(a, b)| (a - b).abs() <= self.error)
    }

    fn check(&self, actual: [f32; N], at: [u32; 2], what: &str) {
        assert!(self.matches(actual), "{at:?} {what}: GPU {actual:?}, raw kit {:?} ± {}", self.value, self.error);
    }
}

fn mix(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }

fn bc4(block: &[u8], texel: usize, signed: bool) -> f32 {
    let endpoint = |byte: u8| if signed { (f32::from(byte as i8) / 127.0).max(-1.0) } else { f32::from(byte) / 255.0 };
    let (a, b) = (endpoint(block[0]), endpoint(block[1]));
    let index = (u64::from_le_bytes(block[..8].try_into().unwrap()) >> (16 + 3 * texel) & 7) as u8;
    match index {
        0 => a,
        1 => b,
        i if a > b => mix(a, b, f32::from(i - 1) / 7.0),
        6 => if signed { -1.0 } else { 0.0 },
        7 => 1.0,
        i => mix(a, b, f32::from(i - 1) / 5.0),
    }
}

fn bc5(block: &[u8], texel: usize, signed: bool) -> [f32; 2] {
    [bc4(block, texel, signed), bc4(&block[8..], texel, signed)]
}

fn bc3(block: &[u8], texel: usize) -> [f32; 4] {
    let endpoint = |at: usize| {
        let value = u16::from_le_bytes([block[at], block[at + 1]]);
        [f32::from(value >> 11) / 31.0, f32::from((value >> 5) & 63) / 63.0, f32::from(value & 31) / 31.0]
    };
    let (a, b) = (endpoint(8), endpoint(10));
    let index = u32::from_le_bytes(block[12..16].try_into().unwrap()) >> (2 * texel) & 3;
    // BC3 always uses four opaque RGB palette entries, regardless of
    // endpoint order. Alpha has its own independent BC4 palette.
    let weight = [0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0][index as usize];
    let [r, g, b] = std::array::from_fn(|c| mix(a[c], b[c], weight));
    [r, g, b, bc4(block, texel, false)]
}

struct TerrainTaps {
    inner: Arc<dyn MaterialPasses>,
    stages: Vec<(EntryName, ShaderStage)>,
    vertex: Option<(EntryName, ShaderStage)>,
}

impl TerrainTaps {
    fn original_entry(&self, entry: EntryName) -> EntryName {
        if self.stages.iter().any(|(name, _)| *name == entry) { STATIC_LIGHTING } else { entry }
    }
}

impl MaterialPasses for TerrainTaps {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let mut pass = self.inner.pass(self.original_entry(entry), vertex)?;
        if let Some((_, stage)) = self.stages.iter().find(|(name, _)| *name == entry) {
            pass.fragment = Some(stage.id());
        }
        if let Some((name, stage)) = &self.vertex && *name == entry {
            pass.vertex = stage.id();
        }
        Some(pass)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().chain(&self.vertex).find(|(_, stage)| stage.id() == id).map(|(_, stage)| stage.clone()).or_else(|| self.inner.stage(id))
    }

    fn merges_instances(&self, entry: EntryName) -> bool { self.inner.merges_instances(self.original_entry(entry)) }
    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> { self.inner.draw_block(self.original_entry(entry), draw) }
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> { self.inner.draw_textures(self.original_entry(entry), draw) }
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> { self.inner.draw_uniforms(self.original_entry(entry), draw) }
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> { self.inner.draw_storage(self.original_entry(entry), draw) }
}

fn instrument(stage: &ShaderStage, tap: &Tap) -> ShaderStage {
    let StageSource::Glsl { source, fragment: true } = &stage.source else { panic!("translated terrain fragment") };
    let function = format!("_{}(", tap.function);
    let header = source.lines().find(|line| line.contains(&function) && line.ends_with(") {")).expect("translated kit function");
    let start = source.find(header).unwrap();
    let body_at = start + header.len() + 1;
    let body_len = source[body_at..].char_indices().scan(1, |depth, (at, c)| {
        *depth += i32::from(c == '{') - i32::from(c == '}');
        Some((at, *depth))
    }).find_map(|(at, depth)| (depth == 0).then_some(at)).unwrap();
    let mark = source[body_at..body_at + body_len].lines().find(|line| line.starts_with(tap.before)).expect("tap statement");
    let at = body_at + source[body_at..].find(mark).unwrap();
    let main_at = source.find("void main() {").unwrap();
    let output = source[main_at..].lines().find(|line| line.trim_start().starts_with("o_target0 = ")).unwrap();
    let condition = if tap.function == "calc_diffuse_lambert_inner_loop" { "if (l_index == 0) " } else { "" };
    let text = format!(
        "{}vec4 ascension_tap;\n{}{condition}ascension_tap = {};\n{}{}",
        &source[..start], &source[start..at], tap.value, &source[at..main_at],
        source[main_at..].replacen(output, "    o_target0 = ascension_tap;", 1),
    );
    ShaderStage { source: StageSource::Glsl { source: text.into(), fragment: true }, ..stage.clone() }
}
