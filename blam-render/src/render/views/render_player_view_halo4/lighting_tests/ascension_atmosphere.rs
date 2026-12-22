//! Explicit 128/4 on Ascension's matched view. Use the generated fog table
//! as input, and check the screen apply separately from later sky/patchy fog.

use super::*;
use blam_sim::render::render_view::View;
use blam_sim::sky_atm::atmosphere_fog_halo4::{
    Halo4AtmosphereFlags, halo4_atmosphere_blend, halo4_atmosphere_fog_postprocess, halo4_atmosphere_fog_read,
    halo4_fog_function_tables, halo4_screen_fog_constants,
};
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::math::floating_point_tools::f32_to_half;
use crate::rasterizer::{SamplerState, read_back_hdr};
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey};
use crate::render::views::render_player_view_halo4::FOG_TABLE_TARGET;
use crate::sky_atm::atmosphere_fog_halo4::{FOG_APPLY, FOG_TABLE_MIXED_FUNCTIONS};
use wgpu::TextureFormat::{Rg11b10Ufloat, Rgba16Float, Rgba32Float};

const EXTENT: [u32; 2] = [1594, 1022];
const TABLE: [u32; 2] = [256; 2];
const FILTER_TAPS: usize = 25;
const COORDINATES: usize = 4;
const POINTS: [([u32; 2], &str); 4] = [
    ([1460, 760], "right cliff"),
    ([600, 950], "under bridge"),
    ([302, 56], "sky"),
    ([1049, 583], "shade"),
];

#[test]
#[ignore = "requires the H2AMP kit and a GPU; checks explicit 128/4 in the matched Ascension view"]
fn ascension_matched_screen_atmosphere_matches_kit_apply() {
    let game = GameId::Halo2Amp;
    let tags = kit_tags(game);
    let file = tags.join("levels/sway/ca_ascension/ca_ascension.scenario");
    if !file.is_file() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &file);
        return;
    }
    let Some(gpu) = crate::harness::device::gpu_for("ascension_matched_screen_atmosphere_matches_kit_apply") else { return };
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
    let rasterizer = loaded.source.tags().read_tag("rasterizer_globals", r"globals\rasterizer_globals").unwrap();
    let explicit = &elements(rasterizer.root(), "explicit shaders")[128];
    for field in ["explicit vertex shader", "explicit pixel shader"] {
        assert!(explicit.read_tag_ref_path(field).unwrap().ends_with(r"postprocess\screen_atmospheric_fog"), "{field}");
    }
    let fog_tag = loaded.source.tags().read_tag("atmosphere_fog", r"levels\sway\ca_ascension\post_fx\ca_ascension_fog").unwrap();
    let mut authored = halo4_atmosphere_fog_read(fog_tag.root());
    assert_eq!(authored.flags, Halo4AtmosphereFlags {
        sky: true,
        ground: true,
        patchy: true,
        sky_height_camera_relative: true,
        ground_height_camera_relative: true,
        ..Default::default()
    });
    assert!(authored.sky_function.is_some() && authored.ground_function.is_none());
    let mut camera = loaded.start_camera();
    camera.position = engine_point([-32.08, 8.86, 8.47]);
    (camera.yaw, camera.pitch) = (-0.28889, -0.23575);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), EXTENT[0] as f32 / EXTENT[1] as f32);
    let layers = LevelLayers::ALL_ON;
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, EXTENT, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, EXTENT, LevelMoment::still(0.0));
    let view = camera.view(EXTENT);
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let table_at = frame.stages.iter().position(|stage| stage.name == "fog table").expect("screen atmosphere table");
    let apply_at = frame.stages.iter().position(|stage| stage.name == "screen fog").expect("screen atmosphere apply");
    assert_eq!(table_at + 1, apply_at);
    assert_eq!(frame.stages[table_at].targets.color, [FOG_TABLE_TARGET]);
    assert_eq!(frame.stages[table_at].entry, FOG_TABLE_MIXED_FUNCTIONS, "128/2: mixed, with function tables");
    assert_eq!(frame.stages[apply_at].entry, FOG_APPLY, "128/4 is the unlit apply, unlike 128/5");
    assert!(frame.stages[apply_at].view.as_ref().unwrap().viewport.is_none(), "128/4 covers the full-size scene target");
    frame.stages.truncate(apply_at + 1);
    let mut before = frame.clone();
    before.stages.truncate(apply_at);

    let rgba = SceneTargets::new(gpu, EXTENT);
    let plan = plan_frame(&frame, &scene, &visible.visible, &view, &TargetFormats::for_output(gpu, &frame, &rgba));
    let draw = |at: usize| {
        let [batch] = plan.stages[at].batches.as_slice() else { panic!("expected one fog-quad draw at stage {at}") };
        let stage = &frame.stages[at];
        let context = DrawContext {
            stage: stage.name, view: &stage.view.as_ref().unwrap().view, scene: &scene,
            instance: batch.instance, instances: std::slice::from_ref(&batch.instance),
            mesh: batch.mesh, part: batch.part, pass: &batch.pass,
        };
        (batch, context, &scene.materials[batch.material.0 as usize].passes)
    };
    let (fog_batch, fog_draw, fog_material) = draw(apply_at);
    let (table_batch, table_draw, table_material) = draw(table_at);
    let fog_bytes = fog_material.draw_uniforms(FOG_APPLY, &fog_draw);
    let table_bytes = table_material.draw_uniforms(frame.stages[table_at].entry, &table_draw);
    let fog_interface = fog_batch.pass.interface.as_ref().unwrap();
    let table_interface = table_batch.pass.interface.as_ref().unwrap();
    assert_eq!(fog_draw.view.size, EXTENT);
    let inputs = FogInput { lut: [0, 1, 2].map(|i| uniform(fog_interface, &fog_bytes, &format!("s_atmosphere_constant_{i}"))) };
    let [exposure, _, unscaled_exposure, alpha_exposure] = uniform(fog_interface, &fog_bytes, "ps_view_exposure").map(f64::from);
    assert_eq!(alpha_exposure, 1.0);
    assert_eq!(exposure * 8.0, unscaled_exposure, "128/4 scales inscatter into the HDR target's units");
    // 128/2 generates height as pow(row1.x * v, row1.y) + row0.z
    // and distance as u² * row0.x. Only 128/4 uses row2.zw to
    // map world height back into the table. Neither uses row3.
    for (i, row) in inputs.lut[..2].iter().enumerate() {
        assert_eq!(*row, uniform(table_interface, &table_bytes, &format!("s_atmosphere_constant_{i}")), "table and apply LUT row {i}");
    }
    let holds = |interface: &blam_shade::interface::WgpuInterface, name: &str| {
        interface.block.as_ref().unwrap().members.iter().any(|member| member.name == name)
    };
    assert!(!holds(table_interface, "s_atmosphere_constant_2"), "128/2 never computes the lookup coordinate");
    for interface in [table_interface, fog_interface] {
        assert!(!holds(interface, "s_atmosphere_constant_3"), "neither shader reads the linear y-map coefficients");
    }
    assert_eq!(inputs.lut[0][..2], [250.0, 1.0 / 250.0]);
    verify_inverse(fog_interface, &fog_bytes, fog_draw.view);
    let bias = uniform(table_interface, &table_bytes, "s_atmosphere_constant_5")[3];
    assert_eq!(authored.distance_bias, -3.0);
    assert_eq!(bias, authored.distance_bias, "Ascension's active atmospheric distance bias");

    // Verify the actual draw blocks from the kit tag and matched camera.
    // The GPU oracle below still uses the read-back table and the apply's
    // uploaded coefficients (including row2.zw), never these CPU inputs.
    halo4_atmosphere_fog_postprocess(&mut authored);
    let settings = [(&authored, 1.0)];
    let camera_z = view.position[2];
    let blend = halo4_atmosphere_blend(&settings, camera_z, None);
    let expected = halo4_screen_fog_constants(&blend, camera_z);
    eprintln!("Ascension 128/2 eye {camera_z}, LUT {:?}, layers {:?}", expected.lut, expected.layers);
    assert_eq!(expected.fog_type, 2);
    assert_eq!(inputs.lut.as_slice(), &expected.lut[..3]);
    for i in 4..=6 {
        let name = format!("s_atmosphere_constant_{i}");
        if holds(fog_interface, &name) {
            assert_eq!(uniform(fog_interface, &fog_bytes, &name), [0.0; 4], "128/4 has no fog light");
        }
    }
    for (i, &row) in expected.layers[..2].iter().flatten().enumerate() {
        assert_eq!(uniform(table_interface, &table_bytes, &format!("s_atmosphere_constant_{}", i + 4)), row, "128/2 layer row {i}");
    }
    let functions = halo4_fog_function_tables(&settings, &blend).expect("Ascension's blended sky and ground functions");
    for (name, values) in [("atmosphereSkyFunction", functions.sky), ("atmosphereGroundFunction", functions.ground)] {
        let member = table_interface.block.as_ref().unwrap().members.iter().find(|member| member.name == name)
            .unwrap_or_else(|| panic!("128/2 function array {name}"));
        assert_eq!((member.ty, member.count), (blam_shade::interface::ValueType::Vec4, 64));
        for (i, expected) in values.into_iter().enumerate() {
            let offset = member.offset as usize + i / 4 * member.stride as usize + i % 4 * 4;
            let actual = f32::from_le_bytes(table_bytes[offset..offset + 4].try_into().unwrap());
            assert_eq!(actual, expected, "128/2 {name} tap {i}");
        }
    }
    assert_eq!(view.projection[2][2], 0.0, "the matched camera uses reversed infinite depth");
    assert_eq!(view.projection[2][3], -1.0);
    assert_eq!(view.projection[3][3], 0.0);
    let corner = eye_ray(&view, [1.0, 1.0]);
    let near_depth = f64::from(view.projection[3][2]) * norm(corner) / f64::from(-bias);
    let submitted_depth = uniform(fog_interface, &fog_bytes, "vs_near_fog_projected_depth");
    // The corner ray has two additions/divisions, a three-term length and
    // projection. Bound the f32 arithmetic, not a screen-space distance.
    for z in submitted_depth {
        assert!((f64::from(z) - near_depth).abs() <= near_depth * 12.0 * f64::from(f32::EPSILON), "near fog corner: GPU {z}, CPU {near_depth}");
    }
    assert_eq!(frame.stages[apply_at].targets.depth, Some(TargetRef::Depth));
    assert!(frame.stages[apply_at].depth_read_only);
    assert_eq!(fog_batch.pass.state.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
    let mut bindings: Vec<_> = fog_interface.textures.iter().collect();
    bindings.sort_by_key(|binding| binding.binding);
    let bound = fog_material.draw_textures(FOG_APPLY, &fog_draw);
    // Wgpu's nonfiltering bind group is still used for depth. Explicit 128/4
    // emulates MCC's selector 2 in the shader, without a filtering sampler.
    for (name, target, sampler) in [
        ("ps_depth_sampler", TargetRef::Depth, SamplerState::point_clamp()),
        ("ps_atmosphere_fog_table", FOG_TABLE_TARGET, BILINEAR_CLAMP),
    ] {
        let i = bindings.iter().position(|b| b.name.starts_with(name)).unwrap();
        assert_eq!((bound[i].frame_target(), bound[i].sampler), (Some(target), sampler));
    }
    for (name, expected) in [("s_atmosphere_fog_enable", 1), ("s_atmosphere_fog_light_enable", 0)] {
        // The permutation can omit a declaration it has folded away.
        if let Some(flag) = fog_interface.block.as_ref().unwrap().members.iter().find(|member| member.name == name) {
            let offset = flag.offset as usize;
            assert_eq!(u32::from_le_bytes(fog_bytes[offset..offset + 4].try_into().unwrap()), expected, "{name}");
        }
    }

    // Draw exactly the same apply once more, without blending, into f32.
    // This exposes the shader's inscatter and extinction without trying to
    // divide them back out of the quantized real HDR blend.
    let probe = TargetRef::Frame(frame.targets.len() as u32);
    frame.targets.push(TargetDesc { name: "128/4 source", format: Rgba32Float, size: None });
    let mut source = frame.stages[apply_at].clone();
    let mut state = fog_batch.pass.state.clone();
    state.blend = [BlendKey::NONE; 4];
    state.write_mask = [wgpu::ColorWrites::ALL.bits() as u8; 4];
    source.state_override = Some(state);
    source.targets.color = vec![probe];
    source.clear = Some(ClearValues { color: Some([-1.0; 4]), ..Default::default() });
    frame.stages.push(source);

    let render = |frame: &FrameDesc, targets: &SceneTargets, caches: &mut ResourceCaches| {
        let stats = draw_until_ready(gpu, frame, &scene, &visible.visible, caches, &view, targets);
        assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0
            && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
    };
    let mut formats = vec![rgba];
    if gpu.packed_hdr_targets() {
        formats.push(SceneTargets::new_with_hdr(gpu, EXTENT, Rg11b10Ufloat));
    }
    let mut source_reference: Option<(Vec<u16>, Vec<f32>)> = None;
    for targets in &formats {
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        render(&before, targets, &mut caches);
        let pre = read_back_hdr(gpu, &targets.hdr);
        let depth = read_back_depth(gpu, &targets.depth);
        render(&frame, targets, &mut caches);
        let post = read_back_hdr(gpu, &targets.hdr);
        let post_depth = read_back_depth(gpu, &targets.depth);
        let get_target = |reference, caches: &mut ResourceCaches| {
            let TargetRef::Frame(i) = reference else { unreachable!() };
            let (format, size, ordinal) = frame.targets_for_output(gpu, targets)[i as usize];
            caches.meshes.frame.target_nth(gpu, format, size, ordinal)
        };
        let fog_table = get_target(FOG_TABLE_TARGET, &mut caches);
        assert_eq!(fog_table.format, Rgba16Float);
        assert_eq!([fog_table.texture.width(), fog_table.texture.height()], TABLE);
        let lut = read_back_rgba16f(gpu, &fog_table);
        let texel = |[x, y]: [u32; 2]| {
            let rgba = lut.as_chunks::<4>().0[(y * TABLE[0] + x) as usize].map(half_to_f32);
            assert!(rgba.iter().all(|v| (0.0..=1.0).contains(v)), "sampled LUT texel ({x}, {y}): {rgba:?}");
            rgba
        };
        // AtmosphericFogTexVS and compute_scattering_mixed. The camera
        // sits below the ground base. Even the highest generated sample
        // (including the shader's top bias) lies below the ground top.
        // Thus the solo span is empty, the mixed span fills the ray and
        // saturate((ground_top - bottom) / ground_height) is always one.
        let [[sky, sky_shape], [ground, ground_shape], _] = expected.layers;
        let top = ground_shape[0] + ground_shape[1];
        let coord = |i: u32| 0.5 / 256.0 + (i as f32 + 0.5) * (255.0 / 65536.0);
        let height = |y| (inputs.lut[1][0] * coord(y)).powf(inputs.lut[1][1]) + inputs.lut[0][2];
        assert!(camera_z < ground_shape[1] && ground_shape[0] > 0.0);
        assert!(height(0) < camera_z && height(255) > camera_z && height(255) + 0.001 < top);
        let rows = lut.as_chunks::<1024>().0;
        assert_eq!(rows.len(), 256);
        assert!(rows.iter().all(|row| row == &rows[0]), "Ascension: every height has the same mixed span");
        eprintln!("128/2: 256 identical rows; heights {}..{}, ground top {top}", height(0), height(255));
        // Independently reconstruct the columns used by the bridge, cliff
        // and sky. None reaches the end of either 256-sample function.
        for x in [88, 110, 156] {
            let distance = coord(x) * coord(x) * inputs.lut[0][0] + bias;
            let sample = |table: &[f32; 256], end: f32| {
                let index = 255.0 * (distance / end);
                let i = index as usize;
                table[i] + (table[i + 1] - table[i]) * index.fract()
            };
            let extinction = sample(&functions.sky, sky_shape[2]) * sample(&functions.ground, ground_shape[2]);
            let mut predicted = [extinction; 4];
            for c in 0..3 {
                let colour = (ground[c] * ground[3] + sky[c] * sky[3]) / (ground[3] + sky[3]);
                predicted[c] = (colour * (1.0 - extinction)).sqrt();
            }
            let actual = texel([x, 255]);
            eprintln!("128/2 x {x}: mixed prediction {predicted:?}, GPU {actual:?}");
            for (value, stored) in predicted.into_iter().zip(actual) {
                let [lo, hi] = store_bracket(f64::from(value), 1);
                assert!((lo..=hi).contains(&f32_to_half(stored)), "column {x}: {value} -> {stored}");
            }
        }
        // Column zero's biased travel distance clamps to zero in 128/2.
        // Both authored rows then have extinction 1 and zero inscatter.
        for y in 0..TABLE[1] {
            assert_eq!(texel([0, y]), [0.0, 0.0, 0.0, 1.0], "128/2 near edge, row {y}");
        }
        let source_tex = get_target(probe, &mut caches);
        let probe_bytes = read_back(gpu, &source_tex.texture, wgpu::TextureAspect::All, 0, 0).unwrap();
        if let Some((first_lut, first_depth)) = &source_reference {
            assert!(&lut == first_lut, "scene color format must not change the atmosphere LUT");
            for (at, _) in POINTS {
                let p = screen_index(at);
                assert_eq!(depth[p].to_bits(), first_depth[p].to_bits(), "format control depth at {at:?}");
            }
        }

        let mut queries = Vec::new();
        let mut accepted_pixels = Vec::new();
        let extra = (80..EXTENT[1] - 80).step_by(137)
            .flat_map(|y| (80..EXTENT[0] - 80).step_by(193).map(move |x| ([x, y], "")));
        for (at, label) in POINTS.into_iter().chain(extra) {
            let p = screen_index(at);
            let z = depth[p];
            let depth_matched = z > 0.0 && z.is_finite() && z.to_bits() == post_depth[p].to_bits();
            if !label.is_empty() {
                assert!(depth_matched, "{label} {at:?}: expected finite non-clear matched depth, before {z}, after {}", post_depth[p]);
            }
            if !depth_matched {
                continue;
            }
            // Test against the submitted f32 cutoff (checked independently
            // above), including equality, as the reversed-depth draw does.
            let accepted = z <= submitted_depth[0];
            if !accepted {
                assert_eq!(rgba32(&probe_bytes, p), [-1.0; 4], "near geometry at {at:?} must fail 128/4 depth");
                assert_eq!(post.as_chunks::<4>().0[p], pre.as_chunks::<4>().0[p], "a rejected draw must leave its destination alone");
                continue;
            }
            let clip = [2.0 * (f64::from(at[0]) + 0.5) / f64::from(EXTENT[0]) - 1.0,
                1.0 - 2.0 * (f64::from(at[1]) + 0.5) / f64::from(EXTENT[1])];
            let delta = world_offset(&view, clip, z);
            let pos = inputs.texel_position(view.position[2], delta);
            let mirrored = inputs.texel_position(view.position[2], world_offset(&view, [clip[0], -clip[1]], z));
            let flipped_table = [pos[0], (TABLE[1] - 1) as f32 - pos[1]];
            let half_pixel = pos.map(|value| value + 0.5);
            let first_query = queries.len();
            for position in [pos, mirrored, flipped_table, half_pixel] {
                queries.extend(filter_coordinates(position));
            }
            accepted_pixels.push((at, label, delta, pos, first_query));
        }
        // The right cliff's V is far beyond the last row (about 2624 in
        // texel-center coordinates), while U is fractional and in range.
        // Measure unclamped and explicitly clamped V on the same GPU.
        let cliff = accepted_pixels.iter().find(|(_, label, _, _, _)| *label == "right cliff").expect("right cliff is fogged");
        let cliff_pos = cliff.3;
        let last_row = (TABLE[1] - 1) as f32;
        assert!((0.0..(TABLE[0] - 1) as f32).contains(&cliff_pos[0]) && cliff_pos[1] > last_row);
        let cliff_texel = [cliff_pos[0].floor(), last_row];
        queries.extend([normalized_uv(cliff_pos), normalized_uv([cliff_pos[0], last_row]), normalized_uv(cliff_texel)]);
        let filtered = measure_filter(gpu, &fog_table, &queries);
        let [unclamped, clamped, center] = &filtered[filtered.len() - 3..] else { unreachable!() };
        assert_eq!(unclamped, clamped, "the fractional cliff tap clamps to the LUT's last row");
        assert_eq!(*center, texel(cliff_texel.map(|axis| axis as u32)), "the sampler's exact center agrees with texture readback");

        let mut rejected = [0; 5];
        let mut changed = 0;
        for (at, label, delta, pos, first_query) in accepted_pixels {
            let p = screen_index(at);
            let z = depth[p];
            let src = rgba32(&probe_bytes, p);
            let pre_bits = pre.as_chunks::<4>().0[p];
            let post_bits = post.as_chunks::<4>().0[p];
            let bounds: [[[f32; 4]; 2]; COORDINATES] = std::array::from_fn(|i| {
                let first = first_query + i * FILTER_TAPS;
                filter_bounds(&filtered[first..first + FILTER_TAPS])
            });
            let [low, high] = bounds[0].map(|rgba| fog_source(rgba, exposure, true));
            assert!(contains(low, high, src), "{label} {at:?} ({:?}): depth {z}, LUT position {pos:?}, independently filtered source {low:?}..={high:?}, GPU apply {src:?}", targets.hdr.format);
            assert_eq!(post_bits[3], pre_bits[3], "128/4 leaves destination alpha unchanged");
            let dst = pre_bits.map(half_to_f32);
            for c in 0..3 {
                // ONE * inscatter + SRC_ALPHA * destination. Verify the
                // blend against the checked f32 source and the real pre-HDR
                // store, allowing its hardware attachment conversion only.
                let expected = f64::from(src[c]) + f64::from(src[3]) * f64::from(dst[c]);
                let step = if targets.hdr.format == Rg11b10Ufloat { [16, 16, 32][c] } else { 1 };
                let roundoff = 2.0 * f64::from(f32::EPSILON) * expected;
                let lower = store_bracket((expected - roundoff).max(0.0), step)[0];
                let upper = store_bracket(expected + roundoff, step)[1];
                assert!((lower..=upper).contains(&post_bits[c]), "{label} {at:?} ({:?}) lane {c}: before {}, source {src:?}, expected {expected}, after {}", targets.hdr.format, dst[c], half_to_f32(post_bits[c]));
            }
            changed += usize::from(pre_bits[..3] != post_bits[..3]);
            for (count, wrong) in rejected.iter_mut().zip(bounds[1..].iter()) {
                let [lo, hi] = wrong.map(|rgba| fog_source(rgba, exposure, true));
                *count += usize::from(!contains(lo, hi, src));
            }
            let [lo, hi] = bounds[0].map(|rgba| fog_source(rgba, exposure, false));
            rejected[3] += usize::from(!contains(lo, hi, src));
            let [lo, hi] = bounds[0].map(|rgba| fog_source(rgba, unscaled_exposure, true));
            rejected[4] += usize::from(!contains(lo, hi, src));
            if !label.is_empty() {
                eprintln!("{label} {at:?} {:?}: depth {z}, horizontal distance {}, height {}, LUT texels {pos:?}, before {dst:?}, source {src:?}, after {:?}",
                    targets.hdr.format, delta[0].hypot(delta[1]), f64::from(view.position[2]) + delta[2], post_bits.map(half_to_f32));
            }
        }
        assert!(changed > 0, "the matched fixture must show an atmospheric RGB contribution");
        // The authored table can return identical values at opposite edges.
        // Leave a known colour in just its last row, then run the real apply
        // again. The cliff must sample that row and reject the first one.
        let mut asymmetric = frame.clone();
        let marker = [1.0, 0.0, 1.0, 0.5];
        asymmetric.stages[table_at].clear = Some(ClearValues { color: Some(marker), ..Default::default() });
        asymmetric.stages[table_at].scissor = Some([0, 0, TABLE[0], TABLE[1] - 1]);
        render(&asymmetric, targets, &mut caches);
        let marked = read_back_rgba16f(gpu, &get_target(FOG_TABLE_TARGET, &mut caches));
        let split = marked.len() - 4 * TABLE[0] as usize;
        assert!(marked[..split] == lut[..split]);
        assert!(marked[split..].as_chunks::<4>().0.iter().all(|pixel| *pixel == marker.map(|v| f32_to_half(v as f32))));
        let result = read_back(gpu, &get_target(probe, &mut caches).texture, wgpu::TextureAspect::All, 0, 0).unwrap();
        let observed = rgba32(&result, screen_index(POINTS[0].0));
        let expected = fog_source(marker.map(|v| v as f32), exposure, true);
        assert!(contains(expected, expected, observed), "marked cliff: {observed:?}");
        assert_ne!(observed, rgba32(&probe_bytes, screen_index(POINTS[0].0)));
        let inverted = filter_coordinates([cliff_pos[0], last_row - cliff_pos[1]]);
        let [lo, hi] = filter_bounds(&measure_filter(gpu, &fog_table, &inverted)).map(|rgba| fog_source(rgba, exposure, true));
        assert!(!contains(lo, hi, observed));
        rejected[1] += 1;
        for (name, count) in ["mirrored screen ray", "inverted table rows", "extra half-texel offset", "omitted LUT squaring", "unscaled exposure (ps_view_exposure.z)"].into_iter().zip(rejected) {
            assert!(count > 0, "no witness rejected {name}");
            eprintln!("{:?}: {count} screen atmosphere samples reject {name}", targets.hdr.format);
        }
        if source_reference.is_none() {
            source_reference = Some((lut, depth));
        }
    }
}

fn uniform(interface: &blam_shade::interface::WgpuInterface, bytes: &[u8], name: &str) -> [f32; 4] {
    let member = interface.block.as_ref().unwrap().members.iter().find(|member| member.name == name)
        .unwrap_or_else(|| panic!("128 uniform {name}"));
    let offset = member.offset as usize;
    std::array::from_fn(|c| f32::from_le_bytes(bytes[offset + 4 * c..offset + 4 * c + 4].try_into().unwrap()))
}

fn verify_inverse(interface: &blam_shade::interface::WgpuInterface, bytes: &[u8], view: &View) {
    let member = interface.block.as_ref().unwrap().members.iter().find(|member| member.name == "ps_view_transform_inverse")
        .expect("explicit 128/4 uploads the inverse view projection (MCC 0x690000)");
    assert_eq!(member.ty, blam_shade::interface::ValueType::Mat4);
    let stored: [[f64; 4]; 4] = std::array::from_fn(|row| std::array::from_fn(|column| {
        let offset = member.offset as usize + 4 * (4 * row + column);
        f64::from(f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()))
    }));
    let forward = view.view_projection();
    let forward_rows = std::array::from_fn::<_, 4, _>(|row| forward.map(|column| f64::from(column[row])));
    let inverse_columns = std::array::from_fn::<_, 4, _>(|column| stored.map(|row| row[column]));
    for (row, lhs) in forward_rows.into_iter().enumerate() {
        for (column, rhs) in inverse_columns.iter().enumerate() {
            // The shader's mul(clip, transpose(inverse)) uses these rows.
            // Check the product without reusing the renderer's inversion.
            let terms = std::array::from_fn::<_, 4, _>(|k| lhs[k] * rhs[k]);
            let expected = if row == column { 1.0 } else { 0.0 };
            let roundoff = 16.0 * f64::from(f32::EPSILON) * terms.map(f64::abs).into_iter().sum::<f64>().max(1.0);
            assert!((terms.into_iter().sum::<f64>() - expected).abs() <= roundoff, "projection × uploaded inverse at [{row},{column}]: {terms:?}");
        }
    }
}

fn screen_index([x, y]: [u32; 2]) -> usize {
    // View attachments are stored bottom-up; the LUT's own rows are D3D
    // top-down and deliberately do not use this conversion.
    ((EXTENT[1] - 1 - y) * EXTENT[0] + x) as usize
}

fn eye_ray(view: &View, [x, y]: [f64; 2]) -> [f64; 3] {
    let p = &view.projection;
    [(x + f64::from(p[2][0])) / f64::from(p[0][0]), (y + f64::from(p[2][1])) / f64::from(p[1][1]), -1.0]
}

fn norm([x, y, z]: [f64; 3]) -> f64 { x.hypot(y).hypot(z) }

/// Solve the perspective projection with the observed reversed depth.
/// Rotate the eye ray with the view's basis rather than reading or calling
/// the renderer's inverse-matrix submission.
fn world_offset(view: &View, clip: [f64; 2], depth: f32) -> [f64; 3] {
    let ray = eye_ray(view, clip);
    let distance = f64::from(view.projection[3][2]) / f64::from(depth);
    std::array::from_fn(|c| ray.into_iter().zip(view.view[c]).map(|(r, basis)| r * f64::from(basis)).sum::<f64>() * distance)
}

struct FogInput {
    lut: [[f32; 4]; 3],
}

impl FogInput {
    /// GetAtmosphericFogTableCoords, via the actual 128/4 constant block.
    /// The only half-texel conversion in the apply is from normalized
    /// texture coordinates to the sampler's adjacent texel centers.
    fn texel_position(&self, eye_z: f32, delta: [f64; 3]) -> [f32; 2] {
        let [[_, inv_distance, floor, ceiling], [_, _, pinned_eye, _], [_, _, height_scale, height_offset]] = self.lut.map(|row| row.map(f64::from));
        let z = f64::from(eye_z) + delta[2];
        let vertical = delta[2].abs() + 0.0001;
        let pinned_height = (z.clamp(floor, ceiling) - pinned_eye).abs() + 0.0001;
        let u = (inv_distance * pinned_height * norm(delta) / vertical).sqrt();
        let v = ((z - floor).max(0.0001) + height_offset) * height_scale;
        [u, v].map(|uv| (uv * f64::from(TABLE[0]) - 0.5) as f32)
    }
}

fn fog_source([r, g, b, extinction]: [f32; 4], exposure: f64, square: bool) -> [f64; 4] {
    let scatter = |c: f32| {
        let c = f64::from(c);
        exposure * if square { c * c } else { c }
    };
    [scatter(r), scatter(g), scatter(b), f64::from(extinction)]
}

fn normalized_uv([x, y]: [f32; 2]) -> [f32; 2] {
    [(x + 0.5) / TABLE[0] as f32, (y + 0.5) / TABLE[1] as f32]
}

/// Keep the same ±1/256-texel positional allowance, including any crossed
/// texel centers. Sample the corners of each bilinear cell on the GPU;
/// subtexel coordinate precision alone does not bound Metal's RGBA16F
/// filter result against ideal f32 interpolation.
fn filter_coordinates(pos: [f32; 2]) -> [[f32; 2]; FILTER_TAPS] {
    let knots = |axis: usize| {
        let p = pos[axis];
        let edge = (TABLE[axis] - 1) as f32;
        let lo = (p - 1.0 / 256.0).clamp(0.0, edge);
        let hi = (p + 1.0 / 256.0).clamp(0.0, edge);
        [lo, p.floor().clamp(lo, hi), p.clamp(lo, hi), p.ceil().clamp(lo, hi), hi]
    };
    let (x, y) = (knots(0), knots(1));
    std::array::from_fn(|i| normalized_uv([x[i / y.len()], y[i % y.len()]]))
}

fn filter_bounds(samples: &[[f32; 4]]) -> [[f32; 4]; 2] {
    let (mut low, mut high) = ([f32::INFINITY; 4], [f32::NEG_INFINITY; 4]);
    for &sample in samples {
        for (channel, value) in sample.into_iter().enumerate() {
            low[channel] = low[channel].min(value);
            high[channel] = high[channel].max(value);
        }
    }
    [low, high]
}

fn rgba32(bytes: &[u8], pixel: usize) -> [f32; 4] {
    std::array::from_fn(|channel| {
        let offset = pixel * 16 + channel * 4;
        f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    })
}

/// An independent fragment pass over the actual 128/2 RGBA16F texture.
/// It receives CPU-reconstructed UVs and records only the hardware
/// SampleLevel(0) result in RGBA32F, with no fog math or HDR blending.
fn measure_filter(gpu: &Gpu, table: &GpuTexture, coordinates: &[[f32; 2]]) -> Vec<[f32; 4]> {
    const LABEL: &str = "Ascension atmospheric LUT sampler";
    const SHADER: &str = r"
@group(0) @binding(0) var lut: texture_2d<f32>;
@group(0) @binding(1) var lut_sampler: sampler;
@group(0) @binding(2) var<storage, read> coordinates: array<vec2f>;

@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(corners[i], 0.0, 1.0);
}

@fragment fn fs_main(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let i = u32(pixel.y) * 256u + u32(pixel.x);
    if i >= arrayLength(&coordinates) {
        return vec4f(0.0);
    }
    return textureSampleLevel(lut, lut_sampler, coordinates[i], 0.0);
}
";
    let width = 256;
    let height = u32::try_from(coordinates.len()).unwrap().div_ceil(width);
    let coord_bytes: Vec<_> = coordinates.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
    let coords = gpu.buffer_with_contents(LABEL, &coord_bytes, wgpu::BufferUsages::STORAGE);
    let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(LABEL), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(LABEL),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader, entry_point: Some("fs_main"), compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: Rgba32Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let sampler = crate::rasterizer::rasterizer_sampler_state_cache::SamplerCache::default().get(gpu, BILINEAR_CLAMP);
    let bindings = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(LABEL),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&table.view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            wgpu::BindGroupEntry { binding: 2, resource: coords.as_entire_binding() },
        ],
    });
    let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(LABEL),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: Rgba32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = output.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(LABEL) });
    {
        let mut pass = crate::main::screenshot::picture_pass(&mut encoder, &view, LABEL, Some(-1.0));
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    let bytes = read_back(gpu, &output, wgpu::TextureAspect::All, 0, 0).expect("read the independently filtered LUT");
    assert_eq!(bytes.len(), (width * height) as usize * 16);
    (0..coordinates.len()).map(|pixel| {
        let sample = rgba32(&bytes, pixel);
        assert!(sample.iter().all(|value| (0.0..=1.0).contains(value)), "LUT sample {pixel}: {sample:?}");
        sample
    }).collect()
}

fn contains(low: [f64; 4], high: [f64; 4], actual: [f32; 4]) -> bool {
    // Retain the existing arithmetic allowance. Filtering precision comes
    // from the measured taps; the remaining shader work is square and exposure.
    (0..4).all(|c| {
        let roundoff = 12.0 * f64::from(f32::EPSILON) * high[c];
        ((low[c] - roundoff)..=(high[c] + roundoff)).contains(&f64::from(actual[c]))
    })
}

/// Adjacent representable attachment values. The existing HDR reader maps
/// packed RGB into half bits with four/four/five low bits cleared. Both
/// round-to-nearest and truncating color stores must land in this bracket.
fn store_bracket(value: f64, code_step: u16) -> [u16; 2] {
    let nearest = f32_to_half(value as f32) & !(code_step - 1);
    let lower = if f64::from(half_to_f32(nearest)) > value { nearest - code_step } else { nearest };
    let upper = if f64::from(half_to_f32(lower)) < value { lower + code_step } else { lower };
    [lower, upper]
}
