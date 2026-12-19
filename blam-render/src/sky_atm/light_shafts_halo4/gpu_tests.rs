//! Run the kit's three explicit passes on a known depth edge. Read each
//! surface before blur, and check the fourth pass (the small bloom add).

use super::*;
use crate::cache::texture_cache::{OwnedTexture, TextureKey, TextureSource};
use crate::cache::{Budget, ResourceCaches};
use crate::rasterizer::{Filter, SceneTargets, TextureKind, read_back_rgba8, read_back_rgba16f};
use crate::render::render::draw_until_ready;
use crate::render::render_mesh::{MeshEntry, MeshId};
use crate::render::render_scene::Scene;
use crate::render::render_stages::FrameDesc;
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::render::screen_postprocess_halo4::{bloom_result, bloom_targets, h4_bloom_chain};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};
use crate::sky_atm::atmosphere_fog_halo4::fog_quad;
use blam_tags::bitmap::SubresourceOrder;
use blam_tags::game::GameId;
use blam_tags::math::floating_point_tools::half_to_f32;

// Left third masked, right third open, middle third an asymmetric pattern
// so every gather lane and integer color offset can be distinguished.
fn pattern([w, h]: [u32; 2]) -> ShaderStage {
    let code = format!(r#"
        struct Seed {{ @location(0) color: vec4<f32>, @builtin(frag_depth) depth: f32 }}
        @fragment fn fs_main(@builtin(position) p: vec4<f32>) -> Seed {{
            let x = u32(p.x);
            let y = {h}u - 1u - u32(p.y);
            let open = x >= {w}u * 2u / 3u;
            let edge = x >= {w}u / 3u && (x + 3u*y) % 7u < 2u;
            let ramp = vec3<f32>(f32(x%4u), f32(y%4u), f32((x + 2u*y)%4u));
            let rgb = select(ramp, vec3<f32>(1.0, 2.0, 3.0), open) / 32.0;
            return Seed(vec4<f32>(rgb, 1.0), select(0.5, 0.25, open || edge));
        }}"#);
    ShaderStage { label: "shaft input", source: StageSource::Wgsl(Arc::from(code)), entry: "fs_main".to_owned() }
}

fn byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn extract([w, h]: [usize; 2], x: usize, y: usize) -> [u8; 4] {
    // Direct3D Gather returns lower left, lower right, upper right, upper
    // left, in that order. The unfiltered Loads have their own footprint:
    // uint(SV_Position.xy * 2) includes the half pixel at the target.
    let mut sum = [0.0f32; 4];
    for ((dx, dy), (u, v)) in [((0, 1), (0, 0)), ((1, 1), (1, 0)), ((1, 0), (1, 1)), ((0, 0), (0, 1))] {
        let (i, j) = (2*x + dx, 2*y + dy);
        if i < w / 3 || (i < 2*w / 3 && (i + 3*j) % 7 >= 2) {
            continue;
        }
        let (s, t) = (2*x + 1 + u, 2*y + 1 + v);
        if s < w && t < h {
            let rgb = if s >= 2*w / 3 { [1, 2, 3] } else { [s % 4, t % 4, (s + 2*t) % 4] };
            for c in 0..3 {
                sum[c] += rgb[c] as f32 / 32.0;
            }
            sum[3] += 1.0;
        }
    }
    sum.map(|s| byte(s / 4.0))
}

/// Bilinear clamp, expressed in pixel centers in the readback's storage order.
fn sample(data: &[u8], width: usize, x: f32, y: f32, c: usize) -> f32 {
    let height = data.len() / (4*width);
    let tap = |u: usize, v: usize| f32::from(data[4*(v.min(height - 1)*width + u.min(width - 1)) + c]) / 255.0;
    let (u, v) = (x.floor() as usize, y.floor() as usize);
    let (a, b) = (x.fract(), y.fract());
    (1.0-b) * ((1.0-a)*tap(u,v) + a*tap(u+1,v)) + b * ((1.0-a)*tap(u,v+1) + a*tap(u+1,v+1))
}

fn shaft_scene(mask: Option<MaterialTexture>) -> Option<(Scene, [Arc<H4ShaftPass>; 3])> {
    let game = GameId::Halo2Amp;
    let root = blam_tags::test_kits::game_kit_tags(game)?;
    let source = TagSource::LooseFolder { root, game: Some(game), definitions_root: blam_tags::test_kits::definitions_root() };
    let mut shaders = H4Shaders::new(&crate::host::test_host(), &source);
    let mut scene = Scene::default();
    let mut passes = [ShaftPassKind::Extract, ShaftPassKind::Downsample, ShaftPassKind::March].map(|kind|
        H4ShaftPass::new(&mut shaders, &source, kind, 0).expect("explicit shaft pass"));
    if let Some(mask) = mask {
        passes[2].material.as_mut().unwrap().mask_map = vec![mask];
    }
    let passes = passes.map(Arc::new);
    scene.materials.extend(passes.iter().map(|p| MaterialEntry { passes: p.clone() }));
    scene.meshes.push(MeshEntry { desc: fog_quad(&[MaterialId(0), MaterialId(1), MaterialId(2)]) });
    scene.instances.push(screen_instance(MeshId(0)));
    Some((scene, passes))
}

fn shaft_frame(view: View, held: ShaftView, passes: &[Arc<H4ShaftPass>; 3]) -> FrameDesc {
    let seed = pattern(view.size);
    let mut frame = FrameDesc {
        targets: shaft_targets(GameId::Halo2Amp),
        stages: vec![StageDesc {
            name: "shaft depth edge", kind: StageKind::FullScreen(seed.id()),
            state_override: Some(crate::render::render_plain::opaque_state()),
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: Some(ClearValues { depth: Some(0.0), ..Default::default() }),
            ..Default::default()
        }],
        shaders: vec![seed],
    };
    for (mut stage, pass) in shaft_stages(view, 0, 0).into_iter().zip(passes) {
        stage.kind = held.draw(pass);
        frame.stages.push(stage);
    }
    frame
}

#[test]
fn the_shafted_small_add_uses_mixed_dx11_filters() {
    let Some(gpu) = crate::harness::device::gpu_for("the_shafted_small_add_uses_mixed_dx11_filters") else { return };
    let size = [16, 4];
    let view = blam_sim::camera::flying_camera::FlyingCamera::default().view(size);
    let output = SceneTargets::new(gpu, size);
    let settings = H4BloomSettings { intensity: 1.0, colors: [[1.0; 3]; 3], ..H4BloomSettings::NONE };
    let mut frame = FrameDesc::default();

    // Give each input its own channel. A 2-to-4 resample makes the
    // inner two destination texels distinguish point from bilinear.
    for (channel, label) in ["small red", "tiny green", "shaft blue"].into_iter().enumerate() {
        let mut right = [0.0; 3];
        right[channel] = 1.0;
        let source = format!(r#"
            @fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{
                let rgb = select(vec3<f32>(0.0), vec3<f32>({:.1}, {:.1}, {:.1}), p.x >= 1.0);
                return vec4<f32>(rgb, 0.5);
            }}"#, right[0], right[1], right[2]);
        let seed = ShaderStage { label, source: StageSource::Wgsl(Arc::from(source)), entry: "fs_main".to_owned() };
        frame.targets.push(TargetDesc { name: label, size: Some([2, 1]), ..TargetDesc::default() });
        frame.stages.push(StageDesc {
            name: label, kind: StageKind::FullScreen(seed.id()),
            targets: TargetSet { color: vec![TargetRef::Frame(channel as u32)], ..Default::default() },
            ..Default::default()
        });
        frame.shaders.push(seed);
    }

    let add = shafted_add_shader(&settings);
    frame.targets.push(TargetDesc::divided(SMALL_ADD, wgpu::TextureFormat::Rgba16Float, 4));
    frame.stages.push(StageDesc {
        name: SMALL_ADD, kind: StageKind::FullScreen(add.id()),
        targets: TargetSet {
            color: vec![TargetRef::Frame(3)], depth: None,
            inputs: vec![TargetRef::Frame(0), TargetRef::Frame(1), TargetRef::Frame(2), TargetRef::Hdr],
        },
        ..Default::default()
    });
    frame.shaders.push(add);
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let stats = draw_until_ready(gpu, &frame, &Scene::default(), &VisibleSet::default(), &mut caches, &view, &output);
    assert!(stats.errors.is_empty(), "{stats:?}");
    let (format, dims, nth) = frame.targets_for_gpu(gpu, size)[3];
    let result = caches.meshes.frame.target_nth(gpu, format, dims, nth);
    let pixels = read_back_rgba16f(gpu, &result);
    let expected = [[0.0, 0.0, 0.0, 0.5], [0.0, 0.25, 0.0, 0.5], [0.5, 0.75, 1.0, 0.5], [0.5, 1.0, 1.0, 0.5]];
    assert_eq!(pixels.len(), expected.len() * 4);
    for (pixel, expected) in pixels.as_chunks::<4>().0.iter().zip(expected) {
        assert_eq!(pixel.map(half_to_f32), expected);
    }
}

#[test]
fn h2amp_shafts_follow_dx11_gather_luminance_march_and_bloom() {
    let Some((scene, passes)) = shaft_scene(None) else { return };
    let Some(gpu) = crate::harness::device::gpu_for("h2amp_shafts_follow_dx11_gather_luminance_march_and_bloom") else { return };
    // Keep all rays clipped even at the mask's minimum intensity of 0.55.
    // The 32-pixel walk uses 32 steps, of which decay admits 25. This lets
    // us predict the integral independently of the texture's filtering.
    let held = ShaftView {
        constants: Halo4LightShaftConstants {
            screen_sun_pos: [3.0, 0.75, 32.0, 1.0],
            screen_sun_col: [0.9, 0.6, 0.3, 0.8],
            screen_maximum_range: [25.0, 25.0, 0.0, 0.0],
            minimum_caster_distance: 1.0,
        },
        near_mask_depth: 0.5,
    };
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    for size in [[128, 80], [1230, 784]] {
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view(size);
        let output = SceneTargets::new(gpu, size);
        let mut frame = shaft_frame(view, held, &passes);
        let settings = H4BloomSettings { intensity: 1.0, colors: [[1.0; 3]; 3], resolution_scaled: false, ..H4BloomSettings::NONE };
        let base = frame.targets.len() as u32;
        frame.targets.extend(bloom_targets());
        let mut chain = h4_bloom_chain(&settings, base);
        assert!(shafted_small_add(&mut chain.stages, &settings, shaft_result(0)));
        let add = chain.stages.into_iter().find(|s| s.name == SMALL_ADD).unwrap();
        for (target, value) in add.targets.inputs.iter().zip([[0.25, 0.125, 0.0625, 1.0], [0.03125, 0.0625, 0.125, 0.5]]) {
            frame.stages.push(StageDesc {
                targets: TargetSet { color: vec![*target], ..Default::default() },
                clear: Some(ClearValues { color: Some(value), ..Default::default() }),
                ..Default::default()
            });
        }
        frame.shaders.push(shafted_add_shader(&settings));
        frame.stages.push(add);
        let stats = draw_until_ready(gpu, &frame, &scene, &VisibleSet::default(), &mut caches, &view, &output);
        assert_eq!((stats.draws, stats.draws_waiting, stats.missing_textures), (3, 0, 0), "{stats:?}");
        assert!(stats.errors.is_empty(), "{stats:?}");
        let layout = frame.targets_for_gpu(gpu, size);
        let mut target = |i: usize| {
            let (format, dims, nth) = layout[i];
            caches.meshes.frame.target_nth(gpu, format, dims, nth)
        };
        let [mask, lum, shafts] = [0, 1, 2].map(|i| read_back_rgba8(gpu, &target(i)));
        let TargetRef::Frame(result) = bloom_result(base) else { unreachable!() };
        let bloom = read_back_rgba16f(gpu, &target(result as usize));
        let [mw, mh] = layout[0].1.map(|s| s as usize);
        let [w, h] = layout[1].1.map(|s| s as usize);
        for (p, got) in mask.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (p % mw, mh - 1 - p / mw);
            assert_eq!(*got, extract(size.map(|n| n as usize), x, y), "extract ({x},{y}) at {size:?}");
        }
        let mut edge = 0;
        for (p, got) in lum.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = ((p % w) as f32, (p / w) as f32);
            let rgb = [0, 1, 2].map(|c| 8.0 * sample(&mask, mw, (x+0.5)*mw as f32/w as f32 - 0.5, (y+0.5)*mh as f32/h as f32 - 0.5, c));
            let intensity = rgb[0]*0.3086 + rgb[1]*0.6094 + rgb[2]*0.082;
            let expected = [rgb[0], rgb[1], rgb[2], intensity].map(byte);
            // Bilinear weights can be fixed point. One stored UNORM8 step
            // covers rounding on either side of a byte boundary.
            assert!(got.iter().zip(expected).all(|(a,b)| a.abs_diff(b) <= 1), "luminance at ({x},{y}) {size:?}: {got:?} vs {expected:?}");
            let (dx, dy) = (3.0*w as f32 - x - 0.5, 0.75*h as f32 - y - 0.5);
            let length = dx.hypot(dy);
            let (mut value, mut norm, mut weight) = (0.0, 0.0, 1.0);
            for k in 0..25 {
                value += weight * sample(&lum, w, x + k as f32 * dx/length, y + k as f32 * dy/length, 3);
                norm += weight;
                weight *= 0.8;
            }
            let expected = [0.9, 0.6, 0.3, 1.0].map(|v| byte(v * value / norm));
            let actual = &shafts[4*p..4*p+4];
            assert!(actual.iter().zip(expected).all(|(a,b)| a.abs_diff(b) <= 1), "march ({x},{y}) {size:?}: {actual:?} vs {expected:?}");
            edge += usize::from(got[3] == 0 && actual[3] > 0);
            for (c, base) in [0.15625, 0.125, 0.15625, 0.5].into_iter().enumerate() {
                let want = base + if c == 3 { 0.0 } else { f32::from(actual[c]) / 255.0 };
                let pixel = half_to_f32(bloom[4*p+c]);
                assert!((pixel - want).abs() <= 1.0/1024.0, "bloom ({x},{y}) {size:?}: {pixel} vs {want}");
            }
        }
        assert!(edge > 0, "the ray must cross a dark edge");
        eprintln!("{size:?}: {mw}×{mh} extract, {w}×{h} luminance/march/bloom, {edge} dark samples reached light");
        // Retain the allocated targets and omit all three draws. A skipped
        // draw must never leak the previous camera's illumination.
        for stage in &mut frame.stages[1..4] {
            stage.select.tags = DrawableTags(0);
        }
        let stats = draw_until_ready(gpu, &frame, &scene, &VisibleSet::default(), &mut caches, &view, &output);
        assert_eq!(stats.draws, 0);
        for &(format, dims, nth) in &layout[..3] {
            let surface = caches.meshes.frame.target_nth(gpu, format, dims, nth);
            assert!(read_back_rgba8(gpu, &surface).iter().all(|&v| v == 0), "stale shaft surface");
        }
    }
}

/// Four asymmetric sectors with known red values. Keep the kit's transform, both
/// intensities and the actual shader. This isolates the angle from mip choice.
struct Sectors;

impl TextureSource for Sectors {
    fn load(&self) -> Result<OwnedTexture, String> {
        Ok(OwnedTexture::Raw {
            format: wgpu::TextureFormat::Rgba8Unorm,
            kind: TextureKind::D2,
            width: 4, height: 1, mips: 1,
            order: SubresourceOrder::ChainMajor,
            bytes: vec![255, 0, 0, 255, 85, 0, 0, 255, 0, 0, 0, 255, 170, 0, 0, 255],
        })
    }
}

#[test]
fn h2amp_unclipped_shaft_walk_uses_the_animated_mask_in_screen_coordinates() {
    let mask = MaterialTexture {
        key: TextureKey::new("<shaft sectors>", 0),
        sampler: SamplerState { filter: Filter::Point, ..SamplerState::wrap() },
        source: Arc::new(Sectors),
    };
    let Some((mut scene, passes)) = shaft_scene(Some(mask)) else { return };
    let Some(gpu) = crate::harness::device::gpu_for("h2amp_unclipped_shaft_walk_uses_the_animated_mask_in_screen_coordinates") else { return };
    let size = [128, 80];
    let view = blam_sim::camera::flying_camera::FlyingCamera::default().view(size);
    let output = SceneTargets::new(gpu, size);
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    // In quarter-resolution pixels the sun is just beyond the right edge,
    // off the mask boundaries. Even the shortest ray takes at least one tap.
    let held = ShaftView {
        constants: Halo4LightShaftConstants {
            screen_sun_pos: [34.0 / 32.0, 15.25 / 20.0, 64.0, 1.0],
            screen_sun_col: [0.9, 0.6, 0.3, 0.8],
            screen_maximum_range: [25.0, 25.0, 0.0, 0.0],
            minimum_caster_distance: 1.0,
        },
        near_mask_depth: 0.5,
    };
    let frame = shaft_frame(view, held, &passes);
    let layout = frame.targets_for_gpu(gpu, size);
    assert_eq!(layout[2].1, [32, 20]);
    let mut first = Vec::new();
    for (time, phase) in [(0.0, 0.0), (7.5, 0.25), (15.0, 0.5), (30.0, 0.0)] {
        scene.constants.view.time = time;
        let stats = draw_until_ready(gpu, &frame, &scene, &VisibleSet::default(), &mut caches, &view, &output);
        assert_eq!((stats.draws, stats.draws_waiting, stats.missing_textures), (3, 0, 0), "{stats:?}");
        assert!(stats.errors.is_empty(), "{stats:?}");
        let [lum, shafts] = [1, 2].map(|i: usize| {
            let (format, dims, nth) = layout[i];
            read_back_rgba8(gpu, &caches.meshes.frame.target_nth(gpu, format, dims, nth))
        });
        let mut witnesses = 0;
        for (p, got) in shafts.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = ((p % 32) as f32, (p / 32) as f32);
            let (dx, dy) = (34.0 - x - 0.5, 15.25 - y - 0.5);
            let predict = |mask_dy: f32| {
                let angle = 0.5 + dx.atan2(mask_dy) / std::f32::consts::TAU;
                let u = (2.0 * angle + phase).rem_euclid(1.0);
                let scale = [1.0, 0.70, 0.55, 0.85][(u * 4.0) as usize];
                let steps = (dx.hypot(dy) * scale) as usize;
                let (mut sum, mut norm, mut weight) = (0.0, 0.0, 1.0);
                for k in 0..steps.min(25) {
                    let t = k as f32 * scale / steps as f32;
                    sum += weight * sample(&lum, 32, x + dx*t, y + dy*t, 3);
                    norm += weight;
                    weight *= 0.8;
                }
                [0.9, 0.6, 0.3, 1.0].map(|v| byte(v * sum / norm))
            };
            // The march uses storage Y, but the bitmap's polar angle uses
            // screen Y. A mirrored angle must give a distinguishable image.
            let expected = predict(-dy);
            witnesses += usize::from(predict(dy)[3].abs_diff(expected[3]) > 2);
            assert!(got.iter().zip(expected).all(|(a,b)| a.abs_diff(b) <= 1),
                "mask at {time}s ({x},{y}): {got:?} vs {expected:?}");
        }
        assert!(witnesses > 0, "the simulated vertical reflection must change the march");
        if time == 0.0 {
            first = shafts;
        } else if time == 30.0 {
            assert_eq!(shafts, first, "the animation wraps after 30s");
        } else {
            assert_ne!(shafts, first, "the mask must move");
        }
        eprintln!("{time}s: {witnesses} mask-angle witnesses");
    }
}
