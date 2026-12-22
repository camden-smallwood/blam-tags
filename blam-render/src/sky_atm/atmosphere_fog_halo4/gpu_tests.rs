use super::{EntryName, FOG_APPLY, FOG_APPLY_LIT, FOG_STRIDE, FOG_TABLE_MIXED, FOG_TABLE_TARGET, H4FogPass, H4Shaders, Halo4ScreenFogConstants, fog_quad, fog_stages};
use crate::cache::{Budget, ResourceCaches};
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::rasterizer::{GpuTexture, SceneTargets, read_back_rgba16f};
use crate::render::render::draw_until_ready;
use crate::render::render_mesh::{MeshEntry, MeshId};
use crate::render::render_plain::opaque_state;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{ClearValues, FrameDesc, StageDesc, StageKind, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::render::views::render_player_view_halo4::frame_targets;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::tag_files::tag_fields::elements;
use blam_tags::game::GameId;
use blam_tags::math::floating_point_tools::half_to_f32;
use blam_tags::tag_file_backends::TagSource;
use std::sync::Arc;

// Four eight-pixel bands: near, equal, far, and untouched clear depth.
const SEED: &str = r"
struct Seed {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}
@fragment fn fs_seed(@builtin(position) position: vec4f) -> Seed {
    let band = u32(position.x) / 8u;
    if band == 3u {
        discard;
    }
    let depths = array<f32, 3>(0.5, 0.25, 0.125);
    return Seed(vec4f(0.125, 0.25, 0.5, 0.75), depths[band]);
}
";

fn kit_apply(game: GameId, entry: EntryName, technique: usize) -> Option<Arc<H4FogPass>> {
    let root = blam_tags::test_kits::game_kit_tags(game)?;
    let source = TagSource::LooseFolder { root, game: Some(game), definitions_root: blam_tags::test_kits::definitions_root() };
    let host = crate::host::test_host();
    let reader = crate::host::loader(&host, &source);
    let globals = reader.load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg").expect("kit rasterizer globals");
    let index = elements(globals.root(), "explicit shaders").iter().position(|entry| {
        entry.read_tag_ref_path("explicit pixel shader").is_some_and(|path| path.to_ascii_lowercase().ends_with("postprocess\\screen_atmospheric_fog"))
    }).expect("explicit screen atmospheric fog");
    let mut shaders = H4Shaders::new(&host, &source);
    Some(Arc::new(H4FogPass::new(&mut shaders, &source, index, entry, technique).expect("translated screen fog apply")))
}

#[test]
fn h4_and_h2amp_screen_fog_apply_tests_the_projected_corner_depth() {
    let Some(gpu) = crate::harness::device::gpu_for("h4_and_h2amp_screen_fog_apply_tests_the_projected_corner_depth") else { return };
    let size = [32, 32];
    let output = SceneTargets::new(gpu, size);
    let mut view = FlyingCamera::default().view(size);
    // The upper slopes are (2, 2). At bias -15 the corner ray's length
    // factor is 3, so d = 5 and clip z/w = (1.5625 - 5/16)/5 = 0.25.
    // Keep a finite far plane so the ungated PS can reconstruct depth zero.
    view.projection = [[0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0625, -1.0], [0.0, 0.0, 1.5625, 0.0]];
    let seed = ShaderStage { label: "screen fog seed", source: StageSource::Wgsl(Arc::from(SEED)), entry: "fs_seed".to_owned() };
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let Some(apply) = kit_apply(game, FOG_APPLY, 4) else { continue };
        let scene = Scene {
            materials: vec![MaterialEntry { passes: apply.clone() }],
            meshes: vec![MeshEntry { desc: fog_quad(&[MaterialId(0)]) }],
            instances: vec![screen_instance(MeshId(0))],
            ..Scene::default()
        };
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        let base = [0.125, 0.25, 0.5, 0.75];
        // The apply squares LUT RGB, exposes the inscatter, then adds half
        // of the original RGB (extinction 0.5). Destination alpha stays.
        let fogged = [base[0] * 0.5 + 0.25 * apply.exposure().dark_exposure(), base[1] * 0.5, base[2] * 0.5, base[3]];
        let mut control = Vec::new();
        for bias in [0.0, -15.0, 15.0] {
            apply.set_constants(Halo4ScreenFogConstants {
                lut: [[64.0, 1.0 / 64.0, -64.0, 64.0], [1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0 / 128.0, 0.0], [0.0; 4]],
                layers: [[[0.0; 4], [0.0, 0.0, 0.0, bias]]; 3],
                ..Default::default()
            });
            let apply_stage = fog_stages(view, 0, FOG_TABLE_MIXED, FOG_APPLY, bias)
                .into_iter().find(|stage| stage.entry == FOG_APPLY).expect("screen fog apply stage");
            let frame = FrameDesc {
                targets: frame_targets(),
                shaders: vec![seed.clone()],
                stages: vec![
                    StageDesc {
                        kind: StageKind::FullScreen(seed.id()),
                        state_override: Some(opaque_state()),
                        targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                        clear: Some(ClearValues { color: Some([0.125, 0.25, 0.5, 0.75]), depth: Some(0.0), stencil: None }),
                        ..StageDesc::default()
                    },
                    // Seed a constant LUT in place of the table-generation draw.
                    StageDesc {
                        targets: TargetSet { color: vec![FOG_TABLE_TARGET], ..Default::default() },
                        clear: Some(ClearValues { color: Some([0.5, 0.0, 0.0, 0.5]), ..Default::default() }),
                        ..StageDesc::default()
                    },
                    apply_stage,
                ],
            };
            let stats = draw_until_ready(gpu, &frame, &scene, &VisibleSet::default(), &mut caches, &view, &output);
            assert_eq!((stats.draws, stats.draws_waiting, stats.missing_textures), (1, 0, 0), "{game:?}, bias {bias}: {stats:?}");
            assert!(stats.errors.is_empty(), "{game:?}, bias {bias}: {stats:?}");
            let hdr = read_back_rgba16f(gpu, &output.hdr);
            let depth = read_back_depth(gpu, &output.depth);
            assert_eq!((hdr.len(), depth.len()), (4 * 32 * 32, 32 * 32));
            let mut rejected = 0;
            for (pixel, rgba) in hdr.as_chunks::<4>().0.iter().enumerate() {
                let band = pixel % size[0] as usize / 8;
                // Reversed Z: 0.25 >= scene depth. Only the nearest band
                // fails. Equality, farther geometry and clear depth pass.
                let blocked = bias < 0.0 && band == 0;
                let expected = if blocked { base } else { fogged };
                let got = rgba.map(half_to_f32);
                assert!(got.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1.0 / 1024.0),
                    "{game:?}, bias {bias}, band {band}, pixel {pixel}: {got:?} vs {expected:?}");
                if blocked {
                    assert_eq!(got, base);
                    rejected += 1;
                } else if bias != 0.0 {
                    assert_eq!(*rgba, control[pixel], "{game:?} fog differs from the no-test pass at {pixel}");
                }
                assert_eq!(depth[pixel], [0.5, 0.25, 0.125, 0.0][band], "{game:?}, bias {bias}, depth at pixel {pixel}");
            }
            if bias == 0.0 {
                control.extend_from_slice(hdr.as_chunks::<4>().0);
            }
            eprintln!("{game:?} bias {bias}: {rejected} pixels protected, {} fogged, all 1024 depths unchanged", 1024 - rejected);
            if bias < 0.0 {
                let stage = frame.stages.last().unwrap();
                assert_eq!(stage.targets.depth, Some(TargetRef::Depth));
                assert!(stage.depth_read_only);
            }
        }
    }
}

const DEPTH_EDGE_AND_LUT: &str = r"
struct Seed {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}
@fragment fn fs_edge(@builtin(position) position: vec4f) -> Seed {
    let left = select(0.25, 0.125, position.y < 14.0);
    let right = select(0.75, 0.5, position.y < 14.0);
    return Seed(vec4f(1.0, 0.0, 0.0, 1.0), select(right, left, position.x < 16.0));
}
@fragment fn fs_lut(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return vec4f(0.0, 0.0, 0.0, position.x / 256.0);
}
";

#[test]
fn h4_and_h2amp_screen_fog_samples_fractional_depth_and_exact_full_size_centers() {
    let Some(gpu) = crate::harness::device::gpu_for("h4_and_h2amp_screen_fog_samples_fractional_depth_and_exact_full_size_centers") else { return };
    let size = [31, 27];
    let mut output = SceneTargets::new(gpu, size);
    // Cover standalone Depth32Float even on devices where the near-depth
    // test above uses the default depth/stencil surface.
    let format = wgpu::TextureFormat::Depth32Float;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("screen fog fractional depth"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    output.depth = GpuTexture { texture, view: depth_view, format, size: [size[0], size[1], 1], mips: 1 };
    let mut view = FlyingCamera::default().view(size);
    // A level camera, projection scales 1, and depth = 1 / eye distance.
    view.projection = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 1.0, 0.0]];
    let shader = |entry: &str| ShaderStage { label: "screen fog depth test input", source: StageSource::Wgsl(Arc::from(DEPTH_EDGE_AND_LUT)), entry: entry.to_owned() };
    let seed = shader("fs_edge");
    let lut = shader("fs_lut");
    let depths = [[0.125_f32, 0.5], [0.25, 0.75]];
    let extinction = |ray_length: f32, depth: f32| (ray_length / (64.0 * depth)).sqrt();
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        for (entry, technique) in [(FOG_APPLY, 4), (FOG_APPLY_LIT, 5)] {
            let Some(apply) = kit_apply(game, entry, technique) else { break };
            apply.set_constants(Halo4ScreenFogConstants {
                lut: [[64.0, 1.0 / 64.0, -64.0, 64.0], [1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0 / 128.0, 0.0], [0.0; 4]],
                // Exercise the lit permutation's native draw as well, with zero light RGB.
                fog_light: (entry == FOG_APPLY_LIT).then_some([[1.0, 0.0, 0.0, 1.0], [0.0; 4], [1.0, 1.0, -2.0, 0.0]]),
                ..Default::default()
            });
            let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
            for offset in [[0.0_f32, 0.0], [0.25, 0.375]] {
                let mut quad = fog_quad(&[MaterialId(0)]);
                for vertex in Arc::make_mut(&mut quad.vertices).as_chunks_mut::<{ FOG_STRIDE as usize }>().0 {
                    for axis in 0..2 {
                        let at = 8 + axis * 4;
                        let uv = f32::from_le_bytes(vertex[at..at + 4].try_into().unwrap()) + offset[axis] / size[axis] as f32;
                        vertex[at..at + 4].copy_from_slice(&uv.to_le_bytes());
                    }
                }
                let scene = Scene {
                    materials: vec![MaterialEntry { passes: apply.clone() }],
                    meshes: vec![MeshEntry { desc: quad }],
                    instances: vec![screen_instance(MeshId(0))],
                    ..Scene::default()
                };
                let frame = FrameDesc {
                    targets: frame_targets(),
                    shaders: vec![seed.clone(), lut.clone()],
                    stages: vec![
                        StageDesc {
                            kind: StageKind::FullScreen(seed.id()),
                            state_override: Some(opaque_state()),
                            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                            clear: Some(ClearValues { depth: Some(0.0), ..Default::default() }),
                            ..Default::default()
                        },
                        StageDesc {
                            kind: StageKind::FullScreen(lut.id()),
                            targets: TargetSet { color: vec![FOG_TABLE_TARGET], ..Default::default() },
                            ..Default::default()
                        },
                        fog_stages(view, 0, FOG_TABLE_MIXED, entry, 0.0).pop().unwrap(),
                    ],
                };
                let stats = draw_until_ready(gpu, &frame, &scene, &VisibleSet::default(), &mut caches, &view, &output);
                assert_eq!((stats.draws, stats.draws_waiting, stats.pipelines_failed, stats.missing_textures), (1, 0, 0, 0), "{game:?} {entry:?}: {stats:?}");
                assert!(stats.errors.is_empty(), "{game:?} {entry:?}: {stats:?}");
                let hdr = read_back_rgba16f(gpu, &output.hdr);
                let stored_depth = read_back_depth(gpu, &output.depth);
                let mut wrong_filter_rejected = 0;
                for (pixel, rgba) in hdr.as_chunks::<4>().0.iter().enumerate() {
                    let x = pixel as u32 % size[0];
                    let y = pixel as u32 / size[0];
                    let point = depths[usize::from(y >= 14)][usize::from(x >= 16)];
                    assert_eq!(stored_depth[pixel], point);
                    // The neighbors differ on both axes, and this analytic
                    // ramp's sample equals the fog LUT's distance coordinate.
                    let right = (x as f32 + offset[0] - 15.0).clamp(0.0, 1.0);
                    let bottom = (y as f32 + offset[1] - 13.0).clamp(0.0, 1.0);
                    let top_depth = depths[0][0] * (1.0 - right) + depths[0][1] * right;
                    let bottom_depth = depths[1][0] * (1.0 - right) + depths[1][1] * right;
                    let sample = top_depth * (1.0 - bottom) + bottom_depth * bottom;
                    let clip_x = 2.0 * (x as f32 + 0.5) / size[0] as f32 - 1.0;
                    let clip_y = 2.0 * (y as f32 + 0.5) / size[1] as f32 - 1.0;
                    let ray_length = (1.0 + clip_x * clip_x + clip_y * clip_y).sqrt();
                    let got = half_to_f32(rgba[0]);
                    let expected = extinction(ray_length, sample);
                    assert!((got - expected).abs() <= 1.0 / 1024.0, "{game:?} {entry:?} {offset:?} ({x}, {y}): depth {sample}, expected {expected}, got {got}");
                    if (x, y) == (15, 13) && offset != [0.0; 2] {
                        for wrong_depth in [point, top_depth, depths[0][0] * (1.0 - bottom) + depths[1][0] * bottom] {
                            assert!((got - extinction(ray_length, wrong_depth)).abs() > 1.0 / 1024.0, "the crossing must distinguish point and either one-axis filter");
                        }
                    }
                    wrong_filter_rejected += usize::from((got - extinction(ray_length, point)).abs() > 1.0 / 1024.0);
                }
                if offset == [0.0; 2] {
                    assert_eq!(wrong_filter_rejected, 0, "full-size centers read the same depth as a point tap");
                } else {
                    assert!(wrong_filter_rejected > 0, "the fractional UV must exercise bilinear filtering");
                }
            }
        }
    }
}
