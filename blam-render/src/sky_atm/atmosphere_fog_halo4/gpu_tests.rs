use super::{FOG_APPLY, FOG_TABLE_MIXED, FOG_TABLE_TARGET, H4FogPass, H4Shaders, Halo4ScreenFogConstants, fog_quad, fog_stages};
use crate::cache::{Budget, ResourceCaches};
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::rasterizer::{SceneTargets, read_back_rgba16f};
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
        let Some(root) = blam_tags::test_kits::game_kit_tags(game) else { continue };
        let source = TagSource::LooseFolder { root, game: Some(game), definitions_root: blam_tags::test_kits::definitions_root() };
        let host = crate::host::test_host();
        let reader = crate::host::loader(&host, &source);
        let globals = reader.load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg").expect("kit rasterizer globals");
        let index = elements(globals.root(), "explicit shaders").iter().position(|entry| {
            entry.read_tag_ref_path("explicit pixel shader").is_some_and(|path| path.to_ascii_lowercase().ends_with("postprocess\\screen_atmospheric_fog"))
        }).expect("explicit screen atmospheric fog");
        let mut shaders = H4Shaders::new(&host, &source);
        let apply = Arc::new(H4FogPass::new(&mut shaders, &source, index, FOG_APPLY, 4).expect("translated screen fog apply"));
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
