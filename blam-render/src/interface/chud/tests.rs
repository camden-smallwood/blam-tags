//! Kit tests: every HUD shader translates, and each game's HUD draws. A kit
//! not set up is skipped.

use std::path::Path;

use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_sim::interface::chud::chud_definitions::{HudDefinition, ScreenMode};
use blam_sim::interface::chud::chud_globals_definitions::{GLOBALS_PATH, HudGlobals, HudSkin};
use blam_sim::interface::chud::chud_layout::{Motion, Values, default_states};
use blam_sim::interface::chud::hud_interfaces_halo1::ce_hud_globals;
use blam_sim::interface::chud::new_hud_definitions_halo2::h2_hud_globals;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::tag_files::TagKit;
use blam_sim::tag_files::test_kits::{kit, kit_root};
use blam_tags::game::GameId;

use super::chud_draw::{HiddenLayers, HudScene, HudSources, Look, SceneSettings, build_scene};
use super::chud_load::HudArt;
use super::chud_rasterizer::{HudFrame, HudRenderer};
use super::chud_shader_definitions::{HudPass, engine_request};
use crate::cache::{Budget, ResourceCaches};
use crate::cache::texture_cache::TextureCache;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_readback::read_back;
use crate::render::views::render_view_frame::ViewId;

/// The HUD shader files a kit ships: every `chud_*` source but the shared
/// headers, which have no entry points of their own.
fn chud_files(tags: &Path, game: GameId) -> Vec<String> {
    let reach = game == GameId::HaloReach;
    let folder = if reach { tags.join("shaders").join("chud") } else { tags.join("shaders") };
    let mut files: Vec<String> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let stem = name.strip_suffix(".hlsl_include")?;
            // Halo 3 names its tags after the whole file: `chud_meter_hlsl`.
            let stem = if reach { stem } else { stem.strip_suffix("_hlsl")? };
            // Cortana's screen effects are not widget shaders.
            let widget = stem.starts_with("chud_")
                && !stem.starts_with("chud_cortana")
                && !matches!(stem, "chud_util" | "chud_registers");
            widget.then(|| stem.to_owned())
        })
        .collect();
    files.sort();
    files
}

#[test]
fn every_chud_shader_translates() {
    let mut failures = Vec::new();
    let library = ShaderLibrary::new(ShaderLibraryConfig::default());
    for game in [GameId::HaloReach, GameId::Halo3, GameId::Halo3Odst] {
        let Some((kit, folder)) = kit(game).zip(kit_root(game)) else { continue };
        let tags = kit.tags();
        let shaders = library.session(TagShaderFiles::new(&tags));
        let files = chud_files(&folder, game);
        assert!(!files.is_empty(), "{game:?}: no HUD shaders found in the kit");
        for file in files {
            let pass = engine_request(Some(game), &file).ok_or_else(|| "no engine shader entry".to_owned())
                .and_then(|request| shaders.pass(&request).map_err(|fault| format!("{fault:?}")))
                .and_then(|pass| HudPass::of_engine(&pass));
            if let Err(error) = pass {
                failures.push(format!("{game:?} {file}: {error}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `hud` as `game`'s kit draws it, settled, with every
/// value as it rests.
fn scene_of(kit: &TagKit, library: &ShaderLibrary, hud: &HudDefinition, globals: &HudGlobals) -> HudScene {
    let tags = kit.tags();
    let shaders = library.session(TagShaderFiles::new(&tags));
    let mode = ScreenMode::FullscreenWide;
    let mut art = HudArt::load(&tags, &shaders, hud, globals, mode);
    let game = tags.game();
    let problems: Vec<_> = art.problems().collect();
    assert!(problems.is_empty(), "{game:?}: {problems:#?}");
    assert!(art.images.values().any(|bitmap| bitmap.image(false).is_some()), "{game:?}: no bitmaps read");
    let mut nudged = HudDefinition::clone(hud);
    if let Some(placement) = nudged.collections.iter_mut().flat_map(|collection| &mut collection.widgets)
        .find_map(|widget| widget.base.placements.first_mut())
    {
        placement.offset.i += 1.0;
    }
    let tags = kit.tags();
    let shaders = library.session(TagShaderFiles::new(&tags));
    assert!(!art.refresh(&tags, &shaders, &nudged, globals, mode), "{game:?}: a nudge rebuilt the art");
    build_scene(
        &HudSources { hud, globals, art: &art },
        &SceneSettings {
            mode,
            hidden: &HiddenLayers::default(),
            states: &default_states(),
            values: &Values::default(),
            motion: Motion { animate: false, boot: None, clock: f32::INFINITY },
            shader_seconds: 0.0,
            look: Look::Game,
            curved: true,
            lowered_crosshair: false,
            background: [0.0; 3],
            crisp_pixels: false,
        },
    )
}

/// How many pixels of a 1280 by 720 picture `scene` lights.
fn lit_pixels(gpu: &Gpu, scene: &HudScene) -> usize {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let size = [1280, 720];
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hud test"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    caches.textures = TextureCache::new(gpu, 0);
    let mut renderer = HudRenderer::new(gpu);
    let whole = [0.0, 0.0, size[0] as f32, size[1] as f32];
    // Its pipelines asked for, then drawn with once they are built.
    for frame in 1..=2 {
        renderer.prepare(gpu, &mut caches, &HudFrame { view: ViewId(0), scene, whole, clip: whole, target: size, format, frame, owner: None });
        caches.pipelines.wait_idle();
    }
    let notes = renderer.take_notes();
    assert!(notes.is_empty(), "{notes:#?}");
    let report = renderer.report(ViewId(0), 2).expect("the frame was prepared");
    assert!(report.ready(), "{report:#?}");
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hud test"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        renderer.paint(ViewId(0), &mut pass);
    }
    gpu.queue.submit([encoder.finish()]);
    let pixels = read_back(gpu, &target, wgpu::TextureAspect::All, 0, 0).expect("the picture reads back");
    pixels.as_chunks::<4>().0.iter().filter(|pixel| pixel[..3].iter().any(|channel| *channel > 24)).count()
}

/// Each game's HUD lights part of the screen, its shaders and pipelines all
/// made, and not the whole of it: a pass drawn opaque would.
#[test]
fn each_games_hud_draws() {
    let Ok(gpu) = Gpu::windowless() else {
        eprintln!("each_games_hud_draws: no wgpu adapter");
        return;
    };
    let library = ShaderLibrary::new(ShaderLibraryConfig::default());
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let Some(kit) = kit(game) else { continue };
        let tags = kit.tags();
        let mode = ScreenMode::FullscreenWide;
        let (hud, globals) = match game {
            GameId::HaloCe => (
                tags.runtime::<HudDefinition>((b"unhi", r"ui\hud\cyborg"), &mode).expect("the Cyborg's HUD"),
                ce_hud_globals(),
            ),
            GameId::Halo2 => {
                let hud = tags.runtime::<HudDefinition>((b"nhdt", r"ui\hud\masterchief"), &mode)
                    .or_else(|_| tags.runtime::<HudDefinition>((b"nhdt", r"objects\characters\unsc\masterchief\masterchief"), &mode))
                    .expect("the Master Chief's HUD");
                (hud, h2_hud_globals())
            }
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => {
                let path = if game == GameId::Halo3Odst { r"ui\chud\smg_silenced" } else { r"ui\chud\assault_rifle" };
                let hud = tags.runtime::<HudDefinition>((b"chdt", path), &mode)
                    .or_else(|_| tags.runtime::<HudDefinition>((b"chdt", r"ui\chud\assault_rifle"), &mode))
                    .expect("a weapon's HUD");
                let globals = tags.runtime::<HudGlobals>((b"chgd", GLOBALS_PATH), &HudSkin(0)).expect("the HUD globals");
                (hud, HudGlobals::clone(&globals))
            }
            GameId::Halo2Amp | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 => continue,
        };
        let scene = scene_of(&kit, &library, &hud, &globals);
        let lit = lit_pixels(&gpu, &scene);
        eprintln!("{game:?}: {} quads, {lit} pixels", scene.quads.len());
        assert!((200..1280 * 720 / 3).contains(&lit), "{game:?}: {lit} pixels lit");
    }
}
