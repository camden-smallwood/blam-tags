//! Kit tests: every HUD shader translates, and each game's HUD draws. A kit
//! not set up is skipped.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use blam_sim::interface::chud::chud_definitions::{HudDefinition, ScreenMode, read_hud_definition};
use blam_sim::interface::chud::chud_globals_definitions::{HudGlobals, read_hud_globals};
use blam_sim::interface::chud::chud_layout::{Motion, Values, default_states};
use blam_sim::interface::chud::chud_text::HudText;
use blam_sim::interface::chud::hud_interfaces_halo1::{ce_hud_globals, load_ce_hud};
use blam_sim::interface::chud::new_hud_definitions_halo2::{h2_hud_globals, read_h2_hud_definition};
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_sim::tag_files::test_kits::{kit_loader, kit_root, kit_source};
use blam_tags::game::GameId;

use super::chud_draw::{HiddenLayers, HudScene, HudSources, Look, SceneSettings, build_scene, widget_string};
use super::chud_load::HudArt;
use super::chud_rasterizer::{HudFrame, HudRenderer};
use super::chud_shader_definitions::{HudPass, chud_pass};
use super::chud_shaders_halo1::ce_pass;
use crate::cache::{Budget, ResourceCaches};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_readback::read_back;
use crate::rasterizer::rasterizer_shader_definitions_gen3::Gen3Sources;

/// The HUD shader files a kit ships: every `chud_*` source but the shared
/// headers, which have no entry points of their own.
fn chud_files(tags: &Path, game: GameId) -> Vec<String> {
    let folder = match game {
        GameId::HaloReach => tags.join("shaders").join("chud"),
        _ => tags.join("shaders"),
    };
    let mut files: Vec<String> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let stem = name.strip_suffix(".hlsl_include")?;
            // Halo 3 names its tags after the whole file: `chud_meter_hlsl`.
            let stem = match game {
                GameId::HaloReach => stem,
                _ => stem.strip_suffix("_hlsl")?,
            };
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
    for game in [GameId::HaloReach, GameId::Halo3, GameId::Halo3Odst] {
        let Some((source, tags)) = kit_source(game).zip(kit_root(game)) else { continue };
        let mut sources = Gen3Sources::new(&crate::host::test_host(), &source);
        let files = chud_files(&tags, game);
        assert!(!files.is_empty(), "{game:?}: no HUD shaders found in the kit");
        for file in files {
            if let Err(error) = chud_pass(&mut sources, &file).and_then(HudPass::of_linked) {
                failures.push(format!("{game:?} {file}: {error}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `hud` as `game`'s kit draws it, settled, with every
/// value as it rests.
fn scene_of(loader: &TagLoader, game: GameId, hud: &mut HudDefinition, globals: &HudGlobals) -> HudScene {
    let tags = kit_root(game).expect("a kit");
    let source = kit_source(game).expect("a kit");
    let mode = ScreenMode::FullscreenWide;
    let mut sources = Gen3Sources::new(&crate::host::test_host(), &source);
    let art = HudArt::load(loader, Some(&tags), hud, globals, mode, &mut |file| {
        let pass = match game {
            GameId::HaloCe => ce_pass(tags.parent().expect("the kit's root"), file),
            _ => chud_pass(&mut sources, file).and_then(HudPass::of_linked),
        };
        pass.map(Arc::new)
    });
    assert!(art.errors.is_empty(), "{game:?}: {:#?}", art.errors);
    for (file, pass) in &art.passes {
        assert!(pass.is_ok(), "{game:?} {file}: {:?}", pass.as_ref().err());
    }
    assert!(!art.images.is_empty(), "{game:?}: no bitmaps read");
    let (values, text) = (Values::default(), HudText::read(loader, tags.parent(), hud, globals));
    let mut texts = HashMap::new();
    for (collection_index, collection) in hud.collections.iter().enumerate() {
        for (widget_index, widget) in collection.widgets.iter().enumerate() {
            if let Some((font, string)) = widget_string(&text, widget, &values)
                && let Some(image) = text.image(font, &string)
            {
                texts.insert((collection_index, widget_index), image);
            }
        }
    }
    build_scene(
        &HudSources { hud, globals, art: &art, texts: &texts },
        &SceneSettings {
            mode,
            hidden: &HiddenLayers::default(),
            states: &default_states(),
            values: &values,
            motion: Motion { animate: false, boot: None, clock: f32::INFINITY },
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
    let mut caches = ResourceCaches::new(gpu, Budget::default());
    let mut renderer = HudRenderer::new(gpu);
    let whole = [0.0, 0.0, size[0] as f32, size[1] as f32];
    // Its pipelines asked for, then drawn with once they are built.
    for frame in 1..=2 {
        renderer.prepare(gpu, &mut caches, &HudFrame { view: 0, scene, whole, clip: whole, target: size, format, frame, owner: None });
        caches.pipelines.wait_idle();
    }
    let notes = renderer.take_notes();
    assert!(notes.is_empty(), "{notes:#?}");
    let report = renderer.report(0, 2).expect("the frame was prepared");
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
        renderer.paint(0, &mut pass);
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
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let Some(source) = kit_source(game) else { continue };
        let loader = kit_loader(&source);
        let mode = ScreenMode::FullscreenWide;
        let (mut hud, globals) = match game {
            GameId::HaloCe => (load_ce_hud(&loader, r"ui\hud\cyborg", mode).expect("the Cyborg's HUD"), ce_hud_globals()),
            GameId::Halo2 => {
                let tag = loader
                    .load(r"ui\hud\masterchief", "new_hud_definition", *b"nhdt")
                    .or_else(|_| loader.load(r"objects\characters\unsc\masterchief\masterchief", "new_hud_definition", *b"nhdt"))
                    .expect("the Master Chief's HUD");
                (read_h2_hud_definition(&tag, mode), h2_hud_globals())
            }
            _ => {
                let path = if game == GameId::Halo3Odst { r"ui\chud\smg_silenced" } else { r"ui\chud\assault_rifle" };
                let tag = loader
                    .load(path, "chud_definition", *b"chdt")
                    .or_else(|_| loader.load(r"ui\chud\assault_rifle", "chud_definition", *b"chdt"))
                    .expect("a weapon's HUD");
                (read_hud_definition(&loader, &tag), read_hud_globals(&loader, 0))
            }
        };
        let scene = scene_of(&loader, game, &mut hud, &globals);
        let lit = lit_pixels(&gpu, &scene);
        eprintln!("{game:?}: {} quads, {lit} pixels", scene.quads.len());
        assert!((200..1280 * 720 / 3).contains(&lit), "{game:?}: {lit} pixels lit");
    }
}
