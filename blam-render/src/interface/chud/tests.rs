//! Kit tests: every HUD shader translates, and each game's HUD draws. A kit
//! not set up is skipped.

use std::path::Path;

use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_sim::interface::chud::chud_definitions::{HudDefinition, ScreenMode};
use blam_sim::interface::chud::chud_globals_definitions::{GLOBALS_PATH, HudGlobals, HudSkin};
use blam_sim::interface::chud::chud_layout::{GameStates, Motion, Values, default_states};
use blam_sim::interface::chud::hud_interfaces_halo1::{CeLook, FLASHLIGHT, ce_hud_globals};
use blam_sim::interface::chud::new_hud_definitions_halo2::h2_hud_globals;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::tag_files::TagKit;
use blam_sim::tag_files::test_kits::{kit, kit_root, tags_under};
use blam_tags::game::GameId;

use super::chud_draw::{Blend, HiddenLayers, HudScene, HudSources, Look, SceneSettings, build_scene};
use super::chud_load::HudArt;
use super::chud_rasterizer::{HudFrame, HudRenderer};
use super::chud_shader_definitions::{HudPass, engine_request};
use super::chud_shaders_halo1::{ce_blend, ce_draw, ce_hud_pass, ce_passes, ce_request};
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
    settled_scene(&HudSources { hud, globals, art: &art }, Look::Game)
}

/// `sources` in `look`, settled, with every value as it rests.
fn settled_scene(sources: &HudSources<'_>, look: Look) -> HudScene {
    build_scene(
        sources,
        &SceneSettings {
            mode: ScreenMode::FullscreenWide,
            hidden: &HiddenLayers::default(),
            states: &default_states(),
            values: &Values::default(),
            motion: Motion { animate: false, boot: None, clock: f32::INFINITY },
            shader_seconds: 0.0,
            look,
            curved: true,
            lowered_crosshair: false,
            background: [0.0; 3],
            crisp_pixels: false,
        },
    )
}

/// A widget whose shader the kit does not have is left out and noted, never
/// drawn as its bare bitmap. The app's own look needs no shader.
#[test]
fn a_hud_without_its_shader_source_draws_no_bitmaps_in_their_place() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let library = ShaderLibrary::new(ShaderLibraryConfig::default());
    let shaders = library.session(TagShaderFiles::new(&tags));
    let mode = ScreenMode::FullscreenWide;
    let hud = tags.runtime::<HudDefinition>((b"unhi", r"ui\hud\cyborg"), &mode).expect("the Cyborg's HUD");
    let globals = ce_hud_globals();
    let mut art = HudArt::load(&tags, &shaders, &hud, &globals, mode);
    art.passes.clear();
    let sources = HudSources { hud: &hud, globals: &globals, art: &art };
    assert!(settled_scene(&sources, Look::Game).quads.is_empty());
    assert!(!settled_scene(&sources, Look::Bitmaps).quads.is_empty());
}

/// Every element of every Halo CE HUD in the kit has a pass of the kit's own
/// shaders and, where it blends several bitmaps, all of them; and a crosshair
/// whose color has no alpha only adds to the picture.
#[test]
fn every_element_of_halo_ces_huds_has_a_pass() {
    let Some((kit, folder)) = kit(GameId::HaloCe).zip(kit_root(GameId::HaloCe)) else { return };
    let library = ShaderLibrary::new(ShaderLibraryConfig::default());
    let tags = kit.tags();
    let shaders = library.session(TagShaderFiles::new(&tags));
    let globals = ce_hud_globals();
    let (mut masks, mut overlays, mut adding) = (0, 0, 0);
    let mut failures = Vec::new();
    for (group, extension) in [(b"wphi", "weapon_hud_interface"), (b"unhi", "unit_hud_interface"), (b"grhi", "grenade_hud_interface")] {
        for path in tags_under(&folder, &folder, extension) {
            for mode in [ScreenMode::FullscreenWide, ScreenMode::Halfscreen] {
                let hud = tags.runtime::<HudDefinition>((group, path.as_str()), &mode).unwrap_or_else(|error| panic!("{path}: {error}"));
                let art = HudArt::load(&tags, &shaders, &hud, &globals, mode);
                failures.extend(art.problems().map(|problem| format!("{path}: {problem}")));
                for (collection, group) in hud.collections.iter().enumerate() {
                    for (index, widget) in group.widgets.iter().enumerate() {
                        let name = &widget.base.name;
                        let look = widget.base.ce.as_ref().unwrap_or_else(|| panic!("{path}: {name} has no look"));
                        for file in ce_passes(look) {
                            if !art.passes.get(&*file).is_some_and(|pass| pass.draw.is_ok()) {
                                failures.push(format!("{path}: {name} has no pass of {file}"));
                            }
                        }
                        match look {
                            CeLook::ScopeMask(_) => masks += 1,
                            CeLook::Multitexture(maps) => {
                                overlays += 1;
                                let wanted = maps.maps().iter().flatten().count();
                                if art.ce_maps.get(&(collection, index)).map_or(0, |maps| maps.len()) != wanted {
                                    failures.push(format!("{path}: {name} lacks a bitmap"));
                                }
                            }
                            CeLook::Tint([red, green, blue, 0.0]) if group.base.name == "crosshair" => {
                                adding += 1;
                                let color = ce_draw(look, &Values::default(), &default_states(), 1.0).vertex_color;
                                assert_eq!(color, [*red, *green, *blue, 0.0], "{path}: {name}");
                                let Blend::Dx9(blend) = ce_blend(look) else { panic!("{path}: {name}'s blend") };
                                assert_eq!((blend.source, blend.destination), (Dx9BlendFactor::One, Dx9BlendFactor::OneMinusSrcAlpha));
                            }
                            CeLook::Tint(_) | CeLook::Meter { .. } => {}
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(masks > 0 && overlays > 0 && adding > 0, "{masks} masks, {overlays} overlays, {adding} adding crosshairs");
}

/// The 25 files of Halo CE's multitexture overlays, of which its tags use one.
#[test]
fn every_multitexture_file_of_halo_ce_makes_a_pass() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let shaders = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
    let mut failures = Vec::new();
    for first in ["add", "sub", "mul", "mul2x", "dot"] {
        for second in ["add", "subtract", "mul", "mul2x", "dot"] {
            let file = format!("screen_multitex_{first}_{second}");
            let pass = shaders.pass(&ce_request(&file)).map_err(|fault| format!("{fault:?}")).and_then(|pass| ce_hud_pass(&file, &pass));
            if let Err(error) = pass {
                failures.push(format!("{file}: {error}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The sniper rifle zoomed in: its scope's mask comes before every other quad
/// and the angle ticks, which fade out unzoomed, show. Over a white picture
/// the mask alone leaves its lens clear, halves what is around it (its blue is
/// 128 there) and blackens the lens's rim. With the flashlight on it lights a
/// dark picture and adds green to it inside the lens.
#[test]
fn halo_ces_sniper_scope_draws_behind_its_hud() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let shaders = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
    let mode = ScreenMode::FullscreenWide;
    let path = r"weapons\sniper rifle\sniper rifle";
    let hud = tags.runtime::<HudDefinition>((b"wphi", path), &mode).expect("the sniper rifle's HUD");
    let globals = ce_hud_globals();
    let art = HudArt::load(&tags, &shaders, &hud, &globals, mode);
    let lit_scene = |states: &GameStates, hidden: &HiddenLayers, values: &Values, background: [f32; 3]| {
        build_scene(
            &HudSources { hud: &hud, globals: &globals, art: &art },
            &SceneSettings {
                mode,
                hidden,
                states,
                values,
                motion: Motion { animate: false, boot: None, clock: f32::INFINITY },
                shader_seconds: 0.0,
                look: Look::Game,
                curved: true,
                lowered_crosshair: false,
                background,
                crisp_pixels: false,
            },
        )
    };
    let scene = |states: &GameStates, hidden: &HiddenLayers| lit_scene(states, hidden, &Values::default(), [1.0; 3]);
    let files = |scene: &HudScene| -> Vec<String> {
        scene.quads.iter().filter_map(|quad| Some(quad.shader.as_ref()?.0.clone())).collect()
    };
    // The secondary map's fade, which the zoom gives: c1's alpha.
    let ticks = |scene: &HudScene| -> Vec<f32> {
        let overlays = scene.quads.iter().filter(|quad| quad.shader.as_ref().is_some_and(|(file, _)| file == "screen_multitex_mul_add"));
        overlays.map(|quad| quad.constants[1].1[3]).collect()
    };
    let all = HiddenLayers::default();
    let rest = scene(&default_states(), &all);
    assert!(!files(&rest).iter().any(|file| file == "screen_effect"));
    assert_eq!(ticks(&rest), [0.0, 0.0]);
    let mut states = default_states();
    states.remove("unzoomed");
    states.insert("zoom lvl 1".to_owned());
    let zoomed = scene(&states, &all);
    assert_eq!(files(&zoomed).iter().position(|file| file == "screen_effect"), Some(0));
    assert_eq!(ticks(&zoomed), [1.0, 1.0]);
    let Ok(gpu) = Gpu::windowless() else {
        eprintln!("halo_ces_sniper_scope_draws_behind_its_hud: no wgpu adapter");
        return;
    };
    let mut but_the_mask = HiddenLayers::default();
    for (collection, group) in hud.collections.iter().enumerate() {
        let others = group.widgets.iter().enumerate().filter(|(_, widget)| !matches!(widget.base.ce, Some(CeLook::ScopeMask(_))));
        but_the_mask.widgets.extend(others.map(|(index, _)| (collection, index)));
    }
    let mask = scene(&states, &but_the_mask);
    assert_eq!(files(&mask), ["screen_effect"]);
    let pixels = drawn_pixels(&gpu, &mask);
    let count = |levels: std::ops::RangeInclusive<u8>| {
        pixels.iter().filter(|pixel| pixel[..3].iter().all(|channel| levels.contains(channel))).count()
    };
    let (clear, halved, black) = (count(250..=255), count(124..=130), count(0..=24));
    // `sniper_scope_mask2` is 1024 by 512, of which 369776 texels are 0, 9661
    // are 255 and the rest 128. It covers 768 by 384 of these 1280 by 720
    // pixels, 0.5625 of a pixel a texel, and its edge covers the rest.
    let near = |count: usize, wanted: f32, share: f32| (count as f32 - wanted).abs() < wanted * share;
    let lens = 369776.0 * 0.5625;
    let rim = 9661.0 * 0.5625;
    let counts = format!("{clear} clear, {halved} halved, {black} black");
    assert!(near(clear, lens, 0.02), "{counts}");
    assert!(near(halved, 1280.0 * 720.0 - lens - rim, 0.02), "{counts}");
    // The rim is thin, so its filtered edges are a good part of it.
    assert!(near(black, rim, 0.4), "{counts}");
    let mut on = Values::default();
    on.0.insert(FLASHLIGHT.to_owned(), 1.0);
    let night = lit_scene(&states, &but_the_mask, &on, [0.25; 3]);
    assert_eq!(files(&night), ["screen_effect light and desaturation"]);
    // 1 - 0.75^4 of every channel, and as much again of green.
    let green = drawn_pixels(&gpu, &night).iter()
        .filter(|[red, green, blue, _]| [red, blue].iter().all(|channel| (170..=179).contains(*channel)) && *green >= 250)
        .count();
    assert!(near(green, lens, 0.02), "{green} lit green");
}

/// How many pixels of a 1280 by 720 picture `scene` lights.
fn lit_pixels(gpu: &Gpu, scene: &HudScene) -> usize {
    drawn_pixels(gpu, scene).iter().filter(|pixel| pixel[..3].iter().any(|channel| *channel > 24)).count()
}

/// The 1280 by 720 picture `scene` draws over black.
fn drawn_pixels(gpu: &Gpu, scene: &HudScene) -> Vec<[u8; 4]> {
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
    pixels.as_chunks::<4>().0.to_vec()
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
            GameId::Halo2Amp | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => continue,
        };
        let scene = scene_of(&kit, &library, &hud, &globals);
        let lit = lit_pixels(&gpu, &scene);
        eprintln!("{game:?}: {} quads, {lit} pixels", scene.quads.len());
        assert!((200..1280 * 720 / 3).contains(&lit), "{game:?}: {lit} pixels lit");
    }
}
