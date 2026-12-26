//! The snapshot, drawn: objects of each game's editing kit through
//! [`Snapshot`] as the viewport takes one, against the view's own pictures
//! ([`WorldShot`]). Without a kit or an adapter every test skips.
//!
//! A snapshot's image is top row first; a [`WorldShot`] picture is bottom row
//! first.

use std::sync::Arc;

use blam_sim::camera::flying_camera::PITCH_LIMIT;
use blam_sim::game::game_rules::GameRules;
use blam_sim::render::render_view::View;
use blam_tags::game::GameId;

use crate::harness::device;
use crate::harness::world_shot::WorldShot;
use crate::main::screenshot::{Snapshot, SnapshotBackground, SnapshotProgress, SnapshotRequest};
use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
use crate::render::render_debug::{OverlayInput, OverlayLines, OverlayVertex};
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_stages::{StageDesc, TargetRef};
use crate::render::render_studio::{Backdrop, StudioInput};
use crate::render::views::render_view::ViewportResources;
use crate::render::views::render_view_frame::{OwnerId, ViewId, ViewInput, ViewState};

/// An object of each game, and its group.
const MODELS: &[(GameId, &[u8; 4], &str)] = &[
    (GameId::HaloCe, b"vehi", r"vehicles\scorpion\scorpion"),
    (GameId::HaloCe, b"bipd", r"characters\cyborg\cyborg"),
    (GameId::Halo2, b"bipd", r"objects\characters\masterchief\masterchief"),
    (GameId::Halo3, b"bipd", r"objects\characters\masterchief\masterchief"),
    (GameId::HaloReach, b"bipd", r"objects\characters\spartans\spartans"),
    (GameId::HaloReach, b"vehi", r"objects\vehicles\human\warthog\warthog"),
    (GameId::Halo4, b"bipd", r"objects\characters\storm_masterchief\storm_masterchief"),
    // A hologram: its own surface, bloom and combine.
    (GameId::Halo4, b"bipd", r"objects\characters\storm_cortana\storm_cortana"),
];

const SIZE: [u32; 2] = [640, 360];

/// The tile limit that makes a still at twice [`SIZE`] draw in tiles. No
/// smaller than the view: a device that draws the view makes textures of its
/// size, and a still holds the bloom built at the view's size.
const TILE: u32 = SIZE[0];

/// The object at 1.5 s, and the camera its page opens with, gone a little
/// round the object: it still looks at the object's middle. (Turned in place,
/// the camera framing a small model such as Halo CE's cyborg sees nearly
/// none of it.)
fn object(game: GameId, group: [u8; 4], tag: &str) -> Option<(WorldShot, View)> {
    let group = &group;
    let mut shot = WorldShot::object(game, (group, tag))?;
    shot.advance_to(1.5);
    let mut camera = shot.opening_camera();
    camera.orbit(shot.preview.world.assets.bounds.center(), 0.6, 0.0, PITCH_LIMIT);
    let view = camera.view(GameRules::of(Some(game)).camera, SIZE);
    Some((shot, view))
}

/// `shot`'s input from `view`, its page as `change` leaves it.
fn input(shot: &WorldShot, view: View, change: impl FnOnce(&mut StudioInput)) -> ViewInput {
    let mut input = shot.input(view);
    let mut studio = (*input.studio.clone().expect("an object's page")).clone();
    change(&mut studio);
    input.studio = Some(Arc::new(studio));
    input
}

/// The snapshot of `input` at `size`, as the viewport takes it: tiles no
/// larger than `tile` where it is given. RGBA8, top row first.
fn snapshot(shot: &WorldShot, input: &ViewInput, size: [u32; 2], background: SnapshotBackground, tile: Option<u32>) -> Vec<u8> {
    let gpu = device::gpu().expect("the shot has an adapter");
    let world = &shot.preview.world;
    let mut host = ViewportResources::new(gpu, LDR_FORMAT);
    let mut state = ViewState::new(ViewId(1), OwnerId(1), world);
    // The view has shown frames before its snapshot: its exposure is the one
    // it came to rest at (an object's page snaps to it on its second frame,
    // once the first brought the camera effects; Halo 4's is not the first
    // frame's 0 stops). The snapshot holds it.
    let graph = GraphCaps::of(gpu, wgpu::TextureFormat::Rgba16Float, input.view.size);
    let mut frame = world.view_frame(&mut state, input, &graph);
    for _ in 0..8 {
        if frame.exposure.settled {
            break;
        }
        frame = world.view_frame(&mut state, input, &graph);
    }
    assert!(frame.exposure.settled, "the view's exposure comes to rest before its snapshot");
    let hdr = frame.stages.hdr;
    let mut caps = host.snapshot_caps(hdr);
    if let Some(side) = tile {
        caps.max_texture_side = side;
    }
    let mut snapshot = Snapshot::start(world, &state, input, SnapshotRequest { size, background }, &caps);
    for app_frame in 1..100_000 {
        host.begin_app_frame(app_frame, &[]);
        match snapshot.advance(world, &mut host) {
            SnapshotProgress::Drawing { .. } => std::thread::sleep(std::time::Duration::from_millis(1)),
            SnapshotProgress::Done { size: done, rgba, notes } => {
                assert_eq!(done, size);
                assert_eq!(rgba.len(), (size[0] * size[1] * 4) as usize);
                assert!(notes.is_empty(), "the snapshot lacks something: {notes:?}");
                return rgba;
            }
            SnapshotProgress::Failed(why) => panic!("the snapshot failed: {why}"),
        }
    }
    panic!("the snapshot never finished");
}

/// The pixel of a picture (bottom row first) under pixel `at` of an image
/// (top row first).
fn stored(at: usize, [width, height]: [u32; 2]) -> usize {
    let (width, height) = (width as usize, height as usize);
    (height - 1 - at / width) * width + at % width
}

/// A hologram's body: the pixels of its surface (`HologramSurface`, which
/// its material passes draw before the combine and the composite lay it over
/// the frame) whose alpha, the body's mask, is at least a half. Drawn without
/// the crop's scissor, so that a scissor in the wrong place cannot hide the
/// body from the count (Cortana's sphere holds all of her, so the game's crop
/// does). None for a model the frame draws without a hologram.
///
/// A hologram is see-through, so it is not judged by opaque pixels: the
/// composite (`hologram_composite`, one and one minus source alpha) lays it
/// over the frame by its alpha, and the combine scales that alpha by its noise
/// overlay first (`final_composite_hologram`, at least 0.75 of it at the
/// noise intensity 0.25 of `globals\materials\final_combine_hologram`), and
/// the composite keeps what is above 12/255 (both as the kit's shader source,
/// Halo 2 Anniversary's, has them). A body pixel of alpha a half or more
/// covers at least [`SHOWS`] of the background.
///
/// The surface's stages are told by what they write, not by their id: Halo
/// CE's shields are `StageId::Hologram` stages too, drawn straight onto the
/// picture without a surface.
fn hologram_body(shot: &mut WorldShot, input: &ViewInput) -> Option<usize> {
    hologram_mask(shot, input).map(|mask| mask.iter().filter(|&&body| body).count())
}

/// Where [`hologram_body`] is: per pixel of the view's picture (the surface
/// is the view's size, rows as the picture's, bottom first), whether it is
/// the body.
fn hologram_mask(shot: &mut WorldShot, input: &ViewInput) -> Option<Vec<bool>> {
    let draws_surface = |stage: &StageDesc| stage.id == StageId::Hologram && stage.targets.color.contains(&TargetRef::Frame(TargetId::HologramSurface));
    let frame = shot.frame(input);
    if !frame.stages.stages.iter().any(draws_surface) {
        return None;
    }
    let surface = shot.target_changed(input, TargetId::HologramSurface, |frame| {
        for stage in frame.stages.stages.iter_mut().filter(|stage| draws_surface(stage)) {
            stage.scissor = None;
        }
    });
    Some(surface.chunks(4).map(|texel| texel[3] >= 0.5).collect())
}

/// The share of the background a hologram's body pixel covers at least
/// ([`hologram_body`]): the background shows through at most nine tenths.
const SHOWS: f32 = 0.1;

/// Premultiplied, as compositing reads it.
fn premultiplied(rgba: &[u8]) -> Vec<u8> {
    rgba.chunks(4)
        .flat_map(|pixel| {
            let alpha = u16::from(pixel[3]);
            [0, 1, 2].map(|channel| ((u16::from(pixel[channel]) * alpha + 127) / 255) as u8).into_iter().chain([pixel[3]])
        })
        .collect()
}

/// The matte's premise, on each game's models with the bloom left out (the
/// snapshot holds the bloom of the frame on black for every layer, see
/// `screenshot.rs`): each pixel is `C + T · background`, so the picture on
/// mid grey is halfway between those on black and on white, to the eight-bit
/// target's rounding.
#[test]
fn every_games_frame_is_linear_in_its_background() {
    let mut ran = 0;
    for &(game, group, tag) in MODELS {
        let Some((mut shot, view)) = object(game, *group, tag) else { continue };
        let page = input(&shot, view, |studio| studio.switches.bloom = false);
        let body = hologram_body(&mut shot, &page);
        let on = |shot: &mut WorldShot, grey: f32| -> Vec<f32> {
            let input = input(shot, view, |studio| {
                studio.backdrop = Backdrop::Theme([grey; 3]);
                studio.switches.bloom = false;
            });
            shot.draw(&input).ldr.iter().map(|&byte| f32::from(byte) / 255.0).collect()
        };
        let (black, grey, white) = (on(&mut shot, 0.0), on(&mut shot, 0.5), on(&mut shot, 1.0));
        let covered = black.chunks(4).zip(white.chunks(4)).filter(|(b, w)| (0..3).any(|c| w[c] - b[c] < 0.99)).count();
        let mut worst = 0.0f32;
        for (at, ((b, g), w)) in black.iter().zip(&grey).zip(&white).enumerate() {
            // Alpha is the targets' own; white clamps.
            if at % 4 == 3 || *w >= 1.0 {
                continue;
            }
            worst = worst.max((g - (b + w) / 2.0).abs());
        }
        eprintln!("{game:?} {tag}: {covered} pixels cover; worst {worst} off linear");
        match body {
            // A hologram: what covers is its body, wherever the page's camera
            // puts it (one under a radius of 1 is framed as one of 1, so
            // Cortana, 0.6 tall, covers some 1000 pixels in all).
            Some(body) => {
                let shown = black.chunks(4).zip(white.chunks(4)).filter(|(b, w)| (0..3).map(|c| w[c] - b[c]).sum::<f32>() / 3.0 <= 1.0 - SHOWS).count();
                eprintln!("{game:?} {tag}: a hologram: its body {body} pixels on its surface, {shown} covering a tenth of the background or more");
                assert!(body > 0, "{game:?} {tag}: the hologram's surface has no body");
                assert!(shown * 10 >= body * 9, "{game:?} {tag}: of the hologram's body of {body} pixels, {shown} cover the background");
            }
            None => assert!(covered >= 1000, "{game:?} {tag}: the model drew only {covered} pixels"),
        }
        assert!(worst <= 2.5 / 255.0, "{game:?} {tag}: {worst} off linear");
        ran += 1;
    }
    eprintln!("ran {ran}");
}

/// The snapshot on a clear background: where nothing covers the background
/// and no light is added, it is clear; the bloom past Halo 3's Master Chief's
/// outline is kept as cover, where with bloom off (the control) nothing
/// glows past it.
#[test]
fn the_snapshot_has_no_background_and_keeps_the_glow() {
    let Some((mut shot, view)) = object(GameId::Halo3, *b"bipd", r"objects\characters\masterchief\masterchief") else { return };
    let render = |shot: &mut WorldShot, grey: f32, bloom: bool| -> Vec<u8> {
        let input = input(shot, view, |studio| {
            studio.backdrop = Backdrop::Theme([grey; 3]);
            studio.switches.bloom = bloom;
        });
        shot.draw(&input).ldr
    };
    let (plain_black, plain_white) = (render(&mut shot, 0.0, false), render(&mut shot, 1.0, false));
    let image = snapshot(&shot, &input(&shot, view, |studio| studio.switches.bloom = true), SIZE, SnapshotBackground::Transparent, None);
    let plain = snapshot(&shot, &input(&shot, view, |studio| studio.switches.bloom = false), SIZE, SnapshotBackground::Transparent, None);
    let background = |black: &[u8], white: &[u8]| (0..3).all(|c| white[c] == 255 && black[c] == 0);
    let (mut clear, mut glowing, mut plain_glowing) = (0, 0, 0);
    for at in 0..(SIZE[0] * SIZE[1]) as usize {
        let render = stored(at, SIZE) * 4;
        if !background(&plain_black[render..render + 4], &plain_white[render..render + 4]) {
            continue;
        }
        // Past the outline: with bloom off the background shows whole.
        clear += usize::from(plain[at * 4..at * 4 + 4] == [0, 0, 0, 0]);
        glowing += usize::from(image[at * 4 + 3] > 0);
        plain_glowing += usize::from(plain[at * 4 + 3] > 0);
    }
    eprintln!("{clear} clear, {glowing} glowing past the outline, {plain_glowing} with bloom off");
    assert!(clear > (SIZE[0] * SIZE[1] / 2) as usize, "most of the frame is clear: {clear}");
    assert!(glowing > 1000, "the bloom past his outline is kept: {glowing}");
    assert_eq!(plain_glowing, 0, "with bloom off, nothing glows past his outline");
}

/// The snapshot's tile draws the bloom held from the whole frame through the
/// whole window: on the scene's own background it is the view's own picture,
/// bloom and all, to a step of rounding. Control: the view turned a little
/// is not. A hologram, see-through and small, is too little of the picture
/// for a turn to move a hundredth of it: its control is the view turned
/// round so that the hologram leaves it, and that picture is off the
/// snapshot, by the check's own step, at nine tenths of the hologram's body
/// ([`hologram_mask`]), and at more pixels than the check lets by.
#[test]
fn a_held_bloom_draws_the_frame_that_built_it() {
    for &(game, group, tag) in MODELS {
        let Some((mut shot, view)) = object(game, *group, tag) else { continue };
        let page = |studio: &mut StudioInput| studio.switches.bloom = true;
        let first = input(&shot, view, page);
        let mask = hologram_mask(&mut shot, &first);
        let own = shot.draw(&input(&shot, view, page)).ldr;
        let image = snapshot(&shot, &input(&shot, view, page), SIZE, SnapshotBackground::Scene, None);
        let mut turned = view;
        match mask {
            // A half turn about the camera's own up: the hologram is behind
            // the eye.
            Some(_) => {
                for column in &mut turned.view {
                    column[0] = -column[0];
                    column[2] = -column[2];
                }
                turned.forward = turned.forward.map(|axis| -axis);
            }
            None => {
                let yaw = 0.3f32;
                let (s, c) = yaw.sin_cos();
                for column in &mut turned.view {
                    let [x, y] = [column[0], column[1]];
                    column[0] = c * x - s * y;
                    column[1] = s * x + c * y;
                }
            }
        }
        let control = shot.draw(&input(&shot, turned, page)).ldr;
        let (mut off, mut control_off, mut body, mut body_off) = (0, 0, 0, 0);
        for at in 0..(SIZE[0] * SIZE[1]) as usize {
            let render = stored(at, SIZE) * 4;
            let step = |picture: &[u8]| (0..3).map(|channel| image[at * 4 + channel].abs_diff(picture[render + channel])).max().unwrap_or(0);
            off += usize::from(step(&own) > 2);
            control_off += usize::from(step(&control) > 8);
            if mask.as_ref().is_some_and(|mask| mask[render / 4]) {
                body += 1;
                body_off += usize::from(step(&control) > 2);
            }
        }
        let pixels = (SIZE[0] * SIZE[1]) as usize;
        eprintln!("{game:?} {tag}: {off} pixels off the view's own picture; the turned control at {control_off}");
        assert!(off * 1000 <= pixels, "{game:?} {tag}: the snapshot is off the view's picture at {off} pixels");
        match mask {
            Some(_) => {
                eprintln!("{game:?} {tag}: a hologram: the control turned away from it off at {body_off} of its body of {body} pixels");
                assert!(body > 0, "{game:?} {tag}: the hologram's surface has no body");
                assert!(body_off * 10 >= body * 9, "{game:?} {tag}: the control turned away from the hologram is off at only {body_off} of its body of {body} pixels");
                assert!(body_off * 1000 > pixels, "{game:?} {tag}: the control turned away from the hologram is off at only {body_off} pixels: the check cannot tell a wrong picture");
            }
            None => assert!(control_off * 100 > pixels, "{game:?} {tag}: the turned control matched: the check cannot tell a wrong picture"),
        }
    }
}

/// A snapshot reads the world and draws from a view of its own: the view's
/// next picture is the one it would have been without it. Control: the world
/// stepped on a moment changes some model's picture.
#[test]
fn a_snapshot_leaves_the_simulations_where_the_frame_on_screen_left_them() {
    let (mut ran, mut moving) = (0, 0);
    for &(game, group, tag) in MODELS {
        let Some((mut shot, view)) = object(game, *group, tag) else { continue };
        let before = shot.draw(&shot.input(view)).ldr;
        let _ = snapshot(&shot, &shot.input(view), SIZE, SnapshotBackground::Transparent, None);
        let after = shot.draw(&shot.input(view)).ldr;
        assert!(after == before, "{game:?} {tag}: the picture after a snapshot changed");
        shot.advance_to(1.6);
        moving += usize::from(shot.draw(&shot.input(view)).ldr != before);
        ran += 1;
    }
    eprintln!("ran {ran}; {moving} change when the world steps on");
    if ran > 0 {
        assert!(moving > 0, "the comparison sees no model that moves");
    }
}

/// The snapshot's picture is the view's own: where the snapshot is opaque,
/// it is the picture on black, to a step of rounding. Control: the view
/// turned a little is not, at many of those pixels.
#[test]
fn the_snapshots_render_is_the_viewports_frame() {
    for &(game, group, tag) in MODELS {
        let Some((mut shot, view)) = object(game, *group, tag) else { continue };
        let black = |studio: &mut StudioInput| studio.backdrop = Backdrop::Theme([0.0; 3]);
        let page = input(&shot, view, black);
        let body = hologram_body(&mut shot, &page);
        let image = snapshot(&shot, &page, SIZE, SnapshotBackground::Transparent, None);
        // Straight colour times alpha is the picture on black, at any alpha.
        let shown = premultiplied(&image);
        let viewport = shot.draw(&page).ldr;
        let mut turned = view;
        turned.position[2] += 0.3;
        turned.view[3][1] -= 0.3;
        let control = shot.draw(&input(&shot, turned, black)).ldr;
        // An opaque model is judged where it is opaque; a hologram, which is
        // see-through, where it covers a tenth of the background or more
        // ([`hologram_body`]).
        let least = if body.is_some() { (SHOWS * 255.0).round() as u8 } else { 255 };
        let (mut opaque, mut worst, mut control_off) = (0, 0u8, 0);
        for at in 0..(SIZE[0] * SIZE[1]) as usize {
            if image[at * 4 + 3] < least {
                continue;
            }
            opaque += 1;
            let render = stored(at, SIZE) * 4;
            let off = |picture: &[u8]| (0..3).map(|channel| shown[at * 4 + channel].abs_diff(picture[render + channel])).max().unwrap_or(0);
            worst = worst.max(off(&viewport));
            control_off += usize::from(off(&control) > 8);
        }
        eprintln!("{game:?} {tag}: {opaque} covering (alpha {least} or more); worst {worst}; the control off at {control_off}");
        match body {
            Some(body) => {
                eprintln!("{game:?} {tag}: a hologram: its body {body} pixels on its surface");
                assert!(body > 0, "{game:?} {tag}: the hologram's surface has no body");
                assert!(opaque * 10 >= body * 9, "{game:?} {tag}: of the hologram's body of {body} pixels, {opaque} cover in the snapshot");
            }
            None => assert!(opaque > 1000, "{game:?} {tag}: only {opaque} opaque pixels"),
        }
        assert!(worst <= 2, "{game:?} {tag}: off the view's picture by {worst}");
        assert!(control_off * 10 > opaque, "{game:?} {tag}: the control matched: the check cannot tell a wrong picture");
    }
}

/// A square of helper triangles drawn on top, over the top left corner of
/// the view: its corners in the world, a little in front of the eye.
fn corner_helper(view: &View) -> Arc<OverlayInput> {
    let m = view.view;
    let (right, up) = ([m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]]);
    let at = |x: f32, y: f32| -> [f32; 3] {
        let (wide, high) = (x / view.projection[0][0], y / view.projection[1][1]);
        std::array::from_fn(|axis| view.position[axis] + 0.5 * (view.forward[axis] + right[axis] * wide + up[axis] * high))
    };
    let color = [255, 128, 0, 255];
    let corners = [at(-0.95, 0.95), at(-0.75, 0.95), at(-0.75, 0.75), at(-0.95, 0.75)];
    let triangles = [0, 1, 2, 0, 2, 3].map(|corner| OverlayVertex { position: corners[corner], color }).to_vec();
    Arc::new(OverlayInput { on_top: Some(Arc::new(OverlayLines { vertices: Vec::new(), triangles, write_depth: false })), revision: 1, ..OverlayInput::default() })
}

/// The pixel `(x, y)` (from the top left) of an image `size` across.
fn pixel(image: &[u8], size: [u32; 2], x: u32, y: u32) -> &[u8] {
    let at = ((y * size[0] + x) * 4) as usize;
    &image[at..at + 4]
}

/// The view's helpers are in the snapshot as on screen, over the frame: a
/// square drawn on top over the top left corner is there in its own colour,
/// opaque. The controls: with bloom off the snapshot beside it is clear, and
/// with bloom on, whose glow may reach that far, it is as without the helper.
#[test]
fn the_snapshot_has_the_helpers_shown_over_the_frame() {
    let Some((shot, view)) = object(GameId::Halo3, *b"bipd", r"objects\characters\masterchief\masterchief") else { return };
    let shown = |bloom: bool, helper: bool| {
        let mut input = input(&shot, view, |studio| studio.switches.bloom = bloom);
        if helper {
            input.overlay = corner_helper(&view);
        }
        snapshot(&shot, &input, SIZE, SnapshotBackground::Transparent, None)
    };
    // The square spans 2.5 % to 12.5 % of the picture from its top left.
    let [x, y] = SIZE.map(|side| side * 3 / 40);
    let beside = SIZE[0] * 9 / 40;
    let (plain, glowing) = (shown(false, true), shown(true, true));
    for image in [&plain, &glowing] {
        let inside = pixel(image, SIZE, x, y);
        assert!(inside[3] == 255 && inside[..3].iter().zip([255u8, 128, 0]).all(|(a, b)| a.abs_diff(b) <= 2), "the helper, whole: {inside:?}");
    }
    assert_eq!(pixel(&plain, SIZE, beside, y), [0, 0, 0, 0], "beside it, clear");
    assert_eq!(pixel(&glowing, SIZE, beside, y), pixel(&shown(true, false), SIZE, beside, y), "beside it, the glow alone");
}

/// A tiled snapshot puts the helpers on the pixels an untiled one does: they
/// are cut with the tiles' window, never zoomed with them.
#[test]
fn a_tiled_snapshot_puts_the_helpers_where_an_untiled_one_does() {
    let Some((shot, view)) = object(GameId::Halo3, *b"bipd", r"objects\characters\masterchief\masterchief") else { return };
    let mut with = shot.input(view);
    with.overlay = corner_helper(&view);
    let size = SIZE.map(|side| side * 2);
    let whole = snapshot(&shot, &with, size, SnapshotBackground::Transparent, None);
    let tiled = snapshot(&shot, &with, size, SnapshotBackground::Transparent, Some(TILE));
    for (x, y) in [(size[0] * 21 / 800, size[1] * 21 / 800), (size[0] * 3 / 40, size[1] * 3 / 40), (size[0] * 99 / 800, size[1] * 99 / 800)] {
        for (image, name) in [(&whole, "untiled"), (&tiled, "tiled")] {
            let at = pixel(image, size, x, y);
            assert!(at[3] == 255 && at[..3].iter().zip([255u8, 128, 0]).all(|(a, b)| a.abs_diff(b) <= 2), "{name} helper at ({x}, {y}): {at:?}");
        }
    }
    let (x, y) = (size[0] * 11 / 80, size[1] * 3 / 40);
    let off = pixel(&tiled, size, x, y).iter().zip(pixel(&whole, size, x, y)).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(off <= Some(8), "beside it, as untiled");
}

/// A snapshot at 2× is the same picture as at 1×, with more pixels: halved,
/// it matches the 1× one, its bloom as wide relative to the picture.
#[test]
fn a_snapshot_at_twice_the_size_is_the_same_picture() {
    for &(game, group, tag) in MODELS {
        let Some((shot, view)) = object(game, *group, tag) else { continue };
        let input = shot.input(view);
        let one = snapshot(&shot, &input, SIZE, SnapshotBackground::Transparent, None);
        let double = SIZE.map(|side| side * 2);
        let two = snapshot(&shot, &input, double, SnapshotBackground::Transparent, None);
        let (one, two) = (premultiplied(&one), premultiplied(&two));
        let (mut difference, mut glow_one, mut glow_two) = (0.0f64, 0.0f64, 0.0f64);
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let mut halved = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let at = (((2 * y + dy) * double[0] + 2 * x + dx) * 4) as usize;
                    for channel in 0..4 {
                        halved[channel] += f32::from(two[at + channel]) / 255.0 / 4.0;
                    }
                }
                let at = ((y * SIZE[0] + x) * 4) as usize;
                let small: [f32; 4] = std::array::from_fn(|channel| f32::from(one[at + channel]) / 255.0);
                difference += small.iter().zip(halved).map(|(a, b)| f64::from((a - b).abs())).sum::<f64>();
                if small[3] < 0.2 {
                    glow_one += f64::from(small[3]);
                }
                if halved[3] < 0.2 {
                    glow_two += f64::from(halved[3]);
                }
            }
        }
        let mean = difference / f64::from(SIZE[0] * SIZE[1] * 4);
        eprintln!("{game:?} {tag}: mean difference {mean:.5}; faint cover {glow_one:.0} at 1×, {glow_two:.0} at 2× halved");
        assert!(mean <= 0.01, "{game:?} {tag}: mean difference {mean:.5}");
        let (low, high) = (glow_one.min(glow_two), glow_one.max(glow_two));
        assert!(high <= 20.0 || low >= high * 0.8, "{game:?} {tag}: faint cover {glow_one:.0} at 1× but {glow_two:.0} at 2×");
    }
}

/// A snapshot drawn in tiles, each a window of the picture with the bloom
/// held from the whole of it, is the snapshot drawn whole: no seam, no tile's
/// own bloom. An edge's coverage may flip a pixel here and there.
#[test]
fn a_snapshot_drawn_in_tiles_is_the_snapshot_drawn_whole() {
    for &(game, group, tag) in MODELS {
        let Some((shot, view)) = object(game, *group, tag) else { continue };
        let input = shot.input(view);
        let size = SIZE.map(|side| side * 2);
        let whole = premultiplied(&snapshot(&shot, &input, size, SnapshotBackground::Transparent, None));
        let tiled = premultiplied(&snapshot(&shot, &input, size, SnapshotBackground::Transparent, Some(TILE)));
        let differences: Vec<u8> = whole.iter().zip(&tiled).map(|(a, b)| a.abs_diff(*b)).collect();
        let small: Vec<u8> = differences.as_chunks::<4>().0.iter().filter(|pixel| pixel.iter().all(|&d| d <= 8)).flatten().copied().collect();
        let mean = small.iter().map(|&d| f64::from(d)).sum::<f64>() / small.len().max(1) as f64;
        let big = differences.as_chunks::<4>().0.iter().filter(|pixel| pixel.iter().any(|&d| d > 8)).count();
        let pixels = (size[0] * size[1]) as usize;
        eprintln!("{game:?} {tag}: mean {mean:.4}; {big} pixels off by more than 8");
        assert!(mean <= 0.002 && big * 10_000 <= pixels, "{game:?} {tag}: tiles differ from whole by mean {mean:.4}, {big} pixels");
    }
}
