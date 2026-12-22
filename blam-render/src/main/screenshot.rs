//! Ares `main/screenshot` (`screenshot_render`, `screenshot_multiple`): a picture larger than the GPU draws at
//! once drawn in tiles ([`snapshot_tiles`], each through its window of the camera, its kept inside placed with
//! [`place_tile`]), and the matte ([`Matte`], `snapshot_matte.frag` in WGSL): the frame drawn on black and on
//! white made into straight colour and alpha, read back top row first. The renderer's pictures are stored bottom
//! row first (its vertex stages flip clip y), so the matte flips them back.
//!
//! The app advances the still once per app frame and receives top-first RGBA
//! rows after the last tile maps.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::render::render_view::View;

use crate::main::load_pool::panic_detail;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_render_targets::{DEPTH_FORMAT, HDR_FORMAT, LDR_FORMAT, hdr_target_format};
use crate::rasterizer::{Gpu, GpuTexture};
use crate::render::render::{DrawCx, FrameState, FrameStore, ViewOutput};
use crate::render::render_frame_graph::{GraphCaps, texture_bytes};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::FrameContext;
use crate::render::render_layer_filter::Layer;
use crate::render::render_record::{finish, make_target};
use crate::render::render_rules::RenderRules;
use crate::render::render_stages::{Content, FrameHook, HdrFormat, HookContext, Read, StageDesc, StageView, TargetRef};
use crate::render::render_studio::Backdrop;
use crate::render::render_target_pool::TargetPool;
use crate::render::render_view_features::ScreenEffectView;
use crate::render::render_world::{RenderWorld, WorldRef};
use crate::render::views::render_view::{Lent, ViewportResources, graph_errors};
use crate::render::views::render_view_frame::{FramePacket, GameView, ViewInput, ViewState};


/// The largest tile a snapshot draws, as GL's `TILE_LIMIT`.
const TILE_LIMIT: i32 = 4096;

/// The largest side a snapshot draws at once on `gpu`: its 2D texture
/// limit, or [`TILE_LIMIT`]. A larger snapshot is drawn in tiles.
fn snapshot_size_limit(gpu: &Gpu) -> i32 {
    i32::try_from(gpu.limits.max_texture_dimension_2d).unwrap_or(i32::MAX).min(TILE_LIMIT)
}

/// One tile of a snapshot, in pixels of the whole image from its
/// bottom-left corner (as GL counts): what is drawn, margin and all, and the
/// inside of it that goes into the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotTile {
    /// `[x, y, width, height]`.
    pub drawn: [i32; 4],
    pub kept: [i32; 4],
}

/// The tiles that cover an image of `size`, none wider or taller than
/// `limit`: GL's `snapshot_tiles` (one, the whole image, when it fits; else
/// a grid whose insides meet edge to edge, each drawn with `margin` more on
/// every side within the image). Whether the image may be made at all is the
/// caller's to say first.
fn snapshot_tiles(size: [i32; 2], limit: i32, margin: i32) -> Result<Vec<SnapshotTile>, String> {
    let [width, height] = size;
    if width <= limit && height <= limit {
        let whole = [0, 0, width, height];
        return Ok(vec![SnapshotTile { drawn: whole, kept: whole }]);
    }
    let inside = limit - 2 * margin;
    if inside < 64 {
        return Err(format!("{width} × {height} is too large to draw in tiles of {limit} pixels"));
    }
    let mut tiles = Vec::new();
    let columns = (width as usize).div_ceil(inside as usize);
    let rows = (height as usize).div_ceil(inside as usize);
    let count = columns.checked_mul(rows).filter(|&count| count <= u32::MAX as usize)
        .ok_or("too many snapshot tiles")?;
    tiles.try_reserve_exact(count).map_err(|err| format!("allocating the snapshot tiles: {err}"))?;
    let mut y = 0;
    while y < height {
        let kept_height = inside.min(height - y);
        let mut x = 0;
        while x < width {
            let kept_width = inside.min(width - x);
            let (left, bottom) = ((x - margin).max(0), (y - margin).max(0));
            let (right, top) = ((x + kept_width + margin).min(width), (y + kept_height + margin).min(height));
            tiles.push(SnapshotTile { drawn: [left, bottom, right - left, top - bottom], kept: [x, y, kept_width, kept_height] });
            x += kept_width;
        }
        y += kept_height;
    }
    Ok(tiles)
}

/// `tile`'s kept inside, from `image` (the tile drawn, `image_width` pixels wide, top row first), into
/// `rgba`, the whole image's, top row first: GL's `place_tile`.
fn place_tile(rgba: &mut [u8], size: [i32; 2], tile: &SnapshotTile, image: &[u8], stride: usize, bottom_first: bool) {
    let (width, height) = (size[0] as usize, size[1] as usize);
    let [drawn_x, drawn_y, _, drawn_h] = tile.drawn.map(|edge| edge as usize);
    let [kept_x, kept_y, kept_w, kept_h] = tile.kept.map(|edge| edge as usize);
    let drawn_top = drawn_y + drawn_h;
    for row in 0..kept_h {
        let from_bottom = kept_y + kept_h - 1 - row;
        let whole_row = height - 1 - from_bottom;
        let tile_row = if bottom_first { from_bottom - drawn_y } else { drawn_top - 1 - from_bottom };
        let from = tile_row * stride + (kept_x - drawn_x) * 4;
        let to = (whole_row * width + kept_x) * 4;
        rgba[to..to + kept_w * 4].copy_from_slice(&image[from..from + kept_w * 4]);
    }
}

/// The matte, `snapshot_matte.frag`: the frame on black and on white, each
/// pixel `C + T · background`, into straight colour and alpha; rows flipped
/// to top first.
const MATTE_WGSL: &str = r#"
@group(0) @binding(0) var black: texture_2d<f32>;
@group(0) @binding(1) var white: texture_2d<f32>;

@vertex
fn vs_matte(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_matte(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(black));
    var at = vec2<i32>(frag.xy);
    at.y = size.y - 1 - at.y;
    let c = max(textureLoad(black, at, 0).rgb, vec3<f32>(0.0));
    let t = clamp(textureLoad(white, at, 0).rgb - c, vec3<f32>(0.0), vec3<f32>(1.0));
    let cover = 1.0 - (t.r + t.g + t.b) / 3.0;
    let alpha = clamp(max(cover, max(c.r, max(c.g, c.b))), 0.0, 1.0);
    if (alpha < 0.5 / 255.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(clamp(c / alpha, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
"#;

const PICTURE_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT
    .union(wgpu::TextureUsages::TEXTURE_BINDING)
    .union(wgpu::TextureUsages::COPY_DST)
    .union(wgpu::TextureUsages::COPY_SRC);

/// A pass onto `view` that loads it (`clear: None`) or clears it to grey
/// `clear` with alpha 0, as GL's `draw_on` clears.
pub(crate) fn picture_pass<'e>(encoder: &'e mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &str, clear: Option<f64>) -> wgpu::RenderPass<'e> {
    let load = match clear {
        Some(value) => wgpu::LoadOp::Clear(wgpu::Color { r: value, g: value, b: value, a: 0.0 }),
        None => wgpu::LoadOp::Load,
    };
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// The matte's pipeline.
struct Matte {
    pipeline: wgpu::RenderPipeline,
}

impl Matte {
    fn new(gpu: &Gpu) -> Self {
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("snapshot matte"), source: wgpu::ShaderSource::Wgsl(MATTE_WGSL.into()) });
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("snapshot matte"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_matte"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_matte"),
                targets: &[Some(wgpu::ColorTargetState { format: LDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline }
    }

    fn record(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, black: &GpuTexture, white: &GpuTexture, out: &GpuTexture) {
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("snapshot matte"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&black.view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&white.view) },
            ],
        });
        let mut pass = picture_pass(encoder, &out.view, "snapshot matte", Some(0.0));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotBackground {
    Scene,
    Transparent,
}

pub struct SnapshotRequest {
    pub size: [u32; 2],
    pub background: SnapshotBackground,
}

pub enum SnapshotProgress {
    Drawing { done: u32, total: u32 },
    Done { size: [u32; 2], rgba: Vec<u8> },
    Failed(String),
}

/// A still owns its frame packets; edits and simulation after the shutter do
/// not change what another tile sees.
pub struct Snapshot {
    result: Result<Capture, String>,
}

struct Capture {
    size: [i32; 2],
    tiles: Vec<SnapshotTile>,
    frames: BTreeMap<[u32; 2], Vec<Recipe>>,
    whole: Option<Vec<Recipe>>,
    bloom: Vec<Option<GpuTexture>>,
    matte: Option<Matte>,
    rgba: Vec<u8>,
    readback: Option<TileReadback>,
    done: usize,
    app_frame: Option<u64>,
    accounted: Option<u64>,
    device: Option<u64>,
}

struct Recipe {
    packet: FramePacket,
    projection: [[f32; 4]; 4],
    stage_cameras: Vec<StageCamera>,
    held_bloom: Option<(usize, Arc<Mutex<Option<GpuTexture>>>)>,
}

/// Stages in a recipe can share the same view and visible slots. Keep that
/// sharing when changing their projection for a tile.
struct StageCamera {
    stages: Vec<usize>,
    whole: View,
}

impl Snapshot {
    pub fn start(world: &RenderWorld, state: &ViewState, input: &ViewInput, request: SnapshotRequest) -> Self {
        let result = catch_unwind(AssertUnwindSafe(|| Capture::new(world, state, input, request)))
            .unwrap_or_else(|panic| Err(format!("preparing the snapshot crashed: {}", panic_detail(&*panic))));
        Self { result }
    }

    pub fn advance(&mut self, _world: &RenderWorld, viewport: &mut ViewportResources) -> SnapshotProgress {
        let result = catch_unwind(AssertUnwindSafe(|| {
            let capture = self.result.as_mut().map_err(|error| error.clone())?;
            let mut lent = viewport.lend();
            lent.caches.textures.upload_finished(lent.gpu);
            let progress = capture.advance(&mut lent)?;
            if matches!(progress, SnapshotProgress::Drawing { .. }) && capture.accounted != Some(lent.app_frame) {
                capture.accounted = Some(lent.app_frame);
                *lent.snapshot_targets += capture.bloom.iter().flatten()
                    .map(|bloom| texture_bytes(bloom.format, [bloom.size[0], bloom.size[1]])).sum::<u64>();
                *lent.snapshot_buffers += capture.readback.as_ref().map_or(0, |copy| copy.buffer.size());
            }
            Ok(progress)
        })).unwrap_or_else(|panic| Err(format!("drawing the snapshot crashed: {}", panic_detail(&*panic))));
        match result {
            Ok(progress @ SnapshotProgress::Drawing { .. }) => progress,
            Ok(progress) => {
                self.result = Err("the snapshot has already finished".into());
                progress
            }
            Err(error) => {
                self.result = Err(error.clone());
                SnapshotProgress::Failed(error)
            }
        }
    }
}

impl Capture {
    fn new(world: &RenderWorld, state: &ViewState, input: &ViewInput, request: SnapshotRequest) -> Result<Self, String> {
        // Signed edges leave room for the tile margin. Check the final image's
        // byte count before collecting tiles or preparing recipes.
        if request.size.iter().any(|&side| side == 0 || side > i32::MAX as u32 - TILE_LIMIT as u32) {
            return Err("the snapshot dimensions are out of range".into());
        }
        let size = request.size.map(|side| side as i32);
        let bytes = (request.size[0] as usize).checked_mul(request.size[1] as usize)
            .and_then(|pixels| pixels.checked_mul(4)).ok_or("the snapshot is too large to store")?;
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(bytes).map_err(|err| format!("allocating the snapshot: {err}"))?;
        let tiles = snapshot_tiles(size, TILE_LIMIT, 64)?;
        let mut frames = BTreeMap::new();
        let zoom_in_camera = tiles.len() > 1;
        for tile in &tiles {
            let size = drawn_size(tile);
            if let std::collections::btree_map::Entry::Vacant(entry) = frames.entry(size) {
                entry.insert(recipes(world, state, input, &request, size, zoom_in_camera)?);
            }
        }
        let whole = if zoom_in_camera && frames.values().flatten().any(|recipe| recipe.held_bloom.is_some()) {
            let max = request.size.into_iter().max().unwrap_or(1);
            let small = request.size.map(|side| ((u64::from(side) * 1024 / u64::from(max)) as u32).max(1));
            Some(recipes(world, state, input, &request, small, true)?)
        } else {
            None
        };
        rgba.resize(bytes, 0);
        Ok(Self {
            size, tiles, frames, whole, bloom: Vec::new(), matte: None, rgba,
            readback: None, done: 0, app_frame: None, accounted: None, device: None,
        })
    }

    fn advance(&mut self, lent: &mut Lent<'_>) -> Result<SnapshotProgress, String> {
        if *self.device.get_or_insert(lent.gpu.id) != lent.gpu.id {
            return Err("the graphics device changed while drawing the snapshot".into());
        }
        if let Some(copy) = &self.readback {
            if !copy.collect(lent.gpu, &mut self.rgba, self.size, &self.tiles[self.done])? {
                return Ok(self.progress());
            }
            self.readback = None;
            self.done += 1;
        }
        let Some(tile) = self.tiles.get(self.done).copied() else {
            return Ok(SnapshotProgress::Done { size: self.size.map(|side| side as u32), rgba: std::mem::take(&mut self.rgba) });
        };
        if self.app_frame == Some(lent.app_frame) {
            return Ok(self.progress());
        }
        self.app_frame = Some(lent.app_frame);
        if drawn_size(&tile).into_iter().any(|side| side > snapshot_size_limit(lent.gpu) as u32) {
            return Err("the snapshot tile exceeds this device's texture size limit".into());
        }

        // The whole frame and tiles use private pools. Only the reduced bloom
        // and an outstanding map can survive to the next app frame.
        if let Some(whole) = &mut self.whole {
            let [width, height] = whole[0].packet.frame.view.size.map(|side| side as i32);
            let rect = [0, 0, width, height];
            let small = SnapshotTile { drawn: rect, kept: rect };
            if render_layers(lent, whole, [width, height], &small, &[], true)?.is_some() {
                self.bloom = whole.iter().map(|recipe| {
                    recipe.held_bloom.as_ref().and_then(|(_, cell)| cell.lock().unwrap_or_else(PoisonError::into_inner).take())
                }).collect();
                self.whole = None;
            }
            return Ok(self.progress());
        }
        let frames = self.frames.get_mut(&drawn_size(&tile)).ok_or("no frame for the snapshot tile")?;
        if let Some(layers) = render_layers(lent, frames, self.size, &tile, &self.bloom, false)? {
            self.readback = Some(TileReadback::record(lent.gpu, &layers, &mut self.matte)?);
        }
        Ok(self.progress())
    }

    fn progress(&self) -> SnapshotProgress {
        SnapshotProgress::Drawing { done: self.done as u32, total: self.tiles.len() as u32 }
    }
}

fn drawn_size(tile: &SnapshotTile) -> [u32; 2] {
    [tile.drawn[2] as u32, tile.drawn[3] as u32]
}

fn recipes(
    world: &RenderWorld, state: &ViewState, input: &ViewInput, request: &SnapshotRequest, size: [u32; 2], zoom_in_camera: bool,
) -> Result<Vec<Recipe>, String> {
    let backgrounds: &[Option<f32>] = match request.background {
        SnapshotBackground::Scene => &[None],
        SnapshotBackground::Transparent => &[Some(0.0), Some(1.0)],
    };
    let hdr = match RenderRules::of(world.assets.game).hdr {
        HdrFormat::Srgb8 => wgpu::TextureFormat::Rgba8UnormSrgb,
        HdrFormat::Unused | HdrFormat::Wide | HdrFormat::Packed => HDR_FORMAT,
    };
    // The recipe is frozen before a device is borrowed. Its target dimensions
    // are the output's; device-selected attachment formats are resolved below.
    let caps = GraphCaps {
        backend: wgpu::Backend::Noop, hdr, depth: DEPTH_FORMAT, size,
        unorm16: false, packed_hdr: false, transient: false, uniform_limit: 65536,
    };
    backgrounds.iter().map(|&background| {
        let mut still = ViewState::new(state.id, state.owner, world);
        still.exposure = state.exposure.held();
        still.cluster.last = state.cluster.last;
        let mut view = input.view;
        let old_aspect = view.size[0].max(1) as f32 / view.size[1].max(1) as f32;
        let aspect = request.size[0] as f32 / request.size[1] as f32;
        scale_projection(&mut view, [old_aspect / aspect, 1.0], [0.0; 2]);
        // Every tile uses the same visibility and LOD decisions, at the
        // requested picture's resolution rather than the tile's resolution.
        view.size = request.size;
        let studio = match (background, &input.studio) {
            (Some(value), Some(studio)) => {
                let mut studio = (**studio).clone();
                studio.backdrop = Backdrop::Theme([value; 3]);
                Some(Arc::new(studio))
            }
            (_, studio) => studio.clone(),
        };
        let mut input = ViewInput {
            view, studio, labels: None, layers: input.layers, color: input.color, all_clusters: input.all_clusters,
            app_frame: input.app_frame, overlay: input.overlay.clone(), hidden: input.hidden.clone(), only: input.only.clone(),
        };
        let window_lens = zoom_in_camera && input.layers.shown(Layer::Post);
        let mut frame = world.view_frame(&mut still, &input, &caps);
        if window_lens && let Some(screen) = screen_effect(&frame.game) {
            let scale = screen.sample.settings.view_scale(crate::rasterizer::hlsl_constant_mapping_gen3::HALF_LENS);
            if scale != 1.0 {
                scale_projection(&mut input.view, [scale.recip(); 2], [0.0; 2]);
                frame = world.view_frame(&mut still, &input, &caps);
            }
        }
        if let Some(problem) = still.feedback.read(|report| report.problem.clone()) {
            return Err(format!("{problem:?}"));
        }
        still.last = None;
        let mut frame = Arc::try_unwrap(frame).map_err(|_| "the snapshot frame is shared")?;
        if window_lens {
            let screen = match &mut frame.game {
                GameView::Halo1(_) | GameView::Halo2(_) => None,
                GameView::Halo3(game) => Some(&mut game.screen),
                GameView::Reach(game) => Some(&mut game.screen),
                GameView::Halo4(game) => Some(&mut game.screen),
            };
            if let Some(screen) = screen {
                screen.sample.settings.fov = [0.0; 2];
            }
        }
        input.view.size = size;
        frame.view = input.view;
        frame.stages = world.game.frame(&FrameContext {
            world: WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects },
            sim: &world.sim, input: &input, visible: &frame.visible, game: &frame.game,
            exposure: frame.exposure, time: frame.time, caps: &caps,
        });
        frame.stages.occlusion = None;
        frame.stages.targets.retain(|target| target.id != TargetId::Exposure);
        frame.stages.stages.retain(|stage| !matches!(stage.id, StageId::MotionBlur | StageId::OcclusionTests | StageId::OcclusionPoll | StageId::Exposure));
        if let Some(value) = background.filter(|_| input.studio.is_none()) {
            for stage in &mut frame.stages.stages {
                if stage.id == StageId::Clear
                    && stage.targets.color.iter().any(|target| matches!(target, TargetRef::Ldr | TargetRef::Hdr))
                    && let Some(color) = stage.clear.as_mut().and_then(|clear| clear.color.as_mut())
                {
                    *color = [f64::from(value), f64::from(value), f64::from(value), 1.0];
                }
            }
        }
        // Only the finished bloom is replaced. Inputs used for other
        // features of the tile still come from that tile's recipe.
        let held_bloom = frame.stages.stages.iter().rposition(|stage| stage.targets.color.contains(&BLOOM))
            .map(|at| (at, Arc::default()));
        let projection = frame.view.projection;
        let stage_cameras = stage_cameras(&frame.view, &frame.stages.stages);
        let packet = world.packet(Arc::new(frame), None, &still);
        Ok(Recipe { packet, projection, stage_cameras, held_bloom })
    }).collect()
}

fn screen_effect(game: &GameView) -> Option<&ScreenEffectView> {
    match game {
        GameView::Halo1(_) | GameView::Halo2(_) => None,
        GameView::Halo3(game) => Some(&game.screen),
        GameView::Reach(game) => Some(&game.screen),
        GameView::Halo4(game) => Some(&game.screen),
    }
}

fn stage_cameras(camera: &View, stages: &[StageDesc]) -> Vec<StageCamera> {
    let mut groups: BTreeMap<*const StageView, StageCamera> = BTreeMap::new();
    for (at, stage) in stages.iter().enumerate() {
        let Some(view) = &stage.view else { continue };
        let camera_stage = view.view == *camera
            || matches!(stage.id, StageId::Sky | StageId::MirrorView | StageId::MirrorReflections | StageId::WaterReflection)
                && view.viewport.is_none() && view.view.size == camera.size;
        if camera_stage {
            groups.entry(Arc::as_ptr(view)).or_insert_with(|| StageCamera { stages: Vec::new(), whole: view.view }).stages.push(at);
        }
    }
    let mut groups: Vec<_> = groups.into_values().collect();
    groups.sort_by_key(|camera| camera.stages[0]);
    groups
}

/// Apply a clip-space transform, including its translation in perspective.
fn scale_projection(view: &mut View, scale: [f32; 2], offset: [f32; 2]) {
    for column in &mut view.projection {
        for axis in 0..2 {
            column[axis] = scale[axis] * column[axis] + offset[axis] * column[3];
        }
    }
}

fn tile_window(whole: [i32; 2], tile: &SnapshotTile) -> [f32; 4] {
    let [left, bottom, width, height] = tile.drawn.map(|v| v as f32);
    let [w, h] = whole.map(|v| v as f32);
    [left / w, bottom / h, width / w, height / h]
}

fn render_layers(
    lent: &mut Lent<'_>, frames: &mut [Recipe], whole: [i32; 2], tile: &SnapshotTile,
    bloom: &[Option<GpuTexture>], capture: bool,
) -> Result<Option<Vec<GpuTexture>>, String> {
    let owner = frames[0].packet.owner;
    lent.caches.set_owner(Some(owner));
    let drawn = catch_unwind(AssertUnwindSafe(|| {
        let mut outputs = Vec::with_capacity(frames.len());
        for (layer, recipe) in frames.iter_mut().enumerate() {
            let Some(output) = render_tile(lent, recipe, whole, tile, bloom.get(layer).and_then(Option::as_ref), capture)? else {
                return Ok(None);
            };
            outputs.push(output);
        }
        Ok(Some(outputs))
    }));
    lent.caches.set_owner(None);
    drawn.unwrap_or_else(|panic| Err(format!("drawing a tile crashed: {}", panic_detail(&*panic))))
}

fn render_tile(
    lent: &mut Lent<'_>, recipe: &mut Recipe, whole: [i32; 2], tile: &SnapshotTile, bloom: Option<&GpuTexture>, capture: bool,
) -> Result<Option<GpuTexture>, String> {
    let size = drawn_size(tile);
    let packet = &mut recipe.packet;
    let frame = Arc::get_mut(&mut packet.frame).ok_or("the tile's frame is shared")?;
    frame.view.projection = recipe.projection;
    let [x, y, w, h] = tile_window(whole, tile);
    let scale = [w.recip(), h.recip()];
    let offset = [(1.0 - 2.0 * x - w) / w, (1.0 - 2.0 * y - h) / h];
    scale_projection(&mut frame.view, scale, offset);
    for camera in &recipe.stage_cameras {
        let Some((&first, rest)) = camera.stages.split_first() else { continue };
        let Some(mut view) = frame.stages.stages[first].view.take() else { continue };
        for &at in rest {
            frame.stages.stages[at].view = None;
        }
        let tiled = &mut Arc::make_mut(&mut view).view;
        *tiled = camera.whole;
        scale_projection(tiled, scale, offset);
        for &at in rest {
            frame.stages.stages[at].view = Some(Arc::clone(&view));
        }
        frame.stages.stages[first].view = Some(view);
    }
    let hdr = hdr_target_format(lent.gpu, frame.stages.hdr);
    let depth = crate::rasterizer::rasterizer_render_targets::depth_format(lent.gpu);
    for target in &mut frame.stages.targets {
        if target.id == TargetId::HelpersDepth {
            target.format = depth;
        } else if matches!(target.id, TargetId::Behind | TargetId::SecondCopy | TargetId::PostSource)
            && target.format == HDR_FORMAT
        {
            target.format = hdr;
        } else if target.id == TargetId::ScopeScreen && lent.gpu.unorm16_targets() {
            target.format = wgpu::TextureFormat::Rg16Unorm;
        }
    }
    let replaced = if let Some((at, held)) = &recipe.held_bloom {
        if capture {
            let mut hook = StageDesc::hook(StageId::BloomAdd, Arc::new(BloomCapture(Arc::clone(held))));
            hook.reads.push((BLOOM, Read::Sample));
            frame.stages.stages.push(hook);
            Some(None)
        } else if let Some(bloom) = bloom {
            let mut hook = StageDesc::hook(StageId::BloomAdd, Arc::new(BloomWindow { source: bloom.clone(), window: [x, y, w, h] }));
            hook.targets.color.push(BLOOM);
            hook.content = Content::Overwrite;
            Some(Some((*at, std::mem::replace(&mut frame.stages.stages[*at], hook))))
        } else {
            None
        }
    } else {
        None
    };
    let gpu = lent.gpu;
    let drawn = create(gpu, || catch_unwind(AssertUnwindSafe(|| record_tile(lent, packet, size))));
    let frame = Arc::get_mut(&mut packet.frame).ok_or("the recorded tile's frame is shared")?;
    match replaced {
        Some(Some((at, stage))) => frame.stages.stages[at] = stage,
        Some(None) => { frame.stages.stages.pop(); }
        None => {}
    }
    drawn.map_err(|err| err.to_string())?
        .unwrap_or_else(|panic| Err(format!("recording a tile crashed: {}", panic_detail(&*panic))))
}

fn record_tile(lent: &mut Lent<'_>, packet: &FramePacket, size: [u32; 2]) -> Result<Option<GpuTexture>, String> {
    let mut targets = TargetPool::new();
    targets.begin_app_frame(lent.app_frame);
    let mut store = FrameStore::new();
    store.begin_app_frame(lent.app_frame);
    let ldr = make_target(lent.gpu, "snapshot tile", LDR_FORMAT, size, PICTURE_USAGE).map_err(|err| err.to_string())?;
    let mut cx = DrawCx { gpu: lent.gpu, caches: lent.caches, targets: &mut targets, pool: lent.pool };
    let mut encoders = Vec::new();
    let (state, stats) = store.draw(&mut cx, packet, &packet.frame, &ViewOutput { ldr: ldr.clone(), size }, &mut encoders)
        .map_err(|errors| graph_errors(&errors))?;
    match state {
        FrameState::Waiting(_) => return Ok(None),
        FrameState::OutOfMemory(what) => return Err(format!("the GPU has no memory for {what}")),
        FrameState::Whole => {}
    }
    let (commands, errors) = finish(cx.gpu, cx.pool, encoders);
    if !errors.is_empty() {
        return Err(errors.join("; "));
    }
    if !stats.errors.is_empty() {
        return Err(stats.errors.join("; "));
    }
    cx.gpu.queue.submit(commands);
    Ok(Some(ldr))
}

const BLOOM: TargetRef = TargetRef::Frame(TargetId::BloomSmall);

struct BloomCapture(Arc<Mutex<Option<GpuTexture>>>);

impl std::fmt::Debug for BloomCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("snapshot bloom capture")
    }
}

impl FrameHook for BloomCapture {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(cx.texture(BLOOM).clone());
        Ok(())
    }
}

struct BloomWindow {
    source: GpuTexture,
    window: [f32; 4],
}

impl std::fmt::Debug for BloomWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("snapshot bloom window").field(&self.window).finish()
    }
}

impl FrameHook for BloomWindow {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        use wgpu::util::DeviceExt;

        let out = cx.texture(BLOOM).clone();
        let gpu = cx.gpu;
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("snapshot bloom"),
            source: wgpu::ShaderSource::Wgsl(format!("{}{}", crate::rasterizer::rasterizer_wgsl::SCREEN_TRIANGLE_WGSL, BLOOM_WGSL).into()),
        });
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("snapshot bloom"), layout: None,
            vertex: wgpu::VertexState {
                module: &module, entry_point: Some("vs_screen"), compilation_options: Default::default(), buffers: &[],
            },
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module, entry_point: Some("fs_bloom"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: out.format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None, cache: None,
        });
        let uniform = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("snapshot bloom window"), usage: wgpu::BufferUsages::UNIFORM, contents: bytemuck::bytes_of(&self.window),
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("snapshot bloom"), layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.source.view) },
                wgpu::BindGroupEntry { binding: 1, resource: uniform.as_entire_binding() },
            ],
        });
        let mut pass = picture_pass(cx.encoder, &out.view, "snapshot bloom", Some(0.0));
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

const BLOOM_WGSL: &str = r"
@group(0) @binding(0) var bloom: texture_2d<f32>;
@group(0) @binding(1) var<uniform> window: vec4<f32>;

fn texel(at: vec2<i32>, limit: vec2<i32>) -> vec4<f32> {
    return textureLoad(bloom, clamp(at, vec2<i32>(0), limit), 0);
}

@fragment
fn fs_bloom(in: ScreenOut) -> @location(0) vec4<f32> {
    let size = textureDimensions(bloom);
    let pixel = (window.xy + in.uv * window.zw) * vec2<f32>(size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pixel));
    let limit = vec2<i32>(size) - vec2<i32>(1);
    let f = fract(pixel);
    let a = mix(texel(base, limit), texel(base + vec2<i32>(1, 0), limit), f.x);
    let b = mix(texel(base + vec2<i32>(0, 1), limit), texel(base + vec2<i32>(1, 1), limit), f.x);
    return mix(a, b, f.y);
}
";

struct TileReadback {
    buffer: wgpu::Buffer,
    mapped: Arc<AtomicU8>,
    stride: u32,
    bottom_first: bool,
}

impl TileReadback {
    fn record(gpu: &Gpu, layers: &[GpuTexture], matte: &mut Option<Matte>) -> Result<Self, String> {
        let recorded = create(gpu, || catch_unwind(AssertUnwindSafe(|| {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("snapshot read-back") });
            let (picture, bottom_first) = match layers {
                [picture] => (picture.clone(), true),
                [black, white] => {
                    let size = [black.size[0], black.size[1]];
                    let out = make_target(gpu, "snapshot matte", LDR_FORMAT, size, PICTURE_USAGE)?;
                    matte.get_or_insert_with(|| Matte::new(gpu)).record(gpu, &mut encoder, black, white, &out);
                    (out, false)
                }
                _ => return Err(CreateError::Invalid("the snapshot has no background layers".into())),
            };
            let [width, height, ..] = picture.size;
            let stride = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snapshot read-back"), size: u64::from(stride) * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &picture.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: None } },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
            let mapped = Arc::new(AtomicU8::new(0));
            let notify = Arc::clone(&mapped);
            encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| notify.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release));
            gpu.queue.submit([encoder.finish()]);
            Ok(Self { buffer, mapped, stride, bottom_first })
        })));
        match recorded {
            Ok(result) => result.map_err(|panic| format!("setting up the tile's read-back crashed: {}", panic_detail(&*panic)))?
                .map_err(|err| err.to_string()),
            Err(err) => Err(err.to_string()),
        }
    }

    fn collect(&self, gpu: &Gpu, rgba: &mut [u8], size: [i32; 2], tile: &SnapshotTile) -> Result<bool, String> {
        gpu.device.poll(wgpu::PollType::Poll).map_err(|error| error.to_string())?;
        match self.mapped.load(Ordering::Acquire) {
            0 => Ok(false),
            1 => {
                let mapped = self.buffer.slice(..).get_mapped_range().map_err(|err| err.to_string())?;
                place_tile(rgba, size, tile, &mapped, self.stride as usize, self.bottom_first);
                drop(mapped);
                self.buffer.unmap();
                Ok(true)
            }
            _ => Err("the snapshot read-back did not map".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image that fits is one tile, the whole of it; one that doesn't is
    /// tiled: the kept insides cover every pixel once, each drawn tile holds
    /// its inside and stays within the limit.
    #[test]
    fn tiles_cover_the_image_once_within_the_limit() {
        assert_eq!(snapshot_tiles([1000, 700], 1024, 64).unwrap(), [SnapshotTile { drawn: [0, 0, 1000, 700], kept: [0, 0, 1000, 700] }]);
        let (size, limit, margin) = ([1500, 1000], 512, 32);
        let tiles = snapshot_tiles(size, limit, margin).unwrap();
        assert!(tiles.len() > 1);
        let mut covered = vec![0u8; (size[0] * size[1]) as usize];
        for tile in &tiles {
            let [dx, dy, dw, dh] = tile.drawn;
            let [kx, ky, kw, kh] = tile.kept;
            assert!(dw <= limit && dh <= limit);
            assert!(dx <= kx && dy <= ky && kx + kw <= dx + dw && ky + kh <= dy + dh);
            for y in ky..ky + kh {
                for x in kx..kx + kw {
                    covered[(y * size[0] + x) as usize] += 1;
                }
            }
        }
        assert!(covered.iter().all(|&count| count == 1));
        assert!(snapshot_tiles([5000, 5000], 100, 32).is_err(), "insides under 64 pixels");
    }

    #[test]
    fn padded_tile_rows_are_placed_top_first() {
        let tile = SnapshotTile { drawn: [0, 0, 3, 2], kept: [1, 0, 2, 2] };
        let mut padded = vec![0; 2 * 256];
        padded[4..12].fill(7);
        padded[260..268].fill(9);
        let mut rgba = [0; 24];
        place_tile(&mut rgba, [3, 2], &tile, &padded, 256, true);
        assert_eq!(&rgba[4..12], &[9; 8]);
        assert_eq!(&rgba[16..24], &[7; 8]);
    }

    #[test]
    fn a_tile_cuts_the_already_zoomed_projection() {
        let mut view = View {
            position: [0.0; 3], forward: [0.0, 0.0, -1.0],
            view: [[0.0; 4]; 4],
            projection: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]],
            size: [100, 100], fov_scale: 1.0, observer_scale: 1.0,
        };
        scale_projection(&mut view, [2.0; 2], [0.0; 2]);
        let left = SnapshotTile { drawn: [0, 0, 50, 100], kept: [0, 0, 50, 100] };
        let [x, y, w, h] = tile_window([100, 100], &left);
        scale_projection(&mut view, [w.recip(), h.recip()], [(1.0 - 2.0 * x - w) / w, (1.0 - 2.0 * y - h) / h]);
        assert_eq!(view.projection[0][0], 4.0);
        // The full picture's center (clip x=0) lies at x/w=1 on the left tile.
        assert_eq!(view.projection[2][0], view.projection[2][3]);
    }
}
