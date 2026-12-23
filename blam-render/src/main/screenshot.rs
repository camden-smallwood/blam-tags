//! Ares `main/screenshot` (`screenshot_render`, `screenshot_multiple`): a picture larger than the GPU draws at
//! once drawn in tiles (`snapshot_tiles`, each through its window of the camera, its kept inside placed with
//! `place_tile`), and the matte (`Matte`, `snapshot_matte.frag` in WGSL): the frame drawn on black and on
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
use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
use crate::rasterizer::{Gpu, GpuTexture};
use crate::render::render::{DrawCx, FrameState, FrameStore, ViewOutput};
use crate::render::render_frame_graph::{GraphCaps, texture_bytes};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::FrameContext;
use crate::render::render_layer_filter::Layer;
use crate::render::render_record::make_target;
use crate::render::render_stages::{Content, FrameDesc, FrameHook, HdrFormat, HookContext, Read, StageDesc, StageView, TargetRef};
use crate::render::render_studio::Backdrop;
use crate::render::render_target_pool::TargetPool;
use crate::render::render_view_features::ScreenEffectView;
use crate::render::render_world::{RenderWorld, WorldRef};
use crate::render::views::render_view::{Lent, ViewportResources, graph_errors};
use crate::render::views::render_view_frame::{FramePacket, GameView, ViewInput, ViewState};


/// The largest tile a snapshot draws, as GL's `TILE_LIMIT`.
const TILE_LIMIT: u32 = 4096;
const MIN_TILE: u32 = 64;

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

/// Copy the mapped kept rows into `rgba`, top row first. A single tile
/// initializes the reserved output directly; tiled rows go to their offsets.
fn place_tile(rgba: &mut Vec<u8>, size: [i32; 2], tile: &SnapshotTile, image: &[u8], stride: usize, bottom_first: bool) {
    let (width, height) = (size[0] as usize, size[1] as usize);
    let [kept_x, kept_y, kept_w, kept_h] = tile.kept.map(|edge| edge as usize);
    let top = height - kept_y - kept_h;
    let row_bytes = kept_w * 4;
    let rows = (0..kept_h).map(|row| {
        let tile_row = if bottom_first { kept_h - 1 - row } else { row };
        let from = tile_row * stride;
        &image[from..from + row_bytes]
    });
    if tile.kept == [0, 0, size[0], size[1]] {
        if !bottom_first && stride == row_bytes {
            rgba.extend_from_slice(image);
        } else {
            for row in rows {
                rgba.extend_from_slice(row);
            }
        }
    } else {
        for (row, pixels) in rows.enumerate() {
            let to = ((top + row) * width + kept_x) * 4;
            rgba[to..to + row_bytes].copy_from_slice(pixels);
        }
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

#[derive(Clone, Copy)]
pub struct SnapshotRequest {
    pub size: [u32; 2],
    pub background: SnapshotBackground,
}

/// The active viewport's graph capabilities and room for a private tile.
/// Taken at the shutter, when the world and the device's recipe still agree.
pub struct SnapshotCaps {
    pub(crate) graph: GraphCaps,
    pub(crate) device: u64,
    pub(crate) max_texture_side: u32,
    pub(crate) max_buffer_bytes: u64,
    pub(crate) tile_bytes: u64,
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
    idle_readback: Option<ReadbackBuffer>,
    reuse_readback_bytes: Option<u64>,
    done: usize,
    app_frame: Option<u64>,
    accounted: Option<u64>,
    device: u64,
}

struct TilePlan {
    tiles: Vec<SnapshotTile>,
    frames: BTreeMap<[u32; 2], Vec<Recipe>>,
    whole: Option<Vec<Recipe>>,
    reuse_readback_bytes: Option<u64>,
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
    pub fn start(world: &RenderWorld, state: &ViewState, input: &ViewInput, request: SnapshotRequest, caps: &SnapshotCaps) -> Self {
        let result = catch_unwind(AssertUnwindSafe(|| Capture::new(world, state, input, request, caps)))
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
                *lent.snapshot_buffers += capture.readback.as_ref().map(|copy| &copy.buffer)
                    .or(capture.idle_readback.as_ref()).map_or(0, |buffer| buffer.0.size());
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
    fn new(world: &RenderWorld, state: &ViewState, input: &ViewInput, request: SnapshotRequest, caps: &SnapshotCaps) -> Result<Self, String> {
        // Signed edges leave room for the tile margin. Check the final image's
        // byte count before collecting tiles or preparing recipes.
        if request.size.iter().any(|&side| side == 0 || side > i32::MAX as u32 - TILE_LIMIT) {
            return Err("the snapshot dimensions are out of range".into());
        }
        let size = request.size.map(|side| side as i32);
        let bytes = (request.size[0] as usize).checked_mul(request.size[1] as usize)
            .and_then(|pixels| pixels.checked_mul(4)).ok_or("the snapshot is too large to store")?;
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(bytes).map_err(|err| format!("allocating the snapshot: {err}"))?;
        let TilePlan { tiles, frames, whole, reuse_readback_bytes } = plan_tiles(world, state, input, &request, caps)?;
        if tiles.len() > 1 {
            rgba.resize(bytes, 0);
        }
        Ok(Self {
            size, tiles, frames, whole, bloom: Vec::new(), matte: None, rgba,
            readback: None, idle_readback: None, reuse_readback_bytes,
            done: 0, app_frame: None, accounted: None, device: caps.device,
        })
    }

    fn advance(&mut self, lent: &mut Lent<'_>) -> Result<SnapshotProgress, String> {
        if self.device != lent.gpu.id {
            return Err("the graphics device changed while drawing the snapshot".into());
        }
        if let Some(copy) = self.readback.take() {
            if !copy.collect(lent.gpu, &mut self.rgba, self.size, &self.tiles[self.done])? {
                self.readback = Some(copy);
                return Ok(self.progress());
            }
            self.done += 1;
            if self.reuse_readback_bytes.is_some() && self.done < self.tiles.len() {
                self.idle_readback = Some(copy.buffer);
            }
        }
        let Some(tile) = self.tiles.get(self.done).copied() else {
            return Ok(SnapshotProgress::Done { size: self.size.map(|side| side as u32), rgba: std::mem::take(&mut self.rgba) });
        };
        if self.app_frame == Some(lent.app_frame) {
            return Ok(self.progress());
        }
        self.app_frame = Some(lent.app_frame);
        // The whole frame and tiles use private pools. Only the reduced bloom
        // and the readback buffer can survive to the next app frame.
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
            self.readback = Some(TileReadback::record(
                lent.gpu, &layers, &tile, &mut self.matte, self.idle_readback.take(), self.reuse_readback_bytes,
            )?);
        }
        Ok(self.progress())
    }

    fn progress(&self) -> SnapshotProgress {
        SnapshotProgress::Drawing { done: self.done as u32, total: self.tiles.len() as u32 }
    }
}

fn plan_tiles(
    world: &RenderWorld, state: &ViewState, input: &ViewInput, request: &SnapshotRequest, caps: &SnapshotCaps,
) -> Result<TilePlan, String> {
    let mut limit = caps.max_texture_side.min(TILE_LIMIT);
    while limit > 0 {
        if let Some(plan) = plan_at_limit(world, state, input, request, caps, limit)? {
            return Ok(plan);
        }
        if limit <= MIN_TILE {
            break;
        }
        limit = (limit / 2).max(MIN_TILE);
    }
    Err("there is not enough room for a snapshot tile on the graphics device".into())
}

fn plan_at_limit(
    world: &RenderWorld, state: &ViewState, input: &ViewInput, request: &SnapshotRequest, caps: &SnapshotCaps, limit: u32,
) -> Result<Option<TilePlan>, String> {
    let size = request.size.map(|side| side.min(limit));
    if readback_bytes(size) > caps.max_buffer_bytes {
        return Ok(None);
    }
    let extent = request.size.map(|side| side as i32);
    let tiles = snapshot_tiles(extent, limit as i32, tile_margin(limit) as i32)?;
    let tiled = tiles.len() > 1;
    let mut frames = BTreeMap::new();
    let mut peak = 0;
    for tile in &tiles {
        let size = drawn_size(tile);
        if let std::collections::btree_map::Entry::Vacant(entry) = frames.entry(size) {
            let programs = recipes(world, state, input, request, size, tiled, &caps.graph)?;
            peak = peak.max(tile_bytes(&programs, &caps.graph, request.background, 0));
            if peak > caps.tile_bytes {
                return Ok(None);
            }
            entry.insert(programs);
        }
    }
    let (whole, retained_bloom) = if tiled && frames.values().flatten().any(|recipe| recipe.held_bloom.is_some()) {
        let longest = u64::from(request.size[0].max(request.size[1]));
        let reduced_side = u64::from(limit.min(1024));
        let small = request.size.map(|side| ((u64::from(side) * reduced_side / longest) as u32).max(1));
        let programs = recipes(world, state, input, request, small, true, &caps.graph)?;
        let retained_bloom = programs.iter().filter_map(|recipe| {
            recipe.packet.frame.stages.targets.iter().find(|target| target.id == TargetId::BloomSmall)
        }).map(|target| texture_bytes(target.format, target.size.at(small))).sum::<u64>();
        let whole_peak = tile_bytes(&programs, &caps.graph, request.background, 0);
        if peak.max(whole_peak).saturating_add(retained_bloom) > caps.tile_bytes {
            return Ok(None);
        }
        (Some(programs), retained_bloom)
    } else {
        (None, 0)
    };
    // Keeping one buffer for the largest kept rectangle avoids growth and
    // lets edge tiles reuse it. If it cannot coexist with tile drawing, keep
    // the selected tile plan and allocate only while reading back.
    let reuse_readback_bytes = tiled.then(|| tiles.iter().map(tile_readback_bytes).max().unwrap()).filter(|&bytes| {
        frames.values().all(|programs| {
            tile_bytes(programs, &caps.graph, request.background, bytes).saturating_add(retained_bloom) <= caps.tile_bytes
        })
    });
    Ok(Some(TilePlan { tiles, frames, whole, reuse_readback_bytes }))
}

fn tile_margin(limit: u32) -> u32 {
    (limit / 8).min(64).min(limit.saturating_sub(MIN_TILE) / 2)
}

/// A conservative estimate from the actual attachments of this recipe.
/// Live texture and mesh caches are evictable; the snapshot needs its
/// drawing surfaces, a row-aligned readback and, for a matte, three LDRs.
/// Budget the drawn extent even though only the kept rectangle is copied so
/// planning still chooses the same tiles.
fn tile_bytes(recipes: &[Recipe], caps: &GraphCaps, background: SnapshotBackground, retained_readback: u64) -> u64 {
    recipes.iter().map(|recipe| {
        let frame = &recipe.packet.frame;
        recipe_bytes(&frame.stages, frame.view.size, caps, background, retained_readback)
    }).max().unwrap_or(0)
}

fn recipe_bytes(frame: &FrameDesc, size: [u32; 2], caps: &GraphCaps, background: SnapshotBackground, retained_readback: u64) -> u64 {
    let ldr = texture_bytes(LDR_FORMAT, size);
    let sides = match background {
        SnapshotBackground::Scene => 1,
        SnapshotBackground::Transparent => 2,
    };
    let mut drawing = sides * ldr + texture_bytes(caps.depth, size);
    if frame.hdr != HdrFormat::Unused {
        drawing += texture_bytes(caps.hdr, size);
    }
    drawing += frame.targets.iter().map(|target| texture_bytes(target.format, target.size.at(size))).sum::<u64>();
    let readback = readback_bytes(size).max(retained_readback) + match background {
        SnapshotBackground::Scene => ldr,
        SnapshotBackground::Transparent => 3 * ldr,
    };
    (drawing + retained_readback).max(readback)
}

fn readback_stride(width: u32) -> u32 {
    (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

fn readback_bytes([width, height]: [u32; 2]) -> u64 {
    u64::from(readback_stride(width)) * u64::from(height)
}

fn tile_readback_bytes(tile: &SnapshotTile) -> u64 {
    readback_bytes([tile.kept[2] as u32, tile.kept[3] as u32])
}

fn drawn_size(tile: &SnapshotTile) -> [u32; 2] {
    [tile.drawn[2] as u32, tile.drawn[3] as u32]
}

fn recipes(
    world: &RenderWorld, state: &ViewState, input: &ViewInput, request: &SnapshotRequest, size: [u32; 2], zoom_in_camera: bool,
    caps: &GraphCaps,
) -> Result<Vec<Recipe>, String> {
    let backgrounds: &[Option<f32>] = match request.background {
        SnapshotBackground::Scene => &[None],
        SnapshotBackground::Transparent => &[Some(0.0), Some(1.0)],
    };
    let caps = GraphCaps { size, ..caps.clone() };
    backgrounds.iter().map(|&background| {
        let mut still = ViewState::new(state.id, state.owner, world);
        still.exposure = state.exposure.held();
        still.grain_frame = state.grain_frame;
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
            let scale = screen.sample.settings.view_scale(crate::render::screen_picture_end::HALF_LENS);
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
        if let GameView::Halo3(game) = &mut frame.game {
            game.shadows.for_snapshot();
        }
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
) -> Result<Option<[Option<GpuTexture>; 2]>, String> {
    let owner = frames[0].packet.owner;
    lent.caches.set_owner(Some(owner));
    let drawn = catch_unwind(AssertUnwindSafe(|| {
        let mut outputs = [None, None];
        for (layer, recipe) in frames.iter_mut().enumerate() {
            let Some(output) = render_tile(lent, recipe, whole, tile, bloom.get(layer).and_then(Option::as_ref), capture)? else {
                return Ok(None);
            };
            outputs[layer] = Some(output);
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
    let recorded = drawn.map_err(|err| err.to_string())?
        .unwrap_or_else(|panic| Err(format!("recording a tile crashed: {}", panic_detail(&*panic))))?;
    let Some((mut store, encoders, ldr)) = recorded else { return Ok(None) };
    store.submit(lent.gpu, lent.pool, encoders).map(|sent| sent.then_some(ldr)).map_err(|err| err.to_string())
}

fn record_tile(lent: &mut Lent<'_>, packet: &FramePacket, size: [u32; 2]) -> Result<Option<(FrameStore, Vec<wgpu::CommandEncoder>, GpuTexture)>, String> {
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
        FrameState::Waiting(..) => return Ok(None),
        FrameState::OutOfMemory(what) => return Err(format!("the GPU has no memory for {what}")),
        FrameState::Whole => {}
    }
    if !stats.errors.is_empty() {
        return Err(stats.errors.join("; "));
    }
    Ok(Some((store, encoders, ldr)))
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
        let uniform = gpu.buffer_with_contents("snapshot bloom window", bytemuck::bytes_of(&self.window), wgpu::BufferUsages::UNIFORM);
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

struct ReadbackBuffer(wgpu::Buffer);

impl Drop for ReadbackBuffer {
    fn drop(&mut self) {
        // Destroy also cancels an outstanding map. Its callback owns only
        // the status flag, so it can safely run after the capture is dropped.
        self.0.destroy();
    }
}

struct TileReadback {
    buffer: ReadbackBuffer,
    mapped: Arc<AtomicU8>,
    stride: u32,
    bytes: u64,
    bottom_first: bool,
}

impl TileReadback {
    fn record(
        gpu: &Gpu, layers: &[Option<GpuTexture>; 2], tile: &SnapshotTile, matte: &mut Option<Matte>,
        idle: Option<ReadbackBuffer>, capacity: Option<u64>,
    ) -> Result<Self, String> {
        let recorded = create(gpu, || catch_unwind(AssertUnwindSafe(|| {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("snapshot read-back") });
            let (picture, bottom_first) = match layers {
                [Some(picture), None] => (picture.clone(), true),
                [Some(black), Some(white)] => {
                    let size = [black.size[0], black.size[1]];
                    let out = make_target(gpu, "snapshot matte", LDR_FORMAT, size, PICTURE_USAGE)?;
                    matte.get_or_insert_with(|| Matte::new(gpu)).record(gpu, &mut encoder, black, white, &out);
                    (out, false)
                }
                _ => return Err(CreateError::Invalid("the snapshot has no background layers".into())),
            };
            // The matte has already flipped the drawn texture. Copy the
            // kept rectangle in that texture's row order, without margins.
            let [drawn_x, drawn_y, _, drawn_h] = tile.drawn;
            let [kept_x, kept_y, kept_w, kept_h] = tile.kept;
            let x = (kept_x - drawn_x) as u32;
            let bottom = kept_y - drawn_y;
            let y = (if bottom_first { bottom } else { drawn_h - bottom - kept_h }) as u32;
            let (width, height) = (kept_w as u32, kept_h as u32);
            let stride = readback_stride(width);
            let bytes = tile_readback_bytes(tile);
            let buffer = idle.unwrap_or_else(|| ReadbackBuffer(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snapshot read-back"), size: capacity.unwrap_or(bytes),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
            })));
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &picture.texture, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &buffer.0, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: None } },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
            let mapped = Arc::new(AtomicU8::new(0));
            let notify = Arc::clone(&mapped);
            encoder.map_buffer_on_submit(&buffer.0, wgpu::MapMode::Read, 0..bytes, move |result| notify.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release));
            gpu.queue.submit([encoder.finish()]);
            Ok(Self { buffer, mapped, stride, bytes, bottom_first })
        })));
        match recorded {
            Ok(result) => result.map_err(|panic| format!("setting up the tile's read-back crashed: {}", panic_detail(&*panic)))?
                .map_err(|err| err.to_string()),
            Err(err) => Err(err.to_string()),
        }
    }

    fn collect(&self, gpu: &Gpu, rgba: &mut Vec<u8>, size: [i32; 2], tile: &SnapshotTile) -> Result<bool, String> {
        gpu.device.poll(wgpu::PollType::Poll).map_err(|error| error.to_string())?;
        match self.mapped.load(Ordering::Acquire) {
            0 => Ok(false),
            1 => {
                let mapped = self.buffer.0.slice(0..self.bytes).get_mapped_range().map_err(|err| err.to_string())?;
                place_tile(rgba, size, tile, &mapped, self.stride as usize, self.bottom_first);
                drop(mapped);
                self.buffer.0.unmap();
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
    fn whole_image_is_initialized_top_first_without_row_padding() {
        let rect = [0, 0, 2, 2];
        let tile = SnapshotTile { drawn: rect, kept: rect };
        let mut padded = vec![0; 2 * 256];
        padded[..8].fill(7);
        padded[256..264].fill(9);
        for (bottom_first, expected) in [(true, [[9; 8], [7; 8]]), (false, [[7; 8], [9; 8]])] {
            let mut rgba = Vec::with_capacity(16);
            place_tile(&mut rgba, [2, 2], &tile, &padded, 256, bottom_first);
            assert_eq!(rgba.as_slice(), expected.as_flattened());
        }
        let mut rgba = Vec::with_capacity(16);
        place_tile(&mut rgba, [2, 2], &tile, &[7; 16], 8, false);
        assert_eq!(rgba, [7; 16]);
    }

    #[test]
    fn cropped_scene_and_matte_reuse_readback_for_a_smaller_tile() {
        let Some(gpu) = crate::harness::device::own_gpu_for("cropped_scene_and_matte_reuse_readback_for_a_smaller_tile") else { return };
        let gpu = &gpu;
        let tile = SnapshotTile { drawn: [10, 20, 70, 6], kept: [13, 21, 4, 2] };
        let wide = SnapshotTile { kept: [12, 21, 65, 3], ..tile };
        let mut pixels = Vec::new();
        for y in 0..6 {
            for x in 0..70 {
                pixels.extend_from_slice(&[x, y, 0, 255]);
            }
        }
        let texture = |pixels: &[u8]| {
            let picture = make_target(gpu, "test snapshot", LDR_FORMAT, [70, 6], PICTURE_USAGE).unwrap();
            gpu.queue.write_texture(
                picture.texture.as_image_copy(),
                pixels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(70 * 4), rows_per_image: None },
                wgpu::Extent3d { width: 70, height: 6, depth_or_array_layers: 1 },
            );
            picture
        };
        let clear_at = (2 * 70 + 3) * 4;
        pixels[clear_at..clear_at + 4].copy_from_slice(&[0, 0, 0, 255]);
        let black = texture(&pixels);
        pixels[clear_at..clear_at + 4].fill(255);
        let white = texture(&pixels);
        for (layers, clear) in [([Some(black.clone()), None], [0, 0, 0, 255]), ([Some(black), Some(white)], [0; 4])] {
            let capacity = tile_readback_bytes(&wide);
            let mut matte = None;
            let first = TileReadback::record(gpu, &layers, &wide, &mut matte, None, Some(capacity)).unwrap();
            let original = first.buffer.0.clone();
            assert_eq!(original.size(), 512 * 3);
            gpu.device.poll(wgpu::PollType::Wait {
                submission_index: None, timeout: Some(std::time::Duration::from_secs(5)),
            }).unwrap();
            let mut rgba = vec![0xFE; 80 * 26 * 4];
            assert!(first.collect(gpu, &mut rgba, [80, 26], &wide).unwrap());
            let top_left = (2 * 80 + 12) * 4;
            assert_eq!(&rgba[top_left..top_left + 4], &[2, 3, 0, 255]);
            let readback = TileReadback::record(gpu, &layers, &tile, &mut matte, Some(first.buffer), Some(capacity)).unwrap();
            assert_eq!(readback.buffer.0, original);
            assert_eq!(readback.stride, 256);
            assert_eq!(readback.bytes, 256 * 2);
            gpu.device.poll(wgpu::PollType::Wait {
                submission_index: None, timeout: Some(std::time::Duration::from_secs(5)),
            }).unwrap();
            assert!(original.slice(..).get_mapped_range().is_err(), "only the smaller tile's bytes are mapped");
            rgba.fill(0xFE);
            assert!(readback.collect(gpu, &mut rgba, [80, 26], &tile).unwrap());
            let mut expected = vec![0xFE; rgba.len()];
            for (row, y) in [(3, 2), (4, 1)] {
                for (column, x) in [(13, 3), (14, 4), (15, 5), (16, 6)] {
                    let at = (row * 80 + column) * 4;
                    let pixel = if (x, y) == (3, 2) { clear } else { [x, y, 0, 255] };
                    expected[at..at + 4].copy_from_slice(&pixel);
                }
            }
            assert_eq!(rgba, expected);
        }
    }

    #[test]
    fn dropping_an_uncollected_readback_releases_its_mapping() {
        let Some(gpu) = crate::harness::device::gpu_for("dropping_an_uncollected_readback_releases_its_mapping") else { return };
        let picture = make_target(gpu, "test snapshot", LDR_FORMAT, [1, 1], PICTURE_USAGE).unwrap();
        let rect = [0, 0, 1, 1];
        let tile = SnapshotTile { drawn: rect, kept: rect };
        let wait = || gpu.device.poll(wgpu::PollType::Wait {
            submission_index: None, timeout: Some(std::time::Duration::from_secs(5)),
        }).unwrap();
        let layers = [Some(picture), None];
        for wait_before_drop in [false, true] {
            let copy = TileReadback::record(gpu, &layers, &tile, &mut None, None, None).unwrap();
            let buffer = copy.buffer.0.clone();
            if wait_before_drop {
                wait();
                assert!(buffer.slice(..).get_mapped_range().is_ok());
            }
            drop(copy);
            wait();
            assert!(buffer.slice(..).get_mapped_range().is_err());
        }
    }

    #[test]
    fn cap_and_budget_apply_to_drawn_tiles_including_margins_and_padding() {
        let limit = 256;
        let tiles = snapshot_tiles([600, 300], limit, tile_margin(limit as u32) as i32).unwrap();
        assert!(tiles.iter().all(|tile| drawn_size(tile).into_iter().all(|side| side <= limit as u32)));
        assert_eq!(tile_margin(MIN_TILE), 0, "the smallest tile still has room for its inside");
        assert_eq!(readback_bytes([65, 3]), 512 * 3);

        let size = [256, 256];
        let packed = GraphCaps {
            backend: wgpu::Backend::Vulkan, size, hdr: wgpu::TextureFormat::Rg11b10Ufloat,
            depth: wgpu::TextureFormat::Depth32Float, unorm16: true, packed_hdr: true,
            transient: false, view_formats: false, uniform_limit: 65536,
        };
        let wide = GraphCaps { hdr: wgpu::TextureFormat::Rgba16Float, packed_hdr: false, ..packed };
        let recipe = FrameDesc { hdr: HdrFormat::Packed, ..FrameDesc::default() };
        assert_eq!(
            recipe_bytes(&recipe, size, &wide, SnapshotBackground::Scene, 0)
                - recipe_bytes(&recipe, size, &packed, SnapshotBackground::Scene, 0),
            4 * 256 * 256,
        );
        assert!(
            recipe_bytes(&recipe, size, &packed, SnapshotBackground::Transparent, 0)
                > recipe_bytes(&recipe, size, &packed, SnapshotBackground::Scene, 0),
        );
        let retained = readback_bytes([192, 192]);
        assert_eq!(
            recipe_bytes(&recipe, size, &packed, SnapshotBackground::Scene, retained),
            recipe_bytes(&recipe, size, &packed, SnapshotBackground::Scene, 0) + retained,
            "a readback held between tiles also uses memory during drawing",
        );
    }

    #[test]
    fn a_tile_cuts_the_already_zoomed_projection() {
        let mut view = View {
            position: [0.0; 3], forward: [0.0, 0.0, -1.0],
            view: [[0.0; 4]; 4],
            projection: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]],
            size: [100, 100], fov_scale: 1.0, observer_scale: 1.0,
            projection_lod: None,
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
