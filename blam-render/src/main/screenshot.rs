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
use crate::render::render_holograms_halo4::place_in_tile;
use crate::render::render_layer_filter::Layer;
use crate::render::render_record::make_target;
use crate::render::render_stages::{
    Content, DrawOverrides, FrameDesc, FrameHook, HdrFormat, HookContext, OverrideValue, Read, StageDesc, StageKind, StageView, TargetRef,
};
use crate::render::render_studio::Backdrop;
use crate::render::render_target_pool::TargetPool;
use crate::render::render_view_features::ScreenEffectView;
use crate::render::render_world::{RenderWorld, WorldRef};
use crate::render::vision_mode_odst::{VISR, VISR_STILL};
use crate::render::views::render_view::{Lent, ViewportResources, graph_errors};
use crate::render::views::render_view_frame::{FramePacket, GameView, ViewInput, ViewState};
use crate::render_methods::dx9_material::CeCarryState;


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
    /// `notes`: what went wrong drawing it, each said once. The picture is
    /// copied all the same, and the notes say what it lacks.
    Done { size: [u32; 2], rgba: Vec<u8>, notes: Vec<String> },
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
    /// The blooms the whole picture built, which every tile holds.
    bloom: Vec<(BloomChain, GpuTexture)>,
    matte: Option<Matte>,
    rgba: Vec<u8>,
    notes: Vec<String>,
    readback: Option<TileReadback>,
    idle_readback: Option<ReadbackBuffer>,
    reuse_readback_bytes: Option<u64>,
    done: usize,
    app_frame: Option<u64>,
    accounted: Option<u64>,
    device: u64,
    /// What the shown picture had left on Halo CE's device when the snapshot
    /// began: every tile starts from it, or one would differ from the next.
    ce_carry: Option<CeCarryState>,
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
    /// Its bloom chains, in stage order.
    held: Vec<HeldSite>,
}

impl Recipe {
    /// What its last capturing draw took of its bloom chains.
    fn captured(&self) -> Vec<(BloomChain, GpuTexture)> {
        self.held.iter().filter_map(|site| {
            let texture = site.cell.lock().unwrap_or_else(PoisonError::into_inner).take()?;
            Some((site.chain, texture))
        }).collect()
    }
}

/// The bloom chains a still holds: the picture's, and the one Halo 4's and
/// Halo 2 Anniversary's holograms build of their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BloomChain {
    Picture,
    Holograms,
}

/// One bloom chain of a recipe: the stage that finishes it, what that stage
/// writes, and where a capture of it goes.
struct HeldSite {
    chain: BloomChain,
    at: usize,
    target: TargetRef,
    cell: Arc<Mutex<Option<GpuTexture>>>,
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

    pub fn advance(&mut self, world: &RenderWorld, viewport: &mut ViewportResources) -> SnapshotProgress {
        let result = catch_unwind(AssertUnwindSafe(|| {
            let capture = self.result.as_mut().map_err(|error| error.clone())?;
            let carry = *capture.ce_carry.get_or_insert_with(|| viewport.ce_carry(world.id));
            let mut lent = viewport.lend();
            lent.caches.textures.upload_finished(lent.gpu);
            let progress = capture.advance(&mut lent, carry)?;
            if matches!(progress, SnapshotProgress::Drawing { .. }) && capture.accounted != Some(lent.app_frame) {
                capture.accounted = Some(lent.app_frame);
                *lent.snapshot_targets += capture.bloom.iter()
                    .map(|(_, bloom)| texture_bytes(bloom.format, [bloom.size[0], bloom.size[1]])).sum::<u64>();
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
            size, tiles, frames, whole, bloom: Vec::new(), matte: None, rgba, notes: Vec::new(),
            readback: None, idle_readback: None, reuse_readback_bytes, ce_carry: None,
            done: 0, app_frame: None, accounted: None, device: caps.device,
        })
    }

    fn advance(&mut self, lent: &mut Lent<'_>, carry: CeCarryState) -> Result<SnapshotProgress, String> {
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
            return Ok(SnapshotProgress::Done {
                size: self.size.map(|side| side as u32), rgba: std::mem::take(&mut self.rgba), notes: std::mem::take(&mut self.notes),
            });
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
            if render_layers(lent, whole, [width, height], &small, (&[], true), carry, &mut self.notes)?.is_some() {
                self.bloom = whole[0].captured();
                self.whole = None;
            }
            return Ok(self.progress());
        }
        let frames = self.frames.get_mut(&drawn_size(&tile)).ok_or("no frame for the snapshot tile")?;
        if let Some(layers) = render_layers(lent, frames, self.size, &tile, (&self.bloom, false), carry, &mut self.notes)? {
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
    // A still of another size than the view holds the bloom built at the
    // view's; it zooms its camera as the held one did, or the lens would zoom
    // that bloom a second time.
    let at_view_size = request.size == input.view.size;
    let zoomed = tiled || !at_view_size;
    let mut frames = BTreeMap::new();
    let mut peak = 0;
    for tile in &tiles {
        let size = drawn_size(tile);
        if let std::collections::btree_map::Entry::Vacant(entry) = frames.entry(size) {
            let programs = recipes(world, state, input, request, size, zoomed, &caps.graph)?;
            peak = peak.max(tile_bytes(&programs, &caps.graph, request.background, 0));
            if peak > caps.tile_bytes {
                return Ok(None);
            }
            entry.insert(programs);
        }
    }
    // A bloom built by each draw would be wrong twice: on white the background
    // itself would bloom, and a tile's own bloom stops at its edges. So it is
    // built once, on black (or the scene), and every draw adds that one.
    let holds = frames.values().flatten().any(|recipe| !recipe.held.is_empty());
    let (whole, retained_bloom) = match bloom_source(tiled, at_view_size, request.background, holds) {
        BloomSource::Whole => {
            let small = bloom_size(request.size, input.view.size, limit);
            let mut programs = recipes(world, state, input, request, small, true, &caps.graph)?;
            programs.truncate(1);
            let retained_bloom = programs.iter().map(held_bytes).sum::<u64>();
            let whole_peak = tile_bytes(&programs, &caps.graph, request.background, 0);
            if peak.max(whole_peak).saturating_add(retained_bloom) > caps.tile_bytes {
                return Ok(None);
            }
            (Some(programs), retained_bloom)
        }
        BloomSource::Black => {
            let retained_bloom = frames.values().flatten().map(held_bytes).max().unwrap_or(0);
            if peak.saturating_add(retained_bloom) > caps.tile_bytes {
                return Ok(None);
            }
            (None, retained_bloom)
        }
        BloomSource::Own => (None, 0),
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

/// Where the bloom a still's draws add comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BloomSource {
    /// Each draw's own: one tile of the scene, as the viewport draws it.
    Own,
    /// One tile on black and on white: the black one's, held while the white
    /// one draws.
    Black,
    /// Tiles, or a still of another size than the view: the whole picture's,
    /// drawn at the view's size ([`bloom_size`]) on black (or the scene) first.
    Whole,
}

/// `at_view_size`: the still is as large as the view.
fn bloom_source(tiled: bool, at_view_size: bool, background: SnapshotBackground, holds: bool) -> BloomSource {
    match (holds, tiled || !at_view_size, background) {
        (false, ..) => BloomSource::Own,
        (true, true, _) => BloomSource::Whole,
        (true, false, SnapshotBackground::Transparent) => BloomSource::Black,
        (true, false, SnapshotBackground::Scene) => BloomSource::Own,
    }
}

/// The size a held bloom is built at: the view's own, so that a still of any
/// size, whole or in tiles, glows as the view does. Every game's bloom levels
/// are fractions of the picture blurred by whole texels (`screen_bloom.rs`),
/// so a bloom built at a larger picture would glow narrower. The still's
/// aspect at the view's height (its projection keeps the view's height),
/// made no larger than `limit`.
fn bloom_size(request: [u32; 2], view: [u32; 2], limit: u32) -> [u32; 2] {
    let height = u64::from(view[1].max(1));
    let width = (u64::from(request[0]) * height / u64::from(request[1].max(1))).max(1);
    let longest = width.max(height);
    let limit = u64::from(limit.max(1));
    [width, height].map(|side| if longest <= limit { side as u32 } else { ((side * limit / longest) as u32).max(1) })
}

/// The bytes of the bloom chains' results a recipe keeps.
fn held_bytes(recipe: &Recipe) -> u64 {
    let frame = &recipe.packet.frame;
    recipe.held.iter().filter_map(|site| frame.stages.targets.iter().find(|target| TargetRef::Frame(target.id) == site.target))
        .map(|target| texture_bytes(target.format, target.size.at(frame.view.size))).sum()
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
        still.hold_suns_of(state);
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
            app_frame: input.app_frame, overlay: Arc::new(input.overlay.for_still()), hidden: input.hidden.clone(), left_out: input.left_out.clone(), only: input.only.clone(),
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
        match &mut frame.game {
            GameView::Halo3(game) => game.shadows.for_snapshot(),
            GameView::Reach(game) => game.shadows.for_snapshot(),
            GameView::Halo1(_) | GameView::Halo2(_) | GameView::Halo4(_) => {}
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
        for_still(&mut frame.stages);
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
        let held = bloom_sites(&frame.stages.stages);
        let projection = frame.view.projection;
        let stage_cameras = stage_cameras(&frame.view, &frame.stages.stages);
        let packet = world.packet(Arc::new(frame), None, &still);
        Ok(Recipe { packet, projection, stage_cameras, held })
    }).collect()
}

/// What a still leaves out of the frame: the light meter (its exposure is
/// held) and the occlusion queries, which look at the frames before. The
/// motion blur stays: a still has no frame before it, so only the screen
/// effects' suck blurs it, as it blurs the picture on screen.
fn for_still(frame: &mut FrameDesc) {
    frame.occlusion = None;
    frame.targets.retain(|target| target.id != TargetId::Exposure);
    frame.stages.retain(|stage| !matches!(stage.id, StageId::OcclusionTests | StageId::OcclusionPoll | StageId::Exposure));
}

/// The bloom chains of a frame's stages, in stage order: the picture's, which
/// the last stage writing [`BLOOM`] finishes, and the holograms', which the
/// last stage writing [`HOLOGRAM_BLOOM`] before their combine finishes (the
/// picture's own chain writes that target again later).
fn bloom_sites(stages: &[StageDesc]) -> Vec<HeldSite> {
    let writes = |stage: &StageDesc, target: TargetRef| stage.targets.color.contains(&target);
    let mut sites = Vec::new();
    let combine = stages.iter().position(|stage| stage.id == StageId::Hologram && writes(stage, HOLOGRAM_COMBINED));
    if let Some(combine) = combine
        && let Some(at) = stages[..combine].iter().rposition(|stage| writes(stage, HOLOGRAM_BLOOM))
    {
        sites.push(HeldSite { chain: BloomChain::Holograms, at, target: HOLOGRAM_BLOOM, cell: Arc::default() });
    }
    if let Some(at) = stages.iter().rposition(|stage| writes(stage, BLOOM)) {
        sites.push(HeldSite { chain: BloomChain::Picture, at, target: BLOOM, cell: Arc::default() });
    }
    sites.sort_by_key(|site| site.at);
    sites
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

/// How a draw of a still treats its bloom chains.
#[derive(Clone, Copy)]
enum Bloom<'a> {
    /// As the frame builds them.
    Own,
    /// Built, and taken for the draws after.
    Capture,
    /// Replaced by these, through the tile's window of the whole picture.
    Hold(&'a [(BloomChain, GpuTexture)]),
}

/// The tile on each background. `bloom`: what the whole picture built, for
/// every layer; with none, one tile on black and on white adds the black one's
/// to both, or the white background would bloom too. `capture`: the draw of
/// the whole picture that builds it. What went wrong drawing goes into
/// `notes`, once each.
fn render_layers(
    lent: &mut Lent<'_>, frames: &mut [Recipe], whole: [i32; 2], tile: &SnapshotTile,
    (bloom, capture): (&[(BloomChain, GpuTexture)], bool), carry: CeCarryState, notes: &mut Vec<String>,
) -> Result<Option<[Option<GpuTexture>; 2]>, String> {
    let owner = frames[0].packet.owner;
    lent.caches.set_owner(Some(owner));
    let layers = frames.len();
    let drawn = catch_unwind(AssertUnwindSafe(|| {
        let mut outputs = [None, None];
        let mut black: Vec<(BloomChain, GpuTexture)> = Vec::new();
        for (layer, recipe) in frames.iter_mut().enumerate() {
            let from_black = bloom.is_empty() && layers > 1;
            let mode = if capture || (from_black && layer == 0) {
                Bloom::Capture
            } else if !bloom.is_empty() {
                Bloom::Hold(bloom)
            } else if from_black {
                Bloom::Hold(&black)
            } else {
                Bloom::Own
            };
            let from_this = from_black && layer == 0;
            let Some(output) = render_tile(lent, recipe, whole, tile, mode, carry, notes)? else {
                return Ok(None);
            };
            if from_this {
                black = recipe.captured();
            }
            outputs[layer] = Some(output);
        }
        Ok(Some(outputs))
    }));
    lent.caches.set_owner(None);
    drawn.unwrap_or_else(|panic| Err(format!("drawing a tile crashed: {}", panic_detail(&*panic))))
}

fn render_tile(
    lent: &mut Lent<'_>, recipe: &mut Recipe, whole: [i32; 2], tile: &SnapshotTile, bloom: Bloom<'_>, carry: CeCarryState,
    notes: &mut Vec<String>,
) -> Result<Option<GpuTexture>, String> {
    let size = drawn_size(tile);
    let packet = &mut recipe.packet;
    let frame = Arc::get_mut(&mut packet.frame).ok_or("the tile's frame is shared")?;
    frame.view.projection = recipe.projection;
    let window = tile_window(whole, tile);
    let [x, y, w, h] = window;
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
    // The stages as the recipe has them, put back after the draw.
    let kept = frame.stages.stages.clone();
    hold_bloom(&mut frame.stages.stages, &recipe.held, bloom, window);
    place_in_picture(&mut frame.stages.stages, whole, window);
    place_in_tile(&mut frame.stages.stages, whole.map(|side| side.max(0) as u32), tile.drawn);
    let gpu = lent.gpu;
    let drawn = create(gpu, || catch_unwind(AssertUnwindSafe(|| record_tile(lent, packet, size, carry))));
    let frame = Arc::get_mut(&mut packet.frame).ok_or("the recorded tile's frame is shared")?;
    frame.stages.stages = kept;
    let recorded = drawn.map_err(|err| err.to_string())?
        .unwrap_or_else(|panic| Err(format!("recording a tile crashed: {}", panic_detail(&*panic))))?;
    let Some((mut store, encoders, ldr, errors)) = recorded else { return Ok(None) };
    note(notes, errors);
    store.submit(lent.gpu, lent.pool, encoders).map(|()| Some(ldr)).map_err(|err| err.to_string())
}

/// `stages` with their bloom chains captured after their last stage, or that
/// stage replaced by the held bloom through `window`, as `bloom` says.
fn hold_bloom(stages: &mut Vec<StageDesc>, sites: &[HeldSite], bloom: Bloom<'_>, window: [f32; 4]) {
    match bloom {
        Bloom::Own => {}
        Bloom::Capture => {
            // From the last, so the places of the earlier stay.
            for site in sites.iter().rev() {
                let capture = BloomCapture { cell: Arc::clone(&site.cell), target: site.target };
                let mut hook = StageDesc::hook(stages[site.at].id, Arc::new(capture));
                hook.reads.push((site.target, Read::Sample));
                stages.insert(site.at + 1, hook);
            }
        }
        Bloom::Hold(held) => {
            for site in sites {
                let Some((_, source)) = held.iter().find(|(chain, _)| *chain == site.chain) else { continue };
                let stage = &mut stages[site.at];
                let mut hook = StageDesc::hook(stage.id, Arc::new(BloomWindow { source: source.clone(), target: site.target, window }));
                hook.targets.color.push(site.target);
                hook.content = Content::Overwrite;
                *stage = hook;
            }
        }
    }
}

/// The name of the value that tells a stage drawn over the picture which part
/// of the whole picture it draws (`[x, y, width, height]`, fractions from the
/// bottom left): a still's tile is a window of it. The motion
/// blur of Halo 3 and ODST places its clear middle by it, and Halo 4's and H2A's
/// suck the point it pulls toward.
pub(crate) const PICTURE_WINDOW: &str = "picture window";

/// The whole picture, as a window of itself.
pub(crate) const WHOLE_PICTURE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// The same for a shader of the kit that asks: from a place in the tile to one
/// in the whole picture, both in stored rows. ODST's VISR lays its mask by it.
const SCREENSPACE_XFORM: &str = "screenspace_xform";

/// A still wider than this has the VISR of screenshots (ODST Sapien
/// `0x14067E9D0`).
const WIDEST_PLAIN_VISR: i32 = 2000;

/// The window a draw's stage gives ([`PICTURE_WINDOW`]); the whole picture
/// when it gives none.
pub(crate) fn picture_window(overrides: Option<&DrawOverrides>) -> [f32; 4] {
    let given = overrides.into_iter().flat_map(|overrides| &overrides.values).find_map(|(_, name, value)| match value {
        OverrideValue::Vec4(window) if *name == PICTURE_WINDOW => Some(*window),
        _ => None,
    });
    given.unwrap_or(WHOLE_PICTURE)
}

/// Tells the stages that read it the tile's `window` of the picture of `whole`
/// pixels. Only the VISR of screenshots can place its mask in a tile.
fn place_in_picture(stages: &mut [StageDesc], whole: [i32; 2], window: [f32; 4]) {
    let is_tile = window != WHOLE_PICTURE;
    for stage in stages {
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        if draw.entry == VISR && (is_tile || whole[0] > WIDEST_PLAIN_VISR) {
            draw.entry = VISR_STILL;
        }
        if is_tile && (draw.entry == VISR_STILL || stage.id == StageId::MotionBlur) {
            let mut overrides = draw.overrides.as_deref().cloned().unwrap_or_default();
            overrides.values.retain(|(_, name, _)| ![PICTURE_WINDOW, SCREENSPACE_XFORM].contains(name));
            overrides.values.push((None, PICTURE_WINDOW, OverrideValue::Vec4(window)));
            let [left, bottom, wide, high] = window;
            overrides.values.push((None, SCREENSPACE_XFORM, OverrideValue::Vec4([wide, high, left, bottom])));
            draw.overrides = Some(Arc::new(overrides));
        }
    }
}

/// `errors` into `notes`, each once.
fn note(notes: &mut Vec<String>, errors: Vec<String>) {
    for error in errors {
        if !notes.contains(&error) {
            notes.push(error);
        }
    }
}

type DrawnTile = (FrameStore, Vec<wgpu::CommandEncoder>, GpuTexture, Vec<String>);
/// The tile drawn, and what went wrong drawing it: a stage that failed leaves
/// its part out of the picture, which is copied all the same.
fn record_tile(
    lent: &mut Lent<'_>, packet: &FramePacket, size: [u32; 2], carry: CeCarryState,
) -> Result<Option<DrawnTile>, String> {
    let mut targets = TargetPool::new();
    targets.begin_app_frame(lent.app_frame);
    let mut store = FrameStore::new();
    store.begin_app_frame(lent.app_frame);
    store.start_from(packet, carry);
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
    Ok(Some((store, encoders, ldr, stats.errors)))
}

const BLOOM: TargetRef = TargetRef::Frame(TargetId::BloomSmall);
/// The holograms' bloom (`render_holograms_halo4`), which their combine reads.
const HOLOGRAM_BLOOM: TargetRef = TargetRef::Frame(TargetId::BloomSmallScratch);
const HOLOGRAM_COMBINED: TargetRef = TargetRef::Frame(TargetId::HologramCombined);

/// Copies a bloom chain's result for the draws after: the frame may write its
/// target again later (the holograms' is the picture's scratch).
struct BloomCapture {
    cell: Arc<Mutex<Option<GpuTexture>>>,
    target: TargetRef,
}

impl std::fmt::Debug for BloomCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("snapshot bloom capture")
    }
}

impl FrameHook for BloomCapture {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let source = cx.texture(self.target).clone();
        let [width, height, _] = source.size;
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let copy = make_target(cx.gpu, "snapshot held bloom", source.format, [width, height], usage).map_err(|err| err.to_string())?;
        cx.encoder.copy_texture_to_texture(
            source.texture.as_image_copy(), copy.texture.as_image_copy(),
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        *self.cell.lock().unwrap_or_else(PoisonError::into_inner) = Some(copy);
        Ok(())
    }
}

struct BloomWindow {
    source: GpuTexture,
    target: TargetRef,
    window: [f32; 4],
}

impl std::fmt::Debug for BloomWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("snapshot bloom window").field(&self.window).finish()
    }
}

impl FrameHook for BloomWindow {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let out = cx.texture(self.target).clone();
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
            transient: false, view_formats: false, uniform_limit: 65536, max_volume: 2048,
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

    /// A stage that does nothing, writing `target`.
    fn writing(id: StageId, target: TargetRef) -> StageDesc {
        let mut stage = StageDesc::hook(id, Arc::new(BloomCapture { cell: Arc::default(), target }));
        stage.targets.color.push(target);
        stage
    }

    /// The bloom of a still is built once and held by every draw after: over
    /// tiles, and in one tile on black and on white, where the white one's own
    /// would bloom the background. One tile of the scene blooms as the
    /// viewport does.
    #[test]
    fn a_transparent_still_holds_the_black_bloom_in_one_tile_too() {
        use super::SnapshotBackground::{Scene, Transparent};
        assert_eq!(bloom_source(false, true, Transparent, true), BloomSource::Black);
        assert_eq!(bloom_source(true, true, Transparent, true), BloomSource::Whole);
        assert_eq!(bloom_source(true, true, Scene, true), BloomSource::Whole);
        assert_eq!(bloom_source(false, true, Scene, true), BloomSource::Own);
        assert_eq!(bloom_source(true, true, Transparent, false), BloomSource::Own, "no bloom to hold");
    }

    /// A still of another size than the view holds the bloom built at the
    /// view's size, whole or in tiles: the view's bloom levels and blur are of
    /// its own pixels, so the still glows as wide as the view does.
    #[test]
    fn a_still_of_another_size_holds_the_bloom_of_the_views_size() {
        use super::SnapshotBackground::{Scene, Transparent};
        assert_eq!(bloom_source(false, false, Transparent, true), BloomSource::Whole);
        assert_eq!(bloom_source(false, false, Scene, true), BloomSource::Whole);
        assert_eq!(bloom_source(false, false, Scene, false), BloomSource::Own, "no bloom to hold");
        assert_eq!(bloom_size([1280, 720], [640, 360], 4096), [640, 360]);
        assert_eq!(bloom_size([2000, 1000], [640, 360], 4096), [720, 360], "the still's aspect at the view's height");
        assert_eq!(bloom_size([1280, 720], [640, 360], 320), [320, 180], "no larger than the tile limit");
    }

    /// Halo 4's and Halo 2 Anniversary's holograms build a bloom of their own
    /// into the picture's scratch target before their combine: it is held
    /// apart from the picture's, captured right after its chain (the picture's
    /// bloom writes the scratch again later), and each held one replaces only
    /// its own chain's last stage.
    #[test]
    fn the_holograms_bloom_is_held_apart_from_the_pictures() {
        let stages = vec![
            writing(StageId::BloomDown, HOLOGRAM_BLOOM),
            writing(StageId::BloomDown, HOLOGRAM_BLOOM),
            writing(StageId::Hologram, HOLOGRAM_COMBINED),
            writing(StageId::BloomDown, BLOOM),
            writing(StageId::BloomDown, HOLOGRAM_BLOOM),
            writing(StageId::BloomDown, BLOOM),
            writing(StageId::Composite, TargetRef::Ldr),
        ];
        let sites = bloom_sites(&stages);
        let found: Vec<_> = sites.iter().map(|site| (site.chain, site.at, site.target)).collect();
        assert_eq!(found, [(BloomChain::Holograms, 1, HOLOGRAM_BLOOM), (BloomChain::Picture, 5, BLOOM)]);

        let mut captured = stages.clone();
        hold_bloom(&mut captured, &sites, Bloom::Capture, WHOLE_PICTURE);
        assert_eq!(captured.len(), stages.len() + 2);
        for (at, target) in [(2, HOLOGRAM_BLOOM), (7, BLOOM)] {
            assert_eq!(captured[at].reads, [(target, Read::Sample)], "the capture right after the chain's last stage");
        }

        let Some(gpu) = crate::harness::device::gpu_for("the_holograms_bloom_is_held_apart_from_the_pictures") else { return };
        let picture = make_target(gpu, "held", LDR_FORMAT, [4, 4], PICTURE_USAGE).unwrap();
        let mut held = stages.clone();
        hold_bloom(&mut held, &sites, Bloom::Hold(&[(BloomChain::Picture, picture)]), [0.0, 0.0, 0.5, 1.0]);
        assert_eq!(held.len(), stages.len());
        assert!(matches!(held[5].content, Content::Overwrite) && matches!(held[5].kind, StageKind::Hook(_)), "the picture's chain is held");
        assert!(!matches!(held[1].content, Content::Overwrite), "nothing was captured of the holograms': their own bloom stays");
    }

    /// A tile holds each chain's bloom of the whole picture through its own
    /// window: the holograms' last stage and the picture's are each replaced
    /// by a draw of its own held bloom into its own target, read through the
    /// tile's part of the picture, and nothing else changes.
    #[test]
    fn a_tile_holds_each_bloom_through_its_window() {
        let stages = vec![
            writing(StageId::BloomDown, HOLOGRAM_BLOOM),
            writing(StageId::Hologram, HOLOGRAM_COMBINED),
            writing(StageId::BloomDown, BLOOM),
            writing(StageId::BloomDown, HOLOGRAM_BLOOM),
            writing(StageId::Composite, TargetRef::Ldr),
        ];
        let sites = bloom_sites(&stages);
        let Some(gpu) = crate::harness::device::gpu_for("a_tile_holds_each_bloom_through_its_window") else { return };
        let bloom = |label| make_target(gpu, label, LDR_FORMAT, [4, 4], PICTURE_USAGE).unwrap();
        let window = [0.5, 0.25, 0.5, 0.25];
        let mut held = stages.clone();
        hold_bloom(&mut held, &sites, Bloom::Hold(&[(BloomChain::Picture, bloom("picture")), (BloomChain::Holograms, bloom("holograms"))]), window);
        assert_eq!(held.len(), stages.len());
        for (at, target) in [(0, HOLOGRAM_BLOOM), (2, BLOOM)] {
            let StageKind::Hook(hook) = &held[at].kind else { panic!("stage {at} is held") };
            assert_eq!(format!("{hook:?}"), format!("snapshot bloom window({window:?})"), "stage {at} reads the tile's window");
            assert_eq!(held[at].targets.color, [target], "stage {at} writes its own chain's target");
            assert!(matches!(held[at].content, Content::Overwrite));
        }
        for at in [1, 3, 4] {
            assert!(!matches!(held[at].content, Content::Overwrite), "stage {at} is drawn as it was");
        }
    }

    /// A still leaves the light meter and the occlusion queries out, and keeps
    /// the motion blur, through which a screen effect's suck draws.
    #[test]
    fn a_still_keeps_the_motion_suck() {
        let mut frame = FrameDesc {
            stages: [StageId::OcclusionTests, StageId::MotionBlur, StageId::OcclusionPoll, StageId::Exposure, StageId::Composite]
                .map(|id| writing(id, TargetRef::Hdr)).into(),
            ..FrameDesc::default()
        };
        for_still(&mut frame);
        let ids: Vec<_> = frame.stages.iter().map(|stage| stage.id).collect();
        assert_eq!(ids, [StageId::MotionBlur, StageId::Composite]);
    }

    /// A tile tells ODST's VISR and the motion blur which part of the whole
    /// picture it is, after the numbers they had; other stages, and a small
    /// still in one tile, are left as they are.
    #[test]
    fn a_tile_tells_the_picture_effects_its_window() {
        use crate::render::render_stages::DrawStage;
        let rows = || Arc::new(DrawOverrides { values: vec![(None, "rows", OverrideValue::Rows(Arc::from([[1.0; 4]])))], ..DrawOverrides::default() });
        let draw = |id| {
            let entry = if id == StageId::Visr { VISR } else { DrawStage::default().entry };
            StageDesc::draw(id, DrawStage { entry, overrides: Some(rows()), ..DrawStage::default() })
        };
        let entry = |stage: &StageDesc| match &stage.kind {
            StageKind::Draw(draw) => Some(draw.entry),
            _ => None,
        };
        let overrides = |stage: &StageDesc| match &stage.kind {
            StageKind::Draw(draw) => draw.overrides.clone(),
            _ => None,
        };
        let window = [0.5, 0.25, 0.5, 0.25];
        let mut stages = vec![draw(StageId::Visr), draw(StageId::MotionBlur), draw(StageId::Composite)];
        place_in_picture(&mut stages, [2000, 1000], WHOLE_PICTURE);
        assert_eq!(entry(&stages[0]), Some(VISR));
        assert!(stages.iter().all(|stage| picture_window(overrides(stage).as_deref()) == WHOLE_PICTURE), "one tile: the whole picture");
        let mut wide = [draw(StageId::Visr)];
        place_in_picture(&mut wide, [2001, 1000], WHOLE_PICTURE);
        assert_eq!(entry(&wide[0]), Some(VISR_STILL));
        place_in_picture(&mut stages, [2000, 1000], window);
        place_in_picture(&mut stages, [2000, 1000], window);
        assert_eq!(entry(&stages[0]), Some(VISR_STILL), "only this one places its mask");
        for stage in &stages[..2] {
            let overrides = overrides(stage).expect("its numbers");
            assert_eq!(picture_window(Some(&*overrides)), window);
            assert_eq!(overrides.values.len(), 3, "said once");
            assert!(matches!(overrides.values[2], (None, SCREENSPACE_XFORM, OverrideValue::Vec4([0.5, 0.25, 0.5, 0.25]))));
            assert_eq!(overrides.values[0].1, "rows", "the numbers stay first");
        }
        assert_eq!(picture_window(overrides(&stages[2]).as_deref()), WHOLE_PICTURE);
    }

    /// What went wrong drawing a still is said once each, and the picture is
    /// still copied.
    #[test]
    fn drawing_errors_are_noted_once() {
        let mut notes = Vec::new();
        note(&mut notes, vec!["no shader".to_owned(), "no texture".to_owned()]);
        note(&mut notes, vec!["no shader".to_owned()]);
        assert_eq!(notes, ["no shader", "no texture"]);
    }

    /// A tile's bloom reads its window of the held bloom (`BLOOM_WGSL`, as
    /// `BloomWindow` draws it): a held 4×4 bloom red on its left half and
    /// blue on its right, read through the window's left half, is red
    /// outweighing blue everywhere; through the whole window (the control)
    /// the blue half shows.
    #[test]
    fn the_hold_pass_reads_its_window_of_the_held_bloom() {
        let Some(gpu) = crate::harness::device::gpu_for("the_hold_pass_reads_its_window_of_the_held_bloom") else { return };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let texture = |label| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let mut texels = Vec::new();
        for _ in 0..4 {
            for x in 0..4 {
                texels.extend_from_slice(if x < 2 { &[255, 0, 0, 255] } else { &[0, 0, 255, 255] });
            }
        }
        let held = texture("held bloom");
        gpu.queue.write_texture(
            held.as_image_copy(),
            &texels,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
            wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        );
        let held_view = held.create_view(&wgpu::TextureViewDescriptor::default());
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("snapshot bloom"),
            source: wgpu::ShaderSource::Wgsl(format!("{}{}", crate::rasterizer::rasterizer_wgsl::SCREEN_TRIANGLE_WGSL, BLOOM_WGSL).into()),
        });
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("snapshot bloom"), layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_screen"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module, entry_point: Some("fs_bloom"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None, cache: None,
        });
        let draw = |window: [f32; 4]| {
            let target = texture("tile bloom");
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            let uniform = gpu.buffer_with_contents("snapshot bloom window", bytemuck::bytes_of(&window), wgpu::BufferUsages::UNIFORM);
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("snapshot bloom"), layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&held_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: uniform.as_entire_binding() },
                ],
            });
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("snapshot bloom") });
            {
                let mut pass = picture_pass(&mut encoder, &view, "snapshot bloom", Some(0.0));
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..3, 0..1);
            }
            gpu.queue.submit([encoder.finish()]);
            crate::rasterizer::rasterizer_readback::read_back(gpu, &target, wgpu::TextureAspect::All, 0, 0).expect("the tile's bloom reads back")
        };
        let left = draw([0.0, 0.0, 0.5, 1.0]);
        // The window's right edge meets the blue half, which the bilinear
        // read lets in a little: red still outweighs it everywhere.
        assert!(left.chunks(4).all(|texel| texel[0] > texel[2]), "the left half: {left:?}");
        let whole = draw([0.0, 0.0, 1.0, 1.0]);
        assert!(whole.chunks(4).any(|texel| texel[2] > 200), "the whole window reads the blue half too: the control");
    }

    /// The matte of each pixel of a frame on black and on white, `C + T ·
    /// background`, as `fs_matte` works it out: straight colour and alpha.
    fn matte_pixel(black: [f32; 3], white: [f32; 3]) -> [f32; 4] {
        let c = black.map(|v| v.max(0.0));
        let t: [f32; 3] = std::array::from_fn(|i| (white[i] - c[i]).clamp(0.0, 1.0));
        let cover = 1.0 - (t[0] + t[1] + t[2]) / 3.0;
        let alpha = cover.max(c[0]).max(c[1]).max(c[2]).clamp(0.0, 1.0);
        if alpha < 0.5 / 255.0 {
            return [0.0; 4];
        }
        [(c[0] / alpha).clamp(0.0, 1.0), (c[1] / alpha).clamp(0.0, 1.0), (c[2] / alpha).clamp(0.0, 1.0), alpha]
    }

    /// The GPU matte is the matte of every pixel of a 16 × 16 pair of
    /// pictures (black ≤ white: clear, opaque and half covered pixels, glass
    /// and soft edges among them), within a byte, rows flipped to top first.
    /// Control: read unflipped, the same expectation fails.
    #[test]
    fn the_gpu_matte_is_matte_pixel() {
        let Some(gpu) = crate::harness::device::gpu_for("the_gpu_matte_is_matte_pixel") else { return };
        let mut black = Vec::new();
        let mut white = Vec::new();
        for p in 0..256u32 {
            let c = [(p * 37) % 256, (p * 11) % 200, (p * 5) % 97];
            let t = [(p * 91) % 256, (p * 53) % 256, (p * 29) % 256];
            for channel in 0..3 {
                black.push(c[channel] as u8);
                white.push((c[channel] + t[channel]).min(255) as u8);
            }
            black.push(255);
            white.push(255);
        }
        // The background alone, and an opaque surface.
        black[..4].copy_from_slice(&[0, 0, 0, 255]);
        white[..4].copy_from_slice(&[255, 255, 255, 255]);
        black[4..8].copy_from_slice(&[10, 20, 30, 255]);
        white[4..8].copy_from_slice(&[10, 20, 30, 255]);
        let texture = |pixels: &[u8]| {
            let picture = make_target(gpu, "test matte", LDR_FORMAT, [16, 16], PICTURE_USAGE).unwrap();
            gpu.queue.write_texture(
                picture.texture.as_image_copy(),
                pixels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16 * 4), rows_per_image: None },
                wgpu::Extent3d { width: 16, height: 16, depth_or_array_layers: 1 },
            );
            picture
        };
        let (on_black, on_white) = (texture(&black), texture(&white));
        let out = make_target(gpu, "test matte out", LDR_FORMAT, [16, 16], PICTURE_USAGE).unwrap();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test matte") });
        Matte::new(gpu).record(gpu, &mut encoder, &on_black, &on_white, &out);
        gpu.queue.submit([encoder.finish()]);
        let image = crate::rasterizer::rasterizer_readback::read_back(gpu, &out.texture, wgpu::TextureAspect::All, 0, 0).expect("the matte reads back");

        let expected = |x: usize, y: usize| {
            let at = (y * 16 + x) * 4;
            let unit = |bytes: &[u8]| -> [f32; 3] { std::array::from_fn(|c| f32::from(bytes[at + c]) / 255.0) };
            matte_pixel(unit(&black), unit(&white)).map(|v| (v * 255.0).round() as u8)
        };
        let within = |a: &[u8], b: [u8; 4]| a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 1);
        let (mut flipped_misses, mut unflipped_misses) = (0, 0);
        for y in 0..16 {
            for x in 0..16 {
                let got = &image[(y * 16 + x) * 4..(y * 16 + x) * 4 + 4];
                if !within(got, expected(x, 15 - y)) {
                    flipped_misses += 1;
                    eprintln!("matte miss at {x},{y}: {got:?} against {:?}", expected(x, 15 - y));
                }
                if !within(got, expected(x, y)) {
                    unflipped_misses += 1;
                }
            }
        }
        assert_eq!(flipped_misses, 0);
        assert!(unflipped_misses > 0, "the control must fail");
        // A half covered pixel keeps its straight colour and partial alpha.
        let half = matte_pixel([0.25, 0.25, 0.25], [0.75, 0.75, 0.75]);
        assert_eq!(half, [0.5, 0.5, 0.5, 0.5]);
        assert_eq!(&image[(15 * 16) * 4..(15 * 16) * 4 + 4], [0, 0, 0, 0], "the background alone is clear (input row 0 lands at the bottom)");
    }
}
