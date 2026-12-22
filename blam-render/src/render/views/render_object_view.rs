//! The object view's frame (SW-1), GPU half: what a view draws ([`ObjectDraw`]: a scene, its frame and how its
//! materials take each frame's values), passes encoded inside a frame ([`FramePass`], FL-CORE: the frame then
//! runs in segments, each with the frame's targets), the draws run in order into a view's targets
//! ([`draw_object`], [`draw_with_frame`]), and what a frame reports ([`FrameReport`]). The host builds the draws
//! on a worker and hands each paint an [`ObjectFrame`]; Baboon's `host::object_view` is that host.
//!
//! What `encoder` holds is submitted after each segment and each draw: every `run_frame` writes the uniform
//! ring and records from offset 0.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::render::render::ModelGpuFrame;
use crate::cache::ResourceCaches;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_render_targets::SceneTargets;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::FrameDesc;
use crate::render::render::FrameStats;
use crate::render::render_stages::TargetRef;
use crate::render::render::run_frame;

/// The engine globals shared by materials in one bake. The resolver's frame,
/// size and lighting settings must be fixed for the lifetime of this map;
/// material-specific overrides are applied by the caller.
pub(super) struct FrameUniforms<'a>(Option<HashMap<&'a str, Option<Gen3Value>>>);

impl<'a> FrameUniforms<'a> {
    pub(super) fn new(reuse: bool) -> Self {
        Self(reuse.then(HashMap::new))
    }

    pub(super) fn value(&mut self, name: &'a str, resolve: impl FnOnce(&str) -> Option<Gen3Value>) -> Option<Gen3Value> {
        match &mut self.0 {
            Some(values) => values.entry(name).or_insert_with(|| resolve(name)).clone(),
            None => resolve(name),
        }
    }
}

/// One thing the object view draws: a scene, the frame it draws in, and
/// how its materials take each frame's values. A view draws its draws in
/// order into one set of targets: the first clears (every game frame and
/// the plain look do), the rest draw over what it left, against its depth.
pub trait ObjectDraw: Send + Sync {
    /// What it is, for notes ("Halo 3", "plain", "overlay").
    fn name(&self) -> &'static str;
    fn scene(&self) -> &Scene;
    fn visible(&self) -> VisibleSet;
    /// Its shader stages into the view's cache; called once per built draw,
    /// before its first frame.
    fn register(&self, cache: &mut ShaderCache);
    /// Its materials' values for `frame` drawn at `size` pixels; called on
    /// the UI thread every frame, before the paint callback is queued.
    fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]);
    /// The frame it draws in at `size` pixels (a bloom's surfaces are sized
    /// by it); a full-screen stage it names goes in the frame's `shaders`.
    fn frame_desc(&self, frame: &ModelGpuFrame, size: [u32; 2]) -> FrameDesc;
    /// Passes encoded inside its frame (FL-CORE): `(k, pass)` encodes
    /// `pass` after stage `k - 1` and before stage `k` of
    /// [`Self::frame_desc`]'s stages (`k` = the stage count encodes it after
    /// the last), reading what the stages before it left (the depth, a
    /// frame target). Called each draw, after [`Self::bake`], at the same
    /// size. None by default.
    fn frame_passes(&self, frame: &ModelGpuFrame, size: [u32; 2]) -> Vec<(usize, Arc<dyn FramePass>)> {
        let _ = (frame, size);
        Vec::new()
    }
    /// Locate additional passes in the exact stage sequence we will run.
    /// Implementations that do not inspect the frame keep their usual path.
    fn passes_for_frame(&self, frame: &ModelGpuFrame, size: [u32; 2], _desc: &FrameDesc) -> Vec<(usize, Arc<dyn FramePass>)> {
        self.frame_passes(frame, size)
    }
    /// Its frame's bloom chains, which a snapshot builds once and holds
    /// (`effects::held_bloom`). None by default.
    fn bloom_sites(&self) -> &'static [crate::main::screenshot_bloom::BloomSite] {
        &[]
    }
    /// What was left out, and why.
    fn notes(&self) -> &[String];
    /// Its cloth, stepped by its bake into its scene's first mesh and
    /// written over that mesh's buffer before each of its frames
    /// (`effects::cloth`). None by default.
    fn cloth(&self) -> Option<&crate::objects::cloth::ClothPatch> {
        None
    }
    /// Itself, for a builder that carries state over from the draw it
    /// replaces (Halo CE's simulations).
    fn as_any(&self) -> &dyn std::any::Any;
}

/// A pass an [`ObjectDraw`] encodes inside its frame, between two of its
/// stages ([`ObjectDraw::frame_passes`]): the flare resolve
/// (`effects::flare_resolve::FlareResolvePass`), which counts each flare's
/// occlusion against the depth the stages before it left. What went wrong
/// goes into the frame's errors.
pub trait FramePass: Send + Sync {
    fn encode(&self, cx: &mut FramePassCx<'_>) -> Result<(), String>;
}

/// What a [`FramePass`] is given: the device, the encoder the frame records
/// on, the view's targets, the frame's view and its preview frame, and
/// (through [`Self::texture`]) every target the frame's stages see.
pub struct FramePassCx<'a> {
    pub gpu: &'a Gpu,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub targets: &'a SceneTargets,
    pub view: &'a View,
    pub frame: &'a ModelGpuFrame,
    desc: &'a FrameDesc,
    caches: &'a mut ResourceCaches,
    total: &'a mut FrameStats,
}

impl FramePassCx<'_> {
    /// `target` as the frame's stages see it: one of the view's three, or
    /// one of the frame's own (the same texture the executor gives its
    /// stages: by format, size and ordinal). None for a frame target the
    /// frame does not list.
    pub fn texture(&mut self, target: TargetRef) -> Option<wgpu::Texture> {
        match target {
            TargetRef::Hdr => Some(self.targets.hdr.texture.clone()),
            TargetRef::Ldr => Some(self.targets.ldr.texture.clone()),
            TargetRef::Depth => Some(self.targets.depth.texture.clone()),
            TargetRef::Frame(index) => {
                let layout = self.desc.targets_for_output(self.gpu, self.targets);
                let &(format, size, nth) = layout.get(index as usize)?;
                let texture = self.caches.meshes.frame.target_nth(self.gpu, format, size, nth);
                Some(texture.texture.clone())
            }
        }
    }

    /// `desc` run over another draw's `scene` (its `visible` set) into the
    /// view's targets from the frame's view, then submitted, so the frame's
    /// next segment (which writes the uniform ring from its start again)
    /// does not overwrite what this one wrote: the helpers' grid laid under
    /// a game's composite (`object_draws::GridUnder`).
    pub fn run_scene(&mut self, desc: &FrameDesc, scene: &Scene, visible: &VisibleSet) -> FrameStats {
        let stats = run_frame(self.gpu, desc, scene, visible, self.caches, self.view, self.encoder, self.targets);
        submit_through(self.gpu, self.encoder);
        // An underlay belongs to the same presented image, even when the
        // surrounding material and post passes are already built.
        self.total.picture_held |= stats.picture_held;
        self.total.draws_waiting += stats.draws_waiting;
        self.total.waiting_pipelines += stats.waiting_pipelines;
        self.total.waiting_textures += stats.waiting_textures;
        self.total.waiting_screens += stats.waiting_screens;
        stats
    }
}

/// What a snapshot hook (SW-2's `host::snapshot::paint_snapshot`) is given,
/// inside the paint callback's `prepare` before the view draws: the device,
/// the view's caches and its draws, and the view's own frame and size. Draw
/// another frame of the same draws (the snapshot's black and white, a tile)
/// with [`draw_with_frame`]; the view's frame is baked again after the hook.
pub struct SnapshotCx<'a> {
    pub gpu: &'a Gpu,
    pub caches: &'a mut ResourceCaches,
    pub draws: &'a [Arc<dyn ObjectDraw>],
    pub frame: &'a ModelGpuFrame,
    pub size: [u32; 2],
}

/// A hook run before the view draws (the snapshot), inside `prepare`.
pub type SnapshotHook = Arc<dyn Fn(&mut SnapshotCx<'_>) + Send + Sync>;

/// `draws` drawn for `frame` into `targets` on `encoder`: each baked for
/// `frame` at the targets' size, then run in order, from `frame`'s camera.
/// What the snapshot draws each of its pictures with; the stats over every
/// draw.
pub fn draw_with_frame(
    gpu: &Gpu,
    draws: &[Arc<dyn ObjectDraw>],
    frame: &ModelGpuFrame,
    caches: &mut ResourceCaches,
    encoder: &mut wgpu::CommandEncoder,
    targets: &SceneTargets,
) -> FrameStats {
    for draw in draws {
        draw.bake(frame, targets.size);
    }
    let view = View::of_orbit(&frame.camera, targets.size);
    run_draws(gpu, draws, frame, &view, caches, encoder, targets)
}

/// `draws` run in order into `targets` from `view`, as baked: each draw's
/// frame, cut where its [`ObjectDraw::frame_passes`] go
/// ([`run_draw_frame`]). What `encoder` holds is submitted after each draw
/// ([`submit_through`]): every `run_frame` writes the uniform ring and the
/// instance records from offset 0 with `Queue::write_buffer`, which lands
/// before the encoder's commands run, so two frames recorded on one encoder
/// would both read the last one's (the helpers over a game's frame, two
/// object views in one egui frame). What it held before is submitted first,
/// for the same reason.
pub fn run_draws(
    gpu: &Gpu,
    draws: &[Arc<dyn ObjectDraw>],
    frame: &ModelGpuFrame,
    view: &View,
    caches: &mut ResourceCaches,
    encoder: &mut wgpu::CommandEncoder,
    targets: &SceneTargets,
) -> FrameStats {
    let mut total = FrameStats::default();
    submit_through(gpu, encoder);
    for draw in draws {
        let mut desc = draw.frame_desc(frame, targets.size);
        let mut passes = if crate::render::render::frame_caches_off("campaign_object_plan") {
            draw.frame_passes(frame, targets.size)
        } else {
            draw.passes_for_frame(frame, targets.size, &desc)
        };
        // A snapshot's held bloom, when one is drawing.
        crate::main::screenshot_bloom::apply(draw.bloom_sites(), &mut desc, &mut passes, targets.size);
        let stats = run_draw_frame(gpu, &**draw, &desc, &passes, frame, view, caches, encoder, targets);
        add_stats(&mut total, stats);
        submit_through(gpu, encoder);
    }
    total
}

/// What `encoder` has recorded submitted, and a fresh encoder in its place
/// for what follows (the caller's own commands, egui's pass).
pub fn submit_through(gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) {
    submit_measured(gpu, encoder);
}

/// The viewport submits its own commands inside the host callback, before
/// the application submits the UI. Keep those timings separate in tests.
pub(crate) fn submit_measured(gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) -> [u32; 4] {
    let fresh = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("object view") });
    let recorded = std::mem::replace(encoder, fresh);
    #[cfg(any(test, feature = "test-support"))]
    let clock = crate::render::render::PROFILE_CPU_CLOCK.get();
    #[cfg(any(test, feature = "test-support"))]
    let cpu_start = clock.map(|read| read());
    #[cfg(any(test, feature = "test-support"))]
    let start = std::time::Instant::now();
    let command = recorded.finish();
    #[cfg(any(test, feature = "test-support"))]
    let finished = std::time::Instant::now();
    #[cfg(any(test, feature = "test-support"))]
    let cpu_finished = clock.map(|read| read());
    gpu.queue.submit([command]);
    #[cfg(any(test, feature = "test-support"))]
    return [
        (finished - start).as_micros() as u32, finished.elapsed().as_micros() as u32,
        cpu_finished.zip(cpu_start).map_or(0, |(finish, start)| finish.saturating_sub(start) as u32),
        cpu_finished.zip(clock).map_or(0, |(finish, read)| read().saturating_sub(finish) as u32),
    ];
    #[cfg(not(any(test, feature = "test-support")))]
    [0; 4]
}

/// `desc`'s stages cut before each of `at` (clamped to the stage count,
/// in order): the segments between, each with the frame's targets and
/// shaders (so the frame's own targets are the same textures in each, and
/// keep what the segment before drew). Empty segments are left out; the
/// second of each pair is the cut the segment ends at (`None` for the last).
fn frame_segments(desc: &FrameDesc, at: &[usize]) -> Vec<(FrameDesc, Option<usize>)> {
    let count = desc.stages.len();
    let mut cuts: Vec<usize> = at.iter().map(|&k| k.min(count)).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut segments = Vec::new();
    let mut start = 0;
    for cut in cuts.iter().copied().map(Some).chain([None]) {
        let end = cut.unwrap_or(count);
        if end > start {
            let segment = FrameDesc { targets: desc.targets.clone(), stages: desc.stages[start..end].to_vec(), shaders: desc.shaders.clone() };
            segments.push((segment, cut));
        }
        start = end;
    }
    segments
}

/// `draw`'s frame `desc` run with its `passes` (see
/// [`ObjectDraw::frame_passes`]): without passes, one `run_frame`; with
/// them, the stages run in segments ([`frame_segments`]) with each pass
/// encoded at its place, what the encoder holds submitted after each
/// segment a pass follows (so the next segment's uniforms do not overwrite
/// this one's). A pass's failure goes into the stats' errors.
#[allow(clippy::too_many_arguments)]
fn run_draw_frame(
    gpu: &Gpu,
    draw: &dyn ObjectDraw,
    desc: &FrameDesc,
    passes: &[(usize, Arc<dyn FramePass>)],
    frame: &ModelGpuFrame,
    view: &View,
    caches: &mut ResourceCaches,
    encoder: &mut wgpu::CommandEncoder,
    targets: &SceneTargets,
) -> FrameStats {
    let scene = draw.scene();
    let visible = draw.visible();
    // The cloth as the bake stepped it, over the mesh's loaded sheet.
    if let Some(cloth) = draw.cloth() {
        cloth.write(gpu, &mut caches.meshes, scene);
    }
    if passes.is_empty() {
        return run_frame(gpu, desc, scene, &visible, caches, view, encoder, targets);
    }
    let count = desc.stages.len();
    let mut passes: Vec<(usize, &Arc<dyn FramePass>)> = passes.iter().map(|(k, pass)| ((*k).min(count), pass)).collect();
    passes.sort_by_key(|(k, _)| *k);
    let cuts: Vec<usize> = passes.iter().map(|(k, _)| *k).collect();
    let mut total = FrameStats::default();
    let encode_at = |k: usize, caches: &mut ResourceCaches, encoder: &mut wgpu::CommandEncoder, total: &mut FrameStats| {
        for (_, pass) in passes.iter().filter(|(at, _)| *at == k) {
            let mut cx = FramePassCx { gpu, encoder: &mut *encoder, targets, view, frame, desc, caches: &mut *caches, total };
            if let Err(why) = pass.encode(&mut cx) {
                let why = format!("{}: {why}", draw.name());
                if !total.errors.contains(&why) {
                    total.errors.push(why);
                }
            }
        }
    };
    // Passes before the first stage.
    if cuts.first() == Some(&0) {
        encode_at(0, caches, encoder, &mut total);
    }
    let mut start = 0;
    for (segment, cut) in frame_segments(desc, &cuts) {
        add_stats(&mut total, run_frame(gpu, &segment, scene, &visible, caches, view, encoder, targets));
        start += segment.stages.len();
        if let Some(k) = cut {
            debug_assert_eq!(k, start, "a segment ends at its cut");
            submit_through(gpu, encoder);
            encode_at(k, caches, encoder, &mut total);
        }
    }
    total
}

/// What a frame's stats say went wrong, if anything: failed pipelines and
/// the executor's errors (the object and level views both report them).
pub fn frame_problems(stats: &FrameStats) -> Option<String> {
    (stats.pipelines_failed > 0 || !stats.errors.is_empty())
        .then(|| format!("{} pipelines failed; {}", stats.pipelines_failed, stats.errors.join("; ")))
}

/// What the paint callback writes back for the UI to read next frame.
#[derive(Debug, Default)]
pub struct FrameReport {
    pub stats: Option<FrameStats>,
    pub failure: Option<String>,
    pub pipelines_pending: usize,
    /// Whether the view's picture is shown: a frame of its model left
    /// nothing out (POP-IN, `present`).
    pub shown: bool,
    /// The model's shaders built of those it asked for while it waits to
    /// be shown: the loading card's count.
    pub shaders: crate::render::views::render_view_present::Count,
}

/// One view's draws for one paint.
pub struct ObjectFrame {
    pub draws: Arc<[Arc<dyn ObjectDraw>]>,
    pub draws_id: u64,
    pub frame: Arc<ModelGpuFrame>,
    pub view: View,
    pub report: Arc<Mutex<FrameReport>>,
    pub snapshot: Option<SnapshotHook>,
}

impl ObjectFrame {
    /// Write what the frame did, for the UI's next frame.
    pub fn set_report(&self, stats: Option<FrameStats>, failure: Option<String>, pipelines_pending: usize) {
        let mut report = self.report.lock().unwrap_or_else(PoisonError::into_inner);
        *report = FrameReport { stats, failure, pipelines_pending, ..FrameReport::default() };
    }

    /// Note whether the view's picture is shown (after [`Self::set_report`]).
    pub fn set_shown(&self, shown: bool) {
        self.report.lock().unwrap_or_else(PoisonError::into_inner).shown = shown;
    }

    /// Note the loading card's shader count (after [`Self::set_report`]).
    pub fn set_shaders(&self, shaders: crate::render::views::render_view_present::Count) {
        self.report.lock().unwrap_or_else(PoisonError::into_inner).shaders = shaders;
    }
}

/// `object`'s snapshot hook (which draws its own pictures and leaves the
/// draws baked for them), the draws baked again for the view's frame, then
/// the draws in order into `targets` on `encoder`; the frame's stats over
/// every draw.
pub fn draw_object(
    gpu: &Gpu,
    object: &ObjectFrame,
    caches: &mut ResourceCaches,
    encoder: &mut wgpu::CommandEncoder,
    targets: &SceneTargets,
) -> FrameStats {
    let view = View { size: targets.size, ..object.view };
    if let Some(hook) = &object.snapshot {
        hook(&mut SnapshotCx { gpu, caches, draws: &object.draws, frame: &object.frame, size: targets.size });
        for draw in object.draws.iter() {
            draw.bake(&object.frame, targets.size);
        }
    }
    run_draws(gpu, &object.draws, &object.frame, &view, caches, encoder, targets)
}

/// `stats` added into `total`: the counts summed, the pipelines pending the
/// last's, the errors each once.
pub fn add_stats(total: &mut FrameStats, stats: FrameStats) {
    total.stages += stats.stages;
    total.stages_skipped += stats.stages_skipped;
    #[cfg(any(test, feature = "test-support"))]
    { total.passes_joined += stats.passes_joined; }
    total.draws += stats.draws;
    total.instances += stats.instances;
    total.triangles += stats.triangles;
    total.draws_waiting += stats.draws_waiting;
    total.picture_held |= stats.picture_held;
    total.waiting_pipelines += stats.waiting_pipelines;
    total.waiting_screens += stats.waiting_screens;
    total.waiting_textures += stats.waiting_textures;
    total.pipelines_pending = stats.pipelines_pending;
    total.pipelines_failed += stats.pipelines_failed;
    total.parts_without_pass += stats.parts_without_pass;
    total.layout_mismatches += stats.layout_mismatches;
    total.missing_textures += stats.missing_textures;
    total.frame_textures += stats.frame_textures;
    total.texture_uploads += stats.texture_uploads;
    total.texture_evictions += stats.texture_evictions;
    total.mesh_uploads += stats.mesh_uploads;
    total.mesh_evictions += stats.mesh_evictions;
    for error in stats.errors {
        if !total.errors.contains(&error) {
            total.errors.push(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_uniforms_are_shared_only_within_one_bake() {
        let mut first = FrameUniforms::new(true);
        assert_eq!(first.value("light", |_| Some(Gen3Value::Integer(1))), Some(Gen3Value::Integer(1)));
        assert_eq!(first.value("light", |_| panic!("resolved twice")), Some(Gen3Value::Integer(1)));
        assert_eq!(first.value("unset", |_| None), None);
        assert_eq!(first.value("unset", |_| panic!("resolved twice")), None);

        let mut next = FrameUniforms::new(true);
        assert_eq!(next.value("light", |_| Some(Gen3Value::Integer(2))), Some(Gen3Value::Integer(2)));

        let mut uncached = FrameUniforms::new(false);
        assert_eq!(uncached.value("light", |_| Some(Gen3Value::Integer(1))), Some(Gen3Value::Integer(1)));
        assert_eq!(uncached.value("light", |_| Some(Gen3Value::Integer(2))), Some(Gen3Value::Integer(2)));
    }

    /// Two draws' stats sum; an error both met is listed once; the pending
    /// pipelines are the last draw's (each frame's count is after it).
    #[test]
    fn stats_add_up_over_the_draws() {
        let mut total = FrameStats::default();
        add_stats(&mut total, FrameStats { draws: 3, triangles: 10, pipelines_pending: 4, errors: vec!["a".to_owned()], ..Default::default() });
        add_stats(&mut total, FrameStats { draws: 2, triangles: 5, pipelines_pending: 1, pipelines_failed: 1, errors: vec!["a".to_owned(), "b".to_owned()], ..Default::default() });
        assert_eq!((total.draws, total.triangles, total.pipelines_pending, total.pipelines_failed), (5, 15, 1, 1));
        assert_eq!(total.errors, ["a", "b"]);
    }

    /// A frame is cut before each pass: no pass, one segment; passes out of
    /// order or twice at one place, one cut each; a pass before the first
    /// stage cuts nothing off, one past the last ends the only segment.
    /// Every segment keeps the frame's targets.
    #[test]
    fn frames_are_cut_where_their_passes_go() {
        use crate::render::render_stages::StageDesc;
        use crate::render::render_stages::TargetDesc;
        let stage = |name| StageDesc { name, ..Default::default() };
        let desc = FrameDesc { targets: vec![TargetDesc::default()], stages: vec![stage("a"), stage("b"), stage("c")], shaders: Vec::new() };
        let names = |segments: Vec<(FrameDesc, Option<usize>)>| {
            segments.into_iter().map(|(segment, cut)| (segment.stages.iter().map(|s| s.name).collect::<Vec<_>>(), cut)).collect::<Vec<_>>()
        };
        assert_eq!(names(frame_segments(&desc, &[])), [(vec!["a", "b", "c"], None)]);
        assert_eq!(names(frame_segments(&desc, &[2, 1, 2])), [(vec!["a"], Some(1)), (vec!["b"], Some(2)), (vec!["c"], None)]);
        assert_eq!(names(frame_segments(&desc, &[0, 9])), [(vec!["a", "b", "c"], Some(3))]);
        assert!(frame_segments(&desc, &[1]).iter().all(|(segment, _)| segment.targets.len() == 1));
    }
}
