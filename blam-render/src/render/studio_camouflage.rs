//! What an object alone leaves of the page's backdrop.
//!
//! The games have no shader for this: they never show an object without a
//! scene. A page is drawn by the game's own passes, up to its last screen
//! effect, and the passes here come after them. What a game's composite leaves
//! in the alpha of the picture is a brightness for the smoothing of edges, so
//! the coverage is read from the light, never from the picture. Where there is
//! depth the light's alpha is whatever the game keeps there, and the depth says
//! that the pixel is solid.
//!
//! The light of an object alone is made over black and counts in its alpha how
//! much of the backdrop each pixel hides ([`PassState::counting_coverage`]). One
//! number cannot hold what a surface that multiplies the picture by its color
//! leaves (`multiply`, `double_multiply`), nor the `inv_alpha_blend` mode, which
//! keeps the source's alpha of what is under it. Those surfaces are drawn once
//! more into [`KEPT`], cleared to 1, which they multiply as they multiply the
//! picture ([`PassState::keeping_backdrop`]): the color by their color, the alpha
//! by their alpha. The kits have such surfaces over the open backdrop: Halo 3's
//! welding helmet glass, Reach's `oni_van_glass`, Halo 2 Anniversary's power-up
//! shells, Halo 4's `invisible.material` (`inv_alpha_blend`). Only a stage that
//! may draw such a pass is drawn again, and with none in the frame there is no
//! second draw and no [`KEPT`] at all ([`Keeping`]). Particles of effect batches
//! count like the rest.
//!
//! The games bend the picture behind a camouflaged object. An object alone has
//! no picture there but the backdrop, which is laid under the finished picture
//! and not known to its light. So the camouflage of each game is drawn once
//! more, with how much of the backdrop shows where in place of the picture
//! ([`MAP`]). What comes out ([`THROUGH`]) is how much of the backdrop each of
//! its pixels lets through, bent and tinted like the rest, and the last stage
//! lays the backdrop by it. Bloom sees none of the backdrop. The ground grid is
//! drawn into the picture before the camouflage copies it, so the camouflage
//! bends it as it bends the rest.
//!
//! [`PassState::counting_coverage`]: crate::rasterizer::rasterizer_states::PassState::counting_coverage
//! [`PassState::keeping_backdrop`]: crate::rasterizer::rasterizer_states::PassState::keeping_backdrop

use std::sync::{Arc, LazyLock};

use crate::rasterizer::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_stages::{
    ClearValues, Content, DrawStage, FrameDesc, SortedGroup, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::WorldRef;
use crate::render::screen_postprocess::ScreenPass;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::without_transfer;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};

/// How much of the backdrop shows, 0 to 1, where the camouflage takes the
/// picture from.
const MAP: TargetRef = TargetRef::Frame(TargetId::BackdropMap);

/// What the camouflage lets through of the backdrop. 0 where there is none.
const THROUGH: TargetRef = TargetRef::Frame(TargetId::BackdropThrough);

/// What the surfaces that multiply leave of the backdrop: by color in the
/// color, by `inv_alpha_blend` in the alpha. 1 where there are none.
const KEPT: TargetRef = TargetRef::Frame(TargetId::BackdropKept);

/// [`KEPT`] as it was when the camouflage first copied the picture: what the
/// camouflage bends. [`KEPT`] starts again at 1 then, for what is drawn over it.
const KEPT_BEHIND: TargetRef = TargetRef::Frame(TargetId::BackdropKeptBehind);

/// A double multiply leaves more than all of the backdrop.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

static MAP_PASS: LazyLock<ScreenPass> = LazyLock::new(|| {
    let text = MAP_TEXT.replace("OVER", "kept(textureLoad(input3, at, 0))").replace("BEHIND", "kept(textureLoad(input4, at, 0))");
    ScreenPass::new("studio backdrop map", 5, 0, &format!("{KEPT_TEXT}{text}"))
});

/// [`MAP_PASS`] of a frame that keeps nothing: no [`KEPT`] nor [`KEPT_BEHIND`].
static MAP_OPEN_PASS: LazyLock<ScreenPass> = LazyLock::new(|| {
    let text = MAP_TEXT.replace("OVER", "vec3<f32>(1.0)").replace("BEHIND", "vec3<f32>(1.0)");
    ScreenPass::new("studio backdrop map, nothing kept", 3, 0, &format!("{KEPT_TEXT}{text}"))
});

static BACKDROP: LazyLock<ScreenPass> = LazyLock::new(|| backdrop_pass("studio backdrop", 3, "vec3<f32>(0.0)", "vec3<f32>(1.0)"));

static BACKDROP_KEPT: LazyLock<ScreenPass> =
    LazyLock::new(|| backdrop_pass("studio backdrop kept", 4, "vec3<f32>(0.0)", "kept(textureLoad(input3, at, 0))"));

static BACKDROP_THROUGH: LazyLock<ScreenPass> = LazyLock::new(|| {
    backdrop_pass(
        "studio backdrop through camouflage",
        6,
        "textureLoad(input4, at, 0).rgb * kept(textureLoad(input3, at, 0))",
        "kept(textureLoad(input3, at, 0)) * kept(textureLoad(input5, at, 0))",
    )
});

/// [`BACKDROP_THROUGH`] of a frame that keeps nothing: its fourth input is
/// [`THROUGH`].
static BACKDROP_THROUGH_OPEN: LazyLock<ScreenPass> = LazyLock::new(|| {
    backdrop_pass("studio backdrop through camouflage, nothing kept", 4, "textureLoad(input3, at, 0).rgb", "vec3<f32>(1.0)")
});

/// What a texel of [`KEPT`] leaves of the backdrop.
const KEPT_TEXT: &str = r"
fn kept(texel: vec4<f32>) -> vec3<f32> {
    return texel.rgb * texel.a;
}
";

/// The inputs are the light, the depth, [`THROUGH`], then [`KEPT`] and
/// [`KEPT_BEHIND`] when the frame keeps any (`OVER`, `BEHIND`). A solid pixel
/// shows the backdrop only through camouflage, and what is drawn over that
/// hides it again.
const MAP_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let open = 1.0 - clamp(textureLoad(input0, at, 0).a, 0.0, 1.0);
    let over = OVER;
    let behind = over * BEHIND;
    let through = select(behind, textureLoad(input2, at, 0).rgb * over, textureLoad(input1, at, 0).r > 0.0);
    return vec4<f32>(open * through, 1.0);
}
";

/// `rows[0]`: the backdrop. `rows[1].x`: how much larger the light is than the
/// picture shows it. `SOLID`: what a solid pixel lets through, `OPEN` what
/// any other leaves, besides the coverage in the light's alpha.
const BACKDROP_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(input0));
    let uv = (frag.xy / size - vec2<f32>(0.5)) * rows[1].x + vec2<f32>(0.5);
    let at = clamp(vec2<i32>(uv * size), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    var open = vec3<f32>(1.0);
    if all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) {
        open -= clamp(textureLoad(input2, at, 0).a, 0.0, 1.0);
        if textureLoad(input1, at, 0).r > 0.0 {
            open *= SOLID;
        } else {
            open *= OPEN;
        }
    }
    let color = textureLoad(input0, vec2<i32>(frag.xy), 0).rgb;
    return vec4<f32>(color + rows[0].rgb * open, 1.0 - dot(open, vec3<f32>(1.0 / 3.0)));
}
";

fn backdrop_pass(label: &'static str, inputs: usize, solid: &str, open: &str) -> ScreenPass {
    let text = BACKDROP_TEXT.replace("SOLID", solid).replace("OPEN", open);
    ScreenPass::new(label, inputs, 2, &format!("{KEPT_TEXT}{text}"))
}

/// The stage that lays the picture of an object alone, made over black and
/// copied to `picture`, over `backdrop`: by the coverage in the light's alpha,
/// and solid where it has depth. `scale`: how much larger the light is than the
/// picture shows it. [`show_backdrop_through`] adds what multiplies and what
/// camouflage lets through.
pub(crate) fn backdrop_stage(picture: TargetRef, backdrop: [f32; 3], scale: f32) -> StageDesc {
    let [r, g, b] = backdrop;
    BACKDROP.draw(StageId::Backdrop, &[picture, TargetRef::Depth, TargetRef::Hdr], TargetRef::Ldr, &[[r, g, b, 0.0], [scale, 0.0, 0.0, 0.0]])
}

/// The programs of [`backdrop_stage`] and [`show_backdrop_through`].
pub(crate) fn passes() -> [&'static ScreenPass; 6] {
    [&*MAP_PASS, &*BACKDROP, &*BACKDROP_KEPT, &*BACKDROP_THROUGH, &*MAP_OPEN_PASS, &*BACKDROP_THROUGH_OPEN]
}

/// Adds to the finished recipe of an object alone what its surfaces that
/// multiply and its camouflage need to show the backdrop. Other recipes stay
/// as they are. `visible`: what the frame draws of `world`.
pub(crate) fn show_backdrop_through(frame: &mut FrameDesc, world: WorldRef<'_>, visible: &VisibleSet) {
    if !frame.coverage {
        return;
    }
    let keeping = Keeping::of(world, visible, &frame.stages);
    lay_backdrop(frame, &keeping);
}

/// [`show_backdrop_through`] with what the frame's passes keep known. The
/// stages of a sorted list's groups are laid where they are, each group's in
/// the order listed: what is added after a copy goes with it when the planner
/// moves the copy to the group drawn first ([`goes_with_copy`]).
fn lay_backdrop(frame: &mut FrameDesc, keeping: &Keeping) {
    if !frame.coverage {
        return;
    }
    let source = all_stages(&frame.stages).find_map(camouflage_source);
    if let Some(source) = source {
        grid_before_copy(&mut frame.stages, source);
    }
    let any_kept = all_stages(&frame.stages).any(|stage| keeping.draws_in(stage));
    let mut stages = Vec::with_capacity(frame.stages.len() + 8);
    if any_kept {
        stages.push(clear(KEPT, 1.0));
    }
    let mut laying = Laying { keeping, source, any_kept, copied: false };
    for stage in std::mem::take(&mut frame.stages) {
        laying.lay(stage, &mut stages);
    }
    let copied = laying.copied;
    frame.stages = stages;
    let mut targets = Vec::new();
    if any_kept {
        targets.push(TargetId::BackdropKept);
    }
    if copied {
        targets.extend([TargetId::BackdropMap, TargetId::BackdropThrough]);
        if any_kept {
            targets.push(TargetId::BackdropKeptBehind);
        }
    }
    frame.targets.extend(targets.into_iter().map(|id| TargetDesc::full(id, FORMAT)));
}

/// What [`lay_backdrop`] knows of the frame as it goes through its stages.
struct Laying<'a> {
    keeping: &'a Keeping,
    source: Option<TargetRef>,
    any_kept: bool,
    /// The camouflage has copied the picture.
    copied: bool,
}

impl Laying<'_> {
    /// `stage` and what it needs drawn after it, onto `out`.
    fn lay(&mut self, mut stage: StageDesc, out: &mut Vec<StageDesc>) {
        if let StageKind::Draw(draw) = &mut stage.kind
            && !draw.sorted_groups.is_empty()
        {
            let groups: Vec<SortedGroup> = draw
                .sorted_groups
                .iter()
                .map(|group| {
                    let mut stages = Vec::with_capacity(group.stages.len() + 4);
                    for inner in group.stages.iter().cloned() {
                        self.lay(inner, &mut stages);
                    }
                    SortedGroup { center: group.center, offset: group.offset, stages }
                })
                .collect();
            draw.sorted_groups = groups.into();
        }
        let (source, any_kept) = (self.source, self.any_kept);
        let is_copy = source.is_some_and(|source| is_copy_of(&stage, source));
        let kept = self.keeping.draws_in(&stage).then(|| into_kept(&stage));
        let again = source.filter(|_| self.copied && camouflage_source(&stage).is_some()).map(|source| over_backdrop(&stage, source));
        let is_end = stage.id == StageId::Backdrop;
        out.push(stage);
        out.extend(kept);
        if is_copy {
            if !std::mem::replace(&mut self.copied, true) {
                out.push(clear(THROUGH, 0.0));
                if any_kept {
                    out.push(StageDesc::copy(StageId::BackdropKept, KEPT, KEPT_BEHIND));
                    out.push(clear(KEPT, 1.0));
                }
            }
            out.push(if any_kept {
                MAP_PASS.draw(StageId::BackdropMap, &[TargetRef::Hdr, TargetRef::Depth, THROUGH, KEPT, KEPT_BEHIND], MAP, &[])
            } else {
                MAP_OPEN_PASS.draw(StageId::BackdropMap, &[TargetRef::Hdr, TargetRef::Depth, THROUGH], MAP, &[])
            });
        }
        out.extend(again);
        if is_end && let Some(end) = out.last_mut() {
            let (inputs, pass): (Vec<TargetRef>, &ScreenPass) = match (self.copied, any_kept) {
                (false, false) => (Vec::new(), &*BACKDROP),
                (false, true) => (vec![KEPT], &*BACKDROP_KEPT),
                (true, true) => (vec![KEPT, THROUGH, KEPT_BEHIND], &*BACKDROP_THROUGH),
                (true, false) => (vec![THROUGH], &*BACKDROP_THROUGH_OPEN),
            };
            end.targets.inputs.extend(inputs);
            if let StageKind::FullScreen(screen) = &mut end.kind {
                screen.shader = pass.shader();
            }
        }
    }
}

/// Whether `stage` is one that [`lay_backdrop`] puts right after a copy of the
/// picture for the camouflage: it starts what the copy starts and maps the
/// picture as the copy holds it, so it goes where the copy goes when the
/// planner moves a copy to another group of a sorted list
/// (`render_plan::splice_groups`).
pub(crate) fn goes_with_copy(stage: &StageDesc) -> bool {
    match stage.id {
        StageId::BackdropKeptClear | StageId::BackdropMap => true,
        StageId::BackdropKept => matches!(stage.kind, StageKind::Copy { .. }),
        _ => false,
    }
}

/// `stages` and the stages of their sorted groups.
fn all_stages(stages: &[StageDesc]) -> impl Iterator<Item = &StageDesc> {
    stages.iter().flat_map(|stage| std::iter::once(stage).chain(group_stages(stage)))
}

/// The stages of `stage`'s sorted groups, if it is a sorted list.
fn group_stages(stage: &StageDesc) -> impl Iterator<Item = &StageDesc> {
    let groups: &[SortedGroup] = match &stage.kind {
        StageKind::Draw(draw) => &draw.sorted_groups,
        _ => &[],
    };
    groups.iter().flat_map(|group| group.stages.iter())
}

/// The entries whose pass leaves part of the backdrop by multiplying
/// ([`PassState::keeping_backdrop`]), of every material the frame may draw:
/// the parts of its visible instances and the particles of its effect batches.
///
/// [`PassState::keeping_backdrop`]: crate::rasterizer::rasterizer_states::PassState::keeping_backdrop
#[derive(Debug, Default)]
struct Keeping(Vec<EntryName>);

impl Keeping {
    fn of(world: WorldRef<'_>, visible: &VisibleSet, stages: &[StageDesc]) -> Self {
        let batches = all_stages(stages).filter_map(|stage| match &stage.kind {
            StageKind::Draw(draw) => Some(draw.effects.iter()),
            _ => None,
        });
        let particles = batches.flatten().flat_map(|batch| batch.draws.iter().map(|draw| draw.instance));
        let mut materials = Vec::new();
        for slot in visible.instances.iter().map(|(slot, _)| *slot).chain(particles) {
            if slot as usize >= world.instances.len() {
                continue;
            }
            let Some(mesh) = world.assets.meshes.get(world.instance(slot).mesh.0 as usize) else { continue };
            materials.extend(mesh.desc.parts.iter().map(|part| part.material.0));
        }
        materials.sort_unstable();
        materials.dedup();
        let mut entries = Vec::new();
        for material in materials {
            let Some(material) = world.assets.materials.get(material as usize) else { continue };
            material.passes.passes(&mut |entry, _, pass| {
                if !entries.contains(&entry) && pass.state.clone().keeping_backdrop().is_some() {
                    entries.push(entry);
                }
            });
        }
        Self(entries)
    }

    /// Whether `stage` draws into the light and may draw a pass that keeps
    /// part of the backdrop. Camouflage keeps its own count.
    fn draws_in(&self, stage: &StageDesc) -> bool {
        let StageKind::Draw(draw) = &stage.kind else { return false };
        if stage.targets.color.first() != Some(&TargetRef::Hdr) || matches!(stage.id, StageId::Camo | StageId::CamoBackdrop) {
            return false;
        }
        if let Some(state) = &draw.state_override {
            return !self.0.is_empty() && state.clone().keeping_backdrop().is_some();
        }
        // The PRT switch may turn the entry into its own without transfer, and
        // a sorted stage's particles answer by the transparent entry.
        let effects = (!draw.effects.is_empty()).then_some(TRANSPARENT_ENTRY);
        [Some(draw.entry), without_transfer(draw.entry), effects].into_iter().flatten().any(|entry| self.0.contains(&entry))
    }
}

/// A stage that clears `target` to `value`.
fn clear(target: TargetRef, value: f64) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![target], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some([value; 4]), ..ClearValues::default() }),
        ..StageDesc::clear(StageId::BackdropKeptClear)
    }
}

/// Whether `stage` copies the picture to `source` for the camouflage.
fn is_copy_of(stage: &StageDesc, source: TargetRef) -> bool {
    stage.id == StageId::BehindCopy && matches!(stage.kind, StageKind::Copy { from: TargetRef::Hdr, to } if to == source)
}

/// `stage` once more into [`KEPT`]: only its surfaces that multiply draw
/// there, in color or in alpha, its effect batches' particles too. It copies
/// nothing, clears nothing and leaves the depth alone.
fn into_kept(stage: &StageDesc) -> StageDesc {
    let mut again = stage.clone();
    again.id = StageId::BackdropKept;
    again.targets.color = vec![KEPT];
    again.depth_read_only = true;
    again.clear = None;
    again.content = Content::Keep;
    again.keep = None;
    if let StageKind::Draw(draw) = &mut again.kind {
        draw.copy_before.clear();
        draw.sorted_groups = Arc::default();
    }
    again
}

/// The ground grid is part of what is behind a camouflaged object: it is drawn
/// into the light before the camouflage copies the picture, so it is bent like
/// the rest and shows where the camouflage lets the backdrop through. What is
/// drawn after the copy blends over it.
/// A copy in a sorted group is drawn somewhere in its list: the grid goes
/// before the list.
fn grid_before_copy(stages: &mut Vec<StageDesc>, source: TargetRef) {
    let Some(grid) = stages.iter().position(|stage| stage.id == StageId::HelpersUnder) else { return };
    let holds_copy = |stage: &StageDesc| is_copy_of(stage, source) || group_stages(stage).any(|inner| is_copy_of(inner, source));
    let Some(copy) = stages.iter().position(holds_copy) else { return };
    if grid > copy {
        let stage = stages.remove(grid);
        stages.insert(copy, stage);
    }
}

/// The copy of the picture that a camouflage stage bends. `None`: another stage.
fn camouflage_source(stage: &StageDesc) -> Option<TargetRef> {
    let is_camouflage = stage.id == StageId::Camo && matches!(stage.kind, StageKind::Draw(_));
    is_camouflage.then(|| stage.reads.first().map(|(target, _)| *target))?
}

/// `stage` once more into [`THROUGH`], with [`MAP`] in place of `source`.
fn over_backdrop(stage: &StageDesc, source: TargetRef) -> StageDesc {
    let mut again = stage.clone();
    again.id = StageId::CamoBackdrop;
    again.targets.color = vec![THROUGH];
    again.depth_read_only = true;
    for (target, _) in &mut again.reads {
        if *target == source {
            *target = MAP;
        }
    }
    if let StageKind::Draw(DrawStage { overrides, .. }) = &mut again.kind {
        let overrides = Arc::make_mut(overrides.get_or_insert_default());
        let role = TextureSlot::Role(ExternTexture::CamoSource);
        let map = |sampler| MaterialTexture::frame(MAP, sampler);
        overrides.textures.retain(|(_, slot, _)| *slot != role);
        overrides.textures.push((None, role, map(SamplerState::bilinear_clamp())));
    }
    again
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::Read;

    const GLASS: EntryName = EntryName("studio test glass");

    fn light(id: StageId) -> StageDesc {
        StageDesc { targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() }, ..StageDesc::draw(id, DrawStage::default()) }
    }

    fn recipe(camouflage: bool) -> FrameDesc {
        let source = TargetRef::Frame(TargetId::Behind);
        let mut stages = vec![light(StageId::StaticLighting)];
        if camouflage {
            stages.push(StageDesc::copy(StageId::BehindCopy, TargetRef::Hdr, source));
            stages.push(StageDesc { reads: vec![(source, Read::Sample)], ..light(StageId::Camo) });
        }
        stages.push(light(StageId::Transparents));
        stages.push(StageDesc::clear(StageId::HelpersUnder));
        stages.push(backdrop_stage(TargetRef::Frame(TargetId::Spare0), [0.5; 3], 1.0));
        FrameDesc { stages, coverage: true, ..FrameDesc::default() }
    }

    /// Every stage of [`recipe`] may draw a pass that multiplies.
    fn all_keep() -> Keeping {
        Keeping(vec![DrawStage::default().entry])
    }

    fn ids(frame: &FrameDesc) -> Vec<StageId> {
        frame.stages.iter().map(|stage| stage.id).collect()
    }

    fn has_target(frame: &FrameDesc, id: TargetId) -> bool {
        frame.targets.iter().any(|target| target.id == id)
    }

    /// Every stage that draws into the light draws once more into what is kept
    /// of the backdrop, and the last stage lays the backdrop by it.
    #[test]
    fn what_multiplies_the_backdrop_is_kept_by_color() {
        let mut frame = recipe(false);
        lay_backdrop(&mut frame, &all_keep());
        use StageId as S;
        assert_eq!(ids(&frame), [S::BackdropKeptClear, S::StaticLighting, S::BackdropKept, S::Transparents, S::BackdropKept, S::HelpersUnder, S::Backdrop]);
        assert!(frame.stages.iter().filter(|stage| stage.id == S::BackdropKept).all(|stage| stage.targets.color == [KEPT] && stage.depth_read_only));
        let end = frame.stages.last().expect("the last stage");
        assert_eq!(end.targets.inputs.last(), Some(&KEPT));
        assert!(has_target(&frame, TargetId::BackdropKept));
        // A frame of a level has no backdrop.
        let mut level = FrameDesc { coverage: false, ..recipe(false) };
        lay_backdrop(&mut level, &all_keep());
        assert_eq!(level.stages.len(), recipe(false).stages.len());
    }

    /// With no pass in the frame that multiplies there is no second draw, no
    /// target for it, and the last stage lays the backdrop by the coverage
    /// alone. Only a stage that may draw such a pass is drawn again.
    #[test]
    fn a_frame_that_multiplies_nothing_draws_nothing_twice() {
        use StageId as S;
        let mut frame = recipe(false);
        let inputs = frame.stages.last().expect("the last stage").targets.inputs.clone();
        lay_backdrop(&mut frame, &Keeping::default());
        assert_eq!(ids(&frame), [S::StaticLighting, S::Transparents, S::HelpersUnder, S::Backdrop]);
        assert!(frame.targets.is_empty());
        assert_eq!(frame.stages.last().expect("the last stage").targets.inputs, inputs);

        let mut frame = recipe(false);
        if let StageKind::Draw(draw) = &mut frame.stages[1].kind {
            draw.entry = GLASS;
        }
        lay_backdrop(&mut frame, &Keeping(vec![GLASS]));
        assert_eq!(ids(&frame), [S::BackdropKeptClear, S::StaticLighting, S::Transparents, S::BackdropKept, S::HelpersUnder, S::Backdrop]);
    }

    /// A stage's particles answer by the transparent entry: a stage with
    /// effect batches is drawn again when a particle multiplies, and its copy
    /// holds the batches.
    #[test]
    fn particles_that_multiply_are_drawn_again() {
        use crate::effects::effect_feed::{EffectStage, EffectStageDraw};
        use crate::render_methods::render_method_submit::StorageData;
        let batch = EffectStage::new(vec![EffectStageDraw::new(0, 0..3, None)], vec![0, 1, 2], StorageData::new(Arc::from([0u8; 4])), Arc::default());
        let mut frame = recipe(false);
        if let StageKind::Draw(draw) = &mut frame.stages[1].kind {
            draw.entry = GLASS;
            draw.effects.push(Arc::new(batch));
        }
        lay_backdrop(&mut frame, &Keeping(vec![TRANSPARENT_ENTRY]));
        use StageId as S;
        assert_eq!(ids(&frame), [S::BackdropKeptClear, S::StaticLighting, S::Transparents, S::BackdropKept, S::HelpersUnder, S::Backdrop]);
        let StageKind::Draw(kept) = &frame.stages[3].kind else { panic!("a draw stage") };
        assert_eq!(kept.effects.len(), 1);
    }

    /// The ground grid goes into the picture that the camouflage bends, and
    /// what the surfaces behind it kept is bent with it.
    #[test]
    fn the_grid_is_behind_a_camouflaged_object() {
        let mut frame = recipe(true);
        lay_backdrop(&mut frame, &all_keep());
        use StageId as S;
        assert_eq!(ids(&frame), [
            S::BackdropKeptClear, S::StaticLighting, S::BackdropKept, S::HelpersUnder, S::BehindCopy, S::BackdropKeptClear, S::BackdropKept,
            S::BackdropKeptClear, S::BackdropMap, S::Camo, S::CamoBackdrop, S::Transparents, S::BackdropKept, S::Backdrop,
        ]);
        let end = frame.stages.last().expect("the last stage");
        assert_eq!(end.targets.inputs[3..], [KEPT, THROUGH, KEPT_BEHIND]);
        for id in [TargetId::BackdropMap, TargetId::BackdropThrough, TargetId::BackdropKept, TargetId::BackdropKeptBehind] {
            assert!(has_target(&frame, id), "{id:?}");
        }
    }

    /// Halo 3's camouflage is in groups of the see-through list, the copy
    /// leading the first group listed. What is laid after the copy and after
    /// each camouflage goes in its group, where it moves with them, the grid
    /// goes before the list, and the backdrop is let through.
    #[test]
    fn camouflage_in_sorted_groups_is_laid_in_its_groups() {
        use StageId as S;
        let source = TargetRef::Frame(TargetId::Behind);
        let camo = || StageDesc { reads: vec![(source, Read::Sample)], ..light(S::Camo) };
        let group = |stages: Vec<StageDesc>| SortedGroup { center: [0.0; 3], offset: 0.0, stages };
        let frame = || {
            let mut list = light(S::Transparents);
            if let StageKind::Draw(draw) = &mut list.kind {
                draw.sorted_groups = vec![group(vec![StageDesc::copy(S::BehindCopy, TargetRef::Hdr, source), camo()]), group(vec![camo()])].into();
            }
            let stages = vec![light(S::StaticLighting), list, StageDesc::clear(S::HelpersUnder), backdrop_stage(TargetRef::Frame(TargetId::Spare0), [0.5; 3], 1.0)];
            FrameDesc { stages, coverage: true, ..FrameDesc::default() }
        };
        let groups = |frame: &FrameDesc| -> Vec<Vec<StageId>> {
            let list = frame.stages.iter().find(|stage| stage.id == S::Transparents).expect("the list");
            let StageKind::Draw(list) = &list.kind else { panic!("a draw") };
            list.sorted_groups.iter().map(|group| group.stages.iter().map(|stage| stage.id).collect()).collect()
        };

        let mut open = frame();
        lay_backdrop(&mut open, &Keeping::default());
        assert_eq!(ids(&open), [S::StaticLighting, S::HelpersUnder, S::Transparents, S::Backdrop]);
        assert_eq!(groups(&open), [
            vec![S::BehindCopy, S::BackdropKeptClear, S::BackdropMap, S::Camo, S::CamoBackdrop],
            vec![S::Camo, S::CamoBackdrop],
        ]);
        assert_eq!(open.stages.last().expect("the last stage").targets.inputs[3..], [THROUGH]);
        assert!(has_target(&open, TargetId::BackdropMap) && has_target(&open, TargetId::BackdropThrough));

        let mut kept = frame();
        lay_backdrop(&mut kept, &all_keep());
        let laid = groups(&kept);
        assert_eq!(laid[0][..5], [S::BehindCopy, S::BackdropKeptClear, S::BackdropKept, S::BackdropKeptClear, S::BackdropMap]);
        let StageKind::Draw(list) = &kept.stages.iter().find(|stage| stage.id == S::Transparents).expect("the list").kind else { panic!("a draw") };
        assert!(list.sorted_groups[0].stages[1..5].iter().all(goes_with_copy));
        assert!(!goes_with_copy(&list.sorted_groups[0].stages[5]));
        assert_eq!(kept.stages.last().expect("the last stage").targets.inputs[3..], [KEPT, THROUGH, KEPT_BEHIND]);
    }

    /// Camouflage with nothing that multiplies lets the backdrop through
    /// without anything kept.
    #[test]
    fn camouflage_alone_keeps_nothing() {
        let mut frame = recipe(true);
        lay_backdrop(&mut frame, &Keeping::default());
        use StageId as S;
        assert_eq!(ids(&frame), [
            S::StaticLighting, S::HelpersUnder, S::BehindCopy, S::BackdropKeptClear, S::BackdropMap, S::Camo, S::CamoBackdrop, S::Transparents, S::Backdrop,
        ]);
        let map = frame.stages.iter().find(|stage| stage.id == S::BackdropMap).expect("the map");
        assert_eq!(map.targets.inputs, [TargetRef::Hdr, TargetRef::Depth, THROUGH]);
        let end = frame.stages.last().expect("the last stage");
        assert_eq!(end.targets.inputs[3..], [THROUGH]);
        assert!(has_target(&frame, TargetId::BackdropMap) && has_target(&frame, TargetId::BackdropThrough));
        assert!(!has_target(&frame, TargetId::BackdropKept) && !has_target(&frame, TargetId::BackdropKeptBehind));
    }
}
