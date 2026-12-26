//! Halo 3's, ODST's and Reach's light volumes, beams, contrails and leaves, for
//! levels and object previews. The simulation leaves the profiles; the kit's
//! own shaders make the corners and the colors of them.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::effects::effect_world::RunningPart;
use blam_sim::effects::light_volumes::LightVolumeDefinition;
use blam_sim::effects::particles::shader::SpriteShader;
use blam_sim::effects::strips::load::{StripDefinition, StripKind};
use blam_sim::effects::trail_world::TrailDefinition;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{Plane, SphereTest, sphere_test};

use super::contrail_gpu::{LEAVES, gather_leaves, gather_strips, leaf_instance, strip_constants};
use super::light_volume_gpu::{gather_volumes, volume_constants};
use super::particle_emitter_gpu_halo4::{EffectBatch, NativeConstants, NativeEffect, method_instance, part_seen, storage_of};
use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectDraw, EffectRecords, EffectStage, EffectView, EffectViewTerms, FeedPart, ParticleDrawProperties, ParticleFog, RecordKind, carried_shown, in_stored_pvs, stage_with_effects};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::CullKey;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawStage, Read, StageDesc, TargetRef, TargetSet};
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_view_features::FeatureGame;
use crate::render::views::game_views::{Halo3Game, Halo4Game, ReachGame};
use crate::render_methods::engine_rows::fade_depth_constants;

const PROFILES_PER_ROW: usize = 16;
/// `k_max_rows_per_strip`.
pub(crate) const ROWS: usize = 8;
/// What the shaders are given rows for.
pub(crate) const PROFILES: usize = PROFILES_PER_ROW * ROWS;

const FOG_TABLE: TargetRef = TargetRef::Frame(TargetId::FogTable);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrailSource {
    Volume,
    PointToPoint,
    Trail,
}

impl TrailSource {
    pub(super) fn of(strip: &StripDefinition) -> Self {
        match &strip.kind {
            StripKind::Beam(_) => Self::PointToPoint,
            StripKind::Contrail(_) => Self::Trail,
        }
    }
}

/// `g_strip` and the named members of `g_all_state`, then Reach's
/// `depth_constants`, as [`state_rows`] lays them out.
pub(super) fn state_constants(members: &[&str]) -> NativeConstants {
    let mut constants = NativeConstants::empty();
    constants.draw.push(("g_strip.m_row".to_owned(), 0..ROWS));
    for (index, member) in members.iter().enumerate() {
        constants.row(format!("g_all_state.{member}"), ROWS + index);
    }
    constants.row("depth_constants", ROWS + members.len());
    constants
}

pub(crate) fn scalar(value: f32) -> [f32; 4] {
    [value, 0.0, 0.0, 0.0]
}

pub(crate) fn xyz([x, y, z]: [f32; 3]) -> [f32; 4] {
    [x, y, z, 0.0]
}

/// The strip's own rows, whose profiles start at row `base` of the buffer.
pub(crate) fn strip_rows(base: u32) -> impl Iterator<Item = [f32; 4]> {
    (0..ROWS as u32).map(move |row| scalar((base + row) as f32))
}

pub(super) fn state_rows(base: u32, members: impl IntoIterator<Item = [f32; 4]>, depth: [f32; 4]) -> Vec<[f32; 4]> {
    strip_rows(base).chain(members).chain([depth]).collect()
}

/// One frame's profiles, each system's packed as its own shader unpacks them.
#[derive(Default)]
pub(crate) struct ProfileArena {
    pub words: Vec<u32>,
}

impl ProfileArena {
    /// The row the profiles start at: `profile_index_to_buffer_index` takes
    /// rows of sixteen, so records of other sizes can stand before them.
    pub fn append<const WORDS: usize>(&mut self, records: impl IntoIterator<Item = [u32; WORDS]>) -> u32 {
        let row_words = PROFILES_PER_ROW * WORDS;
        let row = self.words.len().div_ceil(row_words);
        self.words.resize(row * row_words, 0);
        self.words.extend(records.into_iter().flatten());
        row as u32
    }
}

/// What one view is shown of the running parts.
pub(super) struct TrailGather<'a, 'c> {
    pub cx: &'a FrameContext<'c>,
    pub terms: &'a EffectViewTerms,
    /// Reach's `depth_constants`, which turn the scene's depth into a distance.
    pub depth: [f32; 4],
    pub arena: ProfileArena,
    pub batch: EffectBatch,
    frustum: Vec<Plane>,
    instances: &'a HashMap<(DefinitionId, TrailSource), u32>,
}

impl TrailGather<'_, '_> {
    pub fn instance(&self, shader: &Arc<SpriteShader>, source: TrailSource) -> Option<u32> {
        self.instances.get(&(DefinitionId::of(shader), source)).copied()
    }

    /// Whether the view shows a part, by its sphere if it `has_bounds`.
    pub fn seen<D>(&self, part: &RunningPart<'_, D>, has_bounds: bool) -> bool {
        if has_bounds {
            sphere_test(&self.frustum, &part.bounds) != SphereTest::Outside && part_seen(self.cx, part)
        } else {
            carried_shown(self.cx.input, self.cx.world.objects, part.now.object) && in_stored_pvs(self.cx, part.pvs_location()).unwrap_or(true)
        }
    }
}

/// The scene instances of a world's light volumes, beams, contrails and leaves.
#[derive(Clone, Default)]
pub struct TrailLayer {
    instances: HashMap<(DefinitionId, TrailSource), u32>,
    leaves: HashMap<DefinitionId, u32>,
    /// Reach's fogged shaders read the level's fog table.
    reads_fog: bool,
    /// Halo 3 and ODST draw into the dark target too.
    dark: bool,
}

impl TrailLayer {
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let game = cx.known_game()?;
        if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) {
            return Ok(None);
        }
        let runnable = cx.effects.runnable();
        let mut layer = Self { dark: game != GameId::HaloReach, ..Self::default() };
        for volume in runnable.volumes.iter().flat_map(LightVolumeDefinition::elements) {
            if let LightVolumeDefinition::Later(volume) = &**volume {
                // A profile faces the camera from everywhere.
                layer.add(cx, sink, &volume.shader, TrailSource::Volume, CullKey::NONE);
            }
        }
        for trail in runnable.trails.iter().flat_map(TrailDefinition::elements) {
            if let TrailDefinition::Strip(strip) = &**trail {
                // Halo 3 Sapien 0x140850A10 lifts the cull for `double sided` alone.
                let cull = if strip.look.double_sided { CullKey::NONE } else { CullKey::BACK };
                layer.add(cx, sink, &strip.look.shader, TrailSource::of(strip), cull);
            }
        }
        for shader in runnable.leaves.iter().flat_map(|leaves| leaves.looks.iter().flatten()) {
            match leaf_instance(cx, sink, game, shader) {
                Ok(instance) => {
                    layer.leaves.insert(DefinitionId::of(shader), instance);
                }
                Err(why) => cx.note(format!("leaves: {why}")),
            }
        }
        Ok((!layer.instances.is_empty() || !layer.leaves.is_empty()).then_some(layer))
    }

    fn add(&mut self, cx: &LoadCx<'_>, sink: &mut SceneSink, shader: &Arc<SpriteShader>, source: TrailSource, cull: CullKey) {
        let key = (DefinitionId::of(shader), source);
        if self.instances.contains_key(&key) {
            return;
        }
        let (kind, constants) = match source {
            TrailSource::Volume => (NativeEffect::LightVolume, volume_constants()),
            TrailSource::PointToPoint => (NativeEffect::Beam, strip_constants()),
            TrailSource::Trail => (NativeEffect::Contrail, strip_constants()),
        };
        match method_instance(cx, sink, shader, kind, cull, constants) {
            Ok(instance) => {
                self.reads_fog |= shader.reach_fog;
                self.instances.insert(key, instance);
            }
            Err(why) => cx.note(format!("{source:?} shader: {why}")),
        }
    }

    fn targets(&self) -> TargetSet {
        let mut color = vec![TargetRef::Hdr];
        if self.dark {
            color.push(TargetRef::Frame(TargetId::Dark));
        }
        TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() }
    }

    fn sorted_stage(&self, effects: Arc<EffectStage>) -> StageDesc {
        let mut stage = transparents_stage(StageId::Transparents, self.targets(), TRANSPARENT_ENTRY);
        if self.reads_fog && matches!(&effects.terms.fog, ParticleFog::Reach(_)) {
            stage.reads.push((FOG_TABLE, Read::Material));
        }
        stage_with_effects(stage, effects)
    }

    /// Leaves are cut out, not blended: they write depth before the transparents.
    fn leaves_stage(&self, effects: Arc<EffectStage>) -> StageDesc {
        let draw = DrawStage { entry: LEAVES, order: DrawOrder::FrontToBack, ..DrawStage::default() };
        stage_with_effects(StageDesc { targets: self.targets(), ..StageDesc::draw(StageId::SolidParticles, draw) }, effects)
    }

    fn stages<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, solid: G::Slot) {
        let view = &cx.input.view;
        let terms = Arc::new(G::effect_terms(cx));
        let mut gather = TrailGather {
            cx,
            terms: &terms,
            depth: fade_depth_constants(view),
            arena: ProfileArena::default(),
            batch: EffectBatch::default(),
            frustum: view.frustum(),
            instances: &self.instances,
        };
        gather_volumes(&mut gather);
        gather_strips(&mut gather);
        let mut corners = Vec::new();
        let leaves = gather_leaves(&gather, &self.leaves, &mut corners);
        let TrailGather { arena, batch, .. } = gather;
        if let Some(effects) = leaves.stage_with(storage_of(&corners), terms.clone()) {
            out.push(solid, self.leaves_stage(effects));
        }
        if let Some(effects) = batch.stage_with(storage_of(&arena.words), terms.clone()) {
            out.push(G::TRANSPARENTS, self.sorted_stage(effects));
        }
    }

    fn warm_stages<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, solid: G::Slot) {
        let terms = Arc::new(G::effect_terms(cx));
        let warm = |instances: &mut dyn Iterator<Item = u32>| {
            let (batch, storage) = EffectBatch::warm(instances);
            batch.stage_with(storage, terms.clone())
        };
        if let Some(effects) = warm(&mut self.leaves.values().copied()) {
            out.push(solid, self.leaves_stage(effects));
        }
        if let Some(effects) = warm(&mut self.instances.values().copied()) {
            out.push(G::TRANSPARENTS, self.sorted_stage(effects));
        }
    }
}

impl LayerOutput for TrailLayer {
    fn rebase(&mut self, at: SceneBase) {
        for instance in self.instances.values_mut().chain(self.leaves.values_mut()) {
            *instance += at.instance;
        }
    }
}

macro_rules! feature {
    ($($game:ty => $solid:expr),+ $(,)?) => {$(
        impl FrameFeature<$game> for TrailLayer {
            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.stages::<$game>(cx, out, $solid);
            }

            fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.warm_stages::<$game>(cx, out, $solid);
            }
        }
    )+};
}

feature!(
    Halo3Game => Halo3Slot::SolidParticles,
    ReachGame => ReachSlot::SolidParticles,
    Halo4Game => Halo4Slot::SolidParticles,
);

pub(super) fn corner(position: [f32; 3], uv: [f32; 2], color: [f32; 4]) -> CornerRecord {
    CornerRecord { position, uv, color, fade: 1.0, ..CornerRecord::default() }
}

/// Appends one complete draw of Halo CE's or Halo 2's quads, four corners each.
pub(super) fn draw_corners(
    part: &FeedPart,
    view: &EffectView<'_>,
    out: &mut EffectRecords,
    records: impl IntoIterator<Item = CornerRecord>,
) {
    let first = out.corners.len();
    out.corners.extend(records);
    let count = out.corners.len() - first;
    if count == 0 {
        return;
    }
    let (Ok(base), Ok(count)) = (u32::try_from(first), u32::try_from(count)) else {
        out.corners.truncate(first);
        return;
    };
    out.push_particle_draw(EffectDraw {
        look: part.look.clone(),
        element: part.element,
        kind: RecordKind::Quads,
        base,
        count,
        sort: Some(part.sort(view.view)),
    }, ParticleDrawProperties { center: Some(part.center), ..ParticleDrawProperties::default() });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records of other sizes stand in one buffer, each run at a row of
    /// sixteen of its own.
    #[test]
    fn profiles_start_at_a_row_of_their_own_size() {
        let mut arena = ProfileArena::default();
        assert_eq!(arena.append([[1u32; 8]; 3]), 0);
        assert_eq!(arena.append([[2u32; 12]; 17]), 1);
        assert_eq!(arena.words[PROFILES_PER_ROW * 12], 2);
        let row = arena.append([[3u32; 16]]) as usize;
        assert_eq!(arena.words[row * PROFILES_PER_ROW * 16], 3);
    }

    #[test]
    fn the_rows_follow_the_names() {
        let constants = state_constants(&["m_offset", "m_origin"]);
        let rows = state_rows(5, [scalar(2.0), xyz([1.0, 2.0, 3.0])], [9.0; 4]);
        let of = |name: &str| constants.draw.iter().find(|(known, _)| known == name).map(|(_, range)| &rows[range.clone()]);
        assert_eq!(of("g_strip.m_row").expect("the strip's rows")[7], scalar(12.0));
        assert_eq!(of("g_all_state.m_offset"), Some(&[scalar(2.0)][..]));
        assert_eq!(of("g_all_state.m_origin"), Some(&[[1.0, 2.0, 3.0, 0.0]][..]));
        assert_eq!(of("depth_constants"), Some(&[[9.0; 4]][..]));
    }
}
