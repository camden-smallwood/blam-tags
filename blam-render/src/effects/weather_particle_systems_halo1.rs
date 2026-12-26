//! Halo CE weather: one camera-local population, submitted in the surface sort.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::bitmaps::bitmap_group_halo1::{CeSpriteFrame, read_sprite_sheet};
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::effects::weather_halo1::{WeatherParticleType, WeatherSimulation, weather_sprites_for_view};
use blam_sim::physics::point_physics::Medium;
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::render::render_fog_halo1::vertex_fog_survival;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::tag_options_halo1::{CeOption, FadeMode, ParticleOrientation};
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use crate::effects::effect_feed::{EffectStage, EffectStageDraw};
use crate::effects::weather::WeatherDraw;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::{Filter, SamplerState};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_quad_batches::{QuadKey, QuadList, QuadLook, QuadProgram, QuadRecord, QuadShaders, quad_indices, quad_mesh};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_transparents_halo1::ce_effect_stage;
use crate::render::render_visibility::VisibleLevel;
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState};
use crate::render_methods::render_method_submit::{MaterialSort, StorageData};

const WEATHER_SEED: u32 = 1;
const WHOLE_PAGE: CeSpriteFrame = CeSpriteFrame { rect: [0.0, 1.0, 0.0, 1.0], registration: [0.0; 2], image: 0 };

struct WeatherLook {
    sequences: Vec<Vec<CeSpriteFrame>>,
    pages: Vec<Option<QuadKey>>,
}

fn frame_of(sequences: &[Vec<CeSpriteFrame>], sequence: usize, frame: f32) -> CeSpriteFrame {
    sequences.get(sequence).filter(|frames| !frames.is_empty())
        .map_or(WHOLE_PAGE, |frames| frames[frame.max(0.0) as usize % frames.len()])
}

fn weather_blend(definition: &WeatherParticleType) -> FramebufferBlend {
    FramebufferBlend::from_list_number(definition.blend_function)
}

#[derive(Default)]
pub struct CeWeatherState {
    active: Option<ActiveWeather>,
}

struct ActiveWeather {
    system: usize,
    time: f64,
    simulation: WeatherSimulation,
}

pub struct CeWeather {
    assembly: Arc<LevelAssembly>,
    level: Level,
    looks: Vec<Vec<Option<WeatherLook>>>,
    instances: Vec<(QuadKey, u32)>,
}

impl CeWeather {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let Some(assembly) = level.assembly.halo1() else { return Ok(None) };
        let build = cx.materials()?;
        let textures = build.textures;
        let mut shaders = QuadShaders::new(build);
        let mut program = QuadProgram::new();
        let mut instances = Vec::new();
        let sampler = SamplerState { filter: Filter::Trilinear, address: [wgpu::AddressMode::Repeat; 3], ..SamplerState::LINEAR_CLAMP };
        let looks = assembly.weather_systems.iter().map(|system| {
            system.types.iter().map(|definition| {
                let bitmap = definition.sprite_bitmap.as_ref()?;
                let sheet = read_sprite_sheet(cx.tags, &bitmap.path)?;
                let source = BitmapUse::Tag(cx.tags.noted(cx.tags.key(bitmap))?);
                let look = QuadLook::Halo1 {
                    blend: weather_blend(definition), nonlinear_tint: definition.nonlinear_tint, second: None,
                    fades: FadeMode::from_number(usize::from(definition.fade_mode)).unwrap_or_default(),
                };
                let pages = (0..sheet.sizes.len()).map(|page| {
                    let image = textures.get(cx.tags, &source, page as u32, TextureKind::D2, sampler)?;
                    let source = shaders.source(look, image, None)?;
                    let key = program.key(sink, &source);
                    if !instances.iter().any(|(known, _)| *known == key) {
                        let mesh = sink.mesh(quad_mesh(program.material(key)?));
                        let slot = sink.instance(Instance {
                            mesh, transform: IDENTITY_TRANSFORM, lighting: Default::default(), cubemap: None, fade: Default::default(),
                            cluster: None, tags: DrawableTags::PARTICLES, pick: PickId::new(0, 0), object: None,
                            parts: PartChoice::None, layer: Layer::Weather,
                        });
                        instances.push((key, slot));
                    }
                    Some(key)
                }).collect();
                Some(WeatherLook { sequences: sheet.sequences, pages })
            }).collect()
        }).collect();
        if instances.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self { assembly: Arc::clone(&level.assembly), level: level.level.clone(), looks, instances }))
    }
}

impl LayerOutput for CeWeather {
    fn rebase(&mut self, at: SceneBase) {
        for (_, slot) in &mut self.instances {
            *slot += at.instance;
        }
    }
}

impl FrameFeature<Halo1Game> for CeWeather {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo1ViewState, out: &mut Halo1View) {
        let weather = &mut state.light.weather.halo1;
        let Some(assembly) = self.assembly.halo1() else { return };
        // From outside the map too, by the cluster the walk starts at: the one
        // the camera was in last (0x5FD810 reads what 0x66E3F0 does).
        let Some(cluster) = weather_cluster(cx.visible) else {
            weather.active = None;
            return;
        };
        let Some((bsp, _)) = assembly.cluster(cluster) else { return };
        let view = &cx.input.view;
        let eye = view.position;
        let (palette, underwater) = assembly.weather_palette_for_view(cluster, eye);
        let Some(system) = palette.and_then(|palette| bsp.weather_systems.get(usize::from(palette))).copied().flatten() else {
            weather.active = None;
            return;
        };
        let Some(definition) = assembly.weather_systems.get(system) else { return };
        if !cx.time.is_finite() {
            return;
        }
        if weather.active.as_ref().is_none_or(|active| active.system != system || active.time > cx.time) {
            let time = (cx.time - 1.0).max(0.0).min(cx.time);
            weather.active = Some(ActiveWeather { system, time, simulation: WeatherSimulation::new(Arc::clone(definition), WEATHER_SEED) });
        }
        let Some(active) = weather.active.as_mut() else { return };
        // The camera's own fog region chooses the medium (0x4B4240).
        let medium = if underwater { Medium::Water } else { Medium::Air };
        let wind = |point, use_| self.level.wind.at(self.level.cluster_at(point), point, cx.time, use_);
        active.simulation.step(eye, (cx.time - active.time).min(1.0) as f32, medium, &wind);
        active.time = cx.time;
        let planes = view.frustum();
        let sides = &planes[..planes.len().min(4)];
        let fog = out.fog.vertex_constants();
        let mut feed = QuadList::default();
        for ((kind, population), look) in definition.types.iter().zip(&active.simulation.populations).zip(&self.looks[system]) {
            let Some(look) = look else { continue };
            let sprites = weather_sprites_for_view(kind, population, eye, view.forward, sides, &bsp.weather_polyhedra);
            let shape = match ParticleOrientation::from_number(usize::from(kind.render_mode)).unwrap_or_default() {
                ParticleOrientation::ScreenFacing => QuadRecord::FACING,
                ParticleOrientation::ParallelToDirection => QuadRecord::PARALLEL,
                ParticleOrientation::PerpendicularToDirection => QuadRecord::PERPENDICULAR,
            };
            let sort = MaterialSort { offset: if kind.sort_bias { SortBias::CE_NEARER.offset() } else { 0.0 }, ..MaterialSort::default() };
            let mut pages: Vec<Vec<QuadRecord>> = (0..look.pages.len()).map(|_| Vec::new()).collect();
            let mut order = Vec::new();
            for sprite in sprites {
                let Some(particle) = population.particles.get(sprite.particle) else { continue };
                let frame = frame_of(&look.sequences, particle.sequence, particle.sprite);
                let Some(page) = pages.get_mut(frame.image) else { continue };
                if page.is_empty() {
                    order.push(frame.image);
                }
                let [left, right, top, bottom] = frame.rect;
                let axis = if kind.render_direction_source == 1 { particle.acceleration } else { particle.velocity };
                let axis = if axis == [0.0; 3] { [0.0, 0.0, 1.0] } else { axis };
                let [alpha, red, green, blue] = particle.color;
                let alpha = (alpha * sprite.fade * vertex_fog_survival(&fog, sprite.position)).clamp(0.0, 1.0);
                page.push(QuadRecord {
                    center: sprite.position, rotation: -particle.rotation, half: [particle.radius; 2], registration: [0.0; 2],
                    uv: [left, top, right, bottom], color: [red, green, blue, alpha], tint: [0.0; 4], axis, kind: shape,
                });
            }
            // `build_sprite` draws the pages of one weather type as groups
            // (0x671F20, 0x672330); each group has one point in the surface sort.
            for page in order {
                let Some(key) = look.pages[page] else { continue };
                let quads = &mut pages[page];
                let sum = quads.iter().fold([0.0; 3], |sum, quad| std::array::from_fn(|axis| sum[axis] + quad.center[axis]));
                let center = sum.map(|axis| axis / quads.len() as f32);
                let sort = SortKey::new(view, &sort, 0, center);
                for quad in quads.drain(..) {
                    feed.push(key, sort, quad);
                }
            }
        }
        if !feed.records.is_empty() {
            out.weather.feeds.push(WeatherDraw::Quads { feed: Arc::new(feed) });
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(view) = cx.game.halo1() else { return };
        for weather in &view.weather.feeds {
            let WeatherDraw::Quads { feed } = weather else { continue };
            let mut indices = Vec::new();
            let mut draws = Vec::with_capacity(feed.batches.len());
            for batch in &feed.batches {
                let Some((_, instance)) = self.instances.iter().find(|(key, _)| *key == batch.key) else { continue };
                let start = indices.len() as u32;
                indices.extend(quad_indices(batch.first..batch.first + batch.count));
                draws.push(EffectStageDraw::new(*instance, start..indices.len() as u32, Some(batch.sort)));
            }
            if !draws.is_empty() {
                let effect = EffectStage::new(draws, indices, empty_storage(), Default::default());
                out.push(Halo1Slot::Transparents, ce_effect_stage(Arc::new(effect)));
            }
        }
    }

    fn warm_stages(&self, _cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let indices: Vec<_> = quad_indices(0..1).collect();
        let draws = self.instances.iter().map(|&(_, instance)| EffectStageDraw::new(instance, 0..indices.len() as u32, None)).collect();
        let effect = EffectStage::new(draws, indices, empty_storage(), Default::default());
        out.push(Halo1Slot::Transparents, ce_effect_stage(Arc::new(effect)));
    }
}

/// The cluster whose weather a view draws.
pub(crate) fn weather_cluster(visible: Option<&VisibleLevel>) -> Option<ClusterReference> {
    visible?.start
}

// Weather binds its immutable QuadList from the view. EffectStage owns the
// submissions into the common sort; the corner-storage binding is unused.
fn empty_storage() -> StorageData {
    static UNUSED: std::sync::LazyLock<StorageData> = std::sync::LazyLock::new(|| StorageData::new(Arc::from([0u8; 16])));
    UNUSED.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Halo CE 0x5FD810 and Halo 2 0x80E650 ask for a cluster and not whether
    /// the camera is inside the map.
    #[test]
    fn weather_falls_for_a_camera_that_left_the_map() {
        let at = ClusterReference { bsp: 0, cluster: 3 };
        let left = VisibleLevel { start: Some(at), outside: true, ..VisibleLevel::default() };
        assert_eq!(weather_cluster(Some(&left)), Some(at));
        assert_eq!(weather_cluster(Some(&VisibleLevel::default())), None, "in no cluster yet");
    }

    #[test]
    fn animation_keeps_pages_in_the_sequence() {
        let other = CeSpriteFrame { image: 2, rect: [0.25, 0.5, 0.0, 0.5], ..WHOLE_PAGE };
        let sequences = [vec![WHOLE_PAGE, other]];
        assert_eq!(frame_of(&sequences, 0, 0.0).image, 0);
        assert_eq!(frame_of(&sequences, 0, 1.0), other);
        assert_eq!(frame_of(&sequences, 0, 2.0), WHOLE_PAGE);
    }
}
