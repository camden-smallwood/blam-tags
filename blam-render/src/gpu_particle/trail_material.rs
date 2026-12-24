//! Materials for the corners emitted by the trail and volume worlds.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::particles::shader::{ParticleCorner, SpriteShader};
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::game::GameId;
use blam_tags::render_method::AlphaBlendMode;

use super::light_volume_gpu::VolumeMaterials;
use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectDraw, EffectFeed, EffectLayer, EffectMaterial, EffectRecords, EffectStage, EffectView, FeedPart, ParticleDrawProperties, RecordKind};
use crate::effects::particle_emitter_material::{ParticleMaterial, ParticleReads};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_view_features::FeatureGame;
use crate::render_methods::material_build::{MaterialBuild, guarded_result};
use crate::render_methods::render_method_submit::MaterialTexture;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum TrailSource {
    Volume,
    PointToPoint,
    Trail,
}

impl TrailSource {
    pub(crate) const fn element(self) -> u16 {
        self as u16
    }
}

/// A feed names a source kind. EffectLayer indexes the registered materials
/// for a shader densely, even when only one of its source kinds is present.
struct TrailFeeds {
    feeds: Vec<Box<dyn EffectFeed>>,
    slots: HashMap<DefinitionId, [Option<u16>; 3]>,
}

impl EffectFeed for TrailFeeds {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let first = out.draws.len();
        for feed in &self.feeds {
            feed.gather(view, &|part| self.slot(&part.look, part.element).is_some() && seen(part), out);
        }
        for draw in &mut out.draws[first..] {
            draw.element = self.slot(&draw.look, draw.element).unwrap_or(u16::MAX);
        }
    }
}

impl TrailFeeds {
    fn slot(&self, look: &DefinitionId, element: u16) -> Option<u16> {
        self.slots.get(look)?.get(usize::from(element)).copied().flatten()
    }
}

/// Strips, beams, volumes, leaves and tracers read the same corner buffer.
#[derive(Clone)]
pub struct TrailLayer {
    layer: EffectLayer,
    volumes: VolumeMaterials,
}

impl TrailLayer {
    pub fn new(sink: &mut SceneSink, feeds: Vec<Box<dyn EffectFeed>>, looks: Vec<(TrailSource, Arc<SpriteShader>)>) -> Self {
        Self::build(sink, feeds, looks, None, VolumeMaterials::default())
    }

    /// In a loaded world, use its exact game family and resolve maps by tag
    /// version through the material build's texture table.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, feeds: Vec<Box<dyn EffectFeed>>, mut looks: Vec<(TrailSource, Arc<SpriteShader>)>) -> Result<Self, LoadError> {
        let game = cx.known_game()?;
        let volumes = if matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) {
            let volumes = VolumeMaterials::load(cx, sink, &looks)?;
            looks.retain(|(source, shader)| *source != TrailSource::Volume || !volumes.contains(shader));
            volumes
        } else {
            VolumeMaterials::default()
        };
        Ok(Self::build(sink, feeds, looks, Some((game, cx.materials()?)), volumes))
    }

    fn build(sink: &mut SceneSink, feeds: Vec<Box<dyn EffectFeed>>, looks: Vec<(TrailSource, Arc<SpriteShader>)>, build: Option<(GameId, &MaterialBuild<'_>)>, volumes: VolumeMaterials) -> Self {
        let mut slots: HashMap<DefinitionId, [Option<u16>; 3]> = HashMap::new();
        let mut materials = Vec::new();
        for (source, shader) in looks {
            let id = DefinitionId::of(&shader);
            let elements = slots.entry(id.clone()).or_default();
            let source = usize::from(source.element());
            if elements[source].is_some() {
                continue;
            }
            let game = build.map_or_else(|| shader_game(&shader), |(game, _)| game);
            let reads = ParticleReads { depth: true, behind: true, fog: true };
            // An alpha-tested leaf writes depth before transparent effects.
            // Keep registration on the simulation's unchanged shader Arc.
            let shader = if shader.alpha_test && shader.blend != AlphaBlendMode::Opaque {
                Arc::new(SpriteShader { blend: AlphaBlendMode::Opaque, ..(*shader).clone() })
            } else {
                shader
            };
            let make = || ParticleMaterial::of(&shader, None, game, reads).map(|material| match build {
                Some((_, build)) => material.with_textures(build),
                None => material,
            });
            // A panic while it is made costs this look alone. Without a world
            // there is no report to note it in.
            let made = match build {
                Some((_, build)) => guarded_result(build.tags, None, make),
                None => make(),
            };
            match made {
                Ok(material) => {
                    elements[source] = Some(elements.iter().flatten().count() as u16);
                    materials.push((id, EffectMaterial::Particles(Arc::new(material))));
                }
                Err(error) => {
                    if let Some((_, build)) = build {
                        build.tags.note(error);
                    }
                }
            }
        }
        let layer = EffectLayer::new(sink, vec![Box::new(TrailFeeds { feeds, slots })], materials);
        Self { layer, volumes }
    }

    pub(crate) fn distortion<G: FeatureGame>(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        self.layer.distortion::<G>(cx)
    }
}

fn shader_game(shader: &SpriteShader) -> GameId {
    match &shader.material {
        SurfaceShader::Material(_) => GameId::Halo4,
        SurfaceShader::Method(method) if method.method.version >= 9 => GameId::HaloReach,
        SurfaceShader::Method(_) | SurfaceShader::Failed { .. } => GameId::Halo3,
        SurfaceShader::Halo1(_) => GameId::HaloCe,
        SurfaceShader::Halo2(_) => GameId::Halo2,
    }
}

impl LayerOutput for TrailLayer {
    fn rebase(&mut self, at: SceneBase) {
        self.layer.rebase(at);
        self.volumes.rebase(at);
    }
}

impl<G: FeatureGame> FrameFeature<G> for TrailLayer
where
    EffectLayer: FrameFeature<G>,
{
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<G>) {
        <EffectLayer as FrameFeature<G>>::stages(&self.layer, cx, out);
        if let Some(stage) = self.volumes.stage::<G>(cx, false) {
            out.push(G::TRANSPARENTS, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<G>) {
        <EffectLayer as FrameFeature<G>>::warm_stages(&self.layer, cx, out);
        if let Some(stage) = self.volumes.stage::<G>(cx, true) {
            out.push(G::TRANSPARENTS, stage);
        }
    }

    fn images(&self, cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        <EffectLayer as FrameFeature<G>>::images(&self.layer, cx, visit);
    }
}

pub(super) fn corner(position: [f32; 3], uv: [f32; 2], color: [f32; 4]) -> CornerRecord {
    CornerRecord { position, uv, color, fade: 1.0, ..CornerRecord::default() }
}

pub(super) fn particle_corner(particle: ParticleCorner) -> CornerRecord {
    CornerRecord {
        black_point: particle.extra[2],
        palette: particle.extra[1],
        ..corner(particle.place, particle.sprite, particle.color)
    }
}

/// Appends one complete draw. The caller supplies four corners per quad or
/// three per triangle according to the material registered for the part.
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
        kind: RecordKind::Corners,
        base,
        count,
        sort: Some(part.sort(view.view)),
    }, ParticleDrawProperties { center: Some(part.center), ..ParticleDrawProperties::default() });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_kind_is_not_the_dense_material_slot() {
        let look = DefinitionId::of(&Arc::new(7u8));
        let feeds = TrailFeeds {
            feeds: Vec::new(),
            slots: HashMap::from([(look.clone(), [None, Some(0), Some(1)])]),
        };
        assert_eq!(feeds.slot(&look, TrailSource::Volume.element()), None);
        assert_eq!(feeds.slot(&look, TrailSource::PointToPoint.element()), Some(0));
        assert_eq!(feeds.slot(&look, TrailSource::Trail.element()), Some(1));
    }
}
