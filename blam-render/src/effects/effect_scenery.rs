//! Materials for the effects that a world can run.

use blam_tags::game::GameId;

use crate::effects::cheap_particles::CheapParticles;
use crate::effects::effect_feed::{DefinitionId, EffectFeed, EffectLayer};
use crate::effects::particle_render_method::MethodParticles;
use crate::effects::particle_system::{ParticleSetFeed, particle_looks};
use crate::effects::tracers_halo4::H4Trails;
use crate::gpu_particle::contrail_gpu::{ClassicTrailFeed, classic_trail_looks};
use crate::gpu_particle::light_volume_gpu::{ClassicVolumeFeed, classic_volume_looks, liquid_looks};
use crate::gpu_particle::particle_block_halo4::H4Particles;
use crate::gpu_particle::quads_halo2::Halo2Quads;
use crate::gpu_particle::trail_material::TrailLayer;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::render::render_distortions::{Distortion, DistortionRules};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::TargetSize;

pub struct EffectFeatures {
    /// Halo 2's particles, contrails, beams, light volumes and liquids.
    pub classic: Option<EffectLayer>,
    /// The particles of Halo 3, ODST and Reach.
    pub particles: Option<MethodParticles>,
    pub trails: Option<TrailLayer>,
    pub cheap: Option<CheapParticles>,
    pub distortion: Option<Distortion>,
    pub native_particles: Option<H4Particles>,
    pub native_trails: Option<H4Trails>,
}

pub fn effect_features(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<EffectFeatures, LoadError> {
    let game = cx.known_game()?;
    let build = cx.materials()?;
    let runnable = cx.effects.runnable();
    let classic = if game == GameId::Halo2 {
        // Compile the look of each reachable definition once. Map is ordered
        // even when the workers finish in a different order.
        let prepared = cx.map(&runnable.particles, |definition| Ok(particle_looks(build, &DefinitionId::of(definition), &definition.look)))?;
        let mut materials: Vec<_> = prepared.into_iter().flatten().collect();
        let reads_shaders = !(runnable.trails.is_empty() && runnable.volumes.is_empty() && runnable.liquids.is_empty());
        let shaders = if reads_shaders { Halo2Quads::load(cx) } else { None };
        materials.extend(runnable.trails.iter().flat_map(|definition| classic_trail_looks(build, shaders.as_ref(), definition)));
        if let Some(shaders) = &shaders {
            materials.extend(runnable.volumes.iter().flat_map(|definition| classic_volume_looks(build, shaders, definition)));
            materials.extend(runnable.liquids.iter().flat_map(|definition| liquid_looks(build, shaders, definition)));
        }
        let feeds: Vec<Box<dyn EffectFeed>> = vec![Box::new(ParticleSetFeed), Box::new(ClassicTrailFeed), Box::new(ClassicVolumeFeed)];
        (!materials.is_empty()).then(|| EffectLayer::new(sink, feeds, materials))
    } else {
        None
    };
    let particles = MethodParticles::load(cx, sink)?;
    let later = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
    let trails = TrailLayer::load(cx, sink)?;
    let (native_particles, native_trails) = if later {
        (H4Particles::load(cx, sink)?, H4Trails::load(cx, sink)?)
    } else {
        (None, None)
    };
    let has_distortion = particles.as_ref().is_some_and(MethodParticles::has_distortion)
        || native_particles.as_ref().is_some_and(H4Particles::has_distortion)
        || native_trails.as_ref().is_some_and(H4Trails::has_distortion);
    let distortion = match distortion_rules(game).filter(|_| has_distortion) {
        Some(rules) => Distortion::load(cx, sink, rules, particles.clone())?
            .map(|distortion| if later { distortion.with_native(native_particles.clone(), native_trails.clone()) } else { distortion }),
        None => None,
    };
    let cheap = if matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
        CheapParticles::new(cx)?
    } else {
        None
    };
    Ok(EffectFeatures { classic, particles, trails, cheap, distortion, native_particles, native_trails })
}

fn distortion_rules(game: GameId) -> Option<DistortionRules> {
    use wgpu::TextureFormat::{Rg16Float, Rg16Unorm};

    let (format, signed) = match game {
        GameId::Halo3 | GameId::Halo3Odst => (Rg16Float, true),
        // Reach's distortion accumulation is centered at 0.5.
        GameId::HaloReach => (Rg16Unorm, false),
        GameId::Halo4 | GameId::Halo2Amp => return Some(DistortionRules::HALO4),
        GameId::HaloCe | GameId::Halo2 | GameId::Halo5 | GameId::HaloCeSpeartest | GameId::CampaignEvolved => return None,
    };
    Some(DistortionRules { size: TargetSize::Divided(2), format, signed })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_distortion_uses_the_full_10_bit_target_in_both_games() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let rules = distortion_rules(game).expect("native distortion rules");
            assert_eq!(rules.size, TargetSize::View);
            assert_eq!(rules.format, wgpu::TextureFormat::Rgb10a2Unorm);
        }
        assert_eq!(
            distortion_rules(GameId::HaloReach).expect("Reach distortion rules").size,
            TargetSize::Divided(2)
        );
    }
}
