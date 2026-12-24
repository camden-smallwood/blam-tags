//! Materials for the effects that a world can run.

use std::sync::Arc;

use blam_tags::game::GameId;

use crate::effects::cheap_particles::CheapParticles;
use crate::effects::effect_feed::{DefinitionId, DrawSlot, EffectFeed, EffectLayer, EffectMaterial};
use crate::effects::particle_emitter_material::{ParticleMaterial, ParticleReads};
use crate::effects::particle_system::ParticleSetFeed;
use crate::effects::tracers_halo4::H4Trails;
use crate::gpu_particle::contrail_gpu::{ClassicTrailFeed, LeavesFeed, StripFeed, classic_trail_looks, leaves_looks, strip_looks};
use crate::gpu_particle::light_volume_gpu::{ClassicVolumeFeed, VolumeFeed, classic_volume_looks, liquid_looks, volume_looks};
use crate::gpu_particle::particle_block_halo4::H4Particles;
use crate::gpu_particle::trail_material::TrailLayer;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::render_methods::material_build::guarded_result;
use crate::render::render_distortions::{Distortion, DistortionRules};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::TargetSize;

pub struct EffectFeatures {
    pub particles: Option<EffectLayer>,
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
    let reads = ParticleReads {
        depth: !matches!(game, GameId::HaloCe | GameId::Halo2),
        behind: game == GameId::Halo2,
        fog: matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp),
    };
    // Compile the look of each reachable definition once. Map is ordered
    // even when the workers finish in a different order.
    // Halo 4's translated passes have a different profile ABI and are built
    // by the native H4Particles and H4Trails features.
    let later = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
    let definitions = if later { &[][..] } else { runnable.particles.as_slice() };
    let prepared = cx.map(definitions, |definition| {
        let look = &definition.look;
        let material = match guarded_result(cx.tags, None, || ParticleMaterial::of(&look.shader, Some(look), game, reads).map(|material| material.with_textures(build))) {
            Ok(material) => material,
            Err(error) => {
                cx.note(error);
                return Ok(None);
            }
        };
        Ok(Some((DefinitionId::of(definition), EffectMaterial::Particles(Arc::new(material)))))
    })?;
    let has_distortion = prepared.iter().flatten().any(|(_, material)| {
        matches!(material, EffectMaterial::Particles(material) if material.slot() == DrawSlot::Distortion)
    });
    let mut materials: Vec<_> = prepared.into_iter().flatten().collect();
    let mut feeds: Vec<Box<dyn EffectFeed>> = vec![Box::new(ParticleSetFeed::new(game))];
    if game == GameId::Halo2 {
        materials.extend(runnable.trails.iter().flat_map(|definition| classic_trail_looks(build, definition)));
        materials.extend(runnable.volumes.iter().flat_map(|definition| classic_volume_looks(build, definition)));
        materials.extend(runnable.liquids.iter().flat_map(|definition| liquid_looks(build, definition)));
        feeds.extend([Box::new(ClassicTrailFeed) as Box<dyn EffectFeed>, Box::new(ClassicVolumeFeed)]);
    }
    let particles = (!materials.is_empty()).then(|| EffectLayer::new(sink, feeds, materials));
    let volumes = if later { &[][..] } else { runnable.volumes.as_slice() };
    let looks: Vec<_> = runnable.trails.iter().flat_map(strip_looks)
        .chain(volumes.iter().flat_map(volume_looks))
        .chain(runnable.leaves.iter().flat_map(|definition| leaves_looks(definition)))
        .collect();
    let has_trail_distortion = looks.iter().any(|(_, shader)| shader.distortion.is_some());
    let trail_feeds: Vec<Box<dyn EffectFeed>> = vec![Box::new(StripFeed), Box::new(VolumeFeed), Box::new(LeavesFeed)];
    let trails = (!looks.is_empty()).then(|| TrailLayer::load(cx, sink, trail_feeds, looks)).transpose()?;
    let (native_particles, native_trails) = if later {
        (H4Particles::load(cx, sink)?, H4Trails::load(cx, sink)?)
    } else {
        (None, None)
    };
    let has_native_distortion = native_particles.as_ref().is_some_and(H4Particles::has_distortion)
        || native_trails.as_ref().is_some_and(H4Trails::has_distortion);
    let distortion = distortion_rules(game).filter(|_| has_distortion || has_trail_distortion || has_native_distortion)
        .map(|rules| {
            let distortion = Distortion::of_layers(rules, particles.clone(), trails.clone());
            if later { distortion.with_native(native_particles.clone(), native_trails.clone()) } else { distortion }
        });
    let cheap = if matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
        CheapParticles::new(cx, sink)?
    } else {
        None
    };
    Ok(EffectFeatures { particles, trails, cheap, distortion, native_particles, native_trails })
}

fn distortion_rules(game: GameId) -> Option<DistortionRules> {
    use wgpu::TextureFormat::{Rg16Float, Rg16Unorm};

    let (format, signed, depth_test) = match game {
        GameId::Halo3 | GameId::Halo3Odst => (Rg16Float, true, true),
        // Reach's distortion accumulation is centered at 0.5; its depth
        // test remains disabled (REACH-Q10).
        GameId::HaloReach => (Rg16Unorm, false, false),
        GameId::Halo4 | GameId::Halo2Amp => return Some(DistortionRules::HALO4),
        GameId::HaloCe | GameId::Halo2 | GameId::Halo5 | GameId::CampaignEvolved => return None,
    };
    Some(DistortionRules { size: TargetSize::Divided(2), format, signed, depth_test })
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
            assert!(!rules.depth_test);
        }
        assert_eq!(
            distortion_rules(GameId::HaloReach).expect("Reach distortion rules").size,
            TargetSize::Divided(2)
        );
    }
}
