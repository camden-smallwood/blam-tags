//! Retained particle materials and their live draw bindings.

use std::sync::Arc;

use crate::effects::effect_feed::{DrawSlot, ParticleFog};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_distortions::{DISTORTION_ENTRY, distortion_state};
use crate::render::render_stages::TargetRef;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialPasses, MaterialTexture, PassRef, VertexKind};
use blam_shade::interface::TextureKind;
use blam_sim::effects::particles::ParticleAlbedo;
use blam_tags::render_method::AlphaBlendMode;
use blam_sim::effects::particles::{ParticleLook, SpriteShader};
use blam_tags::game::GameId;
use blam_shade::engine_constants::ConstantFamily;
use blam_shade::interface::BlockLifetime;

use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_stages::CopyWhen;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render_methods::gen3_entries::{StateRule, halo3::odst_particle_entry};
use crate::render_methods::material_build::{MaterialBuild, baked_sampler};
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{EntryFacts, ObjectRows, Pass, PassRows, Sharing, ViewVariant, next_revision};
use super::particle_emitter::{ParticleRows, SOLID_PARTICLE_ENTRY, effect_stages, h2_plasma_rows, particle_look_rows, particle_rows};

#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleReads {
    pub depth: bool,
    pub behind: bool,
    pub fog: bool,
}

pub struct ParticleMaterial {
    shader: Arc<SpriteShader>,
    rows: ParticleRows,
    game: GameId,
    reads: ParticleReads,
    pass: PassRef,
    textures: [MaterialTexture; 6],
    revision: u64,
    slot: DrawSlot,
}

impl ParticleMaterial {
    pub fn of(shader: &Arc<SpriteShader>, look: Option<&Arc<ParticleLook>>, game: GameId, mut reads: ParticleReads) -> Result<Self, String> {
        let copies = shader.albedo == ParticleAlbedo::FrameDistortion;
        if copies && !reads.behind {
            return Err("Halo 2 particle distortion needs the picture behind it".to_owned());
        }
        reads.fog &= shader.takes_atmosphere_fog();
        let slot = if distorts(shader) {
            DrawSlot::Distortion
        } else if shader.alpha_test || (matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
            && shader.blend == AlphaBlendMode::Opaque)
        {
            // Opaque debris must cover what is later drawn behind it.
            DrawSlot::Solid
        } else {
            DrawSlot::Transparent
        };
        reads.depth &= slot != DrawSlot::Solid && (shader.depth_fade.is_some() || slot == DrawSlot::Distortion);
        let cheap = match game {
            GameId::Halo3Odst => odst_particle_entry(look.is_some_and(|look| look.cheap)) == "static_default",
            GameId::HaloReach => look.is_some_and(|look| look.cheap),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::Halo3 | GameId::Halo4 | GameId::Halo5 | GameId::CampaignEvolved => false,
        };
        let sprites = look.is_some_and(|look| super::particle_system::expands_on_gpu(look));
        let (vertex, fragment) = effect_stages(sprites, shader.frame_blend && !cheap, reads.depth, matches!(game, GameId::Halo3 | GameId::Halo3Odst) && slot != DrawSlot::Distortion);
        let mut state = match game {
            GameId::Halo4 | GameId::Halo2Amp => (Gen3Rules::HALO4.states)(StateRule::Effect, shader.blend),
            GameId::HaloReach => (Gen3Rules::REACH.states)(StateRule::Effect, shader.blend),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo5 | GameId::CampaignEvolved => {
                (Gen3Rules::HALO3.states)(StateRule::Effect, shader.blend)
            }
        };
        state.cull = CullKey::NONE;
        state.depth_write = slot == DrawSlot::Solid;
        if !matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
            let writes_alpha = matches!(shader.blend, AlphaBlendMode::Opaque | AlphaBlendMode::AlphaBlend | AlphaBlendMode::PreMultipliedAlpha);
            let mask = if writes_alpha { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::COLOR };
            state.write_mask.fill(mask.bits() as u8);
        }
        if slot == DrawSlot::Distortion {
            state = distortion_state();
        } else if shader.ldr_only {
            // Weather in Halo 3 and ODST must not feed the dark target.
            state.write_mask[1..].fill(0);
        }
        let pass = Arc::new(Pass {
            vertex,
            fragment: Some(fragment),
            layout: placeholder_layout().id(),
            interface: None,
            state,
            rows: PassRows { family: ConstantFamily::Plain, object: ObjectRows::None },
        });
        let mut textures = std::array::from_fn(|_| TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::bilinear_clamp()));
        if copies {
            textures[2] = MaterialTexture::frame(TargetRef::Frame(TargetId::Behind), SamplerState::bilinear_clamp());
        }
        if reads.depth {
            textures[4] = MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp());
        }
        if reads.fog && shader.reach_fog {
            textures[5] = MaterialTexture::frame(TargetRef::Frame(TargetId::FogTable), SamplerState::bilinear_clamp());
        }
        let rows = particle_look_rows(shader, look.map(Arc::as_ref), game, reads);
        Ok(Self { shader: shader.clone(), rows, game, reads, pass, textures, revision: next_revision(), slot })
    }

    /// Resolves the retained tag/version references through the load's texture
    /// table and applies the same sampler rules as geometry materials.
    pub fn with_textures(mut self, build: &MaterialBuild<'_>) -> Self {
        for (index, map) in self.shader.maps.iter().enumerate() {
            if index == 2 && self.shader.albedo == ParticleAlbedo::FrameDistortion {
                continue;
            }
            let Some(map) = map else { continue };
            let sampler = baked_sampler(map.sampler, Some(self.game), build.anisotropy_level);
            if let Some(texture) = build.textures.get(build.tags, &map.bitmap, map.image, TextureKind::D2, sampler) {
                build.sink.texture(&texture, TextureKind::D2);
                self.textures[index] = texture;
            }
        }
        crate::render_methods::material_build::request_ahead(build.sink, &self);
        self
    }

    pub(crate) fn slot(&self) -> DrawSlot {
        self.slot
    }

    pub(crate) fn visit_images(&self, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        self.images(&mut |texture, kind| visit(texture.clone(), kind));
    }

    fn entry(&self) -> EntryName {
        match self.slot {
            DrawSlot::Transparent => TRANSPARENT_ENTRY,
            DrawSlot::Solid => SOLID_PARTICLE_ENTRY,
            DrawSlot::Distortion => DISTORTION_ENTRY,
        }
    }
}

impl MaterialPasses for ParticleMaterial {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == self.entry()).then(|| self.pass.clone())
    }

    fn facts(&self, _entry: EntryName) -> EntryFacts {
        EntryFacts {
            sharing: Sharing::Draw,
            animates: true,
            variant: ViewVariant::default(),
            copies_frame: (self.shader.albedo == ParticleAlbedo::FrameDistortion).then_some(CopyWhen::EachDraw),
            instanced: false,
        }
    }

    fn bind(&self, _entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(effect) = draw.effect else { return };
        let mut rows = particle_rows(
            self.rows, &self.shader, self.reads, &effect.terms, &effect.view, effect.distortion_depth_test,
            draw.effect_draw.map(|draw| &draw.particle),
        );
        h2_plasma_rows(&mut rows, &self.shader, f64::from(draw.frame.time));
        let bytes: &[u8] = bytemuck::cast_slice(&rows);
        out.block(BlockLifetime::Material, bytes.len() as u32, &mut |out| out.copy_from_slice(bytes));
        for (index, texture) in (0u32..).zip(&self.textures) {
            let missing_fog_table = index == 5 && !matches!(&effect.terms.fog, ParticleFog::Reach(_)) && texture.frame_target().is_some();
            if missing_fog_table {
                out.texture(index, &self.textures[3], TextureKind::D2);
            } else {
                out.texture(index, texture, TextureKind::D2);
            }
        }
        out.storage(0, &effect.storage);
    }

    fn live_indices(&self, _entry: EntryName, draw: &DrawContext<'_>) -> Option<std::ops::Range<u32>> {
        Some(draw.effect_draw.map_or(0..0, |effect| effect.indices.clone()))
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for texture in &self.textures {
            // Only a live Reach fog population uses this frame's table.
            // EffectStage declares that read when it supplies the fog rows.
            if texture.frame_target() != Some(TargetRef::Frame(TargetId::FogTable)) {
                visit(texture, TextureKind::D2);
            }
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(self.entry(), VertexKind::World, &self.pass);
    }
}

/// Whether `look` bends the scene (a gen3 distortion, drawn by the
/// distortion stage) rather than covering it.
pub(crate) fn distorts(look: &SpriteShader) -> bool {
    look.distortion.is_some() && look.albedo != ParticleAlbedo::FrameDistortion
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_particles_write_depth_in_the_solid_entry() {
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let shader = Arc::new(SpriteShader::plain(AlphaBlendMode::Opaque));
            let particle = ParticleMaterial::of(&shader, None, game, ParticleReads { depth: true, ..ParticleReads::default() })
                .expect("opaque look");
            let pass = particle.pass(SOLID_PARTICLE_ENTRY, VertexKind::World).expect("solid pass");
            assert!(pass.state.depth_write);
            assert!(particle.pass(TRANSPARENT_ENTRY, VertexKind::World).is_none());
            assert!(!particle.reads.depth);
        }
    }

    #[test]
    fn halo2_distortion_reads_a_copy_per_draw() {
        let mut shader = SpriteShader::plain(AlphaBlendMode::AlphaBlend);
        shader.albedo = ParticleAlbedo::FrameDistortion;
        let shader = Arc::new(shader);
        let reads = ParticleReads { behind: true, ..ParticleReads::default() };
        let particle = ParticleMaterial::of(&shader, None, GameId::Halo2, reads).expect("copy-aware particle");
        assert_eq!(particle.facts(particle.entry()).copies_frame, Some(CopyWhen::EachDraw));
        assert_eq!(particle.textures[2].frame_target(), Some(TargetRef::Frame(TargetId::Behind)));
    }
}
