//! Halo 2's light volumes, liquids and contrails, whose corners the simulation
//! works out as the game's own CPU does, through the kit's shaders
//! (addresses of halo2_tag_test):
//!
//! | Draw | Vertex shader | Pixel shader |
//! |---|---|---|
//! | `rasterizer_light_volume_draw_sprites` `0x94D2F0`, for volumes and liquids | 10, `lens_flare` (`0x936910`) | `widget.light_volume` (`0x937380`) |
//! | contrails, `0x9262B0` | 4, `effect` | `dynavobgeom.blend` |
//!
//! - **Volumes.** `rasterizer_widget_draw_sprite3d` (`0x936EC0`) projects each
//!   sprite itself (`0x937170`) and hands on corners of `w` 1. The image wraps
//!   and is read linearly (`0x937430`), the blend is `ONE, INVSRCALPHA`. A
//!   `fuzzy` volume sets no state at all (`0x94D2F0` skips it), so what it draws
//!   with is whatever was drawn before; here it adds.
//! - **Contrails.** Their color takes the fog in the vertex shader, and five
//!   constants say how it meets the image ([`BLEND_CONSTANTS`]).
//! - **State.** Tested at or nearer, no depth written, nothing culled, color
//!   only.

use std::sync::Arc;

use blam_shade::dxbc::{Library, Role};
use blam_shade::translate::blob_vertex_halo2::{BlobFeed, BlobVertexShader};
use blam_sim::render::render_view::mat_row;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::tag_files::Tags;
use blam_tags::render_method::AlphaBlendMode;

use super::particle_emitter_gpu_halo4::{NativeConstants, NativeMaterial};
use crate::decorators::decorators_halo2::view_constant_rows;
use crate::effects::effect_feed::{DefinitionId, EffectMaterial, ParticleFog};
use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::screen_postprocess_halo2::{BlobRecipe, BlobValues, BlobVertex, H2BlobMaterial, kit_vertex};
use crate::render_methods::gen3_entries::StateRule;
use crate::render_methods::material_build::{MaterialBuild, guarded_result};
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{MaterialPasses, MaterialTexture, VertexKind};

/// A corner is one [`CornerRecord`](crate::effects::effect_feed::CornerRecord),
/// three rows of the buffer.
const CORNER: &str = "    int at = int(gl_VertexIndex) * 3;\n";
const UV: (&str, &str) = ("TEXCOORD0", "vec4(uintBitsToFloat(feed_buffer[at].w), uintBitsToFloat(feed_buffer[at + 1].x), 0.0, 1.0)");
const COLOR: (&str, &str) = ("COLOR0", "vec4(uintBitsToFloat(feed_buffer[at + 1].yzw), uintBitsToFloat(feed_buffer[at + 2].x))");

/// `0x937170`: a corner in the picture, held in front of the far plane. A sprite
/// behind the eye is not drawn; here it lies outside the depth range.
const VOLUME_FEED: BlobFeed<'static> = BlobFeed {
    attributes: &[],
    rows: 4,
    buffer: true,
    functions: "\
vec4 projected(vec3 place) {
    vec4 world = vec4(place, 1.0);
    vec4 clip = vec4(dot(feed_rows[0], world), dot(feed_rows[1], world), dot(feed_rows[2], world), dot(feed_rows[3], world));
    if (clip.w <= 0.0) {
        return vec4(0.0, 0.0, -1.0, 1.0);
    }
    return vec4(clip.xy / clip.w, max(clip.z / clip.w, 0.0), 1.0);
}
",
    code: CORNER,
    inputs: &[("POSITION0", "projected(uintBitsToFloat(feed_buffer[at].xyz))"), UV, COLOR],
    registers: &[],
};

const CONTRAIL_FEED: BlobFeed<'static> = BlobFeed {
    attributes: &[],
    rows: 0,
    buffer: true,
    functions: "",
    code: CORNER,
    inputs: &[("POSITION0", "vec4(uintBitsToFloat(feed_buffer[at].xyz), 1.0)"), UV, COLOR],
    registers: &[],
};

/// The constants of `dynavobgeom.blend`.
const BLEND_CONSTANTS: [&str; 5] = ["nonlinear", "basicblend", "muladd", "alphathingy", "doblend"];

/// Their values for a contrail (`0x9262B0`).
fn blend_constants(blend: AlphaBlendMode, nonlinear_tint: bool) -> [f32; 5] {
    let [basic, multiply_add, alpha] = match blend {
        AlphaBlendMode::AlphaBlend => [1.0, 0.0, 0.0],
        AlphaBlendMode::Multiply | AlphaBlendMode::Minimum => [0.0, 0.0, 1.0],
        AlphaBlendMode::DoubleMultiply => [0.0, 0.0, 0.5],
        AlphaBlendMode::PreMultipliedAlpha => [1.0, 1.0, 0.0],
        _ => [0.0; 3],
    };
    [f32::from(u8::from(nonlinear_tint)), basic, multiply_add, alpha, 1.0]
}

/// The frame of points that stand in the world.
pub(super) const WORLD_ROWS: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// Blended as `0x90ED60` sets it: both faces, color alone, no depth written.
fn quad_state(blend: AlphaBlendMode) -> PassState {
    // Halo 4's effects have all of these modes, blended alike.
    (Gen3Rules::HALO4.states)(StateRule::Effect, blend)
}

/// The materials of one definition, whose places are its elements: all of them,
/// or none and a note.
pub(super) fn every_look(
    build: &MaterialBuild<'_>, id: &DefinitionId, looks: impl Iterator<Item = Result<EffectMaterial, String>>,
) -> Vec<(DefinitionId, EffectMaterial)> {
    let made: Result<Vec<_>, String> = looks.map(|look| Ok((id.clone(), look?))).collect();
    match made {
        Ok(looks) => looks,
        Err(why) => {
            build.tags.note(format!("Halo 2 effect: {why}"));
            Vec::new()
        }
    }
}

/// The kit's shaders of these draws.
pub(crate) struct Halo2Quads {
    library: Arc<Library>,
    volume: BlobVertexShader,
    contrail: BlobVertexShader,
}

impl Halo2Quads {
    /// `None`, with a note of what is missing, without the kit's executable or
    /// one of its vertex shaders.
    pub fn load(cx: &LoadCx<'_>) -> Option<Self> {
        // It notes a missing executable itself.
        let library = H2BlobMaterial::library(cx)?;
        match Self::of(library, cx.tags) {
            Ok(quads) => Some(quads),
            Err(why) => {
                cx.note(format!("Halo 2's light volumes, liquids and contrails are left out: {why}"));
                None
            }
        }
    }

    fn of(library: Arc<Library>, tags: &Tags) -> Result<Self, String> {
        let sources = TagShaderFiles::new(tags);
        Ok(Self {
            library,
            volume: kit_vertex(&*sources, "lens_flare", &VOLUME_FEED)?,
            contrail: kit_vertex(&*sources, "effect", &CONTRAIL_FEED)?,
        })
    }

    /// A light volume's or a liquid's sprites.
    pub fn volume(&self, build: &MaterialBuild<'_>, image: &MaterialTexture, blend: AlphaBlendMode) -> Result<EffectMaterial, String> {
        let values: BlobValues = Arc::new(|draw, rows| {
            let clip = draw.view.view_projection();
            rows.vertex(0, &std::array::from_fn::<_, 4, _>(|row| mat_row(&clip, row)));
        });
        self.material(build, Role::WidgetLightVolume, &self.volume, image, blend, &[], values)
    }

    pub fn contrail(&self, build: &MaterialBuild<'_>, image: &MaterialTexture, blend: AlphaBlendMode, nonlinear_tint: bool) -> Result<EffectMaterial, String> {
        let constants = blend_constants(blend, nonlinear_tint);
        let values: BlobValues = Arc::new(move |draw, rows| {
            for (place, value) in constants.into_iter().enumerate() {
                rows.constant(place, &[value; 4]);
            }
            rows.view(draw.view);
            rows.register(4, &view_constant_rows(draw.view));
            if let Some(ParticleFog::Halo2(fog)) = draw.effect.map(|effect| &effect.terms.fog) {
                rows.register(12, &fog.atmosphere);
            }
            rows.register(174, &WORLD_ROWS);
        });
        self.material(build, Role::DynavobgeomBlend, &self.contrail, image, blend, &BLEND_CONSTANTS, values)
    }

    #[allow(clippy::too_many_arguments, reason = "a draw's own inputs")]
    fn material(
        &self, build: &MaterialBuild<'_>, role: Role, vertex: &BlobVertexShader, image: &MaterialTexture, blend: AlphaBlendMode, constants: &[&str], values: BlobValues,
    ) -> Result<EffectMaterial, String> {
        guarded_result(build.tags, None, || {
            let inner = H2BlobMaterial::new(&self.library, role, BlobRecipe {
                entry: TRANSPARENT_ENTRY,
                vertex: BlobVertex::Kit { shader: vertex, layout: placeholder_layout().id() },
                state: quad_state(blend),
                blend_constant: None,
                texture: &|_| image.clone(),
                constants,
                values,
            })?;
            let own = inner.pass(TRANSPARENT_ENTRY, VertexKind::World).ok_or_else(|| format!("{}: it has no pass", role.name()))?;
            // The feed's buffer is the only one, at binding 0.
            Ok(EffectMaterial::Kit(Arc::new(NativeMaterial::over(build, inner, own, 0, NativeConstants::empty()))))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::dxbc::scan::cached;
    use blam_shade::hlsl::emit::Stage;
    use blam_shade::hlsl::naga_check::naga_check;
    use blam_shade::interface::TextureKind;
    use blam_tags::game::GameId;

    use crate::cache::texture_table::TextureTable;
    use crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench;
    use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;

    #[test]
    fn a_contrails_blend_picks_its_constants() {
        assert_eq!(blend_constants(AlphaBlendMode::AlphaBlend, false), [0.0, 1.0, 0.0, 0.0, 1.0]);
        assert_eq!(blend_constants(AlphaBlendMode::Additive, true), [1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(blend_constants(AlphaBlendMode::DoubleMultiply, false), [0.0, 0.0, 0.0, 0.5, 1.0]);
        assert_eq!(blend_constants(AlphaBlendMode::Minimum, false), [0.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(blend_constants(AlphaBlendMode::RevSubtract, false), [0.0, 0.0, 0.0, 0.0, 1.0]);
    }

    /// The blend tables of `0x90ED60`, by `framebuffer blend function`.
    #[test]
    fn a_contrails_blend_sets_the_games_state() {
        use wgpu::{BlendFactor as F, BlendOperation as O};
        for (blend, src_factor, dst_factor, operation) in [
            (AlphaBlendMode::AlphaBlend, F::SrcAlpha, F::OneMinusSrcAlpha, O::Add),
            (AlphaBlendMode::Multiply, F::Dst, F::Zero, O::Add),
            (AlphaBlendMode::DoubleMultiply, F::Dst, F::Src, O::Add),
            (AlphaBlendMode::Additive, F::One, F::One, O::Add),
            (AlphaBlendMode::RevSubtract, F::One, F::One, O::ReverseSubtract),
            (AlphaBlendMode::Minimum, F::One, F::One, O::Min),
            (AlphaBlendMode::Maximum, F::One, F::One, O::Max),
            (AlphaBlendMode::PreMultipliedAlpha, F::One, F::OneMinusSrcAlpha, O::Add),
        ] {
            let state = quad_state(blend);
            assert!(!state.depth_write && state.cull.face().is_none(), "{blend:?}");
            assert_eq!(state.write_mask, [wgpu::ColorWrites::COLOR.bits() as u8; 4], "{blend:?}");
            let color = state.blend[0].state().map(|state| state.color);
            assert_eq!(color, Some(wgpu::BlendComponent { src_factor, dst_factor, operation }), "{blend:?}");
        }
    }

    /// With `BLAM_TEST_H2EK` and its executables: both shader pairs build over
    /// the corners, blend without writing depth, and read only the registers
    /// that a draw fills.
    #[test]
    fn kit_volumes_and_contrails_draw_through_the_kits_shaders() {
        let Some(bench) = Bench::of(GameId::Halo2) else { return };
        let root = blam_tags::test_kits::game_kit_tags(GameId::Halo2).and_then(|tags| Some(tags.parent()?.to_path_buf()));
        let Some(root) = root.filter(|root| root.join("halo2_tag_test.exe").is_file()) else {
            eprintln!("kit_volumes_and_contrails_draw_through_the_kits_shaders: skipped (no halo2_tag_test.exe)");
            return;
        };
        let quads = Halo2Quads::of(cached(&root), &bench.tags).unwrap_or_else(|why| panic!("{why}"));
        let mut read = quads.contrail.registers().to_vec();
        read.sort_unstable();
        let filled: Vec<u32> = (0..8).chain([10]).chain(12..16).chain(174..177).collect();
        assert!(read.iter().all(|register| filled.contains(register)), "{read:?}");
        let image = TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::wrap());
        let made = bench.with(|build| {
            [quads.volume(build, &image, AlphaBlendMode::PreMultipliedAlpha), quads.contrail(build, &image, AlphaBlendMode::Additive, true)]
        });
        for material in made {
            let EffectMaterial::Kit(material) = material.unwrap_or_else(|why| panic!("{why}")) else { panic!("a kit material") };
            let pass = material.pass(TRANSPARENT_ENTRY, VertexKind::World).expect("the sorted pass");
            assert!(!pass.state.depth_write && pass.state.blend[0] != Default::default());
            assert!(pass.interface.as_deref().expect("an interface").attributes.is_empty());
            let text = pass.vertex.source().text();
            naga_check(text, Stage::Vertex).unwrap_or_else(|why| panic!("{why}\n{text}"));
        }
    }
}
