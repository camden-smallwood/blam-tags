//! Halo 3's (and ODST's) light volumes and beams on a level's objects (FX-AUDIT).
//!
//! `event_generate_part` (MCC halo3.dll 0x180154288) makes a `ltvl` part of
//! every effect an object starts (`effect_new_looping` from
//! `attachments_update`), as it makes the particle systems; a level's
//! compose drew only the particle systems, so the man cannons', lifts' and
//! running vehicles' volumes were missing from every Halo 3 level (census:
//! 140 placements of 33 effects across the H3 MCC levels).
//!
//! - **What.** Each started attachment's volumes, as the object preview reads
//!   them (`gen3.light_volumes` of the placed object's preview, the
//!   attachment filter [`EffectSceneryLoader`]'s particle systems take),
//!   at the placement ([`LevelVolume`]).
//! - **Quads.** Worked on the CPU per view as the object view works them
//!   (`Gen3LightVolumeAt::quads`, `c_light_volume_gpu::render`'s profiles):
//!   the view is taken into the object's space, the profiles built there,
//!   and their corners carried to the world.
//! - **Colour.** `light_volume_fx.hlsl` l.147–163: `m_color * m_intensity`,
//!   times `V_ILLUM_EXPOSURE` unless the blend multiplies; the object
//!   preview's quads hold Halo 3's colour at its fixed exposure, so they are
//!   scaled to the view's. With `fog` `on`, `compute_scattering(Camera_
//!   Position, STATE.m_position)` (the profile's centre): the colour times
//!   the extinction, and the in-scatter at `v_exposure.x` added after the map
//!   (`blended.xyz += m_color_add`, but under a multiply).
//! - **Beams.** `beam` parts the same way (census: 17 placements of 3
//!   effects): `Gen3StripAt`'s beam vertices from the view in the object's
//!   space, carried to the world; `effects__beam.hlsl` (kit `beam_fx`
//!   l.235–256) exposes the colour as a particle's (`V_ILLUM_EXPOSURE` for
//!   the self-illuminating blends, `v_exposure.x` for the rest, none for a
//!   multiply) and fogs each vertex at its world place. A contrail on a
//!   still object draws nothing (the strips module), so contrails are left
//!   out.
//! - **Drawing.** Through the particle program ([`ParticleMaterial`]) with a
//!   plain look of the volume's map, sampler, blend and sort layer: its pixel
//!   is `sample_diffuse * m_color + m_color_add`, the volume's own
//!   (`default_ps`). One part each, tagged `PARTICLES`, sorting from the
//!   volume's place in the world.
//!
//! [`EffectSceneryLoader`]: blam_sim::effects::effect_scenery::EffectSceneryLoader

use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::effects::strips::Gen3StripAt;
use blam_sim::effects::strips::Gen3StripField;
use blam_sim::effects::strips::StripKind;
use blam_sim::math::bounds::{compose, frame};
use blam_sim::effects::effects::projectiles::{Flight, ProjectilePartAt, contrail_along};
use blam_sim::effects::particles::PRE_ROLL;
use crate::effects::particle_system::fog_corner;
use blam_sim::math::bounds::normalize;
use blam_sim::math::bounds::transform_vector;
use blam_sim::effects::particles::ParticleDraw;
use blam_sim::effects::particles::particle_exposure;
use blam_sim::effects::light_volumes::Gen3LightVolumeAt;
use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;
use blam_sim::render::render_blend::Gen3Blend;
use blam_sim::render::render_view::View;
use crate::effects::effects::add_part;
use crate::effects::effects::placeholder_mesh;
use crate::effects::particle_emitter_material::CornerFeed;
use crate::effects::particle_emitter_material::MaterialFeed;
use crate::effects::particle_emitter_material::ParticleMaterial;
use crate::effects::effect_scenery_halo1::ce_world_corners;
use crate::effects::effect_scenery_halo1::local_frame;
use crate::effects::particle_emitter::pack_corners;
use blam_sim::render::render_view::view_frame_of;
use blam_sim::sky_atm::atmosphere::{AtmosphereConstants, compute_scattering};
use blam_sim::math::bounds::Aabb;
use blam_sim::math::bounds::transform_point;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_scene::Scene;
use crate::render::render_stages::TargetRef;
use blam_sim::effects::particles::ParticleCorner;
use blam_sim::effects::particles::SpriteShader;

/// Where a volume's corners reach: anywhere (no bounds to cull by).
const REACH: f32 = 1.0e5;

/// The most profiles a volume's row holds (`MOST_PROFILES`), as corners.
const CORNERS: u32 = 128 * 6;

/// One volume of a placed object.
pub struct LevelVolume {
    pub at: Gen3LightVolumeAt,
    /// The object's space to the world.
    pub to_world: [f32; 12],
    /// The object's function values (its own, owner 0), as its particle
    /// systems read them.
    pub values: Option<Arc<FunctionValues>>,
    /// The level's clock, which the volume's functions and event read.
    pub time: f32,
    /// On a projectile the object's effect fires: the volume is the
    /// projectile's own effect's, drawn on each live flight ([`LevelFlights`]).
    pub flights: Option<Arc<LevelFlights>>,
}

impl LevelVolume {
    /// Its place in the world, which it sorts from: on a projectile, where
    /// the part fires it.
    pub fn origin(&self) -> [f32; 3] {
        match &self.flights {
            Some(flights) => flights.origin(),
            None => transform_point(&self.to_world, self.at.origin(None)),
        }
    }

    /// Its quads seen from `view` (world space): the object view's,
    /// re-exposed from the preview's fixed exposure to `exposure`
    /// (`v_exposure.x`, `V_ILLUM_EXPOSURE`) and fogged through `atmosphere`
    /// where its `fog` is on (module doc).
    pub fn corners(&self, view: &View, atmosphere: Option<&AtmosphereConstants>, exposure: [f32; 2], time: f32) -> Vec<ParticleCorner> {
        let Some(flights) = &self.flights else {
            return self.corners_on(&self.to_world, 0.0, view, atmosphere, exposure, time);
        };
        // Its effect is made with the projectile, so its events run from
        // the flight's start.
        let alive = flights.alive_at(time);
        alive.iter().flat_map(|(fired, to_world)| self.corners_on(to_world, *fired, view, atmosphere, exposure, time)).collect()
    }

    /// [`Self::corners`] placed by `to_world`, its effect begun at `onset`.
    fn corners_on(&self, to_world: &[f32; 12], onset: f32, view: &View, atmosphere: Option<&AtmosphereConstants>, exposure: [f32; 2], time: f32) -> Vec<ParticleCorner> {
        let world = view_frame_of(view);
        let local = local_frame(to_world, &world);
        let values = self.values.as_deref();
        let quads = self.at.quads(values, None, &local, time, onset, 0.0);
        let rescale = volume_exposure_scale(self.at.blend(), exposure);
        let fog = atmosphere.filter(|_| self.at.definition.fog);
        let mut corners = Vec::with_capacity(quads.len() * 6);
        for quad in &quads {
            let [r, g, b, a] = quad.color;
            let mut color = [r * rescale, g * rescale, b * rescale, a];
            let mut add = [0.0; 3];
            if let Some(atmosphere) = fog {
                let centre: [f32; 3] = std::array::from_fn(|k| quad.corners.iter().map(|corner| corner[k]).sum::<f32>() * 0.25);
                let (extinction, inscatter) = compute_scattering(atmosphere, world.eye, transform_point(to_world, centre));
                for k in 0..3 {
                    color[k] *= extinction[k];
                    add[k] = if self.at.blend() == Gen3Blend::Multiply { 0.0 } else { inscatter[k] * exposure[0] };
                }
            }
            for mut corner in ce_world_corners(quad.corners, color, to_world, [0.0, 0.0, 1.0]) {
                corner.add = add;
                corners.push(corner);
            }
        }
        corners
    }
}

/// One beam of a placed object.
pub struct LevelBeam {
    pub strip: Arc<Gen3StripAt>,
    pub to_world: [f32; 12],
    pub values: Option<Arc<FunctionValues>>,
    pub time: f32,
    /// Its object's lighting constants (`ravi_constants`), which a lit
    /// beam's look reads; none until the compose gives the object's probe.
    pub lighting: [[f32; 4]; 10],
}

impl LevelBeam {
    /// Its place in the world, which it sorts from.
    pub fn origin(&self) -> [f32; 3] {
        transform_point(&self.to_world, self.strip.origin(None))
    }

    /// Its triangles seen from `view`, at `exposure` and fogged through
    /// `atmosphere` where its look's `fog` is on (module doc).
    #[allow(clippy::needless_range_loop, reason = "the index reads parallel arrays")]
    pub fn corners(&self, view: &View, atmosphere: Option<&AtmosphereConstants>, exposure: [f32; 2], time: f32) -> Vec<ParticleCorner> {
        let world = view_frame_of(view);
        let local = local_frame(&self.to_world, &world);
        let draw = ParticleDraw { values: self.values.as_deref(), bones: None, view: &local, lighting: &self.lighting, time, onset: 0.0, stops: 0.0, diffuse: [0.0; 3] };
        // A beam is worked out whole: the field keeps nothing for it.
        let mut corners = Gen3StripField::default().vertices(0, &self.strip, draw);
        let look = self.strip.shader();
        let rescale = strip_exposure_scale(look.blend, exposure);
        let fog = atmosphere.filter(|_| look.fog);
        for corner in &mut corners {
            corner.place = transform_point(&self.to_world, corner.place);
            corner.normal = normalize(transform_vector(&self.to_world, corner.normal));
            corner.lean = corner.lean.map(|side| transform_vector(&self.to_world, side));
            for k in 0..3 {
                corner.color[k] *= rescale;
            }
            if let Some(atmosphere) = fog {
                fog_corner(atmosphere, world.eye, exposure[0], corner);
            }
        }
        corners
    }
}

/// The projectiles an effect part of a placed object fires
/// (`event_generate_part`'s object case, MCC halo3.dll 0x180154288; blam-sim
/// [`ProjectilePartAt`]), whose own effect's volumes and contrails draw on
/// each one while it flies.
pub struct LevelFlights {
    pub part: Arc<ProjectilePartAt>,
    /// The object's space to the world.
    pub to_world: [f32; 12],
}

impl LevelFlights {
    /// Where the part fires them, in the world.
    pub fn origin(&self) -> [f32; 3] {
        transform_point(&self.to_world, self.part.frame.position)
    }

    /// Every projectile fired by `time`, oldest first, counted from the
    /// pre-roll a looping effect's run steps from (`EffectTimes::since_offset`).
    pub fn flights(&self, time: f32) -> Vec<Flight> {
        self.part.flights(-PRE_ROLL, time)
    }

    /// The projectile slot `slot` of `slots` shows at `time` (the last of
    /// every `slots`-th flight fired by then, from `slot`), while it is
    /// alive: when it was fired, and its space to the world.
    pub fn slot_at(&self, time: f32, slot: usize, slots: usize) -> Option<(f32, [f32; 12])> {
        let (_, flight) = self.flights(time).into_iter().enumerate().rfind(|(index, _)| index % slots.max(1) == slot)?;
        let at = flight.frame_at(time)?;
        Some((flight.fired, compose(&self.to_world, &frame(at.axes, at.position, 1.0))))
    }

    /// Each projectile alive at `time`: when it was fired, and its space to
    /// the world.
    pub fn alive_at(&self, time: f32) -> Vec<(f32, [f32; 12])> {
        self.flights(time)
            .iter()
            .filter_map(|flight| {
                let at = flight.frame_at(time)?;
                Some((flight.fired, compose(&self.to_world, &frame(at.axes, at.position, 1.0))))
            })
            .collect()
    }
}

/// A contrail of a projectile's own effect, laid along each of its flights
/// ([`contrail_along`]): a contrail on a still object draws nothing, one on a
/// projectile trails it, and its profiles outlive it.
pub struct LevelContrail {
    pub strip: Arc<Gen3StripAt>,
    pub flights: Arc<LevelFlights>,
    /// Its object's lighting constants, as a beam's.
    pub lighting: [[f32; 4]; 10],
    /// The still's moment on the level's clock, until the clock runs.
    pub time: f32,
}

impl LevelContrail {
    /// Where it sorts from: where its projectiles are fired.
    pub fn origin(&self) -> [f32; 3] {
        self.flights.origin()
    }

    /// Its triangles seen from `view`, as a beam's are made and lit.
    pub fn corners(&self, view: &View, atmosphere: Option<&AtmosphereConstants>, exposure: [f32; 2], time: f32) -> Vec<ParticleCorner> {
        let StripKind::Contrail(contrail) = &*self.strip.kind else {
            return Vec::new();
        };
        let to_world = &self.flights.to_world;
        let world = view_frame_of(view);
        let local = local_frame(to_world, &world);
        let look = self.strip.shader();
        let rescale = strip_exposure_scale(look.blend, exposure);
        let fog = atmosphere.filter(|_| look.fog);
        let mut corners = Vec::new();
        for flight in self.flights.flights(time) {
            let running = contrail_along(&self.strip, contrail, &flight, time);
            let draw = ParticleDraw { values: None, bones: None, view: &local, lighting: &self.lighting, time, onset: flight.fired, stops: 0.0, diffuse: [0.0; 3] };
            corners.extend(self.strip.contrail_vertices(contrail, &running, draw));
        }
        for corner in &mut corners {
            corner.place = transform_point(to_world, corner.place);
            corner.normal = normalize(transform_vector(to_world, corner.normal));
            corner.lean = corner.lean.map(|side| transform_vector(to_world, side));
            for channel in &mut corner.color[..3] {
                *channel *= rescale;
            }
            if let Some(atmosphere) = fog {
                fog_corner(atmosphere, world.eye, exposure[0], corner);
            }
        }
        corners
    }
}

/// What a Halo 3 beam's colour, built at the particles' fixed exposure
/// (`particle_exposure`), is scaled by to stand at the view's: `beam_fx`'s
/// `V_ILLUM_EXPOSURE` for additive and `add_src_times_srcalpha`
/// (`BLEND_MODE_SELF_ILLUM`), `v_exposure.x` for the rest, none for a multiply.
pub fn strip_exposure_scale(blend: Gen3Blend, [exposure, illum]: [f32; 2]) -> f32 {
    if blend == Gen3Blend::Multiply {
        return 1.0;
    }
    let fixed = particle_exposure(blend, true, false, 0.0);
    let wanted = if matches!(blend, Gen3Blend::Additive | Gen3Blend::AddSrcTimesSrcAlpha) { illum } else { exposure };
    wanted / fixed
}

/// A part a level draws through [`Halo3LevelVolumes`].
pub enum LevelPart {
    Volume(LevelVolume),
    Beam(LevelBeam),
    Contrail(LevelContrail),
}

impl LevelPart {
    fn origin(&self) -> [f32; 3] {
        match self {
            Self::Volume(volume) => volume.origin(),
            Self::Beam(beam) => beam.origin(),
            Self::Contrail(contrail) => contrail.origin(),
        }
    }

    fn corners(&self, view: &View, atmosphere: Option<&AtmosphereConstants>, exposure: [f32; 2], time: Option<f32>) -> Vec<ParticleCorner> {
        match self {
            Self::Volume(volume) => volume.corners(view, atmosphere, exposure, time.unwrap_or(volume.time)),
            Self::Beam(beam) => beam.corners(view, atmosphere, exposure, time.unwrap_or(beam.time)),
            Self::Contrail(contrail) => contrail.corners(view, atmosphere, exposure, time.unwrap_or(contrail.time)),
        }
    }
}

/// What a Halo 3 volume's colour, built at the object preview's fixed
/// exposure ([`H3_RENDER_EXPOSURE`]), is scaled by to stand at the view's:
/// `V_ILLUM_EXPOSURE` (`[1]`) unless the blend multiplies, which takes none.
pub fn volume_exposure_scale(blend: Gen3Blend, [_, illum]: [f32; 2]) -> f32 {
    if blend == Gen3Blend::Multiply { 1.0 / H3_RENDER_EXPOSURE } else { illum / H3_RENDER_EXPOSURE }
}

#[derive(Default)]
struct FeedState {
    view: Option<View>,
    /// The view's atmosphere and its exposure, `v_exposure.x` and
    /// `V_ILLUM_EXPOSURE` (the object preview's until a view gives them).
    atmosphere: Option<AtmosphereConstants>,
    exposure: Option<[f32; 2]>,
    /// The level's live clock (`advance_level`), in place of each part's
    /// own still moment once it runs.
    time: Option<f32>,
    parts: Vec<StorageData>,
    drawn: Vec<usize>,
}

/// The volumes' corners for the views they are drawn from.
pub struct LevelVolumeFeed {
    parts: Vec<LevelPart>,
    state: Mutex<FeedState>,
}

impl LevelVolumeFeed {
    fn lock(&self) -> std::sync::MutexGuard<'_, FeedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Draw through the view's atmosphere and at its exposure, dropping the
    /// corners kept when either changes (the particle sets' `set_view_terms`).
    pub fn set_view_terms(&self, atmosphere: Option<AtmosphereConstants>, exposure: Option<[f32; 2]>) {
        let mut state = self.lock();
        if state.atmosphere != atmosphere || state.exposure != exposure {
            state.atmosphere = atmosphere;
            state.exposure = exposure;
            state.view = None;
        }
    }

    fn refresh(&self, state: &mut FeedState, view: &View) {
        let same = state.view.as_ref().is_some_and(|last| View { size: [0, 0], ..*last } == View { size: [0, 0], ..*view });
        if same {
            return;
        }
        let exposure = state.exposure.unwrap_or([H3_RENDER_EXPOSURE; 2]);
        let built: Vec<Vec<ParticleCorner>> = self.parts.iter().map(|part| part.corners(view, state.atmosphere.as_ref(), exposure, state.time)).collect();
        state.drawn = built.iter().map(Vec::len).collect();
        state.parts = built.iter().map(|corners| StorageData::new(Arc::from(pack_corners(corners)))).collect();
        state.view = Some(*view);
    }

    /// Draw at the level's clock `time` (`advance_level`: the still's moment
    /// plus the live time), dropping the corners kept for another.
    pub fn advance_to(&self, time: f32) {
        let mut state = self.lock();
        if state.time != Some(time) {
            state.time = Some(time);
            state.view = None;
        }
    }

}

impl CornerFeed for LevelVolumeFeed {
    fn corners(&self, part: usize, view: &View) -> StorageData {
        let mut state = self.lock();
        self.refresh(&mut state, view);
        state.parts.get(part).cloned().unwrap_or_else(|| StorageData::new(Arc::from(Vec::new())))
    }
}

/// A level's light volumes in its scene (module doc).
pub struct Halo3LevelVolumes {
    pub feed: Arc<LevelVolumeFeed>,
    /// Each volume's scene instance, in volume order.
    pub instances: Vec<u32>,
    pub notes: Vec<String>,
}

impl Halo3LevelVolumes {
    /// Each of `parts` that draws as its own part of `scene`: a volume with
    /// a map, a beam; its soft fade reading `depth` (a volume's look has no
    /// depth fade); none when none draws.
    pub fn attach(parts: Vec<LevelPart>, scene: &mut Scene, depth: Option<TargetRef>) -> Option<Self> {
        let mut notes = Vec::new();
        let mut kept = Vec::new();
        let mut looks = Vec::new();
        let mut offsets = Vec::new();
        for part in parts {
            let volume = match part {
                LevelPart::Beam(beam) => {
                    // `add_element` takes the look's sort bias off its view depth.
                    offsets.push(-beam.strip.sort_bias());
                    looks.push(Arc::clone(beam.strip.shader_shared()));
                    kept.push(LevelPart::Beam(beam));
                    continue;
                }
                LevelPart::Contrail(contrail) => {
                    offsets.push(-contrail.strip.sort_bias());
                    looks.push(Arc::clone(contrail.strip.shader_shared()));
                    kept.push(LevelPart::Contrail(contrail));
                    continue;
                }
                LevelPart::Volume(volume) => volume,
            };
            if volume.at.circular().is_some() || volume.at.depth_fade().is_some() {
                notes.push("light volume: a disc or a depth fade (Reach's and Halo 4's terms), which Halo 3's levels do not draw".to_owned());
                continue;
            }
            let Some(bitmap) = volume.at.bitmap() else {
                // `draw_volume`: no map and no disc draws nothing.
                continue;
            };
            let mut look = SpriteShader::plain(volume.at.blend());
            look.base_map = Some(bitmap.clone());
            look.samplers[0] = volume.at.sampler();
            look.sort_layer = volume.at.sort_layer();
            looks.push(Arc::new(look));
            offsets.push(0.0);
            kept.push(LevelPart::Volume(volume));
        }
        if kept.is_empty() {
            return None;
        }
        let origins: Vec<[f32; 3]> = kept.iter().map(LevelPart::origin).collect();
        let lighting: Vec<[[f32; 4]; 10]> = kept.iter().map(|part| match part {
            LevelPart::Beam(beam) => beam.lighting,
            LevelPart::Contrail(contrail) => contrail.lighting,
            LevelPart::Volume(_) => [[0.0; 4]; 10],
        }).collect();
        // A beam's strips hold as many as the object view's strip parts.
        let capacities: Vec<u32> = kept.iter().map(|part| match part {
            LevelPart::Beam(_) | LevelPart::Contrail(_) => crate::gpu_particle::contrail_gpu::STRIP_CORNERS,
            LevelPart::Volume(_) => CORNERS,
        }).collect();
        let feed = Arc::new(LevelVolumeFeed { parts: kept, state: Mutex::new(FeedState::default()) });
        let mut instances = Vec::with_capacity(looks.len());
        for (part, ((((look, origin), sort_offset), lighting), capacity)) in looks.into_iter().zip(origins).zip(offsets).zip(lighting).zip(capacities).enumerate() {
            let material = ParticleMaterial::new(look, lighting, 0.0, depth, MaterialFeed { feed: feed.clone(), part, sort_offset });
            let id = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: Arc::new(material) });
            let mesh = placeholder_mesh(capacity, id, origin, Aabb { min: [-REACH; 3], max: [REACH; 3] });
            instances.push(add_part(scene, mesh, None));
        }
        Some(Self { feed, instances, notes })
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// A volume stands at the view's `V_ILLUM_EXPOSURE` in place of the
    /// preview's fixed one, and a multiply at none. Control: at the
    /// preview's own exposure nothing changes.
    #[test]
    fn volumes_stand_at_the_views_illumination_exposure() {
        let fixed = [H3_RENDER_EXPOSURE; 2];
        assert!((volume_exposure_scale(Gen3Blend::AddSrcTimesSrcAlpha, fixed) - 1.0).abs() < 1e-6, "control: the preview's own");
        assert!((volume_exposure_scale(Gen3Blend::AddSrcTimesSrcAlpha, [0.1, 1.8]) * H3_RENDER_EXPOSURE - 1.8).abs() < 1e-5, "illum, not v_exposure.x");
        assert!((volume_exposure_scale(Gen3Blend::Multiply, [0.1, 1.8]) * H3_RENDER_EXPOSURE - 1.0).abs() < 1e-6, "a multiply takes no exposure");
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/object_volumes.rs

// Halo 3's (and ODST's) object light volumes on the wgpu renderer (OF-H3):
// the GL preview's `SpritePass::draw_volume` (`gen3/sprites.rs`), each of
// the object's `gen3.light_volumes` a row of camera-facing profiles
// (`c_light_volume_gpu::render`, worked on the CPU by the GL preview's own
// `Gen3LightVolumeAt::quads`), drawn through the GL preview's sprite
// program, whose wgpu twin is the shared sprite quads
// ([`super::super::halo_ce::sprite_quads`]).
//
// - **What draws.** A volume the panel shows (`GEN3_LIGHT_VOLUMES`) whose
//   definition has a map: Halo 3's volumes always sample their map, and
//   none of Reach's disc (`circular`) or depth fade reach them (`own_terms`
//   is Reach's and Halo 4's: `read_definition`; the H3EK kit test
//   `kit_halo_3_volumes_keep_their_map`). So the sprite program's plain
//   colour-times-map branch is the whole fragment, which the shared quads
//   already have. A Reach or Halo 4 volume handed here (a disc or a fade)
//   is left out and noted.
// - **Quads.** `quads(values, bones, view, time, onset, stops)` from the
//   frame's camera (`camera_view_frame`), the object's function values and
//   pose, the frame's time; the onset from an [`EffectOnsets`] kept across
//   bakes, as the GL slot keeps `effect_onsets` (a fresh store gives 0 to a
//   function on when first seen, so a still takes onset 0 as the GL's first
//   frame does); Halo 3 has no area screen effect stops (0).
// - **State.** `gen3_set_blend(blend)` under the sprites' depth state: the
//   shared quads' [`QuadLook::Widget`] (tested at or nearer, not written,
//   both faces; alpha written unless the blend only adds).
// - **Map.** The definition's bitmap as `upload_image_linear` uploads it
//   (its texels' format, its stored levels, its baked sampler), through
//   the particle maps' texture source (`next::effects::material`).
// - **Sort.** `c_transparency_renderer` sorts the volumes with the
//   particle systems, strips and leaves far to near from each one's
//   location, in its look's layer (`SpritePass::sorted`). Each volume is
//   its own part tagged `PARTICLES` answering [`PARTICLE_ENTRY`], so the
//   frame's particle stage draws it among the particles in the
//   executor's back-to-front order. The part sorts from the world's origin
//   (its instance is the identity: the records are world space) and the
//   material's sort offset is set each bake to `forward · origin`, which
//   makes the executor's `z_sort` (`−forward · (point − eye) − offset`)
//   the volume's own eye distance.
//
// The GL preview draws these sprites from inside its blended sort
// (`FartherThan`); the wgpu object frame draws its particle stage after
// the transparents (the existing divergence its module doc names), and the
// volumes go with them.
//
// The module also holds the sprite gates' shared runner
// ([`sprite_gate`]), which the other OF-H3 files' gates call.

use std::sync::atomic::{AtomicU32, Ordering};

use blam_sim::models::model_features::paths::GEN3_LIGHT_VOLUMES;
use blam_sim::render::render_quads::GlobalSortLayer;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::effects::particle_emitter::PARTICLE_ENTRY;
use crate::effects::particle_emitter_material::map_texture;
use crate::effects::particle_emitter::particle_layout;
use crate::render::render_sprite_dx9::QUADS_PER_SLOT;
use crate::render::render_sprite_dx9::QuadLook;
use crate::render::render_sprite_dx9::QuadSprite;
use crate::render::render_sprite_dx9::quad_records;
use crate::render::render_sprite_dx9::quad_state;
use crate::render::render_sprite_dx9::quad_wgsl;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;

/// The renderer's layer for a look's `sort layer` (the particle
/// materials' rule).
pub fn sort_layer_of(layer: GlobalSortLayer) -> SortLayer {
    match layer {
        GlobalSortLayer::PrePass => SortLayer::PRE,
        GlobalSortLayer::PostPass => SortLayer::POST,
        _ => SortLayer::NORMAL,
    }
}

/// The sort offset that makes a part sorting from the world's origin sort
/// as a sprite at `origin` seen along `forward`, `bias` nearer (`add_element`'s
/// `z_sort` is `−forward · (point − eye) − offset`; the GL preview's
/// distance is `forward · (origin − eye) − bias`).
pub fn origin_sort_offset(forward: [f32; 3], origin: [f32; 3], bias: f32) -> f32 {
    (0..3).map(|axis| forward[axis] * origin[axis]).sum::<f32>() - bias
}

/// A volume's quads as the shared quad records: each profile's corners and
/// colour, under `blend`.
pub fn volume_records(quads: &[blam_sim::render::render_quads::AntennaQuad], image: &Arc<blam_sim::bitmaps::bitmap_images::Image>, blend: Gen3Blend) -> Vec<u8> {
    let mut floats = Vec::with_capacity(quads.len().min(QUADS_PER_SLOT) * 6 * 32);
    for quad in quads.iter().take(QUADS_PER_SLOT) {
        let sprite = QuadSprite { image: Arc::clone(image), look: QuadLook::Widget(blend), corners: quad.corners, colors: [quad.color; 4], flare: None };
        quad_records(&sprite, &mut floats);
    }
    floats.iter().flat_map(|value| value.to_le_bytes()).collect()
}

#[derive(Default)]
struct VolumeState {
    /// Per volume, this bake's records (`None`: nothing drawn).
    records: Vec<Option<StorageData>>,
    /// Per volume, the quads drawn this bake.
    quads: Vec<usize>,
    onsets: EffectOnsets,
}

/// The frame's volume records, which the materials draw.
pub struct VolumeFeed {
    state: Mutex<VolumeState>,
}

impl VolumeFeed {
    fn lock(&self) -> std::sync::MutexGuard<'_, VolumeState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn records(&self, index: usize) -> Option<StorageData> {
        self.lock().records.get(index).cloned().flatten()
    }
}

/// One volume's material (module doc).
pub struct Halo3VolumeMaterial {
    index: usize,
    feed: Arc<VolumeFeed>,
    vertex: ShaderStage,
    fragment: ShaderStage,
    map: MaterialTexture,
    state: PassState,
    layer: SortLayer,
    /// `forward · origin` as last baked, as f32 bits.
    offset: AtomicU32,
}

impl MaterialPasses for Halo3VolumeMaterial {
    /// None while the volume draws nothing this bake.
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        if entry != PARTICLE_ENTRY {
            return None;
        }
        self.feed.records(self.index)?;
        Some(PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: particle_layout().id(), interface: None, state: self.state.clone() })
    }

    /// Its map, and the depth (the shared quad program binds it for the
    /// flares' count; a volume's quad reads nothing from it).
    fn draw_textures(&self, entry: EntryName, _draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if entry != PARTICLE_ENTRY {
            return Vec::new();
        }
        vec![self.map.clone(), MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp())]
    }

    fn draw_storage(&self, entry: EntryName, _draw: &DrawContext<'_>) -> Vec<StorageData> {
        if entry != PARTICLE_ENTRY {
            return Vec::new();
        }
        vec![self.feed.records(self.index).unwrap_or_else(|| StorageData::new(Arc::from(Vec::new())))]
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn sort_layer(&self) -> SortLayer {
        self.layer
    }

    fn sort_offset(&self) -> f32 {
        f32::from_bits(self.offset.load(Ordering::Relaxed))
    }
}

/// The object's light volumes in a scene (module doc).
pub struct Halo3ObjectVolumes {
    feed: Arc<VolumeFeed>,
    /// Per volume drawn, its index in `gen3.light_volumes` and material.
    materials: Vec<(usize, Arc<Halo3VolumeMaterial>)>,
    /// The parts' scene instances.
    pub instances: Vec<u32>,
    pub notes: Vec<String>,
}

impl Halo3ObjectVolumes {
    /// Each of `frame`'s light volumes with a map as its own part of
    /// `scene` (none without volumes).
    pub fn attach(frame: &ModelGpuFrame, scene: &mut Scene) -> Self {
        let feed = Arc::new(VolumeFeed { state: Mutex::new(VolumeState::default()) });
        let source: Arc<str> = Arc::from(quad_wgsl());
        let vertex = ShaderStage { label: "halo3 object volumes", source: StageSource::Wgsl(Arc::clone(&source)), entry: "vs_quad".to_owned() };
        let fragment = ShaderStage { label: "halo3 object volumes", source: StageSource::Wgsl(source), entry: "fs_quad".to_owned() };
        let mut out = Self { feed, materials: Vec::new(), instances: Vec::new(), notes: Vec::new() };
        for (index, at) in frame.preview.gen3.light_volumes.iter().enumerate() {
            if at.circular().is_some() || at.depth_fade().is_some() {
                out.notes.push(format!("light volume {index}: a disc or a depth fade (Reach's and Halo 4's terms), which Halo 3's object frame does not draw"));
                continue;
            }
            let Some(bitmap) = at.bitmap() else {
                // `draw_volume`: no map and no disc draws nothing.
                continue;
            };
            let material = Arc::new(Halo3VolumeMaterial {
                index,
                feed: Arc::clone(&out.feed),
                vertex: vertex.clone(),
                fragment: fragment.clone(),
                map: map_texture(Some(bitmap), at.sampler()),
                state: quad_state(QuadLook::Widget(at.blend())),
                layer: sort_layer_of(at.sort_layer()),
                offset: AtomicU32::new(0.0f32.to_bits()),
            });
            let id = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: material.clone() });
            let mesh = placeholder_mesh((QUADS_PER_SLOT * 6) as u32, id, [0.0; 3], Aabb { min: [-REACH; 3], max: [REACH; 3] });
            out.instances.push(add_part(scene, mesh, None));
            out.materials.push((index, material));
        }
        out
    }

    /// Whether any volume is attached.
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// The parts for the frame's visible set, drawn whole.
    pub fn visible(&self) -> Vec<(u32, f32)> {
        self.instances.iter().map(|&instance| (instance, 1.0)).collect()
    }

    /// `frame`'s quads for each volume (module doc), and each part's sort
    /// offset from the frame's camera.
    pub fn bake(&self, frame: &ModelGpuFrame) {
        let view = camera_view_frame(&frame.camera);
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let volumes = &frame.preview.gen3.light_volumes;
        let mut state = self.feed.lock();
        let VolumeState { records, quads, onsets } = &mut *state;
        records.clear();
        records.resize(volumes.len(), None);
        quads.clear();
        quads.resize(volumes.len(), 0);
        for (index, material) in &self.materials {
            let Some(at) = volumes.get(*index) else { continue };
            material.offset.store(origin_sort_offset(view.forward, at.origin(bones), 0.0).to_bits(), Ordering::Relaxed);
            if !frame.shown.is(GEN3_LIGHT_VOLUMES, *index) {
                continue;
            }
            let Some((image, ..)) = at.bitmap() else { continue };
            let values = frame.function_values_of_object(at.object);
            let onset = onsets.of(at.object, at.scale_name(), values, frame.time);
            let made = at.quads(values, bones, &view, frame.time, onset, 0.0);
            if made.is_empty() {
                continue;
            }
            quads[*index] = made.len();
            records[*index] = Some(StorageData::new(Arc::from(volume_records(&made, image, at.blend()))));
        }
    }

    /// The volumes drawing this bake, and the quads they hold.
    #[cfg(test)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn counts(&self) -> (usize, usize) {
        let state = self.feed.lock();
        (state.records.iter().flatten().count(), state.quads.iter().sum())
    }
}

#[cfg(test)]
mod tests_object_volumes {
    use super::*;
    use blam_sim::bitmaps::bitmap_images::Image;
    use blam_sim::render::render_quads::AntennaQuad;
    use blam_sim::bitmaps::bitmap_texels::TextureImage;
    use crate::render::render_sprite_dx9::RECORD_FLOATS;

    fn image() -> Arc<Image> {
        Arc::new(Image::Flat(TextureImage { rgba: Arc::new(vec![255; 4].into()), width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0; 2] }))
    }

    /// The offset makes the origin-sorting part's `z_sort` the volume's own:
    /// for a camera anywhere, `−forward · (0 − eye) − offset` is
    /// `−forward · (origin − eye)`, and a bias brings it nearer. Control: no
    /// offset sorts the volume at the world's origin.
    #[test]
    fn the_offset_sorts_the_part_at_the_volume() {
        let forward = [0.6, 0.8, 0.0];
        let eye = [3.0, -2.0, 1.0];
        let origin = [10.0, 4.0, -1.0];
        let z = |point: [f32; 3], offset: f32| -(0..3).map(|k| forward[k] * (point[k] - eye[k])).sum::<f32>() - offset;
        let own = z(origin, 0.0);
        assert!((z([0.0; 3], origin_sort_offset(forward, origin, 0.0)) - own).abs() < 1e-4);
        assert!((z([0.0; 3], origin_sort_offset(forward, origin, 0.5)) - (own + 0.5)).abs() < 1e-4, "a bias sorts it nearer (greater z_sort)");
        assert!((z([0.0; 3], 0.0) - own).abs() > 1.0, "the control: unoffset, the part sorts at the world's origin");
    }

    /// Each profile is one quad of six records under the volume's blend,
    /// coloured by the profile; past the slot's size the rest are left out.
    #[test]
    fn records_are_one_widget_quad_a_profile() {
        let quad = AntennaQuad { corners: [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0, 1.0]], color: [0.5, 0.25, 1.0, 0.75] };
        let bytes = volume_records(&[quad, quad], &image(), Gen3Blend::Additive);
        assert_eq!(bytes.len(), 2 * 6 * RECORD_FLOATS * 4);
        let first: Vec<f32> = bytes.chunks(4).take(RECORD_FLOATS).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        assert_eq!(first[3], 0.0, "a plain quad, not a flare");
        assert_eq!(&first[8..12], &[0.5, 0.25, 1.0, 0.75]);
        let many = vec![quad; QUADS_PER_SLOT + 3];
        assert_eq!(volume_records(&many, &image(), Gen3Blend::Additive).len(), QUADS_PER_SLOT * 6 * RECORD_FLOATS * 4);
    }

    /// The layers map as the particle materials map them.
    #[test]
    fn layers_follow_the_particles() {
        assert_eq!(sort_layer_of(GlobalSortLayer::PrePass), SortLayer::PRE);
        assert_eq!(sort_layer_of(GlobalSortLayer::PostPass), SortLayer::POST);
        assert_eq!(sort_layer_of(GlobalSortLayer::Normal), SortLayer::NORMAL);
    }
}

/// The OF-H3 sprite gates' runner: a kit object drawn by the GL preview with
/// only the features a case keeps, and by Halo 3's featured object frame
/// with the case's feature attached ([`Attached`]); ≥98% of drawn pixels
/// within 1.5/255, with the camera turned 0.3 rad and the feature's stages
/// left out as controls (both must disagree).
#[cfg(all(test, target_os = "macos"))]
pub mod sprite_gate {
    use crate::render::views::object_view::features::gate::DRAWN_MATCH;
    use crate::render::views::object_view::features::gate::TOLERANCE;
    use crate::render::views::object_view::features::Halo3ObjectFeatures;
    use crate::render::views::object_view::features::halo3_featured_object_frame;
    use crate::render::views::object_view::features::halo3_frame_lights;
    use crate::render::views::object_view::CompositeSettings;
    use crate::render::views::object_view::Halo3ObjectScene;
    use crate::render::views::object_view::halo3_object_scene_with;
    use blam_sim::models::model_features::paths::H3_LIGHTS;
    use crate::render::render::ModelGpuFrame;
    use blam_sim::tag_files::test_kits::kit_source;
    use crate::harness::object_shot::SHOT_SIZE;
    use crate::harness::object_shot::Shot;
    use crate::harness::object_shot::ShotOptions;
    use crate::harness::object_shot::shot_frame;
    use crate::harness::object_goldens::golden_pixels;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use blam_sim::render::render_view::View;
    use blam_sim::render::render_view::DepthConvention;
    use crate::render_methods::render_method_submit::Halo3MaterialExtras;
    use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
    use crate::rasterizer::rasterizer::Gpu;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::harness::device;
    use crate::harness::shot::shoot_into;
    use crate::render::render_scene::Scene;
    use crate::render::render_visibility::VisibleSet;
    use crate::render::render_stages::FrameDesc;
    use crate::render::render::FrameStats;
    use crate::render::render::run_frame;
    use blam_tags::game::GameId;
    use blam_tags::tag_file_backends::TagSource;

    /// A case's change to the frame's stages.
    pub type StagesFn = Box<dyn Fn(&mut FrameDesc)>;
    /// A step between the object's draw and the feature's.
    pub type BetweenFn = Box<dyn Fn(&Gpu, &SceneTargets, &View)>;
    /// Where a case looks: a focus and a zoom, from the frame.
    pub type AimFn = fn(&ModelGpuFrame) -> Option<([f32; 3], f32)>;

    /// Every sprite feature the GL preview draws, of which a case keeps some.
    pub const SPRITES: [&str; 7] = ["particles", "antennas", "gen3.cheap_emitters", "gen3.flares", "gen3.light_volumes", "gen3.strips", "gen3.screen_effects"];

    /// What a case's feature put in the scene, and how it draws.
    pub struct Attached {
        /// Its scene instances, drawn whole.
        pub instances: Vec<(u32, f32)>,
        /// Its per-frame work (after the object's own bake).
        pub bake: Box<dyn Fn(&ModelGpuFrame)>,
        /// Its stages and targets into the object's frame.
        pub stages: StagesFn,
        /// The off control's stages (none: the object's frame alone).
        pub off_stages: Option<StagesFn>,
        /// How many of its things drew at the last bake (0 fails the case).
        pub drawn: Box<dyn Fn() -> usize>,
        /// A step between the object's draw and the feature's (the flares'
        /// CPU count of the drawn depth), given the targets of the draw.
        pub between: Option<BetweenFn>,
        pub notes: Vec<String>,
    }

    /// One object and what it keeps.
    pub struct SpriteCase {
        pub model: &'static str,
        pub kind: &'static str,
        /// The sprite features the GL picture keeps ([`SPRITES`]' names).
        pub keep: &'static [&'static str],
        /// The functions to force to 1 in both pictures (an effect's scale,
        /// which a still at rest leaves off), read off the loaded frame.
        pub force: fn(&ModelGpuFrame) -> Vec<String>,
        /// The shot's time.
        pub time: f32,
        /// The camera's yaw about the object (0.6, the shots' usual, looks
        /// from behind its left; −π/2 is head on, 0 its right side). A
        /// feature that faces one way (a flare's cone) is looked at from
        /// where the game shows it.
        pub yaw: f32,
        /// Where both pictures look, read off the loaded frame (with the
        /// case's functions forced): the point
        /// orbited (the model's space) and the zoom (times the fit); none
        /// fits the whole object. A feature too small to see in the
        /// object's fit (Halo 3's leaves) is looked at where it is.
        pub aim: Option<AimFn>,
    }

    /// The case's GL picture and the feature-on, feature-off and turned
    /// wgpu pictures compared.
    pub struct SpriteOutcome {
        pub union: usize,
        pub drawn: f64,
        pub off: f64,
        pub turned: f64,
        pub things: usize,
        /// Pixels the feature's stages change in the wgpu picture (on
        /// against off, beyond the tolerance).
        pub changed: usize,
        /// Drawn pixels that miss the GL picture, and their box
        /// (`[x0, y0, x1, y1]`, in rows as read back).
        pub misses: (usize, Option<[usize; 4]>),
        pub stats: FrameStats,
        pub notes: Vec<String>,
    }

    /// `scene` drawn by `desc` from `view` with `visible`, redrawn until a
    /// frame draws with nothing waiting and nothing pending; the LDR
    /// picture, the stats and the targets it drew into.
    pub fn draw_visible(gpu: &Gpu, caches: &mut ResourceCaches, desc: &FrameDesc, scene: &Scene, visible: &VisibleSet, view: &View) -> (Vec<u8>, FrameStats, SceneTargets) {
        let targets = SceneTargets::new(gpu, SHOT_SIZE);
        let mut last = None;
        for _ in 0..8 {
            let shot = shoot_into(gpu, &targets, |encoder| run_frame(gpu, desc, scene, visible, caches, view, encoder, &targets));
            let settled = shot.stats.draws_waiting == 0 && caches.pipelines.pending() == 0;
            last = Some((shot.ldr, shot.stats));
            if settled {
                break;
            }
            caches.pipelines.wait_idle();
        }
        let (ldr, stats) = last.expect("at least one round");
        (ldr, stats, targets)
    }

    /// How many pixels either picture draws, and the share of those that match.
    pub fn drawn_match(gl: &[u8], wgpu: &[u8], background: [u8; 3]) -> (usize, f64) {
        let drawn = |pixel: &[u8]| pixel[..3].iter().zip(background).any(|(channel, clear)| channel.abs_diff(clear) > 1);
        let (mut union, mut matched) = (0usize, 0usize);
        for (a, b) in gl.as_chunks::<4>().0.iter().zip(wgpu.as_chunks::<4>().0.iter()) {
            if drawn(a) || drawn(b) {
                union += 1;
                if a.iter().zip(b).all(|(x, y)| f32::from(x.abs_diff(*y)) / 255.0 <= TOLERANCE) {
                    matched += 1;
                }
            }
        }
        (union, matched as f64 / union.max(1) as f64)
    }

    /// Whether two pixels agree within the gates' tolerance.
    fn agrees(a: [u8; 4], b: [u8; 4]) -> bool {
        a.iter().zip(b).all(|(x, y)| f32::from(x.abs_diff(y)) / 255.0 <= TOLERANCE)
    }

    /// How many pixels of `a` and `b` disagree.
    fn disagreeing(a: &[u8], b: &[u8]) -> usize {
        a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()).filter(|(x, y)| !agrees(**x, **y)).count()
    }

    /// The drawn pixels (either picture off the background) where `wgpu`
    /// misses `gl`: how many, and their box, in rows as read back.
    fn missed_box(gl: &[u8], wgpu: &[u8], background: [u8; 3]) -> (usize, Option<[usize; 4]>) {
        let drawn = |pixel: &[u8; 4]| pixel[..3].iter().zip(background).any(|(channel, clear)| channel.abs_diff(clear) > 1);
        let width = SHOT_SIZE[0] as usize;
        let mut count = 0;
        let mut bounds: Option<[usize; 4]> = None;
        for (index, (a, b)) in gl.as_chunks::<4>().0.iter().zip(wgpu.as_chunks::<4>().0.iter()).enumerate() {
            if (drawn(a) || drawn(b)) && !agrees(*a, *b) {
                count += 1;
                let (x, y) = (index % width, index / width);
                bounds = Some(bounds.map_or([x, y, x, y], |[x0, y0, x1, y1]| [x0.min(x), y0.min(y), x1.max(x), y1.max(y)]));
            }
        }
        (count, bounds)
    }

    /// One case (struct doc).
    pub fn compare_sprites(
        gpu: &Gpu,
        source: &TagSource,
        game: GameId,
        case: &SpriteCase,
        attach: &dyn Fn(&mut Halo3ObjectScene, &ModelGpuFrame) -> Result<Attached, String>,
        gl_off: Option<&GlOff>,
    ) -> Result<SpriteOutcome, String> {
        let shot = Shot { model: case.model.to_owned(), shaders: true, lights: true, yaw: case.yaw, pitch: 0.25, kind: Some(case.kind.to_owned()) };
        let mut options = ShotOptions::new(game);
        let mut notes_aim = None;
        options.no_prt = true;
        options.time = case.time;
        options.dropped = SPRITES.iter().filter(|feature| !case.keep.contains(feature)).map(|feature| (*feature).to_owned()).collect();
        options.dropped.push(H3_LIGHTS.to_owned());
        let first = shot_frame(source, &shot, &options);
        for name in (case.force)(&first.frame) {
            if !options.forced.iter().any(|(known, _)| *known == name) {
                options.forced.push((name, 1.0));
            }
        }
        if let Some(aim) = case.aim {
            // Read off a frame with the case's functions forced, as both
            // pictures draw it (an effect forced on is there to aim at).
            let forced = shot_frame(source, &shot, &options);
            let (focus, scale) = aim(&forced.frame).ok_or_else(|| format!("{}: nothing of the feature to look at", case.model))?;
            options.focus = Some(focus);
            options.scale = Some(scale);
            notes_aim = Some(format!("looking at {focus:?}, {scale} times the fit"));
        }
        let loaded = shot_frame(source, &shot, &options);
        let frame = &loaded.frame;
        let mut shaders = Halo3Shaders::new(source);
        let mut built = halo3_object_scene_with(source, frame, &mut shaders, DepthConvention::GlFixup, Halo3MaterialExtras { prt: false, ..Halo3MaterialExtras::FEATURED })
            .map_err(|why| format!("{}: the scene did not build: {why}", case.model))?;
        let attached = attach(&mut built, frame)?;
        let lights = halo3_frame_lights(frame);
        let features = Halo3ObjectFeatures { particles: false, ..Halo3ObjectFeatures::of(&built, frame, lights.len()) };
        let mut notes = built.notes.clone();
        notes.extend(attached.notes.iter().cloned());
        notes.push(format!("forced {:?}", options.forced));
        notes.extend(notes_aim);
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        built.register(&mut caches.shaders);
        let background = frame.background;
        let background_bytes = background.map(|channel| (channel * 255.0).round() as u8);
        let settings = CompositeSettings::default();
        let plain = halo3_featured_object_frame(&features, &settings, background, SHOT_SIZE);
        let mut desc = plain.clone();
        (attached.stages)(&mut desc);
        let mut visible = built.visible();
        visible.instances.extend(attached.instances.iter().copied());
        let bake = |at: &ModelGpuFrame| {
            built.bake_lit(at, SHOT_SIZE, &halo3_frame_lights(at));
            (attached.bake)(at);
        };
        let view = View::of_orbit(&frame.camera, SHOT_SIZE);
        bake(frame);
        if let Some(between) = &attached.between {
            let (_, _, targets) = draw_visible(gpu, &mut caches, &plain, &built.scene, &built.visible(), &view);
            between(gpu, &targets, &view);
        }
        let (ours, stats, _) = draw_visible(gpu, &mut caches, &desc, &built.scene, &visible, &view);
        let gl = golden_pixels("halo3_object_sprites", &shot, &options, &ours);
        // After the draw: a feed that makes its corners for the view it is
        // drawn from (the strips' and leaves') has none until then.
        let things = (attached.drawn)();
        let (union, drawn) = drawn_match(&gl, &ours, background_bytes);
        let mut off_desc = plain.clone();
        if let Some(off_stages) = &attached.off_stages {
            off_stages(&mut off_desc);
        }
        let off_picture = draw_visible(gpu, &mut caches, &off_desc, &built.scene, &visible, &view).0;
        let off = drawn_match(&gl, &off_picture, background_bytes).1;
        let changed = disagreeing(&ours, &off_picture);
        let misses = missed_box(&gl, &ours, background_bytes);
        if let Some(gl_off) = gl_off {
            match gl_off(&shot, &options, &off_picture) {
                Some(gl_without) => notes.extend(split_lines(&gl, &gl_without, &ours, &off_picture, background_bytes)),
                None => notes.push("no GL picture without the feature: no split".to_owned()),
            }
        }
        let mut turned = frame.clone();
        turned.camera.yaw += 0.3;
        let turned_view = View::of_orbit(&turned.camera, SHOT_SIZE);
        bake(&turned);
        if let Some(between) = &attached.between {
            let (_, _, targets) = draw_visible(gpu, &mut caches, &plain, &built.scene, &built.visible(), &turned_view);
            between(gpu, &targets, &turned_view);
        }
        let turned_picture = draw_visible(gpu, &mut caches, &desc, &built.scene, &visible, &turned_view).0;
        bake(frame);
        let turned = drawn_match(&gl, &turned_picture, background_bytes).1;
        Ok(SpriteOutcome { union, drawn, off, turned, things, changed, misses, stats, notes })
    }

    /// Every case on `game`'s kit, failing with each case's reasons; the
    /// counts and controls are printed.
    pub fn run_sprite_cases(
        test: &str,
        game: GameId,
        cases: &[SpriteCase],
        attach: &dyn Fn(&mut Halo3ObjectScene, &ModelGpuFrame) -> Result<Attached, String>,
    ) {
        run_sprite_cases_split(test, game, cases, attach, None);
    }

    /// [`run_sprite_cases`], each case's misses also split against the GL
    /// picture without the feature that `gl_off` takes ([`split_lines`]),
    /// printed with the case's notes.
    pub fn run_sprite_cases_split(
        test: &str,
        game: GameId,
        cases: &[SpriteCase],
        attach: &dyn Fn(&mut Halo3ObjectScene, &ModelGpuFrame) -> Result<Attached, String>,
        gl_off: Option<&GlOff>,
    ) {
        let Some(source) = kit_source(game) else {
            eprintln!("{test}: kit skipped (no {game:?} kit)");
            return;
        };
        let Some(gpu) = device::gpu_for(test) else {
            return;
        };
        let mut failures = Vec::new();
        for case in cases {
            let model = case.model;
            match compare_sprites(gpu, &source, game, case, attach, gl_off) {
                Ok(outcome) => {
                    for note in &outcome.notes {
                        eprintln!("NOTE {model}: {note}");
                    }
                    let stats = &outcome.stats;
                    eprintln!(
                        "NOTE {model}: {} drawn by the feature; {} draws, {} waiting, {} failed, {} without pass, errors {:?}",
                        outcome.things, stats.draws, stats.draws_waiting, stats.pipelines_failed, stats.parts_without_pass, stats.errors
                    );
                    eprintln!(
                        "NOTE {model}: drawn {} pixels, {:.2}% match; off {:.2}%; turned {:.2}%",
                        outcome.union,
                        100.0 * outcome.drawn,
                        100.0 * outcome.off,
                        100.0 * outcome.turned
                    );
                    eprintln!("NOTE {model}: the feature changes {} pixels of the wgpu picture; {} drawn pixels miss the GL, within {:?}", outcome.changed, outcome.misses.0, outcome.misses.1);
                    if outcome.things == 0 {
                        failures.push(format!("{model}: the feature drew nothing to prove"));
                    }
                    if stats.pipelines_failed > 0 || !stats.errors.is_empty() {
                        failures.push(format!("{model}: {} pipelines failed: {:?}", stats.pipelines_failed, stats.errors));
                    }
                    if outcome.union < 1000 {
                        failures.push(format!("{model}: only {} pixels drawn", outcome.union));
                    }
                    if outcome.drawn < DRAWN_MATCH {
                        failures.push(format!("{model}: {:.2}% of drawn pixels match, under {:.0}%", 100.0 * outcome.drawn, 100.0 * DRAWN_MATCH));
                    }
                    if outcome.off >= DRAWN_MATCH {
                        failures.push(format!("{model}: with the feature off it still matched {:.2}%: the feature is not seen", 100.0 * outcome.off));
                    }
                    if outcome.turned >= DRAWN_MATCH {
                        failures.push(format!("{model}: the turned control matched {:.2}%", 100.0 * outcome.turned));
                    }
                }
                Err(why) => failures.push(why),
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// A case's golden without its feature, from the shot and options its
    /// golden was taken with and our picture without the feature (which
    /// blessing records); none: not taken.
    pub type GlOff = dyn Fn(&Shot, &ShotOptions, &[u8]) -> Option<Vec<u8>>;

    /// Where ours misses the GL picture, told apart by the pixels the GL's
    /// feature changes (F7-DIST, after F6-RELV's Reach `miss_split`): the GL
    /// picture with and without the feature against ours with and without.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct MissSplit {
        /// Pixels the GL's feature changes (GL with against without).
        pub gl_changed: usize,
        /// Pixels our feature changes (ours with against without).
        pub ours_changed: usize,
        /// Pixels both change.
        pub both_changed: usize,
        /// Misses (ours with against GL with) on the GL feature's pixels.
        pub on_feature: usize,
        /// Of those, where the base misses too (GL without against ours without).
        pub inherited: usize,
        /// Of those, where our feature left the pixel as it was.
        pub ours_unchanged: usize,
        /// Misses off the GL feature's pixels.
        pub off_feature: usize,
        /// Of those, where our feature changed the pixel (it reaches where the GL's does not).
        pub ours_reached: usize,
        /// The mean step (ours − GL, 8-bit) of the misses on the feature, per channel.
        pub step: [f64; 3],
    }

    pub fn miss_split(gl_on: &[u8], gl_off: &[u8], with: &[u8], without: &[u8]) -> MissSplit {
        let mut split = MissSplit::default();
        let mut sum = [0f64; 3];
        let pixels = texels(gl_on).iter().zip(texels(gl_off)).zip(texels(with)).zip(texels(without));
        for (((on, off), ours), base) in pixels {
            let gl_moved = !agrees(*on, *off);
            let ours_moved = !agrees(*ours, *base);
            split.gl_changed += usize::from(gl_moved);
            split.ours_changed += usize::from(ours_moved);
            split.both_changed += usize::from(gl_moved && ours_moved);
            if agrees(*on, *ours) {
                continue;
            }
            if gl_moved {
                split.on_feature += 1;
                split.inherited += usize::from(!agrees(*off, *base));
                split.ours_unchanged += usize::from(!ours_moved);
                for ((total, mine), theirs) in sum.iter_mut().zip(&ours[..3]).zip(&on[..3]) {
                    *total += f64::from(*mine) - f64::from(*theirs);
                }
            } else {
                split.off_feature += 1;
                split.ours_reached += usize::from(ours_moved);
            }
        }
        split.step = sum.map(|total| total / split.on_feature.max(1) as f64);
        split
    }

    /// How far a push is searched for each way, in pixels.
    const PUSH_RADIUS: i32 = 16;
    /// Every this many pixels each way, a push is read.
    const PUSH_STRIDE: usize = 2;
    /// A patch whose channels all span less than this (8-bit) is too flat to place.
    const PUSH_CONTRAST: u8 = 12;
    /// The most a placed 3×3 patch may differ by, summed over its 27 channels.
    const PUSH_FIT: u32 = 27 * 3;
    /// How much worse the best place not next to the best must be.
    const PUSH_MARGIN: u32 = 27;

    /// A picture's pixels.
    fn texels(picture: &[u8]) -> &[[u8; 4]] {
        picture.as_chunks::<4>().0
    }

    /// Where in `reference` the 3×3 patch of `moved` at (`x`, `y`) came from,
    /// as an offset in pixels (+y up the rows as read back), within
    /// [`PUSH_RADIUS`]: none for a flat patch, a poor fit, or a rival place
    /// nearly as good.
    fn best_offset(reference: &[[u8; 4]], moved: &[[u8; 4]], width: usize, x: usize, y: usize) -> Option<[i32; 2]> {
        let height = moved.len() / width;
        let at = |picture: &[[u8; 4]], x: i64, y: i64| -> Option<[u8; 4]> {
            (x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height).then(|| picture[y as usize * width + x as usize])
        };
        let (x, y) = (x as i64, y as i64);
        let (mut low, mut high) = ([u8::MAX; 3], [0u8; 3]);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let pixel = at(moved, x + dx, y + dy)?;
                for ((least, most), channel) in low.iter_mut().zip(high.iter_mut()).zip(&pixel[..3]) {
                    *least = (*least).min(*channel);
                    *most = (*most).max(*channel);
                }
            }
        }
        if (0..3).all(|channel| high[channel] - low[channel] < PUSH_CONTRAST) {
            return None;
        }
        let mut costs: Vec<(u32, [i32; 2])> = Vec::new();
        for oy in -PUSH_RADIUS..=PUSH_RADIUS {
            for ox in -PUSH_RADIUS..=PUSH_RADIUS {
                let mut cost = Some(0u32);
                'patch: for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (Some(a), Some(b)) = (at(moved, x + dx, y + dy), at(reference, x + dx + i64::from(ox), y + dy + i64::from(oy))) else {
                            cost = None;
                            break 'patch;
                        };
                        cost = cost.map(|sum| sum + a[..3].iter().zip(&b[..3]).map(|(p, q)| u32::from(p.abs_diff(*q))).sum::<u32>());
                    }
                }
                if let Some(cost) = cost {
                    costs.push((cost, [ox, oy]));
                }
            }
        }
        let &(best, offset) = costs.iter().min_by_key(|(cost, _)| *cost)?;
        if best > PUSH_FIT {
            return None;
        }
        let rival = costs
            .iter()
            .filter(|(_, other)| (other[0] - offset[0]).abs().max((other[1] - offset[1]).abs()) >= 2)
            .map(|(cost, _)| *cost)
            .min()
            .unwrap_or(u32::MAX);
        (rival >= best.saturating_mul(3) / 2 + PUSH_MARGIN).then_some(offset)
    }

    /// The pushes each side's feature gave its pixels, read off the pictures
    /// (each picture with its feature against its own without), at the
    /// pixels both change where both reads hold.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct PushComparison {
        /// Pixels both pushes were read at.
        pub read: usize,
        /// The mean length of the GL's pushes and ours, in pixels.
        pub gl_length: f64,
        pub ours_length: f64,
        /// The mean pushes, `[x, y]` (+y up the rows as read back).
        pub gl_mean: [f64; 2],
        pub ours_mean: [f64; 2],
        /// Where the two are the same to the pixel.
        pub same: usize,
        /// Where they lean opposite ways across, and up.
        pub x_flipped: usize,
        pub y_flipped: usize,
    }

    pub fn push_comparison(gl_on: &[u8], gl_off: &[u8], with: &[u8], without: &[u8], width: usize) -> PushComparison {
        let [gl_on, gl_off, with, without] = [gl_on, gl_off, with, without].map(texels);
        let height = gl_on.len() / width;
        let mut out = PushComparison::default();
        let (mut gl_length, mut ours_length, mut gl_sum, mut ours_sum) = (0f64, 0f64, [0f64; 2], [0f64; 2]);
        let length = |offset: [i32; 2]| f64::from(offset[0]).hypot(f64::from(offset[1]));
        for y in (0..height).step_by(PUSH_STRIDE) {
            for x in (0..width).step_by(PUSH_STRIDE) {
                let index = y * width + x;
                if agrees(gl_on[index], gl_off[index]) || agrees(with[index], without[index]) {
                    continue;
                }
                let (Some(gl), Some(ours)) = (best_offset(gl_off, gl_on, width, x, y), best_offset(without, with, width, x, y)) else {
                    continue;
                };
                out.read += 1;
                gl_length += length(gl);
                ours_length += length(ours);
                gl_sum[0] += f64::from(gl[0]);
                gl_sum[1] += f64::from(gl[1]);
                ours_sum[0] += f64::from(ours[0]);
                ours_sum[1] += f64::from(ours[1]);
                out.same += usize::from(gl == ours);
                out.x_flipped += usize::from(gl[0] * ours[0] < 0);
                out.y_flipped += usize::from(gl[1] * ours[1] < 0);
            }
        }
        let count = out.read.max(1) as f64;
        out.gl_length = gl_length / count;
        out.ours_length = ours_length / count;
        out.gl_mean = gl_sum.map(|total| total / count);
        out.ours_mean = ours_sum.map(|total| total / count);
        out
    }

    /// The split's lines for a case's notes: the base's match, the misses
    /// told apart ([`miss_split`]) and the pushes compared ([`push_comparison`]).
    pub fn split_lines(gl_on: &[u8], gl_off: &[u8], with: &[u8], without: &[u8], background: [u8; 3]) -> Vec<String> {
        let (base_union, base) = drawn_match(gl_off, without, background);
        let split = miss_split(gl_on, gl_off, with, without);
        let push = push_comparison(gl_on, gl_off, with, without, SHOT_SIZE[0] as usize);
        vec![
            format!("split: the base (GL without the feature against ours without) matches {:.2}% of {base_union} drawn pixels", 100.0 * base),
            format!(
                "split: the GL's feature changes {} pixels, ours {}, both {}; misses on the GL feature's pixels {} ({} where the base misses too, {} that ours left unchanged; mean step ours−GL [{:.2}, {:.2}, {:.2}]), off them {} ({} that ours changed)",
                split.gl_changed,
                split.ours_changed,
                split.both_changed,
                split.on_feature,
                split.inherited,
                split.ours_unchanged,
                split.step[0],
                split.step[1],
                split.step[2],
                split.off_feature,
                split.ours_reached
            ),
            format!(
                "split: pushes read at {} pixels both change: mean length GL {:.2} px, ours {:.2} px (ours/GL {:.3}); mean GL [{:.2}, {:.2}], ours [{:.2}, {:.2}] (+y up); the same to the pixel at {}; opposite across at {}, up at {}",
                push.read,
                push.gl_length,
                push.ours_length,
                push.ours_length / push.gl_length.max(1e-9),
                push.gl_mean[0],
                push.gl_mean[1],
                push.ours_mean[0],
                push.ours_mean[1],
                push.same,
                push.x_flipped,
                push.y_flipped
            ),
        ]
    }

    /// The split counts each miss once: on the GL feature's pixels (where
    /// the base misses too, and where ours left the pixel unchanged) or off
    /// them (where ours reached). Controls: ours matching the GL everywhere
    /// counts no miss; a feature miss over a matching base is not inherited.
    #[test]
    fn the_miss_split_tells_the_features_misses_from_the_bases() {
        let pixels = |list: &[[u8; 4]]| list.concat();
        // 0: matched, unchanged. 1: the GL's feature changed it, ours too,
        // missed over a good base. 2: changed by the GL's, missed, its base
        // missed too and ours unchanged. 3: off the GL's feature, ours
        // changed it (ours reached). 4: off it, a base miss ours left.
        let gl_on = pixels(&[[10, 10, 10, 255], [100, 100, 100, 255], [100, 100, 100, 255], [50, 50, 50, 255], [50, 50, 50, 255]]);
        let gl_off = pixels(&[[10, 10, 10, 255], [20, 20, 20, 255], [20, 20, 20, 255], [50, 50, 50, 255], [50, 50, 50, 255]]);
        let with = pixels(&[[10, 10, 10, 255], [104, 100, 98, 255], [30, 20, 20, 255], [70, 50, 50, 255], [60, 50, 50, 255]]);
        let without = pixels(&[[10, 10, 10, 255], [20, 20, 20, 255], [30, 20, 20, 255], [50, 50, 50, 255], [60, 50, 50, 255]]);
        let split = miss_split(&gl_on, &gl_off, &with, &without);
        assert_eq!((split.gl_changed, split.ours_changed, split.both_changed), (2, 2, 1));
        assert_eq!((split.on_feature, split.inherited, split.ours_unchanged), (2, 1, 1));
        assert_eq!((split.off_feature, split.ours_reached), (2, 1));
        assert_eq!(split.step, [(4.0 - 70.0) / 2.0, (0.0 - 80.0) / 2.0, (-2.0 - 80.0) / 2.0]);
        // The control: ours matching everywhere misses nothing.
        let matched = miss_split(&gl_on, &gl_off, &gl_on, &gl_off);
        assert_eq!((matched.on_feature, matched.off_feature, matched.inherited), (0, 0, 0));
    }

    /// A noise picture, every pixel unlike its neighbours.
    fn noise(width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .flat_map(|at| {
                let hash = |salt: u32| ((at as u32).wrapping_mul(2_654_435_761) ^ salt).wrapping_mul(2_246_822_519).rotate_left(13).wrapping_mul(3_266_489_917) >> 24;
                [hash(1) as u8, hash(2) as u8, hash(3) as u8, 255]
            })
            .collect()
    }

    /// `picture` with each pixel inside `[x0, y0, x1, y1)` read from
    /// `offset` away.
    fn pushed(picture: &[u8], width: usize, [x0, y0, x1, y1]: [usize; 4], offset: [i32; 2]) -> Vec<u8> {
        let mut out = picture.to_vec();
        for y in y0..y1 {
            for x in x0..x1 {
                let from = ((y as i32 + offset[1]) as usize * width + (x as i32 + offset[0]) as usize) * 4;
                out[(y * width + x) * 4..][..4].copy_from_slice(&picture[from..from + 4]);
            }
        }
        out
    }

    /// The pushes read back are the ones made: the same push on both sides
    /// reads the same at every pixel read, with its length and mean. The
    /// control: ours pushed down where the GL's pushes up reads flipped up at
    /// every pixel read, never the same.
    #[test]
    fn the_push_comparison_reads_the_pushes_made() {
        let (width, height) = (64, 48);
        let base = noise(width, height);
        let region = [20, 16, 44, 32];
        let gl_on = pushed(&base, width, region, [3, 2]);
        let near = |got: [f64; 2], want: [f64; 2]| (got[0] - want[0]).abs() < 0.2 && (got[1] - want[1]).abs() < 0.2;
        let same = push_comparison(&gl_on, &base, &gl_on, &base, width);
        assert!(same.read > 20, "pushes read at {} pixels", same.read);
        assert_eq!(same.same, same.read, "the same pictures read the same");
        assert!((same.gl_length - 13f64.sqrt()).abs() < 0.2, "{same:?}");
        assert!(near(same.gl_mean, [3.0, 2.0]) && same.ours_mean == same.gl_mean, "{same:?}");
        assert_eq!((same.x_flipped, same.y_flipped), (0, 0));
        // A patch across the region's edge fits nowhere and is not read; the
        // tenth allowed below is for a chance fit there.
        let flipped_picture = pushed(&base, width, region, [3, -2]);
        let flipped = push_comparison(&gl_on, &base, &flipped_picture, &base, width);
        assert!(flipped.read > 20, "pushes read at {} pixels", flipped.read);
        assert!(flipped.y_flipped * 10 >= flipped.read * 9, "{flipped:?}");
        assert!(flipped.same * 10 <= flipped.read && flipped.x_flipped * 10 <= flipped.read, "{flipped:?}");
        assert!(near(flipped.ours_mean, [3.0, -2.0]) && near(flipped.gl_mean, [3.0, 2.0]), "{flipped:?}");
    }

    /// The particle stage (which draws the volumes, strips and leaves among
    /// the particles) into the frame, before the composite, as the featured
    /// frame places it, unless it has one.
    pub fn with_particle_stage(desc: &mut FrameDesc) {
        use crate::effects::effects::particle_stage;
        use crate::render::render_stages::TargetRef;
        if desc.stages.iter().any(|stage| stage.name == "particles") {
            return;
        }
        let at = desc
            .stages
            .iter()
            .position(|stage| stage.name == "camo bloom source" || crate::render::views::object_view::features::is_bloom_stage(stage.name) || stage.name == "composite")
            .unwrap_or(desc.stages.len());
        desc.stages.insert(at, particle_stage(TargetRef::Hdr, TargetRef::Depth));
    }
}

/// The volume gate: the Sentinel constructor's `running` effect (a light
/// volume, a beam and an eye flare; only the volume kept) and the Master
/// Chief's flashlight, each effect's scale forced on.
///
/// The constructor's volume is the `running` effect's `light` event, which
/// waits out a delay of 10..40 s and then runs 3..5 s (the beam's `scan`
/// event: the same delay, 1..3 s; the effect runs its events in parallel).
/// The game rolls each event's delay and duration from the effect's seed
/// (`effect_start_event`, MCC halo3.dll 0x1803063E0; FX-AUDIT batch 3,
/// `effects::rolls`), so the two events no longer share the bounds'
/// middles. With the preview's seed for this effect the volume runs from
/// about 18.5 to 22.5 s and the beam from 29.5 to 31.5 s (a GL `shot`
/// sweep in half-second steps, H3-GATES); the old still at 26 s, inside
/// both middles (25 to 29 s), now falls between them and drew nothing in
/// either renderer. The case is a still at 20.5 s, the middle of the
/// volume's run.
///
/// The Master Chief's flashlight covered under 2% of the fitted picture
/// (the off control matched 98.06%), so both pictures look at the volumes
/// themselves (`volume_aim`), from the Chief's right (yaw 0: the beam
/// runs across the picture, not into it, and the Chief stands beside it,
/// not between it and the eye).
#[cfg(all(test, target_os = "macos"))]
mod gate {
    use super::sprite_gate::{Attached, SpriteCase, run_sprite_cases, with_particle_stage};
    use super::*;
    use blam_tags::game::GameId;

    fn volume_scales(frame: &ModelGpuFrame) -> Vec<String> {
        frame.preview.gen3.light_volumes.iter().map(|at| at.scale_name().to_owned()).filter(|name| !name.is_empty()).collect()
    }

    /// How much of the picture's half height the volumes' reach takes.
    const VOLUME_SHARE: f32 = 0.8;

    /// Where the volume shots look: the middle of every shown volume's
    /// profile corners at the frame's time (as [`Halo3ObjectVolumes::bake`]
    /// makes them, from the loaded camera), zoomed so the farthest corner
    /// from it is [`VOLUME_SHARE`] of the half height (at scale 1 the fit
    /// shows `1 / clip_scale[1]` either side of the focus vertically).
    fn volume_aim(frame: &ModelGpuFrame) -> Option<([f32; 3], f32)> {
        let view = camera_view_frame(&frame.camera);
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let mut places: Vec<[f32; 3]> = Vec::new();
        for (index, at) in frame.preview.gen3.light_volumes.iter().enumerate() {
            if !frame.shown.is(GEN3_LIGHT_VOLUMES, index) || at.bitmap().is_none() {
                continue;
            }
            let values = frame.function_values_of_object(at.object);
            for quad in at.quads(values, bones, &view, frame.time, 0.0, 0.0) {
                places.extend(quad.corners.iter().map(|corner| [corner[0], corner[1], corner[2]]));
            }
        }
        if places.is_empty() {
            return None;
        }
        let count = places.len() as f32;
        let middle: [f32; 3] = std::array::from_fn(|axis| places.iter().map(|place| place[axis]).sum::<f32>() / count);
        let reach = places.iter().map(|place| (0..3).map(|axis| (place[axis] - middle[axis]).powi(2)).sum::<f32>().sqrt()).fold(0.0f32, f32::max);
        (reach > 0.0).then(|| (middle, VOLUME_SHARE / (frame.camera.clip_scale[1] * reach)))
    }

    fn attach(built: &mut crate::render::views::object_view::Halo3ObjectScene, frame: &ModelGpuFrame) -> Result<Attached, String> {
        let volumes = Arc::new(Halo3ObjectVolumes::attach(frame, &mut built.scene));
        let mut notes = volumes.notes.clone();
        notes.push(format!("{} of {} light volumes attached", volumes.materials.len(), frame.preview.gen3.light_volumes.len()));
        let (baked, counted) = (Arc::clone(&volumes), Arc::clone(&volumes));
        Ok(Attached {
            instances: volumes.visible(),
            bake: Box::new(move |frame: &ModelGpuFrame| baked.bake(frame)),
            stages: Box::new(with_particle_stage),
            off_stages: None,
            drawn: Box::new(move || counted.counts().1),
            between: None,
            notes,
        })
    }

    #[test]
    fn halo3_object_light_volumes_match_the_gl_preview() {
        run_sprite_cases(
            "halo3_object_light_volumes_match_the_gl_preview",
            GameId::Halo3,
            &[
                SpriteCase {
                    model: "objects\\levels\\multi\\s3d_edge\\sentinel_edge\\sentinel_constructor_edge",
                    kind: "creature",
                    keep: &["gen3.light_volumes"],
                    force: volume_scales,
                    time: 20.5,
                    yaw: 0.6,
                    aim: None,
                },
                SpriteCase {
                    model: "objects\\characters\\masterchief\\masterchief",
                    kind: "biped",
                    keep: &["gen3.light_volumes"],
                    force: volume_scales,
                    time: 0.0,
                    yaw: 0.0,
                    aim: Some(volume_aim),
                },
            ],
            &attach,
        );
    }
}
