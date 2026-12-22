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
//! [`EffectSceneryLoader`]: crate::effects::effect_scenery::EffectSceneryLoader

use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::objects::object_functions::live::EffectValues;
use blam_sim::effects::strips::Gen3StripAt;
use blam_sim::effects::strips::Gen3StripField;
use blam_sim::effects::strips::StripKind;
use blam_tags::math::matrix_math::{compose, frame};
use blam_sim::effects::effects::projectiles::{Flight, ProjectilePartAt, contrail_along};
use blam_sim::effects::particles::PRE_ROLL;
use crate::effects::particle_system::fog_corner;
use blam_tags::math::real_math::unit_or_unchanged as normalize;
use blam_tags::math::matrix_math::transform_vector;
use blam_sim::effects::particles::ParticleDraw;
use blam_sim::effects::particles::particle_exposure;
use blam_sim::effects::light_volumes::Gen3LightVolumeAt;
use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;
use blam_tags::render_method::AlphaBlendMode;
use blam_sim::render::render_view::View;
use crate::effects::effects::add_effect_part;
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
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::transform_point;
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
    pub values: Option<EffectValues>,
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
            let Some((values, onset)) = self.run(time) else { return Vec::new() };
            return self.corners_on(&self.to_world, (values.as_deref(), onset), view, atmosphere, exposure, time);
        };
        // Its effect is made with the projectile, so its events run from
        // the flight's start.
        let alive = flights.alive_at(time);
        alive.iter().flat_map(|(fired, to_world)| self.corners_on(to_world, (None, *fired), view, atmosphere, exposure, time)).collect()
    }

    /// What its effect reads at `time` and when it began; none while it is
    /// stopped ([`EffectValues::run`]).
    pub fn run(&self, time: f32) -> Option<(Option<Arc<FunctionValues>>, f32)> {
        EffectValues::run(self.values.as_ref(), self.at.scale_name(), time)
    }

    /// [`Self::corners`] placed by `to_world`, its effect begun at `onset`
    /// and reading `values`.
    fn corners_on(&self, to_world: &[f32; 12], (values, onset): (Option<&FunctionValues>, f32), view: &View, atmosphere: Option<&AtmosphereConstants>, exposure: [f32; 2], time: f32) -> Vec<ParticleCorner> {
        let world = view_frame_of(view);
        let local = local_frame(to_world, &world);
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
                    add[k] = if self.at.blend() == AlphaBlendMode::Multiply { 0.0 } else { inscatter[k] * exposure[0] };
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
    pub values: Option<EffectValues>,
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

    /// What its effect reads at `time` and when it began; none while it is
    /// stopped ([`EffectValues::run`]).
    pub fn run(&self, time: f32) -> Option<(Option<Arc<FunctionValues>>, f32)> {
        EffectValues::run(self.values.as_ref(), self.strip.scale_name(), time)
    }

    /// Its triangles seen from `view`, at `exposure` and fogged through
    /// `atmosphere` where its look's `fog` is on (module doc).
    #[allow(clippy::needless_range_loop, reason = "the index reads parallel arrays")]
    pub fn corners(&self, view: &View, atmosphere: Option<&AtmosphereConstants>, exposure: [f32; 2], time: f32) -> Vec<ParticleCorner> {
        let world = view_frame_of(view);
        let local = local_frame(&self.to_world, &world);
        let Some((values, onset)) = self.run(time) else { return Vec::new() };
        let draw = ParticleDraw { values: values.as_deref(), bones: None, view: &local, lighting: &self.lighting, time, onset, stops: 0.0, diffuse: [0.0; 3] };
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
pub fn strip_exposure_scale(blend: AlphaBlendMode, [exposure, illum]: [f32; 2]) -> f32 {
    if blend == AlphaBlendMode::Multiply {
        return 1.0;
    }
    let fixed = particle_exposure(blend, true, false, 0.0);
    let wanted = if matches!(blend, AlphaBlendMode::Additive | AlphaBlendMode::AddSrcTimesSrcAlpha) { illum } else { exposure };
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
pub fn volume_exposure_scale(blend: AlphaBlendMode, [_, illum]: [f32; 2]) -> f32 {
    if blend == AlphaBlendMode::Multiply { 1.0 / H3_RENDER_EXPOSURE } else { illum / H3_RENDER_EXPOSURE }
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
    /// Each of `parts` (with its object's `Level::objects` index) that draws
    /// as its own part of `scene`: a volume with a map, a beam; its soft
    /// fade reading `depth` (a volume's look has no depth fade); none when
    /// none draws.
    pub fn attach(parts: Vec<(usize, LevelPart)>, scene: &mut Scene, depth: Option<TargetRef>) -> Option<Self> {
        let mut notes = Vec::new();
        let mut kept = Vec::new();
        let mut owners = Vec::new();
        let mut looks = Vec::new();
        let mut offsets = Vec::new();
        for (object, part) in parts {
            let volume = match part {
                LevelPart::Beam(beam) => {
                    // `add_element` takes the look's sort bias off its view depth.
                    offsets.push(-beam.strip.sort_bias());
                    looks.push(Arc::clone(beam.strip.shader_shared()));
                    owners.push(object as u32);
                    kept.push(LevelPart::Beam(beam));
                    continue;
                }
                LevelPart::Contrail(contrail) => {
                    offsets.push(-contrail.strip.sort_bias());
                    looks.push(Arc::clone(contrail.strip.shader_shared()));
                    owners.push(object as u32);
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
            owners.push(object as u32);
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
            instances.push(add_effect_part(scene, mesh, None, owners.get(part).copied()));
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
        assert!((volume_exposure_scale(AlphaBlendMode::AddSrcTimesSrcAlpha, fixed) - 1.0).abs() < 1e-6, "control: the preview's own");
        assert!((volume_exposure_scale(AlphaBlendMode::AddSrcTimesSrcAlpha, [0.1, 1.8]) * H3_RENDER_EXPOSURE - 1.8).abs() < 1e-5, "illum, not v_exposure.x");
        assert!((volume_exposure_scale(AlphaBlendMode::Multiply, [0.1, 1.8]) * H3_RENDER_EXPOSURE - 1.0).abs() < 1e-6, "a multiply takes no exposure");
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
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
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
pub fn volume_records(quads: &[blam_sim::render::render_quads::AntennaQuad], image: &Arc<blam_sim::bitmaps::bitmap_images::Image>, blend: AlphaBlendMode) -> Vec<u8> {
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
        Some(PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: placeholder_layout().id(), interface: None, state: self.state.clone() })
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
    pub materials: Vec<(usize, Arc<Halo3VolumeMaterial>)>,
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
    #[cfg(any(test, feature = "test-support"))]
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
        let bytes = volume_records(&[quad, quad], &image(), AlphaBlendMode::Additive);
        assert_eq!(bytes.len(), 2 * 6 * RECORD_FLOATS * 4);
        let first: Vec<f32> = bytes.chunks(4).take(RECORD_FLOATS).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        assert_eq!(first[3], 0.0, "a plain quad, not a flare");
        assert_eq!(&first[8..12], &[0.5, 0.25, 1.0, 0.75]);
        let many = vec![quad; QUADS_PER_SLOT + 3];
        assert_eq!(volume_records(&many, &image(), AlphaBlendMode::Additive).len(), QUADS_PER_SLOT * 6 * RECORD_FLOATS * 4);
    }

    /// The layers map as the particle materials map them.
    #[test]
    fn layers_follow_the_particles() {
        assert_eq!(sort_layer_of(GlobalSortLayer::PrePass), SortLayer::PRE);
        assert_eq!(sort_layer_of(GlobalSortLayer::PostPass), SortLayer::POST);
        assert_eq!(sort_layer_of(GlobalSortLayer::Normal), SortLayer::NORMAL);
    }
}
