//! Halo 2's light volumes and liquids on a level's objects (H2-FX-AUDIT).
//!
//! An object's `light_volume` (`MGS2`) and `liquid` (`tdtl`) attachments,
//! and the `MGS2`/`tdtl` parts of the effects it starts, are no particles:
//! `effect_generate_part` (MCC halo2_mcc_tool 0x7CEB90) returns on both, and
//! the render submit (0x7CE6E0, `render_submit_special_model_groups`) draws
//! them at their markers each frame (0x8E19B0, 0xAFA870), as the object
//! preview does (`games::halo2::object_sprites`); object antennas
//! (`draw_antennas`) draw the same way. A level drew only the
//! particle systems, so the census's 90 placements of light volumes at rest
//! (the 01b/03a capital ships' engines, 06a's sentinel conduits, phantoms'
//! antigrav) were missing.
//!
//! - **What.** Each created object's volumes and liquids as its object
//!   preview reads them (`h2.light_volumes`, `h2.liquids`), at its
//!   placement, in its model's rest pose (the skinning rows the level's
//!   flares read), valued by the object's functions at rest
//!   (`H2ObjectState::values`) as its flares are.
//! - **Quads.** Worked on the CPU per view as the object view works them
//!   (`H2LightVolume::quads`, `H2LiquidAt::quads`): the view taken into the
//!   object's space, the quads built there and their corners carried to the
//!   world.
//! - **Drawing.** Through the particle program with a plain look of the
//!   quad's map: a volume additive when `fuzzy`, else premultiplied; a
//!   liquid premultiplied (`gen3_set_blend`, the object view's looks). One
//!   part each, tagged `PARTICLES`, in its object's cluster, sorting from
//!   its object's origin.
//! - **Fog.** None, as the game: `rasterizer_light_volumes.cpp` and
//!   `rasterizer_liquid.cpp` draw through the widget path
//!   (`rasterizer_dx11_widgets.cpp` `sub_B35090`: vertex shader 10, pixel
//!   shader 39, no fog constants set).
//! - **Clock.** The quads are worked at the still's moment, and at the
//!   level's clock once it runs ([`LevelSpriteFeed::advance_to`],
//!   `advance_level`).

use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::objects::antennas::Antenna;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::bitmaps::bitmap_images::ImageTexels;
use blam_sim::render::render_quads::AntennaQuad;
use blam_sim::objects::object_functions::FunctionValues;
use blam_tags::render_method::AlphaBlendMode;
use blam_sim::effects::light_volumes_halo2::H2LightVolume;
use blam_sim::objects::lights_halo2::AttachmentDraw;
use blam_sim::effects::liquid_halo2::H2LiquidAt;
use blam_sim::effects::liquid_halo2::LiquidScratch;
use blam_sim::render::render_view::View;
use crate::effects::effects::add_effect_part;
use crate::effects::effects::placeholder_mesh;
use crate::effects::particle_emitter_material::CornerFeed;
use crate::effects::particle_emitter_material::MaterialFeed;
use crate::effects::particle_emitter_material::ParticleMaterial;
use crate::effects::effect_scenery_halo1::ce_world_corners;
use crate::effects::effect_scenery_halo1::local_frame;
use crate::effects::particle_emitter::pack_corners;
use blam_sim::render::render_view::view_frame_of;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::transform_point;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_scene::Scene;
use blam_sim::effects::particles::ParticleCorner;
use blam_sim::effects::particles::SpriteShader;

/// Where a part's corners reach: anywhere (no bounds to cull by).
const REACH: f32 = 1.0e5;

/// The corners a part holds: a volume's sprites (`sprites[256]`) or a
/// liquid arc's, two triangles each.
const CORNERS: u32 = 256 * 6;

/// What a placed object's sprites are worked from.
pub struct LevelSpriteSource {
    /// The object, by its `Level::objects` index.
    pub object: u32,
    /// The object's space to the world.
    pub to_world: [f32; 12],
    /// Its function values at rest (its flares' and lights'), if it has
    /// functions.
    pub values: Option<Arc<FunctionValues>>,
    /// Its four change colours at rest.
    pub change_colors: [[f32; 3]; 4],
    /// Its model's rest-pose skinning rows.
    pub rows: Option<Arc<[[f32; 4]]>>,
    /// The level's clock the quads are worked at.
    pub time: f32,
    /// The object's cluster, which its parts join.
    pub cluster: Option<(u8, u16)>,
}

/// One drawn part: a volume (its index in its tag), a liquid's arc, or an
/// antenna widget.
pub enum LevelSprite {
    Volume { source: Arc<LevelSpriteSource>, at: H2LightVolume, volume: usize },
    Liquid { source: Arc<LevelSpriteSource>, at: H2LiquidAt, arc: usize },
    Antenna { source: Arc<LevelSpriteSource>, antenna: Antenna },
}

impl LevelSprite {
    fn source(&self) -> &LevelSpriteSource {
        match self {
            Self::Volume { source, .. } | Self::Liquid { source, .. } | Self::Antenna { source, .. } => source,
        }
    }

    /// Its map and blend, the object view's (module doc); none without a map
    /// (`draw_volume`: nothing drawn).
    fn look(&self) -> Option<(Arc<Image>, AlphaBlendMode)> {
        match self {
            Self::Volume { at, volume, .. } => {
                let volume = at.volumes().get(*volume)?;
                Some((volume.bitmap()?.clone(), if volume.fuzzy() { AlphaBlendMode::Additive } else { AlphaBlendMode::PreMultipliedAlpha }))
            }
            Self::Liquid { at, arc, .. } => Some((at.arcs().get(*arc)?.bitmap()?.clone(), AlphaBlendMode::PreMultipliedAlpha)),
            // `draw_antennas`: `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` (Halo 2's
            // antennas have no spring).
            Self::Antenna { antenna, .. } => Some((Arc::clone(&antenna.image), AlphaBlendMode::AlphaBlend)),
        }
    }

    /// Its quads seen from `view` (in the object's space), at `time`
    /// (the source's still moment when none).
    fn quads(&self, view: &View, time: Option<f32>) -> Vec<AntennaQuad> {
        let source = self.source();
        let time = time.unwrap_or(source.time);
        let local = local_frame(&source.to_world, &view_frame_of(view));
        let values = source.values.as_deref();
        let bones = source.rows.as_deref();
        match self {
            Self::Volume { at, volume, .. } => {
                let Some(volume) = at.volumes().get(*volume) else { return Vec::new() };
                let draw = AttachmentDraw { values, change_colors: &source.change_colors, bones, view: &local, time, onset: 0.0 };
                let mut quads = Vec::new();
                at.quads(volume, draw, &mut quads);
                quads
            }
            Self::Liquid { at, arc, .. } => {
                let Some(arc) = at.arcs().get(*arc) else { return Vec::new() };
                let mut scratch = LiquidScratch::default();
                at.quads(arc, values, bones, &local, time, &mut scratch);
                std::mem::take(&mut scratch.quads)
            }
            // At rest: no tip (no spring in Halo 2).
            Self::Antenna { antenna, .. } => antenna.quads(bones, &local, None),
        }
    }

    /// Its triangles seen from `view` at `time`, in the world.
    fn corners(&self, view: &View, time: Option<f32>) -> Vec<ParticleCorner> {
        let to_world = self.source().to_world;
        self.quads(view, time).iter().flat_map(|quad| ce_world_corners(quad.corners, quad.color, &to_world, [0.0, 0.0, 1.0])).collect()
    }
}

#[derive(Default)]
struct FeedState {
    view: Option<View>,
    /// The level's live clock (`advance_level`), in place of each part's
    /// still moment once it runs.
    time: Option<f32>,
    parts: Vec<StorageData>,
    drawn: Vec<usize>,
}

/// The parts' corners for the views they are drawn from.
pub struct LevelSpriteFeed {
    parts: Vec<LevelSprite>,
    state: Mutex<FeedState>,
}

impl LevelSpriteFeed {
    fn lock(&self) -> std::sync::MutexGuard<'_, FeedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn refresh(&self, state: &mut FeedState, view: &View) {
        let same = state.view.as_ref().is_some_and(|last| View { size: [0, 0], ..*last } == View { size: [0, 0], ..*view });
        if same {
            return;
        }
        let built: Vec<Vec<ParticleCorner>> = self.parts.iter().map(|part| part.corners(view, state.time)).collect();
        state.drawn = built.iter().map(Vec::len).collect();
        state.parts = built.iter().map(|corners| StorageData::new(Arc::from(pack_corners(corners)))).collect();
        state.view = Some(*view);
    }

    /// Draw at the level's live clock `time` (`advance_level`), dropping
    /// the corners kept for another moment: an effect part's volume fades
    /// over its event, a liquid's noise moves.
    pub fn advance_to(&self, time: f32) {
        let mut state = self.lock();
        if state.time != Some(time) {
            state.time = Some(time);
            state.view = None;
        }
    }

    /// Each part's object's origin in the world, in part order.
    #[cfg(any(test, feature = "test-support"))]
    pub fn origins(&self) -> Vec<[f32; 3]> {
        self.parts.iter().map(|part| transform_point(&part.source().to_world, [0.0; 3])).collect()
    }

    /// Each part's corners seen from `view` (worked now, for tests).
    #[cfg(any(test, feature = "test-support"))]
    pub fn corners_from(&self, view: &View) -> Vec<Vec<ParticleCorner>> {
        self.parts.iter().map(|part| part.corners(view, None)).collect()
    }
}

impl CornerFeed for LevelSpriteFeed {
    fn corners(&self, part: usize, view: &View) -> StorageData {
        let mut state = self.lock();
        self.refresh(&mut state, view);
        state.parts.get(part).cloned().unwrap_or_else(|| StorageData::new(Arc::from(Vec::new())))
    }
}

/// A level's light volumes and liquids in its scene (module doc).
pub struct Halo2LevelSprites {
    pub feed: Arc<LevelSpriteFeed>,
    /// Each part's scene instance, in part order.
    pub instances: Vec<u32>,
    /// Volumes and liquid arcs drawn.
    pub volumes: usize,
    pub liquids: usize,
    pub antennas: usize,
}

impl Halo2LevelSprites {
    /// Every volume and liquid arc of `sources` (each with the object's
    /// volumes and liquids) that has a map, as its own part of `scene`;
    /// none when none draws.
    #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
    pub fn attach(sources: Vec<(Arc<LevelSpriteSource>, Vec<H2LightVolume>, Vec<H2LiquidAt>, Vec<Antenna>)>, scene: &mut Scene) -> Option<Self> {
        let mut parts = Vec::new();
        for (source, volumes, liquids, antennas) in sources {
            for antenna in antennas {
                parts.push(LevelSprite::Antenna { source: Arc::clone(&source), antenna });
            }
            for at in volumes {
                for volume in 0..at.volumes().len() {
                    parts.push(LevelSprite::Volume { source: Arc::clone(&source), at: at.clone(), volume });
                }
            }
            for at in liquids {
                for arc in 0..at.arcs().len() {
                    parts.push(LevelSprite::Liquid { source: Arc::clone(&source), at: at.clone(), arc });
                }
            }
        }
        let mut kept = Vec::new();
        let mut looks = Vec::new();
        for part in parts {
            let Some((map, blend)) = part.look() else { continue };
            let mut look = SpriteShader::plain(blend);
            // Halo 2's maps are sampled as stored (no sRGB curve).
            look.base_map = Some((map, ImageTexels::Linear, None));
            looks.push(Arc::new(look));
            kept.push(part);
        }
        if kept.is_empty() {
            return None;
        }
        let volumes = kept.iter().filter(|part| matches!(part, LevelSprite::Volume { .. })).count();
        let antennas = kept.iter().filter(|part| matches!(part, LevelSprite::Antenna { .. })).count();
        let liquids = kept.len() - volumes - antennas;
        let feed = Arc::new(LevelSpriteFeed { parts: kept, state: Mutex::new(FeedState::default()) });
        let mut instances = Vec::with_capacity(looks.len());
        for (part, (look, source)) in looks.into_iter().zip(feed.parts.iter().map(LevelSprite::source)).enumerate() {
            // No depth copy in Halo 2's frame: no soft fade.
            let material = ParticleMaterial::new(look, [[0.0; 4]; 10], 0.0, None, MaterialFeed { feed: feed.clone(), part, sort_offset: 0.0 });
            let id = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: Arc::new(material) });
            let origin = transform_point(&source.to_world, [0.0; 3]);
            let mesh = placeholder_mesh(CORNERS, id, origin, Aabb { min: [-REACH; 3], max: [REACH; 3] });
            instances.push(add_effect_part(scene, mesh, source.cluster, Some(source.object)));
        }
        Some(Self { feed, instances, volumes, liquids, antennas })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use blam_sim::bitmaps::bitmap_texels::TextureImage;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    /// An antenna on each of objects 0 and 1, attached to `scene`: their
    /// draws, in that order.
    pub(crate) fn sprites_of_objects(scene: &mut Scene) -> Vec<u32> {
        let image = TextureImage { rgba: Arc::new(vec![255; 4].into()), width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0; 2] };
        let antenna = Antenna {
            node: 0,
            position: [0.0; 3],
            forward: [0.0, 0.0, 1.0],
            vertices: Vec::new(),
            curve: None,
            spring: None,
            only_under: None,
            gen3_bitmap: None,
            image: Arc::new(Image::Flat(image)),
        };
        let source = |object| {
            let source = LevelSpriteSource { object, to_world: IDENTITY_TRANSFORM, values: None, change_colors: [[1.0; 3]; 4], rows: None, time: 0.0, cluster: None };
            (Arc::new(source), Vec::new(), Vec::new(), vec![antenna.clone()])
        };
        Halo2LevelSprites::attach(vec![source(0), source(1)], scene).expect("antennas with maps draw").instances
    }
}
