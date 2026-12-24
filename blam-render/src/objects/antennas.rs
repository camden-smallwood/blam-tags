//! What thin things objects carry are drawn with: the antennas of every game
//! (Halo CE 0x734C50, Halo 2 0xA5FE70, Halo 3 0x1409FC200, ODST 0x140AB05C0,
//! Reach 0x141191B50, Halo 4 0x14133D330) and Halo CE's glows, light volumes and
//! lightning, which 0x4A8EB0 hangs on an object and 0x5E72C0 draws with it, a
//! model or not. A child's are drawn like those of its parent (Halo 2 0x8210B0).
//!
//! The effect world moves them and gives quads that face the view
//! ([`AntennaWorld`](blam_sim::objects::antennas::AntennaWorld),
//! [`ClassicEffectWorld`](blam_sim::effects::classic_effects::ClassicEffectWorld)).
//! The feeds here turn those into the records and sorted draws of an
//! [`EffectLayer`], the same for a level and for the preview of one object.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::classic_effects::{CeSprite, CeSpriteLook};
use blam_sim::effects::effect_world::PartLocation;
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::objects::object_distances::DistanceScales;
use blam_sim::objects::widgets_halo1::WidgetDefinition;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::tag_files::tag_options_halo1::FadeMode;
use blam_tags::bitmap::{BitmapHeader, PastEnd};
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, dot, length, minus, nonzero_unit};
use blam_tags::render_method::AlphaBlendMode;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_feed::{
    CornerRecord, DefinitionId, EffectDraw, EffectFeed, EffectLayer, EffectMaterial, EffectRecords, EffectView, FeedPart, RecordKind,
};
use crate::main::preview_load::LoadCx;
use crate::rasterizer::{Filter, SamplerState};
use crate::render::render_object_layer::{is_gone, object_throttle};
use crate::render::render_quad_batches::{QuadLook, QuadSource};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render_methods::render_method_submit::{MaterialSort, SortLayer};

// ------------------------------------------------------------------- at load

/// The materials of everything of this kind that the objects of a world carry,
/// and what feeds them. `None`: they carry nothing of it.
pub fn antenna_layer(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Option<EffectLayer> {
    // Those on a marker of a permutation not drawn now too: they show once it
    // is picked.
    let hangable = cx.carried.hung.hangable();
    let antennas: Vec<_> = cx.carried.antennas.iter().map(|antenna| &antenna.definition).chain(&hangable.antennas).collect();
    let widgets: Vec<_> = cx.carried.widgets.iter().map(|widget| &widget.definition).chain(&hangable.widgets).collect();
    if antennas.is_empty() && widgets.is_empty() {
        return None;
    }
    let game = cx.game?;
    let mut looks = Vec::new();
    let mut feeds: Vec<Box<dyn EffectFeed>> = Vec::new();

    let mut pictures = Pictures::new(cx);
    for definition in antennas {
        let Some(bitmap) = &definition.bitmap else { continue };
        let (look, sampler) = antenna_look(game);
        pictures.add(cx, DefinitionId::of(definition), bitmap, look, sampler, &mut looks);
    }
    if !pictures.looks.is_empty() {
        feeds.push(Box::new(AntennaFeed { pictures, sorts_by_image: sorts_by_image(game), throttle: object_throttle(cx) }));
    }

    let mut pictures = Pictures::new(cx);
    for widget in widgets {
        let (look, quads) = match &**widget {
            // `glow_render` draws through `global_shader_effect_additive`.
            WidgetDefinition::Glow(glow) => (&glow.look, sprite_look(&glow.look)),
            WidgetDefinition::Lightning(lightning) => (&lightning.look, sprite_look(&lightning.look)),
            // `rasterizer_widget_begin(5, 1)`: color times map, added by its alpha.
            WidgetDefinition::LightVolume(volume) => (&volume.look, QuadLook::Halo1Plain { additive: true }),
        };
        pictures.add(cx, DefinitionId::of(look), &look.bitmap, quads, sprite_sampler(look), &mut looks);
    }
    if !pictures.looks.is_empty() {
        feeds.push(Box::new(WidgetFeed { pictures }));
    }

    (!feeds.is_empty()).then(|| EffectLayer::new(sink, feeds, looks))
}

/// Halo CE submits the sprites of an antenna image by image, each sorted at the
/// middle of its own (`antenna_render_proper`). The later games add one element,
/// at the marker (Halo 4 0x14133C980).
fn sorts_by_image(game: GameId) -> bool {
    match game {
        GameId::HaloCe => true,
        GameId::Halo2
        | GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5 => false,
    }
}

/// How the sprites of an antenna blend and sample. Halo CE and Halo 2 write the
/// color alone; the blend states of the later games write alpha too. Reach's
/// `draw_textured_transparent_quad` sets address mode 1 and filter mode 2 itself.
fn antenna_look(game: GameId) -> (QuadLook, SamplerState) {
    let later = |filter| (QuadLook::Widget(AlphaBlendMode::AlphaBlend), SamplerState { filter, ..SamplerState::bilinear_clamp() });
    match game {
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 => (QuadLook::Antenna, SamplerState::wrap()),
        GameId::Halo3 | GameId::Halo3Odst => later(Filter::Bilinear),
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => later(Filter::Trilinear),
    }
}

/// Halo CE's `effect` shader as a glow or a lightning uses it. Neither tag names
/// a second map.
fn sprite_look(look: &CeSpriteLook) -> QuadLook {
    QuadLook::Halo1 { blend: look.blend, nonlinear_tint: look.nonlinear_tint, second: None, fades: look.fades, writes_depth: false }
}

fn sprite_sampler(look: &CeSpriteLook) -> SamplerState {
    let address = if look.clamp { wgpu::AddressMode::ClampToEdge } else { wgpu::AddressMode::Repeat };
    let filter = if look.point_sampled { Filter::Point } else { Filter::Trilinear };
    SamplerState { address: [address; 3], filter, ..SamplerState::wrap() }
}

/// The bitmaps that a feed draws with, to turn the image number of a quad into
/// the material made for it.
struct Pictures {
    looks: Vec<(DefinitionId, Arc<BitmapHeader>)>,
    past_end: PastEnd,
}

impl Pictures {
    fn new(cx: &LoadCx<'_>) -> Self {
        Self { looks: Vec::new(), past_end: cx.tags.rules().bitmaps.past_end }
    }

    /// Lists a material for every image of `bitmap`, in the order of their
    /// numbers. A look comes in once. One without a bitmap draws nothing.
    fn add(
        &mut self,
        cx: &LoadCx<'_>,
        look: DefinitionId,
        bitmap: &TagReference,
        quads: QuadLook,
        sampler: SamplerState,
        out: &mut Vec<(DefinitionId, EffectMaterial)>,
    ) {
        if self.looks.iter().any(|(known, _)| *known == look) {
            return;
        }
        let Ok(build) = cx.materials() else { return };
        let Some(header) = cx.tags.noted(cx.tags.runtime::<BitmapHeader>(bitmap, &())) else { return };
        let Some(key) = cx.tags.noted(cx.tags.key(bitmap)) else { return };
        let bitmap = BitmapUse::Tag(key);
        let mut materials = Vec::with_capacity(header.images.len());
        // A quad has 16 bits for the number.
        for image in (0..=u16::MAX).take(header.images.len()) {
            let Some(texture) = build.textures.get(cx.tags, &bitmap, u32::from(image), TextureKind::D2, sampler) else { return };
            cx.sink.texture(&texture, TextureKind::D2);
            materials.push((look.clone(), EffectMaterial::Quads(Arc::new(QuadSource { look: quads, image: texture, second: None }))));
        }
        out.extend(materials);
        self.looks.push((look, header));
    }

    /// Which of the look's materials an image number of its quads means: a
    /// stored -1 is 65,535, and what is past the end goes by the game's rule
    /// ([`BitmapHeader::image`]). `None`: nothing is drawn.
    fn element(&self, look: &DefinitionId, number: u16) -> Option<u16> {
        let (_, header) = self.looks.iter().find(|(known, _)| known == look)?;
        let (image, _) = header.image(u32::from(number), self.past_end)?;
        u16::try_from(image).ok()
    }
}

// -------------------------------------------------------------- in every view

/// The antennas of every game.
pub struct AntennaFeed {
    pictures: Pictures,
    sorts_by_image: bool,
    /// The level's scale of object distances.
    throttle: DistanceScales,
}

impl EffectFeed for AntennaFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let antennas = &view.sim.effects.antennas;
        let mut quads = Vec::new();
        for part in antennas.parts() {
            if part.now.object.is_some_and(|object| is_gone(view.objects, object, view.view, self.throttle)) {
                continue;
            }
            let frame = &part.now.frame;
            let asked = FeedPart {
                key: part.key,
                location: part.location,
                object: part.now.object,
                look: DefinitionId::of(part.definition),
                element: 0,
                bounds: Some(part.bounds),
                layer: SortLayer::NORMAL,
                center: [frame[9], frame[10], frame[11]],
                offset: 0.0,
                bias: SortBias::default(),
            };
            if !seen(&asked) {
                continue;
            }
            quads.clear();
            antennas.quads(part.key, view.view, &mut quads);
            if self.sorts_by_image {
                // Stable: the images in the order the antenna first uses them,
                // the sprites of each from the marker outward.
                let mut images: Vec<u16> = Vec::new();
                for quad in &quads {
                    if !images.contains(&quad.image) {
                        images.push(quad.image);
                    }
                }
                quads.sort_by_key(|quad| images.iter().position(|image| *image == quad.image));
            }
            for run in quads.chunk_by(|a, b| a.image == b.image) {
                let Some(element) = run.first().and_then(|quad| self.pictures.element(&asked.look, quad.image)) else { continue };
                let center = if self.sorts_by_image {
                    middle(run.iter().flat_map(|quad| quad.corners.map(|(place, _)| place)))
                } else {
                    asked.center
                };
                let part = FeedPart { element, center, look: asked.look.clone(), ..asked };
                let corners = run.iter().flat_map(|quad| quad.corners.map(|(place, uv)| corner(place, uv, quad.color, 1.0)));
                draw(view, &part, corners, out);
            }
        }
    }
}

/// Halo CE's glows, light volumes and lightning.
pub struct WidgetFeed {
    pictures: Pictures,
}

impl EffectFeed for WidgetFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let mut sprites: Vec<CeSprite> = Vec::new();
        view.sim.effects.classic.widget_quads(view.view, &mut sprites);
        for sprites in sprites.chunk_by(|a, b| a.key == b.key) {
            let Some(first) = sprites.first() else { continue };
            let part = |of: &CeSprite, element: u16, bounds: BoundingSphere| FeedPart {
                key: of.key,
                location: PartLocation::known(of.cluster),
                object: of.object,
                look: DefinitionId::of(&of.look),
                element,
                bounds: Some(bounds),
                layer: SortLayer::NORMAL,
                center: of.center,
                offset: 0.0,
                bias: of.look.sort,
            };
            let bounds = around(sprites);
            if !seen(&part(first, 0, bounds)) {
                continue;
            }
            for run in sprites.chunk_by(|a, b| Arc::ptr_eq(&a.look, &b.look) && a.image == b.image) {
                let Some(first) = run.first() else { continue };
                let mut part = part(first, 0, bounds);
                let Some(element) = self.pictures.element(&part.look, first.image) else { continue };
                part.element = element;
                draw(view, &part, run.iter().flat_map(|sprite| sprite_corners(sprite, view.view.position)), out);
            }
        }
    }
}

/// `corners`, four a quad in the order left bottom, right bottom, left top,
/// right top, as one draw of `part`, sorted at its center.
fn draw(view: &EffectView<'_>, part: &FeedPart, corners: impl Iterator<Item = CornerRecord>, out: &mut EffectRecords) {
    let base = out.corners.len();
    out.corners.extend(corners);
    let count = out.corners.len() - base;
    if count == 0 {
        return;
    }
    let sort = MaterialSort { layer: part.layer, offset: part.offset + part.bias.offset() };
    out.draws.push(EffectDraw {
        look: part.look.clone(),
        element: part.element,
        kind: RecordKind::Corners,
        base: base as u32,
        count: count as u32,
        sort: Some(SortKey::new(view.view, &sort, 0, part.center)),
    });
}

fn sprite_corners(sprite: &CeSprite, eye: [f32; 3]) -> [CornerRecord; 4] {
    let place = middle(sprite.corners.iter().map(|&[x, y, z, _, _]| [x, y, z]));
    let share = facing_share(sprite.look.fades, sprite.normal, minus(place, eye));
    sprite.corners.map(|[x, y, z, u, v]| corner([x, y, z], [u, v], sprite.color, share))
}

fn corner(position: [f32; 3], uv: [f32; 2], color: [f32; 4], fade: f32) -> CornerRecord {
    CornerRecord { position, uv, color, fade, ..bytemuck::Zeroable::zeroed() }
}

/// What a `framebuffer fade mode` leaves of a sprite that lies across `normal`,
/// seen along `sight`. A sprite without a normal faces the camera and has none.
fn facing_share(fades: FadeMode, normal: [f32; 3], sight: [f32; 3]) -> f32 {
    let (Some(normal), Some(sight)) = (nonzero_unit(normal), nonzero_unit(sight)) else { return 1.0 };
    let facing = dot(normal, sight).abs().min(1.0);
    match fades {
        FadeMode::None => 1.0,
        FadeMode::WhenPerpendicular => facing,
        FadeMode::WhenParallel => 1.0 - facing,
    }
}

/// The mean of `places`, 0 without any.
fn middle(places: impl Iterator<Item = [f32; 3]>) -> [f32; 3] {
    let (sum, count) = places.fold(([0.0f32; 3], 0u32), |(sum, count), place| (std::array::from_fn(|axis| sum[axis] + place[axis]), count + 1));
    sum.map(|axis| axis / count.max(1) as f32)
}

/// A sphere around the corners of `sprites`.
fn around(sprites: &[CeSprite]) -> BoundingSphere {
    let places = || sprites.iter().flat_map(|sprite| sprite.corners.iter().map(|&[x, y, z, _, _]| [x, y, z]));
    let center = middle(places());
    BoundingSphere { center, radius: places().map(|place| length(minus(place, center))).fold(0.0, f32::max) }
}

#[cfg(test)]
mod tests {
    use blam_tags::bitmap::BitmapImageDef;

    use super::*;

    #[test]
    fn a_fade_mode_names_the_way_a_sprite_vanishes() {
        let (normal, along, across) = ([0.0, 0.0, 2.0], [0.0, 0.0, -9.0], [4.0, 0.0, 0.0]);
        let seen = |fades| [along, across].map(|sight| facing_share(fades, normal, sight));
        assert_eq!(seen(FadeMode::None), [1.0, 1.0]);
        assert_eq!(seen(FadeMode::WhenPerpendicular), [1.0, 0.0], "gone when it is seen from its edge");
        assert_eq!(seen(FadeMode::WhenParallel), [0.0, 1.0]);
        assert_eq!(facing_share(FadeMode::WhenPerpendicular, [0.0; 3], across), 1.0, "it faces the camera");
    }

    /// Halo CE and Halo 2 draw a dx9 antenna, color only; the later games
    /// blend it as `gen3_set_blend(AlphaBlend)`, Halo 3 and ODST bilinear,
    /// Reach, Halo 4 and Halo 2 Anniversary trilinear and clamped.
    #[test]
    fn an_antenna_blends_and_samples_by_its_game() {
        for game in [GameId::HaloCe, GameId::Halo2] {
            assert_eq!(antenna_look(game).0, QuadLook::Antenna, "{game}");
        }
        for (game, filter) in [
            (GameId::Halo3, Filter::Bilinear),
            (GameId::Halo3Odst, Filter::Bilinear),
            (GameId::HaloReach, Filter::Trilinear),
            (GameId::Halo4, Filter::Trilinear),
            (GameId::Halo2Amp, Filter::Trilinear),
        ] {
            let (look, sampler) = antenna_look(game);
            assert_eq!(look, QuadLook::Widget(AlphaBlendMode::AlphaBlend), "{game}");
            assert_eq!(sampler.filter, filter, "{game}");
            assert_eq!(sampler.address[0], wgpu::AddressMode::ClampToEdge, "{game}");
        }
    }

    /// A stored -1 is past the end; each game makes something else of that.
    #[test]
    fn an_image_number_past_the_end_goes_by_the_rule_of_the_game() {
        let [drawn, unknown] = [Arc::new(1u8), Arc::new(1u8)].map(|definition| DefinitionId::of(&definition));
        let header = Arc::new(BitmapHeader { images: vec![BitmapImageDef::default(); 3], ..BitmapHeader::default() });
        let element = |past_end, number: i16| {
            let pictures = Pictures { looks: vec![(drawn.clone(), Arc::clone(&header))], past_end };
            assert_eq!(pictures.element(&unknown, 0), None, "no material was made for it");
            pictures.element(&drawn, number as u16)
        };
        assert_eq!([1, 4, -1].map(|number| element(PastEnd::Wrap, number)), [Some(1), Some(1), Some(0)]);
        assert_eq!([1, 4, -1].map(|number| element(PastEnd::Last, number)), [Some(1), Some(2), Some(2)]);
        assert_eq!([1, 4, -1].map(|number| element(PastEnd::None, number)), [Some(1), None, None]);
    }

    /// Halo 2's antennas (0xA5FE70) on the objects of a level stand where
    /// those objects were placed: each antenna's root is inside its object's
    /// bounds, and some object stands away from the level's origin, so an
    /// antenna drawn where the object's own view puts it would be far off.
    /// The first of these campaign levels that places an object with an
    /// antenna (a warthog) is the one checked. Each places its warthogs (and
    /// 05a its scorpion) `not automatically`, for its script to make, so they
    /// are made with Sapien's option that makes those too.
    #[test]
    fn halo2_level_antennas_draw_at_their_placement() {
        use blam_sim::objects::object_placement::CreationOptions;

        use crate::harness::world_shot::WorldShot;

        for scenario in [
            r"scenarios\solo\03a_oldmombasa\03a_oldmombasa",
            r"scenarios\solo\05a_deltaapproach\05a_deltaapproach",
            r"scenarios\solo\01b_spacestation\01b_spacestation",
        ] {
            let creation = CreationOptions { not_automatically: true, ..CreationOptions::default() };
            let Some(mut shot) = WorldShot::level_created(GameId::Halo2, scenario, None, creation) else { return };
            shot.advance_to(0.5);
            let world = &shot.preview.world;
            let parts: Vec<_> = world.sim.effects.antennas.parts().map(|part| (part.bounds.center, part.now.object)).collect();
            if parts.is_empty() {
                eprintln!("{scenario}: no antenna");
                continue;
            }
            let mut away = false;
            for (root, object) in &parts {
                let object = object.expect("an antenna rides an object");
                let row = world.objects.row(object);
                let off = length(minus(*root, row.sphere.center));
                assert!(off <= row.sphere.radius + 1e-3, "{scenario}: an antenna {off} from its object's center, past its radius {}", row.sphere.radius);
                away |= length([row.transform[9], row.transform[10], row.transform[11]]) > row.sphere.radius + 1.0;
            }
            eprintln!("{scenario}: {} antennas at their objects", parts.len());
            assert!(away, "{scenario}: every antenna's object stands at the origin");
            return;
        }
        panic!("none of the levels places an object with an antenna");
    }
}
