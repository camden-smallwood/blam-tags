use blam_shade::interface::TextureKind;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use std::sync::Arc;

use blam_sim::scenario::level_wind::{LevelWind, Wind, WindClock, WindRule};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_tags::TagStruct;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::render::views::game_views::WindView;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::MaterialTexture;

/// One gust picture for each active BSP plus the picture used outside.
pub struct DecoratorWind {
    pub gusts: Vec<(Option<BspIndex>, MaterialTexture)>,
    pub rule: WindRule,
}

impl DecoratorWind {
    pub fn load(cx: &LoadCx<'_>, wind: &LevelWind, rule: WindRule) -> Self {
        let mut gusts = Vec::new();
        if let Ok(materials) = cx.materials() {
            let bsps = cx.level.into_iter().flat_map(|level| level.bsps.iter()).map(|bsp| Some(bsp.index));
            for bsp in std::iter::once(None).chain(bsps) {
                if let Some(bitmap) = wind.gust_bitmap(bsp) {
                    gusts.push((bsp, gust_texture(materials, bitmap)));
                }
            }
        }
        Self { gusts, rule }
    }

    pub fn view(&self, wind: &LevelWind, camera_bsp: Option<BspIndex>, now: f64, clock: &mut WindClock) -> WindView {
        WindView {
            constants: clock.step(wind.at_camera(camera_bsp).map(|wind| &**wind), now, self.rule),
            texture: self.gusts.iter().find(|(bsp, _)| *bsp == camera_bsp).map(|(_, picture)| picture.clone()),
        }
    }

    /// A decorator page stands outside the map and takes the global wind.
    pub(super) fn preview(cx: &LoadCx<'_>, rule: WindRule) -> (Self, Option<Arc<Wind>>) {
        let reference = |holder: TagStruct<'_>, field: &str| {
            holder.reference(field).map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() })
        };
        let tags = cx.tags;
        let wind = tags.noted(tags.tag((b"matg", r"globals\globals")))
            .and_then(|globals| reference(globals.root(), "default wind settings"));
        let gust = wind.as_ref().and_then(|wind| {
            tags.noted(tags.tag(wind)).and_then(|wind| reference(wind.root(), "gust noise bitmap"))
        }).or_else(|| {
            let rasterizer = tags.noted(tags.tag((b"rasg", r"globals\rasterizer_globals")))?;
            let rows = rasterizer.root().elements("default bitmaps");
            reference(*rows.get(10)?, "default bitmaps")
        });
        let gusts = cx.materials().ok().zip(gust.as_ref()).map(|(materials, bitmap)| (None, gust_texture(materials, bitmap))).into_iter().collect();
        let wind = wind.as_ref().and_then(|wind| tags.noted(tags.runtime::<Wind>(wind, &())));
        (Self { gusts, rule }, wind)
    }
}

pub(super) fn gust_texture(cx: &MaterialBuild<'_>, bitmap: &TagReference) -> MaterialTexture {
    let sampler = SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() };
    cx.textures.bitmap(cx.tags, Some(bitmap), DefaultImage::Black, TextureKind::D2, sampler)
}
