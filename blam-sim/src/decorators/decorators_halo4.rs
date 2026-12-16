//! What a Halo 4 level's decorator draw reads from its tags, beside the
//! assembly's blocks: the current throttle's fade scale and the level's
//! winds (`get_wind_definition`), from Baboon's next/level/halo4_compose.
//! The gust textures are the renderer's (`blam_render::render::views::
//! render_player_view_halo4`).

use std::sync::Arc;

use crate::scenario::scenario_zone_state::Level;
use crate::scenario::wind_halo4::H4Wind;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_loader::TagLoader;

/// The current throttle's `decorator fade dist scale` (`sub_1408883E0`):
/// element 0 (one view) of the scenario's `performance throttles`, else of
/// `rasterizer_globals.default performance throttles`, else the built-in 1.0
/// (M `0x142492EB0` + 8).
pub fn decorator_throttle(reader: &TagLoader, level: &Level) -> f32 {
    let scale = |path: &str| -> Option<f32> {
        let tag = reader.load(path, "performance_throttles", *b"perf").ok()?;
        let first = elements(tag.root(), "Performance Throttles").into_iter().next()?;
        first.read_real("decorator fade dist scale")
    };
    let scenario = reader.load(&level.scenario.path, "scenario", *b"scnr").ok().and_then(|t| t.root().read_tag_ref_path("performance throttles")).filter(|p| !p.is_empty());
    let globals = || {
        reader.load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg").ok().and_then(|t| t.root().read_tag_ref_path("default performance throttles")).filter(|p| !p.is_empty())
    };
    match scenario.or_else(globals) {
        Some(path) => scale(&path).unwrap_or(1.0),
        None => 1.0,
    }
}

/// The level's decorator winds as its tags name them.
#[derive(Default)]
pub struct H4DecoratorWinds {
    /// Per BSP its `wind`.
    pub by_bsp: Vec<(u8, Arc<H4Wind>)>,
    /// The globals' `default wind settings`.
    pub default: Option<Arc<H4Wind>>,
    /// The gust bitmap a wind without its own takes: `rasterizer_globals`
    /// default bitmap 10.
    pub fallback_gust: Option<String>,
}

/// The level's decorator winds (`get_wind_definition` M `0x1416B3960`): each
/// scenario BSP entry's `wind` (+88), the globals' `default wind settings`,
/// and the gust bitmap a wind without its own takes (`rasterizer_globals`
/// default bitmap 10, as `setup_wind_constants` M `0x1416B39D0` binds it).
pub fn read_decorator_winds(reader: &TagLoader, level: &Level) -> H4DecoratorWinds {
    let read = |path: &str| reader.load(path, "wind", *b"wind").ok().map(|t| Arc::new(H4Wind::read(&t)));
    let mut out = H4DecoratorWinds::default();
    if let Ok(scenario) = reader.load(&level.scenario.path, "scenario", *b"scnr") {
        for (k, entry) in elements(scenario.root(), "structure bsps").iter().enumerate() {
            if let Some(path) = entry.read_tag_ref_path("wind").filter(|p| !p.is_empty())
                && let Some(wind) = read(&path)
            {
                out.by_bsp.push((k as u8, wind));
            }
        }
    }
    out.default = reader.load("globals\\globals", "globals", *b"matg").ok().and_then(|g| g.root().read_tag_ref_path("default wind settings")).filter(|p| !p.is_empty()).and_then(|p| read(&p));
    out.fallback_gust = reader
        .load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg")
        .ok()
        .and_then(|g| elements(g.root(), "default bitmaps").get(10).and_then(|e| e.read_tag_ref_path("default bitmaps")))
        .filter(|p| !p.is_empty());
    out
}
