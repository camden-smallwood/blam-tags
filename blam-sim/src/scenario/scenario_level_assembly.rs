//! What drawing a level needs beyond the [`Level`]: what the tools bake into a
//! cache build when they load a BSP, made again from the loose tags, with the
//! fog, skies, lights, decals and decorators of the scenario.
//!
//! [`LevelAssembly::build`] is one for every game. It reads the scenario's model
//! and each BSP's parts; it opens neither the scenario nor a BSP again. In this
//! order:
//!
//! 1. what one game alone has ([`GameAssembly`]): the fog of its skies and
//!    clusters, its cube maps' extra data, what its lightmaps say of the level;
//! 2. from Halo 3 on what each sky lights the level with;
//! 3. per active BSP the clusters' choices from the scenario's palettes (Halo 3
//!    tool `structure_bsp_build_cluster_data_from_scenario` `0x140938200`), its
//!    cube maps and its sun;
//! 4. the lights that stand in the level ([`LevelLights`]) and, in Halo 4, what
//!    starts at the cutscene flags of the structure metadata;
//! 5. side by side the scenario's decals and its decorators.
//!
//! A tag that cannot be read leaves a note with the job and its thing out.

use std::sync::Arc;
use std::time::Instant;

use blam_tags::game::GameId;
use blam_tags::math::RealQuaternion;
use blam_tags::math::matrix_math::euler_basis;
use blam_tags::math::real_math::{
    BoundingSphere, cross, dot, length, minus, plus, plus_scaled, quaternion_rotate, scaled, unit_above, unit_or_unchanged,
};
use blam_tags_definitions::runtime::TagReference;

use crate::cubemaps::cubemap::ClusterCubemaps;
use crate::decorators::decorator_bake::{PlacedDecorators, decorators_bake};
use crate::decorators::decorator_light::decorator_light;
use crate::effects::tag_image::TagImage;
use crate::objects::light_definitions::LightDefinition;
use crate::objects::light_locations::{LightLocationRule, LightSearch, light_find_valid_point};
use crate::objects::lights::{self, Halo3Light, LightGeometry, LightSource, gel_aspect};
use crate::objects::objects::sphere_contact_cluster;
use crate::render::rasterizer_performance_throttles::LevelThrottles;
use crate::scenario::par_map::par_map;
use crate::scenario::scenario::{LightData, LightPlacement, ScenarioModel};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_level_assembly_halo1::{Halo1LevelAssembly, halo1_level_assembly};
use crate::scenario::scenario_level_assembly_halo2::{Halo2LevelAssembly, halo2_level_assembly};
use crate::scenario::scenario_level_assembly_halo4::{Halo4LevelAssembly, halo4_level_assembly};
use crate::scenario::scenario_level_assembly_odst::{OdstLevelAssembly, odst_level_assembly};
use crate::scenario::scenario_level_assembly_reach::{ReachLevelAssembly, reach_level_assembly};
use crate::scenario::scenario_lights::LightShape;
use crate::scenario::scenario_zone_state::{BspLightingInfo, Level, LevelError, LoadedBsp};
use crate::scenario::structure_meta_halo4::flag_transform;
use crate::sky_atm::atmosphere::{AttachmentKind, LevelAtmosphere, SkyLight, camera_bsp_sun, sky_lights};
use crate::sky_atm::patchy_fog::PatchyFogGlobals;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{AtmospherePaletteEntry, ClusterPalettes, cluster_palettes};
use crate::structures::structure_lighting_info_halo4::{Halo4LightInstance, Halo4LightMode, Halo4LightType, Halo4LightingInfo};
use crate::structures::structure_lighting_info_reach::{
    BungieLightType, GenericLightDefinition, GenericLightShape, GenericLightType, MaxLight, MaxLightKind, StructureLightingInfo,
    lights_add_max_light_in_lighting_info,
};
use crate::structures::structure_runtime_decals::{PlacedDecals, decals_place};
use crate::tag_files::Tags;

/// A level assembled for drawing. Everything in it is finished: nobody looks
/// into a tag again to use it.
#[derive(Debug, Clone)]
pub struct LevelAssembly {
    pub game: GameId,
    /// The active BSPs, ascending, as [`Level::bsps`].
    pub bsps: Vec<BspAssembly>,
    /// From Halo 3 on what each of the scenario's skies lights the level with,
    /// by scenario sky; `default_light_sky` picks the one a place takes.
    pub skies: Vec<SkyLight>,
    pub lights: LevelLights,
    /// Halo 3 on. Halo CE's and Halo 2's are in [`Self::own`].
    pub decals: PlacedDecals,
    /// Halo 3, ODST, Reach and Halo 4; Halo 2's are in [`Self::own`].
    pub decorators: PlacedDecorators,
    /// Halo 4 and Halo 2 Anniversary: the lens flares and effects at the
    /// cutscene flags of the active BSPs' structure metadata.
    pub attached: Vec<AttachedThing>,
    /// What one game alone has.
    pub own: GameAssembly,
    pub notes: Vec<String>,
    /// `(step, milliseconds)`.
    pub steps: Vec<(&'static str, f64)>,
}

/// One active BSP.
#[derive(Debug, Clone)]
pub struct BspAssembly {
    pub index: BspIndex,
    /// What each cluster takes from the scenario's palettes, as stored.
    pub palettes: ClusterPalettes,
    /// By cluster, finished. Halo 3 and ODST: the atmosphere setting
    /// ([`atmosphere_setting_index`]). Other games: the row of
    /// `ScenarioPalettes::atmosphere`, also one past its end, which from Reach
    /// on counts in the blend and gives no fog.
    pub atmosphere: Vec<Option<u16>>,
    /// By cluster: the row of `ScenarioPalettes::camera_fx`.
    pub camera_fx: Vec<Option<u16>>,
    /// By cluster: the weather palette entry.
    pub weather: Vec<Option<u16>>,
    /// The clusters' cube maps; Reach's and Halo 4's fuller lists are in
    /// [`LevelAssembly::own`].
    pub cubemaps: Option<ClusterCubemaps>,
    pub cubemap_bitmap: Option<TagReference>,
    /// `(direction to the sun, color)`: Halo 3 to Reach of the BSP's default
    /// sky, Halo 4 and Halo 2 Anniversary of the BSP's lightmap.
    pub sun: Option<([f32; 3], [f32; 3])>,
}

/// What one game alone has. `None` for a game whose levels are not drawn.
#[derive(Debug, Clone)]
pub enum GameAssembly {
    None,
    Halo1(Box<Halo1LevelAssembly>),
    Halo2(Box<Halo2LevelAssembly>),
    Halo3(Box<Halo3LevelAssembly>),
    Odst(Box<OdstLevelAssembly>),
    Reach(Box<ReachLevelAssembly>),
    /// Halo 4 and Halo 2 Anniversary.
    Halo4(Box<Halo4LevelAssembly>),
}

/// Something of the structure metadata that starts at a cutscene flag.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachedThing {
    pub kind: AttachmentKind,
    pub tag: TagReference,
    pub bsp: BspIndex,
    /// A `ScenarioModel::cutscene_flags` index.
    pub flag: u32,
    pub position: [f32; 3],
    /// Yaw, pitch and roll, radians.
    pub facing: [f32; 3],
}

/// Halo 3's own part, and the inner part of ODST's.
#[derive(Debug, Clone, Default)]
pub struct Halo3LevelAssembly {
    /// The scenario's `atmospheric`, with its settings and their patchy fog.
    pub atmosphere: Option<Arc<LevelAtmosphere>>,
    /// `None` where the performance throttles take patchy fog off, too.
    pub patchy: Option<PatchyFogGlobals>,
}

impl Halo3LevelAssembly {
    /// `patchy`: whether the level draws patchy fog.
    pub(super) fn read(level: &Level, patchy: bool, tags: &Tags) -> Self {
        let atmosphere = level.scenario.settings.atmosphere.as_ref().and_then(|tag| tags.noted(tags.runtime::<LevelAtmosphere>(tag, &())));
        let patchy = atmosphere.as_deref().filter(|_| patchy).map(PatchyFogGlobals::of_sky);
        Self { atmosphere, patchy }
    }
}

// The level is loaded on a worker, handed back and shared.
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<LevelAssembly>();
};

/// `get_atmosphere_setting`'s choice for one cluster (halo3.dll
/// `0x1801C4DE0`, Ares `atmosphere.cpp:421-474`), given the cluster's
/// `atmosphere index` (NONE = `None`), the palette and the number of
/// `atmosphere settings`:
///
/// - NONE: setting 0 when there is one ("global_default"), else none;
/// - `i`: palette entry `i`'s `Atmosphere Setting Index` `k` when `k` is
///   below the count, else none (also for a palette entry that does not
///   exist).
pub fn atmosphere_setting_index(cluster_atmosphere: Option<u8>, palette: &[AtmospherePaletteEntry], setting_count: usize) -> Option<u16> {
    match cluster_atmosphere {
        None => (setting_count > 0).then_some(0),
        Some(i) => palette.get(usize::from(i))?.setting.filter(|&k| usize::from(k) < setting_count),
    }
}

/// The job of one assembly: what it reads from, and what it notes on the way.
pub(super) struct AssemblyJob<'a> {
    pub level: &'a Level,
    pub tags: &'a Tags,
    /// 0: as many as the machine runs at once.
    pub threads: usize,
    /// What the readers leave out.
    pub notes: Vec<String>,
    steps: Vec<(&'static str, f64)>,
    since: Instant,
}

impl<'a> AssemblyJob<'a> {
    fn new(level: &'a Level, tags: &'a Tags, threads: usize) -> Self {
        Self { level, tags, threads, notes: Vec::new(), steps: Vec::new(), since: Instant::now() }
    }

    /// The step `name` is done and timed; the job goes on unless it was
    /// cancelled.
    pub fn done(&mut self, name: &'static str) -> Result<(), LevelError> {
        self.steps.push((name, milliseconds_since(self.since)));
        self.since = Instant::now();
        if self.tags.is_cancelled() { Err(LevelError::Cancelled) } else { Ok(()) }
    }

    /// The decals and the decorators, side by side: neither needs the other,
    /// and each its own light and collision queries.
    fn decals_and_decorators(&mut self, common_decals: bool) -> Result<(PlacedDecals, PlacedDecorators), LevelError> {
        let (level, tags, threads) = (self.level, self.tags, self.threads);
        let (steps, rules) = (tags.rules().scenario.steps, tags.rules().decorators);
        let mut parts = Vec::with_capacity(2);
        if steps.decals && common_decals {
            parts.push(PlacedPart::Decals);
        }
        if steps.decorators && rules.placed {
            parts.push(PlacedPart::Decorators);
        }
        let placed = par_map(&parts, threads, |part| -> Result<(Placed, f64), LevelError> {
            let since = Instant::now();
            let placed = match part {
                PlacedPart::Decals => Placed::Decals(decals_place(level, tags, threads)?),
                PlacedPart::Decorators => {
                    let light = decorator_light(level, rules.light, tags);
                    Placed::Decorators(decorators_bake(level, rules, light.as_deref(), tags, threads)?)
                }
            };
            Ok((placed, milliseconds_since(since)))
        });
        let (mut decals, mut decorators) = (PlacedDecals::default(), PlacedDecorators::default());
        for part in placed {
            match part? {
                (Placed::Decals(made), time) => {
                    decals = made;
                    self.steps.push(("decals", time));
                }
                (Placed::Decorators(made), time) => {
                    decorators = made;
                    self.steps.push(("decorators", time));
                }
            }
        }
        self.since = Instant::now();
        if tags.is_cancelled() { Err(LevelError::Cancelled) } else { Ok((decals, decorators)) }
    }
}

enum PlacedPart {
    Decals,
    Decorators,
}

enum Placed {
    Decals(PlacedDecals),
    Decorators(PlacedDecorators),
}

fn milliseconds_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

impl LevelAssembly {
    /// `cubemaps`: by [`Level::bsps`], from
    /// [`level_cubemaps`](crate::cubemaps::cubemap::level_cubemaps).
    /// `threads`: 0 as many as the machine runs at once; the count changes no
    /// result.
    pub fn build(level: &Level, cubemaps: &[Option<ClusterCubemaps>], throttles: &LevelThrottles, tags: &Tags, threads: usize) -> Result<Self, LevelError> {
        let game = level.scenario.game;
        let mut job = AssemblyJob::new(level, tags, threads);
        let throttled = throttles.set.flags.disable_patchy_fog;
        let own = match game {
            GameId::HaloCe => GameAssembly::Halo1(Box::new(halo1_level_assembly(&mut job)?)),
            GameId::Halo2 => GameAssembly::Halo2(Box::new(halo2_level_assembly(&mut job)?)),
            // Halo 3's throttles have no option for patchy fog.
            GameId::Halo3 => {
                let own = Halo3LevelAssembly::read(level, true, tags);
                job.done("atmosphere")?;
                GameAssembly::Halo3(Box::new(own))
            }
            GameId::Halo3Odst => GameAssembly::Odst(Box::new(odst_level_assembly(&mut job, !throttled)?)),
            GameId::HaloReach => GameAssembly::Reach(Box::new(reach_level_assembly(&mut job, cubemaps, !throttled)?)),
            GameId::Halo4 | GameId::Halo2Amp => GameAssembly::Halo4(Box::new(halo4_level_assembly(&mut job, cubemaps, !throttled)?)),
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => GameAssembly::None,
        };

        let skies = match &own {
            GameAssembly::None | GameAssembly::Halo1(_) | GameAssembly::Halo2(_) => Vec::new(),
            GameAssembly::Halo3(_) | GameAssembly::Odst(_) | GameAssembly::Reach(_) | GameAssembly::Halo4(_) => {
                sky_lights(level, tags, &mut job.notes)
            }
        };
        job.done("sky lights")?;

        let bsps: Vec<BspAssembly> = level
            .bsps
            .iter()
            .enumerate()
            .map(|(at, bsp)| BspAssembly::new(level, bsp, cubemaps.get(at).cloned().flatten(), &own, &skies))
            .collect();
        let stale = bsps.iter().filter(|bsp| bsp.palettes.stale).count();
        if stale > 0 {
            job.notes.push(format!("{stale} BSPs' scenario cluster data is stale: clusters take the nearest centroid's values"));
        }
        job.done("cluster palettes")?;

        let lights = LevelLights::read(level, tags);
        let attached = level.scenario.structure_meta.as_ref().map(|meta| meta.attached(&level.scenario.cutscene_flags, level.active)).unwrap_or_default();
        job.done("lights")?;

        let common_decals = match &own {
            GameAssembly::None | GameAssembly::Halo1(_) | GameAssembly::Halo2(_) => false,
            GameAssembly::Halo3(_) | GameAssembly::Odst(_) | GameAssembly::Reach(_) | GameAssembly::Halo4(_) => true,
        };
        let (decals, decorators) = job.decals_and_decorators(common_decals)?;
        let AssemblyJob { notes, steps, .. } = job;
        Ok(Self { game, bsps, skies, lights, decals, decorators, attached, own, notes, steps })
    }

    /// The active BSP `index`.
    pub fn bsp(&self, index: BspIndex) -> Option<&BspAssembly> {
        self.bsps.iter().find(|bsp| bsp.index == index)
    }

    /// The clusters' cube maps by [`Self::bsps`], as [`Self::build`] took them.
    pub fn cluster_cubemaps(&self) -> Vec<Option<ClusterCubemaps>> {
        self.bsps.iter().map(|bsp| bsp.cubemaps.clone()).collect()
    }

    pub fn halo1(&self) -> Option<&Halo1LevelAssembly> {
        match &self.own {
            GameAssembly::Halo1(own) => Some(own),
            GameAssembly::None
            | GameAssembly::Halo2(_)
            | GameAssembly::Halo3(_)
            | GameAssembly::Odst(_)
            | GameAssembly::Reach(_)
            | GameAssembly::Halo4(_) => None,
        }
    }

    pub fn halo2(&self) -> Option<&Halo2LevelAssembly> {
        match &self.own {
            GameAssembly::Halo2(own) => Some(own),
            GameAssembly::None
            | GameAssembly::Halo1(_)
            | GameAssembly::Halo3(_)
            | GameAssembly::Odst(_)
            | GameAssembly::Reach(_)
            | GameAssembly::Halo4(_) => None,
        }
    }

    /// Halo 3's own part, and ODST's inner one.
    pub fn halo3(&self) -> Option<&Halo3LevelAssembly> {
        self.own.halo3()
    }

    pub fn odst(&self) -> Option<&OdstLevelAssembly> {
        match &self.own {
            GameAssembly::Odst(own) => Some(own),
            GameAssembly::None
            | GameAssembly::Halo1(_)
            | GameAssembly::Halo2(_)
            | GameAssembly::Halo3(_)
            | GameAssembly::Reach(_)
            | GameAssembly::Halo4(_) => None,
        }
    }

    pub fn reach(&self) -> Option<&ReachLevelAssembly> {
        match &self.own {
            GameAssembly::Reach(own) => Some(own),
            GameAssembly::None
            | GameAssembly::Halo1(_)
            | GameAssembly::Halo2(_)
            | GameAssembly::Halo3(_)
            | GameAssembly::Odst(_)
            | GameAssembly::Halo4(_) => None,
        }
    }

    /// Halo 4's and Halo 2 Anniversary's.
    pub fn halo4(&self) -> Option<&Halo4LevelAssembly> {
        self.own.halo4()
    }
}

impl GameAssembly {
    fn halo3(&self) -> Option<&Halo3LevelAssembly> {
        match self {
            Self::Halo3(own) => Some(own),
            Self::Odst(own) => Some(&own.assembly),
            Self::None | Self::Halo1(_) | Self::Halo2(_) | Self::Reach(_) | Self::Halo4(_) => None,
        }
    }

    fn halo4(&self) -> Option<&Halo4LevelAssembly> {
        match self {
            Self::Halo4(own) => Some(own),
            Self::None | Self::Halo1(_) | Self::Halo2(_) | Self::Halo3(_) | Self::Odst(_) | Self::Reach(_) => None,
        }
    }
}

impl BspAssembly {
    fn new(level: &Level, bsp: &LoadedBsp, cubemaps: Option<ClusterCubemaps>, own: &GameAssembly, skies: &[SkyLight]) -> Self {
        let scenario = &level.scenario;
        let palettes = cluster_palettes(scenario, bsp.index, &bsp.structure.parts.palettes);
        let rows = &scenario.cluster_palettes;
        let setting_count = own.halo3().and_then(|own| own.atmosphere.as_ref()).map_or(0, |atmosphere| atmosphere.settings.len());
        let atmosphere = |stored: Option<u8>| match own {
            GameAssembly::Halo3(_) | GameAssembly::Odst(_) => atmosphere_setting_index(stored, &rows.atmosphere, setting_count),
            GameAssembly::Halo4(_) => stored.map(u16::from).filter(|&row| usize::from(row) < rows.atmosphere.len()),
            GameAssembly::None | GameAssembly::Halo1(_) | GameAssembly::Halo2(_) | GameAssembly::Reach(_) => stored.map(u16::from),
        };
        let camera_fx = |stored: Option<u8>| stored.map(u16::from).filter(|&row| usize::from(row) < rows.camera_fx.len());
        // A sky gives `(color, direction)`.
        let sky_sun = || camera_bsp_sun(level, skies, Some(bsp.index)).map(|(color, direction)| (direction, color));
        let sun = match own {
            GameAssembly::None | GameAssembly::Halo1(_) | GameAssembly::Halo2(_) => None,
            GameAssembly::Halo3(_) | GameAssembly::Odst(_) | GameAssembly::Reach(_) => sky_sun(),
            // The lightmap stores the way the light goes.
            GameAssembly::Halo4(own) => {
                own.bsps.iter().find(|b| b.index == bsp.index).and_then(|b| b.lighting.sun).map(|(along, color)| (scaled(along, -1.0), color))
            }
        };
        // Halo 3 to Reach name it `cubemap bitmap group reference`, Halo 4 `bsp
        // specific cubemap`.
        let entry = scenario.bsps.get(usize::from(bsp.index));
        Self {
            index: bsp.index,
            atmosphere: palettes.clusters.iter().map(|cluster| atmosphere(cluster.atmosphere)).collect(),
            camera_fx: palettes.clusters.iter().map(|cluster| camera_fx(cluster.camera_fx)).collect(),
            weather: palettes.clusters.iter().map(|cluster| cluster.weather.and_then(|entry| u16::try_from(entry).ok())).collect(),
            palettes,
            cubemaps,
            cubemap_bitmap: entry.and_then(|entry| entry.cubemap_bitmaps.as_ref().or(entry.cubemap.as_ref())).cloned(),
            sun,
        }
    }
}

// ---------------------------------------------------------------- the lights

/// The lights that stand in the level, in this order: the scenario's `light
/// volumes` (Halo 2 to Reach), those of the structures' markers (Halo 3, ODST),
/// then those of the lighting infos (Reach, Halo 4, Halo 2 Anniversary) by BSP.
/// Halo CE has none: its lights hang on objects.
///
/// Which of them a view draws, and how many, is the view's to say.
#[derive(Debug, Clone, Default)]
pub struct LevelLights {
    pub lights: Vec<LevelLight>,
    /// Halo 4 and Halo 2 Anniversary.
    pub cones: Vec<LevelLightCone>,
}

/// One light where it stands.
#[derive(Debug, Clone)]
pub struct LevelLight {
    /// A light of a lighting info is `Marker { bsp, marker }` with its instance
    /// index; [`Self::definition`] tells it from a structure marker's.
    pub source: LightSource,
    /// The BSP whose marker or lighting info it is; `None` for the scenario's.
    pub bsp: Option<BspIndex>,
    /// A light that casts shadows stands 0.001 toward its target.
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The tag's shape or the placement's own, finished: the gel's aspect is in
    /// the height, a Halo 2 cone's angle inside 1 to 120 degrees. Without Halo
    /// 2's `size modifer`, which runs with the light.
    pub shape: LightShape,
    /// The distance at which it gives nothing.
    pub reach: f32,
    pub kind: LevelLightKind,
    pub definition: LevelLightDefinition,
    pub gel: Option<TagReference>,
    pub flare: Option<TagReference>,
    /// Dark while no cinematic runs.
    pub cinematic_only: bool,
    pub casts_shadow: bool,
    /// The cluster it is located in; `None`: no view draws it.
    pub cluster: Option<ClusterReference>,
    /// Where it is looked for, and its bounding sphere.
    pub search: LightSearch,
    /// Halo 4 and Halo 2 Anniversary: the texture it throws and the angle it is
    /// turned by at game time 0, radians.
    pub gobo: Option<(TagReference, f32)>,
}

/// How a level light gives its light.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelLightKind {
    /// A `light` tag placed in the scenario or at a structure's marker.
    Placed,
    /// Baked into the lightmap: a row for decorators and a place for a flare,
    /// nothing more.
    Uber,
    /// Reach: constants of the lit shaders.
    Inline,
    ScreenSpace,
    /// The lit things are drawn again under it.
    Rerender,
    /// Halo 4: only for what the lightmap names it for.
    Analytic,
}

/// Where the rest of a light is: its colors, its functions, its fades.
#[derive(Debug, Clone)]
pub enum LevelLightDefinition {
    /// A `light` tag.
    Tag(TagReference),
    /// An instance of the BSP's `StructureLightingInfo`.
    Reach { bsp: BspIndex, instance: u32 },
    /// An instance of the BSP's `Halo4LightingInfo`.
    Halo4 { bsp: BspIndex, instance: u32 },
}

impl LevelLight {
    /// Halo 3 and ODST: the shape it is placed with, and the middle of its far
    /// end.
    pub fn halo3_shape(&self, scenario: &ScenarioModel) -> (LightGeometry, [f32; 3]) {
        let geometry = match self.shape {
            LightShape::Sphere { radius } => LightGeometry { radius, cutoff: radius, falloff: radius, ..LightGeometry::default() },
            LightShape::Frustum { near_width, height_scale, field_of_view, falloff, cutoff } => {
                LightGeometry { frustum: true, radius: cutoff, near_width, height_scale, field_of_view, falloff, cutoff }
            }
        };
        let along = plus_scaled(self.position, self.forward, self.reach);
        let target = match self.source {
            LightSource::Scenario(index) => scenario.light_volumes.get(index as usize).map_or(along, |volume| {
                lights::aim(volume.position.to_array(), self.forward, volume.data.target, &geometry, self.casts_shadow).1
            }),
            LightSource::Marker { .. } | LightSource::Object { .. } | LightSource::Effect { .. } => along,
        };
        (geometry, target)
    }

    /// Halo 3 and ODST: the sphere its fade by distance goes by.
    pub fn halo3_size_sphere(&self, scenario: &ScenarioModel) -> BoundingSphere {
        let (geometry, target) = self.halo3_shape(scenario);
        let Self { position, forward, up, .. } = *self;
        Halo3Light { position, forward, up, target, geometry, color: [0.0; 3], gel: None }.size_sphere()
    }
}

/// A `scenario attached light cones` element at its cutscene flag.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelLightCone {
    /// The `light_cone`: the angle and the distance fades.
    pub tag: Option<TagReference>,
    /// Forward, left, up, position.
    pub transform: [f32; 12],
    pub color: [f32; 3],
    /// Of the element's color. The shader takes it beside the color.
    pub alpha: f32,
    pub length: f32,
    pub width: f32,
    pub intensity: f32,
    /// The function the intensity follows.
    pub curve: Option<TagReference>,
    pub bsp: BspIndex,
}

/// The least near width and distance of a cone (Ares `lights.cpp:2247`).
const LEAST_WIDTH: f32 = 1e-4;
/// Just inside 0 and a half turn: what the games hold a cone's angle to before
/// they take its tangent.
const CONE_ANGLES: [f32; 2] = [0.005_555_555_7, 3.136_037];
/// How far toward its target a light that casts shadows stands from its place
/// (Halo 2 `0x8EB8E0`, Halo 3 Ares `light_new_from_scenario`).
const SHADOW_STEP: f32 = 0.001;
/// What Halo 2 holds a cone's angle to, in degrees (`0xA51670`).
const HALO2_CONE_DEGREES: [f32; 2] = [1.0, 120.0];

/// What a `light` tag says of a light in a level.
struct TagLight<'a> {
    shape: LightShape,
    /// How far a sphere shines, Halo 2's specular light included.
    sphere: f32,
    /// How far it is looked for, a sphere without the specular light where the
    /// light has none.
    searched_sphere: f32,
    /// The upper end of Halo 2's `size modifer`; 1 later.
    size: f32,
    casts_shadow: bool,
    /// One that casts no shadow is also looked for where its sphere's center is.
    falls_back: bool,
    gel: Option<&'a TagImage>,
    bounds: BoundsRule,
}

/// Whose bounding sphere a light has.
#[derive(Clone, Copy)]
enum BoundsRule {
    /// Sapien `0x9F8120`.
    Halo2,
    /// Ares `lights.cpp:2247`.
    Halo3,
    /// `0x140D619A0`.
    Reach,
}

impl<'a> TagLight<'a> {
    /// `None` for the games whose levels place no `light` tags: Halo CE's hang
    /// on objects, Halo 4's stand in the lighting infos.
    fn of(definition: &'a LightDefinition) -> Option<Self> {
        match definition {
            LightDefinition::Halo2(light) => {
                let shape = match &light.frustum {
                    Some(frustum) => LightShape::Frustum {
                        near_width: frustum.near_width,
                        height_scale: frustum.stretch,
                        field_of_view: halo2_cone(frustum.half_view * 2.0),
                        falloff: frustum.falloff,
                        cutoff: frustum.cutoff,
                    },
                    None => LightShape::Sphere { radius: light.radius },
                };
                Some(Self {
                    shape,
                    sphere: light.radius.max(light.specular_radius),
                    searched_sphere: halo2_searched(light.no_specular, light.radius, light.specular_radius),
                    size: light.size[1],
                    casts_shadow: light.lights_model && !light.no_shadow,
                    falls_back: light.no_shadow,
                    gel: light.frustum.as_ref().and_then(|frustum| frustum.gel.as_ref()),
                    bounds: BoundsRule::Halo2,
                })
            }
            LightDefinition::Halo3(light) => {
                let own = light.shape;
                let shape = if own.frustum {
                    LightShape::Frustum {
                        near_width: own.near_width,
                        height_scale: own.height_scale,
                        field_of_view: own.field_of_view,
                        falloff: own.falloff,
                        cutoff: own.cutoff,
                    }
                } else {
                    LightShape::Sphere { radius: own.radius }
                };
                Some(Self {
                    shape,
                    sphere: own.radius,
                    searched_sphere: own.radius,
                    size: 1.0,
                    casts_shadow: light.shadow_casting,
                    falls_back: !light.shadow_casting,
                    gel: light.gel.as_ref(),
                    bounds: BoundsRule::Halo3,
                })
            }
            LightDefinition::Reach(light) => {
                let shape = if light.frustum {
                    LightShape::Frustum {
                        near_width: light.near_width,
                        height_scale: light.height_scale,
                        field_of_view: light.field_of_view,
                        falloff: light.start,
                        cutoff: light.end,
                    }
                } else {
                    LightShape::Sphere { radius: light.end }
                };
                Some(Self {
                    shape,
                    sphere: light.end,
                    searched_sphere: light.end,
                    size: 1.0,
                    casts_shadow: light.shadow_casting,
                    falls_back: !light.shadow_casting,
                    gel: light.gel.as_ref(),
                    bounds: BoundsRule::Reach,
                })
            }
            LightDefinition::Halo1(_) | LightDefinition::Halo4(_) => None,
        }
    }

    /// The light with the placement's `custom geometry` in place of the tag's,
    /// taken whole (Halo 2 `0x8EB100`, Halo 3 `0x1409668E0`). The gel still
    /// stretches it (Halo 2 `0x9F3C98`, Halo 3 `0x140964730`).
    fn with_custom_geometry(mut self, definition: &LightDefinition, data: &LightData, tags: &Tags) -> Self {
        let radius = data.cutoff_distance;
        if data.frustum {
            let field_of_view = match self.bounds {
                BoundsRule::Halo2 => halo2_cone(data.field_of_view),
                BoundsRule::Halo3 | BoundsRule::Reach => data.field_of_view,
            };
            // 0 is 1, as in `LightShape::frustum_size`.
            let stretch = if data.height_scale == 0.0 { 1.0 } else { data.height_scale };
            self.shape = LightShape::Frustum {
                near_width: data.width.max(LEAST_WIDTH),
                height_scale: stretch * self.gel.map_or(1.0, |gel| gel_aspect(tags, gel)),
                field_of_view,
                falloff: data.falloff_distance,
                cutoff: radius,
            };
            return self;
        }
        self.shape = LightShape::Sphere { radius };
        (self.sphere, self.searched_sphere) = match definition {
            LightDefinition::Halo2(light) => {
                // The specular radius keeps its share of the tag's radius.
                let share = if light.specular_radius != 0.0 && light.radius != 0.0 { light.specular_radius / light.radius } else { 1.0 };
                let specular = share * radius;
                (radius.max(specular), halo2_searched(light.no_specular, radius, specular))
            }
            LightDefinition::Halo1(_) | LightDefinition::Halo3(_) | LightDefinition::Reach(_) | LightDefinition::Halo4(_) => (radius, radius),
        };
        self
    }

    fn reach(&self) -> f32 {
        self.size
            * match self.shape {
                LightShape::Sphere { .. } => self.sphere,
                LightShape::Frustum { cutoff, .. } => cutoff,
            }
    }

    /// The bounding sphere of the light at `at`, looked for at `point`,
    /// `offset` along the way to its target.
    fn bounds(&self, at: &Standing, point: [f32; 3], offset: f32) -> BoundingSphere {
        let LightShape::Frustum { near_width, height_scale, field_of_view, cutoff, .. } = self.shape else {
            return BoundingSphere { center: point, radius: offset + self.searched_sphere * self.size };
        };
        let half_angle = field_of_view.clamp(CONE_ANGLES[0], CONE_ANGLES[1]) * 0.5;
        match self.bounds {
            BoundsRule::Halo2 => {
                let (width, height) = self.shape.frustum_size(cutoff).unwrap_or_default();
                BoundingSphere { center: point, radius: length([cutoff, width * 0.5, height * 0.5]) * self.size }
            }
            // To the far corner its skew leans to.
            BoundsRule::Halo3 => {
                let delta = minus(at.target, at.position);
                let along = dot(delta, at.forward);
                let skew = if along > LEAST_WIDTH { scaled(delta, 1.0 / along) } else { at.forward };
                let right = cross(at.forward, at.up);
                let width = near_width.max(LEAST_WIDTH) + half_angle.tan() * 2.0 * cutoff;
                let height = height_scale * width;
                let sideways = if dot(right, skew) >= 0.0 { width } else { -width };
                let upward = if dot(at.up, skew) < 0.0 { -height } else { height };
                let corner = plus_scaled(plus_scaled(scaled(unit_or_unchanged(skew), cutoff), right, sideways * 0.5), at.up, upward * 0.5);
                BoundingSphere { center: point, radius: length(corner) }
            }
            // About the cone, whose apex lies behind the light by what the near
            // width takes.
            BoundsRule::Reach => {
                let spread = half_angle.tan();
                let behind = if spread > LEAST_WIDTH { 0.5 * near_width.max(LEAST_WIDTH) / spread } else { 0.0 };
                let apex = plus_scaled(point, at.forward, -behind);
                reach_cone_sphere(apex, at.forward, field_of_view, cutoff + behind)
            }
        }
    }
}

/// A full angle, radians, as Halo 2 projects it.
fn halo2_cone(angle: f32) -> f32 {
    angle.clamp(HALO2_CONE_DEGREES[0].to_radians(), HALO2_CONE_DEGREES[1].to_radians())
}

/// How far Halo 2 looks for a sphere of these radii.
fn halo2_searched(no_specular: bool, radius: f32, specular: f32) -> f32 {
    if no_specular { radius } else { radius.max(specular) }
}

/// The bounding sphere of a cone of full angle `angle`, `length` long from its
/// apex (Reach `0x140D619A0`): under 120 degrees the one through its far rim.
fn reach_cone_sphere(apex: [f32; 3], forward: [f32; 3], angle: f32, length: f32) -> BoundingSphere {
    if angle < 2.094_395_2 {
        let rim = 0.5 * length / (angle * 0.5).cos();
        if length > rim {
            return BoundingSphere { center: plus_scaled(apex, forward, rim), radius: rim };
        }
    }
    BoundingSphere { center: apex, radius: length }
}

/// The bounding sphere of a cone of full angle `angle`, `length` long from its
/// apex (Halo 4 Sapien `0x1412FC250`).
fn halo4_cone_sphere(apex: [f32; 3], forward: [f32; 3], angle: f32, length: f32) -> BoundingSphere {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (sine, cosine) = (angle * 0.5).sin_cos();
    let (radius, along) = if angle >= PI {
        (length, 0.0)
    } else if angle >= FRAC_PI_2 {
        (sine * length, cosine * length)
    } else {
        let rim = length / (2.0 * cosine);
        (rim, rim)
    };
    BoundingSphere { center: plus_scaled(apex, forward, along), radius }
}

/// Where a light stands and points.
struct Standing {
    position: [f32; 3],
    forward: [f32; 3],
    up: [f32; 3],
    target: [f32; 3],
}

/// Where a scenario light stands and points at last, from its place, the way it
/// faces and its `target point` (`light_new_from_scenario`, Halo 2
/// `0x8EB8E0`). A cone turns at most 60 degrees toward its target.
fn aim(light: &TagLight<'_>, position: [f32; 3], [forward, up]: [[f32; 3]; 2], target: [f32; 3]) -> Standing {
    let delta = minus(target, position);
    let mut toward = if length(delta) == 0.0 { forward } else { unit_or_unchanged(delta) };
    let distance = match light.shape {
        LightShape::Sphere { .. } => light.sphere,
        LightShape::Frustum { cutoff, .. } => {
            if dot(toward, forward) < 0.5 {
                toward = forward;
            }
            dot(forward, toward) * cutoff
        }
    };
    let target = plus_scaled(position, toward, distance);
    let position = if light.casts_shadow { plus_scaled(position, toward, SHADOW_STEP) } else { position };
    Standing { position, forward, up, target }
}

impl LevelLights {
    fn read(level: &Level, tags: &Tags) -> Self {
        let mut lights: Vec<LevelLight> = Vec::new();
        for (index, volume) in level.scenario.light_volumes.iter().enumerate() {
            lights.extend(scenario_light(level, index as u32, volume, tags));
        }
        for bsp in &level.bsps {
            lights.extend(marker_lights(bsp, tags));
        }
        for bsp in &level.bsps {
            match &bsp.lighting_info {
                BspLightingInfo::None => {}
                BspLightingInfo::Reach(info) => {
                    lights.extend(lights_add_max_light_in_lighting_info(bsp.index, info).iter().map(|light| reach_info_light(info, light)));
                }
                BspLightingInfo::Halo4(info) => {
                    let instances = info.instances.iter().enumerate();
                    lights.extend(instances.filter_map(|(index, instance)| halo4_info_light(level, bsp.index, info, index as u32, instance)));
                }
            }
        }
        // No light of a level has an owner to be looked for at.
        let rule = LightLocationRule::for_game(level.scenario.game);
        let contact = |center: [f32; 3], radius: f32| sphere_contact_cluster(&level.collision, level.active, center, radius);
        for light in &mut lights {
            light.cluster = rule.locate(&light.search, &|point| level.cluster_at(point), &|_| None, &contact);
        }
        Self { lights, cones: light_cones(level) }
    }
}

/// A `light volumes` element. One for the lightmap alone stands in the level
/// only for its lens flare (Halo 2 `0x8EB8E0`). Halo 3 and ODST leave it out
/// without a flare too, but one with a flare they make as any other, and it
/// shines (Halo 3 Sapien `0x140966CC0`, ODST Sapien `0x140A03950`).
fn scenario_light(level: &Level, index: u32, volume: &LightPlacement, tags: &Tags) -> Option<LevelLight> {
    let tag = volume.definition.as_ref()?;
    let definition = tags.noted(tags.runtime::<LightDefinition>(tag, &()))?;
    let flare = definition.flare().map(|flare| flare.tag.clone());
    let lights_the_level = match &*definition {
        LightDefinition::Halo2(light) => light.lights_model,
        LightDefinition::Halo1(_) | LightDefinition::Halo3(_) | LightDefinition::Reach(_) | LightDefinition::Halo4(_) => true,
    };
    if flare.is_none() && (volume.data.lightmap_only || !lights_the_level) {
        return None;
    }
    let mut light = TagLight::of(&definition)?;
    if volume.data.custom_geometry {
        light = light.with_custom_geometry(&definition, &volume.data, tags);
    }
    // Without a turn it points up: forward is the rotation's up, up its left
    // (Halo 2 `0x9F6E20`, Halo 3 `light_new_from_scenario`).
    let [_, left, up] = euler_basis(volume.rotation);
    let placed = aim(&light, volume.position.to_array(), [up, left], volume.data.target);
    // From the first point inside the world on the way to its target.
    let marched = light_find_valid_point(&|point| level.cluster_at(point), placed.position, placed.target);
    let (point, offset) = marched.unwrap_or((placed.position, 0.0));
    let search = LightSearch { point, bounds: light.bounds(&placed, point, offset), falls_back: light.falls_back, owner: None, end: None };
    let mut light = tag_light(&light, &placed, search, tag, flare, LightSource::Scenario(index), None);
    light.cinematic_only = volume.data.cinematic_only;
    if stands_for_its_flare(level.scenario.game, lights_the_level, volume.data.lightmap_only) {
        light.kind = LevelLightKind::Uber;
        light.casts_shadow = false;
    }
    Some(light)
}

/// Whether a placed light that has a flare gives no light of its own.
fn stands_for_its_flare(game: GameId, lights_the_level: bool, lightmap_only: bool) -> bool {
    !lights_the_level || (lightmap_only && !matches!(game, GameId::Halo3 | GameId::Halo3Odst))
}

/// Halo 3 and ODST: the lights of a structure's markers, facing along the
/// marker's forward.
fn marker_lights<'a>(bsp: &'a LoadedBsp, tags: &'a Tags) -> impl Iterator<Item = LevelLight> + 'a {
    bsp.structure.marker_lights.iter().enumerate().filter_map(move |(index, marker)| {
        let tag = marker.light.as_ref()?;
        let definition = tags.noted(tags.runtime::<LightDefinition>(tag, &()))?;
        let light = TagLight::of(&definition)?;
        let [i, j, k, w] = marker.rotation;
        let turn = RealQuaternion { i, j, k, w }.normalized().to_array();
        let forward = quaternion_rotate(turn, [1.0, 0.0, 0.0]);
        let up = quaternion_rotate(turn, [0.0, 1.0, 0.0]);
        let target = plus_scaled(marker.position, forward, light.shape.reach());
        let placed = Standing { position: marker.position, forward, up, target };
        let search =
            LightSearch { point: placed.position, bounds: light.bounds(&placed, placed.position, 0.0), falls_back: light.falls_back, owner: None, end: None };
        let source = LightSource::Marker { bsp: bsp.index, marker: index as u32 };
        let flare = definition.flare().map(|flare| flare.tag.clone());
        Some(tag_light(&light, &placed, search, tag, flare, source, Some(bsp.index)))
    })
}

fn tag_light(
    light: &TagLight<'_>,
    placed: &Standing,
    search: LightSearch,
    tag: &TagReference,
    flare: Option<TagReference>,
    source: LightSource,
    bsp: Option<BspIndex>,
) -> LevelLight {
    LevelLight {
        source,
        bsp,
        position: placed.position,
        forward: placed.forward,
        up: placed.up,
        shape: light.shape,
        reach: light.reach(),
        kind: LevelLightKind::Placed,
        definition: LevelLightDefinition::Tag(tag.clone()),
        gel: light.gel.map(|gel| gel.bitmap.clone()),
        flare,
        cinematic_only: false,
        casts_shadow: light.casts_shadow,
        cluster: None,
        search,
        gobo: None,
    }
}

/// A Reach lighting info's light (`lighting_info_light_place`, `0x140D620E0`).
/// One without a definition gives no light and may still have a flare.
fn reach_info_light(info: &StructureLightingInfo, light: &MaxLight) -> LevelLight {
    let definition = info.instances.get(light.instance as usize).and_then(|instance| Some((instance, info.definition_of(instance)?)));
    let shape = definition.map_or(LightShape::Sphere { radius: 0.0 }, |(instance, definition)| reach_info_shape(definition, instance.bungie_light_type));
    let position = light.origin.to_array();
    let (forward, up) = (light.forward.to_array(), light.up.to_array());
    let bounds = match (shape, definition) {
        (LightShape::Frustum { cutoff, .. }, Some((_, definition))) => reach_cone_sphere(position, forward, definition.hotspot_cutoff_size, cutoff),
        (shape, _) => BoundingSphere { center: position, radius: shape.reach() },
    };
    LevelLight {
        source: LightSource::Marker { bsp: light.bsp, marker: light.instance },
        bsp: Some(light.bsp),
        position,
        forward,
        up,
        shape,
        reach: shape.reach(),
        kind: match light.kind {
            MaxLightKind::BakeOnly | MaxLightKind::Uber => LevelLightKind::Uber,
            MaxLightKind::Inlined => LevelLightKind::Inline,
            MaxLightKind::ScreenSpace => LevelLightKind::ScreenSpace,
            MaxLightKind::Rerender => LevelLightKind::Rerender,
        },
        definition: LevelLightDefinition::Reach { bsp: light.bsp, instance: light.instance },
        gel: None,
        flare: light.lens_flare.clone(),
        cinematic_only: false,
        casts_shadow: false,
        cluster: None,
        search: LightSearch { point: position, bounds, falls_back: true, owner: None, end: None },
        gobo: None,
    }
}

/// `light_get_geometry_from_lighting_info_definition`: a spot by its cutoff
/// angle and `aspect`, whose area the aspect keeps; anything else as far as it
/// shines.
fn reach_info_shape(definition: &GenericLightDefinition, kind: BungieLightType) -> LightShape {
    let range = definition.far_attenuation_bounds;
    match definition.light_type {
        GenericLightType::Omni | GenericLightType::Directional => LightShape::Sphere { radius: range.upper },
        GenericLightType::Spot => {
            let square = definition.shape == GenericLightShape::Circle || kind == BungieLightType::InlinedLight || definition.aspect <= 0.0;
            let height_scale = if square { 1.0 } else { 1.0 / definition.aspect };
            let half_width = (definition.hotspot_cutoff_size * 0.5).tan() / height_scale.sqrt();
            LightShape::Frustum {
                near_width: 0.0,
                height_scale,
                field_of_view: half_width.atan() * 2.0,
                falloff: range.lower,
                cutoff: range.upper,
            }
        }
    }
}

/// A Halo 4 or Halo 2 Anniversary lighting info's light
/// (`lighting_info_light_place_instance`, `MidnightLightFromDefinition`
/// `0x1408DD5A0`): a dynamic instance shines on its own, an analytic one only
/// for what the lightmap names it for, a static one is in the lightmap alone.
fn halo4_info_light(level: &Level, bsp: BspIndex, info: &Halo4LightingInfo, index: u32, instance: &Halo4LightInstance) -> Option<LevelLight> {
    let definition = info.definitions.get(instance.definition? as usize)?;
    let (light_type, own_kind) = match definition.light_type {
        // An area light and a sun shine as points.
        Halo4LightType::Point | Halo4LightType::Area | Halo4LightType::Sun => (Halo4LightType::Point, LevelLightKind::ScreenSpace),
        other @ (Halo4LightType::Spot | Halo4LightType::Directional) => {
            (other, if definition.screenspace { LevelLightKind::ScreenSpace } else { LevelLightKind::Rerender })
        }
    };
    let kind = match instance.mode {
        Halo4LightMode::Dynamic => own_kind,
        Halo4LightMode::Analytic => LevelLightKind::Analytic,
        Halo4LightMode::Static => return None,
    };
    let (forward, up) = halo4_axes(instance);
    let position = instance.origin;
    let reach = if definition.artistic {
        definition.attenuation_end
    } else {
        // `ComputePhysicalRadius`: where the inverse square leaves 1.
        let brightest = definition.color.into_iter().map(|channel| (channel * definition.intensity).abs()).fold(0.0, f32::max);
        (brightest / std::f32::consts::PI).sqrt()
    };
    let spot = light_type == Halo4LightType::Spot;
    let angle = definition.outer_cone.to_radians();
    // From the first point inside the world within a unit along its forward
    // (Sapien `0x1412FAD80`, `0x1412FB0C0`).
    let marched = light_find_valid_point(&|point| level.cluster_at(point), position, plus(position, forward));
    let bounds = if spot { halo4_cone_sphere(position, forward, angle, reach) } else { BoundingSphere { center: position, radius: reach } };
    Some(LevelLight {
        source: LightSource::Marker { bsp, marker: index },
        bsp: Some(bsp),
        position,
        forward,
        up,
        shape: if spot {
            LightShape::Frustum { near_width: 0.0, height_scale: 1.0, field_of_view: angle, falloff: definition.attenuation_start, cutoff: reach }
        } else {
            LightShape::Sphere { radius: reach }
        },
        reach,
        kind,
        definition: LevelLightDefinition::Halo4 { bsp, instance: index },
        gel: None,
        flare: definition.lens_flare.clone(),
        cinematic_only: definition.cinema_only,
        // A point light casts none (`0x1406E0590`), nor what shines as one.
        casts_shadow: definition.shadows && light_type != Halo4LightType::Point,
        cluster: None,
        search: LightSearch { point: marched.map_or(position, |(point, _)| point), bounds, falls_back: true, owner: None, end: None },
        gobo: definition.gobo.clone().map(|gobo| (gobo, definition.gobo_placement.rotation)),
    })
}

/// A lighting info light looks along its instance's -up; its up is the
/// instance's forward, or as near to that as square to it can be.
fn halo4_axes(instance: &Halo4LightInstance) -> ([f32; 3], [f32; 3]) {
    const LEAST: f32 = 1e-6;
    const UP: [f32; 3] = [0.0, 0.0, 1.0];
    let forward = unit_above(scaled(instance.up, -1.0), LEAST).unwrap_or([0.0, 0.0, -1.0]);
    let up = unit_above(instance.forward, LEAST).unwrap_or(UP);
    if dot(forward, up).abs() <= 1e-3 {
        return (forward, up);
    }
    (forward, unit_above(cross(cross(forward, up), forward), LEAST).unwrap_or(UP))
}

/// The light cones of the active BSPs' structure metadata at their flags.
fn light_cones(level: &Level) -> Vec<LevelLightCone> {
    let Some(meta) = &level.scenario.structure_meta else { return Vec::new() };
    let of_active = meta.light_cones.iter().filter(|cone| level.active.contains(cone.bsp));
    of_active
        .filter_map(|cone| {
            let flag = level.scenario.cutscene_flags.get(cone.flag as usize)?;
            let position = [flag.position.x, flag.position.y, flag.position.z];
            let facing = [flag.facing.yaw, flag.facing.pitch, flag.facing.roll];
            Some(LevelLightCone {
                tag: cone.light_cone.clone(),
                transform: flag_transform(position, facing),
                color: [cone.color.red, cone.color.green, cone.color.blue],
                alpha: cone.color.alpha,
                length: cone.length,
                width: cone.width,
                intensity: cone.intensity,
                curve: cone.intensity_curve.clone(),
                bsp: cone.bsp,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn palette(settings: &[Option<u16>]) -> Vec<AtmospherePaletteEntry> {
        settings.iter().map(|&setting| AtmospherePaletteEntry { name: None, setting, tag: None }).collect()
    }

    #[test]
    fn atmosphere_setting_follows_get_atmosphere_setting() {
        // 040_voi's palette: basic_haze -> 0, rain -> 3.
        let p = palette(&[Some(0), Some(3)]);
        assert_eq!(atmosphere_setting_index(Some(1), &p, 7), Some(3));
        assert_eq!(atmosphere_setting_index(Some(0), &p, 7), Some(0));
        // NONE -> setting 0 when there is one, else nothing.
        assert_eq!(atmosphere_setting_index(None, &p, 7), Some(0));
        assert_eq!(atmosphere_setting_index(None, &p, 0), None);
        // A setting past the count, a palette entry past the palette, a
        // negative setting: nothing.
        assert_eq!(atmosphere_setting_index(Some(1), &p, 3), None);
        assert_eq!(atmosphere_setting_index(Some(2), &p, 7), None);
        assert_eq!(atmosphere_setting_index(Some(0), &palette(&[None]), 7), None);
    }

    fn light(shape: LightShape, bounds: BoundsRule, casts_shadow: bool) -> TagLight<'static> {
        let sphere = shape.reach();
        TagLight { shape, sphere, searched_sphere: sphere, size: 1.0, casts_shadow, falls_back: !casts_shadow, gel: None, bounds }
    }

    const X: [f32; 3] = [1.0, 0.0, 0.0];
    const Z: [f32; 3] = [0.0, 0.0, 1.0];

    /// A cutoff of 3 whose far end is 8 wide and 8 high: the corner is 3 out, 4
    /// across and 4 up.
    #[test]
    fn a_cone_reaches_to_its_far_corner() {
        let shape = LightShape::Frustum { near_width: 2.0, height_scale: 1.0, field_of_view: std::f32::consts::FRAC_PI_2, falloff: 3.0, cutoff: 3.0 };
        for rule in [BoundsRule::Halo2, BoundsRule::Halo3] {
            let light = light(shape, rule, false);
            let at = aim(&light, [0.0; 3], [X, Z], [9.0, 0.0, 0.0]);
            assert_eq!(at.target, [3.0, 0.0, 0.0]);
            assert!((light.bounds(&at, at.position, 0.5).radius - 41f32.sqrt()).abs() < 1e-4);
        }
        // Reach's lies about the cone: its apex is 1 behind the light.
        let light = light(shape, BoundsRule::Reach, false);
        let bounds = light.bounds(&aim(&light, [0.0; 3], [X, Z], [9.0, 0.0, 0.0]), [0.0; 3], 0.0);
        let rim = 0.5 * 4.0 * 2f32.sqrt();
        assert!((bounds.radius - rim).abs() < 1e-4 && (bounds.center[0] - (rim - 1.0)).abs() < 1e-4, "{bounds:?}");
    }

    /// Halo 3 Sapien `0x140966CC0` makes a `lightmaps only` light with a flare as
    /// it makes any other; the other games keep its flare alone.
    #[test]
    fn a_halo_3_lightmap_light_with_a_flare_shines() {
        assert!(!stands_for_its_flare(GameId::Halo3, true, true));
        assert!(!stands_for_its_flare(GameId::Halo3Odst, true, true));
        assert!(stands_for_its_flare(GameId::Halo2, true, true), "control");
    }

    #[test]
    fn a_light_turns_toward_its_target_and_steps_off_for_its_shadow() {
        let cone = LightShape::Frustum { near_width: 1.0, height_scale: 1.0, field_of_view: 1.0, falloff: 1.0, cutoff: 10.0 };
        // 90 degrees aside is more than a cone turns.
        let at = aim(&light(cone, BoundsRule::Halo3, false), [0.0; 3], [Z, X], [5.0, 0.0, 0.0]);
        assert_eq!((at.position, at.target), ([0.0; 3], [0.0, 0.0, 10.0]));
        let sphere = light(LightShape::Sphere { radius: 2.0 }, BoundsRule::Halo3, true);
        let at = aim(&sphere, [0.0; 3], [Z, X], [5.0, 0.0, 0.0]);
        assert_eq!((at.position, at.target), ([SHADOW_STEP, 0.0, 0.0], [2.0, 0.0, 0.0]));
        assert_eq!(sphere.bounds(&at, [0.5, 0.0, 0.0], 0.5), BoundingSphere { center: [0.5, 0.0, 0.0], radius: 2.5 });
        // Its target is its own place: along its forward.
        assert_eq!(aim(&sphere, [0.0; 3], [Z, X], [0.0; 3]).target, [0.0, 0.0, 2.0]);
    }

    #[test]
    fn a_lighting_info_light_looks_down_its_up() {
        let instance = |forward, up| Halo4LightInstance { forward, up, ..Halo4LightInstance::default() };
        assert_eq!(halo4_axes(&instance(X, [0.0, 0.0, 2.0])), ([0.0, 0.0, -1.0], X));
        // A forward that leans loses what lies along the light.
        let (forward, up) = halo4_axes(&instance([1.0, 0.0, 1.0], Z));
        assert_eq!(forward, [0.0, 0.0, -1.0]);
        assert!(dot(forward, up).abs() < 1e-6 && up[0] > 0.999, "{up:?}");
        assert_eq!(halo4_axes(&instance([0.0; 3], [0.0; 3])).0, [0.0, 0.0, -1.0]);
    }
}
