//! Halo CE's own part of a [`LevelAssembly`](crate::scenario::scenario_level_assembly::LevelAssembly):
//! what the game reads or computes when it loads the structure BSP, beyond the
//! [`Level`].
//!
//! - per BSP: the materials in draw order (lightmap, then material) with their
//!   lightmap page, shader type, the transparent submission data and whether
//!   they are a mirror; per cluster its sky, planar fog, weather, lens flare
//!   markers and mirrors; the surfaces and receivers of the structure's own
//!   read; the detail objects;
//! - the scenario's skies (fog blocks, lights with their flare directions) and
//!   every `fog` tag, postprocessed
//!   ([`render_fog_halo1`](crate::render::render_fog_halo1));
//! - the lights the created objects' definitions attach, postprocessed;
//! - the placed decals rebuilt as the game rebuilds them
//!   ([`structure_runtime_decals_halo1`](crate::structures::structure_runtime_decals_halo1));
//! - the weather systems the palettes name and the detail object collections of
//!   the scenario's palette.
//!
//! Per view, [`Halo1LevelAssembly::atmospheric_fog`] and
//! [`Halo1LevelAssembly::planar_fog`] give the fogs of a camera in a cluster,
//! [`Halo1LevelAssembly::fog_screen`] its fog screen,
//! [`Halo1LevelAssembly::weather_palette_for_view`] its weather and
//! [`halo1_render_camera_mirror`] the mirrored camera of a mirror.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::math::RealPlane3d;
use blam_tags::math::real_math::dot;
use blam_tags_definitions::runtime::{TagReference, fold};

use crate::effects::weather_halo1::WeatherSystemDefinition;
use crate::objects::object_definitions::ObjectDefinition;
use crate::render::render_fog_halo1::{AtmosphericFog, FogDefinition, FogScreen, PlanarFogSource, fog_definition_read};
use crate::render::render_objects_static_lighting_halo1::RenderLighting;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_layers::reference;
use crate::scenario::scenario_level_assembly::AssemblyJob;
use crate::scenario::scenario_zone_state::{Level, LevelError, LoadedBsp};
use crate::structures::detail_object_definitions_halo1::HaloCeCollection;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{Halo1StructureEnvironment, WeatherPaletteEntry, WeatherPolyhedron};
use crate::structures::structure_detail_objects_halo1::DetailObjects;
use crate::structures::structure_runtime_decals_halo1::{Halo1Decals, halo1_decal_inputs_load, halo1_decals};
use crate::structures::structures::StructureOwn;
use crate::structures::structures_halo1::{Halo1ReceiverBsp, Halo1SurfaceVisibility};
use crate::tag_files::Tags;
use crate::tag_files::tag_fields::has_flag_in_any;

/// A shader's type (the word the game sets at shader +36).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Halo1ShaderType {
    Environment,
    Model,
    TransparentGeneric,
    TransparentChicago,
    TransparentChicagoExtended,
    TransparentWater,
    TransparentGlass,
    TransparentMeter,
    TransparentPlasma,
    #[default]
    Unknown,
}

impl Halo1ShaderType {
    /// The type of a shader of group `group`.
    pub fn from_group(group: &str) -> Halo1ShaderType {
        match group {
            "shader_environment" => Halo1ShaderType::Environment,
            "shader_model" => Halo1ShaderType::Model,
            "shader_transparent_generic" => Halo1ShaderType::TransparentGeneric,
            "shader_transparent_chicago" => Halo1ShaderType::TransparentChicago,
            "shader_transparent_chicago_extended" => Halo1ShaderType::TransparentChicagoExtended,
            "shader_transparent_water" => Halo1ShaderType::TransparentWater,
            "shader_transparent_glass" => Halo1ShaderType::TransparentGlass,
            "shader_transparent_meter" => Halo1ShaderType::TransparentMeter,
            "shader_transparent_plasma" => Halo1ShaderType::TransparentPlasma,
            _ => Halo1ShaderType::Unknown,
        }
    }

    /// The game's type number (3–11; 0 unknown).
    pub fn number(self) -> u16 {
        match self {
            Halo1ShaderType::Environment => 3,
            Halo1ShaderType::Model => 4,
            Halo1ShaderType::TransparentGeneric => 5,
            Halo1ShaderType::TransparentChicago => 6,
            Halo1ShaderType::TransparentChicagoExtended => 7,
            Halo1ShaderType::TransparentWater => 8,
            Halo1ShaderType::TransparentGlass => 9,
            Halo1ShaderType::TransparentMeter => 10,
            Halo1ShaderType::TransparentPlasma => 11,
            Halo1ShaderType::Unknown => 0,
        }
    }

    /// `shader_type_is_transparent` (MCC `0x875ED0`): types 1 and 5–11.
    pub fn is_transparent(self) -> bool {
        matches!(self.number(), 1 | 5..=11)
    }

    /// `shader_type_is_lightmapped` (HCEX `0x837558E8`): types 3, 4, 9.
    pub fn is_lightmapped(self) -> bool {
        matches!(self.number(), 3 | 4 | 9)
    }
}

/// What the level reads from a structure material's shader.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo1ShaderFacts {
    pub shader_type: Halo1ShaderType,
    /// `decal` (generic, chicago, chicago extended, glass, meter): drawn at
    /// submission in pass 14, unsorted, depth biased.
    pub decal: bool,
    /// `draw before water` (generic, chicago, chicago extended).
    pub draw_before_water: bool,
    /// Water `draw before fog`: drawn before the fog pass.
    pub water_draw_before_fog: bool,
    /// `shader_environment` reflection `dynamic mirror`, or glass reflection
    /// type `dynamic mirror` (`shader_is_mirror`, HCEX `0x83755798`).
    pub mirror: bool,
    /// `shader_environment` `alpha-tested`: the bump map's alpha cuts it out.
    pub alpha_tested: bool,
}

/// One structure material, in draw order (lightmap → material).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1Material {
    /// Its `lightmaps` element.
    pub lightmap: u16,
    /// The lightmap page (`lightmaps[].bitmap`); `None` for the unlit
    /// element or a BSP with no lightmap group.
    pub lightmap_bitmap: Option<u16>,
    pub shader: Option<TagReference>,
    pub shader_facts: Halo1ShaderFacts,
    /// Image index for every texture of the shader is this modulo the
    /// bitmap's count.
    pub shader_permutation: i16,
    /// Flag `coplanar`: [`Self::plane`] goes to the transparent draw.
    pub coplanar: bool,
    pub fog_plane: bool,
    /// The transparent sort key's point.
    pub centroid: [f32; 3],
    pub plane: [f32; 4],
    /// The baked `render_lighting` transparent surfaces draw with.
    pub lighting: RenderLighting,
    pub breakable_surface: i16,
}

/// A cluster's planar fog (`clusters[].fog`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Halo1ClusterFog {
    #[default]
    None,
    /// Bit 15 set: a `fog planes` index.
    Plane(u16),
    /// A `fog regions` index (the whole cluster is in it).
    Region(u16),
}

impl Halo1ClusterFog {
    /// The stored short.
    pub fn from_stored(v: i16) -> Halo1ClusterFog {
        if v == -1 {
            Halo1ClusterFog::None
        } else if v < 0 {
            Halo1ClusterFog::Plane((v as u16) & 0x7FFF)
        } else {
            Halo1ClusterFog::Region(v as u16)
        }
    }
}

/// One mirror of a cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1Mirror {
    pub plane: [f32; 4],
    pub shader: Option<TagReference>,
    pub vertices: Vec<[f32; 3]>,
}

/// What a cluster says about drawing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo1Cluster {
    /// A scenario `skies` index; `None`: no sky visible ("indoor").
    pub sky: Option<u16>,
    pub fog: Halo1ClusterFog,
    /// A `weather palette` index.
    pub weather: Option<u16>,
    /// `(first lens flare marker index, count)`.
    pub lens_flare_markers: (u16, u16),
    pub mirrors: Vec<Halo1Mirror>,
}

/// One `fog planes` element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1FogPlane {
    pub front_region: Option<u16>,
    /// `(n, d)`.
    pub plane: [f32; 4],
}

/// One `fog regions` element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Halo1FogRegion {
    pub fog_palette: Option<u16>,
    pub weather_palette: Option<u16>,
}

/// One baked lens flare marker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1LensFlareMarker {
    pub position: [f32; 3],
    /// The direction bytes × 1/127, normalized.
    pub direction: [f32; 3],
    /// A [`Halo1StructureEnvironment::lens_flares`] index.
    pub lens_flare: u8,
}

/// One active BSP's data: what the BSP tag says ([`Halo1StructureEnvironment`],
/// which this derefs to) and what the tags it names add.
#[derive(Debug, Clone)]
pub struct Halo1BspAssembly {
    pub index: BspIndex,
    pub sbsp: Option<TagReference>,
    pub environment: Arc<Halo1StructureEnvironment>,
    /// The environment's, with their shaders' facts.
    pub materials: Vec<Halo1Material>,
    pub surface_visibility: Arc<Halo1SurfaceVisibility>,
    pub receiver_bsp: Arc<Halo1ReceiverBsp>,
    /// Per `fog palette` entry: a [`Halo1LevelAssembly::fogs`] index.
    pub fog_palette: Vec<Option<usize>>,
    pub weather_palette: Vec<WeatherPaletteEntry>,
    /// Per weather palette entry: a [`Halo1LevelAssembly::weather_systems`]
    /// index.
    pub weather_systems: Vec<Option<usize>>,
    pub weather_polyhedra: Arc<[WeatherPolyhedron]>,
    /// Each moved up by its collection's `global z offset`; none without a
    /// palette.
    pub detail_objects: Arc<DetailObjects>,
}

impl Deref for Halo1BspAssembly {
    type Target = Halo1StructureEnvironment;

    fn deref(&self) -> &Halo1StructureEnvironment {
        &self.environment
    }
}

/// One `sky.lights` element.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1SkyLight {
    pub lens_flare: Option<TagReference>,
    pub lens_flare_marker_name: String,
    /// `vector3d_from_euler_angles2d(direction)`: the flare sits at `camera +
    /// direction × 1023.875`.
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub power: f32,
}

/// The distance of a sky light's flare from the camera.
pub const SKY_LIGHT_FLARE_DISTANCE: f32 = 1023.875;

/// A scenario sky.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1Sky {
    pub tag: TagReference,
    pub model: Option<TagReference>,
    pub animation_graph: Option<TagReference>,
    pub outdoor_fog: AtmosphericFog,
    pub indoor_fog: AtmosphericFog,
    /// `indoor fog screen`, a [`Halo1LevelAssembly::fogs`] index.
    pub indoor_fog_screen: Option<usize>,
    /// `(animation index, period seconds)`.
    pub animations: Vec<(i16, f32)>,
    pub lights: Vec<Halo1SkyLight>,
}

/// A `light` tag after its block proc (MCC `0x7F83C0`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo1LightDefinition {
    pub tag: TagReference,
    /// Flag `dynamic`: it lights structure (passes 8, 12) and objects.
    pub dynamic: bool,
    pub no_specular: bool,
    pub dont_light_own_object: bool,
    pub radius: f32,
    pub radius_modifier: (f32, f32),
    pub falloff_angle: f32,
    pub cutoff_angle: f32,
    /// `cos(falloff)`, `cos(cutoff)`, or −1 both without a cone.
    pub cos_falloff: f32,
    pub cos_cutoff: f32,
    /// `(a, r, g, b)`.
    pub color_lower: [f32; 4],
    pub color_upper: [f32; 4],
    pub primary_cube_map: Option<TagReference>,
    pub secondary_cube_map: Option<TagReference>,
    pub lens_flare: Option<TagReference>,
    pub intensity: f32,
    pub color: [f32; 3],
    /// `duration` × 30.
    pub duration_ticks: f32,
}

impl Halo1LightDefinition {
    /// The spot terms of c16.w / c17.w: `(0, 1)` without a cone,
    /// else `(1/(p − q), −q/(p − q))`.
    pub fn spot_terms(&self) -> (f32, f32) {
        let (p, q) = (self.cos_falloff, self.cos_cutoff);
        if p == -1.0 || p == q { (0.0, 1.0) } else { (1.0 / (p - q), -q / (p - q)) }
    }
}

/// One type of a detail object collection.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1DetailType {
    pub name: String,
    pub sequence_index: i16,
    pub near_fade_distance: f32,
    pub far_fade_distance: f32,
    pub size: f32,
    pub minimum_color: [f32; 3],
    pub maximum_color: [f32; 3],
    /// The sprite plate's sprites before this type's sequence, in sequence
    /// order (the c29 table's base), as the collection's load step (MCC
    /// `0x5A9200`) counts them.
    pub first_frame: usize,
    pub frame_count: usize,
}

/// A `detail_object_collection` of the scenario palette.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1DetailCollection {
    pub tag: TagReference,
    /// `collection type`: screen-facing (vertex shader type 0) or not.
    pub screen_facing: bool,
    pub sprite_plate: Option<TagReference>,
    pub types: Vec<Halo1DetailType>,
}

/// What drawing a Halo CE level needs beyond the [`Level`] and the common
/// assembly.
#[derive(Debug, Clone, Default)]
pub struct Halo1LevelAssembly {
    /// By [`Level::bsps`].
    pub bsps: Vec<Halo1BspAssembly>,
    /// Per scenario sky; `None` when its tag would not read.
    pub skies: Vec<Option<Halo1Sky>>,
    /// Every `fog` tag the level names, postprocessed.
    pub fogs: Vec<FogDefinition>,
    pub weather_systems: Vec<Arc<WeatherSystemDefinition>>,
    /// Every light the definitions of the created objects attach, once, in the
    /// order of [`Level::objects`].
    pub lights: Vec<Halo1LightDefinition>,
    pub decals: Halo1Decals,
    /// Per scenario `detail object collection palette` entry.
    pub detail_collections: Vec<Option<Halo1DetailCollection>>,
    /// `scenario.flags` `color correction (ntsc->srgb)`: the final blit's
    /// `c.x`.
    pub color_correction: bool,
    /// `scenario.flags` `cortana hack`: flagged transparent groups sort last.
    pub cortana_hack: bool,
}

/// The cluster a camera at `p` is in (`structure_visibility_find_camera` MCC
/// `0x896040`): the leaf of the loaded BSP, then its cluster. The game keeps
/// the last valid leaf when the camera leaves the BSP; a caller does that by
/// keeping the last answer.
pub fn halo1_camera_cluster(level: &Level, p: [f32; 3]) -> Option<ClusterReference> {
    level.cluster_at(p)
}

/// A mirrored camera (`render_camera_mirror` MCC `0x829370`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1MirrorCamera {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// Negated after the reflection: the image in the mirror target is
    /// upside down, which the reflection pass's screen lookup undoes.
    pub up: [f32; 3],
    /// The near plane: the mirror's own plane `(n, d)` (`z_near` 0).
    pub clip_plane: [f32; 4],
}

/// The camera a mirror of plane `(n, d)` renders from.
pub fn halo1_render_camera_mirror(position: [f32; 3], forward: [f32; 3], up: [f32; 3], plane: [f32; 4]) -> Halo1MirrorCamera {
    let original = plane;
    let mut n = [plane[0], plane[1], plane[2]];
    let mut d = plane[3];
    if dot(forward, n).abs() < 0.0125 {
        let h = dot(n, position) - d;
        let on = [0, 1, 2].map(|k| position[k] - h * n[k]);
        let tilted = [0, 1, 2].map(|k| n[k] + forward[k] * 0.005_859_375);
        let len = dot(tilted, tilted).sqrt();
        if len > 0.0 {
            n = tilted.map(|c| c / len);
        }
        d = dot(n, on);
    }
    let h = dot(n, position) - d;
    let reflect = |v: [f32; 3]| {
        let k = 2.0 * dot(v, n);
        [v[0] - k * n[0], v[1] - k * n[1], v[2] - k * n[2]]
    };
    let up_reflected = reflect(up);
    Halo1MirrorCamera {
        position: [0, 1, 2].map(|k| position[k] - 2.0 * h * n[k]),
        forward: reflect(forward),
        up: up_reflected.map(|c| -c),
        clip_plane: original,
    }
}

/// What the transparent sort compares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1TransparentKey {
    /// A generic, chicago or chicago extended shader with `draw before
    /// water`.
    pub draw_before_water: bool,
    pub water: bool,
    pub first_person: bool,
    /// `−dot(forward, centroid − camera)`: ascending is farthest first.
    pub z_sort: f32,
    /// The object an effect on the group comes from (its active camouflage);
    /// 0 for the structure and for an object without one.
    pub effect_object: u32,
    /// The group carries the cortana-hack byte (with the scenario flag).
    pub cortana: bool,
}

/// `z_sort` of a transparent group at `centroid`.
pub fn halo1_z_sort(camera: [f32; 3], forward: [f32; 3], centroid: [f32; 3]) -> f32 {
    -(forward[0] * (centroid[0] - camera[0]) + forward[1] * (centroid[1] - camera[1]) + forward[2] * (centroid[2] - camera[2]))
}

/// The comparator of `rasterizer_transparent_geometry_draw`
/// (`transparent_geometry_group_sorted_indices_cmpfn`, tag_test `0x83D720`):
/// cortana-hack groups last, then `draw before water` first, water next,
/// first person last, then far to near.
///
/// Of two waters, or two `draw before water` groups, it says that whichever
/// it is asked about first goes first. That is no order, so a list sorts as
/// the game's only through the game's own sort,
/// [`crt_qsort`](blam_tags::sort::crt_qsort).
pub fn halo1_transparent_order(a: &Halo1TransparentKey, b: &Halo1TransparentKey) -> Ordering {
    if a.cortana != b.cortana {
        return a.cortana.cmp(&b.cortana);
    }
    if a.draw_before_water {
        return Ordering::Less;
    }
    if b.draw_before_water {
        return Ordering::Greater;
    }
    if a.water {
        return Ordering::Less;
    }
    if b.water {
        return Ordering::Greater;
    }
    a.first_person
        .cmp(&b.first_person)
        .then(a.z_sort.partial_cmp(&b.z_sort).unwrap_or(Ordering::Equal))
        .then(a.effect_object.cmp(&b.effect_object))
}

impl Halo1LevelAssembly {
    /// Active BSP `index`'s data.
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo1BspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// A cluster and the active BSP that contains it.
    pub fn cluster(&self, c: ClusterReference) -> Option<(&Halo1BspAssembly, &Halo1Cluster)> {
        let b = self.bsp(c.bsp)?;
        Some((b, b.clusters.get(usize::from(c.cluster))?))
    }

    /// The [`Self::fogs`] index of a BSP's fog region's fog.
    fn region_fog_index(b: &Halo1BspAssembly, region: u16) -> Option<usize> {
        let palette = b.fog_regions.get(usize::from(region))?.fog_palette?;
        b.fog_palette.get(usize::from(palette)).copied().flatten()
    }

    /// The fog tag of a BSP's fog region.
    fn region_fog(&self, b: &Halo1BspAssembly, region: u16) -> Option<&FogDefinition> {
        self.fogs.get(Self::region_fog_index(b, region)?)
    }

    /// The planar fog of a cluster (`structure_get_planar_fog` MCC
    /// `0x8977E0`): a fog plane's front region, or the region the cluster is
    /// in, through the fog palette.
    pub fn planar_fog(&self, c: ClusterReference) -> Option<(PlanarFogSource, &FogDefinition)> {
        let (b, cluster) = self.cluster(c)?;
        match cluster.fog {
            Halo1ClusterFog::None => None,
            Halo1ClusterFog::Plane(i) => {
                let plane = b.fog_planes.get(usize::from(i))?;
                let fog_index = Self::region_fog_index(b, plane.front_region?)?;
                let fog = self.fogs.get(fog_index)?;
                let p = plane.plane;
                Some((PlanarFogSource::Plane { plane: RealPlane3d { i: p[0], j: p[1], k: p[2], d: p[3] }, fog: fog_index }, fog))
            }
            Halo1ClusterFog::Region(r) => {
                let index = Self::region_fog_index(b, r)?;
                Some((PlanarFogSource::Region { fog: index }, self.fogs.get(index)?))
            }
        }
    }

    /// The sky a camera in cluster `c` uses for its atmospheric fog
    /// (`scenario_get_atmospheric_fog`): the cluster's sky, else `skies[0]`;
    /// and whether the cluster sees a sky.
    pub fn atmospheric_fog(&self, c: Option<ClusterReference>) -> (AtmosphericFog, bool) {
        let visible = c.and_then(|c| self.cluster(c)).and_then(|(_, cl)| cl.sky);
        let sky = self.skies.get(usize::from(visible.unwrap_or(0))).and_then(Option::as_ref);
        match (sky, visible.is_some()) {
            (Some(s), true) => (s.outdoor_fog, true),
            (Some(s), false) => (s.indoor_fog, false),
            (None, seen) => (AtmosphericFog::default(), seen),
        }
    }

    /// The sky drawn for a camera in cluster `c` (`render.visible_sky_index`);
    /// the game draws it only when it has a model.
    pub fn visible_sky(&self, c: ClusterReference) -> Option<&Halo1Sky> {
        let (_, cluster) = self.cluster(c)?;
        self.skies.get(usize::from(cluster.sky?))?.as_ref()
    }

    /// The fog screen of a camera in cluster `c`: the planar
    /// fog's tag whenever the cluster has planar fog; else the `indoor fog
    /// screen` of `skies[0]`, whose density is the external intensity (1
    /// when the cluster sees no sky).
    pub fn fog_screen(&self, c: Option<ClusterReference>) -> Option<(&FogScreen, Option<f32>)> {
        if let Some((_, fog)) = c.and_then(|c| self.planar_fog(c)) {
            return Some((&fog.screen, None));
        }
        let sky0 = self.skies.first()?.as_ref()?;
        let fog = self.fogs.get(sky0.indoor_fog_screen?)?;
        let indoor = c.and_then(|c| self.cluster(c)).is_none_or(|(_, cl)| cl.sky.is_none());
        Some((&fog.screen, Some(if indoor { 1.0 } else { 0.0 })))
    }

    /// The weather palette entry a camera at `camera` in cluster `c` sees, and
    /// whether it is under water (MCC `0x4B4240`): the entry of the fog region
    /// it stands in, else the cluster's. It stands in a fog plane's front region
    /// while it is under the plane, a water's plane lowered by its `distance to
    /// water plane`.
    pub fn weather_palette_for_view(&self, c: ClusterReference, camera: [f32; 3]) -> (Option<u16>, bool) {
        let Some((b, cluster)) = self.cluster(c) else { return (None, false) };
        let region = match cluster.fog {
            Halo1ClusterFog::None => None,
            Halo1ClusterFog::Region(region) => Some(region),
            Halo1ClusterFog::Plane(i) => b.fog_planes.get(usize::from(i)).and_then(|p| {
                let region = p.front_region?;
                let water = self.region_fog(b, region).filter(|fog| fog.is_water).map_or(0.0, |fog| fog.distance_to_water_plane);
                let [i, j, k, d] = p.plane;
                (dot([i, j, k], camera) - d + water < 0.0).then_some(region)
            }),
        };
        let Some((region, index)) = region.and_then(|index| Some((b.fog_regions.get(usize::from(index))?, index))) else {
            return (cluster.weather, false);
        };
        (region.weather_palette.or(cluster.weather), self.region_fog(b, index).is_some_and(|fog| fog.is_water))
    }
}

// ---------------------------------------------------------------- reading

fn shader_facts(root: &TagStruct<'_>, group: &str) -> Halo1ShaderFacts {
    let shader_type = Halo1ShaderType::from_group(group);
    let transparent_flags = matches!(
        shader_type,
        Halo1ShaderType::TransparentGeneric | Halo1ShaderType::TransparentChicago | Halo1ShaderType::TransparentChicagoExtended
    );
    let decal_flag = transparent_flags || matches!(shader_type, Halo1ShaderType::TransparentGlass | Halo1ShaderType::TransparentMeter);
    let has = |name: &str| root.has_flag("flags", name);
    Halo1ShaderFacts {
        shader_type,
        decal: decal_flag && has("decal"),
        draw_before_water: transparent_flags && has("draw before water"),
        water_draw_before_fog: shader_type == Halo1ShaderType::TransparentWater && has("draw before fog"),
        mirror: match shader_type {
            Halo1ShaderType::Environment => has_flag_in_any(*root, "flags", "dynamic mirror"),
            Halo1ShaderType::TransparentGlass => fold(&root.option("reflection type")) == fold("dynamic mirror"),
            Halo1ShaderType::Model
            | Halo1ShaderType::TransparentGeneric
            | Halo1ShaderType::TransparentChicago
            | Halo1ShaderType::TransparentChicagoExtended
            | Halo1ShaderType::TransparentWater
            | Halo1ShaderType::TransparentMeter
            | Halo1ShaderType::TransparentPlasma
            | Halo1ShaderType::Unknown => false,
        },
        alpha_tested: shader_type == Halo1ShaderType::Environment && has("alpha-tested"),
    }
}

/// Things made from tags, each tag once, in the order they were first asked
/// for.
struct Once<T> {
    list: Vec<T>,
    index: HashMap<String, Option<usize>>,
}

impl<T> Default for Once<T> {
    fn default() -> Self {
        Self { list: Vec::new(), index: HashMap::new() }
    }
}

impl<T> Once<T> {
    /// The place in `list` of what `make` makes of the tag `r`; `None` for one
    /// that does not read, which is not asked for again.
    fn of(&mut self, r: &TagReference, make: impl FnOnce() -> Option<T>) -> Option<usize> {
        let key = r.path.to_ascii_lowercase();
        if let Some(&known) = self.index.get(&key) {
            return known;
        }
        let place = make().map(|made| {
            self.list.push(made);
            self.list.len() - 1
        });
        self.index.insert(key, place);
        place
    }
}

/// The tags more than one BSP or sky names.
struct Reader<'a> {
    tags: &'a Tags,
    /// Shaders of two groups may share a name.
    shaders: HashMap<(Option<u32>, String), Halo1ShaderFacts>,
    fogs: Once<FogDefinition>,
    weather: Once<Arc<WeatherSystemDefinition>>,
}

impl Reader<'_> {
    /// Its type is the reference's group, so a shader that does not read keeps
    /// it.
    fn shader(&mut self, r: &TagReference) -> Halo1ShaderFacts {
        let tags = self.tags;
        *self.shaders.entry((r.group, r.path.to_ascii_lowercase())).or_insert_with(|| {
            let group = r.group.and_then(|group| tags.group_name(group)).unwrap_or_default();
            match tags.noted(tags.tag(r)) {
                Some(tag) => shader_facts(&tag.root(), &group),
                None => Halo1ShaderFacts { shader_type: Halo1ShaderType::from_group(&group), ..Halo1ShaderFacts::default() },
            }
        })
    }

    fn fog(&mut self, r: &TagReference) -> Option<usize> {
        let tags = self.tags;
        self.fogs.of(r, || Some(fog_definition_read(r.clone(), &tags.noted(tags.tag(r))?.root())))
    }

    fn weather_system(&mut self, r: &TagReference) -> Option<usize> {
        let tags = self.tags;
        self.weather.of(r, || tags.noted(tags.runtime::<WeatherSystemDefinition>(r, &())))
    }

    /// `z_offsets`: by entry of the scenario's `detail object collection
    /// palette`.
    fn bsp(&mut self, level: &Level, bsp: &LoadedBsp, z_offsets: &[f32]) -> Halo1BspAssembly {
        let parts = &bsp.structure.parts;
        let environment = parts.palettes.halo1.clone().unwrap_or_default();
        let materials = environment
            .materials
            .iter()
            .map(|material| Halo1Material { shader_facts: material.shader.as_ref().map(|r| self.shader(r)).unwrap_or_default(), ..material.clone() })
            .collect();
        let (surface_visibility, receiver_bsp) = match &bsp.structure.own {
            StructureOwn::Halo1(own) => (Arc::clone(&own.visibility), Arc::clone(&own.receivers)),
            StructureOwn::None | StructureOwn::Halo2(_) => Default::default(),
        };
        let weather_palette = parts.palettes.weather.clone();
        Halo1BspAssembly {
            index: bsp.index,
            sbsp: level.scenario.bsps.get(usize::from(bsp.index)).and_then(|entry| entry.structure.clone()),
            materials,
            surface_visibility,
            receiver_bsp,
            fog_palette: environment.fogs.iter().map(|fog| self.fog(fog.as_ref()?)).collect(),
            weather_systems: weather_palette.iter().map(|entry| self.weather_system(entry.particle_system.as_ref()?)).collect(),
            weather_palette,
            weather_polyhedra: Arc::clone(&parts.palettes.weather_polyhedra),
            detail_objects: parts.decorators.with_palette(z_offsets),
            environment,
        }
    }

    fn sky(&mut self, r: &TagReference) -> Option<Halo1Sky> {
        let tag = self.tags.noted(self.tags.tag(r))?;
        let root = tag.root();
        Some(Halo1Sky {
            tag: r.clone(),
            // Some of the kit's skies keep the group of the older `model`;
            // every model of Halo CE is a `gbxmodel` (as the sky object reads
            // it, `object_placement::sky_model`).
            model: reference(root, "model").map(|model| TagReference { group: Some(u32::from_be_bytes(*b"mod2")), ..model }),
            animation_graph: reference(root, "animation_graph"),
            outdoor_fog: sky_fog(AtmosphericFog::read(&root, "outdoor fog ")),
            indoor_fog: sky_fog(AtmosphericFog::read(&root, "indoor fog ")),
            indoor_fog_screen: reference(root, "indoor fog screen").and_then(|fog| self.fog(&fog)),
            animations: root.elements("animations").iter().map(|a| (a.int_or("animation index", -1) as i16, a.real("period"))).collect(),
            lights: root.elements("lights").iter().map(sky_light_read).collect(),
        })
    }
}

/// The sky's load step (MCC `0x5A6DA0`): a maximum density of 0 is 1. The view
/// setup (`0x504B40`) then ends the visibility walk at the fog's opaque
/// distance. A `fog` tag keeps its 0.
fn sky_fog(stored: AtmosphericFog) -> AtmosphericFog {
    AtmosphericFog { maximum_density: if stored.maximum_density == 0.0 { 1.0 } else { stored.maximum_density }, ..stored }
}

fn sky_light_read(l: &TagStruct<'_>) -> Halo1SkyLight {
    let a = l.read_euler2d("direction");
    let (yaw, pitch) = (f64::from(a.yaw), f64::from(a.pitch));
    Halo1SkyLight {
        lens_flare: reference(*l, "lens flare"),
        lens_flare_marker_name: l.string_id("lens flare marker name").to_owned(),
        direction: [(yaw.cos() * pitch.cos()) as f32, (yaw.sin() * pitch.cos()) as f32, pitch.sin() as f32],
        color: l.rgb("color"),
        power: l.real("power"),
    }
}

/// A `light` tag's root through its block proc (MCC `0x7F83C0`).
pub fn halo1_light_definition_read(tag: TagReference, root: &TagStruct<'_>) -> Halo1LightDefinition {
    use std::f32::consts::PI;
    let has = |name: &str| root.has_flag("flags", name);
    let radius = root.real("radius");
    let (mut falloff, mut cutoff) = (root.real("falloff angle"), root.real("cutoff angle"));
    if cutoff < 0.0001 {
        falloff = PI;
        cutoff = PI;
    }
    cutoff = cutoff.min(PI);
    falloff = falloff.min(PI);
    if falloff > cutoff {
        falloff = 0.0;
    }
    let [least, most] = root.bounds("radius modifier");
    // `(a, r, g, b)`.
    let color = |name: &str| {
        let [r, g, b, a] = root.argb(name);
        [a, r, g, b]
    };
    let (mut lower, mut upper) = (color("color lower bound"), color("color upper bound"));
    if lower[1..].iter().chain(&upper[1..]).all(|&c| c < 0.0001) {
        lower = [lower[0], 1.0, 1.0, 1.0];
        upper = [upper[0], 1.0, 1.0, 1.0];
    }
    lower = lower.map(|c| c.clamp(0.0, 1.0));
    let (cos_falloff, cos_cutoff) = if falloff < PI { (f64::from(falloff).cos() as f32, f64::from(cutoff).cos() as f32) } else { (-1.0, -1.0) };
    Halo1LightDefinition {
        dynamic: has("dynamic"),
        no_specular: has("no specular"),
        dont_light_own_object: has("don't light own object"),
        radius: if radius == 0.0 { 1.0 } else { radius },
        radius_modifier: if least < 0.0001 && most < 0.0001 { (1.0, 1.0) } else { (least, most) },
        falloff_angle: falloff,
        cutoff_angle: cutoff,
        cos_falloff,
        cos_cutoff,
        color_lower: lower,
        color_upper: upper,
        primary_cube_map: reference(*root, "primary cube map"),
        secondary_cube_map: reference(*root, "secondary cube map"),
        lens_flare: reference(*root, "lens flare"),
        intensity: root.real("intensity"),
        color: root.rgb("color"),
        duration_ticks: root.real("duration") * 30.0,
        tag,
    }
}

/// A collection of the scenario's palette, and its `global z offset`.
fn detail_collection(r: &TagReference, tags: &Tags) -> Option<(Halo1DetailCollection, f32)> {
    let form = tags.noted(tags.runtime::<HaloCeCollection>(r, &()))?;
    let types = form
        .types
        .iter()
        .map(|kind| Halo1DetailType {
            name: kind.name.clone(),
            sequence_index: i16::try_from(kind.sequence).unwrap_or(0),
            near_fade_distance: kind.near_fade,
            far_fade_distance: kind.far_fade,
            size: kind.size,
            minimum_color: kind.colors[0],
            maximum_color: kind.colors[1],
            first_frame: kind.first_frame,
            frame_count: kind.frame_count,
        })
        .collect();
    let collection = Halo1DetailCollection { tag: r.clone(), screen_facing: form.screen_facing, sprite_plate: Some(form.sprite_plate.clone()), types };
    Some((collection, form.z_offset))
}

/// Every `light` the definitions of the created objects attach, each once.
fn attached_light_definitions(level: &Level, tags: &Tags) -> Vec<Halo1LightDefinition> {
    let mut lights = Once::default();
    let mut definitions: Once<()> = Once::default();
    for object in level.objects.iter().filter(|object| !object.gone) {
        let Some(definition) = level.scenario.placements.get(object.placement as usize).and_then(|placement| placement.definition.as_ref()) else { continue };
        definitions.of(definition, || {
            let form = tags.noted(tags.runtime::<ObjectDefinition>(definition, &()))?;
            for attachment in &form.attachments {
                let r = &attachment.tag;
                if r.group == Some(u32::from_be_bytes(*b"ligh")) {
                    lights.of(r, || Some(halo1_light_definition_read(r.clone(), &tags.noted(tags.tag(r))?.root())));
                }
            }
            Some(())
        });
    }
    lights.list
}

/// Halo CE's own part. The BSPs, skies and object definitions are read already
/// or read here once each.
pub(super) fn halo1_level_assembly(job: &mut AssemblyJob<'_>) -> Result<Halo1LevelAssembly, LevelError> {
    let (level, tags) = (job.level, job.tags);
    let palette = level.scenario.detail_objects.iter().map(|r| match r.as_ref().and_then(|r| detail_collection(r, tags)) {
        Some((collection, z_offset)) => (Some(collection), z_offset),
        None => (None, 0.0),
    });
    let (detail_collections, z_offsets): (Vec<_>, Vec<f32>) = palette.unzip();
    job.done("detail object palette")?;

    let mut reader = Reader { tags, shaders: HashMap::new(), fogs: Once::default(), weather: Once::default() };
    let bsps: Vec<Halo1BspAssembly> = level.bsps.iter().map(|bsp| reader.bsp(level, bsp, &z_offsets)).collect();
    let refused = bsps.iter().filter(|bsp| bsp.detail_objects.refused).count();
    if refused > 0 {
        job.notes.push(format!("the detail objects of {refused} BSPs are left out: their cells, instances or counts, or the scenario's palette, are empty"));
    }
    job.done("structure materials, fog and weather")?;

    let skies = level.scenario.skies.iter().map(|sky| reader.sky(sky.sky.as_ref()?)).collect();
    job.done("skies")?;

    let lights = attached_light_definitions(level, tags);
    job.done("attached lights")?;

    let decals = if tags.rules().scenario.steps.decals {
        let mut inputs = halo1_decal_inputs_load(tags, level);
        job.notes.append(&mut inputs.warnings);
        halo1_decals(level, &inputs)
    } else {
        Halo1Decals::default()
    };
    job.done("decals")?;

    let flags = level.scenario.settings.flags;
    Ok(Halo1LevelAssembly {
        bsps,
        skies,
        fogs: reader.fogs.list,
        weather_systems: reader.weather.list,
        lights,
        decals,
        detail_collections,
        color_correction: flags.color_correction,
        cortana_hack: flags.cortana_hack,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cluster_fog_short_decodes_three_ways() {
        assert_eq!(Halo1ClusterFog::from_stored(-1), Halo1ClusterFog::None);
        assert_eq!(Halo1ClusterFog::from_stored(0x8001u16 as i16), Halo1ClusterFog::Plane(1));
        assert_eq!(Halo1ClusterFog::from_stored(0), Halo1ClusterFog::Region(0));
    }

    #[test]
    fn shader_types_follow_the_game_tables() {
        assert!(!Halo1ShaderType::Environment.is_transparent());
        assert!(Halo1ShaderType::Environment.is_lightmapped());
        assert!(Halo1ShaderType::TransparentGlass.is_transparent() && Halo1ShaderType::TransparentGlass.is_lightmapped());
        assert!(Halo1ShaderType::TransparentGeneric.is_transparent() && !Halo1ShaderType::TransparentGeneric.is_lightmapped());
        assert_eq!(Halo1ShaderType::from_group("shader_transparent_water").number(), 8);
    }

    #[test]
    fn a_mirror_reflects_the_camera_through_its_plane() {
        // A floor at z = 10, the camera 2 above it looking down and ahead.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let m = halo1_render_camera_mirror([0.0, 0.0, 12.0], [s, 0.0, -s], [s, 0.0, s], [0.0, 0.0, 1.0, 10.0]);
        assert!((m.position[2] - 8.0).abs() < 1e-5);
        assert!((m.forward[2] - s).abs() < 1e-6 && (m.forward[0] - s).abs() < 1e-6);
        // The up vector is reflected and negated.
        assert!((m.up[2] - s).abs() < 1e-6 && (m.up[0] + s).abs() < 1e-6);
        assert_eq!(m.clip_plane, [0.0, 0.0, 1.0, 10.0]);
    }

    #[test]
    fn the_transparent_sort_puts_water_after_draw_before_water_and_far_first() {
        let key = |draw_before_water, water, z_sort| Halo1TransparentKey { draw_before_water, water, first_person: false, z_sort, effect_object: 0, cortana: false };
        // The game sorts a list of indices.
        let sorted = |keys: &[Halo1TransparentKey]| {
            let mut order: Vec<usize> = (0..keys.len()).collect();
            blam_tags::sort::crt_qsort(&mut order, |&a, &b| halo1_transparent_order(&keys[a], &keys[b]));
            order
        };
        let list = [key(false, false, 5.0), key(false, true, 9.0), key(true, false, 9.0), key(false, false, -3.0)];
        assert_eq!(sorted(&list), [2, 1, 3, 0]);
        // Two waters are never ordered by depth: alone they change places,
        // whichever is nearer.
        let (near, far) = (key(false, true, 9.0), key(false, true, -9.0));
        assert_eq!(sorted(&[near, far]), [1, 0]);
        assert_eq!(sorted(&[far, near]), [1, 0]);
        // What draws after them decides too: queued before them, it changes
        // places with the last water first, and the waters keep their order.
        let glass = key(false, false, 0.0);
        assert_eq!(sorted(&[near, far, glass]), [1, 0, 2]);
        assert_eq!(sorted(&[glass, near, far]), [1, 2, 0]);
        // The cortana hack goes before every other rule, and the first
        // person's groups after the world's.
        let hacked = Halo1TransparentKey { cortana: true, ..key(true, false, -9.0) };
        let hand = Halo1TransparentKey { first_person: true, ..key(false, false, -9.0) };
        assert_eq!(sorted(&[hacked, hand, glass]), [2, 1, 0]);
        // Behind the camera sorts first: z_sort = −dot(forward, centroid − camera).
        assert_eq!(halo1_z_sort([0.0; 3], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]), -10.0);
    }

    #[test]
    fn a_light_without_a_cone_has_no_spot_terms() {
        let none = Halo1LightDefinition { cos_falloff: -1.0, cos_cutoff: -1.0, ..Halo1LightDefinition::default() };
        assert_eq!(none.spot_terms(), (0.0, 1.0));
        let cone = Halo1LightDefinition { cos_falloff: 0.9, cos_cutoff: 0.5, ..Halo1LightDefinition::default() };
        let (a, b) = cone.spot_terms();
        assert!((a - 2.5).abs() < 1e-5 && (b + 1.25).abs() < 1e-5);
    }

    #[test]
    fn a_fog_region_overrides_the_cluster_weather() {
        let cluster = |fog| Halo1Cluster { fog, weather: Some(0), ..Halo1Cluster::default() };
        let plane = |region| Halo1FogPlane { front_region: Some(region), plane: [0.0, 0.0, 1.0, 0.0] };
        let environment = Halo1StructureEnvironment {
            clusters: [Halo1ClusterFog::None, Halo1ClusterFog::Region(0), Halo1ClusterFog::Region(1), Halo1ClusterFog::Plane(0), Halo1ClusterFog::Plane(1)]
                .into_iter()
                .map(cluster)
                .collect(),
            fog_planes: vec![plane(0), plane(1)],
            fog_regions: vec![
                Halo1FogRegion { fog_palette: None, weather_palette: Some(1) },
                Halo1FogRegion { fog_palette: Some(0), weather_palette: None },
            ],
            ..Halo1StructureEnvironment::default()
        };
        let level = Halo1LevelAssembly {
            bsps: vec![Halo1BspAssembly {
                index: 0,
                sbsp: None,
                environment: Arc::new(environment),
                materials: Vec::new(),
                surface_visibility: Arc::default(),
                receiver_bsp: Arc::default(),
                fog_palette: vec![Some(0)],
                weather_palette: Vec::new(),
                weather_systems: Vec::new(),
                weather_polyhedra: Arc::default(),
                detail_objects: Arc::default(),
            }],
            fogs: vec![FogDefinition { is_water: true, distance_to_water_plane: 0.5, ..FogDefinition::default() }],
            ..Halo1LevelAssembly::default()
        };
        let at = |cluster, z| level.weather_palette_for_view(ClusterReference { bsp: 0, cluster }, [0.0, 0.0, z]);
        assert_eq!(at(0, 0.0), (Some(0), false));
        assert_eq!(at(1, 0.0), (Some(1), false));
        // No palette in the region: the cluster's, but still under water.
        assert_eq!(at(2, 0.0), (Some(0), true));
        // Above the plane the region does not apply.
        assert_eq!(at(3, 1.0), (Some(0), false));
        assert_eq!(at(3, -1.0), (Some(1), false));
        // A water's surface lies its distance under its plane.
        assert_eq!(at(4, -0.25), (Some(0), false));
        assert_eq!(at(4, -0.75), (Some(0), true));
        assert_eq!(level.weather_palette_for_view(ClusterReference { bsp: 1, cluster: 0 }, [0.0; 3]), (None, false));
    }

    #[test]
    fn a_sky_without_a_fog_density_has_full_density() {
        let stored = AtmosphericFog { maximum_density: 0.0, opaque_distance: 120.0, ..AtmosphericFog::default() };
        assert_eq!(sky_fog(stored), AtmosphericFog { maximum_density: 1.0, ..stored });
        let half = AtmosphericFog { maximum_density: 0.5, ..stored };
        assert_eq!(sky_fog(half), half);
    }
}
