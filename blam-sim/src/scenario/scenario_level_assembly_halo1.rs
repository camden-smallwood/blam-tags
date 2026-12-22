//! A loaded Halo CE level assembled for drawing: what the game reads or
//! computes when it loads the structure BSP, beyond the [`Level`]. Package
//! CE-E (no Ares counterpart).
//!
//! [`halo1_level_assembly`] reads each active BSP's tag once more and the
//! tags it names, and builds (4-ce §5):
//!
//! - the materials in draw order (lightmap → material) with their lightmap
//!   page, shader type, the transparent submission data (`centroid`,
//!   `plane`, the material lighting block, `decal`, `draw before water`)
//!   and whether they are a mirror (1-ce §2, §8; 3-ce §B, §C);
//! - per cluster: its sky, planar fog, weather, lens flare marker range and
//!   mirrors (1-ce §4–§5, §9);
//! - subcluster bounds and render surface IDs, with the original mesh's
//!   triangle-to-surface mapping (5-ce §A.3);
//! - the BSP's fog planes, regions and palette, its weather palette and
//!   polyhedra, lens flares and markers, and its baked detail objects
//!   (2-ce §4);
//! - the scenario's skies (fog blocks, lights with their flare directions)
//!   and every `fog` tag, postprocessed ([`render_fog_halo1`]);
//! - every created object's lighting and whether it casts a shadow
//!   ([`render_objects_static_lighting_halo1`]), and the lights its
//!   definition attaches, postprocessed (3-ce §F.2);
//! - the placed decals rebuilt as the game rebuilds them, with their
//!   geometry ([`structure_runtime_decals_halo1`]);
//! - the weather systems the palettes name ([`weather_halo1`]) and the
//!   detail object collections of the scenario palette.
//!
//! Per view, [`Halo1LevelAssembly::view_fog`] gives the fog of a camera in a
//! cluster, [`Halo1LevelAssembly::fog_screen`] its fog screen,
//! [`Halo1LevelAssembly::weather_palette_for_view`] its weather and
//! [`halo1_render_camera_mirror`] the mirrored camera of a mirror.
//!
//! [`render_fog_halo1`]: crate::render::render_fog_halo1
//! [`render_objects_static_lighting_halo1`]: crate::render::render_objects_static_lighting_halo1
//! [`structure_runtime_decals_halo1`]: crate::structures::structure_runtime_decals_halo1
//! [`weather_halo1`]: crate::effects::weather_halo1

use std::cmp::Ordering;
use std::collections::HashMap;
use std::time::Instant;

use blam_tags::bitmap::BitmapDefinition;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::runtime::fold;

use crate::effects::weather_halo1::{
    CameraFogRegion, WeatherFogRegion, WeatherPaletteEntry, WeatherPolyhedron, WeatherSystemDefinition, weather_palette_index, weather_palette_read,
    weather_system_read,
};
use crate::geometry::geometry_sampling::{object_struct, read_tag};
use crate::physics::collisions::LeafLocator;
use crate::render::render_fog_halo1::{halo1_tag_ref_field, AtmosphericFog, FogDefinition, FogScreen, Halo1FogInputs, Halo1ViewFog, PlanarFogSource, fog_definition_read, halo1_view_fog};
use crate::render::render_objects_static_lighting_halo1::{Halo1LightingBsp, Halo1ObjectLight, RenderLighting, halo1_definition_flags_load, halo1_object_lighting};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_detail_objects_halo1::{DetailObjects, structure_detail_objects_read};
use crate::structures::structure_runtime_decals_halo1::{Halo1Decals, halo1_decal_inputs_load, halo1_decals};
use crate::structures::structures_halo1::{Halo1ReceiverBsp, Halo1SurfaceVisibility};
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// A shader's type (the word the game sets at shader +36; 1-ce §2.4).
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
    /// submission in pass 14, unsorted, depth biased (3-ce §B.1.2).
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
    /// The direction bytes × 1/127, normalised.
    pub direction: [f32; 3],
    /// A [`Halo1BspAssembly::lens_flares`] index.
    pub lens_flare: u8,
}

/// One active BSP's data.
#[derive(Debug, Clone)]
pub struct Halo1BspAssembly {
    pub index: BspIndex,
    pub sbsp: Option<TagReference>,
    /// The BSP's `default *` lighting with its count forced to 2, when its
    /// `default ambient color` red is not 0 (2-ce §2.5).
    pub default_lighting: Option<RenderLighting>,
    pub materials: Vec<Halo1Material>,
    pub clusters: Vec<Halo1Cluster>,
    pub surface_visibility: Halo1SurfaceVisibility,
    pub receiver_bsp: Halo1ReceiverBsp,
    pub fog_planes: Vec<Halo1FogPlane>,
    pub fog_regions: Vec<Halo1FogRegion>,
    /// Per `fog palette` entry: a [`Halo1LevelAssembly::fogs`] index.
    pub fog_palette: Vec<Option<usize>>,
    pub weather_palette: Vec<WeatherPaletteEntry>,
    /// Per weather palette entry: a [`Halo1LevelAssembly::weather_systems`]
    /// index.
    pub weather_systems: Vec<Option<usize>>,
    pub weather_polyhedra: Vec<WeatherPolyhedron>,
    pub lens_flares: Vec<Option<TagReference>>,
    pub lens_flare_markers: Vec<Halo1LensFlareMarker>,
    pub detail_objects: DetailObjects,
    /// The object light sampler's view of the BSP (for objects that move).
    pub lighting: Halo1LightingBsp,
}

/// One `sky.lights` element.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1SkyLight {
    pub lens_flare: Option<TagReference>,
    pub lens_flare_marker_name: String,
    /// `vector3d_from_euler_angles2d(direction)`: the flare sits at `camera +
    /// direction × 1023.875` (1-ce §4.4).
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

/// A `light` tag after its block proc (MCC `0x7F83C0`, 3-ce §F.2).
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
    /// The spot terms of c16.w / c17.w (2-ce §2.8): `(0, 1)` without a cone,
    /// else `(1/(p − q), −q/(p − q))`.
    pub fn spot_terms(&self) -> (f32, f32) {
        let (p, q) = (self.cos_falloff, self.cos_cutoff);
        if p == -1.0 || p == q { (0.0, 1.0) } else { (1.0 / (p - q), -q / (p - q)) }
    }
}

/// A light an object's definition attaches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Halo1AttachedLight {
    /// A [`Halo1LevelAssembly::lights`] index.
    pub light: usize,
    pub marker: String,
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
    /// order (the c29 table's base) `[inferred: run-time bytes +34, +35]`.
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

/// What drawing a Halo CE level needs beyond the [`Level`], owned and
/// `Send`.
#[derive(Debug, Clone, Default)]
pub struct Halo1LevelAssembly {
    pub bsps: Vec<Halo1BspAssembly>,
    /// Per scenario sky; `None` when its tag would not read.
    pub skies: Vec<Option<Halo1Sky>>,
    /// Every `fog` tag the level names, postprocessed.
    pub fogs: Vec<FogDefinition>,
    pub weather_systems: Vec<WeatherSystemDefinition>,
    /// Per [`Level::objects`] index.
    pub object_lights: Vec<Halo1ObjectLight>,
    /// Per [`Level::objects`] index: the lights its definition attaches.
    pub object_attached_lights: Vec<Vec<Halo1AttachedLight>>,
    pub lights: Vec<Halo1LightDefinition>,
    pub decals: Halo1Decals,
    /// Per scenario `detail object collection palette` entry.
    pub detail_collections: Vec<Option<Halo1DetailCollection>>,
    /// `scenario.flags` `color correction (ntsc->srgb)`: the final blit's
    /// `c.x` (1-ce §7).
    pub color_correction: bool,
    /// `scenario.flags` `cortana hack`: flagged transparent groups sort last.
    pub cortana_hack: bool,
    pub warnings: Vec<String>,
    /// `(step, milliseconds)`, in order.
    pub steps: Vec<(&'static str, f64)>,
}

// The assembly is built on a worker with the level and handed back.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<Halo1LevelAssembly>();
};

/// The cluster a camera at `p` is in (`structure_visibility_find_camera` MCC
/// `0x896040`): the leaf of the loaded BSP, then its cluster. The game keeps
/// the last valid leaf when the camera leaves the BSP; a caller does that by
/// keeping the last answer.
pub fn halo1_camera_cluster(level: &Level, p: [f32; 3]) -> Option<ClusterReference> {
    level.collision.cluster_at(level.active, RealPoint3d { x: p[0], y: p[1], z: p[2] })
}

/// A mirrored camera (`render_camera_mirror` MCC `0x829370`, 3-ce §D.5.2).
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
    use blam_tags::math::real_math::dot;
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

/// What the transparent sort compares (1-ce §8.2).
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

    fn cluster(&self, c: ClusterReference) -> Option<(&Halo1BspAssembly, &Halo1Cluster)> {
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
                Some((PlanarFogSource::Plane { plane: blam_tags::math::RealPlane3d { i: p[0], j: p[1], k: p[2], d: p[3] }, fog: fog_index }, fog))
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

    /// The fog of a view from `eye` along `forward` in cluster `c` (`None`
    /// outside every cluster).
    pub fn view_fog(&self, c: Option<ClusterReference>, eye: [f32; 3], forward: [f32; 3], z_near: f32, z_far: f32) -> Halo1ViewFog {
        let (atmospheric, sky_visible) = self.atmospheric_fog(c);
        let planar = c.and_then(|c| self.planar_fog(c));
        halo1_view_fog(&Halo1FogInputs { atmospheric, sky_visible, planar, eye, forward, z_near, z_far })
    }

    /// The fog screen of a camera in cluster `c` (3-ce §A.1.2): the planar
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

    /// The weather palette entry a camera at `camera` in cluster `c` sees,
    /// and whether it is under water (3-ce §D.1.2).
    pub fn weather_palette_for_view(&self, c: ClusterReference, camera: [f32; 3]) -> (Option<u16>, bool) {
        let Some((b, cluster)) = self.cluster(c) else { return (None, false) };
        let regions: Vec<WeatherFogRegion> = b
            .fog_regions
            .iter()
            .enumerate()
            .map(|(i, r)| WeatherFogRegion { weather_palette: r.weather_palette, under_water: self.region_fog(b, i as u16).is_some_and(|f| f.is_water) })
            .collect();
        let fog = match cluster.fog {
            Halo1ClusterFog::None => CameraFogRegion::None,
            Halo1ClusterFog::Region(r) => CameraFogRegion::Region { region: usize::from(r) },
            Halo1ClusterFog::Plane(i) => match b.fog_planes.get(usize::from(i)) {
                Some(p) => {
                    let region = p.front_region.map(usize::from);
                    let water = region.and_then(|r| self.region_fog(b, r as u16)).filter(|f| f.is_water).map_or(0.0, |f| f.distance_to_water_plane);
                    CameraFogRegion::Plane { plane: p.plane, region, water_offset: water }
                }
                None => CameraFogRegion::None,
            },
        };
        weather_palette_index(camera, fog, &regions, cluster.weather)
    }
}

// ---------------------------------------------------------------- reading

fn flag_names(s: &TagStruct<'_>, field: &str) -> Vec<String> {
    s.read_flag_names(field).unwrap_or_default().iter().map(|(_, n)| fold(n)).collect()
}

/// Whether any field named `field` has option `name` set (a shader names
/// several fields `flags`).
fn any_flag(s: &TagStruct<'_>, field: &str, name: &str) -> bool {
    let want = fold(name);
    s.fields().filter(|f| f.clean_name() == field).any(|f| f.flag_names().any(|(_, n)| fold(n) == want))
}

fn index16(v: Option<i128>) -> Option<u16> {
    v.and_then(|v| u16::try_from(v).ok()).filter(|&v| v != u16::MAX)
}

fn shader_facts(root: &TagStruct<'_>, group: &str) -> Halo1ShaderFacts {
    let shader_type = Halo1ShaderType::from_group(group);
    let flags = flag_names(root, "flags");
    let has = |name: &str| flags.contains(&fold(name));
    let transparent_flags = matches!(
        shader_type,
        Halo1ShaderType::TransparentGeneric | Halo1ShaderType::TransparentChicago | Halo1ShaderType::TransparentChicagoExtended
    );
    Halo1ShaderFacts {
        shader_type,
        decal: matches!(
            shader_type,
            Halo1ShaderType::TransparentGeneric
                | Halo1ShaderType::TransparentChicago
                | Halo1ShaderType::TransparentChicagoExtended
                | Halo1ShaderType::TransparentGlass
                | Halo1ShaderType::TransparentMeter
        ) && has("decal"),
        draw_before_water: transparent_flags && has("draw before water"),
        water_draw_before_fog: shader_type == Halo1ShaderType::TransparentWater && has("draw before fog"),
        mirror: match shader_type {
            Halo1ShaderType::Environment => any_flag(root, "flags", "dynamic mirror"),
            Halo1ShaderType::TransparentGlass => root.read_enum_name("reflection type").is_some_and(|t| fold(&t) == fold("dynamic mirror")),
            _ => false,
        },
        alpha_tested: shader_type == Halo1ShaderType::Environment && has("alpha-tested"),
    }
}

/// Reads tags once each, by path.
struct Reader<'p> {
    p: &'p BackendTags,
    warnings: Vec<String>,
    shaders: HashMap<String, Halo1ShaderFacts>,
    fogs: Vec<FogDefinition>,
    fog_index: HashMap<String, Option<usize>>,
    weather: Vec<WeatherSystemDefinition>,
    weather_index: HashMap<String, Option<usize>>,
}

impl Reader<'_> {
    fn read(&mut self, r: &TagReference) -> Option<std::sync::Arc<TagFile>> {
        read_tag(self.p, r, &mut self.warnings)
    }

    fn shader(&mut self, r: &TagReference) -> Halo1ShaderFacts {
        let key = r.path.to_ascii_lowercase();
        if let Some(&f) = self.shaders.get(&key) {
            return f;
        }
        let group = self.p.group_name(r);
        let facts = self.read(r).map_or(Halo1ShaderFacts { shader_type: Halo1ShaderType::from_group(group), ..Halo1ShaderFacts::default() }, |t| shader_facts(&t.root(), group));
        self.shaders.insert(key, facts);
        facts
    }

    fn fog(&mut self, r: &TagReference) -> Option<usize> {
        let key = r.path.to_ascii_lowercase();
        if let Some(&i) = self.fog_index.get(&key) {
            return i;
        }
        let i = self.read(r).map(|t| {
            self.fogs.push(fog_definition_read(r.clone(), &t.root()));
            self.fogs.len() - 1
        });
        self.fog_index.insert(key, i);
        i
    }

    fn weather_system(&mut self, r: &TagReference) -> Option<usize> {
        let key = r.path.to_ascii_lowercase();
        if let Some(&i) = self.weather_index.get(&key) {
            return i;
        }
        let i = self.read(r).map(|t| {
            let mut system = weather_system_read(r.clone(), &t.root());
            for ty in &mut system.types {
                if let Some(bitmap) = ty.sprite_bitmap.clone().and_then(|b| self.read(&b)) {
                    ty.sequences = BitmapDefinition::from_tag(&bitmap).sequences.iter().map(|s| (s.sprites.len(), s.first_bitmap_index == -1)).collect();
                }
                // Its motion's `point_physics` (§D.1.5).
                if let Some(physics) = ty.physics.clone().and_then(|r| self.read(&r)) {
                    ty.point_physics = Some(crate::effects::weather_halo1::WeatherPointPhysics::read(&physics.root()));
                }
            }
            self.weather.push(system);
            self.weather.len() - 1
        });
        self.weather_index.insert(key, i);
        i
    }
}

fn materials_read(reader: &mut Reader<'_>, root: &TagStruct<'_>) -> Vec<Halo1Material> {
    let lit = halo1_tag_ref_field(root, "lightmap bitmaps").is_some();
    let mut out = Vec::new();
    let Some(lightmaps) = root.field("lightmaps").and_then(|f| f.as_block()) else { return out };
    for (li, lm) in lightmaps.iter().enumerate() {
        let bitmap = index16(lm.read_int_any("bitmap")).filter(|_| lit);
        let Some(block) = lm.field("materials").and_then(|f| f.as_block()) else { continue };
        for m in block.iter() {
            let shader = halo1_tag_ref_field(&m, "shader");
            let shader_facts = shader.as_ref().map(|s| reader.shader(s)).unwrap_or_default();
            let flags = flag_names(&m, "flags");
            let c = m.read_point3d("centroid");
            let p = m.read_plane3d("plane");
            out.push(Halo1Material {
                lightmap: li as u16,
                lightmap_bitmap: bitmap,
                shader,
                shader_facts,
                shader_permutation: m.read_int_any("shader permutation").map_or(0, |v| v as i16),
                coplanar: flags.contains(&fold("coplanar")),
                fog_plane: flags.contains(&fold("fog plane")),
                centroid: [c.x, c.y, c.z],
                plane: [p.i, p.j, p.k, p.d],
                lighting: RenderLighting::read(&m, ""),
                breakable_surface: m.read_int_any("breakable surface").map_or(-1, |v| v as i16),
            });
        }
    }
    out
}

fn clusters_read(root: &TagStruct<'_>) -> Vec<Halo1Cluster> {
    let Some(block) = root.field("clusters").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|c| Halo1Cluster {
            sky: index16(c.read_int_any("sky")),
            fog: Halo1ClusterFog::from_stored(c.read_int_any("fog").map_or(-1, |v| v as i16)),
            weather: index16(c.read_int_any("weather")),
            lens_flare_markers: (
                c.read_int_any("first lens flare marker index").map_or(0, |v| (v as i16).max(0) as u16),
                c.read_int_any("lens flare marker count").map_or(0, |v| (v as i16).max(0) as u16),
            ),
            mirrors: c
                .field("mirrors")
                .and_then(|f| f.as_block())
                .map(|b| {
                    b.iter()
                        .map(|m| {
                            let p = m.read_plane3d("plane");
                            Halo1Mirror {
                                plane: [p.i, p.j, p.k, p.d],
                                shader: halo1_tag_ref_field(&m, "shader"),
                                vertices: m
                                    .field("vertices")
                                    .and_then(|f| f.as_block())
                                    .map(|v| {
                                        v.iter()
                                            .map(|x| {
                                                let q = x.read_point3d("point");
                                                [q.x, q.y, q.z]
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default(),
                            }
                        })
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect()
}

fn fog_tables_read(reader: &mut Reader<'_>, root: &TagStruct<'_>) -> (Vec<Halo1FogPlane>, Vec<Halo1FogRegion>, Vec<Option<usize>>) {
    let planes = root
        .field("fog planes")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let p = e.read_plane3d("plane");
                    Halo1FogPlane { front_region: index16(e.read_int_any("front region")), plane: [p.i, p.j, p.k, p.d] }
                })
                .collect()
        })
        .unwrap_or_default();
    let regions = root
        .field("fog regions")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| Halo1FogRegion { fog_palette: index16(e.read_int_any("fog palette")), weather_palette: index16(e.read_int_any("weather palette")) })
                .collect()
        })
        .unwrap_or_default();
    let refs: Vec<Option<TagReference>> = root.field("fog palette").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| halo1_tag_ref_field(&e, "fog")).collect()).unwrap_or_default();
    let palette = refs.iter().map(|r| r.as_ref().and_then(|r| reader.fog(r))).collect();
    (planes, regions, palette)
}

fn lens_flares_read(root: &TagStruct<'_>) -> (Vec<Option<TagReference>>, Vec<Halo1LensFlareMarker>) {
    let flares = root.field("lens flares").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| halo1_tag_ref_field(&e, "lens flare")).collect()).unwrap_or_default();
    let markers = root
        .field("lens flare markers")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let p = e.read_point3d("position");
                    let byte = |name: &str| e.read_int_any(name).map_or(0.0, |v| f32::from(v as i8) * (1.0 / 127.0));
                    let d = [byte("direction i-component"), byte("direction j-component"), byte("direction k-component")];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    Halo1LensFlareMarker {
                        position: [p.x, p.y, p.z],
                        direction: if len > 0.0 { d.map(|c| c / len) } else { d },
                        lens_flare: e.read_int_any("lens flare index").map_or(0, |v| (v & 0xFF) as u8),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    (flares, markers)
}

fn sky_read(reader: &mut Reader<'_>, r: &TagReference) -> Option<Halo1Sky> {
    let t = reader.read(r)?;
    let root = t.root();
    let indoor_fog_screen = halo1_tag_ref_field(&root, "indoor fog screen").and_then(|f| reader.fog(&f));
    let animations = root
        .field("animations")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|a| (a.read_int_any("animation index").map_or(-1, |v| v as i16), a.read_real("period").unwrap_or(0.0))).collect())
        .unwrap_or_default();
    let lights = root
        .field("lights")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|l| {
                    let a = l.read_euler2d("direction");
                    let (yaw, pitch) = (f64::from(a.yaw), f64::from(a.pitch));
                    let c = l.read_rgb("color");
                    Halo1SkyLight {
                        lens_flare: halo1_tag_ref_field(&l, "lens flare"),
                        lens_flare_marker_name: l.read_string("lens flare marker name").unwrap_or_default(),
                        direction: [(yaw.cos() * pitch.cos()) as f32, (yaw.sin() * pitch.cos()) as f32, pitch.sin() as f32],
                        color: [c.red, c.green, c.blue],
                        power: l.read_real("power").unwrap_or(0.0),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    Some(Halo1Sky {
        tag: r.clone(),
        model: halo1_tag_ref_field(&root, "model"),
        animation_graph: halo1_tag_ref_field(&root, "animation_graph"),
        outdoor_fog: AtmosphericFog::read(&root, "outdoor fog "),
        indoor_fog: AtmosphericFog::read(&root, "indoor fog "),
        indoor_fog_screen,
        animations,
        lights,
    })
}

fn argb(s: &TagStruct<'_>, name: &str) -> [f32; 4] {
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealArgbColor(c)) => [c.alpha, c.red, c.green, c.blue],
        _ => [0.0; 4],
    }
}

/// A `light` tag's root through its block proc (3-ce §F.2).
pub fn halo1_light_definition_read(tag: TagReference, root: &TagStruct<'_>) -> Halo1LightDefinition {
    use std::f32::consts::PI;
    let flags = flag_names(root, "flags");
    let has = |name: &str| flags.contains(&fold(name));
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let mut radius = real("radius");
    if radius == 0.0 {
        radius = 1.0;
    }
    let (mut falloff, mut cutoff) = (real("falloff angle"), real("cutoff angle"));
    if cutoff < 0.0001 {
        falloff = PI;
        cutoff = PI;
    }
    cutoff = cutoff.min(PI);
    falloff = falloff.min(PI);
    if falloff > cutoff {
        falloff = 0.0;
    }
    let modifier = root.read_real_bounds("radius modifier");
    let radius_modifier = if modifier.lower < 0.0001 && modifier.upper < 0.0001 { (1.0, 1.0) } else { (modifier.lower, modifier.upper) };
    let (mut lower, mut upper) = (argb(root, "color lower bound"), argb(root, "color upper bound"));
    if lower[1..].iter().chain(&upper[1..]).all(|&c| c < 0.0001) {
        lower = [lower[0], 1.0, 1.0, 1.0];
        upper = [upper[0], 1.0, 1.0, 1.0];
    }
    lower = lower.map(|c| c.clamp(0.0, 1.0));
    let (cos_falloff, cos_cutoff) = if falloff < PI { (f64::from(falloff).cos() as f32, f64::from(cutoff).cos() as f32) } else { (-1.0, -1.0) };
    let c = root.read_rgb("color");
    Halo1LightDefinition {
        dynamic: has("dynamic"),
        no_specular: has("no specular"),
        dont_light_own_object: has("don't light own object"),
        radius,
        radius_modifier,
        falloff_angle: falloff,
        cutoff_angle: cutoff,
        cos_falloff,
        cos_cutoff,
        color_lower: lower,
        color_upper: upper,
        primary_cube_map: halo1_tag_ref_field(root, "primary cube map"),
        secondary_cube_map: halo1_tag_ref_field(root, "secondary cube map"),
        lens_flare: halo1_tag_ref_field(root, "lens flare"),
        intensity: real("intensity"),
        color: [c.red, c.green, c.blue],
        duration_ticks: real("duration") * 30.0,
        tag,
    }
}

fn detail_collection_read(reader: &mut Reader<'_>, r: &TagReference) -> Option<Halo1DetailCollection> {
    let t = reader.read(r)?;
    let root = t.root();
    let sprite_plate = halo1_tag_ref_field(&root, "sprite plate");
    let sprite_counts: Vec<usize> = sprite_plate
        .as_ref()
        .and_then(|b| reader.read(b))
        .map(|b| BitmapDefinition::from_tag(&b).sequences.iter().map(|s| s.sprites.len()).collect())
        .unwrap_or_default();
    let types = root
        .field("types")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|ty| {
                    let sequence_index = ty.read_int_any("sequence index").map_or(0, |v| v as i16);
                    let seq = usize::try_from(sequence_index).unwrap_or(0);
                    let rgb = |name: &str| {
                        let c = ty.read_rgb(name);
                        [c.red, c.green, c.blue]
                    };
                    Halo1DetailType {
                        name: ty.read_string("name").unwrap_or_default(),
                        sequence_index,
                        near_fade_distance: ty.read_real("near fade distance").unwrap_or(0.0),
                        far_fade_distance: ty.read_real("far fade distance").unwrap_or(0.0),
                        size: ty.read_real("size").unwrap_or(0.0),
                        minimum_color: rgb("minimum color"),
                        maximum_color: rgb("maximum color"),
                        first_frame: sprite_counts.iter().take(seq).sum(),
                        frame_count: sprite_counts.get(seq).copied().unwrap_or(0),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    Some(Halo1DetailCollection {
        tag: r.clone(),
        screen_facing: root.read_enum_name("collection type").is_none_or(|t| fold(&t) == fold("screen-facing")),
        sprite_plate,
        types,
    })
}

/// The scenario's flags and detail object collection palette, re-read from
/// its root (the palette is not merged from child scenarios, 2-ce §1.8).
fn scenario_side(reader: &mut Reader<'_>, level: &Level) -> (bool, bool, Vec<Option<TagReference>>) {
    let r = TagReference { group: Some(u32::from_be_bytes(*b"scnr")), path: level.scenario.path.clone() };
    let Some(t) = reader.read(&r) else { return (false, false, Vec::new()) };
    let root = t.root();
    let flags = flag_names(&root, "flags");
    let palette =
        root.field("detail object collection palette").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| halo1_tag_ref_field(&e, "name")).collect()).unwrap_or_default();
    (flags.contains(&fold("color correction (ntsc->srgb)")), flags.contains(&fold("cortana hack")), palette)
}

/// The lights each created object's definition attaches (`attachments` of
/// group `light`), each light read once.
fn attached_lights(reader: &mut Reader<'_>, level: &Level, lights: &mut Vec<Halo1LightDefinition>) -> Vec<Vec<Halo1AttachedLight>> {
    let mut light_index: HashMap<String, Option<usize>> = HashMap::new();
    let mut per_definition: HashMap<String, Vec<Halo1AttachedLight>> = HashMap::new();
    level
        .objects
        .iter()
        .map(|o| {
            let Some(def) = level.scenario.placements.get(o.placement as usize).and_then(|p| p.definition.as_ref()) else { return Vec::new() };
            let key = def.path.to_ascii_lowercase();
            if let Some(list) = per_definition.get(&key) {
                return list.clone();
            }
            let attachments: Vec<(TagReference, String)> = reader
                .read(def)
                .map(|t| {
                    object_struct(t.root(), 0)
                        .and_then(|o| o.field("attachments").and_then(|f| f.as_block()))
                        .map(|b| {
                            b.iter()
                                .filter_map(|a| halo1_tag_ref_field(&a, "type").filter(|r| r.group == Some(u32::from_be_bytes(*b"ligh"))).map(|r| (r, a.read_string("marker").unwrap_or_default())))
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .unwrap_or_default();
            let mut list = Vec::new();
            for (r, marker) in attachments {
                let lkey = r.path.to_ascii_lowercase();
                let index = match light_index.get(&lkey) {
                    Some(&i) => i,
                    None => {
                        let i = reader.read(&r).map(|t| {
                            lights.push(halo1_light_definition_read(r.clone(), &t.root()));
                            lights.len() - 1
                        });
                        light_index.insert(lkey, i);
                        i
                    }
                };
                if let Some(light) = index {
                    list.push(Halo1AttachedLight { light, marker });
                }
            }
            per_definition.insert(key, list.clone());
            list
        })
        .collect()
}

/// Which builders [`halo1_level_assembly_with`] runs.
#[derive(Debug, Clone, Copy)]
pub struct Halo1AssemblyOptions {
    pub object_lighting: bool,
    pub decals: bool,
}

impl Default for Halo1AssemblyOptions {
    fn default() -> Self {
        Halo1AssemblyOptions { object_lighting: true, decals: true }
    }
}

/// [`halo1_level_assembly_with`] with every builder on.
pub fn halo1_level_assembly(level: &Level, p: &BackendTags) -> Halo1LevelAssembly {
    halo1_level_assembly_with(level, p, &Halo1AssemblyOptions::default())
}

/// Run the Halo CE builders over `level` (module doc), reading what they
/// need through `p`, each tag once.
pub fn halo1_level_assembly_with(level: &Level, p: &BackendTags, options: &Halo1AssemblyOptions) -> Halo1LevelAssembly {
    let mut out = Halo1LevelAssembly::default();
    if level.scenario.game != GameId::HaloCe {
        out.warnings.push(format!("{:?} is not a Halo CE level: nothing assembled", level.scenario.game));
        return out;
    }
    let mut clock = Instant::now();
    let mut step = |out: &mut Halo1LevelAssembly, name: &'static str| {
        out.steps.push((name, clock.elapsed().as_secs_f64() * 1000.0));
        clock = Instant::now();
    };
    let mut reader = Reader {
        p,
        warnings: Vec::new(),
        shaders: HashMap::new(),
        fogs: Vec::new(),
        fog_index: HashMap::new(),
        weather: Vec::new(),
        weather_index: HashMap::new(),
    };

    let (color_correction, cortana_hack, detail_palette) = scenario_side(&mut reader, level);
    out.color_correction = color_correction;
    out.cortana_hack = cortana_hack;

    // Per BSP, its tag read once.
    for b in &level.bsps {
        let sbsp = level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.structure.clone());
        let Some(tag) = sbsp.as_ref().and_then(|r| reader.read(r)) else {
            out.warnings.push(format!("bsp {}: its structure tag would not read", b.index));
            continue;
        };
        let root = tag.root();
        let materials = materials_read(&mut reader, &root);
        let clusters = clusters_read(&root);
        let surface_visibility = Halo1SurfaceVisibility::read(&root).unwrap_or_else(|e| {
            reader.warnings.push(format!("bsp {}: reading structure surface visibility: {e}", b.index));
            Halo1SurfaceVisibility::default()
        });
        let receiver_bsp = level.collision.bsp(b.index).map_or_else(Halo1ReceiverBsp::default, |c| Halo1ReceiverBsp::read(&root, c));
        let (fog_planes, fog_regions, fog_palette) = fog_tables_read(&mut reader, &root);
        let (mut weather_palette, weather_polyhedra) = weather_palette_read(&root);
        // Each entry's `wind` tag (§D.1.6).
        for entry in &mut weather_palette {
            entry.wind_definition = entry.wind.clone().and_then(|r| reader.read(&r)).map(|t| crate::effects::weather_halo1::WeatherWindDefinition::read(&t.root()));
        }
        let weather_systems: Vec<Option<usize>> = weather_palette.iter().map(|e| e.particle_system.as_ref().and_then(|r| reader.weather_system(r))).collect();
        let (lens_flares, lens_flare_markers) = lens_flares_read(&root);
        let detail_objects = structure_detail_objects_read(&root, detail_palette.len());
        let lighting = Halo1LightingBsp::load(reader.p, b.index, &root);
        reader.warnings.extend(lighting.warnings.iter().cloned());
        if materials.len() != b.structure.materials.len() {
            out.warnings.push(format!("bsp {}: {} materials read, the structure reader has {}", b.index, materials.len(), b.structure.materials.len()));
        }
        out.bsps.push(Halo1BspAssembly {
            index: b.index,
            sbsp,
            default_lighting: lighting.default_lighting,
            materials,
            clusters,
            surface_visibility,
            receiver_bsp,
            fog_planes,
            fog_regions,
            fog_palette,
            weather_palette,
            weather_systems,
            weather_polyhedra,
            lens_flares,
            lens_flare_markers,
            detail_objects,
            lighting,
        });
    }
    step(&mut out, "bsps");

    out.skies = level.scenario.skies.iter().map(|s| s.sky.as_ref().and_then(|r| sky_read(&mut reader, r))).collect();
    out.detail_collections = detail_palette.iter().map(|r| r.as_ref().and_then(|r| detail_collection_read(&mut reader, r))).collect();
    step(&mut out, "skies and collections");

    let mut lights = Vec::new();
    out.object_attached_lights = attached_lights(&mut reader, level, &mut lights);
    out.lights = lights;
    if options.object_lighting {
        let flags = halo1_definition_flags_load(reader.p, level, &mut reader.warnings);
        let samplers: Vec<&Halo1LightingBsp> = out.bsps.iter().map(|b| &b.lighting).collect();
        out.object_lights = halo1_object_lighting(level, &samplers, &flags);
    }
    step(&mut out, "object lighting");

    if options.decals {
        let inputs = halo1_decal_inputs_load(reader.p, level);
        reader.warnings.extend(inputs.warnings.iter().cloned());
        out.decals = halo1_decals(level, &inputs);
    }
    step(&mut out, "decals");

    out.fogs = std::mem::take(&mut reader.fogs);
    out.weather_systems = std::mem::take(&mut reader.weather);
    out.warnings.append(&mut reader.warnings);
    out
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
}
