//! Halo 2's per-view fog: the cluster queue, the atmospheric gather over
//! fog palette entries and skies, the planar fog of the camera's cluster, the
//! sky and clear color, and the bloom override (MCC `halo2_tag_test.exe`,
//! `scenario\scenario_fog.cpp`, `structures\structures.cpp`). No Ares
//! counterpart. Addresses marked M are tool's, the others Sapien's.
//!
//! [`Halo2FogLevel::render_fog`] is `scenario_fog_compute_render_fog`
//! (M `0x586F70`) for one camera:
//!
//! 1. the cluster queue (`scenario_fog_build_cluster_queue` M `0x5834F0`): a
//!    flood from the camera's cluster through `cluster portals`; a neighbor
//!    enters with the camera's distance to the portal (to its plane inside
//!    the portal's bounding circle, to its centroid outside it, M `0x529A70`)
//!    when under 10 wu, and a cluster reached twice keeps the smaller
//!    distance; at most 512;
//! 2. the gather (`scenario_fog_gather_atmospheric` M `0x581880`): per queued
//!    cluster, its `scenario atmospheric fog index` names a palette entry, else
//!    its sky (`scenario_fog_cluster_get_sky` M `0x584E30`) gives the fog, else
//!    it adds "no fog"; the weight is `clamp01(1 − distance / spread)` with
//!    the spread `≤ 0 → 1`, capped at 10 (no fog: `max(0, 1 − distance)`);
//!    every slot (atmospheric, secondary, planar override, sky fog, patchy,
//!    bloom) is accumulated (`scenario_fog_accumulate` M `0x581120`: color,
//!    density and distances times the weight, the weight summed, a "remaining"
//!    product of `1 − w`) and finally divided by its weight sum when its
//!    density sum is positive; the bloom override's amount is scaled by
//!    `1 − remaining`;
//! 3. the sky's own fog (`scenario_fog_accumulate_sky` M `0x584600`): each
//!    of its lights' `fog` and `fog opposite` cones, by the angle between the
//!    light and the camera's forward vector, before the base blocks, which
//!    take what the cones left (3-h2 §4.2);
//! 4. the planar fog (`scenario_fog_gather_planar` M `0x583820`,
//!    `scenario_fog_compute_planar` M `0x582AC0`, 3-h2 §2.1–2.2);
//! 5. the sky (`structure_get_sky` M `0x529DB0`), the clear color and the far
//!    clip (1-h2 §5.3), and the mode (`0x66BF90`), which deep under a planar
//!    fog folds it into an atmospheric layer.
//!
//! Which palette entry a cluster takes is the scenario's cluster data's word
//! ([`cluster_palettes`]): the loose sbsp holds -1.
//!
//! Not ported: palette `mixers` (they blend toward another entry by a
//! scenario interpolator, which only scripts drive), the patchy fog's
//! animation (3-h2 §2.5, a renderer's per-frame work), the
//! atmospheric-secondary blend (`render_fog` +284, its writer not read; 0).

// Color channels are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use blam_tags::{TagName, TagStruct};
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::math::{RealPlane3d, RealPoint3d};
use blam_tags::math::real_math::{dot, minus};
use blam_tags::paths::{group_tag_to_extension, strip_extension_ignore_ascii_case};

use crate::render::render_view::{Mat4, View, mat_mul};
use crate::scenario::scenario::{PlacementSource, ScenarioModel};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_layers::Category;
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::structures::structure_cluster_palettes::cluster_palettes;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structures::StructureClusterInfo;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};
use crate::visibility::visibility_collection::Portal;
use blam_tags_definitions::runtime::TagReference;

// ---------------------------------------------------------------- tags

/// A fog layer: color, maximum density, start and opaque distance.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FogLayer {
    pub color: [f32; 3],
    pub max_density: f32,
    pub start: f32,
    pub opaque: f32,
}

/// Patchy fog values (a palette entry's, a sky's or a planar fog's block).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PatchyFog {
    pub color: [f32; 3],
    pub density: (f32, f32),
    pub distance: (f32, f32),
    pub tag: Option<TagReference>,
}

/// The bloom override (`amount`, `threshold`, `brightness`, `gamma power`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BloomOverride {
    pub amount: f32,
    pub threshold: f32,
    pub brightness: f32,
    pub gamma_power: f32,
}

/// `camera immersion flags`, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CameraImmersion {
    pub disable_atmospheric_fog: bool,
    pub disable_secondary_fog: bool,
    pub disable_planar_fog: bool,
    pub invert_planar_fog_priorities: bool,
    pub disable_water: bool,
}

/// One `atmospheric fog palette` entry (256 bytes).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FogPaletteEntry {
    pub name: Option<String>,
    pub atmospheric: FogLayer,
    pub secondary: FogLayer,
    pub spread_distance: f32,
    pub planar_color: [f32; 3],
    pub planar_max_density: f32,
    pub planar_override_amount: f32,
    pub planar_min_distance_bias: f32,
    pub patchy: PatchyFog,
    pub mixers: usize,
    pub bloom: BloomOverride,
    pub immersion: CameraImmersion,
}

/// One light's fog cone (`sky_light_fog_block`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightFogCone {
    pub layer: FogLayer,
    /// Radians (the tag shows degrees), `(lower, upper)`.
    pub cone: (f32, f32),
    pub atmospheric_influence: f32,
    pub secondary_influence: f32,
    pub sky_fog_influence: f32,
}

/// A sky light as the fog reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SkyLightFog {
    /// `direction vector`, or from `direction` (yaw, pitch) when zero.
    pub direction: [f32; 3],
    pub fog: Option<LightFogCone>,
    pub fog_opposite: Option<LightFogCone>,
}

/// A `sky` tag as the frame reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2Sky {
    pub tag: TagReference,
    pub render_model: Option<TagReference>,
    pub fixed_in_worldspace: bool,
    pub fog_only_affects_containing_clusters: bool,
    pub use_clear_color: bool,
    pub clear_color: [f32; 3],
    /// After `sky_block_postprocess` (M `0x547340`): fixed in worldspace →
    /// movement 0 and scale 1; else movement 0 → 1.0 and scale 0 → 0.03.
    /// A negative movement scale is used as written (3-h2 §4.1).
    pub render_model_scale: f32,
    pub movement_scale: f32,
    /// Radians.
    pub global_sky_rotation: f32,
    pub fog_spread_distance: f32,
    pub atmospheric: Option<FogLayer>,
    pub secondary: Option<FogLayer>,
    /// `sky fog[0]`: color and density.
    pub sky_fog: Option<([f32; 3], f32)>,
    pub patchy: Option<PatchyFog>,
    pub bloom: BloomOverride,
    pub lights: Vec<SkyLightFog>,
    pub outdoor_ambient: [f32; 3],
    pub indoor_ambient: [f32; 3],
}

/// Where the sky's model stands for one eye: scaled, turned about the world's
/// up, moved (`0x6CBEB0`, `0x81DA20`). What stands in the cluster that owns the
/// sky goes the same way ([`Self::carrying`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyPlace {
    pub scale: f32,
    /// Cosine and sine.
    pub turn: [f32; 2],
    pub at: [f32; 3],
}

impl SkyPlace {
    pub const ORIGIN: Self = Self { scale: 1.0, turn: [1.0, 0.0], at: [0.0; 3] };

    pub fn of(sky: &Halo2Sky, eye: [f32; 3]) -> Self {
        let (sin, cos) = sky.global_sky_rotation.sin_cos();
        Self { scale: sky.render_model_scale, turn: [cos, sin], at: eye.map(|axis| axis * sky.movement_scale) }
    }

    /// The same for what stands at `position` in the cluster that owns the sky:
    /// 0x81DA20 first moves each matrix by its first argument, which is the
    /// global origin less an object's position (its `+100`) for the object's
    /// skinning matrices (0x81A350) and for the markers of an effect on it
    /// (0x6FB990, 0x6FE300).
    pub fn carrying(&self, position: [f32; 3]) -> Self {
        Self { at: minus(self.at, self.turned(position).map(|axis| axis * self.scale)), ..*self }
    }

    /// The model's space to the world's.
    pub fn matrix(&self) -> Mat4 {
        let ([cos, sin], s, [x, y, z]) = (self.turn, self.scale, self.at);
        [[cos * s, sin * s, 0.0, 0.0], [-sin * s, cos * s, 0.0, 0.0], [0.0, 0.0, s, 0.0], [x, y, z, 1.0]]
    }

    /// `frame`, a forward, left, up and position, carried along. Its axes take
    /// the scale.
    pub fn frame(&self, frame: &[f32; 12]) -> [f32; 12] {
        let [a, b, c, d, e, f, g, h, i, x, y, z] = *frame;
        let scaled = |axis: [f32; 3]| self.turned(axis).map(|along| along * self.scale);
        let ([a, b, c], [d, e, f], [g, h, i]) = (scaled([a, b, c]), scaled([d, e, f]), scaled([g, h, i]));
        let [x, y, z] = self.point([x, y, z]);
        [a, b, c, d, e, f, g, h, i, x, y, z]
    }

    /// Where a point of the model's space is in the world.
    pub fn point(&self, point: [f32; 3]) -> [f32; 3] {
        let from = self.turned(point);
        std::array::from_fn(|axis| from[axis] * self.scale + self.at[axis])
    }

    fn turned(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let [cos, sin] = self.turn;
        [cos * x - sin * y, sin * x + cos * y, z]
    }

    /// A direction of the world along the model's axes.
    fn turned_back(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let [cos, sin] = self.turn;
        [cos * x + sin * y, cos * y - sin * x, z]
    }

    /// The camera as it stands in the model's space.
    pub fn seen_by(&self, view: &View) -> View {
        let from: [f32; 3] = std::array::from_fn(|axis| view.position[axis] - self.at[axis]);
        View {
            position: self.turned_back(from).map(|axis| axis / self.scale),
            view: mat_mul(&view.view, &self.matrix()),
            forward: self.turned_back(view.forward),
            ..*view
        }
    }

    /// The vertex fog's rows for vertices in the model's space. The first three
    /// are products with a place in the world, the fourth holds densities. A sky
    /// takes the rows of everything else (M `0x910670`): `render_sky` sets none.
    pub fn fog_rows(&self, rows: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let moved = |[x, y, z, w]: [f32; 4]| {
            let [i, j, k] = self.turned_back([x, y, z]).map(|axis| axis * self.scale);
            [i, j, k, w + dot([x, y, z], self.at)]
        };
        [moved(rows[0]), moved(rows[1]), moved(rows[2]), rows[3]]
    }
}

/// The clusters that own a sky an eye sees (0x81D870), each with that sky's
/// place. The game has one camera, the one it drew last; where two eyes see a
/// sky of one cluster the first one's place counts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OwnedSkies(Vec<(ClusterReference, SkyPlace)>);

impl OwnedSkies {
    /// `eyes`: where each stands and in which cluster, `None` outside the map.
    pub fn seen_by(level: &Halo2FogLevel, eyes: impl IntoIterator<Item = ([f32; 3], Option<ClusterReference>)>) -> Self {
        let mut out = Self::default();
        for (eye, camera) in eyes {
            if let Some((owner, sky)) = level.visible_sky_owner(camera)
                && !out.owns(owner)
            {
                out.0.push((owner, SkyPlace::of(sky, eye)));
            }
        }
        out
    }

    pub fn owns(&self, cluster: ClusterReference) -> bool {
        self.place(cluster).is_some()
    }

    /// Where the sky that `cluster` owns stands.
    pub fn place(&self, cluster: ClusterReference) -> Option<&SkyPlace> {
        self.0.iter().find(|(owner, _)| *owner == cluster).map(|(_, place)| place)
    }
}

/// A `planar_fog` (`fog `) tag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanarFog {
    pub tag: TagReference,
    pub render_only_submerged_geometry: bool,
    pub extend_infinitely_while_visible: bool,
    pub do_not_render: bool,
    pub do_not_render_unless_submerged: bool,
    pub max_density: f32,
    pub opaque_distance: f32,
    pub opaque_depth: f32,
    pub atmospheric_planar_depth: (f32, f32),
    pub eye_offset_scale: f32,
    pub color: [f32; 3],
    pub patchy: Option<(PatchyFog, f32)>,
}

fn rgb_of(c: blam_tags::math::RealRgbColor) -> [f32; 3] {
    [c.red, c.green, c.blue]
}

/// The `n`th field (0-based) whose clean name is `name`: palette entries
/// repeat `color`, `maximum density`, … for their secondary fog.
fn nth_value(s: &TagStruct<'_>, name: &str, n: usize) -> Option<TagFieldData> {
    s.fields().filter(|f| blam_tags::tag_files::tag_field_names::clean_field_name(f.name()).eq_ignore_ascii_case(name)).nth(n)?.value()
}

fn nth_real(s: &TagStruct<'_>, name: &str, n: usize) -> f32 {
    match nth_value(s, name, n) {
        Some(TagFieldData::Real(v) | TagFieldData::RealFraction(v) | TagFieldData::RealSlider(v) | TagFieldData::Angle(v)) => v,
        _ => 0.0,
    }
}

fn nth_rgb(s: &TagStruct<'_>, name: &str, n: usize) -> [f32; 3] {
    match nth_value(s, name, n) {
        Some(TagFieldData::RealRgbColor(c)) => rgb_of(c),
        _ => [0.0; 3],
    }
}

fn bounds(s: &TagStruct<'_>, name: &str) -> (f32, f32) {
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealBounds(b) | TagFieldData::FractionBounds(b) | TagFieldData::AngleBounds(b)) => (b.lower, b.upper),
        _ => (0.0, 0.0),
    }
}

fn flag_set(s: &TagStruct<'_>, field: &str, prefix: &str) -> bool {
    s.read_flag_names(field).unwrap_or_default().iter().any(|(_, n)| n.to_ascii_lowercase().starts_with(prefix))
}

fn fog_layer(s: &TagStruct<'_>, n: usize) -> FogLayer {
    FogLayer {
        color: nth_rgb(s, "color", n),
        max_density: nth_real(s, "maximum density", n),
        start: nth_real(s, "start distance", n),
        opaque: nth_real(s, "opaque distance", n),
    }
}

fn bloom(s: &TagStruct<'_>) -> BloomOverride {
    BloomOverride {
        amount: s.read_real("amount").unwrap_or(0.0),
        threshold: s.read_real("threshold").unwrap_or(0.0),
        brightness: s.read_real("brightness").unwrap_or(0.0),
        gamma_power: s.read_real("gamma power").unwrap_or(0.0),
    }
}

fn first<'a>(s: &TagStruct<'a>, block: &str) -> Option<TagStruct<'a>> {
    s.field(block).and_then(|f| f.as_block()).and_then(|b| b.element(0))
}

fn reference(s: &TagStruct<'_>, field: &str) -> Option<TagReference> {
    let at = s.reference(field)?;
    let extension = group_tag_to_extension(at.group).unwrap_or_default();
    let path = strip_extension_ignore_ascii_case(at.name, extension).to_owned();
    Some(TagReference { group: Some(at.group), path })
}

fn patchy(s: &TagStruct<'_>, color: &str, density: &str, distance: &str) -> PatchyFog {
    PatchyFog { color: rgb_of(s.read_rgb(color)), density: bounds(s, density), distance: bounds(s, distance), tag: reference(s, "patchy fog") }
}

/// The `atmospheric fog palette` of a scenario or of its cluster data
/// resource.
pub(crate) fn read_fog_palette(root: &TagStruct<'_>) -> Vec<FogPaletteEntry> {
    let Some(b) = root.field("atmospheric fog palette").and_then(|f| f.as_block()) else { return Vec::new() };
    b.iter()
        .map(|e| FogPaletteEntry {
            name: e.read_string_id("name"),
            atmospheric: fog_layer(&e, 0),
            secondary: fog_layer(&e, 1),
            spread_distance: e.read_real("spread distance").unwrap_or(0.0),
            planar_color: rgb_of(e.read_rgb("planar color")),
            planar_max_density: e.read_real("planar max density").unwrap_or(0.0),
            planar_override_amount: e.read_real("planar override amount").unwrap_or(0.0),
            planar_min_distance_bias: e.read_real("planar min distance bias").unwrap_or(0.0),
            patchy: patchy(&e, "patchy color", "patchy density", "patchy distance"),
            mixers: e.field("mixers").and_then(|f| f.as_block()).map_or(0, |m| m.len()),
            bloom: bloom(&e),
            immersion: CameraImmersion {
                disable_atmospheric_fog: flag_set(&e, "camera immersion flags", "disable atmospheric fog"),
                disable_secondary_fog: flag_set(&e, "camera immersion flags", "disable secondary fog"),
                disable_planar_fog: flag_set(&e, "camera immersion flags", "disable planar fog"),
                invert_planar_fog_priorities: flag_set(&e, "camera immersion flags", "invert planar fog priorities"),
                disable_water: flag_set(&e, "camera immersion flags", "disable water"),
            },
        })
        .collect()
}

fn light_cone(s: &TagStruct<'_>) -> LightFogCone {
    LightFogCone {
        layer: fog_layer(s, 0),
        cone: bounds(s, "cone"),
        atmospheric_influence: s.read_real("atmospheric fog influence").unwrap_or(0.0),
        secondary_influence: s.read_real("secondary fog influence").unwrap_or(0.0),
        sky_fog_influence: s.read_real("sky fog influence").unwrap_or(0.0),
    }
}

impl Halo2Sky {
    /// A `sky` tag, postprocessed.
    pub fn from_tag(r: &TagReference, root: &TagStruct<'_>) -> Halo2Sky {
        let fixed = flag_set(root, "flags", "fixed in worldspace");
        let mut scale = root.read_real("render model scale").unwrap_or(0.0);
        let mut movement = root.read_real("movement scale").unwrap_or(0.0);
        if fixed {
            movement = 0.0;
            scale = 1.0;
        } else {
            if movement == 0.0 {
                movement = 1.0;
            }
            if scale == 0.0 {
                scale = 0.03;
            }
        }
        let lights = root
            .field("lights")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|l| {
                        let v = l.read_vec3("direction vector");
                        let mut direction = [v.i, v.j, v.k];
                        if direction == [0.0; 3] {
                            let e = l.read_euler2d("direction");
                            let (sy, cy) = e.yaw.sin_cos();
                            let (sp, cp) = e.pitch.sin_cos();
                            direction = [cy * cp, sy * cp, sp];
                        }
                        SkyLightFog { direction, fog: first(&l, "fog").map(|c| light_cone(&c)), fog_opposite: first(&l, "fog opposite").map(|c| light_cone(&c)) }
                    })
                    .collect()
            })
            .unwrap_or_default();
        Halo2Sky {
            tag: r.clone(),
            render_model: reference(root, "render model"),
            fixed_in_worldspace: fixed,
            fog_only_affects_containing_clusters: flag_set(root, "flags", "fog only affects containing clusters"),
            use_clear_color: flag_set(root, "flags", "use clear color"),
            clear_color: rgb_of(root.read_rgb("clear color")),
            render_model_scale: scale,
            movement_scale: movement,
            global_sky_rotation: root.read_real("global sky rotation").unwrap_or(0.0),
            fog_spread_distance: root.read_real("fog spread distance").unwrap_or(0.0),
            atmospheric: first(root, "atmospheric fog").map(|e| fog_layer(&e, 0)),
            secondary: first(root, "secondary fog").map(|e| fog_layer(&e, 0)),
            sky_fog: first(root, "sky fog").map(|e| (rgb_of(e.read_rgb("color")), e.read_real("density").unwrap_or(0.0))),
            patchy: first(root, "patchy fog").map(|e| patchy(&e, "color", "density", "distance")),
            bloom: bloom(root),
            lights,
            outdoor_ambient: rgb_of(root.read_rgb("outdoor ambient color")),
            indoor_ambient: rgb_of(root.read_rgb("indoor ambient color")),
        }
    }
}

impl PlanarFog {
    pub fn from_tag(r: &TagReference, root: &TagStruct<'_>) -> PlanarFog {
        let f = |p: &str| flag_set(root, "flags", p);
        PlanarFog {
            tag: r.clone(),
            render_only_submerged_geometry: f("render only submerged geometry"),
            extend_infinitely_while_visible: f("extend infinitely while visible"),
            do_not_render: root.read_flag_names("flags").unwrap_or_default().iter().any(|(_, n)| n.eq_ignore_ascii_case("do not render")),
            do_not_render_unless_submerged: f("do not render unless submerged"),
            max_density: root.read_real("maximum density").unwrap_or(0.0),
            opaque_distance: root.read_real("opaque distance").unwrap_or(0.0),
            opaque_depth: root.read_real("opaque depth").unwrap_or(0.0),
            atmospheric_planar_depth: bounds(root, "atmospheric-planar depth"),
            eye_offset_scale: root.read_real("eye offset scale").unwrap_or(0.0),
            color: rgb_of(root.read_rgb("color")),
            patchy: first(root, "patchy fog").map(|e| (patchy(&e, "color", "density", "distance"), e.read_real("min depth fraction").unwrap_or(0.0))),
        }
    }
}

// ---------------------------------------------------------------- structure

/// A cluster's fog and sky indices (sbsp `clusters`, signed bytes; −1 is
/// NONE).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClusterFog {
    pub sky: i8,
    pub visible_sky: i8,
    pub atmospheric_fog: i8,
    pub planar_fog_designator: i8,
    pub visible_fog_plane: i8,
}

/// What the fog needs of a portal between two clusters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FogPortal {
    pub back: i16,
    pub front: i16,
    pub plane: RealPlane3d,
    pub centroid: [f32; 3],
    pub radius: f32,
}

/// One `fog planes` element.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FogPlane {
    pub planar_fog: i16,
    pub plane: RealPlane3d,
}

/// One BSP's fog data.
#[derive(Debug, Clone, Default)]
pub struct Halo2FogBsp {
    pub index: BspIndex,
    pub clusters: Vec<ClusterFog>,
    /// Per cluster: its `portals` indices.
    pub cluster_portals: Vec<Vec<u16>>,
    pub portals: Vec<FogPortal>,
    pub fog_planes: Vec<FogPlane>,
    /// The BSP reference's `default sky` when `default sky enabled`.
    pub default_sky: Option<u16>,
    /// One cluster mask per planar palette row used by this BSP.
    pub planar_clusters: BTreeMap<u16, Vec<u64>>,
    /// `sky owner cluster`: per scenario sky, the cluster that owns it.
    pub sky_owner_clusters: Vec<i16>,
}

impl Halo2FogBsp {
    fn read(scenario: &ScenarioModel, bsp: &LoadedBsp, tags: &Tags, planar_rows: &[u16]) -> Halo2FogBsp {
        let stored = scenario.bsps.get(usize::from(bsp.index));
        let fog = stored.and_then(|stored| tags.noted(tags.runtime::<StructureFog>(stored.structure.as_ref()?, &())));
        let palettes = cluster_palettes(scenario, bsp.index, &bsp.structure.parts.palettes);
        let sky = |sky: Option<i16>| sky.map_or(-1, |sky| sky as i8);
        let cluster_fog = |(c, cluster): (usize, &StructureClusterInfo)| {
            let (planar_fog_designator, visible_fog_plane) = fog.as_ref().and_then(|fog| fog.clusters.get(c)).copied().unwrap_or((-1, -1));
            ClusterFog {
                sky: sky(cluster.sky),
                visible_sky: sky(cluster.visible_sky),
                atmospheric_fog: palettes.clusters.get(c).and_then(|entry| entry.atmosphere).map_or(-1, |entry| entry as i8),
                planar_fog_designator,
                visible_fog_plane,
            }
        };
        let portal = |portal: &Portal| FogPortal {
            back: portal.back as i16,
            front: portal.front as i16,
            plane: portal.plane,
            centroid: portal.centroid.to_array(),
            radius: portal.radius,
        };
        let mut result = Halo2FogBsp {
            index: bsp.index,
            clusters: bsp.structure.clusters.iter().enumerate().map(cluster_fog).collect(),
            cluster_portals: bsp.structure.clusters.iter().map(|cluster| cluster.portals.clone()).collect(),
            portals: bsp.structure.parts.visibility.portals.portals.iter().map(portal).collect(),
            fog_planes: fog.as_ref().map(|fog| fog.planes.clone()).unwrap_or_default(),
            default_sky: stored.filter(|stored| stored.default_sky_enabled).and_then(|stored| stored.default_sky),
            sky_owner_clusters: fog.as_ref().map(|fog| fog.sky_owners.clone()).unwrap_or_default(),
            ..Halo2FogBsp::default()
        };
        result.index_planar_clusters(planar_rows);
        result
    }

    fn index_planar_clusters(&mut self, planar_rows: &[u16]) {
        self.planar_clusters.clear();
        let words = self.clusters.len().div_ceil(64);
        for (index, cluster) in self.clusters.iter().enumerate() {
            if let Some(row) = fog_designator(cluster.planar_fog_designator, &self.fog_planes).0 {
                let Some(&row) = planar_rows.get(usize::from(row)) else { continue };
                let mask = self.planar_clusters.entry(row).or_insert_with(|| vec![0; words]);
                mask[index / 64] |= 1 << (index % 64);
            }
        }
    }
}

/// The planar fogs of a BSP: what the other parts of it do not keep.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct StructureFog {
    /// Per cluster: `planar fog designator` and `visible fog plane index`.
    pub(super) clusters: Vec<(i8, i8)>,
    pub(super) planes: Vec<FogPlane>,
    /// `sky owner cluster`, per scenario sky.
    pub(super) sky_owners: Vec<i16>,
}

impl RuntimeTag for StructureFog {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own_skim()?;
        let root = tag.root();
        let cluster = |c: &TagStruct<'_>| (c.int_or("planar fog designator", -1) as i8, c.int_or("visible fog plane index", -1) as i8);
        let plane = |p: &TagStruct<'_>| FogPlane { planar_fog: p.int_or("scenario planar fog index", -1) as i16, plane: p.read_plane3d("plane") };
        Ok(Self {
            clusters: root.elements("clusters").iter().map(cluster).collect(),
            planes: root.elements("fog planes").iter().map(plane).collect(),
            sky_owners: root.elements("sky owner cluster").iter().map(|owner| owner.int_or("cluster owner", -1) as i16).collect(),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.clusters.capacity() * size_of::<(i8, i8)>() + self.planes.capacity() * size_of::<FogPlane>() + self.sky_owners.capacity() * size_of::<i16>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// What a cluster's `planar fog designator` names (`structure_cluster_in_
/// planar_fog`, M `0x4C30C0`): a `planar fog palette` entry, with bit 7 that
/// of a fog plane, whose plane comes with it. 0xFF is NONE.
pub(super) fn fog_designator(designator: i8, planes: &[FogPlane]) -> (Option<u16>, Option<RealPlane3d>) {
    let stored = designator as u8;
    if stored == 0xFF {
        return (None, None);
    }
    if stored & 0x80 == 0 {
        return (Some(u16::from(stored)), None);
    }
    let plane = planes.get(usize::from(stored & 0x7F));
    (plane.and_then(|plane| u16::try_from(plane.planar_fog).ok()), plane.map(|plane| plane.plane))
}

// ---------------------------------------------------------------- the gather

/// The camera's distance to a portal (M `0x529A70`): the distance to its
/// plane when the camera projects inside its bounding circle, else the
/// distance to its centroid `[inferred: the decompiler lost the sqrt
/// operands]`.
pub fn portal_distance(p: &FogPortal, camera: [f32; 3]) -> f32 {
    let v = [camera[0] - p.centroid[0], camera[1] - p.centroid[1], camera[2] - p.centroid[2]];
    let n = [p.plane.i, p.plane.j, p.plane.k];
    let along = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
    let perp = [v[0] - n[0] * along, v[1] - n[1] * along, v[2] - n[2] * along];
    let perp2 = perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2];
    if p.radius * p.radius < perp2 { (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() } else { along.abs() }
}

/// `scenario_fog_build_cluster_queue` (M `0x5834F0`): `(cluster, distance)`,
/// the camera's first at 0.
pub fn cluster_queue(bsp: &Halo2FogBsp, camera_cluster: u16, camera: [f32; 3]) -> Vec<(u16, f32)> {
    let mut queue: Vec<(u16, f32)> = vec![(camera_cluster, 0.0)];
    let mut slot: Vec<Option<usize>> = vec![None; bsp.clusters.len().max(usize::from(camera_cluster) + 1)];
    slot[usize::from(camera_cluster)] = Some(0);
    let mut read = 0;
    while read < queue.len() {
        let (c, _) = queue[read];
        read += 1;
        for &pi in bsp.cluster_portals.get(usize::from(c)).map(Vec::as_slice).unwrap_or(&[]) {
            let Some(p) = bsp.portals.get(usize::from(pi)) else { continue };
            let other = if p.back == c as i16 { p.front } else { p.back };
            let Ok(other) = u16::try_from(other) else { continue };
            let Some(s) = slot.get_mut(usize::from(other)) else { continue };
            let d = portal_distance(p, camera);
            match *s {
                Some(i) => queue[i].1 = queue[i].1.min(d),
                None if d < 10.0 && queue.len() < 512 => {
                    *s = Some(queue.len());
                    queue.push((other, d));
                }
                None => {}
            }
        }
    }
    queue
}

/// One accumulator of `scenario_fog_accumulate` (M `0x581120`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogAccumulator {
    pub color: [f32; 3],
    pub density: f32,
    pub start: f32,
    pub opaque: f32,
    pub weight: f32,
    pub remaining: f32,
}

impl Default for FogAccumulator {
    fn default() -> Self {
        FogAccumulator { color: [0.0; 3], density: 0.0, start: 0.0, opaque: 0.0, weight: 0.0, remaining: 1.0 }
    }
}

impl FogAccumulator {
    pub fn add(&mut self, l: &FogLayer, w: f32) {
        let w = w.clamp(0.0, 1.0);
        self.remaining *= 1.0 - w;
        for k in 0..3 {
            self.color[k] += l.color[k] * w;
        }
        self.density += l.max_density * w;
        self.start += l.start * w;
        self.opaque += l.opaque * w;
        self.weight += w;
    }

    /// Another accumulator's sums scaled by `w / its weight` (the gather's
    /// sky path).
    fn add_normalised(&mut self, o: &FogAccumulator, w: f32) {
        if o.weight > 0.0 {
            let k = w / o.weight;
            for i in 0..3 {
                self.color[i] += o.color[i] * k;
            }
            self.density += o.density * k;
            self.start += o.start * k;
            self.opaque += o.opaque * k;
        }
    }

    /// Divided by `weight`, when the density sum is positive.
    pub fn resolve(&self, weight: f32) -> FogLayer {
        if weight > 0.0 && self.density > 0.0 {
            let k = 1.0 / weight;
            FogLayer { color: self.color.map(|c| c * k), max_density: self.density * k, start: self.start * k, opaque: self.opaque * k }
        } else {
            FogLayer::default()
        }
    }
}

/// `scenario_fog_accumulate_sky` (M `0x584600`, 3-h2 §4.2): the sky's light
/// cones by the camera's forward vector, then its base blocks weighted by
/// what the cones left. Returns the atmospheric, secondary and sky fog
/// accumulators.
pub fn accumulate_sky(sky: &Halo2Sky, forward: [f32; 3]) -> [FogAccumulator; 3] {
    let mut acc = [FogAccumulator::default(); 3];
    let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let fl = len(forward).max(1e-6);
    for light in &sky.lights {
        let d = light.direction;
        let opposite = [-d[0], -d[1], d[2]];
        for (dir, cone) in [(d, light.fog.as_ref()), (opposite, light.fog_opposite.as_ref())] {
            let Some(c) = cone else { continue };
            let dl = len(dir).max(1e-6);
            let cos = ((dir[0] * forward[0] + dir[1] * forward[1] + dir[2] * forward[2]) / (dl * fl)).clamp(-1.0, 1.0);
            let theta = cos.acos();
            let (lower, upper) = c.cone;
            if upper <= lower {
                continue;
            }
            let w = ((theta - upper) / (lower - upper)).clamp(0.0, 1.0);
            acc[0].add(&c.layer, w * c.atmospheric_influence);
            acc[1].add(&c.layer, w * c.secondary_influence);
            acc[2].add(&c.layer, w * c.sky_fog_influence);
        }
    }
    let left = acc[0].remaining * acc[1].remaining;
    if let Some(a) = &sky.atmospheric {
        acc[0].add(a, left);
    }
    if let Some(s) = &sky.secondary {
        acc[1].add(s, left);
    }
    if let Some((color, density)) = sky.sky_fog {
        let r = acc[2].remaining;
        acc[2].add(&FogLayer { color, max_density: density, start: 0.0, opaque: 0.0 }, r);
    }
    acc
}

/// What the level's fog needs, per BSP and level-wide.
#[derive(Debug, Clone, Default)]
pub struct Halo2FogLevel {
    pub palette: Vec<FogPaletteEntry>,
    /// Per `planar fog palette` entry of the root scenario.
    pub planar_palette: Vec<Option<PlanarFog>>,
    /// Palette rows that name one fog share the same cluster mask.
    pub planar_rows: Vec<u16>,
    /// Per scenario sky.
    pub skies: Vec<Option<Halo2Sky>>,
    /// Scenario flag `always draw sky`.
    pub always_draw_sky: bool,
    pub bsps: Vec<Halo2FogBsp>,
}

/// The fog mode (`render_fog_choose_mode`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FogMode {
    #[default]
    None,
    Atmospheric,
    SkyFogOnly,
    Planar,
    /// Modes 4 and 5 (`0x66BF90`): deep under a planar fog. Its color,
    /// density, start and distance stand in the atmospheric or the secondary
    /// layer, and the whole frame is fogged by that; the planar fog itself is
    /// off (density and eye density 0, blend 1).
    PlanarAsAtmospheric,
    PlanarAsSecondary,
}

/// The planar fog of a view.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanarView {
    pub tag: Option<TagReference>,
    /// The `planar fog palette` entry `tag` stands in.
    pub planar: Option<u16>,
    pub plane: RealPlane3d,
    pub plane_valid: bool,
    /// `scenario_fog_gather_planar`'s result (M `0x583820`): the camera's
    /// cluster names the fog by its designator with no visible fog plane.
    /// Only this takes the eye distance −max depth and eye density 1 in
    /// `scenario_fog_compute_planar` (M `0x582AC0`); an eye below a valid
    /// plane is [`Self::submerged`] and takes its density from its depth.
    pub immersed: bool,
    /// Immersed, or below the valid fog plane: the gather's test for the
    /// tag's `do not render unless submerged`, and nothing else.
    pub submerged: bool,
    pub color: [f32; 3],
    pub max_density: f32,
    pub max_distance: f32,
    pub max_depth: f32,
    pub eye_offset_scale: f32,
    pub eye_distance: f32,
    pub eye_density: f32,
    pub min_distance: f32,
    /// The depths above the plane between which the atmospheric fog takes
    /// over: an eighth of the end, and the end.
    pub atmospheric_depth: (f32, f32),
    pub atmospheric_planar_blend: f32,
}

/// `render_fog`: what one view's fog passes, sky and clear read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2RenderFog {
    pub mode: FogMode,
    /// +276 (`0x66E6C0`): the sections in the planar fog draw it alone, and
    /// the atmospheric fog comes from the full-screen pass.
    pub planar_separate: bool,
    pub clear_color: [f32; 3],
    /// The scenario sky index drawn, if any.
    pub sky: Option<u16>,
    pub draw_sky: bool,
    pub draw_sky_fog: bool,
    /// The far clip when opaque fog pulls it in.
    pub view_max_distance: Option<f32>,
    pub atmospheric: FogLayer,
    pub secondary: FogLayer,
    /// Premultiplied sky fog color and its alpha.
    pub sky_fog_color: [f32; 3],
    pub sky_fog_alpha: f32,
    pub patchy: PatchyFog,
    pub planar: PlanarView,
    pub planar_override: (FogLayer, f32),
    pub bloom: BloomOverride,
    pub immersion: CameraImmersion,
    pub atmospheric_secondary_blend: f32,
    /// The queue the gather ran over.
    pub queue: Vec<(u16, f32)>,
}

impl Halo2RenderFog {
    /// The full-screen atmospheric pass runs (`0xA9C350`): in the atmospheric
    /// mode, with a planar fog folded into a layer, and beside a planar fog
    /// that draws apart. It carries the sky fog's color; without it the sky
    /// fog has a pass of its own ([`Self::draw_sky_fog`]).
    pub fn screen_fog(&self) -> bool {
        match self.mode {
            FogMode::Atmospheric | FogMode::PlanarAsAtmospheric | FogMode::PlanarAsSecondary => true,
            FogMode::Planar => self.planar_separate,
            FogMode::None | FogMode::SkyFogOnly => false,
        }
    }

    /// The mode of a view with a planar fog of some density (`0x66BF90`). The
    /// eye deep in it and no atmospheric fog between: the planar fog takes the
    /// place of a layer without density, or of one that starts beyond the
    /// distance at which the planar fog hides everything.
    fn planar_mode(&self) -> FogMode {
        let planar = &self.planar;
        if planar.eye_density < 1.0 || planar.atmospheric_planar_blend > 0.0 {
            return FogMode::Planar;
        }
        let hidden = |layer: &FogLayer| planar.max_density >= 1.0 && layer.start >= planar.max_distance;
        if self.atmospheric.max_density <= 0.0 {
            FogMode::PlanarAsAtmospheric
        } else if self.secondary.max_density <= 0.0 {
            FogMode::PlanarAsSecondary
        } else if hidden(&self.atmospheric) {
            FogMode::PlanarAsAtmospheric
        } else if hidden(&self.secondary) {
            FogMode::PlanarAsSecondary
        } else {
            FogMode::Planar
        }
    }
}

impl PlanarView {
    /// The planar fog as an atmospheric layer; the planar fog is off after it.
    fn fold(&mut self) -> FogLayer {
        let layer = FogLayer { color: self.color, max_density: self.max_density, start: self.min_distance, opaque: self.max_distance };
        self.max_density = 0.0;
        self.eye_density = 0.0;
        self.atmospheric_planar_blend = 1.0;
        layer
    }
}

fn snap(v: f32) -> f32 {
    if v < 1e-4 {
        0.0
    } else if v > 0.9999 {
        1.0
    } else {
        v
    }
}

impl Halo2FogLevel {
    /// The fog of the level's active BSPs. A tag that cannot be read leaves
    /// its entry empty, with a note.
    pub fn read(level: &Level, tags: &Tags) -> Halo2FogLevel {
        let scenario = &level.scenario;
        // The atmospheric palette belongs to the tag that holds the clusters'
        // data: the cluster data resource, or the scenario itself.
        let owner = &scenario.owner(Category::ClusterData, None, PlacementSource::Scenario).key;
        let palette = tags.noted(tags.tag(owner)).map(|tag| read_fog_palette(&tag.root())).unwrap_or_default();
        let mixed = palette.iter().filter(|entry| entry.mixers > 0).count();
        if mixed > 0 {
            tags.note(format!("{mixed} fog palette entries have mixers: not applied (they follow script interpolators)"));
        }
        let planar_fog = |fog: &TagReference| tags.noted(tags.tag(fog)).map(|tag| PlanarFog::from_tag(fog, &tag.root()));
        let sky = |sky: &TagReference| tags.noted(tags.tag(sky)).map(|tag| Halo2Sky::from_tag(sky, &tag.root()));
        let planar_palette: Vec<_> = scenario.cluster_palettes.planar_fog.iter().map(|fog| fog.as_ref().and_then(planar_fog)).collect();
        let planar_rows = planar_rows(&planar_palette);
        let bsps = level.bsps.iter().map(|bsp| Halo2FogBsp::read(scenario, bsp, tags, &planar_rows)).collect();
        Halo2FogLevel {
            palette,
            planar_palette,
            planar_rows,
            skies: scenario.skies.iter().map(|row| row.sky.as_ref().and_then(sky)).collect(),
            always_draw_sky: scenario.settings.flags.always_draw_sky,
            bsps,
        }
    }

    pub fn bsp(&self, index: BspIndex) -> Option<&Halo2FogBsp> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// Whether `cluster` owns the sky the camera's cluster sees (H2 Sapien
    /// 0x81D870): the camera stands in a cluster (0x826D70, set by
    /// `render_view` 0x803204), that cluster sees a sky with a render model
    /// ([`Self::visible_sky`]; `render_view` keeps the index and the answer of
    /// 0x617BD0 at 0x803224 and 0x80321C), the BSP has `sky owner cluster`
    /// elements, and that sky's element is `cluster`. The game also reads
    /// byte 0xF6963F, which is 1 in the image and has no writer.
    pub fn owns_visible_sky(&self, cluster: ClusterReference, camera: Option<ClusterReference>) -> bool {
        self.visible_sky_owner(camera).is_some_and(|(owner, _)| owner == cluster)
    }

    /// The cluster that [`Self::owns_visible_sky`] holds for, with its sky.
    pub fn visible_sky_owner(&self, camera: Option<ClusterReference>) -> Option<(ClusterReference, &Halo2Sky)> {
        let camera = camera?;
        let bsp = self.bsp(camera.bsp)?;
        let sky = usize::from(self.visible_sky(bsp.clusters.get(usize::from(camera.cluster))?)?);
        let cluster = u16::try_from(*bsp.sky_owner_clusters.get(sky)?).ok()?;
        Some((ClusterReference { bsp: camera.bsp, cluster }, self.skies.get(sky)?.as_ref()?))
    }

    /// A level of one BSP and one sky, which cluster 0 sees and cluster 1 owns.
    #[cfg(any(test, feature = "test-support"))]
    pub fn owning(sky: Halo2Sky) -> Self {
        let render_model = Some(TagReference { group: Some(u32::from_be_bytes(*b"mode")), path: "sky\\model".into() });
        let cluster = |visible_sky: i8| ClusterFog { sky: -1, visible_sky, atmospheric_fog: -1, planar_fog_designator: -1, visible_fog_plane: -1 };
        let bsp = Halo2FogBsp { index: 0, clusters: vec![cluster(0), cluster(-1)], sky_owner_clusters: vec![1], ..Halo2FogBsp::default() };
        Self { skies: vec![Some(Halo2Sky { render_model, ..sky })], bsps: vec![bsp], ..Self::default() }
    }

    /// `structure_cluster_in_planar_fog` (Sapien 0x5D5420) compares fog tag
    /// datums. The cluster's mask is keyed by the canonical row of that tag.
    pub fn in_planar_fog(&self, bsp: BspIndex, cluster: u16, planar: u16) -> bool {
        let Some(planar) = self.planar_rows.get(usize::from(planar)) else { return false };
        let cluster = usize::from(cluster);
        self.bsp(bsp).and_then(|bsp| bsp.planar_clusters.get(planar))
            .and_then(|mask| mask.get(cluster / 64))
            .is_some_and(|word| *word & (1 << (cluster % 64)) != 0)
    }

    /// `scenario_fog_cluster_get_sky` (M `0x584E30`): the cluster's `scenario
    /// sky index`; else its visible sky unless that sky's fog only affects
    /// containing clusters; else the BSP's default sky.
    pub fn cluster_fog_sky(&self, bsp: &Halo2FogBsp, c: &ClusterFog) -> Option<u16> {
        if c.sky >= 0 {
            return Some(c.sky as u16);
        }
        if c.visible_sky >= 0 {
            let only_containing = self.skies.get(c.visible_sky as usize).and_then(Option::as_ref).is_some_and(|s| s.fog_only_affects_containing_clusters);
            if !only_containing {
                return Some(c.visible_sky as u16);
            }
        }
        bsp.default_sky
    }

    /// `structure_get_sky` (M `0x529DB0`): the camera cluster's visible sky,
    /// else sky 0 under `always draw sky`; `None` when that sky has no render
    /// model.
    pub fn visible_sky(&self, c: &ClusterFog) -> Option<u16> {
        let index = if c.visible_sky >= 0 {
            c.visible_sky as u16
        } else if self.always_draw_sky && !self.skies.is_empty() {
            0
        } else {
            return None;
        };
        self.skies.get(usize::from(index)).and_then(Option::as_ref).filter(|s| s.render_model.is_some()).map(|_| index)
    }

    /// The view's fog for a camera in `cluster` of `bsp` (module doc).
    /// `None` cluster: no fog, no sky (the camera is outside every cluster).
    pub fn render_fog(&self, bsp: BspIndex, cluster: Option<u16>, camera: RealPoint3d, forward: [f32; 3]) -> Halo2RenderFog {
        let mut out = Halo2RenderFog::default();
        let (Some(b), Some(cluster)) = (self.bsp(bsp), cluster) else { return out };
        let Some(camera_cluster) = b.clusters.get(usize::from(cluster)) else { return out };
        let cam = [camera.x, camera.y, camera.z];
        out.queue = cluster_queue(b, cluster, cam);

        // The gather.
        let (mut atm, mut sec, mut planar_ov, mut skyfog) = (FogAccumulator::default(), FogAccumulator::default(), FogAccumulator::default(), FogAccumulator::default());
        let (mut w_atm, mut w_sec, mut w_planar, mut w_sky) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut patchy_sum = PatchyFog::default();
        let (mut w_patchy, mut patchy_best) = (0.0f32, 0.0f32);
        let (mut bloom_sum, mut bloom_w, mut bloom_left) = (BloomOverride::default(), 0.0f32, 1.0f32);
        let add_patchy = |p: &PatchyFog, w: f32, is_camera: bool, sum: &mut PatchyFog, best: &mut f32| {
            if p.density.1 <= 0.0 || p.tag.is_none() {
                return false;
            }
            for k in 0..3 {
                sum.color[k] += p.color[k] * w;
            }
            sum.density.0 += p.density.0 * w;
            sum.density.1 += p.density.1 * w;
            sum.distance.0 += p.distance.0 * w;
            sum.distance.1 += p.distance.1 * w;
            if is_camera || w > *best {
                sum.tag.clone_from(&p.tag);
                *best = w;
            }
            true
        };
        let add_bloom = |o: &BloomOverride, w: f32, sum: &mut BloomOverride, weight: &mut f32, left: &mut f32| {
            if o.amount > 0.0 {
                let w = w.min(1.0);
                sum.amount += o.amount * w;
                sum.threshold += o.threshold * w;
                sum.brightness += o.brightness * w;
                sum.gamma_power += if o.gamma_power == 0.0 { 1.0 } else { o.gamma_power } * w;
                *weight += w;
                *left *= 1.0 - w;
            }
        };
        for &(c, d) in &out.queue {
            let Some(cf) = b.clusters.get(usize::from(c)) else { continue };
            let is_camera = c == cluster;
            let entry = if cf.atmospheric_fog >= 0 { self.palette.get(cf.atmospheric_fog as usize) } else { None };
            let sky = if cf.atmospheric_fog < 0 { self.cluster_fog_sky(b, cf).and_then(|s| self.skies.get(usize::from(s))).and_then(Option::as_ref) } else { None };
            if let Some(e) = entry {
                let spread = if e.spread_distance <= 0.0 { 1.0 } else { e.spread_distance.min(10.0) };
                let w = (1.0 - d / spread).clamp(0.0, 1.0);
                if is_camera {
                    out.immersion = e.immersion;
                }
                if w <= 0.0 {
                    continue;
                }
                atm.add(&e.atmospheric, w);
                sec.add(&e.secondary, w);
                planar_ov.add(&FogLayer { color: e.planar_color, max_density: e.planar_max_density, start: e.planar_min_distance_bias, opaque: e.planar_override_amount }, w);
                w_atm += w;
                w_sec += w;
                w_planar += w;
                let had = add_patchy(&e.patchy, w, is_camera, &mut patchy_sum, &mut patchy_best);
                if had {
                    w_patchy += w;
                } else {
                    w_patchy += (1.0 - d).max(0.0);
                }
                add_bloom(&e.bloom, w, &mut bloom_sum, &mut bloom_w, &mut bloom_left);
            } else if let Some(s) = sky {
                let spread = if s.fog_spread_distance <= 0.0 { 1.0 } else { s.fog_spread_distance.min(10.0) };
                let w = (1.0 - d / spread).clamp(0.0, 1.0);
                if w <= 0.0 {
                    continue;
                }
                let [a, s2, f] = accumulate_sky(s, forward);
                let w1 = w.min(1.0);
                atm.add_normalised(&a, w1);
                sec.add_normalised(&s2, w1);
                skyfog.add_normalised(&f, w1);
                w_atm += w1;
                w_sec += w1;
                w_sky += w1;
                w_planar += w;
                atm.remaining *= 1.0 - w1;
                sec.remaining *= 1.0 - w1;
                skyfog.remaining *= 1.0 - w1;
                let had = s.patchy.as_ref().is_some_and(|p| add_patchy(p, w, is_camera, &mut patchy_sum, &mut patchy_best));
                if had {
                    w_patchy += w;
                } else {
                    w_patchy += (1.0 - d).max(0.0);
                }
                add_bloom(&s.bloom, w1, &mut bloom_sum, &mut bloom_w, &mut bloom_left);
            } else {
                // No fog: dilutes every slot.
                let w = (1.0 - d).max(0.0);
                w_atm += w;
                w_sec += w;
                w_planar += w;
                w_sky += w;
                w_patchy += w;
            }
        }
        out.atmospheric = atm.resolve(w_atm);
        out.secondary = sec.resolve(w_sec);
        let ov = planar_ov.resolve(w_planar);
        out.planar_override = (FogLayer { color: ov.color, max_density: ov.max_density, start: ov.start, opaque: 0.0 }, ov.opaque);
        let sky_fog = skyfog.resolve(w_sky);
        if w_patchy > 0.0 && patchy_sum.density.1 > 0.0 {
            let k = 1.0 / w_patchy;
            out.patchy = PatchyFog {
                color: patchy_sum.color.map(|c| c * k),
                density: (patchy_sum.density.0 * k, patchy_sum.density.1 * k),
                distance: (patchy_sum.distance.0 * k, patchy_sum.distance.1 * k),
                tag: patchy_sum.tag,
            };
        }
        if bloom_w > 0.0 {
            let k = 1.0 / bloom_w;
            out.bloom = BloomOverride {
                amount: (bloom_sum.amount * k * (1.0 - bloom_left)).clamp(0.0, 1.0),
                threshold: (bloom_sum.threshold * k).clamp(0.0, 1.0),
                brightness: (bloom_sum.brightness * k).clamp(0.0, 1.0),
                gamma_power: bloom_sum.gamma_power * k,
            };
        }
        // Camera immersion zeroes the densities it disables (M `0x5812C0`).
        if out.immersion.disable_atmospheric_fog {
            out.atmospheric.max_density = 0.0;
        }
        if out.immersion.disable_secondary_fog {
            out.secondary.max_density = 0.0;
        }

        // The planar fog of the camera's cluster.
        out.planar = self.planar_view(b, *camera_cluster, cam, forward, &out);
        if out.immersion.disable_planar_fog {
            out.planar.max_density = 0.0;
        }
        // The sky fog color, premultiplied (tail of M `0x582AC0`).
        let density = sky_fog.max_density.clamp(0.0, 1.0);
        let (mut color, mut alpha) = (sky_fog.color.map(|c| (c * density).clamp(0.0, 1.0)), density);
        // The game's test is the eye density (M `0x582AC0` tail: `+268 >
        // 0`), so the planar color comes in by the eye's depth below the
        // plane, not all at once when it crosses it.
        if out.planar.eye_density > 0.0 && out.planar.max_density > 0.0 {
            let p = (out.planar.eye_density * out.planar.max_density).clamp(0.0, 1.0);
            color = [0, 1, 2].map(|k| (out.planar.color[k] * p + sky_fog.color[k] * (1.0 - p) * density).clamp(0.0, 1.0));
            alpha = 1.0 - (1.0 - p) * (1.0 - density);
        }
        out.sky_fog_color = color.map(snap);
        out.sky_fog_alpha = snap(alpha);

        // The mode.
        let any_atmospheric = out.atmospheric.max_density > 0.0 || out.secondary.max_density > 0.0;
        out.mode = if out.planar.tag.is_some() && out.planar.max_density > 0.0 {
            out.planar_mode()
        } else if any_atmospheric {
            FogMode::Atmospheric
        } else if out.sky_fog_alpha > 0.0 {
            FogMode::SkyFogOnly
        } else {
            FogMode::None
        };
        match out.mode {
            FogMode::PlanarAsAtmospheric => out.atmospheric = out.planar.fold(),
            FogMode::PlanarAsSecondary => out.secondary = out.planar.fold(),
            FogMode::Planar => {
                let fog = out.planar.planar.and_then(|planar| self.planar_palette.get(usize::from(planar))).and_then(Option::as_ref);
                out.planar_separate = RASTERIZER_FOG_PLANAR_SEPARATE_ENABLED
                    && fog.is_some_and(|fog| fog.render_only_submerged_geometry)
                    && out.planar.eye_density <= 0.0
                    && out.planar.atmospheric_planar_blend <= 0.0;
            }
            FogMode::None | FogMode::Atmospheric | FogMode::SkyFogOnly => {}
        }

        // Sky, clear color, far clip (0x66E300; 1-h2 §4.2, §5.3): the fog's
        // color is behind the frame only where no sky is drawn.
        out.sky = self.visible_sky(camera_cluster);
        let sky = out.sky.and_then(|s| self.skies.get(usize::from(s))).and_then(Option::as_ref);
        let (d1, d2) = (out.atmospheric.max_density, out.secondary.max_density);
        if sky.is_some() {
            if out.sky_fog_alpha >= 1.0 {
                out.clear_color = out.sky_fog_color;
            } else {
                out.draw_sky = true;
                out.draw_sky_fog = out.sky_fog_alpha > 0.0 && !out.screen_fog();
            }
        } else if out.mode != FogMode::Planar && (d1 >= 1.0 || d2 >= 1.0) {
            // Two layers mix as they do in the full-screen pass.
            let a = out.atmospheric_secondary_blend;
            let wa = (1.0 - (1.0 - a) * d2) * d1;
            let ws = (1.0 - a * d1) * d2;
            out.clear_color = [0, 1, 2].map(|k| (out.atmospheric.color[k] * wa + out.secondary.color[k] * ws).clamp(0.0, 1.0));
            out.view_max_distance = Some(match (d1 >= 1.0, d2 >= 1.0) {
                (true, true) => out.atmospheric.opaque.max(out.secondary.opaque),
                (true, false) => out.atmospheric.opaque,
                (false, _) => out.secondary.opaque,
            });
        }
        // `render_player_window` (0x69EAD0) overwrites the clear color with
        // the sky's own (`structure_get_sky` 0x529DB0, flags 0x20) after
        // `scenario_fog_compute_render_fog` set it: the sky's wins.
        if let Some(s) = sky.filter(|s| s.use_clear_color) {
            out.clear_color = s.clear_color;
        }
        out
    }

    /// `scenario_fog_gather_planar` + `scenario_fog_compute_planar` (3-h2
    /// §2.1–2.2).
    fn planar_view(&self, b: &Halo2FogBsp, c: ClusterFog, cam: [f32; 3], forward: [f32; 3], fog: &Halo2RenderFog) -> PlanarView {
        let mut v = PlanarView {
            plane: RealPlane3d { i: forward[0], j: forward[1], k: forward[2], d: forward[0] * cam[0] + forward[1] * cam[1] + forward[2] * cam[2] },
            atmospheric_planar_blend: 1.0,
            ..PlanarView::default()
        };
        let mut tag_index: Option<usize> = None;
        if c.visible_fog_plane >= 0 {
            if let Some(fp) = b.fog_planes.get(c.visible_fog_plane as usize) {
                v.plane = fp.plane;
                v.plane_valid = true;
                tag_index = usize::try_from(fp.planar_fog).ok();
            }
        } else if c.planar_fog_designator >= 0 {
            tag_index = Some((c.planar_fog_designator as u8 & 0x7F) as usize);
            v.immersed = true;
            v.submerged = true;
        }
        let distance = |p: &RealPlane3d| p.i * cam[0] + p.j * cam[1] + p.k * cam[2] - p.d;
        let tag = tag_index.and_then(|i| self.planar_palette.get(i)).and_then(Option::as_ref);
        if let Some(t) = tag {
            if v.plane_valid && distance(&v.plane) < 0.0 {
                v.submerged = true;
            }
            if !t.do_not_render && (!t.do_not_render_unless_submerged || v.submerged) {
                v.tag = Some(t.tag.clone());
                v.planar = tag_index.and_then(|index| u16::try_from(index).ok());
                v.color = t.color;
                v.max_density = t.max_density;
                v.max_distance = t.opaque_distance;
                v.max_depth = t.opaque_depth;
                v.eye_offset_scale = t.eye_offset_scale.clamp(-1.0, 1.0);
                v.atmospheric_depth = t.atmospheric_planar_depth;
                if v.immersed && !v.plane_valid {
                    v.plane = RealPlane3d { i: forward[0], j: forward[1], k: forward[2], d: t.opaque_distance.max(t.opaque_depth) };
                }
            }
        }
        let (ov, amount) = &fog.planar_override;
        if *amount > 0.0 {
            for k in 0..3 {
                v.color[k] += (ov.color[k] - v.color[k]) * amount;
            }
            v.max_density += (ov.max_density - v.max_density) * amount;
            v.plane_valid = true;
        }
        if v.max_density <= 0.0 {
            v.atmospheric_planar_blend = 1.0;
            return v;
        }
        let d = if v.immersed { -v.max_depth } else { distance(&v.plane) };
        v.eye_distance = d;
        v.eye_density = if v.immersed { 1.0 } else { snap((-d / v.max_depth.max(1e-4)).clamp(0.0, 1.0)) };
        v.min_distance = -(d.max(0.0) * v.eye_offset_scale / v.max_distance.max(1e-4)) + amount * ov.start;
        // Below the plane in a cluster that is not in this fog: on the plane.
        let in_fog = tag_index.is_some() && fog_designator(c.planar_fog_designator, &b.fog_planes).0.map(usize::from) == tag_index;
        if d < 0.0 && !in_fog && !v.immersed {
            v.eye_distance = 0.0;
            v.eye_density = 0.0;
            v.min_distance = 0.0;
        }
        // 0x668650 (0x6688A7..0x6688F9) keeps the end alone and starts at an
        // eighth of it. A pair the tag leaves unset is (1023, 1024) before.
        let end = if v.atmospheric_depth.1 > v.atmospheric_depth.0 { v.atmospheric_depth.1.max(1e-4) } else { 1024.0 };
        let (lo, hi) = (end * 0.125, end);
        v.atmospheric_depth = (lo, hi);
        v.atmospheric_planar_blend = if fog.atmospheric.max_density <= 0.0 && fog.secondary.max_density <= 0.0 {
            0.0
        } else {
            snap(((v.eye_distance - lo) / (hi - lo)).clamp(0.0, 1.0))
        };
        v
    }
}

/// The first palette row naming each fog, comparing tag identity once at load.
fn planar_rows(palette: &[Option<PlanarFog>]) -> Vec<u16> {
    let mut known = BTreeMap::new();
    (0..=u16::MAX).zip(palette).map(|(row, fog)| {
        fog.as_ref().map_or(row, |fog| *known.entry((fog.tag.group, TagName::new(&fog.tag.path))).or_insert(row))
    }).collect()
}

/// Bloom's threshold and brightness for a view (`rasterizer_postprocess_
/// scene` M `0x90CCA0`, 3-h2 §3.1): defaults 0.9 and `clamp01((0.5 + 1) ×
/// 0.5 × 0.5)` = 0.375, each lerped toward the override by its amount.
pub fn bloom_parameters(o: &BloomOverride) -> (f32, f32) {
    let (mut threshold, mut brightness) = (0.9f32, ((0.5f32 + 1.0) * 0.5 * 0.5).clamp(0.0, 1.0));
    if o.amount > 0.0 {
        threshold += (o.threshold - threshold) * o.amount;
        brightness += (o.brightness - brightness) * o.amount;
    }
    (threshold, brightness)
}

/// The gamma a view starts from: the render globals' `+0x3F8` (MCC Sapien
/// `0xA92720`, read by the gamma pass at `0xAA2E9D`). Every reset sets it to
/// 1.0 (`0xA92773`, `0xA92827`) and only a script command changes it
/// (`0x719E70` → `0xA92840`, clamped to 0..5); the editor runs no scripts.
pub const RENDER_GAMMA_AT_RESET: f32 = 1.0;

/// Gamma for a view (`rasterizer_gamma_brightness_pass` M `0x944AC0`, MCC
/// Sapien `0xAA2D90`): `base` ([`RENDER_GAMMA_AT_RESET`] unless a script set
/// it), lerped toward the override's `gamma power` by its amount (`0xAA2EFA`);
/// below 0.1 → 1.0 (`0xAA2F25`).
pub fn gamma(o: &BloomOverride, base: f32) -> f32 {
    let mut g = base;
    if o.amount > 0.0 {
        g += (o.gamma_power - g) * o.amount.clamp(0.0, 1.0);
    }
    if g < 0.1 { 1.0 } else { g }
}

// The planar fog layer's section flags.

/// `objects` (instance, the clusters listing it) for the planar fog palette row
/// (`None`: no cluster is in it). Objects take the structure's flags
/// (`visibility_collection_get_section_flags`, Sapien `0x673E70`, called
/// for objects by `0x6732C0`), their `0x400` set when any cluster listing
/// them is in this fog (the object walk `0x6746F0`, from `0x671700`, ORs
/// `0x400` per cluster by `structure_cluster_in_planar_fog`).
pub fn planar_split_instances(fog: &Halo2FogLevel, planar: Option<u16>, flags: PlanarFlags, structure: &[(u32, BspIndex, u16)], objects: &[(u32, Vec<(BspIndex, u16)>)]) -> [Vec<u32>; 3] {
    let in_fog = |bsp: BspIndex, cluster: u16| planar.is_some_and(|row| fog.in_planar_fog(bsp, cluster, row));
    let structure = structure.iter().map(|&(instance, bsp, cluster)| (instance, in_fog(bsp, cluster)));
    let objects = objects.iter().map(|(instance, clusters)| (*instance, clusters.iter().any(|&(bsp, cluster)| in_fog(bsp, cluster))));
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for (instance, inside) in structure.chain(objects) {
        if let Some(implementation) = flags.implementation(inside) {
            out[implementation].push(instance);
        }
    }
    out
}

/// `rasterizer_fog_planar_separate_enabled` (`0xF8DEAA`): 1 in the image, a
/// console global nothing else writes.
const RASTERIZER_FOG_PLANAR_SEPARATE_ENABLED: bool = true;

/// The view's planar fog state the section flags read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarFlags {
    pub separate: bool,
    pub above: bool,
    pub extends: bool,
}

impl PlanarFlags {
    /// A section's implementation (`None`: no `0x80`, not drawn in layer
    /// 16) by whether its cluster is in this fog (see `planar_split`).
    pub fn implementation(self, inside: bool) -> Option<usize> {
        if self.separate {
            return inside.then_some(2);
        }
        Some(if self.above && !inside && !self.extends { 1 } else { 0 })
    }
}

/// The planar fog pass's vertex rows for `fog` seen from `camera` looking
/// along `forward` (3-h2-carryover §2.3), each `(xyz, w)` dotted with
/// `(P, 1)`: c12 the atmospheric coordinate `(P·F − E·F − min₁)/(max₁ −
/// min₁)`, c16 the secondary's, c14 the planar distance `(P·F − E·F −
/// planar min distance)/Dmax`, c13 the depth below the plane `(d − N·P)/Hmax`.
/// Denominators are floored at 1e-4.
pub fn fog_rows(fog: &Halo2RenderFog, camera: [f32; 3], forward: [f32; 3]) -> [[f32; 4]; 4] {
    let ef = camera[0] * forward[0] + camera[1] * forward[1] + camera[2] * forward[2];
    let distance = |min: f32, max: f32| {
        let range = (max - min).max(1e-4);
        [forward[0] / range, forward[1] / range, forward[2] / range, -(min + ef) / range]
    };
    let planar = &fog.planar;
    let dmax = planar.max_distance.max(1e-4);
    let hmax = planar.max_depth.max(1e-4);
    let n = &planar.plane;
    [
        distance(fog.atmospheric.start, fog.atmospheric.opaque),
        distance(fog.secondary.start, fog.secondary.opaque),
        [forward[0] / dmax, forward[1] / dmax, forward[2] / dmax, -(planar.min_distance + ef) / dmax],
        [-n.i / hmax, -n.j / hmax, -n.k / hmax, n.d / hmax],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bsp_two_clusters(distance_portal_x: f32) -> Halo2FogBsp {
        Halo2FogBsp {
            index: 0,
            clusters: vec![ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: 0, planar_fog_designator: -1, visible_fog_plane: -1 }; 2],
            cluster_portals: vec![vec![0], vec![0]],
            portals: vec![FogPortal {
                back: 0,
                front: 1,
                plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: distance_portal_x },
                centroid: [distance_portal_x, 0.0, 0.0],
                radius: 5.0,
            }],
            fog_planes: Vec::new(),
            default_sky: None,
            planar_clusters: BTreeMap::new(),
            sky_owner_clusters: Vec::new(),
        }
    }

    #[test]
    fn queue_admits_portals_under_ten_units() {
        let near = cluster_queue(&bsp_two_clusters(4.0), 0, [0.0; 3]);
        assert_eq!(near, vec![(0, 0.0), (1, 4.0)]);
        let far = cluster_queue(&bsp_two_clusters(12.0), 0, [0.0; 3]);
        assert_eq!(far, vec![(0, 0.0)]);
    }

    #[test]
    fn portal_distance_is_plane_inside_and_centroid_outside() {
        let p = FogPortal { back: 0, front: 1, plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 0.0 }, centroid: [0.0; 3], radius: 2.0 };
        assert!((portal_distance(&p, [3.0, 1.0, 0.0]) - 3.0).abs() < 1e-6);
        assert!((portal_distance(&p, [3.0, 4.0, 0.0]) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn gather_weights_by_spread_and_divides_by_weight() {
        let entry = |d: f32| FogPaletteEntry {
            atmospheric: FogLayer { color: [1.0, 0.5, 0.0], max_density: d, start: 2.0, opaque: 20.0 },
            spread_distance: 8.0,
            ..FogPaletteEntry::default()
        };
        let mut b = bsp_two_clusters(4.0);
        b.clusters[1].atmospheric_fog = 1;
        let level = Halo2FogLevel { palette: vec![entry(1.0), entry(0.5)], bsps: vec![b], ..Halo2FogLevel::default() };
        let f = level.render_fog(0, Some(0), RealPoint3d::default(), [1.0, 0.0, 0.0]);
        // Weights 1 and 1 − 4/8 = 0.5: density (1 + 0.25) / 1.5.
        assert!((f.atmospheric.max_density - 1.25 / 1.5).abs() < 1e-5, "{:?}", f.atmospheric);
        assert_eq!(f.mode, FogMode::Atmospheric);
        // The same entry everywhere at density 1, no sky: opaque fog sets the
        // clear color and the far clip.
        let mut b2 = bsp_two_clusters(4.0);
        b2.clusters[1].atmospheric_fog = 0;
        let level2 = Halo2FogLevel { palette: vec![entry(1.0)], bsps: vec![b2], ..Halo2FogLevel::default() };
        let f2 = level2.render_fog(0, Some(0), RealPoint3d::default(), [1.0, 0.0, 0.0]);
        assert_eq!(f2.view_max_distance, Some(20.0));
        assert_eq!(f2.clear_color, [1.0, 0.5, 0.0]);
        // Outside every cluster: nothing.
        assert_eq!(level2.render_fog(0, None, RealPoint3d::default(), [1.0, 0.0, 0.0]).mode, FogMode::None);
    }

    #[test]
    fn sky_fog_takes_what_the_cones_leave() {
        let sky = Halo2Sky {
            sky_fog: Some(([1.0; 3], 0.8)),
            lights: vec![SkyLightFog {
                direction: [1.0, 0.0, 0.0],
                fog: Some(LightFogCone {
                    layer: FogLayer { color: [0.0, 0.0, 1.0], max_density: 1.0, start: 0.0, opaque: 10.0 },
                    cone: (10f32.to_radians(), 40f32.to_radians()),
                    atmospheric_influence: 0.0,
                    secondary_influence: 0.0,
                    sky_fog_influence: 1.0,
                }),
                fog_opposite: None,
            }],
            ..Halo2Sky::default()
        };
        // Looking at the light: the cone takes it all, the base gets nothing.
        let at = accumulate_sky(&sky, [1.0, 0.0, 0.0]);
        assert_eq!(at[2].remaining, 0.0);
        assert!((at[2].color[2] - 1.0).abs() < 1e-6 && at[2].color[0] == 0.0);
        // Looking away: the base sky fog alone.
        let away = accumulate_sky(&sky, [-1.0, 0.0, 0.0]);
        assert!((away[2].density - 0.8).abs() < 1e-6 && away[2].color[0] == 1.0);
    }

    /// Ascension's shape: one BSP fog plane at z = −2 naming `big_fog`
    /// (max density 1, opaque depth 18), cluster 0 in it through the plane
    /// (designator 0x80), cluster 1 naming it by designator 0 with no plane.
    fn planar_level(unless_submerged: bool) -> Halo2FogLevel {
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: "big_fog".into() };
        let fog = PlanarFog { tag, max_density: 1.0, opaque_depth: 18.0, color: [0.4; 3], do_not_render_unless_submerged: unless_submerged, ..PlanarFog::default() };
        let mut b = bsp_two_clusters(4.0);
        b.clusters[0] = ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: -1, planar_fog_designator: -128, visible_fog_plane: 0 };
        b.clusters[1] = ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: -1, planar_fog_designator: 0, visible_fog_plane: -1 };
        b.fog_planes = vec![FogPlane { planar_fog: 0, plane: RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: -2.0 } }];
        Halo2FogLevel { planar_palette: vec![Some(fog)], bsps: vec![b], ..Halo2FogLevel::default() }
    }

    /// `scenario_fog_compute_planar` (M `0x582AC0`): only the gather's
    /// immersed result (designator, no plane) takes eye density 1; an eye
    /// below a valid plane takes clamp01(depth / opaque depth), and the sky
    /// fog takes the planar color by that density (`+268 > 0`). At density 1
    /// the fog is an atmospheric layer (mode 4).
    #[test]
    fn an_eye_just_below_the_plane_takes_its_depth() {
        let level = planar_level(false);
        let at = |z: f32| RealPoint3d { x: 0.0, y: 0.0, z };
        let down = [0.0, 0.0, -1.0];
        // 0.18 below the plane: density 0.01, not 1.
        let below = level.render_fog(0, Some(0), at(-2.18), down);
        assert!(!below.planar.immersed && below.planar.submerged);
        assert!((below.planar.eye_density - 0.01).abs() < 1e-4, "{:?}", below.planar);
        assert!((below.planar.eye_distance + 0.18).abs() < 1e-4);
        assert!((below.sky_fog_alpha - 0.01).abs() < 1e-4, "{}", below.sky_fog_alpha);
        // 18 below: opaque.
        let deep = level.render_fog(0, Some(0), at(-20.0), down);
        assert_eq!((deep.mode, deep.sky_fog_alpha), (FogMode::PlanarAsAtmospheric, 1.0));
        // Above: no density, no sky fog.
        let above = level.render_fog(0, Some(0), at(1.0), down);
        assert!(!above.planar.submerged);
        assert_eq!((above.planar.eye_density, above.sky_fog_alpha), (0.0, 0.0));
        // Control: designator-immersed (no plane) is density 1 at −max depth.
        let immersed = level.render_fog(0, Some(1), at(10.0), down);
        assert!(immersed.planar.immersed);
        assert_eq!((immersed.mode, immersed.planar.eye_distance, immersed.sky_fog_alpha), (FogMode::PlanarAsAtmospheric, -18.0, 1.0));
    }

    /// 0x66BF90: the planar fog's values go to the layer without density, the
    /// atmospheric one first, else to the one that starts behind it.
    #[test]
    fn a_deep_eye_folds_the_planar_fog_into_a_layer() {
        let planar = PlanarView {
            color: [0.1, 0.2, 0.3],
            max_density: 1.0,
            max_distance: 8.0,
            min_distance: 0.5,
            eye_density: 1.0,
            ..PlanarView::default()
        };
        let layer = |max_density, start| FogLayer { max_density, start, ..FogLayer::default() };
        let mode = |atmospheric, secondary, planar: PlanarView| Halo2RenderFog { atmospheric, secondary, planar, ..Halo2RenderFog::default() }.planar_mode();
        assert_eq!(mode(layer(0.0, 0.0), layer(0.0, 0.0), planar.clone()), FogMode::PlanarAsAtmospheric);
        assert_eq!(mode(layer(0.5, 0.0), layer(0.0, 0.0), planar.clone()), FogMode::PlanarAsSecondary);
        assert_eq!(mode(layer(0.5, 9.0), layer(0.5, 0.0), planar.clone()), FogMode::PlanarAsAtmospheric);
        assert_eq!(mode(layer(0.5, 0.0), layer(0.5, 9.0), planar.clone()), FogMode::PlanarAsSecondary);
        assert_eq!(mode(layer(0.5, 0.0), layer(0.5, 0.0), planar.clone()), FogMode::Planar);
        assert_eq!(mode(layer(0.0, 0.0), layer(0.0, 0.0), PlanarView { eye_density: 0.9, ..planar.clone() }), FogMode::Planar);
        let mut folded = planar;
        assert_eq!(folded.fold(), FogLayer { color: [0.1, 0.2, 0.3], max_density: 1.0, start: 0.5, opaque: 8.0 });
        assert_eq!((folded.max_density, folded.eye_density, folded.atmospheric_planar_blend), (0.0, 0.0, 1.0));
    }

    /// 0x66E6C0 and 0xA9C350: above a fog that renders only submerged
    /// geometry the full-screen pass brings the atmosphere, and the sky fog
    /// has no pass of its own.
    #[test]
    fn a_planar_fog_of_submerged_geometry_draws_apart() {
        let mut level = planar_level(false);
        level.palette = vec![FogPaletteEntry { atmospheric: FogLayer { max_density: 0.5, opaque: 20.0, ..FogLayer::default() }, ..FogPaletteEntry::default() }];
        level.bsps[0].clusters[0].atmospheric_fog = 0;
        let view = |level: &Halo2FogLevel, z: f32| level.render_fog(0, Some(0), RealPoint3d { x: 0.0, y: 0.0, z }, [1.0, 0.0, 0.0]);
        let whole = view(&level, 0.0);
        assert_eq!((whole.mode, whole.planar_separate, whole.screen_fog()), (FogMode::Planar, false, false));
        level.planar_palette[0].as_mut().expect("the fog").render_only_submerged_geometry = true;
        let apart = view(&level, 0.0);
        assert_eq!((apart.mode, apart.planar_separate, apart.screen_fog()), (FogMode::Planar, true, true));
        assert!(!view(&level, -3.0).planar_separate, "below the plane");
    }

    /// 0x668650: the end of the tag's pair counts, the start is an eighth of
    /// it; without a pair the planar fog keeps its place far above the plane.
    #[test]
    fn the_atmospheric_fog_takes_over_from_an_eighth_of_the_depth() {
        let mut level = planar_level(false);
        level.palette = vec![FogPaletteEntry { atmospheric: FogLayer { max_density: 0.5, ..FogLayer::default() }, ..FogPaletteEntry::default() }];
        level.bsps[0].clusters[0].atmospheric_fog = 0;
        // The plane is at -2.
        let view = |level: &Halo2FogLevel, above: f32| level.render_fog(0, Some(0), RealPoint3d { x: 0.0, y: 0.0, z: above - 2.0 }, [1.0, 0.0, 0.0]).planar;
        assert_eq!(view(&level, 60.0).atmospheric_planar_blend, 0.0);
        level.planar_palette[0].as_mut().expect("the fog").atmospheric_planar_depth = (10.0, 50.0);
        assert_eq!(view(&level, 6.0).atmospheric_depth, (6.25, 50.0));
        assert_eq!(view(&level, 6.0).atmospheric_planar_blend, 0.0);
        assert!((view(&level, 28.125).atmospheric_planar_blend - 0.5).abs() < 1e-4);
    }

    /// 0x66E300: opaque fog is behind the frame only where no sky is drawn.
    #[test]
    fn a_drawn_sky_leaves_the_clear_color_alone() {
        let mut b = bsp_two_clusters(4.0);
        let fog = FogPaletteEntry { atmospheric: FogLayer { color: [1.0, 0.5, 0.0], max_density: 1.0, start: 0.0, opaque: 20.0 }, ..FogPaletteEntry::default() };
        for cluster in &mut b.clusters {
            cluster.visible_sky = 0;
        }
        let sky = Halo2Sky { render_model: Some(TagReference::default()), ..Halo2Sky::default() };
        let level = Halo2FogLevel { palette: vec![fog], skies: vec![Some(sky)], bsps: vec![b], ..Halo2FogLevel::default() };
        let view = level.render_fog(0, Some(0), RealPoint3d::default(), [1.0, 0.0, 0.0]);
        assert!(view.draw_sky);
        assert_eq!((view.clear_color, view.view_max_distance), ([0.0; 3], None));
    }

    /// `do not render unless submerged` still reads the gather's test:
    /// below the plane the fog is there, above it is not.
    #[test]
    fn unless_submerged_follows_the_plane() {
        let level = planar_level(true);
        let at = |z: f32| RealPoint3d { x: 0.0, y: 0.0, z };
        assert!(level.render_fog(0, Some(0), at(-2.5), [1.0, 0.0, 0.0]).planar.tag.is_some());
        assert!(level.render_fog(0, Some(0), at(-1.5), [1.0, 0.0, 0.0]).planar.tag.is_none());
    }

    #[test]
    fn bloom_and_gamma_defaults() {
        assert_eq!(bloom_parameters(&BloomOverride::default()), (0.9, 0.375));
        let o = BloomOverride { amount: 0.5, threshold: 0.5, brightness: 1.0, gamma_power: 0.05 };
        let (t, b) = bloom_parameters(&o);
        assert!((t - 0.7).abs() < 1e-6 && (b - 0.6875).abs() < 1e-6);
        // lerp(1, 0.05, 0.5) = 0.525.
        assert!((gamma(&o, RENDER_GAMMA_AT_RESET) - 0.525).abs() < 1e-6);
        assert_eq!(gamma(&BloomOverride { amount: 1.0, gamma_power: 0.05, ..o }, RENDER_GAMMA_AT_RESET), 1.0);
    }

    /// The lerp starts from the global's gamma (`0xA92720`), not from 1: a
    /// script's 3 with no override stays 3, and halfway to 2 is 2.5 (the
    /// control: from the reset value, 1.5).
    #[test]
    fn the_gamma_lerp_starts_from_the_globals_gamma() {
        assert_eq!(RENDER_GAMMA_AT_RESET, 1.0);
        assert_eq!(gamma(&BloomOverride::default(), 3.0), 3.0);
        let o = BloomOverride { amount: 0.5, gamma_power: 2.0, ..BloomOverride::default() };
        assert_eq!(gamma(&o, 3.0), 2.5);
        assert_eq!(gamma(&o, RENDER_GAMMA_AT_RESET), 1.5);
        assert_eq!(gamma(&BloomOverride::default(), 0.05), 1.0, "under 0.1 after the lerp");
    }

    /// A cluster is in a planar fog when its designator names that fog,
    /// directly or through a fog plane; the split puts a cluster outside
    /// the fog, eye above, under implementation 1, and inside under 0 (the
    /// control: with the eye below, both are 0).
    #[test]
    fn planar_fog_follows_the_section_flags() {
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: "fog\\deep".into() };
        let cluster = |designator: i8| ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: -1, planar_fog_designator: designator, visible_fog_plane: -1 };
        let mut level = Halo2FogLevel {
            planar_palette: vec![
                Some(PlanarFog { tag, ..PlanarFog::default() }),
                None,
                Some(PlanarFog { tag: TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: "FOG/DEEP".into() }, ..PlanarFog::default() }),
            ],
            bsps: vec![Halo2FogBsp {
                index: 0,
                clusters: (0..66).map(|index| cluster(match index {
                    0 => 0,
                    2 | 65 => 0x80u8 as i8,
                    64 => 1,
                    _ => -1,
                })).collect(),
                fog_planes: vec![FogPlane { planar_fog: 0, plane: Default::default() }],
                ..Halo2FogBsp::default()
            }],
            ..Halo2FogLevel::default()
        };
        level.planar_rows = planar_rows(&level.planar_palette);
        level.bsps[0].index_planar_clusters(&level.planar_rows);
        assert!(level.in_planar_fog(0, 0, 0));
        assert!(!level.in_planar_fog(0, 1, 0));
        assert!(level.in_planar_fog(0, 2, 0), "through fog plane 0");
        assert!(level.in_planar_fog(0, 2, 2), "the other row names the same fog tag");
        assert!(!level.in_planar_fog(0, 0, 1));
        assert!(level.in_planar_fog(0, 64, 1));
        assert!(level.in_planar_fog(0, 65, 0));
        assert!(!level.in_planar_fog(0, 64, 0));
        assert!(!level.in_planar_fog(1, 65, 0));
        assert!(!level.in_planar_fog(0, 128, 0));
        // The flags: outside and above → 1, inside → 0; eye below → 0 for
        // both (the control); separate mode → 2 inside, nothing outside.
        let plain = PlanarFlags { separate: false, above: true, extends: false };
        assert_eq!((plain.implementation(false), plain.implementation(true)), (Some(1), Some(0)));
        let below = PlanarFlags { above: false, ..plain };
        assert_eq!((below.implementation(false), below.implementation(true)), (Some(0), Some(0)));
        let extends = PlanarFlags { extends: true, ..plain };
        assert_eq!(extends.implementation(false), Some(0));
        let separate = PlanarFlags { separate: true, ..plain };
        assert_eq!((separate.implementation(false), separate.implementation(true)), (None, Some(2)));
    }

    /// Objects draw the planar fog layer as the structure does: an object
    /// listed in a cluster in the fog is inside (implementation 0 with the eye
    /// above), one listed only outside takes implementation 1, one listed in
    /// both is inside, and separate mode keeps only the inside one.
    #[test]
    fn objects_take_the_planar_fog_layer_by_their_clusters() {
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: "fog\\deep".into() };
        let cluster = |designator: i8| ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: -1, planar_fog_designator: designator, visible_fog_plane: -1 };
        let mut level = Halo2FogLevel {
            planar_palette: vec![Some(PlanarFog { tag, ..PlanarFog::default() })],
            bsps: vec![Halo2FogBsp { index: 0, clusters: vec![cluster(0), cluster(-1)], ..Halo2FogBsp::default() }],
            ..Halo2FogLevel::default()
        };
        level.planar_rows = planar_rows(&level.planar_palette);
        level.bsps[0].index_planar_clusters(&level.planar_rows);
        let structure = [(1, 0, 0), (2, 0, 1)];
        let objects = vec![(10, vec![(0, 0)]), (11, vec![(0, 1)]), (12, vec![(0, 1), (0, 0)])];
        let above = PlanarFlags { separate: false, above: true, extends: false };
        let split = planar_split_instances(&level, Some(0), above, &structure, &objects);
        assert_eq!(split, [vec![1, 10, 12], vec![2, 11], vec![]]);
        let separate = PlanarFlags { separate: true, ..above };
        assert_eq!(planar_split_instances(&level, Some(0), separate, &structure, &objects), [vec![], vec![], vec![1, 10, 12]]);
        // No planar fog tag: nothing is inside.
        assert_eq!(planar_split_instances(&level, None, above, &structure, &objects), [vec![], vec![1, 2, 10, 11, 12], vec![]]);
    }

    /// H2 Sapien 0x81D870: a cluster owns the sky the camera's cluster sees
    /// when that sky has a render model and the BSP's `sky owner cluster`
    /// element for it names the cluster. Sky 0 under `always draw sky` counts
    /// as seen.
    #[test]
    fn a_cluster_owns_the_sky_the_cameras_cluster_sees() {
        let model = TagReference { group: Some(u32::from_be_bytes(*b"mode")), path: "sky\\model".into() };
        let sky = |render_model: Option<TagReference>| Some(Halo2Sky { render_model, ..Halo2Sky::default() });
        let cluster = |visible_sky: i8| ClusterFog { sky: -1, visible_sky, atmospheric_fog: -1, planar_fog_designator: -1, visible_fog_plane: -1 };
        let mut level = Halo2FogLevel {
            skies: vec![sky(Some(model)), sky(None)],
            bsps: vec![Halo2FogBsp {
                index: 0,
                clusters: vec![cluster(0), cluster(-1), cluster(1)],
                sky_owner_clusters: vec![1, 2],
                ..Halo2FogBsp::default()
            }],
            ..Halo2FogLevel::default()
        };
        let at = |cluster: u16| ClusterReference { bsp: 0, cluster };
        assert!(level.owns_visible_sky(at(1), Some(at(0))), "cluster 1 owns sky 0, which cluster 0 sees");
        assert!(!level.owns_visible_sky(at(0), Some(at(0))), "cluster 0 owns no sky");
        assert!(!level.owns_visible_sky(at(1), None), "a camera outside every cluster");
        assert!(!level.owns_visible_sky(at(2), Some(at(2))), "sky 1 has no render model");
        assert!(!level.owns_visible_sky(at(1), Some(at(1))), "cluster 1 sees no sky");
        level.always_draw_sky = true;
        assert!(level.owns_visible_sky(at(1), Some(at(1))), "always draw sky: sky 0");
        level.bsps[0].sky_owner_clusters.clear();
        assert!(!level.owns_visible_sky(at(1), Some(at(0))), "a BSP without owners");
    }

    /// H2 Sapien 0x81DA20 with 0x81A350: a matrix of an object at `+100` is moved
    /// by the origin less that, then scaled, turned about up and put at the
    /// camera times the sky's movement scale. The first eye that sees the sky
    /// says where that is, and one outside the map sees none.
    #[test]
    fn what_stands_with_the_sky_is_carried_by_its_place() {
        let sky = Halo2Sky { render_model_scale: 50.0, movement_scale: -0.5, global_sky_rotation: std::f32::consts::FRAC_PI_2, ..Halo2Sky::default() };
        let level = Halo2FogLevel::owning(sky);
        let at = |cluster: u16| ClusterReference { bsp: 0, cluster };
        let skies = OwnedSkies::seen_by(&level, [([9.0; 3], None), ([9.0; 3], Some(at(1))), ([10.0, 20.0, 30.0], Some(at(0))), ([0.0; 3], Some(at(0)))]);
        assert!(skies.place(at(0)).is_none());
        let place = skies.place(at(1)).expect("cluster 1 owns the sky").carrying([100.0, 0.0, -7.0]);
        // One east of the object's own position, a quarter turn to the north.
        let frame = place.frame(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 101.0, 0.0, -7.0]);
        let expected = [0.0, 50.0, 0.0, -50.0, 0.0, 0.0, 0.0, 0.0, 50.0, -5.0, 40.0, -15.0];
        assert!(frame.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-2), "{frame:?}");
        assert_eq!(OwnedSkies::seen_by(&level, [([0.0; 3], None)]), OwnedSkies::default());
    }
}
