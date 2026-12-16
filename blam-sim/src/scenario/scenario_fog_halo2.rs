//! Halo 2's per-view fog: the cluster queue, the atmospheric gather over
//! fog palette entries and skies, the planar fog of the camera's cluster, the
//! sky and clear colour, and the bloom override (MCC `halo2_tag_test.exe`,
//! `scenario\scenario_fog.cpp`, `structures\structures.cpp`). No Ares
//! counterpart. Package H2-E.
//!
//! [`Halo2FogLevel::render_fog`] is `scenario_fog_compute_render_fog`
//! (M `0x586F70`) for one camera:
//!
//! 1. the cluster queue (`scenario_fog_build_cluster_queue` M `0x5834F0`): a
//!    flood from the camera's cluster through `cluster portals`; a neighbour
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
//!    bloom) is accumulated (`scenario_fog_accumulate` M `0x581120`: colour,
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
//! 5. the sky (`structure_get_sky` M `0x529DB0`), the clear colour and the far
//!    clip (1-h2 §5.3), and the mode (`render_fog_choose_mode` M `0x584C00`).
//!
//! Not ported: palette `mixers` (they blend toward another entry by a
//! scenario interpolator, which only scripts drive), the patchy fog's
//! animation (3-h2 §2.5, a renderer's per-frame work), modes 4 and 5 (planar
//! fog folded into the atmospheric slots when it covers the eye), the
//! atmospheric–secondary blend (`render_fog` +284, its writer not read; 0).

// Colour channels are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::math::{RealPlane3d, RealPoint3d};

use crate::scenario::scenario_constants::BspIndex;
use crate::structures::structures::tag_ref_field;
use crate::structures::structures_halo2::portal_indices;
use blam_tags_definitions::runtime::TagReference;

// ---------------------------------------------------------------- tags

/// A fog layer: colour, maximum density, start and opaque distance.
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
    /// `sky fog[0]`: colour and density.
    pub sky_fog: Option<([f32; 3], f32)>,
    pub patchy: Option<PatchyFog>,
    pub bloom: BloomOverride,
    pub lights: Vec<SkyLightFog>,
    pub outdoor_ambient: [f32; 3],
    pub indoor_ambient: [f32; 3],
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

fn layer(s: &TagStruct<'_>, n: usize) -> FogLayer {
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

fn patchy(s: &TagStruct<'_>, color: &str, density: &str, distance: &str) -> PatchyFog {
    PatchyFog { color: rgb_of(s.read_rgb(color)), density: bounds(s, density), distance: bounds(s, distance), tag: tag_ref_field(s, "patchy fog") }
}

/// The `atmospheric fog palette` of a scenario or of its cluster data
/// resource.
pub fn read_fog_palette(root: &TagStruct<'_>) -> Vec<FogPaletteEntry> {
    let Some(b) = root.field("atmospheric fog palette").and_then(|f| f.as_block()) else { return Vec::new() };
    b.iter()
        .map(|e| FogPaletteEntry {
            name: e.read_string_id("name"),
            atmospheric: layer(&e, 0),
            secondary: layer(&e, 1),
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
        layer: layer(s, 0),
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
            render_model: tag_ref_field(root, "render model"),
            fixed_in_worldspace: fixed,
            fog_only_affects_containing_clusters: flag_set(root, "flags", "fog only affects containing clusters"),
            use_clear_color: flag_set(root, "flags", "use clear color"),
            clear_color: rgb_of(root.read_rgb("clear color")),
            render_model_scale: scale,
            movement_scale: movement,
            global_sky_rotation: root.read_real("global sky rotation").unwrap_or(0.0),
            fog_spread_distance: root.read_real("fog spread distance").unwrap_or(0.0),
            atmospheric: first(root, "atmospheric fog").map(|e| layer(&e, 0)),
            secondary: first(root, "secondary fog").map(|e| layer(&e, 0)),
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

/// One `cluster portals` element.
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
    /// Per cluster: the centre of its `bounds x/y/z` (sbsp cluster +96..+116),
    /// which [`Halo2FogBsp::apply_cluster_data`] matches to the scenario's
    /// stored cluster centroids.
    pub centres: Vec<[f32; 3]>,
}

fn char_of(s: &TagStruct<'_>, name: &str) -> i8 {
    s.read_int_any(name).map_or(-1, |v| v as i8)
}

impl Halo2FogBsp {
    /// The fog data of an sbsp, its portal planes from `planes` (the
    /// collision BSP's).
    pub fn read(index: BspIndex, root: &TagStruct<'_>, planes: &[RealPlane3d], default_sky: Option<u16>) -> Halo2FogBsp {
        let mut out = Halo2FogBsp { index, default_sky, ..Halo2FogBsp::default() };
        if let Some(b) = root.field("clusters").and_then(|f| f.as_block()) {
            for c in b.iter() {
                out.clusters.push(ClusterFog {
                    sky: char_of(&c, "scenario sky index"),
                    visible_sky: char_of(&c, "scenario visible sky index"),
                    atmospheric_fog: char_of(&c, "scenario atmospheric fog index"),
                    planar_fog_designator: char_of(&c, "planar fog designator"),
                    visible_fog_plane: char_of(&c, "visible fog plane index"),
                });
                out.cluster_portals.push(portal_indices(&c));
                let mid = |name: &str| {
                    let (lo, hi) = bounds(&c, name);
                    (lo + hi) * 0.5
                };
                out.centres.push([mid("bounds x"), mid("bounds y"), mid("bounds z")]);
            }
        }
        if let Some(b) = root.field("cluster portals").and_then(|f| f.as_block()) {
            for p in b.iter() {
                let plane = p.read_int_any("plane index").and_then(|i| usize::try_from(i).ok()).and_then(|i| planes.get(i).copied()).unwrap_or_default();
                let c = p.read_point3d("centroid");
                out.portals.push(FogPortal {
                    back: p.read_int_any("back cluster").unwrap_or(-1) as i16,
                    front: p.read_int_any("front cluster").unwrap_or(-1) as i16,
                    plane,
                    centroid: [c.x, c.y, c.z],
                    radius: p.read_real("bounding radius").unwrap_or(0.0),
                });
            }
        }
        if let Some(b) = root.field("fog planes").and_then(|f| f.as_block()) {
            for p in b.iter() {
                out.fog_planes.push(FogPlane { planar_fog: p.read_int_any("scenario planar fog index").unwrap_or(-1) as i16, plane: p.read_plane3d("plane") });
            }
        }
        out
    }

    /// Sapien's copy of the scenario's `cluster data` into the loaded BSP's
    /// clusters (`sub_5D2570`, the cluster loop after `invalid detail object
    /// data in structure %s`): the loose sbsp keeps `scenario atmospheric fog
    /// index` at −1 (every cluster of 03a's five BSPs), and the live value is
    /// the scenario's (or its cluster data resource's) `cluster data[bsp]/
    /// atmospheric fog properties[c]/type`, written as a byte into cluster
    /// +123 beside weather (+130) and the two sound indices (+126, +128).
    ///
    /// The source cluster: when the stored data still fits the BSP
    /// (`sub_5EB430` false: the stored `bsp checksum` and centroid count equal
    /// the BSP's) the cluster's own index; else the stored centroid nearest
    /// the cluster's bounds centre (squared distance, the first minimum).
    /// A cluster with no source (no centroids, index out of range) takes −1.
    /// `[inferred]`: the loose sbsp does not carry the runtime checksum (the
    /// pad after `import info`), so "still fits" is read as the centroid count
    /// equal and every centroid at its cluster's bounds centre (tool stores
    /// exactly that centre).
    pub fn apply_cluster_data(&mut self, data: &ClusterFogData) {
        let n = data.centroids.len().min(data.atmospheric_fog.len());
        let fits = data.centroids.len() == self.clusters.len()
            && self.centres.len() == self.clusters.len()
            && data.centroids.iter().zip(&self.centres).all(|(a, b)| (0..3).all(|k| (a[k] - b[k]).abs() <= 1e-3));
        for c in 0..self.clusters.len() {
            let source = if fits {
                Some(c)
            } else {
                let centre = self.centres.get(c).copied().unwrap_or_default();
                let mut best: Option<(usize, f32)> = None;
                for (i, p) in data.centroids.iter().enumerate() {
                    let d = (0..3).map(|k| (p[k] - centre[k]) * (p[k] - centre[k])).sum::<f32>();
                    if best.is_none_or(|(_, b)| b > d) {
                        best = Some((i, d));
                    }
                }
                best.map(|(i, _)| i)
            };
            // The stored short's low byte, as the game's byte copy takes it.
            self.clusters[c].atmospheric_fog = source.filter(|&i| i < n).map_or(-1, |i| data.atmospheric_fog[i] as i8);
        }
    }
}

/// One `cluster data` element as the fog reads it (a scenario's, or its
/// `scenario_cluster_data_resource`'s).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterFogData {
    /// The `bsp` it was built for.
    pub bsp: Option<TagReference>,
    /// `cluster centroids[]/centroid`.
    pub centroids: Vec<[f32; 3]>,
    /// `atmospheric fog properties[]/type` (−1 is NONE).
    pub atmospheric_fog: Vec<i16>,
}

/// The `cluster data` block of a scenario or its cluster data resource.
pub fn read_cluster_fog_data(root: &TagStruct<'_>) -> Vec<ClusterFogData> {
    let Some(b) = root.field("cluster data").and_then(|f| f.as_block()) else { return Vec::new() };
    fn rows<'a>(e: &TagStruct<'a>, block: &str) -> Vec<TagStruct<'a>> {
        e.field(block).and_then(|f| f.as_block()).map(|b| b.iter().collect()).unwrap_or_default()
    }
    b.iter()
        .map(|e| ClusterFogData {
            bsp: tag_ref_field(&e, "bsp"),
            centroids: rows(&e, "cluster centroids")
                .iter()
                .map(|c| {
                    let p = c.read_point3d("centroid");
                    [p.x, p.y, p.z]
                })
                .collect(),
            atmospheric_fog: rows(&e, "atmospheric fog properties").iter().map(|a| a.read_int_any("type").map_or(-1, |v| v as i16)).collect(),
        })
        .collect()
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
    /// Per `planar fog palette` entry.
    pub planar_palette: Vec<Option<PlanarFog>>,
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
}

/// The planar fog of a view.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanarView {
    pub tag: Option<TagReference>,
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
    /// `(lower, upper)` after the fix-up (`(1023, 1024)` when unset).
    pub atmospheric_depth: (f32, f32),
    pub atmospheric_planar_blend: f32,
}

/// `render_fog`: what one view's fog passes, sky and clear read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2RenderFog {
    pub mode: FogMode,
    pub clear_color: [f32; 3],
    /// The scenario sky index drawn, if any.
    pub sky: Option<u16>,
    pub draw_sky: bool,
    pub draw_sky_fog: bool,
    /// The far clip when opaque fog pulls it in.
    pub view_max_distance: Option<f32>,
    pub atmospheric: FogLayer,
    pub secondary: FogLayer,
    /// Premultiplied sky fog colour and its alpha.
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
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo2FogBsp> {
        self.bsps.iter().find(|b| b.index == index)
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
        // The sky fog colour, premultiplied (tail of M `0x582AC0`).
        let density = sky_fog.max_density.clamp(0.0, 1.0);
        let (mut color, mut alpha) = (sky_fog.color.map(|c| (c * density).clamp(0.0, 1.0)), density);
        // The game's test is the eye density (M `0x582AC0` tail: `+268 >
        // 0`), so the planar colour comes in by the eye's depth below the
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
            FogMode::Planar
        } else if any_atmospheric {
            FogMode::Atmospheric
        } else if out.sky_fog_alpha > 0.0 {
            FogMode::SkyFogOnly
        } else {
            FogMode::None
        };

        // Sky, clear colour, far clip (1-h2 §4.2, §5.3).
        out.sky = self.visible_sky(camera_cluster);
        let sky = out.sky.and_then(|s| self.skies.get(usize::from(s))).and_then(Option::as_ref);
        if sky.is_some() {
            if out.sky_fog_alpha >= 1.0 {
                out.clear_color = out.sky_fog_color;
                out.draw_sky = false;
            } else {
                out.draw_sky = true;
                out.draw_sky_fog = out.sky_fog_alpha > 0.0;
            }
        }
        // `render_player_window` (0x69EAD0) overwrites the clear colour with
        // the sky's own (`structure_get_sky` 0x529DB0, flags 0x20) after
        // `scenario_fog_compute_render_fog` (0x586F70) set it: the sky's wins.
        if let Some(s) = sky.filter(|s| s.use_clear_color) {
            out.clear_color = s.clear_color;
        } else if out.mode != FogMode::Planar {
            let (d1, d2) = (out.atmospheric.max_density, out.secondary.max_density);
            if d1 >= 1.0 && d2 >= 1.0 {
                let a = out.atmospheric_secondary_blend;
                let wa = (1.0 - (1.0 - a) * d2) * d1;
                let ws = (1.0 - a * d1) * d2;
                out.clear_color = [0, 1, 2].map(|k| (out.atmospheric.color[k] * wa + out.secondary.color[k] * ws).clamp(0.0, 1.0));
                out.view_max_distance = Some(out.atmospheric.opaque.max(out.secondary.opaque));
            } else if d1 >= 1.0 {
                out.clear_color = out.atmospheric.color;
                out.view_max_distance = Some(out.atmospheric.opaque);
            } else if d2 >= 1.0 {
                out.clear_color = out.secondary.color;
                out.view_max_distance = Some(out.secondary.opaque);
            }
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
        let in_fog = c.planar_fog_designator != -1
            && tag_index.is_some_and(|ti| {
                let named = if (c.planar_fog_designator as u8) & 0x80 == 0 {
                    Some((c.planar_fog_designator as u8 & 0x7F) as usize)
                } else {
                    b.fog_planes.get((c.planar_fog_designator as u8 & 0x7F) as usize).and_then(|p| usize::try_from(p.planar_fog).ok())
                };
                named == Some(ti)
            });
        if d < 0.0 && !in_fog && !v.immersed {
            v.eye_distance = 0.0;
            v.eye_density = 0.0;
            v.min_distance = 0.0;
        }
        let (mut lo, mut hi) = if v.atmospheric_depth.1 > v.atmospheric_depth.0 { v.atmospheric_depth } else { (1023.0, 1024.0) };
        lo = lo.max(0.0);
        hi = hi.max(lo + 1e-4);
        v.atmospheric_depth = (lo, hi);
        v.atmospheric_planar_blend = if fog.atmospheric.max_density <= 0.0 && fog.secondary.max_density <= 0.0 {
            0.0
        } else {
            snap(((v.eye_distance - lo) / (hi - lo)).clamp(0.0, 1.0))
        };
        v
    }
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

/// Gamma for a view (`rasterizer_gamma_brightness_pass` M `0x944AC0`): 1.0,
/// lerped toward the override's `gamma power` by its amount; below 0.1 → 1.0.
pub fn gamma(o: &BloomOverride) -> f32 {
    let mut g = 1.0f32;
    if o.amount > 0.0 {
        g += (o.gamma_power - g) * o.amount.clamp(0.0, 1.0);
    }
    if g < 0.1 { 1.0 } else { g }
}

// The planar fog layer's section flags (from Baboon's next/level/halo2_compose).

/// `objects` (instance, the clusters listing it) for the planar fog `tag`
/// (`None`: no cluster is in it). Objects take the structure's flags
/// (`visibility_collection_get_section_flags`, Sapien `0x673E70`, called
/// for objects by `0x6732C0`), their `0x400` set when any cluster listing
/// them is in this fog (the object walk `0x6746F0`, from `0x671700`, ORs
/// `0x400` per cluster by `structure_cluster_in_planar_fog`).
pub fn planar_split_instances(fog: &Halo2FogLevel, tag: Option<&str>, flags: PlanarFlags, structure: &[(u32, BspIndex, u16)], objects: &[(u32, Vec<(BspIndex, u16)>)]) -> [Vec<u32>; 3] {
    let in_fog = |bsp: BspIndex, cluster: u16| tag.is_some_and(|tag| cluster_in_planar_fog(fog, bsp, cluster, tag));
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

/// `rasterizer_fog_planar_separate_enabled` (`byte_EB9FFA`): 1 in the
/// image, a console global nothing else writes.
pub const RASTERIZER_FOG_PLANAR_SEPARATE_ENABLED: bool = true;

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

/// `structure_cluster_in_planar_fog` (M `0x4C30C0`, 3-h2-carryover §2.2):
/// the cluster's `planar fog designator` is set and names the fog `path`
/// (bit 7 clear: a planar fog palette index; set: `fog planes[designator &
/// 0x7F]`'s palette index).
pub fn cluster_in_planar_fog(fog: &Halo2FogLevel, bsp: BspIndex, cluster: u16, path: &str) -> bool {
    let Some(b) = fog.bsp(bsp) else { return false };
    let Some(c) = b.clusters.get(usize::from(cluster)) else { return false };
    let designator = c.planar_fog_designator as u8;
    if designator == 0xFF {
        return false;
    }
    let palette = if designator & 0x80 != 0 {
        match b.fog_planes.get(usize::from(designator & 0x7F)).map(|plane| plane.planar_fog) {
            Some(index) if index >= 0 => index as usize,
            _ => return false,
        }
    } else {
        usize::from(designator)
    };
    fog.planar_palette.get(palette).and_then(Option::as_ref).is_some_and(|p| p.tag.path.eq_ignore_ascii_case(path))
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
            centres: vec![[0.0; 3], [distance_portal_x * 2.0, 0.0, 0.0]],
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
        // clear colour and the far clip.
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
    /// fog takes the planar colour by that density (`+268 > 0`).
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
        assert_eq!((deep.planar.eye_density, deep.sky_fog_alpha), (1.0, 1.0));
        // Above: no density, no sky fog.
        let above = level.render_fog(0, Some(0), at(1.0), down);
        assert!(!above.planar.submerged);
        assert_eq!((above.planar.eye_density, above.sky_fog_alpha), (0.0, 0.0));
        // Control: designator-immersed (no plane) is density 1 at −max depth.
        let immersed = level.render_fog(0, Some(1), at(10.0), down);
        assert!(immersed.planar.immersed);
        assert_eq!((immersed.planar.eye_density, immersed.planar.eye_distance, immersed.sky_fog_alpha), (1.0, -18.0, 1.0));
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
        assert!((gamma(&o) - 0.525).abs() < 1e-6);
        assert_eq!(gamma(&BloomOverride { amount: 1.0, gamma_power: 0.05, ..o }), 1.0);
    }

    /// A cluster is in a planar fog when its designator names that fog,
    /// directly or through a fog plane; the split puts a cluster outside
    /// the fog, eye above, under implementation 1, and inside under 0 (the
    /// control: with the eye below, both are 0).
    #[test]
    fn planar_fog_follows_the_section_flags() {
        use crate::scenario::scenario_fog_halo2::{ClusterFog, FogPlane, Halo2FogBsp, PlanarFog};
        use blam_tags_definitions::runtime::TagReference;
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: "fog\\deep".into() };
        let cluster = |designator: i8| ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: -1, planar_fog_designator: designator, visible_fog_plane: -1 };
        let level = Halo2FogLevel {
            planar_palette: vec![Some(PlanarFog { tag, ..PlanarFog::default() })],
            bsps: vec![Halo2FogBsp {
                index: 0,
                clusters: vec![cluster(0), cluster(-1), cluster(0x80u8 as i8)],
                fog_planes: vec![FogPlane { planar_fog: 0, plane: Default::default() }],
                ..Halo2FogBsp::default()
            }],
            ..Halo2FogLevel::default()
        };
        assert!(cluster_in_planar_fog(&level, 0, 0, "FOG\\DEEP"));
        assert!(!cluster_in_planar_fog(&level, 0, 1, "fog\\deep"));
        assert!(cluster_in_planar_fog(&level, 0, 2, "fog\\deep"), "through fog plane 0");
        assert!(!cluster_in_planar_fog(&level, 0, 0, "fog\\other"));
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

    /// Objects draw the planar fog layer as the structure does (06b's crates
    /// stayed unfogged in planar fog mode): an object listed in a cluster in
    /// the fog is inside (implementation 0 with the eye above), one listed
    /// only outside takes implementation 1, one listed in both is inside, and
    /// separate mode keeps only the inside one. The control: with no object
    /// lists (the old split) no object instance is drawn by any
    /// implementation, while the structure's split is unchanged.
    #[test]
    fn objects_take_the_planar_fog_layer_by_their_clusters() {
        use crate::scenario::scenario_fog_halo2::{ClusterFog, Halo2FogBsp, PlanarFog};
        use blam_tags_definitions::runtime::TagReference;
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: "fog\\deep".into() };
        let cluster = |designator: i8| ClusterFog { sky: -1, visible_sky: -1, atmospheric_fog: -1, planar_fog_designator: designator, visible_fog_plane: -1 };
        let level = Halo2FogLevel {
            planar_palette: vec![Some(PlanarFog { tag, ..PlanarFog::default() })],
            bsps: vec![Halo2FogBsp { index: 0, clusters: vec![cluster(0), cluster(-1)], ..Halo2FogBsp::default() }],
            ..Halo2FogLevel::default()
        };
        let structure = [(1, 0, 0), (2, 0, 1)];
        let objects = vec![(10, vec![(0, 0)]), (11, vec![(0, 1)]), (12, vec![(0, 1), (0, 0)])];
        let above = PlanarFlags { separate: false, above: true, extends: false };
        let split = planar_split_instances(&level, Some("fog\\deep"), above, &structure, &objects);
        assert_eq!(split, [vec![1, 10, 12], vec![2, 11], vec![]]);
        let separate = PlanarFlags { separate: true, ..above };
        assert_eq!(planar_split_instances(&level, Some("fog\\deep"), separate, &structure, &objects), [vec![], vec![], vec![1, 10, 12]]);
        // No planar fog tag: nothing is inside.
        assert_eq!(planar_split_instances(&level, None, above, &structure, &objects), [vec![], vec![1, 2, 10, 11, 12], vec![]]);
        // The control: without the object lists only the structure splits.
        assert_eq!(planar_split_instances(&level, Some("fog\\deep"), above, &structure, &[]), [vec![1], vec![2], vec![]]);
    }
}
