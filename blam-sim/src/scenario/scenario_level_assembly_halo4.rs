//! Halo 4's own part of a [`LevelAssembly`](crate::scenario::scenario_level_assembly::LevelAssembly),
//! and Halo 2 Anniversary multiplayer's, whose level assembly is Halo 4's,
//! instruction for instruction: what the engine builds when it connects each
//! BSP (`structure_bsp_connect_to_scenario_resources_unlocked` M
//! `0x14015A540`), made again from the loose tags.
//!
//! - the authored light probes of the scenario's BSP entries;
//! - per active BSP: the vMF lightmap's bindings with the baked sun and each
//!   instance's entry, and the cluster cube map lists;
//! - the atmosphere: palette and dumplings over the scenario and its children,
//!   which every view blends for itself, and what the patchy fog, the volume
//!   fog and the light shafts take from it.
//!
//! A loose material can request the BSP cube through its bitmap flags even
//! when the shader's extern mode is zero. The renderer uses the instance's
//! stored image index or the cluster's first entry (H4 MCC `0x14088CAC0`,
//! `0x14088C6F0`), independently of the presence of scenario cubemap points.
//!
//! The last section is what a light cone of the structure metadata is drawn
//! with ([`cone_constants`]).

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::math::real_math::distance;
use blam_tags_definitions::runtime::TagReference;

use crate::cubemaps::cubemap::ClusterCubemaps;
use crate::cubemaps::cubemap_reach::ReachClusterCubemaps;
use crate::objects::object_lighting_flags::AuthoredProbe;
use crate::render::render_objects_static_lighting_halo4::halo4_authored_probe_read;
use crate::scenario::par_map::par_map;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_level_assembly::{AssemblyJob, LevelLightCone};
use crate::scenario::scenario_lightmap_halo4::{Halo4BspEntryLighting, Halo4BspLighting, halo4_bsp_lighting};
use crate::scenario::scenario_zone_state::{Level, LevelError, LoadedBsp};
use crate::scenario::structure_meta_halo4::light_cone_postprocess;
use crate::sky_atm::atmosphere_fog_halo4::{Halo4Atmosphere, halo4_atmosphere_load};
use crate::sky_atm::patchy_fog_halo4::{Halo4PatchyFogLevel, halo4_patchy_fog_load};
use crate::tag_files::Tags;

/// What drawing a Halo 4 level needs beyond the [`Level`] and the common
/// assembly.
#[derive(Debug, Clone, Default)]
pub struct Halo4LevelAssembly {
    /// By [`Level::bsps`].
    pub bsps: Vec<Halo4BspAssembly>,
    pub atmosphere: Arc<Halo4Atmosphere>,
    /// Its `globals` are `None` where the scenario's throttles turn patchy fog
    /// off.
    pub patchy: Halo4PatchyFogLevel,
    /// Per scenario BSP: the authored probe and the vehicle one.
    pub authored_probes: Vec<(Option<AuthoredProbe>, Option<AuthoredProbe>)>,
}

/// One active BSP's data.
#[derive(Debug, Clone, Default)]
pub struct Halo4BspAssembly {
    pub index: BspIndex,
    /// The active BSP's rebuilt cluster cubemap lists.
    pub cubemaps: Arc<ReachClusterCubemaps>,
    /// The vMF lightmap's bindings: constants, textures, sun, per-instance
    /// entries.
    pub lighting: Halo4BspLighting,
}

impl Halo4LevelAssembly {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo4BspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// The baked sun of a BSP (the way its light goes, intensity), for fog
    /// lights and light shafts.
    pub fn sun(&self, bsp: BspIndex) -> Option<([f32; 3], [f32; 3])> {
        self.bsp(bsp)?.lighting.sun
    }
}

/// The probes of each scenario BSP entry, each tag read once.
fn authored_probes(level: &Level, tags: &Tags) -> Vec<(Option<AuthoredProbe>, Option<AuthoredProbe>)> {
    let mut known: HashMap<String, Option<AuthoredProbe>> = HashMap::new();
    let mut probe = |r: Option<&TagReference>| {
        let r = r?;
        *known.entry(r.path.to_ascii_lowercase()).or_insert_with(|| tags.noted(tags.tag(r)).map(|tag| halo4_authored_probe_read(tag.root())))
    };
    let entries = level.scenario.bsps.iter();
    entries.map(|entry| (probe(entry.authored_light_probe.as_ref()), probe(entry.vehicle_authored_light_probe.as_ref()))).collect()
}

fn bsp_assembly(level: &Level, bsp: &LoadedBsp, probes: &[(Option<AuthoredProbe>, Option<AuthoredProbe>)], cubemaps: Arc<ReachClusterCubemaps>) -> Halo4BspAssembly {
    let at = usize::from(bsp.index);
    let entry = Halo4BspEntryLighting {
        authored_minimum_direct: probes.get(at).and_then(|(plain, _)| plain.as_ref()).map(|probe| probe.minimum_direct),
        static_shadow_sharpening: level.scenario.bsps.get(at).map_or(0.0, |entry| entry.floating_shadows.sharpening),
    };
    Halo4BspAssembly {
        index: bsp.index,
        cubemaps,
        lighting: halo4_bsp_lighting(bsp.index, &bsp.structure, bsp.lightmap.as_deref(), &entry),
    }
}

/// Halo 4's own part, and Halo 2 Anniversary's. `patchy`: the scenario's
/// throttles leave the patchy fog on.
pub(super) fn halo4_level_assembly(job: &mut AssemblyJob<'_>, cubemaps: &[Option<ClusterCubemaps>], patchy: bool) -> Result<Halo4LevelAssembly, LevelError> {
    let (level, tags) = (job.level, job.tags);
    let authored_probes = authored_probes(level, tags);
    if authored_probes.iter().any(|(plain, vehicle)| [plain, vehicle].into_iter().flatten().any(|probe| probe.camera_space)) {
        job.notes.push("authored light probe: `Is Camera-space` probes are blended unrotated".to_owned());
    }
    job.done("authored probes")?;

    let inputs: Vec<_> = level.bsps.iter().enumerate().collect();
    let bsps = par_map(&inputs, job.threads, |&(index, bsp)| {
        let lists = cubemaps.get(index).and_then(Option::as_ref).and_then(|cubemaps| cubemaps.reach.clone())
            .unwrap_or_else(|| Arc::new(ReachClusterCubemaps::build(level, bsp, tags)));
        bsp_assembly(level, bsp, &authored_probes, lists)
    });
    job.done("cubemaps and lightmap bindings")?;

    let atmosphere = Arc::new(halo4_atmosphere_load(tags, level));
    let mut fog = halo4_patchy_fog_load(tags, &atmosphere);
    if !patchy {
        fog.globals = None;
    }
    job.done("atmosphere")?;
    Ok(Halo4LevelAssembly { bsps, atmosphere, patchy: fog, authored_probes })
}

// ---------------------------------------------------------------------------
// A light cone's draw values (`LightConeInstance::RenderCallback`, M
// `0x1403AE0F0`)

/// What a cone's `licn` gives its draw (`light_cone_struct_definition`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightConeFades {
    /// `angle fade range`, `angle fade cutoff`, degrees.
    pub angle_range: f32,
    pub angle_cutoff: f32,
    /// `far fade range`, `far fade cutoff`, world units, after the tag's load
    /// step ([`light_cone_postprocess`]).
    pub far_range: f32,
    pub far_cutoff: f32,
}

impl LightConeFades {
    /// A `licn`'s fades (`light_cone_struct_definition`).
    pub fn read(root: &TagStruct<'_>) -> Self {
        let (far_range, far_cutoff) = light_cone_postprocess(root.real("far fade range"), root.real("far fade cutoff"));
        Self { angle_range: root.real("angle fade range"), angle_cutoff: root.real("angle fade cutoff"), far_range, far_cutoff }
    }
}

/// The forward of a flag's facing (yaw, pitch, roll), as
/// `RenderCallback`'s call (M `0x1400A8660`) builds it.
pub fn cone_forward(facing: [f32; 3]) -> [f32; 3] {
    let [yaw, pitch, _] = facing;
    [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()]
}

/// `I` for a camera `distance` from the flag, `curve` the
/// intensity curve's value (1 without one); at or under 1e-4 the cone draws
/// nothing.
pub fn cone_intensity(intensity: f32, curve: f32, fades: &LightConeFades, distance: f32) -> f32 {
    let mut i = (if intensity <= 1e-4 { 1.0 } else { intensity }) * curve;
    if fades.far_cutoff > 1e-4 {
        i *= ((fades.far_cutoff - distance) / fades.far_range).clamp(0.0, 1.0);
    }
    i
}

/// The five vectors at id 0x790000 for `cone` seen from `eye`; `None` when
/// it draws nothing.
pub fn cone_constants(cone: &LevelLightCone, curve: f32, fades: &LightConeFades, eye: [f32; 3]) -> Option<[[f32; 4]; 5]> {
    // Forward, left, up, position.
    let [fx, fy, fz, .., x, y, z] = cone.transform;
    let i = cone_intensity(cone.intensity, curve, fades, distance(eye, [x, y, z]));
    if i <= 1e-4 {
        return None;
    }
    let [r, g, b] = cone.color;
    Some([
        [x, y, z, 0.0],
        [fx, fy, fz, 0.0],
        [i * r, i * g, i * b, cone.alpha],
        [cone.width, cone.length, 0.0, 0.0],
        [fades.angle_range.to_radians(), fades.angle_cutoff.to_radians(), 0.0, 0.0],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::structure_meta_halo4::flag_transform;

    fn cone(intensity: f32) -> LevelLightCone {
        LevelLightCone {
            tag: None,
            transform: flag_transform([10.0, 0.0, 0.0], [0.0; 3]),
            color: [1.0, 0.5, 0.25],
            alpha: 0.5,
            length: 4.0,
            width: 2.0,
            intensity,
            curve: None,
            bsp: 0,
        }
    }

    /// The constants as `RenderCallback` lays them: position, forward,
    /// color × I with alpha unscaled, (width, length), the angles in
    /// radians; a zero intensity reads as 1 (the control: 0.5 halves it).
    #[test]
    fn constants_follow_the_render_callback() {
        let fades = LightConeFades { angle_range: 90.0, angle_cutoff: 45.0, ..LightConeFades::default() };
        let c = cone_constants(&cone(0.0), 1.0, &fades, [0.0; 3]).unwrap();
        assert_eq!(c[0], [10.0, 0.0, 0.0, 0.0]);
        assert_eq!(c[1], [1.0, 0.0, 0.0, 0.0], "yaw 0, pitch 0 looks down x");
        assert_eq!(c[2], [1.0, 0.5, 0.25, 0.5], "a ≤ 1e-4 intensity is 1; alpha unscaled");
        assert_eq!(c[3], [2.0, 4.0, 0.0, 0.0], "size = (width, length)");
        assert!((c[4][0] - std::f32::consts::FRAC_PI_2).abs() < 1e-6 && (c[4][1] - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        let half = cone_constants(&cone(0.5), 1.0, &fades, [0.0; 3]).unwrap();
        assert_eq!(half[2][0], 0.5);
        let up = cone_forward([0.0, std::f32::consts::FRAC_PI_2, 0.0]);
        assert!(up[2] > 0.999, "pitch up looks up");
        let turned = cone_forward([std::f32::consts::FRAC_PI_2, 0.0, 0.0]);
        assert!(turned[0].abs() < 1e-6 && (turned[1] - 1.0).abs() < 1e-6, "yaw 90° faces +y: {turned:?}");
    }

    /// The far fade: whole inside `cutoff − range`, none past the cutoff
    /// (the cone draws nothing), off when the cutoff is 0 (the control).
    #[test]
    fn the_far_fade_cuts_distant_cones() {
        let fades = LightConeFades { far_range: 10.0, far_cutoff: 50.0, ..LightConeFades::default() };
        assert_eq!(cone_intensity(2.0, 1.0, &fades, 30.0), 2.0);
        assert_eq!(cone_intensity(2.0, 1.0, &fades, 45.0), 1.0);
        assert_eq!(cone_intensity(2.0, 0.25, &fades, 30.0), 0.5, "the curve scales it");
        assert_eq!(cone_intensity(0.0, 0.25, &fades, 30.0), 0.25, "a ≤ 1e-4 intensity is 1 before the curve");
        assert!(cone_constants(&cone(2.0), 0.0, &fades, [10.0, 0.0, 0.0]).is_none(), "a curve at 0 draws nothing");
        assert!(cone_constants(&cone(2.0), 1.0, &fades, [70.0, 0.0, 0.0]).is_none(), "60 wu away: past the cutoff");
        assert_eq!(cone_intensity(2.0, 1.0, &LightConeFades::default(), 1e6), 2.0);
    }
}
