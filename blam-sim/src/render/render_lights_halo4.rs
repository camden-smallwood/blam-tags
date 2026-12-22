//! A Halo 4 shadowed spot's shadow camera and the lookup its pixel stage
//! makes (Ares `render/render_lights`; Halo 4 `MidnightLightParfait::
//! RenderSpotlight` M `0x1408DEFC0`, `sub_1408E0490`, `RenderSSLightInternal`
//! M `0x1408DE5C0`), from Baboon's next/games/halo4/light_shadows (the engine
//! half; the generate pass, the Poisson constants and the layer are
//! blam-render's `render::render_lights_halo4::shadows`); and where the
//! level looks for a lighting info's light ([`dynamic_light_search`]).

use blam_tags::math::real_math::Plane;
use blam_tags::math::real_math::{BoundingSphere, cross, dot, plus};
use crate::objects::light_locations::{LightSearch, light_find_valid_point};
use crate::objects::object_lights_halo4::cone_sphere;
use crate::render::render_view::{DepthConvention, Mat4, View};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4LightType};
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::math::real_math::unit_above;

/// The light's reach (the render geometry's +124): the attenuation end of an
/// artistic light, else `ComputePhysicalRadius`'s `√(max |c| / π)`.
pub fn light_reach(light: &Halo4DynamicLight) -> f32 {
    if light.definition.artistic {
        light.definition.attenuation_end
    } else {
        let brightest = light.colour.iter().fold(0.0f32, |most, c| most.max(c.abs()));
        (brightest / std::f32::consts::PI).sqrt()
    }
}

/// Where the level looks for a lighting info's light, `locate` giving the
/// cluster that holds a point: from the first point inside the world within
/// a unit along its forward, its target (Sapien `0x1412FAD80`, `0x1412FB0C0`).
/// Its bounds are its reach, or a spot's outer cone of that length
/// (`0x1412FC250`). It has no owner, and no tag to look on with.
pub fn dynamic_light_search(light: &Halo4DynamicLight, locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>) -> LightSearch {
    let marched = light_find_valid_point(locate, light.position, plus(light.position, light.forward));
    let reach = light_reach(light);
    let bounds = match light.light_type {
        Halo4LightType::Spot => cone_sphere(light.position, light.forward, light.definition.outer_cone.to_radians(), reach),
        _ => BoundingSphere { center: light.position, radius: reach },
    };
    LightSearch { point: marched.map_or(light.position, |(point, _)| point), bounds, falls_back: true, owner: None, end: None }
}

/// One shadowed light's camera (module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4ShadowFrame {
    pub eye: [f32; 3],
    /// The view's `X`, `Y`, `Z` axes, world space.
    pub axes: [[f32; 3]; 3],
    pub near: f32,
    pub far: f32,
    /// Row vectors, D3D: `clip = [x y z 1] · m`, `m[row][column]`.
    pub projection: [[f32; 4]; 4],
    pub resolution: u32,
}

impl H4ShadowFrame {
    /// `light`'s shadow camera (`sub_1408E0490` M, the spot branch);
    /// `gobo_aspect` the render geometry's +108 ([`gobo_aspect`]). `None`
    /// for a degenerate frame (no forward, up along it, no reach).
    pub fn of(light: &Halo4DynamicLight, gobo_aspect: f32, resolution: u32) -> Option<Self> {
        let forward = unit_above(light.forward, 1e-6)?;
        let x = unit_above(cross(forward, light.up), 1e-6)?;
        let y = unit_above(cross(x, forward), 1e-6)?;
        let z = forward.map(|c| -c);
        // The geometry's direction (+84, the forward) in view space.
        let (dx, dy, dz) = (dot(x, forward), dot(y, forward), dot(z, forward));
        let (shift_x, shift_y) = (-dx / dz, -dy / dz);
        let definition = &light.definition;
        let cot = 1.0 / (definition.outer_cone.to_radians() * 0.5).tan();
        let k = if definition.frustum_projection { std::f32::consts::SQRT_2 } else { 1.0 };
        let reach = light_reach(light);
        // A shadowed light's near: its reach / 100, in place of 1e-4.
        let mut near = reach / 100.0;
        let mut far = reach;
        if definition.shadow_near != 0.0 {
            near = definition.shadow_near;
        }
        if definition.shadow_far != 0.0 {
            far = definition.shadow_far;
        }
        if !(cot.is_finite() && near > 0.0 && far > near && gobo_aspect > 0.0) {
            return None;
        }
        let texel = 1.0 / resolution.max(1) as f32;
        let m00 = k * cot;
        let m11 = k * cot / gobo_aspect;
        let mut projection = [[0.0f32; 4]; 4];
        projection[0][0] = m00;
        projection[1][1] = m11;
        projection[2][0] = texel + m00 * shift_x;
        projection[2][1] = m11 * shift_y - texel;
        projection[2][2] = -far / (far - near);
        projection[2][3] = -1.0;
        projection[3][2] = -near * far / (far - near);
        Some(Self { eye: light.position, axes: [x, y, z], near, far, projection, resolution })
    }

    /// `p` in the view's space.
    #[cfg(test)]
    pub fn to_view(self, p: [f32; 3]) -> [f32; 3] {
        let d = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        self.axes.map(|axis| dot(axis, d))
    }

    /// `p`'s place in the map as the generate pass writes it: `(u, v,
    /// depth)`, `u` right, `v` down (D3D's and wgpu's texture rows), depth 0
    /// at the near plane; `None` behind the light.
    #[cfg(test)]
    pub fn map_point(&self, p: [f32; 3]) -> Option<[f32; 3]> {
        let v = self.to_view(p);
        let m = &self.projection;
        let clip: [f32; 4] = std::array::from_fn(|c| v[0] * m[0][c] + v[1] * m[1][c] + v[2] * m[2][c] + m[3][c]);
        (clip[3] > 0.0).then(|| [0.5 + 0.5 * clip[0] / clip[3], 0.5 - 0.5 * clip[1] / clip[3], clip[2] / clip[3]])
    }

    /// `ps_screen_space_light_constants[13].xy`: `(m22, m32)`.
    pub fn light_projection(&self) -> [f32; 2] {
        [self.projection[2][2], self.projection[3][2]]
    }

    /// The generate pass's view: world to the light's space, the projection
    /// (columns) with `bias` added to the depth (`z + bias·w`).
    pub fn generate_view(&self, bias: f32) -> View {
        let [x, y, z] = self.axes;
        let e = self.eye;
        let view: Mat4 = [[x[0], y[0], z[0], 0.0], [x[1], y[1], z[1], 0.0], [x[2], y[2], z[2], 0.0], [-dot(x, e), -dot(y, e), -dot(z, e), 1.0]];
        // Column-vector P = Mᵀ: column c of P is row c of M.
        let mut projection: Mat4 = self.projection;
        for column in &mut projection {
            column[2] += bias * column[3];
        }
        View { position: e, view, projection, size: [self.resolution; 2], forward: z.map(|c| -c), depth: DepthConvention::Direct }
    }

    /// The light's frustum (the unbiased view's planes, far included).
    pub fn frustum(&self) -> Vec<Plane> {
        self.generate_view(0.0).frustum()
    }
}

/// `ps_screen_space_light_constants[10..13]` (`RenderSSLightInternal` M
/// `0x1408DE5C0`): the datum's forward and up, `L = U × F`, `cot` of the
/// whole outer cone.
pub fn lookup_rows(light: &Halo4DynamicLight) -> [[f32; 4]; 3] {
    let f = light.forward;
    let u = light.up;
    let l = cross(u, f);
    let cot = 1.0 / (light.definition.outer_cone.to_radians() * 0.5).tan();
    let row = |side: [f32; 3]| [0.5 * (f[0] - cot * side[0]), 0.5 * (f[1] - cot * side[1]), 0.5 * (f[2] - cot * side[2]), 0.0];
    [row(u), row(l), [f[0], f[1], f[2], 0.0]]
}

/// What `gobo_specular.fx`'s shadow branch computes from `light_to_fragment`:
/// the map coordinates `(r.y, r.x) / r.z` and the depth `−P.x + P.y / r.z`.
#[cfg(test)]
pub fn lookup_point(rows: &[[f32; 4]; 3], projection: [f32; 2], light_to_fragment: [f32; 3]) -> [f32; 3] {
    let r: [f32; 3] = std::array::from_fn(|k| dot([rows[k][0], rows[k][1], rows[k][2]], light_to_fragment));
    [r[1] / r[2], r[0] / r[2], (-r[2] * projection[0] + projection[1]) / r[2]]
}

/// The render geometry's +108 (`sub_140E5D580`): 1, or the gobo's image 0
/// height / width when the light names a gobo that loads.
pub fn gobo_aspect(reader: &TagLoader, light: &Halo4DynamicLight) -> f32 {
    let Some(gobo) = light.definition.gobo.as_ref() else { return 1.0 };
    let Ok(tag) = reader.load(gobo.path.as_str(), "bitmap", *b"bitm") else { return 1.0 };
    let first = crate::tag_files::tag_fields::elements(tag.root(), "bitmaps").into_iter().next();
    let size = first.map(|image| (image.read_int_any("width").unwrap_or(0), image.read_int_any("height").unwrap_or(0)));
    match size {
        Some((width, height)) if width > 0 && height > 0 => height as f32 / width as f32,
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::structure_lighting_info_halo4::Halo4LightDefinition;

    /// `get_resoultion_from_quality(2)` (M `0x140EB3390`), as the renderer's
    /// map takes it.
    const SHADOW_RESOLUTION: u32 = 512;

    fn spot(shadows: bool) -> Halo4DynamicLight {
        Halo4DynamicLight {
            bsp: 0,
            instance: 0,
            position: [10.0, 0.0, 5.0],
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            light_type: Halo4LightType::Spot,
            definition: Halo4LightDefinition { artistic: true, attenuation_start: 1.0, attenuation_end: 20.0, outer_cone: 70.0, inner_cone: 40.0, shadows, screenspace: true, ..Default::default() },
            colour: [1.0, 1.0, 1.0],
            screen_space: true,
        }
    }

    /// A spot set into a ceiling is looked for from the first point below it
    /// on its way out, and its bounds are its cone's; one buried deeper than
    /// its target from where it stands. Controls: a point's bounds are its
    /// reach, and a physically correct light's reach comes from its colour.
    #[test]
    fn a_lighting_infos_light_is_looked_for_along_its_forward() {
        let below = |ceiling: f32| move |p: [f32; 3]| (p[2] < ceiling).then_some(ClusterReference { bsp: 0, cluster: 0 });
        let light = spot(false);
        let search = dynamic_light_search(&light, &below(4.9));
        assert!(search.point[2] < 4.9 && search.point[2] > 4.75, "{search:?}");
        let rim = 10.0 / 35f32.to_radians().cos();
        assert!((search.bounds.radius - rim).abs() < 1e-4, "{search:?}");
        assert!((search.bounds.center[2] - (5.0 - rim)).abs() < 1e-4, "about the light itself, not the point it is looked for at: {search:?}");
        assert!(search.falls_back && search.owner.is_none() && search.end.is_none());
        assert_eq!(dynamic_light_search(&light, &below(3.5)).point, light.position, "its target is buried too");
        let mut point = light;
        point.light_type = Halo4LightType::Point;
        assert_eq!(dynamic_light_search(&point, &below(9.0)).bounds, BoundingSphere { center: point.position, radius: 20.0 });
        point.definition.artistic = false;
        assert!((dynamic_light_search(&point, &below(9.0)).bounds.radius - (1.0 / std::f32::consts::PI).sqrt()).abs() < 1e-6);
    }

    /// The map the generate pass writes and the place the pixel stage reads
    /// agree within half a texel (`sub_1408E0490`'s offset) at every point in
    /// the cone, in depth too. The control: a `Cone Projection Shape` other
    /// than `Cone` widens the map by √2 and not the lookup (the game's own
    /// mismatch), and the points off the axis no longer agree.
    #[test]
    fn the_map_and_the_lookup_agree() {
        let light = spot(true);
        let frame = H4ShadowFrame::of(&light, 1.0, SHADOW_RESOLUTION).unwrap();
        assert!((frame.near - 0.2).abs() < 1e-6 && (frame.far - 20.0).abs() < 1e-6, "near is the reach / 100: {frame:?}");
        let rows = lookup_rows(&light);
        let half = 0.5 / SHADOW_RESOLUTION as f32 + 1e-5;
        let mut worst = 0.0f32;
        for (dx, dy, down) in [(0.0, 0.0, 3.0), (2.0, 1.0, 8.0), (-3.0, 4.0, 12.0), (5.0, -6.0, 15.0)] {
            let p = [light.position[0] + dx, light.position[1] + dy, light.position[2] - down];
            let map = frame.map_point(p).unwrap();
            let rel = [p[0] - light.position[0], p[1] - light.position[1], p[2] - light.position[2]];
            let look = lookup_point(&rows, frame.light_projection(), rel);
            worst = worst.max((map[0] - look[0]).abs().max((map[1] - look[1]).abs()));
            assert!((map[2] - look[2]).abs() < 1e-5, "depth {map:?} vs {look:?}");
            assert!((0.0..=1.0).contains(&map[2]), "inside near..far: {map:?}");
        }
        assert!(worst <= half, "the map and the lookup disagree by {worst}");
        let mut square = light.clone();
        square.definition.frustum_projection = true;
        let wide = H4ShadowFrame::of(&square, 1.0, SHADOW_RESOLUTION).unwrap();
        let p = [light.position[0] + 5.0, light.position[1] - 6.0, light.position[2] - 15.0];
        let map = wide.map_point(p).unwrap();
        let look = lookup_point(&rows, wide.light_projection(), [5.0, -6.0, -15.0]);
        assert!((map[0] - look[0]).abs() > 0.01 || (map[1] - look[1]).abs() > 0.01, "√2 moved nothing: {map:?} {look:?}");
    }

    /// The map's rows run as the lookup's: a point toward the light's up
    /// lands at a smaller `v` (higher in the map), one toward its left at a
    /// smaller `u`; the near and far planes map to depth 0 and 1. The
    /// definition's near and far replace the light's.
    #[test]
    fn the_frame_follows_the_light() {
        let light = spot(true);
        let frame = H4ShadowFrame::of(&light, 1.0, SHADOW_RESOLUTION).unwrap();
        let centre = frame.map_point([10.0, 0.0, 0.0]).unwrap();
        let toward_up = frame.map_point([11.0, 0.0, 0.0]).unwrap();
        assert!(toward_up[1] < centre[1], "up is up in the map: {centre:?} {toward_up:?}");
        let left = cross(light.up, light.forward);
        let toward_left = frame.map_point([10.0 + left[0], left[1], left[2]]).unwrap();
        assert!(toward_left[0] < centre[0], "left is left: {centre:?} {toward_left:?}");
        let near = frame.map_point([10.0, 0.0, 5.0 - frame.near]).unwrap();
        let far = frame.map_point([10.0, 0.0, 5.0 - frame.far]).unwrap();
        assert!(near[2].abs() < 1e-4 && (far[2] - 1.0).abs() < 1e-4, "{near:?} {far:?}");
        assert!(frame.map_point([10.0, 0.0, 6.0]).is_none(), "behind the light");
        let mut clipped = light;
        (clipped.definition.shadow_near, clipped.definition.shadow_far) = (0.5, 8.0);
        let clipped = H4ShadowFrame::of(&clipped, 1.0, SHADOW_RESOLUTION).unwrap();
        assert_eq!((clipped.near, clipped.far), (0.5, 8.0));
        // The generate view puts the same point in the same place (wgpu's
        // clip space is D3D's), the bias pushing it away.
        let view = frame.generate_view(0.0);
        let clip = view.clip([12.0, 1.0, -3.0]);
        let map = frame.map_point([12.0, 1.0, -3.0]).unwrap();
        assert!((0.5 + 0.5 * clip[0] / clip[3] - map[0]).abs() < 1e-5 && (0.5 - 0.5 * clip[1] / clip[3] - map[1]).abs() < 1e-5 && (clip[2] / clip[3] - map[2]).abs() < 1e-5);
        let biased = frame.generate_view(0.01).clip([12.0, 1.0, -3.0]);
        assert!((biased[2] / biased[3] - map[2] - 0.01).abs() < 1e-5, "the bias is a depth offset");
    }
}
