//! Halo 4's and Halo 2 Anniversary's dynamic lights as a frame has them
//! (Ares `render/render_lights`): the lights of the level's lighting infos and
//! those that objects and effects run, in one form ([`Halo4DynamicLight`]);
//! what the screen passes read of one ([`screen_light`]); and a shadowed
//! spot's camera with the lookup its pixel stage makes
//! (`MidnightLightParfait::RenderSpotlight` M `0x1408DEFC0`, `sub_1408E0490`,
//! `RenderSSLightInternal` M `0x1408DE5C0`).
//!
//! Both kinds go through one list (Sapien `0x140C5C520`, `0x140C5BB20`,
//! `0x140C5E240`), so gobo, shadow and camera fade are the same for both.

use std::borrow::Cow;
use std::collections::BTreeMap;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::real_math::{Plane, cross, dot, unit_above};
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_lights_halo4::{H4LightDefinition, H4LightFunction, H4LitLight};
use crate::render::render_view::{Mat4, View};
use crate::scenario::scenario_level_assembly::{LevelLight, LevelLightDefinition};
use crate::scenario::scenario_zone_state::{BspLightingInfo, Level};
use crate::structures::structure_lighting_info_halo4::{
    Halo4DynamicLight, Halo4GoboPlacement, Halo4LightDefinition, Halo4LightType, draws_forward, halo4_dynamic_lights,
};
use crate::tag_files::Tags;

/// At or under this a light has no color, no reach or no cone, and is not
/// listed.
const SMALLEST: f32 = 1e-4;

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

/// A Dynamic light of a BSP's lighting info, on the level's clock.
#[derive(Debug, Clone)]
pub struct H4LevelLight {
    /// With its functions at game time 0.
    rest: Halo4DynamicLight,
    animates: bool,
    /// The instance's `fade out distance`: past it the light is off, without a
    /// fade (`0x1412FBEB0`, H2A `0x1412FAA30`). World units.
    pub cut: f32,
    pub fade_start: f32,
}

impl H4LevelLight {
    /// The Dynamic lights among the level's `lights`, each with its place
    /// there. Those only a cinematic uses are left out: none runs here
    /// (`0x140C5C520`).
    pub fn of_level(level: &Level, lights: &[LevelLight]) -> Vec<(u32, Self)> {
        let mut by_bsp = BTreeMap::new();
        let mut out = Vec::new();
        for (index, light) in lights.iter().enumerate() {
            let LevelLightDefinition::Halo4 { bsp, instance } = light.definition else { continue };
            if light.cinematic_only {
                continue;
            }
            let Some(BspLightingInfo::Halo4(info)) = level.bsp(bsp).map(|bsp| &bsp.lighting_info) else { continue };
            let made: &Vec<Halo4DynamicLight> = by_bsp.entry(bsp).or_insert_with(|| halo4_dynamic_lights(bsp, info));
            // By instance, ascending; an Analytic instance is not among them.
            let Ok(at) = made.binary_search_by_key(&instance, |light| light.instance) else { continue };
            let (Some(rest), Some(placed)) = (made.get(at), info.instances.get(instance as usize)) else { continue };
            out.push((index as u32, Self::new(rest.clone(), placed.fade)));
        }
        out
    }

    fn new(rest: Halo4DynamicLight, fade: (f32, f32)) -> Self {
        // Halo 4 `0x1406E0550`, Halo 2 Anniversary `0x1406DEC40`.
        let (cut, fade_start) = if fade == (0.0, 0.0) { (255.0, 200.0) } else { fade };
        let functions = &rest.definition.functions;
        let animates = [&functions.intensity, &functions.attenuation_end, &functions.outer_cone, &functions.rotation, &functions.offset_x, &functions.offset_y]
            .into_iter()
            .any(|function| function.as_ref().is_some_and(H4LightFunction::animates));
        Self { rest, animates, cut, fade_start }
    }

    /// The light at `game_seconds`: intensity, reach, cone and gobo follow
    /// their functions every frame (`0x14131F060`, `0x14131EEF0`). A level's
    /// lights are created at time 0.
    pub fn at(&self, game_seconds: f32) -> Cow<'_, Halo4DynamicLight> {
        if !self.animates {
            return Cow::Borrowed(&self.rest);
        }
        let Halo4DynamicLight { bsp, instance, position, forward, up, light_type, ref definition, colour: _, screen_space } = self.rest;
        let definition = definition.at(game_seconds, 0.0);
        let colour = definition.color.map(|c| c * definition.intensity);
        Cow::Owned(Halo4DynamicLight { bsp, instance, position, forward, up, light_type, definition, colour, screen_space })
    }
}

/// A light that an object or an effect runs, in the form of a level's.
/// `definition` is its `light` tag's; `None` for a cheap light, which has
/// neither gobo nor shadow and does not fade by its tag.
pub fn attached_light(lit: &H4LitLight, definition: Option<&H4LightDefinition>) -> Halo4DynamicLight {
    let light_type = if lit.spot { Halo4LightType::Spot } else { Halo4LightType::Point };
    let (gobo, rotation) = lit.gobo.clone().map_or((None, 0.0), |(gobo, turn)| (Some(gobo), turn));
    let screenspace = definition.is_none_or(|definition| definition.screenspace);
    Halo4DynamicLight {
        bsp: 0,
        instance: 0,
        position: lit.position,
        forward: lit.forward,
        up: lit.up,
        light_type,
        definition: Halo4LightDefinition {
            light_type,
            color: lit.color,
            intensity: 1.0,
            artistic: !lit.physical,
            attenuation_start: lit.start,
            attenuation_end: lit.end,
            camera_fade: definition.map_or((0.0, 0.0), |definition| (definition.fade[0], definition.fade[1])),
            inner_cone: lit.inner.to_degrees(),
            outer_cone: lit.outer.to_degrees(),
            // A point light casts none (`0x1406E0590`).
            shadows: lit.spot && definition.is_some_and(|definition| definition.shadow_casting),
            screenspace,
            gobo,
            gobo_placement: Halo4GoboPlacement { rotation, ..definition.map_or_else(Halo4GoboPlacement::default, |definition| definition.gobo_placement) },
            specular: lit.specular > SMALLEST,
            diffuse: lit.diffuse > SMALLEST,
            ..Halo4LightDefinition::default()
        },
        colour: lit.color,
        screen_space: !lit.spot || screenspace,
    }
}

/// What the screen passes read of `light`: a point, or a spot that does not
/// draw forward (`RenderSpotlight` X `0x83ADEC20`). `None` for a forward spot,
/// and for a light without color, reach or cone; a point's cone counts for
/// nothing else.
pub fn screen_light(light: &Halo4DynamicLight) -> Option<H4LitLight> {
    let spot = light.light_type == Halo4LightType::Spot;
    let definition = &light.definition;
    let outer = definition.outer_cone.to_radians();
    let dark = light.colour.iter().map(|c| c.abs()).sum::<f32>() <= SMALLEST;
    if !(light.screen_space || spot && !draws_forward(light) || light.light_type == Halo4LightType::Point)
        || dark
        || light.colour.iter().any(|channel| !channel.is_finite())
        || light_reach(light) <= SMALLEST
        || spot && (!outer.is_finite() || outer <= SMALLEST)
    {
        return None;
    }
    Some(H4LitLight {
        physical: !definition.artistic,
        spot,
        specular: if definition.specular { 1.0 } else { 0.0 },
        diffuse: if definition.diffuse { 1.0 } else { 0.0 },
        position: light.position,
        forward: light.forward,
        up: light.up,
        color: light.colour,
        start: definition.attenuation_start,
        end: definition.attenuation_end,
        outer: if spot { outer.clamp(0.005_56, 3.136_0) } else { outer },
        inner: definition.inner_cone.to_radians(),
        // The rows of a gobo are [`gobo_rows`](crate::objects::object_lights_halo4::gobo_rows)' to make.
        gobo: None,
    })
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

    /// `p`'s place in the map as the game writes it: `(u, v, depth)`, `u`
    /// right, `v` down (D3D's texture rows), depth 0 at the near plane; `None`
    /// behind the light.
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
    /// (columns) with `bias` added to the depth (`z + bias·w`). Every vertex
    /// stage turns clip y; the lookup reads the map by D3D's rows, so y is
    /// turned here once more and the two cancel.
    pub fn generate_view(&self, bias: f32) -> View {
        let [x, y, z] = self.axes;
        let e = self.eye;
        let view: Mat4 = [[x[0], y[0], z[0], 0.0], [x[1], y[1], z[1], 0.0], [x[2], y[2], z[2], 0.0], [-dot(x, e), -dot(y, e), -dot(z, e), 1.0]];
        // Column-vector P = Mᵀ: column c of P is row c of M.
        let mut projection: Mat4 = self.projection;
        for column in &mut projection {
            column[1] = -column[1];
            column[2] += bias * column[3];
        }
        View { position: e, view, projection, size: [self.resolution; 2], forward: z.map(|c| -c), ..View::default() }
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

/// Height over width of a gobo's image 0 (the render geometry's +108,
/// `sub_140E5D580`; 1 for a light without a gobo). `None`: the picture does not
/// load, and the light throws none.
pub fn gobo_aspect(tags: &Tags, gobo: &TagReference) -> Option<f32> {
    let header = tags.noted(tags.runtime::<BitmapHeader>(gobo, &()))?;
    let image = header.images.first()?;
    Some(if image.width > 0 && image.height > 0 { f32::from(image.height) / f32::from(image.width) } else { 1.0 })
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

    /// A light's own functions are run each frame; one without any is the
    /// light of the tag. The cut stays the instance's.
    #[test]
    fn a_light_without_functions_is_borrowed() {
        let light = H4LevelLight::new(spot(true), (40.0, 30.0));
        assert!(matches!(light.at(12.0), Cow::Borrowed(_)));
        assert_eq!((light.at(12.0).colour, light.cut), ([1.0, 1.0, 1.0], 40.0));
        assert_eq!(light.fade_start, 30.0);
        let default = H4LevelLight::new(spot(true), (0.0, 0.0));
        assert_eq!((default.fade_start, default.cut), (200.0, 255.0));
    }

    /// Dark lights, those without reach or cone, and forward spots are not
    /// drawn on the screen; a point is, wherever its tag says it draws.
    #[test]
    fn a_screen_light_has_color_reach_and_cone() {
        let light = spot(false);
        assert!(screen_light(&light).is_some_and(|lit| lit.spot && !lit.physical));
        let mut forward = light.clone();
        (forward.screen_space, forward.definition.screenspace) = (false, false);
        assert!(screen_light(&forward).is_none());
        forward.definition.artistic = false;
        assert!(screen_light(&forward).is_some_and(|lit| lit.physical), "a physically correct spot has no forward pass");
        for change in [
            |light: &mut Halo4DynamicLight| light.colour = [0.0; 3],
            |light: &mut Halo4DynamicLight| light.definition.attenuation_end = 0.0,
            |light: &mut Halo4DynamicLight| light.definition.outer_cone = 0.0,
        ] {
            let mut light = light.clone();
            change(&mut light);
            assert!(screen_light(&light).is_none());
        }
        assert!(screen_light(&Halo4DynamicLight { colour: [-1.0, 0.0, 0.0], ..light }).is_some(), "it takes light away");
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
        // The generate view puts the same point in the same place once a
        // vertex stage has turned y, the bias pushing it away.
        let view = frame.generate_view(0.0);
        let clip = view.clip([12.0, 1.0, -3.0]);
        let map = frame.map_point([12.0, 1.0, -3.0]).unwrap();
        assert!((0.5 + 0.5 * clip[0] / clip[3] - map[0]).abs() < 1e-5 && (0.5 + 0.5 * clip[1] / clip[3] - map[1]).abs() < 1e-5 && (clip[2] / clip[3] - map[2]).abs() < 1e-5);
        let biased = frame.generate_view(0.01).clip([12.0, 1.0, -3.0]);
        assert!((biased[2] / biased[3] - map[2] - 0.01).abs() < 1e-5, "the bias is a depth offset");
    }
}
