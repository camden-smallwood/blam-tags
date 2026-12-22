//! The studio: what surrounds an object that is shown alone. Its backdrop, its
//! light, the switches of an object page, and the ground grid under it.
//!
//! A studio is part of a view's input ([`ViewInput::studio`]), never of the
//! world: nothing here rebuilds a mesh or a material.
//!
//! [`ViewInput::studio`]: crate::render::views::render_view_frame::ViewInput::studio

use std::sync::Arc;

use blam_sim::render::render_view::{View, view_frame_of};
use blam_tags::math::real_math::{Aabb, unit_or_unchanged};

use crate::render::render_debug::{OverlayInput, OverlayLines, OverlayVertex, grid_line_color};

/// How a lone object is shown.
#[derive(Debug, Clone, PartialEq)]
pub struct StudioInput {
    pub backdrop: Backdrop,
    pub exposure: StudioExposure,
    pub light: StudioLight,
    pub switches: StudioSwitches,
    /// Plain look only: solid, wireframe, textured.
    pub mode: RenderMode,
    /// Halo 2's `slots` view.
    pub slots: bool,
    pub shown: ShownModel,
    pub decorators: DecoratorPage,
}

/// Which form of an object that has a far model or an imposter is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShownModel {
    /// The one the game takes at this distance.
    #[default]
    ByDistance,
    Model,
    FarModel,
    Imposter,
}

/// A decorator set on a page of its own.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoratorPage {
    pub fade: f32,
    pub sway: f32,
    /// `None`: the level of detail follows the distance.
    pub level: Option<u8>,
}

/// What stands behind the object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Backdrop {
    /// An sRGB theme color under the picture, the game's coverage in alpha.
    Theme([f32; 3]),
    /// Nothing under it, alpha kept: snapshots.
    Clear,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StudioExposure {
    /// The game's default stops.
    Default,
    Stops(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StudioLight {
    /// The game's default probe.
    Default,
    /// Fixed to the camera.
    Camera,
    Off,
}

/// The switches of an object page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StudioSwitches {
    pub camo: bool,
    pub shield: bool,
    pub prt: bool,
    pub self_shadow: bool,
    pub bloom: bool,
    pub visr: bool,
    pub back_faces: bool,
    pub lights: bool,
    pub effects: bool,
    /// Halo 2 only: the light without lightmaps. `Dx9Layer::Lightmap` and the
    /// light passes in place of `Dx9Layer::ObjectLightmap`; no PRT; the self
    /// shadow falls from the key light. Wins over [`StudioLight::Camera`].
    pub default_lights: bool,
}

/// What the plain look draws of a lone object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    Solid,
    Wireframe,
    SolidWireframe,
    Textured,
    TexturedWireframe,
}

impl RenderMode {
    /// Whether the faces are drawn.
    pub fn draws_shading(self) -> bool {
        match self {
            Self::Solid | Self::SolidWireframe | Self::Textured | Self::TexturedWireframe => true,
            Self::Wireframe => false,
        }
    }

    /// Whether the edges are drawn.
    pub fn draws_wireframe(self) -> bool {
        match self {
            Self::Wireframe | Self::SolidWireframe | Self::TexturedWireframe => true,
            Self::Solid | Self::Textured => false,
        }
    }

    pub fn uses_textures(self) -> bool {
        match self {
            Self::Textured | Self::TexturedWireframe => true,
            Self::Solid | Self::Wireframe | Self::SolidWireframe => false,
        }
    }

    /// The same without textures, for an object that has none.
    pub fn without_textures(self) -> Self {
        match self {
            Self::Textured => Self::Solid,
            Self::TexturedWireframe => Self::SolidWireframe,
            Self::Solid | Self::Wireframe | Self::SolidWireframe => self,
        }
    }
}

/// Toward the light of a lone object in this view.
///
/// [`StudioLight::Camera`] is `camera_light` of the view's turn
/// (`orbiting_camera.rs`), over the viewer's shoulder; [`StudioLight::Off`] is
/// zero; [`StudioLight::Default`] is `None`: the row's own light (Halo CE and
/// 2: `DEFAULT_DIRECT_VECTOR`). So is the camera's under
/// [`StudioSwitches::default_lights`].
pub fn studio_light_direction(studio: &StudioInput, view: &View) -> Option<[f32; 3]> {
    match studio.light {
        StudioLight::Default => None,
        StudioLight::Off => Some([0.0; 3]),
        StudioLight::Camera if studio.switches.default_lights => None,
        StudioLight::Camera => {
            // `camera_light`'s own numbers, along the view's axes: it takes a
            // yaw and a pitch, and a view knows neither.
            let axes = view_frame_of(view);
            Some(unit_or_unchanged(std::array::from_fn(|i| -0.4 * axes.right[i] - 0.7 * axes.forward[i] + 0.6 * axes.up[i])))
        }
    }
}

/// Lines of the grid on each side of its middle.
const GRID_HALF_CELLS: i32 = 16;

/// The world axes in the grid: X reddish, Y greenish.
const GRID_X_AXIS: [f32; 3] = [0.72, 0.42, 0.42];
const GRID_Y_AXIS: [f32; 3] = [0.42, 0.62, 0.42];

/// A ground grid on the plane z = 0 under `bounds`, as geometry: it is drawn in
/// `HelpersUnder`, before the end of the picture, so that glass blends over it.
/// `backdrop` is the color behind it, sRGB-encoded; the lines keep a step off
/// it.
///
/// The input's revision goes up only when the grid is another one, so a page
/// may ask for it in every frame.
pub fn grid_overlay(bounds: &Aabb, backdrop: [f32; 3], out: &mut OverlayInput) {
    let lines = grid_lines(bounds, backdrop);
    if out.under.as_deref() == Some(&lines) {
        return;
    }
    out.under = Some(Arc::new(lines));
    out.revision += 1;
}

/// The grid's lines: minor ones at a spacing picked from the object's size, then
/// the world's X and Y axes across the same extent, over them.
fn grid_lines(bounds: &Aabb, backdrop: [f32; 3]) -> OverlayLines {
    let (middle, radius) = if bounds.is_empty() { ([0.0; 3], 0.0) } else { (bounds.center(), bounds.radius()) };
    // One Halo world unit is ten feet, a biped a third of one: a fine grid for
    // what is held in a hand, world units for vehicles, and coarser ones so
    // that a BSP is not buried under thousands of lines.
    let spacing = if radius <= 1.5 {
        0.1
    } else if radius <= 15.0 {
        1.0
    } else if radius <= 150.0 {
        10.0
    } else {
        100.0
    };
    let color = |[r, g, b]: [f32; 3]| [r, g, b, 1.0].map(|channel: f32| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
    let minor = color(grid_line_color(backdrop));
    let center = [middle[0], middle[1], 0.0];
    let mut lines = ground_grid(center, spacing, GRID_HALF_CELLS, None, minor);
    let [x, y] = [middle[0], middle[1]].map(|value| (value / spacing).round() * spacing);
    let extent = GRID_HALF_CELLS as f32 * spacing;
    lines.line([x - extent, 0.0, 0.0], [x + extent, 0.0, 0.0], color(GRID_X_AXIS));
    lines.line([0.0, y - extent, 0.0], [0.0, y + extent, 0.0], color(GRID_Y_AXIS));
    lines
}

/// The level editor's measuring grid. It follows a point at the cursor's
/// height, with brighter major lines and fading cell segments.
pub fn cursor_grid(at: [f32; 3], spacing: f32) -> OverlayLines {
    ground_grid(at, spacing, 20, Some(10), [210, 210, 210, 150])
}

fn ground_grid(at: [f32; 3], spacing: f32, half: i32, major_every: Option<i64>, color: [u8; 4]) -> OverlayLines {
    let mut lines = OverlayLines::default();
    if !spacing.is_finite() || spacing <= 0.0 || !at.into_iter().all(f32::is_finite) {
        return lines;
    }
    let center = [at[0], at[1]].map(|value| (value / spacing).round());
    let world = |[x, y]: [i32; 2]| [(center[0] + x as f32) * spacing, (center[1] + y as f32) * spacing, at[2]];
    let rgba = |[x, y]: [i32; 2], major: bool| {
        let Some(_) = major_every else { return color };
        let alpha = f32::from(color[3]) * if major { 1.6 } else { 1.0 };
        let (x, y) = (x as f32, y as f32);
        let falloff = (1.0 - (x * x + y * y).sqrt() / half as f32).clamp(0.0, 1.0);
        [color[0], color[1], color[2], (alpha * falloff).min(255.0) as u8]
    };
    let mut segment = |a, b, major| {
        let (first, last) = (rgba(a, major), rgba(b, major));
        if first[3] != 0 || last[3] != 0 {
            lines.vertices.extend([OverlayVertex { position: world(a), color: first }, OverlayVertex { position: world(b), color: last }]);
        }
    };
    let step = if major_every.is_some() { 1 } else { 2 * half };
    for line in -half..=half {
        let major = center.map(|cell| major_every.is_some_and(|every| (cell as i64).saturating_add(i64::from(line)).rem_euclid(every) == 0));
        for start in (-half..half).step_by(step as usize) {
            let end = start + step;
            segment([line, start], [line, end], major[0]);
            segment([start, line], [end, line], major[1]);
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use blam_sim::camera::orbiting_camera::{OrbitProjection, camera_light};

    use super::*;

    fn studio(light: StudioLight) -> StudioInput {
        StudioInput {
            backdrop: Backdrop::Clear,
            exposure: StudioExposure::Default,
            light,
            switches: StudioSwitches::default(),
            mode: RenderMode::Textured,
            slots: false,
            shown: ShownModel::ByDistance,
            decorators: DecoratorPage { fade: 1.0, sway: 0.0, level: None },
        }
    }

    fn orbit(yaw: f32, pitch: f32) -> View {
        let camera = OrbitProjection {
            center: [3.0, -2.0, 1.0],
            scale: 0.5,
            yaw,
            pitch,
            clip_scale: [1.0, 1.0],
            clip_offset: [0.0, 0.0],
            depth_scale: 0.01,
            depth_map: [-1.0, 0.5],
            perspective: 0.2,
        };
        View::of_orbit(&camera, [640, 480])
    }

    /// The light keeps its place over the viewer's shoulder however the camera
    /// turns.
    #[test]
    fn the_camera_light_turns_with_the_view() {
        for (yaw, pitch) in [(0.0, 0.0), (0.7, 0.3), (-2.4, 1.1), (3.0, -0.9)] {
            let got = studio_light_direction(&studio(StudioLight::Camera), &orbit(yaw, pitch)).expect("a light");
            let want = camera_light(yaw, pitch);
            assert!((0..3).all(|i| (got[i] - want[i]).abs() < 1e-4), "{yaw} {pitch}: {got:?} is not {want:?}");
        }
    }

    #[test]
    fn the_other_lights_do_not_ask_the_view() {
        let view = orbit(0.4, 0.2);
        assert_eq!(studio_light_direction(&studio(StudioLight::Default), &view), None);
        assert_eq!(studio_light_direction(&studio(StudioLight::Off), &view), Some([0.0; 3]));
        let mut halo2 = studio(StudioLight::Camera);
        halo2.switches.default_lights = true;
        assert_eq!(studio_light_direction(&halo2, &view), None, "Default Lights wins");
    }

    #[test]
    fn the_grid_is_flat_and_snapped_with_the_axes_last() {
        let bounds = Aabb { min: [1.2, -0.7, 0.4], max: [1.94, 0.1, 1.3] };
        let grid = grid_lines(&bounds, [0.1, 0.1, 0.1]);
        assert_eq!(grid.vertices.len(), (GRID_HALF_CELLS as usize * 2 + 1) * 4 + 4);
        assert!(grid.vertices.iter().all(|vertex| vertex.position[2] == 0.0));
        assert!(!grid.write_depth && grid.triangles.is_empty());
        // The box's middle is (1.57, -0.3): cells of 0.1 around (1.6, -0.3).
        let range = |axis: usize| {
            let values = grid.vertices.iter().map(|vertex| vertex.position[axis]);
            values.fold((f32::MAX, f32::MIN), |(low, high), value| (low.min(value), high.max(value)))
        };
        for ((low, high), want) in [(range(0), (0.0, 3.2)), (range(1), (-1.9, 1.3))] {
            assert!((low - want.0).abs() < 1e-4 && (high - want.1).abs() < 1e-4, "{low} to {high}");
        }
        let axes = &grid.vertices[grid.vertices.len() - 4..];
        assert!(axes[..2].iter().all(|vertex| vertex.position[1] == 0.0), "the X axis: {axes:?}");
        assert!(axes[2..].iter().all(|vertex| vertex.position[0] == 0.0), "the Y axis: {axes:?}");
        assert_ne!(axes[0].color, axes[2].color);
    }

    #[test]
    fn an_unchanged_grid_keeps_its_buffer() {
        let bounds = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let mut overlay = OverlayInput::default();
        grid_overlay(&bounds, [0.1; 3], &mut overlay);
        let first = overlay.under.clone().expect("a grid");
        grid_overlay(&bounds, [0.1; 3], &mut overlay);
        assert!(overlay.under.as_ref().is_some_and(|again| Arc::ptr_eq(again, &first)));
        assert_eq!(overlay.revision, 1);
        grid_overlay(&bounds, [0.9; 3], &mut overlay);
        assert_eq!(overlay.revision, 2, "a light theme has darker lines");
        grid_overlay(&Aabb::EMPTY, [0.9; 3], &mut overlay);
        assert!(overlay.under.is_some_and(|grid| grid.vertices.iter().all(|vertex| vertex.position.iter().all(|value| value.is_finite()))));
    }

    #[test]
    fn cursor_grid_snaps_at_the_cursor_height_and_fades_at_the_edge() {
        let grid = cursor_grid([3.4, -7.6, 12.5], 0.5);
        assert!(!grid.is_empty());
        assert!(grid.vertices.iter().all(|vertex| vertex.position[2] == 12.5));
        let center = grid.vertices.iter().find(|vertex| vertex.position == [3.5, -7.5, 12.5]).expect("the center");
        assert_eq!(center.color[3], 150);
        assert!(grid.vertices.iter().any(|vertex| vertex.color[3] == 0));
        assert!(cursor_grid([0.0; 3], f32::INFINITY).is_empty());
    }

    #[test]
    fn a_mode_without_textures_keeps_its_edges() {
        assert_eq!(RenderMode::TexturedWireframe.without_textures(), RenderMode::SolidWireframe);
        assert_eq!(RenderMode::Wireframe.without_textures(), RenderMode::Wireframe);
        assert!(!RenderMode::Wireframe.draws_shading() && RenderMode::Wireframe.draws_wireframe());
        assert!(!RenderMode::Textured.without_textures().uses_textures());
    }
}
