//! The last completed render surface available to the cheap-particle world.

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::math::real_math::{dot, minus, plus, scaled};

use crate::render::render_view::{Mat4, View, ViewFrame, mat_vec, view_frame_of};

#[derive(Default)]
struct Published {
    generation: u64,
    capture: Option<(u64, u64, Arc<Surface>)>,
}

/// Exchanges completed captures with the renderer without sharing a GPU
/// object or writable particle slots with the simulation.
#[derive(Default)]
pub struct CheapCollisionSurface(Mutex<Published>);

impl fmt::Debug for CheapCollisionSurface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CheapCollisionSurface").finish_non_exhaustive()
    }
}

impl CheapCollisionSurface {
    pub(crate) fn invalidate(&self) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.generation = state.generation.wrapping_add(1);
        state.capture = None;
    }

    pub fn generation(&self) -> u64 {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).generation
    }

    /// Each texel is native-endian reversed-depth f32 bits followed by
    /// the two original RGB10 normal channels packed into the low 20 bits.
    pub fn publish(&self, generation: u64, step: u64, frame: u64, view: View, size: [u32; 2], texels: &[u8]) {
        let Some(bytes) = (size[0] as usize).checked_mul(size[1] as usize).and_then(|n| n.checked_mul(8)) else { return };
        if bytes != texels.len() || size.contains(&0) || !is_perspective(&view) {
            return;
        }
        let surface = Arc::new(Surface {
            view,
            axes: view_frame_of(&view),
            project: view.view_projection(),
            depth_to_distance: view.depth_to_distance(),
            size,
            texels: texels.into(),
        });
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if state.generation != generation || state.capture.as_ref().is_some_and(|(held, _, _)| *held >= frame) {
            return;
        }
        state.capture = Some((frame, step, surface));
    }

    pub(super) fn for_view(&self, view: &View, step: u64) -> Option<Arc<Surface>> {
        // A readback can miss a frame while the queue is busy. Do not
        // collide against old geometry while a view is hidden or stalled.
        const MAX_AGE_STEPS: u64 = 3;
        let state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (_, captured_step, surface) = state.capture.as_ref()?;
        (step.wrapping_sub(*captured_step) <= MAX_AGE_STEPS && same_camera(view, &surface.view)).then(|| surface.clone())
    }
}

/// The update shader reprojects along a camera ray. Orthographic previews
/// use world geometry instead.
pub(super) fn is_perspective(view: &View) -> bool {
    view.projection[3][3] == 0.0 && view.depth_to_distance()[3] > 0.0
}

pub(super) fn same_camera(a: &View, b: &View) -> bool {
    a.position == b.position && a.view == b.view && a.projection == b.projection && a.forward == b.forward
}

pub(super) struct Surface {
    view: View,
    axes: ViewFrame,
    project: Mat4,
    depth_to_distance: [f32; 4],
    size: [u32; 2],
    texels: Box<[u8]>,
}

#[derive(Debug, PartialEq)]
pub(super) enum Contact {
    Outside,
    Clear,
    Surface { separation: f32, point: [f32; 3], encoded_normal: u32 },
}

impl Surface {
    pub(super) fn contact(&self, place: [f32; 3]) -> Option<Contact> {
        let [x, y, z, w] = mat_vec(&self.project, [place[0], place[1], place[2], 1.0]);
        if w <= 0.0 || ![x, y, z, w].iter().all(|v| v.is_finite()) {
            return Some(Contact::Outside);
        }
        // The renderer flips clip Y before rasterization, so increasing
        // camera clip Y addresses increasing rows in the captured target.
        let uv = [x / w * 0.5 + 0.5, y / w * 0.5 + 0.5];
        if uv.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Some(Contact::Outside);
        }
        let [width, height] = self.size;
        let col = ((uv[0] * width as f32) as u32).min(width - 1);
        let row = ((uv[1] * height as f32) as u32).min(height - 1);
        let at = (row as usize * width as usize + col as usize) * 8;
        let depth = f32::from_ne_bytes(self.texels.get(at..at + 4)?.try_into().ok()?);
        if depth == 0.0 {
            return Some(Contact::Clear);
        }
        let [a, b, c, d] = self.depth_to_distance;
        let scene_depth = (a + b * depth) / (c + d * depth);
        let ray = minus(place, self.axes.eye);
        let along = dot(ray, self.axes.forward);
        if !scene_depth.is_finite() || scene_depth <= 0.0 || along <= 0.0 {
            return None;
        }
        Some(Contact::Surface {
            separation: w - scene_depth,
            point: plus(self.axes.eye, scaled(ray, scene_depth / along)),
            encoded_normal: u32::from_ne_bytes(self.texels.get(at + 4..at + 8)?.try_into().ok()?),
        })
    }

    /// `VSDecodeWorldspaceNormalSigned`, D3D11 branch, in
    /// `cheap_particles_update.fx`.
    pub(super) fn normal(&self, encoded: u32) -> Option<[f32; 3]> {
        let signed = |v| 2.0 * (v as f32 / 1023.0) - 1.0;
        let x = signed(encoded & 1023);
        let y = signed((encoded >> 10) & 1023);
        let d = x * x + y * y;
        if d > 1.0 {
            return None;
        }
        let r = (4.0 - 4.0 * d).sqrt();
        let [x, y, z] = [x * r, y * r, 1.0 - 2.0 * d];
        Some(std::array::from_fn(|i| x * self.axes.right[i] + y * self.axes.up[i] - z * self.axes.forward[i]))
    }
}
