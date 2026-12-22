//! Samplers, shared by state. Owned by B-1.
//!
//! A stage binds at most 16 samplers (`max_samplers_per_shader_stage` is 16
//! on Metal and the WebGPU default; finding 9), while Baboon can author 96
//! distinct states (4 address modes × 24 filter/anisotropy states,
//! `gl/texture.rs:142-173`). Textures therefore share sampler objects by
//! state: two states that make the same wgpu sampler get the same `Arc`.

use blam_tags::math::color_math::luma_601;
use std::collections::HashMap;
use std::sync::Arc;

use crate::rasterizer::rasterizer::Gpu;
use crate::render::render::frame_caches_off;

/// A texture filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Filter {
    Point,
    Bilinear,
    Trilinear,
    /// Trilinear drawn smaller than its texels, point drawn larger: a HUD's
    /// bitmaps shown as crisp squares.
    TrilinearCrisp,
    Anisotropic,
}

/// A sampler's state; the cache keys it by its bits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerState {
    pub address: [wgpu::AddressMode; 3],
    pub filter: Filter,
    pub anisotropy: u16,
    pub border: Option<[f32; 4]>,
    /// The mip levels the level of detail is clamped to, finest first:
    /// Direct3D 11's `MinLOD` and `MaxLOD` (`None`: unclamped, −FLT_MAX
    /// and FLT_MAX). A Halo 4 or H2AMP material's `bitmap max mipmap` and
    /// `bitmap min mipmap` (`h4::materials::options::h4_sampler`).
    pub lod: [Option<u8>; 2],
}

impl SamplerState {
    /// Trilinear, wrapping on every axis: a bitmap's default.
    pub const fn wrap() -> Self {
        Self { address: [wgpu::AddressMode::Repeat; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] }
    }

    /// Point-sampled, clamped: for fetching render targets.
    pub const fn point_clamp() -> Self {
        Self { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Point, anisotropy: 1, border: None, lod: [None; 2] }
    }

    /// Bilinear, clamped: the gen3 engines' extern frame textures, among
    /// them `scene_ldr_texture` (Ares `submit_extern_texture`, H3 MCC
    /// 0x180288510).
    pub const fn bilinear_clamp() -> Self {
        Self { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] }
    }
}

/// What a sampler is made from, normalized: states that make the same wgpu
/// sampler make the same key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SamplerKey {
    address: [wgpu::AddressMode; 3],
    filter: Filter,
    anisotropy: u16,
    border: Option<wgpu::SamplerBorderColor>,
    lod: [Option<u8>; 2],
}

impl SamplerKey {
    fn new(gpu: &Gpu, state: SamplerState) -> Self {
        let border_allowed = gpu.has(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER);
        let address = state.address.map(|mode| match mode {
            // Without the feature, border is refused; clamp to the edge is
            // the nearest the device has.
            wgpu::AddressMode::ClampToBorder if !border_allowed => wgpu::AddressMode::ClampToEdge,
            mode => mode,
        });
        let border = address
            .contains(&wgpu::AddressMode::ClampToBorder)
            .then(|| border_color(state.border.unwrap_or([0.0; 4])));
        // wgpu takes anisotropy only with every filter linear; it is 1 for
        // the others, so they share regardless of the anisotropy asked.
        let anisotropy = match state.filter {
            Filter::Anisotropic => state.anisotropy.clamp(1, 16),
            _ => 1,
        };
        Self { address, filter: state.filter, anisotropy, border, lod: state.lod }
    }

    fn descriptor(self) -> wgpu::SamplerDescriptor<'static> {
        let (mag, min, mip) = match self.filter {
            Filter::Point => (wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest, wgpu::MipmapFilterMode::Nearest),
            Filter::Bilinear => (wgpu::FilterMode::Linear, wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Nearest),
            Filter::TrilinearCrisp => (wgpu::FilterMode::Nearest, wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Linear),
            Filter::Trilinear | Filter::Anisotropic => {
                (wgpu::FilterMode::Linear, wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Linear)
            }
        };
        let (lod_min, lod_max) = lod_clamps(self.lod);
        wgpu::SamplerDescriptor {
            label: Some("shared sampler"),
            address_mode_u: self.address[0],
            address_mode_v: self.address[1],
            address_mode_w: self.address[2],
            mag_filter: mag,
            min_filter: min,
            mipmap_filter: mip,
            lod_min_clamp: lod_min,
            lod_max_clamp: lod_max,
            compare: None,
            anisotropy_clamp: self.anisotropy,
            border_color: self.border,
        }
    }
}

/// A state's `[MinLOD, MaxLOD]` as wgpu's clamps: unclamped is 0..32
/// (wgpu refuses a negative minimum, and no mip sits below level 0); a
/// maximum under the minimum is raised to it (wgpu refuses the reverse).
fn lod_clamps(lod: [Option<u8>; 2]) -> (f32, f32) {
    let min = lod[0].map_or(0.0, f32::from);
    let max = lod[1].map_or(32.0, f32::from).max(min);
    (min, max)
}

/// wgpu has four border colours, not any colour: the nearest of them.
/// Transparent when alpha is under a half, else white or black by luminance.
fn border_color(rgba: [f32; 4]) -> wgpu::SamplerBorderColor {
    if rgba[3] < 0.5 {
        wgpu::SamplerBorderColor::TransparentBlack
    } else if luma_601([rgba[0], rgba[1], rgba[2]]) >= 0.5 {
        wgpu::SamplerBorderColor::OpaqueWhite
    } else {
        wgpu::SamplerBorderColor::OpaqueBlack
    }
}

const COMMON_SAMPLERS: usize = 3 * 3 * 3 * 8;

/// Dense index for unclamped LODs, three non-border address modes per axis,
/// and the usual filter/anisotropy combinations. Border colour is immaterial
/// here; the remaining states go through the full, device-normalized key.
fn common_sampler_index(state: SamplerState) -> Option<usize> {
    if state.lod != [None; 2] {
        return None;
    }
    let axis = |mode| match mode {
        wgpu::AddressMode::Repeat => Some(0),
        wgpu::AddressMode::ClampToEdge => Some(1),
        wgpu::AddressMode::MirrorRepeat => Some(2),
        wgpu::AddressMode::ClampToBorder => None,
    };
    let [u, v, w] = state.address;
    let address = axis(u)? * 9 + axis(v)? * 3 + axis(w)?;
    let filter = match state.filter {
        Filter::Point => 0,
        Filter::Bilinear => 1,
        Filter::Trilinear => 2,
        Filter::TrilinearCrisp => 3,
        Filter::Anisotropic if (1..=4).contains(&state.anisotropy) => 3 + usize::from(state.anisotropy),
        Filter::Anisotropic => return None,
    };
    Some(address * 8 + filter)
}

/// Samplers by state.
#[derive(Default)]
pub struct SamplerCache {
    // Hot hits skip key normalization and hashing. The map owns the canonical
    // entry so bypassed states and the A/B control still share the same Arc.
    common: Option<Box<[Option<Arc<wgpu::Sampler>>; COMMON_SAMPLERS]>>,
    samplers: HashMap<SamplerKey, Arc<wgpu::Sampler>>,
}

impl SamplerCache {
    /// The sampler for `state`, made on first use.
    pub fn get(&mut self, gpu: &Gpu, state: SamplerState) -> Arc<wgpu::Sampler> {
        let index = if frame_caches_off("campaign_sampler") { None } else { common_sampler_index(state) };
        if let Some(index) = index
            && let Some(sampler) = self.common.as_ref().and_then(|common| common[index].as_ref())
        {
            return sampler.clone();
        }

        let key = SamplerKey::new(gpu, state);
        let sampler = self
            .samplers
            .entry(key)
            .or_insert_with(|| Arc::new(gpu.device.create_sampler(&key.descriptor())))
            .clone();
        if let Some(index) = index {
            self.common.get_or_insert_with(|| Box::new([const { None }; COMMON_SAMPLERS]))[index] = Some(sampler.clone());
        }
        sampler
    }

    /// Distinct samplers made so far.
    #[cfg(any(test, feature = "test-support"))]
    pub fn len(&self) -> usize {
        self.samplers.len()
    }

    /// Whether it holds none ([`Self::len`] is zero).
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_sampler_indices_are_exact() {
        use wgpu::AddressMode::{ClampToBorder, ClampToEdge, MirrorRepeat, Repeat};
        let modes = [Repeat, ClampToEdge, MirrorRepeat];
        let filters = [
            (Filter::Point, 1),
            (Filter::Bilinear, 1),
            (Filter::Trilinear, 1),
            (Filter::TrilinearCrisp, 1),
            (Filter::Anisotropic, 1),
            (Filter::Anisotropic, 2),
            (Filter::Anisotropic, 3),
            (Filter::Anisotropic, 4),
        ];
        let mut seen = [false; COMMON_SAMPLERS];
        for u in modes {
            for v in modes {
                for w in modes {
                    let state = SamplerState { address: [u, v, w], ..SamplerState::wrap() };
                    for (filter, anisotropy) in filters {
                        let state = SamplerState { filter, anisotropy, ..state };
                        let index = common_sampler_index(state).unwrap();
                        assert!(!std::mem::replace(&mut seen[index], true), "{state:?}");
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|used| used));
        let state = SamplerState::wrap();
        assert_eq!(common_sampler_index(SamplerState { address: [Repeat, Repeat, ClampToBorder], ..state }), None);
        assert_eq!(common_sampler_index(SamplerState { lod: [None, Some(32)], ..state }), None);
        assert_eq!(common_sampler_index(SamplerState { filter: Filter::Anisotropic, anisotropy: 16, ..state }), None);
    }

    #[test]
    fn common_sampler_hits_share_the_control_and_fallback_entries() {
        use crate::render::render::FRAME_PART_OFF;
        let Some(gpu) = crate::harness::device::gpu_for("common_sampler_hits_share_the_control_and_fallback_entries") else { return };
        let mut cache = SamplerCache::default();
        assert!(cache.is_empty());
        let state = SamplerState::point_clamp();
        let alias = SamplerState { anisotropy: 16, border: Some([f32::NAN; 4]), ..state };
        let previous = FRAME_PART_OFF.replace(Some("campaign_sampler"));
        let control = cache.get(gpu, alias);
        FRAME_PART_OFF.set(previous);
        assert!(cache.common.is_none());

        let common = cache.get(gpu, state);
        assert!(Arc::ptr_eq(&control, &common));
        assert_eq!(cache.common.is_some(), !frame_caches_off("campaign_sampler"));
        assert!(Arc::ptr_eq(&common, &cache.get(gpu, alias)));
        let previous = FRAME_PART_OFF.replace(Some("campaign_sampler"));
        let bypass = cache.get(gpu, state);
        FRAME_PART_OFF.set(previous);
        assert!(Arc::ptr_eq(&common, &bypass));
        assert_eq!(cache.len(), 1);

        let lod = SamplerState { lod: [None, Some(3)], ..state };
        let clamped = cache.get(gpu, lod);
        assert!(!Arc::ptr_eq(&common, &clamped));
        assert!(Arc::ptr_eq(&clamped, &cache.get(gpu, lod)));
        assert_eq!(cache.len(), 2);

        let border = SamplerState { address: [wgpu::AddressMode::ClampToBorder; 3], ..state };
        let bordered = cache.get(gpu, border);
        let border_allowed = gpu.has(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER);
        assert_eq!(Arc::ptr_eq(&common, &bordered), !border_allowed);
        assert_eq!(cache.len(), 2 + usize::from(border_allowed));
    }

    /// Mip clamps: none is wgpu's full range; either end alone; a maximum
    /// under the minimum meets it.
    #[test]
    fn mip_clamps_become_wgpu_lod_clamps() {
        assert_eq!(lod_clamps([None, None]), (0.0, 32.0));
        assert_eq!(lod_clamps([None, Some(3)]), (0.0, 3.0));
        assert_eq!(lod_clamps([Some(2), None]), (2.0, 32.0));
        assert_eq!(lod_clamps([Some(4), Some(1)]), (4.0, 4.0));
    }

    /// Border colours go to the nearest of wgpu's four.
    #[test]
    fn border_colours_round_to_the_four_wgpu_has() {
        assert_eq!(border_color([1.0, 1.0, 1.0, 1.0]), wgpu::SamplerBorderColor::OpaqueWhite);
        assert_eq!(border_color([0.1, 0.0, 0.2, 1.0]), wgpu::SamplerBorderColor::OpaqueBlack);
        assert_eq!(border_color([1.0, 1.0, 1.0, 0.0]), wgpu::SamplerBorderColor::TransparentBlack);
    }
}
