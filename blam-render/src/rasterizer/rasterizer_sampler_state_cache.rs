//! Samplers, shared by state.
//!
//! A stage binds at most 16 samplers (`max_samplers_per_shader_stage` is 16
//! on Metal and the WebGPU default), while the tags can author 96 distinct
//! states (4 address modes × 24 filter/anisotropy states). Textures
//! therefore share sampler objects by state: two states that make the same
//! wgpu sampler get the same `Arc`.

use blam_tags::math::color_math::luma_601;
use std::collections::HashMap;
use std::sync::Arc;

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::create;

/// A texture filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Filter {
    Point,
    /// Halo CE's unfiltered minification: nearest level and texel, with linear magnification.
    PointMinified,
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
    /// `bitmap min mipmap`; Direct3D 9's `D3DSAMP_MAXMIPLEVEL` where a pass
    /// of the older games sets one. Part of the texture's own sampler, so a
    /// limit one draw asks for never reaches the textures of another.
    pub lod: [Option<u8>; 2],
}

impl SamplerState {
    /// Bilinear, clamped, the finest mip: how a frame target is read when it
    /// is not read texel for texel.
    pub const LINEAR_CLAMP: Self = Self::bilinear_clamp();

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
    fn new(features: wgpu::Features, state: SamplerState) -> Self {
        let border = state
            .address
            .contains(&wgpu::AddressMode::ClampToBorder)
            .then(|| border_color(state.border.unwrap_or([0.0; 4])))
            .and_then(|color| border_on(features, color));
        let address = if border.is_some() { state.address } else { state.address.map(at_the_edge) };
        // wgpu takes anisotropy only with every filter linear; it is 1 for
        // the others, so they share regardless of the anisotropy asked.
        let anisotropy = match state.filter {
            Filter::Anisotropic => state.anisotropy.clamp(1, 16),
            Filter::Point | Filter::PointMinified | Filter::Bilinear | Filter::Trilinear | Filter::TrilinearCrisp => 1,
        };
        Self { address, filter: state.filter, anisotropy, border, lod: state.lod }
    }

    /// The same sampler without a border.
    fn without_border(self) -> Self {
        Self { address: self.address.map(at_the_edge), border: None, ..self }
    }

    fn descriptor(self) -> wgpu::SamplerDescriptor<'static> {
        let (mag, min, mip) = match self.filter {
            Filter::Point => (wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest, wgpu::MipmapFilterMode::Nearest),
            Filter::PointMinified => (wgpu::FilterMode::Linear, wgpu::FilterMode::Nearest, wgpu::MipmapFilterMode::Nearest),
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

/// Clamp to the edge where `mode` is a border: the nearest a device without
/// borders has.
fn at_the_edge(mode: wgpu::AddressMode) -> wgpu::AddressMode {
    match mode {
        wgpu::AddressMode::ClampToBorder => wgpu::AddressMode::ClampToEdge,
        wgpu::AddressMode::ClampToEdge | wgpu::AddressMode::Repeat | wgpu::AddressMode::MirrorRepeat => mode,
    }
}

/// The border a device with `features` has for `color`: itself, else zero
/// for the black ones (Direct3D 9's border color is 0 in every sampler of
/// the games, so the border still reads black), else none.
fn border_on(features: wgpu::Features, color: wgpu::SamplerBorderColor) -> Option<wgpu::SamplerBorderColor> {
    if features.contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER) {
        return Some(color);
    }
    let black = match color {
        wgpu::SamplerBorderColor::TransparentBlack | wgpu::SamplerBorderColor::OpaqueBlack | wgpu::SamplerBorderColor::Zero => true,
        wgpu::SamplerBorderColor::OpaqueWhite => false,
    };
    (black && features.contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_ZERO)).then_some(wgpu::SamplerBorderColor::Zero)
}

/// wgpu has four border colors, not any color: the nearest of them.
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
/// and the usual filter/anisotropy combinations. Border color is immaterial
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
        Filter::Anisotropic | Filter::PointMinified => return None,
    };
    Some(address * 8 + filter)
}

/// Samplers by state.
#[derive(Default)]
pub struct SamplerCache {
    // Hot hits skip key normalization and hashing. The map owns the canonical
    // entry, so states outside the table share its sampler.
    common: Option<Box<[Option<Arc<wgpu::Sampler>>; COMMON_SAMPLERS]>>,
    samplers: HashMap<SamplerKey, Arc<wgpu::Sampler>>,
}

impl SamplerCache {
    /// The sampler for `state`, made on first use.
    pub fn get(&mut self, gpu: &Gpu, state: SamplerState) -> Arc<wgpu::Sampler> {
        let index = common_sampler_index(state);
        if let Some(index) = index
            && let Some(sampler) = self.common.as_ref().and_then(|common| common[index].as_ref())
        {
            return sampler.clone();
        }

        let sampler = self.by_key(gpu, SamplerKey::new(gpu.features, state));
        if let Some(index) = index {
            self.common.get_or_insert_with(|| Box::new([const { None }; COMMON_SAMPLERS]))[index] = Some(sampler.clone());
        }
        sampler
    }

    fn by_key(&mut self, gpu: &Gpu, key: SamplerKey) -> Arc<wgpu::Sampler> {
        if let Some(sampler) = self.samplers.get(&key) {
            return Arc::clone(sampler);
        }
        let make = || gpu.device.create_sampler(&key.descriptor());
        let sampler = if key.border == Some(wgpu::SamplerBorderColor::Zero) {
            // wgpu 30.0.2 lists clamp to zero as a feature of its own and
            // then asks every border sampler for the border color's
            // feature too. What it refuses reads the edge.
            match create(gpu, make) {
                Ok(sampler) => Arc::new(sampler),
                Err(_) => self.by_key(gpu, key.without_border()),
            }
        } else {
            Arc::new(make())
        };
        self.samplers.insert(key, Arc::clone(&sampler));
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

    /// States that make one wgpu sampler share it, through the table and
    /// past it; a mip limit makes a sampler of its own.
    #[test]
    fn states_that_make_one_sampler_share_it() {
        let Some(gpu) = crate::harness::device::gpu_for("states_that_make_one_sampler_share_it") else { return };
        let mut cache = SamplerCache::default();
        assert!(cache.is_empty());
        let state = SamplerState::point_clamp();
        let common = cache.get(gpu, state);
        // Point sampling has no anisotropy, and no axis here reads a border.
        let alias = SamplerState { anisotropy: 16, border: Some([f32::NAN; 4]), ..state };
        assert!(Arc::ptr_eq(&common, &cache.get(gpu, alias)));
        assert_eq!(cache.len(), 1);

        let lod = SamplerState { lod: [None, Some(3)], ..state };
        let clamped = cache.get(gpu, lod);
        assert!(!Arc::ptr_eq(&common, &clamped));
        assert!(Arc::ptr_eq(&clamped, &cache.get(gpu, lod)));
        assert!(Arc::ptr_eq(&common, &cache.get(gpu, state)), "the limit stays with the texture that has it");
        assert_eq!(cache.len(), 2);

        let border = SamplerState { address: [wgpu::AddressMode::ClampToBorder; 3], ..state };
        let bordered = cache.get(gpu, border);
        if gpu.has(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER) {
            assert!(!Arc::ptr_eq(&common, &bordered));
        }
        assert!(Arc::ptr_eq(&bordered, &cache.get(gpu, border)));
    }

    /// A black border without the adapter's border colors is zero where
    /// the adapter has that, else the edge; a white one is never zero.
    #[test]
    fn a_black_border_falls_back_to_zero_then_to_the_edge() {
        use wgpu::AddressMode::{ClampToBorder, ClampToEdge, Repeat};
        let all = wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER | wgpu::Features::ADDRESS_MODE_CLAMP_TO_ZERO;
        let zero = wgpu::Features::ADDRESS_MODE_CLAMP_TO_ZERO;
        let state = SamplerState { address: [ClampToBorder, Repeat, ClampToBorder], border: Some([0.0; 4]), ..SamplerState::wrap() };
        let key = |features, state| {
            let key = SamplerKey::new(features, state);
            (key.address, key.border)
        };
        assert_eq!(key(all, state), (state.address, Some(wgpu::SamplerBorderColor::TransparentBlack)));
        assert_eq!(key(zero, state), (state.address, Some(wgpu::SamplerBorderColor::Zero)));
        let edge = ([ClampToEdge, Repeat, ClampToEdge], None);
        assert_eq!(key(wgpu::Features::empty(), state), edge);
        assert_eq!(key(zero, SamplerState { border: Some([1.0; 4]), ..state }), edge);
        let refused = SamplerKey::new(zero, state).without_border();
        assert_eq!((refused.address, refused.border), edge, "what wgpu refuses reads the edge");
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

    #[test]
    fn ce_point_minification_keeps_linear_magnification_and_its_mip_limit() {
        let state = SamplerState { filter: Filter::PointMinified, lod: [None, Some(2)], ..SamplerState::wrap() };
        let sampler = SamplerKey::new(wgpu::Features::empty(), state).descriptor();
        assert_eq!(sampler.mag_filter, wgpu::FilterMode::Linear);
        assert_eq!(sampler.min_filter, wgpu::FilterMode::Nearest);
        assert_eq!(sampler.mipmap_filter, wgpu::MipmapFilterMode::Nearest);
        assert_eq!(sampler.lod_max_clamp, 2.0);
    }

    /// Border colors go to the nearest of wgpu's four.
    #[test]
    fn border_colors_round_to_the_four_wgpu_has() {
        assert_eq!(border_color([1.0, 1.0, 1.0, 1.0]), wgpu::SamplerBorderColor::OpaqueWhite);
        assert_eq!(border_color([0.1, 0.0, 0.2, 1.0]), wgpu::SamplerBorderColor::OpaqueBlack);
        assert_eq!(border_color([1.0, 1.0, 1.0, 0.0]), wgpu::SamplerBorderColor::TransparentBlack);
    }
}
