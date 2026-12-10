//! Light probe types: spherical harmonics and vMF probes, and the raw
//! per-vertex halves (Ares `geometry/lightprobe_definitions.h`). Owned by
//! package E-B.
//!
//! Probes are kept as the tag stores them (half floats, raw `u16` bits), with
//! a decoded form where the engine decodes them on the CPU: Halo 3's single
//! probes go through `half_to_real` before
//! `c_lighting_interface::calculate_and_set_ravi_constants` (MCC
//! `0x18028048C`, 1-h3 §3.5).

use blam_tags::render_model::PrtVertexType;

/// A third-order spherical-harmonic probe, nine coefficients a channel.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sh9Rgb(pub [[f32; 9]; 3]);

/// A mesh's PRT stream: its transfer type and the `mesh pca data` bytes as
/// stored (`per_mesh_prt_data[mesh]`). The engine draws `static_prt_*` with
/// it only for a `single-probe` instance (MCC `render_mesh_part_default`
/// `0x18028EB94`, 1-h3 §2.3).
#[derive(Debug, Clone, Default)]
pub struct PrtStream {
    pub vertex_type: PrtVertexType,
    pub pca: Vec<u8>,
}

/// IEEE half to `f32`, as `half_to_real` does.
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1F);
    let mantissa = f32::from(bits & 0x3FF);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// A Halo 3 / ODST probe: dominant light and nine SH terms a channel, the
/// halves as stored (72 bytes: direction 3 halves, intensity 3 halves, 27 SH
/// halves; MCC layout read in `0x18028048C`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HalfSh9Probe {
    pub dominant_direction: [u16; 3],
    pub dominant_intensity: [u16; 3],
    /// Red, green, blue; nine terms each.
    pub sh: [[u16; 9]; 3],
}

impl HalfSh9Probe {
    /// The SH terms as reals.
    pub fn sh9(&self) -> Sh9Rgb {
        let mut out = [[0.0; 9]; 3];
        for (channel, terms) in out.iter_mut().zip(&self.sh) {
            for (value, bits) in channel.iter_mut().zip(terms) {
                *value = half_to_f32(*bits);
            }
        }
        Sh9Rgb(out)
    }

    pub fn dominant_direction(&self) -> [f32; 3] {
        self.dominant_direction.map(half_to_f32)
    }

    pub fn dominant_intensity(&self) -> [f32; 3] {
        self.dominant_intensity.map(half_to_f32)
    }
}

/// A Reach probe: the dual-vMF terms (16 halves, the four lighting vectors of
/// `sample_lightprobe_texture` in order) and its analytical light index
/// (1-reach §3.5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DualVmfProbe {
    pub vmf: [u16; 16],
    pub analytical_light_index: i32,
}

/// A Halo 4 probe: dual-vMF terms, analytical light index, the SH terms and
/// the analytical visibility (92 bytes: `vmf terms` +0, `analytical light
/// index` +32, `sh terms` +36, `analytical visibility` +90; 1-h4 §3.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo4Probe {
    pub vmf: [u16; 16],
    pub analytical_light_index: i32,
    pub sh: [[u16; 9]; 3],
    pub analytical_visibility: u16,
}

/// One probe as its family stores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredProbe {
    Halo3(HalfSh9Probe),
    Reach(DualVmfProbe),
    Halo4(Halo4Probe),
}

impl StoredProbe {
    /// The probe's SH terms, where the family stores SH (Halo 3, ODST,
    /// Halo 4); Reach stores only dual vMF.
    pub fn sh9(&self) -> Option<Sh9Rgb> {
        match self {
            StoredProbe::Halo3(p) => Some(p.sh9()),
            StoredProbe::Halo4(p) => Some(HalfSh9Probe { sh: p.sh, ..HalfSh9Probe::default() }.sh9()),
            StoredProbe::Reach(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::half_to_f32;

    #[test]
    fn halves_decode_as_ieee() {
        assert_eq!(half_to_f32(0x3C00), 1.0);
        assert_eq!(half_to_f32(0xC000), -2.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x7BFF), 65504.0);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        // The disagreeing case: bits one ulp off 1.0 don't decode to it.
        assert_ne!(half_to_f32(0x3C01), 1.0);
    }
}
