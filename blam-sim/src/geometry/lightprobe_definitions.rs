//! Light probe types: spherical harmonics and vMF probes, and the raw
//! per-vertex halves (Ares `geometry/lightprobe_definitions.h`). Owned by
//! package E-B.

/// A third-order spherical-harmonic probe, nine coefficients a channel.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sh9Rgb(pub [[f32; 9]; 3]);

/// A mesh's PRT stream. Fields: E-B.
#[derive(Debug, Clone, Default)]
pub struct PrtStream {}
