//! The shot harness and goldens (`test-support`): shot gates, golden comparison; paths from the environment, not a host's manifest.
//!
//! Windowless shots with pixel gates. Goldens are kept per adapter under
//! `harness/goldens/<adapter>.json` (`gates::goldens_dir`); an unknown
//! adapter records and skips.

pub mod device;
pub mod gates;
pub mod glslang;
pub mod shot;
pub mod synthetic;
