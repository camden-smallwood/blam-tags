//! Halo CE's active camouflage: what `globals\globals`' `rasterizer data[0]`
//! gives every object's camo (`rasterizer_active_camouflage_draw`). The pass
//! the kit's shader draws it with is the renderer's.

use crate::tag_files::tag_fields::{has_flag, ref_path};
use crate::tag_files::tag_loader::TagLoader;

/// `rasterizer data[0]`'s active camouflage settings.
#[derive(Debug, Clone, PartialEq)]
pub struct CeActiveCamo {
    /// `tint edge density`: the shader's `T0_P1` entry rather than `T0_P0`.
    pub tint_edge_density: bool,
    /// `refraction amount`.
    pub refraction: f32,
    /// `distance falloff`.
    pub falloff: f32,
    /// `tint color`.
    pub tint: [f32; 3],
    /// `active camouflage distortion`.
    pub distortion: Option<String>,
}

impl CeActiveCamo {
    /// `globals\globals`' settings, or why they do not read.
    pub fn read(reader: &TagLoader) -> Result<Self, String> {
        let globals = reader
            .load("globals\\globals", "globals", *b"matg")
            .map_err(|error| format!("active camo reads globals\\globals: {error}"))?;
        let root = globals.root();
        let data = root
            .descend("rasterizer data[0]")
            .ok_or_else(|| "active camo reads globals\\globals's rasterizer data, which has none".to_owned())?;
        let tint = data.read_rgb("tint color");
        Ok(Self {
            tint_edge_density: has_flag(data, "flags", "tint edge density"),
            refraction: data.read_real("refraction amount").unwrap_or(0.0),
            falloff: data.read_real("distance falloff").unwrap_or(0.0),
            tint: [tint.red, tint.green, tint.blue],
            distortion: ref_path(data, "active camouflage distortion"),
        })
    }
}
