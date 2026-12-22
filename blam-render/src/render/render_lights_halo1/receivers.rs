//! Halo CE's receiver entries and their per-draw constants. The environment's
//! `Dx9Material` supplies the fixed textures, register banks and pass states.

use crate::render::render_stages::{DrawOverrides, OverrideValue, TextureSlot};
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};
use blam_sim::render_methods::render_method_forms::ExternTexture;

#[derive(Clone, Copy)]
pub enum CeReceiverKind {
    Diffuse,
    Specular,
    Shadow,
}

/// The receiver entry of one environment material, with a light or shadow's
/// rows supplied by the draw. The same pass serves every projector.
pub struct CeReceiverMaterial {
    pub kind: CeReceiverKind,
    pub spot: bool,
}

impl CeReceiverMaterial {
    pub const fn entry(&self) -> EntryName {
        EntryName(match (self.kind, self.spot) {
            (CeReceiverKind::Diffuse, _) => "ce dynamic light diffuse",
            (CeReceiverKind::Specular, false) => "ce dynamic light specular",
            (CeReceiverKind::Specular, true) => "ce dynamic light spot specular",
            (CeReceiverKind::Shadow, _) => "ce shadow receive",
        })
    }

    pub fn draw(&self, rows: [[f32; 4]; 5], color: [f32; 4], gel: Option<MaterialTexture>) -> DrawOverrides {
        let color_name = match self.kind {
            CeReceiverKind::Diffuse | CeReceiverKind::Shadow => "c0",
            CeReceiverKind::Specular => "ce_specular",
        };
        DrawOverrides {
            values: vec![
                (None, "ce_light_rows", OverrideValue::Rows(rows.into())),
                (None, color_name, OverrideValue::Vec4(color)),
            ],
            textures: gel.into_iter().map(|image| (None, TextureSlot::Role(ExternTexture::AnalyticGobo), image)).collect(),
            ..DrawOverrides::default()
        }
    }
}
