//! Halo 4's shield impact: the `shield_impact` an object's damage sections
//! give it, drawn through `rasterizer_globals`' explicit shader 61 (`c_render_shield::render_object_internal`,
//! X360 0x83AE5FD8, MCC 0x1408EE840). The tag reads as Reach's does by name,
//! and the section is chosen as Reach chooses it; what differs is the shader,
//! which applies its own exposure, and `shield_vitality`, which the game takes
//! from the shield's damage section. See
//! `docs/h4-preview-research/shadow-camo-shields.md` §3.

use crate::tag_files::tag_loader::TagLoader;
use std::sync::Arc;

use blam_tags::TagFile;

use crate::objects::object_functions::FunctionValues;
use crate::render_methods::render_method_types::Gen3Texture;
use crate::render::render_shield_reach::{OSCILLATION, PLASMA, ShieldSettings, ShieldValues, shield_impact_path};

/// The shield's settings and its textures under Halo 4's names (the wgpu
/// draw translates explicit shader 61 itself, `next::games::halo4::object_shield`).
#[derive(Debug)]
pub struct H4Shield {
    pub settings: ShieldSettings,
    pub textures: Vec<Gen3Texture>,
}

impl H4Shield {
    /// The constants `render_object_callback` submits at shield damage
    /// `damage`, with no hit landed: `shield_vitality` is the shield
    /// section's own, full at rest.
    pub fn values(
        &self,
        damage: f32,
        time: f32,
        values: Option<&FunctionValues>,
        center: [f32; 3],
    ) -> ShieldValues {
        let state = self
            .settings
            .state(damage, time, values)
            .with_vitality(1.0);
        self.settings.values(&state, center)
    }
}

/// The model's shield, if it has one.
pub fn read_h4_shield(reader: &TagLoader, model: &TagFile) -> Option<Arc<H4Shield>> {
    read_h4_shield_at(reader, &shield_impact_path(model)?)
}

/// The `shield_impact` at `path`, as [`read_h4_shield`] reads
/// a model's (a level effect's `shit` part names its own).
pub fn read_h4_shield_at(reader: &TagLoader, path: &str) -> Option<Arc<H4Shield>> {
    let settings = ShieldSettings::read(reader, path)?;
    let rename = |name: &str| {
        match name {
            name if name == PLASMA[0] => "shield_impact_noise_texture1_texture",
            name if name == PLASMA[1] => "shield_impact_noise_texture2_texture",
            name if name == OSCILLATION[0] => "vs_shield_impact_noise_texture1_texture",
            name if name == OSCILLATION[1] => "vs_shield_impact_noise_texture2_texture",
            other => other,
        }
        .to_owned()
    };
    let textures = settings
        .textures
        .iter()
        .map(|texture| Gen3Texture {
            uniform: rename(&texture.uniform),
            image: Arc::clone(&texture.image),
            texels: texture.texels,
            mips: texture.mips.clone(),
            sampler: texture.sampler,
            frames: Vec::new(),
            lod_bias: texture.lod_bias,
        })
        .collect();
    Some(Arc::new(H4Shield {
        settings,
        textures,
    }))
}
