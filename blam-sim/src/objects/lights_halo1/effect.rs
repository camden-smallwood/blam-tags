//! The lights an effect brings.

use crate::tag_files::tag_loader::TagLoader;
use crate::objects::lights_halo1::light::CeLight;
use crate::objects::lights_halo1::point::read_light_tag;
use crate::objects::lights_halo1::transition_evaluate;
use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::TransitionFunction;

/// A light an effect's part makes with `light_new_unattached`: it lives for
/// the tag's `duration`, fading by its `falloff function`.
#[derive(Debug, Clone)]
pub struct CeEffectLightDef {
    /// The `light` tag's path.
    pub path: String,
    pub light: CeLight,
    /// In ticks, as tool's postprocess (`sub_49CF90`) leaves it.
    pub duration: f32,
    pub falloff: TransitionFunction,
}

pub fn read_effect_light(
    reader: &TagLoader,
    path: &str,
) -> Option<CeEffectLightDef> {
    let mut light = read_light_tag(reader, path)?;
    let tag = reader.load(path, "light", *b"ligh").ok()?;
    let root = tag.root();
    // Its flags are made 3 whatever the tag's: it is always dynamic.
    light.dynamic = true;
    Some(CeEffectLightDef {
        path: path.to_owned(),
        light,
        duration: root.read_real("duration").unwrap_or(0.0) * crate::game::game_rules::HALO1_TICK_RATE,
        falloff: TransitionFunction::read(root, "falloff function").unwrap_or_default(),
    })
}

impl CeEffectLightDef {
    /// `lights_preprocess_scene` for an unattached light `age` ticks old:
    /// none once past its duration.
    pub fn at(
        &self,
        object: u8,
        node: usize,
        position: [f32; 3],
        forward: [f32; 3],
        age: u32,
        scale: f32,
    ) -> Option<CeLight> {
        let age = age as f32;
        if age > self.duration {
            return None;
        }
        let value = (1.0 - transition_evaluate(self.falloff, age / self.duration)) * scale;
        Some(CeLight {
            object,
            node,
            position,
            forward,
            fixed: Some(value),
            // Made again each frame here, so its colour starts each frame
            // as a new light's, black, where the game's datum would keep the
            // frame before's (only a hue of exactly 1 reads it).
            held: crate::objects::lights_halo1::HeldLightColor::default(),
            ..self.light.clone()
        })
    }

    pub fn alive(&self, age: u32) -> bool {
        age as f32 <= self.duration
    }
}
