//! Halo 4's and Halo 2 Anniversary's active camouflage: `globals`' `active
//! camo[0]`, the constants `c_render_active_camo::render_object_callback`
//! (X360 0x83B65270, MCC 0x140914160) hands each material's `active_camo`
//! entry point, and what a model's flags say of its camouflage.

use blam_tags::{TagFieldData, TagFunction, TagLoadError, TagStruct};

use crate::render::render_active_camo_reach::{active_camo, curve_bytes};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `active camo[0]`'s third person curves and its distortion texture's
/// placement: a form of the `globals` tag.
#[derive(Debug)]
pub struct H4Camo {
    distortion: TagFunction,
    transparency: TagFunction,
    texture_strength: TagFunction,
    scale: [f32; 2],
    speed: [f32; 2],
    /// `camo distortion texture`.
    pub texture: Option<String>,
}

/// What a model's `flags` say of its camouflage, whatever amount its object
/// has (H2A 0x140ADC5DA: bit 1 writes 0 into the object's camo byte, else bit
/// 0 writes 255).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CamoPolicy {
    #[default]
    ByAmount,
    /// `active camo never`: the grenades, the energy sword, the flag, the
    /// oddball and the bomb of Halo 2 Anniversary. It wins over `always on`.
    Never,
    /// `active camo always on`.
    Always,
}

impl CamoPolicy {
    /// `model`: the root of the `model` tag.
    pub fn of_model(model: &TagStruct<'_>) -> Self {
        if model.has_flag("flags", "active camo never") {
            Self::Never
        } else if model.has_flag("flags", "active camo always on") {
            Self::Always
        } else {
            Self::ByAmount
        }
    }

    /// The amount the model is drawn with, for its object's `amount`.
    pub fn amount(self, amount: f32) -> f32 {
        match self {
            Self::ByAmount => amount,
            Self::Never => 0.0,
            Self::Always => 1.0,
        }
    }
}

/// One object's camo constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4CamoDraw {
    /// `ps_activeCamoFactor`: transparency, the screen distortion twice, the
    /// texture's strength.
    pub factor: [f32; 4],
    /// `ps_distortionTextureTransform`.
    pub transform: [f32; 4],
    /// `distortionTextureEnabled`.
    pub textured: bool,
    /// Under full transparency there is no lit base.
    pub has_base: bool,
}

fn read_vector(holder: &TagStruct<'_>, name: &str) -> Option<[f32; 2]> {
    match holder.field(name)?.value()? {
        TagFieldData::RealVector2d(vector) => Some([vector.i, vector.j]),
        TagFieldData::RealPoint2d(point) => Some([point.x, point.y]),
        _ => None,
    }
}

impl RuntimeTag for H4Camo {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        active_camo(cx, |camo, curve| {
            Some(Self {
                distortion: curve("camo value to distortion")?,
                transparency: curve("camo value to transparency")?,
                texture_strength: curve("camo distortion texture strength")?,
                scale: read_vector(camo, "camo distortion scale").unwrap_or([1.0; 2]),
                speed: read_vector(camo, "camo distortion translate speed").unwrap_or([0.0; 2]),
                texture: camo.reference("camo distortion texture").map(|bitmap| bitmap.name.to_owned()),
            })
        })
    }

    fn heap_bytes(&self) -> usize {
        curve_bytes(&self.distortion)
            + curve_bytes(&self.transparency)
            + curve_bytes(&self.texture_strength)
            + self.texture.as_ref().map_or(0, String::capacity)
    }
}

impl H4Camo {
    /// The draw at camo `amount` (the unit's 0 to 1, a byte in the game),
    /// straight through the curves: Halo 4 drops Reach's `1.25a - 0.25`. The
    /// distortion's Y is turned over for a picture that runs up. `time` is
    /// `s_render_time`'s seconds, which scroll the texture.
    pub fn draw(&self, amount: f32, time: f32) -> H4CamoDraw {
        let input = ((amount.clamp(0.0, 1.0) * 255.0).trunc() / 255.0).clamp(0.0, 1.0);
        let distortion = self.distortion.evaluate(input, 0.0);
        let transparency = self.transparency.evaluate(input, 0.0).clamp(0.0, 1.0);
        let strength = self.texture_strength.evaluate(input, 0.0);
        H4CamoDraw {
            factor: [transparency, distortion, -distortion, strength],
            transform: [
                self.scale[0],
                self.scale[1],
                self.speed[0] * time,
                self.speed[1] * time,
            ],
            textured: strength * distortion > 1e-4 && self.texture.is_some(),
            has_base: transparency < 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_models_flags_win_over_the_objects_amount() {
        assert_eq!(CamoPolicy::ByAmount.amount(0.4), 0.4);
        assert_eq!(CamoPolicy::Never.amount(1.0), 0.0);
        assert_eq!(CamoPolicy::Always.amount(0.0), 1.0);
        assert_eq!(CamoPolicy::default(), CamoPolicy::ByAmount);
    }
}
