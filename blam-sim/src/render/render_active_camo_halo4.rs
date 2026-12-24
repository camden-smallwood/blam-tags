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
    /// `camo depth bias max distance`.
    depth_bias_distance: f32,
    /// `camo depth bias function`.
    depth_bias: Option<TagFunction>,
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
                depth_bias_distance: camo.real("camo depth bias max distance"),
                depth_bias: curve("camo depth bias function"),
            })
        })
    }

    fn heap_bytes(&self) -> usize {
        curve_bytes(&self.distortion)
            + curve_bytes(&self.transparency)
            + curve_bytes(&self.texture_strength)
            + self.texture.as_ref().map_or(0, String::capacity)
            + self.depth_bias.as_ref().map_or(0, curve_bytes)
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

    /// How far the camouflage over a lit base is pulled toward the eye, as a
    /// depth the size of the whole range, for an object whose level of detail
    /// reads `distance`. The callback (Halo 4 Sapien 0x140C9C78E, Halo 2
    /// Anniversary 0x140C9FA0E) evaluates `camo depth bias function` at the
    /// distance kept in the object's render info (`[+0x108]`, written by Halo 4
    /// 0x140ADF81D, H2A 0x140ADDF4E: `max(0, |center - eye| - radius)` times the
    /// collection's scale, 0x140936FD0) over `camo depth bias max distance`,
    /// unclamped. Negative pulls toward the eye under a depth that grows away
    /// from it. Without a curve, none.
    pub fn depth_bias(&self, distance: f32) -> f32 {
        self.depth_bias.as_ref().map_or(0.0, |curve| curve.evaluate(distance / self.depth_bias_distance, 0.0))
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

    /// The kit's `active camo[0]`: distortion (0 to 3) and texture strength
    /// (0 to 1) share one curve that ends at 0.2971, so full camo distorts by
    /// 0.8914 with strength 0.2971; transparency ends at 1. The texture
    /// scrolls at 0.01 a second. No remap: a tenth reads the curve at a tenth,
    /// not at Reach's zero.
    #[test]
    fn the_kits_full_camo_reads_its_curves_straight() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let camo = kit.tags().runtime::<H4Camo>((b"matg", r"globals\globals"), &()).expect("globals' active camo");
        let full = camo.draw(1.0, 100.0);
        assert_eq!(full.factor[0], 1.0);
        assert!((full.factor[1] - 0.8914).abs() < 1e-3, "{full:?}");
        assert_eq!(full.factor[2], -full.factor[1], "Y turned over");
        assert!((full.factor[3] - 0.2971).abs() < 1e-3, "{full:?}");
        assert!(full.textured && !full.has_base);
        assert!((full.transform[2] - 1.0).abs() < 1e-5, "{full:?}");
        let tenth = camo.draw(0.1, 0.0);
        assert!(tenth.factor[0] > 0.0 && tenth.has_base, "{tenth:?}");
        assert_eq!(camo.draw(0.0, 0.0).factor[0], 0.0);
    }

    /// Only the texture's offset moves with the render time: at 0 it is 0, a
    /// hundred seconds later the kit's 0.01 a second has moved it by 1. Its
    /// scale and the camouflage's factors stay as they were.
    #[test]
    fn object_camo_globals_scroll_with_the_current_frame_time() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let camo = kit.tags().runtime::<H4Camo>((b"matg", r"globals\globals"), &()).expect("globals' active camo");
        let (first, later) = (camo.draw(1.0, 0.0), camo.draw(1.0, 100.0));
        assert_eq!(first.transform[2..], [0.0, 0.0]);
        assert!((later.transform[2] - 1.0).abs() < 1e-5, "{later:?}");
        assert_eq!(first.transform[..2], later.transform[..2]);
        assert_eq!((first.factor, first.textured, first.has_base), (later.factor, later.textured, later.has_base));
    }

    /// The Halo 4 kit's `camo depth bias function` is the constant -0.00002 over
    /// a `max distance` of 10: the same pull at any distance, toward the eye.
    #[test]
    fn the_kits_camo_depth_bias_is_a_constant_pull_toward_the_eye() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let camo = kit.tags().runtime::<H4Camo>((b"matg", r"globals\globals"), &()).expect("globals' active camo");
        assert_eq!(camo.depth_bias_distance, 10.0);
        for distance in [0.0, 5.0, 10.0, 40.0] {
            assert!((camo.depth_bias(distance) + 2.0e-5).abs() < 1e-9, "{distance}: {}", camo.depth_bias(distance));
        }
    }

    /// Halo 2 Anniversary's kit keeps the curve at 0: no pull.
    #[test]
    fn the_halo2_anniversary_kits_camo_has_no_depth_bias() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo2Amp) else { return };
        let camo = kit.tags().runtime::<H4Camo>((b"matg", r"globals\globals"), &()).expect("globals' active camo");
        assert_eq!(camo.depth_bias(3.0), 0.0);
    }
}
