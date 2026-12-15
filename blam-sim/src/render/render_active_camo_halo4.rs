//! Halo 4's active camouflage: `globals`' `active camo[0]`, and the constants
//! `c_render_active_camo::render_object_callback` (X360 0x83B65270, MCC
//! 0x140914160) hands each material's `active_camo` entry point. See
//! `docs/h4-preview-research/shadow-camo-shields.md` §2.

use crate::tag_files::tag_loader::TagLoader;
use blam_tags::{TagFieldData, TagFunction};

/// `active camo[0]`'s third person curves and its distortion texture's
/// placement.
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

fn read_vector(holder: blam_tags::TagStruct<'_>, name: &str) -> Option<[f32; 2]> {
    match holder.field(name)?.value()? {
        TagFieldData::RealVector2d(vector) => Some([vector.i, vector.j]),
        TagFieldData::RealPoint2d(point) => Some([point.x, point.y]),
        _ => None,
    }
}

impl H4Camo {
    pub fn read(reader: &TagLoader) -> Option<Self> {
        crate::render::render_active_camo_reach::read_active_camo(reader, |camo, curve| {
            Some(Self {
                distortion: curve("camo value to distortion")?,
                transparency: curve("camo value to transparency")?,
                texture_strength: curve("camo distortion texture strength")?,
                scale: read_vector(camo, "camo distortion scale").unwrap_or([1.0; 2]),
                speed: read_vector(camo, "camo distortion translate speed").unwrap_or([0.0; 2]),
                texture: camo
                    .read_tag_ref_path("camo distortion texture")
                    .filter(|path| !path.is_empty()),
            })
        })
    }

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
