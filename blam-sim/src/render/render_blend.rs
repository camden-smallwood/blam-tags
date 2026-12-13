//! `global_render_method`'s blend modes.

use blam_tags::render_method::BLEND_MODES;

/// `global_render_method`'s `blend_mode`, in its option order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gen3Blend {
    Opaque,
    Additive,
    Multiply,
    AlphaBlend,
    DoubleMultiply,
    PreMultiplied,
    Maximum,
    MultiplyAdd,
    AddSrcTimesDstAlpha,
    AddSrcTimesSrcAlpha,
    InvAlphaBlend,
    MotionBlurStatic,
    MotionBlurInhibit,
    AddSrcTimesSrcAlphaAccumAlpha,
}

impl Gen3Blend {
    /// In `BLEND_MODES`' order.
    pub const ALL: [Self; BLEND_MODES.len()] = [
        Self::Opaque,
        Self::Additive,
        Self::Multiply,
        Self::AlphaBlend,
        Self::DoubleMultiply,
        Self::PreMultiplied,
        Self::Maximum,
        Self::MultiplyAdd,
        Self::AddSrcTimesDstAlpha,
        Self::AddSrcTimesSrcAlpha,
        Self::InvAlphaBlend,
        Self::MotionBlurStatic,
        Self::MotionBlurInhibit,
        Self::AddSrcTimesSrcAlphaAccumAlpha,
    ];

    /// How many of Reach's `blend_mode` entries it shares with Halo 3: those
    /// up to `motion_blur_inhibit`. The rest are Reach's own.
    const REACH_SHARED: usize = Self::MotionBlurInhibit as usize + 1;

    /// Reach's `blend_mode` entry `index`. Its own entries (past
    /// `motion_blur_inhibit`) are offered as options by no Reach definition,
    /// so none reach here, and one that did draws opaque.
    pub fn from_reach_index(index: usize) -> Self {
        if index < Self::REACH_SHARED {
            Self::ALL[index]
        } else {
            Self::Opaque
        }
    }
}
