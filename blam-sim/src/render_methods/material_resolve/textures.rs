//! A surface's bitmaps by slot, and how its detail map combines with its base
//! map.

use super::binding::SlotBitmap;
use super::slots::{SLOT_COUNT, TextureSlot};

/// How a material's detail map combines with its base map.
///
/// `LinearBiasedMultiply` is the long-standing Halo 3 / Reach slot combine
/// and stays theirs. The other three are Halo CE's `detail function`s
/// (`fx/model_common.h`), computed as the engine did, on the stored (gamma)
/// values; Halo 2 uses the first of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DetailFunction {
    #[default]
    LinearBiasedMultiply,
    /// `base · detail · 2`; mid-gray leaves the base untouched.
    BiasedMultiply,
    /// `base · detail`.
    Multiply,
    /// `base + 2 · detail − 1`.
    BiasedAdd,
}

/// What masks a material's detail map, as Halo CE's `detail mask` numbers it:
/// 0 is none; then reflection, self-illumination, change-color and the
/// multipurpose alpha, each as inverse (odd) then direct (even). Each reads one
/// multipurpose-map channel (`b`, `g`, `a`, `r`) after the optional Xbox
/// channel reorder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DetailComposition {
    pub function: DetailFunction,
    pub mask: u8,
    /// `use xbox multipurpose channel order`: sample the map as `agrb`.
    pub xbox_channel_order: bool,
}

/// Every bitmap one surface shows, and what there is to say about it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MaterialTextures {
    pub slots: [Option<SlotBitmap>; SLOT_COUNT],
    pub detail: DetailComposition,
    /// Why there is nothing to show, when there is nothing. Kept so a panel can
    /// say what went wrong instead of drawing it bare without a word.
    pub error: Option<String>,
    /// Reach's `only render for shields`: `render_model_postprocess` (the
    /// 360's) makes its parts a shield's, which no ordinary pass draws.
    pub shield_only: bool,
    /// Reach's `never render for shields`: an ordinary part the shield skips.
    pub never_shield: bool,
}

impl MaterialTextures {
    pub fn get(&self, slot: TextureSlot) -> Option<&SlotBitmap> {
        self.slots[slot as usize].as_ref()
    }

    /// Puts `map` in `slot`, or empties it.
    pub fn set(&mut self, slot: TextureSlot, map: Option<SlotBitmap>) {
        self.slots[slot as usize] = map;
    }

    /// Gives an empty alpha-test slot the base map, for a surface that cuts out
    /// on its base map's alpha.
    pub fn alpha_test_from_base(&mut self) {
        if self.get(TextureSlot::AlphaTest).is_none() {
            let base = self.get(TextureSlot::Base).cloned();
            self.set(TextureSlot::AlphaTest, base);
        }
    }

    /// A surface that shows nothing, and why.
    pub fn failed(error: impl Into<String>) -> Self {
        Self { error: Some(error.into()), ..Default::default() }
    }
}
