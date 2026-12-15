//! Every option enum of the concept readers fits its storage (moved from
//! `typed_enums` when it went to blam-tags-core: the enums live here).

use crate::typed_enums::*;
use crate::bitmap::format::*;
use crate::render_method::{
    BitmapAddressMode, BitmapComparisonFunction, BitmapFilterMode,
    GlobalRenderMethodFlags, GlobalRenderMethodRuntimeFlags, GlobalSortLayer,
    RenderMethodAnimatedParameterType, RenderMethodExtern, RenderMethodParameterType,
};
use crate::render_model::{
    CompressionFlags, GeometryMaterialPropertyType, MeshFlags, MeshIndexBufferType, MeshVertexType,
    PartFlags, PerMeshRawDataFlags, PrtVertexType, RenderGeometryFlags, RenderModelFlags,
};

/// Every variant of an `Enum<T, U>` option type fits `U`'s width, so
/// `from_variant` stores it without truncation.
fn enum_fits<T: SchemaEnum, U: TagInt>(type_name: &str) {
    for variant in T::variants() {
        let index = u64::from(variant.to_index());
        assert!(
            U::BITS >= 64 || index < (1u64 << U::BITS),
            "{type_name}::{variant:?} = {index} does not fit {} bits",
            U::BITS
        );
    }
}

/// Every bit of a `Flags<T, U>` type is below `U::BITS`, so its mask
/// is a bit of the storage integer.
fn flags_fit<T: SchemaEnum, U: TagInt>(type_name: &str) {
    for variant in T::variants() {
        assert!(
            variant.to_index() < U::BITS,
            "{type_name}::{variant:?} = bit {} past {} bits",
            variant.to_index(),
            U::BITS
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[repr(u16)]
enum TooWide {
    #[strum(serialize = "low")]  Low = 0,
    #[strum(serialize = "high")] High = 300,
}

/// The checks disagree when a type does not fit: 300 is no byte and no
/// bit of a byte.
#[test]
fn a_type_past_its_storage_fails_the_checks() {
    assert!(std::panic::catch_unwind(|| enum_fits::<TooWide, i8>("TooWide")).is_err());
    assert!(std::panic::catch_unwind(|| flags_fit::<TooWide, u8>("TooWide")).is_err());
    enum_fits::<TooWide, i16>("TooWide");
}

/// One line per `Enum<T, U>` / `Flags<T, U>` storage pair the crate
/// declares outside tests (`rg '(Enum|Flags)<\w+, *[iu]\d+>'`).
#[test]
fn every_typed_enum_and_flags_type_fits_its_storage() {
    macro_rules! enums { ($($t:ty => $u:ty),* $(,)?) => { $(enum_fits::<$t, $u>(stringify!($t));)* } }
    macro_rules! flags { ($($t:ty => $u:ty),* $(,)?) => { $(flags_fit::<$t, $u>(stringify!($t));)* } }
    enums! {
        BitmapAddressMode => i16,
        BitmapComparisonFunction => i16,
        BitmapCurve => i32,
        BitmapCurve => i8,
        BitmapCurveOverride => i8,
        BitmapDownsampleFilter => i16,
        BitmapFilterMode => i16,
        BitmapForceFormat => i16,
        BitmapForceFormat => i32,
        BitmapPacker => i8,
        BitmapSlicer => i8,
        BitmapSwizzle => i8,
        BitmapType => i16,
        BitmapType => i8,
        BitmapUsage => i32,
        GeometryMaterialPropertyType => i16,
        GlobalSortLayer => i8,
        MeshIndexBufferType => i8,
        MeshVertexType => i8,
        PrtVertexType => i8,
        RenderMethodAnimatedParameterType => i32,
        RenderMethodExtern => i32,
        RenderMethodParameterType => i32,
    }
    flags! {
        BitmapDataFlags => u16,
        BitmapDicerFlags => u16,
        BitmapDownsampleFlags => u16,
        BitmapGroupFlags => u16,
        BitmapMoreFlags => u8,
        BitmapUsageFlags => u8,
        CompressionFlags => u16,
        GlobalRenderMethodFlags => u16,
        GlobalRenderMethodRuntimeFlags => u8,
        MeshFlags => u32,
        PartFlags => u32,
        PerMeshRawDataFlags => u32,
        RenderGeometryFlags => u32,
        RenderModelFlags => u16,
    }
}
