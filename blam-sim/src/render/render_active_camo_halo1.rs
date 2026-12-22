//! Halo CE's active camouflage: what `globals\globals`' `rasterizer data[0]`
//! gives every object's camo (`rasterizer_active_camouflage_draw`). The pass
//! the kit's shader draws it with is the renderer's.

use blam_tags::TagLoadError;

use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `rasterizer data[0]`'s active camouflage settings: a form of the `globals`
/// tag.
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

impl RuntimeTag for CeActiveCamo {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let globals = cx.own()?;
        let root = globals.root();
        let Some(data) = root.elements("rasterizer data").into_iter().next() else {
            return Err(TagLoadError::NotUsable {
                file: format!("{}.globals", cx.key().name),
                why: "it has no rasterizer data, which holds the active camouflage".into(),
            });
        };
        Ok(Self {
            tint_edge_density: data.has_flag("flags", "tint edge density"),
            refraction: data.real("refraction amount"),
            falloff: data.real("distance falloff"),
            tint: data.rgb("tint color"),
            distortion: data.reference("active camouflage distortion").map(|bitmap| bitmap.name.to_owned()),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.distortion.as_ref().map_or(0, String::capacity)
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}
