//! Where decorators stand: one placement, as the game keeps it. No Ares file
//! of this name: Ares keeps a placement inside the decorator BSP block
//! (`decorators/decorator_definitions`); the brush that stands them is
//! [`super::decorator_placement_reach`].

/// One decorator stood on the ground, as the game's placement keeps it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    pub type_index: usize,
    pub position: [f32; 3],
    /// A unit quaternion, `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: f32,
    /// How far the wind moves it, from the type's wind range.
    pub motion: f32,
    /// The type's three colours mixed at random.
    pub tint: [f32; 3],
    /// How far its colour leans toward the ground's.
    pub ground_tint: f32,
}

/// `rasterizer_globals`' `default bitmaps` element `setup_wind_constants`
/// binds when a wind names no gust noise (`get_default_texture_ref(10)`):
/// `random4_warp`.
pub const DEFAULT_WIND_BITMAP: usize = 10;

/// A decorator set's or detail object collection's bitmap at `path` as the
/// base map and the map that cuts it out (the game samples it for colour and
/// cuts out by alpha), decoded once into `bitmaps`.
pub fn decorator_cutout(
    loader: &crate::tag_files::tag_loader::TagLoader,
    path: &str,
    bitmaps: &mut crate::render_methods::material_resolve::binding::BitmapCache,
) -> crate::render_methods::material_resolve::textures::MaterialTextures {
    use crate::render_methods::material_resolve::binding::{SlotBitmap, cached_bitmap};
    use crate::render_methods::material_resolve::slots::TextureSlot;
    use crate::render_methods::material_resolve::textures::MaterialTextures;
    let binding = SlotBitmap { path: path.to_owned(), image_index: 0, repeat_x: true, repeat_y: true, scale: [1.0, 1.0] };
    let Some(image) = cached_bitmap(loader, &binding, bitmaps) else {
        return MaterialTextures::failed(format!("could not read its texture, {path}"));
    };
    let mut textures = MaterialTextures::default();
    textures.slots[TextureSlot::Base as usize] = Some(image.clone());
    textures.slots[TextureSlot::AlphaTest as usize] = Some(image);
    textures
}

/// The gust noise a decorator's wind samples: the default wind's
/// `gust bitmap`, else `rasterizer_globals`' default bitmap
/// [`DEFAULT_WIND_BITMAP`].
pub fn wind_gust_bitmap(loader: &crate::tag_files::tag_loader::TagLoader) -> Option<String> {
    crate::scenario::wind_definitions::WindDefinition::default_for(loader)
        .map(|wind| wind.gust_bitmap)
        .filter(|path| !path.is_empty())
        .or_else(|| default_bitmap(loader, DEFAULT_WIND_BITMAP))
}

/// `rasterizer_globals`' default bitmap `index`.
pub fn default_bitmap(loader: &crate::tag_files::tag_loader::TagLoader, index: usize) -> Option<String> {
    let globals = loader.load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg").ok()?;
    let defaults = crate::tag_files::tag_fields::elements(globals.root(), "default bitmaps");
    defaults
        .get(index)?
        .read_tag_ref_path("default bitmaps")
        .map(|path| path.trim().to_owned())
        .filter(|path| !path.is_empty())
}
