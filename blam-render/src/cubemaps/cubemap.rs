//! The dynamic cubemaps of a level (`dynamic_environment_map_0/1`): one table
//! of cubes for a whole level ([`LevelCubes`]), which a draw asks with the BSP
//! and the image number of its row.
//!
//! Which number a row has:
//! - a cluster mesh part (and water): both maps = the cluster list's entry
//!   0 (`NONE` for an empty list), blend 1 (Ares
//!   `render/render_structure.cpp:1050`, G `sub_1802B6B5C`);
//! - an instanced-geometry instance: both maps = its stored `cubemap 0 bitmap
//!   index`, as stored; `cubemap 1` and the blend are never read. Kit sbsps
//!   hold 0 on every instance outside three maps, so instances reflect image
//!   0 of their BSP: the engine's behavior, never "improved" by a nearer
//!   pick;
//! - an object: the nearest entry of its cluster's list
//!   ([`ObjectCubemap::nearest`](blam_sim::cubemaps::cubemap::ObjectCubemap::nearest)),
//!   blend 1 when still.
//!
//! The extern resolves it (`render_method_submit_dynamic_cubemap`, Ares
//! `render_method_submit.cpp:346-385`): a valid index of an active BSP whose
//! reference names a cubemap bitmap with that many images is that image;
//! anything else is the default cube texture. Halo 4 and Halo 2 Anniversary
//! have no default: an invalid selection leaves the material's own binding
//! alone (`MaterialSubmitDynamicCubemap`, H4 MCC `0x1408CA520`, H2AMP Sapien
//! `0x140C259C0`).

use blam_shade::interface::TextureKind;
use blam_sim::cubemaps::cubemap::{CubemapChoice, DEFAULT_DYNAMIC_CUBE_MAP};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_tags::bitmap::{BitmapHeader, BitmapType};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::CubeChoice;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::MaterialTexture;

/// The sampler the extern binds: clamp on all axes, trilinear.
pub fn cubemap_sampler() -> SamplerState {
    SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] }
}

/// The cube of a choice. `None`: the bitmap has no such image, or it is no
/// cube.
pub fn cubemap_texture(cx: &MaterialBuild<'_>, choice: &CubemapChoice) -> Option<MaterialTexture> {
    let (key, image) = match choice {
        CubemapChoice::Bitmap { path, image } => {
            let key = cx.tags.noted(cx.tags.key((b"bitm", path.as_str())))?;
            let header = cx.tags.noted(cx.tags.runtime::<BitmapHeader>(&key, &()))?;
            let stored = header.images.get(*image as usize)?;
            if stored.bitmap_type.get() != BitmapType::CubeMap || (cx.game == GameId::HaloReach && stored.pixels.is_err()) {
                return None;
            }
            (key, *image)
        }
        // The table shows the game's stand-in where a kit has not even this.
        CubemapChoice::Default => (cx.tags.noted(cx.tags.key((b"bitm", DEFAULT_DYNAMIC_CUBE_MAP)))?, 0),
    };
    cx.textures.get(cx.tags, &BitmapUse::Tag(key), image, TextureKind::Cube, cubemap_sampler())
}

/// The stored byte named `four times log2 size`, not a value derived from
/// the texture dimensions. The header does not keep the field.
fn stored_sharpness(cx: &MaterialBuild<'_>, bitmap: &TagReference) -> Vec<u8> {
    let Some(tag) = cx.tags.noted(cx.tags.skim(bitmap)) else { return Vec::new() };
    let images = tag.root().elements("bitmaps");
    images.iter().map(|image| image.read_int_any("four times log2 size").map_or(0, |stored| stored as u8)).collect()
}

/// An image of a BSP's cubemap bitmap.
#[derive(Debug, Clone)]
struct LevelCube {
    texture: MaterialTexture,
    /// Reach alone reads it.
    choice: CubeChoice,
}

/// Every cube a level's rows can name.
#[derive(Debug, Clone, Default)]
pub struct LevelCubes {
    /// The images of each active BSP's cubemap bitmap, by their number; `None`
    /// for one that is no cube.
    bsps: Vec<(BspIndex, Box<[Option<LevelCube>]>)>,
    /// What any other number binds. `None` in Halo 4 and Halo 2 Anniversary.
    default: Option<MaterialTexture>,
}

impl LevelCubes {
    /// Reads the bitmaps' headers; no pixels.
    pub fn build(cx: &MaterialBuild<'_>, level: &Level) -> Self {
        let has_default = match cx.game {
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => true,
            GameId::Halo4 | GameId::Halo2Amp => false,
            // They bind no dynamic cubemap.
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return Self::default(),
        };
        let bsps = level.bsps.iter().filter_map(|bsp| {
            let entry = level.scenario.bsps.get(usize::from(bsp.index))?;
            let reference = match cx.game {
                GameId::Halo4 | GameId::Halo2Amp | GameId::HaloReach => entry.cubemap_bitmaps.as_ref().or(entry.cubemap.as_ref()),
                GameId::Halo3 | GameId::Halo3Odst => entry.cubemap_bitmaps.as_ref(),
                GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
            }?;
            let key = cx.tags.noted(cx.tags.key(reference))?;
            let header = cx.tags.noted(cx.tags.runtime::<BitmapHeader>(&key, &()))?;
            let bitmap = BitmapUse::Tag(key);
            let sharpness = if cx.game == GameId::HaloReach { stored_sharpness(cx, reference) } else { Vec::new() };
            let images = header.images.iter().take(usize::from(u16::MAX)).enumerate().map(|(image, stored)| {
                if stored.bitmap_type.get() != BitmapType::CubeMap {
                    return None;
                }
                let texture = cx.textures.get(cx.tags, &bitmap, image as u32, TextureKind::Cube, cubemap_sampler())?;
                let choice = CubeChoice { size: stored.width, sharpness: sharpness.get(image).copied().unwrap_or(0) };
                Some(LevelCube { texture, choice })
            }).collect();
            Some((bsp.index, images))
        });
        Self {
            bsps: bsps.collect(),
            default: has_default.then(|| cubemap_texture(cx, &CubemapChoice::Default)).flatten(),
        }
    }

    /// The cube a row of `bsp` with the image number `image` binds. `None`: the
    /// material's own binding stays.
    pub fn texture(&self, bsp: BspIndex, image: Option<u16>) -> Option<&MaterialTexture> {
        let own = image.and_then(|image| self.images(bsp).get(usize::from(image))?.as_ref());
        own.map(|cube| &cube.texture).or(self.default.as_ref())
    }

    /// What the cube that [`Self::texture`] gives does to a material's blend row
    /// (`environment_blend` of [`Gen3Rules`]). `None`: the default cube.
    pub fn choice(&self, bsp: BspIndex, image: Option<u16>) -> Option<CubeChoice> {
        image.and_then(|image| self.images(bsp).get(usize::from(image))?.as_ref()).map(|cube| cube.choice)
    }

    /// Whether one of the cubes is an image of `tag`.
    pub fn uses_bitmap(&self, tag: &blam_tags::TagKey) -> bool {
        let images = self.bsps.iter().flat_map(|(_, images)| images.iter().flatten()).map(|cube| &cube.texture);
        images.chain(&self.default).any(|texture| texture.key.tag() == Some(tag))
    }

    /// `image` as a row of `bsp` keeps it: `None` where the BSP has no such
    /// cube.
    pub fn number(&self, bsp: BspIndex, image: Option<u16>) -> Option<u16> {
        image.filter(|&image| self.images(bsp).get(usize::from(image)).is_some_and(Option::is_some))
    }

    /// Rows bound to [`Self::pictures`] use its final image for the default
    /// cube. Games without a default leave the material's own binding in place.
    pub fn material_number(&self, bsp: BspIndex, image: Option<u16>) -> Option<u16> {
        self.number(bsp, image).or_else(|| {
            self.default.as_ref()?;
            u16::try_from(self.images(bsp).len()).ok()
        })
    }

    /// The cubes of `bsp` for both externs, by their number, to stand on every
    /// page of its [`LightmapPages`](crate::render_methods::material_build::LightmapPages):
    /// there an instance's number ([`Self::number`]) picks one. One entry more
    /// than there are images: a role with a single picture would be bound to
    /// rows without a number too.
    pub fn pictures(&self, bsp: BspIndex) -> Vec<(ExternTexture, MaterialTexture)> {
        let images = self.images(bsp);
        if images.is_empty() && self.default.is_none() {
            return Vec::new();
        }
        let stand_in = match &self.default {
            Some(default) => default.clone(),
            None => TextureTable::constant(TextureKind::Cube, [0, 0, 0, 255], cubemap_sampler()),
        };
        let of_images = images.iter().map(|cube| cube.as_ref().map_or(&stand_in, |cube| &cube.texture));
        let cubes: Vec<&MaterialTexture> = of_images.chain([&stand_in]).collect();
        let of_role = |role: ExternTexture| cubes.iter().map(move |&cube| (role, cube.clone()));
        of_role(ExternTexture::DynamicCube0).chain(of_role(ExternTexture::DynamicCube1)).collect()
    }

    /// The blend row of each entry of [`Self::pictures`], for
    /// `DynamicEnvironmentBlend`: Reach's row holds what the cube's size does to
    /// the sharpness. The other games' is the same for every cube, so the
    /// material asks its rules alone.
    pub fn blends(&self, bsp: BspIndex, rules: &Gen3Rules) -> Box<[[f32; 4]]> {
        let of_images = self.images(bsp).iter().map(|cube| cube.as_ref().map(|cube| cube.choice));
        of_images.chain([None]).map(|cube| (rules.environment_blend)([cube; 2], 1.0)).collect()
    }

    fn images(&self, bsp: BspIndex) -> &[Option<LevelCube>] {
        self.bsps.iter().find(|(index, _)| *index == bsp).map_or(&[], |(_, images)| images)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(value: u8) -> MaterialTexture {
        TextureTable::constant(TextureKind::Cube, [value; 4], cubemap_sampler())
    }

    /// The extern's rule: an image the BSP's bitmap has is bound, everything
    /// else is the default cube, and Halo 4 has none.
    #[test]
    fn a_number_without_a_cube_takes_the_default() {
        let image = |value| LevelCube { texture: cube(value), choice: CubeChoice { size: 128, sharpness: 0 } };
        let cubes = LevelCubes { bsps: vec![(2, Box::new([Some(image(1)), None]))], default: Some(cube(9)) };
        let key = |cubes: &LevelCubes, bsp, image| cubes.texture(bsp, image).map(|texture| texture.key.clone());
        assert_eq!(key(&cubes, 2, Some(0)), Some(cube(1).key));
        for (bsp, image, why) in [
            (2, Some(1), "an image that is no cube"),
            (2, Some(2), "past the image count"),
            (2, None, "an empty list"),
            (0, Some(0), "a BSP without a bitmap"),
        ] {
            assert_eq!(key(&cubes, bsp, image), Some(cube(9).key), "{why}");
        }
        let halo4 = LevelCubes { default: None, ..cubes };
        assert_eq!(key(&halo4, 2, Some(0)), Some(cube(1).key));
        assert_eq!(key(&halo4, 2, Some(2)), None, "the material's own binding stays");
    }

    /// A page's list keeps the numbers of the bitmap, and never holds one cube
    /// alone, which would answer for rows without a number too.
    #[test]
    fn a_page_lists_the_cubes_by_their_number() {
        let image = |value| LevelCube { texture: cube(value), choice: CubeChoice { size: 128, sharpness: 0 } };
        let cubes = LevelCubes { bsps: vec![(2, Box::new([None, Some(image(1))])), (3, Box::new([Some(image(4))]))], default: Some(cube(9)) };
        let listed = |cubes: &LevelCubes, bsp, role: ExternTexture| -> Vec<_> {
            cubes.pictures(bsp).into_iter().filter(|(of, _)| *of == role).map(|(_, texture)| texture.key).collect()
        };
        for role in [ExternTexture::DynamicCube0, ExternTexture::DynamicCube1] {
            assert_eq!(listed(&cubes, 2, role), [cube(9).key, cube(1).key, cube(9).key]);
            assert_eq!(listed(&cubes, 3, role), [cube(4).key, cube(9).key]);
            assert_eq!(listed(&cubes, 0, role), [cube(9).key], "a BSP without a bitmap");
        }
        assert_eq!([Some(0), Some(1), Some(2), None].map(|image| cubes.number(2, image)), [None, Some(1), None, None]);
        assert_eq!([Some(0), Some(1), Some(2), None].map(|image| cubes.material_number(2, image)), [Some(2), Some(1), Some(2), Some(2)]);
        let halo4 = LevelCubes { default: None, ..cubes };
        assert_eq!(halo4.material_number(2, None), None);
        assert_eq!(listed(&halo4, 3, ExternTexture::DynamicCube0).len(), 2);
        assert!(halo4.pictures(0).is_empty(), "nothing takes the place of the material's own cube");
    }
}
