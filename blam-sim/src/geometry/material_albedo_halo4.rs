//! Halo 4's surface albedo for the geometry sampler:
//! `sample_diffuse_textures` over a material's postprocess textures (Sapien
//! M `0x14059A960`, read in disassembly; X `0x8338E4E8` for the names).
//!
//! A loose kit material's `postprocess definition` is empty: the game builds
//! it when the material loads (`c_material::postprocess`, M `0x140BFA920`,
//! decompiled). The parts the albedo reads are rebuilt here:
//!
//! - the material shader's parameters, by type (0, the bitmaps, first) and
//!   then in block order, each overridden by the material's parameter of
//!   the same name;
//! - a bitmap parameter adds a texture. Its bitmap is the chosen parameter's
//!   `bitmap`; else the one its `bitmap path` names (as written, then
//!   without extensions, then `shaders\default_bitmaps\bitmaps\<file>`, M
//!   `0x140C973E0`); else the shader parameter's path the same way; else
//!   `shaders\default_bitmaps\bitmaps\color_white`. Its transform constant
//!   index is the shader parameter's `register index` & 31. A shader
//!   parameter whose `register set` is 4 or more takes index
//!   `(index − 9) & 31` and stores nothing. Otherwise, when the index is
//!   below 12, constant `index` (the block grown with zeros) gets the
//!   material parameter's `real, vector` when it has no function parameters
//!   and both `real` and `vector.i` are at least 1e-4 in size, else the
//!   shader parameter's. The texture's name sets its runtime property
//!   through the table at M `0x1427568C0` (`color_map` 0, `blend_map` 2,
//!   `layer0..2_coMap` 4..6, …; case-insensitive);
//! - the layer blend mode (M `0x140BFA4E0`): 0; a parameter named
//!   `blend_map` makes it 2 (layered); then one named `r_color` while it is
//!   2 makes it 1 (blended).
//!
//! Sampling a property (M `0x140BFBDB0`): its texture's constant
//! (`(1, 1, 0, 0)` past the block's end) scales then offsets the texture
//! coordinate. Image 0, mip 0 is point sampled (M `0x14053DC70`: texel
//! `floor(size·uv)`, wrapped), then its curve applied to the color (1 xRGB:
//! the largest of the four pieces `(c − a)/b`; 2 gamma 2.0: `c·|c|`; 5
//! sRGB; else as stored).
//!
//! The albedo: with a `blend_map` sample, blended mode sums layers 4–6 ×
//! the blend's r, g, b; otherwise layer 4, then layers 5–7 laid over it by
//! the blend's r, g, b. Without one, `color_map` (white when it has none).
//! Not a `material` (or no material): black. So of a material's textures only
//! these few are read: the blend and its layers, or the color map.

// Channels and layers are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use blam_tags::bitmap::{BitmapCurve, BitmapHeader};
use blam_tags::{TagKey, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::geometry::geometry_sampling::StoredTexels;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::Tags;

/// Runtime properties the albedo reads: the color map, the blend map and the
/// first of the layers.
const COLOR_MAP: usize = 0;
const BLEND_MAP: usize = 2;
const LAYER_0: usize = 4;

/// The runtime property of a texture name (M `0x1427568C0`).
pub fn runtime_property(name: &str) -> Option<usize> {
    const TABLE: [(&str, usize); 16] = [
        ("color_map", 0),
        ("normal_map", 1),
        ("blend_map", 2),
        ("alpha_map", 3),
        ("layer0_coMap", 4),
        ("r_color", 4),
        ("layer1_coMap", 5),
        ("g_color", 5),
        ("layer2_coMap", 6),
        ("b_color", 6),
        ("layer0_nmMap", 8),
        ("r_normal", 8),
        ("layer1_nmMap", 9),
        ("g_normal", 9),
        ("layer2_nmMap", 10),
        ("b_normal", 10),
    ];
    TABLE.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|&(_, p)| p)
}

/// A bitmap's `curve` applied to a color channel (M `0x14053E649`).
pub fn apply_curve(curve: BitmapCurve, c: f32) -> f32 {
    match curve {
        BitmapCurve::XrgbGamma2 => {
            let a = (c - 0.0) / 4.000_039;
            let b = (c - 0.124_994_12) / 2.000_031_5;
            let d = (c - 0.250_003_5) / 1.000_015_7;
            let e = (c - 0.499_992_16) / 0.500_007_8;
            a.max(b).max(d).max(e)
        }
        BitmapCurve::Gamma2 => c * c.abs(),
        BitmapCurve::Srgb => {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        BitmapCurve::Unknown | BitmapCurve::Linear | BitmapCurve::OffsetLog => c,
    }
}

/// One postprocess texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbedoTexture {
    /// Index into [`Halo4AlbedoSet::textures`]. `None`: the albedo does not
    /// read this property, or the bitmap would not read.
    pub texels: Option<usize>,
    pub constant: usize,
}

/// What `sample_diffuse_textures` reads of one material.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4MaterialAlbedo {
    pub layer_blend_mode: u8,
    /// Per runtime property (12), its texture.
    pub properties: [Option<AlbedoTexture>; 12],
    /// The texture constants block.
    pub constants: Vec<[f32; 4]>,
}

/// The albedo inputs of the active BSPs' materials.
#[derive(Debug, Clone, Default)]
pub struct Halo4AlbedoSet {
    /// Per BSP, per structure material (`None`: not a material, or it
    /// would not read).
    pub bsps: Vec<(BspIndex, Vec<Option<Halo4MaterialAlbedo>>)>,
    /// The largest level of the bitmaps' image 0, and its curve.
    pub textures: Vec<(StoredTexels, BitmapCurve)>,
}

struct Parameter<'a> {
    name: &'a str,
    kind: i64,
    bitmap: Option<&'a str>,
    bitmap_path: &'a str,
    transform: [f32; 4],
    has_functions: bool,
    register_index: u8,
    register_set: i64,
}

fn parameters<'a>(root: &TagStruct<'a>) -> Vec<Parameter<'a>> {
    let read = |e: TagStruct<'a>| {
        let v = e.read_vec3("vector");
        Parameter {
            name: e.string_id("parameter name"),
            kind: e.field("parameter type").and_then(|f| f.enum_index()).unwrap_or(-1),
            bitmap: e.reference("bitmap").map(|bitmap| bitmap.name),
            bitmap_path: e.string_id("bitmap path"),
            transform: [e.real("real"), v.i, v.j, v.k],
            has_functions: e.field("function parameters").and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty()),
            register_index: e.int("register index") as u8,
            register_set: e.field("register set").and_then(|f| f.enum_index()).unwrap_or(0),
        }
    };
    root.elements("material parameters").into_iter().map(read).collect()
}

fn is_bitmap(tags: &Tags, path: &str) -> bool {
    !path.is_empty() && tags.exists((b"bitm", path))
}

/// `bitmap path` to a bitmap tag (M `0x140C973E0`): as written, then with
/// its extensions cut, then the file name under the default bitmaps.
fn bitmap_from_path(tags: &Tags, path: &str) -> Option<String> {
    let cut = |path: &str| path.split('.').next().unwrap_or_default().to_owned();
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let tries = [path.to_owned(), cut(path), cut(&format!("shaders\\default_bitmaps\\bitmaps\\{file}"))];
    tries.into_iter().find(|path| is_bitmap(tags, path))
}

/// The bitmap a texture parameter of the shader binds. `chosen`: the
/// material's own parameter of that name, else the shader's.
fn bitmap_of(tags: &Tags, chosen: &Parameter<'_>, shader: &Parameter<'_>) -> String {
    let own = chosen.bitmap.filter(|bitmap| is_bitmap(tags, bitmap)).map(str::to_owned);
    own.or_else(|| bitmap_from_path(tags, chosen.bitmap_path))
        .or_else(|| bitmap_from_path(tags, shader.bitmap_path))
        .unwrap_or_else(|| "shaders\\default_bitmaps\\bitmaps\\color_white".to_owned())
}

/// The textures of a level's materials, each loaded once.
struct Textures<'a> {
    tags: &'a Tags,
    loaded: Vec<(StoredTexels, BitmapCurve)>,
    /// A bitmap's place in `loaded`, `None` for one that would not read.
    places: HashMap<TagKey, Option<usize>>,
}

impl Textures<'_> {
    fn place(&mut self, bitmap: &str) -> Option<usize> {
        let bitmap = self.tags.noted(self.tags.key((b"bitm", bitmap)))?;
        if let Some(&place) = self.places.get(&bitmap) {
            return place;
        }
        let place = self.load(&bitmap).map(|texture| {
            self.loaded.push(texture);
            self.loaded.len() - 1
        });
        self.places.insert(bitmap, place);
        place
    }

    fn load(&self, bitmap: &TagKey) -> Option<(StoredTexels, BitmapCurve)> {
        let header = self.tags.noted(self.tags.runtime::<BitmapHeader>(bitmap, &()))?;
        let level = header.levels(0).into_iter().next()?;
        Some((StoredTexels::load_level(self.tags, bitmap, &level)?, level.curve))
    }
}

/// A material's postprocess, as far as the albedo reads it. `None` when the
/// reference is not a `material` or does not read.
fn material_albedo_load(tags: &Tags, material: &TagKey, textures: &mut Textures<'_>) -> Option<Halo4MaterialAlbedo> {
    if material.group != u32::from_be_bytes(*b"mat ") {
        return None;
    }
    let material = tags.noted(tags.tag(material))?;
    let own = parameters(&material.root());
    let shader = tags.noted(tags.tag(material.root().reference("material shader")?))?;
    let shader = parameters(&shader.root());

    let mut out = Halo4MaterialAlbedo::default();
    let mut bitmaps: [Option<String>; 12] = Default::default();
    for kind in 0..5 {
        for sp in shader.iter().filter(|s| s.kind == kind) {
            let chosen = own.iter().find(|m| m.name == sp.name).unwrap_or(sp);
            if kind == 0 {
                let mut constant = usize::from(sp.register_index & 31);
                if sp.register_set >= 4 {
                    constant = constant.wrapping_sub(9) & 31;
                } else if constant < 12 {
                    if constant >= out.constants.len() {
                        out.constants.resize(constant + 1, [0.0; 4]);
                    }
                    let t = &chosen.transform;
                    out.constants[constant] = if chosen.has_functions || t[0].abs() < 1e-4 || t[1].abs() < 1e-4 { sp.transform } else { *t };
                }
                if let Some(property) = runtime_property(sp.name) {
                    out.properties[property] = Some(AlbedoTexture { texels: None, constant });
                    bitmaps[property] = Some(bitmap_of(tags, chosen, sp));
                }
            }
            // `UpdateRelatedPostprocessProperties`: the layer blend mode.
            if out.layer_blend_mode == 0 {
                if sp.name == "blend_map" {
                    out.layer_blend_mode = 2;
                }
            } else if out.layer_blend_mode == 2 && sp.name.eq_ignore_ascii_case("r_color") {
                out.layer_blend_mode = 1;
            }
        }
    }
    let mut load = |property: usize| {
        let place = bitmaps[property].as_deref().and_then(|bitmap| textures.place(bitmap));
        if let Some(texture) = &mut out.properties[property] {
            texture.texels = place;
        }
        place.is_some()
    };
    if load(BLEND_MAP) {
        for layer in LAYER_0..=LAYER_0 + 3 {
            load(layer);
        }
    } else {
        load(COLOR_MAP);
    }
    Some(out)
}

/// Every active BSP's materials.
pub fn halo4_albedo_load(tags: &Tags, level: &Level) -> Halo4AlbedoSet {
    let mut textures = Textures { tags, loaded: Vec::new(), places: HashMap::new() };
    let mut materials: HashMap<TagKey, Option<Halo4MaterialAlbedo>> = HashMap::new();
    let mut albedo = |material: &TagReference| {
        let material = tags.noted(tags.key(material))?;
        if let Some(albedo) = materials.get(&material) {
            return albedo.clone();
        }
        let albedo = material_albedo_load(tags, &material, &mut textures);
        materials.insert(material, albedo.clone());
        albedo
    };
    let bsps = level.bsps.iter().map(|bsp| (bsp.index, bsp.structure.materials.iter().map(&mut albedo).collect())).collect();
    Halo4AlbedoSet { bsps, textures: textures.loaded }
}

impl Halo4AlbedoSet {
    pub fn material(&self, bsp: BspIndex, material: u16) -> Option<&Halo4MaterialAlbedo> {
        self.bsps.iter().find(|(b, _)| *b == bsp)?.1.get(usize::from(material))?.as_ref()
    }

    /// `s_material_postprocess_definition::sample_texture`: property
    /// `prop`'s texel at `uv` as `[r, g, b, a]`, the curve applied to the
    /// color.
    pub fn sample_texture(&self, m: &Halo4MaterialAlbedo, prop: usize, uv: [f32; 2]) -> Option<[f32; 4]> {
        let t = m.properties.get(prop).copied().flatten()?;
        let (texels, curve) = self.textures.get(t.texels?)?;
        let k = m.constants.get(t.constant).copied().unwrap_or([1.0, 1.0, 0.0, 0.0]);
        let uv = [k[0] * uv[0] + k[2], k[1] * uv[1] + k[3]];
        let c = texels.texel_at(0, uv, true)?;
        Some([apply_curve(*curve, c[0]), apply_curve(*curve, c[1]), apply_curve(*curve, c[2]), c[3]])
    }

    /// `sample_diffuse_textures` for a hit on structure material `material`
    /// of BSP `bsp` at texture coordinate `uv`.
    pub fn albedo(&self, bsp: BspIndex, material: Option<u16>, uv: [f32; 2]) -> [f32; 3] {
        let Some(m) = material.and_then(|i| self.material(bsp, i)) else { return [0.0; 3] };
        let rgb = |c: [f32; 4]| [c[0], c[1], c[2]];
        match self.sample_texture(m, BLEND_MAP, uv) {
            Some(blend) if m.layer_blend_mode == 1 => {
                let mut sum = [0.0f32; 3];
                for i in 0..3 {
                    if let Some(c) = self.sample_texture(m, LAYER_0 + i, uv) {
                        for k in 0..3 {
                            sum[k] += c[k] * blend[i];
                        }
                    }
                }
                sum
            }
            Some(blend) => {
                let mut acc = self.sample_texture(m, LAYER_0, uv).map_or([0.0; 3], rgb);
                for i in 0..3 {
                    if let Some(c) = self.sample_texture(m, LAYER_0 + 1 + i, uv) {
                        let w = blend[i];
                        for k in 0..3 {
                            acc[k] = c[k] * w + acc[k] * (1.0 - w);
                        }
                    }
                }
                acc
            }
            None => self.sample_texture(m, COLOR_MAP, uv).map_or([1.0; 3], rgb),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves() {
        assert_eq!(apply_curve(BitmapCurve::Linear, 0.5), 0.5);
        assert_eq!(apply_curve(BitmapCurve::Gamma2, 0.5), 0.25);
        assert!((apply_curve(BitmapCurve::Srgb, 0.5) - 0.214_041).abs() < 1e-5);
        // xRGB: the steepest piece wins near 1.
        assert!((apply_curve(BitmapCurve::XrgbGamma2, 1.0) - 1.0).abs() < 1e-3);
        assert!(apply_curve(BitmapCurve::XrgbGamma2, 0.1) < 0.1);
    }

    #[test]
    fn property_table_is_case_insensitive() {
        assert_eq!(runtime_property("color_map"), Some(0));
        assert_eq!(runtime_property("Layer1_CoMap"), Some(5));
        assert_eq!(runtime_property("specular_map"), None);
    }
}
