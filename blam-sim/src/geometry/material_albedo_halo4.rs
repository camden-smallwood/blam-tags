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
//! `floor(size·uv)`, wrapped), then its curve applied to the colour (1 xRGB:
//! the largest of the four pieces `(c − a)/b`; 2 gamma 2.0: `c·|c|`; 5
//! sRGB; else as stored).
//!
//! The albedo: with a `blend_map` sample, blended mode sums layers 4–6 ×
//! the blend's r, g, b; otherwise layer 4, then layers 5–7 laid over it by
//! the blend's r, g, b. Without one, `color_map` (white when it has none).
//! Not a `material` (or no material): black.

// Channels and layers are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use blam_tags::TagStruct;

use crate::geometry::geometry_sampling::{StoredTexels, read_tag};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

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

/// A bitmap's `curve` applied to a colour channel (M `0x14053E649`).
pub fn apply_curve(curve: u8, c: f32) -> f32 {
    match curve {
        1 => {
            let a = (c - 0.0) / 4.000_039;
            let b = (c - 0.124_994_12) / 2.000_031_5;
            let d = (c - 0.250_003_5) / 1.000_015_7;
            let e = (c - 0.499_992_16) / 0.500_007_8;
            a.max(b).max(d).max(e)
        }
        2 => c * c.abs(),
        5 => {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        _ => c,
    }
}

/// One postprocess texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbedoTexture {
    /// Index into [`Halo4AlbedoSet::textures`] (`None`: the bitmap would
    /// not read).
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
    /// Decoded bitmaps and their image 0's curve.
    pub textures: Vec<(StoredTexels, u8)>,
    pub warnings: Vec<String>,
}

struct Parameter {
    name: String,
    kind: i64,
    bitmap: Option<TagReference>,
    bitmap_path: Option<String>,
    transform: [f32; 4],
    functions: usize,
    register_index: u8,
    register_set: i64,
}

fn parameters(root: &TagStruct<'_>) -> Vec<Parameter> {
    let Some(block) = root.field("material parameters").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|e| {
            let v = e.read_vec3("vector");
            Parameter {
                name: e.read_string_id("parameter name").unwrap_or_default(),
                kind: e.field("parameter type").and_then(|f| f.enum_index()).unwrap_or(-1),
                bitmap: tag_ref_field(&e, "bitmap").filter(|r| !r.path.is_empty()),
                bitmap_path: e.read_string_id("bitmap path"),
                transform: [e.read_real("real").unwrap_or(0.0), v.i, v.j, v.k],
                functions: e.field("function parameters").and_then(|f| f.as_block()).map_or(0, |b| b.len()),
                register_index: e.read_int_any("register index").unwrap_or(0) as u8,
                register_set: e.field("register set").and_then(|f| f.enum_index()).unwrap_or(0),
            }
        })
        .collect()
}

/// `bitmap path` to a bitmap tag (M `0x140C973E0`): as written, then with
/// its extensions cut, then the file name under the default bitmaps.
fn bitmap_from_path(p: &BackendTags, path: &str) -> Option<TagReference> {
    let exists = |p: &BackendTags, path: &str| p.read_tag_shared("bitmap", path).is_ok();
    let cut = |s: &str| -> String {
        let mut s = s.to_string();
        while let Some(i) = s.rfind('.') {
            s.truncate(i);
        }
        s
    };
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let tries = [path.to_string(), cut(path), cut(&format!("shaders\\default_bitmaps\\bitmaps\\{file}"))];
    tries.into_iter().find(|t| !t.is_empty() && exists(p, t)).map(|path| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path })
}

/// A material's postprocess, as far as the albedo reads it. `None` when the
/// reference is not a `material` or does not read.
pub fn material_albedo_load(
    p: &BackendTags,
    material: &TagReference,
    textures: &mut Vec<(StoredTexels, u8)>,
    texture_index: &mut HashMap<String, Option<usize>>,
    warnings: &mut Vec<String>,
) -> Option<Halo4MaterialAlbedo> {
    if material.group != Some(u32::from_be_bytes(*b"mat ")) {
        return None;
    }
    let tag = read_tag(p, material, warnings)?;
    let root = tag.root();
    let own = parameters(&root);
    let shader_ref = tag_ref_field(&root, "material shader")?;
    drop(tag);
    let shader_tag = read_tag(p, &shader_ref, warnings)?;
    let shader = parameters(&shader_tag.root());
    drop(shader_tag);

    let mut out = Halo4MaterialAlbedo::default();
    for kind in 0..5 {
        for sp in shader.iter().filter(|s| s.kind == kind) {
            let mp = own.iter().find(|m| m.name == sp.name);
            let chosen = mp.unwrap_or(sp);
            if kind == 0 {
                let bitmap = chosen
                    .bitmap
                    .clone()
                    .filter(|r| p.read_tag_shared("bitmap", &r.path).is_ok())
                    .or_else(|| chosen.bitmap_path.as_deref().and_then(|b| bitmap_from_path(p, b)))
                    .or_else(|| sp.bitmap_path.as_deref().and_then(|b| bitmap_from_path(p, b)))
                    .unwrap_or_else(|| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "shaders\\default_bitmaps\\bitmaps\\color_white".into() });
                let mut constant = usize::from(sp.register_index & 31);
                if sp.register_set >= 4 {
                    constant = constant.wrapping_sub(9) & 31;
                } else if constant < 12 {
                    if constant >= out.constants.len() {
                        out.constants.resize(constant + 1, [0.0; 4]);
                    }
                    let t = &chosen.transform;
                    out.constants[constant] = if chosen.functions > 0 || t[0].abs() < 1e-4 || t[1].abs() < 1e-4 { sp.transform } else { *t };
                }
                let key = bitmap.path.to_ascii_lowercase();
                let texels = *texture_index.entry(key).or_insert_with(|| {
                    let t = read_tag(p, &bitmap, warnings)?;
                    let curve = t
                        .root()
                        .field("bitmaps")
                        .and_then(|f| f.as_block())
                        .and_then(|b| b.element(0))
                        .and_then(|e| e.field("curve").and_then(|f| f.enum_index()))
                        .unwrap_or(0) as u8;
                    let s = StoredTexels::from_tag(&t, 0)?;
                    textures.push((s, curve));
                    Some(textures.len() - 1)
                });
                if let Some(prop) = runtime_property(&sp.name) {
                    out.properties[prop] = Some(AlbedoTexture { texels, constant });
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
    Some(out)
}

/// Every active BSP's materials.
pub fn halo4_albedo_load(p: &BackendTags, level: &Level) -> Halo4AlbedoSet {
    let mut out = Halo4AlbedoSet::default();
    let mut index: HashMap<String, Option<usize>> = HashMap::new();
    let mut cache: HashMap<String, Option<Halo4MaterialAlbedo>> = HashMap::new();
    for b in &level.bsps {
        let mut list = Vec::with_capacity(b.structure.materials.len());
        for m in &b.structure.materials {
            let key = format!("{}:{}", crate::tag_files::reference_group_name(m), m.path.to_ascii_lowercase());
            let a = match cache.get(&key) {
                Some(a) => a.clone(),
                None => {
                    let a = material_albedo_load(p, m, &mut out.textures, &mut index, &mut out.warnings);
                    cache.insert(key, a.clone());
                    a
                }
            };
            list.push(a);
        }
        out.bsps.push((b.index, list));
    }
    out
}

impl Halo4AlbedoSet {
    pub fn material(&self, bsp: BspIndex, material: u16) -> Option<&Halo4MaterialAlbedo> {
        self.bsps.iter().find(|(b, _)| *b == bsp)?.1.get(usize::from(material))?.as_ref()
    }

    /// `s_material_postprocess_definition::sample_texture`: property
    /// `prop`'s texel at `uv` as `[r, g, b, a]`, the curve applied to the
    /// colour.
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
        match self.sample_texture(m, 2, uv) {
            Some(blend) if m.layer_blend_mode == 1 => {
                let mut sum = [0.0f32; 3];
                for i in 0..3 {
                    if let Some(c) = self.sample_texture(m, 4 + i, uv) {
                        for k in 0..3 {
                            sum[k] += c[k] * blend[i];
                        }
                    }
                }
                sum
            }
            Some(blend) => {
                let mut acc = self.sample_texture(m, 4, uv).map_or([0.0; 3], rgb);
                for i in 0..3 {
                    if let Some(c) = self.sample_texture(m, 5 + i, uv) {
                        let w = blend[i];
                        for k in 0..3 {
                            acc[k] = c[k] * w + acc[k] * (1.0 - w);
                        }
                    }
                }
                acc
            }
            None => self.sample_texture(m, 0, uv).map_or([1.0; 3], rgb),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves() {
        assert_eq!(apply_curve(3, 0.5), 0.5);
        assert_eq!(apply_curve(2, 0.5), 0.25);
        assert!((apply_curve(5, 0.5) - 0.214_041).abs() < 1e-5);
        // xRGB: the steepest piece wins near 1.
        assert!((apply_curve(1, 1.0) - 1.0).abs() < 1e-3);
        assert!(apply_curve(1, 0.1) < 0.1);
    }

    #[test]
    fn property_table_is_case_insensitive() {
        assert_eq!(runtime_property("color_map"), Some(0));
        assert_eq!(runtime_property("Layer1_CoMap"), Some(5));
        assert_eq!(runtime_property("specular_map"), None);
    }
}
