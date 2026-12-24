//! The library every cheap particle runs by: its types, its maps and the
//! picture they are drawn with.

use super::{COLLISION, COLOR0, FADE, PHYSICS, RENDER};
use crate::bitmaps::bitmap_images::TexelReader;
use crate::effects::tag_image::TagImage;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::bitmap::BitmapHeader;
use blam_tags::render_method::BitmapAddressMode;
use blam_tags::{TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// A map the cheap particle shaders fetch texels of: -1 to 1 for a signed
/// format (`q8w8v8u8`), 0 to 1 otherwise, in the decoder's r, g, b, a
/// [inferred: the standard D3D swizzle]. A form of the `bitmap` it is read
/// from, for most emitters name the same two.
#[derive(Debug, Clone, PartialEq)]
pub struct CheapTexels {
    pub width: usize,
    pub height: usize,
    pub texels: Vec<[f32; 4]>,
}

impl RuntimeTag for CheapTexels {
    type Params = ();
    /// It asks for the bitmap's header.
    const LAYER: u8 = layer::LEAF + 1;

    /// The top level of the bitmap's first image.
    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let header = cx.runtime::<BitmapHeader>(cx.key(), &())?;
        let map = TexelReader::load(cx, &header, 0, 0)?;
        let [width, height] = map.size();
        let at = |texel: u32, size: u32| (texel as f32 + 0.5) / size as f32;
        let texels = (0..height)
            .flat_map(|y| (0..width).map(move |x| [x, y]))
            .map(|[x, y]| map.texel([at(x, width), at(y, height)], [BitmapAddressMode::Clamp; 2]))
            .collect();
        Ok(Self { width: width as usize, height: height as usize, texels })
    }

    fn heap_bytes(&self) -> usize {
        self.texels.capacity() * size_of::<[f32; 4]>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl CheapTexels {
    /// `generate_random`: a point sample at `index · transform.xy +
    /// transform.zw`, wrapped (sampler address mode 0).
    pub fn generate(&self, index: f32, transform: [f32; 4]) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        let (u, v) = (
            index * transform[0] + transform[2],
            index * transform[1] + transform[3],
        );
        let column =
            ((u * self.width as f32).floor() as i64).rem_euclid(self.width as i64) as usize;
        let row = ((v * self.height as f32).floor() as i64).rem_euclid(self.height as i64) as usize;
        self.texels
            .get(row * self.width + column)
            .copied()
            .unwrap_or([0.0; 4])
    }
}

/// A `cheap_particle_type_library` type, as its tag has it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct CheapTypeTag {
    drag: f32,
    gravity: f32,
    turbulence: f32,
    depth_range: f32,
    elasticity: f32,
    death: f32,
    /// `change type`.
    change: Option<usize>,
    /// `orientation` `velocity`, else `screen facing`.
    velocity_facing: bool,
    /// `color0`'s red, green, blue and alpha.
    color: [f32; 4],
    intensity: f32,
    fade_start: f32,
    /// `size`'s bounds; Reach never reads the lower.
    size: [f32; 2],
    /// Halo 4's: the `turbulence type` it takes.
    turbulence_type: Option<usize>,
    stretch: f32,
    texture: Option<usize>,
    y_scale: f32,
}

impl CheapTypeTag {
    fn read(element: TagStruct<'_>) -> Self {
        Self {
            drag: element.real("drag"),
            gravity: element.real("gravity"),
            turbulence: element.real("turbulence"),
            depth_range: element.real("depth_range"),
            elasticity: element.real("elasticity"),
            death: element.real("death"),
            change: element.index("change type"),
            velocity_facing: element.option("orientation") == "velocity",
            color: element.argb("color0"),
            intensity: element.real("intensity0"),
            fade_start: element.real("fade start"),
            size: element.bounds("size"),
            turbulence_type: element.index("turbulence type"),
            stretch: element.real("motion blur stretch"),
            texture: element.index("texture"),
            y_scale: element.real("texture y scale"),
        }
    }

    /// `type-library-compile` (tool 0x1403C60C0): the type's five rows of
    /// the type texture, as type `own` of a library with `textures` maps.
    /// No change of type is a change to itself, a texture out of range is
    /// the first, and a screen-facing type's y scale is negated.
    ///
    /// Halo 4's (`halo4`) are laid out as its shaders read them
    /// (`cheap_particles_update.fx`, `cheap_particles_render.fx`): the
    /// turbulence type's place in an array of `k_maxTypes` in `PHYSICS.w`,
    /// the depth range in `COLLISION.x`, and `size`'s bounds and the fade in
    /// row 3. No Halo 4 tool was at hand; the kit's shipped type texture
    /// agrees.
    fn compiled(&self, own: usize, textures: usize, per_type: bool) -> CheapType {
        let texture = self.texture.filter(|texture| *texture < textures).unwrap_or(0);
        let change = self.change.unwrap_or(own) as f32;
        let fade = (1.0 - self.fade_start).clamp(1e-4, 1.0).recip();
        let facing = if self.velocity_facing { 1.0 } else { -1.0 };
        let [red, green, blue, alpha] = self.color;
        let intensity = self.intensity;
        let mut rows = [[0.0; 4]; 5];
        rows[COLOR0] = [red * intensity, green * intensity, blue * intensity, alpha];
        let place = (texture as f32 + 0.5) / textures.max(1) as f32;
        rows[RENDER] = [place, self.size[1], self.stretch, facing * self.y_scale];
        if !per_type {
            rows[PHYSICS] = [self.drag, self.gravity, self.turbulence, self.depth_range];
            rows[COLLISION] = [0.0, self.elasticity, self.death, change];
            rows[FADE] = [0.0, 0.0, 0.0, fade];
            return CheapType { rows, texture };
        }
        let turbulence = self.turbulence_type.unwrap_or(0).min(MOST_TURBULENCE_TYPES - 1);
        let array = (turbulence as f32 + 0.5) / MOST_TURBULENCE_TYPES as f32;
        rows[PHYSICS] = [self.drag, self.gravity, self.turbulence, array];
        rows[COLLISION] = [self.depth_range, self.elasticity, self.death, change];
        rows[FADE] = [self.size[0], self.size[1], 0.0, fade];
        CheapType { rows, texture }
    }
}

/// A type as the shaders read it: its rows of `global_type_texture`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheapType {
    pub rows: [[f32; 4]; 5],
    /// The render texture's layer. The shaders take `RENDER.x · count − 0.5`
    /// through `vs_array_texture_parameters`, whose values were not read
    /// [inferred: the layer `RENDER.x` was baked from].
    pub texture: usize,
}

/// `CheapParticleTurbulenceType::k_maxTypes`, the layers of Halo 4's
/// turbulence array.
pub const MOST_TURBULENCE_TYPES: usize = 8;

/// Halo 4's `cheap_particles_update.fx`: the turbulence type's array layer,
/// `PHYSICS.w · layers − 0.5`, and its transform, `(int)(4 · PHYSICS.w)`.
/// The two agree only for type 0; past it the transform is another type's
/// (type 1 and 3 take 0 and 1), as the game has it.
pub fn turbulence_of(place: f32) -> (usize, usize) {
    let layer = (place * MOST_TURBULENCE_TYPES as f32 - 0.5)
        .round()
        .max(0.0) as usize;
    (layer, (4.0 * place).max(0.0) as usize)
}

/// A kind of turbulence: the map its push is read from, and `turb du dt`,
/// `turb dv dt`, `turb du dp` and `turb dv dp`.
#[derive(Debug, PartialEq)]
pub struct CheapTurbulence {
    pub texels: Arc<CheapTexels>,
    pub rates: [f32; 4],
    /// Halo 4's push spans -1 to 1 of what the map holds
    /// (`GenerateRandomInRange(…, -1, 1)`); Reach's is the map's own.
    pub centered: bool,
}

impl CheapTurbulence {
    fn read(cx: &BuildContext<'_>, holder: TagStruct<'_>, centered: bool) -> Result<Self, TagLoadError> {
        Ok(Self {
            texels: read_map(cx, holder, "turbulence")?,
            rates: ["turb du dt", "turb dv dt", "turb du dp", "turb dv dp"].map(|name| holder.real(name)),
            centered,
        })
    }

    /// The push at ring slot `index`, by `transform`.
    pub fn push(&self, index: usize, transform: [f32; 4]) -> [f32; 4] {
        let sample = self.texels.generate(index as f32, transform);
        if self.centered {
            sample.map(|value| value * 2.0 - 1.0)
        } else {
            sample
        }
    }
}

/// The map `holder` names in `field`, which nothing runs without.
fn read_map(cx: &BuildContext<'_>, holder: TagStruct<'_>, field: &str) -> Result<Arc<CheapTexels>, TagLoadError> {
    cx.runtime(holder.reference(field).ok_or(TagLoadError::NoReference)?, &())
}

/// A `cheap_particle_type_library`, with the maps the shaders bind from it.
/// The game updates, spawns and draws every cheap particle by the one
/// `rasterizer_globals` names (`Cheap Particle Type Library`, the globals'
/// `+96`; `shader_setup_type_library`, the 360's 0x82DB2B50), whatever
/// library an emitter names ([`Self::global`]).
#[derive(Debug, PartialEq)]
pub struct CheapLibrary {
    pub names: Vec<String>,
    pub types: Vec<CheapType>,
    pub random: Arc<CheapTexels>,
    /// Reach's one turbulence; Halo 4's `turbulence types`.
    pub turbulence: Vec<CheapTurbulence>,
    /// `render_texture`, `globals\global_render_texture` in the kits: the array
    /// the pixel shader takes a type's layer of.
    pub render: Option<TagImage>,
    /// Halo 4's: per-type turbulence, its own rows, sizes and exposure.
    pub turbulence_per_type: bool,
    /// What a packed type adds back to index the types: 128 for Halo 4's,
    /// whose signed byte holds the type less 128, none for Reach's.
    pub type_offset: i32,
}

impl RuntimeTag for CheapLibrary {
    type Params = ();
    /// It asks for its maps.
    const LAYER: u8 = layer::LEAF + 2;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let rules = cx.rules().particles;
        let per_type = rules.cheap_turbulence_types;
        let textures = root.elements("textures").len();
        let types = root.elements("types");
        // Halo 4 binds `turbulenceTexture`, an array the tool builds from
        // these; the kit's is stale (8 layers for 4 types, none matching),
        // so each type's own map stands in [inferred].
        let turbulence = if per_type {
            let kinds = root.elements("turbulence types");
            kinds.iter().map(|kind| CheapTurbulence::read(cx, *kind, true)).collect::<Result<_, _>>()?
        } else {
            vec![CheapTurbulence::read(cx, root, false)?]
        };
        Ok(Self {
            names: types.iter().map(|element| element.string_id("name").to_owned()).collect(),
            types: types.iter().enumerate().map(|(at, element)| CheapTypeTag::read(*element).compiled(at, textures, per_type)).collect(),
            random: read_map(cx, root, "random")?,
            turbulence,
            render: root.reference("render_texture").map(|bitmap| TagImage {
                bitmap: TagReference { group: Some(bitmap.group), path: bitmap.name.to_owned() },
                image: 0,
            }),
            turbulence_per_type: per_type,
            type_offset: rules.cheap_type_offset,
        })
    }

    fn heap_bytes(&self) -> usize {
        self.names.iter().map(|name| size_of::<String>() + name.capacity()).sum::<usize>()
            + self.types.capacity() * size_of::<CheapType>()
            + self.turbulence.capacity() * size_of::<CheapTurbulence>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl CheapLibrary {
    /// The library `rasterizer_globals` names.
    pub fn global(tags: &Tags) -> Option<Arc<Self>> {
        let globals = tags.noted(tags.tag((b"rasg", "globals\\rasterizer_globals")))?;
        let library = globals.root().reference("Cheap Particle Type Library")?;
        tags.noted(tags.runtime(library, &()))
    }

    /// The type a packed type byte (or a spawn's sum of steps) stands for,
    /// or none below the first.
    pub fn type_index(&self, packed: i32) -> Option<usize> {
        usize::try_from(packed + self.type_offset).ok()
    }

    /// Row `row` of type `kind`. The texture is 256 types wide, and a type
    /// past the library's reads nothing.
    pub fn row(&self, kind: usize, row: usize) -> [f32; 4] {
        self.types
            .get(kind)
            .map_or([0.0; 4], |found| found.rows[row])
    }
}

#[cfg(test)]
#[path = "cheap_particle_type_library_tests.rs"]
mod tests;
