//! Reading a Halo 2 decorator set, its shaders' sprite plates too, and
//! finishing it as its load step does.

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags_definitions::runtime::TagReference;

use super::{Class, ClassKind, FADE_RATES, Halo2Set, Permutation, Plate, RawVertex, Sprite};
use crate::decorators::decorators_halo2::placement::{Record, lighting_terms};
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

impl RuntimeTag for Halo2Set {
    type Params = ();
    const LAYER: u8 = layer::GEOMETRY;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let file = format!("{}.decorator_set", cx.key().name);
        let tag = cx.own()?;
        let root = tag.root();
        let classes: Vec<Class> = root.elements("classes").iter().map(|element| read_class(element, &file, cx)).collect();
        if classes.iter().all(|class| class.permutations.is_empty()) {
            return Err(TagLoadError::NotUsable { file, why: "it has no permutations".into() });
        }
        let shader_elements = root.elements("shaders");
        let shaders = shader_elements.iter().map(|element| element.reference("shader"));
        let ranges = root.elements("models");
        // Shorts in the tag, starts and counts into a buffer of `u16`s; so are
        // the indices themselves.
        let range = |model: &TagStruct<'_>| {
            let start = usize::from(model.int("index start") as u16);
            start..start + usize::from(model.int("index count") as u16)
        };
        Ok(Self {
            plates: shaders.clone().map(|shader| read_plate(&reference(shader?), cx)).collect(),
            shaders: shaders.map(|shader| shader.map(|shader| shader.name.to_owned()).unwrap_or_default()).collect(),
            classes,
            models: ranges.iter().map(range).collect(),
            vertices: root.elements("raw vertices").iter().map(read_vertex).collect(),
            indices: root.elements("indices").iter().map(|index| u32::from(index.int("index") as u16)).collect(),
            light_terms: lighting_terms(root.real("lighting min scale"), root.real("lighting max scale")),
            records: Vec::new(),
        })
    }

    fn heap_bytes(&self) -> usize {
        let shaders: usize = self.shaders.iter().map(|path| size_of::<String>() + path.capacity()).sum();
        let plate = |plate: &Plate| -> usize {
            plate.sequences.iter().map(|sprites| size_of::<Vec<Sprite>>() + sprites.capacity() * size_of::<Sprite>()).sum()
        };
        let plates: usize = self.plates.iter().map(|at| size_of::<Option<Plate>>() + at.as_ref().map_or(0, plate)).sum();
        let class = |class: &Class| -> usize {
            let names: usize = class.permutations.iter().map(|permutation| permutation.name.capacity()).sum();
            size_of::<Class>() + class.name.capacity() + names + class.permutations.capacity() * size_of::<Permutation>()
        };
        shaders
            + plates
            + self.classes.iter().map(class).sum::<usize>()
            + self.models.capacity() * size_of::<std::ops::Range<usize>>()
            + size_of_val(&*self.vertices)
            + size_of_val(&*self.indices)
            + self.records.capacity() * size_of::<Record>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn reference(at: blam_tags::TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(at.group), path: at.name.to_owned() }
}

fn read_class(element: &TagStruct<'_>, file: &str, cx: &BuildContext<'_>) -> Class {
    let name = element.string_id("name").to_owned();
    let kind_name = element.option("type");
    let kind = ClassKind::from_option_name(&kind_name);
    if kind.is_none() {
        cx.note(format!("{file}: class \"{name}\" has the type \"{kind_name}\", which the game does not know, so it draws nothing"));
    }
    Class { name, kind, permutations: element.elements("permutations").iter().map(read_permutation).collect() }
}

/// A permutation, its scale finished as its load step (0x80C0B0) does: a bound
/// of 0 is 1.
fn read_permutation(element: &TagStruct<'_>) -> Permutation {
    Permutation {
        name: element.string_id("name").to_owned(),
        shader: element.index("shader"),
        align_to_normal: element.has_flag("flags", "align to normal"),
        upright: element.has_flag("flags", "upright"),
        index: usize::try_from(element.int("index")).unwrap_or(0),
        distribution_weight: element.int("distribution weight").max(0) as f32,
        scale: finished_scale(element.bounds("scale")),
        tints: ["tint 1", "tint 2"].map(|name| element.rgb(name)),
        base_map_tint: element.real("base map tint percentage").clamp(0.0, 1.0),
        lightmap_tint: element.real("lightmap tint percentage").clamp(0.0, 1.0),
        fade: match &*element.option("fade distance") {
            "close" => Some(FADE_RATES[0]),
            "medium" => Some(FADE_RATES[1]),
            "far" => Some(FADE_RATES[2]),
            _ => None,
        },
    }
}

fn finished_scale(stored: [f32; 2]) -> [f32; 2] {
    stored.map(|bound| if bound == 0.0 { 1.0 } else { bound })
}

fn read_vertex(element: &TagStruct<'_>) -> RawVertex {
    let vector = |name: &str| {
        let vector = element.read_vec3(name);
        [vector.i, vector.j, vector.k]
    };
    let position = element.read_point3d("position");
    let texcoord = element.read_point2d("texcoord");
    RawVertex {
        position: [position.x, position.y, position.z],
        normal: vector("normal"),
        tangent: vector("tangent"),
        binormal: vector("binormal"),
        texcoord: [texcoord.x, texcoord.y],
    }
}

/// The sprites of the base map that `shader`'s `parameters` name. `None`, with
/// a note, where one of the two tags does not load.
fn read_plate(shader: &TagReference, cx: &BuildContext<'_>) -> Option<Plate> {
    let shader = cx.noted(cx.tag(shader))?;
    let parameters = shader.root().elements("parameters");
    let base_map = parameters.iter().find(|parameter| parameter.string_id("name") == "base_map")?;
    let bitmap = cx.noted(cx.runtime::<BitmapHeader>(&reference(base_map.reference("bitmap")?), &()))?;
    let sprite = |sprite: &blam_tags::bitmap::BitmapSprite| Sprite { bounds: sprite.rect(), registration: sprite.registration_point };
    Some(Plate {
        sequences: bitmap.sequences.iter().map(|sequence| sequence.sprites.iter().map(sprite).collect()).collect(),
        size: bitmap.images.first().map_or([0.0; 2], |image| [f32::from(image.width), f32::from(image.height)]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_bound_of_nothing_is_one() {
        assert_eq!(finished_scale([0.0, 0.0]), [1.0, 1.0]);
        assert_eq!(finished_scale([0.5, 0.0]), [0.5, 1.0]);
        assert_eq!(finished_scale([0.5, 2.0]), [0.5, 2.0]);
    }
}
