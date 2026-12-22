//! Reading a Halo CE detail object collection and its sprite plate.

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags_definitions::runtime::TagReference;

use super::{DetailType, HaloCeCollection, Plate, Sprite};
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

impl RuntimeTag for HaloCeCollection {
    type Params = ();
    const LAYER: u8 = layer::GEOMETRY;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let not_usable = |why: &str| TagLoadError::NotUsable {
            file: format!("{}.detail_object_collection", cx.key().name),
            why: why.into(),
        };
        let tag = cx.own()?;
        let root = tag.root();
        let mut types: Vec<DetailType> = root.elements("types").iter().map(read_type).collect();
        if types.is_empty() {
            return Err(not_usable("it has no types"));
        }
        let sprite_plate = root
            .reference("sprite plate")
            .map(|plate| TagReference { group: Some(plate.group), path: plate.name.to_owned() })
            .ok_or_else(|| not_usable("it names no sprite plate"))?;
        let plate = Plate::of(cx.runtime::<BitmapHeader>(&sprite_plate, &())?.as_ref());
        postprocess_types(&mut types, &plate);
        Ok(Self {
            z_offset: root.real("global z offset"),
            screen_facing: root.option("collection type") != "viewer-facing",
            sprite_plate,
            plate,
            types,
            instances: Vec::new(),
        })
    }

    fn heap_bytes(&self) -> usize {
        let sprites: usize = self.plate.sequences.iter().map(|sprites| sprites.capacity() * size_of::<Sprite>()).sum();
        let names: usize = self.types.iter().map(|kind| kind.name.capacity()).sum();
        self.types.capacity() * size_of::<DetailType>()
            + names
            + self.plate.sequences.capacity() * size_of::<Vec<Sprite>>()
            + sprites
            + self.plate.images.capacity() * size_of::<[f32; 2]>()
            + self.sprite_plate.path.capacity()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl Plate {
    fn of(bitmap: &BitmapHeader) -> Self {
        Self {
            sequences: bitmap
                .sequences
                .iter()
                .map(|sequence| {
                    let sprite = |sprite: &blam_tags::bitmap::BitmapSprite| Sprite {
                        image: usize::try_from(sprite.bitmap_index).unwrap_or(0),
                        bounds: sprite.rect(),
                    };
                    sequence.sprites.iter().map(sprite).collect()
                })
                .collect(),
            images: bitmap.images.iter().map(|image| [f32::from(image.width), f32::from(image.height)]).collect(),
        }
    }
}

/// Each type's place among the plate's sprites (0x5A9330); a sequence the plate
/// lacks has none.
fn postprocess_types(types: &mut [DetailType], plate: &Plate) {
    for kind in types {
        kind.first_frame = plate.sequences.iter().take(kind.sequence).map(Vec::len).sum();
        kind.frame_count = plate.sequences.get(kind.sequence).map_or(0, Vec::len);
    }
}

fn read_type(element: &TagStruct<'_>) -> DetailType {
    let [red, green, blue, alpha] = element.argb("ambient color");
    DetailType {
        name: element.string_id("name").to_owned(),
        sequence: usize::try_from(element.int("sequence index")).unwrap_or(0),
        first_frame: 0,
        frame_count: 0,
        size: element.real("size"),
        near_fade: element.real("near fade distance"),
        far_fade: element.real("far fade distance"),
        colors: [element.rgb("minimum color"), element.rgb("maximum color")],
        hsv: element.has_flag("type flags", "interpolate color in hsv"),
        more_colors: element.has_flag("type flags", "...more colors"),
        color_override: element.real("color override factor"),
        ambient: [alpha, red, green, blue],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Types count their frames over every sequence of the plate before
    /// theirs, whatever order the types stand in.
    #[test]
    fn a_type_starts_after_the_sequences_before_its_own() {
        let sprite = Sprite { image: 0, bounds: [0.0, 1.0, 0.0, 1.0] };
        let plate = Plate { sequences: vec![vec![sprite; 3], Vec::new(), vec![sprite; 2]], images: vec![[64.0; 2]] };
        let mut types = [2, 0, 1, 7].map(|sequence| DetailType { sequence, ..Default::default() });
        postprocess_types(&mut types, &plate);
        assert_eq!(types.each_ref().map(|kind| (kind.first_frame, kind.frame_count)), [(3, 2), (0, 3), (3, 0), (5, 0)]);
    }
}
