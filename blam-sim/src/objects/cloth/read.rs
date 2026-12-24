//! Reading cloth tags and the cloth on an object.

use blam_tags::{TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use super::links::{ClothLink, flag_grid, generate_links, grid_size};
use super::rules::{ClothRules, MOST_SPHERES, gravity_per_tick};
use crate::objects::antennas::{own_reference, reference};
pub use crate::objects::flags_halo1::CeFlagShape;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

#[derive(Debug, Clone, PartialEq)]
pub struct ClothDefinition {
    pub tag: TagReference,
    pub rules: &'static ClothRules,
    pub places: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub grid: [u16; 2],
    pub links: Vec<ClothLink>,
    pub attach_marker: String,
    pub secondary_marker: String,
    pub spheres: Vec<(String, f32)>,
    pub iterations: i32,
    pub gravity: f32,
    pub drag: f32,
    pub wind_scale: f32,
    pub flappiness: f32,
    pub shader: Option<TagReference>,
    pub flag: Option<CeFlagShape>,
    pub(crate) top: bool,
}

impl RuntimeTag for ClothDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let loaded = cx.own()?;
        let root = loaded.root();
        let flag = cx.key().group.to_be_bytes() == *b"flag";
        let form = if flag {
            crate::objects::flags_halo1::geometry::read_flag(cx, root)
        } else {
            read_cloth(root, own_reference(cx), cx.rules().cloth)
        };
        form.ok_or_else(|| TagLoadError::NotUsable {
            file: format!("{}.{}", cx.key().name, if flag { "flag" } else { "cloth" }),
            why: "no usable sheet".into(),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.places.capacity() * size_of::<[f32; 3]>() + self.uvs.capacity() * size_of::<[f32; 2]>()
            + self.indices.capacity() * size_of::<u32>() + self.links.capacity() * size_of::<ClothLink>()
            + self.spheres.capacity() * size_of::<(String, f32)>()
            + self.spheres.iter().map(|(name, _)| name.capacity()).sum::<usize>()
            + self.attach_marker.capacity() + self.secondary_marker.capacity() + self.tag.path.capacity()
            + self.flag.as_ref().map_or(0, |flag| flag.attachments.capacity() * size_of::<(i32, String)>()
                + flag.attachments.iter().map(|(_, name)| name.capacity()).sum::<usize>())
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn read_cloth(root: TagStruct<'_>, tag: TagReference, rules: &'static ClothRules) -> Option<ClothDefinition> {
    let clamps = rules.clamps_properties;
    // The ranges are `tool.exe`'s postprocess, which tags on disk have not been through.
    let int = |name: &str| root.read_int_any(name).unwrap_or(0).clamp(2, 32) as usize;
    let size = [int("grid x dimension"), int("grid y dimension")];
    let spacing = [
        root.read_real("grid spacing x")?,
        root.read_real("grid spacing y")?,
    ];
    let (places, uvs, indices) = flag_grid(size, spacing, rules);
    if places.is_empty() {
        return None;
    }
    let properties = root.descend("properties")?;
    // Halo 2's tool limits none of these.
    let real = |name: &str, low: f32, high: f32| {
        let value = properties.read_real(name).unwrap_or(0.0);
        if clamps {
            value.clamp(low, high)
        } else {
            value
        }
    };
    let links = generate_links(&places, &indices, real("longest_rod", 1.0, 10.0));
    Some(ClothDefinition {
        tag,
        rules,
        grid: grid_size(size, rules).map(|count| count as u16),
        places,
        uvs,
        indices: indices.into_iter().map(|index| index as u32).collect(),
        links,
        attach_marker: marker_name(root, "marker attachment name"),
        secondary_marker: marker_name(root, "secondary axis attachment name"),
        spheres: root.elements("collision spheres").into_iter().take(MOST_SPHERES)
            .filter_map(|sphere| Some((marker_name(sphere, "object marker name"), sphere.read_real("radius")?)))
            .collect(),
        top: root.has_flag("flags", "Uses grid attach top"),
        iterations: properties
            .read_int_any("Number iterations")
            .unwrap_or(1)
            .clamp(1, 8) as i32,
        gravity: real("weight", -10.0, 10.0) * gravity_per_tick(rules.tick_rate),
        drag: real("drag", 0.0, 0.5),
        wind_scale: real("wind_scale", 0.0, 3.0),
        flappiness: properties.read_real("wind_flappiness_scale").unwrap_or(0.0),
        shader: reference(root, "Shader"),
        flag: None,
    })
}

fn marker_name(root: TagStruct<'_>, field: &str) -> String {
    root.read_string_id(field).or_else(|| root.read_string(field)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::cloth::links::cloth_pins;
    use blam_tags::{TagFieldData, TagFile};

    /// A Halo 3 cloth tag of `size`, read as the game's sheet.
    fn sheet_from_tag(size: [i16; 2]) -> ClothDefinition {
        let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join("halo3_mcc").join("cloth.json"))
            .expect("cloth definition");
        for (path, data) in [
            ("grid x dimension", TagFieldData::ShortInteger(size[0])),
            ("grid y dimension", TagFieldData::ShortInteger(size[1])),
            ("grid spacing x", TagFieldData::Real(0.1)),
            ("grid spacing y", TagFieldData::Real(0.1)),
        ] {
            tag.root_mut().field_path_mut(path).expect(path).set(data).expect(path);
        }
        read_cloth(tag.root(), TagReference::default(), &ClothRules::HALO3).expect("the sheet reads")
    }

    /// The pins of `markers` markers one unit apart, laid on `cloth` as the
    /// running sheet lays them.
    fn pins(cloth: &ClothDefinition, markers: usize) -> Vec<usize> {
        let markers = (0..markers).map(|at| (at, [0.0, 0.0, at as f32])).collect();
        cloth_pins(markers, None, cloth.grid.map(usize::from), cloth.places.len(), cloth.top, cloth.rules)
            .into_iter().map(|pin| pin.vertex).collect()
    }

    /// A tag grid past the vertex limit is cut on its longer side, and the
    /// pins address the cut sheet: every pin on its first column, inside it.
    #[test]
    fn a_sheet_cut_to_the_vertex_limit_pins_its_own_first_column() {
        let cloth = sheet_from_tag([20, 20]);
        let wide = usize::from(cloth.grid[0]);
        assert_eq!(cloth.grid, [6, 20]);
        assert_eq!(cloth.places.len(), 120);
        for vertex in pins(&cloth, 3) {
            assert!(vertex < cloth.places.len(), "pin {vertex} past the sheet");
            assert_eq!(vertex % wide, 0, "pin {vertex} is not on the first column of a {wide}-wide sheet");
        }
    }

    /// A tag of two rows hung on six markers reads as a sheet of exactly its
    /// own dimensions, with every pin on its first column: the middle
    /// markers' rows round up past the last row, which is held to the sheet.
    #[test]
    fn a_two_row_tag_on_six_markers_keeps_its_pins_on_the_sheet() {
        let cloth = sheet_from_tag([5, 2]);
        assert_eq!(cloth.places.len(), 10, "five wide, two high");
        let pins = pins(&cloth, 6);
        assert_eq!(pins.len(), 6, "a pin per marker, within Halo 3's limit");
        for &vertex in &pins {
            assert!(vertex < 10, "pin {vertex} past the sheet");
            assert_eq!(vertex % 5, 0, "pin {vertex} is not on the first column");
        }
        assert_eq!(pins.first(), Some(&0));
        assert_eq!(pins.last(), Some(&5), "the last marker takes the last row");
    }
}
