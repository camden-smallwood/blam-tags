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
