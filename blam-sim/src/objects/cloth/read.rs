//! Reading cloth tags and the cloth on an object.

use crate::objects::object_markers::markers_named;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::cloth::links::ClothLink;
use crate::objects::cloth::links::ClothPin;
use crate::objects::cloth::links::ClothSphere;
use crate::objects::cloth::links::cloth_pins;
use crate::objects::cloth::links::flag_grid;
use crate::objects::cloth::links::generate_links;
use crate::objects::cloth::links::grid_size;
use crate::objects::cloth::rules::ClothGame;
use crate::objects::cloth::rules::MOST_SPHERES;
use crate::objects::cloth::rules::gravity_per_tick;
use crate::objects::cloth::rules::tick_rate;
use crate::objects::cloth::MarkerFrame;
use crate::objects::cloth::cross;
use crate::objects::cloth::elements;
use crate::objects::cloth::has_flag;
use crate::objects::cloth::marker_name;
use crate::objects::cloth::object_block;
use blam_tags::{TagFile, TagStruct};

/// A `cloth` on an object, and where its mesh lies in the model's vertices.
#[derive(Debug, Clone)]
pub struct ClothAt {
    pub places: Vec<[f32; 3]>,
    pub indices: Vec<usize>,
    pub links: Vec<ClothLink>,
    pub pins: Vec<ClothPin>,
    pub spheres: Vec<ClothSphere>,
    pub iterations: i32,
    pub gravity: f32,
    pub drag: f32,
    pub wind_scale: f32,
    pub flappiness: f32,
    /// The sheet's two sides in the model's vertices, each `places` long.
    pub first_vertex: usize,
    pub game: ClothGame,
    /// Reach's: the middle of the object's bounding sphere, and the node it
    /// is posed on, which `cloth_enforce_attachments` follows.
    pub center: (usize, [f32; 3]),
}

impl ClothAt {
    /// Which game's cloth the sheet is.
    #[cfg(any(test, feature = "test-support"))]
    pub fn game(&self) -> ClothGame {
        self.game
    }

    /// Where the sheet's vertices start in the model's, and how many there
    /// are: both sides, each `places` long.
    pub fn vertex_range(&self) -> (usize, usize) {
        (self.first_vertex, self.places.len() * 2)
    }

    /// Each pin's vertex, in the order the markers sort.
    #[cfg(any(test, feature = "test-support"))]
    pub fn pinned_vertices(&self) -> Vec<usize> {
        self.pins.iter().map(|pin| pin.vertex).collect()
    }
}

pub fn cloth_tags(object: &TagFile) -> Vec<String> {
    let group = u32::from_be_bytes(*b"clwd");
    let mut paths = Vec::new();
    let widgets =
        object_block(object, "widgets").map_or(Vec::new(), |holder| elements(holder, "widgets"));
    let attachments = object_block(object, "attachments")
        .map_or(Vec::new(), |holder| elements(holder, "attachments"));
    for entry in widgets.iter().chain(&attachments) {
        if let Some((found, path)) = entry.read_tag_ref_with_group("type")
            && found == group
            && !path.is_empty()
            && !paths.contains(&path)
        {
            paths.push(path);
        }
    }
    paths
}

/// A cloth tag read: where it hangs, its vertices' texture coordinates, and its
/// shader's reference.
pub type ClothRead = (ClothAt, Vec<[f32; 2]>, Option<(String, String)>);

pub fn read_cloth_tag(
    root: TagStruct<'_>,
    markers: &[RenderModelPreviewMarker],
    frame: &impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    game: ClothGame,
    center: [f32; 3],
) -> Option<ClothRead> {
    let clamps = game.rules().clamps_properties;
    // The ranges are `tool.exe`'s postprocess, which tags on disk have not been through.
    let int = |name: &str| root.read_int_any(name).unwrap_or(0).clamp(2, 32) as usize;
    let size = [int("grid x dimension"), int("grid y dimension")];
    let spacing = [
        root.read_real("grid spacing x")?,
        root.read_real("grid spacing y")?,
    ];
    let (places, uvs, indices) = flag_grid(size, spacing, game);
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
    // The bounding sphere's middle, carried as a marker of the object's own.
    let middle = RenderModelPreviewMarker {
        position: center,
        scale: 1.0,
        ..Default::default()
    };
    let (middle, middle_node) = frame(&middle);
    let attach_name = marker_name(root, "marker attachment name");
    // The game finds markers only on shown permutations, so a sheet hung on
    // one goes with it.
    let under = markers_named(markers, &attach_name)
        .next()
        .and_then(|marker| marker.only_under.clone());
    // The preview's markers are every permutation's at once; the sheet takes
    // those of the one it hangs on, and those every permutation shares.
    let placed = |name: &str| -> Vec<(usize, [f32; 3])> {
        let named = markers.iter().filter(|marker| {
            !name.is_empty()
                && marker.name.eq_ignore_ascii_case(name)
                && (marker.only_under.is_none() || marker.only_under == under)
        });
        named
            .map(|marker| {
                let (place, node) = frame(marker);
                (node, place.position)
            })
            .collect()
    };
    let attach = placed(&attach_name);
    if attach.is_empty() {
        return None;
    }
    let secondary = placed(&marker_name(root, "secondary axis attachment name"))
        .first()
        .copied();
    let spheres = elements(root, "collision spheres")
        .into_iter()
        .take(MOST_SPHERES)
        .filter_map(|sphere| {
            let (node, position) = *placed(&marker_name(sphere, "object marker name")).first()?;
            Some(ClothSphere {
                node,
                position,
                radius: sphere.read_real("radius")?,
            })
        })
        .collect();
    let links = generate_links(&places, &indices, real("longest_rod", 1.0, 10.0));
    let top = has_flag(root, "flags", "Uses grid attach top");
    let pins = cloth_pins(attach, secondary, grid_size(size, game), places.len(), top, game);
    let cloth = ClothAt {
        places,
        indices,
        links,
        pins,
        spheres,
        iterations: properties
            .read_int_any("Number iterations")
            .unwrap_or(1)
            .clamp(1, 8) as i32,
        gravity: real("weight", -10.0, 10.0) * gravity_per_tick(tick_rate(game)),
        drag: real("drag", 0.0, 0.5),
        wind_scale: real("wind_scale", 0.0, 3.0),
        flappiness: properties.read_real("wind_flappiness_scale").unwrap_or(0.0),
        first_vertex: 0,
        game,
        center: (middle_node, middle.position),
    };
    Some((cloth, uvs, under))
}

/// Reach's binormal for a cloth vertex: `deform.hlsl_include` takes
/// `cross(normal, tangent)`, its sign from the position's w, which
/// `cloth_render_opaque` (the 360's 0x82C8D6A0) writes as 1; the tangent is
/// `global_forward3d`.
pub fn forward_binormal(normal: [f32; 3]) -> [f32; 3] {
    cross(normal, [1.0, 0.0, 0.0])
}


/// The region the preview lists a sheet under, which no game has: the tag's
/// name. Reach's keeps its `.cloth`, since its models' variants name regions
/// the render model lacks, and one such (the flag's `flag`) would hide a
/// sheet of the same name.
pub fn cloth_region_name(path: &str, game: ClothGame) -> String {
    let name = path.rsplit('\\').next().unwrap_or(path);
    if game.rules().region_keeps_extension {
        format!("{name}.cloth")
    } else {
        name.to_owned()
    }
}



