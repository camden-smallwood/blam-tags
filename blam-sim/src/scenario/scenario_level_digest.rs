//! What a level load reads of its scenario beside the [`ScenarioModel`]'s own
//! fields, as one hash per thing it reads (no Ares counterpart).
//!
//! The level's readers (the assembly, the decorator and decal builds, the
//! fog, the water, the sound environment) go back to the scenario's tags for
//! values the model does not keep. An edit to one of those shows only after
//! another load, and an edit to anything else must not cost one, so each
//! game's table below names exactly the fields its readers read, and
//! [`crate::scenario::scenario_edit_sync::level_data_change`] compares the
//! hashes. A reader that starts to read another scenario field needs a row
//! here, unless the model holds the field.
//!
//! A row hashes what a value does, not how it is stored: an override counts
//! only where its flag is set, a reference by its name in any letter case.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::objects::object_placement::ObjectType;
use crate::objects::object_rest_pose::stored_pose_block;
use crate::scenario::scenario::{Category, Layer, ScenarioModel};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::{BackendTags, normalize_tag_path};
use blam_tags::game::GameId;
use blam_tags::{TagField, TagFieldData, TagStruct};

/// A scenario's hashes, in its game's row order.
#[derive(Debug, Clone, Default)]
pub struct LevelDigest(Vec<(&'static str, u64)>);

impl LevelDigest {
    /// The hashes of the scenario `root` and its `layers` (the root's first),
    /// read into `model`.
    pub(crate) fn read(p: &BackendTags, root: TagStruct<'_>, layers: &[Layer<'_>], model: &ScenarioModel) -> Self {
        let load = Load { p, root, layers, model };
        let hash = |row: &Row| {
            let mut d = Digest::default();
            match &row.source {
                Root(reads) => d.structure(&root, reads),
                Layers(category, reads) => {
                    for layer in layers.iter().filter(|l| l.has(*category)) {
                        d.structure(&layer.tag_root(), reads);
                    }
                }
                With(read) => read(&mut d, &load),
            }
            (row.label, d.0.finish())
        };
        Self(tables(model.game).iter().flat_map(|table| table.iter()).map(hash).collect())
    }

    /// The first thing that differs in `document`, another reading of the
    /// same scenario.
    pub fn change(&self, document: &Self) -> Option<&'static str> {
        self.0.iter().zip(&document.0).find(|(loaded, edited)| loaded != edited).map(|(row, _)| row.0)
    }
}

// ---------------------------------------------------------------------------
// The tables

/// One read of a struct, by its field's name.
enum Read {
    Value(&'static str),
    /// The nth field of a name the struct repeats.
    Nth(&'static str, usize),
    /// The x of a point whose y and z nothing reads.
    X(&'static str),
    /// Which of the named options are set.
    Options(&'static str, &'static [&'static str]),
    /// Whether an option is set, then what is read where it is and where it
    /// is not.
    When(&'static str, &'static str, &'static [Read], &'static [Read]),
    Struct(&'static str, &'static [Read]),
    /// Every element of a block or an array.
    Rows(&'static str, &'static [Read]),
    /// A block's first element.
    First(&'static str, &'static [Read]),
}

/// Where a row reads.
enum Source {
    /// The scenario itself, whatever resources it names.
    Root(&'static [Read]),
    /// Every layer that owns the category: a resource in place of the
    /// scenario's own blocks, Halo 4's child scenarios beside them.
    Layers(Category, &'static [Read]),
    /// A rule the field list can't say.
    With(fn(&mut Digest, &Load<'_>)),
}

struct Row {
    /// What changed, as the reload's reason names it.
    label: &'static str,
    source: Source,
}

/// What a [`Source::With`] reads from.
struct Load<'a> {
    p: &'a BackendTags,
    root: TagStruct<'a>,
    layers: &'a [Layer<'a>],
    model: &'a ScenarioModel,
}

use Read::{First, Nth, Options, Rows, Struct, Value, When, X};
use Source::{Layers, Root, With};

const fn row(label: &'static str, source: Source) -> Row {
    Row { label, source }
}

/// Each game's tables.
fn tables(game: GameId) -> &'static [&'static [Row]] {
    match game {
        GameId::HaloCe => &[HALO1],
        GameId::Halo2 => &[HALO2],
        GameId::Halo3 => &[HALO3_FAMILY, HALO3, HALO3_ON],
        GameId::Halo3Odst => &[HALO3_FAMILY, ODST, HALO3_ON],
        GameId::HaloReach => &[REACH, HALO3_ON],
        GameId::Halo4 => &[HALO4_FAMILY, HALO4, HALO3_ON],
        GameId::Halo2Amp => &[HALO4_FAMILY, HALO2AMP, HALO3_ON],
        _ => &[],
    }
}

const HALO1: &[Row] = &[
    row("flags", Root(&[Options("flags", &["color correction (ntsc->srgb)", "cortana hack"])])),
    row("detail object collections", Root(&[Rows("detail object collection palette", &[Value("name")])])),
];

const HALO2: &[Row] = &[
    row("flags", Root(&[Options("flags", &["always draw sky"])])),
    row("atmospheric fog", Layers(Category::ClusterData, &[
        Rows("atmospheric fog palette", HALO2_FOG),
        // The scenario's name for the block, and the resource's.
        Rows("scenario cluster data", HALO2_CLUSTER_FOG),
        Rows("cluster data", HALO2_CLUSTER_FOG),
    ])),
    row("planar fog", Root(&[Rows("planar fog palette", &[Value("planar fog")])])),
    row("decorators", Layers(Category::Decorators, &[First("decorators", HALO2_DECORATORS), First("decorator", HALO2_DECORATORS)])),
    row("wind", Layers(Category::ClusterData, &[
        Rows("weather palette", &[Value("wind"), Value("wind direction"), Value("wind magnitude")]),
    ])),
    row("background sounds", Layers(Category::ClusterData, &[
        Rows("background sound palette", &[
            Value("background sound"),
            Value("inside cluster sound"),
            Value("cutoff distance"),
            Value("interpolation speed"),
            When("scale flags", "override default scale", &[Value("interior scale"), Value("portal scale"), Value("exterior scale")], &[]),
            Options("scale flags", &["scale with weather intensity", "use adjacent cluster as portal scale", "use adjacent cluster as exterior scale"]),
        ]),
    ])),
    row("sound environments", Layers(Category::ClusterData, &[
        Rows("sound environment palette", &[Value("sound environment"), Value("cutoff distance"), Value("interpolation speed")]),
    ])),
    row("sound scenery", With(sound_scenery)),
];

/// The atmospheric and the secondary fog repeat their names.
const HALO2_FOG: &[Read] = &[
    Nth("color", 0),
    Nth("maximum density", 0),
    Nth("start distance", 0),
    Nth("opaque distance", 0),
    Nth("color", 1),
    Nth("maximum density", 1),
    Nth("start distance", 1),
    Nth("opaque distance", 1),
    Value("spread distance"),
    Value("planar color"),
    Value("planar max density"),
    Value("planar override amount"),
    Value("planar min distance bias"),
    Value("patchy color"),
    Value("patchy density"),
    Value("patchy distance"),
    Value("patchy fog"),
    Value("amount"),
    Value("threshold"),
    Value("brightness"),
    Value("gamma power"),
    Options("camera immersion flags", &[
        "disable atmospheric fog",
        "disable secondary fog",
        "disable planar fog",
        "invert planar fog priorities",
        "disable water",
    ]),
];

const HALO2_CLUSTER_FOG: &[Read] = &[Rows("atmospheric fog properties", &[Value("type")])];

const HALO2_DECORATORS: &[Read] = &[
    Value("grid origin"),
    Value("cell count per dimension"),
    Rows("cells", &[
        Rows("child indices", &[Value("child index")]),
        Value("cache block index"),
        Value("group count"),
        Value("group start index"),
    ]),
    Rows("groups", &[
        Value("decorator set"),
        Value("decorator_type"),
        Value("shader index"),
        Value("cluster"),
        Value("cache block"),
        Value("decorator start index"),
        Value("decorator count"),
        Value("vertex start offset"),
        Value("vertex count"),
        Value("index start offset"),
        Value("index count"),
    ]),
    Rows("cache blocks", &[
        First("cache block data", &[
            Rows("placements", &[
                Value("internal data 1"),
                Value("compressed position"),
                Value("tint color"),
                Value("lightmap color"),
                Value("compressed light direction"),
                Value("compressed light 2 direction"),
            ]),
            Rows("decal vertices", &[Value("position"), Value("texcoord 0"), Value("color")]),
            Rows("decal indices", &[Value("index")]),
        ]),
    ]),
];

/// Halo 3 and ODST.
const HALO3_FAMILY: &[Row] = &[
    row("atmosphere", Root(&[Value("atmospheric")])),
    row("atmosphere palette", Layers(Category::ClusterData, &[
        // The scenario's name for the block, and the resource's.
        Rows("atmosphere", &[Value("Atmosphere Setting Index")]),
        Rows("atmosphere palette", &[Value("Atmosphere Setting Index")]),
    ])),
    row("type", With(multiplayer)),
    row("structure designs", Root(&[Rows("structure bsps", &[Value("structure design")])])),
    row("light volumes", With(light_volumes)),
];

const HALO3: &[Row] = &[
    row("camera fx palette", Layers(Category::ClusterData, &[Rows("camera fx palette", CAMERA_FX)])),
    row("decorators", Layers(Category::Decorators, &[First("decorators", &[Rows("sets", &[Rows("placements", HALO3_DECORATOR)])])])),
    row("flags", Root(&[Options("flags", &["use eldo-like objects lighting sampling"])])),
    row("acoustics", Layers(Category::ClusterData, &[
        Rows("acoustics palette", &[Struct("reverb", REVERB), Struct("ambience", HALO3_AMBIENCE)]),
    ])),
];

const ODST: &[Row] = &[
    row("camera fx palette", Layers(Category::ClusterData, &[Rows("camera fx palette", ODST_CAMERA_FX)])),
    row("decorators", Layers(Category::Decorators, &[
        First("decorators", &[Rows("sets", &[Rows("placements", ODST_DECORATOR)])]),
    ])),
    row("vision mode", Root(&[Value("vision mode override")])),
    row("acoustics", Layers(Category::ClusterData, &[
        Rows("acoustics palette", &[Struct("reverb", REVERB), Struct("reverb", &[Value("type")]), Struct("ambience", HALO3_AMBIENCE)]),
    ])),
];

const REACH: &[Row] = &[
    row("ambient occlusion", Root(&[Value("global ssao")])),
    row("camera fx palette", Layers(Category::ClusterData, &[Rows("camera fx palette", CAMERA_FX)])),
    row("atmosphere dumplings", With(reach_atmosphere_dumplings)),
    // Read from the scenario alone, unlike the atmosphere's.
    row("weather", Root(&[
        Rows("weather palette", &[Value("rain")]),
        Rows("weather dumplings", &[Value("weather"), Struct("dumpling", DUMPLING)]),
    ])),
    row("structure designs", Root(&[
        Rows("structure designs", &[Value("structure design")]),
        Rows("zone sets", &[Value("structure design zone flags")]),
    ])),
    row("cloud shadows", Root(&[
        Rows("skies", &[Value("cloud texture")]),
        First("skies", &[Value("cloud scale"), Value("cloud speed"), Value("cloud direction")]),
    ])),
    row("decorators", Layers(Category::Decorators, &[
        First("decorators", &[Rows("sets", &[Value("decorator set"), Rows("placements", REACH_DECORATOR)])]),
    ])),
    row("acoustics", Layers(Category::ClusterData, REACH_ACOUSTICS)),
    row("acoustic sectors", With(reach_sound_volumes)),
    row("occluding portals", Root(OCCLUDING_PORTALS)),
];

/// Halo 4 and Halo 2 Anniversary multiplayer.
const HALO4_FAMILY: &[Row] = &[
    row("camera fx palette", Layers(Category::ClusterData, &[Rows("camera fx palette", CAMERA_FX)])),
    row("atmosphere dumplings", Layers(Category::ClusterData, ATMOSPHERE_DUMPLINGS)),
    row("BSP lighting", Root(&[
        Rows("structure bsps", &[
            Value("authored light probe"),
            Value("vehicle authored light probe"),
            Options("flags", &["make all shadows blob"]),
            Struct("floating shadow settings", &[Value("static shadow sharpening")]),
        ]),
    ])),
    row("sky clear color", With(halo4_lit_clear)),
    row("decals", Layers(Category::Decals, &[Rows("decals", &[Options("flags", &["force planar"]), Value("cull angle")])])),
    row("decal bucket sizes", With(halo4_decal_buckets)),
    row("decal depth bias", Root(&[Value("decal depth bias override (USE WITH CAUTION)")])),
    row("acoustics", Layers(Category::ClusterData, REACH_ACOUSTICS)),
    row("acoustic sectors", Layers(Category::SoundScenery, SOUND_VOLUMES)),
    row("occluding portals", Root(OCCLUDING_PORTALS)),
];

const HALO4: &[Row] = &[
    row("decorators", Layers(Category::Decorators, &[
        First("decorators", &[Rows("sets", &[Value("decorator set"), Rows("placements", REACH_DECORATOR)])]),
    ])),
    row("decorator lighting", Root(&[
        Rows("structure bsps", &[Value("decorator sunlight minimum"), Options("flags", &["do not desaturate decorators"])]),
    ])),
];

const HALO2AMP: &[Row] = &[
    // Only its water is drawn from them.
    row("structure designs", Root(&[Rows("structure designs", &[Value("structure design")])])),
];

/// Halo 3 and every later game, each row reading what its game's layout has.
const HALO3_ON: &[Row] = &[
    row("decorator transform", With(decorator_transform)),
    row("cloned BSP flags", With(cloned_bsps)),
    row("chocolate mountain", With(chocolate_mountains)),
    row("flocks", With(flocks)),
    row("lighting flags", With(vehicle_light_sampling)),
    row("global screen effect", Root(&[Value("global screen effect")])),
    row("light airprobes and stored poses", With(objects)),
    row("sound scenery", With(sound_scenery)),
];

/// A `camera fx palette` element. `override bloom intensity` is tested by no
/// game: the inherent bloom's flag brings both values.
const CAMERA_FX: &[Read] = &[
    When("flags", "force exposure", &[Value("forced exposure")], &[]),
    When("flags", "force auto-exposure", &[Value("forced exposure")], &[]),
    When("flags", "override exposure bounds", &[Value("exposure min"), Value("exposure max")], &[]),
    When("flags", "override inherent bloom", &[Value("inherent bloom"), Value("bloom intensity")], &[]),
];

/// ODST never reads the bloom override.
const ODST_CAMERA_FX: &[Read] = &[
    When("flags", "force exposure", &[Value("forced exposure")], &[]),
    When("flags", "force auto-exposure", &[Value("forced exposure")], &[]),
    When("flags", "override exposure bounds", &[Value("exposure min"), Value("exposure max")], &[]),
];

const HALO3_DECORATOR: &[Read] = &[
    Value("position"),
    Value("type index"),
    Value("motion scale"),
    Value("ground tint"),
    Value("rotation"),
    Value("scale"),
    Value("tint color"),
];

/// Flag bit 1 marks a placement the editor already transformed: its original
/// point and scale are read in place of its own.
const REACH_DECORATOR: &[Read] = &[
    When("flags", "UNUSED2", &[Value("original point"), X("original normal")], &[Value("position"), Value("scale")]),
    Value("type index"),
    Value("motion scale"),
    Value("ground tint"),
    Value("rotation"),
    Value("tint color"),
];

const ODST_DECORATOR: &[Read] = &[
    When("flags", "UNUSED2", &[Value("original point"), X("original normal")], &[Value("position"), Value("scale")]),
    Value("type index"),
    Value("motion scale"),
    Value("ground tint"),
    Value("rotation"),
    Value("tint color"),
    Value("runtime bsp index"),
];

const DUMPLING: &[Read] = &[
    Rows("inner points", &[Value("position")]),
    Rows("outer points", &[Value("position")]),
    Value("height"),
    Value("sink"),
    Value("inner value"),
    Value("outer value"),
    Value("center point"),
    Value("trivial cull radius squared"),
];

const ATMOSPHERE_DUMPLINGS: &[Read] = &[Rows("atmosphere dumplings", &[Value("atmosphere"), Struct("dumpling", DUMPLING)])];

const REVERB: &[Read] = &[Value("sound environment"), Value("cutoff distance"), Value("interpolation time")];

const HALO3_AMBIENCE: &[Read] = &[
    Value("background sound"),
    Value("inside cluster sound"),
    Value("cutoff distance"),
    Value("interpolation time"),
    When("scale flags", "override default scale", &[Value("interior scale"), Value("portal scale"), Value("exterior scale")], &[]),
];

/// The layout calls the scales deprecated; the game still reads them.
const REACH_ACOUSTICS: &[Read] = &[
    Rows("acoustics palette", &[
        Struct("reverb", REVERB),
        Struct("reverb", &[Value("type")]),
        Struct("ambience", &[
            Value("background sound"),
            Value("weather sound"),
            Value("entry sound"),
            Value("exit sound"),
            Value("cutoff distance"),
            Value("interpolation time"),
            When("scale flags DEPRICATED", "override default scale", &[
                Value("interior scale DEPRICATED"),
                Value("portal scale DEPRICATED"),
                Value("exterior scale DEPRICATED"),
            ], &[]),
        ]),
    ]),
];

const SOUND_VOLUMES: &[Read] = &[
    Rows("acoustic sectors", &[
        Rows("points", &[Value("position")]),
        Value("top plane"),
        Value("bottom plane"),
        Value("height"),
        Value("sink"),
        Value("acoustics"),
    ]),
    Rows("acoustic transitions", &[
        Value("center"),
        Value("forward"),
        Value("up"),
        Value("half width"),
        Value("half height"),
        Value("sample point offset 0"),
        Value("sample point offset 1"),
        Value("sample 0"),
        Value("sample 1"),
        Struct("location 0", ACOUSTIC_LOCATION),
        Struct("location 1", ACOUSTIC_LOCATION),
    ]),
];

const ACOUSTIC_LOCATION: &[Read] = &[
    Value("sector index"),
    Struct("cluster reference", &[Value("bsp index"), Value("cluster index")]),
];

const OCCLUDING_PORTALS: &[Read] = &[
    Rows("zone set pvs", &[
        Rows("portal=>device mapping", &[Rows("occluding portal to portal map", &[Value("portal index")])]),
    ]),
];

const OBJECT: &[Read] = &[Struct("object data", &[Value("light airprobe name")])];

const POSED_OBJECT: &[Read] = &[
    Struct("object data", &[
        Value("light airprobe name"),
        First("node orientations", &[
            Value("node count"),
            Rows("bit vector", &[Value("data")]),
            Rows("orientations", &[Value("number")]),
        ]),
    ]),
];

const CUSTOM_LIGHT: &[Read] = &[
    Value("type"),
    Value("cutoff distance"),
    Value("width"),
    Value("height scale"),
    Value("field of view"),
    Value("falloff distance"),
];

// ---------------------------------------------------------------------------
// The rules a field list can't say

/// Whether the scenario plays as multiplayer. Halo 3's sound classes and its
/// single atmosphere follow the type; ODST only has the atmosphere's rule,
/// which a second palette entry turns off.
fn multiplayer(d: &mut Digest, load: &Load<'_>) {
    let read = load.model.game == GameId::Halo3 || load.model.atmosphere_palette.len() <= 1;
    let multiplayer = read && load.root.field("type").is_some_and(|f| f.enum_is("multiplayer"));
    d.0.write_u8(u8::from(multiplayer));
}

/// The scenario's own `light data`, which the level's lights take only where
/// the block is the merged one.
fn light_volumes(d: &mut Digest, load: &Load<'_>) {
    const READS: &[Read] = &[Struct("light data", &[
        Options("flags", &["cinematic_only"]),
        When("flags", "custom geometry", CUSTOM_LIGHT, &[]),
        Value("target point"),
    ])];
    let lights = elements(load.root, "light volumes");
    if lights.len() == load.model.light_volumes.len() {
        d.rows(lights.into_iter(), READS);
    }
}

/// The dumplings resource's in place of the scenario's, where it reads.
fn reach_atmosphere_dumplings(d: &mut Digest, load: &Load<'_>) {
    let resource = load
        .root
        .descend("scenario resources[0]/new split resources[0]")
        .and_then(|s| tag_ref_field(&s, "dumpling reference resource"))
        .and_then(|r| load.p.read_tag_shared("scenario_dumplings_resource", &r.path).ok());
    match &resource {
        Some(tag) => d.structure(&tag.root(), ATMOSPHERE_DUMPLINGS),
        None => d.structure(&load.root, ATMOSPHERE_DUMPLINGS),
    }
}

/// Reach's sectors and transitions: the sound scenery resource's where it has
/// them. Their palette indices then go through that resource's own palette,
/// each row of it found in the level's by every field, the name with them.
fn reach_sound_volumes(d: &mut Digest, load: &Load<'_>) {
    const NAMES: &[Read] = &[Rows("acoustics palette", &[Value("name")])];
    let resource = load.layers.iter().skip(1).map(Layer::tag_root).find(|root| root.field("acoustic transitions").is_some());
    let Some(resource) = resource else {
        d.structure(&load.root, SOUND_VOLUMES);
        return;
    };
    for reads in [SOUND_VOLUMES, REACH_ACOUSTICS, NAMES] {
        d.structure(&resource, reads);
    }
    for layer in load.layers.iter().filter(|l| l.has(Category::ClusterData)) {
        d.structure(&layer.tag_root(), NAMES);
    }
}

/// What static lighting clears to: each zone set's own color, else the
/// default, which the map id picks.
fn halo4_lit_clear(d: &mut Digest, load: &Load<'_>) {
    const READS: &[Read] = &[Rows("zone sets", &[When("flags", "override sky clear color", &[Value("sky clear color")], &[])])];
    let map_id = load.root.read_int_any("map id").unwrap_or(0) as i32;
    let clear = crate::render::lighting_interface_halo4::zone_set_lit_clear([1.0; 4], None, map_id);
    d.text(&clear);
    d.structure(&load.root, READS);
}

/// The largest static bucket the layers' palettes give each decal's system.
fn halo4_decal_buckets(d: &mut Digest, load: &Load<'_>) {
    let mut sizes: BTreeMap<String, i128> = BTreeMap::new();
    for layer in load.layers {
        for entry in elements(layer.tag_root(), "decal palette") {
            let Some(path) = entry.read_tag_ref_path("reference") else { continue };
            let size = entry.read_int_any("max static bucket size").unwrap_or(0);
            sizes.entry(normalize_tag_path(&path)).and_modify(|s| *s = (*s).max(size)).or_insert(size);
        }
    }
    for decal in &load.model.decals {
        let size = decal.definition.as_ref().and_then(|r| sizes.get(&normalize_tag_path(&r.path)));
        size.hash(&mut d.0);
    }
}

/// The offset and axes every layer's decorators go through: the first
/// layer's. Halo 2 Anniversary multiplayer draws no decorators.
fn decorator_transform(d: &mut Digest, load: &Load<'_>) {
    const READS: &[Read] = &[Value("global offset"), Value("global x"), Value("global y"), Value("global z")];
    if load.model.game == GameId::Halo2Amp {
        return;
    }
    let first = load.layers.iter().filter(|l| l.has(Category::Decorators)).find_map(|l| l.tag_root().descend("decorators[0]"));
    if let Some(first) = first {
        d.structure(&first, READS);
    }
}

/// Which BSPs another's decorators stand on; Halo 4 does not read them.
fn cloned_bsps(d: &mut Digest, load: &Load<'_>) {
    const READS: &[Read] = &[Rows("structure bsps", &[Value("cloned bsp flags")])];
    if before_halo4(load) {
        d.structure(&load.root, READS);
    }
}

/// The mountain of each zone set: its override's where the row names one.
fn chocolate_mountains(d: &mut Digest, load: &Load<'_>) {
    const READS: &[Read] = &[Value("chocalate mountain")];
    if !before_halo4(load) {
        return;
    }
    d.structure(&load.root, READS);
    let mountains = elements(load.root, "chocalate mountains");
    for set in elements(load.root, "zone sets") {
        let row = set.read_int_any("chocalate mountain override").and_then(|i| usize::try_from(i).ok()).and_then(|i| mountains.get(i));
        match row {
            Some(row) => d.structure(row, READS),
            None => d.reference(None),
        }
    }
}

/// The boids each flock settles; Halo 4 draws none.
fn flocks(d: &mut Digest, load: &Load<'_>) {
    use crate::ai::ai_flocks::{FlockInstance, flock_instances_read};
    if before_halo4(load) {
        for flock in flock_instances_read(&load.root) {
            // Its name only labels it.
            d.text(&FlockInstance { name: String::new(), ..flock });
        }
    }
}

fn vehicle_light_sampling(d: &mut Digest, load: &Load<'_>) {
    const READS: &[Read] = &[Options("flags", &["big vehicle use center point for light sampling"])];
    if before_halo4(load) {
        d.structure(&load.root, READS);
    }
}

/// What the load reads of the placed objects that the placements don't hold.
fn objects(d: &mut Digest, load: &Load<'_>) {
    for layer in load.layers {
        for (kind, block) in layer.object_blocks() {
            let posed = stored_pose_block(load.model.game, kind, true).is_some();
            d.rows(elements(layer.tag_root(), block).into_iter(), if posed { POSED_OBJECT } else { OBJECT });
        }
    }
}

/// Each sound scenery's volume and distance overrides (Halo 2 on).
fn sound_scenery(d: &mut Digest, load: &Load<'_>) {
    for layer in load.layers {
        for (_, block) in layer.object_blocks().filter(|(kind, _)| *kind == ObjectType::SoundScenery) {
            for element in elements(layer.tag_root(), block) {
                d.text(&crate::sound::sound_scenery::element_sound(&element));
            }
        }
    }
}

fn before_halo4(load: &Load<'_>) -> bool {
    !matches!(load.model.game, GameId::Halo4 | GameId::Halo2Amp)
}

// ---------------------------------------------------------------------------
// Hashing

/// A [`Read`] with its name looked up: once for a block, not once for every
/// element, as a level can hold tens of thousands of decorators.
struct Bound {
    read: &'static Read,
    /// The field's index in the layout; `None` where the game has no such
    /// field.
    field: Option<usize>,
    /// The bits of the options the read names.
    mask: u64,
    /// `When`'s two lists, or a struct's fields.
    inner: [Vec<Bound>; 2],
}

fn bind(s: &TagStruct<'_>, reads: &'static [Read]) -> Vec<Bound> {
    reads
        .iter()
        .map(|read| {
            let field = match read {
                Nth(name, n) => s.fields().filter(|f| f.clean_name() == *name).nth(*n),
                Value(name) | X(name) | Options(name, _) | When(name, ..) | Struct(name, _) | Rows(name, _) | First(name, _) => s.field(name),
            };
            let bits = |options: &[&str]| {
                let found = options.iter().filter_map(|option| field.as_ref()?.option_index(option));
                found.filter(|&bit| bit < u64::BITS).fold(0, |mask, bit| mask | (1u64 << bit))
            };
            let (mask, inner) = match read {
                Options(_, options) => (bits(options), [Vec::new(), Vec::new()]),
                When(_, option, set, unset) => (bits(&[*option]), [bind(s, set), bind(s, unset)]),
                Struct(_, reads) => {
                    let inner = field.and_then(|f| f.as_struct()).map(|s| bind(&s, reads));
                    (0, [inner.unwrap_or_default(), Vec::new()])
                }
                Value(_) | Nth(..) | X(_) | Rows(..) | First(..) => (0, [Vec::new(), Vec::new()]),
            };
            Bound { read, field: field.map(|f| f.field_index()), mask, inner }
        })
        .collect()
}

#[derive(Default)]
struct Digest(DefaultHasher);

impl Digest {
    fn structure(&mut self, s: &TagStruct<'_>, reads: &'static [Read]) {
        self.fields(s, &bind(s, reads));
    }

    fn fields(&mut self, s: &TagStruct<'_>, bound: &[Bound]) {
        for b in bound {
            let Some(field) = b.field.and_then(|index| s.field_by_index(index)) else {
                self.0.write_u8(0);
                continue;
            };
            match b.read {
                Value(_) | Nth(..) => self.value(&field),
                X(_) => match field.value() {
                    Some(TagFieldData::RealPoint3d(p)) => self.reals(&[p.x]),
                    _ => self.0.write_u8(0),
                },
                Options(..) => self.0.write_u64(field.flag_bits().unwrap_or(0) & b.mask),
                When(..) => {
                    let set = field.flag_bits().unwrap_or(0) & b.mask != 0;
                    self.0.write_u8(u8::from(set));
                    self.fields(s, &b.inner[usize::from(!set)]);
                }
                Struct(..) => {
                    if let Some(inner) = field.as_struct() {
                        self.fields(&inner, &b.inner[0]);
                    }
                }
                Rows(_, reads) => {
                    if let Some(block) = field.as_block() {
                        self.rows(block.iter(), reads);
                    } else if let Some(array) = field.as_array() {
                        self.rows(array.iter(), reads);
                    }
                }
                First(_, reads) => self.rows(field.as_block().and_then(|block| block.element(0)).into_iter(), reads),
            }
        }
    }

    fn rows<'a>(&mut self, rows: impl Iterator<Item = TagStruct<'a>>, reads: &'static [Read]) {
        let mut bound: Option<Vec<Bound>> = None;
        let mut count = 0;
        for row in rows {
            self.fields(&row, bound.get_or_insert_with(|| bind(&row, reads)));
            count += 1;
        }
        self.0.write_usize(count);
    }

    fn value(&mut self, field: &TagField<'_>) {
        use TagFieldData as D;
        // Read without the option names `value` copies.
        if let Some(bits) = field.flag_bits() {
            return self.0.write_u64(bits);
        }
        if let Some(index) = field.enum_index() {
            return self.0.write_i64(index);
        }
        match field.value() {
            None => self.0.write_u8(0),
            Some(D::TagReference(r)) => self.reference(r.group_tag_and_name),
            Some(D::StringId(s) | D::OldStringId(s)) => s.string.hash(&mut self.0),
            Some(D::Real(v) | D::RealFraction(v) | D::RealSlider(v) | D::Angle(v)) => self.reals(&[v]),
            Some(D::RealPoint2d(p)) => self.reals(&[p.x, p.y]),
            Some(D::RealPoint3d(p)) => self.reals(&[p.x, p.y, p.z]),
            Some(D::RealVector3d(v)) => self.reals(&[v.i, v.j, v.k]),
            Some(D::RealQuaternion(q)) => self.reals(&[q.i, q.j, q.k, q.w]),
            Some(D::RealPlane3d(p)) => self.reals(&[p.i, p.j, p.k, p.d]),
            Some(D::RealRgbColor(c)) => self.reals(&[c.red, c.green, c.blue]),
            Some(D::RealBounds(b)) => self.reals(&[b.lower, b.upper]),
            Some(D::FractionBounds(b)) => self.reals(&[b.lower, b.upper]),
            Some(D::RgbColor(c)) => self.0.write_u32(c.0),
            Some(other) => match other.int_any() {
                Some(value) => self.0.write_i128(value),
                None => self.text(&other),
            },
        }
    }

    fn reals(&mut self, values: &[f32]) {
        for &value in values {
            // Either zero is the same number.
            self.0.write_u32(if value == 0.0 { 0 } else { value.to_bits() });
        }
    }

    /// References compare as the tag systems compare names: in any case.
    fn reference(&mut self, reference: Option<(u32, String)>) {
        match reference.filter(|(_, path)| !path.is_empty()) {
            Some((group, path)) => {
                self.0.write_u32(group);
                normalize_tag_path(&path).hash(&mut self.0);
            }
            None => self.0.write_u8(0),
        }
    }

    /// A reader's own value, by its debug text.
    fn text(&mut self, value: &impl std::fmt::Debug) {
        format!("{value:?}").hash(&mut self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::scenario_edit_sync::{level_data_change, read_document_model};
    use blam_tags::math::RealPoint3d;
    use blam_tags::test_kits::definitions_root;
    use blam_tags::{TagFile, TagReferenceData};

    const GAMES: [GameId; 7] =
        [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
    const GEN3: [GameId; 5] = [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
    const PATH: &str = r"levels\test\test";

    fn empty(game: GameId, group: &str) -> TagFile {
        TagFile::new(definitions_root().join(game.as_str()).join(format!("{group}.json"))).unwrap()
    }

    fn model(game: GameId, scenario: &TagFile) -> ScenarioModel {
        let provider = BackendTags::documents_only(game).with_document("scenario", PATH, scenario.clone());
        read_document_model(&provider, PATH).unwrap()
    }

    fn add(tag: &mut TagFile, block: &str) {
        tag.root_mut().field_path_mut(block).unwrap_or_else(|| panic!("no {block}")).as_block_mut().unwrap_or_else(|| panic!("{block} is no block")).add_element();
    }

    fn get(tag: &TagFile, path: &str) -> TagFieldData {
        tag.root().field_path(path).and_then(|f| f.value()).unwrap_or_else(|| panic!("no value at {path}"))
    }

    fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
        tag.root_mut().field_path_mut(path).unwrap_or_else(|| panic!("no {path}")).set(value).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    }

    fn set_flag(tag: &mut TagFile, path: &str, option: &str, on: bool) {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(path).unwrap_or_else(|| panic!("no {path}"));
        field.flag_mut(option).unwrap_or_else(|| panic!("{path} has no {option}")).set(on).unwrap();
    }

    fn reference(group: [u8; 4], path: &str) -> TagFieldData {
        TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())) })
    }

    /// Another value of the same type.
    fn edited(value: TagFieldData) -> TagFieldData {
        use TagFieldData as D;
        match value {
            D::TagReference(_) => reference(*b"bitm", r"edited\tag"),
            D::StringId(mut s) => {
                s.string.push_str("edited");
                D::StringId(s)
            }
            D::Real(v) => D::Real(v + 1.0),
            D::RealFraction(v) => D::RealFraction(v + 1.0),
            D::RealSlider(v) => D::RealSlider(v + 1.0),
            D::Angle(v) => D::Angle(v + 1.0),
            D::RealPoint2d(mut p) => {
                p.x += 1.0;
                D::RealPoint2d(p)
            }
            D::RealPoint3d(mut p) => {
                p.x += 1.0;
                D::RealPoint3d(p)
            }
            D::RealVector3d(mut v) => {
                v.k += 1.0;
                D::RealVector3d(v)
            }
            D::RealQuaternion(mut q) => {
                q.w += 1.0;
                D::RealQuaternion(q)
            }
            D::RealPlane3d(mut p) => {
                p.d += 1.0;
                D::RealPlane3d(p)
            }
            D::RealRgbColor(mut c) => {
                c.blue += 1.0;
                D::RealRgbColor(c)
            }
            D::RealBounds(mut b) => {
                b.upper += 1.0;
                D::RealBounds(b)
            }
            D::FractionBounds(mut b) => {
                b.upper += 1.0;
                D::FractionBounds(b)
            }
            D::RgbColor(mut c) => {
                c.0 ^= 1;
                D::RgbColor(c)
            }
            other => {
                let number = other.int_any().unwrap_or_else(|| panic!("no edit for {other:?}"));
                other.with_int(number as i64 + 1).unwrap()
            }
        }
    }

    /// One thing a table reads of a filled tag.
    enum Leaf {
        Value(String),
        /// Read only with the option of the flags field clear.
        Unless(String, String, &'static str),
        Option(String, &'static str),
    }

    /// Give every block `reads` names an element, set the options its values
    /// need, and list what it reads.
    fn fill(tag: &mut TagFile, at: &str, reads: &'static [Read], out: &mut Vec<Leaf>) {
        for read in reads {
            match read {
                Value(name) | X(name) => out.push(Leaf::Value(format!("{at}{name}"))),
                Nth(name, n) => {
                    let holder = if at.is_empty() { Some(tag.root()) } else { tag.root().descend(at.trim_end_matches('/')) };
                    let field = holder.unwrap_or_else(|| panic!("no {at}")).fields().filter(|f| f.clean_name() == *name).nth(*n);
                    let ordinal = field.unwrap_or_else(|| panic!("no {n}th {at}{name}")).ordinal();
                    out.push(Leaf::Value(format!("{at}{name}#{ordinal}")));
                }
                Options(name, options) => out.extend(options.iter().map(|option| Leaf::Option(format!("{at}{name}"), option))),
                When(name, option, set, unset) => {
                    let flags = format!("{at}{name}");
                    out.push(Leaf::Option(flags.clone(), option));
                    set_flag(tag, &flags, option, true);
                    fill(tag, at, set, out);
                    let mut other = Vec::new();
                    fill(tag, at, unset, &mut other);
                    out.extend(other.into_iter().map(|leaf| match leaf {
                        Leaf::Value(path) => Leaf::Unless(path, flags.clone(), option),
                        _ => panic!("{flags}: only values are read with an option clear"),
                    }));
                }
                Struct(name, reads) => fill(tag, &format!("{at}{name}/"), reads, out),
                Rows(name, reads) | First(name, reads) => {
                    let block = format!("{at}{name}");
                    let field = tag.root().field_path(&block).unwrap_or_else(|| panic!("no {block}"));
                    if field.as_block().is_some_and(|b| b.is_empty()) {
                        add(tag, &block);
                    }
                    fill(tag, &format!("{block}[0]/"), reads, out);
                }
            }
        }
    }

    /// Every field and option each game's tables list exists in its
    /// scenario, and an edit to it changes what its row hashes.
    #[test]
    fn every_field_a_games_level_reads_changes_its_row() {
        for game in GAMES {
            // A name a resource gives a block the scenario calls otherwise.
            let resource_only = |read: &Read| {
                matches!((game, read), (GameId::Halo2, Rows("cluster data", _) | First("decorator", _)) | (GameId::Halo3 | GameId::Halo3Odst, Rows("atmosphere palette", _)))
            };
            let blank = empty(game, "scenario");
            let mut fields = 0;
            for row in tables(game).iter().flat_map(|table| table.iter()) {
                let (Root(reads) | Layers(_, reads)) = &row.source else { continue };
                let reads: &'static [Read] = reads;
                for read in reads.iter().filter(|read| !resource_only(read)).map(std::slice::from_ref) {
                    let mut tag = blank.clone();
                    let mut leaves = Vec::new();
                    fill(&mut tag, "", read, &mut leaves);
                    let hash = |tag: &TagFile| {
                        let mut d = Digest::default();
                        d.structure(&tag.root(), read);
                        d.0.finish()
                    };
                    for leaf in leaves {
                        fields += 1;
                        let name = match &leaf {
                            Leaf::Value(path) | Leaf::Unless(path, ..) | Leaf::Option(path, _) => format!("{} {}: {path}", game.as_str(), row.label),
                        };
                        match leaf {
                            Leaf::Value(path) => {
                                let (loaded, before) = (get(&tag, &path), hash(&tag));
                                set(&mut tag, &path, edited(loaded.clone()));
                                assert_ne!(hash(&tag), before, "{name}");
                                set(&mut tag, &path, loaded);
                                assert_eq!(hash(&tag), before, "{name} put back");
                            }
                            Leaf::Unless(path, flags, option) => {
                                let loaded = get(&tag, &path);
                                let with_option = hash(&tag);
                                set(&mut tag, &path, edited(loaded.clone()));
                                assert_eq!(hash(&tag), with_option, "{name} under {option}");
                                set_flag(&mut tag, &flags, option, false);
                                let changed = hash(&tag);
                                set(&mut tag, &path, loaded);
                                assert_ne!(hash(&tag), changed, "{name}");
                                set_flag(&mut tag, &flags, option, true);
                            }
                            Leaf::Option(flags, option) => {
                                let on = tag.root().field_path(&flags).unwrap().flag(option).unwrap_or_else(|| panic!("{name} has no {option}")).is_set();
                                let before = hash(&tag);
                                set_flag(&mut tag, &flags, option, !on);
                                assert_ne!(hash(&tag), before, "{name}: {option}");
                                set_flag(&mut tag, &flags, option, on);
                            }
                        }
                    }
                }
            }
            assert!(fields > 0, "{}", game.as_str());
        }
    }

    /// The document edit, its games and the reason the level reloads for.
    #[test]
    fn an_edit_the_level_shows_reloads_it_in_every_game() {
        type Edit = fn(&mut TagFile);
        let nothing: Edit = |_| {};
        let gen3_before_4: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];
        let halo3: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst];
        let halo4: &[GameId] = &[GameId::Halo4, GameId::Halo2Amp];
        let cases: &[(&str, &[GameId], Edit, Edit)] = &[
            ("flags", &[GameId::HaloCe], nothing, |t| set_flag(t, "flags", "cortana hack", true)),
            ("flags", &[GameId::Halo2], nothing, |t| set_flag(t, "flags", "always draw sky", true)),
            ("atmospheric fog", &[GameId::Halo2], |t| add(t, "atmospheric fog palette"), |t| {
                set(t, "atmospheric fog palette[0]/spread distance", TagFieldData::Real(2.0));
            }),
            ("decorators", &[GameId::Halo2], nothing, |t| add(t, "decorators")),
            ("camera effects", &GEN3, nothing, |t| set(t, "camera effects", reference(*b"cfxs", "edited"))),
            ("atmosphere globals", &[GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp], nothing, |t| {
                set(t, "atmosphere globals", reference(*b"atgf", "edited"));
            }),
            ("atmosphere", halo3, nothing, |t| set(t, "atmospheric", reference(*b"skya", "edited"))),
            ("camera fx palette", &GEN3, |t| {
                add(t, "camera fx palette");
                set_flag(t, "camera fx palette[0]/flags", "force exposure", true);
            }, |t| set(t, "camera fx palette[0]/forced exposure", TagFieldData::Real(3.0))),
            ("type", halo3, nothing, |t| {
                let kind = get(t, "type").with_int(1).unwrap();
                set(t, "type", kind);
            }),
            ("light volumes", &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst], |t| add(t, "light volumes"), |t| {
                set(t, "light volumes[0]/light data/target point", TagFieldData::RealPoint3d(RealPoint3d { x: 4.0, y: 0.0, z: 0.0 }));
            }),
            ("light volumes", halo3, |t| add(t, "light volumes"), |t| set_flag(t, "light volumes[0]/light data/flags", "cinematic_only", true)),
            ("chocolate mountain", gen3_before_4, nothing, |t| set(t, "chocalate mountain", reference(*b"chmt", "edited"))),
            ("chocolate mountain", halo3, |t| {
                add(t, "zone sets");
                add(t, "chocalate mountains");
                set(t, "zone sets[0]/chocalate mountain override", TagFieldData::ShortBlockIndex(0));
            }, |t| set(t, "chocalate mountains[0]/chocalate mountain", reference(*b"chmt", "edited"))),
            ("flocks", gen3_before_4, |t| {
                add(t, "flocks");
                add(t, "flocks[0]/sources");
            }, |t| set(t, "flocks[0]/sources[0]/radius", TagFieldData::Real(5.0))),
            ("lighting flags", gen3_before_4, nothing, |t| set_flag(t, "flags", "big vehicle use center point for light sampling", true)),
            ("cloned BSP flags", gen3_before_4, |t| add(t, "structure bsps"), |t| {
                let flags = get(t, "structure bsps[0]/cloned bsp flags").with_int(1).unwrap();
                set(t, "structure bsps[0]/cloned bsp flags", flags);
            }),
            ("decorator transform", &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4], |t| add(t, "decorators"), |t| {
                let offset = edited(get(t, "decorators[0]/global offset"));
                set(t, "decorators[0]/global offset", offset);
            }),
            ("light airprobes and stored poses", &GEN3, |t| add(t, "scenery"), |t| {
                let name = edited(get(t, "scenery[0]/object data/light airprobe name"));
                set(t, "scenery[0]/object data/light airprobe name", name);
            }),
            ("light airprobes and stored poses", &GEN3, |t| {
                add(t, "crates");
                add(t, "crates[0]/object data/node orientations");
            }, |t| set(t, "crates[0]/object data/node orientations[0]/node count", TagFieldData::ShortInteger(2))),
            ("sound scenery", &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp], |t| {
                add(t, "sound scenery");
            }, |t| {
                let bounds = blam_tags::math::AngleBounds { lower: 0.5, upper: 1.0 };
                set(t, "sound scenery[0]/sound_scenery/override cone angle bounds", TagFieldData::AngleBounds(bounds));
            }),
            ("atmosphere dumplings", &[GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp], |t| add(t, "atmosphere dumplings"), |t| {
                set(t, "atmosphere dumplings[0]/dumpling/height", TagFieldData::Real(9.0));
            }),
            ("acoustic sectors", &[GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp], |t| add(t, "acoustic sectors"), |t| {
                set(t, "acoustic sectors[0]/height", TagFieldData::Real(9.0));
            }),
            ("sky clear color", halo4, nothing, |t| set(t, "map id", TagFieldData::LongInteger(12000))),
            ("decal bucket sizes", halo4, |t| {
                add(t, "decals");
                add(t, "decal palette");
                set(t, "decal palette[0]/reference", reference(*b"decs", "splat"));
                set(t, "decals[0]/decal palette index", TagFieldData::ShortBlockIndex(0));
            }, |t| set(t, "decal palette[0]/max static bucket size", TagFieldData::LongInteger(64))),
        ];
        for &(label, games, start, edit) in cases {
            for &game in games {
                let mut tag = empty(game, "scenario");
                start(&mut tag);
                let loaded = model(game, &tag);
                assert_eq!(level_data_change(&loaded, &model(game, &tag)), None, "{} {label}: read again", game.as_str());
                edit(&mut tag);
                assert_eq!(level_data_change(&loaded, &model(game, &tag)), Some(label), "{}", game.as_str());
            }
        }
    }

    #[test]
    fn an_edit_the_level_does_not_show_reloads_nothing() {
        type Edit = fn(&mut TagFile);
        let halo3: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst];
        let halo4: &[GameId] = &[GameId::Halo4, GameId::Halo2Amp];
        let gen3_before_4: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];
        let cases: &[(&str, &[GameId], Edit, Edit)] = &[
            ("a start location", &GAMES, |t| add(t, "player starting locations"), |t| {
                set(t, "player starting locations[0]/position", TagFieldData::RealPoint3d(RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }));
            }),
            ("a reference's letter case", &GEN3, |t| {
                set(t, "camera effects", reference(*b"cfxs", r"levels\sky"));
                set(t, "global screen effect", reference(*b"efsc", r"levels\sky"));
            }, |t| {
                set(t, "camera effects", reference(*b"cfxs", r"Levels\Sky"));
                set(t, "global screen effect", reference(*b"efsc", r"Levels\Sky"));
            }),
            ("a fog palette's name", &[GameId::Halo2], |t| add(t, "atmospheric fog palette"), |t| {
                let name = edited(get(t, "atmospheric fog palette[0]/name"));
                set(t, "atmospheric fog palette[0]/name", name);
            }),
            ("a camera fx palette's name", &GEN3, |t| add(t, "camera fx palette"), |t| {
                let name = edited(get(t, "camera fx palette[0]/name"));
                set(t, "camera fx palette[0]/name", name);
            }),
            ("an exposure with its flag clear", &GEN3, |t| add(t, "camera fx palette"), |t| {
                set(t, "camera fx palette[0]/forced exposure", TagFieldData::Real(3.0));
            }),
            ("a bloom override ODST never reads", &[GameId::Halo3Odst], |t| add(t, "camera fx palette"), |t| {
                set_flag(t, "camera fx palette[0]/flags", "override inherent bloom", true);
            }),
            ("a mountain no zone set picks", halo3, |t| {
                add(t, "zone sets");
                add(t, "chocalate mountains");
            }, |t| set(t, "chocalate mountains[0]/chocalate mountain", reference(*b"chmt", "edited"))),
            ("a flock's name", gen3_before_4, |t| add(t, "flocks"), |t| {
                let name = edited(get(t, "flocks[0]/flock name"));
                set(t, "flocks[0]/flock name", name);
            }),
            ("a flock Halo 4 draws none of", halo4, |_| {}, |t| add(t, "flocks")),
            ("another map id", halo4, |_| {}, |t| set(t, "map id", TagFieldData::LongInteger(7))),
            ("the bucket of a decal nothing places", halo4, |t| add(t, "decal palette"), |t| {
                set(t, "decal palette[0]/max static bucket size", TagFieldData::LongInteger(64));
            }),
            ("a decorator's origin before the editor moved it", &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4], |t| {
                add(t, "decorators");
                add(t, "decorators[0]/sets");
                add(t, "decorators[0]/sets[0]/placements");
            }, |t| {
                let point = TagFieldData::RealPoint3d(RealPoint3d { x: 8.0, y: 0.0, z: 0.0 });
                set(t, "decorators[0]/sets[0]/placements[0]/original point", point);
            }),
        ];
        for &(name, games, start, edit) in cases {
            for &game in games {
                let mut tag = empty(game, "scenario");
                start(&mut tag);
                let loaded = model(game, &tag);
                edit(&mut tag);
                assert_eq!(level_data_change(&loaded, &model(game, &tag)), None, "{}: {name}", game.as_str());
            }
        }
    }

    /// Reach's dumplings come from the resource the scenario names, so an
    /// edit there shows and one to the scenario's own block does not.
    #[test]
    fn reach_dumplings_follow_the_resource_that_replaces_them() {
        const SPLIT: &str = "scenario resources[0]/new split resources";
        let game = GameId::HaloReach;
        let mut scenario = empty(game, "scenario");
        add(&mut scenario, "scenario resources");
        add(&mut scenario, SPLIT);
        add(&mut scenario, "atmosphere dumplings");
        set(&mut scenario, &format!("{SPLIT}[0]/dumpling reference resource"), reference(*b"dmp*", "dumplings"));
        let mut resource = empty(game, "scenario_dumplings_resource");
        add(&mut resource, "atmosphere dumplings");
        let read = |scenario: &TagFile, resource: &TagFile| {
            let provider = BackendTags::documents_only(game)
                .with_document("scenario", PATH, scenario.clone())
                .with_document("scenario_dumplings_resource", "dumplings", resource.clone());
            read_document_model(&provider, PATH).unwrap()
        };
        let loaded = read(&scenario, &resource);
        let height = "atmosphere dumplings[0]/dumpling/height";
        set(&mut scenario, height, TagFieldData::Real(2.0));
        assert_eq!(level_data_change(&loaded, &read(&scenario, &resource)), None);
        set(&mut resource, height, TagFieldData::Real(2.0));
        assert_eq!(level_data_change(&loaded, &read(&scenario, &resource)), Some("atmosphere dumplings"));
    }
}
