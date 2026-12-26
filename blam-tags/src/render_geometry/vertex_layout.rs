//! The one table of vertex layouts of tag geometry, and the only place that
//! knows how a value becomes bytes and back.
//!
//! Every reader hands its vertices over as [`VertexIn`]; `pack_vertex` writes
//! the layout's bytes, `pack_stream` those of the data that lies beside the
//! vertex. Reach is packed as its Sapien packs it, so its drawn values have
//! the game's rounding; the other games keep the tag's floats, and only
//! formats that hold their numbers exactly are narrower.

use crate::math::floating_point_tools::{f32_to_half, half_to_f32};

/// A vertex attribute's format: the renderer's own list, so layouts hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Float16x2,
    Float16x4,
    Unorm8x4,
    Snorm8x4,
    Snorm16x2,
    Snorm16x4,
    Unorm16x2,
    Unorm16x4,
    Uint8x4,
    Uint16x4,
    Uint32,
}

impl VertexFormat {
    /// Bytes of one attribute.
    pub const fn size(self) -> u32 {
        match self {
            Self::Float32
            | Self::Float16x2
            | Self::Unorm8x4
            | Self::Snorm8x4
            | Self::Snorm16x2
            | Self::Unorm16x2
            | Self::Uint8x4
            | Self::Uint32 => 4,
            Self::Float32x2 | Self::Float16x4 | Self::Snorm16x4 | Self::Unorm16x4 | Self::Uint16x4 => 8,
            Self::Float32x3 => 12,
            Self::Float32x4 => 16,
        }
    }
}

/// `semantic` in the shaders' spelling with its index: `TEXCOORD1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexElement {
    pub semantic: &'static str,
    pub format: VertexFormat,
    pub offset: u32,
}

/// The attributes of one vertex buffer, without gaps, in order of offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexTable {
    pub stride: u32,
    pub elements: &'static [VertexElement],
}

impl VertexTable {
    /// A table whose offsets and formats do not add up to its stride does not
    /// compile: every table here is a constant.
    const fn new(stride: u32, elements: &'static [VertexElement]) -> Self {
        let mut end = 0;
        let mut at = 0;
        while at < elements.len() {
            assert!(elements[at].offset == end, "a vertex table has a gap or an overlap");
            end += elements[at].format.size();
            at += 1;
        }
        assert!(end == stride, "a vertex table does not fill its stride");
        Self { stride, elements }
    }

    const fn find(&self, semantic: &str) -> Option<VertexElement> {
        let mut at = 0;
        while at < self.elements.len() {
            if same_text(self.elements[at].semantic, semantic) {
                return Some(self.elements[at]);
            }
            at += 1;
        }
        None
    }
}

/// `a == b`, which a constant cannot ask of two strings.
const fn same_text(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut at = 0;
    while at < a.len() {
        if a[at] != b[at] {
            return false;
        }
        at += 1;
    }
    true
}

/// A table's rows: semantic, format, offset.
macro_rules! elements {
    ($($semantic:literal $format:ident $offset:literal),+ $(,)?) => {
        &[$(VertexElement { semantic: $semantic, format: VertexFormat::$format, offset: $offset }),+]
    };
}

/// `POSITION0` is three floats at offset 0 in every one; where the layout has
/// a use for a fourth, it follows them. The lightmap coordinates of levels
/// are never in here: they are [`VertexStream::LightmapUv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelVertexLayout {
    /// 32: position, normal, `TEXCOORD0`. The plain look, collision and
    /// physics meshes.
    Plain,
    /// 68: position, normal, binormal, tangent, `TEXCOORD0`, `NORMAL1`
    /// (incident radiosity).
    Halo1Structure,
    /// 56: position, normal, `TEXCOORD0`, tangent, binormal. Halo 2, 3, ODST
    /// levels.
    World,
    /// 40: position with `handedness` in w, normal `Snorm16x4`, `TEXCOORD0`,
    /// tangent `Snorm16x4`, as Sapien packs (0x140B9EEE0, table
    /// 0x1423C84B0). `TEXCOORD0` holds the value after the game's packing:
    /// `world` vertices half floats (0x140B9F560 case 15), `rigid` ones
    /// 16-bit steps over the mesh's own bounds, cut off and not rounded
    /// (0x1405B8240). Normals: 0x1405B81A0. Instances with a baked position
    /// offset keep this layout.
    ReachWorld,
    /// 64: position with vertex alpha in w, normal with 1.0, `TEXCOORD0`
    /// (rounded, H4 0x140C20940, H2A 0x140C1F5D0), `TEXCOORD5` (second set),
    /// tangent with sign in w.
    Halo4World,
    /// 80: position, normal, `TEXCOORD0`, tangent, binormal, `BLENDINDICES0`
    /// `Float16x4`, `BLENDWEIGHT0`. CE, H2, H3, ODST objects, CE transparent
    /// structure parts (weights 0).
    Skinned,
    /// 64: `ReachWorld` with indices `Float16x4` and weights.
    ReachSkinned,
    /// 88: as `Halo4World` with indices and weights.
    Halo4Skinned,
}

/// One layout: its table and where the view finds a value in it.
struct Layout {
    table: VertexTable,
    places: VertexPlaces,
}

impl Layout {
    const fn new(stride: u32, elements: &'static [VertexElement]) -> Self {
        let table = VertexTable::new(stride, elements);
        Self { places: VertexPlaces::of(&table), table }
    }
}

/// The attributes a CPU reader asks for by vertex, looked up once by
/// semantic. `None`: the layout does not have it.
#[derive(Clone, Copy)]
pub(super) struct VertexPlaces {
    pub(super) normal: Option<VertexElement>,
    pub(super) texcoord: Option<VertexElement>,
    pub(super) tangent: Option<VertexElement>,
    pub(super) binormal: Option<VertexElement>,
    /// Halo CE structures: the incident radiosity.
    pub(super) radiosity: Option<VertexElement>,
    pub(super) node_indices: Option<VertexElement>,
    pub(super) node_weights: Option<VertexElement>,
}

impl VertexPlaces {
    const fn of(table: &VertexTable) -> Self {
        Self {
            normal: table.find("NORMAL0"),
            texcoord: table.find("TEXCOORD0"),
            tangent: table.find("TANGENT0"),
            binormal: table.find("BINORMAL0"),
            radiosity: table.find("NORMAL1"),
            node_indices: table.find("BLENDINDICES0"),
            node_weights: table.find("BLENDWEIGHT0"),
        }
    }
}

const PLAIN: Layout = Layout::new(32, elements!["POSITION0" Float32x3 0, "NORMAL0" Float32x3 12, "TEXCOORD0" Float32x2 24]);

const HALO1_STRUCTURE: Layout = Layout::new(
    68,
    elements![
        "POSITION0" Float32x3 0,
        "NORMAL0" Float32x3 12,
        "BINORMAL0" Float32x3 24,
        "TANGENT0" Float32x3 36,
        "TEXCOORD0" Float32x2 48,
        "NORMAL1" Float32x3 56,
    ],
);

const WORLD: Layout = Layout::new(
    56,
    elements![
        "POSITION0" Float32x3 0,
        "NORMAL0" Float32x3 12,
        "TEXCOORD0" Float32x2 24,
        "TANGENT0" Float32x3 32,
        "BINORMAL0" Float32x3 44,
    ],
);

const REACH_WORLD: Layout = Layout::new(
    40,
    elements![
        "POSITION0" Float32x4 0,
        "NORMAL0" Snorm16x4 16,
        "TEXCOORD0" Float32x2 24,
        "TANGENT0" Snorm16x4 32,
    ],
);

const HALO4_WORLD: Layout = Layout::new(
    64,
    elements![
        "POSITION0" Float32x4 0,
        "NORMAL0" Float32x4 16,
        "TEXCOORD0" Float32x2 32,
        "TEXCOORD5" Float32x2 40,
        "TANGENT0" Float32x4 48,
    ],
);

const SKINNED: Layout = Layout::new(
    80,
    elements![
        "POSITION0" Float32x3 0,
        "NORMAL0" Float32x3 12,
        "TEXCOORD0" Float32x2 24,
        "TANGENT0" Float32x3 32,
        "BINORMAL0" Float32x3 44,
        "BLENDINDICES0" Float16x4 56,
        "BLENDWEIGHT0" Float32x4 64,
    ],
);

const REACH_SKINNED: Layout = Layout::new(
    64,
    elements![
        "POSITION0" Float32x4 0,
        "NORMAL0" Snorm16x4 16,
        "TEXCOORD0" Float32x2 24,
        "TANGENT0" Snorm16x4 32,
        "BLENDINDICES0" Float16x4 40,
        "BLENDWEIGHT0" Float32x4 48,
    ],
);

const HALO4_SKINNED: Layout = Layout::new(
    88,
    elements![
        "POSITION0" Float32x4 0,
        "NORMAL0" Float32x4 16,
        "TEXCOORD0" Float32x2 32,
        "TEXCOORD5" Float32x2 40,
        "TANGENT0" Float32x4 48,
        "BLENDINDICES0" Float16x4 64,
        "BLENDWEIGHT0" Float32x4 72,
    ],
);

impl LevelVertexLayout {
    const fn layout(self) -> &'static Layout {
        match self {
            Self::Plain => &PLAIN,
            Self::Halo1Structure => &HALO1_STRUCTURE,
            Self::World => &WORLD,
            Self::ReachWorld => &REACH_WORLD,
            Self::Halo4World => &HALO4_WORLD,
            Self::Skinned => &SKINNED,
            Self::ReachSkinned => &REACH_SKINNED,
            Self::Halo4Skinned => &HALO4_SKINNED,
        }
    }

    pub const fn table(self) -> &'static VertexTable {
        &self.layout().table
    }

    /// Bytes of one vertex.
    pub const fn stride(self) -> u32 {
        self.table().stride
    }

    /// Whether a vertex names nodes and weights.
    pub const fn is_skinned(self) -> bool {
        match self {
            Self::Skinned | Self::ReachSkinned | Self::Halo4Skinned => true,
            Self::Plain | Self::Halo1Structure | Self::World | Self::ReachWorld | Self::Halo4World => false,
        }
    }

    pub(super) const fn places(self) -> &'static VertexPlaces {
        &self.layout().places
    }

    /// 1 or -1: the binormal of a layout without one is
    /// `cross(normal, tangent)` times this, as the shaders make it. `vertex`
    /// is one vertex of this layout.
    pub(super) fn side(self, vertex: &[u8]) -> f32 {
        match self {
            // Stored 0 or 1; the shader takes it times 2 minus 1.
            Self::ReachWorld | Self::ReachSkinned => {
                let position = unpack(VertexFormat::Float32x4, vertex);
                position[3] * 2.0 - 1.0
            }
            Self::Halo4World | Self::Halo4Skinned => match self.places().tangent {
                Some(tangent) => unpack_at(tangent, vertex)[3],
                None => 1.0,
            },
            Self::Plain | Self::Halo1Structure | Self::World | Self::Skinned => 1.0,
        }
    }
}

/// Data beside the vertex, one element a vertex, or one for all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexStream {
    /// `TEXCOORD1` f2, 8 bytes. Every game with lightmaps but Reach, level
    /// meshes.
    LightmapUv,
    /// Reach: `TEXCOORD1` as `Unorm16x2`, cut off, 4 bytes (0x140B9EEE0,
    /// declaration 4).
    ReachLightmapUv,
    /// H3, ODST: `TEXCOORD3..7` as five `Unorm8x4`, 20 bytes. A vertex
    /// without a probe gets 0.5, which eight bits do not hold: a mesh with
    /// one uses `Halo3LightWide`.
    Halo3Light,
    /// H3, ODST: `TEXCOORD3..7` as five `Float32x4`, 80 bytes.
    Halo3LightWide,
    /// H2 level: `TEXCOORD1` lightmap, `TEXCOORD2` incident direction,
    /// `COLOR0`, 32 bytes.
    Halo2Light,
    /// H2 level: `BLENDINDICES0` 0 and `BLENDWEIGHT0` (1,0,0,0), 32 bytes,
    /// one for the whole draw.
    Halo2Bones,
    /// H2 objects: `TEXCOORD1` the vertex's cluster, `TEXCOORD2` its four
    /// weights, 20 bytes.
    Halo2Prt,
    /// `BLENDWEIGHT1`, one term, 4 bytes.
    PrtAmbient,
    /// `BLENDWEIGHT1`, four terms, 16 bytes.
    PrtLinear,
    /// `BLENDWEIGHT1..3`, three terms each, 36 bytes.
    PrtQuadratic,
    /// H3, ODST: `TEXCOORD3`, 12 bytes, which is what
    /// `static_per_vertex_color_vs` reads in the shader source of both kits
    /// (`shaders\entry_points_fx`, `shaders\entry_points`).
    VertexColor,
    /// Reach: `TEXCOORD3`, 12 bytes.
    ReachVertexColor,
    /// Halo 4, H2A: `POSITION1` and `NORMAL1`, 32 bytes, what a moving face
    /// adds to the vertex. Their fourth components are its tension and
    /// stretch. No tag holds it: the game works it out for every frame (Halo 4
    /// Sapien 0x140C7A060).
    Blendshape,
}

const LIGHTMAP_UV: VertexTable = VertexTable::new(8, elements!["TEXCOORD1" Float32x2 0]);

const REACH_LIGHTMAP_UV: VertexTable = VertexTable::new(4, elements!["TEXCOORD1" Unorm16x2 0]);

const HALO3_LIGHT: VertexTable = VertexTable::new(
    20,
    elements![
        "TEXCOORD3" Unorm8x4 0,
        "TEXCOORD4" Unorm8x4 4,
        "TEXCOORD5" Unorm8x4 8,
        "TEXCOORD6" Unorm8x4 12,
        "TEXCOORD7" Unorm8x4 16,
    ],
);

const HALO3_LIGHT_WIDE: VertexTable = VertexTable::new(
    80,
    elements![
        "TEXCOORD3" Float32x4 0,
        "TEXCOORD4" Float32x4 16,
        "TEXCOORD5" Float32x4 32,
        "TEXCOORD6" Float32x4 48,
        "TEXCOORD7" Float32x4 64,
    ],
);

const HALO2_LIGHT: VertexTable =
    VertexTable::new(32, elements!["TEXCOORD1" Float32x2 0, "TEXCOORD2" Float32x3 8, "COLOR0" Float32x3 20]);

const HALO2_BONES: VertexTable = VertexTable::new(32, elements!["BLENDINDICES0" Float32x4 0, "BLENDWEIGHT0" Float32x4 16]);

const HALO2_PRT: VertexTable = VertexTable::new(20, elements!["TEXCOORD1" Float32 0, "TEXCOORD2" Float32x4 4]);

const PRT_AMBIENT: VertexTable = VertexTable::new(4, elements!["BLENDWEIGHT1" Float32 0]);

const PRT_LINEAR: VertexTable = VertexTable::new(16, elements!["BLENDWEIGHT1" Float32x4 0]);

const PRT_QUADRATIC: VertexTable = VertexTable::new(
    36,
    elements!["BLENDWEIGHT1" Float32x3 0, "BLENDWEIGHT2" Float32x3 12, "BLENDWEIGHT3" Float32x3 24],
);

const BLENDSHAPE: VertexTable = VertexTable::new(32, elements!["POSITION1" Float32x4 0, "NORMAL1" Float32x4 16]);

const PAINTED_COLOR: VertexTable = VertexTable::new(12, elements!["TEXCOORD3" Float32x3 0]);

impl VertexStream {
    /// `Halo2Bones`: one element for the whole draw.
    pub const fn table(self) -> &'static VertexTable {
        match self {
            Self::LightmapUv => &LIGHTMAP_UV,
            Self::ReachLightmapUv => &REACH_LIGHTMAP_UV,
            Self::Halo3Light => &HALO3_LIGHT,
            Self::Halo3LightWide => &HALO3_LIGHT_WIDE,
            Self::Halo2Light => &HALO2_LIGHT,
            Self::Halo2Bones => &HALO2_BONES,
            Self::Halo2Prt => &HALO2_PRT,
            Self::PrtAmbient => &PRT_AMBIENT,
            Self::PrtLinear => &PRT_LINEAR,
            Self::PrtQuadratic => &PRT_QUADRATIC,
            Self::VertexColor | Self::ReachVertexColor => &PAINTED_COLOR,
            Self::Blendshape => &BLENDSHAPE,
        }
    }

    /// Whether all vertices read the same element.
    pub const fn is_constant(self) -> bool {
        matches!(self, Self::Halo2Bones)
    }

    /// Where a level mesh's own lightmap coordinates lie. The `TEXCOORD1` of
    /// a transfer stream is a cluster number.
    pub(super) const fn lightmap_texcoord(self) -> Option<VertexElement> {
        match self {
            Self::LightmapUv | Self::ReachLightmapUv | Self::Halo2Light => self.table().find("TEXCOORD1"),
            Self::Halo3Light
            | Self::Halo3LightWide
            | Self::Halo2Bones
            | Self::Halo2Prt
            | Self::PrtAmbient
            | Self::PrtLinear
            | Self::PrtQuadratic
            | Self::VertexColor
            | Self::ReachVertexColor
            | Self::Blendshape => None,
        }
    }

    /// Where the vertex's color lies, painted or of its light.
    pub(super) const fn color(self) -> Option<VertexElement> {
        match self {
            Self::VertexColor | Self::ReachVertexColor => self.table().find("TEXCOORD3"),
            Self::Halo2Light => self.table().find("COLOR0"),
            Self::LightmapUv
            | Self::ReachLightmapUv
            | Self::Halo3Light
            | Self::Halo3LightWide
            | Self::Halo2Bones
            | Self::Halo2Prt
            | Self::PrtAmbient
            | Self::PrtLinear
            | Self::PrtQuadratic
            | Self::Blendshape => None,
        }
    }
}

/// Everything a vertex can have, on the stack. Fields that the layout does
/// not hold are ignored.
#[derive(Clone, Copy, Debug, Default)]
pub struct VertexIn {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
    pub tangent: [f32; 3],
    pub binormal: [f32; 3],
    /// Halo 4's second set.
    pub texcoord1: [f32; 2],
    pub lightmap_texcoord: [f32; 2],
    /// The painted color; Halo 2 the light's color, Halo CE structures the
    /// incident radiosity.
    pub color: [f32; 3],
    /// Halo 4's vertex alpha.
    pub alpha: f32,
    /// Halo 2: the direction the light comes from.
    pub incident: [f32; 3],
    pub nodes: [u8; 4],
    pub weights: [f32; 4],
    /// Baked transfer, as many terms as the stream takes. Halo 2: the
    /// cluster, then four weights.
    pub prt: [f32; 9],
}

/// What the game does to `TEXCOORD0` when it packs a mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TexcoordRounding {
    #[default]
    None,
    /// `world` vertices of Reach, H4, H2A: through a half float, halves away
    /// from zero.
    Half,
    /// Reach's `rigid` and `skinned` vertices: 65,535 steps over the mesh's
    /// own bounds, cut off (0x1405B8240).
    Steps { low: [f32; 2], size: [f32; 2] },
}

impl TexcoordRounding {
    /// The value the shader sees after the stored form is expanded.
    fn apply(&self, texcoord: [f32; 2]) -> [f32; 2] {
        match self {
            Self::None => texcoord,
            Self::Half => texcoord.map(through_half),
            Self::Steps { low, size } => {
                [through_steps(texcoord[0], low[0], size[0]), through_steps(texcoord[1], low[1], size[1])]
            }
        }
    }
}

/// Value seen by the shader after the PC world vertex writer stores a
/// component of `TEXCOORD0` as binary16 (Reach Sapien 0x140B9F560 →
/// 0x1404FDC10). Halfway values round away from zero, including subnormals.
fn through_half(value: f32) -> f32 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 255) as i32 - 112;
    let mantissa = bits & 0x7f_ffff;
    let magnitude = match exponent {
        ..=-11 => return 0.0,
        -10..=0 => {
            let denormal = (mantissa | 0x80_0000) >> (1 - exponent);
            (denormal + 0x1000) >> 13
        }
        // Addition also carries a rounded significand into the exponent.
        1..=30 => ((exponent as u32) << 10) + ((mantissa + 0x1000) >> 13),
        143 if mantissa != 0 => 0x7c02 | (bits & 1),
        _ => 0x7c00,
    };
    half_to_f32(sign | magnitude as u16)
}

/// `value` as its 16-bit step between `low` and `low + size`. Bounds without
/// an extent have one value.
///
/// The game cuts the stored fraction, of which `value` is `fraction * size +
/// low`. Taking that apart again gives the game's step but for 4 of 43,314
/// values measured in 40 of the kit's object models, which are one off.
fn through_steps(value: f32, low: f32, size: f32) -> f32 {
    if size == 0.0 {
        return low;
    }
    f32::from(unorm16((value - low) / size)) / 65_535.0 * size + low
}

/// `value` between `low` and `high`; not a number becomes `low`, as the
/// games' `maxss` and `minss` leave it (`f32::clamp` would keep it).
fn cut(value: f32, low: f32, high: f32) -> f32 {
    value.max(low).min(high)
}

/// Reach Sapien 0x1405B8240: 65,535 steps, cut off.
fn unorm16(value: f32) -> u16 {
    (cut(value, 0.0, 1.0) * 65_535.0).floor() as u16
}

/// Reach Sapien 0x1405B81A0: 32,767.5 steps to either side, rounded down. 1 is
/// 32,767, 0 is 0, -1 is -32,768.
fn snorm16(value: f32) -> i16 {
    (cut(value, -1.0, 1.0) * 32_767.5).floor() as i16
}

/// Reach Sapien 0x1405B8150: a node weight goes through a byte, halves up.
fn byte_weight(weight: f32) -> f32 {
    (cut(weight, 0.0, 1.0) * 255.0 + 0.5).floor() / 255.0
}

/// Writes one element after the other.
struct Packer<'a> {
    rest: &'a mut [u8],
}

impl Packer<'_> {
    fn bytes<const N: usize>(&mut self, bytes: [u8; N]) {
        let (here, rest) = std::mem::take(&mut self.rest).split_at_mut(N);
        here.copy_from_slice(&bytes);
        self.rest = rest;
    }

    fn reals<const N: usize>(&mut self, values: [f32; N]) {
        for value in values {
            self.bytes(value.to_le_bytes());
        }
    }

    /// Four 16-bit values, the last one 0 (0x140B9F8F0 case 8).
    fn snorm16x4(&mut self, value: [f32; 3]) {
        for component in value {
            self.bytes(snorm16(component).to_le_bytes());
        }
        self.bytes([0; 2]);
    }

    fn world(&mut self, vertex: &VertexIn, texcoord: [f32; 2]) {
        self.reals(vertex.position);
        self.reals(vertex.normal);
        self.reals(texcoord);
        self.reals(vertex.tangent);
        self.reals(vertex.binormal);
    }

    fn reach_world(&mut self, vertex: &VertexIn, texcoord: [f32; 2]) {
        self.reals(vertex.position);
        self.reals([if is_mirrored(vertex) { 0.0 } else { 1.0 }]);
        self.snorm16x4(vertex.normal);
        self.reals(texcoord);
        self.snorm16x4(vertex.tangent);
    }

    fn halo4_world(&mut self, vertex: &VertexIn, texcoord: [f32; 2]) {
        self.reals(vertex.position);
        // Cut as the vertex is packed (H4 Xbox 360 0x83ACD7C0).
        self.reals([cut(vertex.alpha, 0.0, 1.0)]);
        self.reals(vertex.normal);
        self.reals([1.0]);
        self.reals(texcoord);
        self.reals(vertex.texcoord1);
        self.reals(vertex.tangent);
        self.reals([if is_mirrored(vertex) { -1.0 } else { 1.0 }]);
    }

    /// Node numbers are whole and below 256, which a half float holds
    /// exactly. They are floats because the shaders declare them so.
    fn bones(&mut self, nodes: [u8; 4], weights: [f32; 4]) {
        for node in nodes {
            self.bytes(f32_to_half(f32::from(node)).to_le_bytes());
        }
        self.reals(weights);
    }
}

/// Whether the binormal points against `cross(normal, tangent)`.
fn is_mirrored(vertex: &VertexIn) -> bool {
    let across = cross(vertex.normal, vertex.tangent);
    across[0] * vertex.binormal[0] + across[1] * vertex.binormal[1] + across[2] * vertex.binormal[2] < 0.0
}

pub(super) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// `out`: `layout.stride()` bytes.
pub(crate) fn pack_vertex(layout: LevelVertexLayout, rounding: &TexcoordRounding, vertex: &VertexIn, out: &mut [u8]) {
    debug_assert_eq!(out.len(), layout.stride() as usize);
    let texcoord = rounding.apply(vertex.texcoord);
    let mut out = Packer { rest: out };
    match layout {
        LevelVertexLayout::Plain => {
            out.reals(vertex.position);
            out.reals(vertex.normal);
            out.reals(texcoord);
        }
        LevelVertexLayout::Halo1Structure => {
            out.reals(vertex.position);
            out.reals(vertex.normal);
            out.reals(vertex.binormal);
            out.reals(vertex.tangent);
            out.reals(texcoord);
            out.reals(vertex.color);
        }
        LevelVertexLayout::World => out.world(vertex, texcoord),
        LevelVertexLayout::ReachWorld => out.reach_world(vertex, texcoord),
        LevelVertexLayout::Halo4World => out.halo4_world(vertex, texcoord),
        LevelVertexLayout::Skinned => {
            out.world(vertex, texcoord);
            out.bones(vertex.nodes, vertex.weights);
        }
        LevelVertexLayout::ReachSkinned => {
            out.reach_world(vertex, texcoord);
            out.bones(vertex.nodes, vertex.weights.map(byte_weight));
        }
        LevelVertexLayout::Halo4Skinned => {
            out.halo4_world(vertex, texcoord);
            out.bones(vertex.nodes, vertex.weights);
        }
    }
}

/// Packs one vertex's auxiliary data. `out` must be one stream element wide
/// ([`VertexStream::table`]'s stride).
pub fn pack_stream(stream: VertexStream, vertex: &VertexIn, out: &mut [u8]) {
    debug_assert_eq!(out.len(), stream.table().stride as usize);
    let mut out = Packer { rest: out };
    match stream {
        VertexStream::LightmapUv => out.reals(vertex.lightmap_texcoord),
        VertexStream::ReachLightmapUv => {
            for component in vertex.lightmap_texcoord {
                out.bytes(unorm16(component).to_le_bytes());
            }
        }
        // What a vertex without a probe gets: the values themselves come from
        // the lightmap tag and not from a vertex of the mesh.
        VertexStream::Halo3Light => out.bytes([128; 20]),
        VertexStream::Halo3LightWide => out.reals([0.5; 20]),
        VertexStream::Halo2Light => {
            out.reals(vertex.lightmap_texcoord);
            out.reals(vertex.incident);
            out.reals(vertex.color);
        }
        VertexStream::Halo2Bones => out.reals([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        VertexStream::Halo2Prt => {
            let [cluster, a, b, c, d, ..] = vertex.prt;
            out.reals([cluster, a, b, c, d]);
        }
        VertexStream::PrtAmbient => out.reals([vertex.prt[0]]),
        VertexStream::PrtLinear => {
            let [a, b, c, d, ..] = vertex.prt;
            out.reals([a, b, c, d]);
        }
        VertexStream::PrtQuadratic => out.reals(vertex.prt),
        VertexStream::VertexColor | VertexStream::ReachVertexColor => out.reals(vertex.color),
        // A face at rest.
        VertexStream::Blendshape => out.reals([0.0; 8]),
    }
}

/// As the GPU reads it; missing components are 0, 0, 0, 1.
pub(crate) fn unpack(format: VertexFormat, bytes: &[u8]) -> [f32; 4] {
    match format {
        VertexFormat::Float32 => components(bytes, 1, f32::from_le_bytes),
        VertexFormat::Float32x2 => components(bytes, 2, f32::from_le_bytes),
        VertexFormat::Float32x3 => components(bytes, 3, f32::from_le_bytes),
        VertexFormat::Float32x4 => components(bytes, 4, f32::from_le_bytes),
        VertexFormat::Float16x2 => components(bytes, 2, |half| half_to_f32(u16::from_le_bytes(half))),
        VertexFormat::Float16x4 => components(bytes, 4, |half| half_to_f32(u16::from_le_bytes(half))),
        VertexFormat::Unorm8x4 => components(bytes, 4, |[byte]| f32::from(byte) / 255.0),
        VertexFormat::Snorm8x4 => components(bytes, 4, |byte| (f32::from(i8::from_le_bytes(byte)) / 127.0).max(-1.0)),
        VertexFormat::Snorm16x2 => components(bytes, 2, expand_snorm16),
        VertexFormat::Snorm16x4 => components(bytes, 4, expand_snorm16),
        VertexFormat::Unorm16x2 => components(bytes, 2, |word| f32::from(u16::from_le_bytes(word)) / 65_535.0),
        VertexFormat::Unorm16x4 => components(bytes, 4, |word| f32::from(u16::from_le_bytes(word)) / 65_535.0),
        VertexFormat::Uint8x4 => components(bytes, 4, |[byte]| f32::from(byte)),
        VertexFormat::Uint16x4 => components(bytes, 4, |word| f32::from(u16::from_le_bytes(word))),
        VertexFormat::Uint32 => components(bytes, 1, |value| u32::from_le_bytes(value) as f32),
    }
}

/// -32,768 and -32,767 are both -1.
fn expand_snorm16(word: [u8; 2]) -> f32 {
    (f32::from(i16::from_le_bytes(word)) / 32_767.0).max(-1.0)
}

/// `count` components of `N` bytes each.
fn components<const N: usize>(bytes: &[u8], count: usize, value: impl Fn([u8; N]) -> f32) -> [f32; 4] {
    let mut out = [0.0, 0.0, 0.0, 1.0];
    let (stored_components, _) = bytes.as_chunks::<N>();
    for (component, &stored) in out.iter_mut().take(count).zip(stored_components) {
        *component = value(stored);
    }
    out
}

/// `element` of one vertex.
pub(super) fn unpack_at(element: VertexElement, vertex: &[u8]) -> [f32; 4] {
    unpack(element.format, vertex.get(element.offset as usize..).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUTS: [(LevelVertexLayout, u32); 8] = [
        (LevelVertexLayout::Plain, 32),
        (LevelVertexLayout::Halo1Structure, 68),
        (LevelVertexLayout::World, 56),
        (LevelVertexLayout::ReachWorld, 40),
        (LevelVertexLayout::Halo4World, 64),
        (LevelVertexLayout::Skinned, 80),
        (LevelVertexLayout::ReachSkinned, 64),
        (LevelVertexLayout::Halo4Skinned, 88),
    ];

    const STREAMS: [(VertexStream, u32); 13] = [
        (VertexStream::LightmapUv, 8),
        (VertexStream::ReachLightmapUv, 4),
        (VertexStream::Halo3Light, 20),
        (VertexStream::Halo3LightWide, 80),
        (VertexStream::Halo2Light, 32),
        (VertexStream::Halo2Bones, 32),
        (VertexStream::Halo2Prt, 20),
        (VertexStream::PrtAmbient, 4),
        (VertexStream::PrtLinear, 16),
        (VertexStream::PrtQuadratic, 36),
        (VertexStream::VertexColor, 12),
        (VertexStream::ReachVertexColor, 12),
        (VertexStream::Blendshape, 32),
    ];

    /// Orthogonal, mirrored, and every value one that 16 bits hold exactly.
    fn vertex() -> VertexIn {
        VertexIn {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            texcoord: [0.25, 0.75],
            tangent: [1.0, 0.0, 0.0],
            binormal: [0.0, -1.0, 0.0],
            texcoord1: [4.0, 5.0],
            lightmap_texcoord: [0.0, 1.0],
            color: [0.1, 0.2, 0.3],
            alpha: 0.5,
            incident: [7.0, 8.0, 9.0],
            nodes: [0, 3, 69, 255],
            weights: [1.0, 0.0, 0.0, 0.0],
            prt: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        }
    }

    fn element(table: &VertexTable, bytes: &[u8], semantic: &str) -> [f32; 4] {
        unpack_at(table.find(semantic).expect("the layout has it"), bytes)
    }

    /// The packer and the table describe the same bytes: every value comes
    /// back from where the table says it lies.
    #[test]
    fn every_layout_unpacks_what_was_packed() {
        let vertex = vertex();
        for (layout, stride) in LAYOUTS {
            assert_eq!(layout.stride(), stride, "{layout:?}");
            let mut bytes = vec![0xAA; stride as usize];
            pack_vertex(layout, &TexcoordRounding::None, &vertex, &mut bytes);
            let get = |semantic: &str| element(layout.table(), &bytes, semantic);
            assert_eq!(get("POSITION0")[..3], vertex.position, "{layout:?}");
            assert_eq!(get("NORMAL0")[..3], vertex.normal, "{layout:?}");
            assert_eq!(get("TEXCOORD0")[..2], vertex.texcoord, "{layout:?}");
            if layout != LevelVertexLayout::Plain {
                assert_eq!(get("TANGENT0")[..3], vertex.tangent, "{layout:?}");
            }
            if layout.places().binormal.is_some() {
                assert_eq!(get("BINORMAL0")[..3], vertex.binormal, "{layout:?}");
                assert_eq!(layout.side(&bytes), 1.0, "{layout:?}");
            } else if layout != LevelVertexLayout::Plain {
                assert_eq!(layout.side(&bytes), -1.0, "{layout:?}");
            }
            assert_eq!(layout.is_skinned(), layout.places().node_weights.is_some(), "{layout:?}");
            if layout.is_skinned() {
                assert_eq!(get("BLENDINDICES0"), [0.0, 3.0, 69.0, 255.0], "{layout:?}");
                assert_eq!(get("BLENDWEIGHT0"), vertex.weights, "{layout:?}");
            }
        }
    }

    /// Halo 4's and Halo 2 Anniversary's level vertex carries its second UV
    /// set in `TEXCOORD5` and its vertex alpha in the w of `POSITION0`, cut to
    /// 0..1 as the vertex is packed (H4 Xbox 360 0x83ACD7C0), and both come
    /// back from where the table says they lie: the sky mist and waterfalls
    /// fade by the alpha, and the wet rock's second map follows the second UV.
    /// The controls: an alpha past 1 reads 1, and a second UV set of other
    /// numbers reads other numbers. (Ported from Baboon
    /// `next/level/halo4_compose.rs`, whose kit pictures stay with the host.)
    #[test]
    fn halo4_vertices_read_back_their_second_uv_and_alpha() {
        let vertex = vertex();
        for layout in [LevelVertexLayout::Halo4World, LevelVertexLayout::Halo4Skinned] {
            let read = |vertex: &VertexIn| {
                let mut bytes = vec![0xAA; layout.stride() as usize];
                pack_vertex(layout, &TexcoordRounding::None, vertex, &mut bytes);
                let get = |semantic: &str| element(layout.table(), &bytes, semantic);
                (get("TEXCOORD5"), get("POSITION0"))
            };
            let (second, position) = read(&vertex);
            assert_eq!(second[..2], vertex.texcoord1, "{layout:?}");
            assert_eq!(position[3], vertex.alpha, "{layout:?}");
            let (other, bright) = read(&VertexIn { alpha: 1.5, texcoord1: [0.125, 0.375], ..vertex });
            assert_eq!(bright[3], 1.0, "{layout:?}: the alpha is cut");
            assert_eq!(other[..2], [0.125, 0.375], "{layout:?}: the control");
        }
    }

    #[test]
    fn every_stream_unpacks_what_was_packed() {
        let vertex = vertex();
        for (stream, stride) in STREAMS {
            assert_eq!(stream.table().stride, stride, "{stream:?}");
            let mut bytes = vec![0xAA; stride as usize];
            pack_stream(stream, &vertex, &mut bytes);
            let get = |semantic: &str| element(stream.table(), &bytes, semantic);
            match stream {
                VertexStream::LightmapUv | VertexStream::ReachLightmapUv => {
                    assert_eq!(get("TEXCOORD1")[..2], vertex.lightmap_texcoord, "{stream:?}");
                }
                VertexStream::Halo3Light => assert_eq!(bytes, [128; 20]),
                VertexStream::Halo3LightWide => assert_eq!(get("TEXCOORD7"), [0.5; 4]),
                VertexStream::Halo2Light => {
                    assert_eq!(get("TEXCOORD1")[..2], vertex.lightmap_texcoord);
                    assert_eq!(get("TEXCOORD2")[..3], vertex.incident);
                    assert_eq!(get("COLOR0")[..3], vertex.color);
                }
                VertexStream::Halo2Bones => {
                    assert_eq!(get("BLENDINDICES0"), [0.0; 4]);
                    assert_eq!(get("BLENDWEIGHT0"), [1.0, 0.0, 0.0, 0.0]);
                }
                VertexStream::Halo2Prt => {
                    assert_eq!(get("TEXCOORD1")[0], 1.0);
                    assert_eq!(get("TEXCOORD2"), [2.0, 3.0, 4.0, 5.0]);
                }
                VertexStream::PrtAmbient => assert_eq!(get("BLENDWEIGHT1")[0], 1.0),
                VertexStream::PrtLinear => assert_eq!(get("BLENDWEIGHT1"), [1.0, 2.0, 3.0, 4.0]),
                VertexStream::PrtQuadratic => assert_eq!(get("BLENDWEIGHT3")[..3], [7.0, 8.0, 9.0]),
                VertexStream::VertexColor | VertexStream::ReachVertexColor => {
                    assert_eq!(get("TEXCOORD3")[..3], vertex.color, "{stream:?}");
                }
                VertexStream::Blendshape => assert_eq!([get("POSITION1"), get("NORMAL1")], [[0.0; 4]; 2]),
            }
        }
    }

    #[test]
    fn world_uv_rounding_matches_the_mcc_vertex_writer() {
        for sign in [1.0, -1.0] {
            assert_eq!(through_half(sign * (1.0 + 2f32.powi(-11))), sign * (1.0 + 2f32.powi(-10)));
            assert_eq!(through_half(sign * 2f32.powi(-25)), sign * 2f32.powi(-24));
            assert_eq!(through_half(sign * 65519.0), sign * 65504.0);
            assert_eq!(through_half(sign * 65520.0), sign * f32::INFINITY);
        }
        assert_eq!(through_half(-0.0).to_bits(), 0);
        assert_eq!(through_half(-2f32.powi(-26)).to_bits(), 0);
        assert!(through_half(f32::NAN).is_nan());
    }

    /// Reach Sapien's three writers: 0x1405B81A0, 0x1405B8240, 0x1405B8150.
    #[test]
    fn reach_packing_rounds_as_its_writers_do() {
        assert_eq!([1.0, 0.0, -1.0, 2.0, f32::NAN].map(snorm16), [32_767, 0, -32_768, 32_767, -32_768]);
        // 0.5 is 16,383.75 steps; rounded down on both sides of zero.
        assert_eq!([0.5, -0.5].map(snorm16), [16_383, -16_384]);
        // 0.5 is 32,767.5 steps, cut off.
        assert_eq!([0.5, 1.0, -1.0, f32::NAN].map(unorm16), [32_767, 65_535, 0, 0]);
        assert_eq!(byte_weight(0.5), 128.0 / 255.0);
        assert_eq!(byte_weight(byte_weight(0.3)), byte_weight(0.3));
        let steps = TexcoordRounding::Steps { low: [-1.0, 3.0], size: [2.0, 0.0] };
        assert_eq!(steps.apply([1.0, 9.0]), [1.0, 3.0]);
        assert_eq!(steps.apply([0.0, 3.0])[0], 32_767.0 / 65_535.0 * 2.0 - 1.0);
    }
}
