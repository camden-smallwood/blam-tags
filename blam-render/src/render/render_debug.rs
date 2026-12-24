//! The editor's overlay: lines, filled shapes and meshes drawn over or under a
//! game's picture ([`OverlayInput`]): selection boxes, markers, volumes,
//! collision, the ground grid, the gizmo's handles. The host composes them; one
//! drawer puts them into the slots `HelpersUnder` and `HelpersOver` of whichever
//! game's frame runs ([`OverlayFeature`]), so no frame knows what is drawn.
//!
//! Over the picture nothing is exposed or graded: the LDR target takes the
//! colors as they are given, sRGB-encoded, RGB only. The pieces are tested
//! against the scene's depth, which is reversed (nearer is greater), with an
//! optional see-through pass that draws the hidden parts faint. Meshes sort
//! themselves in a depth of their own, so the scene's keeps what the game wrote:
//! label tests read it. The `on_top` lines come last with no test, so handles
//! stay visible and reachable inside the object they move.
//!
//! Buffers are kept per view and written when an `Arc` of the input changes, so
//! a still overlay uploads nothing.

use std::ops::Range;
use std::sync::Arc;

use blam_sim::animations::animation_pose::WeightRule;
use blam_sim::render::render_view::View;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::{Aabb, plus, scaled};
use blam_tags::render_geometry::{IndexRange, VertexRange};

use crate::rasterizer::Gpu;
#[cfg(any(test, feature = "test-support"))]
use crate::rasterizer::SceneTargets;
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, location, wgpu_format};
use crate::render::old_render_debug::MarkerModel;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo1Slot, Halo2Slot, Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::PartChoice;
use crate::render::render_mesh::MeshPart;
use crate::render::render_stages::{FrameHook, HookContext, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::views::game_views::{Halo1Game, Halo2Game, Halo3Game, Halo4Game, ReachGame};

/// One end of a line: a world point and its color (sRGB-encoded, alpha
/// the line's opacity). As the vertex buffers hold it, 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OverlayVertex {
    pub position: [f32; 3],
    pub color: [u8; 4],
}

/// The selection's boxes (amber).
pub const SELECTION_COLOR: [u8; 4] = [255, 196, 32, 255];
/// The box under the cursor (white).
pub const HOVER_COLOR: [u8; 4] = [255, 255, 255, 255];
/// Every placement's box, when shown (a dim blue).
pub const PLACEMENT_COLOR: [u8; 4] = [96, 160, 255, 200];
/// The opacity of a line's hidden parts in the see-through pass.
pub const SEE_THROUGH_ALPHA: f32 = 0.35;

/// Sides of every circle a debug drawing makes: Halo CE Sapien `0x53A8D0`,
/// Halo 2 `0x7FF850`, Halo 3 `0x1407E7CA0`.
pub const CIRCLE_SEGMENTS: usize = 16;

/// A line list (each pair of vertices is one line) and a triangle list
/// (each three of `triangles` one filled triangle, for Sapien's debug
/// polygons: Halo CE's and Halo 2's invisible collision surfaces with the
/// camera outside the BSP).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OverlayLines {
    pub vertices: Vec<OverlayVertex>,
    pub triangles: Vec<OverlayVertex>,
    /// The lines write the depth they pass at, so the triangles (drawn
    /// after them) are hidden behind a nearer line: Halo 2 Sapien's
    /// immediate debug lines (`rasterizer_debug_begin(1)`, MCC `0xA95B30`:
    /// `ZWRITEENABLE` 1, `ZFUNC` `LESSEQUAL`). Off: the depth is only read.
    pub write_depth: bool,
}

impl OverlayLines {
    pub fn line(&mut self, a: [f32; 3], b: [f32; 3], color: [u8; 4]) {
        self.vertices.push(OverlayVertex { position: a, color });
        self.vertices.push(OverlayVertex { position: b, color });
    }

    /// One filled triangle.
    pub fn triangle(&mut self, a: [f32; 3], b: [f32; 3], c: [f32; 3], color: [u8; 4]) {
        for position in [a, b, c] {
            self.triangles.push(OverlayVertex { position, color });
        }
    }

    /// The twelve edges of a box whose corner `k` is `corner(k)` (bit 0 x,
    /// bit 1 y, bit 2 z: max where set).
    pub fn box_edges(&mut self, corner: impl Fn(usize) -> [f32; 3], color: [u8; 4]) {
        for a in 0..8usize {
            for axis in 0..3 {
                let b = a | (1 << axis);
                if b != a {
                    self.line(corner(a), corner(b), color);
                }
            }
        }
    }

    /// A world-axis box; nothing for an empty one.
    pub fn aabb(&mut self, b: &Aabb, color: [u8; 4]) {
        if b.is_empty() {
            return;
        }
        self.box_edges(|k| std::array::from_fn(|i| if k & (1 << i) != 0 { b.max[i] } else { b.min[i] }), color);
    }

    /// A box `local` (object space) placed by `transform` (4x3, column
    /// major).
    pub fn oriented_box(&mut self, transform: &[f32; 12], local: &Aabb, color: [u8; 4]) {
        if local.is_empty() {
            return;
        }
        self.box_edges(|k| transform_point(transform, std::array::from_fn(|i| if k & (1 << i) != 0 { local.max[i] } else { local.min[i] })), color);
    }

    /// Three axis lines through `p`, `half` long each way.
    pub fn cross(&mut self, p: [f32; 3], half: f32, color: [u8; 4]) {
        for axis in 0..3 {
            let mut a = p;
            let mut b = p;
            a[axis] -= half;
            b[axis] += half;
            self.line(a, b, color);
        }
    }

    /// A circle about `center` in the plane of `u` and `v` (perpendicular
    /// unit vectors), from `u` toward `v`.
    pub fn circle(&mut self, center: [f32; 3], u: [f32; 3], v: [f32; 3], radius: f32, color: [u8; 4]) {
        let at = |k: usize| {
            let angle = k as f32 / CIRCLE_SEGMENTS as f32 * std::f32::consts::TAU;
            plus(center, plus(scaled(u, radius * angle.cos()), scaled(v, radius * angle.sin())))
        };
        for k in 0..CIRCLE_SEGMENTS {
            self.line(at(k), at(k + 1), color);
        }
    }

    /// Three great circles, one across each world axis.
    pub fn sphere(&mut self, center: [f32; 3], radius: f32, color: [u8; 4]) {
        let [x, y, z] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (u, v) in [(x, y), (x, z), (y, z)] {
            self.circle(center, u, v, radius, color);
        }
    }

    /// `other`'s lines and triangles after these. If either writes depth, both
    /// do then: keep pieces that differ in it apart.
    pub fn extend(&mut self, other: &OverlayLines) {
        self.vertices.extend_from_slice(&other.vertices);
        self.triangles.extend_from_slice(&other.triangles);
        self.write_depth |= other.write_depth;
    }

    /// No lines and no triangles.
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() && self.triangles.is_empty()
    }

    /// Lines held.
    #[cfg(any(test, feature = "test-support"))]
    pub fn len(&self) -> usize {
        self.vertices.len() / 2
    }
}

/// Everything the host draws over or under a world. `Arc`s of kept pieces: a
/// frame in which nothing changed copies nothing.
#[derive(Debug, Clone, Default)]
pub struct OverlayInput {
    /// Before the end of the picture (slot `HelpersUnder`): the grid. Exposed,
    /// and blended over by glass.
    pub under: Option<Arc<OverlayLines>>,
    /// In the world, after the picture (slot `HelpersOver`), depth tested, in
    /// this order. Each piece keeps its own [`OverlayLines::write_depth`].
    pub pieces: Vec<OverlayPiece>,
    /// Last, no depth test: gizmo handles, object helpers.
    pub on_top: Option<Arc<OverlayLines>>,
    /// Meshes of the world drawn again: selection and hover fill, collision,
    /// physics, error geometry, skeleton solids. After the pieces, in this
    /// order. Neighbors with the same `depth_test` share one depth: list those
    /// without a test side by side.
    pub meshes: Vec<OverlayMesh>,
    /// The Material Editor's highlight of the parts of one material, after
    /// [`Self::meshes`]. It points at something for the editor alone: a still
    /// leaves it out, as it leaves out the grid ([`Self::for_still`]).
    pub highlight: Option<OverlayMesh>,
    /// For `DebugColor::{Palette, Pvs}`: from
    /// [`cluster_colors`](crate::render::render_debug_structure::cluster_colors).
    /// One storage buffer, written when the `Arc` changes; no scene is copied,
    /// so moved objects stay where they are.
    pub cluster_colors: Option<Arc<[[u8; 4]]>>,
    /// Goes up when anything above changed.
    pub revision: u64,
}

impl OverlayInput {
    /// What a still of the view shows of it: the object and its helpers, not
    /// the ground grid or the Material Editor's highlight, which are the
    /// editor's own.
    pub fn for_still(&self) -> Self {
        Self { under: None, highlight: None, ..self.clone() }
    }

    /// The meshes in the order they draw: [`Self::meshes`], then the highlight.
    fn all_meshes(&self) -> impl Iterator<Item = &OverlayMesh> {
        self.meshes.iter().chain(&self.highlight)
    }
}

/// `see_through`: hidden parts again at [`SEE_THROUGH_ALPHA`].
#[derive(Debug, Clone)]
pub struct OverlayPiece {
    pub lines: Arc<OverlayLines>,
    pub see_through: bool,
}

#[derive(Debug, Clone)]
pub struct OverlayMesh {
    pub what: OverlaySource,
    /// sRGB-encoded, alpha the opacity of the faces.
    pub fill: [u8; 4],
    /// The edges of its triangles.
    pub edge: Option<[u8; 4]>,
    /// Off: over everything the scene drew, sorted among its neighbors alone.
    pub depth_test: bool,
}

#[derive(Debug, Clone)]
pub enum OverlaySource {
    /// Instances of the world by slot, as they stand in this frame.
    /// [`PartChoice::All`]: the parts the view shows of it.
    Instances(Vec<(u32, PartChoice)>),
    /// The nearest faces, in the model's own colors x `fill`.
    Models { model: Arc<MarkerModel>, at: Arc<[[f32; 12]]> },
    /// With an `edge` a solid (collision, physics): the nearest faces, shaded by
    /// the way they face so that its form reads. Without one a volume to look
    /// into: every face from both sides in the plain color.
    Triangles { vertices: Arc<[[f32; 3]]>, indices: Arc<[u32]>, transform: [f32; 12] },
}

// ---------------------------------------------------------------------------
// The drawer.

const OVERLAY_WGSL: &str = r#"
struct View {
    view_proj: mat4x4<f32>,
    // The camera's axes in the world: right, up, toward the eye.
    right: vec4<f32>,
    up: vec4<f32>,
    back: vec4<f32>,
    // x: the see-through opacity.
    params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> view: View;
// Skinning rows, three a node slot, of every skinned mesh one after another.
@group(0) @binding(1) var<storage, read> bones: array<vec4<f32>>;

struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) edge: vec4<f32>,
    @location(2) world: vec3<f32>,
};

// One mesh as it is placed: the columns of its matrix, its colors, and where
// its rows start in `bones` x 4 + how its game reads weights: 0 as stored, 1
// divided by their sum, 2 the first is what the others leave of 1.
struct Placed {
    @location(2) x: vec3<f32>,
    @location(3) y: vec3<f32>,
    @location(4) z: vec3<f32>,
    @location(5) origin: vec3<f32>,
    @location(8) fill: vec4<f32>,
    @location(9) edge: vec4<f32>,
    @location(10) skin: u32,
};

fn seen(world: vec3<f32>, color: vec4<f32>, edge: vec4<f32>) -> VsOut {
    var out: VsOut;
    out.clip = view.view_proj * vec4<f32>(world, 1.0);
    out.clip.y = -out.clip.y;
    out.color = color;
    out.edge = edge;
    out.world = world;
    return out;
}

fn place(p: vec3<f32>, by: Placed) -> vec3<f32> {
    return by.x * p.x + by.y * p.y + by.z * p.z + by.origin;
}

@vertex
fn vs_line(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>) -> VsOut {
    return seen(position, color, color);
}

@vertex
fn vs_mesh(@location(0) position: vec3<f32>, by: Placed) -> VsOut {
    return seen(place(position, by), by.fill, by.edge);
}

@vertex
fn vs_colored(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>, by: Placed) -> VsOut {
    return seen(place(position, by), color * by.fill, by.edge);
}

@vertex
fn vs_skinned(@location(0) position: vec3<f32>, @location(6) nodes: vec4<f32>, @location(7) weights: vec4<f32>, by: Placed) -> VsOut {
    let first = by.skin >> 2u;
    let rule = by.skin & 3u;
    let p = vec4<f32>(position, 1.0);
    var node = nodes;
    var share = max(weights, vec4<f32>(0.0));
    let total = share.x + share.y + share.z + share.w;
    if (rule == 2u) {
        share = vec4<f32>(1.0 - (weights.y + weights.z + weights.w), weights.yzw);
    } else if (total <= 0.0001) {
        return seen(place(position, by), by.fill, by.edge);
    } else if (rule == 1u) {
        share = share / total;
    }
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        if (share[i] != 0.0) {
            let row = first + u32(node[i] + 0.5) * 3u;
            sum += share[i] * vec3<f32>(dot(bones[row], p), dot(bones[row + 1u], p), dot(bones[row + 2u], p));
        }
    }
    return seen(place(sum, by), by.fill, by.edge);
}

@fragment
fn fs_visible(i: VsOut) -> @location(0) vec4<f32> {
    return i.color;
}

@fragment
fn fs_hidden(i: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(i.color.rgb, i.color.a * view.params.x);
}

@fragment
fn fs_edge(i: VsOut) -> @location(0) vec4<f32> {
    return i.edge;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn to_srgb(l: vec3<f32>) -> vec3<f32> {
    let c = clamp(l, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

// Under the end of a picture that is still light: the color as light,
// multiplied by its opacity.
@fragment
fn fs_light(i: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(to_linear(i.color.rgb) * i.color.a, i.color.a);
}

// A solid by its form: a key light, a fill light, a rim and the sky, fixed to
// the camera (x right, y away from the eye, z up). The normal is the face's own,
// turned to the eye.
@fragment
fn fs_solid(i: VsOut) -> @location(0) vec4<f32> {
    let across = cross(dpdx(i.world), dpdy(i.world));
    var n = vec3<f32>(dot(across, view.right.xyz), -dot(across, view.back.xyz), dot(across, view.up.xyz));
    let size = length(n);
    if (size > 0.0) {
        n = n / size;
    } else {
        n = vec3<f32>(0.0, -1.0, 0.0);
    }
    if (n.y > 0.0) {
        n = -n;
    }
    let key = max(dot(n, normalize(vec3<f32>(-0.35, -0.55, 0.76))), 0.0);
    let fill = max(dot(n, normalize(vec3<f32>(0.72, 0.22, 0.36))), 0.0);
    let rim = pow(clamp(1.0 - abs(n.y), 0.0, 1.0), 2.0);
    let overhead = clamp(n.z * 0.5 + 0.5, 0.0, 1.0);
    let light = clamp(0.42 + key * 0.46 + fill * 0.16 + rim * 0.10 + overhead * 0.08, 0.32, 1.22);
    return vec4<f32>(to_srgb(to_linear(i.color.rgb) * light + vec3<f32>(key * key * (22.0 / 255.0))), i.color.a);
}
"#;

/// The shader's `View`, 128 bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewBlock {
    /// 0
    view_proj: [[f32; 4]; 4],
    /// 64
    right: [f32; 4],
    /// 80
    up: [f32; 4],
    /// 96
    back: [f32; 4],
    /// 112
    params: [f32; 4],
}

impl ViewBlock {
    fn of(view: &View) -> Self {
        // An axis of the camera is a row of the view matrix. The orbiting
        // view's matrix scales, so each is brought to length 1.
        let axis = |r: usize| {
            let [x, y, z] = [view.view[0][r], view.view[1][r], view.view[2][r]];
            let length = (x * x + y * y + z * z).sqrt().max(f32::MIN_POSITIVE);
            [x / length, y / length, z / length, 0.0]
        };
        Self { view_proj: view.view_projection(), right: axis(0), up: axis(1), back: axis(2), params: [SEE_THROUGH_ALPHA, 0.0, 0.0, 0.0] }
    }
}

/// The shader's `Placed`, 60 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Placed {
    /// 0, 12, 24, 36
    columns: [f32; 12],
    /// 48
    fill: [u8; 4],
    /// 52
    edge: [u8; 4],
    /// 56
    skin: u32,
}

/// The rows of a node that moves nothing.
const IDENTITY_ROWS: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// What a vertex buffer holds and how the vertex stage reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// [`OverlayVertex`], as they stand in the world.
    Lines,
    Triangles,
    /// [`OverlayVertex`] of a placed model.
    Colored,
    /// Placed positions, three floats at `position` of every `stride` bytes.
    Rigid { stride: u32, position: u32 },
    /// The same with node slots and weights, `(offset, format)`.
    Skinned { stride: u32, position: u32, nodes: (u32, VertexFormat), weights: (u32, VertexFormat) },
}

impl Shape {
    /// A world mesh's, by its layout. `None`: it has no positions.
    fn of(layout: &VertexLayout, skinned: bool) -> Option<Self> {
        let find = |semantic: &str| {
            let at = location(semantic);
            layout.attributes.iter().find(|attribute| attribute.location == at).map(|attribute| (attribute.offset, attribute.format))
        };
        let (stride, (position, _)) = (layout.stride, find("POSITION0")?);
        Some(match (find("BLENDINDICES0"), find("BLENDWEIGHT0")) {
            (Some(nodes), Some(weights)) if skinned => Self::Skinned { stride, position, nodes, weights },
            _ => Self::Rigid { stride, position },
        })
    }

    fn vertex_entry(self) -> &'static str {
        match self {
            Self::Lines | Self::Triangles => "vs_line",
            Self::Colored => "vs_colored",
            Self::Rigid { .. } => "vs_mesh",
            Self::Skinned { .. } => "vs_skinned",
        }
    }

    /// Of the first vertex buffer.
    fn vertices(self) -> (u32, Vec<wgpu::VertexAttribute>) {
        let at = |shader_location, offset: u32, format| wgpu::VertexAttribute { format, offset: u64::from(offset), shader_location };
        let xyz = wgpu::VertexFormat::Float32x3;
        match self {
            Self::Lines | Self::Triangles | Self::Colored => (size_of::<OverlayVertex>() as u32, vec![at(0, 0, xyz), at(1, 12, wgpu::VertexFormat::Unorm8x4)]),
            Self::Rigid { stride, position } => (stride, vec![at(0, position, xyz)]),
            Self::Skinned { stride, position, nodes, weights } => {
                (stride, vec![at(0, position, xyz), at(6, nodes.0, wgpu_format(nodes.1)), at(7, weights.0, wgpu_format(weights.1))])
            }
        }
    }

    fn is_placed(self) -> bool {
        match self {
            Self::Lines | Self::Triangles => false,
            Self::Colored | Self::Rigid { .. } | Self::Skinned { .. } => true,
        }
    }
}

/// The attributes of [`Placed`].
const PLACED_ATTRIBUTES: [wgpu::VertexAttribute; 7] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 24, shader_location: 4 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 36, shader_location: 5 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 48, shader_location: 8 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 52, shader_location: 9 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 56, shader_location: 10 },
];

/// How a draw goes into the color target. The LDR target's alpha stays as the
/// frame left it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Blend {
    /// Depth alone.
    Nothing,
    Over,
    /// The color is multiplied by its opacity already.
    PremultipliedOver,
    /// Behind what is there, whose alpha says how much of the background it
    /// covers: glass drawn before keeps its place in front.
    Behind,
}

impl Blend {
    fn target(self, format: wgpu::TextureFormat) -> wgpu::ColorTargetState {
        use wgpu::BlendFactor as F;
        let add = |src_factor, dst_factor| wgpu::BlendComponent { src_factor, dst_factor, operation: wgpu::BlendOperation::Add };
        let (blend, write_mask) = match self {
            Self::Nothing => (None, wgpu::ColorWrites::empty()),
            Self::Over => (Some(add(F::SrcAlpha, F::OneMinusSrcAlpha)), wgpu::ColorWrites::COLOR),
            Self::PremultipliedOver => (Some(add(F::One, F::OneMinusSrcAlpha)), wgpu::ColorWrites::COLOR),
            Self::Behind => (Some(add(F::OneMinusDstAlpha, F::One)), wgpu::ColorWrites::ALL),
        };
        wgpu::ColorTargetState { format, blend: blend.map(|both| wgpu::BlendState { color: both, alpha: both }), write_mask }
    }
}

/// The depth test of a draw. Reversed depth: what is in front of the scene is
/// `GreaterEqual`, what is behind it `Less`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DepthTest {
    format: wgpu::TextureFormat,
    compare: wgpu::CompareFunction,
    write: bool,
    /// Steps toward the eye, and as many times the slope. Lines take none.
    bias: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PipelineKey {
    shape: Shape,
    fragment: &'static str,
    color: wgpu::TextureFormat,
    blend: Blend,
    /// `None`: the pass has no depth.
    depth: Option<DepthTest>,
    /// Leave out faces that turn away.
    one_sided: bool,
    /// The triangles' edges, one pixel wide.
    edges: bool,
}

/// What a mesh is made of. Compared by identity, never by content.
#[derive(Debug, Clone)]
enum Geometry {
    World { vertices: VertexRange, indices: IndexRange, runs: Vec<Range<u32>> },
    Model(Arc<MarkerModel>),
    Triangles { vertices: Arc<[[f32; 3]]>, indices: Arc<[u32]> },
}

impl Geometry {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::World { vertices: v0, indices: i0, runs: r0 }, Self::World { vertices: v1, indices: i1, runs: r1 }) => {
                (v0.buffer.id(), v0.offset, v0.len) == (v1.buffer.id(), v1.offset, v1.len)
                    && (i0.buffer.id(), i0.first, i0.count) == (i1.buffer.id(), i1.first, i1.count)
                    && r0 == r1
            }
            (Self::Model(a), Self::Model(b)) => Arc::ptr_eq(a, b),
            (Self::Triangles { vertices: v0, indices: i0 }, Self::Triangles { vertices: v1, indices: i1 }) => Arc::ptr_eq(v0, v1) && Arc::ptr_eq(i0, i1),
            (Self::World { .. }, _) | (Self::Model(_), _) | (Self::Triangles { .. }, _) => false,
        }
    }
}

/// One mesh of the input, ready to draw.
#[derive(Debug, Clone)]
struct MeshDraw {
    geometry: Geometry,
    shape: Shape,
    /// Its elements of [`OverlayFrame::placed`].
    placed: Range<u32>,
    /// Hides its own back and what lies behind; else every face shows.
    solid: bool,
    shaded: bool,
    edges: bool,
    one_sided: bool,
    /// Of the faces; the edges stand one step nearer.
    bias: i32,
}

/// How [`OverlayInput::under`] goes into the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Under {
    /// The picture is finished: colors as they are.
    Picture,
    /// Light, before exposure's curve and the grading; tested against the depth.
    Light,
    /// Light whose alpha is what an object alone covers.
    LightBehind,
}

/// The overlay of one frame. Its stages share it.
#[derive(Debug)]
struct OverlayFrame {
    input: Arc<OverlayInput>,
    under: Under,
    meshes: Vec<MeshDraw>,
    placed: Vec<Placed>,
    bones: Vec<[f32; 4]>,
}

/// What one stage draws of it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    Under,
    Pieces,
    /// A run of [`OverlayFrame::meshes`]. `alone`: on a depth of their own,
    /// cleared; else on a copy of the scene's.
    Meshes { draws: Range<usize>, alone: bool },
    OnTop,
}

impl OverlayFrame {
    /// `input` without its meshes.
    fn of_lines(input: Arc<OverlayInput>, under: Under) -> Self {
        Self { input, under, meshes: Vec::new(), placed: Vec::new(), bones: Vec::new() }
    }

    /// Takes in the input's meshes as they stand; returns the steps that draw
    /// them.
    fn take_meshes(&mut self, cx: &FrameContext<'_>) -> Vec<Step> {
        let input = Arc::clone(&self.input);
        let mut steps: Vec<Step> = Vec::new();
        for mesh in input.all_meshes() {
            let first = self.meshes.len();
            self.take_mesh(cx, mesh);
            let last = self.meshes.len();
            if first == last {
                continue;
            }
            match steps.last_mut() {
                Some(Step::Meshes { draws, alone }) if *alone != mesh.depth_test => draws.end = last,
                _ => steps.push(Step::Meshes { draws: first..last, alone: !mesh.depth_test }),
            }
        }
        steps
    }

    fn take_mesh(&mut self, cx: &FrameContext<'_>, mesh: &OverlayMesh) {
        let placed = |columns: [f32; 12], skin: u32| Placed { columns, fill: mesh.fill, edge: mesh.edge.unwrap_or([0; 4]), skin };
        let edges = mesh.edge.is_some();
        match &mesh.what {
            OverlaySource::Instances(instances) => {
                let two_sided = cx.input.studio.as_ref().is_some_and(|studio| studio.switches.back_faces);
                for (slot, choice) in instances {
                    self.take_instance(cx, *slot, choice, |shape, geometry, placed| MeshDraw {
                        geometry,
                        shape,
                        placed,
                        solid: true,
                        shaded: false,
                        edges,
                        one_sided: !two_sided,
                        // The same faces are in the picture already: a step in
                        // front of them.
                        bias: 1,
                    }, &placed);
                }
            }
            OverlaySource::Models { model, at } => {
                let first = self.placed.len() as u32;
                self.placed.extend(at.iter().map(|&columns| placed(columns, 0)));
                self.meshes.push(MeshDraw {
                    geometry: Geometry::Model(Arc::clone(model)),
                    shape: Shape::Colored,
                    placed: first..self.placed.len() as u32,
                    solid: true,
                    shaded: false,
                    edges,
                    one_sided: false,
                    bias: 0,
                });
            }
            OverlaySource::Triangles { vertices, indices, transform } => {
                let first = self.placed.len() as u32;
                self.placed.push(placed(*transform, 0));
                self.meshes.push(MeshDraw {
                    geometry: Geometry::Triangles { vertices: Arc::clone(vertices), indices: Arc::clone(indices) },
                    shape: Shape::Rigid { stride: size_of::<[f32; 3]>() as u32, position: 0 },
                    placed: first..first + 1,
                    solid: edges,
                    shaded: edges,
                    edges,
                    one_sided: false,
                    // Collision lies in the drawn faces: a step behind them, so
                    // that its edges show and its faces do not flicker.
                    bias: -1,
                });
            }
        }
    }

    /// An instance of the world with its pose. Nothing for a slot the table
    /// does not have, a mesh drawn by an instance stream (decorators, which
    /// nobody selects) and a choice of no part.
    fn take_instance(
        &mut self,
        cx: &FrameContext<'_>,
        slot: u32,
        choice: &PartChoice,
        draw: impl FnOnce(Shape, Geometry, Range<u32>) -> MeshDraw,
        placed: &impl Fn([f32; 12], u32) -> Placed,
    ) {
        let world = cx.world;
        if slot as usize >= world.instances.len() {
            return;
        }
        let instance = world.instance(slot);
        let desc = &world.mesh(instance.mesh).desc;
        if desc.stream_instances().is_some() {
            return;
        }
        let shown = match choice {
            PartChoice::All => cx.visible.set.parts_of(slot).map_or_else(|| instance.parts.clone(), |parts| PartChoice::Some(Arc::clone(parts))),
            PartChoice::Some(_) | PartChoice::None => choice.clone(),
        };
        let range = |part: &MeshPart| part.index_start..part.index_start.saturating_add(part.index_count);
        let runs: Vec<Range<u32>> = match &shown {
            PartChoice::All => desc.parts.iter().map(range).collect(),
            PartChoice::Some(parts) => parts.iter().filter_map(|&part| desc.parts.get(usize::from(part))).map(range).collect(),
            PartChoice::None => Vec::new(),
        };
        let object = world.object_of(slot);
        let pose = object.and_then(|object| object.pose.as_ref()).filter(|_| !desc.nodes.is_empty());
        let Some(shape) = Shape::of(&desc.layout, pose.is_some()) else { return };
        if runs.is_empty() {
            return;
        }
        let mut skin = 0;
        if let (Shape::Skinned { .. }, Some(rows)) = (shape, pose) {
            let first = self.bones.len() as u32;
            for &node in desc.nodes.iter() {
                let at = usize::from(node) * 3;
                self.bones.extend_from_slice(rows.get(at..at + 3).unwrap_or(&IDENTITY_ROWS));
            }
            // A game that is not known draws by the rule of the later ones.
            let rule = match world.assets.game.map_or(WeightRule::Normalized, WeightRule::of) {
                WeightRule::AsStored => 0,
                WeightRule::Normalized => 1,
                WeightRule::FirstIsRest => 2,
            };
            skin = first << 2 | rule;
        }
        let first = self.placed.len() as u32;
        self.placed.push(placed(object.map_or(instance.transform, |object| object.transform), skin));
        let geometry = Geometry::World { vertices: desc.vertices.clone(), indices: desc.indices.clone(), runs };
        self.meshes.push(draw(shape, geometry, first..first + 1));
    }
}

/// Lines on the GPU, by the `Arc` they came from.
struct KeptLines {
    of: Arc<OverlayLines>,
    /// wgpu refuses an empty buffer: one of the two lists may be.
    lines: Option<wgpu::Buffer>,
    triangles: Option<wgpu::Buffer>,
}

struct KeptGeometry {
    of: Geometry,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}

impl KeptGeometry {
    /// `None`: nothing to draw.
    fn new(gpu: &Gpu, of: &Geometry) -> Option<Self> {
        let upload = |vertices: &[u8], indices: &[u32]| {
            let count = indices.len() as u32 / 3 * 3;
            (count > 0 && !vertices.is_empty()).then(|| Self {
                of: of.clone(),
                vertices: gpu.buffer_with_contents("overlay mesh", vertices, wgpu::BufferUsages::VERTEX),
                indices: gpu.buffer_with_contents("overlay mesh indices", bytemuck::cast_slice(indices), wgpu::BufferUsages::INDEX),
                count,
            })
        };
        match of {
            Geometry::World { vertices, indices, runs } => {
                let indices: Vec<u32> = runs.iter().flat_map(|run| run.clone().map_while(move |at| indices.get(at))).collect();
                upload(vertices.bytes(), &indices)
            }
            Geometry::Model(model) => upload(bytemuck::cast_slice(&model.vertices), &model.indices),
            Geometry::Triangles { vertices, indices } => upload(bytemuck::cast_slice(vertices), indices),
        }
    }
}

/// A buffer that is written when its bytes change and made again when they
/// outgrow it.
#[derive(Default)]
struct KeptBuffer {
    buffer: Option<wgpu::Buffer>,
    bytes: Vec<u8>,
}

impl KeptBuffer {
    /// Whether the buffer is another one now.
    fn set(&mut self, gpu: &Gpu, label: &str, usage: wgpu::BufferUsages, bytes: &[u8]) -> bool {
        if bytes.is_empty() || (self.buffer.is_some() && self.bytes == bytes) {
            return false;
        }
        self.bytes.clear();
        self.bytes.extend_from_slice(bytes);
        match &self.buffer {
            Some(buffer) if buffer.size() >= bytes.len() as u64 => {
                gpu.queue.write_buffer(buffer, 0, bytes);
                false
            }
            _ => {
                self.buffer = Some(gpu.buffer_with_contents(label, bytes, usage));
                true
            }
        }
    }
}

struct Attached {
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
}

/// Where a step draws.
struct Onto {
    color: Attached,
    depth: Option<Attached>,
}

/// What a pass does with its depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepthUse {
    Read,
    Write,
    /// Cleared to far first.
    Fresh,
}

fn begin<'e>(encoder: &'e mut wgpu::CommandEncoder, onto: &Onto, depth: DepthUse) -> wgpu::RenderPass<'e> {
    let store = wgpu::StoreOp::Store;
    let color = wgpu::RenderPassColorAttachment { view: &onto.color.view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store } };
    let depth_stencil = onto.depth.as_ref().map(|attached| {
        let (depth_load, stencil_load) = match depth {
            DepthUse::Read | DepthUse::Write => (wgpu::LoadOp::Load, wgpu::LoadOp::Load),
            DepthUse::Fresh => (wgpu::LoadOp::Clear(0.0), wgpu::LoadOp::Clear(0)),
        };
        let writes = depth != DepthUse::Read;
        wgpu::RenderPassDepthStencilAttachment {
            view: &attached.view,
            // Without operations the attachment is read-only.
            depth_ops: writes.then_some(wgpu::Operations { load: depth_load, store }),
            stencil_ops: (writes && attached.format.has_stencil_aspect()).then_some(wgpu::Operations { load: stencil_load, store }),
        }
    });
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("editor overlay"),
        color_attachments: &[Some(color)],
        depth_stencil_attachment: depth_stencil,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Pipelines and buffers of one view.
struct OverlayStore {
    module: wgpu::ShaderModule,
    bindings: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    /// Made when first drawn with; a view uses about a dozen.
    pipelines: Vec<(PipelineKey, wgpu::RenderPipeline)>,
    view: KeptBuffer,
    bones: KeptBuffer,
    placed: KeptBuffer,
    group: Option<wgpu::BindGroup>,
    /// The frame that the buffers below hold.
    frame: Option<Arc<OverlayFrame>>,
    lines: Vec<KeptLines>,
    meshes: Vec<KeptGeometry>,
}

impl OverlayStore {
    fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("editor overlay"), source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()) });
        let entry = |binding, visibility, ty, bytes: usize| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(bytes as u64) },
            count: None,
        };
        let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("editor overlay"),
            entries: &[
                entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::BufferBindingType::Uniform, size_of::<ViewBlock>()),
                entry(1, wgpu::ShaderStages::VERTEX, wgpu::BufferBindingType::Storage { read_only: true }, size_of::<[f32; 4]>()),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("editor overlay"), bind_group_layouts: &[Some(&bindings)], immediate_size: 0 });
        Self {
            module,
            bindings,
            layout,
            pipelines: Vec::new(),
            view: KeptBuffer::default(),
            bones: KeptBuffer::default(),
            placed: KeptBuffer::default(),
            group: None,
            frame: None,
            lines: Vec::new(),
            meshes: Vec::new(),
        }
    }

    fn pipeline(&mut self, gpu: &Gpu, key: PipelineKey) -> wgpu::RenderPipeline {
        if let Some((_, pipeline)) = self.pipelines.iter().find(|(kept, _)| *kept == key) {
            return pipeline.clone();
        }
        let (stride, attributes) = key.shape.vertices();
        let mut buffers = vec![Some(wgpu::VertexBufferLayout { array_stride: u64::from(stride), step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes })];
        if key.shape.is_placed() {
            buffers.push(Some(wgpu::VertexBufferLayout { array_stride: size_of::<Placed>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &PLACED_ATTRIBUTES }));
        }
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("editor overlay"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.module,
                entry_point: Some(key.shape.vertex_entry()),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: if key.shape == Shape::Lines { wgpu::PrimitiveTopology::LineList } else { wgpu::PrimitiveTopology::TriangleList },
                front_face: wgpu::FrontFace::Cw,
                cull_mode: key.one_sided.then_some(wgpu::Face::Back),
                polygon_mode: if key.edges { wgpu::PolygonMode::Line } else { wgpu::PolygonMode::Fill },
                ..Default::default()
            },
            depth_stencil: key.depth.map(|test| wgpu::DepthStencilState {
                format: test.format,
                depth_write_enabled: Some(test.write),
                depth_compare: Some(test.compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: test.bias, slope_scale: test.bias as f32, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.module,
                entry_point: Some(key.fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(key.blend.target(key.color))],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.push((key, pipeline.clone()));
        pipeline
    }

    /// Brings the buffers to `frame` as `view` sees it.
    fn follow(&mut self, gpu: &Gpu, view: &View, frame: &Arc<OverlayFrame>) {
        let mut moved = self.view.set(gpu, "overlay view", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&ViewBlock::of(view)));
        if !self.frame.as_ref().is_some_and(|kept| Arc::ptr_eq(kept, frame)) {
            let bones: &[[f32; 4]] = if frame.bones.is_empty() { &IDENTITY_ROWS } else { &frame.bones };
            moved |= self.bones.set(gpu, "overlay bones", wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(bones));
            self.placed.set(gpu, "overlay places", wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&frame.placed));
            let input = &frame.input;
            let lines = || input.under.iter().chain(input.pieces.iter().map(|piece| &piece.lines)).chain(&input.on_top);
            self.lines.retain(|kept| lines().any(|of| Arc::ptr_eq(of, &kept.of)));
            for of in lines() {
                if self.lines.iter().any(|kept| Arc::ptr_eq(of, &kept.of)) {
                    continue;
                }
                let buffer = |label, vertices: &[OverlayVertex]| (!vertices.is_empty()).then(|| gpu.buffer_with_contents(label, bytemuck::cast_slice(vertices), wgpu::BufferUsages::VERTEX));
                self.lines.push(KeptLines { of: Arc::clone(of), lines: buffer("overlay lines", &of.vertices), triangles: buffer("overlay triangles", &of.triangles) });
            }
            self.meshes.retain(|kept| frame.meshes.iter().any(|draw| draw.geometry.same(&kept.of)));
            for draw in &frame.meshes {
                if !self.meshes.iter().any(|kept| kept.of.same(&draw.geometry)) {
                    self.meshes.extend(KeptGeometry::new(gpu, &draw.geometry));
                }
            }
            self.frame = Some(Arc::clone(frame));
        }
        if (moved || self.group.is_none())
            && let (Some(view), Some(bones)) = (&self.view.buffer, &self.bones.buffer)
        {
            self.group = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("editor overlay"),
                layout: &self.bindings,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: view.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: bones.as_entire_binding() },
                ],
            }));
        }
    }

    fn record(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, onto: &Onto, view: &View, frame: &Arc<OverlayFrame>, step: &Step) {
        self.follow(gpu, view, frame);
        let input = &frame.input;
        match step {
            Step::Under => {
                let Some(lines) = &input.under else { return };
                let mut pass = begin(encoder, onto, if lines.write_depth { DepthUse::Write } else { DepthUse::Read });
                let (fragment, blend) = match frame.under {
                    Under::Picture => ("fs_visible", Blend::Over),
                    Under::Light => ("fs_light", Blend::PremultipliedOver),
                    Under::LightBehind => ("fs_light", Blend::Behind),
                };
                self.draw_lines(gpu, &mut pass, onto, lines, &[(fragment, blend, wgpu::CompareFunction::GreaterEqual)]);
            }
            Step::Pieces => {
                let writes = input.pieces.iter().any(|piece| piece.lines.write_depth);
                let mut pass = begin(encoder, onto, if writes { DepthUse::Write } else { DepthUse::Read });
                let ways = [("fs_hidden", Blend::Over, wgpu::CompareFunction::Less), ("fs_visible", Blend::Over, wgpu::CompareFunction::GreaterEqual)];
                for piece in &input.pieces {
                    self.draw_lines(gpu, &mut pass, onto, &piece.lines, if piece.see_through { &ways } else { &ways[1..] });
                }
            }
            Step::Meshes { draws, alone } => {
                let mut pass = begin(encoder, onto, if *alone { DepthUse::Fresh } else { DepthUse::Write });
                self.draw_meshes(gpu, &mut pass, onto, frame.meshes.get(draws.clone()).unwrap_or_default());
            }
            Step::OnTop => {
                let Some(lines) = &input.on_top else { return };
                let mut pass = begin(encoder, onto, DepthUse::Read);
                self.draw_lines(gpu, &mut pass, onto, lines, &[("fs_visible", Blend::Over, wgpu::CompareFunction::Always)]);
            }
        }
    }

    /// The lines, then the triangles over them (Sapien's translucent debug
    /// polygons come after its opaque lines: Halo CE's cache draws its opaque
    /// list first, Halo 2's cached polygons follow the immediate lines), each
    /// once per way: fragment, blend and test.
    fn draw_lines(&mut self, gpu: &Gpu, pass: &mut wgpu::RenderPass<'_>, onto: &Onto, of: &Arc<OverlayLines>, ways: &[(&'static str, Blend, wgpu::CompareFunction)]) {
        let Some(kept) = self.lines.iter().find(|kept| Arc::ptr_eq(&kept.of, of)) else { return };
        let lists = [(kept.lines.clone(), of.vertices.len(), Shape::Lines), (kept.triangles.clone(), of.triangles.len(), Shape::Triangles)];
        pass.set_bind_group(0, &self.group, &[]);
        for (buffer, count, shape) in lists {
            let Some(buffer) = buffer else { continue };
            pass.set_vertex_buffer(0, buffer.slice(..));
            for &(fragment, blend, compare) in ways {
                // Only the lines that are seen write.
                let write = of.write_depth && shape == Shape::Lines && compare == wgpu::CompareFunction::GreaterEqual;
                let depth = onto.depth.as_ref().map(|attached| DepthTest { format: attached.format, compare, write, bias: 0 });
                let pipeline = self.pipeline(gpu, PipelineKey { shape, fragment, color: onto.color.format, blend, depth, one_sided: false, edges: false });
                pass.set_pipeline(&pipeline);
                pass.draw(0..count as u32, 0..1);
            }
        }
    }

    /// The depth of all solids first, so that only the nearest faces are
    /// tinted, once; then the faces, then the edges.
    fn draw_meshes(&mut self, gpu: &Gpu, pass: &mut wgpu::RenderPass<'_>, onto: &Onto, draws: &[MeshDraw]) {
        let (Some(depth), Some(placed)) = (&onto.depth, self.placed.buffer.clone()) else { return };
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_vertex_buffer(1, placed.slice(..));
        let mut draw = |draw: &MeshDraw, fragment, blend, write, bias, edges| {
            let Some((vertices, indices, count)) =
                self.meshes.iter().find(|kept| kept.of.same(&draw.geometry)).map(|kept| (kept.vertices.clone(), kept.indices.clone(), kept.count))
            else {
                return;
            };
            let test = DepthTest { format: depth.format, compare: wgpu::CompareFunction::GreaterEqual, write, bias };
            let key = PipelineKey { shape: draw.shape, fragment, color: onto.color.format, blend, depth: Some(test), one_sided: draw.one_sided, edges };
            let pipeline = self.pipeline(gpu, key);
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..count, 0, draw.placed.clone());
        };
        for mesh in draws.iter().filter(|mesh| mesh.solid) {
            draw(mesh, "fs_visible", Blend::Nothing, true, mesh.bias, false);
        }
        for mesh in draws {
            draw(mesh, if mesh.shaded { "fs_solid" } else { "fs_visible" }, Blend::Over, false, mesh.bias, false);
        }
        // A device without line polygons shows the faces alone.
        if gpu.has(wgpu::Features::POLYGON_MODE_LINE) {
            for mesh in draws.iter().filter(|mesh| mesh.edges) {
                draw(mesh, "fs_edge", Blend::Over, false, mesh.bias + 1, true);
            }
        }
    }
}

/// What a view keeps of the overlay. Taken out while a stage records, so that
/// the encoder is free.
#[derive(Default)]
struct KeptOverlayStore(Option<Box<OverlayStore>>);

/// One stage of the overlay.
#[derive(Debug)]
struct OverlayHook {
    frame: Arc<OverlayFrame>,
    step: Step,
    color: TargetRef,
    depth: Option<TargetRef>,
}

impl OverlayHook {
    fn stage(self, id: StageId) -> StageDesc {
        let writes = match &self.step {
            Step::Under => self.frame.input.under.as_ref().is_some_and(|lines| lines.write_depth),
            Step::Pieces => self.frame.input.pieces.iter().any(|piece| piece.lines.write_depth),
            Step::Meshes { .. } => true,
            Step::OnTop => false,
        };
        let targets = TargetSet { color: vec![self.color], depth: self.depth, inputs: Vec::new() };
        StageDesc { targets, depth_read_only: !writes, ..StageDesc::hook(id, Arc::new(self)) }
    }
}

impl FrameHook for OverlayHook {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let attached = |target| {
            let texture = cx.texture(target);
            Attached { view: texture.view.clone(), format: texture.format }
        };
        let onto = Onto { color: attached(self.color), depth: self.depth.map(attached) };
        let (gpu, frame) = (cx.gpu, cx.frame);
        let kept = cx.cached(|_| KeptOverlayStore::default()).0.take();
        let mut store = kept.unwrap_or_else(|| Box::new(OverlayStore::new(gpu)));
        store.record(gpu, cx.encoder, &onto, &frame.view, &self.frame, &self.step);
        cx.cached(|_| KeptOverlayStore::default()).0 = Some(store);
        Ok(())
    }
}

/// The stages of [`OverlayInput`], for a frame that has no slots of its own.
pub struct OverlayStages {
    /// Before the end of the picture.
    pub under: Option<StageDesc>,
    /// Behind the finished picture, in this order.
    pub over: Vec<StageDesc>,
}

/// The target that [`overlay_stages`] needs beside the frame's own, when it
/// needs one.
pub fn overlay_target(cx: &FrameContext<'_>) -> Option<TargetDesc> {
    cx.input.overlay.all_meshes().next().is_some().then(|| TargetDesc::full(TargetId::HelpersDepth, cx.caps.depth))
}

/// What draws the view's [`OverlayInput`]. `light`: where the picture stands
/// before its end, [`TargetRef::Ldr`] in a game that has no light apart from it.
/// Nothing for an empty overlay.
pub fn overlay_stages(cx: &FrameContext<'_>, light: TargetRef) -> OverlayStages {
    let input = &cx.input.overlay;
    let filled = |lines: &Arc<OverlayLines>| !lines.is_empty();
    let under = match light {
        TargetRef::Ldr => Under::Picture,
        // An object alone: its light has its coverage in alpha.
        TargetRef::Hdr | TargetRef::Depth | TargetRef::Frame(_) if cx.input.studio.is_some() => Under::LightBehind,
        TargetRef::Hdr | TargetRef::Depth | TargetRef::Frame(_) => Under::Light,
    };
    let mut frame = OverlayFrame::of_lines(Arc::clone(input), under);
    let mesh_steps = frame.take_meshes(cx);
    let frame = Arc::new(frame);
    let hook = |step, color, depth| OverlayHook { frame: Arc::clone(&frame), step, color, depth };
    let own_depth = TargetRef::Frame(TargetId::HelpersDepth);
    let mut over = Vec::new();
    if input.pieces.iter().any(|piece| filled(&piece.lines)) {
        over.push(hook(Step::Pieces, TargetRef::Ldr, Some(TargetRef::Depth)).stage(StageId::HelpersOver));
    }
    for step in mesh_steps {
        if matches!(step, Step::Meshes { alone: false, .. }) {
            over.push(StageDesc::copy(StageId::HelpersOver, TargetRef::Depth, own_depth));
        }
        over.push(hook(step, TargetRef::Ldr, Some(own_depth)).stage(StageId::HelpersOver));
    }
    if input.on_top.as_ref().is_some_and(filled) {
        over.push(hook(Step::OnTop, TargetRef::Ldr, None).stage(StageId::HelpersOver));
    }
    let under = input.under.as_ref().is_some_and(filled).then(|| hook(Step::Under, light, Some(TargetRef::Depth)).stage(StageId::HelpersUnder));
    OverlayStages { under, over }
}

/// Puts the view's overlay into the slots `HelpersUnder` and `HelpersOver` of a
/// game's frame. No layer hides it.
pub struct OverlayFeature;

/// `light`: where the game's picture stands in the slot `HelpersUnder`.
macro_rules! draws_the_overlay {
    ($($game:ty, $slot:ident, $light:expr;)*) => {$(
        impl FrameFeature<$game> for OverlayFeature {
            fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
                out.extend(overlay_target(cx));
            }

            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                let stages = overlay_stages(cx, $light);
                if let Some(under) = stages.under {
                    out.push($slot::HelpersUnder, under);
                }
                for over in stages.over {
                    out.push($slot::HelpersOver, over);
                }
            }
        }
    )*};
}

draws_the_overlay! {
    Halo1Game, Halo1Slot, TargetRef::Ldr;
    Halo2Game, Halo2Slot, TargetRef::Ldr;
    Halo3Game, Halo3Slot, TargetRef::Hdr;
    ReachGame, ReachSlot, TargetRef::Hdr;
    Halo4Game, Halo4Slot, TargetRef::Hdr;
}

/// The overlay's lines over targets of a test's own, without a frame.
#[cfg(any(test, feature = "test-support"))]
pub struct OverlayRenderer {
    depth_format: wgpu::TextureFormat,
    store: std::sync::Mutex<OverlayStore>,
}

#[cfg(any(test, feature = "test-support"))]
impl OverlayRenderer {
    /// For scene depth of `depth_format` (the targets' `depth.format`).
    pub fn new(gpu: &Gpu, depth_format: wgpu::TextureFormat) -> Self {
        Self { depth_format, store: std::sync::Mutex::new(OverlayStore::new(gpu)) }
    }

    /// Records the pieces of `input` and its lines on top over `targets`, seen
    /// from `view`; its meshes need a world and stay out. Submit before the next
    /// call: both use the same buffers. Nothing for a depth target of another
    /// format.
    pub fn draw(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, targets: &SceneTargets, view: &View, input: &OverlayInput) {
        if targets.depth.format != self.depth_format {
            return;
        }
        let attached = |texture: &crate::rasterizer::GpuTexture| Attached { view: texture.view.clone(), format: texture.format };
        let onto = Onto { color: attached(&targets.ldr), depth: Some(attached(&targets.depth)) };
        let frame = Arc::new(OverlayFrame::of_lines(Arc::new(input.clone()), Under::Picture));
        let mut store = self.store.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for step in [Step::Pieces, Step::OnTop] {
            store.record(gpu, encoder, &onto, view, &frame, &step);
        }
    }
}

// ---------------------------------------------------------------------------
// Colors that several drawings share.

pub fn background_is_dark(background: [f32; 3]) -> bool {
    background.iter().sum::<f32>() / 3.0 < 0.5
}

/// Minor grid lines: a step off the background, toward the contrast.
pub fn grid_line_color(background: [f32; 3]) -> [f32; 3] {
    const STEP: f32 = 0.11;
    let step = if background_is_dark(background) {
        STEP
    } else {
        -STEP
    };
    background.map(|channel| (channel + step).clamp(0.0, 1.0))
}

/// How strongly collision and physics faces cover what is behind them.
pub const OVERLAY_FACE_OPACITY: f32 = 0.5;

/// How strongly the Material Editor's highlight covers the parts it lights.
pub const HIGHLIGHT_FILL_OPACITY: f32 = 0.45;

/// The flat color a preview draws untextured material `index` with, red, green
/// and blue; the Model Library's thumbnails share it.
pub fn material_color(index: u16) -> [u8; 3] {
    const COLORS: &[(u8, u8, u8)] = &[
        (132, 168, 188),
        (176, 166, 128),
        (142, 182, 150),
        (180, 136, 134),
        (150, 145, 190),
        (186, 154, 104),
        (126, 174, 176),
    ];
    let (r, g, b) = COLORS[index as usize % COLORS.len()];
    [r, g, b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::device;
    use crate::rasterizer::rasterizer_readback::read_back_rgba8;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::camera::flying_camera::FlyingCamera;

    const SIZE: [u32; 2] = [320, 240];

    /// From the origin along +x. `field_of_view` in degrees, 0 the rules' own.
    fn looking_ahead(field_of_view: f32) -> View {
        FlyingCamera { field_of_view, speed: 1.0, ..FlyingCamera::default() }.view(&CameraRules::PLAIN, SIZE)
    }

    /// Where `p` lands on `view`'s picture, in pixels. Row 0 of a read-back is
    /// the lowest.
    fn project(view: &View, p: [f32; 3]) -> [f32; 2] {
        let clip = view.clip(p);
        assert!(clip[3] > 1e-6, "ahead of the camera");
        std::array::from_fn(|i| (clip[i] / clip[3] * 0.5 + 0.5) * view.size[i] as f32)
    }

    fn pieces(lines: OverlayLines, see_through: bool) -> OverlayInput {
        OverlayInput { pieces: vec![OverlayPiece { lines: Arc::new(lines), see_through }], ..OverlayInput::default() }
    }

    #[test]
    fn a_box_has_twelve_edges_and_a_circle_sixteen_sides() {
        let mut lines = OverlayLines::default();
        lines.aabb(&Aabb { min: [0.0; 3], max: [1.0; 3] }, SELECTION_COLOR);
        assert_eq!(lines.len(), 12);
        lines.aabb(&Aabb::EMPTY, SELECTION_COLOR);
        assert_eq!(lines.len(), 12, "an empty box draws nothing");
        let mut sphere = OverlayLines::default();
        sphere.sphere([1.0, 2.0, 3.0], 2.0, SELECTION_COLOR);
        assert_eq!(sphere.len(), 3 * 16);
        for vertex in &sphere.vertices {
            let distance = (0..3).map(|i| (vertex.position[i] - [1.0, 2.0, 3.0][i]).powi(2)).sum::<f32>().sqrt();
            assert!((distance - 2.0).abs() < 1e-5);
        }
    }

    /// The structs of the shader are the Rust ones, and every entry the
    /// pipelines name is there.
    #[test]
    fn the_shader_is_valid_and_has_its_entries() {
        let module = naga::front::wgsl::parse_str(OVERLAY_WGSL).expect("the text parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module).expect("the text is valid");
        let entries: Vec<&str> = module.entry_points.iter().map(|entry| entry.name.as_str()).collect();
        for entry in ["vs_line", "vs_mesh", "vs_colored", "vs_skinned", "fs_visible", "fs_hidden", "fs_edge", "fs_light", "fs_solid"] {
            assert!(entries.contains(&entry), "{entry}");
        }
        assert_eq!((size_of::<ViewBlock>(), size_of::<Placed>(), size_of::<OverlayVertex>()), (128, 60, 16));
    }

    /// Clear the targets: LDR black, depth to `depth` (0 = far, 1 = near).
    fn clear(gpu: &Gpu, targets: &SceneTargets, depth: f32) {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("overlay test clear") });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay test clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.ldr.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth.view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(depth), store: wgpu::StoreOp::Store }),
                    stencil_ops: targets.depth.format.has_stencil_aspect().then_some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Store }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        gpu.queue.submit([encoder.finish()]);
    }

    fn encoder(gpu: &Gpu) -> wgpu::CommandEncoder {
        gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("overlay test") })
    }

    fn pixel(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
        let i = (y as usize * SIZE[0] as usize + x as usize) * 4;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    }

    /// The brightest red within a pixel of `at`.
    fn red_near(pixels: &[u8], at: [f32; 2]) -> u8 {
        let (x, y) = (at[0].round() as i64, at[1].round() as i64);
        let mut best = 0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (px, py) = (x + dx, y + dy);
                if px < 0 || py < 0 || px >= i64::from(SIZE[0]) || py >= i64::from(SIZE[1]) {
                    continue;
                }
                best = best.max(pixel(pixels, px as u32, py as u32)[0]);
            }
        }
        best
    }

    /// A box ahead of the camera: its color is at its projected corner over
    /// a far (cleared) depth; with no lines, nothing is (the control). Behind
    /// a near depth only the see-through pass shows it, faint; with
    /// see-through off, not at all (the control).
    #[test]
    fn the_box_color_is_at_its_projected_corner_and_hidden_parts_are_faint() {
        let Some(gpu) = device::gpu_for("overlay") else { return };
        let targets = SceneTargets::new(gpu, SIZE);
        let renderer = OverlayRenderer::new(gpu, targets.depth.format);
        let view = looking_ahead(0.0);
        let mut lines = OverlayLines::default();
        lines.aabb(&Aabb { min: [10.0, -2.0, -1.5], max: [12.0, 2.0, 1.5] }, [255, 0, 0, 255]);
        let corner = project(&view, [10.0, 2.0, 1.5]);
        let shoot = |depth: f32, input: &OverlayInput| {
            clear(gpu, &targets, depth);
            let mut encoder = encoder(gpu);
            renderer.draw(gpu, &mut encoder, &targets, &view, input);
            gpu.queue.submit([encoder.finish()]);
            read_back_rgba8(gpu, &targets.ldr)
        };
        let shown = shoot(0.0, &pieces(lines.clone(), true));
        assert!(red_near(&shown, corner) > 200, "the box's corner at {corner:?}");
        let none = shoot(0.0, &OverlayInput::default());
        assert_eq!(red_near(&none, corner), 0, "control: no lines, no color");
        assert!(none.as_chunks::<4>().0.iter().all(|p| p[0] == 0));
        let hidden = shoot(1.0, &pieces(lines.clone(), true));
        let faint = red_near(&hidden, corner);
        // The see-through alpha blended once per edge over the corner pixel
        // (two or three of the box's edges meet there): 1 - (1 - a)^k.
        let blended = |k: i32| 255.0 * (1.0 - (1.0 - SEE_THROUGH_ALPHA).powi(k));
        assert!((1..=3).any(|k| (f32::from(faint) - blended(k)).abs() <= 3.0), "behind the depth: faint ({faint}), the alpha over 1 to 3 edges");
        let off = shoot(1.0, &pieces(lines, false));
        assert_eq!(red_near(&off, corner), 0, "control: see-through off hides it");
    }

    /// The gizmo's on-top lines show at full color behind a near depth,
    /// see-through off; the same lines in the depth-tested list are hidden
    /// there (the control).
    #[test]
    fn on_top_lines_show_through_what_stands_in_front() {
        let Some(gpu) = device::gpu_for("overlay on top") else { return };
        let targets = SceneTargets::new(gpu, SIZE);
        let renderer = OverlayRenderer::new(gpu, targets.depth.format);
        let view = looking_ahead(0.0);
        let mut lines = OverlayLines::default();
        lines.aabb(&Aabb { min: [10.0, -2.0, -1.5], max: [12.0, 2.0, 1.5] }, [255, 0, 0, 255]);
        let corner = project(&view, [10.0, 2.0, 1.5]);
        let shoot = |input: &OverlayInput| {
            clear(gpu, &targets, 1.0);
            let mut encoder = encoder(gpu);
            renderer.draw(gpu, &mut encoder, &targets, &view, input);
            gpu.queue.submit([encoder.finish()]);
            read_back_rgba8(gpu, &targets.ldr)
        };
        let on_top = shoot(&OverlayInput { on_top: Some(Arc::new(lines.clone())), ..OverlayInput::default() });
        assert!(red_near(&on_top, corner) > 200, "on top: full color behind the near depth");
        let tested = shoot(&pieces(lines, false));
        assert_eq!(red_near(&tested, corner), 0, "control: the depth-tested list is hidden there");
    }

    /// Halo 2's debug lines write depth: a translucent triangle drawn after
    /// a nearer line is hidden on the line's pixels, which stay the line's
    /// color; the control, the same lines reading depth only, has the
    /// triangle's red blended over them. Away from the line the triangle
    /// shows either way.
    #[test]
    fn depth_writing_lines_hide_the_triangles_behind_them() {
        let Some(gpu) = device::gpu_for("overlay") else { return };
        let targets = SceneTargets::new(gpu, SIZE);
        let renderer = OverlayRenderer::new(gpu, targets.depth.format);
        let view = looking_ahead(72.0);
        let mut lines = OverlayLines::default();
        lines.line([10.0, -1.0, 0.0], [10.0, 1.0, 0.0], [0, 255, 0, 255]);
        lines.triangle([12.0, -3.0, -3.0], [12.0, 3.0, -3.0], [12.0, 0.0, 3.0], [255, 0, 0, 64]);
        let shoot = |write_depth: bool| {
            clear(gpu, &targets, 0.0);
            let mut encoder = encoder(gpu);
            renderer.draw(gpu, &mut encoder, &targets, &view, &pieces(OverlayLines { write_depth, ..lines.clone() }, false));
            gpu.queue.submit([encoder.finish()]);
            read_back_rgba8(gpu, &targets.ldr)
        };
        // The line's greenest pixel in the middle column, and a pixel of the
        // triangle off the line (the middle column, three eighths up).
        let on_line = |pixels: &[u8]| (0..SIZE[1]).map(|y| pixel(pixels, SIZE[0] / 2, y)).max_by_key(|p| p[1]).expect("a column");
        let written = shoot(true);
        let read_only = shoot(false);
        let (w, r) = (on_line(&written), on_line(&read_only));
        assert!(w[1] > 240 && w[0] <= 4, "writing depth: the line stays green ({w:?})");
        assert!(r[0] >= 40 && r[1] < 230, "control, reading only: the triangle's red over the line ({r:?})");
        for pixels in [&written, &read_only] {
            let off = pixel(pixels, SIZE[0] / 2, SIZE[1] * 3 / 8);
            assert!(off[0] >= 40 && off[1] == 0, "the triangle off the line ({off:?})");
        }
    }

    /// Of a solid only the nearest face tints the picture, whatever the order of
    /// its triangles; a volume to look into shows each of them.
    #[test]
    fn a_solid_tints_once_and_a_volume_with_every_face() {
        let Some(gpu) = device::gpu_for("overlay mesh") else { return };
        let targets = SceneTargets::new(gpu, SIZE);
        let view = looking_ahead(72.0);
        let sheet = |x: f32| [[x, -30.0, -30.0], [x, 30.0, -30.0], [x, 0.0, 30.0]];
        let geometry = Geometry::Triangles { vertices: Arc::from([sheet(12.0), sheet(10.0)].concat()), indices: Arc::from([0, 1, 2, 3, 4, 5]) };
        let shoot = |solid: bool| {
            clear(gpu, &targets, 0.0);
            let draw = MeshDraw {
                geometry: geometry.clone(),
                shape: Shape::Rigid { stride: 12, position: 0 },
                placed: 0..1,
                solid,
                shaded: false,
                edges: false,
                one_sided: false,
                bias: 0,
            };
            let columns = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            let mut frame = OverlayFrame::of_lines(Arc::default(), Under::Picture);
            frame.meshes.push(draw);
            frame.placed.push(Placed { columns, fill: [255, 0, 0, 128], edge: [0; 4], skin: 0 });
            let attached = |texture: &crate::rasterizer::GpuTexture| Attached { view: texture.view.clone(), format: texture.format };
            let onto = Onto { color: attached(&targets.ldr), depth: Some(attached(&targets.depth)) };
            let mut encoder = encoder(gpu);
            OverlayStore::new(gpu).record(gpu, &mut encoder, &onto, &view, &Arc::new(frame), &Step::Meshes { draws: 0..1, alone: true });
            gpu.queue.submit([encoder.finish()]);
            pixel(&read_back_rgba8(gpu, &targets.ldr), SIZE[0] / 2, SIZE[1] / 2)[0]
        };
        assert!(shoot(true).abs_diff(128) <= 2, "once: a half");
        assert!(shoot(false).abs_diff(191) <= 2, "twice: three quarters");
    }

    /// A still shows the object and its helpers: the ground grid and the
    /// Material Editor's highlight are the editor's own and stay out of it.
    /// The highlight draws after the other meshes.
    #[test]
    fn a_still_leaves_out_the_grid_and_the_highlight() {
        let mut lines = OverlayLines::default();
        lines.line([0.0; 3], [1.0, 0.0, 0.0], [255; 4]);
        let mesh = |fill| OverlayMesh { what: OverlaySource::Instances(vec![(0, PartChoice::All)]), fill, edge: None, depth_test: true };
        let input = OverlayInput {
            under: Some(Arc::new(lines.clone())),
            on_top: Some(Arc::new(lines)),
            meshes: vec![mesh([1; 4])],
            highlight: Some(mesh([2; 4])),
            revision: 3,
            ..OverlayInput::default()
        };
        let fills = |input: &OverlayInput| input.all_meshes().map(|mesh| mesh.fill).collect::<Vec<_>>();
        assert_eq!(fills(&input), [[1; 4], [2; 4]]);
        let still = input.for_still();
        assert!(still.under.is_none(), "the grid is left out");
        assert!(still.highlight.is_none(), "the highlight is left out");
        assert!(still.on_top.is_some(), "the helpers stay");
        assert_eq!(fills(&still), [[1; 4]], "the other meshes stay");
    }

    /// Halo 4's Cortana is a hologram, which lays no depth, and the grid is
    /// drawn after her: it must go behind what her light covers (a user saw it
    /// over her once). Where she shows, no pixel takes the grid's own color;
    /// the control: where the backdrop shows, the grid does. Bloom is off, so
    /// that nothing of hers spills onto the lines. The picture is 640 × 480:
    /// at the opening camera she covers about 450 pixels of a 320 × 240 one,
    /// too few for the control.
    ///
    /// She is see-through: the composite (`hologram_composite`, one and one
    /// minus her alpha) lays her light over the frame by her alpha, so where
    /// she shows is told by how much of the backdrop she hides, not by her
    /// light: a dim figure of alpha `a` and light `C` differs from a backdrop
    /// `B` by `C - a · B`, which on the page's dark backdrop can be under any
    /// tolerance. Over black and white (`C + T · background`) she shows where
    /// at most nine tenths of it shows through; there a grid line is dimmed by
    /// a tenth or more and cannot keep its own color.
    #[test]
    fn halo4_hologram_draws_over_the_grid() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_studio::Backdrop;
        use crate::render::views::render_view_frame::ViewInput;
        use blam_sim::game::game_rules::GameRules;
        use blam_tags::game::GameId;
        let Some(mut shot) = WorldShot::object(GameId::Halo4, (b"bipd", r"objects\characters\storm_cortana\storm_cortana")) else { return };
        shot.advance_to(2.0);
        let rules = GameRules::of(shot.preview.world.assets.game).camera;
        let view = shot.opening_camera().view(rules, [640, 480]);
        let bounds = shot.preview.world.assets.bounds;
        let [x, y, _] = bounds.center();
        let (z, reach) = (bounds.min[2], 4.0 * bounds.radius().max(1.0));
        let mut grid = OverlayLines::default();
        for step in -40..=40 {
            let along = step as f32 / 40.0 * reach;
            grid.line([x + along, y - reach, z], [x + along, y + reach, z], [150, 150, 150, 255]);
            grid.line([x - reach, y + along, z], [x + reach, y + along, z], [150, 150, 150, 255]);
        }
        let mut input = shot.input(view);
        Arc::make_mut(input.studio.as_mut().expect("an object's page")).switches.bloom = false;
        let bare = shot.draw(&input);
        assert!(bare.stats.errors.is_empty(), "{:?}", bare.stats.errors);
        let page = input.studio.as_ref().expect("an object's page").backdrop;
        let on = |shot: &mut WorldShot, input: &mut ViewInput, grey: f32| {
            Arc::make_mut(input.studio.as_mut().expect("an object's page")).backdrop = Backdrop::Theme([grey; 3]);
            shot.draw(input).ldr
        };
        let (black, white) = (on(&mut shot, &mut input, 0.0), on(&mut shot, &mut input, 1.0));
        Arc::make_mut(input.studio.as_mut().expect("an object's page")).backdrop = page;
        let shows: Vec<bool> = black.as_chunks::<4>().0.iter().zip(white.as_chunks::<4>().0).map(|(b, w)| {
            (0..3).map(|c| f32::from(w[c].saturating_sub(b[c]))).sum::<f32>() / (3.0 * 255.0) <= 0.9
        }).collect();
        input.overlay = Arc::new(OverlayInput { under: Some(Arc::new(grid)), ..OverlayInput::default() });
        let gridded = shot.draw(&input);
        let pixels = |ldr: &[u8]| ldr.as_chunks::<4>().0.iter().map(|&[r, g, b, _]| [r, g, b]).collect::<Vec<_>>();
        let (bare, gridded) = (pixels(&bare.ldr), pixels(&gridded.ldr));
        let near = |a: [u8; 3], b: [u8; 3], tolerance: u8| a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= tolerance);
        let backdrop = bare[0];
        // The grid's color: the commonest it lays on the backdrop.
        let mut counts = std::collections::HashMap::new();
        for (off, on) in bare.iter().zip(&gridded) {
            if near(*off, backdrop, 2) && !near(*on, *off, 8) {
                *counts.entry(*on).or_insert(0usize) += 1;
            }
        }
        let on_backdrop = counts.values().sum::<usize>();
        let (line, _) = counts.into_iter().max_by_key(|&(_, count)| count).expect("the grid draws");
        let her = shows.iter().filter(|&&shows| shows).count();
        let over_her = shows.iter().zip(bare.iter().zip(&gridded)).filter(|&(&shows, (off, on))| shows && !near(*on, *off, 2) && near(*on, line, 3)).count();
        eprintln!("grid color {line:?}: {on_backdrop} pixels on the backdrop, {over_her} of her {her} pixels");
        assert!(on_backdrop > 1000, "control: the grid draws on the backdrop: {on_backdrop}");
        assert!(her > 1000, "control: she is in the picture: {her}");
        assert!(over_her < 20, "the grid draws over the hologram: {over_her} pixels");
    }

    /// The ground grid goes under the game's composite: its slot comes before
    /// the composite in every game that has one, and on a Halo 4 object's
    /// page its stage tests the object's depth without writing the depth the
    /// composite reads. Controls: lines that write depth make a stage that
    /// writes it, and no grid adds no stage.
    #[test]
    fn the_grid_goes_under_the_games_composite() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
        use blam_sim::game::game_rules::GameRules;
        use blam_tags::game::GameId;
        assert!(Halo3Slot::HelpersUnder < Halo3Slot::Composite);
        assert!(ReachSlot::HelpersUnder < ReachSlot::Composite);
        assert!(Halo4Slot::HelpersUnder < Halo4Slot::Composite);

        let Some(mut shot) = WorldShot::object(GameId::Halo4, (b"bipd", r"objects\characters\storm_cortana\storm_cortana")) else { return };
        let view = shot.opening_camera().view(GameRules::of(Some(GameId::Halo4)).camera, SIZE);
        let mut input = shot.input(view);
        let grid = |write_depth: bool| {
            let mut lines = OverlayLines { write_depth, ..OverlayLines::default() };
            lines.line([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [150, 150, 150, 255]);
            Arc::new(OverlayInput { under: Some(Arc::new(lines)), ..OverlayInput::default() })
        };
        let mut under = |shot: &mut WorldShot, overlay: Arc<OverlayInput>| {
            input.overlay = overlay;
            let frame = shot.frame(&input);
            let stages = &frame.stages.stages;
            let composite = stages.iter().position(|stage| stage.id == StageId::Composite).expect("Halo 4's composite");
            stages.iter().position(|stage| stage.id == StageId::HelpersUnder).map(|at| (at < composite, stages[at].depth_read_only, stages[at].targets.depth))
        };
        assert_eq!(under(&mut shot, grid(false)), Some((true, true, Some(TargetRef::Depth))), "the grid before the composite, the depth only tested");
        assert_eq!(under(&mut shot, grid(true)).map(|(_, read_only, _)| read_only), Some(false), "control: lines that write depth");
        assert_eq!(under(&mut shot, Arc::new(OverlayInput::default())), None, "control: no grid, no stage");
    }
}
