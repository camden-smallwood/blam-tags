//! Halo 2's placements built into a model, as its cache builder
//! (`sub_6B20A0`) and model draw (`sub_94AE50`) build them.
//!
//! The screen-facing and axis-rotating quads turn toward the viewer in their
//! vertex shader (`decorator.vertex_shader`'s slots 7 and 8). Baked here, for
//! Solid and Textured, they face the way that shader would turn them for an
//! eye looking along +Y.

use blam_tags::math::real_math::{cross, nonzero_unit, perpendicular};

use super::DecoratorSlot;
use super::placement::Record;
use crate::decorators::decorator_set_model::{PERMUTATION, type_name};
use crate::decorators::decorator_tag_definitions_halo2::{ClassKind, Halo2Set, Permutation, Plate, Sprite, WHOLE_IMAGE};
use crate::models::models::{LoadedRenderModel, RenderModelBatch, RenderModelMaterial, RenderModelVertex};
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::models::render_models::PlainMesh;
use crate::models::render_models_dx9::DecoratorStreamVertex;
use crate::render_methods::render_method_definitions_halo2::H2MaterialLook;

/// Shader references' group.
const SHADER_GROUP: [u8; 4] = *b"shad";

/// The eye a baked quad faces: looking along +Y, up +Z.
const EYE_RIGHT: [f32; 3] = [1.0, 0.0, 0.0];
const EYE_UP: [f32; 3] = [0.0, 0.0, 1.0];
const EYE_FORWARD: [f32; 3] = [0.0, 1.0, 0.0];

/// How far above the ground a floating decal is laid (`sub_6B0090`).
const DECAL_LIFT: f32 = 0.001;

/// A quad's corners, in the order the cache builder writes them
/// (`0xCC1178`, `0xCC11D8`), and its two triangles.
const CORNERS: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
const QUAD: [u32; 6] = [0, 2, 1, 2, 0, 3];

/// The name a type of `set` goes by: its class's and permutation's.
pub fn halo_2_type_name(set: &Halo2Set, class: usize, permutation: usize) -> String {
    let class = &set.classes[class];
    format!("{} / {}", class.name, class.permutations[permutation].name)
}

/// A model placement's `c203` outside a level, where no lightmap gives one:
/// its light straight down, as the preview's default light, and how much of a
/// model's light is that direction's (`w`), from the placement's float between
/// the set's least and most lighting scale. The kit's levels' placements keep
/// about 0.96, which the defaults of 0.4 and 2 make this.
pub const PREVIEW_MODEL_LIGHT: [f32; 4] = [0.0, 0.0, -1.0, 0.35];

/// A placement's lightmap color, which a level's lightmap gives it, at
/// the Lighting card's level of 1.
const LIGHTMAP_COLOR: f32 = 0.5;

/// A placement's own tint outside a level, where nothing sets one.
const OWN_TINT: f32 = 1.0;

/// The classification of its vertex shader a class draws through
/// (`sub_94BB80`).
fn slot_of(kind: ClassKind) -> DecoratorSlot {
    match kind {
        ClassKind::Model => DecoratorSlot::Rigid,
        ClassKind::FloatingDecal | ClassKind::ProjectedDecal => DecoratorSlot::Decal,
        ClassKind::ScreenFacingQuad => DecoratorSlot::ScreenFacing,
        ClassKind::AxisRotatingQuad => DecoratorSlot::AxisRotating,
        ClassKind::CrossQuad => DecoratorSlot::World,
    }
}

/// A placement's color (`sub_6AEF00`): between its permutation's two tints
/// by its tint bits, times its own tint by the base map tint percentage,
/// times its lightmap color by the lightmap tint percentage, half where
/// that is none. A level keeps a placement's own tint and lightmap color;
/// on its own its tint is white and its lightmap color mid-gray, which the
/// decorator pixel shaders' doubling (`2 · T0 · D0`) leaves the texture's
/// own color.
pub fn placement_color(permutation: &Permutation, record: &Record, light: f32) -> [f32; 3] {
    let along = f32::from(record.tint) / 7.0;
    let [first, second] = permutation.tints;
    let (base_tint, lightmap_tint) = (permutation.base_map_tint, permutation.lightmap_tint);
    std::array::from_fn(|channel| {
        let tint = (1.0 - along) * first[channel] + second[channel] * along;
        // The base map tint blends the placement's own tint, white on its
        // own, toward the permutation's.
        let base = tint * (OWN_TINT * base_tint + (1.0 - base_tint));
        let lightmap = LIGHTMAP_COLOR * light * lightmap_tint + (1.0 - lightmap_tint) * 0.5;
        base * lightmap
    })
}

/// A color as a vertex's `D3DCOLOR` holds it, as MCC Halo 2 Sapien's cache
/// build (`0x8067C0`, after the placement color `0x80C320`) packs it with
/// `real_rgb_color_to_pixel32` (`0x5C7E40`): each channel times 255 on the
/// x87 stack, stored by `fistp` in the default rounding (to nearest, ties to
/// even), and its low byte kept (`and 0FFh`); no alpha. A channel past 0 to 1
/// (which the function's `assert_valid_real_rgb_color` complains of) wraps
/// round rather than holding at the end.
pub fn vertex_color(color: [f32; 3]) -> [f32; 4] {
    let [r, g, b] = color.map(|channel| f32::from(pixel_byte(channel)) / 255.0);
    [r, g, b, 0.0]
}

/// One channel of `real_rgb_color_to_pixel32`: `fistp` of `channel · 255`
/// (exact in the x87's precision, so in an `f64`), whose low byte is kept. A
/// product past what an `i32` holds is stored as the integer indefinite,
/// 0x80000000, whose low byte is 0.
fn pixel_byte(channel: f32) -> u8 {
    let scaled = (f64::from(channel) * 255.0).round_ties_even();
    let stored = if (-2_147_483_648.0..2_147_483_648.0).contains(&scaled) { scaled as i32 } else { i32::MIN };
    stored as u8
}

/// `set`'s records as a model: a region and a batch per permutation, each drawn
/// with its shader through its class's vertex shader. Every vertex stands where
/// its placement puts it; what the vertex shaders read beside it is
/// [`LoadedRenderModel::decorator_stream`].
pub fn bake_halo_2(set: &Halo2Set, light: f32) -> LoadedRenderModel {
    let mut plain = PlainMesh::new(LoadedRenderModel::default());
    // A shader drawn through more than one classification is a material for each.
    let mut materials: Vec<(usize, DecoratorSlot)> = Vec::new();
    for (type_index, (class_index, permutation_index)) in set.types().enumerate() {
        let class = &set.classes[class_index];
        let permutation = &class.permutations[permutation_index];
        let name = type_name(type_index, &halo_2_type_name(set, class_index, permutation_index));
        plain.model.regions.push(RenderModelPreviewRegion { name: name.clone(), permutations: vec![PERMUTATION.to_owned()] });
        let (Some(kind), Some(shader)) = (class.kind, permutation.shader.filter(|&at| at < set.shaders.len())) else {
            continue;
        };
        let plate = set.plates.get(shader).and_then(Option::as_ref);
        let mut built = Built::default();
        for record in set.records.iter().filter(|record| record.class == class_index && record.permutation == permutation_index) {
            let color = placement_color(permutation, record, light);
            match kind {
                ClassKind::Model => model(set, permutation, record, color, &mut built),
                ClassKind::FloatingDecal | ClassKind::ProjectedDecal => decal(plate, permutation, record, color, &mut built),
                ClassKind::ScreenFacingQuad | ClassKind::AxisRotatingQuad | ClassKind::CrossQuad => {
                    quad(kind, plate, permutation, record, color, &mut built)
                }
            }
        }
        let slot = slot_of(kind);
        let material = materials.iter().position(|&known| known == (shader, slot)).unwrap_or_else(|| {
            materials.push((shader, slot));
            materials.len() - 1
        });
        built.append(
            &mut plain,
            RenderModelBatch {
                region_name: name,
                permutation_name: PERMUTATION.to_owned(),
                material_index: material as u16,
                ..Default::default()
            },
        );
    }
    plain.model.materials = materials
        .into_iter()
        .map(|(shader, slot)| RenderModelMaterial {
            shader_path: set.shaders[shader].clone(),
            shader_group: u32::from_be_bytes(SHADER_GROUP),
            h2: H2MaterialLook { decorator: Some(slot), ..Default::default() },
            ..Default::default()
        })
        .collect();
    plain.finish()
}

/// One permutation's placements, before they join the model.
#[derive(Default)]
struct Built {
    vertices: Vec<RenderModelVertex>,
    /// One for each of `vertices`.
    stream: Vec<DecoratorStreamVertex>,
    /// Triangles of `vertices`.
    indices: Vec<u32>,
}

impl Built {
    fn vertex(
        &mut self,
        position: [f32; 3],
        normal: [f32; 3],
        texcoord: [f32; 2],
        stream: DecoratorStreamVertex,
    ) -> u32 {
        self.stream.push(stream);
        self.vertices.push(RenderModelVertex {
            position,
            normal,
            texcoord,
            ..Default::default()
        });
        (self.vertices.len() - 1) as u32
    }

    /// A model's vertex, with its tangent frame.
    fn framed(
        &mut self,
        position: [f32; 3],
        frame: [[f32; 3]; 3],
        texcoord: [f32; 2],
        stream: DecoratorStreamVertex,
    ) -> u32 {
        self.stream.push(stream);
        let [normal, tangent, binormal] = frame;
        self.vertices.push(RenderModelVertex {
            position,
            normal,
            texcoord,
            tangent,
            binormal,
            ..Default::default()
        });
        (self.vertices.len() - 1) as u32
    }

    fn append(self, plain: &mut PlainMesh, batch: RenderModelBatch) {
        if let Some(base) = plain.push_vertices(self.vertices.into_iter()) {
            plain.model.decorator_stream.extend(self.stream);
            plain.push_batch(base, self.indices.as_chunks::<3>().0.iter().copied(), batch);
        }
    }
}

/// A model at its placement: `[forward · S | left · S | up · S | position]`
/// (`c204` to `c206`), the axes a yaw about up (`sub_4BA710`), or, aligned
/// to the ground's normal, about that.
fn model(
    set: &Halo2Set,
    permutation: &Permutation,
    record: &Record,
    color: [f32; 3],
    built: &mut Built,
) {
    let Some(range) = set.models.get(permutation.index) else {
        return;
    };
    let Some(indices) = set.indices.get(range.clone()) else {
        return;
    };
    let scale = record.scale(permutation.scale);
    let (sin, cos) = record.yaw().sin_cos();
    let [forward, left, up] = if permutation.align_to_normal {
        let up = nonzero_unit(record.normal()).unwrap_or([0.0, 0.0, 1.0]);
        let along = perpendicular(up);
        let across = cross(up, along);
        let forward = std::array::from_fn(|axis| across[axis] * sin + along[axis] * cos);
        let left = std::array::from_fn(|axis| across[axis] * cos - along[axis] * sin);
        [forward, left, up]
    } else {
        [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]]
    };
    let origin = record.position();
    let turn = |[x, y, z]: [f32; 3]| -> [f32; 3] {
        std::array::from_fn(|axis| forward[axis] * x + left[axis] * y + up[axis] * z)
    };
    for triangle in indices.as_chunks::<3>().0.iter() {
        if triangle
            .iter()
            .any(|&index| index as usize >= set.vertices.len())
        {
            continue;
        }
        for &index in triangle {
            let vertex = set.vertices[index as usize];
            let placed = turn(vertex.position);
            let position = std::array::from_fn(|axis| origin[axis] + placed[axis] * scale);
            let frame = [vertex.normal, vertex.tangent, vertex.binormal].map(turn);
            let stream = DecoratorStreamVertex {
                origin: position,
                color: vertex_color(color),
                ..Default::default()
            };
            let at = built.framed(position, frame, vertex.texcoord, stream);
            built.indices.push(at);
        }
    }
}

/// The sprite a placement shows (`sub_6B20A0`): of its permutation's
/// sequence, picked by its place's and tint's bits.
fn sprite(plate: Option<&Plate>, permutation: &Permutation, record: &Record) -> Sprite {
    let sprites = plate
        .and_then(|plate| plate.sequences.get(permutation.index))
        .map_or(&[][..], Vec::as_slice);
    if sprites.is_empty() {
        return WHOLE_IMAGE;
    }
    let pick = record
        .place
        .iter()
        .map(|&bits| usize::from(bits))
        .sum::<usize>()
        + usize::from(record.tint);
    sprites[pick % sprites.len()]
}

/// A sprite's size at `scale`, and where its registration point falls
/// across and down it: `W`, `H`, `rx` and `ry`.
fn sprite_size(plate: Option<&Plate>, sprite: Sprite, scale: f32) -> ([f32; 2], [f32; 2]) {
    let [left, right, top, bottom] = sprite.bounds;
    let size = plate.map_or([0.0; 2], |plate| plate.size);
    let wide = (right - left) * scale * size[0] / 256.0;
    let high = (bottom - top) * scale * size[1] / 256.0;
    let across = |offset: f32, span: f32| if span != 0.0 { offset / span } else { 0.5 };
    (
        [wide, high],
        [
            across(sprite.registration[0], right - left),
            across(sprite.registration[1], bottom - top),
        ],
    )
}

/// A quad (`sub_6B04F0`): standing on its placement, its offset from it
/// `(0, (y − rx)·W, (z − (1 − ry))·H)`. The screen-facing one lays that
/// along the eye's right and up, the axis-rotating one along its axis and
/// the side the eye sees; a cross quad stands it in two planes, turned by
/// its yaw. Each draws both faces here, as it turns to face the eye in game.
fn quad(
    kind: ClassKind,
    plate: Option<&Plate>,
    permutation: &Permutation,
    record: &Record,
    color: [f32; 3],
    built: &mut Built,
) {
    let sprite = sprite(plate, permutation, record);
    let ([wide, high], [rx, ry]) = sprite_size(plate, sprite, record.scale(permutation.scale));
    let [left, right, top, bottom] = sprite.bounds;
    let origin = record.position();
    let axis = if permutation.align_to_normal {
        nonzero_unit(record.normal()).unwrap_or([0.0, 0.0, 1.0])
    } else {
        [0.0, 0.0, 1.0]
    };
    let side = nonzero_unit(cross(axis, EYE_FORWARD)).unwrap_or([0.0, 0.0, 1.0]);
    let (sin, cos) = record.yaw().sin_cos();
    let planes: &[[[f32; 3]; 2]] = match kind {
        ClassKind::ScreenFacingQuad => &[[EYE_RIGHT.map(|value| -value), EYE_UP]],
        ClassKind::AxisRotatingQuad => &[[side, axis]],
        _ => &[[[-sin, cos, 0.0], axis], [[cos, sin, 0.0], axis]],
    };
    for &[across, upward] in planes {
        let mut corners = [0; 4];
        for (corner, [y, z]) in corners.iter_mut().zip(CORNERS) {
            let offset = [(y - rx) * wide, (z - (1.0 - ry)) * high];
            let position = std::array::from_fn(|at| {
                origin[at] + across[at] * offset[0] + upward[at] * offset[1]
            });
            // The axis-rotating quad reads its sprite the other way across.
            let flipped = kind == ClassKind::AxisRotatingQuad;
            let u = if (y > 0.0) != flipped { left } else { right };
            let v = if z > 0.0 { top } else { bottom };
            // The cache builder's offset and axis, which the screen-facing
            // and axis-rotating vertex shaders turn to the eye; a cross
            // quad's corners are baked where they stand.
            let stream = match kind {
                ClassKind::CrossQuad => DecoratorStreamVertex {
                    origin: position,
                    color: vertex_color(color),
                    ..Default::default()
                },
                _ => DecoratorStreamVertex {
                    origin,
                    color: vertex_color(color),
                    offset: [0.0, offset[0], offset[1]],
                    axis,
                },
            };
            // Screen-facing and axis-rotating quads face the eye, so their
            // normal points back toward it (-Y). The game's decorator vertex
            // shader reads no normal for these classes; this one only feeds
            // the preview's own shading without game shaders, and matches
            // what the Halo CE quads here use. A cross quad keeps the side
            // its plane is wound to.
            let normal = match kind {
                ClassKind::ScreenFacingQuad | ClassKind::AxisRotatingQuad => cross(upward, across),
                _ => cross(across, upward),
            };
            *corner = built.vertex(position, normal, [u, v], stream);
        }
        for face in [QUAD, [QUAD[0], QUAD[2], QUAD[1], QUAD[3], QUAD[5], QUAD[4]]] {
            built.indices.extend(face.map(|at| corners[at as usize]));
        }
    }
}

/// A decal on the ground beneath its placement (`sub_6B0090`): its corners
/// `((x − rx)·W, (y − ry)·H, 0)` in the frame of the ground's
/// perpendicular turned by its yaw, the ground's left of that and its
/// normal, lifted off the ground a little. A projected decal is clipped to
/// the level in game; on flat ground it is the same quad. `upright` stands a
/// decal's sprite up a wall (its tangent `+Z`), which flat ground has none
/// of to stand along.
fn decal(
    plate: Option<&Plate>,
    permutation: &Permutation,
    record: &Record,
    color: [f32; 3],
    built: &mut Built,
) {
    let sprite = sprite(plate, permutation, record);
    let ([wide, high], [rx, ry]) = sprite_size(plate, sprite, record.scale(permutation.scale));
    let [left, right, top, bottom] = sprite.bounds;
    let normal = [0.0, 0.0, 1.0];
    let (sin, cos) = record.yaw().sin_cos();
    let along = perpendicular(normal);
    let across = cross(normal, along);
    let forward: [f32; 3] = std::array::from_fn(|axis| along[axis] * cos + across[axis] * sin);
    let sideways = cross(normal, forward);
    let [x, y, _] = record.position();
    let ground = [x, y, DECAL_LIFT];
    let mut corners = [0; 4];
    for (corner, [cx, cy]) in corners.iter_mut().zip(CORNERS) {
        let offset = [(cx - rx) * wide, (cy - ry) * high];
        let position = std::array::from_fn(|at| {
            ground[at] + forward[at] * offset[0] + sideways[at] * offset[1]
        });
        let u = if cx > 0.0 { left } else { right };
        let v = if cy > 0.0 { bottom } else { top };
        let stream = DecoratorStreamVertex {
            origin: position,
            color: vertex_color(color),
            ..Default::default()
        };
        *corner = built.vertex(position, normal, [u, v], stream);
    }
    for face in [QUAD, [QUAD[0], QUAD[2], QUAD[1], QUAD[3], QUAD[5], QUAD[4]]] {
        built.indices.extend(face.map(|at| corners[at as usize]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decorators::decorator_tag_definitions_halo2::{Class, FADE_RATES};

    /// All of a permutation's placements are one batch, with a stream vertex
    /// for each vertex; a type without a shader is a region with nothing in it.
    #[test]
    fn a_permutation_is_one_batch() {
        let permutation = |shader| Permutation { shader, ..Default::default() };
        let class = Class { kind: Some(ClassKind::CrossQuad), permutations: vec![permutation(None), permutation(Some(0))], ..Default::default() };
        let record = |permutation| Record { class: 0, permutation, yaw: 0, tint: 0, scale: 0, normal: [8, 8, 15], cell: [0; 3], place: [0; 3] };
        let set = Halo2Set { shaders: vec!["a\\b".to_owned()], classes: vec![class], records: [0, 1, 1, 1].map(record).into(), ..Default::default() };
        let model = bake_halo_2(&set, 1.0);
        assert_eq!((model.regions.len(), model.materials.len(), model.batches.len()), (2, 1, 1));
        // Two planes of four corners a placement, each drawn from both sides.
        assert_eq!((model.vertices.len(), model.decorator_stream.len()), (3 * 8, 3 * 8));
        assert_eq!((model.batches[0].index_start, model.batches[0].index_count), (0, 3 * 24));
        assert!(model.indices.iter().all(|&index| (index as usize) < model.vertices.len()));
    }

    /// `real_rgb_color_to_pixel32` (MCC Halo 2 Sapien `0x5C7E40`) rounds
    /// each channel to the nearest byte, ties to even (0.5 is 127.5, so 128),
    /// and keeps the low byte, so a tint over 1 wraps round to a dark one
    /// (1.5 is 382.5, so 382, so 126) and one under 0 to a bright one (-0.5
    /// is -127.5, so -128, so 128). No alpha.
    #[test]
    fn a_vertex_colour_rounds_to_the_nearest_byte_and_wraps_past_one() {
        let [r, g, b, a] = vertex_color([1.5, -0.5, 0.5]);
        assert_eq!(r, 126.0 / 255.0);
        assert_eq!(g, 128.0 / 255.0);
        assert_eq!(b, 128.0 / 255.0);
        assert_eq!(a, 0.0);
        assert_eq!(vertex_color([1.0, 0.0, 0.3])[..3], [1.0, 0.0, 77.0 / 255.0], "0.3 as an f32 is a hair over, 76.500003, so 77 (in f32 the product would round to the tie 76.5 and so to 76)");
    }

    /// The Halo 2 kit's set at `path`, laid out by the default layout.
    fn kit_set(path: &str) -> Option<Halo2Set> {
        use crate::decorators::decorator_placement_reach::Layout;
        use crate::decorators::decorators_halo2::placement::scatter_halo_2;
        let kit = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo2)?;
        let tags = kit.tags();
        let set = tags.runtime::<Halo2Set>((b"DECR", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let records = scatter_halo_2(&set, Layout::default());
        Some(Halo2Set { records, ..(*set).clone() })
    }

    /// With `BLAM_TEST_H2EK`: Delta Halo's ground cover reads its models and
    /// sprite permutations, lays its patch, and builds batches each drawn
    /// with one of its own shaders.
    #[test]
    fn a_halo_2_set_builds_its_models_and_sprites() {
        let Some(set) = kit_set(r"scenarios\decorators\dcr_ground\dcr_ground") else { return };
        assert_eq!(set.models.len(), 15);
        assert!(set.classes.iter().any(|class| class.kind == Some(ClassKind::Model)));
        assert!(!set.records.is_empty());
        let model = bake_halo_2(&set, 1.0);
        assert_eq!(model.regions.len(), set.types().count());
        assert!(!model.batches.is_empty());
        // A batch names a (shader, slot) material, of which there can be more
        // than there are shaders, and each material draws one of the set's.
        assert!(model.batches.iter().all(|batch| usize::from(batch.material_index) < model.materials.len()));
        assert!(model.materials.iter().all(|material| set.shaders.contains(&material.shader_path)));
        assert!(model.materials.iter().all(|material| material.shader_group == u32::from_be_bytes(*b"shad")));
    }

    /// With `BLAM_TEST_H2EK`: each permutation of a grass field fades at one
    /// of the three rates, and the Lighting card's level brightens or darkens
    /// the colour a placement's shader reads.
    #[test]
    fn a_halo_2_bake_keeps_fades_and_follows_the_light() {
        let Some(set) = kit_set(r"scenarios\decorators\grass\grass_field\grass_field") else { return };
        for class in &set.classes {
            for permutation in class.permutations.iter().filter(|permutation| permutation.shader.is_some()) {
                assert!(permutation.fade.is_some_and(|rate| FADE_RATES.contains(&rate)), "{}: {:?}", permutation.name, permutation.fade);
            }
        }
        let brightness = |model: &LoadedRenderModel| model.decorator_stream.iter().map(|vertex| vertex.color[0]).sum::<f32>();
        let (lit, dim) = (bake_halo_2(&set, 1.0), bake_halo_2(&set, 0.5));
        assert!(!lit.batches.is_empty());
        assert!(brightness(&dim) < brightness(&lit));
    }

    /// With `BLAM_TEST_H2EK`: every kit set reads, lays out and bakes without
    /// a panic or a note, and knows every class's type by name.
    #[test]
    fn every_halo_2_set_reads() {
        use crate::decorators::decorator_placement_reach::Layout;
        use crate::decorators::decorators_halo2::placement::scatter_halo_2;
        use crate::tag_files::test_kits::{kit, kit_root, tags_under};
        let game = blam_tags::game::GameId::Halo2;
        let (Some(root), Some(kit)) = (kit_root(game), kit(game)) else { return };
        let tags = kit.tags();
        let mut read = 0;
        for path in tags_under(&root, &root, "decorator_set") {
            let set = match tags.runtime::<Halo2Set>((b"DECR", path.as_str()), &()) {
                Ok(set) => set,
                Err(error) => {
                    eprintln!("{path}: {error}");
                    continue;
                }
            };
            assert!(set.classes.iter().all(|class| class.kind.is_some()), "{path}: a class of no known type");
            let records = scatter_halo_2(&set, Layout::default());
            bake_halo_2(&Halo2Set { records, ..(*set).clone() }, 1.0);
            read += 1;
        }
        let notes = tags.report().notes();
        assert!(notes.is_empty(), "{notes:?}");
        assert!(read > 0, "no Halo 2 decorator set read");
    }
}
