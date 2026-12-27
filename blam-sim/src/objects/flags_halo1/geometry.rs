//! A Halo CE flag's cloth as model geometry (`flag_tesselate_region`): the tag read, its cells
//! tessellated and appended to the model.

use super::*;
use crate::objects::antennas::{own_reference, reference};
use crate::objects::cloth::ClothDefinition;
use crate::tag_files::runtime_tag::BuildContext;
use crate::tag_files::tag_options_halo1::CeOption;
use blam_tags::TagStruct;
use blam_tags::game::GameId;

pub(crate) fn read_flag(cx: &BuildContext<'_>, root: TagStruct<'_>) -> Option<ClothDefinition> {
    let width = usize::try_from(root.read_int_any("width")?).ok()?;
    let height = usize::try_from(root.read_int_any("height")?).ok()?;
    if !(2..40).contains(&width) || height < 2 || width.checked_mul(height)? >= 225 {
        return None;
    }
    let (shaders, physics) = if cx.game() == Some(GameId::HaloCeSpeartest) {
        // Its material is in the flag itself.
        ([None, Some(own_reference(cx))], FlagPhysics::Speartest { air_friction: root.read_real("air friction coefficient").unwrap_or(0.0) })
    } else {
        let blue = reference(root, "blue flag shader")?;
        let physics = cx.noted(cx.runtime::<PointPhysicsDefinition>(root.reference("physics")?, &()))?;
        ([reference(root, "red flag shader"), Some(blue)], FlagPhysics::Points(physics))
    };
    let shader = shaders.iter().flatten().next().cloned();
    let attachments: Vec<_> = root.elements("attachment points").iter().map(|point| (
        point.read_int_any("height_to_next_attachment").unwrap_or(0) as i32,
        point.read_string("marker name").unwrap_or_default(),
    )).collect();
    let attach_marker = attachments.first()?.1.clone();
    let cells = cell_shapes(root, width, height, &attachments);
    let real = |name| root.read_real(name).unwrap_or(0.0);
    let cell = [real("cell width"), real("cell height")];
    let mut places = Vec::with_capacity(width * height);
    let mut uvs = Vec::with_capacity(width * height);
    let mut indices = Vec::new();
    for x in 0..width {
        for y in 0..height {
            places.push([x as f32 * cell[0], 0.0, -(y as f32) * cell[1]]);
            uvs.push([x as f32 / (width - 1) as f32, y as f32 / (height - 1) as f32]);
            if x + 1 == width || y + 1 == height {
                continue;
            }
            let (tl, tr, bl, br) = ((x * height + y) as u32, ((x + 1) * height + y) as u32,
                (x * height + y + 1) as u32, ((x + 1) * height + y + 1) as u32);
            match cells[x * (height - 1) + y] {
                CellShape::Whole => indices.extend([tl, tr, bl, bl, tr, br]),
                CellShape::NoBottomRight => indices.extend([tl, bl, tr]),
                CellShape::NoTopRight => indices.extend([tl, bl, br]),
                CellShape::NoBottomLeft => indices.extend([tl, br, tr]),
                CellShape::NoTopLeft => indices.extend([bl, br, tr]),
                CellShape::Empty => {}
            }
        }
    }
    let (width, height) = (width as u16, height as u16);
    Some(ClothDefinition {
        tag: own_reference(cx), rules: cx.rules().cloth, places, uvs, indices, grid: [width, height],
        links: Vec::new(), attach_marker, secondary_marker: String::new(), spheres: Vec::new(),
        iterations: 0, gravity: 0.0, drag: 0.0, wind_scale: 0.0, flappiness: 0.0,
        shader, top: false,
        flag: Some(CeFlagShape {
            width, height, cell, physics, wind_noise: real("wind noise"), attachments,
            attached_edge: AttachedEdge::read(root, "attached edge shape").unwrap_or_default(),
            trailing_edge: TrailingEdge::read(root, "trailing edge shape").unwrap_or_default(),
            shaders,
        }),
    })
}

/// How a cell of the flag's grid is cut, as the game numbers them (0 to 5):
/// whole (two triangles), empty, or one triangle, named by the corner it
/// leaves out, with x across the width and y down the height.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CellShape {
    #[default]
    Whole,
    Empty,
    NoBottomRight,
    NoTopRight,
    NoBottomLeft,
    NoTopLeft,
}

impl CellShape {
    /// Whole on the near side of a cut, empty on the far.
    pub fn whole_unless(cut: bool) -> Self {
        if cut { Self::Empty } else { Self::Whole }
    }
}

/// `flag_tesselate_region`: across a square of cells, the diagonal takes
/// `shape`, the cells past it none, and the rest stay whole.
pub fn tesselate_region(
    cells: &mut [CellShape],
    width: usize,
    height: usize,
    x: i32,
    y: i32,
    size: i32,
    shape: CellShape,
) {
    for at_x in x..x + size {
        for at_y in y..y + size {
            if at_x < 0 || at_y < 0 || at_x >= width as i32 - 1 || at_y >= height as i32 - 1 {
                continue;
            }
            let across = if matches!(shape, CellShape::NoBottomLeft | CellShape::NoTopLeft) {
                at_x - x
            } else {
                size - at_x + x - 1
            };
            let down = if matches!(shape, CellShape::NoBottomLeft | CellShape::NoBottomRight) {
                at_y - y
            } else {
                y - at_y + size - 1
            };
            cells[at_x as usize * (height - 1) + at_y as usize] = if across == down {
                shape
            } else {
                CellShape::whole_unless(down > across)
            };
        }
    }
}

/// Each cell's shape, as `flag_set_attachment_shape` and
/// `flag_set_trailing_shape` cut them.
pub fn cell_shapes(
    root: TagStruct<'_>,
    width: usize,
    height: usize,
    attachments: &[(i32, String)],
) -> Vec<CellShape> {
    let mut cells = vec![CellShape::Whole; (width - 1) * (height - 1)];
    let (w, h) = (width as i32, height as i32);
    if AttachedEdge::read(root, "attached edge shape").unwrap_or_default() != AttachedEdge::Flat {
        let mut row = 0;
        for attachment in attachments {
            if row >= h {
                break;
            }
            let span = attachment.0.clamp(0, h - row) & !1;
            let size = span >> 1;
            for x in 0..size {
                for y in row..row + size {
                    if x < w - 1 && y < h - 1 {
                        let down = y - row;
                        cells[x as usize * (height - 1) + y as usize] = if x == down {
                            CellShape::NoBottomLeft
                        } else {
                            CellShape::whole_unless(down > x)
                        };
                    }
                }
            }
            tesselate_region(&mut cells, width, height, 0, size + row, size, CellShape::NoTopLeft);
            row += span;
        }
    }
    let trailing = TrailingEdge::read(root, "trailing edge shape").unwrap_or_default();
    let offset = root.read_int_any("trailing edge shape offset").unwrap_or(0) as i32;
    cut_trailing_edge(&mut cells, width, height, trailing, offset);
    cells
}

/// `flag_set_trailing_shape`: the cells of a `width` by `height` flag cut to
/// its `trailing edge shape`, moved by its `offset`.
pub fn cut_trailing_edge(
    cells: &mut [CellShape],
    width: usize,
    height: usize,
    trailing: TrailingEdge,
    offset: i32,
) {
    use CellShape::{NoBottomRight, NoTopRight};
    let (w, h) = (width as i32, height as i32);
    let size = match trailing {
        TrailingEdge::Flat => return,
        TrailingEdge::TrapezoidShortTop | TrailingEdge::TrapezoidShortBottom => h - 1,
        TrailingEdge::ConcaveTriangular | TrailingEdge::ConvexTriangular => h >> 1,
    };
    let x = (w + offset - size - 1).max(0);
    let mut region = |y: i32, shape: CellShape| tesselate_region(cells, width, height, x, y, size, shape);
    match trailing {
        TrailingEdge::ConcaveTriangular => {
            region(0, NoBottomRight);
            region(size, NoTopRight);
        }
        TrailingEdge::ConvexTriangular => {
            region(0, NoTopRight);
            region(size, NoBottomRight);
        }
        TrailingEdge::TrapezoidShortTop => region(0, NoTopRight),
        TrailingEdge::TrapezoidShortBottom => region(0, NoBottomRight),
        TrailingEdge::Flat => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each trailing edge shape cuts a 3 by 3 flag's four cells (column by
    /// column) as `flag_set_trailing_shape` does: whole, empty, or the
    /// triangle each region keeps.
    #[test]
    fn each_trailing_edge_shape_cuts_its_cells() {
        use CellShape::{Empty as E, NoBottomRight as BR, NoTopRight as TR, Whole as W};
        for (trailing, want) in [
            (TrailingEdge::Flat, [W, W, W, W]),
            (TrailingEdge::ConcaveTriangular, [W, W, BR, TR]),
            (TrailingEdge::ConvexTriangular, [W, W, TR, BR]),
            (TrailingEdge::TrapezoidShortTop, [TR, W, E, TR]),
            (TrailingEdge::TrapezoidShortBottom, [W, BR, BR, E]),
        ] {
            let mut cells = vec![W; 4];
            cut_trailing_edge(&mut cells, 3, 3, trailing, 0);
            assert_eq!(cells, want, "trailing edge shape {trailing:?}");
        }
    }

    /// The game's numbers for the cell shapes, which the test above was
    /// first written in: 0 whole, 1 empty, 2 to 5 one triangle.
    #[test]
    fn cell_shapes_keep_the_games_order() {
        let order = [
            CellShape::Whole,
            CellShape::Empty,
            CellShape::NoBottomRight,
            CellShape::NoTopRight,
            CellShape::NoBottomLeft,
            CellShape::NoTopLeft,
        ];
        for (number, shape) in order.into_iter().enumerate() {
            assert_eq!(shape as usize, number);
        }
        assert_eq!(TrailingEdge::TrapezoidShortBottom.number(), 4);
    }
}
