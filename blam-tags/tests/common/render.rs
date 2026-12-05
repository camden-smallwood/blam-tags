//! Reading a `render_model` the way the render-import corpus test and its
//! probes compare one with another.

use std::path::PathBuf;

use blam_tags::TagFile;

/// The Halo 3 `render_model` schema the importer builds against.
pub fn schema() -> PathBuf {
    super::definitions("halo3_mcc").join("render_model.json")
}

/// Total `raw vertices` across a tag's meshes — the number our welder
/// has to reproduce, because it is what the vertex limit counts.
pub fn tag_vertex_count(tag: &TagFile) -> usize {
    let Some(b) = tag
        .root()
        .field_path("render geometry/per mesh temporary")
        .and_then(|f| f.as_block())
    else {
        return 0;
    };
    b.iter()
        .filter_map(|el| el.field("raw vertices").and_then(|f| f.as_block()).map(|v| v.len()))
        .sum()
}

/// How many elements the block at `name` holds; 0 when there is none.
pub fn block_len(tag: &TagFile, name: &str) -> usize {
    tag.root().field_path(name).and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0)
}

/// The four texcoord-bound floats: `(u min, u max)` then `(v min, v max)`.
pub fn texcoord_bounds(tag: &TagFile) -> Option<[f32; 4]> {
    let ci = tag.root().field_path("render geometry/compression info").and_then(|f| f.as_block())?;
    let el = ci.element(0)?;
    let u = el.read_point2d("texcoord bounds 0");
    let v = el.read_point2d("texcoord bounds 1");
    Some([u.x, u.y, v.x, v.y])
}

/// The six position-bound floats, read as the three `(min,max)` pairs
/// they actually are.
pub fn position_bounds(tag: &TagFile) -> Option<[f32; 6]> {
    let ci = tag.root().field_path("render geometry/compression info").and_then(|f| f.as_block())?;
    let el = ci.element(0)?;
    let a = el.read_point3d("position bounds 0");
    let b = el.read_point3d("position bounds 1");
    Some([a.x, a.y, a.z, b.x, b.y, b.z])
}
