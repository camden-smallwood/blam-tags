//! Writing a `JmsFile` as JMS text, old (8200) and modern (8205–8213) layouts.

use std::io::Write;

use crate::geometry::write_floats;

use super::{parent_relative_node, JmsError, JmsFile};
use crate::tag_writer::{node_links, RootLinks};

/// A name as the writer puts it on its own line. The reader, like
/// tool's, skips blank lines, so an empty name would drop a token and
/// shift every field after it; it is written as `unnamed` instead.
fn name_token(name: &str) -> &str {
    if name.trim().is_empty() { "unnamed" } else { name }
}

const EMPTY_SECTIONS_TRAILING: &[(&str, &[&str])] = &[
    ("CAR_WHEEL", &["<name>", "<chassis index>", "<wheel index>", "<chassis transform>", "<wheel transform>", "<suspension transform>", "<suspension min limit>", "<suspension max limit>"]),
    ("POINT_TO_POINT", &["<name>", "<body A index>", "<body B index>", "<body A transform>", "<body B transform>", "<constraint type>", "<x min>", "<x max>", "<y min>", "<y max>", "<z min>", "<z max>", "<spring length>"]),
    ("PRISMATIC", &["<name>", "<body A index>", "<body B index>", "<body A transform>", "<body B transform>", "<is limited>", "<friction limit>", "<min limit>", "<max limit>"]),
    ("BOUNDING SPHERE", &["<translation <x,y,z>>", "<radius>"]),
];

/// Which optional parts a modern (8205–8213) JMS carries.
///
/// One table for the writer and [`JmsFile::parse`], so the two cannot
/// disagree about a version. Each gate is the comparison the MCC tools'
/// own JMS reader makes (`intermediate_geometry_jms.cpp`; H3 `tool.exe`
/// `sub_1400E5200` and its section readers, and H2 `halo2_mcc_tool.exe`
/// `sub_46925A`, which accepts 8197–8210 and agrees on every gate it has).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JmsLayout {
    /// A `<vertex color <r,g,b>>` after each vertex's texture
    /// coordinates. Read when the version is above 8210.
    pub vertex_color: bool,
    /// SPHERES, BOXES, CAPSULES, CONVEX SHAPES, RAGDOLLS and HINGES.
    /// Read when the version is above 8205; an 8205 file ends after
    /// TRIANGLES.
    pub physics: bool,
    /// A `<material>` index on each sphere, box, capsule and convex shape,
    /// after `<parent>`. Read when the version is above 8206; below that
    /// Tool sets the material to -1.
    pub shape_material: bool,
    /// The BOUNDING SPHERE section. Read when the version is above 8208.
    pub bounding_sphere: bool,
    /// The CAR WHEEL, POINT TO POINT and PRISMATIC sections, after HINGES.
    /// Read when the version is above 8209.
    pub extra_constraints: bool,
    /// The SKYLIGHT section, last in the file. Read when the version is
    /// above 8211.
    pub skylight: bool,
    /// A `<friction limit>` closing each ragdoll. Read when the version is
    /// above 8212; H2's reader, which tops out at 8210, never reads one.
    pub ragdoll_friction: bool,
}

impl JmsLayout {
    /// The layout of JMS `version`, for 8205 and above.
    pub const fn for_version(version: u16) -> Self {
        Self {
            vertex_color: version > 8210,
            physics: version > 8205,
            shape_material: version > 8206,
            bounding_sphere: version > 8208,
            extra_constraints: version > 8209,
            skylight: version > 8211,
            ragdoll_friction: version > 8212,
        }
    }
}

/// A primitive section's helper comments: name, parent, the material when
/// the version has one, then the section's own fields.
fn shape_headers<'a>(layout: JmsLayout, rest: &[&'a str]) -> Vec<&'a str> {
    let mut out = vec!["<name>", "<parent>"];
    if layout.shape_material {
        out.push("<material>");
    }
    out.extend_from_slice(rest);
    out
}

/// The oldest JMS version [`JmsFile::write`] writes.
const JMS_OLDEST_VERSION: u16 = 8197;

impl JmsFile {
    /// Serialize as JMS text at the given format `version`. Use
    /// [`crate::game::Game::jms_version`] to pick it per engine: 8200
    /// (Halo CE), 8210 (Halo 2), 8213 (Halo 3+). The in-memory section
    /// data is version-neutral; this method emits the version-correct
    /// field layout, with every 8205–8213 difference taken from
    /// [`JmsLayout::for_version`], the same table the parser reads with.
    /// Section ordering and helper comments match the embedded source
    /// files so byte-diffs against artist originals stay focused on the
    /// data. The older 8200 layout (region section, child/sibling nodes,
    /// 2-node vertices) is a separate path added with the Halo CE reader.
    pub fn write<W: Write>(&self, w: &mut W, version: u16) -> Result<(), JmsError> {
        // The old (Halo CE, <= 8200) format is structurally different — a
        // bare numeric layout with child/sibling node links, a separate
        // REGIONS section, two-influence vertices, and per-triangle region
        // indices — so it has its own writer.
        if version <= 8200 {
            return self.write_jms_old(w, version);
        }
        writeln!(w, ";### VERSION ###")?;
        writeln!(w, "{version}")?;
        writeln!(w)?;

        // (modern format continues below)
        self.write_modern_after_version(w, JmsLayout::for_version(version))
    }

    /// Old (Halo CE, 8197 to 8200) bare JMS: no comment scaffolding, child/
    /// sibling node links (8197), name+texture materials (8197), a
    /// dedicated REGIONS section (8197) and two-influence vertices (node0 /
    /// pos / normal / node1 / node1-weight / uv). The versions add to that:
    ///
    /// - 8197 gives each vertex a region, ahead of its node;
    /// - 8198 gives each triangle and marker one instead;
    /// - 8199 ends each vertex in an unused integer;
    /// - 8200 ends each marker in a radius.
    ///
    /// The gates are the ones the 1999 tool (8197, 8198) and MCC's (all four)
    /// read by. An earlier version is refused: nothing here reads one.
    ///
    /// Nodes are held in world space, in the H2/H3 quaternion convention; Halo
    /// CE tool.exe reads them parent-relative and builds each node's matrix
    /// from the *conjugate* of the stored quaternion (`sub_4391E0`,
    /// `sub_4CAB60`), so each is written as `inverse(parent) * node`,
    /// conjugated — the values a gbxmodel's own `nodes` block holds.
    fn write_jms_old<W: Write>(&self, w: &mut W, version: u16) -> Result<(), JmsError> {
        if version < JMS_OLDEST_VERSION {
            return Err(JmsError::Unsupported(format!("JMS {version} is older than {JMS_OLDEST_VERSION}")));
        }
        // 8197 reads a triangle's region as the lowest of its vertices'.
        let mut vertex_regions = vec![0; self.vertices.len()];
        for triangle in &self.triangles {
            for &vertex in &triangle.v {
                if let Some(region) = vertex_regions.get_mut(vertex as usize) {
                    *region = triangle.region;
                }
            }
        }
        writeln!(w, "{version}")?;
        writeln!(w, "0")?; // node list checksum (unused by importers)

        // Roots chained as siblings, as this writer always has; Halo CE's
        // multi-root rule is not settled (see `RootLinks::Chained`).
        let parents: Vec<i16> = self.nodes.iter().map(|n| n.parent).collect();
        let (children, siblings) = node_links(&parents, RootLinks::Chained);
        writeln!(w, "{}", self.nodes.len())?;
        for (i, n) in self.nodes.iter().enumerate() {
            let (rotation, translation) = parent_relative_node(&self.nodes, i);
            writeln!(w, "{}", name_token(&n.name))?;
            writeln!(w, "{}", i32::from(children[i]))?;
            writeln!(w, "{}", i32::from(siblings[i]))?;
            write_floats(w, &rotation.conjugate().to_array())?;
            write_floats(w, &translation.to_array())?;
        }

        writeln!(w, "{}", self.materials.len())?;
        for m in &self.materials {
            writeln!(w, "{}", name_token(&m.name))?;
            writeln!(w, "{}", m.material_name)?; // 8197 "texture path" slot
        }

        writeln!(w, "{}", self.markers.len())?;
        for m in &self.markers {
            writeln!(w, "{}", name_token(&m.name))?;
            // Region -1: Halo CE tool.exe gives the marker the region of the
            // nearest vertex skinned to its node (`sub_42C350`).
            if version >= 8198 {
                writeln!(w, "-1")?;
            }
            writeln!(w, "{}", m.node_index)?;
            // Node-local in every version; only the quaternion convention
            // differs, as for nodes.
            write_floats(w, &m.rotation.conjugate().to_array())?;
            write_floats(w, &m.translation.to_array())?;
            if version >= 8200 {
                write_floats(w, &[m.radius])?;
            }
        }

        writeln!(w, "{}", self.regions.len())?;
        for r in &self.regions {
            writeln!(w, "{r}")?;
        }

        writeln!(w, "{}", self.vertices.len())?;
        for (v, region) in self.vertices.iter().zip(vertex_regions) {
            if version == 8197 {
                writeln!(w, "{region}")?;
            }
            let n0 = v.node_sets.first().copied().unwrap_or((-1, 0.0));
            let n1 = v.node_sets.get(1).copied().unwrap_or((-1, 0.0));
            writeln!(w, "{}", n0.0)?;
            write_floats(w, &v.position.to_array())?;
            write_floats(w, &v.normal.to_array())?;
            writeln!(w, "{}", n1.0)?;
            write_floats(w, &[n1.1])?;
            let uv = v.uvs.first().map(|u| u.to_array()).unwrap_or([0.0, 0.0]);
            write_floats(w, &uv)?;
            if version >= 8199 {
                writeln!(w, "0")?; // unused flag
            }
        }

        writeln!(w, "{}", self.triangles.len())?;
        for t in &self.triangles {
            if version >= 8198 {
                writeln!(w, "{}", t.region)?;
            }
            writeln!(w, "{}", t.material)?;
            writeln!(w, "{}\t{}\t{}", corner(t.v[0]), corner(t.v[1]), corner(t.v[2]))?;
        }
        Ok(())
    }

    fn write_modern_after_version<W: Write>(
        &self, w: &mut W, layout: JmsLayout,
    ) -> Result<(), JmsError> {
        writeln!(w, ";### NODES ###")?;
        writeln!(w, "{}", self.nodes.len())?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<parent node index>")?;
        writeln!(w, ";\t<default rotation <i,j,k,w>>")?;
        writeln!(w, ";\t<default translation <x,y,z>>")?;
        writeln!(w)?;
        for (i, n) in self.nodes.iter().enumerate() {
            writeln!(w, ";NODE {i}")?;
            writeln!(w, "{}", name_token(&n.name))?;
            writeln!(w, "{}", n.parent)?;
            write_floats(w, &n.rotation.to_array())?;
            write_floats(w, &n.translation.to_array())?;
            writeln!(w)?;
        }

        writeln!(w, ";### MATERIALS ###")?;
        writeln!(w, "{}", self.materials.len())?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<material name>")?;
        writeln!(w)?;
        for (i, m) in self.materials.iter().enumerate() {
            writeln!(w, ";MATERIAL {i}")?;
            writeln!(w, "{}", name_token(&m.name))?;
            writeln!(w, "{}", m.material_name)?;
            writeln!(w)?;
        }

        writeln!(w, ";### MARKERS ###")?;
        writeln!(w, "{}", self.markers.len())?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<node index>")?;
        writeln!(w, ";\t<rotation <i,j,k,w>>")?;
        writeln!(w, ";\t<translation <x,y,z>>")?;
        writeln!(w, ";\t<radius>")?;
        writeln!(w)?;
        for (i, m) in self.markers.iter().enumerate() {
            writeln!(w, ";MARKER {i}")?;
            writeln!(w, "{}", name_token(&m.name))?;
            writeln!(w, "{}", m.node_index)?;
            write_floats(w, &m.rotation.to_array())?;
            write_floats(w, &m.translation.to_array())?;
            write_floats(w, &[m.radius])?;
            writeln!(w)?;
        }

        writeln!(w, ";### INSTANCE XREF PATHS ###")?;
        writeln!(w, "0")?;
        writeln!(w, ";\t<path>")?;
        writeln!(w, ";\t<name>")?;
        writeln!(w)?;

        writeln!(w, ";### INSTANCE MARKERS ###")?;
        writeln!(w, "0")?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<unique identifier>")?;
        writeln!(w, ";\t<path index>")?;
        writeln!(w, ";\t<rotation <i,j,k,w>>")?;
        writeln!(w, ";\t<translation <x,y,z>>")?;
        writeln!(w)?;

        writeln!(w, ";### VERTICES ###")?;
        writeln!(w, "{}", self.vertices.len())?;
        writeln!(w, ";\t<position>")?;
        writeln!(w, ";\t<normal>")?;
        writeln!(w, ";\t<node influences count>")?;
        writeln!(w, ";\t\t<node influences <index, weight>>")?;
        writeln!(w, ";\t\t<...>")?;
        writeln!(w, ";\t<texture coordinate count>")?;
        writeln!(w, ";\t\t<texture coordinates <u,v>>")?;
        writeln!(w, ";\t\t<...>")?;
        if layout.vertex_color {
            writeln!(w, ";\t\t<vertex color <r,g,b>>")?;
            writeln!(w, ";\t\t<...>")?;
        }
        writeln!(w)?;
        for (i, v) in self.vertices.iter().enumerate() {
            writeln!(w, ";VERTEX {i}")?;
            write_floats(w, &v.position.to_array())?;
            write_floats(w, &v.normal.to_array())?;
            writeln!(w, "{}", v.node_sets.len())?;
            for (idx, wt) in &v.node_sets {
                writeln!(w, "{}", idx)?;
                write_floats(w, &[*wt])?;
            }
            writeln!(w, "{}", v.uvs.len())?;
            for uv in &v.uvs {
                write_floats(w, &uv.to_array())?;
            }
            if layout.vertex_color {
                let c = v.color.unwrap_or_default();
                write_floats(w, &[c.x, c.y, c.z])?;
            }
            writeln!(w)?;
        }

        writeln!(w, ";### TRIANGLES ###")?;
        writeln!(w, "{}", self.triangles.len())?;
        writeln!(w, ";\t<material index>")?;
        writeln!(w, ";\t<vertex indices <v0,v1,v2>>")?;
        writeln!(w)?;
        for (i, t) in self.triangles.iter().enumerate() {
            writeln!(w, ";TRIANGLE {i}")?;
            writeln!(w, "{}", t.material)?;
            writeln!(w, "{}\t{}\t{}", corner(t.v[0]), corner(t.v[1]), corner(t.v[2]))?;
            writeln!(w)?;
        }

        // Phmo / coll trailing sections. Section headers + helper
        // comment lines mirror the embedded source JMS layout
        // exactly so byte diffs stay focused on data. Sections that
        // we don't currently populate (CAR_WHEEL, POINT_TO_POINT,
        // PRISMATIC, BOUNDING SPHERE) emit empty, and only in the versions
        // whose reader expects them; SKYLIGHT follows, likewise only where
        // the version has it.
        if layout.physics {
            self.write_physics_sections(w, layout)?;
        }

        for (name, helps) in EMPTY_SECTIONS_TRAILING {
            let present = match *name {
                "CAR_WHEEL" | "POINT_TO_POINT" | "PRISMATIC" => layout.extra_constraints,
                "BOUNDING SPHERE" => layout.bounding_sphere,
                _ => true,
            };
            if !present {
                continue;
            }
            writeln!(w, ";### {name} ###")?;
            writeln!(w, "0")?;
            for h in *helps { writeln!(w, ";\t{h}")?; }
            writeln!(w)?;
        }
        if layout.skylight {
            self.write_skylights(w)?;
        }
        writeln!(w)?;
        Ok(())
    }

    /// The SKYLIGHT section, as H3 MCC tool.exe writes it (`sub_1400E8910`):
    /// a direction, a radiant intensity and a solid angle per light.
    fn write_skylights<W: Write>(&self, w: &mut W) -> Result<(), JmsError> {
        writeln!(w, ";### SKYLIGHT ###")?;
        writeln!(w, "{}", self.skylights.len())?;
        for h in ["<direction <x,y,z>>", "<radiant intensity <x,y,z>>", "<solid angle>"] {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, light) in self.skylights.iter().enumerate() {
            writeln!(w, ";SKYLIGHT {i}")?;
            write_floats(w, &[light.direction.i, light.direction.j, light.direction.k])?;
            write_floats(w, &[light.intensity.i, light.intensity.j, light.intensity.k])?;
            write_floats(w, &[light.solid_angle])?;
            writeln!(w)?;
        }
        Ok(())
    }

    /// SPHERES through HINGES, the sections a JMS carries from 8206 on.
    fn write_physics_sections<W: Write>(&self, w: &mut W, layout: JmsLayout) -> Result<(), JmsError> {
        writeln!(w, ";### SPHERES ###")?;
        writeln!(w, "{}", self.spheres.len())?;
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<radius>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, s) in self.spheres.iter().enumerate() {
            writeln!(w, ";SPHERE {i}")?;
            writeln!(w, "{}", s.name)?;
            writeln!(w, "{}", s.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", s.material)?;
            }
            write_floats(w, &s.rotation.to_array())?;
            write_floats(w, &s.translation.to_array())?;
            write_floats(w, &[s.radius])?;
            writeln!(w)?;
        }

        writeln!(w, ";### BOXES ###")?;
        writeln!(w, "{}", self.boxes.len())?;
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<width (x)>", "<length (y)>", "<height (z)>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, b) in self.boxes.iter().enumerate() {
            writeln!(w, ";BOX {i}")?;
            writeln!(w, "{}", b.name)?;
            writeln!(w, "{}", b.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", b.material)?;
            }
            write_floats(w, &b.rotation.to_array())?;
            write_floats(w, &b.translation.to_array())?;
            write_floats(w, &[b.width])?;
            write_floats(w, &[b.length])?;
            write_floats(w, &[b.height])?;
            writeln!(w)?;
        }

        writeln!(w, ";### CAPSULES ###")?;
        writeln!(w, "{}", self.capsules.len())?;
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<height>", "<radius>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, c) in self.capsules.iter().enumerate() {
            writeln!(w, ";CAPSULE {i}")?;
            writeln!(w, "{}", c.name)?;
            writeln!(w, "{}", c.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", c.material)?;
            }
            write_floats(w, &c.rotation.to_array())?;
            write_floats(w, &c.translation.to_array())?;
            write_floats(w, &[c.height])?;
            write_floats(w, &[c.radius])?;
            writeln!(w)?;
        }

        writeln!(w, ";### CONVEX SHAPES ###")?;
        writeln!(w, "{}", self.convex_shapes.len())?;
        // The 8213 source variant we observed (masterchief_ragdoll.jms)
        // omits the "height" field that 8207 carried — emit
        // name/parent/material/rotation/translation/vertex_count then
        // the vertex list directly.
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<vertex count>", "<...vertices>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, c) in self.convex_shapes.iter().enumerate() {
            writeln!(w, ";CONVEX SHAPE {i}")?;
            writeln!(w, "{}", c.name)?;
            writeln!(w, "{}", c.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", c.material)?;
            }
            write_floats(w, &c.rotation.to_array())?;
            write_floats(w, &c.translation.to_array())?;
            writeln!(w, "{}", c.vertices.len())?;
            for v in &c.vertices {
                write_floats(w, &v.to_array())?;
            }
            writeln!(w)?;
        }

        writeln!(w, ";### RAGDOLLS ###")?;
        writeln!(w, "{}", self.ragdolls.len())?;
        {
            let mut headers: Vec<&str> = vec!["<name>", "<attached index>", "<referenced index>", "<attached transform>", "<reference transform>", "<min twist>", "<max twist>", "<min cone>", "<max cone>", "<min plane>", "<max plane>"];
            if layout.ragdoll_friction { headers.push("<friction limit>"); }
            for h in headers { writeln!(w, ";\t{h}")?; }
        }
        writeln!(w)?;
        for (i, r) in self.ragdolls.iter().enumerate() {
            writeln!(w, ";RAGDOLL {i}")?;
            writeln!(w, "{}", r.name)?;
            writeln!(w, "{}", r.attached)?;
            writeln!(w, "{}", r.referenced)?;
            write_floats(w, &r.attached_rotation.to_array())?;
            write_floats(w, &r.attached_translation.to_array())?;
            write_floats(w, &r.referenced_rotation.to_array())?;
            write_floats(w, &r.referenced_translation.to_array())?;
            write_floats(w, &[r.min_twist])?;
            write_floats(w, &[r.max_twist])?;
            write_floats(w, &[r.min_cone])?;
            write_floats(w, &[r.max_cone])?;
            write_floats(w, &[r.min_plane])?;
            write_floats(w, &[r.max_plane])?;
            if layout.ragdoll_friction {
                write_floats(w, &[r.friction_limit])?;
            }
            writeln!(w)?;
        }

        writeln!(w, ";### HINGES ###")?;
        writeln!(w, "{}", self.hinges.len())?;
        for h in ["<name>", "<body A index>", "<body B index>", "<body A transform>", "<body B transform>", "<is limited>", "<friction limit>", "<min angle>", "<max angle>"] {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, h) in self.hinges.iter().enumerate() {
            writeln!(w, ";HINGE {i}")?;
            writeln!(w, "{}", h.name)?;
            writeln!(w, "{}", h.body_a)?;
            writeln!(w, "{}", h.body_b)?;
            write_floats(w, &h.a_rotation.to_array())?;
            write_floats(w, &h.a_translation.to_array())?;
            write_floats(w, &h.b_rotation.to_array())?;
            write_floats(w, &h.b_translation.to_array())?;
            writeln!(w, "{}", h.is_limited)?;
            write_floats(w, &[h.friction_limit])?;
            write_floats(w, &[h.min_angle])?;
            write_floats(w, &[h.max_angle])?;
            writeln!(w)?;
        }

        Ok(())
    }
}

/// A triangle corner as the file spells it: the signed index the parser read,
/// so a negative corner it kept as its bit pattern (past any vertex list)
/// is written back as the same negative number, and a re-read gives the
/// same triangle for the loader to discard ([`JmsFile::as_loaded`]).
fn corner(v: u32) -> i32 {
    v as i32
}
