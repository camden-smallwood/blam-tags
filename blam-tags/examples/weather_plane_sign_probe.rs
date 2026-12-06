//! Which way round a structure BSP's weather polyhedron planes are stored
//! (E04-a-S4-03).
//!
//!   cargo run --release -p blam-tags --example weather_plane_sign_probe
//!
//! The ASS exporter rebuilds each weather polyhedron from its planes reading a
//! `real_plane_3d` as `n·p + d = 0`, inside at `n·p + d <= 0`; the engine's
//! plane distance is `n·p − d`. Each polyhedron's bounding sphere centre lies
//! inside it, so it settles the sign: under the engine's convention every
//! plane gives `n·c − d < 0`, under the exporter's every plane gives
//! `n·c + d < 0`. For every Halo 3 `scenario_structure_bsp` in the kit named
//! by `BLAM_TEST_H3EK` (the kit root) with weather polyhedra, this counts the
//! planes and polyhedra each convention puts the centre inside, and prints
//! `s3d_lockout`'s planes in full. A probe: nothing is asserted. Prints
//! `skipped:` and exits nonzero when the kit is unset or holds no polyhedra.

#[path = "../tests/common/mod.rs"]
mod common;

use blam_tags::TagFile;

fn main() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { std::process::exit(1) };
    let tags = kit.tags();
    let (mut bsps, mut polyhedra, mut planes) = (0usize, 0usize, 0usize);
    let (mut minus_inside, mut plus_inside) = (0usize, 0usize);
    let (mut poly_minus_all, mut poly_plus_all) = (0usize, 0usize);
    // The centre on the plane (within 1e-4) under each reading.
    let (mut minus_on, mut plus_on) = (0usize, 0usize);
    for path in common::walk(&tags, "scenario_structure_bsp") {
        let Ok(tag) = TagFile::read(&path) else { continue };
        let root = tag.root();
        let Some(block) = root.field_path("weather polyhedra").and_then(|f| f.as_block()) else { continue };
        if block.is_empty() {
            continue;
        }
        bsps += 1;
        let name = path.strip_prefix(&tags).unwrap_or(&path).display().to_string();
        let lockout = name.contains("s3d_lockout");
        for wi in 0..block.len() {
            let polyhedron = block.element(wi).expect("in range");
            let c = polyhedron.read_point3d("bounding sphere center");
            let radius = polyhedron.read_real("bounding sphere radius").unwrap_or(f32::NAN);
            let Some(plane_block) = polyhedron.field("planes").and_then(|f| f.as_block()) else { continue };
            polyhedra += 1;
            let (mut all_minus, mut all_plus) = (true, true);
            if lockout {
                println!("{name} polyhedron {wi}: centre ({}, {}, {}) radius {radius}", c.x, c.y, c.z);
            }
            for pi in 0..plane_block.len() {
                let p = plane_block.element(pi).expect("in range").read_plane3d("plane");
                let dot = p.i * c.x + p.j * c.y + p.k * c.z;
                let (minus, plus) = (dot - p.d, dot + p.d);
                planes += 1;
                minus_inside += usize::from(minus < 0.0);
                plus_inside += usize::from(plus < 0.0);
                minus_on += usize::from(minus.abs() < 1e-4);
                plus_on += usize::from(plus.abs() < 1e-4);
                all_minus &= minus < 0.0;
                all_plus &= plus < 0.0;
                if lockout {
                    println!(
                        "  plane {pi}: n=({:.5}, {:.5}, {:.5}) d={:.5}  n·c−d={minus:+.5}  n·c+d={plus:+.5}",
                        p.i, p.j, p.k, p.d
                    );
                }
            }
            poly_minus_all += usize::from(all_minus);
            poly_plus_all += usize::from(all_plus);
        }
    }
    println!("{bsps} structure BSPs with weather polyhedra, {polyhedra} polyhedra, {planes} planes");
    println!(
        "centre inside, engine reading n·c−d<0: {minus_inside} of {planes} planes, {poly_minus_all} of {polyhedra} polyhedra wholly ({minus_on} planes through the centre)"
    );
    println!(
        "centre inside, exporter reading n·c+d<0: {plus_inside} of {planes} planes, {poly_plus_all} of {polyhedra} polyhedra wholly ({plus_on} planes through the centre)"
    );
    if polyhedra == 0 {
        eprintln!("skipped: no weather polyhedra under {}", tags.display());
        std::process::exit(1);
    }
}
