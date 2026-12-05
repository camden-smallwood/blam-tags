//! Fit the convex hull's tolerances against the hulls Havok built for the
//! shipped `physics_model` tags, whose `info` streams carry their source JMS.
//! `tests/hull_corpus.rs` holds the gated comparison at the chosen defaults.
//! Run with `cargo run --release --example hull_tolerance_fit` and
//! `BLAM_TEST_H3EK` set.

#[path = "../tests/common/mod.rs"]
mod common;

use blam_tags::TagFile;

/// Fit [`HullOptions`] against Havok, rather than guessing them.
///
/// A calibration sweep, not an assertion: it prints how well each tolerance
/// triple reproduces Havok's own vertex and plane counts across the shipped
/// corpus. Run it when changing the defaults.
fn fit_hull_tolerances_against_havok() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { return };

    // Collect the matched (source shapes, Havok's counts) pairs once.
    let mut cases: Vec<(Vec<blam_tags::jms::JmsConvex>, usize, usize)> = Vec::new();
    for tag_path in common::walk(&kit.tags(), "physics_model").iter().take(200) {
        let Ok(tag) = TagFile::read(tag_path) else { continue };
        let root = tag.root();
        let count = |name: &str| root.field_path(name).and_then(|f| f.as_block()).map(|b| b.len());
        let (Some(polys), Some(vecs), Some(planes)) = (
            count("polyhedra"),
            count("polyhedron four vectors"),
            count("polyhedron plane equations"),
        ) else {
            continue;
        };
        if polys == 0 {
            continue;
        }
        let Some(jms) = common::source_jms(&tag) else { continue };
        let live: Vec<_> = jms
            .convex_shapes
            .iter()
            .filter(|c| !c.name.eq_ignore_ascii_case("null"))
            .cloned()
            .collect();
        if live.len() == polys && !live.is_empty() {
            cases.push((live, vecs, planes));
        }
    }
    eprintln!("fitting against {} matched models\n", cases.len());
    assert!(!cases.is_empty(), "no matched models — cannot fit");

    let mut best = (f64::MAX, blam_tags::hull::HullOptions::default());
    eprintln!(
        "{:>10} {:>10} {:>10}   {:>8} {:>8}   {:>9} {:>9}",
        "pt_eps", "angle", "offset", "vec_hit", "pln_hit", "vec_err", "pln_err"
    );
    for pt in [1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
        for ang in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2] {
            let opts = blam_tags::hull::HullOptions {
                point_epsilon: pt,
                coplanar_angle: ang,
                coplanar_offset: 1e-5,
            };
            let (mut vec_hit, mut pln_hit) = (0usize, 0usize);
            let (mut vec_err, mut pln_err) = (0.0f64, 0.0f64);
            let mut n = 0usize;
            for (shapes, want_vecs, want_planes) in &cases {
                let mut vecs = 0usize;
                let mut planes = 0usize;
                let mut ok = true;
                for c in shapes {
                    match blam_tags::hull::convex_hull_with(&c.vertices, &opts) {
                        Ok(h) => {
                            vecs += h.vertices.len().div_ceil(4);
                            planes += h.planes.len();
                        }
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                n += 1;
                if vecs == *want_vecs {
                    vec_hit += 1;
                }
                if planes == *want_planes {
                    pln_hit += 1;
                }
                vec_err += (vecs as f64 - *want_vecs as f64).abs() / (*want_vecs).max(1) as f64;
                pln_err += (planes as f64 - *want_planes as f64).abs() / (*want_planes).max(1) as f64;
            }
            if n == 0 {
                continue;
            }
            let (ve, pe) = (vec_err / n as f64, pln_err / n as f64);
            eprintln!(
                "{pt:>10.0e} {ang:>10.0e} {:>10.0e}   {vec_hit:>4}/{n:<3} {pln_hit:>4}/{n:<3}   {ve:>9.4} {pe:>9.4}",
                1e-5
            );
            // Rank by mean relative error on both counts; exact hits are
            // a coarser signal because a single shape can dominate.
            let score = ve + pe;
            if score < best.0 {
                best = (score, opts);
            }
        }
    }
    eprintln!("\nbest: {:?}  (score {:.4})", best.1, best.0);
}

fn main() {
    common::run_probes(&[("fit_hull_tolerances_against_havok", fit_hull_tolerances_against_havok)]);
}
