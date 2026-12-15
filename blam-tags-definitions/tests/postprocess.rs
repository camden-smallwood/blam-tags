//! Tool's weapon postprocess (Halo 3 tool `0x140DB9470`) on every kit weapon:
//! loose Halo 3 and ODST tags hold their barrels' runtime rates as 0, and
//! after postprocessing every rate is `1/time` (30 for a time of 0) of its own
//! time; Reach reports its weapon postprocess as not ported.

use std::path::{Path, PathBuf};

use blam_tags_core::TagFile;
use blam_tags_core::game::GameId;
use blam_tags_definitions::items::weapon_definitions::WeaponDefinition;
use blam_tags_definitions::postprocess::PostprocessReport;
use blam_tags_definitions::runtime::{PerSecond, TagStructDecode};

fn walk(root: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let p = entry.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|e| e == "weapon") {
            out.push(p);
        }
    }
}

fn rate(time: f32) -> f32 {
    if time <= 0.0001 { 30.0 } else { 1.0 / time }
}

/// Every barrel runtime rate (per second) with the time it comes from.
fn rates(w: &WeaponDefinition) -> Vec<(&'static str, Option<f32>, f32)> {
    let mut out = Vec::new();
    let r = |v: Option<PerSecond>| v.map(PerSecond::get);
    for b in w.barrels.iter().flatten() {
        if let Some(f) = &b.firing {
            out.push(("rate of fire acceleration", r(b.runtime_rate_of_fire_acceleration_rate), f.rate_of_fire_acceleration_time.get()));
            out.push(("rate of fire deceleration", r(b.runtime_rate_of_fire_deceleration_rate), f.rate_of_fire_deceleration_time.get()));
        }
        if let Some(e) = &b.firing_error {
            out.push(("error acceleration", r(b.runtime_error_acceleration_rate), e.error_acceleration_time.unwrap_or_default().get()));
            out.push(("error deceleration", r(b.runtime_error_deceleration_rate), e.error_deceleration_time.get()));
        }
        if let Some(d) = &b.dual_weapon_error {
            out.push(("dual error acceleration", Some(d.runtime_dual_error_acceleration_rate.get()), d.dual_error_acceleration_time.get()));
            out.push(("dual error deceleration", Some(d.runtime_dual_error_deceleration_rate.get()), d.dual_error_deceleration_time.get()));
        }
        out.push(("angle change acceleration", r(b.runtime_angle_change_acceleration_rate), b.angle_change_acceleration_time.unwrap_or_default().get()));
        out.push(("illumination recovery", r(b.runtime_illumination_recovery_rate), b.illumination_recovery_time.get()));
        out.push(("ejection port recovery", r(b.runtime_ejection_port_recovery_rate), b.ejection_port_recovery_time.get()));
    }
    out
}

#[test]
fn halo1_weapon_postprocess_fills_the_trigger_rates() {
    use blam_tags_core::tag_files::tag_files_dx9::read_classic_tag_file;
    use blam_tags_core::tag_files::tag_group_layout::TagLayout;
    let Some(root) = std::env::var_os("BLAM_TEST_HCEEK").map(PathBuf::from) else {
        eprintln!("skipped: no BLAM_TEST_HCEEK");
        return;
    };
    let layout = TagLayout::from_json(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions/haloce_mcc/weapon.json")).unwrap();
    let per_tick = |t: f32| if t <= 0.0001 { 1.0 } else { (1.0 / 30.0) / t };
    let mut files = Vec::new();
    walk(&root.join("tags"), &mut files);
    let (mut weapons, mut nonzero_on_disk, mut checked, mut failures) = (0, 0, 0, Vec::new());
    for path in &files {
        let Some(tag) = std::fs::read(path).ok().and_then(|b| read_classic_tag_file(&b, layout.clone()).ok()) else { continue };
        let (mut w, _) = WeaponDefinition::decode_root(tag.root(), GameId::HaloCe);
        weapons += 1;
        for t in w.triggers.iter().flatten() {
            nonzero_on_disk += [t.runtime_illumination_recovery_time, t.runtime_ejection_port_recovery_time, t.runtime_rate_of_fire_acceleration_time].iter().filter(|v| v.get() != 0.0).count();
        }
        let mut report = PostprocessReport::default();
        w.postprocess(GameId::HaloCe, &mut report);
        assert_eq!(report.applied, ["weapon: haloce tool sub_4A5930"]);
        for t in w.triggers.iter().flatten() {
            for (name, runtime, time) in [
                ("illumination", t.runtime_illumination_recovery_time, t.illumination_recovery_time),
                ("ejection port", t.runtime_ejection_port_recovery_time, t.ejection_port_recovery_time),
                ("rate of fire acceleration", t.runtime_rate_of_fire_acceleration_time, t.acceleration_time),
                ("rate of fire deceleration", t.runtime_rate_of_fire_deceleration_time, t.deceleration_time),
                ("error acceleration", t.runtime_error_acceleration_time, t.acceleration_time_2),
                ("error deceleration", t.runtime_error_deceleration_time, t.deceleration_time_2),
            ] {
                checked += 1;
                let (runtime, time) = (runtime.get(), time.get());
                if runtime != per_tick(time) {
                    failures.push(format!("{}: {name} {runtime} for time {time}", path.display()));
                }
            }
        }
    }
    eprintln!("BLAM_TEST_HCEEK: {weapons} weapons; {nonzero_on_disk} trigger runtime rates nonzero on disk; {checked} rates checked");
    assert!(weapons > 0 && nonzero_on_disk == 0, "loose CE tags should hold no runtime rates");
    assert!(failures.is_empty(), "{:#?}", &failures[..failures.len().min(10)]);
}

#[test]
fn halo3_weapon_postprocess_fills_the_runtime_rates() {
    let mut failures = Vec::new();
    for (env, game) in [("BLAM_TEST_H3EK", GameId::Halo3), ("BLAM_TEST_ODSTEK", GameId::Halo3Odst), ("BLAM_TEST_HREK", GameId::HaloReach)] {
        let Some(root) = std::env::var_os(env).map(PathBuf::from) else {
            eprintln!("skipped: no {env}");
            continue;
        };
        let mut files = Vec::new();
        walk(&root.join("tags"), &mut files);
        let (mut weapons, mut nonzero_on_disk, mut rates_checked) = (0, 0, 0);
        for path in &files {
            let Ok(tag) = TagFile::read(path) else { continue };
            let (mut w, _) = WeaponDefinition::decode_root(tag.root(), game);
            weapons += 1;
            let mut report = PostprocessReport::default();
            if game == GameId::HaloReach {
                w.postprocess(game, &mut report);
                if report.not_ported.is_empty() {
                    failures.push(format!("{env}: Reach weapon postprocess should report not ported"));
                }
                continue;
            }
            // Loose tags: every runtime rate 0 (what makes the postprocess needed).
            nonzero_on_disk += rates(&w).iter().filter(|(_, r, _)| r.is_some_and(|r| r != 0.0)).count();
            w.postprocess(game, &mut report);
            assert_eq!(report.applied.len(), 1);
            for (name, runtime, time) in rates(&w) {
                rates_checked += 1;
                if runtime != Some(rate(time)) {
                    failures.push(format!("{}: {name} rate {runtime:?} for time {time}", path.display()));
                }
            }
            for m in &w.magazines {
                if m.rounds_inventory_maximum != Some(m.rounds_total_maximum - m.rounds_loaded_maximum) {
                    failures.push(format!("{}: magazine inventory maximum", path.display()));
                }
            }
        }
        eprintln!("{env}: {weapons} weapons; {nonzero_on_disk} runtime rates nonzero on disk; {rates_checked} rates checked after postprocess");
        if game != GameId::HaloReach && nonzero_on_disk > 0 {
            failures.push(format!("{env}: {nonzero_on_disk} runtime rates already set on disk"));
        }
    }
    assert!(failures.is_empty(), "{:#?}", &failures[..failures.len().min(10)]);
}
