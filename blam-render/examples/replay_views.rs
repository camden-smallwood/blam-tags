//! Replay a local cameras.tsv against the PNGs beside it. The recorded
//! vertical field of view is in radians. Both the archive and WorldShot put
//! the lowest row first. The optional second run with game defaults isolates
//! intentional projection changes from changes to the scene.
//! A `vehicle` row stores the orbit center and radius in the position and
//! vertical FOV columns, respectively.
//!
//! cargo run --release -p blam-render --features test-support --example replay_views \
//!     -- <cameras.tsv> <new-output-directory> [name-filter] [--defaults] [--without=layer]

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use blam_render::harness::world_shot::WorldShot;
use blam_render::render::render_layer_filter::Layer;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::camera::orbiting_camera::OrbitingCamera;
use blam_sim::game::game_rules::GameRules;
use blam_sim::render::render_view::{View, reversed_projection};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealRectangle2d};
use image::RgbImage;

struct Recorded<'a> {
    game: GameId,
    scenario: &'a str,
    selection: Option<BspSelection>,
    name: &'a str,
    size: [u32; 2],
    seconds: f64,
    camera: Camera,
}

enum Camera {
    Level(FlyingCamera, f32),
    Vehicle(OrbitingCamera),
}

fn parse(line: &str) -> Result<Recorded<'_>> {
    let fields: Vec<_> = line.split('\t').collect();
    ensure!(fields.len() >= 10 && matches!(fields[0], "snap" | "vehicle"), "expected a snap or vehicle row");
    let (title, path) = fields[1].split_once(':').context("missing game")?;
    let game = match title {
        "HaloCe" => GameId::HaloCe,
        "Halo2" => GameId::Halo2,
        "Halo3" => GameId::Halo3,
        "Halo3Odst" => GameId::Halo3Odst,
        "HaloReach" => GameId::HaloReach,
        "Halo4" => GameId::Halo4,
        "Halo2Amp" => GameId::Halo2Amp,
        _ => bail!("unknown game {title}"),
    };
    let (scenario, selection) = match path.rsplit_once("@z") {
        Some((name, zone)) => (name, Some(BspSelection::ZoneSet(zone.parse()?))),
        None => (path, None),
    };
    let name = fields[3];
    ensure!(!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b)), "invalid picture name");
    let (width, height) = fields[4].split_once('x').context("missing dimensions")?;
    let size = [width.parse()?, height.parse()?];
    ensure!(size.iter().all(|&n| (1..=16384).contains(&n)), "invalid dimensions");
    let seconds: f64 = fields[5].parse()?;
    ensure!((0.0..=3600.0).contains(&seconds), "invalid time");
    let xyz = fields[6].split(',').map(str::parse::<f32>).collect::<Result<Vec<_>, _>>()?;
    let [x, y, z] = xyz[..] else { bail!("expected three position components") };
    let yaw: f32 = fields[7].parse()?;
    let pitch: f32 = fields[8].parse()?;
    let lens: f32 = fields[9].parse()?;
    ensure!([x, y, z, yaw, pitch].into_iter().all(f32::is_finite), "invalid camera");
    let camera = if fields[0] == "vehicle" {
        ensure!(selection.is_none() && lens > 0.0 && lens.is_finite(), "invalid orbit");
        Camera::Vehicle(OrbitingCamera {
            viewport: RealRectangle2d { x0: 0.0, y0: 0.0, x1: size[0] as f32, y1: size[1] as f32 },
            center: [x, y, z], radius: lens, depth_radius: lens * 1.1, yaw, pitch, scale: 1.0, perspective: true,
        })
    } else {
        ensure!(lens > 0.0 && lens < std::f32::consts::PI, "invalid vertical field of view");
        Camera::Level(FlyingCamera { position: RealPoint3d { x, y, z }, yaw, pitch, ..Default::default() }, lens)
    };
    Ok(Recorded { game, scenario, selection, name, size, seconds, camera })
}

fn replay(row: &Recorded<'_>, old: &Path, out: &Path, defaults: bool, omitted: &[Layer]) -> Result<serde_json::Value> {
    let png = format!("{}.png", row.name);
    let reference = image::open(old.join(&png))?.into_rgb8();
    let [w, h] = row.size;
    ensure!(reference.dimensions() == (w, h), "reference size mismatch");
    let rules = GameRules::of(Some(row.game)).camera;
    let start = Instant::now();
    let (shot, view) = match row.camera {
        Camera::Level(mut camera, vertical) => {
            if !defaults {
                // Invert CameraRules::vertical_fov for the distance tests too.
                let half = vertical * 0.5 / rules.render_factor;
                camera.field_of_view = (2.0 * (half.tan() * rules.aspect).atan()).to_degrees();
            }
            let mut view = camera.view(rules, row.size);
            if !defaults {
                view.projection = reversed_projection(vertical, w as f32 / h as f32, rules.near, rules.far);
            }
            (WorldShot::level(row.game, row.scenario, row.selection), view)
        }
        Camera::Vehicle(camera) => (WorldShot::object(row.game, (b"vehi", row.scenario)), View::of_orbit(&camera.projection(), row.size)),
    };
    let mut shot = shot.context("missing kit or GPU")?;
    let load_ms = start.elapsed().as_millis();
    let mut input = shot.input(view);
    for &layer in omitted {
        input.layers.set(layer, false);
    }
    // The archived vehicle shots used the Default Lights checkbox. Only
    // Halo 2 uses that switch; the other games keep the camera light.
    if row.game == GameId::Halo2 && let Some(studio) = &mut input.studio {
        std::sync::Arc::make_mut(studio).switches.default_lights = true;
    }
    shot.frame(&input);
    shot.advance_to(row.seconds.max(1.0 / 60.0));
    let picture = shot.draw(&input);
    let ready_ms = start.elapsed().as_millis();
    let stats = &picture.stats;
    ensure!(stats.errors.is_empty(), "{:?}", stats.errors);
    ensure!(!stats.picture_held && stats.draws_waiting == 0 && stats.pipelines_pending == 0, "incomplete frame");
    ensure!(stats.pipelines_failed == 0, "{} draws failed", stats.pipelines_failed);
    ensure!(picture.size == row.size && picture.ldr.len() == w as usize * h as usize * 4, "wrong picture size");
    let mut rendered = RgbImage::new(w, h);
    let mut changed = 0u64;
    let mut over_eight = 0u64;
    let mut maximum = 0u8;
    let mut total = 0u64;
    for ((pixel, old), rgba) in rendered.pixels_mut().zip(reference.pixels()).zip(picture.ldr.as_chunks::<4>().0) {
        pixel.0.copy_from_slice(&rgba[..3]);
        let mut delta = 0;
        for (a, b) in pixel.0.into_iter().zip(old.0) {
            let diff = a.abs_diff(b);
            delta = delta.max(diff);
            total += u64::from(diff);
        }
        changed += u64::from(delta != 0);
        over_eight += u64::from(delta > 8);
        maximum = maximum.max(delta);
    }
    rendered.save(out.join(png))?;
    let flat = |image: &RgbImage| image.pixels().all(|p| p == image.get_pixel(0, 0));
    let reference_flat = flat(&reference);
    let output_flat = flat(&rendered);
    ensure!(reference_flat || !output_flat, "nonuniform reference turned into a flat frame");
    let world = &shot.preview.world;
    if std::env::var_os("BLAM_REPLAY_MATERIALS").is_some() {
        use blam_render::render::render_picking::pick_frame;
        use blam_render::render::render_world::WorldRef;
        let scene = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
        let axes = blam_sim::render::render_view::view_frame_of(&view);
        let mut seen = std::collections::HashSet::new();
        for y in 0..9 {
            for x in 0..15 {
                let u = (x as f32 - 7.0) / (7.5 * view.projection[0][0]);
                let v = (4.0 - y as f32) / (4.5 * view.projection[1][1]);
                let length = (1.0 + u * u + v * v).sqrt();
                let ray = std::array::from_fn(|i| (axes.forward[i] + u * axes.right[i] + v * axes.up[i]) / length);
                if let Some(hit) = pick_frame(scene, &picture.frame, view.position, ray)
                    && seen.insert((hit.instance, hit.material.0))
                {
                    let shader = scene.material(hit.material).origin.as_ref().map(|origin| origin.shader.name.as_str());
                    eprintln!("{} {x},{y} {:?} {:?} {shader:?} {:?}", row.name, hit.origin, hit.point, scene.instance(hit.instance).lighting);
                }
            }
        }
    }
    let mut layers = std::collections::BTreeMap::new();
    for layer in Layer::ALL {
        let loaded = world.instances.iter().filter(|(_, instance)| instance.layer == layer).count();
        let visible = picture.frame.visible.set.instances.iter().filter(|(slot, _)| world.instances.get(*slot).layer == layer).count();
        if loaded != 0 || visible != 0 {
            layers.insert(layer.key(), [loaded, visible]);
        }
    }
    let clusters = shot.preview.level.iter().flat_map(|level| &level.bsps).map(|bsp| {
        let clusters = &bsp.structure.clusters;
        let authored = clusters.iter().filter(|c| c.mesh.is_some()).count();
        let packed = clusters.iter().filter(|c| c.mesh.and_then(|id| bsp.geometry.mesh(usize::from(id))).is_some()).count();
        let sky = clusters.iter().filter(|c| c.mesh.is_some() && c.flags.is_the_sky).count();
        serde_json::json!({"total":clusters.len(), "authored":authored, "packed":packed, "sky":sky})
    }).collect::<Vec<_>>();
    Ok(serde_json::json!({
        "name": row.name, "defaults": defaults, "changed_pixels": changed,
        "notes": shot.preview.notes.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        "omitted": omitted.iter().map(|layer| layer.key()).collect::<Vec<_>>(),
        "layer_loaded_visible": layers, "clusters": clusters,
        "pixels_over_8": over_eight, "max_delta": maximum,
        "mean_abs_delta": total as f64 / (3.0 * f64::from(w) * f64::from(h)),
        "reference_flat": reference_flat, "output_flat": output_flat,
        "load_ms": load_ms, "ready_including_readback_ms": ready_ms,
        "draws": stats.draws, "triangles": stats.triangles, "missing_textures": stats.missing_textures,
        "plan_us": stats.plan_us, "prepare_us": stats.prepare_us, "record_us": stats.record_us,
        "targets_bytes": stats.targets_bytes, "bytes_uploaded": stats.bytes_uploaded,
        "passes": stats.passes, "pipeline_switches": stats.pipeline_switches,
        "blocks_written": stats.blocks_written, "blocks_kept": stats.blocks_kept,
        "stages": shot.stage_lines(&picture.frame)
    }))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().context("expected cameras.tsv")?;
    let out = args.next().context("expected a new output directory")?;
    let input = Path::new(&input);
    let out = Path::new(&out);
    let mut defaults = false;
    let mut omitted = Vec::new();
    let mut filter = None;
    for arg in args {
        if arg == "--defaults" {
            defaults = true;
        } else if let Some(name) = arg.to_str().and_then(|arg| arg.strip_prefix("--without=")) {
            omitted.push(Layer::from_key(name).with_context(|| format!("unknown layer: {name}"))?);
        } else {
            ensure!(filter.is_none(), "expected at most one name filter");
            filter = Some(arg.into_string().map_err(|_| anyhow::anyhow!("invalid name filter"))?);
        }
    }
    let text = fs::read_to_string(input)?;
    let mut names = HashSet::new();
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let row = parse(line).with_context(|| format!("row {}", i + 1))?;
        ensure!(names.insert(row.name), "duplicate picture {}", row.name);
        if filter.as_ref().is_none_or(|f| row.name.contains(f)) {
            rows.push(row);
        }
    }
    ensure!(!rows.is_empty(), "no matching views");
    // Require a fresh directory: reference PNGs and past results are immutable.
    fs::create_dir(out)?;
    let mut report = fs::File::create_new(out.join("results.jsonl"))?;
    let mut failed = 0;
    let reference = input.parent().context("missing input directory")?;
    for row in rows {
        // The test harness panics on failed loads and readbacks. Keep the
        // failure against its camera and try the remaining independent worlds.
        let result = std::panic::catch_unwind(|| replay(&row, reference, out, defaults, &omitted))
            .map_err(|panic| anyhow::anyhow!("camera panic: {}", blam_render::main::load_pool::panic_detail(panic.as_ref())))
            .and_then(std::convert::identity)
            .unwrap_or_else(|why| {
                failed += 1;
                serde_json::json!({"name":row.name,"error":format!("{why:#}")})
            });
        writeln!(report, "{result}")?;
        eprintln!("{}: {}", row.name, result.get("error").unwrap_or(&result["changed_pixels"]));
    }
    ensure!(failed == 0, "{failed} views failed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_parses_zone_and_rejects_paths_outside_output() {
        let line = "snap\tHalo4:levels\\test@z10\tstart\tview-01\t1600x1000\t2\t-1,2,3\t0.6\t-0.4\t0.85";
        let row = parse(line).unwrap();
        assert_eq!(row.selection, Some(BspSelection::ZoneSet(10)));
        assert_eq!(row.scenario, "levels\\test");
        assert!(parse(&line.replace("view-01", "../other")).is_err());
        assert!(parse(&line.replace("0.85", "NaN")).is_err());
    }
}
