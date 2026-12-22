//! Our picture of a view beside a capture of Sapien's.
//!
//! A capture is a PNG with a JSON file beside it that says what it shows
//! ([`CaptureSpec`]). [`compare_capture`] draws the same view with
//! [`WorldShot`] and writes both pictures and their difference. It judges
//! nothing: how close is close enough is for the person who looks at them.
//!
//! ```text
//! BLAM_COMPARE_CAPTURE=/captures/holdout.json \
//!     cargo test --release -p blam-render compare_a_stored_capture -- --ignored --nocapture
//! ```

use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::game::game_rules::GameRules;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::tag_files::test_kits::kit;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::color_math::srgb_to_linear;
use image::codecs::png::PngDecoder;
use image::{DynamicImage, ImageDecoder, RgbImage};

use crate::harness::device;
use crate::harness::world_shot::{Picture, WorldShot};
use crate::render::render_layer_filter::LevelLayers;

/// The JSON file beside a stored picture.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureSpec {
    /// [`GameId::from_id`].
    pub game: String,
    /// The scenario's path in the kit, `\`-separated, without extension.
    pub scenario: String,
    /// `None`: what the app shows first.
    pub zone_set: Option<u16>,
    /// PNG in sRGB, relative to the JSON file. A picture with another color
    /// profile is refused.
    pub picture: PathBuf,
    /// Sapien's camera: world units, and the direction it looks in; no roll.
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// Horizontal, degrees. `None`:
    /// [`CameraRules::field_of_view`](blam_sim::camera::camera_rules::CameraRules::field_of_view).
    pub field_of_view: Option<f32>,
    /// Seconds of the level's clock.
    #[serde(default)]
    pub time: f64,
    /// [`Layer::key`](crate::render::render_layer_filter::Layer::key) of what
    /// the capture was made without.
    #[serde(default)]
    pub hide: Vec<String>,
}

/// Where the two pictures and the difference went, and what the two differ by.
#[derive(Debug, Clone)]
pub struct CaptureResult {
    pub ours: PathBuf,
    pub sapien: PathBuf,
    /// The absolute difference times 4.
    pub difference: PathBuf,
    /// Mean absolute difference of red, green and blue, in steps of 1/255.
    pub mean: [f32; 3],
    /// The largest difference of any channel.
    pub largest: u8,
    /// The share of pixels with a channel that differs by more than 8.
    pub over_8: f32,
    /// Difference of the mean brightness as a power of two, ours over Sapien's.
    pub stops: f32,
}

/// Draws the view of `spec` at the picture's size and writes `ours.png`,
/// `sapien.png` and `difference.png` into `out`, nowhere else. `Err`: no kit, no
/// GPU, a bad spec or a picture of another profile, in words.
pub fn compare_capture(spec: &Path, out: &Path) -> Result<CaptureResult, String> {
    let said = |path: &Path, why: &dyn std::fmt::Display| format!("{}: {why}", path.display());
    let text = fs::read_to_string(spec).map_err(|why| said(spec, &why))?;
    let view: CaptureSpec = serde_json::from_str(&text).map_err(|why| said(spec, &why))?;
    let game = GameId::from_id(&view.game).ok_or_else(|| said(spec, &format!("no game {:?}", view.game)))?;
    let camera = camera_of(&view).map_err(|why| said(spec, &why))?;
    let layers = LevelLayers::parse_off(&view.hide.join(",")).map_err(|why| said(spec, &why))?;
    if !(view.time.is_finite() && view.time >= 0.0) {
        return Err(said(spec, &format!("no time: {}", view.time)));
    }
    let picture = spec.parent().unwrap_or(Path::new("")).join(&view.picture);
    let sapien = srgb_picture(&picture)?;

    fs::create_dir_all(out).map_err(|why| said(out, &why))?;
    let [ours_at, sapien_at, difference_at] = ["ours.png", "sapien.png", "difference.png"].map(|name| out.join(name));
    // The capture may lie in `out` under one of these names.
    let stored = fs::canonicalize(&picture).map_err(|why| said(&picture, &why))?;
    if [&ours_at, &sapien_at, &difference_at].iter().any(|at| fs::canonicalize(at).is_ok_and(|at| at == stored)) {
        return Err(said(&picture, &"the comparison would write over the capture: give another folder"));
    }

    // A shot of a scenario that is not there fails the test that asks for it.
    let tags = kit(game).ok_or_else(|| format!("no editing kit of {game}"))?;
    if !tags.tags().exists((b"scnr", view.scenario.as_str())) {
        return Err(said(spec, &format!("the kit has no scenario {}", view.scenario)));
    }
    if device::gpu().is_none() {
        return Err("no GPU to draw with".to_owned());
    }
    let mut shot = WorldShot::level(game, &view.scenario, view.zone_set.map(BspSelection::ZoneSet))
        .ok_or_else(|| format!("{} was not loaded", view.scenario))?;
    let mut input = shot.input(camera.view(GameRules::of(Some(game)).camera, sapien.dimensions().into()));
    input.layers = layers;
    if view.time > 0.0 {
        // What starts and stops by camera then goes by this one from the start.
        shot.frame(&input);
        shot.advance_to(view.time.max(1.0 / 60.0));
    }
    let ours = rows_from_the_top(&shot.draw(&input))?;

    let compared = compare(&ours, &sapien);
    for (picture, at) in [(&ours, &ours_at), (&sapien, &sapien_at), (&compared.picture, &difference_at)] {
        picture.save(at).map_err(|why| said(at, &why))?;
    }
    Ok(CaptureResult {
        ours: ours_at,
        sapien: sapien_at,
        difference: difference_at,
        mean: compared.mean,
        largest: compared.largest,
        over_8: compared.over_8,
        stops: compared.stops,
    })
}

fn camera_of(spec: &CaptureSpec) -> Result<FlyingCamera, String> {
    let [x, y, z] = spec.forward;
    let length = (x * x + y * y + z * z).sqrt();
    if !(length.is_finite() && length > 0.0 && spec.position.iter().all(|value| value.is_finite())) {
        return Err(format!("no camera: position {:?}, forward {:?}", spec.position, spec.forward));
    }
    let position = RealPoint3d { x: spec.position[0], y: spec.position[1], z: spec.position[2] };
    let pitch = (z / length).clamp(-1.0, 1.0).asin();
    Ok(FlyingCamera { position, yaw: y.atan2(x), pitch, field_of_view: spec.field_of_view.unwrap_or(0.0), ..FlyingCamera::default() })
}

fn rows_from_the_top(picture: &Picture) -> Result<RgbImage, String> {
    let [width, height] = picture.size;
    let lowest_first = image::RgbaImage::from_raw(width, height, picture.ldr.clone()).ok_or("the picture read back is not width x height x 4 bytes")?;
    Ok(DynamicImage::ImageRgba8(lowest_first).flipv().into_rgb8())
}

// ------------------------------------------------------------------ the profile

/// A screenshot carries the profile of the display it was taken from, and its
/// numbers mean nothing beside ours until they are converted.
fn srgb_picture(path: &Path) -> Result<RgbImage, String> {
    let said = |why: &dyn std::fmt::Display| format!("{}: {why}", path.display());
    let file = File::open(path).map_err(|why| said(&why))?;
    let mut decoder = PngDecoder::new(BufReader::new(file)).map_err(|why| said(&why))?;
    let profile = decoder.icc_profile().map_err(|why| said(&why))?;
    if profile.is_some_and(|profile| !is_srgb(&profile)) {
        let path = path.display();
        return Err(format!(
            "{path}: it has a color profile other than sRGB; convert it with\n  \
             sips -m '/System/Library/ColorSync/Profiles/sRGB Profile.icc' '{path}' --out '{path}'"
        ));
    }
    Ok(DynamicImage::from_decoder(decoder).map_err(|why| said(&why))?.into_rgb8())
}

/// Whether an ICC profile is sRGB: its primaries, and its curve in the middle.
fn is_srgb(profile: &[u8]) -> bool {
    /// sRGB's red, green and blue in XYZ, adapted to D50 as profiles have them.
    const PRIMARIES: [(&[u8; 4], [f32; 3]); 3] =
        [(b"rXYZ", [0.4361, 0.2225, 0.0139]), (b"gXYZ", [0.3851, 0.7169, 0.0971]), (b"bXYZ", [0.1431, 0.0606, 0.7141])];
    let primaries = PRIMARIES.iter().all(|(name, wanted)| {
        profile_tag(profile, name).is_some_and(|tag| {
            wanted.iter().enumerate().all(|(axis, wanted)| fixed(tag, 8 + axis * 4).is_some_and(|value| (value - wanted).abs() < 0.003))
        })
    });
    let curve = profile_tag(profile, b"rTRC").and_then(curve_in_the_middle);
    primaries && curve.is_some_and(|value| (value - srgb_to_linear(0.5)).abs() < 0.003)
}

/// The bytes of a profile's tag, from its type signature on.
fn profile_tag<'a>(profile: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    const TABLE: usize = 128;
    let entries = profile.get(TABLE + 4..)?.chunks_exact(12).take(word(profile, TABLE)? as usize);
    let entry = entries.into_iter().find(|entry| entry[..4] == *name)?;
    let from = word(entry, 4)? as usize;
    profile.get(from..from.checked_add(word(entry, 8)? as usize)?)
}

/// What a tone curve makes of 0.5: a table, a gamma, or one of the parametric
/// curves, of which the middle lies in the power's part.
fn curve_in_the_middle(tag: &[u8]) -> Option<f32> {
    let half = |at: usize| tag.get(at..at + 2).map(|bytes| f32::from(u16::from_be_bytes([bytes[0], bytes[1]])));
    match tag.get(..4)? {
        b"curv" => match word(tag, 8)? as usize {
            0 => Some(0.5),
            1 => Some(0.5f32.powf(half(12)? / 256.0)),
            count => {
                let (low, high) = ((count - 1) / 2, count / 2);
                Some((half(12 + low * 2)? + half(12 + high * 2)?) / 2.0 / 65535.0)
            }
        },
        b"para" => {
            let kind = half(8)? as u16;
            let value = |index: usize| fixed(tag, 12 + index * 4);
            let (a, b) = if kind == 0 { (1.0, 0.0) } else { (value(1)?, value(2)?) };
            let above = match kind {
                2 => value(3)?,
                4 => value(5)?,
                _ => 0.0,
            };
            Some((a * 0.5 + b).max(0.0).powf(value(0)?) + above)
        }
        _ => None,
    }
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// An `s15Fixed16Number`.
fn fixed(bytes: &[u8], at: usize) -> Option<f32> {
    Some(word(bytes, at)? as i32 as f32 / 65536.0)
}

// --------------------------------------------------------------- the difference

struct Compared {
    /// The absolute difference times 4.
    picture: RgbImage,
    mean: [f32; 3],
    largest: u8,
    over_8: f32,
    stops: f32,
}

/// Two pictures of one size.
fn compare(ours: &RgbImage, sapien: &RgbImage) -> Compared {
    let mut picture = RgbImage::new(ours.width(), ours.height());
    let (mut sums, mut largest, mut over_8) = ([0u64; 3], 0u8, 0u64);
    for (out, (a, b)) in picture.pixels_mut().zip(ours.pixels().zip(sapien.pixels())) {
        let apart: [u8; 3] = std::array::from_fn(|channel| a.0[channel].abs_diff(b.0[channel]));
        out.0 = apart.map(|value| value.saturating_mul(4));
        for (sum, value) in sums.iter_mut().zip(apart) {
            *sum += u64::from(value);
            largest = largest.max(value);
        }
        over_8 += u64::from(apart.iter().any(|value| *value > 8));
    }
    let pixels = ours.pixels().len().max(1) as f64;
    Compared {
        picture,
        mean: sums.map(|sum| (sum as f64 / pixels) as f32),
        largest,
        over_8: (over_8 as f64 / pixels) as f32,
        stops: (brightness(ours) / brightness(sapien)).log2() as f32,
    }
}

/// Mean linear luminance. A black picture has a little, so that two of them
/// are alike.
fn brightness(picture: &RgbImage) -> f64 {
    let linear: [f64; 256] = std::array::from_fn(|value| f64::from(srgb_to_linear(value as f32 / 255.0)));
    let light = |pixel: &image::Rgb<u8>| {
        let [red, green, blue] = pixel.0.map(|value| linear[usize::from(value)]);
        0.2126 * red + 0.7152 * green + 0.0722 * blue
    };
    (picture.pixels().map(light).sum::<f64>() / picture.pixels().len().max(1) as f64).max(1.0e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// For a person who works on a view: prints, and holds nothing to it.
    #[test]
    #[ignore = "compares with a capture on disk: BLAM_COMPARE_CAPTURE"]
    fn compare_a_stored_capture() {
        let Some(spec) = std::env::var_os("BLAM_COMPARE_CAPTURE").map(PathBuf::from) else {
            println!("BLAM_COMPARE_CAPTURE: the JSON file beside a capture of Sapien's, with the fields of CaptureSpec");
            return;
        };
        let name = spec.file_stem().unwrap_or_default();
        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/capture_compare").join(name);
        match compare_capture(&spec, &out) {
            Ok(result) => println!("{result:#?}"),
            Err(why) => println!("{why}"),
        }
    }

    #[test]
    fn the_numbers_say_how_far_apart_two_pictures_are() {
        let flat = |value: u8| RgbImage::from_pixel(2, 2, image::Rgb([value; 3]));
        let mut ours = flat(100);
        ours.put_pixel(1, 0, image::Rgb([100, 180, 92]));
        let compared = compare(&ours, &flat(100));
        assert_eq!((compared.mean, compared.largest, compared.over_8), ([0.0, 20.0, 2.0], 80, 0.25));
        assert_eq!(compared.picture.get_pixel(1, 0).0, [0, 255, 32]);
        assert!(compared.stops > 0.0);
        assert_eq!(compare(&flat(0), &flat(0)).stops, 0.0);
    }

    #[test]
    fn the_camera_looks_where_sapiens_did() {
        let spec = r#"{ "game": "haloreach_mcc", "scenario": "levels\\a\\a", "picture": "a.png", "position": [1, 2, 3], "forward": [0, -3, 4] }"#;
        let spec: CaptureSpec = serde_json::from_str(spec).expect("the rest may be missing");
        let camera = camera_of(&spec).expect("a camera");
        let view = camera.view(GameRules::of(Some(GameId::HaloReach)).camera, [64, 64]);
        assert!(view.forward.iter().zip([0.0, -0.6, 0.8]).all(|(ours, wanted)| (ours - wanted).abs() < 1e-5), "{:?}", view.forward);
        assert!(camera_of(&CaptureSpec { forward: [0.0; 3], ..spec }).is_err());
    }

    /// A profile with these primaries and a curve of one gamma.
    fn profile(primaries: [[f32; 3]; 3], gamma: f32) -> Vec<u8> {
        let mut tags: Vec<([u8; 4], Vec<u8>)> = Vec::new();
        for (name, xyz) in [*b"rXYZ", *b"gXYZ", *b"bXYZ"].into_iter().zip(primaries) {
            let values = xyz.iter().flat_map(|value| ((value * 65536.0) as i32).to_be_bytes());
            tags.push((name, b"XYZ \0\0\0\0".iter().copied().chain(values).collect()));
        }
        let gamma = ((gamma * 256.0) as u16).to_be_bytes();
        tags.push((*b"rTRC", b"curv\0\0\0\0\0\0\0\x01".iter().copied().chain(gamma).collect()));

        let mut profile = vec![0; 128];
        profile.extend((tags.len() as u32).to_be_bytes());
        let mut from = profile.len() + tags.len() * 12;
        for (name, bytes) in &tags {
            profile.extend(name);
            profile.extend((from as u32).to_be_bytes());
            profile.extend((bytes.len() as u32).to_be_bytes());
            from += bytes.len();
        }
        profile.extend(tags.into_iter().flat_map(|(_, bytes)| bytes));
        profile
    }

    #[test]
    fn a_displays_profile_is_not_srgb() {
        let srgb = [[0.4361, 0.2225, 0.0139], [0.3851, 0.7169, 0.0971], [0.1431, 0.0606, 0.7141]];
        let display_p3 = [[0.5151, 0.2412, -0.0011], [0.2920, 0.6922, 0.0419], [0.1571, 0.0666, 0.7841]];
        // The gamma that meets sRGB's curve in the middle.
        assert!(is_srgb(&profile(srgb, 2.225)));
        assert!(!is_srgb(&profile(display_p3, 2.225)));
        assert!(!is_srgb(&profile(srgb, 1.0)));
        assert!(!is_srgb(&[]));
    }
}
