use super::*;
use super::bounds::{HologramCamera, hologram_screen, scaled_sphere};
use blam_tags::math::matrix_math::{frame, scale_translation};

/// Targets hold the picture's bottom row first, so the scissor keeps the
/// crop's GL rows. A sphere above the middle of the picture is scissored in
/// the upper rows, round the rows it lands on. The control: the scissor
/// counted from the top (the crop turned by the height) lies in the lower
/// half, over the mirror image. Only the combine's rows are turned
/// (`the_combine_scissors_the_rows_that_read_the_crop`).
#[test]
fn the_scissor_keeps_the_crops_rows() {
    use blam_sim::render::render_view::{View, look_along, reversed_projection};
    assert_eq!(scissor_of([10, 20, 110, 70]), [10, 20, 100, 50]);
    let position = [0.0, 0.0, 0.0];
    let forward = [1.0, 0.0, 0.0];
    let view = View {
        position,
        view: look_along(position, forward, [0.0, 0.0, 1.0]),
        projection: reversed_projection(1.0, 1.0, 0.05, None),
        size: [100, 100],
        forward,
        ..View::default()
    };
    let center = [10.0, 0.0, 2.0];
    let screen = screen_of(&view, HologramBounds::of([BoundingSphere { center, radius: 0.5 }]).expect("a sphere")).expect("on the picture");
    let [x, y, w, h] = scissor_of(screen.crop);
    let [cx, cy, _, cw] = view.clip(center);
    let row = (cy / cw * 0.5 + 0.5) * 100.0;
    let column = (cx / cw * 0.5 + 0.5) * 100.0;
    assert!(row > 50.0, "the centre is above the middle: {row}");
    assert!((y as f32) < row && row < (y + h) as f32 && (x as f32) < column && column < (x + w) as f32, "{:?} round ({column}, {row})", [x, y, w, h]);
    let turned = 100 - (y + h);
    assert!(((turned + h) as f32) < row, "control: the turned scissor misses the centre row {row}: {turned}..{}", turned + h);
}

/// Sapien's holograms share the running mean of their objects' spheres,
/// centres and radii alike (0x140C888B4 to 0x140C88956), and a box round
/// every sphere and the mean (0x140C888AF). The control: the sphere that
/// encloses both is not their mean.
#[test]
fn the_holograms_share_their_spheres_mean_and_box() {
    let a = BoundingSphere { center: [0.0, 0.0, 0.0], radius: 2.0 };
    let b = BoundingSphere { center: [8.0, 0.0, 0.0], radius: 4.0 };
    let c = BoundingSphere { center: [0.0, 6.0, 3.0], radius: 3.0 };
    let both = HologramBounds::of([a, b, c]).expect("three spheres");
    let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
    let [x, y, z] = both.sphere.center;
    assert!(near(x, 8.0 / 3.0) && near(y, 2.0) && near(z, 1.0) && near(both.sphere.radius, 3.0), "{:?}", both.sphere);
    assert_eq!(both.bounds, [[-3.0, -4.0, -4.0], [12.0, 9.0, 6.0]]);
    assert_ne!(both.sphere.radius, 7.0, "control: not the enclosing sphere");
    assert_eq!(HologramBounds::of([a]), Some(HologramBounds { sphere: a, bounds: [[-2.0; 3], [2.0; 3]] }));
    assert_eq!(HologramBounds::of(std::iter::empty()), None);
}

/// The box of one sphere.
fn cube(center: [f32; 3], radius: f32) -> [[f32; 3]; 2] {
    [center.map(|side| side - radius), center.map(|side| side + radius)]
}

/// The sphere rides node 0 and shrinks with node 1's scale: at rest it is
/// the offset from node 0's bind place; posed half size and moved up, the
/// radius halves and the centre follows.
#[test]
fn the_sphere_follows_the_root_and_the_animations_scale() {
    let root = scale_translation(1.0, [0.0, 0.0, 1.0]);
    let BoundingSphere { center, radius } = scaled_sphere([0.0, 0.0, 0.3], 0.35, &root, &root);
    assert!((center[2] - 1.3).abs() < 1e-6 && radius == 0.35);
    let moved = scale_translation(0.75, [0.0, 0.0, 2.5]);
    let half = frame(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        [0.0; 3],
        0.5,
    );
    let BoundingSphere { center, radius } = scaled_sphere([0.0, 0.0, 0.3], 0.35, &moved, &half);
    assert!((radius - 0.175).abs() < 1e-6, "{radius}");
    assert!((center[2] - (2.5 + 0.75 * 0.3)).abs() < 1e-5, "{center:?}");
}

/// A sphere straight ahead, 10 away, 1 across, through a 90° lens on a
/// 200 × 100 picture whose pixels are square at that depth.
fn ahead(point: [f32; 3]) -> Option<([f32; 2], f32)> {
    let depth = point[1];
    (depth > 0.0).then(|| {
        (
            [
                100.0 + point[0] / depth * 100.0,
                50.0 + point[2] / depth * 50.0,
            ],
            depth,
        )
    })
}

/// A camera looking along y with z up, through a 1 radian lens.
fn camera(inside: bool, size: [i32; 2]) -> HologramCamera {
    HologramCamera {
        right: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        inside,
        vertical_fov: 1.0,
        size,
    }
}

#[test]
fn coverage_is_the_spheres_box_with_the_games_top_as_gl_y() {
    let screen = hologram_screen(
        [0.0, 10.0, 0.0],
        1.0,
        cube([0.0, 10.0, 0.0], 1.0),
        ahead,
        camera(false, [200, 100]),
    )
    .unwrap();
    assert_eq!(
        screen.coverage,
        [90.0, 55.0, 20.0, -10.0],
        "x, the top in GL's y, width, and height running down"
    );
    // The box's near corners reach further out than the sphere's points.
    let [x0, y0, x1, y1] = screen.crop;
    assert!(
        x0 < 90 && x1 > 110 && y0 < 45 && y1 > 55,
        "{:?}",
        screen.crop
    );
    assert_eq!(screen.texcoords[0], x0 as f32 / 200.0);
    assert_eq!(screen.texcoords[3], y1 as f32 / 100.0);
}

/// Inside its box the whole picture serves; off the picture, nothing.
#[test]
fn the_camera_inside_takes_the_whole_picture_and_off_screen_takes_none() {
    let inside = hologram_screen(
        [0.0, 10.0, 0.0],
        1.0,
        cube([0.0, 10.0, 0.0], 1.0),
        ahead,
        camera(true, [200, 100]),
    )
    .unwrap();
    assert_eq!(
        (inside.crop, inside.texcoords),
        ([0, 0, 200, 100], [0.0, 1.0, 0.0, 1.0])
    );
    let aside = |point: [f32; 3]| ahead(point).map(|([x, y], depth)| ([x + 1000.0, y], depth));
    assert!(
        hologram_screen(
            [0.0, 10.0, 0.0],
            1.0,
            cube([0.0, 10.0, 0.0], 1.0),
            aside,
            camera(false, [200, 100])
        )
        .is_none()
    );
}

/// `max(1, d · vfov / 0.86 · 720 / H)`: near, the bloom keeps its own
/// strength; far, it grows with the distance.
#[test]
fn the_bloom_grows_with_distance_past_where_it_starts() {
    let at = |depth: f32| {
        let point = |p: [f32; 3]| ahead([p[0], p[1] - 10.0 + depth, p[2]]);
        hologram_screen(
            [0.0, 10.0, 0.0],
            1.0,
            cube([0.0, 10.0, 0.0], 1.0),
            point,
            camera(false, [200, 720]),
        )
        .map(|screen| screen.bloom_scale)
    };
    assert_eq!(at(0.5), Some(1.0));
    let far = at(8.6).unwrap();
    assert!((far - 10.0).abs() < 1e-3, "{far}");
}

/// Sapien 0x140C89973 and 0x140C8997F multiply the hologram bloom's highlight
/// and inherent bloom by the distance scale before its curve; every other
/// stage of the chain keeps its numbers.
#[test]
fn a_hologram_scales_highlight_and_inherent_bloom_by_distance() {
    let rules = BloomRules::of(blam_tags::game::GameId::Halo4).expect("Halo 4 has a bloom chain");
    let holograms = H4Holograms {
        bloom: Some(BloomChain::placed(rules, BloomSource::Holograms(SURFACE))),
        combine: ScreenQuad::placed(0, COMBINE),
        composite: ScreenQuad::placed(1, APPLY),
        meshes: Vec::new(),
    };
    let stages = |scale: f32| {
        let mut out = StageList::<Halo4Game>::new();
        holograms.bloom_stages(&View::default(), [1280, 720], scale, &mut out);
        out.finish().into_iter().map(|stage| {
            let StageKind::Draw(draw) = &stage.kind else { panic!("{:?}: a shader of the kit", stage.id) };
            let values = &draw.overrides.as_ref().expect("its constants").values;
            let scale = values.iter().find_map(|(_, name, value)| match value {
                OverrideValue::Vec4(row) if *name == "ps_scale" => Some(*row),
                _ => None,
            });
            (stage.id, scale.expect("the scale of the pass"))
        }).collect::<Vec<_>>()
    };
    let (near, far) = (stages(1.0), stages(3.0));
    assert_eq!(near.len(), far.len());
    let mut thresholds = 0;
    for ((id, near), (other, far)) in near.iter().zip(&far) {
        assert_eq!(id, other);
        if *id == StageId::BloomThreshold {
            thresholds += 1;
            assert_eq!(near[..2], [HOLOGRAM_BLOOM.point, HOLOGRAM_BLOOM.inherent]);
            assert_eq!(far[..2], [HOLOGRAM_BLOOM.point * 3.0, HOLOGRAM_BLOOM.inherent * 3.0]);
            assert_eq!(far[2..], near[2..], "the rest does not scale");
        } else {
            assert_eq!(near, far, "{id:?} does not scale");
        }
    }
    assert_eq!(thresholds, 1);
}

/// With `BLAM_TEST_H4EK` and `BLAM_TEST_H2AEK`: the hologram bloom is the
/// hologram camera fx's values as stored, `use default` or not (Halo 4 Sapien
/// 0x140C8982C, Halo 2 Anniversary Sapien 0x140C88127 read them without
/// looking at a flag).
#[test]
fn the_hologram_bloom_is_its_camera_fx_as_stored() {
    use blam_tags::game::GameId;
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let Some(kit) = blam_sim::tag_files::test_kits::kit(game) else { continue };
        let Ok(tag) = kit.tags().raw((b"cfxs", r"globals\defaults\hologram")) else {
            eprintln!("skipping {game:?}: no globals\\defaults\\hologram.camera_fx_settings");
            continue;
        };
        let root = tag.root();
        let real = |holder: &str, field: &str| {
            root.descend(holder).and_then(|holder| holder.read_real(field)).unwrap_or_else(|| panic!("{game:?} {holder}: {field}"))
        };
        let color = |holder: &str, field: &str| match root.descend(holder).and_then(|holder| holder.field(field)).and_then(|field| field.value()) {
            Some(blam_tags::TagFieldData::RealRgbColor(color)) => [color.red, color.green, color.blue],
            _ => panic!("{game:?} {holder}: {field} is no color"),
        };
        let stored = BloomSettings {
            point: real("bloom_highlight", "highlight bloom"),
            inherent: real("bloom_inherent", "inherent bloom"),
            intensity: real("bloom_intensity", "bloom intensity"),
            self_illum: real("bloom_self_illum", "self-illum bloom bloom"),
            colors: [
                color("bloom_large_color", "large color"),
                color("bloom_medium_color", "medium color"),
                color("bloom_small_color", "small color"),
            ],
        };
        assert_eq!(stored, HOLOGRAM_BLOOM, "{game:?}");
    }
}

/// A still's tile draws the holograms as its own camera sees them. A still's
/// recipe works the stages out on the whole picture's camera at the tile's
/// pixel size (`recipes` in `main::screenshot`); scaled to the whole
/// picture and shifted into the right half, the scissor, coverage, texture
/// bounds and window are what the right half's camera gives (`screen_of` on
/// it): the coverage and window exactly, the scissor holding the tile's own
/// and wider by no more than a pixel of the recipe (2 of the whole picture's
/// here) on a side, which the texture bounds follow. The control: left as
/// they were, they are not.
#[test]
fn a_tile_places_the_holograms_by_its_own_camera() {
    use blam_sim::render::render_view::{View, look_along, reversed_projection};
    let position = [0.0, 0.0, 0.0];
    let forward = [1.0, 0.0, 0.0];
    let whole = View {
        position,
        view: look_along(position, forward, [0.0, 0.0, 1.0]),
        projection: reversed_projection(1.0, 2.0, 0.05, None),
        size: [200, 100],
        forward,
        ..View::default()
    };
    // The right half, as a still draws it (`scale_projection` by 2, offset by -1).
    let mut right = View { size: [100, 100], ..whole };
    for column in &mut right.projection {
        column[0] = 2.0 * column[0] - column[3];
    }
    let sphere = HologramBounds::of([BoundingSphere { center: [10.0, -0.5, 0.5], radius: 1.0 }]).expect("a sphere");
    let in_whole = screen_of(&whole, sphere).expect("on the picture");
    let in_tile = screen_of(&right, sphere).expect("on the tile");
    assert!(in_whole.crop[0] < 100 && in_whole.crop[2] > 100, "the sphere straddles the tiles: {:?}", in_whole.crop);
    // The recipe: the whole camera at the tile's pixel size.
    let recipe = View { size: right.size, ..whole };
    let in_recipe = screen_of(&recipe, sphere).expect("on the recipe's picture");

    // The combine, which writes its rows turned over (`turned_scissor_of`).
    let stage = |screen: HologramScreen, size: [u32; 2]| StageDesc {
        scissor: Some(turned_scissor_of(screen.crop, size[1] as i32)),
        targets: TargetSet { color: vec![COMBINED], ..TargetSet::default() },
        ..StageDesc::draw(StageId::Hologram, DrawStage { overrides: Some(Arc::new(combine_values(screen, size, true, None))), ..DrawStage::default() })
    };
    let numbers = |stage: &StageDesc| {
        let StageKind::Draw(draw) = &stage.kind else { panic!("a draw") };
        let values = &draw.overrides.as_deref().expect("its values").values;
        let find = |wanted: &str| values.iter().find(|(_, name, _)| *name == wanted).map(|(_, _, value)| value.clone());
        let Some(OverrideValue::Vec4(window)) = find(WINDOW_CONSTANTS) else { panic!("its window") };
        let Some(OverrideValue::Rows(rows)) = find(SCREEN_PARAMETERS) else { panic!("its coverage") };
        (stage.scissor, window, rows[0], rows[1])
    };
    let mut placed = [stage(in_recipe, recipe.size)];
    let expected = numbers(&stage(in_tile, right.size));
    let control = numbers(&placed[0]);
    place_in_tile(&mut placed, whole.size, [100, 0, 100, 100]);
    let (scissor, window, coverage, texcoords) = numbers(&placed[0]);
    let ([x, y, w, h], [ex, ey, ew, eh]) = (scissor.expect("a scissor"), expected.0.expect("a scissor"));
    let (sides, wanted) = ([x, y, x + w, y + h].map(|side| side as i32), [ex, ey, ex + ew, ey + eh].map(|side| side as i32));
    assert!(sides[0] <= wanted[0] && sides[1] <= wanted[1] && sides[2] >= wanted[2] && sides[3] >= wanted[3], "the scissor holds the tile's own: {sides:?} {wanted:?}");
    assert!(sides.iter().zip(wanted).all(|(a, b)| (a - b).abs() <= 2), "by a pixel of the recipe at most: {sides:?} {wanted:?}");
    assert_eq!(window, expected.1);
    assert!(coverage.iter().zip(expected.2).all(|(a, b)| (a - b).abs() < 1e-2), "{coverage:?} {:?}", expected.2);
    assert!(texcoords.iter().zip(expected.3).all(|(a, b)| (a - b).abs() <= 2.0 / 100.0 + 1e-4), "{texcoords:?} {:?}", expected.3);
    assert_ne!(control.0, expected.0, "control: the recipe's scissor is not the tile's");
    assert!((control.2[0] - expected.2[0]).abs() > 1.0, "control: nor its coverage");

    // A hologram's draw keeps the crop's rows, in the recipe and in the tile.
    let mut drawn = [StageDesc { scissor: Some(scissor_of(in_recipe.crop)), ..StageDesc::draw(StageId::Hologram, DrawStage::default()) }];
    place_in_tile(&mut drawn, whole.size, [100, 0, 100, 100]);
    let ([x, y, w, h], [ex, ey, ew, eh]) = (drawn[0].scissor.expect("a scissor"), scissor_of(in_tile.crop));
    let (sides, wanted) = ([x, y, x + w, y + h].map(|side| side as i32), [ex, ey, ex + ew, ey + eh].map(|side| side as i32));
    assert!(sides.iter().zip(wanted).all(|(a, b)| (a - b).abs() <= 2), "the draw's scissor: {sides:?} {wanted:?}");
    assert_ne!(scissor_of(in_tile.crop), turned_scissor_of(in_tile.crop, 100), "control: the crop is off the middle row");
}

/// The combine is a shader of the kit on the screen triangle, whose texture
/// coordinates run from the top down: GL row `r` of what it writes reads the
/// surface's row `height - 1 - r`. Its scissor holds the rows that read the
/// crop, and only them. The control: the crop's own rows, the scissor the
/// combine had, read none of the crop here (storm_cortana's whole still kept
/// her head, where the two overlap).
#[test]
fn the_combine_scissors_the_rows_that_read_the_crop() {
    let height = 100;
    let crop = [10, 60, 50, 90];
    let [x, y, w, h] = turned_scissor_of(crop, height);
    assert_eq!([x, y, w, h], [10, 10, 40, 30]);
    let read = |row: u32| height - 1 - row as i32;
    let reads_crop = |row: u32| (crop[1]..crop[3]).contains(&read(row));
    assert!((y..y + h).all(reads_crop), "every row of the scissor reads the crop");
    assert_eq!((0..height as u32).filter(|row| reads_crop(*row)).count(), h as usize, "and every row that reads it is in the scissor");
    let [_, own, _, own_rows] = scissor_of(crop);
    assert!(!(own..own + own_rows).any(reads_crop), "control: the crop's own rows read none of it");
    // A crop over the middle row: the two scissors overlap, as they did for her.
    assert_eq!(turned_scissor_of([0, 15, 10, 56], 72), [0, 16, 10, 41]);
}
