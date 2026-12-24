//! The type library's compile, Halo 4's turbulence types, and the libraries
//! the kits ship.

use std::sync::Arc;

use blam_tags::bitmap::Bitmap;
use blam_tags::game::GameId;
use blam_tags::math::floating_point_tools::half_to_f32;

use super::*;
use crate::tag_files::test_kits;

/// The compile's rows: gravity as authored (the shaders negate it), no change
/// as its own index, the color by intensity, the fade over what is left of the
/// life, and the layer's place, the largest size, the stretch, and a
/// screen-facing type's y scale negated.
#[test]
fn a_type_compiles_to_its_five_rows() {
    let tag = CheapTypeTag {
        drag: 1.5,
        gravity: 4.0,
        turbulence: 0.5,
        depth_range: 0.1,
        elasticity: 0.5,
        death: 0.7,
        change: None,
        velocity_facing: false,
        color: [1.0, 0.5, 0.25, 0.0],
        intensity: 30.0,
        fade_start: 0.75,
        size: [0.0, 0.2],
        stretch: 2.5,
        texture: Some(2),
        y_scale: 0.5,
        ..Default::default()
    };
    let rows = tag.compiled(9, 14, false).rows;
    assert_eq!(rows[PHYSICS], [1.5, 4.0, 0.5, 0.1]);
    assert_eq!(rows[COLLISION], [0.0, 0.5, 0.7, 9.0], "none changes to itself");
    assert_eq!(rows[COLOR0], [30.0, 15.0, 7.5, 0.0]);
    assert_eq!(rows[FADE], [0.0, 0.0, 0.0, 4.0]);
    assert_eq!(rows[RENDER], [2.5 / 14.0, 0.2, 2.5, -0.5]);
    let other = CheapTypeTag { change: Some(3), velocity_facing: true, texture: Some(20), fade_start: 1.0, ..tag };
    let compiled = other.compiled(9, 14, false);
    assert_eq!(compiled.rows[COLLISION][3], 3.0);
    assert_eq!(compiled.rows[RENDER][0], 0.5 / 14.0, "a texture out of range is the first");
    assert_eq!(compiled.texture, 0);
    assert_eq!(compiled.rows[RENDER][3], 0.5, "velocity facing keeps its sign");
    assert_eq!(compiled.rows[FADE][3], 10_000.0, "held to 1e-4 left");
}

/// Halo 4's turbulence type is a place in an array of eight: the layer is the
/// type, the transform `(int)(4.0 * turbulenceType)` (the kit's
/// `cheap_particles_update.material_shader`) only type 0's.
#[test]
fn halo_4_takes_its_turbulence_layer_and_transform_as_the_shader_does() {
    let place = |kind: usize| (kind as f32 + 0.5) / MOST_TURBULENCE_TYPES as f32;
    assert_eq!(turbulence_of(place(0)), (0, 0));
    assert_eq!(turbulence_of(place(1)), (1, 0), "type 1 borrows type 0's transform");
    assert_eq!(turbulence_of(place(2)), (2, 1));
    assert_eq!(turbulence_of(place(3)), (3, 1));
}

/// That every row of every type of `library` is its compile in the type
/// texture's half-float `pixels`, 256 types wide; how many rows it checked.
fn assert_type_texture(library: &CheapLibrary, pixels: &[u8]) -> usize {
    let half = |at: usize| half_to_f32(u16::from_le_bytes([pixels[at], pixels[at + 1]]));
    let mut checked = 0;
    for (index, found) in library.types.iter().enumerate() {
        for (row, wanted) in found.rows.iter().enumerate() {
            let texel: [f32; 4] = std::array::from_fn(|channel| half(((row * 256 + index) * 4 + channel) * 2));
            for (got, want) in texel.iter().zip(*wanted) {
                assert!((got - want).abs() <= (0.01 * want.abs()).max(2e-3), "type {index} row {row}: {texel:?} against {wanted:?}");
            }
            checked += 1;
        }
    }
    checked
}

/// The kit's `type_texture` of `game`'s library at `path`: its first image's
/// pixels, and its size.
fn shipped_type_texture(tags: &crate::tag_files::Tags, path: &str) -> (Vec<u8>, [u32; 2]) {
    let raw = tags.raw((b"bitm", path)).expect("the type texture");
    let bitmap = Bitmap::new(&raw.tag).expect("a bitmap");
    let image = bitmap.image(0).expect("its image");
    (image.pixel_bytes().expect("its pixels").to_vec(), [image.width(), image.height()])
}

/// With `BLAM_TEST_HREK`: the type texture the kit ships is the compile of the
/// library's 60 types, all five rows of each, 256 by 8.
#[test]
fn kit_the_type_table_matches_the_shipped_type_texture() {
    let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let library = tags.runtime::<CheapLibrary>((b"cptl", r"globals\global"), &()).expect("the library");
    assert!(!library.turbulence_per_type);
    assert_eq!((library.types.len(), library.turbulence.len()), (60, 1));
    let (pixels, size) = shipped_type_texture(&tags, r"globals\global_type_texture");
    assert_eq!(size, [256, 8]);
    assert_eq!(assert_type_texture(&library, &pixels), 300);
    assert!(library.render.is_some(), "the render texture array is named");
}

/// With `BLAM_TEST_H4EK`: Halo 4's shipped type texture is the compile of its
/// library's 152 types, all five rows of each, and its four kinds of
/// turbulence read.
#[test]
fn kit_halo_4s_type_table_matches_the_shipped_type_texture() {
    let Some(kit) = test_kits::kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let library = tags.runtime::<CheapLibrary>((b"cptl", r"fx\cheap_particles\global"), &()).expect("the library");
    assert!(library.turbulence_per_type);
    assert_eq!(library.type_offset, 128);
    assert_eq!((library.types.len(), library.turbulence.len()), (152, 4));
    let (pixels, _) = shipped_type_texture(&tags, r"fx\cheap_particles\global_type_texture");
    assert_eq!(assert_type_texture(&library, &pixels), 760);
    assert!(library.render.is_some(), "the render texture array is named");
}

/// With `BLAM_TEST_HREK` and `BLAM_TEST_H4EK`: the library every cheap
/// particle runs by is the one the rasterizer globals name (Reach's
/// `globals\global`, Halo 4's `fx\cheap_particles\global`), read once and then
/// the same form.
#[test]
fn kit_the_cheap_library_comes_from_the_rasterizer_globals() {
    for (game, path, types) in [(GameId::HaloReach, r"globals\global", 60), (GameId::Halo4, r"fx\cheap_particles\global", 152)] {
        let Some(kit) = test_kits::kit(game) else { continue };
        let tags = kit.tags();
        let global = CheapLibrary::global(&tags).expect("the global library");
        assert_eq!(global.types.len(), types, "{game:?}");
        let named = tags.runtime::<CheapLibrary>((b"cptl", path), &()).expect("the library");
        assert!(Arc::ptr_eq(&global, &named), "{game:?}: the library the globals name");
        let again = CheapLibrary::global(&tags).expect("the global library");
        assert!(Arc::ptr_eq(&global, &again), "{game:?}: read once");
    }
}
